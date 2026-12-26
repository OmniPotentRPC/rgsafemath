#!/usr/bin/env python3
"""Correctness-gated Kernel Tuner driver for 106-bit Sum2 and Dot2.

Every candidate is checked against ``math.fsum`` (at most 1 ULP) before its
runtime is recorded. A naive FP64 reduction is compiled through the same
gate and must be rejected: on ``1e16 + 1 - 1e16`` it collapses the small
terms that a non-contracted TwoSum keeps.

Lane count and software-prefetch distance are the only free parameters.
``-ffp-contract=off`` is mandatory so the compiler cannot fuse the TwoSum
reconstruction into an FMA.
The default compiler is ``g++ -O3 -march=native``.
``--wasm`` compiles the same kernels with em++ and runs them under Node.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import pathlib
import shutil
import socket
import subprocess
import sys
import tempfile

import numpy as np
from wasm_runner import EMCC_FLAGS, compile_js, run_js

UNROLL_CHOICES = (4, 8, 16, 32)
PREFETCH_CHOICES = (0, 64, 128, 256)
PROBLEM_SIZES = (65536, 262144)
ULP_TOLERANCE = 1
UNTUNED = {"UNROLL_LANES": 4, "PREFETCH_DIST": 0}
NATIVE_FLAGS = ["-O3", "-std=c++17", "-march=native", "-ffp-contract=off", "-lm"]
WASM_FLAGS = list(EMCC_FLAGS)
_USE_WASM = False


def _gxx() -> str:
    found = shutil.which("g++")
    if not found:
        raise SystemExit("g++ is not on PATH")
    return found


def hardware_fingerprint() -> dict:
    """Read the CPUID this process actually runs on."""
    model = ""
    flags = ""
    cpuinfo = pathlib.Path("/proc/cpuinfo").read_text(encoding="utf-8", errors="replace")
    for line in cpuinfo.splitlines():
        if line.startswith("model name") and not model:
            model = line.split(":", 1)[1].strip()
        elif line.startswith("flags") and not flags:
            flags = line.split(":", 1)[1].strip()
    flagset = set(flags.split())
    interesting = (
        "avx2",
        "fma",
        "avx_vnni",
        "avx512f",
        "avx512vl",
        "avx512vnni",
        "avx512bw",
        "avx512dq",
        "avx512bf16",
        "avx512cd",
    )
    return {
        "hostname": socket.gethostname(),
        "model_name": model,
        "logical_cpus": os.cpu_count(),
        "isa_flags": {name: name in flagset for name in interesting},
    }


def ulp_distance(got: float, ref: float) -> int:
    """Integer ULP distance on the IEEE-754 binary64 line, NaN excluded."""
    if math.isnan(got) or math.isnan(ref):
        return 1 << 62
    if got == ref:
        return 0
    if math.isinf(got) or math.isinf(ref):
        return 1 << 62
    gi = int(np.float64(got).view(np.uint64))
    ri = int(np.float64(ref).view(np.uint64))

    def _linear(bits: int) -> int:
        if bits & (1 << 63):
            return (~bits) & ((1 << 64) - 1)
        return bits

    return abs(_linear(gi) - _linear(ri))


def adversarial_sum_vector(n: int) -> tuple[np.ndarray, np.ndarray]:
    """Repeating ``[1e16, 1, -1e16, 2]``. Naive FP64 keeps only the trailing 2."""
    if n % 4 != 0:
        raise ValueError("n must be a multiple of 4")
    pattern = np.array([1.0e16, 1.0, -1.0e16, 2.0], dtype=np.float64)
    x = np.tile(pattern, n // 4)
    ref = np.array([math.fsum(x.tolist())], dtype=np.float64)
    return x, ref


def adversarial_dot_vectors(n: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Dot whose products are the same cancellation quartet."""
    x, ref = adversarial_sum_vector(n)
    y = np.ones(n, dtype=np.float64)
    return x, y, ref


def _reps_for(n: int) -> int:
    # About 4e7 element visits per timed call, so the returned millisecond
    # count is well above the steady_clock quantum on every lane count.
    return max(8, 40_000_000 // int(n))


def _kernel_source(kind: str, *, lossy: bool, reps: int) -> str:
    if kind not in ("sum2", "dot2"):
        raise ValueError(kind)
    name = "bench_sum2" if kind == "sum2" else "bench_dot2"
    if kind == "sum2":
        signature = "const double *x, double *out, int n"
        call = "rgsm_compute(x, n)"
    else:
        signature = "const double *x, const double *y, double *out, int n"
        call = "rgsm_compute(x, y, n)"
    if lossy:
        # volatile keeps a strict left-to-right IEEE reduction. At -O3 GCC's
        # vectorizer otherwise reassociates a plain `s += x[i]` and can hide
        # the cancellation this negative control has to expose.
        if kind == "sum2":
            body = """
double rgsm_compute(const double *x, int n) {
    volatile double s = 0.0;
    for (int i = 0; i < n; ++i) {
        s = s + x[i];
    }
    return s;
}
"""
        else:
            body = """
double rgsm_compute(const double *x, const double *y, int n) {
    volatile double s = 0.0;
    for (int i = 0; i < n; ++i) {
        s = s + x[i] * y[i];
    }
    return s;
}
"""
    else:
        body = r"""
struct Sum2 {
    double s;
    double c;
};

static inline void sum2_init(Sum2 &a) {
    a.s = 0.0;
    a.c = 0.0;
}

// Knuth TwoSum. Correct only when the compiler does not contract the
// reconstruction (build with -ffp-contract=off).
static inline void two_sum(double a, double b, double &s, double &e) {
    s = a + b;
    const double z = s - a;
    e = (a - (s - z)) + (b - z);
}

static inline void sum2_add(Sum2 &acc, double x) {
    double s, e;
    two_sum(acc.s, x, s, e);
    acc.s = s;
    acc.c = acc.c + e;
}

static inline void sum2_merge(Sum2 &a, const Sum2 &b) {
    double s, e;
    two_sum(a.s, b.s, s, e);
    a.s = s;
    a.c = (a.c + b.c) + e;
}

static inline void two_prod(double a, double b, double &p, double &e) {
    p = a * b;
    e = std::fma(a, b, -p);
}

static inline void dot2_add(Sum2 &acc, double a, double b) {
    double p, e;
    two_prod(a, b, p, e);
    sum2_add(acc, p);
    acc.c += e;
}

static inline void prefetch_at(const double *p, int i, int n) {
#if PREFETCH_DIST > 0
    if (i + (PREFETCH_DIST / static_cast<int>(sizeof(double))) < n) {
        __builtin_prefetch(reinterpret_cast<const char *>(p + i) + PREFETCH_DIST, 0, 3);
    }
#else
    (void)p;
    (void)i;
    (void)n;
#endif
}
"""
        if kind == "sum2":
            body += r"""
__attribute__((noinline))
double rgsm_compute(const double *__restrict__ x, int n) {
    Sum2 acc[UNROLL_LANES];
    for (int u = 0; u < UNROLL_LANES; ++u) {
        sum2_init(acc[u]);
    }
    constexpr int group = 4;
    const int step = UNROLL_LANES * group;
    int i = 0;
    for (; i + step <= n; i += step) {
        prefetch_at(x, i, n);
        for (int u = 0; u < UNROLL_LANES; ++u) {
            const double *p = x + i + u * group;
            sum2_add(acc[u], p[0]);
            sum2_add(acc[u], p[1]);
            sum2_add(acc[u], p[2]);
            sum2_add(acc[u], p[3]);
        }
    }
    for (; i < n; ++i) {
        sum2_add(acc[0], x[i]);
    }
    for (int stride = 1; stride < UNROLL_LANES; stride <<= 1) {
        for (int u = 0; u + stride < UNROLL_LANES; u += (stride << 1)) {
            sum2_merge(acc[u], acc[u + stride]);
        }
    }
    return acc[0].s + acc[0].c;
}
"""
        else:
            body += r"""
__attribute__((noinline))
double rgsm_compute(const double *__restrict__ x, const double *__restrict__ y, int n) {
    Sum2 acc[UNROLL_LANES];
    for (int u = 0; u < UNROLL_LANES; ++u) {
        sum2_init(acc[u]);
    }
    constexpr int group = 4;
    const int step = UNROLL_LANES * group;
    int i = 0;
    for (; i + step <= n; i += step) {
        prefetch_at(x, i, n);
        prefetch_at(y, i, n);
        for (int u = 0; u < UNROLL_LANES; ++u) {
            const double *px = x + i + u * group;
            const double *py = y + i + u * group;
            dot2_add(acc[u], px[0], py[0]);
            dot2_add(acc[u], px[1], py[1]);
            dot2_add(acc[u], px[2], py[2]);
            dot2_add(acc[u], px[3], py[3]);
        }
    }
    for (; i < n; ++i) {
        dot2_add(acc[0], x[i], y[i]);
    }
    for (int stride = 1; stride < UNROLL_LANES; stride <<= 1) {
        for (int u = 0; u + stride < UNROLL_LANES; u += (stride << 1)) {
            sum2_merge(acc[u], acc[u + stride]);
        }
    }
    return acc[0].s + acc[0].c;
}
"""
    return f"""
#pragma push_macro("UNROLL_LANES")
#pragma push_macro("PREFETCH_DIST")
#undef UNROLL_LANES
#undef PREFETCH_DIST
#include <chrono>
#include <cmath>
#include <cstddef>
#pragma pop_macro("PREFETCH_DIST")
#pragma pop_macro("UNROLL_LANES")

{body}

extern "C" float {name}({signature}) {{
    auto t0 = std::chrono::steady_clock::now();
    double acc = 0.0;
    for (int r = 0; r < {reps}; ++r) {{
        acc = {call};
        asm volatile("" :: "g"(acc) : "memory");
    }}
    out[0] = acc;
    auto t1 = std::chrono::steady_clock::now();
    return std::chrono::duration<float, std::milli>(t1 - t0).count();
}}
"""


def _candidate_ms(
    kind: str, n: int, x, y, ref, unroll: int, prefetch: int, lossy: bool
) -> float | None:
    """Return the kernel time when the ULP gate passes, otherwise None."""
    reps = _reps_for(n)
    source = _kernel_source(kind, lossy=lossy, reps=reps)
    symbol = "bench_sum2" if kind == "sum2" else "bench_dot2"
    out = np.zeros(1, dtype=np.float64)
    arrays = [x, out, np.int32(n)] if kind == "sum2" else [x, y, out, np.int32(n)]
    _compile_and_call(source, symbol, arrays, unroll=unroll, prefetch=prefetch)
    if ulp_distance(float(out[0]), float(ref[0])) > ULP_TOLERANCE:
        return None
    return float(_compile_and_call.last_ms) if hasattr(_compile_and_call, "last_ms") else None


def _in_temp(fn):
    orig = pathlib.Path.cwd()
    with tempfile.TemporaryDirectory(prefix="rgsm_kt_") as tmp:
        os.chdir(tmp)
        try:
            return fn()
        finally:
            os.chdir(orig)


def _compile_and_call_native(
    source: str,
    symbol: str,
    args: list[np.ndarray],
    *,
    unroll: int = 4,
    prefetch: int = 0,
) -> np.ndarray:
    """Smoke path: one g++ shared library, one call, no Kernel Tuner."""
    work = pathlib.Path.cwd()
    seq = getattr(_compile_and_call_native, "seq", 0) + 1
    _compile_and_call_native.seq = seq
    src = work / f"kern_{seq}.cc"
    so = work / f"kern_{seq}.so"
    header = (
        f"#define UNROLL_LANES {unroll}\n#define PREFETCH_DIST {prefetch}\n#define kernel_tuner 1\n"
    )
    src.write_text(header + source, encoding="utf-8")
    proc = subprocess.run(
        [_gxx(), "-fPIC", "-shared", str(src), "-o", str(so), *NATIVE_FLAGS],
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        raise RuntimeError(proc.stderr)
    import ctypes

    lib = ctypes.CDLL(str(so))
    fn = getattr(lib, symbol)
    fn.restype = ctypes.c_float
    cargs = []
    for arr in args[:-1]:
        if arr.dtype == np.float64:
            cargs.append(np.ascontiguousarray(arr).ctypes.data_as(ctypes.POINTER(ctypes.c_double)))
        else:
            raise TypeError(arr.dtype)
    cargs.append(ctypes.c_int(int(args[-1])))
    fn.argtypes = [ctypes.POINTER(ctypes.c_double)] * (len(args) - 1) + [ctypes.c_int]
    out = args[-2]
    fn(*cargs)
    return out


def _compile_and_call_wasm(
    source: str,
    symbol: str,
    args: list[np.ndarray],
    *,
    unroll: int = 4,
    prefetch: int = 0,
) -> tuple[np.ndarray, float]:
    """One emcc module, one Node run. Returns the output array and the kernel milliseconds."""
    work = pathlib.Path.cwd()
    seq = getattr(_compile_and_call_wasm, "seq", 0) + 1
    _compile_and_call_wasm.seq = seq
    header = (
        f"#define UNROLL_LANES {unroll}\n#define PREFETCH_DIST {prefetch}\n#define kernel_tuner 1\n"
    )
    inputs = [np.ascontiguousarray(arr) for arr in args[:-1]]
    out = inputs[-1]
    if out.shape != (1,) or out.dtype != np.float64:
        raise TypeError(out.dtype)
    paths = []
    for index, arr in enumerate(inputs[:-1]):
        if arr.dtype != np.float64:
            raise TypeError(arr.dtype)
        path = work / f"in_{seq}_{index}.bin"
        path.write_bytes(arr.tobytes())
        paths.append(path)
    out_path = work / f"out_{seq}.bin"
    if symbol == "bench_sum2":
        decl = 'extern "C" float bench_sum2(const double *x, double *out, int n);'
        call = "float ms = bench_sum2(x0, &outv, n);"
        reads = 1
    elif symbol == "bench_dot2":
        decl = 'extern "C" float bench_dot2(const double *x, const double *y, double *out, int n);'
        call = "float ms = bench_dot2(x0, x1, &outv, n);"
        reads = 2
    else:
        raise ValueError(symbol)
    if len(paths) != reads:
        raise RuntimeError(f"{symbol} expected {reads} inputs, got {len(paths)}")
    harness = f"""
#include <stdio.h>
#include <stdlib.h>
{decl}
int main(int argc, char **argv) {{
    int n = atoi(argv[1]);
    FILE *a = fopen(argv[2], "rb");
    double *x0 = (double *)malloc(sizeof(double) * (size_t)n);
    if (!a || fread(x0, sizeof(double), (size_t)n, a) != (size_t)n) return 2;
    fclose(a);
    double *x1 = 0;
    if (argc > 4) {{
        FILE *b = fopen(argv[3], "rb");
        x1 = (double *)malloc(sizeof(double) * (size_t)n);
        if (!b || fread(x1, sizeof(double), (size_t)n, b) != (size_t)n) return 3;
        fclose(b);
    }}
    double outv = 0.0;
    {call}
    const char *out_name = argv[argc - 1];
    FILE *o = fopen(out_name, "wb");
    if (!o || fwrite(&outv, sizeof(double), 1, o) != 1) return 4;
    fclose(o);
    printf("%.9g\\n", (double)ms);
    return 0;
}}
"""
    js = work / f"kern_{seq}.js"
    compile_js(header + source + harness, js)
    argv = [str(int(args[-1]))]
    argv.extend(str(path) for path in paths)
    argv.append(str(out_path))
    text = run_js(js, argv)
    elapsed = float(text.splitlines()[-1])
    out[:] = np.frombuffer(out_path.read_bytes(), dtype=np.float64, count=1)
    _compile_and_call_wasm.last_ms = elapsed
    return out, elapsed


def _compile_and_call(
    source: str,
    symbol: str,
    args: list[np.ndarray],
    *,
    unroll: int = 4,
    prefetch: int = 0,
):
    """Compile with g++ unless ``--wasm`` selected em++ and Node."""
    if _USE_WASM:
        out, elapsed = _compile_and_call_wasm(
            source, symbol, args, unroll=unroll, prefetch=prefetch
        )
        _compile_and_call.last_ms = elapsed
        return out
    return _compile_and_call_native(source, symbol, args, unroll=unroll, prefetch=prefetch)


def smoke() -> None:
    """Compile the accurate and lossy kernels directly and check the ULP gate."""
    n = 4096
    x, ref = adversarial_sum_vector(n)
    y = np.ones(n, dtype=np.float64)
    naive = float(np.sum(x))
    if ulp_distance(naive, float(ref[0])) <= ULP_TOLERANCE:
        raise SystemExit("smoke: numpy sum was not rejected")

    def check(kind: str, lossy: bool, unroll: int = 4, prefetch: int = 0) -> None:
        reps = 2
        source = _kernel_source(kind, lossy=lossy, reps=reps)
        symbol = "bench_sum2" if kind == "sum2" else "bench_dot2"
        out = np.zeros(1, dtype=np.float64)
        arrays = [x, out, np.int32(n)] if kind == "sum2" else [x, y, out, np.int32(n)]
        _compile_and_call(source, symbol, arrays, unroll=unroll, prefetch=prefetch)
        dist = ulp_distance(float(out[0]), float(ref[0]))
        if lossy:
            if dist <= ULP_TOLERANCE:
                raise SystemExit(f"smoke: lossy {kind} was not rejected (ulp={dist}, got={out[0]})")
        elif dist > ULP_TOLERANCE:
            raise SystemExit(
                f"smoke: accurate {kind} unroll={unroll} prefetch={prefetch} "
                f"failed (ulp={dist}, got={out[0]}, ref={ref[0]})"
            )

    for kind in ("sum2", "dot2"):
        for unroll in UNROLL_CHOICES:
            for prefetch in (0, 256):
                check(kind, lossy=False, unroll=unroll, prefetch=prefetch)
        check(kind, lossy=True)
    print("smoke_ok")


def _summarize(profiles: list[dict]) -> dict:
    def key(row: dict) -> tuple:
        return (row["time_ms"], row["UNROLL_LANES"], row["PREFETCH_DIST"])

    best = min(profiles, key=key)
    untuned = next(
        row
        for row in profiles
        if row["UNROLL_LANES"] == UNTUNED["UNROLL_LANES"]
        and row["PREFETCH_DIST"] == UNTUNED["PREFETCH_DIST"]
    )
    speedup = untuned["time_ms"] / best["time_ms"]
    ordered = sorted(profiles, key=lambda row: (row["UNROLL_LANES"], row["PREFETCH_DIST"]))
    return {
        "untuned": untuned,
        "tuned": best,
        "speedup_vs_untuned": speedup,
        "profiles_verified": len(ordered),
        "profiles": ordered,
    }


def _verify_ulp(expected, actual, **_kwargs) -> bool:
    # sum2: argument 1 is the scalar output. dot2: argument 2.
    for index in (1, 2):
        exp = expected[index]
        got = actual[index]
        if exp is None or got is None:
            continue
        exp_a = np.asarray(exp)
        got_a = np.asarray(got)
        if exp_a.dtype != np.float64 or got_a.shape != exp_a.shape:
            continue
        if exp_a.size != 1:
            continue
        distance = ulp_distance(float(got_a.reshape(-1)[0]), float(exp_a.reshape(-1)[0]))
        return distance <= ULP_TOLERANCE
    return False


def _valid_profiles(results, keys: tuple[str, ...]) -> list[dict]:
    valid = []
    for row in results:
        if not isinstance(row, dict) or "__error__" in row:
            continue
        timing = row.get("time")
        if not isinstance(timing, (int, float)) or isinstance(timing, bool):
            continue
        if not math.isfinite(float(timing)) or float(timing) <= 0.0:
            continue
        valid.append({key: int(row[key]) for key in keys} | {"time_ms": float(timing)})
    return valid


def _tune_one(kt, *, kind: str, n: int, x, y, ref, tune_params, lossy: bool):
    reps = _reps_for(n)
    source = _kernel_source(kind, lossy=lossy, reps=reps)
    out = np.zeros(1, dtype=np.float64)
    if kind == "sum2":
        name = "bench_sum2"
        arguments = [x, out, np.int32(n)]
        answer = [None, ref, None]
    else:
        name = "bench_dot2"
        arguments = [x, y, out, np.int32(n)]
        answer = [None, None, ref, None]
    return kt.tune_kernel(
        name,
        source,
        problem_size=(1,),
        arguments=arguments,
        tune_params=tune_params,
        lang="C",
        compiler="g++",
        compiler_options=NATIVE_FLAGS,
        answer=answer,
        verify=_verify_ulp,
        iterations=5,
        quiet=True,
        parallel=False,
    )


def _negative_control_rejected(kt, *, kind: str, n: int, x, y, ref) -> bool:
    try:
        results, _env = _tune_one(
            kt,
            kind=kind,
            n=n,
            x=x,
            y=y,
            ref=ref,
            tune_params={"UNROLL_LANES": [4], "PREFETCH_DIST": [0]},
            lossy=True,
        )
    except RuntimeError as exc:
        if "verification failed" not in str(exc):
            raise
        return True
    return len(_valid_profiles(results, ("UNROLL_LANES", "PREFETCH_DIST"))) == 0


def _run_sweep_native() -> dict:
    try:
        import kernel_tuner as kt
    except ImportError:
        print("kernel_tuner not installed", file=sys.stderr)
        raise SystemExit(2) from None

    hardware = hardware_fingerprint()
    payload_kernels: dict[str, dict] = {}
    negative = True

    def sweep() -> None:
        nonlocal negative
        for kind in ("sum2", "dot2"):
            sizes = []
            n0 = PROBLEM_SIZES[0]
            if kind == "sum2":
                x0, ref0 = adversarial_sum_vector(n0)
                y0 = None
            else:
                x0, y0, ref0 = adversarial_dot_vectors(n0)
            if not _negative_control_rejected(kt, kind=kind, n=n0, x=x0, y=y0, ref=ref0):
                negative = False
                raise RuntimeError(f"lossy naive FP64 {kind} was not rejected")
            for n in PROBLEM_SIZES:
                if kind == "sum2":
                    x, ref = adversarial_sum_vector(n)
                    y = None
                else:
                    x, y, ref = adversarial_dot_vectors(n)
                results, _env = _tune_one(
                    kt,
                    kind=kind,
                    n=n,
                    x=x,
                    y=y,
                    ref=ref,
                    tune_params={
                        "UNROLL_LANES": list(UNROLL_CHOICES),
                        "PREFETCH_DIST": list(PREFETCH_CHOICES),
                    },
                    lossy=False,
                )
                profiles = _valid_profiles(results, ("UNROLL_LANES", "PREFETCH_DIST"))
                if len(profiles) != len(UNROLL_CHOICES) * len(PREFETCH_CHOICES):
                    raise RuntimeError(
                        f"{kind} n={n}: expected {len(UNROLL_CHOICES) * len(PREFETCH_CHOICES)} "
                        f"verified profiles, got {len(profiles)}"
                    )
                summary = _summarize(profiles)
                summary["n"] = n
                summary["reference"] = "math.fsum"
                summary["ulp_tolerance"] = ULP_TOLERANCE
                summary["reference_value"] = float(ref[0])
                sizes.append(summary)
                tuned = summary["tuned"]
                print(
                    f"{kind} n={n} verified={summary['profiles_verified']} "
                    f"untuned_ms={summary['untuned']['time_ms']:.4f} "
                    f"tuned_unroll={tuned['UNROLL_LANES']} tuned_prefetch={tuned['PREFETCH_DIST']} "
                    f"tuned_ms={tuned['time_ms']:.4f} speedup={summary['speedup_vs_untuned']:.4f}"
                )
            payload_kernels[kind] = {"sizes": sizes}

    _in_temp(sweep)
    return {
        "kind": "simd_eft",
        "hardware": hardware,
        "compiler": "g++",
        "compiler_flags": NATIVE_FLAGS,
        "negative_control_rejected": negative,
        "ulp_tolerance": ULP_TOLERANCE,
        "prefetch_unit": "bytes",
        "kernels": payload_kernels,
    }


def _run_sweep_wasm() -> dict:
    hardware = hardware_fingerprint()
    hardware["kernel_target"] = "wasm32-unknown-emscripten"
    payload_kernels: dict[str, dict] = {}
    negative = True

    def sweep() -> None:
        nonlocal negative
        for kind in ("sum2", "dot2"):
            sizes = []
            n0 = PROBLEM_SIZES[0]
            if kind == "sum2":
                x0, ref0 = adversarial_sum_vector(n0)
                y0 = None
            else:
                x0, y0, ref0 = adversarial_dot_vectors(n0)
            if _candidate_ms(kind, n0, x0, y0, ref0, 4, 0, True) is not None:
                negative = False
                raise RuntimeError(f"lossy naive FP64 {kind} was not rejected")
            for n in PROBLEM_SIZES:
                if kind == "sum2":
                    x, ref = adversarial_sum_vector(n)
                    y = None
                else:
                    x, y, ref = adversarial_dot_vectors(n)
                profiles = []
                for unroll in UNROLL_CHOICES:
                    for prefetch in PREFETCH_CHOICES:
                        elapsed = _candidate_ms(kind, n, x, y, ref, unroll, prefetch, False)
                        if elapsed is None or elapsed <= 0.0:
                            continue
                        profiles.append(
                            {"UNROLL_LANES": unroll, "PREFETCH_DIST": prefetch, "time_ms": elapsed}
                        )
                if len(profiles) != len(UNROLL_CHOICES) * len(PREFETCH_CHOICES):
                    raise RuntimeError(
                        f"{kind} n={n}: expected {len(UNROLL_CHOICES) * len(PREFETCH_CHOICES)} "
                        f"verified profiles, got {len(profiles)}"
                    )
                summary = _summarize(profiles)
                summary["n"] = n
                summary["reference"] = "math.fsum"
                summary["ulp_tolerance"] = ULP_TOLERANCE
                summary["reference_value"] = float(ref[0])
                sizes.append(summary)
                tuned = summary["tuned"]
                print(
                    f"{kind} n={n} verified={summary['profiles_verified']} "
                    f"untuned_ms={summary['untuned']['time_ms']:.4f} "
                    f"tuned_unroll={tuned['UNROLL_LANES']} tuned_prefetch={tuned['PREFETCH_DIST']} "
                    f"tuned_ms={tuned['time_ms']:.4f} speedup={summary['speedup_vs_untuned']:.4f}"
                )
            payload_kernels[kind] = {"sizes": sizes}

    _in_temp(sweep)
    return {
        "kind": "simd_eft",
        "hardware": hardware,
        "compiler": "emcc",
        "compiler_flags": WASM_FLAGS,
        "target": "wasm32-unknown-emscripten",
        "negative_control_rejected": negative,
        "ulp_tolerance": ULP_TOLERANCE,
        "prefetch_unit": "bytes",
        "kernels": payload_kernels,
    }


def run_sweep() -> dict:
    if _USE_WASM:
        return _run_sweep_wasm()
    return _run_sweep_native()


def main() -> int:
    global _USE_WASM
    parser = argparse.ArgumentParser(
        description="Tune Sum2/Dot2 unroll and prefetch under a 1 ULP gate."
    )
    parser.add_argument("--out", type=pathlib.Path, default=None, help="Write the sweep JSON here.")
    parser.add_argument(
        "--wasm",
        action="store_true",
        help="Compile with em++ and run under Node. The default is g++ -O3 -march=native.",
    )
    parser.add_argument(
        "--smoke", action="store_true", help="Compile one accurate and one lossy kernel and exit."
    )
    cli = parser.parse_args()
    _USE_WASM = cli.wasm
    if cli.smoke:
        _in_temp(smoke)
        return 0
    payload = run_sweep()
    text = json.dumps(payload, indent=2) + "\n"
    if cli.out is not None:
        cli.out.parent.mkdir(parents=True, exist_ok=True)
        cli.out.write_text(text, encoding="utf-8")
    print(f"negative_control_rejected={str(payload['negative_control_rejected']).lower()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
