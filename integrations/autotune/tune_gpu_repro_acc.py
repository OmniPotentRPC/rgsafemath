#!/usr/bin/env python3
"""CUDA Kernel Tuner for the 67-limb ReproAcc reduction.

The gate is bit-identical ``uint64`` equality with ``rgsafemath_repro_sum``
loaded from ``librgsafemath.so``. A split/merge through
``rgsafemath_repro_acc_merge`` is checked against that same sum first, which
is the MPI ``MPI_Op`` contract. A naive ``atomicAdd`` of FP64 partials is
the negative control and must be rejected before any accurate configuration
is timed.

``BLOCK_SIZE`` is the CTA width. ``problem_size`` is fixed at 128 so every
legal width (128, 256, 512) launches a single block; that block reduces the
whole vector. ``STAGE_STRATEGY`` 0 merges thread bins into one shared
superaccumulator. Strategy 1 warp-shuffles each limb, then adds the warp
bins. Both are integer additions, so the finalized binary64 bits do not
depend on the reduction tree.
"""

from __future__ import annotations

import argparse
import ctypes
import json
import pathlib
import sys

import numpy as np

BLOCK_SIZES = (128, 256, 512)
ITEMS_PER_THREAD = (4, 8, 16, 32)
STAGE_STRATEGIES = (0, 1)
REPRO_LIMBS = 67
REPRO_BYTES = 552

ACCURATE_SOURCE = r"""
typedef signed char int8_t;
typedef unsigned char uint8_t;
typedef int int32_t;
typedef unsigned int uint32_t;
typedef long long int64_t;
typedef unsigned long long uint64_t;

static constexpr int REPRO_LIMBS = 67;
static constexpr int MIN_EXP = -1074;
static constexpr int NORMALIZE_INTERVAL = 4096;
static constexpr uint64_t CANONICAL_NAN_BITS = 0x7ff8000000000000ULL;

static constexpr uint32_t FLAG_HAS_NAN = 1u << 0;
static constexpr uint32_t FLAG_HAS_POS_INF = 1u << 1;
static constexpr uint32_t FLAG_HAS_NEG_INF = 1u << 2;
static constexpr uint32_t FLAG_HAS_POS_ZERO_OR_NONZERO = 1u << 3;
static constexpr uint32_t FLAG_HAS_NEG_ZERO = 1u << 4;

__device__ __forceinline__ void atomic_add_i64(int64_t *addr, int64_t val) {
    atomicAdd(reinterpret_cast<unsigned long long *>(addr),
              static_cast<unsigned long long>(val));
}

__device__ __forceinline__ void repro_normalize_bins(int64_t *bins) {
    int64_t carry = 0;
    for (int i = 0; i < REPRO_LIMBS - 1; ++i) {
        const int64_t v = bins[i] + carry;
        carry = v >> 32;
        bins[i] = v & 0xffffffffLL;
    }
    bins[REPRO_LIMBS - 1] += carry;
}

__device__ __forceinline__ void repro_add_local(
    int64_t *bins, uint32_t *flags, int *pending, double x) {
    const uint64_t bits = static_cast<uint64_t>(__double_as_longlong(x));
    const uint32_t exp_bits = static_cast<uint32_t>((bits >> 52) & 0x7ffULL);
    const uint64_t frac = bits & ((1ULL << 52) - 1ULL);
    const bool neg = (bits >> 63) != 0ULL;

    if (exp_bits == 0x7ffu) {
        if (frac != 0ULL) {
            *flags |= FLAG_HAS_NAN;
        } else if (neg) {
            *flags |= FLAG_HAS_NEG_INF;
        } else {
            *flags |= FLAG_HAS_POS_INF;
        }
        return;
    }

    if (exp_bits == 0u && frac == 0ULL) {
        *flags |= neg ? FLAG_HAS_NEG_ZERO : FLAG_HAS_POS_ZERO_OR_NONZERO;
        return;
    }

    *flags |= FLAG_HAS_POS_ZERO_OR_NONZERO;

    uint64_t mant = 0ULL;
    uint32_t bit_pos = 0u;
    if (exp_bits == 0u) {
        mant = frac;
        bit_pos = 0u;
    } else {
        mant = (1ULL << 52) | frac;
        bit_pos = exp_bits - 1u;
    }

    const uint32_t limb = bit_pos >> 5;
    const uint32_t shift = bit_pos & 31u;
    const uint64_t lo = (mant << shift) & 0xffffffffULL;
    const uint64_t upper = mant >> (32u - shift);
    const uint64_t mid = upper & 0xffffffffULL;
    const uint64_t hi = upper >> 32;

    const int64_t s = neg ? -1LL : 1LL;
    if (lo != 0ULL) {
        bins[limb] += s * static_cast<int64_t>(lo);
    }
    if (mid != 0ULL) {
        bins[limb + 1u] += s * static_cast<int64_t>(mid);
    }
    if (hi != 0ULL) {
        bins[limb + 2u] += s * static_cast<int64_t>(hi);
    }

    *pending += 1;
    if (*pending >= NORMALIZE_INTERVAL) {
        repro_normalize_bins(bins);
        *pending = 0;
    }
}

__device__ __forceinline__ void repro_clear_bins(int64_t *bins, uint32_t *flags, int *pending) {
    for (int i = 0; i < REPRO_LIMBS; ++i) {
        bins[i] = 0;
    }
    *flags = 0u;
    *pending = 0;
}

__device__ __forceinline__ void repro_merge_local_to_shared(
    int64_t *bins, uint32_t flags, int64_t *s_bins, uint32_t *s_flags) {
    repro_normalize_bins(bins);
    for (int i = 0; i < REPRO_LIMBS; ++i) {
        if (bins[i] != 0) {
            atomic_add_i64(&s_bins[i], bins[i]);
        }
    }
    if (flags != 0u) {
        atomicOr(s_flags, flags);
    }
}

__device__ __forceinline__ double repro_finalize_bins(int64_t *bins, uint32_t flags) {
    if ((flags & FLAG_HAS_NAN) != 0u) {
        return __longlong_as_double(static_cast<long long>(CANONICAL_NAN_BITS));
    }
    const bool has_pos_inf = (flags & FLAG_HAS_POS_INF) != 0u;
    const bool has_neg_inf = (flags & FLAG_HAS_NEG_INF) != 0u;
    if (has_pos_inf && has_neg_inf) {
        return __longlong_as_double(static_cast<long long>(CANONICAL_NAN_BITS));
    }
    if (has_pos_inf) {
        return __longlong_as_double(0x7ff0000000000000LL);
    }
    if (has_neg_inf) {
        return __longlong_as_double(static_cast<long long>(0xfff0000000000000ULL));
    }

    int64_t carry = 0;
    for (int i = 0; i < REPRO_LIMBS - 1; ++i) {
        const int64_t v = bins[i] + carry;
        carry = v >> 32;
        bins[i] = v & 0xffffffffLL;
    }
    bins[REPRO_LIMBS - 1] += carry;

    const bool negative = bins[REPRO_LIMBS - 1] < 0;
    uint32_t mag[REPRO_LIMBS];
    uint64_t top_extra = 0ULL;

    if (!negative) {
        for (int i = 0; i < REPRO_LIMBS - 1; ++i) {
            mag[i] = static_cast<uint32_t>(bins[i]);
        }
        const uint64_t top = static_cast<uint64_t>(bins[REPRO_LIMBS - 1]);
        mag[REPRO_LIMBS - 1] = static_cast<uint32_t>(top & 0xffffffffULL);
        top_extra = top >> 32;
    } else {
        int64_t borrow = 0;
        for (int i = 0; i < REPRO_LIMBS - 1; ++i) {
            const int64_t v = -bins[i] - borrow;
            if (v < 0) {
                mag[i] = static_cast<uint32_t>(v + (1LL << 32));
                borrow = 1;
            } else {
                mag[i] = static_cast<uint32_t>(v);
                borrow = 0;
            }
        }
        const uint64_t top = static_cast<uint64_t>(-bins[REPRO_LIMBS - 1] - borrow);
        mag[REPRO_LIMBS - 1] = static_cast<uint32_t>(top & 0xffffffffULL);
        top_extra = top >> 32;
    }

    if (top_extra > 0ULL) {
        return __longlong_as_double(static_cast<long long>(
            negative ? 0xfff0000000000000ULL : 0x7ff0000000000000ULL));
    }

    int hi_idx = -1;
    for (int i = REPRO_LIMBS - 1; i >= 0; --i) {
        if (mag[i] != 0u) {
            hi_idx = i;
            break;
        }
    }
    if (hi_idx < 0) {
        const bool only_neg_zero =
            ((flags & FLAG_HAS_NEG_ZERO) != 0u) &&
            ((flags & FLAG_HAS_POS_ZERO_OR_NONZERO) == 0u);
        return only_neg_zero ? -0.0 : 0.0;
    }

    const int bit_in_limb = 31 - __clz(static_cast<int>(mag[hi_idx]));
    const int msb_bit = hi_idx * 32 + bit_in_limb;
    const int e_msb = msb_bit + MIN_EXP;
    if (e_msb > 1023) {
        return __longlong_as_double(static_cast<long long>(
            negative ? 0xfff0000000000000ULL : 0x7ff0000000000000ULL));
    }

    const uint64_t sign_bit = negative ? (1ULL << 63) : 0ULL;
    if (e_msb < -1022) {
        const uint64_t lo_w = static_cast<uint64_t>(mag[0]);
        const uint64_t hi_w = static_cast<uint64_t>(mag[1]) & ((1ULL << 20) - 1ULL);
        return __longlong_as_double(static_cast<long long>(sign_bit | lo_w | (hi_w << 32)));
    }

    const int lsb_bit = msb_bit - 52;
    const int l0 = lsb_bit >> 5;
    const uint32_t s = static_cast<uint32_t>(lsb_bit & 31);
    const uint64_t w0 = static_cast<uint64_t>(mag[l0]);
    const uint64_t w1 = (l0 + 1 < REPRO_LIMBS) ? static_cast<uint64_t>(mag[l0 + 1]) : 0ULL;
    const uint64_t w2 = (s > 11u && l0 + 2 < REPRO_LIMBS) ? static_cast<uint64_t>(mag[l0 + 2]) : 0ULL;
    uint64_t sig = ((w0 >> s) | (w1 << (32u - s)) | (s > 11u ? (w2 << (64u - s)) : 0ULL)) &
                   ((1ULL << 53) - 1ULL);

    if (lsb_bit > 0) {
        const int gbit = lsb_bit - 1;
        const int gl = gbit >> 5;
        const uint32_t gb = static_cast<uint32_t>(gbit & 31);
        const uint64_t guard = (static_cast<uint64_t>(mag[gl]) >> gb) & 1ULL;
        bool sticky = (gb > 0u) && ((mag[gl] & ((1u << gb) - 1u)) != 0u);
        if (!sticky) {
            for (int k = 0; k < gl; ++k) {
                if (mag[k] != 0u) {
                    sticky = true;
                    break;
                }
            }
        }
        if (guard == 1ULL && (sticky || ((sig & 1ULL) == 1ULL))) {
            sig += 1ULL;
        }
    }

    uint64_t biased_exp = static_cast<uint64_t>(e_msb + 1023);
    if (sig == (1ULL << 53)) {
        sig >>= 1;
        biased_exp += 1ULL;
        if (biased_exp >= 0x7ffULL) {
            return __longlong_as_double(static_cast<long long>(
                negative ? 0xfff0000000000000ULL : 0x7ff0000000000000ULL));
        }
    }

    const uint64_t frac = sig & ((1ULL << 52) - 1ULL);
    return __longlong_as_double(static_cast<long long>(sign_bit | (biased_exp << 52) | frac));
}

__device__ __forceinline__ int64_t warp_sum_i64(int64_t value) {
    const unsigned mask = 0xffffffffu;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const unsigned long long bits = static_cast<unsigned long long>(value);
        const unsigned lo = static_cast<unsigned>(__shfl_xor_sync(
            mask, static_cast<int>(static_cast<unsigned>(bits)), off));
        const unsigned hi = static_cast<unsigned>(__shfl_xor_sync(
            mask, static_cast<int>(static_cast<unsigned>(bits >> 32)), off));
        const unsigned long long other =
            static_cast<unsigned long long>(lo) | (static_cast<unsigned long long>(hi) << 32);
        value += static_cast<int64_t>(other);
    }
    return value;
}

extern "C" __global__ __launch_bounds__(BLOCK_SIZE) void repro_acc_reduce(const double *x, int n, double *out) {
    // One CTA owns the whole vector. Extra CTAs, if a launch grid is larger
    // than 1, must not write `out`.
    if (blockIdx.x != 0) {
        return;
    }

    int64_t bins[REPRO_LIMBS];
    uint32_t flags = 0u;
    int pending = 0;
    repro_clear_bins(bins, &flags, &pending);

    const int stride = BLOCK_SIZE * ITEMS_PER_THREAD;
    for (int chunk = static_cast<int>(threadIdx.x) * ITEMS_PER_THREAD; chunk < n; chunk += stride) {
        int limit = chunk + ITEMS_PER_THREAD;
        if (limit > n) {
            limit = n;
        }
        for (int i = chunk; i < limit; ++i) {
            repro_add_local(bins, &flags, &pending, x[i]);
        }
    }

#if STAGE_STRATEGY == 0
    __shared__ int64_t s_bins[REPRO_LIMBS];
    __shared__ uint32_t s_flags;
    if (threadIdx.x < REPRO_LIMBS) {
        s_bins[threadIdx.x] = 0;
    }
    if (threadIdx.x == 0) {
        s_flags = 0u;
    }
    __syncthreads();
    repro_merge_local_to_shared(bins, flags, s_bins, &s_flags);
    __syncthreads();
    if (threadIdx.x == 0) {
        repro_normalize_bins(s_bins);
        out[0] = (n == 0) ? 0.0 : repro_finalize_bins(s_bins, s_flags);
    }
#else
    repro_normalize_bins(bins);
    __shared__ int64_t wbins[BLOCK_SIZE / 32][REPRO_LIMBS];
    __shared__ uint32_t wflags[BLOCK_SIZE / 32];
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    for (int limb = 0; limb < REPRO_LIMBS; ++limb) {
        const int64_t reduced = warp_sum_i64(bins[limb]);
        if (lane == 0) {
            wbins[warp][limb] = reduced;
        }
    }
    uint32_t reduced_flags = flags;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        reduced_flags |= static_cast<uint32_t>(__shfl_xor_sync(
            0xffffffffu, static_cast<int>(reduced_flags), off));
    }
    if (lane == 0) {
        wflags[warp] = reduced_flags;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        int64_t total[REPRO_LIMBS];
        for (int limb = 0; limb < REPRO_LIMBS; ++limb) {
            int64_t acc = 0;
            for (int w = 0; w < BLOCK_SIZE / 32; ++w) {
                acc += wbins[w][limb];
            }
            total[limb] = acc;
        }
        uint32_t all_flags = 0u;
        for (int w = 0; w < BLOCK_SIZE / 32; ++w) {
            all_flags |= wflags[w];
        }
        repro_normalize_bins(total);
        out[0] = (n == 0) ? 0.0 : repro_finalize_bins(total, all_flags);
    }
#endif
}
"""

LOSSY_SOURCE = r"""
// Deliberately lossy FP64 reduction. atomicAdd is not associative and drops
// the cancelled low-order terms that ReproAcc keeps. ITEMS_PER_THREAD is
// accepted so the search key matches the accurate kernel; it does not make
// this reduction exact.
extern "C" __global__ void repro_acc_reduce(const double *x, int n, double *out) {
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        out[0] = 0.0;
    }
    __syncthreads();
    double local = 0.0;
    for (int i = static_cast<int>(threadIdx.x); i < n; i += BLOCK_SIZE) {
        local += x[i];
    }
    atomicAdd(out, local);
    (void)ITEMS_PER_THREAD;
    (void)STAGE_STRATEGY;
}
"""


class ReproAcc(ctypes.Structure):
    _fields_ = [
        ("bins", ctypes.c_int64 * REPRO_LIMBS),
        ("pending", ctypes.c_uint32),
        ("flags", ctypes.c_uint32),
        ("nan_bits", ctypes.c_uint64),
    ]


def _bits(value: float) -> int:
    return int(np.float64(value).view(np.uint64))


def adversarial_vector(n: int) -> np.ndarray:
    """Cancellation, a cancelling wide-exponent quartet, subnormals, and -0."""
    if n < 16 or n % 4 != 0:
        raise ValueError("n must be a multiple of 4 and at least 16")
    pattern = np.array([1.0e16, 1.0, -1.0e16, 2.0], dtype=np.float64)
    values = np.tile(pattern, n // 4)
    values[4] = np.float64(2.0**200)
    values[5] = np.float64(2.0**-200)
    values[6] = np.float64(-(2.0**200))
    values[7] = np.float64(2.0**-200)
    tiny = np.nextafter(np.float64(0.0), np.float64(1.0))
    values[8] = tiny
    values[9] = np.float64(0.0)
    values[10] = -tiny
    values[11] = np.float64(0.0)
    values[12] = np.float64(-0.0)
    return np.ascontiguousarray(values, dtype=np.float64)


def load_repro(lib_path: pathlib.Path):
    if ctypes.sizeof(ReproAcc) != REPRO_BYTES:
        raise RuntimeError(f"ReproAcc is {ctypes.sizeof(ReproAcc)} bytes, expected {REPRO_BYTES}")
    if not lib_path.is_file():
        raise FileNotFoundError(lib_path)
    lib = ctypes.CDLL(str(lib_path))
    lib.rgsafemath_repro_sum.argtypes = [ctypes.POINTER(ctypes.c_double), ctypes.c_size_t]
    lib.rgsafemath_repro_sum.restype = ctypes.c_double
    lib.rgsafemath_repro_acc_add_slice.argtypes = [
        ctypes.POINTER(ReproAcc),
        ctypes.POINTER(ctypes.c_double),
        ctypes.c_size_t,
    ]
    lib.rgsafemath_repro_acc_add_slice.restype = None
    lib.rgsafemath_repro_acc_merge.argtypes = [ctypes.POINTER(ReproAcc), ctypes.POINTER(ReproAcc)]
    lib.rgsafemath_repro_acc_merge.restype = None
    lib.rgsafemath_repro_acc_finalize.argtypes = [ctypes.POINTER(ReproAcc)]
    lib.rgsafemath_repro_acc_finalize.restype = ctypes.c_double
    return lib


def _as_doubles(values: np.ndarray):
    array = np.ascontiguousarray(values, dtype=np.float64)
    return array, array.ctypes.data_as(ctypes.POINTER(ctypes.c_double))


def cpu_repro_sum(lib, values: np.ndarray) -> float:
    array, pointer = _as_doubles(values)
    return float(lib.rgsafemath_repro_sum(pointer, ctypes.c_size_t(array.size)))


def cpu_merge_contract(lib, values: np.ndarray) -> float:
    """Split, add_slice, merge, finalize. Must match repro_sum bit for bit."""
    array, _pointer = _as_doubles(values)
    direct = cpu_repro_sum(lib, array)
    mid = array.size // 2
    left = ReproAcc()
    right = ReproAcc()
    left_arr, left_ptr = _as_doubles(array[:mid])
    right_arr, right_ptr = _as_doubles(array[mid:])
    lib.rgsafemath_repro_acc_add_slice(ctypes.byref(left), left_ptr, ctypes.c_size_t(left_arr.size))
    lib.rgsafemath_repro_acc_add_slice(ctypes.byref(right), right_ptr, ctypes.c_size_t(right_arr.size))
    lib.rgsafemath_repro_acc_merge(ctypes.byref(left), ctypes.byref(right))
    merged = float(lib.rgsafemath_repro_acc_finalize(ctypes.byref(left)))
    if _bits(direct) != _bits(merged):
        raise RuntimeError(
            f"ReproAcc merge contract failed: sum bits {_bits(direct):#x} "
            f"merged bits {_bits(merged):#x}"
        )
    return direct


def _verify_bits(expected, actual, **_kwargs) -> bool:
    exp = expected[2]
    got = actual[2]
    if exp is None or got is None:
        return False
    return bool(np.array_equal(np.asarray(exp).view(np.uint64), np.asarray(got).view(np.uint64)))


def _valid(results) -> list[dict]:
    rows = []
    for row in results:
        if not isinstance(row, dict) or "__error__" in row:
            continue
        timing = row.get("time")
        if not isinstance(timing, (int, float)) or isinstance(timing, bool):
            continue
        rows.append(
            {
                "BLOCK_SIZE": int(row["BLOCK_SIZE"]),
                "ITEMS_PER_THREAD": int(row["ITEMS_PER_THREAD"]),
                "STAGE_STRATEGY": int(row["STAGE_STRATEGY"]),
                "time_ms": float(timing),
            }
        )
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description="Tune the GPU 67-limb ReproAcc reduction.")
    repo = pathlib.Path(__file__).resolve().parents[2]
    parser.add_argument("--lib", type=pathlib.Path, default=repo / "target" / "release" / "librgsafemath.so")
    parser.add_argument("--n", type=int, default=65536)
    parser.add_argument("--arch", default="sm_120", help="nvcc arch, sm_120 (RTX 5070) or sm_80 (A100).")
    parser.add_argument("--out", type=pathlib.Path, default=None)
    cli = parser.parse_args()

    try:
        import kernel_tuner as kt
    except ImportError:
        print("kernel_tuner not installed", file=sys.stderr)
        return 2

    try:
        lib = load_repro(cli.lib.resolve())
    except FileNotFoundError:
        print(f"missing {cli.lib}; build with `cargo build --release -p rgsafemath-capi`", file=sys.stderr)
        return 1

    values = adversarial_vector(cli.n)
    reference = cpu_merge_contract(lib, values)
    answer = np.array([reference], dtype=np.float64)
    compiler_options = ["-std=c++17", "--fmad=false", f"-arch={cli.arch}"]
    # 128 is the smallest BLOCK_SIZE, so widths 128/256/512 all launch one CTA.
    problem_size = (128,)

    def tune(source: str, params: dict):
        out = np.zeros(1, dtype=np.float64)
        return kt.tune_kernel(
            "repro_acc_reduce",
            source,
            problem_size=problem_size,
            arguments=[values, np.int32(values.size), out],
            tune_params=params,
            block_size_names=["BLOCK_SIZE"],
            lang="CUDA",
            compiler_options=compiler_options,
            answer=[None, None, answer],
            verify=_verify_bits,
            iterations=7,
            quiet=True,
            parallel=False,
        )

    try:
        lossy_results, _env = tune(
            LOSSY_SOURCE,
            {"BLOCK_SIZE": [128], "ITEMS_PER_THREAD": [4], "STAGE_STRATEGY": [0]},
        )
    except RuntimeError as exc:
        if "verification failed" not in str(exc):
            raise
        rejected = True
    else:
        rejected = len(_valid(lossy_results)) == 0
    if not rejected:
        raise RuntimeError("lossy atomicAdd FP64 reduction was not rejected")

    results, env = tune(
        ACCURATE_SOURCE,
        {
            "BLOCK_SIZE": list(BLOCK_SIZES),
            "ITEMS_PER_THREAD": list(ITEMS_PER_THREAD),
            "STAGE_STRATEGY": list(STAGE_STRATEGIES),
        },
    )
    profiles = _valid(results)
    if not profiles:
        raise RuntimeError("no ReproAcc profile matched rgsafemath_repro_sum")
    best = min(
        profiles,
        key=lambda row: (row["time_ms"], row["BLOCK_SIZE"], row["ITEMS_PER_THREAD"], row["STAGE_STRATEGY"]),
    )
    payload = {
        "kind": "gpu_repro_acc",
        "arch": cli.arch,
        "n": int(values.size),
        "bit_exact": True,
        "negative_control_rejected": True,
        "merge_contract_matches_repro_sum": True,
        "reference_bits": _bits(reference),
        "profiles_verified": len(profiles),
        "tuned": best,
        "profiles": sorted(
            profiles,
            key=lambda row: (row["BLOCK_SIZE"], row["ITEMS_PER_THREAD"], row["STAGE_STRATEGY"]),
        ),
        "device": env,
    }
    text = json.dumps(payload, indent=2) + "\n"
    if cli.out is not None:
        cli.out.parent.mkdir(parents=True, exist_ok=True)
        cli.out.write_text(text, encoding="utf-8")
    print(
        f"negative_control_rejected=true verified={len(profiles)} "
        f"BLOCK_SIZE={best['BLOCK_SIZE']} ITEMS_PER_THREAD={best['ITEMS_PER_THREAD']} "
        f"STAGE_STRATEGY={best['STAGE_STRATEGY']} time_ms={best['time_ms']:.4f}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
