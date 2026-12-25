#!/usr/bin/env python3
"""Time rgsafemath kernels and compare them with ordinary arithmetic.

The same script runs under CPython and under Pyodide. It prints one JSON
object. Timings are milliseconds, minimum of the recorded repeats after one
warmup. Accuracy is the hex of each result.
"""

from __future__ import annotations

import json
import platform
import sys
import time

import numpy as np

import rgsafemath as sm


def _hex(value) -> str:
    if isinstance(value, np.ndarray):
        flat = np.asarray(value, dtype=np.float64).reshape(-1)
        return json.dumps([float(item).hex() for item in flat])
    return float(value).hex()


def _time(fn, repeats: int) -> dict:
    fn()
    samples = []
    for _ in range(repeats):
        start = time.perf_counter()
        fn()
        samples.append((time.perf_counter() - start) * 1e3)
    return {"min_ms": min(samples), "samples_ms": samples}


def main() -> None:
    repeats = 5
    n_sum = 200_000
    n_elem = 100_000
    n_gemm = 128
    rng = np.random.default_rng(20261223)
    values = rng.standard_normal(n_sum)
    other = rng.standard_normal(n_sum)
    dense = rng.standard_normal((n_gemm, n_gemm))
    elem = np.linspace(-2.0, 2.0, n_elem)

    cancel = np.array([1.0e16, 1.0, -1.0e16], dtype=np.float64)
    small = np.arange(1, 17, dtype=np.float64)
    left = np.array([[1.0e16, 1.0], [2.0, 3.0]], dtype=np.float64)
    right = np.array([[1.0, 0.0], [-1.0e16, 1.0]], dtype=np.float64)
    eye = np.eye(4, dtype=np.float64)
    integer_a = np.array([[1.0, 2.0], [3.0, 4.0]])
    integer_b = np.array([[5.0, 6.0], [7.0, 8.0]])
    wide_left = np.array([[1.0e16, 1.0], [1.0, 1.0]])
    wide_right = np.array([[1.0, 1.0], [-1.0e16, 1.0]])
    # Three-term dot. The exact value is 1. f64 addition rounds it to 0.
    cancel_left = np.array([[1.0e16, 1.0, -1.0e16]])
    cancel_right = np.array([[1.0], [1.0], [1.0]])

    numpy_cancel = float(np.sum(cancel))
    fsum_cancel = float(np.sum(cancel, dtype=np.longdouble)) if hasattr(np, "longdouble") else None
    accuracy = {
        "sum2_cancel": _hex(sm.sum2(cancel)),
        "repro_sum_cancel": _hex(sm.repro_sum(cancel)),
        "numpy_sum_cancel": _hex(numpy_cancel),
        "sum2_small": _hex(sm.sum2(small)),
        "numpy_sum_small": _hex(float(np.sum(small))),
        "dot2_cancel": _hex(sm.dot2(cancel, np.array([1.0, 1.0, 1.0]))),
        "numpy_dot_cancel": _hex(float(np.dot(cancel, np.array([1.0, 1.0, 1.0])))),
        "gemm_dot2": _hex(sm.gemm_dot2(left, right)),
        "numpy_matmul": _hex(left @ right),
        "integer_gemm": _hex(sm.gemm_dot2(integer_a, integer_b)),
        "integer_numpy": _hex(integer_a @ integer_b),
        "wide_gemm": _hex(sm.gemm_dot2(wide_left, wide_right)),
        "wide_numpy": _hex(wide_left @ wide_right),
        "cancel_gemm": _hex(sm.gemm_dot2(cancel_left, cancel_right)),
        "cancel_numpy": _hex(cancel_left @ cancel_right),
        "exp0": _hex(sm.exp_certified(0.0)),
        "exp1": _hex(sm.exp_certified(1.0)),
        "erfcx0": _hex(sm.erfcx_certified(0.0)),
        "blue_eye": _hex(sm.blue_norm2(eye.reshape(-1))),
        "numpy_linalg_eye": _hex(float(np.linalg.norm(eye.reshape(-1)))),
    }
    if fsum_cancel is not None:
        accuracy["longdouble_sum_cancel"] = _hex(float(fsum_cancel))
    try:
        import math

        accuracy["math_fsum_cancel"] = _hex(math.fsum(cancel.tolist()))
    except Exception as exc:  # pragma: no cover - Pyodide has math.fsum
        accuracy["math_fsum_error"] = str(exc)

    timings = {
        "rgsafemath_sum2": _time(lambda: sm.sum2(values), repeats),
        "rgsafemath_repro_sum": _time(lambda: sm.repro_sum(values), repeats),
        "numpy_sum": _time(lambda: np.sum(values), repeats),
        "rgsafemath_dot2": _time(lambda: sm.dot2(values, other), repeats),
        "numpy_dot": _time(lambda: np.dot(values, other), repeats),
        "rgsafemath_gemm_dot2": _time(lambda: sm.gemm_dot2(dense, dense), repeats),
        "numpy_matmul": _time(lambda: dense @ dense, repeats),
        "rgsafemath_exp_slice": _time(lambda: sm.exp_certified_slice(elem), repeats),
        "numpy_exp": _time(lambda: np.exp(elem), repeats),
        "rgsafemath_erfcx_slice": _time(lambda: sm.erfcx_certified_slice(elem), repeats),
        "rgsafemath_blue_norm2": _time(lambda: sm.blue_norm2(values), repeats),
        "numpy_linalg_norm": _time(lambda: np.linalg.norm(values), repeats),
    }
    topo = sm.hardware_topology()
    report = {
        "platform": sys.platform,
        "python": platform.python_version(),
        "numpy": np.__version__,
        "rgsafemath": sm.__version__,
        "machine": platform.machine(),
        "topology_source": topo.get("source"),
        "has_avx2": bool(topo.get("has_avx2")),
        "has_fma": bool(topo.get("has_fma")),
        "has_neon": bool(topo.get("has_neon")),
        "has_simd128": bool(topo["has_simd128"]) if "has_simd128" in topo else None,
        "workload": {"sum_dot": n_sum, "elementary": n_elem, "gemm": n_gemm, "repeats": repeats},
        "accuracy": accuracy,
        "timings": timings,
    }
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
