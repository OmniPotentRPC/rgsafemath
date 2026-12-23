#!/usr/bin/env python3
from __future__ import annotations

import json
import sys

import numpy as np
import rgsafemath as sm


def pack(value):
    if isinstance(value, dict):
        return {key: pack(item) for key, item in value.items()}
    if isinstance(value, np.ndarray):
        flat = np.asarray(value, dtype=np.float64).reshape(-1)
        return [pack(item) for item in flat]
    if isinstance(value, (list, tuple)):
        return [pack(item) for item in value]
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (np.floating, float)):
        return float(value).hex()
    if value is None:
        return None
    raise TypeError(f"cannot pack {type(value)!r}")


def numerics() -> dict:
    x = np.array([1.0e16, 1.0, -1.0e16, 2.0, 1.0e-20, -1.0e-20, 3.5], dtype=np.float64)
    y = np.array([1.0, 3.0, 1.0, 2.0, 4.0, -4.0, 0.5], dtype=np.float64)
    eye = np.eye(4, dtype=np.float64)
    left = np.array([[1.0e16, 1.0], [2.0, 3.0]], dtype=np.float64)
    right = np.array([[1.0, 0.0], [-1.0e16, 1.0]], dtype=np.float64)
    forces = np.array([[3.0e200, 4.0e200, 0.0], [3.0e-200, 0.0, 4.0e-200]], dtype=np.float64)
    dot_value, dot_bound = sm.ozaki2_dot(x, y, certified=True)
    gemm_value, gemm_bound = sm.ozaki2_gemm(eye, eye, certified=True)
    roots = sm.solve_quadratic_real(1.0, -3.0, 2.0)
    return {
        "verify_no_fp_contraction": sm.verify_no_fp_contraction(),
        "unit_roundoff": sm.unit_roundoff(),
        "sum2": sm.sum2(x),
        "dot2": sm.dot2(x, y),
        "repro_sum": sm.repro_sum(x),
        "repro_dot": sm.repro_dot(x, y),
        "exact_sum": sm.exact_sum(x),
        "exact_dot": sm.exact_dot(x, y),
        "exact_fma": sm.exact_fma(1.0e16, 1.0, -1.0e16),
        "exp0": sm.exp_certified(0.0),
        "exp1": sm.exp_certified(1.0),
        "ln2": sm.ln_certified(2.0),
        "erfcx0": sm.erfcx_certified(0.0),
        "erf0": sm.erf_certified(0.0),
        "sinpi_half": sm.sinpi_certified(0.5),
        "cospi_half": sm.cospi_certified(0.5),
        "atan1": sm.atan_certified(1.0),
        "log1mexp": sm.log1mexp(1.0),
        "ldexp": sm.ldexp_f64(1.5, -10),
        "blue_norm2": sm.blue_norm2(forces),
        "blue_norm2_rows": sm.blue_norm2_rows(forces),
        "gemm_dot2": sm.gemm_dot2(left, right),
        "exact_gemm": sm.exact_gemm(left, right, backend="bounded_limbs"),
        "ozaki2_dot": (dot_value, dot_bound),
        "ozaki2_gemm": (gemm_value, gemm_bound),
        "solve_quadratic": roots,
        "exp_slice": sm.exp_certified_slice(np.array([0.0, 1.0, -1.0])),
    }


def gpu_errors() -> dict[str, str]:
    from rgsafemath.jax_ops import register_xla_ffi
    from rgsafemath.torch_ops import register_cuda_ops

    found: dict[str, str] = {}
    calls = {
        "gpu_error": register_cuda_ops,
        "jax_gpu_error": lambda: register_xla_ffi(platform="cuda"),
    }
    for key, call in calls.items():
        try:
            call()
        except RuntimeError as exc:
            found[key] = str(exc)
        else:
            found[key] = ""
    return found


def main() -> None:
    topo = sm.hardware_topology()
    report = pack(numerics())
    report["topology_source"] = topo["source"]
    report["topology_avx2"] = bool(topo["has_avx2"])
    report["topology_neon"] = bool(topo["has_neon"])
    report["topology_fma"] = bool(topo["has_fma"])
    if sys.platform == "emscripten":
        report.update(gpu_errors())
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
