#!/usr/bin/env python3
from __future__ import annotations

import json
import sys

import numpy as np
import rgsafemath as sm


def hex1(value: float) -> str:
    return float(value).hex()


def hexn(values) -> list[str]:
    return [float(item).hex() for item in np.asarray(values, dtype=np.float64).reshape(-1)]


def main() -> None:
    x = np.array([1e16, 1.0, -1e16, 2.0, 0.1, -0.1], dtype=np.float64)
    y = np.array([1.0, 3.0, 1.0, 2.0, -4.0, 8.0], dtype=np.float64)
    a = np.array([[1e16, 1.0, 2.0], [3.0, -1e16, 4.0]], dtype=np.float64)
    b = np.array([[1.0, 0.0], [-1e16, 1.0], [0.5, -2.0]], dtype=np.float64)
    forces = np.array([[3e200, 4e200, 0.0], [3e-200, 0.0, 4e-200]], dtype=np.float64)
    dot_value, dot_bound = sm.ozaki2_dot(x, y, True)
    gemm_value, gemm_bound = sm.ozaki2_gemm(a, b, True)
    topo = sm.hardware_topology()
    report: dict[str, object] = {
        "verify_no_fp_contraction": bool(sm.verify_no_fp_contraction()),
        "unit_roundoff": hex1(sm.unit_roundoff()),
        "sum2": hex1(sm.sum2(x)),
        "repro_sum": hex1(sm.repro_sum(x)),
        "exact_sum": hex1(sm.exact_sum(x)),
        "dot2": hex1(sm.dot2(x, y)),
        "exact_dot": hex1(sm.exact_dot(x, y)),
        "repro_dot": hex1(sm.repro_dot(x, y)),
        "ozaki2_dot": hex1(dot_value),
        "ozaki2_dot_bound": None if dot_bound is None else hex1(dot_bound),
        "gemm_dot2": hexn(sm.gemm_dot2(a, b)),
        "exact_gemm": hexn(sm.exact_gemm(a, b)),
        "ozaki2_gemm": hexn(gemm_value),
        "ozaki2_gemm_bound": None if gemm_bound is None else hexn(gemm_bound),
        "exp_certified": hex1(sm.exp_certified(1.0)),
        "ln_certified": hex1(sm.ln_certified(2.0)),
        "erfcx_certified_slice": hexn(sm.erfcx_certified_slice(np.array([0.0, 0.5, 1.0]))),
        "sinpi_certified": hex1(sm.sinpi_certified(0.5)),
        "log1mexp": hex1(sm.log1mexp(0.5)),
        "blue_norm2_rows": hexn(sm.blue_norm2_rows(forces)),
        "solve_quadratic_real": hexn(sm.solve_quadratic_real(1.0, -3.0, 2.0)),
        "topology_source": topo["source"],
        "topology_avx2": bool(topo["has_avx2"]),
        "topology_neon": bool(topo["has_neon"]),
        "topology_fma": bool(topo["has_fma"]),
    }
    if sys.platform == "emscripten":
        from rgsafemath._platform import require_gpu

        try:
            require_gpu("CUDA")
        except RuntimeError as exc:
            report["gpu_error"] = str(exc)
        else:
            report["gpu_error"] = ""
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
