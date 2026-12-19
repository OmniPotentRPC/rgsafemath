#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# dependencies = ["mpmath>=1.3", "numpy>=1.26"]
# ///
"""Audit compiled librgsafemath.so against 216-bit mpmath across all v0.2.0 kernels.

Outputs a machine-readable JSON certificate (v020_binary_ulp_audit.json) suitable
for direct inclusion in documentation and the Computer Physics Communications paper.
"""

from __future__ import annotations

import ctypes
import json
import math
import pathlib
import sys
from typing import Callable

import mpmath as mp
import numpy as np

mp.mp.prec = 216


def ulp_err(got: float, exact: mp.mpf) -> float:
    if exact == 0:
        return 0.0 if got == 0.0 else float("inf")
    if math.isnan(got) or math.isinf(got):
        return float("inf")
    # Subnormal-aware IEEE 754 binary64 ULP
    e = int(mp.floor(mp.log(abs(exact), 2)))
    u = mp.ldexp(mp.mpf(1), max(e - 52, -1074))
    return float(abs(mp.mpf(got) - exact) / u)


def audit_unary(
    name: str,
    fn: Callable[[float], float],
    oracle: Callable[[mp.mpf], mp.mpf],
    xs: list[float],
) -> dict:
    max_u = 0.0
    worst_x = 0.0
    gt_051 = 0
    gt_100 = 0
    for x in xs:
        got = fn(float(x))
        ex = oracle(mp.mpf(float(x)))
        u = ulp_err(got, ex)
        if u > max_u:
            max_u = u
            worst_x = float(x)
        if u > 0.51:
            gt_051 += 1
        if u > 1.0:
            gt_100 += 1
    return {
        "kernel": name,
        "n_points": len(xs),
        "max_ulp": round(max_u, 6),
        "worst_x": worst_x,
        "gt_051_ulp": gt_051,
        "gt_100_ulp": gt_100,
    }


def main() -> None:
    lib_path = pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else pathlib.Path("target/release/librgsafemath.so")
    out_path = pathlib.Path(sys.argv[2]) if len(sys.argv) > 2 else pathlib.Path("scripts/certify/v020_binary_ulp_audit.json")
    lib = ctypes.CDLL(str(lib_path))

    for sym in [
        "rgsafemath_erfcx_certified",
        "rgsafemath_erfc_certified",
        "rgsafemath_erf_certified",
        "rgsafemath_lambert_w0_certified",
        "rgsafemath_lambert_wm1_certified",
        "rgsafemath_phi1_certified",
        "rgsafemath_phi2_certified",
        "rgsafemath_sinpi_certified",
        "rgsafemath_cospi_certified",
    ]:
        f = getattr(lib, sym)
        f.argtypes = [ctypes.c_double]
        f.restype = ctypes.c_double

    lib.rgsafemath_log_add_exp_certified.argtypes = [ctypes.c_double, ctypes.c_double]
    lib.rgsafemath_log_add_exp_certified.restype = ctypes.c_double

    results = []

    # 1. erfcx on [0, 1e150]
    xs_erfcx = (
        [0.0]
        + list(np.geomspace(1e-12, 1e-1, 1000))
        + list(np.linspace(0.1, 30.0, 4000))
        + list(np.geomspace(30.0, 1e150, 2000))
    )
    results.append(
        audit_unary(
            "erfcx_certified",
            lib.rgsafemath_erfcx_certified,
            lambda x: mp.exp(x * x) * mp.erfc(x),
            xs_erfcx,
        )
    )

    # 2. erfc on [-5, 27.2] (including normal tail + subnormal cliff!)
    xs_erfc = (
        list(np.linspace(-5.0, 0.0, 500))
        + list(np.geomspace(1e-12, 0.5, 500))
        + list(np.linspace(0.5, 26.5, 3000))
        + list(np.linspace(26.5, 27.25, 1000))
    )
    results.append(
        audit_unary(
            "erfc_certified",
            lib.rgsafemath_erfc_certified,
            lambda x: mp.erfc(x),
            xs_erfc,
        )
    )

    # 3. erf on [-6, 6]
    xs_erf = (
        list(np.linspace(-6.0, -0.5, 2000))
        + list(-np.geomspace(1e-15, 0.5, 1000))
        + [0.0]
        + list(np.geomspace(1e-15, 0.5, 1000))
        + list(np.linspace(0.5, 6.0, 2000))
    )
    results.append(
        audit_unary(
            "erf_certified",
            lib.rgsafemath_erf_certified,
            lambda x: mp.erf(x),
            xs_erf,
        )
    )

    # 4. Lambert W_0 on [-1/e + 1e-15, 1e100]
    inv_e = float(mp.exp(-1))
    branch = math.nextafter(-inv_e, 0.0)
    xs_w0 = (
        [branch, math.nextafter(branch, 0.0)]
        + [-inv_e + d for d in np.geomspace(1e-15, 0.1, 1500)]
        + list(np.linspace(-inv_e + 0.1, -1e-6, 1000))
        + list(-np.geomspace(1e-15, 1e-6, 500))
        + [0.0]
        + list(np.geomspace(1e-15, 1e-1, 1000))
        + list(np.linspace(0.1, 50.0, 1500))
        + list(np.geomspace(50.0, 1e100, 1000))
    )
    results.append(
        audit_unary(
            "lambert_w0_certified",
            lib.rgsafemath_lambert_w0_certified,
            lambda z: mp.lambertw(z, 0),
            xs_w0,
        )
    )

    # 5. Lambert W_{-1} on [-1/e + 1e-15, -1e-300]
    xs_wm1 = (
        [branch, math.nextafter(branch, 0.0)]
        + [-inv_e + d for d in np.geomspace(1e-15, 0.1, 1500)]
        + list(np.linspace(-inv_e + 0.1, -1e-4, 1500))
        + list(-np.geomspace(1e-300, 1e-4, 1500))
    )
    results.append(
        audit_unary(
            "lambert_wm1_certified",
            lib.rgsafemath_lambert_wm1_certified,
            lambda z: mp.lambertw(z, -1),
            xs_wm1,
        )
    )

    # 6. phi1 on [-50, 50]
    xs_phi = (
        list(np.linspace(-50.0, -0.5, 1000))
        + list(-np.geomspace(1e-16, 0.5, 1000))
        + [0.0]
        + list(np.geomspace(1e-16, 0.5, 1000))
        + list(np.linspace(0.5, 50.0, 1000))
    )
    results.append(
        audit_unary(
            "phi1_certified",
            lib.rgsafemath_phi1_certified,
            lambda x: mp.mpf(1) if x == 0 else mp.expm1(x) / x,
            xs_phi,
        )
    )

    # 7. phi2 on [-50, 50]
    results.append(
        audit_unary(
            "phi2_certified",
            lib.rgsafemath_phi2_certified,
            lambda x: mp.mpf("0.5") if x == 0 else (mp.expm1(x) - x) / (x * x),
            xs_phi,
        )
    )

    # 8. sinpi on [-1e6, 1e6]
    xs_trig = (
        list(np.linspace(-4.0, 4.0, 2001))
        + [float(k) for k in range(-20, 21)]
        + [float(k) + 0.5 for k in range(-20, 21)]
        + list(np.geomspace(1e-12, 1e6, 1500))
        + list(-np.geomspace(1e-12, 1e6, 1500))
        + [math.ldexp(1.0, k) for k in range(0, 54)]
        + [-math.ldexp(1.0, k) for k in range(0, 54)]
    )
    results.append(
        audit_unary(
            "sinpi_certified",
            lib.rgsafemath_sinpi_certified,
            lambda x: mp.sinpi(x),
            xs_trig,
        )
    )

    # 9. cospi on [-1e6, 1e6]
    results.append(
        audit_unary(
            "cospi_certified",
            lib.rgsafemath_cospi_certified,
            lambda x: mp.cospi(x),
            xs_trig,
        )
    )

    # 10. log_add_exp_certified
    rng = np.random.default_rng(42)
    pairs = (
        [(1000.0, 1000.0), (-1000.0, -1000.0), (0.0, -1e-12), (500.0, 500.0 - 1e-10)]
        + [(float(a), float(b)) for a, b in rng.uniform(-700.0, 700.0, size=(3000, 2))]
    )
    max_u = 0.0
    worst_pair = [0.0, 0.0]
    gt_051 = 0
    gt_100 = 0
    for a, b in pairs:
        got = lib.rgsafemath_log_add_exp_certified(a, b)
        ma, mb = mp.mpf(a), mp.mpf(b)
        hi = max(ma, mb)
        lo = min(ma, mb)
        ex = hi + mp.log1p(mp.exp(lo - hi))
        u = ulp_err(got, ex)
        if u > max_u:
            max_u = u
            worst_pair = [a, b]
        if u > 0.51:
            gt_051 += 1
        if u > 1.0:
            gt_100 += 1
    results.append(
        {
            "kernel": "log_add_exp_certified",
            "n_points": len(pairs),
            "max_ulp": round(max_u, 6),
            "worst_x": worst_pair,
            "gt_051_ulp": gt_051,
            "gt_100_ulp": gt_100,
        }
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps({"precision_bits": 216, "audits": results}, indent=2) + "\n")
    for r in results:
        print(
            f"{r['kernel']:24s}  n={r['n_points']:5d}  max_ulp={r['max_ulp']:8.5f}  "
            f">0.51={r['gt_051_ulp']:4d}  >1.0={r['gt_100_ulp']:4d}  worst={r['worst_x']}"
        )
    if any(r["max_ulp"] > 1.0 for r in results):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
