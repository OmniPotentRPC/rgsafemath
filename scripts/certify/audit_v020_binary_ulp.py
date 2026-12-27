#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# dependencies = ["mpmath>=1.3", "numpy>=1.26"]
# ///
# MIT License
# Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>
"""Accuracy audit of the compiled C library: the special functions, the circular and hyperbolic
functions of `circular.rs` and `hyperbolic.rs`, and the cube root.

Each kernel runs on a fixed grid, and again on its inputs in `hard_cases.json`, where
`sweep_hard_cases.c` found the largest errors. The exact values have 256 bits.

Usage:
    audit_v020_binary_ulp.py [LIBRARY [REPORT]]

Exits with status 1 when a kernel exceeds its `max_ulp` in `hard_cases.json`.
"""

from __future__ import annotations

import ctypes
import json
import math
import sys
from pathlib import Path

import mpmath as mp
import numpy as np
from hard_case_oracles import EXACT, LOG_ADD_EXP_B, hard_cases, log_add_exp, ulp_error

geom, lin = np.geomspace, np.linspace
INV_E = float(mp.exp(-1))
BRANCH = math.nextafter(-INV_E, 0.0)
NEAR_BRANCH = [BRANCH, math.nextafter(BRANCH, 0.0), *(geom(1e-15, 0.1, 1500) - INV_E)]
PHI_GRID = [
    *lin(-50.0, -0.5, 1000),
    *-geom(1e-16, 0.5, 1000),
    0.0,
    *geom(1e-16, 0.5, 1000),
    *lin(0.5, 50.0, 1000),
]
TRIG_GRID = [
    *lin(-4.0, 4.0, 2001),
    *(k + 0.5 * half for half in (0, 1) for k in range(-20, 21)),
    *geom(1e-12, 1e6, 1500),
    *-geom(1e-12, 1e6, 1500),
    *(sign * 2.0**k for sign in (1, -1) for k in range(54)),
]
# The last tail and the last density above 0 are at 38.48 and 38.57.
NORMAL_GRID = [
    *lin(-8.3, 0.0, 1000),
    *geom(1e-12, 0.7, 500),
    *lin(0.7, 38.0, 3000),
    *lin(38.0, 38.6, 500),
]
SINHC_GRID = [*geom(1e-8, 1.0, 1500), *lin(1.0, 715.0, 2500)]
# Angles in radians: multiples of pi / 4 and their neighbours, and both reductions, which
# meet at 2^30.
ANGLE_GRID = [
    *lin(-10.0, 10.0, 2001),
    *(math.nextafter(k * math.pi / 4, side) for k in range(-40, 41) for side in (-99.0, 99.0)),
    *geom(1e-300, 1e300, 3000),
    *(math.ldexp(1.0 + k / 64, 30) for k in range(-32, 64)),
]
HYPERBOLIC_GRID = [
    *geom(1e-300, 1e-3, 500),
    *lin(-4.0, 4.0, 2001),
    *lin(-710.4, 710.4, 1500),
]

GRIDS = {
    "erfcx_certified": [
        0.0,
        *geom(1e-12, 1e-1, 1000),
        *lin(0.1, 30.0, 4000),
        *geom(30.0, 1e150, 2000),
    ],
    # The last value above 0 is at 4.77e161.
    "erfcx_deriv_certified": [
        *lin(-26.55, 0.0, 2000),
        *-geom(1e-300, 1e-1, 500),
        *geom(1e-300, 1e-1, 1000),
        *lin(0.1, 30.0, 4000),
        *geom(30.0, 4.77e161, 2000),
    ],
    # Below x = 10 the two terms of the derivative cancel.
    "erfcx_deriv": [*lin(10.0, 30.0, 2000), *geom(30.0, 1e150, 2000)],
    "erfc_certified": [
        *lin(-5.0, 0.0, 500),
        *geom(1e-12, 0.5, 500),
        *lin(0.5, 26.5, 3000),
        *lin(26.5, 27.25, 1000),  # includes the subnormal results
    ],
    "erf_certified": [
        *lin(-6.0, -0.5, 2000),
        *-geom(1e-15, 0.5, 1000),
        0.0,
        *geom(1e-15, 0.5, 1000),
        *lin(0.5, 6.0, 2000),
    ],
    "lambert_w0_certified": [
        *NEAR_BRANCH,
        *lin(0.1 - INV_E, -1e-6, 1000),
        *-geom(1e-15, 1e-6, 500),
        0.0,
        *geom(1e-15, 1e-1, 1000),
        *lin(0.1, 50.0, 1500),
        *geom(50.0, 1e100, 1000),
    ],
    "lambert_wm1_certified": [
        *NEAR_BRANCH,
        *lin(0.1 - INV_E, -1e-4, 1500),
        *-geom(1e-300, 1e-4, 1500),
    ],
    "phi1_certified": PHI_GRID,
    "phi2_certified": PHI_GRID,
    "sinpi_certified": TRIG_GRID,
    "cospi_certified": TRIG_GRID,
    "sinhc": SINHC_GRID,
    "sinhc_e": SINHC_GRID,
    "sin_certified": ANGLE_GRID,
    "cos_certified": ANGLE_GRID,
    "tan_certified": ANGLE_GRID,
    "sinh_certified": HYPERBOLIC_GRID,
    "cosh_certified": HYPERBOLIC_GRID,
    "tanh_certified": [*geom(1e-300, 1e-3, 500), *lin(-20.0, 20.0, 3001), math.inf, -math.inf],
    "asinh_certified": [*geom(1e-300, 1e300, 2500), *lin(-10.0, 10.0, 1501)],
    "acosh_certified": [*(1.0 + geom(1e-15, 9.0, 2000)), *geom(10.0, 1e300, 1500)],
    "atanh_certified": [
        *geom(1e-300, 1e-3, 500),
        *lin(-0.999, 0.999, 2001),
        *(1.0 - geom(1e-15, 1e-3, 500)),
    ],
    "cbrt_certified": [*geom(5e-324, 1.7e308, 2500), *lin(-10.0, 10.0, 1501)],
    # The result crosses 0 at asinh(1) = 0.881, where no relative bound holds.
    "log_sinh_positive": [
        *geom(1e-12, 0.1, 500),
        *lin(0.1, 0.85, 1500),
        *lin(0.92, 30.0, 1500),
        *geom(30.0, 1e300, 500),
    ],
    # Between -18 and -2, the zeros of the function are close to binary64 numbers.
    "ln_gamma_certified": [
        *geom(5e-324, 0.5, 1000),
        *lin(0.5, 3.0, 2000),
        *lin(3.0, 20.0, 1500),
        *geom(20.0, 2.5e305, 1000),
        *-geom(5e-324, 0.5, 500),
        *lin(-0.999, -0.5, 500),
        *lin(-1.999, -1.001, 500),
        *-geom(18.01, 1e12 + 0.5, 1000),  # no integer, which would be a pole
    ],
    "normal_sf_certified": NORMAL_GRID,
    "normal_pdf_certified": NORMAL_GRID,
    "normal_quantile_certified": [
        *geom(5e-324, 1e-3, 2000),
        *lin(1e-3, 0.999, 3000),
        *(1.0 - geom(1e-15, 1e-3, 500)),
    ],
    "log_add_exp_certified": [
        (1000.0, 1000.0),
        (-1000.0, -1000.0),
        (0.0, -1e-12),
        (500.0, 500.0 - 1e-10),
        *np.random.default_rng(42).uniform(-700.0, 700.0, size=(3000, 2)),
    ],
}


def load(library: str) -> dict:
    """The kernels of the C library as functions of `c_double` values."""
    lib = ctypes.CDLL(library)

    def sinhc_pair(index: int):
        def call(x: ctypes.c_double) -> float:
            pair = (ctypes.c_double * 2)()
            lib.rgsafemath_sinhc_pair(x, ctypes.byref(pair), ctypes.byref(pair, 8))
            return pair[index]

        return call

    def erfcx_deriv(x: ctypes.c_double) -> float:
        y, slope = ctypes.c_double(kernels["erfcx_certified"](x)), ctypes.c_double()
        lib.rgsafemath_erfcx_deriv_slice(
            ctypes.byref(x), ctypes.byref(y), ctypes.byref(slope), ctypes.c_size_t(1)
        )
        return slope.value

    kernels = {"erfcx_deriv": erfcx_deriv, "sinhc": sinhc_pair(0), "sinhc_e": sinhc_pair(1)}
    for name in GRIDS.keys() - kernels.keys():
        kernels[name] = getattr(lib, f"rgsafemath_{name}")
        kernels[name].restype = ctypes.c_double
    return kernels


def audit(label: str, kernel, exact, inputs: list) -> dict:
    """Largest error over `inputs`, a list of numbers or of argument tuples."""
    points = [np.atleast_1d(x).tolist() for x in inputs]
    errors = [
        ulp_error(kernel(*map(ctypes.c_double, x)), mp.mpf(exact(*map(mp.mpf, x)))) for x in points
    ]
    worst = max(range(len(points)), key=errors.__getitem__)
    row = {
        "kernel": label,
        "n_points": len(points),
        "max_ulp": round(errors[worst], 6),
        "worst_x": points[worst] if len(points[worst]) > 1 else points[worst][0],
        "gt_051_ulp": sum(e > 0.51 for e in errors),
        "gt_100_ulp": sum(e > 1.0 for e in errors),
    }
    print(
        f"{label:36s}  n={row['n_points']:5d}  max_ulp={row['max_ulp']:8.6f}  "
        f">0.51={row['gt_051_ulp']:4d}  >1.0={row['gt_100_ulp']:4d}  worst={row['worst_x']}",
        flush=True,
    )
    return row


def main() -> int:
    library = sys.argv[1] if len(sys.argv) > 1 else "target/release/librgsafemath.so"
    report = Path(
        sys.argv[2] if len(sys.argv) > 2 else "scripts/certify/v020_binary_ulp_audit.json"
    )
    kernels = load(library)
    cases = hard_cases()

    audits, failed = [], False
    for name, grid in GRIDS.items():
        exact, hard = EXACT[name], cases[name]["inputs"]
        if name == "log_add_exp_certified":
            exact, hard = log_add_exp, [(x, LOG_ADD_EXP_B) for x in hard]
        for label, inputs in ((name, grid), (f"{name} (hard cases)", hard)):
            row = audit(label, kernels[name], exact, inputs)
            audits.append(row)
            if row["max_ulp"] > cases[name]["max_ulp"]:
                print(f"{label}: above {cases[name]['max_ulp']} ULP", file=sys.stderr)
                failed = True

    report.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps({"precision_bits": mp.mp.prec, "audits": audits}, indent=2)
    report.write_text(text + "\n", encoding="utf-8")
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
