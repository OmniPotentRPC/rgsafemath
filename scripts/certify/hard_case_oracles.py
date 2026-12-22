#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "mpmath>=1.3",
# ]
# ///
# MIT License
# Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>
"""Exact values of the scalar kernels, and the data of the test `certified_hard_cases.rs`.

`hard_cases.json` holds two entries per kernel: `max_ulp`, the documented largest error,
and `inputs`, where `sweep_hard_cases.c` found the largest errors of this and earlier
versions. This script evaluates each kernel at its inputs with 256-bit mpmath arithmetic
and writes one row per input to `crates/rgsafemath-core/tests/data/hard_cases.tsv`:

    kernel    x    y = nearest binary64 of f(x)    (f(x) - y) / ulp(y)

The three numbers are binary64 bit patterns in hexadecimal.

`verify_ulp.py` and `audit_v020_binary_ulp.py` import `EXACT` and `ulp_error` from here.

Usage:
    hard_case_oracles.py            write the table
    hard_case_oracles.py --check    fail if the stored table differs
"""

from __future__ import annotations

import argparse
import json
import math
import struct
import sys
from pathlib import Path

import mpmath as mp

mp.mp.prec = 256

SCRIPT_DIR = Path(__file__).resolve().parent
TABLE = SCRIPT_DIR.parents[1] / "crates" / "rgsafemath-core" / "tests" / "data" / "hard_cases.tsv"

# Second argument of log_add_exp in the sweep and at the hard cases.
LOG_ADD_EXP_B = 0.015625


def log_add_exp(a: mp.mpf, b: mp.mpf) -> mp.mpf:
    hi, lo = max(a, b), min(a, b)
    return hi + mp.log1p(mp.exp(lo - hi))


def log1mexp(a: mp.mpf) -> mp.mpf:
    # Each form loses relative precision on the other side of ln(2).
    return mp.log(-mp.expm1(-a)) if a < mp.ln2 else mp.log1p(-mp.exp(-a))


def erfcx_deriv(x: mp.mpf) -> mp.mpf:
    if x < 100:
        return 2 * x * mp.exp(x * x) * mp.erfc(x) - 2 / mp.sqrt(mp.pi)
    # The two terms agree in their first 2 log2(x) bits. Use the asymptotic series.
    term = total = mp.mpf(1)
    for k in range(1, 40):
        term *= -(2 * k + 1) / (2 * x * x)
        total += term
    return -total / (x * x * mp.sqrt(mp.pi))


EXACT = {
    "ln_certified": mp.log,
    "ln_reduced": mp.log,
    "ln1p_certified": mp.log1p,
    "log1mexp": log1mexp,
    "log_sinh_positive": lambda x: mp.log(mp.sinh(x)),
    "log_add_exp_certified": lambda x: log_add_exp(x, mp.mpf(LOG_ADD_EXP_B)),
    "exp_certified": mp.exp,
    "expm1_certified": mp.expm1,
    "atan_certified": mp.atan,
    "half_minus_atan_over_pi": lambda t: mp.atan2(1, t) / mp.pi,
    "erf_certified": mp.erf,
    "erfc_certified": mp.erfc,
    "erfcx_certified": lambda x: mp.exp(x * x) * mp.erfc(x),
    "erfcx_deriv": erfcx_deriv,
    "lambert_w0_certified": lambda z: mp.lambertw(z, 0).real,
    "lambert_wm1_certified": lambda z: mp.lambertw(z, -1).real,
    "phi1_certified": lambda x: mp.expm1(x) / x if x else mp.mpf(1),
    "phi2_certified": lambda x: (mp.expm1(x) - x) / (x * x) if x else mp.mpf(1) / 2,
    "sinpi_certified": mp.sinpi,
    "cospi_certified": mp.cospi,
    "sinhc": lambda x: mp.sinh(x) / x if x else mp.mpf(1),
    "sinhc_e": lambda x: (x * mp.cosh(x) - mp.sinh(x)) / x**3 if x else mp.mpf(1) / 3,
}


def from_bits(bits: str) -> float:
    return struct.unpack("<d", struct.pack("<Q", int(bits, 16)))[0]


def to_bits(x: float) -> str:
    return f"0x{struct.unpack('<Q', struct.pack('<d', x))[0]:016x}"


def last_place(v: mp.mpf) -> int:
    """Exponent of the last binary64 place of `v`, subnormal numbers included."""
    return max(mp.frexp(v)[1] - 53, -1074)


def nearest(v: mp.mpf) -> float:
    """Round once to the nearest binary64."""
    return math.ldexp(int(mp.nint(mp.ldexp(v, -last_place(v)))), last_place(v))


def ulp_error(got: float, exact: mp.mpf) -> float:
    """`|got - exact|` in units of the last binary64 place of `exact`."""
    if got == exact:
        return 0.0
    if exact == 0 or not math.isfinite(got):
        return math.inf
    return float(abs(got - exact) / mp.ldexp(1, last_place(exact)))


def hard_cases() -> dict[str, dict]:
    """`hard_cases.json` with the inputs converted to numbers."""
    cases = json.loads((SCRIPT_DIR / "hard_cases.json").read_text(encoding="utf-8"))
    return {
        kernel: {"max_ulp": case["max_ulp"], "inputs": [from_bits(b) for b in case["inputs"]]}
        for kernel, case in cases.items()
    }


def table() -> str:
    lines = []
    for kernel, case in hard_cases().items():
        for x in case["inputs"]:
            exact = mp.mpf(EXACT[kernel](mp.mpf(x)))
            y = nearest(exact)
            remainder = nearest((exact - y) / math.ulp(y))
            lines.append("\t".join((kernel, to_bits(x), to_bits(y), to_bits(remainder))))
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check", action="store_true", help="compare the stored table")
    args = parser.parse_args()

    text = table()
    if args.check:
        if TABLE.read_text(encoding="utf-8") != text:
            print(f"{TABLE.name} differs from the derived values", file=sys.stderr)
            return 1
        return 0
    TABLE.parent.mkdir(parents=True, exist_ok=True)
    TABLE.write_text(text, encoding="utf-8")
    print(f"wrote {text.count(chr(10))} rows to {TABLE}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
