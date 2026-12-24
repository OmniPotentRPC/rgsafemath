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

`verify_ulp.py`, `audit_v020_binary_ulp.py` and `statistics_oracles.py` import from here.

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
from collections.abc import Callable, Iterable
from pathlib import Path

import mpmath as mp

mp.mp.prec = 256

SCRIPT_DIR = Path(__file__).resolve().parent
DATA = SCRIPT_DIR.parents[1] / "crates" / "rgsafemath-core" / "tests" / "data"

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


def ln_beta(a: mp.mpf, b: mp.mpf) -> mp.mpf:
    """`ln B(a, b)`, with more bits for the cancellation of three large logarithms."""
    with mp.extraprec(128 + max(0, mp.mag(a + b))):
        return mp.loggamma(a) + mp.loggamma(b) - mp.loggamma(a + b)


def ln_gamma(x: mp.mpf) -> mp.mpf:
    """`ln|Gamma(x)|`, with 128 more bits for the neighbours of its zeros."""
    with mp.extraprec(128):
        if x > 0:
            return mp.loggamma(x)
        return mp.log(mp.pi / abs(x * mp.sinpi(x))) - mp.loggamma(-x)


def normal_sf(x: mp.mpf) -> mp.mpf:
    # Without gmpy2, mp.erfc fails if x^2 exceeds the largest binary64 number. The limit
    # leaves the value at 0 or 1 to far more than the working precision.
    limit = mp.mpf(1e10)
    return mp.erfc(max(-limit, min(x, limit)) / mp.sqrt(2)) / 2


def normal_pdf(x: mp.mpf) -> mp.mpf:
    return mp.exp(-x * x / 2) / mp.sqrt(2 * mp.pi)


def normal_isf(q: mp.mpf) -> mp.mpf:
    """The `x` with `normal_sf(x) = q`, by Newton's method on the logarithm of the tail."""
    if q > mp.mpf(1) / 2:
        return -normal_isf(1 - q)
    with mp.extraprec(128):  # for the neighbours of the zero at 1/2
        x = mp.sqrt(-2 * mp.log(2 * q))
        while True:
            tail = normal_sf(x)
            step = mp.log(tail / q) * tail / normal_pdf(x)
            x += step
            if abs(step) <= mp.ldexp(x, -mp.mp.prec // 2 - 8):
                return x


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
    "ln_gamma_certified": ln_gamma,
    "normal_sf_certified": normal_sf,
    "normal_pdf_certified": normal_pdf,
    "normal_quantile_certified": lambda p: -normal_isf(p),
}


def from_bits(bits: str) -> float:
    return struct.unpack("<d", struct.pack("<Q", int(bits, 16)))[0]


def to_bits(x: float) -> str:
    return f"0x{struct.unpack('<Q', struct.pack('<d', x))[0]:016x}"


def last_place(v: mp.mpf) -> int:
    """Exponent of the last binary64 place of `v`, subnormal numbers included."""
    return max(mp.frexp(v)[1] - 53, -1074)


def nearest(v: mp.mpf) -> float:
    """Round once to the nearest binary64.

    A magnitude of at least 2^1024 is an infinity. `math.ldexp` raises
    `OverflowError` for that conversion, and the table has to keep the argument.
    """
    if not mp.isfinite(v):
        if mp.isnan(v):
            return math.nan
        return math.inf if v > 0 else -math.inf
    if mp.fabs(v) >= mp.power(2, 1024):
        return math.inf if v > 0 else -math.inf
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


def table_row(function: str, arguments: Iterable[float], exact: mp.mpf) -> str:
    """The arguments, the binary64 number nearest to `exact`, and the remainder in ulps."""
    y = nearest(exact)
    if math.isfinite(y):
        remainder = nearest((exact - y) / math.ulp(y))
    else:
        # An infinite or NaN result has no last place. The remainder is zero when
        # the function returns that same non-finite value.
        remainder = 0.0
    numbers = (*arguments, y, remainder)
    return "\t".join((function, *map(to_bits, numbers))) + "\n"


def table() -> str:
    return "".join(
        table_row(kernel, [x], mp.mpf(EXACT[kernel](mp.mpf(x))))
        for kernel, case in hard_cases().items()
        for x in case["inputs"]
    )


def table_command(path: Path, rows: Callable[[], str], description: str) -> int:
    """Command line that writes the rows to `path`, or compares them with `--check`."""
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--check", action="store_true", help="compare the stored table")
    args = parser.parse_args()

    text = rows()
    if args.check:
        if path.read_text(encoding="utf-8") != text:
            print(f"{path.name} differs from the derived values", file=sys.stderr)
            return 1
        return 0
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    print(f"wrote {text.count(chr(10))} rows to {path}")
    return 0


if __name__ == "__main__":
    sys.exit(table_command(DATA / "hard_cases.tsv", table, __doc__.splitlines()[0]))
