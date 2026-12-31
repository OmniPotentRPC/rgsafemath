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

`hard_cases.json` holds these entries per kernel:

    max_ulp      the documented largest error
    inputs       where `sweep_hard_cases.c` found the largest errors of this and earlier versions
    published    inputs from two collections of others, for the functions that they have

The published inputs are those where other libraries have their largest errors, from
Gladman, Innocente, Mather, Ozaki and Zimmermann, "Accuracy of Mathematical Functions in
Single, Double, Double Extended, and Quadruple Precision", August 2026,
https://members.loria.fr/PZimmermann/papers/accuracy.pdf, and ten results per function that
lie closest to the middle of two binary64 numbers, from https://core-math.gitlabpages.inria.fr.

This script evaluates each kernel at its inputs with 256-bit mpmath arithmetic and writes
one row per input to `crates/rgsafemath-core/tests/data/hard_cases.tsv`:

    kernel    x    y = nearest binary64 of f(x)    (f(x) - y) / ulp(y)    max_ulp

The three numbers after the kernel are binary64 bit patterns in hexadecimal.

`verify_ulp.py`, `audit_v020_binary_ulp.py` and `statistics_oracles.py` import from here.

Usage:
    hard_case_oracles.py            write the table
    hard_case_oracles.py --check    fail if the stored table differs
"""

from __future__ import annotations

import argparse
import functools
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


def ln_gamma(x: mp.mpf) -> mp.mpf:
    """`ln|Gamma(x)|`, with 128 more bits for the neighbours of its zeros."""
    with mp.extraprec(128):
        if x > 0:
            return mp.loggamma(x)
        return mp.log(mp.pi / abs(x * mp.sinpi(x))) - mp.loggamma(-x)


def ln_beta(a: mp.mpf, b: mp.mpf) -> mp.mpf:
    """`ln B(a, b)`, with more bits for the cancellation of three large logarithms."""
    with mp.extraprec(128 + max(0, mp.mag(a + b))):
        return mp.loggamma(a) + mp.loggamma(b) - mp.loggamma(a + b)


def beta_density(a: mp.mpf, b: mp.mpf, x: mp.mpf, y: mp.mpf) -> mp.mpf:
    """`x^a y^b / B(a, b)`."""
    return mp.exp(a * mp.log(x) + b * mp.log(y) - ln_beta(a, b))


def beta_series(a: mp.mpf, b: mp.mpf, x: mp.mpf) -> mp.mpf:
    """`I_x(a, b) / beta_density` as a series with positive terms, https://dlmf.nist.gov/8.17.E8."""
    total = term = mp.mpf(1)
    k = 0
    while term > total * mp.eps:
        term *= (a + b + k) * x / (a + 1 + k)
        total += term
        k += 1
    return total / a


def beta_fraction(a: mp.mpf, b: mp.mpf, x: mp.mpf) -> mp.mpf | None:
    """The same as a continued fraction, https://dlmf.nist.gov/8.17.E22, or `None` where 4000
    terms do not suffice."""
    value = c = mp.mpf(1)
    d = mp.mpf(0)
    for k in range(1, 4000):
        m = k // 2
        if k % 2:
            term = -(a + m) * (a + b + m) * x / ((a + 2 * m) * (a + 2 * m + 1))
        else:
            term = m * (b - m) * x / ((a + 2 * m - 1) * (a + 2 * m))
        d = 1 / (1 + term * d)
        c = 1 + term / c
        value *= c * d
        if abs(c * d - 1) < mp.eps:
            return 1 / (a * value)
    return None


def beta_quadrature(a: mp.mpf, b: mp.mpf, x: mp.mpf) -> mp.mpf:
    """The same as an integral over `ln(t / (1 - t))`."""
    n, precision = a + b, mp.mp.prec

    def integrand(s: mp.mpf) -> mp.mpf:
        with mp.workprec(precision):
            return mp.exp(-a * s - n * mp.log1p(x * mp.expm1(-s)))

    with mp.workprec(320):
        end = 1 / mp.sqrt(n * x * (1 - x))
        while integrand(end) > mp.ldexp(1, -400):
            end *= 2
        # The error estimate of `mp.quad` is absolute, so the integral must not be tiny.
        scaled = mp.quad(lambda r: integrand(end * r), [0, 0.0625, 0.125, 0.25, 0.5, 1])
        return end * scaled


def beta_tails(a: mp.mpf, b: mp.mpf, u: mp.mpf, v: mp.mpf) -> tuple[mp.mpf, mp.mpf]:
    """`I_x(a, b)` and `I_y(b, a)` for `x = u / (u + v)` and `y = v / (u + v)`, both with a small
    relative error. The arguments count as exact."""
    if u == 0 or v == 0:
        return (mp.mpf(0), mp.mpf(1)) if u == 0 else (mp.mpf(1), mp.mpf(0))
    if u > v:
        upper, lower = beta_tails(b, a, v, u)
        return lower, upper
    with mp.extraprec(128 + 2 * max(0, mp.mag(a + b))):
        x, y = u / (u + v), v / (u + v)
        density = beta_density(a, b, x, y)
        if b * x < 1000 and (b * x <= a * y or -mp.mag(density) <= 1200):
            # The complement of the series loses the bits by which the other tail is below 1.
            # The density measures them. A tail below 2^-1200 is 0 for a binary64 number.
            with mp.extraprec(min(max(0, -mp.mag(density)), 1200)):
                x, y = u / (u + v), v / (u + v)
                lower = beta_density(a, b, x, y) * beta_series(a, b, x)
                return min(lower, mp.mpf(1)), max(mp.mpf(0), 1 - lower)
        below_mean = b * x <= a * y
        side = (a, b, x) if below_mean else (b, a, y)
        integral = beta_fraction(*side)
        if integral is None:
            integral = beta_quadrature(*side)
        tail = density * integral
        return (tail, 1 - tail) if below_mean else (1 - tail, tail)


@functools.lru_cache(maxsize=None)  # one evaluation for the rows of both tails
def beta_inc(a: mp.mpf, b: mp.mpf, x: mp.mpf, y: mp.mpf) -> tuple[mp.mpf, mp.mpf]:
    """Both tails for binary64 arguments. The smaller one of `x` and `y` is exact."""
    small = min(x, y)
    with mp.extraprec(-mp.mag(small) if small else 0):
        return beta_tails(a, b, *((x, 1 - x) if x <= y else (1 - y, y)))


@functools.lru_cache(maxsize=None)  # one evaluation for the rows of both parts
def beta_quantile(a: mp.mpf, b: mp.mpf, p: mp.mpf, q: mp.mpf) -> tuple[mp.mpf, mp.mpf]:
    """`x` and `1 - x` with `I_x(a, b) = p` for binary64 arguments. The smaller one of `p` and
    `q` is exact.

    Newton's method for `s = ln(x / (1 - x))` on the logarithm of the lower tail, which is a
    concave function. It ascends to the root from a point below it."""
    if p > q:
        y, x = beta_quantile(b, a, q, p)
        return x, y
    if p == 0:
        return mp.mpf(0), mp.mpf(1)
    with mp.extraprec(128 + max(0, -mp.mag(a), -mp.mag(b), mp.mag(a + b))):
        # About the standard deviation of s
        width = mp.sqrt(1 / a**2 + 1 / a + 1 / b**2 + 1 / b)
        s, step = mp.log(a / b), width
        while beta_tails(a, b, mp.exp(s), mp.mpf(1))[0] > p:
            s -= step
            step *= 2
        while abs(step) > mp.ldexp(min(width, 1), -140):
            odds = mp.exp(s)
            x, y = odds / (1 + odds), 1 / (1 + odds)
            tail = beta_tails(a, b, odds, mp.mpf(1))[0]
            step = mp.log(p / tail) * tail / beta_density(a, b, x, y)
            s += step
        odds = mp.exp(s)
        return odds / (1 + odds), 1 / (1 + odds)


def gamma_density(a: mp.mpf, x: mp.mpf) -> mp.mpf:
    """`x^a exp(-x) / Gamma(a)`."""
    return mp.exp(a * mp.log(x) - x - mp.loggamma(a))


def gamma_series(a: mp.mpf, x: mp.mpf) -> mp.mpf:
    """`P(a, x) / gamma_density` as a series with positive terms, https://dlmf.nist.gov/8.7.E1."""
    total = term = mp.mpf(1)
    n = 0
    while term > total * mp.eps:
        n += 1
        term *= x / (a + n)
        total += term
    return total / a


def gamma_quadrature(a: mp.mpf, x: mp.mpf) -> mp.mpf:
    """The tail on the side of `x` away from the mean `a`, divided by `gamma_density`, as an
    integral over `ln(t)`."""
    sign, precision = (-1 if x <= a else 1), mp.mp.prec

    def integrand(s: mp.mpf) -> mp.mpf:
        with mp.workprec(precision):
            return mp.exp(sign * a * s - x * mp.expm1(sign * s))

    with mp.workprec(320):
        end = 1 / (abs(a - x) + mp.sqrt(x))
        while integrand(end) > mp.ldexp(1, -400):
            end *= 2
        # The error estimate of `mp.quad` is absolute, so the integral must not be tiny.
        scaled = mp.quad(lambda r: integrand(end * r), [0, 0.0625, 0.125, 0.25, 0.5, 1])
        return end * scaled


@functools.lru_cache(maxsize=None)  # one evaluation for the rows of both tails
def gamma_inc(a: mp.mpf, x: mp.mpf) -> tuple[mp.mpf, mp.mpf]:
    """`P(a, x)` and `Q(a, x)` for binary64 arguments, both with a small relative error."""
    if x == 0 or x == mp.inf:
        return (mp.mpf(0), mp.mpf(1)) if x == 0 else (mp.mpf(1), mp.mpf(0))
    with mp.extraprec(128 + 2 * max(0, mp.mag(a), mp.mag(x))):
        density = gamma_density(a, x)
        if x < 1000 and (x <= a or -mp.mag(density) <= 1200):
            # The complement of the series loses the bits by which the other tail is below 1.
            # The density measures them. A tail below 2^-1200 is 0 for a binary64 number.
            with mp.extraprec(min(max(0, -mp.mag(density)), 1200)):
                lower = gamma_density(a, x) * gamma_series(a, x)
                return min(lower, mp.mpf(1)), max(mp.mpf(0), 1 - lower)
        tail = density * gamma_quadrature(a, x)
        return (tail, 1 - tail) if x <= a else (1 - tail, tail)


def student_t_sf(t: mp.mpf, nu: mp.mpf) -> mp.mpf:
    if t < 0:
        return 1 - student_t_sf(-t, nu)
    with mp.extraprec(128 + 2 * max(0, mp.mag(t) if t else 0)):
        return beta_tails(nu / 2, mp.mpf(1) / 2, nu, t * t)[0] / 2


def student_t_isf(q: mp.mpf, nu: mp.mpf) -> mp.mpf:
    """The `t` with `student_t_sf(t, nu) = q`, infinite above the largest binary64 number.

    Newton's method for `ln t` on the logarithm of the tail, which is a concave function. The
    start value is an upper bound, because `I_x(a, 1/2) <= x^a`, and the iteration descends."""
    half, largest = mp.mpf(1) / 2, mp.ldexp(1, 1024)
    if q == half:
        return mp.mpf(0)
    if q > half:
        return -student_t_isf(1 - q, nu)
    if q == 0 or student_t_sf(largest, nu) >= q:
        return mp.inf
    t = min(largest, mp.sqrt(nu * mp.expm1(-2 * mp.log(2 * q) / nu)))
    goal = mp.mp.prec + 128  # for the neighbours of the zero at 1/2
    for precision in (192, goal):
        with mp.workprec(precision):
            step = mp.mpf(1)
            while abs(step) > mp.ldexp(1, -precision // 2 + 56):
                s = nu + t * t
                tail, density = student_t_sf(t, nu), beta_density(half, nu / 2, t * t / s, nu / s)
                step = mp.log(tail / q) * tail / density
                t *= mp.exp(step)
    return t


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
    "log2_certified": lambda x: mp.log(x, 2),
    "log10_certified": mp.log10,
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
    "erfcx_deriv_certified": erfcx_deriv,
    "lambert_w0_certified": lambda z: mp.lambertw(z, 0).real,
    "lambert_wm1_certified": lambda z: mp.lambertw(z, -1).real,
    "phi1_certified": lambda x: mp.expm1(x) / x if x else mp.mpf(1),
    "phi2_certified": lambda x: (mp.expm1(x) - x) / (x * x) if x else mp.mpf(1) / 2,
    "sinpi_certified": mp.sinpi,
    "cospi_certified": mp.cospi,
    "sin_certified": mp.sin,
    "cos_certified": mp.cos,
    "tan_certified": mp.tan,
    "sinh_certified": mp.sinh,
    "cosh_certified": mp.cosh,
    "tanh_certified": mp.tanh,
    "asinh_certified": mp.asinh,
    "acosh_certified": mp.acosh,
    "atanh_certified": mp.atanh,
    # `mp.cbrt` of a negative number is its principal root, which is complex.
    "cbrt_certified": lambda x: mp.sign(x) * mp.cbrt(abs(x)),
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
    """Round once to the nearest binary64. A negative number that is too small gives -0.0.

    A magnitude of at least 2^1024 is an infinity. `math.ldexp` raises
    `OverflowError` for that conversion, and the table has to keep the argument.
    """
    if not mp.isfinite(v):
        if mp.isnan(v):
            return math.nan
        return math.inf if v > 0 else -math.inf
    if mp.fabs(v) >= mp.power(2, 1024):
        return math.inf if v > 0 else -math.inf
    places = int(mp.nint(mp.ldexp(abs(v), -last_place(v))))
    return math.copysign(math.ldexp(places, last_place(v)), -1.0 if v < 0 else 1.0)


def ulp_error(got: float, exact: mp.mpf) -> float:
    """`|got - exact|` in units of the last binary64 place of `exact`."""
    if got == exact:
        return 0.0
    if exact == 0 or not math.isfinite(got):
        return math.inf
    return float(abs(got - exact) / mp.ldexp(1, last_place(exact)))


def hard_cases() -> dict[str, dict]:
    """The largest error and all inputs of each kernel in `hard_cases.json`, as numbers."""
    cases = json.loads((SCRIPT_DIR / "hard_cases.json").read_text(encoding="utf-8"))
    return {
        kernel: {
            "max_ulp": case["max_ulp"],
            "inputs": [from_bits(b) for b in case["inputs"] + case.get("published", [])],
        }
        for kernel, case in cases.items()
    }


def table_row(function: str, arguments: Iterable[float], exact: mp.mpf, *more: object) -> str:
    """The arguments, the binary64 number nearest to `exact`, the remainder in ulps, and
    `more` as decimal text."""
    y = nearest(exact)
    if math.isfinite(y):
        remainder = nearest((exact - y) / math.ulp(y))
    else:
        # An infinite or NaN result has no last place. The remainder is zero when
        # the function returns that same non-finite value.
        remainder = 0.0
    numbers = (*arguments, y, remainder)
    return "\t".join((function, *map(to_bits, numbers), *map(str, more))) + "\n"


def table() -> str:
    return "".join(
        table_row(kernel, [x], mp.mpf(EXACT[kernel](mp.mpf(x))), case["max_ulp"])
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
