#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# dependencies = ["mpmath>=1.3"]
# ///
# MIT License
# Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>
"""Exact values of the functions of `statistics.rs`, the data of `statistics_oracle.rs`.

The arguments of a function cover its domain: subnormal and huge numbers, random ones in
between, and the neighbours of its zeros, its poles and the limits of its branches. Every
value comes from 256-bit mpmath arithmetic. One row per value goes to
`crates/rgsafemath-core/tests/data/statistics.tsv`:

    function    arguments    y = nearest binary64 of the value    (value - y) / ulp(y)

The numbers are binary64 bit patterns in hexadecimal.

Usage:
    statistics_oracles.py            write the table
    statistics_oracles.py --check    fail if the stored table differs
"""

from __future__ import annotations

import math
import random
import sys
from collections.abc import Callable, Iterator

import mpmath as mp
from hard_case_oracles import (
    DATA,
    ln_beta,
    ln_gamma,
    normal_isf,
    normal_pdf,
    normal_sf,
    table_command,
    table_row,
)

# Distances from a special point, down to the last place of a number near 1.
DISTANCES = [2.0**-k for k in (2, 3, 5, 8, 12, 17, 23, 30, 38, 45, 52)]


def around(*centers: float) -> list[float]:
    return [c + s for c in centers for d in DISTANCES for s in (d, -d) if c + s != c]


def neighbours(*centers: float) -> list[float]:
    """Each number between the two binary64 numbers next to it."""
    return [
        v for c in centers for v in (math.nextafter(c, -math.inf), c, math.nextafter(c, math.inf))
    ]


def root(f: Callable[[float], mp.mpf], lo: float, hi: float) -> float:
    """The last binary64 number before a change of sign of `f` in `(lo, hi)`."""
    sign = mp.sign(f(lo))
    while (mid := (lo + hi) / 2) not in (lo, hi):
        lo, hi = (mid, hi) if mp.sign(f(mid)) == sign else (lo, mid)
    return lo


def ln_gamma_cases() -> Iterator[float]:
    draw = random.Random(1)
    yield from (2.0**-k for k in (1074, 1060, 1022, 500, 100, 61, 60, 59, 40, 20, 10, 5))
    yield from around(1.0, 2.0)
    yield from neighbours(1.5, 2.5, 8.0)
    yield from (draw.uniform(0.0, 40.0) for _ in range(40))
    yield from (1e2, 1e3, 1e5, 1e8, 1e12, 1e16, 1e20, 1e50, 1e100, 1e200, 1e300, 1e305)
    yield float.fromhex("0x1.754d9278b51a7p+1014")  # the last finite value
    yield from (-(2.0**-k) for k in (1074, 1022, 100, 61, 60, 30, 5))
    poles = (-1.0, -2.0, -5.0, -17.0, -18.0, -40.0)
    yield from (x for x in (*around(*poles), *neighbours(*poles)) if x not in poles)
    yield from (draw.uniform(-40.0, 0.0) for _ in range(40))
    yield from (-(10.0**k) - 0.5 for k in (2, 3, 5, 8, 12, 15))
    # Largest errors that sweep_hard_cases.c found between the poles
    yield from (-2.4570739593524173, -2.4569049281514346, -3.4942748771001466)
    yield from (-4.4885059183289959, -8.4996891062697557, -17.432352257708068)
    # ln|Gamma| has two zeros between the poles -n - 1 and -n
    for n in range(2, 18):
        middle = float(mp.findroot(mp.digamma, -n - 0.5))
        yield root(ln_gamma, middle, -n)
        yield root(ln_gamma, middle, -n - 1)


def normal_cases() -> Iterator[float]:
    """Both signs of numbers up to the last ones with a nonzero density and tail."""
    draw = random.Random(2)
    magnitudes = [
        *(2.0**-k for k in (1074, 1022, 100, 61, 60, 59, 40, 20, 10, 5)),
        *neighbours(0.7, 8.3, 38.6),
        *(float(k) for k in range(1, 40)),
        *(draw.uniform(0.0, 5.0) for _ in range(40)),
        *(draw.uniform(5.0, 38.6) for _ in range(40)),
        *(38.4 + 0.02 * k for k in range(10)),
        100.0,
        1e300,
    ]
    yield from (sign * x for x in magnitudes for sign in (1.0, -1.0))


def probability_cases() -> Iterator[float]:
    draw = random.Random(3)
    yield from (2.0**-k for k in (1074, 1073, 1060, 1022, 1021, 600, 300, 100, 54, 53))
    yield from (1e-300, 1e-200, 1e-100, 1e-50, 1e-30, 1e-20, 1e-16, 1e-12, 1e-9, 1e-7, 1e-5)
    # exp(-25), and the other limits of the start values and of the residual
    yield from neighbours(1.3887943864964021e-11, 0.075, 0.25, 0.5, 0.75, 0.925)
    yield from around(0.5)
    yield from (1e-4, 1e-3, 0.005, 0.01, 0.025, 0.05, 0.1, 0.9, 0.95, 0.975, 0.99, 0.995, 0.999)
    yield from (1.0 - 2.0**-k for k in (20, 30, 40, 50, 53))
    yield from (draw.uniform(0.0, 1.0) for _ in range(60))
    yield from (math.ldexp(draw.uniform(0.5, 1.0), -draw.randrange(1022)) for _ in range(60))


def ln_beta_cases() -> Iterator[tuple[float, float]]:
    draw = random.Random(4)
    grid = [
        *(2.0**-k for k in (1074, 1022, 300, 60, 20, 7, 1)),
        *neighbours(1.0, 8.0),
        *(1.5, 2.0, 3.25, 7.5, 9.0, 20.5, 100.0, 1e3, 1e5, 1e8, 1e15),
        *neighbours(2.0**80),
        *(1e50, 1e100, 2.0**1000, 1e305),
    ]
    yield from ((a, b) for i, b in enumerate(grid) for a in grid[: i + 1])
    yield from ((a, sys.float_info.max) for a in grid)
    yield from ((draw.uniform(0.0, 10.0), draw.uniform(0.0, 10.0)) for _ in range(60))
    # The two numbers around the curve B(a, b) = 1
    for a in (0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0 - 2.0**-10, 1.0 - 2.0**-30):
        b = root(lambda x, a=a: ln_beta(mp.mpf(a), mp.mpf(x)), 1.0, 1e14)
        yield from ((a, x) for x in (b, math.nextafter(b, math.inf)))


def beta_inc_cases() -> Iterator[tuple[float, float, float, float]]:
    """`(a, b, x, y)` with `y` the binary64 complement of `x`."""
    draw = random.Random(5)
    parameters = (1e-6, 0.25, 0.5, 1.0, 1.5, 2.5, 8.0, 20.0, 100.0)
    xs = (0.0, 1e-6, 0.01, 0.2, 0.3, 0.4, 0.5, 0.8, 0.85, 0.9, 1.0)
    for a in parameters:
        for b in parameters:
            if a > b:
                continue
            for x in xs:
                y = 1.0 - x
                yield (a, b, x, y)
    for _ in range(40):
        a = math.exp(draw.uniform(math.log(1e-3), math.log(50.0)))
        b = math.exp(draw.uniform(math.log(1e-3), math.log(50.0)))
        x = draw.random()
        yield (a, b, x, 1.0 - x)


def student_sf_cases() -> Iterator[tuple[float, float]]:
    draw = random.Random(6)
    nus = (1.0, 2.0, 4.0, 0.5, 3.5, 7.5, 30.0, 100.0, 1e4)
    ts = (0.0, 0.1, 0.5, 1.0, 1.5, 2.0, 5.0, 10.0, 100.0)
    for nu in nus:
        for t in ts:
            yield (t, nu)
            if t != 0.0:
                yield (-t, nu)
    for _ in range(40):
        yield (draw.uniform(-8.0, 8.0), math.exp(draw.uniform(math.log(0.2), math.log(200.0))))


def student_quantile_cases() -> Iterator[tuple[float, float]]:
    draw = random.Random(7)
    nus = (1.0, 2.0, 4.0, 0.5, 7.5, 30.0)
    ps = (0.0, 1e-6, 0.01, 0.1, 0.25, 0.5, 0.75, 0.9, 0.99, 1.0 - 1e-6, 1.0)
    for nu in nus:
        for p in ps:
            yield (p, nu)
    for _ in range(20):
        yield (draw.random(), math.exp(draw.uniform(math.log(0.5), math.log(40.0))))


def rows() -> str:
    def beta_lo(a: mp.mpf, b: mp.mpf, x: mp.mpf, y: mp.mpf) -> mp.mpf:
        # `y` is the caller's `1 - x`. It repairs a logarithm; it is not a second
        # limit. `I_y` differs from `1 - I_x` when `x + y` is 1 only after rounding.
        del y
        return mp.betainc(a, b, 0, x, regularized=True)

    def beta_hi(a: mp.mpf, b: mp.mpf, x: mp.mpf, y: mp.mpf) -> mp.mpf:
        return 1 - beta_lo(a, b, x, y)

    def student_sf(t: mp.mpf, nu: mp.mpf) -> mp.mpf:
        if t == 0:
            return mp.mpf("0.5")
        x = nu / (nu + t * t)
        tail = mp.betainc(nu / 2, mp.mpf("0.5"), 0, x, regularized=True) / 2
        return tail if t > 0 else 1 - tail

    def student_quantile(p: mp.mpf, nu: mp.mpf) -> mp.mpf:
        if p == 0:
            return -mp.inf
        if p == 1:
            return mp.inf
        if p == mp.mpf("0.5"):
            return mp.mpf(0)
        q = 1 - p if p > mp.mpf("0.5") else p
        lo, hi = mp.mpf(0), mp.mpf(1)
        for _ in range(200):
            if student_sf(hi, nu) <= q:
                break
            lo = hi
            hi *= 2
        else:
            return mp.inf if p > mp.mpf("0.5") else -mp.inf
        # One binade, then enough bisections to fix the binary64 result.
        for _ in range(80):
            mid = (lo + hi) / 2
            if mid == lo or mid == hi:
                break
            if student_sf(mid, nu) > q:
                lo = mid
            else:
                hi = mid
        value = (lo + hi) / 2
        return value if p > mp.mpf("0.5") else -value

    tables = (
        ("ln_gamma", ln_gamma, ln_gamma_cases),
        ("normal_sf", normal_sf, normal_cases),
        ("normal_pdf", normal_pdf, normal_cases),
        ("normal_isf", normal_isf, probability_cases),
        ("ln_beta", ln_beta, ln_beta_cases),
        ("beta_inc_lo", beta_lo, beta_inc_cases),
        ("beta_inc_hi", beta_hi, beta_inc_cases),
        ("student_t_sf", student_sf, student_sf_cases),
        ("student_t_quantile", student_quantile, student_quantile_cases),
    )
    return "".join(
        table_row(name, x, exact(*map(mp.mpf, x)))
        for name, exact, cases in tables
        for x in (case if isinstance(case, tuple) else (case,) for case in cases())
    )


if __name__ == "__main__":
    sys.exit(table_command(DATA / "statistics.tsv", rows, __doc__.splitlines()[0]))
