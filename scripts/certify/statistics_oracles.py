#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# dependencies = ["mpmath>=1.3"]
# ///
# MIT License
# Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>
"""Exact values for `statistics_oracle.rs`: the functions of `statistics.rs`, pow and hypot.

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

import itertools
import math
import random
import sys
from collections.abc import Callable, Iterator

import mpmath as mp
from hard_case_oracles import (
    DATA,
    beta_inc,
    beta_quantile,
    gamma_inc,
    ln_beta,
    ln_gamma,
    nearest,
    normal_isf,
    normal_pdf,
    normal_sf,
    student_t_isf,
    student_t_sf,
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
    # Largest errors that sweep_statistics.c found
    yield from ((1.4898113093547423, 5.0789519149686209), (1.4018325471274895, 1.4329229953889471))


def log_uniform(draw: random.Random, lo: float, hi: float) -> float:
    # The arguments are part of the reference data. Platform log and exp
    # can differ by an ulp even when the random draws are identical.
    x = draw.uniform(float(mp.log(lo)), float(mp.log(hi)))
    return float(mp.exp(x))


def beta_inc_cases() -> Iterator[tuple[float, float, float, float]]:
    """`(a, b, x, y)` with `y` the binary64 complement of `x`, so that the smaller one is exact."""
    draw = random.Random(5)

    def placed(a: float, b: float, distance: float) -> tuple[float, float, float, float]:
        """`x` at a distance from the mean in standard deviations, taken for `ln x`."""
        z = distance * math.sqrt(b / a / (a + b + 1))
        ratio = float(mp.exp(max(-600.0, min(z, 600.0))))
        x = max(1e-300, min(a / (a + b) * ratio, 1 - 2.0**-20))
        return a, b, x, 1.0 - x

    grid = (1e-300, 1e-6, 0.25, 1.0, 2.5, 8.0, 12.0, 100.0, 1e4)
    distances = (-20.0, -3.0, -0.1, 0.5, 4.0, 25.0)
    yield from (placed(a, b, z) for a in grid for b in grid if a <= b for z in distances)
    # The limits of the branches: b x = 3, parameters of 8 and 12, and x / y = 1.3 a / b
    for a in (0.5, *neighbours(8.0)[:2], *neighbours(12.0)[:2]):
        for b in (*neighbours(8.0)[:2], 50.0):
            for x in neighbours(3.0 / b, 1.3 * a / (b + 1.3 * a)):
                yield a, b, x, 1.0 - x
    for a, b in ((1e8, 1e8), (9.0, 1e100), (1e15, 1e60), (1e28, 1e28)):
        yield from (placed(a, b, z) for z in (-30.0, -2.0, 0.5, 5.0))
    yield from (placed(2.0**800, 3 * 2.0**800, z) for z in (0.0, 1e120))
    # Tails down to the smallest numbers, for an x far below the mean
    yield from ((a, b, x, 1.0) for a, b, x in ((0.5, 1e270, 1e-270), (4.0, 0.5, 1e-80)))
    yield from ((2.5, 0.5, x, 1.0 - x) for x in (0.0, 1e-100, 1.0))
    # A parameter below 2^-900 or next to it, together with one of any size
    xs = itertools.cycle((1e-250, 2e-78, 0.4))
    others = (2.0**-1074, 1e-290, 1e-200, *neighbours(2.0**-600)[:2], 1e-20, 0.75, 9.0, 6.1e19)
    for a in (2.0**-1074, 1e-295, *neighbours(2.0**-900)[:2]):
        yield from ((a, b, x, 1.0 - x) for b, x in zip(others, xs))
        yield from ((b, a, x, 1.0 - x) for b, x in zip(others, xs))
    for _ in range(60):
        a, b = (log_uniform(draw, 1e-3, 1e4) for _ in range(2))
        yield placed(a, b, draw.uniform(-8.0, 8.0))
    # Largest errors that sweep_statistics.c found, on every branch
    for a, b, x in (
        (0.002868682940100013, 10.923568204089619, 0.26816581466803963),
        (5.8317387378710344e-05, 35.142862357343375, 0.082963313353605461),
        (0.0013149292965958447, 1576764.1424691214, 1.6766056750660481e-06),
        (0.016747194419775374, 5.2876236628762037, 0.4595627415630481),
        (8.5214216337566899, 622.48086179200732, 0.01332891735921808),
        (103.14625005127982, 100.73083773605464, 0.10619608792132171),
        (107.54873474014718, 188050.31686172931, 0.00014659746166036867),
    ):
        yield a, b, x, 1.0 - x


def beta_quantile_cases() -> Iterator[tuple[float, float, float, float]]:
    """`(a, b, p, q)` with `q` the binary64 complement of `p`, so that the smaller one is exact."""
    draw = random.Random(9)
    small = itertools.cycle((2.0**-1074, 1e-300, 1e-100, 1e-20, 1e-6, 0.01, 0.5))

    def from_p(a: float, b: float, p: float) -> tuple[float, float, float, float]:
        return a, b, p, 1.0 - p

    grid = (0.01, 0.25, 1.0, 2.5, 8.0, 12.0, 100.0, 1e4, 1e8, 1e60)
    for a, b in itertools.product(grid, grid):
        yield from (from_p(a, b, p) for p in (next(small), draw.random()))
    for _ in range(60):
        a, b = (log_uniform(draw, 1e-2, 1e4) for _ in range(2))
        yield from_p(a, b, math.ldexp(draw.uniform(0.5, 1.0), -draw.randrange(60)))
    # Both parameters next to 2^60 or above, up to the largest ones
    for a, b in itertools.product((*neighbours(2.0**60)[:2], 1e25, 2.0**900), repeat=2):
        yield from_p(a, b, next(small))
    # The limits of the branches: b x = 3, parameters of 8 and 12, and x = 1/2
    for a, b in itertools.product((0.5, *neighbours(8.0)[:2], *neighbours(12.0)[:2]), (8.0, 50.0)):
        for x in (*neighbours(3.0 / b), 0.5):
            yield from_p(a, b, nearest(beta_inc(*map(mp.mpf, (a, b, x, 1.0 - x)))[0]))
    # A small b. Here 1 - x is in the range of binary64 only for a probability below 745 b.
    ratios = itertools.cycle((0.001, 0.3, 1.0, 4.0, 30.0, 700.0, 800.0))
    for b in (2.0**-1074, 1e-300, *neighbours(2.0**-900)[:2], 1e-200, 1e-60, 1e-20, 1e-9):
        yield from (from_p(a, b, b * next(ratios)) for a in (1e-5, 0.6, 3.0, 40.0, 1e9, 1e80))
    # Two small parameters with ln(x / (1 - x)) = 1 / c
    exponents = (26, 27, 40, 100, 149, 150, 151, 299, 300, 301, 449, 450, 451, 530)
    for m, c in zip(exponents, itertools.cycle((0.0015, 0.01, 0.25, 1.0, 50.0))):
        a, b, p = c * 2.0**-m, c * 2.0 ** (-2 * m), 2.0**-m
        yield from ((a, b, p, 1.0 - p), (b, a, 1.0 - p, p))
    yield from (from_p(3.0, 0.5, p) for p in (0.0, 1.0))
    # Largest errors that sweep_statistics.c found, on every branch
    for a, b, p in (
        (0.048787456105246388, 0.034669467452054792, 0.044633693943663559),
        (0.017254837964582596, 3.0517512956000488, 0.45652743594068013),
        (0.050657633788630266, 197.67882303999036, 0.10011982031377714),
        (6.2181821043203902, 0.14080497879304352, 0.0016034050702817939),
        (5.5645443376014674, 0.0023995055945333025, 1.847664627137738e-05),
        (6.1802746242552127, 4.1240677349478405, 0.25400005291505934),
        (6.9464226148354129, 4.6538974229378933, 0.29316017359539576),
        (1.3340242764068491, 117405717.32753533, 0.39124969711116819),
        (98.903439744549985, 0.056463073912843664, 0.00097985115628555731),
        (19.737189767928506, 0.0018370855797852081, 2.3186546099029154e-05),
        (129481223.68403579, 0.0036612996135161197, 0.00011353317857343502),
    ):
        yield from_p(a, b, p)


def gamma_inc_cases() -> Iterator[tuple[float, float]]:
    draw = random.Random(8)

    def placed(a: float, distance: float) -> tuple[float, float]:
        """`x` at a distance from the mean in standard deviations, taken for `ln x`."""
        return a, a * float(mp.exp(distance / math.sqrt(a)))

    grid = (1.0, 2.5, *neighbours(8.0)[:2], *neighbours(12.0)[:2], 100.0, 1e4, 1e8, 1e15, 1e60)
    distances = (-38.0, -20.0, -3.0, -0.1, 0.0, 0.5, 4.0, 25.0)
    yield from (placed(a, z) for a in grid for z in distances)
    yield from (placed(2.0**900, z) for z in (0.0, 1e120))
    # Small parameters, down to the smallest number, and tails down to it
    small = (2.0**-1074, 1e-300, *neighbours(2.0**-900)[:2], 1e-20, 1e-6, 0.01, 0.25, 0.5, 5.5)
    xs = (2.0**-1074, 1e-300, 1e-100, 1e-9, 0.1, 1.0, *neighbours(3.0)[1:], 20.0, 700.0, 740.0)
    yield from ((a, x) for a in small for x in xs)
    # The limits of the branches: x = 3, parameters of 8 and 12, and x = 1.3 a
    for a in (2.75, *neighbours(8.0)[:2], *neighbours(12.0)[:2]):
        yield from ((a, x) for x in neighbours(3.0, 1.3 * a))
    # The lower tail far below the mean, and the ends of the domain
    yield from ((8.0, 2.0**-197), (8.0, 2.0**-134), (40.0, 2.0**-25), (1e3, 180.0), (1e3, 175.0))
    yield from ((a, x) for a in (0.5, 30.0) for x in (0.0, 1e5, sys.float_info.max, math.inf))
    for _ in range(80):
        yield placed(log_uniform(draw, 1e-2, 1e6), draw.uniform(-8.0, 8.0))
    # Largest errors that sweep_statistics.c found, on every branch
    yield from (
        (0.0018988334044848501, 2.9479556059903218),
        (0.18489264230692293, 2.9780221684720503),
        (0.00023714294748582339, 448.66860524110479),
        (2.2138560095146227, 31.351296815994715),
        (9.6001208722102049, 10.462288774418914),
        (10.057358968518535, 0.52307213256734353),
        (25.990834124400205, 480.41453116032989),
        (104.59005690070899, 23.5953095751318),
        (17911707.995744091, 18055518.486236013),
        (35273133.244238123, 35109704.225386679),
    )


def student_t_sf_cases() -> Iterator[tuple[float, float]]:
    draw = random.Random(6)
    freedoms = (1e-300, 1e-6, 0.25, 1.0, 2.0, 4.0, 7.5, 30.0, 1e3, 1e8, 1e20, *neighbours(2.0**90))
    ts = (0.0, *neighbours(2.0**-60), 1e-8, 0.1, 1.0, 2.5, 8.0, 30.0, 1e3, 1e20, 1e160, 1e300)
    yield from ((t, nu) for nu in freedoms for t in ts)
    yield from ((-t, nu) for nu in freedoms for t in (1e-8, 0.1, 1.0, 2.5, 8.0, 1e20))
    # The limits of the branches: t^2 = nu, and t^2 (nu - 6) = 6 nu
    for nu in (7.5, 30.0, 1e3):
        yield from ((t, nu) for t in neighbours(math.sqrt(nu), math.sqrt(6 * nu / (nu - 6))))
    for _ in range(60):
        t = draw.uniform(-8.0, 8.0)
        # Check the sensitivity to a one-ulp change in degrees of freedom.
        yield from ((t, nu) for nu in neighbours(log_uniform(draw, 0.01, 1e5)))
    # Largest errors that sweep_statistics.c found, at t or at -t
    for t, nu in (
        (3.2135476786117287, 12.290368551068186),
        (3.1087285144804451, 11.218667366247924),
        (2.702180673665493, 7.5010332182746904),
        (2.2758090921230028, 7320.7070301473595),
    ):
        yield from ((t, nu), (-t, nu))


def student_t_quantile_cases() -> Iterator[tuple[float, float]]:
    draw = random.Random(7)
    freedoms = (1e-6, 1e-3, 0.02, 0.5, 1.0, 2.0, *neighbours(3.0)[:2], 7.5, 30.0, 1e3, 1e10, 1e25)
    ps = (
        *(2.0**-1074, 1e-300, 1e-100, 1e-20, 1e-6, 0.01, 0.1, *neighbours(0.25), 0.4),
        *(0.5 - 1e-6, 0.5 - 2.0**-54, 0.5 + 2.0**-53, 0.75, 0.975, 1 - 1e-6, 1 - 2.0**-53),
    )
    yield from ((p, nu) for nu in freedoms for p in ps)
    yield from ((p, 3.0) for p in (0.0, 0.5, 1.0))
    for _ in range(40):
        yield draw.random(), log_uniform(draw, 0.1, 1e5)
    # Largest errors that sweep_statistics.c found
    yield from (
        (0.35710765230086355, 0.0005163217508237539),
        (0.0039433970015252959, 0.007678906717578207),
    )
    yield from (
        (0.38927685950384761, 0.00043967013363488113),
        (0.19457200258302268, 0.0013807590202052134),
    )
    yield from (
        (0.050898323142717694, 3.203277837818661),
        (0.0052883890296165957, 11.077133694075071),
    )


def power(x: mp.mpf, y: mp.mpf) -> mp.mpf:
    """`x^y`, NaN for a negative base with a fractional exponent."""
    if x < 0 and y != mp.floor(y):
        return mp.nan
    value = mp.power(abs(x), y)
    return -value if x < 0 and y % 2 == 1 else value


def pow_cases() -> Iterator[tuple[float, float]]:
    draw = random.Random(8)
    bases = (
        *(2.0**-1074, 3 * 2.0**-1074, 2.0**-1022, 1e-200, 2.0**-60, 0.1, 0.5),
        *neighbours(1.0),
        *(1.5, 2.0, 10.0, 1e16, 1e200, sys.float_info.max),
    )
    exponents = (2.0**-1074, 1e-20, 2.0**-30, 1 / 3, 0.5, 1.0, 1.5, 2.0, 3.0, 17.0, 1e3, 1e16)
    yield from ((x, s * y) for x in bases for y in exponents for s in (1, -1))
    # The parity of an exponent, up to the last odd number
    parities = (1 / 3, 1.0, 1.5, 2.0, 3.0, 4.0, -5.0, 2.0**52 + 1, 2.0**53 - 1, 2.0**53, 1e300)
    yield from ((-x, y) for x in (0.5, 1.0, 1.0 + 2.0**-52, 3.0, 1e100) for y in parities)
    # Powers that binary64 holds, or that lie halfway between two of its numbers
    yield from ((float(k), n) for k in (3, 5, 7, 10, 11) for n in (2.0, 10.0, 15.0, 22.0, -1.0))
    yield from ((2.0**26 + k, 2.0) for k in (1, 3, 2**25 + 1))
    # A subnormal result rounded once, and the smallest positive number for a smaller result
    yield from ((1.00010394089676, -6825301.68499198), (2.0, -1074.99))
    # Results over the whole range: far from 1, and next to 1 with a large exponent
    for _ in range(120):
        x = log_uniform(draw, 1e-300, 1e300)
        yield x, draw.uniform(-744.0, 709.0) / math.log(x)
    for k in range(1, 53):
        for x in (1 + 2.0**-k, 1 - 2.0**-k):
            yield x, draw.uniform(-744.0, 709.0) / math.log(x)
    # The limits of the range: the last finite, the first normal and the first positive result
    for x in (0.3, 1.0 + 2.0**-20, 7.0, 1e30):
        for z in (1024 * math.log(2), -1022 * math.log(2), -1075 * math.log(2)):
            yield from ((x, y) for y in neighbours(z / math.log(x)))


def hypot_cases() -> Iterator[tuple[float, float]]:
    draw = random.Random(9)
    grid = (
        *(2.0**-1074, 3 * 2.0**-1074, 2.0**-1022, 1e-300, *neighbours(2.0**-400), 1.0, 3.0),
        *(4.0, 1e10, *neighbours(2.0**500), 1e300, sys.float_info.max / 2, sys.float_info.max),
    )
    yield from ((a, -b) for i, a in enumerate(grid) for b in grid[: i + 1])
    yield from ((0.0, x) for x in (0.0, 2.0**-1074, 1.5))
    # The branch that returns the larger argument
    yield from (
        (b, a) for a in (0.7, 1.0, 1.75) for k in (26, 27, 28) for b in neighbours(a / 2**k)
    )
    yield from ((float(a), float(b)) for a, b in ((5, 12), (8, 15), (20, 21), (119, 120)))
    yield 1e-155, 1e-155  # squares that are subnormal numbers
    for _ in range(200):
        a = log_uniform(draw, 1e-3, 1e3)
        yield a, a * log_uniform(draw, 2.0**-28, 1.0)


def rows() -> str:
    tables = (
        ("ln_gamma", ln_gamma, ln_gamma_cases),
        ("normal_sf", normal_sf, normal_cases),
        ("normal_pdf", normal_pdf, normal_cases),
        ("normal_isf", normal_isf, probability_cases),
        ("ln_beta", ln_beta, ln_beta_cases),
        ("beta_inc_lower", lambda *x: beta_inc(*x)[0], beta_inc_cases),
        ("beta_inc_upper", lambda *x: beta_inc(*x)[1], beta_inc_cases),
        ("beta_quantile_x", lambda *x: beta_quantile(*x)[0], beta_quantile_cases),
        ("beta_quantile_y", lambda *x: beta_quantile(*x)[1], beta_quantile_cases),
        ("gamma_inc_lower", lambda *x: gamma_inc(*x)[0], gamma_inc_cases),
        ("gamma_inc_upper", lambda *x: gamma_inc(*x)[1], gamma_inc_cases),
        ("student_t_sf", student_t_sf, student_t_sf_cases),
        ("student_t_quantile", lambda p, nu: -student_t_isf(p, nu), student_t_quantile_cases),
        ("pow", power, pow_cases),
        ("hypot", mp.hypot, hypot_cases),
    )
    return "".join(
        table_row(name, x, exact(*map(mp.mpf, x)))
        for name, exact, cases in tables
        for x in dict.fromkeys(case if isinstance(case, tuple) else (case,) for case in cases())
    )


if __name__ == "__main__":
    sys.exit(table_command(DATA / "statistics.tsv", rows, __doc__.splitlines()[0]))
