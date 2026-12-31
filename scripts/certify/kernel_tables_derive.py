#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "mpmath>=1.3",
# ]
# ///
# MIT License
# Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>
"""Derive the logarithm table and the polynomial tails of the scalar kernels.

Logarithm table (`LN_TABLE` in `elem.rs`). The 128 intervals split
`[0.6875, 1.375)`: 80 of width 1/256 below 1 and 48 of width 1/128 above. Each
entry holds a short reciprocal `inv` of the interval midpoint, so that
`z * inv - 1` is exact in binary64, and `-ln(inv)` as a high part on a multiple
of 2^-42 plus a low part. `k * LN2_42_HI + high` is then exact for every binary64
exponent `k`. So is `k * LOG10_2_42_HI`, the part of the exponent in the logarithm to the
base 10.

Polynomial tails (`special.rs` and `statistics.rs`). Each kernel sums a power series
whose first terms decide the last bit of the result. The source stores those as one
binary64 number or as an unevaluated sum of two. The remaining coefficients come from
a Remez exchange that minimizes the relative error of the whole kernel, given the
stored leading terms. They are rounded to binary64 one at a time, lowest degree
first, and the others are fitted again after each rounding.

Quick paths (`quick_tables.rs`). Powers of two and arctangents as sums of two binary64
numbers, polynomial tails as above, and tables of `erf` and `erfcx`. A row of such a table is
a polynomial of degree 10 around one point. The `erf` rows follow `erf` directly, while the
`erfcx` rows follow the degree-11 Mobius rational of `special.rs`.

Start value of the normal quantile (`statistics.rs`). The coefficients are the published
ones. The script measures their relative error.

Quadrature of the tails of the gamma and beta distributions (`statistics/tail.rs`). A
Gauss-Legendre rule in a variable that moves its nodes towards the start of the interval.
The nodes are rounded first, and the weights belong to the rounded nodes. The script
measures the error of the stored rule on tails of both distributions.

Usage:
    kernel_tables_derive.py            write kernel_tables.json
    kernel_tables_derive.py --write    also write the constants into the Rust sources
    kernel_tables_derive.py --check    fail if a Rust source holds other constants
"""

from __future__ import annotations

import argparse
import json
import math
import re
import struct
import sys
from dataclasses import dataclass, replace
from itertools import zip_longest
from pathlib import Path
from typing import Callable

import mpmath as mp

mp.mp.prec = 256

SCRIPT_DIR = Path(__file__).resolve().parent
ERFCX_RATIONAL = SCRIPT_DIR / "erfcx_mobius_cert.json"
CORE_SRC = SCRIPT_DIR.parents[1] / "crates" / "rgsafemath-core" / "src"

SERIES_TERMS = 40
FIT_GRID = 1500
ERROR_GRID = 6000
ROW_GRID = 40


def to_bits(x: float) -> int:
    return struct.unpack("<Q", struct.pack("<d", x))[0]


def nearest(v: mp.mpf) -> float:
    """Round to the nearest binary64."""
    with mp.workprec(53):
        rounded = +v
    return float(rounded)


def split(v: mp.mpf, count: int) -> list[float]:
    """`count` binary64 numbers whose unevaluated sum is closest to `v`."""
    words: list[float] = []
    for _ in range(count):
        words.append(nearest(v))
        v -= words[-1]
    return words


def on_grid(v: mp.mpf, bits: int) -> float:
    """Round to the nearest multiple of 2^-bits."""
    return float(mp.ldexp(mp.nint(mp.ldexp(v, bits)), -bits))


def ln_table() -> dict:
    ln2, log10_2 = mp.log(2), mp.log10(2)
    ln2_hi, log10_2_hi = on_grid(ln2, 42), on_grid(log10_2, 42)
    rows: list[tuple[float, float, float]] = []
    max_r = 0.0
    for i in range(128):
        below_one = i < 80
        width = 2.0**-8 if below_one else 2.0**-7
        lo = 0.6875 + i * width if below_one else 1.0 + (i - 80) * width
        hi = lo + width
        grid = 128.0 if below_one else 256.0
        # The three intervals around 1 keep inv = 1, so r = z - 1 has no error.
        inv = 1.0 if 78 <= i <= 80 else round(grid / (lo + width / 2)) / grid
        ln_inv = mp.mpf(0) if inv == 1.0 else -mp.log(mp.mpf(inv))
        high = on_grid(ln_inv, 42)
        r = max(abs(lo * inv - 1.0), abs(hi * inv - 1.0))
        assert r <= 2.0**-7
        # ln_tail adds r to the high part with fast_two_sum.
        assert inv == 1.0 or (r < 2.0**-7 and abs(high) > r)
        max_r = max(max_r, r)
        rows.append((inv, high, nearest(ln_inv - high)))
    return {
        "LN2_42_HI": ln2_hi,
        "LN2_42_LO": nearest(ln2 - ln2_hi),
        "LOG10_2_42_HI": log10_2_hi,
        "LOG10_2_42_LO": nearest(log10_2 - log10_2_hi),
        "LN_TABLE": rows,
        "max_abs_r": max_r,
    }


def stirling_correction(x: mp.mpf) -> mp.mpf:
    """`mu(x) = ln Gamma(x) - (x - 1/2) ln(x) + x - ln(2 pi) / 2`."""
    return mp.loggamma(x) - (x - mp.mpf(1) / 2) * mp.log(x) + x - mp.log(2 * mp.pi) / 2


@dataclass(frozen=True)
class Kernel:
    """`sum_j coefficient(j) t^j` on `[lo, hi]`.

    The source stores leading coefficient `j` as a sum of `words[j]` binary64
    numbers. `tail` coefficients of one binary64 number each follow. An asymptotic
    series has no sum, so its kernel also gives the `function` it stands for. The result
    may be larger than the kernel by a factor `1 / share(t)`, which then divides the
    relative error.
    """

    coefficient: Callable[[int], mp.mpf]
    words: tuple[int, ...]
    tail: int
    lo: mp.mpf
    hi: mp.mpf
    label: Callable[[int], str]
    function: Callable[[mp.mpf], mp.mpf] | None = None
    share: Callable[[mp.mpf], mp.mpf] = lambda t: mp.mpf(1)

    def leading(self) -> list[list[float]]:
        """The leading coefficients as the source stores them."""
        return [split(self.coefficient(j), count) for j, count in enumerate(self.words)]


# `atan(x) = atan(c) + atan(t)`, where `c` is the middle of an interval that starts at a
# number with three bits after the leading one. The intervals cover [2^-6, 2^6).
ATAN_CENTERS = [mp.ldexp(17 + 2 * j, e - 4) for e in range(-6, 6) for j in range(8)]
ATAN_T_MAX = max(
    h / (1 + c * (c - h)) for c in ATAN_CENTERS for h in [mp.ldexp(1, mp.frexp(c)[1] - 5)]
)


def atan_share(t2: mp.mpf) -> mp.mpf:
    """`|t|` divided by the smallest `atan(x)` with that `|t|`."""
    return mp.mpf(1) if t2 <= mp.ldexp(1, -12) else mp.sqrt(t2) / mp.mpf("0.463")


# The largest reduced argument of the quick path of exp, with room for the rounded product
# that selects the table entry.
EXP_R_MAX = mp.log(2) / 8192 * (1 + mp.ldexp(1, -12))

KERNELS = {
    # sin(pi r) / r with t = r^2 and |r| <= 1/4
    "sinpi": Kernel(
        lambda j: (-1) ** j * mp.pi ** (2 * j + 1) / mp.factorial(2 * j + 1),
        words=(2, 1),
        tail=6,
        lo=mp.mpf(0),
        hi=mp.mpf(1) / 16,
        label=lambda j: f"r^{2 * j + 1}",
    ),
    # cos(pi r) with t = r^2 and |r| <= 1/4
    "cospi": Kernel(
        lambda j: (-1) ** j * mp.pi ** (2 * j) / mp.factorial(2 * j),
        words=(1, 2, 1),
        tail=5,
        lo=mp.mpf(0),
        hi=mp.mpf(1) / 16,
        label=lambda j: f"r^{2 * j}",
    ),
    # erf(x) / x with t = x^2 and |x| <= 1/2
    "erf": Kernel(
        lambda j: (-1) ** j * 2 / (mp.sqrt(mp.pi) * mp.factorial(j) * (2 * j + 1)),
        words=(2, 2),
        tail=8,
        lo=mp.mpf(0),
        hi=mp.mpf(1) / 4,
        label=lambda j: f"c{2 * j + 1}",
    ),
    # (exp(t) - 1) / t with |t| <= 1/2
    "phi1": Kernel(
        lambda j: 1 / mp.factorial(j + 1),
        words=(1, 1, 1),
        tail=10,
        lo=-mp.mpf(1) / 2,
        hi=mp.mpf(1) / 2,
        label=lambda j: f"c{j}",
    ),
    # (exp(t) - 1 - t) / t^2 with |t| <= 1/2
    "phi2": Kernel(
        lambda j: 1 / mp.factorial(j + 2),
        words=(1, 2, 1),
        tail=10,
        lo=-mp.mpf(1) / 2,
        hi=mp.mpf(1) / 2,
        label=lambda j: f"c{j}",
    ),
    # (x cosh(x) - sinh(x)) / x^3 with t = x^2 and |x| <= 1
    "sinhc_e": Kernel(
        lambda j: 2 * (j + 1) / mp.factorial(2 * j + 3),
        words=(2, 2),
        tail=6,
        lo=mp.mpf(0),
        hi=mp.mpf(1),
        label=lambda j: f"e{j}",
    ),
    # ln Gamma(2 + z) / z with |z| <= 1/2
    "ln_gamma": Kernel(
        lambda j: (-1) ** (j + 1) * (mp.zeta(j + 1) - 1) / (j + 1) if j else 1 - mp.euler,
        words=(2, 2, 2, 2),
        tail=20,
        lo=-mp.mpf(1) / 2,
        hi=mp.mpf(1) / 2,
        label=lambda j: f"z^{j + 1}",
    ),
    # x mu(x) with t = 1 / x^2 and x >= 8
    "stirling": Kernel(
        lambda j: mp.bernoulli(2 * j + 2) / ((2 * j + 1) * (2 * j + 2)),
        words=(2,),
        tail=8,
        lo=mp.mpf(0),
        hi=mp.mpf(1) / 64,
        label=lambda j: f"x^-{2 * j + 1}",
        function=lambda t: stirling_correction(1 / mp.sqrt(t)) / mp.sqrt(t),
    ),
    # exp(r) in the quick paths of exp and of expm1
    **{
        name: Kernel(
            lambda j: 1 / mp.factorial(j),
            words=(1, 1, 1),
            tail=tail,
            lo=-EXP_R_MAX,
            hi=EXP_R_MAX,
            label=lambda j: f"r^{j}",
        )
        for name, tail in (("quick_exp", 2), ("quick_expm1", 3))
    },
    # ln(1 + r) / r with |r| <= 2^-7
    "quick_ln": Kernel(
        lambda j: mp.mpf((-1) ** j) / (j + 1),
        words=(1, 1),
        tail=6,
        lo=-mp.ldexp(1, -7),
        hi=mp.ldexp(1, -7),
        label=lambda j: f"r^{j + 1}",
    ),
    # atan(t) / t in t^2
    "quick_atan": Kernel(
        lambda j: mp.mpf((-1) ** j) / (2 * j + 1),
        words=(1,),
        tail=4,
        lo=mp.mpf(0),
        hi=ATAN_T_MAX**2,
        label=lambda j: f"t^{2 * j + 1}",
        share=atan_share,
    ),
    # sqrt(pi) x erfcx(x) with t = 1 / x^2 and x >= 27
    "quick_erfcx": Kernel(
        lambda j: (-1) ** j * mp.fac2(2 * j - 1) / mp.mpf(2) ** j,
        words=(1, 1),
        tail=6,
        lo=mp.mpf(0),
        hi=1 / mp.mpf(27) ** 2,
        label=lambda j: f"x^-{2 * j}",
        function=lambda t: mp.sqrt(mp.pi / t) * mp.exp(1 / t) * mp.erfc(1 / mp.sqrt(t)),
    ),
}

# Constants of a source file, each stored as a sum of two binary64 numbers.
SPLIT_CONSTANTS = {
    "elem.rs": {
        "INV_LN2": 1 / mp.log(2),
        "INV_LN10": 1 / mp.log(10),
    },
    "statistics.rs": {
        "HALF_LN_2PI": mp.log(2 * mp.pi) / 2,
        "HALF_LN_HALF_PI": mp.log(mp.pi / 2) / 2,
        "INV_SQRT_2": 1 / mp.sqrt(2),
        "INV_SQRT_2PI": 1 / mp.sqrt(2 * mp.pi),
        "ONE_THIRD": mp.mpf(1) / 3,
    },
}

# The first two coefficients of a row are sums of two binary64 numbers.
ROW_WORDS = (2, 2, *[1] * 9)

TAIL_NODES = 32
# s = v (1 + c v^2) / (1 + c) with the nodes v of the Gauss-Legendre rule
TAIL_BEND = mp.mpf(3) / 10
TAIL_NODE_BITS = 42
# The exponent at the end of the path
TAIL_END = 46


def gauss_legendre(count: int) -> list[tuple[mp.mpf, mp.mpf]]:
    """Nodes and weights of the rule with an even `count` on `[0, 1]`, in ascending order."""
    rows = []
    for i in range(count // 2):
        t = mp.cos(mp.pi * (i + mp.mpf(3) / 4) / (count + mp.mpf(1) / 2))
        for _ in range(8):  # Newton's method on the Legendre polynomial
            before, value = mp.mpf(1), t
            for k in range(2, count + 1):
                before, value = value, ((2 * k - 1) * t * value - (k - 1) * before) / k
            slope = count * (t * value - before) / (t * t - 1)
            t -= value / slope
        rows.append(((1 - t) / 2, 1 / ((1 - t * t) * slope**2)))
    return rows + [(1 - s, w) for s, w in reversed(rows)]


def tail_rule() -> tuple[list[float], list[list[float]]]:
    """The rounded nodes, and weights that integrate the Legendre polynomials in `v` on them."""
    c = TAIL_BEND
    nodes = []
    for v, _ in gauss_legendre(TAIL_NODES):
        s = v * (1 + c * v**2) / (1 + c)
        with mp.workprec(TAIL_NODE_BITS):
            nodes.append(float(+s))
    system, slopes = mp.matrix(TAIL_NODES), []
    for i, s in enumerate(nodes):
        v = mp.mpf(s)
        for _ in range(10):  # Newton's method for the v of the rounded node
            v -= (v * (1 + c * v**2) - s * (1 + c)) / (1 + 3 * c * v**2)
        slopes.append((1 + 3 * c * v**2) / (1 + c))
        t = 2 * v - 1
        before, value = mp.mpf(1), t
        system[0, i], system[1, i] = before, value
        for k in range(2, TAIL_NODES):
            before, value = value, ((2 * k - 1) * t * value - (k - 1) * before) / k
            system[k, i] = value
    weights = mp.lu_solve(system, mp.matrix([1] + [0] * (TAIL_NODES - 1)))
    return nodes, [split(w * slope, 2) for w, slope in zip(weights, slopes)]


def tail_exponents() -> list[Callable[[mp.mpf], mp.mpf]]:
    """Exponents of tails next to the limits of the domain and at some distance from the mean.

    `share = 0` stands for the gamma distribution, the limit of the beta distribution for a
    growing `b` at a fixed mass `m = (a + b) share`.
    """

    def exponent(a: mp.mpf, m: mp.mpf, share: mp.mpf, sign: int) -> Callable[[mp.mpf], mp.mpf]:
        if share == 0:
            return lambda s: m * mp.expm1(sign * s) - a * sign * s
        return lambda s: m / share * mp.log1p(share * mp.expm1(sign * s)) - a * sign * s

    result = []
    for share in map(mp.mpf, ("0", "0.1", "0.3", "0.5")):
        for a in map(mp.mpf, ("1e-6", "1", "3", "6", "11.99", "12", "30", "100", "3000")):
            for distance in (0, 1, 4, 16):
                step = distance * mp.sqrt(a + 1)
                # The mass at the limit of the domain: b share >= 3, and 1.3 times the mean
                first = max(mp.mpf(3), a * (1 - share) * (mp.mpf("1.3") if a < 12 else 1))
                result.append(exponent(a, first + step + a * share, share, 1))
                if a >= 12 and step <= a * (1 - share) - 3:
                    result.append(exponent(a, a - step, share, -1))
    return result


def tail_rule_error(nodes: list[float], weights: list[list[float]]) -> mp.mpf:
    """The largest relative error of the rule on [`tail_exponents`]."""
    reference = gauss_legendre(100)
    rule = [(mp.mpf(s), mp.fsum(w)) for s, w in zip(nodes, weights)]
    worst = mp.mpf(0)
    for exponent in tail_exponents():
        length = mp.mpf(1)
        while exponent(length) < TAIL_END:
            length *= 2
        length = mp.findroot(lambda s: exponent(s) - TAIL_END, (0, length), solver="anderson")

        def integral(rows: list[tuple[mp.mpf, mp.mpf]]) -> mp.mpf:
            return mp.fsum(w * mp.exp(-exponent(length * s)) for s, w in rows)

        worst = max(worst, abs(integral(rule) / integral(reference) - 1))
    return worst


def quadrature() -> dict:
    nodes, weights = tail_rule()
    return {
        "nodes": [hex64(s) for s in nodes],
        "weights": [[hex64(v) for v in w] for w in weights],
        "relative_error": float(tail_rule_error(nodes, weights)),
    }


@dataclass(frozen=True)
class StartValue:
    """One region of the algorithm AS 241 (PPND16) for the normal quantile `x`.

    `x = factor N(r) / D(r)`, where the tail probability gives `(factor, r)`. The
    coefficients are in ascending powers of `r`, and the region ends at `x = hi`.
    """

    numerator: str
    denominator: str
    reduce: Callable[[mp.mpf], tuple[mp.mpf, mp.mpf]]
    lo: float
    hi: float


# Wichura (1988), https://doi.org/10.2307/2347330
AS241 = {
    "CENTER": StartValue(
        """3.3871328727963666080 1.3314166789178437745e2 1.9715909503065514427e3
        1.3731693765509461125e4 4.5921953931549871457e4 6.7265770927008700853e4
        3.3430575583588128105e4 2.5090809287301226727e3""",
        """1 4.2313330701600911252e1 6.8718700749205790830e2 5.3941960214247511077e3
        2.1213794301586595867e4 3.9307895800092710610e4 2.8729085735721942674e4
        5.2264952788528545610e3""",
        reduce=lambda t: (0.5 - t, mp.mpf("0.180625") - (0.5 - t) ** 2),
        lo=1e-3,
        hi=1.4395,
    ),
    "MIDDLE": StartValue(
        """1.42343711074968357734 4.63033784615654529590 5.76949722146069140550
        3.64784832476320460504 1.27045825245236838258 2.41780725177450611770e-1
        2.27238449892691845833e-2 7.74545014278341407640e-4""",
        """1 2.05319162663775882187 1.67638483018380384940 6.89767334985100004550e-1
        1.48103976427480074590e-1 1.51986665636164571966e-2 5.47593808499534494600e-4
        1.05075007164441684324e-9""",
        reduce=lambda t: (mp.mpf(1), mp.sqrt(-mp.log(t)) - mp.mpf("1.6")),
        lo=1.4395,
        hi=6.658,
    ),
    "FAR": StartValue(
        """6.65790464350110377720 5.46378491116411436990 1.78482653991729133580
        2.96560571828504891230e-1 2.65321895265761230930e-2 1.24266094738807843860e-3
        2.71155556874348757815e-5 2.01033439929228813265e-7""",
        """1 5.99832206555887937690e-1 1.36929880922735805310e-1 1.48753612908506148525e-2
        7.86869131145613259100e-4 1.84631831751005468180e-5 1.42151175831644588870e-7
        2.04426310338993978564e-15""",
        reduce=lambda t: (mp.mpf(1), mp.sqrt(-mp.log(t)) - 5),
        lo=6.658,
        hi=38.47,
    ),
}


def start_value(region: StartValue) -> dict:
    """The coefficients in binary64, and their largest relative error."""
    rational = [
        [nearest(mp.mpf(c)) for c in part.split()]
        for part in (region.numerator, region.denominator)
    ]
    worst = mp.mpf(0)
    for k in range(ERROR_GRID + 1):
        x = mp.mpf(region.lo) + (mp.mpf(region.hi) - region.lo) * k / ERROR_GRID
        factor, r = region.reduce(mp.erfc(x / mp.sqrt(2)) / 2)
        n, d = (horner([mp.mpf(c) for c in part], r) for part in rational)
        worst = max(worst, abs(factor * n / d / x - 1))
    return {
        "interval": [region.lo, region.hi],
        "rational": [[hex64(c) for c in part] for part in rational],
        "relative_error": float(worst),
    }


def ln_gamma_max_argument() -> float:
    """Largest binary64 `x` whose `ln Gamma(x)` rounds to a finite binary64 number."""
    limit = mp.mpf(2) ** 1024 - mp.mpf(2) ** 970
    x = mp.mpf("2.5e305")
    for _ in range(12):
        x -= (mp.loggamma(x) - limit) / mp.digamma(x)
    below = nearest(x)
    return below if mp.loggamma(mp.mpf(below)) < limit else math.nextafter(below, 0.0)


def horner(coefficients: list, t: mp.mpf) -> mp.mpf:
    acc = mp.mpf(0)
    for c in reversed(coefficients):
        acc = acc * t + c
    return acc


def chebyshev_grid(lo: mp.mpf, hi: mp.mpf, n: int) -> list[mp.mpf]:
    """Points that cluster at both ends, without t = 0, where the tail has no weight."""
    points = [lo + (hi - lo) * (1 - mp.cos(mp.pi * k / n)) / 2 for k in range(n + 1)]
    return [t for t in points if abs(t) > mp.mpf(2) ** -60]


def remez(points: list, target: list, weight: list, n: int) -> list[mp.mpf]:
    """Coefficients of the polynomial with `n` terms that minimizes
    `max |weight (target - P)|` over `points`."""
    last = len(points) - 1
    reference = [last * (i + 1) // (n + 1) for i in range(n + 1)]
    coefficients: list[mp.mpf] = []
    for _ in range(60):
        system = mp.matrix(n + 1, n + 1)
        rhs = mp.matrix(n + 1, 1)
        for row, p in enumerate(reference):
            for j in range(n):
                system[row, j] = points[p] ** j
            system[row, n] = (-1) ** row / weight[p]
            rhs[row] = target[p]
        solution = mp.lu_solve(system, rhs)
        coefficients = [solution[j] for j in range(n)]
        level = abs(solution[n])
        errors = [w * (f - horner(coefficients, t)) for t, f, w in zip(points, target, weight)]
        # One extremum per run of errors with the same sign. Only errors that reach the
        # level count, so that the level never falls from one exchange to the next.
        floor = level * (1 - mp.mpf(2) ** -60)
        extrema: list[int] = []
        for p, e in enumerate(errors):
            if abs(e) < floor:
                continue
            if extrema and (e > 0) == (errors[extrema[-1]] > 0):
                if abs(e) > abs(errors[extrema[-1]]):
                    extrema[-1] = p
            else:
                extrema.append(p)
        while len(extrema) > n + 1:
            drop_first = abs(errors[extrema[0]]) < abs(errors[extrema[-1]])
            extrema.pop(0 if drop_first else -1)
        if len(extrema) < n + 1:
            raise RuntimeError("the error curve does not alternate often enough")
        if extrema == reference or max(map(abs, errors)) <= level * (1 + mp.mpf(2) ** -30):
            return coefficients
        reference = extrema
    raise RuntimeError("the Remez exchange did not converge")


def relative_error(kernel: Kernel, tail: list[float]) -> mp.mpf:
    """Largest relative error of the kernel with its stored coefficients."""
    used = [mp.fsum(row) for row in kernel.leading()] + [mp.mpf(c) for c in tail]
    grid = chebyshev_grid(kernel.lo, kernel.hi, ERROR_GRID)
    if kernel.function is not None:
        return max(abs(horner(used, t) / kernel.function(t) - 1) for t in grid)
    series = [kernel.coefficient(j) for j in range(SERIES_TERMS)]
    difference = [
        (used[j] if j < len(used) else mp.mpf(0)) - series[j] for j in range(SERIES_TERMS)
    ]
    return max(abs(kernel.share(t) * horner(difference, t) / horner(series, t)) for t in grid)


def fit_tail(kernel: Kernel) -> list[float]:
    stored = [mp.fsum(row) for row in kernel.leading()]
    first = len(stored)
    points = chebyshev_grid(kernel.lo, kernel.hi, FIT_GRID)
    # The tail also makes up for what the stored leading terms leave out.
    if kernel.function is not None:
        values = [kernel.function(t) for t in points]
        weight = [abs(t**first / f) for t, f in zip(points, values)]
        rest = [(f - horner(stored, t)) / t**first for t, f in zip(points, values)]
    else:
        series = [kernel.coefficient(j) for j in range(SERIES_TERMS)]
        missing = [exact - held for exact, held in zip(series, stored)]
        weight = [abs(kernel.share(t) * t**first / horner(series, t)) for t in points]
        rest = [horner(series[first:], t) + horner(missing, t) / t**first for t in points]
    rounded: list[float] = []
    for k in range(kernel.tail):
        target = [
            (f - horner([mp.mpf(c) for c in rounded], t)) / t**k for t, f in zip(points, rest)
        ]
        scaled = [w * abs(t) ** k for t, w in zip(points, weight)]
        rounded.append(nearest(remez(points, target, scaled, kernel.tail - k)[0]))
    return rounded


def erfcx_rational() -> Callable[[mp.mpf], mp.mpf]:
    """The rational for `erfcx` with the coefficients that `special.rs` stores."""
    stored = json.loads(ERFCX_RATIONAL.read_text(encoding="utf-8"))
    p, q = (
        [
            mp.mpf(float.fromhex(hi)) + mp.mpf(float.fromhex(lo))
            for hi, lo in zip(stored[f"{part}_hi_hex"], stored[f"{part}_lo_hex"])
        ]
        for part in "pq"
    )
    return lambda x: horner(p, (x - 3) / (x + 3)) / horner(q, (x - 3) / (x + 3)) / (x + 3)


def fit_row(
    function: Callable[[mp.mpf], mp.mpf], center: mp.mpf, radius: mp.mpf
) -> tuple[list[float], mp.mpf]:
    """The coefficients of a polynomial in `x - center`, and its largest relative error.

    They are rounded one at a time like those of [`fit_tail`].
    """
    points = chebyshev_grid(-radius, radius, ROW_GRID)
    values = [function(center + t) for t in points]
    row: list[float] = []
    rest = values
    for k, count in enumerate(ROW_WORDS):
        weight = [abs(t**k / v) for t, v in zip(points, values)]
        target = [r / t**k for t, r in zip(points, rest)]
        words = split(remez(points, target, weight, len(ROW_WORDS) - k)[0], count)
        rest = [r - mp.fsum(words) * t**k for t, r in zip(points, rest)]
        row += words
    return row, max(abs(r / v) for r, v in zip(rest, values))


def erf_zero_row() -> tuple[list[float], mp.mpf]:
    """The row of `erf` around 0, where the even powers are 0."""
    kernel = KERNELS["erf"]
    kernel = replace(kernel, words=(2,), tail=4, hi=mp.ldexp(1, -10))
    tail = fit_tail(kernel)
    rest = [x for c in tail for x in (0.0, c)]
    return [0.0, 0.0, *kernel.leading()[0], *rest, 0.0], relative_error(kernel, tail)


def quick_tables() -> tuple[dict[str, list[list[float]]], dict[str, float]]:
    """The tables of `quick_tables.rs`, and the largest relative error of the rows."""
    rational = erfcx_rational()
    sixteenth = mp.mpf(1) / 16
    # `erf_certified` and `erfc_certified` refine near midpoints to degree-18 precision, so
    # all `ERF` rows follow `mp.erf` directly.
    erf = [erf_zero_row()] + [
        fit_row(mp.erf, i * sixteenth, sixteenth / 2) for i in range(1, 95)
    ]
    near = [fit_row(rational, i * sixteenth, sixteenth / 2) for i in range(9)]
    # 16 rows in each binade, from 1/2 to 27.
    wide = [
        fit_row(rational, mp.ldexp(33 + 2 * (i % 16), i // 16 - 6), mp.ldexp(1, i // 16 - 6))
        for i in range(91)
    ]
    rows = {"ERF": erf, "ERFCX_NEAR": near, "ERFCX": wide}
    tables = {
        **{
            name: [split(mp.mpf(2) ** (mp.mpf(j) / steps), 2) for j in range(64)]
            for name, steps in (("EXP2_COARSE", 64), ("EXP2_FINE", 4096))
        },
        "ATAN": [split(mp.atan(c), 2) for c in ATAN_CENTERS],
        **{name: [row for row, _ in table] for name, table in rows.items()},
    }
    return tables, {name: float(max(e for _, e in table)) for name, table in rows.items()}


def derive() -> dict:
    tables = ln_table()
    result = {
        "ln": {
            "LN2_42_HI": hex64(tables["LN2_42_HI"]),
            "LN2_42_LO": hex64(tables["LN2_42_LO"]),
            "LOG10_2_42_HI": hex64(tables["LOG10_2_42_HI"]),
            "LOG10_2_42_LO": hex64(tables["LOG10_2_42_LO"]),
            "LN_TABLE": [[inv, hex64(high), hex64(low)] for inv, high, low in tables["LN_TABLE"]],
            "max_abs_r": tables["max_abs_r"],
        }
    }
    for name, kernel in KERNELS.items():
        tail = fit_tail(kernel)
        result[name] = {
            "interval": [float(kernel.lo), float(kernel.hi)],
            "leading": [[hex64(v) for v in row] for row in kernel.leading()],
            "tail": [hex64(c) for c in tail],
            "relative_error": float(relative_error(kernel, tail)),
        }
    result["constants"] = {
        name: [hex64(word) for word in split(value, 2)]
        for constants in SPLIT_CONSTANTS.values()
        for name, value in constants.items()
    }
    result["constants"]["LN_GAMMA_MAX_ARGUMENT"] = [hex64(ln_gamma_max_argument())]
    result["as241"] = {name: start_value(region) for name, region in AS241.items()}
    # (exp(t) - 1 - t) / t^2
    result["expm1_gap"] = [[hex64(v) for v in split(1 / mp.factorial(k), 2)] for k in range(2, 7)]
    result["tails"] = quadrature()
    return result


def hex64(x: float) -> str:
    digits = f"{to_bits(x):016x}"
    return "0x" + "_".join(digits[i : i + 4] for i in range(0, 16, 4))


def rust_constants(
    result: dict, tables: dict[str, list[list[float]]]
) -> dict[str, dict[str, str]]:
    """Source file -> constant name -> Rust initializer, as rustfmt lays it out."""

    def two_words(prefix: str, words: list[str]) -> dict[str, str]:
        hi, lo = words
        return {
            f"{prefix}_HI": f"f64::from_bits({hi})",
            f"{prefix}_LO": f"f64::from_bits({lo})",
        }

    def pair(prefix: str, kernel: str, index: int) -> dict[str, str]:
        return two_words(prefix, result[kernel]["leading"][index])

    def split_constants(file_name: str) -> dict[str, str]:
        return {
            name: value
            for prefix in SPLIT_CONSTANTS[file_name]
            for name, value in two_words(prefix, result["constants"][prefix]).items()
        }

    def array(rows: list[tuple[str, str]]) -> str:
        return "[\n" + "".join(f"    {value}, // {name}\n" for value, name in rows) + "]"

    def labelled_leading(kernel: str) -> list[tuple[str, str]]:
        rows = [", ".join(words) for words in result[kernel]["leading"]]
        return [
            (f"({row})" if "," in row else row, KERNELS[kernel].label(i))
            for i, row in enumerate(rows)
        ]

    def labelled_tail(kernel: str) -> list[tuple[str, str]]:
        label, first = KERNELS[kernel].label, len(KERNELS[kernel].words)
        return [(c, label(first + i)) for i, c in enumerate(result[kernel]["tail"])]

    def tail(kernel: str) -> str:
        return array(labelled_tail(kernel))

    def number_tail(kernel: str) -> str:
        return array([(f"f64::from_bits({c})", name) for c, name in labelled_tail(kernel)])

    def rows(table: str) -> str:
        """The rows of a table, with up to four numbers in a line."""
        text = ""
        for row in tables[table]:
            words = [hex64(v) for v in row]
            lines = [", ".join(words[i : i + 4]) for i in range(0, len(words), 4)]
            text += "    [" + ",\n     ".join(lines) + "],\n"
        return f"floats([\n{text}])"

    def word_pairs(rows: list[list[str]], label: Callable[[int], str]) -> str:
        return array([(f"({', '.join(words)})", label(i)) for i, words in enumerate(rows)])

    def rational(region: str) -> str:
        """Numerator and denominator, with the power of `r` beside each coefficient."""
        parts = result["as241"][region]["rational"]
        rows = ["".join(f"        {c}, // r^{k}\n" for k, c in enumerate(part)) for part in parts]
        return "[\n" + "".join(f"    [\n{row}    ],\n" for row in rows) + "]"

    # One column for sin(pi r), one for cos(pi r).
    sine, cosine = result["sinpi"]["leading"], result["cospi"]["leading"]
    columns = zip_longest(labelled_tail("sinpi"), labelled_tail("cospi"), fillvalue=(hex64(0.0), "none"))
    trig_tail = "".join(f"    [{s}, {c}], // {a} and {b}\n" for (s, a), (c, b) in columns)

    ln, constants = result["ln"], result["constants"]
    table = "".join(f"    ({inv!r}, {high}, {low}),\n" for inv, high, low in ln["LN_TABLE"])
    return {
        "elem.rs": {
            "LN2_42_HI": f"f64::from_bits({ln['LN2_42_HI']})",
            "LN2_42_LO": f"f64::from_bits({ln['LN2_42_LO']})",
            "LOG10_2_42_HI": f"f64::from_bits({ln['LOG10_2_42_HI']})",
            "LOG10_2_42_LO": f"f64::from_bits({ln['LOG10_2_42_LO']})",
            **split_constants("elem.rs"),
            "LN_TABLE": f"[\n{table}]",
        },
        "special.rs": {
            **pair("ERF_C1", "erf", 0),
            **pair("ERF_C3", "erf", 1),
            "ERF_TAIL": tail("erf"),
            "TRIG_D1_HI": f"[{sine[0][0]}, {cosine[1][0]}]",
            "TRIG_D1_LO": f"[{sine[0][1]}, {cosine[1][1]}]",
            "TRIG_D2": f"[{sine[1][0]}, {cosine[2][0]}]",
            "TRIG_TAIL": f"[\n{trig_tail}]",
            **pair("ONE_SIXTH", "phi2", 1),
            "ONE_24TH": f"f64::from_bits({result['phi2']['leading'][2][0]})",
            "PHI1_TAIL": tail("phi1"),
            "PHI2_TAIL": tail("phi2"),
            **pair("SINHC_E0", "sinhc_e", 0),
            **pair("SINHC_E1", "sinhc_e", 1),
            "SINHC_E_TAIL": tail("sinhc_e"),
        },
        "statistics.rs": {
            "LN_GAMMA_HEAD": array(labelled_leading("ln_gamma")),
            "LN_GAMMA_TAIL": tail("ln_gamma"),
            **pair("STIRLING_FIRST", "stirling", 0),
            "STIRLING_TAIL": tail("stirling"),
            "LN_GAMMA_MAX_ARGUMENT": f"f64::from_bits({constants['LN_GAMMA_MAX_ARGUMENT'][0]})",
            **{f"QUANTILE_{region}": rational(region) for region in AS241},
            "EXPM1_GAP_HEAD": word_pairs(result["expm1_gap"], lambda i: f"t^{i + 2}"),
            **split_constants("statistics.rs"),
        },
        "statistics/tail.rs": {
            "TAIL_NODES": array([(s, f"s_{i + 1}") for i, s in enumerate(result["tails"]["nodes"])]),
            "TAIL_WEIGHTS": word_pairs(result["tails"]["weights"], lambda i: f"w_{i + 1}"),
        },
        "quick_tables.rs": {
            "EXP_TAIL": number_tail("quick_exp"),
            "EXPM1_TAIL": number_tail("quick_expm1"),
            "LN_TAIL": number_tail("quick_ln"),
            "ATAN_TAIL": number_tail("quick_atan"),
            "ERFCX_SERIES": number_tail("quick_erfcx"),
            **{name: rows(name) for name in tables},
        },
    }


def replace_constants(source: str, constants: dict[str, str]) -> tuple[str, list[str]]:
    """`source` with every initializer replaced, and the names whose text changed."""
    changed = []
    for name, value in constants.items():
        pattern = re.compile(
            rf"(\n(?:pub\(crate\) )?(?:const|static) {name}: [^=]*= )(.*?)(;\n)", re.DOTALL
        )
        found = pattern.findall(source)
        if len(found) != 1:
            raise RuntimeError(f"{name}: expected one definition, found {len(found)}")
        if found[0][1] != value:
            changed.append(name)
            source = pattern.sub(lambda m, v=value: m.group(1) + v + m.group(3), source)
    return source, changed


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--write", action="store_true", help="update the Rust sources")
    mode.add_argument("--check", action="store_true", help="compare the Rust sources")
    parser.add_argument("--out", type=Path, default=SCRIPT_DIR / "kernel_tables.json")
    args = parser.parse_args()

    result = derive()
    tables, result["quick_rows"] = quick_tables()
    print(f"ln: max |r| = {result['ln']['max_abs_r']:.6g}")
    for name in KERNELS:
        print(f"{name}: relative error {result[name]['relative_error']:.3e}")
    for name, region in result["as241"].items():
        print(f"AS 241 {name}: relative error {region['relative_error']:.3e}")
    print(f"quadrature of the tails: relative error {result['tails']['relative_error']:.3e}")
    for name, error in result["quick_rows"].items():
        print(f"rows of {name}: relative error {error:.3e}")
    if not args.check:
        args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")

    differing = []
    if args.write or args.check:
        for file_name, constants in rust_constants(result, tables).items():
            path = CORE_SRC / file_name
            source, changed = replace_constants(path.read_text(encoding="utf-8"), constants)
            differing += [f"{file_name}: {name}" for name in changed]
            if args.write:
                path.write_text(source, encoding="utf-8")
    for entry in differing:
        print(f"{'updated' if args.write else 'differs from the derived value'}: {entry}")
    return 1 if args.check and differing else 0


if __name__ == "__main__":
    sys.exit(main())
