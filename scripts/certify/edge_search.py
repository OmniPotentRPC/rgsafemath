#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# dependencies = ["python-flint>=0.7"]
# ///
# MIT License
# Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>
"""Largest errors of the scalar kernels at inputs that a random search does not meet.

`sweep_hard_cases.c` draws numbers uniformly from their bit patterns. It almost never sees a
power of two, a number with few bits, or the last number before a limit of an algorithm.
This script visits them:

  - every binade: the power of two, the numbers next to it, numbers with few or many ones
  - the numbers around each limit of an algorithm, each zero, each pole and each extremum
  - the lattices on which the tables of the kernels lie, with their neighbours
  - for two and three arguments, all combinations of such numbers, and curves on which the
    result is next to a limit

The reference is the ball arithmetic of Arb. Each value is an interval that is sure to hold
the exact one, so a printed error is a proved one, and not an estimate.

Usage:
    edge_search.py target/release/librgsafemath.so                 every kernel
    edge_search.py target/release/librgsafemath.so --kernel ln exp    these kernels
    edge_search.py target/release/librgsafemath.so --worst 5       five inputs of each
"""

from __future__ import annotations

import argparse
import ctypes
import functools
import heapq
import itertools
import math
import multiprocessing
import random
import struct
import sys
import time
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass, field

from flint import arb, ctx

SIGN = 1 << 63
LAST = 0x7FEF_FFFF_FFFF_FFFF
MAX = sys.float_info.max
TINY = 5e-324
# Precisions in bits, tried in turn until the interval is narrow enough
PRECISIONS = (192, 448, 1024, 2400, 5000, 12000)

# ============================================================================
# Numbers
# ============================================================================


def ordinal(x: float) -> int:
    """Place of `x` among the binary64 numbers: 0 for both zeros, 1 for 2^-1074, and so on."""
    bits = struct.unpack("<Q", struct.pack("<d", x))[0]
    return bits if bits < SIGN else SIGN - bits


def number(place: int) -> float:
    return math.copysign(struct.unpack("<d", struct.pack("<Q", abs(place)))[0], place)


def shifted(x: float, places: int) -> float:
    return number(max(-LAST, min(LAST, ordinal(x) + places)))


def around(centers: Iterable[float], near: int = 40) -> Iterator[float]:
    """The `near` numbers on both sides of each center, and some at growing distances."""
    draw = random.Random(11)
    for c in centers:
        yield from (shifted(c, d) for d in range(-near, near + 1))
        for k in range(6, 52):
            for d in (1 << k, (1 << k) + draw.randrange(1 << k)):
                yield shifted(c, d)
                yield shifted(c, -d)


def binades(lo: float = -MAX, hi: float = MAX) -> Iterator[float]:
    """Numbers with few or many ones, and random ones, in every binade."""
    draw = random.Random(12)
    for e in range(-1074, 1024):
        p = math.ldexp(1.0, e)
        for f in (1.0, 1.25, 1.5, 1.75):
            yield from (y for d in (-2, -1, 0, 1, 2) for y in both(shifted(p * f, d), lo, hi))
        for f in (1.0 + 2.0 ** -draw.randrange(1, 53), 2.0 - 2.0 ** -draw.randrange(1, 53)):
            yield from both(min(p * f, MAX), lo, hi)
        for _ in range(4):
            yield from both(min(p * draw.uniform(1.0, 2.0), MAX), lo, hi)


def both(x: float, lo: float, hi: float) -> Iterator[float]:
    if lo <= x <= hi:
        yield x
    if lo <= -x <= hi:
        yield -x


def lattice(step: float, lo: float, hi: float, near: int = 2) -> Iterator[float]:
    """Multiples of `step` with their neighbours."""
    for k in range(math.ceil(lo / step), math.floor(hi / step) + 1):
        yield from (shifted(k * step, d) for d in range(-near, near + 1))


def uniform(lo: float, hi: float, n: int, seed: int = 13) -> Iterator[float]:
    draw = random.Random(seed)
    yield from (draw.uniform(lo, hi) for _ in range(n))


def spread(lo: float, hi: float, n: int, seed: int = 14) -> Iterator[float]:
    """Random numbers between two positive ones, with an equal share for every binade."""
    draw = random.Random(seed)
    yield from (number(draw.randrange(ordinal(lo), ordinal(hi) + 1)) for _ in range(n))


# ============================================================================
# Reference values
# ============================================================================


class Unresolved(Exception):
    """No precision gives a narrow interval."""


class Outside(Exception):
    """The function has no value at these arguments. The kernel has to return NaN."""


class Undecided(Exception):
    """Two intervals that have to be compared have common numbers."""


def enclose(f: Callable, *x: float) -> tuple[arb, ...]:
    """Intervals for the results of `f(x)` with a relative width below 2^-90."""
    for ctx.prec in PRECISIONS:
        try:
            y = f(*map(arb, x))
        except Undecided:
            continue
        y = y if isinstance(y, tuple) else (y,)
        if all(map(narrow, y)):
            return y
    raise Unresolved


def narrow(y: arb) -> bool:
    return y.is_finite() and (y.is_zero() or y.rel_accuracy_bits() >= 90)


def at_least(x: arb, y: arb) -> bool:
    if not (x >= y or x < y):
        raise Undecided
    return x >= y


def last_place(y: arb) -> int:
    """Exponent of the last binary64 place of `y`, subnormal numbers included."""
    if y.is_zero():
        return -1074
    man, exp = y.mid().man_exp()
    return min(971, max(-1074, int(man).bit_length() + int(exp) - 53))


def ulp_error(got: float, exact: arb, place: int | None = None) -> float:
    """`|got - exact|` in units of `2^place`, or of the last binary64 place of `exact`. An
    infinite error stands for NaN, for a wrong infinity and for a zero of the wrong sign."""
    if place is None:
        if exact.is_zero():
            return 0.0 if got == 0.0 else math.inf
        if (math.copysign(1.0, got) < 0) != bool(exact < 0):
            return math.inf
        place = last_place(exact)
    if math.isnan(got):
        return math.inf
    if math.isinf(got):
        right = exact * math.copysign(1.0, got) >= arb(2) ** 1024 - arb(2) ** 970
        return 0.0 if right else math.inf
    return float(abs(exact - got) * arb(2) ** -place)


# Any positive number below 2^-1075 rounds to zero. Arb has no value for exp of a huge number.
def below_everything() -> arb:
    return arb(2) ** -3000


def erfcx_series(x: arb, first: int) -> arb:
    """`Sum (-1)^k (first + 2)(first + 4)... / (2 x^2)^k`. The terms change sign and decrease,
    so the error is less than the first one left out."""
    term = total = arb(1)
    for k in range(1, 40):
        term *= -(2 * k + first) / (2 * x * x)
        total += term
    return total + term * arb(0, 1)


def erfcx(x: arb) -> arb:
    if x > 1000000:
        return erfcx_series(x, -1) / (x * arb.pi().sqrt())
    return (x * x).exp() * x.erfc()


def erfcx_deriv(x: arb) -> arb:
    if x > 1000000:
        return -erfcx_series(x, 1) / (x * x * arb.pi().sqrt())
    return 2 * x * (x * x).exp() * x.erfc() - 2 / arb.pi().sqrt()


def ln_gamma(x: arb) -> arb:
    if x > 0:
        return x.lgamma()
    return (arb.pi() / abs(x.sin_pi())).log() - (1 - x).lgamma()


def normal_sf(x: arb) -> arb:
    if x > 100:
        return below_everything()
    if x < -(2**40):
        return 1 - below_everything()
    return (x / arb(2).sqrt()).erfc() / 2


def normal_pdf(x: arb) -> arb:
    if abs(x) > 100:
        return below_everything()
    return (-x * x / 2).exp() / (2 * arb.pi()).sqrt()


def normal_isf(q: arb) -> arb:
    if q == arb(0.5):
        return arb(0)
    if q > arb(0.5):
        return -normal_isf(1 - q)
    return arb(2).sqrt() * (2 * q).erfcinv()


def log1mexp(a: arb) -> arb:
    if a > 3000:
        return -below_everything()
    return (-(-a).expm1()).log() if a < 1 else (-(-a).exp()).log1p()


def log_sinh(x: arb) -> arb:
    if x < 1:
        return x.sinh().log()
    return x - arb.const_log2() + (log1mexp(2 * x) if x < 1000 else arb(0, 1) * below_everything())


def log_add_exp(a: arb, b: arb) -> arb:
    hi, lo = (a, b) if a >= b else (b, a)
    if lo - hi < -3000:
        return hi + below_everything() * arb(0.5, 0.5) if hi != 0 else below_everything()
    return hi + (lo - hi).exp().log1p()


def ln_beta(a: arb, b: arb) -> arb:
    return a.lgamma() + b.lgamma() - (a + b).lgamma()


def phi1(x: arb) -> arb:
    return x.expm1() / x if x != 0 else arb(1)


def phi2(x: arb) -> arb:
    return (x.expm1() - x) / (x * x) if x != 0 else arb(0.5)


def sinhc(x: arb) -> arb:
    return x.sinh() / x if x != 0 else arb(1)


def sinhc_e(x: arb) -> arb:
    return (x * x.cosh() - x.sinh()) / x**3 if x != 0 else arb(1) / 3


def asinc(x: arb) -> arb:
    return x.acos() / ((1 - x) * (1 + x)).sqrt() if x != 1 else arb(1)


def asinc_deriv(x: arb) -> arb:
    return (x * asinc(x) - 1) / ((1 - x) * (1 + x)) if x != 1 else -arb(1) / 3


def half_minus_atan_over_pi(t: arb) -> arb:
    return (1 / t).atan() / arb.pi() if t > 1 else arb(0.5) - t.atan() / arb.pi()


def atan2(y: arb, x: arb) -> arb:
    if x == 0 or abs(y) > abs(x):
        return (arb.pi() / 2 if y > 0 else -arb.pi() / 2) - (x / y).atan()
    if x > 0:
        return (y / x).atan()
    return (y / x).atan() + (arb.pi() if y >= 0 else -arb.pi())


def quadratic(a: arb, b: arb, c: arb) -> tuple[arb, arb]:
    """The real roots of `a x^2 + b x + c` in ascending order."""
    if a == 0:
        if b == 0:
            raise Outside
        return -c / b, -c / b
    square = b * b - 4 * a * c
    if square < 0:
        raise Outside
    lower, upper = (-b - square.sqrt()) / (2 * a), (-b + square.sqrt()) / (2 * a)
    return (lower, upper) if a > 0 else (upper, lower)


def triangle_area(a: arb, b: arb, c: arb) -> arb:
    factors = (-a + b + c, a - b + c, a + b - c)
    if any(f < 0 for f in factors):
        raise Outside
    return ((a + b + c) * factors[0] * factors[1] * factors[2]).sqrt() / 4


def complex_quotient(a: arb, b: arb, c: arb, d: arb) -> tuple[arb, arb]:
    """`(a + i b) / (c + i d)`."""
    square = c * c + d * d
    return (a * c + b * d) / square, (b * c - a * d) / square


def givens(f: arb, g: arb) -> tuple[arb, arb, arb]:
    """`c`, `s` and `r` with `c f + s g = r` and `c g = s f`, where `c >= 0`."""
    if g == 0:
        return arb(1), arb(0), f
    if f == 0:
        return arb(0), arb(1) if g > 0 else arb(-1), abs(g)
    r = (f * f + g * g).sqrt()
    r = r if f > 0 else -r
    return f / r, g / r, r


def nearest(y: arb) -> float:
    """The binary64 number next to `y`, the even one of two."""
    man, exp = y.mid().man_exp()
    drop = max(last_place(y) - int(exp), 0)
    kept, rest = divmod(abs(int(man)), 1 << drop)
    kept += (2 * rest, kept & 1) > (1 << drop, 0) if drop else 0
    e = int(exp) + drop
    size = math.ldexp(kept, e) if kept.bit_length() + e <= 1024 else math.inf
    return -size if man < 0 else size


def regularized_beta(x: arb, a: arb, b: arb) -> arb:
    """`I_x(a, b)`. Arb can take minutes for an `x` above 1/2, and it has no value for some tiny
    `a`. There the result is one minus the other tail, whose series is fast."""
    y = x.beta_lower(a, b, regularized=True) if x <= 0.5 else arb.nan()
    return y if narrow(y) else 1 - (1 - x).beta_lower(b, a, regularized=True)


def beta_tails(a: arb, b: arb, x: arb, y: arb) -> tuple[arb, arb]:
    """`I_x(a, b)` and `I_y(b, a)`. The smaller one of `x` and `y` is exact."""
    x, y = (x, 1 - x) if x <= y else (1 - y, y)
    return regularized_beta(x, a, b), regularized_beta(y, b, a)


def gamma_series(a: arb, x: arb) -> arb:
    """The lower tail `P(a, x)` from its power series. When each term is less than half of the
    one before, the terms left out add up to less than the last one."""
    term = total = arb(1)
    for k in itertools.count(1):
        term *= x / (a + k)
        total += term
        if x / (a + k + 1) < 0.5 and term < total * arb(2) ** -ctx.prec:
            break
    return (a * x.log() - x - (a + 1).lgamma()).exp() * (total + term * arb(0.5, 0.5))


def gamma_tails(a: arb, x: arb) -> tuple[arb, arb]:
    """`P(a, x)` and `Q(a, x)`. With many bits `gamma_lower` of Arb takes seconds and does not
    get more accurate, so the lower tail has two other forms."""
    upper = x.gamma_upper(a, regularized=1)
    lower = 1 - upper
    if not narrow(lower):
        lower = gamma_series(a, x)
    return lower, upper if narrow(upper) else 1 - lower


def student_t_sf(t: arb, nu: arb) -> arb:
    if t == 0:
        return arb(0.5)
    tail = regularized_beta(nu / (nu + t * t), nu / 2, arb(0.5)) / 2
    return tail if t > 0 else 1 - tail


def beta_quantile(a: arb, b: arb, p: arb, q: arb) -> tuple[arb, arb]:
    """A step of Newton's method from the result of the kernel, for the logarithm of the odds
    `x / (1 - x)`. It squares the relative error, so this reference is good but not proved."""
    if p > q:
        return beta_quantile(b, a, q, p)[::-1]
    x, y = BOUND["beta_quantile"](*map(float, (a, b, p, q)))
    if min(x, y) == 0.0:
        # Right if the quantile is below half of the smallest number
        half = arb(2) ** -1075
        if x == 0.0:
            right = at_least(regularized_beta(half, a, b), p)
        else:
            right = at_least(regularized_beta(half, b, a), 1 - p)
        least = below_everything() if right else arb(2) ** -1074
        return (least, 1 - least) if x == 0.0 else (1 - least, least)
    x, y = (arb(x), 1 - arb(x)) if x <= y else (1 - arb(y), arb(y))
    tail = regularized_beta(x, a, b)
    density = (a * x.log() + b * y.log() - ln_beta(a, b)).exp()
    odds = x / y * ((p / tail).log() * tail / density).exp()
    return odds / (1 + odds), 1 / (1 + odds)


def student_t_quantile(p: arb, nu: arb) -> arb:
    """A step of Newton's method for `ln |t|` from the result of the kernel."""
    if p == arb(0.5):
        return arb(0)
    t = arb(BOUND["student_t_quantile"](float(p), float(nu))[0])
    return student_t_root(t, 1 - p, nu) if p > arb(0.5) else -student_t_root(-t, p, nu)


def student_t_root(t: arb, q: arb, nu: arb) -> arb:
    """The number with the probability `q` above it, for a `t` next to it."""
    if not t.is_finite():
        # Right if the quantile rounds to infinity
        limit = arb(2) ** 1024 - arb(2) ** 970
        return limit if at_least(student_t_sf(limit, nu), q) else arb(0)
    tail = student_t_sf(t, nu)
    s = nu + t * t
    density = ((nu / 2) * (nu / s).log() + (t * t / s).log() / 2 - ln_beta(nu / 2, arb(0.5))).exp()
    if q < arb(0.25):
        return t * ((tail / q).log() * tail / density).exp()
    # Next to 1/2 the distance to it keeps the digits.
    middle = regularized_beta(t * t / s, arb(0.5), nu / 2) / 2
    return t * ((arb(0.5) - q - middle) / density).exp()


def sum_and_error(a: arb, b: arb) -> tuple[arb, arb]:
    s = arb(nearest(a + b)) if a + b != 0 else arb(0)
    return s, a + b - s


def product_and_error(a: arb, b: arb) -> tuple[arb, arb]:
    p = arb(nearest(a * b)) if a * b != 0 else arb(0)
    return p, a * b - p


def log_sum_exp(*xs: arb) -> arb:
    largest = functools.reduce(lambda a, b: a if a >= b else b, xs)
    return largest + sum(((x - largest).exp() for x in xs if x - largest > -3000), arb(0)).log()


# ============================================================================
# Calls into the C library
# ============================================================================

# The functions of the library by the name of their kernel
BOUND: dict[str, Callable[..., tuple[float, ...]]] = {}
CELL = ctypes.c_double * 1
POINTER = ctypes.POINTER(ctypes.c_double)
Bound = Callable[..., tuple[float, ...]]


def value(symbol: str, arguments: int = 1) -> Callable[[ctypes.CDLL], Bound]:
    """A function that returns its result."""

    def bind(lib: ctypes.CDLL) -> Bound:
        f = getattr(lib, f"rgsafemath_{symbol}")
        f.restype, f.argtypes = ctypes.c_double, [ctypes.c_double] * arguments
        return lambda *x: (f(*x),)

    return bind


class Pair(ctypes.Structure):
    _fields_ = (("hi", ctypes.c_double), ("lo", ctypes.c_double))


def pair(symbol: str) -> Callable[[ctypes.CDLL], Bound]:
    """A function of two numbers that returns a number and its error."""

    def bind(lib: ctypes.CDLL) -> Bound:
        f = getattr(lib, f"rgsafemath_{symbol}")
        f.restype, f.argtypes = Pair, [ctypes.c_double] * 2

        def call(a: float, b: float) -> tuple[float, float]:
            y = f(a, b)
            return y.hi, y.lo

        return call

    return bind


def outputs(symbol: str, arguments: int, results: int, keep: slice = slice(None)):
    """A function that writes its results through pointers. One left out stays NaN."""

    def bind(lib: ctypes.CDLL) -> Bound:
        f = getattr(lib, f"rgsafemath_{symbol}")
        f.restype = None
        f.argtypes = [ctypes.c_double] * arguments + [POINTER] * results
        cells = [CELL() for _ in range(results)]

        def call(*x: float) -> tuple[float, ...]:
            for cell in cells:
                cell[0] = math.nan
            f(*x, *cells)
            return tuple(cell[0] for cell in cells)[keep]

        return call

    return bind


def of_list(symbol: str) -> Callable[[ctypes.CDLL], Bound]:
    """A function of a pointer and a length."""

    def bind(lib: ctypes.CDLL) -> Bound:
        f = getattr(lib, f"rgsafemath_{symbol}")
        f.restype, f.argtypes = ctypes.c_double, [POINTER, ctypes.c_size_t]
        return lambda *x: (f((ctypes.c_double * len(x))(*x), len(x)),)

    return bind


def slice_of(symbol: str, arguments: int = 1) -> Callable[[ctypes.CDLL], Bound]:
    """A slice function, called with one element."""

    def bind(lib: ctypes.CDLL) -> Bound:
        f = getattr(lib, f"rgsafemath_{symbol}_slice")
        f.restype, f.argtypes = ctypes.c_int32, [POINTER] * (arguments + 1) + [ctypes.c_size_t]
        cells = [CELL() for _ in range(arguments + 1)]

        def call(*x: float) -> tuple[float]:
            for cell, number in zip(cells, x):
                cell[0] = number
            f(*cells, 1)
            return (cells[-1][0],)

        return call

    return bind


# ============================================================================
# Kernels with one argument
# ============================================================================


@dataclass
class Kernel:
    """`limit` is the largest error of the documents in ULP, `beside` an absolute one that they
    allow on top. `None` marks a kernel for which they state no error. The error of a `joint`
    result is in units of the last place of its largest part."""

    call: Callable[[ctypes.CDLL], Bound]
    exact: Callable
    points: Callable[[], Iterable]
    limit: float | None = None
    beside: float = 0.0
    slices: str = ""
    joint: bool = False


E = math.e
NEAR_BRANCH = [-1 / E + 2.0**-k for k in range(2, 54)] + [-1 / E]


def logarithm_points() -> Iterator[float]:
    yield from (x for x in logarithm_candidates() if x > 0.0)


def logarithm_candidates() -> Iterator[float]:
    yield from binades(TINY)
    # Limits of the 128 intervals of the table and their centers
    for e in (-1074, -1060, -1023, -1022, -1021, -54, -2, -1, 0, 1, 2, 54, 1000, 1022):
        for k in range(256, 513):
            yield from (shifted(math.ldexp(k / 512, e), d) for d in range(-3, 4))
    for k in range(512, 1025):
        yield from (shifted(k / 512, d) for d in range(-6, 7))
    yield from around([0.6875, 1.375, 1.0], near=3000)
    yield from (10.0**k for k in range(-323, 309))


def ln1p_points() -> Iterator[float]:
    yield from binades(-1.0 + 2.0**-53)
    for k in range(1, 2049):
        yield from (shifted(k / 512 - 1.0, d) for d in range(-4, 5))
    yield from around([-(2.0**-7), 2.0**-7, 2.0**-30, 1.0, -0.5, -0.3125, 0.375], near=2000)
    yield from (2.0**-k - 1.0 for k in range(54))


def exp_points() -> Iterator[float]:
    yield from binades(-746.0, 710.0)
    ln2 = math.log(2.0)
    for k in itertools.chain(range(-2200, 2200), range(-68900, 65600, 13)):
        yield from (shifted(k * ln2 / 64, d) for d in (-2, -1, 0, 1, 2))
    limits = [number(0x40862E42FEFA39EF), number(0xC0874910D52D3052), -706.0, 709.0, -708.4, 1.0]
    yield from around([*limits, -745.1332191019411, -(2.0**-54), 2.0**-54, -39.0, 45.0], near=2000)


def atan_points() -> Iterator[float]:
    yield from binades()
    yield from lattice(1 / 64, -2.0, 2.0, near=12)
    yield from lattice(1 / 128, -1.1, 1.1, near=4)
    yield from (1 / x for x in lattice(1 / 64, 1 / 64, 1.0, near=3))
    yield from around([s * c for c in (2e-10, 1e-8, 1 / 64, 1.0, 1e18, 1e150) for s in (1, -1)])


def erf_points() -> Iterator[float]:
    yield from binades(-40.0, 40.0)
    yield from lattice(1 / 128, -27.5, 27.5)
    yield from around([s * c for c in (0.5, 6.0, 6.5, 26.5, 27.3, 2.0**-60, 1.0) for s in (1, -1)])


def erfcx_points() -> Iterator[float]:
    yield from binades(-26.62)
    yield from lattice(1 / 128, -26.6, 40.0)
    yield from around([1e15, -6.5, -26.6, -26.628735713751492, 1e162, 10.0, 0.5, -0.5, 1.0])


def lambert_points() -> Iterator[float]:
    yield from binades(-1 / E)
    yield from around([-0.32, -0.22, -0.05, 0.05, 1.0, E, *NEAR_BRANCH])
    # W is a multiple of 1/16
    yield from (shifted(w * math.exp(w), d) for w in lattice(1 / 16, -1, 700, 0) for d in range(3))


def lambert_wm1_points() -> Iterator[float]:
    yield from binades(-1 / E, -TINY)
    yield from around([-0.32, *NEAR_BRANCH])
    yield from (shifted(w * math.exp(w), d) for w in lattice(1 / 16, -740, -1, 0) for d in range(3))


def phi_points() -> Iterator[float]:
    yield from binades(-MAX, 723.0)
    ln2 = math.log(2.0)
    yield from (shifted(k * ln2 / 64, d) for k in range(-6000, 66800, 5) for d in (-1, 0, 1))
    limits = (-0.5, 0.5, -45.0, -40.0, -1e18, 709.0, 709.78, 716.3568913878179, 722.9, 1.0)
    yield from around(limits, near=300)


def turn_points() -> Iterator[float]:
    yield from binades(-(2.0**54), 2.0**54)
    yield from lattice(1 / 64, -4.0, 4.0, near=12)
    for k in range(3, 53):
        for f in (0.25, 0.5, 0.75, 1.0, 1.25):
            c = 2.0**k + f
            yield from (s * shifted(c, d) for d in range(-3, 4) for s in (1, -1))
    yield from around([2.0**-900, 2.0**49, 2.0**52, 0.25, 0.5, 0.75, 1.0], near=300)


def sinhc_points() -> Iterator[float]:
    yield from binades(-723.6, 723.6)
    yield from lattice(1 / 32, -20.0, 20.0)
    yield from around([1.0, 680.0, 709.0, 717.05, 723.65, 717.0], near=300)


@functools.lru_cache(maxsize=None)
def ln_gamma_zeros() -> list[float]:
    """The last number before each zero of `ln|Gamma|` between -40 and -2."""

    def sign(x: float) -> bool:
        return bool(enclose(ln_gamma, x)[0] > 0)

    zeros = []
    for n in range(2, 40):
        middle, next_to_n = -n - 0.5, shifted(-float(n), -1)
        for lo, hi in ((middle, next_to_n), (shifted(-n - 1.0, 1), middle)):
            if sign(lo) == sign(hi):
                continue
            a, b = ordinal(lo), ordinal(hi)
            first = sign(lo)
            while b - a > 1:
                mid = (a + b) // 2
                a, b = (mid, b) if sign(number(mid)) == first else (a, mid)
            zeros.append(number(a))
    return zeros


def ln_gamma_points() -> Iterator[float]:
    yield from (x for x in binades(-(2.0**52)) if x > 0 or x != math.floor(x))
    halves = (k / 2 for k in range(-800, 801))
    cases = itertools.chain(
        around([-0.5, 0.5, 1.5, 2.5, 8.0, -18.0, 1.0, 2.0, number(0x7F5754D9278B51A7)], near=300),
        (shifted(h, d) for h in halves for d in (-3, -2, -1, 0, 1, 2, 3)),
        around(ln_gamma_zeros(), near=20),
        (-(2.0**k) + f for k in range(3, 52) for f in (0.5, 0.25, -0.25, 2.0 ** (k - 52))),
    )
    yield from (x for x in cases if x > 0 or (x != math.floor(x) and x > -(2.0**52)))


def normal_points() -> Iterator[float]:
    yield from binades(-60.0, 60.0)
    yield from lattice(1 / 64, -39.0, 39.0)
    yield from around([s * c for c in (0.7, 8.3, 38.4, 38.5, 38.6, 2.0**-60) for s in (1, -1)])


def probability_points() -> Iterator[float]:
    yield from binades(TINY, 1.0 - 2.0**-53)
    yield from (1.0 - 2.0**-k for k in range(1, 54))
    yield from (0.5 + s * 2.0**-k for k in range(2, 55) for s in (1, -1))
    yield from lattice(1 / 1024, 1 / 1024, 1023 / 1024)
    limits = around([0.075, 0.925, 0.25, 0.75, 0.5, math.exp(-25.0)], near=300)
    yield from (x for x in limits if x < 1.0)


def log1mexp_points() -> Iterator[float]:
    yield from binades(TINY, 750.0)
    ln2 = math.log(2.0)
    yield from (shifted(k * ln2 / 64, d) for k in range(1, 3000) for d in (-1, 0, 1))
    yield from around([ln2, 708.0, 708.4, 745.13, 23.0, 1.0, 36.0], near=300)


def log_sinh_points() -> Iterator[float]:
    ln2 = math.log(2.0)
    limits = around([23.0, 0.5, 0.85, 0.92, ln2, ln2 / 2])
    points = itertools.chain(binades(TINY), lattice(1 / 256, 1 / 256, 24.0), limits)
    yield from (x for x in points if not 0.85 < x < 0.92)


def log_sinh_zero() -> Iterator[float]:
    yield from around([math.asinh(1.0)])
    yield from uniform(0.85, 0.92, 20000)


def asinc_points() -> Iterator[float]:
    yield from (x for x in unit_points() if x > -1.0)


def unit_points() -> Iterator[float]:
    yield from binades(-1.0, 1.0)
    yield from lattice(1 / 512, -1.0, 1.0, near=6)
    yield from around(
        [
            0.97,
            0.7126524591891512,
            -0.7126524591891512,
            0.7071067811865476,
            -0.7071067811865476,
            0.7015172645143205,
            -0.7015172645143205,
            0.5,
            -0.5,
            -0.17364817766693033,
        ],
        near=300,
    )
    yield from (s * (1.0 - 2.0**-k) for k in range(1, 54) for s in (1, -1))
    yield from (s * shifted(1.0, -k) for k in range(1, 3000) for s in (1, -1))
    yield from uniform(0.9, 0.97, 20000)
    yield from uniform(-1.0, 1.0, 40000)


ONE = {
    "ln": Kernel(value("ln_certified"), arb.log, logarithm_points, 0.501, slices="ln"),
    "ln_fast": Kernel(value("ln_fast"), arb.log, logarithm_points, 1.501, slices="ln_fast"),
    "ln1p": Kernel(value("ln1p_certified"), arb.log1p, ln1p_points, 0.501, slices="ln1p"),
    "log2": Kernel(
        value("log2_certified"), lambda x: x.log() / arb.const_log2(), logarithm_points, 0.501
    ),
    "log10": Kernel(
        value("log10_certified"), lambda x: x.log() / arb.const_log10(), logarithm_points, 0.501
    ),
    "exp": Kernel(value("exp_certified"), arb.exp, exp_points, 0.502, slices="exp"),
    "expm1": Kernel(value("expm1_certified"), arb.expm1, exp_points, 0.502, slices="expm1"),
    "atan": Kernel(value("atan_certified"), arb.atan, atan_points, 0.501, slices="atan"),
    "half_minus_atan_over_pi": Kernel(
        value("half_minus_atan_over_pi"), half_minus_atan_over_pi, atan_points, 0.501
    ),
    "asin": Kernel(slice_of("asin"), arb.asin, unit_points, 0.501, slices="asin"),
    "acos": Kernel(slice_of("acos"), arb.acos, unit_points, 0.501, slices="acos"),
    "asinc": Kernel(value("asinc_certified"), asinc, asinc_points),
    "asinc_deriv": Kernel(value("asinc_deriv_certified"), asinc_deriv, asinc_points),
    "erf": Kernel(value("erf_certified"), arb.erf, erf_points, 0.505, slices="erf"),
    "erfc": Kernel(value("erfc_certified"), arb.erfc, erf_points, 0.511, slices="erfc"),
    "erfcx": Kernel(value("erfcx_certified"), erfcx, erfcx_points, 0.510, slices="erfcx"),
    "erfcx_deriv": Kernel(
        value("erfcx_deriv_certified"),
        erfcx_deriv,
        erfcx_points,
        0.503,
        slices="erfcx_deriv_certified",
    ),
    "lambert_w0": Kernel(value("lambert_w0_certified"), arb.lambertw, lambert_points, 0.519),
    "lambert_wm1": Kernel(
        value("lambert_wm1_certified"), lambda x: x.lambertw(-1), lambert_wm1_points, 0.509
    ),
    "phi1": Kernel(value("phi1_certified"), phi1, phi_points, 0.519, slices="phi1"),
    "phi2": Kernel(value("phi2_certified"), phi2, phi_points, 0.508, slices="phi2"),
    "sinpi": Kernel(value("sinpi_certified"), arb.sin_pi, turn_points, 0.511, slices="sinpi"),
    "cospi": Kernel(value("cospi_certified"), arb.cos_pi, turn_points, 0.511, slices="cospi"),
    "sincospi": Kernel(
        outputs("sincospi", 1, 2), lambda x: (x.sin_pi(), x.cos_pi()), turn_points, 0.511
    ),
    "sinhc": Kernel(outputs("sinhc_pair", 1, 2, slice(1)), sinhc, sinhc_points, 0.514),
    "sinhc_e": Kernel(outputs("sinhc_pair", 1, 2, slice(1, 2)), sinhc_e, sinhc_points, 0.510),
    "ln_gamma": Kernel(
        value("ln_gamma_certified"), ln_gamma, ln_gamma_points, 0.506, beside=2.0**-63
    ),
    "normal_sf": Kernel(value("normal_sf_certified"), normal_sf, normal_points, 0.511),
    "normal_cdf": Kernel(
        value("normal_cdf_certified"), lambda x: normal_sf(-x), normal_points, 0.511
    ),
    "normal_pdf": Kernel(value("normal_pdf_certified"), normal_pdf, normal_points, 0.502),
    "normal_isf": Kernel(value("normal_isf_certified"), normal_isf, probability_points, 0.508),
    "normal_quantile": Kernel(
        value("normal_quantile_certified"), lambda p: -normal_isf(p), probability_points, 0.508
    ),
    "log1mexp": Kernel(value("log1mexp"), log1mexp, log1mexp_points, 0.502),
    "log_sinh_positive": Kernel(value("log_sinh_positive"), log_sinh, log_sinh_points, 0.501),
    "log_sinh_positive near its zero": Kernel(value("log_sinh_positive"), log_sinh, log_sinh_zero),
}

# ============================================================================
# Kernels with several arguments
# ============================================================================


def small_and_large() -> list[float]:
    """Positive numbers from every part of the range, with some that need all bits."""
    powers = [2.0**k for k in (-1074, -1073, -1022, -1021, -600, -100, -54, -53, -20, -3)]
    powers += [2.0**k for k in (-1, 0, 1, 3, 20, 53, 54, 100, 600, 1021, 1023)]
    others = [shifted(1.0, -1), shifted(1.0, 1), 3.0, 1 / 3, 0.1, 1e-300, 1e-160, 1e160, 1e300]
    return [*powers, *others, shifted(2.0**-1022, -1), MAX]


def finite_sums() -> Iterator[tuple[float, float]]:
    yield from (p for p in signed_pairs() if math.isfinite(p[0] + p[1]))


def ordered_sums() -> Iterator[tuple[float, float]]:
    yield from (p for p in finite_sums() if abs(p[0]) >= abs(p[1]))


def finite_products() -> Iterator[tuple[float, float]]:
    yield from (p for p in signed_pairs() if math.isfinite(p[0] * p[1]))


def signed_pairs() -> Iterator[tuple[float, float]]:
    draw = random.Random(21)
    grid = [s * x for x in small_and_large() for s in (1, -1)]
    yield from itertools.product(grid, grid)
    for _ in range(60000):
        a, b = (draw.uniform(1.0, 2.0) * draw.choice((1, -1)) for _ in range(2))
        yield math.ldexp(a, draw.randrange(-4, 5)), math.ldexp(b, draw.randrange(-4, 5))


def atan2_pairs() -> Iterator[tuple[float, float]]:
    yield from signed_pairs()
    draw = random.Random(22)
    # Quotients next to a node of the table, to the limits of atan and to 1
    for t in (2e-10, 1e-8, *(k / 64 for k in range(1, 65)), 1.5, 2.0, 7.0, 1e18, 1e300):
        for _ in range(100):
            x = math.ldexp(draw.uniform(1.0, 2.0), draw.randrange(-30, 30))
            for s in (1, -1):
                yield shifted(t * x, draw.randrange(-3, 4)), s * x


def log_add_exp_pairs() -> Iterator[tuple[float, float]]:
    yield from signed_pairs()
    draw = random.Random(23)
    for _ in range(60000):
        a = draw.uniform(-750.0, 750.0)
        yield a, a + draw.uniform(-40.0, 40.0)
        yield draw.uniform(-2.0, 2.0), draw.uniform(-2.0, 2.0)
    # d = lo - hi next to the limits -746 and -700, and next to the nodes of exp
    for d in (-746.0, -745.2, -700.0, -math.log(2.0), -math.log(2.0) / 64, 0.0):
        for _ in range(200):
            a = draw.uniform(-1.0, 1.0) * 2.0 ** draw.randrange(-10, 11)
            yield a, a + shifted(d, draw.randrange(-3, 4))


def zero_curve() -> Iterator[tuple[float, float]]:
    """Arguments of `log_add_exp` with a result next to zero."""
    draw = random.Random(24)
    for _ in range(40000):
        a = -math.ldexp(draw.uniform(1.0, 2.0), draw.randrange(-60, 10))
        b = math.log(-math.expm1(a)) if a > -0.7 else math.log1p(-math.exp(a))
        yield a, shifted(b, draw.randrange(-2, 3))


def positive_pairs() -> Iterator[tuple[float, float]]:
    grid = [*small_and_large(), shifted(8.0, -1), 8.0, 2.0**80, 2.0**1000, 1.5, 2.0, 0.5, 100.5]
    yield from itertools.product(grid, grid)
    draw = random.Random(25)
    for _ in range(8000):
        yield tuple(math.ldexp(draw.uniform(1.0, 2.0), draw.randrange(-40, 90)) for _ in range(2))


# Parameters of the distributions: small ones, the limits of the methods, and moderate ones
SMALL = [2.0**-1074, 1e-300, 2.0**-900, 2.0**-600, 1e-100, 1e-20, 2.0**-20, 0.01]
PARAMETERS = [*SMALL, 0.5, 1.0, 1.5, 2.5, shifted(8.0, -1), 8.0, shifted(12.0, -1), 12.0]
PARAMETERS += [30.5, 100.0, 1000.5, 2.0**15]
PROBABILITIES = [2.0**-1074, 1e-300, 1e-100, 1e-20, 1e-5, 0.1, 0.25, shifted(0.5, -1), 0.5]
PROBABILITIES += [1.0 - p for p in PROBABILITIES[3:7]] + [1.0 - 2.0**-53]


def beta_quantile_points() -> Iterator[tuple[float, float, float, float]]:
    for a, b in itertools.product(PARAMETERS, repeat=2):
        yield from ((a, b, p, 1.0 - p) for p in PROBABILITIES)
        yield a, b, 1.0 - 1e-100, 1e-100


def beta_inc_points() -> Iterator[tuple[float, float, float, float]]:
    """Both the points where a tail has a given value, and points next to the limits."""
    for a, b, p, q in beta_quantile_points():
        x, y = BOUND["beta_quantile"](a, b, p, q)
        if 0.0 < min(x, y):
            yield a, b, x, y
    for a, b in itertools.product(PARAMETERS, repeat=2):
        mean = a / (a + b)
        for x in (TINY, 1e-300, 1e-10, 3.0 / b, mean, 1.3 * mean, 0.5, 1.0 - 1e-10, 1.0 - 2.0**-53):
            if 0.0 < x < 1.0:
                yield a, b, x, 1.0 - x


def gamma_inc_points() -> Iterator[tuple[float, float]]:
    for a in [*PARAMETERS, *spread(1e-3, 1e4, 60)]:
        yield from ((a, x) for x in (TINY, 1e-300, 1e-100, 1e-10, 0.1, 1.0, 20.0, 700.0, 745.0))
        yield from ((a, shifted(3.0, d)) for d in (-1, 0, 1))
        for f in (1e-3, 0.1, 0.5, 0.7, 0.9, 0.99, 1.0, 1.01, 1.1, 1.3, 1.5, 2.0, 5.0, 20.0):
            if a * f > 0.0:
                yield a, a * f


def student_points() -> Iterator[tuple[float, float]]:
    ts = [TINY, 1e-300, *(shifted(2.0**-60, d) for d in (-1, 0, 1)), 1e-8, 0.1, 1.0, 2.5, 8.0]
    ts += [30.0, 1e3, 1e20, 1e160, 1e300, MAX]
    for nu in [*PARAMETERS, 2.0, 3.0, *spread(1e-3, 1e4, 60)]:
        limits = [math.sqrt(nu), math.sqrt(3.0 / nu) if nu > 1e-300 else 1.0]
        yield from ((s * t, nu) for t in [*ts, *limits] for s in (1, -1))


def student_quantile_points() -> Iterator[tuple[float, float]]:
    for nu in [*PARAMETERS, 2.0, 3.0, *spread(1e-3, 1e4, 60)]:
        yield from ((p, nu) for p in PROBABILITIES)


def triples() -> Iterator[tuple[float, float, float]]:
    """All combinations of 19 magnitudes with both signs, and random numbers near each other."""
    sizes = [2.0**k for k in (-1074, -1022, -600, -537, -530, -100, -53, 0, 1, 53, 511, 600, 1023)]
    sizes += [shifted(1.0, 1), 3.0, 1e-300, 1e-160, 1e160, MAX]
    grid = [s * x for x in sizes for s in (1, -1)]
    yield from itertools.product(grid, grid, grid)
    draw = random.Random(26)
    for _ in range(60000):
        yield tuple(
            math.ldexp(draw.uniform(1.0, 2.0) * draw.choice((1, -1)), draw.randrange(-6, 7))
            for _ in range(3)
        )


def sum_of_product_triples() -> Iterator[tuple[float, float, float]]:
    """`a b + c` with a cancellation, and with a result among the subnormal numbers."""
    yield from triples()
    draw = random.Random(27)
    for _ in range(60000):
        a, b = (draw.uniform(1.0, 2.0) * draw.choice((1, -1)) for _ in range(2))
        yield a, b, shifted(-a * b, draw.randrange(-2, 3))
        k = draw.randrange(-1080, -960)
        yield (
            math.ldexp(a, k // 2),
            math.ldexp(b, k - k // 2),
            draw.choice((1, -1)) * number(draw.randrange(1 << draw.randrange(1, 60))),
        )


def quadratic_triples() -> Iterator[tuple[float, float, float]]:
    yield from triples()
    draw = random.Random(28)
    for _ in range(60000):
        # Nearly equal roots
        a, c = (draw.uniform(1.0, 2.0) for _ in range(2))
        k = draw.randrange(-500, 500) if draw.random() < 0.5 else 0
        a, c = math.ldexp(a, k), math.ldexp(c, -k + 2 * draw.randrange(-3, 4))
        s = draw.choice((1, -1))
        yield s * a, shifted(2.0 * math.sqrt(a) * math.sqrt(c), draw.randrange(-4, 5)), s * c
        # Coefficients of any size
        yield tuple(
            draw.choice((1, -1)) * number(draw.randrange(1, ordinal(MAX))) for _ in range(3)
        )


def triangle_triples() -> Iterator[tuple[float, float, float]]:
    grid = [*small_and_large(), 2.0**-500, 2.0**-340, 1e-170, 1e-110]
    yield from itertools.product(grid, grid, grid)
    draw = random.Random(29)
    for _ in range(60000):
        # Needles: one side is nearly the sum, or nearly the difference, of the others
        y, k = draw.uniform(1.0, 2.0), draw.randrange(-600, 500)
        z = y * draw.random() * 2.0 ** -draw.choice((0, 0, 1, 5, 20, 50, 200, 400))
        for x in (shifted(y + z, draw.randrange(-3, 4)), shifted(y, draw.randrange(-3, 4))):
            yield tuple(math.ldexp(v, k) for v in (x, y, z))
        yield tuple(draw.uniform(1.0, 2.0) for _ in range(3))


def complex_quadruples() -> Iterator[tuple[float, float, float, float]]:
    sizes = (2.0**-1074, 2.0**-1022, 1e-300, 1e-160, 1.0, shifted(1.0, 1), 3.0, 1e160, 1e300, MAX)
    grid = [0.0, *(s * x for x in sizes for s in (1, -1))]
    yield from (q for q in itertools.product(grid, repeat=4) if q[2] != 0.0 or q[3] != 0.0)
    draw = random.Random(30)
    for _ in range(100000):
        yield tuple(
            math.ldexp(draw.uniform(1.0, 2.0) * draw.choice((1, -1)), draw.randrange(-12, 13))
            for _ in range(4)
        )


def probability_lists() -> Iterator[tuple[float, ...]]:
    """Lists with a sum of nearly 1."""
    draw = random.Random(31)
    for _ in range(60000):
        rest, parts = 1.0, []
        for _ in range(draw.randrange(1, 40)):
            part = rest * draw.random() ** draw.choice((0.1, 1, 10))
            parts.append(part)
            rest -= part
        parts.append(shifted(rest, -draw.randrange(1 << draw.randrange(1, 50))))
        draw.shuffle(parts)
        yield tuple(parts)


def term_lists() -> Iterator[tuple[float, ...]]:
    draw = random.Random(32)
    for _ in range(40000):
        width = 10.0 ** draw.randrange(-3, 4)
        center = draw.choice((0.0, 0.0, 1.0, -30.0, 700.0, -745.0, 1e5, 1e300))
        count = draw.choice((1, 2, 3, 8, 15, 16, 17, 40, 300))
        yield tuple(center + draw.uniform(-width, width) for _ in range(count))


SEVERAL = {
    "atan2": Kernel(slice_of("atan2", 2), atan2, atan2_pairs, slices="atan2"),
    "log_add_exp": Kernel(value("log_add_exp_certified", 2), log_add_exp, log_add_exp_pairs, 0.501),
    "log_add_exp near a zero": Kernel(value("log_add_exp_certified", 2), log_add_exp, zero_curve),
    "ln_beta": Kernel(
        value("ln_beta_certified", 2), ln_beta, positive_pairs, 0.501, beside=2.0**-70
    ),
    "beta_inc": Kernel(outputs("beta_inc_certified", 4, 2), beta_tails, beta_inc_points, 0.501),
    "beta_quantile": Kernel(
        outputs("beta_quantile_certified", 4, 2), beta_quantile, beta_quantile_points, 0.501
    ),
    "gamma_inc": Kernel(outputs("gamma_inc_certified", 2, 2), gamma_tails, gamma_inc_points, 0.502),
    "student_t_sf": Kernel(value("student_t_sf_certified", 2), student_t_sf, student_points, 0.501),
    "student_t_cdf": Kernel(
        value("student_t_cdf_certified", 2),
        lambda t, nu: student_t_sf(-t, nu),
        student_points,
        0.501,
    ),
    "student_t_quantile": Kernel(
        value("student_t_quantile_certified", 2), student_t_quantile, student_quantile_points, 0.502
    ),
    "two_sum": Kernel(pair("two_sum"), sum_and_error, finite_sums, 0.5),
    "fast_two_sum": Kernel(pair("fast_two_sum"), sum_and_error, ordered_sums, 0.5),
    "two_prod": Kernel(pair("two_prod"), product_and_error, finite_products, 0.5),
    "two_prod_fma": Kernel(pair("two_prod_fma"), product_and_error, finite_products, 0.5),
    "exact_fma": Kernel(
        value("exact_fma", 3), lambda a, b, c: a * b + c, sum_of_product_triples, 0.5
    ),
    "solve_quadratic_real": Kernel(
        outputs("solve_quadratic_real", 3, 2), quadratic, quadratic_triples
    ),
    "kahan_triangle_area": Kernel(value("kahan_triangle_area", 3), triangle_area, triangle_triples),
    "robust_complex_div": Kernel(
        outputs("robust_complex_div", 4, 2), complex_quotient, complex_quadruples, joint=True
    ),
    "safe_givens": Kernel(outputs("safe_givens", 2, 3), givens, signed_pairs),
    "one_minus_sum": Kernel(
        of_list("one_minus_sum"), lambda *p: 1 - sum(p, arb(0)), probability_lists
    ),
    "log_sum_exp": Kernel(of_list("log_sum_exp_certified"), log_sum_exp, term_lists),
}

KERNELS = ONE | SEVERAL


# ============================================================================
# Search
# ============================================================================


def start_worker(path: str) -> None:
    lib = ctypes.CDLL(path)
    BOUND.update((name, kernel.call(lib)) for name, kernel in KERNELS.items())


def slice_differences(path: str, name: str, points: list) -> list[tuple]:
    """Inputs at which the slice function returns other bits than the scalar one."""
    symbol = KERNELS[name].slices
    if not symbol:
        return []
    n, arguments = len(points), len(points[0])
    f = getattr(ctypes.CDLL(path), f"rgsafemath_{symbol}_slice")
    f.restype, f.argtypes = ctypes.c_int32, [POINTER] * (arguments + 1) + [ctypes.c_size_t]
    arrays = [(ctypes.c_double * n)(*(p[k] for p in points)) for k in range(arguments)]
    out = (ctypes.c_double * n)()
    f(*arrays, out, n)
    pairs = ((p, (y,), BOUND[name](*p)) for p, y in zip(points, out))
    return [case for case in pairs if hexadecimal(case[1]) != hexadecimal(case[2])]


def hexadecimal(numbers: Iterable[float]) -> str:
    return " ".join(x.hex() for x in numbers)


@dataclass
class Result:
    """What one worker found: the largest errors with their inputs, the number of infinite ones,
    the number of inputs outside of the domain, where the kernel returns NaN, and the inputs for
    which no interval was narrow enough."""

    worst: list[tuple] = field(default_factory=list)
    wrong: int = 0
    outside: int = 0
    unresolved: list[tuple] = field(default_factory=list)


def measure(name: str, points: list, keep: int) -> Result:
    kernel, call, result = KERNELS[name], BOUND[name], Result()
    for x in points:
        got = call(*x)
        try:
            exact = enclose(kernel.exact, *x)
        except Outside:
            exact = None
        except (Unresolved, ValueError, ZeroDivisionError):
            if not all(map(math.isnan, got)):
                result.unresolved.append((x, got))
                continue
            exact = None
        if exact is None:
            if all(map(math.isnan, got)):
                result.outside += 1
                continue
            error, shown = math.inf, "none"
        else:
            place = max(map(last_place, exact)) if kernel.joint else None
            error = max(ulp_error(y, z, place) for y, z in zip(got, exact, strict=True))
            if kernel.beside and math.isfinite(error):
                error = max(0.0, error - math.ldexp(kernel.beside, -last_place(exact[0])))
            shown = " ".join(z.str(40, radius=False) for z in exact)
        entry = (error, x, got, shown)
        if len(result.worst) < keep:
            heapq.heappush(result.worst, entry)
        else:
            heapq.heappushpop(result.worst, entry)
        result.wrong += error == math.inf
    return result


def chunks(items: list, size: int) -> Iterator[list]:
    return (items[i : i + size] for i in range(0, len(items), size))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("library", help="the compiled C library")
    parser.add_argument("--kernel", nargs="+", choices=KERNELS, default=list(KERNELS))
    parser.add_argument("--worst", type=int, default=3, help="inputs to print for each kernel")
    parser.add_argument("--processes", type=int, default=multiprocessing.cpu_count())
    options = parser.parse_args()
    start_worker(options.library)
    failed = []
    with multiprocessing.Pool(options.processes, start_worker, [options.library]) as pool:
        for name in options.kernel:
            started = time.monotonic()
            kernel = KERNELS[name]
            points = [p if isinstance(p, tuple) else (p,) for p in dict.fromkeys(kernel.points())]
            jobs = [(name, part, options.worst) for part in chunks(points, 1000)]
            parts = pool.starmap(measure, jobs, chunksize=1)
            worst = heapq.nlargest(options.worst, (w for p in parts for w in p.worst))
            unresolved = [u for p in parts for u in p.unresolved]
            different = slice_differences(options.library, name, points)
            largest = worst[0][0] if worst else 0.0
            stated = "none" if kernel.limit is None else f"{kernel.limit:.3f}"
            over = kernel.limit is not None and largest > kernel.limit
            if over or unresolved or different:
                failed.append(name)
            print(
                f"{name:31} inputs {len(points):8} largest {largest:.6g} stated {stated}"
                f" wrong {sum(p.wrong for p in parts)} outside {sum(p.outside for p in parts)}"
                f" unresolved {len(unresolved)} slice differs {len(different)}"
                f" {time.monotonic() - started:.0f} s{'  ABOVE' if over else ''}",
                flush=True,
            )
            for error, x, got, exact in worst:
                print(f"    {error:.6g}  f({hexadecimal(x)}) = {hexadecimal(got)}  exact {exact}")
            for x, got in unresolved[: options.worst]:
                print(f"    unresolved f({hexadecimal(x)}) = {hexadecimal(got)}")
            for x, y, z in different[: options.worst]:
                print(f"    slice f({hexadecimal(x)}) = {hexadecimal(y)}, scalar {hexadecimal(z)}")
    print("above the stated error, unresolved or different:", " ".join(failed) or "none")
    return bool(failed)


if __name__ == "__main__":
    sys.exit(main())
