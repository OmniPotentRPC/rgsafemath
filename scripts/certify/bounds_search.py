#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy>=1.26"]
# ///
# MIT License
# Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>
"""Compare the error bounds of the library with the exact errors.

The exact values come from integer and rational arithmetic, so a miss is a proved one. The cases
aim at what a bound can forget: sums that cancel, long recurrences, products that underflow,
numbers next to the largest one, matrices next to a singular one.

    comp_clenshaw               a value and a bound of its error
    ozaki2_dot, ozaki2_gemm     the same
    goal_cert_*                 intervals for a mean and a variance
    sym_gev_*, ogita_aishima_*  distances from an eigenvalue
    proves_positive_definite    a proof
    proves_noise_floor          a diagonal floor proof

A bound that is not finite, and an error code, are no statements and never a miss.

Usage:
    bounds_search.py LIBRARY [--kernel NAME ...]

Exits with status 1 when a bound is too small.
"""

from __future__ import annotations

import argparse
import ctypes
import math
import random
import sys
import time
from collections.abc import Callable, Iterable, Iterator
from fractions import Fraction

import numpy as np

# `(m, e)` stands for m 2^e.
Dyadic = tuple[int, int]
Matrix = list[list[Fraction]]

ONE_BELOW = math.nextafter(1.0, 0.0)


def dyadic(x: float) -> Dyadic:
    numerator, denominator = float(x).as_integer_ratio()
    return numerator, 1 - denominator.bit_length()


def total(terms: Iterable[Dyadic]) -> Dyadic:
    terms = list(terms) or [(0, 0)]
    e = min(f for _, f in terms)
    return sum(m << f - e for m, f in terms), e


def times(a: Dyadic, b: Dyadic) -> Dyadic:
    return a[0] * b[0], a[1] + b[1]


def minus(a: Dyadic) -> Dyadic:
    return -a[0], a[1]


def nearest(a: Dyadic) -> float:
    m, e = a
    return float(m << e) if e >= 0 else m / (1 << -e)


def ldexp(x: float, power: int) -> float:
    """`x * 2^power`, rounded once also for a subnormal result. Infinite for an overflow."""
    try:
        return math.ldexp(x, power)
    except OverflowError:
        return math.copysign(math.inf, x)


def scaled(xs: np.ndarray, power: int) -> np.ndarray:
    return np.array([ldexp(x, power) for x in xs.flat]).reshape(xs.shape)


# ============================================================================
# Verdicts
# ============================================================================


class Tally:
    """Cases, statements and misses of one function, and its largest error over bound."""

    def __init__(self) -> None:
        self.cases = self.silent = self.misses = 0
        self.ratio = 0.0
        self.worst = ""

    def nothing_stated(self) -> None:
        self.cases += 1
        self.silent += 1

    def error(self, label: str, value: float, exact: Dyadic, bound: float) -> None:
        """`bound` has to cover `|value - exact|`."""
        if not math.isfinite(bound):
            return self.nothing_stated()
        if not math.isfinite(value):
            return self.verdict(label, math.inf)
        m, e = total([dyadic(value), minus(exact)])
        if m == 0:
            return self.verdict(label, 0.0 if bound >= 0.0 else math.inf)
        n, f = dyadic(bound)
        if n <= 0:
            return self.verdict(label, math.inf)
        drop = abs(m).bit_length() - n.bit_length() - 80
        leading = abs(m) >> drop if drop > 0 else abs(m) << -drop
        ratio = ldexp(leading // n, e - f + drop)
        if total([(abs(m), e), (-n, f)])[0] > 0:
            ratio = max(ratio, math.nextafter(1.0, 2.0))
        self.verdict(label, ratio)

    def inside(self, label: str, lo: float, exact: Fraction, hi: float) -> None:
        """`[lo, hi]` has to hold `exact`."""
        if math.isnan(lo) or math.isnan(hi):
            return self.nothing_stated()
        below = -math.inf if lo == -math.inf else math.inf if lo == math.inf else Fraction(lo)
        above = math.inf if hi == math.inf else -math.inf if hi == -math.inf else Fraction(hi)
        self.verdict(label, 0.0 if below <= exact <= above else math.inf)

    def verdict(self, label: str, ratio: float) -> None:
        self.cases += 1
        self.misses += ratio > 1.0
        if ratio > self.ratio:
            self.ratio, self.worst = ratio, label


# ============================================================================
# Library
# ============================================================================

SIZE, REAL, STATUS = ctypes.c_size_t, ctypes.c_double, ctypes.c_int32
ARRAY = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
COUNT = ctypes.POINTER(SIZE)


def function(lib: ctypes.CDLL, name: str, result: type, *arguments: type) -> ctypes._CFuncPtr:
    f = getattr(lib, f"rgsafemath_{name}")
    f.restype, f.argtypes = result, arguments
    return f


# ============================================================================
# Chebyshev series
# ============================================================================


def chebyshev_sum(coefficients: Iterable[float], x: float) -> Dyadic:
    c = [dyadic(v) for v in coefficients]
    minus_b2, b1 = (0, 0), (0, 0)
    for ck in reversed(c[1:]):
        minus_b2, b1 = minus(b1), total([ck, times((2, 0), times(dyadic(x), b1)), minus_b2])
    return total([c[0], times(dyadic(x), b1), minus_b2])


def series(draw: random.Random) -> Iterator[tuple[str, np.ndarray, float]]:
    for n in (2, 3, 4, 8, 20, 60, 200, 600, 2000):
        places = [1.0, ONE_BELOW, 1.0 - 2.0**-20, 1.0 - draw.random() / n**2, 0.5, 2.0**-60, 0.0]
        places += [math.cos(math.pi * draw.randrange(n) / n), draw.random()]
        places += [1.0 + draw.random() / n**2, 1.5] + [37.0, 1e30, 1e150] * (n < 8)
        for x in (s * p for p in places for s in (1.0, -1.0)):
            for kind in ("random", "decreasing", "alternating"):
                c = np.array([draw.uniform(-1.0, 1.0) for _ in range(n)])
                if kind == "decreasing":
                    c *= np.exp2(-0.5 * np.arange(n))
                elif kind == "alternating":
                    c = np.abs(c) * np.where(np.arange(n) % 2, -1.0, 1.0)
                for cancel in (False, True):
                    if cancel:
                        c[0] = 0.0
                        rest = chebyshev_sum(c, x)
                        if rest[0].bit_length() + rest[1] > 1020:
                            continue
                        c[0] = -nearest(rest)
                    for power in (0, -1060, -900, 900) if n < 60 else (0,):
                        label = f"n={n} {kind} cancel={cancel} 2^{power} x={x.hex()}"
                        multiple = scaled(c, power)
                        if np.isfinite(multiple).all():
                            yield label, multiple, x


def comp_clenshaw(lib: ctypes.CDLL, tally: Tally) -> None:
    kernel = function(lib, "comp_clenshaw", REAL, ARRAY, SIZE, REAL, ctypes.POINTER(REAL))
    bound = REAL()
    for label, c, x in series(random.Random(21)):
        value = kernel(c, len(c), x, bound)
        tally.error(label, value, chebyshev_sum(c, x), bound.value)


# ============================================================================
# Products
# ============================================================================


def exact_dot(x: np.ndarray, y: np.ndarray) -> Dyadic:
    return total(times(dyadic(a), dyadic(b)) for a, b in zip(x, y, strict=True))


def vectors(draw: np.random.Generator) -> Iterator[tuple[str, np.ndarray, np.ndarray]]:
    for n in (1, 2, 3, 5, 14, 64, 300, 3000, 40000):
        for spread in (0, 20, 60, 500):
            for cancel in (False, True):
                x = draw.uniform(-1, 1, n) * np.exp2(-np.floor(draw.uniform(0, spread + 1, n)))
                y = draw.uniform(-1, 1, n) * np.exp2(-np.floor(draw.uniform(0, spread + 1, n)))
                if cancel:
                    half = n // 2
                    x[half : 2 * half], y[half : 2 * half] = x[:half], -y[:half]
                for p, q in ((0, 0), (-540, -530), (-1070, 3), (510, 512), (1000, -1000)):
                    label = f"n={n} spread={spread} cancel={cancel} 2^{p} 2^{q}"
                    yield label, scaled(x, p), scaled(y, q)


def ozaki2_dot(lib: ctypes.CDLL, tally: Tally) -> None:
    kernel = function(
        lib, "ozaki2_dot", STATUS, ARRAY, ARRAY, SIZE, ctypes.POINTER(REAL), ctypes.POINTER(REAL)
    )
    value, bound = REAL(), REAL()
    for label, x, y in vectors(np.random.default_rng(22)):
        if kernel(x, y, len(x), value, bound):
            tally.nothing_stated()
        else:
            tally.error(label, value.value, exact_dot(x, y), bound.value)


def ozaki2_gemm(lib: ctypes.CDLL, tally: Tally) -> None:
    kernel = function(lib, "ozaki2_gemm", STATUS, ARRAY, ARRAY, SIZE, SIZE, SIZE, ARRAY, ARRAY)
    value, bound = np.zeros(4), np.zeros(4)
    for label, x, y in vectors(np.random.default_rng(23)):
        rows = np.stack([x, x[::-1] * 2.0**-30])
        columns = np.stack([y, y[::-1] * 2.0**-9])
        status = kernel(rows.ravel(), columns.T.ravel(), 2, len(x), 2, value, bound)
        for i in range(4):
            if status:
                tally.nothing_stated()
            else:
                exact = exact_dot(rows[i // 2], columns[i % 2])
                tally.error(f"{label} entry {i}", value[i], exact, bound[i])


# ============================================================================
# Matrices
# ============================================================================


def rational(matrix: np.ndarray) -> Matrix:
    return [[Fraction(float(v)) for v in row] for row in matrix]


def combination(a: Matrix, factor: Fraction, b: Matrix) -> Matrix:
    """`a + factor b`."""
    return [[u + factor * v for u, v in zip(p, q, strict=True)] for p, q in zip(a, b, strict=True)]


def negative_eigenvalues(matrix: Matrix) -> int:
    """How many eigenvalues of a symmetric matrix are negative, by the law of inertia."""
    a, count = [row[:] for row in matrix], 0
    while a:
        n = len(a)
        p = next((i for i in range(n) if a[i][i]), None)
        if p is None:
            pair = next(((i, j) for i in range(n) for j in range(i) if a[i][j]), None)
            if pair is None:
                break
            # Row and column j added to row and column i give the diagonal entry 2 a_ij.
            i, j = pair
            a[i] = [u + v for u, v in zip(a[i], a[j], strict=True)]
            for row in a:
                row[i] += row[j]
            continue
        pivot = a[p][p]
        count += pivot < 0
        rest = [i for i in range(n) if i != p]
        a = [[a[i][j] - a[i][p] * a[p][j] / pivot for j in rest] for i in rest]
    return count


def is_positive_definite(matrix: Matrix) -> bool:
    return negative_eigenvalues([[-v for v in row] for row in matrix]) == len(matrix)


def solve(matrix: Matrix, rhs: list[Fraction]) -> list[Fraction]:
    """Solution for a positive definite matrix."""
    a = [[*row, b] for row, b in zip(matrix, rhs, strict=True)]
    for k, row in enumerate(a):
        a[k] = [v / row[k] for v in row]
        for i, other in enumerate(a):
            if i != k:
                a[i] = [u - other[k] * v for u, v in zip(other, a[k], strict=True)]
    return [row[-1] for row in a]


def inner(x: list[Fraction], y: list[Fraction]) -> Fraction:
    return sum((a * b for a, b in zip(x, y, strict=True)), Fraction(0))


def almost_singular(draw: np.random.Generator, n: int) -> np.ndarray:
    """`G G^T` with `n - 1` columns of small integers, without a rounding error."""
    g = draw.integers(-1000, 1001, (n, max(n - 1, 0))).astype(float)
    return g @ g.T if n > 1 else np.zeros((1, 1))


# ============================================================================
# Goal-oriented certificates
# ============================================================================


def posteriors(draw: np.random.Generator) -> Iterator[tuple]:
    """Kernel matrix, noise, right-hand sides and prior variances, all scaled."""
    for case in range(400):
        n, m = int(draw.integers(1, 5)), int(draw.integers(2, 4))
        noise = np.exp2(draw.integers(-30, 10, n)) * draw.integers(1, 9, n)
        k = almost_singular(draw, n)
        b = draw.uniform(-1, 1, (n, m)) * np.exp2(draw.integers(-20, 20, (n, m)))
        prior = draw.uniform(0, 1, m - 1) * 2.0 ** int(draw.integers(-20, 30))
        for p, q in ((0, 0), (0, -530), (-1000, 0), (-1000, -530), (900, 400), (300, -900)):
            scaled_noise = scaled(noise, p)
            matrix = scaled(k, p) + np.diag(scaled_noise)
            lower_bound = combination(
                rational(matrix), Fraction(-1), rational(np.diag(scaled_noise))
            )
            if scaled_noise.min() <= 0.0 or negative_eigenvalues(lower_bound):
                continue
            power = max(-1074, min(1000 - 30, 2 * q - p))
            yield (
                f"case {case} 2^{p} 2^{q}",
                matrix,
                scaled_noise,
                scaled(b, q),
                scaled(prior, power),
            )


def check_posterior(tally: Tally, label: str, exact: list, outputs: list[np.ndarray]) -> None:
    center, half, low, high, width = outputs
    for j, (mean, variance) in enumerate(exact):
        where = f"{label} query {j}"
        tally.error(f"{where} mean", center[j], mean, half[j])
        tally.inside(f"{where} variance", low[j], variance, high[j])
        if all(map(math.isfinite, (low[j], high[j], width[j]))):
            tally.inside(f"{where} width", 0.0, Fraction(high[j]) - Fraction(low[j]), width[j])


def exact_posterior(k: np.ndarray, b: np.ndarray, prior: np.ndarray) -> tuple[list, list]:
    """The solutions, and mean and variance of each query."""
    solutions = [solve(rational(k), [Fraction(float(v)) for v in column]) for column in b.T]
    columns = [[Fraction(float(v)) for v in column] for column in b.T]
    values = []
    for column, x, own in zip(columns[1:], solutions[1:], prior, strict=True):
        mean = inner(columns[0], x)
        n, d = mean.numerator, mean.denominator
        # The denominator need not be a power of two. 400 more bits than those of `n / d` do.
        extra = 400 + max(0, d.bit_length() - n.bit_length())
        values.append((((n << extra) // d, -extra), Fraction(float(own)) - inner(column, x)))
    return solutions, values


def goal_cert_gp_posterior(lib: ctypes.CDLL, tally: Tally) -> None:
    kernel = function(
        lib, "goal_cert_gp_posterior", STATUS,
        *[ARRAY] * 5, SIZE, SIZE, REAL, REAL, *[ARRAY] * 5, ctypes.c_void_p,
    )  # fmt: skip
    draw = np.random.default_rng(24)
    for label, k, noise, b, prior in posteriors(draw):
        solutions, exact = exact_posterior(k, b, prior)
        for bits in (None, 45, 25, 5):
            x = np.zeros_like(b)
            for c, solution in enumerate(solutions):
                for i, v in enumerate(solution):
                    x[i, c] = clipped(v)
            if bits is not None:
                x *= 1.0 + draw.uniform(-1, 1, x.shape) * 2.0**-bits
            outputs = [np.zeros(len(prior)) for _ in range(5)]
            arguments = (np.ascontiguousarray(v) for v in (k, b, x, noise, prior))
            if kernel(*arguments, len(k), b.shape[1], 0.0, 0.0, *outputs, None):
                tally.nothing_stated()
            else:
                check_posterior(tally, f"{label} {bits} bits", exact, outputs)


def clipped(v: Fraction) -> float:
    """The nearest binary64 number, the largest one for an overflow."""
    try:
        return float(v)
    except OverflowError:
        return sys.float_info.max if v > 0 else -sys.float_info.max


def goal_cert_pcg_refine(lib: ctypes.CDLL, tally: Tally) -> None:
    kernel = function(
        lib, "goal_cert_pcg_refine", STATUS,
        *[ARRAY] * 5, REAL, REAL, SIZE, SIZE, SIZE, *[ARRAY] * 5,
        COUNT, COUNT, ctypes.POINTER(STATUS),
    )  # fmt: skip
    draw = np.random.default_rng(25)
    rounds_used, updates, converged = SIZE(), SIZE(), STATUS()
    for label, k, noise, b, prior in posteriors(draw):
        factor = np.diag(np.sqrt(np.diag(k)) * draw.uniform(0.5, 2.0, len(k)))
        _, exact = exact_posterior(k, b, prior)
        for rounds in (0, 1, 3, 20):
            outputs = [np.zeros(len(prior)) for _ in range(5)]
            status = kernel(
                k, noise, factor, np.ascontiguousarray(b), prior, 0.0, 0.0, rounds, len(k),
                b.shape[1], *outputs, rounds_used, updates, converged,
            )  # fmt: skip
            if status:
                tally.nothing_stated()
            else:
                check_posterior(tally, f"{label} {rounds} rounds", exact, outputs)


# ============================================================================
# Eigenvalues
# ============================================================================


def pencils(draw: np.random.Generator, blocks: int) -> Iterator[tuple[str, np.ndarray, np.ndarray]]:
    """Symmetric `a` and `b`, where `b` has `blocks` equal blocks on its diagonal."""
    for case in range(300):
        size = int(draw.integers(1, 5 if blocks == 1 else 3))
        n = blocks * size
        g = draw.uniform(-1, 1, (n, n))
        a = symmetric(g)
        if case % 3 == 1:
            # Two eigenvalues close to each other
            q, _ = np.linalg.qr(g)
            values = [1.0, 1.0 + 2.0 ** -int(draw.integers(1, 52)), 2.0, -1.0]
            a = symmetric(q @ np.diag(values[:n]) @ q.T)
        elif case % 3 == 2:
            a = almost_singular(draw, n)
        b = almost_singular(draw, size)
        b = b / max(b.max(), 1.0) + 2.0 ** -int(draw.integers(0, 50)) * np.diag(
            draw.uniform(1, 2, size)
        )
        b = np.kron(np.eye(blocks), symmetric(b))
        for p, q in ((0, 0), (-1000, 0), (900, 0), (0, -900), (-500, 500)):
            yield f"case {case} 2^{p} 2^{q}", scaled(a, p), scaled(b, q)


def symmetric(matrix: np.ndarray) -> np.ndarray:
    return np.tril(matrix) + np.tril(matrix, -1).T


def check_eigenvalues(
    tally: Tally, seed: int, refine: Callable[..., int], blocks: int = 1, full: bool = False
) -> None:
    """`refine` gets the pencil, approximate vectors by columns, the number of iterations, and
    the arrays for the eigenvalues and for the two bounds."""
    draw = np.random.default_rng(seed)
    for label, a, b in pencils(draw, blocks):
        exact_a, exact_b = rational(a), rational(b)
        if not is_positive_definite(exact_b):
            continue
        n = len(a)
        # The pencil of the unscaled matrices gives the approximate vectors.
        unit_a, unit_b = a / max(np.abs(a).max(), 5e-324), b / np.abs(b).max()
        try:
            lower = np.linalg.inv(np.linalg.cholesky(unit_b))
        except np.linalg.LinAlgError:
            continue
        _, vectors_y = np.linalg.eigh(lower @ unit_a @ lower.T)
        m = n if full else int(draw.integers(1, n + 1))
        for rounds in (0, 1, 5):
            for noise in (0.0, 2.0**-30, 2.0**-4):
                x = (lower.T @ vectors_y)[:, :m]
                x = np.ascontiguousarray((x + noise * draw.uniform(-1, 1, x.shape)).T)
                eigenvalues, weyl, kato = np.zeros(m), np.zeros(m), np.zeros(m)
                status = refine(a, b, x, rounds, eigenvalues, weyl, kato)
                for j in range(m):
                    where = f"{label} n={n} rounds={rounds} noise={noise} column {j}"
                    for kind, bound in (("Weyl", weyl[j]), ("Kato", kato[j])):
                        if status or not math.isfinite(bound):
                            tally.nothing_stated()
                            continue
                        center, radius = Fraction(eigenvalues[j]), Fraction(bound)
                        below = combination(exact_a, radius - center, exact_b)
                        above = combination(exact_a, -radius - center, exact_b)
                        above = [[-v for v in row] for row in above]
                        found = n - negative_eigenvalues(below) - negative_eigenvalues(above)
                        tally.verdict(f"{where} {kind}", 0.0 if found > 0 else math.inf)


OUTPUTS = (ARRAY, ARRAY, ctypes.POINTER(REAL), COUNT)


def sym_gev_subset_refine_cm(lib: ctypes.CDLL, tally: Tally) -> None:
    kernel = function(
        lib, "sym_gev_subset_refine_cm", STATUS, *[ARRAY] * 4, SIZE, SIZE, SIZE, REAL, *OUTPUTS
    )

    def refine(a, b, x, rounds, eigenvalues, *bounds):
        sizes = (len(a), len(x), rounds)
        return kernel(a, b, x, eigenvalues, *sizes, 0.0, *bounds, REAL(), SIZE())

    check_eigenvalues(tally, 26, refine)


def ogita_aishima_sygev_refine_cm(lib: ctypes.CDLL, tally: Tally) -> None:
    kernel = function(
        lib, "ogita_aishima_sygev_refine_cm", STATUS, *[ARRAY] * 4, SIZE, SIZE, REAL, *OUTPUTS
    )

    def refine(a, b, x, rounds, eigenvalues, *bounds):
        return kernel(a, b, x, eigenvalues, len(a), rounds, 0.0, *bounds, REAL(), SIZE())

    check_eigenvalues(tally, 27, refine, full=True)


def sym_gev_subset_refine_block2_cm(lib: ctypes.CDLL, tally: Tally) -> None:
    kernel = function(
        lib, "sym_gev_subset_refine_block2_cm", STATUS,
        *[ARRAY] * 6, SIZE, SIZE, SIZE, REAL, *OUTPUTS,
    )  # fmt: skip

    def refine(a, b, x, rounds, eigenvalues, *bounds):
        size = len(a) // 2
        block = np.ascontiguousarray(b[:size, :size])
        scale = 1.0 / np.sqrt(np.diag(block))
        try:
            factor = np.linalg.cholesky(scale[:, None] * block * scale)
        except np.linalg.LinAlgError:
            return 1
        by_columns = np.ascontiguousarray(factor.T)
        sizes = (size, len(x), rounds)
        return kernel(
            a, block, by_columns, scale, x, eigenvalues, *sizes, 0.0, *bounds, REAL(), SIZE()
        )

    check_eigenvalues(tally, 29, refine, blocks=2)


def proves_positive_definite(lib: ctypes.CDLL, tally: Tally) -> None:
    kernel = function(
        lib, "proves_positive_definite", STATUS, ARRAY, SIZE, STATUS, REAL, ctypes.POINTER(STATUS)
    )
    draw, proved = np.random.default_rng(28), STATUS()
    for case in range(500):
        n = int(draw.integers(1, 7))
        a = almost_singular(draw, n)
        weights = np.exp2(draw.integers(-3, 4, n)) if case % 2 else np.ones(n)
        a = weights[:, None] * a * weights
        for power in (0, -1070, -1000, 950):
            matrix = scaled(a, power)
            size = max(float(np.diag(matrix).max()), 5e-324)
            for part in (0.0, 5e-324, 2.0**-60, 2.0**-53, n * 2.0**-52, n * n * 2.0**-52, 2.0**-30):
                for shift in (part * size, -part * size):
                    unit = rational(np.eye(n))
                    if kernel(matrix, n, 0, shift, proved) or not proved.value:
                        tally.nothing_stated()
                        continue
                    right = is_positive_definite(
                        combination(rational(matrix), Fraction(shift), unit)
                    )
                    tally.verdict(
                        f"case {case} 2^{power} n={n} shift={shift!r}", 0.0 if right else math.inf
                    )


def proves_noise_floor(lib: ctypes.CDLL, tally: Tally) -> None:
    kernel = function(
        lib, "proves_noise_floor", STATUS, ARRAY, SIZE, STATUS, ARRAY, ctypes.POINTER(STATUS)
    )
    draw, proved = np.random.default_rng(31), STATUS()
    for case in range(400):
        n = int(draw.integers(1, 7))
        a = almost_singular(draw, n)
        weights = np.exp2(draw.integers(-4, 5, n)) if case % 2 else np.ones(n)
        a = weights[:, None] * a * weights
        for power in (0, -1000, 950):
            matrix = scaled(a, power)
            diag = np.maximum(np.diag(matrix), 5e-324)
            scales = np.exp2(draw.integers(-4, 2, n))
            for part in (0.0, 2.0**-53, n * 2.0**-52, 2.0**-30, 0.25):
                floor = np.ascontiguousarray(part * diag * scales, dtype=np.float64)
                if not np.all(np.isfinite(floor)):
                    continue
                if kernel(matrix, n, 0, floor, proved) or not proved.value:
                    tally.nothing_stated()
                    continue
                shifted = rational(matrix)
                for idx in range(n):
                    shifted[idx][idx] -= Fraction(float(floor[idx]))
                right = is_positive_definite(shifted)
                tally.verdict(
                    f"case {case} 2^{power} n={n} part={part!r}", 0.0 if right else math.inf
                )


KERNELS = (
    comp_clenshaw,
    ozaki2_dot,
    ozaki2_gemm,
    goal_cert_gp_posterior,
    goal_cert_pcg_refine,
    sym_gev_subset_refine_cm,
    sym_gev_subset_refine_block2_cm,
    ogita_aishima_sygev_refine_cm,
    proves_positive_definite,
    proves_noise_floor,
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("library", help="path of librgsafemath.so")
    parser.add_argument("--kernel", nargs="+", choices=[k.__name__ for k in KERNELS])
    arguments = parser.parse_args()
    lib = ctypes.CDLL(arguments.library)

    print(f"{'function':32} {'cases':>7} {'silent':>7} {'misses':>7} {'error/bound':>12} {'s':>5}")
    misses = 0
    for kernel in KERNELS:
        if arguments.kernel and kernel.__name__ not in arguments.kernel:
            continue
        tally, start = Tally(), time.monotonic()
        with np.errstate(all="ignore"):
            kernel(lib, tally)
        print(
            f"{kernel.__name__:32} {tally.cases:7} {tally.silent:7} {tally.misses:7} "
            f"{tally.ratio:12.4g} {time.monotonic() - start:5.0f}  {tally.worst}",
            flush=True,
        )
        misses += tally.misses
    return int(misses > 0)


if __name__ == "__main__":
    sys.exit(main())
