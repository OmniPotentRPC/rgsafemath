#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# dependencies = ["gmpy2>=2.2", "numpy>=1.26"]
# ///
# MIT License
# Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>
"""Compares the exact products of the compiled C library with integer arithmetic.

The reference shares no code with the library: it adds Python integers and rounds the sum itself,
and MPFR rounds the small products once more. The operands are random numbers of many kinds, among
them wide and narrow ranges of exponents, subnormal and huge numbers, sums that cancel, and sums
halfway between two binary64 numbers. Every engine has to return the reference, in row and in
column order. Slices have to return the numbers of the scalar functions.

Every array ends or starts at a page without access, so a read or write outside of it stops the
program. This needs a Unix system.

Usage:
    exact_product_oracle.py LIBRARY [--seconds SECONDS] [--seed SEED] [--out REPORT]

Exits with status 1 when a number differs. The same seed repeats the same comparisons.
"""

from __future__ import annotations

import argparse
import collections
import ctypes
import faulthandler
import json
import math
import mmap
import sys
import time
from operator import mul
from pathlib import Path

import gmpy2
import numpy as np
from gmpy2 import mpfr, mpz

POINTER, SIZE = ctypes.c_void_p, ctypes.c_size_t
LARGEST = sys.float_info.max
ZERO = mpz(0)
ENGINES = ["auto", "limbs", "crt", "low byte", "sparse"]

# ------------------------------------------------------------------------------ guarded arrays
libc = ctypes.CDLL(None, use_errno=True)
libc.mmap.restype = POINTER
libc.mmap.argtypes = [POINTER, SIZE, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_long]
libc.mprotect.argtypes = [POINTER, SIZE, ctypes.c_int]
libc.munmap.argtypes = [POINTER, SIZE]


class Guarded:
    """`size` numbers between two pages without access, next to one of them."""

    def __init__(self, size: int, at_end: bool) -> None:
        room = max(1, -(-8 * size // mmap.PAGESIZE)) * mmap.PAGESIZE
        self.mapped = room + 2 * mmap.PAGESIZE
        self.base = libc.mmap(None, self.mapped, 0, mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS, -1, 0)
        inner = (self.base or 0) + mmap.PAGESIZE
        if libc.mprotect(inner, room, mmap.PROT_READ | mmap.PROT_WRITE) != 0:
            raise OSError(ctypes.get_errno(), "no memory between two guard pages")
        self.address = inner + (room - 8 * size if at_end else 0)
        numbers = (ctypes.c_double * size).from_address(self.address)
        self.array = np.ctypeslib.as_array(numbers) if size else np.zeros(0)

    def release(self) -> None:
        self.array = np.zeros(0)
        libc.munmap(self.base, self.mapped)


# ------------------------------------------------------------------------------ exact arithmetic
def decode(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Integers and exponents with `x = integer * 2**exponent`."""
    bits = np.ascontiguousarray(x).reshape(-1).view(np.uint64)
    field = ((bits >> np.uint64(52)) & np.uint64(0x7FF)).astype(np.int64)
    digits = (bits & np.uint64((1 << 52) - 1)).astype(np.int64)
    digits = np.where(field > 0, digits | (1 << 52), digits)
    return np.where(bits >> np.uint64(63) != 0, -digits, digits), np.maximum(field, 1) - 1075


def integers(x: np.ndarray) -> tuple[list, int]:
    """The entries as integers in one unit, and the exponent of the unit."""
    digits, exponents = decode(x)
    if not digits.any():
        return [ZERO] * digits.size, 0
    low = int(exponents[digits != 0].min())
    pairs = zip(digits.tolist(), exponents.tolist(), strict=True)
    return [mpz(v) << (e - low) if v else ZERO for v, e in pairs], low


def rounded(s: mpz, unit: int) -> float:
    """`s * 2**unit` to nearest even. Zero is positive."""
    if s == 0:
        return 0.0
    negative, s = s < 0, abs(s)
    ulp = max(s.bit_length() + unit - 53, -1074)
    shift = ulp - unit
    if shift <= 0:
        q = s << -shift
    else:
        q = s >> shift
        rest, half = s - (q << shift), mpz(1) << (shift - 1)
        if rest > half or (rest == half and q & 1):
            q += 1
    try:
        value = math.ldexp(int(q), ulp)
    except OverflowError:
        value = math.inf
    return -value if negative else value


def rounded_by_mpfr(s: mpz, unit: int) -> float:
    """The same through MPFR, with its handling of subnormal numbers."""
    with gmpy2.context(gmpy2.ieee(64)):
        q = gmpy2.mpq(s << unit) if unit >= 0 else gmpy2.mpq(s, mpz(1) << -unit)
        return float(mpfr(q))


# ------------------------------------------------------------------------------ random operands
SPECIAL = [0.0, 5e-324, 1e-323, 2.225073858507201e-308, 2.2250738585072014e-308, 2.0**-1021]
SPECIAL += [2.0**-538, 2.0**-537, 2.0**-60, 0.1, 1 - 2.0**-53, 1.0, 1 + 2.0**-52, 3.0, 2.0**53]
SPECIAL += [2.0**511, 2.0**512, 2.0**970, 2.0**1023, LARGEST]
KINDS = ["unit", "near", "spread", "bits", "special"]
KINDS += ["integers", "short", "powers", "subnormal", "huge"]


class Operands:
    """Random operands. The same seed gives the same sequence."""

    def __init__(self, seed: int) -> None:
        self.rng = np.random.default_rng(seed)

    def signs(self, size) -> np.ndarray:
        rng = self.rng
        return np.ones(size) if rng.random() < 0.25 else rng.choice([-1.0, 1.0], size)

    def entries(self, size) -> np.ndarray:
        """Numbers of one kind."""
        rng, kind = self.rng, self.rng.choice(KINDS)
        full = 1 + rng.integers(0, 1 << 52, size) * 2.0**-52
        if kind == "unit":
            return rng.uniform(-1, 1, size)
        if kind == "near":
            width = int(rng.choice([1, 2, 4, 8, 12, 20]))
            exponents = int(rng.integers(-300, 301)) + rng.integers(0, width, size)
            return self.signs(size) * np.ldexp(full, exponents)
        if kind == "spread":
            half = int(rng.choice([15, 23, 30, 32, 35, 50, 65, 150, 350, 500]))
            exponents = int(rng.integers(-20, 21)) + rng.integers(-half, half + 1, size)
            return self.signs(size) * np.ldexp(full, exponents)
        if kind == "bits":
            field = rng.integers(0, 2047, size).astype(np.uint64) << np.uint64(52)
            digits = rng.integers(0, 1 << 52, size).astype(np.uint64)
            return self.signs(size) * (field | digits).view(np.float64)
        if kind == "special":
            return self.signs(size) * rng.choice(SPECIAL, size)
        if kind == "integers":
            limit = int(rng.choice([1, 2, 10, 1000, 1 << 31, 1 << 53]))
            return rng.integers(-limit, limit + 1, size).astype(float)
        if kind == "short":
            limit, width = 1 << int(rng.integers(1, 30)), int(rng.choice([1, 10, 50, 200]))
            digits = rng.integers(1, limit, size, endpoint=True).astype(float)
            return self.signs(size) * np.ldexp(digits, rng.integers(-width, width + 1, size))
        if kind == "powers":
            width = int(rng.choice([3, 60, 500]))
            return self.signs(size) * np.ldexp(1.0, rng.integers(-width, width + 1, size))
        if kind == "subnormal":
            digits = rng.integers(0, 1 << 52, size).astype(float)
            return self.signs(size) * np.ldexp(digits, -1074)
        return self.signs(size) * np.ldexp(full, rng.integers(1000, 1024, size))

    def lattice(self, size: int, width: int) -> np.ndarray:
        """Integers below `2**width` with at most 53 bits, many as large or as odd as possible."""
        rng = self.rng
        top = np.where(rng.random(size) < 0.4, width, rng.integers(1, width + 1, size))
        length = np.minimum(53, top)
        length = np.where(rng.random(size) < 0.5, length, rng.integers(1, length + 1))
        digits = np.floor(rng.uniform(0.5, 1, size) * 2.0**length)
        digits = np.where(rng.random(size) < 0.4, 2.0**length - 1, digits)
        low = np.where(rng.random(size) < 0.3, 0, top - length)
        return self.signs(size) * np.ldexp(digits, low)

    def halfway(self, m: int, k: int, n: int) -> tuple[np.ndarray, np.ndarray]:
        """Sums of three products: a number, half an ulp of it, and nothing or a tiny rest."""
        rng = self.rng
        a, b = np.zeros((m, k)), np.zeros((k, n))
        one, half, rest = rng.permutation(k)[:3]
        if rng.random() < 0.3:  # results between zero and the smallest normal numbers
            short = rng.integers(0, 1 << 20, n).astype(float)
            a[:, one], b[one] = 2.0**-500, np.ldexp(short, -574)
            a[:, half], b[half] = 2.0**-600, 2.0**-475
            a[:, rest], b[rest] = rng.choice([-1.0, 0.0, 1.0], m) * 2.0**-700, 2.0**-500
            return a, b
        e = rng.integers(-400, 401, m)
        far = int(rng.choice([54, 60, 107, 120, 130, 300]))
        a[:, one] = np.ldexp(1.0, e)
        b[one] = (1 + rng.integers(0, 1 << 52, n) * 2.0**-52) * self.signs(n)
        a[:, half], b[half] = np.ldexp(rng.choice([-1.0, 1.0], m), e - 53), 1.0
        a[:, rest], b[rest] = np.ldexp(rng.choice([-1.0, 0.0, 1.0], m), e - far - 53), 1.0
        return a, b

    def pair(self, m: int, k: int, n: int) -> tuple[str, np.ndarray, np.ndarray]:
        """The name of a structure, and operands of shape (m, k) and (k, n) that have it."""
        rng = self.rng
        names = ["free", "scaled", "lattice", "halfway", "overflow"]
        structure = str(rng.choice(names, p=[0.45, 0.15, 0.25, 0.1, 0.05]))
        if structure == "halfway" and k >= 3:
            return structure, *self.halfway(m, k, n)
        a, b = self.entries((m, k)), self.entries((k, n))
        if structure == "scaled":
            width = int(rng.choice([60, 900]))
            scale = rng.integers(-width, width + 1, k)
            a = np.ldexp(rng.uniform(-1, 1, (m, k)), scale)
            b = np.ldexp(rng.uniform(-1, 1, (k, n)), -scale[:, None])
        elif structure == "lattice":
            budget = int(rng.integers(90, 135)) - max(k - 1, 1).bit_length()
            for t in range(k):
                width, scale = int(rng.integers(1, budget)), int(rng.integers(-200, 201))
                a[:, t] = np.ldexp(self.lattice(m, width), scale)
                b[t, :] = np.ldexp(self.lattice(n, budget - width), -scale)
        elif structure == "overflow":
            large = np.ldexp(1.0, rng.integers(960, 1024, (m, k)))
            a = np.where(rng.random((m, k)) < 0.7, LARGEST, large)
            b = rng.choice([-1.0, 1.0, 0.5, -0.5, 2.0**-60, 1 + 2.0**-52, 1 - 2.0**-53], (k, n))
        self.thin_out(a, b)
        if k >= 2 and rng.random() < 0.25:
            self.cancel(a, b)
        a[~np.isfinite(a)] = LARGEST
        b[~np.isfinite(b)] = -LARGEST
        return structure, a, b

    def thin_out(self, a: np.ndarray, b: np.ndarray) -> None:
        """Zeros of both signs, alone and in whole rows and columns."""
        rng = self.rng
        for x in (a, b):
            zero = rng.random(x.shape) >= rng.choice([1, 1, 1, 0.9, 0.5, 0.3, 0.1, 0.03, 0])
            x[zero] = rng.choice([0.0, -0.0], int(zero.sum()))
        (m, k), n = a.shape, b.shape[1]
        if rng.random() < 0.2:
            a[:, rng.random(k) < rng.random()] = 0.0
        if rng.random() < 0.2:
            b[rng.random(k) < rng.random()] = 0.0
        if rng.random() < 0.1:
            a[rng.random(m) < 0.3] = 0.0
            b[:, rng.random(n) < 0.3] = -0.0

    def cancel(self, a: np.ndarray, b: np.ndarray) -> None:
        """Pairs of products that add up to zero, or almost."""
        rng, (m, k) = self.rng, a.shape
        order, half = self.rng.permutation(k), k // 2
        a[:, order[half : 2 * half]] = -a[:, order[:half]]
        b[order[half : 2 * half]] = b[order[:half]]
        if m and rng.random() < 0.6:
            i, t = int(rng.integers(m)), int(rng.integers(k))
            a[i, t] = np.nextafter(a[i, t], 0.0)

    def shape(self) -> tuple[int, int, int]:
        """Rows, inner length, and columns. Four of five products are small."""
        rng, u = self.rng, self.rng.random()
        if u < 0.80:
            limits = rng.choice([1, 2, 3, 5, 8, 13, 20, 40], 3)
            return tuple(int(rng.integers(1, limit + 1)) for limit in limits)
        m, n = (int(x) for x in rng.integers(1, 5, 2))
        if u < 0.87:
            return m, int(np.exp(rng.uniform(4, 9.9))), n
        if u < 0.90:
            long = int(np.exp(rng.uniform(4, 8.3)))
            return (long, m, n) if rng.random() < 0.5 else (m, n, long)
        if u < 0.905:
            sizes = [int(x) for x in rng.integers(0, 4, 3)]
            sizes[int(rng.integers(3))] = 0
            return tuple(sizes)
        while True:
            m, k, n = (int(x) for x in np.exp(rng.uniform(0, 6.2, 3)))
            if 2e4 < m * k * n < 2e6:
                return m, k, n


# ------------------------------------------------------------------------------ comparisons
class Oracle:
    """The library, the random operands, and what the comparisons found."""

    SLICES = {"exp": 800, "erfcx": 40, "phi1": 800, "phi2": 800, "sinpi": 1e4, "cospi": 1e4}

    def __init__(self, library: Path, seed: int) -> None:
        self.lib = ctypes.CDLL(str(library.resolve()))
        for name in ("exact_gemm", "exact_gemm_cm"):
            sizes = [SIZE, SIZE, SIZE, ctypes.c_uint32]
            self.function(name).argtypes = [POINTER, POINTER, *sizes, POINTER]
        for name in ("gemm_exact_residual", "gemm_exact_residual_cm"):
            self.function(name).argtypes = [*[POINTER] * 3, SIZE, SIZE, SIZE, POINTER]
        for name in self.SLICES:
            self.function(name + "_slice").argtypes = [POINTER, POINTER, SIZE]
            scalar = self.function(name + "_certified")
            scalar.restype, scalar.argtypes = ctypes.c_double, [ctypes.c_double]
        self.function("sincospi_slice").argtypes = [POINTER, SIZE, POINTER, POINTER]
        self.operands = Operands(seed)
        self.rng = self.operands.rng
        self.counts: collections.Counter = collections.Counter()
        self.failures: list[dict] = []

    def function(self, name: str):
        return getattr(self.lib, "rgsafemath_" + name)

    def guarded(self, values: np.ndarray) -> Guarded:
        g = Guarded(values.size, self.rng.random() < 0.7)
        g.array[:] = values.reshape(-1)
        return g

    def fail(self, what: str, **facts) -> None:
        self.counts["failures"] += 1
        if len(self.failures) < 40:
            self.failures.append({"what": what, "product": self.counts["products"], **facts})

    def compare(self, what: str, status: int, out: np.ndarray, want: np.ndarray, tag: str) -> None:
        got = np.ascontiguousarray(out).reshape(-1).view(np.uint64)
        exact = want.reshape(-1).view(np.uint64)
        wrong = np.flatnonzero(got != exact)
        self.counts["numbers"] += got.size
        if status != 0 or wrong.size:
            facts = {"status": status, "operands": tag, "shape": list(want.shape)}
            if wrong.size:
                at = int(wrong[0])
                facts |= {"wrong": int(wrong.size), "at": at}
                facts |= {"got": hex(int(got[at])), "want": hex(int(exact[at]))}
            self.fail(what, **facts)

    def reference(self, a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, list, int]:
        """The rounded product, the exact sums, and the exponent of their unit."""
        (m, k), n = a.shape, b.shape[1]
        (ia, ea), (ib, eb) = integers(a), integers(b)
        unit, columns = ea + eb, [ib[j::n] if k else [] for j in range(n)]
        rows = [ia[i * k : (i + 1) * k] for i in range(m)]
        sums = [sum(map(mul, row, column), ZERO) for row in rows for column in columns]
        product = np.array([rounded(s, unit) for s in sums], dtype=np.float64).reshape(m, n)
        if m * n < 400:
            again = np.array([rounded_by_mpfr(s, unit) for s in sums], dtype=np.float64)
            exact = np.array([s != 0 for s in sums], dtype=bool)
            if (again.view(np.uint64) != product.reshape(-1).view(np.uint64))[exact].any():
                raise AssertionError("the two references disagree")
        return product, sums, unit

    def minuend(self, product: np.ndarray) -> np.ndarray:
        """`c` of `c - a b`: zeros, the rounded product or its neighbour, or other numbers."""
        rng, kind = self.rng, self.rng.choice(["zero", "rounded", "entries", "entries"])
        if kind == "zero":
            return rng.choice([0.0, -0.0], product.shape)
        if kind == "entries":
            return self.operands.entries(product.shape)
        c = np.where(np.isfinite(product), product, 1.0)
        if rng.random() < 0.3:
            c = np.where(rng.random(c.shape) < 0.5, np.nextafter(c, np.inf), c)
        return np.where(np.isfinite(c), c, 1.0)

    def check_product(self) -> None:
        m, k, n = self.operands.shape()
        tag, a, b = self.operands.pair(m, k, n)
        product, sums, unit = self.reference(a, b)
        c = self.minuend(product)
        want = []
        for s, v, e in zip(sums, *(x.tolist() for x in decode(c)), strict=True):
            low = min(e, unit)
            want.append(rounded((mpz(v) << (e - low)) - (s << (unit - low)), low))
        residual = np.array(want, dtype=np.float64).reshape(m, n)

        by_row = [self.guarded(x) for x in (a, b, c)]
        by_column = [self.guarded(x.T) for x in (a, b, c)]
        out = Guarded(m * n, self.rng.random() < 0.7)
        for order, (ga, gb, gc) in (("", by_row), ("_cm", by_column)):
            shape, turn = ((m, n), np.asarray) if order == "" else ((n, m), np.transpose)
            for engine, name in enumerate(ENGINES):
                out.array[:] = 7.0
                f = self.function("exact_gemm" + order)
                status = f(ga.address, gb.address, m, k, n, engine, out.address)
                what = f"exact_gemm{order}, {name}"
                self.compare(what, status, turn(out.array.reshape(shape)), product, tag)
            out.array[:] = 7.0
            f = self.function("gemm_exact_residual" + order)
            status = f(ga.address, gb.address, gc.address, m, k, n, out.address)
            what = f"gemm_exact_residual{order}"
            self.compare(what, status, turn(out.array.reshape(shape)), residual, tag)
        if a.size and b.size and self.rng.random() < 0.02:
            self.check_refusal(a, by_row[1], out, (m, k, n))
        for g in (*by_row, *by_column, out):
            g.release()
        self.counts["products"] += 1
        self.counts["terms"] += m * k * n

    def check_refusal(self, a: np.ndarray, gb: Guarded, out: Guarded, shape: tuple) -> None:
        """An entry that is not finite is an invalid argument."""
        bad = self.guarded(a)
        bad.array[int(self.rng.integers(a.size))] = self.rng.choice([np.nan, np.inf, -np.inf])
        for engine, name in enumerate(ENGINES):
            f = self.function("exact_gemm")
            if f(bad.address, gb.address, *shape, engine, out.address) != 1:
                self.fail(f"exact_gemm, {name}: accepted an entry that is not finite")
        bad.release()

    def arguments(self, size: int, span: float) -> np.ndarray:
        rng, kind = self.rng, self.rng.integers(4)
        if kind == 0:
            x = rng.uniform(-1, 1, size)
        elif kind == 1:
            x = rng.uniform(-span, span, size)
        elif kind == 2:
            x = rng.choice([-1.0, 1.0], size) * np.exp(rng.uniform(-745, math.log(span), size))
        else:
            special = [np.nan, np.inf, -np.inf, 0.0, -0.0, 5e-324, 0.5, -0.5, 10.0, 1e300]
            x = rng.choice([*special, span, -span], size)
        return np.where(rng.random(size) < 0.1, rng.uniform(-span, span, size), x)

    def check_slices(self) -> None:
        """Slices of every short length and of one longer length."""

        def equal(got: np.ndarray, want: np.ndarray) -> bool:
            bits = got.view(np.uint64) == want.view(np.uint64)
            return bool((bits | (np.isnan(got) & np.isnan(want))).all())

        def scalars(name: str, x: np.ndarray) -> np.ndarray:
            f = self.function(name + "_certified")
            return np.array([f(v) for v in x.tolist()], dtype=np.float64)

        for name, span in self.SLICES.items():
            for size in [*range(41), int(self.rng.integers(41, 700))]:
                x = self.arguments(size, span)
                gx, out, cosine = self.guarded(x), Guarded(size, True), Guarded(size, False)
                want = scalars(name, x)
                status = self.function(name + "_slice")(gx.address, out.address, size)
                if status != 0 or not equal(out.array, want):
                    self.fail(name + "_slice", status=status, size=size)
                if name == "sinpi":
                    self.function("sincospi_slice")(gx.address, size, out.address, cosine.address)
                    both = equal(out.array, want) and equal(cosine.array, scalars("cospi", x))
                    if not both:
                        self.fail("sincospi_slice", size=size)
                for g in (gx, out, cosine):
                    g.release()
                self.counts["slice numbers"] += size


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("library", type=Path)
    parser.add_argument("--seconds", type=float, default=60)
    parser.add_argument("--seed", type=int, default=time.time_ns() % 10**9)
    parser.add_argument("--out", type=Path, help="write the counts and the failures as JSON")
    args = parser.parse_args()
    faulthandler.enable()
    np.seterr(over="ignore")
    print(f"seed {args.seed}", flush=True)
    oracle, start = Oracle(args.library, args.seed), time.monotonic()
    while oracle.counts["products"] == 0 or time.monotonic() - start < args.seconds:
        if oracle.counts["products"] % 150 == 0:
            oracle.check_slices()
        oracle.check_product()
    report = {"seed": args.seed, "counts": dict(oracle.counts), "failures": oracle.failures}
    if args.out:
        args.out.write_text(json.dumps(report, indent=1) + "\n")
    for name, count in oracle.counts.items():
        print(f"{name}: {count}")
    for failure in oracle.failures:
        print(json.dumps(failure))
    return 1 if oracle.counts["failures"] else 0


if __name__ == "__main__":
    sys.exit(main())
