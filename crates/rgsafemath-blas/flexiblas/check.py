# MIT License
# Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>
"""Checks NumPy and SciPy over FlexiBLAS, and prints which library answered.

    python3 check.py LIBRARY MODE

LIBRARY is the path of librgsafemath_blas.so when the run expects that library in the
process, as the backend of FlexiBLAS or as a preload, and "-" otherwise. MODE is the value
of RGSAFEMATH_BLAS in the run.

The operands hold small integers, so every order of the additions gives the same result,
and the integer products of NumPy, which call no BLAS, serve as the oracle. One dot product
is the exception: the loop of the reference, the plain kernel and the compensated kernel
each return another number for it.
"""

import ctypes
import os
import sys

import numpy as np
import scipy
import scipy.linalg.blas as blas

FAILURES = []


def expect(ok, what):
    if not ok:
        print(f"FAILED\t{what}")
        FAILURES.append(what)


def integers(rng, *shape):
    return rng.integers(-3, 4, size=shape).astype(np.float64)


def loaded(library):
    """Whether the file of `library` is mapped into this process."""
    wanted = os.path.realpath(library)
    with open("/proc/self/maps", encoding="utf-8") as maps:
        return any(os.path.realpath(line.split()[-1]) == wanted for line in maps if "/" in line)


def main():
    if len(sys.argv) != 3:
        sys.exit("usage: check.py LIBRARY MODE")
    library, mode = sys.argv[1], sys.argv[2]
    ours = library != "-"
    rng = np.random.default_rng(20261226)
    print(f"numpy\t{np.__version__}")
    print(f"scipy\t{scipy.__version__}")

    # The exact sum is 2. A loop from the first number to the last returns 0.
    x = np.array([2.0**53, 1.0, 1.0, -(2.0**53)])
    ones = np.ones(4)
    answer = float(np.dot(x, ones))
    fortran = float(blas.ddot(x, ones))
    print(f"answer\tnumpy.dot {answer!r}\tscipy ddot {fortran!r}")

    if ours:
        present = loaded(library)
        expect(present, "the library is in the process")
        if present:
            config = ctypes.CDLL(library).rgsafemath_blas_config
            config.restype = ctypes.c_char_p
            text = config().decode()
            print(f"library\t{text}")
            expect(f"mode={mode} " in text, "the library runs the mode of the run")
        if mode != "plain":
            expect(answer == 2.0, "numpy.dot returns the exact sum in this mode")
            expect(fortran == 2.0, "scipy ddot returns the exact sum in this mode")

    for m, k, n in [(9, 11, 7), (130, 70, 90), (64, 300, 33)]:
        a, b = integers(rng, m, k), integers(rng, k, n)
        ai, bi = a.astype(np.int64), b.astype(np.int64)
        expect(np.array_equal(a @ b, ai @ bi), f"matmul {m}x{k}x{n}")
        expect(np.array_equal(a @ a.T, ai @ ai.T), f"matmul with its transpose {m}x{k}")
        expect(np.array_equal(a.T @ a, ai.T @ ai), f"transpose times matrix {k}x{m}")
        v, w = integers(rng, k), integers(rng, m)
        expect(np.array_equal(a @ v, ai @ v.astype(np.int64)), f"matrix times vector {m}x{k}")
        expect(np.array_equal(w @ a, w.astype(np.int64) @ ai), f"vector times matrix {m}x{k}")
        fa, fb = np.asfortranarray(a), np.asfortranarray(b)
        expect(np.array_equal(blas.dgemm(2.0, fa, fb), 2 * (ai @ bi)), f"scipy dgemm {m}x{k}x{n}")
        lower = blas.dsyrk(3.0, fa, lower=True)
        want = np.tril(3 * (ai @ ai.T))
        expect(np.array_equal(np.tril(lower), want), f"scipy dsyrk {m}x{k}")

    for n in (1, 7, 8, 9, 100, 1000):
        u, v = integers(rng, n), integers(rng, n)
        ui, vi = u.astype(np.int64), v.astype(np.int64)
        expect(np.dot(u, v) == int(ui @ vi), f"numpy.dot {n}")
        expect(blas.ddot(u, v) == int(ui @ vi), f"scipy ddot {n}")
        expect(blas.dasum(u) == int(np.abs(ui).sum()), f"scipy dasum {n}")
        expect(np.array_equal(blas.daxpy(u, v.copy(), a=-3.0), vi - 3 * ui), f"scipy daxpy {n}")
        expect(np.array_equal(blas.dscal(-3.0, u.copy()), -3 * ui), f"scipy dscal {n}")
    expect(blas.dnrm2(np.full(16, 3.0)) == 12.0, "scipy dnrm2")

    # LAPACK, from whichever library FlexiBLAS takes it, over the BLAS of the run.
    n = 300
    g = rng.standard_normal((n, n))
    spd = g @ g.T + n * np.eye(n)
    factor = np.linalg.cholesky(spd)
    residual = np.linalg.norm(factor @ factor.T - spd) / np.linalg.norm(spd)
    expect(residual < 1e-13, f"cholesky residual {residual:.2e}")
    rhs = rng.standard_normal(n)
    solution = np.linalg.solve(g, rhs)
    residual = np.linalg.norm(g @ solution - rhs) / (np.linalg.norm(g) * np.linalg.norm(solution))
    expect(residual < 1e-13, f"solve residual {residual:.2e}")

    print(f"values\t{'FAILED' if FAILURES else 'ok'}")
    sys.exit(1 if FAILURES else 0)


if __name__ == "__main__":
    main()
