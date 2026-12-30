# MIT License
# Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>
"""Times BLAS and LAPACK calls from NumPy and SciPy.

    python3 timing.py LABEL

Prints one row for each call and size: LABEL, the call, the size, and the smallest time of
one call in nanoseconds. The times include what NumPy and SciPy do around the call, so they
tell libraries apart from a few hundred numbers on.
"""

import sys
import time
from functools import partial

import numpy as np
import scipy.linalg.blas as blas


def best(call, budget_ns=300_000_000, least=5):
    """The smallest time of `call` over at least `least` runs and about `budget_ns`."""
    smallest = None
    spent = 0
    runs = 0
    while runs < least or spent < budget_ns:
        begin = time.perf_counter_ns()
        call()
        taken = time.perf_counter_ns() - begin
        smallest = taken if smallest is None else min(smallest, taken)
        spent += taken
        runs += 1
        if runs >= 20000:
            break
    return smallest


def main():
    if len(sys.argv) != 2:
        sys.exit("usage: timing.py LABEL")
    label = sys.argv[1]
    rng = np.random.default_rng(1)
    rows = []
    for n in (1000, 100000):
        x, y = rng.standard_normal(n), rng.standard_normal(n)
        rows.append(("ddot", n, best(partial(np.dot, x, y))))
        rows.append(("dnrm2", n, best(partial(blas.dnrm2, x))))
    for n in (64, 256, 1024):
        a = np.asfortranarray(rng.standard_normal((n, n)))
        b = np.asfortranarray(rng.standard_normal((n, n)))
        x = rng.standard_normal(n)
        spd = a @ a.T + n * np.eye(n)
        unit = np.asfortranarray(np.tril(a, -1) + np.eye(n))
        rows.append(("dgemv", n, best(partial(np.matmul, a, x))))
        rows.append(("dgemm", n, best(partial(np.matmul, a, b))))
        rows.append(("dsyrk", n, best(partial(blas.dsyrk, 1.0, a, lower=True))))
        rows.append(("dtrsm", n, best(partial(blas.dtrsm, 1.0, unit, b, lower=True, diag=True))))
        rows.append(("cholesky", n, best(partial(np.linalg.cholesky, spd))))
        rows.append(("solve", n, best(partial(np.linalg.solve, a, x))))
    for name, n, ns in rows:
        print(f"{label}\t{name}\t{n}\t{ns}")


if __name__ == "__main__":
    main()
