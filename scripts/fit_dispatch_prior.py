#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "numpy>=2",
# ]
# ///
# MIT License
# Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>
"""Fit the cold-start costs of the exact-GEMM dispatcher.

Reads the table that `crates/rgsafemath-core/examples/exact_gemm_arms.rs` prints. The two
arms without a CRT take the time that `Expected` in `exact.rs` gives, times one factor for
both, so that their order stays that of `ExactResidualEngine::Auto`. The time of a CRT arm
grows with the number of its channels and with a power of the time of the dense engine. The
output is the rows of `COLD_START` and the regret of the arm they pick for each product:
its time over that of the fastest arm.

Usage:
    fit_dispatch_prior.py [TABLE]            print the fit and its regret
    fit_dispatch_prior.py [TABLE] --check    also fail if dispatch.rs holds other rows
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
TABLE = ROOT / "benchmarks" / "results" / "exact_gemm_arms_9950x.tsv"
SOURCES = ROOT / "crates" / "rgsafemath-core" / "src"

L2_BYTES = 1 << 20  # per core of the Ryzen 9 9950X

ARMS = ["limb", "sparse", "crt", "low_byte"]


def costs(name: str) -> np.ndarray:
    source = (SOURCES / "exact.rs").read_text(encoding="utf-8")
    values = re.search(rf"const {name}: \[f64; \d\] = \[(.*?)\];", source).group(1)
    return np.array([float(value) for value in values.split(",")])


def features(t: np.ndarray) -> np.ndarray:
    """`context_features` of `dispatch.rs`, with `Expected::new` of `exact.rs`."""
    m, k, n, active, width = (t[name] for name in ("m", "k", "n", "active", "width"))
    call, operand, any_output = costs("COMMON_COSTS")
    per_regime = np.stack([costs("WIDE_COSTS"), costs("NARROW_COSTS")])
    each, row, product, entry, output = per_regime[(width <= 126).astype(int)].T
    share = active / (m * k * n)
    entries = m * k * np.sqrt(share)
    reached = 1 - (1 - share) ** k
    common = call + operand * k * (m + n) + (any_output + output * reached) * m * n
    dense = (each * n + row) * m * k
    packed = product * active + entry * entries
    working_set = 8 * (m * k + k * n + m * n)
    counts = [width, t["channels"], working_set / L2_BYTES]
    times = [np.log(common + dense), np.log(common + packed)]
    return np.stack([np.ones(len(t)), *times, *map(np.log1p, counts)], axis=1)


def fit(phi: np.ndarray, ns: np.ndarray, has_crt: np.ndarray) -> np.ndarray:
    log_ns = np.log(np.where(ns > 0, ns, 1))
    rows = np.zeros((len(ARMS), phi.shape[1]))
    rows[0, 1] = rows[1, 2] = 1
    rows[:2, 0] = (log_ns[:, :2] - phi[:, 1:3]).mean()
    for arm in (2, 3):
        rows[arm, 4] = 1
        x, y = phi[has_crt], log_ns[has_crt, arm]
        rows[arm, :2] = np.linalg.lstsq(x[:, :2], y - x[:, 4], rcond=None)[0]
    return rows.round(3) + 0.0


def rust_rows(rows: np.ndarray) -> list[str]:
    return ["[" + ", ".join(repr(float(c)) for c in row) + "]," for row in rows]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("table", nargs="?", type=Path, default=TABLE)
    parser.add_argument("--check", action="store_true", help="compare the rows of dispatch.rs")
    args = parser.parse_args()

    t = np.genfromtxt(args.table, names=True, delimiter="\t")
    phi = features(t)
    ns = np.stack([t[arm] for arm in ARMS], axis=1)
    # A product beyond the modulus basis has no CRT channels, and its CRT arms are not timed.
    has_crt = t["channels"] > 0
    rows = fit(phi, ns, has_crt)

    runs = np.stack([np.ones_like(has_crt)] * 2 + [has_crt] * 2, axis=1)
    cost = np.where(runs, phi @ rows.T, np.inf)
    ns = np.where(runs, ns, np.inf)
    regret = ns[np.arange(len(t)), cost.argmin(axis=1)] / ns.min(axis=1)
    worst = t[regret.argmax()]
    print("\n".join(rust_rows(rows)))
    print(f"{len(t)} products, regret {np.exp(np.log(regret).mean()):.4f} on average")
    print(f"at most {regret.max():.3f}, for " + " ".join(f"{v:g}" for v in worst))
    fastest = np.bincount(ns.argmin(axis=1), minlength=len(ARMS))
    print("fastest arm: " + ", ".join(f"{arm} {c}" for arm, c in zip(ARMS, fastest)))

    if not args.check:
        return 0
    source = (SOURCES / "dispatch.rs").read_text(encoding="utf-8")
    block = re.search(r"const COLD_START: [^=]*= \[\n(.*?)\n\];", source, re.DOTALL)
    shipped = [line.strip() for line in block.group(1).splitlines()] if block else []
    if shipped != rust_rows(rows):
        print("COLD_START in dispatch.rs holds other rows")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
