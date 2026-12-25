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

Reads the table that `crates/rgsafemath-core/examples/exact_gemm_arms.rs` prints. The sources
say how long each arm is expected to take: `Expected` in `exact.rs` for the two arms without a
CRT, and `expected_ns` in `centered_crt/residues.rs` for the others. The two engines behind the
first arms share one factor, so that their order stays that of `ExactResidualEngine::Auto`. It is
fitted to the products that an engine computes itself.

The output is the rows of `COLD_START`, and the regret of the arm that they pick for each
product: its time over that of the fastest arm. The automatic product is compared with the
fastest arm as well.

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

LANES = 16  # moduli in a vector
# The dense engine leaves a product to the packed one if that takes less than this share.
DENSE_SHARE = 0.7

ARMS = ["limb", "sparse", "crt", "low_byte"]


def costs(name: str, file: str = "exact.rs") -> np.ndarray:
    source = (SOURCES / file).read_text(encoding="utf-8")
    values = re.search(rf"const {name}: \[f64; \d\] = \[(.*?)\];", source).group(1)
    return np.array([float(value) for value in values.split(",")])


def expected(t: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Nanoseconds that each arm is expected to take, and where the dense engine has to work."""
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

    call, inner, entry, product, output = costs("VNNI_COSTS", "centered_crt/residues.rs")
    vectors = np.ceil(t["channels"] / LANES)
    each = entry * k * (m + n) + product * m * k * n + output * m * n
    residues = call + inner * k + vectors * each
    ns = np.stack([common + dense, common + packed, residues, residues], axis=1)
    return ns, packed >= DENSE_SHARE * dense


def fit(log_ratio: np.ndarray, is_dense: np.ndarray) -> np.ndarray:
    """The rows of `COLD_START`. A CRT arm without a time of its own is like the dense engine."""
    factor = np.concatenate([log_ratio[is_dense, 0], log_ratio[:, 1]]).mean()
    rows = np.zeros((len(ARMS), 6))
    rows[:, 0] = factor.round(3)
    rows[range(len(ARMS)), [1, 2, 1, 1]] = 1
    return rows + 0.0


def rust_rows(rows: np.ndarray) -> list[str]:
    return ["[" + ", ".join(repr(float(c)) for c in row) + "]," for row in rows]


def summary(ratio: np.ndarray, t: np.ndarray) -> str:
    worst = " ".join(f"{t[ratio.argmax()][name]:g}" for name in t.dtype.names[:9])
    return f"{np.exp(np.log(ratio).mean()):.3f} on average, at most {ratio.max():.3f} for {worst}"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("table", nargs="?", type=Path, default=TABLE)
    parser.add_argument("--check", action="store_true", help="compare the rows of dispatch.rs")
    args = parser.parse_args()

    t = np.genfromtxt(args.table, names=True, delimiter="\t")
    # A product beyond the modulus basis has no CRT channels, and its CRT arms are not timed.
    has_crt = t["channels"] > 0
    runs = np.stack([np.ones_like(has_crt)] * 2 + [has_crt] * 2, axis=1)
    ns = np.where(runs, np.stack([t[arm] for arm in ARMS], axis=1), np.inf)
    model, is_dense = expected(t)
    rows = fit(np.log(ns / model), is_dense)

    cost = np.log(np.where(runs, model, np.inf))
    cost[:, :2] += rows[0, 0]
    fastest = ns.min(axis=1)
    print("\n".join(rust_rows(rows)))
    print(f"{len(t)} products, time over that of the fastest arm:")
    print("  the expected one:", summary(ns[np.arange(len(t)), cost.argmin(axis=1)] / fastest, t))
    print("  automatic choice:", summary(t["auto"] / fastest, t))
    counts = np.bincount(ns.argmin(axis=1), minlength=len(ARMS))
    print("fastest arm: " + ", ".join(f"{arm} {c}" for arm, c in zip(ARMS, counts)))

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
