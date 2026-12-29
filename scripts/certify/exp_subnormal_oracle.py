#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# dependencies = ["gmpy2>=2.2"]
# ///
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Rohit Goswami
"""Compare subnormal exponentials with MPFR rounded directly to binary64."""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import math
import random
import struct
from pathlib import Path

import gmpy2


def arguments(count: int, seed: int) -> list[float]:
    """Probe every range-reduction boundary and changes in the number of bits."""
    points = {
        float.fromhex("-0x1.624d11835f472p+9"),
        float.fromhex("-0x1.639704ebcb606p+9"),
        float.fromhex("-0x1.631f885e2f19ep+9"),
    }

    def neighbors(center: float) -> None:
        points.update((math.nextafter(center, -math.inf), center, math.nextafter(center, math.inf)))

    with gmpy2.context(precision=224):
        ln2 = gmpy2.log(2)
        unit = gmpy2.mpfr(2) ** -1074
        limit = float(-1022 * ln2)
        for k in range(-1075 * 32 - 1, -1022 * 32 + 2):
            neighbors(float((k + 0.5) * ln2 / 32))
        for shift in range(53):
            for offset in (-2, -1, 0, 1):
                lower = 2**shift + offset
                if lower >= 0:
                    neighbors(float(gmpy2.log((lower + gmpy2.mpfr("0.5")) * unit)))
    rng = random.Random(seed)
    points.update(rng.uniform(-746, math.nextafter(limit, -math.inf)) for _ in range(count))
    return sorted(x for x in points if x < limit)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("library", type=Path)
    parser.add_argument("--count", type=int, default=160000)
    parser.add_argument("--seed", type=int, default=913)
    args = parser.parse_args()
    if args.count < 0:
        parser.error("count must be nonnegative")
    exp = ctypes.CDLL(str(args.library.resolve())).rgsafemath_exp_certified
    exp.argtypes = [ctypes.c_double]
    exp.restype = ctypes.c_double
    inputs = arguments(args.count, args.seed)
    digest = hashlib.sha256()
    errors = 0
    examples = []
    # A wider intermediate followed by float() could round a near tie twice.
    with gmpy2.context(gmpy2.ieee(64)):
        for x in inputs:
            reference = float(gmpy2.exp(x))
            result = exp(x)
            digest.update(struct.pack(">dd", x, result))
            if result.hex() != reference.hex():
                errors += 1
                if len(examples) < 5:
                    examples.append((x.hex(), reference.hex(), result.hex()))
    report = {
        "inputs": len(inputs),
        "seed": args.seed,
        "mismatches": errors,
        "examples_x_expected_actual": examples,
        "sha256": digest.hexdigest(),
    }
    print(json.dumps(report, sort_keys=True))
    return int(errors != 0)


if __name__ == "__main__":
    raise SystemExit(main())
