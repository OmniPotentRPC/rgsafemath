#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# dependencies = ["gmpy2>=2.2"]
# ///
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Rohit Goswami
"""Compare scalar and vector exp and expm1 with MPFR rounded directly to binary64."""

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


def sample_stream(seed: int) -> random.Random:
    """Reproduce the same floating-point test cases across builds."""
    return random.Random(seed)  # noqa: S311 - the sample sequence must be repeatable


def neighbors(x: float) -> tuple[float, float, float]:
    return math.nextafter(x, -math.inf), x, math.nextafter(x, math.inf)


def subnormals(count: int, seed: int) -> list[float]:
    """Probe every range-reduction boundary and changes in the number of bits."""
    points = {
        float.fromhex("-0x1.624d11835f472p+9"),
        float.fromhex("-0x1.639704ebcb606p+9"),
        float.fromhex("-0x1.631f885e2f19ep+9"),
    }

    with gmpy2.context(precision=224):
        ln2 = gmpy2.log(2)
        unit = gmpy2.mpfr(2) ** -1074
        limit = float(-1022 * ln2)
        for k in range(-1075 * 32 - 1, -1022 * 32 + 2):
            points.update(neighbors(float((k + 0.5) * ln2 / 32)))
        for shift in range(53):
            for offset in (-2, -1, 0, 1):
                lower = 2**shift + offset
                if lower >= 0:
                    points.update(neighbors(float(gmpy2.log((lower + gmpy2.mpfr("0.5")) * unit))))
    rng = sample_stream(seed)
    points.update(rng.uniform(-746, math.nextafter(limit, -math.inf)) for _ in range(count))
    return sorted(x for x in points if x < limit)


def other_arguments(kernel: str, count: int, seed: int) -> list[float]:
    """Include both sides of every table transition and the cancellation region."""
    root = Path(__file__).parent
    saved = json.loads((root / "hard_cases.json").read_text())[f"{kernel}_certified"]["inputs"]
    difficult = json.loads((root / "exp_midpoints.json").read_text())[kernel]
    points = [struct.unpack(">d", bytes.fromhex(bits[2:]))[0] for bits in saved]
    points.extend(map(float.fromhex, difficult))
    points.extend([0.0, -0.0, math.ulp(0.0), -math.ulp(0.0)])
    with gmpy2.context(precision=224):
        step = gmpy2.log(2) / 64
        # Even multiples are table centres. Odd multiples change the index.
        for k in range(-1023 * 64 if kernel == "exp" else -40 * 64, 1025 * 64):
            points.extend(neighbors(float(k * step)))
    for center in (-39.0, -(2.0**-54), 2.0**-54, 45.0, 80.0, 706.0):
        points.extend(neighbors(center))
    rng = sample_stream(seed)
    points.extend(rng.uniform(-708.0, 710.0) for _ in range(count))
    if kernel == "expm1":
        for x in (-0.03125, 0.03125):
            for neighbor in neighbors(x):
                points.extend([neighbor] * 32)
                points.extend((1.0, neighbor, -1.0, neighbor))
        points.extend(rng.uniform(-0.02, 0.02) for _ in range(count))
        points.extend(rng.uniform(-39.0, 80.0) for _ in range(count))
    return points


def check(library: ctypes.CDLL, kernel: str, inputs: list[float], seed: int) -> int:
    """Report any scalar or vector word that differs from MPFR."""
    scalar = getattr(library, f"rgsafemath_{kernel}_certified")
    scalar.argtypes = [ctypes.c_double]
    scalar.restype = ctypes.c_double
    vector = getattr(library, f"rgsafemath_{kernel}_slice")
    ptr = ctypes.POINTER(ctypes.c_double)
    vector.argtypes = [ptr, ptr, ctypes.c_size_t]
    vector.restype = ctypes.c_int32
    oracle = getattr(gmpy2, kernel)
    digest = hashlib.sha256()
    errors = 0
    examples = []
    # A wider intermediate followed by float() could round a near tie twice.
    with gmpy2.context(gmpy2.ieee(64)):
        for start in range(0, len(inputs), 8191):
            block = inputs[start : start + 8191]
            array = ctypes.c_double * len(block)
            output = array()
            rc = vector(array(*block), output, len(block))
            if rc != 0:
                raise RuntimeError(f"{kernel}_slice returned {rc}")
            for x, lane in zip(block, output, strict=True):
                reference = float(oracle(x))
                result = scalar(x)
                digest.update(struct.pack(">dd", x, result))
                if reference.hex() != result.hex() or lane.hex() != result.hex():
                    errors += 1
                    if len(examples) < 5:
                        examples.append((x.hex(), reference.hex(), result.hex(), lane.hex()))
    report = {
        "kernel": kernel,
        "inputs": len(inputs),
        "seed": seed,
        "mismatches": errors,
        "examples_x_expected_scalar_slice": examples,
        "sha256": digest.hexdigest(),
    }
    print(json.dumps(report, sort_keys=True))
    return errors


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("library", type=Path)
    parser.add_argument("--count", type=int, default=160000)
    parser.add_argument("--seed", type=int, default=913)
    args = parser.parse_args()
    if args.count < 0:
        parser.error("count must be nonnegative")
    library = ctypes.CDLL(str(args.library.resolve()))
    errors = check(library, "exp", subnormals(args.count, args.seed), args.seed)
    for kernel in ("exp", "expm1"):
        errors += check(library, kernel, other_arguments(kernel, args.count, args.seed), args.seed)
    return int(errors != 0)


if __name__ == "__main__":
    raise SystemExit(main())
