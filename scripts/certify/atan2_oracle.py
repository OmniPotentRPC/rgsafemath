#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# dependencies = ["gmpy2>=2.2", "numpy>=1.26"]
# ///
# MIT License
# Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>
"""Compare both atan2 slices of a compiled library with one MPFR rounding."""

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
import numpy as np


def binary64(bits: int) -> float:
    return struct.unpack(">d", bits.to_bytes(8, "big"))[0]


def pairs(count: int, seed: int):
    """Keep signed axes, exponent extremes, table boundaries and tiny ties."""
    rng = random.Random(seed)
    y = 0.5 * binary64(0x5725C47EC12D175D)
    x = binary64(0x58DCFDA488A53E5A)
    small = binary64(1)
    large = binary64(0x7FEFFFFFFFFFFFFF)
    axes = (0.0, -0.0, small, -small, large, -large, math.inf, -math.inf)
    for a in axes:
        for b in axes:
            yield a, b
    for sign in (-1, 1):
        for side in (-1, 1):
            yield sign * y, side * x
            for i in range(65):
                edge = i / 64
                for q in (math.nextafter(edge, 0), edge, math.nextafter(edge, 1)):
                    yield sign * q, float(side)
                    yield float(sign), side * q
    for i in range(1, 4096, 2):
        yield binary64(i), 2.0
        yield -binary64(i), 2.0
    for _ in range(count):
        a = binary64(rng.getrandbits(64))
        b = binary64(rng.getrandbits(64))
        if math.isfinite(a) and math.isfinite(b):
            yield a, b
        yield rng.uniform(-1, 1), rng.uniform(-1, 1)


def check(path: Path, ys: np.ndarray, xs: np.ndarray, expected: np.ndarray) -> int:
    lib = ctypes.CDLL(str(path.resolve()))
    ptr = np.ctypeslib.ndpointer(dtype=np.float64, ndim=1, flags="C_CONTIGUOUS")
    errors = 0
    for name in ("rgsafemath_atan2_slice", "rgsafemath_atan2_slice_parallel"):
        fn = getattr(lib, name)
        fn.argtypes = [ptr, ptr, ptr, ctypes.c_size_t]
        fn.restype = ctypes.c_int32
        result = np.full_like(ys, math.nan)
        status = fn(ys, xs, result, len(ys))
        if status != 0:
            raise RuntimeError(f"{name} returned {status}")
        bad = np.flatnonzero(result.view(np.uint64) != expected.view(np.uint64))
        errors += len(bad)
        examples = [
            [float(v[i]).hex() for v in (ys, xs, expected, result)] for i in bad[:6]
        ]
        report = {
            "function": name,
            "mpfr": gmpy2.mpfr_version(),
            "pairs": len(ys),
            "mismatches": len(bad),
            "examples_y_x_expected_actual": examples,
            "sha256": hashlib.sha256(result.astype("<f8").tobytes()).hexdigest(),
        }
        print(json.dumps(report, sort_keys=True))
    return errors


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("library", type=Path)
    parser.add_argument("--count", type=int, default=250000)
    parser.add_argument("--seed", type=int, default=831771)
    args = parser.parse_args()
    ys, xs = np.array(list(pairs(args.count, args.seed)), dtype=np.float64).T.copy()
    with gmpy2.context(gmpy2.ieee(64)):
        expected = np.fromiter(
            (gmpy2.atan2(float(y), float(x)) for y, x in zip(ys, xs, strict=True)),
            dtype=np.float64,
            count=len(ys),
        )
    return int(check(args.library, ys, xs, expected) != 0)


if __name__ == "__main__":
    raise SystemExit(main())
