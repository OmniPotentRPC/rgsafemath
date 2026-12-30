# /// script
# requires-python = ">=3.11"
# dependencies = ["gmpy2>=2.2"]
# ///
# MIT License
# Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>

"""Check that both bounds cover the corresponding directed MPFR result."""

from __future__ import annotations

import argparse
import hashlib
import math
import random
import struct
import subprocess
from pathlib import Path

import gmpy2

from exp_oracle import neighbors, other_arguments, subnormals


def logs(count: int, seed: int) -> list[float]:
    """Sample the whole positive domain and straddle every mantissa split."""
    points = [math.ulp(0.0), math.nextafter(math.inf, 0.0)]
    for exponent in range(-1074, 1024):
        for mantissa in (1.0, 1.5):
            points.extend(neighbors(math.ldexp(mantissa, exponent)))
    rng = random.Random(seed)
    for _ in range(count):
        bits = rng.randrange(1, 0x7FF0000000000000)
        points.append(struct.unpack("<d", struct.pack("<Q", bits))[0])
    return [x for x in points if 0 < x < math.inf]


def verify(program: Path, name: str, values: list[float]) -> None:
    kernel = getattr(gmpy2, name)
    worst = 0
    digest = hashlib.sha256()
    for start in range(0, len(values), 65536):
        block = values[start : start + 65536]
        data = struct.pack(f"<{len(block)}d", *block)
        output = subprocess.run([program, name], input=data, stdout=subprocess.PIPE, check=True)
        digest.update(data)
        digest.update(output.stdout)
        with gmpy2.context(gmpy2.ieee(64), round=gmpy2.RoundDown):
            lower = [float(kernel(x)) for x in block]
        with gmpy2.context(gmpy2.ieee(64), round=gmpy2.RoundUp):
            upper = [float(kernel(x)) for x in block]
        pairs = struct.iter_unpack("<dd", output.stdout)
        for x, a, b, (lo, hi) in zip(block, lower, upper, pairs, strict=True):
            if not lo <= a <= b <= hi:
                raise ArithmeticError(f"{name}({x.hex()}) [{lo}, {hi}] misses [{a}, {b}]")
            left, right = struct.unpack("<QQ", struct.pack("<dd", lo, hi))
            worst = max(worst, abs(right - left))
    print(name, len(values), "max span in binary64 steps", worst, "sha256", digest.hexdigest())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("program", type=Path)
    parser.add_argument("--count", type=int, default=100_000)
    args = parser.parse_args()
    program = args.program.resolve(strict=True)
    seed = 53
    verify(program, "log", logs(args.count, seed))
    points = other_arguments("exp", args.count, seed)
    points.extend(subnormals(args.count, seed))
    for x in (-746.0, 710.0, -math.ulp(0.0), math.ulp(0.0)):
        points.extend(neighbors(x))
    verify(program, "exp", points)


if __name__ == "__main__":
    main()
