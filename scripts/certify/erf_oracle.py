#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# dependencies = ["gmpy2>=2.2"]
# ///
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Rohit Goswami
"""Compare scalar and vector Gaussian tails with MPFR rounded to binary64."""

from __future__ import annotations

import argparse
import ctypes
import math
from pathlib import Path

from exp_oracle import check, sample_stream


def arguments(count: int, seed: int) -> list[float]:
    """Cover the integral joins, both signs, tiny arguments and subnormal tails."""
    points = [i / 32 for i in range(-224, 225)]
    joins = (0.0, 2.0**-1022, 2.0**-28, 0.5, 0.84375, 1.0, 1.25, 2.857, 6.0, 8.0, 26.0, 27.0, 27.2, 27.3, 28.0)
    for center in joins:
        for direction in (math.inf, -math.inf):
            x = center
            for _ in range(32):
                points.extend((x, -x))
                x = math.nextafter(x, direction)
    rng = sample_stream(seed)
    points.extend(rng.uniform(-7.0, 7.0) for _ in range(16384))
    points.extend(rng.uniform(7.0, 27.34) for _ in range(8192))
    for i in range(count):
        if i % 4 == 0:
            points.append(math.ldexp(rng.uniform(-1.0, 1.0), rng.randint(-1074, 0)))
        elif i % 4 == 1:
            points.append(rng.uniform(26.4, 27.3))
        elif i % 4 == 2:
            points.append(rng.uniform(0.5, 26.4))
        else:
            points.append(rng.uniform(-2.0, 2.0))
    return points


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("library", type=Path)
    parser.add_argument("--count", type=int, default=160000)
    parser.add_argument("--seed", type=int, default=1703)
    args = parser.parse_args()
    if args.count < 0:
        parser.error("count must be nonnegative")
    library = ctypes.CDLL(str(args.library.resolve()))
    xs = arguments(args.count, args.seed)
    errors = sum(check(library, kernel, xs, args.seed) for kernel in ("erf", "erfc"))
    return int(errors != 0)


if __name__ == "__main__":
    raise SystemExit(main())
