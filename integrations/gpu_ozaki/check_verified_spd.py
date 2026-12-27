# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Rohit Goswami
"""Compare every POTRS output to a rational Sherman-Morrison solve."""

import csv
import hashlib
import math
import struct
import sys
from collections import defaultdict
from fractions import Fraction
from statistics import median


def position(x):
    """Consecutive integer positions, keeping signed zeros distinct."""
    if not math.isfinite(x):
        raise ValueError("nonfinite solver output")
    (v,) = struct.unpack(">q", struct.pack(">d", x))
    return v if v >= 0 else -(1 << 63) - v - 1


def check(data, timings):
    groups = defaultdict(dict)
    for record in csv.DictReader(data):
        n, d, col, i = (int(record[k]) for k in ("order", "denominator", "rhs", "row"))
        items = groups[n, d, col]
        if not 0 <= i < n or i in items:
            raise ValueError("invalid or duplicate output row")
        items[i] = tuple(
            float.fromhex(record[k]) for k in ("u", "b", "vendor", "certified")
        )
    cases = [(n, d) for n in (32, 128, 512, 1024) for d in (512, 16)]
    if set(groups) != {(n, d, col) for n, d in cases for col in range(4)}:
        raise ValueError("incomplete case or RHS set")
    samples = defaultdict(dict)
    for row in csv.reader(timings):
        if row and row[0] == "sample":
            _, order, denominator, sample, *times = row
            group = samples[int(order), int(denominator)]
            if int(sample) in group:
                raise ValueError("duplicate timing sample")
            seconds = tuple(map(float, times))
            if len(times) != 3 or not all(math.isfinite(t) and t > 0 for t in seconds):
                raise ValueError("invalid timing")
            group[int(sample)] = seconds
    if set(samples) != set(cases):
        raise ValueError("incomplete timing set")

    print("order,d,components,vendor_wrong,max_ulp,certified_wrong,factor_s,raw_s,checked_s")
    failures = 0
    for n, d in cases:
        wrong = error = largest = 0
        u0 = None
        for col in range(4):
            rows = groups[n, d, col]
            if len(rows) != n:
                raise ValueError("missing component")
            u, b, x, y = zip(*(rows[i] for i in range(n)))
            if u0 is not None and u != u0:
                raise ValueError("matrix changed between columns")
            u0 = u
            if not all((v * d).is_integer() and abs(v * d) <= 8 for v in u):
                raise ValueError("inexact matrix construction")
            if not all((v * 2048).is_integer() and abs(v * 2048) <= 65535 for v in b):
                raise ValueError("unexpected RHS")
            # All entries of I + u u^T are exactly representable.
            u, b = tuple(map(Fraction, u)), tuple(map(Fraction, b))
            scale = sum(s * t for s, t in zip(u, b)) / (1 + sum(s * s for s in u))
            for i, (s, t) in enumerate(zip(u, b)):
                expected = position(float(t - s * scale))
                offset = abs(position(x[i]) - expected)
                wrong += offset != 0
                largest = max(largest, offset)
                error += position(y[i]) != expected
        series = samples[n, d]
        if set(series) != set(range(5)):
            raise ValueError("missing timing samples")
        values = (median(z) for z in zip(*series.values()))
        print(n, d, 4 * n, wrong, largest, error, *values, sep=",")
        failures += error
    if failures:
        raise ValueError(f"{failures} incorrectly rounded entries")
    return [
        struct.pack(">4d", *groups[key][i])
        for key in sorted(groups)
        for i in range(key[0])
    ]


def report(files):
    """Verify each run independently, then compare identical input components."""
    if not files or len(files) % 2:
        raise ValueError("supply pairs of answer and timing files")
    reference = None
    for data, times in zip(files[::2], files[1::2]):
        with open(data, newline="") as output, open(times, newline="") as log:
            values = check(output, log)
        if reference is None:
            reference = values
        for start, end, name in (
            (0, 8, "u"),
            (8, 16, "b"),
            (16, 24, "vendor"),
            (24, 32, "certified"),
        ):
            parts = [row[start:end] for row in values]
            mismatch = sum(
                piece != row[start:end] for piece, row in zip(parts, reference, strict=True)
            )
            digest = hashlib.sha256(b"".join(parts)).hexdigest()
            print(data, name, mismatch, digest, file=sys.stderr)
            if name != "vendor" and mismatch:
                raise ValueError(f"{mismatch} mismatched {name} components")


if __name__ == "__main__":
    report(sys.argv[1:])
