# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Rohit Goswami
"""Check every eigenpair using rational roots and a 100-digit unit vector."""

import csv
import hashlib
import struct
import sys
from decimal import Decimal, localcontext
from fractions import Fraction
from pathlib import Path
from statistics import median


def audit(path: Path, samples: Path) -> None:
    digest = hashlib.sha256()
    with path.open() as source, samples.open() as timings, localcontext() as context:
        context.prec = 100
        rows = csv.DictReader(source)
        clocks = csv.DictReader(timings)
        print("n,components,raw_differences,solve_s,proof_s")
        for n in (32, 64, 128, 256):
            # For these orders a normalized Walsh matrix has entries
            # +/-1/sqrt(n), with the first entry in every column positive.
            q = float(1 / Decimal(n).sqrt())
            different = 0
            for j in range(n):
                root = 1 + Fraction(j + 1, n) + Fraction((811 * j + 73) % 1024, 1024 * n)
                for i in range(-1, n):
                    row = next(rows)
                    key = tuple(int(row[k]) for k in ("n", "column", "row"))
                    if key != (n, j, i):
                        raise ValueError(f"wrong order at {key}")
                    target = float(root) if i < 0 else (-1) ** (i & j).bit_count() * q
                    different += float.fromhex(row["raw"]) != target
                    value = float.fromhex(row["certified"])
                    if value != target:
                        raise ValueError(f"incorrect component {key}")
                    digest.update(struct.pack("<d", value))
            times = [next(clocks) for _ in range(3)]
            for rep, entry in enumerate(times):
                if (int(entry["n"]), int(entry["rep"])) != (n, rep):
                    raise ValueError(f"incorrect sample {entry}")
                if int(entry["certified_differences"]) != 0:
                    raise ValueError(f"repeat differs at n={n}, rep={rep}")
            if different != int(times[0]["raw_differences"]):
                raise ValueError("raw differences disagree")
            solve = median(float(e["solve_s"]) for e in times)
            proof = median(float(e["proof_s"]) for e in times)
            print(f"{n},{n * (n + 1)},{different},{solve:.9f},{proof:.9f}")
        if next(rows, None) is not None or next(clocks, None) is not None:
            raise ValueError("additional samples")
    print("sha256", digest.hexdigest())


if __name__ == "__main__":
    audit(Path(sys.argv[1]), Path(sys.argv[2]))
