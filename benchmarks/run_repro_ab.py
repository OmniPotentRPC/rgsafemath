#!/usr/bin/env python3
"""Interleaved ABBA benchmark comparing a baseline and HEAD rgsafemath build."""

from __future__ import annotations

import argparse
import json
import platform
import statistics
import subprocess
import sys
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-bin", required=True)
    parser.add_argument("--head-bin", required=True)
    parser.add_argument("--base-ref", default="v0.6.0")
    parser.add_argument("--abba-blocks", type=int, default=3)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    order = ["base", "head", "head", "base"] * args.abba_blocks
    samples: dict[str, dict[tuple[str, int], list[float]]] = {"base": {}, "head": {}}
    bits: dict[tuple[str, int], str] = {}

    for arm in order:
        exe = args.base_bin if arm == "base" else args.head_bin
        proc = subprocess.run([exe], check=True, capture_output=True, text=True)
        data = json.loads(proc.stdout)
        for row in data["results"]:
            key = (row["case"], int(row["n"]))
            samples[arm].setdefault(key, []).append(float(row["rgsafemath_ms"]))
            prev = bits.get(key)
            if prev is not None and prev != row["bits"]:
                print(
                    f"BIT MISMATCH on {key}: {prev} vs {row['bits']}",
                    file=sys.stderr,
                )
                return 2
            bits[key] = row["bits"]

    summary = []
    for key in sorted(bits.keys(), key=lambda kv: (kv[1], kv[0])):
        b_med = statistics.median(samples["base"][key])
        h_med = statistics.median(samples["head"][key])
        summary.append(
            {
                "case": key[0],
                "n": key[1],
                "bits": bits[key],
                "base_median_ms": round(b_med, 4),
                "head_median_ms": round(h_med, 4),
                "speedup_head_over_base": round(b_med / h_med, 3),
                "bit_exact": True,
            }
        )

    out_obj = {
        "hostname": platform.node(),
        "base_ref": args.base_ref,
        "order": f"ABBAx{args.abba_blocks}",
        "results": summary,
    }
    Path(args.out).write_text(json.dumps(out_obj, indent=2) + "\n", encoding="utf-8")

    for r in summary:
        print(
            f"{r['case']:24s} n={r['n']:7d} "
            f"base={r['base_median_ms']:8.4f} ms  "
            f"head={r['head_median_ms']:8.4f} ms  "
            f"speedup={r['speedup_head_over_base']:6.3f}x  "
            f"bits={r['bits']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
