#!/usr/bin/env python3
"""Interleaved ABBA benchmark comparing generic vs EESSI stackhands native builds.

Compares `bench_exact_gemm_residual` and `bench_repro_ab` binaries built inside
the same EESSI 2026.06 toolchain with generic x86-64 codegen (`-C linker=gcc`)
versus compute-node native codegen (`-C target-cpu=native -C linker=gcc` and
`-march=native`). Asserts 0-bit identical outputs across all cases.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import statistics
import subprocess
from pathlib import Path

GEMM_METRICS = (
    "gemm_exact_residual_ms",
    "exact_gemm_auto_ms",
    "exact_gemm_output_lattice_ms",
    "bounded_limbs_ms",
    "sparse_panel_ms",
)


def run_json(exe: Path) -> dict:
    proc = subprocess.run([str(exe)], capture_output=True, text=True, check=True)
    return json.loads(proc.stdout)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Paired ABBA comparison of generic vs EESSI stackhands native rgsafemath builds"
    )
    parser.add_argument("--generic-gemm", "--gemm-baseline", dest="gemm_baseline", required=True, type=Path)
    parser.add_argument("--native-gemm", "--gemm-native", dest="gemm_native", required=True, type=Path)
    parser.add_argument("--generic-repro", "--repro-baseline", dest="repro_baseline", required=True, type=Path)
    parser.add_argument("--native-repro", "--repro-native", dest="repro_native", required=True, type=Path)
    parser.add_argument("--reps", type=int, default=3, help="ABBA pairs per suite")
    parser.add_argument("--json-out", "--out-json", dest="out_json", required=True, type=Path)
    parser.add_argument("--md-out", "--out-md", dest="out_md", required=True, type=Path)
    args = parser.parse_args()

    # Exact GEMM interleaved ABBA
    gemm_samples: dict[str, dict[str, dict[str, list[float]]]] = {}
    gemm_schedule = [
        ("baseline", args.gemm_baseline),
        ("native", args.gemm_native),
        ("native", args.gemm_native),
        ("baseline", args.gemm_baseline),
    ]
    for _ in range(max(1, args.reps)):
        for arm, exe in gemm_schedule:
            doc = run_json(exe)
            for row in doc["cases"]:
                if not row.get("bit_exact", False):
                    raise RuntimeError(f"Non-bit-exact GEMM case on {arm}: {row}")
                cname = row["case"]
                bucket = gemm_samples.setdefault(cname, {"baseline": {}, "native": {}})
                for m in GEMM_METRICS:
                    if m in row:
                        bucket[arm].setdefault(m, []).append(float(row[m]))

    gemm_summary = []
    for cname, arms in gemm_samples.items():
        for m in GEMM_METRICS:
            b_vals = arms["baseline"].get(m, [])
            n_vals = arms["native"].get(m, [])
            if not b_vals or not n_vals:
                continue
            b_med = statistics.median(b_vals)
            n_med = statistics.median(n_vals)
            gemm_summary.append(
                {
                    "case": cname,
                    "metric": m,
                    "baseline_median_ms": round(b_med, 4),
                    "native_median_ms": round(n_med, 4),
                    "speedup": round(b_med / n_med if n_med > 0 else 0.0, 4),
                    "bit_exact": True,
                }
            )

    # ReproSum interleaved ABBA
    repro_samples: dict[str, dict[str, list[float]]] = {}
    repro_bits: dict[str, dict[str, str]] = {}
    repro_schedule = [
        ("baseline", args.repro_baseline),
        ("native", args.repro_native),
        ("native", args.repro_native),
        ("baseline", args.repro_baseline),
    ]
    for _ in range(max(1, args.reps)):
        for arm, exe in repro_schedule:
            doc = run_json(exe)
            for row in doc.get("results", doc.get("cases", [])):
                key = f"{row['case']}_n{row['n']}"
                repro_samples.setdefault(key, {"baseline": [], "native": []})[arm].append(
                    float(row["rgsafemath_ms"])
                )
                prev = repro_bits.setdefault(key, {}).get(arm)
                if prev is not None and prev != row["bits"]:
                    raise RuntimeError(f"Non-deterministic repro bits on {key} ({arm})")
                repro_bits[key][arm] = row["bits"]

    repro_summary = []
    for key, arms in repro_samples.items():
        b_bits = repro_bits[key]["baseline"]
        n_bits = repro_bits[key]["native"]
        if b_bits != n_bits:
            raise RuntimeError(f"Bit mismatch between baseline ({b_bits}) and native ({n_bits}) on {key}")
        b_med = statistics.median(arms["baseline"])
        n_med = statistics.median(arms["native"])
        repro_summary.append(
            {
                "case": key,
                "bits": n_bits,
                "baseline_median_ms": round(b_med, 4),
                "native_median_ms": round(n_med, 4),
                "speedup": round(b_med / n_med if n_med > 0 else 0.0, 4),
                "bit_exact": True,
            }
        )

    payload = {
        "benchmark": "rgsafemath_stackhands_native_ab",
        "eessi_software_subdir": os.environ.get("EESSI_SOFTWARE_SUBDIR", "unknown"),
        "arch": platform.machine(),
        "abba_pairs": args.reps,
        "exact_gemm": gemm_summary,
        "repro_sum": repro_summary,
    }

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    lines = [
        "# rgsafemath EESSI 2026.06 Stackhands Paired Native A/B Results",
        "",
        f"- EESSI_SOFTWARE_SUBDIR: `{payload['eessi_software_subdir']}`",
        f"- ABBA pairs: `{args.reps}` (0-bit parity verified on every case)",
        "",
        "## Exact GEMM (`bench_exact_gemm_residual`)",
        "",
        "| Case | Metric | Generic (ms) | EESSI Native (ms) | Speedup | Bit-exact |",
        "|------|--------|-------------:|------------------:|--------:|:---------:|",
    ]
    for row in gemm_summary:
        lines.append(
            f"| `{row['case']}` | `{row['metric']}` | {row['baseline_median_ms']:.4f} | "
            f"{row['native_median_ms']:.4f} | {row['speedup']:.3f}x | true |"
        )
    lines += [
        "",
        "## Reproducible Summation (`bench_repro_ab`)",
        "",
        "| Case | Bits | Generic (ms) | EESSI Native (ms) | Speedup | Bit-exact |",
        "|------|------|-------------:|------------------:|--------:|:---------:|",
    ]
    for row in repro_summary:
        lines.append(
            f"| `{row['case']}` | `{row['bits']}` | {row['baseline_median_ms']:.4f} | "
            f"{row['native_median_ms']:.4f} | {row['speedup']:.3f}x | true |"
        )

    args.out_md.parent.mkdir(parents=True, exist_ok=True)
    args.out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
