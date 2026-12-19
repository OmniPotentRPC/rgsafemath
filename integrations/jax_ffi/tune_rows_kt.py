#!/usr/bin/env python3
"""Offline Kernel Tuner preflight for rgsafemath row-batched reproducible CPU reductions.

Explores `(RGS_OMP_THREADS, RGS_ROW_TILE)` launch profiles while gating EVERY
candidate against bitwise exactness (`math.fsum` on adversarial cancellation
inputs) BEFORE recording timing. Includes a negative control that verifies a
lossy naive summation variant is rejected before timing.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import pathlib
import sys
import tempfile

import numpy as np


def _adversarial_rows(rows: int, width: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(20261217)
    x = rng.normal(size=(rows, width)).astype(np.float64)
    if width >= 4:
        # Inject catastrophic cancellation on every row
        x[:, 0] = 1.0e16
        x[:, 1] = 1.0
        x[:, 2] = -1.0e16
        x[:, 3] = 2.0
    ref = np.array([math.fsum(row) for row in x], dtype=np.float64)
    return x, ref


def _make_kernel_source(header_dir: pathlib.Path, mode: str = "repro") -> str:
    if mode == "lossy":
        return r"""
#include <algorithm>
#include <chrono>
#include <cstddef>
extern "C" float bench_rows(const double *x, double *y, int rows, int width) {
    auto t0 = std::chrono::steady_clock::now();
    #pragma omp parallel for schedule(static) num_threads(OMP_THREADS)
    for (int first = 0; first < rows; first += ROW_TILE) {
        int last = std::min(rows, first + ROW_TILE);
        for (int i = first; i < last; ++i) {
            double s = 0.0;
            const double *row = x + static_cast<std::size_t>(i) * width;
            for (int j = 0; j < width; ++j) s += row[j];
            y[i] = s;
        }
    }
    auto t1 = std::chrono::steady_clock::now();
    return std::chrono::duration<float, std::milli>(t1 - t0).count();
}
"""
    return f"""
#include "{header_dir / 'rgsafemath.h'}"
#include <algorithm>
#include <chrono>
#include <cstddef>
extern "C" float bench_rows(const double *x, double *y, int rows, int width) {{
    auto t0 = std::chrono::steady_clock::now();
    #pragma omp parallel for schedule(static) num_threads(OMP_THREADS)
    for (int first = 0; first < rows; first += ROW_TILE) {{
        int last = std::min(rows, first + ROW_TILE);
        for (int i = first; i < last; ++i) {{
            y[i] = rgsafemath_repro_sum(x + static_cast<std::size_t>(i) * width, static_cast<std::size_t>(width));
        }}
    }}
    auto t1 = std::chrono::steady_clock::now();
    return std::chrono::duration<float, std::milli>(t1 - t0).count();
}}
"""


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Offline Kernel Tuner preflight for rgsafemath row-batched reproducible reductions."
    )
    repo_root = pathlib.Path(__file__).resolve().parents[2]
    parser.add_argument(
        "--include",
        type=pathlib.Path,
        default=repo_root / "include",
        help="Path to rgsafemath C headers directory",
    )
    parser.add_argument(
        "--lib",
        type=pathlib.Path,
        default=repo_root / "target" / "release" / "librgsafemath.a",
        help="Path to librgsafemath.a static archive",
    )
    parser.add_argument(
        "--rows",
        type=int,
        default=1024,
        help="Number of rows to reduce",
    )
    parser.add_argument(
        "--width",
        type=int,
        default=4096,
        help="Row width (elements per row)",
    )
    parser.add_argument(
        "--out",
        type=pathlib.Path,
        default=None,
        help="Optional JSON file path to record verified tuning profiles",
    )
    cli = parser.parse_args()

    try:
        import kernel_tuner as kt
    except ImportError:
        print("kernel_tuner not installed; skipping offline autotuning run", file=sys.stderr)
        return 2

    include_dir = cli.include.resolve()
    static_lib = cli.lib.resolve()
    if not static_lib.is_file():
        print(f"missing {static_lib}; build with `cargo build --release -p rgsafemath-capi`", file=sys.stderr)
        return 1

    rows, width = cli.rows, cli.width
    x, ref = _adversarial_rows(rows, width)
    out = np.zeros(rows, dtype=np.float64)
    args = [x, out, np.int32(rows), np.int32(width)]
    tune_params = {"OMP_THREADS": [1, 2, 4], "ROW_TILE": [16, 64, 128]}
    compiler_options = [
        "-O3",
        "-std=c++17",
        "-ffp-contract=off",
        "-fopenmp",
        str(static_lib),
        "-lm",
        "-lpthread",
        "-ldl",
    ]

    def verify_bitwise(expected, actual, atol=None):
        del atol

        def bits_equal(exp, act):
            try:
                exp_a = np.ascontiguousarray(exp, dtype=np.float64)
                act_a = np.ascontiguousarray(act, dtype=np.float64)
            except (TypeError, ValueError):
                return False
            if exp_a.shape != act_a.shape:
                return False
            return bool(np.array_equal(exp_a.view(np.uint64), act_a.view(np.uint64)))

        if isinstance(expected, np.ndarray) and isinstance(actual, np.ndarray):
            return bits_equal(expected, actual)
        if not isinstance(expected, (list, tuple)) or not isinstance(actual, (list, tuple)):
            return False
        if len(expected) != len(actual):
            return False
        checked = 0
        for exp, act in zip(expected, actual):
            if exp is None:
                continue
            if not bits_equal(exp, act):
                return False
            checked += 1
        return checked > 0

    seq = np.empty(rows, dtype=np.float64)
    for i in range(rows):
        acc = 0.0
        for value in x[i]:
            acc += float(value)
        seq[i] = acc
    if np.array_equal(seq.view(np.uint64), ref.view(np.uint64)):
        print("adversarial fixture does not separate sequential sum from math.fsum", file=sys.stderr)
        return 1
    if verify_bitwise([None, ref, None, None], [None, seq, None, None]):
        print("bitwise verifier accepted a sequential sum", file=sys.stderr)
        return 1
    partial = ref.copy()
    partial[0] = seq[0]
    if verify_bitwise([None, ref, None, None], [None, partial, None, None]):
        print("bitwise verifier accepted a partially lossy output", file=sys.stderr)
        return 1

    # Run Kernel Tuner inside an isolated temp directory so temporary C files
    # never pollute the repository tree.
    orig_cwd = pathlib.Path.cwd()
    out_path = cli.out.resolve() if cli.out is not None else None
    with tempfile.TemporaryDirectory(prefix="rgsm_kt_") as tmpdir:
        os.chdir(tmpdir)
        try:
            # 1. Negative control: deliberately lossy naive sum MUST fail verification
            lossy_rejected = False
            try:
                res_lossy, _ = kt.tune_kernel(
                    "bench_rows",
                    _make_kernel_source(include_dir, mode="lossy"),
                    problem_size=(1,),
                    arguments=args,
                    tune_params={"OMP_THREADS": [1], "ROW_TILE": [64]},
                    lang="C",
                    compiler="g++",
                    compiler_options=compiler_options,
                    answer=[None, ref, None, None],
                    verify=verify_bitwise,
                    quiet=True,
                )
            except RuntimeError as exc:
                if "verification failed" not in str(exc).lower():
                    raise
                lossy_rejected = True
            else:
                lossy_rejected = len(res_lossy) == 0
            assert lossy_rejected, "Negative control failed: lossy summation was NOT rejected!"

            # 2. Tune certified bit-exact ReproAcc row profiles
            results, _env = kt.tune_kernel(
                "bench_rows",
                _make_kernel_source(include_dir, mode="repro"),
                problem_size=(1,),
                arguments=args,
                tune_params=tune_params,
                lang="C",
                compiler="g++",
                compiler_options=compiler_options,
                answer=[None, ref, None, None],
                verify=verify_bitwise,
                iterations=5,
                quiet=True,
            )
        finally:
            os.chdir(orig_cwd)

    assert results, "No valid profiles passed bitwise verification"
    best = min(results, key=lambda r: r["time"])
    payload = {
        "rows": rows,
        "width": width,
        "negative_control_rejected": lossy_rejected,
        "profiles_verified": len(results),
        "best": {
            "OMP_THREADS": int(best["OMP_THREADS"]),
            "ROW_TILE": int(best["ROW_TILE"]),
            "time_ms": float(best["time"]),
        },
        "profiles": [
            {
                "OMP_THREADS": int(r["OMP_THREADS"]),
                "ROW_TILE": int(r["ROW_TILE"]),
                "time_ms": float(r["time"]),
            }
            for r in results
        ],
    }
    if out_path is not None:
        out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"negative_control_rejected={lossy_rejected}")
    print(f"profiles_verified={len(results)}")
    print(
        f"best: OMP_THREADS={best['OMP_THREADS']} ROW_TILE={best['ROW_TILE']} "
        f"time_ms={best['time']:.3f}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
