#!/usr/bin/env python3
"""Compile one C++ candidate with emcc and run it under Node.

The CPU tuners use this when ``--wasm`` is set.
The default tuner compiles with ``g++ -shared -O3 -march=native``.
A missing ``emcc`` or ``node`` fails the process.
"""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

EMCC_FLAGS = [
    "-O3",
    "-std=c++17",
    "-ffp-contract=off",
    "-sNODERAWFS=1",
    "-sALLOW_MEMORY_GROWTH=1",
    "-sEXIT_RUNTIME=1",
    "-sSTACK_SIZE=8388608",
    "-Wno-unused-command-line-argument",
]


def emcc() -> str:
    """Return em++. The kernels use libc++ chrono, and emcc does not link it."""
    found = shutil.which("em++") or shutil.which("emcc")
    if not found:
        raise SystemExit("em++ is not on PATH")
    return found


def node() -> str:
    found = os.environ.get("RGSAFEMATH_NODE") or shutil.which("node")
    if not found:
        raise SystemExit("node is not on PATH")
    return found


def compile_js(source: str, out_js: Path, *, extra_flags: list[str] | None = None) -> None:
    src = out_js.with_suffix(".cc")
    src.write_text(source, encoding="utf-8")
    cmd = [emcc(), str(src), "-o", str(out_js), *EMCC_FLAGS, *(extra_flags or [])]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(proc.stderr or proc.stdout or f"emcc exited {proc.returncode}")
    wasm = out_js.with_suffix(".wasm")
    if not wasm.is_file():
        raise RuntimeError(f"emcc did not write {wasm}")


def run_js(out_js: Path, args: list[str]) -> str:
    proc = subprocess.run([node(), str(out_js), *args], capture_output=True, text=True)
    if proc.returncode != 0:
        detail = (proc.stderr or proc.stdout or "").strip()
        raise RuntimeError(detail or f"node exited {proc.returncode}")
    return proc.stdout.strip()


def emit_llvm(source_cc: Path, out_ll: Path) -> str:
    """Write LLVM IR for ``source_cc`` and return the text."""
    proc = subprocess.run(
        [
            emcc(),
            "-S",
            "-emit-llvm",
            "-O3",
            "-std=c++17",
            "-ffp-contract=off",
            str(source_cc),
            "-o",
            str(out_ll),
        ],
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        raise RuntimeError(proc.stderr or proc.stdout or "emcc -emit-llvm failed")
    return out_ll.read_text(encoding="utf-8", errors="replace")
