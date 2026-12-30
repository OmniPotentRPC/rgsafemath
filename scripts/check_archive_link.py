#!/usr/bin/env python3
"""Link a static archive and a second Rust archive into one shared library."""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCES = ROOT / "tests" / "two_rust_archives"


def main(argv: list[str]) -> int:
    if len(argv) < 3:
        print("usage: check_archive_link.py ARCHIVE CC [ARG...]", file=sys.stderr)
        return 2
    archive, cc = argv[1], argv[2:]
    with tempfile.TemporaryDirectory() as tmp:
        second = Path(tmp) / "libsecond.a"
        shared = Path(tmp) / "libboth.so"
        program = Path(tmp) / "norm"
        rustc = [os.environ.get("RUSTC", "rustc"), "--crate-type=staticlib", "-O"]
        subprocess.check_call([*rustc, "-o", second, SOURCES / "second.rs"])
        # The linker meets the archive under test first and keeps its groups.
        subprocess.check_call(
            [*cc, "-shared", "-fPIC", f"-I{ROOT / 'include'}", "-o", shared]
            + [SOURCES / "both.c", archive, second, "-lm", "-lpthread", "-ldl"]
        )
        subprocess.check_call(
            [*cc, "-o", program, SOURCES / "main.c", shared, f"-Wl,-rpath,{tmp}"]
        )
        norm = subprocess.check_output([program], text=True)
    print(norm, end="")
    return 0 if norm == "norm of (3, 4): 5\n" else 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
