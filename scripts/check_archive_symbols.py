#!/usr/bin/env python3
"""Fail when a static archive keeps a global symbol outside rgsafemath_."""

from __future__ import annotations

import subprocess
import sys


def main(argv: list[str]) -> int:
    if len(argv) != 3:
        print("usage: check_archive_symbols.py NM ARCHIVE", file=sys.stderr)
        return 2
    listing = subprocess.check_output(
        [argv[1], "-g", "--defined-only", argv[2]], text=True
    )
    names = [
        line.split()[-1]
        for line in listing.splitlines()
        if len(line.split()) >= 2 and not line.endswith(":")
    ]
    # The weak personality reference stays global so a shared library can bind it.
    allowed = {"DW.ref.rust_eh_personality"}
    extra = sorted(
        {
            name
            for name in names
            if not name.startswith("rgsafemath_") and name not in allowed
        }
    )
    if extra:
        print(
            "global symbols outside rgsafemath_: " + ", ".join(extra[:8]),
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
