#!/usr/bin/env python3
"""Helper invoked by Meson custom_target to build librgsafemath.a via Cargo."""

import argparse
import shutil
import subprocess
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--target-dir", required=True)
    parser.add_argument("--profile", choices=["debug", "release"], default="release")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    cmd = [
        "cargo",
        "build",
        "-p",
        "rgsafemath-capi",
        "--manifest-path",
        args.manifest,
        "--target-dir",
        args.target_dir,
    ]
    if args.profile == "release":
        cmd.append("--release")

    subprocess.run(cmd, check=True)
    built = Path(args.target_dir) / args.profile / "librgsafemath.a"
    shutil.copy2(built, Path(args.output))


if __name__ == "__main__":
    main()
