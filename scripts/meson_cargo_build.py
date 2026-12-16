#!/usr/bin/env python3
"""Helper invoked by Meson custom_target to build librgsafemath.a via Cargo."""

import argparse
import os
import shutil
import subprocess
from pathlib import Path


def cargo_net_offline() -> bool:
    """True when Cargo's offline switch is set in the environment."""
    raw = os.environ.get("CARGO_NET_OFFLINE", "")
    return raw.lower() in {"1", "true", "yes"}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--target-dir", required=True)
    parser.add_argument("--profile", choices=["debug", "release"], default="release")
    parser.add_argument("--output", required=True)
    parser.add_argument(
        "--no-default-features",
        action="store_true",
        help="Build rgsafemath-capi without default features (no rayon).",
    )
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Pass --offline to cargo. Also implied by CARGO_NET_OFFLINE.",
    )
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
    if args.no_default_features:
        cmd.append("--no-default-features")
    if args.offline or cargo_net_offline():
        cmd.append("--offline")

    subprocess.run(cmd, check=True)
    profile_dir = Path(args.target_dir) / args.profile
    candidates = [profile_dir / "librgsafemath.a", profile_dir / "rgsafemath.lib"]
    built = next((path for path in candidates if path.is_file()), None)
    if built is None:
        looked = ", ".join(str(path) for path in candidates)
        raise SystemExit(f"cargo staticlib not found; looked for {looked}")
    shutil.copy2(built, Path(args.output))


if __name__ == "__main__":
    main()
