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

    manifest_path = Path(args.manifest).resolve()
    manifest_dir = manifest_path.parent
    vendor_cfg = manifest_dir / ".cargo" / "config.toml"
    has_vendored = (
        vendor_cfg.is_file()
        and "vendored-sources" in vendor_cfg.read_text(encoding="utf-8", errors="ignore")
    )

    cmd = [
        "cargo",
        "build",
        "-p",
        "rgsafemath-capi",
        "--manifest-path",
        str(manifest_path),
        "--target-dir",
        str(Path(args.target_dir).resolve()),
    ]
    if args.profile == "release":
        cmd.append("--release")
    if args.no_default_features:
        cmd.append("--no-default-features")
    if args.offline or cargo_net_offline() or has_vendored:
        cmd.append("--offline")

    subprocess.run(cmd, cwd=manifest_dir, check=True)
    cargo_target = os.environ.get("CARGO_BUILD_TARGET", "").strip()
    if cargo_target.endswith(".json"):
        cargo_target = Path(cargo_target).stem
    profile_dir = Path(args.target_dir) / cargo_target / args.profile
    candidates = [profile_dir / "librgsafemath.a", profile_dir / "rgsafemath.lib"]
    built = next((path for path in candidates if path.is_file()), None)
    if built is None:
        looked = ", ".join(str(path) for path in candidates)
        raise SystemExit(f"cargo staticlib not found; looked for {looked}")
    shutil.copy2(built, Path(args.output))


if __name__ == "__main__":
    main()
