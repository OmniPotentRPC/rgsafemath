#!/usr/bin/env python3
"""Helper invoked by Meson custom_target to build librgsafemath via Cargo."""

import argparse
import filecmp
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
    parser.add_argument("--crate-type", choices=["staticlib", "cdylib"], required=True)
    parser.add_argument("--link-arg", help="Argument for the linker of a cdylib.")
    parser.add_argument(
        "--built",
        nargs="+",
        required=True,
        help="Names that Cargo gives the files, in the order of --output.",
    )
    parser.add_argument("--output", nargs="+", required=True)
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

    # Only one crate type: a static library then needs no linker for the target,
    # and link-time optimization reaches the C library.
    cmd = [
        "cargo",
        "rustc",
        "-p",
        "rgsafemath-capi",
        "--lib",
        "--crate-type",
        args.crate_type,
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
    if args.link_arg:
        cmd += ["--", "-C", f"link-arg={args.link_arg}"]

    subprocess.run(cmd, cwd=manifest_dir, check=True)
    cargo_target = os.environ.get("CARGO_BUILD_TARGET", "").strip()
    if cargo_target.endswith(".json"):
        cargo_target = Path(cargo_target).stem
    profile_dir = Path(args.target_dir) / cargo_target / args.profile
    for name, output in zip(args.built, args.output, strict=True):
        built = profile_dir / name
        if not built.is_file():
            raise SystemExit(f"Cargo did not write {built}")
        # An equal file keeps its time, so nothing links again.
        if not (os.path.exists(output) and filecmp.cmp(built, output, shallow=False)):
            shutil.copy2(built, output)


if __name__ == "__main__":
    main()
