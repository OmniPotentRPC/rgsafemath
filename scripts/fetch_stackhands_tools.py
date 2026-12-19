#!/usr/bin/env python3
"""Materialize pinned stackhands static binaries with SHA-256 verification.

Matches stackhands/easybuild-workflow-template hardening:
- validates tool names and 64-hex SHA-256 pins;
- rejects archive path traversal, symlinks, and hardlinks;
- installs binaries atomically via O_CREAT | O_EXCL | O_NOFOLLOW + fsync;
- records per-binary installed SHA-256 digests in the stamp file.
"""

from __future__ import annotations

from hashlib import file_digest
import os
import platform
import re
import secrets
import shutil
import subprocess
import sys
import tarfile
import tempfile
import urllib.request
from pathlib import Path, PurePosixPath

import yaml

_TOOL_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._+-]*$")
_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")


def _validate_tool_name(name: str) -> str:
    if not isinstance(name, str) or name != Path(name).name or not _TOOL_NAME_RE.fullmatch(name):
        raise RuntimeError(f"Invalid tool name in pins manifest: {name!r}")
    return name


def _atomic_install_bytes(dest: Path, data: bytes, mode: int = 0o755) -> str:
    tmp_path = dest.parent / f".{dest.name}.new.{secrets.token_hex(8)}"
    fd = os.open(tmp_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, mode)
    try:
        view = memoryview(data)
        written = 0
        while written < len(view):
            written += os.write(fd, view[written:])
        os.fsync(fd)
    except BaseException:
        os.close(fd)
        try:
            os.unlink(tmp_path)
        except OSError:
            pass
        raise
    os.close(fd)
    try:
        os.replace(tmp_path, dest)
    except BaseException:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass
        raise
    with dest.open("rb") as fh:
        return file_digest(fh, "sha256").hexdigest()


def _extract_pinned_binary_from_tar(archive: Path, tool_name: str) -> bytes:
    matches = []
    with tarfile.open(archive, "r:*") as tar:
        for member in tar.getmembers():
            raw = member.name.replace("\\", "/")
            parts = PurePosixPath(raw).parts
            if not parts or parts[0] == "/" or ".." in parts:
                raise RuntimeError(f"{archive.name}: unsafe archive member path {member.name!r}")
            if member.issym() or member.islnk():
                raise RuntimeError(f"{archive.name}: disallowed link member {member.name!r}")
            if parts[-1] == tool_name:
                if not member.isreg():
                    raise RuntimeError(f"{archive.name}: member {member.name!r} is not a regular file")
                matches.append(member)
        if len(matches) != 1:
            raise RuntimeError(
                f"{archive.name}: expected 1 regular member named {tool_name!r}, found {len(matches)}"
            )
        stream = tar.extractfile(matches[0])
        if stream is None:
            raise RuntimeError(f"{archive.name}: could not read member {matches[0].name!r}")
        return stream.read()


def main() -> int:
    if len(sys.argv) != 4:
        sys.stderr.write(
            "usage: fetch_stackhands_tools.py <pins.yaml> <tools_dir> <stamp_file>\n"
        )
        return 2

    pins_path = Path(sys.argv[1]).resolve()
    tools_dir = Path(sys.argv[2]).resolve()
    stamp_path = Path(sys.argv[3]).resolve()

    pins = yaml.safe_load(pins_path.read_text(encoding="utf-8"))
    arch = platform.machine()
    tools_dir.mkdir(parents=True, exist_ok=True)
    os.chmod(tools_dir, 0o700)
    installed: dict[str, str] = {}

    for pin in pins["tools"]:
        if pin["arch"] != arch:
            continue
        tool_name = _validate_tool_name(pin["tool"])
        if tool_name in installed:
            raise RuntimeError(f"Duplicate manifest entry for {tool_name} ({arch})")
        expected_sha = str(pin["sha256"])
        if not _HEX64_RE.fullmatch(expected_sha):
            raise RuntimeError(f"Invalid SHA-256 for {tool_name}: {expected_sha!r}")
        url = f"{pins['base']}/{pin['asset']}"
        with tempfile.TemporaryDirectory() as tmp:
            asset_name = Path(pin["asset"]).name
            dl_file = Path(tmp) / asset_name
            with urllib.request.urlopen(url) as got, open(dl_file, "wb") as out:
                shutil.copyfileobj(got, out)
            with open(dl_file, "rb") as fh:
                digest = file_digest(fh, "sha256").hexdigest()
            if digest != expected_sha:
                raise RuntimeError(f"{url}: SHA-256 {digest}, expected {expected_sha}")
            if asset_name.endswith(".tar.xz"):
                payload = _extract_pinned_binary_from_tar(dl_file, tool_name)
            else:
                payload = dl_file.read_bytes()
            installed_sha = _atomic_install_bytes(tools_dir / tool_name, payload, mode=0o755)
            if not asset_name.endswith(".tar.xz") and installed_sha != expected_sha:
                raise RuntimeError(
                    f"{tool_name}: installed SHA-256 {installed_sha} != expected {expected_sha}"
                )
            installed[tool_name] = installed_sha

    if not installed:
        raise RuntimeError(f"{pins_path} pins no tool for {arch}")

    for name in sorted(installed):
        ran = subprocess.run(
            [str(tools_dir / name), "--version"],
            capture_output=True,
            text=True,
            check=False,
        )
        line = (ran.stdout.strip().splitlines() or [""])[0]
        print(line if line.startswith(f"{name} ") else f"{name} {line}".rstrip())
    print(f"stackhands tools: {tools_dir}")
    stamp_bytes = "".join(f"{name} {installed[name]}\n" for name in sorted(installed)).encode()
    _atomic_install_bytes(stamp_path, stamp_bytes, mode=0o600)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
