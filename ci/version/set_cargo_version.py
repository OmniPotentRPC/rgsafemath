#!/usr/bin/env python3
# Copyright (c) rgsafemath developers
"""Set the workspace version: the first pre-bump hook.

Usage: python3 ci/version/set_cargo_version.py X.Y.Z

Writes `[workspace.package].version` and
`[workspace.dependencies].rgsafemath-core.version` in `Cargo.toml`,
`[package].version` in `crates/rgsafemath-python/Cargo.toml`, and
`date-released` in `CITATION.cff`. Both Cargo.toml files are parsed
again with tomllib and must carry the new version exactly.
"""

import datetime
import re
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SEMVER = re.compile(r"^\d+\.\d+\.\d+([+-].+)?$")


def replace_table(text: str, table: str, pattern: str, repl: str, label: str) -> str:
    start = re.search(rf"^\[{table}\]\s*$", text, re.MULTILINE)
    if start is None:
        raise ValueError(f"{label} has no [{table}] table")
    rest = text[start.end() :]
    nxt = re.search(r"^\[", rest, re.MULTILINE)
    stop = start.end() + nxt.start() if nxt else len(text)
    body, count = re.subn(pattern, repl, text[start.end() : stop], count=1, flags=re.MULTILINE)
    if count != 1:
        raise ValueError(f"{label} [{table}] did not match {pattern}")
    return text[: start.end()] + body + text[stop:]


def workspace_text(text: str, version: str) -> str:
    text = replace_table(
        text,
        r"workspace\.package",
        r'^version\s*=\s*"[^"]*"',
        f'version = "{version}"',
        "Cargo.toml",
    )
    return replace_table(
        text,
        r"workspace\.dependencies",
        r'^(rgsafemath-core\s*=\s*\{[^}\n]*\bversion\s*=\s*")[^"]*(")',
        rf"\g<1>{version}\g<2>",
        "Cargo.toml",
    )


def package_text(text: str, version: str, label: str) -> str:
    return replace_table(
        text,
        "package",
        r'^version\s*=\s*"[^"]*"',
        f'version = "{version}"',
        label,
    )


def citation_text(text: str, today: str) -> str:
    updated, count = re.subn(
        r'^(date-released:\s*")[^"]*(")\s*$',
        rf"\g<1>{today}\g<2>",
        text,
        count=1,
        flags=re.MULTILINE,
    )
    if count != 1:
        raise ValueError(f"CITATION.cff has {count} date-released lines, not one")
    return updated


def assert_versions(cargo: str, python_cargo: str, version: str) -> None:
    data = tomllib.loads(cargo)
    if data["workspace"]["package"]["version"] != version:
        raise ValueError("Cargo.toml [workspace.package] did not take the version")
    dep = data["workspace"]["dependencies"]["rgsafemath-core"]
    if not isinstance(dep, dict) or dep.get("version") != version:
        raise ValueError("Cargo.toml rgsafemath-core did not take the version")
    if tomllib.loads(python_cargo)["package"]["version"] != version:
        raise ValueError("crates/rgsafemath-python/Cargo.toml did not take the version")


def main(argv: list[str]) -> int:
    if len(argv) != 1 or SEMVER.fullmatch(argv[0]) is None:
        print("usage: set_cargo_version.py X.Y.Z", file=sys.stderr)
        return 2
    version = argv[0]
    cargo_path = ROOT / "Cargo.toml"
    python_path = ROOT / "crates" / "rgsafemath-python" / "Cargo.toml"
    citation_path = ROOT / "CITATION.cff"
    try:
        cargo = workspace_text(cargo_path.read_text(encoding="utf-8"), version)
        python_cargo = package_text(python_path.read_text(encoding="utf-8"), version, python_path.as_posix())
        citation = citation_text(citation_path.read_text(encoding="utf-8"), datetime.date.today().isoformat())
        assert_versions(cargo, python_cargo, version)
    except (OSError, ValueError, tomllib.TOMLDecodeError, KeyError) as exc:
        print(str(exc), file=sys.stderr)
        return 1
    cargo_path.write_text(cargo, encoding="utf-8")
    python_path.write_text(python_cargo, encoding="utf-8")
    citation_path.write_text(citation, encoding="utf-8")
    try:
        assert_versions(
            cargo_path.read_text(encoding="utf-8"),
            python_path.read_text(encoding="utf-8"),
            version,
        )
    except (OSError, ValueError, tomllib.TOMLDecodeError, KeyError) as exc:
        print(str(exc), file=sys.stderr)
        return 1
    print(f"Cargo.toml and crates/rgsafemath-python/Cargo.toml version {version}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
