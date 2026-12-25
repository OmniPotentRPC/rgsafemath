#!/usr/bin/env python3
# Copyright (c) rgsafemath developers
"""Write the release version into files cogapp cannot own.

CodeMeta JSON-LD and Zenodo refuse unknown keys, JSON has no comments,
FORD and the two Cargo.lock files are rewritten by their own tools, and
the Python crate manifest is outside the cogapp file list. The version comes from
rgsafemath_version.py. Each file changes only on its version lines.
`--check` fails when any file differs. `--skip-org` leaves
`docs/orgmode/*` unread so another edit can own those files.
"""

import json
import re
import sys
import tomllib
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rgsafemath_version as v  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]

JSON_VERSION = re.compile(r'^(  "version": )"[^"]*"', re.MULTILINE)
FORD_VERSION = re.compile(r"^version: \d+\.\d+\.\d+(?:[+-][^\s]+)?\s*$", re.MULTILINE)
LOCK_VERSION = re.compile(
    r'(\[\[package\]\]\nname = "rgsafemath-(?:core|capi|python)"\nversion = )"[^"]*"\n(?!source)'
)
ORG_SPAN = re.compile(r"<span>v\d+\.\d+\.\d+(?:[+-][^<\s]+)?</span>")
ORG_DEP = re.compile(r'rgsafemath-core = "\d+\.\d+"')
ORG_DEP_TABLE = re.compile(r'rgsafemath-core = \{ version = "\d+\.\d+"')
LOCK_CRATES = {
    "Cargo.lock": ("rgsafemath-capi", "rgsafemath-core"),
    "crates/rgsafemath-python/Cargo.lock": ("rgsafemath-core", "rgsafemath-python"),
}


def check_workspace_dep_version() -> None:
    data = tomllib.loads((ROOT / "Cargo.toml").read_text(encoding="utf-8"))
    dep = data["workspace"]["dependencies"]["rgsafemath-core"]
    got = dep["version"] if isinstance(dep, dict) else dep
    if got != v.VERSION:
        raise ValueError(
            f"Cargo.toml [workspace.dependencies].rgsafemath-core.version is {got}, expected {v.VERSION}"
        )


def replace_table(text: str, table: str, pattern: str, repl: str, label: str) -> str:
    start = re.search(rf"^\[{table}\]\s*$", text, re.MULTILINE)
    if start is None:
        raise ValueError(f"{label} has no [{table}] table")
    rest = text[start.end() :]
    nxt = re.search(r"^\[", rest, re.MULTILINE)
    stop = start.end() + nxt.start() if nxt else len(text)
    body, count = re.subn(pattern, repl, text[start.end() : stop], count=1, flags=re.MULTILINE)
    if count != 1:
        raise ValueError(f"{label} [{table}] has {count} version lines, not one")
    return text[: start.end()] + body + text[stop:]


def json_text(text: str, name: str) -> str:
    updated, count = JSON_VERSION.subn(rf'\1"{v.VERSION}"', text)
    if count != 1:
        raise ValueError(f"{name} has {count} top-level version lines, not one")
    if json.loads(updated)["version"] != v.VERSION:
        raise ValueError(f"{name} did not take the version")
    return updated


def ford_text(text: str, name: str) -> str:
    updated, count = FORD_VERSION.subn(f"version: {v.VERSION}", text)
    if count != 1:
        raise ValueError(f"{name} has {count} version lines, not one")
    return updated


def lock_text(text: str, name: str) -> str:
    crates = LOCK_CRATES[name]
    updated, count = LOCK_VERSION.subn(rf'\1"{v.VERSION}"\n', text)
    if count != len(crates):
        raise ValueError(f"{name} has {count} of the local packages {', '.join(crates)}")
    local = [
        pkg
        for pkg in tomllib.loads(updated)["package"]
        if pkg["name"].startswith("rgsafemath-") and "source" not in pkg
    ]
    got = sorted((pkg["name"], pkg["version"]) for pkg in local)
    expect = [(crate, v.VERSION) for crate in crates]
    if got != expect:
        raise ValueError(f"{name} did not take the version")
    return updated


def python_cargo_text(text: str, name: str) -> str:
    updated = replace_table(text, "package", r'^version\s*=\s*"[^"]*"', f'version = "{v.VERSION}"', name)
    if tomllib.loads(updated)["package"]["version"] != v.VERSION:
        raise ValueError(f"{name} did not take the version")
    return updated


def index_org_text(text: str, name: str) -> str:
    updated, count = ORG_SPAN.subn(f"<span>v{v.VERSION}</span>", text)
    if count != 1:
        raise ValueError(f"{name} has {count} version spans, not one")
    return updated


def rust_org_text(text: str, name: str) -> str:
    updated, plain = ORG_DEP.subn(f'rgsafemath-core = "{v.MAJOR_MINOR}"', text)
    updated, table = ORG_DEP_TABLE.subn(f'rgsafemath-core = {{ version = "{v.MAJOR_MINOR}"', updated)
    if plain != 1 or table != 1:
        raise ValueError(f"{name} has {plain} plain and {table} table dependency versions, not one each")
    return updated


FILES = {
    "codemeta.json": json_text,
    ".zenodo.json": json_text,
    "docs/ford.md": ford_text,
    "Cargo.lock": lock_text,
    "crates/rgsafemath-python/Cargo.lock": lock_text,
    "crates/rgsafemath-python/Cargo.toml": python_cargo_text,
}

ORG_FILES = {
    "docs/orgmode/index.org": index_org_text,
    "docs/orgmode/tutorials/getting_started_rust.org": rust_org_text,
}

RST_CHECK_FILES = {
    "docs/source/index.rst": index_org_text,
    "docs/source/tutorials/getting_started_rust.rst": rust_org_text,
}


def main(argv: list[str]) -> int:
    flags = set(argv)
    if len(argv) != len(flags) or not flags <= {"--check", "--skip-org"}:
        print("usage: sync_versions.py [--check] [--skip-org]", file=sys.stderr)
        return 2
    selected = dict(FILES)
    if "--skip-org" not in flags:
        selected.update(ORG_FILES)
        # The exported reST is written here too.
        # A version bump without emacs still updates that copy.
        selected.update(RST_CHECK_FILES)
    stale: list[str] = []
    try:
        check_workspace_dep_version()
        rendered = {name: render((ROOT / name).read_text(encoding="utf-8"), name) for name, render in selected.items()}
    except (OSError, ValueError, json.JSONDecodeError, tomllib.TOMLDecodeError) as exc:
        print(str(exc), file=sys.stderr)
        return 1
    for name, text in rendered.items():
        path = ROOT / name
        current = path.read_text(encoding="utf-8")
        if current == text:
            continue
        if "--check" in flags:
            stale.append(name)
        else:
            path.write_text(text, encoding="utf-8")
            print(f"wrote {name}")
    if stale:
        print(
            f"the version differs from Cargo.toml ({v.VERSION}) in " + ", ".join(stale),
            file=sys.stderr,
        )
        return 1
    if "--check" in flags:
        print(f"{', '.join(selected)} carry {v.VERSION}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
