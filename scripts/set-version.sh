#!/usr/bin/env bash
# Canonical TurtleTech Rust version bumper for Cocogitto pre_bump_hooks.
# Updates [package] / [workspace.package] version in Cargo.toml (and optional
# companion package.json / server.json if present).
set -euo pipefail

if [ "$#" -ne 1 ]; then
  echo "Usage: $0 <semver-version>" >&2
  exit 1
fi

VERSION="${1#v}"
if ! [[ "$VERSION" =~ ^[0-9]+\.[0-9]+\.[0-9]+(-[0-9A-Za-z.-]+)?(\+[0-9A-Za-z.-]+)?$ ]]; then
  echo "Error: invalid semver version: $VERSION" >&2
  exit 1
fi

python3 - "$VERSION" <<'PY'
import datetime
import json
import re
import sys
from pathlib import Path

version = sys.argv[1]
base = version.split("-", 1)[0].split("+", 1)[0]
major, minor, patch = (int(x) for x in base.split("."))
today = datetime.date.today().isoformat()
updated: list[str] = []

def replace_regex(path: Path, patterns: list[tuple[str, str]]) -> None:
    if not path.is_file():
        return
    orig = path.read_text(encoding="utf-8")
    text = orig
    for pat, repl in patterns:
        text = re.sub(pat, repl, text, flags=re.M)
    if text != orig:
        path.write_text(text, encoding="utf-8")
        updated.append(str(path))

def update_cargo_toml(path: Path) -> None:
    text = path.read_text(encoding="utf-8")
    section = None
    out_lines: list[str] = []
    changed = False
    for line in text.splitlines(keepends=True):
        stripped = line.strip()
        if stripped.startswith("[") and stripped.endswith("]"):
            section = stripped
        if section in ("[package]", "[workspace.package]") and re.match(r'^\s*version\s*=\s*"', line):
            new_line, count = re.subn(
                r'^(\s*version\s*=\s*")[^"]+(")',
                rf'\g<1>{version}\g<2>',
                line,
                count=1,
            )
            if count:
                line = new_line
                changed = True
        elif section == "[workspace.dependencies]" and "rgsafemath-core" in line:
            new_line, count = re.subn(
                r'(version\s*=\s*")[^"]+(")',
                rf'\g<1>{version}\g<2>',
                line,
                count=1,
            )
            if count:
                line = new_line
                changed = True
        out_lines.append(line)
    if changed:
        path.write_text("".join(out_lines), encoding="utf-8")
        updated.append(str(path))

for cargo_rel in ("Cargo.toml", "crates/rgsafemath-python/Cargo.toml"):
    cp = Path(cargo_rel)
    if cp.is_file():
        update_cargo_toml(cp)

replace_regex(
    Path("include/rgsafemath_version.h"),
    [
        (r'^#define RGSAFEMATH_VERSION_MAJOR \d+$', f'#define RGSAFEMATH_VERSION_MAJOR {major}'),
        (r'^#define RGSAFEMATH_VERSION_MINOR \d+$', f'#define RGSAFEMATH_VERSION_MINOR {minor}'),
        (r'^#define RGSAFEMATH_VERSION_PATCH \d+$', f'#define RGSAFEMATH_VERSION_PATCH {patch}'),
        (r'^#define RGSAFEMATH_VERSION_STRING "[^"]+"$', f'#define RGSAFEMATH_VERSION_STRING "{version}"'),
    ],
)
replace_regex(
    Path("crates/rgsafemath-capi/src/lib.rs"),
    [
        (
            r'(pub extern "C" fn rgsafemath_abi_version\(\) -> RgsafemathVersion \{\s*RgsafemathVersion \{\s*major: )\d+(,\s*minor: )\d+(,\s*patch: )\d+(,\s*\}\s*\})',
            rf'\g<1>{major}\g<2>{minor}\g<3>{patch}\g<4>',
        ),
    ],
)
replace_regex(
    Path("meson.build"),
    [(r"^(\s*version:\s*')[^']+(')", rf"\g<1>{version}\g<2>")],
)
replace_regex(
    Path("fortran/fpm.toml"),
    [(r'^(version\s*=\s*")[^"]+(")', rf'\g<1>{version}\g<2>')],
)
replace_regex(
    Path("pyproject.toml"),
    [(r'^(version\s*=\s*")[^"]+(")', rf'\g<1>{version}\g<2>')],
)
replace_regex(
    Path("CITATION.cff"),
    [
        (r'^(version:\s*")[^"]+(")', rf'\g<1>{version}\g<2>'),
        (r'^(date-released:\s*")[^"]+(")', rf'\g<1>{today}\g<2>'),
    ],
)

for json_rel in ("package.json", "npm/package.json", "server.json"):
    jp = Path(json_rel)
    if jp.is_file():
        data = json.loads(jp.read_text(encoding="utf-8"))
        if "version" in data:
            data["version"] = version
            jp.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
            updated.append(str(jp))

if not updated:
    print("Warning: no versioned manifest found to update.", file=sys.stderr)
else:
    print(f"Updated version to {version} in: {', '.join(updated)}")
PY

if [ -f Cargo.lock ] && command -v cargo >/dev/null 2>&1; then
  cargo generate-lockfile --offline >/dev/null 2>&1 || cargo generate-lockfile
fi
