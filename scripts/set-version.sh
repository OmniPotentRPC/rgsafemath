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
import json
import re
import sys
from pathlib import Path

version = sys.argv[1]
updated: list[str] = []

def update_cargo_toml(path: Path) -> None:
    text = path.read_text(encoding="utf-8")
    section = None
    out_lines: list[str] = []
    changed = False
    for line in text.splitlines(keepends=True):
        stripped = line.strip()
        if stripped.startswith("[") and stripped.endswith("]"):
            section = stripped
        if section in ("[package]", "[workspace.package]") and not changed:
            new_line, count = re.subn(
                r'^(\s*version\s*=\s*")[^"]+(")',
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

cargo_toml = Path("Cargo.toml")
if cargo_toml.is_file():
    update_cargo_toml(cargo_toml)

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
