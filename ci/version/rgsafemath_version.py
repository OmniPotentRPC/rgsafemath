# Copyright (c) rgsafemath developers
"""The release version that cogapp copies into the metadata files.

`Cargo.toml` `[workspace.package].version` is the one source. The first
pre-bump hook (`ci/version/set_cargo_version.py`) writes it.
"""

import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

VERSION = tomllib.loads((ROOT / "Cargo.toml").read_text(encoding="utf-8"))["workspace"]["package"]["version"]
_BASE = VERSION.split("+", 1)[0].split("-", 1)[0]
MAJOR_S, MINOR_S, PATCH_S = _BASE.split(".")
MAJOR = int(MAJOR_S)
MINOR = int(MINOR_S)
PATCH = int(PATCH_S)
MAJOR_MINOR = f"{MAJOR}.{MINOR}"
