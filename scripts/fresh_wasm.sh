#!/usr/bin/env bash
# Fresh-machine check for the WebAssembly build.
# python3.14, rustc 1.93 or newer, and node must already be installed.
# The script does not download a toolchain.
# scripts/check_pyodide.sh then builds the wheel and runs the wasm surfaces.
# A missing tool in those surfaces exits 1.
set -euo pipefail
# shellcheck source=SCRIPTDIR/wasm_common.sh
source "$(dirname "${BASH_SOURCE[0]}")/wasm_common.sh"
ROOT="$(wasm_root)"
cd "${ROOT}" || exit 1
wasm_cargo_env

if ! command -v python3.14 >/dev/null 2>&1; then
  echo "python3.14 is not on PATH" >&2
  exit 1
fi
if ! command -v node >/dev/null 2>&1; then
  echo "node is not on PATH" >&2
  exit 1
fi
if ! command -v rustc >/dev/null 2>&1; then
  echo "rustc is not on PATH" >&2
  exit 1
fi
python3.14 scripts/wasm_checks.py rustc-at-least 1.93.0

exec bash scripts/check_pyodide.sh
