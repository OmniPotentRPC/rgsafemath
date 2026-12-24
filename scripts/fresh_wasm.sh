#!/usr/bin/env bash
# Fresh-machine check for the WebAssembly build.
# python3.14, rustc 1.93 or newer, and node must already be installed.
# The script does not download a toolchain.
# scripts/check_pyodide.sh then builds the wheel and runs the wasm surfaces.
# A missing tool in those surfaces exits 1.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT}"
export PATH="${HOME}/.local/bin:${PATH}"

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
python3.14 - 1.93.0 <<'PY'
import subprocess
import sys

want = tuple(int(part) for part in sys.argv[1].split("."))
line = subprocess.check_output(["rustc", "--version"], text=True).split()
got = tuple(int(part) for part in line[1].split(".")[:3])
if got < want:
    sys.exit(f"rustc {line[1]} is older than {sys.argv[1]}")
print(f"rustc {line[1]}")
PY

exec bash scripts/check_pyodide.sh
