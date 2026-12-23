#!/usr/bin/env bash
# Fresh-machine check for the WebAssembly build.
# This environment must already provide python3.14, rustup, and node.
# The script does not download a toolchain.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT}"
exec bash scripts/check_pyodide.sh
