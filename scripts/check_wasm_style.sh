#!/usr/bin/env bash
# Ruff, shellcheck, and Prettier for the WebAssembly sources.
# The ruff file list is the WASM Python this work owns. The rest of the tree
# keeps the formatting it already has.
set -euo pipefail
# shellcheck source=SCRIPTDIR/wasm_common.sh
source "$(dirname "${BASH_SOURCE[0]}")/wasm_common.sh"
ROOT="$(wasm_root)"
cd "${ROOT}" || exit 1

python_files=(
  python/rgsafemath/webgpu.py
  python/rgsafemath/webgpu_device.py
  python/rgsafemath/webgpu_repro.py
  python/rgsafemath/webgpu_prog.py
  scripts/pyodide_webgpu_probe.py
  scripts/webgpu_long_dot.py
  scripts/wasm_checks.py
  tests/python/test_wasm_kernels.py
)
shell_files=(
  scripts/wasm_common.sh
  scripts/wasm_extra_probes.sh
  scripts/check_wasm_style.sh
  scripts/fresh_wasm.sh
  scripts/check_pyodide.sh
  scripts/check_pyodide_webgpu.sh
  scripts/check_wasm_abi.sh
  scripts/check_wasm_capnp_jax_torch.sh
  scripts/check_wasm_integrations.sh
  scripts/check_wasm_surfaces.sh
  scripts/build_pyodide_wheel.sh
  scripts/build_browser_threads.sh
  scripts/run_autotune_wasm.sh
  scripts/run_enzyme_wasm.sh
  scripts/run_mlir_wasm.sh
  scripts/bench_gpridge_wasm.sh
)
js_files=(
  python/rgsafemath/webgpu_run.mjs
  scripts/webgpu_chrome.mjs
  scripts/pyodide_webgpu_chrome.mjs
)

if ! command -v ruff >/dev/null 2>&1; then
  if command -v uv >/dev/null 2>&1; then
    uv tool run ruff check "${python_files[@]}"
    uv tool run ruff format --check "${python_files[@]}"
  else
    echo "ruff is not on PATH" >&2
    exit 1
  fi
else
  ruff check "${python_files[@]}"
  ruff format --check "${python_files[@]}"
fi

if ! command -v shellcheck >/dev/null 2>&1; then
  echo "shellcheck is not on PATH" >&2
  exit 1
fi
shellcheck -x "${shell_files[@]}"

if ! command -v npx >/dev/null 2>&1; then
  echo "npx is not on PATH" >&2
  exit 1
fi
npx --yes prettier@3.6.2 --check --print-width 100 --tab-width 2 "${js_files[@]}"
