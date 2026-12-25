#!/usr/bin/env bash
# Ruff, shellcheck, and Prettier for the WebAssembly sources.
# The ruff file list is every Python file this work adds or changes.
# The rest of the tree keeps the formatting it already has.
set -euo pipefail
# shellcheck source=SCRIPTDIR/wasm_common.sh
source "$(dirname "${BASH_SOURCE[0]}")/wasm_common.sh"
ROOT="$(wasm_root)"
cd "${ROOT}" || exit 1

python_files=(
  integrations/autotune/tune_ozaki2_crt.py
  integrations/autotune/tune_simd_eft.py
  integrations/autotune/wasm_runner.py
  python/rgsafemath/axes.py
  python/rgsafemath/jax_ops.py
  python/rgsafemath/torch_autograd.py
  python/rgsafemath/torch_contract.py
  python/rgsafemath/torch_ops.py
  python/rgsafemath/wasm_kernels.py
  python/rgsafemath/wasm_torch.py
  python/rgsafemath/webgpu.py
  python/rgsafemath/webgpu_device.py
  python/rgsafemath/webgpu_repro.py
  python/rgsafemath/webgpu_prog.py
  scripts/enzyme_wasm_sret.py
  scripts/pyodide_entries.py
  scripts/pyodide_webgpu_probe.py
  scripts/wasm_benefit.py
  scripts/wasm_checks.py
  scripts/wasm_verify.py
  scripts/webgpu_long_dot.py
  tests/python/test_dot2_lane_budget.py
  tests/python/test_jax_ops.py
  tests/python/test_rgsafemath.py
  tests/python/test_wasm_gpu.py
  tests/python/test_wasm_kernels.py
)
shell_files=(
  scripts/wasm_common.sh
  scripts/wasm_helpers.sh
  scripts/check_wasm_style.sh
  scripts/fresh_wasm.sh
  scripts/check_wasm_abi.sh
  scripts/wasm_surfaces.sh
  scripts/wasm_webgpu.sh
  scripts/build_pyodide_wheel.sh
  scripts/build_browser_threads.sh
  scripts/run_autotune_wasm.sh
  scripts/run_enzyme_wasm.sh
  scripts/run_mlir_wasm.sh
  scripts/bench_gpridge_wasm.sh
  scripts/install_enzyme_llvm18.sh
  scripts/install_highway_headers.sh
  scripts/install_lfortran_071.sh
)
js_files=(
  python/rgsafemath/webgpu_dispatch.mjs
  python/rgsafemath/webgpu_run.mjs
  scripts/webgpu_chrome.mjs
  scripts/pyodide_webgpu_chrome.mjs
  scripts/pyodide_check.mjs
  scripts/wasm_benefit.mjs
  scripts/wasm_verify.mjs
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
