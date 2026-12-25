#!/usr/bin/env bash
# Blocked Cholesky of the gpridge inverse-distance kernel on the WebAssembly CPU.
# The host binary is the same source, compiled natively. CUDA does not run.
set -euo pipefail
# shellcheck source=SCRIPTDIR/wasm_common.sh
source "$(dirname "${BASH_SOURCE[0]}")/wasm_common.sh"
ROOT="$(wasm_root)"
cd "${ROOT}" || exit 1
LOG="${GPRIDGE_LOG_DIR:-${ROOT}/dist/gpridge-wasm}"
mkdir -p "${LOG}"

wasm_cargo_env

if ! command -v em++ >/dev/null 2>&1 || ! command -v node >/dev/null 2>&1; then
  pyodide_bin="${ROOT}/.venv-pyodide/bin/pyodide"
  if [[ -x "${pyodide_bin}" ]]; then
    emdir="$("${pyodide_bin}" config get emscripten_dir)"
    emdir="${emdir%\"}"
    emdir="${emdir#\"}"
    export PATH="${emdir}:${PATH}"
  fi
fi

for tool in g++ em++ node python3; do
  if ! command -v "${tool}" >/dev/null 2>&1; then
    printf 'missing %s\n' "${tool}" >&2
    exit 1
  fi
done

# Vectorized sums and fused multiply-adds change the factor. Both compilers
# stay on the source order so the digests can be compared bit for bit.
# glibc exp/sin/cos are not used on this path; the benchmark has its own.
host="${LOG}/gpridge_host"
wasm="${LOG}/gpridge.js"
src=(
  integrations/gpridge/bench_gpridge_cholesky.cpp
  integrations/gpridge/rgsafemath_wasm_cuda.cpp
  -x c++ integrations/gpridge/rgsafemath_gpr_training_product.cu
)
common=(-O2 -std=c++17 -ffp-contract=off -DRGSM_WASM_CPU -DRGSM_GPRIDGE_STATIC -I integrations/gpridge)
g++ "${common[@]}" -fno-tree-vectorize "${src[@]}" -o "${host}" -lm
em++ "${common[@]}" -fno-vectorize -fno-slp-vectorize -fexceptions \
  -sDISABLE_EXCEPTION_CATCHING=0 -sALLOW_MEMORY_GROWTH=1 -sEXIT_RUNTIME=1 -sSTACK_SIZE=8388608 \
  "${src[@]}" -o "${wasm}"

# N = 16 * 25 = 400. The panel width is 256, so this size calls the training product.
"${host}" 16 >"${LOG}/host.json" 2>"${LOG}/host.err"
node "${wasm}" 16 >"${LOG}/wasm.json" 2>"${LOG}/wasm.err"

grep -E -q '(^|[[:space:]])calls=1([[:space:]]|$)' "${LOG}/host.err"
grep -E -q '(^|[[:space:]])calls=1([[:space:]]|$)' "${LOG}/wasm.err"

python3 scripts/wasm_checks.py gpridge-match "${LOG}/host.json" "${LOG}/wasm.json"
