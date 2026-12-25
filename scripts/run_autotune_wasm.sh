#!/usr/bin/env bash
# Run the CPU autotune correctness gates on wasm32 kernels.
# The CUDA tuner is refused: it is not a WebAssembly object.
set -euo pipefail
# shellcheck source=SCRIPTDIR/wasm_common.sh
source "$(dirname "${BASH_SOURCE[0]}")/wasm_common.sh"
ROOT="$(wasm_root)"
cd "${ROOT}" || exit 1
wasm_cargo_env
LOG="${AUTOTUNE_LOG_DIR:-${ROOT}/dist/autotune-wasm}"
mkdir -p "${LOG}"

if ! command -v em++ >/dev/null 2>&1; then
  printf '%s\n' "missing em++" >&2
  exit 1
fi
if ! command -v node >/dev/null 2>&1; then
  printf '%s\n' "missing node" >&2
  exit 1
fi

PY="${AUTOTUNE_PYTHON:-}"
if [[ -z "${PY}" ]]; then
  if [[ -x "${ROOT}/.venv-native/bin/python" ]]; then
    PY="${ROOT}/.venv-native/bin/python"
  else
    PY="$(command -v python3)"
  fi
fi
if ! "${PY}" -c 'import numpy' >/dev/null 2>&1; then
  printf '%s\n' "numpy is not installed for ${PY}" >&2
  exit 1
fi

printf '%s\n' "CUDA autotune refused: nvcc device code is not a wasm32 object" | tee "${LOG}/cuda-refused.txt"

"${PY}" integrations/autotune/tune_simd_eft.py --wasm --smoke | tee "${LOG}/simd-smoke.txt"
"${PY}" integrations/autotune/tune_ozaki2_crt.py --wasm --backend cpu --smoke | tee "${LOG}/ozaki-smoke.txt"
grep -q 'smoke_ok' "${LOG}/simd-smoke.txt"
grep -q 'smoke_ok' "${LOG}/ozaki-smoke.txt"
