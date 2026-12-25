#!/usr/bin/env bash
# Import rgsafemath.webgpu inside Pyodide in Chrome.
# A TypeError or a bit mismatch exits 1.
set -euo pipefail
# shellcheck source=SCRIPTDIR/wasm_common.sh
source "$(dirname "${BASH_SOURCE[0]}")/wasm_common.sh"
ROOT="$(wasm_root)"
wasm_cargo_env
LOG_DIR="${1:-${PYODIDE_WEBGPU_LOG_DIR:-${ROOT}/dist/pyodide-webgpu}}"
mkdir -p "${LOG_DIR}"
LOG="${LOG_DIR}/pyodide-webgpu.txt"

wheel="$(find "${ROOT}/dist" -name 'rgsafemath-*-cp314-cp314-pyemscripten_2026_0_wasm32.whl' -print -quit)"
pyodide_dir="${ROOT}/.pyodide-node/node_modules/pyodide"
if [[ -z "${wheel}" || ! -f "${pyodide_dir}/pyodide.mjs" ]]; then
  printf '%s\n' "pyodide webgpu: wheel or Pyodide is missing" | tee "${LOG}"
  exit 1
fi
if [[ -z "${CHROME:-}" && -x /usr/bin/google-chrome-stable ]]; then
  export CHROME=/usr/bin/google-chrome-stable
fi

set +e
node "${ROOT}/scripts/pyodide_webgpu_chrome.mjs" \
  "${pyodide_dir}" "${wheel}" "${ROOT}/scripts/pyodide_webgpu_probe.py" \
  >"${LOG}" 2>&1
rc=$?
set -e
cat "${LOG}"
if [[ "${rc}" -ne 0 ]]; then
  printf '%s\n' "pyodide webgpu: Python entries failed" >&2
  exit 1
fi
if grep -q 'TypeError' "${LOG}"; then
  printf '%s\n' "pyodide webgpu: TypeError" >&2
  exit 1
fi
grep -q 'sum2 ones 4096 40b0000000000000' "${LOG}"
grep -q 'dot2 ones n=5316 40b4c40000000000' "${LOG}"
grep -q 'dot2 ones n=5318 40b4c60000000000' "${LOG}"
grep -q 'dot2 ones n=40000 40e3880000000000' "${LOG}"
grep -q 'ok   dot2 mixed n=40000 4331c37937e077db' "${LOG}"
grep -q 'ok   dot2 cancel n=40000 4341c37937e07fff' "${LOG}"
grep -q 'ok   dot2 random n=40000 c0503ea436d226fc' "${LOG}"
grep -q 'ok   dot2 random n=40007 c042c16faa0809a0' "${LOG}"
grep -q 'ok   webgpu_repro GpuArray repro_sum ' "${LOG}"
grep -q 'ok   erfcx slice ' "${LOG}"
grep -q 'ok   erfcx_deriv slice ' "${LOG}"
grep -q 'ok   repro_sum tile 4020000000000000' "${LOG}"
grep -q 'ok   webgpu.repro_dot cancel3 3ff0000000000000' "${LOG}"
grep -q 'ok   webgpu_repro.repro_dot cancel3 3ff0000000000000' "${LOG}"
grep -q 'ok   webgpu_repro.repro_sum tile 4020000000000000' "${LOG}"
grep -q 'ok   webgpu.repro_dot wide WideAccumulatorRequired' "${LOG}"
grep -q 'ok   webgpu_repro.repro_dot wide WideAccumulatorRequired' "${LOG}"
grep -q 'ok   sum2 ones n=16777232 ' "${LOG}"
grep -q 'ok   dot2 ones n=1456000 4136378000000000' "${LOG}"
if grep -q 'ok   sum2 ones n=16777232 0000000000000000' "${LOG}"; then
  printf '%s\n' "pyodide webgpu: oversized sum2 returned 0.0" >&2
  exit 1
fi
if grep -q 'ok   dot2 ones n=1456000 0000000000000000' "${LOG}"; then
  printf '%s\n' "pyodide webgpu: long dot2 returned 0.0" >&2
  exit 1
fi
grep -q 'webgpu python failed 0' "${LOG}"
