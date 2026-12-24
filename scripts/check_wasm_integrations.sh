#!/usr/bin/env bash
# Attempt each integrations/ target on WebAssembly and record the blocker.
# A recorded blocker is not a claim that the target ran.
# A Python file that does not parse exits 1. A Highway failure exits 1.
set -euo pipefail
# shellcheck source=SCRIPTDIR/wasm_common.sh
source "$(dirname "${BASH_SOURCE[0]}")/wasm_common.sh"
ROOT="$(wasm_root)"
cd "${ROOT}" || exit 1
wasm_cargo_env
LOG_DIR="${PYODIDE_LOG_DIR:-${ROOT}/dist/pyodide-logs}"
mkdir -p "${LOG_DIR}"
LOG="${LOG_DIR}/wasm_integrations.log"
: >"${LOG}"

note() {
  printf '%s\n' "$*" | tee -a "${LOG}"
}

note "integrations probe $(date -u +%Y-%m-%dT%H:%M:%SZ)"

note "autotune execution is scripts/run_autotune_wasm.sh."
if python3 -m py_compile integrations/autotune/emit_profiles.py >>"${LOG}" 2>&1; then
  note "autotune emit_profiles.py parses."
else
  note "BLOCKER autotune: emit_profiles.py did not parse."
  exit 1
fi

note "enzyme execution is scripts/run_enzyme_wasm.sh."

note "mlir execution is scripts/run_mlir_wasm.sh."

note "BLOCKER jax_ffi cuda: integrations/jax_ffi/rgsafemath_jax_cuda_ffi.cu is CUDA device code."
note "BLOCKER gpu_ozaki: the files under integrations/gpu_ozaki are CUDA, HIP, or host AMX/VNNI sources. A browser cannot load them."

# shellcheck disable=SC1091
source "${ROOT}/scripts/wasm_extra_probes.sh"
rgs_probe_integration_headers "${LOG_DIR}" \
  "${ROOT}/target/wasm32-unknown-emscripten/release/librgsafemath.a"

if [[ -f include/rgsafemath_highway.h ]] && command -v em++ >/dev/null 2>&1; then
  hwy_args=()
  hwy_root=""
  if hwy_root="$(bash "${ROOT}/scripts/install_highway_headers.sh")"; then
    mkdir -p "${LOG_DIR}/hwy-inc"
    ln -sfn "${hwy_root}/hwy" "${LOG_DIR}/hwy-inc/hwy"
    hwy_args=(-I"${LOG_DIR}/hwy-inc")
    note "highway headers ${hwy_root}"
  else
    note "BLOCKER highway: headers were not installed"
    exit 1
  fi
  note "highway compile attempt"
  if em++ -O2 -std=c++17 -ffp-contract=off -Iinclude -Iintegrations/highway "${hwy_args[@]}" \
      -c integrations/highway/rgsafemath_highway.cc -o "${LOG_DIR}/highway_wasm.o" \
      >>"${LOG}" 2>&1; then
    note "highway: the translation unit compiled to ${LOG_DIR}/highway_wasm.o."
    targets="${LOG_DIR}/hwy_targets.cc"
    if [[ ! -s "${targets}" && -n "${hwy_root}" && -f "${hwy_root}/hwy/targets.cc" ]]; then
      cp "${hwy_root}/hwy/targets.cc" "${targets}"
    fi
    if [[ ! -s "${targets}" ]]; then
      curl -fsSL -o "${targets}" \
        "https://raw.githubusercontent.com/google/highway/1.0.7/hwy/targets.cc" \
        >>"${LOG}" 2>&1 || true
    fi
    lib="${ROOT}/target/wasm32-unknown-emscripten/release/librgsafemath.a"
    if [[ -s "${targets}" && -f "${lib}" ]]; then
      if em++ -O2 -std=c++17 -ffp-contract=off -Iinclude -Iintegrations/highway "${hwy_args[@]}" \
          -sALLOW_MEMORY_GROWTH=1 -sEXIT_RUNTIME=1 -sSTACK_SIZE=8388608 \
          integrations/highway/rgsafemath_highway.cc \
          integrations/highway/test_highway_rgsafemath.cc \
          "${targets}" "${lib}" \
          -o "${LOG_DIR}/highway_wasm.js" >>"${LOG}" 2>&1; then
        if node "${LOG_DIR}/highway_wasm.js" | tee -a "${LOG}"; then
          note "highway: test_highway_rgsafemath ran on wasm32-unknown-emscripten."
        else
          note "highway test ran and reported mismatches. This is a failure, not a missing toolchain."
          exit 1
        fi
      else
        note "BLOCKER highway: the test did not link. libhwy on this host is not a wasm library. See this log."
        exit 1
      fi
    else
      note "BLOCKER highway: Highway 1.0.7 targets.cc or librgsafemath.a is missing, so the test was not run."
      exit 1
    fi
  else
    note "BLOCKER highway: em++ did not compile integrations/highway/rgsafemath_highway.cc. See this log."
    exit 1
  fi
else
  note "BLOCKER highway: em++ or include/rgsafemath_highway.h is missing."
  exit 1
fi

note "integrations probe finished"
exit 0
