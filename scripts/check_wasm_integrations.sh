#!/usr/bin/env bash
# Attempt each integrations/ target on WebAssembly and record the blocker.
# This script exits 0. A recorded blocker is not a claim that the target ran.
set -u

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
LOG_DIR="${PYODIDE_LOG_DIR:-${ROOT}/dist/pyodide-logs}"
mkdir -p "${LOG_DIR}"
LOG="${LOG_DIR}/wasm_integrations.log"
: >"${LOG}"

note() {
  printf '%s\n' "$*" | tee -a "${LOG}"
}

note "integrations probe $(date -u +%Y-%m-%dT%H:%M:%SZ)"

note "autotune: integrations/autotune tunes host ISA and GPU profiles."
if python3 -m py_compile integrations/autotune/emit_profiles.py >>"${LOG}" 2>&1; then
  note "autotune emit_profiles.py parses. BLOCKER: it does not build a WebAssembly kernel."
else
  note "BLOCKER autotune: emit_profiles.py did not parse."
fi

if command -v capnp >/dev/null 2>&1; then
  note "capnp is on PATH. The generated C++ still needs the host capnp runtime, which is not a wasm transport."
  note "BLOCKER capnp: no wasm capnp runtime is linked by this script."
else
  note "BLOCKER capnp: capnp is not on PATH, and integrations/capnp/test_capnp_rgsafemath.cpp includes <capnp/message.h>."
fi

note "BLOCKER enzyme: integrations/enzyme/test_enzyme_ad.cpp calls __enzyme_autodiff. No Enzyme LLVM plugin for wasm32-unknown-emscripten is installed. The header include/rgsafemath_enzyme.h is compiled by tests/c_abi_test.c."

if command -v mlir-opt >/dev/null 2>&1; then
  note "mlir-opt is on PATH."
  if mlir-opt --version >>"${LOG}" 2>&1; then
    note "BLOCKER mlir: integrations/mlir/rgsafemath_kernels.mlir is not lowered or executed for wasm by this toolchain."
  fi
else
  note "BLOCKER mlir: mlir-opt is not on PATH."
fi

note "BLOCKER jax_ffi: integrations/jax_ffi/rgsafemath_jax_ffi.cpp includes xla/ffi/api/ffi.h, which this wasm toolchain does not have."
note "BLOCKER jax_ffi cuda: integrations/jax_ffi/rgsafemath_jax_cuda_ffi.cu is CUDA."
note "BLOCKER torch_stable: integrations/torch_stable/rgsafemath_stable.cpp includes torch/csrc/stable/library.h. Pyodide has no matching libtorch headers."
note "BLOCKER gpu_ozaki: the files under integrations/gpu_ozaki are CUDA, HIP, or host AMX/VNNI sources. A browser cannot load them."
note "BLOCKER gpridge: integrations/gpridge CUDA sources cannot load in a browser."

if [[ -f include/rgsafemath_highway.h ]] && command -v em++ >/dev/null 2>&1; then
  hwy_cflags=""
  if [[ -d /usr/include/hwy ]]; then
    mkdir -p "${LOG_DIR}/hwy-inc"
    ln -sfn /usr/include/hwy "${LOG_DIR}/hwy-inc/hwy"
    hwy_cflags="-I${LOG_DIR}/hwy-inc"
  elif pkg-config --exists libhwy 2>/dev/null; then
    hwy_cflags="$(pkg-config --cflags libhwy)"
  fi
  note "highway compile attempt"
  if em++ -O2 -std=c++17 -ffp-contract=off -Iinclude -Iintegrations/highway ${hwy_cflags} \
      -c integrations/highway/rgsafemath_highway.cc -o "${LOG_DIR}/highway_wasm.o" \
      >>"${LOG}" 2>&1; then
    note "highway: the translation unit compiled to ${LOG_DIR}/highway_wasm.o."
    targets="${LOG_DIR}/hwy_targets.cc"
    if [[ ! -s "${targets}" ]]; then
      curl -fsSL -o "${targets}" \
        "https://raw.githubusercontent.com/google/highway/1.0.7/hwy/targets.cc" \
        >>"${LOG}" 2>&1 || true
    fi
    lib="${ROOT}/target/wasm32-unknown-emscripten/release/librgsafemath.a"
    if [[ -s "${targets}" && -f "${lib}" ]]; then
      if em++ -O2 -std=c++17 -ffp-contract=off -Iinclude -Iintegrations/highway ${hwy_cflags} \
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
      fi
    else
      note "BLOCKER highway: Highway 1.0.7 targets.cc or librgsafemath.a is missing, so the test was not run."
    fi
  else
    note "BLOCKER highway: em++ did not compile integrations/highway/rgsafemath_highway.cc. See this log."
  fi
else
  note "BLOCKER highway: em++ or include/rgsafemath_highway.h is missing."
fi

note "integrations probe finished"
exit 0
