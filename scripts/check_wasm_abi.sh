#!/usr/bin/env bash
# C, C++, Fortran, MPI, and UCX on wasm32-unknown-emscripten.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

if [[ -f /usr/local/cargo/env ]]; then
  # shellcheck disable=SC1091
  source /usr/local/cargo/env
fi
if [[ -f "${HOME}/.cargo/env" ]]; then
  # shellcheck disable=SC1091
  source "${HOME}/.cargo/env"
fi
export PATH="${HOME}/.local/bin:${PATH}"

LOG_DIR="${PYODIDE_LOG_DIR:-${ROOT}/dist/pyodide-logs}"
mkdir -p "${LOG_DIR}"

if ! command -v emcc >/dev/null 2>&1; then
  pyodide_bin="${ROOT}/.venv-pyodide/bin/pyodide"
  if [[ ! -x "${pyodide_bin}" ]]; then
    echo "emcc is not on PATH and ${pyodide_bin} is missing" >&2
    exit 1
  fi
  emdir="$("${pyodide_bin}" config get emscripten_dir)"
  emdir="${emdir%\"}"
  emdir="${emdir#\"}"
  export PATH="${emdir}:${PATH}"
fi
command -v emcc
emcc -dumpversion | tee "${LOG_DIR}/wasm_abi_emcc.log"

SIMD_FLAGS="-C target-feature=+simd128"
CARGO_TARGET_WASM32_UNKNOWN_EMSCRIPTEN_RUSTFLAGS="${SIMD_FLAGS}" \
  cargo build --locked --release -p rgsafemath-capi \
  --target wasm32-unknown-emscripten --no-default-features \
  | tee "${LOG_DIR}/wasm_capi.log"
LIB="${ROOT}/target/wasm32-unknown-emscripten/release/librgsafemath.a"
if [[ ! -f "${LIB}" ]]; then
  echo "missing ${LIB}" >&2
  exit 1
fi

COMMON=(-O2 -Wall -Wextra -Werror -sALLOW_MEMORY_GROWTH=1 -sEXIT_RUNTIME=1 -sSTACK_SIZE=8388608)
emcc "${COMMON[@]}" -std=c11 -Iinclude \
  tests/c_abi_test.c "${LIB}" \
  -o "${LOG_DIR}/c_abi_wasm.js"
node "${LOG_DIR}/c_abi_wasm.js" | tee "${LOG_DIR}/c_abi_wasm.txt"

em++ "${COMMON[@]}" -std=c++20 -fexceptions -sDISABLE_EXCEPTION_CATCHING=0 -Iinclude \
  tests/cpp_api_test.cpp "${LIB}" \
  -o "${LOG_DIR}/cpp_api_wasm.js"
node "${LOG_DIR}/cpp_api_wasm.js" | tee "${LOG_DIR}/cpp_api_wasm.txt"

emcc "${COMMON[@]}" -std=c11 -Iinclude -Iwasm/mpi -Iwasm/ucx \
  tests/wasm_collectives.c wasm/mpi/mpi_wasm.c wasm/ucx/ucp_wasm.c "${LIB}" \
  -o "${LOG_DIR}/collectives_wasm.js"
RGSAFEMATH_WASM_RANKS=1 node "${LOG_DIR}/collectives_wasm.js" | tee "${LOG_DIR}/collectives_rank1.txt"

link_rank4() {
  local lib="$1"
  emcc -O2 -pthread -std=c11 -Wall -Wextra -Wno-pthreads-mem-growth -Iinclude -Iwasm/mpi -Iwasm/ucx \
    -sALLOW_MEMORY_GROWTH=1 -sEXIT_RUNTIME=1 -sSTACK_SIZE=8388608 \
    -sPROXY_TO_PTHREAD -sPTHREAD_POOL_SIZE=8 \
    tests/wasm_collectives.c wasm/mpi/mpi_wasm.c wasm/ucx/ucp_wasm.c "${lib}" \
    -o "${LOG_DIR}/collectives_rank4.js"
}

rank4_ok=0
if link_rank4 "${LIB}" >"${LOG_DIR}/collectives_rank4_link.txt" 2>&1; then
  if node "${LOG_DIR}/collectives_rank4.js" 4 | tee "${LOG_DIR}/collectives_rank4.txt"; then
    rank4_ok=1
  fi
fi
if [[ "${rank4_ok}" -ne 1 ]]; then
  echo "rebuilding the static library with atomics via -Z build-std" | tee "${LOG_DIR}/collectives_rank4_atomic.txt"
  if ! rustc +nightly --version >/dev/null 2>&1; then
    rustup toolchain install nightly --target wasm32-unknown-emscripten --component rust-src \
      >>"${LOG_DIR}/collectives_rank4_atomic.txt" 2>&1 || true
  fi
  ATOMIC_DIR="${ROOT}/target/wasm-atomic-nightly"
  CARGO_TARGET_WASM32_UNKNOWN_EMSCRIPTEN_RUSTFLAGS="-C panic=abort -C target-feature=+simd128,+atomics,+bulk-memory,+mutable-globals" \
    cargo +nightly build -Z build-std=std,panic_abort --locked --release -p rgsafemath-capi \
    --target wasm32-unknown-emscripten --no-default-features \
    --target-dir "${ATOMIC_DIR}" \
    >>"${LOG_DIR}/collectives_rank4_atomic.txt" 2>&1 || true
  ATOMIC_LIB="${ATOMIC_DIR}/wasm32-unknown-emscripten/release/librgsafemath.a"
  if [[ -f "${ATOMIC_LIB}" ]] && link_rank4 "${ATOMIC_LIB}" >>"${LOG_DIR}/collectives_rank4_atomic.txt" 2>&1; then
    if node "${LOG_DIR}/collectives_rank4.js" 4 | tee -a "${LOG_DIR}/collectives_rank4.txt"; then
      rank4_ok=1
    fi
  fi
fi
if [[ "${rank4_ok}" -ne 1 ]]; then
  echo "BLOCKER mpi-ucx ranks>1: emcc -pthread did not produce a running module. See ${LOG_DIR}/collectives_rank4_link.txt and collectives_rank4_atomic.txt" | tee "${LOG_DIR}/collectives_rank4_blocker.txt"
  exit 1
fi

if command -v gcc >/dev/null 2>&1; then
  cargo build --locked --release -p rgsafemath-capi | tee "${LOG_DIR}/native_capi.log"
  gcc -O2 -std=c11 -Wall -Wextra -Werror -pthread \
    -Iinclude -Iwasm/mpi -Iwasm/ucx \
    tests/wasm_collectives.c wasm/mpi/mpi_wasm.c wasm/ucx/ucp_wasm.c \
    "${ROOT}/target/release/librgsafemath.a" -lm -ldl -lpthread \
    -o "${LOG_DIR}/collectives_host"
  RGSAFEMATH_WASM_RANKS=1 "${LOG_DIR}/collectives_host" | tee "${LOG_DIR}/collectives_host_rank1.txt"
  RGSAFEMATH_WASM_RANKS=4 "${LOG_DIR}/collectives_host" | tee "${LOG_DIR}/collectives_host_rank4.txt"
fi

{
  echo "fortran probe"
  compiler=""
  for candidate in flang-new flang lfortran; do
    if command -v "${candidate}" >/dev/null 2>&1; then
      compiler="${candidate}"
      break
    fi
  done
  if [[ -z "${compiler}" ]]; then
    echo "BLOCKER fortran: no flang-new, flang, or lfortran on PATH."
    echo "gfortran is a host compiler and cannot target wasm32-unknown-emscripten."
    if command -v gfortran >/dev/null 2>&1; then
      gfortran --version | head -n 1
    fi
  else
    echo "fortran compiler ${compiler}"
    set +e
    "${compiler}" --target=wasm32-unknown-emscripten -c fortran/src/rgsafemath_ffi.f90 \
      -o "${LOG_DIR}/rgsafemath_ffi_wasm.o" >"${LOG_DIR}/fortran_wasm.log" 2>&1
    rc=$?
    set -e
    if [[ "${rc}" -ne 0 ]]; then
      if grep -E -i "unknown target|unsupported|cannot find|unable to find|error: unknown|not yet implemented|target not implemented|No available targets|LCompilersException|Unhandled exception" "${LOG_DIR}/fortran_wasm.log"; then
        echo "BLOCKER fortran: ${compiler} does not support wasm32-unknown-emscripten."
        tail -n 30 "${LOG_DIR}/fortran_wasm.log"
      else
        echo "fortran compiler ${compiler} failed while claiming the target" >&2
        tail -n 40 "${LOG_DIR}/fortran_wasm.log" >&2
        exit 1
      fi
    else
      echo "compiled ${LOG_DIR}/rgsafemath_ffi_wasm.o"
      echo "BLOCKER fortran: the object is not a runnable test. The Fortran runtime for wasm was not linked, so fortran/test/test_rgsafemath.f90 was not executed."
    fi
  fi
} | tee "${LOG_DIR}/fortran_wasm.txt"

{
  echo "par runtime probe"
  set +e
  if ! rustc +nightly --version >/dev/null 2>&1; then
    rustup toolchain install nightly --target wasm32-unknown-emscripten --component rust-src \
      >"${LOG_DIR}/par_runtime.log" 2>&1
  fi
  CARGO_TARGET_DIR="${ROOT}/target/wasm-par" \
  CARGO_TARGET_WASM32_UNKNOWN_EMSCRIPTEN_LINKER=emcc \
  CARGO_TARGET_WASM32_UNKNOWN_EMSCRIPTEN_RUSTFLAGS="-C target-feature=+simd128,+atomics,+bulk-memory,+mutable-globals -C link-arg=-pthread -C link-arg=-sPTHREAD_POOL_SIZE=4 -C link-arg=-sALLOW_MEMORY_GROWTH=1 -C link-arg=-sEXIT_RUNTIME=1 -C link-arg=-Wno-pthreads-mem-growth -C link-arg=-sNODERAWFS=1" \
  CARGO_TARGET_WASM32_UNKNOWN_EMSCRIPTEN_RUNNER=node \
    cargo +nightly test -Z build-std=std,panic_unwind --locked \
    -p rgsafemath-core --target wasm32-unknown-emscripten --features par --lib \
    -- --test-threads=1 >"${LOG_DIR}/par_runtime.log" 2>&1
  rc=$?
  set -e
  if [[ "${rc}" -eq 0 ]]; then
    echo "par tests ran on wasm32-unknown-emscripten"
  else
    echo "BLOCKER par runtime: cargo test --features par did not run. The wheel stays sequential. Tail:"
    tail -n 40 "${LOG_DIR}/par_runtime.log"
  fi
} | tee "${LOG_DIR}/par_runtime.txt"

bash "${ROOT}/scripts/check_wasm_integrations.sh"
echo "wasm abi check passed"
