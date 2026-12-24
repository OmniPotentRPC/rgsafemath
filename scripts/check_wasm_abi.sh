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

# Leave undefined symbols as link errors. A blanket
# ERROR_ON_UNDEFINED_SYMBOLS=0 would hide a missing kernel.
# SIDE_MODULE belongs on this cdylib link only. Cargo test still needs main.
SIMD_FLAGS="-C target-feature=+simd128 -C link-arg=-sSIDE_MODULE=2"

install_wasm_nightly() {
  # A version probe auto-installs a bare nightly and then skips rust-src.
  RUSTUP_AUTO_INSTALL=0 rustup toolchain install nightly \
    --target wasm32-unknown-emscripten --component rust-src
}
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

emcc "${COMMON[@]}" -std=c11 -Iinclude \
  tests/c/test_abi.c "${LIB}" \
  -o "${LOG_DIR}/test_abi.js"
node "${LOG_DIR}/test_abi.js" | tee "${LOG_DIR}/test_abi.txt"
grep -q 'sum2_overflow fff8000000000000' "${LOG_DIR}/test_abi.txt"
grep -q 'C11 ABI tests PASSED' "${LOG_DIR}/test_abi.txt"

cat > "${LOG_DIR}/missing_symbol.c" <<'EOF'
extern double rgsafemath_symbol_that_does_not_exist(void);
int main(void) { return rgsafemath_symbol_that_does_not_exist() == 0.0; }
EOF
if emcc "${COMMON[@]}" -std=c11 "${LOG_DIR}/missing_symbol.c" "${LIB}" \
    -o "${LOG_DIR}/missing_symbol.js" >"${LOG_DIR}/missing_symbol.txt" 2>&1; then
  echo "a missing symbol linked into the main module" >&2
  exit 1
fi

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
  install_wasm_nightly >>"${LOG_DIR}/collectives_rank4_atomic.txt" 2>&1
  ATOMIC_DIR="${ROOT}/target/wasm-atomic-nightly"
  CARGO_TARGET_WASM32_UNKNOWN_EMSCRIPTEN_RUSTFLAGS="-C panic=abort -C target-feature=+simd128,+atomics,+bulk-memory,+mutable-globals -C link-arg=-sSIDE_MODULE=2" \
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

# shellcheck disable=SC1091
source "${ROOT}/scripts/wasm_extra_probes.sh"
rgs_run_fortran_wasm "${LOG_DIR}" "${LIB}" | tee "${LOG_DIR}/fortran_wasm.txt"

{
  echo "par runtime probe"
  install_wasm_nightly >"${LOG_DIR}/par_runtime.log" 2>&1
  export CARGO_TARGET_DIR="${ROOT}/target/wasm-par"
  export CARGO_TARGET_WASM32_UNKNOWN_EMSCRIPTEN_LINKER=emcc
  export CARGO_TARGET_WASM32_UNKNOWN_EMSCRIPTEN_RUSTFLAGS="-C target-feature=+simd128,+atomics,+bulk-memory,+mutable-globals -C link-arg=-pthread -C link-arg=-sPTHREAD_POOL_SIZE=4 -C link-arg=-sPTHREAD_POOL_SIZE_STRICT=4 -C link-arg=-sALLOW_MEMORY_GROWTH=1 -C link-arg=-sEXIT_RUNTIME=1 -C link-arg=-Wno-pthreads-mem-growth -C link-arg=-sNODERAWFS=1"
  export CARGO_TARGET_WASM32_UNKNOWN_EMSCRIPTEN_RUNNER=node
  # The standard library rebuild is not the probe. The 180s bound covers the run.
  cargo +nightly test -Z build-std=std,panic_unwind --locked \
    -p rgsafemath-core --target wasm32-unknown-emscripten --features par --lib \
    --no-run >"${LOG_DIR}/par_runtime.log" 2>&1
  set +e
  timeout -k 15 180 cargo +nightly test -Z build-std=std,panic_unwind --locked \
    -p rgsafemath-core --target wasm32-unknown-emscripten --features par --lib \
    -- --test-threads=1 >"${LOG_DIR}/par_runtime.log" 2>&1
  rc=$?
  set -e
  printf '%s\n' "${rc}" >"${LOG_DIR}/par_runtime.rc"
  if [[ "${rc}" -eq 0 ]]; then
    echo "par tests ran on wasm32-unknown-emscripten"
  elif [[ "${rc}" -eq 124 ]]; then
    echo "BLOCKER par runtime: cargo test --features par timed out after 180s. The wheel stays sequential. Tail:"
    tail -n 40 "${LOG_DIR}/par_runtime.log"
  else
    echo "BLOCKER par runtime: cargo test --features par did not run. The wheel stays sequential. Tail:"
    tail -n 40 "${LOG_DIR}/par_runtime.log"
  fi
} | tee "${LOG_DIR}/par_runtime.txt"

bash "${ROOT}/scripts/check_wasm_integrations.sh"
bash "${ROOT}/scripts/check_wasm_capnp_jax_torch.sh"
bash "${ROOT}/scripts/run_enzyme_wasm.sh"
bash "${ROOT}/scripts/run_mlir_wasm.sh"
bash "${ROOT}/scripts/run_autotune_wasm.sh"
echo "pyodide webgpu python entries"
bash "${ROOT}/scripts/check_pyodide_webgpu.sh" "${LOG_DIR}"
if [[ -f "${LOG_DIR}/par_runtime.rc" && "$(cat "${LOG_DIR}/par_runtime.rc")" != "0" ]]; then
  echo "wasm abi check blocked on the par runtime" >&2
  exit 1
fi
echo "wasm abi check passed"
