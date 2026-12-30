#!/usr/bin/env bash
# Build the wasm surfaces that this toolchain can run, and record the rest.
set -euo pipefail
# shellcheck source=SCRIPTDIR/wasm_common.sh
source "$(dirname "${BASH_SOURCE[0]}")/wasm_common.sh"
ROOT="$(wasm_root)"
cd "${ROOT}" || exit 1
wasm_cargo_env
LOG="${WASM_SURFACE_LOG_DIR:-${ROOT}/dist/wasm-surfaces}"
mkdir -p "${LOG}"

if ! command -v emcc >/dev/null 2>&1; then
  echo "emcc is not on PATH" >&2
  exit 1
fi
if ! command -v em++ >/dev/null 2>&1; then
  echo "em++ is not on PATH" >&2
  exit 1
fi

note() { printf '%s\n' "$*" | tee -a "${LOG}/notes.txt"; }

run_logged() {
  local log_file="$1"
  shift
  "$@" >"${log_file}" 2>&1 || {
    local status=$?
    echo "FAILED (${log_file}):" >&2
    tail -n 80 "${log_file}" >&2 || true
    return "${status}"
  }
}

# shellcheck disable=SC1091
source "${ROOT}/scripts/wasm_helpers.sh"

note "emcc $(emcc -dumpversion)"
note "rustc $(rustc --version)"

note "c api staticlib"
run_logged "${LOG}/capi-build.log" \
  env CARGO_TARGET_WASM32_UNKNOWN_EMSCRIPTEN_RUSTFLAGS="-C target-feature=+simd128 -C link-arg=-sSIDE_MODULE=2" \
    cargo build --locked --release -p rgsafemath-capi --target wasm32-unknown-emscripten
LIB="$(wasm_target_dir)/wasm32-unknown-emscripten/release/librgsafemath.a"

run_logged "${LOG}/c_abi_link.log" \
  emcc -O2 -std=c11 -Iinclude \
    -sALLOW_MEMORY_GROWTH=1 -sNODERAWFS=1 \
    tests/c_abi_test.c "${LIB}" \
    -o "${LOG}/c_abi_test.js"
run_logged "${LOG}/c_abi_test.txt" node "${LOG}/c_abi_test.js"
note "c abi ran"
run_logged "${LOG}/test_abi_link.log" \
  emcc -O2 -std=c11 -Iinclude \
    -sALLOW_MEMORY_GROWTH=1 -sNODERAWFS=1 \
    tests/c/test_abi.c "${LIB}" \
    -o "${LOG}/test_abi.js"
run_logged "${LOG}/test_abi.txt" node "${LOG}/test_abi.js"
grep -q 'sum2_overflow 7ff0000000000000' "${LOG}/test_abi.txt"
grep -q 'C11 ABI tests PASSED' "${LOG}/test_abi.txt"
note "test_abi overflow bits are 7ff0000000000000"
cat > "${LOG}/missing_symbol.c" <<'EOF'
extern double rgsafemath_symbol_that_does_not_exist(void);
int main(void) { return rgsafemath_symbol_that_does_not_exist() == 0.0; }
EOF
if emcc -O2 -std=c11 -sALLOW_MEMORY_GROWTH=1 \
    "${LOG}/missing_symbol.c" "${LIB}" \
    -o "${LOG}/missing_symbol.js" >"${LOG}/missing_symbol.txt" 2>&1; then
  note "missing symbol linked"
  exit 1
fi
note "missing symbol stayed a link error"

run_logged "${LOG}/cpp_link.log" \
  em++ -O2 -std=c++20 -fexceptions -Iinclude \
    -sALLOW_MEMORY_GROWTH=1 -sNODERAWFS=1 -sDISABLE_EXCEPTION_CATCHING=0 \
    tests/cpp_api_test.cpp "${LIB}" \
    -o "${LOG}/cpp_api_test.js"
run_logged "${LOG}/cpp_api_test.txt" node "${LOG}/cpp_api_test.js"
note "c++ abi ran"

# Stock wasm32-unknown-emscripten std has no atomics, so a pthread module
# cannot link it. Rebuild std with the same target features. `+atomics` is
# still a bootstrap flag on this toolchain.
rustup component add rust-src >/dev/null
run_logged "${LOG}/capi-pthread-build.log" \
  env CARGO_TARGET_WASM32_UNKNOWN_EMSCRIPTEN_LINKER=emcc \
CARGO_TARGET_WASM32_UNKNOWN_EMSCRIPTEN_RUSTFLAGS="-C target-feature=+atomics,+simd128,+bulk-memory,+mutable-globals -C link-arg=-pthread -C link-arg=-sSIDE_MODULE=2" \
RUSTC_BOOTSTRAP=1 \
  cargo build -Z build-std=std,panic_unwind --release -p rgsafemath-capi \
    --target wasm32-unknown-emscripten \
    --target-dir "${ROOT}/target/wasm-pthread"
PLIB="${ROOT}/target/wasm-pthread/wasm32-unknown-emscripten/release/librgsafemath.a"
run_logged "${LOG}/collectives-link.log" \
  emcc -O2 -std=c11 -Iinclude -Iintegrations/wasm -pthread \
  -sUSE_PTHREADS=1 -sPTHREAD_POOL_SIZE=4 \
  -sALLOW_MEMORY_GROWTH=1 -sEXIT_RUNTIME=1 \
  integrations/wasm/collective_test.c \
  integrations/wasm/mpi_shim.c \
  integrations/wasm/ucp_shim.c \
  "${PLIB}" \
  -o "${LOG}/collectives.js"
run_logged "${LOG}/collectives.txt" \
  node "${LOG}/collectives.js"
note "mpi and ucp collectives ran"
cat "${LOG}/collectives.txt"

note "in-process mpi and ucx mailbox"
run_logged "${LOG}/mailbox-rank1-link.txt" \
  emcc -O2 -std=c11 -Iinclude -Iwasm/mpi -Iwasm/ucx \
  -sALLOW_MEMORY_GROWTH=1 -sEXIT_RUNTIME=1 -sSTACK_SIZE=8388608 \
  tests/wasm_collectives.c wasm/mpi/mpi_wasm.c wasm/ucx/ucp_wasm.c "${LIB}" \
  -o "${LOG}/mailbox_rank1.js"
run_logged "${LOG}/mailbox-rank1.txt" \
  node "${LOG}/mailbox_rank1.js" 1
note "one-rank mailbox ran"
cat "${LOG}/mailbox-rank1.txt"
run_logged "${LOG}/mailbox-rank4-link.txt" \
  emcc -O2 -pthread -std=c11 -Wno-pthreads-mem-growth -Iinclude -Iwasm/mpi -Iwasm/ucx \
  -sALLOW_MEMORY_GROWTH=1 -sEXIT_RUNTIME=1 -sSTACK_SIZE=8388608 \
  -sPROXY_TO_PTHREAD -sPTHREAD_POOL_SIZE=8 \
  tests/wasm_collectives.c wasm/mpi/mpi_wasm.c wasm/ucx/ucp_wasm.c "${PLIB}" \
  -o "${LOG}/mailbox_rank4.js"
run_logged "${LOG}/mailbox-rank4.txt" \
  node "${LOG}/mailbox_rank4.js" 4
note "four-rank mailbox ran"
cat "${LOG}/mailbox-rank4.txt"

note "par on emscripten atomics"
run_logged "${LOG}/par-pthread.txt" \
  env CARGO_TARGET_WASM32_UNKNOWN_EMSCRIPTEN_LINKER=emcc \
CARGO_TARGET_WASM32_UNKNOWN_EMSCRIPTEN_RUNNER=node \
CARGO_TARGET_WASM32_UNKNOWN_EMSCRIPTEN_RUSTFLAGS="-C target-feature=+atomics,+simd128,+bulk-memory,+mutable-globals -C link-arg=-pthread -C link-arg=-sUSE_PTHREADS=1 -C link-arg=-sPTHREAD_POOL_SIZE=4 -C link-arg=-sPTHREAD_POOL_SIZE_STRICT=4 -C link-arg=-sALLOW_MEMORY_GROWTH=1 -C link-arg=-sNODERAWFS=1 -C link-arg=-sEXIT_RUNTIME=1" \
RUSTC_BOOTSTRAP=1 \
  cargo test -Z build-std=std,panic_unwind -p rgsafemath-core --features par \
    --target wasm32-unknown-emscripten --target-dir "${ROOT}/target/wasm-pthread" \
    --lib -- --test-threads=1 emscripten_par_uses_more_than_one_worker \
    shared_rows_keep_exact_sum_and_dot_bits ozaki2_gemm_narrow_fits_default_thread_stack
for test_name in emscripten_par_uses_more_than_one_worker shared_rows_keep_exact_sum_and_dot_bits; do
  grep -F "test parallel::tests::${test_name} ... ok" "${LOG}/par-pthread.txt"
done
grep -F "test ozaki::tests::ozaki2_gemm_narrow_fits_default_thread_stack ... ok" "${LOG}/par-pthread.txt"
note "par pthread test ran"
note "browser pthread main module"
bash "${ROOT}/scripts/build_browser_threads.sh" | tee -a "${LOG}/notes.txt"

try_lang() {
  local name="$1"
  shift
  if "$@" >"${LOG}/${name}.txt" 2>&1; then
    note "${name} ran"
  else
    note "BLOCKED ${name}"
    tail -n 20 "${LOG}/${name}.txt" | tee -a "${LOG}/notes.txt"
  fi
}

rgs_run_fortran_wasm "${LOG}" "${LIB}"

try_emcc() {
  local name="$1"
  shift
  if emcc -c -O2 -Iinclude "$@" -o "${LOG}/${name}.o" >"${LOG}/${name}.txt" 2>&1; then
    note "${name} compiled"
  else
    note "BLOCKED ${name}"
    tail -n 12 "${LOG}/${name}.txt" | tee -a "${LOG}/notes.txt"
  fi
}

try_emxx() {
  local name="$1"
  shift
  if em++ -c -O2 -std=c++20 -Iinclude "$@" -o "${LOG}/${name}.o" >"${LOG}/${name}.txt" 2>&1; then
    note "${name} compiled"
  else
    note "BLOCKED ${name}"
    tail -n 12 "${LOG}/${name}.txt" | tee -a "${LOG}/notes.txt"
  fi
}

try_emxx cpu_etp integrations/gpu_ozaki/rgsafemath_cpu_etp.cc
if [[ -f "${LOG}/cpu_etp.o" ]]; then
  if em++ -O2 "${LOG}/cpu_etp.o" "${LIB}" -sALLOW_MEMORY_GROWTH=1 -o "${LOG}/cpu_etp.js" \
      >"${LOG}/cpu_etp-link.txt" 2>&1 \
      && node "${LOG}/cpu_etp.js" >"${LOG}/cpu_etp-run.txt" 2>&1; then
    note "cpu_etp ran"
  else
    note "BLOCKED cpu_etp link or run"
    tail -n 20 "${LOG}/cpu_etp-link.txt" "${LOG}/cpu_etp-run.txt" 2>/dev/null | tee -a "${LOG}/notes.txt" || true
  fi
fi

if ! command -v em++ >/dev/null 2>&1; then
  note "BLOCKED highway: em++ is not on PATH"
  exit 1
fi
hwy_root=""
if hwy_root="$(bash "${ROOT}/scripts/install_highway_headers.sh")"; then
  note "highway headers ${hwy_root}"
else
  note "BLOCKED highway: headers were not installed"
  exit 1
fi
if [[ -n "${hwy_root}" && -f "${hwy_root}/hwy/highway.h" ]]; then
  mkdir -p "${LOG}/hwy-inc"
  ln -sfn "${hwy_root}/hwy" "${LOG}/hwy-inc/hwy"
  if em++ -c -O2 -std=c++17 -ffp-contract=off -Iinclude -Iintegrations/highway -I"${LOG}/hwy-inc" \
      integrations/highway/rgsafemath_highway.cc -o "${LOG}/highway.o" >"${LOG}/highway.txt" 2>&1; then
    note "highway compiled"
  else
    note "BLOCKED highway compile"
    tail -n 12 "${LOG}/highway.txt" | tee -a "${LOG}/notes.txt"
    exit 1
  fi
fi
if [[ -f "${LOG}/highway.o" && -n "${hwy_root}" && -f "${hwy_root}/hwy/highway.h" ]]; then
  targets="${LOG}/hwy_targets.cc"
  if [[ ! -s "${targets}" && -f "${hwy_root}/hwy/targets.cc" ]]; then
    cp "${hwy_root}/hwy/targets.cc" "${targets}"
  fi
  if [[ ! -s "${targets}" ]]; then
    curl -fsSL -o "${targets}" \
      "https://raw.githubusercontent.com/google/highway/1.0.7/hwy/targets.cc" \
      || true
  fi
  if [[ -s "${targets}" ]]; then
    if em++ -O2 -std=c++17 -ffp-contract=off -Iinclude -Iintegrations/highway -I"${LOG}/hwy-inc" \
        -sALLOW_MEMORY_GROWTH=1 -sEXIT_RUNTIME=1 -sSTACK_SIZE=8388608 \
        integrations/highway/rgsafemath_highway.cc \
        integrations/highway/test_highway_rgsafemath.cc \
        "${targets}" "${LIB}" \
        -o "${LOG}/highway_wasm.js" >"${LOG}/highway-link.txt" 2>&1 \
        && node "${LOG}/highway_wasm.js" >"${LOG}/highway-run.txt" 2>&1; then
      note "highway ran"
      tee -a "${LOG}/notes.txt" < "${LOG}/highway-run.txt"
    else
      note "BLOCKED highway link or run"
      tail -n 20 "${LOG}/highway-link.txt" "${LOG}/highway-run.txt" 2>/dev/null | tee -a "${LOG}/notes.txt" || true
      exit 1
    fi
  else
    note "BLOCKED highway: Highway 1.0.7 targets.cc was not downloaded"
    exit 1
  fi
fi
try_emxx enzyme integrations/enzyme/test_enzyme_ad.cpp
note "enzyme wasm"
bash "${ROOT}/scripts/run_enzyme_wasm.sh" | tee -a "${LOG}/notes.txt"
note "mlir wasm"
bash "${ROOT}/scripts/run_mlir_wasm.sh" | tee -a "${LOG}/notes.txt"
try_emcc mlir integrations/mlir/test_mlir_rgsafemath.c
rgs_probe_integration_headers "${LOG}" "${LIB}"

note "gpridge blocked cholesky on the webassembly cpu"
bash "${ROOT}/scripts/bench_gpridge_wasm.sh" | tee -a "${LOG}/notes.txt"

for cu in integrations/gpu_ozaki/*.cu integrations/jax_ffi/*.cu; do
  base="$(basename "${cu}" .cu)"
  if command -v nvcc >/dev/null 2>&1; then
    note "BLOCKED ${base}: nvcc cannot emit wasm32-unknown-emscripten"
  else
    note "BLOCKED ${base}: nvcc is not on PATH, and CUDA device code is not a wasm object"
  fi
done

note "autotune wasm"
bash "${ROOT}/scripts/run_autotune_wasm.sh" | tee -a "${LOG}/notes.txt"

note "webgpu probe"
if command -v google-chrome >/dev/null 2>&1 || command -v google-chrome-stable >/dev/null 2>&1; then
  # The google-chrome name on this image is a wrapper that injects its own
  # debugging port. The stable binary keeps the script's port and profile.
  if [[ -z "${CHROME:-}" && -x /usr/bin/google-chrome-stable ]]; then
    export CHROME=/usr/bin/google-chrome-stable
  fi
  node scripts/webgpu_chrome.mjs >"${LOG}/webgpu.txt" 2>&1
  if grep -q 'sum2_overflow 7ff0000000000000' "${LOG}/webgpu.txt" \
      && grep -q 'sum2 ' "${LOG}/webgpu.txt" \
      && grep -q 'sum2_par 8' "${LOG}/webgpu.txt" \
      && grep -q 'sum2_par_hex 403e000000000001' "${LOG}/webgpu.txt" \
      && grep -q 'sum2_par_short 4373fbe85edc9002' "${LOG}/webgpu.txt" \
      && grep -q 'sum2_ones 40b0000000000000' "${LOG}/webgpu.txt" \
      && grep -q 'sum2_par_ones 40b0000000000000' "${LOG}/webgpu.txt" \
      && grep -q 'repro_sum 8' "${LOG}/webgpu.txt" \
      && grep -q 'repro_wgsl_sum 1500 flags 8' "${LOG}/webgpu.txt" \
      && grep -q 'repro_dot 1 flags 8' "${LOG}/webgpu.txt" \
      && grep -q 'repro_dot_huge 0 flags 32' "${LOG}/webgpu.txt" \
      && grep -q 'f64 failed 0' "${LOG}/webgpu.txt" \
      && grep -q 'f64 dot2 cancel3 3ff0000000000000' "${LOG}/webgpu.txt" \
      && grep -q 'f64 dot2 n=5316 40b4c40000000000' "${LOG}/webgpu.txt" \
      && grep -q 'f64 dot2 n=5318 40b4c60000000000' "${LOG}/webgpu.txt" \
      && grep -q 'f64 erfcx 3ff0000000000000 3fdb5d8780f956b2' "${LOG}/webgpu.txt" \
      && grep -q 'f64 erfcx_deriv 3ff0000000000000 bfd17c4e3f17c050' "${LOG}/webgpu.txt" \
      && ! grep -q 'f64 MISMATCH' "${LOG}/webgpu.txt"; then
    note "webgpu chrome: browser repro_sum, repro_dot, sum2, dot2, erfcx, and erfcx_deriv matched native bits"
    note "webgpu chrome sum2 overflow bits are 7ff0000000000000"
  else
    note "webgpu chrome bits did not match native rgsafemath"
    tee -a "${LOG}/notes.txt" < "${LOG}/webgpu.txt"
    exit 1
  fi
  tee -a "${LOG}/notes.txt" < "${LOG}/webgpu.txt"
else
  note "webgpu chrome: google-chrome is not on PATH"
  exit 1
fi

note "pyodide webgpu python entries"
bash "${ROOT}/scripts/wasm_webgpu.sh" "${LOG}" | tee -a "${LOG}/notes.txt"
note "pyodide webgpu: sum2, dot2, erfcx, erfcx_deriv, repro_sum, and repro_dot matched native bits"

note "wasm surfaces finished"
