#!/usr/bin/env bash
# Build the wasm surfaces that this toolchain can run, and record the rest.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "${ROOT}"
LOG="${WASM_SURFACE_LOG_DIR:-${ROOT}/dist/wasm-surfaces}"
mkdir -p "${LOG}"

if ! command -v emcc >/dev/null 2>&1; then
  echo "emcc is not on PATH" >&2
  exit 1
fi

note() { printf '%s\n' "$*" | tee -a "${LOG}/notes.txt"; }

note "emcc $(emcc -dumpversion)"
note "rustc $(rustc --version)"

note "c api staticlib"
cargo build --locked --release -p rgsafemath-capi --target wasm32-unknown-emscripten \
  >"${LOG}/capi-build.log" 2>&1
LIB="${CARGO_TARGET_DIR:-${ROOT}/target}/wasm32-unknown-emscripten/release/librgsafemath.a"

emcc -O2 -std=c11 -Iinclude \
  -sALLOW_MEMORY_GROWTH=1 -sNODERAWFS=1 \
  tests/c_abi_test.c "${LIB}" \
  -o "${LOG}/c_abi_test.js" >"${LOG}/c_abi_link.log" 2>&1
node "${LOG}/c_abi_test.js" >"${LOG}/c_abi_test.txt" 2>&1
note "c abi ran"

em++ -O2 -std=c++20 -fexceptions -Iinclude \
  -sALLOW_MEMORY_GROWTH=1 -sNODERAWFS=1 -sDISABLE_EXCEPTION_CATCHING=0 \
  tests/cpp_api_test.cpp "${LIB}" \
  -o "${LOG}/cpp_api_test.js" >"${LOG}/cpp_link.log" 2>&1
node "${LOG}/cpp_api_test.js" >"${LOG}/cpp_api_test.txt" 2>&1
note "c++ abi ran"

# Stock wasm32-unknown-emscripten std has no atomics, so a pthread module
# cannot link it. Rebuild std with the same target features. `+atomics` is
# still a bootstrap flag on this toolchain.
rustup component add rust-src >/dev/null
CARGO_TARGET_WASM32_UNKNOWN_EMSCRIPTEN_LINKER=emcc \
CARGO_TARGET_WASM32_UNKNOWN_EMSCRIPTEN_RUSTFLAGS="-C target-feature=+atomics,+simd128,+bulk-memory,+mutable-globals -C link-arg=-pthread" \
RUSTC_BOOTSTRAP=1 \
  cargo build -Z build-std=std,panic_unwind --release -p rgsafemath-capi \
    --target wasm32-unknown-emscripten \
    --target-dir "${ROOT}/target/wasm-pthread" \
  >"${LOG}/capi-pthread-build.log" 2>&1
PLIB="${ROOT}/target/wasm-pthread/wasm32-unknown-emscripten/release/librgsafemath.a"
emcc -O2 -std=c11 -Iinclude -Iintegrations/wasm -pthread \
  -sUSE_PTHREADS=1 -sPTHREAD_POOL_SIZE=4 \
  -sALLOW_MEMORY_GROWTH=1 -sEXIT_RUNTIME=1 \
  integrations/wasm/collective_test.c \
  integrations/wasm/mpi_shim.c \
  integrations/wasm/ucp_shim.c \
  "${PLIB}" \
  -o "${LOG}/collectives.js" >"${LOG}/collectives-link.log" 2>&1
node "${LOG}/collectives.js" >"${LOG}/collectives.txt" 2>&1
note "mpi and ucp collectives ran"
cat "${LOG}/collectives.txt"

note "f6 four-rank in-process mpi and ucx mailbox"
emcc -O2 -std=c11 -Iinclude -Iwasm/mpi -Iwasm/ucx \
  -sALLOW_MEMORY_GROWTH=1 -sEXIT_RUNTIME=1 -sSTACK_SIZE=8388608 \
  tests/wasm_collectives.c wasm/mpi/mpi_wasm.c wasm/ucx/ucp_wasm.c "${LIB}" \
  -o "${LOG}/f6_collectives.js" >"${LOG}/f6-rank1-link.txt" 2>&1
node "${LOG}/f6_collectives.js" 1 >"${LOG}/f6-rank1.txt" 2>&1
note "f6 one-rank mailbox ran"
cat "${LOG}/f6-rank1.txt"
emcc -O2 -pthread -std=c11 -Wno-pthreads-mem-growth -Iinclude -Iwasm/mpi -Iwasm/ucx \
  -sALLOW_MEMORY_GROWTH=1 -sEXIT_RUNTIME=1 -sSTACK_SIZE=8388608 \
  -sPROXY_TO_PTHREAD -sPTHREAD_POOL_SIZE=8 \
  tests/wasm_collectives.c wasm/mpi/mpi_wasm.c wasm/ucx/ucp_wasm.c "${PLIB}" \
  -o "${LOG}/f6_collectives4.js" >"${LOG}/f6-rank4-link.txt" 2>&1
node "${LOG}/f6_collectives4.js" 4 >"${LOG}/f6-rank4.txt" 2>&1
note "f6 four-rank mailbox ran"
cat "${LOG}/f6-rank4.txt"

note "par on emscripten atomics"
CARGO_TARGET_WASM32_UNKNOWN_EMSCRIPTEN_LINKER=emcc \
CARGO_TARGET_WASM32_UNKNOWN_EMSCRIPTEN_RUNNER=node \
CARGO_TARGET_WASM32_UNKNOWN_EMSCRIPTEN_RUSTFLAGS="-C target-feature=+atomics,+simd128,+bulk-memory,+mutable-globals -C link-arg=-pthread -C link-arg=-sUSE_PTHREADS=1 -C link-arg=-sPTHREAD_POOL_SIZE=4 -C link-arg=-sALLOW_MEMORY_GROWTH=1 -C link-arg=-sNODERAWFS=1 -C link-arg=-sEXIT_RUNTIME=1" \
RUSTC_BOOTSTRAP=1 \
  cargo test -Z build-std=std,panic_unwind -p rgsafemath-core --features par \
    --target wasm32-unknown-emscripten --target-dir "${ROOT}/target/wasm-pthread" \
    --lib emscripten_par_uses_more_than_one_worker -- --test-threads=1 \
  >"${LOG}/par-pthread.txt" 2>&1
note "par pthread test ran"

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

fortran_src="${ROOT}/fortran/src/rgsafemath_ffi.f90"
fortran_ok=0
for compiler in flang flang-new lfortran; do
  if ! command -v "${compiler}" >/dev/null 2>&1; then
    note "fortran: ${compiler} is not on PATH"
    continue
  fi
  for triple in wasm32-unknown-emscripten wasm32-unknown-unknown wasm32-wasi wasm32 wasm32-unknown-wasi; do
    {
      echo "compiler $(${compiler} --version | head -n 1)"
      echo "triple ${triple}"
      "${compiler}" --target="${triple}" -c "${fortran_src}" -o "${LOG}/fortran-${compiler}-${triple}.o"
    } >"${LOG}/fortran-${compiler}-${triple}.txt" 2>&1 && fortran_ok=1 || true
    if [[ "${fortran_ok}" -eq 1 && -f "${LOG}/fortran-${compiler}-${triple}.o" ]]; then
      note "fortran: ${compiler} wrote an object for ${triple}"
      break 2
    fi
    note "BLOCKED fortran ${compiler} ${triple}"
    tail -n 8 "${LOG}/fortran-${compiler}-${triple}.txt" | tee -a "${LOG}/notes.txt"
    fortran_ok=0
  done
done
if [[ "${fortran_ok}" -ne 1 ]]; then
  note "BLOCKED fortran: no compiler produced a wasm32-unknown-emscripten object"
  if command -v lfortran >/dev/null 2>&1; then
    lfortran --print-targets >"${LOG}/fortran-targets.txt" 2>&1 || true
    note "lfortran registered targets:"
    cat "${LOG}/fortran-targets.txt" | tee -a "${LOG}/notes.txt"
  fi
fi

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

if [[ -d /usr/include/hwy ]]; then
  mkdir -p "${LOG}/hwy-inc"
  ln -sfn /usr/include/hwy "${LOG}/hwy-inc/hwy"
  if em++ -c -O2 -std=c++17 -ffp-contract=off -Iinclude -Iintegrations/highway -I"${LOG}/hwy-inc" \
      integrations/highway/rgsafemath_highway.cc -o "${LOG}/highway.o" >"${LOG}/highway.txt" 2>&1; then
    note "highway compiled"
  else
    note "BLOCKED highway compile"
    tail -n 12 "${LOG}/highway.txt" | tee -a "${LOG}/notes.txt"
  fi
else
  note "BLOCKED highway: /usr/include/hwy is absent"
fi
if [[ -f "${LOG}/highway.o" && -d /usr/include/hwy ]]; then
  targets="${LOG}/hwy_targets.cc"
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
      cat "${LOG}/highway-run.txt" | tee -a "${LOG}/notes.txt"
    else
      note "BLOCKED highway link or run"
      tail -n 20 "${LOG}/highway-link.txt" "${LOG}/highway-run.txt" 2>/dev/null | tee -a "${LOG}/notes.txt" || true
    fi
  else
    note "BLOCKED highway: Highway 1.0.7 targets.cc was not downloaded"
  fi
fi
try_emxx enzyme integrations/enzyme/test_enzyme_ad.cpp
if [[ -f "${LOG}/enzyme.o" ]]; then
  note "BLOCKED enzyme run: the translation unit compiled and no Enzyme LLVM plugin for wasm32-unknown-emscripten is linked, so __enzyme_autodiff was not executed"
fi
try_emxx capnp integrations/capnp/test_capnp_rgsafemath.cpp
try_emcc mlir integrations/mlir/test_mlir_rgsafemath.c
try_emxx torch_stable integrations/torch_stable/rgsafemath_stable.cpp
try_emxx jax_ffi integrations/jax_ffi/rgsafemath_jax_ffi.cpp
try_emxx gpridge integrations/gpridge/bench_gpridge_cholesky.cpp

for cu in integrations/gpu_ozaki/*.cu integrations/jax_ffi/*.cu integrations/gpridge/*.cu; do
  base="$(basename "${cu}" .cu)"
  if command -v nvcc >/dev/null 2>&1; then
    note "BLOCKED ${base}: nvcc cannot emit wasm32-unknown-emscripten"
  else
    note "BLOCKED ${base}: nvcc is not on PATH, and CUDA device code is not a wasm object"
  fi
done

note "autotune is a host Kernel Tuner driver"
if grep -n "march=native" integrations/autotune/tune_simd_eft.py >"${LOG}/autotune.txt" 2>&1; then
  note "BLOCKED autotune: tune_simd_eft.py compiles with the host g++ -march=native, not emcc"
  cat "${LOG}/autotune.txt" | tee -a "${LOG}/notes.txt"
else
  note "BLOCKED autotune: no wasm translation unit"
fi

note "webgpu probe"
if command -v google-chrome >/dev/null 2>&1 || command -v google-chrome-stable >/dev/null 2>&1; then
  if node scripts/webgpu_chrome.mjs >"${LOG}/webgpu.txt" 2>&1; then
    note "webgpu chrome: browser repro_sum, repro_dot, and sum2 returned numbers"
  else
    note "BLOCKED webgpu chrome: scripts/webgpu_chrome.mjs exited nonzero"
  fi
  cat "${LOG}/webgpu.txt" | tee -a "${LOG}/notes.txt"
else
  note "BLOCKED webgpu chrome: google-chrome is not on PATH"
fi

note "wasm surfaces finished"
