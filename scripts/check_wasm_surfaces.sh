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

fortran_src="${LOG}/probe.f90"
cat >"${fortran_src}" <<'EOF'
program probe
  implicit none
  print *, "fortran"
end program probe
EOF
if command -v flang >/dev/null 2>&1; then
  try_lang fortran flang --target=wasm32-unknown-emscripten -c "${fortran_src}" -o "${LOG}/probe.o"
elif command -v flang-new >/dev/null 2>&1; then
  try_lang fortran flang-new --target=wasm32-unknown-emscripten -c "${fortran_src}" -o "${LOG}/probe.o"
elif command -v lfortran >/dev/null 2>&1; then
  try_lang fortran lfortran --target=wasm32-unknown-emscripten -c "${fortran_src}" -o "${LOG}/probe.o"
else
  note "BLOCKED fortran: no flang, flang-new, or lfortran on PATH"
  { command -v gfortran && gfortran --version | head -n 1 && echo "gfortran has no wasm32-unknown-emscripten target"; } \
    >"${LOG}/fortran.txt" 2>&1 || true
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

try_emxx highway integrations/highway/rgsafemath_highway.cc
try_emxx enzyme integrations/enzyme/test_enzyme_ad.cpp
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
node --experimental-webgpu -e '
const gpu = globalThis.navigator && navigator.gpu;
console.log(JSON.stringify({navigator_gpu: !!gpu}));
' >"${LOG}/webgpu.txt" 2>&1 || note "webgpu node probe exited nonzero"
cat "${LOG}/webgpu.txt" | tee -a "${LOG}/notes.txt"

note "wasm surfaces finished"
