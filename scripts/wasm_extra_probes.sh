# shellcheck shell=bash
# Sourced by the wasm surface scripts. Not an executable entry point.
# Fortran uses LFortran when it registers wasm32. The other probes compile
# the integration translation units once their headers are on the include path.

rgs_note() {
  if declare -F note >/dev/null 2>&1; then
    note "$@"
  else
    printf '%s\n' "$*"
  fi
}

rgs_root() {
  (cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd || exit 1)
}

rgs_pick_lfortran() {
  local candidate
  for candidate in "${LFORTRAN:-}" "${HOME}/.local/lfortran/bin/lfortran" \
      "$(command -v lfortran 2>/dev/null || true)" /usr/bin/lfortran; do
    if [[ -n "${candidate}" && -x "${candidate}" ]]; then
      if "${candidate}" --print-targets 2>/dev/null | grep -q 'wasm32'; then
        printf '%s\n' "${candidate}"
        return 0
      fi
    fi
  done
  return 1
}

rgs_run_fortran_wasm() {
  local log="$1"
  local lib="$2"
  local root lf emcc_bin emsdk prefix runtime work
  root="$(rgs_root)"
  if [[ -f "${lib}" ]]; then
    lib="$(cd "$(dirname "${lib}")" && pwd || exit 1)/$(basename "${lib}")"
  fi
  if ! lf="$(rgs_pick_lfortran)"; then
    bash "${root}/scripts/install_lfortran_071.sh" || {
      rgs_note "BLOCKED fortran: LFortran 0.71.0 was not installed."
      return 1
    }
  fi
  if ! lf="$(rgs_pick_lfortran)"; then
    rgs_note "BLOCKED fortran: no lfortran on PATH registers the wasm32 target."
    if command -v lfortran >/dev/null 2>&1; then
      lfortran --version | head -n 1 | tee -a "${log}/fortran-version.txt"
      lfortran --print-targets >"${log}/fortran-targets.txt" 2>&1 || true
      rgs_note "lfortran registered targets:"
      tee -a "${log}/notes.txt" < "${log}/fortran-targets.txt" || true
    fi
    return 1
  fi
  emcc_bin="$(command -v emcc)"
  emsdk="$(cd "$(dirname "${emcc_bin}")/../.." && pwd || exit 1)"
  export EMSDK_PATH="${emsdk}"
  prefix="$(cd "$(dirname "${lf}")/.." && pwd || exit 1)"
  runtime="${prefix}/share/lfortran/lib/lfortran_runtime_wasm_emcc.o"
  if [[ ! -f "${runtime}" ]]; then
    rgs_note "BLOCKED fortran: ${runtime} is missing, so the test was not linked."
    return 1
  fi
  if [[ ! -f "${lib}" ]]; then
    rgs_note "BLOCKED fortran: ${lib} is missing, so the test was not linked."
    return 1
  fi
  work="${log}/fortran-wasm"
  rm -rf "${work}"
  mkdir -p "${work}"
  (
    cd "${work}" || exit 1
    "${lf}" --version
    "${lf}" --print-targets
    "${lf}" --target=wasm32-unknown-emscripten -c \
      "${root}/fortran/src/rgsafemath_ffi.f90" -o rgsafemath_ffi.o
    "${lf}" --target=wasm32-unknown-emscripten -c \
      "${root}/fortran/src/rgsafemath.f90" -o rgsafemath.o
    "${lf}" --target=wasm32-unknown-emscripten -c \
      "${root}/fortran/test/test_rgsafemath.f90" -o test_rgsafemath.o
    emcc -O2 -sALLOW_MEMORY_GROWTH=1 -sEXIT_RUNTIME=1 -sSTACK_SIZE=8388608 \
      rgsafemath_ffi.o rgsafemath.o test_rgsafemath.o \
      "${runtime}" "${lib}" \
      -o test_rgsafemath.js
    node test_rgsafemath.js
  ) >"${log}/fortran-run.txt" 2>&1 || true
  if grep -q 'Fortran rgsafemath tests PASSED' "${log}/fortran-run.txt"; then
    rgs_note "fortran wasm test ran: Fortran rgsafemath tests PASSED"
  else
    rgs_note "BLOCKED fortran: the emscripten module did not print Fortran rgsafemath tests PASSED"
    tail -n 30 "${log}/fortran-run.txt" | tee -a "${log}/notes.txt" || true
    return 1
  fi
  (
    cd "${work}" || exit 1
    "${lf}" --backend=wasm -c "${root}/fortran/src/rgsafemath_ffi.f90" -o ffi-custom.wasm
    "${lf}" --backend=wasm -c "${root}/fortran/src/rgsafemath.f90" -o mod-custom.wasm
    "${lf}" --backend=wasm -c "${root}/fortran/test/test_rgsafemath.f90" -o test-custom.wasm
  ) >"${log}/fortran-backend-wasm.txt" 2>&1 || true
  if grep -q 'integer(8)' "${log}/fortran-backend-wasm.txt"; then
    rgs_note "fortran --backend=wasm does not compile rgsafemath.f90: c_size_t is integer(8) and that backend expects integer(4)"
  fi
  return 0
}

rgs_symlink_header() {
  local dest="$1"
  local missing="$2"
  local base found
  base="$(basename "${missing}")"
  found="$(find /usr/include -name "${base}" -print -quit 2>/dev/null || true)"
  if [[ -z "${found}" ]]; then
    return 1
  fi
  mkdir -p "${dest}/$(dirname "${missing}")"
  ln -sfn "${found}" "${dest}/${missing}"
}

rgs_cuda_inc() {
  local dest="$1"
  local name
  mkdir -p "${dest}"
  for name in cuda_runtime.h cuda_runtime_api.h cuda.h cublas_v2.h cublas_api.h \
      vector_types.h builtin_types.h device_types.h driver_types.h \
      surface_types.h texture_types.h library_types.h channel_descriptor.h \
      driver_functions.h vector_functions.h vector_functions.hpp \
      cuda_fp16.h cuda_fp16.hpp cuda_bf16.h cuda_bf16.hpp \
      cuda_device_runtime_api.h cuComplex.h; do
    if [[ -e "/usr/include/${name}" ]]; then
      ln -sfn "/usr/include/${name}" "${dest}/${name}"
    fi
  done
  if [[ -d /usr/include/nv ]]; then
    rm -rf "${dest}/nv"
    ln -sfn /usr/include/nv "${dest}/nv"
  fi
}

rgs_probe_integration_headers() {
  local log="$1"
  local lib="$2"
  local root
  root="$(rgs_root)"
  if [[ -f "${lib}" ]]; then
    lib="$(cd "$(dirname "${lib}")" && pwd || exit 1)/$(basename "${lib}")"
  fi

  rgs_note "capnp, the XLA FFI handlers, and the Torch stable ABI run in scripts/check_wasm_capnp_jax_torch.sh"
  if [[ -f /usr/include/cuda_runtime.h && -f /usr/include/cublas_v2.h ]]; then
    local cuda="${log}/cuda-inc"
    local missing
    rm -rf "${cuda}"
    rgs_cuda_inc "${cuda}"
    : >"${log}/gpridge-compile.txt"
    for _ in 1 2 3 4 5 6 7 8 9 10 11 12; do
      rm -f "${log}/gpridge.o"
      if em++ -c -O2 -std=c++17 -I"${root}/include" -I"${cuda}" \
          "${root}/integrations/gpridge/bench_gpridge_cholesky.cpp" \
          -o "${log}/gpridge.o" >"${log}/gpridge-compile.txt" 2>&1; then
        rgs_note "gpridge translation unit compiled against the CUDA headers"
        break
      fi
      missing="$(sed -n "s/.*fatal error: '\\([^']*\\)' file not found.*/\\1/p" "${log}/gpridge-compile.txt" | tail -n 1)"
      if [[ -z "${missing}" ]] || ! rgs_symlink_header "${cuda}" "${missing}"; then
        rgs_note "BLOCKED gpridge compile"
        tail -n 20 "${log}/gpridge-compile.txt" | tee -a "${log}/notes.txt" || true
        return 0
      fi
    done
    if [[ -f "${log}/gpridge.o" && -f "${lib}" ]]; then
      if em++ -O2 -std=c++17 -I"${root}/include" -I"${cuda}" \
          -sALLOW_MEMORY_GROWTH=1 -sEXIT_RUNTIME=1 \
          "${root}/integrations/gpridge/bench_gpridge_cholesky.cpp" "${lib}" \
          -o "${log}/gpridge.js" >"${log}/gpridge-link.txt" 2>&1 \
          && node "${log}/gpridge.js" >"${log}/gpridge-run.txt" 2>&1; then
        rgs_note "gpridge ran"
        tee -a "${log}/notes.txt" < "${log}/gpridge-run.txt" || true
      else
        rgs_note "BLOCKED gpridge run: the link stops on undefined cudaMalloc, cudaMemcpy2D, cudaDeviceSynchronize, and cublasDgemm_v2. The benchmark was not executed."
        tail -n 12 "${log}/gpridge-link.txt" | tee -a "${log}/notes.txt" || true
      fi
    fi
  else
    rgs_note "BLOCKED gpridge: cuda_runtime.h or cublas_v2.h is not installed."
  fi
}
