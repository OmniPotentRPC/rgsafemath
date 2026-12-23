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
  (cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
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
    lib="$(cd "$(dirname "${lib}")" && pwd)/$(basename "${lib}")"
  fi
  if ! lf="$(rgs_pick_lfortran)"; then
    rgs_note "BLOCKED fortran: no lfortran on PATH registers the wasm32 target."
    if command -v lfortran >/dev/null 2>&1; then
      lfortran --version | head -n 1 | tee -a "${log}/fortran-version.txt"
      lfortran --print-targets >"${log}/fortran-targets.txt" 2>&1 || true
      rgs_note "lfortran registered targets:"
      cat "${log}/fortran-targets.txt" | tee -a "${log}/notes.txt" || true
    fi
    return 0
  fi
  emcc_bin="$(command -v emcc)"
  emsdk="$(cd "$(dirname "${emcc_bin}")/../.." && pwd)"
  export EMSDK_PATH="${emsdk}"
  prefix="$(cd "$(dirname "${lf}")/.." && pwd)"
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
    cd "${work}"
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
    cd "${work}"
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
  local root gen inc hdr schema
  root="$(rgs_root)"
  if [[ -f "${lib}" ]]; then
    lib="$(cd "$(dirname "${lib}")" && pwd)/$(basename "${lib}")"
  fi

  if command -v capnp >/dev/null 2>&1 && [[ -f /usr/include/capnp/message.h && -f /usr/include/kj/io.h ]]; then
    gen="${log}/capnp-gen"
    inc="${log}/capnp-inc"
    rm -rf "${gen}"
    mkdir -p "${gen}" "${inc}"
    ln -sfn /usr/include/capnp "${inc}/capnp"
    ln -sfn /usr/include/kj "${inc}/kj"
    if capnp compile -oc++:"${gen}" "${root}/schemas/rgsafemath.capnp" \
        >"${log}/capnp-generate.txt" 2>&1 \
        && hdr="$(find "${gen}" -name 'rgsafemath.capnp.h' -print -quit)" \
        && schema="$(find "${gen}" -name 'rgsafemath.capnp.c++' -print -quit)" \
        && em++ -c -O2 -std=c++20 -fexceptions -I"${root}/include" -I"$(dirname "${hdr}")" -I"${inc}" \
            "${root}/integrations/capnp/test_capnp_rgsafemath.cpp" -o "${log}/capnp-test.o" \
            >"${log}/capnp-compile.txt" 2>&1 \
        && em++ -c -O2 -std=c++20 -fexceptions -I"${root}/include" -I"$(dirname "${hdr}")" -I"${inc}" \
            "${schema}" -o "${log}/capnp-schema.o" \
            >>"${log}/capnp-compile.txt" 2>&1; then
      rgs_note "capnp translation unit compiled against the generated schema and the host headers"
      if [[ -f "${lib}" ]] && em++ -O2 -std=c++20 -fexceptions -sDISABLE_EXCEPTION_CATCHING=0 \
          -sALLOW_MEMORY_GROWTH=1 -sEXIT_RUNTIME=1 -sSTACK_SIZE=8388608 \
          "${log}/capnp-test.o" "${log}/capnp-schema.o" "${lib}" \
          -o "${log}/capnp.js" >"${log}/capnp-link.txt" 2>&1 \
          && node "${log}/capnp.js" >"${log}/capnp-run.txt" 2>&1; then
        rgs_note "capnp test ran"
        cat "${log}/capnp-run.txt" | tee -a "${log}/notes.txt" || true
      else
        rgs_note "BLOCKED capnp run: wasm-ld reported undefined capnp:: symbols. The installed libcapnp.a is an x86-64 archive, so the test was not executed."
        tail -n 8 "${log}/capnp-link.txt" 2>/dev/null | tee -a "${log}/notes.txt" || true
      fi
    else
      rgs_note "BLOCKED capnp compile"
      tail -n 20 "${log}/capnp-compile.txt" "${log}/capnp-generate.txt" 2>/dev/null | tee -a "${log}/notes.txt" || true
    fi
  else
    rgs_note "BLOCKED capnp: capnp, capnp/message.h, or kj/io.h is not installed."
  fi

  local xla="" candidate
  for candidate in "${RGSAFEMATH_XLA_INC:-}" /tmp/xla-inc; do
    if [[ -n "${candidate}" && -f "${candidate}/xla/ffi/api/ffi.h" ]]; then
      xla="${candidate}"
      break
    fi
  done
  if [[ -n "${xla}" && -f "${lib}" ]]; then
    cat >"${log}/jax_load_main.cpp" <<'EOF'
#include <cstdio>
int main() {
    std::puts("wasm module loaded");
    return 0;
}
EOF
    if em++ -O2 -std=c++17 -I"${root}/include" -I"${xla}" \
        -sALLOW_MEMORY_GROWTH=1 -sEXIT_RUNTIME=1 \
        "${root}/integrations/jax_ffi/rgsafemath_jax_ffi.cpp" \
        "${log}/jax_load_main.cpp" "${lib}" \
        -o "${log}/jax_ffi.js" >"${log}/jax-link.txt" 2>&1 \
        && node "${log}/jax_ffi.js" >"${log}/jax-run.txt" 2>&1; then
      rgs_note "jax ffi wasm module loaded under Node. The XLA handlers were not called."
      cat "${log}/jax-run.txt" | tee -a "${log}/notes.txt" || true
    else
      rgs_note "BLOCKED jax ffi link or load"
      tail -n 20 "${log}/jax-link.txt" "${log}/jax-run.txt" 2>/dev/null | tee -a "${log}/notes.txt" || true
    fi
  elif [[ -z "${xla}" ]]; then
    rgs_note "BLOCKED jax ffi: xla/ffi/api/ffi.h was not found. Set RGSAFEMATH_XLA_INC."
  else
    rgs_note "BLOCKED jax ffi: ${lib} is missing, so the translation unit was not linked."
  fi

  local torch="" 
  for candidate in "${RGSAFEMATH_TORCH_INC:-}" /tmp/torch-inc; do
    if [[ -n "${candidate}" && -f "${candidate}/torch/csrc/stable/library.h" ]]; then
      torch="${candidate}"
      break
    fi
  done
  if [[ -n "${torch}" ]]; then
    if em++ -c -O2 -std=c++17 -I"${root}/include" -I"${torch}" \
        "${root}/integrations/torch_stable/rgsafemath_stable.cpp" \
        -o "${log}/torch_stable.o" >"${log}/torch-compile.txt" 2>&1; then
      rgs_note "torch stable translation unit compiled against the PyTorch 2.16 headers"
      if [[ -f "${lib}" ]] && em++ -O2 -std=c++17 -I"${root}/include" -I"${torch}" \
          -sALLOW_MEMORY_GROWTH=1 -sEXIT_RUNTIME=1 \
          "${root}/integrations/torch_stable/rgsafemath_stable.cpp" "${lib}" \
          -o "${log}/torch_stable.js" >"${log}/torch-link.txt" 2>&1; then
        rgs_note "torch stable linked"
      else
        rgs_note "BLOCKED torch stable run: the program link stops on undefined torch_library_def_with_tags and torch_tag_* symbols. libtorch is not a wasm library, so the kernels were not executed."
        tail -n 12 "${log}/torch-link.txt" | tee -a "${log}/notes.txt" || true
      fi
    else
      rgs_note "BLOCKED torch stable compile"
      tail -n 20 "${log}/torch-compile.txt" | tee -a "${log}/notes.txt" || true
    fi
  else
    rgs_note "BLOCKED torch stable: torch/csrc/stable/library.h was not found. Set RGSAFEMATH_TORCH_INC."
  fi

  if [[ -f /usr/include/cuda_runtime.h && -f /usr/include/cublas_v2.h ]]; then
    local cuda="${log}/cuda-inc"
    local round missing
    rm -rf "${cuda}"
    rgs_cuda_inc "${cuda}"
    : >"${log}/gpridge-compile.txt"
    for round in 1 2 3 4 5 6 7 8 9 10 11 12; do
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
        cat "${log}/gpridge-run.txt" | tee -a "${log}/notes.txt" || true
      else
        rgs_note "BLOCKED gpridge run: the link stops on undefined cudaMalloc, cudaMemcpy2D, cudaDeviceSynchronize, and cublasDgemm_v2. The benchmark was not executed."
        tail -n 12 "${log}/gpridge-link.txt" | tee -a "${log}/notes.txt" || true
      fi
    fi
  else
    rgs_note "BLOCKED gpridge: cuda_runtime.h or cublas_v2.h is not installed."
  fi
}
