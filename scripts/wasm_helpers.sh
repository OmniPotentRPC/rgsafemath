# shellcheck shell=bash
# Shared helpers for the WebAssembly checks. Not an entry point.
# scripts/wasm_surfaces.sh and scripts/check_wasm_abi.sh source this file.
# Fortran uses LFortran when it registers wasm32. The other probes compile
# the integration translation units once their headers are on the include path.
set -euo pipefail

# shellcheck source=SCRIPTDIR/wasm_common.sh
source "$(dirname "${BASH_SOURCE[0]}")/wasm_common.sh"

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
      if grep -q 'wasm32' < <("${candidate}" --print-targets 2>/dev/null); then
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

  rgs_note "capnp, the XLA FFI handlers, and the Torch stable ABI run in rgs_wasm_capnp"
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

# Record each integrations/ target. A Highway failure exits 1.
# Call this in a subshell so its PATH and its exit stay inside the helper.
rgs_wasm_integrations() {
  local ROOT
  ROOT="$(rgs_root)"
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

  rgs_probe_integration_headers "${LOG_DIR}" \
    "$(wasm_target_dir)/wasm32-unknown-emscripten/release/librgsafemath.a"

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
      lib="$(wasm_target_dir)/wasm32-unknown-emscripten/release/librgsafemath.a"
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
}

# Build Cap'n Proto, call every CPU XLA FFI handler, and run the stable ABI shim.
# A missing compiler, header, or library exits 1.
# Call this in a subshell so its PATH and its exit stay inside the helper.
rgs_wasm_capnp() {
  local ROOT
  ROOT="$(rgs_root)"
  cd "${ROOT}" || exit 1
  wasm_cargo_env
  if [[ -f "${HOME}/emsdk/emsdk_env.sh" ]]; then
    # shellcheck disable=SC1091
    source "${HOME}/emsdk/emsdk_env.sh" >/dev/null
  fi

  LOG_DIR="${PYODIDE_LOG_DIR:-${ROOT}/dist/pyodide-logs}"
  WORK="${ROOT}/dist/wasm-gap"
  mkdir -p "${LOG_DIR}" "${WORK}"

  fail() {
    echo "rgs_wasm_capnp: $*" >&2
    exit 1
  }

  command -v em++ >/dev/null 2>&1 || fail "em++ is not on PATH"
  command -v emcc >/dev/null 2>&1 || fail "emcc is not on PATH"
  command -v node >/dev/null 2>&1 || fail "node is not on PATH"
  command -v cmake >/dev/null 2>&1 || fail "cmake is not on PATH"
  command -v g++ >/dev/null 2>&1 || fail "g++ is not on PATH"
  command -v gcc >/dev/null 2>&1 || fail "gcc is not on PATH"

  WASM_LIB="$(wasm_target_dir)/wasm32-unknown-emscripten/release/librgsafemath.a"
  NATIVE_LIB="$(wasm_target_dir)/release/librgsafemath.a"
  if [[ ! -f "${WASM_LIB}" ]]; then
    fail "missing ${WASM_LIB}. Run scripts/check_wasm_abi.sh first."
  fi
  if [[ ! -f "${NATIVE_LIB}" ]]; then
    cargo build --locked --release -p rgsafemath-capi | tee "${LOG_DIR}/native_capi_gap.log"
  fi
  [[ -f "${NATIVE_LIB}" ]] || fail "missing ${NATIVE_LIB}"

  GCC_LIBDIR="/usr/lib/gcc/x86_64-linux-gnu/13"
  if [[ -d "${GCC_LIBDIR}" ]]; then
    export LIBRARY_PATH="${GCC_LIBDIR}${LIBRARY_PATH:+:${LIBRARY_PATH}}"
  fi

  find_inc() {
    local marker="$1"
    shift
    local candidate
    for candidate in "$@"; do
      if [[ -n "${candidate}" && -f "${candidate}/${marker}" ]]; then
        printf '%s\n' "${candidate}"
        return 0
      fi
    done
    return 1
  }

  XLA_INC="${RGSAFEMATH_XLA_INC:-}"
  if [[ -z "${XLA_INC}" ]]; then
    XLA_INC="$(find_inc xla/ffi/api/ffi.h \
      "${WORK}/jaxlib/include" || true)"
  fi
  TORCH_INC="${RGSAFEMATH_TORCH_INC:-}"
  if [[ -z "${TORCH_INC}" ]]; then
    TORCH_INC="$(find_inc torch/csrc/stable/library.h \
      "${WORK}/torch/include" || true)"
  fi

  if [[ -z "${XLA_INC}" || -z "${TORCH_INC}" ]]; then
    command -v uv >/dev/null 2>&1 || command -v python3 >/dev/null 2>&1 || fail "python is not on PATH"
    mkdir -p "${WORK}/wheels"
    if command -v uv >/dev/null 2>&1 && uv pip download --help >/dev/null 2>&1; then
      uv pip download --python-version 3.12 --only-binary=:all: --no-deps \
        'jaxlib==0.12.2' 'torch==2.16.0' -d "${WORK}/wheels" \
        >"${LOG_DIR}/wheel-download.log" 2>&1 || fail "could not download jaxlib 0.12.2 and torch 2.16.0"
    else
      python3 -m pip download --python-version 312 --only-binary=:all: --no-deps \
        'jaxlib==0.12.2' 'torch==2.16.0' -d "${WORK}/wheels" \
        >"${LOG_DIR}/wheel-download.log" 2>&1 || fail "could not download jaxlib 0.12.2 and torch 2.16.0"
    fi
    python3 scripts/wasm_checks.py extract-headers "${WORK}"
    if [[ -z "${XLA_INC}" ]]; then
      XLA_INC="$(find "${WORK}/jaxlib" -type d -path '*/jaxlib/include' -print -quit)"
    fi
    if [[ -z "${TORCH_INC}" ]]; then
      TORCH_INC="$(find "${WORK}/torch" -type d -path '*/torch/include' -print -quit)"
    fi
  fi
  [[ -f "${XLA_INC}/xla/ffi/api/ffi.h" ]] || fail "xla/ffi/api/ffi.h was not found"
  [[ -f "${TORCH_INC}/torch/csrc/stable/library.h" ]] || fail "torch/csrc/stable/library.h was not found"

  CAPNP_URL="https://github.com/capnproto/capnproto/archive/refs/tags/v1.1.0.tar.gz"
  CAPNP_SHA="c0a0d78a07e821f7bae26c7fcac20a9202eb3d639a673b2606b76092a1f35b6b"
  HOST_PREFIX="${CAPNP_HOST_PREFIX:-${WORK}/capnp-host-inst}"
  WASM_PREFIX="${CAPNP_WASM_PREFIX:-${WORK}/capnp-wasm-inst}"

  if [[ ! -x "${HOST_PREFIX}/bin/capnp" || ! -f "${WASM_PREFIX}/lib/libcapnp.a" || ! -f "${WASM_PREFIX}/lib/libkj.a" ]]; then
    tarball="${WORK}/capnproto-1.1.0.tar.gz"
    if [[ ! -f "${tarball}" ]]; then
      if [[ -f /tmp/capnproto.tar.gz ]]; then
        cp /tmp/capnproto.tar.gz "${tarball}"
      else
        curl -fsSL -o "${tarball}" "${CAPNP_URL}" || fail "could not download Cap'n Proto 1.1.0"
      fi
    fi
    echo "${CAPNP_SHA}  ${tarball}" | sha256sum -c - || fail "Cap'n Proto 1.1.0 tarball hash mismatch"
    src="${WORK}/capnproto-1.1.0"
    if [[ ! -d "${src}/c++" ]]; then
      tar -xzf "${tarball}" -C "${WORK}"
    fi
    if [[ ! -x "${HOST_PREFIX}/bin/capnp" ]]; then
      cmake -S "${src}/c++" -B "${WORK}/capnp-host" \
        -DCMAKE_BUILD_TYPE=Release \
        -DCMAKE_INSTALL_PREFIX="${HOST_PREFIX}" \
        -DCMAKE_C_COMPILER=gcc \
        -DCMAKE_CXX_COMPILER=g++ \
        -DBUILD_TESTING=OFF \
        -DWITH_OPENSSL=OFF \
        >"${LOG_DIR}/capnp-host-configure.txt" 2>&1 || fail "host capnp configure failed"
      cmake --build "${WORK}/capnp-host" -j"$(nproc)" >"${LOG_DIR}/capnp-host-build.txt" 2>&1 \
        || fail "host capnp build failed"
      cmake --install "${WORK}/capnp-host" >"${LOG_DIR}/capnp-host-install.txt" 2>&1 \
        || fail "host capnp install failed"
    fi
    if [[ ! -f "${WASM_PREFIX}/lib/libcapnp.a" ]]; then
      env -u CC -u CXX \
        emcmake cmake -S "${src}/c++" -B "${WORK}/capnp-wasm" \
        -DCMAKE_BUILD_TYPE=Release \
        -DCMAKE_INSTALL_PREFIX="${WASM_PREFIX}" \
        -DBUILD_TESTING=OFF \
        -DWITH_OPENSSL=OFF \
        -DEXTERNAL_CAPNP=ON \
        -DCAPNP_LITE=ON \
        -DCMAKE_CXX_FLAGS="-fwasm-exceptions" \
        -DCMAKE_C_FLAGS="-fwasm-exceptions" \
        >"${LOG_DIR}/capnp-wasm-configure.txt" 2>&1 || fail "wasm capnp configure failed"
      PATH="${HOST_PREFIX}/bin:${PATH}" cmake --build "${WORK}/capnp-wasm" -j"$(nproc)" \
        >"${LOG_DIR}/capnp-wasm-build.txt" 2>&1 || fail "wasm capnp build failed"
      cmake --install "${WORK}/capnp-wasm" >"${LOG_DIR}/capnp-wasm-install.txt" 2>&1 \
        || fail "wasm capnp install failed"
    fi
  fi
  [[ -x "${HOST_PREFIX}/bin/capnp" ]] || fail "capnp compiler was not installed"
  [[ -f "${WASM_PREFIX}/lib/libcapnp.a" && -f "${WASM_PREFIX}/lib/libkj.a" ]] || fail "wasm libcapnp or libkj is missing"

  gcc -O2 -std=c11 -Wall -Wextra -Werror -Iinclude -Iintegrations/wasm_gap \
    integrations/wasm_gap/native_kernel_bits.c "${NATIVE_LIB}" -lm \
    -o "${WORK}/native_kernel_bits" >"${LOG_DIR}/native-bits-build.txt" 2>&1 \
    || fail "native bit oracle failed to compile"
  "${WORK}/native_kernel_bits" >"${LOG_DIR}/native-bits.txt"

  COMMON=(-O2 -fwasm-exceptions -sALLOW_MEMORY_GROWTH=1 -sEXIT_RUNTIME=1 -sSTACK_SIZE=8388608)
  em++ "${COMMON[@]}" -std=c++20 -Iinclude -Iintegrations/wasm_gap -I"${XLA_INC}" \
    integrations/jax_ffi/rgsafemath_jax_ffi.cpp \
    integrations/jax_ffi/wasm_ffi_driver.cpp \
    "${WASM_LIB}" \
    -o "${WORK}/jax_ffi.js" >"${LOG_DIR}/jax-link.txt" 2>&1 \
    || fail "XLA FFI handler link failed"
  node "${WORK}/jax_ffi.js" >"${LOG_DIR}/jax-run.txt" || fail "XLA FFI handler run failed"

  em++ "${COMMON[@]}" -std=c++17 -Iinclude -Iintegrations/wasm_gap -I"${TORCH_INC}" \
    integrations/torch_stable/rgsafemath_stable.cpp \
    integrations/torch_stable/wasm_stable_shim.cpp \
    integrations/torch_stable/wasm_stable_driver.cpp \
    "${WASM_LIB}" \
    -o "${WORK}/torch_stable.js" >"${LOG_DIR}/torch-link.txt" 2>&1 \
    || fail "Torch stable ABI shim link failed"
  node "${WORK}/torch_stable.js" >"${LOG_DIR}/torch-run.txt" || fail "Torch stable ABI shim run failed"

  python3 scripts/wasm_checks.py ffi-bits \
    "${LOG_DIR}/native-bits.txt" "${LOG_DIR}/jax-run.txt" "${LOG_DIR}/torch-run.txt"

  GEN="${WORK}/capnp-gen"
  rm -rf "${GEN}"
  mkdir -p "${GEN}"
  PATH="${HOST_PREFIX}/bin:${PATH}" capnp compile -oc++:"${GEN}" schemas/rgsafemath.capnp \
    >"${LOG_DIR}/capnp-generate.txt" 2>&1 || fail "capnp compile failed"
  SCHEMA="$(find "${GEN}" -name 'rgsafemath.capnp.c++' -print -quit)"
  [[ -n "${SCHEMA}" ]] || fail "generated schema source is missing"
  SCHEMA_DIR="$(dirname "${SCHEMA}")"

  g++ -O2 -std=c++20 -Iinclude -I"${SCHEMA_DIR}" -I"${HOST_PREFIX}/include" \
    integrations/capnp/test_capnp_rgsafemath.cpp "${SCHEMA}" \
    "${NATIVE_LIB}" -L"${HOST_PREFIX}/lib" -lcapnp-rpc -lcapnp -lkj-async -lkj -pthread \
    -o "${WORK}/capnp_native" >"${LOG_DIR}/capnp-native-build.txt" 2>&1 \
    || fail "native capnp test failed to link"
  "${WORK}/capnp_native" >"${LOG_DIR}/capnp-native.txt"

  em++ "${COMMON[@]}" -std=c++20 -DCAPNP_LITE -Iinclude -I"${SCHEMA_DIR}" -I"${WASM_PREFIX}/include" \
    integrations/capnp/test_capnp_rgsafemath.cpp "${SCHEMA}" \
    "${WASM_LIB}" "${WASM_PREFIX}/lib/libcapnp.a" "${WASM_PREFIX}/lib/libkj.a" \
    -o "${WORK}/capnp.js" >"${LOG_DIR}/capnp-link.txt" 2>&1 \
    || fail "wasm capnp test failed to link"
  node "${WORK}/capnp.js" >"${LOG_DIR}/capnp-run.txt" || fail "wasm capnp test failed"

  python3 scripts/wasm_checks.py capnp-match \
    "${LOG_DIR}/capnp-native.txt" "${LOG_DIR}/capnp-run.txt"

  echo "capnp, XLA FFI handlers, and the Torch stable ABI shim passed"
}
