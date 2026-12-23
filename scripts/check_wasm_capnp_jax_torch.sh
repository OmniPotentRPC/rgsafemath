#!/usr/bin/env bash
# Build Cap'n Proto for wasm32-unknown-emscripten, call every CPU XLA FFI
# handler, and run the CPU stable-ABI kernels through the wasm shim.
# A missing compiler, header, or library fails this script.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

if [[ -f "${HOME}/emsdk/emsdk_env.sh" ]]; then
  # shellcheck disable=SC1091
  source "${HOME}/emsdk/emsdk_env.sh" >/dev/null
fi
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
WORK="${ROOT}/dist/wasm-gap"
mkdir -p "${LOG_DIR}" "${WORK}"

fail() {
  echo "check_wasm_capnp_jax_torch: $*" >&2
  exit 1
}

command -v em++ >/dev/null 2>&1 || fail "em++ is not on PATH"
command -v emcc >/dev/null 2>&1 || fail "emcc is not on PATH"
command -v node >/dev/null 2>&1 || fail "node is not on PATH"
command -v cmake >/dev/null 2>&1 || fail "cmake is not on PATH"
command -v g++ >/dev/null 2>&1 || fail "g++ is not on PATH"
command -v gcc >/dev/null 2>&1 || fail "gcc is not on PATH"

WASM_LIB="${ROOT}/target/wasm32-unknown-emscripten/release/librgsafemath.a"
NATIVE_LIB="${ROOT}/target/release/librgsafemath.a"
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
    /tmp/g3-py/lib/python3.12/site-packages/jaxlib/include \
    "${WORK}/jaxlib/include" || true)"
fi
TORCH_INC="${RGSAFEMATH_TORCH_INC:-}"
if [[ -z "${TORCH_INC}" ]]; then
  TORCH_INC="$(find_inc torch/csrc/stable/library.h \
    /tmp/g3-py/lib/python3.12/site-packages/torch/include \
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
  python3 - "${WORK}" <<'PY'
import glob, os, sys, zipfile
work = sys.argv[1]
os.makedirs(os.path.join(work, "jaxlib"), exist_ok=True)
os.makedirs(os.path.join(work, "torch"), exist_ok=True)
for wheel in glob.glob(os.path.join(work, "wheels", "*.whl")):
    name = os.path.basename(wheel)
    dest = os.path.join(work, "jaxlib" if name.startswith("jaxlib") else "torch")
    with zipfile.ZipFile(wheel) as zf:
        for info in zf.infolist():
            if "/include/" in info.filename or info.filename.startswith("jaxlib/include") or info.filename.startswith("torch/include"):
                zf.extract(info, dest)
print("headers extracted")
PY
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

python3 - "${LOG_DIR}/native-bits.txt" "${LOG_DIR}/jax-run.txt" "${LOG_DIR}/torch-run.txt" <<'PY'
import sys
native = {}
for line in open(sys.argv[1]):
    line = line.strip()
    if not line or line.startswith("note ") or line.startswith("called "):
        continue
    key, _, rest = line.partition(" ")
    native[key] = rest
required = {
    sys.argv[2]: [
        "sum2", "sum2_overflow", "repro_sum", "sum2_rows", "repro_sum_rows",
        "dot2_rows", "repro_dot_rows", "erfcx", "erfcx_deriv", "lambert_w0",
        "log_sum_exp", "log_sum_exp_rows", "ozaki2", "ozaki2_batch", "dot2", "repro_dot",
    ],
    sys.argv[3]: [
        "sum2", "sum2_overflow", "repro_sum", "dot2", "repro_dot", "erfcx",
        "erfcx_deriv", "lambert_w0", "log_sum_exp", "ozaki2", "gemm_residual", "sum2_bf16",
    ],
}
notes = {
    sys.argv[2]: "note XLA FFI handler ABI, not a JAX runtime",
    sys.argv[3]: "note stable ABI shim; libtorch did not run",
}
fail = 0
for path, keys in required.items():
    text = open(path).read()
    if notes[path] not in text:
        print("missing note in", path)
        fail = 1
    got = {}
    for line in text.splitlines():
        if line.startswith("note ") or line.startswith("called ") or not line.strip():
            continue
        key, _, rest = line.partition(" ")
        got[key] = rest
    for key in keys:
        if key not in got:
            print("missing", key, "in", path)
            fail = 1
        elif got[key] != native.get(key):
            print("mismatch", key)
            print(" native", native.get(key))
            print(" wasm  ", got[key])
            fail = 1
        else:
            print("match", path.rsplit("/", 1)[-1], key, got[key])
if "note cuda compiled 0" not in open(sys.argv[3]).read():
    print("cuda was compiled into the stable ABI object")
    fail = 1
sys.exit(fail)
PY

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

python3 - "${LOG_DIR}/capnp-native.txt" "${LOG_DIR}/capnp-run.txt" <<'PY'
import json, sys
def last(path):
    lines = [line for line in open(path) if line.startswith("{")]
    if not lines:
        raise SystemExit("no json in " + path)
    return json.loads(lines[-1])
native = last(sys.argv[1])
wasm = last(sys.argv[2])
if not native["capnp_ok"] or not wasm["capnp_ok"]:
    raise SystemExit("capnp_ok is false")
for key in ("ref_hex", "fwd_hex", "rev_hex"):
    if native[key] != wasm[key]:
        raise SystemExit(f"{key} native {native[key]} wasm {wasm[key]}")
if native["ref_hex"] != native["fwd_hex"] or native["ref_hex"] != native["rev_hex"]:
    raise SystemExit("serialized merge does not match the reference")
print("capnp match", native["ref_hex"], "frame_bytes", wasm["frame_bytes"])
PY

echo "capnp, XLA FFI handlers, and the Torch stable ABI shim passed"
