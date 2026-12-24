#!/usr/bin/env bash
# Fresh-machine check for the WebAssembly build.
# python3.14, rustc 1.93 or newer, and node must already be installed.
# The script does not download a toolchain.
# It builds the wheel, compares Pyodide with native, and runs the wasm surfaces.
# A missing tool exits 1.
set -euo pipefail
# shellcheck source=SCRIPTDIR/wasm_common.sh
source "$(dirname "${BASH_SOURCE[0]}")/wasm_common.sh"
ROOT="$(wasm_root)"
cd "${ROOT}" || exit 1
wasm_cargo_env

if ! command -v python3.14 >/dev/null 2>&1; then
  echo "python3.14 is not on PATH" >&2
  exit 1
fi
if ! command -v node >/dev/null 2>&1; then
  echo "node is not on PATH" >&2
  exit 1
fi
if ! command -v rustc >/dev/null 2>&1; then
  echo "rustc is not on PATH" >&2
  exit 1
fi
python3.14 scripts/wasm_checks.py rustc-at-least 1.93.0

# Test flags belong on the cargo test command below. A leftover value here
# would show up as the wheel's rustflags.
unset CARGO_TARGET_WASM32_UNKNOWN_EMSCRIPTEN_RUSTFLAGS

LOG_DIR="${PYODIDE_LOG_DIR:-${ROOT}/dist/pyodide-logs}"
mkdir -p "${LOG_DIR}"

bash scripts/build_pyodide_wheel.sh | tee "${LOG_DIR}/build_wheel.log"

PYODIDE="${ROOT}/.venv-pyodide/bin/pyodide"
if [[ ! -x "${PYODIDE}" ]]; then
  echo "pyodide was not installed by scripts/build_pyodide_wheel.sh" >&2
  exit 1
fi
"${PYODIDE}" config list > "${LOG_DIR}/pyodide-config.txt"
emdir="$("${PYODIDE}" config get emscripten_dir)"
emdir="${emdir%\"}"
emdir="${emdir#\"}"
if [[ ! -x "${emdir}/emcc" ]]; then
  echo "emcc was not found in ${emdir}" >&2
  exit 1
fi
export PATH="${emdir}:${PATH}"
{
  command -v emcc
  emcc -dumpversion
} | tee "${LOG_DIR}/emcc.log"
# Test executables are main modules. NODERAWFS lets them read the crate tests.
# Keep these off the wheel build: that one must stay a side module.
# The integration suites cover SpdFactor, the statistics oracles, Simpson, and core::error::Error.
# The emscripten stack is 8 MiB so those suites can run.
CARGO_TARGET_WASM32_UNKNOWN_EMSCRIPTEN_LINKER=emcc \
CARGO_TARGET_WASM32_UNKNOWN_EMSCRIPTEN_RUSTFLAGS="-C link-arg=-sNODERAWFS=1 -C link-arg=-sALLOW_MEMORY_GROWTH=1 -C link-arg=-sSTACK_SIZE=8388608 -C target-feature=+simd128" \
CARGO_TARGET_WASM32_UNKNOWN_EMSCRIPTEN_RUNNER=node \
  cargo test -p rgsafemath-core --target wasm32-unknown-emscripten \
    --lib \
    --test kernel_bits \
    --test spd_factor \
    --test statistics_oracle \
    --test errors \
    --test certified_hard_cases \
    -- --test-threads=1 \
  | tee "${LOG_DIR}/wasm_lib_tests.log"

VENV="${ROOT}/.venv-native"
if [[ ! -x "${VENV}/bin/python" ]]; then
  rm -rf "${VENV}"
  PY314="$(command -v python3.14 || true)"
  if [[ -z "${PY314}" ]]; then
    echo "CPython 3.14 is required for the native comparison." >&2
    echo "Provide python3.14 in this environment." >&2
    exit 1
  fi
  "${PY314}" -m venv "${VENV}"
fi
"${VENV}/bin/pip" install -U pip "maturin>=1.13.2,<2" "numpy>=1.24" pytest
VIRTUAL_ENV="${VENV}" "${VENV}/bin/maturin" develop --release | tee "${LOG_DIR}/native_maturin.log"
"${VENV}/bin/python" scripts/pyodide_agree.py | tee "${LOG_DIR}/native.json"
"${VENV}/bin/pytest" -q tests/python | tee "${LOG_DIR}/native_pytest.log"

WHEEL="$(find dist -name 'rgsafemath-*-cp314-cp314-pyemscripten_2026_0_wasm32.whl' -print -quit)"
if [[ -z "${WHEEL}" ]]; then
  echo "no cp314-cp314-pyemscripten_2026_0_wasm32 wheel in dist/" >&2
  exit 1
fi
echo "wheel ${WHEEL}" | tee "${LOG_DIR}/wheel.txt"
python3 scripts/wasm_checks.py sha256 "${WHEEL}" | tee -a "${LOG_DIR}/wheel.txt"

# These commits import rgsafemath. Older PyPI releases of the same names do not.
CHEM_SHA="8bde0bd7606596125a93283040e5694201f925ce"
RG_SHA="2c166aaa731b94f4d3f69118818b4eacd1ba4537"
VENDOR="${LOG_DIR}/vendor"

fetch_src() {
  local url="$1"
  local dest="$2"
  local tmp extracted
  tmp="$(mktemp -d)"
  curl -fsSL "${url}" -o "${tmp}/src.tar.gz"
  tar -xzf "${tmp}/src.tar.gz" -C "${tmp}"
  extracted=""
  local candidate
  for candidate in "${tmp}"/*/; do
    if [[ -d "${candidate}" ]]; then
      extracted="${candidate%/}"
      break
    fi
  done
  if [[ -z "${extracted}" ]]; then
    echo "archive did not expand for ${dest}" >&2
    exit 1
  fi
  rm -rf "${dest}"
  mkdir -p "$(dirname "${dest}")"
  mv "${extracted}" "${dest}"
  rm -rf "${tmp}"
}

if [[ ! -f "${VENDOR}/chemparseplot/chemparseplot/__init__.py" ]]; then
  fetch_src "https://github.com/HaoZeke/chemparseplot/archive/${CHEM_SHA}.tar.gz" \
    "${VENDOR}/chemparseplot"
fi
if [[ ! -f "${VENDOR}/rgpycrumbs/rgpycrumbs/__init__.py" ]]; then
  fetch_src "https://github.com/HaoZeke/rgpycrumbs/archive/${RG_SHA}.tar.gz" \
    "${VENDOR}/rgpycrumbs"
fi

NODE_DIR="${ROOT}/.pyodide-node"
mkdir -p "${NODE_DIR}"
if [[ ! -d "${NODE_DIR}/node_modules/pyodide" ]]; then
  # `npm init` ignores `--prefix` and would write package.json in the repository.
  # `npm install --prefix` creates that file in the prefix directory.
  npm --prefix "${NODE_DIR}" install pyodide@314.0.8
fi
RGSAFEMATH_VENDOR="${VENDOR}" \
PYODIDE_ENTRY="${NODE_DIR}/node_modules/pyodide/pyodide.mjs" \
  node "${ROOT}/scripts/pyodide_check.mjs" \
    "${ROOT}/${WHEEL}" \
    "${LOG_DIR}/native.json" \
    "${ROOT}/scripts/pyodide_agree.py" \
    "${ROOT}/scripts/pyodide_figure.py" \
    "${LOG_DIR}" | tee "${LOG_DIR}/pyodide_check.log"

PYODIDE_ENTRY="${NODE_DIR}/node_modules/pyodide/pyodide.mjs" \
  node "${ROOT}/scripts/wasm_benefit.mjs" \
    "${ROOT}/${WHEEL}" \
    "${ROOT}/scripts/pyodide_entries.py" \
    "${LOG_DIR}/wasm_entries.json" | tee "${LOG_DIR}/wasm_entries.log"
"${VENV}/bin/python" "${ROOT}/scripts/pyodide_entries.py" > "${LOG_DIR}/native_entries.json"
"${VENV}/bin/python" scripts/wasm_checks.py entries-agree \
  "${LOG_DIR}/native_entries.json" "${LOG_DIR}/wasm_entries.json"

bash "${ROOT}/scripts/wasm_surfaces.sh" | tee "${LOG_DIR}/wasm_surfaces.log"

echo "pyodide check passed"
