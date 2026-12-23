#!/usr/bin/env bash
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
CARGO_TARGET_WASM32_UNKNOWN_EMSCRIPTEN_LINKER=emcc \
CARGO_TARGET_WASM32_UNKNOWN_EMSCRIPTEN_RUSTFLAGS="-C link-arg=-sNODERAWFS=1 -C link-arg=-sALLOW_MEMORY_GROWTH=1" \
CARGO_TARGET_WASM32_UNKNOWN_EMSCRIPTEN_RUNNER=node \
  cargo test -p rgsafemath-core --target wasm32-unknown-emscripten --lib -- --test-threads=1 \
  | tee "${LOG_DIR}/wasm_lib_tests.log"

VENV="${ROOT}/.venv-native"
if [[ ! -x "${VENV}/bin/python" ]]; then
  rm -rf "${VENV}"
  PY314="$(command -v python3.14 || true)"
  if [[ -z "${PY314}" ]]; then
    PY314="$(uv python find 3.14)"
  fi
  "${PY314}" -m venv "${VENV}"
fi
"${VENV}/bin/pip" install -U pip "maturin>=1.13.2,<2" "numpy>=1.24" pytest
VIRTUAL_ENV="${VENV}" "${VENV}/bin/maturin" develop --release | tee "${LOG_DIR}/native_maturin.log"
"${VENV}/bin/python" scripts/pyodide_agree.py | tee "${LOG_DIR}/native.json"
"${VENV}/bin/pytest" -q tests/python | tee "${LOG_DIR}/native_pytest.log"

WHEEL="$(find dist -name 'rgsafemath-*-pyemscripten_*_wasm32.whl' -print -quit)"
if [[ -z "${WHEEL}" ]]; then
  echo "no pyemscripten wheel in dist/" >&2
  exit 1
fi
echo "wheel ${WHEEL}" | tee "${LOG_DIR}/wheel.txt"
python3 - "${WHEEL}" <<'PY' | tee -a "${LOG_DIR}/wheel.txt"
import hashlib, pathlib, sys
path = pathlib.Path(sys.argv[1])
print(hashlib.sha256(path.read_bytes()).hexdigest())
PY

NODE_DIR="${ROOT}/.pyodide-node"
mkdir -p "${NODE_DIR}"
if [[ ! -d "${NODE_DIR}/node_modules/pyodide" ]]; then
  npm --prefix "${NODE_DIR}" init -y >/dev/null
  npm --prefix "${NODE_DIR}" install pyodide@314.0.8
fi
PYODIDE_ENTRY="${NODE_DIR}/node_modules/pyodide/pyodide.mjs" \
  node "${ROOT}/scripts/pyodide_check.mjs" \
    "${ROOT}/${WHEEL}" \
    "${LOG_DIR}/native.json" \
    "${ROOT}/scripts/pyodide_agree.py" \
    "${ROOT}/scripts/pyodide_figure.py" \
    "${LOG_DIR}" | tee "${LOG_DIR}/pyodide_check.log"

echo "pyodide check passed"
