#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

PYODIDE_BUILD_VERSION="${PYODIDE_BUILD_VERSION:-0.39.4}"
PYODIDE_VERSION="${PYODIDE_VERSION:-314.0.8}"
MIN_RUST="1.93.0"

if [[ -f /usr/local/cargo/env ]]; then
  # shellcheck disable=SC1091
  source /usr/local/cargo/env
fi
if [[ -f "${HOME}/.cargo/env" ]]; then
  # shellcheck disable=SC1091
  source "${HOME}/.cargo/env"
fi
export PATH="${HOME}/.local/bin:${PATH}"

if ! command -v rustup >/dev/null 2>&1; then
  echo "rustup is required to install the wasm32-unknown-emscripten target" >&2
  exit 1
fi

# pyodide-build copies the target sysconfig into lib/pythonX.Y of the
# isolated build env. That path only matches when the driver is CPython 3.14.
ensure_python314() {
  local candidate ver
  for candidate in python3.14 python3; do
    if command -v "${candidate}" >/dev/null 2>&1; then
      ver="$("${candidate}" -c 'import sys; print(f"{sys.version_info[0]}.{sys.version_info[1]}")')"
      if [[ "${ver}" == "3.14" ]]; then
        command -v "${candidate}"
        return 0
      fi
    fi
  done
  if ! command -v uv >/dev/null 2>&1; then
    curl -LsSf https://astral.sh/uv/install.sh | sh >&2
    export PATH="${HOME}/.local/bin:${PATH}"
  fi
  uv python install 3.14 >&2
  uv python find 3.14
}

PY="$(ensure_python314)"
echo "driver ${PY}"

python3 - "${MIN_RUST}" <<'PY'
import subprocess
import sys

want = tuple(int(part) for part in sys.argv[1].split("."))
line = subprocess.check_output(["rustc", "--version"], text=True).split()
got = tuple(int(part) for part in line[1].split(".")[:3])
if got < want:
    sys.exit(
        f"rustc {line[1]} is older than {sys.argv[1]}; "
        "Pyodide 314 needs that for wasm32-unknown-emscripten"
    )
print(f"rustc {line[1]}")
PY

rustup target add wasm32-unknown-emscripten

# uv's CPython is externally managed, and Ubuntu's resolvelib 1.0.1 is not generic.
BUILD_VENV="${ROOT}/.venv-pyodide"
if [[ ! -x "${BUILD_VENV}/bin/python" ]]; then
  "${PY}" -m venv "${BUILD_VENV}"
fi
"${BUILD_VENV}/bin/python" -m pip install -U pip \
  "pyodide-build==${PYODIDE_BUILD_VERSION}" \
  "maturin>=1.13.2,<2" \
  "resolvelib>=1.1"
export PATH="${BUILD_VENV}/bin:${PATH}"

pyodide xbuildenv install "${PYODIDE_VERSION}"
pyodide xbuildenv use "${PYODIDE_VERSION}"
got="$(pyodide xbuildenv version)"
if [[ "${got}" != "${PYODIDE_VERSION}" ]]; then
  echo "expected xbuildenv ${PYODIDE_VERSION}, got ${got}" >&2
  exit 1
fi
emscripten_version="$(pyodide config get emscripten_version)"
emscripten_version="${emscripten_version%\"}"
emscripten_version="${emscripten_version#\"}"
pyodide xbuildenv install-emscripten --version "${emscripten_version}"

mkdir -p dist
find dist -name 'rgsafemath-*-pyemscripten_*_wasm32.whl' -delete
# cargo test sets runner flags on this target. Those must not replace the
# side-module flags from the Pyodide cross-build environment.
unset CARGO_TARGET_WASM32_UNKNOWN_EMSCRIPTEN_RUSTFLAGS
echo "rustflags $(pyodide config get rustflags)"
# Default features are abi3 and par. Emscripten has neither.
# maturin reads this PEP 517 setting; a bare Cargo flag is not a config key.
pyodide build "${ROOT}" --outdir "${ROOT}/dist" \
  -C build-args=--no-default-features
find dist -name '*.whl' -print
