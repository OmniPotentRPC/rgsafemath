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
  echo "rustup is required to install the wasm targets" >&2
  exit 1
fi

# pyodide-build copies the target sysconfig into lib/pythonX.Y of the
# isolated build env. That path only matches when the driver is CPython 3.14.
# The interpreter comes from this environment. The script does not download one.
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
  echo "CPython 3.14 is required to drive pyodide-build ${PYODIDE_BUILD_VERSION}." >&2
  echo "Pyodide 314 uses that sysconfig path. Provide python3.14 in this environment." >&2
  exit 1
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

rustup target add wasm32-unknown-unknown wasm32-unknown-emscripten

# `par` stays available on wasm. Rayon is not linked there. The loops run on
# std::thread when atomics are enabled, and in order otherwise.
require_par() {
  local target="$1"
  local log="${ROOT}/dist/par-${target}.log"
  mkdir -p "${ROOT}/dist"
  if ! cargo check --locked -p rgsafemath-core --target "${target}" --features par >"${log}" 2>&1; then
    echo "feature par did not build on ${target}" >&2
    cat "${log}" >&2
    exit 1
  fi
  echo "par builds on ${target}"
}
require_par wasm32-unknown-unknown
require_par wasm32-unknown-emscripten

echo "wasm32-unknown-unknown core (std)"
cargo build --locked --release -p rgsafemath-core --target wasm32-unknown-unknown
echo "wasm32-unknown-unknown core (no_std)"
cargo build --locked --release -p rgsafemath-core --target wasm32-unknown-unknown --no-default-features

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
base="$(pyodide config get rustflags)"
base="${base%\"}"
base="${base#\"}"
# pyodide's variable replaces .cargo/config.toml, so simd128 has to be repeated.
export CARGO_TARGET_WASM32_UNKNOWN_EMSCRIPTEN_RUSTFLAGS="${base} -C target-feature=+simd128"
echo "rustflags ${CARGO_TARGET_WASM32_UNKNOWN_EMSCRIPTEN_RUSTFLAGS}"
# Default features are abi3 and par. The wheel leaves both off.
# A pthread side module does not load in Pyodide. abi3 would not widen the tag.
# maturin reads this PEP 517 setting; a bare Cargo flag is not a config key.
pyodide build "${ROOT}" --outdir "${ROOT}/dist" \
  -C build-args=--no-default-features

wheel="$(find dist -name 'rgsafemath-*-cp314-cp314-pyemscripten_2026_0_wasm32.whl' -print -quit)"
if [[ -z "${wheel}" ]]; then
  echo "no cp314-cp314-pyemscripten_2026_0_wasm32 wheel in dist/" >&2
  find dist -name '*.whl' -print >&2
  exit 1
fi
echo "wheel ${wheel}"
