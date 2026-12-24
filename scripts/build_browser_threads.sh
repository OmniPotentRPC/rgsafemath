#!/usr/bin/env bash
# Main-module pthread build. The Pyodide wheel stays single-threaded.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT}"

if [[ -f /usr/local/cargo/env ]]; then
  # shellcheck disable=SC1091
  source /usr/local/cargo/env
fi
if [[ -f "${HOME}/.cargo/env" ]]; then
  # shellcheck disable=SC1091
  source "${HOME}/.cargo/env"
fi
export PATH="${HOME}/.local/bin:${PATH}"

if ! command -v emcc >/dev/null 2>&1; then
  pyodide_bin="${ROOT}/.venv-pyodide/bin/pyodide"
  if [[ ! -x "${pyodide_bin}" ]]; then
    echo "emcc is not on PATH and ${pyodide_bin} is missing" >&2
    exit 1
  fi
  emdir="$("${pyodide_bin}" config get emscripten_dir)"
  emdir="${emdir%\"}"
  emdir="${emdir#\"}"
  export PATH="${emdir}:${PATH}"
fi

rustup toolchain install nightly --target wasm32-unknown-emscripten --component rust-src

OUT="${ROOT}/dist/browser-threads"
mkdir -p "${OUT}"
DIR="${ROOT}/target/wasm-browser-threads"

CARGO_TARGET_WASM32_UNKNOWN_EMSCRIPTEN_LINKER=emcc \
CARGO_TARGET_WASM32_UNKNOWN_EMSCRIPTEN_RUSTFLAGS="-C panic=abort -C target-feature=+simd128,+atomics,+bulk-memory,+mutable-globals -C link-arg=-sSIDE_MODULE=2" \
  cargo +nightly build -Z build-std=std,panic_unwind --locked --release -p rgsafemath-capi \
    --target wasm32-unknown-emscripten \
    --target-dir "${DIR}"

LIB="${DIR}/wasm32-unknown-emscripten/release/librgsafemath.a"
emcc -O2 -pthread -std=c11 -Iinclude \
  -sALLOW_MEMORY_GROWTH=1 -sEXIT_RUNTIME=1 -sSTACK_SIZE=8388608 \
  -sPROXY_TO_PTHREAD -sPTHREAD_POOL_SIZE=4 -sPTHREAD_POOL_SIZE_STRICT=4 \
  wasm/browser_threads.c "${LIB}" \
  -o "${OUT}/browser_threads.js"

node "${OUT}/browser_threads.js" | tee "${OUT}/browser_threads.txt"
grep -q 'workers [2-9]' "${OUT}/browser_threads.txt"
grep -q 'dot2 3ff0000000000000' "${OUT}/browser_threads.txt"
echo "browser threads ran"
