# Shared setup for the WebAssembly check scripts.
# shellcheck shell=bash
set -euo pipefail

wasm_root() {
  local here
  here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
  (cd "${here}/.." && pwd)
}

wasm_target_dir() {
  local root
  root="$(wasm_root)"
  if [[ -n "${CARGO_TARGET_DIR:-}" ]]; then
    printf '%s\n' "${CARGO_TARGET_DIR}"
  else
    printf '%s\n' "${root}/target"
  fi
}

wasm_cargo_env() {
  if [[ -f /usr/local/cargo/env ]]; then
    # shellcheck disable=SC1091
    source /usr/local/cargo/env
  fi
  if [[ -f "${HOME}/.cargo/env" ]]; then
    # shellcheck disable=SC1091
    source "${HOME}/.cargo/env"
  fi
  export PATH="${HOME}/.local/bin:${PATH}"
}
