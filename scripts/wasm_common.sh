# Shared setup for the WebAssembly check scripts.
# shellcheck shell=bash
set -euo pipefail

wasm_root() {
  local here
  here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
  (cd "${here}/.." && pwd)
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
