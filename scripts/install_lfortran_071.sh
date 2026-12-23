#!/usr/bin/env bash
# Install conda-forge LFortran 0.71.0 for the WebAssembly Fortran test.
# scripts/check_wasm_abi.sh looks at ${HOME}/.local/lfortran/bin/lfortran
# before a distro compiler that has no wasm32 target.
set -euo pipefail

prefix="${LFORTRAN_PREFIX:-${HOME}/.local/lfortran}"
bin="${prefix}/bin/lfortran"
runtime="${prefix}/share/lfortran/lib/lfortran_runtime_wasm_emcc.o"

ready() {
  [[ -x "${bin}" && -f "${runtime}" ]] || return 1
  local version targets
  version="$("${bin}" --version)"
  [[ "${version}" == *"0.71.0"* ]] || return 1
  targets="$("${bin}" --print-targets)"
  [[ "${targets}" == *"wasm32"* ]]
}

if ready; then
  echo "LFortran 0.71.0 is already installed at ${bin}"
  "${bin}" --version
  exit 0
fi

mamba_dir="${TMPDIR:-/tmp}/micromamba-bin"
mkdir -p "${mamba_dir}"
mamba="${mamba_dir}/micromamba"
if [[ ! -x "${mamba}" ]]; then
  curl -LsSf \
    "https://github.com/mamba-org/micromamba-releases/releases/download/2.10.0-1/micromamba-linux-64" \
    -o "${mamba}"
  chmod +x "${mamba}"
fi

export MAMBA_ROOT_PREFIX="${mamba_dir}/root"
mkdir -p "${MAMBA_ROOT_PREFIX}"
"${mamba}" create -y -p "${prefix}" -c conda-forge lfortran=0.71.0

if ! ready; then
  echo "LFortran 0.71.0 did not land at ${bin}" >&2
  exit 1
fi
"${bin}" --version
echo "LFortran runtime ${runtime}"
