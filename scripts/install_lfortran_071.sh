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
# micromamba 2.10.0-1 linux-64, from micromamba-linux-64.sha256 on that release.
micromamba_sha256="73ffc9f5294c552c6abf3c647a014e3076a19e6dccd01286302e923a1cba9d1d"
micromamba_url="https://github.com/mamba-org/micromamba-releases/releases/download/2.10.0-1/micromamba-linux-64"
mamba_ok() {
  [[ -x "${mamba}" ]] || return 1
  echo "${micromamba_sha256}  ${mamba}" | sha256sum -c -
}
if ! mamba_ok; then
  tmp="$(mktemp)"
  curl -LsSf "${micromamba_url}" -o "${tmp}"
  echo "${micromamba_sha256}  ${tmp}" | sha256sum -c -
  mv "${tmp}" "${mamba}"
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
