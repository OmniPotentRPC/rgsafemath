#!/usr/bin/env bash
#SBATCH --job-name=rgsm-blas-conformance
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=3G
#SBATCH --time=00:20:00
#SBATCH --partition=cpu
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
#
# Builds librgsafemath_blas and runs the testers of the reference BLAS and CBLAS against
# it.
#
#   sbatch crates/rgsafemath-blas/conformance/job.sbatch \
#     crates/rgsafemath-blas/conformance/job-config.env
#
# Submit from the repository root, after fetch.sh has run where the network is. Options on
# the sbatch command line replace the lines above, so another site passes its own
# partition, memory and time.

set -euo pipefail

CONFIG_FILE="${1:-crates/rgsafemath-blas/conformance/job-config.env}"
if [[ ! -f "${CONFIG_FILE}" ]]; then
  echo "Error: config file not found: ${CONFIG_FILE}" >&2
  exit 2
fi
# shellcheck source=/dev/null
source "${CONFIG_FILE}"

CPUS="${SLURM_CPUS_PER_TASK:-1}"
export CARGO_BUILD_JOBS="${CPUS}"
export CARGO_NET_OFFLINE=true
export CARGO_TARGET_DIR="${CONFORMANCE_CARGO_TARGET}"
# The library links with the compiler of the module, as the testers do, so both use one
# C library.
export RUSTFLAGS="-C linker=gcc"
export JOBS="${CPUS}"

# The init script and the module command read variables that may be unset.
set +eu
# shellcheck source=/dev/null
source "${CONFORMANCE_MODULE_INIT}"
module purge
module load "${CONFORMANCE_GCC_MODULE}"
if [[ -n "${CONFORMANCE_RUST_MODULE:-}" ]]; then
  module load "${CONFORMANCE_RUST_MODULE}"
fi
set -eu
if [[ -n "${CONFORMANCE_EXTRA_PATH:-}" ]]; then
  export PATH="${CONFORMANCE_EXTRA_PATH}:${PATH}"
fi

SCRATCH_ROOT="${SLURM_TMPDIR:-${TMPDIR:-/tmp}}"
WORK_DIR="${SCRATCH_ROOT}/rgsm-blas-conformance-${SLURM_JOB_ID:-$$}"
RESULT_DIR="${OUTPUT_DIR}/${RUN_NAME}-${SLURM_JOB_ID:-local}"
mkdir -p "${WORK_DIR}" "${RESULT_DIR}" logs

# The output of the testers and the logs of the links are kept, whatever the outcome.
cleanup() {
  local rc=$?
  mkdir -p "${RESULT_DIR}/programs"
  cp -a "${WORK_DIR}/runs" "${RESULT_DIR}/" 2>/dev/null || true
  cp -a "${WORK_DIR}"/programs/*.log "${RESULT_DIR}/programs/" 2>/dev/null || true
  cp -a "${WORK_DIR}/reference-build.log" "${RESULT_DIR}/" 2>/dev/null || true
  if [[ ${rc} -ne 0 ]]; then
    echo "Job exited with code ${rc}; the output so far is in ${RESULT_DIR}" >&2
  fi
  rm -rf "${WORK_DIR}"
}
trap cleanup EXIT

{
  echo "commit: $(git rev-parse HEAD)"
  echo "compiler: $(gfortran --version | head -n 1)"
  echo "rustc: $(rustc --version)"
  echo "cpu: $(grep -m 1 'model name' /proc/cpuinfo | cut -d: -f2- | xargs)"
  echo "reference: ${CONFORMANCE_LAPACK_SOURCE}"
} | tee "${RESULT_DIR}/provenance.txt"

cargo build --release --locked -p rgsafemath-blas
crates/rgsafemath-blas/conformance/run.sh "${CONFORMANCE_LAPACK_SOURCE}" "${WORK_DIR}" \
  "${CARGO_TARGET_DIR}/release" | tee "${RESULT_DIR}/conformance.txt"
