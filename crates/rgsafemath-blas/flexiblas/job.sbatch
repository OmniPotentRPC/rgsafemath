#!/usr/bin/env bash
#SBATCH --job-name=rgsm-blas-flexiblas
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=3G
#SBATCH --time=00:15:00
#SBATCH --partition=cpu
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
#
# Builds librgsafemath_blas and runs it behind FlexiBLAS, from C and from NumPy and SciPy.
#
#   sbatch crates/rgsafemath-blas/flexiblas/job.sbatch \
#     crates/rgsafemath-blas/flexiblas/job-config.env
#
# Submit from the repository root. Options on the sbatch command line replace the lines
# above, so another site passes its own partition, memory and time.

set -euo pipefail

CONFIG_FILE="${1:-crates/rgsafemath-blas/flexiblas/job-config.env}"
if [[ ! -f "${CONFIG_FILE}" ]]; then
  echo "Error: config file not found: ${CONFIG_FILE}" >&2
  exit 2
fi
# shellcheck source=/dev/null
source "${CONFIG_FILE}"

CPUS="${SLURM_CPUS_PER_TASK:-1}"
export CARGO_BUILD_JOBS="${CPUS}"
export CARGO_NET_OFFLINE=true
export CARGO_TARGET_DIR="${FLEXIBLAS_CARGO_TARGET}"
# The library links with the compiler of the modules, so it uses the C library of the
# programs that load it.
export RUSTFLAGS="-C linker=gcc"
export PYTHON="${FLEXIBLAS_PYTHON-python3}"

# The init script and the module command read variables that may be unset.
set +eu
# shellcheck source=/dev/null
source "${FLEXIBLAS_MODULE_INIT}"
module purge
for name in ${FLEXIBLAS_MODULES}; do
  module load "${name}"
done
set -eu
if [[ -n "${FLEXIBLAS_EXTRA_PATH:-}" ]]; then
  export PATH="${FLEXIBLAS_EXTRA_PATH}:${PATH}"
fi

SCRATCH_ROOT="${SLURM_TMPDIR:-${TMPDIR:-/tmp}}"
WORK_DIR="${SCRATCH_ROOT}/rgsm-blas-flexiblas-${SLURM_JOB_ID:-$$}"
RESULT_DIR="${OUTPUT_DIR}/${RUN_NAME}-${SLURM_JOB_ID:-local}"
mkdir -p "${WORK_DIR}" "${RESULT_DIR}" logs

# The output of the runs is kept, whatever the outcome.
cleanup() {
  local rc=$?
  cp -a "${WORK_DIR}/runs" "${RESULT_DIR}/" 2>/dev/null || true
  cp -a "${WORK_DIR}/check.build.log" "${RESULT_DIR}/" 2>/dev/null || true
  cp -a "${WORK_DIR}/stack.log" "${RESULT_DIR}/" 2>/dev/null || true
  if [[ ${rc} -ne 0 ]]; then
    echo "Job exited with code ${rc}; the output so far is in ${RESULT_DIR}" >&2
  fi
  rm -rf "${WORK_DIR}"
}
trap cleanup EXIT

{
  echo "commit: $(git rev-parse HEAD)"
  echo "compiler: $(gcc --version | head -n 1)"
  echo "rustc: $(rustc --version)"
  echo "cpu: $(grep -m 1 'model name' /proc/cpuinfo | cut -d: -f2- | xargs)"
  echo "modules: ${FLEXIBLAS_MODULES}"
} | tee "${RESULT_DIR}/provenance.txt"

cargo build --release --locked -p rgsafemath-blas
crates/rgsafemath-blas/flexiblas/run.sh "${CARGO_TARGET_DIR}/release" "${WORK_DIR}" |
  tee "${RESULT_DIR}/flexiblas.txt"
