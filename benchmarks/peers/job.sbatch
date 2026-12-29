#!/usr/bin/env bash
#SBATCH --job-name=rgsm-peers
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=4G
#SBATCH --time=01:00:00
#SBATCH --partition=cpu
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
#
# Builds the peer arms and times them on one pinned core.
#
#   sbatch benchmarks/peers/job.sbatch benchmarks/peers/job-config.env
#
# Submit from the repository root. Options on the sbatch command line replace the lines
# above, so another site passes its own partition, memory and time.

set -euo pipefail

CONFIG_FILE="${1:-benchmarks/peers/job-config.env}"
if [[ ! -f "${CONFIG_FILE}" ]]; then
  echo "Error: config file not found: ${CONFIG_FILE}" >&2
  exit 2
fi
# Exported, because build.sh runs as a child and reads the same variables.
set -a
# shellcheck source=/dev/null
source "${CONFIG_FILE}"
set +a

# The build takes every CPU of the allocation. The timed libraries take PEER_THREADS.
CPUS="${SLURM_CPUS_PER_TASK:-1}"
THREADS="${PEER_THREADS:-1}"
if ((THREADS > CPUS)); then
  echo "Error: PEER_THREADS=${THREADS} exceeds the ${CPUS} CPUs of the allocation" >&2
  exit 2
fi
export CARGO_BUILD_JOBS="${CPUS}"
export OMP_NUM_THREADS="${THREADS}"
export OPENBLAS_NUM_THREADS="${THREADS}"
export BLIS_NUM_THREADS="${THREADS}"
export MKL_NUM_THREADS="${THREADS}"
export RAYON_NUM_THREADS="${THREADS}"
export OMP_PROC_BIND="${OMP_PROC_BIND:-close}"
export OMP_PLACES="${OMP_PLACES:-cores}"
export CARGO_NET_OFFLINE=true

# The init script and the module command read variables that may be unset.
set +eu
# shellcheck source=/dev/null
source "${PEER_MODULE_INIT}"
module purge
set -eu
if [[ -n "${PEER_EXTRA_PATH:-}" ]]; then
  export PATH="${PEER_EXTRA_PATH}:${PATH}"
fi

SCRATCH_ROOT="${SLURM_TMPDIR:-${TMPDIR:-/tmp}}"
WORK_DIR="${SCRATCH_ROOT}/rgsm-peers-${SLURM_JOB_ID:-$$}"
RESULT_DIR="${OUTPUT_DIR}/${RUN_NAME}-${SLURM_JOB_ID:-local}"
mkdir -p "${WORK_DIR}/arms" "${WORK_DIR}/out" "${RESULT_DIR}" logs

cleanup() {
  local rc=$?
  if [[ ${rc} -ne 0 ]]; then
    echo "Job exited with code ${rc}; diagnostics kept in ${RESULT_DIR}/failed" >&2
    mkdir -p "${RESULT_DIR}/failed"
    cp -a "${WORK_DIR}/out/." "${RESULT_DIR}/failed/" 2>/dev/null || true
  fi
  rm -rf "${WORK_DIR}"
}
trap cleanup EXIT

# Stage and build.
benchmarks/peers/build.sh "${WORK_DIR}/arms" 2>&1 | tee "${WORK_DIR}/out/build.log"
mapfile -t ARMS <"${WORK_DIR}/arms/arms.txt"

# The timed process stays on one CPU of the allocation. A scheduler that counts hardware
# threads as cores may give the two threads of a core to two jobs, so a CPU whose sibling
# threads all belong to this allocation comes first. The table records which case held.
expand_cpus() {
  local part
  for part in ${1//,/ }; do
    if [[ "${part}" == *-* ]]; then
      seq "${part%-*}" "${part#*-}"
    else
      echo "${part}"
    fi
  done
}
ALLOWED="$(taskset -cp $$ | sed 's/.*: //')"
mapfile -t CPU_LIST < <(expand_cpus "${ALLOWED}")
CORE="${CPU_LIST[0]}"
CORE_OWNED="no"
for cpu in "${CPU_LIST[@]}"; do
  siblings="$(cat "/sys/devices/system/cpu/cpu${cpu}/topology/thread_siblings_list" 2>/dev/null || echo "${cpu}")"
  owned="yes"
  for other in $(expand_cpus "${siblings}"); do
    [[ " ${CPU_LIST[*]} " == *" ${other} "* ]] || owned="no"
  done
  if [[ "${owned}" == "yes" ]]; then
    CORE="${cpu}"
    CORE_OWNED="yes"
    break
  fi
done
CORE_SIBLINGS="$(cat "/sys/devices/system/cpu/cpu${CORE}/topology/thread_siblings_list" 2>/dev/null || echo unknown)"

# Largest memory use of the job so far, from the control group of this script.
memory_peak() {
  local dir
  dir="/sys/fs/cgroup$(sed -n 's/^0:://p' /proc/self/cgroup 2>/dev/null)"
  while [[ "${dir}" != "/sys/fs/cgroup" && "${dir}" == /sys/fs/cgroup/* && ! -r "${dir}/memory.peak" ]]; do
    dir="${dir%/*}"
  done
  cat "${dir}/memory.peak" 2>/dev/null || echo unknown
}

{
  echo "=== provenance ==="
  echo "utc_start     : $(date -u +%Y-%m-%dT%H:%M:%SZ)"
  echo "slurm_job_id  : ${SLURM_JOB_ID:-local}"
  echo "hostname      : $(hostname)"
  echo "cpu           : $(lscpu | sed -n 's/^Model name: *//p' | head -1)"
  echo "kernel        : $(uname -r)"
  echo "governor      : $(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor 2>/dev/null || echo unknown)"
  echo "cpus_per_task : ${CPUS}"
  echo "allowed_cpus  : ${ALLOWED}"
  echo "timed_cpu     : ${CORE}"
  echo "core_threads  : ${CORE_SIBLINGS}"
  echo "core_owned    : ${CORE_OWNED}"
  echo "build_mem_peak: $(memory_peak)"
  echo "threads       : ${THREADS}"
  echo "config_file   : ${CONFIG_FILE}"
  echo "peer_args     : ${PEER_ARGS:-}"
  echo "git_commit    : $(git rev-parse HEAD 2>/dev/null || echo unknown)"
  echo "git_changed   : $(git status --porcelain --untracked-files=no 2>/dev/null | wc -l)"
  echo "toolchain     : $(paste -sd";" "${WORK_DIR}/arms/toolchain.txt")"
  echo "load_start    : $(cut -d' ' -f1-3 /proc/loadavg)"
  echo "=================="
} | tee "${WORK_DIR}/out/provenance.txt"

# Validate: every arm loads and answers before the long run starts.
taskset -c "${CORE}" "${WORK_DIR}/arms/bench_peers" -k dot,gemm -s 64 -b 20 "${ARMS[@]}" \
  >"${WORK_DIR}/out/smoke.tsv"

# Execute.
# shellcheck disable=SC2086
taskset -c "${CORE}" "${WORK_DIR}/arms/bench_peers" ${PEER_ARGS:-} "${ARMS[@]}" \
  >"${WORK_DIR}/out/peers.tsv"

{
  echo "load_end      : $(cut -d' ' -f1-3 /proc/loadavg)"
  echo "job_mem_peak  : $(memory_peak)"
  echo "utc_end       : $(date -u +%Y-%m-%dT%H:%M:%SZ)"
} | tee -a "${WORK_DIR}/out/provenance.txt"

# Persist, with the digests of the binaries that ran.
(cd "${WORK_DIR}/arms" && sha256sum bench_peers ./*.so >"${WORK_DIR}/out/binaries.sha256")
cp -a "${WORK_DIR}/out/." "${RESULT_DIR}/"
(cd "${RESULT_DIR}" && sha256sum -- *.tsv *.txt *.log binaries.sha256 >SHA256SUMS.txt)
echo "results in ${RESULT_DIR}"
