#!/usr/bin/env bash
#SBATCH --job-name=rgsm-h100-v2
#SBATCH --partition=gpu_h100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --gpus=1
#SBATCH --mem=64G
#SBATCH --time=00:10:00
#SBATCH --output=rgsm_h100_v2_%j.out

set -euo pipefail
module purge
module load 2025 || module load 2024
module load CUDA/12.6.0 || module load CUDA/12.4.0 || module load CUDA

ROOT="${HOME}/rgsafemath_snellius"
REPO="${ROOT}/rgsafemath"
RES="${ROOT}/results_v2"
mkdir -p "${RES}"

if [ ! -d "${REPO}" ]; then
  git clone --depth 1 https://github.com/OmniPotentRPC/rgsafemath.git "${REPO}"
else
  git -C "${REPO}" pull --ff-only
fi

SRC="${REPO}/integrations/gpu_ozaki/rgsafemath_ozaki2_v2_gpu.cu"
PWR="${REPO}/integrations/gpu_ozaki/measure_power.sh"

nvcc -O3 -std=c++17 --fmad=false \
  -gencode arch=compute_90,code=sm_90 \
  "${SRC}" -o "${ROOT}/rgsafemath_ozaki2_v2_h100" -lcublas

"${ROOT}/rgsafemath_ozaki2_v2_h100" > "${RES}/v2_h100_snellius.json"
"${PWR}" nvidia "${ROOT}/rgsafemath_ozaki2_v2_h100" 8192 native 40 >  "${RES}/v2_h100_power.jsonl"
"${PWR}" nvidia "${ROOT}/rgsafemath_ozaki2_v2_h100" 8192 14     80 >> "${RES}/v2_h100_power.jsonl"
"${PWR}" nvidia "${ROOT}/rgsafemath_ozaki2_v2_h100" 8192 10    100 >> "${RES}/v2_h100_power.jsonl"
echo "SNELLIUS_H100_V2_DONE"
