#!/usr/bin/env bash
set -euo pipefail
# Verified SURF ETP LIZA v2 campaign runner (L40S, Titan RTX, AMD MI210, Intel Emerald Rapids AMX)
ROOT="${HOME}/rgsafemath_etp"
REPO="${ROOT}/rgsafemath"
RES="${ROOT}/results_v2"
mkdir -p "${RES}" "${ROOT}/lib"

git -C "${REPO}" pull --ff-only
SRC="${REPO}/integrations/gpu_ozaki/rgsafemath_ozaki2_v2_gpu.cu"
AMX="${REPO}/integrations/gpu_ozaki/rgsafemath_amx_ozaki2.cc"
PWR="${REPO}/integrations/gpu_ozaki/measure_power.sh"

echo "=== [1/4] Compile CUDA fatbin & run v2 + power on NVIDIA L40S (j20n3) ==="
srun -p tutti -w j20n3 --gres=gpu:1 -t 00:12:00 -c 8 --mem=32G bash -c "
  set -e
  cp -L /usr/local/cuda/lib64/libcublas.so.12 /usr/local/cuda/lib64/libcublasLt.so.12 '${ROOT}/lib/'
  /usr/local/cuda/bin/nvcc -O3 -std=c++17 --fmad=false \
    -gencode arch=compute_75,code=sm_75 \
    -gencode arch=compute_89,code=sm_89 \
    -gencode arch=compute_90,code=sm_90 \
    -Xlinker -rpath,'${ROOT}/lib' \
    '${SRC}' -o '${ROOT}/rgsafemath_ozaki2_v2_cuda' -lcublas
  '${ROOT}/rgsafemath_ozaki2_v2_cuda' > '${RES}/v2_l40s_j20n3.json'
  '${PWR}' nvidia '${ROOT}/rgsafemath_ozaki2_v2_cuda' 8192 native 5  >  '${RES}/v2_l40s_power.jsonl'
  '${PWR}' nvidia '${ROOT}/rgsafemath_ozaki2_v2_cuda' 8192 14     50 >> '${RES}/v2_l40s_power.jsonl'
  '${PWR}' nvidia '${ROOT}/rgsafemath_ozaki2_v2_cuda' 8192 12     60 >> '${RES}/v2_l40s_power.jsonl'
  '${PWR}' nvidia '${ROOT}/rgsafemath_ozaki2_v2_cuda' 8192 10     70 >> '${RES}/v2_l40s_power.jsonl'
"
echo "L40S_V2_DONE"

echo "=== [2/4] Run v2 + power on NVIDIA TITAN RTX (j14n4) ==="
srun -p tutti -w j14n4 --gres=gpu:1 -t 00:12:00 -c 8 --mem=32G bash -c "
  set -e
  '${ROOT}/rgsafemath_ozaki2_v2_cuda' > '${RES}/v2_titanrtx_j14n4.json'
  '${PWR}' nvidia '${ROOT}/rgsafemath_ozaki2_v2_cuda' 4096 native 16 >  '${RES}/v2_titanrtx_power.jsonl'
  '${PWR}' nvidia '${ROOT}/rgsafemath_ozaki2_v2_cuda' 4096 14     40 >> '${RES}/v2_titanrtx_power.jsonl'
  '${PWR}' nvidia '${ROOT}/rgsafemath_ozaki2_v2_cuda' 4096 10     60 >> '${RES}/v2_titanrtx_power.jsonl'
"
echo "TITANRTX_V2_DONE"

echo "=== [3/4] Compile HIP & run v2 + power on AMD Instinct MI210 (j14n2) ==="
srun -p tutti -w j14n2 --gres=gpu:1 -t 00:12:00 -c 8 --mem=32G bash -c "
  set -e
  /opt/rocm/bin/hipcc -O3 -std=c++17 --offload-arch=gfx90a -ffp-contract=off -x hip \
    '${SRC}' -o '${ROOT}/rgsafemath_ozaki2_v2_hip' -lhipblas
  '${ROOT}/rgsafemath_ozaki2_v2_hip' > '${RES}/v2_mi210_j14n2.json'
  '${PWR}' amd '${ROOT}/rgsafemath_ozaki2_v2_hip' 8192 native 80 >  '${RES}/v2_mi210_power.jsonl'
  '${PWR}' amd '${ROOT}/rgsafemath_ozaki2_v2_hip' 8192 14     16 >> '${RES}/v2_mi210_power.jsonl'
"
echo "MI210_V2_DONE"

echo "=== [4/4] Compile & run Theorem 5 Intel AMX INT8 Ozaki-II on Emerald Rapids 32 cores (j20n3) ==="
srun -p tutti -w j20n3 -t 00:10:00 -c 32 --mem=32G bash -c "
  set -e
  export OMP_NUM_THREADS=32 OMP_PROC_BIND=close OMP_PLACES=cores
  g++ -O3 -std=c++17 -fopenmp -mamx-tile -mamx-int8 -mavx512f -ffp-contract=off \
    '${AMX}' -o '${ROOT}/rgsafemath_amx_ozaki2'
  '${ROOT}/rgsafemath_amx_ozaki2' > '${RES}/v2_amx_emeraldrapids_j20n3.json'
"
echo "AMX_V2_DONE"
