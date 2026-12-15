#!/usr/bin/env bash
set -euo pipefail
ROOT="${HOME}/rgsafemath_etp"
REPO="${ROOT}/rgsafemath"
RES="${ROOT}/results_v2"
mkdir -p "${RES}"
git -C "${REPO}" pull --ff-only

PLUG="${REPO}/integrations/gpridge/rgsafemath_gpr_training_product.cu"
DRV="${REPO}/integrations/gpridge/bench_gpridge_cholesky.cpp"

echo "=== [1/2] Build & run gpridge TrainingProduct WITH vs WITHOUT rgsafemath on NVIDIA L40S (j20n3) ==="
srun -p tutti -w j20n3 --gres=gpu:1 -t 00:08:00 -c 8 --mem=24G bash -c "
  set -euo pipefail
  /usr/local/cuda/bin/nvcc -O3 -std=c++17 --fmad=false -Xcompiler -fPIC -shared \
    -gencode arch=compute_89,code=sm_89 \
    -Xlinker -rpath,'${ROOT}/lib' \
    '${PLUG}' -o '${ROOT}/librgsafemath_gpr_training_product_cuda.so' -lcublas
  g++ -O3 -std=c++17 -ffp-contract=off -I/usr/local/cuda/include \
    '${DRV}' -o '${ROOT}/bench_gpridge_cuda' \
    -L/usr/local/cuda/lib64 -Wl,-rpath,'${ROOT}/lib' -Wl,-rpath,/usr/local/cuda/lib64 -lcudart -lcublas -ldl
  '${ROOT}/bench_gpridge_cuda' '${ROOT}/librgsafemath_gpr_training_product_cuda.so' > '${RES}/gpridge_l40s_j20n3.json'
"
echo "GPRIDGE_L40S_DONE"

echo "=== [2/2] Build & run gpridge TrainingProduct WITH vs WITHOUT rgsafemath on AMD MI210 (j14n2) ==="
srun -p tutti -w j14n2 --gres=gpu:1 -t 00:08:00 -c 8 --mem=24G bash -c "
  set -euo pipefail
  /opt/rocm/bin/hipcc -O3 -std=c++17 -ffp-contract=off -fPIC -shared --offload-arch=gfx90a -x hip \
    '${PLUG}' -o '${ROOT}/librgsafemath_gpr_training_product_hip.so' -lhipblas
  /opt/rocm/bin/hipcc -O3 -std=c++17 -ffp-contract=off -DRGSM_HIP=1 \
    '${DRV}' -o '${ROOT}/bench_gpridge_hip' -lhipblas -ldl
  '${ROOT}/bench_gpridge_hip' '${ROOT}/librgsafemath_gpr_training_product_hip.so' > '${RES}/gpridge_mi210_j14n2.json'
"
echo "GPRIDGE_MI210_DONE"
