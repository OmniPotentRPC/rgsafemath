#!/usr/bin/env bash
# Lower the MLIR kernels to LLVM IR for wasm32-unknown-emscripten and run them.
set -euo pipefail
# shellcheck source=SCRIPTDIR/wasm_common.sh
source "$(dirname "${BASH_SOURCE[0]}")/wasm_common.sh"
ROOT="$(wasm_root)"
cd "${ROOT}" || exit 1
wasm_cargo_env
LOG="${MLIR_LOG_DIR:-${ROOT}/dist/mlir-wasm}"
mkdir -p "${LOG}"

mlir_opt=""
mlir_translate=""
for candidate in mlir-opt mlir-opt-18; do
  if command -v "${candidate}" >/dev/null 2>&1; then
    mlir_opt="${candidate}"
    break
  fi
done
for candidate in mlir-translate mlir-translate-18; do
  if command -v "${candidate}" >/dev/null 2>&1; then
    mlir_translate="${candidate}"
    break
  fi
done
if [[ -z "${mlir_opt}" || -z "${mlir_translate}" ]]; then
  printf '%s\n' "missing mlir-opt or mlir-translate" >&2
  exit 1
fi
for tool in emcc em++ node clang llc-18; do
  if ! command -v "${tool}" >/dev/null 2>&1; then
    printf '%s\n' "missing ${tool}" >&2
    exit 1
  fi
done

TARGET_DIR="$(wasm_target_dir)"
if [[ ! -f "${TARGET_DIR}/release/librgsafemath.a" ]]; then
  cargo build --locked --release -p rgsafemath-capi --no-default-features
fi
if [[ ! -f "${TARGET_DIR}/wasm32-unknown-emscripten/release/librgsafemath.a" ]]; then
  # SIDE_MODULE=2 is the cdylib link. The static archive is what emcc links below.
  CARGO_TARGET_WASM32_UNKNOWN_EMSCRIPTEN_RUSTFLAGS="-C target-feature=+simd128 -C link-arg=-sSIDE_MODULE=2" \
    cargo build --locked --release -p rgsafemath-capi --no-default-features \
    --target wasm32-unknown-emscripten
fi

printf 'void rgs_layout(void) {}\n' >"${LOG}/layout.c"
layout="$(clang --target=wasm32-unknown-emscripten -emit-llvm -S "${LOG}/layout.c" -o - \
  | sed -n 's/^target datalayout = "\(.*\)"$/\1/p' | head -n 1)"
if [[ -z "${layout}" ]]; then
  layout="e-m:e-p:32:32-p10:8:8-p20:8:8-i64:64-n32:64-S128-ni:1:10:20"
fi

python3 scripts/wasm_checks.py mlir-rewrite \
  "${ROOT}/integrations/mlir/rgsafemath_kernels.mlir" "${LOG}/kernels.mlir" "${layout}"

# index stays i64 so the published C driver (int64_t sizes) still matches.
# Pointers follow the wasm32 data layout.
"${mlir_opt}" "${LOG}/kernels.mlir" \
  --convert-scf-to-cf \
  --convert-cf-to-llvm \
  --convert-math-to-llvm \
  --finalize-memref-to-llvm="index-bitwidth=64" \
  --convert-func-to-llvm="index-bitwidth=64" \
  --reconcile-unrealized-casts \
  -o "${LOG}/kernels.mlir.llvm" >"${LOG}/mlir-opt.txt" 2>&1

"${mlir_translate}" --mlir-to-llvmir "${LOG}/kernels.mlir.llvm" \
  -o "${LOG}/kernels.ll" >"${LOG}/mlir-translate.txt" 2>&1

if ! grep -q 'wasm32-unknown-emscripten' "${LOG}/kernels.ll"; then
  printf '%s\n' "LLVM IR is not wasm32-unknown-emscripten" >&2
  exit 1
fi

llc-18 -mtriple=wasm32-unknown-emscripten -filetype=obj \
  "${LOG}/kernels.ll" -o "${LOG}/kernels.o" >"${LOG}/llc.txt" 2>&1

emcc -O2 -std=c11 -Iinclude \
  integrations/mlir/test_mlir_rgsafemath.c "${LOG}/kernels.o" \
  "${TARGET_DIR}/wasm32-unknown-emscripten/release/librgsafemath.a" \
  -sALLOW_MEMORY_GROWTH=1 -sEXIT_RUNTIME=1 -sSTACK_SIZE=8388608 \
  -o "${LOG}/mlir.js" >"${LOG}/link.txt" 2>&1
node "${LOG}/mlir.js" | tee "${LOG}/mlir-wasm.json"

# Host lowering uses the default 64-bit data layout and the same index width.
"${mlir_opt}" "${ROOT}/integrations/mlir/rgsafemath_kernels.mlir" \
  --convert-scf-to-cf \
  --convert-cf-to-llvm \
  --convert-math-to-llvm \
  --finalize-memref-to-llvm="index-bitwidth=64" \
  --convert-func-to-llvm="index-bitwidth=64" \
  --reconcile-unrealized-casts \
  -o "${LOG}/kernels-host.mlir.llvm" >"${LOG}/mlir-opt-host.txt" 2>&1
"${mlir_translate}" --mlir-to-llvmir "${LOG}/kernels-host.mlir.llvm" \
  -o "${LOG}/kernels-host.ll" >"${LOG}/mlir-translate-host.txt" 2>&1
llc-18 -filetype=obj "${LOG}/kernels-host.ll" -o "${LOG}/kernels-host.o"
clang -O2 -std=c11 -Iinclude \
  integrations/mlir/test_mlir_rgsafemath.c "${LOG}/kernels-host.o" \
  "${TARGET_DIR}/release/librgsafemath.a" -lm \
  -o "${LOG}/mlir_native" >"${LOG}/native-link.txt" 2>&1
"${LOG}/mlir_native" | tee "${LOG}/mlir-native.json"

python3 scripts/wasm_checks.py mlir-match \
  "${LOG}/mlir-wasm.json" "${LOG}/mlir-native.json"
