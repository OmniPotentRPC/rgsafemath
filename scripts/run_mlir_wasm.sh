#!/usr/bin/env bash
# Lower the MLIR kernels to LLVM IR for wasm32-unknown-emscripten and run them.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "${ROOT}"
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

if [[ ! -f target/release/librgsafemath.a ]]; then
  cargo build --locked --release -p rgsafemath-capi --no-default-features
fi
if [[ ! -f target/wasm32-unknown-emscripten/release/librgsafemath.a ]]; then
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

python3 - "${ROOT}/integrations/mlir/rgsafemath_kernels.mlir" "${LOG}/kernels.mlir" "${layout}" <<'PY'
import pathlib, sys
src, dest, layout = sys.argv[1:]
text = pathlib.Path(src).read_text(encoding="utf-8")
old = "module {"
if old not in text:
    raise SystemExit("module header not found")
repl = (
    'module attributes {llvm.target_triple = "wasm32-unknown-emscripten", '
    'llvm.data_layout = "' + layout + '"} {'
)
text = text.replace(old, repl, 1)
# wasm32 size_t is i32. The pack entry the C driver calls still takes i64.
old_decl = """  func.func private @rgsafemath_repro_sum(!llvm.ptr, i64) -> f64
  func.func private @rgsafemath_dot2(!llvm.ptr, !llvm.ptr, i64) -> f64
  func.func private @rgsafemath_log_sum_exp_certified(!llvm.ptr, i64) -> f64
"""
new_decl = """  func.func private @rgsafemath_repro_sum(!llvm.ptr, i32) -> f64
  func.func private @rgsafemath_dot2(!llvm.ptr, !llvm.ptr, i32) -> f64
  func.func private @rgsafemath_log_sum_exp_certified(!llvm.ptr, i32) -> f64
"""
old_body = """    %rs = func.call @rgsafemath_repro_sum(%xptr, %n) : (!llvm.ptr, i64) -> f64
    %dp = func.call @rgsafemath_dot2(%xptr, %yptr, %n) : (!llvm.ptr, !llvm.ptr, i64) -> f64
    %lse = func.call @rgsafemath_log_sum_exp_certified(%yptr, %n) : (!llvm.ptr, i64) -> f64
"""
new_body = """    %nw = arith.trunci %n : i64 to i32
    %rs = func.call @rgsafemath_repro_sum(%xptr, %nw) : (!llvm.ptr, i32) -> f64
    %dp = func.call @rgsafemath_dot2(%xptr, %yptr, %nw) : (!llvm.ptr, !llvm.ptr, i32) -> f64
    %lse = func.call @rgsafemath_log_sum_exp_certified(%yptr, %nw) : (!llvm.ptr, i32) -> f64
"""
if old_decl not in text or old_body not in text:
    raise SystemExit("wasm size_t rewrite did not match the MLIR")
text = text.replace(old_decl, new_decl, 1).replace(old_body, new_body, 1)
pathlib.Path(dest).write_text(text, encoding="utf-8")
PY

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
  target/wasm32-unknown-emscripten/release/librgsafemath.a \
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
  target/release/librgsafemath.a -lm \
  -o "${LOG}/mlir_native" >"${LOG}/native-link.txt" 2>&1
"${LOG}/mlir_native" | tee "${LOG}/mlir-native.json"

python3 - "${LOG}/mlir-wasm.json" "${LOG}/mlir-native.json" <<'PY'
import json, pathlib, struct, sys

def load(path):
    text = pathlib.Path(path).read_text(encoding="utf-8").strip().splitlines()[-1]
    return json.loads(text)

def bits(value):
    return struct.pack("<d", float(value)).hex()

wasm = load(sys.argv[1])
native = load(sys.argv[2])
if not wasm.get("mlir_ok") or not native.get("mlir_ok"):
    raise SystemExit(f"mlir_ok wasm={wasm.get('mlir_ok')} native={native.get('mlir_ok')}")
for key in ("mlir_cert_rate", "mlir_cert_pack"):
    if bits(wasm[key]) != bits(native[key]):
        raise SystemExit(f"{key} wasm {wasm[key]} native {native[key]}")
print("mlir wasm certified kernels match native")
print(f"mlir_cert_rate {bits(wasm['mlir_cert_rate'])}")
print(f"mlir_cert_pack {bits(wasm['mlir_cert_pack'])}")
PY
