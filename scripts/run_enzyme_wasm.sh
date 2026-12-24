#!/usr/bin/env bash
# Differentiate integrations/enzyme/test_enzyme_ad.cpp for wasm32 and run it.
# Compare the printed derivatives with a native Enzyme run of the same test.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "${ROOT}"
LOG="${ENZYME_LOG_DIR:-${ROOT}/dist/enzyme-wasm}"
mkdir -p "${LOG}"

for tool in emcc em++ node clang++-18 opt-18 llc-18 llvm-dis-18 llvm-as-18; do
  if ! command -v "${tool}" >/dev/null 2>&1; then
    printf '%s\n' "missing ${tool}" >&2
    exit 1
  fi
done

plugin="${ENZYME_PLUGIN:-${HOME}/.local/lib/LLVMEnzyme-18.so}"
clang_plugin="${ENZYME_CLANG_PLUGIN:-${HOME}/.local/lib/ClangEnzyme-18.so}"
if [[ ! -f "${plugin}" || ! -f "${clang_plugin}" ]]; then
  plugin="$(bash "${ROOT}/scripts/install_enzyme_llvm18.sh")"
  clang_plugin="$(dirname "${plugin}")/ClangEnzyme-18.so"
fi
if [[ ! -f "${plugin}" || ! -f "${clang_plugin}" ]]; then
  printf '%s\n' "Enzyme plugins are not installed" >&2
  exit 1
fi

if [[ ! -f target/release/librgsafemath.a ]]; then
  cargo build --locked --release -p rgsafemath-capi --no-default-features
fi
if [[ ! -f target/wasm32-unknown-emscripten/release/librgsafemath.a ]]; then
  # SIDE_MODULE=2 is the cdylib link. The static archive is what emcc links below.
  CARGO_TARGET_WASM32_UNKNOWN_EMSCRIPTEN_RUSTFLAGS="-C target-feature=+simd128 -C link-arg=-sSIDE_MODULE=2" \
    cargo build --locked --release -p rgsafemath-capi --no-default-features \
    --target wasm32-unknown-emscripten
fi

# Populate the emscripten sysroot, then emit wasm32 bitcode with the same
# LLVM 18 that built the Enzyme plugin. emcc's own clang may be newer.
printf 'int main(){return 0;}\n' >"${LOG}/empty.cpp"
em++ -O2 -c "${LOG}/empty.cpp" -o "${LOG}/empty.o"
em_bin="$(command -v emcc)"
sysroot="$(cd "$(dirname "${em_bin}")" && pwd)/cache/sysroot"
if [[ ! -d "${sysroot}/include" ]]; then
  printf '%s\n' "emscripten sysroot not found from ${em_bin}" >&2
  exit 1
fi

# emscripten's libc++ is newer than clang 18. The bitcode has to come from
# clang 18, which is the LLVM that built the Enzyme plugin, so use that libc++.
libcxx="$(clang++-18 -print-resource-dir)/../../../include/c++/v1"
if [[ ! -f "${libcxx}/cmath" ]]; then
  printf '%s\n' "libc++ headers for clang 18 are not at ${libcxx}" >&2
  exit 1
fi
clang++-18 --target=wasm32-unknown-emscripten --sysroot="${sysroot}" \
  -nostdinc++ -isystem "${libcxx}" \
  -O2 -std=c++20 -Iinclude \
  -emit-llvm -c integrations/enzyme/test_enzyme_ad.cpp \
  -o "${LOG}/enzyme.bc" >"${LOG}/bitcode.txt" 2>&1

# The wasm32 ABI returns {double, double} through an sret pointer. Enzyme
# extracts a field of a value return, so put that return back first.
# preserve-nvvm turns the custom rules into metadata the enzyme pass reads.
llvm-dis-18 "${LOG}/enzyme.bc" -o "${LOG}/enzyme.ll"
python3 "${ROOT}/scripts/enzyme_wasm_sret.py" \
  "${LOG}/enzyme.ll" "${LOG}/enzyme-fixed.ll"
llvm-as-18 "${LOG}/enzyme-fixed.ll" -o "${LOG}/enzyme-fixed.bc"
opt-18 --load-pass-plugin="${plugin}" --passes='preserve-nvvm,enzyme' \
  "${LOG}/enzyme-fixed.bc" -o "${LOG}/enzyme.enz.bc" \
  >"${LOG}/enzyme-pass.txt" 2>&1

llc-18 -mtriple=wasm32-unknown-emscripten -filetype=obj \
  "${LOG}/enzyme.enz.bc" -o "${LOG}/enzyme.enz.o" >"${LOG}/llc.txt" 2>&1

em++ -O2 "${LOG}/enzyme.enz.o" \
  target/wasm32-unknown-emscripten/release/librgsafemath.a \
  -sALLOW_MEMORY_GROWTH=1 -sEXIT_RUNTIME=1 -sSTACK_SIZE=8388608 \
  -o "${LOG}/enzyme.js" >"${LOG}/link.txt" 2>&1
node "${LOG}/enzyme.js" | tee "${LOG}/enzyme-wasm.json"

gcc_dir="$(dirname "$(g++ -print-file-name=libstdc++.so)")"
clang++-18 -O2 -std=c++20 --gcc-install-dir="${gcc_dir}" \
  -fplugin="${clang_plugin}" -Iinclude \
  integrations/enzyme/test_enzyme_ad.cpp target/release/librgsafemath.a \
  -o "${LOG}/enzyme_native" -lm >"${LOG}/native-link.txt" 2>&1
"${LOG}/enzyme_native" | tee "${LOG}/enzyme-native.json"

python3 - "${LOG}/enzyme-wasm.json" "${LOG}/enzyme-native.json" <<'PY'
import json, math, pathlib, struct, sys

def load(path):
    text = pathlib.Path(path).read_text(encoding="utf-8").strip().splitlines()[-1]
    return json.loads(text)

def bits(value):
    return struct.pack("<d", float(value)).hex()

wasm = load(sys.argv[1])
native = load(sys.argv[2])
if not wasm.get("enzyme_ok") or not native.get("enzyme_ok"):
    raise SystemExit(f"enzyme_ok wasm={wasm.get('enzyme_ok')} native={native.get('enzyme_ok')}")
keys = (
    "d_alpha_rev",
    "d_alpha_fwd",
    "d_beta_rev",
    "d_beta_fwd",
    "d_erfcx_enzyme_rev",
    "d_erfcx_enzyme_fwd",
)
for key in keys:
    if not math.isfinite(wasm[key]) or bits(wasm[key]) != bits(native[key]):
        raise SystemExit(f"{key} wasm {wasm[key]} native {native[key]}")
print("enzyme wasm derivatives match native")
for key in keys:
    print(f"{key} {bits(wasm[key])}")
PY
