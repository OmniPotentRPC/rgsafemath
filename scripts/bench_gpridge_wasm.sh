#!/usr/bin/env bash
# Blocked Cholesky of the gpridge inverse-distance kernel on the WebAssembly CPU.
# The host binary is the same source, compiled natively. CUDA does not run.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "${ROOT}"
LOG="${GPRIDGE_LOG_DIR:-${ROOT}/dist/gpridge-wasm}"
mkdir -p "${LOG}"

if [[ -f /usr/local/cargo/env ]]; then
  # shellcheck disable=SC1091
  source /usr/local/cargo/env
fi
if [[ -f "${HOME}/.cargo/env" ]]; then
  # shellcheck disable=SC1091
  source "${HOME}/.cargo/env"
fi
export PATH="${HOME}/.local/bin:${PATH}"

if ! command -v em++ >/dev/null 2>&1 || ! command -v node >/dev/null 2>&1; then
  pyodide_bin="${ROOT}/.venv-pyodide/bin/pyodide"
  if [[ -x "${pyodide_bin}" ]]; then
    emdir="$("${pyodide_bin}" config get emscripten_dir)"
    emdir="${emdir%\"}"
    emdir="${emdir#\"}"
    export PATH="${emdir}:${PATH}"
  fi
fi

for tool in g++ em++ node python3; do
  if ! command -v "${tool}" >/dev/null 2>&1; then
    printf 'missing %s\n' "${tool}" >&2
    exit 1
  fi
done

# Vectorized sums and fused multiply-adds change the factor. Both compilers
# stay on the source order so the digests can be compared bit for bit.
# glibc exp/sin/cos are not used on this path; the benchmark has its own.
host="${LOG}/gpridge_host"
wasm="${LOG}/gpridge.js"
src=(
  integrations/gpridge/bench_gpridge_cholesky.cpp
  integrations/gpridge/rgsafemath_wasm_cuda.cpp
  -x c++ integrations/gpridge/rgsafemath_gpr_training_product.cu
)
common=(-O2 -std=c++17 -ffp-contract=off -DRGSM_WASM_CPU -DRGSM_GPRIDGE_STATIC -I integrations/gpridge)
g++ "${common[@]}" -fno-tree-vectorize "${src[@]}" -o "${host}" -lm
em++ "${common[@]}" -fno-vectorize -fno-slp-vectorize -fexceptions \
  -sDISABLE_EXCEPTION_CATCHING=0 -sALLOW_MEMORY_GROWTH=1 -sEXIT_RUNTIME=1 -sSTACK_SIZE=8388608 \
  "${src[@]}" -o "${wasm}"

# N = 16 * 25 = 400. The panel width is 256, so this size calls the training product.
"${host}" 16 >"${LOG}/host.json" 2>"${LOG}/host.err"
node "${wasm}" 16 >"${LOG}/wasm.json" 2>"${LOG}/wasm.err"

grep -q 'calls=1' "${LOG}/host.err"
grep -q 'calls=1' "${LOG}/wasm.err"

python3 - "${LOG}/host.json" "${LOG}/wasm.json" <<'PY'
import json, sys
host = json.load(open(sys.argv[1]))
wasm = json.load(open(sys.argv[2]))
for doc, name in ((host, "host"), (wasm, "wasm")):
    if doc.get("backend") != "webassembly-cpu" or doc.get("cuda") is not False:
        raise SystemExit(f"{name} is not the webassembly cpu backend: {doc.get('backend')!r} cuda={doc.get('cuda')!r}")
    if "CUDA did not run" not in doc.get("note", ""):
        raise SystemExit(f"{name} note does not say CUDA did not run")
if len(host["runs"]) != len(wasm["runs"]) or not host["runs"]:
    raise SystemExit("run count differs")
skip = {"native_wall_ms", "native_gemm_ms", "rgsafemath_wall_ms", "rgsafemath_gemm_ms"}
for a, b in zip(host["runs"], wasm["runs"]):
    for key in a:
        if key in skip:
            continue
        if a[key] != b[key]:
            raise SystemExit(f"{key} host {a[key]} wasm {b[key]}")
    print(
        f"M={a['M_images']} N={a['N']} s={a['s']} "
        f"digest_L={a['digest_L']} digest_alpha={a['digest_alpha']} "
        f"native_rel_res={a['native_rel_res']} rgsafemath_rel_res={a['rgsafemath_rel_res']}"
    )
print("gpridge webassembly cpu matches the native cpu build of the same source")
PY
