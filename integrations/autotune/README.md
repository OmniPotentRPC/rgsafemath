# Autotune

Correctness-gated [Kernel Tuner](https://kerneltuner.github.io/kernel_tuner/) drivers
for three rgsafemath kernels. A configuration is timed only after it passes
its oracle. Each driver also compiles one deliberately lossy kernel and
requires that kernel to be rejected.

| Driver | Oracle | Lossy control |
| --- | --- | --- |
| `tune_simd_eft.py` | `math.fsum`, at most 1 ULP, on `1e16 + 1 - 1e16` | left-to-right FP64 sum |
| `tune_ozaki2_crt.py` | s=14 CRT reconstruction of the exact integer GEMM | truncated modulus and a wrong Barrett shift |
| `tune_gpu_repro_acc.py` | bit-identical `uint64` match to `rgsafemath_repro_sum`, after a split/merge through `rgsafemath_repro_acc_merge` | `atomicAdd` of FP64 partials |

`tune_simd_eft.py` builds each candidate with `g++ -O3 -march=native
-ffp-contract=off`.
Contracting the TwoSum reconstruction into an FMA is not allowed.
`tune_ozaki2_crt.py --backend cpu` uses that same native compiler.
`--wasm` on either driver compiles with em++ and runs the kernel under Node.
The wasm Ozaki tile is the scalar one.
`--backend gpu` is a CUDA launch for `sm_120` (RTX 5070) or `sm_80` (A100).
That CUDA tuner is not a WebAssembly object.

The CPU sweeps write a JSON document. `emit_profiles.py` turns that document
into `crates/rgsafemath-core/src/tuned_profiles.rs`. The numeric tiles in that
file are the measured winners; regenerate it instead of editing it.
A sweep whose `kernel_target` starts with `wasm32` is refused, so a Node
measurement is not written into the native profiles.
`hardware.model_name` in the JSON is the CPU the process actually ran on.

```sh
uv venv /tmp/rgsm-kt
uv pip install --python /tmp/rgsm-kt/bin/python kernel-tuner numpy

/tmp/rgsm-kt/bin/python integrations/autotune/tune_simd_eft.py \
  --out /tmp/rgsm_eft.json
/tmp/rgsm-kt/bin/python integrations/autotune/tune_ozaki2_crt.py \
  --backend cpu --out /tmp/rgsm_ozaki.json
/tmp/rgsm-kt/bin/python integrations/autotune/emit_profiles.py \
  --simd /tmp/rgsm_eft.json \
  --ozaki /tmp/rgsm_ozaki.json \
  --json benchmarks/results/autotune_cpu_9950x.json \
  --rust crates/rgsafemath-core/src/tuned_profiles.rs
```

On a machine with nvcc and a built `target/release/librgsafemath.so`:

```sh
/tmp/rgsm-kt/bin/python integrations/autotune/tune_ozaki2_crt.py \
  --backend gpu --arch sm_120 --out /tmp/rgsm_ozaki_gpu.json
/tmp/rgsm-kt/bin/python integrations/autotune/tune_gpu_repro_acc.py \
  --arch sm_120 --lib target/release/librgsafemath.so \
  --out /tmp/rgsm_repro_gpu.json
```

`--smoke` on the two CPU drivers compiles one accurate tile and one lossy
tile without walking the full search.
