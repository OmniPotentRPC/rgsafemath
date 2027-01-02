# Compiler, automatic differentiation, and ML graph integrations

`rgsafemath` plugs into compiler IRs, LLVM AD engines, and ML tensor graphs. It keeps graph capture intact and avoids Python fallback loops.

## MLIR lowering (`integrations/mlir/rgsafemath_kernels.mlir`)

Scientific domain-specific languages in MLIR (`scf`, `arith`, `math`, `memref`) call the C11 ABI. Lower through `mlir-opt`, `mlir-translate --mlir-to-llvmir`, and `llc -O3`. Link the resulting native object files against `librgsafemath.so`. Naive `math.exp(x*x) * erfc(x)` returns `NaN` at `x = 30`. `erfc` is the libm call. MLIR 18 has no `math.erfc`. Naive `scf.for` sums lose unit terms under large-magnitude cancellation. Certified ABI calls replace both with bit-exact kernels. `scripts/run_mlir_wasm.sh` lowers that module for `wasm32-unknown-emscripten` and links it with `emcc`. Wasm32 `size_t` is `i32`, so that script truncates the length. Node runs the driver. The certified values match the native driver.

## Enzyme LLVM automatic differentiation (`include/rgsafemath_enzyme.h`)

Naive AD with Enzyme (`ClangEnzyme`) suffers cancellation in `erfcx(x)`. The expression `2 x erfcx(x) - 2 / sqrt(pi)` loses digits for large `x`. At `x = 1e6`, its relative error is 4.6e-5, even with a correctly rounded `erfcx`. Differentiating `lambert_w0(z)` or `phi1(z)` also hits `0/0` singularities. Include `include/rgsafemath_enzyme.h` to register rules without these faults. Forward mode uses `__enzyme_register_derivative_*`. Reverse mode uses `__enzyme_register_gradient_*`. Both modes have rules for the first four kernels, and only reverse mode for the last two:

- `erfcx_certified`: the rule calls `rgsafemath_erfcx_deriv_certified`. One rational function gives the difference itself, within 0.51 ULP everywhere. The JAX rule calls its slice. With a JAX library built from 0.13.0 it calls `rgsafemath_erfcx_deriv_slice` and warns once. The PyTorch rule calls `rgsafemath_erfcx_deriv_slice` with `y = erfcx(x)`. The CUDA kernel has the same steps. From `x = 10` on it sums the asymptotic series, within 0.51 ULP. Below 10 it forms `2 x y - 2/sqrt(pi)`. The rounding error of `y` then shows, up to about 2e-14 near 10.
- `lambert_w0_certified`: the quotient `w / (z (1 + w))` has another form near `z = 0`.
- `phi1_certified`: a polynomial replaces the quotient near `x = 0`.
- `repro_sum` and `sum2`: the derivative of a sum is the sum of the derivatives.
- `log_sum_exp_certified`: the pullback multiplies by `exp(x_i - y)`, with the rounded result `y`. Its relative error can therefore reach about 1e-16 times the size of `y`.
- `dot2`: the pullback multiplies by the entries of the other vector.

`scripts/run_enzyme_wasm.sh` emits LLVM 18 bitcode for `wasm32-unknown-emscripten`. A constant length is duplicated, so each custom rule takes an unused shadow length. The wasm ABI returns the forward pair through an sret pointer; the script restores a value return, runs `preserve-nvvm` then Enzyme, and links with `em++`. Node runs the differentiated test. Those derivatives match a native Enzyme run of the same test. That native plugin is ClangEnzyme-18. ClangEnzyme-21.so built from Enzyme 0.0.320 against LLVM 21.1.8 accepts the same shadow-length signatures. Its six derivative keys match the ClangEnzyme-18 bits.

## PyTorch custom operators (`rgsafemath.torch_ops`)

`python/rgsafemath/torch_ops.py` registers ten operators. They use `torch.library.custom_op`. Reductions: `rgsafemath::sum2`, `rgsafemath::repro_sum`, `rgsafemath::dot2`, and `rgsafemath::repro_dot`. Special functions: `rgsafemath::erfcx`, `rgsafemath::erfcx_deriv`, `rgsafemath::lambert_w0`, and `rgsafemath::log_sum_exp`. Matrix products: `rgsafemath::ozaki2_matmul` and `rgsafemath::gemm_exact_residual`. Each op includes `register_fake` abstract shapes and `register_autograd` rules:

``` python
import torch
from rgsafemath import torch_ops as rgt

@torch.compile(fullgraph=True)
def loss_fn(x, y):
    return rgt.repro_sum(x) + rgt.erfcx(y).sum() + rgt.log_sum_exp(y)
```

Zero-copy DLPack supports `float64`, `float32`, `float16`, and `bfloat16`. CPU helpers are `rgsafemath.dlpack_sum2`, `dlpack_repro_sum`, `dlpack_dot2`, and `dlpack_repro_dot`. A non-CPU tensor with no native kernel raises `DeviceContractError`. It is not copied to the host. `register_cuda_ops` loads `librgsafemath_cuda_ops.so` for the CUDA stream. Its source is `integrations/gpu_ozaki/rgsafemath_cuda_ops.cu`. It has kernels for the four reductions, `erfcx`, and `erfcx_deriv`. The other four operators stay on the CPU, with the same device check.

## JAX native XLA FFI (`rgsafemath.jax_ops` and `integrations/jax_ffi/`)

`integrations/jax_ffi/rgsafemath_jax_ffi.cpp` builds a native XLA FFI library. Handlers export via `XLA_FFI_DEFINE_HANDLER_SYMBOL` with zero Python overhead. `python/rgsafemath/jax_ops.py` binds them with `jax.ffi.register_ffi_target`. Calls dispatch through `jax.ffi.ffi_call`. AD rules use `@jax.custom_jvp` and `@jax.custom_vjp`. Row reductions take `axis` and `keepdims`, including nested `vmap`. `mode`"repro"= and `mode`"accurate"= require strict `float64`. Neither mode downgrades precision when `jax_enable_x64` is false. Device arrays are never copied to the host without an explicit transfer. On Linux, start in the repository root with JAX and `rgsafemath` installed in the same environment. The build needs Cargo and a C++17 compiler with OpenMP. Use `python scripts/build_jax_ffi.py` for CPU handlers. Add `--cuda-arch sm_80` for A100 or `--cuda-arch sm_90` for H100.

``` bash
python scripts/build_jax_ffi.py --cuda-arch sm_90 > xla.env
. ./xla.env
python -m pytest -v tests/python/test_jax_ops.py
```

The script sends diagnostics to standard error and writes shell assignments to standard output. `RGSAFEMATH_JAX_FFI_LIB` names the host library under `build/jax/`. The CUDA build also sets `RGSAFEMATH_JAX_CUDA_FFI_LIB` and `RGSAFEMATH_CUDA_OPS_LIB`. Source the assignments before starting the Python process that runs the calculation. Both builds use `jax.ffi.include_dir()` and the archive reported by Cargo. A custom `CARGO_TARGET_DIR` works for both.

The CUDA build takes the headers and dynamic runtime from the toolkit containing `nvcc`. Set `RGSAFEMATH_NVCC` to the compiler path when multiple toolkits are installed. The CUDA handler links the runtime directly for `cudaMemsetAsync`. It keeps float64 buffers on the XLA stream and never calls `cudaMemcpy`. On RTX 5070 (CUDA 13.4, JAX 0.12.1), JAX CUDA FFI passed 6 tests, skipped 0. The PyTorch CUDA zero-host-copy check passed 4 tests. Offline row tiles come from `integrations/jax_ffi/tune_rows_kt.py`. `integrations/autotune/` times each configuration only after its oracle passes. The CPU sweeps compile wasm32 candidates with `em++` and run them under Node. The CUDA Ozaki tuner is refused on WebAssembly.

A minimal graph:

``` python
import jax

jax.config.update("jax_enable_x64", True)

from rgsafemath import jax_ops as rgj

rgj.register_xla_ffi()

@jax.jit
def objective(x):
    return rgj.repro_sum(x) + jax.numpy.sum(rgj.erfcx(x))

grad_fn = jax.jit(jax.grad(objective))
batched = jax.jit(jax.vmap(rgj.repro_sum))
```

`repro_sum` and `repro_dot` give the same bits in `torch.compile`, in `jax.jit`, and in Python. These bits do not depend on the number of threads or term order. On the CPU, `sum2` also gives the same bits in all three. Another order of the terms can change its last bits.

## Portable multi-ISA SIMD via Google Highway (`include/rgsafemath_highway.h`)

C and C++ consumers can use portable runtime-dispatched SIMD via Google Highway. Highway compiles the same source once for each instruction set. `integrations/highway/rgsafemath_highway.cc` builds on `hn::*` primitives. It dispatches via `HWY_DYNAMIC_DISPATCH` across reductions and special slices. Implemented kernels: `sum2`, `dot2`, `erfcx_slice`, and `exp_slice`. Also included: `phi1_slice`, `phi2_slice`, and `log_sum_exp`. One translation unit (`-ffp-contract=off -O3`) contains the code of every target. The test compares each kernel with the Rust one on every target of the CPU. All bits agree with Highway 1.0.7 and 1.4.0 on AVX-512, AVX2 and SSE. They also agree under emulation on NEON, and on SVE with 128 to 1024 bits. Other targets, such as RISC-V, have not been tested.

``` bash
# CMake
cmake -B build -DRGSAFEMATH_WITH_HIGHWAY=ON && cmake --build build && ctest --test-dir build
# Meson (auto-detects libhwy >= 1.0)
meson setup build -Dwith_highway=auto && meson compile -C build && meson test -C build
```

On AMD Ryzen 9 9950X, Highway auto-selects `AVX3_ZEN4`. The times of its kernels stand beside those of the Rust slices in .
