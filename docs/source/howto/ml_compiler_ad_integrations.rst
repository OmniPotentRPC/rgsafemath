==============================================================
Compiler, automatic differentiation, and ML graph integrations
==============================================================


``rgsafemath`` plugs directly into modern compiler IRs, source/LLVM automatic
differentiation engines, and compiled machine-learning tensor graphs without
breaking graph capture or falling back to Python loops.

MLIR lowering (``integrations/mlir/rgsafemath_kernels.mlir``)
-------------------------------------------------------------

Scientific DSLs lowering through MLIR (``scf``, ``arith``, ``math``, ``memref``
dialects) can declare and call the stable ``rgsafemath`` C11 ABI directly,
compiling cleanly through ``mlir-opt``, ``mlir-translate --mlir-to-llvmir``, and
``llc -O3`` into native object files linked against ``librgsafemath.so``.
Certified kernels replace naive ``math.exp(x*x) * math.erfc(x)`` (which returns
``NaN`` at ``x = 30``) and naive ``scf.for`` summation (which loses unit terms under
large-magnitude cancellation) with bit-exact ABI calls.

Enzyme LLVM automatic differentiation (``include/rgsafemath_enzyme.h``)
-----------------------------------------------------------------------

When differentiating numerical kernels with Enzyme (``ClangEnzyme``), naive
differentiation through ``erfcx(x)`` suffers catastrophic cancellation in
``2 x erfcx(x) - 2 / sqrt(pi)`` for large ``x`` (4.56e-5 relative error at
``x = 1e6``), and differentiating through ``lambert_w0(z)`` or ``phi1(z)`` encounters
removable ``0/0`` singularities.
Including
``include/rgsafemath_enzyme.h`` registers exact forward-mode (``__enzyme_register_derivative_*``) and reverse-mode (``__enzyme_register_gradient_*``)
rules for:

- ``erfcx_certified`` (106-bit EFT plus asymptotic expansion valid to ``x = 1e150``,
  achieving ``1.79e-16`` relative derivative error at ``x = 1e6``),

- ``lambert_w0_certified`` and ``phi1_certified`` (singularity-free at ``z = 0``),

- ``repro_sum``, ``sum2``, ``dot2``, and ``log_sum_exp_certified`` (exact compensated
  softmax pullback).

PyTorch custom operators (``rgsafemath.torch_ops``)
---------------------------------------------------

``python/rgsafemath/torch_ops.py`` registers ``rgsafemath::sum2``, ``rgsafemath::repro_sum``,
``rgsafemath::dot2``, ``rgsafemath::erfcx``,
``rgsafemath::lambert_w0``, ``rgsafemath::log_sum_exp``, and ``rgsafemath::ozaki2_matmul``
via ``torch.library.custom_op``, complete with ``register_fake`` abstract shapes and
``register_autograd`` backward passes:

.. code:: python

    import torch
    from rgsafemath import torch_ops as rgt

    @torch.compile(fullgraph=True)
    def loss_fn(x, y):
        return rgt.repro_sum(x) + rgt.erfcx(y).sum() + rgt.log_sum_exp(y)

Zero-copy DLPack tensors (``float64``, ``float32``, ``float16``, ``bfloat16``) are also
supported directly via
``rgsafemath.dlpack_sum2``, ``dlpack_repro_sum``, and ``dlpack_dot2`` on CPU.
A non-CPU tensor with no registered native kernel raises ``DeviceContractError``.
It is not copied to the host.
``register_cuda_ops`` loads ``librgsafemath_cuda_ops.so`` from
``integrations/gpu_ozaki/rgsafemath_cuda_ops.cu`` for the CUDA stream.
``rgsafemath::gemm_exact_residual`` stays on CPU and uses the same strict device
check.

JAX native XLA FFI (``rgsafemath.jax_ops`` and ``integrations/jax_ffi/``)
-------------------------------------------------------------------------

``integrations/jax_ffi/rgsafemath_jax_ffi.cpp`` compiles a zero-Python-overhead
XLA FFI handler library (``XLA_FFI_DEFINE_HANDLER_SYMBOL``) consumed by
``python/rgsafemath/jax_ops.py`` through ``jax.ffi.register_ffi_target`` and ``jax.ffi.ffi_call``,
wrapped with ``@jax.custom_jvp`` and ``@jax.custom_vjp``.
Row reductions take ``axis`` and ``keepdims``, including nested ``vmap``.
``mode``"repro"= and ``mode``"accurate"= require strict ``float64``.
There is no silent downgrade when ``jax_enable_x64`` is false, and no silent host
copy of a device array.
The CPU library is not a default CMake or Meson target.
Build it against ``jax.ffi.include_dir()`` and link ``librgsafemath``.
CUDA handlers in ``integrations/jax_ffi/rgsafemath_jax_cuda_ffi.cu`` keep float64
buffers on the XLA stream and do not call ``cudaMemcpy``.
On a live RTX 5070 that JAX CUDA XLA FFI passed 6 tests and skipped 0, on CUDA
13.4 and JAX 0.12.1.
The PyTorch CUDA zero-host-copy check passed 4.
Offline row tiles come from ``integrations/jax_ffi/tune_rows_kt.py`` and
``integrations/autotune/``, which times a configuration only after its oracle
passes.

A minimal graph:

.. code:: python

    import jax
    from rgsafemath import jax_ops as rgj

    @jax.jit
    def objective(x):
        return rgj.repro_sum(x) + jax.numpy.sum(rgj.erfcx(x))

    grad_fn = jax.jit(jax.grad(objective))
    batched = jax.jit(jax.vmap(rgj.repro_sum))

Inside ``jax.jit`` on AMD Ryzen 9 9950X (``N = 65,536``), the native XLA FFI 106-bit
AVX-512F ``sum2`` executes in 9.83 us---1.09x faster than uncompensated 53-bit
``jnp.sum`` (10.74 us)---while ``torch.compile(fullgraph=True)`` and ``jax.jit``
produce the exact same 64-bit IEEE-754 hex across all thread counts and
permutations.
That 9.83 us figure is the v0.4.0 CPU ``sum2`` measurement.
It is not a device-contract result, and it is not an ``xsum`` timing.

Portable multi-ISA SIMD via Google Highway (``include/rgsafemath_highway.h``)
-----------------------------------------------------------------------------

For C and C++ consumers who want portable runtime-dispatched vectorization
across **every** CPU architecture without maintaining per-ISA hand-written
intrinsics,
``integrations/highway/rgsafemath_highway.cc`` implements ``sum2``, ``dot2``, ``erfcx_slice``,
``exp_slice``, ``phi1_slice``,
``phi2_slice``, and ``log_sum_exp`` once using Google Highway's target-agnostic ``hn::*`` primitives and ``HWY_DYNAMIC_DISPATCH``.
One translation unit (compiled with ``-ffp-contract=off -O3``) automatically
generates and dispatches SSE4, AVX2, AVX-512, AVX3\_ZEN4, AArch64 NEON, SVE/SVE2,
RISC-V RVV, WASM SIMD128, and scalar variants:

.. code:: bash

    # CMake
    cmake -B build -DRGSAFEMATH_WITH_HIGHWAY=ON && cmake --build build && ctest --test-dir build
    # Meson (auto-detects libhwy >= 1.0)
    meson setup build -Dwith_highway=auto && meson compile -C build && meson test -C build

On AMD Ryzen 9 9950X, Highway auto-selects
``AVX3_ZEN4`` and achieves **0 ULP** vs the certified Rust kernels on ``erfcx``, ``phi1``, ``sum2``, ``dot2``, and ``log_sum_exp`` (<= 1 ULP on ``exp`` and ``phi2``) at **0.26 ns/call** (``phi1``), **0.84 ns/call** (``exp``), **1.78 ns/elem** (``log_sum_exp``),
and **11.6 ns/call** (``erfcx``).
