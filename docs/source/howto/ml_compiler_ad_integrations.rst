==============================================================
Compiler, automatic differentiation, and ML graph integrations
==============================================================


``rgsafemath`` plugs into compiler IRs, LLVM AD engines, and ML tensor graphs.
It keeps graph capture intact and avoids Python fallback loops.

MLIR lowering (``integrations/mlir/rgsafemath_kernels.mlir``)
-------------------------------------------------------------

Scientific DSLs in MLIR (``scf``, ``arith``, ``math``, ``memref``) call the C11 ABI.
Lower through ``mlir-opt``, ``mlir-translate --mlir-to-llvmir``, and ``llc -O3``.
Link the resulting native object files against ``librgsafemath.so``.
Naive ``math.exp(x*x) * erfc(x)`` returns ``NaN`` at ``x = 30``.
``erfc`` is the libm call. MLIR 18 has no ``math.erfc``.
Naive ``scf.for`` sums lose unit terms under large-magnitude cancellation.
Certified ABI calls replace both with bit-exact kernels.
``scripts/run_mlir_wasm.sh`` lowers that module for
``wasm32-unknown-emscripten`` and links it with ``emcc``.
Wasm32 ``size_t`` is ``i32``, so that script truncates the length.
Node runs the driver.
The certified values match the native driver.

Enzyme LLVM automatic differentiation (``include/rgsafemath_enzyme.h``)
-----------------------------------------------------------------------

Naive AD with Enzyme (``ClangEnzyme``) suffers cancellation in ``erfcx(x)``.
The expression ``2 x erfcx(x) - 2 / sqrt(pi)`` loses digits for large ``x``.
At ``x = 1e6``, naive AD hits ``4.56e-5`` relative error.
Differentiating ``lambert_w0(z)`` or ``phi1(z)`` also hits ``0/0`` singularities.
Include ``include/rgsafemath_enzyme.h`` to register exact Enzyme AD rules.
Forward mode uses ``__enzyme_register_derivative_*``.
Reverse mode uses ``__enzyme_register_gradient_*``.
Registered kernels include:

- ``erfcx_certified``: the rule calls ``rgsafemath_erfcx_deriv_slice``.
  The JAX and PyTorch rules call it too, and the CUDA kernel has the same steps.
  From ``x = 10`` on it sums the asymptotic series, within 0.51 ULP.
  Below 10 it forms ``2 x y - 2/sqrt(pi)`` from the given ``y = erfcx(x)``.
  The rounding error of ``y`` then shows, up to about 2e-14 near 10.

- ``lambert_w0_certified`` and ``phi1_certified``: singularity-free at ``z = 0``.

- ``repro_sum``, ``sum2``, ``dot2``, and ``log_sum_exp_certified``.
  The last provides an exact compensated softmax pullback.

``scripts/run_enzyme_wasm.sh`` emits LLVM 18 bitcode for
``wasm32-unknown-emscripten``. A constant length is duplicated, so each
custom rule takes an unused shadow length. The wasm ABI returns the
forward pair through an sret pointer; the script restores a value
return, runs ``preserve-nvvm`` then Enzyme, and links with ``em++``.
Node runs the differentiated test.
Those derivatives match a native Enzyme run of the same test.
That native plugin is ClangEnzyme-18.
ClangEnzyme-21.so built from Enzyme 0.0.320 against LLVM 21.1.8
accepts the same shadow-length signatures.
Its six derivative keys match the ClangEnzyme-18 bits.

PyTorch custom operators (``rgsafemath.torch_ops``)
---------------------------------------------------

``python/rgsafemath/torch_ops.py`` registers ops via ``torch.library.custom_op``.
Reductions: ``rgsafemath::sum2``, ``rgsafemath::repro_sum``, and ``rgsafemath::dot2``.
Special ops: ``rgsafemath::erfcx`` and ``rgsafemath::lambert_w0``.
Log-space and GEMM: ``rgsafemath::log_sum_exp`` and ``rgsafemath::ozaki2_matmul``.
Each op includes ``register_fake`` abstract shapes and ``register_autograd`` rules:

.. code:: python

    import torch
    from rgsafemath import torch_ops as rgt

    @torch.compile(fullgraph=True)
    def loss_fn(x, y):
        return rgt.repro_sum(x) + rgt.erfcx(y).sum() + rgt.log_sum_exp(y)

Zero-copy DLPack supports ``float64``, ``float32``, ``float16``, and ``bfloat16``.
CPU helpers are ``rgsafemath.dlpack_sum2``, ``dlpack_repro_sum``, ``dlpack_dot2``.
A non-CPU tensor with no native kernel raises ``DeviceContractError``.
It is not copied to the host.
``register_cuda_ops`` loads ``librgsafemath_cuda_ops.so`` for the CUDA stream.
Its source is ``integrations/gpu_ozaki/rgsafemath_cuda_ops.cu``.
``rgsafemath::gemm_exact_residual`` stays on CPU with the same device check.

JAX native XLA FFI (``rgsafemath.jax_ops`` and ``integrations/jax_ffi/``)
-------------------------------------------------------------------------

``integrations/jax_ffi/rgsafemath_jax_ffi.cpp`` builds a native XLA FFI library.
Handlers export via ``XLA_FFI_DEFINE_HANDLER_SYMBOL`` with zero Python overhead.
``python/rgsafemath/jax_ops.py`` binds them with ``jax.ffi.register_ffi_target``.
Calls dispatch through ``jax.ffi.ffi_call``.
AD rules use ``@jax.custom_jvp`` and ``@jax.custom_vjp``.
Row reductions take ``axis`` and ``keepdims``, including nested ``vmap``.
``mode``"repro"= and ``mode``"accurate"= require strict ``float64``.
There is no silent downgrade when ``jax_enable_x64`` is false.
Device arrays are never silently copied to the host.
The CPU library is not a default CMake or Meson target.
Build it against ``jax.ffi.include_dir()`` and link ``librgsafemath``.
CUDA handlers live in ``integrations/jax_ffi/rgsafemath_jax_cuda_ffi.cu``.
They keep float64 buffers on the XLA stream and never call ``cudaMemcpy``.
On RTX 5070 (CUDA 13.4, JAX 0.12.1), JAX CUDA FFI passed 6 tests, skipped 0.
The PyTorch CUDA zero-host-copy check passed 4 tests.
Offline row tiles come from ``integrations/jax_ffi/tune_rows_kt.py``.
``integrations/autotune/`` times each configuration only after its oracle passes.
The CPU sweeps compile wasm32 candidates with ``em++`` and run them under Node.
The CUDA Ozaki tuner is refused on WebAssembly.

A minimal graph:

.. code:: python

    import jax
    from rgsafemath import jax_ops as rgj

    @jax.jit
    def objective(x):
        return rgj.repro_sum(x) + jax.numpy.sum(rgj.erfcx(x))

    grad_fn = jax.jit(jax.grad(objective))
    batched = jax.jit(jax.vmap(rgj.repro_sum))

Inside ``jax.jit`` on Ryzen 9 9950X (``N = 65,536``), FFI ``sum2`` runs in 9.83 us.
That 106-bit AVX-512F kernel is 1.09x faster than 53-bit ``jnp.sum`` (10.74 us).
Both ``torch.compile(fullgraph=True)`` and ``jax.jit`` match bit-for-bit.
They yield identical 64-bit IEEE-754 hex across thread counts and permutations.
That 9.83 us figure is the v0.4.0 CPU ``sum2`` measurement.
It is not a device-contract result, and it is not an ``xsum`` timing.

Portable multi-ISA SIMD via Google Highway (``include/rgsafemath_highway.h``)
-----------------------------------------------------------------------------

C and C++ consumers can use portable runtime-dispatched SIMD via Google Highway.
Highway compiles the same source once for each instruction set.
``integrations/highway/rgsafemath_highway.cc`` builds on ``hn::*`` primitives.
It dispatches via ``HWY_DYNAMIC_DISPATCH`` across reductions and special slices.
Implemented kernels: ``sum2``, ``dot2``, ``erfcx_slice``, and ``exp_slice``.
Also included: ``phi1_slice``, ``phi2_slice``, and ``log_sum_exp``.
One translation unit (``-ffp-contract=off -O3``) holds the code of every target.
The test compares each kernel with the Rust one on every target of the CPU.
All bits agree with Highway 1.0.7 and 1.4.0 on AVX-512, AVX2 and SSE.
They also agree under emulation on NEON, and on SVE with 128 to 1024 bits.
Other targets, such as RISC-V, have not been tested.

.. code:: bash

    # CMake
    cmake -B build -DRGSAFEMATH_WITH_HIGHWAY=ON && cmake --build build && ctest --test-dir build
    # Meson (auto-detects libhwy >= 1.0)
    meson setup build -Dwith_highway=auto && meson compile -C build && meson test -C build

On AMD Ryzen 9 9950X, Highway auto-selects ``AVX3_ZEN4``.
One value of ``phi1`` takes 0.27 ns, of ``exp`` 1.0 ns and of ``erfcx`` 9.2 ns.
One term of ``log_sum_exp`` takes 2.0 ns.
