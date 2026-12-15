# Changelog

All notable changes to `rgsafemath` will be documented in this file.

## [0.3.0] - 2026-12-15

### Added
- **Bit-exact, rank-invariant `ReproAcc` (`repro`, 100% `no_std`, `#[repr(C)]`, 560 bytes, zero heap):**
  - Signed radix-$2^{32}$ superaccumulator (`[i64; 67]`) covering the full IEEE 754 `binary64` exponent range (`[-1074, 1023]`) with associative, commutative `.merge()` and exact round-to-nearest-even `.finalize()`.
  - Eliminates OpenMP / Rayon / MPI rank-indeterminism: identical 64-bit IEEE 754 output across arbitrary rank counts (`P = 1..16`), reduction trees, and input permutations (`repro_sum`, `repro_dot`, `rgsafemath_repro_acc_*` C11 `MPI_Op` callbacks).
- **Zero-dependency `no_std` IEEE 754 `f16` (`binary16`) & `bf16` (`bfloat16`) kernels (`half`):**
  - Exhaustively verified across all 65,536 `f16` and 65,536 `bf16` bit patterns (including subnormals, signed zeros, infinities, NaNs).
  - Overflow-free compensated and rank-invariant reductions (`sum2_f16`, `sum2_bf16`, `repro_sum_f16`, `repro_sum_bf16`, `dot2_f16`, `dot2_bf16`) and mixed-precision certified GEMM (`gemm_f16_certified`, `gemm_bf16_certified`).
- **First-class C++20 Eigen3 integration (`include/rgsafemath_eigen.hpp`):**
  - Zero-heap, 16-byte aligned, trivially-copyable `rgsafemath::dd64` (106-bit double-double) and outward-rounded `rgsafemath::Interval` custom scalars with `Eigen::NumTraits`, `Eigen::ScalarBinaryOpTraits`, and zero-copy Eigen matrix/vector adapters (`sum2`, `dot2`, `repro_sum`, `ozaki2_gemm`).
- **Zero-copy DLPack interoperability (`include/rgsafemath_dlpack.h` + C11 ABI + Python `__dlpack__`):**
  - Native `DLTensor` / `DLManagedTensor` C11 entry points (`rgsafemath_dlpack_sum2`, `rgsafemath_dlpack_repro_sum`, `rgsafemath_dlpack_dot2`) and Python `dlpack_sum2`, `dlpack_repro_sum`, `dlpack_dot2` accepting PyTorch, JAX, CuPy, and NumPy `__dlpack__` CPU tensors (`float64`, `float32`, `float16`, `bfloat16`) with zero copies.
- **Systems, HPC Transport, Compiler/AD, RPC & ML Graph Drop-In Integrations:**
  - **MPI & Zero-Code-Change `LD_PRELOAD` PMPI (`include/rgsafemath_mpi.h`, `src_mpi/rgsafemath_pmpi.c`):** Reusable `rgsafemath_mpi_context_t` (`MPI_Datatype`/`MPI_Op`) collectives plus `librgsafemath_pmpi.so` intercepting `MPI_Allreduce`/`MPI_Reduce(..., MPI_DOUBLE, MPI_SUM, ...)` (including `MPI_IN_PLACE`).
  - **Direct UCX UCP Collectives (`include/rgsafemath_ucx.h`):** Recursive-doubling tag-matched (`ucp_tag_send_nbx`/`ucp_tag_recv_nbx`) and inline Active-Message (`ucp_am_send_nbx`) reproducible collectives directly over UCX UCP (`all_transports_bit_exact` across $P=1,2,3,4,7,8,16$).
  - **Cap'n Proto Wire & RPC Schema (`schemas/rgsafemath.capnp`, `integrations/capnp/`):** Zero-copy 576-byte `ReproAccFrame`, `CertifiedMatrix`, `ErrorCertificate`, and `SafeMathService` RPC interface (`161.5 ns/merge`).
  - **MLIR Lowering & Enzyme LLVM AD (`integrations/mlir/`, `include/rgsafemath_enzyme.h`, `integrations/enzyme/`):** Verified MLIR (`scf`/`math`/`memref` -> LLVM IR) lowering and Enzyme forward/reverse-mode custom derivative rules (`erfcx`, `lambert_w0`, `phi1`, `repro_sum`, `sum2`, `dot2`, `log_sum_exp`; `1.79e-16` relative gradient error at $x=10^6$).
  - **PyTorch & JAX Graph Integrations (`python/rgsafemath/torch_ops.py`, `python/rgsafemath/jax_ops.py`, `integrations/jax_ffi/`):** First-class `torch.library` custom ops (`torch.compile(fullgraph=True)` + `autograd`) and native zero-Python-overhead JAX XLA FFI (`jax.ffi` + `jax.jit`/`grad`/`vmap`), achieving cross-framework bit-exact graph reductions and `sum2` faster than `jnp.sum` inside `jax.jit`.

## [0.2.0] - 2026-12-14

### Added
- `rgsafemath_core::special` (100% `no_std`, zero `libm` dependency, exposed across Rust, C11, C++20, Fortran 2008, and Python):
  - **Single-branch, pole-free Möbius `(11, 11)` rational minimax `erfcx_certified(x)`** on `t = (x - 3) / (x + 3) in [-1, 1]` derived with Chebyshev-Lawson rational minimax & Trefethen AAA comparison (`exact_rel <= 1.085e-18`, `min Q(t) = 0.9014`, compiled-binary audit `0.5074 ULP` over 7,001 points on `[0, 1e150]`, `74.7 ns/call` on Ryzen 9 9950X).
  - **Subnormal-exact `erfc_certified(x)` and `erf_certified(x)`** via exact `two_prod_fma(x, x)` splitting + unscaled `exp_dd_unscaled` + Boldo–Melquiond round-to-odd scaling (`0.618 ULP` all the way to the subnormal cliff `x = 27.25`; Sollya 8.0 degree-19 odd `erf` polynomial on `[-0.5, 0.5]`, `0.742 ULP`).
  - **Branch-point-compensated `lambert_w0_certified(z)` and `lambert_wm1_certified(z)`** with 106-bit EFT `2(e*z + 1)` distance + 19-term Corless–Knuth Puiseux expansion + 106-bit DD-residual Halley polish (`0.509 ULP` for `W_0`, `0.941 ULP` for `W_{-1}` down to `-1e-300`).
  - **Kassam–Trefethen (2005) `phi1_certified(x)` and `phi2_certified(x)`** using Sollya 8.0 `fpminimax` degree-12 polynomials on `[-0.5, 0.5]` + 106-bit DD division (`0.516 ULP` / `0.512 ULP`, `2.37 ns/call` / `2.62 ns/call`).
  - **IEEE 754-2019 `sinpi_certified(x)` and `cospi_certified(x)`** with exact range reduction and Sollya 8.0 `fpminimax` (`0.605 ULP`, exact `0.0` at every integer / half-integer, `5.13 ns/call` / `4.97 ns/call`).
  - **Blanchard–Higham–Higham (2021) `log_add_exp_certified(a, b)` and `log_sum_exp_certified(&[f64])`** (`0.500 ULP` correctly rounded for pairs; `7.39 ns/elem` at `N = 1024`).
- Reproducible certification scripts under `scripts/certify/` (`erfcx_mobius_certify.py`, `aaa_sollya_derive.py`, `lambert_w_derive.py`, `special_minimax.sollya`, `audit_v020_binary_ulp.py`, and machine-readable JSON certificates).

### Changed
- Lowered workspace MSRV (`rust-version`) from `1.93` to `1.89` (the exact release stabilizing AVX-512F intrinsics) for broad downstream ecosystem compatibility.

## [0.1.0] - 2026-12-14

### Added
- `rgsafemath-core` (`no_std + alloc` compatible, zero mandatory dependencies):
  - Runtime-dispatched AVX-512F, AVX2+FMA, AArch64 NEON, and 4-way unrolled scalar `sum2` and `dot2`.
  - Scalar EFTs (`two_sum`, `fast_two_sum`, `two_prod`, `two_prod_fma`), Boldo–Melquiond round-to-odd `exact_fma_ro`, streaming `Sum2` (with `.merge()`), `Neumaier`, arbitrary-order `sum_k`/`dot_k`, `gemv_dot2`, `gemm_dot2`, `csr_dot2_residual`, and `verify_no_fp_contraction()`.
  - SOTA Ozaki Scheme II CRT `ozaki2_gemm` & `ozaki2_dot` with flat transposed panels, 4×4 register-tiled `u128` accumulation, power-of-two scaling, certified entrywise bounds, plus exact integer/SIMD Gram kernels (`gram_upper_u64`, `gram_upper_f64_simd`, `gram_upper_ozaki_ii`).
  - Sollya-certified 32-panel degree-8 `ln_reduced`/`ln_certified`, Sterbenz-exact `ln1p_certified`, `half_minus_atan_over_pi`, and `one_minus_sum`.
  - Directed-rounding `Interval`, `ErrorClass`, and zero-dependency exact dyadic-rational oracle (`exact_sum_f64`, `exact_dot_f64`).
- `rgsafemath-capi` (`cdylib` + `staticlib`), C11 header (`include/rgsafemath.h`), C++20 wrapper (`include/rgsafemath.hpp` with FP-contraction guards), Fortran 2008 `iso_c_binding` module (`fortran/`), and PyO3 + NumPy Python bindings (`rgsafemath`).
- CMake, Meson, FPM, and Pixi build definitions plus Org-mode/Sphinx/Shibuya/Doxygen/FORD documentation.
