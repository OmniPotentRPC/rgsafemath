# Changelog

All notable changes to `rgsafemath` will be documented in this file.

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
