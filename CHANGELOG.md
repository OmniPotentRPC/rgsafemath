# Changelog

All notable changes to `rgsafemath` will be documented in this file.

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
