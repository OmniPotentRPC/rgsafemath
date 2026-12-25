#!/usr/bin/env python3
# Copyright (c) rgsafemath developers
"""Write docs/llms.txt and docs/llms-full.txt from the Cargo.toml version.

Usage:
    python3 docs/render_index.py
    python3 docs/render_index.py --check
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ci" / "version"))
import rgsafemath_version as rel  # noqa: E402

INDEX = ROOT / "docs" / "llms.txt"
INDEX_FULL = ROOT / "docs" / "llms-full.txt"

# Each bullet is one current API group. Both outputs print every bullet.
SECTIONS: list[tuple[str, list[str]]] = [
    (
        "Rust (`rgsafemath-core`, `no_std + alloc`)",
        [
            "Modules: `batchgeom`, `binary128`, `cert`, `centered_crt`, `dispatch`, `eft`, `eig_cert`, `elem`, `exact`, `frameops`, `goal_cert`, `half`, `hwtopo`, `ordered`, `ozaki`, `repro`, `siam`, `simpson`, `spd`, `special`, `statistics`, `tuned_profiles`; `ndarray_ext` (`gemv_dot2_nd`, `gemm_dot2_nd`, `ozaki2_gemm_nd`) with the `ndarray` feature",
            "EFT and SIMD reductions: `two_sum`, `fast_two_sum`, `two_prod`, `two_prod_fma`, `exact_fma_ro`, `unit_roundoff`, `verify_no_fp_contraction`, `Sum2`, `Neumaier`, `sum2`, `sum2_seq`, `sum_plain`, `sum_k`, `dot2`, `dot2_seq`, `dot2_dekker`, `dot_plain`, `dot_plain_simd`, `dot_k`, `gemv_dot2`, `gemv_dot2_colmajor`, `gemm_dot2`, `gemm_dot2_colmajor`, `gemm_exact_residual`, `gemm_exact_residual_colmajor`, `csr_dot2_residual`",
            "Rank-invariant ReproAcc, opt-in OrderedF64, and half: `ReproAcc` (552B, canonical quiet NaN `0x7ff8000000000000`). `repro_sum` is reproducible finite summation (one nearest-even rounding, permutation and rank invariant). `repro_dot` is a different contract: ordinary products use `two_prod` plus `ReproAcc`; underflow or overflow cancellation uses a lazy base-`2^-2148` accumulator, then that same single rounding and the same canonical NaN. On AVX-512F hosts, `ReproAcc::add_slice` runs an adaptive 2-limb signed-mantissa vector pass for same-limb streams and hands off mixed-exponent streams (`std`, `>= 2048` remaining elements) to a 4096-bucket `xsum_large`-parity pass. `benchmarks/results/xsum_parity_9950x.json` is the 2026-12-18 Snakemake Slurm Ryzen 9 9950X receipt (`N = 1000000`, one thread, best of 15, job 49952): `bit_exact` is true on all five distributions, and the fast path beats both `xsum_large` and `xsum_small` (`uniform_0_1` 0.1123 ms vs 0.9064 ms, 8.07x; `narrow_signed` 0.1137 ms vs 0.6091 ms, 5.36x; `wide_mixed_exp_500` 0.4333 ms vs 0.4357 ms; `wide_mixed_exp_1000` 0.4496 ms vs 0.4550 ms; `adversarial_cancel` 0.4921 ms vs 0.4983 ms; `xsum_small` 1.2144 ms, 1.1987 ms, 1.3922 ms, 1.3721 ms, and 1.5239 ms). `OrderedF64` is the opt-in `RGO1` logical-order wire, not the default reduction. Half: `REPRO_LIMBS`, `f16_to_f64`, `f64_to_f16`, `bf16_to_f64`, `f64_to_bf16`, `sum_f16_certified`, `sum_bf16_certified`, `dot_f16_certified`, `dot_bf16_certified`, `repro_sum_f16`, `repro_sum_bf16`, `gemm_f16_certified`, `gemm_bf16_certified`",
            "Ozaki Scheme II, centered CRT, output-lattice exact GEMM, tuned profiles, and goal certification: `ozaki2_dot`, `ozaki2_gemm`, `ozaki2_gemm_colmajor`, `ozaki2_gemm_into`, `ozaki2_gemm_into_colmajor`, `OzakiGemm`, `OzakiMode`, `OzakiError`, `gram_upper_u64`, `gram_upper_f64`, `gram_upper_f64_simd`, `gram_upper_f32`, `gram_upper_ozaki_ii`, `u64_values_fit_f64`, `OZAKI_II_INT8_MODULI`, `residue_gemm_mod_u8` (AVX-512 VNNI when the host has it), `centered_crt_gemm_i64` (exact integer; six `CenterMode` values Zero, Fp32, Fp64, Mean, MeanFp32, MeanFp64 change the proved radius, not the integer), `centered_crt_recommended_mode`, `exact_gemm_dispatch`, `exact_gemm_dispatch_colmajor` (same nearest-even binary64 across `Auto`, the dense engine `BoundedLimb`, the packed engine `SparsePanel`, `OutputLatticeCrt`, `OutputLatticeLowByte`; centered CRT is not one of these five), `gemm_exact_residual`, `gemm_exact_residual_colmajor` engines `Auto` (lower expected time), `DeferredDense` (dot products), and `SparseOuter` (nonzero entries only), `output_lattice_pack_residues`, `output_lattice_mod_add_inplace`, `output_lattice_finalize_from_residues`, `plan_output_lattice`, `output_lattice_exact_gemm`, `goal_cert_gp_posterior`, `goal_cert_gp_posterior_colmajor` (sharp Loewner posterior from a coarse preconditioner such as Ozaki-II Cholesky; residual is `gemm_exact_residual`, grams are `repro_dot`), `goal_cert_pcg_refine`, `goal_cert_pcg_refine_colmajor` (selective PCG on columns past `(tau_mu, tau_var)`), `GoalCertGpBounds`, `default_cpu_profile`, `CpuTunedProfile`, `GpuTunedProfile` (`integrations/autotune/` is a Kernel Tuner correctness gate. `benchmarks/results/autotune_cpu_9950x.json` is the Ryzen 9 9950X AVX-512F sweep (`avx512f` true, lossy control rejected): largest-n `sum2` 6.18x, `dot2` 2.29x, and verified CPU `ozaki2_crt` 1.38x (`m = n = 96`, `k = 256`, `s = 14`). `ZEN5_AVX512_PROFILE` is that measurement. `benchmarks/results/autotune_gpu_rtx5070.json` is the RTX 5070 (`sm_120`) Kernel Tuner sweep (lossy negative control rejected): Ozaki-II CRT GPU kernel (`s = 14`, `128x128x256`) with 81 verified profiles, winning tile `(BLOCK_M = 32, BLOCK_N = 32, K_CHUNK = 128, CRT_UNROLL = 4)` at `0.724 ms`; GPU `ReproAcc` 67-limb reduction (`N = 65536`) with 24 verified profiles, winning config `(BLOCK_SIZE = 512, ITEMS_PER_THREAD = 4, STAGE_STRATEGY = 0)` at `0.0487 ms`, bit-exact with CPU `repro_sum`. `RTX5070_SM120_PROFILE` in `tuned_profiles.rs` stores both winning configs. `HardwareTopology::detect` (`dlopen` of `libhwloc`, sysfs cache sizes, `compile_time_default` on `no_std`) and `BayesianDispatcher` (`AnalyticalOnly`, `BayesianLcb` default `beta` 0.25, `Thompson`). `benchmarks/results/exact_gemm_9950x.json` is the Ryzen 9 9950X exact-GEMM receipt (`bit_exact: true` on every engine). `ExactGemmSelect::Auto` calls `output_lattice_exact_gemm`. On one core, `dense96x768x96`: `bounded_limbs` 2.20 ms, `gemm_exact_residual` 2.28 ms, `auto` 2.48 ms, `sparse_panel` 3.66 ms, `output_lattice_crt` 12.5 ms. `half_dense96x768x96`: `bounded_limbs` 1.29 ms, `sparse_panel` 1.30 ms, `gemm_exact_residual` 1.31 ms, `auto` 1.56 ms, `output_lattice_crt` 9.19 ms. `sparse_lu_panel96`: `sparse_panel` 0.191 ms, `bounded_limbs` 0.197 ms, `gemm_exact_residual` 0.201 ms, `auto` 0.223 ms, `output_lattice_crt` 5.60 ms. `benchmarks/results/v0.10.1_to_v0.11.0` compares both versions on three CPUs)",
            "Kahan/SIAM (`siam`): `blue_norm2` (single-pass AVX-512F/AVX2+FMA with exact Blue fallback), optional `norm2_plain`, `blue_norm2_rows`, `dot2_rows`, `angle_rad`, optional `angle_rad_plain`, `angle_rad_with_norms`, `acute_angle_rad_with_norms`, and `acute_angle_rad` (single-pass SIMD and zero-allocation subnormal-safe chord fallback), `subspace_angles_rad`, `log1mexp`, `log_sinh_positive`, `acos_certified`, `asin_certified`, `asinc_certified`, `asinc_deriv_certified`, `atan2_certified`, `ldexp_f64`, `ruiz_equilibrate`, `ruiz_equilibrate_colmajor`, `ruiz_equilibrate_with_iters`, `ruiz_equilibrate_with_iters_colmajor`, `solve_quadratic_real`, `kahan_triangle_area`, `WelfordState`, `welford_stats`, `chan_merge`, `comp_horner`, `comp_clenshaw`, `fast_acc_sum`, `exact_sum_sign`, `fab_sum`, `robust_complex_div`, `safe_givens`, `mgs2_reorthogonalize`",
            "Certified symmetric generalized eigenpairs and SPD iterative refinement (`eig_cert`): `sym_gev_exact_residual`, `sym_gev_exact_residual_colmajor`, `sym_gev_exact_rayleigh`, `sym_gev_b_orthonormalize_colmajor`, `sym_gev_subset_refine`, `sym_gev_subset_refine_colmajor`, `sym_gev_subset_refine_block2_colmajor`, `ogita_aishima_sygev_refine`, `ogita_aishima_sygev_refine_colmajor`, `spd_solve_refine`, `spd_solve_refine_colmajor`, `GevRefineReport`, `ExactGevError` (159-bit exact triple-product superaccumulator residual, equilibrated bordered Bunch-Kaufman Newton refinement, Ogita-Aishima RefSyGev, a posteriori Weyl and Kato-Temple bounds)",
            "Elementary and special, scalar and SIMD slices: `exp_certified`, `exp_certified_slice`, `expm1_certified`, `ln_certified`, `ln_certified_slice`, `ln_fast`, `ln_fast_slice`, `ln1p_certified`, `log2_certified`, `log10_certified`, `ln_reduced`, `atan_certified`, `half_minus_atan_over_pi`, `one_minus_sum`, `erfcx_certified`, `erfcx_certified_slice`, `erfcx_deriv_certified`, `erfcx_deriv_certified_slice`, `erfcx_deriv` (from `x` and `erfcx(x)`), `erfcx_deriv_slice`, `erfc_certified`, `erf_certified`, `lambert_w0_certified`, `lambert_wm1_certified`, `phi1_certified`, `phi1_certified_slice`, `phi2_certified`, `phi2_certified_slice`, `sinpi_certified`, `sinpi_certified_slice`, `cospi_certified`, `cospi_certified_slice`, `sincospi_certified`, `sincospi_certified_slice`, `sinhc_pair_certified`, `log_add_exp_certified`, `log_sum_exp_certified`",
            "Frames and batches of distances (`frameops`, `batchgeom`), the same bits on every CPU: `frame_sum`, `frame_mean`, `frame_centroid`, `frame_covariance`, `frame_centered_covariance`, `frame_kinetic`, their correctly rounded forms `frame_exact_sum`, `frame_exact_mean`, `frame_exact_centroid`, `frame_exact_covariance`, `frame_exact_kinetic`, `frame_exact_sqdist`, and `frame_rmsd`, `frame_rotate`, `frame_kabsch_rotation`, `frame_singular_values`; `open_dist2_many`, `open_pair_distances`, `dist2_ortho_many`, `dist2_ortho_pairs`, `dist2_wrap_many`, `dist2_wrap_pairs`, `wrap_ortho_many`, `wrap_many`",
            "Statistics (`statistics`): `ln_gamma_certified`, `ln_beta_certified`, `beta_inc_certified`, `beta_quantile_certified`, `gamma_inc_certified`, `normal_cdf_certified`, `normal_sf_certified`, `normal_pdf_certified`, `normal_quantile_certified`, `normal_isf_certified`, `student_t_sf_certified`, `student_t_cdf_certified`, `student_t_quantile_certified`. Simpson (`simpson`): `simpson_weights_certified`, `simpson_sum_certified`, `SimpsonError`. Cholesky factor (`spd`): `SpdFactor` (`factor`, `factor_with_shift`, `factor_with_shifts`, `dimension`, `shift`, `lower`, `forward`, `backward`, `solve`, `log_det`, `inverse`, `cond_one_norm`), `SpdFactorError`, `StorageOrder`, `proves_positive_definite`",
            "Verification: tight 1-ULP outward finite binary64 `Interval` (`+`, `-`, `*`, `div_scalar`, `square`) via AVX-512F embedded rounding when `avx512f` is a compile target and `portable` is off, otherwise the portable residual path, including `no_std`. `benchmarks/results/interval_tight_9950x.json` records 82064 passing exact rational oracle cases on a Ryzen 9 9950X across 5 builds (AVX-512F embedded rounding, portable and `no_std` Dekker residuals, and portable and `no_std` FMA intrinsics); `ErrorClass`, `gamma`, `exact_sum_f64`, `exact_dot_f64`",
        ],
    ),
    (
        "C11 ABI (`include/rgsafemath.h`)",
        [
            "Version and EFT: `rgsafemath_abi_version`, `rgsafemath_unit_roundoff`, `rgsafemath_verify_no_fp_contraction`, `rgsafemath_two_sum`, `rgsafemath_fast_two_sum`, `rgsafemath_two_prod`, `rgsafemath_two_prod_fma`, `rgsafemath_exact_fma`",
            "Sum2, exact GEMM, centered CRT, output-lattice reduction, goal certificates, and dots: `rgsafemath_sum2_init`, `rgsafemath_sum2_add`, `rgsafemath_sum2_add_prod`, `rgsafemath_sum2_merge`, `rgsafemath_sum2_value`, `rgsafemath_sum2`, `rgsafemath_sum2_seq`, `rgsafemath_sum_k`, `rgsafemath_dot2`, `rgsafemath_dot_plain_simd`, `rgsafemath_dot2_seq`, `rgsafemath_dot2_dekker`, `rgsafemath_dot_k`, `rgsafemath_gemv_dot2`, `rgsafemath_gemv_dot2_cm`, `rgsafemath_gemm_dot2`, `rgsafemath_gemm_dot2_cm`, `rgsafemath_gemm_exact_residual`, `rgsafemath_gemm_exact_residual_cm`, `rgsafemath_exact_gemm`, `rgsafemath_exact_gemm_cm` (backends 0..4, including `RGSAFEMATH_EXACT_GEMM_SPARSE_PANEL`), `rgsafemath_centered_crt_gemm_i64` (center modes 0..5, i128 as `out_hi`/`out_lo`), `rgsafemath_output_lattice_pack_residues`, `rgsafemath_output_lattice_mod_add_inplace`, `rgsafemath_output_lattice_finalize_from_residues`, `rgsafemath_goal_cert_gp_posterior`, `rgsafemath_goal_cert_gp_posterior_cm` (optional unfinished mask), `rgsafemath_goal_cert_pcg_refine`, `rgsafemath_goal_cert_pcg_refine_cm`, `rgsafemath_csr_dot2_residual`, `rgsafemath_hardware_topology` (`source` 0 compile_time, 1 sysfs, 2 hwloc; `simd_flags` bit0 avx512f through bit4 neon), `rgsafemath_dispatcher_reset`, `rgsafemath_dispatcher_set_policy` (0 analytical, 1 bayesian LCB, 2 Thompson seed `0x5A17C0DE`)",
            "Ozaki and Gram: `rgsafemath_ozaki2_dot`, `rgsafemath_ozaki2_gemm`, `rgsafemath_ozaki2_gemm_cm`, `rgsafemath_gram_upper_u64`, `rgsafemath_gram_upper_f64_simd`, `rgsafemath_gram_upper_ozaki_ii`",
            "Elementary, special, and SIMD slices: `rgsafemath_ln_certified`, `rgsafemath_ln_fast`, `rgsafemath_ln1p_certified`, `rgsafemath_log2_certified`, `rgsafemath_log10_certified`, `rgsafemath_exp_certified`, `rgsafemath_expm1_certified`, `rgsafemath_atan_certified`, `rgsafemath_half_minus_atan_over_pi`, `rgsafemath_one_minus_sum`, `rgsafemath_erfcx_certified`, `rgsafemath_erfcx_deriv_certified`, `rgsafemath_erfc_certified`, `rgsafemath_erf_certified`, `rgsafemath_lambert_w0_certified`, `rgsafemath_lambert_wm1_certified`, `rgsafemath_phi1_certified`, `rgsafemath_phi2_certified`, `rgsafemath_sinpi_certified`, `rgsafemath_cospi_certified`, `rgsafemath_sincospi`, `rgsafemath_sinhc_pair`, `rgsafemath_log_add_exp_certified`, `rgsafemath_log_sum_exp_certified`, `rgsafemath_exp_slice`, `rgsafemath_ln_slice`, `rgsafemath_ln_fast_slice`, `rgsafemath_erfcx_slice`, `rgsafemath_erfcx_deriv_certified_slice`, `rgsafemath_erfcx_deriv_slice`, `rgsafemath_phi1_slice`, `rgsafemath_phi2_slice`, `rgsafemath_sinpi_slice`, `rgsafemath_cospi_slice`, `rgsafemath_sincospi_slice`",
            "Statistics: `rgsafemath_ln_gamma_certified`, `rgsafemath_ln_beta_certified`, `rgsafemath_beta_inc_certified`, `rgsafemath_beta_quantile_certified`, `rgsafemath_gamma_inc_certified`, `rgsafemath_normal_cdf_certified`, `rgsafemath_normal_sf_certified`, `rgsafemath_normal_pdf_certified`, `rgsafemath_normal_quantile_certified`, `rgsafemath_normal_isf_certified`, `rgsafemath_student_t_sf_certified`, `rgsafemath_student_t_cdf_certified`, `rgsafemath_student_t_quantile_certified`. Cholesky factor: `rgsafemath_spd_factor_new`, `rgsafemath_spd_factor_free`, `rgsafemath_spd_factor_dim`, `rgsafemath_spd_factor_shift`, `rgsafemath_spd_factor_log_det`, `rgsafemath_spd_factor_cond_one`, `rgsafemath_spd_factor_lower`, `rgsafemath_spd_factor_inverse`, `rgsafemath_spd_factor_forward`, `rgsafemath_spd_factor_backward`, `rgsafemath_spd_factor_solve`, `rgsafemath_proves_positive_definite`",
            "ReproAcc, opt-in OrderedF64 (RGO1), and half: `rgsafemath_repro_acc_init`, `rgsafemath_repro_acc_add`, `rgsafemath_repro_acc_add_slice`, `rgsafemath_repro_acc_add_prod`, `rgsafemath_repro_acc_merge`, `rgsafemath_repro_acc_finalize`, `rgsafemath_repro_sum`, `rgsafemath_repro_dot`, `rgsafemath_ordered_new`, `rgsafemath_ordered_free`, `rgsafemath_ordered_push_bits`, `rgsafemath_ordered_push_span_bits`, `rgsafemath_ordered_merge`, `rgsafemath_ordered_finish_bits`, `rgsafemath_ordered_wire_size`, `rgsafemath_ordered_write_wire`, `rgsafemath_ordered_from_wire`, `rgsafemath_f16_to_f64`, `rgsafemath_f64_to_f16`, `rgsafemath_bf16_to_f64`, `rgsafemath_f64_to_bf16`, `rgsafemath_sum_f16`, `rgsafemath_sum_bf16`, `rgsafemath_repro_sum_f16`, `rgsafemath_repro_sum_bf16`, `rgsafemath_dot_f16`, `rgsafemath_dot_bf16`, `rgsafemath_gemm_f16`, `rgsafemath_gemm_bf16`",
            "Kahan/SIAM: `rgsafemath_blue_norm2`, `rgsafemath_norm2_plain`, `rgsafemath_blue_norm2_rows`, `rgsafemath_dot2_rows`, `rgsafemath_angle_rad`, `rgsafemath_angle_rad_plain`, `rgsafemath_angle_rad_with_norms`, `rgsafemath_acute_angle_rad`, `rgsafemath_acute_angle_rad_with_norms`, `rgsafemath_subspace_angles_rad`, `rgsafemath_log1mexp`, `rgsafemath_log_sinh_positive`, `rgsafemath_asinc_certified`, `rgsafemath_asinc_deriv_certified`, `rgsafemath_fast_acc_sum`, `rgsafemath_exact_sum_sign`, `rgsafemath_fab_sum`, `rgsafemath_welford_variance_pop`, `rgsafemath_ruiz_equilibrate`, `rgsafemath_ruiz_equilibrate_cm`, `rgsafemath_solve_quadratic_real`, `rgsafemath_kahan_triangle_area`, `rgsafemath_comp_horner`, `rgsafemath_comp_clenshaw`, `rgsafemath_robust_complex_div`, `rgsafemath_safe_givens`, `rgsafemath_mgs2_reorthogonalize`",
            "Certified symmetric GEV and SPD refinement: `rgsafemath_sym_gev_exact_residual`, `rgsafemath_sym_gev_exact_residual_cm`, `rgsafemath_sym_gev_exact_rayleigh`, `rgsafemath_sym_gev_b_orthonormalize_cm`, `rgsafemath_sym_gev_subset_refine_cm`, `rgsafemath_sym_gev_subset_refine_block2_cm`, `rgsafemath_ogita_aishima_sygev_refine_cm`, `rgsafemath_spd_solve_refine_cm`",
        ],
    ),
    (
        "C++20 (`include/rgsafemath.hpp`, `include/rgsafemath_eigen.hpp`)",
        [
            "`rgsafemath::Sum2`, `rgsafemath::ReproAcc`, and opt-in `rgsafemath::OrderedF64` (RAII handle + `RGO1` wire methods; logical order, not `repro_sum`), inline `two_prod_fma_inline`, `verify_no_fp_contraction`, `sum2`, `dot2`, `dot2_rows`, `sum_k`, `dot2_dekker`, `dot_k`, `exact_fma`, `gemv_dot2[_cm]`, `gemm_dot2[_cm]`, `gemm_exact_residual[_cm]` (deferred-carry dense or sparse panel), `exact_gemm[_cm]` (five `ExactGemmBackend` values: `Auto`, direct `BoundedLimbs`, `SparsePanel`, `OutputLatticeCrt`, `OutputLatticeCrtSparseLowByte`; same nearest-even bits), `centered_crt_gemm_i64` (exact integer; six `CenterMode` values), `output_lattice_pack_residues`, `output_lattice_mod_add_inplace`, `output_lattice_finalize_from_residues`, `goal_cert_gp_posterior[_cm]`, `goal_cert_pcg_refine[_cm]`, certified elementary and special wrappers (including `sincospi_certified`, `sinhc_pair_certified`, `erfcx_deriv_certified`, `erfcx_deriv_certified_slice`, `erfcx_deriv_slice`, optional `ln_fast` and `ln_fast_slice`, and the 8 certified SIMD slices), the functions of `statistics` (`ln_gamma_certified`, `ln_beta_certified`, `beta_inc_certified`, `beta_quantile_certified`, `gamma_inc_certified`, `normal_cdf_certified`, `normal_sf_certified`, `normal_pdf_certified`, `normal_quantile_certified`, `normal_isf_certified`, `student_t_sf_certified`, `student_t_cdf_certified`, `student_t_quantile_certified`), `SpdFactor`, `proves_positive_definite`, `repro_sum`, `repro_dot`, half conversions, `ozaki2_dot`, `ozaki2_gemm[_cm]`, and all Kahan/SIAM primitives (`blue_norm2`, `norm2_plain`, `dot_plain_simd`, `blue_norm2_rows`, `angle_rad`, `angle_rad_plain`, `angle_rad_with_norms`, `acute_angle_rad`, `acute_angle_rad_with_norms`, `subspace_angles_rad`, `log1mexp`, `log_sinh_positive`, `asinc_certified`, `asinc_deriv_certified`, `fast_acc_sum`, `exact_sum_sign`, `fab_sum`, `welford_variance_pop`, `ruiz_equilibrate[_cm]`, `solve_quadratic_real`, `kahan_triangle_area`, `comp_horner`, `comp_clenshaw`, `robust_complex_div`, `safe_givens`, `mgs2_reorthogonalize`)",
            "`std::span` overloads across reductions (`sum2`, `dot2`, `ozaki2_dot`, `sum_k`, `dot2_dekker`, `dot_k`, `one_minus_sum`, `log_sum_exp_certified`, `repro_sum`, `repro_dot`), all batched SIMD slices (`exp/ln/erfcx/erfcx_deriv/phi1/phi2/sinpi/cospi/sincospi_certified_slice`, `erfcx_deriv_certified_slice`, `erfcx_deriv_slice`, and optional `ln_fast_slice`), column-major and row-major matrix kernels (`gemv_dot2[_cm]`, `gemm_dot2[_cm]`, `ozaki2_gemm_cm`, `gemm_exact_residual_cm`, `exact_gemm_cm`, `ruiz_equilibrate[_cm]`, `blue_norm2_rows`, `dot2_rows`), Kahan/SIAM vector/matrix kernels (`blue_norm2`, `norm2_plain`, `dot_plain_simd`, `angle_rad`, `angle_rad_plain`, `angle_rad_with_norms`, `acute_angle_rad`, `acute_angle_rad_with_norms`, `subspace_angles_rad`, `fast_acc_sum`, `exact_sum_sign`, `fab_sum`, `welford_variance_pop`, `comp_horner`, `comp_clenshaw`, `mgs2_reorthogonalize`), and certified symmetric GEV / SPD refinement (`sym_gev_exact_residual[_cm]`, `sym_gev_exact_rayleigh`, `sym_gev_b_orthonormalize_cm`, `sym_gev_subset_refine_cm`, `sym_gev_subset_refine_block2_cm`, `ogita_aishima_sygev_refine_cm`, `spd_solve_refine_cm`)",
            "Eigen: contraction-safe `rgsafemath::dd64`, outward-rounded `rgsafemath::Interval` scalar, `NumTraits`, and zero-copy column-major `rgsafemath::eigen` adapters (`sum2`, `repro_sum`, `dot2`, `dot_plain_simd`, `blue_norm2`, `norm2_plain`, `ln_certified_slice`, `ln_fast_slice`, `angle_rad`, `angle_rad_plain`, `angle_rad_with_norms`, `acute_angle_rad`, `acute_angle_rad_with_norms`, `gemv_dot2`, `gemm_dot2`, `ozaki2_gemm`, `gemm_exact_residual`, `exact_gemm`, `ruiz_equilibrate`) in `include/rgsafemath_eigen.hpp`",
        ],
    ),
    (
        "Fortran 2008 (`fortran/src/rgsafemath.f90`)",
        [
            "Module `rgsafemath`: `verify_no_fp_contraction`, `sum2`, `sum_k`, `dot2`, `dot_k`, `exact_fma`, `ozaki2_dot`, and zero-copy column-major matrix subroutines `gemv_dot2`, `gemm_dot2`, `ozaki2_gemm`, `gemm_exact_residual`, `exact_gemm`, `ruiz_equilibrate`",
            "Elementary and special: `ln_certified`, `ln_fast`, `ln1p_certified`, `log2_certified`, `log10_certified`, `exp_certified`, `expm1_certified`, `atan_certified`, `half_minus_atan_over_pi`, `one_minus_sum`, `erfcx_certified`, `erfcx_deriv_certified`, `erfc_certified`, `erf_certified`, `lambert_w0_certified`, `lambert_wm1_certified`, `phi1_certified`, `phi2_certified`, `sinpi_certified`, `cospi_certified`, `sincospi_certified`, `sinhc_pair_certified`, `log_add_exp_certified`, `log_sum_exp_certified`",
            "SIMD slices: `exp_certified_slice`, `ln_certified_slice`, `ln_fast_slice`, `erfcx_certified_slice`, `erfcx_deriv_certified_slice`, `erfcx_deriv_slice`, `phi1_certified_slice`, `phi2_certified_slice`, `sinpi_certified_slice`, `cospi_certified_slice`, `sincospi_certified_slice`",
            "ReproAcc, Sum2, and Kahan/SIAM: `repro_sum`, `repro_dot`, `fast_acc_sum`, `fab_sum`, `blue_norm2`, `safe_givens`, `solve_quadratic_real`, `comp_horner`, `comp_clenshaw`, `log1mexp`, `log_sinh_positive`, `rgsafemath_sum2_t`, `rgsafemath_sum2_init`, `rgsafemath_sum2_add`, `rgsafemath_sum2_add_prod`, `rgsafemath_sum2_merge`, `rgsafemath_sum2_value`",
            "Certified symmetric GEV and SPD refinement: `sym_gev_exact_residual`, `sym_gev_exact_rayleigh`, `sym_gev_b_orthonormalize`, `sym_gev_subset_refine`, `sym_gev_subset_refine_block2`, `ogita_aishima_sygev_refine`, `spd_solve_refine`",
        ],
    ),
    (
        "Python (`rgsafemath`: SIMD slices, Kahan/SIAM, DLPack, PyTorch, JAX)",
        [
            "Vector lengths in Python with `blue_norm2_rows(x)` reduce the last axis in one native call. Each row has its own scale. `blue_norm2(x)` returns one length across all components.",
            "NumPy module `python/rgsafemath/__init__.py` (PEP 561 typed via `py.typed` and `__init__.pyi`, GIL-releasing array kernels via `Python::detach`, `#[pymodule(gil_used = false)]`): `verify_no_fp_contraction`, `unit_roundoff`, `exact_fma`, `sum2`, `sum_k`, `dot2`, `dot2_dekker`, `dot_k`, `exact_sum`, `exact_dot`, `gemv_dot2`, `gemm_dot2`, `gemm_exact_residual`, `exact_gemm` (backend `auto|bounded_limbs|sparse_panel|output_lattice_crt|output_lattice_sparse_low_byte`), `centered_crt_gemm_i64` (mode `zero|fp32|fp64|mean|mean_fp32|mean_fp64`, returns Python ints plus the pass count), `goal_cert_gp_posterior` (unchanged 5-tuple), `goal_cert_unfinished_queries`, `goal_cert_pcg_refine`, `ozaki2_dot`, `ozaki2_gemm`, `gram_upper_u64`, `gram_upper_f64_simd`, `gram_upper_ozaki_ii`, `csr_dot2_residual`, opt-in `OrderedF64`, `hardware_topology`, `dispatcher_stats`, `dispatcher_reset`, `dispatcher_set_policy` (`analytical`/`analytical_only`, `bayesian_lcb`/`lcb`, `thompson`; `beta` defaults to 0.25)",
            "Certified symmetric GEV and SPD refinement: `sym_gev_exact_residual`, `sym_gev_exact_rayleigh`, `sym_gev_b_orthonormalize`, `sym_gev_subset_refine`, `sym_gev_subset_refine_block2`, `ogita_aishima_sygev_refine`, `spd_solve_refine`",
            "Certified scalars and batched SIMD slices: optional `ln_fast` and `ln_fast_slice`, `ln_certified[_slice]`, `ln1p_certified`, `log2_certified`, `log10_certified`, `exp_certified[_slice]`, `expm1_certified`, `atan_certified`, `half_minus_atan_over_pi`, `one_minus_sum`, `erfcx_certified[_slice]`, `erfcx_deriv_certified[_slice]`, `erfcx_deriv_slice`, `erfc_certified`, `erf_certified`, `lambert_w0_certified`, `lambert_wm1_certified`, `phi1_certified[_slice]`, `phi2_certified[_slice]`, `sinpi_certified[_slice]`, `cospi_certified[_slice]`, `sincospi_certified[_slice]`, `sinhc_pair_certified`, `log_add_exp_certified`, `log_sum_exp_certified`",
            "Kahan/SIAM primitives: `ldexp_f64`, `atan2_certified`, `asin_certified`, `acos_certified`, `blue_norm2`, `angle_rad`, `acute_angle_rad`, `subspace_angles_rad`, `log1mexp`, `log_sinh_positive`, `asinc_certified`, `asinc_deriv_certified`, `fast_acc_sum`, `exact_sum_sign`, `fab_sum`, `welford_stats`, `chan_merge`, `ruiz_equilibrate`, `solve_quadratic_real`, `kahan_triangle_area`, `comp_horner`, `comp_clenshaw`, `robust_complex_div`, `safe_givens`, `mgs2_reorthogonalize`",
            "Half precision and rank-invariant reductions: `sum_f16`, `sum_bf16`, `repro_sum_f16`, `repro_sum_bf16`, `dot_f16`, `dot_bf16`, `gemm_f16`, `gemm_bf16`, `repro_sum`, `repro_dot`",
            "DLPack zero-copy: `dlpack_sum2`, `dlpack_repro_sum`, `dlpack_dot2`, `dlpack_repro_dot` (NumPy, PyTorch, JAX, and other CPU producers). Header: `include/rgsafemath_dlpack.h`",
            "PyTorch: `python/rgsafemath/torch_ops.py` custom ops `rgsafemath::sum2`, `rgsafemath::repro_sum`, `rgsafemath::dot2`, `rgsafemath::repro_dot`, `rgsafemath::gemm_exact_residual`, `rgsafemath::erfcx`, `rgsafemath::erfcx_deriv`, `rgsafemath::lambert_w0`, `rgsafemath::log_sum_exp`, and `rgsafemath::ozaki2_matmul` with zero silent host copies (`DeviceContractError` on unsupported devices), native CUDA device kernels in `integrations/gpu_ozaki/rgsafemath_cuda_ops.cu` loaded by `register_cuda_ops`, FakeTensor meta kernels, and autograd. CPU tensors go through DLPack. A device with no registered kernel is not copied back to the host. Live RTX 5070 PyTorch CUDA zero-host-copy verification: 4 passed",
            "JAX: `python/rgsafemath/jax_ops.py` drop-in row-batched XLA FFI (`axis`, `keepdims`, `jit`, nested `vmap`, `grad`, explicit `mode=\"repro\"|\"accurate\"|\"native\"`). `repro` and `accurate` require strict float64 and do not downgrade when `jax_enable_x64` is false. Backed by `integrations/jax_ffi/rgsafemath_jax_ffi.cpp`, which is not a default CMake or Meson target. CUDA execution is `integrations/jax_ffi/rgsafemath_jax_cuda_ffi.cu`: device-resident float64 buffers and the XLA platform stream, with no host staging and no `cudaMemcpy` in that unit. CPU row kernels stay in the C++ FFI. Offline tiles come from `integrations/jax_ffi/tune_rows_kt.py` and the Kernel Tuner correctness gate in `integrations/autotune/`. Live RTX 5070 JAX CUDA XLA FFI verification: 6 passed, 0 skipped, CUDA 13.4, JAX 0.12.1",
        ],
    ),
    (
        "Google Highway",
        [
            "`include/rgsafemath_highway.h` and `integrations/highway/rgsafemath_highway.cc`: `rgsafemath_hwy_target_name`, `rgsafemath_hwy_sum2`, `rgsafemath_hwy_dot2`, `rgsafemath_hwy_erfcx_slice`, `rgsafemath_hwy_exp_slice`, `rgsafemath_hwy_phi1_slice`, `rgsafemath_hwy_phi2_slice`, `rgsafemath_hwy_log_sum_exp`",
        ],
    ),
    (
        "Multi-vendor Q16.112 CRT (GPU, AMX, VNNI)",
        [
            "`integrations/gpu_ozaki/rgsafemath_ozaki2_v2_gpu.cu`: zero-FP64-loop Q16.112 Barrett39 CRT, Cauchy-Schwarz L2 scaling, and Kahan guards. The same bits are checked on RTX 5070, TITAN RTX, A100, L40S, H100, and MI210",
            "`integrations/gpu_ozaki/rgsafemath_nvrtc_jit.hpp` (`rgsm::nvrtc_jit`): NVRTC specialization of Q16.112 quantize, the Q16.112 CRT epilogue, and the 67-limb `ReproAcc` row sum, with a process-map plus disk PTX cache (`$XDG_CACHE_HOME/rgsafemath/nvrtc_ptx` or `/tmp/rgsafemath_nvrtc_cache`) and `GpuBayesianBandit` (18 arms, LinLCB `beta = 1`). `benchmarks/results/gpu_nvrtc_cub_rtx5070.json` (RTX 5070, `sm_120`): warm JIT quantize 1.83x-1.89x and CRT epilogue 1.09x-1.16x versus AOT, 0 mismatches; bandit `speedup_vs_default` 1.87161725, 2.67281104, and 3.49229811. CUB `gpu_to_gpu` adversarial cancellation returns `0x0000000000000000` and `cub_max_abs_err` `1e+16`; GPU `ReproAcc` stays at 0 ULP and order-invariant",
            "`integrations/gpu_ozaki/rgsafemath_ozaki2_gpu.cu` and `integrations/gpu_ozaki/rgsafemath_cpu_etp.cc`: earlier GPU kernel and the host error-free product path",
            "`integrations/gpu_ozaki/rgsafemath_amx_ozaki2.cc`: Intel Xeon AMX (`_tile_dpbssd`). `integrations/gpu_ozaki/rgsafemath_vnni_ozaki2.cc`: AMD Zen 5 AVX-512 VNNI (`_mm512_dpbusd_epi32`). Together with the GPUs that is 8 architectures and 3 vendors at 0-bit difference",
            "`integrations/gpridge/rgsafemath_gpr_cholesky_bench.cu` and `rgsafemath_gpr_training_product.cu`: GPU-resident blocked Cholesky and NLML for the `SexpatCF` 1/r Gaussian process. `benchmarks/results/gpridge_e2e_rtx5070.json` and `benchmarks/results/gpridge_e2e_n8192_rtx5070.json` are the DD-verified RTX 5070 (`sm_120`, CUDA 13.4) end-to-end comparison against cuSOLVER FP64 and RIKEN GEMMul8 at `N = 1040`, `2048`, `4096`, and `8192`: all 52 method rows have `info` 0 and `mean_err_within_half: true`, including `goal_cert_s8`. Q16.112 `s = 12` `max_mean_err` is `5.864e-13`, `2.022e-13`, `7.371e-12`, and `1.157e-12` (49x-86x versus the previous `2.865e-11`, `1.322e-11`, and `6.325e-10` at the first three sizes). At `N = 8192`, Q16.112 `s = 14` is 167.360 ms (`max_mean_err` `1.575e-15`) versus GEMMul8 `s = 14` fast 189.884 ms (`1.131e-14`) and accurate 197.231 ms (`1.270e-14`), 2.76x faster than cuSOLVER FP64 at 461.251 ms. `goal_cert_crt_pcg` is 161.415 ms and beats Q16.112 `s = 14` and every GEMMul8 setting",
        ],
    ),
    (
        "HPC, ML, and AD integrations",
        [
            "MPI: `include/rgsafemath_mpi.h` (`rgsafemath_mpi_context_t`, associative `ReproAcc` and `Sum2` user ops and collectives over MPI-3, plus commutative `rgsafemath_mpi_reduce_output_lattice_residues`, which modular-adds packed uint8 output-lattice residues across ranks before the root rounds once)",
            "UCX: `include/rgsafemath_ucx.h` (`rgsafemath_ucx_allreduce_repro_tag`, `rgsafemath_ucx_reduce_repro_am`)",
            "Enzyme AD: `include/rgsafemath_enzyme.h` forward and reverse registrations for `erfcx`, Lambert W0, `phi1`, `repro_sum`, `sum2`, `log_sum_exp`, and `dot2`",
            "Cap'n Proto: `schemas/rgsafemath.capnp`. MLIR: `integrations/mlir/rgsafemath_kernels.mlir`",
            "DLPack C header: `include/rgsafemath_dlpack.h`, used by the Python `dlpack_*` entry points",
            "HPC / EESSI 2026.06 + stackhands (`workflow/Snakefile`, `config/stackhands-tools.yaml`, `config/hpc.yaml`, `config/eessi_no_host_cmake.ini`, `easyconfigs/r/rgsafemath/rgsafemath-0.7.0-GCCcore-15.2.0.eb`): SHA-256-pinned `eb-local` 3.17.2, `eessi-arch-guard` 0.7.1, `eb-keep-logs` 0.7.1, `eb-staged-rebuild` 3.6.1, and `eb-stack` 0.17.1; status-checked `eessi-arch-guard --shell --strict`, `eb-local dev --pure --strict`, `eb-local check` on every built artifact, paired generic vs `-C target-cpu=native` A/B target (`stackhands_native_ab`), GPU target (`gpu_verify`), EasyBuild overlay/closure/ledger/publish lifecycle, and Slurm profiles `profiles/{slurm,terra,snellius,elja}` (`cluster-generic` + atomic `.rc` sidecar on non-accounting clusters)",
        ],
    ),
]


def _fill(text: str) -> str:
    return text.replace("__VERSION__", rel.VERSION).replace("__MAJOR_MINOR__", rel.MAJOR_MINOR)


def _section_lines() -> list[str]:
    lines: list[str] = []
    for title, bullets in SECTIONS:
        lines.append(f"## {title}")
        lines.append("")
        lines.extend(f"- {bullet}" for bullet in bullets)
        lines.append("")
    return lines


def render_index() -> str:
    lines = [
        "# rgsafemath",
        "",
        "> Certified compensated floating-point, multi-vendor Q16.112 Ozaki Scheme II CRT GEMM and Cholesky (CUDA, HIP, Intel AMX, AMD Zen 5 VNNI), Kahan Mindless.pdf / SIAM SISC safety primitives, Sollya/AAA minimax special functions, Google Highway multi-ISA SIMD, and rank-invariant HPC/ML/AD integrations in Rust (`no_std + alloc`), C11, C++20, Fortran 2008, and Python.",
        "",
        "- Homepage: https://rgsafemath.rgoswami.me",
        "- Ozaki-II and hardware instruction matrix: https://rgsafemath.rgoswami.me/explanation/ozaki_and_hardware.html",
        "- Full API index: https://rgsafemath.rgoswami.me/llms-full.txt (`docs/llms-full.txt`)",
        "- Public Antics analytics: https://antics.turtletech.us/share/5cfd7f90-5d0f-4d97-a4f4-2c9640dfd9f2",
        "- Repository: https://github.com/OmniPotentRPC/rgsafemath",
        "- Version: __VERSION__",
        "- Rust crate: `rgsafemath-core` __MAJOR_MINOR__ (C ABI crate `rgsafemath-capi`)",
        "- Python package: `rgsafemath` (PyO3, NumPy, SIMD array kernels, DLPack, PyTorch, JAX)",
        "- Generated by `docs/render_index.py` from `Cargo.toml`. Do not edit by hand.",
        "",
    ]
    lines.extend(_section_lines())
    return _fill("\n".join(lines).rstrip() + "\n")


def render_index_full() -> str:
    lines = [
        "# rgsafemath -- complete machine-readable reference",
        "",
        "`rgsafemath` v__VERSION__ (MIT, OmniPotentRPC/rgsafemath, https://rgsafemath.rgoswami.me) is a zero-dependency `no_std + alloc` core with a C11 ABI, C++20 wrappers, a Fortran 2008 module, and a Python package. It provides IEEE-754 binary64, f16, and bf16 compensated arithmetic, multi-vendor Q16.112 Ozaki Scheme II CRT matrix products and blocked Cholesky (CUDA, HIP, Intel AMX, AMD Zen 5 VNNI), Kahan Mindless.pdf and SIAM SISC/SIMAX safety primitives, Sollya-certified elementary kernels, AAA/Mobius rational-minimax special functions, directed-rounding interval enclosures, and an exact dyadic-rational oracle.",
        "",
        "Cargo dependency: `rgsafemath-core = \"__MAJOR_MINOR__\"`. For `no_std + alloc`, set `default-features = false`.",
        "",
        "Generated by `docs/render_index.py` from `Cargo.toml`. Edit that script and rerun it. Do not edit this file by hand.",
        "",
    ]
    lines.extend(_section_lines())
    lines.extend(
        [
            "## Hardware instruction buckets",
            "",
            "Full breakdown: https://rgsafemath.rgoswami.me/explanation/ozaki_and_hardware.html",
            "",
            "- Bypasses the 1:64 FP64 pipe on AI and workstation GPUs: INT8 `IMMA` / `MFMA` GEMM, Intel AMX (`_tile_dpbssd`), AMD Zen 5 AVX-512 VNNI (`_mm512_dpbusd_epi32`), AVX-512F and AVX2 `vpmuludq`, the zero-FP64-loop 128-bit Q16.112 Barrett39 CRT (`__umul64hi`, 39-bit shifts, `__clzll`), Cauchy-Schwarz L2 scaling (`uint64` plus FP32 `__fmaf_rn`), `ReproAcc` limb reductions, and GPU-resident blocked Cholesky trailing SYRK/TRSM.",
            "- Runs explicit non-contracted FP64 for the certified elementary and special functions with their SIMD slices, `sum2` / `dot2`, and the Kahan/SIAM scalar guards. Scalar calls and SIMD slices of these functions return the same bits on every CPU. `erfcx`, its derivative, `sum2`, and `dot2` also have CUDA kernels; `erfcx` and its derivative return the CPU bits there. The other functions run on the CPU only.",
            "- `repro_sum` is reproducible finite summation. Ordinary `repro_dot` products use one `two_prod` before `ReproAcc`. Extreme finite products use the exact base-`2^-2148` fallback and then one nearest-even rounding. That fallback is not the `repro_sum` contract. Finite `Interval` `+`, `-`, `*`, `div_scalar`, and `square` are a separate 1 ULP outward contract.",
            "",
        ]
    )
    return _fill("\n".join(lines).rstrip() + "\n")


def main(argv: list[str]) -> int:
    if argv not in ([], ["--check"], ["--write"]):
        print("usage: render_index.py [--write | --check]", file=sys.stderr)
        return 2
    expected = {INDEX: render_index(), INDEX_FULL: render_index_full()}
    if argv == ["--check"]:
        stale = [
            path.name
            for path, text in expected.items()
            if not path.is_file() or path.read_text(encoding="utf-8") != text
        ]
        if stale:
            print(
                "stale or missing: " + ", ".join(stale) + "; run python3 docs/render_index.py",
                file=sys.stderr,
            )
            return 1
        print(f"docs/llms.txt and docs/llms-full.txt carry {rel.VERSION}")
        return 0
    for path, text in expected.items():
        path.write_text(text, encoding="utf-8")
        print(f"wrote {path.relative_to(ROOT)} ({len(text)} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
