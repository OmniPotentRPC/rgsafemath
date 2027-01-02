// MIT License
// Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>

//! # `rgsafemath-core`
//!
//! SOTA certified compensated floating-point arithmetic, SIMD error-free
//! transformations, Ozaki Scheme II modular GEMM/Gram kernels, Sollya-certified
//! elementary reductions, and directed-rounding error enclosures.
//!
//! Designed as a zero-bloat Rust core with C11, C++20, Fortran 2008, and Python
//! bindings for the OmniPotentRPC / `scimap` scientific ecosystem (`amsel`,
//! `rsx-rs`, `rgpot`, `rgmin`, `rgsaddle`, `rgflux`, `rgdesc`).
//!
//! # Floating-point environment
//!
//! The exact functions return the same bits in every floating-point environment of x86-64 and
//! AArch64, for example where the calling program rounds up or takes subnormal numbers for zeros.
//! They leave that environment as it is. All other functions need the default one.

#![cfg_attr(not(feature = "std"), no_std)]
#![cfg_attr(
    all(target_arch = "nvptx64", feature = "nvptx-kernel"),
    feature(abi_ptx, stdarch_nvptx)
)]

extern crate alloc;

#[cfg(all(target_arch = "nvptx64", feature = "nvptx-kernel"))]
mod device;

#[cfg(feature = "std")]
mod parallel;
#[cfg(feature = "std")]
pub use parallel::parallel_workers;

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
mod simd_wasm;
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
mod wasm_select;

mod accurate;
pub mod affine_norm;
pub mod batchgeom;
pub mod binary128;
pub mod bounds;
pub mod centered_crt;
pub mod cert;
pub mod circular;
pub mod cutoff;
pub mod dense;
pub mod dispatch;
pub mod double_double;
pub mod eft;
pub mod eig_cert;
pub mod elem;
mod environment;
pub mod erfcx_moments;
pub mod exact;
pub mod frameops;
pub mod goal_cert;
pub mod gth_dense;
pub mod half;
#[cfg(all(feature = "std", target_arch = "x86_64"))]
mod half_gemm;
pub mod hwtopo;
pub mod hyperbolic;
mod interval_elementary;
// The builds without SIMD use only part of it.
#[cfg_attr(not(all(feature = "std", target_arch = "x86_64")), allow(dead_code))]
pub mod lanes;
pub mod logdet_moment;
mod opt;
pub mod ordered;
pub mod outward;
pub mod ozaki;
pub mod partial;
pub mod power;
pub mod precision;
#[cfg(all(feature = "std", any(target_arch = "x86_64", target_arch = "aarch64")))]
mod quick;
#[cfg(all(feature = "std", any(target_arch = "x86_64", target_arch = "aarch64")))]
mod quick_tables;
pub mod repro;
pub mod residual_bounds;
#[cfg(all(feature = "std", target_arch = "x86_64"))]
mod residue_u8;
mod scan;
mod shared;
mod short_rows;
pub mod siam;
pub mod sigmoid;
pub mod simpson;
pub mod spd;
pub mod special;
pub mod statistics;
pub mod tuned_profiles;
mod wide_sum;

pub use affine_norm::{affine_norm_definitely_outside, affine_norm_sq_cmp};
pub use binary128::{Acc, Arith, Binary128, Binary128Interval, Binary128Opts, Block, Tier};
pub use bounds::{
    BoundKind, BudgetError, EXACT_BITS, ErrorBound, Ladder, Need, TierProfile, gamma_for,
    magnitude_upper, next_sound_rung, ulp,
};
pub use centered_crt::{
    CENTERED_MODULI, CenterMode, CenteredCrtError, CenteredCrtGemm, CenteredCrtModeCost,
    CenteredCrtRecommendation, ExactGemmBackend, ExactGemmSelect, ODD_LATTICE_MODULI,
    OutputLatticePacked, OutputLatticePlan, OutputLatticeScaling, OutputLatticeSplitKPartial,
    SplitKPartial, centered_crt_gemm_i64, centered_crt_recommended_mode,
    centered_crt_split_k_partial, exact_gemm_dispatch, exact_gemm_dispatch_colmajor,
    exact_gemm_dispatch_colmajor_into, exact_gemm_dispatch_into, merge_output_lattice_partials,
    merge_split_k_partials, output_lattice_crt_gemm, output_lattice_exact_gemm,
    output_lattice_finalize_from_residues, output_lattice_integer_from_residues,
    output_lattice_mod_add_inplace, output_lattice_pack_residues, output_lattice_split_k_partial,
    plan_output_lattice, plan_output_lattice_with, residue_gemm_mod_u8,
};
pub use cert::{ErrorClass, Interval, exact_dot_f64, exact_sum_f64, gamma};
pub use circular::{
    cos_certified, cos_certified_slice, sin_certified, sin_certified_slice, sincos_certified,
    sincos_certified_slice, tan_certified,
};
pub use cutoff::division_cutoff_ge;
pub use dispatch::{
    BanditError, BanditState, BayesianDispatcher, ContextualBandit, DispatchPolicy,
    DispatcherStats, ExactGemmArm, context_features,
};
#[cfg(feature = "std")]
pub use dispatch::{
    global_dispatcher_observe, global_dispatcher_reset, global_dispatcher_select,
    global_dispatcher_set_policy, global_dispatcher_stats,
};
pub use double_double::{dd_axpy, dd_divide, dd_dot};
pub use eft::{
    Neumaier, Sum2, add_scaled_sum2, add_slice_sum2, col_sums_colmajor, col_sums_nonneg_colmajor,
    csr_dot2_residual, dot_k, dot_plain, dot2, dot2_dekker, dot2_seq, exact_fma_ro, fast_two_sum,
    gemm_dot2, gemm_dot2_colmajor, gemv_dot2, gemv_dot2_colmajor, gemv_sum2_colmajor, mean2,
    mean2_by, mean2_rows, row_sums_add_colmajor, row_sums_colmajor, sum_k, sum_plain, sum2,
    sum2_acc, sum2_rows, sum2_seq, two_prod, two_prod_fma, two_sum, unit_roundoff,
    verify_no_fp_contraction,
};
pub use eig_cert::{
    ClusterSubspaceBound, ExactGevError, GevRefineReport, GsvdCertBound, SymMatrixFnResult,
    TRIPLE_LIMBS, gsvd_certified_bounds, ogita_aishima_sygev_refine,
    ogita_aishima_sygev_refine_colmajor, spd_solve_refine, spd_solve_refine_colmajor,
    sym_gev_b_orthonormalize_colmajor, sym_gev_cluster_subspace_bound, sym_gev_exact_rayleigh,
    sym_gev_exact_residual, sym_gev_exact_residual_colmajor, sym_gev_subset_refine,
    sym_gev_subset_refine_block2_colmajor, sym_gev_subset_refine_colmajor,
    sym_gev_subset_refine_compact_wy, sym_gev_subset_refine_compact_wy_colmajor,
    sym_matrix_exp_certified, sym_matrix_sqrt_certified,
};
pub use elem::{
    ATAN_POLY_REL_BOUND, ELEM_CERTIFIED_MAX_ULP, EXP_POLY_REL_BOUND, EXPM1_POLY_REL_BOUND,
    FRAC_1_PI_HI, FRAC_1_PI_LO, LN2_HI, LN2_LO, PI_2_HI, PI_2_LO, acos_certified_slice,
    acos_certified_slice_parallel, asin_certified_slice, asin_certified_slice_parallel,
    atan_certified, atan_certified_slice, atan_certified_slice_parallel, atan2_certified_slice,
    atan2_certified_slice_parallel, exp_certified, exp_certified_slice,
    exp_certified_slice_inplace, expm1_certified, expm1_certified_slice,
    expm1_certified_slice_parallel, half_minus_atan_over_pi, ln_certified, ln_certified_slice,
    ln_fast, ln_fast_slice, ln_reduced, ln1p_certified, ln1p_certified_slice,
    ln1p_certified_slice_parallel, log2_certified, log10_certified, one_minus_sum,
};
pub use environment::{fp_env_is_default, with_default_fp_env};
pub use erfcx_moments::{
    ERFCX_MOMENTS_MAX_ORDER, ErfcxGap, ErfcxMomentMethod, ErfcxMoments, erfcx_gap_certified,
    erfcx_moments_certified,
};
pub use exact::{DenseResidualError, gemm_exact_residual, gemm_exact_residual_colmajor};
pub use frameops::{
    CellGeometry, TriclinicCell, cell_geometry_certified, triclinic_cell_certified,
};
pub use goal_cert::{
    GoalCertError, GoalCertGpBounds, GoalCertRefineResult, GoalCertResult, goal_cert_gp_posterior,
    goal_cert_gp_posterior_colmajor, goal_cert_pcg_refine, goal_cert_pcg_refine_colmajor,
};
pub use gth_dense::{
    CUDA_GTH_ENTRY_POINTS, CUDA_GTH_KERNELS_SRC, GTH_CANONICAL_BLOCK, GTH_DEFAULT_MIN_PIVOT,
    GthBatchWork, GthConfig, GthError, GthIntervalSolution, GthTripletFactor, GthWork,
    equilibrate_pow2, graph_laplacian_effective_resistance, gth_block_half, gth_degroot_stationary,
    gth_eliminate_batched_4, gth_eliminate_batched_4_with_scratch, gth_eliminate_batched_8,
    gth_eliminate_batched_8_with_scratch, gth_eliminate_front, gth_friedkin_johnsen_solve,
    gth_front_rounding_count, gth_solve_batched_4, gth_solve_batched_8, gth_solve_colmajor,
    gth_sym_eliminate_batched_4, gth_sym_eliminate_batched_4_with_scratch,
    gth_sym_eliminate_batched_8, gth_sym_eliminate_batched_8_with_scratch, gth_sym_eliminate_front,
    gth_sym_front_rounding_count, gth_sym_solve_batched_4, gth_sym_solve_batched_8,
    gth_sym_solve_colmajor, gth_triplet_factor, gth_triplet_interval_certify, gth_triplet_solve,
    gth_triplet_solve_transpose,
};
pub use half::{
    bf16_to_f64, dot_bf16_certified, dot_f16_certified, f16_to_f64, f64_to_bf16, f64_to_f16,
    gemm_bf16_certified, gemm_f16_certified, repro_sum_bf16, repro_sum_f16, sum_bf16_certified,
    sum_f16_certified,
};
pub use hwtopo::{HardwareTopology, TopologySource};
pub use hyperbolic::{
    acosh_certified, asinh_certified, atanh_certified, cosh_certified, cosh_certified_slice,
    sinh_certified, sinh_certified_slice, sinhcosh_certified, sinhcosh_certified_slice,
    tanh_certified, tanh_certified_slice,
};
pub use lanes::batched::{
    TriDiag, TriSign, TriTrans, TriUpLo, TrsmError, TrsmWork, add_sum2_batched_4,
    add_sum2_batched_8, axpy_nonneg_batched_4, axpy_nonneg_batched_8, axpy_sum2_batched_4,
    axpy_sum2_batched_8, col_sums_batched_4_colmajor, col_sums_batched_8_colmajor,
    col_sums_nonneg_batched_4_colmajor, col_sums_nonneg_batched_8_colmajor, dot_nonneg_batched_4,
    dot_nonneg_batched_8, dot2_batched_4, dot2_batched_8, dot2_scalar_batched_4,
    dot2_scalar_batched_8, row_sums_batched_4_colmajor, row_sums_batched_8_colmajor, sum_nonneg,
    sum_nonneg_batched_4, sum_nonneg_batched_8, sum2_batched_4, sum2_batched_8,
    trsm_dot2_batched_4_colmajor, trsm_dot2_batched_4_colmajor_with_work,
    trsm_dot2_batched_8_colmajor, trsm_dot2_batched_8_colmajor_with_work, trsm_dot2_colmajor,
    trsm_dot2_colmajor_with_work,
};
pub use logdet_moment::{logdet_moment_bounds, logdet_moment_from_spectrum};
pub use opt::{
    Boundary, DEFAULT_CHUNK_ELEMS, DEFAULT_PARALLEL_THRESHOLD, DEFAULT_STENCIL_CHUNK_CELLS,
    DEFAULT_TWOSUM_PREFIX, GridLayout, GridNeighbors, GridOrder, LONG_TWOSUM_PREFIX,
    MAX_STENCIL_STEPS, MemoryWalk, PrefetchDistance, ProductFloor, ReduceLaneSplit, ReduceMerge,
    ReduceNormTail, ReduceOptions, ReducePrefetch, ReduceProof, ReduceShare, StencilBody,
    StencilMemory, StencilOptions, StencilTable, StencilThreads, VectorLayout, WalkOptions,
    angle_rad_plain, blue_norm2_with, dot_plain_masked, dot_plain_par, dot_plain_simd,
    dot_plain_unguarded3, dot_plain_walk, dot2_with, hilbert2, hilbert2_cell, hilbert3,
    hilbert3_cell, l1_stream_elems, l1d_bytes, morton2, morton2_cell, morton3, morton3_cell,
    norm2_plain, norm2_plain_masked, norm2_plain_par, norm2_plain_unguarded3, norm2_plain_walk,
    peano2, peano2_cell, peano3, peano3_cell, place_local,
};
pub use ordered::{OrderedError, OrderedF64, OrderedOp};
pub use ozaki::{
    F64_EXACT_INTEGER_MAX, MAX_CRT_CHUNK, OZAKI_II_FP8_E4M3_MODULI, OZAKI_II_INT8_MODULI,
    OZAKI_II_INT8_MODULI_20, OzakiAccuracyPlan, OzakiCsShift, OzakiError, OzakiGemm, OzakiMode,
    OzakiScalePolicy, f64_to_fp8_e4m3, f64_to_fp8_e5m2, fp8_e4m3_to_f64, fp8_e5m2_to_f64,
    gram_upper_f32, gram_upper_f64, gram_upper_f64_simd, gram_upper_ozaki_ii, gram_upper_u64,
    ozaki_fp8_e4m3_gemm, ozaki_fp8_e5m2_gemm, ozaki_moduli_for_condition, ozaki_moduli_for_error,
    ozaki2_certified_cs_shift, ozaki2_dot, ozaki2_gemm, ozaki2_gemm_adaptive, ozaki2_gemm_colmajor,
    ozaki2_gemm_into, ozaki2_gemm_into_colmajor, ozaki2_sqrt_half_product_lo,
    plan_ozaki_fp8_slices, plan_ozaki2_moduli, u64_values_fit_f64,
};
pub use partial::{
    PartialSum, SumDigits, merge_partial_sums, repro_sum_columns, round_partial_sums,
};
pub use power::{cbrt_certified, hypot_certified, pow_certified};
pub use precision::{
    ErrorBudget, EscalationSignal, FLAG_ALLOW_EMULATION, FLAG_REQUIRE_CERTIFIED_ENCLOSURE,
    FLAG_REQUIRE_RANK_INVARIANT, FLAG_RETURN_BEST_ON_EXHAUSTED, PrecisionTier,
    SIGNAL_CALLER_REJECTED, SIGNAL_NAN_DETECTED, SIGNAL_OVERFLOW, SIGNAL_UNDERFLOW_SUBNORMAL,
    next_rung,
};
pub use repro::{
    EXACT_TRIPLE_ACC_WIRE_BYTES, ExactTripleAcc, REPRO_ACC_WIRE_BYTES, REPRO_LIMBS, ReproAcc,
    exact_dot3, repro_dot, repro_dot_rows, repro_sum,
};
pub use residual_bounds::{
    InverseResidualBound, ResidualBoundError, ResidualDims, fma_residual_bound_colmajor,
    inverse_residual_bound, row_abs_upper_colmajor,
};
pub use short_rows::dot2_rows;
pub use siam::{
    BlockingLevel, EquilibrationResult, WeightedWelfordState, WeiszfeldResult, WelfordState,
    acos_certified, acute_angle_rad, acute_angle_rad_with_norms, angle_rad, angle_rad_with_norms,
    asin_certified, asinc_certified, asinc_deriv_certified, atan2_certified, blue_norm2,
    blue_norm2_rows, chan_merge, comp_clenshaw, comp_horner, exact_sum_sign, fab_sum, fast_acc_sum,
    flyvbjerg_petersen_blocking, flyvbjerg_petersen_certified_se,
    flyvbjerg_petersen_weighted_blocking, fused_norm_dot, fused_norm_dot_parallel,
    kahan_triangle_area, l1_distance_certified, ldexp_f64, log_sinh_positive, log1mexp,
    log1mexp_slice, lp_distance_certified, lp_norm_certified, mgs2_reorthogonalize,
    mser_equilibration, robust_complex_div, ruiz_equilibrate, ruiz_equilibrate_colmajor,
    ruiz_equilibrate_with_iters, ruiz_equilibrate_with_iters_colmajor, safe_givens,
    solve_quadratic_real, subspace_angles_rad, suffix_scatter_equilibration, weighted_chan_merge,
    weighted_welford_stats, weiszfeld_geometric_median_certified, welford_stats,
};
pub use sigmoid::{
    log_sigmoid_certified, log_sigmoid_certified_slice, log_sigmoid_f32_slice, sigmoid_certified,
    sigmoid_certified_slice, sigmoid_f32_slice,
};
pub use simpson::{SimpsonError, simpson_sum_certified, simpson_weights_certified};
pub use spd::{
    CUDA_PACKED_SPD_ENTRY_POINTS, CUDA_PACKED_SPD_KERNELS_SRC, DppMapResult, OzakiCholeskyStats,
    SpdFactor, SpdFactorError, StorageOrder, dpp_greedy_map_certified, packed_lower_len,
    packed_trsm_dot2, proves_noise_floor, proves_noise_floor_packed, proves_positive_definite,
    proves_positive_definite_packed, schur_rank1_residual_certified, schur_rank1_update_certified,
};
pub use special::{
    ERFCX_MOBIUS_REL_BOUND, cos_deg_certified, cospi_certified, cospi_certified_slice,
    erf_certified, erf_certified_slice, erf_certified_slice_parallel, erf_diff_certified,
    erfc_certified, erfc_certified_slice, erfc_certified_slice_parallel, erfcx_certified,
    erfcx_certified_slice, erfcx_deriv, erfcx_deriv_certified, erfcx_deriv_certified_slice,
    erfcx_deriv_slice, ewald_split_lambda_certified, lambert_w0_certified, lambert_wm1_certified,
    log_add_exp_certified, log_softmax_rows, log_sum_exp_certified, log_sum_exp_rows,
    phi1_certified, phi1_certified_slice, phi2_certified, phi2_certified_slice, sin_deg_certified,
    sincos_deg_certified, sincospi_certified, sincospi_certified_slice, sinhc_pair_certified,
    sinpi_certified, sinpi_certified_slice,
};
pub use statistics::{
    PebayCovState, beta_inc_certified, beta_quantile_certified, brier_score_certified,
    entropy_bits_certified, gamma_inc_certified, lag1_autocorr_certified, ln_beta_certified,
    ln_gamma_certified, log_loss_certified, normal_cdf_certified, normal_isf_certified,
    normal_pdf_certified, normal_quantile_certified, normal_sf_certified, pebay_cov_stats,
    student_t_cdf_certified, student_t_quantile_certified, student_t_sf_certified,
};
pub use tuned_profiles::{
    A100_SM80_PROFILE, ARM_NEON_PROFILE, CpuTunedProfile, GpuTunedProfile, PORTABLE_PROFILE,
    RTX5070_SM120_PROFILE, X86_AVX2_PROFILE, ZEN5_AVX512_PROFILE, default_cpu_profile,
    runtime_cpu_profile,
};
pub use wide_sum::exact_weighted_dot;

#[cfg(feature = "ndarray")]
pub mod ndarray_ext {
    //! Optional `ndarray` convenience wrappers over [`crate::eft`] and [`crate::ozaki`].

    use alloc::borrow::Cow;
    use alloc::vec::Vec;

    use ndarray::{Array1, Array2, ArrayView1, ArrayView2};

    use crate::eft::{gemm_dot2, gemv_dot2};
    use crate::ozaki::{OzakiMode, ozaki2_gemm};

    fn contiguous_1d<'a>(v: &'a ArrayView1<'_, f64>) -> Cow<'a, [f64]> {
        match v.as_slice() {
            Some(s) => Cow::Borrowed(s),
            None => Cow::Owned(v.iter().copied().collect()),
        }
    }

    fn contiguous_2d<'a>(a: &'a ArrayView2<'_, f64>) -> Cow<'a, [f64]> {
        match a.as_slice() {
            Some(s) => Cow::Borrowed(s),
            None => Cow::Owned(a.iter().copied().collect()),
        }
    }

    fn vec_to_array2(m: usize, n: usize, v: Vec<f64>) -> Array2<f64> {
        let Ok(arr) = Array2::from_shape_vec((m, n), v) else {
            unreachable!("output length is m * n");
        };
        arr
    }

    /// Compensated `y = A * x` via SIMD `Dot2`.
    pub fn gemv_dot2_nd(a: ArrayView2<f64>, x: ArrayView1<f64>) -> Array1<f64> {
        let (m, k) = a.dim();
        let a_buf = contiguous_2d(&a);
        let x_buf = contiguous_1d(&x);
        let mut out = alloc::vec![0.0; m];
        gemv_dot2(&a_buf, m, k, &x_buf, &mut out);
        Array1::from_vec(out)
    }

    /// Compensated `C = A * B` via SIMD `Dot2`.
    pub fn gemm_dot2_nd(a: ArrayView2<f64>, b: ArrayView2<f64>) -> Array2<f64> {
        let (m, k) = a.dim();
        let (bk, n) = b.dim();
        assert_eq!(k, bk, "gemm_dot2_nd: inner dimensions differ");
        let a_buf = contiguous_2d(&a);
        let b_buf = contiguous_2d(&b);
        let mut out = alloc::vec![0.0; m * n];
        gemm_dot2(&a_buf, &b_buf, m, k, n, &mut out);
        vec_to_array2(m, n, out)
    }

    /// Ozaki Scheme II matrix product on `ndarray::ArrayView2`.
    pub fn ozaki2_gemm_nd(
        a: ArrayView2<f64>,
        b: ArrayView2<f64>,
        mode: OzakiMode,
    ) -> (Array2<f64>, Option<Array2<f64>>, usize) {
        let (m, k) = a.dim();
        let (bk, n) = b.dim();
        assert_eq!(k, bk, "ozaki2_gemm_nd: inner dimensions differ");
        let a_buf = contiguous_2d(&a);
        let b_buf = contiguous_2d(&b);
        let res = ozaki2_gemm(&a_buf, &b_buf, m, k, n, mode);
        let val = vec_to_array2(m, n, res.value);
        let bnd = res.abs_bound.map(|v| vec_to_array2(m, n, v));
        (val, bnd, res.moduli)
    }
}
