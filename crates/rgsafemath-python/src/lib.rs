// MIT License
// Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>

//! Python binding of `rgsafemath`.
//!
//! The functions have the names, the signatures and the documentation of the Python package, which
//! only imports them. `arrays` reads the arguments and makes the results.

// The examples in the documentation of a function look like quotations to the lint.
#![allow(clippy::doc_lazy_continuation)]

mod arguments;
mod arrays;
mod assignment;
mod binary128;
mod certificates;
mod dispatcher;
mod dlpack;
mod linalg;
mod ordered;
mod products;
mod reductions;
mod scalars;
mod slices;

// The slot that tells an interpreter without a lock that the module needs none exists since Python
// 3.13. The stable ABI of 3.10 does not have it, and there the flag has no effect.
#[pyo3::pymodule(gil_used = false)]
mod _rgsafemath {
    #[expect(non_upper_case_globals, reason = "Python has this name for it")]
    #[pymodule_export]
    const __version__: &str = env!("CARGO_PKG_VERSION");
    #[pymodule_export]
    use super::assignment::solve_assignment;
    #[pymodule_export]
    use super::binary128::{
        binary128_add, binary128_dot, binary128_format, binary128_from_f64, binary128_gemm_ozaki2,
        binary128_parse, binary128_sum,
    };
    #[pymodule_export]
    use super::certificates::{
        goal_cert_gp_posterior, goal_cert_pcg_refine, goal_cert_unfinished_queries,
    };
    #[pymodule_export]
    use super::dispatcher::{
        dispatcher_reset, dispatcher_set_policy, dispatcher_stats, hardware_topology,
    };
    #[pymodule_export]
    use super::dlpack::{dlpack_dot2, dlpack_repro_dot, dlpack_repro_sum, dlpack_sum2};
    #[pymodule_export]
    use super::linalg::{
        cell_geometry_certified, dpp_greedy_map_certified, graph_laplacian_effective_resistance,
        gsvd_certified_bounds, gth_degroot_stationary, gth_friedkin_johnsen_solve,
        gth_triplet_interval_certify, gth_triplet_solve, mgs2_reorthogonalize,
        ogita_aishima_sygev_refine, ruiz_equilibrate, schur_rank1_residual_certified,
        spd_factor_ozaki_adaptive, spd_solve_refine, subspace_angles_rad, sym_gev_b_orthonormalize,
        sym_gev_cluster_subspace_bound, sym_gev_exact_rayleigh, sym_gev_exact_residual,
        sym_gev_subset_refine, sym_gev_subset_refine_block2, sym_gev_subset_refine_compact_wy,
        sym_matrix_exp_certified, sym_matrix_sqrt_certified, triclinic_cell_certified,
        weiszfeld_geometric_median_certified,
    };
    #[pymodule_export]
    use super::ordered::OrderedF64;
    #[pymodule_export]
    use super::products::{
        centered_crt_gemm_i64, csr_dot2_residual, exact_gemm, gemm_bf16, gemm_dot2,
        gemm_exact_residual, gemm_f16, gemv_dot2, gram_upper_f64_simd, gram_upper_ozaki_ii,
        gram_upper_u64, ozaki_fp8_e4m3_gemm, ozaki_fp8_e5m2_gemm, ozaki2_dot, ozaki2_gemm,
        plan_ozaki_fp8_slices,
    };
    #[pymodule_export]
    use super::reductions::{
        acute_angle_rad, angle_rad, blue_norm2, blue_norm2_rows, blue_norm2_tuned,
        brier_score_certified, comp_clenshaw, comp_horner, dot_bf16, dot_f16, dot_k, dot2,
        dot2_dekker, dot2_rows, dot2_tuned, dot2_tuned_floor, entropy_bits_certified, exact_dot,
        exact_dot3, exact_sum, exact_sum_sign, fab_sum, fast_acc_sum,
        flyvbjerg_petersen_certified_se, l1_distance_certified, lag1_autocorr_certified,
        log_loss_certified, log_softmax_rows, log_sum_exp_certified, log_sum_exp_rows,
        lp_distance_certified, lp_norm_certified, mean2, mean2_by, mean2_rows, one_minus_sum,
        pebay_cov_stats, repro_dot, repro_dot_rows, repro_dot_rows_broadcast, repro_sum,
        repro_sum_bf16, repro_sum_f16, suffix_scatter_equilibration, sum_bf16, sum_f16, sum_k,
        sum2, sum2_rows, weighted_welford_stats, welford_stats,
    };
    #[pymodule_export]
    use super::scalars::{
        acos_certified, acosh_certified, asin_certified, asinc_certified, asinc_deriv_certified,
        asinh_certified, atan_certified, atan2_certified, atanh_certified, cbrt_certified,
        chan_merge, cos_certified, cos_deg_certified, cosh_certified, cospi_certified,
        erf_certified, erf_diff_certified, erfc_certified, erfcx_certified, erfcx_deriv_certified,
        ewald_split_lambda_certified, exact_fma, exp_certified, expm1_certified,
        half_minus_atan_over_pi, hypot_certified, kahan_triangle_area, lambert_w0_certified,
        lambert_wm1_certified, ldexp_f64, ln_certified, ln_fast, ln1p_certified,
        log_add_exp_certified, log_sinh_positive, log1mexp, log2_certified, log10_certified,
        phi1_certified, phi2_certified, pow_certified, robust_complex_div, safe_givens,
        sin_certified, sin_deg_certified, sincos_certified, sincos_deg_certified,
        sincospi_certified, sinh_certified, sinhc_pair_certified, sinhcosh_certified,
        sinpi_certified, solve_quadratic_real, tan_certified, tanh_certified, unit_roundoff,
        verify_no_fp_contraction, weighted_chan_merge,
    };
    #[pymodule_export]
    use super::slices::{
        acos_certified_slice, acos_certified_slice_parallel, asin_certified_slice,
        asin_certified_slice_parallel, atan_certified_slice, atan_certified_slice_parallel,
        atan2_certified_slice, atan2_certified_slice_parallel, cos_certified_slice,
        cosh_certified_slice, cospi_certified_slice, erf_certified_slice,
        erf_certified_slice_parallel, erfc_certified_slice, erfc_certified_slice_parallel,
        erfcx_certified_slice, erfcx_deriv_certified_slice, erfcx_deriv_slice, exp_certified_slice,
        expm1_certified_slice, expm1_certified_slice_parallel, ln_certified_slice, ln_fast_slice,
        ln1p_certified_slice, ln1p_certified_slice_parallel, log_sigmoid_slice, log1mexp_slice,
        phi1_certified_slice, phi2_certified_slice, sigmoid_slice, sin_certified_slice,
        sincos_certified_slice, sincospi_certified_slice, sinh_certified_slice,
        sinhcosh_certified_slice, sinpi_certified_slice, tanh_certified_slice,
    };
}
