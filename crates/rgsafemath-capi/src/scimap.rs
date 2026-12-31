// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>

//! C11 ABI bindings for certified Layer-1 numerical primitives:
//! - `division_cutoff_ge` (exact binary64 division threshold inversion)
//! - `affine_norm_sq_cmp` (exact full-range 3D affine squared-norm predicate)
//! - `exact_weighted_dot` (exact single-rounding `sum w_i x_i y_i`)
//! - `logdet_moment_bounds` (third-order scalar `ln det(I + E)` residual enclosure)
//! - `erfcx_moments_certified` and `erfcx_gap_certified` (jointly certified erfcx moments up to order 64)
//! - `row_abs_upper_cm`, `fma_residual_bound_cm`, and `inverse_residual_bound` (outward matrix residual envelopes)

use core::cmp::Ordering;

use rgsafemath_core::{
    BlockingLevel, CellGeometry, ClusterSubspaceBound, ERFCX_MOMENTS_MAX_ORDER,
    EquilibrationResult, GsvdCertBound, OzakiMode, PebayCovState, ResidualBoundError, ResidualDims,
    TriclinicCell, WeightedWelfordState, affine_norm_sq_cmp, brier_score_certified,
    cell_geometry_certified, cos_deg_certified, division_cutoff_ge, dpp_greedy_map_certified,
    entropy_bits_certified, erf_diff_certified, erfcx_gap_certified, erfcx_moments_certified,
    ewald_split_lambda_certified, exact_weighted_dot, f64_to_fp8_e4m3, f64_to_fp8_e5m2,
    flyvbjerg_petersen_blocking, flyvbjerg_petersen_certified_se,
    flyvbjerg_petersen_weighted_blocking, fma_residual_bound_colmajor, fp8_e4m3_to_f64,
    fp8_e5m2_to_f64, graph_laplacian_effective_resistance, gsvd_certified_bounds,
    gth_degroot_stationary, gth_friedkin_johnsen_solve, gth_triplet_interval_certify,
    gth_triplet_solve, gth_triplet_solve_transpose, inverse_residual_bound, l1_distance_certified,
    lag1_autocorr_certified, log_loss_certified, logdet_moment_bounds, lp_distance_certified,
    lp_norm_certified, mser_equilibration, ozaki_fp8_e4m3_gemm, ozaki_fp8_e5m2_gemm,
    pebay_cov_stats, plan_ozaki_fp8_slices, row_abs_upper_colmajor, schur_rank1_residual_certified,
    schur_rank1_update_certified, sin_deg_certified, sincos_deg_certified,
    suffix_scatter_equilibration, sym_gev_cluster_subspace_bound, sym_matrix_exp_certified,
    sym_matrix_sqrt_certified, triclinic_cell_certified, weighted_chan_merge,
    weighted_welford_stats, weiszfeld_geometric_median_certified,
};

use crate::buffers::{
    area, elem_span, load, optional_span, separate, status, store, store_optional, value, view,
    view_mut,
};
use crate::{
    RGSAFEMATH_ERR_INVALID_ARG, RGSAFEMATH_ERR_NOT_CONVERGED, RGSAFEMATH_ERR_RANGE,
    RGSAFEMATH_ERR_SHAPE, gev_status, map_gth_error, spd_status, storage_order,
};

#[inline]
fn map_residual_err(err: ResidualBoundError) -> i32 {
    match err {
        ResidualBoundError::Shape => RGSAFEMATH_ERR_SHAPE,
        ResidualBoundError::InvalidValue => RGSAFEMATH_ERR_INVALID_ARG,
        ResidualBoundError::NotContracting => RGSAFEMATH_ERR_NOT_CONVERGED,
        ResidualBoundError::Overflow => RGSAFEMATH_ERR_RANGE,
    }
}

/// Return the least binary64 `cut` satisfying `fl_RN(x / divisor) >= bound` for `x >= cut`.
#[unsafe(no_mangle)]
pub extern "C" fn rgsafemath_division_cutoff_ge(bound: f64, divisor: f64) -> f64 {
    division_cutoff_ge(bound, divisor)
}

/// Compare `||q - p + sum_j s[j] * h[j]||_2^2` against `radius^2` exactly.
///
/// `h` is column-major 3x3 (`[h00, h10, h20, h01, h11, h21, h02, h12, h22]`).
/// Writes `-1` (`<`), `0` (`==`), or `+1` (`>`) into `*out_cmp`.
///
/// # Safety
/// `p`, `q`, and `s` must point to 3 readable elements, `h` to 9 readable elements,
/// and `out_cmp` to 1 writable `i32`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_affine_norm_sq_cmp(
    p: *const f64,
    q: *const f64,
    h: *const f64,
    s: *const i32,
    radius: f64,
    out_cmp: *mut i32,
) -> i32 {
    status(|| {
        separate(
            &[elem_span(out_cmp, 1)?],
            &[
                elem_span(p, 3)?,
                elem_span(q, 3)?,
                elem_span(h, 9)?,
                elem_span(s, 3)?,
            ],
        )?;
        let p_s = unsafe { view(p, 3) }?;
        let q_s = unsafe { view(q, 3) }?;
        let h_s = unsafe { view(h, 9) }?;
        let s_s = unsafe { view(s, 3) }?;
        let p_arr = [p_s[0], p_s[1], p_s[2]];
        let q_arr = [q_s[0], q_s[1], q_s[2]];
        let h_cols = [
            [h_s[0], h_s[1], h_s[2]],
            [h_s[3], h_s[4], h_s[5]],
            [h_s[6], h_s[7], h_s[8]],
        ];
        let s_arr = [s_s[0], s_s[1], s_s[2]];
        let ord = affine_norm_sq_cmp(p_arr, q_arr, h_cols, s_arr, radius)
            .ok_or(RGSAFEMATH_ERR_INVALID_ARG)?;
        let code = match ord {
            Ordering::Less => -1,
            Ordering::Equal => 0,
            Ordering::Greater => 1,
        };
        unsafe { store(out_cmp, &[code]) }
    })
}

/// Compute exact single-rounding weighted dot product `sum_i w[i] * a[i] * b[i]`.
///
/// # Safety
/// When `n > 0`, `a`, `b`, and `w` must point to `n` readable `f64` elements;
/// `out` must point to 1 writable `f64`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_exact_weighted_dot(
    a: *const f64,
    b: *const f64,
    w: *const f64,
    n: usize,
    out: *mut f64,
) -> i32 {
    status(|| {
        separate(
            &[elem_span(out, 1)?],
            &[elem_span(a, n)?, elem_span(b, n)?, elem_span(w, n)?],
        )?;
        let sa = unsafe { view(a, n) }?;
        let sb = unsafe { view(b, n) }?;
        let sw = unsafe { view(w, n) }?;
        let val = exact_weighted_dot(sa, sb, sw);
        unsafe { store(out, &[val]) }
    })
}

/// Compute outward third-order log-determinant residual moment bounds for `ln det(I + W)`.
///
/// # Safety
/// `out_lo` and `out_hi` must be distinct pointers each writable for one `f64`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_logdet_moment_bounds(
    trace_lo: f64,
    trace_hi: f64,
    sq_lo: f64,
    sq_hi: f64,
    rho: f64,
    out_lo: *mut f64,
    out_hi: *mut f64,
) -> i32 {
    status(|| {
        separate(&[elem_span(out_lo, 1)?, elem_span(out_hi, 1)?], &[])?;
        let iv = logdet_moment_bounds(trace_lo, trace_hi, sq_lo, sq_hi, rho)
            .ok_or(RGSAFEMATH_ERR_RANGE)?;
        unsafe {
            store(out_lo, &[iv.lo])?;
            store(out_hi, &[iv.hi])
        }
    })
}

/// Compute certified enclosures `[out_lo[j], out_hi[j]]` for `j = 0..=max_order`
/// of `F_j(x) = (-1)^j erfcx^(j)(x)` for `x >= 0` and `max_order <= 64`.
///
/// # Safety
/// `out_lo` and `out_hi` must point to distinct writable buffers of length `max_order + 1`.
/// When non-null, `out_method` must point to 1 writable `u32`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_erfcx_moments_certified(
    x: f64,
    max_order: usize,
    out_lo: *mut f64,
    out_hi: *mut f64,
    out_method: *mut u32,
) -> i32 {
    status(|| {
        if max_order > ERFCX_MOMENTS_MAX_ORDER {
            return Err(RGSAFEMATH_ERR_RANGE);
        }
        let count = max_order + 1;
        separate(
            &[
                elem_span(out_lo, count)?,
                elem_span(out_hi, count)?,
                optional_span(out_method, 1)?,
            ],
            &[],
        )?;
        let res = erfcx_moments_certified(x, max_order).ok_or(RGSAFEMATH_ERR_INVALID_ARG)?;
        let slo = unsafe { view_mut(out_lo, count) }?;
        let shi = unsafe { view_mut(out_hi, count) }?;
        for j in 0..count {
            slo[j] = res.moments[j].lo;
            shi[j] = res.moments[j].hi;
        }
        unsafe { store_optional(out_method, &[res.method as u32]) }
    })
}

/// Compute certified enclosure of the asymptotic gap `erfcx(x) - 1 / (sqrt(pi) x) < 0`
/// for `x > 0`.
///
/// # Safety
/// `out_lo` and `out_hi` must be distinct writable pointers for one `f64`.
/// When non-null, `out_method` must point to 1 writable `u32`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_erfcx_gap_certified(
    x: f64,
    out_lo: *mut f64,
    out_hi: *mut f64,
    out_method: *mut u32,
) -> i32 {
    status(|| {
        separate(
            &[
                elem_span(out_lo, 1)?,
                elem_span(out_hi, 1)?,
                optional_span(out_method, 1)?,
            ],
            &[],
        )?;
        let res = erfcx_gap_certified(x).ok_or(RGSAFEMATH_ERR_INVALID_ARG)?;
        unsafe {
            store(out_lo, &[res.interval.lo])?;
            store(out_hi, &[res.interval.hi])?;
            store_optional(out_method, &[res.method as u32])
        }
    })
}

/// Compute outward row-wise absolute sum upper bounds `row_out[i] >= sum_j |A[i, j]|`
/// for a column-major `m x k` matrix `A`.
///
/// # Safety
/// `a` must be readable for `m * k` elements and `row_out` must be writable for `m` elements.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_row_abs_upper_cm(
    m: usize,
    k: usize,
    a: *const f64,
    row_out: *mut f64,
) -> i32 {
    status(|| {
        let mk = area(m, k)?;
        separate(&[elem_span(row_out, m)?], &[elem_span(a, mk)?])?;
        let sa = unsafe { view(a, mk) }?;
        let srow = unsafe { view_mut(row_out, m) }?;
        row_abs_upper_colmajor(m, k, sa, srow).map_err(map_residual_err)
    })
}

/// Compute sequential FMA residual `R = C - A * B` (column-major) and outward
/// entrywise absolute error radii `E` using precomputed `row_abs >= |A| * 1`.
///
/// # Safety
/// `a`, `b`, `c`, and `row_abs` must be readable for `m * k`, `k * n`, `m * n`,
/// and `m` elements respectively; `r_out` and `e_out` must be distinct writable
/// buffers of length `m * n`.
#[allow(clippy::too_many_arguments)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_fma_residual_bound_cm(
    m: usize,
    k: usize,
    n: usize,
    a: *const f64,
    b: *const f64,
    c: *const f64,
    row_abs: *const f64,
    r_out: *mut f64,
    e_out: *mut f64,
) -> i32 {
    status(|| {
        let mk = area(m, k)?;
        let kn = area(k, n)?;
        let mn = area(m, n)?;
        separate(
            &[elem_span(r_out, mn)?, elem_span(e_out, mn)?],
            &[
                elem_span(a, mk)?,
                elem_span(b, kn)?,
                elem_span(c, mn)?,
                elem_span(row_abs, m)?,
            ],
        )?;
        let sa = unsafe { view(a, mk) }?;
        let sb = unsafe { view(b, kn) }?;
        let sc = unsafe { view(c, mn) }?;
        let srow = unsafe { view(row_abs, m) }?;
        let sr = unsafe { view_mut(r_out, mn) }?;
        let se = unsafe { view_mut(e_out, mn) }?;
        fma_residual_bound_colmajor(ResidualDims::new(m, k, n), sa, sb, sc, srow, sr, se)
            .map_err(map_residual_err)
    })
}

/// Certify `||I - A Z||_inf < 1` for row-major `n x n` matrices `A` and `Z`,
/// writing outward bounds on `||I - A Z||_inf`, `||Z||_inf`, and `||A^-1 - Z||_inf`.
///
/// # Safety
/// `a` and `z` must be readable for `n * n` elements; `out_r_inf`, `out_z_inf`,
/// and `out_inv_error` must each point to 1 writable `f64`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_inverse_residual_bound(
    n: usize,
    a: *const f64,
    z: *const f64,
    out_r_inf: *mut f64,
    out_z_inf: *mut f64,
    out_inv_error: *mut f64,
) -> i32 {
    status(|| {
        let nn = area(n, n)?;
        separate(
            &[
                elem_span(out_r_inf, 1)?,
                elem_span(out_z_inf, 1)?,
                elem_span(out_inv_error, 1)?,
            ],
            &[elem_span(a, nn)?, elem_span(z, nn)?],
        )?;
        let sa = unsafe { view(a, nn) }?;
        let sz = unsafe { view(z, nn) }?;
        let res = inverse_residual_bound(n, sa, sz).map_err(map_residual_err)?;
        unsafe {
            store(out_r_inf, &[res.r_inf])?;
            store(out_z_inf, &[res.z_inf])?;
            store(out_inv_error, &[res.inv_error])
        }
    })
}

/// Compute weighted online sufficient statistics `(count, w_sum, w_sum2, mean, m2)` via West (1979).
///
/// # Safety
/// When `n > 0`, `xs` and `ws` must point to `n` readable `f64` elements; `out` must point to 1
/// writable `WeightedWelfordState`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_weighted_welford_stats(
    xs: *const f64,
    ws: *const f64,
    n: usize,
    out: *mut WeightedWelfordState,
) -> i32 {
    status(|| {
        separate(
            &[elem_span(out, 1)?],
            &[elem_span(xs, n)?, elem_span(ws, n)?],
        )?;
        let sxs = unsafe { view(xs, n) }?;
        let sws = unsafe { view(ws, n) }?;
        let st = weighted_welford_stats(sxs, sws);
        unsafe { store(out, &[st]) }
    })
}

/// Merge two disjoint weighted Welford states via Chan--Golub--LeVeque weighted combination.
///
/// # Safety
/// `a` and `b` must point to 1 readable `WeightedWelfordState`; `out` must point to 1 writable
/// `WeightedWelfordState` distinct from `a` and `b`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_weighted_chan_merge(
    a: *const WeightedWelfordState,
    b: *const WeightedWelfordState,
    out: *mut WeightedWelfordState,
) -> i32 {
    status(|| {
        separate(&[elem_span(out, 1)?], &[elem_span(a, 1)?, elem_span(b, 1)?])?;
        let sa = unsafe { load(a) }?;
        let sb = unsafe { load(b) }?;
        let merged = weighted_chan_merge(sa, sb);
        unsafe { store(out, &[merged]) }
    })
}

/// Compute all Flyvbjerg--Petersen blocking levels over `xs[0..n]`.
///
/// Writes the number of levels to `*out_len`. Pass `out_levels = NULL` with `cap = 0` to query
/// the required count.
///
/// # Safety
/// When `n > 0`, `xs` must point to `n` readable `f64` elements; `out_len` must point to 1
/// writable `usize`; when non-null, `out_levels` must point to `cap` writable `BlockingLevel`s.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_flyvbjerg_petersen_blocking(
    xs: *const f64,
    n: usize,
    out_levels: *mut BlockingLevel,
    cap: usize,
    out_len: *mut usize,
) -> i32 {
    status(|| {
        separate(
            &[optional_span(out_levels, cap)?, elem_span(out_len, 1)?],
            &[elem_span(xs, n)?],
        )?;
        let sxs = unsafe { view(xs, n) }?;
        let levels = flyvbjerg_petersen_blocking(sxs);
        unsafe { store(out_len, &[levels.len()]) }?;
        if out_levels.is_null() {
            return Ok(());
        }
        if cap < levels.len() {
            return Err(RGSAFEMATH_ERR_SHAPE);
        }
        unsafe { store(out_levels, &levels) }
    })
}

/// Compute all weighted Flyvbjerg--Petersen blocking levels for `(xs[0..n], ws[0..n])`.
///
/// # Safety
/// When `n > 0`, `xs` and `ws` must point to `n` readable `f64` elements; `out_len` must point to
/// 1 writable `usize`; when non-null, `out_levels` must point to `cap` writable `BlockingLevel`s.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_flyvbjerg_petersen_weighted_blocking(
    xs: *const f64,
    ws: *const f64,
    n: usize,
    out_levels: *mut BlockingLevel,
    cap: usize,
    out_len: *mut usize,
) -> i32 {
    status(|| {
        separate(
            &[optional_span(out_levels, cap)?, elem_span(out_len, 1)?],
            &[elem_span(xs, n)?, elem_span(ws, n)?],
        )?;
        let sxs = unsafe { view(xs, n) }?;
        let sws = unsafe { view(ws, n) }?;
        let levels = flyvbjerg_petersen_weighted_blocking(sxs, sws);
        unsafe { store(out_len, &[levels.len()]) }?;
        if out_levels.is_null() {
            return Ok(());
        }
        if cap < levels.len() {
            return Err(RGSAFEMATH_ERR_SHAPE);
        }
        unsafe { store(out_levels, &levels) }
    })
}

/// Detect the White (1997) MSER-1 burn-in index `d <= max_discard` minimizing `M2(xs[d..n])/(n-d)^2`.
///
/// # Safety
/// When `n > 0`, `xs` must point to `n` readable `f64` elements; `out` must point to 1 writable
/// `EquilibrationResult`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_mser_equilibration(
    xs: *const f64,
    n: usize,
    max_discard: usize,
    out: *mut EquilibrationResult,
) -> i32 {
    status(|| {
        separate(&[elem_span(out, 1)?], &[elem_span(xs, n)?])?;
        let sxs = unsafe { view(xs, n) }?;
        let eq = mser_equilibration(sxs, max_discard);
        unsafe { store(out, &[eq]) }
    })
}

/// Select the certified Flyvbjerg--Petersen plateau blocking level for `xs[0..n]`.
///
/// # Safety
/// When `n > 0`, `xs` must point to `n` readable `f64` elements; `out` must point to 1 writable
/// `BlockingLevel`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_flyvbjerg_petersen_certified_se(
    xs: *const f64,
    n: usize,
    out: *mut BlockingLevel,
) -> i32 {
    status(|| {
        separate(&[elem_span(out, 1)?], &[elem_span(xs, n)?])?;
        let sxs = unsafe { view(xs, n) }?;
        let level = flyvbjerg_petersen_certified_se(sxs);
        unsafe { store(out, &[level]) }
    })
}

/// Detect the burn-in index minimizing suffix standard error of `xs[t..n]` via reverse Welford.
///
/// # Safety
/// When `n > 0`, `xs` must point to `n` readable `f64` elements; `out` must point to 1 writable
/// `EquilibrationResult`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_suffix_scatter_equilibration(
    xs: *const f64,
    n: usize,
    out: *mut EquilibrationResult,
) -> i32 {
    status(|| {
        separate(&[elem_span(out, 1)?], &[elem_span(xs, n)?])?;
        let sxs = unsafe { view(xs, n) }?;
        let eq = suffix_scatter_equilibration(sxs);
        unsafe { store(out, &[eq]) }
    })
}

/// Compute rank-invariant cancellation-free L1 distance `sum_i |x[i] - y[i]|`.
///
/// # Safety
/// When `n > 0`, `x` and `y` must point to `n` readable `f64` elements; `out` must point to 1
/// writable `f64`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_l1_distance_certified(
    x: *const f64,
    y: *const f64,
    n: usize,
    out: *mut f64,
) -> i32 {
    status(|| {
        separate(&[elem_span(out, 1)?], &[elem_span(x, n)?, elem_span(y, n)?])?;
        let sx = unsafe { view(x, n) }?;
        let sy = unsafe { view(y, n) }?;
        let val = l1_distance_certified(sx, sy);
        unsafe { store(out, &[val]) }
    })
}

/// Compute overflow/underflow-free rank-invariant Lp norm `(sum_i |x[i]|^p)^(1/p)` for `p > 0`.
///
/// # Safety
/// When `n > 0`, `x` must point to `n` readable `f64` elements; `out` must point to 1 writable
/// `f64`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_lp_norm_certified(
    x: *const f64,
    n: usize,
    p: f64,
    out: *mut f64,
) -> i32 {
    status(|| {
        separate(&[elem_span(out, 1)?], &[elem_span(x, n)?])?;
        let sx = unsafe { view(x, n) }?;
        let val = lp_norm_certified(sx, p);
        unsafe { store(out, &[val]) }
    })
}

/// Compute overflow/underflow-free rank-invariant Lp distance `(sum_i |x[i] - y[i]|^p)^(1/p)`.
///
/// # Safety
/// When `n > 0`, `x` and `y` must point to `n` readable `f64` elements; `out` must point to 1
/// writable `f64`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_lp_distance_certified(
    x: *const f64,
    y: *const f64,
    n: usize,
    p: f64,
    out: *mut f64,
) -> i32 {
    status(|| {
        separate(&[elem_span(out, 1)?], &[elem_span(x, n)?, elem_span(y, n)?])?;
        let sx = unsafe { view(x, n) }?;
        let sy = unsafe { view(y, n) }?;
        let val = lp_distance_certified(sx, sy, p);
        unsafe { store(out, &[val]) }
    })
}

/// Rank-invariant certified Shannon entropy in bits, with optional Miller--Madow correction.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_entropy_bits_certified(
    weights: *const f64,
    n: usize,
    miller_madow: i32,
) -> f64 {
    value(|| {
        Ok(entropy_bits_certified(
            unsafe { view(weights, n) }?,
            miller_madow != 0,
        ))
    })
}

/// Create an empty Pebay online covariance state.
#[unsafe(no_mangle)]
pub extern "C" fn rgsafemath_pebay_cov_init() -> PebayCovState {
    PebayCovState::new()
}

/// Push one paired sample `(x, y)` into `state`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_pebay_cov_push(state: *mut PebayCovState, x: f64, y: f64) {
    if state.is_null() || !state.is_aligned() {
        return;
    }
    unsafe { (*state).push(x, y) };
}

/// Merge two disjoint Pebay covariance states into `out`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_pebay_cov_merge(
    a: *const PebayCovState,
    b: *const PebayCovState,
    out: *mut PebayCovState,
) -> i32 {
    status(|| {
        separate(&[elem_span(out, 1)?], &[elem_span(a, 1)?, elem_span(b, 1)?])?;
        let sa = unsafe { load(a) }?;
        let sb = unsafe { load(b) }?;
        unsafe { store(out, &[PebayCovState::merge(sa, sb)]) }
    })
}

/// Compute cancellation-free two-pass Pebay covariance statistics for `x[0..n]` and `y[0..n]`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_pebay_cov_stats(
    x: *const f64,
    y: *const f64,
    n: usize,
    out: *mut PebayCovState,
) -> i32 {
    status(|| {
        separate(&[elem_span(out, 1)?], &[elem_span(x, n)?, elem_span(y, n)?])?;
        let sx = unsafe { view(x, n) }?;
        let sy = unsafe { view(y, n) }?;
        unsafe { store(out, &[pebay_cov_stats(sx, sy)]) }
    })
}

/// Scale-invariant Pearson correlation coefficient from `state`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_pebay_cov_pearson_r(state: *const PebayCovState) -> f64 {
    value(|| Ok(unsafe { load(state) }?.pearson_r()))
}

/// Certified lag-1 autocorrelation over `xs[0..n]`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_lag1_autocorr_certified(xs: *const f64, n: usize) -> f64 {
    value(|| Ok(lag1_autocorr_certified(unsafe { view(xs, n) }?)))
}

/// Rank-invariant certified Brier score over `probs[0..n]` and `outcomes[0..n]`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_brier_score_certified(
    probs: *const f64,
    outcomes: *const f64,
    n: usize,
) -> f64 {
    value(|| unsafe { Ok(brier_score_certified(view(probs, n)?, view(outcomes, n)?)) })
}

/// Rank-invariant certified binary log-loss over `probs[0..n]` and `outcomes[0..n]`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_log_loss_certified(
    probs: *const f64,
    outcomes: *const f64,
    n: usize,
    eps: f64,
) -> f64 {
    value(|| unsafe { Ok(log_loss_certified(view(probs, n)?, view(outcomes, n)?, eps)) })
}

/// Certified sine of `deg` in degrees with exact quadrant and 30-degree reduction.
#[unsafe(no_mangle)]
pub extern "C" fn rgsafemath_sin_deg_certified(deg: f64) -> f64 {
    sin_deg_certified(deg)
}

/// Certified cosine of `deg` in degrees with exact quadrant and 30-degree reduction.
#[unsafe(no_mangle)]
pub extern "C" fn rgsafemath_cos_deg_certified(deg: f64) -> f64 {
    cos_deg_certified(deg)
}

/// Certified `(sin_deg, cos_deg)` from a single exact quadrant reduction.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_sincos_deg_certified(
    deg: f64,
    s_out: *mut f64,
    c_out: *mut f64,
) -> i32 {
    status(|| {
        separate(&[elem_span(s_out, 1)?, elem_span(c_out, 1)?], &[])?;
        let (s, c) = sincos_deg_certified(deg);
        unsafe {
            store(s_out, &[s])?;
            store(c_out, &[c])
        }
    })
}

/// Certified 3x3 cell geometry from row-major `h[0..9]` (`[ax, ay, az, bx, by, bz, cx, cy, cz]`).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_cell_geometry_certified(
    h: *const f64,
    tol: f64,
    out: *mut CellGeometry,
) -> i32 {
    status(|| {
        separate(&[elem_span(out, 1)?], &[elem_span(h, 9)?])?;
        let sh = unsafe { view(h, 9) }?;
        let rows = [
            [sh[0], sh[1], sh[2]],
            [sh[3], sh[4], sh[5]],
            [sh[6], sh[7], sh[8]],
        ];
        unsafe { store(out, &[cell_geometry_certified(&rows, tol)]) }
    })
}

/// Certified crystallographic triclinic 3x3 cell matrix and geometry from lengths and degree angles.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_triclinic_cell_certified(
    a: f64,
    b: f64,
    c: f64,
    alpha_deg: f64,
    beta_deg: f64,
    gamma_deg: f64,
    out: *mut TriclinicCell,
) -> i32 {
    status(|| {
        separate(&[elem_span(out, 1)?], &[])?;
        unsafe {
            store(
                out,
                &[triclinic_cell_certified(
                    a, b, c, alpha_deg, beta_deg, gamma_deg,
                )],
            )
        }
    })
}

/// Certified Schur diagonal residual `max(0.0, diag_orig - ||c_row||_2^2)`.
///
/// # Safety
/// When `len > 0`, `c_row` must point to `len` readable `f64` values.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_schur_rank1_residual_certified(
    diag_orig: f64,
    c_row: *const f64,
    len: usize,
) -> f64 {
    value(|| {
        let s = unsafe { view(c_row, len) }?;
        Ok(schur_rank1_residual_certified(diag_orig, s))
    })
}

/// One certified incremental Cholesky rank-1 Schur update step.
///
/// # Safety
/// `diag_orig`, `kernel_col`, and `d2` address `n` elements; `c_mat` addresses `n * stride`
/// elements; `out_log_gain` is null or writable. Outputs must not overlap inputs or each other.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_schur_rank1_update_certified(
    diag_orig: *const f64,
    kernel_col: *const f64,
    c_mat: *mut f64,
    d2: *mut f64,
    n: usize,
    stride: usize,
    step: usize,
    pivot: usize,
    out_log_gain: *mut f64,
) -> i32 {
    status(|| {
        let ns = area(n, stride)?;
        separate(
            &[
                elem_span(c_mat, ns)?,
                elem_span(d2, n)?,
                optional_span(out_log_gain, 1)?,
            ],
            &[elem_span(diag_orig, n)?, elem_span(kernel_col, n)?],
        )?;
        let d_orig = unsafe { view(diag_orig, n) }?;
        let k_col = unsafe { view(kernel_col, n) }?;
        let c = unsafe { view_mut(c_mat, ns) }?;
        let d2_s = unsafe { view_mut(d2, n) }?;
        let lg = schur_rank1_update_certified(d_orig, k_col, c, d2_s, n, stride, step, pivot)
            .map_err(spd_status)?;
        unsafe { store_optional(out_log_gain, &[lg]) }
    })
}

/// Certified greedy MAP DPP selection on an `n x n` symmetric PSD kernel matrix.
///
/// # Safety
/// `kernel` addresses `n * n` readable values; `out_count` is writable; `out_selected` and
/// `out_gains` are null or writable for `min(max_select, n)` elements; `out_log_det` is null or
/// writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_dpp_greedy_map_certified(
    kernel: *const f64,
    n: usize,
    order: i32,
    max_select: usize,
    min_gain: f64,
    out_selected: *mut usize,
    out_gains: *mut f64,
    out_count: *mut usize,
    out_log_det: *mut f64,
) -> i32 {
    status(|| {
        let nn = area(n, n)?;
        let k_lim = max_select.min(n);
        separate(
            &[
                optional_span(out_selected, k_lim)?,
                optional_span(out_gains, k_lim)?,
                elem_span(out_count, 1)?,
                optional_span(out_log_det, 1)?,
            ],
            &[elem_span(kernel, nn)?],
        )?;
        let order = storage_order(order)?;
        let k_slice = unsafe { view(kernel, nn) }?;
        let res = dpp_greedy_map_certified(k_slice, n, order, max_select, min_gain)
            .map_err(spd_status)?;
        unsafe {
            store(out_count, &[res.selected.len()])?;
            store_optional(out_log_det, &[res.log_det])?;
            if !out_selected.is_null() && !res.selected.is_empty() {
                store(out_selected, &res.selected)?;
            }
            if !out_gains.is_null() && !res.gains.is_empty() {
                store(out_gains, &res.gains)?;
            }
        }
        Ok(())
    })
}

/// Cancellation-free certified difference `erf(a) - erf(b)`.
#[unsafe(no_mangle)]
pub extern "C" fn rgsafemath_erf_diff_certified(a: f64, b: f64) -> f64 {
    erf_diff_certified(a, b)
}

/// Certified Ewald range-separated screening kernel `[erf(alpha * r) - erf(beta * r)] / r`.
#[unsafe(no_mangle)]
pub extern "C" fn rgsafemath_ewald_split_lambda_certified(alpha: f64, beta: f64, r: f64) -> f64 {
    ewald_split_lambda_certified(alpha, beta, r)
}

/// Certified symmetric matrix exponential `exp(A)` for row-major symmetric `n x n` `a`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_sym_matrix_exp_certified(
    a: *const f64,
    n: usize,
    out_matrix: *mut f64,
    out_eigenvalues: *mut f64,
    out_eig_bound: *mut f64,
    out_func_bound: *mut f64,
) -> i32 {
    status(|| {
        let nn = area(n, n)?;
        separate(
            &[
                elem_span(out_matrix, nn)?,
                optional_span(out_eigenvalues, n)?,
                optional_span(out_eig_bound, 1)?,
                optional_span(out_func_bound, 1)?,
            ],
            &[elem_span(a, nn)?],
        )?;
        let sa = unsafe { view(a, nn) }?;
        let res = sym_matrix_exp_certified(sa, n).map_err(gev_status)?;
        unsafe {
            store(out_matrix, &res.matrix)?;
            store_optional(out_eigenvalues, &res.eigenvalues)?;
            store_optional(out_eig_bound, &[res.eig_bound])?;
            store_optional(out_func_bound, &[res.func_bound])
        }
    })
}

/// Certified symmetric positive semidefinite matrix square root `A^{1/2}`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_sym_matrix_sqrt_certified(
    a: *const f64,
    n: usize,
    out_matrix: *mut f64,
    out_eigenvalues: *mut f64,
    out_eig_bound: *mut f64,
    out_func_bound: *mut f64,
) -> i32 {
    status(|| {
        let nn = area(n, n)?;
        separate(
            &[
                elem_span(out_matrix, nn)?,
                optional_span(out_eigenvalues, n)?,
                optional_span(out_eig_bound, 1)?,
                optional_span(out_func_bound, 1)?,
            ],
            &[elem_span(a, nn)?],
        )?;
        let sa = unsafe { view(a, nn) }?;
        let res = sym_matrix_sqrt_certified(sa, n).map_err(gev_status)?;
        unsafe {
            store(out_matrix, &res.matrix)?;
            store_optional(out_eigenvalues, &res.eigenvalues)?;
            store_optional(out_eig_bound, &[res.eig_bound])?;
            store_optional(out_func_bound, &[res.func_bound])
        }
    })
}

/// Certified generalized Davis-Kahan `sin Theta` subspace bound for a column-major cluster `x_cm`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_sym_gev_cluster_subspace_bound(
    a: *const f64,
    b: *const f64,
    x_cm: *const f64,
    lambda: *const f64,
    n: usize,
    m: usize,
    external_gap: f64,
    out: *mut ClusterSubspaceBound,
) -> i32 {
    status(|| {
        let (nn, nm) = (area(n, n)?, area(n, m)?);
        separate(
            &[elem_span(out, 1)?],
            &[
                elem_span(a, nn)?,
                elem_span(b, nn)?,
                elem_span(x_cm, nm)?,
                elem_span(lambda, m)?,
            ],
        )?;
        let (sa, sb, sx, slam) = unsafe {
            (
                view(a, nn)?,
                view(b, nn)?,
                view(x_cm, nm)?,
                view(lambda, m)?,
            )
        };
        let bound = sym_gev_cluster_subspace_bound(sa, sb, sx, slam, n, m, external_gap)
            .map_err(gev_status)?;
        unsafe { store(out, &[bound]) }
    })
}

/// Certified a posteriori GSVD residual, orthogonality, and angle-pair perturbation bounds.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_gsvd_certified_bounds(
    a: *const f64,
    b: *const f64,
    u_mat: *const f64,
    v_mat: *const f64,
    x_mat: *const f64,
    c: *const f64,
    s: *const f64,
    m_a: usize,
    m_b: usize,
    n: usize,
    k: usize,
    out: *mut GsvdCertBound,
) -> i32 {
    status(|| {
        let (la, lb, lu, lv, lx) = (
            area(m_a, n)?,
            area(m_b, n)?,
            area(m_a, k)?,
            area(m_b, k)?,
            area(n, k)?,
        );
        separate(
            &[elem_span(out, 1)?],
            &[
                elem_span(a, la)?,
                elem_span(b, lb)?,
                elem_span(u_mat, lu)?,
                elem_span(v_mat, lv)?,
                elem_span(x_mat, lx)?,
                elem_span(c, k)?,
                elem_span(s, k)?,
            ],
        )?;
        let (sa, sb, su, sv, sx, sc, ss) = unsafe {
            (
                view(a, la)?,
                view(b, lb)?,
                view(u_mat, lu)?,
                view(v_mat, lv)?,
                view(x_mat, lx)?,
                view(c, k)?,
                view(s, k)?,
            )
        };
        let bound = gsvd_certified_bounds(sa, sb, su, sv, sx, sc, ss, m_a, m_b, n, k)
            .map_err(gev_status)?;
        unsafe { store(out, &[bound]) }
    })
}

/// Subtraction-free triplet M-matrix `(n_mat, u, v)` solve `A x = b` (`trans == 0`) or
/// `A^T x = b` (`trans == 1`).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_gth_triplet_solve(
    n_mat: *const f64,
    u: *const f64,
    v: *const f64,
    b: *const f64,
    n: usize,
    trans: u32,
    out_x: *mut f64,
) -> i32 {
    status(|| {
        if trans > 1 {
            return Err(RGSAFEMATH_ERR_INVALID_ARG);
        }
        let nn = area(n, n)?;
        separate(
            &[elem_span(out_x, n)?],
            &[
                elem_span(n_mat, nn)?,
                elem_span(u, n)?,
                elem_span(v, n)?,
                elem_span(b, n)?,
            ],
        )?;
        let (sn, su, sv, sb) = unsafe { (view(n_mat, nn)?, view(u, n)?, view(v, n)?, view(b, n)?) };
        let res = if trans == 0 {
            gth_triplet_solve(sn, su, sv, sb, n)
        } else {
            gth_triplet_solve_transpose(sn, su, sv, sb, n)
        }
        .map_err(map_gth_error)?;
        unsafe { store(out_x, &res) }
    })
}

/// Subtraction-free Friedkin--Johnsen opinion equilibrium solve
/// `(I - (I - diag(anchor)) W) x = diag(anchor) s0`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_gth_friedkin_johnsen_solve(
    w: *const f64,
    anchor: *const f64,
    s0: *const f64,
    n: usize,
    out_x: *mut f64,
) -> i32 {
    status(|| {
        let nn = area(n, n)?;
        separate(
            &[elem_span(out_x, n)?],
            &[elem_span(w, nn)?, elem_span(anchor, n)?, elem_span(s0, n)?],
        )?;
        let (sw, sa, ss) = unsafe { (view(w, nn)?, view(anchor, n)?, view(s0, n)?) };
        let res = gth_friedkin_johnsen_solve(sw, sa, ss, n).map_err(map_gth_error)?;
        unsafe { store(out_x, &res) }
    })
}

/// Subtraction-free DeGroot / Markov stationary distribution `pi^T (I - W) = 0, sum pi = 1`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_gth_degroot_stationary(
    w: *const f64,
    n: usize,
    out_pi: *mut f64,
) -> i32 {
    status(|| {
        let nn = area(n, n)?;
        separate(&[elem_span(out_pi, n)?], &[elem_span(w, nn)?])?;
        let sw = unsafe { view(w, nn)? };
        let pi = gth_degroot_stationary(sw, n).map_err(map_gth_error)?;
        unsafe { store(out_pi, &pi) }
    })
}

/// Certified outward interval enclosure `[out_lo, out_hi]` for an interval triplet M-matrix
/// system `A(N, v) x = b`.
#[allow(clippy::too_many_arguments)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_gth_triplet_interval_certify(
    n_lo: *const f64,
    n_hi: *const f64,
    u: *const f64,
    v_lo: *const f64,
    v_hi: *const f64,
    rhs_lo: *const f64,
    rhs_hi: *const f64,
    n: usize,
    out_lo: *mut f64,
    out_hi: *mut f64,
    out_contraction: *mut f64,
    out_certified: *mut u32,
) -> i32 {
    status(|| {
        let nn = area(n, n)?;
        separate(
            &[
                elem_span(out_lo, n)?,
                elem_span(out_hi, n)?,
                optional_span(out_contraction, 1)?,
                optional_span(out_certified, 1)?,
            ],
            &[
                elem_span(n_lo, nn)?,
                elem_span(n_hi, nn)?,
                elem_span(u, n)?,
                elem_span(v_lo, n)?,
                elem_span(v_hi, n)?,
                elem_span(rhs_lo, n)?,
                elem_span(rhs_hi, n)?,
            ],
        )?;
        let (snl, snh, su, svl, svh, sbl, sbh) = unsafe {
            (
                view(n_lo, nn)?,
                view(n_hi, nn)?,
                view(u, n)?,
                view(v_lo, n)?,
                view(v_hi, n)?,
                view(rhs_lo, n)?,
                view(rhs_hi, n)?,
            )
        };
        let sol = gth_triplet_interval_certify(snl, snh, su, svl, svh, sbl, sbh, n)
            .map_err(map_gth_error)?;
        unsafe {
            store(out_lo, &sol.lo)?;
            store(out_hi, &sol.hi)?;
            store_optional(out_contraction, &[sol.contraction_ratio])?;
            store_optional(out_certified, &[u32::from(sol.certified)])
        }
    })
}

/// High-relative-accuracy graph-Laplacian effective resistance `R_eff(s, t)` on symmetric
/// nonnegative edge conductances `conductances` (row-major `n x n`).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_graph_laplacian_effective_resistance(
    conductances: *const f64,
    n: usize,
    s: usize,
    t: usize,
    out_reff: *mut f64,
) -> i32 {
    status(|| {
        let nn = area(n, n)?;
        separate(&[elem_span(out_reff, 1)?], &[elem_span(conductances, nn)?])?;
        let sc = unsafe { view(conductances, nn)? };
        let reff = graph_laplacian_effective_resistance(sc, n, s, t).map_err(map_gth_error)?;
        unsafe { store(out_reff, &[reff]) }
    })
}

/// Certified, rank-invariant Vardi--Zhang modified Weiszfeld geometric median of `n` points in
/// `R^d`. Pass `weights = NULL` for uniform unit weights.
#[allow(clippy::too_many_arguments)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_weiszfeld_geometric_median_certified(
    points: *const f64,
    weights: *const f64,
    n: usize,
    d: usize,
    max_iters: usize,
    tol: f64,
    out_median: *mut f64,
    out_objective: *mut f64,
    out_subgrad_norm: *mut f64,
    out_step_norm: *mut f64,
    out_iters: *mut usize,
    out_converged: *mut u32,
) -> i32 {
    status(|| {
        let nd = area(n, d)?;
        separate(
            &[
                elem_span(out_median, d)?,
                optional_span(out_objective, 1)?,
                optional_span(out_subgrad_norm, 1)?,
                optional_span(out_step_norm, 1)?,
                optional_span(out_iters, 1)?,
                optional_span(out_converged, 1)?,
            ],
            &[elem_span(points, nd)?, optional_span(weights, n)?],
        )?;
        let sp = unsafe { view(points, nd)? };
        let sw = if weights.is_null() {
            &[]
        } else {
            unsafe { view(weights, n)? }
        };
        let res = weiszfeld_geometric_median_certified(sp, sw, n, d, max_iters, tol)
            .ok_or(RGSAFEMATH_ERR_INVALID_ARG)?;
        unsafe {
            store(out_median, &res.median)?;
            store_optional(out_objective, &[res.objective])?;
            store_optional(out_subgrad_norm, &[res.subgrad_norm])?;
            store_optional(out_step_norm, &[res.step_norm])?;
            store_optional(out_iters, &[res.iters])?;
            store_optional(out_converged, &[u32::from(res.converged)])
        }
    })
}

/// Encode `x` to OCP FP8 E4M3FN with IEEE round-to-nearest-even.
#[unsafe(no_mangle)]
pub extern "C" fn rgsafemath_f64_to_fp8_e4m3(x: f64) -> u8 {
    f64_to_fp8_e4m3(x)
}

/// Decode an OCP FP8 E4M3FN byte to exact `f64`.
#[unsafe(no_mangle)]
pub extern "C" fn rgsafemath_fp8_e4m3_to_f64(bits: u8) -> f64 {
    fp8_e4m3_to_f64(bits)
}

/// Encode `x` to IEEE / OCP FP8 E5M2 with round-to-nearest-even.
#[unsafe(no_mangle)]
pub extern "C" fn rgsafemath_f64_to_fp8_e5m2(x: f64) -> u8 {
    f64_to_fp8_e5m2(x)
}

/// Decode an IEEE / OCP FP8 E5M2 byte to exact `f64`.
#[unsafe(no_mangle)]
pub extern "C" fn rgsafemath_fp8_e5m2_to_f64(bits: u8) -> f64 {
    fp8_e5m2_to_f64(bits)
}

/// Minimum exact FP8 slice count guaranteeing relative quantization error `<= target_rel_tol`.
#[unsafe(no_mangle)]
pub extern "C" fn rgsafemath_plan_ozaki_fp8_slices(
    target_rel_tol: f64,
    k: usize,
    e5m2: i32,
) -> usize {
    plan_ozaki_fp8_slices(target_rel_tol, k, e5m2 != 0)
}

/// Adaptive OCP FP8 E4M3-sliced Ozaki GEMM `C = A * B` (`out_bound` may be null).
#[allow(clippy::too_many_arguments)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_ozaki_fp8_e4m3_gemm(
    a: *const f64,
    b: *const f64,
    m: usize,
    k: usize,
    n: usize,
    slices: usize,
    out_val: *mut f64,
    out_bound: *mut f64,
) -> i32 {
    status(|| {
        let [mk, kn, mn] = [area(m, k)?, area(k, n)?, area(m, n)?];
        separate(
            &[elem_span(out_val, mn)?, optional_span(out_bound, mn)?],
            &[elem_span(a, mk)?, elem_span(b, kn)?],
        )?;
        let sa = unsafe { view(a, mk)? };
        let sb = unsafe { view(b, kn)? };
        let mode = if out_bound.is_null() {
            OzakiMode::Accurate
        } else {
            OzakiMode::Certified
        };
        let res = ozaki_fp8_e4m3_gemm(sa, sb, m, k, n, slices, mode);
        unsafe {
            store(out_val, &res.value)?;
            if let Some(bounds) = res.abs_bound.as_deref() {
                store_optional(out_bound, bounds)?;
            }
        }
        Ok(())
    })
}

/// Adaptive IEEE / OCP FP8 E5M2-sliced Ozaki GEMM `C = A * B` (`out_bound` may be null).
#[allow(clippy::too_many_arguments)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_ozaki_fp8_e5m2_gemm(
    a: *const f64,
    b: *const f64,
    m: usize,
    k: usize,
    n: usize,
    slices: usize,
    out_val: *mut f64,
    out_bound: *mut f64,
) -> i32 {
    status(|| {
        let [mk, kn, mn] = [area(m, k)?, area(k, n)?, area(m, n)?];
        separate(
            &[elem_span(out_val, mn)?, optional_span(out_bound, mn)?],
            &[elem_span(a, mk)?, elem_span(b, kn)?],
        )?;
        let sa = unsafe { view(a, mk)? };
        let sb = unsafe { view(b, kn)? };
        let mode = if out_bound.is_null() {
            OzakiMode::Accurate
        } else {
            OzakiMode::Certified
        };
        let res = ozaki_fp8_e5m2_gemm(sa, sb, m, k, n, slices, mode);
        unsafe {
            store(out_val, &res.value)?;
            if let Some(bounds) = res.abs_bound.as_deref() {
                store_optional(out_bound, bounds)?;
            }
        }
        Ok(())
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::RGSAFEMATH_OK;

    #[test]
    fn scimap_capi_smoke_and_null_guards() {
        let cut = rgsafemath_division_cutoff_ge(1.0, 3.0);
        assert!(cut / 3.0 >= 1.0);

        let p = [3.0, 4.0, 0.0];
        let q = [0.0, 0.0, 0.0];
        let h = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0];
        let s = [0i32, 0, 0];
        let mut cmp = 99i32;
        assert_eq!(
            unsafe {
                rgsafemath_affine_norm_sq_cmp(
                    p.as_ptr(),
                    q.as_ptr(),
                    h.as_ptr(),
                    s.as_ptr(),
                    5.0,
                    &mut cmp,
                )
            },
            RGSAFEMATH_OK
        );
        assert_eq!(cmp, 0);
        assert_eq!(
            unsafe {
                rgsafemath_affine_norm_sq_cmp(
                    core::ptr::null(),
                    q.as_ptr(),
                    h.as_ptr(),
                    s.as_ptr(),
                    5.0,
                    &mut cmp,
                )
            },
            RGSAFEMATH_ERR_INVALID_ARG
        );

        let a = [1.0e8, 1.0, -1.0e8];
        let b = [1.0e8, 2.0, 1.0e8];
        let w = [1.0, 3.0, 1.0];
        let mut dot = 0.0;
        assert_eq!(
            unsafe {
                rgsafemath_exact_weighted_dot(a.as_ptr(), b.as_ptr(), w.as_ptr(), 3, &mut dot)
            },
            RGSAFEMATH_OK
        );
        assert_eq!(dot, 6.0);

        let mut lo = 0.0;
        let mut hi = 0.0;
        assert_eq!(
            unsafe { rgsafemath_logdet_moment_bounds(0.1, 0.1, 0.01, 0.01, 0.2, &mut lo, &mut hi) },
            RGSAFEMATH_OK
        );
        assert!(lo <= hi);

        let mut mlo = [0.0; 9];
        let mut mhi = [0.0; 9];
        let mut meth = 99u32;
        assert_eq!(
            unsafe {
                rgsafemath_erfcx_moments_certified(
                    1.25,
                    8,
                    mlo.as_mut_ptr(),
                    mhi.as_mut_ptr(),
                    &mut meth,
                )
            },
            RGSAFEMATH_OK
        );
        assert!(mlo[8] > 0.0 && mlo[8] <= mhi[8]);

        assert_eq!(
            unsafe { rgsafemath_erfcx_gap_certified(1.25, &mut lo, &mut hi, &mut meth) },
            RGSAFEMATH_OK
        );
        assert!(hi < 0.0 && lo <= hi);

        let a2 = [4.0, 1.0, 1.0, 3.0];
        let z2 = [3.0 / 11.0, -1.0 / 11.0, -1.0 / 11.0, 4.0 / 11.0];
        let mut r_inf = 0.0;
        let mut z_inf = 0.0;
        let mut inv_err = 0.0;
        assert_eq!(
            unsafe {
                rgsafemath_inverse_residual_bound(
                    2,
                    a2.as_ptr(),
                    z2.as_ptr(),
                    &mut r_inf,
                    &mut z_inf,
                    &mut inv_err,
                )
            },
            RGSAFEMATH_OK
        );
        assert!(r_inf < 1e-13 && inv_err < 1e-13);

        let mut row_abs = [0.0; 2];
        assert_eq!(
            unsafe { rgsafemath_row_abs_upper_cm(2, 2, a2.as_ptr(), row_abs.as_mut_ptr()) },
            RGSAFEMATH_OK
        );
        assert!(row_abs[0] >= 5.0 && row_abs[1] >= 4.0);

        let id2 = [1.0, 0.0, 0.0, 1.0];
        let mut res = [0.0; 4];
        let mut err = [0.0; 4];
        assert_eq!(
            unsafe {
                rgsafemath_fma_residual_bound_cm(
                    2,
                    2,
                    2,
                    a2.as_ptr(),
                    z2.as_ptr(),
                    id2.as_ptr(),
                    row_abs.as_ptr(),
                    res.as_mut_ptr(),
                    err.as_mut_ptr(),
                )
            },
            RGSAFEMATH_OK
        );
        for i in 0..4 {
            assert!(res[i].abs() <= err[i] + 1e-14);
        }

        let xs = [1.0e9 + 1.0, 1.0e9 + 2.0, 1.0e9 + 3.0, 1.0e9 + 4.0];
        let ws = [1.0, 1.0, 1.0, 1.0];
        let mut ww = WeightedWelfordState::new();
        assert_eq!(
            unsafe { rgsafemath_weighted_welford_stats(xs.as_ptr(), ws.as_ptr(), 4, &mut ww) },
            RGSAFEMATH_OK
        );
        assert_eq!(ww.count, 4);
        let mut merged = WeightedWelfordState::new();
        assert_eq!(
            unsafe { rgsafemath_weighted_chan_merge(&ww, &ww, &mut merged) },
            RGSAFEMATH_OK
        );
        assert_eq!(merged.count, 8);

        let chain = [1.0, 2.0, 1.0, 2.0, 1.0, 2.0, 1.0, 2.0];
        let mut lv_count = 0usize;
        assert_eq!(
            unsafe {
                rgsafemath_flyvbjerg_petersen_blocking(
                    chain.as_ptr(),
                    chain.len(),
                    core::ptr::null_mut(),
                    0,
                    &mut lv_count,
                )
            },
            RGSAFEMATH_OK
        );
        assert!(lv_count >= 2);
        let mut lv = BlockingLevel {
            block_size: 0,
            n_blocks: 0,
            mean: 0.0,
            variance: 0.0,
            se: 0.0,
            se_uncertainty: 0.0,
        };
        assert_eq!(
            unsafe {
                rgsafemath_flyvbjerg_petersen_certified_se(chain.as_ptr(), chain.len(), &mut lv)
            },
            RGSAFEMATH_OK
        );
        assert_eq!(lv.mean, 1.5);

        let traj = [100.0, 50.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0];
        let mut eq = EquilibrationResult {
            burn_in: 0,
            n_eff: 0,
            mean: 0.0,
            variance: 0.0,
            se: 0.0,
        };
        assert_eq!(
            unsafe { rgsafemath_suffix_scatter_equilibration(traj.as_ptr(), traj.len(), &mut eq) },
            RGSAFEMATH_OK
        );
        assert_eq!(eq.burn_in, 2);

        let w_chain = [1.0, 2.0, 1.0, 2.0, 1.0, 2.0, 1.0, 2.0];
        let mut w_lv_count = 0usize;
        assert_eq!(
            unsafe {
                rgsafemath_flyvbjerg_petersen_weighted_blocking(
                    chain.as_ptr(),
                    w_chain.as_ptr(),
                    chain.len(),
                    core::ptr::null_mut(),
                    0,
                    &mut w_lv_count,
                )
            },
            RGSAFEMATH_OK
        );
        assert_eq!(w_lv_count, lv_count);
        let mut mser_eq = EquilibrationResult {
            burn_in: 0,
            n_eff: 0,
            mean: 0.0,
            variance: 0.0,
            se: 0.0,
        };
        assert_eq!(
            unsafe {
                rgsafemath_mser_equilibration(
                    traj.as_ptr(),
                    traj.len(),
                    traj.len() / 2,
                    &mut mser_eq,
                )
            },
            RGSAFEMATH_OK
        );
        assert_eq!(mser_eq.burn_in, 2);

        let lx = [1.0e16, 3.0, -1.0e16];
        let ly = [1.0e16, -1.0, -1.0e16];
        let mut l1 = 0.0;
        let mut lp = 0.0;
        let mut lpd = 0.0;
        assert_eq!(
            unsafe { rgsafemath_l1_distance_certified(lx.as_ptr(), ly.as_ptr(), 3, &mut l1) },
            RGSAFEMATH_OK
        );
        assert_eq!(l1, 4.0);
        assert_eq!(
            unsafe { rgsafemath_lp_norm_certified([3.0, 4.0].as_ptr(), 2, 2.0, &mut lp) },
            RGSAFEMATH_OK
        );
        assert_eq!(lp, 5.0);
        assert_eq!(
            unsafe { rgsafemath_lp_distance_certified(lx.as_ptr(), ly.as_ptr(), 3, 2.0, &mut lpd) },
            RGSAFEMATH_OK
        );
        assert_eq!(lpd, 4.0);

        let w = [1.0, 1.0, 1.0, 1.0];
        let h = unsafe { rgsafemath_entropy_bits_certified(w.as_ptr(), 4, 0) };
        assert!((h - 2.0).abs() <= 4.0 * f64::EPSILON);

        let mut p1 = rgsafemath_pebay_cov_init();
        let mut p2 = rgsafemath_pebay_cov_init();
        let mut pm = rgsafemath_pebay_cov_init();
        let mut ps = rgsafemath_pebay_cov_init();
        unsafe {
            rgsafemath_pebay_cov_push(&mut p1, 1.0, 2.0);
            rgsafemath_pebay_cov_push(&mut p1, 2.0, 4.0);
            rgsafemath_pebay_cov_push(&mut p2, 3.0, 6.0);
            rgsafemath_pebay_cov_push(&mut p2, 4.0, 8.0);
            assert_eq!(rgsafemath_pebay_cov_merge(&p1, &p2, &mut pm), RGSAFEMATH_OK);
            let px = [1.0, 2.0, 3.0, 4.0];
            let py = [2.0, 4.0, 6.0, 8.0];
            assert_eq!(
                rgsafemath_pebay_cov_stats(px.as_ptr(), py.as_ptr(), 4, &mut ps),
                RGSAFEMATH_OK
            );
            assert!((rgsafemath_pebay_cov_pearson_r(&pm) - 1.0).abs() <= 1e-14);
            assert!((rgsafemath_pebay_cov_pearson_r(&ps) - 1.0).abs() <= 1e-14);
            let alt = [1.0, -1.0, 1.0, -1.0];
            assert!((rgsafemath_lag1_autocorr_certified(alt.as_ptr(), 4) + 1.0).abs() <= 1e-14);
            let pr = [0.0, 1.0];
            let oc = [0.0, 1.0];
            assert_eq!(
                rgsafemath_brier_score_certified(pr.as_ptr(), oc.as_ptr(), 2),
                0.0
            );
            assert_eq!(
                rgsafemath_log_loss_certified(pr.as_ptr(), oc.as_ptr(), 2, 0.0),
                0.0
            );

            assert_eq!(rgsafemath_sin_deg_certified(30.0), 0.5);
            assert_eq!(rgsafemath_cos_deg_certified(120.0), -0.5);
            let mut sd = 0.0;
            let mut cd = 0.0;
            assert_eq!(
                rgsafemath_sincos_deg_certified(90.0, &mut sd, &mut cd),
                RGSAFEMATH_OK
            );
            assert_eq!((sd, cd), (1.0, 0.0));
            let mut tc = TriclinicCell {
                h: [0.0; 9],
                volume: 0.0,
                singular_values: [0.0; 3],
                condition_number: 0.0,
                rank: 0,
                reserved: 0,
            };
            assert_eq!(
                rgsafemath_triclinic_cell_certified(3.0, 4.0, 5.0, 90.0, 90.0, 90.0, &mut tc),
                RGSAFEMATH_OK
            );
            assert_eq!(tc.volume, 60.0);
            assert_eq!(tc.rank, 3);
            let mut cg = CellGeometry {
                signed_volume: 0.0,
                volume: 0.0,
                singular_values: [0.0; 3],
                condition_number: 0.0,
                rank: 0,
                reserved: 0,
            };
            assert_eq!(
                rgsafemath_cell_geometry_certified(tc.h.as_ptr(), 0.0, &mut cg),
                RGSAFEMATH_OK
            );
            assert_eq!(cg.signed_volume, 60.0);
            assert_eq!(cg.rank, 3);

            assert_eq!(
                rgsafemath_schur_rank1_residual_certified(1.0, [1.0].as_ptr(), 1),
                0.0
            );
            let k_dpp = [1.0, 1.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0, 4.0];
            let mut sel = [0usize; 3];
            let mut gains = [0.0f64; 3];
            let mut count = 0usize;
            let mut log_det = 0.0f64;
            assert_eq!(
                rgsafemath_dpp_greedy_map_certified(
                    k_dpp.as_ptr(),
                    3,
                    0,
                    3,
                    1e-12,
                    sel.as_mut_ptr(),
                    gains.as_mut_ptr(),
                    &mut count,
                    &mut log_det,
                ),
                RGSAFEMATH_OK
            );
            assert_eq!(count, 2);
            assert_eq!(sel[0], 2);
            assert_eq!(sel[1], 0);
            let mut d2_step = [1.0, 4.0];
            let mut c_step = [0.0; 2];
            let mut lg_step = 0.0;
            assert_eq!(
                rgsafemath_schur_rank1_update_certified(
                    [1.0, 4.0].as_ptr(),
                    [0.0, 4.0].as_ptr(),
                    c_step.as_mut_ptr(),
                    d2_step.as_mut_ptr(),
                    2,
                    1,
                    0,
                    1,
                    &mut lg_step,
                ),
                RGSAFEMATH_OK
            );
            assert_eq!(d2_step[1], 0.0);
            assert_eq!(d2_step[0], 1.0);

            assert_eq!(rgsafemath_erf_diff_certified(3.0, 3.0), 0.0);
            assert!(rgsafemath_erf_diff_certified(10.0, 10.0 - 1.0e-10) > 0.0);
            assert!(
                (rgsafemath_ewald_split_lambda_certified(1.0, 0.0, 0.0)
                    - core::f64::consts::FRAC_2_SQRT_PI)
                    .abs()
                    <= 4.0 * f64::EPSILON
            );

            let mat = [4.0, 0.0, 0.0, 9.0];
            let mut out_m = [0.0; 4];
            let mut out_e = [0.0; 2];
            let mut eb = 0.0;
            let mut fb = 0.0;
            assert_eq!(
                rgsafemath_sym_matrix_sqrt_certified(
                    mat.as_ptr(),
                    2,
                    out_m.as_mut_ptr(),
                    out_e.as_mut_ptr(),
                    &mut eb,
                    &mut fb,
                ),
                RGSAFEMATH_OK
            );
            assert!((out_m[0] - 2.0).abs() <= 1e-14 && (out_m[3] - 3.0).abs() <= 1e-14);
            assert_eq!(
                rgsafemath_sym_matrix_exp_certified(
                    [0.0; 4].as_ptr(),
                    2,
                    out_m.as_mut_ptr(),
                    out_e.as_mut_ptr(),
                    &mut eb,
                    &mut fb,
                ),
                RGSAFEMATH_OK
            );
            assert!((out_m[0] - 1.0).abs() <= 1e-14 && (out_m[3] - 1.0).abs() <= 1e-14);

            let mut csb = ClusterSubspaceBound {
                res_frob: 0.0,
                res_spectral: 0.0,
                orth_defect: 0.0,
                effective_gap: 0.0,
                sin_theta_frob: 0.0,
                sin_theta_spectral: 0.0,
                certified: 0,
                reserved: 0,
            };
            assert_eq!(
                rgsafemath_sym_gev_cluster_subspace_bound(
                    [1.0, 0.0, 0.0, 5.0].as_ptr(),
                    [1.0, 0.0, 0.0, 1.0].as_ptr(),
                    [1.0, 0.0].as_ptr(),
                    [1.0].as_ptr(),
                    2,
                    1,
                    3.0,
                    &mut csb,
                ),
                RGSAFEMATH_OK
            );
            assert_eq!(csb.certified, 1);

            let mut gsb = GsvdCertBound {
                res_a_frob: 0.0,
                res_b_frob: 0.0,
                orth_u_frob: 0.0,
                orth_v_frob: 0.0,
                max_cs_norm_err: 0.0,
                pair_angle_bound: 0.0,
                certified: 0,
                reserved: 0,
            };
            let eye2 = [1.0, 0.0, 0.0, 1.0];
            assert_eq!(
                rgsafemath_gsvd_certified_bounds(
                    [0.6, 0.0, 0.0, 0.8].as_ptr(),
                    [0.8, 0.0, 0.0, 0.6].as_ptr(),
                    eye2.as_ptr(),
                    eye2.as_ptr(),
                    eye2.as_ptr(),
                    [0.6, 0.8].as_ptr(),
                    [0.8, 0.6].as_ptr(),
                    2,
                    2,
                    2,
                    2,
                    &mut gsb,
                ),
                RGSAFEMATH_OK
            );
            assert_eq!(gsb.certified, 1);

            let n_mat = [0.0, 0.4, 0.2, 0.0];
            let u = [1.0, 2.0];
            let v = [0.5, 0.25];
            let mut out_x = [0.0; 2];
            assert_eq!(
                rgsafemath_gth_triplet_solve(
                    n_mat.as_ptr(),
                    u.as_ptr(),
                    v.as_ptr(),
                    v.as_ptr(),
                    2,
                    0,
                    out_x.as_mut_ptr(),
                ),
                RGSAFEMATH_OK
            );
            assert!((out_x[0] - 1.0).abs() < 1e-14 && (out_x[1] - 2.0).abs() < 1e-14);

            let w2 = [0.0, 1.0, 1.0, 0.0];
            let a2 = [0.25, 0.5];
            let s2 = [1.0, -1.0];
            assert_eq!(
                rgsafemath_gth_friedkin_johnsen_solve(
                    w2.as_ptr(),
                    a2.as_ptr(),
                    s2.as_ptr(),
                    2,
                    out_x.as_mut_ptr(),
                ),
                RGSAFEMATH_OK
            );
            assert!((out_x[0] + 0.2).abs() < 1e-14 && (out_x[1] + 0.6).abs() < 1e-14);

            let mut pi = [0.0; 2];
            assert_eq!(
                rgsafemath_gth_degroot_stationary(w2.as_ptr(), 2, pi.as_mut_ptr()),
                RGSAFEMATH_OK
            );
            assert!((pi[0] - 0.5).abs() < 1e-14 && (pi[1] - 0.5).abs() < 1e-14);

            let mut iv_lo = [0.0; 2];
            let mut iv_hi = [0.0; 2];
            let mut ratio = 1.0;
            let mut cert = 0u32;
            assert_eq!(
                rgsafemath_gth_triplet_interval_certify(
                    n_mat.as_ptr(),
                    n_mat.as_ptr(),
                    u.as_ptr(),
                    v.as_ptr(),
                    v.as_ptr(),
                    v.as_ptr(),
                    v.as_ptr(),
                    2,
                    iv_lo.as_mut_ptr(),
                    iv_hi.as_mut_ptr(),
                    &mut ratio,
                    &mut cert,
                ),
                RGSAFEMATH_OK
            );
            assert_eq!(cert, 1);
            assert!(iv_lo[0] <= 1.0 && 1.0 <= iv_hi[0] && iv_lo[1] <= 2.0 && 2.0 <= iv_hi[1]);

            let cond = [0.0, 2.0, 2.0, 0.0];
            let mut reff = 0.0;
            assert_eq!(
                rgsafemath_graph_laplacian_effective_resistance(cond.as_ptr(), 2, 0, 1, &mut reff),
                RGSAFEMATH_OK
            );
            assert!((reff - 0.5).abs() < 1e-15);

            let pts = [-1.0, 0.0, 1.0, 0.0, 0.0, -1.0, 0.0, 1.0];
            let mut med = [0.0; 2];
            let mut obj = 0.0;
            let mut sg = 1.0;
            let mut st = 1.0;
            let mut it = 0usize;
            let mut conv = 0u32;
            assert_eq!(
                rgsafemath_weiszfeld_geometric_median_certified(
                    pts.as_ptr(),
                    core::ptr::null(),
                    4,
                    2,
                    200,
                    1e-12,
                    med.as_mut_ptr(),
                    &mut obj,
                    &mut sg,
                    &mut st,
                    &mut it,
                    &mut conv,
                ),
                RGSAFEMATH_OK
            );
            assert_eq!(conv, 1);
            assert!(med[0].abs() < 1e-13 && med[1].abs() < 1e-13 && (obj - 4.0).abs() < 1e-13);
        }
    }
}
