// MIT License
// Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>

//! C11 ABI bindings for certified SciMap numerical primitives and certificates:
//! - `division_cutoff_ge` (exact binary64 division threshold inversion)
//! - `affine_norm_sq_cmp` (exact full-range 3D affine squared-norm predicate)
//! - `exact_weighted_dot` & `certified_weighted_gram` (weighted Gram certificates)
//! - `logdet_moment_bounds` (third-order GP log-det residual moment enclosure)
//! - `erfcx_moments_certified` & `erfcx_gap_certified` (jointly certified erfcx moments up to order 64)
//! - `variance_gate_three_tier_cm` & `variance_gate_cm` (three-tier certified GP variance gate)
//! - `schur_rails_certify` & `schur_rails_solve_and_certify` (finite-error signed Schur rails)
//! - `feedback_gate`, `feedback_direct`, `inverse_residual_bound` (feedback-cycle positive Schur)
//! - `lifted_logdet`, `certified_logdet_f128`, `temple_negative_mode_cert` (rank-1 lift + Temple mode)
//! - `capacity_solve_pcg` & `star_mesh_capacity` (complementary Dirichlet/Thomson + Rayleigh ledger)

use core::cmp::Ordering;
use core::slice;

use rgsafemath_core::{
    ERFCX_MOMENTS_MAX_ORDER, PcgConfig, PcgPreconditioner, WeightedGramMode, affine_norm_sq_cmp,
    certified_logdet_f128, certified_weighted_gram, division_cutoff_ge, erfcx_gap_certified,
    erfcx_moments_certified, exact_weighted_dot, feedback_direct, feedback_gate,
    inverse_residual_bound, lifted_logdet, logdet_moment_bounds, schur_rails_certify,
    schur_rails_solve_and_certify, shortest_resistance_forest, solve_capacity_pcg,
    star_mesh_capacity_interval_f64, star_mesh_capacity_interval_f128,
    star_mesh_capacity_ledger_f64, star_mesh_capacity_ledger_f128, star_mesh_capacity_ledger_mixed,
    temple_negative_mode_cert, variance_gate_colmajor, variance_gate_three_tier_colmajor,
};

use crate::{
    RGSAFEMATH_ERR_INVALID_ARG, RGSAFEMATH_ERR_NOT_CONVERGED, RGSAFEMATH_ERR_PIVOT,
    RGSAFEMATH_ERR_RANGE, RGSAFEMATH_ERR_SHAPE, RGSAFEMATH_OK,
};

#[inline]
fn check_read<T>(ptr: *const T, len: usize) -> Result<(), i32> {
    if len == 0 {
        return Ok(());
    }
    let Some(bytes) = len.checked_mul(core::mem::size_of::<T>()) else {
        return Err(RGSAFEMATH_ERR_SHAPE);
    };
    if bytes > isize::MAX as usize || ptr.is_null() || !ptr.is_aligned() {
        return Err(RGSAFEMATH_ERR_INVALID_ARG);
    }
    if (ptr as usize).checked_add(bytes).is_none() {
        return Err(RGSAFEMATH_ERR_INVALID_ARG);
    }
    Ok(())
}

#[inline]
fn check_write<T>(ptr: *mut T, len: usize) -> Result<(), i32> {
    check_read(ptr.cast_const(), len)
}

#[inline]
unsafe fn read_slice<'a, T>(ptr: *const T, len: usize) -> Result<&'a [T], i32> {
    check_read(ptr, len)?;
    if len == 0 {
        Ok(&[])
    } else {
        Ok(unsafe { slice::from_raw_parts(ptr, len) })
    }
}

#[inline]
unsafe fn write_slice<'a, T>(ptr: *mut T, len: usize) -> Result<&'a mut [T], i32> {
    check_write(ptr, len)?;
    if len == 0 {
        Ok(&mut [])
    } else {
        Ok(unsafe { slice::from_raw_parts_mut(ptr, len) })
    }
}

// ---------------------------------------------------------------------------
// 1. Exact binary64 division threshold inversion (landfold)
// ---------------------------------------------------------------------------

#[unsafe(no_mangle)]
pub extern "C" fn rgsafemath_division_cutoff_ge(bound: f64, divisor: f64) -> f64 {
    division_cutoff_ge(bound, divisor)
}

// ---------------------------------------------------------------------------
// 2. Exact full-range 3D affine squared-norm predicate (linkcell)
// ---------------------------------------------------------------------------

/// Compare `||q - p + sum_j s[j] * h[j]||_2^2` against `radius^2` exactly.
///
/// `h` is column-major 3x3 (`[h00, h10, h20, h01, h11, h21, h02, h12, h22]`).
/// Writes `-1` (`<`), `0` (`==`), or `+1` (`>`) into `*out_cmp`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_affine_norm_sq_cmp(
    p: *const f64,
    q: *const f64,
    h: *const f64,
    s: *const i32,
    radius: f64,
    out_cmp: *mut i32,
) -> i32 {
    if check_read(p, 3).is_err()
        || check_read(q, 3).is_err()
        || check_read(h, 9).is_err()
        || check_read(s, 3).is_err()
        || check_write(out_cmp, 1).is_err()
    {
        return RGSAFEMATH_ERR_INVALID_ARG;
    }
    let p_arr = unsafe { *(p as *const [f64; 3]) };
    let q_arr = unsafe { *(q as *const [f64; 3]) };
    let h_flat = unsafe { *(h as *const [f64; 9]) };
    let h_cols = [
        [h_flat[0], h_flat[1], h_flat[2]],
        [h_flat[3], h_flat[4], h_flat[5]],
        [h_flat[6], h_flat[7], h_flat[8]],
    ];
    let s_arr = unsafe { *(s as *const [i32; 3]) };
    let Some(ord) = affine_norm_sq_cmp(p_arr, q_arr, h_cols, s_arr, radius) else {
        return RGSAFEMATH_ERR_INVALID_ARG;
    };
    let code = match ord {
        Ordering::Less => -1,
        Ordering::Equal => 0,
        Ordering::Greater => 1,
    };
    unsafe { out_cmp.write(code) };
    RGSAFEMATH_OK
}

// ---------------------------------------------------------------------------
// 3. Exact weighted dot product & certified weighted Gram (rgdesc)
// ---------------------------------------------------------------------------

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_exact_weighted_dot(
    a: *const f64,
    b: *const f64,
    w: *const f64,
    n: usize,
    out: *mut f64,
) -> i32 {
    if check_write(out, 1).is_err() {
        return RGSAFEMATH_ERR_INVALID_ARG;
    }
    let (Ok(sa), Ok(sb), Ok(sw)) = (
        unsafe { read_slice(a, n) },
        unsafe { read_slice(b, n) },
        unsafe { read_slice(w, n) },
    ) else {
        return RGSAFEMATH_ERR_INVALID_ARG;
    };
    let val = exact_weighted_dot(sa, sb, sw);
    unsafe { out.write(val) };
    RGSAFEMATH_OK
}

/// Certified symmetric weighted Gram `G = J^T diag(weights) J` for row-major `J` (`d x k`).
///
/// `mode`:
/// - `0`: `SqrtPacked`
/// - `1`: `SqrtPackedWithFallback { rel_tol, abs_tol }`
/// - `2`: `BalancedOneSided { second_order: false, rel_tol, abs_tol }`
/// - `3`: `BalancedOneSided { second_order: true, rel_tol, abs_tol }`
/// - `4`: `ExactAll`
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn rgsafemath_weighted_gram_certified(
    j_row_major: *const f64,
    weights: *const f64,
    d: usize,
    k: usize,
    mode: u32,
    rel_tol: f64,
    abs_tol: f64,
    out_matrix: *mut f64,
    out_abs_bound: *mut f64,
    out_exact_fallbacks: *mut usize,
) -> i32 {
    let gram_mode = match mode {
        0 => WeightedGramMode::SqrtPacked,
        1 => WeightedGramMode::SqrtPackedWithFallback { rel_tol, abs_tol },
        2 => WeightedGramMode::BalancedOneSided {
            second_order: false,
            rel_tol,
            abs_tol,
        },
        3 => WeightedGramMode::BalancedOneSided {
            second_order: true,
            rel_tol,
            abs_tol,
        },
        4 => WeightedGramMode::ExactAll,
        _ => return RGSAFEMATH_ERR_INVALID_ARG,
    };
    let Some(dk) = d.checked_mul(k) else {
        return RGSAFEMATH_ERR_SHAPE;
    };
    let Some(kk) = k.checked_mul(k) else {
        return RGSAFEMATH_ERR_SHAPE;
    };
    let (Ok(sj), Ok(sw), Ok(sm), Ok(sb)) = (
        unsafe { read_slice(j_row_major, dk) },
        unsafe { read_slice(weights, d) },
        unsafe { write_slice(out_matrix, kk) },
        unsafe { write_slice(out_abs_bound, kk) },
    ) else {
        return RGSAFEMATH_ERR_INVALID_ARG;
    };
    if !out_exact_fallbacks.is_null() && check_write(out_exact_fallbacks, 1).is_err() {
        return RGSAFEMATH_ERR_INVALID_ARG;
    }
    match certified_weighted_gram(sj, d, k, sw, gram_mode) {
        Ok(res) => {
            sm.copy_from_slice(&res.matrix);
            sb.copy_from_slice(&res.abs_bound);
            if !out_exact_fallbacks.is_null() {
                unsafe { out_exact_fallbacks.write(res.exact_fallbacks) };
            }
            RGSAFEMATH_OK
        }
        Err(rgsafemath_core::WeightedGramError::Shape) => RGSAFEMATH_ERR_SHAPE,
        Err(rgsafemath_core::WeightedGramError::Overflow) => RGSAFEMATH_ERR_RANGE,
        Err(_) => RGSAFEMATH_ERR_INVALID_ARG,
    }
}

// ---------------------------------------------------------------------------
// 4. Third-order GP log-determinant residual moment enclosure
// ---------------------------------------------------------------------------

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
    if check_write(out_lo, 1).is_err() || check_write(out_hi, 1).is_err() || out_lo == out_hi {
        return RGSAFEMATH_ERR_INVALID_ARG;
    }
    let Some(iv) = logdet_moment_bounds(trace_lo, trace_hi, sq_lo, sq_hi, rho) else {
        return RGSAFEMATH_ERR_RANGE;
    };
    unsafe {
        out_lo.write(iv.lo);
        out_hi.write(iv.hi);
    }
    RGSAFEMATH_OK
}

// ---------------------------------------------------------------------------
// 5. Jointly certified erfcx moments (0..=max_order) and asymptotic gap
// ---------------------------------------------------------------------------

/// Compute certified enclosures `[out_lo[j], out_hi[j]]` for `j = 0..=max_order`
/// of `F_j(x) = (-1)^j erfcx^(j)(x)` for `x >= 0` and `max_order <= 64`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_erfcx_moments_certified(
    x: f64,
    max_order: usize,
    out_lo: *mut f64,
    out_hi: *mut f64,
    out_method: *mut u32,
) -> i32 {
    if max_order > ERFCX_MOMENTS_MAX_ORDER {
        return RGSAFEMATH_ERR_RANGE;
    }
    let count = max_order + 1;
    let (Ok(slo), Ok(shi)) = (unsafe { write_slice(out_lo, count) }, unsafe {
        write_slice(out_hi, count)
    }) else {
        return RGSAFEMATH_ERR_INVALID_ARG;
    };
    if !out_method.is_null() && check_write(out_method, 1).is_err() {
        return RGSAFEMATH_ERR_INVALID_ARG;
    }
    let Some(res) = erfcx_moments_certified(x, max_order) else {
        return RGSAFEMATH_ERR_INVALID_ARG;
    };
    for j in 0..count {
        slo[j] = res.moments[j].lo;
        shi[j] = res.moments[j].hi;
    }
    if !out_method.is_null() {
        unsafe { out_method.write(res.method as u32) };
    }
    RGSAFEMATH_OK
}

/// Compute certified enclosure of the asymptotic gap `erfcx(x) - 1 / (sqrt(pi) x) < 0`
/// for `x > 0`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_erfcx_gap_certified(
    x: f64,
    out_lo: *mut f64,
    out_hi: *mut f64,
    out_method: *mut u32,
) -> i32 {
    if check_write(out_lo, 1).is_err() || check_write(out_hi, 1).is_err() || out_lo == out_hi {
        return RGSAFEMATH_ERR_INVALID_ARG;
    }
    if !out_method.is_null() && check_write(out_method, 1).is_err() {
        return RGSAFEMATH_ERR_INVALID_ARG;
    }
    let Some(res) = erfcx_gap_certified(x) else {
        return RGSAFEMATH_ERR_INVALID_ARG;
    };
    unsafe {
        out_lo.write(res.interval.lo);
        out_hi.write(res.interval.hi);
    }
    if !out_method.is_null() {
        unsafe { out_method.write(res.method as u32) };
    }
    RGSAFEMATH_OK
}

// ---------------------------------------------------------------------------
// 6. Three-tier certified GP variance/residual gate (GPRidge, column-major)
// ---------------------------------------------------------------------------

/// Direct variance gate given column-major `x, k_mat, r, e` (`m x n`), `d` (`n`),
/// and certified SPD floor `g > 0`. Writes `*out_winner` (`usize::MAX` if ambiguous).
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn rgsafemath_variance_gate_cm(
    m: usize,
    n: usize,
    x: *const f64,
    k_mat: *const f64,
    d: *const f64,
    r: *const f64,
    e: *const f64,
    g: f64,
    out_winner: *mut usize,
    out_lo: *mut f64,
    out_hi: *mut f64,
) -> i32 {
    let Some(mn) = m.checked_mul(n) else {
        return RGSAFEMATH_ERR_SHAPE;
    };
    if check_write(out_winner, 1).is_err() {
        return RGSAFEMATH_ERR_INVALID_ARG;
    }
    let (Ok(sx), Ok(sk), Ok(sd), Ok(sr), Ok(se), Ok(slo), Ok(shi)) = (
        unsafe { read_slice(x, mn) },
        unsafe { read_slice(k_mat, mn) },
        unsafe { read_slice(d, n) },
        unsafe { read_slice(r, mn) },
        unsafe { read_slice(e, mn) },
        unsafe { write_slice(out_lo, n) },
        unsafe { write_slice(out_hi, n) },
    ) else {
        return RGSAFEMATH_ERR_INVALID_ARG;
    };
    match variance_gate_colmajor(m, n, sx, sk, sd, sr, se, g, slo, shi) {
        Ok(winner) => {
            unsafe { out_winner.write(winner.unwrap_or(usize::MAX)) };
            RGSAFEMATH_OK
        }
        Err(rgsafemath_core::VarianceGateError::Shape) => RGSAFEMATH_ERR_SHAPE,
        Err(rgsafemath_core::VarianceGateError::InvalidValue) => RGSAFEMATH_ERR_INVALID_ARG,
    }
}

/// Three-tier certified GP variance argmax gate for column-major `a` (`m x m`),
/// `x, k_mat` (`m x n`), `d` (`n`), and certified SPD floor `g > 0`.
///
/// Writes `*out_winner` (`usize::MAX` if intervals still overlap after Tier 3)
/// and `*out_tier` (`1`, `2`, or `3`). `out_lo` / `out_hi` are optional (`NULL` skips copy).
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn rgsafemath_variance_gate_three_tier_cm(
    m: usize,
    n: usize,
    a: *const f64,
    x: *const f64,
    k_mat: *const f64,
    d: *const f64,
    g: f64,
    out_winner: *mut usize,
    out_tier: *mut u8,
    out_lo: *mut f64,
    out_hi: *mut f64,
) -> i32 {
    let (Some(mm), Some(mn)) = (m.checked_mul(m), m.checked_mul(n)) else {
        return RGSAFEMATH_ERR_SHAPE;
    };
    if check_write(out_winner, 1).is_err() {
        return RGSAFEMATH_ERR_INVALID_ARG;
    }
    if !out_tier.is_null() && check_write(out_tier, 1).is_err() {
        return RGSAFEMATH_ERR_INVALID_ARG;
    }
    let (Ok(sa), Ok(sx), Ok(sk), Ok(sd)) = (
        unsafe { read_slice(a, mm) },
        unsafe { read_slice(x, mn) },
        unsafe { read_slice(k_mat, mn) },
        unsafe { read_slice(d, n) },
    ) else {
        return RGSAFEMATH_ERR_INVALID_ARG;
    };
    match variance_gate_three_tier_colmajor(m, n, sa, sx, sk, sd, g, None) {
        Ok(rep) => {
            unsafe { out_winner.write(rep.winner.unwrap_or(usize::MAX)) };
            if !out_tier.is_null() {
                unsafe { out_tier.write(rep.tier) };
            }
            if !out_lo.is_null() && !out_hi.is_null() {
                let (Ok(slo), Ok(shi)) = (unsafe { write_slice(out_lo, n) }, unsafe {
                    write_slice(out_hi, n)
                }) else {
                    return RGSAFEMATH_ERR_INVALID_ARG;
                };
                slo.copy_from_slice(&rep.lower);
                shi.copy_from_slice(&rep.upper);
            }
            RGSAFEMATH_OK
        }
        Err(rgsafemath_core::VarianceGateError::Shape) => RGSAFEMATH_ERR_SHAPE,
        Err(rgsafemath_core::VarianceGateError::InvalidValue) => RGSAFEMATH_ERR_INVALID_ARG,
    }
}

// ---------------------------------------------------------------------------
// 7. Finite-error signed Schur-complement rails (spectral-instanton, row-major)
// ---------------------------------------------------------------------------

#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn rgsafemath_schur_rails_certify(
    p: usize,
    q: usize,
    r: usize,
    p_mat: *const f64,
    b: *const f64,
    c: *const f64,
    u: *const f64,
    v: *const f64,
    x: *const f64,
    y: *const f64,
    verified_gap: f64,
    out_center: *mut f64,
    out_gram: *mut f64,
    out_majorant: *mut f64,
    out_gap: *mut f64,
    out_eta: *mut f64,
    out_trace_width: *mut f64,
) -> i32 {
    let (Some(pp), Some(pq), Some(qq), Some(pr), Some(rq)) = (
        p.checked_mul(p),
        p.checked_mul(q),
        q.checked_mul(q),
        p.checked_mul(r),
        r.checked_mul(q),
    ) else {
        return RGSAFEMATH_ERR_SHAPE;
    };
    let (Ok(sp), Ok(sb), Ok(sc), Ok(su), Ok(sv), Ok(sx), Ok(sy), Ok(scenter), Ok(sgram)) = (
        unsafe { read_slice(p_mat, pp) },
        unsafe { read_slice(b, pq) },
        unsafe { read_slice(c, qq) },
        unsafe { read_slice(u, pr) },
        unsafe { read_slice(v, rq) },
        unsafe { read_slice(x, pq) },
        unsafe { read_slice(y, pr) },
        unsafe { write_slice(out_center, qq) },
        unsafe { write_slice(out_gram, qq) },
    ) else {
        return RGSAFEMATH_ERR_INVALID_ARG;
    };
    let gap_opt = if verified_gap > 0.0 {
        Some(verified_gap)
    } else {
        None
    };
    match schur_rails_certify(p, q, r, sp, sb, sc, su, sv, sx, sy, gap_opt) {
        Ok(cert) => {
            scenter.copy_from_slice(&cert.center);
            sgram.copy_from_slice(&cert.gram);
            if !out_majorant.is_null() {
                let Ok(smaj) = (unsafe { write_slice(out_majorant, qq) }) else {
                    return RGSAFEMATH_ERR_INVALID_ARG;
                };
                let Some(maj) = cert.materialize_majorant() else {
                    return RGSAFEMATH_ERR_RANGE;
                };
                smaj.copy_from_slice(&maj);
            }
            if !out_gap.is_null() && check_write(out_gap, 1).is_ok() {
                unsafe { out_gap.write(cert.gap) };
            }
            if !out_eta.is_null() && check_write(out_eta, 1).is_ok() {
                unsafe { out_eta.write(cert.eta) };
            }
            if !out_trace_width.is_null() && check_write(out_trace_width, 1).is_ok() {
                unsafe { out_trace_width.write(cert.trace_width) };
            }
            RGSAFEMATH_OK
        }
        Err(rgsafemath_core::SchurRailsError::Shape) => RGSAFEMATH_ERR_SHAPE,
        Err(rgsafemath_core::SchurRailsError::NoVerifiedGap)
        | Err(rgsafemath_core::SchurRailsError::ProposalSolveFailed) => RGSAFEMATH_ERR_PIVOT,
        Err(rgsafemath_core::SchurRailsError::EtaNotContracting) => RGSAFEMATH_ERR_NOT_CONVERGED,
        Err(rgsafemath_core::SchurRailsError::InvalidInput) => RGSAFEMATH_ERR_INVALID_ARG,
    }
}

#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn rgsafemath_schur_rails_solve_and_certify(
    p: usize,
    q: usize,
    r: usize,
    p_mat: *const f64,
    b: *const f64,
    c: *const f64,
    u: *const f64,
    v: *const f64,
    verified_gap: f64,
    out_center: *mut f64,
    out_gram: *mut f64,
    out_majorant: *mut f64,
    out_gap: *mut f64,
    out_eta: *mut f64,
    out_trace_width: *mut f64,
) -> i32 {
    let (Some(pp), Some(pq), Some(qq), Some(pr), Some(rq)) = (
        p.checked_mul(p),
        p.checked_mul(q),
        q.checked_mul(q),
        p.checked_mul(r),
        r.checked_mul(q),
    ) else {
        return RGSAFEMATH_ERR_SHAPE;
    };
    let (Ok(sp), Ok(sb), Ok(sc), Ok(su), Ok(sv), Ok(scenter), Ok(sgram)) = (
        unsafe { read_slice(p_mat, pp) },
        unsafe { read_slice(b, pq) },
        unsafe { read_slice(c, qq) },
        unsafe { read_slice(u, pr) },
        unsafe { read_slice(v, rq) },
        unsafe { write_slice(out_center, qq) },
        unsafe { write_slice(out_gram, qq) },
    ) else {
        return RGSAFEMATH_ERR_INVALID_ARG;
    };
    let gap_opt = if verified_gap > 0.0 {
        Some(verified_gap)
    } else {
        None
    };
    match schur_rails_solve_and_certify(p, q, r, sp, sb, sc, su, sv, gap_opt) {
        Ok(cert) => {
            scenter.copy_from_slice(&cert.center);
            sgram.copy_from_slice(&cert.gram);
            if !out_majorant.is_null() {
                let Ok(smaj) = (unsafe { write_slice(out_majorant, qq) }) else {
                    return RGSAFEMATH_ERR_INVALID_ARG;
                };
                let Some(maj) = cert.materialize_majorant() else {
                    return RGSAFEMATH_ERR_RANGE;
                };
                smaj.copy_from_slice(&maj);
            }
            if !out_gap.is_null() && check_write(out_gap, 1).is_ok() {
                unsafe { out_gap.write(cert.gap) };
            }
            if !out_eta.is_null() && check_write(out_eta, 1).is_ok() {
                unsafe { out_eta.write(cert.eta) };
            }
            if !out_trace_width.is_null() && check_write(out_trace_width, 1).is_ok() {
                unsafe { out_trace_width.write(cert.trace_width) };
            }
            RGSAFEMATH_OK
        }
        Err(rgsafemath_core::SchurRailsError::Shape) => RGSAFEMATH_ERR_SHAPE,
        Err(rgsafemath_core::SchurRailsError::NoVerifiedGap)
        | Err(rgsafemath_core::SchurRailsError::ProposalSolveFailed) => RGSAFEMATH_ERR_PIVOT,
        Err(rgsafemath_core::SchurRailsError::EtaNotContracting) => RGSAFEMATH_ERR_NOT_CONVERGED,
        Err(rgsafemath_core::SchurRailsError::InvalidInput) => RGSAFEMATH_ERR_INVALID_ARG,
    }
}

// ---------------------------------------------------------------------------
// 8. Feedback-cycle logdet/inertia certificates (rgmin, row-major)
// ---------------------------------------------------------------------------

#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn rgsafemath_feedback_gate(
    n: usize,
    b: *const f64,
    z: *const f64,
    f: *const f64,
    out_first: *mut f64,
    out_remainder: *mut f64,
    out_components: *mut usize,
    out_largest_component: *mut usize,
    out_work: *mut u64,
) -> i32 {
    let Some(nn) = n.checked_mul(n) else {
        return RGSAFEMATH_ERR_SHAPE;
    };
    if check_write(out_first, 1).is_err() || check_write(out_remainder, 1).is_err() {
        return RGSAFEMATH_ERR_INVALID_ARG;
    }
    let (Ok(sb), Ok(sz), Ok(sf)) = (
        unsafe { read_slice(b, nn) },
        unsafe { read_slice(z, nn) },
        unsafe { read_slice(f, nn) },
    ) else {
        return RGSAFEMATH_ERR_INVALID_ARG;
    };
    match feedback_gate(n, sb, sz, sf) {
        Ok(res) => {
            unsafe {
                out_first.write(res.first);
                out_remainder.write(res.remainder);
            }
            if !out_components.is_null() && check_write(out_components, 1).is_ok() {
                unsafe { out_components.write(res.components) };
            }
            if !out_largest_component.is_null() && check_write(out_largest_component, 1).is_ok() {
                unsafe { out_largest_component.write(res.largest_component) };
            }
            if !out_work.is_null() && check_write(out_work, 1).is_ok() {
                unsafe { out_work.write(res.work) };
            }
            RGSAFEMATH_OK
        }
        Err(rgsafemath_core::FeedbackError::Shape) => RGSAFEMATH_ERR_SHAPE,
        Err(rgsafemath_core::FeedbackError::NotContracting) => RGSAFEMATH_ERR_NOT_CONVERGED,
        Err(rgsafemath_core::FeedbackError::Overflow) => RGSAFEMATH_ERR_RANGE,
        Err(_) => RGSAFEMATH_ERR_INVALID_ARG,
    }
}

#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn rgsafemath_feedback_direct(
    n: usize,
    d: usize,
    z: *const f64,
    e: *const f64,
    inv_error: f64,
    out_center: *mut f64,
    out_trace_radius: *mut f64,
    out_remainder: *mut f64,
) -> i32 {
    let Some(m) = n.checked_mul(d) else {
        return RGSAFEMATH_ERR_SHAPE;
    };
    let (Some(mm), Some(ndd)) = (m.checked_mul(m), m.checked_mul(d)) else {
        return RGSAFEMATH_ERR_SHAPE;
    };
    if check_write(out_center, 1).is_err()
        || check_write(out_trace_radius, 1).is_err()
        || check_write(out_remainder, 1).is_err()
    {
        return RGSAFEMATH_ERR_INVALID_ARG;
    }
    let (Ok(sz), Ok(se)) = (unsafe { read_slice(z, mm) }, unsafe { read_slice(e, ndd) }) else {
        return RGSAFEMATH_ERR_INVALID_ARG;
    };
    match feedback_direct(n, d, sz, se, inv_error) {
        Ok(res) => {
            unsafe {
                out_center.write(res.center);
                out_trace_radius.write(res.trace_radius);
                out_remainder.write(res.remainder);
            }
            RGSAFEMATH_OK
        }
        Err(rgsafemath_core::FeedbackError::Shape) => RGSAFEMATH_ERR_SHAPE,
        Err(rgsafemath_core::FeedbackError::NotContracting) => RGSAFEMATH_ERR_NOT_CONVERGED,
        Err(rgsafemath_core::FeedbackError::Overflow) => RGSAFEMATH_ERR_RANGE,
        Err(_) => RGSAFEMATH_ERR_INVALID_ARG,
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_inverse_residual_bound(
    n: usize,
    a: *const f64,
    z: *const f64,
    out_r_inf: *mut f64,
    out_z_inf: *mut f64,
    out_inv_error: *mut f64,
) -> i32 {
    let Some(nn) = n.checked_mul(n) else {
        return RGSAFEMATH_ERR_SHAPE;
    };
    if check_write(out_r_inf, 1).is_err()
        || check_write(out_z_inf, 1).is_err()
        || check_write(out_inv_error, 1).is_err()
    {
        return RGSAFEMATH_ERR_INVALID_ARG;
    }
    let (Ok(sa), Ok(sz)) = (unsafe { read_slice(a, nn) }, unsafe { read_slice(z, nn) }) else {
        return RGSAFEMATH_ERR_INVALID_ARG;
    };
    match inverse_residual_bound(n, sa, sz) {
        Ok(res) => {
            unsafe {
                out_r_inf.write(res.r_inf);
                out_z_inf.write(res.z_inf);
                out_inv_error.write(res.inv_error);
            }
            RGSAFEMATH_OK
        }
        Err(rgsafemath_core::FeedbackError::Shape) => RGSAFEMATH_ERR_SHAPE,
        Err(rgsafemath_core::FeedbackError::NotContracting) => RGSAFEMATH_ERR_NOT_CONVERGED,
        Err(rgsafemath_core::FeedbackError::Overflow) => RGSAFEMATH_ERR_RANGE,
        Err(_) => RGSAFEMATH_ERR_INVALID_ARG,
    }
}

// ---------------------------------------------------------------------------
// 9. Rank-one SPD lift logdet & Temple generalized negative-mode cert (rgsaddle)
// ---------------------------------------------------------------------------

#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn rgsafemath_lifted_logdet(
    k: *const f64,
    u: *const f64,
    n: usize,
    alpha: f64,
    want_log: i32,
    out_negative: *mut usize,
    out_log_lo: *mut f64,
    out_log_hi: *mut f64,
    out_q_close: *mut f64,
    out_delta_hi: *mut f64,
) -> i32 {
    let Some(nn) = n.checked_mul(n) else {
        return RGSAFEMATH_ERR_SHAPE;
    };
    if check_write(out_negative, 1).is_err()
        || check_write(out_log_lo, 1).is_err()
        || check_write(out_log_hi, 1).is_err()
    {
        return RGSAFEMATH_ERR_INVALID_ARG;
    }
    let (Ok(sk), Ok(su)) = (unsafe { read_slice(k, nn) }, unsafe { read_slice(u, n) }) else {
        return RGSAFEMATH_ERR_INVALID_ARG;
    };
    match lifted_logdet(sk, n, su, alpha, want_log != 0) {
        Ok(cert) => {
            unsafe {
                out_negative.write(cert.negative);
                out_log_lo.write(cert.log_abs_det.lo);
                out_log_hi.write(cert.log_abs_det.hi);
            }
            if !out_q_close.is_null() && check_write(out_q_close, 1).is_ok() {
                unsafe { out_q_close.write(cert.q_close) };
            }
            if !out_delta_hi.is_null() && check_write(out_delta_hi, 1).is_ok() {
                unsafe { out_delta_hi.write(cert.delta_hi) };
            }
            RGSAFEMATH_OK
        }
        Err(rgsafemath_core::LiftedLogdetError::Shape) => RGSAFEMATH_ERR_SHAPE,
        Err(rgsafemath_core::LiftedLogdetError::NotCertified) => RGSAFEMATH_ERR_PIVOT,
        Err(rgsafemath_core::LiftedLogdetError::Overflow) => RGSAFEMATH_ERR_RANGE,
        Err(_) => RGSAFEMATH_ERR_INVALID_ARG,
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_certified_logdet_f128(
    k: *const f64,
    n: usize,
    out_negative: *mut usize,
    out_log_lo: *mut f64,
    out_log_hi: *mut f64,
) -> i32 {
    let Some(nn) = n.checked_mul(n) else {
        return RGSAFEMATH_ERR_SHAPE;
    };
    if check_write(out_negative, 1).is_err()
        || check_write(out_log_lo, 1).is_err()
        || check_write(out_log_hi, 1).is_err()
    {
        return RGSAFEMATH_ERR_INVALID_ARG;
    }
    let Ok(sk) = (unsafe { read_slice(k, nn) }) else {
        return RGSAFEMATH_ERR_INVALID_ARG;
    };
    match certified_logdet_f128(sk, n) {
        Ok(cert) => {
            unsafe {
                out_negative.write(cert.negative);
                out_log_lo.write(cert.log_abs_det.lo);
                out_log_hi.write(cert.log_abs_det.hi);
            }
            RGSAFEMATH_OK
        }
        Err(rgsafemath_core::LiftedLogdetError::Shape) => RGSAFEMATH_ERR_SHAPE,
        Err(rgsafemath_core::LiftedLogdetError::NotCertified) => RGSAFEMATH_ERR_PIVOT,
        Err(rgsafemath_core::LiftedLogdetError::Overflow) => RGSAFEMATH_ERR_RANGE,
        Err(_) => RGSAFEMATH_ERR_INVALID_ARG,
    }
}

#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn rgsafemath_temple_negative_mode_cert(
    m: *const f64,
    x: *const f64,
    h_act: *const f64,
    h_err: *const f64,
    n: usize,
    out_lo: *mut f64,
    out_hi: *mut f64,
    out_mu: *mut f64,
) -> i32 {
    if check_write(out_lo, 1).is_err()
        || check_write(out_hi, 1).is_err()
        || check_write(out_mu, 1).is_err()
    {
        return RGSAFEMATH_ERR_INVALID_ARG;
    }
    let (Ok(sm), Ok(sx), Ok(sh), Ok(she)) = (
        unsafe { read_slice(m, n) },
        unsafe { read_slice(x, n) },
        unsafe { read_slice(h_act, n) },
        unsafe { read_slice(h_err, n) },
    ) else {
        return RGSAFEMATH_ERR_INVALID_ARG;
    };
    match temple_negative_mode_cert(sm, sx, sh, she) {
        Ok(cert) => {
            unsafe {
                out_lo.write(cert.lo);
                out_hi.write(cert.hi);
                out_mu.write(cert.mu);
            }
            RGSAFEMATH_OK
        }
        Err(rgsafemath_core::LiftedLogdetError::Shape) => RGSAFEMATH_ERR_SHAPE,
        Err(rgsafemath_core::LiftedLogdetError::NotCertified) => RGSAFEMATH_ERR_PIVOT,
        Err(rgsafemath_core::LiftedLogdetError::Overflow) => RGSAFEMATH_ERR_RANGE,
        Err(_) => RGSAFEMATH_ERR_INVALID_ARG,
    }
}

// ---------------------------------------------------------------------------
// 10. Certified reversible network capacity (rgflux)
// ---------------------------------------------------------------------------

#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn rgsafemath_capacity_solve_pcg(
    n: usize,
    m: usize,
    u: *const u32,
    v: *const u32,
    c: *const f64,
    boundary: *const i8,
    h: *mut f64,
    rel_tol: f64,
    max_iters: usize,
    check_period: usize,
    precond: u32,
    out_lo: *mut f64,
    out_hi: *mut f64,
    out_iters: *mut usize,
    out_checks: *mut usize,
    out_certified: *mut i32,
) -> i32 {
    let preconditioner = match precond {
        0 => PcgPreconditioner::SpanningTree,
        1 => PcgPreconditioner::Jacobi,
        _ => return RGSAFEMATH_ERR_INVALID_ARG,
    };
    if check_write(out_lo, 1).is_err() || check_write(out_hi, 1).is_err() {
        return RGSAFEMATH_ERR_INVALID_ARG;
    }
    let (Ok(su), Ok(sv), Ok(sc), Ok(sb), Ok(sh)) = (
        unsafe { read_slice(u, m) },
        unsafe { read_slice(v, m) },
        unsafe { read_slice(c, m) },
        unsafe { read_slice(boundary, n) },
        unsafe { write_slice(h, n) },
    ) else {
        return RGSAFEMATH_ERR_INVALID_ARG;
    };
    let uu: Vec<usize> = su.iter().map(|&idx| idx as usize).collect();
    let vv: Vec<usize> = sv.iter().map(|&idx| idx as usize).collect();
    let forest = match shortest_resistance_forest(n, &uu, &vv, sc, sb) {
        Ok(f) => f,
        Err(rgsafemath_core::NetworkCapacityError::InvalidGraph) => return RGSAFEMATH_ERR_SHAPE,
        Err(rgsafemath_core::NetworkCapacityError::InvalidForest) => return RGSAFEMATH_ERR_PIVOT,
        Err(_) => return RGSAFEMATH_ERR_INVALID_ARG,
    };
    let cfg = PcgConfig {
        rel_tol,
        max_iters,
        check_period,
        preconditioner,
    };
    match solve_capacity_pcg(n, &uu, &vv, sc, sb, &forest, sh, cfg) {
        Ok(res) => {
            unsafe {
                out_lo.write(res.bracket.interval.lo);
                out_hi.write(res.bracket.interval.hi);
            }
            if !out_iters.is_null() && check_write(out_iters, 1).is_ok() {
                unsafe { out_iters.write(res.iterations) };
            }
            if !out_checks.is_null() && check_write(out_checks, 1).is_ok() {
                unsafe { out_checks.write(res.checks) };
            }
            if !out_certified.is_null() && check_write(out_certified, 1).is_ok() {
                unsafe { out_certified.write(i32::from(res.certified)) };
            }
            RGSAFEMATH_OK
        }
        Err(rgsafemath_core::NetworkCapacityError::InvalidGraph) => RGSAFEMATH_ERR_SHAPE,
        Err(rgsafemath_core::NetworkCapacityError::InvalidForest) => RGSAFEMATH_ERR_PIVOT,
        Err(rgsafemath_core::NetworkCapacityError::ArithmeticBound) => RGSAFEMATH_ERR_RANGE,
        Err(_) => RGSAFEMATH_ERR_INVALID_ARG,
    }
}

/// Minimum-degree star-mesh elimination capacity certificate.
///
/// `mode`:
/// - `0`: outward binary64 interval elimination
/// - `1`: outward binary128 interval elimination
/// - `2`: output-relative Rayleigh ledger (binary64)
/// - `3`: output-relative Rayleigh ledger (binary128)
/// - `4`: mixed-precision Rayleigh ledger (binary64 graph + binary128 pivot sums)
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn rgsafemath_star_mesh_capacity(
    n: usize,
    m: usize,
    u: *const u32,
    v: *const u32,
    c: *const f64,
    boundary: *const i8,
    mode: u32,
    out_lo: *mut f64,
    out_hi: *mut f64,
    out_fill: *mut u64,
    out_narrow_work: *mut u64,
    out_wide_work: *mut u64,
) -> i32 {
    if check_write(out_lo, 1).is_err() || check_write(out_hi, 1).is_err() {
        return RGSAFEMATH_ERR_INVALID_ARG;
    }
    let (Ok(su), Ok(sv), Ok(sc), Ok(sb)) = (
        unsafe { read_slice(u, m) },
        unsafe { read_slice(v, m) },
        unsafe { read_slice(c, m) },
        unsafe { read_slice(boundary, n) },
    ) else {
        return RGSAFEMATH_ERR_INVALID_ARG;
    };
    let uu: Vec<usize> = su.iter().map(|&idx| idx as usize).collect();
    let vv: Vec<usize> = sv.iter().map(|&idx| idx as usize).collect();
    let res = match mode {
        0 => star_mesh_capacity_interval_f64(n, &uu, &vv, sc, sb),
        1 => star_mesh_capacity_interval_f128(n, &uu, &vv, sc, sb),
        2 => star_mesh_capacity_ledger_f64(n, &uu, &vv, sc, sb),
        3 => star_mesh_capacity_ledger_f128(n, &uu, &vv, sc, sb),
        4 => star_mesh_capacity_ledger_mixed(n, &uu, &vv, sc, sb),
        _ => return RGSAFEMATH_ERR_INVALID_ARG,
    };
    match res {
        Ok(sm) => {
            unsafe {
                out_lo.write(sm.interval.lo);
                out_hi.write(sm.interval.hi);
            }
            if !out_fill.is_null() && check_write(out_fill, 1).is_ok() {
                unsafe { out_fill.write(sm.fill_updates) };
            }
            if !out_narrow_work.is_null() && check_write(out_narrow_work, 1).is_ok() {
                unsafe { out_narrow_work.write(sm.narrow_work) };
            }
            if !out_wide_work.is_null() && check_write(out_wide_work, 1).is_ok() {
                unsafe { out_wide_work.write(sm.wide_work) };
            }
            RGSAFEMATH_OK
        }
        Err(rgsafemath_core::NetworkCapacityError::InvalidGraph) => RGSAFEMATH_ERR_SHAPE,
        Err(rgsafemath_core::NetworkCapacityError::InvalidForest) => RGSAFEMATH_ERR_PIVOT,
        Err(rgsafemath_core::NetworkCapacityError::ArithmeticBound) => RGSAFEMATH_ERR_RANGE,
        Err(_) => RGSAFEMATH_ERR_INVALID_ARG,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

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

        // Star-mesh & PCG capacity on 3-node series path (exact C = 0.5).
        let u = [0u32, 1];
        let v = [1u32, 2];
        let c = [1.0, 1.0];
        let bnd = [0i8, -1, 1];
        let mut h_pot = [0.0, 0.2, 1.0];
        let mut iters = 0usize;
        let mut checks = 0usize;
        let mut cert = 0i32;
        assert_eq!(
            unsafe {
                rgsafemath_capacity_solve_pcg(
                    3,
                    2,
                    u.as_ptr(),
                    v.as_ptr(),
                    c.as_ptr(),
                    bnd.as_ptr(),
                    h_pot.as_mut_ptr(),
                    1e-12,
                    50,
                    0,
                    1,
                    &mut lo,
                    &mut hi,
                    &mut iters,
                    &mut checks,
                    &mut cert,
                )
            },
            RGSAFEMATH_OK
        );
        assert_eq!(cert, 1);
        assert!(lo <= 0.5 && 0.5 <= hi);

        let mut fill = 0u64;
        assert_eq!(
            unsafe {
                rgsafemath_star_mesh_capacity(
                    3,
                    2,
                    u.as_ptr(),
                    v.as_ptr(),
                    c.as_ptr(),
                    bnd.as_ptr(),
                    4,
                    &mut lo,
                    &mut hi,
                    &mut fill,
                    core::ptr::null_mut(),
                    core::ptr::null_mut(),
                )
            },
            RGSAFEMATH_OK
        );
        assert!(lo <= 0.5 && 0.5 <= hi);
    }
}
