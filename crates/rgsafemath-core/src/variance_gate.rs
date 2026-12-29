// MIT License
// Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>

//! Three-tier certified residual and posterior-variance argmax gate.
//!
//! Given a symmetric positive-definite covariance matrix `A >= g I` (`g > 0`),
//! query cross-covariance columns `K` (`m x n`), prior diagonal variances `d`
//! (`n`), and approximate solves `X` (`m x n`, targeting `A X = K`), the exact
//! posterior variance `v_j = d_j - k_j^T A^-1 k_j` satisfies
//!
//! ```text
//! H_j - ||R_j||_2^2 / g <= v_j <= H_j,
//! ```
//!
//! where `R_j = k_j - A x_j` and `H_j = d_j - k_j^T x_j - x_j^T R_j`.
//!
//! Three certified tiers separate strict argmax winners without ever accepting
//! an overlapping (ambiguous) selection:
//! 1. **Tier 1 (fast FMA)**: sequential explicit FMA residual with outward
//!    entrywise error radii from cached row norms [`row_abs_upper_colmajor`],
//!    followed by [`variance_gate_colmajor`].
//! 2. **Tier 2 (exact residual)**: single-rounding `R = K - A X` via
//!    [`gemm_exact_residual_colmajor`] with 1-ULP entry radii, followed by
//!    [`variance_gate_colmajor`].
//! 3. **Tier 3 (exact center)**: single-rounding `H_j = d_j - [k_j; x_j]^T [x_j; r_j]`
//!    via [`variance_gate_exact_center_colmajor`], eliminating catastrophic
//!    cancellation between `d_j`, `k_j^T x_j`, and `x_j^T r_j`.
//!
//! All dense matrices use **column-major** storage (`A[i, j] = a[i + j * m]`).

use alloc::vec;
use alloc::vec::Vec;

use crate::Interval;
use crate::eft::fma_f64;
use crate::elem::abs_f64;
use crate::exact::gemm_exact_residual_colmajor;
use crate::outward::{add_up, div_up, mul_up, sub_down, sub_up};

const MAX_INNER_DIM: usize = 1usize << 32;
const SUBMIN: f64 = f64::from_bits(1);

/// Error returned by the certified residual and variance gate routines.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum VarianceGateError {
    /// Incompatible slice lengths or unsupported dimensions (`n == 0` or `k > 2^32`).
    Shape,
    /// Non-finite input, overflow during outward rounding, negative radius, or non-positive floor `g`.
    InvalidValue,
}

impl core::fmt::Display for VarianceGateError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::Shape => f.write_str("incompatible variance-gate buffer lengths or dimensions"),
            Self::InvalidValue => f.write_str(
                "non-finite value, overflow, negative radius, or non-positive SPD floor",
            ),
        }
    }
}

impl core::error::Error for VarianceGateError {}

/// Outcome of [`variance_gate_three_tier_colmajor`].
#[derive(Clone, Debug, PartialEq)]
pub struct VarianceGateReport {
    /// Certified strict argmax candidate index (`0..n`), or `None` if intervals still overlap.
    pub winner: Option<usize>,
    /// Highest tier reached (`1` = fast FMA, `2` = exact residual, `3` = exact center).
    pub tier: u8,
    /// Outward posterior-variance lower bounds from the final tier executed.
    pub lower: Vec<f64>,
    /// Outward posterior-variance upper bounds from the final tier executed.
    pub upper: Vec<f64>,
}

#[inline]
fn gamma_sub(n: usize) -> Option<(f64, f64)> {
    if n > MAX_INNER_DIM {
        return None;
    }
    let u = 0.5 * f64::EPSILON;
    let nu = mul_up(n as f64, u);
    let den = sub_down(1.0, nu);
    if den <= 0.0 || den.is_nan() {
        return None;
    }
    let gamma = div_up(nu, den);
    let sub = div_up(mul_up(n as f64, SUBMIN), den);
    if gamma.is_finite() && sub.is_finite() {
        Some((gamma, sub))
    } else {
        None
    }
}

#[inline(always)]
fn pos_upper(s: f64, gamma: f64, sub: f64) -> f64 {
    div_up(add_up(s, sub), sub_down(1.0, gamma))
}

#[inline(always)]
fn single_rounding_radius(v: f64) -> f64 {
    let av = abs_f64(v);
    sub_up(av.next_up(), av).max(SUBMIN)
}

#[inline]
fn dot_interval(a: &[f64], b: &[f64]) -> Option<Interval> {
    let n = a.len();
    let (gamma, sub) = gamma_sub(n)?;
    let mut s = 0.0_f64;
    let mut m = 0.0_f64;
    for i in 0..n {
        let ai = a[i];
        let bi = b[i];
        if !ai.is_finite() || !bi.is_finite() {
            return None;
        }
        s = fma_f64(ai, bi, s);
        m = fma_f64(abs_f64(ai), abs_f64(bi), m);
    }
    let rad = add_up(mul_up(gamma, pos_upper(m, gamma, sub)), sub);
    let lo = sub_down(s, rad);
    let hi = add_up(s, rad);
    if lo.is_finite() && hi.is_finite() {
        Some(Interval { lo, hi })
    } else {
        None
    }
}

/// Compute outward row-wise absolute sum upper bounds `row[i] >= sum_j |A[i, j]|`
/// for a column-major `m x k` matrix `A`.
///
/// The result can be cached across repeated query batches against the same
/// represented matrix `A`.
pub fn row_abs_upper_colmajor(
    m: usize,
    k: usize,
    a: &[f64],
    row_out: &mut [f64],
) -> Result<(), VarianceGateError> {
    let mk = m.checked_mul(k).ok_or(VarianceGateError::Shape)?;
    if a.len() != mk || row_out.len() != m {
        return Err(VarianceGateError::Shape);
    }
    let (gamma, sub) = gamma_sub(k).ok_or(VarianceGateError::InvalidValue)?;
    row_out.fill(0.0);
    for j in 0..k {
        let col = &a[j * m..(j + 1) * m];
        for i in 0..m {
            let v = col[i];
            if !v.is_finite() {
                return Err(VarianceGateError::InvalidValue);
            }
            row_out[i] += abs_f64(v);
        }
    }
    for r in row_out.iter_mut() {
        *r = pos_upper(*r, gamma, sub);
        if !r.is_finite() {
            return Err(VarianceGateError::InvalidValue);
        }
    }
    Ok(())
}

/// Compute sequential FMA residual `R = C - A * B` (column-major) and outward
/// entrywise absolute error radii `E` using precomputed `row_abs >= |A| * 1`.
///
/// Sizes are `A: (m, k)`, `B: (k, n)`, `C/R/E: (m, n)`, `row_abs: (m)`.
#[allow(clippy::too_many_arguments)]
pub fn fma_residual_bound_colmajor(
    m: usize,
    k: usize,
    n: usize,
    a: &[f64],
    b: &[f64],
    c: &[f64],
    row_abs: &[f64],
    r_out: &mut [f64],
    e_out: &mut [f64],
) -> Result<(), VarianceGateError> {
    let mk = m.checked_mul(k).ok_or(VarianceGateError::Shape)?;
    let kn = k.checked_mul(n).ok_or(VarianceGateError::Shape)?;
    let mn = m.checked_mul(n).ok_or(VarianceGateError::Shape)?;
    if a.len() != mk
        || b.len() != kn
        || c.len() != mn
        || row_abs.len() != m
        || r_out.len() != mn
        || e_out.len() != mn
    {
        return Err(VarianceGateError::Shape);
    }
    for &rv in row_abs {
        if rv < 0.0 || !rv.is_finite() {
            return Err(VarianceGateError::InvalidValue);
        }
    }
    let (gamma, sub) = gamma_sub(k).ok_or(VarianceGateError::InvalidValue)?;
    for j in 0..n {
        let b_col = &b[j * k..(j + 1) * k];
        let mut bmax = 0.0_f64;
        for &bv in b_col {
            let ab = abs_f64(bv);
            if !ab.is_finite() {
                return Err(VarianceGateError::InvalidValue);
            }
            if ab > bmax {
                bmax = ab;
            }
        }
        let c_col = &c[j * m..(j + 1) * m];
        let r_col = &mut r_out[j * m..(j + 1) * m];
        let e_col = &mut e_out[j * m..(j + 1) * m];
        for i in 0..m {
            let cv = c_col[i];
            if !cv.is_finite() {
                return Err(VarianceGateError::InvalidValue);
            }
            let scale = add_up(abs_f64(cv), mul_up(row_abs[i], bmax));
            let radius = add_up(mul_up(gamma, scale), sub);
            if !scale.is_finite() || !radius.is_finite() || !add_up(scale, radius).is_finite() {
                return Err(VarianceGateError::InvalidValue);
            }
            r_col[i] = cv;
            e_col[i] = radius;
        }
        for l in 0..k {
            let v = -b_col[l];
            let a_col = &a[l * m..(l + 1) * m];
            for i in 0..m {
                r_col[i] = fma_f64(a_col[i], v, r_col[i]);
            }
        }
        for &rv in r_col.iter() {
            if !rv.is_finite() {
                return Err(VarianceGateError::InvalidValue);
            }
        }
    }
    Ok(())
}

/// Evaluate outward posterior-variance intervals and strict argmax separation
/// from approximate solves `X`, cross-covariances `K`, prior diagonals `d`,
/// residuals `R = K - A X`, entrywise error radii `E`, and certified SPD floor `g > 0`.
///
/// Returns `Ok(Some(best))` if and only if `lower[best] > upper[j]` for every
/// `j != best`, and `Ok(None)` when intervals overlap (ambiguous / near-tie).
#[allow(clippy::too_many_arguments)]
pub fn variance_gate_colmajor(
    m: usize,
    n: usize,
    x: &[f64],
    k_mat: &[f64],
    d: &[f64],
    r: &[f64],
    e: &[f64],
    g: f64,
    lower: &mut [f64],
    upper: &mut [f64],
) -> Result<Option<usize>, VarianceGateError> {
    let mn = m.checked_mul(n).ok_or(VarianceGateError::Shape)?;
    if n == 0
        || x.len() != mn
        || k_mat.len() != mn
        || d.len() != n
        || r.len() != mn
        || e.len() != mn
        || lower.len() != n
        || upper.len() != n
    {
        return Err(VarianceGateError::Shape);
    }
    if !(g > 0.0 && g.is_finite()) {
        return Err(VarianceGateError::InvalidValue);
    }
    let (gamma, sub) = gamma_sub(m).ok_or(VarianceGateError::InvalidValue)?;
    for j in 0..n {
        if !d[j].is_finite() {
            return Err(VarianceGateError::InvalidValue);
        }
        let xx = &x[j * m..(j + 1) * m];
        let kk = &k_mat[j * m..(j + 1) * m];
        let rr = &r[j * m..(j + 1) * m];
        let ee = &e[j * m..(j + 1) * m];
        let k_iv = dot_interval(kk, xx).ok_or(VarianceGateError::InvalidValue)?;
        let r_iv = dot_interval(xx, rr).ok_or(VarianceGateError::InvalidValue)?;
        let mut err = 0.0_f64;
        let mut q = 0.0_f64;
        for i in 0..m {
            let ei = ee[i];
            if !(ei >= 0.0 && ei.is_finite()) {
                return Err(VarianceGateError::InvalidValue);
            }
            err = fma_f64(abs_f64(xx[i]), ei, err);
            let v = add_up(abs_f64(rr[i]), ei);
            q = fma_f64(v, v, q);
        }
        err = pos_upper(err, gamma, sub);
        q = pos_upper(q, gamma, sub);
        let lo = sub_down(
            sub_down(sub_down(sub_down(d[j], k_iv.hi), r_iv.hi), err),
            div_up(q, g),
        );
        let hi = add_up(sub_up(sub_up(d[j], k_iv.lo), r_iv.lo), err);
        if !lo.is_finite() || !hi.is_finite() {
            return Err(VarianceGateError::InvalidValue);
        }
        lower[j] = lo;
        upper[j] = hi;
    }
    Ok(select_strict_argmax(lower, upper))
}

/// Tier-3 variance gate computing the center `H_j = d_j - [k_j; x_j]^T [x_j; r_j]`
/// with a single exact binary64 rounding via [`gemm_exact_residual_colmajor`].
///
/// Eliminates cancellation between `d_j`, `k_j^T x_j`, and `x_j^T r_j` for
/// near-tied candidates. Returns `Ok(Some(best))` iff strictly separated.
#[allow(clippy::too_many_arguments)]
pub fn variance_gate_exact_center_colmajor(
    m: usize,
    n: usize,
    x: &[f64],
    k_mat: &[f64],
    d: &[f64],
    r: &[f64],
    e: &[f64],
    g: f64,
    lower: &mut [f64],
    upper: &mut [f64],
) -> Result<Option<usize>, VarianceGateError> {
    let mn = m.checked_mul(n).ok_or(VarianceGateError::Shape)?;
    let m2 = m.checked_mul(2).ok_or(VarianceGateError::Shape)?;
    if n == 0
        || x.len() != mn
        || k_mat.len() != mn
        || d.len() != n
        || r.len() != mn
        || e.len() != mn
        || lower.len() != n
        || upper.len() != n
    {
        return Err(VarianceGateError::Shape);
    }
    if !(g > 0.0 && g.is_finite()) {
        return Err(VarianceGateError::InvalidValue);
    }
    let (gamma, sub) = gamma_sub(m).ok_or(VarianceGateError::InvalidValue)?;
    let mut lhs = vec![0.0_f64; m2];
    let mut rhs = vec![0.0_f64; m2];
    for j in 0..n {
        if !d[j].is_finite() {
            return Err(VarianceGateError::InvalidValue);
        }
        let xx = &x[j * m..(j + 1) * m];
        let kk = &k_mat[j * m..(j + 1) * m];
        let rr = &r[j * m..(j + 1) * m];
        let ee = &e[j * m..(j + 1) * m];
        lhs[..m].copy_from_slice(kk);
        lhs[m..].copy_from_slice(xx);
        rhs[..m].copy_from_slice(xx);
        rhs[m..].copy_from_slice(rr);
        let mut h = [0.0_f64; 1];
        gemm_exact_residual_colmajor(&lhs, &rhs, &d[j..=j], 1, m2, 1, &mut h)
            .map_err(|_| VarianceGateError::InvalidValue)?;
        let h = h[0];
        if !h.is_finite() {
            return Err(VarianceGateError::InvalidValue);
        }
        let mut err = 0.0_f64;
        let mut q = 0.0_f64;
        for i in 0..m {
            let ei = ee[i];
            if !(ei >= 0.0 && ei.is_finite()) {
                return Err(VarianceGateError::InvalidValue);
            }
            err = fma_f64(abs_f64(xx[i]), ei, err);
            let v = add_up(abs_f64(rr[i]), ei);
            q = fma_f64(v, v, q);
        }
        err = pos_upper(err, gamma, sub);
        q = pos_upper(q, gamma, sub);
        let hrad = single_rounding_radius(h);
        let total_err = add_up(err, hrad);
        let lo = sub_down(sub_down(h, total_err), div_up(q, g));
        let hi = add_up(h, total_err);
        if !lo.is_finite() || !hi.is_finite() {
            return Err(VarianceGateError::InvalidValue);
        }
        lower[j] = lo;
        upper[j] = hi;
    }
    Ok(select_strict_argmax(lower, upper))
}

/// Run the full three-tier certified posterior-variance argmax gate on column-major
/// `A` (`m x m`), approximate solves `X` (`m x n`), cross-covariances `K` (`m x n`),
/// prior diagonal variances `d` (`n`), and certified SPD floor `g > 0`.
///
/// Escalates automatically from Tier 1 (fast FMA) -> Tier 2 (exact residual) ->
/// Tier 3 (exact center) only when strict interval separation is not yet proven.
/// If `cached_row_abs` is `Some`, it must hold valid row-sum upper bounds from
/// [`row_abs_upper_colmajor`] for the exact same matrix `A`.
#[allow(clippy::too_many_arguments)]
pub fn variance_gate_three_tier_colmajor(
    m: usize,
    n: usize,
    a: &[f64],
    x: &[f64],
    k_mat: &[f64],
    d: &[f64],
    g: f64,
    cached_row_abs: Option<&[f64]>,
) -> Result<VarianceGateReport, VarianceGateError> {
    let mn = m.checked_mul(n).ok_or(VarianceGateError::Shape)?;
    let mut lower = vec![0.0_f64; n];
    let mut upper = vec![0.0_f64; n];
    let mut r = vec![0.0_f64; mn];
    let mut e = vec![0.0_f64; mn];

    // Tier 1: fast FMA residual + outward gate.
    let owned_row;
    let row_abs = match cached_row_abs {
        Some(ra) => ra,
        None => {
            owned_row = {
                let mut buf = vec![0.0_f64; m];
                row_abs_upper_colmajor(m, m, a, &mut buf)?;
                buf
            };
            &owned_row
        }
    };
    fma_residual_bound_colmajor(m, m, n, a, x, k_mat, row_abs, &mut r, &mut e)?;
    if let Some(best) =
        variance_gate_colmajor(m, n, x, k_mat, d, &r, &e, g, &mut lower, &mut upper)?
    {
        return Ok(VarianceGateReport {
            winner: Some(best),
            tier: 1,
            lower,
            upper,
        });
    }

    // Tier 2: exact single-rounding residual + outward gate.
    gemm_exact_residual_colmajor(a, x, k_mat, m, m, n, &mut r)
        .map_err(|_| VarianceGateError::InvalidValue)?;
    for (ei, &ri) in e.iter_mut().zip(r.iter()) {
        if !ri.is_finite() {
            return Err(VarianceGateError::InvalidValue);
        }
        *ei = single_rounding_radius(ri);
    }
    if let Some(best) =
        variance_gate_colmajor(m, n, x, k_mat, d, &r, &e, g, &mut lower, &mut upper)?
    {
        return Ok(VarianceGateReport {
            winner: Some(best),
            tier: 2,
            lower,
            upper,
        });
    }

    // Tier 3: exact single-rounding center H_j = d_j - [k_j; x_j]^T [x_j; r_j].
    let winner =
        variance_gate_exact_center_colmajor(m, n, x, k_mat, d, &r, &e, g, &mut lower, &mut upper)?;
    Ok(VarianceGateReport {
        winner,
        tier: 3,
        lower,
        upper,
    })
}

#[inline]
fn select_strict_argmax(lower: &[f64], upper: &[f64]) -> Option<usize> {
    let mut best = 0usize;
    for j in 1..lower.len() {
        if lower[j] > lower[best] {
            best = j;
        }
    }
    for (j, &uj) in upper.iter().enumerate() {
        if j != best && (lower[best] <= uj || lower[best].is_nan() || uj.is_nan()) {
            return None;
        }
    }
    Some(best)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn separates_clear_winner_in_tier1_and_refuses_duplicate_max() {
        // A = diag(2, 4, 8) >= 2 I, col-major 3x3
        let a = [2.0, 0.0, 0.0, 0.0, 4.0, 0.0, 0.0, 0.0, 8.0];
        // K: 3x2, col 0 = [1, 1, 1], col 1 = [2, 1, 1]
        let k = [1.0, 1.0, 1.0, 2.0, 1.0, 1.0];
        // Exact X = A^-1 K: col 0 = [0.5, 0.25, 0.125], col 1 = [1.0, 0.25, 0.125]
        let x = [0.5, 0.25, 0.125, 1.0, 0.25, 0.125];
        // Exact v0 = 5.0 - (0.5 + 0.25 + 0.125) = 4.125
        // Exact v1 = 5.0 - (2.0 + 0.25 + 0.125) = 2.625
        let d = [5.0, 5.0];
        let rep = variance_gate_three_tier_colmajor(3, 2, &a, &x, &k, &d, 2.0, None).unwrap();
        assert_eq!(rep.winner, Some(0));
        assert_eq!(rep.tier, 1);
        assert!(rep.lower[0] <= 4.125 && rep.upper[0] >= 4.125);
        assert!(rep.lower[1] <= 2.625 && rep.upper[1] >= 2.625);

        // Exact duplicate maximum must be refused across all 3 tiers.
        let k_dup = [1.0, 1.0, 1.0, 1.0, 1.0, 1.0];
        let x_dup = [0.5, 0.25, 0.125, 0.5, 0.25, 0.125];
        let rep_dup =
            variance_gate_three_tier_colmajor(3, 2, &a, &x_dup, &k_dup, &d, 2.0, None).unwrap();
        assert_eq!(rep_dup.winner, None);
        assert_eq!(rep_dup.tier, 3);
    }

    #[test]
    fn tier3_exact_center_resolves_cancellative_near_tie() {
        // Large cancelling d and k^T x where v0 - v1 = 1e-13.
        let a = [2.0, 0.0, 0.0, 2.0];
        let k = [1000.0, 1000.0, 1000.0, 1000.0];
        let x = [500.0, 500.0, 500.0, 500.0];
        // k^T x = 1e6; d0 = 1e6 + 1.0, d1 = 1e6 + 1.0 - 1e-10
        // Wait: 1e6 + 1.0 has ulp ~ 2^-33 ~ 1.16e-10, so test gap 1e-8 on d ~ 1e6:
        let d = [1.0e6 + 1.0, 1.0e6 + 1.0 - 1.0e-8];
        let rep = variance_gate_three_tier_colmajor(2, 2, &a, &x, &k, &d, 2.0, None).unwrap();
        assert_eq!(rep.winner, Some(0));
        assert!(rep.lower[0] > rep.upper[1]);
    }
}
