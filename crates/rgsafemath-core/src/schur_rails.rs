// MIT License
// Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>

//! Finite-error, signed Schur-complement rails and structured Loewner envelope.
//!
//! Consider a symmetric block matrix `K = [P B; B^T C]` with nonsingular `P`
//! (`p x p`, any inertia), `B` (`p x q`), and symmetric `C` (`q x q`), subject
//! to a structured symmetric perturbation box
//!
//! ```text
//! E(J) = [U; V^T] J [U; V^T]^T,   -I <= J <= I,
//! ```
//!
//! with `U` (`p x r`) and `V` (`r x q`). Let `X = P^-1 B`, `Y = P^-1 U`,
//! `D = U^T P^-1 U`, `Z = V - U^T X`, and `S = C - B^T P^-1 B`.
//! Whenever `||D||_2 < 1`, every perturbed pivot `P + U J U^T` is nonsingular
//! with unchanged inertia, and the exact Schur complement `S(J)` satisfies the
//! Loewner inequalities:
//!
//! ```text
//! S - Z^T (I - D)^-1 Z <= S(J) <= S + Z^T (I + D)^-1 Z
//! ```
//!
//! and the symmetric finite-error envelope `-H <= S(J) - Q_f <= +H`, where
//!
//! ```text
//! H = (G_f + rho I) / (1 - eta) + c0 I,
//! ```
//!
//! built from approximate solves `X`, `Y`, exact single-rounding residuals
//! `R = B - P X` and `T = U - P Y` via [`crate::exact::gemm_exact_residual`],
//! exact symmetric congruence `Q = sym(C - B^T X - X^T R)`, and a verified
//! lower bound `g <= min_i |lambda_i(P)|`.
//!
//! All matrices use **row-major** storage.

use alloc::vec;
use alloc::vec::Vec;

use crate::elem::abs_f64;
use crate::exact::gemm_exact_residual;
use crate::outward::{add_up, div_up, mul_up, sqrt_up, sub_down, sub_up};
use crate::siam::sqrt_f64;

const SUBMIN: f64 = f64::from_bits(1);

/// Error returned by [`schur_rails_certify`] and [`schur_rails_solve_and_certify`].
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SchurRailsError {
    /// Incompatible slice lengths or zero dimensions.
    Shape,
    /// Input matrix contains NaN/infinity, or `P`/`C` is not exact symmetric.
    InvalidInput,
    /// Could not verify a strictly positive spectral gap `g <= min |lambda(P)|`.
    NoVerifiedGap,
    /// Structured perturbation failed contraction (`eta >= 1` or non-finite).
    EtaNotContracting,
    /// Untrusted proposal linear solve failed (only from [`schur_rails_solve_and_certify`]).
    ProposalSolveFailed,
}

impl core::fmt::Display for SchurRailsError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::Shape => f.write_str("incompatible Schur-rails matrix dimensions"),
            Self::InvalidInput => {
                f.write_str("Schur-rails inputs must be finite with exact symmetric P and C")
            }
            Self::NoVerifiedGap => f.write_str("no verified positive spectral gap for pivot P"),
            Self::EtaNotContracting => {
                f.write_str("perturbation contraction parameter eta >= 1 (or non-finite)")
            }
            Self::ProposalSolveFailed => f.write_str("untrusted proposal solve for P failed"),
        }
    }
}

impl core::error::Error for SchurRailsError {}

/// Certified finite-error Schur-complement Loewner envelope around `center`.
///
/// For every symmetric `-I <= J <= I`, the exact perturbed Schur complement
/// `S(J)` satisfies `-H <= S(J) - center <= +H` in Loewner order, where
/// `H = (gram + rz * I) / (1 - eta) + c0 * I` evaluated in exact real arithmetic.
#[derive(Clone, Debug, PartialEq)]
pub struct SchurRailsCert {
    /// Retained block dimension `q`.
    pub q: usize,
    /// Verified spectral gap `g <= min_i |lambda_i(P)|`.
    pub gap: f64,
    /// Verified upper bound `eta >= ||U^T P^-1 U||_2` (strictly `< 1`).
    pub eta: f64,
    /// Verified upper bound on `||B - P X||_F`.
    pub residual_frob: f64,
    /// Additive diagonal center residual `c0 = ||R||_F^2 / g + q_err`.
    pub c0: f64,
    /// Additive diagonal Gram residual `rz = 2 ||Z_hat||_F e_Z + e_Z^2 + g_err`.
    pub rz: f64,
    /// Outward upper bound on `2 * tr(H)`.
    pub trace_width: f64,
    /// Exact-symmetric binary64 center matrix `Q_f` (`q x q`, row-major).
    pub center: Vec<f64>,
    /// Exact-symmetric binary64 correlated Gram factor `G_f` (`q x q`, row-major).
    pub gram: Vec<f64>,
}

impl SchurRailsCert {
    /// Materialize a conservative symmetric binary64 matrix `H_mat` (`q x q`)
    /// satisfying `H_mat >= H = (gram + rz * I) / (1 - eta) + c0 * I` in Loewner order.
    ///
    /// Adds the row-sum infinity-norm rounding residual of materializing `H`
    /// onto its diagonal so that `-H_mat <= S(J) - center <= +H_mat` holds even
    /// for the represented binary64 matrix `H_mat`.
    #[must_use]
    pub fn materialize_majorant(&self) -> Option<Vec<f64>> {
        let q = self.q;
        let denom_lo = sub_down(1.0, self.eta);
        if denom_lo <= 0.0 || denom_lo.is_nan() {
            return None;
        }
        let mut h = vec![0.0_f64; q * q];
        let mut row_err_max = 0.0_f64;
        for i in 0..q {
            let mut row_err = 0.0_f64;
            for j in 0..q {
                let gij = self.gram[i * q + j];
                let num_lo = gij;
                // Exact target value is (gij + (i==j ? rz : 0)) / (1 - eta) + (i==j ? c0 : 0).
                // Bound entrywise difference between rounded h[i, j] and true H[i, j].
                let (val, e_ij) = if i == j {
                    let num_hi = add_up(num_lo, self.rz);
                    let div_hi = div_up(num_hi, denom_lo);
                    let v = add_up(div_hi, self.c0);
                    // Diagonal is already rounded UP, so h[i,i] >= H[i,i]; zero downward deficit.
                    (v, 0.0)
                } else {
                    let v = gij / denom_lo;
                    let lo = if gij >= 0.0 {
                        gij / denom_lo
                    } else {
                        div_up(gij, denom_lo)
                    };
                    let hi = if gij >= 0.0 {
                        div_up(gij, denom_lo)
                    } else {
                        gij / denom_lo
                    };
                    let d1 = sub_up(abs_f64(v), abs_f64(lo)).max(sub_up(abs_f64(lo), abs_f64(v)));
                    let d2 = sub_up(abs_f64(hi), abs_f64(v)).max(sub_up(abs_f64(v), abs_f64(hi)));
                    let err = add_up(d1.max(d2), single_rounding_radius(v));
                    (v, err)
                };
                if !val.is_finite() || !e_ij.is_finite() {
                    return None;
                }
                h[i * q + j] = val;
                row_err = add_up(row_err, e_ij);
            }
            if row_err > row_err_max {
                row_err_max = row_err;
            }
        }
        // Symmetrize off-diagonal entries identically and bump diagonal by row_err_max.
        for i in 0..q {
            h[i * q + i] = add_up(h[i * q + i], row_err_max);
            if !h[i * q + i].is_finite() {
                return None;
            }
            for j in (i + 1)..q {
                let v = h[i * q + j];
                h[j * q + i] = v;
            }
        }
        Some(h)
    }
}

#[inline(always)]
fn single_rounding_radius(v: f64) -> f64 {
    let av = abs_f64(v);
    mul_up(0.5, sub_up(av.next_up(), av)).max(SUBMIN)
}

fn check_exact_symmetric(n: usize, a: &[f64]) -> bool {
    for i in 0..n {
        if !a[i * n + i].is_finite() {
            return false;
        }
        for j in (i + 1)..n {
            let aij = a[i * n + j];
            let aji = a[j * n + i];
            if !aij.is_finite() || aij.to_bits() != aji.to_bits() {
                return false;
            }
        }
    }
    true
}

fn verified_gershgorin_or_diag_gap(p: usize, mat: &[f64]) -> Option<f64> {
    let mut g = f64::INFINITY;
    let mut is_diag = true;
    for i in 0..p {
        let mut off = 0.0_f64;
        for j in 0..p {
            if i != j {
                let v = abs_f64(mat[i * p + j]);
                if v != 0.0 {
                    is_diag = false;
                }
                off = add_up(off, v);
            }
        }
        let row_floor = sub_down(mat[i * p + i], off);
        if row_floor < g {
            g = row_floor;
        }
    }
    if g > 0.0 && g.is_finite() {
        return Some(g);
    }
    if is_diag {
        let mut min_abs = f64::INFINITY;
        for i in 0..p {
            let v = abs_f64(mat[i * p + i]);
            if v < min_abs {
                min_abs = v;
            }
        }
        if min_abs > 0.0 && min_abs.is_finite() {
            return Some(min_abs);
        }
    }
    None
}

fn frob_upper_exact(a: &[f64]) -> Option<f64> {
    let mut s = 0.0_f64;
    for &v in a {
        if !v.is_finite() {
            return None;
        }
        let av = abs_f64(v);
        s = add_up(s, mul_up(av, av));
    }
    let r = sqrt_up(s);
    if r.is_finite() { Some(r) } else { None }
}

fn frob_upper_with_err(a: &[f64], err: &[f64]) -> Option<f64> {
    let mut s = 0.0_f64;
    for (&v, &e) in a.iter().zip(err.iter()) {
        if !v.is_finite() || !e.is_finite() {
            return None;
        }
        let hi = add_up(abs_f64(v), e);
        s = add_up(s, mul_up(hi, hi));
    }
    let r = sqrt_up(s);
    if r.is_finite() { Some(r) } else { None }
}

fn transpose_rm(m: usize, n: usize, a: &[f64]) -> Vec<f64> {
    let mut out = vec![0.0_f64; m * n];
    for i in 0..m {
        for j in 0..n {
            out[j * m + i] = a[i * n + j];
        }
    }
    out
}

/// Certify the finite-error structured Schur-complement envelope for
/// `K = [P B; B^T C]` under perturbation `E(J) = [U; V^T] J [U; V^T]^T` (`-I <= J <= I`),
/// given approximate solves `X ≈ P^-1 B` and `Y ≈ P^-1 U`.
///
/// Row-major matrix shapes:
/// - `p_mat`: `p x p` (exact symmetric)
/// - `b`: `p x q`
/// - `c`: `q x q` (exact symmetric)
/// - `u`: `p x r`
/// - `v`: `r x q`
/// - `x`: `p x q` (approximate `P^-1 B`, untrusted)
/// - `y`: `p x r` (approximate `P^-1 U`, untrusted)
///
/// If `verified_gap` is `None`, computes a represented Gershgorin SPD lower bound
/// (or exact signed-diagonal gap when `P` is diagonal). For general indefinite
/// non-diagonal `P`, pass an externally verified positive lower bound `g <= min |lambda(P)|`.
#[allow(clippy::too_many_arguments)]
pub fn schur_rails_certify(
    p: usize,
    q: usize,
    r: usize,
    p_mat: &[f64],
    b: &[f64],
    c: &[f64],
    u: &[f64],
    v: &[f64],
    x: &[f64],
    y: &[f64],
    verified_gap: Option<f64>,
) -> Result<SchurRailsCert, SchurRailsError> {
    if p == 0 || q == 0 || r == 0 {
        return Err(SchurRailsError::Shape);
    }
    if p_mat.len() != p.checked_mul(p).ok_or(SchurRailsError::Shape)?
        || b.len() != p.checked_mul(q).ok_or(SchurRailsError::Shape)?
        || c.len() != q.checked_mul(q).ok_or(SchurRailsError::Shape)?
        || u.len() != p.checked_mul(r).ok_or(SchurRailsError::Shape)?
        || v.len() != r.checked_mul(q).ok_or(SchurRailsError::Shape)?
        || x.len() != p * q
        || y.len() != p * r
    {
        return Err(SchurRailsError::Shape);
    }
    if !check_exact_symmetric(p, p_mat) || !check_exact_symmetric(q, c) {
        return Err(SchurRailsError::InvalidInput);
    }
    if !b.iter().all(|w| w.is_finite())
        || !u.iter().all(|w| w.is_finite())
        || !v.iter().all(|w| w.is_finite())
        || !x.iter().all(|w| w.is_finite())
        || !y.iter().all(|w| w.is_finite())
    {
        return Err(SchurRailsError::InvalidInput);
    }

    let g = match verified_gap {
        Some(gv) if gv > 0.0 && gv.is_finite() => gv,
        Some(_) => return Err(SchurRailsError::NoVerifiedGap),
        None => verified_gershgorin_or_diag_gap(p, p_mat).ok_or(SchurRailsError::NoVerifiedGap)?,
    };

    // 1. Exact single-rounding residuals R_X = B - P X and R_Y = U - P Y.
    let mut rx = vec![0.0_f64; p * q];
    let mut ry = vec![0.0_f64; p * r];
    gemm_exact_residual(p_mat, x, b, p, p, q, &mut rx)
        .map_err(|_| SchurRailsError::InvalidInput)?;
    gemm_exact_residual(p_mat, y, u, p, p, r, &mut ry)
        .map_err(|_| SchurRailsError::InvalidInput)?;
    let err_rx: Vec<f64> = rx.iter().map(|&w| single_rounding_radius(w)).collect();
    let err_ry: Vec<f64> = ry.iter().map(|&w| single_rounding_radius(w)).collect();

    let u_frob = frob_upper_exact(u).ok_or(SchurRailsError::InvalidInput)?;
    let rx_frob = frob_upper_with_err(&rx, &err_rx).ok_or(SchurRailsError::InvalidInput)?;
    let ry_frob = frob_upper_with_err(&ry, &err_ry).ok_or(SchurRailsError::InvalidInput)?;

    // 2. D_hat = sym(U^T Y), eta = ||D_hat||_inf + ||U||_F ||R_Y||_F / g.
    let mut neg_ut = transpose_rm(p, r, u);
    for w in &mut neg_ut {
        *w = -*w;
    }
    let zeros_rr = vec![0.0_f64; r * r];
    let mut dh_raw = vec![0.0_f64; r * r];
    gemm_exact_residual(&neg_ut, y, &zeros_rr, r, p, r, &mut dh_raw)
        .map_err(|_| SchurRailsError::InvalidInput)?;
    let mut dh_inf = 0.0_f64;
    for i in 0..r {
        let mut row_sum = 0.0_f64;
        for j in 0..r {
            let a = dh_raw[i * r + j];
            let b_ij = dh_raw[j * r + i];
            if !a.is_finite() || !b_ij.is_finite() {
                return Err(SchurRailsError::EtaNotContracting);
            }
            let s = a + b_ij;
            let sym_abs = add_up(
                mul_up(0.5, add_up(abs_f64(s), single_rounding_radius(s))),
                mul_up(
                    0.5,
                    add_up(single_rounding_radius(a), single_rounding_radius(b_ij)),
                ),
            );
            row_sum = add_up(row_sum, sym_abs);
        }
        if row_sum > dh_inf {
            dh_inf = row_sum;
        }
    }
    let e_d = div_up(mul_up(u_frob, ry_frob), g);
    let eta = add_up(dh_inf, e_d);
    if !(eta < 1.0 && eta.is_finite()) {
        return Err(SchurRailsError::EtaNotContracting);
    }

    // 3. Center congruence Q = sym(C - B^T X - X^T R_X) via single stacked residual:
    //    Q_raw = C - [B^T, X^T] * [X; rx].
    let mut m_left = vec![0.0_f64; q * 2 * p];
    let mut m_right = vec![0.0_f64; 2 * p * q];
    for i in 0..q {
        for k in 0..p {
            m_left[i * (2 * p) + k] = b[k * q + i];
            m_left[i * (2 * p) + p + k] = x[k * q + i];
        }
    }
    for k in 0..p {
        for j in 0..q {
            m_right[k * q + j] = x[k * q + j];
            m_right[(p + k) * q + j] = rx[k * q + j];
        }
    }
    let mut q_raw = vec![0.0_f64; q * q];
    gemm_exact_residual(&m_left, &m_right, c, q, 2 * p, q, &mut q_raw)
        .map_err(|_| SchurRailsError::InvalidInput)?;

    let mut qf = vec![0.0_f64; q * q];
    let mut qerr = 0.0_f64;
    for i in 0..q {
        let mut row_err = 0.0_f64;
        for j in 0..q {
            // Propagation of delta_rx into -X^T delta_rx at (i, j) and (j, i).
            let mut ex_ij = 0.0_f64;
            let mut ex_ji = 0.0_f64;
            for k in 0..p {
                ex_ij = add_up(ex_ij, mul_up(abs_f64(x[k * q + i]), err_rx[k * q + j]));
                ex_ji = add_up(ex_ji, mul_up(abs_f64(x[k * q + j]), err_rx[k * q + i]));
            }
            let ex_sym = mul_up(0.5, add_up(ex_ij, ex_ji));
            let (val, e_round) = if i == j {
                let raw = q_raw[i * q + i];
                (raw, single_rounding_radius(raw))
            } else {
                let a = q_raw[i * q + j];
                let b_ij = q_raw[j * q + i];
                let s = a + b_ij;
                let half = 0.5 * s;
                let e_s = add_up(mul_up(0.5, single_rounding_radius(s)), SUBMIN);
                let e_ab = mul_up(
                    0.5,
                    add_up(single_rounding_radius(a), single_rounding_radius(b_ij)),
                );
                (half, add_up(e_s, e_ab))
            };
            if !val.is_finite() {
                return Err(SchurRailsError::InvalidInput);
            }
            qf[i * q + j] = val;
            row_err = add_up(row_err, add_up(e_round, ex_sym));
        }
        if row_err > qerr {
            qerr = row_err;
        }
    }
    // Guarantee exact bitwise symmetry of qf.
    for i in 0..q {
        for j in (i + 1)..q {
            qf[j * q + i] = qf[i * q + j];
        }
    }

    // 4. Z_hat = V - U^T X and G = Z_hat^T Z_hat.
    let ut = transpose_rm(p, r, u);
    let mut zh = vec![0.0_f64; r * q];
    gemm_exact_residual(&ut, x, v, r, p, q, &mut zh).map_err(|_| SchurRailsError::InvalidInput)?;
    let err_zh: Vec<f64> = zh.iter().map(|&w| single_rounding_radius(w)).collect();
    let zh_frob = frob_upper_with_err(&zh, &err_zh).ok_or(SchurRailsError::InvalidInput)?;

    let mut neg_zht = transpose_rm(r, q, &zh);
    for w in &mut neg_zht {
        *w = -*w;
    }
    let zeros_qq = vec![0.0_f64; q * q];
    let mut gf = vec![0.0_f64; q * q];
    gemm_exact_residual(&neg_zht, &zh, &zeros_qq, q, r, q, &mut gf)
        .map_err(|_| SchurRailsError::InvalidInput)?;

    let mut gerr = 0.0_f64;
    for i in 0..q {
        let mut row_err = 0.0_f64;
        for j in 0..q {
            let mut prop = 0.0_f64;
            for k in 0..r {
                let zi = abs_f64(zh[k * q + i]);
                let zj = abs_f64(zh[k * q + j]);
                let ei = err_zh[k * q + i];
                let ej = err_zh[k * q + j];
                prop = add_up(
                    prop,
                    add_up(add_up(mul_up(zi, ej), mul_up(zj, ei)), mul_up(ei, ej)),
                );
            }
            let e_ij = add_up(single_rounding_radius(gf[i * q + j]), prop);
            row_err = add_up(row_err, e_ij);
        }
        if row_err > gerr {
            gerr = row_err;
        }
    }
    for i in 0..q {
        for j in (i + 1)..q {
            gf[j * q + i] = gf[i * q + j];
        }
    }

    // 5. Final structured envelope coefficients.
    let e_z = div_up(mul_up(u_frob, rx_frob), g);
    let rz = add_up(
        add_up(mul_up(mul_up(2.0, zh_frob), e_z), mul_up(e_z, e_z)),
        gerr,
    );
    let c0 = add_up(div_up(mul_up(rx_frob, rx_frob), g), qerr);

    // Outward trace width = 2 * ((tr(G_f) + q * (rz + gerr)) / (1 - eta) + q * c0).
    let mut g_trace_hi = 0.0_f64;
    for i in 0..q {
        g_trace_hi = add_up(g_trace_hi, gf[i * q + i].max(0.0));
    }
    let denom_lo = sub_down(1.0, eta);
    let q_f = q as f64;
    let trace_width = mul_up(
        2.0,
        add_up(
            div_up(add_up(g_trace_hi, mul_up(q_f, add_up(rz, gerr))), denom_lo),
            mul_up(q_f, c0),
        ),
    );
    if !rz.is_finite() || !c0.is_finite() || !trace_width.is_finite() {
        return Err(SchurRailsError::InvalidInput);
    }

    Ok(SchurRailsCert {
        q,
        gap: g,
        eta,
        residual_frob: rx_frob,
        c0,
        rz,
        trace_width,
        center: qf,
        gram: gf,
    })
}

/// Untrusted dense symmetric linear solve (`P X = RHS`, row-major) via Cholesky
/// when SPD or Gaussian elimination with partial pivoting otherwise.
fn solve_symmetric_proposal(p: usize, nrhs: usize, p_mat: &[f64], rhs: &[f64]) -> Option<Vec<f64>> {
    // Fast path: try Cholesky L L^T first.
    let mut l = vec![0.0_f64; p * p];
    let mut spd_ok = true;
    for i in 0..p {
        for j in 0..=i {
            let mut sum = p_mat[i * p + j];
            for k in 0..j {
                sum -= l[i * p + k] * l[j * p + k];
            }
            if i == j {
                if !(sum > 0.0 && sum.is_finite()) {
                    spd_ok = false;
                    break;
                }
                l[i * p + i] = sqrt_f64(sum);
            } else {
                l[i * p + j] = sum / l[j * p + j];
            }
        }
        if !spd_ok {
            break;
        }
    }
    if spd_ok {
        let mut x = rhs.to_vec();
        for col in 0..nrhs {
            for i in 0..p {
                let mut s = x[i * nrhs + col];
                for k in 0..i {
                    s -= l[i * p + k] * x[k * nrhs + col];
                }
                x[i * nrhs + col] = s / l[i * p + i];
            }
            for i in (0..p).rev() {
                let mut s = x[i * nrhs + col];
                for k in (i + 1)..p {
                    s -= l[k * p + i] * x[k * nrhs + col];
                }
                x[i * nrhs + col] = s / l[i * p + i];
            }
        }
        if x.iter().all(|w| w.is_finite()) {
            return Some(x);
        }
    }

    // Fallback for indefinite symmetric P: Gaussian elimination with partial pivoting.
    let mut a = p_mat.to_vec();
    let mut b = rhs.to_vec();
    for k in 0..p {
        let mut piv = k;
        let mut max_v = abs_f64(a[k * p + k]);
        for i in (k + 1)..p {
            let v = abs_f64(a[i * p + k]);
            if v > max_v {
                max_v = v;
                piv = i;
            }
        }
        if !(max_v > 0.0 && max_v.is_finite()) {
            return None;
        }
        if piv != k {
            for j in k..p {
                a.swap(k * p + j, piv * p + j);
            }
            for j in 0..nrhs {
                b.swap(k * nrhs + j, piv * nrhs + j);
            }
        }
        let diag = a[k * p + k];
        for i in (k + 1)..p {
            let f = a[i * p + k] / diag;
            a[i * p + k] = 0.0;
            for j in (k + 1)..p {
                a[i * p + j] -= f * a[k * p + j];
            }
            for j in 0..nrhs {
                b[i * nrhs + j] -= f * b[k * nrhs + j];
            }
        }
    }
    for i in (0..p).rev() {
        let diag = a[i * p + i];
        for col in 0..nrhs {
            let mut s = b[i * nrhs + col];
            for j in (i + 1)..p {
                s -= a[i * p + j] * b[j * nrhs + col];
            }
            let val = s / diag;
            if !val.is_finite() {
                return None;
            }
            b[i * nrhs + col] = val;
        }
    }
    Some(b)
}

/// Convenience wrapper that computes untrusted proposal solves `X ≈ P^-1 B` and
/// `Y ≈ P^-1 U` internally and certifies the structured Schur-complement rails
/// via [`schur_rails_certify`].
#[allow(clippy::too_many_arguments)]
pub fn schur_rails_solve_and_certify(
    p: usize,
    q: usize,
    r: usize,
    p_mat: &[f64],
    b: &[f64],
    c: &[f64],
    u: &[f64],
    v: &[f64],
    verified_gap: Option<f64>,
) -> Result<SchurRailsCert, SchurRailsError> {
    if p == 0 || q == 0 || r == 0 {
        return Err(SchurRailsError::Shape);
    }
    if p_mat.len() != p.checked_mul(p).ok_or(SchurRailsError::Shape)?
        || b.len() != p.checked_mul(q).ok_or(SchurRailsError::Shape)?
        || u.len() != p.checked_mul(r).ok_or(SchurRailsError::Shape)?
    {
        return Err(SchurRailsError::Shape);
    }
    let x = solve_symmetric_proposal(p, q, p_mat, b).ok_or(SchurRailsError::ProposalSolveFailed)?;
    let y = solve_symmetric_proposal(p, r, p_mat, u).ok_or(SchurRailsError::ProposalSolveFailed)?;
    schur_rails_certify(p, q, r, p_mat, b, c, u, v, &x, &y, verified_gap)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn certifies_spd_and_indefinite_diagonal_schur_boxes() {
        // SPD pivot P (2x2), B (2x2), C (2x2), rank-1 U (2x1), V (1x2)
        let p_mat = [4.0, 0.5, 0.5, 5.0];
        let b = [1.0, -0.5, 0.25, 0.75];
        let c = [3.0, 0.2, 0.2, 2.5];
        let u = [0.2, -0.1];
        let v = [0.15, 0.05];
        let cert = schur_rails_solve_and_certify(2, 2, 1, &p_mat, &b, &c, &u, &v, None).unwrap();
        assert!(cert.gap >= 3.499_999_999_999);
        assert!(cert.eta < 0.05);
        assert!(cert.c0 < 1e-12);
        let h = cert.materialize_majorant().unwrap();
        // Check endpoints s in {-1, 0, 1} lie inside center +/- H (2x2 PSD test: diag >= 0, det >= 0).
        for &s in &[-1.0_f64, 0.0, 1.0] {
            let mut ps = p_mat;
            let mut bs = b;
            let mut cs = c;
            for i in 0..2 {
                for j in 0..2 {
                    ps[i * 2 + j] += s * u[i] * u[j];
                    bs[i * 2 + j] += s * u[i] * v[j];
                    cs[i * 2 + j] += s * v[i] * v[j];
                }
            }
            let xs = solve_symmetric_proposal(2, 2, &ps, &bs).unwrap();
            let mut st = cs;
            for i in 0..2 {
                for j in 0..2 {
                    for k in 0..2 {
                        st[i * 2 + j] -= bs[k * 2 + i] * xs[k * 2 + j];
                    }
                }
            }
            for &sign in &[-1.0_f64, 1.0] {
                let d00 = h[0] - sign * (st[0] - cert.center[0]);
                let d11 = h[3] - sign * (st[3] - cert.center[3]);
                let d01 = h[1] - sign * (st[1] - cert.center[1]);
                assert!(d00 >= -1e-14 && d11 >= -1e-14 && d00 * d11 - d01 * d01 >= -1e-14);
            }
        }

        // Indefinite diagonal pivot P = diag(-3, 4)
        let p_indef = [-3.0, 0.0, 0.0, 4.0];
        let cert_indef =
            schur_rails_solve_and_certify(2, 2, 1, &p_indef, &b, &c, &u, &v, None).unwrap();
        assert_eq!(cert_indef.gap, 3.0);
        assert!(cert_indef.eta < 0.05);
    }

    #[test]
    fn refuses_non_contracting_perturbation() {
        let p_mat = [1.0, 0.0, 0.0, 1.0];
        let b = [0.5, 0.0];
        let c = [2.0];
        let u = [1.1, 0.0]; // D = 1.21 > 1 -> must refuse!
        let v = [0.1];
        let err = schur_rails_solve_and_certify(2, 1, 1, &p_mat, &b, &c, &u, &v, None).unwrap_err();
        assert_eq!(err, SchurRailsError::EtaNotContracting);
    }
}
