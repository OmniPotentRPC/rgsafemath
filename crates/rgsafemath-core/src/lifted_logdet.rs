// MIT License
// Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>

//! Rank-one SPD lift determinant/inertia certificates, quad-precision interval
//! LDL^T fallback, Temple generalized negative-mode enclosures, and cached
//! rank-3 Woodbury mass-update mode refinement.
//!
//! Designed for fixed-PES classical Vineyard isotope-prefactor profiles and
//! general index-one symmetric generalized eigenproblems `H x = lambda M x`,
//! where `H = L K L^T` (with explicit translation-anchored factor `L`) or an
//! arbitrary represented symmetric matrix `H`.
//!
//! All matrices use **row-major** storage (`n * n`). All proposal solves
//! (Cholesky, triangular inverse, shifted inverse) are treated as untrusted:
//! acceptance depends solely on rigorous outward-rounded certificates.

use alloc::vec;
use alloc::vec::Vec;

use crate::Interval;
use crate::binary128::{Binary128, Binary128Interval};
use crate::elem::abs_f64;
use crate::outward::{
    add_down, add_up, div_down, div_up, mul_down, mul_up, sqrt_down, sqrt_up, sub_down, sub_up,
};
use crate::siam::sqrt_f64;

const SUBMIN: f64 = f64::from_bits(1);

/// Error returned by lifted log-determinant and negative-mode certificate routines.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum LiftedLogdetError {
    /// Incompatible dimensions or slice lengths.
    Shape,
    /// Non-finite, non-positive (where positive required), or invalid inputs.
    InvalidValue,
    /// Matrix is not exactly symmetric (`K[i, j] != K[j, i]`).
    NotSymmetric,
    /// Proposal factorization or certification precondition did not hold.
    NotCertified,
    /// Outward arithmetic overflowed to non-finite.
    Overflow,
}

impl core::fmt::Display for LiftedLogdetError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::Shape => f.write_str("incompatible lifted-logdet dimensions or slice lengths"),
            Self::InvalidValue => f.write_str("invalid non-finite or out-of-domain input"),
            Self::NotSymmetric => f.write_str("input matrix is not exactly symmetric"),
            Self::NotCertified => f.write_str("certificate preconditions not met"),
            Self::Overflow => f.write_str("outward arithmetic overflowed"),
        }
    }
}

impl core::error::Error for LiftedLogdetError {}

/// Certified inertia and log-determinant enclosure from [`lifted_logdet`] or
/// [`certified_logdet_f128`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LiftedLogdetCert {
    /// Certified number of strictly negative eigenvalues (`0` for SPD, `1` for index-one lift).
    pub negative: usize,
    /// Binary64 outward enclosure of `ln |det(K)|` (zero if `want_log == false`).
    pub log_abs_det: Interval,
    /// Full binary128 outward enclosure of `ln |det(K)|`.
    pub log_abs_det_f128: Binary128Interval,
    /// Certified upper bound `q_close >= ||B^T A B - I||_inf` (`< 1` proves `A` SPD).
    pub q_close: f64,
    /// Certified upper bound on `delta = 1 - alpha u^T A^-1 u` (`< 0` proves index 1 when `alpha > 0`).
    pub delta_hi: f64,
}

/// Certified generalized negative-eigenvalue enclosure from [`temple_negative_mode_cert`].
///
/// Certifies `lo <= -lambda_- <= hi` for the unique negative generalized
/// eigenvalue `lambda_- < 0` of an index-one pair `(H, M)`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NegativeModeCert {
    /// Rigorous lower bound on `|lambda_-| = -lambda_-` (`lo > 0`).
    pub lo: f64,
    /// Rigorous upper bound on `|lambda_-| = -lambda_-` (`hi >= lo`).
    pub hi: f64,
    /// Point estimate `mu = -rho` from the computed Rayleigh quotient.
    pub mu: f64,
}

impl NegativeModeCert {
    /// Check `(hi - lo)_up <= (rel_tol * lo)_down`.
    #[inline]
    #[must_use]
    pub fn relative_ok(self, rel_tol: f64) -> bool {
        self.lo > 0.0
            && self.hi.is_finite()
            && self.hi >= self.lo
            && rel_tol > 0.0
            && rel_tol.is_finite()
            && sub_up(self.hi, self.lo) <= mul_down(rel_tol, self.lo)
    }

    /// Outward binary64 enclosure of `sqrt(mu_new / mu_ref)` given a reference certificate.
    #[inline]
    #[must_use]
    pub fn ratio_interval(self, reference: Self) -> Interval {
        let q_lo = div_down(self.lo, reference.hi).max(0.0);
        let q_hi = div_up(self.hi, reference.lo);
        Interval {
            lo: sqrt_down(q_lo),
            hi: sqrt_up(q_hi),
        }
    }
}

/// Outcome of [`woodbury_rank3_update_mode`].
#[derive(Clone, Debug, PartialEq)]
pub struct WoodburyUpdateResult {
    /// Certified negative-mode enclosure (when `converged == true`, satisfies `rel_tol`).
    pub cert: NegativeModeCert,
    /// Final trial eigenvector `x` (normalized to `||x||_inf = 1`).
    pub vector: Vec<f64>,
    /// Number of Woodbury inverse-iteration solves executed (`0` when cached `H x_0` sufficed).
    pub iterations: usize,
    /// Whether `cert.relative_ok(rel_tol)` was achieved within `max_iters`.
    pub converged: bool,
}

#[inline]
fn gamma_up(m: usize) -> Result<f64, LiftedLogdetError> {
    let x = mul_up(m as f64, f64::EPSILON * 0.5);
    let den = sub_down(1.0, x);
    if den <= 0.0 || den.is_nan() {
        return Err(LiftedLogdetError::Overflow);
    }
    let g = div_up(x, den);
    if !g.is_finite() {
        return Err(LiftedLogdetError::Overflow);
    }
    Ok(g)
}

#[inline]
fn validate_symmetric(a: &[f64], n: usize) -> Result<(), LiftedLogdetError> {
    if n == 0 || a.len() != n.checked_mul(n).ok_or(LiftedLogdetError::Shape)? {
        return Err(LiftedLogdetError::Shape);
    }
    for i in 0..n {
        let d = a[i * n + i];
        if !d.is_finite() {
            return Err(LiftedLogdetError::InvalidValue);
        }
        for j in (i + 1)..n {
            let v1 = a[i * n + j];
            let v2 = a[j * n + i];
            if !v1.is_finite() || !v2.is_finite() {
                return Err(LiftedLogdetError::InvalidValue);
            }
            if v1 != v2 {
                return Err(LiftedLogdetError::NotSymmetric);
            }
        }
    }
    Ok(())
}

/// Standard row-major dense `C = A * B` (`n x n`).
fn matmul_nn(a: &[f64], b: &[f64], n: usize) -> Vec<f64> {
    let mut c = vec![0.0f64; n * n];
    for i in 0..n {
        let a_row = &a[i * n..(i + 1) * n];
        let c_row = &mut c[i * n..(i + 1) * n];
        for (k, &aik) in a_row.iter().enumerate() {
            if aik == 0.0 {
                continue;
            }
            let b_row = &b[k * n..(k + 1) * n];
            for j in 0..n {
                c_row[j] += aik * b_row[j];
            }
        }
    }
    c
}

/// Rigorous elementwise upper bound on `A * B` for nonnegative `n x n` matrices.
fn upper_product(
    a: &[f64],
    b: &[f64],
    n: usize,
    g: f64,
    under: f64,
) -> Result<Vec<f64>, LiftedLogdetError> {
    let den = sub_down(1.0, g);
    if den <= 0.0 || den.is_nan() {
        return Err(LiftedLogdetError::Overflow);
    }
    let mut c = matmul_nn(a, b, n);
    for v in &mut c {
        *v = div_up(add_up(*v, under), den);
        if !v.is_finite() {
            return Err(LiftedLogdetError::Overflow);
        }
    }
    Ok(c)
}

/// Row-major dense transpose.
fn transpose_nn(a: &[f64], n: usize) -> Vec<f64> {
    let mut t = vec![0.0f64; n * n];
    for i in 0..n {
        for j in 0..n {
            t[j * n + i] = a[i * n + j];
        }
    }
    t
}

/// Untrusted upper Cholesky `A = U^T U` (row-major upper triangle).
fn cholesky_upper_propose(a: &[f64], n: usize) -> Option<Vec<f64>> {
    let mut u = vec![0.0f64; n * n];
    for i in 0..n {
        let mut s = a[i * n + i];
        for k in 0..i {
            let uki = u[k * n + i];
            s -= uki * uki;
        }
        if !(s > 0.0 && s.is_finite()) {
            return None;
        }
        let diag = sqrt_f64(s);
        if !(diag > 0.0 && diag.is_finite()) {
            return None;
        }
        u[i * n + i] = diag;
        let inv_diag = 1.0 / diag;
        for j in (i + 1)..n {
            let mut sum = a[i * n + j];
            for k in 0..i {
                sum -= u[k * n + i] * u[k * n + j];
            }
            let val = sum * inv_diag;
            if !val.is_finite() {
                return None;
            }
            u[i * n + j] = val;
        }
    }
    Some(u)
}

/// Untrusted inverse `B = U^-1` of an upper-triangular row-major matrix `U`.
fn invert_upper_triangular_propose(u: &[f64], n: usize) -> Option<Vec<f64>> {
    let mut b = vec![0.0f64; n * n];
    for i in 0..n {
        let d = u[i * n + i];
        if !(d != 0.0 && d.is_finite()) {
            return None;
        }
        let inv = 1.0 / d;
        if !inv.is_finite() {
            return None;
        }
        b[i * n + i] = inv;
    }
    for j in 1..n {
        for i in (0..j).rev() {
            let mut s = 0.0;
            for k in (i + 1)..=j {
                s += u[i * n + k] * b[k * n + j];
            }
            let val = -s * b[i * n + i];
            if !val.is_finite() {
                return None;
            }
            b[i * n + j] = val;
        }
    }
    Some(b)
}

/// Build the exact represented anchor-translation full Hessian `H = L K L^T`
/// (size `(r + 3) x (r + 3)`), rounded only for untrusted proposals.
///
/// Here `L` has identity on `0..r` and `-1` in anchor rows `r + (i % 3)`.
pub fn build_anchored_model_matrix(k: &[f64], r: usize) -> Result<Vec<f64>, LiftedLogdetError> {
    if r == 0 || k.len() != r.checked_mul(r).ok_or(LiftedLogdetError::Shape)? {
        return Err(LiftedLogdetError::Shape);
    }
    let n = r + 3;
    let mut h = vec![0.0f64; n * n];
    for i in 0..r {
        for j in 0..r {
            let v = k[i * r + j];
            if !v.is_finite() {
                return Err(LiftedLogdetError::InvalidValue);
            }
            h[i * n + j] = v;
        }
    }
    for i in 0..r {
        let a = r + (i % 3);
        for j in 0..r {
            let b = r + (j % 3);
            let kij = k[i * r + j];
            h[i * n + b] -= kij;
            h[a * n + j] -= kij;
            h[a * n + b] += kij;
        }
    }
    for i in 0..n {
        for j in 0..i {
            let avg = 0.5 * (h[i * n + j] + h[j * n + i]);
            h[i * n + j] = avg;
            h[j * n + i] = avg;
        }
    }
    Ok(h)
}

/// Inertia and log-determinant ledger for an exact symmetric matrix enclosed by
/// `C +/- err`.
///
/// Strict row diagonal dominance (`q < 1`) verifies the inertia directly from
/// the diagonal signs and yields `ln |det(C)|` with remainder
/// `td + n q^2 / (2 (1 - q))`.
pub fn diagonal_ledger(
    c: &[f64],
    err: &[f64],
    n: usize,
    want_log: bool,
) -> Result<(usize, Binary128Interval), LiftedLogdetError> {
    let nn = n.checked_mul(n).ok_or(LiftedLogdetError::Shape)?;
    if n == 0 || c.len() != nn || err.len() != nn {
        return Err(LiftedLogdetError::Shape);
    }
    let mut negative = 0usize;
    let mut log_acc = Binary128Interval::ZERO;
    let mut q = 0.0f64;
    let mut td = 0.0f64;
    for i in 0..n {
        let cii = c[i * n + i];
        let diag = abs_f64(cii);
        if !diag.is_finite() || diag <= 0.0 {
            return Err(LiftedLogdetError::NotCertified);
        }
        if cii < 0.0 {
            negative += 1;
        }
        let mut off = err[i * n + i];
        if !off.is_finite() || off < 0.0 {
            return Err(LiftedLogdetError::NotCertified);
        }
        td = add_up(td, div_up(off, diag));
        for j in 0..n {
            if j == i {
                continue;
            }
            let cij = c[i * n + j];
            let eij = err[i * n + j];
            if !cij.is_finite() || !eij.is_finite() || eij < 0.0 {
                return Err(LiftedLogdetError::NotCertified);
            }
            off = add_up(off, add_up(abs_f64(cij), eij));
        }
        q = q.max(div_up(off, diag));
        if want_log {
            let ln_d = Binary128Interval::from_f64(diag)
                .ln()
                .ok_or(LiftedLogdetError::Overflow)?;
            log_acc = log_acc.add(ln_d);
        }
    }
    if q >= 1.0 || q.is_nan() {
        return Err(LiftedLogdetError::NotCertified);
    }
    if !want_log {
        return Ok((negative, Binary128Interval::ZERO));
    }
    let denom = mul_down(2.0, sub_down(1.0, q));
    if denom <= 0.0 || denom.is_nan() {
        return Err(LiftedLogdetError::NotCertified);
    }
    let rem = div_up(mul_up(n as f64, mul_up(q, q)), denom);
    let rad = add_up(td, rem);
    if !rad.is_finite() {
        return Err(LiftedLogdetError::Overflow);
    }
    let rad_iv = Binary128Interval::new(Binary128::from_f64(-rad), Binary128::from_f64(rad));
    let log_iv = log_acc.add(rad_iv);
    if !log_iv.is_finite() {
        return Err(LiftedLogdetError::Overflow);
    }
    Ok((negative, log_iv))
}

/// Certify inertia and `ln |det(K)|` using a rank-one SPD lift
/// `A = K + alpha u u^T` and a caller-supplied upper-triangular inverse
/// proposal `B` (`B^T A B ≈ I`).
///
/// `B` is treated as untrusted: only its upper-triangular structure and
/// finite nonzero diagonal are checked (which alone prove `B` nonsingular),
/// and exact congruence `C = B^T A B` is verified with outward error bounds.
///
/// - When `alpha == 0.0`, proves `K` is SPD (`negative == 0`).
/// - When `alpha > 0.0`, proves `A` is SPD and `delta = 1 - alpha u^T A^-1 u < 0`,
///   hence `K` has exact inertia `(n - 1 positive, 1 negative)` and
///   `ln |det(K)| = ln det(A) + ln |delta|`.
pub fn lifted_logdet_with_proposal(
    k: &[f64],
    n: usize,
    u: &[f64],
    alpha: f64,
    b_upper: &[f64],
    want_log: bool,
) -> Result<LiftedLogdetCert, LiftedLogdetError> {
    validate_symmetric(k, n)?;
    let nn = n * n;
    if u.len() != n || b_upper.len() != nn {
        return Err(LiftedLogdetError::Shape);
    }
    if !alpha.is_finite() || alpha < 0.0 || u.iter().any(|x| !x.is_finite()) {
        return Err(LiftedLogdetError::InvalidValue);
    }
    let g = gamma_up(2 * n + 8)?;
    let g6 = gamma_up(6)?;
    let under = mul_up((4 * n + 32) as f64, SUBMIN);

    // Form rounded A = K + alpha * u * u^T and exact entrywise rounding bound AE.
    let mut a = k.to_vec();
    let mut ae = vec![0.0f64; nn];
    if alpha != 0.0 {
        for i in 0..n {
            for j in i..n {
                let aij = k[i * n + j] + (alpha * u[i]) * u[j];
                let bo = mul_up(mul_up(alpha, abs_f64(u[i])), abs_f64(u[j]));
                let eij = add_up(mul_up(g6, add_up(abs_f64(k[i * n + j]), bo)), 16.0 * SUBMIN);
                if !aij.is_finite() || !eij.is_finite() {
                    return Err(LiftedLogdetError::Overflow);
                }
                a[i * n + j] = aij;
                a[j * n + i] = aij;
                ae[i * n + j] = eij;
                ae[j * n + i] = eij;
            }
        }
    }

    // Sanitize B to strictly upper triangular with finite nonzero diagonal.
    let mut b = vec![0.0f64; nn];
    for i in 0..n {
        let diag = b_upper[i * n + i];
        if diag == 0.0 || !diag.is_finite() {
            return Err(LiftedLogdetError::NotCertified);
        }
        for j in i..n {
            let v = b_upper[i * n + j];
            if !v.is_finite() {
                return Err(LiftedLogdetError::NotCertified);
            }
            b[i * n + j] = v;
        }
    }

    let bt = transpose_nn(&b, n);
    let abs_a: Vec<f64> = a.iter().map(|&x| abs_f64(x)).collect();
    let abs_b: Vec<f64> = b.iter().map(|&x| abs_f64(x)).collect();
    let abs_bt: Vec<f64> = bt.iter().map(|&x| abs_f64(x)).collect();

    // T = A * B with outward error E1.
    let t = matmul_nn(&a, &b, n);
    let p1 = upper_product(&abs_a, &abs_b, n, g, under)?;
    let p3 = if alpha != 0.0 {
        upper_product(&ae, &abs_b, n, g, under)?
    } else {
        vec![0.0f64; nn]
    };
    let mut e1 = vec![0.0f64; nn];
    for idx in 0..nn {
        let val = add_up(add_up(mul_up(g, p1[idx]), under), p3[idx]);
        if !val.is_finite() || !t[idx].is_finite() {
            return Err(LiftedLogdetError::Overflow);
        }
        e1[idx] = val;
    }

    // C = B^T * T with outward error ER.
    let c = matmul_nn(&bt, &t, n);
    let abs_t: Vec<f64> = t.iter().map(|&x| abs_f64(x)).collect();
    let p1_c = upper_product(&abs_bt, &abs_t, n, g, under)?;
    let p2_c = upper_product(&abs_bt, &e1, n, g, under)?;
    let mut er = vec![0.0f64; nn];
    for idx in 0..nn {
        let val = add_up(add_up(mul_up(g, p1_c[idx]), under), p2_c[idx]);
        if !val.is_finite() || !c[idx].is_finite() {
            return Err(LiftedLogdetError::Overflow);
        }
        er[idx] = val;
    }

    // Spectral proximity bound q_close >= ||C - I||_inf.
    let mut q_close = 0.0f64;
    for i in 0..n {
        let mut off = 0.0f64;
        for j in 0..n {
            let term = if i == j {
                let d_lo = sub_down(c[i * n + j], 1.0);
                let d_hi = sub_up(c[i * n + j], 1.0);
                let abs_d = abs_f64(d_lo).max(abs_f64(d_hi));
                add_up(abs_d, er[i * n + j])
            } else {
                add_up(abs_f64(c[i * n + j]), er[i * n + j])
            };
            off = add_up(off, term);
        }
        q_close = q_close.max(off);
    }
    if q_close >= 1.0 || q_close.is_nan() {
        return Err(LiftedLogdetError::NotCertified);
    }

    let mut log_iv = Binary128Interval::ZERO;
    if want_log {
        let (neg_c, c_log) = diagonal_ledger(&c, &er, n, true)?;
        if neg_c != 0 {
            return Err(LiftedLogdetError::NotCertified);
        }
        let mut s = Binary128Interval::ZERO;
        for i in 0..n {
            let ln_b = Binary128Interval::from_f64(abs_f64(b[i * n + i]))
                .ln()
                .ok_or(LiftedLogdetError::Overflow)?;
            s = s.add(ln_b);
        }
        // det(A) = det(C) / det(B)^2 => ln det(A) = ln det(C) - 2 ln|det(B)|.
        let two_s = s.add(s);
        log_iv = c_log.sub(two_s);
        if !log_iv.is_finite() {
            return Err(LiftedLogdetError::Overflow);
        }
    }

    let mut negative = 0usize;
    let mut delta_hi = 0.0f64;
    if alpha != 0.0 {
        let den = sub_down(1.0, g);
        if den <= 0.0 || den.is_nan() {
            return Err(LiftedLogdetError::Overflow);
        }
        let mut lo = 0.0f64;
        let mut hi = 0.0f64;
        for i in 0..n {
            let bt_row = &bt[i * n..(i + 1) * n];
            let abs_bt_row = &abs_bt[i * n..(i + 1) * n];
            let mut yi = 0.0f64;
            let mut yai = 0.0f64;
            for j in 0..n {
                yi += bt_row[j] * u[j];
                yai += abs_bt_row[j] * abs_f64(u[j]);
            }
            let ye = add_up(mul_up(g, div_up(add_up(yai, under), den)), under);
            let yl = sub_down(abs_f64(yi), ye).max(0.0);
            let yh = add_up(abs_f64(yi), ye);
            lo = add_down(lo, mul_down(yl, yl).max(0.0)).max(0.0);
            hi = add_up(hi, mul_up(yh, yh));
        }
        lo = div_down(lo, add_up(1.0, q_close)).max(0.0);
        hi = div_up(hi, sub_down(1.0, q_close));
        let dl = sub_down(1.0, mul_up(alpha, hi));
        delta_hi = sub_up(1.0, mul_down(alpha, lo).max(0.0));
        if !(delta_hi < 0.0 && dl.is_finite()) {
            return Err(LiftedLogdetError::NotCertified);
        }
        negative = 1;
        if want_log {
            // -delta_hi <= |delta| <= -dl (both > 0).
            let abs_delta =
                Binary128Interval::new(Binary128::from_f64(-delta_hi), Binary128::from_f64(-dl));
            let ln_delta = abs_delta.ln().ok_or(LiftedLogdetError::Overflow)?;
            log_iv = log_iv.add(ln_delta);
            if !log_iv.is_finite() {
                return Err(LiftedLogdetError::Overflow);
            }
        }
    }

    let log_f64 = if want_log {
        log_iv.to_f64_interval()
    } else {
        Interval::point(0.0)
    };
    if want_log && (!log_f64.lo.is_finite() || !log_f64.hi.is_finite()) {
        return Err(LiftedLogdetError::Overflow);
    }

    Ok(LiftedLogdetCert {
        negative,
        log_abs_det: log_f64,
        log_abs_det_f128: log_iv,
        q_close,
        delta_hi,
    })
}

/// Self-contained rank-one SPD lift determinant/inertia certificate: computes
/// an untrusted pure-Rust Cholesky + upper-triangular inverse proposal for
/// `A = K + alpha u u^T` and certifies it via [`lifted_logdet_with_proposal`].
pub fn lifted_logdet(
    k: &[f64],
    n: usize,
    u: &[f64],
    alpha: f64,
    want_log: bool,
) -> Result<LiftedLogdetCert, LiftedLogdetError> {
    validate_symmetric(k, n)?;
    if u.len() != n {
        return Err(LiftedLogdetError::Shape);
    }
    if !alpha.is_finite() || alpha < 0.0 || u.iter().any(|x| !x.is_finite()) {
        return Err(LiftedLogdetError::InvalidValue);
    }
    let mut a = k.to_vec();
    if alpha != 0.0 {
        for i in 0..n {
            for j in i..n {
                let aij = k[i * n + j] + (alpha * u[i]) * u[j];
                if !aij.is_finite() {
                    return Err(LiftedLogdetError::Overflow);
                }
                a[i * n + j] = aij;
                a[j * n + i] = aij;
            }
        }
    }
    let chol = cholesky_upper_propose(&a, n).ok_or(LiftedLogdetError::NotCertified)?;
    let b = invert_upper_triangular_propose(&chol, n).ok_or(LiftedLogdetError::NotCertified)?;
    lifted_logdet_with_proposal(k, n, u, alpha, &b, want_log)
}

/// Outward-rounded binary128 interval unpivoted LDL^T elimination for symmetric
/// `K` (`n x n`).
///
/// Serves as a high-precision independent reference and fallback when fast
/// lifted congruence does not certify.
pub fn certified_logdet_f128(k: &[f64], n: usize) -> Result<LiftedLogdetCert, LiftedLogdetError> {
    validate_symmetric(k, n)?;
    let mut a: Vec<Binary128Interval> = k.iter().map(|&v| Binary128Interval::from_f64(v)).collect();
    let mut fl = vec![Binary128Interval::ZERO; n];
    let mut negative = 0usize;
    let mut log_iv = Binary128Interval::ZERO;

    for p in 0..n {
        let piv = a[p * n + p];
        if !piv.is_finite() {
            return Err(LiftedLogdetError::Overflow);
        }
        if piv.lo.le(Binary128::ZERO) && piv.hi.ge(Binary128::ZERO) {
            return Err(LiftedLogdetError::NotCertified);
        }
        let abs_piv = if piv.hi.lt(Binary128::ZERO) {
            negative += 1;
            piv.negate()
        } else {
            piv
        };
        let ln_p = abs_piv.ln().ok_or(LiftedLogdetError::Overflow)?;
        log_iv = log_iv.add(ln_p);
        let inv_piv = Binary128Interval::ONE.div(piv);
        if !inv_piv.is_finite() {
            return Err(LiftedLogdetError::Overflow);
        }
        for i in (p + 1)..n {
            fl[i] = a[i * n + p].mul(inv_piv);
        }
        for j in (p + 1)..n {
            let ajp = a[j * n + p];
            for i in j..n {
                let prod = fl[i].mul(ajp);
                let updated = a[i * n + j].sub(prod);
                if !updated.is_finite() {
                    return Err(LiftedLogdetError::Overflow);
                }
                a[i * n + j] = updated;
            }
        }
    }

    let log_f64 = log_iv.to_f64_interval();
    if !log_f64.lo.is_finite() || !log_f64.hi.is_finite() {
        return Err(LiftedLogdetError::Overflow);
    }
    Ok(LiftedLogdetCert {
        negative,
        log_abs_det: log_f64,
        log_abs_det_f128: log_iv,
        q_close: 0.0,
        delta_hi: 0.0,
    })
}

/// Rigorous action bound `h +/- he` for `H x = L K (L^T x)` in the
/// anchor-translation factor model (`n = r + 3`, `k` is `r x r` row-major).
///
/// Matches exact arithmetic on `H = L K L^T` without forming or trusting a
/// rounded full matrix `H`.
pub fn anchored_action_bound(
    k: &[f64],
    r: usize,
    x: &[f64],
) -> Result<(Vec<f64>, Vec<f64>), LiftedLogdetError> {
    let n = r + 3;
    if r == 0 || k.len() != r.checked_mul(r).ok_or(LiftedLogdetError::Shape)? || x.len() != n {
        return Err(LiftedLogdetError::Shape);
    }
    if x.iter().any(|v| !v.is_finite()) {
        return Err(LiftedLogdetError::InvalidValue);
    }
    let g = gamma_up(2 * n + 8)?;
    let under = mul_up((4 * n + 32) as f64, SUBMIN);
    let den = sub_down(1.0, g);
    if den <= 0.0 || den.is_nan() {
        return Err(LiftedLogdetError::Overflow);
    }

    let mut z = vec![0.0f64; r];
    let mut az = vec![0.0f64; r];
    let mut ez = vec![0.0f64; r];
    for i in 0..r {
        let a = r + (i % 3);
        let zi = x[i] - x[a];
        let azi = abs_f64(zi);
        z[i] = zi;
        az[i] = azi;
        ez[i] = if x[i] == x[a] {
            0.0
        } else {
            // Exact subtraction error bound |fl(x_i - x_a) - (x_i - x_a)| <= 0.5 ulp <= up(|z|) - |z|.
            azi.next_up() - azi
        };
    }

    let mut h = vec![0.0f64; n];
    let mut he = vec![0.0f64; n];
    for i in 0..r {
        let row = &k[i * r..(i + 1) * r];
        let mut hi = 0.0f64;
        let mut api = 0.0f64;
        let mut epi = 0.0f64;
        for j in 0..r {
            let kij = row[j];
            if !kij.is_finite() {
                return Err(LiftedLogdetError::InvalidValue);
            }
            let akij = abs_f64(kij);
            hi += kij * z[j];
            api += akij * az[j];
            epi += akij * ez[j];
        }
        let t1 = add_up(mul_up(g, div_up(add_up(api, under), den)), under);
        let t2 = div_up(add_up(epi, under), den);
        let hei = add_up(t1, t2);
        if !hi.is_finite() || !hei.is_finite() {
            return Err(LiftedLogdetError::Overflow);
        }
        h[i] = hi;
        he[i] = hei;
    }

    for a_off in 0..3 {
        let a = r + a_off;
        let mut ss = 0.0f64;
        let mut sa = 0.0f64;
        let mut se = 0.0f64;
        let mut i = a_off;
        while i < r {
            ss += h[i];
            sa = add_up(sa, abs_f64(h[i]));
            se = add_up(se, he[i]);
            i += 3;
        }
        h[a] = -ss;
        he[a] = add_up(se, add_up(mul_up(g, sa), under));
        if !h[a].is_finite() || !he[a].is_finite() {
            return Err(LiftedLogdetError::Overflow);
        }
    }
    Ok((h, he))
}

/// Rigorous action bound `h +/- he` for an arbitrary represented `n x n`
/// row-major matrix `H` applied to `x`.
pub fn general_action_bound(
    h_mat: &[f64],
    n: usize,
    x: &[f64],
) -> Result<(Vec<f64>, Vec<f64>), LiftedLogdetError> {
    if n == 0 || h_mat.len() != n.checked_mul(n).ok_or(LiftedLogdetError::Shape)? || x.len() != n {
        return Err(LiftedLogdetError::Shape);
    }
    if x.iter().any(|v| !v.is_finite()) {
        return Err(LiftedLogdetError::InvalidValue);
    }
    let g = gamma_up(2 * n + 8)?;
    let under = mul_up((4 * n + 32) as f64, SUBMIN);
    let den = sub_down(1.0, g);
    if den <= 0.0 || den.is_nan() {
        return Err(LiftedLogdetError::Overflow);
    }

    let mut h = vec![0.0f64; n];
    let mut he = vec![0.0f64; n];
    for i in 0..n {
        let row = &h_mat[i * n..(i + 1) * n];
        let mut hi = 0.0f64;
        let mut api = 0.0f64;
        for j in 0..n {
            let hij = row[j];
            if !hij.is_finite() {
                return Err(LiftedLogdetError::InvalidValue);
            }
            hi += hij * x[j];
            api += abs_f64(hij) * abs_f64(x[j]);
        }
        let hei = add_up(mul_up(g, div_up(add_up(api, under), den)), under);
        if !hi.is_finite() || !hei.is_finite() {
            return Err(LiftedLogdetError::Overflow);
        }
        h[i] = hi;
        he[i] = hei;
    }
    Ok((h, he))
}

/// Temple bound enclosure for the unique negative generalized eigenvalue
/// `lambda_- < 0` of an index-one pair `(H, M)` given rigorous action bounds
/// `|H x - h_act| <= h_err` and strictly positive diagonal masses `m`.
///
/// Assumes index 1 (`lambda_2 >= 0`) has been certified independently (for
/// instance via [`lifted_logdet`]).
pub fn temple_negative_mode_cert(
    m: &[f64],
    x: &[f64],
    h_act: &[f64],
    h_err: &[f64],
) -> Result<NegativeModeCert, LiftedLogdetError> {
    let n = x.len();
    if n == 0 || m.len() != n || h_act.len() != n || h_err.len() != n {
        return Err(LiftedLogdetError::Shape);
    }
    if m.iter().any(|&v| !v.is_finite() || v <= 0.0)
        || x.iter().any(|&v| !v.is_finite())
        || h_act.iter().any(|&v| !v.is_finite())
        || h_err.iter().any(|&v| !v.is_finite() || v < 0.0)
    {
        return Err(LiftedLogdetError::InvalidValue);
    }

    let g = gamma_up(2 * n + 8)?;
    let g4 = gamma_up(4)?;
    let under = mul_up((4 * n + 32) as f64, SUBMIN);

    let mut ss = 0.0f64;
    let mut sa = 0.0f64;
    let mut se = 0.0f64;
    let mut nl = 0.0f64;
    let mut nh = 0.0f64;
    let mut nc = 0.0f64;

    for i in 0..n {
        let xi = x[i];
        let hi = h_act[i];
        let axi = abs_f64(xi);
        ss += xi * hi;
        sa = add_up(sa, mul_up(axi, abs_f64(hi)));
        se = add_up(se, mul_up(axi, h_err[i]));
        if axi == 0.0 {
            continue;
        }
        let pl = mul_down(axi, axi).max(0.0);
        let ph = mul_up(axi, axi);
        nl = add_down(nl, mul_down(m[i], pl).max(0.0)).max(0.0);
        nh = add_up(nh, mul_up(m[i], ph));
        nc += m[i] * (axi * axi);
    }
    se = add_up(se, add_up(mul_up(g, sa), under));
    if !(nl > 0.0 && nh.is_finite() && ss.is_finite() && se.is_finite()) {
        return Err(LiftedLogdetError::NotCertified);
    }
    // Exact Rayleigh quotient must be strictly negative to separate from >= 0 spectrum.
    let num_hi = add_up(ss, se);
    if num_hi >= 0.0 || num_hi.is_nan() {
        return Err(LiftedLogdetError::NotCertified);
    }
    let rl = div_down(sub_down(ss, se), nl);
    let rh = div_up(num_hi, nh);
    let rho = ss / nc;
    if !(rh < 0.0 && rho < 0.0 && rl.is_finite()) {
        return Err(LiftedLogdetError::NotCertified);
    }

    let mut r2 = 0.0f64;
    for i in 0..n {
        let p = rho * m[i] * x[i];
        let tmp = mul_up(mul_up(abs_f64(rho), m[i]), abs_f64(x[i]));
        let mut err = add_up(mul_up(g4, tmp), 16.0 * SUBMIN);
        let diff = h_act[i] - p;
        let adiff = abs_f64(diff);
        let sub_err = if adiff == 0.0 {
            0.0
        } else {
            adiff.next_up() - adiff
        };
        err = add_up(add_up(err, h_err[i]), sub_err);
        let v = add_up(adiff, err);
        if v != 0.0 {
            r2 = add_up(r2, div_up(mul_up(v, v), m[i]));
        }
    }
    let den = mul_down(nl, -rh);
    if !(den > 0.0 && r2.is_finite()) {
        return Err(LiftedLogdetError::NotCertified);
    }

    // Temple bound: lambda_- >= rl - r2 / (nl * (-rh)), and lambda_- <= rh < 0.
    let lo = -rh;
    let hi = add_up(-rl, div_up(r2, den));
    let mu = -rho;
    if !(lo > 0.0 && hi >= lo && hi.is_finite()) {
        return Err(LiftedLogdetError::NotCertified);
    }
    Ok(NegativeModeCert { lo, hi, mu })
}

/// Untrusted dense SPD inverse proposal `inv = (H + t M)^-1` (`n x n` row-major)
/// computed via Cholesky + triangular inverse + `B B^T`.
pub fn woodbury_shifted_inverse(
    h_mat: &[f64],
    m: &[f64],
    t: f64,
    n: usize,
) -> Result<Vec<f64>, LiftedLogdetError> {
    if n == 0 || h_mat.len() != n.checked_mul(n).ok_or(LiftedLogdetError::Shape)? || m.len() != n {
        return Err(LiftedLogdetError::Shape);
    }
    if !t.is_finite() || t <= 0.0 || m.iter().any(|&v| !v.is_finite() || v <= 0.0) {
        return Err(LiftedLogdetError::InvalidValue);
    }
    let mut shifted = h_mat.to_vec();
    for i in 0..n {
        shifted[i * n + i] += t * m[i];
    }
    let u = cholesky_upper_propose(&shifted, n).ok_or(LiftedLogdetError::NotCertified)?;
    let b = invert_upper_triangular_propose(&u, n).ok_or(LiftedLogdetError::NotCertified)?;
    // (U^T U)^-1 = U^-1 U^-T = B B^T.
    let mut inv = vec![0.0f64; n * n];
    for i in 0..n {
        for j in i..n {
            let mut s = 0.0f64;
            // B is upper triangular, so k starts at max(i, j) = j.
            for k in j..n {
                s += b[i * n + k] * b[j * n + k];
            }
            inv[i * n + j] = s;
            inv[j * n + i] = s;
        }
    }
    Ok(inv)
}

/// Cached rank-3 Woodbury inverse-iteration update for a single-atom isotope
/// substitution (`3 * atom .. 3 * atom + 3`, mass shift `delta = m_new - m_0`)
/// on the anchor-translation factor model `H = L K L^T`.
///
/// First tests the baseline vector `x0` in `O(n)` time using the cached
/// `(h0, he0)` action bounds. If that does not meet `rel_tol`, runs up to
/// `max_iters` inverse-iteration steps using the cached shifted inverse
/// `inv = (H + t M_0)^-1` and a 3x3 Woodbury core, certifying every iterate
/// directly against `K` and `m_new`.
#[allow(clippy::too_many_arguments)]
pub fn woodbury_rank3_update_mode(
    k: &[f64],
    r: usize,
    m_new: &[f64],
    x0: &[f64],
    h0: &[f64],
    he0: &[f64],
    shifted_inv: &[f64],
    shift_t: f64,
    atom: usize,
    delta_mass: f64,
    rel_tol: f64,
    max_iters: usize,
) -> Result<WoodburyUpdateResult, LiftedLogdetError> {
    let n = r + 3;
    if r == 0
        || !n.is_multiple_of(3)
        || atom >= n / 3
        || k.len() != r.checked_mul(r).ok_or(LiftedLogdetError::Shape)?
        || m_new.len() != n
        || x0.len() != n
        || h0.len() != n
        || he0.len() != n
        || shifted_inv.len() != n * n
    {
        return Err(LiftedLogdetError::Shape);
    }
    if !shift_t.is_finite()
        || shift_t <= 0.0
        || !delta_mass.is_finite()
        || delta_mass == 0.0
        || !rel_tol.is_finite()
        || rel_tol <= 0.0
    {
        return Err(LiftedLogdetError::InvalidValue);
    }

    // O(n) check with cached baseline action (h0, he0).
    let mut best_cert = temple_negative_mode_cert(m_new, x0, h0, he0)?;
    if best_cert.relative_ok(rel_tol) {
        return Ok(WoodburyUpdateResult {
            cert: best_cert,
            vector: x0.to_vec(),
            iterations: 0,
            converged: true,
        });
    }

    let a = 3 * atom;
    // Extract 3x3 Woodbury core S = inv[a..a+3, a..a+3] + (1 / (t * delta)) I.
    let mut s = [0.0f64; 9];
    let inv_td = 1.0 / (shift_t * delta_mass);
    if !inv_td.is_finite() {
        return Err(LiftedLogdetError::InvalidValue);
    }
    for i in 0..3 {
        for j in 0..3 {
            let mut v = shifted_inv[(a + i) * n + (a + j)];
            if i == j {
                v += inv_td;
            }
            if delta_mass < 0.0 {
                v = -v;
            }
            s[i * 3 + j] = v;
        }
    }
    let Some(u3) = cholesky_upper_propose(&s, 3) else {
        return Ok(WoodburyUpdateResult {
            cert: best_cert,
            vector: x0.to_vec(),
            iterations: 0,
            converged: false,
        });
    };

    let mut x = x0.to_vec();
    let mut rhs = vec![0.0f64; n];
    let mut y = vec![0.0f64; n];

    for it in 1..=max_iters {
        for i in 0..n {
            rhs[i] = m_new[i] * x[i];
        }
        // y = shifted_inv * rhs
        for i in 0..n {
            let row = &shifted_inv[i * n..(i + 1) * n];
            let mut acc = 0.0f64;
            for j in 0..n {
                acc += row[j] * rhs[j];
            }
            y[i] = acc;
        }
        // Solve (U3^T U3) c = y[a..a+3]
        let mut c = [y[a], y[a + 1], y[a + 2]];
        // Forward solve U3^T w = c
        c[0] /= u3[0];
        c[1] = (c[1] - u3[1] * c[0]) / u3[4];
        c[2] = (c[2] - u3[2] * c[0] - u3[5] * c[1]) / u3[8];
        // Backward solve U3 z = w
        c[2] /= u3[8];
        c[1] = (c[1] - u3[5] * c[2]) / u3[4];
        c[0] = (c[0] - u3[1] * c[1] - u3[2] * c[2]) / u3[0];
        if delta_mass < 0.0 {
            c[0] = -c[0];
            c[1] = -c[1];
            c[2] = -c[2];
        }

        let mut max_abs = 0.0f64;
        for i in 0..n {
            let vi = y[i]
                - (shifted_inv[i * n + a] * c[0]
                    + shifted_inv[i * n + a + 1] * c[1]
                    + shifted_inv[i * n + a + 2] * c[2]);
            x[i] = vi;
            max_abs = max_abs.max(abs_f64(vi));
        }
        if !(max_abs > 0.0 && max_abs.is_finite()) {
            return Ok(WoodburyUpdateResult {
                cert: best_cert,
                vector: x0.to_vec(),
                iterations: it,
                converged: false,
            });
        }
        let inv_max = 1.0 / max_abs;
        for v in &mut x {
            *v *= inv_max;
        }
        let (hx, hex) = anchored_action_bound(k, r, &x)?;
        if let Ok(cert) = temple_negative_mode_cert(m_new, &x, &hx, &hex) {
            best_cert = cert;
            if cert.relative_ok(rel_tol) {
                return Ok(WoodburyUpdateResult {
                    cert,
                    vector: x,
                    iterations: it,
                    converged: true,
                });
            }
        }
    }

    Ok(WoodburyUpdateResult {
        cert: best_cert,
        vector: x,
        iterations: max_iters,
        converged: false,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lifted_logdet_spd_and_index_one_agree_with_f128_ldl() {
        // 3x3 SPD matrix: diag(4, 5, 6) + symmetric off-diagonals.
        let k_spd = [4.0, 0.5, -0.25, 0.5, 5.0, 0.5, -0.25, 0.5, 6.0];
        let u0 = [0.0, 0.0, 0.0];
        let lift_spd = lifted_logdet(&k_spd, 3, &u0, 0.0, true).unwrap();
        let ref_spd = certified_logdet_f128(&k_spd, 3).unwrap();
        assert_eq!(lift_spd.negative, 0);
        assert_eq!(ref_spd.negative, 0);
        assert!(lift_spd.log_abs_det.lo <= ref_spd.log_abs_det.hi);
        assert!(ref_spd.log_abs_det.lo <= lift_spd.log_abs_det.hi);
        assert!(lift_spd.log_abs_det.hi - lift_spd.log_abs_det.lo < 1e-11);

        // 3x3 index-one matrix: diag(-2, 4, 5) + small coupling.
        let k_sad = [-2.0, 0.25, -0.125, 0.25, 4.0, 0.25, -0.125, 0.25, 5.0];
        let u = [1.0, 0.0, 0.0];
        let lift_sad = lifted_logdet(&k_sad, 3, &u, 4.0, true).unwrap();
        let ref_sad = certified_logdet_f128(&k_sad, 3).unwrap();
        assert_eq!(lift_sad.negative, 1);
        assert_eq!(ref_sad.negative, 1);
        assert!(lift_sad.delta_hi < 0.0);
        assert!(lift_sad.log_abs_det.lo <= ref_sad.log_abs_det.hi);
        assert!(ref_sad.log_abs_det.lo <= lift_sad.log_abs_det.hi);
        assert!(lift_sad.log_abs_det.hi - lift_sad.log_abs_det.lo < 1e-11);
    }

    #[test]
    fn temple_negative_mode_and_woodbury_update_certify_anchored_model() {
        // 2-atom anchored model (n = 6, r = 3): one unstable x-mode, two stable y,z modes.
        let k = [-3.0, 0.1, 0.0, 0.1, 5.0, 0.2, 0.0, 0.2, 6.0];
        let h_mat = build_anchored_model_matrix(&k, 3).unwrap();
        let m0 = [63.0; 6];
        // Initial trial mode close to negative eigenvector [1, 0, 0, -1, 0, 0]
        let x_init = [1.0, -0.01, 0.0, -1.0, 0.01, 0.0];
        let (h0, he0) = anchored_action_bound(&k, 3, &x_init).unwrap();
        let base_cert = temple_negative_mode_cert(&m0, &x_init, &h0, &he0).unwrap();
        assert!(base_cert.lo > 0.0 && base_cert.hi >= base_cert.lo);

        // Shift and prepare Woodbury inverse.
        let shift_t = base_cert.hi * 3.0;
        let inv = woodbury_shifted_inverse(&h_mat, &m0, shift_t, 6).unwrap();

        // Substitute atom 0 from 63 -> 65.
        let mut m1 = m0;
        m1[0] = 65.0;
        m1[1] = 65.0;
        m1[2] = 65.0;
        let upd = woodbury_rank3_update_mode(
            &k, 3, &m1, &x_init, &h0, &he0, &inv, shift_t, 0, 2.0, 1e-10, 20,
        )
        .unwrap();
        assert!(upd.converged);
        assert!(upd.cert.relative_ok(1e-10));
        // Ratio against baseline should be strictly enclosed and < 1 (heavier atom slows mode).
        let ratio = upd.cert.ratio_interval(base_cert);
        assert!(ratio.lo > 0.9 && ratio.hi < 1.0);
    }

    #[test]
    fn rejects_nonsymmetric_and_indefinite_without_lift() {
        let nonsym = [1.0, 2.0, 3.0, 4.0];
        assert_eq!(
            lifted_logdet(&nonsym, 2, &[0.0, 0.0], 0.0, true),
            Err(LiftedLogdetError::NotSymmetric)
        );
        let indef = [-1.0, 0.0, 0.0, 2.0];
        assert_eq!(
            lifted_logdet(&indef, 2, &[0.0, 0.0], 0.0, true),
            Err(LiftedLogdetError::NotCertified)
        );
    }
}
