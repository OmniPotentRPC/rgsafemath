// MIT License
// Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>

//! Goal-certified posterior error intervals for SPD linear systems (`K >= D > 0`).
//!
//! Given a symmetric positive-definite covariance matrix `K` bounded below in
//! Loewner order by a known diagonal noise floor `D = diag(d_1, ..., d_n) > 0`,
//! right-hand sides `B = [y, k_*1, ..., k_*q]`, and approximate solves `X`
//! produced by any preconditioner (for example a coarse Ozaki-II Cholesky
//! factor), define the exact residual `R = B - K X`, the quadratic form
//! `T = B^T X + X^T B - X^T K X`, and the residual Gram upper bound
//! `U = R^T D^{-1} R`.
//!
//! In exact arithmetic:
//! `B^T K^{-1} B = T + Z`, where `Z = R^T K^{-1} R` satisfies `0 <= Z <= U`.
//! Writing `Z = U^{1/2} S U^{1/2}` with `0 <= S <= I`, the extreme eigenvalues
//! of `(a b^T + b a^T) / 2` yield the sharp entrywise Loewner interval:
//! - Posterior mean `y^T K^{-1} k_*j`: centered at `T_{0,j} + U_{0,j} / 2` with
//!   half-width `sqrt(U_{0,0} * U_{j,j}) / 2` (half as wide as plain residual
//!   Cauchy--Schwarz `sqrt(U_{0,0} * U_{j,j})`).
//! - Posterior variance `k_{**,j} - k_*j^T K^{-1} k_*j`: lies in
//!   `[k_{**,j} - T_{j,j} - U_{j,j}, k_{**,j} - T_{j,j}]` (width `U_{j,j}`).
//!
//! Here `R = B - K X` is evaluated via [`crate::exact::gemm_exact_residual`]
//! (one nearest-even rounding of the exact residual). The returned center and
//! half-width are an outward enclosure of the sharp interval. Each nonzero
//! residual entry is widened by one ulp before it
//! enters `T` or `U`. A zero stays zero in a column where it must be the exact
//! residual. In other columns it can stand for a residual below `2^-1074`, and
//! then it is widened too. Products, sums, reciprocals, and
//! square roots then round away from the interior. A NaN bound becomes
//! [`GoalCertError::NonFinite`]. An infinite width is returned and stays unfinished.
//!
//! # The noise floor
//!
//! The intervals are right only if `K >= D`, so if no eigenvalue of `K - D` is negative. Each call
//! looks for a vector that refutes this. It tries the unit vectors and the columns of `X`, which
//! are rich in the eigenvectors of `K` with small eigenvalues. A floor that is refuted gives
//! [`GoalCertError::InvalidNoiseFloor`]. One that passes is not proven.
//!
//! For `K = K_0 + N` with a covariance matrix `K_0` and the noise `N`, the floor `N` itself can be
//! wrong, because `K_0` and the sum are rounded. A value can then lie outside of its interval by a
//! small part of the width. If the entries of `K` are right to a few units of roundoff `u`, a floor
//! that is lower than `N` by a few `n u` times the largest of them has no such fault. The
//! intervals are almost the same. [`crate::proves_positive_definite`] proves a floor `s I` with the
//! shift `-s`, and [`crate::proves_noise_floor`] proves any diagonal floor `D` without rounding
//! error in `K_jj - d_j`.
//!
//! A matrix `K` that is not symmetric stands for `(K + K^T) / 2`, and what differs in `K X` widens
//! the intervals.

use crate::cert::decode_f64;
use crate::eft::{dot2, gemv_dot2_colmajor, unit_roundoff};
use crate::eig_cert::{add_skew, is_symmetric};
use crate::environment::in_default;
use crate::exact::{DenseResidualError, gemm_exact_residual, gemm_exact_residual_colmajor};
use alloc::{vec, vec::Vec};

/// Errors returned by [`goal_cert_gp_posterior`] and [`goal_cert_pcg_refine`].
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum GoalCertError {
    /// Matrix or vector dimension mismatch.
    Shape,
    /// An entry of the noise floor is not finite and positive, or a vector proves that `K - D` has
    /// a negative eigenvalue.
    InvalidNoiseFloor,
    /// Non-finite matrix, RHS, or iterate entry.
    NonFinite,
    /// Lower-triangular coarse factor has a non-positive or non-finite diagonal
    /// pivot. `idx` is the 0-based column of the first such pivot.
    PivotBreakdown(usize),
}

impl core::fmt::Display for GoalCertError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::Shape => f.write_str("incompatible dimensions for goal-certified posterior"),
            Self::InvalidNoiseFloor => f.write_str(
                "noise floor must be positive, finite and nowhere above the covariance matrix",
            ),
            Self::NonFinite => f.write_str("goal-certified posterior requires finite inputs"),
            Self::PivotBreakdown(idx) => f.write_fmt(format_args!(
                "coarse factor pivot breakdown at column {idx}"
            )),
        }
    }
}

impl core::error::Error for GoalCertError {}

/// Posterior enclosure returned by [`goal_cert_gp_posterior`].
///
/// Same value as [`GoalCertResult`]. The name is the one used by the
/// goal-certified PCG driver.
pub type GoalCertGpBounds = GoalCertResult;

/// Selective PCG refinement of a coarse factor, stopped by the Loewner rule.
#[derive(Clone, Debug)]
pub struct GoalCertRefineResult {
    /// Outward posterior bounds at the refined iterate.
    pub bounds: GoalCertGpBounds,
    /// Preconditioned CG steps actually performed.
    pub rounds_used: usize,
    /// Active-column updates across those rounds (retired columns are not counted).
    pub column_updates: usize,
    /// Every query meets `(tau_mu, tau_var)`.
    pub converged: bool,
}

/// Certified posterior mean and variance enclosures for `q` held-out query columns.
#[derive(Clone, Debug)]
pub struct GoalCertResult {
    /// Number of query columns `q = cols(B) - 1`.
    pub num_queries: usize,
    /// Outward midpoint of the sharp mean interval for query `j`.
    pub mean_center: Vec<f64>,
    /// Outward half-width of that mean interval.
    pub mean_half_width: Vec<f64>,
    /// Outward lower endpoint of the variance interval for query `j`.
    pub var_lo: Vec<f64>,
    /// Outward upper endpoint of the variance interval for query `j`.
    pub var_hi: Vec<f64>,
    /// Outward width of the variance interval for query `j`.
    pub var_width: Vec<f64>,
    /// Single-rounding residual matrix `R = B - K X` (`n x (q + 1)`, row-major).
    pub residual: Vec<f64>,
    /// Upper bound on `U_{c,c} = sum_i R_{i,c}^2 / d_i` for all `q + 1` columns.
    pub u_diag: Vec<f64>,
}

impl GoalCertResult {
    /// Worst mean half-width across all query outputs.
    #[must_use]
    pub fn max_mean_half_width(&self) -> f64 {
        let mut acc = 0.0f64;
        for &w in &self.mean_half_width {
            if w.is_nan() {
                return w;
            }
            if w > acc {
                acc = w;
            }
        }
        acc
    }

    /// Worst variance interval width across all query outputs.
    #[must_use]
    pub fn max_var_width(&self) -> f64 {
        let mut acc = 0.0f64;
        for &w in &self.var_width {
            if w.is_nan() {
                return w;
            }
            if w > acc {
                acc = w;
            }
        }
        acc
    }

    /// Indices `j in 0..num_queries` whose mean or variance interval still exceeds
    /// `(mean_tol, var_tol)` and therefore require selective PCG refinement.
    /// A non-finite width is unfinished.
    #[must_use]
    pub fn unfinished_queries(&self, mean_tol: f64, var_tol: f64) -> Vec<usize> {
        let mut out = Vec::new();
        for j in 0..self.num_queries {
            let mean_open =
                !(self.mean_half_width[j].is_finite() && self.mean_half_width[j] <= mean_tol);
            let var_open = !(self.var_width[j].is_finite() && self.var_width[j] <= var_tol);
            if mean_open || var_open {
                out.push(j);
            }
        }
        out
    }
}

/// What is known about `K` and its noise floor `D` before `X` is.
struct Floor<'a> {
    d: &'a [f64],
    /// Bounds of each `1 / d_i` from below and from above.
    inverse: [Vec<f64>; 2],
    /// Whether `K` is symmetric.
    symmetric: bool,
}

impl<'a> Floor<'a> {
    fn new(k_mat: &[f64], d: &'a [f64]) -> Result<Self, GoalCertError> {
        if d.iter().any(|&d| !d.is_finite() || d <= 0.0) {
            return Err(GoalCertError::InvalidNoiseFloor);
        }
        Ok(Self {
            d,
            inverse: [inv_down, inv_up].map(|bound| d.iter().map(|&d| bound(d)).collect()),
            symmetric: is_symmetric(k_mat, d.len()),
        })
    }

    /// Whether `x` proves that `K - D` has a negative eigenvalue. `x^T K x` is `x^T b - x^T r`, and
    /// both are given in bounds.
    fn is_refuted(&self, x: &[f64], xb: (f64, f64), xr: (f64, f64)) -> bool {
        // The square of a number that is left out here could lose digits.
        let term = |x: f64, d: f64| {
            let x = if x.abs() < pow2(-500) { 0.0 } else { x };
            d * (x * x)
        };
        let mut sums = [0.0; 8];
        for (x, d) in x.chunks(8).zip(self.d.chunks(8)) {
            for (sum, (&x, &d)) in sums.iter_mut().zip(x.iter().zip(d)) {
                *sum += term(x, d);
            }
        }
        let sum: f64 = sums.iter().sum();
        // No term is negative, and none has more than `n + 16` roundings. A product that
        // underflows is too large by less than `2^-1074`.
        let n = x.len() as f64;
        let least = mul_down(sum, 1.0 - (n + 20.0) * unit_roundoff());
        let least = add_down(least, -n * f64::from_bits(1));
        sum < f64::INFINITY && add_up(xb.1, -xr.0) < least
    }
}

/// `k_mat` can have its entries by rows or by columns.
#[inline]
fn eval_bounds_from_cols<'a>(
    k_mat: &[f64],
    floor: &Floor<'_>,
    k_star_diag: &[f64],
    b_col: impl Fn(usize) -> &'a [f64],
    x_col: impl Fn(usize) -> &'a [f64],
    r_col: impl Fn(usize) -> &'a [f64],
    exact_zeros: &[bool],
) -> Result<GoalCertResult, GoalCertError> {
    let (n, m_rhs) = (floor.d.len(), exact_zeros.len());
    let q = m_rhs - 1;
    if (0..n).any(|i| k_mat[i * n + i] < floor.d[i]) {
        return Err(GoalCertError::InvalidNoiseFloor);
    }
    let mut skew = Vec::new();
    if !floor.symmetric {
        skew.resize(n * m_rhs, 0.0);
        for (c, skew) in skew.chunks_exact_mut(n).enumerate() {
            add_skew(k_mat, x_col(c), 0.5, skew);
        }
        if skew.contains(&f64::INFINITY) {
            return Err(GoalCertError::NonFinite);
        }
    }
    let r_col = |c: usize| Residual {
        rounded: r_col(c),
        exact_zeros: exact_zeros[c],
        skew: skew.get(c * n..(c + 1) * n),
    };
    // `x^T b` and `x^T r` of each column.
    let mut forms = Vec::with_capacity(m_rhs);
    for c in 0..m_rhs {
        let x = x_col(c);
        let form = [dot_bounds(b_col(c), x), dot_xr(x, r_col(c))];
        if floor.is_refuted(x, form[0], form[1]) {
            return Err(GoalCertError::InvalidNoiseFloor);
        }
        forms.push(form);
    }
    let mut u_diag = vec![0.0f64; m_rhs];
    for (c, slot) in u_diag.iter_mut().enumerate().take(m_rhs) {
        *slot = gram_up(r_col(c), floor);
    }

    let mut mean_center = Vec::with_capacity(q);
    let mut mean_half_width = Vec::with_capacity(q);
    let mut var_lo = Vec::with_capacity(q);
    let mut var_hi = Vec::with_capacity(q);
    let mut var_width = Vec::with_capacity(q);

    let b0 = b_col(0);
    let x0 = x_col(0);
    let r0 = r_col(0);

    for (j, &kss) in k_star_diag.iter().enumerate().take(q) {
        let col = j + 1;
        let bc = b_col(col);
        let xc = x_col(col);
        let rc = r_col(col);
        let t_0j = half_b(sum_b(
            sum_b(dot_bounds(b0, xc), dot_xr(x0, rc)),
            sum_b(dot_bounds(bc, x0), dot_xr(xc, r0)),
        ));
        let u_0j = cross_bounds(r0, rc, floor);
        let u_jj = u_diag[col];
        let t_jj = sum_b(forms[col][0], forms[col][1]);
        let rad = radius_up(u_diag[0], u_jj);
        let mean_lo = add_down(add_down(t_0j.0, half_down(u_0j.0)), -rad);
        let mean_hi = add_up(add_up(t_0j.1, half_up(u_0j.1)), rad);
        let (center, half) = enclose(mean_lo, mean_hi);
        let v_hi = add_up(kss, -t_jj.0);
        let v_lo = add_down(add_down(kss, -t_jj.1), -u_jj);
        let width = add_up(v_hi, -v_lo);
        mean_center.push(center);
        mean_half_width.push(half);
        var_lo.push(v_lo);
        var_hi.push(v_hi);
        var_width.push(width);
    }
    if mean_center.iter().any(|v| v.is_nan())
        || mean_half_width.iter().any(|v| v.is_nan())
        || var_lo.iter().any(|v| v.is_nan())
        || var_hi.iter().any(|v| v.is_nan())
        || var_width.iter().any(|v| v.is_nan())
        || u_diag.iter().any(|v| v.is_nan())
    {
        return Err(GoalCertError::NonFinite);
    }

    Ok(GoalCertResult {
        num_queries: q,
        mean_center,
        mean_half_width,
        var_lo,
        var_hi,
        var_width,
        residual: Vec::new(),
        u_diag,
    })
}

/// Evaluate an outward enclosure of the sharp Loewner posterior bounds for an
/// approximate solve `X ~ K^{-1} B` under `K >= diag(noise_floor) > 0`.
///
/// Layouts (all row-major):
/// - `k_mat`: `n x n` symmetric covariance matrix `K`
/// - `b_mat`: `n x m_rhs` RHS matrix `[y, k_*1, ..., k_*q]` (`m_rhs = q + 1 >= 2`)
/// - `x_mat`: `n x m_rhs` approximate solution matrix `X`
/// - `noise_floor`: length-`n` strictly positive diagonal lower bound `d_i`. The module
///   documentation tells how to choose it
/// - `k_star_diag`: length-`q` prior query self-covariances `k_{**,j}`
pub fn goal_cert_gp_posterior(
    k_mat: &[f64],
    b_mat: &[f64],
    x_mat: &[f64],
    noise_floor: &[f64],
    k_star_diag: &[f64],
    n: usize,
    m_rhs: usize,
) -> Result<GoalCertResult, GoalCertError> {
    if n == 0 || m_rhs < 2 {
        return Err(GoalCertError::Shape);
    }
    let q = m_rhs - 1;
    let Some(nn) = n.checked_mul(n) else {
        return Err(GoalCertError::Shape);
    };
    let Some(nm) = n.checked_mul(m_rhs) else {
        return Err(GoalCertError::Shape);
    };
    if k_mat.len() != nn
        || b_mat.len() != nm
        || x_mat.len() != nm
        || noise_floor.len() != n
        || k_star_diag.len() != q
    {
        return Err(GoalCertError::Shape);
    }
    in_default(|| {
        let floor = Floor::new(k_mat, noise_floor)?;
        posterior(k_mat, b_mat, x_mat, &floor, k_star_diag, n, m_rhs)
    })
}

fn posterior(
    k_mat: &[f64],
    b_mat: &[f64],
    x_mat: &[f64],
    floor: &Floor<'_>,
    k_star_diag: &[f64],
    n: usize,
    m_rhs: usize,
) -> Result<GoalCertResult, GoalCertError> {
    if k_star_diag.iter().any(|&v| !v.is_finite()) {
        return Err(GoalCertError::NonFinite);
    }

    // 1. Exact single-rounding residual R = B - K X (row-major n x m_rhs).
    let mut residual = vec![0.0f64; n * m_rhs];
    gemm_exact_residual(k_mat, x_mat, b_mat, n, n, m_rhs, &mut residual).map_err(|e| match e {
        DenseResidualError::Shape => GoalCertError::Shape,
        DenseResidualError::NonFinite => GoalCertError::NonFinite,
    })?;

    // Column slices of B, X, and the single-rounded residual.
    // T_{a,b} = 0.5 * ((B_a^T X_b + X_a^T R_b) + (B_b^T X_a + X_b^T R_a)),
    // with every product and sum rounded outward and every rounded r widened.
    let mut b_cols = vec![vec![0.0f64; n]; m_rhs];
    let mut x_cols = vec![vec![0.0f64; n]; m_rhs];
    let mut r_cols = vec![vec![0.0f64; n]; m_rhs];
    for i in 0..n {
        let row_off = i * m_rhs;
        for c in 0..m_rhs {
            let bij = b_mat[row_off + c];
            let xij = x_mat[row_off + c];
            let rij = residual[row_off + c];
            if !bij.is_finite() || !xij.is_finite() || !rij.is_finite() {
                return Err(GoalCertError::NonFinite);
            }
            b_cols[c][i] = bij;
            x_cols[c][i] = xij;
            r_cols[c][i] = rij;
        }
    }
    let exact_zeros = exact_zero_columns(&r_cols, &x_cols, |f| {
        for (row, values) in k_mat.chunks_exact(n).enumerate() {
            values.iter().for_each(|&v| f(row, v));
        }
    });

    let mut res = eval_bounds_from_cols(
        k_mat,
        floor,
        k_star_diag,
        |c| &b_cols[c],
        |c| &x_cols[c],
        |c| &r_cols[c],
        &exact_zeros,
    )?;
    res.residual = residual;
    Ok(res)
}

/// Evaluate an outward enclosure of the sharp Loewner posterior bounds for
/// **column-major** `K`, `B`, and `X` without any transpose or column-copy overhead.
///
/// Layouts (all column-major):
/// - `k_mat_cm`: `n x n` symmetric covariance matrix `K`
/// - `b_mat_cm`: `n x m_rhs` RHS matrix `[y, k_*1, ..., k_*q]` (`m_rhs = q + 1 >= 2`)
/// - `x_mat_cm`: `n x m_rhs` approximate solution matrix `X`
/// - `noise_floor`: length-`n` strictly positive diagonal lower bound `d_i`. The module
///   documentation tells how to choose it
/// - `k_star_diag`: length-`q` prior query self-covariances `k_{**,j}`
///
/// The returned `GoalCertResult::residual` is column-major `n x m_rhs`.
pub fn goal_cert_gp_posterior_colmajor(
    k_mat_cm: &[f64],
    b_mat_cm: &[f64],
    x_mat_cm: &[f64],
    noise_floor: &[f64],
    k_star_diag: &[f64],
    n: usize,
    m_rhs: usize,
) -> Result<GoalCertResult, GoalCertError> {
    if n == 0 || m_rhs < 2 {
        return Err(GoalCertError::Shape);
    }
    let q = m_rhs - 1;
    let Some(nn) = n.checked_mul(n) else {
        return Err(GoalCertError::Shape);
    };
    let Some(nm) = n.checked_mul(m_rhs) else {
        return Err(GoalCertError::Shape);
    };
    if k_mat_cm.len() != nn
        || b_mat_cm.len() != nm
        || x_mat_cm.len() != nm
        || noise_floor.len() != n
        || k_star_diag.len() != q
    {
        return Err(GoalCertError::Shape);
    }
    in_default(|| {
        let floor = Floor::new(k_mat_cm, noise_floor)?;
        posterior_colmajor(k_mat_cm, b_mat_cm, x_mat_cm, &floor, k_star_diag, n, m_rhs)
    })
}

fn posterior_colmajor(
    k_mat_cm: &[f64],
    b_mat_cm: &[f64],
    x_mat_cm: &[f64],
    floor: &Floor<'_>,
    k_star_diag: &[f64],
    n: usize,
    m_rhs: usize,
) -> Result<GoalCertResult, GoalCertError> {
    if k_star_diag.iter().any(|&v| !v.is_finite()) {
        return Err(GoalCertError::NonFinite);
    }

    // 1. Exact single-rounding column-major residual R = B - K X via transpose duality.
    let mut residual_cm = vec![0.0f64; n * m_rhs];
    gemm_exact_residual_colmajor(k_mat_cm, x_mat_cm, b_mat_cm, n, n, m_rhs, &mut residual_cm)
        .map_err(|e| match e {
            DenseResidualError::Shape => GoalCertError::Shape,
            DenseResidualError::NonFinite => GoalCertError::NonFinite,
        })?;
    if residual_cm.iter().any(|v| !v.is_finite()) {
        return Err(GoalCertError::NonFinite);
    }

    let r_cols: Vec<&[f64]> = residual_cm.chunks_exact(n).collect();
    let x_cols: Vec<&[f64]> = x_mat_cm.chunks_exact(n).collect();
    let exact_zeros = exact_zero_columns(&r_cols, &x_cols, |f| {
        for values in k_mat_cm.chunks_exact(n) {
            values.iter().enumerate().for_each(|(row, &v)| f(row, v));
        }
    });

    // 2. Borrow contiguous columns directly (zero transpose copies!).
    let mut res = eval_bounds_from_cols(
        k_mat_cm,
        floor,
        k_star_diag,
        |c| &b_mat_cm[c * n..(c + 1) * n],
        |c| &x_mat_cm[c * n..(c + 1) * n],
        |c| &residual_cm[c * n..(c + 1) * n],
        &exact_zeros,
    )?;
    res.residual = residual_cm;
    Ok(res)
}

#[inline]
fn sqrt_nonneg(x: f64) -> f64 {
    if x <= 0.0 {
        return 0.0;
    }
    crate::siam::sqrt_f64(x)
}

/// A column of the rounded residual.
#[derive(Clone, Copy)]
struct Residual<'a> {
    rounded: &'a [f64],
    /// Every zero of the column is the exact residual, not one that underflowed.
    exact_zeros: bool,
    /// For a `K` that is not symmetric, how far each entry can be from the residual of
    /// `(K + K^T) / 2`.
    skew: Option<&'a [f64]>,
}

impl Residual<'_> {
    /// Encloses entry `i` of the residual of `(K + K^T) / 2`.
    #[inline(always)]
    fn of_symmetric_part(&self, i: usize) -> (f64, f64) {
        let (lo, hi) = widen_rn(self.rounded[i], self.exact_zeros);
        match self.skew {
            Some(skew) => (add_down(lo, -skew[i]), add_up(hi, skew[i])),
            None => (lo, hi),
        }
    }
}

/// Exponent of the lowest set bit of a finite number, or `None` for a zero.
fn lowest_bit(x: f64) -> Option<i32> {
    let (_, significand, exp) = decode_f64(x);
    (significand != 0).then(|| exp + significand.trailing_zeros() as i32)
}

/// For each column, whether every zero in the rounded residual `B - K X` is exact.
///
/// An entry of `B` is a multiple of `2^-1074`. If the products of the entry are too, then so is
/// the residual, and it rounds to zero only if it is zero. `each_k` calls its argument with the
/// row and the value of every entry of `K`.
fn exact_zero_columns<C: AsRef<[f64]>>(
    r_cols: &[C],
    x_cols: &[C],
    each_k: impl Fn(&mut dyn FnMut(usize, f64)),
) -> Vec<bool> {
    let mut exact = vec![true; r_cols.len()];
    if r_cols.iter().all(|r| !r.as_ref().contains(&0.0)) {
        return exact;
    }
    let mut k_low: Vec<Option<i32>> = vec![None; r_cols[0].as_ref().len()];
    each_k(&mut |row, v| {
        if let Some(bit) = lowest_bit(v) {
            k_low[row] = Some(k_low[row].map_or(bit, |low| low.min(bit)));
        }
    });
    for (slot, (r, x)) in exact.iter_mut().zip(r_cols.iter().zip(x_cols)) {
        let Some(x_low) = x.as_ref().iter().filter_map(|&v| lowest_bit(v)).min() else {
            continue;
        };
        *slot = r
            .as_ref()
            .iter()
            .zip(&k_low)
            .all(|(&r, k)| r != 0.0 || k.is_none_or(|k| k + x_low >= -1074));
    }
    exact
}

// Outward rounding of the sharp Loewner interval. A nonzero residual entry
// is widened by one ulp first. An exact zero stays zero, so a column of exact
// zeros keeps a zero width.
#[inline(always)]
fn next_up(x: f64) -> f64 {
    if x.is_nan() || x == f64::INFINITY {
        return x;
    }
    if x == 0.0 {
        return f64::from_bits(1);
    }
    let bits = x.to_bits();
    if x > 0.0 {
        f64::from_bits(bits + 1)
    } else {
        f64::from_bits(bits - 1)
    }
}
#[inline(always)]
fn next_down(x: f64) -> f64 {
    if x.is_nan() || x == f64::NEG_INFINITY {
        return x;
    }
    if x == 0.0 {
        return -f64::from_bits(1);
    }
    let bits = x.to_bits();
    if x < 0.0 {
        f64::from_bits(bits + 1)
    } else {
        f64::from_bits(bits - 1)
    }
}
#[inline(always)]
fn two_sum(a: f64, b: f64) -> (f64, f64) {
    let s = a + b;
    let bp = s - a;
    let ap = s - bp;
    let db = b - bp;
    let da = a - ap;
    (s, da + db)
}
#[inline(always)]
fn add_up(a: f64, b: f64) -> f64 {
    if a.is_nan() || b.is_nan() {
        return f64::NAN;
    }
    if !a.is_finite() || !b.is_finite() {
        let s = a + b;
        return if s == f64::NEG_INFINITY { -f64::MAX } else { s };
    }
    let (s, e) = two_sum(a, b);
    if s == f64::INFINITY {
        return s;
    }
    if s == f64::NEG_INFINITY {
        return -f64::MAX;
    }
    // Next to the largest number, `e` can be a NaN.
    if e <= 0.0 { s } else { next_up(s) }
}
#[inline(always)]
fn add_down(a: f64, b: f64) -> f64 {
    if a.is_nan() || b.is_nan() {
        return f64::NAN;
    }
    if !a.is_finite() || !b.is_finite() {
        let s = a + b;
        return if s == f64::INFINITY { f64::MAX } else { s };
    }
    let (s, e) = two_sum(a, b);
    if s == f64::INFINITY {
        return f64::MAX;
    }
    if s == f64::NEG_INFINITY {
        return s;
    }
    if e >= 0.0 { s } else { next_down(s) }
}
#[inline(always)]
fn product_residual_trusted(a: f64, b: f64) -> bool {
    if a == 0.0 || b == 0.0 {
        return true;
    }
    if !a.is_normal() || !b.is_normal() {
        return false;
    }
    let ea = floor_log2(a.abs());
    let eb = floor_log2(b.abs());
    ea + eb >= -970
}
#[inline(always)]
fn mul_up(a: f64, b: f64) -> f64 {
    if a.is_nan() || b.is_nan() {
        return f64::NAN;
    }
    if !a.is_finite() || !b.is_finite() {
        return a * b;
    }
    let p = a * b;
    if p == f64::INFINITY {
        return p;
    }
    if p == f64::NEG_INFINITY {
        return -f64::MAX;
    }
    let e = crate::eft::fma_f64(a, b, -p);
    // A flushed residual is not the exact product error. next_up(p)
    // still bounds a finite correctly rounded product.
    if e > 0.0 || (e == 0.0 && !product_residual_trusted(a, b)) {
        next_up(p)
    } else {
        p
    }
}
#[inline(always)]
fn mul_down(a: f64, b: f64) -> f64 {
    if a.is_nan() || b.is_nan() {
        return f64::NAN;
    }
    if !a.is_finite() || !b.is_finite() {
        return a * b;
    }
    let p = a * b;
    if p == f64::INFINITY {
        return f64::MAX;
    }
    if p == f64::NEG_INFINITY {
        return p;
    }
    let e = crate::eft::fma_f64(a, b, -p);
    if e < 0.0 || (e == 0.0 && !product_residual_trusted(a, b)) {
        next_down(p)
    } else {
        p
    }
}
fn sqrt_is_upper(y: f64, x: f64) -> bool {
    if !y.is_finite() {
        return y > 0.0;
    }
    if y <= 0.0 {
        return false;
    }
    let ey = floor_log2(y);
    let mut k = -ey;
    if k.saturating_mul(2) > 1022 {
        k = 511;
    } else if k.saturating_mul(2) < -1022 {
        k = -511;
    }
    let z = y * pow2(k);
    let xs = x * pow2(k.saturating_mul(2));
    if !z.is_finite() || !xs.is_finite() || z <= 0.0 || xs <= 0.0 {
        return false;
    }
    let ez = floor_log2(z);
    let exs = floor_log2(xs);
    // Keep the scaled square inside the band where no_std FMA matches IEEE.
    if !(-479..=479).contains(&ez) || !(-479..=479).contains(&exs) {
        return false;
    }
    crate::eft::fma_f64(z, z, -xs) >= 0.0
}
fn sqrt_up(x: f64) -> f64 {
    if x == 0.0 {
        return 0.0;
    }
    if x < 0.0 || x.is_nan() {
        return f64::NAN;
    }
    if x.is_infinite() {
        return f64::INFINITY;
    }
    let mut y = sqrt_nonneg(x);
    if y <= 0.0 || y.is_nan() {
        y = x;
    }
    // A correctly rounded square root is at most 1 ulp low. The scaled
    // Newton seed is brought into that range. A flushed residual is not proof.
    for _ in 0..4 {
        if !y.is_finite() {
            return f64::INFINITY;
        }
        if sqrt_is_upper(y, x) {
            return y;
        }
        y = next_up(y);
    }
    f64::INFINITY
}
#[inline(always)]
fn half_up(x: f64) -> f64 {
    if !x.is_finite() {
        return x;
    }
    let p = x * 0.5;
    if p + p == x { p } else { next_up(p) }
}
#[inline(always)]
fn half_down(x: f64) -> f64 {
    if !x.is_finite() {
        return x;
    }
    let p = x * 0.5;
    if p + p == x { p } else { next_down(p) }
}
#[inline(always)]
fn reciprocal_fma_trusted(_d: f64, _inv: f64) -> bool {
    // Both std hardware FMA and no_std software_fma compute the exact IEEE-754
    // fused multiply-add across the entire binary64 exponent range.
    true
}
#[inline(always)]
fn inv_up(d: f64) -> f64 {
    let inv = 1.0 / d;
    if !inv.is_finite() {
        return f64::INFINITY;
    }
    let err = crate::eft::fma_f64(d, inv, -1.0);
    if !reciprocal_fma_trusted(d, inv) || err < 0.0 {
        next_up(inv)
    } else {
        inv
    }
}
#[inline(always)]
fn inv_down(d: f64) -> f64 {
    let inv = 1.0 / d;
    if !inv.is_finite() {
        // The real reciprocal is finite and strictly past the largest
        // finite float, so +inf is not a lower bound.
        return if d > 0.0 { f64::MAX } else { f64::NEG_INFINITY };
    }
    let err = crate::eft::fma_f64(d, inv, -1.0);
    if !reciprocal_fma_trusted(d, inv) || err > 0.0 {
        next_down(inv)
    } else {
        inv
    }
}
#[inline(always)]
fn floor_log2(x: f64) -> i32 {
    let b = x.to_bits() & 0x7fff_ffff_ffff_ffff;
    let exp = ((b >> 52) & 0x7ff) as i32;
    let frac = b & ((1u64 << 52) - 1);
    if exp == 0 {
        if frac == 0 {
            return i32::MIN / 4;
        }
        return 63 - (frac.leading_zeros() as i32) - 1074;
    }
    exp - 1023
}
fn pow2(exp: i32) -> f64 {
    if exp > 1023 {
        return f64::INFINITY;
    }
    if exp < -1074 {
        return 0.0;
    }
    if exp >= -1022 {
        f64::from_bits(((exp + 1023) as u64) << 52)
    } else {
        // subnormal 2^exp = 1 << (exp+1074) in the fraction field
        f64::from_bits(1u64 << (exp + 1074))
    }
}
/// Upper bound of `sum_i r_i^2 / d_i` over `zeros` residuals that underflowed,
/// so `|r_i| <= 2^-1075`, for `d_i >= d_min`.
fn zero_residual_u_up(zeros: u64, d_min: f64) -> f64 {
    if zeros == 0 || !d_min.is_finite() || d_min <= 0.0 {
        return 0.0;
    }
    let z_bits = 63 - zeros.leading_zeros() as i32;
    let d_exp = floor_log2(d_min);
    let exp = z_bits + 1 - 2150 - d_exp;
    if exp > 1023 {
        return f64::INFINITY;
    }
    pow2(exp.max(-1074))
}
/// Encloses the exact residual whose rounded value is `v`.
#[inline(always)]
fn widen_rn(v: f64, exact_zero: bool) -> (f64, f64) {
    if v == 0.0 && exact_zero {
        return (0.0, 0.0);
    }
    if !v.is_finite() {
        return (v, v);
    }
    (next_down(v), next_up(v))
}
#[inline(always)]
fn prod_bounds(a: f64, b: f64) -> (f64, f64) {
    (mul_down(a, b), mul_up(a, b))
}
#[inline(always)]
fn scale_interval(lo: f64, hi: f64, inv_lo: f64, inv_hi: f64) -> (f64, f64) {
    if lo == 0.0 && hi == 0.0 {
        return (0.0, 0.0);
    }
    let thi = if hi >= 0.0 {
        if inv_hi.is_finite() {
            mul_up(hi, inv_hi)
        } else if hi > 0.0 {
            f64::INFINITY
        } else {
            0.0
        }
    } else if inv_lo.is_finite() {
        mul_up(hi, inv_lo)
    } else {
        0.0
    };
    let tlo = if lo >= 0.0 {
        if inv_lo.is_finite() {
            mul_down(lo, inv_lo)
        } else if lo > 0.0 {
            f64::INFINITY
        } else {
            0.0
        }
    } else if inv_hi.is_finite() {
        mul_down(lo, inv_hi)
    } else {
        f64::NEG_INFINITY
    };
    (tlo, thi)
}
/// Upper bound of `r^2 / d` for `r` in the interval, with an upper bound of `1 / d`.
#[inline(always)]
fn term_up_interval(lo: f64, hi: f64, inv: f64) -> f64 {
    let a = mul_up(lo, lo);
    let b = mul_up(hi, hi);
    let sq = if a > b { a } else { b };
    if sq == 0.0 {
        return 0.0;
    }
    if !sq.is_finite() {
        return f64::INFINITY;
    }
    if !inv.is_finite() {
        return f64::INFINITY;
    }
    mul_up(sq, inv)
}
#[inline(always)]
fn gram_up_impl(r: Residual<'_>, floor: &Floor<'_>) -> f64 {
    let (d, inverse) = (floor.d, &floor.inverse[1]);
    let mut s = 0.0;
    let mut zeros = 0u64;
    let mut d_min = f64::INFINITY;
    for i in 0..d.len() {
        if r.rounded[i] == 0.0 && r.skew.is_none() {
            if r.exact_zeros {
                continue;
            }
            zeros += 1;
            if d[i] < d_min {
                d_min = d[i];
            }
            continue;
        }
        let (lo, hi) = r.of_symmetric_part(i);
        s = add_up(s, term_up_interval(lo, hi, inverse[i]));
    }
    if zeros > 0 {
        s = add_up(s, zero_residual_u_up(zeros, d_min));
    }
    s
}
#[cfg(all(feature = "std", target_arch = "x86_64", not(target_feature = "fma")))]
#[target_feature(enable = "fma")]
unsafe fn gram_up_fma(r: Residual<'_>, floor: &Floor<'_>) -> f64 {
    gram_up_impl(r, floor)
}
#[inline]
fn gram_up(r: Residual<'_>, floor: &Floor<'_>) -> f64 {
    #[cfg(all(feature = "std", target_arch = "x86_64", not(target_feature = "fma")))]
    if std::is_x86_feature_detected!("fma") {
        // Safety: runtime check confirmed hardware FMA.
        return unsafe { gram_up_fma(r, floor) };
    }
    gram_up_impl(r, floor)
}
/// Upper bound of `|r0 r1| / d` for rounded residuals, at least one of them zero, and whether a
/// zero is exact. The division comes first, because `2^-1074 / d` can be large.
fn cross_zero_up((v0, exact0): (f64, bool), (v1, exact1): (f64, bool), d: f64) -> f64 {
    if v0 == 0.0 && exact0 || v1 == 0.0 && exact1 {
        return 0.0;
    }
    if v0 == 0.0 && v1 == 0.0 {
        return zero_residual_u_up(1, d);
    }
    let other = next_up((v0 + v1).abs());
    mul_up(mul_up(other, inv_up(d)), f64::from_bits(1))
}
#[inline(always)]
fn cross_bounds_impl(r0: Residual<'_>, r1: Residual<'_>, floor: &Floor<'_>) -> (f64, f64) {
    let mut lo = 0.0;
    let mut hi = 0.0;
    for (i, &di) in floor.d.iter().enumerate() {
        let (v0, v1) = (r0.rounded[i], r1.rounded[i]);
        if (v0 == 0.0 || v1 == 0.0) && r0.skew.is_none() {
            let term = cross_zero_up((v0, r0.exact_zeros), (v1, r1.exact_zeros), di);
            lo = add_down(lo, -term);
            hi = add_up(hi, term);
            continue;
        }
        let (a0, b0) = r0.of_symmetric_part(i);
        let (a1, b1) = r1.of_symmetric_part(i);
        let mut plo = f64::INFINITY;
        let mut phi = f64::NEG_INFINITY;
        for &x in &[a0, b0] {
            for &y in &[a1, b1] {
                let (p0, p1) = prod_bounds(x, y);
                if p0 < plo {
                    plo = p0;
                }
                if p1 > phi {
                    phi = p1;
                }
            }
        }
        let (tlo, thi) = scale_interval(plo, phi, floor.inverse[0][i], floor.inverse[1][i]);
        lo = add_down(lo, tlo);
        hi = add_up(hi, thi);
    }
    (lo, hi)
}
#[cfg(all(feature = "std", target_arch = "x86_64", not(target_feature = "fma")))]
#[target_feature(enable = "fma")]
unsafe fn cross_bounds_fma(r0: Residual<'_>, r1: Residual<'_>, floor: &Floor<'_>) -> (f64, f64) {
    cross_bounds_impl(r0, r1, floor)
}
#[inline]
fn cross_bounds(r0: Residual<'_>, r1: Residual<'_>, floor: &Floor<'_>) -> (f64, f64) {
    #[cfg(all(feature = "std", target_arch = "x86_64", not(target_feature = "fma")))]
    if std::is_x86_feature_detected!("fma") {
        // Safety: runtime check confirmed hardware FMA.
        return unsafe { cross_bounds_fma(r0, r1, floor) };
    }
    cross_bounds_impl(r0, r1, floor)
}
#[inline(always)]
fn dot_bounds_impl(a: &[f64], b: &[f64]) -> (f64, f64) {
    let mut lo = 0.0;
    let mut hi = 0.0;
    for i in 0..a.len() {
        let (plo, phi) = prod_bounds(a[i], b[i]);
        lo = add_down(lo, plo);
        hi = add_up(hi, phi);
    }
    (lo, hi)
}
#[cfg(all(feature = "std", target_arch = "x86_64", not(target_feature = "fma")))]
#[target_feature(enable = "fma")]
unsafe fn dot_bounds_fma(a: &[f64], b: &[f64]) -> (f64, f64) {
    dot_bounds_impl(a, b)
}
#[inline]
fn dot_bounds(a: &[f64], b: &[f64]) -> (f64, f64) {
    #[cfg(all(feature = "std", target_arch = "x86_64", not(target_feature = "fma")))]
    if std::is_x86_feature_detected!("fma") {
        // Safety: runtime check confirmed hardware FMA.
        return unsafe { dot_bounds_fma(a, b) };
    }
    dot_bounds_impl(a, b)
}
#[inline(always)]
fn dot_xr_impl(x: &[f64], r: Residual<'_>) -> (f64, f64) {
    let mut lo = 0.0;
    let mut hi = 0.0;
    for (i, &xi) in x.iter().enumerate() {
        let (a, b) = widen_rn(r.rounded[i], r.exact_zeros);
        let (p0, p1) = prod_bounds(xi, a);
        let (q0, q1) = prod_bounds(xi, b);
        let plo = if p0 < q0 { p0 } else { q0 };
        let phi = if p1 > q1 { p1 } else { q1 };
        lo = add_down(lo, plo);
        hi = add_up(hi, phi);
    }
    (lo, hi)
}
#[cfg(all(feature = "std", target_arch = "x86_64", not(target_feature = "fma")))]
#[target_feature(enable = "fma")]
unsafe fn dot_xr_fma(x: &[f64], r: Residual<'_>) -> (f64, f64) {
    dot_xr_impl(x, r)
}
#[inline]
fn dot_xr(x: &[f64], r: Residual<'_>) -> (f64, f64) {
    #[cfg(all(feature = "std", target_arch = "x86_64", not(target_feature = "fma")))]
    if std::is_x86_feature_detected!("fma") {
        // Safety: runtime check confirmed hardware FMA.
        return unsafe { dot_xr_fma(x, r) };
    }
    dot_xr_impl(x, r)
}
fn sum_b(x: (f64, f64), y: (f64, f64)) -> (f64, f64) {
    (add_down(x.0, y.0), add_up(x.1, y.1))
}
fn half_b(x: (f64, f64)) -> (f64, f64) {
    (half_down(x.0), half_up(x.1))
}
fn radius_up(u00: f64, ujj: f64) -> f64 {
    if u00.is_nan() || ujj.is_nan() {
        return f64::NAN;
    }
    if u00 <= 0.0 || ujj <= 0.0 {
        return 0.0;
    }
    if !u00.is_finite() || !ujj.is_finite() {
        return f64::INFINITY;
    }
    half_up(mul_up(sqrt_up(u00), sqrt_up(ujj)))
}
fn enclose(lo: f64, hi: f64) -> (f64, f64) {
    if lo.is_nan() || hi.is_nan() {
        return (f64::NAN, f64::NAN);
    }
    if !lo.is_finite() || !hi.is_finite() {
        return (0.0, f64::INFINITY);
    }
    // midpoint stays finite when lo + hi overflows.
    let mid = lo.midpoint(hi);
    let d1 = add_up(mid, -lo);
    let d2 = add_up(hi, -mid);
    let half = if d1 > d2 { d1 } else { d2 };
    (mid, if half < 0.0 { 0.0 } else { half })
}
/// Active columns for one selective PCG round.
///
/// Query column `j + 1` stays active while its mean half-width or variance
/// width exceeds the tolerance. Column 0 (the training residual that sets
/// `U_00`) stays active while any mean half-width still exceeds `tau_mu`, and
/// retires once only variance widths remain.
fn selective_active(bounds: &GoalCertResult, tau_mu: f64, tau_var: f64) -> Vec<bool> {
    let mut active = vec![false; bounds.num_queries + 1];
    let mut any_mean = false;
    for j in 0..bounds.num_queries {
        let mean_open =
            !(bounds.mean_half_width[j].is_finite() && bounds.mean_half_width[j] <= tau_mu);
        let var_open = !(bounds.var_width[j].is_finite() && bounds.var_width[j] <= tau_var);
        if mean_open {
            any_mean = true;
        }
        active[j + 1] = mean_open || var_open;
    }
    active[0] = any_mean;
    active
}

fn column_dot(a: &[f64], b: &[f64], n: usize, m: usize, col: usize) -> f64 {
    let mut acc = 0.0;
    for i in 0..n {
        acc += a[i * m + col] * b[i * m + col];
    }
    acc
}

/// Apply `M^{-1} = (L L^T)^{-1}` to the active columns of a row-major RHS.
fn llt_apply(
    l_mat: &[f64],
    rhs: &[f64],
    n: usize,
    m: usize,
    active: &[bool],
    out: &mut [f64],
) -> Result<(), GoalCertError> {
    let mut b_col = vec![0.0; n];
    let mut z = vec![0.0; n];
    let mut x = vec![0.0; n];
    for col in 0..m {
        if !active[col] {
            continue;
        }
        for i in 0..n {
            b_col[i] = rhs[i * m + col];
        }
        for i in 0..n {
            let mut sum = b_col[i];
            for j in 0..i {
                sum -= l_mat[i * n + j] * z[j];
            }
            let piv = l_mat[i * n + i];
            if !piv.is_finite() || piv <= 0.0 {
                return Err(GoalCertError::PivotBreakdown(i));
            }
            if !sum.is_finite() {
                return Err(GoalCertError::NonFinite);
            }
            z[i] = sum / piv;
        }
        for i in (0..n).rev() {
            let mut sum = z[i];
            for j in (i + 1)..n {
                sum -= l_mat[j * n + i] * x[j];
            }
            let piv = l_mat[i * n + i];
            x[i] = sum / piv;
            if !x[i].is_finite() {
                return Err(GoalCertError::NonFinite);
            }
        }
        for i in 0..n {
            out[i * m + col] = x[i];
        }
    }
    Ok(())
}

fn matvec_active(k_mat: &[f64], p: &[f64], q: &mut [f64], n: usize, m: usize, active: &[bool]) {
    for i in 0..n {
        let k_row = &k_mat[i * n..(i + 1) * n];
        for col in 0..m {
            if !active[col] {
                q[i * m + col] = 0.0;
                continue;
            }
            let mut sum = 0.0;
            for t in 0..n {
                sum += k_row[t] * p[t * m + col];
            }
            q[i * m + col] = sum;
        }
    }
}

fn first_pivot_breakdown(l_mat: &[f64], n: usize) -> Result<(), GoalCertError> {
    for i in 0..n {
        let piv = l_mat[i * n + i];
        if !piv.is_finite() || piv <= 0.0 {
            return Err(GoalCertError::PivotBreakdown(i));
        }
    }
    if l_mat.iter().any(|v| !v.is_finite()) {
        return Err(GoalCertError::NonFinite);
    }
    Ok(())
}

/// Goal-certified preconditioned CG on the unfinished posterior columns.
///
/// `L` is the lower-triangular factor of a coarse SPD preconditioner (not
/// necessarily a factor of `K`). A non-positive or non-finite diagonal pivot
/// returns [`GoalCertError::PivotBreakdown`] and does not run PCG.
///
/// `sigma2` is the per-row Loewner floor `D = diag(sigma2)` with every entry
/// strictly positive. It has to be a little lower than the diagonal noise that
/// was added to `K`, see the module documentation.
/// The exact residual `R = B - K X` is recomputed with
/// [`gemm_exact_residual`] before each stopping decision. A column is updated
/// only while it is unfinished; column 0 is updated only while some mean
/// half-width still exceeds `tau_mu`.
#[allow(clippy::too_many_arguments)]
pub fn goal_cert_pcg_refine(
    k_mat: &[f64],
    sigma2: &[f64],
    l_mat: &[f64],
    b_mat: &[f64],
    k_star_star: &[f64],
    tau_mu: f64,
    tau_var: f64,
    max_rounds: usize,
    n: usize,
    m_rhs: usize,
) -> Result<GoalCertRefineResult, GoalCertError> {
    if n == 0 || m_rhs < 2 {
        return Err(GoalCertError::Shape);
    }
    let Some(nn) = n.checked_mul(n) else {
        return Err(GoalCertError::Shape);
    };
    let Some(nm) = n.checked_mul(m_rhs) else {
        return Err(GoalCertError::Shape);
    };
    if k_mat.len() != nn
        || l_mat.len() != nn
        || b_mat.len() != nm
        || sigma2.len() != n
        || k_star_star.len() != m_rhs - 1
    {
        return Err(GoalCertError::Shape);
    }
    in_default(|| {
        if !tau_mu.is_finite() || !tau_var.is_finite() || tau_mu < 0.0 || tau_var < 0.0 {
            return Err(GoalCertError::NonFinite);
        }
        first_pivot_breakdown(l_mat, n)?;
        let floor = Floor::new(k_mat, sigma2)?;

        let mut x = vec![0.0; nm];
        let all_on = vec![true; m_rhs];
        llt_apply(l_mat, b_mat, n, m_rhs, &all_on, &mut x)?;

        let mut p = vec![0.0; nm];
        let mut z = vec![0.0; nm];
        let mut q_mat = vec![0.0; nm];
        let mut working_r = vec![0.0; nm];
        let mut rz = vec![0.0; m_rhs];
        let mut have_dir = vec![false; m_rhs];
        let mut rounds_used = 0usize;
        let mut column_updates = 0usize;

        let refined = loop {
            let cert = posterior(k_mat, b_mat, &x, &floor, k_star_star, n, m_rhs)?;
            let active = selective_active(&cert, tau_mu, tau_var);
            let n_active = active.iter().filter(|flag| **flag).count();
            if n_active == 0 {
                break GoalCertRefineResult {
                    bounds: cert,
                    rounds_used,
                    column_updates,
                    converged: true,
                };
            }
            if rounds_used >= max_rounds {
                break GoalCertRefineResult {
                    bounds: cert,
                    rounds_used,
                    column_updates,
                    converged: false,
                };
            }
            let mut need_init = vec![false; m_rhs];
            let mut any_init = false;
            for col in 0..m_rhs {
                if active[col] && !have_dir[col] {
                    need_init[col] = true;
                    any_init = true;
                    for i in 0..n {
                        working_r[i * m_rhs + col] = cert.residual[i * m_rhs + col];
                    }
                }
            }
            if any_init {
                llt_apply(l_mat, &working_r, n, m_rhs, &need_init, &mut z)?;
                for col in 0..m_rhs {
                    if !need_init[col] {
                        continue;
                    }
                    for i in 0..n {
                        p[i * m_rhs + col] = z[i * m_rhs + col];
                    }
                    rz[col] = column_dot(&working_r, &z, n, m_rhs, col);
                    have_dir[col] = true;
                }
            }

            matvec_active(k_mat, &p, &mut q_mat, n, m_rhs, &active);
            for col in 0..m_rhs {
                if !active[col] {
                    continue;
                }
                let pq = column_dot(&p, &q_mat, n, m_rhs, col);
                let alpha = if pq > 0.0 && rz[col].is_finite() {
                    rz[col] / pq
                } else {
                    0.0
                };
                if !alpha.is_finite() {
                    return Err(GoalCertError::NonFinite);
                }
                for i in 0..n {
                    let idx = i * m_rhs + col;
                    x[idx] += alpha * p[idx];
                    working_r[idx] -= alpha * q_mat[idx];
                }
                column_updates += 1;
            }
            llt_apply(l_mat, &working_r, n, m_rhs, &active, &mut z)?;
            for col in 0..m_rhs {
                if !active[col] {
                    continue;
                }
                let rz_new = column_dot(&working_r, &z, n, m_rhs, col);
                let beta = if rz[col] != 0.0 && rz[col].is_finite() {
                    rz_new / rz[col]
                } else {
                    0.0
                };
                if !beta.is_finite() {
                    return Err(GoalCertError::NonFinite);
                }
                for i in 0..n {
                    let idx = i * m_rhs + col;
                    p[idx] = z[idx] + beta * p[idx];
                }
                rz[col] = rz_new;
            }
            rounds_used += 1;
        };
        Ok(refined)
    })
}

/// Apply `M^{-1} = (L L^T)^{-1}` to the active columns of a **column-major** RHS,
/// where `l_mat_cm` is column-major lower triangular (`L(i, j)` at `j * n + i`).
/// Both forward (AXPY) and backward (SIMD `dot2`) triangular solves operate with
/// 100% unit-stride contiguous memory access.
fn llt_apply_cm(
    l_mat_cm: &[f64],
    rhs_cm: &[f64],
    n: usize,
    m: usize,
    active: &[bool],
    out_cm: &mut [f64],
) -> Result<(), GoalCertError> {
    let mut z = vec![0.0; n];
    for col in 0..m {
        if !active[col] {
            continue;
        }
        z.copy_from_slice(&rhs_cm[col * n..(col + 1) * n]);
        for j in 0..n {
            let piv = l_mat_cm[j * n + j];
            if !piv.is_finite() || piv <= 0.0 {
                return Err(GoalCertError::PivotBreakdown(j));
            }
            if !z[j].is_finite() {
                return Err(GoalCertError::NonFinite);
            }
            let zj = z[j] / piv;
            if !zj.is_finite() {
                return Err(GoalCertError::NonFinite);
            }
            z[j] = zj;
            let l_sub = &l_mat_cm[j * n + j + 1..(j + 1) * n];
            for (zi, &lij) in z[j + 1..].iter_mut().zip(l_sub.iter()) {
                *zi -= lij * zj;
            }
        }
        let x_col = &mut out_cm[col * n..(col + 1) * n];
        for i in (0..n).rev() {
            let l_sub = &l_mat_cm[i * n + i + 1..(i + 1) * n];
            let dot = dot2(l_sub, &x_col[i + 1..n]);
            let piv = l_mat_cm[i * n + i];
            let xi = (z[i] - dot) / piv;
            if !xi.is_finite() {
                return Err(GoalCertError::NonFinite);
            }
            x_col[i] = xi;
        }
    }
    Ok(())
}

fn matvec_active_cm(
    k_mat_cm: &[f64],
    p_cm: &[f64],
    q_cm: &mut [f64],
    n: usize,
    m: usize,
    active: &[bool],
) {
    for col in 0..m {
        let q_col = &mut q_cm[col * n..(col + 1) * n];
        if !active[col] {
            q_col.fill(0.0);
            continue;
        }
        let p_col = &p_cm[col * n..(col + 1) * n];
        gemv_dot2_colmajor(k_mat_cm, n, n, p_col, q_col);
    }
}

/// Goal-certified preconditioned CG on **column-major** `K`, `L`, and `B`
/// without any row-major transpose or column-copy overhead.
///
/// Uses unit-stride column-major triangular solves, SIMD `dot2` inner products,
/// cache-blocked column-major `gemv_dot2_colmajor` for `K * p`, and zero-copy
/// [`goal_cert_gp_posterior_colmajor`] certificates.
#[allow(clippy::too_many_arguments)]
pub fn goal_cert_pcg_refine_colmajor(
    k_mat_cm: &[f64],
    sigma2: &[f64],
    l_mat_cm: &[f64],
    b_mat_cm: &[f64],
    k_star_star: &[f64],
    tau_mu: f64,
    tau_var: f64,
    max_rounds: usize,
    n: usize,
    m_rhs: usize,
) -> Result<GoalCertRefineResult, GoalCertError> {
    if n == 0 || m_rhs < 2 {
        return Err(GoalCertError::Shape);
    }
    let Some(nn) = n.checked_mul(n) else {
        return Err(GoalCertError::Shape);
    };
    let Some(nm) = n.checked_mul(m_rhs) else {
        return Err(GoalCertError::Shape);
    };
    if k_mat_cm.len() != nn
        || l_mat_cm.len() != nn
        || b_mat_cm.len() != nm
        || sigma2.len() != n
        || k_star_star.len() != m_rhs - 1
    {
        return Err(GoalCertError::Shape);
    }
    in_default(|| {
        if !tau_mu.is_finite() || !tau_var.is_finite() || tau_mu < 0.0 || tau_var < 0.0 {
            return Err(GoalCertError::NonFinite);
        }
        first_pivot_breakdown(l_mat_cm, n)?;
        let floor = Floor::new(k_mat_cm, sigma2)?;

        let mut x = vec![0.0; nm];
        let all_on = vec![true; m_rhs];
        llt_apply_cm(l_mat_cm, b_mat_cm, n, m_rhs, &all_on, &mut x)?;

        let mut p = vec![0.0; nm];
        let mut z = vec![0.0; nm];
        let mut q_mat = vec![0.0; nm];
        let mut working_r = vec![0.0; nm];
        let mut rz = vec![0.0; m_rhs];
        let mut have_dir = vec![false; m_rhs];
        let mut rounds_used = 0usize;
        let mut column_updates = 0usize;

        let refined = loop {
            let cert = posterior_colmajor(k_mat_cm, b_mat_cm, &x, &floor, k_star_star, n, m_rhs)?;
            let active = selective_active(&cert, tau_mu, tau_var);
            let n_active = active.iter().filter(|flag| **flag).count();
            if n_active == 0 {
                break GoalCertRefineResult {
                    bounds: cert,
                    rounds_used,
                    column_updates,
                    converged: true,
                };
            }
            if rounds_used >= max_rounds {
                break GoalCertRefineResult {
                    bounds: cert,
                    rounds_used,
                    column_updates,
                    converged: false,
                };
            }
            let mut need_init = vec![false; m_rhs];
            let mut any_init = false;
            for col in 0..m_rhs {
                if active[col] && !have_dir[col] {
                    need_init[col] = true;
                    any_init = true;
                    working_r[col * n..(col + 1) * n]
                        .copy_from_slice(&cert.residual[col * n..(col + 1) * n]);
                }
            }
            if any_init {
                llt_apply_cm(l_mat_cm, &working_r, n, m_rhs, &need_init, &mut z)?;
                for col in 0..m_rhs {
                    if !need_init[col] {
                        continue;
                    }
                    let r_col = &working_r[col * n..(col + 1) * n];
                    let z_col = &z[col * n..(col + 1) * n];
                    p[col * n..(col + 1) * n].copy_from_slice(z_col);
                    rz[col] = dot2(r_col, z_col);
                    have_dir[col] = true;
                }
            }

            matvec_active_cm(k_mat_cm, &p, &mut q_mat, n, m_rhs, &active);
            for col in 0..m_rhs {
                if !active[col] {
                    continue;
                }
                let p_col = &p[col * n..(col + 1) * n];
                let q_col = &q_mat[col * n..(col + 1) * n];
                let pq = dot2(p_col, q_col);
                let alpha = if pq > 0.0 && rz[col].is_finite() {
                    rz[col] / pq
                } else {
                    0.0
                };
                if !alpha.is_finite() {
                    return Err(GoalCertError::NonFinite);
                }
                let x_col = &mut x[col * n..(col + 1) * n];
                let r_col = &mut working_r[col * n..(col + 1) * n];
                for i in 0..n {
                    x_col[i] += alpha * p_col[i];
                    r_col[i] -= alpha * q_col[i];
                }
                column_updates += 1;
            }
            llt_apply_cm(l_mat_cm, &working_r, n, m_rhs, &active, &mut z)?;
            for col in 0..m_rhs {
                if !active[col] {
                    continue;
                }
                let r_col = &working_r[col * n..(col + 1) * n];
                let z_col = &z[col * n..(col + 1) * n];
                let rz_new = dot2(r_col, z_col);
                let beta = if rz[col] != 0.0 && rz[col].is_finite() {
                    rz_new / rz[col]
                } else {
                    0.0
                };
                if !beta.is_finite() {
                    return Err(GoalCertError::NonFinite);
                }
                let p_col = &mut p[col * n..(col + 1) * n];
                for i in 0..n {
                    p_col[i] = z_col[i] + beta * p_col[i];
                }
                rz[col] = rz_new;
            }
            rounds_used += 1;
        };
        Ok(refined)
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::eft::fma_f64;
    use crate::lanes::packed::testing::Bits;

    fn cholesky_lower(a: &[f64], n: usize) -> Vec<f64> {
        let mut l = vec![0.0; n * n];
        for i in 0..n {
            for j in 0..=i {
                let mut s = a[i * n + j];
                for k in 0..j {
                    s -= l[i * n + k] * l[j * n + k];
                }
                if i == j {
                    l[i * n + j] = sqrt_nonneg(s);
                } else {
                    l[i * n + j] = s / l[j * n + j];
                }
            }
        }
        l
    }

    fn chol_solve_col(l: &[f64], b: &[f64], n: usize) -> Vec<f64> {
        let mut z = vec![0.0; n];
        for i in 0..n {
            let mut s = b[i];
            for j in 0..i {
                s -= l[i * n + j] * z[j];
            }
            z[i] = s / l[i * n + i];
        }
        let mut x = vec![0.0; n];
        for i in (0..n).rev() {
            let mut s = z[i];
            for j in (i + 1)..n {
                s -= l[j * n + i] * x[j];
            }
            x[i] = s / l[i * n + i];
        }
        x
    }

    #[test]
    fn loewner_interval_encloses_exact_posterior_and_halves_cauchy_schwarz() {
        // Construct a well-defined SPD RBF kernel + noise diagonal D = 1e-3 * I.
        let n = 12usize;
        let q = 3usize;
        let m_rhs = q + 1;
        let noise = 1.0e-3;
        let mut k_mat = vec![0.0; n * n];
        for i in 0..n {
            for j in 0..n {
                let d = (i as f64 - j as f64) * 0.35;
                let base = (-0.5 * d * d).exp();
                k_mat[i * n + j] = if i == j { base + noise } else { base };
            }
        }
        let l = cholesky_lower(&k_mat, n);

        // Build RHS B = [y, k_*1, k_*2, k_*3] and prior self-covariances.
        let mut b_mat = vec![0.0; n * m_rhs];
        let mut k_star_diag = vec![0.0; q];
        for i in 0..n {
            b_mat[i * m_rhs] = ((i as f64) * 0.7).sin();
            for j in 0..q {
                let qx = 0.25 + (j as f64) * 1.4;
                let d = (i as f64) * 0.35 - qx;
                b_mat[i * m_rhs + (j + 1)] = (-0.5 * d * d).exp();
            }
        }
        for kss in k_star_diag.iter_mut().take(q) {
            *kss = 1.0 + noise;
        }

        // Exact solution X_true = K^{-1} B, and deliberately perturbed X_approx.
        let mut x_true = vec![0.0; n * m_rhs];
        let mut x_approx = vec![0.0; n * m_rhs];
        for c in 0..m_rhs {
            let b_col: Vec<f64> = (0..n).map(|i| b_mat[i * m_rhs + c]).collect();
            let x_col = chol_solve_col(&l, &b_col, n);
            for i in 0..n {
                x_true[i * m_rhs + c] = x_col[i];
                let perturb = 1.0e-4 * (((i * 7 + c * 13) % 11) as f64 - 5.0);
                x_approx[i * m_rhs + c] = x_col[i] + perturb;
            }
        }

        let noise_floor = vec![noise; n];
        let cert = goal_cert_gp_posterior(
            &k_mat,
            &b_mat,
            &x_approx,
            &noise_floor,
            &k_star_diag,
            n,
            m_rhs,
        )
        .expect("certificate must succeed");

        for (j, &k_diag) in k_star_diag.iter().enumerate().take(q) {
            let col = j + 1;
            let exact_mean: f64 = (0..n)
                .map(|i| b_mat[i * m_rhs] * x_true[i * m_rhs + col])
                .sum();
            let exact_var: f64 = k_diag
                - (0..n)
                    .map(|i| b_mat[i * m_rhs + col] * x_true[i * m_rhs + col])
                    .sum::<f64>();

            assert!(
                (exact_mean - cert.mean_center[j]).abs() <= cert.mean_half_width[j] * (1.0 + 1e-12),
                "query {j}: exact_mean={exact_mean} outside [{}, {}]",
                cert.mean_center[j] - cert.mean_half_width[j],
                cert.mean_center[j] + cert.mean_half_width[j]
            );
            assert!(
                exact_var >= cert.var_lo[j] - 1e-13 && exact_var <= cert.var_hi[j] + 1e-13,
                "query {j}: exact_var={exact_var} outside [{}, {}]",
                cert.var_lo[j],
                cert.var_hi[j]
            );
        }

        // Exact solve must collapse intervals to machine zero and mark 0 unfinished queries.
        let cert_exact = goal_cert_gp_posterior(
            &k_mat,
            &b_mat,
            &x_true,
            &noise_floor,
            &k_star_diag,
            n,
            m_rhs,
        )
        .expect("exact certificate must succeed");
        assert!(cert_exact.max_mean_half_width() < 1e-12);
        assert!(cert_exact.max_var_width() < 1e-12);
        assert!(cert_exact.unfinished_queries(1e-9, 1e-9).is_empty());
    }

    fn next_u(rng: &mut u64) -> f64 {
        *rng ^= *rng << 13;
        *rng ^= *rng >> 7;
        *rng ^= *rng << 17;
        ((*rng >> 11) as i64 - (1_i64 << 52)) as f64 / ((1_u64 << 52) as f64)
    }

    /// 4-atom joint energy-force SE kernel on inverse-distance descriptors.
    /// `n_cfg` configurations, 13 outputs each (1 energy + 12 forces).
    fn build_four_atom(n_cfg: usize) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
        let n = n_cfg * 13;
        let d = 12usize;
        let n_pairs = 6usize;
        let pair_a = [0usize, 0, 0, 1, 1, 2];
        let pair_b = [1usize, 2, 3, 2, 3, 3];
        let sigma_f2 = 2.5;
        let inv_l2 = 1.0 / (0.65 * 0.65);
        let jitter_e = 1.0e-6;
        let jitter_f = 1.0e-5;
        let eq = [
            [0.0, 0.0, 0.0],
            [1.8, 0.0, 0.0],
            [0.9, 1.56, 0.0],
            [0.9, 0.52, 1.47],
        ];
        let mut rng = 0x517C_C1B7_2722_0A95_u64 ^ (n as u64);
        let mut u_desc = vec![0.0; n_cfg * n_pairs];
        let mut jac = vec![0.0; n_cfg * n_pairs * d];
        for c in 0..n_cfg {
            let mut pos = [[0.0; 3]; 4];
            for a in 0..4 {
                for q in 0..3 {
                    pos[a][q] = eq[a][q] + 0.22 * next_u(&mut rng);
                }
            }
            for p in 0..n_pairs {
                let (a, b) = (pair_a[p], pair_b[p]);
                let dx = pos[a][0] - pos[b][0];
                let dy = pos[a][1] - pos[b][1];
                let dz = pos[a][2] - pos[b][2];
                let r2 = dx * dx + dy * dy + dz * dz;
                let inv_r = 1.0 / r2.sqrt();
                let inv_r3 = inv_r / r2;
                u_desc[c * n_pairs + p] = inv_r;
                let joff = (c * n_pairs + p) * d;
                jac[joff + 3 * a] = -dx * inv_r3;
                jac[joff + 3 * a + 1] = -dy * inv_r3;
                jac[joff + 3 * a + 2] = -dz * inv_r3;
                jac[joff + 3 * b] = dx * inv_r3;
                jac[joff + 3 * b + 1] = dy * inv_r3;
                jac[joff + 3 * b + 2] = dz * inv_r3;
            }
        }
        let mut y = vec![0.0; n];
        for (i, y_i) in y.iter_mut().enumerate() {
            let sign = if i & 1 == 1 { 1.0 } else { -1.0 };
            *y_i = 0.5 * next_u(&mut rng) + 0.1 * sign / (1.0 + 0.01 * (i as f64));
        }
        let mut k_mat = vec![0.0; n * n];
        for ci in 0..n_cfg {
            for cj in 0..=ci {
                let ui = &u_desc[ci * n_pairs..(ci + 1) * n_pairs];
                let uj = &u_desc[cj * n_pairs..(cj + 1) * n_pairs];
                let ji = &jac[ci * n_pairs * d..(ci + 1) * n_pairs * d];
                let jj = &jac[cj * n_pairs * d..(cj + 1) * n_pairs * d];
                let mut du = [0.0; 6];
                let mut d2 = 0.0;
                for p in 0..n_pairs {
                    du[p] = ui[p] - uj[p];
                    d2 += du[p] * du[p];
                }
                let kee = sigma_f2 * (-0.5 * inv_l2 * d2).exp();
                let ri0 = ci * 13;
                let rj0 = cj * 13;
                k_mat[ri0 * n + rj0] = kee;
                k_mat[rj0 * n + ri0] = kee;
                let mut g_u = [0.0; 6];
                for p in 0..n_pairs {
                    g_u[p] = kee * inv_l2 * du[p];
                }
                for dim in 0..d {
                    let mut vj = 0.0;
                    let mut vi = 0.0;
                    for p in 0..n_pairs {
                        vj += g_u[p] * jj[p * d + dim];
                        vi -= g_u[p] * ji[p * d + dim];
                    }
                    k_mat[ri0 * n + (rj0 + 1 + dim)] = vj;
                    k_mat[(rj0 + 1 + dim) * n + ri0] = vj;
                    if ci != cj {
                        k_mat[(ri0 + 1 + dim) * n + rj0] = vi;
                        k_mat[rj0 * n + (ri0 + 1 + dim)] = vi;
                    }
                }
                let mut h_jj = [[0.0; 12]; 6];
                for p in 0..n_pairs {
                    for dj in 0..d {
                        let mut dot = 0.0;
                        for q in 0..n_pairs {
                            dot += du[q] * jj[q * d + dj];
                        }
                        h_jj[p][dj] = kee * inv_l2 * (jj[p * d + dj] - inv_l2 * du[p] * dot);
                    }
                }
                for di in 0..d {
                    for dj in 0..d {
                        let mut v = 0.0;
                        for p in 0..n_pairs {
                            v += ji[p * d + di] * h_jj[p][dj];
                        }
                        k_mat[(ri0 + 1 + di) * n + (rj0 + 1 + dj)] = v;
                        if ci != cj {
                            k_mat[(rj0 + 1 + dj) * n + (ri0 + 1 + di)] = v;
                        }
                    }
                }
            }
        }
        let mut noise = vec![0.0; n];
        for i in 0..n {
            let jtr = if i % 13 == 0 { jitter_e } else { jitter_f };
            noise[i] = jtr;
            k_mat[i * n + i] += jtr;
        }
        for i in 0..n {
            for j in 0..i {
                let v = 0.5 * (k_mat[i * n + j] + k_mat[j * n + i]);
                k_mat[i * n + j] = v;
                k_mat[j * n + i] = v;
            }
        }
        (k_mat, y, noise)
    }

    #[test]
    fn four_atom_selective_pcg_encloses_and_skips_certified_columns() {
        let n_train_cfg = 5usize;
        let n = n_train_cfg * 13;
        let q_real = 13usize;
        let (k_all, y_all, noise_all) = build_four_atom(n_train_cfg + 1);
        let n_all = (n_train_cfg + 1) * 13;
        let mut k_train = vec![0.0; n * n];
        for i in 0..n {
            for j in 0..n {
                k_train[i * n + j] = k_all[i * n_all + j];
            }
        }
        let y: Vec<f64> = y_all[..n].to_vec();
        let sigma2: Vec<f64> = noise_all[..n].to_vec();
        for i in 0..n {
            assert!(
                sigma2[i] > 0.0 && sigma2[i] <= k_train[i * n + i],
                "Loewner floor must be the injected jitter and cannot exceed K_ii"
            );
        }
        let mut k_star_star = vec![0.0; q_real + 1];
        for q in 0..q_real {
            k_star_star[q] = k_all[(n + q) * n_all + (n + q)];
        }
        k_star_star[q_real] = 1.0;
        let m_rhs = q_real + 2;
        let mut b_mat = vec![0.0; n * m_rhs];
        for i in 0..n {
            b_mat[i * m_rhs] = y[i];
            for q in 0..q_real {
                b_mat[i * m_rhs + 1 + q] = k_all[i * n_all + (n + q)];
            }
        }

        let l_exact = cholesky_lower(&k_train, n);
        for i in 0..n {
            assert!(
                l_exact[i * n + i] > 0.0,
                "training covariance pivot {i} failed"
            );
        }
        let mut l_coarse = l_exact.clone();
        for v in &mut l_coarse {
            *v *= 0.5;
        }

        let mut broken = l_coarse.clone();
        broken[4 * n + 4] = 0.0;
        let err = goal_cert_pcg_refine(
            &k_train,
            &sigma2,
            &broken,
            &b_mat,
            &k_star_star,
            1e-6,
            1e-8,
            4,
            n,
            m_rhs,
        )
        .expect_err("zero pivot must be refused");
        assert_eq!(err, GoalCertError::PivotBreakdown(4));
        broken[4 * n + 4] = f64::NAN;
        let err = goal_cert_pcg_refine(
            &k_train,
            &sigma2,
            &broken,
            &b_mat,
            &k_star_star,
            1e-6,
            1e-8,
            4,
            n,
            m_rhs,
        )
        .expect_err("non-finite pivot must be refused");
        assert_eq!(err, GoalCertError::PivotBreakdown(4));

        let mut x_coarse = vec![0.0; n * m_rhs];
        for c in 0..m_rhs {
            let b_col: Vec<f64> = (0..n).map(|i| b_mat[i * m_rhs + c]).collect();
            let x_col = chol_solve_col(&l_coarse, &b_col, n);
            for i in 0..n {
                x_coarse[i * m_rhs + c] = x_col[i];
            }
        }
        let initial =
            goal_cert_gp_posterior(&k_train, &b_mat, &x_coarse, &sigma2, &k_star_star, n, m_rhs)
                .expect("initial certificate");
        assert!(
            initial.mean_half_width[..q_real].iter().any(|h| *h > 1e-6),
            "coarse factor must leave a real query unfinished"
        );
        assert!(initial.mean_half_width[q_real] < 1e-12);
        assert!(initial.var_width[q_real] < 1e-18);

        let tau_mu = 1.0e-6;
        let tau_var = 1.0e-8;
        let refined = goal_cert_pcg_refine(
            &k_train,
            &sigma2,
            &l_coarse,
            &b_mat,
            &k_star_star,
            tau_mu,
            tau_var,
            6,
            n,
            m_rhs,
        )
        .expect("selective refine");
        assert!(refined.converged);
        assert!(refined.rounds_used >= 1);
        assert!(refined.column_updates >= 1);
        assert!(
            refined.column_updates < refined.rounds_used * m_rhs,
            "already-certified zero query was updated: updates={} rounds={} m={}",
            refined.column_updates,
            refined.rounds_used,
            m_rhs
        );
        assert!(refined.bounds.max_mean_half_width() < tau_mu);
        assert!(refined.bounds.max_var_width() < tau_var);
        assert!(refined.bounds.max_mean_half_width() < initial.max_mean_half_width());
        assert!(
            refined
                .bounds
                .unfinished_queries(tau_mu, tau_var)
                .is_empty()
        );

        let mut x_ref = vec![0.0; n * m_rhs];
        for c in 0..m_rhs {
            let b_col: Vec<f64> = (0..n).map(|i| b_mat[i * m_rhs + c]).collect();
            let x_col = chol_solve_col(&l_exact, &b_col, n);
            for i in 0..n {
                x_ref[i * m_rhs + c] = x_col[i];
            }
        }
        for _ in 0..2 {
            let mut r = vec![0.0; n * m_rhs];
            for i in 0..n {
                for c in 0..m_rhs {
                    let mut s = 0.0;
                    for t in 0..n {
                        s += k_train[i * n + t] * x_ref[t * m_rhs + c];
                    }
                    r[i * m_rhs + c] = b_mat[i * m_rhs + c] - s;
                }
            }
            for c in 0..m_rhs {
                let r_col: Vec<f64> = (0..n).map(|i| r[i * m_rhs + c]).collect();
                let dx = chol_solve_col(&l_exact, &r_col, n);
                for i in 0..n {
                    x_ref[i * m_rhs + c] += dx[i];
                }
            }
        }
        for (j, &k_ss) in k_star_star.iter().enumerate() {
            let col = j + 1;
            let exact_mean: f64 = (0..n)
                .map(|i| b_mat[i * m_rhs] * x_ref[i * m_rhs + col])
                .sum();
            let exact_var: f64 = k_ss
                - (0..n)
                    .map(|i| b_mat[i * m_rhs + col] * x_ref[i * m_rhs + col])
                    .sum::<f64>();
            let half = refined.bounds.mean_half_width[j];
            let center = refined.bounds.mean_center[j];
            assert!(
                (exact_mean - center).abs() <= half * (1.0 + 1e-8) + 1e-8,
                "query {j}: exact_mean={exact_mean} center={center} half={half}"
            );
            assert!(
                exact_var >= refined.bounds.var_lo[j] - 1e-8
                    && exact_var <= refined.bounds.var_hi[j] + 1e-8,
                "query {j}: exact_var={exact_var} outside [{}, {}]",
                refined.bounds.var_lo[j],
                refined.bounds.var_hi[j]
            );
        }
    }

    #[test]
    fn outward_enclosure_covers_rounding_counterexamples() {
        let tie_x = -2.0f64.powi(-53);
        let tie =
            goal_cert_gp_posterior(&[1.0], &[1.0, 1.0], &[tie_x, tie_x], &[1.0], &[2.0], 1, 2)
                .expect("tie certificate");
        let tie_lo = tie.mean_center[0] - tie.mean_half_width[0];
        let tie_hi = tie.mean_center[0] + tie.mean_half_width[0];
        assert!(tie_lo <= 1.0 && 1.0 <= tie_hi, "tie upper {tie_hi}");
        assert!(tie.var_lo[0] <= 1.0 && 1.0 <= tie.var_hi[0]);

        let small = 1.0e-100;
        let under =
            goal_cert_gp_posterior(&[1.0], &[small, small], &[0.0, 0.0], &[1.0], &[1.0], 1, 2)
                .expect("underflow certificate");
        assert!(under.mean_half_width[0] > 0.0);
        let u_lo = under.mean_center[0] - under.mean_half_width[0];
        let u_hi = under.mean_center[0] + under.mean_half_width[0];
        let truth = small * small;
        assert!(u_lo <= truth && truth <= u_hi);

        let c = f64::from_bits(0x3fe0_0000_0000_0001);
        let b = [1.0, 1.0, c, c];
        let x = b;
        let var_case =
            goal_cert_gp_posterior(&[1.0, 0.0, 0.0, 1.0], &b, &x, &[1.0, 1.0], &[2.0], 2, 2)
                .expect("variance certificate");
        let below = f64::from_bits(0.75f64.to_bits() - 1);
        assert!(var_case.var_lo[0] <= below);
        assert!(var_case.var_hi[0] >= 0.75);
        assert!(var_case.var_width[0] > 0.0);

        let poison = goal_cert_gp_posterior(
            &[1.0, 0.0, 0.0, 1.0],
            &[0.0, 0.0, 1.0, 1.0],
            &[0.0, 0.0, 0.0, 0.0],
            &[1.0e-320, 1.0],
            &[1.0],
            2,
            2,
        )
        .expect("subnormal floor must not clamp the Gram to zero");
        assert!(poison.u_diag[0].is_finite() && poison.u_diag[0] >= 1.0);
        assert!(poison.mean_half_width[0].is_finite() && poison.mean_half_width[0] > 0.0);

        let zero = goal_cert_gp_posterior(&[1.0], &[0.0, 0.0], &[0.0, 0.0], &[1.0], &[1.0], 1, 2)
            .expect("zero column");
        assert_eq!(zero.mean_half_width[0], 0.0);
        assert_eq!(zero.var_width[0], 0.0);
        assert_eq!(zero.var_lo[0], 1.0);
        assert_eq!(zero.var_hi[0], 1.0);

        // K X = 2^-972 (1 - 2^-104), so the residual 2^-1076 rounds to zero, B^T X is a
        // binary64 number, and the exact mean B^T K^-1 B is just above it.
        let k = f64::MIN_POSITIVE + f64::from_bits(1);
        let x = ((1_u64 << 52) - 1) as f64 * 0.25;
        let b = pow2(-972);
        let lost = goal_cert_gp_posterior(&[k], &[b, b], &[x, x], &[k], &[0.0], 1, 2)
            .expect("underflowed residual");
        assert_eq!(lost.residual, [0.0, 0.0]);
        let above = next_up(b * x);
        assert!(lost.mean_center[0] + lost.mean_half_width[0] >= above);
        assert!(lost.mean_half_width[0] <= 4.0 * (above - b * x));
        assert!(lost.var_lo[0] <= -above && -b * x <= lost.var_hi[0]);
        assert!(lost.u_diag.iter().all(|&u| u > 0.0));
        let cm = goal_cert_gp_posterior_colmajor(&[k], &[b, b], &[x, x], &[k], &[0.0], 1, 2)
            .expect("underflowed residual, by columns");
        assert_eq!(cm.mean_half_width, lost.mean_half_width);
        assert_eq!(cm.var_lo, lost.var_lo);

        let mut nan_bounds = zero.clone();
        nan_bounds.mean_half_width[0] = f64::NAN;
        assert!(nan_bounds.max_mean_half_width().is_nan());
        assert_eq!(nan_bounds.unfinished_queries(1.0e-9, 1.0e-9), vec![0]);
    }

    #[test]
    fn goal_cert_colmajor_matches_rowmajor_posterior_and_pcg() {
        let n = 6usize;
        let q = 3usize;
        let m_rhs = q + 1;
        let mut k_rm = vec![0.0; n * n];
        for i in 0..n {
            for j in 0..n {
                let d = (i as f64 - j as f64) * 0.45;
                k_rm[i * n + j] = (-0.5 * d * d).exp() + if i == j { 0.05 } else { 0.0 };
            }
        }
        let mut b_rm = vec![0.0; n * m_rhs];
        for i in 0..n {
            b_rm[i * m_rhs] = ((i + 1) as f64 * 0.7).sin();
            for j in 0..q {
                let d = (i as f64 - (j as f64 + 0.35)) * 0.45;
                b_rm[i * m_rhs + (j + 1)] = (-0.5 * d * d).exp();
            }
        }
        let k_star = vec![1.05; q];
        let noise = vec![0.05; n];

        let l_rm = cholesky_lower(&k_rm, n);
        // Perturbed preconditioner L_coarse so PCG performs >0 refinement rounds.
        let mut k_coarse = k_rm.clone();
        for i in 0..n {
            k_coarse[i * n + i] += 0.25;
        }
        let l_coarse_rm = cholesky_lower(&k_coarse, n);

        let mut x_approx_rm = vec![0.0; n * m_rhs];
        for c in 0..m_rhs {
            let b_col: Vec<f64> = (0..n).map(|i| b_rm[i * m_rhs + c]).collect();
            let x_col = chol_solve_col(&l_rm, &b_col, n);
            for i in 0..n {
                x_approx_rm[i * m_rhs + c] = x_col[i] + 1.0e-3 * ((i + c) as f64 - 2.0);
            }
        }

        let transpose = |src: &[f64], rows: usize, cols: usize| {
            let mut dst = vec![0.0; rows * cols];
            for i in 0..rows {
                for j in 0..cols {
                    dst[j * rows + i] = src[i * cols + j];
                }
            }
            dst
        };
        let k_cm = transpose(&k_rm, n, n);
        let b_cm = transpose(&b_rm, n, m_rhs);
        let x_cm = transpose(&x_approx_rm, n, m_rhs);
        let l_coarse_cm = transpose(&l_coarse_rm, n, n);

        let cert_rm =
            goal_cert_gp_posterior(&k_rm, &b_rm, &x_approx_rm, &noise, &k_star, n, m_rhs).unwrap();
        let cert_cm =
            goal_cert_gp_posterior_colmajor(&k_cm, &b_cm, &x_cm, &noise, &k_star, n, m_rhs)
                .unwrap();
        for j in 0..q {
            assert_eq!(
                cert_cm.mean_center[j].to_bits(),
                cert_rm.mean_center[j].to_bits()
            );
            assert_eq!(
                cert_cm.mean_half_width[j].to_bits(),
                cert_rm.mean_half_width[j].to_bits()
            );
            assert_eq!(cert_cm.var_lo[j].to_bits(), cert_rm.var_lo[j].to_bits());
            assert_eq!(cert_cm.var_hi[j].to_bits(), cert_rm.var_hi[j].to_bits());
            assert_eq!(
                cert_cm.var_width[j].to_bits(),
                cert_rm.var_width[j].to_bits()
            );
        }

        let ref_rm = goal_cert_pcg_refine(
            &k_rm,
            &noise,
            &l_coarse_rm,
            &b_rm,
            &k_star,
            1.0e-10,
            1.0e-10,
            24,
            n,
            m_rhs,
        )
        .unwrap();
        let ref_cm = goal_cert_pcg_refine_colmajor(
            &k_cm,
            &noise,
            &l_coarse_cm,
            &b_cm,
            &k_star,
            1.0e-10,
            1.0e-10,
            24,
            n,
            m_rhs,
        )
        .unwrap();
        assert!(ref_rm.converged && ref_cm.converged);
        assert!(ref_cm.rounds_used > 0);
        for j in 0..q {
            assert!((ref_cm.bounds.mean_center[j] - ref_rm.bounds.mean_center[j]).abs() < 1.0e-9);
            assert!(ref_cm.bounds.mean_half_width[j] <= 1.0e-10);
            assert!(ref_cm.bounds.var_width[j] <= 1.0e-10);
            assert!((ref_cm.bounds.var_lo[j] - ref_rm.bounds.var_lo[j]).abs() < 1.0e-9);
            assert!((ref_cm.bounds.var_hi[j] - ref_rm.bounds.var_hi[j]).abs() < 1.0e-9);
        }
    }

    /// `b^T K^-1 c` as a fraction with a positive denominator, for a positive definite `K`.
    fn exact_form(k: &[i128], b: &[i128], c: &[i128], n: usize) -> [i128; 2] {
        // The elimination of Bareiss. The determinant of `[K, c; b^T, 0]` is that of `K` times
        // `-b^T K^-1 c`.
        let m = n + 1;
        let mut w = vec![0; m * m];
        for i in 0..n {
            w[i * m..][..n].copy_from_slice(&k[i * n..][..n]);
            w[i * m + n] = c[i];
            w[n * m + i] = b[i];
        }
        let mut pivot = 1;
        for p in 0..n {
            for i in p + 1..m {
                for j in p + 1..m {
                    let minor = w[i * m + j] * w[p * m + p] - w[i * m + p] * w[p * m + j];
                    w[i * m + j] = minor / pivot;
                }
            }
            pivot = w[p * m + p];
        }
        [-w[m * m - 1], pivot]
    }

    /// `x` with `K x = b`, if the symmetric part of `K` is positive definite.
    fn eliminate(k: &[f64], b: &[f64], n: usize) -> Vec<f64> {
        let (mut k, mut x) = (k.to_vec(), b.to_vec());
        for p in 0..n {
            for i in p + 1..n {
                let factor = k[i * n + p] / k[p * n + p];
                for j in p..n {
                    k[i * n + j] -= factor * k[p * n + j];
                }
                x[i] -= factor * x[p];
            }
        }
        for i in (0..n).rev() {
            let sum: f64 = (i + 1..n).map(|j| k[i * n + j] * x[j]).sum();
            x[i] = (x[i] - sum) / k[i * n + i];
        }
        x
    }

    /// The bounds for matrices by rows. Those for matrices by columns are the same.
    fn bounds(
        k: &[f64],
        b: &[f64],
        x: &[f64],
        noise: &[f64],
        k_star: &[f64],
    ) -> Result<GoalCertResult, GoalCertError> {
        let (n, m) = (noise.len(), k_star.len() + 1);
        let columns = |mat: &[f64], m: usize| -> Vec<f64> {
            (0..n * m).map(|at| mat[at % n * m + at / n]).collect()
        };
        let [k_cm, b_cm, x_cm] = [columns(k, n), columns(b, m), columns(x, m)];
        let by_rows = goal_cert_gp_posterior(k, b, x, noise, k_star, n, m);
        let by_columns = goal_cert_gp_posterior_colmajor(&k_cm, &b_cm, &x_cm, noise, k_star, n, m);
        let parts = |bounds: &Result<GoalCertResult, GoalCertError>| {
            bounds.clone().map(|bounds| {
                [
                    bounds.mean_center,
                    bounds.mean_half_width,
                    bounds.var_lo,
                    bounds.var_hi,
                    bounds.u_diag,
                ]
            })
        };
        assert_eq!(parts(&by_rows), parts(&by_columns));
        by_rows
    }

    #[test]
    fn the_intervals_contain_the_exact_posterior() {
        let mut bits = Bits(11);
        let mut small = |size: u64| (bits.next() % (2 * size + 1)) as i128 - size as i128;
        for case in 0..3000 {
            let (n, q) = (1 + case % 4, 1 + case / 4 % 3);
            let m = q + 1;
            // `K = G G^T + N` has the floor `N`, and nothing is rounded.
            let g: Vec<i128> = (0..n * n).map(|_| small(3)).collect();
            let noise: Vec<i128> = (0..n).map(|_| 1 + small(2).abs()).collect();
            let entry = |at: usize| {
                let (i, j) = (at / n, at % n);
                let product: i128 = (0..n).map(|t| g[i * n + t] * g[j * n + t]).sum();
                product + if i == j { noise[i] } else { 0 }
            };
            let k: Vec<i128> = (0..n * n).map(entry).collect();
            let b: Vec<i128> = (0..n * m).map(|_| small(5)).collect();
            let numbers = |v: &[i128]| v.iter().map(|&v| v as f64).collect::<Vec<f64>>();

            // What this matrix has too much above the diagonal is missing below it.
            let skew = [0.0, pow2(-44), pow2(-20), 0.25][case / 12 % 4];
            let mut skewed = numbers(&k);
            for i in 0..n {
                for j in 0..i {
                    let part = skew * small(4) as f64;
                    skewed[i * n + j] -= part;
                    skewed[j * n + i] += part;
                }
            }
            let error = [0.0, pow2(-40), pow2(-12), 1.0][case / 48 % 4];
            let mut x = vec![0.0; n * m];
            for c in 0..m {
                let column: Vec<f64> = (0..n).map(|i| b[i * m + c] as f64).collect();
                for (i, v) in eliminate(&skewed, &column, n).into_iter().enumerate() {
                    x[i * m + c] = v + error * small(3) as f64;
                }
            }

            let k_star = vec![64.0; q];
            let got = bounds(&skewed, &numbers(&b), &x, &numbers(&noise), &k_star).unwrap();
            let column = |c: usize| -> Vec<i128> { (0..n).map(|i| b[i * m + c]).collect() };
            for j in 0..q {
                let [mean, det] = exact_form(&k, &column(0), &column(j + 1), n);
                let [form, _] = exact_form(&k, &column(j + 1), &column(j + 1), n);
                let [mean, var, det] = [mean, 64 * det - form, det].map(|v| v as f64);
                // A fused operation has the sign of the exact result.
                let distance = fma_f64(-got.mean_center[j], det, mean).abs();
                let most = got.mean_half_width[j] * det * (1.0 + 1e-15);
                assert!(distance <= most, "case {case}: {distance:e} > {most:e}");
                assert!(fma_f64(got.var_lo[j], det, -var) <= 0.0, "case {case}");
                assert!(fma_f64(got.var_hi[j], det, -var) >= 0.0, "case {case}");
                if skew <= pow2(-44) && error == 0.0 {
                    assert!(got.var_width[j] <= 1e-11, "case {case}");
                }
            }
        }
    }

    #[test]
    fn a_floor_above_the_matrix_is_an_error() {
        // `(1, -1)` has the eigenvalue 1/4, and `(1, 1)` has 7/4.
        let k = [1.0, 0.75, 0.75, 1.0];
        let b = [1.0, 3.0, -1.0, 2.0];
        let x = [4.0, 3.43, -4.0, -0.57];
        let l = [1.0, 0.0, 0.0, 1.0];
        let refuted = Some(GoalCertError::InvalidNoiseFloor);
        for (floor, x, error) in [
            (0.25, x, None),
            (0.2501, x, refuted),
            // Zeros prove nothing, but one unit vector does.
            (0.2501, [0.0; 4], None),
            (1.01, [0.0; 4], refuted),
        ] {
            let got = bounds(&k, &b, &x, &[floor; 2], &[9.0]);
            assert_eq!(got.err(), error, "{floor}");
        }
        // Without a step, `X` is the right-hand side.
        let (b, b_cm) = ([1.0, 1.0, -1.0, -1.0], [1.0, -1.0, 1.0, -1.0]);
        for (floor, error) in [(0.25, None), (0.3, refuted)] {
            let (d, k_star) = ([floor; 2], [9.0]);
            let by_rows = goal_cert_pcg_refine(&k, &d, &l, &b, &k_star, 1e-9, 1e-9, 0, 2, 2);
            let by_columns =
                goal_cert_pcg_refine_colmajor(&k, &d, &l, &b_cm, &k_star, 1e-9, 1e-9, 0, 2, 2);
            assert_eq!([by_rows.err(), by_columns.err()], [error; 2], "{floor}");
        }
    }

    #[test]
    fn a_floor_needs_room_for_the_rounding_of_the_matrix() {
        // The sum of one and the noise is rounded down. So the eigenvalue of `(1, -1)`, which is
        // exact here, is less than the noise.
        let noise = 1.0103999999999999e-06;
        let diagonal = 1.0 + noise;
        let eigenvalue = diagonal - 1.0;
        assert!(eigenvalue < noise);
        let k = [diagonal, 1.0, 1.0, diagonal];
        let bound = |floor: f64| {
            let b = [1.0, 1.0, -1.0, -1.0];
            let bounds = bounds(&k, &b, &[0.0; 4], &[floor; 2], &[0.0]).unwrap();
            // The exact form is `2 / eigenvalue`.
            fma_f64(bounds.u_diag[0], eigenvalue, -2.0)
        };
        assert!(bound(noise) < -1e-10);
        let lower = noise - 4.0 * 2.0 * unit_roundoff();
        assert!((0.0..1e-8).contains(&bound(lower)));
    }

    #[test]
    fn a_skew_part_that_overflows_is_an_error() {
        let k = [1.0, f64::MAX, -f64::MAX, 1.0];
        for x in [[0.0; 4], [1.0; 4]] {
            let got = bounds(&k, &[1.0; 4], &x, &[1.0; 2], &[2.0]);
            assert_eq!(got.err(), Some(GoalCertError::NonFinite));
        }
    }

    #[test]
    fn sums_next_to_the_largest_number_round_outward() {
        // With the last bit of the largest number as the unit, the exact sums are 1.5 and 2.5 below
        // it. The error of the first one comes out as a NaN.
        let below = |units: f64| f64::MAX - units * pow2(971);
        for (units, up, down) in [(1.5, 0.0, 2.0), (2.5, 2.0, 3.0)] {
            let small = units * pow2(971);
            assert_eq!(add_up(-small, f64::MAX), below(up));
            assert_eq!(add_down(-small, f64::MAX), below(down));
            assert_eq!(add_down(small, -f64::MAX), -below(up));
            assert_eq!(add_up(small, -f64::MAX), -below(down));
        }
    }
}
