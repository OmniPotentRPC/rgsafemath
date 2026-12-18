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
//! (single final nearest-even rounding) and all Gram/quadratic contractions use
//! [`crate::repro::repro_dot`].

use crate::exact::{DenseResidualError, gemm_exact_residual};
use crate::repro::repro_dot;
use alloc::{vec, vec::Vec};

/// Errors returned by [`goal_cert_gp_posterior`] and [`goal_cert_pcg_refine`].
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum GoalCertError {
    /// Matrix or vector dimension mismatch.
    Shape,
    /// Non-positive or non-finite noise diagonal entry `d_i <= 0`.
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
            Self::InvalidNoiseFloor => {
                f.write_str("noise floor diagonal must be strictly positive and finite")
            }
            Self::NonFinite => f.write_str("goal-certified posterior requires finite inputs"),
            Self::PivotBreakdown(idx) => f.write_fmt(format_args!(
                "coarse factor pivot breakdown at column {idx}"
            )),
        }
    }
}

/// Posterior enclosure returned by [`goal_cert_gp_posterior`].
///
/// Same value as [`GoalCertResult`]. The name is the one used by the
/// goal-certified PCG driver.
pub type GoalCertGpBounds = GoalCertResult;

/// Selective PCG refinement of a coarse factor, stopped by the Loewner rule.
#[derive(Clone, Debug)]
pub struct GoalCertRefineResult {
    /// Sharp posterior bounds at the refined iterate.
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
    /// Sharp midpoint estimate `T_{0,j} + U_{0,j} / 2` for each query `j`.
    pub mean_center: Vec<f64>,
    /// Sharp half-width `sqrt(U_{0,0} * U_{j,j}) / 2` for each query `j`.
    pub mean_half_width: Vec<f64>,
    /// Lower variance endpoint `k_{**,j} - T_{j,j} - U_{j,j}` for each query `j`.
    pub var_lo: Vec<f64>,
    /// Upper variance endpoint `k_{**,j} - T_{j,j}` for each query `j`.
    pub var_hi: Vec<f64>,
    /// Width `U_{j,j}` of each query variance interval.
    pub var_width: Vec<f64>,
    /// Exact single-rounding residual matrix `R = B - K X` (`n x (q + 1)`, row-major).
    pub residual: Vec<f64>,
    /// Residual Gram diagonal `U_{c,c} = sum_i R_{i,c}^2 / d_i` for all `q + 1` columns.
    pub u_diag: Vec<f64>,
}

impl GoalCertResult {
    /// Worst mean half-width across all query outputs.
    #[must_use]
    pub fn max_mean_half_width(&self) -> f64 {
        self.mean_half_width.iter().copied().fold(0.0f64, f64::max)
    }

    /// Worst variance interval width across all query outputs.
    #[must_use]
    pub fn max_var_width(&self) -> f64 {
        self.var_width.iter().copied().fold(0.0f64, f64::max)
    }

    /// Indices `j in 0..num_queries` whose mean or variance interval still exceeds
    /// `(mean_tol, var_tol)` and therefore require selective PCG refinement.
    #[must_use]
    pub fn unfinished_queries(&self, mean_tol: f64, var_tol: f64) -> Vec<usize> {
        let mut out = Vec::new();
        for j in 0..self.num_queries {
            if self.mean_half_width[j] > mean_tol || self.var_width[j] > var_tol {
                out.push(j);
            }
        }
        out
    }
}

/// Evaluate sharp Loewner-interval posterior mean and variance bounds for an
/// approximate solve `X ~ K^{-1} B` under `K >= diag(noise_floor) > 0`.
///
/// Layouts (all row-major):
/// - `k_mat`: `n x n` symmetric covariance matrix `K`
/// - `b_mat`: `n x m_rhs` RHS matrix `[y, k_*1, ..., k_*q]` (`m_rhs = q + 1 >= 2`)
/// - `x_mat`: `n x m_rhs` approximate solution matrix `X`
/// - `noise_floor`: length-`n` strictly positive diagonal lower bound `d_i`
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
    if noise_floor.iter().any(|&d| !d.is_finite() || d <= 0.0) {
        return Err(GoalCertError::InvalidNoiseFloor);
    }
    if k_star_diag.iter().any(|&v| !v.is_finite()) {
        return Err(GoalCertError::NonFinite);
    }

    // 1. Exact single-rounding residual R = B - K X (row-major n x m_rhs).
    let mut residual = vec![0.0f64; nm];
    gemm_exact_residual(k_mat, x_mat, b_mat, n, n, m_rhs, &mut residual).map_err(|e| match e {
        DenseResidualError::Shape => GoalCertError::Shape,
        DenseResidualError::NonFinite => GoalCertError::NonFinite,
    })?;

    // Extract column slices once for reproducible contractions.
    // Note: since K X = B - R, we have
    //   T_{a,b} = B_a^T X_b + X_a^T B_b - X_a^T (B_b - R_b) = B_a^T X_b + X_a^T R_b
    // Wait: let's keep the symmetric form T_{a,b} = (B_a^T X_b + B_b^T X_a + X_a^T R_b + X_b^T R_a - ...)?
    // Actually directly:
    //   X^T K X = X^T (B - R) = X^T B - X^T R
    //   T = B^T X + X^T B - X^T K X = B^T X + X^T R!
    // Symmetrized: T_{a,b} = 0.5 * ((B_a^T X_b + X_a^T R_b) + (B_b^T X_a + X_b^T R_a)).
    let mut b_cols = vec![vec![0.0f64; n]; m_rhs];
    let mut x_cols = vec![vec![0.0f64; n]; m_rhs];
    let mut r_cols = vec![vec![0.0f64; n]; m_rhs];
    let mut r_scaled = vec![vec![0.0f64; n]; m_rhs];
    for i in 0..n {
        let inv_d = 1.0 / noise_floor[i];
        let row_off = i * m_rhs;
        for c in 0..m_rhs {
            b_cols[c][i] = b_mat[row_off + c];
            x_cols[c][i] = x_mat[row_off + c];
            let rij = residual[row_off + c];
            r_cols[c][i] = rij;
            r_scaled[c][i] = rij * inv_d;
        }
    }

    let mut u_diag = vec![0.0f64; m_rhs];
    for c in 0..m_rhs {
        u_diag[c] = repro_dot(&r_cols[c], &r_scaled[c]).max(0.0);
    }
    let u00 = u_diag[0];

    let mut mean_center = Vec::with_capacity(q);
    let mut mean_half_width = Vec::with_capacity(q);
    let mut var_lo = Vec::with_capacity(q);
    let mut var_hi = Vec::with_capacity(q);
    let mut var_width = Vec::with_capacity(q);

    for (j, &kss) in k_star_diag.iter().enumerate().take(q) {
        let col = j + 1;
        // Symmetrized T_{0, col} = 0.5 * ((B_0^T X_col + X_0^T R_col) + (B_col^T X_0 + X_col^T R_0))
        let t_0j_a = repro_dot(&b_cols[0], &x_cols[col]) + repro_dot(&x_cols[0], &r_cols[col]);
        let t_0j_b = repro_dot(&b_cols[col], &x_cols[0]) + repro_dot(&x_cols[col], &r_cols[0]);
        let t_0j = 0.5 * (t_0j_a + t_0j_b);

        let u_0j = repro_dot(&r_cols[0], &r_scaled[col]);
        let u_jj = u_diag[col];
        let t_jj = repro_dot(&b_cols[col], &x_cols[col]) + repro_dot(&x_cols[col], &r_cols[col]);

        // Sharp Loewner mean interval: center T_{0,j} + U_{0,j}/2, radius sqrt(U_{0,0} U_{j,j})/2
        mean_center.push(t_0j + 0.5 * u_0j);
        mean_half_width.push(0.5 * sqrt_nonneg(u00 * u_jj));

        // Variance interval: [k_{**,j} - T_{j,j} - U_{j,j}, k_{**,j} - T_{j,j}]
        var_lo.push(kss - t_jj - u_jj);
        var_hi.push(kss - t_jj);
        var_width.push(u_jj);
    }

    Ok(GoalCertResult {
        num_queries: q,
        mean_center,
        mean_half_width,
        var_lo,
        var_hi,
        var_width,
        residual,
        u_diag,
    })
}

#[inline]
fn sqrt_nonneg(x: f64) -> f64 {
    if x <= 0.0 {
        return 0.0;
    }
    #[cfg(feature = "std")]
    {
        x.sqrt()
    }
    #[cfg(not(feature = "std"))]
    {
        let mut y = f64::from_bits((x.to_bits() >> 1) + 0x1ff8_0000_0000_0000);
        for _ in 0..7 {
            y = 0.5 * (y + x / y);
        }
        y
    }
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
        let mean_open = bounds.mean_half_width[j] > tau_mu;
        let var_open = bounds.var_width[j] > tau_var;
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
/// strictly positive and at most the diagonal noise that was added to `K`.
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
    if !tau_mu.is_finite() || !tau_var.is_finite() || tau_mu < 0.0 || tau_var < 0.0 {
        return Err(GoalCertError::NonFinite);
    }
    first_pivot_breakdown(l_mat, n)?;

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
        let cert = goal_cert_gp_posterior(k_mat, b_mat, &x, sigma2, k_star_star, n, m_rhs)?;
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
}

#[cfg(test)]
mod tests {
    use super::*;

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
}
