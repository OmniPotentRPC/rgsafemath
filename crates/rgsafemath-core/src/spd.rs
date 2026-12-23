// MIT License
// Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>

//! Factor of a dense symmetric matrix from its lower triangle.
//!
//! The factorization is the lower Cholesky factor of Higham, *Accuracy and
//! Stability of Numerical Algorithms*, 2nd ed., SIAM, 2002, chapter 10,
//! Algorithm 10.2 (`10.1137/1.9780898718027.ch10`): the pivot is the Schur
//! complement, and it is accepted only when it is finite and strictly positive.
//! A pivot that fails is returned with its column, its value, and the bound it
//! missed. Nothing is replaced by a floor.
//!
//! Each inner product is Dekker's error-free product accumulated by
//! [`Sum2::add_prod_dekker`], the `Dot2` product of Ogita, Rump, and Oishi,
//! *SIAM J. Sci. Comput.* 26, 1955–1988, 2005 (`10.1137/030601818`). A release
//! run of `cargo run --release --example spd_inner_product -p rgsafemath-core -- time`
//! and the same example's `factor` mode, scored against a 256-bit left-looking
//! factor, is why this product is used. On the Hilbert matrix of order 12 the
//! relative error of the factor was `0.0199934` with a plain product and
//! `1.66032e-6` with the compensated product. On the order-8 squared-exponential
//! kernel of length 1 it was `1.22331e-5` and `2.05299e-7`. On the 2 by 2 matrix
//! with off-diagonal `1 - 2^{-27}` it was `1.86265e-9` and `1.73472e-18`.
//! The plain product was smaller on the Hilbert matrix of order 4
//! (`1.00251e-15` against `4.13789e-15`) and on one random matrix of condition
//! about `1e4`. Median factor times, after one untimed call, were
//! `7.800000000e-8` s and `1.030000000e-7` s at order 3 (21 samples),
//! `2.130000000e-7` s and `9.880000000e-7` s at order 10 (21),
//! `7.871000000e-6` s and `9.908600000e-5` s at order 50 (21), and
//! `5.924530000e-4` s and `6.054229000e-3` s at order 200 (11). The first
//! number of each pair is the plain product.
//!
//! [`SpdFactor::proves_positive_definite`] runs a separate plain factorization,
//! because that is the rounding model of Rump, *BIT* 46, 433–452, 2006,
//! Corollary 2.4 (`10.1007/s10543-006-0056-1`). The 1-norm condition estimate
//! is Higham, *ACM Trans. Math. Softw.* 14, 381–396, 1988
//! (`10.1145/50063.214386`), in the `DLACN2` form with five iterations, applied
//! to the inverse by substitution.

use alloc::vec;
use alloc::vec::Vec;

use crate::eft::{Sum2, unit_roundoff};
use crate::elem::ln_certified;
use crate::siam::{ruiz_equilibrate, ruiz_equilibrate_colmajor, sqrt_f64};

/// Storage of a dense matrix.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StorageOrder {
    /// Entry `(i, j)` is at `i * n + j`.
    RowMajor,
    /// Entry `(i, j)` is at `j * n + i`.
    ColMajor,
}

/// A factorization was not completed.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum SpdFactorError {
    /// `n * n` does not match the slice, or a shift list is empty.
    Shape,
    /// Column `pivot` failed. `value` is the Schur complement, or the
    /// off-diagonal numerator when that quotient is not finite, and `bound`
    /// is the threshold it had to pass.
    Pivot {
        pivot: usize,
        value: f64,
        bound: f64,
    },
}

impl core::fmt::Display for SpdFactorError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::Shape => f.write_str("SPD factor shape mismatch"),
            Self::Pivot {
                pivot,
                value,
                bound,
            } => write!(
                f,
                "SPD pivot {pivot} has value {value:e} and fails bound {bound:e}"
            ),
        }
    }
}

#[cfg(feature = "std")]
impl std::error::Error for SpdFactorError {}

/// Lower Cholesky factor of `M = D (A + shift I) D`.
///
/// `A` is read from its lower triangle. `D` is the identity unless
/// [`SpdFactor::factor_equilibrated`] was used. [`SpdFactor::forward`] and
/// [`SpdFactor::backward`] solve with `L` and do not remove `D`.
/// [`SpdFactor::solve`], [`SpdFactor::inverse`], [`SpdFactor::log_det`],
/// [`SpdFactor::cond_one_norm`], [`SpdFactor::proves_positive_definite`], and
/// [`SpdFactor::lambda_min_lower`] refer to `A + shift I`.
#[derive(Clone, Debug)]
pub struct SpdFactor {
    n: usize,
    order: StorageOrder,
    l: Vec<f64>,
    shift: f64,
    scale: Option<Vec<f64>>,
    one_norm: f64,
    proved: bool,
    lambda_min_lower: Option<f64>,
}

impl SpdFactor {
    /// Factors the lower triangle. The strict upper triangle is not read.
    pub fn factor(a: &[f64], n: usize, order: StorageOrder) -> Result<Self, SpdFactorError> {
        build(a, n, order, 0.0, None)
    }

    /// Factors `A + shift * I` from the lower triangle of `A`.
    pub fn factor_with_shift(
        a: &[f64],
        n: usize,
        order: StorageOrder,
        shift: f64,
    ) -> Result<Self, SpdFactorError> {
        build(a, n, order, shift, None)
    }

    /// Tries each shift in order and returns the shift whose factor completed.
    ///
    /// The caller supplies the ladder. An empty list is [`SpdFactorError::Shape`].
    /// A non-positive pivot tries the next shift. The error of the last shift
    /// is returned when none complete.
    pub fn factor_with_shifts(
        a: &[f64],
        n: usize,
        order: StorageOrder,
        shifts: &[f64],
    ) -> Result<(Self, f64), SpdFactorError> {
        if shifts.is_empty() {
            return Err(SpdFactorError::Shape);
        }
        let mut last = Err(SpdFactorError::Shape);
        for &shift in shifts {
            match Self::factor_with_shift(a, n, order, shift) {
                Ok(factor) => return Ok((factor, shift)),
                Err(SpdFactorError::Shape) => return Err(SpdFactorError::Shape),
                Err(err) => last = Err(err),
            }
        }
        last
    }

    /// Factors `D (A + shift * I) D`.
    ///
    /// `D` is the Ruiz scale of `A + shift * I` (`10.1137/18M1229511`, the
    /// crate's [`ruiz_equilibrate`]). The row scale is kept when it equals the
    /// column scale; otherwise the geometric mean is kept. That one diagonal
    /// is applied to the original shifted matrix, so `M` stays symmetric.
    pub fn factor_equilibrated(
        a: &[f64],
        n: usize,
        order: StorageOrder,
        shift: f64,
        max_iters: usize,
        tol: f64,
    ) -> Result<Self, SpdFactorError> {
        build(a, n, order, shift, Some((max_iters, tol)))
    }

    /// Overwrites `a` with `L` in the same storage order and zeroes the strict
    /// upper triangle. The returned factor owns an identical copy.
    pub fn factor_into(
        a: &mut [f64],
        n: usize,
        order: StorageOrder,
    ) -> Result<Self, SpdFactorError> {
        let factor = Self::factor(a, n, order)?;
        a.copy_from_slice(&factor.l);
        Ok(factor)
    }

    /// Matrix order.
    #[must_use]
    pub fn dimension(&self) -> usize {
        self.n
    }

    /// Storage order of [`Self::lower`].
    #[must_use]
    pub fn order(&self) -> StorageOrder {
        self.order
    }

    /// Diagonal shift added before factoring.
    #[must_use]
    pub fn shift(&self) -> f64 {
        self.shift
    }

    /// Positive equilibration diagonal, when one was applied.
    pub fn scale(&self) -> Option<&[f64]> {
        self.scale.as_deref()
    }

    /// Lower factor of `M`, strict upper triangle zero, in [`Self::order`].
    #[must_use]
    pub fn lower(&self) -> &[f64] {
        &self.l
    }

    /// Solves `L y = b`. `b` and `y` may be the same slice.
    pub fn forward(&self, b: &[f64], y: &mut [f64]) -> Result<(), SpdFactorError> {
        let n = self.n;
        if b.len() != n || y.len() != n {
            return Err(SpdFactorError::Shape);
        }
        for i in 0..n {
            let mut acc = Sum2::from_value(b[i]);
            for k in 0..i {
                acc.add_prod_dekker(-self.l[at(self.order, n, i, k)], y[k]);
            }
            let lii = self.l[at(self.order, n, i, i)];
            let value = acc.value();
            let yi = value / lii;
            if !yi.is_finite() {
                return Err(SpdFactorError::Pivot {
                    pivot: i,
                    value,
                    bound: lii,
                });
            }
            y[i] = yi;
        }
        Ok(())
    }

    /// Solves `L^T x = y`. `y` and `x` may be the same slice.
    pub fn backward(&self, y: &[f64], x: &mut [f64]) -> Result<(), SpdFactorError> {
        let n = self.n;
        if y.len() != n || x.len() != n {
            return Err(SpdFactorError::Shape);
        }
        for i in (0..n).rev() {
            let mut acc = Sum2::from_value(y[i]);
            for k in (i + 1)..n {
                acc.add_prod_dekker(-self.l[at(self.order, n, k, i)], x[k]);
            }
            let lii = self.l[at(self.order, n, i, i)];
            let value = acc.value();
            let xi = value / lii;
            if !xi.is_finite() {
                return Err(SpdFactorError::Pivot {
                    pivot: i,
                    value,
                    bound: lii,
                });
            }
            x[i] = xi;
        }
        Ok(())
    }

    /// Solves `(A + shift * I) X = B` for `nrhs` columns.
    ///
    /// Row-major `B` stores entry `(i, column)` at `i * nrhs + column`.
    /// Column-major `B` stores it at `column * n + i`. `b` and `x` may alias.
    pub fn solve(
        &self,
        b: &[f64],
        x: &mut [f64],
        nrhs: usize,
        order: StorageOrder,
    ) -> Result<(), SpdFactorError> {
        let n = self.n;
        let need = n.checked_mul(nrhs).ok_or(SpdFactorError::Shape)?;
        if b.len() != need || x.len() != need {
            return Err(SpdFactorError::Shape);
        }
        if n == 0 || nrhs == 0 {
            return Ok(());
        }
        let mut rhs = vec![0.0; n];
        let mut column = vec![0.0; n];
        for r in 0..nrhs {
            for i in 0..n {
                rhs[i] = b[rhs_at(order, n, nrhs, i, r)];
            }
            self.solve_one(&rhs, &mut column)?;
            for i in 0..n {
                x[rhs_at(order, n, nrhs, i, r)] = column[i];
            }
        }
        Ok(())
    }

    /// `ln det(A + shift * I)`. The empty matrix has log-determinant `0`.
    #[must_use]
    pub fn log_det(&self) -> f64 {
        let mut acc = Sum2::new();
        let n = self.n;
        for i in 0..n {
            let ln_l = ln_certified(self.l[at(self.order, n, i, i)]);
            acc.add(ln_l);
            acc.add(ln_l);
            if let Some(scale) = &self.scale {
                let ln_d = ln_certified(scale[i]);
                acc.add(-ln_d);
                acc.add(-ln_d);
            }
        }
        acc.value()
    }

    /// Writes `(A + shift * I)^{-1}` in `order`.
    pub fn inverse(&self, out: &mut [f64], order: StorageOrder) -> Result<(), SpdFactorError> {
        let n = self.n;
        let nn = n.checked_mul(n).ok_or(SpdFactorError::Shape)?;
        if out.len() != nn {
            return Err(SpdFactorError::Shape);
        }
        let mut rhs = vec![0.0; n];
        let mut column = vec![0.0; n];
        for j in 0..n {
            rhs.fill(0.0);
            if n > 0 {
                rhs[j] = 1.0;
            }
            self.solve_one(&rhs, &mut column)?;
            for i in 0..n {
                out[at(order, n, i, j)] = column[i];
            }
        }
        Ok(())
    }

    /// Estimate of `||A + shift I||_1 * ||(A + shift I)^{-1}||_1`.
    ///
    /// The empty matrix has no 1-norm estimate here, so the result is
    /// [`SpdFactorError::Shape`].
    pub fn cond_one_norm(&self) -> Result<f64, SpdFactorError> {
        if self.n == 0 {
            return Err(SpdFactorError::Shape);
        }
        let est = self.inverse_one_norm()?;
        Ok(self.one_norm * est)
    }

    /// `true` when `A + shift * I` is positive definite by Rump's Corollary 2.4,
    /// or because every off-diagonal entry below the diagonal is zero and every
    /// shifted diagonal entry is finite and positive.
    ///
    /// A completed factor is not by itself this proof. The plain verification
    /// factorization can reject a matrix whose compensated factor succeeded.
    #[must_use]
    pub fn proves_positive_definite(&self) -> bool {
        self.proved
    }

    /// Smallest eigenvalue of `A + shift * I` when that matrix is diagonal.
    ///
    /// The value is the minimum shifted diagonal, which is exact. A non-diagonal
    /// matrix returns [`None`]: Corollary 2.4 proves positivity without a
    /// positive lower bound.
    pub fn lambda_min_lower(&self) -> Option<f64> {
        self.lambda_min_lower
    }

    fn solve_one(&self, b: &[f64], x: &mut [f64]) -> Result<(), SpdFactorError> {
        let n = self.n;
        if b.len() != n || x.len() != n {
            return Err(SpdFactorError::Shape);
        }
        let mut z = vec![0.0; n];
        if let Some(scale) = &self.scale {
            for i in 0..n {
                z[i] = scale[i] * b[i];
            }
        } else {
            z.copy_from_slice(b);
        }
        let mut y = vec![0.0; n];
        self.forward(&z, &mut y)?;
        self.backward(&y, x)?;
        if let Some(scale) = &self.scale {
            for i in 0..n {
                let xi = scale[i] * x[i];
                if !xi.is_finite() {
                    return Err(SpdFactorError::Pivot {
                        pivot: i,
                        value: x[i],
                        bound: scale[i],
                    });
                }
                x[i] = xi;
            }
        }
        Ok(())
    }

    /// `DLACN2` applied to `(A + shift I)^{-1}`.
    fn inverse_one_norm(&self) -> Result<f64, SpdFactorError> {
        let n = self.n;
        if n == 1 {
            let mut y = [0.0];
            self.solve_one(&[1.0], &mut y)?;
            return Ok(y[0].abs());
        }
        let mut x = vec![1.0 / (n as f64); n];
        let mut v = vec![0.0; n];
        self.solve_one(&x, &mut v)?;
        let mut est = asum(&v);
        for i in 0..n {
            x[i] = sign_one(v[i]);
        }
        let mut isgn = x.clone();
        self.solve_one(&x, &mut v)?;
        let mut j = argmax_abs(&v);
        let mut iteration = 2usize;
        loop {
            x.fill(0.0);
            x[j] = 1.0;
            self.solve_one(&x, &mut v)?;
            let est_old = est;
            est = asum(&v);
            let repeated = (0..n).all(|i| sign_one(v[i]) == isgn[i]);
            if repeated || est <= est_old {
                break;
            }
            for i in 0..n {
                x[i] = sign_one(v[i]);
                isgn[i] = x[i];
            }
            self.solve_one(&x, &mut v)?;
            let j_last = j;
            j = argmax_abs(&v);
            if v[j_last].abs() != v[j].abs() && iteration < 5 {
                iteration += 1;
                continue;
            }
            break;
        }
        let mut alt = 1.0;
        let nm1 = (n - 1) as f64;
        for (i, slot) in x.iter_mut().enumerate() {
            *slot = alt * (1.0 + (i as f64) / nm1);
            alt = -alt;
        }
        self.solve_one(&x, &mut v)?;
        let temp = 2.0 * (asum(&v) / (3.0 * (n as f64)));
        if temp > est {
            est = temp;
        }
        Ok(est)
    }
}

fn build(
    a: &[f64],
    n: usize,
    order: StorageOrder,
    shift: f64,
    equilibrate: Option<(usize, f64)>,
) -> Result<SpdFactor, SpdFactorError> {
    let mut m = load(a, n, order, shift)?;
    let norm = one_norm(&m, n, order);
    let (proved, lambda) = certify(&m, n, order);
    let scale = match equilibrate {
        Some((max_iters, tol)) if n > 0 => {
            Some(apply_equilibration(&mut m, n, order, max_iters, tol)?)
        }
        _ => None,
    };
    cholesky(&mut m, n, order)?;
    Ok(SpdFactor {
        n,
        order,
        l: m,
        shift,
        scale,
        one_norm: norm,
        proved,
        lambda_min_lower: lambda,
    })
}

fn load(a: &[f64], n: usize, order: StorageOrder, shift: f64) -> Result<Vec<f64>, SpdFactorError> {
    let nn = n.checked_mul(n).ok_or(SpdFactorError::Shape)?;
    if a.len() != nn {
        return Err(SpdFactorError::Shape);
    }
    let mut m = vec![0.0; nn];
    for j in 0..n {
        for i in j..n {
            let v = a[at(order, n, i, j)];
            m[at(order, n, i, j)] = v;
            if i != j {
                m[at(order, n, j, i)] = v;
            }
        }
        m[at(order, n, j, j)] += shift;
    }
    Ok(m)
}

fn one_norm(m: &[f64], n: usize, order: StorageOrder) -> f64 {
    let mut max = 0.0;
    for j in 0..n {
        let mut sum = 0.0;
        for i in 0..n {
            sum += m[at(order, n, i, j)].abs();
        }
        if sum > max {
            max = sum;
        }
    }
    max
}

fn cholesky(m: &mut [f64], n: usize, order: StorageOrder) -> Result<(), SpdFactorError> {
    for j in 0..n {
        let diag = m[at(order, n, j, j)];
        let s = schur(m, n, order, diag, j, j);
        let root = pivot_root(j, s)?;
        m[at(order, n, j, j)] = root;
        for i in (j + 1)..n {
            let t = schur(m, n, order, m[at(order, n, i, j)], i, j);
            let entry = t / root;
            if !entry.is_finite() {
                return Err(SpdFactorError::Pivot {
                    pivot: j,
                    value: t,
                    bound: root,
                });
            }
            m[at(order, n, i, j)] = entry;
        }
        for k in (j + 1)..n {
            m[at(order, n, j, k)] = 0.0;
        }
    }
    Ok(())
}

/// Compensated `a_ij - sum_k L_ik L_jk`. The products use Dekker's `two_prod`.
fn schur(m: &[f64], n: usize, order: StorageOrder, aij: f64, i: usize, j: usize) -> f64 {
    let mut acc = Sum2::from_value(aij);
    for k in 0..j {
        acc.add_prod_dekker(-m[at(order, n, i, k)], m[at(order, n, j, k)]);
    }
    acc.value()
}

fn pivot_root(pivot: usize, value: f64) -> Result<f64, SpdFactorError> {
    if !(value.is_finite() && value > 0.0) {
        let bound = if value.is_infinite() && value.is_sign_positive() {
            f64::MAX
        } else {
            0.0
        };
        return Err(SpdFactorError::Pivot {
            pivot,
            value,
            bound,
        });
    }
    let root = sqrt_f64(value);
    if !(root.is_finite() && root > 0.0) {
        return Err(SpdFactorError::Pivot {
            pivot,
            value,
            bound: 0.0,
        });
    }
    Ok(root)
}

fn apply_equilibration(
    m: &mut [f64],
    n: usize,
    order: StorageOrder,
    max_iters: usize,
    tol: f64,
) -> Result<Vec<f64>, SpdFactorError> {
    let mut probe = m.to_vec();
    let (row_scale, col_scale) = match order {
        StorageOrder::RowMajor => ruiz_equilibrate(&mut probe, n, n, max_iters, tol),
        StorageOrder::ColMajor => ruiz_equilibrate_colmajor(&mut probe, n, n, max_iters, tol),
    };
    let mut scale = vec![0.0; n];
    for i in 0..n {
        if !(row_scale[i].is_finite() && row_scale[i] > 0.0) {
            return Err(SpdFactorError::Pivot {
                pivot: i,
                value: row_scale[i],
                bound: 0.0,
            });
        }
        if !(col_scale[i].is_finite() && col_scale[i] > 0.0) {
            return Err(SpdFactorError::Pivot {
                pivot: i,
                value: col_scale[i],
                bound: 0.0,
            });
        }
        let d = if row_scale[i] == col_scale[i] {
            row_scale[i]
        } else {
            let mean = sqrt_f64(row_scale[i] * col_scale[i]);
            if !(mean.is_finite() && mean > 0.0) {
                return Err(SpdFactorError::Pivot {
                    pivot: i,
                    value: row_scale[i],
                    bound: col_scale[i],
                });
            }
            mean
        };
        scale[i] = d;
    }
    for j in 0..n {
        for i in j..n {
            let v = (scale[i] * m[at(order, n, i, j)]) * scale[j];
            if !v.is_finite() {
                return Err(SpdFactorError::Pivot {
                    pivot: j,
                    value: v,
                    bound: 0.0,
                });
            }
            m[at(order, n, i, j)] = v;
            if i != j {
                m[at(order, n, j, i)] = v;
            }
        }
    }
    Ok(scale)
}

fn certify(m: &[f64], n: usize, order: StorageOrder) -> (bool, Option<f64>) {
    if n == 0 {
        return (true, None);
    }
    if let Some(min_diag) = diagonal_eigenvalue(m, n, order) {
        return (true, Some(min_diag));
    }
    (rump_proves(m, n, order), None)
}

/// Minimum diagonal when every strictly lower entry is zero.
fn diagonal_eigenvalue(m: &[f64], n: usize, order: StorageOrder) -> Option<f64> {
    let mut min_diag = f64::INFINITY;
    for j in 0..n {
        let diag = m[at(order, n, j, j)];
        if !(diag.is_finite() && diag > 0.0) {
            return None;
        }
        if diag < min_diag {
            min_diag = diag;
        }
        for i in (j + 1)..n {
            if m[at(order, n, i, j)] != 0.0 {
                return None;
            }
        }
    }
    Some(min_diag)
}

/// Corollary 2.4 on a dense matrix, without the listing's scale variable.
///
/// Theorem 2.3 sets `M = 3 (2n + max a_νν)` from the diagonal of the matrix
/// that is tested. Algorithm 1's listing stores the largest van der Sluis
/// scale in that variable when it does not scale, and that scale can be
/// smaller than the largest diagonal. The shift below uses the largest
/// diagonal. Scaling and minimum-degree order are omitted; either can only
/// make a later success easier, so a success without them is still a proof.
/// The bound is refused when `n >= 67_108_861`, where `(t + 3) eps` is no
/// longer the paper's exact simplified alpha, and when a computed bound is
/// not a positive normal number.
fn rump_proves(a: &[f64], n: usize, order: StorageOrder) -> bool {
    if n >= 67_108_861 {
        return false;
    }
    let eps = unit_roundoff();
    let eta = f64::from_bits(1);
    let mut m = vec![0.0; n * n];
    let mut max_diag = 0.0;
    for j in 0..n {
        for i in j..n {
            let v = a[at(order, n, i, j)];
            m[i * n + j] = v;
            if i != j {
                m[j * n + i] = v;
            }
        }
        let diag = m[j * n + j];
        if !(diag.is_finite() && diag > 0.0) {
            return false;
        }
        if diag > max_diag {
            max_diag = diag;
        }
    }
    let one_minus_3eps = 1.0 - 3.0 * eps;
    if one_minus_3eps <= 0.0 {
        return false;
    }
    let mut dtd = 0.0;
    for j in 0..n {
        let alpha = (j as f64 + 3.0) * eps;
        let prod = alpha * m[j * n + j];
        if !(prod.is_finite() && prod > 0.0) {
            return false;
        }
        let root = sqrt_f64(prod);
        let dj = root / one_minus_3eps;
        if !(dj.is_finite() && dj >= f64::MIN_POSITIVE) {
            return false;
        }
        dtd += dj * dj;
    }
    if !dtd.is_finite() {
        return false;
    }
    let n_f = n as f64;
    let c0 = ((3.0 * n_f) * (2.0 * n_f + max_diag) / one_minus_3eps) * eta;
    let den_n = 1.0 - (n_f + 2.0) * eps;
    let den_2 = 1.0 - 2.0 * eps;
    if !(c0.is_finite() && den_n > 0.0 && den_2 > 0.0) {
        return false;
    }
    let c = (dtd / den_n + c0) / den_2;
    if !(c.is_finite() && c >= f64::MIN_POSITIVE) {
        return false;
    }
    let phi = eps * (1.0 + 2.0 * eps);
    for i in 0..n {
        let shifted = m[i * n + i] - c;
        if !shifted.is_finite() {
            return false;
        }
        m[i * n + i] = shifted - phi * shifted.abs();
    }
    plain_chol_succeeds(&mut m, n)
}

fn plain_chol_succeeds(m: &mut [f64], n: usize) -> bool {
    for j in 0..n {
        let mut s = m[j * n + j];
        for k in 0..j {
            let ljk = m[j * n + k];
            s -= ljk * ljk;
        }
        if !(s.is_finite() && s > 0.0) {
            return false;
        }
        let root = sqrt_f64(s);
        if !(root.is_finite() && root > 0.0) {
            return false;
        }
        m[j * n + j] = root;
        for i in (j + 1)..n {
            let mut t = m[i * n + j];
            for k in 0..j {
                t -= m[i * n + k] * m[j * n + k];
            }
            let entry = t / root;
            if !entry.is_finite() {
                return false;
            }
            m[i * n + j] = entry;
        }
    }
    true
}

#[inline]
fn at(order: StorageOrder, n: usize, i: usize, j: usize) -> usize {
    match order {
        StorageOrder::RowMajor => i * n + j,
        StorageOrder::ColMajor => j * n + i,
    }
}

#[inline]
fn rhs_at(order: StorageOrder, n: usize, nrhs: usize, i: usize, column: usize) -> usize {
    match order {
        StorageOrder::RowMajor => i * nrhs + column,
        StorageOrder::ColMajor => column * n + i,
    }
}

fn sign_one(x: f64) -> f64 {
    if x >= 0.0 { 1.0 } else { -1.0 }
}

fn asum(x: &[f64]) -> f64 {
    let mut sum = 0.0;
    for &value in x {
        sum += value.abs();
    }
    sum
}

fn argmax_abs(x: &[f64]) -> usize {
    let mut index = 0;
    let mut best = 0.0;
    for (i, &value) in x.iter().enumerate() {
        let magnitude = value.abs();
        if magnitude > best {
            best = magnitude;
            index = i;
        }
    }
    index
}
