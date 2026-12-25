// MIT License
// Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>

//! Cholesky factor of a dense symmetric positive definite matrix.
//!
//! [`SpdFactor`] holds the lower triangular `L` with `L L^T = A + shift I`. Only the lower
//! triangle of `A` is read. The solutions, the log-determinant, the inverse and the condition
//! estimate refer to `A + shift I`. A pivot that is not finite and positive is an error with its
//! column and its value; no entry is ever replaced by a floor.
//!
//! A factorization that completes is no proof that the matrix is positive definite, and one that
//! fails does not disprove it. [`proves_positive_definite`] gives the proof.
//!
//! # Rounding errors
//!
//! The columns are formed from left to right (Higham, *Accuracy and Stability of Numerical
//! Algorithms*, 2nd ed., SIAM 2002, chapter 10, <https://doi.org/10.1137/1.9780898718027>), every
//! inner product with the compensated `Dot2` of Ogita, Rump and Oishi (SIAM J. Sci. Comput. 26,
//! 1955, 2005, <https://doi.org/10.1137/030601818>). Let `M` be `A + shift I` with its diagonal
//! rounded. Without overflow and underflow, with `u = 2^-53` and up to the order `n = 2^25`,
//!
//! - `|M - L L^T|_ij <= 4 u sqrt(m_ii m_jj)`,
//! - `|b - M x| <= 8 u |L| |L^T| |x|` for every solution `x`.
//!
//! Ordinary inner products have a multiple of `n u` in both places.
//!
//! The matrix needs no equilibration. With a diagonal `D` of powers of two the factor of `D A D`
//! is `D L` bit for bit, and whether the factorization completes depends on the matrix scaled to
//! a unit diagonal (Higham 2002, section 10.1).
//!
//! # Speed
//!
//! A loop over rows with ordinary products is faster for small matrices, because only the
//! compensated columns use vector instructions here. On one core of a Xeon Platinum 8358 a
//! factorization takes 3.4 times as long as that loop at `n = 10`, 1.3 times at `n = 50` and
//! 0.58 times at `n = 200`. The loss at the measured orders is at most 6 us, so there is no
//! variant without the compensation.

use alloc::vec;
use alloc::vec::Vec;

use crate::eft::{Sum2, two_sum, unit_roundoff};
use crate::elem::{ln_certified, pow2_normal};
use crate::environment::in_default;
use crate::shared::for_rows;

mod triangle;

use triangle::{Triangle, product_ns};

/// Storage of a dense matrix.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StorageOrder {
    /// Entry `(i, j)` is at `i * columns + j`.
    RowMajor,
    /// Entry `(i, j)` is at `j * rows + i`.
    ColMajor,
}

/// Why a factorization or a solution failed.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum SpdFactorError {
    /// A slice does not have the length that the dimensions ask for, or no shift was given.
    Shape,
    /// The pivot `value = a_jj + shift - sum_k L_jk^2` of `column` is not finite and positive.
    /// It is a NaN when row `column` of the factor holds an entry that is not finite.
    Pivot { column: usize, value: f64 },
    /// Entry `index` of the result is not finite.
    NonFinite { index: usize },
}

impl core::fmt::Display for SpdFactorError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::Shape => f.write_str("incompatible dimensions for the Cholesky factor"),
            Self::Pivot { column, value } => {
                write!(
                    f,
                    "Cholesky pivot {value:e} of column {column} is not finite and positive"
                )
            }
            Self::NonFinite { index } => write!(f, "entry {index} of the result is not finite"),
        }
    }
}

impl core::error::Error for SpdFactorError {}

/// Lower Cholesky factor `L` of `A + shift I`.
///
/// ```
/// use rgsafemath_core::{SpdFactor, StorageOrder};
///
/// let factor = SpdFactor::factor([4.0, 0.0, 2.0, 5.0], 2, StorageOrder::RowMajor)?;
/// let mut x = [8.0, 8.0];
/// factor.solve(&mut x, 1, StorageOrder::ColMajor)?;
/// assert_eq!(x, [1.5, 1.0]);
/// # Ok::<(), rgsafemath_core::SpdFactorError>(())
/// ```
#[derive(Clone, Debug)]
pub struct SpdFactor {
    lower: Triangle,
    /// `L^T` with its rows and its columns in the opposite order, which is a lower triangle too.
    reversed: Triangle,
    shift: f64,
    /// 1-norm of `A + shift I`.
    norm: f64,
}

/// The lower triangle of a symmetric matrix in the storage of the caller.
#[derive(Clone, Copy)]
struct Stored<'a> {
    a: &'a [f64],
    down: usize,
    right: usize,
}

impl<'a> Stored<'a> {
    fn new(a: &'a [f64], n: usize, order: StorageOrder) -> Result<Self, SpdFactorError> {
        if n.checked_mul(n) != Some(a.len()) {
            return Err(SpdFactorError::Shape);
        }
        let [down, right] = match order {
            StorageOrder::RowMajor => [n, 1],
            StorageOrder::ColMajor => [1, n],
        };
        Ok(Self { a, down, right })
    }

    /// The entry in row `i` and column `j <= i`.
    #[inline(always)]
    fn at(self, i: usize, j: usize) -> f64 {
        self.a[i * self.down + j * self.right]
    }
}

impl SpdFactor {
    /// Factors `A` of order `n`.
    pub fn factor(
        a: impl AsRef<[f64]>,
        n: usize,
        order: StorageOrder,
    ) -> Result<Self, SpdFactorError> {
        Self::build(a.as_ref(), n, order, 0.0)
    }

    /// Factors `A + shift I`, whose diagonal is rounded once.
    pub fn factor_with_shift(
        a: impl AsRef<[f64]>,
        n: usize,
        order: StorageOrder,
        shift: f64,
    ) -> Result<Self, SpdFactorError> {
        Self::build(a.as_ref(), n, order, shift)
    }

    /// Factors `A + shift I` with the first of `shifts` for which the factorization completes.
    ///
    /// [`Self::shift`] tells which one that is. When all fail, the error is that of the last.
    pub fn factor_with_shifts(
        a: &[f64],
        n: usize,
        order: StorageOrder,
        shifts: &[f64],
    ) -> Result<Self, SpdFactorError> {
        let mut result = Err(SpdFactorError::Shape);
        for &shift in shifts {
            result = Self::build(a, n, order, shift);
            if !matches!(result, Err(SpdFactorError::Pivot { .. })) {
                break;
            }
        }
        result
    }

    // With `t = m_ij - sum_{k<j} L_ik L_jk` the pair of a compensated sum gives a `v` with
    // `|v - t| <= u |t| + gamma_{j+1}^2 (|m_ij| + sum_{k<j} |L_ik L_jk|)`. The quotient adds
    // `u |v|`, the root `2 u |v|`. Hence `|M - L L^T|_ij` is at most
    // `3 u |L_ij L_jj| + 2 gamma_{n+2}^2 (|L| |L^T|)_ij`, and by the Cauchy-Schwarz inequality
    // `(3 u + 2 gamma_{n+2}^2) sqrt(m_ii m_jj)`, terms in `u^2` included.
    fn build(a: &[f64], n: usize, order: StorageOrder, shift: f64) -> Result<Self, SpdFactorError> {
        let a = Stored::new(a, n, order)?;
        in_default(|| {
            let mut lower = Triangle::from_fn(n, |i, j| {
                let entry = a.at(i, j);
                if i == j { entry + shift } else { entry }
            });
            let norm = lower.symmetric_norm();
            lower
                .factor::<true>()
                .map_err(|(column, value)| SpdFactorError::Pivot { column, value })?;
            let reversed = Triangle::from_fn(n, |i, j| lower.at(n - 1 - j, n - 1 - i));
            Ok(Self {
                lower,
                reversed,
                shift,
                norm,
            })
        })
    }

    /// Order of the matrix.
    #[must_use]
    pub fn dimension(&self) -> usize {
        self.lower.order()
    }

    /// The shift that was added to the diagonal.
    #[must_use]
    pub fn shift(&self) -> f64 {
        self.shift
    }

    /// `L` with zeros above the diagonal.
    #[must_use]
    pub fn lower(&self, order: StorageOrder) -> Vec<f64> {
        let n = self.dimension();
        let mut out = vec![0.0; n * n];
        for i in 0..n {
            for j in 0..=i {
                let index = match order {
                    StorageOrder::RowMajor => i * n + j,
                    StorageOrder::ColMajor => j * n + i,
                };
                out[index] = self.lower.at(i, j);
            }
        }
        out
    }

    /// Replaces the `nrhs` columns of `x` by the solutions of `L y = x`.
    pub fn forward(
        &self,
        x: &mut [f64],
        nrhs: usize,
        order: StorageOrder,
    ) -> Result<(), SpdFactorError> {
        self.each_column(x, nrhs, order, [true, false])
    }

    /// Replaces the `nrhs` columns of `x` by the solutions of `L^T y = x`.
    pub fn backward(
        &self,
        x: &mut [f64],
        nrhs: usize,
        order: StorageOrder,
    ) -> Result<(), SpdFactorError> {
        self.each_column(x, nrhs, order, [false, true])
    }

    /// Replaces the `nrhs` columns of `x` by the solutions of `(A + shift I) y = x`.
    pub fn solve(
        &self,
        x: &mut [f64],
        nrhs: usize,
        order: StorageOrder,
    ) -> Result<(), SpdFactorError> {
        self.each_column(x, nrhs, order, [true, true])
    }

    /// `ln det(A + shift I)`, 0 for the empty matrix.
    #[must_use]
    pub fn log_det(&self) -> f64 {
        in_default(|| {
            let mut sum = Sum2::new();
            for j in 0..self.dimension() {
                sum.add(ln_certified(self.lower.at(j, j)));
            }
            2.0 * sum.value()
        })
    }

    /// The inverse of `A + shift I`. Entries `(i, j)` and `(j, i)` are the same number.
    pub fn inverse(&self) -> Result<Vec<f64>, SpdFactorError> {
        let n = self.dimension();
        let mut out = vec![0.0; n * n];
        let ns = product_ns(true) * (n as f64) * (n as f64) * (n as f64) / 3.0;
        in_default(|| {
            let scratch = || vec![[0.0; 8]; n];
            for_rows(&mut out, 8 * n, ns, scratch, |x, block, columns| {
                // Eight columns of the unit matrix. Their solutions are zero before row `first`
                // in the first step, and not needed there in the second.
                let first = 8 * block;
                x.fill([0.0; 8]);
                for (c, x) in x[first..].iter_mut().take(8).enumerate() {
                    x[c] = 1.0;
                }
                self.lower.solve(x, block);
                let x = &mut x[first..];
                x.reverse();
                self.reversed.solve(x, 0);
                for (c, column) in columns.chunks_exact_mut(n).enumerate() {
                    for (out, x) in column[first + c..].iter_mut().rev().zip(&*x) {
                        *out = x[c];
                    }
                }
            });
        });
        for first in (0..n).step_by(8) {
            for i in first..n {
                for j in first..i.min(first + 8) {
                    out[i * n + j] = out[j * n + i];
                }
            }
        }
        all_finite(&out)?;
        Ok(out)
    }

    /// Estimate of the condition number `||M||_1 ||M^-1||_1` of `M = A + shift I`.
    ///
    /// The norm of the inverse is taken from at most ten solutions (Higham, ACM Trans. Math.
    /// Softw. 14, 381, 1988, <https://doi.org/10.1145/50063.214386>, with the iteration of
    /// LAPACK's `DLACN2`), so the estimate is a lower bound but for rounding errors. The empty
    /// matrix has the condition number 1.
    #[must_use]
    pub fn cond_one_norm(&self) -> f64 {
        if self.dimension() == 0 {
            return 1.0;
        }
        in_default(|| self.norm * self.norm_of_inverse())
    }

    fn norm_of_inverse(&self) -> f64 {
        let n = self.dimension();
        let apply_inverse = |x: &mut [f64]| {
            self.apply(x.as_chunks_mut::<1>().0, [true, true]);
            x.iter().map(|v| v.abs()).sum::<f64>()
        };
        let mut x = vec![1.0 / n as f64; n];
        let mut norm = apply_inverse(&mut x);
        if n == 1 {
            return norm;
        }
        let mut signs = vec![0.0; n];
        let mut column = None;
        for _ in 0..4 {
            let mut repeated = true;
            for (sign, v) in signs.iter_mut().zip(&mut x) {
                *v = if *v >= 0.0 { 1.0 } else { -1.0 };
                repeated &= *sign == *v;
                *sign = *v;
            }
            if repeated {
                break;
            }
            apply_inverse(&mut x);
            let mut largest = 0;
            for i in 1..n {
                if x[i].abs() > x[largest].abs() {
                    largest = i;
                }
            }
            if column.is_some_and(|last: usize| x[last].abs() == x[largest].abs()) {
                break;
            }
            column = Some(largest);
            x.fill(0.0);
            x[largest] = 1.0;
            let next = apply_inverse(&mut x);
            if next <= norm {
                break;
            }
            norm = next;
        }
        for (i, v) in x.iter_mut().enumerate() {
            let size = 1.0 + i as f64 / (n - 1) as f64;
            *v = if i % 2 == 0 { size } else { -size };
        }
        norm.max(2.0 * apply_inverse(&mut x) / (3 * n) as f64)
    }

    /// Solves with `L` if the first of `parts` is set, and then with `L^T` if the second one is.
    fn each_column(
        &self,
        x: &mut [f64],
        nrhs: usize,
        order: StorageOrder,
        parts: [bool; 2],
    ) -> Result<(), SpdFactorError> {
        let n = self.dimension();
        if n.checked_mul(nrhs) != Some(x.len()) {
            return Err(SpdFactorError::Shape);
        }
        if x.is_empty() {
            return Ok(());
        }
        let at = |i: usize, r: usize| match order {
            StorageOrder::RowMajor => i * nrhs + r,
            StorageOrder::ColMajor => r * n + i,
        };
        in_default(|| {
            if nrhs == 1 {
                self.apply(x.as_chunks_mut::<1>().0, parts);
                return;
            }
            // Eight columns at a time share what is read of the factor.
            let blocks = nrhs / 8;
            let mut eight = vec![[0.0; 8]; blocks * n];
            let ns = product_ns(true) * (n as f64) * (n as f64) * (8 * blocks) as f64;
            let solve = |(): &mut (), block: usize, y: &mut [[f64; 8]]| {
                for (i, y) in y.iter_mut().enumerate() {
                    for (r, y) in y.iter_mut().enumerate() {
                        *y = x[at(i, 8 * block + r)];
                    }
                }
                self.apply(y, parts);
            };
            for_rows(&mut eight, n, ns, || (), solve);
            for (block, y) in eight.chunks_exact(n).enumerate() {
                for (i, y) in y.iter().enumerate() {
                    for (r, y) in y.iter().enumerate() {
                        x[at(i, 8 * block + r)] = *y;
                    }
                }
            }
            let mut one = vec![[0.0; 1]; n];
            for r in 8 * blocks..nrhs {
                for (i, y) in one.iter_mut().enumerate() {
                    y[0] = x[at(i, r)];
                }
                self.apply(&mut one, parts);
                for (i, y) in one.iter().enumerate() {
                    x[at(i, r)] = y[0];
                }
            }
        });
        all_finite(x)
    }

    /// See [`Self::each_column`]. `x` has one column in each lane.
    fn apply<const W: usize>(&self, x: &mut [[f64; W]], [forward, backward]: [bool; 2]) {
        if forward {
            self.lower.solve(x, 0);
        }
        if backward {
            x.reverse();
            self.reversed.solve(x, 0);
            x.reverse();
        }
    }
}

/// Proves that `A + shift I` is positive definite. `false` is no statement.
///
/// `A` is the symmetric matrix with this lower triangle, and the shift is added without a
/// rounding error. `Ok(true)` for the shift `-s` therefore proves that every eigenvalue of `A`
/// is larger than `s`.
///
/// The proof is that of Rump (BIT Numer. Math. 46, 433, 2006,
/// <https://doi.org/10.1007/s10543-006-0056-1>): an ordinary Cholesky factorization completes
/// after the diagonal was lowered by a bound of all its rounding errors. That bound is about
/// `n^2 u / 2` times the diagonal, so `false` is the answer for a matrix whose smallest eigenvalue
/// is positive but below it, once the diagonal is scaled to 1.
pub fn proves_positive_definite(
    a: impl AsRef<[f64]>,
    n: usize,
    order: StorageOrder,
    shift: f64,
) -> Result<bool, SpdFactorError> {
    let a = Stored::new(a.as_ref(), n, order)?;
    Ok(in_default(|| completes_below(a, n, shift)))
}

// A diagonal matrix of powers of two scales `A + shift I` to `M` with a diagonal in [1, 4), and
// the factorization runs on `M - c I`. If it completes, then (Higham 2002, Theorem 10.3 with the
// index of each inner product)
//
//     R^T R = M - c I + E,   |E_ij| <= d_i d_j,   d_j^2 = gamma_{j+2} / (1 - gamma_{j+2}) m_jj,
//
// for columns counted from 0, and `d_j^2 <= (j + 3) u m_jj` as long as `(j + 2) (j + 3) <= 2^52`.
// The norm of `E` is at most `sum_j d_j^2 <= c`, and `x^T M x = |R x|^2 + x^T (c I - E) x` is
// positive for every nonzero `x`, because the diagonal of `R` is. The factor on `c` covers the
// rounding of the sum itself and at most `(n + 2) 2^-1074` of underflow in each entry.
fn completes_below(a: Stored<'_>, n: usize, shift: f64) -> bool {
    if n > 1 << 25 {
        return false;
    }
    let u = unit_roundoff();
    // For each row the diagonal of `M` and the exponent of its scale.
    let mut rows = vec![(0.0, 0_i32); n];
    let mut c = 0.0;
    for (j, row) in rows.iter_mut().enumerate() {
        let (sum, error) = two_sum(a.at(j, j), shift);
        let diagonal = if error >= 0.0 { sum } else { sum.next_down() };
        if !(sum < f64::INFINITY && diagonal >= f64::MIN_POSITIVE) {
            return false;
        }
        let scale = -((diagonal.to_bits() >> 52) as i32 - 1023).div_euclid(2);
        let diagonal = diagonal * pow2_normal(2 * scale);
        *row = (diagonal, scale);
        c += (j + 3) as f64 * u * diagonal;
    }
    c *= 1.0 + 2.0 * (n + 8) as f64 * u;
    let mut m = Triangle::from_fn(n, |i, j| {
        let ((diagonal, down), (_, right)) = (rows[i], rows[j]);
        if i == j {
            (diagonal - c).next_down()
        } else {
            a.at(i, j) * pow2_normal(down + right)
        }
    });
    m.factor::<false>().is_ok()
}

fn all_finite(x: &[f64]) -> Result<(), SpdFactorError> {
    match x.iter().position(|v| !v.is_finite()) {
        Some(index) => Err(SpdFactorError::NonFinite { index }),
        None => Ok(()),
    }
}
