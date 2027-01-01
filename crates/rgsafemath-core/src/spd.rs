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
//! [`SpdFactor::from_lower`] takes over a factor `L` that something else has made. Its solutions
//! refer to `L L^T`, with `|b - L L^T x| <= 5 u |L| |L^T| |x|`. How far `L L^T` is from the matrix
//! that was factored depends on what made `L`. For LAPACK's `dpotrf` the difference is at most
//! about `(n + 1) u |L| |L^T|` (Higham 2002, theorem 10.3).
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
use crate::ozaki::{
    OZAKI_II_INT8_MODULI_20, OzakiMode, OzakiScalePolicy, ozaki2_gemm_adaptive, plan_ozaki2_moduli,
};
use crate::repro::ReproAcc;
use crate::shared::for_rows;
use crate::siam::{frexp_exp, ldexp_f64, sqrt_f64};

mod triangle;

use triangle::{Triangle, add_up_nonneg, mul_up_nonneg, product_ns};

/// Pure-NVRTC and NVCC device kernel source for row-major packed lower-triangular Cholesky
/// factorization, in-place contiguous-tail rank-`b` bordering, and compensated `Dot2` packed
/// triangular solves. Compile with `--fmad=false` to preserve exact IEEE-754 EFT boundaries.
pub const CUDA_PACKED_SPD_KERNELS_SRC: &str = include_str!("cuda/packed_spd_kernels.cu");

/// Device entry-point names exported by [`CUDA_PACKED_SPD_KERNELS_SRC`].
pub const CUDA_PACKED_SPD_ENTRY_POINTS: &[&str] = &[
    "rgs_packed_spd_l21_f64",
    "rgs_packed_spd_panel_f64",
    "rgs_packed_spd_trailing_f64",
    "rgs_packed_trsm_dot2_f64",
];

/// Number of entries `n * (n + 1) / 2` in a row-major packed lower triangle of order `n`, or
/// `None` if it overflows `usize`.
#[must_use]
pub fn packed_lower_len(n: usize) -> Option<usize> {
    let (a, b) = if n.is_multiple_of(2) {
        (n / 2, n.checked_add(1)?)
    } else {
        (n, n.checked_add(1)? / 2)
    };
    a.checked_mul(b)
}

#[inline(always)]
fn packed_index(i: usize, j: usize) -> usize {
    i * (i + 1) / 2 + j
}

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
    /// For a factor that is taken over, `value` is its diagonal entry `L_jj` instead.
    Pivot { column: usize, value: f64 },
    /// Entry `index` of the result, or of a factor to take over, is not finite.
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
            Self::NonFinite { index } => write!(f, "entry {index} is not finite"),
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
    shift: f64,
    /// Row-wise 1-norm sums of `A + shift I`, updated incrementally on bordering. `None` for a
    /// factor that was taken over, which comes without its matrix.
    row_abs_sums: Option<Vec<f64>>,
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

    /// Factors a symmetric matrix `A` of order `n` stored as a row-major packed lower triangle of
    /// length `n * (n + 1) / 2`.
    pub fn factor_packed(a_packed: impl AsRef<[f64]>, n: usize) -> Result<Self, SpdFactorError> {
        Self::build_packed(a_packed.as_ref(), n, 0.0)
    }

    /// Factors `A + shift I` from the row-major packed lower triangle of `A`.
    pub fn factor_packed_with_shift(
        a_packed: impl AsRef<[f64]>,
        n: usize,
        shift: f64,
    ) -> Result<Self, SpdFactorError> {
        Self::build_packed(a_packed.as_ref(), n, shift)
    }

    /// Factors `A + shift I` from a row-major packed lower triangle using the first shift in
    /// `shifts` for which factorization completes.
    pub fn factor_packed_with_shifts(
        a_packed: &[f64],
        n: usize,
        shifts: &[f64],
    ) -> Result<Self, SpdFactorError> {
        let mut result = Err(SpdFactorError::Shape);
        for &shift in shifts {
            result = Self::build_packed(a_packed, n, shift);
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
        Self::build_from_fn(n, shift, |i, j| a.at(i, j))
    }

    fn build_packed(a_packed: &[f64], n: usize, shift: f64) -> Result<Self, SpdFactorError> {
        if packed_lower_len(n) != Some(a_packed.len()) {
            return Err(SpdFactorError::Shape);
        }
        Self::build_from_fn(n, shift, |i, j| a_packed[packed_index(i, j)])
    }

    fn build_from_fn(
        n: usize,
        shift: f64,
        entry: impl Fn(usize, usize) -> f64 + Sync,
    ) -> Result<Self, SpdFactorError> {
        in_default(|| {
            let mut lower = Triangle::from_fn(n, |i, j| {
                let value = entry(i, j);
                if i == j { value + shift } else { value }
            });
            let row_abs_sums = Some(lower.row_abs_sums());
            lower
                .factor::<true>()
                .map_err(|(column, value)| SpdFactorError::Pivot { column, value })?;
            Ok(Self {
                lower,
                shift,
                row_abs_sums,
            })
        })
    }

    /// Takes over a Cholesky factor `L` of order `n` that something else has made, such as LAPACK
    /// or a GPU.
    ///
    /// Only the lower triangle of `lower` is read, so what `dpotrf` leaves above the diagonal does
    /// no harm. An upper factor `U` with `U^T U = A` in one storage order is `L` in the other one.
    ///
    /// A diagonal entry that is not finite and positive is [`SpdFactorError::Pivot`], and any other
    /// entry that is not finite is [`SpdFactorError::NonFinite`] with its place in `lower`. Whether
    /// `L L^T` is the matrix that the caller has in mind is not checked.
    ///
    /// The shift is 0, also when `L` is the factor of a matrix whose diagonal was shifted.
    /// [`Self::border`] then takes a diagonal that has the shift in it.
    ///
    /// ```
    /// use rgsafemath_core::{SpdFactor, StorageOrder};
    ///
    /// let factor = SpdFactor::from_lower([2.0, 0.0, 1.0, 2.0], 2, StorageOrder::RowMajor)?;
    /// let mut x = [8.0, 8.0];
    /// factor.solve(&mut x, 1, StorageOrder::ColMajor)?;
    /// assert_eq!(x, [1.5, 1.0]);
    /// # Ok::<(), rgsafemath_core::SpdFactorError>(())
    /// ```
    pub fn from_lower(
        lower: impl AsRef<[f64]>,
        n: usize,
        order: StorageOrder,
    ) -> Result<Self, SpdFactorError> {
        let l = Stored::new(lower.as_ref(), n, order)?;
        Self::take_over(n, |i, j| l.at(i, j), |i, j| i * l.down + j * l.right)
    }

    /// [`Self::from_lower`] for a row-major packed lower triangle of length `n * (n + 1) / 2`, as
    /// [`Self::lower_packed`] returns it.
    pub fn from_lower_packed(
        lower_packed: impl AsRef<[f64]>,
        n: usize,
    ) -> Result<Self, SpdFactorError> {
        let l = lower_packed.as_ref();
        if packed_lower_len(n) != Some(l.len()) {
            return Err(SpdFactorError::Shape);
        }
        Self::take_over(n, |i, j| l[packed_index(i, j)], packed_index)
    }

    fn take_over(
        n: usize,
        entry: impl Fn(usize, usize) -> f64 + Sync,
        place: impl Fn(usize, usize) -> usize,
    ) -> Result<Self, SpdFactorError> {
        let lower = Triangle::from_fn(n, entry);
        for i in 0..n {
            if let Some(j) = (0..i).find(|&j| !lower.at(i, j).is_finite()) {
                return Err(SpdFactorError::NonFinite { index: place(i, j) });
            }
            let value = lower.at(i, i);
            if !(value > 0.0 && value.is_finite()) {
                return Err(SpdFactorError::Pivot { column: i, value });
            }
        }
        Ok(Self {
            lower,
            shift: 0.0,
            row_abs_sums: None,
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

    /// Lower triangle of `L` in row-major packed order of length `n * (n + 1) / 2`.
    #[must_use]
    pub fn lower_packed(&self) -> Vec<f64> {
        let n = self.dimension();
        let Some(len) = packed_lower_len(n) else {
            return Vec::new();
        };
        let mut out = vec![0.0; len];
        let mut pos = 0;
        for i in 0..n {
            for j in 0..=i {
                out[pos] = self.lower.at(i, j);
                pos += 1;
            }
        }
        out
    }

    /// Appends `b` rows and columns to the factored symmetric matrix `A + shift I` in place,
    /// factoring only the new rows while keeping the leading `n x n` factor untouched.
    ///
    /// `cross` holds the `b x n` off-diagonal block `A[n..n+b, 0..n]` in `cross_order`
    /// (`RowMajor`: entry `(r, j)` at `r * n + j`; `ColMajor`: entry `(r, j)` at `j * b + r`).
    /// `diag_packed` holds the row-major packed lower triangle of `A[n..n+b, n..n+b]` of length
    /// `b * (b + 1) / 2`. The factor's existing [`Self::shift`] is added to the new diagonal.
    ///
    /// On error the factor is unchanged.
    pub fn border(
        &mut self,
        cross: &[f64],
        diag_packed: &[f64],
        b: usize,
        cross_order: StorageOrder,
    ) -> Result<(), SpdFactorError> {
        let old_n = self.dimension();
        if old_n.checked_mul(b) != Some(cross.len())
            || packed_lower_len(b) != Some(diag_packed.len())
        {
            return Err(SpdFactorError::Shape);
        }
        self.border_with_fn(b, |i, j| {
            let r = i - old_n;
            if j < old_n {
                match cross_order {
                    StorageOrder::RowMajor => cross[r * old_n + j],
                    StorageOrder::ColMajor => cross[j * b + r],
                }
            } else {
                diag_packed[packed_index(r, j - old_n)]
            }
        })
    }

    /// Appends `b` rows and columns from the contiguous row-major packed tail
    /// `A_packed[n*(n+1)/2 .. (n+b)*(n+b+1)/2]`, adding [`Self::shift`] to the new diagonal.
    ///
    /// On error the factor is unchanged.
    pub fn border_packed_tail(&mut self, tail: &[f64], b: usize) -> Result<(), SpdFactorError> {
        let old_n = self.dimension();
        let new_n = old_n.checked_add(b).ok_or(SpdFactorError::Shape)?;
        let old_len = packed_lower_len(old_n).ok_or(SpdFactorError::Shape)?;
        let new_len = packed_lower_len(new_n).ok_or(SpdFactorError::Shape)?;
        if tail.len() != new_len - old_len {
            return Err(SpdFactorError::Shape);
        }
        self.border_with_fn(b, |i, j| tail[packed_index(i, j) - old_len])
    }

    fn border_with_fn(
        &mut self,
        b: usize,
        entry: impl Fn(usize, usize) -> f64 + Sync,
    ) -> Result<(), SpdFactorError> {
        let old_n = self.dimension();
        let new_n = old_n.checked_add(b).ok_or(SpdFactorError::Shape)?;
        if packed_lower_len(new_n).is_none() {
            return Err(SpdFactorError::Shape);
        }
        if b == 0 {
            return Ok(());
        }
        let shift = self.shift;
        in_default(|| {
            self.lower
                .append_and_border::<true>(b, |i, j| {
                    let value = entry(i, j);
                    if i == j { value + shift } else { value }
                })
                .map_err(|(column, value)| SpdFactorError::Pivot { column, value })?;

            let Some(row_abs_sums) = &mut self.row_abs_sums else {
                return Ok(());
            };
            for (i, sum) in row_abs_sums.iter_mut().enumerate() {
                for j in old_n..new_n {
                    *sum += entry(j, i).abs();
                }
            }
            row_abs_sums.reserve(b);
            for i in old_n..new_n {
                let mut sum = 0.0;
                for j in 0..new_n {
                    let v = if j < i {
                        entry(i, j)
                    } else if j == i {
                        entry(i, i) + shift
                    } else {
                        entry(j, i)
                    };
                    sum += v.abs();
                }
                row_abs_sums.push(sum);
            }
            Ok(())
        })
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
                self.lower.solve_transpose(x, block);
                for (c, column) in columns.chunks_exact_mut(n).enumerate() {
                    for (out, x) in column[first + c..].iter_mut().zip(&x[first + c..]) {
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
    ///
    /// A factor from [`Self::from_lower`] comes without its matrix. The norm of `L L^T` is then
    /// estimated in the same way, from at most ten products.
    #[must_use]
    pub fn cond_one_norm(&self) -> f64 {
        if self.dimension() == 0 {
            return 1.0;
        }
        in_default(|| {
            let norm = match &self.row_abs_sums {
                Some(sums) => sums.iter().copied().fold(0.0, f64::max),
                None => self.estimate_norm(|x| self.lower.multiply_symmetric(x)),
            };
            norm * self.estimate_norm(|x| self.apply(x.as_chunks_mut::<1>().0, [true, true]))
        })
    }

    /// Upper bound `||L||_1 ||L||_inf` of the 2-norm of `|L| |L^T|`, 0 for the empty matrix.
    ///
    /// The errors of the factor and of its solutions are small multiples of `|L| |L^T|`, see the
    /// [module](self) for the constants. This turns them into a bound of the perturbation of the
    /// matrix in the 2-norm.
    #[must_use]
    pub fn abs_product_bound(&self) -> f64 {
        let n = self.dimension();
        let mut columns = vec![0.0; n];
        let mut widest = 0.0_f64;
        in_default(|| {
            for i in 0..n {
                let mut row = 0.0;
                for (j, column) in columns.iter_mut().enumerate().take(i + 1) {
                    let entry = self.lower.at(i, j).abs();
                    row = add_up_nonneg(row, entry);
                    *column = add_up_nonneg(*column, entry);
                }
                widest = widest.max(row);
            }
            mul_up_nonneg(columns.into_iter().fold(0.0, f64::max), widest)
        })
    }

    /// Estimate of the 1-norm of the symmetric matrix that `multiply` applies.
    fn estimate_norm(&self, multiply: impl Fn(&mut [f64])) -> f64 {
        let n = self.dimension();
        let apply = |x: &mut [f64]| {
            multiply(x);
            x.iter().map(|v| v.abs()).sum::<f64>()
        };
        let mut x = vec![1.0 / n as f64; n];
        let mut norm = apply(&mut x);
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
            apply(&mut x);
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
            let next = apply(&mut x);
            if next <= norm {
                break;
            }
            norm = next;
        }
        for (i, v) in x.iter_mut().enumerate() {
            let size = 1.0 + i as f64 / (n - 1) as f64;
            *v = if i % 2 == 0 { size } else { -size };
        }
        norm.max(2.0 * apply(&mut x) / (3 * n) as f64)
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
            self.lower.solve_transpose(x, 0);
        }
    }
}

/// Proves that `A + shift I` is positive definite. `false` is no statement.
///
/// `A` is the symmetric matrix with this lower triangle, and the shift is added without a
/// rounding error. `Ok(true)` for the shift `-s` therefore proves that every eigenvalue of `A`
/// is larger than `s`.
///
/// Verification runs in two tiers after exact power-of-two diagonal congruence scaling to
/// `[1, 4)`:
/// 1. Plain Cholesky with the tighter of the trace bound (Rump, BIT Numer. Math. 46, 433, 2006,
///    <https://doi.org/10.1007/s10543-006-0056-1>) and the Perron-Frobenius bound
///    `4 / pi^2 * n^2 u` (Rump, SIAM J. Matrix Anal. Appl., 2026).
/// 2. If tier 1 does not complete, compensated `Dot2` Cholesky with an `O(sqrt(n) u)` shift and
///    rigorous outward a posteriori verification of the actual backward error `||L L^T - M_c||_2`.
pub fn proves_positive_definite(
    a: impl AsRef<[f64]>,
    n: usize,
    order: StorageOrder,
    shift: f64,
) -> Result<bool, SpdFactorError> {
    let a = Stored::new(a.as_ref(), n, order)?;
    Ok(in_default(|| {
        completes_below_fn(n, |_| shift, |i, j| a.at(i, j))
    }))
}

/// Proves that `A + shift I` is positive definite from a row-major packed lower triangle of length
/// `n * (n + 1) / 2`. `false` is no statement.
pub fn proves_positive_definite_packed(
    a_packed: impl AsRef<[f64]>,
    n: usize,
    shift: f64,
) -> Result<bool, SpdFactorError> {
    let a = a_packed.as_ref();
    if packed_lower_len(n) != Some(a.len()) {
        return Err(SpdFactorError::Shape);
    }
    Ok(in_default(|| {
        completes_below_fn(n, |_| shift, |i, j| a[packed_index(i, j)])
    }))
}

/// Proves that `A - diag(floor)` is strictly positive definite (`A > diag(floor)` in Loewner
/// order), subtracting each `floor[j]` from `A_jj` without rounding error. `false` is no
/// statement.
pub fn proves_noise_floor(
    a: impl AsRef<[f64]>,
    n: usize,
    order: StorageOrder,
    floor: &[f64],
) -> Result<bool, SpdFactorError> {
    if floor.len() != n {
        return Err(SpdFactorError::Shape);
    }
    let a = Stored::new(a.as_ref(), n, order)?;
    Ok(in_default(|| {
        completes_below_fn(n, |j| -floor[j], |i, j| a.at(i, j))
    }))
}

/// Proves that `A - diag(floor)` is strictly positive definite from a row-major packed lower
/// triangle of length `n * (n + 1) / 2`. `false` is no statement.
pub fn proves_noise_floor_packed(
    a_packed: impl AsRef<[f64]>,
    n: usize,
    floor: &[f64],
) -> Result<bool, SpdFactorError> {
    let a = a_packed.as_ref();
    if packed_lower_len(n) != Some(a.len()) || floor.len() != n {
        return Err(SpdFactorError::Shape);
    }
    Ok(in_default(|| {
        completes_below_fn(n, |j| -floor[j], |i, j| a[packed_index(i, j)])
    }))
}

/// Compensated `Dot2` triangular solve against a row-major packed lower triangle `L` of length
/// `n * (n + 1) / 2`.
///
/// Replaces the `nrhs` columns of `x` by the solutions of `L y = x` when `trans` is `false`, or
/// `L^T y = x` when `trans` is `true`. Uses the exact summation order of [`SpdFactor::forward`]
/// and [`SpdFactor::backward`], matching them bit for bit.
pub fn packed_trsm_dot2(
    trans: bool,
    lower_packed: &[f64],
    n: usize,
    x: &mut [f64],
    nrhs: usize,
    order: StorageOrder,
) -> Result<(), SpdFactorError> {
    if packed_lower_len(n) != Some(lower_packed.len()) || n.checked_mul(nrhs) != Some(x.len()) {
        return Err(SpdFactorError::Shape);
    }
    if x.is_empty() {
        return Ok(());
    }
    for i in 0..n {
        let diag = lower_packed[packed_index(i, i)];
        if !diag.is_finite() || diag == 0.0 {
            return Err(SpdFactorError::Pivot {
                column: i,
                value: diag,
            });
        }
    }
    let at = |i: usize, r: usize| match order {
        StorageOrder::RowMajor => i * nrhs + r,
        StorageOrder::ColMajor => r * n + i,
    };
    in_default(|| {
        if !trans {
            for r in 0..nrhs {
                for i in 0..n {
                    let row = &lower_packed[packed_index(i, 0)..];
                    let mut sum = Sum2::from_value(x[at(i, r)]);
                    for k in 0..i {
                        sum.add_prod(row[k], -x[at(k, r)]);
                    }
                    x[at(i, r)] = sum.value() / row[i];
                }
            }
        } else {
            for r in 0..nrhs {
                for i in (0..n).rev() {
                    let mut sum = Sum2::from_value(x[at(i, r)]);
                    for k in (i + 1..n).rev() {
                        sum.add_prod(lower_packed[packed_index(k, i)], -x[at(k, r)]);
                    }
                    x[at(i, r)] = sum.value() / lower_packed[packed_index(i, i)];
                }
            }
        }
    });
    all_finite(x)
}

// Rigorous outward upper bound on `||L L^T - M_c||_2 + ||E_scale||_2` for compensated `Dot2`
// Cholesky (`Triangle::factor::<true>()`).
//
// For every column `j < n` and row `i >= j`, FMA `TwoProd` + Knuth `TwoSum` satisfy
//
//     |Delta_jj| <= 3.01 u L_jj^2 + gamma_{j+1}^2 S_jj + j eta,
//     |Delta_ij| <= 2.01 u |L_ij| L_jj + gamma_{j+1}^2 S_ij + (j + 0.51 L_jj) eta,   i > j,
//
// where `S_ij <= 2 (|L||L^T|)_ij + |Delta_ij|` and `eta = 2^-1074`. With `beta = gamma_{n+1}^2`
// and `H_ij = |L_ij| L_jj` (`i > j`), disjointness of `H` and `H^T` gives
// `||H + H^T||_2 <= sqrt(2) ||H||_F`, so `2.01 sqrt(2) < 2.85`, and `|||L||L^T|||_2 <= ||L||_F^2`:
//
//     ||Delta||_2 + ||E_scale||_2 <= (1 / (1 - beta)) * (
//         3.01 u max_j(L_jj^2) + 2.85 u ||H||_F + 2 beta ||L||_F^2 + n (n + 1 + max_j L_jj) eta
//     ).
fn dot2_total_bound(n: usize, diag_max_sq: f64, frob_sq: f64, h_frob: f64) -> f64 {
    let u = unit_roundoff();
    let eta = f64::from_bits(1);
    let k_u = mul_up_nonneg((n + 1) as f64, u);
    let denom = (1.0 - k_u).next_down();
    if !(denom > 0.5 && denom.is_finite()) {
        return f64::INFINITY;
    }
    let g = (k_u / denom).next_up();
    let beta = mul_up_nonneg(g, g);
    let one_minus_beta = (1.0 - beta).next_down();
    if !(one_minus_beta > 0.5 && one_minus_beta.is_finite()) {
        return f64::INFINITY;
    }
    let diag_term = mul_up_nonneg(mul_up_nonneg(3.01, u), diag_max_sq);
    let off_term = mul_up_nonneg(mul_up_nonneg(2.85, u), h_frob);
    let quad_term = mul_up_nonneg(mul_up_nonneg(2.0, beta), frob_sq);
    let diag_max = if diag_max_sq == 0.0 {
        0.0
    } else {
        sqrt_f64(diag_max_sq).next_up()
    };
    let uf_factor = add_up_nonneg(add_up_nonneg(n as f64, 1.0), diag_max);
    let uf_term = mul_up_nonneg(mul_up_nonneg(n as f64, uf_factor), eta);
    let num = add_up_nonneg(
        add_up_nonneg(diag_term, off_term),
        add_up_nonneg(quad_term, uf_term),
    );
    (num / one_minus_beta).next_up()
}

// A diagonal matrix of powers of two scales `A + diag(shift_at)` to `M` with a diagonal in [1, 4).
// Tier 1 runs plain Cholesky on `M - c_tier1 I` with `c_tier1 = min(c_trace, c_pf)`.
// Tier 2 falls back to compensated `Dot2` Cholesky on `M - c_dot2 I` (`c_dot2 = O(sqrt(n) u)`)
// and verifies the exact outward a posteriori error bound `dot2_total_bound(L) <= c_dot2`.
fn completes_below_fn(
    n: usize,
    shift_at: impl Fn(usize) -> f64,
    entry: impl Fn(usize, usize) -> f64 + Sync,
) -> bool {
    if n == 0 {
        return true;
    }
    if n > 1 << 25 {
        return false;
    }
    let u = unit_roundoff();
    // For each row: scaled lower bound on diagonal of `M`, and the exponent of its scale.
    let mut rows = vec![(0.0, 0_i32); n];
    let mut c_trace = 0.0_f64;
    let mut min_diag = f64::INFINITY;
    let mut max_diag = 0.0_f64;
    let mut trace_m = 0.0_f64;
    for (j, row) in rows.iter_mut().enumerate() {
        let a_jj = entry(j, j);
        let s_j = shift_at(j);
        if !a_jj.is_finite() || !s_j.is_finite() {
            return false;
        }
        let (sum, error) = two_sum(a_jj, s_j);
        let diagonal = if error.is_finite() && error >= 0.0 {
            sum
        } else {
            sum.next_down()
        };
        if !(sum < f64::INFINITY && diagonal >= f64::MIN_POSITIVE) {
            return false;
        }
        let scale = -((diagonal.to_bits() >> 52) as i32 - 1023).div_euclid(2);
        let diagonal = diagonal * pow2_normal(2 * scale);
        *row = (diagonal, scale);
        c_trace += (j + 3) as f64 * u * diagonal;
        if diagonal < min_diag {
            min_diag = diagonal;
        }
        if diagonal > max_diag {
            max_diag = diagonal;
        }
        trace_m = add_up_nonneg(trace_m, diagonal);
    }
    c_trace *= 1.0 + 2.0 * (n + 8) as f64 * u;

    // Rump (SIMAX 2026, Lemma 2.10): `||Phi||_2 = 1 / (4 sin^2(pi / (2(2n+1))))`
    // satisfies `||Phi||_2 < 0.405285 * (n + 0.5)^2 + 0.1` for all `n >= 1`, plus `||e e^T||_2 = n`
    // for the `+1` in `gamma_{min(i,j)+2}`.
    let half_n = n as f64 + 0.5;
    let pf_norm = add_up_nonneg(
        add_up_nonneg(
            mul_up_nonneg(0.405_285, mul_up_nonneg(half_n, half_n)),
            n as f64,
        ),
        0.1,
    );
    let pf_safety = add_up_nonneg(1.0, mul_up_nonneg(3.0 * (n + 8) as f64, u));
    let c_pf = mul_up_nonneg(
        mul_up_nonneg(max_diag, mul_up_nonneg(pf_norm, u)),
        pf_safety,
    );
    let c_tier1 = c_trace.min(c_pf);

    if c_tier1 < min_diag {
        let mut m = Triangle::from_fn(n, |i, j| {
            let ((diagonal, down), (_, right)) = (rows[i], rows[j]);
            if i == j {
                (diagonal - c_tier1).next_down()
            } else {
                entry(i, j) * pow2_normal(down + right)
            }
        });
        if m.factor::<false>().is_ok() {
            return true;
        }
    }

    // Tier 2: compensated `Dot2` Cholesky with `O(sqrt(n) u)` shift and a posteriori verification.
    let h_est = if n <= 1 {
        0.0
    } else {
        sqrt_f64(mul_up_nonneg(max_diag, trace_m)).next_up()
    };
    let c_dot2 = mul_up_nonneg(dot2_total_bound(n, max_diag, trace_m, h_est), 1.001);
    if !(c_dot2.is_finite() && c_dot2 < min_diag) {
        return false;
    }
    let mut m = Triangle::from_fn(n, |i, j| {
        let ((diagonal, down), (_, right)) = (rows[i], rows[j]);
        if i == j {
            (diagonal - c_dot2).next_down()
        } else {
            entry(i, j) * pow2_normal(down + right)
        }
    });
    if m.factor::<true>().is_err() {
        return false;
    }
    let Some((diag_max_sq, frob_sq, h_frob_sq)) = m.dot2_error_metrics() else {
        return false;
    };
    let h_frob = if h_frob_sq == 0.0 {
        0.0
    } else {
        sqrt_f64(h_frob_sq).next_up()
    };
    let verified_bound = dot2_total_bound(n, diag_max_sq, frob_sq, h_frob);
    verified_bound.is_finite() && verified_bound <= c_dot2
}

fn all_finite(x: &[f64]) -> Result<(), SpdFactorError> {
    match x.iter().position(|v| !v.is_finite()) {
        Some(index) => Err(SpdFactorError::NonFinite { index }),
        None => Ok(()),
    }
}

/// Diagnostics from [`SpdFactor::factor_ozaki_adaptive_with_stats`].
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct OzakiCholeskyStats {
    /// Total diagonal panels factored.
    pub blocks_total: usize,
    /// Trailing Schur updates completed with adaptive Ozaki Scheme II.
    pub blocks_ozaki: usize,
    /// Trailing Schur updates upgraded to tighter moduli or compensated `Dot2` after cancellation.
    pub blocks_upgraded: usize,
    /// Minimum Ozaki-II modulus count used across accepted Ozaki blocks (`0` if none).
    pub moduli_min: usize,
    /// Maximum Ozaki-II modulus count used across accepted Ozaki blocks (`0` if none).
    pub moduli_max: usize,
}

impl SpdFactor {
    /// Factors `A` of order `n` using blocked Cholesky with adaptive Ozaki Scheme II trailing
    /// Schur updates.
    ///
    /// Pass `target_rel_tol <= 0.0` for full IEEE-754 binary64 accuracy (`2^-52`). When a
    /// trailing Schur block experiences diagonal cancellation that threatens the target relative
    /// error or pivot sign, its modulus plan is automatically tightened or upgraded to exact
    /// compensated `Dot2`.
    pub fn factor_ozaki_adaptive(
        a: impl AsRef<[f64]>,
        n: usize,
        order: StorageOrder,
        target_rel_tol: f64,
    ) -> Result<Self, SpdFactorError> {
        Self::factor_ozaki_adaptive_with_stats(a, n, order, 0.0, target_rel_tol, 0).map(|(f, _)| f)
    }

    /// Factors `A + shift I` using blocked Cholesky with adaptive Ozaki Scheme II trailing Schur
    /// updates.
    pub fn factor_ozaki_adaptive_with_shift(
        a: impl AsRef<[f64]>,
        n: usize,
        order: StorageOrder,
        shift: f64,
        target_rel_tol: f64,
    ) -> Result<Self, SpdFactorError> {
        Self::factor_ozaki_adaptive_with_stats(a, n, order, shift, target_rel_tol, 0)
            .map(|(f, _)| f)
    }

    /// Factors `A + shift I` using blocked Cholesky with adaptive Ozaki Scheme II trailing Schur
    /// updates and returns block-level modulus/upgrade diagnostics.
    ///
    /// `block_size == 0` selects the default panel width (`64`). Matrices with `n <= block_size`
    /// factor directly via compensated `Dot2` without Ozaki trailing blocks.
    pub fn factor_ozaki_adaptive_with_stats(
        a: impl AsRef<[f64]>,
        n: usize,
        order: StorageOrder,
        shift: f64,
        target_rel_tol: f64,
        block_size: usize,
    ) -> Result<(Self, OzakiCholeskyStats), SpdFactorError> {
        let a_ref = a.as_ref();
        let stored = Stored::new(a_ref, n, order)?;
        if !shift.is_finite() || !target_rel_tol.is_finite() {
            return Err(SpdFactorError::NonFinite { index: 0 });
        }
        let Some(packed_len) = packed_lower_len(n) else {
            return Err(SpdFactorError::Shape);
        };
        if n == 0 {
            return Ok((
                Self {
                    lower: Triangle::from_fn(0, |_, _| 0.0),
                    shift,
                    row_abs_sums: Some(Vec::new()),
                },
                OzakiCholeskyStats::default(),
            ));
        }

        let nb = if block_size == 0 { 64 } else { block_size };
        if n <= nb {
            let factor = Self::build(a_ref, n, order, shift)?;
            return Ok((
                factor,
                OzakiCholeskyStats {
                    blocks_total: 1,
                    blocks_ozaki: 0,
                    blocks_upgraded: 0,
                    moduli_min: 0,
                    moduli_max: 0,
                },
            ));
        }

        let full_tol = 2.0 * unit_roundoff();
        let eff_tol = if target_rel_tol <= 0.0 {
            full_tol
        } else {
            target_rel_tol.clamp(full_tol, 1e-4)
        };

        in_default(|| {
            let mut work = vec![0.0_f64; packed_len];
            for i in 0..n {
                for j in 0..=i {
                    let v = stored.at(i, j);
                    work[packed_index(i, j)] = if i == j { v + shift } else { v };
                }
            }

            let mut row_abs_sums = vec![0.0_f64; n];
            for (i, row_sum) in row_abs_sums.iter_mut().enumerate() {
                let mut sum = 0.0;
                for j in 0..n {
                    let v = if j <= i {
                        work[packed_index(i, j)]
                    } else {
                        work[packed_index(j, i)]
                    };
                    sum += v.abs();
                }
                *row_sum = sum;
            }

            let mut stats = OzakiCholeskyStats::default();
            let mut k = 0;
            while k < n {
                let b = (n - k).min(nb);
                let k_end = k + b;
                let m = n - k_end;
                stats.blocks_total += 1;

                // 1. Compensated Dot2 diagonal panel factorization on `work[k..k_end, k..k_end]`.
                for j in k..k_end {
                    let mut sum = Sum2::from_value(work[packed_index(j, j)]);
                    for t in k..j {
                        let v = work[packed_index(j, t)];
                        sum.add_prod(v, -v);
                    }
                    let pivot = sum.value();
                    if !(pivot.is_finite() && pivot > 0.0) {
                        return Err(SpdFactorError::Pivot {
                            column: j,
                            value: pivot,
                        });
                    }
                    let diag = sqrt_f64(pivot);
                    work[packed_index(j, j)] = diag;

                    for i in (j + 1)..k_end {
                        let mut off = Sum2::from_value(work[packed_index(i, j)]);
                        for t in k..j {
                            off.add_prod(work[packed_index(i, t)], -work[packed_index(j, t)]);
                        }
                        let val = off.value() / diag;
                        if !val.is_finite() {
                            return Err(SpdFactorError::NonFinite { index: i * n + j });
                        }
                        work[packed_index(i, j)] = val;
                    }
                }

                if m == 0 {
                    break;
                }

                // 2. Compensated Dot2 off-diagonal solve `L_21 L_11^T = A_21`.
                let mut l21 = vec![0.0_f64; m * b];
                let mut l21_t = vec![0.0_f64; b * m];
                for r in 0..m {
                    let row = k_end + r;
                    for t in 0..b {
                        let j = k + t;
                        let mut sum = Sum2::from_value(work[packed_index(row, j)]);
                        for s in 0..t {
                            sum.add_prod(l21[r * b + s], -work[packed_index(j, k + s)]);
                        }
                        let val = sum.value() / work[packed_index(j, j)];
                        if !val.is_finite() {
                            return Err(SpdFactorError::NonFinite { index: row * n + j });
                        }
                        work[packed_index(row, j)] = val;
                        l21[r * b + t] = val;
                        l21_t[t * m + r] = val;
                    }
                }

                // 3. Adaptive Ozaki Scheme II trailing Schur complement `A_22 -= L_21 L_21^T`.
                let mut local_tol = eff_tol;
                let mut upgraded = false;
                let mut applied = false;
                for _attempt in 0..2 {
                    let plan = plan_ozaki2_moduli(local_tol, b, &OZAKI_II_INT8_MODULI_20);
                    if !plan.feasible {
                        break;
                    }
                    let g = ozaki2_gemm_adaptive(
                        &l21,
                        &l21_t,
                        m,
                        b,
                        m,
                        OzakiMode::Certified,
                        OzakiScalePolicy::CauchySchwarzL2,
                        plan,
                    );
                    let Some(bounds) = g.abs_bound.as_deref() else {
                        break;
                    };

                    let mut needs_upgrade = false;
                    let mut indeterminate_sign = false;
                    let mut min_ratio = 1.0_f64;
                    for r in 0..m {
                        let before = work[packed_index(k_end + r, k_end + r)];
                        let sub = g.value[r * m + r];
                        let err = bounds[r * m + r];
                        let after = before - sub;
                        if !sub.is_finite() || !err.is_finite() {
                            needs_upgrade = true;
                            indeterminate_sign = true;
                            break;
                        }
                        if after <= 0.0 && after + err > 0.0 {
                            needs_upgrade = true;
                            indeterminate_sign = true;
                            break;
                        }
                        if after > 0.0 {
                            if err > 8.0 * eff_tol * after {
                                needs_upgrade = true;
                            }
                            if before > 0.0 {
                                let ratio = (after / before).clamp(1e-8, 1.0);
                                if ratio < min_ratio {
                                    min_ratio = ratio;
                                }
                            }
                        }
                    }

                    if !needs_upgrade {
                        for i in 0..m {
                            let row = k_end + i;
                            for j in 0..=i {
                                work[packed_index(row, k_end + j)] -= g.value[i * m + j];
                            }
                        }
                        stats.blocks_ozaki += 1;
                        stats.moduli_min = if stats.moduli_min == 0 {
                            plan.moduli
                        } else {
                            stats.moduli_min.min(plan.moduli)
                        };
                        stats.moduli_max = stats.moduli_max.max(plan.moduli);
                        applied = true;
                        break;
                    }

                    if !upgraded && plan.moduli < OZAKI_II_INT8_MODULI_20.len() {
                        upgraded = true;
                        stats.blocks_upgraded += 1;
                        local_tol = if indeterminate_sign {
                            full_tol
                        } else {
                            (eff_tol * min_ratio * 0.25).max(full_tol)
                        };
                    } else {
                        if !upgraded {
                            stats.blocks_upgraded += 1;
                        }
                        break;
                    }
                }

                if !applied {
                    if !upgraded {
                        stats.blocks_upgraded += 1;
                    }
                    for i in 0..m {
                        let row = k_end + i;
                        let ri = &l21[i * b..(i + 1) * b];
                        for j in 0..=i {
                            let rj = &l21[j * b..(j + 1) * b];
                            let mut sum = Sum2::from_value(work[packed_index(row, k_end + j)]);
                            for (&a_it, &a_jt) in ri.iter().zip(rj) {
                                sum.add_prod(a_it, -a_jt);
                            }
                            work[packed_index(row, k_end + j)] = sum.value();
                        }
                    }
                }

                k = k_end;
            }

            let lower = Triangle::from_fn(n, |i, j| work[packed_index(i, j)]);
            Ok((
                Self {
                    lower,
                    shift,
                    row_abs_sums: Some(row_abs_sums),
                },
                stats,
            ))
        })
    }
}

/// Certified Schur diagonal residual `max(0.0, diag_orig - ||c_row||_2^2)`.
///
/// Uses compensated `Sum2` + FMA `TwoProd` on the fast path and automatically switches to the
/// exact [`ReproAcc`] superaccumulator whenever cancellation or large terms threaten sign or
/// relative accuracy. Returns `NaN` if `diag_orig < 0.0` or any entry is non-finite.
#[must_use]
pub fn schur_rank1_residual_certified(diag_orig: f64, c_row: &[f64]) -> f64 {
    if !diag_orig.is_finite() || diag_orig < 0.0 {
        return f64::NAN;
    }
    in_default(|| {
        let mut sum = Sum2::from_value(diag_orig);
        let mut abs_sum = diag_orig;
        for &c in c_row {
            if !c.is_finite() {
                return f64::NAN;
            }
            sum.add_prod(c, -c);
            abs_sum += c * c;
        }
        let val = sum.value();
        let thresh = 64.0 * unit_roundoff() * abs_sum;
        let exact = if !val.is_finite() || !abs_sum.is_finite() || val.abs() <= thresh {
            let mut acc = ReproAcc::new();
            acc.add(diag_orig);
            for &c in c_row {
                acc.add_prod(c, -c);
            }
            acc.finalize()
        } else {
            val
        };
        if !exact.is_finite() {
            f64::NAN
        } else if exact <= 0.0 {
            0.0
        } else {
            exact
        }
    })
}

/// Computes `a - dot(row_i, row_j)` via `Sum2`, upgrading to exact [`ReproAcc`] on cancellation.
fn certified_schur_dot_sub(a: f64, row_i: &[f64], row_j: &[f64]) -> f64 {
    debug_assert_eq!(row_i.len(), row_j.len());
    if !a.is_finite() {
        return f64::NAN;
    }
    let mut sum = Sum2::from_value(a);
    let mut abs_sum = a.abs();
    for (&xi, &xj) in row_i.iter().zip(row_j) {
        if !xi.is_finite() || !xj.is_finite() {
            return f64::NAN;
        }
        sum.add_prod(xi, -xj);
        abs_sum += (xi * xj).abs();
    }
    let val = sum.value();
    let thresh = 64.0 * unit_roundoff() * abs_sum;
    if !val.is_finite() || !abs_sum.is_finite() || val.abs() <= thresh {
        let mut acc = ReproAcc::new();
        acc.add(a);
        for (&xi, &xj) in row_i.iter().zip(row_j) {
            acc.add_prod(xi, -xj);
        }
        acc.finalize()
    } else {
        val
    }
}

/// Performs one certified incremental Cholesky rank-1 Schur update step for pivot `pivot`.
///
/// `c_mat` is an `n x stride` row-major factor buffer whose columns `0..step` already hold the
/// previous Cholesky factor columns. `diag_orig[i]` is the original diagonal `L_ii`,
/// `kernel_col[i]` is `L_{i, pivot}`, and `d2[i]` holds the current non-negative Schur diagonal
/// residual (`d2[pivot]` must be finite and strictly positive).
///
/// Writes column `step` of `c_mat`, sets `d2[pivot] = 0.0`, recomputes every remaining active
/// `d2[i]` directly from `diag_orig[i]` and `c_mat[i, 0..=step]` via
/// [`schur_rank1_residual_certified`] (eliminating cumulative subtraction drift), and returns
/// `ln(d2_pivot)`.
#[allow(clippy::too_many_arguments)]
pub fn schur_rank1_update_certified(
    diag_orig: &[f64],
    kernel_col: &[f64],
    c_mat: &mut [f64],
    d2: &mut [f64],
    n: usize,
    stride: usize,
    step: usize,
    pivot: usize,
) -> Result<f64, SpdFactorError> {
    if diag_orig.len() != n
        || kernel_col.len() != n
        || d2.len() != n
        || pivot >= n
        || step >= stride
        || n.checked_mul(stride) != Some(c_mat.len())
    {
        return Err(SpdFactorError::Shape);
    }
    let pivot_d2 = d2[pivot];
    if !(pivot_d2.is_finite() && pivot_d2 > 0.0) {
        return Err(SpdFactorError::Pivot {
            column: pivot,
            value: pivot_d2,
        });
    }
    in_default(|| {
        let d_p = sqrt_f64(pivot_d2);
        let c_pivot: Vec<f64> = c_mat[pivot * stride..pivot * stride + step].to_vec();
        for i in 0..n {
            let row_start = i * stride;
            if i == pivot {
                c_mat[row_start + step] = d_p;
                d2[i] = 0.0;
                continue;
            }
            if !d2[i].is_finite() {
                return Err(SpdFactorError::NonFinite { index: i });
            }
            if d2[i] <= 0.0 {
                c_mat[row_start + step] = 0.0;
                d2[i] = 0.0;
                continue;
            }
            let num = certified_schur_dot_sub(
                kernel_col[i],
                &c_mat[row_start..row_start + step],
                &c_pivot,
            );
            let e_i = num / d_p;
            if !e_i.is_finite() {
                return Err(SpdFactorError::NonFinite { index: i });
            }
            c_mat[row_start + step] = e_i;
            // Exact scaled 2x2 Schur complement `(d2[i] * pivot_d2 - num^2) / pivot_d2`
            // eliminates `sqrt` and division rounding error when `num^2 ~ d2[i] * pivot_d2`.
            let rem = if num == 0.0 {
                d2[i]
            } else {
                let d_prev = d2[i];
                let sh = -((frexp_exp(d_prev) + frexp_exp(pivot_d2)) / 2);
                let d_s = ldexp_f64(d_prev, sh);
                let p_s = ldexp_f64(pivot_d2, sh);
                let n_s = ldexp_f64(num, sh);
                if !n_s.is_finite() {
                    0.0
                } else {
                    let mut acc = ReproAcc::new();
                    acc.add_prod(d_s, p_s);
                    acc.add_prod(n_s, -n_s);
                    let det = acc.finalize();
                    if !det.is_finite() {
                        schur_rank1_residual_certified(
                            diag_orig[i],
                            &c_mat[row_start..=row_start + step],
                        )
                    } else if det <= 0.0 {
                        0.0
                    } else {
                        ldexp_f64(det / p_s, -sh)
                    }
                }
            };
            if !rem.is_finite() {
                return Err(SpdFactorError::NonFinite { index: i });
            }
            d2[i] = rem;
        }
        Ok(ln_certified(pivot_d2))
    })
}

/// Output of [`dpp_greedy_map_certified`].
#[derive(Clone, Debug, PartialEq)]
pub struct DppMapResult {
    /// Selected item indices in greedy selection order.
    pub selected: Vec<usize>,
    /// Certified positive Schur diagonal residual `d^2_j` at each selected step.
    pub gains: Vec<f64>,
    /// Compensated `ln det(L_{S, S}) = sum_t ln(gains[t])`.
    pub log_det: f64,
}

/// Certified greedy MAP inference for a determinantal point process (DPP) on a symmetric positive
/// semidefinite kernel matrix `kernel` of order `n`.
///
/// Only the lower triangle of `kernel` is read. Stops once `max_select` items are chosen or the
/// largest remaining Schur diagonal residual is `<= min_gain`. Ties break deterministically to the
/// lowest index. Every rank-1 Schur update uses [`schur_rank1_update_certified`], preventing
/// catastrophic cancellation and spurious duplicate selection on near-collinear items.
pub fn dpp_greedy_map_certified(
    kernel: impl AsRef<[f64]>,
    n: usize,
    order: StorageOrder,
    max_select: usize,
    min_gain: f64,
) -> Result<DppMapResult, SpdFactorError> {
    let stored = Stored::new(kernel.as_ref(), n, order)?;
    if !min_gain.is_finite() || min_gain < 0.0 {
        return Err(SpdFactorError::NonFinite { index: 0 });
    }
    let k_lim = max_select.min(n);
    if k_lim == 0 {
        return Ok(DppMapResult {
            selected: Vec::new(),
            gains: Vec::new(),
            log_det: 0.0,
        });
    }

    in_default(|| {
        let mut diag_orig = vec![0.0_f64; n];
        for (i, slot) in diag_orig.iter_mut().enumerate() {
            let v = stored.at(i, i);
            if !v.is_finite() || v < 0.0 {
                return Err(SpdFactorError::Pivot {
                    column: i,
                    value: v,
                });
            }
            *slot = v;
        }

        let mut d2 = diag_orig.clone();
        let mut c_mat = vec![0.0_f64; n * k_lim];
        let mut col = vec![0.0_f64; n];
        let mut selected = Vec::with_capacity(k_lim);
        let mut gains = Vec::with_capacity(k_lim);
        let mut log_det = Sum2::new();

        for step in 0..k_lim {
            let mut best_idx = None;
            let mut best_val = min_gain;
            for (i, &val) in d2.iter().enumerate() {
                if !val.is_finite() {
                    return Err(SpdFactorError::NonFinite { index: i });
                }
                if val > best_val {
                    best_val = val;
                    best_idx = Some(i);
                }
            }
            let Some(pivot) = best_idx else {
                break;
            };
            if best_val <= 0.0 {
                break;
            }
            selected.push(pivot);
            gains.push(best_val);

            for (i, slot) in col.iter_mut().enumerate() {
                *slot = if i >= pivot {
                    stored.at(i, pivot)
                } else {
                    stored.at(pivot, i)
                };
            }
            let lg = schur_rank1_update_certified(
                &diag_orig, &col, &mut c_mat, &mut d2, n, k_lim, step, pivot,
            )?;
            log_det.add(lg);
        }

        Ok(DppMapResult {
            selected,
            gains,
            log_det: log_det.value(),
        })
    })
}

#[cfg(test)]
mod ozaki_dpp_tests {
    use super::*;

    #[test]
    fn schur_rank1_residual_handles_exact_and_near_duplicates() {
        assert_eq!(schur_rank1_residual_certified(1.0, &[1.0]), 0.0);
        // Near-duplicate with exact dyadic perturbation: 1.0 - (1.0 - 2^-40)^2 = 2*2^-40 - 2^-80.
        let eps = ldexp_f64(1.0, -40);
        let c = 1.0 - eps;
        let rem = schur_rank1_residual_certified(1.0, &[c]);
        let expected = 2.0 * eps - eps * eps;
        assert!((rem - expected).abs() <= 4.0 * unit_roundoff() * expected);
        // Over-subtraction clamps strictly to 0.0 (non-negative guard).
        assert_eq!(schur_rank1_residual_certified(1.0, &[1.0 + 1e-15]), 0.0);
        // Multi-term exact cancellation: 2.0 - (1.0^2 + 1.0^2) == 0.0.
        assert_eq!(schur_rank1_residual_certified(2.0, &[1.0, 1.0]), 0.0);
        assert!(schur_rank1_residual_certified(-1.0, &[0.0]).is_nan());
        assert!(schur_rank1_residual_certified(1.0, &[f64::NAN]).is_nan());
    }

    #[test]
    fn dpp_greedy_map_rejects_near_duplicates_and_matches_log_det() {
        // Items 0 and 1 are identical duplicates of e_0; item 2 is orthogonal e_1;
        // item 3 is near-duplicate e_0 + 1e-12 * e_1 (residual = 1e-24).
        let eps = 1.0e-12;
        let features = [[1.0, 0.0], [1.0, 0.0], [0.0, 2.0], [1.0, eps]];
        let n = features.len();
        let mut k_mat = vec![0.0; n * n];
        for i in 0..n {
            for j in 0..n {
                k_mat[i * n + j] =
                    features[i][0] * features[j][0] + features[i][1] * features[j][1];
            }
        }
        let res = dpp_greedy_map_certified(&k_mat, n, StorageOrder::RowMajor, 4, 1e-30).unwrap();
        // Item 2 has gain 4.0 (selected first), then item 0 has gain 1.0 (beats item 1 & 3 by tie/order).
        // After selecting items 2 and 0, items 1 and 3 lie strictly in span{e_0, e_1} -> exact 0 residual!
        assert_eq!(res.selected, vec![2, 0]);
        assert!((res.gains[0] - 4.0).abs() <= 4.0 * unit_roundoff());
        assert!((res.gains[1] - 1.0).abs() <= 4.0 * unit_roundoff());
        assert!((res.log_det - ln_certified(4.0)).abs() <= 4.0 * unit_roundoff());

        // 3D near-duplicate with exact dyadic residual 2^-40 / (1 + 2^-40) ~ 9.095e-13 is recovered to < 4 ULP.
        let eps = ldexp_f64(1.0, -20);
        let eps2 = eps * eps;
        let feat3 = [[1.0, 0.0, 0.0], [0.0, 2.0, 0.0], [1.0, 0.0, eps]];
        let mut k3 = vec![0.0; 9];
        for i in 0..3 {
            for j in 0..3 {
                k3[i * 3 + j] = feat3[i][0] * feat3[j][0]
                    + feat3[i][1] * feat3[j][1]
                    + feat3[i][2] * feat3[j][2];
            }
        }
        let r3 = dpp_greedy_map_certified(&k3, 3, StorageOrder::RowMajor, 3, 0.0).unwrap();
        assert_eq!(r3.selected, vec![1, 2, 0]);
        // Item 2 has L_22 = 1 + 2^-40 (> 1.0), selected second; item 0 then has exact residual eps2 / (1 + eps2).
        let expected_gain = eps2 / (1.0 + eps2);
        assert!((r3.gains[2] - expected_gain).abs() <= 4.0 * unit_roundoff() * expected_gain);
    }

    #[test]
    fn factor_ozaki_adaptive_matches_dot2_cholesky_and_upgrades_on_cancellation() {
        // Well-conditioned multi-block SPD matrix (n = 24, block_size = 8 -> 3 blocks).
        let n = 24;
        let mut a = vec![0.0; n * n];
        for i in 0..n {
            for j in 0..=i {
                let d = (i - j) as f64;
                let v = if i == j {
                    4.0 + 0.1 * (i as f64)
                } else {
                    0.25 / (1.0 + d * d)
                };
                a[i * n + j] = v;
                a[j * n + i] = v;
            }
        }
        let ref_f = SpdFactor::factor(&a, n, StorageOrder::RowMajor).unwrap();
        let (oz_f, stats) = SpdFactor::factor_ozaki_adaptive_with_stats(
            &a,
            n,
            StorageOrder::RowMajor,
            0.0,
            1e-12,
            8,
        )
        .unwrap();
        assert_eq!(stats.blocks_total, 3);
        assert_eq!(stats.blocks_ozaki, 2);
        assert!(stats.moduli_min >= 1 && stats.moduli_min <= stats.moduli_max);
        assert!((oz_f.log_det() - ref_f.log_det()).abs() <= 1e-11 * ref_f.log_det().abs().max(1.0));

        // Solve check against reference.
        let b: Vec<f64> = (0..n).map(|i| 1.0 + 0.3 * (i as f64)).collect();
        let mut x_ref = b.clone();
        let mut x_oz = b;
        ref_f.solve(&mut x_ref, 1, StorageOrder::ColMajor).unwrap();
        oz_f.solve(&mut x_oz, 1, StorageOrder::ColMajor).unwrap();
        for (&xr, &xo) in x_ref.iter().zip(&x_oz) {
            assert!((xr - xo).abs() <= 1e-10 * xr.abs().max(1.0));
        }

        // Strongly cancelling rank-deficient-plus-tiny-shift SPD matrix forces adaptive upgrade.
        let mut ill = vec![0.0; n * n];
        for i in 0..n {
            for j in 0..=i {
                let mut v = 0.0;
                for r in 0..4 {
                    let fi = ((i + 1) * (r + 1)) as f64 / (n as f64);
                    let fj = ((j + 1) * (r + 1)) as f64 / (n as f64);
                    v += fi * fj;
                }
                if i == j {
                    v += 1e-11;
                }
                ill[i * n + j] = v;
                ill[j * n + i] = v;
            }
        }
        let ref_ill = SpdFactor::factor(&ill, n, StorageOrder::RowMajor).unwrap();
        let (oz_ill, stats_ill) = SpdFactor::factor_ozaki_adaptive_with_stats(
            &ill,
            n,
            StorageOrder::RowMajor,
            0.0,
            1e-9,
            8,
        )
        .unwrap();
        assert!(stats_ill.blocks_upgraded >= 1);
        assert!(
            (oz_ill.log_det() - ref_ill.log_det()).abs() <= 1e-5 * ref_ill.log_det().abs().max(1.0)
        );
    }
}
