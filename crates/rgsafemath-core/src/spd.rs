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

use crate::eft::{Sum2, gemv_sum2_colmajor, two_sum, unit_roundoff};
use crate::elem::{ln_certified, pow2_normal};
use crate::siam::sqrt_f64;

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
    n: usize,
    /// By columns: `L`, and `-L^T` above the diagonal, so that the columns and the rows of the
    /// factor are both contiguous.
    l: Vec<f64>,
    shift: f64,
    /// 1-norm of `A + shift I`.
    norm: f64,
}

impl SpdFactor {
    /// Factors `A` of order `n`. A `Vec` becomes the storage of the factor, a slice is copied.
    pub fn factor(
        a: impl Into<Vec<f64>>,
        n: usize,
        order: StorageOrder,
    ) -> Result<Self, SpdFactorError> {
        Self::build(a.into(), n, order, 0.0)
    }

    /// Factors `A + shift I`, whose diagonal is rounded once.
    pub fn factor_with_shift(
        a: impl Into<Vec<f64>>,
        n: usize,
        order: StorageOrder,
        shift: f64,
    ) -> Result<Self, SpdFactorError> {
        Self::build(a.into(), n, order, shift)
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
            result = Self::build(a.to_vec(), n, order, shift);
            if !matches!(result, Err(SpdFactorError::Pivot { .. })) {
                break;
            }
        }
        result
    }

    // With `t = m_ij - sum_{k<j} L_ik L_jk` the pair `(high, low)` gives a `v` with
    // `|v - t| <= u |t| + gamma_{j+1}^2 (|m_ij| + sum_{k<j} |L_ik L_jk|)`. The quotient adds
    // `u |v|`, the root `2 u |v|`. Hence `|M - L L^T|_ij` is at most
    // `3 u |L_ij L_jj| + 2 gamma_{n+2}^2 (|L| |L^T|)_ij`, and by the Cauchy-Schwarz inequality
    // `(3 u + 2 gamma_{n+2}^2) sqrt(m_ii m_jj)`, terms in `u^2` included.
    fn build(
        mut l: Vec<f64>,
        n: usize,
        order: StorageOrder,
        shift: f64,
    ) -> Result<Self, SpdFactorError> {
        lower_by_columns(&mut l, n, order)?;
        let mut low = vec![0.0; n];
        for j in 0..n {
            l[j * n + j] += shift;
        }
        let norm = one_norm(&l, n, &mut low);
        for j in 0..n {
            let (done, rest) = l.split_at_mut(j * n);
            let (minus_row, high) = rest[..n].split_at_mut(j);
            let low = &mut low[j..];
            low.fill(0.0);
            gemv_sum2_colmajor(high, low, &done[j..], n, minus_row);
            let value = high[0] + low[0];
            if !(value > 0.0 && value.is_finite()) {
                return Err(SpdFactorError::Pivot { column: j, value });
            }
            let root = sqrt_f64(value);
            high[0] = root;
            for (h, c) in high[1..].iter_mut().zip(&low[1..]) {
                *h = (*h + *c) / root;
            }
            for i in j + 1..n {
                l[i * n + j] = -l[j * n + i];
            }
        }
        Ok(Self { n, l, shift, norm })
    }

    /// Order of the matrix.
    #[must_use]
    pub fn dimension(&self) -> usize {
        self.n
    }

    /// The shift that was added to the diagonal.
    #[must_use]
    pub fn shift(&self) -> f64 {
        self.shift
    }

    /// `L` with zeros above the diagonal.
    #[must_use]
    pub fn lower(&self, order: StorageOrder) -> Vec<f64> {
        let n = self.n;
        let mut out = vec![0.0; n * n];
        for j in 0..n {
            for i in j..n {
                let index = match order {
                    StorageOrder::RowMajor => i * n + j,
                    StorageOrder::ColMajor => j * n + i,
                };
                out[index] = self.l[j * n + i];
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
        self.each_column(x, nrhs, order, |x, low| self.forward_column(x, low, 0))
    }

    /// Replaces the `nrhs` columns of `x` by the solutions of `L^T y = x`.
    pub fn backward(
        &self,
        x: &mut [f64],
        nrhs: usize,
        order: StorageOrder,
    ) -> Result<(), SpdFactorError> {
        self.each_column(x, nrhs, order, |x, low| self.backward_column(x, low, 0))
    }

    /// Replaces the `nrhs` columns of `x` by the solutions of `(A + shift I) y = x`.
    pub fn solve(
        &self,
        x: &mut [f64],
        nrhs: usize,
        order: StorageOrder,
    ) -> Result<(), SpdFactorError> {
        self.each_column(x, nrhs, order, |x, low| {
            self.forward_column(x, low, 0);
            self.backward_column(x, low, 0);
        })
    }

    /// `ln det(A + shift I)`, 0 for the empty matrix.
    #[must_use]
    pub fn log_det(&self) -> f64 {
        let mut sum = Sum2::new();
        for j in 0..self.n {
            sum.add(ln_certified(self.l[j * self.n + j]));
        }
        2.0 * sum.value()
    }

    /// The inverse of `A + shift I`. Entries `(i, j)` and `(j, i)` are the same number.
    pub fn inverse(&self) -> Result<Vec<f64>, SpdFactorError> {
        let n = self.n;
        let mut out = vec![0.0; n * n];
        let mut low = vec![0.0; n];
        for j in 0..n {
            let x = &mut out[j * n..(j + 1) * n];
            x[j] = 1.0;
            self.forward_column(x, &mut low, j);
            self.backward_column(x, &mut low, j);
            for i in j + 1..n {
                out[i * n + j] = out[j * n + i];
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
        let n = self.n;
        if n == 0 {
            return 1.0;
        }
        let mut low = vec![0.0; n];
        let mut apply_inverse = |x: &mut [f64]| {
            self.forward_column(x, &mut low, 0);
            self.backward_column(x, &mut low, 0);
            x.iter().map(|v| v.abs()).sum::<f64>()
        };
        let mut x = vec![1.0 / n as f64; n];
        let mut norm = apply_inverse(&mut x);
        if n == 1 {
            return self.norm * norm;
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
        self.norm * norm.max(2.0 * apply_inverse(&mut x) / (3 * n) as f64)
    }

    /// Runs `solve` on each column of `x`, with room for the low parts of its sums.
    fn each_column(
        &self,
        x: &mut [f64],
        nrhs: usize,
        order: StorageOrder,
        solve: impl Fn(&mut [f64], &mut [f64]),
    ) -> Result<(), SpdFactorError> {
        let n = self.n;
        if n.checked_mul(nrhs) != Some(x.len()) {
            return Err(SpdFactorError::Shape);
        }
        if x.is_empty() {
            return Ok(());
        }
        let mut low = vec![0.0; n];
        if nrhs == 1 || order == StorageOrder::ColMajor {
            for column in x.chunks_exact_mut(n) {
                solve(column, &mut low);
            }
        } else {
            let mut column = vec![0.0; n];
            for r in 0..nrhs {
                for i in 0..n {
                    column[i] = x[i * nrhs + r];
                }
                solve(&mut column, &mut low);
                for i in 0..n {
                    x[i * nrhs + r] = column[i];
                }
            }
        }
        all_finite(x)
    }

    /// `x <- L^-1 x` for an `x` that is zero before the entry `from`.
    fn forward_column(&self, x: &mut [f64], low: &mut [f64], from: usize) {
        let n = self.n;
        low[from..].fill(0.0);
        for j in from..n {
            let column = &self.l[j * n + j..(j + 1) * n];
            let y = (x[j] + low[j]) / column[0];
            x[j] = y;
            gemv_sum2_colmajor(&mut x[j + 1..], &mut low[j + 1..], &column[1..], n, &[-y]);
        }
    }

    /// `x <- L^-T x` in the entries from `to` on.
    fn backward_column(&self, x: &mut [f64], low: &mut [f64], to: usize) {
        let n = self.n;
        low[to..].fill(0.0);
        for i in (to..n).rev() {
            let minus_row = &self.l[i * n..=i * n + i];
            let y = (x[i] + low[i]) / minus_row[i];
            x[i] = y;
            gemv_sum2_colmajor(&mut x[to..i], &mut low[to..i], &minus_row[to..i], n, &[y]);
        }
    }
}

/// Proves that `A + shift I` is positive definite. `false` is no statement.
///
/// `A` is the symmetric matrix with this lower triangle, and the shift is added without a
/// rounding error. `Ok(true)` for the shift `-s` therefore proves that every eigenvalue of `A`
/// is larger than `s`. A `Vec` is used as work space, a slice is copied.
///
/// The proof is that of Rump (BIT Numer. Math. 46, 433, 2006,
/// <https://doi.org/10.1007/s10543-006-0056-1>): an ordinary Cholesky factorization completes
/// after the diagonal was lowered by a bound of all its rounding errors. That bound is about
/// `n^2 u / 2` times the diagonal, so `false` is the answer for a matrix whose smallest eigenvalue
/// is positive but below it, once the diagonal is scaled to 1.
pub fn proves_positive_definite(
    a: impl Into<Vec<f64>>,
    n: usize,
    order: StorageOrder,
    shift: f64,
) -> Result<bool, SpdFactorError> {
    let mut m = a.into();
    lower_by_columns(&mut m, n, order)?;
    Ok(completes_below(&mut m, n, shift))
}

// `m` holds the lower triangle by columns. A diagonal matrix of powers of two scales `A + shift I`
// to `M` with a diagonal in [1, 4), and the factorization runs on `M - c I`. If it completes, then
// (Higham 2002, Theorem 10.3 with the index of each inner product)
//
//     R^T R = M - c I + E,   |E_ij| <= d_i d_j,   d_j^2 = gamma_{j+2} / (1 - gamma_{j+2}) m_jj,
//
// for columns counted from 0, and `d_j^2 <= (j + 3) u m_jj` as long as `(j + 2) (j + 3) <= 2^52`.
// The norm of `E` is at most `sum_j d_j^2 <= c`, and `x^T M x = |R x|^2 + x^T (c I - E) x` is
// positive for every nonzero `x`, because the diagonal of `R` is. The factor on `c` covers the
// rounding of the sum itself and at most `(n + 2) 2^-1074` of underflow in each entry.
fn completes_below(m: &mut [f64], n: usize, shift: f64) -> bool {
    if n > 1 << 25 {
        return false;
    }
    let u = unit_roundoff();
    let mut scale = vec![0_i32; n];
    let mut c = 0.0;
    for j in 0..n {
        let (sum, error) = two_sum(m[j * n + j], shift);
        let diagonal = if error >= 0.0 { sum } else { sum.next_down() };
        if !(sum < f64::INFINITY && diagonal >= f64::MIN_POSITIVE) {
            return false;
        }
        scale[j] = -((diagonal.to_bits() >> 52) as i32 - 1023).div_euclid(2);
        let diagonal = diagonal * pow2_normal(2 * scale[j]);
        m[j * n + j] = diagonal;
        c += (j + 3) as f64 * u * diagonal;
    }
    c *= 1.0 + 2.0 * (n + 8) as f64 * u;
    for j in 0..n {
        let col = &mut m[j * n..(j + 1) * n];
        col[j] = (col[j] - c).next_down();
        for (t, s) in col[j + 1..].iter_mut().zip(&scale[j + 1..]) {
            *t *= pow2_normal(scale[j] + s);
        }
    }
    proof_cholesky(m, n)
}

// Complete one panel, then use it while it is still in cache. For every
// entry the k loop still subtracts one rounded product at a time in
// ascending order. The error bound above uses that order.
fn proof_cholesky(m: &mut [f64], n: usize) -> bool {
    const PANEL: usize = 32;
    for start in (0..n).step_by(PANEL) {
        let end = (start + PANEL).min(n);
        if !factor_panel(m, n, start, end) {
            return false;
        }
        if end < n {
            let (done, trailing) = m.split_at_mut(end * n);
            update_trailing(&done[start * n..], trailing, n, end);
        }
    }
    true
}

fn factor_panel(m: &mut [f64], n: usize, start: usize, end: usize) -> bool {
    for j in start..end {
        let (done, rest) = m.split_at_mut(j * n);
        let column = &mut rest[j..n];
        for source in done[start * n..].chunks_exact(n) {
            let mult = source[j];
            for (t, x) in column.iter_mut().zip(&source[j..]) {
                *t -= x * mult;
            }
        }
        let pivot = column[0];
        if !(pivot > 0.0 && pivot.is_finite()) {
            return false;
        }
        let root = sqrt_f64(pivot);
        column[0] = root;
        for t in &mut column[1..] {
            *t /= root;
        }
    }
    true
}

fn update_trailing(panel: &[f64], trailing: &mut [f64], n: usize, start: usize) {
    #[cfg(all(feature = "std", target_arch = "x86_64", not(target_feature = "avx2")))]
    {
        #[target_feature(enable = "avx2")]
        fn avx2(panel: &[f64], trailing: &mut [f64], n: usize, start: usize) {
            update_tiles(panel, trailing, n, start);
        }
        if crate::eft::isa_flags().avx2 {
            // Safety: the running CPU and OS support AVX2.
            return unsafe { avx2(panel, trailing, n, start) };
        }
    }
    update_tiles(panel, trailing, n, start);
}

// Four consecutive columns share the same eight input rows. Only the
// rectangle below the diagonal block admits full tiles. The two strips
// and a short last group use the same subtraction on individual entries.
#[inline(always)]
fn update_tiles(panel: &[f64], trailing: &mut [f64], n: usize, start: usize) {
    const COLS: usize = 4;
    const ROWS: usize = 8;
    for (group, dst) in trailing.chunks_mut(COLS * n).enumerate() {
        let j = start + group * COLS;
        let first = (j + COLS).min(n);
        let last = first + (n - first) / ROWS * ROWS;
        for (k, col) in dst.chunks_exact_mut(n).enumerate() {
            for source in panel.chunks_exact(n) {
                let mult = source[j + k];
                for i in j + k..first {
                    col[i] -= source[i] * mult;
                }
                for i in last..n {
                    col[i] -= source[i] * mult;
                }
            }
        }
        for r in (first..last).step_by(ROWS) {
            let mut tile = [[0.0; ROWS]; COLS];
            for (buf, col) in tile.iter_mut().zip(dst.chunks_exact(n)) {
                buf.copy_from_slice(&col[r..r + ROWS]);
            }
            for source in panel.chunks_exact(n) {
                let rows = &source[r..r + ROWS];
                for (buf, &mult) in tile.iter_mut().zip(&source[j..first]) {
                    for (entry, x) in buf.iter_mut().zip(rows) {
                        *entry -= x * mult;
                    }
                }
            }
            for (buf, col) in tile.iter().zip(dst.chunks_exact_mut(n)) {
                col[r..r + ROWS].copy_from_slice(buf);
            }
        }
    }
}

/// Moves the lower triangle of a matrix of order `n` to where the storage by columns has it.
fn lower_by_columns(a: &mut [f64], n: usize, order: StorageOrder) -> Result<(), SpdFactorError> {
    if n.checked_mul(n) != Some(a.len()) {
        return Err(SpdFactorError::Shape);
    }
    if order == StorageOrder::RowMajor {
        for j in 0..n {
            for i in j + 1..n {
                a[j * n + i] = a[i * n + j];
            }
        }
    }
    Ok(())
}

/// 1-norm of the symmetric matrix with this lower triangle, `sums` being zero on entry.
fn one_norm(lower: &[f64], n: usize, sums: &mut [f64]) -> f64 {
    for j in 0..n {
        sums[j] += lower[j * n + j].abs();
        for i in j + 1..n {
            let size = lower[j * n + i].abs();
            sums[i] += size;
            sums[j] += size;
        }
    }
    sums.iter().fold(0.0, |norm, &sum| norm.max(sum))
}

fn all_finite(x: &[f64]) -> Result<(), SpdFactorError> {
    match x.iter().position(|v| !v.is_finite()) {
        Some(index) => Err(SpdFactorError::NonFinite { index }),
        None => Ok(()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn proof_panels_keep_every_factor_bit() {
        let mut state = 0x1563_a029_c19b_27f5_u64;
        for n in [1, 31, 32, 33, 35, 36, 43, 44, 45, 63, 64, 65, 97, 129, 257] {
            let mut a = vec![f64::NAN; n * n];
            for j in 0..n {
                a[j * n + j] = 1.25;
                for i in j + 1..n {
                    state ^= state << 13;
                    state ^= state >> 7;
                    state ^= state << 17;
                    a[j * n + i] = ((state as i64) as f64) / (n as f64 * (1_u64 << 63) as f64);
                }
            }
            let mut reference = a.clone();
            assert!(factor_panel(&mut reference, n, 0, n));
            let mut blocked = a.clone();
            assert!(proof_cholesky(&mut blocked, n));
            for (got, want) in blocked.iter().zip(&reference) {
                assert_eq!(got.to_bits(), want.to_bits(), "n = {n}");
            }
            a[n * n - 1] = 0.0;
            assert!(!proof_cholesky(&mut a, n));
        }
    }
}
