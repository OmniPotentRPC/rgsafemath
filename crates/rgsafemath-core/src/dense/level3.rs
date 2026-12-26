// MIT License
// Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>

//! The plain symmetric rank-k update.

use alloc::vec;

use super::{GemmTuning, Op, extent, gemm_raw_with};

/// The triangle of a symmetric matrix that a routine reads and writes.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Uplo {
    /// The entries `(i, j)` with `i <= j`.
    Upper,
    /// The entries `(i, j)` with `i >= j`.
    Lower,
}

/// Columns of `C` that one pass of the portable update covers.
const BLOCK: usize = 96;

/// The rows of column `j` of an order `n` matrix that lie in the triangle.
#[inline(always)]
fn rows_of(uplo: Uplo, n: usize, j: usize) -> core::ops::Range<usize> {
    match uplo {
        Uplo::Upper => 0..j + 1,
        Uplo::Lower => j..n,
    }
}

/// `C <- beta * C` on one triangle. With `beta == 0` the old entries are not read.
///
/// # Safety
///
/// The triangle of the order `n` matrix at `c` with leading dimension `ldc` is writable.
unsafe fn scale(uplo: Uplo, n: usize, beta: f64, c: *mut f64, ldc: usize) {
    if beta == 1.0 {
        return;
    }
    for j in 0..n {
        for i in rows_of(uplo, n, j) {
            // SAFETY: entry `(i, j)` lies in the triangle.
            unsafe {
                let at = c.add(i + j * ldc);
                *at = if beta == 0.0 { 0.0 } else { beta * *at };
            }
        }
    }
}

/// What a sum over no products leaves on one triangle: `C <- alpha * 0 + beta * C`. With
/// `beta == 0` the old entries are not read, and with `beta == 1` nothing is written, as in
/// the reference BLAS.
///
/// # Safety
///
/// The triangle of the order `n` matrix at `c` with leading dimension `ldc` is writable.
unsafe fn empty(uplo: Uplo, n: usize, alpha: f64, beta: f64, c: *mut f64, ldc: usize) {
    if beta == 1.0 {
        return;
    }
    let nothing = alpha * 0.0;
    for j in 0..n {
        for i in rows_of(uplo, n, j) {
            // SAFETY: entry `(i, j)` lies in the triangle.
            unsafe {
                let at = c.add(i + j * ldc);
                *at = if beta == 0.0 {
                    nothing + 0.0
                } else {
                    nothing + beta * *at
                };
            }
        }
    }
}

/// The update through matrix products of blocks: the square on the diagonal of each
/// block of columns as a full product, whose triangle goes to `C`, and the rows below or
/// above it as a product in place.
///
/// # Safety
///
/// As for [`syrk_raw`], with `n`, `k` and `alpha` different from zero. `transposed` is the
/// operation that turns the rows of `op(A)` into `op(A)^T`.
unsafe fn blocked(
    tuning: &GemmTuning,
    uplo: Uplo,
    op: Op,
    transposed: Op,
    n: usize,
    k: usize,
    alpha: f64,
    a: *const f64,
    lda: usize,
    beta: f64,
    c: *mut f64,
    ldc: usize,
) {
    // `op(A)` with its rows from `row` on, as an operand of the matrix product.
    let rows_from = |row: usize| match op {
        Op::NoTrans => a.wrapping_add(row),
        Op::Trans => a.wrapping_add(row * lda),
    };
    let width = n.min(BLOCK);
    let mut square = vec![0.0_f64; width * width];
    let mut j0 = 0;
    while j0 < n {
        let jb = (n - j0).min(BLOCK);
        // SAFETY: every block below is a part of `op(A)` or of the triangle of `C`, and
        // `square` holds `jb * jb` numbers.
        unsafe {
            // The block on the diagonal, as a full square, and then its triangle into `C`.
            gemm_raw_with(
                tuning,
                op,
                transposed,
                jb,
                jb,
                k,
                alpha,
                rows_from(j0),
                lda,
                rows_from(j0),
                lda,
                0.0,
                square.as_mut_ptr(),
                jb,
            );
            for j in 0..jb {
                for i in rows_of(uplo, jb, j) {
                    let at = c.add(j0 + i + (j0 + j) * ldc);
                    let part = square[i + j * jb];
                    *at = if beta == 0.0 {
                        part
                    } else if beta == 1.0 {
                        *at + part
                    } else {
                        beta * *at + part
                    };
                }
            }
            // The rest of these columns: the rows below the block, or the rows above it.
            match uplo {
                Uplo::Lower => {
                    let below = n - j0 - jb;
                    gemm_raw_with(
                        tuning,
                        op,
                        transposed,
                        below,
                        jb,
                        k,
                        alpha,
                        rows_from(j0 + jb),
                        lda,
                        rows_from(j0),
                        lda,
                        beta,
                        c.wrapping_add(j0 + jb + j0 * ldc),
                        ldc,
                    );
                }
                Uplo::Upper => {
                    gemm_raw_with(
                        tuning,
                        op,
                        transposed,
                        j0,
                        jb,
                        k,
                        alpha,
                        rows_from(0),
                        lda,
                        rows_from(j0),
                        lda,
                        beta,
                        c.wrapping_add(j0 * ldc),
                        ldc,
                    );
                }
            }
        }
        j0 += jb;
    }
}

/// `C <- alpha * op(A) * op(A)^T + beta * C` on one triangle, by address, with a given
/// tuning of the matrix product.
///
/// For tests and tuning sweeps. Every tuning is valid: the block sizes go through
/// [`GemmTuning::normalized`].
///
/// # Safety
///
/// As for [`syrk_raw`].
#[doc(hidden)]
pub unsafe fn syrk_raw_with(
    tuning: &GemmTuning,
    uplo: Uplo,
    op: Op,
    n: usize,
    k: usize,
    alpha: f64,
    a: *const f64,
    lda: usize,
    beta: f64,
    c: *mut f64,
    ldc: usize,
) {
    if n == 0 {
        return;
    }
    if alpha == 0.0 || k == 0 {
        // SAFETY: the caller gives a writable triangle.
        unsafe {
            if alpha != 0.0 && op == Op::Trans {
                // The reference multiplies the empty sum by `alpha` for a transposed `A`.
                empty(uplo, n, alpha, beta, c, ldc);
            } else {
                scale(uplo, n, beta, c, ldc);
            }
        }
        return;
    }
    // The operation that turns the rows of `op(A)` into `op(A)^T`.
    let transposed = match op {
        Op::NoTrans => Op::Trans,
        Op::Trans => Op::NoTrans,
    };
    #[cfg(all(feature = "std", target_arch = "x86_64"))]
    {
        if std::is_x86_feature_detected!("avx512f") {
            let tuning = tuning.normalized();
            // SAFETY: the CPU has AVX-512F, the two views are `op(A)` and its transpose, and
            // the caller upholds the contract of `syrk_raw`.
            unsafe {
                super::avx512::syrk(
                    &tuning,
                    uplo == Uplo::Lower,
                    n,
                    k,
                    alpha,
                    super::View::of(op, a, lda),
                    super::View::of(transposed, a, lda),
                    beta,
                    c,
                    ldc as isize,
                );
            }
            return;
        }
    }
    // SAFETY: the caller upholds the contract of `syrk_raw`.
    unsafe {
        blocked(
            tuning, uplo, op, transposed, n, k, alpha, a, lda, beta, c, ldc,
        );
    }
}

/// `C <- alpha * op(A) * op(A)^T + beta * C` on one triangle, by address.
///
/// `C` is symmetric of order `n` and column-major. With [`Op::NoTrans`] `A` is `n` by `k`
/// and the update is `A * A^T`, and with [`Op::Trans`] `A` is `k` by `n` and the update is
/// `A^T * A`. The other triangle of `C` is neither read nor written. With `alpha == 0` or
/// `k == 0` `A` is not read, and with `beta == 0` the old entries of `C` are not read.
/// With `k == 0` the triangle becomes `beta * C`, except that [`Op::Trans`] gives
/// `alpha * 0 + beta * C` as in the reference BLAS, which is a NaN for an infinite or NaN
/// `alpha`.
///
/// # Safety
///
/// `a` and `c` address column-major matrices of the stated shapes with the stated leading
/// dimensions, each at least the row count of its matrix and at least 1. `A` is readable,
/// the triangle of `C` is writable and overlaps no number of `A`. Every index fits `isize`.
pub unsafe fn syrk_raw(
    uplo: Uplo,
    op: Op,
    n: usize,
    k: usize,
    alpha: f64,
    a: *const f64,
    lda: usize,
    beta: f64,
    c: *mut f64,
    ldc: usize,
) {
    // SAFETY: the caller upholds the same contract.
    unsafe {
        syrk_raw_with(
            &GemmTuning::current(),
            uplo,
            op,
            n,
            k,
            alpha,
            a,
            lda,
            beta,
            c,
            ldc,
        );
    }
}

/// `C <- alpha * op(A) * op(A)^T + beta * C` on one triangle of a symmetric matrix.
///
/// `C` is of order `n` and column-major. With [`Op::NoTrans`] `A` is `n` by `k` and the
/// update is `A * A^T`, and with [`Op::Trans`] `A` is `k` by `n` and the update is
/// `A^T * A`. The other triangle of `C` is neither read nor written. With `beta == 0` the
/// old entries of the triangle are not read.
///
/// Each entry is a sum of `k` rounded products in an order that the shapes fix, and
/// `alpha` multiplies the finished sum. With `u = 2^-53` and
/// `g = (k + 2) u / (1 - (k + 2) u)` the error of an entry is at most
/// `g * (|alpha| * |op(A)| * |op(A)|^T + |beta| * |C|)` entry by entry, while no product
/// and no partial sum overflows or falls below the normal numbers.
///
/// Every product is formed. The reference DSYRK with an untransposed `A` skips the
/// products of an entry of `A` that is zero, so it keeps an entry of `C` where this
/// routine stores a NaN for a zero times an infinity. With `beta == 0` a sum that is
/// exactly zero gives `+0`.
///
/// # Example
///
/// ```
/// use rgsafemath_core::dense::{Op, Uplo, syrk};
///
/// // [1 3]   [1 2]   [10 14]
/// // [2 4] * [3 4] = [14 20]
/// let a = [1.0, 2.0, 3.0, 4.0];
/// let mut c = [0.0, 0.0, -1.0, 0.0];
/// syrk(Uplo::Lower, Op::NoTrans, 2, 2, 1.0, &a, 2, 0.0, &mut c, 2);
/// assert_eq!(c, [10.0, 14.0, -1.0, 20.0]);
/// ```
///
/// # Panics
///
/// When a leading dimension is below the row count of its matrix or below 1, or a slice is
/// shorter than its matrix.
pub fn syrk(
    uplo: Uplo,
    op: Op,
    n: usize,
    k: usize,
    alpha: f64,
    a: &[f64],
    lda: usize,
    beta: f64,
    c: &mut [f64],
    ldc: usize,
) {
    let (a_rows, a_cols) = match op {
        Op::NoTrans => (n, k),
        Op::Trans => (k, n),
    };
    let a_len = extent("dense::syrk", "A", a_rows, a_cols, lda);
    let c_len = extent("dense::syrk", "C", n, n, ldc);
    assert!(
        a.len() >= a_len,
        "dense::syrk: A holds {} numbers, below {a_len}",
        a.len()
    );
    assert!(
        c.len() >= c_len,
        "dense::syrk: C holds {} numbers, below {c_len}",
        c.len()
    );
    // SAFETY: the slices cover both matrices, and `c` is a unique borrow.
    unsafe {
        syrk_raw(
            uplo,
            op,
            n,
            k,
            alpha,
            a.as_ptr(),
            lda,
            beta,
            c.as_mut_ptr(),
            ldc,
        )
    };
}
