// MIT License
// Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>

//! The plain matrix-vector product.

use super::{Op, extent};

/// Where the matrix-vector product changes its kernel, for tests and tuning sweeps.
///
/// The fields act on a CPU with AVX-512 alone. Every value is valid.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct GemvTuning {
    /// `A * x` for a matrix of at most this many rows keeps `y` in registers while the
    /// columns go by. A taller matrix adds eight columns to `y` at a time.
    pub strip_rows: usize,
    /// Columns between two writes of `y` while `y` stays in registers. The kernel takes at
    /// least 1 and at most 256.
    pub block_cols: usize,
}

impl GemvTuning {
    /// The tuning that [`gemv`] and [`gemv_raw`] use.
    pub const DEFAULT: Self = Self {
        strip_rows: 63,
        block_cols: 256,
    };
}

impl Default for GemvTuning {
    fn default() -> Self {
        Self::DEFAULT
    }
}

/// `y <- beta * y` for `n` numbers at a step of `inc`. With `beta == 0` the old numbers are
/// not read.
///
/// # Safety
///
/// The numbers at `y + i * inc` are writable for `i < n`.
unsafe fn scale(n: usize, beta: f64, y: *mut f64, inc: isize) {
    if beta == 1.0 {
        return;
    }
    for i in 0..n {
        // SAFETY: the caller makes element `i` writable.
        unsafe {
            let at = y.wrapping_offset(i as isize * inc);
            *at = if beta == 0.0 { 0.0 } else { beta * *at };
        }
    }
}

/// `y <- alpha * op(A) * x + beta * y` in the order of the reference BLAS: `y` is scaled
/// first, and then each column of `A` is added to it, or summed against `x`, in turn. The
/// sums start from `+0`, so with `beta == 0` a sum that is exactly zero gives `+0`.
///
/// # Safety
///
/// As for [`gemv_raw`], with `m`, `n` and the length of `y` at least 1.
unsafe fn portable(
    op: Op,
    m: usize,
    n: usize,
    alpha: f64,
    a: *const f64,
    lda: usize,
    x: *const f64,
    incx: isize,
    beta: f64,
    y: *mut f64,
    incy: isize,
) {
    // SAFETY: the caller makes the matrix and `x` readable and `y` writable, and every
    // address below is one of their entries.
    unsafe {
        match op {
            Op::NoTrans => {
                scale(m, beta, y, incy);
                for j in 0..n {
                    let scaled = alpha * *x.wrapping_offset(j as isize * incx);
                    let column = core::slice::from_raw_parts(a.add(j * lda), m);
                    if incy == 1 {
                        let out = core::slice::from_raw_parts_mut(y, m);
                        for (entry, &factor) in out.iter_mut().zip(column) {
                            *entry += scaled * factor;
                        }
                    } else {
                        for (i, &factor) in column.iter().enumerate() {
                            *y.wrapping_offset(i as isize * incy) += scaled * factor;
                        }
                    }
                }
            }
            Op::Trans => {
                scale(n, beta, y, incy);
                for j in 0..n {
                    let column = core::slice::from_raw_parts(a.add(j * lda), m);
                    let mut sum = 0.0;
                    for (i, &factor) in column.iter().enumerate() {
                        sum += factor * *x.wrapping_offset(i as isize * incx);
                    }
                    *y.wrapping_offset(j as isize * incy) += alpha * sum;
                }
            }
        }
    }
}

/// The product with AVX-512. The kernels take a contiguous `y` for `A * x` and a
/// contiguous `x` for `A^T * x`, so a vector at another step goes through a copy.
///
/// # Safety
///
/// As for [`gemv_raw`], on a CPU with AVX-512F, with `m`, `n` and the length of `y` at
/// least 1.
#[cfg(all(feature = "std", target_arch = "x86_64"))]
unsafe fn with_avx512(
    tuning: &GemvTuning,
    op: Op,
    m: usize,
    n: usize,
    alpha: f64,
    a: *const f64,
    lda: isize,
    x: *const f64,
    incx: isize,
    beta: f64,
    y: *mut f64,
    incy: isize,
) {
    use super::avx512_gemv::{gemv_n, gemv_t};
    use alloc::vec::Vec;

    // SAFETY: the caller upholds the contract of `gemv_raw` on a CPU with AVX-512F, and
    // the copies below hold the numbers of the vectors that they stand for.
    unsafe {
        match op {
            Op::NoTrans if incy == 1 => gemv_n(tuning, m, n, alpha, a, lda, x, incx, beta, y),
            Op::NoTrans => {
                // With `beta == 0` the old numbers of `y` are not read.
                let mut dense: Vec<f64> = (0..m)
                    .map(|i| {
                        if beta == 0.0 {
                            0.0
                        } else {
                            *y.wrapping_offset(i as isize * incy)
                        }
                    })
                    .collect();
                gemv_n(
                    tuning,
                    m,
                    n,
                    alpha,
                    a,
                    lda,
                    x,
                    incx,
                    beta,
                    dense.as_mut_ptr(),
                );
                for (i, &value) in dense.iter().enumerate() {
                    *y.wrapping_offset(i as isize * incy) = value;
                }
            }
            Op::Trans if incx == 1 => gemv_t(m, n, alpha, a, lda, x, beta, y, incy),
            Op::Trans => {
                let dense: Vec<f64> = (0..m)
                    .map(|i| *x.wrapping_offset(i as isize * incx))
                    .collect();
                gemv_t(m, n, alpha, a, lda, dense.as_ptr(), beta, y, incy);
            }
        }
    }
}

/// `y <- alpha * op(A) * x + beta * y` by address.
///
/// `A` is `m` by `n` and column-major. With [`Op::NoTrans`] `x` holds `n` numbers and `y`
/// holds `m`, and with [`Op::Trans`] `x` holds `m` and `y` holds `n`. Element `i` of `x` is
/// at `x + i * incx` and element `i` of `y` at `y + i * incy`. With `alpha == 0`, or with
/// an empty `x`, neither `A` nor `x` is read, and with `beta == 0` the old numbers of `y`
/// are not read.
///
/// # Safety
///
/// `a` addresses a column-major `m` by `n` matrix with leading dimension `lda`, which is at
/// least `m` and at least 1. The elements of `x` are readable. The elements of `y` are
/// writable, at distinct addresses, and none of them is a number of `A` or of `x`. Every
/// index fits `isize`.
pub unsafe fn gemv_raw(
    op: Op,
    m: usize,
    n: usize,
    alpha: f64,
    a: *const f64,
    lda: usize,
    x: *const f64,
    incx: isize,
    beta: f64,
    y: *mut f64,
    incy: isize,
) {
    // SAFETY: the caller upholds the same contract.
    unsafe {
        gemv_raw_with(
            &GemvTuning::DEFAULT,
            op,
            m,
            n,
            alpha,
            a,
            lda,
            x,
            incx,
            beta,
            y,
            incy,
        );
    }
}

/// [`gemv_raw`] with a given tuning.
///
/// For tests and tuning sweeps. Every tuning is valid.
///
/// # Safety
///
/// As for [`gemv_raw`].
pub unsafe fn gemv_raw_with(
    tuning: &GemvTuning,
    op: Op,
    m: usize,
    n: usize,
    alpha: f64,
    a: *const f64,
    lda: usize,
    x: *const f64,
    incx: isize,
    beta: f64,
    y: *mut f64,
    incy: isize,
) {
    let (len_x, len_y) = match op {
        Op::NoTrans => (n, m),
        Op::Trans => (m, n),
    };
    if len_y == 0 {
        return;
    }
    if alpha == 0.0 || len_x == 0 {
        // SAFETY: the caller gives a writable `y`.
        unsafe { scale(len_y, beta, y, incy) };
        return;
    }
    #[cfg(all(feature = "std", target_arch = "x86_64"))]
    {
        if std::is_x86_feature_detected!("avx512f") {
            // SAFETY: the CPU has AVX-512F and the caller upholds the contract above.
            unsafe {
                with_avx512(
                    tuning,
                    op,
                    m,
                    n,
                    alpha,
                    a,
                    lda as isize,
                    x,
                    incx,
                    beta,
                    y,
                    incy,
                );
            }
            return;
        }
    }
    let _ = tuning;
    // SAFETY: the caller upholds the contract above.
    unsafe { portable(op, m, n, alpha, a, lda, x, incx, beta, y, incy) };
}

/// `y <- alpha * op(A) * x + beta * y` for a column-major `m` by `n` matrix `A`.
///
/// With [`Op::NoTrans`] `x` holds `n` numbers and `y` holds `m`, and with [`Op::Trans`]
/// `x` holds `m` and `y` holds `n`. With `alpha == 0` neither `A` nor `x` is read, and with
/// `beta == 0` the old numbers of `y` are not read, so `y` may then hold anything, a NaN
/// included.
///
/// `alpha` multiplies each number of `x` before the products of `A * x` and each finished
/// sum of `A^T * x`, as in the reference BLAS. With `beta == 0` a sum that is exactly zero
/// gives `+0`.
///
/// Each number of the result is a sum of rounded products in an order that the shape
/// fixes. With `p` the length of `x`, `u = 2^-53` and `g = (p + 2) u / (1 - (p + 2) u)`
/// its error is at most `g * (|alpha| * |op(A)| * |x| + |beta| * |y|)` entry by entry,
/// while no product and no partial sum overflows or falls below the normal numbers.
///
/// # Example
///
/// ```
/// use rgsafemath_core::dense::{Op, gemv};
///
/// // [1 3 5]   [1]   [22]
/// // [2 4 6] * [2] = [28]
/// //           [3]
/// let a = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
/// let mut y = [0.0; 2];
/// gemv(Op::NoTrans, 2, 3, 1.0, &a, 2, &[1.0, 2.0, 3.0], 0.0, &mut y);
/// assert_eq!(y, [22.0, 28.0]);
/// ```
///
/// # Panics
///
/// When `lda` is below `m` or below 1, `a` is shorter than its matrix, or `x` or `y` has
/// another length than the shape asks for.
pub fn gemv(
    op: Op,
    m: usize,
    n: usize,
    alpha: f64,
    a: &[f64],
    lda: usize,
    x: &[f64],
    beta: f64,
    y: &mut [f64],
) {
    let (len_x, len_y) = match op {
        Op::NoTrans => (n, m),
        Op::Trans => (m, n),
    };
    let a_len = extent("dense::gemv", "A", m, n, lda);
    assert!(
        a.len() >= a_len,
        "dense::gemv: A holds {} numbers, below {a_len}",
        a.len()
    );
    assert_eq!(
        x.len(),
        len_x,
        "dense::gemv: x holds another count than the shape asks for"
    );
    assert_eq!(
        y.len(),
        len_y,
        "dense::gemv: y holds another count than the shape asks for"
    );
    // SAFETY: the slices cover the matrix and both vectors, and `y` is a unique borrow.
    unsafe {
        gemv_raw(
            op,
            m,
            n,
            alpha,
            a.as_ptr(),
            lda,
            x.as_ptr(),
            1,
            beta,
            y.as_mut_ptr(),
            1,
        );
    }
}
