// MIT License
// Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>

//! The routines with their arguments by value and checked, as both interfaces call them.
//!
//! A count or an increment is an `i64` here. A vector is the address of its first number
//! in memory, as the BLAS passes it, so with a negative increment element 0 is the last
//! number in memory.

use std::borrow::Cow;

use rgsafemath_core::dense::{self, Op, Uplo};

use crate::Mode;

/// The address of element 0 of a vector with `n >= 1` elements, the increment `inc` and
/// its first number in memory at `x`.
#[inline(always)]
fn first(x: *const f64, n: usize, inc: isize) -> *const f64 {
    if inc < 0 {
        x.wrapping_offset(((n - 1) as isize).wrapping_mul(inc.wrapping_neg()))
    } else {
        x
    }
}

/// [`first`] for a vector that is written.
#[inline(always)]
fn first_mut(x: *mut f64, n: usize, inc: isize) -> *mut f64 {
    first(x, n, inc).cast_mut()
}

/// The `n` elements of a vector in order: borrowed when they are adjacent in memory, and
/// copied otherwise.
///
/// # Safety
///
/// The number at `x + i * inc` is readable for `i < n`, and with `inc == 1` nothing
/// writes to those numbers during `'a`.
unsafe fn gathered<'a>(n: usize, x: *const f64, inc: isize) -> Cow<'a, [f64]> {
    if inc == 1 {
        // SAFETY: the caller makes `n` adjacent numbers readable for `'a`.
        Cow::Borrowed(unsafe { core::slice::from_raw_parts(x, n) })
    } else {
        // SAFETY: the caller makes each of these numbers readable.
        Cow::Owned(
            (0..n)
                .map(|i| unsafe { *x.wrapping_offset(i as isize * inc) })
                .collect(),
        )
    }
}

/// `value` when it is finite, and `plain()` otherwise.
#[inline(always)]
fn finite_or(value: f64, plain: impl FnOnce() -> f64) -> f64 {
    if value.is_finite() { value } else { plain() }
}

/// The dot product of two vectors of `n >= 1` elements in `mode`.
///
/// # Safety
///
/// `x` and `y` are the addresses of element 0 of two readable vectors with these
/// increments.
pub(crate) unsafe fn dot_in(
    mode: Mode,
    n: usize,
    x: *const f64,
    incx: isize,
    y: *const f64,
    incy: isize,
) -> f64 {
    if mode == Mode::Plain {
        // SAFETY: the caller makes both vectors readable.
        return unsafe { dense::dot_raw(n, x, incx, y, incy) };
    }
    // SAFETY: the caller makes both vectors readable, and this function writes nothing.
    let (x, y) = unsafe { (gathered(n, x, incx), gathered(n, y, incy)) };
    if mode == Mode::Reproducible {
        rgsafemath_core::repro_dot(&x, &y)
    } else {
        finite_or(rgsafemath_core::dot2(&x, &y), || dense::dot(&x, &y))
    }
}

/// The sum of a vector of `n >= 1` elements in `mode`, or with `magnitudes` the sum of
/// the magnitudes of its elements.
///
/// # Safety
///
/// `x` is the address of element 0 of a readable vector with this increment.
pub(crate) unsafe fn sum_in(
    mode: Mode,
    magnitudes: bool,
    n: usize,
    x: *const f64,
    inc: isize,
) -> f64 {
    if mode == Mode::Plain {
        // SAFETY: the caller makes the vector readable.
        return unsafe {
            if magnitudes {
                dense::asum_raw(n, x, inc)
            } else {
                dense::sum_raw(n, x, inc)
            }
        };
    }
    let x: Cow<'_, [f64]> = if magnitudes {
        // SAFETY: the caller makes each of these numbers readable.
        Cow::Owned(
            (0..n)
                .map(|i| unsafe { *x.wrapping_offset(i as isize * inc) }.abs())
                .collect(),
        )
    } else {
        // SAFETY: the caller makes the vector readable, and this function writes nothing.
        unsafe { gathered(n, x, inc) }
    };
    if mode == Mode::Reproducible {
        rgsafemath_core::repro_sum(&x)
    } else {
        finite_or(rgsafemath_core::sum2(&x), || dense::sum(&x))
    }
}

/// The Euclidean norm of a vector of `n >= 1` elements in `mode`.
///
/// # Safety
///
/// `x` is the address of element 0 of a readable vector with this increment.
pub(crate) unsafe fn nrm2_in(mode: Mode, n: usize, x: *const f64, inc: isize) -> f64 {
    if inc == 0 {
        // The reference routine reads its one number `n` times.
        // SAFETY: the caller makes element 0 readable.
        return (n as f64).sqrt() * unsafe { *x }.abs();
    }
    if mode != Mode::Plain {
        // SAFETY: the caller makes the vector readable, and this function writes nothing.
        return rgsafemath_core::blue_norm2(&unsafe { gathered(n, x, inc) });
    }
    // SAFETY: the caller makes the vector readable.
    unsafe { dense::nrm2_raw(n, x, inc) }
}

/// `DDOT`: the dot product of two vectors, and 0 for `n <= 0`.
///
/// # Safety
///
/// The contract of the BLAS routine.
pub(crate) unsafe fn ddot(n: i64, x: *const f64, incx: i64, y: *const f64, incy: i64) -> f64 {
    if n <= 0 {
        return 0.0;
    }
    let (n, incx, incy) = (n as usize, incx as isize, incy as isize);
    // SAFETY: the caller describes two readable vectors.
    unsafe {
        dot_in(
            Mode::current(),
            n,
            first(x, n, incx),
            incx,
            first(y, n, incy),
            incy,
        )
    }
}

/// `DNRM2`: the Euclidean norm of a vector, and 0 for `n <= 0`.
///
/// # Safety
///
/// The contract of the BLAS routine.
pub(crate) unsafe fn dnrm2(n: i64, x: *const f64, incx: i64) -> f64 {
    if n <= 0 {
        return 0.0;
    }
    let (n, incx) = (n as usize, incx as isize);
    // SAFETY: the caller describes a readable vector.
    unsafe { nrm2_in(Mode::current(), n, first(x, n, incx), incx) }
}

/// `DASUM` and the extension `DSUM`: the sum of the magnitudes of a vector or the sum of
/// its elements, and 0 for `n <= 0` or `incx <= 0`.
///
/// # Safety
///
/// The contract of the BLAS routine.
pub(crate) unsafe fn dsum(magnitudes: bool, n: i64, x: *const f64, incx: i64) -> f64 {
    if n <= 0 || incx <= 0 {
        return 0.0;
    }
    // SAFETY: the caller describes a readable vector.
    unsafe { sum_in(Mode::current(), magnitudes, n as usize, x, incx as isize) }
}

/// `DAXPY`: `y <- alpha * x + y`. Nothing happens for `n <= 0` or `alpha == 0`.
///
/// # Safety
///
/// The contract of the BLAS routine.
pub(crate) unsafe fn daxpy(n: i64, alpha: f64, x: *const f64, incx: i64, y: *mut f64, incy: i64) {
    if n <= 0 || alpha == 0.0 {
        return;
    }
    let (n, incx, incy) = (n as usize, incx as isize, incy as isize);
    let x = first(x, n, incx);
    if incy == 0 {
        // Every update lands on the one number of `y`, in the order of the elements.
        // SAFETY: the caller makes `x` readable and that number writable.
        unsafe {
            let mut value = *y;
            for i in 0..n {
                value += alpha * *x.wrapping_offset(i as isize * incx);
            }
            *y = value;
        }
        return;
    }
    // SAFETY: the caller describes a readable `x` and a writable `y` at distinct
    // addresses.
    unsafe { dense::axpy_raw(n, alpha, x, incx, first_mut(y, n, incy), incy) };
}

/// `DSCAL`: `x <- alpha * x`. Nothing happens for `n <= 0`, `incx <= 0` or `alpha == 1`.
///
/// # Safety
///
/// The contract of the BLAS routine.
pub(crate) unsafe fn dscal(n: i64, alpha: f64, x: *mut f64, incx: i64) {
    if n <= 0 || incx <= 0 || alpha == 1.0 {
        return;
    }
    // SAFETY: the caller describes a writable vector.
    unsafe { dense::scal_raw(n as usize, alpha, x, incx as isize) };
}

/// `DGEMV` after its checks: `y <- alpha * op(A) * x + beta * y` for a column-major `m`
/// by `n` matrix. Nothing happens when `m` or `n` is 0, as in the reference routine.
///
/// # Safety
///
/// The contract of the BLAS routine, with `m >= 0`, `n >= 0`, `lda >= max(1, m)` and
/// increments other than 0.
pub(crate) unsafe fn dgemv(
    op: Op,
    m: i64,
    n: i64,
    alpha: f64,
    a: *const f64,
    lda: i64,
    x: *const f64,
    incx: i64,
    beta: f64,
    y: *mut f64,
    incy: i64,
) {
    if m == 0 || n == 0 {
        return;
    }
    let (m, n, lda) = (m as usize, n as usize, lda as usize);
    let (incx, incy) = (incx as isize, incy as isize);
    let (len_x, len_y) = match op {
        Op::NoTrans => (n, m),
        Op::Trans => (m, n),
    };
    let (x, y) = (first(x, len_x, incx), first_mut(y, len_y, incy));
    // SAFETY: the caller describes a readable matrix and `x` and a writable `y`.
    unsafe { dense::gemv_raw(op, m, n, alpha, a, lda, x, incx, beta, y, incy) };
}

/// `DGEMM` after its checks: `C <- alpha * op(A) * op(B) + beta * C` for column-major
/// matrices, with `C` of `m` by `n` numbers and `k` the count of columns of `op(A)`.
///
/// # Safety
///
/// The contract of the BLAS routine, with counts that are not negative and leading
/// dimensions that the reference routine accepts.
pub(crate) unsafe fn dgemm(
    op_a: Op,
    op_b: Op,
    m: i64,
    n: i64,
    k: i64,
    alpha: f64,
    a: *const f64,
    lda: i64,
    b: *const f64,
    ldb: i64,
    beta: f64,
    c: *mut f64,
    ldc: i64,
) {
    let (m, n, k) = (m as usize, n as usize, k as usize);
    let (lda, ldb, ldc) = (lda as usize, ldb as usize, ldc as usize);
    // SAFETY: the caller describes readable operands and a writable result.
    unsafe { dense::gemm_raw(op_a, op_b, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc) };
}

/// `DSYRK` after its checks: `C <- alpha * op(A) * op(A)^T + beta * C` on one triangle
/// of a column-major matrix of order `n`.
///
/// # Safety
///
/// The contract of the BLAS routine, with counts that are not negative and leading
/// dimensions that the reference routine accepts.
pub(crate) unsafe fn dsyrk(
    uplo: Uplo,
    op: Op,
    n: i64,
    k: i64,
    alpha: f64,
    a: *const f64,
    lda: i64,
    beta: f64,
    c: *mut f64,
    ldc: i64,
) {
    let (n, k, lda, ldc) = (n as usize, k as usize, lda as usize, ldc as usize);
    // SAFETY: the caller describes a readable operand and a writable triangle.
    unsafe { dense::syrk_raw(uplo, op, n, k, alpha, a, lda, beta, c, ldc) };
}

/// The other operation.
#[inline(always)]
pub(crate) fn flipped(op: Op) -> Op {
    match op {
        Op::NoTrans => Op::Trans,
        Op::Trans => Op::NoTrans,
    }
}

/// The other triangle.
#[inline(always)]
pub(crate) fn mirrored(uplo: Uplo) -> Uplo {
    match uplo {
        Uplo::Upper => Uplo::Lower,
        Uplo::Lower => Uplo::Upper,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const MODES: [Mode; 3] = [Mode::Plain, Mode::Compensated, Mode::Reproducible];

    /// `values` at the increment `inc` in a buffer of NaN, as the BLAS stores a vector.
    fn stored(values: &[f64], inc: isize) -> Vec<f64> {
        let step = inc.unsigned_abs().max(1);
        let mut data = vec![f64::NAN; (values.len() - 1) * step + 1];
        for (i, &value) in values.iter().enumerate() {
            let at = if inc < 0 {
                (values.len() - 1 - i) * step
            } else {
                i * step
            };
            data[at] = value;
        }
        data
    }

    #[test]
    fn each_mode_reads_a_vector_at_its_increment() {
        let x = [3.0, -1.0, 4.0, 1.0, -5.0, 9.0, 2.0, -6.0, 5.0, 3.0, 5.0];
        let y = [2.0, 7.0, -1.0, 8.0, 2.0, -8.0, 1.0, 8.0, 2.0, -8.0, 4.0];
        let n = x.len();
        let dot: f64 = x.iter().zip(&y).map(|(a, b)| a * b).sum();
        let sum: f64 = x.iter().sum();
        let asum: f64 = x.iter().map(|v| v.abs()).sum();
        let norm = x.iter().map(|v| v * v).sum::<f64>().sqrt();
        for mode in MODES {
            for incx in [1, 2, -1, -3] {
                let xs = stored(&x, incx);
                let x0 = first(xs.as_ptr(), n, incx);
                for incy in [1, 3, -1, -2] {
                    let ys = stored(&y, incy);
                    let y0 = first(ys.as_ptr(), n, incy);
                    // SAFETY: `stored` laid both vectors out at these increments.
                    let got = unsafe { dot_in(mode, n, x0, incx, y0, incy) };
                    assert_eq!(got, dot, "dot in {mode:?} at {incx} and {incy}");
                }
                // SAFETY: `stored` laid the vector out at this increment.
                unsafe {
                    assert_eq!(sum_in(mode, false, n, x0, incx), sum, "sum in {mode:?}");
                    assert_eq!(sum_in(mode, true, n, x0, incx), asum, "asum in {mode:?}");
                    let got = nrm2_in(mode, n, x0, incx);
                    assert!(
                        (got - norm).abs() <= 4.0 * f64::EPSILON * norm,
                        "nrm2 in {mode:?}"
                    );
                }
            }
        }
    }

    #[test]
    fn the_compensated_mode_survives_cancellation() {
        let x = [1e16, 1.0, -1e16, 3.0];
        let ones = [1.0; 4];
        // SAFETY: both slices hold four numbers.
        unsafe {
            let dot = dot_in(Mode::Compensated, 4, x.as_ptr(), 1, ones.as_ptr(), 1);
            assert_eq!(dot, 4.0);
            assert_eq!(sum_in(Mode::Compensated, false, 4, x.as_ptr(), 1), 4.0);
            let dot = dot_in(Mode::Reproducible, 4, x.as_ptr(), 1, ones.as_ptr(), 1);
            assert_eq!(dot, 4.0);
            assert_eq!(sum_in(Mode::Reproducible, false, 4, x.as_ptr(), 1), 4.0);
        }
    }

    #[test]
    fn the_reproducible_mode_ignores_the_order() {
        let x: Vec<f64> = (0..97)
            .map(|i| (f64::from(i) * 0.37).sin() * 10f64.powi(i % 13))
            .collect();
        let y: Vec<f64> = (0..97)
            .map(|i| (f64::from(i) * 0.91).cos() * 10f64.powi(i % 7))
            .collect();
        let n = x.len();
        // SAFETY: both vectors hold `n` numbers, read forwards and then backwards.
        unsafe {
            let forwards = dot_in(Mode::Reproducible, n, x.as_ptr(), 1, y.as_ptr(), 1);
            let (xl, yl) = (x.as_ptr().add(n - 1), y.as_ptr().add(n - 1));
            let backwards = dot_in(Mode::Reproducible, n, xl, -1, yl, -1);
            assert_eq!(forwards.to_bits(), backwards.to_bits());
            let forwards = sum_in(Mode::Reproducible, false, n, x.as_ptr(), 1);
            let backwards = sum_in(Mode::Reproducible, false, n, xl, -1);
            assert_eq!(forwards.to_bits(), backwards.to_bits());
        }
    }

    #[test]
    fn a_compensated_sum_keeps_an_infinity() {
        let x = [1.0, f64::INFINITY, 2.0];
        let ones = [1.0; 3];
        // SAFETY: both slices hold three numbers.
        unsafe {
            assert_eq!(
                sum_in(Mode::Compensated, false, 3, x.as_ptr(), 1),
                f64::INFINITY
            );
            let dot = dot_in(Mode::Compensated, 3, x.as_ptr(), 1, ones.as_ptr(), 1);
            assert_eq!(dot, f64::INFINITY);
        }
    }

    #[test]
    fn a_long_norm_at_an_increment_agrees_with_the_adjacent_one() {
        let x: Vec<f64> = (0..1000)
            .map(|i| (f64::from(i) * 0.123).sin() * 1e150)
            .collect();
        let xs = stored(&x, 3);
        // SAFETY: `stored` laid the vector out at the increment 3.
        let (adjacent, spread) = unsafe {
            (
                nrm2_in(Mode::Plain, x.len(), x.as_ptr(), 1),
                nrm2_in(Mode::Plain, x.len(), xs.as_ptr(), 3),
            )
        };
        assert!(adjacent.is_finite());
        assert!((adjacent - spread).abs() <= 1e-13 * adjacent);
        let one = [-2.0_f64];
        // SAFETY: one number, read five times.
        let repeated = unsafe { nrm2_in(Mode::Plain, 5, one.as_ptr(), 0) };
        assert!((repeated - 20f64.sqrt()).abs() <= 4.0 * f64::EPSILON * repeated);
    }

    /// `2^e` for an exponent in the normal range.
    fn pow2(e: i32) -> f64 {
        f64::from_bits(((1023 + e) as u64) << 52)
    }

    /// Whether `got` is a number within `units` times the relative spacing of `want`. The
    /// tolerance scales with the exact value, so an infinite result fails.
    fn close(got: f64, want: f64, units: f64) -> bool {
        got.is_finite() && (got - want).abs() <= units * f64::EPSILON * want
    }

    #[test]
    fn rounded_products_and_lost_ones_tell_the_modes_apart() {
        // Each of the products `(1 + e) * (1 - e)`, `(1 - e) * (1 + e)` and `-1 * 2`
        // rounds to a whole number, so rounded products add up to 0 in every order. The
        // exact sum is `-2 e^2`.
        let e = pow2(-30);
        let (x, y) = ([1.0 + e, 1.0 - e, -1.0], [1.0 - e, 1.0 + e, 2.0]);
        // Lanes at the distances 1, 2 and 4 and a single running sum each add a one to a
        // number of magnitude `2^60` first and lose it. The exact sum is 4.
        let big = pow2(60);
        let sum = [big, 1.0, 1.0, -big, 1.0, big, -big, 1.0];
        // The same places with magnitudes: the exact sum is `2^55 + 8`, and the same
        // orders give `2^55`.
        let big = pow2(53);
        let asum = [-big, 5.0, -1.0, big, 1.0, -big, big, -1.0];
        for inc in [1_isize, 2, -1, -3] {
            let (xs, ys) = (stored(&x, inc), stored(&y, inc));
            let (x0, y0) = (first(xs.as_ptr(), 3, inc), first(ys.as_ptr(), 3, inc));
            let (ss, ms) = (stored(&sum, inc), stored(&asum, inc));
            let (s0, m0) = (first(ss.as_ptr(), 8, inc), first(ms.as_ptr(), 8, inc));
            // SAFETY: `stored` laid the four vectors out at this increment.
            unsafe {
                let plain = dot_in(Mode::Plain, 3, x0, inc, y0, inc);
                assert_eq!(plain.to_bits(), 0.0_f64.to_bits(), "plain dot at {inc}");
                let plain = sum_in(Mode::Plain, false, 8, s0, inc);
                assert_ne!(plain, 4.0, "plain sum at {inc}");
                let plain = sum_in(Mode::Plain, true, 8, m0, inc);
                assert_ne!(plain, pow2(55) + 8.0, "plain asum at {inc}");
                for mode in [Mode::Compensated, Mode::Reproducible] {
                    let dot = dot_in(mode, 3, x0, inc, y0, inc);
                    assert_eq!(dot, -pow2(-59), "dot in {mode:?} at {inc}");
                    let sum = sum_in(mode, false, 8, s0, inc);
                    assert_eq!(sum, 4.0, "sum in {mode:?} at {inc}");
                    let asum = sum_in(mode, true, 8, m0, inc);
                    assert_eq!(asum, pow2(55) + 8.0, "asum in {mode:?} at {inc}");
                }
            }
        }
    }

    #[test]
    fn a_norm_at_an_increment_is_a_number_close_to_the_exact_one() {
        // The squares are whole numbers, so their sum is exact in every order.
        let x: Vec<f64> = (0..1000).map(|i| f64::from(i % 15) - 7.0).collect();
        let want = x.iter().map(|v| v * v).sum::<f64>().sqrt();
        for mode in MODES {
            for inc in [1_isize, 3, -1, -2] {
                let xs = stored(&x, inc);
                // SAFETY: `stored` laid the vector out at this increment.
                let got = unsafe { nrm2_in(mode, x.len(), first(xs.as_ptr(), x.len(), inc), inc) };
                assert!(close(got, want, 2.0), "nrm2 in {mode:?} at {inc}: {got}");
            }
            let one = [-2.0_f64];
            // SAFETY: one number, read for each element.
            let (five, many) = unsafe {
                (
                    nrm2_in(mode, 5, one.as_ptr(), 0),
                    nrm2_in(mode, 300, one.as_ptr(), 0),
                )
            };
            assert!(
                close(five, 20f64.sqrt(), 2.0),
                "nrm2 in {mode:?} at 0: {five}"
            );
            assert!(
                close(many, 1200f64.sqrt(), 2.0),
                "nrm2 in {mode:?} at 0: {many}"
            );
        }
    }

    #[test]
    fn a_norm_carries_a_nan_past_an_infinity_in_each_mode() {
        let n = 600;
        for mode in MODES {
            for inc in [1_isize, 2, -1, -3] {
                // An infinity and a NaN in different runs of 256 numbers, in both orders.
                for (infinite, nan) in [(3, n - 2), (n - 2, 3)] {
                    let mut x = vec![1.5_f64; n];
                    x[infinite] = f64::NEG_INFINITY;
                    let xs = stored(&x, inc);
                    // SAFETY: `stored` laid the vector out at this increment.
                    let got = unsafe { nrm2_in(mode, n, first(xs.as_ptr(), n, inc), inc) };
                    assert_eq!(got, f64::INFINITY, "in {mode:?} at {inc}");
                    x[nan] = f64::NAN;
                    let xs = stored(&x, inc);
                    // SAFETY: as above.
                    let got = unsafe { nrm2_in(mode, n, first(xs.as_ptr(), n, inc), inc) };
                    assert!(got.is_nan(), "in {mode:?} at {inc}: {got}");
                }
            }
        }
    }

    #[test]
    fn each_mode_has_its_name() {
        let names: Vec<&str> = MODES.iter().map(|mode| mode.name()).collect();
        assert_eq!(names, ["plain", "comp", "repro"]);
    }
}
