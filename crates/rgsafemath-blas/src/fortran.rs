// MIT License
// Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>

//! The Fortran interface: every argument by reference.
//!
//! `NAME_` takes 32-bit integers and `NAME_64_` takes 64-bit integers. The argument
//! checks and their numbers are those of the reference BLAS.

use core::ffi::{c_char, c_int};

use rgsafemath_core::dense::{Op, Uplo};

use crate::{Int, kernels, report_fortran};

/// The first character of a `CHARACTER` argument in upper case.
///
/// # Safety
///
/// `arg` is readable.
#[inline(always)]
unsafe fn flag(arg: *const c_char) -> u8 {
    // SAFETY: the caller makes the character readable.
    unsafe { *arg.cast::<u8>() }.to_ascii_uppercase()
}

/// The operation that a `TRANS` argument names, and whether it names one.
///
/// # Safety
///
/// `arg` is readable.
#[inline(always)]
unsafe fn operation(arg: *const c_char) -> (Op, bool) {
    // SAFETY: the caller makes the character readable.
    match unsafe { flag(arg) } {
        b'N' => (Op::NoTrans, true),
        b'T' | b'C' => (Op::Trans, true),
        _ => (Op::NoTrans, false),
    }
}

/// `DGEMV` with integers of the type `I`.
///
/// # Safety
///
/// The contract of the BLAS routine.
unsafe fn dgemv<I: Int>(
    trans: *const c_char,
    m: *const I,
    n: *const I,
    alpha: *const f64,
    a: *const f64,
    lda: *const I,
    x: *const f64,
    incx: *const I,
    beta: *const f64,
    y: *mut f64,
    incy: *const I,
) {
    // SAFETY: the caller makes every scalar argument readable.
    let ((op, known), m, n, lda, incx, incy) = unsafe {
        (
            operation(trans),
            (*m).wide(),
            (*n).wide(),
            (*lda).wide(),
            (*incx).wide(),
            (*incy).wide(),
        )
    };
    let info: c_int = if !known {
        1
    } else if m < 0 {
        2
    } else if n < 0 {
        3
    } else if lda < m.max(1) {
        6
    } else if incx == 0 {
        8
    } else if incy == 0 {
        11
    } else {
        0
    };
    if info != 0 {
        report_fortran(c"DGEMV", info, I::WIDE);
        return;
    }
    // SAFETY: the arguments passed the checks of the reference routine, and the caller
    // upholds its contract.
    unsafe { kernels::dgemv(op, m, n, *alpha, a, lda, x, incx, *beta, y, incy) };
}

/// `DGEMM` with integers of the type `I`.
///
/// # Safety
///
/// The contract of the BLAS routine.
unsafe fn dgemm<I: Int>(
    transa: *const c_char,
    transb: *const c_char,
    m: *const I,
    n: *const I,
    k: *const I,
    alpha: *const f64,
    a: *const f64,
    lda: *const I,
    b: *const f64,
    ldb: *const I,
    beta: *const f64,
    c: *mut f64,
    ldc: *const I,
) {
    // SAFETY: the caller makes every scalar argument readable.
    let ((op_a, known_a), (op_b, known_b), m, n, k, lda, ldb, ldc) = unsafe {
        (
            operation(transa),
            operation(transb),
            (*m).wide(),
            (*n).wide(),
            (*k).wide(),
            (*lda).wide(),
            (*ldb).wide(),
            (*ldc).wide(),
        )
    };
    let rows_a = if matches!(op_a, Op::NoTrans) { m } else { k };
    let rows_b = if matches!(op_b, Op::NoTrans) { k } else { n };
    let info: c_int = if !known_a {
        1
    } else if !known_b {
        2
    } else if m < 0 {
        3
    } else if n < 0 {
        4
    } else if k < 0 {
        5
    } else if lda < rows_a.max(1) {
        8
    } else if ldb < rows_b.max(1) {
        10
    } else if ldc < m.max(1) {
        13
    } else {
        0
    };
    if info != 0 {
        report_fortran(c"DGEMM", info, I::WIDE);
        return;
    }
    // SAFETY: the arguments passed the checks of the reference routine, and the caller
    // upholds its contract.
    unsafe { kernels::dgemm(op_a, op_b, m, n, k, *alpha, a, lda, b, ldb, *beta, c, ldc) };
}

/// `DSYRK` with integers of the type `I`.
///
/// # Safety
///
/// The contract of the BLAS routine.
unsafe fn dsyrk<I: Int>(
    uplo: *const c_char,
    trans: *const c_char,
    n: *const I,
    k: *const I,
    alpha: *const f64,
    a: *const f64,
    lda: *const I,
    beta: *const f64,
    c: *mut f64,
    ldc: *const I,
) {
    // SAFETY: the caller makes every scalar argument readable.
    let (side, (op, known), n, k, lda, ldc) = unsafe {
        (
            flag(uplo),
            operation(trans),
            (*n).wide(),
            (*k).wide(),
            (*lda).wide(),
            (*ldc).wide(),
        )
    };
    let triangle = match side {
        b'U' => Some(Uplo::Upper),
        b'L' => Some(Uplo::Lower),
        _ => None,
    };
    let rows_a = if matches!(op, Op::NoTrans) { n } else { k };
    let info: c_int = if triangle.is_none() {
        1
    } else if !known {
        2
    } else if n < 0 {
        3
    } else if k < 0 {
        4
    } else if lda < rows_a.max(1) {
        7
    } else if ldc < n.max(1) {
        10
    } else {
        0
    };
    let Some(triangle) = triangle.filter(|_| info == 0) else {
        report_fortran(c"DSYRK", info, I::WIDE);
        return;
    };
    // SAFETY: the arguments passed the checks of the reference routine, and the caller
    // upholds its contract.
    unsafe { kernels::dsyrk(triangle, op, n, k, *alpha, a, lda, *beta, c, ldc) };
}

/// The nine routines under the names of one interface.
macro_rules! interface {
    (
        $int:ty, $ddot:ident, $dnrm2:ident, $dasum:ident, $dsum:ident, $daxpy:ident,
        $dscal:ident, $dgemv:ident, $dgemm:ident, $dsyrk:ident
    ) => {
        /// `DDOT`: the dot product of two vectors.
        #[unsafe(no_mangle)]
        pub unsafe extern "C" fn $ddot(
            n: *const $int,
            x: *const f64,
            incx: *const $int,
            y: *const f64,
            incy: *const $int,
        ) -> f64 {
            // SAFETY: the caller upholds the contract of the BLAS routine.
            unsafe { kernels::ddot((*n).wide(), x, (*incx).wide(), y, (*incy).wide()) }
        }

        /// `DNRM2`: the Euclidean norm of a vector.
        #[unsafe(no_mangle)]
        pub unsafe extern "C" fn $dnrm2(n: *const $int, x: *const f64, incx: *const $int) -> f64 {
            // SAFETY: the caller upholds the contract of the BLAS routine.
            unsafe { kernels::dnrm2((*n).wide(), x, (*incx).wide()) }
        }

        /// `DASUM`: the sum of the magnitudes of a vector.
        #[unsafe(no_mangle)]
        pub unsafe extern "C" fn $dasum(n: *const $int, x: *const f64, incx: *const $int) -> f64 {
            // SAFETY: the caller upholds the contract of the BLAS routine.
            unsafe { kernels::dsum(true, (*n).wide(), x, (*incx).wide()) }
        }

        /// `DSUM`: the sum of a vector. An extension that OpenBLAS also has.
        #[unsafe(no_mangle)]
        pub unsafe extern "C" fn $dsum(n: *const $int, x: *const f64, incx: *const $int) -> f64 {
            // SAFETY: the caller upholds the contract of the BLAS routine.
            unsafe { kernels::dsum(false, (*n).wide(), x, (*incx).wide()) }
        }

        /// `DAXPY`: `y <- alpha * x + y`.
        #[unsafe(no_mangle)]
        pub unsafe extern "C" fn $daxpy(
            n: *const $int,
            alpha: *const f64,
            x: *const f64,
            incx: *const $int,
            y: *mut f64,
            incy: *const $int,
        ) {
            // SAFETY: the caller upholds the contract of the BLAS routine.
            unsafe { kernels::daxpy((*n).wide(), *alpha, x, (*incx).wide(), y, (*incy).wide()) }
        }

        /// `DSCAL`: `x <- alpha * x`.
        #[unsafe(no_mangle)]
        pub unsafe extern "C" fn $dscal(
            n: *const $int,
            alpha: *const f64,
            x: *mut f64,
            incx: *const $int,
        ) {
            // SAFETY: the caller upholds the contract of the BLAS routine.
            unsafe { kernels::dscal((*n).wide(), *alpha, x, (*incx).wide()) }
        }

        /// `DGEMV`: `y <- alpha * op(A) * x + beta * y`.
        #[unsafe(no_mangle)]
        pub unsafe extern "C" fn $dgemv(
            trans: *const c_char,
            m: *const $int,
            n: *const $int,
            alpha: *const f64,
            a: *const f64,
            lda: *const $int,
            x: *const f64,
            incx: *const $int,
            beta: *const f64,
            y: *mut f64,
            incy: *const $int,
        ) {
            // SAFETY: the caller upholds the contract of the BLAS routine.
            unsafe { dgemv::<$int>(trans, m, n, alpha, a, lda, x, incx, beta, y, incy) }
        }

        /// `DGEMM`: `C <- alpha * op(A) * op(B) + beta * C`.
        #[unsafe(no_mangle)]
        pub unsafe extern "C" fn $dgemm(
            transa: *const c_char,
            transb: *const c_char,
            m: *const $int,
            n: *const $int,
            k: *const $int,
            alpha: *const f64,
            a: *const f64,
            lda: *const $int,
            b: *const f64,
            ldb: *const $int,
            beta: *const f64,
            c: *mut f64,
            ldc: *const $int,
        ) {
            // SAFETY: the caller upholds the contract of the BLAS routine.
            unsafe { dgemm::<$int>(transa, transb, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc) }
        }

        /// `DSYRK`: `C <- alpha * op(A) * op(A)^T + beta * C` on one triangle.
        #[unsafe(no_mangle)]
        pub unsafe extern "C" fn $dsyrk(
            uplo: *const c_char,
            trans: *const c_char,
            n: *const $int,
            k: *const $int,
            alpha: *const f64,
            a: *const f64,
            lda: *const $int,
            beta: *const f64,
            c: *mut f64,
            ldc: *const $int,
        ) {
            // SAFETY: the caller upholds the contract of the BLAS routine.
            unsafe { dsyrk::<$int>(uplo, trans, n, k, alpha, a, lda, beta, c, ldc) }
        }
    };
}

interface!(
    i32, ddot_, dnrm2_, dasum_, dsum_, daxpy_, dscal_, dgemv_, dgemm_, dsyrk_
);
interface!(
    i64, ddot_64_, dnrm2_64_, dasum_64_, dsum_64_, daxpy_64_, dscal_64_, dgemv_64_, dgemm_64_,
    dsyrk_64_
);
