// MIT License
// Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>

//! The C interface: scalars by value, and an argument for the storage order.
//!
//! `cblas_NAME` takes 32-bit integers, and `cblas_NAME64_` and `cblas_NAME_64` take
//! 64-bit integers. The enumerations are C `int` in each. The position that an argument
//! error names counts the arguments of the C routine from 1.
//!
//! A row-major matrix is the column-major matrix of its transpose, so a row-major call
//! runs the same kernels on the transposed problem and copies nothing.

use core::ffi::c_int;

use rgsafemath_core::dense::{Op, Uplo};

use crate::kernels::{self, flipped, mirrored};
use crate::{Int, Routine, report_c};

/// `CblasRowMajor`.
pub const ROW_MAJOR: c_int = 101;
/// `CblasColMajor`.
pub const COL_MAJOR: c_int = 102;
/// `CblasNoTrans`.
pub const NO_TRANS: c_int = 111;
/// `CblasTrans`.
pub const TRANS: c_int = 112;
/// `CblasConjTrans`, which for real matrices is `CblasTrans`.
pub const CONJ_TRANS: c_int = 113;
/// `CblasUpper`.
pub const UPPER: c_int = 121;
/// `CblasLower`.
pub const LOWER: c_int = 122;

/// `cblas_dgemv`, whose row count and column count change places in a row-major call.
const DGEMV: Routine = Routine {
    name: c"cblas_dgemv",
    fortran: c"DGEMV",
    sizes: &[(3, 4)],
    operations: &[],
};

/// `cblas_dgemm`, whose counts, leading dimensions of `A` and `B`, and operations change
/// places in a row-major call.
const DGEMM: Routine = Routine {
    name: c"cblas_dgemm",
    fortran: c"DGEMM",
    sizes: &[(4, 5), (9, 11)],
    operations: &[(2, 3)],
};

/// `cblas_dsyrk`, whose arguments keep their places in a row-major call.
const DSYRK: Routine = Routine {
    name: c"cblas_dsyrk",
    fortran: c"DSYRK",
    sizes: &[],
    operations: &[],
};

/// The operation that a `CBLAS_TRANSPOSE` value names, and whether it names one.
#[inline(always)]
fn operation(trans: c_int) -> (Op, bool) {
    match trans {
        NO_TRANS => (Op::NoTrans, true),
        TRANS | CONJ_TRANS => (Op::Trans, true),
        _ => (Op::NoTrans, false),
    }
}

/// `cblas_dgemv` with integers of the type `I`.
///
/// # Safety
///
/// The contract of the CBLAS routine.
unsafe fn dgemv<I: Int>(
    order: c_int,
    trans: c_int,
    m: I,
    n: I,
    alpha: f64,
    a: *const f64,
    lda: I,
    x: *const f64,
    incx: I,
    beta: f64,
    y: *mut f64,
    incy: I,
) {
    let (m, n, lda, incx, incy) = (m.wide(), n.wide(), lda.wide(), incx.wide(), incy.wide());
    let (op, known) = operation(trans);
    let by_rows = order == ROW_MAJOR;
    // Numbers along the leading dimension of the stored matrix.
    let lead = if by_rows { n } else { m };
    // The reference routine hands a row-major call to the Fortran routine with `m` and
    // `n` exchanged, which then tests the column count first.
    let position: c_int = if !by_rows && order != COL_MAJOR {
        1
    } else if !known {
        2
    } else if by_rows && n < 0 {
        4
    } else if m < 0 {
        3
    } else if n < 0 {
        4
    } else if lda < lead.max(1) {
        7
    } else if incx == 0 {
        9
    } else if incy == 0 {
        12
    } else {
        0
    };
    if position != 0 {
        report_c(&DGEMV, position, by_rows, I::WIDE);
        return;
    }
    // SAFETY: the arguments passed the checks, and the caller upholds the contract of
    // the routine. The row-major matrix is the column-major `n` by `m` matrix of the
    // transpose.
    unsafe {
        if by_rows {
            kernels::dgemv(flipped(op), n, m, alpha, a, lda, x, incx, beta, y, incy);
        } else {
            kernels::dgemv(op, m, n, alpha, a, lda, x, incx, beta, y, incy);
        }
    }
}

/// `cblas_dgemm` with integers of the type `I`.
///
/// # Safety
///
/// The contract of the CBLAS routine.
unsafe fn dgemm<I: Int>(
    order: c_int,
    transa: c_int,
    transb: c_int,
    m: I,
    n: I,
    k: I,
    alpha: f64,
    a: *const f64,
    lda: I,
    b: *const f64,
    ldb: I,
    beta: f64,
    c: *mut f64,
    ldc: I,
) {
    let (m, n, k) = (m.wide(), n.wide(), k.wide());
    let (lda, ldb, ldc) = (lda.wide(), ldb.wide(), ldc.wide());
    let ((op_a, known_a), (op_b, known_b)) = (operation(transa), operation(transb));
    let by_rows = order == ROW_MAJOR;
    let plain_a = matches!(op_a, Op::NoTrans);
    let plain_b = matches!(op_b, Op::NoTrans);
    // Numbers along the leading dimension of each stored matrix: its rows in
    // column-major order and its columns in row-major order.
    let (lead_a, lead_b, lead_c) = if by_rows {
        (if plain_a { k } else { m }, if plain_b { n } else { k }, n)
    } else {
        (if plain_a { m } else { k }, if plain_b { k } else { n }, m)
    };
    // The reference routine hands a row-major call to the Fortran routine with `m` and
    // `n` exchanged and with `B` in the place of `A`, which then tests the column count
    // and the leading dimension of `B` first.
    let position: c_int = if !by_rows && order != COL_MAJOR {
        1
    } else if !known_a {
        2
    } else if !known_b {
        3
    } else if by_rows && n < 0 {
        5
    } else if m < 0 {
        4
    } else if n < 0 {
        5
    } else if k < 0 {
        6
    } else if by_rows && ldb < lead_b.max(1) {
        11
    } else if lda < lead_a.max(1) {
        9
    } else if ldb < lead_b.max(1) {
        11
    } else if ldc < lead_c.max(1) {
        14
    } else {
        0
    };
    if position != 0 {
        report_c(&DGEMM, position, by_rows, I::WIDE);
        return;
    }
    // SAFETY: the arguments passed the checks, and the caller upholds the contract of
    // the routine. In row-major order the transposes of the three matrices are stored,
    // and the transpose of `op(A) * op(B)` is the product of the transposes in the other
    // order.
    unsafe {
        if by_rows {
            kernels::dgemm(op_b, op_a, n, m, k, alpha, b, ldb, a, lda, beta, c, ldc);
        } else {
            kernels::dgemm(op_a, op_b, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc);
        }
    }
}

/// `cblas_dsyrk` with integers of the type `I`.
///
/// # Safety
///
/// The contract of the CBLAS routine.
unsafe fn dsyrk<I: Int>(
    order: c_int,
    uplo: c_int,
    trans: c_int,
    n: I,
    k: I,
    alpha: f64,
    a: *const f64,
    lda: I,
    beta: f64,
    c: *mut f64,
    ldc: I,
) {
    let (n, k, lda, ldc) = (n.wide(), k.wide(), lda.wide(), ldc.wide());
    let (op, known) = operation(trans);
    let triangle = match uplo {
        UPPER => Some(Uplo::Upper),
        LOWER => Some(Uplo::Lower),
        _ => None,
    };
    let by_rows = order == ROW_MAJOR;
    // Numbers along the leading dimension of the stored `A`.
    let lead_a = if matches!(op, Op::NoTrans) != by_rows {
        n
    } else {
        k
    };
    let position: c_int = if !by_rows && order != COL_MAJOR {
        1
    } else if triangle.is_none() {
        2
    } else if !known {
        3
    } else if n < 0 {
        4
    } else if k < 0 {
        5
    } else if lda < lead_a.max(1) {
        8
    } else if ldc < n.max(1) {
        11
    } else {
        0
    };
    let Some(triangle) = triangle.filter(|_| position == 0) else {
        report_c(&DSYRK, position, by_rows, I::WIDE);
        return;
    };
    // SAFETY: the arguments passed the checks, and the caller upholds the contract of
    // the routine. In row-major order the transpose of `A` is stored, and the upper
    // triangle of the symmetric `C` lies where column-major order keeps the lower one.
    unsafe {
        if by_rows {
            kernels::dsyrk(
                mirrored(triangle),
                flipped(op),
                n,
                k,
                alpha,
                a,
                lda,
                beta,
                c,
                ldc,
            );
        } else {
            kernels::dsyrk(triangle, op, n, k, alpha, a, lda, beta, c, ldc);
        }
    }
}

/// The nine routines under the names of one interface.
macro_rules! interface {
    (
        $int:ty, $ddot:ident, $dnrm2:ident, $dasum:ident, $dsum:ident, $daxpy:ident,
        $dscal:ident, $dgemv:ident, $dgemm:ident, $dsyrk:ident
    ) => {
        /// The dot product of two vectors.
        #[unsafe(no_mangle)]
        pub unsafe extern "C" fn $ddot(
            n: $int,
            x: *const f64,
            incx: $int,
            y: *const f64,
            incy: $int,
        ) -> f64 {
            // SAFETY: the caller upholds the contract of the CBLAS routine.
            unsafe { kernels::ddot(n.wide(), x, incx.wide(), y, incy.wide()) }
        }

        /// The Euclidean norm of a vector.
        #[unsafe(no_mangle)]
        pub unsafe extern "C" fn $dnrm2(n: $int, x: *const f64, incx: $int) -> f64 {
            // SAFETY: the caller upholds the contract of the CBLAS routine.
            unsafe { kernels::dnrm2(n.wide(), x, incx.wide()) }
        }

        /// The sum of the magnitudes of a vector.
        #[unsafe(no_mangle)]
        pub unsafe extern "C" fn $dasum(n: $int, x: *const f64, incx: $int) -> f64 {
            // SAFETY: the caller upholds the contract of the CBLAS routine.
            unsafe { kernels::dsum(true, n.wide(), x, incx.wide()) }
        }

        /// The sum of a vector. An extension that OpenBLAS also has.
        #[unsafe(no_mangle)]
        pub unsafe extern "C" fn $dsum(n: $int, x: *const f64, incx: $int) -> f64 {
            // SAFETY: the caller upholds the contract of the CBLAS routine.
            unsafe { kernels::dsum(false, n.wide(), x, incx.wide()) }
        }

        /// `y <- alpha * x + y`.
        #[unsafe(no_mangle)]
        pub unsafe extern "C" fn $daxpy(
            n: $int,
            alpha: f64,
            x: *const f64,
            incx: $int,
            y: *mut f64,
            incy: $int,
        ) {
            // SAFETY: the caller upholds the contract of the CBLAS routine.
            unsafe { kernels::daxpy(n.wide(), alpha, x, incx.wide(), y, incy.wide()) }
        }

        /// `x <- alpha * x`.
        #[unsafe(no_mangle)]
        pub unsafe extern "C" fn $dscal(n: $int, alpha: f64, x: *mut f64, incx: $int) {
            // SAFETY: the caller upholds the contract of the CBLAS routine.
            unsafe { kernels::dscal(n.wide(), alpha, x, incx.wide()) }
        }

        /// `y <- alpha * op(A) * x + beta * y`.
        #[unsafe(no_mangle)]
        pub unsafe extern "C" fn $dgemv(
            order: c_int,
            trans: c_int,
            m: $int,
            n: $int,
            alpha: f64,
            a: *const f64,
            lda: $int,
            x: *const f64,
            incx: $int,
            beta: f64,
            y: *mut f64,
            incy: $int,
        ) {
            // SAFETY: the caller upholds the contract of the CBLAS routine.
            unsafe { dgemv::<$int>(order, trans, m, n, alpha, a, lda, x, incx, beta, y, incy) }
        }

        /// `C <- alpha * op(A) * op(B) + beta * C`.
        #[unsafe(no_mangle)]
        pub unsafe extern "C" fn $dgemm(
            order: c_int,
            transa: c_int,
            transb: c_int,
            m: $int,
            n: $int,
            k: $int,
            alpha: f64,
            a: *const f64,
            lda: $int,
            b: *const f64,
            ldb: $int,
            beta: f64,
            c: *mut f64,
            ldc: $int,
        ) {
            // SAFETY: the caller upholds the contract of the CBLAS routine.
            unsafe {
                dgemm::<$int>(
                    order, transa, transb, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc,
                )
            }
        }

        /// `C <- alpha * op(A) * op(A)^T + beta * C` on one triangle.
        #[unsafe(no_mangle)]
        pub unsafe extern "C" fn $dsyrk(
            order: c_int,
            uplo: c_int,
            trans: c_int,
            n: $int,
            k: $int,
            alpha: f64,
            a: *const f64,
            lda: $int,
            beta: f64,
            c: *mut f64,
            ldc: $int,
        ) {
            // SAFETY: the caller upholds the contract of the CBLAS routine.
            unsafe { dsyrk::<$int>(order, uplo, trans, n, k, alpha, a, lda, beta, c, ldc) }
        }
    };
}

interface!(
    i32,
    cblas_ddot,
    cblas_dnrm2,
    cblas_dasum,
    cblas_dsum,
    cblas_daxpy,
    cblas_dscal,
    cblas_dgemv,
    cblas_dgemm,
    cblas_dsyrk
);
interface!(
    i64,
    cblas_ddot64_,
    cblas_dnrm264_,
    cblas_dasum64_,
    cblas_dsum64_,
    cblas_daxpy64_,
    cblas_dscal64_,
    cblas_dgemv64_,
    cblas_dgemm64_,
    cblas_dsyrk64_
);
interface!(
    i64,
    cblas_ddot_64,
    cblas_dnrm2_64,
    cblas_dasum_64,
    cblas_dsum_64,
    cblas_daxpy_64,
    cblas_dscal_64,
    cblas_dgemv_64,
    cblas_dgemm_64,
    cblas_dsyrk_64
);
