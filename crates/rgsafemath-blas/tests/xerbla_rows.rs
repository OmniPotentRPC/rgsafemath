// MIT License
// Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>

//! Row-major calls of the C routines report as the reference C interface does.
//!
//! This program defines `cblas_xerbla`, `cblas_xerbla_64` and `RowMajorStrg`, as a program
//! does that replaces the error routine of the reference CBLAS. A row-major call of the
//! reference runs its Fortran routine on the transposed problem, so that routine tests
//! the exchanged arguments in its own order, and the error routine exchanges the number
//! back when `RowMajorStrg` is set. The library therefore sends the number of the partner
//! argument, and with two wrong arguments it names the one that the Fortran routine meets
//! first.
//!
//! One number differs from the reference by design: a row-major `cblas_dsyrk` with a
//! wrong `Uplo` reports 2, the position of that argument.
//!
//! One test holds every call, because the reports pass through variables of the program.

use core::ffi::{CStr, c_char, c_int};
use core::sync::atomic::{AtomicI32, Ordering};
use std::sync::{Mutex, PoisonError};

use rgsafemath_blas::cblas;

/// One call of an error routine: the routine, the name and the position that it received,
/// `RowMajorStrg` during the call, and the length of the format.
type Report = (&'static str, String, i64, c_int, usize);

static SEEN: Mutex<Vec<Report>> = Mutex::new(Vec::new());

/// Keeps one report.
///
/// # Safety
///
/// `routine` and `form` are C strings.
unsafe fn record(
    error_routine: &'static str,
    position: i64,
    routine: *const c_char,
    form: *const c_char,
) {
    // SAFETY: the caller passes two C strings.
    let (name, form) = unsafe { (CStr::from_ptr(routine), CStr::from_ptr(form)) };
    SEEN.lock().unwrap_or_else(PoisonError::into_inner).push((
        error_routine,
        name.to_string_lossy().into_owned(),
        position,
        RowMajorStrg.load(Ordering::Relaxed),
        form.to_bytes().len(),
    ));
}

/// The reports since the last call.
fn taken() -> Vec<Report> {
    std::mem::take(&mut *SEEN.lock().unwrap_or_else(PoisonError::into_inner))
}

/// One report of a row-major call to `error_routine`, with an empty format.
fn by_rows(error_routine: &'static str, name: &str, position: i64) -> Vec<Report> {
    vec![(error_routine, name.to_owned(), position, 1, 0)]
}

/// The variable of the reference CBLAS that tells `cblas_xerbla` the storage order.
#[unsafe(no_mangle)]
#[allow(non_upper_case_globals)]
static RowMajorStrg: AtomicI32 = AtomicI32::new(0);

/// The error routine of the C interface. The routine of the reference takes arguments
/// for its format after these three, and the library passes none.
#[unsafe(no_mangle)]
unsafe extern "C" fn cblas_xerbla(position: c_int, routine: *const c_char, form: *const c_char) {
    // SAFETY: the library passes two C strings.
    unsafe { record("cblas_xerbla", i64::from(position), routine, form) };
}

/// The error routine of the C interface with 64-bit integers.
#[unsafe(no_mangle)]
unsafe extern "C" fn cblas_xerbla_64(position: i64, routine: *const c_char, form: *const c_char) {
    // SAFETY: the library passes two C strings.
    unsafe { record("cblas_xerbla_64", position, routine, form) };
}

#[test]
fn a_row_major_call_reports_as_the_reference_does() {
    let a = [1.0_f64; 16];
    let mut out = [0.0_f64; 16];
    let (ap, cp) = (a.as_ptr(), out.as_mut_ptr());
    let (rows, cols) = (cblas::ROW_MAJOR, cblas::COL_MAJOR);
    let (keep, flip, upper) = (cblas::NO_TRANS, cblas::TRANS, cblas::UPPER);
    let (one, two, minus) = (1_i64, 2_i64, -1_i64);
    let (narrow, wide) = ("cblas_xerbla", "cblas_xerbla_64");

    // SAFETY: each call below has one or more wrong arguments, and the routine returns at
    // the first of them before it reads or writes a vector or a matrix.
    unsafe {
        // The triangle keeps its position, where the routine of the reference names 3.
        cblas::cblas_dsyrk(rows, 0, keep, 1, 1, 1.0, ap, 1, 0.0, cp, 1);
        assert_eq!(taken(), by_rows(narrow, "cblas_dsyrk", 2));
        // The other arguments of the update keep their positions as well.
        cblas::cblas_dsyrk(rows, upper, 0, 1, 1, 1.0, ap, 1, 0.0, cp, 1);
        assert_eq!(taken(), by_rows(narrow, "cblas_dsyrk", 3));
        cblas::cblas_dsyrk(rows, upper, keep, -1, 1, 1.0, ap, 1, 0.0, cp, 1);
        assert_eq!(taken(), by_rows(narrow, "cblas_dsyrk", 4));
        cblas::cblas_dsyrk(rows, upper, keep, 1, -1, 1.0, ap, 1, 0.0, cp, 1);
        assert_eq!(taken(), by_rows(narrow, "cblas_dsyrk", 5));
        // A row-major `A` without a transpose has `k` numbers in a row, and with one it
        // has `n`.
        cblas::cblas_dsyrk(rows, upper, keep, 1, 2, 1.0, ap, 1, 0.0, cp, 1);
        assert_eq!(taken(), by_rows(narrow, "cblas_dsyrk", 8));
        cblas::cblas_dsyrk(rows, upper, flip, 2, 1, 1.0, ap, 1, 0.0, cp, 2);
        assert_eq!(taken(), by_rows(narrow, "cblas_dsyrk", 8));

        // Both leading dimensions of the operands of a product are too small. The Fortran
        // routine of a row-major call has `B` in the place of `A` and meets its leading
        // dimension first, the argument 11 of the C routine, whose partner is 9.
        cblas::cblas_dgemm(rows, keep, keep, 2, 2, 2, 1.0, ap, 1, ap, 1, 0.0, cp, 2);
        assert_eq!(taken(), by_rows(narrow, "cblas_dgemm", 9));
        // The same call in column-major order names `A`, whose position stays.
        cblas::cblas_dgemm(cols, keep, keep, 2, 2, 2, 1.0, ap, 1, ap, 1, 0.0, cp, 2);
        assert_eq!(taken(), [(narrow, "cblas_dgemm".to_owned(), 9, 0, 0)]);
        // All three leading dimensions are too small: `B` is still first.
        cblas::cblas_dgemm(rows, keep, keep, 2, 2, 2, 1.0, ap, 1, ap, 1, 0.0, cp, 1);
        assert_eq!(taken(), by_rows(narrow, "cblas_dgemm", 9));
        // A row-major `A` under a transpose has `m` numbers in a row.
        cblas::cblas_dgemm(rows, flip, keep, 2, 1, 3, 1.0, ap, 1, ap, 1, 0.0, cp, 1);
        assert_eq!(taken(), by_rows(narrow, "cblas_dgemm", 11));
        // A row-major `B` under a transpose has `k` numbers in a row.
        cblas::cblas_dgemm(rows, keep, flip, 1, 1, 2, 1.0, ap, 2, ap, 1, 0.0, cp, 1);
        assert_eq!(taken(), by_rows(narrow, "cblas_dgemm", 9));
        // The leading dimension of a row-major `C` covers its `n` columns.
        cblas::cblas_dgemm(rows, keep, keep, 1, 2, 1, 1.0, ap, 1, ap, 2, 0.0, cp, 1);
        assert_eq!(taken(), by_rows(narrow, "cblas_dgemm", 14));
        // The depth keeps its position.
        cblas::cblas_dgemm(rows, keep, keep, 1, 1, -1, 1.0, ap, 1, ap, 1, 0.0, cp, 1);
        assert_eq!(taken(), by_rows(narrow, "cblas_dgemm", 6));

        // A row-major matrix of a matrix-vector product has `n` numbers in a row.
        cblas::cblas_dgemv(rows, keep, 2, 3, 1.0, ap, 2, ap, 1, 0.0, cp, 1);
        assert_eq!(taken(), by_rows(narrow, "cblas_dgemv", 7));
        cblas::cblas_dgemv(rows, keep, 1, 1, 1.0, ap, 1, ap, 0, 0.0, cp, 1);
        assert_eq!(taken(), by_rows(narrow, "cblas_dgemv", 9));
        cblas::cblas_dgemv(rows, keep, 1, 1, 1.0, ap, 1, ap, 1, 0.0, cp, 0);
        assert_eq!(taken(), by_rows(narrow, "cblas_dgemv", 12));
        cblas::cblas_dgemv(rows, 0, 1, 1, 1.0, ap, 1, ap, 1, 0.0, cp, 1);
        assert_eq!(taken(), by_rows(narrow, "cblas_dgemv", 2));

        // The routines with 64-bit integers report to the routine of that width, under
        // both of their names.
        cblas::cblas_dgemm_64(
            rows, keep, keep, two, one, two, 1.0, ap, one, ap, one, 0.0, cp, one,
        );
        assert_eq!(taken(), by_rows(wide, "cblas_dgemm", 11));
        cblas::cblas_dgemm64_(
            rows, keep, keep, minus, one, one, 1.0, ap, one, ap, one, 0.0, cp, one,
        );
        assert_eq!(taken(), by_rows(wide, "cblas_dgemm", 5));
        cblas::cblas_dgemv64_(rows, keep, minus, one, 1.0, ap, one, ap, one, 0.0, cp, one);
        assert_eq!(taken(), by_rows(wide, "cblas_dgemv", 4));
        cblas::cblas_dgemv_64(rows, keep, one, minus, 1.0, ap, one, ap, one, 0.0, cp, one);
        assert_eq!(taken(), by_rows(wide, "cblas_dgemv", 3));
        cblas::cblas_dsyrk64_(rows, upper, keep, two, one, 1.0, ap, one, 0.0, cp, one);
        assert_eq!(taken(), by_rows(wide, "cblas_dsyrk", 11));
        cblas::cblas_dsyrk_64(rows, 0, keep, one, one, 1.0, ap, one, 0.0, cp, one);
        assert_eq!(taken(), by_rows(wide, "cblas_dsyrk", 2));
    }
    // The library clears the variable after each report, as the reference routines do.
    assert_eq!(RowMajorStrg.load(Ordering::Relaxed), 0);
    assert!(out.iter().all(|&entry| entry == 0.0));
}
