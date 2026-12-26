// MIT License
// Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>

//! A program with the error routine of the Fortran interface alone receives the reports
//! of the C routines as well.
//!
//! This program defines `xerbla_` and `xerbla_64_` and neither `cblas_xerbla` nor
//! `RowMajorStrg`, as a program does that replaces the error routine of OpenBLAS. A C
//! routine then reports as the C routines of OpenBLAS do: under the name of the Fortran
//! routine, and with the number that the argument has in the column-major call of that
//! routine which computes the same thing. A row-major call is the column-major call on
//! the transposed problem, so its sizes and its operations change places.
//!
//! One test holds every call, because the reports pass through a variable of the program.

use core::ffi::{c_char, c_int};
use std::sync::{Mutex, PoisonError};

use rgsafemath_blas::{cblas, fortran};

/// The reports: the error routine, the name with the character after it, and the number.
static SEEN: Mutex<Vec<(&'static str, String, i64)>> = Mutex::new(Vec::new());

/// Keeps one report.
///
/// # Safety
///
/// `name` is readable for seven bytes.
unsafe fn record(routine: &'static str, name: *const c_char, info: i64, length: usize) {
    assert_eq!(length, 6);
    // SAFETY: the caller makes the bytes readable.
    let text = unsafe { core::slice::from_raw_parts(name.cast::<u8>(), length + 1) };
    SEEN.lock().unwrap_or_else(PoisonError::into_inner).push((
        routine,
        String::from_utf8_lossy(text).into_owned(),
        info,
    ));
}

/// The reports since the last call.
fn taken() -> Vec<(&'static str, String, i64)> {
    std::mem::take(&mut *SEEN.lock().unwrap_or_else(PoisonError::into_inner))
}

/// One report of the routine `name` with the number `info`.
fn report(routine: &'static str, name: &str, info: i64) -> Vec<(&'static str, String, i64)> {
    vec![(routine, format!("{name:<6}\0"), info)]
}

/// The error routine of the Fortran interface.
#[unsafe(no_mangle)]
unsafe extern "C" fn xerbla_(name: *const c_char, info: *const c_int, length: usize) {
    // SAFETY: the library passes six characters with a zero byte after them, and the
    // address of a number.
    unsafe { record("xerbla_", name, i64::from(*info), length) };
}

/// The error routine of the Fortran interface with 64-bit integers.
#[unsafe(no_mangle)]
unsafe extern "C" fn xerbla_64_(name: *const c_char, info: *const i64, length: usize) {
    // SAFETY: the library passes six characters with a zero byte after them, and the
    // address of a number.
    unsafe { record("xerbla_64_", name, *info, length) };
}

#[test]
fn a_c_routine_reports_with_the_numbers_of_the_fortran_routine() {
    let a = [1.0_f64; 16];
    let mut out = [0.0_f64; 16];
    let (ap, cp) = (a.as_ptr(), out.as_mut_ptr());
    let plain = b'N' as c_char;
    let (rows, cols) = (cblas::ROW_MAJOR, cblas::COL_MAJOR);
    let (keep, upper) = (cblas::NO_TRANS, cblas::UPPER);
    let (one, minus) = (1_i64, -1_i64);

    // SAFETY: each call below has one wrong argument, and the routine returns at it
    // before it reads or writes a vector or a matrix.
    unsafe {
        fortran::dgemv_(&plain, &1, &-1, &1.0, ap, &1, ap, &1, &0.0, cp, &1);
        assert_eq!(taken(), report("xerbla_", "DGEMV", 3));

        // A column-major call has the numbers of the Fortran routine, which lacks the
        // storage order.
        cblas::cblas_dgemv(cols, keep, -1, 1, 1.0, ap, 1, ap, 1, 0.0, cp, 1);
        assert_eq!(taken(), report("xerbla_", "DGEMV", 2));
        cblas::cblas_dgemv(cols, 0, 1, 1, 1.0, ap, 1, ap, 1, 0.0, cp, 1);
        assert_eq!(taken(), report("xerbla_", "DGEMV", 1));
        cblas::cblas_dgemv(cols, keep, 1, 1, 1.0, ap, 1, ap, 1, 0.0, cp, 0);
        assert_eq!(taken(), report("xerbla_", "DGEMV", 11));
        cblas::cblas_dgemm(cols, 0, keep, 1, 1, 1, 1.0, ap, 1, ap, 1, 0.0, cp, 1);
        assert_eq!(taken(), report("xerbla_", "DGEMM", 1));
        cblas::cblas_dgemm(cols, keep, keep, 2, 1, 1, 1.0, ap, 1, ap, 1, 0.0, cp, 2);
        assert_eq!(taken(), report("xerbla_", "DGEMM", 8));
        cblas::cblas_dsyrk(cols, 0, keep, 1, 1, 1.0, ap, 1, 0.0, cp, 1);
        assert_eq!(taken(), report("xerbla_", "DSYRK", 1));

        // A wrong storage order has the number 0.
        cblas::cblas_dgemm(0, keep, keep, 1, 1, 1, 1.0, ap, 1, ap, 1, 0.0, cp, 1);
        assert_eq!(taken(), report("xerbla_", "DGEMM", 0));

        // A row-major call has the numbers of the transposed problem: the row count is
        // the column count there, `A` is `B`, and each operation is the other one.
        cblas::cblas_dgemv(rows, keep, -1, 1, 1.0, ap, 1, ap, 1, 0.0, cp, 1);
        assert_eq!(taken(), report("xerbla_", "DGEMV", 3));
        cblas::cblas_dgemv(rows, keep, 1, -1, 1.0, ap, 1, ap, 1, 0.0, cp, 1);
        assert_eq!(taken(), report("xerbla_", "DGEMV", 2));
        cblas::cblas_dgemm(rows, 0, keep, 1, 1, 1, 1.0, ap, 1, ap, 1, 0.0, cp, 1);
        assert_eq!(taken(), report("xerbla_", "DGEMM", 2));
        cblas::cblas_dgemm(rows, keep, 0, 1, 1, 1, 1.0, ap, 1, ap, 1, 0.0, cp, 1);
        assert_eq!(taken(), report("xerbla_", "DGEMM", 1));
        cblas::cblas_dgemm(rows, keep, keep, -1, 1, 1, 1.0, ap, 1, ap, 1, 0.0, cp, 1);
        assert_eq!(taken(), report("xerbla_", "DGEMM", 4));
        cblas::cblas_dgemm(rows, keep, keep, 2, 1, 2, 1.0, ap, 1, ap, 1, 0.0, cp, 1);
        assert_eq!(taken(), report("xerbla_", "DGEMM", 10));
        cblas::cblas_dgemm(rows, keep, keep, 1, 2, 1, 1.0, ap, 1, ap, 1, 0.0, cp, 2);
        assert_eq!(taken(), report("xerbla_", "DGEMM", 8));
        cblas::cblas_dsyrk(rows, upper, keep, 2, 1, 1.0, ap, 1, 0.0, cp, 1);
        assert_eq!(taken(), report("xerbla_", "DSYRK", 10));

        // The routines with 64-bit integers report to the routine of that width.
        cblas::cblas_dgemm_64(
            cols, keep, keep, one, one, minus, 1.0, ap, one, ap, one, 0.0, cp, one,
        );
        assert_eq!(taken(), report("xerbla_64_", "DGEMM", 5));
        cblas::cblas_dgemv64_(rows, keep, minus, one, 1.0, ap, one, ap, one, 0.0, cp, one);
        assert_eq!(taken(), report("xerbla_64_", "DGEMV", 3));
    }
    assert!(out.iter().all(|&entry| entry == 0.0));
}
