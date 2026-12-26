// MIT License
// Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>

//! A program with error routines of its own receives the reports.
//!
//! This program defines `xerbla_`, `xerbla_64_`, `cblas_xerbla`, `cblas_xerbla_64` and
//! `RowMajorStrg`, as a program does that replaces the error routines of the reference
//! BLAS. The library finds them without a registration and calls them as the reference
//! BLAS does: `xerbla_` with the name in six characters, and `cblas_xerbla` with
//! `RowMajorStrg` set for a row-major call and with the positions exchanged that the
//! routine of the reference exchanges back.
//!
//! One test holds every call, because the reports pass through variables of the program.

use core::ffi::{CStr, c_char, c_int};
use core::sync::atomic::{AtomicI32, Ordering};
use std::sync::{Mutex, PoisonError};

use rgsafemath_blas::{cblas, fortran, set_error_handler};

/// One call of an error routine.
#[derive(Clone, Debug, Eq, PartialEq)]
struct Report {
    /// The error routine that ran.
    routine: &'static str,
    /// The name that it received. For a Fortran routine this is every character that the
    /// length covers and the one after them.
    name: String,
    /// The position that it received.
    position: i64,
    /// `RowMajorStrg` during the call.
    by_rows: c_int,
    /// The length that came with the name of a Fortran routine, or the length of the
    /// format of a C routine.
    length: usize,
}

static SEEN: Mutex<Vec<Report>> = Mutex::new(Vec::new());

fn record(routine: &'static str, name: String, position: i64, length: usize) {
    let report = Report {
        routine,
        name,
        position,
        by_rows: RowMajorStrg.load(Ordering::Relaxed),
        length,
    };
    SEEN.lock()
        .unwrap_or_else(PoisonError::into_inner)
        .push(report);
}

/// The reports since the last call.
fn taken() -> Vec<Report> {
    std::mem::take(&mut *SEEN.lock().unwrap_or_else(PoisonError::into_inner))
}

/// What a Fortran routine reports: the name in six characters with blanks after it, a
/// zero byte for the error routines that read up to one, and the length 6.
fn fortran_report(routine: &'static str, name: &str, position: i64) -> Vec<Report> {
    vec![Report {
        routine,
        name: format!("{name:<6}\0"),
        position,
        by_rows: 0,
        length: 6,
    }]
}

/// What a C routine reports: its name, an empty format and the storage order.
fn c_report(routine: &'static str, name: &str, position: i64, by_rows: c_int) -> Vec<Report> {
    vec![Report {
        routine,
        name: name.to_owned(),
        position,
        by_rows,
        length: 0,
    }]
}

/// The characters of a name that the length covers, and the one after them.
///
/// # Safety
///
/// `name` is readable for `length + 1` bytes.
unsafe fn characters(name: *const c_char, length: usize) -> String {
    // SAFETY: the caller makes the bytes readable.
    let text = unsafe { core::slice::from_raw_parts(name.cast::<u8>(), length + 1) };
    String::from_utf8_lossy(text).into_owned()
}

/// The variable of the reference CBLAS that tells `cblas_xerbla` the storage order.
#[unsafe(no_mangle)]
#[allow(non_upper_case_globals)]
static RowMajorStrg: AtomicI32 = AtomicI32::new(0);

/// The error routine of the Fortran interface.
#[unsafe(no_mangle)]
unsafe extern "C" fn xerbla_(name: *const c_char, info: *const c_int, length: usize) {
    // SAFETY: the library passes `length` characters with a zero byte after them, and
    // the address of a position.
    let (name, info) = unsafe { (characters(name, length), *info) };
    record("xerbla_", name, i64::from(info), length);
}

/// The error routine of the Fortran interface with 64-bit integers.
#[unsafe(no_mangle)]
unsafe extern "C" fn xerbla_64_(name: *const c_char, info: *const i64, length: usize) {
    // SAFETY: the library passes `length` characters with a zero byte after them, and
    // the address of a position.
    let (name, info) = unsafe { (characters(name, length), *info) };
    record("xerbla_64_", name, info, length);
}

/// The error routine of the C interface. The routine of the reference takes arguments
/// for its format after these three, and the library passes none.
#[unsafe(no_mangle)]
unsafe extern "C" fn cblas_xerbla(position: c_int, routine: *const c_char, form: *const c_char) {
    // SAFETY: the library passes two C strings.
    let (name, form) = unsafe { (CStr::from_ptr(routine), CStr::from_ptr(form)) };
    record(
        "cblas_xerbla",
        name.to_string_lossy().into_owned(),
        i64::from(position),
        form.to_bytes().len(),
    );
}

/// The error routine of the C interface with 64-bit integers.
#[unsafe(no_mangle)]
unsafe extern "C" fn cblas_xerbla_64(position: i64, routine: *const c_char, form: *const c_char) {
    // SAFETY: the library passes two C strings.
    let (name, form) = unsafe { (CStr::from_ptr(routine), CStr::from_ptr(form)) };
    record(
        "cblas_xerbla_64",
        name.to_string_lossy().into_owned(),
        position,
        form.to_bytes().len(),
    );
}

static HANDLED: Mutex<Vec<(String, c_int)>> = Mutex::new(Vec::new());

unsafe extern "C" fn handler(routine: *const c_char, position: c_int) {
    // SAFETY: the library passes a C string.
    let name = unsafe { CStr::from_ptr(routine) }
        .to_string_lossy()
        .into_owned();
    HANDLED
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .push((name, position));
}

#[test]
fn the_error_routines_of_the_program_receive_the_reports() {
    let a = [1.0_f64; 16];
    let mut out = [0.0_f64; 16];
    let (ap, cp) = (a.as_ptr(), out.as_mut_ptr());
    let (plain, wrong) = (b'N' as c_char, b'X' as c_char);
    let (rows, cols) = (cblas::ROW_MAJOR, cblas::COL_MAJOR);
    let (keep, upper) = (cblas::NO_TRANS, cblas::UPPER);
    let (one, minus) = (1_i64, -1_i64);

    // SAFETY: each call below has one or two wrong arguments, and the routine returns at
    // the first of them before it reads or writes a vector or a matrix.
    unsafe {
        fortran::dgemm_(
            &plain, &plain, &-1, &1, &1, &1.0, ap, &1, ap, &1, &0.0, cp, &1,
        );
        assert_eq!(taken(), fortran_report("xerbla_", "DGEMM", 3));
        fortran::dgemv_(&plain, &1, &1, &1.0, ap, &1, ap, &0, &0.0, cp, &1);
        assert_eq!(taken(), fortran_report("xerbla_", "DGEMV", 8));
        fortran::dsyrk_(&wrong, &plain, &1, &1, &1.0, ap, &1, &0.0, cp, &1);
        assert_eq!(taken(), fortran_report("xerbla_", "DSYRK", 1));
        fortran::dgemm_64_(
            &plain, &plain, &one, &minus, &one, &1.0, ap, &one, ap, &one, &0.0, cp, &one,
        );
        assert_eq!(taken(), fortran_report("xerbla_64_", "DGEMM", 4));

        // Column-major calls name the position of the C routine.
        cblas::cblas_dgemv(cols, keep, -1, 1, 1.0, ap, 1, ap, 1, 0.0, cp, 1);
        assert_eq!(taken(), c_report("cblas_xerbla", "cblas_dgemv", 3, 0));
        cblas::cblas_dgemm(cols, keep, keep, -1, -1, 1, 1.0, ap, 1, ap, 1, 0.0, cp, 1);
        assert_eq!(taken(), c_report("cblas_xerbla", "cblas_dgemm", 4, 0));
        cblas::cblas_dgemv(0, keep, 1, 1, 1.0, ap, 1, ap, 1, 0.0, cp, 1);
        assert_eq!(taken(), c_report("cblas_xerbla", "cblas_dgemv", 1, 0));

        // Row-major calls set the variable and exchange the row count with the column
        // count, and the leading dimension of `A` with that of `B`.
        cblas::cblas_dgemv(rows, keep, -1, 1, 1.0, ap, 1, ap, 1, 0.0, cp, 1);
        assert_eq!(taken(), c_report("cblas_xerbla", "cblas_dgemv", 4, 1));
        cblas::cblas_dgemv(rows, keep, 1, -1, 1.0, ap, 1, ap, 1, 0.0, cp, 1);
        assert_eq!(taken(), c_report("cblas_xerbla", "cblas_dgemv", 3, 1));
        cblas::cblas_dgemm(rows, keep, keep, 2, 1, 2, 1.0, ap, 1, ap, 1, 0.0, cp, 1);
        assert_eq!(taken(), c_report("cblas_xerbla", "cblas_dgemm", 11, 1));
        cblas::cblas_dgemm(rows, keep, keep, 1, 2, 1, 1.0, ap, 1, ap, 1, 0.0, cp, 2);
        assert_eq!(taken(), c_report("cblas_xerbla", "cblas_dgemm", 9, 1));
        cblas::cblas_dsyrk(rows, upper, keep, 2, 1, 1.0, ap, 1, 0.0, cp, 1);
        assert_eq!(taken(), c_report("cblas_xerbla", "cblas_dsyrk", 11, 1));

        // The operations of a product keep their positions, which the reference tests
        // in the C routine.
        cblas::cblas_dgemm(rows, 0, keep, 1, 1, 1, 1.0, ap, 1, ap, 1, 0.0, cp, 1);
        assert_eq!(taken(), c_report("cblas_xerbla", "cblas_dgemm", 2, 1));
        cblas::cblas_dgemm(rows, keep, 0, 1, 1, 1, 1.0, ap, 1, ap, 1, 0.0, cp, 1);
        assert_eq!(taken(), c_report("cblas_xerbla", "cblas_dgemm", 3, 1));

        // With two wrong counts the reference routine names the one that its Fortran
        // routine tests first, which in a row-major call is the column count.
        cblas::cblas_dgemv(rows, keep, -1, -1, 1.0, ap, 1, ap, 1, 0.0, cp, 1);
        assert_eq!(taken(), c_report("cblas_xerbla", "cblas_dgemv", 3, 1));
        cblas::cblas_dgemm(rows, keep, keep, -1, -1, 1, 1.0, ap, 1, ap, 1, 0.0, cp, 1);
        assert_eq!(taken(), c_report("cblas_xerbla", "cblas_dgemm", 4, 1));

        cblas::cblas_dgemm_64(
            cols, keep, keep, one, one, minus, 1.0, ap, one, ap, one, 0.0, cp, one,
        );
        assert_eq!(taken(), c_report("cblas_xerbla_64", "cblas_dgemm", 6, 0));
    }
    assert_eq!(RowMajorStrg.load(Ordering::Relaxed), 0);
    assert!(out.iter().all(|&entry| entry == 0.0));

    // A registered handler comes first and receives the position of the C routine.
    set_error_handler(Some(handler));
    // SAFETY: as above.
    unsafe {
        cblas::cblas_dgemv(rows, keep, -1, 1, 1.0, ap, 1, ap, 1, 0.0, cp, 1);
        fortran::dgemv_(&plain, &1, &-1, &1.0, ap, &1, ap, &1, &0.0, cp, &1);
    }
    set_error_handler(None);
    assert!(taken().is_empty());
    assert_eq!(
        *HANDLED.lock().unwrap_or_else(PoisonError::into_inner),
        [("cblas_dgemv".to_owned(), 3), ("DGEMV".to_owned(), 3)]
    );
}
