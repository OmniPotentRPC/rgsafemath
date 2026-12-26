// MIT License
// Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>

//! BLAS and CBLAS symbols over the dense kernels of `rgsafemath-core`.
//!
//! The library defines the double precision routines that `rgsafemath` has a kernel for,
//! and no others. It therefore goes in front of a full BLAS: earlier on the link line, or
//! in `LD_PRELOAD`. A call to one of the routines below runs here, and every other routine
//! stays with the full BLAS.
//!
//! | Routine | Fortran | C |
//! |---|---|---|
//! | dot product | `ddot_` | `cblas_ddot` |
//! | Euclidean norm | `dnrm2_` | `cblas_dnrm2` |
//! | sum of magnitudes | `dasum_` | `cblas_dasum` |
//! | sum | `dsum_` | `cblas_dsum` |
//! | `y <- alpha * x + y` | `daxpy_` | `cblas_daxpy` |
//! | `x <- alpha * x` | `dscal_` | `cblas_dscal` |
//! | matrix times vector | `dgemv_` | `cblas_dgemv` |
//! | matrix times matrix | `dgemm_` | `cblas_dgemm` |
//! | symmetric rank-k update | `dsyrk_` | `cblas_dsyrk` |
//!
//! `dsum` is an extension that OpenBLAS also has. Each name above takes 32-bit integers.
//! The same routines with 64-bit integers are `NAME_64_` in Fortran and both
//! `cblas_NAME64_` and `cblas_NAME_64` in C, which are the names of OpenBLAS with the
//! suffix `64_` and of the reference BLAS since LAPACK 3.12.
//!
//! The Fortran routines follow the convention of GNU Fortran: every argument by
//! reference, and a `CHARACTER` argument as the address of its first character. The
//! lengths that a Fortran compiler appends for `CHARACTER` arguments are not read.
//!
//! # Modes
//!
//! The environment variable `RGSAFEMATH_BLAS`, read once in a process, selects how
//! `ddot`, `dsum`, `dasum` and `dnrm2` add up. See [`Mode`]. Every other routine rounds
//! each operation once in each mode.
//!
//! # Errors
//!
//! An argument that the reference BLAS rejects is rejected here with the same number, and
//! the routine returns without a change to its output. With several wrong arguments the
//! number is that of the one the reference routine names. The report goes to the handler
//! of [`set_error_handler`], else to the `xerbla_` or `cblas_xerbla` of the program or of
//! the full BLAS, else to the standard error stream.
//!
//! One number differs from the reference C interface. A row-major `cblas_dsyrk` with a
//! wrong `Uplo` reports 2, the position of that argument, where the reference reports 3.
//!
//! # Safety
//!
//! Every exported routine takes addresses from its caller and has the contract of the
//! BLAS: each vector and matrix covers what its counts, increments and leading dimension
//! describe, an output overlaps no input, and each pointer argument of a Fortran routine
//! is readable.

#![allow(clippy::missing_safety_doc)]
#![allow(clippy::too_many_arguments)]

use core::ffi::c_char;
use core::fmt::Arguments;
use std::ffi::CString;
use std::io::Write;
use std::sync::OnceLock;

pub mod cblas;
mod errors;
pub mod fortran;
mod kernels;

pub use errors::{ErrorHandler, set_error_handler};
pub(crate) use errors::{Routine, report_c, report_fortran};

/// An integer argument of a BLAS interface: 32 bits wide in the usual interface and 64
/// bits wide in the one that the suffix `64` names.
pub(crate) trait Int: Copy {
    /// Whether this is the 64-bit integer.
    const WIDE: bool;

    /// The value as a 64-bit integer.
    fn wide(self) -> i64;
}

impl Int for i32 {
    const WIDE: bool = false;

    #[inline(always)]
    fn wide(self) -> i64 {
        i64::from(self)
    }
}

impl Int for i64 {
    const WIDE: bool = true;

    #[inline(always)]
    fn wide(self) -> i64 {
        self
    }
}

/// Writes one line to the standard error stream.
///
/// A write that fails is dropped. The routines of both interfaces are `extern "C"`, so a
/// panic on a closed or full stream would abort the program that called them.
pub(crate) fn warn(line: Arguments<'_>) {
    let _ = writeln!(std::io::stderr().lock(), "{line}");
}

/// How `ddot`, `dsum`, `dasum` and `dnrm2` add up.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Mode {
    /// One rounding for each operation. The length, the increments and the instruction
    /// set of the CPU fix the order of the additions, so the same numbers at another
    /// increment may sum to other last bits. The value of `RGSAFEMATH_BLAS` is `plain`,
    /// and this is the mode without the variable.
    Plain,
    /// A result as accurate as one computed in twice the working precision and rounded
    /// once, by `dot2`, `sum2` and `blue_norm2` of `rgsafemath-core`. A result that is
    /// not finite is computed again as in [`Mode::Plain`], which gives an infinity where
    /// the plain sum has one. The value of `RGSAFEMATH_BLAS` is `comp`.
    Compensated,
    /// The same bits for every order of the summands, by `repro_dot` and `repro_sum` of
    /// `rgsafemath-core`. `dnrm2` is as in [`Mode::Compensated`] and depends on the
    /// order. The value of `RGSAFEMATH_BLAS` is `repro`.
    Reproducible,
}

impl Mode {
    /// The mode of this process: what `RGSAFEMATH_BLAS` held when a routine first asked.
    pub fn current() -> Self {
        static MODE: OnceLock<Mode> = OnceLock::new();
        *MODE.get_or_init(|| match std::env::var("RGSAFEMATH_BLAS").as_deref() {
            Ok("comp") => Mode::Compensated,
            Ok("repro") => Mode::Reproducible,
            Ok("plain") | Ok("") | Err(_) => Mode::Plain,
            Ok(other) => {
                warn(format_args!(
                    "rgsafemath-blas: RGSAFEMATH_BLAS={other} names no mode (plain, comp, \
                     repro); the mode is plain"
                ));
                Mode::Plain
            }
        })
    }

    /// The value of `RGSAFEMATH_BLAS` that selects this mode.
    pub const fn name(self) -> &'static str {
        match self {
            Mode::Plain => "plain",
            Mode::Compensated => "comp",
            Mode::Reproducible => "repro",
        }
    }
}

/// The instruction set of the kernels in this process.
fn kernel_set() -> &'static str {
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx512f") {
            return "avx512f";
        }
    }
    "portable"
}

/// A description of the library in this process: its version, the [`Mode`], the
/// instruction set of the kernels, the block sizes of the matrix product and the thread
/// count. The text lives as long as the process.
///
/// The C name is `rgsafemath_blas_config`, and the result is a C string.
#[unsafe(export_name = "rgsafemath_blas_config")]
pub extern "C" fn config() -> *const c_char {
    static TEXT: OnceLock<CString> = OnceLock::new();
    TEXT.get_or_init(|| {
        let tuning = rgsafemath_core::dense::GemmTuning::current();
        let text = format!(
            "rgsafemath-blas {} mode={} kernels={} kc={} mc={} nc={} threads=1",
            env!("CARGO_PKG_VERSION"),
            Mode::current().name(),
            kernel_set(),
            tuning.kc,
            tuning.mc,
            tuning.nc
        );
        CString::new(text).unwrap_or_default()
    })
    .as_ptr()
}
