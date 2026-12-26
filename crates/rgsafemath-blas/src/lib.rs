// MIT License
// Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>

//! BLAS and CBLAS symbols over the dense kernels of `rgsafemath-core`.
//!
//! The library defines the double precision routines that `rgsafemath` has a kernel for,
//! and no others. It therefore goes in front of a complete BLAS: earlier on the link
//! line, or in `LD_PRELOAD`. A call to one of the routines below lands here, and every
//! other routine stays with the complete BLAS.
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
//! the routine returns without a change to its output. See [`set_error_handler`] for
//! where the report goes.
//!
//! # Safety
//!
//! Every exported routine takes addresses from its caller and has the contract of the
//! BLAS: each vector and matrix covers what its counts, increments and leading dimension
//! describe, an output overlaps no input, and each pointer argument of a Fortran routine
//! is readable.

#![allow(clippy::missing_safety_doc)]
#![allow(clippy::too_many_arguments)]

use core::ffi::{CStr, c_char, c_int};
use core::sync::atomic::{AtomicPtr, Ordering};
use std::ffi::CString;
use std::sync::OnceLock;

pub mod cblas;
pub mod fortran;
mod kernels;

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

/// How `ddot`, `dsum`, `dasum` and `dnrm2` add up.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Mode {
    /// One rounding for each operation, in an order that the length fixes. The value of
    /// `RGSAFEMATH_BLAS` is `plain`, and this is the mode without the variable.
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
                eprintln!(
                    "rgsafemath-blas: RGSAFEMATH_BLAS={other} names no mode (plain, comp, \
                     repro); the mode is plain"
                );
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

/// A handler of argument errors. `routine` is the name of the routine as a C string, for
/// example `DGEMM` or `cblas_dgemm`, and `position` counts the arguments of that routine
/// from 1.
pub type ErrorHandler = unsafe extern "C" fn(routine: *const c_char, position: c_int);

/// The registered [`ErrorHandler`], or null.
static HANDLER: AtomicPtr<()> = AtomicPtr::new(core::ptr::null_mut());

/// Sets the handler of argument errors for the process. `None`, a null pointer in C, puts
/// the default back.
///
/// Without a handler, a Fortran routine reports to the `xerbla_` that the process
/// exports (`xerbla_64_` for the routines with 64-bit integers), which is the handler of
/// the complete BLAS or the one a program defines itself and exports. Without that
/// either, and for every C routine, one line goes to the standard error stream. In each
/// case the routine then returns and leaves its output as it was.
///
/// The C name is `rgsafemath_blas_set_error_handler`.
#[unsafe(export_name = "rgsafemath_blas_set_error_handler")]
pub extern "C" fn set_error_handler(handler: Option<ErrorHandler>) {
    let raw = handler.map_or(core::ptr::null_mut(), |call| call as *mut ());
    HANDLER.store(raw, Ordering::Release);
}

/// The registered handler.
fn handler() -> Option<ErrorHandler> {
    let raw = HANDLER.load(Ordering::Acquire);
    if raw.is_null() {
        return None;
    }
    // SAFETY: the one place that stores a value that is not null stores an `ErrorHandler`.
    Some(unsafe { core::mem::transmute::<*mut (), ErrorHandler>(raw) })
}

/// Symbols of the process by name.
#[cfg(unix)]
mod dynamic {
    use core::ffi::{CStr, c_char, c_void};

    unsafe extern "C" {
        fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    }

    /// The handle with which `dlsym` searches every object of the process in load order.
    #[cfg(any(target_os = "linux", target_os = "android"))]
    const EVERYWHERE: Option<*mut c_void> = Some(core::ptr::null_mut());
    #[cfg(any(
        target_vendor = "apple",
        target_os = "freebsd",
        target_os = "netbsd",
        target_os = "openbsd",
        target_os = "dragonfly"
    ))]
    const EVERYWHERE: Option<*mut c_void> = Some(-2_isize as *mut c_void);
    #[cfg(not(any(
        target_os = "linux",
        target_os = "android",
        target_vendor = "apple",
        target_os = "freebsd",
        target_os = "netbsd",
        target_os = "openbsd",
        target_os = "dragonfly"
    )))]
    const EVERYWHERE: Option<*mut c_void> = None;

    /// The address of the symbol `name`, when an object of the process exports it.
    pub(crate) fn find(name: &CStr) -> Option<*mut c_void> {
        let handle = EVERYWHERE?;
        // SAFETY: `name` is a C string, and `dlsym` accepts this handle.
        let found = unsafe { dlsym(handle, name.as_ptr()) };
        (!found.is_null()).then_some(found)
    }
}

/// Reports that argument `info` of the Fortran routine `name` is wrong.
pub(crate) fn report_fortran(name: &'static CStr, info: c_int, wide: bool) {
    if let Some(call) = handler() {
        // SAFETY: `name` is a C string, and the handler takes one and a position.
        unsafe { call(name.as_ptr(), info) };
        return;
    }
    #[cfg(unix)]
    {
        use core::ffi::c_void;

        type Narrow = unsafe extern "C" fn(*const c_char, *const c_int, usize);
        type Wide = unsafe extern "C" fn(*const c_char, *const i64, usize);
        let symbol = if wide { c"xerbla_64_" } else { c"xerbla_" };
        if let Some(found) = dynamic::find(symbol) {
            // `XERBLA` takes the name in six characters, with blanks after the name.
            let mut padded = [b' '; 6];
            let bytes = name.to_bytes();
            let len = bytes.len().min(padded.len());
            padded[..len].copy_from_slice(&bytes[..len]);
            let text = padded.as_ptr().cast::<c_char>();
            // SAFETY: a symbol of this name is the error handler of a BLAS with integers
            // of this width, which takes the name of a routine, the position of an
            // argument and the length of the name.
            unsafe {
                if wide {
                    let info = i64::from(info);
                    core::mem::transmute::<*mut c_void, Wide>(found)(text, &info, 6);
                } else {
                    core::mem::transmute::<*mut c_void, Narrow>(found)(text, &info, 6);
                }
            }
            return;
        }
    }
    #[cfg(not(unix))]
    let _ = wide;
    eprintln!(
        " ** On entry to {} parameter number {info} had an illegal value",
        name.to_string_lossy()
    );
}

/// Reports that argument `position` of the C routine `name` is wrong.
pub(crate) fn report_c(name: &'static CStr, position: c_int) {
    if let Some(call) = handler() {
        // SAFETY: `name` is a C string, and the handler takes one and a position.
        unsafe { call(name.as_ptr(), position) };
        return;
    }
    eprintln!(
        "rgsafemath-blas: parameter {position} to routine {} was incorrect",
        name.to_string_lossy()
    );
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
