// MIT License
// Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>

//! Where the report of a wrong argument goes.
//!
//! A report goes to the first of these that exists: the handler that
//! [`set_error_handler`] registered, the error routine of the BLAS that this library
//! stands in front of, and the standard error stream.
//!
//! The error routines of the other BLAS are `xerbla_` for the Fortran interface and
//! `cblas_xerbla` for the C interface, with `xerbla_64_` and `cblas_xerbla_64` for 64-bit
//! integers. This library refers to them without a definition of its own, so a program
//! that defines one of them receives the reports, as it does from the reference BLAS, and
//! a program without any links all the same.

use core::ffi::{CStr, c_char, c_int, c_void};
use core::sync::atomic::{AtomicPtr, Ordering};

/// A handler of argument errors. `routine` is the name of the routine as a C string, for
/// example `DGEMM` or `cblas_dgemm`, and `position` counts the arguments of that routine
/// from 1.
pub type ErrorHandler = unsafe extern "C" fn(routine: *const c_char, position: c_int);

/// The registered [`ErrorHandler`], or null.
static HANDLER: AtomicPtr<()> = AtomicPtr::new(core::ptr::null_mut());

/// Sets the handler of argument errors for the process. `None`, a null pointer in C, puts
/// the default back.
///
/// Without a handler, a Fortran routine reports to `xerbla_` and a C routine to
/// `cblas_xerbla`, when the program or a library that it loads defines them: the full BLAS
/// behind this library has both, and a program may define its own. The routines with
/// 64-bit integers report to `xerbla_64_` and `cblas_xerbla_64`. Without those, one line
/// goes to the standard error stream. In each case the routine then returns and leaves its
/// output as it was.
///
/// `cblas_xerbla` receives a report only next to the variable `RowMajorStrg` of the
/// reference CBLAS, which tells it the storage order of the call.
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

/// A symbol of another BLAS that this library uses when the process has it.
#[derive(Clone, Copy)]
enum Peer {
    /// `xerbla_`: the error routine of the Fortran interface.
    Xerbla,
    /// `xerbla_64_`: the same for 64-bit integers.
    XerblaWide,
    /// `cblas_xerbla`: the error routine of the C interface.
    CblasXerbla,
    /// `cblas_xerbla_64`: the same for 64-bit integers.
    CblasXerblaWide,
    /// `RowMajorStrg`: the variable through which the reference CBLAS tells its error
    /// routine that a call named the row-major order.
    RowMajor,
}

/// The symbols as weak references, which the linker or the loader fills in. A reference
/// from a shared library makes the linker export a definition in the program, so a
/// program finds its own error routine called without an option at link time.
#[cfg(all(target_os = "linux", target_pointer_width = "64"))]
mod peers {
    use core::ffi::c_void;

    use super::Peer;

    core::arch::global_asm!(
        ".weak xerbla_",
        ".weak xerbla_64_",
        ".weak cblas_xerbla",
        ".weak cblas_xerbla_64",
        ".weak RowMajorStrg",
        ".pushsection .data.rel.ro.rgsafemath_blas_peers,\"aw\",%progbits",
        ".p2align 3",
        ".hidden rgsafemath_blas_peers",
        ".globl rgsafemath_blas_peers",
        ".type rgsafemath_blas_peers,%object",
        "rgsafemath_blas_peers:",
        ".quad xerbla_",
        ".quad xerbla_64_",
        ".quad cblas_xerbla",
        ".quad cblas_xerbla_64",
        ".quad RowMajorStrg",
        ".size rgsafemath_blas_peers,40",
        ".popsection",
    );

    unsafe extern "C" {
        /// The addresses of the five symbols in the order of [`Peer`], each zero when no
        /// object of the process defines the symbol.
        #[link_name = "rgsafemath_blas_peers"]
        static PEERS: [usize; 5];
    }

    /// The address of the symbol, when the process defines it.
    pub(super) fn find(peer: Peer) -> Option<*mut c_void> {
        let slot = match peer {
            Peer::Xerbla => 0,
            Peer::XerblaWide => 1,
            Peer::CblasXerbla => 2,
            Peer::CblasXerblaWide => 3,
            Peer::RowMajor => 4,
        };
        // SAFETY: the table holds five addresses, and nothing writes it once the program
        // runs.
        let address = unsafe { PEERS[slot] };
        (address != 0).then_some(address as *mut c_void)
    }
}

/// The symbols by name, from the objects that the process has loaded.
#[cfg(all(unix, not(all(target_os = "linux", target_pointer_width = "64"))))]
mod peers {
    use core::ffi::{c_char, c_void};

    use super::Peer;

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

    /// The address of the symbol, when an object of the process exports it.
    pub(super) fn find(peer: Peer) -> Option<*mut c_void> {
        let name = match peer {
            Peer::Xerbla => c"xerbla_",
            Peer::XerblaWide => c"xerbla_64_",
            Peer::CblasXerbla => c"cblas_xerbla",
            Peer::CblasXerblaWide => c"cblas_xerbla_64",
            Peer::RowMajor => c"RowMajorStrg",
        };
        let handle = EVERYWHERE?;
        // SAFETY: `name` is a C string, and `dlsym` accepts this handle.
        let found = unsafe { dlsym(handle, name.as_ptr()) };
        (!found.is_null()).then_some(found)
    }
}

#[cfg(not(unix))]
mod peers {
    use core::ffi::c_void;

    use super::Peer;

    /// No symbol of another BLAS is looked for on this system.
    pub(super) fn find(_peer: Peer) -> Option<*mut c_void> {
        None
    }
}

/// Reports that argument `info` of the Fortran routine `name` is wrong.
pub(crate) fn report_fortran(name: &'static CStr, info: c_int, wide: bool) {
    type Narrow = unsafe extern "C" fn(*const c_char, *const c_int, usize);
    type Wide = unsafe extern "C" fn(*const c_char, *const i64, usize);
    if let Some(call) = handler() {
        // SAFETY: `name` is a C string, and the handler takes one and a position.
        unsafe { call(name.as_ptr(), info) };
        return;
    }
    let peer = if wide { Peer::XerblaWide } else { Peer::Xerbla };
    if let Some(found) = peers::find(peer) {
        // `XERBLA` takes the name in six characters, with blanks after the name.
        let mut padded = [b' '; 6];
        let bytes = name.to_bytes();
        let len = bytes.len().min(padded.len());
        padded[..len].copy_from_slice(&bytes[..len]);
        let text = padded.as_ptr().cast::<c_char>();
        // SAFETY: a symbol of this name is the error routine of a BLAS with integers of
        // this width, which takes the name of a routine, the position of an argument and
        // the length of the name.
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
    eprintln!(
        " ** On entry to {} parameter number {info} had an illegal value",
        name.to_string_lossy()
    );
}

/// The position that the reference CBLAS hands to its error routine for `position` in a
/// row-major call. The routine exchanges the two members of each of `pairs` back.
fn exchanged(position: c_int, pairs: &[(c_int, c_int)]) -> c_int {
    pairs
        .iter()
        .find_map(|&(one, other)| {
            if position == one {
                Some(other)
            } else if position == other {
                Some(one)
            } else {
                None
            }
        })
        .unwrap_or(position)
}

/// Reports that argument `position` of the C routine `name` is wrong.
///
/// `by_rows` says whether the call named the row-major order. `pairs` holds the positions
/// that the reference routine exchanges in that order, where it runs the Fortran routine
/// on the transposed problem.
pub(crate) fn report_c(
    name: &'static CStr,
    position: c_int,
    by_rows: bool,
    wide: bool,
    pairs: &[(c_int, c_int)],
) {
    type Narrow = unsafe extern "C" fn(c_int, *const c_char, *const c_char, ...);
    type Wide = unsafe extern "C" fn(i64, *const c_char, *const c_char, ...);
    if let Some(call) = handler() {
        // SAFETY: `name` is a C string, and the handler takes one and a position.
        unsafe { call(name.as_ptr(), position) };
        return;
    }
    let peer = if wide {
        Peer::CblasXerblaWide
    } else {
        Peer::CblasXerbla
    };
    // An error routine next to `RowMajorStrg` is that of the reference CBLAS or one
    // written against it. A `cblas_xerbla` without the variable may take other arguments,
    // so it is left alone.
    if let (Some(found), Some(flag)) = (peers::find(peer), peers::find(Peer::RowMajor)) {
        let flag = flag.cast::<c_int>();
        let sent = if by_rows {
            exchanged(position, pairs)
        } else {
            position
        };
        // SAFETY: the routine takes a position, the name of a routine and a format with
        // its arguments, here an empty one. It reads `RowMajorStrg`, an `int`, to learn
        // the order of the call and exchanges the position back, and the reference
        // routines clear the variable when they return.
        unsafe {
            flag.write(c_int::from(by_rows));
            if wide {
                let call = core::mem::transmute::<*mut c_void, Wide>(found);
                call(i64::from(sent), name.as_ptr(), c"".as_ptr());
            } else {
                let call = core::mem::transmute::<*mut c_void, Narrow>(found);
                call(sent, name.as_ptr(), c"".as_ptr());
            }
            flag.write(0);
        }
        return;
    }
    eprintln!(
        "rgsafemath-blas: parameter {position} to routine {} was incorrect",
        name.to_string_lossy()
    );
}

#[cfg(test)]
mod tests {
    use super::exchanged;

    #[test]
    fn a_position_changes_places_with_its_partner_only() {
        let pairs = [(4, 5), (9, 11)];
        let sent: Vec<i32> = (1..=14)
            .map(|position| exchanged(position, &pairs))
            .collect();
        assert_eq!(sent, [1, 2, 3, 5, 4, 6, 7, 8, 11, 10, 9, 12, 13, 14]);
        assert_eq!(exchanged(3, &[]), 3);
    }
}
