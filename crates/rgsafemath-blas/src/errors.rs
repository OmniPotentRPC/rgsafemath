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
//!
//! The reference CBLAS tells its `cblas_xerbla` the storage order of a call through the
//! variable `RowMajorStrg`, so a C routine of this library calls `cblas_xerbla` when the
//! process has that variable as well. The C routines of OpenBLAS report to `xerbla_`
//! instead, with the number that the argument has in the column-major call of the Fortran
//! routine which computes the same thing. A C routine of this library does the same when
//! the pair is absent.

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
/// Without a handler a report goes to the error routine of the program or of the full BLAS
/// behind this library:
///
/// - A Fortran routine reports to `xerbla_`.
/// - A C routine reports to `cblas_xerbla` when the process also has the variable
///   `RowMajorStrg`, through which the routine of the reference CBLAS learns the storage
///   order of the call. The reference CBLAS and FlexiBLAS have both.
/// - Otherwise a C routine reports to `xerbla_`, as the C routines of OpenBLAS do: under
///   the name of the Fortran routine, and with the number that the argument has in the
///   column-major call of that routine which computes the same thing.
///
/// The routines with 64-bit integers report to `xerbla_64_` and `cblas_xerbla_64`. Without
/// any of these, one line goes to the standard error stream. In each case the routine then
/// returns and leaves its output as it was.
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
mod linked {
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
        /// object of the process defined the symbol when this library was loaded.
        #[link_name = "rgsafemath_blas_peers"]
        static PEERS: [usize; 5];
    }

    /// The address of the symbol, when the process has it from the start.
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

#[cfg(not(all(target_os = "linux", target_pointer_width = "64")))]
mod linked {
    use core::ffi::c_void;

    use super::Peer;

    /// No symbol is linked on this system.
    pub(super) fn find(_peer: Peer) -> Option<*mut c_void> {
        None
    }
}

/// The symbols by name, from the objects that the process has loaded by now.
#[cfg(unix)]
mod loaded {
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
mod loaded {
    use core::ffi::c_void;

    use super::Peer;

    /// No symbol of another BLAS is looked for on this system.
    pub(super) fn find(_peer: Peer) -> Option<*mut c_void> {
        None
    }
}

/// The address of a symbol of another BLAS, when the process has it.
fn find(peer: Peer) -> Option<*mut c_void> {
    linked::find(peer).or_else(|| loaded::find(peer))
}

/// Calls the error routine of the Fortran interface with argument `info` of the routine
/// `name`, and returns whether the process has one.
fn call_xerbla(name: &'static CStr, info: c_int, wide: bool) -> bool {
    type Narrow = unsafe extern "C" fn(*const c_char, *const c_int, usize);
    type Wide = unsafe extern "C" fn(*const c_char, *const i64, usize);
    let peer = if wide { Peer::XerblaWide } else { Peer::Xerbla };
    let Some(found) = find(peer) else {
        return false;
    };
    // `XERBLA` takes the name in six characters, with blanks after the name. The routine
    // of OpenBLAS reads up to a zero byte instead of the length, so one follows.
    let mut padded = [b' '; 7];
    padded[6] = 0;
    let bytes = name.to_bytes();
    let len = bytes.len().min(6);
    padded[..len].copy_from_slice(&bytes[..len]);
    let text = padded.as_ptr().cast::<c_char>();
    // SAFETY: a symbol of this name is the error routine of a BLAS with integers of this
    // width, which takes the name of a routine, the position of an argument and the
    // length of the name.
    unsafe {
        if wide {
            let info = i64::from(info);
            core::mem::transmute::<*mut c_void, Wide>(found)(text, &info, 6);
        } else {
            core::mem::transmute::<*mut c_void, Narrow>(found)(text, &info, 6);
        }
    }
    true
}

/// Reports that argument `info` of the Fortran routine `name` is wrong.
pub(crate) fn report_fortran(name: &'static CStr, info: c_int, wide: bool) {
    if let Some(call) = handler() {
        // SAFETY: `name` is a C string, and the handler takes one and a position.
        unsafe { call(name.as_ptr(), info) };
    } else if !call_xerbla(name, info, wide) {
        crate::warn(format_args!(
            " ** On entry to {} parameter number {info} had an illegal value",
            name.to_string_lossy()
        ));
    }
}

/// A routine of the C interface as the error routines of the other libraries know it.
///
/// A row-major call runs the Fortran routine on the transposed problem. A pair holds two
/// positions of the C routine whose arguments change places there.
pub(crate) struct Routine {
    /// The name of the C routine.
    pub(crate) name: &'static CStr,
    /// The name of the Fortran routine.
    pub(crate) fortran: &'static CStr,
    /// The pairs of sizes, which the error routine of the reference CBLAS exchanges back.
    pub(crate) sizes: &'static [(c_int, c_int)],
    /// The pair of operations of a product. The reference CBLAS tests them in the C
    /// routine, so the exchange shows in the numbers of the Fortran routine alone.
    pub(crate) operations: &'static [(c_int, c_int)],
}

/// The position that takes the place of `position` when each of `pairs` changes places.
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

/// Reports that argument `position` of a routine of the C interface is wrong. `by_rows`
/// says whether the call named the row-major order.
pub(crate) fn report_c(routine: &Routine, position: c_int, by_rows: bool, wide: bool) {
    type Narrow = unsafe extern "C" fn(c_int, *const c_char, *const c_char, ...);
    type Wide = unsafe extern "C" fn(i64, *const c_char, *const c_char, ...);
    let name = routine.name.as_ptr();
    if let Some(call) = handler() {
        // SAFETY: `name` is a C string, and the handler takes one and a position.
        unsafe { call(name, position) };
        return;
    }
    let sent = if by_rows {
        exchanged(position, routine.sizes)
    } else {
        position
    };
    let peer = if wide {
        Peer::CblasXerblaWide
    } else {
        Peer::CblasXerbla
    };
    // An error routine next to `RowMajorStrg` is that of the reference CBLAS or one
    // written against it. A `cblas_xerbla` without the variable may take other arguments,
    // so it is left alone.
    if let (Some(found), Some(flag)) = (find(peer), find(Peer::RowMajor)) {
        let flag = flag.cast::<c_int>();
        // SAFETY: the routine takes a position, the name of a routine and a format with
        // its arguments, here an empty one. It reads `RowMajorStrg`, an `int`, to learn
        // the order of the call and exchanges the position back, and the reference
        // routines clear the variable when they return.
        unsafe {
            flag.write(c_int::from(by_rows));
            if wide {
                let call = core::mem::transmute::<*mut c_void, Wide>(found);
                call(i64::from(sent), name, c"".as_ptr());
            } else {
                let call = core::mem::transmute::<*mut c_void, Narrow>(found);
                call(sent, name, c"".as_ptr());
            }
            flag.write(0);
        }
        return;
    }
    let info = if by_rows {
        exchanged(sent, routine.operations)
    } else {
        sent
    };
    // The storage order comes first in the C routine and is absent from the Fortran one.
    if !call_xerbla(routine.fortran, info - 1, wide) {
        crate::warn(format_args!(
            "rgsafemath-blas: parameter {position} to routine {} was incorrect",
            routine.name.to_string_lossy()
        ));
    }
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
