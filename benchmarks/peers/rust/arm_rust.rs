// MIT License
// Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>

//! Peers written in Rust for `bench_peers`.
//!
//! Each enabled feature adds the rows of one library. `PEER_SUFFIX` at compile time ends
//! every name, so that builds for several targets can sit in one table, and
//! `PEER_RUSTFLAGS` goes into the detail of each row.
//!
//! All matrices are column-major, as `peer.h` states.

use core::ffi::{c_char, c_int};
use std::ffi::CString;
use std::sync::OnceLock;

type Dot = unsafe extern "C" fn(*const f64, *const f64, usize) -> f64;
type Reduce = unsafe extern "C" fn(*const f64, usize) -> f64;
type Axpy = unsafe extern "C" fn(f64, *const f64, *mut f64, usize);
type Gemv = unsafe extern "C" fn(*const f64, usize, usize, *const f64, *mut f64);
type Gemm = unsafe extern "C" fn(*const f64, *const f64, usize, usize, usize, *mut f64);
type Syrk = unsafe extern "C" fn(*const f64, usize, usize, *mut f64);
type Potrf = unsafe extern "C" fn(*mut f64, usize) -> c_int;

/// The structure `peer` of `peer.h`.
#[repr(C)]
pub struct Peer {
    name: *const c_char,
    detail: *const c_char,
    dot: Option<Dot>,
    nrm2: Option<Reduce>,
    sum: Option<Reduce>,
    asum: Option<Reduce>,
    axpy: Option<Axpy>,
    gemv: Option<Gemv>,
    gemm: Option<Gemm>,
    syrk: Option<Syrk>,
    potrf: Option<Potrf>,
}

/// The kernels of one row, before its strings exist.
#[allow(dead_code)]
#[derive(Clone, Copy, Default)]
struct Kernels {
    dot: Option<Dot>,
    nrm2: Option<Reduce>,
    sum: Option<Reduce>,
    asum: Option<Reduce>,
    axpy: Option<Axpy>,
    gemv: Option<Gemv>,
    gemm: Option<Gemm>,
    syrk: Option<Syrk>,
    potrf: Option<Potrf>,
}

struct Rows {
    peers: Vec<Peer>,
    // The rows point into these strings.
    _strings: Vec<CString>,
}

// Safety: the pointers of a row refer to strings that live as long as the rows and never
// change.
unsafe impl Send for Rows {}
// Safety: as above.
unsafe impl Sync for Rows {}

static ROWS: OnceLock<Rows> = OnceLock::new();

const SUFFIX: &str = match option_env!("PEER_SUFFIX") {
    Some(suffix) => suffix,
    None => "",
};
const FLAGS: &str = match option_env!("PEER_RUSTFLAGS") {
    Some(flags) => flags,
    None => "",
};

fn rows() -> &'static Rows {
    ROWS.get_or_init(|| {
        let mut list: Vec<(&str, &str, Kernels)> = Vec::new();
        #[cfg(feature = "core")]
        core_rows::add(&mut list);
        #[cfg(feature = "ndarray")]
        ndarray_rows::add(&mut list);
        #[cfg(feature = "matrixmultiply")]
        matrixmultiply_rows::add(&mut list);
        #[cfg(feature = "faer")]
        faer_rows::add(&mut list);
        #[cfg(feature = "nalgebra")]
        nalgebra_rows::add(&mut list);
        let mut peers = Vec::with_capacity(list.len());
        let mut strings = Vec::with_capacity(2 * list.len());
        for (name, library, kernels) in list {
            let name = CString::new(format!("{name}{SUFFIX}")).unwrap_or_default();
            let detail = CString::new(format!("{library}; rustflags: {FLAGS}")).unwrap_or_default();
            peers.push(Peer {
                name: name.as_ptr(),
                detail: detail.as_ptr(),
                dot: kernels.dot,
                nrm2: kernels.nrm2,
                sum: kernels.sum,
                asum: kernels.asum,
                axpy: kernels.axpy,
                gemv: kernels.gemv,
                gemm: kernels.gemm,
                syrk: kernels.syrk,
                potrf: kernels.potrf,
            });
            // Moving a `CString` does not move its heap buffer, so the pointers stay valid.
            strings.push(name);
            strings.push(detail);
        }
        Rows { peers, _strings: strings }
    })
}

/// Row `index` of this arm, or null past the last one.
#[unsafe(no_mangle)]
pub extern "C" fn peer_get(index: c_int) -> *const Peer {
    let rows = rows();
    usize::try_from(index)
        .ok()
        .and_then(|at| rows.peers.get(at))
        .map_or(core::ptr::null(), |peer| peer as *const Peer)
}

/// The slice of `n` numbers at `data`.
///
/// # Safety
///
/// `data` points to `n` readable numbers that nothing writes while the slice lives.
#[allow(dead_code)]
unsafe fn view<'a>(data: *const f64, n: usize) -> &'a [f64] {
    // Safety: the caller states it.
    unsafe { core::slice::from_raw_parts(data, n) }
}

/// The mutable slice of `n` numbers at `data`.
///
/// # Safety
///
/// `data` points to `n` writable numbers that nothing else reads or writes while the slice
/// lives.
#[allow(dead_code)]
unsafe fn view_mut<'a>(data: *mut f64, n: usize) -> &'a mut [f64] {
    // Safety: the caller states it.
    unsafe { core::slice::from_raw_parts_mut(data, n) }
}

#[cfg(feature = "core")]
mod core_rows {
    use super::{Kernels, view};

    unsafe extern "C" fn dot_plain(x: *const f64, y: *const f64, n: usize) -> f64 {
        // Safety: the driver passes two vectors of `n` numbers.
        let (x, y) = unsafe { (view(x, n), view(y, n)) };
        rgsafemath_core::dot_plain_simd(x, y)
    }

    unsafe extern "C" fn norm_plain(x: *const f64, n: usize) -> f64 {
        // Safety: the driver passes a vector of `n` numbers.
        rgsafemath_core::norm2_plain(unsafe { view(x, n) })
    }

    unsafe extern "C" fn dot_comp(x: *const f64, y: *const f64, n: usize) -> f64 {
        // Safety: the driver passes two vectors of `n` numbers.
        let (x, y) = unsafe { (view(x, n), view(y, n)) };
        rgsafemath_core::eft::dot2(x, y)
    }

    unsafe extern "C" fn sum_comp(x: *const f64, n: usize) -> f64 {
        // Safety: the driver passes a vector of `n` numbers.
        rgsafemath_core::eft::sum2(unsafe { view(x, n) })
    }

    unsafe extern "C" fn norm_comp(x: *const f64, n: usize) -> f64 {
        // Safety: the driver passes a vector of `n` numbers.
        rgsafemath_core::blue_norm2(unsafe { view(x, n) })
    }

    unsafe extern "C" fn dot_exact(x: *const f64, y: *const f64, n: usize) -> f64 {
        // Safety: the driver passes two vectors of `n` numbers.
        let (x, y) = unsafe { (view(x, n), view(y, n)) };
        rgsafemath_core::repro_dot(x, y)
    }

    unsafe extern "C" fn sum_exact(x: *const f64, n: usize) -> f64 {
        // Safety: the driver passes a vector of `n` numbers.
        rgsafemath_core::repro_sum(unsafe { view(x, n) })
    }

    pub(super) fn add(list: &mut Vec<(&str, &str, Kernels)>) {
        let library = concat!("rgsafemath-core called from Rust");
        list.push((
            "rgsafemath-rust-plain",
            library,
            Kernels { dot: Some(dot_plain), nrm2: Some(norm_plain), ..Kernels::default() },
        ));
        list.push((
            "rgsafemath-rust-comp",
            library,
            Kernels {
                dot: Some(dot_comp),
                nrm2: Some(norm_comp),
                sum: Some(sum_comp),
                ..Kernels::default()
            },
        ));
        list.push((
            "rgsafemath-rust-exact",
            library,
            Kernels { dot: Some(dot_exact), sum: Some(sum_exact), ..Kernels::default() },
        ));
    }
}

#[cfg(feature = "ndarray")]
mod ndarray_rows {
    use super::{Kernels, view, view_mut};
    use ndarray::linalg::{general_mat_mul, general_mat_vec_mul};
    use ndarray::{ArrayView1, ArrayView2, ArrayViewMut1, ArrayViewMut2, ShapeBuilder};

    unsafe extern "C" fn dot(x: *const f64, y: *const f64, n: usize) -> f64 {
        // Safety: the driver passes two vectors of `n` numbers.
        let (x, y) = unsafe { (view(x, n), view(y, n)) };
        ArrayView1::from(x).dot(&ArrayView1::from(y))
    }

    unsafe extern "C" fn sum(x: *const f64, n: usize) -> f64 {
        // Safety: the driver passes a vector of `n` numbers.
        ArrayView1::from(unsafe { view(x, n) }).sum()
    }

    unsafe extern "C" fn axpy(alpha: f64, x: *const f64, y: *mut f64, n: usize) {
        // Safety: the driver passes two vectors of `n` numbers that do not overlap.
        let (x, y) = unsafe { (view(x, n), view_mut(y, n)) };
        ArrayViewMut1::from(y).scaled_add(alpha, &ArrayView1::from(x));
    }

    unsafe extern "C" fn gemv(a: *const f64, m: usize, n: usize, x: *const f64, y: *mut f64) {
        // Safety: the driver passes an `m` by `n` matrix, `n` numbers and room for `m`.
        let (a, x, y) = unsafe { (view(a, m * n), view(x, n), view_mut(y, m)) };
        let Ok(a) = ArrayView2::from_shape((m, n).f(), a) else {
            return;
        };
        general_mat_vec_mul(1.0, &a, &ArrayView1::from(x), 0.0, &mut ArrayViewMut1::from(y));
    }

    unsafe extern "C" fn gemm(
        a: *const f64,
        b: *const f64,
        m: usize,
        k: usize,
        n: usize,
        c: *mut f64,
    ) {
        // Safety: the driver passes an `m` by `k` matrix, a `k` by `n` matrix and room for an
        // `m` by `n` matrix.
        let (a, b, c) = unsafe { (view(a, m * k), view(b, k * n), view_mut(c, m * n)) };
        let (Ok(a), Ok(b), Ok(mut c)) = (
            ArrayView2::from_shape((m, k).f(), a),
            ArrayView2::from_shape((k, n).f(), b),
            ArrayViewMut2::from_shape((m, n).f(), c),
        ) else {
            return;
        };
        general_mat_mul(1.0, &a, &b, 0.0, &mut c);
    }

    pub(super) fn add(list: &mut Vec<(&str, &str, Kernels)>) {
        list.push((
            "ndarray",
            "ndarray 0.16 without BLAS",
            Kernels {
                dot: Some(dot),
                sum: Some(sum),
                axpy: Some(axpy),
                gemv: Some(gemv),
                gemm: Some(gemm),
                ..Kernels::default()
            },
        ));
    }
}

#[cfg(feature = "matrixmultiply")]
mod matrixmultiply_rows {
    use super::Kernels;

    unsafe extern "C" fn gemm(
        a: *const f64,
        b: *const f64,
        m: usize,
        k: usize,
        n: usize,
        c: *mut f64,
    ) {
        // Safety: the driver passes an `m` by `k` matrix, a `k` by `n` matrix and room for an
        // `m` by `n` matrix, column-major, so a row step is 1 and a column step is the number
        // of rows.
        unsafe {
            matrixmultiply::dgemm(
                m, k, n, 1.0, a, 1, m as isize, b, 1, k as isize, 0.0, c, 1, m as isize,
            );
        }
    }

    pub(super) fn add(list: &mut Vec<(&str, &str, Kernels)>) {
        list.push((
            "matrixmultiply",
            "matrixmultiply 0.3, one thread",
            Kernels { gemm: Some(gemm), ..Kernels::default() },
        ));
    }
}

#[cfg(feature = "faer")]
mod faer_rows {
    use super::{Kernels, view, view_mut};
    use core::ffi::c_int;
    use faer::dyn_stack::{MemBuffer, MemStack};
    use faer::linalg::cholesky::llt::factor::{
        LltRegularization, cholesky_in_place, cholesky_in_place_scratch,
    };
    use faer::linalg::matmul::matmul;
    use faer::{Accum, MatMut, MatRef, Par};
    use std::cell::RefCell;

    thread_local! {
        // The order the scratch memory was sized for, and the memory.
        static SCRATCH: RefCell<Option<(usize, MemBuffer)>> = const { RefCell::new(None) };
    }

    unsafe extern "C" fn gemm(
        a: *const f64,
        b: *const f64,
        m: usize,
        k: usize,
        n: usize,
        c: *mut f64,
    ) {
        // Safety: the driver passes an `m` by `k` matrix, a `k` by `n` matrix and room for an
        // `m` by `n` matrix.
        let (a, b, c) = unsafe { (view(a, m * k), view(b, k * n), view_mut(c, m * n)) };
        let a = MatRef::from_column_major_slice(a, m, k);
        let b = MatRef::from_column_major_slice(b, k, n);
        let c = MatMut::from_column_major_slice_mut(c, m, n);
        matmul(c, Accum::Replace, a, b, 1.0, Par::Seq);
    }

    unsafe extern "C" fn potrf(a: *mut f64, n: usize) -> c_int {
        // Safety: the driver passes a square matrix of order `n`.
        let a = MatMut::from_column_major_slice_mut(unsafe { view_mut(a, n * n) }, n, n);
        SCRATCH.with(|cell| {
            let mut slot = cell.borrow_mut();
            if slot.as_ref().is_none_or(|(order, _)| *order != n) {
                let need = cholesky_in_place_scratch::<f64>(n, Par::Seq, Default::default());
                *slot = Some((n, MemBuffer::new(need)));
            }
            let Some((_, memory)) = slot.as_mut() else {
                return -1;
            };
            let stack = MemStack::new(memory);
            match cholesky_in_place(
                a,
                LltRegularization::default(),
                Par::Seq,
                stack,
                Default::default(),
            ) {
                Ok(_) => 0,
                Err(_) => 1,
            }
        })
    }

    pub(super) fn add(list: &mut Vec<(&str, &str, Kernels)>) {
        list.push((
            "faer",
            "faer 0.24, Par::Seq",
            Kernels { gemm: Some(gemm), potrf: Some(potrf), ..Kernels::default() },
        ));
    }
}

#[cfg(feature = "nalgebra")]
mod nalgebra_rows {
    use super::{Kernels, view, view_mut};
    use nalgebra::{DMatrixView, DMatrixViewMut, DVectorView, DVectorViewMut};

    unsafe extern "C" fn dot(x: *const f64, y: *const f64, n: usize) -> f64 {
        // Safety: the driver passes two vectors of `n` numbers.
        let (x, y) = unsafe { (view(x, n), view(y, n)) };
        DVectorView::from_slice(x, n).dot(&DVectorView::from_slice(y, n))
    }

    unsafe extern "C" fn nrm2(x: *const f64, n: usize) -> f64 {
        // Safety: the driver passes a vector of `n` numbers.
        DVectorView::from_slice(unsafe { view(x, n) }, n).norm()
    }

    unsafe extern "C" fn sum(x: *const f64, n: usize) -> f64 {
        // Safety: the driver passes a vector of `n` numbers.
        DVectorView::from_slice(unsafe { view(x, n) }, n).sum()
    }

    unsafe extern "C" fn axpy(alpha: f64, x: *const f64, y: *mut f64, n: usize) {
        // Safety: the driver passes two vectors of `n` numbers that do not overlap.
        let (x, y) = unsafe { (view(x, n), view_mut(y, n)) };
        DVectorViewMut::from_slice(y, n).axpy(alpha, &DVectorView::from_slice(x, n), 1.0);
    }

    unsafe extern "C" fn gemv(a: *const f64, m: usize, n: usize, x: *const f64, y: *mut f64) {
        // Safety: the driver passes an `m` by `n` matrix, `n` numbers and room for `m`.
        let (a, x, y) = unsafe { (view(a, m * n), view(x, n), view_mut(y, m)) };
        DVectorViewMut::from_slice(y, m).gemv(
            1.0,
            &DMatrixView::from_slice(a, m, n),
            &DVectorView::from_slice(x, n),
            0.0,
        );
    }

    unsafe extern "C" fn gemm(
        a: *const f64,
        b: *const f64,
        m: usize,
        k: usize,
        n: usize,
        c: *mut f64,
    ) {
        // Safety: the driver passes an `m` by `k` matrix, a `k` by `n` matrix and room for an
        // `m` by `n` matrix.
        let (a, b, c) = unsafe { (view(a, m * k), view(b, k * n), view_mut(c, m * n)) };
        DMatrixViewMut::from_slice(c, m, n).gemm(
            1.0,
            &DMatrixView::from_slice(a, m, k),
            &DMatrixView::from_slice(b, k, n),
            0.0,
        );
    }

    pub(super) fn add(list: &mut Vec<(&str, &str, Kernels)>) {
        list.push((
            "nalgebra",
            "nalgebra 0.33",
            Kernels {
                dot: Some(dot),
                nrm2: Some(nrm2),
                sum: Some(sum),
                axpy: Some(axpy),
                gemv: Some(gemv),
                gemm: Some(gemm),
                ..Kernels::default()
            },
        ));
    }
}
