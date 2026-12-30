// MIT License
// Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>

//! PyO3 + NumPy Python bindings for `rgsafemath`.

mod ordered;

use numpy::{
    Element, IntoPyArray, PyArray, PyArray1, PyArray2, PyArrayDescrMethods, PyArrayMethods,
    PyReadonlyArray, PyUntypedArray, PyUntypedArrayMethods, ndarray,
};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyByteArray, PyBytes, PyCapsule, PyDict};
use rgsafemath_core::binary128::{self, Binary128, Binary128Opts};
use rgsafemath_core::{
    CenterMode, DispatchPolicy, ExactGemmArm, ExactGemmSelect, HardwareTopology, OzakiMode,
    ReproAcc, Sum2, WelfordState, acos_certified, acos_certified_slice,
    acos_certified_slice_parallel, acute_angle_rad, acute_angle_rad_with_norms, angle_rad,
    angle_rad_with_norms, asin_certified, asin_certified_slice, asin_certified_slice_parallel,
    asinc_certified, asinc_deriv_certified, atan_certified, atan_certified_slice,
    atan_certified_slice_parallel, atan2_certified, atan2_certified_slice,
    atan2_certified_slice_parallel, bf16_to_f64, blue_norm2, centered_crt_gemm_i64, chan_merge,
    comp_clenshaw, comp_horner, cospi_certified, cospi_certified_slice, csr_dot2_residual,
    dot_bf16_certified, dot_f16_certified, dot_k, dot2, dot2_dekker, dot2_rows, erf_certified,
    erf_certified_slice, erf_certified_slice_parallel, erfc_certified, erfc_certified_slice,
    erfc_certified_slice_parallel, erfcx_certified, erfcx_certified_slice, erfcx_deriv_slice,
    exact_dot_f64, exact_fma_ro, exact_gemm_dispatch, exact_sum_f64, exact_sum_sign, exp_certified,
    exp_certified_slice, expm1_certified, expm1_certified_slice, expm1_certified_slice_parallel,
    f16_to_f64, fab_sum, fast_acc_sum, gemm_bf16_certified, gemm_dot2, gemm_exact_residual,
    gemm_f16_certified, gemv_dot2, global_dispatcher_reset, global_dispatcher_set_policy,
    global_dispatcher_stats, goal_cert_gp_posterior, goal_cert_pcg_refine, gram_upper_f64_simd,
    gram_upper_ozaki_ii, gram_upper_u64, half_minus_atan_over_pi, kahan_triangle_area,
    lambert_w0_certified, lambert_wm1_certified, ldexp_f64, ln_certified, ln_certified_slice,
    ln_fast, ln_fast_slice, ln1p_certified, ln1p_certified_slice, ln1p_certified_slice_parallel,
    log_add_exp_certified, log_sigmoid_certified_slice, log_sigmoid_f32_slice, log_sinh_positive,
    log_softmax_rows, log_sum_exp_certified, log_sum_exp_rows, log1mexp, log1mexp_slice,
    log2_certified, log10_certified, mean2, mean2_by, mean2_rows, mgs2_reorthogonalize,
    one_minus_sum, ozaki2_dot, ozaki2_gemm, phi1_certified, phi1_certified_slice, phi2_certified,
    phi2_certified_slice, repro_dot, repro_dot_rows, repro_sum, repro_sum_bf16, repro_sum_f16,
    robust_complex_div, ruiz_equilibrate_with_iters, safe_givens, sigmoid_certified_slice,
    sigmoid_f32_slice, sincospi_certified, sincospi_certified_slice, sinhc_pair_certified,
    sinpi_certified, sinpi_certified_slice, solve_quadratic_real, subspace_angles_rad,
    sum_bf16_certified, sum_f16_certified, sum_k, sum2, sum2_rows, unit_roundoff,
    verify_no_fp_contraction, welford_stats,
};
use rgsafemath_core::{
    ExactGevError, GevRefineReport, ogita_aishima_sygev_refine, spd_solve_refine,
    sym_gev_b_orthonormalize_colmajor, sym_gev_exact_rayleigh, sym_gev_exact_residual,
    sym_gev_subset_refine, sym_gev_subset_refine_block2_colmajor,
};
use rgsafemath_core::{
    acosh_certified, asinh_certified, atanh_certified, cbrt_certified, cos_certified,
    cos_certified_slice, cosh_certified, cosh_certified_slice, hypot_certified, pow_certified,
    sin_certified, sin_certified_slice, sincos_certified, sincos_certified_slice, sinh_certified,
    sinh_certified_slice, sinhcosh_certified, sinhcosh_certified_slice, tan_certified,
    tanh_certified, tanh_certified_slice,
};
use rgsafemath_core::{erfcx_deriv_certified, erfcx_deriv_certified_slice};

type PyArray1Bound<'py, T> = Bound<'py, PyArray1<T>>;
type PyArray2Bound<'py, T> = Bound<'py, PyArray2<T>>;
type OzakiGemmOut<'py> = (PyArray2Bound<'py, f64>, Option<PyArray2Bound<'py, f64>>);
type GramOut<'py, T> = (PyArray2Bound<'py, T>, PyArray1Bound<'py, T>);
type CsrResidualOut<'py> = (PyArray2Bound<'py, f64>, PyArray2Bound<'py, f64>);
type PairArray1Out<'py> = (PyArray1Bound<'py, f64>, PyArray1Bound<'py, f64>);
type RuizOut<'py> = (
    PyArray2Bound<'py, f64>,
    PyArray1Bound<'py, f64>,
    PyArray1Bound<'py, f64>,
    usize,
);

/// Rebuild a slice from an address taken while its owner is still borrowed.
///
/// # Safety
/// `addr` must address `len` readable `T` values that stay immutable for `'a`.
unsafe fn ref_at<'a, T>(addr: usize, len: usize) -> &'a [T] {
    unsafe { core::slice::from_raw_parts(addr as *const T, len) }
}

/// # Safety
/// `addr` must address `len` `T` values that this call may mutate for `'a`.
unsafe fn mut_at<'a, T>(addr: usize, len: usize) -> &'a mut [T] {
    unsafe { core::slice::from_raw_parts_mut(addr as *mut T, len) }
}

/// Run `body` on `data` while the GIL is released.
///
/// The caller must keep `data` borrowed until this returns. Only the address
/// is captured, so the closure does not hold a Python object.
fn without_gil<T, R: Send>(py: Python<'_>, data: &[T], body: impl FnOnce(&[T]) -> R + Send) -> R {
    let addr = data.as_ptr() as usize;
    let len = data.len();
    py.detach(move || {
        // SAFETY: the caller holds the source borrow for this whole call.
        let data = unsafe { ref_at(addr, len) };
        body(data)
    })
}

fn without_gil2<T, R: Send>(
    py: Python<'_>,
    a: &[T],
    b: &[T],
    body: impl FnOnce(&[T], &[T]) -> R + Send,
) -> R {
    let a_addr = a.as_ptr() as usize;
    let a_len = a.len();
    let b_addr = b.as_ptr() as usize;
    let b_len = b.len();
    py.detach(move || {
        // SAFETY: both source borrows are held by the caller for this whole call.
        let a = unsafe { ref_at(a_addr, a_len) };
        let b = unsafe { ref_at(b_addr, b_len) };
        body(a, b)
    })
}

fn without_gil_mut<R: Send>(
    py: Python<'_>,
    data: &[f64],
    out: &mut [f64],
    body: impl FnOnce(&[f64], &mut [f64]) -> R + Send,
) -> R {
    let in_addr = data.as_ptr() as usize;
    let in_len = data.len();
    let out_addr = out.as_mut_ptr() as usize;
    let out_len = out.len();
    py.detach(move || {
        // SAFETY: `data` stays borrowed by the caller. `out` is written only here.
        let data = unsafe { ref_at(in_addr, in_len) };
        let out = unsafe { mut_at(out_addr, out_len) };
        body(data, out)
    })
}

fn without_gil_ab_mut_t<T, R: Send>(
    py: Python<'_>,
    a: &[T],
    b: &[T],
    out: &mut [f64],
    body: impl FnOnce(&[T], &[T], &mut [f64]) -> R + Send,
) -> R {
    let a_addr = a.as_ptr() as usize;
    let a_len = a.len();
    let b_addr = b.as_ptr() as usize;
    let b_len = b.len();
    let out_addr = out.as_mut_ptr() as usize;
    let out_len = out.len();
    py.detach(move || {
        // SAFETY: `a` and `b` stay borrowed by the caller. `out` is exclusive here.
        let a = unsafe { ref_at(a_addr, a_len) };
        let b = unsafe { ref_at(b_addr, b_len) };
        let out = unsafe { mut_at(out_addr, out_len) };
        body(a, b, out)
    })
}

fn without_gil_ab_mut<R: Send>(
    py: Python<'_>,
    a: &[f64],
    b: &[f64],
    out: &mut [f64],
    body: impl FnOnce(&[f64], &[f64], &mut [f64]) -> R + Send,
) -> R {
    without_gil_ab_mut_t(py, a, b, out, body)
}

fn shape_product(shape: &[usize]) -> Option<usize> {
    let mut numel: usize = 1;
    for &dim in shape {
        numel = numel.checked_mul(dim)?;
    }
    Some(numel)
}

fn offset_span(shape: &[usize], strides: &[isize]) -> Option<(isize, isize)> {
    if shape.len() != strides.len() {
        return None;
    }
    let mut min_off = 0isize;
    let mut max_off = 0isize;
    for (&dim, &stride) in shape.iter().zip(strides) {
        if dim <= 1 {
            continue;
        }
        let last = isize::try_from(dim - 1).ok()?;
        let delta = stride.checked_mul(last)?;
        if delta >= 0 {
            max_off = max_off.checked_add(delta)?;
        } else {
            min_off = min_off.checked_add(delta)?;
        }
    }
    Some((min_off, max_off))
}

fn addr_with_delta(base: usize, delta: isize) -> Option<usize> {
    if delta >= 0 {
        base.checked_add(delta as usize)
    } else {
        base.checked_sub(delta.unsigned_abs())
    }
}

fn inside_window(
    data: usize,
    min_off: isize,
    max_off: isize,
    elem: usize,
    start: usize,
    len: usize,
) -> bool {
    let Some(end) = start.checked_add(len) else {
        return false;
    };
    let Some(lo) = addr_with_delta(data, min_off) else {
        return false;
    };
    let Some(hi0) = addr_with_delta(data, max_off) else {
        return false;
    };
    let Some(hi) = hi0.checked_add(elem) else {
        return false;
    };
    start <= lo && hi <= end
}

fn outside_err(label: &str) -> PyErr {
    PyValueError::new_err(format!("{label} elements are outside its allocated buffer"))
}

fn reject_unaligned<T>(ptr: *const T, label: &str) -> PyResult<()> {
    if ptr.is_null() || !ptr.is_aligned() {
        Err(PyValueError::new_err(format!(
            "{label} data pointer is not aligned for its dtype"
        )))
    } else {
        Ok(())
    }
}

fn contiguous_owner(arr: &Bound<'_, PyUntypedArray>, label: &str) -> PyResult<(*const u8, usize)> {
    let item = arr.dtype().itemsize();
    let numel = shape_product(arr.shape()).ok_or_else(|| outside_err(label))?;
    let nbytes = numel.checked_mul(item).ok_or_else(|| outside_err(label))?;
    // SAFETY: `arr` is a live ndarray. Only the data address is read.
    let data = unsafe {
        (*numpy::npyffi::_PyArray_GET_ITEM_DATA(arr.as_array_ptr()))
            .data
            .cast::<u8>()
            .cast_const()
    };
    if data.is_null() && nbytes != 0 {
        return Err(outside_err(label));
    }
    Ok((data, nbytes))
}

fn bytes_window(obj: &Bound<'_, PyAny>) -> Option<(*const u8, usize)> {
    if let Ok(bytes) = obj.cast::<PyBytes>() {
        let data = bytes.as_bytes();
        return Some((data.as_ptr(), data.len()));
    }
    if let Ok(array) = obj.cast::<PyByteArray>() {
        return Some((array.data().cast_const(), array.len()));
    }
    None
}

fn buffer_window(obj: &Bound<'_, PyAny>, label: &str) -> PyResult<(*const u8, usize)> {
    let mut candidate = obj.clone();
    // `np.frombuffer` on a bytearray exposes a memoryview. Its `obj` is the
    // real allocation. abi3-py310 does not export `PyBuffer`.
    for _ in 0..4 {
        if let Some((data, len)) = bytes_window(&candidate) {
            if data.is_null() && len != 0 {
                return Err(outside_err(label));
            }
            return Ok((data, len));
        }
        let Some(inner) = candidate.getattr_opt("obj")? else {
            break;
        };
        if inner.is_none() || inner.as_ptr() == candidate.as_ptr() {
            break;
        }
        candidate = inner;
    }
    Err(outside_err(label))
}

fn owner_window(start: &Bound<'_, PyAny>, label: &str) -> PyResult<(*const u8, usize)> {
    let mut current = start.clone();
    let mut seen = [core::ptr::null_mut::<pyo3::ffi::PyObject>(); 64];
    for step in 0..seen.len() {
        let ptr = current.as_ptr();
        if seen[..step].contains(&ptr) {
            return Err(outside_err(label));
        }
        seen[step] = ptr;
        if let Ok(arr) = current.cast::<PyUntypedArray>()
            && (arr.is_c_contiguous() || arr.is_fortran_contiguous())
        {
            return contiguous_owner(arr, label);
        }
        let Some(base) = current.getattr_opt("base")? else {
            break;
        };
        if base.is_none() {
            break;
        }
        current = base;
    }
    if current.cast::<PyUntypedArray>().is_ok() {
        return Err(outside_err(label));
    }
    buffer_window(&current, label)
}

fn vet_array<T, D>(arr: &Bound<'_, PyArray<T, D>>) -> PyResult<()>
where
    T: Element,
    D: ndarray::Dimension,
{
    if arr.is_empty() {
        return Ok(());
    }
    reject_unaligned(arr.data(), "array")?;
    let (min_off, max_off) =
        offset_span(arr.shape(), arr.strides()).ok_or_else(|| outside_err("array"))?;
    let (start, len) = owner_window(arr.as_any(), "array")?;
    if !inside_window(
        arr.data() as usize,
        min_off,
        max_off,
        core::mem::size_of::<T>(),
        start as usize,
        len,
    ) {
        return Err(outside_err("array"));
    }
    Ok(())
}

struct CheckedArray<'py, T, D>(PyReadonlyArray<'py, T, D>)
where
    T: Element,
    D: ndarray::Dimension;

// These names are the FFI boundary. NumPy's readonly extractor is not used.
type PyReadonlyArray1<'py, T> = CheckedArray<'py, T, ndarray::Ix1>;
type PyReadonlyArray2<'py, T> = CheckedArray<'py, T, ndarray::Ix2>;

impl<'py, T, D> std::ops::Deref for CheckedArray<'py, T, D>
where
    T: Element,
    D: ndarray::Dimension,
{
    type Target = PyReadonlyArray<'py, T, D>;

    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl<'py, T, D> FromPyObject<'_, 'py> for CheckedArray<'py, T, D>
where
    T: Element,
    D: ndarray::Dimension,
{
    type Error = PyErr;

    fn extract(obj: Borrowed<'_, 'py, PyAny>) -> PyResult<Self> {
        let array = obj.cast::<PyArray<T, D>>()?;
        // `PyReadonlyArray`'s extractor calls NumPy's borrow tracker, whose
        // byte-span math overflows on a stride NumPy itself failed to reject.
        // Vet the addresses first, then borrow.
        vet_array(&array)?;
        Ok(CheckedArray(array.try_readonly()?))
    }
}

impl<'py, T, D> CheckedArray<'py, T, D>
where
    T: Element,
    D: ndarray::Dimension,
{
    /// Contiguous view. Empty arrays return an empty slice before any raw
    /// pointer is formed, including a misaligned zero-length buffer.
    fn as_slice(&self) -> PyResult<&[T]> {
        if self.0.is_empty() {
            return Ok(&[]);
        }
        if !self.0.is_contiguous() {
            return Err(PyValueError::new_err("array must be contiguous"));
        }
        reject_unaligned(self.0.data(), "array")?;
        let len = shape_product(self.0.shape())
            .ok_or_else(|| PyValueError::new_err("output size exceeds addressable storage"))?;
        let ptr = self.0.data();
        // SAFETY: the array is non-empty and contiguous, the pointer is
        // aligned, `len` is the checked shape product, and `self` stays borrowed.
        Ok(unsafe { core::slice::from_raw_parts(ptr, len) })
    }
}

fn ensure_f64_in_allocation(
    arr: &Bound<'_, PyAny>,
    data: *const f64,
    shape: &[usize],
    strides: &[isize],
    label: &str,
) -> PyResult<()> {
    let (min_off, max_off) = offset_span(shape, strides).ok_or_else(|| outside_err(label))?;
    let (start, len) = owner_window(arr, label)?;
    if !inside_window(
        data as usize,
        min_off,
        max_off,
        core::mem::size_of::<f64>(),
        start as usize,
        len,
    ) {
        return Err(outside_err(label));
    }
    Ok(())
}

fn slice_f64_1d<'a>(arr: &'a PyReadonlyArray1<'_, f64>, label: &str) -> PyResult<&'a [f64]> {
    arr.as_slice()
        .map_err(|_| PyValueError::new_err(format!("{label} must be contiguous 1D float64")))
}

fn slice_f64_2d<'a>(arr: &'a PyReadonlyArray2<'_, f64>, label: &str) -> PyResult<&'a [f64]> {
    if !arr.is_c_contiguous() {
        return Err(PyValueError::new_err(format!(
            "{label} must be C-contiguous 2D float64"
        )));
    }
    arr.as_slice()
        .map_err(|_| PyValueError::new_err(format!("{label} must be C-contiguous 2D float64")))
}

fn binary128_pairs(arr: &PyReadonlyArray2<'_, u64>, label: &str) -> PyResult<Vec<Binary128>> {
    if !arr.is_c_contiguous() || arr.shape().get(1).copied() != Some(2) {
        return Err(PyValueError::new_err(format!(
            "{label} must be a C-contiguous uint64 array of shape (n, 2)"
        )));
    }
    let raw = arr.as_slice().map_err(|_| {
        PyValueError::new_err(format!(
            "{label} must be a C-contiguous uint64 array of shape (n, 2)"
        ))
    })?;
    let mut out = Vec::with_capacity(raw.len() / 2);
    for &[lo, hi] in raw.as_chunks::<2>().0 {
        out.push(Binary128 { lo, hi });
    }
    Ok(out)
}

fn binary128_limbs(values: &[Binary128]) -> Vec<u64> {
    let mut out = Vec::with_capacity(values.len() * 2);
    for value in values {
        out.push(value.lo);
        out.push(value.hi);
    }
    out
}

fn binary128_opts(threads: u32, accumulate: u32) -> Binary128Opts {
    let mut opts = Binary128Opts::correct();
    opts.threads = threads;
    opts.accumulate = accumulate;
    opts
}

fn slice_u16_2d<'a>(arr: &'a PyReadonlyArray2<'_, u16>, label: &str) -> PyResult<&'a [u16]> {
    if !arr.is_c_contiguous() {
        return Err(PyValueError::new_err(format!(
            "{label} must be C-contiguous 2D uint16"
        )));
    }
    arr.as_slice()
        .map_err(|_| PyValueError::new_err(format!("{label} must be C-contiguous 2D uint16")))
}

fn require_len(left: usize, right: usize, message: &'static str) -> PyResult<()> {
    if left == right {
        Ok(())
    } else {
        Err(PyValueError::new_err(message))
    }
}

fn pyarray2<'py, T: Element>(
    py: Python<'py>,
    shape: (usize, usize),
    data: Vec<T>,
) -> PyResult<Bound<'py, PyArray2<T>>> {
    let arr = ndarray::Array2::from_shape_vec(shape, data)
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok(arr.into_pyarray(py))
}

fn row_major_to_col_major(row: &[f64], m: usize, k: usize) -> Vec<f64> {
    let mut col = vec![0.0_f64; m * k];
    if m == 0 || k == 0 {
        return col;
    }
    for (j, column) in col.chunks_exact_mut(m).enumerate() {
        for (i, dst) in column.iter_mut().enumerate() {
            *dst = row[i * k + j];
        }
    }
    col
}

fn col_major_to_row_major(col: &[f64], m: usize, k: usize) -> Vec<f64> {
    let mut row = vec![0.0_f64; m * k];
    if m == 0 || k == 0 {
        return row;
    }
    for (j, column) in col.chunks_exact(m).enumerate() {
        for (i, &src) in column.iter().enumerate() {
            row[i * k + j] = src;
        }
    }
    row
}

#[pyfunction]
fn py_verify_no_fp_contraction() -> bool {
    verify_no_fp_contraction()
}

#[pyfunction]
fn py_unit_roundoff() -> f64 {
    unit_roundoff()
}

#[pyfunction]
fn py_exact_fma(a: f64, b: f64, c: f64) -> f64 {
    exact_fma_ro(a, b, c)
}

#[pyfunction]
fn py_sum2(py: Python<'_>, values: PyReadonlyArray1<'_, f64>) -> PyResult<f64> {
    let data = slice_f64_1d(&values, "values")?;
    Ok(without_gil(py, data, sum2))
}

#[pyfunction]
fn py_mean2(py: Python<'_>, values: PyReadonlyArray1<'_, f64>) -> PyResult<f64> {
    let data = slice_f64_1d(&values, "values")?;
    Ok(without_gil(py, data, mean2))
}

#[pyfunction]
fn py_mean2_by(py: Python<'_>, values: PyReadonlyArray1<'_, f64>, count: f64) -> PyResult<f64> {
    let data = slice_f64_1d(&values, "values")?;
    Ok(without_gil(py, data, |data| mean2_by(data, count)))
}

fn row_kernel<'py>(
    py: Python<'py>,
    values: &PyReadonlyArray2<'_, f64>,
    body: impl FnOnce(&[f64], usize, &mut [f64]) + Send,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let rows = values.shape()[0];
    let width = values.shape()[1];
    let data = slice_f64_2d(values, "values")?;
    let mut out = vec![0.0_f64; rows];
    without_gil_mut(py, data, &mut out, |data, out| body(data, width, out));
    Ok(out.into_pyarray(py))
}

#[pyfunction]
fn py_sum2_rows<'py>(
    py: Python<'py>,
    values: PyReadonlyArray2<'_, f64>,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    row_kernel(py, &values, sum2_rows)
}

#[pyfunction]
fn py_mean2_rows<'py>(
    py: Python<'py>,
    values: PyReadonlyArray2<'_, f64>,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    row_kernel(py, &values, mean2_rows)
}

#[pyfunction]
fn py_dot2_rows<'py>(
    py: Python<'py>,
    x: PyReadonlyArray2<'_, f64>,
    y: PyReadonlyArray2<'_, f64>,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    if x.shape() != y.shape() {
        return Err(PyValueError::new_err("dot2_rows requires identical shapes"));
    }
    let rows = x.shape()[0];
    let width = x.shape()[1];
    let xs = slice_f64_2d(&x, "x")?;
    let ys = slice_f64_2d(&y, "y")?;
    let mut out = vec![0.0_f64; rows];
    without_gil_ab_mut(py, xs, ys, &mut out, |xs, ys, out| {
        dot2_rows(xs, ys, rows, width, out);
    });
    Ok(out.into_pyarray(py))
}

#[pyfunction]
fn py_repro_dot_rows<'py>(
    py: Python<'py>,
    x: PyReadonlyArray2<'_, f64>,
    y: PyReadonlyArray2<'_, f64>,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    if x.shape() != y.shape() {
        return Err(PyValueError::new_err(
            "repro_dot_rows requires identical shapes",
        ));
    }
    let rows = x.shape()[0];
    let width = x.shape()[1];
    let xs = slice_f64_2d(&x, "x")?;
    let ys = slice_f64_2d(&y, "y")?;
    let mut out = vec![0.0_f64; rows];
    without_gil_ab_mut(py, xs, ys, &mut out, |xs, ys, out| {
        repro_dot_rows(xs, ys, width, out);
    });
    Ok(out.into_pyarray(py))
}

#[pyfunction]
fn py_repro_dot_rows_broadcast<'py>(
    py: Python<'py>,
    rows: PyReadonlyArray2<'_, f64>,
    partner: PyReadonlyArray1<'_, f64>,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let count = rows.shape()[0];
    let width = rows.shape()[1];
    if partner.shape()[0] != width {
        return Err(PyValueError::new_err(
            "repro_dot rows require a partner of the row width",
        ));
    }
    let xs = slice_f64_2d(&rows, "rows")?;
    let ys = slice_f64_1d(&partner, "partner")?;
    let mut out = vec![0.0_f64; count];
    without_gil_ab_mut(py, xs, ys, &mut out, |xs, ys, out| {
        if width == 0 {
            out.fill(0.0);
            return;
        }
        for (slot, row) in out.iter_mut().zip(xs.chunks_exact(width)) {
            *slot = repro_dot(row, ys);
        }
    });
    Ok(out.into_pyarray(py))
}

#[pyfunction]
fn py_log_sum_exp_rows<'py>(
    py: Python<'py>,
    values: PyReadonlyArray2<'_, f64>,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    row_kernel(py, &values, log_sum_exp_rows)
}

#[pyfunction]
fn py_log_softmax_rows<'py>(
    py: Python<'py>,
    values: PyReadonlyArray2<'_, f64>,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let shape = values.shape();
    let (rows, width) = (shape[0], shape[1]);
    let data = slice_f64_2d(&values, "values")?;
    let mut out = vec![0.0_f64; rows * width];
    without_gil_mut(py, data, &mut out, |data, out| {
        log_softmax_rows(data, width, out);
    });
    let array = out.into_pyarray(py);
    array
        .reshape([rows, width])
        .map_err(|_| PyValueError::new_err("log_softmax_rows could not reshape the result"))
}

#[pyfunction]
fn py_sum_k(py: Python<'_>, values: PyReadonlyArray1<'_, f64>, k: usize) -> PyResult<f64> {
    let data = slice_f64_1d(&values, "values")?;
    Ok(without_gil(py, data, |data| sum_k(data, k)))
}

#[pyfunction]
#[pyo3(signature = (a, b, threads=1))]
fn py_binary128_add<'py>(
    py: Python<'py>,
    a: PyReadonlyArray2<'_, u64>,
    b: PyReadonlyArray2<'_, u64>,
    threads: u32,
) -> PyResult<Bound<'py, PyArray2<u64>>> {
    let xs = binary128_pairs(&a, "a")?;
    let ys = binary128_pairs(&b, "b")?;
    require_len(
        xs.len(),
        ys.len(),
        "a and b must have the same number of values",
    )?;
    let mut out = vec![Binary128::ZERO; xs.len()];
    binary128::add_slice(&xs, &ys, &mut out, binary128_opts(threads, 0))
        .map_err(|err| PyValueError::new_err(err.to_string()))?;
    pyarray2(py, (out.len(), 2), binary128_limbs(&out))
}

#[pyfunction]
#[pyo3(signature = (values, threads=1, accumulate=0))]
fn py_binary128_sum(
    values: PyReadonlyArray2<'_, u64>,
    threads: u32,
    accumulate: u32,
) -> PyResult<(u64, u64)> {
    let xs = binary128_pairs(&values, "values")?;
    let sum = binary128::sum(&xs, binary128_opts(threads, accumulate));
    Ok((sum.lo, sum.hi))
}

#[pyfunction]
#[pyo3(signature = (x, y, threads=1, accumulate=0))]
fn py_binary128_dot(
    x: PyReadonlyArray2<'_, u64>,
    y: PyReadonlyArray2<'_, u64>,
    threads: u32,
    accumulate: u32,
) -> PyResult<(u64, u64)> {
    let xs = binary128_pairs(&x, "x")?;
    let ys = binary128_pairs(&y, "y")?;
    require_len(
        xs.len(),
        ys.len(),
        "x and y must have the same number of values",
    )?;
    let dot = binary128::dot(&xs, &ys, binary128_opts(threads, accumulate));
    Ok((dot.lo, dot.hi))
}

#[pyfunction]
fn py_binary128_parse(text: &str) -> PyResult<(u64, u64)> {
    let Some(value) = Binary128::parse(text) else {
        return Err(PyValueError::new_err("not a binary128 literal"));
    };
    Ok((value.lo, value.hi))
}

#[pyfunction]
fn py_binary128_from_f64(value: f64) -> (u64, u64) {
    let q = Binary128::from_f64(value);
    (q.lo, q.hi)
}

#[pyfunction]
fn py_binary128_format(lo: u64, hi: u64) -> String {
    Binary128 { lo, hi }.to_decimal()
}

#[pyfunction]
fn py_dot2(
    py: Python<'_>,
    x: PyReadonlyArray1<'_, f64>,
    y: PyReadonlyArray1<'_, f64>,
) -> PyResult<f64> {
    let xs = slice_f64_1d(&x, "x")?;
    let ys = slice_f64_1d(&y, "y")?;
    require_len(xs.len(), ys.len(), "x and y must have identical lengths")?;
    Ok(without_gil2(py, xs, ys, dot2))
}

#[pyfunction]
fn py_dot2_dekker(
    py: Python<'_>,
    x: PyReadonlyArray1<'_, f64>,
    y: PyReadonlyArray1<'_, f64>,
) -> PyResult<f64> {
    let xs = slice_f64_1d(&x, "x")?;
    let ys = slice_f64_1d(&y, "y")?;
    require_len(xs.len(), ys.len(), "x and y must have identical lengths")?;
    Ok(without_gil2(py, xs, ys, dot2_dekker))
}

#[pyfunction]
fn py_dot_k(
    py: Python<'_>,
    x: PyReadonlyArray1<'_, f64>,
    y: PyReadonlyArray1<'_, f64>,
    k: usize,
) -> PyResult<f64> {
    let xs = slice_f64_1d(&x, "x")?;
    let ys = slice_f64_1d(&y, "y")?;
    require_len(xs.len(), ys.len(), "x and y must have identical lengths")?;
    Ok(without_gil2(py, xs, ys, |xs, ys| dot_k(xs, ys, k)))
}

#[pyfunction]
fn py_exact_sum(py: Python<'_>, values: PyReadonlyArray1<'_, f64>) -> PyResult<f64> {
    let data = slice_f64_1d(&values, "values")?;
    Ok(without_gil(py, data, exact_sum_f64))
}

#[pyfunction]
fn py_exact_dot(
    py: Python<'_>,
    x: PyReadonlyArray1<'_, f64>,
    y: PyReadonlyArray1<'_, f64>,
) -> PyResult<f64> {
    let xs = slice_f64_1d(&x, "x")?;
    let ys = slice_f64_1d(&y, "y")?;
    require_len(xs.len(), ys.len(), "x and y must have identical lengths")?;
    Ok(without_gil2(py, xs, ys, exact_dot_f64))
}

#[pyfunction]
fn py_gemv_dot2<'py>(
    py: Python<'py>,
    a: PyReadonlyArray2<'_, f64>,
    x: PyReadonlyArray1<'_, f64>,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let shape = a.shape();
    let (m, k) = (shape[0], shape[1]);
    let a_s = slice_f64_2d(&a, "a")?;
    let x_s = slice_f64_1d(&x, "x")?;
    if x_s.len() != k {
        return Err(PyValueError::new_err("dimension mismatch between a and x"));
    }
    let mut out = vec![0.0_f64; m];
    without_gil_ab_mut(py, a_s, x_s, &mut out, |a_s, x_s, out| {
        gemv_dot2(a_s, m, k, x_s, out);
    });
    Ok(out.into_pyarray(py))
}

#[pyfunction]
fn py_gemm_dot2<'py>(
    py: Python<'py>,
    a: PyReadonlyArray2<'_, f64>,
    b: PyReadonlyArray2<'_, f64>,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let (m, k) = (a.shape()[0], a.shape()[1]);
    let (kb, n) = (b.shape()[0], b.shape()[1]);
    if k != kb {
        return Err(PyValueError::new_err(
            "inner dimensions of a and b must match",
        ));
    }
    let len = checked_nm(m, n)?;
    let a_s = slice_f64_2d(&a, "a")?;
    let b_s = slice_f64_2d(&b, "b")?;
    let mut out = vec![0.0_f64; len];
    without_gil_ab_mut(py, a_s, b_s, &mut out, |a_s, b_s, out| {
        gemm_dot2(a_s, b_s, m, k, n, out);
    });
    pyarray2(py, (m, n), out)
}

#[pyfunction]
fn py_gemm_exact_residual<'py>(
    py: Python<'py>,
    a: PyReadonlyArray2<'_, f64>,
    b: PyReadonlyArray2<'_, f64>,
    c: PyReadonlyArray2<'_, f64>,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let (m, k) = (a.shape()[0], a.shape()[1]);
    let (kb, n) = (b.shape()[0], b.shape()[1]);
    if k != kb || c.shape() != [m, n] {
        return Err(PyValueError::new_err(
            "C must have shape (A.rows, B.cols) and A.cols must equal B.rows",
        ));
    }
    let len = m
        .checked_mul(n)
        .filter(|&x| x <= isize::MAX as usize / core::mem::size_of::<f64>())
        .ok_or_else(|| PyValueError::new_err("output size exceeds addressable storage"))?;
    // Copy before releasing the GIL: other Python code can mutate NumPy arrays.
    let a = slice_f64_2d(&a, "a")?.to_vec();
    let b = slice_f64_2d(&b, "b")?.to_vec();
    let c = slice_f64_2d(&c, "c")?.to_vec();
    let out = py
        .detach(move || {
            let mut out = vec![0.0; len];
            gemm_exact_residual(&a, &b, &c, m, k, n, &mut out).map(|()| out)
        })
        .map_err(|err| PyValueError::new_err(err.to_string()))?;
    pyarray2(py, (m, n), out)
}

#[pyfunction]
#[allow(clippy::type_complexity)]
fn py_goal_cert_gp_posterior<'py>(
    py: Python<'py>,
    k_mat: PyReadonlyArray2<'_, f64>,
    b_mat: PyReadonlyArray2<'_, f64>,
    x_mat: PyReadonlyArray2<'_, f64>,
    noise_floor: PyReadonlyArray1<'_, f64>,
    k_star_diag: PyReadonlyArray1<'_, f64>,
) -> PyResult<(
    PyArray1Bound<'py, f64>,
    PyArray1Bound<'py, f64>,
    PyArray1Bound<'py, f64>,
    PyArray1Bound<'py, f64>,
    PyArray1Bound<'py, f64>,
)> {
    let n = k_mat.shape()[0];
    if k_mat.shape()[1] != n {
        return Err(PyValueError::new_err("k_mat must be square (n, n)"));
    }
    let m_rhs = b_mat.shape()[1];
    if b_mat.shape()[0] != n || x_mat.shape() != [n, m_rhs] {
        return Err(PyValueError::new_err(
            "b_mat and x_mat must have shape (n, m_rhs) with m_rhs >= 2",
        ));
    }
    let k_vec = slice_f64_2d(&k_mat, "k_mat")?.to_vec();
    let b_vec = slice_f64_2d(&b_mat, "b_mat")?.to_vec();
    let x_vec = slice_f64_2d(&x_mat, "x_mat")?.to_vec();
    let nf_vec = slice_f64_1d(&noise_floor, "noise_floor")?.to_vec();
    let ks_vec = slice_f64_1d(&k_star_diag, "k_star_diag")?.to_vec();
    let res = py
        .detach(move || goal_cert_gp_posterior(&k_vec, &b_vec, &x_vec, &nf_vec, &ks_vec, n, m_rhs))
        .map_err(|err| PyValueError::new_err(err.to_string()))?;
    Ok((
        res.mean_center.into_pyarray(py),
        res.mean_half_width.into_pyarray(py),
        res.var_lo.into_pyarray(py),
        res.var_hi.into_pyarray(py),
        res.var_width.into_pyarray(py),
    ))
}

fn parse_exact_backend(backend: &str) -> PyResult<ExactGemmSelect> {
    match backend {
        "auto" => Ok(ExactGemmSelect::Auto),
        "bounded_limbs" => Ok(ExactGemmSelect::BoundedLimb),
        "sparse_panel" => Ok(ExactGemmSelect::SparsePanel),
        "output_lattice_crt" => Ok(ExactGemmSelect::OutputLatticeCrt),
        "output_lattice_sparse_low_byte" => Ok(ExactGemmSelect::OutputLatticeLowByte),
        _ => Err(PyValueError::new_err(
            "backend must be auto, bounded_limbs, sparse_panel, output_lattice_crt, or output_lattice_sparse_low_byte",
        )),
    }
}

fn topology_source_name(source: rgsafemath_core::TopologySource) -> &'static str {
    match source {
        rgsafemath_core::TopologySource::Hwloc => "hwloc",
        rgsafemath_core::TopologySource::Sysfs => "sysfs",
        rgsafemath_core::TopologySource::CompileTime => "compile_time",
    }
}

fn arm_key(arm: ExactGemmArm) -> &'static str {
    match arm {
        ExactGemmArm::BoundedLimb => "bounded_limb",
        ExactGemmArm::SparsePanel => "sparse_panel",
        ExactGemmArm::OutputLatticeCrt => "output_lattice_crt",
        ExactGemmArm::OutputLatticeLowByte => "output_lattice_low_byte",
    }
}

#[pyfunction]
fn py_hardware_topology(py: Python<'_>) -> PyResult<Py<PyDict>> {
    let topo = HardwareTopology::detect();
    let dict = PyDict::new(py);
    dict.set_item("source", topology_source_name(topo.source))?;
    dict.set_item("l1d_bytes", topo.l1d_bytes)?;
    dict.set_item("l2_bytes", topo.l2_bytes)?;
    dict.set_item("l3_bytes", topo.l3_bytes)?;
    dict.set_item("physical_cores", topo.physical_cores)?;
    dict.set_item("logical_cpus", topo.logical_cpus)?;
    dict.set_item("numa_nodes", topo.numa_nodes)?;
    dict.set_item("has_avx512f", topo.has_avx512f)?;
    dict.set_item("has_avx512vnni", topo.has_avx512vnni)?;
    dict.set_item("has_avx2", topo.has_avx2)?;
    dict.set_item("has_fma", topo.has_fma)?;
    dict.set_item("has_neon", topo.has_neon)?;
    dict.set_item("has_simd128", topo.has_simd128())?;
    Ok(dict.unbind())
}

#[pyfunction]
fn py_dispatcher_stats(py: Python<'_>) -> PyResult<Py<PyDict>> {
    let stats = global_dispatcher_stats();
    let (policy, beta, seed) = match stats.policy {
        DispatchPolicy::AnalyticalOnly => ("analytical", None, None),
        DispatchPolicy::BayesianLcb { beta } => ("bayesian_lcb", Some(beta), None),
        DispatchPolicy::Thompson { seed } => ("thompson", None, Some(seed)),
    };
    let arms = PyDict::new(py);
    for (index, arm) in [
        ExactGemmArm::BoundedLimb,
        ExactGemmArm::SparsePanel,
        ExactGemmArm::OutputLatticeCrt,
        ExactGemmArm::OutputLatticeLowByte,
    ]
    .into_iter()
    .enumerate()
    {
        let row = PyDict::new(py);
        row.set_item("observations", stats.observations[index])?;
        row.set_item("total_ns", stats.total_ns[index])?;
        row.set_item("selects", stats.selects[index])?;
        arms.set_item(arm_key(arm), row)?;
    }
    let dict = PyDict::new(py);
    dict.set_item("policy", policy)?;
    dict.set_item("beta", beta)?;
    dict.set_item("seed", seed)?;
    dict.set_item("arms", arms)?;
    Ok(dict.unbind())
}

#[pyfunction]
fn py_dispatcher_reset() {
    global_dispatcher_reset();
}

#[pyfunction]
#[pyo3(signature = (policy, beta = 0.25))]
fn py_dispatcher_set_policy(policy: &str, beta: f64) -> PyResult<()> {
    let parsed = match policy {
        "analytical" | "analytical_only" => DispatchPolicy::AnalyticalOnly,
        "bayesian_lcb" | "lcb" => DispatchPolicy::BayesianLcb { beta },
        "thompson" => DispatchPolicy::Thompson { seed: 0x5A17_C0DE },
        _ => {
            return Err(PyValueError::new_err(
                "policy must be analytical, bayesian_lcb, or thompson",
            ));
        }
    };
    global_dispatcher_set_policy(parsed);
    Ok(())
}

fn parse_center_mode(mode: &str) -> PyResult<CenterMode> {
    match mode {
        "zero" => Ok(CenterMode::Zero),
        "fp32" => Ok(CenterMode::Fp32),
        "fp64" => Ok(CenterMode::Fp64),
        "mean" => Ok(CenterMode::Mean),
        "mean_fp32" => Ok(CenterMode::MeanFp32),
        "mean_fp64" => Ok(CenterMode::MeanFp64),
        _ => Err(PyValueError::new_err(
            "mode must be zero, fp32, fp64, mean, mean_fp32, or mean_fp64",
        )),
    }
}

fn crt_py_err(err: rgsafemath_core::CenteredCrtError) -> PyErr {
    let msg = match err {
        rgsafemath_core::CenteredCrtError::Shape => "incompatible centered CRT shapes",
        rgsafemath_core::CenteredCrtError::RadiusExceedsBasis => {
            "centered CRT radius exceeds the modulus basis"
        }
        rgsafemath_core::CenteredCrtError::IncompatibleSplitK => {
            "incompatible centered CRT split-K partial"
        }
    };
    PyValueError::new_err(msg)
}

#[pyfunction]
#[pyo3(signature = (a, b, backend="auto"))]
fn py_exact_gemm<'py>(
    py: Python<'py>,
    a: PyReadonlyArray2<'_, f64>,
    b: PyReadonlyArray2<'_, f64>,
    backend: &str,
) -> PyResult<PyArray2Bound<'py, f64>> {
    let select = parse_exact_backend(backend)?;
    let (m, k) = (a.shape()[0], a.shape()[1]);
    let (kb, n) = (b.shape()[0], b.shape()[1]);
    if k != kb {
        return Err(PyValueError::new_err(
            "exact_gemm: A.cols must equal B.rows",
        ));
    }
    checked_nm(m, n)?;
    let a_vec = slice_f64_2d(&a, "a")?.to_vec();
    let b_vec = slice_f64_2d(&b, "b")?.to_vec();
    let vals = py
        .detach(move || exact_gemm_dispatch(&a_vec, &b_vec, m, k, n, select))
        .map_err(|err| PyValueError::new_err(err.to_string()))?;
    pyarray2(py, (m, n), vals)
}

#[pyfunction]
#[pyo3(signature = (a, b, mode="mean"))]
fn py_centered_crt_gemm_i64<'py>(
    py: Python<'py>,
    a: PyReadonlyArray2<'_, i64>,
    b: PyReadonlyArray2<'_, i64>,
    mode: &str,
) -> PyResult<(PyArray1Bound<'py, i64>, PyArray1Bound<'py, u64>, usize)> {
    let center = parse_center_mode(mode)?;
    let (m, k) = (a.shape()[0], a.shape()[1]);
    let (kb, n) = (b.shape()[0], b.shape()[1]);
    if k != kb {
        return Err(PyValueError::new_err(
            "centered_crt_gemm_i64: A.cols must equal B.rows",
        ));
    }
    checked_elems(m, n, core::mem::size_of::<i128>())?;
    if !a.is_c_contiguous() {
        return Err(PyValueError::new_err(
            "centered_crt_gemm_i64: a must be C-contiguous int64",
        ));
    }
    if !b.is_c_contiguous() {
        return Err(PyValueError::new_err(
            "centered_crt_gemm_i64: b must be C-contiguous int64",
        ));
    }
    let a_vec = a
        .as_slice()
        .map_err(|_| PyValueError::new_err("centered_crt_gemm_i64: a must be C-contiguous int64"))?
        .to_vec();
    let b_vec = b
        .as_slice()
        .map_err(|_| PyValueError::new_err("centered_crt_gemm_i64: b must be C-contiguous int64"))?
        .to_vec();
    let gemm = py
        .detach(move || centered_crt_gemm_i64(&a_vec, &b_vec, m, k, n, center))
        .map_err(crt_py_err)?;
    let mut hi = Vec::with_capacity(gemm.value.len());
    let mut lo = Vec::with_capacity(gemm.value.len());
    for value in gemm.value {
        hi.push((value >> 64) as i64);
        lo.push(value as u64);
    }
    let moduli_used = gemm.moduli_used;
    Ok((hi.into_pyarray(py), lo.into_pyarray(py), moduli_used))
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn py_goal_cert_unfinished_queries<'py>(
    py: Python<'py>,
    k_mat: PyReadonlyArray2<'_, f64>,
    b_mat: PyReadonlyArray2<'_, f64>,
    x_mat: PyReadonlyArray2<'_, f64>,
    noise_floor: PyReadonlyArray1<'_, f64>,
    k_star_diag: PyReadonlyArray1<'_, f64>,
    tau_mu: f64,
    tau_var: f64,
) -> PyResult<PyArray1Bound<'py, i64>> {
    let n = k_mat.shape()[0];
    if k_mat.shape()[1] != n {
        return Err(PyValueError::new_err("k_mat must be square (n, n)"));
    }
    let m_rhs = b_mat.shape()[1];
    if b_mat.shape()[0] != n || x_mat.shape() != [n, m_rhs] {
        return Err(PyValueError::new_err(
            "b_mat and x_mat must have shape (n, m_rhs) with m_rhs >= 2",
        ));
    }
    let k_vec = slice_f64_2d(&k_mat, "k_mat")?.to_vec();
    let b_vec = slice_f64_2d(&b_mat, "b_mat")?.to_vec();
    let x_vec = slice_f64_2d(&x_mat, "x_mat")?.to_vec();
    let nf_vec = slice_f64_1d(&noise_floor, "noise_floor")?.to_vec();
    let ks_vec = slice_f64_1d(&k_star_diag, "k_star_diag")?.to_vec();
    let res = py
        .detach(move || goal_cert_gp_posterior(&k_vec, &b_vec, &x_vec, &nf_vec, &ks_vec, n, m_rhs))
        .map_err(|err| PyValueError::new_err(err.to_string()))?;
    let idx: Vec<i64> = res
        .unfinished_queries(tau_mu, tau_var)
        .into_iter()
        .map(|j| i64::try_from(j).unwrap_or(i64::MAX))
        .collect();
    Ok(idx.into_pyarray(py))
}

type GoalRefineOut<'py> = (
    PyArray1Bound<'py, f64>,
    PyArray1Bound<'py, f64>,
    PyArray1Bound<'py, f64>,
    PyArray1Bound<'py, f64>,
    PyArray1Bound<'py, f64>,
    usize,
    usize,
    bool,
);

#[pyfunction]
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
fn py_goal_cert_pcg_refine<'py>(
    py: Python<'py>,
    k_mat: PyReadonlyArray2<'_, f64>,
    sigma2: PyReadonlyArray1<'_, f64>,
    l_mat: PyReadonlyArray2<'_, f64>,
    b_mat: PyReadonlyArray2<'_, f64>,
    k_star_star: PyReadonlyArray1<'_, f64>,
    tau_mu: f64,
    tau_var: f64,
    max_rounds: usize,
) -> PyResult<GoalRefineOut<'py>> {
    let n = k_mat.shape()[0];
    if k_mat.shape()[1] != n || l_mat.shape() != [n, n] {
        return Err(PyValueError::new_err(
            "k_mat and l_mat must be square (n, n)",
        ));
    }
    let m_rhs = b_mat.shape()[1];
    if b_mat.shape()[0] != n {
        return Err(PyValueError::new_err(
            "b_mat must have shape (n, m_rhs) with m_rhs >= 2",
        ));
    }
    let k_vec = slice_f64_2d(&k_mat, "k_mat")?.to_vec();
    let l_vec = slice_f64_2d(&l_mat, "l_mat")?.to_vec();
    let b_vec = slice_f64_2d(&b_mat, "b_mat")?.to_vec();
    let sigma_vec = slice_f64_1d(&sigma2, "sigma2")?.to_vec();
    let ks_vec = slice_f64_1d(&k_star_star, "k_star_star")?.to_vec();
    let refined = py
        .detach(move || {
            goal_cert_pcg_refine(
                &k_vec, &sigma_vec, &l_vec, &b_vec, &ks_vec, tau_mu, tau_var, max_rounds, n, m_rhs,
            )
        })
        .map_err(|err| PyValueError::new_err(err.to_string()))?;
    Ok((
        refined.bounds.mean_center.into_pyarray(py),
        refined.bounds.mean_half_width.into_pyarray(py),
        refined.bounds.var_lo.into_pyarray(py),
        refined.bounds.var_hi.into_pyarray(py),
        refined.bounds.var_width.into_pyarray(py),
        refined.rounds_used,
        refined.column_updates,
        refined.converged,
    ))
}

#[pyfunction]
#[pyo3(signature = (x, y, certified=true))]
fn py_ozaki2_dot(
    py: Python<'_>,
    x: PyReadonlyArray1<'_, f64>,
    y: PyReadonlyArray1<'_, f64>,
    certified: bool,
) -> PyResult<(f64, Option<f64>)> {
    let xs = slice_f64_1d(&x, "x")?;
    let ys = slice_f64_1d(&y, "y")?;
    require_len(xs.len(), ys.len(), "x and y must have identical lengths")?;
    let mode = if certified {
        OzakiMode::Certified
    } else {
        OzakiMode::Accurate
    };
    let (val, bnd, _) = without_gil2(py, xs, ys, |xs, ys| ozaki2_dot(xs, ys, mode));
    Ok((val, bnd))
}

#[pyfunction]
#[pyo3(signature = (a, b, certified=true))]
fn py_ozaki2_gemm<'py>(
    py: Python<'py>,
    a: PyReadonlyArray2<'_, f64>,
    b: PyReadonlyArray2<'_, f64>,
    certified: bool,
) -> PyResult<OzakiGemmOut<'py>> {
    let (m, k) = (a.shape()[0], a.shape()[1]);
    let (kb, n) = (b.shape()[0], b.shape()[1]);
    if k != kb {
        return Err(PyValueError::new_err(
            "inner dimensions of a and b must match",
        ));
    }
    checked_nm(m, n)?;
    let a_s = slice_f64_2d(&a, "a")?;
    let b_s = slice_f64_2d(&b, "b")?;
    let mode = if certified {
        OzakiMode::Certified
    } else {
        OzakiMode::Accurate
    };
    let res = without_gil2(py, a_s, b_s, |a_s, b_s| {
        ozaki2_gemm(a_s, b_s, m, k, n, mode)
    });
    let val_arr = pyarray2(py, (m, n), res.value)?;
    let bnd_arr = match res.abs_bound {
        Some(bv) => Some(pyarray2(py, (m, n), bv)?),
        None => None,
    };
    Ok((val_arr, bnd_arr))
}

#[pyfunction]
fn py_gram_upper_u64<'py>(
    py: Python<'py>,
    rows: PyReadonlyArray2<'_, u16>,
) -> PyResult<GramOut<'py, u64>> {
    let cols = rows.shape()[1];
    checked_nm(cols, cols)?;
    let s = slice_u16_2d(&rows, "rows")?;
    let (g, mags) = without_gil(py, s, |s| gram_upper_u64(s, cols));
    let g_arr = pyarray2(py, (cols, cols), g)?;
    Ok((g_arr, mags.into_pyarray(py)))
}

#[pyfunction]
fn py_gram_upper_f64_simd<'py>(
    py: Python<'py>,
    rows: PyReadonlyArray2<'_, u16>,
) -> PyResult<GramOut<'py, f64>> {
    let cols = rows.shape()[1];
    checked_nm(cols, cols)?;
    let s = slice_u16_2d(&rows, "rows")?;
    let (g, mags) = without_gil(py, s, |s| gram_upper_f64_simd(s, cols));
    let g_arr = pyarray2(py, (cols, cols), g)?;
    Ok((g_arr, mags.into_pyarray(py)))
}

#[pyfunction]
fn py_gram_upper_ozaki_ii<'py>(
    py: Python<'py>,
    rows: PyReadonlyArray2<'_, u16>,
) -> PyResult<GramOut<'py, u64>> {
    let cols = rows.shape()[1];
    checked_nm(cols, cols)?;
    let s = slice_u16_2d(&rows, "rows")?;
    let (g, mags) = without_gil(py, s, |s| gram_upper_ozaki_ii(s, cols))
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    let g_arr = pyarray2(py, (cols, cols), g)?;
    Ok((g_arr, mags.into_pyarray(py)))
}

#[pyfunction]
fn py_csr_dot2_residual<'py>(
    py: Python<'py>,
    indptr: PyReadonlyArray1<'_, usize>,
    indices: PyReadonlyArray1<'_, usize>,
    data: PyReadonlyArray1<'_, f64>,
    x: PyReadonlyArray2<'_, f64>,
    b: PyReadonlyArray2<'_, f64>,
) -> PyResult<CsrResidualOut<'py>> {
    let m = b.shape()[0];
    let rhs_cols = b.shape()[1];
    if x.shape()[1] != rhs_cols {
        return Err(PyValueError::new_err(
            "x and b must have the same number of right-hand-side columns",
        ));
    }
    if !x.is_c_contiguous() {
        return Err(PyValueError::new_err("x must be C-contiguous 2D float64"));
    }
    if !b.is_c_contiguous() {
        return Err(PyValueError::new_err("b must be C-contiguous 2D float64"));
    }
    let indptr_s = indptr
        .as_slice()
        .map_err(|_| PyValueError::new_err("indptr must be contiguous usize"))?;
    let indices_s = indices
        .as_slice()
        .map_err(|_| PyValueError::new_err("indices must be contiguous usize"))?;
    let data_s = data
        .as_slice()
        .map_err(|_| PyValueError::new_err("data must be contiguous float64"))?;
    let x_s = x
        .as_slice()
        .map_err(|_| PyValueError::new_err("x must be C-contiguous 2D float64"))?;
    let b_s = b
        .as_slice()
        .map_err(|_| PyValueError::new_err("b must be C-contiguous 2D float64"))?;
    if indptr_s.len() != m + 1 {
        return Err(PyValueError::new_err("indptr length must equal m + 1"));
    }
    if indices_s.len() != data_s.len() {
        return Err(PyValueError::new_err(
            "indices and data must have identical lengths",
        ));
    }
    let nnz = indices_s.len();
    let x_rows = x.shape()[0];
    for row in 0..m {
        let start = indptr_s[row];
        let end = indptr_s[row + 1];
        if start > end || end > nnz {
            return Err(PyValueError::new_err(
                "indptr entries must be non-decreasing and <= len(indices)",
            ));
        }
    }
    if indices_s.iter().any(|&col| col >= x_rows) {
        return Err(PyValueError::new_err(
            "column index in indices out of bounds for x",
        ));
    }
    let mut out_r = vec![0.0_f64; m * rhs_cols];
    let mut out_abs = vec![0.0_f64; m * rhs_cols];
    let ip = (indptr_s.as_ptr() as usize, indptr_s.len());
    let ix = (indices_s.as_ptr() as usize, indices_s.len());
    let dv = (data_s.as_ptr() as usize, data_s.len());
    let xv = (x_s.as_ptr() as usize, x_s.len());
    let bv = (b_s.as_ptr() as usize, b_s.len());
    let r_addr = out_r.as_mut_ptr() as usize;
    let a_addr = out_abs.as_mut_ptr() as usize;
    let n_out = out_r.len();
    py.detach(move || {
        // SAFETY: NumPy inputs stay borrowed by the caller. Output vecs are
        // written only inside this closure and read after the GIL returns.
        let indptr = unsafe { ref_at::<usize>(ip.0, ip.1) };
        let indices = unsafe { ref_at::<usize>(ix.0, ix.1) };
        let data = unsafe { ref_at::<f64>(dv.0, dv.1) };
        let x = unsafe { ref_at::<f64>(xv.0, xv.1) };
        let b = unsafe { ref_at::<f64>(bv.0, bv.1) };
        let out_r = unsafe { mut_at::<f64>(r_addr, n_out) };
        let out_abs = unsafe { mut_at::<f64>(a_addr, n_out) };
        csr_dot2_residual(
            indptr,
            indices,
            data,
            x,
            b,
            m,
            rhs_cols,
            out_r,
            Some(out_abs),
        );
    });
    let r_arr = pyarray2(py, (m, rhs_cols), out_r)?;
    let a_arr = pyarray2(py, (m, rhs_cols), out_abs)?;
    Ok((r_arr, a_arr))
}

#[pyfunction]
fn py_ln_certified(x: f64) -> f64 {
    ln_certified(x)
}

#[pyfunction]
fn py_ln_fast(x: f64) -> f64 {
    ln_fast(x)
}

#[pyfunction]
fn py_ln1p_certified(t: f64) -> f64 {
    ln1p_certified(t)
}

#[pyfunction]
fn py_log2_certified(x: f64) -> f64 {
    log2_certified(x)
}

#[pyfunction]
fn py_log10_certified(x: f64) -> f64 {
    log10_certified(x)
}

#[pyfunction]
fn py_exp_certified(x: f64) -> f64 {
    exp_certified(x)
}

#[pyfunction]
fn py_expm1_certified(x: f64) -> f64 {
    expm1_certified(x)
}

#[pyfunction]
fn py_atan_certified(x: f64) -> f64 {
    atan_certified(x)
}

#[pyfunction]
fn py_half_minus_atan_over_pi(t: f64) -> f64 {
    half_minus_atan_over_pi(t)
}

#[pyfunction]
fn py_one_minus_sum(py: Python<'_>, probs: PyReadonlyArray1<'_, f64>) -> PyResult<f64> {
    let ps = slice_f64_1d(&probs, "probs")?;
    Ok(without_gil(py, ps, one_minus_sum))
}

#[pyfunction]
fn py_erfcx_certified(x: f64) -> f64 {
    erfcx_certified(x)
}

#[pyfunction]
fn py_erfcx_deriv_certified(x: f64) -> f64 {
    erfcx_deriv_certified(x)
}

#[pyfunction]
fn py_erfc_certified(x: f64) -> f64 {
    erfc_certified(x)
}

#[pyfunction]
fn py_erf_certified(x: f64) -> f64 {
    erf_certified(x)
}

#[pyfunction]
fn py_lambert_w0_certified(z: f64) -> f64 {
    lambert_w0_certified(z)
}

#[pyfunction]
fn py_lambert_wm1_certified(z: f64) -> f64 {
    lambert_wm1_certified(z)
}

#[pyfunction]
fn py_phi1_certified(x: f64) -> f64 {
    phi1_certified(x)
}

#[pyfunction]
fn py_phi2_certified(x: f64) -> f64 {
    phi2_certified(x)
}

#[pyfunction]
fn py_sinpi_certified(x: f64) -> f64 {
    sinpi_certified(x)
}

#[pyfunction]
fn py_cospi_certified(x: f64) -> f64 {
    cospi_certified(x)
}

#[pyfunction]
fn py_log_add_exp_certified(a: f64, b: f64) -> f64 {
    log_add_exp_certified(a, b)
}

#[pyfunction]
fn py_log_sum_exp_certified(py: Python<'_>, xs: PyReadonlyArray1<'_, f64>) -> PyResult<f64> {
    let data = slice_f64_1d(&xs, "xs")?;
    Ok(without_gil(py, data, log_sum_exp_certified))
}

#[pyfunction]
fn py_repro_sum(py: Python<'_>, xs: PyReadonlyArray1<'_, f64>) -> PyResult<f64> {
    let data = slice_f64_1d(&xs, "xs")?;
    Ok(without_gil(py, data, repro_sum))
}

#[pyfunction]
fn py_repro_dot(
    py: Python<'_>,
    x: PyReadonlyArray1<'_, f64>,
    y: PyReadonlyArray1<'_, f64>,
) -> PyResult<f64> {
    let xs = slice_f64_1d(&x, "x")?;
    let ys = slice_f64_1d(&y, "y")?;
    require_len(xs.len(), ys.len(), "x and y must have identical lengths")?;
    Ok(without_gil2(py, xs, ys, repro_dot))
}

#[pyfunction]
fn py_sum_f16(py: Python<'_>, bits: PyReadonlyArray1<'_, u16>) -> PyResult<f64> {
    let s = bits
        .as_slice()
        .map_err(|_| PyValueError::new_err("bits must be contiguous uint16"))?;
    Ok(without_gil(py, s, sum_f16_certified))
}

#[pyfunction]
fn py_sum_bf16(py: Python<'_>, bits: PyReadonlyArray1<'_, u16>) -> PyResult<f64> {
    let s = bits
        .as_slice()
        .map_err(|_| PyValueError::new_err("bits must be contiguous uint16"))?;
    Ok(without_gil(py, s, sum_bf16_certified))
}

#[pyfunction]
fn py_repro_sum_f16(py: Python<'_>, bits: PyReadonlyArray1<'_, u16>) -> PyResult<f64> {
    let s = bits
        .as_slice()
        .map_err(|_| PyValueError::new_err("bits must be contiguous uint16"))?;
    Ok(without_gil(py, s, repro_sum_f16))
}

#[pyfunction]
fn py_repro_sum_bf16(py: Python<'_>, bits: PyReadonlyArray1<'_, u16>) -> PyResult<f64> {
    let s = bits
        .as_slice()
        .map_err(|_| PyValueError::new_err("bits must be contiguous uint16"))?;
    Ok(without_gil(py, s, repro_sum_bf16))
}

#[pyfunction]
fn py_dot_f16(
    py: Python<'_>,
    a: PyReadonlyArray1<'_, u16>,
    b: PyReadonlyArray1<'_, u16>,
) -> PyResult<f64> {
    let as_ = a
        .as_slice()
        .map_err(|_| PyValueError::new_err("a must be contiguous uint16"))?;
    let bs = b
        .as_slice()
        .map_err(|_| PyValueError::new_err("b must be contiguous uint16"))?;
    require_len(as_.len(), bs.len(), "a and b must have identical lengths")?;
    Ok(without_gil2(py, as_, bs, dot_f16_certified))
}

#[pyfunction]
fn py_dot_bf16(
    py: Python<'_>,
    a: PyReadonlyArray1<'_, u16>,
    b: PyReadonlyArray1<'_, u16>,
) -> PyResult<f64> {
    let as_ = a
        .as_slice()
        .map_err(|_| PyValueError::new_err("a must be contiguous uint16"))?;
    let bs = b
        .as_slice()
        .map_err(|_| PyValueError::new_err("b must be contiguous uint16"))?;
    require_len(as_.len(), bs.len(), "a and b must have identical lengths")?;
    Ok(without_gil2(py, as_, bs, dot_bf16_certified))
}

#[pyfunction]
fn py_gemm_f16<'py>(
    py: Python<'py>,
    a: PyReadonlyArray2<'_, u16>,
    b: PyReadonlyArray2<'_, u16>,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let (m, k) = (a.shape()[0], a.shape()[1]);
    let (kb, n) = (b.shape()[0], b.shape()[1]);
    if k != kb {
        return Err(PyValueError::new_err(
            "inner dimensions of a and b must match",
        ));
    }
    let len = checked_nm(m, n)?;
    let a_s = slice_u16_2d(&a, "a")?;
    let b_s = slice_u16_2d(&b, "b")?;
    let mut out = vec![0.0_f64; len];
    without_gil_ab_mut_t(py, a_s, b_s, &mut out, |a_s, b_s, out| {
        gemm_f16_certified(a_s, b_s, m, k, n, out);
    });
    pyarray2(py, (m, n), out)
}

#[pyfunction]
fn py_gemm_bf16<'py>(
    py: Python<'py>,
    a: PyReadonlyArray2<'_, u16>,
    b: PyReadonlyArray2<'_, u16>,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let (m, k) = (a.shape()[0], a.shape()[1]);
    let (kb, n) = (b.shape()[0], b.shape()[1]);
    if k != kb {
        return Err(PyValueError::new_err(
            "inner dimensions of a and b must match",
        ));
    }
    let len = checked_nm(m, n)?;
    let a_s = slice_u16_2d(&a, "a")?;
    let b_s = slice_u16_2d(&b, "b")?;
    let mut out = vec![0.0_f64; len];
    without_gil_ab_mut_t(py, a_s, b_s, &mut out, |a_s, b_s, out| {
        gemm_bf16_certified(a_s, b_s, m, k, n, out);
    });
    pyarray2(py, (m, n), out)
}

fn map_slice<'py>(
    py: Python<'py>,
    xs: &PyReadonlyArray1<'_, f64>,
    kernel: fn(&[f64], &mut [f64]),
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let data = slice_f64_1d(xs, "xs")?;
    let mut out = vec![0.0_f64; data.len()];
    without_gil_mut(py, data, &mut out, kernel);
    Ok(out.into_pyarray(py))
}

#[pyfunction]
fn py_exp_certified_slice<'py>(
    py: Python<'py>,
    xs: PyReadonlyArray1<'_, f64>,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    map_slice(py, &xs, exp_certified_slice)
}

#[pyfunction]
fn py_ln_certified_slice<'py>(
    py: Python<'py>,
    xs: PyReadonlyArray1<'_, f64>,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    map_slice(py, &xs, ln_certified_slice)
}

#[pyfunction]
fn py_expm1_certified_slice<'py>(
    py: Python<'py>,
    xs: PyReadonlyArray1<'_, f64>,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    map_slice(py, &xs, expm1_certified_slice)
}

#[pyfunction]
fn py_expm1_certified_slice_parallel<'py>(
    py: Python<'py>,
    xs: PyReadonlyArray1<'_, f64>,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    map_slice(py, &xs, expm1_certified_slice_parallel)
}

#[pyfunction]
fn py_ln1p_certified_slice<'py>(
    py: Python<'py>,
    xs: PyReadonlyArray1<'_, f64>,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    map_slice(py, &xs, ln1p_certified_slice)
}

#[pyfunction]
fn py_ln1p_certified_slice_parallel<'py>(
    py: Python<'py>,
    xs: PyReadonlyArray1<'_, f64>,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    map_slice(py, &xs, ln1p_certified_slice_parallel)
}

#[pyfunction]
fn py_atan_certified_slice<'py>(
    py: Python<'py>,
    xs: PyReadonlyArray1<'_, f64>,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    map_slice(py, &xs, atan_certified_slice)
}

#[pyfunction]
fn py_atan_certified_slice_parallel<'py>(
    py: Python<'py>,
    xs: PyReadonlyArray1<'_, f64>,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    map_slice(py, &xs, atan_certified_slice_parallel)
}

#[pyfunction]
fn py_asin_certified_slice<'py>(
    py: Python<'py>,
    xs: PyReadonlyArray1<'_, f64>,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    map_slice(py, &xs, asin_certified_slice)
}

#[pyfunction]
fn py_asin_certified_slice_parallel<'py>(
    py: Python<'py>,
    xs: PyReadonlyArray1<'_, f64>,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    map_slice(py, &xs, asin_certified_slice_parallel)
}

#[pyfunction]
fn py_acos_certified_slice<'py>(
    py: Python<'py>,
    xs: PyReadonlyArray1<'_, f64>,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    map_slice(py, &xs, acos_certified_slice)
}

#[pyfunction]
fn py_acos_certified_slice_parallel<'py>(
    py: Python<'py>,
    xs: PyReadonlyArray1<'_, f64>,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    map_slice(py, &xs, acos_certified_slice_parallel)
}

#[pyfunction]
fn py_erf_certified_slice<'py>(
    py: Python<'py>,
    xs: PyReadonlyArray1<'_, f64>,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    map_slice(py, &xs, erf_certified_slice)
}

#[pyfunction]
fn py_erf_certified_slice_parallel<'py>(
    py: Python<'py>,
    xs: PyReadonlyArray1<'_, f64>,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    map_slice(py, &xs, erf_certified_slice_parallel)
}

#[pyfunction]
fn py_erfc_certified_slice<'py>(
    py: Python<'py>,
    xs: PyReadonlyArray1<'_, f64>,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    map_slice(py, &xs, erfc_certified_slice)
}

#[pyfunction]
fn py_erfc_certified_slice_parallel<'py>(
    py: Python<'py>,
    xs: PyReadonlyArray1<'_, f64>,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    map_slice(py, &xs, erfc_certified_slice_parallel)
}

#[pyfunction]
fn py_atan2_certified_slice<'py>(
    py: Python<'py>,
    ys: PyReadonlyArray1<'_, f64>,
    xs: PyReadonlyArray1<'_, f64>,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let ys = slice_f64_1d(&ys, "ys")?;
    let xs = slice_f64_1d(&xs, "xs")?;
    require_len(ys.len(), xs.len(), "ys and xs must have identical lengths")?;
    let mut out = vec![0.0_f64; ys.len()];
    without_gil_ab_mut(py, ys, xs, &mut out, atan2_certified_slice);
    Ok(out.into_pyarray(py))
}

#[pyfunction]
fn py_atan2_certified_slice_parallel<'py>(
    py: Python<'py>,
    ys: PyReadonlyArray1<'_, f64>,
    xs: PyReadonlyArray1<'_, f64>,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let ys = slice_f64_1d(&ys, "ys")?;
    let xs = slice_f64_1d(&xs, "xs")?;
    require_len(ys.len(), xs.len(), "ys and xs must have identical lengths")?;
    let mut out = vec![0.0_f64; ys.len()];
    without_gil_ab_mut(py, ys, xs, &mut out, atan2_certified_slice_parallel);
    Ok(out.into_pyarray(py))
}

#[pyfunction]
fn py_ln_fast_slice<'py>(
    py: Python<'py>,
    xs: PyReadonlyArray1<'_, f64>,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    map_slice(py, &xs, ln_fast_slice)
}

#[pyfunction]
fn py_erfcx_certified_slice<'py>(
    py: Python<'py>,
    xs: PyReadonlyArray1<'_, f64>,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    map_slice(py, &xs, erfcx_certified_slice)
}

#[pyfunction]
fn py_erfcx_deriv_certified_slice<'py>(
    py: Python<'py>,
    xs: PyReadonlyArray1<'_, f64>,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    map_slice(py, &xs, erfcx_deriv_certified_slice)
}

#[pyfunction]
fn py_erfcx_deriv_slice<'py>(
    py: Python<'py>,
    xs: PyReadonlyArray1<'_, f64>,
    ys: PyReadonlyArray1<'_, f64>,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let xs = slice_f64_1d(&xs, "xs")?;
    let ys = slice_f64_1d(&ys, "ys")?;
    require_len(xs.len(), ys.len(), "xs and ys must have identical lengths")?;
    let mut out = vec![0.0_f64; xs.len()];
    without_gil_ab_mut(py, xs, ys, &mut out, erfcx_deriv_slice);
    Ok(out.into_pyarray(py))
}

#[pyfunction]
fn py_phi1_certified_slice<'py>(
    py: Python<'py>,
    xs: PyReadonlyArray1<'_, f64>,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    map_slice(py, &xs, phi1_certified_slice)
}

#[pyfunction]
fn py_phi2_certified_slice<'py>(
    py: Python<'py>,
    xs: PyReadonlyArray1<'_, f64>,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    map_slice(py, &xs, phi2_certified_slice)
}

#[pyfunction]
fn py_sinpi_certified_slice<'py>(
    py: Python<'py>,
    xs: PyReadonlyArray1<'_, f64>,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    map_slice(py, &xs, sinpi_certified_slice)
}

#[pyfunction]
fn py_cospi_certified_slice<'py>(
    py: Python<'py>,
    xs: PyReadonlyArray1<'_, f64>,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    map_slice(py, &xs, cospi_certified_slice)
}

#[pyfunction]
fn py_sincospi_certified(x: f64) -> (f64, f64) {
    sincospi_certified(x)
}

#[pyfunction]
fn py_sincospi_certified_slice<'py>(
    py: Python<'py>,
    xs: PyReadonlyArray1<'_, f64>,
) -> PyResult<PairArray1Out<'py>> {
    map_pair_slice(py, &xs, sincospi_certified_slice)
}

/// Runs a slice kernel with two results per element without the interpreter lock.
fn map_pair_slice<'py>(
    py: Python<'py>,
    xs: &PyReadonlyArray1<'_, f64>,
    kernel: fn(&[f64], &mut [f64], &mut [f64]),
) -> PyResult<PairArray1Out<'py>> {
    let data = slice_f64_1d(xs, "xs")?;
    let n = data.len();
    let mut s_out = vec![0.0_f64; n];
    let mut c_out = vec![0.0_f64; n];
    let in_addr = data.as_ptr() as usize;
    let s_addr = s_out.as_mut_ptr() as usize;
    let c_addr = c_out.as_mut_ptr() as usize;
    py.detach(move || {
        // SAFETY: `data` stays borrowed by the caller. Both outputs are exclusive.
        let xs = unsafe { ref_at(in_addr, n) };
        let s_dst = unsafe { mut_at(s_addr, n) };
        let c_dst = unsafe { mut_at(c_addr, n) };
        kernel(xs, s_dst, c_dst);
    });
    Ok((s_out.into_pyarray(py), c_out.into_pyarray(py)))
}

#[pyfunction]
fn py_sinhc_pair_certified(x: f64) -> (f64, f64) {
    sinhc_pair_certified(x)
}

#[pyfunction]
fn py_sin_certified(x: f64) -> f64 {
    sin_certified(x)
}

#[pyfunction]
fn py_cos_certified(x: f64) -> f64 {
    cos_certified(x)
}

#[pyfunction]
fn py_tan_certified(x: f64) -> f64 {
    tan_certified(x)
}

#[pyfunction]
fn py_sinh_certified(x: f64) -> f64 {
    sinh_certified(x)
}

#[pyfunction]
fn py_cosh_certified(x: f64) -> f64 {
    cosh_certified(x)
}

#[pyfunction]
fn py_tanh_certified(x: f64) -> f64 {
    tanh_certified(x)
}

#[pyfunction]
fn py_asinh_certified(x: f64) -> f64 {
    asinh_certified(x)
}

#[pyfunction]
fn py_acosh_certified(x: f64) -> f64 {
    acosh_certified(x)
}

#[pyfunction]
fn py_atanh_certified(x: f64) -> f64 {
    atanh_certified(x)
}

#[pyfunction]
fn py_cbrt_certified(x: f64) -> f64 {
    cbrt_certified(x)
}

#[pyfunction]
fn py_pow_certified(x: f64, y: f64) -> f64 {
    pow_certified(x, y)
}

#[pyfunction]
fn py_hypot_certified(x: f64, y: f64) -> f64 {
    hypot_certified(x, y)
}

#[pyfunction]
fn py_sincos_certified(x: f64) -> (f64, f64) {
    sincos_certified(x)
}

#[pyfunction]
fn py_sinhcosh_certified(x: f64) -> (f64, f64) {
    sinhcosh_certified(x)
}

#[pyfunction]
fn py_sin_certified_slice<'py>(
    py: Python<'py>,
    xs: PyReadonlyArray1<'_, f64>,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    map_slice(py, &xs, sin_certified_slice)
}

#[pyfunction]
fn py_cos_certified_slice<'py>(
    py: Python<'py>,
    xs: PyReadonlyArray1<'_, f64>,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    map_slice(py, &xs, cos_certified_slice)
}

#[pyfunction]
fn py_sinh_certified_slice<'py>(
    py: Python<'py>,
    xs: PyReadonlyArray1<'_, f64>,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    map_slice(py, &xs, sinh_certified_slice)
}

#[pyfunction]
fn py_cosh_certified_slice<'py>(
    py: Python<'py>,
    xs: PyReadonlyArray1<'_, f64>,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    map_slice(py, &xs, cosh_certified_slice)
}

#[pyfunction]
fn py_tanh_certified_slice<'py>(
    py: Python<'py>,
    xs: PyReadonlyArray1<'_, f64>,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    map_slice(py, &xs, tanh_certified_slice)
}

#[pyfunction]
fn py_sincos_certified_slice<'py>(
    py: Python<'py>,
    xs: PyReadonlyArray1<'_, f64>,
) -> PyResult<PairArray1Out<'py>> {
    map_pair_slice(py, &xs, sincos_certified_slice)
}

#[pyfunction]
fn py_sinhcosh_certified_slice<'py>(
    py: Python<'py>,
    xs: PyReadonlyArray1<'_, f64>,
) -> PyResult<PairArray1Out<'py>> {
    map_pair_slice(py, &xs, sinhcosh_certified_slice)
}

#[pyfunction]
fn py_ldexp_f64(x: f64, exp: i32) -> f64 {
    ldexp_f64(x, exp)
}

#[pyfunction]
fn py_atan2_certified(y: f64, x: f64) -> f64 {
    atan2_certified(y, x)
}

#[pyfunction]
fn py_asin_certified(x: f64) -> f64 {
    asin_certified(x)
}

#[pyfunction]
fn py_acos_certified(x: f64) -> f64 {
    acos_certified(x)
}

#[pyfunction]
fn py_blue_norm2(py: Python<'_>, x: PyReadonlyArray1<'_, f64>) -> PyResult<f64> {
    let data = slice_f64_1d(&x, "x")?;
    Ok(without_gil(py, data, blue_norm2))
}

#[pyfunction]
fn py_blue_norm2_rows<'py>(
    py: Python<'py>,
    x: PyReadonlyArray2<'_, f64>,
) -> PyResult<PyArray1Bound<'py, f64>> {
    let rows = x.shape()[0];
    let width = x.shape()[1];
    if width == 0 {
        return Err(PyValueError::new_err("the row width must be positive"));
    }
    let data = slice_f64_2d(&x, "x")?;
    let norms = without_gil(py, data, |values| {
        let mut out = vec![0.0_f64; rows];
        rgsafemath_core::blue_norm2_rows(values, rows, width, &mut out);
        out
    });
    Ok(norms.into_pyarray(py))
}

#[pyfunction]
fn py_angle_rad(
    py: Python<'_>,
    x: PyReadonlyArray1<'_, f64>,
    y: PyReadonlyArray1<'_, f64>,
) -> PyResult<f64> {
    let xs = slice_f64_1d(&x, "x")?;
    let ys = slice_f64_1d(&y, "y")?;
    require_len(xs.len(), ys.len(), "x and y must have identical lengths")?;
    Ok(without_gil2(py, xs, ys, angle_rad))
}

#[pyfunction]
fn py_angle_rad_with_norms(
    py: Python<'_>,
    x: PyReadonlyArray1<'_, f64>,
    y: PyReadonlyArray1<'_, f64>,
) -> PyResult<(f64, f64, f64)> {
    let xs = slice_f64_1d(&x, "x")?;
    let ys = slice_f64_1d(&y, "y")?;
    require_len(xs.len(), ys.len(), "x and y must have identical lengths")?;
    Ok(without_gil2(py, xs, ys, angle_rad_with_norms))
}

#[pyfunction]
fn py_acute_angle_rad(
    py: Python<'_>,
    x: PyReadonlyArray1<'_, f64>,
    y: PyReadonlyArray1<'_, f64>,
) -> PyResult<f64> {
    let xs = slice_f64_1d(&x, "x")?;
    let ys = slice_f64_1d(&y, "y")?;
    require_len(xs.len(), ys.len(), "x and y must have identical lengths")?;
    Ok(without_gil2(py, xs, ys, acute_angle_rad))
}

#[pyfunction]
fn py_acute_angle_rad_with_norms(
    py: Python<'_>,
    x: PyReadonlyArray1<'_, f64>,
    y: PyReadonlyArray1<'_, f64>,
) -> PyResult<(f64, f64, f64)> {
    let xs = slice_f64_1d(&x, "x")?;
    let ys = slice_f64_1d(&y, "y")?;
    require_len(xs.len(), ys.len(), "x and y must have identical lengths")?;
    Ok(without_gil2(py, xs, ys, acute_angle_rad_with_norms))
}

#[pyfunction]
fn py_subspace_angles_rad<'py>(
    py: Python<'py>,
    q_a: PyReadonlyArray2<'_, f64>,
    q_b: PyReadonlyArray2<'_, f64>,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let a_s = slice_f64_2d(&q_a, "q_a")?;
    let b_s = slice_f64_2d(&q_b, "q_b")?;
    let (m, pa) = (q_a.shape()[0], q_a.shape()[1]);
    let (mb, pb) = (q_b.shape()[0], q_b.shape()[1]);
    if m != mb {
        return Err(PyValueError::new_err(
            "q_a and q_b must have the same number of rows",
        ));
    }
    if m != 0 && pa != 0 && pb != 0 {
        checked_nm(pa, pb)?;
        checked_nm(m, pa.max(pb))?;
    }
    let angles = without_gil2(py, a_s, b_s, |a_s, b_s| {
        let a_col = row_major_to_col_major(a_s, m, pa);
        let b_col = row_major_to_col_major(b_s, m, pb);
        subspace_angles_rad(&a_col, &b_col, m, pa, pb)
    });
    Ok(angles.into_pyarray(py))
}

#[pyfunction]
fn py_log1mexp(a: f64) -> f64 {
    log1mexp(a)
}

/// Defines the binary64 and the binary32 function of one slice kernel.
macro_rules! sigmoid_functions {
    ($wide:ident, $wide_kernel:ident, $single:ident, $single_kernel:ident) => {
        #[pyfunction]
        fn $wide<'py>(
            py: Python<'py>,
            xs: PyReadonlyArray1<'_, f64>,
        ) -> PyResult<Bound<'py, PyArray1<f64>>> {
            map_slice(py, &xs, $wide_kernel)
        }

        #[pyfunction]
        fn $single<'py>(
            py: Python<'py>,
            xs: PyReadonlyArray1<'_, f32>,
        ) -> PyResult<Bound<'py, PyArray1<f32>>> {
            let data = xs
                .as_slice()
                .map_err(|_| PyValueError::new_err("xs must be contiguous 1D float32"))?;
            let out = without_gil(py, data, |data| {
                let mut out = vec![0.0_f32; data.len()];
                $single_kernel(data, &mut out);
                out
            });
            Ok(out.into_pyarray(py))
        }
    };
}

sigmoid_functions!(
    py_log_sigmoid_slice,
    log_sigmoid_certified_slice,
    py_log_sigmoid_f32_slice,
    log_sigmoid_f32_slice
);
sigmoid_functions!(
    py_sigmoid_slice,
    sigmoid_certified_slice,
    py_sigmoid_f32_slice,
    sigmoid_f32_slice
);

#[pyfunction]
fn py_log1mexp_slice<'py>(
    py: Python<'py>,
    xs: PyReadonlyArray1<'_, f64>,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    map_slice(py, &xs, log1mexp_slice)
}

#[pyfunction]
fn py_log_sinh_positive(x: f64) -> f64 {
    log_sinh_positive(x)
}

#[pyfunction]
fn py_asinc_certified(x: f64) -> f64 {
    asinc_certified(x)
}

#[pyfunction]
fn py_asinc_deriv_certified(x: f64) -> f64 {
    asinc_deriv_certified(x)
}

#[pyfunction]
fn py_fast_acc_sum(py: Python<'_>, xs: PyReadonlyArray1<'_, f64>) -> PyResult<f64> {
    let data = slice_f64_1d(&xs, "xs")?;
    Ok(without_gil(py, data, fast_acc_sum))
}

#[pyfunction]
fn py_exact_sum_sign(py: Python<'_>, xs: PyReadonlyArray1<'_, f64>) -> PyResult<i8> {
    let data = slice_f64_1d(&xs, "xs")?;
    Ok(without_gil(py, data, exact_sum_sign))
}

#[pyfunction]
fn py_fab_sum(py: Python<'_>, xs: PyReadonlyArray1<'_, f64>, block_size: usize) -> PyResult<f64> {
    let data = slice_f64_1d(&xs, "xs")?;
    Ok(without_gil(py, data, |data| fab_sum(data, block_size)))
}

#[pyfunction]
fn py_welford_stats(
    py: Python<'_>,
    xs: PyReadonlyArray1<'_, f64>,
) -> PyResult<(u64, f64, f64, f64, f64)> {
    let data = slice_f64_1d(&xs, "xs")?;
    let st = without_gil(py, data, welford_stats);
    Ok((
        st.count,
        st.mean,
        st.m2,
        st.variance_pop(),
        st.variance_sample(),
    ))
}

#[pyfunction]
fn py_chan_merge(
    a_count: u64,
    a_mean: f64,
    a_m2: f64,
    b_count: u64,
    b_mean: f64,
    b_m2: f64,
) -> (u64, f64, f64) {
    let merged = chan_merge(
        WelfordState {
            count: a_count,
            mean: a_mean,
            m2: a_m2,
        },
        WelfordState {
            count: b_count,
            mean: b_mean,
            m2: b_m2,
        },
    );
    (merged.count, merged.mean, merged.m2)
}

#[pyfunction]
fn py_ruiz_equilibrate<'py>(
    py: Python<'py>,
    a: PyReadonlyArray2<'_, f64>,
    max_iters: usize,
    tol: f64,
) -> PyResult<RuizOut<'py>> {
    let data = slice_f64_2d(&a, "a")?;
    let (m, n) = (a.shape()[0], a.shape()[1]);
    let mut owned = data.to_vec();
    let (eq, dr, dc, iters) = py.detach(move || {
        let (dr, dc, iters) = ruiz_equilibrate_with_iters(&mut owned, m, n, max_iters, tol);
        (owned, dr, dc, iters)
    });
    Ok((
        pyarray2(py, (m, n), eq)?,
        dr.into_pyarray(py),
        dc.into_pyarray(py),
        iters,
    ))
}

#[pyfunction]
fn py_solve_quadratic_real(a: f64, b: f64, c: f64) -> Option<(f64, f64)> {
    solve_quadratic_real(a, b, c)
}

#[pyfunction]
fn py_kahan_triangle_area(a: f64, b: f64, c: f64) -> f64 {
    kahan_triangle_area(a, b, c)
}

#[pyfunction]
fn py_comp_horner(py: Python<'_>, coeffs: PyReadonlyArray1<'_, f64>, x: f64) -> PyResult<f64> {
    let data = slice_f64_1d(&coeffs, "coeffs")?;
    Ok(without_gil(py, data, |data| comp_horner(data, x)))
}

#[pyfunction]
fn py_comp_clenshaw(
    py: Python<'_>,
    coeffs: PyReadonlyArray1<'_, f64>,
    x: f64,
) -> PyResult<(f64, f64)> {
    let data = slice_f64_1d(&coeffs, "coeffs")?;
    Ok(without_gil(py, data, |data| comp_clenshaw(data, x)))
}

#[pyfunction]
fn py_robust_complex_div(ar: f64, ai: f64, br: f64, bi: f64) -> (f64, f64) {
    robust_complex_div(ar, ai, br, bi)
}

#[pyfunction]
fn py_safe_givens(f: f64, g: f64) -> (f64, f64, f64) {
    safe_givens(f, g)
}

#[pyfunction]
fn py_mgs2_reorthogonalize<'py>(
    py: Python<'py>,
    q: PyReadonlyArray2<'_, f64>,
) -> PyResult<(Bound<'py, PyArray2<f64>>, usize)> {
    let data = slice_f64_2d(&q, "q")?;
    let (m, k) = (q.shape()[0], q.shape()[1]);
    let owned = data.to_vec();
    let (row, rank) = py.detach(move || {
        let mut col = row_major_to_col_major(&owned, m, k);
        let rank = mgs2_reorthogonalize(&mut col, m, k);
        (col_major_to_row_major(&col, m, k), rank)
    });
    Ok((pyarray2(py, (m, k), row)?, rank))
}

fn map_gev(err: ExactGevError) -> PyErr {
    match err {
        ExactGevError::PivotBreakdown(_) => {
            PyRuntimeError::new_err(format!("pivot breakdown: {err}"))
        }
        ExactGevError::NotConverged => PyRuntimeError::new_err(err.to_string()),
        _ => PyValueError::new_err(err.to_string()),
    }
}

fn checked_elems(rows: usize, cols: usize, elem: usize) -> PyResult<usize> {
    rows.checked_mul(cols)
        .filter(|&len| len <= isize::MAX as usize / elem)
        .ok_or_else(|| PyValueError::new_err("output size exceeds addressable storage"))
}

fn checked_nm(n: usize, m: usize) -> PyResult<usize> {
    checked_elems(n, m, core::mem::size_of::<f64>())
}

fn strides_are_aligned(strides: &[isize]) -> bool {
    let item = core::mem::size_of::<f64>() as isize;
    strides.iter().all(|stride| stride % item == 0)
}

fn reject_nonfinite(data: &[f64], label: &str) -> PyResult<()> {
    if data.iter().any(|value| !value.is_finite()) {
        Err(PyValueError::new_err(format!("{label} must be finite")))
    } else {
        Ok(())
    }
}

fn owned_row_major_f64_1d(arr: &PyReadonlyArray1<'_, f64>, label: &str) -> PyResult<Vec<f64>> {
    if arr.is_empty() {
        return Ok(Vec::new());
    }
    if !strides_are_aligned(arr.strides()) {
        return Err(PyValueError::new_err(format!(
            "{label} strides are not a multiple of the float64 size"
        )));
    }
    let n = arr.shape()[0];
    reject_unaligned(arr.data(), label)?;
    ensure_f64_in_allocation(arr.as_any(), arr.data(), arr.shape(), arr.strides(), label)?;
    let view = arr.as_array();
    let standard = view.as_standard_layout();
    let slice = standard
        .as_slice()
        .ok_or_else(|| PyValueError::new_err(format!("{label} must be a 1D float64 array")))?;
    if slice.len() != n {
        return Err(PyValueError::new_err(format!(
            "{label} storage length does not match its shape"
        )));
    }
    reject_nonfinite(slice, label)?;
    Ok(slice.to_vec())
}

fn owned_row_major_f64_2d(arr: &PyReadonlyArray2<'_, f64>, label: &str) -> PyResult<Vec<f64>> {
    if arr.is_empty() {
        return Ok(Vec::new());
    }
    if !strides_are_aligned(arr.strides()) {
        return Err(PyValueError::new_err(format!(
            "{label} strides are not a multiple of the float64 size"
        )));
    }
    let (rows, cols) = (arr.shape()[0], arr.shape()[1]);
    let len = checked_nm(rows, cols)?;
    reject_unaligned(arr.data(), label)?;
    ensure_f64_in_allocation(arr.as_any(), arr.data(), arr.shape(), arr.strides(), label)?;
    let view = arr.as_array();
    let standard = view.as_standard_layout();
    let slice = standard
        .as_slice()
        .ok_or_else(|| PyValueError::new_err(format!("{label} must be a 2D float64 array")))?;
    if slice.len() != len {
        return Err(PyValueError::new_err(format!(
            "{label} storage length does not match its shape"
        )));
    }
    reject_nonfinite(slice, label)?;
    Ok(slice.to_vec())
}

fn require_tol(tol: f64) -> PyResult<()> {
    if tol.is_finite() && tol >= 0.0 {
        Ok(())
    } else {
        Err(PyValueError::new_err("tol must be finite and nonnegative"))
    }
}

fn require_square_pair(a_shape: &[usize], b_shape: &[usize]) -> PyResult<usize> {
    if a_shape.len() != 2 || b_shape.len() != 2 {
        return Err(PyValueError::new_err("a and b must both be square (n, n)"));
    }
    let n = a_shape[0];
    if a_shape[1] != n || b_shape[0] != n || b_shape[1] != n {
        return Err(PyValueError::new_err("a and b must both be square (n, n)"));
    }
    Ok(n)
}

fn pack_gev(
    py: Python<'_>,
    n: usize,
    m: usize,
    x: Vec<f64>,
    lam: Vec<f64>,
    report: GevRefineReport,
) -> PyResult<Py<PyDict>> {
    let expect = checked_nm(n, m)?;
    if x.len() != expect
        || lam.len() != m
        || report.weyl_eig_bounds.len() != m
        || report.kato_temple_bounds.len() != m
    {
        return Err(PyValueError::new_err(
            "eigenvalue report lengths do not match the basis shape",
        ));
    }
    let dict = PyDict::new(py);
    dict.set_item("x", pyarray2(py, (n, m), x)?)?;
    dict.set_item("lam", lam.into_pyarray(py))?;
    dict.set_item("iters_used", report.iters_used)?;
    dict.set_item("max_rel_residual", report.max_rel_residual)?;
    dict.set_item("max_b_orth_err", report.max_b_orth_err)?;
    dict.set_item("weyl_eig_bounds", report.weyl_eig_bounds.into_pyarray(py))?;
    dict.set_item(
        "kato_temple_bounds",
        report.kato_temple_bounds.into_pyarray(py),
    )?;
    dict.set_item("converged", report.converged)?;
    Ok(dict.unbind())
}

/// Exact residual `A X - B X diag(lam)` for row-major `X` of shape `(n, m)`.
#[pyfunction]
fn py_sym_gev_exact_residual<'py>(
    py: Python<'py>,
    a: PyReadonlyArray2<'_, f64>,
    b: PyReadonlyArray2<'_, f64>,
    x: PyReadonlyArray2<'_, f64>,
    lam: PyReadonlyArray1<'_, f64>,
) -> PyResult<PyArray2Bound<'py, f64>> {
    let n = require_square_pair(a.shape(), b.shape())?;
    let (xn, m) = (x.shape()[0], x.shape()[1]);
    if xn != n || lam.shape()[0] != m {
        return Err(PyValueError::new_err(
            "x must have shape (n, m) and lam length m",
        ));
    }
    let nm = checked_nm(n, m)?;
    let a_owned = owned_row_major_f64_2d(&a, "a")?;
    let b_owned = owned_row_major_f64_2d(&b, "b")?;
    let x_owned = owned_row_major_f64_2d(&x, "x")?;
    let lam_owned = owned_row_major_f64_1d(&lam, "lam")?;
    let out = py
        .detach(move || {
            let mut out = vec![0.0_f64; nm];
            sym_gev_exact_residual(&a_owned, &b_owned, &x_owned, &lam_owned, n, m, &mut out)
                .map(|()| out)
        })
        .map_err(map_gev)?;
    pyarray2(py, (n, m), out)
}

/// Exact Rayleigh quotient `(lambda, x^T A x, x^T B x)` for one column.
#[pyfunction]
fn py_sym_gev_exact_rayleigh(
    py: Python<'_>,
    a: PyReadonlyArray2<'_, f64>,
    b: PyReadonlyArray2<'_, f64>,
    x: PyReadonlyArray1<'_, f64>,
) -> PyResult<(f64, f64, f64)> {
    let n = require_square_pair(a.shape(), b.shape())?;
    if x.shape()[0] != n {
        return Err(PyValueError::new_err("x must have length n"));
    }
    let a_owned = owned_row_major_f64_2d(&a, "a")?;
    let b_owned = owned_row_major_f64_2d(&b, "b")?;
    let x_owned = owned_row_major_f64_1d(&x, "x")?;
    py.detach(move || sym_gev_exact_rayleigh(&a_owned, &b_owned, &x_owned, n))
        .map_err(map_gev)
}

/// `B`-orthonormalize a logical row-major `(n, m)` basis.
///
/// `X` is converted to column-major for `sym_gev_b_orthonormalize_colmajor`.
/// Symmetric `B` is passed in logical row-major order, which has the same bytes as column-major.
#[pyfunction]
fn py_sym_gev_b_orthonormalize<'py>(
    py: Python<'py>,
    b: PyReadonlyArray2<'_, f64>,
    x: PyReadonlyArray2<'_, f64>,
) -> PyResult<(PyArray2Bound<'py, f64>, f64)> {
    let (n, nb) = (b.shape()[0], b.shape()[1]);
    if n != nb {
        return Err(PyValueError::new_err("b must be square (n, n)"));
    }
    let (xn, m) = (x.shape()[0], x.shape()[1]);
    if xn != n {
        return Err(PyValueError::new_err("x must have shape (n, m)"));
    }
    let b_owned = owned_row_major_f64_2d(&b, "b")?;
    let x_owned = owned_row_major_f64_2d(&x, "x")?;
    let (row, err) = py
        .detach(move || {
            let mut col = row_major_to_col_major(&x_owned, n, m);
            sym_gev_b_orthonormalize_colmajor(&b_owned, &mut col, n, m)
                .map(|gram_err| (col_major_to_row_major(&col, n, m), gram_err))
        })
        .map_err(map_gev)?;
    Ok((pyarray2(py, (n, m), row)?, err))
}

/// Row-major symmetric definite subset refinement.
#[pyfunction]
#[pyo3(signature = (a, b, x, lam, max_iters=4, tol=1e-13))]
fn py_sym_gev_subset_refine(
    py: Python<'_>,
    a: PyReadonlyArray2<'_, f64>,
    b: PyReadonlyArray2<'_, f64>,
    x: PyReadonlyArray2<'_, f64>,
    lam: PyReadonlyArray1<'_, f64>,
    max_iters: usize,
    tol: f64,
) -> PyResult<Py<PyDict>> {
    require_tol(tol)?;
    let n = require_square_pair(a.shape(), b.shape())?;
    let (xn, m) = (x.shape()[0], x.shape()[1]);
    if xn != n || lam.shape()[0] != m {
        return Err(PyValueError::new_err(
            "x must have shape (n, m) and lam length m",
        ));
    }
    let a_owned = owned_row_major_f64_2d(&a, "a")?;
    let b_owned = owned_row_major_f64_2d(&b, "b")?;
    let mut x_owned = owned_row_major_f64_2d(&x, "x")?;
    let mut lam_owned = owned_row_major_f64_1d(&lam, "lam")?;
    let (x_out, lam_out, report) = py
        .detach(move || {
            sym_gev_subset_refine(
                &a_owned,
                &b_owned,
                &mut x_owned,
                &mut lam_owned,
                n,
                m,
                max_iters,
                tol,
            )
            .map(|report| (x_owned, lam_owned, report))
        })
        .map_err(map_gev)?;
    pack_gev(py, n, m, x_out, lam_out, report)
}

/// Block-diagonal overlap refinement, `B = blkdiag(S11, S11)`, `n = 2 * nb`.
///
/// `l11` is the lower Cholesky factor of `D_s S11 D_s` in logical (row-major)
/// order. `X` is row-major `(n, m)`.
#[pyfunction]
#[pyo3(signature = (a, s11, l11, d_scale, x, lam, max_iters=4, tol=1e-13))]
#[allow(clippy::too_many_arguments)]
fn py_sym_gev_subset_refine_block2(
    py: Python<'_>,
    a: PyReadonlyArray2<'_, f64>,
    s11: PyReadonlyArray2<'_, f64>,
    l11: PyReadonlyArray2<'_, f64>,
    d_scale: PyReadonlyArray1<'_, f64>,
    x: PyReadonlyArray2<'_, f64>,
    lam: PyReadonlyArray1<'_, f64>,
    max_iters: usize,
    tol: f64,
) -> PyResult<Py<PyDict>> {
    require_tol(tol)?;
    let (an, an2) = (a.shape()[0], a.shape()[1]);
    let (nb, nb2) = (s11.shape()[0], s11.shape()[1]);
    if an != an2 || nb != nb2 || l11.shape() != [nb, nb] {
        return Err(PyValueError::new_err(
            "a is (n, n), s11 and l11 are (nb, nb), and n = 2 * nb",
        ));
    }
    let n = nb.checked_mul(2).ok_or_else(|| {
        PyValueError::new_err("a is (n, n), s11 and l11 are (nb, nb), and n = 2 * nb")
    })?;
    if an != n || d_scale.shape()[0] != nb {
        return Err(PyValueError::new_err(
            "a is (n, n), s11 and l11 are (nb, nb), and n = 2 * nb",
        ));
    }
    let (xn, m) = (x.shape()[0], x.shape()[1]);
    if xn != n || lam.shape()[0] != m {
        return Err(PyValueError::new_err(
            "x must have shape (n, m) and lam length m",
        ));
    }
    let a_owned = owned_row_major_f64_2d(&a, "a")?;
    let s11_owned = owned_row_major_f64_2d(&s11, "s11")?;
    let l11_owned = owned_row_major_f64_2d(&l11, "l11")?;
    let d_owned = owned_row_major_f64_1d(&d_scale, "d_scale")?;
    let x_owned = owned_row_major_f64_2d(&x, "x")?;
    let mut lam_owned = owned_row_major_f64_1d(&lam, "lam")?;
    let (x_out, lam_out, report) = py
        .detach(move || {
            let mut x_cm = row_major_to_col_major(&x_owned, n, m);
            let l_cm = row_major_to_col_major(&l11_owned, nb, nb);
            sym_gev_subset_refine_block2_colmajor(
                &a_owned,
                &s11_owned,
                &l_cm,
                &d_owned,
                &mut x_cm,
                &mut lam_owned,
                nb,
                m,
                max_iters,
                tol,
            )
            .map(|report| (col_major_to_row_major(&x_cm, n, m), lam_owned, report))
        })
        .map_err(map_gev)?;
    pack_gev(py, n, m, x_out, lam_out, report)
}

/// Full-spectrum Ogita-Aishima refinement for a row-major `(n, n)` basis.
#[pyfunction]
#[pyo3(signature = (a, b, x, lam, max_iters=8, tol=1e-13))]
fn py_ogita_aishima_sygev_refine(
    py: Python<'_>,
    a: PyReadonlyArray2<'_, f64>,
    b: PyReadonlyArray2<'_, f64>,
    x: PyReadonlyArray2<'_, f64>,
    lam: PyReadonlyArray1<'_, f64>,
    max_iters: usize,
    tol: f64,
) -> PyResult<Py<PyDict>> {
    require_tol(tol)?;
    let n = require_square_pair(a.shape(), b.shape())?;
    if x.shape() != [n, n] || lam.shape()[0] != n {
        return Err(PyValueError::new_err(
            "x must have shape (n, n) and lam length n",
        ));
    }
    let a_owned = owned_row_major_f64_2d(&a, "a")?;
    let b_owned = owned_row_major_f64_2d(&b, "b")?;
    let mut x_owned = owned_row_major_f64_2d(&x, "x")?;
    let mut lam_owned = owned_row_major_f64_1d(&lam, "lam")?;
    let (x_out, lam_out, report) = py
        .detach(move || {
            ogita_aishima_sygev_refine(
                &a_owned,
                &b_owned,
                &mut x_owned,
                &mut lam_owned,
                n,
                max_iters,
                tol,
            )
            .map(|report| (x_owned, lam_owned, report))
        })
        .map_err(map_gev)?;
    pack_gev(py, n, n, x_out, lam_out, report)
}

/// Equilibrated SPD solve of `A X = rhs` with exact-residual iterative refinement.
///
/// `rhs` is logical row-major `(n, nrhs)`. The returned array has shape `(n, nrhs)`.
#[pyfunction]
#[pyo3(signature = (a, rhs, max_iters=4, tol=1e-14))]
fn py_spd_solve_refine<'py>(
    py: Python<'py>,
    a: PyReadonlyArray2<'_, f64>,
    rhs: PyReadonlyArray2<'_, f64>,
    max_iters: usize,
    tol: f64,
) -> PyResult<(PyArray2Bound<'py, f64>, usize, f64)> {
    require_tol(tol)?;
    let (n, na) = (a.shape()[0], a.shape()[1]);
    if n != na {
        return Err(PyValueError::new_err("a must be square (n, n)"));
    }
    let (rn, nrhs) = (rhs.shape()[0], rhs.shape()[1]);
    if rn != n {
        return Err(PyValueError::new_err("rhs must have shape (n, nrhs)"));
    }
    let nm = checked_nm(n, nrhs)?;
    let a_owned = owned_row_major_f64_2d(&a, "a")?;
    let rhs_owned = owned_row_major_f64_2d(&rhs, "rhs")?;
    let (x, iters, backward) = py
        .detach(move || {
            let mut x = vec![0.0_f64; nm];
            spd_solve_refine(&a_owned, &rhs_owned, &mut x, n, nrhs, max_iters, tol)
                .map(|(iters, backward)| (x, iters, backward))
        })
        .map_err(map_gev)?;
    Ok((pyarray2(py, (n, nrhs), x)?, iters, backward))
}

/* --- Zero-copy DLPack PyCapsule consumer (`__dlpack__`) --- */

#[repr(C)]
struct DLDevice {
    device_type: i32,
    device_id: i32,
}

#[repr(C)]
struct DLDataType {
    code: u8,
    bits: u8,
    lanes: u16,
}

#[repr(C)]
struct DLTensor {
    data: *mut core::ffi::c_void,
    device: DLDevice,
    ndim: i32,
    dtype: DLDataType,
    shape: *mut i64,
    strides: *mut i64,
    byte_offset: u64,
}

#[repr(C)]
struct DLManagedTensor {
    dl_tensor: DLTensor,
    manager_ctx: *mut core::ffi::c_void,
    deleter: Option<unsafe extern "C" fn(*mut DLManagedTensor)>,
}

struct OwnedDlpack(*mut DLManagedTensor);

impl Drop for OwnedDlpack {
    fn drop(&mut self) {
        if !self.0.is_null() {
            unsafe {
                if let Some(del) = (*self.0).deleter {
                    del(self.0);
                }
            }
        }
    }
}

struct DlPackView {
    _guard: OwnedDlpack,
    base: *const u8,
    shape: Vec<i64>,
    strides: Vec<i64>,
    numel: usize,
    code: u8,
    bits: u8,
    contiguous: bool,
}

fn stride_extent(shape: &[i64], strides: &[i64]) -> PyResult<(i64, i64)> {
    let mut low = 0i64;
    let mut high = 0i64;
    for (&dim, &stride) in shape.iter().zip(strides) {
        if dim <= 1 {
            continue;
        }
        let span = (dim - 1)
            .checked_mul(stride)
            .ok_or_else(|| PyValueError::new_err("DLPack stride span overflow"))?;
        if span >= 0 {
            high = high
                .checked_add(span)
                .ok_or_else(|| PyValueError::new_err("DLPack stride span overflow"))?;
        } else {
            low = low
                .checked_add(span)
                .ok_or_else(|| PyValueError::new_err("DLPack stride span overflow"))?;
        }
    }
    Ok((low, high))
}

fn address_holds(base: usize, elem_off: i64, elem: usize) -> bool {
    let bytes = match elem_off.checked_mul(elem as i64) {
        Some(bytes) => bytes,
        None => return false,
    };
    let start = if bytes >= 0 {
        match base.checked_add(bytes as usize) {
            Some(start) => start,
            None => return false,
        }
    } else {
        let abs = bytes.unsigned_abs() as usize;
        if base < abs {
            return false;
        }
        base - abs
    };
    elem == 0 || start.checked_add(elem).is_some()
}

/// Element offset of logical index `linear` in C order.
///
/// `strides` counts elements. A negative stride walks backward from `base`,
/// which already includes `byte_offset` and addresses logical element 0.
fn logical_offset(shape: &[i64], strides: &[i64], mut linear: usize) -> isize {
    let mut offset = 0i64;
    for axis in (0..shape.len()).rev() {
        let dim = shape[axis] as usize;
        let idx = linear.checked_rem(dim).unwrap_or(0);
        if let Some(next) = linear.checked_div(dim) {
            linear = next;
        }
        offset += idx as i64 * strides[axis];
    }
    offset as isize
}

unsafe fn load_f64(base: *const u8, elem_off: isize, code: u8, bits: u8) -> f64 {
    unsafe {
        match (code, bits) {
            (2, 64) => base.cast::<f64>().wrapping_offset(elem_off).read(),
            (2, 32) => f64::from(base.cast::<f32>().wrapping_offset(elem_off).read()),
            (2, 16) => f16_to_f64(base.cast::<u16>().wrapping_offset(elem_off).read()),
            (4, 16) => bf16_to_f64(base.cast::<u16>().wrapping_offset(elem_off).read()),
            _ => 0.0,
        }
    }
}

struct DlWalk {
    base: usize,
    shape: Vec<i64>,
    strides: Vec<i64>,
    numel: usize,
    code: u8,
    bits: u8,
}

fn walk_from(view: &DlPackView) -> DlWalk {
    DlWalk {
        base: view.base as usize,
        shape: view.shape.clone(),
        strides: view.strides.clone(),
        numel: view.numel,
        code: view.code,
        bits: view.bits,
    }
}

fn walk_offset(view: &DlWalk, index: usize, flat_when_unstrided: bool) -> isize {
    if flat_when_unstrided && view.strides.is_empty() {
        index as isize
    } else {
        logical_offset(&view.shape, &view.strides, index)
    }
}

/// Logical elements only. The gaps between a stride stay unread.
fn gather_f64(view: &DlWalk, flat_when_unstrided: bool) -> Vec<f64> {
    let base = view.base as *const u8;
    let mut values = Vec::with_capacity(view.numel);
    for index in 0..view.numel {
        let elem_off = walk_offset(view, index, flat_when_unstrided);
        values.push(unsafe { load_f64(base, elem_off, view.code, view.bits) });
    }
    values
}

fn fold_strided(view: DlWalk, repro: bool) -> f64 {
    // Contiguous float64 uses the length-indexed lane tree (`sum2`) or
    // `repro_sum`. A sequential `Sum2::add` / `ReproAcc::add` is a different
    // accumulator, so the logical values go through those same functions.
    if view.code == 2 && view.bits == 64 {
        let values = gather_f64(&view, false);
        return if repro {
            repro_sum(&values)
        } else {
            sum2(&values)
        };
    }
    let mut sum = Sum2::new();
    let mut exact = ReproAcc::new();
    let base = view.base as *const u8;
    for index in 0..view.numel {
        let elem_off = logical_offset(&view.shape, &view.strides, index);
        let value = unsafe { load_f64(base, elem_off, view.code, view.bits) };
        if repro {
            exact.add(value);
        } else {
            sum.add(value);
        }
    }
    if repro { exact.finalize() } else { sum.value() }
}

fn fold_strided_dot(left: DlWalk, right: DlWalk, repro: bool) -> f64 {
    // Contiguous float64 calls `dot2` or `repro_dot`. `ReproAcc::add_prod`
    // drops bits below `2^-1074`; `repro_dot` keeps that lattice.
    if left.code == 2 && left.bits == 64 && right.code == 2 && right.bits == 64 {
        let x = gather_f64(&left, true);
        let y = gather_f64(&right, true);
        return if repro {
            repro_dot(&x, &y)
        } else {
            dot2(&x, &y)
        };
    }
    let mut sum = Sum2::new();
    let mut exact = ReproAcc::new();
    let left_base = left.base as *const u8;
    let right_base = right.base as *const u8;
    for index in 0..left.numel {
        let left_off = if left.strides.is_empty() {
            index as isize
        } else {
            logical_offset(&left.shape, &left.strides, index)
        };
        let right_off = if right.strides.is_empty() {
            index as isize
        } else {
            logical_offset(&right.shape, &right.strides, index)
        };
        let x = unsafe { load_f64(left_base, left_off, left.code, left.bits) };
        let y = unsafe { load_f64(right_base, right_off, right.code, right.bits) };
        if repro {
            exact.add_prod(x, y);
        } else {
            sum.add_prod(x, y);
        }
    }
    if repro { exact.finalize() } else { sum.value() }
}

fn borrow_dlpack(obj: &Bound<'_, PyAny>) -> PyResult<DlPackView> {
    let py = obj.py();
    let cap_any = match obj.call_method0("__dlpack__") {
        Ok(value) => value,
        Err(err) if err.is_instance_of::<pyo3::exceptions::PyAttributeError>(py) => {
            return Err(PyValueError::new_err(
                "object does not implement __dlpack__",
            ));
        }
        Err(err) => return Err(err),
    };
    let cap = cap_any.cast::<PyCapsule>()?;
    let ptr = cap
        .pointer_checked(Some(c"dltensor"))
        .map_err(|_| PyValueError::new_err("DLPack capsule name must be dltensor"))?
        .cast::<DLManagedTensor>()
        .as_ptr();
    // Read before consuming the capsule. A rejected tensor stays owned by
    // the capsule, whose destructor calls the deleter exactly once.
    let (numel, base, code, bits, shape, strides, contiguous) = {
        let t = unsafe { &(*ptr).dl_tensor };
        if t.device.device_type != 1 || t.dtype.lanes != 1 || t.ndim < 0 {
            return Err(PyValueError::new_err(
                "DLPack tensor must reside on CPU with lanes == 1",
            ));
        }
        if t.ndim > 32 {
            return Err(PyValueError::new_err("DLPack ndim exceeds 32"));
        }
        let ndim = t.ndim as usize;
        let (numel, shape_owned, strides_owned, contiguous) = if ndim == 0 {
            (1usize, Vec::new(), Vec::new(), true)
        } else {
            if t.shape.is_null() {
                return Err(PyValueError::new_err("DLPack shape pointer is null"));
            }
            if !t.shape.is_aligned() {
                return Err(PyValueError::new_err("DLPack shape pointer is not aligned"));
            }
            let shape = unsafe { core::slice::from_raw_parts(t.shape, ndim) };
            let mut n: usize = 1;
            for &d in shape {
                if d < 0 {
                    return Err(PyValueError::new_err("negative DLPack dimension"));
                }
                let dim = usize::try_from(d)
                    .map_err(|_| PyValueError::new_err("DLPack size overflow"))?;
                n = n
                    .checked_mul(dim)
                    .ok_or_else(|| PyValueError::new_err("DLPack size overflow"))?;
            }
            let (contiguous, stored_strides) = if !t.strides.is_null() && n > 0 {
                if !t.strides.is_aligned() {
                    return Err(PyValueError::new_err(
                        "DLPack strides pointer is not aligned",
                    ));
                }
                let strides = unsafe { core::slice::from_raw_parts(t.strides, ndim) };
                let mut expected: i64 = 1;
                let mut contiguous = true;
                for i in (0..ndim).rev() {
                    if shape[i] > 1 && strides[i] != expected {
                        contiguous = false;
                    }
                    expected = expected
                        .checked_mul(shape[i])
                        .ok_or_else(|| PyValueError::new_err("DLPack stride product overflow"))?;
                }
                (contiguous, strides.to_vec())
            } else {
                (true, Vec::new())
            };
            (n, shape.to_vec(), stored_strides, contiguous)
        };
        let (elem, align) = match (t.dtype.code, t.dtype.bits) {
            (2, 64) => (8usize, 8usize),
            (2, 32) => (4usize, 4usize),
            (2, 16) | (4, 16) => (2usize, 2usize),
            _ => (0usize, 1usize),
        };
        if t.byte_offset > isize::MAX as u64 {
            return Err(PyValueError::new_err(
                "DLPack byte_offset exceeds addressable storage",
            ));
        }
        let offset = t.byte_offset as usize;
        let base = if numel == 0 {
            core::ptr::null()
        } else if t.data.is_null() {
            return Err(PyValueError::new_err("DLPack data pointer is null"));
        } else {
            let start = (t.data as usize)
                .checked_add(offset)
                .ok_or_else(|| PyValueError::new_err("DLPack data address overflow"))?;
            if elem != 0 {
                if contiguous {
                    let nbytes = numel.checked_mul(elem).ok_or_else(|| {
                        PyValueError::new_err("DLPack size exceeds addressable storage")
                    })?;
                    if nbytes > isize::MAX as usize || start.checked_add(nbytes).is_none() {
                        return Err(PyValueError::new_err(
                            "DLPack size exceeds addressable storage",
                        ));
                    }
                } else {
                    let (low, high) = stride_extent(&shape_owned, &strides_owned)?;
                    if !address_holds(start, low, elem) || !address_holds(start, high, elem) {
                        return Err(PyValueError::new_err(
                            "DLPack size exceeds addressable storage",
                        ));
                    }
                    if isize::try_from(low).is_err() || isize::try_from(high).is_err() {
                        return Err(PyValueError::new_err(
                            "DLPack size exceeds addressable storage",
                        ));
                    }
                }
                // `align` is 1, 2, 4, or 8. A bit test stays MSRV-1.89 clean and
                // does not trip `clippy::manual_is_multiple_of`.
                if align != 1 && start & (align - 1) != 0 {
                    return Err(PyValueError::new_err(
                        "DLPack data pointer is not aligned for its dtype",
                    ));
                }
            }
            t.data.cast::<u8>().wrapping_add(offset)
        };
        (
            numel,
            base,
            t.dtype.code,
            t.dtype.bits,
            shape_owned,
            strides_owned,
            contiguous,
        )
    };
    if !matches!((code, bits), (2, 64) | (2, 32) | (2, 16) | (4, 16)) {
        return Err(PyValueError::new_err(
            "unsupported DLPack dtype (supported: float64, float32, float16, bfloat16)",
        ));
    }
    // Mark the capsule consumed only after validation succeeds.
    let renamed = unsafe { pyo3::ffi::PyCapsule_SetName(cap.as_ptr(), c"used_dltensor".as_ptr()) };
    if renamed != 0 {
        return Err(PyErr::fetch(py));
    }
    Ok(DlPackView {
        _guard: OwnedDlpack(ptr),
        base,
        shape,
        strides,
        numel,
        code,
        bits,
        contiguous,
    })
}

fn contiguous_sum(py: Python<'_>, view: &DlPackView, repro: bool) -> PyResult<f64> {
    let n = view.numel;
    let base = view.base;
    match (view.code, view.bits, repro) {
        (2, 64, false) => {
            let s = unsafe { core::slice::from_raw_parts(base as *const f64, n) };
            Ok(without_gil(py, s, sum2))
        }
        (2, 64, true) => {
            let s = unsafe { core::slice::from_raw_parts(base as *const f64, n) };
            Ok(without_gil(py, s, repro_sum))
        }
        (2, 32, false) => {
            let s = unsafe { core::slice::from_raw_parts(base as *const f32, n) };
            Ok(without_gil(py, s, |s| {
                let mut acc = Sum2::new();
                for &x in s {
                    acc.add(x as f64);
                }
                acc.value()
            }))
        }
        (2, 32, true) => {
            let s = unsafe { core::slice::from_raw_parts(base as *const f32, n) };
            Ok(without_gil(py, s, |s| {
                let mut acc = ReproAcc::new();
                for &x in s {
                    acc.add(x as f64);
                }
                acc.finalize()
            }))
        }
        (2, 16, false) => {
            let s = unsafe { core::slice::from_raw_parts(base as *const u16, n) };
            Ok(without_gil(py, s, sum_f16_certified))
        }
        (2, 16, true) => {
            let s = unsafe { core::slice::from_raw_parts(base as *const u16, n) };
            Ok(without_gil(py, s, repro_sum_f16))
        }
        (4, 16, false) => {
            let s = unsafe { core::slice::from_raw_parts(base as *const u16, n) };
            Ok(without_gil(py, s, sum_bf16_certified))
        }
        (4, 16, true) => {
            let s = unsafe { core::slice::from_raw_parts(base as *const u16, n) };
            Ok(without_gil(py, s, repro_sum_bf16))
        }
        _ => Err(PyValueError::new_err(
            "unsupported DLPack dtype (supported: float64, float32, float16, bfloat16)",
        )),
    }
}

fn reduce_dlpack(py: Python<'_>, view: &DlPackView, repro: bool) -> PyResult<f64> {
    if view.numel == 0 {
        return Ok(0.0);
    }
    if view.contiguous {
        return contiguous_sum(py, view, repro);
    }
    // Walk the DLPack strides in place. A contiguous copy would read the gaps.
    // The capsule guard stays on this stack. The walk is only the address.
    let walk = walk_from(view);
    Ok(py.detach(move || fold_strided(walk, repro)))
}

#[pyfunction]
fn py_dlpack_sum2(obj: &Bound<'_, PyAny>) -> PyResult<f64> {
    let py = obj.py();
    let view = borrow_dlpack(obj)?;
    reduce_dlpack(py, &view, false)
}

fn contiguous_dot(
    py: Python<'_>,
    left: &DlPackView,
    right: &DlPackView,
    repro: bool,
) -> PyResult<f64> {
    let n = left.numel;
    match (left.code, left.bits, repro) {
        (2, 64, false) => {
            let sx = unsafe { core::slice::from_raw_parts(left.base as *const f64, n) };
            let sy = unsafe { core::slice::from_raw_parts(right.base as *const f64, n) };
            Ok(without_gil2(py, sx, sy, dot2))
        }
        (2, 64, true) => {
            let sx = unsafe { core::slice::from_raw_parts(left.base as *const f64, n) };
            let sy = unsafe { core::slice::from_raw_parts(right.base as *const f64, n) };
            Ok(without_gil2(py, sx, sy, repro_dot))
        }
        (2, 32, false) => {
            let sx = unsafe { core::slice::from_raw_parts(left.base as *const f32, n) };
            let sy = unsafe { core::slice::from_raw_parts(right.base as *const f32, n) };
            Ok(without_gil2(py, sx, sy, |sx, sy| {
                let mut acc = Sum2::new();
                for i in 0..n {
                    acc.add_prod(sx[i] as f64, sy[i] as f64);
                }
                acc.value()
            }))
        }
        (2, 32, true) => {
            let sx = unsafe { core::slice::from_raw_parts(left.base as *const f32, n) };
            let sy = unsafe { core::slice::from_raw_parts(right.base as *const f32, n) };
            Ok(without_gil2(py, sx, sy, |sx, sy| {
                let mut acc = ReproAcc::new();
                for i in 0..n {
                    acc.add_prod(sx[i] as f64, sy[i] as f64);
                }
                acc.finalize()
            }))
        }
        (2, 16, false) => {
            let sx = unsafe { core::slice::from_raw_parts(left.base as *const u16, n) };
            let sy = unsafe { core::slice::from_raw_parts(right.base as *const u16, n) };
            Ok(without_gil2(py, sx, sy, dot_f16_certified))
        }
        (2, 16, true) => {
            let sx = unsafe { core::slice::from_raw_parts(left.base as *const u16, n) };
            let sy = unsafe { core::slice::from_raw_parts(right.base as *const u16, n) };
            Ok(without_gil2(py, sx, sy, |sx, sy| {
                let mut acc = ReproAcc::new();
                for i in 0..n {
                    acc.add_prod(f16_to_f64(sx[i]), f16_to_f64(sy[i]));
                }
                acc.finalize()
            }))
        }
        (4, 16, false) => {
            let sx = unsafe { core::slice::from_raw_parts(left.base as *const u16, n) };
            let sy = unsafe { core::slice::from_raw_parts(right.base as *const u16, n) };
            Ok(without_gil2(py, sx, sy, dot_bf16_certified))
        }
        (4, 16, true) => {
            let sx = unsafe { core::slice::from_raw_parts(left.base as *const u16, n) };
            let sy = unsafe { core::slice::from_raw_parts(right.base as *const u16, n) };
            Ok(without_gil2(py, sx, sy, |sx, sy| {
                let mut acc = ReproAcc::new();
                for i in 0..n {
                    acc.add_prod(bf16_to_f64(sx[i]), bf16_to_f64(sy[i]));
                }
                acc.finalize()
            }))
        }
        _ => Err(PyValueError::new_err(
            "unsupported DLPack dtype (supported: float64, float32, float16, bfloat16)",
        )),
    }
}

fn dot_dlpack(py: Python<'_>, left: &DlPackView, right: &DlPackView, repro: bool) -> PyResult<f64> {
    if left.numel != right.numel || left.code != right.code || left.bits != right.bits {
        return Err(PyValueError::new_err(
            "DLPack tensors must match in length and dtype",
        ));
    }
    if left.numel == 0 {
        return Ok(0.0);
    }
    if left.contiguous && right.contiguous {
        return contiguous_dot(py, left, right, repro);
    }
    let left_walk = walk_from(left);
    let right_walk = walk_from(right);
    Ok(py.detach(move || fold_strided_dot(left_walk, right_walk, repro)))
}

#[pyfunction]
fn py_dlpack_repro_sum(obj: &Bound<'_, PyAny>) -> PyResult<f64> {
    let py = obj.py();
    let view = borrow_dlpack(obj)?;
    reduce_dlpack(py, &view, true)
}

#[pyfunction]
fn py_dlpack_dot2(x: &Bound<'_, PyAny>, y: &Bound<'_, PyAny>) -> PyResult<f64> {
    let py = x.py();
    let left = borrow_dlpack(x)?;
    let right = borrow_dlpack(y)?;
    dot_dlpack(py, &left, &right, false)
}

#[pyfunction]
fn py_dlpack_repro_dot(x: &Bound<'_, PyAny>, y: &Bound<'_, PyAny>) -> PyResult<f64> {
    let py = x.py();
    let left = borrow_dlpack(x)?;
    let right = borrow_dlpack(y)?;
    dot_dlpack(py, &left, &right, true)
}

// `gil_used = false` is a module slot of CPython 3.13 and later. The stable ABI of 3.10 has
// no such slot, so the flag has no effect in the abi3 wheels. Array kernels release the GIL
// through `Python::detach` in every build.
#[pymodule(gil_used = false)]
fn _rgsafemath(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<ordered::PyOrderedF64>()?;
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    m.add_function(wrap_pyfunction!(py_verify_no_fp_contraction, m)?)?;
    m.add_function(wrap_pyfunction!(py_unit_roundoff, m)?)?;
    m.add_function(wrap_pyfunction!(py_exact_fma, m)?)?;
    m.add_function(wrap_pyfunction!(py_sum2, m)?)?;
    m.add_function(wrap_pyfunction!(py_mean2, m)?)?;
    m.add_function(wrap_pyfunction!(py_mean2_by, m)?)?;
    m.add_function(wrap_pyfunction!(py_sum2_rows, m)?)?;
    m.add_function(wrap_pyfunction!(py_mean2_rows, m)?)?;
    m.add_function(wrap_pyfunction!(py_dot2_rows, m)?)?;
    m.add_function(wrap_pyfunction!(py_repro_dot_rows, m)?)?;
    m.add_function(wrap_pyfunction!(py_repro_dot_rows_broadcast, m)?)?;
    m.add_function(wrap_pyfunction!(py_log_sum_exp_rows, m)?)?;
    m.add_function(wrap_pyfunction!(py_log_softmax_rows, m)?)?;
    m.add_function(wrap_pyfunction!(py_sum_k, m)?)?;
    m.add_function(wrap_pyfunction!(py_binary128_add, m)?)?;
    m.add_function(wrap_pyfunction!(py_binary128_sum, m)?)?;
    m.add_function(wrap_pyfunction!(py_binary128_dot, m)?)?;
    m.add_function(wrap_pyfunction!(py_binary128_parse, m)?)?;
    m.add_function(wrap_pyfunction!(py_binary128_from_f64, m)?)?;
    m.add_function(wrap_pyfunction!(py_binary128_format, m)?)?;
    m.add_function(wrap_pyfunction!(py_dot2, m)?)?;
    m.add_function(wrap_pyfunction!(py_dot2_dekker, m)?)?;
    m.add_function(wrap_pyfunction!(py_dot_k, m)?)?;
    m.add_function(wrap_pyfunction!(py_exact_sum, m)?)?;
    m.add_function(wrap_pyfunction!(py_exact_dot, m)?)?;
    m.add_function(wrap_pyfunction!(py_gemv_dot2, m)?)?;
    m.add_function(wrap_pyfunction!(py_gemm_dot2, m)?)?;
    m.add_function(wrap_pyfunction!(py_gemm_exact_residual, m)?)?;
    m.add_function(wrap_pyfunction!(py_exact_gemm, m)?)?;
    m.add_function(wrap_pyfunction!(py_hardware_topology, m)?)?;
    m.add_function(wrap_pyfunction!(py_dispatcher_stats, m)?)?;
    m.add_function(wrap_pyfunction!(py_dispatcher_reset, m)?)?;
    m.add_function(wrap_pyfunction!(py_dispatcher_set_policy, m)?)?;
    m.add_function(wrap_pyfunction!(py_centered_crt_gemm_i64, m)?)?;
    m.add_function(wrap_pyfunction!(py_goal_cert_gp_posterior, m)?)?;
    m.add_function(wrap_pyfunction!(py_goal_cert_unfinished_queries, m)?)?;
    m.add_function(wrap_pyfunction!(py_goal_cert_pcg_refine, m)?)?;
    m.add_function(wrap_pyfunction!(py_ozaki2_dot, m)?)?;
    m.add_function(wrap_pyfunction!(py_ozaki2_gemm, m)?)?;
    m.add_function(wrap_pyfunction!(py_gram_upper_u64, m)?)?;
    m.add_function(wrap_pyfunction!(py_gram_upper_f64_simd, m)?)?;
    m.add_function(wrap_pyfunction!(py_gram_upper_ozaki_ii, m)?)?;
    m.add_function(wrap_pyfunction!(py_csr_dot2_residual, m)?)?;
    m.add_function(wrap_pyfunction!(py_ln_certified, m)?)?;
    m.add_function(wrap_pyfunction!(py_ln_fast, m)?)?;
    m.add_function(wrap_pyfunction!(py_ln1p_certified, m)?)?;
    m.add_function(wrap_pyfunction!(py_log2_certified, m)?)?;
    m.add_function(wrap_pyfunction!(py_log10_certified, m)?)?;
    m.add_function(wrap_pyfunction!(py_exp_certified, m)?)?;
    m.add_function(wrap_pyfunction!(py_expm1_certified, m)?)?;
    m.add_function(wrap_pyfunction!(py_atan_certified, m)?)?;
    m.add_function(wrap_pyfunction!(py_half_minus_atan_over_pi, m)?)?;
    m.add_function(wrap_pyfunction!(py_one_minus_sum, m)?)?;
    m.add_function(wrap_pyfunction!(py_erfcx_certified, m)?)?;
    m.add_function(wrap_pyfunction!(py_erfcx_deriv_certified, m)?)?;
    m.add_function(wrap_pyfunction!(py_erfc_certified, m)?)?;
    m.add_function(wrap_pyfunction!(py_erf_certified, m)?)?;
    m.add_function(wrap_pyfunction!(py_lambert_w0_certified, m)?)?;
    m.add_function(wrap_pyfunction!(py_lambert_wm1_certified, m)?)?;
    m.add_function(wrap_pyfunction!(py_phi1_certified, m)?)?;
    m.add_function(wrap_pyfunction!(py_phi2_certified, m)?)?;
    m.add_function(wrap_pyfunction!(py_sinpi_certified, m)?)?;
    m.add_function(wrap_pyfunction!(py_cospi_certified, m)?)?;
    m.add_function(wrap_pyfunction!(py_log_add_exp_certified, m)?)?;
    m.add_function(wrap_pyfunction!(py_log_sum_exp_certified, m)?)?;
    m.add_function(wrap_pyfunction!(py_repro_sum, m)?)?;
    m.add_function(wrap_pyfunction!(py_repro_dot, m)?)?;
    m.add_function(wrap_pyfunction!(py_sum_f16, m)?)?;
    m.add_function(wrap_pyfunction!(py_sum_bf16, m)?)?;
    m.add_function(wrap_pyfunction!(py_repro_sum_f16, m)?)?;
    m.add_function(wrap_pyfunction!(py_repro_sum_bf16, m)?)?;
    m.add_function(wrap_pyfunction!(py_dot_f16, m)?)?;
    m.add_function(wrap_pyfunction!(py_dot_bf16, m)?)?;
    m.add_function(wrap_pyfunction!(py_gemm_f16, m)?)?;
    m.add_function(wrap_pyfunction!(py_gemm_bf16, m)?)?;
    m.add_function(wrap_pyfunction!(py_dlpack_sum2, m)?)?;
    m.add_function(wrap_pyfunction!(py_dlpack_repro_sum, m)?)?;
    m.add_function(wrap_pyfunction!(py_dlpack_dot2, m)?)?;
    m.add_function(wrap_pyfunction!(py_dlpack_repro_dot, m)?)?;
    m.add_function(wrap_pyfunction!(py_exp_certified_slice, m)?)?;
    m.add_function(wrap_pyfunction!(py_ln_certified_slice, m)?)?;
    m.add_function(wrap_pyfunction!(py_expm1_certified_slice, m)?)?;
    m.add_function(wrap_pyfunction!(py_expm1_certified_slice_parallel, m)?)?;
    m.add_function(wrap_pyfunction!(py_ln1p_certified_slice, m)?)?;
    m.add_function(wrap_pyfunction!(py_ln1p_certified_slice_parallel, m)?)?;
    m.add_function(wrap_pyfunction!(py_atan_certified_slice, m)?)?;
    m.add_function(wrap_pyfunction!(py_atan_certified_slice_parallel, m)?)?;
    m.add_function(wrap_pyfunction!(py_atan2_certified_slice, m)?)?;
    m.add_function(wrap_pyfunction!(py_atan2_certified_slice_parallel, m)?)?;
    m.add_function(wrap_pyfunction!(py_asin_certified_slice, m)?)?;
    m.add_function(wrap_pyfunction!(py_asin_certified_slice_parallel, m)?)?;
    m.add_function(wrap_pyfunction!(py_acos_certified_slice, m)?)?;
    m.add_function(wrap_pyfunction!(py_acos_certified_slice_parallel, m)?)?;
    m.add_function(wrap_pyfunction!(py_erf_certified_slice, m)?)?;
    m.add_function(wrap_pyfunction!(py_erf_certified_slice_parallel, m)?)?;
    m.add_function(wrap_pyfunction!(py_erfc_certified_slice, m)?)?;
    m.add_function(wrap_pyfunction!(py_erfc_certified_slice_parallel, m)?)?;
    m.add_function(wrap_pyfunction!(py_ln_fast_slice, m)?)?;
    m.add_function(wrap_pyfunction!(py_erfcx_certified_slice, m)?)?;
    m.add_function(wrap_pyfunction!(py_erfcx_deriv_certified_slice, m)?)?;
    m.add_function(wrap_pyfunction!(py_erfcx_deriv_slice, m)?)?;
    m.add_function(wrap_pyfunction!(py_phi1_certified_slice, m)?)?;
    m.add_function(wrap_pyfunction!(py_phi2_certified_slice, m)?)?;
    m.add_function(wrap_pyfunction!(py_sinpi_certified_slice, m)?)?;
    m.add_function(wrap_pyfunction!(py_cospi_certified_slice, m)?)?;
    m.add_function(wrap_pyfunction!(py_sincospi_certified, m)?)?;
    m.add_function(wrap_pyfunction!(py_sincospi_certified_slice, m)?)?;
    m.add_function(wrap_pyfunction!(py_sinhc_pair_certified, m)?)?;
    m.add_function(wrap_pyfunction!(py_sin_certified, m)?)?;
    m.add_function(wrap_pyfunction!(py_cos_certified, m)?)?;
    m.add_function(wrap_pyfunction!(py_tan_certified, m)?)?;
    m.add_function(wrap_pyfunction!(py_sinh_certified, m)?)?;
    m.add_function(wrap_pyfunction!(py_cosh_certified, m)?)?;
    m.add_function(wrap_pyfunction!(py_tanh_certified, m)?)?;
    m.add_function(wrap_pyfunction!(py_asinh_certified, m)?)?;
    m.add_function(wrap_pyfunction!(py_acosh_certified, m)?)?;
    m.add_function(wrap_pyfunction!(py_atanh_certified, m)?)?;
    m.add_function(wrap_pyfunction!(py_cbrt_certified, m)?)?;
    m.add_function(wrap_pyfunction!(py_pow_certified, m)?)?;
    m.add_function(wrap_pyfunction!(py_hypot_certified, m)?)?;
    m.add_function(wrap_pyfunction!(py_sincos_certified, m)?)?;
    m.add_function(wrap_pyfunction!(py_sinhcosh_certified, m)?)?;
    m.add_function(wrap_pyfunction!(py_sin_certified_slice, m)?)?;
    m.add_function(wrap_pyfunction!(py_cos_certified_slice, m)?)?;
    m.add_function(wrap_pyfunction!(py_sinh_certified_slice, m)?)?;
    m.add_function(wrap_pyfunction!(py_cosh_certified_slice, m)?)?;
    m.add_function(wrap_pyfunction!(py_tanh_certified_slice, m)?)?;
    m.add_function(wrap_pyfunction!(py_sincos_certified_slice, m)?)?;
    m.add_function(wrap_pyfunction!(py_sinhcosh_certified_slice, m)?)?;
    m.add_function(wrap_pyfunction!(py_ldexp_f64, m)?)?;
    m.add_function(wrap_pyfunction!(py_atan2_certified, m)?)?;
    m.add_function(wrap_pyfunction!(py_asin_certified, m)?)?;
    m.add_function(wrap_pyfunction!(py_acos_certified, m)?)?;
    m.add_function(wrap_pyfunction!(py_blue_norm2, m)?)?;
    m.add_function(wrap_pyfunction!(py_blue_norm2_rows, m)?)?;
    m.add_function(wrap_pyfunction!(py_angle_rad, m)?)?;
    m.add_function(wrap_pyfunction!(py_angle_rad_with_norms, m)?)?;
    m.add_function(wrap_pyfunction!(py_acute_angle_rad, m)?)?;
    m.add_function(wrap_pyfunction!(py_acute_angle_rad_with_norms, m)?)?;
    m.add_function(wrap_pyfunction!(py_subspace_angles_rad, m)?)?;
    m.add_function(wrap_pyfunction!(py_log1mexp, m)?)?;
    m.add_function(wrap_pyfunction!(py_log1mexp_slice, m)?)?;
    m.add_function(wrap_pyfunction!(py_log_sigmoid_slice, m)?)?;
    m.add_function(wrap_pyfunction!(py_log_sigmoid_f32_slice, m)?)?;
    m.add_function(wrap_pyfunction!(py_sigmoid_slice, m)?)?;
    m.add_function(wrap_pyfunction!(py_sigmoid_f32_slice, m)?)?;
    m.add_function(wrap_pyfunction!(py_log_sinh_positive, m)?)?;
    m.add_function(wrap_pyfunction!(py_asinc_certified, m)?)?;
    m.add_function(wrap_pyfunction!(py_asinc_deriv_certified, m)?)?;
    m.add_function(wrap_pyfunction!(py_fast_acc_sum, m)?)?;
    m.add_function(wrap_pyfunction!(py_exact_sum_sign, m)?)?;
    m.add_function(wrap_pyfunction!(py_fab_sum, m)?)?;
    m.add_function(wrap_pyfunction!(py_welford_stats, m)?)?;
    m.add_function(wrap_pyfunction!(py_chan_merge, m)?)?;
    m.add_function(wrap_pyfunction!(py_ruiz_equilibrate, m)?)?;
    m.add_function(wrap_pyfunction!(py_solve_quadratic_real, m)?)?;
    m.add_function(wrap_pyfunction!(py_kahan_triangle_area, m)?)?;
    m.add_function(wrap_pyfunction!(py_comp_horner, m)?)?;
    m.add_function(wrap_pyfunction!(py_comp_clenshaw, m)?)?;
    m.add_function(wrap_pyfunction!(py_robust_complex_div, m)?)?;
    m.add_function(wrap_pyfunction!(py_safe_givens, m)?)?;
    m.add_function(wrap_pyfunction!(py_mgs2_reorthogonalize, m)?)?;
    m.add_function(wrap_pyfunction!(py_sym_gev_exact_residual, m)?)?;
    m.add_function(wrap_pyfunction!(py_sym_gev_exact_rayleigh, m)?)?;
    m.add_function(wrap_pyfunction!(py_sym_gev_b_orthonormalize, m)?)?;
    m.add_function(wrap_pyfunction!(py_sym_gev_subset_refine, m)?)?;
    m.add_function(wrap_pyfunction!(py_sym_gev_subset_refine_block2, m)?)?;
    m.add_function(wrap_pyfunction!(py_ogita_aishima_sygev_refine, m)?)?;
    m.add_function(wrap_pyfunction!(py_spd_solve_refine, m)?)?;
    Ok(())
}
