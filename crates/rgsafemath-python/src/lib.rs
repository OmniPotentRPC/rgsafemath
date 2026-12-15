// MIT License
// Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>

//! PyO3 + NumPy Python bindings for `rgsafemath`.

use numpy::{
    IntoPyArray, PyArray1, PyArray2, PyReadonlyArray1, PyReadonlyArray2, PyUntypedArrayMethods,
    ndarray,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use rgsafemath_core::{
    OzakiMode, atan_certified, cospi_certified, csr_dot2_residual, dot_k, dot2, dot2_dekker,
    erf_certified, erfc_certified, erfcx_certified, exact_dot_f64, exact_fma_ro, exact_sum_f64,
    exp_certified, expm1_certified, gemm_dot2, gemv_dot2, gram_upper_f64_simd, gram_upper_ozaki_ii,
    gram_upper_u64, half_minus_atan_over_pi, lambert_w0_certified, lambert_wm1_certified,
    ln_certified, ln1p_certified, log_add_exp_certified, log_sum_exp_certified, one_minus_sum,
    ozaki2_dot, ozaki2_gemm, phi1_certified, phi2_certified, sinpi_certified, sum_k, sum2,
    unit_roundoff, verify_no_fp_contraction,
};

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
fn py_sum2(values: PyReadonlyArray1<'_, f64>) -> PyResult<f64> {
    let s = values
        .as_slice()
        .map_err(|_| PyValueError::new_err("values must be contiguous 1D float64"))?;
    Ok(sum2(s))
}

#[pyfunction]
fn py_sum_k(values: PyReadonlyArray1<'_, f64>, k: usize) -> PyResult<f64> {
    let s = values
        .as_slice()
        .map_err(|_| PyValueError::new_err("values must be contiguous 1D float64"))?;
    Ok(sum_k(s, k))
}

#[pyfunction]
fn py_dot2(x: PyReadonlyArray1<'_, f64>, y: PyReadonlyArray1<'_, f64>) -> PyResult<f64> {
    let xs = x
        .as_slice()
        .map_err(|_| PyValueError::new_err("x must be contiguous 1D float64"))?;
    let ys = y
        .as_slice()
        .map_err(|_| PyValueError::new_err("y must be contiguous 1D float64"))?;
    if xs.len() != ys.len() {
        return Err(PyValueError::new_err("x and y must have identical lengths"));
    }
    Ok(dot2(xs, ys))
}

#[pyfunction]
fn py_dot2_dekker(x: PyReadonlyArray1<'_, f64>, y: PyReadonlyArray1<'_, f64>) -> PyResult<f64> {
    let xs = x
        .as_slice()
        .map_err(|_| PyValueError::new_err("x must be contiguous 1D float64"))?;
    let ys = y
        .as_slice()
        .map_err(|_| PyValueError::new_err("y must be contiguous 1D float64"))?;
    if xs.len() != ys.len() {
        return Err(PyValueError::new_err("x and y must have identical lengths"));
    }
    Ok(dot2_dekker(xs, ys))
}

#[pyfunction]
fn py_dot_k(x: PyReadonlyArray1<'_, f64>, y: PyReadonlyArray1<'_, f64>, k: usize) -> PyResult<f64> {
    let xs = x
        .as_slice()
        .map_err(|_| PyValueError::new_err("x must be contiguous 1D float64"))?;
    let ys = y
        .as_slice()
        .map_err(|_| PyValueError::new_err("y must be contiguous 1D float64"))?;
    if xs.len() != ys.len() {
        return Err(PyValueError::new_err("x and y must have identical lengths"));
    }
    Ok(dot_k(xs, ys, k))
}

#[pyfunction]
fn py_exact_sum(values: PyReadonlyArray1<'_, f64>) -> PyResult<f64> {
    let s = values
        .as_slice()
        .map_err(|_| PyValueError::new_err("values must be contiguous 1D float64"))?;
    Ok(exact_sum_f64(s))
}

#[pyfunction]
fn py_exact_dot(x: PyReadonlyArray1<'_, f64>, y: PyReadonlyArray1<'_, f64>) -> PyResult<f64> {
    let xs = x
        .as_slice()
        .map_err(|_| PyValueError::new_err("x must be contiguous 1D float64"))?;
    let ys = y
        .as_slice()
        .map_err(|_| PyValueError::new_err("y must be contiguous 1D float64"))?;
    if xs.len() != ys.len() {
        return Err(PyValueError::new_err("x and y must have identical lengths"));
    }
    Ok(exact_dot_f64(xs, ys))
}

#[pyfunction]
fn py_gemv_dot2<'py>(
    py: Python<'py>,
    a: PyReadonlyArray2<'_, f64>,
    x: PyReadonlyArray1<'_, f64>,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let shape = a.shape();
    let (m, k) = (shape[0], shape[1]);
    let a_s = a
        .as_slice()
        .map_err(|_| PyValueError::new_err("a must be C-contiguous 2D float64"))?;
    let x_s = x
        .as_slice()
        .map_err(|_| PyValueError::new_err("x must be contiguous 1D float64"))?;
    if x_s.len() != k {
        return Err(PyValueError::new_err("dimension mismatch between a and x"));
    }
    let mut out = vec![0.0_f64; m];
    gemv_dot2(a_s, m, k, x_s, &mut out);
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
        return Err(PyValueError::new_err("inner dimensions of a and b must match"));
    }
    let a_s = a
        .as_slice()
        .map_err(|_| PyValueError::new_err("a must be C-contiguous 2D float64"))?;
    let b_s = b
        .as_slice()
        .map_err(|_| PyValueError::new_err("b must be C-contiguous 2D float64"))?;
    let mut out = vec![0.0_f64; m * n];
    gemm_dot2(a_s, b_s, m, k, n, &mut out);
    let arr = ndarray::Array2::from_shape_vec((m, n), out)
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok(arr.into_pyarray(py))
}

#[pyfunction]
#[pyo3(signature = (x, y, certified=true))]
fn py_ozaki2_dot(
    x: PyReadonlyArray1<'_, f64>,
    y: PyReadonlyArray1<'_, f64>,
    certified: bool,
) -> PyResult<(f64, Option<f64>)> {
    let xs = x
        .as_slice()
        .map_err(|_| PyValueError::new_err("x must be contiguous 1D float64"))?;
    let ys = y
        .as_slice()
        .map_err(|_| PyValueError::new_err("y must be contiguous 1D float64"))?;
    if xs.len() != ys.len() {
        return Err(PyValueError::new_err("x and y must have identical lengths"));
    }
    let mode = if certified {
        OzakiMode::Certified
    } else {
        OzakiMode::Accurate
    };
    let (val, bnd, _) = ozaki2_dot(xs, ys, mode);
    Ok((val, bnd))
}

#[pyfunction]
#[pyo3(signature = (a, b, certified=true))]
fn py_ozaki2_gemm<'py>(
    py: Python<'py>,
    a: PyReadonlyArray2<'_, f64>,
    b: PyReadonlyArray2<'_, f64>,
    certified: bool,
) -> PyResult<(Bound<'py, PyArray2<f64>>, Option<Bound<'py, PyArray2<f64>>>)> {
    let (m, k) = (a.shape()[0], a.shape()[1]);
    let (kb, n) = (b.shape()[0], b.shape()[1]);
    if k != kb {
        return Err(PyValueError::new_err("inner dimensions of a and b must match"));
    }
    let a_s = a
        .as_slice()
        .map_err(|_| PyValueError::new_err("a must be C-contiguous 2D float64"))?;
    let b_s = b
        .as_slice()
        .map_err(|_| PyValueError::new_err("b must be C-contiguous 2D float64"))?;
    let mode = if certified {
        OzakiMode::Certified
    } else {
        OzakiMode::Accurate
    };
    let res = ozaki2_gemm(a_s, b_s, m, k, n, mode);
    let val_arr = ndarray::Array2::from_shape_vec((m, n), res.value)
        .map_err(|e| PyValueError::new_err(e.to_string()))?
        .into_pyarray(py);
    let bnd_arr = match res.abs_bound {
        Some(bv) => Some(
            ndarray::Array2::from_shape_vec((m, n), bv)
                .map_err(|e| PyValueError::new_err(e.to_string()))?
                .into_pyarray(py),
        ),
        None => None,
    };
    Ok((val_arr, bnd_arr))
}

#[pyfunction]
fn py_gram_upper_u64<'py>(
    py: Python<'py>,
    rows: PyReadonlyArray2<'_, u16>,
) -> PyResult<(Bound<'py, PyArray2<u64>>, Bound<'py, PyArray1<u64>>)> {
    let cols = rows.shape()[1];
    let s = rows
        .as_slice()
        .map_err(|_| PyValueError::new_err("rows must be C-contiguous 2D uint16"))?;
    let (g, m) = gram_upper_u64(s, cols);
    let g_arr = ndarray::Array2::from_shape_vec((cols, cols), g)
        .map_err(|e| PyValueError::new_err(e.to_string()))?
        .into_pyarray(py);
    Ok((g_arr, m.into_pyarray(py)))
}

#[pyfunction]
fn py_gram_upper_f64_simd<'py>(
    py: Python<'py>,
    rows: PyReadonlyArray2<'_, u16>,
) -> PyResult<(Bound<'py, PyArray2<f64>>, Bound<'py, PyArray1<f64>>)> {
    let cols = rows.shape()[1];
    let s = rows
        .as_slice()
        .map_err(|_| PyValueError::new_err("rows must be C-contiguous 2D uint16"))?;
    let (g, m) = gram_upper_f64_simd(s, cols);
    let g_arr = ndarray::Array2::from_shape_vec((cols, cols), g)
        .map_err(|e| PyValueError::new_err(e.to_string()))?
        .into_pyarray(py);
    Ok((g_arr, m.into_pyarray(py)))
}

#[pyfunction]
fn py_gram_upper_ozaki_ii<'py>(
    py: Python<'py>,
    rows: PyReadonlyArray2<'_, u16>,
) -> PyResult<(Bound<'py, PyArray2<u64>>, Bound<'py, PyArray1<u64>>)> {
    let cols = rows.shape()[1];
    let s = rows
        .as_slice()
        .map_err(|_| PyValueError::new_err("rows must be C-contiguous 2D uint16"))?;
    let (g, m) = gram_upper_ozaki_ii(s, cols).map_err(|e| PyValueError::new_err(e.to_string()))?;
    let g_arr = ndarray::Array2::from_shape_vec((cols, cols), g)
        .map_err(|e| PyValueError::new_err(e.to_string()))?
        .into_pyarray(py);
    Ok((g_arr, m.into_pyarray(py)))
}

#[pyfunction]
fn py_csr_dot2_residual<'py>(
    py: Python<'py>,
    indptr: PyReadonlyArray1<'_, usize>,
    indices: PyReadonlyArray1<'_, usize>,
    data: PyReadonlyArray1<'_, f64>,
    x: PyReadonlyArray2<'_, f64>,
    b: PyReadonlyArray2<'_, f64>,
) -> PyResult<(Bound<'py, PyArray2<f64>>, Bound<'py, PyArray2<f64>>)> {
    let m = b.shape()[0];
    let rhs_cols = b.shape()[1];
    let mut out_r = vec![0.0_f64; m * rhs_cols];
    let mut out_abs = vec![0.0_f64; m * rhs_cols];
    csr_dot2_residual(
        indptr.as_slice()?,
        indices.as_slice()?,
        data.as_slice()?,
        x.as_slice()?,
        b.as_slice()?,
        m,
        rhs_cols,
        &mut out_r,
        Some(&mut out_abs),
    );
    let r_arr = ndarray::Array2::from_shape_vec((m, rhs_cols), out_r)
        .map_err(|e| PyValueError::new_err(e.to_string()))?
        .into_pyarray(py);
    let a_arr = ndarray::Array2::from_shape_vec((m, rhs_cols), out_abs)
        .map_err(|e| PyValueError::new_err(e.to_string()))?
        .into_pyarray(py);
    Ok((r_arr, a_arr))
}

#[pyfunction]
fn py_ln_certified(x: f64) -> f64 {
    ln_certified(x)
}

#[pyfunction]
fn py_ln1p_certified(t: f64) -> f64 {
    ln1p_certified(t)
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
fn py_one_minus_sum(probs: PyReadonlyArray1<'_, f64>) -> PyResult<f64> {
    let ps = probs
        .as_slice()
        .map_err(|_| PyValueError::new_err("probs must be contiguous 1D float64"))?;
    Ok(one_minus_sum(ps))
}

#[pyfunction]
fn py_erfcx_certified(x: f64) -> f64 {
    erfcx_certified(x)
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
fn py_log_sum_exp_certified(xs: PyReadonlyArray1<'_, f64>) -> PyResult<f64> {
    let s = xs
        .as_slice()
        .map_err(|_| PyValueError::new_err("xs must be contiguous 1D float64"))?;
    Ok(log_sum_exp_certified(s))
}

#[pymodule]
fn _rgsafemath(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("__version__", "0.2.0")?;
    m.add_function(wrap_pyfunction!(py_verify_no_fp_contraction, m)?)?;
    m.add_function(wrap_pyfunction!(py_unit_roundoff, m)?)?;
    m.add_function(wrap_pyfunction!(py_exact_fma, m)?)?;
    m.add_function(wrap_pyfunction!(py_sum2, m)?)?;
    m.add_function(wrap_pyfunction!(py_sum_k, m)?)?;
    m.add_function(wrap_pyfunction!(py_dot2, m)?)?;
    m.add_function(wrap_pyfunction!(py_dot2_dekker, m)?)?;
    m.add_function(wrap_pyfunction!(py_dot_k, m)?)?;
    m.add_function(wrap_pyfunction!(py_exact_sum, m)?)?;
    m.add_function(wrap_pyfunction!(py_exact_dot, m)?)?;
    m.add_function(wrap_pyfunction!(py_gemv_dot2, m)?)?;
    m.add_function(wrap_pyfunction!(py_gemm_dot2, m)?)?;
    m.add_function(wrap_pyfunction!(py_ozaki2_dot, m)?)?;
    m.add_function(wrap_pyfunction!(py_ozaki2_gemm, m)?)?;
    m.add_function(wrap_pyfunction!(py_gram_upper_u64, m)?)?;
    m.add_function(wrap_pyfunction!(py_gram_upper_f64_simd, m)?)?;
    m.add_function(wrap_pyfunction!(py_gram_upper_ozaki_ii, m)?)?;
    m.add_function(wrap_pyfunction!(py_csr_dot2_residual, m)?)?;
    m.add_function(wrap_pyfunction!(py_ln_certified, m)?)?;
    m.add_function(wrap_pyfunction!(py_ln1p_certified, m)?)?;
    m.add_function(wrap_pyfunction!(py_exp_certified, m)?)?;
    m.add_function(wrap_pyfunction!(py_expm1_certified, m)?)?;
    m.add_function(wrap_pyfunction!(py_atan_certified, m)?)?;
    m.add_function(wrap_pyfunction!(py_half_minus_atan_over_pi, m)?)?;
    m.add_function(wrap_pyfunction!(py_one_minus_sum, m)?)?;
    m.add_function(wrap_pyfunction!(py_erfcx_certified, m)?)?;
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
    Ok(())
}
