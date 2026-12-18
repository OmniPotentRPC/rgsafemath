// MIT License
// Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>

//! PyO3 + NumPy Python bindings for `rgsafemath`.

mod ordered;

use numpy::{
    Element, IntoPyArray, PyArray1, PyArray2, PyReadonlyArray1, PyReadonlyArray2,
    PyUntypedArrayMethods, ndarray,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyCapsule, PyDict};
use rgsafemath_core::{
    CenterMode, DispatchPolicy, ExactGemmArm, ExactGemmSelect, HardwareTopology, OzakiMode,
    ReproAcc, Sum2, WelfordState, acos_certified, acute_angle_rad, angle_rad, asin_certified,
    asinc_certified, asinc_deriv_certified, atan_certified, atan2_certified, bf16_to_f64,
    blue_norm2, centered_crt_gemm_i64, chan_merge, comp_clenshaw, comp_horner, cospi_certified,
    cospi_certified_slice, csr_dot2_residual, dot_bf16_certified, dot_f16_certified, dot_k, dot2,
    dot2_dekker, erf_certified, erfc_certified, erfcx_certified, erfcx_certified_slice,
    exact_dot_f64, exact_fma_ro, exact_gemm_dispatch, exact_sum_f64, exact_sum_sign, exp_certified,
    exp_certified_slice, expm1_certified, f16_to_f64, fab_sum, fast_acc_sum, gemm_bf16_certified,
    gemm_dot2, gemm_exact_residual, gemm_f16_certified, gemv_dot2, global_dispatcher_reset,
    global_dispatcher_set_policy, global_dispatcher_stats, goal_cert_gp_posterior,
    goal_cert_pcg_refine, gram_upper_f64_simd, gram_upper_ozaki_ii, gram_upper_u64,
    half_minus_atan_over_pi, kahan_triangle_area, lambert_w0_certified, lambert_wm1_certified,
    ldexp_f64, ln_certified, ln1p_certified, log_add_exp_certified, log_sinh_positive,
    log_sum_exp_certified, log1mexp, mgs2_reorthogonalize, one_minus_sum, ozaki2_dot, ozaki2_gemm,
    phi1_certified, phi1_certified_slice, phi2_certified, phi2_certified_slice, repro_dot,
    repro_sum, repro_sum_bf16, repro_sum_f16, robust_complex_div, ruiz_equilibrate_with_iters,
    safe_givens, sincospi_certified, sincospi_certified_slice, sinhc_pair_certified,
    sinpi_certified, sinpi_certified_slice, solve_quadratic_real, subspace_angles_rad,
    sum_bf16_certified, sum_f16_certified, sum_k, sum2, unit_roundoff, verify_no_fp_contraction,
    welford_stats,
};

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
    py.allow_threads(move || {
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
    py.allow_threads(move || {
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
    py.allow_threads(move || {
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
    py.allow_threads(move || {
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

fn slice_f64_1d<'a>(arr: &'a PyReadonlyArray1<'_, f64>, label: &str) -> PyResult<&'a [f64]> {
    arr.as_slice()
        .map_err(|_| PyValueError::new_err(format!("{label} must be contiguous 1D float64")))
}

fn slice_f64_2d<'a>(arr: &'a PyReadonlyArray2<'_, f64>, label: &str) -> PyResult<&'a [f64]> {
    arr.as_slice()
        .map_err(|_| PyValueError::new_err(format!("{label} must be C-contiguous 2D float64")))
}

fn slice_u16_2d<'a>(arr: &'a PyReadonlyArray2<'_, u16>, label: &str) -> PyResult<&'a [u16]> {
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
fn py_sum_k(py: Python<'_>, values: PyReadonlyArray1<'_, f64>, k: usize) -> PyResult<f64> {
    let data = slice_f64_1d(&values, "values")?;
    Ok(without_gil(py, data, |data| sum_k(data, k)))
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
    let a_s = slice_f64_2d(&a, "a")?;
    let b_s = slice_f64_2d(&b, "b")?;
    let mut out = vec![0.0_f64; m * n];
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
        .allow_threads(move || {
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
        .allow_threads(move || {
            goal_cert_gp_posterior(&k_vec, &b_vec, &x_vec, &nf_vec, &ks_vec, n, m_rhs)
        })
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
    let a_vec = slice_f64_2d(&a, "a")?.to_vec();
    let b_vec = slice_f64_2d(&b, "b")?.to_vec();
    let vals = py
        .allow_threads(move || exact_gemm_dispatch(&a_vec, &b_vec, m, k, n, select))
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
    let a_vec = a
        .as_slice()
        .map_err(|_| PyValueError::new_err("centered_crt_gemm_i64: a must be C-contiguous int64"))?
        .to_vec();
    let b_vec = b
        .as_slice()
        .map_err(|_| PyValueError::new_err("centered_crt_gemm_i64: b must be C-contiguous int64"))?
        .to_vec();
    let gemm = py
        .allow_threads(move || centered_crt_gemm_i64(&a_vec, &b_vec, m, k, n, center))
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
        .allow_threads(move || {
            goal_cert_gp_posterior(&k_vec, &b_vec, &x_vec, &nf_vec, &ks_vec, n, m_rhs)
        })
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
        .allow_threads(move || {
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
    let indptr_s = indptr.as_slice()?;
    let indices_s = indices.as_slice()?;
    let data_s = data.as_slice()?;
    let x_s = x.as_slice()?;
    let b_s = b.as_slice()?;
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
    py.allow_threads(move || {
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
fn py_one_minus_sum(py: Python<'_>, probs: PyReadonlyArray1<'_, f64>) -> PyResult<f64> {
    let ps = slice_f64_1d(&probs, "probs")?;
    Ok(without_gil(py, ps, one_minus_sum))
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
    let a_s = slice_u16_2d(&a, "a")?;
    let b_s = slice_u16_2d(&b, "b")?;
    let mut out = vec![0.0_f64; m * n];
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
    let a_s = slice_u16_2d(&a, "a")?;
    let b_s = slice_u16_2d(&b, "b")?;
    let mut out = vec![0.0_f64; m * n];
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
fn py_erfcx_certified_slice<'py>(
    py: Python<'py>,
    xs: PyReadonlyArray1<'_, f64>,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    map_slice(py, &xs, erfcx_certified_slice)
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
    let data = slice_f64_1d(&xs, "xs")?;
    let n = data.len();
    let mut s_out = vec![0.0_f64; n];
    let mut c_out = vec![0.0_f64; n];
    let in_addr = data.as_ptr() as usize;
    let s_addr = s_out.as_mut_ptr() as usize;
    let c_addr = c_out.as_mut_ptr() as usize;
    py.allow_threads(move || {
        // SAFETY: `data` stays borrowed by the caller. Both outputs are exclusive.
        let xs = unsafe { ref_at(in_addr, n) };
        let s_dst = unsafe { mut_at(s_addr, n) };
        let c_dst = unsafe { mut_at(c_addr, n) };
        sincospi_certified_slice(xs, s_dst, c_dst);
    });
    Ok((s_out.into_pyarray(py), c_out.into_pyarray(py)))
}

#[pyfunction]
fn py_sinhc_pair_certified(x: f64) -> (f64, f64) {
    sinhc_pair_certified(x)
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
    let (eq, dr, dc, iters) = py.allow_threads(move || {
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
    let (row, rank) = py.allow_threads(move || {
        let mut col = row_major_to_col_major(&owned, m, k);
        let rank = mgs2_reorthogonalize(&mut col, m, k);
        (col_major_to_row_major(&col, m, k), rank)
    });
    Ok((pyarray2(py, (m, k), row)?, rank))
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

fn borrow_dlpack(obj: &Bound<'_, PyAny>) -> PyResult<(OwnedDlpack, usize, *const u8, u8, u8)> {
    let cap_any = obj
        .call_method0("__dlpack__")
        .map_err(|_| PyValueError::new_err("object does not implement __dlpack__"))?;
    let cap = cap_any.downcast::<PyCapsule>()?;
    let ptr = cap.pointer() as *mut DLManagedTensor;
    if ptr.is_null() {
        return Err(PyValueError::new_err("null DLManagedTensor capsule"));
    }
    // Mark capsule consumed per DLPack protocol by renaming to "used_dltensor"
    unsafe {
        pyo3::ffi::PyCapsule_SetName(cap.as_ptr(), c"used_dltensor".as_ptr());
    }
    let guard = OwnedDlpack(ptr);
    let t = unsafe { &(*ptr).dl_tensor };
    if t.device.device_type != 1 || t.dtype.lanes != 1 || t.ndim < 0 {
        return Err(PyValueError::new_err(
            "DLPack tensor must reside on CPU with lanes == 1",
        ));
    }
    let ndim = t.ndim as usize;
    let numel = if ndim == 0 {
        1
    } else {
        let shape = unsafe { core::slice::from_raw_parts(t.shape, ndim) };
        let mut n: usize = 1;
        for &d in shape {
            if d < 0 {
                return Err(PyValueError::new_err("negative DLPack dimension"));
            }
            n = n
                .checked_mul(d as usize)
                .ok_or_else(|| PyValueError::new_err("DLPack size overflow"))?;
        }
        if !t.strides.is_null() && n > 0 {
            let strides = unsafe { core::slice::from_raw_parts(t.strides, ndim) };
            let mut expected: i64 = 1;
            for i in (0..ndim).rev() {
                if shape[i] > 1 && strides[i] != expected {
                    return Err(PyValueError::new_err("DLPack tensor must be C-contiguous"));
                }
                expected *= shape[i];
            }
        }
        n
    };
    let base = if numel == 0 {
        core::ptr::null()
    } else {
        unsafe { (t.data as *const u8).add(t.byte_offset as usize) }
    };
    Ok((guard, numel, base, t.dtype.code, t.dtype.bits))
}

#[pyfunction]
fn py_dlpack_sum2(obj: &Bound<'_, PyAny>) -> PyResult<f64> {
    let py = obj.py();
    let (_guard, n, base, code, bits) = borrow_dlpack(obj)?;
    if n == 0 {
        return Ok(0.0);
    }
    match (code, bits) {
        (2, 64) => {
            let s = unsafe { core::slice::from_raw_parts(base as *const f64, n) };
            Ok(without_gil(py, s, sum2))
        }
        (2, 32) => {
            let s = unsafe { core::slice::from_raw_parts(base as *const f32, n) };
            Ok(without_gil(py, s, |s| {
                let mut acc = Sum2::new();
                for &x in s {
                    acc.add(x as f64);
                }
                acc.value()
            }))
        }
        (2, 16) => {
            let s = unsafe { core::slice::from_raw_parts(base as *const u16, n) };
            Ok(without_gil(py, s, sum_f16_certified))
        }
        (4, 16) => {
            let s = unsafe { core::slice::from_raw_parts(base as *const u16, n) };
            Ok(without_gil(py, s, sum_bf16_certified))
        }
        _ => Err(PyValueError::new_err(
            "unsupported DLPack dtype (supported: float64, float32, float16, bfloat16)",
        )),
    }
}

#[pyfunction]
fn py_dlpack_repro_sum(obj: &Bound<'_, PyAny>) -> PyResult<f64> {
    let py = obj.py();
    let (_guard, n, base, code, bits) = borrow_dlpack(obj)?;
    if n == 0 {
        return Ok(0.0);
    }
    match (code, bits) {
        (2, 64) => {
            let s = unsafe { core::slice::from_raw_parts(base as *const f64, n) };
            Ok(without_gil(py, s, repro_sum))
        }
        (2, 32) => {
            let s = unsafe { core::slice::from_raw_parts(base as *const f32, n) };
            Ok(without_gil(py, s, |s| {
                let mut acc = ReproAcc::new();
                for &x in s {
                    acc.add(x as f64);
                }
                acc.finalize()
            }))
        }
        (2, 16) => {
            let s = unsafe { core::slice::from_raw_parts(base as *const u16, n) };
            Ok(without_gil(py, s, repro_sum_f16))
        }
        (4, 16) => {
            let s = unsafe { core::slice::from_raw_parts(base as *const u16, n) };
            Ok(without_gil(py, s, repro_sum_bf16))
        }
        _ => Err(PyValueError::new_err(
            "unsupported DLPack dtype (supported: float64, float32, float16, bfloat16)",
        )),
    }
}

#[pyfunction]
fn py_dlpack_dot2(x: &Bound<'_, PyAny>, y: &Bound<'_, PyAny>) -> PyResult<f64> {
    let py = x.py();
    let (_gx, nx, bx, cx, bits_x) = borrow_dlpack(x)?;
    let (_gy, ny, by, cy, bits_y) = borrow_dlpack(y)?;
    if nx != ny || cx != cy || bits_x != bits_y {
        return Err(PyValueError::new_err(
            "DLPack tensors must match in length and dtype",
        ));
    }
    if nx == 0 {
        return Ok(0.0);
    }
    match (cx, bits_x) {
        (2, 64) => {
            let sx = unsafe { core::slice::from_raw_parts(bx as *const f64, nx) };
            let sy = unsafe { core::slice::from_raw_parts(by as *const f64, nx) };
            Ok(without_gil2(py, sx, sy, dot2))
        }
        (2, 32) => {
            let sx = unsafe { core::slice::from_raw_parts(bx as *const f32, nx) };
            let sy = unsafe { core::slice::from_raw_parts(by as *const f32, nx) };
            Ok(without_gil2(py, sx, sy, |sx, sy| {
                let mut acc = Sum2::new();
                for i in 0..nx {
                    acc.add_prod(sx[i] as f64, sy[i] as f64);
                }
                acc.value()
            }))
        }
        (2, 16) => {
            let sx = unsafe { core::slice::from_raw_parts(bx as *const u16, nx) };
            let sy = unsafe { core::slice::from_raw_parts(by as *const u16, nx) };
            Ok(without_gil2(py, sx, sy, dot_f16_certified))
        }
        (4, 16) => {
            let sx = unsafe { core::slice::from_raw_parts(bx as *const u16, nx) };
            let sy = unsafe { core::slice::from_raw_parts(by as *const u16, nx) };
            Ok(without_gil2(py, sx, sy, dot_bf16_certified))
        }
        _ => Err(PyValueError::new_err(
            "unsupported DLPack dtype (supported: float64, float32, float16, bfloat16)",
        )),
    }
}

#[pyfunction]
fn py_dlpack_repro_dot(x: &Bound<'_, PyAny>, y: &Bound<'_, PyAny>) -> PyResult<f64> {
    let py = x.py();
    let (_gx, nx, bx, cx, bits_x) = borrow_dlpack(x)?;
    let (_gy, ny, by, cy, bits_y) = borrow_dlpack(y)?;
    if nx != ny || cx != cy || bits_x != bits_y {
        return Err(PyValueError::new_err(
            "DLPack tensors must match in length and dtype",
        ));
    }
    if nx == 0 {
        return Ok(0.0);
    }
    match (cx, bits_x) {
        (2, 64) => {
            let sx = unsafe { core::slice::from_raw_parts(bx as *const f64, nx) };
            let sy = unsafe { core::slice::from_raw_parts(by as *const f64, nx) };
            Ok(without_gil2(py, sx, sy, repro_dot))
        }
        (2, 32) => {
            let sx = unsafe { core::slice::from_raw_parts(bx as *const f32, nx) };
            let sy = unsafe { core::slice::from_raw_parts(by as *const f32, nx) };
            Ok(without_gil2(py, sx, sy, |sx, sy| {
                let mut acc = ReproAcc::new();
                for i in 0..nx {
                    acc.add_prod(sx[i] as f64, sy[i] as f64);
                }
                acc.finalize()
            }))
        }
        (2, 16) => {
            let sx = unsafe { core::slice::from_raw_parts(bx as *const u16, nx) };
            let sy = unsafe { core::slice::from_raw_parts(by as *const u16, nx) };
            Ok(without_gil2(py, sx, sy, |sx, sy| {
                let mut acc = ReproAcc::new();
                for i in 0..nx {
                    acc.add_prod(f16_to_f64(sx[i]), f16_to_f64(sy[i]));
                }
                acc.finalize()
            }))
        }
        (4, 16) => {
            let sx = unsafe { core::slice::from_raw_parts(bx as *const u16, nx) };
            let sy = unsafe { core::slice::from_raw_parts(by as *const u16, nx) };
            Ok(without_gil2(py, sx, sy, |sx, sy| {
                let mut acc = ReproAcc::new();
                for i in 0..nx {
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

// `gil_used = false` parses on PyO3 0.24 with `abi3-py310`. The stable ABI
// does not expose `PyUnstable_Module_SetGIL`, so the flag is a no-op there.
// Array kernels still release the GIL through `Python::allow_threads`.
#[pymodule(gil_used = false)]
fn _rgsafemath(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<ordered::PyOrderedF64>()?;
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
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
    m.add_function(wrap_pyfunction!(py_erfcx_certified_slice, m)?)?;
    m.add_function(wrap_pyfunction!(py_phi1_certified_slice, m)?)?;
    m.add_function(wrap_pyfunction!(py_phi2_certified_slice, m)?)?;
    m.add_function(wrap_pyfunction!(py_sinpi_certified_slice, m)?)?;
    m.add_function(wrap_pyfunction!(py_cospi_certified_slice, m)?)?;
    m.add_function(wrap_pyfunction!(py_sincospi_certified, m)?)?;
    m.add_function(wrap_pyfunction!(py_sincospi_certified_slice, m)?)?;
    m.add_function(wrap_pyfunction!(py_sinhc_pair_certified, m)?)?;
    m.add_function(wrap_pyfunction!(py_ldexp_f64, m)?)?;
    m.add_function(wrap_pyfunction!(py_atan2_certified, m)?)?;
    m.add_function(wrap_pyfunction!(py_asin_certified, m)?)?;
    m.add_function(wrap_pyfunction!(py_acos_certified, m)?)?;
    m.add_function(wrap_pyfunction!(py_blue_norm2, m)?)?;
    m.add_function(wrap_pyfunction!(py_angle_rad, m)?)?;
    m.add_function(wrap_pyfunction!(py_acute_angle_rad, m)?)?;
    m.add_function(wrap_pyfunction!(py_subspace_angles_rad, m)?)?;
    m.add_function(wrap_pyfunction!(py_log1mexp, m)?)?;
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
    Ok(())
}
