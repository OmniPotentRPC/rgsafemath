// MIT License
// Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>

//! Eigenvalues, linear systems and bases. A matrix is a 2-D array.

use numpy::IntoPyArray;
use pyo3::exceptions::PyRuntimeError;
use pyo3::prelude::*;
use pyo3::types::PyTuple;
use rgsafemath_core::{ExactGevError, GevRefineReport, GthError};

use crate::arguments::{count, nonnegative, refused, value_error};
use crate::arrays::{
    Array, Numbers, Output, Vector, addresses, check_memory, new_array, product_work, reals, run,
};

/// Angles in radians between the spaces that the columns of ``q_a`` and of ``q_b`` span.
///
/// The columns of each matrix are orthogonal and have the length 1. The angles are in ascending
/// order, one for each column of the matrix that has fewer.
///
/// >>> rgsafemath.subspace_angles_rad([[1.0], [0.0]], [[0.0], [1.0]])
/// array([1.57079633])
#[pyfunction]
pub fn subspace_angles_rad<'py>(
    q_a: &Bound<'py, PyAny>,
    q_b: &Bound<'py, PyAny>,
) -> PyResult<Vector<'py>> {
    let py = q_a.py();
    let (q_a, q_b) = (reals(q_a, "q_a")?, reals(q_b, "q_b")?);
    let ((m, k), (rows, n)) = (q_a.matrix("q_a")?, q_b.matrix("q_b")?);
    if rows != m {
        return Err(value_error(format!(
            "q_a and q_b must have the same number of rows, got {m} and {rows}"
        )));
    }
    if m != 0 {
        check_memory(py, &[k, n])?;
    }
    let (a, b) = (&q_a[..], &q_b[..]);
    let angles = run(py, product_work(16, [m, k, n]), || {
        rgsafemath_core::subspace_angles_rad(&transposed(a, m, k), &transposed(b, m, n), m, k, n)
    });
    Ok(angles.into_pyarray(py))
}

/// Certified 3x3 lattice cell determinant, volume, singular values, condition, and rank.
///
/// Returns ``(signed_volume, volume, singular_values, condition_number, rank)`` for a ``(3, 3)``
/// row-major lattice matrix ``h``. Pass ``tol <= 0.0`` for the default singular-value threshold.
///
/// >>> sv, v, s, cond, r = rgsafemath.cell_geometry_certified(
/// ...     [[3.0, 0.0, 0.0], [0.0, 4.0, 0.0], [0.0, 0.0, 5.0]]
/// ... )
/// >>> (sv, v, r)
/// (60.0, 60.0, 3)
#[pyfunction]
#[pyo3(signature = (h, tol=0.0))]
#[allow(clippy::type_complexity)]
pub fn cell_geometry_certified<'py>(
    h: &Bound<'py, PyAny>,
    tol: f64,
) -> PyResult<(f64, f64, Vector<'py>, f64, u32)> {
    let py = h.py();
    let arr = reals(h, "h")?;
    arr.check_shape("h", &[3, 3])?;
    let s = &arr[..];
    let rows = [[s[0], s[1], s[2]], [s[3], s[4], s[5]], [s[6], s[7], s[8]]];
    let g = rgsafemath_core::cell_geometry_certified(&rows, tol);
    Ok((
        g.signed_volume,
        g.volume,
        g.singular_values.to_vec().into_pyarray(py),
        g.condition_number,
        g.rank,
    ))
}

/// Certified 3x3 triclinic cell matrix and geometry from lengths and angles in degrees.
///
/// Returns ``(h, volume, singular_values, condition_number, rank)`` where ``h`` is ``(3, 3)``.
///
/// >>> h, v, s, cond, r = rgsafemath.triclinic_cell_certified(3.0, 4.0, 5.0, 90.0, 90.0, 90.0)
/// >>> (v, r)
/// (60.0, 3)
#[pyfunction]
#[allow(clippy::type_complexity)]
pub fn triclinic_cell_certified<'py>(
    py: Python<'py>,
    a: f64,
    b: f64,
    c: f64,
    alpha_deg: f64,
    beta_deg: f64,
    gamma_deg: f64,
) -> PyResult<(Array<'py>, f64, Vector<'py>, f64, u32)> {
    let cell = rgsafemath_core::triclinic_cell_certified(a, b, c, alpha_deg, beta_deg, gamma_deg);
    Ok((
        new_array(py, &[3, 3], cell.h.to_vec())?,
        cell.volume,
        cell.singular_values.to_vec().into_pyarray(py),
        cell.condition_number,
        cell.rank,
    ))
}

/// Scales the rows and the columns of ``a`` until the largest magnitude in each is near 1.
///
/// Returns ``(scaled, rows, columns, iterations)``. Up to rounding, ``scaled`` is
/// ``rows[:, None] * a * columns``. The iteration ends if the largest magnitudes differ from 1 by
/// at most ``tol``, or after ``max_iters`` steps. A matrix with a NaN or an infinity gives NaN in
/// every array and 0 iterations.
///
/// >>> scaled, rows, columns, iterations = rgsafemath.ruiz_equilibrate([[4.0, 0.0], [0.0, 1.0]])
/// >>> scaled
/// array([[1., 0.],
///        [0., 1.]])
#[pyfunction]
#[pyo3(signature = (a, max_iters=100, tol=1e-12))]
pub fn ruiz_equilibrate<'py>(
    a: &Bound<'py, PyAny>,
    #[pyo3(from_py_with = crate::arguments::arg_i64_max_iters)] max_iters: i64,
    #[pyo3(from_py_with = crate::arguments::arg_f64_tol)] tol: f64,
) -> PyResult<(Array<'py>, Vector<'py>, Vector<'py>, usize)> {
    let py = a.py();
    let max_iters: usize = count(max_iters, "max_iters")?;
    let a = reals(a, "a")?;
    let (m, n) = a.matrix("a")?;
    let mut scaled = Output::new(py, &[m, n])?;
    let (a, elements) = (&a[..], scaled.elements());
    let (rows, columns, iterations) = run(py, a.len().saturating_mul(32), || {
        elements.copy_from_slice(a);
        rgsafemath_core::ruiz_equilibrate_with_iters(elements, m, n, max_iters, tol)
    });
    let (rows, columns) = (rows.into_pyarray(py), columns.into_pyarray(py));
    Ok((scaled.finish()?, rows, columns, iterations))
}

/// Orthonormal basis of the columns of ``q``.
///
/// Returns ``(basis, rank)``. ``basis`` has the shape of ``q``. A column of ``q`` that depends on
/// the ones before it gives a column of zeros, and ``rank`` counts the others. A column with a
/// NaN or an infinity and every column after it are all NaN, and ``rank`` counts only the columns
/// before them.
///
/// >>> basis, rank = rgsafemath.mgs2_reorthogonalize([[3.0, 0.0], [4.0, 0.0]])
/// >>> basis
/// array([[0.6, 0. ],
///        [0.8, 0. ]])
/// >>> rank
/// 1
#[pyfunction]
pub fn mgs2_reorthogonalize<'py>(q: &Bound<'py, PyAny>) -> PyResult<(Array<'py>, usize)> {
    let py = q.py();
    let q = reals(q, "q")?;
    let (m, k) = q.matrix("q")?;
    let q = &q[..];
    let (basis, rank) = run(py, product_work(16, [m, k, k]), || {
        let mut columns = transposed(q, m, k);
        let rank = rgsafemath_core::mgs2_reorthogonalize(&mut columns, m, k);
        (transposed(&columns, k, m), rank)
    });
    Ok((new_array(py, &[m, k], basis)?, rank))
}

/// ``a @ x - b @ x @ diag(lam)``, each element rounded once from its exact value.
///
/// ``a`` and ``b`` are ``(n, n)`` matrices. The columns of the ``(n, m)`` matrix ``x`` are
/// approximate eigenvectors for the ``m`` eigenvalues ``lam``. ``out`` is an array for the result.
///
/// >>> rgsafemath.sym_gev_exact_residual([[2.0]], [[1.0]], [[3.0]], [1.5])
/// array([[1.5]])
#[pyfunction]
#[pyo3(signature = (a, b, x, lam, *, out=None))]
pub fn sym_gev_exact_residual<'py>(
    a: &Bound<'py, PyAny>,
    b: &Bound<'py, PyAny>,
    x: &Bound<'py, PyAny>,
    lam: &Bound<'py, PyAny>,
    out: Option<&Bound<'py, PyAny>>,
) -> PyResult<Array<'py>> {
    let py = a.py();
    let (a, b, x, lam) = (
        reals(a, "a")?,
        reals(b, "b")?,
        reals(x, "x")?,
        reals(lam, "lam")?,
    );
    let n = same_square(&a, &b)?;
    let m = vectors(&x, &lam, n)?;
    let (a, b, x, lam) = (&a[..], &b[..], &x[..], &lam[..]);
    let inputs = [addresses(a), addresses(b), addresses(x), addresses(lam)];
    let mut result = Output::place(py, out, &[n, m], &inputs)?;
    let residual = result.elements();
    run(py, product_work(8, [n, n, m]), || {
        rgsafemath_core::sym_gev_exact_residual(a, b, x, lam, n, m, residual)
    })
    .map_err(|err| failed(err, &[("a", a), ("b", b), ("x", x), ("lam", lam)]))?;
    result.finish()
}

/// Rayleigh quotient of the vector ``x`` for the ``(n, n)`` matrices ``a`` and ``b``.
///
/// Returns ``(quotient, x @ a @ x, x @ b @ x)``, each from exact sums. ``x @ b @ x`` must be
/// positive.
///
/// >>> rgsafemath.sym_gev_exact_rayleigh([[1.0, 0.0], [0.0, 3.0]], np.eye(2), [1.0, 1.0])
/// (2.0, 4.0, 2.0)
#[pyfunction]
pub fn sym_gev_exact_rayleigh(
    a: &Bound<'_, PyAny>,
    b: &Bound<'_, PyAny>,
    x: &Bound<'_, PyAny>,
) -> PyResult<(f64, f64, f64)> {
    let py = a.py();
    let (a, b, x) = (reals(a, "a")?, reals(b, "b")?, reals(x, "x")?);
    let n = same_square(&a, &b)?;
    x.check_len("x", n)?;
    let (a, b, x) = (&a[..], &b[..], &x[..]);
    run(py, product_work(8, [n, n, 1]), || {
        rgsafemath_core::sym_gev_exact_rayleigh(a, b, x, n)
    })
    .map_err(|err| failed(err, &[("a", a), ("b", b), ("x", x)]))
}

/// Makes the columns of ``x`` orthonormal in the inner product ``v @ b @ w``.
///
/// ``b`` is a symmetric positive definite ``(n, n)`` matrix, and ``x`` has the shape ``(n, m)``.
/// Returns ``(basis, error)``, where ``error`` is the largest magnitude of an element of
/// ``basis.T @ b @ basis - np.eye(m)``.
///
/// >>> basis, error = rgsafemath.sym_gev_b_orthonormalize([[4.0]], [[3.0]])
/// >>> basis
/// array([[0.5]])
#[pyfunction]
pub fn sym_gev_b_orthonormalize<'py>(
    b: &Bound<'py, PyAny>,
    x: &Bound<'py, PyAny>,
) -> PyResult<(Array<'py>, f64)> {
    let py = b.py();
    let (b, x) = (reals(b, "b")?, reals(x, "x")?);
    let (n, (_, m)) = (b.square("b")?, x.matrix("x")?);
    x.check_shape("x", &[n, m])?;
    let (b, x) = (&b[..], &x[..]);
    let (basis, error) = run(py, product_work(64, [n, n, m]), || {
        let mut columns = transposed(x, n, m);
        // A symmetric matrix is the same in both orders.
        rgsafemath_core::sym_gev_b_orthonormalize_colmajor(b, &mut columns, n, m)
            .map(|error| (transposed(&columns, m, n), error))
    })
    .map_err(|err| failed(err, &[("b", b), ("x", x)]))?;
    Ok((new_array(py, &[n, m], basis)?, error))
}

/// The dictionary that describes improved eigenvalues and eigenvectors.
#[derive(IntoPyObject)]
pub struct Refined<'py> {
    x: Array<'py>,
    lam: Vector<'py>,
    iters_used: usize,
    max_rel_residual: f64,
    max_b_orth_err: f64,
    weyl_eig_bounds: Vector<'py>,
    kato_temple_bounds: Vector<'py>,
    converged: bool,
}

/// Improves approximate eigenvalues and eigenvectors of ``a @ x = lam * b @ x``.
///
/// ``a`` is a symmetric and ``b`` a symmetric positive definite ``(n, n)`` matrix. The columns of
/// the ``(n, m)`` matrix ``x`` belong to the ``m`` numbers ``lam``. At most ``max_iters`` steps
/// run, until the relative residuals are at most ``tol``.
///
/// Returns a dictionary with these entries:
///
/// - ``x`` and ``lam``: the improved vectors and values,
/// - ``iters_used``: the number of steps,
/// - ``max_rel_residual``: the largest relative residual,
/// - ``max_b_orth_err``: the largest magnitude of an element of ``x.T @ b @ x - np.eye(m)``,
/// - ``weyl_eig_bounds`` and ``kato_temple_bounds``: two bounds of the error of each value,
/// - ``converged``: whether every vector meets ``tol``.
///
/// >>> a, b = np.diag([1.0, 3.0]), np.eye(2)
/// >>> refined = rgsafemath.sym_gev_subset_refine(a, b, x=[[1.0], [0.01]], lam=[1.1])
/// >>> refined["lam"]
/// array([1.])
/// >>> refined["converged"]
/// True
#[pyfunction]
#[pyo3(signature = (a, b, x, lam, max_iters=4, tol=1e-13))]
pub fn sym_gev_subset_refine<'py>(
    a: &Bound<'py, PyAny>,
    b: &Bound<'py, PyAny>,
    x: &Bound<'py, PyAny>,
    lam: &Bound<'py, PyAny>,
    #[pyo3(from_py_with = crate::arguments::arg_i64_max_iters)] max_iters: i64,
    #[pyo3(from_py_with = crate::arguments::arg_f64_tol)] tol: f64,
) -> PyResult<Refined<'py>> {
    let (max_iters, tol) = (count(max_iters, "max_iters")?, nonnegative(tol, "tol")?);
    let (a, b, x, lam) = (
        reals(a, "a")?,
        reals(b, "b")?,
        reals(x, "x")?,
        reals(lam, "lam")?,
    );
    let n = same_square(&a, &b)?;
    let (a, b) = (&a[..], &b[..]);
    refine(n, &x, &lam, &[("a", a), ("b", b)], |x, lam, m| {
        rgsafemath_core::sym_gev_subset_refine(a, b, x, lam, n, m, max_iters, tol)
    })
}

/// ``sym_gev_subset_refine`` for a ``b`` that has the matrix ``s11`` twice on its diagonal.
///
/// ``s11`` has the shape ``(n / 2, n / 2)``, and the rest of ``b`` is zero. ``l11`` is the lower
/// Cholesky factor of ``diag(d_scale) @ s11 @ diag(d_scale)`` with ``n / 2`` positive numbers
/// ``d_scale``. The result is a dictionary like that of ``sym_gev_subset_refine``.
///
/// >>> a, one = np.diag([1.0, 3.0]), [[1.0]]
/// >>> refined = rgsafemath.sym_gev_subset_refine_block2(
/// ...     a, s11=one, l11=one, d_scale=[1.0], x=[[1.0], [0.01]], lam=[1.1])
/// >>> refined["lam"]
/// array([1.])
#[pyfunction]
#[pyo3(signature = (a, s11, l11, d_scale, x, lam, max_iters=4, tol=1e-13))]
#[allow(clippy::too_many_arguments)]
pub fn sym_gev_subset_refine_block2<'py>(
    a: &Bound<'py, PyAny>,
    s11: &Bound<'py, PyAny>,
    l11: &Bound<'py, PyAny>,
    d_scale: &Bound<'py, PyAny>,
    x: &Bound<'py, PyAny>,
    lam: &Bound<'py, PyAny>,
    #[pyo3(from_py_with = crate::arguments::arg_i64_max_iters)] max_iters: i64,
    #[pyo3(from_py_with = crate::arguments::arg_f64_tol)] tol: f64,
) -> PyResult<Refined<'py>> {
    let (max_iters, tol) = (count(max_iters, "max_iters")?, nonnegative(tol, "tol")?);
    let (a, s11, l11) = (reals(a, "a")?, reals(s11, "s11")?, reals(l11, "l11")?);
    let (d_scale, x, lam) = (
        reals(d_scale, "d_scale")?,
        reals(x, "x")?,
        reals(lam, "lam")?,
    );
    let half = s11.square("s11")?;
    let n = 2 * half;
    a.check_shape("a", &[n, n])?;
    l11.check_shape("l11", &[half, half])?;
    d_scale.check_len("d_scale", half)?;
    let (a, s, l, d) = (&a[..], &s11[..], &l11[..], &d_scale[..]);
    let inputs = [("a", a), ("s11", s), ("l11", l), ("d_scale", d)];
    refine(n, &x, &lam, &inputs, |x, lam, m| {
        let l = transposed(l, half, half);
        let mut columns = transposed(x, n, m);
        let report = rgsafemath_core::sym_gev_subset_refine_block2_colmajor(
            a,
            s,
            &l,
            d,
            &mut columns,
            lam,
            half,
            m,
            max_iters,
            tol,
        )?;
        x.copy_from_slice(&transposed(&columns, m, n));
        Ok(report)
    })
}

/// Improves all eigenvalues and eigenvectors of ``a @ x = lam * b @ x`` at once.
///
/// The arguments are those of ``sym_gev_subset_refine`` with an ``(n, n)`` matrix ``x`` and ``n``
/// numbers ``lam``. The result is a dictionary like that of ``sym_gev_subset_refine``.
///
/// >>> a, b = np.diag([1.0, 3.0]), np.eye(2)
/// >>> x = [[1.0, -0.01], [0.01, 1.0]]
/// >>> refined = rgsafemath.ogita_aishima_sygev_refine(a, b, x, lam=[1.1, 2.9])
/// >>> refined["lam"]
/// array([1., 3.])
#[pyfunction]
#[pyo3(signature = (a, b, x, lam, max_iters=8, tol=1e-13))]
pub fn ogita_aishima_sygev_refine<'py>(
    a: &Bound<'py, PyAny>,
    b: &Bound<'py, PyAny>,
    x: &Bound<'py, PyAny>,
    lam: &Bound<'py, PyAny>,
    #[pyo3(from_py_with = crate::arguments::arg_i64_max_iters)] max_iters: i64,
    #[pyo3(from_py_with = crate::arguments::arg_f64_tol)] tol: f64,
) -> PyResult<Refined<'py>> {
    let (max_iters, tol) = (count(max_iters, "max_iters")?, nonnegative(tol, "tol")?);
    let (a, b, x, lam) = (
        reals(a, "a")?,
        reals(b, "b")?,
        reals(x, "x")?,
        reals(lam, "lam")?,
    );
    let n = same_square(&a, &b)?;
    x.check_shape("x", &[n, n])?;
    let (a, b) = (&a[..], &b[..]);
    refine(n, &x, &lam, &[("a", a), ("b", b)], |x, lam, n| {
        rgsafemath_core::ogita_aishima_sygev_refine(a, b, x, lam, n, max_iters, tol)
    })
}

/// Solution ``x`` of ``a @ x = b`` for a symmetric positive definite ``(n, n)`` matrix ``a``.
///
/// ``b`` has the shape ``(n,)`` or ``(n, m)``. A Cholesky factor gives a first solution, and at
/// most ``max_iters`` steps with exact residuals improve it until its error is at most ``tol``.
///
/// Returns ``(x, iterations, error)``. ``x`` has the shape of ``b``. ``error`` is the size of the
/// smallest relative change of the elements of ``a`` and ``b`` that makes ``x`` exact.
///
/// >>> x, iterations, error = rgsafemath.spd_solve_refine([[4.0, 1.0], [1.0, 3.0]], [6.0, 7.0])
/// >>> x
/// array([1., 2.])
#[pyfunction]
#[pyo3(signature = (a, b, max_iters=4, tol=1e-14))]
pub fn spd_solve_refine<'py>(
    a: &Bound<'py, PyAny>,
    b: &Bound<'py, PyAny>,
    #[pyo3(from_py_with = crate::arguments::arg_i64_max_iters)] max_iters: i64,
    #[pyo3(from_py_with = crate::arguments::arg_f64_tol)] tol: f64,
) -> PyResult<(Array<'py>, usize, f64)> {
    let py = a.py();
    let (max_iters, tol) = (count(max_iters, "max_iters")?, nonnegative(tol, "tol")?);
    let (a, b) = (reals(a, "a")?, reals(b, "b")?);
    let n = a.square("a")?;
    let m = match *b.shape() {
        [rows] if rows == n => 1,
        [rows, columns] if rows == n => columns,
        ref shape => {
            return Err(value_error(format!(
                "b must have the shape ({n},) or ({n}, m), got {}",
                PyTuple::new(py, shape)?
            )));
        }
    };
    let mut solution = Output::new(py, b.shape())?;
    let (a, b, x) = (&a[..], &b[..], solution.elements());
    let (iterations, error) = run(py, product_work(1, [n, n, n.saturating_add(m)]), || {
        x.fill(0.0);
        rgsafemath_core::spd_solve_refine(a, b, x, n, m, max_iters, tol)
    })
    .map_err(|err| failed(err, &[("a", a), ("b", b)]))?;
    Ok((solution.finish()?, iterations, error))
}

/// Certified Schur diagonal residual ``max(0.0, diag_orig - ||c_row||_2^2)``.
///
/// Uses compensated ``Sum2`` with an automatic exact ``ReproAcc`` fallback under cancellation.
///
/// >>> rgsafemath.schur_rank1_residual_certified(1.0, [1.0])
/// 0.0
#[pyfunction]
pub fn schur_rank1_residual_certified(diag_orig: f64, c_row: &Bound<'_, PyAny>) -> PyResult<f64> {
    let c = reals(c_row, "c_row")?;
    c.check_shape("c_row", &[c.len()])?;
    Ok(rgsafemath_core::schur_rank1_residual_certified(
        diag_orig,
        &c[..],
    ))
}

/// Certified greedy MAP selection for a determinantal point process kernel ``kernel``.
///
/// Returns ``(selected, gains, log_det)`` for a symmetric positive semidefinite ``(n, n)``
/// matrix ``kernel``.
///
/// >>> sel, gains, log_det = rgsafemath.dpp_greedy_map_certified(
/// ...     [[1.0, 0.0], [0.0, 4.0]], 2
/// ... )
/// >>> sel
/// [1, 0]
#[pyfunction]
#[pyo3(signature = (kernel, max_select, min_gain=0.0))]
pub fn dpp_greedy_map_certified<'py>(
    kernel: &Bound<'py, PyAny>,
    #[pyo3(from_py_with = crate::arguments::arg_i64_max_select)] max_select: i64,
    min_gain: f64,
) -> PyResult<(Vec<usize>, Vector<'py>, f64)> {
    let py = kernel.py();
    let max_select: usize = count(max_select, "max_select")?;
    let k = reals(kernel, "kernel")?;
    let n = k.square("kernel")?;
    let k_slice = &k[..];
    let res = run(
        py,
        product_work(8, [n, max_select.min(n), max_select.min(n)]),
        || {
            rgsafemath_core::dpp_greedy_map_certified(
                k_slice,
                n,
                rgsafemath_core::StorageOrder::RowMajor,
                max_select,
                min_gain,
            )
        },
    )
    .map_err(|err| spd_failed(err, &[("kernel", k_slice)]))?;
    Ok((res.selected, res.gains.into_pyarray(py), res.log_det))
}

/// Blocked Cholesky factor of ``a + shift * I`` with adaptive Ozaki Scheme II Schur updates.
///
/// Returns ``(lower, log_det, stats)`` where ``stats`` is
/// ``(blocks_total, blocks_ozaki, blocks_upgraded, moduli_min, moduli_max)``.
///
/// >>> low, log_det, stats = rgsafemath.spd_factor_ozaki_adaptive([[4.0, 2.0], [2.0, 5.0]])
/// >>> low
/// array([[2., 0.],
///        [1., 2.]])
#[pyfunction]
#[pyo3(signature = (a, shift=0.0, target_rel_tol=0.0, block_size=0))]
#[allow(clippy::type_complexity)]
pub fn spd_factor_ozaki_adaptive<'py>(
    a: &Bound<'py, PyAny>,
    shift: f64,
    target_rel_tol: f64,
    #[pyo3(from_py_with = crate::arguments::arg_i64_block_size)] block_size: i64,
) -> PyResult<(Array<'py>, f64, (usize, usize, usize, usize, usize))> {
    let py = a.py();
    let block_size: usize = count(block_size, "block_size")?;
    let arr = reals(a, "a")?;
    let n = arr.square("a")?;
    let a_slice = &arr[..];
    let (lower, log_det, stats) = run(py, product_work(4, [n, n, n]), || {
        let (factor, stats) = rgsafemath_core::SpdFactor::factor_ozaki_adaptive_with_stats(
            a_slice,
            n,
            rgsafemath_core::StorageOrder::RowMajor,
            shift,
            target_rel_tol,
            block_size,
        )?;
        Ok((
            factor.lower(rgsafemath_core::StorageOrder::RowMajor),
            factor.log_det(),
            stats,
        ))
    })
    .map_err(|err| spd_failed(err, &[("a", a_slice)]))?;
    Ok((
        new_array(py, &[n, n], lower)?,
        log_det,
        (
            stats.blocks_total,
            stats.blocks_ozaki,
            stats.blocks_upgraded,
            stats.moduli_min,
            stats.moduli_max,
        ),
    ))
}

fn spd_failed(err: rgsafemath_core::SpdFactorError, inputs: &[(&str, &[f64])]) -> PyErr {
    match err {
        rgsafemath_core::SpdFactorError::Pivot { .. } => {
            if inputs
                .iter()
                .any(|(_, numbers)| numbers.iter().any(|x| !x.is_finite()))
            {
                refused(err, inputs)
            } else {
                PyRuntimeError::new_err(err.to_string())
            }
        }
        rgsafemath_core::SpdFactorError::Shape
        | rgsafemath_core::SpdFactorError::NonFinite { .. } => refused(err, inputs),
    }
}

/// Certified symmetric matrix exponential ``exp(a)`` with eigenvalue and error bounds.
///
/// Returns ``(matrix, eigenvalues, eig_bound, func_bound)``.
///
/// >>> m, eig, eb, fb = rgsafemath.sym_matrix_exp_certified([[0.0, 0.0], [0.0, 0.0]])
/// >>> m
/// array([[1., 0.],
///        [0., 1.]])
#[pyfunction]
#[allow(clippy::type_complexity)]
pub fn sym_matrix_exp_certified<'py>(
    a: &Bound<'py, PyAny>,
) -> PyResult<(Array<'py>, Vector<'py>, f64, f64)> {
    let py = a.py();
    let arr = reals(a, "a")?;
    let n = arr.square("a")?;
    let slice = &arr[..];
    let res = run(py, product_work(32, [n, n, n]), || {
        rgsafemath_core::sym_matrix_exp_certified(slice, n)
    })
    .map_err(|err| failed(err, &[("a", slice)]))?;
    Ok((
        new_array(py, &[n, n], res.matrix)?,
        res.eigenvalues.into_pyarray(py),
        res.eig_bound,
        res.func_bound,
    ))
}

/// Certified symmetric positive semidefinite matrix square root ``a ** 0.5``.
///
/// Returns ``(matrix, eigenvalues, eig_bound, func_bound)``.
///
/// >>> m, eig, eb, fb = rgsafemath.sym_matrix_sqrt_certified([[4.0, 0.0], [0.0, 9.0]])
/// >>> m
/// array([[2., 0.],
///        [0., 3.]])
#[pyfunction]
#[allow(clippy::type_complexity)]
pub fn sym_matrix_sqrt_certified<'py>(
    a: &Bound<'py, PyAny>,
) -> PyResult<(Array<'py>, Vector<'py>, f64, f64)> {
    let py = a.py();
    let arr = reals(a, "a")?;
    let n = arr.square("a")?;
    let slice = &arr[..];
    let res = run(py, product_work(32, [n, n, n]), || {
        rgsafemath_core::sym_matrix_sqrt_certified(slice, n)
    })
    .map_err(|err| failed(err, &[("a", slice)]))?;
    Ok((
        new_array(py, &[n, n], res.matrix)?,
        res.eigenvalues.into_pyarray(py),
        res.eig_bound,
        res.func_bound,
    ))
}

/// Compact-WY block subset eigenvector refinement for ``a @ x = lam * b @ x``.
///
/// >>> rep = rgsafemath.sym_gev_subset_refine_compact_wy(
/// ...     [[1.0, 0.0], [0.0, 3.0]], np.eye(2), [[1.0], [0.1]], [1.0]
/// ... )
/// >>> bool(rep["converged"])
/// True
#[pyfunction]
#[pyo3(signature = (a, b, x, lam, max_iters=4, tol=1e-13))]
pub fn sym_gev_subset_refine_compact_wy<'py>(
    a: &Bound<'py, PyAny>,
    b: &Bound<'py, PyAny>,
    x: &Bound<'py, PyAny>,
    lam: &Bound<'py, PyAny>,
    #[pyo3(from_py_with = crate::arguments::arg_i64_max_iters)] max_iters: i64,
    #[pyo3(from_py_with = crate::arguments::arg_f64_tol)] tol: f64,
) -> PyResult<Refined<'py>> {
    let (max_iters, tol) = (count(max_iters, "max_iters")?, nonnegative(tol, "tol")?);
    let (a, b, x, lam) = (
        reals(a, "a")?,
        reals(b, "b")?,
        reals(x, "x")?,
        reals(lam, "lam")?,
    );
    let n = same_square(&a, &b)?;
    let (a, b) = (&a[..], &b[..]);
    refine(n, &x, &lam, &[("a", a), ("b", b)], |x, lam, m| {
        rgsafemath_core::sym_gev_subset_refine_compact_wy(a, b, x, lam, n, m, max_iters, tol)
    })
}

/// Certified Davis-Kahan ``sin Theta`` bound for an approximate invariant subspace ``x``.
///
/// Returns ``(res_frob, res_spectral, orth_defect, effective_gap, sin_theta_frob,
/// sin_theta_spectral, certified)``.
///
/// >>> out = rgsafemath.sym_gev_cluster_subspace_bound(
/// ...     [[1.0, 0.0], [0.0, 5.0]], np.eye(2), [[1.0], [0.0]], [1.0], 3.0
/// ... )
/// >>> out[-1]
/// True
#[pyfunction]
#[allow(clippy::type_complexity)]
pub fn sym_gev_cluster_subspace_bound(
    a: &Bound<'_, PyAny>,
    b: &Bound<'_, PyAny>,
    x: &Bound<'_, PyAny>,
    lam: &Bound<'_, PyAny>,
    external_gap: f64,
) -> PyResult<(f64, f64, f64, f64, f64, f64, bool)> {
    let py = a.py();
    let (a, b, x, lam) = (
        reals(a, "a")?,
        reals(b, "b")?,
        reals(x, "x")?,
        reals(lam, "lam")?,
    );
    let n = same_square(&a, &b)?;
    let m = vectors(&x, &lam, n)?;
    let (a, b, x, lam) = (&a[..], &b[..], &x[..], &lam[..]);
    let bound = run(py, product_work(16, [n, n, m]), || {
        let x_cm = transposed(x, n, m);
        rgsafemath_core::sym_gev_cluster_subspace_bound(a, b, &x_cm, lam, n, m, external_gap)
    })
    .map_err(|err| failed(err, &[("a", a), ("b", b), ("x", x), ("lam", lam)]))?;
    Ok((
        bound.res_frob,
        bound.res_spectral,
        bound.orth_defect,
        bound.effective_gap,
        bound.sin_theta_frob,
        bound.sin_theta_spectral,
        bound.certified != 0,
    ))
}

/// Certified residual, orthogonality, and angle perturbation bounds for a GSVD.
///
/// Returns ``(res_a_frob, res_b_frob, orth_u_frob, orth_v_frob, max_cs_norm_err,
/// pair_angle_bound, certified)``.
///
/// >>> out = rgsafemath.gsvd_certified_bounds(
/// ...     [[0.6, 0.0], [0.0, 0.8]],
/// ...     [[0.8, 0.0], [0.0, 0.6]],
/// ...     np.eye(2),
/// ...     np.eye(2),
/// ...     np.eye(2),
/// ...     [0.6, 0.8],
/// ...     [0.8, 0.6],
/// ... )
/// >>> out[-1]
/// True
#[pyfunction]
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
pub fn gsvd_certified_bounds(
    a: &Bound<'_, PyAny>,
    b: &Bound<'_, PyAny>,
    u: &Bound<'_, PyAny>,
    v: &Bound<'_, PyAny>,
    x: &Bound<'_, PyAny>,
    c: &Bound<'_, PyAny>,
    s: &Bound<'_, PyAny>,
) -> PyResult<(f64, f64, f64, f64, f64, f64, bool)> {
    let py = a.py();
    let (a, b, u, v, x, c, s) = (
        reals(a, "a")?,
        reals(b, "b")?,
        reals(u, "u")?,
        reals(v, "v")?,
        reals(x, "x")?,
        reals(c, "c")?,
        reals(s, "s")?,
    );
    let (m_a, n) = a.matrix("a")?;
    let (m_b, n_b) = b.matrix("b")?;
    if n_b != n {
        return Err(value_error(format!(
            "a and b must have the same number of columns, got {n} and {n_b}"
        )));
    }
    let (_, k) = x.matrix("x")?;
    x.check_shape("x", &[n, k])?;
    u.check_shape("u", &[m_a, k])?;
    v.check_shape("v", &[m_b, k])?;
    c.check_len("c", k)?;
    s.check_len("s", k)?;
    let (a, b, u, v, x, c, s) = (&a[..], &b[..], &u[..], &v[..], &x[..], &c[..], &s[..]);
    let bound = run(py, product_work(16, [m_a.max(m_b), n, k]), || {
        rgsafemath_core::gsvd_certified_bounds(a, b, u, v, x, c, s, m_a, m_b, n, k)
    })
    .map_err(|err| {
        failed(
            err,
            &[
                ("a", a),
                ("b", b),
                ("u", u),
                ("v", v),
                ("x", x),
                ("c", c),
                ("s", s),
            ],
        )
    })?;
    Ok((
        bound.res_a_frob,
        bound.res_b_frob,
        bound.orth_u_frob,
        bound.orth_v_frob,
        bound.max_cs_norm_err,
        bound.pair_angle_bound,
        bound.certified != 0,
    ))
}

/// Subtraction-free GTH solve for a triplet M-matrix ``(n_mat, u, v)``.
///
/// Solves ``A x = b`` (or ``A.T x = b`` when ``trans=True``) where
/// ``A = diag((N_off u + v) / u) - N_off`` and ``A u = v`` without subtraction.
///
/// >>> x = rgsafemath.gth_triplet_solve([[0.0, 0.4], [0.2, 0.0]], [1.0, 2.0], [0.5, 0.25], [0.5, 0.25])
/// >>> bool(np.allclose(x, [1.0, 2.0]))
/// True
#[pyfunction]
#[pyo3(signature = (n_mat, u, v, b, trans=false, *, out=None))]
pub fn gth_triplet_solve<'py>(
    n_mat: &Bound<'py, PyAny>,
    u: &Bound<'py, PyAny>,
    v: &Bound<'py, PyAny>,
    b: &Bound<'py, PyAny>,
    trans: bool,
    out: Option<&Bound<'py, PyAny>>,
) -> PyResult<Array<'py>> {
    let py = n_mat.py();
    let (n_mat, u, v, b) = (
        reals(n_mat, "n_mat")?,
        reals(u, "u")?,
        reals(v, "v")?,
        reals(b, "b")?,
    );
    let n = n_mat.square("n_mat")?;
    u.check_len("u", n)?;
    v.check_len("v", n)?;
    b.check_len("b", n)?;
    let inputs = [
        addresses(&n_mat),
        addresses(&u),
        addresses(&v),
        addresses(&b),
    ];
    let mut result = Output::<f64>::place(py, out, &[n], &inputs)?;
    let (sn, su, sv, sb) = (&n_mat[..], &u[..], &v[..], &b[..]);
    let res = run(py, product_work(8, [n, n, n]), || {
        if trans {
            rgsafemath_core::gth_triplet_solve_transpose(sn, su, sv, sb, n)
        } else {
            rgsafemath_core::gth_triplet_solve(sn, su, sv, sb, n)
        }
    })
    .map_err(|err| failed_gth(err, &[("n_mat", sn), ("u", su), ("v", sv), ("b", sb)]))?;
    result.elements().copy_from_slice(&res);
    result.finish()
}

/// Subtraction-free Friedkin-Johnsen opinion dynamics equilibrium solve.
///
/// Solves ``(I - (I - diag(anchor)) W) x = diag(anchor) s0`` for a nonnegative row-stochastic or
/// substochastic influence matrix ``w``, anchoring weights ``anchor`` in ``[0, 1]``, and initial
/// opinions ``s0``.
///
/// >>> x = rgsafemath.gth_friedkin_johnsen_solve([[0.0, 1.0], [1.0, 0.0]], [0.25, 0.5], [1.0, -1.0])
/// >>> bool(np.allclose(x, [-0.2, -0.6]))
/// True
#[pyfunction]
#[pyo3(signature = (w, anchor, s0, *, out=None))]
pub fn gth_friedkin_johnsen_solve<'py>(
    w: &Bound<'py, PyAny>,
    anchor: &Bound<'py, PyAny>,
    s0: &Bound<'py, PyAny>,
    out: Option<&Bound<'py, PyAny>>,
) -> PyResult<Array<'py>> {
    let py = w.py();
    let (w, anchor, s0) = (reals(w, "w")?, reals(anchor, "anchor")?, reals(s0, "s0")?);
    let n = w.square("w")?;
    anchor.check_len("anchor", n)?;
    s0.check_len("s0", n)?;
    let inputs = [addresses(&w), addresses(&anchor), addresses(&s0)];
    let mut result = Output::<f64>::place(py, out, &[n], &inputs)?;
    let (sw, sa, ss) = (&w[..], &anchor[..], &s0[..]);
    let res = run(py, product_work(8, [n, n, n]), || {
        rgsafemath_core::gth_friedkin_johnsen_solve(sw, sa, ss, n)
    })
    .map_err(|err| failed_gth(err, &[("w", sw), ("anchor", sa), ("s0", ss)]))?;
    result.elements().copy_from_slice(&res);
    result.finish()
}

/// Subtraction-free GTH stationary distribution ``pi`` for a transition matrix ``w``.
///
/// Solves ``pi.T (I - W) = 0``, ``pi >= 0``, ``sum(pi) == 1`` for an irreducible nonnegative
/// transition matrix ``w`` (diagonal entries are ignored).
///
/// >>> pi = rgsafemath.gth_degroot_stationary([[0.0, 0.5, 0.5], [0.25, 0.0, 0.75], [1.0 / 3.0, 2.0 / 3.0, 0.0]])
/// >>> bool(np.allclose(pi, [12.0 / 53.0, 20.0 / 53.0, 21.0 / 53.0]))
/// True
#[pyfunction]
#[pyo3(signature = (w, *, out=None))]
pub fn gth_degroot_stationary<'py>(
    w: &Bound<'py, PyAny>,
    out: Option<&Bound<'py, PyAny>>,
) -> PyResult<Array<'py>> {
    let py = w.py();
    let w = reals(w, "w")?;
    let n = w.square("w")?;
    let inputs = [addresses(&w)];
    let mut result = Output::<f64>::place(py, out, &[n], &inputs)?;
    let sw = &w[..];
    let pi = run(py, product_work(8, [n, n, n]), || {
        rgsafemath_core::gth_degroot_stationary(sw, n)
    })
    .map_err(|err| failed_gth(err, &[("w", sw)]))?;
    result.elements().copy_from_slice(&pi);
    result.finish()
}

/// Certified outward interval enclosure for an interval triplet M-matrix system.
///
/// Returns ``(lo, hi, contraction_ratio, certified)`` enclosing ``A(N, v)^-1 b`` for all
/// ``N in [n_lo, n_hi]``, ``v in [v_lo, v_hi]``, and ``b in [rhs_lo, rhs_hi]``.
///
/// >>> lo, hi, ratio, ok = rgsafemath.gth_triplet_interval_certify(
/// ...     [[0.0, 0.4], [0.2, 0.0]],
/// ...     [[0.0, 0.4], [0.2, 0.0]],
/// ...     [1.0, 2.0],
/// ...     [0.5, 0.25],
/// ...     [0.5, 0.25],
/// ...     [0.5, 0.25],
/// ...     [0.5, 0.25],
/// ... )
/// >>> bool(ok and lo[0] <= 1.0 <= hi[0] and lo[1] <= 2.0 <= hi[1])
/// True
#[pyfunction]
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
pub fn gth_triplet_interval_certify<'py>(
    n_lo: &Bound<'py, PyAny>,
    n_hi: &Bound<'py, PyAny>,
    u: &Bound<'py, PyAny>,
    v_lo: &Bound<'py, PyAny>,
    v_hi: &Bound<'py, PyAny>,
    rhs_lo: &Bound<'py, PyAny>,
    rhs_hi: &Bound<'py, PyAny>,
) -> PyResult<(Vector<'py>, Vector<'py>, f64, bool)> {
    let py = n_lo.py();
    let (n_lo, n_hi, u, v_lo, v_hi, rhs_lo, rhs_hi) = (
        reals(n_lo, "n_lo")?,
        reals(n_hi, "n_hi")?,
        reals(u, "u")?,
        reals(v_lo, "v_lo")?,
        reals(v_hi, "v_hi")?,
        reals(rhs_lo, "rhs_lo")?,
        reals(rhs_hi, "rhs_hi")?,
    );
    let n = n_lo.square("n_lo")?;
    n_hi.check_shape("n_hi", &[n, n])?;
    u.check_len("u", n)?;
    v_lo.check_len("v_lo", n)?;
    v_hi.check_len("v_hi", n)?;
    rhs_lo.check_len("rhs_lo", n)?;
    rhs_hi.check_len("rhs_hi", n)?;
    let (snl, snh, su, svl, svh, sbl, sbh) = (
        &n_lo[..],
        &n_hi[..],
        &u[..],
        &v_lo[..],
        &v_hi[..],
        &rhs_lo[..],
        &rhs_hi[..],
    );
    let sol = run(py, product_work(16, [n, n, n]), || {
        rgsafemath_core::gth_triplet_interval_certify(snl, snh, su, svl, svh, sbl, sbh, n)
    })
    .map_err(|err| {
        failed_gth(
            err,
            &[
                ("n_lo", snl),
                ("n_hi", snh),
                ("u", su),
                ("v_lo", svl),
                ("v_hi", svh),
                ("rhs_lo", sbl),
                ("rhs_hi", sbh),
            ],
        )
    })?;
    Ok((
        sol.lo.into_pyarray(py),
        sol.hi.into_pyarray(py),
        sol.contraction_ratio,
        sol.certified,
    ))
}

/// High-relative-accuracy effective resistance ``R_eff(s, t)`` on an undirected graph.
///
/// ``conductances`` is a symmetric ``(n, n)`` nonnegative matrix of edge conductances (diagonal
/// entries are ignored). Returns ``0.0`` when ``s == t`` and ``inf`` when ``s`` and ``t`` lie in
/// different connected components.
///
/// >>> rgsafemath.graph_laplacian_effective_resistance([[0.0, 2.0, 0.0], [2.0, 0.0, 2.0], [0.0, 2.0, 0.0]], 0, 2)
/// 1.0
#[pyfunction]
pub fn graph_laplacian_effective_resistance(
    conductances: &Bound<'_, PyAny>,
    s: i64,
    t: i64,
) -> PyResult<f64> {
    let py = conductances.py();
    let conductances = reals(conductances, "conductances")?;
    let n = conductances.square("conductances")?;
    let s: usize = count(s, "s")?;
    let t: usize = count(t, "t")?;
    let sc = &conductances[..];
    run(py, product_work(8, [n, n, n]), || {
        rgsafemath_core::graph_laplacian_effective_resistance(sc, n, s, t)
    })
    .map_err(|err| failed_gth(err, &[("conductances", sc)]))
}

/// Certified rank-invariant Vardi-Zhang Weiszfeld geometric median of ``points``.
///
/// Returns ``(median, objective, subgrad_norm, step_norm, iters, converged)`` for an ``(n, d)``
/// matrix ``points`` and optional nonnegative ``weights`` of length ``n``.
///
/// >>> med, obj, sg, step, iters, ok = rgsafemath.weiszfeld_geometric_median_certified(
/// ...     [[-1.0, 0.0], [1.0, 0.0], [0.0, -1.0], [0.0, 1.0]]
/// ... )
/// >>> bool(ok and np.allclose(med, [0.0, 0.0]) and abs(obj - 4.0) < 1e-12)
/// True
#[pyfunction]
#[pyo3(signature = (points, weights=None, max_iters=500, tol=1e-12))]
#[allow(clippy::type_complexity)]
pub fn weiszfeld_geometric_median_certified<'py>(
    points: &Bound<'py, PyAny>,
    weights: Option<&Bound<'py, PyAny>>,
    #[pyo3(from_py_with = crate::arguments::arg_i64_max_iters)] max_iters: i64,
    #[pyo3(from_py_with = crate::arguments::arg_f64_tol)] tol: f64,
) -> PyResult<(Vector<'py>, f64, f64, f64, usize, bool)> {
    let py = points.py();
    let points = reals(points, "points")?;
    let (n, d) = points.matrix("points")?;
    if n == 0 || d == 0 {
        return Err(value_error("points must be a non-empty 2-D array"));
    }
    let weights_arr = match weights {
        Some(w) => {
            let arr = reals(w, "weights")?;
            arr.check_len("weights", n)?;
            Some(arr)
        }
        None => None,
    };
    let max_iters: usize = count(max_iters, "max_iters")?;
    nonnegative(tol, "tol")?;
    let sp = &points[..];
    let sw: &[f64] = weights_arr.as_ref().map_or(&[], |a| &a[..]);
    let res = run(py, product_work(16, [n, d, max_iters.min(64)]), || {
        rgsafemath_core::weiszfeld_geometric_median_certified(sp, sw, n, d, max_iters, tol)
    })
    .ok_or_else(|| {
        value_error("invalid weights or non-finite inputs for weiszfeld_geometric_median_certified")
    })?;
    Ok((
        res.median.into_pyarray(py),
        res.objective,
        res.subgrad_norm,
        res.step_norm,
        res.iters,
        res.converged,
    ))
}

/// Runs `kernel` on copies of the vectors `x` and the values `lam`, and describes the result.
fn refine<'py>(
    n: usize,
    x: &Numbers<'py, f64>,
    lam: &Numbers<'py, f64>,
    matrices: &[(&str, &[f64])],
    kernel: impl FnOnce(&mut [f64], &mut [f64], usize) -> Result<GevRefineReport, ExactGevError> + Send,
) -> PyResult<Refined<'py>> {
    let py = x.py();
    let m = vectors(x, lam, n)?;
    let (mut improved_x, mut improved_lam) = (x.to_vec(), lam.to_vec());
    let report = run(py, product_work(64, [n, n, m]), || {
        kernel(&mut improved_x, &mut improved_lam, m)
    })
    .map_err(|err| {
        failed(
            err,
            &[matrices, &[("x", &x[..]), ("lam", &lam[..])]].concat(),
        )
    })?;
    Ok(Refined {
        x: new_array(py, &[n, m], improved_x)?,
        lam: improved_lam.into_pyarray(py),
        iters_used: report.iters_used,
        max_rel_residual: report.max_rel_residual,
        max_b_orth_err: report.max_b_orth_err,
        weyl_eig_bounds: report.weyl_eig_bounds.into_pyarray(py),
        kato_temple_bounds: report.kato_temple_bounds.into_pyarray(py),
        converged: report.converged,
    })
}

/// The number of rows of the square matrices `a` and `b`, which have the same shape.
fn same_square(a: &Numbers<'_, f64>, b: &Numbers<'_, f64>) -> PyResult<usize> {
    let n = a.square("a")?;
    b.check_shape("b", &[n, n])?;
    Ok(n)
}

/// The number of columns of `x`, which has `n` rows, and of values `lam`.
fn vectors(x: &Numbers<'_, f64>, lam: &Numbers<'_, f64>, n: usize) -> PyResult<usize> {
    let (_, m) = x.matrix("x")?;
    x.check_shape("x", &[n, m])?;
    lam.check_len("lam", m)?;
    Ok(m)
}

/// The columns, one after the other, of a matrix whose rows are one after the other in `elements`.
fn transposed(elements: &[f64], rows: usize, columns: usize) -> Vec<f64> {
    let mut transposed = Vec::with_capacity(elements.len());
    for j in 0..columns {
        transposed.extend((0..rows).map(|i| elements[i * columns + j]));
    }
    transposed
}

/// The Python error for `err`. A breakdown of the computation is a `RuntimeError`.
fn failed(err: ExactGevError, inputs: &[(&str, &[f64])]) -> PyErr {
    match err {
        ExactGevError::PivotBreakdown(_) | ExactGevError::NotConverged => {
            PyRuntimeError::new_err(err.to_string())
        }
        _ => refused(err, inputs),
    }
}

/// The Python error for a GTH factorization/solve failure.
fn failed_gth(err: GthError, inputs: &[(&str, &[f64])]) -> PyErr {
    match err {
        GthError::PivotTooSmall { .. } | GthError::PivotOverflow { .. } => {
            PyRuntimeError::new_err(err.to_string())
        }
        _ => refused(err, inputs),
    }
}
