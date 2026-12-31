// MIT License
// Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>

//! Bounds of the posterior mean and variance of a Gaussian process.

use numpy::IntoPyArray;
use pyo3::prelude::*;
use rgsafemath_core::GoalCertResult;

use crate::arguments::{count, nonnegative, refused, value_error};
use crate::arrays::{Numbers, Vector, product_work, reals, run};

/// The arrays `(mean_center, mean_half_width, var_lo, var_hi, var_width)`.
type Bounds<'py> = (
    Vector<'py>,
    Vector<'py>,
    Vector<'py>,
    Vector<'py>,
    Vector<'py>,
);

/// Bounds of the mean and the variance of a Gaussian process from an approximate solution.
///
/// ``k_mat`` is the covariance matrix with the noise on its diagonal, and ``noise_floor`` has a
/// positive lower bound of that noise for each row. The first column of ``b_mat`` holds the
/// observations, and each further one the covariances with the point of a query. ``x_mat`` is an
/// approximate solution of ``k_mat @ x = b_mat``. ``k_star_diag`` has the prior variance of each
/// query.
///
/// Returns ``(mean_center, mean_half_width, var_lo, var_hi, var_width)`` with one element for
/// each query. The exact mean and the exact variance lie within these bounds.
///
/// >>> k, b, x = [[2.0]], [[1.0, 1.0]], [[0.5, 0.5]]
/// >>> center, half_width, low, high, width = rgsafemath.goal_cert_gp_posterior(
/// ...     k, b, x, noise_floor=[1.0], k_star_diag=[2.0])
/// >>> bool(abs(center[0] - 0.5) <= half_width[0]) and bool(low[0] <= 1.5 <= high[0])
/// True
#[pyfunction]
pub fn goal_cert_gp_posterior<'py>(
    k_mat: &Bound<'py, PyAny>,
    b_mat: &Bound<'py, PyAny>,
    x_mat: &Bound<'py, PyAny>,
    noise_floor: &Bound<'py, PyAny>,
    k_star_diag: &Bound<'py, PyAny>,
) -> PyResult<Bounds<'py>> {
    let result = posterior(k_mat, b_mat, x_mat, noise_floor, k_star_diag)?;
    Ok(bounds(k_mat.py(), result))
}

/// Queries whose bounds are wider than the tolerances.
///
/// The arrays are those of ``goal_cert_gp_posterior``. The result has the numbers of the queries
/// with a half width of the mean above ``tau_mu`` or a width of the variance above ``tau_var``.
///
/// >>> k, b, x = [[2.0]], [[1.0, 1.0]], [[0.5, 0.25]]
/// >>> rgsafemath.goal_cert_unfinished_queries(k, b, x, [1.0], [2.0], tau_mu=0.1, tau_var=0.1)
/// array([0])
#[pyfunction]
pub fn goal_cert_unfinished_queries<'py>(
    k_mat: &Bound<'py, PyAny>,
    b_mat: &Bound<'py, PyAny>,
    x_mat: &Bound<'py, PyAny>,
    noise_floor: &Bound<'py, PyAny>,
    k_star_diag: &Bound<'py, PyAny>,
    tau_mu: f64,
    tau_var: f64,
) -> PyResult<Vector<'py, i64>> {
    let result = posterior(k_mat, b_mat, x_mat, noise_floor, k_star_diag)?;
    let queries = result.unfinished_queries(tau_mu, tau_var);
    let queries: Vec<i64> = queries.into_iter().map(|query| query as i64).collect();
    Ok(queries.into_pyarray(k_mat.py()))
}

/// Solves for the mean and the variance of a Gaussian process until their bounds are narrow.
///
/// ``k_mat`` is the covariance matrix with the noise on its diagonal, and ``sigma2`` has a
/// positive lower bound of that noise for each row. ``l_mat`` is the lower triangular factor of a
/// matrix near ``k_mat``. ``b_mat`` is that of ``goal_cert_gp_posterior``, and ``k_star_star`` has
/// the prior variance of each query. A query is finished if the half width of its mean is at most
/// ``tau_mu`` and the width of its variance at most ``tau_var``. At most ``max_rounds`` steps of
/// the conjugate gradient method run.
///
/// Returns the five arrays of ``goal_cert_gp_posterior``, the number of steps, the number of
/// updated columns, and whether every query is finished.
///
/// >>> refined = rgsafemath.goal_cert_pcg_refine(
/// ...     k_mat=[[2.0]], sigma2=[1.0], l_mat=[[2.0**0.5]], b_mat=[[1.0, 1.0]],
/// ...     k_star_star=[2.0], tau_mu=1e-8, tau_var=1e-8, max_rounds=8)
/// >>> refined[7]
/// True
#[pyfunction]
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
pub fn goal_cert_pcg_refine<'py>(
    k_mat: &Bound<'py, PyAny>,
    sigma2: &Bound<'py, PyAny>,
    l_mat: &Bound<'py, PyAny>,
    b_mat: &Bound<'py, PyAny>,
    k_star_star: &Bound<'py, PyAny>,
    #[pyo3(from_py_with = crate::arguments::arg_f64_tau_mu)] tau_mu: f64,
    #[pyo3(from_py_with = crate::arguments::arg_f64_tau_var)] tau_var: f64,
    #[pyo3(from_py_with = crate::arguments::arg_i64_max_rounds)] max_rounds: i64,
) -> PyResult<(
    Vector<'py>,
    Vector<'py>,
    Vector<'py>,
    Vector<'py>,
    Vector<'py>,
    usize,
    usize,
    bool,
)> {
    let py = k_mat.py();
    let (tau_mu, tau_var) = (
        nonnegative(tau_mu, "tau_mu")?,
        nonnegative(tau_var, "tau_var")?,
    );
    let max_rounds: usize = count(max_rounds, "max_rounds")?;
    let (k_mat, l_mat, b_mat) = (
        reals(k_mat, "k_mat")?,
        reals(l_mat, "l_mat")?,
        reals(b_mat, "b_mat")?,
    );
    let (sigma2, k_star_star) = (reals(sigma2, "sigma2")?, reals(k_star_star, "k_star_star")?);
    let (n, m) = sizes(&k_mat, &b_mat)?;
    l_mat.check_shape("l_mat", &[n, n])?;
    sigma2.check_len("sigma2", n)?;
    k_star_star.check_len("k_star_star", m - 1)?;
    let (k, s, l, b, v) = (
        &k_mat[..],
        &sigma2[..],
        &l_mat[..],
        &b_mat[..],
        &k_star_star[..],
    );
    let refined = run(py, product_work(8, [n, n, m]), || {
        rgsafemath_core::goal_cert_pcg_refine(k, s, l, b, v, tau_mu, tau_var, max_rounds, n, m)
    })
    .map_err(|err| {
        let inputs = [
            ("k_mat", k),
            ("sigma2", s),
            ("l_mat", l),
            ("b_mat", b),
            ("k_star_star", v),
        ];
        refused(err, &inputs)
    })?;
    let (center, half_width, low, high, width) = bounds(py, refined.bounds);
    Ok((
        center,
        half_width,
        low,
        high,
        width,
        refined.rounds_used,
        refined.column_updates,
        refined.converged,
    ))
}

fn posterior(
    k_mat: &Bound<'_, PyAny>,
    b_mat: &Bound<'_, PyAny>,
    x_mat: &Bound<'_, PyAny>,
    noise_floor: &Bound<'_, PyAny>,
    k_star_diag: &Bound<'_, PyAny>,
) -> PyResult<GoalCertResult> {
    let py = k_mat.py();
    let (k_mat, b_mat, x_mat) = (
        reals(k_mat, "k_mat")?,
        reals(b_mat, "b_mat")?,
        reals(x_mat, "x_mat")?,
    );
    let noise_floor = reals(noise_floor, "noise_floor")?;
    let k_star_diag = reals(k_star_diag, "k_star_diag")?;
    let (n, m) = sizes(&k_mat, &b_mat)?;
    x_mat.check_shape("x_mat", &[n, m])?;
    noise_floor.check_len("noise_floor", n)?;
    k_star_diag.check_len("k_star_diag", m - 1)?;
    let (k, b, x, d, v) = (
        &k_mat[..],
        &b_mat[..],
        &x_mat[..],
        &noise_floor[..],
        &k_star_diag[..],
    );
    run(py, product_work(8, [n, n, m]), || {
        rgsafemath_core::goal_cert_gp_posterior(k, b, x, d, v, n, m)
    })
    .map_err(|err| {
        let inputs = [
            ("k_mat", k),
            ("b_mat", b),
            ("x_mat", x),
            ("noise_floor", d),
            ("k_star_diag", v),
        ];
        refused(err, &inputs)
    })
}

/// The number of rows of `k_mat`, and the number of columns of `b_mat`: one more than queries.
fn sizes(k_mat: &Numbers<'_, f64>, b_mat: &Numbers<'_, f64>) -> PyResult<(usize, usize)> {
    let (n, (rows, m)) = (k_mat.square("k_mat")?, b_mat.matrix("b_mat")?);
    if n == 0 {
        return Err(value_error("k_mat must not be empty"));
    }
    if rows != n || m < 2 {
        return Err(value_error(format!(
            "b_mat must have {n} rows and at least 2 columns, got the shape ({rows}, {m})"
        )));
    }
    Ok((n, m))
}

fn bounds(py: Python<'_>, result: GoalCertResult) -> Bounds<'_> {
    (
        result.mean_center.into_pyarray(py),
        result.mean_half_width.into_pyarray(py),
        result.var_lo.into_pyarray(py),
        result.var_hi.into_pyarray(py),
        result.var_width.into_pyarray(py),
    )
}
