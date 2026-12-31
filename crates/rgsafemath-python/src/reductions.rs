// MIT License
// Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>

//! Functions that reduce arrays to a few numbers. An array of any shape counts as one sequence in
//! C order.

use pyo3::prelude::*;
use pyo3::types::PyTuple;

use crate::arguments::{count, value_error};
use crate::arrays::{Array, Numbers, Output, addresses, bfloat16s, halves, reals, run};

/// Compensated sum of ``values``: as accurate as in twice the precision, rounded at the end.
///
/// >>> rgsafemath.sum2([1e16, 1.0, -1e16])
/// 1.0
#[pyfunction]
pub fn sum2(values: &Bound<'_, PyAny>) -> PyResult<f64> {
    Ok(reduce(reals(values, "values")?, 1, rgsafemath_core::sum2))
}

/// Mean of ``values``: their compensated sum divided by their number, rounded once.
///
/// It is NaN without any values.
///
/// >>> rgsafemath.mean2([1e16, 1.0, -1e16, 1.0])
/// 0.5
#[pyfunction]
pub fn mean2(values: &Bound<'_, PyAny>) -> PyResult<f64> {
    Ok(reduce(reals(values, "values")?, 1, rgsafemath_core::mean2))
}

/// Compensated sum of ``values`` divided by ``count``, rounded once. It is NaN for a zero.
///
/// >>> rgsafemath.mean2_by([1e16, 1.0, -1e16, 1.0], 8.0)
/// 0.25
#[pyfunction]
pub fn mean2_by(values: &Bound<'_, PyAny>, count: f64) -> PyResult<f64> {
    Ok(reduce(reals(values, "values")?, 1, |values| {
        rgsafemath_core::mean2_by(values, count)
    }))
}

/// ``sum2`` of each row of the matrix ``values``.
///
/// A vector counts as one row. The result is a float64 array with one element for each row.
/// ``out`` is an array for it.
///
/// >>> rgsafemath.sum2_rows([[1e16, 1.0, -1e16], [1.0, 2.0, 3.0]])
/// array([1., 6.])
#[pyfunction]
#[pyo3(signature = (values, *, out=None))]
pub fn sum2_rows<'py>(
    values: &Bound<'py, PyAny>,
    out: Option<&Bound<'py, PyAny>>,
) -> PyResult<Array<'py>> {
    reduce_rows(values, out, 1, rgsafemath_core::sum2_rows)
}

/// ``mean2`` of each row of the matrix ``values``.
///
/// A vector counts as one row. The result is a float64 array with one element for each row.
/// ``out`` is an array for it.
///
/// >>> rgsafemath.mean2_rows([[1e16, 3.0, -1e16], [1.0, 2.0, 3.0]])
/// array([1., 2.])
#[pyfunction]
#[pyo3(signature = (values, *, out=None))]
pub fn mean2_rows<'py>(
    values: &Bound<'py, PyAny>,
    out: Option<&Bound<'py, PyAny>>,
) -> PyResult<Array<'py>> {
    reduce_rows(values, out, 1, rgsafemath_core::mean2_rows)
}

/// Sum of ``values`` as accurate as in ``k`` times the precision, rounded at the end.
///
/// >>> values = [1e48, 1e24, 1.0, -1e24, -1e48]
/// >>> rgsafemath.sum2(values), rgsafemath.sum_k(values, k=3)
/// (0.0, 1.0)
#[pyfunction]
#[pyo3(signature = (values, k=3))]
pub fn sum_k(values: &Bound<'_, PyAny>, k: i64) -> PyResult<f64> {
    let k: usize = count(k, "k")?;
    let cost = k.saturating_mul(8);
    Ok(reduce(reals(values, "values")?, cost, |xs| {
        rgsafemath_core::sum_k(xs, k)
    }))
}

/// Exact sum of ``values``, rounded once to the nearest number.
///
/// This is a slow and simple reference. ``repro_sum`` gives the same result much faster.
///
/// >>> rgsafemath.exact_sum([1e308, 1e308, -1e308])
/// 1e+308
#[pyfunction]
pub fn exact_sum(values: &Bound<'_, PyAny>) -> PyResult<f64> {
    let kernel = rgsafemath_core::exact_sum_f64;
    Ok(reduce(reals(values, "values")?, 256, kernel))
}

/// Exact sum of ``xs``, rounded once to the nearest number.
///
/// The order of the numbers does not change a bit of the result. With a NaN the result is NaN.
///
/// >>> rgsafemath.repro_sum([1e308, 1e308, -1e308])
/// 1e+308
#[pyfunction]
pub fn repro_sum(xs: &Bound<'_, PyAny>) -> PyResult<f64> {
    Ok(reduce(reals(xs, "xs")?, 1, rgsafemath_core::repro_sum))
}

/// Sum of ``xs`` from its exact value, also if nearly everything cancels.
///
/// >>> rgsafemath.fast_acc_sum([1e300, 1e-300, -1e300])
/// 1e-300
#[pyfunction]
pub fn fast_acc_sum(xs: &Bound<'_, PyAny>) -> PyResult<f64> {
    Ok(reduce(reals(xs, "xs")?, 1, rgsafemath_core::fast_acc_sum))
}

/// Sign of the exact sum of ``xs``: -1, 0 or 1. With a NaN it is 0.
///
/// >>> rgsafemath.exact_sum_sign([1e16, 1e-16, -1e16])
/// 1
#[pyfunction]
pub fn exact_sum_sign(xs: &Bound<'_, PyAny>) -> PyResult<i8> {
    Ok(reduce(reals(xs, "xs")?, 1, rgsafemath_core::exact_sum_sign))
}

/// Sum of ``xs`` with compensation between blocks of ``block_size`` numbers only.
///
/// The bound of the error grows with ``block_size``, and not with the length of ``xs``.
///
/// >>> rgsafemath.fab_sum([1.0] * 1000)
/// 1000.0
#[pyfunction]
#[pyo3(signature = (xs, block_size=64))]
pub fn fab_sum(xs: &Bound<'_, PyAny>, block_size: i64) -> PyResult<f64> {
    let block_size = count(block_size, "block_size")?;
    Ok(reduce(reals(xs, "xs")?, 4, |xs| {
        rgsafemath_core::fab_sum(xs, block_size)
    }))
}

/// ``1 - sum(probs)`` with a compensated sum, which keeps the digits of a small difference.
///
/// >>> rgsafemath.one_minus_sum([0.5, 0.25, 0.25 - 2.0**-54]) == 2.0**-54
/// True
#[pyfunction]
pub fn one_minus_sum(probs: &Bound<'_, PyAny>) -> PyResult<f64> {
    let kernel = rgsafemath_core::one_minus_sum;
    Ok(reduce(reals(probs, "probs")?, 1, kernel))
}

/// ``ln(sum(exp(xs)))`` without overflow.
///
/// >>> rgsafemath.log_sum_exp_certified([1000.0, 1000.0])
/// 1000.6931471805599
#[pyfunction]
pub fn log_sum_exp_certified(xs: &Bound<'_, PyAny>) -> PyResult<f64> {
    let kernel = rgsafemath_core::log_sum_exp_certified;
    Ok(reduce(reals(xs, "xs")?, 32, kernel))
}

/// ``log_sum_exp_certified`` of each row of the matrix ``values``.
///
/// A vector counts as one row. The result is a float64 array with one element for each row.
/// ``out`` is an array for it.
///
/// >>> rgsafemath.log_sum_exp_rows([[1000.0, 1000.0], [0.0, -np.inf]])
/// array([1000.69314718,    0.        ])
#[pyfunction]
#[pyo3(signature = (values, *, out=None))]
pub fn log_sum_exp_rows<'py>(
    values: &Bound<'py, PyAny>,
    out: Option<&Bound<'py, PyAny>>,
) -> PyResult<Array<'py>> {
    reduce_rows(values, out, 32, rgsafemath_core::log_sum_exp_rows)
}

/// Each row of the matrix ``values`` less its ``log_sum_exp_certified``.
///
/// A vector counts as one row. The result is a float64 matrix of the same size. ``out`` is an array for it, which can be
/// ``values`` itself.
///
/// >>> rgsafemath.log_softmax_rows([[1000.0, 1000.0]])
/// array([[-0.69314718, -0.69314718]])
#[pyfunction]
#[pyo3(signature = (values, *, out=None))]
pub fn log_softmax_rows<'py>(
    values: &Bound<'py, PyAny>,
    out: Option<&Bound<'py, PyAny>>,
) -> PyResult<Array<'py>> {
    let numbers = reals(values, "values")?;
    let [rows, width] = rows_of(&numbers, "values")?;
    let (py, xs) = (numbers.py(), &numbers[..]);
    let mut result = Output::place(py, out, &[rows, width], &[addresses(xs)])?;
    let logarithms = result.elements();
    run(py, xs.len().saturating_mul(32), || {
        rgsafemath_core::log_softmax_rows(xs, width, logarithms);
    });
    result.finish()
}

/// Euclidean length of ``x`` without overflow or underflow on the way.
///
/// >>> rgsafemath.blue_norm2([3.0 * 2.0**600, 4.0 * 2.0**600]) == 5.0 * 2.0**600
/// True
#[pyfunction]
pub fn blue_norm2(x: &Bound<'_, PyAny>) -> PyResult<f64> {
    Ok(reduce(reals(x, "x")?, 1, rgsafemath_core::blue_norm2))
}

/// Euclidean length of each row of ``x``, that is along its last axis.
///
/// For ``x`` of the shape ``(..., d)`` the result is a float64 array of the shape ``(...,)``, with
/// the bits of ``blue_norm2`` for each row. ``out`` is an array for the result.
///
/// >>> rgsafemath.blue_norm2_rows([[3.0, 4.0], [5.0, 12.0]])
/// array([ 5., 13.])
#[pyfunction]
#[pyo3(signature = (x, *, out=None))]
pub fn blue_norm2_rows<'py>(
    x: &Bound<'py, PyAny>,
    out: Option<&Bound<'py, PyAny>>,
) -> PyResult<Array<'py>> {
    let py = x.py();
    let numbers = reals(x, "x")?;
    let Some((&width, shape)) = numbers.shape().split_last() else {
        return Err(value_error("x must have a component axis, got a 0-D array"));
    };
    let xs = &numbers[..];
    let mut result = Output::place(py, out, shape, &[addresses(xs)])?;
    let lengths = result.elements();
    let rows = lengths.len();
    run(py, xs.len().saturating_add(rows.saturating_mul(16)), || {
        rgsafemath_core::blue_norm2_rows(xs, rows, width, lengths);
    });
    result.finish()
}

/// Number, mean and variances of ``xs`` without the cancellation of the textbook formula.
///
/// Returns ``(count, mean, m2, population_variance, sample_variance)``, where ``m2`` is the sum of
/// the squared deviations from the mean.
///
/// >>> rgsafemath.welford_stats([1.0, 2.0, 3.0, 4.0])
/// (4, 2.5, 5.0, 1.25, 1.6666666666666667)
#[pyfunction]
pub fn welford_stats(xs: &Bound<'_, PyAny>) -> PyResult<(u64, f64, f64, f64, f64)> {
    let state = reduce(reals(xs, "xs")?, 32, rgsafemath_core::welford_stats);
    Ok((
        state.count,
        state.mean,
        state.m2,
        state.variance_pop(),
        state.variance_sample(),
    ))
}

/// Value at ``x`` of the polynomial whose coefficients are ``coeffs``, the leading one first.
///
/// The compensated scheme of Horner computes as if in twice the precision.
///
/// >>> rgsafemath.comp_horner([1.0, -2.0, 1.0], 1.0 + 2.0**-30) == 2.0**-60
/// True
#[pyfunction]
pub fn comp_horner(coeffs: &Bound<'_, PyAny>, x: f64) -> PyResult<f64> {
    Ok(reduce(reals(coeffs, "coeffs")?, 32, |coeffs| {
        rgsafemath_core::comp_horner(coeffs, x)
    }))
}

/// Value at ``x`` of the Chebyshev series with the coefficients ``coeffs``, that of ``T_0`` first.
///
/// Returns ``(value, bound)``, where ``bound`` is an upper bound of the error.
///
/// >>> value, bound = rgsafemath.comp_clenshaw([0.0, 0.0, 1.0], 0.5)
/// >>> value
/// -0.5
#[pyfunction]
pub fn comp_clenshaw(coeffs: &Bound<'_, PyAny>, x: f64) -> PyResult<(f64, f64)> {
    Ok(reduce(reals(coeffs, "coeffs")?, 64, |coeffs| {
        rgsafemath_core::comp_clenshaw(coeffs, x)
    }))
}

/// Compensated dot product of ``x`` and ``y``: as accurate as in twice the precision.
///
/// >>> rgsafemath.dot2([1e10, 1.0, 1e10], [1e10, 1.0, -1e10])
/// 1.0
#[pyfunction]
pub fn dot2(x: &Bound<'_, PyAny>, y: &Bound<'_, PyAny>) -> PyResult<f64> {
    reduce_reals(x, y, 2, rgsafemath_core::dot2)
}

/// ``dot2`` of each row of the matrix ``x`` with the same row of ``y``.
///
/// A vector counts as one row. The result is a float64 array with one element for each row.
/// ``out`` is an array for it.
///
/// >>> rgsafemath.dot2_rows([[1.0, 2.0], [3.0, 4.0]], [[5.0, 6.0], [7.0, 8.0]])
/// array([17., 53.])
#[pyfunction]
#[pyo3(signature = (x, y, *, out=None))]
pub fn dot2_rows<'py>(
    x: &Bound<'py, PyAny>,
    y: &Bound<'py, PyAny>,
    out: Option<&Bound<'py, PyAny>>,
) -> PyResult<Array<'py>> {
    let (x, y) = (reals(x, "x")?, reals(y, "y")?);
    let [rows, width] = rows_of(&x, "x")?;
    if rows_of(&y, "y")? != [rows, width] {
        return Err(unequal_rows(&x, &y)?);
    }
    reduce_row_pairs(&x, &y, out, rows, |xs, ys, products| {
        rgsafemath_core::dot2_rows(xs, ys, rows, width, products);
    })
}

/// Compensated dot product of ``x`` and ``y`` without a fused multiply-add.
///
/// >>> rgsafemath.dot2_dekker([1e10, 1.0, 1e10], [1e10, 1.0, -1e10])
/// 1.0
#[pyfunction]
pub fn dot2_dekker(x: &Bound<'_, PyAny>, y: &Bound<'_, PyAny>) -> PyResult<f64> {
    reduce_reals(x, y, 16, rgsafemath_core::dot2_dekker)
}

/// Dot product of ``x`` and ``y`` as accurate as in ``k`` times the precision.
///
/// >>> rgsafemath.dot_k([1e24, 1e12, 1.0, 1e12, 1e24], [1e24, 1e12, 1.0, -1e12, -1e24], k=3)
/// 1.0
#[pyfunction]
#[pyo3(signature = (x, y, k=3))]
pub fn dot_k(x: &Bound<'_, PyAny>, y: &Bound<'_, PyAny>, k: i64) -> PyResult<f64> {
    let k: usize = count(k, "k")?;
    let cost = k.saturating_mul(16);
    reduce_reals(x, y, cost, |xs, ys| rgsafemath_core::dot_k(xs, ys, k))
}

/// Exact dot product of ``x`` and ``y``, rounded once to the nearest number.
///
/// This is a slow and simple reference. ``repro_dot`` gives the same result much faster.
///
/// >>> rgsafemath.exact_dot([1e200, 1.0, 1e200], [1e200, 1.0, -1e200])
/// 1.0
#[pyfunction]
pub fn exact_dot(x: &Bound<'_, PyAny>, y: &Bound<'_, PyAny>) -> PyResult<f64> {
    reduce_reals(x, y, 256, rgsafemath_core::exact_dot_f64)
}

/// Exact dot product of ``x`` and ``y``, rounded once to the nearest number.
///
/// The order of the pairs does not change a bit of the result. With a NaN the result is NaN.
///
/// >>> rgsafemath.repro_dot([1e200, 1.0, 1e200], [1e200, 1.0, -1e200])
/// 1.0
#[pyfunction]
pub fn repro_dot(x: &Bound<'_, PyAny>, y: &Bound<'_, PyAny>) -> PyResult<f64> {
    reduce_reals(x, y, 2, rgsafemath_core::repro_dot)
}

/// ``repro_dot`` of each row of the matrix ``x`` with the same row of ``y``, or with the vector
/// ``y``.
///
/// A vector ``x`` counts as one row. The result is a float64 array with one element for each row.
/// ``out`` is an array for it.
///
/// >>> rgsafemath.repro_dot_rows([[1.0, 2.0], [3.0, 4.0]], [[5.0, 6.0], [7.0, 8.0]])
/// array([17., 53.])
/// >>> rgsafemath.repro_dot_rows([[1.0, 2.0], [3.0, 4.0]], [5.0, 6.0])
/// array([17., 39.])
#[pyfunction]
#[pyo3(signature = (x, y, *, out=None))]
pub fn repro_dot_rows<'py>(
    x: &Bound<'py, PyAny>,
    y: &Bound<'py, PyAny>,
    out: Option<&Bound<'py, PyAny>>,
) -> PyResult<Array<'py>> {
    let (x, y) = (reals(x, "x")?, reals(y, "y")?);
    let [rows, width] = rows_of(&x, "x")?;
    if *y.shape() == [width] {
        return reduce_row_pairs(&x, &y, out, rows, |xs, y, products| {
            if width == 0 {
                products.fill(0.0);
                return;
            }
            for (product, x) in products.iter_mut().zip(xs.chunks_exact(width)) {
                *product = rgsafemath_core::repro_dot(x, y);
            }
        });
    }
    if rows_of(&y, "y")? != [rows, width] {
        return Err(unequal_rows(&x, &y)?);
    }
    reduce_row_pairs(&x, &y, out, rows, |xs, ys, products| {
        rgsafemath_core::repro_dot_rows(xs, ys, width, products);
    })
}

/// Angle between the vectors ``x`` and ``y`` in radians, accurate also for nearly parallel ones.
///
/// It is NaN if one of them has the length zero.
///
/// >>> rgsafemath.angle_rad([1.0, 0.0], [1.0, 1e-20])
/// 1e-20
#[pyfunction]
pub fn angle_rad(x: &Bound<'_, PyAny>, y: &Bound<'_, PyAny>) -> PyResult<f64> {
    reduce_reals(x, y, 8, rgsafemath_core::angle_rad)
}

/// Angle between the lines along ``x`` and ``y`` in radians, from 0 to pi/2.
///
/// It is NaN if one of the vectors has the length zero.
///
/// >>> rgsafemath.acute_angle_rad([1.0, 0.0], [-1.0, 1e-20])
/// 1e-20
#[pyfunction]
pub fn acute_angle_rad(x: &Bound<'_, PyAny>, y: &Bound<'_, PyAny>) -> PyResult<f64> {
    reduce_reals(x, y, 8, rgsafemath_core::acute_angle_rad)
}

/// Compensated sum of the elements of ``arr``, which are converted to float16 first.
///
/// >>> rgsafemath.sum_f16(np.array([1.0, 2.5], dtype=np.float16))
/// 3.5
#[pyfunction]
pub fn sum_f16(arr: &Bound<'_, PyAny>) -> PyResult<f64> {
    let kernel = rgsafemath_core::sum_f16_certified;
    Ok(reduce(halves(arr, "arr")?, 4, kernel))
}

/// Exact sum of the elements of ``arr``, which are converted to float16 first, rounded once.
///
/// The order of the numbers does not change a bit of the result.
///
/// >>> rgsafemath.repro_sum_f16(np.array([1.0, 2.5], dtype=np.float16))
/// 3.5
#[pyfunction]
pub fn repro_sum_f16(arr: &Bound<'_, PyAny>) -> PyResult<f64> {
    let kernel = rgsafemath_core::repro_sum_f16;
    Ok(reduce(halves(arr, "arr")?, 4, kernel))
}

/// Compensated sum of bfloat16 numbers, given by their bits or as a bfloat16 array.
///
/// >>> rgsafemath.sum_bf16([0x3F80, 0x4020])
/// 3.5
#[pyfunction]
pub fn sum_bf16(bits: &Bound<'_, PyAny>) -> PyResult<f64> {
    let kernel = rgsafemath_core::sum_bf16_certified;
    Ok(reduce(bfloat16s(bits, "bits")?, 4, kernel))
}

/// Exact sum of bfloat16 numbers, given by their bits or as a bfloat16 array, rounded once.
///
/// The order of the numbers does not change a bit of the result.
///
/// >>> rgsafemath.repro_sum_bf16([0x3F80, 0x4020])
/// 3.5
#[pyfunction]
pub fn repro_sum_bf16(bits: &Bound<'_, PyAny>) -> PyResult<f64> {
    let kernel = rgsafemath_core::repro_sum_bf16;
    Ok(reduce(bfloat16s(bits, "bits")?, 4, kernel))
}

/// Compensated dot product of ``a`` and ``b``, which are converted to float16 first.
///
/// >>> rgsafemath.dot_f16([1.0, 2.0], [3.0, 4.0])
/// 11.0
#[pyfunction]
pub fn dot_f16(a: &Bound<'_, PyAny>, b: &Bound<'_, PyAny>) -> PyResult<f64> {
    let kernel = rgsafemath_core::dot_f16_certified;
    reduce_pairs(halves(a, "a")?, halves(b, "b")?, "a and b", 8, kernel)
}

/// Compensated dot product of bfloat16 numbers, given by their bits or as bfloat16 arrays.
///
/// >>> rgsafemath.dot_bf16([0x3F80, 0x4000], [0x4040, 0x4080])
/// 11.0
#[pyfunction]
pub fn dot_bf16(a: &Bound<'_, PyAny>, b: &Bound<'_, PyAny>) -> PyResult<f64> {
    let kernel = rgsafemath_core::dot_bf16_certified;
    reduce_pairs(bfloat16s(a, "a")?, bfloat16s(b, "b")?, "a and b", 8, kernel)
}

/// The value of `kernel`, whose work for one number is that of `cost` additions.
fn reduce<T: Sync, R: Send>(
    numbers: Numbers<'_, T>,
    cost: usize,
    kernel: impl FnOnce(&[T]) -> R + Send,
) -> R {
    let xs = &numbers[..];
    run(numbers.py(), cost.saturating_mul(xs.len()), || kernel(xs))
}

/// The numbers of rows and columns of the argument `name`. An array with one axis or none is a row.
fn rows_of(numbers: &Numbers<'_, f64>, name: &str) -> PyResult<[usize; 2]> {
    match *numbers.shape() {
        [] => Ok([1, 1]),
        [width] => Ok([1, width]),
        [rows, width] => Ok([rows, width]),
        ref shape => Err(value_error(format!(
            "{name} must be a 1-D or 2-D array, got {}-D",
            shape.len()
        ))),
    }
}

/// One value of `kernel` for each row, whose work for one number is that of `cost` additions.
fn reduce_rows<'py>(
    values: &Bound<'py, PyAny>,
    out: Option<&Bound<'py, PyAny>>,
    cost: usize,
    kernel: fn(&[f64], usize, &mut [f64]),
) -> PyResult<Array<'py>> {
    let numbers = reals(values, "values")?;
    let [rows, width] = rows_of(&numbers, "values")?;
    let (py, xs) = (numbers.py(), &numbers[..]);
    let mut result = Output::place(py, out, &[rows], &[addresses(xs)])?;
    let reduced = result.elements();
    let work = cost.saturating_mul(xs.len()).saturating_add(rows);
    run(py, work, || kernel(xs, width, reduced));
    result.finish()
}

/// One value of `kernel` for each of the `rows` rows of the arguments `x` and `y`.
fn reduce_row_pairs<'py>(
    x: &Numbers<'py, f64>,
    y: &Numbers<'py, f64>,
    out: Option<&Bound<'py, PyAny>>,
    rows: usize,
    kernel: impl FnOnce(&[f64], &[f64], &mut [f64]) + Send,
) -> PyResult<Array<'py>> {
    let (py, xs, ys) = (x.py(), &x[..], &y[..]);
    let mut result = Output::place(py, out, &[rows], &[addresses(xs), addresses(ys)])?;
    let products = result.elements();
    let work = xs.len().saturating_mul(2).saturating_add(rows);
    run(py, work, || kernel(xs, ys, products));
    result.finish()
}

fn unequal_rows(x: &Numbers<'_, f64>, y: &Numbers<'_, f64>) -> PyResult<PyErr> {
    Ok(value_error(format!(
        "x and y must have rows of the same number and width, got the shapes {} and {}",
        PyTuple::new(x.py(), x.shape())?,
        PyTuple::new(y.py(), y.shape())?
    )))
}

/// The value of `kernel`, whose work for one pair is that of `cost` additions.
fn reduce_pairs<T: Sync, R: Send>(
    first: Numbers<'_, T>,
    second: Numbers<'_, T>,
    names: &str,
    cost: usize,
    kernel: impl FnOnce(&[T], &[T]) -> R + Send,
) -> PyResult<R> {
    let (xs, ys) = (&first[..], &second[..]);
    if xs.len() != ys.len() {
        return Err(value_error(format!(
            "{names} must have the same number of elements, got {} and {}",
            xs.len(),
            ys.len()
        )));
    }
    let work = cost.saturating_mul(xs.len());
    Ok(run(first.py(), work, || kernel(xs, ys)))
}

/// `reduce_pairs` for the arguments `x` and `y`.
pub fn reduce_reals<R: Send>(
    x: &Bound<'_, PyAny>,
    y: &Bound<'_, PyAny>,
    cost: usize,
    kernel: impl FnOnce(&[f64], &[f64]) -> R + Send,
) -> PyResult<R> {
    reduce_pairs(reals(x, "x")?, reals(y, "y")?, "x and y", cost, kernel)
}
