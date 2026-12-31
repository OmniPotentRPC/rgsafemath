// MIT License
// Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>

//! Functions that reduce arrays to a few numbers. An array of any shape counts as one sequence in
//! C order.

use pyo3::prelude::*;
use rgsafemath_core::{
    ProductFloor, ReduceLaneSplit, ReduceMerge, ReduceNormTail, ReduceOptions, ReducePrefetch,
    ReduceProof, ReduceShare,
};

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

/// Mean of ``values`` with one rounding of the ``sum2`` pair over the count.
///
/// >>> rgsafemath.mean2([1e16, 2.0, -1e16, 2.0])
/// 1.0
#[pyfunction]
pub fn mean2(values: &Bound<'_, PyAny>) -> PyResult<f64> {
    Ok(reduce(reals(values, "values")?, 1, rgsafemath_core::mean2))
}

/// Mean of ``values`` divided by an explicit ``count``. A zero count returns NaN.
///
/// >>> rgsafemath.mean2_by([1e16, 4.0, -1e16], 2.0)
/// 2.0
#[pyfunction]
pub fn mean2_by(values: &Bound<'_, PyAny>, count: f64) -> PyResult<f64> {
    Ok(reduce(reals(values, "values")?, 1, |xs| {
        rgsafemath_core::mean2_by(xs, count)
    }))
}

fn rows_2d<'py>(
    values: &Bound<'py, PyAny>,
    name: &str,
) -> PyResult<(Numbers<'py, f64>, usize, usize)> {
    let numbers = reals(values, name)?;
    match *numbers.shape() {
        [width] => Ok((numbers, 1, width)),
        [rows, width] => Ok((numbers, rows, width)),
        ref shape => Err(value_error(format!(
            "{name} must be a 1-D or 2-D array, got {}-D",
            shape.len()
        ))),
    }
}

fn row_reduce<'py>(
    values: &Bound<'py, PyAny>,
    out: Option<&Bound<'py, PyAny>>,
    cost: usize,
    kernel: fn(&[f64], usize, &mut [f64]),
) -> PyResult<Array<'py>> {
    let py = values.py();
    let (numbers, rows, width) = rows_2d(values, "values")?;
    let xs = &numbers[..];
    let mut result = Output::place(py, out, &[rows], &[addresses(xs)])?;
    let dest = result.elements();
    run(py, xs.len().saturating_mul(cost), || {
        kernel(xs, width, dest)
    });
    result.finish()
}

/// Compensated ``sum2`` of each row of ``values`` along the last axis.
///
/// >>> rgsafemath.sum2_rows([[1e16, 1.0, -1e16], [2.0, 3.0, 4.0]])
/// array([1., 9.])
#[pyfunction]
#[pyo3(signature = (values, *, out=None))]
pub fn sum2_rows<'py>(
    values: &Bound<'py, PyAny>,
    out: Option<&Bound<'py, PyAny>>,
) -> PyResult<Array<'py>> {
    row_reduce(values, out, 1, rgsafemath_core::sum2_rows)
}

/// Compensated ``mean2`` of each row of ``values`` along the last axis.
///
/// >>> rgsafemath.mean2_rows([[1e16, 3.0, -1e16], [2.0, 4.0, 6.0]])
/// array([1., 4.])
#[pyfunction]
#[pyo3(signature = (values, *, out=None))]
pub fn mean2_rows<'py>(
    values: &Bound<'py, PyAny>,
    out: Option<&Bound<'py, PyAny>>,
) -> PyResult<Array<'py>> {
    row_reduce(values, out, 1, rgsafemath_core::mean2_rows)
}

/// Compensated ``dot2`` of each matching row of ``x`` and ``y``.
///
/// >>> rgsafemath.dot2_rows([[1e16, 1.0, -1e16], [1.0, 2.0, 3.0]], [[1.0, 2.0, 1.0], [4.0, 5.0, 6.0]])
/// array([ 2., 32.])
#[pyfunction]
#[pyo3(signature = (x, y, *, out=None))]
pub fn dot2_rows<'py>(
    x: &Bound<'py, PyAny>,
    y: &Bound<'py, PyAny>,
    out: Option<&Bound<'py, PyAny>>,
) -> PyResult<Array<'py>> {
    let py = x.py();
    let (xs_arr, rows, width) = rows_2d(x, "x")?;
    let (ys_arr, y_rows, y_width) = rows_2d(y, "y")?;
    if (rows, width) != (y_rows, y_width) {
        return Err(value_error("x and y must have identical shapes"));
    }
    let (xs, ys) = (&xs_arr[..], &ys_arr[..]);
    let mut result = Output::place(py, out, &[rows], &[addresses(xs), addresses(ys)])?;
    let dest = result.elements();
    run(py, xs.len().saturating_mul(2), || {
        rgsafemath_core::dot2_rows(xs, ys, rows, width, dest);
    });
    result.finish()
}

/// Exact ``repro_dot`` of each matching row of ``x`` and ``y``.
///
/// >>> rgsafemath.repro_dot_rows([[1e200, 1.0, 1e200]], [[1e200, 2.0, -1e200]])
/// array([2.])
#[pyfunction]
#[pyo3(signature = (x, y, *, out=None))]
pub fn repro_dot_rows<'py>(
    x: &Bound<'py, PyAny>,
    y: &Bound<'py, PyAny>,
    out: Option<&Bound<'py, PyAny>>,
) -> PyResult<Array<'py>> {
    let py = x.py();
    let (xs_arr, rows, width) = rows_2d(x, "x")?;
    let (ys_arr, y_rows, y_width) = rows_2d(y, "y")?;
    if (rows, width) != (y_rows, y_width) {
        return Err(value_error("x and y must have identical shapes"));
    }
    let (xs, ys) = (&xs_arr[..], &ys_arr[..]);
    let mut result = Output::place(py, out, &[rows], &[addresses(xs), addresses(ys)])?;
    let dest = result.elements();
    run(py, xs.len().saturating_mul(4), || {
        rgsafemath_core::repro_dot_rows(xs, ys, width, dest);
    });
    result.finish()
}

/// Exact ``repro_dot`` of each row of ``rows`` with a 1-D vector ``partner``.
///
/// >>> rgsafemath.repro_dot_rows_broadcast([[1e200, 1.0, 1e200]], [1e200, 3.0, -1e200])
/// array([3.])
#[pyfunction]
#[pyo3(signature = (rows, partner, *, out=None))]
pub fn repro_dot_rows_broadcast<'py>(
    rows: &Bound<'py, PyAny>,
    partner: &Bound<'py, PyAny>,
    out: Option<&Bound<'py, PyAny>>,
) -> PyResult<Array<'py>> {
    let py = rows.py();
    let (xs_arr, count, width) = rows_2d(rows, "rows")?;
    let ys_arr = reals(partner, "partner")?;
    if ys_arr.shape() != [width] {
        return Err(value_error("partner must have the row width of rows"));
    }
    let (xs, ys) = (&xs_arr[..], &ys_arr[..]);
    let mut result = Output::place(py, out, &[count], &[addresses(xs), addresses(ys)])?;
    let dest = result.elements();
    run(py, xs.len().saturating_mul(4), || {
        if width == 0 {
            dest.fill(0.0);
            return;
        }
        for (slot, row) in dest.iter_mut().zip(xs.chunks_exact(width)) {
            *slot = rgsafemath_core::repro_dot(row, ys);
        }
    });
    result.finish()
}

/// Certified ``log_sum_exp_certified`` of each row of ``values`` along the last axis.
///
/// >>> rgsafemath.log_sum_exp_rows([[0.0, 0.0], [1000.0, 1000.0]])
/// array([6.93147181e-01, 1.00069315e+03])
#[pyfunction]
#[pyo3(signature = (values, *, out=None))]
pub fn log_sum_exp_rows<'py>(
    values: &Bound<'py, PyAny>,
    out: Option<&Bound<'py, PyAny>>,
) -> PyResult<Array<'py>> {
    row_reduce(values, out, 32, rgsafemath_core::log_sum_exp_rows)
}

/// Certified log-softmax of each row of ``values`` along the last axis.
///
/// >>> np.allclose(rgsafemath.log_softmax_rows([[0.0, 0.0]]), [[-np.log(2.0), -np.log(2.0)]])
/// True
#[pyfunction]
#[pyo3(signature = (values, *, out=None))]
pub fn log_softmax_rows<'py>(
    values: &Bound<'py, PyAny>,
    out: Option<&Bound<'py, PyAny>>,
) -> PyResult<Array<'py>> {
    let py = values.py();
    let (numbers, rows, width) = rows_2d(values, "values")?;
    let xs = &numbers[..];
    let mut result = Output::place(py, out, &[rows, width], &[addresses(xs)])?;
    let dest = result.elements();
    run(py, xs.len().saturating_mul(32), || {
        rgsafemath_core::log_softmax_rows(xs, width, dest);
    });
    result.finish()
}

/// Sum of ``values`` as accurate as in ``k`` times the precision, rounded at the end.
///
/// >>> values = [1e48, 1e24, 1.0, -1e24, -1e48]
/// >>> rgsafemath.sum2(values), rgsafemath.sum_k(values, k=3)
/// (0.0, 1.0)
#[pyfunction]
#[pyo3(signature = (values, k=3))]
pub fn sum_k(
    values: &Bound<'_, PyAny>,
    #[pyo3(from_py_with = crate::arguments::arg_i64_k)] k: i64,
) -> PyResult<f64> {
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
pub fn fab_sum(
    xs: &Bound<'_, PyAny>,
    #[pyo3(from_py_with = crate::arguments::arg_i64_block_size)] block_size: i64,
) -> PyResult<f64> {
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

/// Euclidean length of ``x`` without overflow or underflow on the way.
///
/// >>> rgsafemath.blue_norm2([3.0 * 2.0**600, 4.0 * 2.0**600]) == 5.0 * 2.0**600
/// True
#[pyfunction]
pub fn blue_norm2(x: &Bound<'_, PyAny>) -> PyResult<f64> {
    Ok(reduce(reals(x, "x")?, 1, rgsafemath_core::blue_norm2))
}

#[allow(clippy::too_many_arguments)]
fn tuned_options(
    twosum_prefix: usize,
    norm_tail: u32,
    share: u32,
    proof: u32,
    merge: u32,
    workers: u32,
    parallel_from: usize,
    block_elems: usize,
    prefetch_bytes: u32,
    prefetch: u32,
    lane_split: u32,
) -> ReduceOptions {
    ReduceOptions {
        share: match share {
            1 => ReduceShare::Lanes,
            2 => ReduceShare::Blocks,
            _ => ReduceShare::Serial,
        },
        proof: match proof {
            1 => ReduceProof::Knuth,
            2 => ReduceProof::Dominating,
            _ => ReduceProof::Proved,
        },
        lane_split: if lane_split == 1 {
            ReduceLaneSplit::Requested
        } else {
            ReduceLaneSplit::Auto
        },
        merge: if merge == 1 {
            ReduceMerge::Pairwise
        } else {
            ReduceMerge::Index
        },
        workers,
        parallel_from,
        block_elems,
        prefetch_bytes,
        prefetch: match prefetch {
            1 => ReducePrefetch::T1,
            2 => ReducePrefetch::T2,
            3 => ReducePrefetch::Nta,
            _ => ReducePrefetch::T0,
        },
        twosum_prefix,
        norm_tail: if norm_tail == 0 {
            ReduceNormTail::OneStep
        } else {
            ReduceNormTail::TwoStep
        },
        product_floor: ProductFloor::DEFAULT,
    }
}

/// Certified Euclidean length of ``x`` with a selectable schedule and tail.
///
/// >>> rgsafemath.blue_norm2_tuned([3.0, 4.0])
/// 5.0
#[pyfunction]
#[allow(clippy::too_many_arguments)]
#[pyo3(signature = (
    x,
    twosum_prefix=256,
    norm_tail=1,
    *,
    share=0,
    proof=0,
    merge=0,
    workers=0,
    parallel_from=16384,
    block_elems=0,
    prefetch_bytes=0,
    prefetch=0,
    lane_split=0
))]
pub fn blue_norm2_tuned(
    x: &Bound<'_, PyAny>,
    twosum_prefix: usize,
    norm_tail: u32,
    share: u32,
    proof: u32,
    merge: u32,
    workers: u32,
    parallel_from: usize,
    block_elems: usize,
    prefetch_bytes: u32,
    prefetch: u32,
    lane_split: u32,
) -> PyResult<f64> {
    let opts = tuned_options(
        twosum_prefix,
        norm_tail,
        share,
        proof,
        merge,
        workers,
        parallel_from,
        block_elems,
        prefetch_bytes,
        prefetch,
        lane_split,
    );
    Ok(reduce(reals(x, "x")?, 1, move |xs| {
        rgsafemath_core::blue_norm2_with(xs, opts)
    }))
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

/// Weighted count, weight sums, mean, variances, effective sample size and standard error of
/// ``xs`` with non-negative weights ``ws``.
///
/// Returns ``(count, w_sum, w_sum2, mean, m2, variance_pop, variance_reliability, n_eff, se)``.
///
/// >>> rgsafemath.weighted_welford_stats([1.0, 2.0, 3.0, 4.0], [1.0, 1.0, 1.0, 1.0])[:6]
/// (4, 4.0, 4.0, 2.5, 5.0, 1.25)
#[pyfunction]
#[allow(clippy::type_complexity)]
pub fn weighted_welford_stats(
    xs: &Bound<'_, PyAny>,
    ws: &Bound<'_, PyAny>,
) -> PyResult<(u64, f64, f64, f64, f64, f64, f64, f64, f64)> {
    let state = reduce_pairs(
        reals(xs, "xs")?,
        reals(ws, "ws")?,
        "xs and ws",
        32,
        rgsafemath_core::weighted_welford_stats,
    )?;
    Ok((
        state.count,
        state.w_sum,
        state.w_sum2,
        state.mean,
        state.m2,
        state.variance_pop(),
        state.variance_reliability(),
        state.effective_sample_size(),
        state.standard_error(),
    ))
}

/// Rank-invariant certified Shannon entropy in bits, with optional Miller-Madow correction.
///
/// >>> rgsafemath.entropy_bits_certified([1.0, 1.0, 1.0, 1.0])
/// 2.0
#[pyfunction]
#[pyo3(signature = (weights, miller_madow=false))]
pub fn entropy_bits_certified(weights: &Bound<'_, PyAny>, miller_madow: bool) -> PyResult<f64> {
    Ok(reduce(reals(weights, "weights")?, 32, |ws| {
        rgsafemath_core::entropy_bits_certified(ws, miller_madow)
    }))
}

/// Cancellation-free two-pass Pebay covariance and Pearson correlation of ``x`` and ``y``.
///
/// Returns ``(count, mean_x, mean_y, m2_x, m2_y, c_xy, pearson_r)``.
///
/// >>> rgsafemath.pebay_cov_stats([1.0, 2.0, 3.0], [2.0, 4.0, 6.0])
/// (3, 2.0, 4.0, 2.0, 8.0, 4.0, 1.0)
#[pyfunction]
#[allow(clippy::type_complexity)]
pub fn pebay_cov_stats(
    x: &Bound<'_, PyAny>,
    y: &Bound<'_, PyAny>,
) -> PyResult<(u64, f64, f64, f64, f64, f64, f64)> {
    let st = reduce_reals(x, y, 32, rgsafemath_core::pebay_cov_stats)?;
    Ok((
        st.count,
        st.mean_x,
        st.mean_y,
        st.m2_x,
        st.m2_y,
        st.c_xy,
        st.pearson_r(),
    ))
}

/// Certified lag-1 autocorrelation computed via cancellation-free Pebay covariance.
///
/// >>> rgsafemath.lag1_autocorr_certified([1.0, -1.0, 1.0, -1.0])
/// -1.0
#[pyfunction]
pub fn lag1_autocorr_certified(xs: &Bound<'_, PyAny>) -> PyResult<f64> {
    Ok(reduce(
        reals(xs, "xs")?,
        32,
        rgsafemath_core::lag1_autocorr_certified,
    ))
}

/// Rank-invariant certified Brier score ``sum((p - y)**2) / n``.
///
/// >>> rgsafemath.brier_score_certified([0.0, 1.0], [0.0, 1.0])
/// 0.0
#[pyfunction]
pub fn brier_score_certified(
    probs: &Bound<'_, PyAny>,
    outcomes: &Bound<'_, PyAny>,
) -> PyResult<f64> {
    reduce_pairs(
        reals(probs, "probs")?,
        reals(outcomes, "outcomes")?,
        "probs and outcomes",
        16,
        rgsafemath_core::brier_score_certified,
    )
}

/// Rank-invariant certified binary log-loss with optional probability clipping.
///
/// >>> rgsafemath.log_loss_certified([0.0, 1.0], [0.0, 1.0], eps=0.0)
/// 0.0
#[pyfunction]
#[pyo3(signature = (probs, outcomes, eps=1e-15))]
pub fn log_loss_certified(
    probs: &Bound<'_, PyAny>,
    outcomes: &Bound<'_, PyAny>,
    eps: f64,
) -> PyResult<f64> {
    reduce_pairs(
        reals(probs, "probs")?,
        reals(outcomes, "outcomes")?,
        "probs and outcomes",
        32,
        |ps, ys| rgsafemath_core::log_loss_certified(ps, ys, eps),
    )
}

/// Certified Flyvbjerg-Petersen blocking plateau estimate for the time series ``xs``.
///
/// Returns ``(block_size, n_blocks, mean, variance, se, se_uncertainty)``.
///
/// >>> rgsafemath.flyvbjerg_petersen_certified_se([1.0, 2.0, 1.0, 2.0, 1.0, 2.0, 1.0, 2.0])[2]
/// 1.5
#[pyfunction]
pub fn flyvbjerg_petersen_certified_se(
    xs: &Bound<'_, PyAny>,
) -> PyResult<(usize, usize, f64, f64, f64, f64)> {
    let lv = reduce(
        reals(xs, "xs")?,
        64,
        rgsafemath_core::flyvbjerg_petersen_certified_se,
    );
    Ok((
        lv.block_size,
        lv.n_blocks,
        lv.mean,
        lv.variance,
        lv.se,
        lv.se_uncertainty,
    ))
}

/// Burn-in index and stationary tail statistics of ``xs`` minimizing suffix standard error.
///
/// Returns ``(burn_in, n_eff, mean, variance, se)``.
///
/// >>> rgsafemath.suffix_scatter_equilibration([100.0, 50.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0])
/// (2, 6, 1.0, 0.0, 0.0)
#[pyfunction]
pub fn suffix_scatter_equilibration(
    xs: &Bound<'_, PyAny>,
) -> PyResult<(usize, usize, f64, f64, f64)> {
    let eq = reduce(
        reals(xs, "xs")?,
        32,
        rgsafemath_core::suffix_scatter_equilibration,
    );
    Ok((eq.burn_in, eq.n_eff, eq.mean, eq.variance, eq.se))
}

/// Rank-invariant L1 distance ``sum(abs(x - y))`` without cancellation.
///
/// >>> rgsafemath.l1_distance_certified([1e16, 1.0, -1e16], [1e16, 0.0, -1e16])
/// 1.0
#[pyfunction]
pub fn l1_distance_certified(x: &Bound<'_, PyAny>, y: &Bound<'_, PyAny>) -> PyResult<f64> {
    reduce_reals(x, y, 8, rgsafemath_core::l1_distance_certified)
}

/// Overflow- and underflow-free rank-invariant Lp norm of ``x`` for ``p > 0``.
///
/// >>> rgsafemath.lp_norm_certified([3.0 * 2.0**600, 4.0 * 2.0**600], 2.0) == 5.0 * 2.0**600
/// True
#[pyfunction]
pub fn lp_norm_certified(x: &Bound<'_, PyAny>, p: f64) -> PyResult<f64> {
    Ok(reduce(reals(x, "x")?, 32, |xs| {
        rgsafemath_core::lp_norm_certified(xs, p)
    }))
}

/// Overflow- and underflow-free rank-invariant Lp distance between ``x`` and ``y`` for ``p > 0``.
///
/// >>> rgsafemath.lp_distance_certified([1e16, 3.0], [1e16, -1.0], 2.0)
/// 4.0
#[pyfunction]
pub fn lp_distance_certified(x: &Bound<'_, PyAny>, y: &Bound<'_, PyAny>, p: f64) -> PyResult<f64> {
    reduce_reals(x, y, 32, |xs, ys| {
        rgsafemath_core::lp_distance_certified(xs, ys, p)
    })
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

/// Certified dot product of ``x`` and ``y`` with a selectable schedule and tail.
///
/// >>> rgsafemath.dot2_tuned([3.0, 4.0], [3.0, 4.0])
/// 25.0
#[pyfunction]
#[allow(clippy::too_many_arguments)]
#[pyo3(signature = (
    x,
    y,
    twosum_prefix=256,
    norm_tail=1,
    *,
    share=0,
    proof=0,
    merge=0,
    workers=0,
    parallel_from=16384,
    block_elems=0,
    prefetch_bytes=0,
    prefetch=0,
    lane_split=0
))]
pub fn dot2_tuned(
    x: &Bound<'_, PyAny>,
    y: &Bound<'_, PyAny>,
    twosum_prefix: usize,
    norm_tail: u32,
    share: u32,
    proof: u32,
    merge: u32,
    workers: u32,
    parallel_from: usize,
    block_elems: usize,
    prefetch_bytes: u32,
    prefetch: u32,
    lane_split: u32,
) -> PyResult<f64> {
    let opts = tuned_options(
        twosum_prefix,
        norm_tail,
        share,
        proof,
        merge,
        workers,
        parallel_from,
        block_elems,
        prefetch_bytes,
        prefetch,
        lane_split,
    );
    reduce_reals(x, y, 2, move |xs, ys| {
        rgsafemath_core::dot2_with(xs, ys, opts)
    })
}

/// Certified dot product of ``x`` and ``y`` with a selectable schedule and product floor.
///
/// >>> rgsafemath.dot2_tuned_floor([3.0, 4.0], [3.0, 4.0])
/// 25.0
#[pyfunction]
#[allow(clippy::too_many_arguments)]
#[pyo3(signature = (
    x,
    y,
    twosum_prefix=256,
    norm_tail=1,
    *,
    share=0,
    proof=0,
    merge=0,
    workers=0,
    parallel_from=16384,
    block_elems=0,
    prefetch_bytes=0,
    prefetch=0,
    lane_split=0,
    product_floor=3
))]
pub fn dot2_tuned_floor(
    x: &Bound<'_, PyAny>,
    y: &Bound<'_, PyAny>,
    twosum_prefix: usize,
    norm_tail: u32,
    share: u32,
    proof: u32,
    merge: u32,
    workers: u32,
    parallel_from: usize,
    block_elems: usize,
    prefetch_bytes: u32,
    prefetch: u32,
    lane_split: u32,
    product_floor: u32,
) -> PyResult<f64> {
    let mut opts = tuned_options(
        twosum_prefix,
        norm_tail,
        share,
        proof,
        merge,
        workers,
        parallel_from,
        block_elems,
        prefetch_bytes,
        prefetch,
        lane_split,
    );
    opts.product_floor = match product_floor {
        0 => ProductFloor::Magnitude,
        1 => ProductFloor::Mask,
        2 => ProductFloor::Rescan,
        4 => ProductFloor::Dropped,
        5 => ProductFloor::Bits,
        _ => ProductFloor::Repair,
    };
    reduce_reals(x, y, 2, move |xs, ys| {
        rgsafemath_core::dot2_with(xs, ys, opts)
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
pub fn dot_k(
    x: &Bound<'_, PyAny>,
    y: &Bound<'_, PyAny>,
    #[pyo3(from_py_with = crate::arguments::arg_i64_k)] k: i64,
) -> PyResult<f64> {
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

/// Exact 3-factor dot product of ``a``, ``b``, and ``c``, rounded once to the nearest number.
///
/// Exact across the entire finite binary64 exponent range including overflow cancellation.
///
/// >>> rgsafemath.exact_dot3([1e200, 1.0, -1e200], [1e200, 2.0, 1e200], [1e200, 3.0, 1e200])
/// 6.0
#[pyfunction]
pub fn exact_dot3(
    a: &Bound<'_, PyAny>,
    b: &Bound<'_, PyAny>,
    c: &Bound<'_, PyAny>,
) -> PyResult<f64> {
    let first = reals(a, "a")?;
    let second = reals(b, "b")?;
    let third = reals(c, "c")?;
    let (xs, ys, zs) = (&first[..], &second[..], &third[..]);
    if xs.len() != ys.len() || xs.len() != zs.len() {
        return Err(value_error(format!(
            "a, b, and c must have the same number of elements, got {}, {}, and {}",
            xs.len(),
            ys.len(),
            zs.len()
        )));
    }
    let work = 32usize.saturating_mul(xs.len());
    Ok(run(first.py(), work, || {
        rgsafemath_core::exact_dot3(xs, ys, zs)
    }))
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
