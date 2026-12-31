// MIT License
// Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>

//! Numbers in the format binary128.
//!
//! NumPy has no such dtype. An array of `n` numbers is a uint64 array of the shape `(n, 2)`, whose
//! rows have the low 64 bits of a number and then the high ones.

use std::slice;

use pyo3::prelude::*;
use rgsafemath_core::binary128::{self, Binary128, Binary128Opts};

use crate::arguments::{count, named, value_error};
use crate::arrays::{Array, Numbers, Output, addresses, integers, run};

const _: () = assert!(size_of::<Binary128>() == 16 && align_of::<Binary128>() == align_of::<u64>());

/// Sum of each pair of the binary128 numbers ``a`` and ``b``, rounded to the nearest one.
///
/// The arguments and the result are uint64 arrays of the shape ``(n, 2)`` with the low and the
/// high 64 bits of ``n`` numbers. ``out`` is an array for the result.
///
/// >>> one = np.array([rgsafemath.binary128_from_f64(1.0)], dtype=np.uint64)
/// >>> rgsafemath.binary128_format(*rgsafemath.binary128_add(one, one)[0])
/// '2.00000000000000000000000000000000000e+0'
#[pyfunction]
#[pyo3(signature = (a, b, threads=1, *, out=None))]
pub fn binary128_add<'py>(
    a: &Bound<'py, PyAny>,
    b: &Bound<'py, PyAny>,
    #[pyo3(from_py_with = crate::arguments::arg_i64_threads)] threads: i64,
    out: Option<&Bound<'py, PyAny>>,
) -> PyResult<Array<'py>> {
    let py = a.py();
    let options = options(threads, 0)?;
    let (a, b) = (words(a, "a")?, words(b, "b")?);
    b.check_shape("b", a.shape())?;
    let inputs = [addresses(&a), addresses(&b)];
    let mut result = Output::<u64>::place(py, out, a.shape(), &inputs)?;
    let words = result.elements();
    // SAFETY: the assertion above, and all bits are values of both types.
    let sums = unsafe { slice::from_raw_parts_mut(words.as_mut_ptr().cast(), words.len() / 2) };
    let (a, b) = (numbers(&a), numbers(&b));
    run(py, a.len().saturating_mul(16), || {
        binary128::add_slice(a, b, sums, options)
    })
    .map_err(value_error)?;
    result.finish()
}

/// Sum of the binary128 numbers in ``values``, a uint64 array of the shape ``(n, 2)``.
///
/// ``accumulate`` is 0 for plain additions, 1 for compensated ones, and 2 for the exact sum,
/// rounded once. Only the last one has the same bits for every number of ``threads``.
///
/// Returns the low and the high 64 bits of the sum.
///
/// >>> values = [rgsafemath.binary128_from_f64(x) for x in (1e60, 1.0, -1e60)]
/// >>> rgsafemath.binary128_format(*rgsafemath.binary128_sum(values, accumulate=2))
/// '1.00000000000000000000000000000000000e+0'
#[pyfunction]
#[pyo3(signature = (values, threads=1, accumulate=0))]
pub fn binary128_sum(
    values: &Bound<'_, PyAny>,
    #[pyo3(from_py_with = crate::arguments::arg_i64_threads)] threads: i64,
    #[pyo3(from_py_with = crate::arguments::arg_i64_accumulate)] accumulate: i64,
) -> PyResult<(u64, u64)> {
    let options = options(threads, accumulate)?;
    let values = words(values, "values")?;
    let xs = numbers(&values);
    let sum = run(values.py(), xs.len().saturating_mul(16), || {
        binary128::sum(xs, options)
    });
    Ok((sum.lo, sum.hi))
}

/// Dot product of the binary128 numbers ``x`` and ``y``, uint64 arrays of the shape ``(n, 2)``.
///
/// ``threads`` and ``accumulate`` are those of ``binary128_sum``.
///
/// Returns the low and the high 64 bits of the dot product.
///
/// >>> x = np.array([rgsafemath.binary128_from_f64(3.0)], dtype=np.uint64)
/// >>> rgsafemath.binary128_format(*rgsafemath.binary128_dot(x, x))
/// '9.00000000000000000000000000000000000e+0'
#[pyfunction]
#[pyo3(signature = (x, y, threads=1, accumulate=0))]
pub fn binary128_dot(
    x: &Bound<'_, PyAny>,
    y: &Bound<'_, PyAny>,
    #[pyo3(from_py_with = crate::arguments::arg_i64_threads)] threads: i64,
    #[pyo3(from_py_with = crate::arguments::arg_i64_accumulate)] accumulate: i64,
) -> PyResult<(u64, u64)> {
    let options = options(threads, accumulate)?;
    let (x, y) = (words(x, "x")?, words(y, "y")?);
    y.check_shape("y", x.shape())?;
    let (xs, ys) = (numbers(&x), numbers(&y));
    let dot = run(x.py(), xs.len().saturating_mul(32), || {
        binary128::dot(xs, ys, options)
    });
    Ok((dot.lo, dot.hi))
}

/// Matrix product of the binary128 arrays ``a`` of shape ``(m, k, 2)`` and ``b`` of shape
/// ``(k, n, 2)`` via Ozaki Scheme II CRT over 15-bit primes.
///
/// Returns a uint64 array of shape ``(m, n, 2)``.
///
/// >>> one = rgsafemath.binary128_from_f64(1.0)
/// >>> two = rgsafemath.binary128_from_f64(2.0)
/// >>> a = np.array([[one, two]], dtype=np.uint64)
/// >>> b = np.array([[two], [one]], dtype=np.uint64)
/// >>> rgsafemath.binary128_format(*rgsafemath.binary128_gemm_ozaki2(a, b)[0, 0])
/// '4.00000000000000000000000000000000000e+0'
#[pyfunction]
#[pyo3(signature = (a, b, threads=1, *, out=None))]
pub fn binary128_gemm_ozaki2<'py>(
    a: &Bound<'py, PyAny>,
    b: &Bound<'py, PyAny>,
    #[pyo3(from_py_with = crate::arguments::arg_i64_threads)] threads: i64,
    out: Option<&Bound<'py, PyAny>>,
) -> PyResult<Array<'py>> {
    let py = a.py();
    let opts = options(threads, 2)?;
    let (a, b) = (integers(a, "a")?, integers(b, "b")?);
    let [m, k, 2] = *a.shape() else {
        return Err(value_error(format!(
            "a must have the shape (m, k, 2), got {:?}",
            a.shape()
        )));
    };
    let [kb, n, 2] = *b.shape() else {
        return Err(value_error(format!(
            "b must have the shape (k, n, 2), got {:?}",
            b.shape()
        )));
    };
    if kb != k {
        return Err(value_error(format!(
            "a and b inner dimensions disagree: a has k={k}, b has k={kb}"
        )));
    }
    let inputs = [addresses(&a), addresses(&b)];
    let mut out = Output::<u64>::place(py, out, &[m, n, 2], &inputs)?;
    let words_out = out.elements();
    // SAFETY: the assertion above, and all bits are values of both types.
    let c_slice =
        unsafe { slice::from_raw_parts_mut(words_out.as_mut_ptr().cast(), words_out.len() / 2) };
    let (a_slice, b_slice) = (numbers(&a), numbers(&b));
    let work = m.saturating_mul(n).saturating_mul(k).saturating_mul(32);
    run(py, work, || {
        binary128::gemm_ozaki2(a_slice, b_slice, c_slice, m, n, k, opts)
    })
    .map_err(value_error)?;
    out.finish()
}

/// The binary128 number nearest to the decimal or hexadecimal number ``text``.
///
/// Returns its low and high 64 bits.
///
/// >>> low, high = rgsafemath.binary128_parse("0.1")
/// >>> hex(high)
/// '0x3ffb999999999999'
#[pyfunction]
pub fn binary128_parse(text: &str) -> PyResult<(u64, u64)> {
    let Some(number) = Binary128::parse(text) else {
        return Err(value_error(format!("text is not a number: {text:?}")));
    };
    Ok((number.lo, number.hi))
}

/// The low and the high 64 bits of ``value`` in the format binary128, which holds it exactly.
///
/// >>> rgsafemath.binary128_from_f64(1.0) == (0, 0x3FFF000000000000)
/// True
#[pyfunction]
pub fn binary128_from_f64(value: f64) -> (u64, u64) {
    let number = Binary128::from_f64(value);
    (number.lo, number.hi)
}

/// Decimal text of the binary128 number with the low bits ``lo`` and the high bits ``hi``.
///
/// It has 36 digits, and ``binary128_parse`` gives the same number for it.
///
/// >>> rgsafemath.binary128_format(*rgsafemath.binary128_parse("0.1"))
/// '1.00000000000000000000000000000000005e-1'
#[pyfunction]
pub fn binary128_format(lo: &Bound<'_, PyAny>, hi: &Bound<'_, PyAny>) -> PyResult<String> {
    let bits = |half: &Bound<'_, PyAny>, name| {
        let bits: PyResult<u64> = half.extract();
        bits.map_err(|err| named(half.py(), name, err))
    };
    let number = Binary128 {
        lo: bits(lo, "lo")?,
        hi: bits(hi, "hi")?,
    };
    Ok(number.to_decimal())
}

/// The bits of binary128 numbers in an array of the shape `(n, 2)`.
fn words<'py>(value: &Bound<'py, PyAny>, name: &str) -> PyResult<Numbers<'py, u64>> {
    let words = integers(value, name)?;
    match words.matrix(name)? {
        (_, 2) => Ok(words),
        (rows, columns) => Err(value_error(format!(
            "{name} must have the shape (n, 2), got ({rows}, {columns})"
        ))),
    }
}

fn numbers<'a>(words: &'a Numbers<'_, u64>) -> &'a [Binary128] {
    // SAFETY: the assertion above, and all bits are values of both types.
    unsafe { slice::from_raw_parts(words.as_ptr().cast(), words.len() / 2) }
}

fn options(threads: i64, accumulate: i64) -> PyResult<Binary128Opts> {
    if !(0..=2).contains(&accumulate) {
        return Err(value_error(format!(
            "accumulate must be 0, 1 or 2, got {accumulate}"
        )));
    }
    Ok(Binary128Opts {
        threads: count(threads, "threads")?,
        accumulate: accumulate as u32,
        ..Binary128Opts::correct()
    })
}
