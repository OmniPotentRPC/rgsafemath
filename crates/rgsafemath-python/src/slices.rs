// MIT License
// Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>

//! Functions of each element of an array.

use pyo3::prelude::*;
use pyo3::types::PyTuple;

use crate::arguments::value_error;
use crate::arrays::{Array, Number, Numbers, Output, addresses, reals, run, singles};

/// The work for one element, in additions. The functions differ, but none is much cheaper.
const WORK: usize = 16;

/// Functions of one array: `slice = scalar` applies the function `scalar` to each element.
macro_rules! slices {
    ($($name:ident = $scalar:ident;)*) => {$(
        #[doc = concat!("``", stringify!($scalar), "`` of each element of ``xs``.")]
        ///
        /// The result is a float64 array with the shape of ``xs``. ``out`` is an array for the
        /// result, which can be ``xs`` itself.
        ///
        /// >>> xs = np.array([[0.25, 0.5], [0.75, 1.0]])
        #[doc = concat!(">>> ys = rgsafemath.", stringify!($name), "(xs)")]
        #[doc = concat!(">>> float(ys[1, 0]) == rgsafemath.", stringify!($scalar), "(0.75)")]
        /// True
        #[pyfunction]
        #[pyo3(signature = (xs, *, out=None))]
        pub fn $name<'py>(
            xs: &Bound<'py, PyAny>,
            out: Option<&Bound<'py, PyAny>>,
        ) -> PyResult<Array<'py>> {
            map(xs, out, rgsafemath_core::$name)
        }
    )*};
}

/// Functions of one array on several threads: `parallel = slice` has the bits of `slice`.
macro_rules! parallel_slices {
    ($($name:ident = $slice:ident;)*) => {$(
        #[doc = concat!("``", stringify!($slice), "`` on several threads, with the same bits.")]
        ///
        /// The result is a float64 array with the shape of ``xs``. ``out`` is an array for the
        /// result, which can be ``xs`` itself.
        ///
        /// >>> xs = np.linspace(0.0, 1.0, 100000)
        #[doc = concat!(">>> ys = rgsafemath.", stringify!($name), "(xs)")]
        #[doc = concat!(">>> np.array_equal(ys, rgsafemath.", stringify!($slice), "(xs))")]
        /// True
        #[pyfunction]
        #[pyo3(signature = (xs, *, out=None))]
        pub fn $name<'py>(
            xs: &Bound<'py, PyAny>,
            out: Option<&Bound<'py, PyAny>>,
        ) -> PyResult<Array<'py>> {
            map(xs, out, rgsafemath_core::$name)
        }
    )*};
}

slices! {
    acos_certified_slice = acos_certified;
    asin_certified_slice = asin_certified;
    atan_certified_slice = atan_certified;
    cos_certified_slice = cos_certified;
    cosh_certified_slice = cosh_certified;
    cospi_certified_slice = cospi_certified;
    erf_certified_slice = erf_certified;
    erfc_certified_slice = erfc_certified;
    erfcx_certified_slice = erfcx_certified;
    erfcx_deriv_certified_slice = erfcx_deriv_certified;
    exp_certified_slice = exp_certified;
    expm1_certified_slice = expm1_certified;
    ln1p_certified_slice = ln1p_certified;
    ln_certified_slice = ln_certified;
    ln_fast_slice = ln_fast;
    log1mexp_slice = log1mexp;
    phi1_certified_slice = phi1_certified;
    phi2_certified_slice = phi2_certified;
    sin_certified_slice = sin_certified;
    sinh_certified_slice = sinh_certified;
    sinpi_certified_slice = sinpi_certified;
    tanh_certified_slice = tanh_certified;
}

parallel_slices! {
    acos_certified_slice_parallel = acos_certified_slice;
    asin_certified_slice_parallel = asin_certified_slice;
    atan_certified_slice_parallel = atan_certified_slice;
    erf_certified_slice_parallel = erf_certified_slice;
    erfc_certified_slice_parallel = erfc_certified_slice;
    expm1_certified_slice_parallel = expm1_certified_slice;
    ln1p_certified_slice_parallel = ln1p_certified_slice;
}

/// Logistic function ``1 / (1 + exp(-x))`` of each element of ``xs``.
///
/// The result has the shape of ``xs``. It is a float32 array if ``xs`` is one, with the float64
/// values rounded once more, and else a float64 array. ``out`` is an array for the result, which
/// can be ``xs`` itself.
///
/// >>> rgsafemath.sigmoid_slice(np.array([-1000.0, 0.0, 1000.0], dtype=np.float32))
/// array([0. , 0.5, 1. ], dtype=float32)
#[pyfunction]
#[pyo3(signature = (xs, *, out=None))]
pub fn sigmoid_slice<'py>(
    xs: &Bound<'py, PyAny>,
    out: Option<&Bound<'py, PyAny>>,
) -> PyResult<Array<'py>> {
    let single = rgsafemath_core::sigmoid_f32_slice;
    map_floats(xs, out, single, rgsafemath_core::sigmoid_certified_slice)
}

/// ``ln(1 / (1 + exp(-x)))`` of each element of ``xs``, accurate in both tails.
///
/// The result has the shape of ``xs``. It is a float32 array if ``xs`` is one, with the float64
/// values rounded once more, and else a float64 array. ``out`` is an array for the result, which
/// can be ``xs`` itself.
///
/// >>> rgsafemath.log_sigmoid_slice([-1000.0, 0.0])
/// array([-1.00000000e+03, -6.93147181e-01])
#[pyfunction]
#[pyo3(signature = (xs, *, out=None))]
pub fn log_sigmoid_slice<'py>(
    xs: &Bound<'py, PyAny>,
    out: Option<&Bound<'py, PyAny>>,
) -> PyResult<Array<'py>> {
    let double = rgsafemath_core::log_sigmoid_certified_slice;
    map_floats(xs, out, rgsafemath_core::log_sigmoid_f32_slice, double)
}

/// ``atan2_certified`` of each pair of elements of ``ys`` and ``xs``, which have equal shapes.
///
/// The result is a float64 array with that shape. ``out`` is an array for the result, which can be
/// ``ys`` or ``xs`` itself.
///
/// >>> rgsafemath.atan2_certified_slice([0.0, 1.0], [-1.0, 0.0])
/// array([3.14159265, 1.57079633])
#[pyfunction]
#[pyo3(signature = (ys, xs, *, out=None))]
pub fn atan2_certified_slice<'py>(
    ys: &Bound<'py, PyAny>,
    xs: &Bound<'py, PyAny>,
    out: Option<&Bound<'py, PyAny>>,
) -> PyResult<Array<'py>> {
    let (ys, xs) = (reals(ys, "ys")?, reals(xs, "xs")?);
    map_pairs(
        ys,
        xs,
        "ys and xs",
        out,
        rgsafemath_core::atan2_certified_slice,
    )
}

/// ``atan2_certified_slice`` on several threads, with the same bits.
///
/// The result is a float64 array with the shape of ``ys`` and ``xs``. ``out`` is an array for the
/// result, which can be ``ys`` or ``xs`` itself.
///
/// >>> xs = np.linspace(-1.0, 1.0, 100000)
/// >>> angles = rgsafemath.atan2_certified_slice_parallel(xs, xs[::-1])
/// >>> np.array_equal(angles, rgsafemath.atan2_certified_slice(xs, xs[::-1]))
/// True
#[pyfunction]
#[pyo3(signature = (ys, xs, *, out=None))]
pub fn atan2_certified_slice_parallel<'py>(
    ys: &Bound<'py, PyAny>,
    xs: &Bound<'py, PyAny>,
    out: Option<&Bound<'py, PyAny>>,
) -> PyResult<Array<'py>> {
    let (ys, xs) = (reals(ys, "ys")?, reals(xs, "xs")?);
    map_pairs(
        ys,
        xs,
        "ys and xs",
        out,
        rgsafemath_core::atan2_certified_slice_parallel,
    )
}

/// Derivative of ``erfcx`` at each element of ``xs``, given ``ys = erfcx_certified_slice(xs)``.
///
/// Between 0 and 10 two terms cancel in part, and the relative error grows to about 2e-14.
/// ``erfcx_deriv_certified_slice`` needs no ``ys`` and is accurate everywhere.
///
/// The result is a float64 array with the shape of ``xs``. ``out`` is an array for the result,
/// which can be ``xs`` or ``ys`` itself.
///
/// >>> xs = np.array([0.0, 1.0])
/// >>> rgsafemath.erfcx_deriv_slice(xs, rgsafemath.erfcx_certified_slice(xs))
/// array([-1.12837917, -0.27321201])
#[pyfunction]
#[pyo3(signature = (xs, ys, *, out=None))]
pub fn erfcx_deriv_slice<'py>(
    xs: &Bound<'py, PyAny>,
    ys: &Bound<'py, PyAny>,
    out: Option<&Bound<'py, PyAny>>,
) -> PyResult<Array<'py>> {
    let (xs, ys) = (reals(xs, "xs")?, reals(ys, "ys")?);
    map_pairs(xs, ys, "xs and ys", out, rgsafemath_core::erfcx_deriv_slice)
}

/// ``sin_certified`` and ``cos_certified`` of each element of ``xs``.
///
/// The results are two float64 arrays with the shape of ``xs``. ``out`` is a tuple of two arrays
/// for them.
///
/// >>> sines, cosines = rgsafemath.sincos_certified_slice([0.0])
/// >>> sines
/// array([0.])
/// >>> cosines
/// array([1.])
#[pyfunction]
#[pyo3(signature = (xs, *, out=None))]
pub fn sincos_certified_slice<'py>(
    xs: &Bound<'py, PyAny>,
    out: Option<(Bound<'py, PyAny>, Bound<'py, PyAny>)>,
) -> PyResult<(Array<'py>, Array<'py>)> {
    map_two(xs, out, rgsafemath_core::sincos_certified_slice)
}

/// ``sinpi_certified`` and ``cospi_certified`` of each element of ``xs``.
///
/// The results are two float64 arrays with the shape of ``xs``. ``out`` is a tuple of two arrays
/// for them.
///
/// >>> sines, cosines = rgsafemath.sincospi_certified_slice([0.0, 0.5])
/// >>> sines
/// array([0., 1.])
/// >>> cosines
/// array([1., 0.])
#[pyfunction]
#[pyo3(signature = (xs, *, out=None))]
pub fn sincospi_certified_slice<'py>(
    xs: &Bound<'py, PyAny>,
    out: Option<(Bound<'py, PyAny>, Bound<'py, PyAny>)>,
) -> PyResult<(Array<'py>, Array<'py>)> {
    map_two(xs, out, rgsafemath_core::sincospi_certified_slice)
}

/// ``sinh_certified`` and ``cosh_certified`` of each element of ``xs``.
///
/// The results are two float64 arrays with the shape of ``xs``. ``out`` is a tuple of two arrays
/// for them.
///
/// >>> sines, cosines = rgsafemath.sinhcosh_certified_slice([0.0])
/// >>> sines
/// array([0.])
/// >>> cosines
/// array([1.])
#[pyfunction]
#[pyo3(signature = (xs, *, out=None))]
pub fn sinhcosh_certified_slice<'py>(
    xs: &Bound<'py, PyAny>,
    out: Option<(Bound<'py, PyAny>, Bound<'py, PyAny>)>,
) -> PyResult<(Array<'py>, Array<'py>)> {
    map_two(xs, out, rgsafemath_core::sinhcosh_certified_slice)
}

/// Two arrays of values of `kernel` at the elements of `xs`.
fn map_two<'py>(
    xs: &Bound<'py, PyAny>,
    out: Option<(Bound<'py, PyAny>, Bound<'py, PyAny>)>,
    kernel: fn(&[f64], &mut [f64], &mut [f64]),
) -> PyResult<(Array<'py>, Array<'py>)> {
    let py = xs.py();
    let numbers = reals(xs, "xs")?;
    let xs = &numbers[..];
    let (out_first, out_second) = out.unzip();
    let shape = numbers.shape();
    let mut first = Output::place(py, out_first.as_ref(), shape, &[addresses(xs)])?;
    let taken = [addresses(xs), addresses(first.elements())];
    let mut second = Output::place(py, out_second.as_ref(), shape, &taken)?;
    let (a, b) = (first.elements(), second.elements());
    run(py, WORK.saturating_mul(xs.len()), || {
        kernel(xs, a, b);
    });
    Ok((first.finish()?, second.finish()?))
}

/// The values of `kernel` at the elements of the argument `xs`.
fn map<'py>(
    xs: &Bound<'py, PyAny>,
    out: Option<&Bound<'py, PyAny>>,
    kernel: fn(&[f64], &mut [f64]),
) -> PyResult<Array<'py>> {
    map_numbers(&reals(xs, "xs")?, out, kernel)
}

/// `map` with the kernel `single` for an array of float32, whose values have that dtype as well.
fn map_floats<'py>(
    xs: &Bound<'py, PyAny>,
    out: Option<&Bound<'py, PyAny>>,
    single: fn(&[f32], &mut [f32]),
    double: fn(&[f64], &mut [f64]),
) -> PyResult<Array<'py>> {
    match singles(xs, "xs")? {
        Ok(numbers) => map_numbers(&numbers, out, single),
        Err(array) => map(array.as_any(), out, double),
    }
}

/// The values of `kernel` at the elements `numbers` of the argument `xs`.
fn map_numbers<'py, T: Number + Send>(
    numbers: &Numbers<'py, T>,
    out: Option<&Bound<'py, PyAny>>,
    kernel: fn(&[T], &mut [T]),
) -> PyResult<Array<'py>> {
    let (py, xs) = (numbers.py(), &numbers[..]);
    let mut result = Output::place(py, out, numbers.shape(), &[addresses(xs)])?;
    let values = result.elements();
    run(py, WORK.saturating_mul(xs.len()), || kernel(xs, values));
    result.finish()
}

/// The values of `kernel` at the pairs of elements of two arrays with the given names.
fn map_pairs<'py>(
    first: Numbers<'py, f64>,
    second: Numbers<'py, f64>,
    names: &str,
    out: Option<&Bound<'py, PyAny>>,
    kernel: fn(&[f64], &[f64], &mut [f64]),
) -> PyResult<Array<'py>> {
    let py = first.py();
    let shape = first.shape();
    if shape != second.shape() {
        return Err(value_error(format!(
            "{names} must have equal shapes, got {} and {}",
            PyTuple::new(py, shape)?,
            PyTuple::new(py, second.shape())?
        )));
    }
    let (xs, ys) = (&first[..], &second[..]);
    let mut result = Output::place(py, out, shape, &[addresses(xs), addresses(ys)])?;
    let values = result.elements();
    run(py, WORK.saturating_mul(xs.len()), || kernel(xs, ys, values));
    result.finish()
}
