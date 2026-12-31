// MIT License
// Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>

//! Checks of arguments, and errors that name the argument.

use std::fmt::Display;

use pyo3::exceptions::{PyOverflowError, PyTypeError, PyValueError};
use pyo3::prelude::*;

/// The argument `name` as a count of the type `T`.
pub fn count<T: TryFrom<i64>>(value: i64, name: &str) -> PyResult<T> {
    T::try_from(value).map_err(|_| value_error(format!("{name} is out of range, got {value}")))
}

/// The argument `name`, which must be finite and not negative.
pub fn nonnegative(value: f64, name: &str) -> PyResult<f64> {
    if value.is_finite() && value >= 0.0 {
        return Ok(value);
    }
    Err(value_error(format!(
        "{name} must be finite and not negative, got {value}"
    )))
}

/// The value that the text `given` for the argument `name` selects.
pub fn choice<T: Copy>(given: &str, name: &str, choices: &[(&str, T)]) -> PyResult<T> {
    if let Some(&(_, value)) = choices.iter().find(|(text, _)| *text == given) {
        return Ok(value);
    }
    let texts: Vec<&str> = choices.iter().map(|(text, _)| *text).collect();
    Err(value_error(format!(
        "{name} must be one of {}, got {given:?}",
        texts.join(", ")
    )))
}

/// The error `err` of a computation. It names the first of `inputs` that is not finite.
pub fn refused(err: impl Display, inputs: &[(&str, &[f64])]) -> PyErr {
    let finite = |numbers: &[f64]| numbers.iter().all(|x| x.is_finite());
    match inputs.iter().find(|(_, numbers)| !finite(numbers)) {
        Some((name, _)) => value_error(format!("{err}: {name} has a NaN or an infinity")),
        None => value_error(err),
    }
}

/// The error `err` about the argument `name`, with that name in its message.
pub fn named(py: Python<'_>, name: &str, err: PyErr) -> PyErr {
    let class = err.get_type(py);
    if ![
        py.get_type::<PyTypeError>(),
        py.get_type::<PyValueError>(),
        py.get_type::<PyOverflowError>(),
    ]
    .iter()
    .any(|known| class.is(known))
    {
        return err;
    }
    let named = PyErr::from_type(class, format!("argument '{name}': {}", err.value(py)));
    named.set_cause(py, err.cause(py));
    named
}

pub fn value_error(message: impl Display) -> PyErr {
    PyValueError::new_err(message.to_string())
}

pub fn type_error(message: impl Display) -> PyErr {
    PyTypeError::new_err(message.to_string())
}

/// Extracts `value` as `T`, naming `name` in any conversion error.
pub fn extract_named<'py, T: FromPyObjectOwned<'py>>(
    value: &Bound<'py, PyAny>,
    name: &str,
) -> PyResult<T> {
    value
        .extract::<T>()
        .map_err(Into::<PyErr>::into)
        .map_err(|err| named(value.py(), name, err))
}

macro_rules! arg_extractors {
    ($($fn_name:ident($param:literal) -> $ty:ty;)*) => {$(
        pub fn $fn_name(value: &Bound<'_, PyAny>) -> PyResult<$ty> {
            extract_named(value, $param)
        }
    )*};
}

arg_extractors! {
    arg_i64_k("k") -> i64;
    arg_i64_block_size("block_size") -> i64;
    arg_i64_max_iters("max_iters") -> i64;
    arg_i64_max_rounds("max_rounds") -> i64;
    arg_i64_max_select("max_select") -> i64;
    arg_i64_threads("threads") -> i64;
    arg_i64_accumulate("accumulate") -> i64;
    arg_f64_tol("tol") -> f64;
    arg_f64_tau_mu("tau_mu") -> f64;
    arg_f64_tau_var("tau_var") -> f64;
    arg_f64_beta("beta") -> f64;
}
