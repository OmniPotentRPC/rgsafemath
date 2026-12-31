// MIT License
// Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>

//! Sums that depend on the positions of the numbers, and not on the order in which they arrive.

use std::sync::{Mutex, MutexGuard};

use numpy::{PyUntypedArray, PyUntypedArrayMethods};
use pyo3::exceptions::PyRuntimeError;
use pyo3::prelude::*;
use pyo3::sync::MutexExt;
use pyo3::types::PyBytes;
use rgsafemath_core::{OrderedError, OrderedF64 as State, OrderedOp};

use crate::arguments::{named, value_error};
use crate::arrays::{integers, run};

/// Reduction of ``length`` numbers in the order of their positions.
///
/// The numbers can arrive in any order and in several objects, which ``merge`` puts together.
/// The result always has the bits of the same tree of operations over the positions 0 to
/// ``length - 1``. ``operation`` is ``sum``, ``product`` or ``difference``. Only objects with the
/// same ``stream``, ``length`` and ``operation`` can be merged.
///
/// An object can be copied and pickled, and used from several threads.
///
/// >>> left, right = rgsafemath.OrderedF64(7, 4), rgsafemath.OrderedF64(7, 4)
/// >>> left.push(3, 1.0); right.push(1, 1.0); left.push(0, 1e16); right.push(2, -1e16)
/// >>> left.merge(right)
/// >>> left.finish() == (1e16 + 1.0) + (-1e16 + 1.0)
/// True
#[pyclass(frozen, module = "rgsafemath")]
pub struct OrderedF64(Mutex<State>);

impl OrderedF64 {
    fn state(&self, py: Python<'_>) -> PyResult<MutexGuard<'_, State>> {
        self.0.lock_py_attached(py).map_err(|_| {
            PyRuntimeError::new_err("a panic in another call has left the state undefined")
        })
    }
}

fn error(err: OrderedError) -> PyErr {
    value_error(err)
}

/// The argument `name`, an integer of 64 bits without a sign.
fn word(value: &Bound<'_, PyAny>, name: &str) -> PyResult<u64> {
    value.extract().map_err(|err| named(value.py(), name, err))
}

#[pymethods]
impl OrderedF64 {
    #[new]
    #[pyo3(signature = (stream, length, operation="sum"))]
    fn new(
        stream: &Bound<'_, PyAny>,
        length: &Bound<'_, PyAny>,
        operation: &str,
    ) -> PyResult<Self> {
        let operation = match operation {
            "sum" => OrderedOp::Sum,
            "product" => OrderedOp::Product,
            "difference" => OrderedOp::Difference,
            _ => return Err(error(OrderedError::Invalid)),
        };
        let state = State::new(word(stream, "stream")?, word(length, "length")?, operation);
        Ok(Self(Mutex::new(state.map_err(error)?)))
    }

    /// Adds the number ``value`` at the position ``index``.
    fn push(&self, index: &Bound<'_, PyAny>, value: f64) -> PyResult<()> {
        let position = word(index, "index")?;
        self.state(index.py())?.push(position, value).map_err(error)
    }

    /// Adds the number with the given bits at the position ``index``.
    fn push_bits(&self, index: &Bound<'_, PyAny>, bits: &Bound<'_, PyAny>) -> PyResult<()> {
        let (position, bits) = (word(index, "index")?, word(bits, "bits")?);
        self.state(index.py())?
            .push_bits(position, bits)
            .map_err(error)
    }

    /// Adds the numbers with the bits ``values``, a uint64 array, from the position ``start`` on.
    fn push_span_bits(&self, start: &Bound<'_, PyAny>, values: &Bound<'_, PyAny>) -> PyResult<()> {
        let (py, start) = (start.py(), word(start, "start")?);
        if let Ok(array) = values.cast::<PyUntypedArray>()
            && !array.is_c_contiguous()
        {
            return Err(value_error("values must be contiguous"));
        }
        let values = integers::<u64>(values, "values")?;
        let (bits, mut state) = (&values[..], self.state(py)?);
        let state = &mut *state;
        run(py, bits.len().saturating_mul(16), || {
            state.push_span_bits(start, bits)
        })
        .map_err(error)
    }

    /// Adds the numbers of ``other``, whose positions must be different.
    fn merge(&self, py: Python<'_>, other: &Bound<'_, Self>) -> PyResult<()> {
        // The copy lets two threads merge two objects into each other.
        let other = other.get().state(py)?.clone();
        self.state(py)?.merge(&other).map_err(error)
    }

    /// Bits of the result, for which every position needs a number.
    fn finish_bits(&self, py: Python<'_>) -> PyResult<u64> {
        self.state(py)?.finish_bits().map_err(error)
    }

    /// The result, for which every position needs a number.
    fn finish(&self, py: Python<'_>) -> PyResult<f64> {
        self.state(py)?.finish().map_err(error)
    }

    /// Number of partial results that the object stores.
    fn block_count(&self, py: Python<'_>) -> PyResult<usize> {
        Ok(self.state(py)?.block_count())
    }

    /// The object as bytes, the same on every machine.
    fn to_wire<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyBytes>> {
        let bytes = self.state(py)?.to_wire().map_err(error)?;
        Ok(PyBytes::new(py, &bytes))
    }

    /// The object that ``to_wire`` has turned into ``data``.
    #[staticmethod]
    fn from_wire(data: &[u8]) -> PyResult<Self> {
        Ok(Self(Mutex::new(State::from_wire(data).map_err(error)?)))
    }

    fn __reduce__<'py>(
        slf: &Bound<'py, Self>,
    ) -> PyResult<(Bound<'py, PyAny>, (Bound<'py, PyBytes>,))> {
        let from_wire = slf.get_type().getattr("from_wire")?;
        Ok((from_wire, (slf.get().to_wire(slf.py())?,)))
    }
}
