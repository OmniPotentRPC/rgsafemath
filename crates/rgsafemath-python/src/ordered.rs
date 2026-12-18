// MIT License
// Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>

use numpy::PyReadonlyArray1;
use pyo3::{exceptions::PyValueError, prelude::*, types::PyBytes};
use rgsafemath_core::{OrderedError, OrderedF64, OrderedOp};

fn error(err: OrderedError) -> PyErr {
    PyValueError::new_err(err.to_string())
}

/// A binary64 reduction that carries the stable logical positions of its operands.
#[pyclass(name = "OrderedF64", module = "rgsafemath")]
pub(super) struct PyOrderedF64(OrderedF64);

#[pymethods]
impl PyOrderedF64 {
    #[new]
    #[pyo3(signature = (stream, length, operation="sum"))]
    fn new(stream: u64, length: u64, operation: &str) -> PyResult<Self> {
        let op = match operation {
            "sum" => OrderedOp::Sum,
            "product" => OrderedOp::Product,
            "difference" => OrderedOp::Difference,
            _ => return Err(error(OrderedError::Invalid)),
        };
        OrderedF64::new(stream, length, op).map(Self).map_err(error)
    }

    fn push(&mut self, index: u64, value: f64) -> PyResult<()> {
        self.0.push(index, value).map_err(error)
    }

    fn push_bits(&mut self, index: u64, bits: u64) -> PyResult<()> {
        self.0.push_bits(index, bits).map_err(error)
    }

    fn push_span_bits(&mut self, start: u64, values: PyReadonlyArray1<'_, u64>) -> PyResult<()> {
        let bits = values
            .as_slice()
            .map_err(|_| PyValueError::new_err("values must be contiguous u64"))?;
        self.0.push_span_bits(start, bits).map_err(error)
    }

    fn merge(&mut self, other: &Self) -> PyResult<()> {
        self.0.merge(&other.0).map_err(error)
    }

    fn finish_bits(&self) -> PyResult<u64> {
        self.0.finish_bits().map_err(error)
    }

    fn finish(&self) -> PyResult<f64> {
        self.0.finish().map_err(error)
    }

    fn block_count(&self) -> usize {
        self.0.block_count()
    }

    fn to_wire<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyBytes>> {
        Ok(PyBytes::new(py, &self.0.to_wire().map_err(error)?))
    }

    #[staticmethod]
    fn from_wire(data: &[u8]) -> PyResult<Self> {
        OrderedF64::from_wire(data).map(Self).map_err(error)
    }
}
