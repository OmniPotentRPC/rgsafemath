// MIT License
// Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>

//! Tensors of other packages, which lend their memory through the protocol DLPack.
//!
//! The structures are those of the header `dlpack.h`, version 1.

use std::borrow::Cow;
use std::collections::TryReserveError;
use std::ffi::{CStr, c_void};
use std::{ptr, slice};

use pyo3::exceptions::{PyAttributeError, PyMemoryError, PyTypeError};
use pyo3::prelude::*;
use pyo3::types::{IntoPyDict, PyCapsule};
use rgsafemath_core::{ReproAcc, Sum2, bf16_to_f64, f16_to_f64};

use crate::arguments::value_error;
use crate::arrays::run;

/// Compensated sum of the elements of ``tensor``, read in place.
///
/// ``tensor`` is an array or a tensor of any package with the method ``__dlpack__``, for example
/// NumPy, PyTorch or JAX. It is in the memory of the CPU. Its dtype is float64, float32, float16
/// or bfloat16. A tensor with gaps or in another order than C is copied first, without a look
/// into the gaps. The sum has the bits of ``sum2``.
///
/// >>> rgsafemath.dlpack_sum2(np.array([1e16, 1.0, -1e16]))
/// 1.0
/// >>> rgsafemath.dlpack_sum2(np.array([1.0, np.nan, 2.0, np.nan])[::2])
/// 3.0
#[pyfunction]
pub fn dlpack_sum2(tensor: &Bound<'_, PyAny>) -> PyResult<f64> {
    reduce(tensor, |elements| match elements {
        Elements::F64(xs) => rgsafemath_core::sum2(&xs),
        Elements::F32(xs) => {
            let mut sum = Sum2::new();
            for &x in xs.iter() {
                sum.add(f64::from(x));
            }
            sum.value()
        }
        Elements::F16(xs) => rgsafemath_core::sum_f16_certified(&xs),
        Elements::Bf16(xs) => rgsafemath_core::sum_bf16_certified(&xs),
    })
}

/// Exact sum of the elements of ``tensor``, read in place and rounded once.
///
/// ``tensor`` is that of ``dlpack_sum2``. The sum has the bits of ``repro_sum``.
///
/// >>> rgsafemath.dlpack_repro_sum(np.array([1e16, 1.0, -1e16]))
/// 1.0
#[pyfunction]
pub fn dlpack_repro_sum(tensor: &Bound<'_, PyAny>) -> PyResult<f64> {
    reduce(tensor, |elements| match elements {
        Elements::F64(xs) => rgsafemath_core::repro_sum(&xs),
        Elements::F32(xs) => {
            let mut sum = ReproAcc::new();
            for &x in xs.iter() {
                sum.add(f64::from(x));
            }
            sum.finalize()
        }
        Elements::F16(xs) => rgsafemath_core::repro_sum_f16(&xs),
        Elements::Bf16(xs) => rgsafemath_core::repro_sum_bf16(&xs),
    })
}

/// Compensated dot product of two tensors of the same dtype, read in place.
///
/// ``x`` and ``y`` are like the tensor of ``dlpack_sum2``. The result has the bits of ``dot2``.
///
/// >>> x, y = np.array([1e10, 1.0, 1e10]), np.array([1e10, 1.0, -1e10])
/// >>> rgsafemath.dlpack_dot2(x, y)
/// 1.0
#[pyfunction]
pub fn dlpack_dot2(x: &Bound<'_, PyAny>, y: &Bound<'_, PyAny>) -> PyResult<f64> {
    reduce_pairs(x, y, |pair| match pair {
        Pair::F64(xs, ys) => rgsafemath_core::dot2(xs, ys),
        Pair::F32(xs, ys) => {
            let mut sum = Sum2::new();
            for (&x, &y) in xs.iter().zip(ys) {
                sum.add_prod(f64::from(x), f64::from(y));
            }
            sum.value()
        }
        Pair::F16(xs, ys) => rgsafemath_core::dot_f16_certified(xs, ys),
        Pair::Bf16(xs, ys) => rgsafemath_core::dot_bf16_certified(xs, ys),
    })
}

/// Exact dot product of two tensors of the same dtype, read in place and rounded once.
///
/// ``x`` and ``y`` are like the tensor of ``dlpack_sum2``. The result has the bits of
/// ``repro_dot``.
///
/// >>> x, y = np.array([1e200, 1.0, 1e200]), np.array([1e200, 1.0, -1e200])
/// >>> rgsafemath.dlpack_repro_dot(x, y)
/// 1.0
#[pyfunction]
pub fn dlpack_repro_dot(x: &Bound<'_, PyAny>, y: &Bound<'_, PyAny>) -> PyResult<f64> {
    fn exact<T: Copy>(xs: &[T], ys: &[T], value: impl Fn(T) -> f64) -> f64 {
        let mut sum = ReproAcc::new();
        for (&x, &y) in xs.iter().zip(ys) {
            sum.add_prod(value(x), value(y));
        }
        sum.finalize()
    }
    reduce_pairs(x, y, |pair| match pair {
        Pair::F64(xs, ys) => rgsafemath_core::repro_dot(xs, ys),
        Pair::F32(xs, ys) => exact(xs, ys, f64::from),
        Pair::F16(xs, ys) => exact(xs, ys, f16_to_f64),
        Pair::Bf16(xs, ys) => exact(xs, ys, bf16_to_f64),
    })
}

fn reduce(tensor: &Bound<'_, PyAny>, kernel: fn(Elements<'_>) -> f64) -> PyResult<f64> {
    let loan = Loan::of(tensor, "tensor")?;
    let (elements, count) = loan.elements("tensor")?;
    let work = count.saturating_mul(2);
    Ok(run(tensor.py(), work, || kernel(elements)))
}

fn reduce_pairs(
    x: &Bound<'_, PyAny>,
    y: &Bound<'_, PyAny>,
    kernel: fn(Pair<'_>) -> f64,
) -> PyResult<f64> {
    let (loan_x, loan_y) = (Loan::of(x, "x")?, Loan::of(y, "y")?);
    let ((xs, count), (ys, count_y)) = (loan_x.elements("x")?, loan_y.elements("y")?);
    if count != count_y {
        return Err(value_error(format!(
            "x and y must have the same number of elements, got {count} and {count_y}"
        )));
    }
    let pair = match (&xs, &ys) {
        (Elements::F64(xs), Elements::F64(ys)) => Pair::F64(xs, ys),
        (Elements::F32(xs), Elements::F32(ys)) => Pair::F32(xs, ys),
        (Elements::F16(xs), Elements::F16(ys)) => Pair::F16(xs, ys),
        (Elements::Bf16(xs), Elements::Bf16(ys)) => Pair::Bf16(xs, ys),
        _ => return Err(value_error("x and y must have the same dtype")),
    };
    let work = count.saturating_mul(4);
    Ok(run(x.py(), work, || kernel(pair)))
}

/// The elements of a tensor in C order. Those with 16 bits are given by their bits.
enum Elements<'a> {
    F64(Cow<'a, [f64]>),
    F32(Cow<'a, [f32]>),
    F16(Cow<'a, [u16]>),
    Bf16(Cow<'a, [u16]>),
}

/// The elements of two tensors of the same type and length.
enum Pair<'a> {
    F64(&'a [f64], &'a [f64]),
    F32(&'a [f32], &'a [f32]),
    F16(&'a [u16], &'a [u16]),
    Bf16(&'a [u16], &'a [u16]),
}

#[repr(C)]
struct DLTensor {
    data: *mut c_void,
    device_type: i32,
    device_id: i32,
    ndim: i32,
    dtype: DLDataType,
    shape: *const i64,
    strides: *const i64,
    byte_offset: u64,
}

#[repr(C)]
struct DLDataType {
    code: u8,
    bits: u8,
    lanes: u16,
}

#[repr(C)]
struct DLManagedTensor {
    tensor: DLTensor,
    manager_ctx: *mut c_void,
    deleter: Option<unsafe extern "C" fn(*mut Self)>,
}

#[repr(C)]
struct DLManagedTensorVersioned {
    major: u32,
    minor: u32,
    manager_ctx: *mut c_void,
    deleter: Option<unsafe extern "C" fn(*mut Self)>,
    flags: u64,
    tensor: DLTensor,
}

/// The number of the CPU among the types of devices.
const CPU: i32 = 1;

/// A tensor that its owner gets back when this is dropped.
enum Loan {
    Plain(*mut DLManagedTensor),
    Versioned(*mut DLManagedTensorVersioned),
}

impl Drop for Loan {
    fn drop(&mut self) {
        // SAFETY: `of` has renamed the capsule, and so nothing else calls the deleter.
        unsafe {
            match *self {
                Self::Plain(tensor) => {
                    if let Some(delete) = (*tensor).deleter {
                        delete(tensor);
                    }
                }
                Self::Versioned(tensor) => {
                    if let Some(delete) = (*tensor).deleter {
                        delete(tensor);
                    }
                }
            }
        }
    }
}

impl Loan {
    /// Asks `owner`, the argument `name`, for its tensor.
    fn of(owner: &Bound<'_, PyAny>, name: &str) -> PyResult<Self> {
        let py = owner.py();
        let export = owner.getattr("__dlpack__").map_err(|err| {
            if err.is_instance_of::<PyAttributeError>(py) {
                value_error(format!("{name} has no method __dlpack__"))
            } else {
                err
            }
        })?;
        let newest = [("max_version", (1, 0))].into_py_dict(py)?;
        let capsule = match export.call((), Some(&newest)) {
            // An older package does not know the argument.
            Err(err) if err.is_instance_of::<PyTypeError>(py) => export.call0(),
            capsule => capsule,
        }?;
        if let Ok(capsule) = capsule.cast::<PyCapsule>() {
            let (new, used) = (c"dltensor_versioned", c"used_dltensor_versioned");
            if let Some(tensor) = take(capsule, new, used)? {
                return Ok(Self::Versioned(tensor));
            }
            if let Some(tensor) = take(capsule, c"dltensor", c"used_dltensor")? {
                return Ok(Self::Plain(tensor));
            }
        }
        Err(value_error(format!(
            "{name}.__dlpack__() returns no tensor"
        )))
    }

    /// The elements of the tensor, the argument `name`, and their number.
    fn elements(&self, name: &str) -> PyResult<(Elements<'_>, usize)> {
        // SAFETY: the owner keeps the structure until its deleter runs.
        let tensor = unsafe {
            match *self {
                Self::Plain(tensor) => &(*tensor).tensor,
                Self::Versioned(tensor) => {
                    if (*tensor).major > 1 {
                        return Err(value_error(format!(
                            "{name} uses the version {} of DLPack",
                            (*tensor).major
                        )));
                    }
                    &(*tensor).tensor
                }
            }
        };
        if tensor.device_type != CPU {
            return Err(value_error(format!(
                "{name} must be in the memory of the CPU"
            )));
        }
        let DLDataType { code, bits, lanes } = tensor.dtype;
        let refused = |reason| value_error(format!("{name} {reason}"));
        let count = tensor.count().map_err(refused)?;
        let gaps = tensor.gaps(count).map_err(refused)?;
        let elements = match (code, bits, lanes) {
            (2, 64, 1) => tensor.values(count, gaps, name).map(Elements::F64),
            (2, 32, 1) => tensor.values(count, gaps, name).map(Elements::F32),
            (2, 16, 1) => tensor.values(count, gaps, name).map(Elements::F16),
            (4, 16, 1) => tensor.values(count, gaps, name).map(Elements::Bf16),
            _ => {
                return Err(value_error(format!(
                    "{name} must have the dtype float64, float32, float16 or bfloat16"
                )));
            }
        };
        Ok((elements?, count))
    }
}

/// The structure in a capsule with the given name, which then gets the name for a used one.
fn take<T>(
    capsule: &Bound<'_, PyCapsule>,
    name: &CStr,
    used: &'static CStr,
) -> PyResult<Option<*mut T>> {
    let Ok(tensor) = capsule.pointer_checked(Some(name)) else {
        return Ok(None);
    };
    // SAFETY: the capsule is alive, and the new name lives as long as the program.
    if unsafe { pyo3::ffi::PyCapsule_SetName(capsule.as_ptr(), used.as_ptr()) } != 0 {
        return Err(PyErr::fetch(capsule.py()));
    }
    Ok(Some(tensor.as_ptr().cast()))
}

impl DLTensor {
    /// The number of elements, or what is wrong with the shape.
    fn count(&self) -> Result<usize, &'static str> {
        let axes = usize::try_from(self.ndim).map_err(|_| "has a negative number of axes")?;
        if axes == 0 {
            return Ok(1);
        }
        if self.shape.is_null() {
            return Err("has no shape");
        }
        // SAFETY: the owner stores one number for each axis.
        let shape = unsafe { slice::from_raw_parts(self.shape, axes) };
        let count = shape.iter().try_fold(1_usize, |count, &length| {
            count.checked_mul(usize::try_from(length).ok()?)
        });
        let count = count
            .filter(|&count| count <= isize::MAX as usize / size_of::<f64>())
            .ok_or("has a shape that is negative or too large")?;
        Ok(count)
    }

    /// The length and the stride of each axis if the `count` elements are not in C order without
    /// gaps, or what is wrong with the strides.
    fn gaps(&self, count: usize) -> Result<Option<Axes<'_>>, &'static str> {
        let axes = self.ndim as usize;
        if self.strides.is_null() || count == 0 || axes == 0 {
            return Ok(None);
        }
        // SAFETY: the owner stores a length and a stride for each axis.
        let (shape, strides) = unsafe {
            (
                slice::from_raw_parts(self.shape, axes),
                slice::from_raw_parts(self.strides, axes),
            )
        };
        let mut step = 1;
        let mut dense = true;
        // The largest distance in either direction from the first element.
        let mut reach = 0_i64;
        for (&length, &stride) in shape.iter().zip(strides).rev() {
            if length != 1 {
                dense &= stride == step;
                reach = stride
                    .checked_abs()
                    .and_then(|stride| stride.checked_mul(length - 1)?.checked_add(reach))
                    .filter(|&reach| reach <= isize::MAX as i64 / size_of::<f64>() as i64)
                    .ok_or("has strides that are too large")?;
            }
            step *= length;
        }
        Ok((!dense).then_some(Axes { shape, strides }))
    }

    /// The `count` elements of the argument `name`, whose addresses must be aligned.
    fn values<T: Copy>(
        &self,
        count: usize,
        gaps: Option<Axes<'_>>,
        name: &str,
    ) -> PyResult<Cow<'_, [T]>> {
        if count == 0 {
            return Ok(Cow::Borrowed(&[]));
        }
        let first = self
            .data
            .wrapping_byte_add(self.byte_offset as usize)
            .cast::<T>();
        if first.is_null() || !first.is_aligned() {
            return Err(value_error(format!(
                "the elements of {name} are not aligned"
            )));
        }
        // SAFETY: the owner has `count` elements at these places, and nothing changes them during
        // the call.
        unsafe {
            match gaps {
                None => Ok(Cow::Borrowed(&*ptr::slice_from_raw_parts(first, count))),
                Some(axes) => match axes.gather(first, count) {
                    Ok(values) => Ok(Cow::Owned(values)),
                    Err(_) => Err(PyMemoryError::new_err(format!(
                        "no memory for a copy of {name}"
                    ))),
                },
            }
        }
    }
}

/// The lengths of the axes of a tensor and the distances between its elements.
#[derive(Clone, Copy)]
struct Axes<'a> {
    shape: &'a [i64],
    strides: &'a [i64],
}

impl Axes<'_> {
    /// Copies the `count` elements in C order.
    ///
    /// # Safety
    ///
    /// The tensor has at least one element, and `first` is the address of that with the index zero.
    unsafe fn gather<T: Copy>(
        self,
        first: *const T,
        count: usize,
    ) -> Result<Vec<T>, TryReserveError> {
        let mut values = Vec::new();
        values.try_reserve_exact(count)?;
        let last = self.shape.len() - 1;
        let (length, stride) = (self.shape[last], self.strides[last]);
        let mut index = vec![0; last];
        let mut row = 0;
        while values.len() < count {
            values.extend((0..length).map(|column| {
                // SAFETY: `row + column * stride` is the place of an element.
                unsafe { *first.offset((row + column * stride) as isize) }
            }));
            for axis in (0..last).rev() {
                index[axis] += 1;
                // An axis of length one can have any stride.
                row = row.wrapping_add(self.strides[axis]);
                if index[axis] < self.shape[axis] {
                    break;
                }
                row = row.wrapping_sub(self.strides[axis].wrapping_mul(self.shape[axis]));
                index[axis] = 0;
            }
        }
        Ok(values)
    }
}
