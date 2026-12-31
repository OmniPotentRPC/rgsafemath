// MIT License
// Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>

//! Tensors of other packages, which lend their memory through the protocol DLPack.
//!
//! The structures are those of the header `dlpack.h`, version 1.

use std::borrow::Cow;
use std::collections::TryReserveError;
use std::ffi::{CStr, c_void};
use std::marker::PhantomData;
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
/// NumPy, PyTorch or JAX. It is in the memory of the CPU, with contiguous or strided layout. Its
/// dtype is float64, float32, float16 or bfloat16. A tensor with a strided layout is copied first.
/// The sum has the bits of ``sum2``.
///
/// >>> rgsafemath.dlpack_sum2(np.array([1e16, 1.0, -1e16]))
/// 1.0
#[pyfunction]
pub fn dlpack_sum2(tensor: &Bound<'_, PyAny>) -> PyResult<f64> {
    reduce(tensor, false)
}

/// Exact sum of the elements of ``tensor``, read in place and rounded once.
///
/// ``tensor`` is that of ``dlpack_sum2``. The sum has the bits of ``repro_sum``.
///
/// >>> rgsafemath.dlpack_repro_sum(np.array([1e16, 1.0, -1e16]))
/// 1.0
#[pyfunction]
pub fn dlpack_repro_sum(tensor: &Bound<'_, PyAny>) -> PyResult<f64> {
    reduce(tensor, true)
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
    reduce_pairs(x, y, false)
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
    reduce_pairs(x, y, true)
}

fn reduce(tensor: &Bound<'_, PyAny>, repro: bool) -> PyResult<f64> {
    let loan = Loan::of(tensor, "tensor")?;
    let view = loan.view("tensor")?;
    let work = view.count().saturating_mul(2);
    run(tensor.py(), work, move || reduce_view(&view, repro)).map_err(no_memory)
}

fn reduce_pairs(x: &Bound<'_, PyAny>, y: &Bound<'_, PyAny>, repro: bool) -> PyResult<f64> {
    let (loan_x, loan_y) = (Loan::of(x, "x")?, Loan::of(y, "y")?);
    let (vx, vy) = (loan_x.view("x")?, loan_y.view("y")?);
    if vx.count() != vy.count() {
        return Err(value_error(format!(
            "x and y must have the same number of elements, got {} and {}",
            vx.count(),
            vy.count()
        )));
    }
    if vx.dtype() != vy.dtype() {
        return Err(value_error("x and y must have the same dtype"));
    }
    let work = vx.count().saturating_mul(4);
    run(x.py(), work, move || reduce_view_pair(&vx, &vy, repro)).map_err(no_memory)
}

fn no_memory(_: TryReserveError) -> PyErr {
    PyMemoryError::new_err("no memory for a copy of a strided tensor")
}

#[derive(Clone, Copy, Eq, PartialEq)]
enum DType {
    F64,
    F32,
    F16,
    Bf16,
}

impl DType {
    const fn elem_size(self) -> usize {
        match self {
            Self::F64 => 8,
            Self::F32 => 4,
            Self::F16 | Self::Bf16 => 2,
        }
    }
}

/// The elements of a contiguous tensor. Those with 16 bits are given by their bits.
enum Elements<'a> {
    F64(&'a [f64]),
    F32(&'a [f32]),
    F16(&'a [u16]),
    Bf16(&'a [u16]),
}

/// A validated strided view whose backing storage stays alive for `'a`.
struct Strided<'a> {
    base: *const u8,
    dtype: DType,
    shape: Vec<usize>,
    strides: Vec<isize>,
    count: usize,
    _lifetime: PhantomData<&'a u8>,
}

// SAFETY: `Strided` only performs read-only access into memory borrowed from `Loan` for `'a`, and
// `run` completes synchronously before `Loan` drops.
unsafe impl Send for Strided<'_> {}
// SAFETY: `Strided` exposes only immutable read-only access through `base` for `'a`, so sharing
// `&Strided<'a>` across threads while `Loan` is alive cannot race.
unsafe impl Sync for Strided<'_> {}

impl Strided<'_> {
    /// Copies the elements in C order, one row of the last axis at a time.
    fn gather<T: Copy>(&self) -> Result<Vec<T>, TryReserveError> {
        let mut values = Vec::new();
        values.try_reserve_exact(self.count)?;
        let first = self.base.cast::<T>();
        let last = self.shape.len() - 1;
        let (length, stride) = (self.shape[last] as isize, self.strides[last]);
        let mut index = vec![0; last];
        let mut row = 0_isize;
        while values.len() < self.count {
            values.extend((0..length).map(|column| {
                // SAFETY: `inspect` verified alignment and bounds of every logical element.
                unsafe { first.wrapping_offset(row + column * stride).read() }
            }));
            for axis in (0..last).rev() {
                index[axis] += 1;
                // An axis of length one can have any stride.
                row = row.wrapping_add(self.strides[axis]);
                if index[axis] < self.shape[axis] {
                    break;
                }
                row = row.wrapping_sub(self.strides[axis].wrapping_mul(self.shape[axis] as isize));
                index[axis] = 0;
            }
        }
        Ok(values)
    }
}

enum View<'a> {
    Contiguous(Elements<'a>),
    Strided(Strided<'a>),
}

impl<'a> View<'a> {
    fn count(&self) -> usize {
        match self {
            Self::Contiguous(Elements::F64(xs)) => xs.len(),
            Self::Contiguous(Elements::F32(xs)) => xs.len(),
            Self::Contiguous(Elements::F16(xs) | Elements::Bf16(xs)) => xs.len(),
            Self::Strided(s) => s.count,
        }
    }

    fn dtype(&self) -> DType {
        match self {
            Self::Contiguous(Elements::F64(_)) => DType::F64,
            Self::Contiguous(Elements::F32(_)) => DType::F32,
            Self::Contiguous(Elements::F16(_)) => DType::F16,
            Self::Contiguous(Elements::Bf16(_)) => DType::Bf16,
            Self::Strided(s) => s.dtype,
        }
    }

    fn as_f64_slice(&self) -> Result<Cow<'a, [f64]>, TryReserveError> {
        Ok(match self {
            Self::Contiguous(Elements::F64(xs)) => Cow::Borrowed(xs),
            Self::Strided(s) => Cow::Owned(s.gather()?),
            _ => unreachable!("dtype already matched"),
        })
    }

    fn as_f32_slice(&self) -> Result<Cow<'a, [f32]>, TryReserveError> {
        Ok(match self {
            Self::Contiguous(Elements::F32(xs)) => Cow::Borrowed(xs),
            Self::Strided(s) => Cow::Owned(s.gather()?),
            _ => unreachable!("dtype already matched"),
        })
    }

    fn as_u16_slice(&self) -> Result<Cow<'a, [u16]>, TryReserveError> {
        Ok(match self {
            Self::Contiguous(Elements::F16(xs) | Elements::Bf16(xs)) => Cow::Borrowed(xs),
            Self::Strided(s) => Cow::Owned(s.gather()?),
            _ => unreachable!("dtype already matched"),
        })
    }
}

fn reduce_view(view: &View<'_>, repro: bool) -> Result<f64, TryReserveError> {
    if view.count() == 0 {
        return Ok(0.0);
    }
    Ok(match (view.dtype(), repro) {
        (DType::F64, false) => rgsafemath_core::sum2(&view.as_f64_slice()?),
        (DType::F64, true) => rgsafemath_core::repro_sum(&view.as_f64_slice()?),
        (DType::F16, false) => rgsafemath_core::sum_f16_certified(&view.as_u16_slice()?),
        (DType::F16, true) => rgsafemath_core::repro_sum_f16(&view.as_u16_slice()?),
        (DType::Bf16, false) => rgsafemath_core::sum_bf16_certified(&view.as_u16_slice()?),
        (DType::Bf16, true) => rgsafemath_core::repro_sum_bf16(&view.as_u16_slice()?),
        (DType::F32, false) => sum2_f32(&view.as_f32_slice()?),
        (DType::F32, true) => {
            let mut sum = ReproAcc::new();
            for &x in view.as_f32_slice()?.iter() {
                sum.add(f64::from(x));
            }
            sum.finalize()
        }
    })
}

fn reduce_view_pair(x: &View<'_>, y: &View<'_>, repro: bool) -> Result<f64, TryReserveError> {
    fn exact<T: Copy>(xs: &[T], ys: &[T], value: impl Fn(T) -> f64) -> f64 {
        let mut sum = ReproAcc::new();
        for (&x, &y) in xs.iter().zip(ys) {
            sum.add_prod(value(x), value(y));
        }
        sum.finalize()
    }
    if x.count() == 0 {
        return Ok(0.0);
    }
    Ok(match (x.dtype(), repro) {
        (DType::F64, false) => rgsafemath_core::dot2(&x.as_f64_slice()?, &y.as_f64_slice()?),
        (DType::F64, true) => rgsafemath_core::repro_dot(&x.as_f64_slice()?, &y.as_f64_slice()?),
        (DType::F16, false) => {
            rgsafemath_core::dot_f16_certified(&x.as_u16_slice()?, &y.as_u16_slice()?)
        }
        (DType::Bf16, false) => {
            rgsafemath_core::dot_bf16_certified(&x.as_u16_slice()?, &y.as_u16_slice()?)
        }
        (DType::F32, false) => dot2_f32(&x.as_f32_slice()?, &y.as_f32_slice()?),
        (DType::F32, true) => exact(&x.as_f32_slice()?, &y.as_f32_slice()?, f64::from),
        (DType::F16, true) => exact(&x.as_u16_slice()?, &y.as_u16_slice()?, f16_to_f64),
        (DType::Bf16, true) => exact(&x.as_u16_slice()?, &y.as_u16_slice()?, bf16_to_f64),
    })
}

// As part of `reduce_view`, Rust 1.89 makes the address of each element wait for the comparison
// that ends the loop, and that chain takes longer than the one of the sum.
#[inline(never)]
fn sum2_f32(xs: &[f32]) -> f64 {
    let mut sum = Sum2::new();
    for &x in xs {
        sum.add(f64::from(x));
    }
    sum.value()
}

fn dot2_f32(xs: &[f32], ys: &[f32]) -> f64 {
    #[inline(always)]
    fn sum(xs: &[f32], ys: &[f32]) -> f64 {
        let mut sum = Sum2::new();
        for (&x, &y) in xs.iter().zip(ys) {
            sum.add_prod(f64::from(x), f64::from(y));
        }
        sum.value()
    }
    // Without the feature each product calls a function for its `fma` instruction, and the sum
    // goes through the stack.
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "fma")]
    fn sum_fma(xs: &[f32], ys: &[f32]) -> f64 {
        sum(xs, ys)
    }
    #[cfg(target_arch = "x86_64")]
    if std::is_x86_feature_detected!("fma") {
        // SAFETY: the CPU has the instructions.
        return unsafe { sum_fma(xs, ys) };
    }
    sum(xs, ys)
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

    /// Validated view of the tensor elements for argument `name`.
    fn view(&self, name: &str) -> PyResult<View<'_>> {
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
        let dtype = match (code, bits, lanes) {
            (2, 64, 1) => DType::F64,
            (2, 32, 1) => DType::F32,
            (2, 16, 1) => DType::F16,
            (4, 16, 1) => DType::Bf16,
            _ => {
                return Err(value_error(format!(
                    "{name} must have the dtype float64, float32, float16 or bfloat16"
                )));
            }
        };
        tensor.inspect(dtype, name)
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

fn address_holds(base: usize, elem_off: i64, elem: usize) -> bool {
    let Some(bytes) = elem_off.checked_mul(elem as i64) else {
        return false;
    };
    let start = if bytes >= 0 {
        let Some(start) = base.checked_add(bytes as usize) else {
            return false;
        };
        start
    } else {
        let abs = bytes.unsigned_abs() as usize;
        if base < abs {
            return false;
        }
        base - abs
    };
    start.checked_add(elem).is_some()
}

impl DLTensor {
    fn inspect(&self, dtype: DType, name: &str) -> PyResult<View<'_>> {
        let axes = usize::try_from(self.ndim)
            .map_err(|_| value_error(format!("{name} has a negative number of axes")))?;
        let elem = dtype.elem_size();
        let (count, shape_vec, strides_vec, contiguous) = if axes == 0 {
            (1usize, Vec::new(), Vec::new(), true)
        } else {
            if self.shape.is_null() {
                return Err(value_error(format!("{name} has no shape")));
            }
            // SAFETY: the owner stores one number for each axis.
            let shape_raw = unsafe { slice::from_raw_parts(self.shape, axes) };
            let mut count = 1usize;
            let mut shape_vec = Vec::with_capacity(axes);
            for &length in shape_raw {
                let dim = usize::try_from(length).map_err(|_| {
                    value_error(format!("{name} has a shape that is negative or too large"))
                })?;
                count = count.checked_mul(dim).ok_or_else(|| {
                    value_error(format!("{name} has a shape that is negative or too large"))
                })?;
                shape_vec.push(dim);
            }
            if count > isize::MAX as usize / size_of::<f64>() {
                return Err(value_error(format!(
                    "{name} has a shape that is negative or too large"
                )));
            }
            if self.strides.is_null() || count == 0 {
                (count, shape_vec, Vec::new(), true)
            } else {
                // SAFETY: the owner stores one stride for each axis.
                let strides_raw = unsafe { slice::from_raw_parts(self.strides, axes) };
                let mut step: i64 = 1;
                let mut contiguous = true;
                for (&dim, &stride) in shape_vec.iter().zip(strides_raw).rev() {
                    if dim != 1 && stride != step {
                        contiguous = false;
                    }
                    step = step.checked_mul(dim as i64).ok_or_else(|| {
                        value_error(format!("{name} has a shape that is negative or too large"))
                    })?;
                }
                if contiguous {
                    (count, shape_vec, Vec::new(), true)
                } else {
                    let mut low = 0i64;
                    let mut high = 0i64;
                    let mut strides_vec = Vec::with_capacity(axes);
                    for (&dim, &stride) in shape_vec.iter().zip(strides_raw) {
                        let s_isize = isize::try_from(stride).map_err(|_| {
                            value_error(format!("{name} has a stride span overflow"))
                        })?;
                        strides_vec.push(s_isize);
                        if dim <= 1 {
                            continue;
                        }
                        let span = ((dim - 1) as i64).checked_mul(stride).ok_or_else(|| {
                            value_error(format!("{name} has a stride span overflow"))
                        })?;
                        if span >= 0 {
                            high = high.checked_add(span).ok_or_else(|| {
                                value_error(format!("{name} has a stride span overflow"))
                            })?;
                        } else {
                            low = low.checked_add(span).ok_or_else(|| {
                                value_error(format!("{name} has a stride span overflow"))
                            })?;
                        }
                    }
                    if isize::try_from(low).is_err()
                        || isize::try_from(high).is_err()
                        || low.checked_mul(elem as i64).is_none()
                        || high.checked_mul(elem as i64).is_none()
                    {
                        return Err(value_error(format!("{name} has a stride span overflow")));
                    }
                    (count, shape_vec, strides_vec, false)
                }
            }
        };

        if count == 0 {
            let empty = match dtype {
                DType::F64 => Elements::F64(&[]),
                DType::F32 => Elements::F32(&[]),
                DType::F16 => Elements::F16(&[]),
                DType::Bf16 => Elements::Bf16(&[]),
            };
            return Ok(View::Contiguous(empty));
        }

        if self.data.is_null() {
            return Err(value_error(format!(
                "the elements of {name} are not aligned"
            )));
        }
        let offset = usize::try_from(self.byte_offset)
            .map_err(|_| value_error(format!("{name} has a stride span overflow")))?;
        let base_addr = (self.data as usize)
            .checked_add(offset)
            .ok_or_else(|| value_error(format!("{name} has a stride span overflow")))?;
        if (base_addr & (elem - 1)) != 0 {
            return Err(value_error(format!(
                "the elements of {name} are not aligned"
            )));
        }
        let base = self.data.cast::<u8>().wrapping_add(offset);

        if contiguous {
            let nbytes = count.checked_mul(elem).ok_or_else(|| {
                value_error(format!("{name} has a shape that is negative or too large"))
            })?;
            if base_addr.checked_add(nbytes).is_none() {
                return Err(value_error(format!("{name} has a stride span overflow")));
            }
            // SAFETY: `count` contiguous elements are aligned and live for the duration of `Loan`.
            let elements = unsafe {
                match dtype {
                    DType::F64 => {
                        Elements::F64(&*ptr::slice_from_raw_parts(base.cast::<f64>(), count))
                    }
                    DType::F32 => {
                        Elements::F32(&*ptr::slice_from_raw_parts(base.cast::<f32>(), count))
                    }
                    DType::F16 => {
                        Elements::F16(&*ptr::slice_from_raw_parts(base.cast::<u16>(), count))
                    }
                    DType::Bf16 => {
                        Elements::Bf16(&*ptr::slice_from_raw_parts(base.cast::<u16>(), count))
                    }
                }
            };
            return Ok(View::Contiguous(elements));
        }

        let mut low = 0i64;
        let mut high = 0i64;
        for (&dim, &stride) in shape_vec.iter().zip(&strides_vec) {
            if dim <= 1 {
                continue;
            }
            let span = ((dim - 1) as i64) * (stride as i64);
            if span >= 0 {
                high += span;
            } else {
                low += span;
            }
        }
        if !address_holds(base_addr, low, elem) || !address_holds(base_addr, high, elem) {
            return Err(value_error(format!("{name} has a stride span overflow")));
        }

        Ok(View::Strided(Strided {
            base,
            dtype,
            shape: shape_vec,
            strides: strides_vec,
            count,
            _lifetime: PhantomData,
        }))
    }
}
