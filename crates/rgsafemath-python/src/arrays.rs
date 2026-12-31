// MIT License
// Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>

//! NumPy arrays as the arguments and the results of the functions.
//!
//! A function reads an array where it is if its elements are native, aligned and in C order. Any
//! other argument becomes such an array first. Where that would change what an element means, it
//! is an error: complex numbers, dates, strings, `None`, masked elements, and integers that do
//! not fit.
//!
//! A long computation runs without the interpreter lock. As with the functions of NumPy, no other
//! thread may change an array during that time.

use std::ffi::{c_int, c_long};
use std::marker::PhantomData;
use std::ops::{Deref, Range};
use std::{ptr, slice};

use numpy::npyffi::{
    self, NPY_ARRAY_CARRAY_RO, NPY_ARRAY_ENSUREARRAY, NPY_ARRAY_FORCECAST, NPY_ARRAY_WRITEABLE,
    NPY_CASTING, NPY_TYPES, PY_ARRAY_API, npy_intp,
};
use numpy::{
    Element, PyArray1, PyArrayDescr, PyArrayDescrMethods, PyArrayMethods, PyUntypedArray,
    PyUntypedArrayMethods,
};
use pyo3::prelude::*;
use pyo3::types::PyTuple;

use crate::arguments::{named, type_error, value_error};

/// An array of any shape as a result.
pub type Array<'py> = Bound<'py, PyUntypedArray>;

/// A result with one axis.
pub type Vector<'py, T = f64> = Bound<'py, PyArray1<T>>;

/// A type of array elements.
pub trait Number: Element + Copy {
    /// The number that NumPy gives to the type.
    const NUMPY: NPY_TYPES;
}

impl Number for f64 {
    const NUMPY: NPY_TYPES = NPY_TYPES::NPY_DOUBLE;
}

impl Number for f32 {
    const NUMPY: NPY_TYPES = NPY_TYPES::NPY_FLOAT;
}

impl Number for u16 {
    const NUMPY: NPY_TYPES = NPY_TYPES::NPY_USHORT;
}

impl Number for i64 {
    const NUMPY: NPY_TYPES = if size_of::<c_long>() == 8 {
        NPY_TYPES::NPY_LONG
    } else {
        NPY_TYPES::NPY_LONGLONG
    };
}

impl Number for u64 {
    const NUMPY: NPY_TYPES = if size_of::<c_long>() == 8 {
        NPY_TYPES::NPY_ULONG
    } else {
        NPY_TYPES::NPY_ULONGLONG
    };
}

impl Number for isize {
    const NUMPY: NPY_TYPES = if size_of::<c_long>() == size_of::<isize>() {
        NPY_TYPES::NPY_LONG
    } else {
        NPY_TYPES::NPY_LONGLONG
    };
}

/// The elements of an array in C order.
pub struct Numbers<'py, T> {
    array: Array<'py>,
    elements: PhantomData<T>,
}

impl<'py, T> Numbers<'py, T> {
    pub fn py(&self) -> Python<'py> {
        self.array.py()
    }

    pub fn shape(&self) -> &[usize] {
        self.array.shape()
    }

    /// The numbers of rows and columns of a matrix.
    pub fn matrix(&self, name: &str) -> PyResult<(usize, usize)> {
        match *self.shape() {
            [rows, columns] => Ok((rows, columns)),
            ref shape => Err(value_error(format!(
                "{name} must be a 2-D array, got {}-D",
                shape.len()
            ))),
        }
    }

    /// The number of rows of a square matrix.
    pub fn square(&self, name: &str) -> PyResult<usize> {
        match self.matrix(name)? {
            (rows, columns) if rows == columns => Ok(rows),
            (rows, columns) => Err(value_error(format!(
                "{name} must be a square matrix, got the shape ({rows}, {columns})"
            ))),
        }
    }

    /// Fails unless the array has the given shape.
    pub fn check_shape(&self, name: &str, shape: &[usize]) -> PyResult<()> {
        if self.shape() == shape {
            return Ok(());
        }
        Err(wrong_shape(self.py(), name, shape, self.shape())?)
    }

    /// Fails unless the array has `len` elements.
    pub fn check_len(&self, name: &str, len: usize) -> PyResult<()> {
        if self.array.len() == len {
            return Ok(());
        }
        Err(value_error(format!(
            "{name} must have {len} elements, got {}",
            self.array.len()
        )))
    }
}

impl Numbers<'_, isize> {
    /// The numbers as unsigned ones. A negative number becomes a very large one.
    pub fn unsigned(&self) -> &[usize] {
        // SAFETY: the two types have the same size and alignment, and all bits are values.
        unsafe { slice::from_raw_parts(self.as_ptr().cast(), self.len()) }
    }
}

impl<T> Deref for Numbers<'_, T> {
    type Target = [T];

    fn deref(&self) -> &[T] {
        let len = self.array.len();
        if len == 0 {
            // NumPy takes any address as aligned for an array without elements.
            return &[];
        }
        // SAFETY: the functions below make this type only for an array with `len` native and
        // aligned elements of type `T` in C order. `self.array` keeps them alive.
        unsafe { slice::from_raw_parts(data(&self.array), len) }
    }
}

/// The real numbers in `value`.
pub fn reals<'py>(value: &Bound<'py, PyAny>, name: &str) -> PyResult<Numbers<'py, f64>> {
    floats(value, name, f64::NUMPY)
}

/// The numbers in `value` if NumPy makes an array of float32 from it, and else that array.
pub fn singles<'py>(
    value: &Bound<'py, PyAny>,
    name: &str,
) -> PyResult<Result<Numbers<'py, f32>, Array<'py>>> {
    if let Some(numbers) = in_place(value, f32::NUMPY) {
        return Ok(Ok(numbers));
    }
    let array = any_array(value, name)?;
    if array.dtype().is_equiv_to(&dtype(array.py(), f32::NUMPY)) {
        return Ok(Ok(converted(&array, name, f32::NUMPY)?));
    }
    Ok(Err(array))
}

/// The bits of the real numbers in `value` in the format binary16.
pub fn halves<'py>(value: &Bound<'py, PyAny>, name: &str) -> PyResult<Numbers<'py, u16>> {
    floats(value, name, NPY_TYPES::NPY_HALF)
}

/// The integers in `value`.
pub fn integers<'py, T>(value: &Bound<'py, PyAny>, name: &str) -> PyResult<Numbers<'py, T>>
where
    T: Number + TryFrom<i128>,
{
    if let Some(numbers) = in_place(value, T::NUMPY) {
        return Ok(numbers);
    }
    array_of_integers(value, any_array(value, name)?, name)
}

/// The bits of bfloat16 numbers: 16-bit words, or an array of the dtype `bfloat16` that several
/// packages add to NumPy.
pub fn bfloat16s<'py>(value: &Bound<'py, PyAny>, name: &str) -> PyResult<Numbers<'py, u16>> {
    if let Some(numbers) = in_place(value, u16::NUMPY) {
        return Ok(numbers);
    }
    let mut array = any_array(value, name)?;
    if array.dtype().getattr("name")?.eq("bfloat16")? {
        array = array.call_method1("view", ("uint16",))?.cast_into()?;
    }
    array_of_integers(value, array, name)
}

/// The real numbers in `value` in the format that NumPy calls `number` and `T` holds.
fn floats<'py, T>(
    value: &Bound<'py, PyAny>,
    name: &str,
    number: NPY_TYPES,
) -> PyResult<Numbers<'py, T>> {
    if let Some(numbers) = in_place(value, number) {
        return Ok(numbers);
    }
    let mut array = any_array(value, name)?;
    if array.dtype().num() == NPY_TYPES::NPY_OBJECT as c_int {
        array = new_array(array.py(), array.shape(), objects::<f64>(&array, name)?)?;
    }
    if !can_cast(&array, number, NPY_CASTING::NPY_SAME_KIND_CASTING) {
        return Err(type_error(format!(
            "{name} must hold real numbers, got the dtype {}",
            array.dtype()
        )));
    }
    converted(&array, name, number)
}

/// The integers in `array`, which NumPy has made from `value`.
fn array_of_integers<'py, T>(
    value: &Bound<'py, PyAny>,
    mut array: Array<'py>,
    name: &str,
) -> PyResult<Numbers<'py, T>>
where
    T: Number + TryFrom<i128>,
{
    let py = array.py();
    let fitting = |integer: i128| {
        T::try_from(integer).map_err(|_| {
            value_error(format!(
                "{name} must hold integers that fit in {}, got {integer}",
                dtype(py, T::NUMPY)
            ))
        })
    };
    if array.is_empty() || can_cast(&array, T::NUMPY, NPY_CASTING::NPY_SAFE_CASTING) {
        return converted(&array, name, T::NUMPY);
    }
    if array.dtype().kind() == b'f' && !value.is_instance_of::<PyUntypedArray>() {
        // NumPy rounds the integers in a list to float64 if some are above 2^63 and some below.
        array = array_from(
            value,
            name,
            dtype(py, NPY_TYPES::NPY_OBJECT).into_dtype_ptr(),
        )?;
    }
    match array.dtype().kind() {
        b'i' | b'u' => {
            for end in ["min", "max"] {
                fitting(array.call_method0(end)?.extract()?)?;
            }
        }
        b'O' => {
            let integers: PyResult<Vec<T>> =
                objects(&array, name)?.into_iter().map(fitting).collect();
            array = new_array(py, array.shape(), integers?)?;
        }
        _ => {
            return Err(type_error(format!(
                "{name} must hold integers, got the dtype {}",
                array.dtype()
            )));
        }
    }
    converted(&array, name, T::NUMPY)
}

/// The elements of `value` where they are, unless they have to be converted or put in order.
fn in_place<'py, T>(value: &Bound<'py, PyAny>, number: NPY_TYPES) -> Option<Numbers<'py, T>> {
    let array = value.cast_exact::<PyUntypedArray>().ok()?;
    // SAFETY: the array and its dtype are alive while the interpreter is attached.
    let native = unsafe {
        let dtype = npyffi::_PyDataType_GET_ITEM_DATA((*fields(array)).descr);
        (*dtype).type_num == number as c_int && (*dtype).byteorder as u8 == b'='
    };
    (native && array.is_c_contiguous() && data::<T>(array).is_aligned()).then(|| Numbers {
        array: array.clone(),
        elements: PhantomData,
    })
}

/// `value` as an array of the class `numpy.ndarray`, without a change of its elements.
fn any_array<'py>(value: &Bound<'py, PyAny>, name: &str) -> PyResult<Array<'py>> {
    let py = value.py();
    if value.is_instance_of::<PyUntypedArray>()
        && !value.is_exact_instance_of::<PyUntypedArray>()
        && py
            .import("numpy.ma")?
            .call_method1("is_masked", (value,))?
            .is_truthy()?
    {
        return Err(value_error(format!("{name} has masked elements")));
    }
    array_from(value, name, ptr::null_mut())
}

/// `value` as an array of the class `numpy.ndarray` with the given dtype, or with the one that
/// NumPy finds if it is null.
fn array_from<'py>(
    value: &Bound<'py, PyAny>,
    name: &str,
    dtype: *mut npyffi::PyArray_Descr,
) -> PyResult<Array<'py>> {
    let py = value.py();
    let flags = NPY_ARRAY_ENSUREARRAY;
    // SAFETY: `value` is alive, and NumPy takes over the reference to the dtype. It returns a new
    // reference, or sets an error.
    let array = unsafe {
        let (value, context) = (value.as_ptr(), ptr::null_mut());
        let array = PY_ARRAY_API.PyArray_FromAny(py, value, dtype, 0, 0, flags, context);
        Bound::from_owned_ptr_or_err(py, array)
    };
    Ok(array.map_err(|err| named(py, name, err))?.cast_into()?)
}

/// `array` with aligned native elements of the type `number` in C order, which `T` holds.
fn converted<'py, T>(
    array: &Array<'py>,
    name: &str,
    number: NPY_TYPES,
) -> PyResult<Numbers<'py, T>> {
    let py = array.py();
    let dtype = dtype(py, number).into_dtype_ptr();
    let flags = NPY_ARRAY_CARRAY_RO | NPY_ARRAY_FORCECAST;
    // SAFETY: the array is alive, and NumPy takes over the reference to the dtype. It returns a
    // new reference, or sets an error.
    let array = unsafe {
        let array = PY_ARRAY_API.PyArray_FromArray(py, array.as_array_ptr(), dtype, flags);
        Bound::from_owned_ptr_or_err(py, array)
    };
    Ok(Numbers {
        array: array.map_err(|err| named(py, name, err))?.cast_into()?,
        elements: PhantomData,
    })
}

/// The Python objects in `array` in C order, each converted to `T`.
fn objects<'py, T: FromPyObjectOwned<'py>>(array: &Array<'py>, name: &str) -> PyResult<Vec<T>> {
    let objects = array.call_method0("ravel")?.call_method0("tolist")?;
    objects
        .extract()
        .map_err(|err| named(array.py(), name, err))
}

/// An array of the given shape with the elements `numbers` in C order.
pub fn new_array<'py, T: Element>(
    py: Python<'py>,
    shape: &[usize],
    numbers: Vec<T>,
) -> PyResult<Array<'py>> {
    let array = PyArray1::from_vec(py, numbers).reshape(shape)?;
    Ok(array.as_untyped().clone())
}

/// Fails unless there is memory for an array of the given shape.
///
/// A function of the library that makes its own result ends the process if there is none.
pub fn check_memory(py: Python<'_>, shape: &[usize]) -> PyResult<()> {
    Output::<u64>::new(py, shape).map(drop)
}

/// The place for a result: a new array, or the one that the caller gives as `out`.
pub struct Output<'py, T> {
    /// The array that the function fills.
    array: Array<'py>,
    /// The argument `out`, if the finished result has to be copied into it.
    out: Option<Array<'py>>,
    elements: PhantomData<T>,
}

impl<'py, T: Number> Output<'py, T> {
    /// A new array, whose elements have arbitrary bits.
    pub fn new(py: Python<'py>, shape: &[usize]) -> PyResult<Self> {
        let dtype = dtype(py, T::NUMPY).into_dtype_ptr();
        // SAFETY: NumPy only reads the dimensions, and `usize` has the layout of `npy_intp`. It
        // takes over the reference to the dtype, and returns a new reference or sets an error.
        let array = unsafe {
            let dimensions = shape.as_ptr().cast::<npy_intp>().cast_mut();
            let array = PY_ARRAY_API.PyArray_Empty(py, shape.len() as c_int, dimensions, dtype, 0);
            Bound::from_owned_ptr_or_err(py, array)?
        };
        Ok(Self {
            array: array.cast_into()?,
            out: None,
            elements: PhantomData,
        })
    }

    /// The argument `out` for a result of the given shape, or a new array without it.
    ///
    /// The function reads the memory `inputs` while it writes. If `out` shares some of it, or if
    /// its elements are not aligned and in C order, they are copied from a new array at the end.
    pub fn place(
        py: Python<'py>,
        out: Option<&Bound<'py, PyAny>>,
        shape: &[usize],
        inputs: &[Range<usize>],
    ) -> PyResult<Self> {
        let Some(out) = out else {
            return Self::new(py, shape);
        };
        let Ok(out) = out.cast::<PyUntypedArray>() else {
            return Err(type_error(format!(
                "out must be a NumPy array, got {}",
                out.get_type()
            )));
        };
        let dtype = dtype(py, T::NUMPY);
        if !out.dtype().is_equiv_to(&dtype) {
            return Err(type_error(format!(
                "out must have the dtype {dtype}, got {}",
                out.dtype()
            )));
        }
        if out.shape() != shape {
            return Err(wrong_shape(py, "out", shape, out.shape())?);
        }
        // SAFETY: the array is alive.
        if unsafe { (*fields(out)).flags } & NPY_ARRAY_WRITEABLE == 0 {
            return Err(value_error("out is read-only"));
        }
        let start = data::<T>(out);
        let bytes = start.addr()..start.addr() + size_of::<T>() * out.len();
        if out.is_c_contiguous()
            && start.is_aligned()
            && inputs
                .iter()
                .all(|input| input.end <= bytes.start || bytes.end <= input.start)
        {
            return Ok(Self {
                array: out.clone(),
                out: None,
                elements: PhantomData,
            });
        }
        Ok(Self {
            out: Some(out.clone()),
            ..Self::new(py, shape)?
        })
    }

    /// The elements that the function has to write. It reads none that it has not written.
    pub fn elements(&mut self) -> &mut [T] {
        let len = self.array.len();
        if len == 0 {
            return &mut [];
        }
        // SAFETY: the array has `len` aligned elements of type `T` in C order, for which all bits
        // are values. It is new, or `place` has checked that no input shares its memory.
        unsafe { slice::from_raw_parts_mut(data::<T>(&self.array).cast_mut(), len) }
    }

    /// The array with the result: `out` if the caller gave one.
    pub fn finish(self) -> PyResult<Array<'py>> {
        let Some(out) = self.out else {
            return Ok(self.array);
        };
        let py = out.py();
        // SAFETY: both arrays are alive.
        let copied = unsafe {
            PY_ARRAY_API.PyArray_CopyInto(py, out.as_array_ptr(), self.array.as_array_ptr())
        };
        if copied < 0 {
            return Err(PyErr::fetch(py));
        }
        Ok(out)
    }
}

/// The addresses of the elements.
pub fn addresses<T>(elements: &[T]) -> Range<usize> {
    let Range { start, end } = elements.as_ptr_range();
    start.addr()..end.addr()
}

/// A computation of this many additions takes about ten microseconds.
const LONG: usize = 1 << 16;

/// Runs `body`, without the interpreter lock if its work is that of `LONG` additions or more.
///
/// A thread that gives the lock away can wait for milliseconds until it has it again. A short
/// computation therefore keeps it.
pub fn run<R: Send>(py: Python<'_>, additions: usize, body: impl FnOnce() -> R + Send) -> R {
    if additions < LONG {
        body()
    } else {
        py.detach(body)
    }
}

/// The work of a matrix product of the sizes `(m, k)` and `(k, n)`, in additions, where a pair of
/// elements takes as long as `cost` additions.
pub fn product_work(cost: usize, [m, k, n]: [usize; 3]) -> usize {
    let pairs = m.saturating_mul(n).saturating_mul(k.max(1));
    pairs.saturating_mul(cost)
}

fn wrong_shape(py: Python<'_>, name: &str, shape: &[usize], got: &[usize]) -> PyResult<PyErr> {
    let (shape, got) = (PyTuple::new(py, shape)?, PyTuple::new(py, got)?);
    Ok(value_error(format!(
        "{name} must have the shape {shape}, got {got}"
    )))
}

/// The native dtype with the given number.
fn dtype(py: Python<'_>, number: NPY_TYPES) -> Bound<'_, PyArrayDescr> {
    // SAFETY: NumPy returns a new reference for each of its own types.
    unsafe {
        let dtype = PY_ARRAY_API.PyArray_DescrFromType(py, number as c_int);
        Bound::from_owned_ptr(py, dtype.cast()).cast_into_unchecked()
    }
}

fn can_cast(array: &Array<'_>, number: NPY_TYPES, casting: NPY_CASTING) -> bool {
    let py = array.py();
    let (from, to) = (array.dtype(), dtype(py, number));
    // SAFETY: both dtypes are alive.
    unsafe {
        PY_ARRAY_API.PyArray_CanCastTypeTo(py, from.as_dtype_ptr(), to.as_dtype_ptr(), casting) != 0
    }
}

fn fields(array: &Array<'_>) -> *const npyffi::PyArrayObject_fields {
    // SAFETY: the array is alive, and the interpreter is attached.
    unsafe { npyffi::_PyArray_GET_ITEM_DATA(array.as_array_ptr()) }
}

/// The address of the first element.
fn data<T>(array: &Array<'_>) -> *const T {
    // SAFETY: the array is alive.
    unsafe { (*fields(array)).data.cast::<T>().cast_const() }
}
