// MIT License
// Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>

//! Products of matrices. A matrix is a 2-D array.

use numpy::IntoPyArray;
use pyo3::prelude::*;
use rgsafemath_core::{CenterMode, ExactGemmSelect, OzakiError, OzakiMode};

use crate::arguments::{choice, refused, value_error};
use crate::arrays::{
    Array, Number, Numbers, Output, Vector, addresses, bfloat16s, check_memory, halves, integers,
    new_array, product_work, reals, run,
};
use crate::reductions::reduce_reals;

/// Product of the ``(m, k)`` matrix ``a`` and the vector ``x`` of ``k`` numbers.
///
/// Each element has the bits of ``dot2`` for its row. ``out`` is an array for the result.
///
/// >>> rgsafemath.gemv_dot2([[1e16, 1.0, -1e16], [1.0, 2.0, 3.0]], [1.0, 1.0, 1.0])
/// array([1., 6.])
#[pyfunction]
#[pyo3(signature = (a, x, *, out=None))]
pub fn gemv_dot2<'py>(
    a: &Bound<'py, PyAny>,
    x: &Bound<'py, PyAny>,
    out: Option<&Bound<'py, PyAny>>,
) -> PyResult<Array<'py>> {
    let py = a.py();
    let (a, x) = (reals(a, "a")?, reals(x, "x")?);
    let (m, k) = a.matrix("a")?;
    x.check_len("x", k)?;
    let (a, x) = (&a[..], &x[..]);
    let mut result = Output::place(py, out, &[m], &[addresses(a), addresses(x)])?;
    let product = result.elements();
    run(py, product_work(2, [m, k, 1]), || {
        rgsafemath_core::gemv_dot2(a, m, k, x, product);
    });
    result.finish()
}

/// Product of the ``(m, k)`` matrix ``a`` and the ``(k, n)`` matrix ``b``.
///
/// Each element has the bits of ``dot2`` for its row and column: as accurate as in twice the
/// precision. ``out`` is an array for the result.
///
/// >>> rgsafemath.gemm_dot2([[1e16, 1.0, -1e16]], [[1.0], [1.0], [1.0]])
/// array([[1.]])
#[pyfunction]
#[pyo3(signature = (a, b, *, out=None))]
pub fn gemm_dot2<'py>(
    a: &Bound<'py, PyAny>,
    b: &Bound<'py, PyAny>,
    out: Option<&Bound<'py, PyAny>>,
) -> PyResult<Array<'py>> {
    product(
        reals(a, "a")?,
        reals(b, "b")?,
        out,
        rgsafemath_core::gemm_dot2,
    )
}

/// Compensated product of the matrices ``a`` and ``b``, which are converted to float16 first.
///
/// The result has the dtype float64. ``out`` is an array for it.
///
/// >>> rgsafemath.gemm_f16([[1.0, 2.0]], [[3.0], [4.0]])
/// array([[11.]])
#[pyfunction]
#[pyo3(signature = (a, b, *, out=None))]
pub fn gemm_f16<'py>(
    a: &Bound<'py, PyAny>,
    b: &Bound<'py, PyAny>,
    out: Option<&Bound<'py, PyAny>>,
) -> PyResult<Array<'py>> {
    let kernel = rgsafemath_core::gemm_f16_certified;
    product(halves(a, "a")?, halves(b, "b")?, out, kernel)
}

/// Compensated product of bfloat16 matrices, given by their bits or as bfloat16 arrays.
///
/// The result has the dtype float64. ``out`` is an array for it.
///
/// >>> rgsafemath.gemm_bf16([[0x3F80, 0x4000]], [[0x4040], [0x4080]])
/// array([[11.]])
#[pyfunction]
#[pyo3(signature = (a, b, *, out=None))]
pub fn gemm_bf16<'py>(
    a: &Bound<'py, PyAny>,
    b: &Bound<'py, PyAny>,
    out: Option<&Bound<'py, PyAny>>,
) -> PyResult<Array<'py>> {
    let kernel = rgsafemath_core::gemm_bf16_certified;
    product(bfloat16s(a, "a")?, bfloat16s(b, "b")?, out, kernel)
}

/// ``c - a @ b``, each element rounded once from its exact value.
///
/// ``out`` is an array for the result, which can be ``c`` itself. An exact zero is +0.0.
///
/// >>> rgsafemath.gemm_exact_residual([[0.1]], [[3.0]], [[0.3]])
/// array([[-2.77555756e-17]])
#[pyfunction]
#[pyo3(signature = (a, b, c, *, out=None))]
pub fn gemm_exact_residual<'py>(
    a: &Bound<'py, PyAny>,
    b: &Bound<'py, PyAny>,
    c: &Bound<'py, PyAny>,
    out: Option<&Bound<'py, PyAny>>,
) -> PyResult<Array<'py>> {
    let py = a.py();
    let (a, b, c) = (reals(a, "a")?, reals(b, "b")?, reals(c, "c")?);
    let sizes @ [m, k, n] = product_sizes(&a, &b)?;
    c.check_shape("c", &[m, n])?;
    let (a, b, c) = (&a[..], &b[..], &c[..]);
    let inputs = [addresses(a), addresses(b), addresses(c)];
    let mut result = Output::place(py, out, &[m, n], &inputs)?;
    let residual = result.elements();
    run(py, product_work(4, sizes), || {
        rgsafemath_core::gemm_exact_residual(a, b, c, m, k, n, residual)
    })
    .map_err(|err| refused(err, &[("a", a), ("b", b), ("c", c)]))?;
    result.finish()
}

/// Product of the matrices ``a`` and ``b``, each element rounded once from its exact value.
///
/// ``backend`` selects the algorithm: ``auto``, ``bounded_limbs``, ``sparse_panel``,
/// ``output_lattice_crt`` or ``output_lattice_sparse_low_byte``. All of them give the same bits.
/// ``out`` is an array for the result.
///
/// >>> rgsafemath.exact_gemm([[1e200, 1.0, -1e200]], [[1e100], [1.0], [1e100]])
/// array([[1.]])
#[pyfunction]
#[pyo3(signature = (a, b, backend="auto", *, out=None))]
pub fn exact_gemm<'py>(
    a: &Bound<'py, PyAny>,
    b: &Bound<'py, PyAny>,
    backend: &str,
    out: Option<&Bound<'py, PyAny>>,
) -> PyResult<Array<'py>> {
    let py = a.py();
    let backends = [
        ("auto", ExactGemmSelect::Auto),
        ("bounded_limbs", ExactGemmSelect::BoundedLimb),
        ("sparse_panel", ExactGemmSelect::SparsePanel),
        ("output_lattice_crt", ExactGemmSelect::OutputLatticeCrt),
        (
            "output_lattice_sparse_low_byte",
            ExactGemmSelect::OutputLatticeLowByte,
        ),
    ];
    let backend = choice(backend, "backend", &backends)?;
    let (a, b) = (reals(a, "a")?, reals(b, "b")?);
    let sizes @ [m, k, n] = product_sizes(&a, &b)?;
    let (a, b) = (&a[..], &b[..]);
    let mut result = Output::place(py, out, &[m, n], &[addresses(a), addresses(b)])?;
    let product = result.elements();
    run(py, product_work(4, sizes), || {
        rgsafemath_core::exact_gemm_dispatch_into(a, b, m, k, n, backend, product)
    })
    .map_err(|err| refused(err, &[("a", a), ("b", b)]))?;
    result.finish()
}

/// Exact product of the matrices ``a`` and ``b`` of 64-bit integers.
///
/// ``mode`` selects the point around which the elements are computed: ``zero``, ``fp32``,
/// ``fp64``, ``mean``, ``mean_fp32`` or ``mean_fp64``. It changes the time, not the result.
///
/// Returns ``(product, moduli)`` with the number of moduli that the computation needed. The
/// product is an array of Python integers, or a Python integer if it has one element only.
///
/// >>> rgsafemath.centered_crt_gemm_i64([[2**40, 1]], [[2**40], [1]])[0] == 2**80 + 1
/// True
#[pyfunction]
#[pyo3(signature = (a, b, mode="mean"))]
pub fn centered_crt_gemm_i64<'py>(
    a: &Bound<'py, PyAny>,
    b: &Bound<'py, PyAny>,
    mode: &str,
) -> PyResult<(Bound<'py, PyAny>, usize)> {
    let py = a.py();
    let modes = [
        ("zero", CenterMode::Zero),
        ("fp32", CenterMode::Fp32),
        ("fp64", CenterMode::Fp64),
        ("mean", CenterMode::Mean),
        ("mean_fp32", CenterMode::MeanFp32),
        ("mean_fp64", CenterMode::MeanFp64),
    ];
    let mode = choice(mode, "mode", &modes)?;
    let (a, b) = (integers::<i64>(a, "a")?, integers::<i64>(b, "b")?);
    let sizes @ [m, k, n] = product_sizes(&a, &b)?;
    check_memory(py, &[m, n, 2])?;
    let (a, b) = (&a[..], &b[..]);
    let product = run(py, product_work(16, sizes), || {
        rgsafemath_core::centered_crt_gemm_i64(a, b, m, k, n, mode)
    })
    .map_err(value_error)?;
    // Python makes a short integer much faster than one of 128 bits.
    let integer = |value: i128| -> PyResult<Bound<'py, PyAny>> {
        Ok(match i64::try_from(value) {
            Ok(short) => short.into_pyobject(py)?.into_any(),
            Err(_) => value.into_pyobject(py)?.into_any(),
        })
    };
    if let [value] = product.value[..] {
        return Ok((integer(value)?, product.moduli_used));
    }
    let integers = product
        .value
        .into_iter()
        .map(|value| integer(value).map(Bound::unbind));
    let integers: Vec<Py<PyAny>> = integers.collect::<PyResult<_>>()?;
    Ok((
        new_array(py, &[m, n], integers)?.into_any(),
        product.moduli_used,
    ))
}

/// Dot product of ``x`` and ``y`` through integers modulo several primes.
///
/// Returns ``(value, bound)``. ``bound`` is an upper bound of the error, or None if ``certified``
/// is False.
///
/// >>> value, bound = rgsafemath.ozaki2_dot([1e10, 1.0, 1e10], [1e10, 1.0, -1e10])
/// >>> abs(value - 1.0) <= bound
/// True
#[pyfunction]
#[pyo3(signature = (x, y, certified=true))]
pub fn ozaki2_dot(
    x: &Bound<'_, PyAny>,
    y: &Bound<'_, PyAny>,
    certified: bool,
) -> PyResult<(f64, Option<f64>)> {
    let mode = ozaki_mode(certified);
    let (value, bound, _) =
        reduce_reals(x, y, 16, |xs, ys| rgsafemath_core::ozaki2_dot(xs, ys, mode))?;
    Ok((value, bound))
}

/// Product of the matrices ``a`` and ``b`` through integers modulo several primes.
///
/// Returns ``(product, bounds)``. ``bounds`` has an upper bound of the error of each element, or
/// it is None if ``certified`` is False.
///
/// >>> product, bounds = rgsafemath.ozaki2_gemm([[1.0, 2.0]], [[3.0], [4.0]])
/// >>> product
/// array([[11.]])
#[pyfunction]
#[pyo3(signature = (a, b, certified=true))]
pub fn ozaki2_gemm<'py>(
    a: &Bound<'py, PyAny>,
    b: &Bound<'py, PyAny>,
    certified: bool,
) -> PyResult<(Array<'py>, Option<Array<'py>>)> {
    let py = a.py();
    let mode = ozaki_mode(certified);
    let (a, b) = (reals(a, "a")?, reals(b, "b")?);
    let sizes @ [m, k, n] = product_sizes(&a, &b)?;
    let (a, b) = (&a[..], &b[..]);
    let new = || Output::new(py, &[m, n]);
    let mut product = new()?;
    let mut bounds = certified.then(new).transpose()?;
    let (values, errors) = (product.elements(), bounds.as_mut().map(Output::elements));
    run(py, product_work(16, sizes), || {
        rgsafemath_core::ozaki2_gemm_into(a, b, m, k, n, mode, values, errors);
    });
    Ok((product.finish()?, bounds.map(Output::finish).transpose()?))
}

/// Minimum exact FP8 slice count guaranteeing relative quantization error at most
/// ``target_rel_tol`` across inner dimension ``k``.
///
/// >>> rgsafemath.plan_ozaki_fp8_slices(1e-12, 64)
/// 10
#[pyfunction]
#[pyo3(signature = (target_rel_tol, k, e5m2=false))]
pub fn plan_ozaki_fp8_slices(target_rel_tol: f64, k: usize, e5m2: bool) -> usize {
    rgsafemath_core::plan_ozaki_fp8_slices(target_rel_tol, k, e5m2)
}

/// Product of the matrices ``a`` and ``b`` via adaptive OCP FP8 E4M3-sliced Ozaki summation.
///
/// Returns ``(product, bounds)``. ``bounds`` has an upper bound of the error of each element, or
/// it is None if ``certified`` is False.
///
/// >>> product, bounds = rgsafemath.ozaki_fp8_e4m3_gemm([[1.0, 2.0]], [[3.0], [4.0]])
/// >>> product
/// array([[11.]])
#[pyfunction]
#[pyo3(signature = (a, b, slices=14, certified=true))]
pub fn ozaki_fp8_e4m3_gemm<'py>(
    a: &Bound<'py, PyAny>,
    b: &Bound<'py, PyAny>,
    slices: usize,
    certified: bool,
) -> PyResult<(Array<'py>, Option<Array<'py>>)> {
    let py = a.py();
    let mode = ozaki_mode(certified);
    let (a, b) = (reals(a, "a")?, reals(b, "b")?);
    let sizes @ [m, k, n] = product_sizes(&a, &b)?;
    let (a, b) = (&a[..], &b[..]);
    let res = run(py, product_work(slices.max(1) * 4, sizes), || {
        rgsafemath_core::ozaki_fp8_e4m3_gemm(a, b, m, k, n, slices, mode)
    });
    let mut product = Output::new(py, &[m, n])?;
    product.elements().copy_from_slice(&res.value);
    let bounds = if let Some(bvec) = res.abs_bound {
        let mut out_b = Output::new(py, &[m, n])?;
        out_b.elements().copy_from_slice(&bvec);
        Some(out_b.finish()?)
    } else {
        None
    };
    Ok((product.finish()?, bounds))
}

/// Product of the matrices ``a`` and ``b`` via adaptive IEEE FP8 E5M2-sliced Ozaki summation.
///
/// Returns ``(product, bounds)``. ``bounds`` has an upper bound of the error of each element, or
/// it is None if ``certified`` is False.
///
/// >>> product, bounds = rgsafemath.ozaki_fp8_e5m2_gemm([[1.0, 2.0]], [[3.0], [4.0]])
/// >>> product
/// array([[11.]])
#[pyfunction]
#[pyo3(signature = (a, b, slices=18, certified=true))]
pub fn ozaki_fp8_e5m2_gemm<'py>(
    a: &Bound<'py, PyAny>,
    b: &Bound<'py, PyAny>,
    slices: usize,
    certified: bool,
) -> PyResult<(Array<'py>, Option<Array<'py>>)> {
    let py = a.py();
    let mode = ozaki_mode(certified);
    let (a, b) = (reals(a, "a")?, reals(b, "b")?);
    let sizes @ [m, k, n] = product_sizes(&a, &b)?;
    let (a, b) = (&a[..], &b[..]);
    let res = run(py, product_work(slices.max(1) * 4, sizes), || {
        rgsafemath_core::ozaki_fp8_e5m2_gemm(a, b, m, k, n, slices, mode)
    });
    let mut product = Output::new(py, &[m, n])?;
    product.elements().copy_from_slice(&res.value);
    let bounds = if let Some(bvec) = res.abs_bound {
        let mut out_b = Output::new(py, &[m, n])?;
        out_b.elements().copy_from_slice(&bvec);
        Some(out_b.finish()?)
    } else {
        None
    };
    Ok((product.finish()?, bounds))
}

/// Exact Gram matrix of the columns of ``rows``, whose elements fit in uint16.
///
/// Returns ``(gram, sums)`` as uint64 arrays: ``rows.T @ rows`` on and above the diagonal and
/// zeros below it, and the sum of each column.
///
/// >>> gram, sums = rgsafemath.gram_upper_u64([[1, 2], [3, 4]])
/// >>> gram
/// array([[10, 14],
///        [ 0, 20]], dtype=uint64)
/// >>> sums
/// array([4, 6], dtype=uint64)
#[pyfunction]
pub fn gram_upper_u64<'py>(rows: &Bound<'py, PyAny>) -> PyResult<(Array<'py>, Vector<'py, u64>)> {
    gram(rows, |rows, columns| {
        Ok(rgsafemath_core::gram_upper_u64(rows, columns))
    })
}

/// ``gram_upper_u64`` with float64 results. They are exact as long as they are below ``2**53``.
///
/// >>> gram, sums = rgsafemath.gram_upper_f64_simd([[1, 2], [3, 4]])
/// >>> gram
/// array([[10., 14.],
///        [ 0., 20.]])
#[pyfunction]
pub fn gram_upper_f64_simd<'py>(rows: &Bound<'py, PyAny>) -> PyResult<(Array<'py>, Vector<'py>)> {
    gram(rows, |rows, columns| {
        Ok(rgsafemath_core::gram_upper_f64_simd(rows, columns))
    })
}

/// ``gram_upper_u64`` through products of 8-bit residues, with the same results.
///
/// >>> gram, sums = rgsafemath.gram_upper_ozaki_ii([[1, 2], [3, 4]])
/// >>> gram
/// array([[10, 14],
///        [ 0, 20]], dtype=uint64)
#[pyfunction]
pub fn gram_upper_ozaki_ii<'py>(
    rows: &Bound<'py, PyAny>,
) -> PyResult<(Array<'py>, Vector<'py, u64>)> {
    gram(rows, rgsafemath_core::gram_upper_ozaki_ii)
}

/// Compensated ``b - a @ x`` for a sparse matrix ``a``.
///
/// ``indptr``, ``indices`` and ``data`` are the parts of ``a`` in the CSR format, as in SciPy.
/// ``x`` and ``b`` are matrices with one column for each right-hand side.
///
/// Returns ``(residual, sizes)`` with ``sizes = abs(a) @ abs(x)``. Both have the shape of ``b``.
///
/// >>> a = ([0, 1, 2], [0, 1], [2.0, 4.0])
/// >>> residual, sizes = rgsafemath.csr_dot2_residual(*a, [[1.0], [1.0]], [[2.0], [5.0]])
/// >>> residual
/// array([[0.],
///        [1.]])
/// >>> sizes
/// array([[2.],
///        [4.]])
#[pyfunction]
pub fn csr_dot2_residual<'py>(
    indptr: &Bound<'py, PyAny>,
    indices: &Bound<'py, PyAny>,
    data: &Bound<'py, PyAny>,
    x: &Bound<'py, PyAny>,
    b: &Bound<'py, PyAny>,
) -> PyResult<(Array<'py>, Array<'py>)> {
    let py = b.py();
    let indptr = integers::<isize>(indptr, "indptr")?;
    let indices = integers::<isize>(indices, "indices")?;
    let (data, x, b) = (reals(data, "data")?, reals(x, "x")?, reals(b, "b")?);
    let ((k, n), (m, right_sides)) = (x.matrix("x")?, b.matrix("b")?);
    if n != right_sides {
        return Err(value_error(format!(
            "x and b must have the same number of columns, got {n} and {right_sides}"
        )));
    }
    indptr.check_len("indptr", m + 1)?;
    data.check_len("data", indices.len())?;
    let (indptr, indices) = (indptr.unsigned(), indices.unsigned());
    let (data, x, b) = (&data[..], &x[..], &b[..]);
    let (mut residual, mut sizes) = (Output::new(py, &[m, n])?, Output::new(py, &[m, n])?);
    let (r, s) = (residual.elements(), sizes.elements());
    let pairs = data.len().saturating_mul(n);
    run(py, pairs.saturating_add(b.len()).saturating_mul(4), || {
        check_csr(indptr, indices, k)?;
        rgsafemath_core::csr_dot2_residual(indptr, indices, data, x, b, m, n, r, Some(s));
        Ok(())
    })
    .map_err(|message: String| value_error(message))?;
    Ok((residual.finish()?, sizes.finish()?))
}

/// Fails if the parts of a CSR matrix with `columns` columns point outside of its elements.
fn check_csr(indptr: &[usize], indices: &[usize], columns: usize) -> Result<(), String> {
    let count = indices.len();
    if !indptr.is_sorted() || indptr.last().is_some_and(|&end| end > count) {
        return Err(format!(
            "indptr must not decrease or exceed the number of indices, {count}"
        ));
    }
    match indices.iter().max() {
        Some(&largest) if largest >= columns => Err(format!(
            "indices must be at least 0 and below {columns}, the number of rows of x, got {}",
            largest.cast_signed()
        )),
        _ => Ok(()),
    }
}

/// Writes the product of an `(m, k)` and a `(k, n)` matrix, given with `m`, `k` and `n`.
type Kernel<T> = fn(&[T], &[T], usize, usize, usize, &mut [f64]);

/// The product of the matrices `a` and `b` that `kernel` computes.
fn product<'py, T: Sync>(
    a: Numbers<'py, T>,
    b: Numbers<'py, T>,
    out: Option<&Bound<'py, PyAny>>,
    kernel: Kernel<T>,
) -> PyResult<Array<'py>> {
    let py = a.py();
    let sizes @ [m, k, n] = product_sizes(&a, &b)?;
    let (a, b) = (&a[..], &b[..]);
    let mut result = Output::place(py, out, &[m, n], &[addresses(a), addresses(b)])?;
    let product = result.elements();
    run(py, product_work(2, sizes), || {
        kernel(a, b, m, k, n, product)
    });
    result.finish()
}

/// The sizes `[m, k, n]` of the product of an `(m, k)` matrix `a` and a `(k, n)` matrix `b`.
fn product_sizes<T>(a: &Numbers<'_, T>, b: &Numbers<'_, T>) -> PyResult<[usize; 3]> {
    let ((m, k), (rows, n)) = (a.matrix("a")?, b.matrix("b")?);
    if rows != k {
        return Err(value_error(format!(
            "b must have as many rows as a has columns, {k}, got the shape ({rows}, {n})"
        )));
    }
    Ok([m, k, n])
}

fn ozaki_mode(certified: bool) -> OzakiMode {
    if certified {
        OzakiMode::Certified
    } else {
        OzakiMode::Accurate
    }
}

/// The Gram matrix and the sums of the columns that `kernel` computes.
fn gram<'py, T: Number + Send>(
    rows: &Bound<'py, PyAny>,
    kernel: impl FnOnce(&[u16], usize) -> Result<(Vec<T>, Vec<T>), OzakiError> + Send,
) -> PyResult<(Array<'py>, Vector<'py, T>)> {
    let py = rows.py();
    let rows = integers::<u16>(rows, "rows")?;
    let (count, columns) = rows.matrix("rows")?;
    check_memory(py, &[columns, columns])?;
    let rows = &rows[..];
    let work = product_work(1, [columns, count, columns]);
    let (gram, sums) = run(py, work, || kernel(rows, columns))
        .map_err(|err| value_error(format!("rows: {err}")))?;
    let gram = new_array(py, &[columns, columns], gram)?;
    Ok((gram, sums.into_pyarray(py)))
}
