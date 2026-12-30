"""rgsafemath kernels for arrays Pyodide already has.

Torch and JAX are not installed in Pyodide 314. These functions are what the
``torch_ops`` and ``jax_ops`` entry points call there. Reductions and dots are
binary64. Elementwise specials are evaluated in binary64 and rounded once to
float32 or float16 when that is the input dtype.
"""

from __future__ import annotations

import math

import numpy as np
from numpy.typing import ArrayLike

import rgsafemath as sm
from rgsafemath.axes import (
    check_scalar_dot_axis,
    empty_axis,
    expand_dims,
    moveaxis,
    normalize_axes,
    reduction_sum,
    reshape,
    scalar_dot_axis,
    scalar_dot_sum,
    transpose,
)


def _array(value) -> np.ndarray:
    data = getattr(value, "_array", None)
    if data is not None:
        return np.asarray(data)
    return np.asarray(value)


def _f64(value) -> np.ndarray:
    return np.asarray(_array(value), dtype=np.float64)


def _axes(ndim: int, axis) -> tuple[int, ...]:
    return normalize_axes(ndim, axis)


def _reduce_rows(values: np.ndarray, axis, keepdims: bool, row_fn) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    if empty_axis(axis):
        return values.copy()
    axes = _axes(values.ndim, axis)
    if values.ndim == 0:
        return np.asarray(row_fn(reshape(values, (1,))), dtype=np.float64)
    if not axes:
        return values.copy()
    keep = [index for index in range(values.ndim) if index not in set(axes)]
    moved = transpose(values, keep + list(axes))
    kept = tuple(values.shape[index] for index in keep)
    width = math.prod(values.shape[index] for index in axes)
    rows = np.ascontiguousarray(moved).reshape(math.prod(kept), width)
    out = np.empty(rows.shape[0], dtype=np.float64)
    for index in range(rows.shape[0]):
        out[index] = row_fn(rows[index])
    out = reshape(out, kept)
    if keepdims:
        for index in sorted(axes):
            out = expand_dims(out, index)
    return out


def _dot_rows(
    left: np.ndarray,
    right: np.ndarray,
    axis: int | tuple[int, ...] | None,
    keepdims: bool,
    row_fn,
) -> np.ndarray:
    left = np.asarray(left, dtype=np.float64)
    right = np.asarray(right, dtype=np.float64)
    if left.shape != right.shape:
        raise ValueError(f"dot operands differ: {left.shape} and {right.shape}")
    if left.ndim == 0:
        check_scalar_dot_axis(axis)
        return np.asarray(
            row_fn(reshape(left, (1,)), reshape(right, (1,))),
            dtype=np.float64,
        )
    chosen = normalize_axes(left.ndim, axis)
    if len(chosen) != 1:
        raise ValueError(f"dot axis must be one axis, got {axis!r}")
    axis = chosen[0]
    left_m = moveaxis(left, axis, -1)
    right_m = moveaxis(right, axis, -1)
    flat = (math.prod(left_m.shape[:-1]), left_m.shape[-1])
    left_rows = np.ascontiguousarray(left_m).reshape(flat)
    right_rows = np.ascontiguousarray(right_m).reshape(flat)
    out = np.empty(left_rows.shape[0], dtype=np.float64)
    for index in range(left_rows.shape[0]):
        out[index] = row_fn(left_rows[index], right_rows[index])
    out = reshape(out, left_m.shape[:-1])
    if keepdims:
        out = expand_dims(out, axis)
    return out


def _sum_kernel(mode: str):
    if mode == "repro":
        return sm.repro_sum
    if mode in ("accurate", "sum2"):
        return sm.sum2
    raise ValueError("mode must be 'repro', 'accurate', or 'native'")


def _dot_kernel(mode: str):
    if mode == "repro":
        return sm.repro_dot
    if mode in ("accurate", "dot2"):
        return sm.dot2
    raise ValueError("mode must be 'repro', 'accurate', or 'native'")


def jax_reduce(
    kind: str,
    values: ArrayLike,
    axis: int | tuple[int, ...] | None,
    keepdims: bool,
    mode: str,
) -> np.ndarray:
    if mode not in ("repro", "accurate", "native"):
        raise ValueError("mode must be 'repro', 'accurate', or 'native'")
    if mode == "native":
        data = _array(values)
        return reduction_sum(data, axis, keepdims, dtype=np.float64)
    if kind == "sum2" and mode == "repro":
        return jax_reduce("repro", values, axis, keepdims, "repro")
    if kind == "repro" and mode == "accurate":
        return jax_reduce("sum2", values, axis, keepdims, "accurate")
    kernel_mode = "repro" if kind == "repro" or mode == "repro" else "accurate"
    return _reduce_rows(_f64(values), axis, keepdims, _sum_kernel(kernel_mode))


def jax_dot(
    left: ArrayLike,
    right: ArrayLike,
    axis: int | tuple[int, ...] | None,
    keepdims: bool,
    mode: str,
) -> np.ndarray:
    left_raw = _array(left)
    right_raw = _array(right)
    left_f64 = np.asarray(left_raw, dtype=np.float64)
    right_f64 = np.asarray(right_raw, dtype=np.float64)
    if left_f64.shape != right_f64.shape:
        raise ValueError(f"dot operands differ: {left_f64.shape} and {right_f64.shape}")
    if left_f64.ndim == 0:
        axis = scalar_dot_axis(axis)
    if mode == "native":
        return scalar_dot_sum(
            left_raw * right_raw,
            axis,
            keepdims,
            dtype=np.float64,
        )
    return _dot_rows(left_f64, right_f64, axis, keepdims, _dot_kernel(mode))


def jax_erfcx(values: ArrayLike) -> np.ndarray:
    return sm.erfcx_certified_slice(_f64(values))


def jax_lambert_w0(values: ArrayLike) -> np.ndarray:
    data = _f64(values)
    out = np.empty(data.shape, dtype=np.float64)
    for index, item in enumerate(data.reshape(-1)):
        out.reshape(-1)[index] = sm.lambert_w0_certified(float(item))
    return out


def jax_log_sum_exp(values: ArrayLike) -> np.ndarray:
    return np.asarray(sm.log_sum_exp_certified(_f64(values).reshape(-1)), dtype=np.float64)


def jax_ozaki2_matmul(left: ArrayLike, right: ArrayLike) -> np.ndarray:
    value, _bound = sm.ozaki2_gemm(_f64(left), _f64(right), certified=False)
    return value


def jax_matmul(left: ArrayLike, right: ArrayLike, mode: str) -> np.ndarray:
    if mode == "native":
        return np.matmul(_array(left), _array(right))
    if mode not in ("repro", "accurate"):
        raise ValueError("mode must be 'repro', 'accurate', or 'native'")
    return jax_ozaki2_matmul(left, right)


def _complex_parts(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    return np.asarray(values.real, dtype=np.float64), np.asarray(values.imag, dtype=np.float64)


def _bilinear_sum(values: np.ndarray, kernel) -> complex:
    real, imag = _complex_parts(values.reshape(-1))
    return complex(kernel(real), kernel(imag))


def _bilinear_dot(left: np.ndarray, right: np.ndarray, kernel) -> complex:
    left_r, left_i = _complex_parts(left.reshape(-1))
    right_r, right_i = _complex_parts(right.reshape(-1))
    real = kernel(np.concatenate((left_r, left_i)), np.concatenate((right_r, -right_i)))
    imag = kernel(np.concatenate((left_r, left_i)), np.concatenate((right_i, right_r)))
    return complex(real, imag)


def _round_like(values: np.ndarray, source) -> np.ndarray:
    dtype = _array(source).dtype
    if dtype == np.float32:
        return values.astype(np.float32)
    if dtype == np.float16:
        return values.astype(np.float16)
    return values


def torch_reduction(values: ArrayLike, kind: str) -> np.ndarray:
    data = _array(values)
    kernel = sm.repro_sum if kind == "repro" else sm.sum2
    if kind == "log_sum_exp":
        kernel = sm.log_sum_exp_certified
    if np.iscomplexobj(data):
        if kind == "log_sum_exp":
            raise TypeError("log_sum_exp does not accept complex values")
        return np.asarray(_bilinear_sum(data, kernel), dtype=np.complex128)
    return np.asarray(kernel(np.asarray(data, dtype=np.float64).reshape(-1)), dtype=np.float64)


def torch_dot(left: ArrayLike, right: ArrayLike, kind: str) -> np.ndarray:
    a = _array(left)
    b = _array(right)
    kernel = sm.repro_dot if kind == "repro" else sm.dot2
    if np.iscomplexobj(a) or np.iscomplexobj(b):
        return np.asarray(_bilinear_dot(a, b, kernel), dtype=np.complex128)
    return np.asarray(
        kernel(
            np.asarray(a, dtype=np.float64).reshape(-1), np.asarray(b, dtype=np.float64).reshape(-1)
        ),
        dtype=np.float64,
    )


def torch_erfcx(values: ArrayLike) -> np.ndarray:
    data = _f64(values)
    return _round_like(sm.erfcx_certified_slice(data), values)


def torch_erfcx_deriv(values: ArrayLike, current: ArrayLike) -> np.ndarray:
    return _round_like(sm.erfcx_deriv_slice(_f64(values), _f64(current)), values)


def torch_lambert_w0(values: ArrayLike) -> np.ndarray:
    return _round_like(jax_lambert_w0(values), values)


def torch_ozaki2_matmul(left: ArrayLike, right: ArrayLike) -> np.ndarray:
    return jax_ozaki2_matmul(left, right)


def torch_gemm_exact_residual(left: ArrayLike, right: ArrayLike, target: ArrayLike) -> np.ndarray:
    return sm.gemm_exact_residual(_f64(left), _f64(right), _f64(target))


def torch_mean2(values: ArrayLike) -> np.ndarray:
    """Compensated mean. A complex value averages each half."""
    data = _array(values)
    if np.iscomplexobj(data):
        real = sm.mean2(np.asarray(data.real, dtype=np.float64).reshape(-1))
        imag = sm.mean2(np.asarray(data.imag, dtype=np.float64).reshape(-1))
        return np.asarray(complex(real, imag), dtype=np.complex128)
    flat = np.asarray(data, dtype=np.float64).reshape(-1)
    return np.asarray(sm.mean2(flat), dtype=np.float64)


def torch_mean2_by(values: ArrayLike, count: ArrayLike) -> np.ndarray:
    """``mean2`` with the caller's divisor."""
    flat = _f64(values).reshape(-1)
    divisor = float(np.asarray(_array(count), dtype=np.float64).reshape(-1)[0])
    return np.asarray(sm.mean2_by(flat, divisor), dtype=np.float64)


def torch_sum2_dim(values: ArrayLike, dim: int, keepdim: bool) -> np.ndarray:
    return _reduce_rows(_f64(values), dim, keepdim, sm.sum2)


def torch_mean2_dim(values: ArrayLike, dim: int, keepdim: bool) -> np.ndarray:
    return _reduce_rows(_f64(values), dim, keepdim, sm.mean2)


def torch_log_sum_exp_dim(values: ArrayLike, dim: int, keepdim: bool) -> np.ndarray:
    return _reduce_rows(_f64(values), dim, keepdim, sm.log_sum_exp_certified)


def torch_log_softmax_dim(values: ArrayLike, dim: int) -> np.ndarray:
    """Log-softmax along one axis. Each row matches ``log_softmax_rows``."""
    data = _f64(values)
    axis = normalize_axes(data.ndim, dim)[0]
    moved = moveaxis(data, axis, -1)
    rows = np.ascontiguousarray(moved).reshape(-1, moved.shape[-1])
    soft = sm.log_softmax_rows(rows).reshape(moved.shape)
    return moveaxis(soft, -1, axis)


def torch_dot2_dim(left: ArrayLike, right: ArrayLike, dim: int) -> np.ndarray:
    return _dot_rows(_f64(left), _f64(right), dim, False, sm.dot2)


def torch_repro_dot_rows(left: ArrayLike, right: ArrayLike) -> np.ndarray:
    """One ``repro_dot`` per row of two matrices that share a shape."""
    a = np.ascontiguousarray(_f64(left))
    b = np.ascontiguousarray(_f64(right))
    if a.shape != b.shape:
        raise ValueError(f"repro_dot rows differ: {a.shape} and {b.shape}")
    if a.ndim == 1:
        a = a.reshape(1, -1)
        b = b.reshape(1, -1)
    return sm.repro_dot_rows(a.reshape(-1, a.shape[-1]), b.reshape(-1, b.shape[-1]))


def torch_broadcast_dim(values: ArrayLike, dim: int, size: int) -> np.ndarray:
    """Copy ``values`` with one axis repeated out to ``size``."""
    data = np.array(_array(values), copy=True)
    axis = dim if dim >= 0 else data.ndim + dim
    if data.shape[axis] == size:
        return data
    if data.shape[axis] != 1:
        raise ValueError(
            f"broadcast_dim needs size 1 or {size} on axis {axis}, got {data.shape[axis]}"
        )
    return np.repeat(data, size, axis=axis)


def torch_log1mexp(values: ArrayLike) -> np.ndarray:
    data = _f64(values)
    return sm.log1mexp_slice(data.reshape(-1)).reshape(data.shape)


def torch_sigmoid(values: ArrayLike) -> np.ndarray:
    data = _f64(values)
    out = sm.sigmoid_certified_slice(data.reshape(-1)).reshape(data.shape)
    return _round_like(out, values)


def torch_log_sigmoid(values: ArrayLike) -> np.ndarray:
    data = _f64(values)
    flat = data.reshape(-1)
    out = np.empty(flat.shape, dtype=np.float64)
    for index, value in enumerate(flat):
        out[index] = sm.log_sigmoid_certified(float(value))
    return _round_like(out.reshape(data.shape), values)


def sum2_grad(grad: ArrayLike, shape: tuple[int, ...]) -> np.ndarray:
    return np.broadcast_to(np.asarray(grad, dtype=np.float64), shape).copy()


def dot2_grad(grad: ArrayLike, other: ArrayLike) -> np.ndarray:
    return np.asarray(grad, dtype=np.float64) * _f64(other)
