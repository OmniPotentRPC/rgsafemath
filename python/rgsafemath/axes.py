"""Axis handling for the Python array consumers.

One owner reads every axis and applies reshape, moveaxis, transpose,
expand_dims, and the native sum through the array's Array API namespace.
NumPy, JAX, and Torch integers are index-like values, not separate branches.
"""

from __future__ import annotations

import operator
import sys
from types import ModuleType
from typing import Any

_NAMESPACE_OPS = ("sum", "reshape", "moveaxis", "transpose", "expand_dims")


def array_namespace(array: object) -> ModuleType:
    """Namespace of an array the caller already converted.

    ``__array_namespace__`` is that namespace. When the converted array has
    no such method, its module is the namespace.
    """
    get_ns = getattr(array, "__array_namespace__", None)
    if callable(get_ns):
        return get_ns()
    module = sys.modules.get(type(array).__module__)
    if module is not None and all(callable(getattr(module, name, None)) for name in _NAMESPACE_OPS):
        return module
    raise TypeError("the array does not provide __array_namespace__")


def resolve_axis(axis: int | tuple[int, ...] | None) -> int | tuple[int, ...] | None:
    """Read an axis once.

    ``None`` means every axis. An empty tuple means no axis. Any other
    axis is an index-like integer, or a tuple of them.
    """
    # Do not compare the axis with ``==`` before this conversion.
    if axis is None:
        return None
    if isinstance(axis, tuple):
        if len(axis) == 0:
            return ()
        return tuple(operator.index(item) for item in axis)
    return operator.index(axis)


def empty_axis(axis: int | tuple[int, ...] | None) -> bool:
    """True when a reduction was given an empty tuple.

    An empty tuple means no axis, at every rank, including a 0-d array.
    The array stays as it is. This does not call ``operator.index`` and
    does not compare the axis with ``==``.
    """
    return isinstance(axis, tuple) and len(axis) == 0


def check_scalar_dot_axis(axis: int | tuple[int, ...] | None) -> None:
    """Axes a 0-d dot may name: ``None``, ``()``, ``-1``, and ``0``.

    The Array API sum allows an axis in ``[-N, N)``. On a 0-d array that
    interval is empty, so ``-1`` and ``0`` are not legal sum axes. This
    wider rule still accepts them. The native sum then uses ``axis=None``.
    """
    if axis is None or (isinstance(axis, tuple) and len(axis) == 0):
        return
    try:
        index = operator.index(axis)
    except TypeError as exc:
        raise ValueError(f"repro_dot reduces exactly one axis, got {axis!r}") from exc
    if index not in (-1, 0):
        raise ValueError(f"axis {index} is out of bounds for array of dimension 0")


def scalar_dot_axis(axis: int | tuple[int, ...] | None) -> None:
    """Read a 0-d dot axis once and return the sum axis.

    The owner consumes the index-like value here. ``None`` is the recorded
    0-d sum axis and does not call ``operator.index`` again.
    """
    check_scalar_dot_axis(axis)
    return None


def normalize_axes(ndim: int, axis: int | tuple[int, ...] | None) -> tuple[int, ...]:
    """Unique axes in ``[-ndim, ndim)``.

    ``None`` selects every axis. A negative axis counts from the end.
    An index outside that range, or a repeated axis, raises ``ValueError``.
    """
    resolved = resolve_axis(axis)
    if resolved is None:
        return tuple(range(ndim))
    axes = resolved if isinstance(resolved, tuple) else (resolved,)
    for item in axes:
        if item < -ndim or item >= ndim:
            raise ValueError(f"axis {item} is out of bounds for array of dimension {ndim}")
    norm = tuple(item % ndim for item in axes)
    if len(set(norm)) != len(norm):
        raise ValueError(f"duplicate axis in {axis!r}")
    return norm


def reshape(array: object, shape: tuple[int, ...]) -> Any:
    """Reshape through the array's namespace."""
    return array_namespace(array).reshape(array, shape)


def moveaxis(array: object, source: int, destination: int) -> Any:
    """Move one axis through the array's namespace."""
    return array_namespace(array).moveaxis(array, source, destination)


def transpose(array: object, axes: tuple[int, ...] | list[int]) -> Any:
    """Permute axes through the array's namespace."""
    return array_namespace(array).transpose(array, axes)


def expand_dims(array: object, axis: int | tuple[int, ...]) -> Any:
    """Insert axes through the array's namespace."""
    return array_namespace(array).expand_dims(array, axis=axis)


def _namespace_sum(array: object, axis, keepdims: bool, dtype):
    xp = array_namespace(array)
    if dtype is None:
        return xp.sum(array, axis=axis, keepdims=keepdims)
    return xp.sum(array, axis=axis, keepdims=keepdims, dtype=dtype)


def reduction_sum(
    array: object, axis: int | tuple[int, ...] | None, keepdims: bool = False, *, dtype: Any = None
) -> Any:
    """Native reduction. The shared axis owner checks the bounds first."""
    resolved = resolve_axis(axis)
    normalize_axes(array.ndim, resolved)
    return _namespace_sum(array, resolved, keepdims, dtype)


def scalar_dot_sum(
    array: object, axis: int | tuple[int, ...] | None, keepdims: bool = False, *, dtype: Any = None
) -> Any:
    """Native dot reduction.

    A 0-d product keeps the wider axis rule, then sums every axis.
    ``-1`` and ``0`` are outside the Array API interval ``[-0, 0)``.
    An array of rank 1 or more forwards the axis that ``resolve_axis`` read.
    """
    resolved = scalar_dot_axis(axis) if array.ndim == 0 else resolve_axis(axis)
    return _namespace_sum(array, resolved, keepdims, dtype)
