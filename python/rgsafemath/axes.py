"""Axis bounds shared by the JAX operators and the Emscripten stand-in."""

from __future__ import annotations

import operator


def check_scalar_dot_axis(axis: int | tuple[int, ...] | None) -> None:
    """Axes a 0-d dot may name: ``None``, ``()``, ``-1``, and ``0``.

    ``operator.index`` accepts an index-like ``-1`` or ``0``.
    Any other index is out of bounds. This is the same rule the host
    ``repro_dot`` uses before it reduces a scalar.
    """
    # `axis == ()` is an empty array for a NumPy integer.
    # A JAX integer raises TypeError on that same comparison.
    if axis is None or (isinstance(axis, tuple) and len(axis) == 0):
        return
    try:
        index = operator.index(axis)
    except TypeError as exc:
        raise ValueError(f"repro_dot reduces exactly one axis, got {axis!r}") from exc
    if index not in (-1, 0):
        raise ValueError(f"axis {index} is out of bounds for array of dimension 0")


def normalize_axes(ndim: int, axis: int | tuple[int, ...] | None) -> tuple[int, ...]:
    """Unique axes in ``[-ndim, ndim)``.

    ``None`` selects every axis. A negative axis counts from the end.
    An index outside that range, or a repeated axis, raises ``ValueError``.
    """
    if axis is None:
        return tuple(range(ndim))
    raw = axis if isinstance(axis, tuple) else (axis,)
    axes = tuple(operator.index(item) for item in raw)
    for item in axes:
        if item < -ndim or item >= ndim:
            raise ValueError(f"axis {item} is out of bounds for array of dimension {ndim}")
    norm = tuple(item % ndim for item in axes)
    if len(set(norm)) != len(norm):
        raise ValueError(f"duplicate axis in {axis!r}")
    return norm
