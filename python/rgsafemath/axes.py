"""Axis bounds shared by the JAX operators and the Emscripten stand-in."""

from __future__ import annotations

import operator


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
