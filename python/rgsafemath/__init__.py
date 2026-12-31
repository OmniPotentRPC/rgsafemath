"""Certified floating-point sums, products and functions for numbers and NumPy arrays.

Each function reads arrays, and whatever ``numpy.asarray`` accepts. A contiguous array of the
right dtype is read in place. The elementwise functions and the matrix products take ``out``, an
array for the result.

A long computation runs without the interpreter lock. As with the functions of NumPy, no other
thread may change an array while a function uses it.
"""

from types import BuiltinFunctionType as _Function

from ._rgsafemath import *  # noqa: F403
from ._rgsafemath import __all__ as __all__

# The functions belong to this package for `help`, for `pickle` and in a traceback.
for _name in __all__:
    if isinstance(globals()[_name], _Function):
        globals()[_name].__module__ = __name__
del _Function, _name
