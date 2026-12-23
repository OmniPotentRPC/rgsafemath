"""A Torch stand-in for the Emscripten import of the adapter modules.

Pyodide 314 has no Torch wheel. The real package is left untouched on every
other platform. On Emscripten this module is installed as ``torch`` before
those imports, so ``import rgsafemath.torch_autograd`` and
``import rgsafemath.torch_contract`` load. Numeric work goes through
``wasm_kernels`` and does not call this stand-in.
"""

from __future__ import annotations

import sys
import types

import numpy as np


class dtype:
    def __init__(self, name: str, complex_: bool, itemsize: int) -> None:
        self.name = name
        self.is_complex = complex_
        self.itemsize = itemsize

    def __repr__(self) -> str:
        return f"torch.{self.name}"

    def __eq__(self, other: object) -> bool:
        return isinstance(other, dtype) and self.name == other.name

    def __hash__(self) -> int:
        return hash(self.name)


class device:
    def __init__(self, kind: str = "cpu") -> None:
        self.type = kind

    def __repr__(self) -> str:
        return f"device(type='{self.type}')"


class Tensor:
    def __init__(self, data, dtype_=None, device_=None, requires_grad: bool = False) -> None:
        self._array = np.asarray(data)
        self.dtype = dtype_ if dtype_ is not None else float64
        self.device = device_ if device_ is not None else device("cpu")
        self.requires_grad = requires_grad
        self.shape = self._array.shape
        self.ndim = self._array.ndim

    def numel(self) -> int:
        return int(self._array.size)

    def numpy(self) -> np.ndarray:
        return self._array

    def __array__(self, dtype=None):
        if dtype is None:
            return self._array
        return np.asarray(self._array, dtype=dtype)


float16 = dtype("float16", False, 2)
bfloat16 = dtype("bfloat16", False, 2)
float32 = dtype("float32", False, 4)
float64 = dtype("float64", False, 8)
complex64 = dtype("complex64", True, 8)
complex128 = dtype("complex128", True, 16)
sparse_coo = dtype("sparse_coo", False, 0)
sparse_csr = dtype("sparse_csr", False, 0)
sparse_csc = dtype("sparse_csc", False, 0)
sparse_bsr = dtype("sparse_bsr", False, 0)
sparse_bsc = dtype("sparse_bsc", False, 0)


def _identity(fn):
    return fn


def install() -> None:
    """Install the stand-in. A second call, and every non-Emscripten call, does nothing."""
    if sys.platform != "emscripten":
        return
    current = sys.modules.get("torch")
    if current is not None and getattr(current, "_rgsafemath_wasm_shim", False):
        return
    module = types.ModuleType("torch")
    module._rgsafemath_wasm_shim = True
    module.dtype = dtype
    module.Tensor = Tensor
    module.device = device
    module.float16 = float16
    module.bfloat16 = bfloat16
    module.float32 = float32
    module.float64 = float64
    module.complex64 = complex64
    module.complex128 = complex128
    module.sparse_coo = sparse_coo
    module.sparse_csr = sparse_csr
    module.sparse_csc = sparse_csc
    module.sparse_bsr = sparse_bsr
    module.sparse_bsc = sparse_bsc

    autograd = types.ModuleType("torch.autograd")
    forward_ad = types.ModuleType("torch.autograd.forward_ad")
    autograd.forward_ad = forward_ad
    module.autograd = autograd

    functorch_utils = types.ModuleType("torch._functorch.utils")
    functorch_utils.enable_single_level_autograd_function = _identity
    functorch = types.ModuleType("torch._functorch")
    functorch.utils = functorch_utils

    library_autograd = types.ModuleType("torch._library.autograd")
    library_autograd.make_autograd_impl = lambda *_args, **_kwargs: _identity
    library = types.ModuleType("torch._library")
    library.autograd = library_autograd
    private = types.ModuleType("torch._C")
    private._functorch = types.SimpleNamespace()
    module._C = private
    module._functorch = functorch
    module._library = library
    module.library = types.SimpleNamespace(
        custom_op=lambda *_args, **_kwargs: _identity,
        register_fake=lambda *_args, **_kwargs: None,
        register_autograd=lambda *_args, **_kwargs: None,
        register_vmap=lambda *_args, **_kwargs: None,
    )

    sys.modules["torch"] = module
    sys.modules["torch.autograd"] = autograd
    sys.modules["torch.autograd.forward_ad"] = forward_ad
    sys.modules["torch._functorch"] = functorch
    sys.modules["torch._functorch.utils"] = functorch_utils
    sys.modules["torch._library"] = library
    sys.modules["torch._library.autograd"] = library_autograd
    sys.modules["torch._C"] = private
