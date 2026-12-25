"""Device-contract-enforced PyTorch custom operators (`rgsafemath::*`) with
FakeTensor meta-kernels, exact certified autograd backward passes, zero-copy
DLPack CPU execution, optional device-resident CUDA kernels, and
`torch.compile(fullgraph=True)` support.

Device contract:
- Silent host transfers (`.cpu()`) are strictly forbidden. Passing a non-CPU
  tensor to an operator without a registered native backend for that device
  raises `DeviceContractError` (a `NotImplementedError` subclass).
- When `librgsafemath_cuda_ops.so` is registered (via `register_cuda_ops(...)`
  or `RGSAFEMATH_CUDA_OPS_LIB`), `repro_sum`, `sum2`, `dot2`, `erfcx`, and
  `erfcx_deriv` execute directly on the active CUDA stream with zero host
  copies and bit-exact CPU/GPU parity on `repro_sum`.
- Set `RGSAFEMATH_STABLE_LIB` to `librgsafemath_stable.so` before import to
  let that optional library own the schemas. The public functions still apply
  the dtype policy, then call the C++ kernels. Unset, this module registers
  Python custom ops and does not need a C++ compiler.
"""

from __future__ import annotations

import ctypes
import math
import os
import pathlib
import sys

import numpy as np

import rgsafemath as _sm
from rgsafemath import wasm_kernels as _wk
from rgsafemath._platform import refuse_cuda_stable_library, require_gpu

# Pyodide does not ship Torch. The CUDA entry point still has to import,
# and it raises before any library search. The schema bindings below need Torch.
# On Emscripten the operators below compute with rgsafemath kernels on the
# arrays the caller already has. A stand-in ``torch`` lets the adapter modules import.
_WASM = sys.platform == "emscripten"
if _WASM:
    from rgsafemath.wasm_torch import install as _install_torch_shim

    _install_torch_shim()
    import torch

    from rgsafemath.torch_contract import DTYPE_POLICY, DeviceContractError
else:
    import torch

    from rgsafemath import torch_autograd as _rgs_autograd
    from rgsafemath.torch_contract import (
        DTYPE_POLICY,
        DeviceContractError,
        check_tensors,
        install_tensor_kind_hooks,
        prepare_compute,
        reduction_dtype,
    )

    # Patched before register_autograd so torch.func sees setup_context and jvp.
    _rgs_autograd.install()

_STABLE_LOADED = False
_STABLE_HAS_CUDA = False
_STABLE_LIB_PATH: str | None = None


def stable_library_loaded() -> bool:
    """True when ``RGSAFEMATH_STABLE_LIB`` registered the C++ kernels."""
    return _STABLE_LOADED


def stable_cuda_compiled() -> bool:
    """True when that library contains the CUDA launchers."""
    return _STABLE_HAS_CUDA


def stable_library_path() -> str | None:
    """Filesystem path of the loaded stable library, if any."""
    return _STABLE_LIB_PATH


def _load_stable_library() -> None:
    """Load the optional stable library before any Python schema registration.

    A missing variable is the pip-without-a-compiler path.
    A variable that does not name a file is an error.
    """
    global _STABLE_LOADED, _STABLE_HAS_CUDA, _STABLE_LIB_PATH
    env_path = os.environ.get("RGSAFEMATH_STABLE_LIB")
    if not env_path:
        return
    path = pathlib.Path(env_path)
    if not path.is_file():
        raise FileNotFoundError(f"RGSAFEMATH_STABLE_LIB={env_path} is not a file")
    resolved = str(path.resolve())
    if _WASM:
        lib = ctypes.CDLL(resolved)
        lib.rgsafemath_stable_cuda_compiled.restype = ctypes.c_int
        lib.rgsafemath_stable_cuda_compiled.argtypes = []
        refuse_cuda_stable_library(int(lib.rgsafemath_stable_cuda_compiled()) != 0)
        return
    torch.ops.load_library(resolved)
    lib = ctypes.CDLL(resolved)
    lib.rgsafemath_stable_cuda_compiled.restype = ctypes.c_int
    lib.rgsafemath_stable_cuda_compiled.argtypes = []
    _STABLE_HAS_CUDA = int(lib.rgsafemath_stable_cuda_compiled()) != 0
    refuse_cuda_stable_library(_STABLE_HAS_CUDA)
    _STABLE_LIB_PATH = resolved
    _STABLE_LOADED = True


def _define_op(qualname: str):
    """Register a Python custom op only when the C++ library did not."""
    if _WASM or _STABLE_LOADED:

        def _keep(fn):
            return fn

        return _keep
    return torch.library.custom_op(qualname, mutates_args=())


def _register_fake(op, qualname: str):
    if _WASM:

        def _deco(fn):
            return fn

        return _deco
    if _STABLE_LOADED:

        def _deco(fn):
            torch.library.register_fake(qualname, fn)
            return fn

        return _deco
    return op.register_fake


def _register_autograd(op, qualname: str, backward, setup_context) -> None:
    if _WASM:
        return
    if _STABLE_LOADED:
        torch.library.register_autograd(qualname, backward, setup_context=setup_context)
        return
    op.register_autograd(backward, setup_context=setup_context)


def _register_vmap(op, qualname: str, fn) -> None:
    if _WASM:
        return
    torch.library.register_vmap(qualname if _STABLE_LOADED else op, fn)


def _stable_op(name: str):
    return getattr(torch.ops.rgsafemath, name)


_load_stable_library()

_INV_SQRT_PI = 1.0 / math.sqrt(math.pi)
# From x = 10 on, erfcx'(x) = -(c_0 - c_1 t + c_2 t^2 - ...) t / sqrt(pi) with t = 1 / x^2 and
# c_k = (2k + 1)!! / 2^k. These are (2k + 2) c_k, the coefficients of the second derivative.
_ERFCX_DERIV2_SERIES = tuple(
    (2 * k + 2) * math.prod(range(1, 2 * k + 2, 2)) / 2**k for k in range(17)
)

_CUDA_LIB: ctypes.CDLL | None = None


def register_cuda_ops(lib_path: str | os.PathLike | None = None) -> str:
    """Load `librgsafemath_cuda_ops.so` for zero-host-copy CUDA execution.

    WebAssembly raises ``RuntimeError`` before the search. CUDA and HIP are
    not compiled into that build.
    """
    require_gpu("CUDA")
    global _CUDA_LIB
    if lib_path is None:
        lib_path = os.environ.get("RGSAFEMATH_CUDA_OPS_LIB")
    if lib_path is None:
        candidate = pathlib.Path(__file__).resolve().parent / "librgsafemath_cuda_ops.so"
        if candidate.is_file():
            lib_path = candidate
    if lib_path is None:
        raise FileNotFoundError(
            "Provide lib_path or set RGSAFEMATH_CUDA_OPS_LIB to librgsafemath_cuda_ops.so"
        )
    resolved = str(pathlib.Path(lib_path).resolve())
    lib = ctypes.CDLL(resolved)

    lib.rgsafemath_cuda_repro_sum_f64.argtypes = [
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_void_p,
        ctypes.c_void_p,
    ]
    lib.rgsafemath_cuda_repro_sum_f64.restype = ctypes.c_int

    lib.rgsafemath_cuda_sum2_f64.argtypes = [
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_void_p,
        ctypes.c_void_p,
    ]
    lib.rgsafemath_cuda_sum2_f64.restype = ctypes.c_int

    lib.rgsafemath_cuda_dot2_f64.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_void_p,
        ctypes.c_void_p,
    ]
    lib.rgsafemath_cuda_dot2_f64.restype = ctypes.c_int

    lib.rgsafemath_cuda_erfcx_f64.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_void_p,
    ]
    lib.rgsafemath_cuda_erfcx_f64.restype = ctypes.c_int

    lib.rgsafemath_cuda_erfcx_deriv_f64.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_void_p,
    ]
    lib.rgsafemath_cuda_erfcx_deriv_f64.restype = ctypes.c_int

    _bind_optional(
        lib,
        "rgsafemath_cuda_repro_dot_f64",
        [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.c_void_p,
            ctypes.c_void_p,
        ],
    )
    _bind_optional(
        lib,
        "rgsafemath_cuda_repro_sum_rows_f64",
        [
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.c_size_t,
            ctypes.c_void_p,
            ctypes.c_void_p,
        ],
    )
    _bind_optional(
        lib,
        "rgsafemath_cuda_sum2_rows_f64",
        [
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.c_size_t,
            ctypes.c_void_p,
            ctypes.c_void_p,
        ],
    )
    _bind_optional(
        lib,
        "rgsafemath_cuda_dot2_rows_f64",
        [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.c_size_t,
            ctypes.c_void_p,
            ctypes.c_void_p,
        ],
    )
    _bind_optional(
        lib,
        "rgsafemath_cuda_repro_dot_rows_f64",
        [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.c_size_t,
            ctypes.c_void_p,
            ctypes.c_void_p,
        ],
    )

    _CUDA_LIB = lib
    return resolved


def _bind_optional(lib: ctypes.CDLL, name: str, argtypes: list) -> None:
    fn = getattr(lib, name, None)
    if fn is None:
        return
    fn.argtypes = argtypes
    fn.restype = ctypes.c_int


def _cuda_symbol(lib: ctypes.CDLL, name: str, op_name: str):
    fn = getattr(lib, name, None)
    if fn is None:
        raise DeviceContractError(
            f"rgsafemath::{op_name} has no native CUDA entry '{name}'. "
            "Silent host copies are forbidden."
        )
    return fn


def _get_cuda_lib(op_name: str, device: torch.device) -> ctypes.CDLL:
    global _CUDA_LIB
    if _CUDA_LIB is None:
        env_path = os.environ.get("RGSAFEMATH_CUDA_OPS_LIB")
        if env_path and pathlib.Path(env_path).is_file():
            register_cuda_ops(env_path)
    if _CUDA_LIB is None:
        raise DeviceContractError(
            f"rgsafemath::{op_name} received tensor on '{device}', but no native CUDA "
            "kernel library is registered. Call register_cuda_ops(...) or move inputs "
            "explicitly; silent host copies (.cpu()) are forbidden."
        )
    return _CUDA_LIB


def _require_cpu(x: torch.Tensor, op_name: str) -> None:
    if x.device.type != "cpu":
        raise DeviceContractError(
            f"rgsafemath::{op_name} currently supports CPU tensors only (got '{x.device}'). "
            "Silent host copies (.cpu()) are forbidden."
        )


def _require_same_device(x: torch.Tensor, y: torch.Tensor, op_name: str) -> None:
    if x.device != y.device:
        raise ValueError(
            f"rgsafemath::{op_name} requires inputs on the same device "
            f"(got '{x.device}' and '{y.device}')"
        )


def _route(
    tensors: tuple[torch.Tensor, ...],
    op_name: str,
    *,
    cuda_ok: bool,
) -> str:
    """Kind, device, and dtype checks shared by eager ops and fake kernels.

    A non-float64 CUDA tensor on a CUDA kernel raises ``TypeError`` before
    ``_get_cuda_lib``.
    A CPU-only op raises ``DeviceContractError`` and does not call it.
    """
    route = check_tensors(tensors, op_name, cuda_ok=cuda_ok)
    if route == "cuda" and not (_STABLE_LOADED and _STABLE_HAS_CUDA):
        _get_cuda_lib(op_name, tensors[0].device)
    return route


def _require_matmul_2d(
    a: torch.Tensor,
    b: torch.Tensor,
    op_name: str,
    c: torch.Tensor | None = None,
) -> None:
    """Rank and contraction checks used by both the eager op and its fake kernel."""
    tensors = (a, b) if c is None else (a, b, c)
    if any(t.ndim != 2 for t in tensors):
        got = ", ".join(str(tuple(t.shape)) for t in tensors)
        raise ValueError(f"rgsafemath::{op_name} expects 2D inputs, got {got}")
    if a.shape[1] != b.shape[0]:
        raise ValueError(
            f"rgsafemath::{op_name} contract dimension mismatch: "
            f"{tuple(a.shape)} vs {tuple(b.shape)}"
        )
    if c is not None and tuple(c.shape) != (a.shape[0], b.shape[1]):
        raise ValueError(
            f"rgsafemath::{op_name} residual shape mismatch: "
            f"expected {(a.shape[0], b.shape[1])}, got {tuple(c.shape)}"
        )


def _check_cuda_rc(rc: int, op_name: str) -> None:
    if rc != 0:
        raise RuntimeError(f"rgsafemath CUDA kernel '{op_name}' failed with cudaError {rc}")


def _dlpack_array(tensor: torch.Tensor) -> np.ndarray:
    """Zero-copy CPU view. Caller must already have rejected non-CPU devices."""
    return np.from_dlpack(tensor.detach().contiguous())


def _real_scalar(value: float, device: torch.device) -> torch.Tensor:
    return torch.tensor(value, dtype=torch.float64, device=device)


def _complex_scalar(real: float, imag: float, device: torch.device) -> torch.Tensor:
    return torch.tensor(complex(real, imag), dtype=torch.complex128, device=device)


def _complex_sum(storage: torch.Tensor, kernel) -> torch.Tensor:
    real = kernel(storage.real.contiguous())
    imag = kernel(storage.imag.contiguous())
    return _complex_scalar(real, imag, storage.device)


def _complex_dot(x: torch.Tensor, y: torch.Tensor, kernel) -> torch.Tensor:
    """Bilinear ``x*y`` in one reduction. Separate halves drop a cancelled unit."""
    xr = x.real.contiguous().reshape(-1)
    xi = x.imag.contiguous().reshape(-1)
    yr = y.real.contiguous().reshape(-1)
    yi = y.imag.contiguous().reshape(-1)
    real = kernel(torch.cat((xr, xi)), torch.cat((yr, -yi)))
    imag = kernel(torch.cat((xr, xi)), torch.cat((yi, yr)))
    return _complex_scalar(real, imag, x.device)


def _promote_real(storage: torch.Tensor) -> torch.Tensor:
    if storage.dtype == torch.float64:
        return storage
    return storage.to(dtype=torch.float64)


def _stable_real_args(*tensors: torch.Tensor) -> tuple[torch.Tensor, ...]:
    """Promote to float64 for the C++ kernels, keeping bfloat16 sums native."""
    return tuple(_promote_real(tensor).contiguous() for tensor in tensors)


def _prepare(tensor: torch.Tensor, op_name: str, *, zero_short_circuit: bool):
    """Storage for a kernel. The stable path keeps the autograd edge."""
    return prepare_compute(
        tensor,
        op_name,
        zero_short_circuit=zero_short_circuit,
        detach=not _STABLE_LOADED,
    )


def _stable_reduction(name: str, storage: torch.Tensor) -> torch.Tensor:
    if storage.dtype.is_complex:
        real = _stable_op(name)(_promote_real(storage.real).contiguous())
        imag = _stable_op(name)(_promote_real(storage.imag).contiguous())
        return torch.complex(real, imag)
    if storage.dtype == torch.bfloat16 and name in {"sum2", "repro_sum"}:
        return _stable_op(name)(storage.contiguous())
    return _stable_op(name)(_promote_real(storage).contiguous())


def _stable_dot(name: str, left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
    if left.dtype.is_complex:
        op = _stable_op(name)
        xr = left.real.contiguous().reshape(-1)
        xi = left.imag.contiguous().reshape(-1)
        yr = right.real.contiguous().reshape(-1)
        yi = right.imag.contiguous().reshape(-1)
        real = op(*_stable_real_args(torch.cat((xr, xi)), torch.cat((yr, -yi))))
        imag = op(*_stable_real_args(torch.cat((xr, xi)), torch.cat((yi, yr))))
        return torch.complex(real, imag)
    return _stable_op(name)(*_stable_real_args(left, right))


def _cast_stable(out: torch.Tensor, source: torch.Tensor) -> torch.Tensor:
    """Round one float64 special-function result back to the input dtype."""
    if source.dtype == torch.float64:
        return out
    return out.to(dtype=source.dtype)


def _cpu_unary(origin: torch.Tensor, storage: torch.Tensor, kernel) -> torch.Tensor:
    if storage.dtype.is_complex:
        return _complex_sum(storage, kernel)
    return _real_scalar(float(kernel(storage)), origin.device)


def _cpu_binary(
    origin: torch.Tensor,
    left: torch.Tensor,
    right: torch.Tensor,
    kernel,
) -> torch.Tensor:
    if left.dtype.is_complex:
        return _complex_dot(left, right, kernel)
    return _real_scalar(float(kernel(left, right)), origin.device)


def _cast_special(out: np.ndarray, source: torch.Tensor) -> torch.Tensor:
    """Keep a float64 elementwise result; round every other real dtype once."""
    # ascontiguousarray promotes a 0-d array to shape (1,).
    tensor = torch.from_numpy(np.ascontiguousarray(out, dtype=np.float64)).reshape(source.shape)
    if source.dtype == torch.float64:
        return tensor.to(device=source.device)
    return tensor.to(dtype=source.dtype)


def _stable_dense_zero(tensor: torch.Tensor) -> torch.Tensor:
    """Dense zeros that still backpropagate into a ZeroTensor.

    The C++ kernel must not read the null storage.
    Adding a real zero tensor keeps the autograd edge and a valid pointer.
    """
    return torch.zeros(tensor.shape, dtype=tensor.dtype, device=tensor.device) + tensor


def _lse_of_zeros(numel: int) -> float:
    """log_sum_exp of numel zeros, without reading a ZeroTensor pointer."""
    if numel <= 0:
        return float("-inf")
    if numel <= 8192:
        return float(_sm.log_sum_exp_certified(np.zeros(numel, dtype=np.float64)))
    return math.log(numel)


def _resolve_live(tensor: torch.Tensor) -> torch.Tensor:
    """Resolve conj and neg bits without detaching the autograd edge."""
    if torch.is_conj(tensor):
        tensor = torch.resolve_conj(tensor)
    if torch.is_neg(tensor):
        tensor = torch.resolve_neg(tensor)
    return tensor.contiguous()


def _bilinear_pullback(grad_output: torch.Tensor, other: torch.Tensor) -> torch.Tensor:
    """Wirtinger pullback ``grad * conj(other)`` of a bilinear product."""
    math_other = _resolve_live(other)
    if other.dtype == torch.float64:
        grad = grad_output.to(device=other.device, dtype=torch.float64)
        return grad * math_other.conj()
    if other.dtype == torch.complex128:
        grad = grad_output.to(device=other.device, dtype=torch.complex128)
        return grad * math_other.conj()
    high = torch.complex128 if other.is_complex() else torch.float64
    grad = grad_output.to(device=other.device, dtype=high)
    return (grad * math_other.to(dtype=high).conj()).to(dtype=other.dtype)


def _require_same_shape(x: torch.Tensor, y: torch.Tensor, op_name: str) -> None:
    if x.shape != y.shape:
        raise ValueError(
            f"rgsafemath::{op_name} requires identical shapes, "
            f"got {tuple(x.shape)} and {tuple(y.shape)}"
        )


def _abstract_scalar(x: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    if x.layout == torch.strided and not x.is_nested:
        return x.new_empty((), dtype=dtype)
    return torch.empty((), dtype=dtype, device=x.device)


def _abstract_like(x: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    if x.layout == torch.strided and not x.is_nested:
        return x.new_empty(tuple(x.shape), dtype=dtype)
    return torch.empty(tuple(x.shape), dtype=dtype, device=x.device)


# ---------------------------------------------------------------------------
# 1. rgsafemath::sum2 (zero-copy CPU DLPack or device-resident CUDA kernel)
# ---------------------------------------------------------------------------
@_define_op("rgsafemath::sum2")
def sum2_op(x: torch.Tensor) -> torch.Tensor:
    if _WASM:
        return _wk.torch_reduction(x, "sum2")
    route = _route((x,), "sum2", cuda_ok=True)
    storage, structural_zero = _prepare(x, "sum2", zero_short_circuit=True)
    if structural_zero:
        if not (_STABLE_LOADED and x.requires_grad and x.device.type == "cpu"):
            return torch.zeros((), dtype=reduction_dtype(x.dtype), device=x.device)
        storage = _stable_dense_zero(x)
    if route == "cuda" and _STABLE_LOADED and _STABLE_HAS_CUDA:
        return _stable_op("sum2")(storage)
    if route == "cuda":
        lib = _get_cuda_lib("sum2", storage.device)
        out = storage.new_empty((), dtype=torch.float64)
        with torch.cuda.device(storage.device):
            stream = torch.cuda.current_stream(storage.device).cuda_stream
            rc = lib.rgsafemath_cuda_sum2_f64(
                ctypes.c_void_p(storage.data_ptr()),
                ctypes.c_size_t(storage.numel()),
                ctypes.c_void_p(out.data_ptr()),
                ctypes.c_void_p(stream),
            )
        _check_cuda_rc(rc, "sum2")
        return out
    if _STABLE_LOADED:
        return _stable_reduction("sum2", storage)
    return _cpu_unary(x, storage, _sm.dlpack_sum2)


@_register_fake(sum2_op, "rgsafemath::sum2")
def _sum2_fake(x: torch.Tensor) -> torch.Tensor:
    _route((x,), "sum2", cuda_ok=True)
    return _abstract_scalar(x, reduction_dtype(x.dtype))


def _sum2_setup_context(ctx, inputs, output):
    (x,) = inputs
    ctx.x_shape = x.shape
    ctx.x_dtype = x.dtype
    ctx.x_device = x.device


def _sum2_backward(ctx, grad_output: torch.Tensor) -> torch.Tensor:
    grad = grad_output.to(device=ctx.x_device, dtype=ctx.x_dtype)
    return grad.expand(ctx.x_shape).clone()


_register_autograd(sum2_op, "rgsafemath::sum2", _sum2_backward, _sum2_setup_context)


# ---------------------------------------------------------------------------
# 2. rgsafemath::repro_sum (zero-copy CPU DLPack or bit-exact CUDA ReproAcc)
# ---------------------------------------------------------------------------
@_define_op("rgsafemath::repro_sum")
def repro_sum_op(x: torch.Tensor) -> torch.Tensor:
    if _WASM:
        return _wk.torch_reduction(x, "repro")
    route = _route((x,), "repro_sum", cuda_ok=True)
    storage, structural_zero = _prepare(x, "repro_sum", zero_short_circuit=True)
    if structural_zero:
        if not (_STABLE_LOADED and x.requires_grad and x.device.type == "cpu"):
            return torch.zeros((), dtype=reduction_dtype(x.dtype), device=x.device)
        storage = _stable_dense_zero(x)
    if route == "cuda" and _STABLE_LOADED and _STABLE_HAS_CUDA:
        return _stable_op("repro_sum")(storage)
    if route == "cuda":
        lib = _get_cuda_lib("repro_sum", storage.device)
        out = storage.new_empty((), dtype=torch.float64)
        rows_fn = getattr(lib, "rgsafemath_cuda_repro_sum_rows_f64", None)
        with torch.cuda.device(storage.device):
            stream = torch.cuda.current_stream(storage.device).cuda_stream
            if rows_fn is not None:
                rc = rows_fn(
                    ctypes.c_void_p(storage.data_ptr()),
                    ctypes.c_size_t(1),
                    ctypes.c_size_t(storage.numel()),
                    ctypes.c_void_p(out.data_ptr()),
                    ctypes.c_void_p(stream),
                )
            else:
                rc = lib.rgsafemath_cuda_repro_sum_f64(
                    ctypes.c_void_p(storage.data_ptr()),
                    ctypes.c_size_t(storage.numel()),
                    ctypes.c_void_p(out.data_ptr()),
                    ctypes.c_void_p(stream),
                )
        _check_cuda_rc(rc, "repro_sum")
        return out
    if _STABLE_LOADED:
        return _stable_reduction("repro_sum", storage)
    return _cpu_unary(x, storage, _sm.dlpack_repro_sum)


@_register_fake(repro_sum_op, "rgsafemath::repro_sum")
def _repro_sum_fake(x: torch.Tensor) -> torch.Tensor:
    _route((x,), "repro_sum", cuda_ok=True)
    return _abstract_scalar(x, reduction_dtype(x.dtype))


_register_autograd(repro_sum_op, "rgsafemath::repro_sum", _sum2_backward, _sum2_setup_context)


# ---------------------------------------------------------------------------
# 3. rgsafemath::dot2 (zero-copy CPU DLPack or device-resident CUDA kernel)
# ---------------------------------------------------------------------------
@_define_op("rgsafemath::dot2")
def dot2_op(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    if _WASM:
        _require_same_shape(x, y, "dot2")
        return _wk.torch_dot(x, y, "dot2")
    route = _route((x, y), "dot2", cuda_ok=True)
    _require_same_shape(x, y, "dot2")
    left, _ = _prepare(x, "dot2", zero_short_circuit=False)
    right, _ = _prepare(y, "dot2", zero_short_circuit=False)
    if route == "cuda" and _STABLE_LOADED and _STABLE_HAS_CUDA:
        return _stable_op("dot2")(left, right)
    if route == "cuda":
        lib = _get_cuda_lib("dot2", left.device)
        out = left.new_empty((), dtype=torch.float64)
        with torch.cuda.device(left.device):
            stream = torch.cuda.current_stream(left.device).cuda_stream
            rc = lib.rgsafemath_cuda_dot2_f64(
                ctypes.c_void_p(left.data_ptr()),
                ctypes.c_void_p(right.data_ptr()),
                ctypes.c_size_t(left.numel()),
                ctypes.c_void_p(out.data_ptr()),
                ctypes.c_void_p(stream),
            )
        _check_cuda_rc(rc, "dot2")
        return out
    if _STABLE_LOADED:
        return _stable_dot("dot2", left, right)
    return _cpu_binary(x, left, right, _sm.dlpack_dot2)


@_register_fake(dot2_op, "rgsafemath::dot2")
def _dot2_fake(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    _route((x, y), "dot2", cuda_ok=True)
    _require_same_shape(x, y, "dot2")
    return _abstract_scalar(x, reduction_dtype(x.dtype))


def _dot2_setup(ctx, inputs, output):
    x, y = inputs
    ctx.save_for_backward(x, y)


def _dot2_backward(ctx, grad_output: torch.Tensor):
    x, y = ctx.saved_tensors
    return _bilinear_pullback(grad_output, y), _bilinear_pullback(grad_output, x)


_register_autograd(dot2_op, "rgsafemath::dot2", _dot2_backward, _dot2_setup)


# ---------------------------------------------------------------------------
# 3b. rgsafemath::repro_dot (exact full-exponent dot, CPU DLPack or CUDA)
# ---------------------------------------------------------------------------
@_define_op("rgsafemath::repro_dot")
def repro_dot_op(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    if _WASM:
        _require_same_shape(x, y, "repro_dot")
        return _wk.torch_dot(x, y, "repro")
    route = _route((x, y), "repro_dot", cuda_ok=True)
    _require_same_shape(x, y, "repro_dot")
    left, _ = _prepare(x, "repro_dot", zero_short_circuit=False)
    right, _ = _prepare(y, "repro_dot", zero_short_circuit=False)
    if route == "cuda" and _STABLE_LOADED and _STABLE_HAS_CUDA:
        return _stable_op("repro_dot")(left, right)
    if route == "cuda":
        lib = _get_cuda_lib("repro_dot", left.device)
        fn = _cuda_symbol(lib, "rgsafemath_cuda_repro_dot_f64", "repro_dot")
        out = left.new_empty((), dtype=torch.float64)
        with torch.cuda.device(left.device):
            stream = torch.cuda.current_stream(left.device).cuda_stream
            rc = fn(
                ctypes.c_void_p(left.data_ptr()),
                ctypes.c_void_p(right.data_ptr()),
                ctypes.c_size_t(left.numel()),
                ctypes.c_void_p(out.data_ptr()),
                ctypes.c_void_p(stream),
            )
        _check_cuda_rc(rc, "repro_dot")
        return out
    if _STABLE_LOADED:
        return _stable_dot("repro_dot", left, right)
    return _cpu_binary(x, left, right, _sm.dlpack_repro_dot)


@_register_fake(repro_dot_op, "rgsafemath::repro_dot")
def _repro_dot_fake(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    route = _route((x, y), "repro_dot", cuda_ok=True)
    _require_same_shape(x, y, "repro_dot")
    if route == "cuda":
        _cuda_symbol(
            _get_cuda_lib("repro_dot", x.device),
            "rgsafemath_cuda_repro_dot_f64",
            "repro_dot",
        )
    return _abstract_scalar(x, reduction_dtype(x.dtype))


_register_autograd(repro_dot_op, "rgsafemath::repro_dot", _dot2_backward, _dot2_setup)


# ---------------------------------------------------------------------------
# 4. rgsafemath::erfcx (single-branch Mobius (11,11), CPU SIMD or CUDA)
# ---------------------------------------------------------------------------
@_define_op("rgsafemath::erfcx")
def erfcx_op(x: torch.Tensor) -> torch.Tensor:
    if _WASM:
        return _wk.torch_erfcx(x)
    route = _route((x,), "erfcx", cuda_ok=True)
    storage, _ = _prepare(x, "erfcx", zero_short_circuit=False)
    if route == "cuda" and _STABLE_LOADED and _STABLE_HAS_CUDA:
        return _stable_op("erfcx")(storage)
    if route == "cuda":
        lib = _get_cuda_lib("erfcx", storage.device)
        out = torch.empty_like(storage)
        with torch.cuda.device(storage.device):
            stream = torch.cuda.current_stream(storage.device).cuda_stream
            rc = lib.rgsafemath_cuda_erfcx_f64(
                ctypes.c_void_p(storage.data_ptr()),
                ctypes.c_void_p(out.data_ptr()),
                ctypes.c_size_t(storage.numel()),
                ctypes.c_void_p(stream),
            )
        _check_cuda_rc(rc, "erfcx")
        return out
    if _STABLE_LOADED:
        out_t = _stable_op("erfcx")(_promote_real(storage).contiguous())
        return _cast_stable(out_t, storage)
    work = _promote_real(storage)
    arr = _dlpack_array(work)
    out = _sm.erfcx_certified_slice(arr.reshape(-1)).reshape(arr.shape)
    return _cast_special(out, storage)


@_register_fake(erfcx_op, "rgsafemath::erfcx")
def _erfcx_fake(x: torch.Tensor) -> torch.Tensor:
    _route((x,), "erfcx", cuda_ok=True)
    return _abstract_like(x, x.dtype)


def _erfcx_setup(ctx, inputs, output):
    (x,) = inputs
    ctx.save_for_backward(x, output)


@_define_op("rgsafemath::erfcx_deriv")
def erfcx_deriv_op(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    if _WASM:
        return _wk.torch_erfcx_deriv(x, y)
    route = _route((x, y), "erfcx_deriv", cuda_ok=True)
    _require_same_shape(x, y, "erfcx_deriv")
    xs, _ = _prepare(x, "erfcx_deriv", zero_short_circuit=False)
    ys, _ = _prepare(y, "erfcx_deriv", zero_short_circuit=False)
    if route == "cuda" and _STABLE_LOADED and _STABLE_HAS_CUDA:
        return _stable_op("erfcx_deriv")(xs, ys)
    if route == "cuda":
        lib = _get_cuda_lib("erfcx_deriv", xs.device)
        out = torch.empty_like(xs)
        with torch.cuda.device(xs.device):
            stream = torch.cuda.current_stream(xs.device).cuda_stream
            rc = lib.rgsafemath_cuda_erfcx_deriv_f64(
                ctypes.c_void_p(xs.data_ptr()),
                ctypes.c_void_p(ys.data_ptr()),
                ctypes.c_void_p(out.data_ptr()),
                ctypes.c_size_t(xs.numel()),
                ctypes.c_void_p(stream),
            )
        _check_cuda_rc(rc, "erfcx_deriv")
        return out
    if _STABLE_LOADED:
        out_t = _stable_op("erfcx_deriv")(*_stable_real_args(xs, ys))
        return _cast_stable(out_t, xs)
    x_np = _dlpack_array(_promote_real(xs)).reshape(-1)
    y_np = _dlpack_array(_promote_real(ys)).reshape(-1)
    deriv = _sm.erfcx_deriv_slice(x_np, y_np).reshape(xs.shape)
    return _cast_special(deriv, xs)


@_register_fake(erfcx_deriv_op, "rgsafemath::erfcx_deriv")
def _erfcx_deriv_fake(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    _route((x, y), "erfcx_deriv", cuda_ok=True)
    _require_same_shape(x, y, "erfcx_deriv")
    return _abstract_like(x, x.dtype)


def _erfcx_deriv_setup(ctx, inputs, output):
    x, y = inputs
    ctx.save_for_backward(x, y)


def _erfcx_deriv_backward(ctx, grad_output: torch.Tensor):
    """Partials of the piecewise forward.

    Below 10 the forward is ``2*x*y - 2/sqrt(pi)``, so the partials are
    ``2*y`` and ``2*x``. At and above 10 the forward ignores ``y`` and the
    ``x`` partial is the derivative of the alternating series. The unused
    branch is evaluated at ``x = 1`` so a second derivative does not see
    ``0 * inf``.
    """
    x, y = ctx.saved_tensors
    x64 = x.to(dtype=torch.float64)
    y64 = y.to(dtype=torch.float64)
    g64 = grad_output.to(dtype=torch.float64)
    hi_mask = x64 >= 10.0
    safe_x = torch.where(hi_mask, x64, torch.ones_like(x64))
    t = 1.0 / (safe_x * safe_x)
    poly = _ERFCX_DERIV2_SERIES[-1]
    for dk in reversed(_ERFCX_DERIV2_SERIES[:-1]):
        poly = dk - t * poly
    df_dx_hi = (_INV_SQRT_PI / (safe_x * safe_x * safe_x)) * poly
    df_dx = torch.where(hi_mask, df_dx_hi, 2.0 * y64)
    df_dy = torch.where(hi_mask, torch.zeros_like(x64), 2.0 * x64)
    return (g64 * df_dx).to(dtype=x.dtype), (g64 * df_dy).to(dtype=y.dtype)


_register_autograd(
    erfcx_deriv_op, "rgsafemath::erfcx_deriv", _erfcx_deriv_backward, _erfcx_deriv_setup
)


def _erfcx_backward(ctx, grad_output: torch.Tensor) -> torch.Tensor:
    x, y = ctx.saved_tensors
    return grad_output * erfcx_deriv_op(x, y).to(dtype=grad_output.dtype)


_register_autograd(erfcx_op, "rgsafemath::erfcx", _erfcx_backward, _erfcx_setup)


# ---------------------------------------------------------------------------
# 5. rgsafemath::lambert_w0 (CPU-only, strict device contract)
# ---------------------------------------------------------------------------
@_define_op("rgsafemath::lambert_w0")
def lambert_w0_op(z: torch.Tensor) -> torch.Tensor:
    if _WASM:
        return _wk.torch_lambert_w0(z)
    _route((z,), "lambert_w0", cuda_ok=False)
    storage, _ = _prepare(z, "lambert_w0", zero_short_circuit=False)
    if _STABLE_LOADED:
        out_t = _stable_op("lambert_w0")(_promote_real(storage).contiguous())
        return _cast_stable(out_t, storage)
    arr = _dlpack_array(_promote_real(storage))
    flat = arr.reshape(-1)
    out = np.array([_sm.lambert_w0_certified(float(v)) for v in flat], dtype=np.float64).reshape(
        arr.shape
    )
    return _cast_special(out, storage)


@_register_fake(lambert_w0_op, "rgsafemath::lambert_w0")
def _lambert_w0_fake(z: torch.Tensor) -> torch.Tensor:
    _route((z,), "lambert_w0", cuda_ok=False)
    return _abstract_like(z, z.dtype)


def _lambert_w0_setup(ctx, inputs, output):
    (z,) = inputs
    ctx.save_for_backward(z, output)


def _lambert_w0_backward(ctx, grad_output: torch.Tensor) -> torch.Tensor:
    z, w = ctx.saved_tensors
    if z.dtype == torch.float64:
        z64 = z.to(dtype=torch.float64)
        w64 = w.to(dtype=torch.float64)
        grad = grad_output
    else:
        z64 = _resolve_live(z).to(dtype=torch.float64)
        w64 = lambert_w0_op(z64)
        grad = grad_output.to(dtype=torch.float64)
    near_zero = z64.abs() < 1.0e-8
    safe_z = torch.where(near_zero, torch.ones_like(z64), z64)
    deriv = torch.where(
        near_zero,
        1.0 / (torch.exp(w64) * (1.0 + w64)),
        w64 / (safe_z * (1.0 + w64)),
    )
    if z.dtype == torch.float64:
        return grad * deriv.to(dtype=grad.dtype)
    return (grad * deriv).to(dtype=z.dtype)


_register_autograd(lambert_w0_op, "rgsafemath::lambert_w0", _lambert_w0_backward, _lambert_w0_setup)


# ---------------------------------------------------------------------------
# 6. rgsafemath::log_sum_exp (CPU-only, strict device contract)
# ---------------------------------------------------------------------------
@_define_op("rgsafemath::log_sum_exp")
def log_sum_exp_op(x: torch.Tensor) -> torch.Tensor:
    if _WASM:
        return _wk.torch_reduction(x, "log_sum_exp")
    _route((x,), "log_sum_exp", cuda_ok=False)
    storage, structural_zero = _prepare(x, "log_sum_exp", zero_short_circuit=True)
    if structural_zero:
        if not (_STABLE_LOADED and x.requires_grad and x.device.type == "cpu"):
            return _real_scalar(_lse_of_zeros(x.numel()), x.device)
        storage = _stable_dense_zero(x)
    if _STABLE_LOADED:
        return _stable_op("log_sum_exp")(_promote_real(storage).contiguous())
    arr = _dlpack_array(_promote_real(storage)).reshape(-1)
    val = _sm.log_sum_exp_certified(arr)
    return _real_scalar(val, x.device)


@_register_fake(log_sum_exp_op, "rgsafemath::log_sum_exp")
def _lse_fake(x: torch.Tensor) -> torch.Tensor:
    _route((x,), "log_sum_exp", cuda_ok=False)
    return _abstract_scalar(x, torch.float64)


def _lse_setup(ctx, inputs, output):
    (x,) = inputs
    ctx.save_for_backward(x, output)


def _lse_backward(ctx, grad_output: torch.Tensor) -> torch.Tensor:
    x, lse = ctx.saved_tensors
    source = _resolve_live(x) if torch.is_conj(x) or torch.is_neg(x) else x
    probs = torch.exp(source.to(dtype=torch.float64) - lse)
    return (grad_output.to(dtype=torch.float64) * probs).to(dtype=x.dtype)


_register_autograd(log_sum_exp_op, "rgsafemath::log_sum_exp", _lse_backward, _lse_setup)


# ---------------------------------------------------------------------------
# 7. rgsafemath::ozaki2_matmul & gemm_exact_residual (CPU-only, strict contract)
# ---------------------------------------------------------------------------
@_define_op("rgsafemath::ozaki2_matmul")
def ozaki2_matmul_op(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    if _WASM:
        _require_matmul_2d(a, b, "ozaki2_matmul")
        return _wk.torch_ozaki2_matmul(a, b)
    _route((a, b), "ozaki2_matmul", cuda_ok=False)
    _require_matmul_2d(a, b, "ozaki2_matmul")
    left, _ = _prepare(a, "ozaki2_matmul", zero_short_circuit=False)
    right, _ = _prepare(b, "ozaki2_matmul", zero_short_circuit=False)
    if _STABLE_LOADED:
        return _stable_op("ozaki2_matmul")(*_stable_real_args(left, right))
    an = _dlpack_array(_promote_real(left))
    bn = _dlpack_array(_promote_real(right))
    val, _ = _sm.ozaki2_gemm(an, bn, certified=False)
    return torch.from_numpy(np.ascontiguousarray(val, dtype=np.float64)).to(device=a.device)


@_register_fake(ozaki2_matmul_op, "rgsafemath::ozaki2_matmul")
def _ozaki2_matmul_fake(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    _route((a, b), "ozaki2_matmul", cuda_ok=False)
    _require_matmul_2d(a, b, "ozaki2_matmul")
    return a.new_empty((a.shape[0], b.shape[1]), dtype=torch.float64)


def _ozaki2_matmul_setup(ctx, inputs, output):
    a, b = inputs
    ctx.save_for_backward(a, b)


def _ozaki2_matmul_backward(ctx, grad_output: torch.Tensor):
    a, b = ctx.saved_tensors
    if a.dtype == torch.float64 and b.dtype == torch.float64:
        return ozaki2_matmul_op(grad_output, b.transpose(0, 1)), ozaki2_matmul_op(
            a.transpose(0, 1), grad_output
        )
    grad = grad_output.to(dtype=torch.float64)
    aa = _resolve_live(a).to(dtype=torch.float64)
    bb = _resolve_live(b).to(dtype=torch.float64)
    left = ozaki2_matmul_op(grad, bb.transpose(0, 1))
    right = ozaki2_matmul_op(aa.transpose(0, 1), grad)
    return left.to(dtype=a.dtype), right.to(dtype=b.dtype)


_register_autograd(
    ozaki2_matmul_op, "rgsafemath::ozaki2_matmul", _ozaki2_matmul_backward, _ozaki2_matmul_setup
)


@_define_op("rgsafemath::gemm_exact_residual")
def gemm_exact_residual_op(a: torch.Tensor, b: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
    if _WASM:
        return _wk.torch_gemm_exact_residual(a, b, c)
    _route((a, b, c), "gemm_exact_residual", cuda_ok=False)
    _require_matmul_2d(a, b, "gemm_exact_residual", c)
    aa, _ = _prepare(a, "gemm_exact_residual", zero_short_circuit=False)
    bb, _ = _prepare(b, "gemm_exact_residual", zero_short_circuit=False)
    cc, _ = _prepare(c, "gemm_exact_residual", zero_short_circuit=False)
    if _STABLE_LOADED:
        return _stable_op("gemm_exact_residual")(*_stable_real_args(aa, bb, cc))
    val = _sm.gemm_exact_residual(
        _dlpack_array(_promote_real(aa)),
        _dlpack_array(_promote_real(bb)),
        _dlpack_array(_promote_real(cc)),
    )
    return torch.from_numpy(np.ascontiguousarray(val, dtype=np.float64)).to(device=a.device)


@_register_fake(gemm_exact_residual_op, "rgsafemath::gemm_exact_residual")
def _gemm_exact_residual_fake(a: torch.Tensor, b: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
    _route((a, b, c), "gemm_exact_residual", cuda_ok=False)
    _require_matmul_2d(a, b, "gemm_exact_residual", c)
    return a.new_empty((a.shape[0], b.shape[1]), dtype=torch.float64)


def _neg_exact_matmul(left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
    """One rounding of ``-(left @ right)``, the residual against a zero matrix.

    Ozaki-II and ``torch.matmul`` both return 0 for ``[1e16, 1, -1e16] @ ones``.
    The exact value is 1. The residual kernel is that product, rounded once.
    """
    zeros = torch.zeros((left.shape[0], right.shape[1]), dtype=torch.float64, device=left.device)
    return gemm_exact_residual_op(left, right, zeros)


def _gemm_exact_residual_setup(ctx, inputs, output):
    a, b, _c = inputs
    ctx.save_for_backward(a, b)


def _gemm_exact_residual_backward(ctx, grad_output: torch.Tensor):
    """VJP of ``C - A @ B``: ``dA = -(G @ B^T)``, ``dB = -(A^T @ G)``, ``dC = G``."""
    a, b = ctx.saved_tensors
    grad = grad_output.to(device=a.device, dtype=torch.float64)
    aa = _resolve_live(a).to(dtype=torch.float64)
    bb = _resolve_live(b).to(dtype=torch.float64)
    grad_a = _neg_exact_matmul(grad, bb.transpose(0, 1))
    grad_b = _neg_exact_matmul(aa.transpose(0, 1), grad)
    return (
        grad_a.to(dtype=a.dtype),
        grad_b.to(dtype=b.dtype),
        grad.to(dtype=grad_output.dtype),
    )


_register_autograd(
    gemm_exact_residual_op,
    "rgsafemath::gemm_exact_residual",
    _gemm_exact_residual_backward,
    _gemm_exact_residual_setup,
)


def _make_unary_elementwise_vmap(op):
    def _vmap(info, in_dims, x):
        del info
        (x_bdim,) = in_dims
        if x_bdim is None:
            return op(x), None
        return op(x), x_bdim

    return _vmap


def _erfcx_deriv_vmap(info, in_dims, x, y):
    x_bdim, y_bdim = in_dims
    if x_bdim is None and y_bdim is None:
        return erfcx_deriv_op(x, y), None
    if x_bdim is not None:
        x = x.movedim(x_bdim, 0)
    else:
        x = x.unsqueeze(0).expand((info.batch_size, *x.shape))
    if y_bdim is not None:
        y = y.movedim(y_bdim, 0)
    else:
        y = y.unsqueeze(0).expand((info.batch_size, *y.shape))
    return erfcx_deriv_op(x, y), 0


def _make_unary_reduction_vmap(op):
    def _vmap(info, in_dims, x):
        (x_bdim,) = in_dims
        if x_bdim is None:
            return op(x), None
        x = x.movedim(x_bdim, 0)
        if info.batch_size == 0:
            return x.new_empty((0,), dtype=reduction_dtype(x.dtype)), 0
        return torch.stack([op(x[i]) for i in range(info.batch_size)], dim=0), 0

    return _vmap


def _make_binary_reduction_vmap(op):
    def _vmap(info, in_dims, x, y):
        x_bdim, y_bdim = in_dims
        if x_bdim is None and y_bdim is None:
            return op(x, y), None
        x_batched = x.movedim(x_bdim, 0) if x_bdim is not None else None
        y_batched = y.movedim(y_bdim, 0) if y_bdim is not None else None
        if info.batch_size == 0:
            return x.new_empty((0,), dtype=reduction_dtype(x.dtype)), 0
        slices = [
            op(
                x_batched[i] if x_batched is not None else x,
                y_batched[i] if y_batched is not None else y,
            )
            for i in range(info.batch_size)
        ]
        return torch.stack(slices, dim=0), 0

    return _vmap


def _ozaki2_matmul_vmap(info, in_dims, a, b):
    a_bdim, b_bdim = in_dims
    if a_bdim is None and b_bdim is None:
        return ozaki2_matmul_op(a, b), None
    a_batched = a.movedim(a_bdim, 0) if a_bdim is not None else None
    b_batched = b.movedim(b_bdim, 0) if b_bdim is not None else None
    if info.batch_size == 0:
        m = a_batched.shape[1] if a_batched is not None else a.shape[0]
        n = b_batched.shape[2] if b_batched is not None else b.shape[1]
        return a.new_empty((0, m, n), dtype=torch.float64), 0
    slices = [
        ozaki2_matmul_op(
            a_batched[i] if a_batched is not None else a,
            b_batched[i] if b_batched is not None else b,
        )
        for i in range(info.batch_size)
    ]
    return torch.stack(slices, dim=0), 0


def _gemm_exact_residual_vmap(info, in_dims, a, b, c):
    a_bdim, b_bdim, c_bdim = in_dims
    if a_bdim is None and b_bdim is None and c_bdim is None:
        return gemm_exact_residual_op(a, b, c), None
    a_batched = a.movedim(a_bdim, 0) if a_bdim is not None else None
    b_batched = b.movedim(b_bdim, 0) if b_bdim is not None else None
    c_batched = c.movedim(c_bdim, 0) if c_bdim is not None else None
    if info.batch_size == 0:
        m = a_batched.shape[1] if a_batched is not None else a.shape[0]
        n = b_batched.shape[2] if b_batched is not None else b.shape[1]
        return a.new_empty((0, m, n), dtype=torch.float64), 0
    slices = [
        gemm_exact_residual_op(
            a_batched[i] if a_batched is not None else a,
            b_batched[i] if b_batched is not None else b,
            c_batched[i] if c_batched is not None else c,
        )
        for i in range(info.batch_size)
    ]
    return torch.stack(slices, dim=0), 0


def _opaque_to_dynamo(fn):
    """Hide a stable-library kernel from Dynamo.

    The C++ library owns the schema, so the kernel is an ordinary function.
    Dynamo stops on ``torch.is_conj`` and ``torch._is_zerotensor`` because
    those calls return bools. ``allow_in_graph`` keeps the function opaque
    to Dynamo. AOTAutograd still traces it, and export still sees the C++ op.
    """
    if _WASM or not _STABLE_LOADED:
        return fn
    return torch.compiler.allow_in_graph(fn)


sum2_op = _opaque_to_dynamo(sum2_op)
repro_sum_op = _opaque_to_dynamo(repro_sum_op)
dot2_op = _opaque_to_dynamo(dot2_op)
repro_dot_op = _opaque_to_dynamo(repro_dot_op)
erfcx_op = _opaque_to_dynamo(erfcx_op)
erfcx_deriv_op = _opaque_to_dynamo(erfcx_deriv_op)
lambert_w0_op = _opaque_to_dynamo(lambert_w0_op)
log_sum_exp_op = _opaque_to_dynamo(log_sum_exp_op)
ozaki2_matmul_op = _opaque_to_dynamo(ozaki2_matmul_op)
gemm_exact_residual_op = _opaque_to_dynamo(gemm_exact_residual_op)

_register_vmap(sum2_op, "rgsafemath::sum2", _make_unary_reduction_vmap(sum2_op))
_register_vmap(repro_sum_op, "rgsafemath::repro_sum", _make_unary_reduction_vmap(repro_sum_op))
_register_vmap(
    log_sum_exp_op, "rgsafemath::log_sum_exp", _make_unary_reduction_vmap(log_sum_exp_op)
)
_register_vmap(dot2_op, "rgsafemath::dot2", _make_binary_reduction_vmap(dot2_op))
_register_vmap(repro_dot_op, "rgsafemath::repro_dot", _make_binary_reduction_vmap(repro_dot_op))
_register_vmap(erfcx_op, "rgsafemath::erfcx", _make_unary_elementwise_vmap(erfcx_op))
_register_vmap(erfcx_deriv_op, "rgsafemath::erfcx_deriv", _erfcx_deriv_vmap)
_register_vmap(lambert_w0_op, "rgsafemath::lambert_w0", _make_unary_elementwise_vmap(lambert_w0_op))
_register_vmap(ozaki2_matmul_op, "rgsafemath::ozaki2_matmul", _ozaki2_matmul_vmap)
_register_vmap(gemm_exact_residual_op, "rgsafemath::gemm_exact_residual", _gemm_exact_residual_vmap)

if not _WASM:
    _KIND_HOOK_NOTES = install_tensor_kind_hooks(
        (
            "sum2",
            "repro_sum",
            "dot2",
            "repro_dot",
            "erfcx",
            "erfcx_deriv",
            "lambert_w0",
            "log_sum_exp",
            "ozaki2_matmul",
            "gemm_exact_residual",
        )
    )
    _rgs_autograd.restore()

sum2 = sum2_op
repro_sum = repro_sum_op
dot2 = dot2_op
repro_dot = repro_dot_op
erfcx = erfcx_op
erfcx_deriv = erfcx_deriv_op
lambert_w0 = lambert_w0_op
log_sum_exp = log_sum_exp_op
ozaki2_matmul = ozaki2_matmul_op
gemm_exact_residual = gemm_exact_residual_op

__all__ = [
    "DTYPE_POLICY",
    "DeviceContractError",
    "dot2",
    "dot2_op",
    "erfcx",
    "erfcx_deriv",
    "erfcx_deriv_op",
    "erfcx_op",
    "gemm_exact_residual",
    "gemm_exact_residual_op",
    "lambert_w0",
    "lambert_w0_op",
    "log_sum_exp",
    "log_sum_exp_op",
    "ozaki2_matmul",
    "ozaki2_matmul_op",
    "register_cuda_ops",
    "repro_dot",
    "repro_dot_op",
    "repro_sum",
    "repro_sum_op",
    "stable_cuda_compiled",
    "stable_library_loaded",
    "stable_library_path",
    "sum2",
    "sum2_op",
]
