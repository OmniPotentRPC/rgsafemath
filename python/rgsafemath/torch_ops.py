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
  let that optional library own the schemas. The public functions apply the
  dtype policy and then call ``torch.ops.rgsafemath`` through the dispatcher.
  Unset, this module registers Python custom ops and does not need a C++ compiler.
"""

from __future__ import annotations

import ctypes
import math
import operator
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
    from torch.autograd import forward_ad

    from rgsafemath import torch_autograd as _rgs_autograd
    from rgsafemath.torch_contract import (
        _SPARSE_LAYOUTS,
        _SPARSE_SUM_OPS,
        _ZERO_SHORT_CIRCUIT_OPS,
        DTYPE_POLICY,
        DeviceContractError,
        _reject_dtype,
        _reject_kind,
        check_tensors,
        install_tensor_kind_hooks,
        prepare_compute,
        reduction_dtype,
        sparse_coefficients,
    )

    # Patched before register_autograd so torch.func sees setup_context and jvp.
    _rgs_autograd.install()

    _PLAIN_TENSORS = {torch.Tensor, torch.nn.Parameter}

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
    """Register a Python custom op only when the stable library is not loaded."""
    if _WASM or _STABLE_LOADED:

        def _keep(fn):
            return fn

        return _keep
    return torch.library.custom_op(qualname, mutates_args=())


def _register_fake(op, qualname: str):
    if _WASM or (_STABLE_LOADED and not _stable_op_defined(qualname)):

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
    if _WASM or (_STABLE_LOADED and not _stable_op_defined(qualname)):
        return
    if _STABLE_LOADED:
        torch.library.register_autograd(qualname, backward, setup_context=setup_context)
        return
    op.register_autograd(backward, setup_context=setup_context)


def _register_vmap(op, qualname: str, fn) -> None:
    if _WASM or (_STABLE_LOADED and not _stable_op_defined(qualname)):
        return
    torch.library.register_vmap(qualname if _STABLE_LOADED else op, fn)


def _stable_op(name: str):
    return getattr(torch.ops.rgsafemath, name)


def _stable_op_defined(qualname: str) -> bool:
    """True when ``torch.ops.rgsafemath`` already has this operator."""
    if not _STABLE_LOADED:
        return False
    return hasattr(torch.ops.rgsafemath, qualname.split("::", 1)[1])


_FRAGMENT = None


def _with_storage(arg, name: str):
    """A kernel argument, with a check for a null pointer. PyTorch has already
    handled ZeroTensors here, except for one inside a subclass."""
    if (
        type(arg) is not torch.Tensor
        or arg.data_ptr() != arg.storage_offset() * arg.element_size()
        or arg.numel() == 0
    ):
        return arg
    if not torch._is_zerotensor(arg):
        raise RuntimeError(f"rgsafemath::{name} has a null data pointer")
    return arg.new_zeros(arg.shape) if arg.is_complex() else arg


def _publish_python_kernel(
    name: str, schema: str, kernel, *, devices: tuple[str, ...] = ("CPU",)
) -> None:
    """Register a CPU kernel the C++ library does not define.

    ``mean2`` stays a Python reduction, and ``broadcast_dim`` is a copy.
    ``log1mexp``, ``log_sigmoid``, and ``sigmoid`` are Rust buffer kernels.
    The fragment gives each a dispatcher entry so the public wrapper can call
    ``torch.ops.rgsafemath`` the way ``sum2_op`` does.
    The kernel calls the numeric body, not the wrapper, so the call
    does not recurse.
    """
    global _FRAGMENT
    if _WASM or not _STABLE_LOADED or _stable_op_defined(f"rgsafemath::{name}"):
        return
    if _FRAGMENT is None:
        _FRAGMENT = torch.library.Library("rgsafemath", "FRAGMENT")
    # custom_op adds this tag itself. Library.define does not, and the
    # C++ schemas carry it. Without it, torch.compile cannot treat the
    # fragment kernel as a compliant custom op.
    _FRAGMENT.define(schema, tags=(torch.Tag.pt2_compliant_tag,))

    def impl(*args, _kernel=kernel):
        with torch.no_grad():
            return _kernel(*(_with_storage(arg, name) for arg in args))

    for device in devices:
        _FRAGMENT.impl(name, impl, device)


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
    _bind_optional(
        lib,
        "rgsafemath_cuda_repro_dot_rows_strided_f64",
        [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.c_size_t,
            ctypes.c_size_t,
            ctypes.c_size_t,
            ctypes.c_void_p,
            ctypes.c_void_p,
        ],
    )
    _bind_optional(
        lib,
        "rgsafemath_cuda_sum2_rows_acc_f64",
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
        "rgsafemath_cuda_mean2_f64",
        [
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
        ],
    )
    _bind_optional(
        lib,
        "rgsafemath_cuda_mean2_rows_f64",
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
        "rgsafemath_cuda_log_sum_exp_rows_f64",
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
        "rgsafemath_cuda_log_softmax_rows_f64",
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
        "rgsafemath_cuda_dot2_rows_acc_f64",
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


def _stable_guard(op_name: str, tensors: tuple[torch.Tensor, ...], *, cuda_ok: bool) -> None:
    """Dtype, device, and layout checks that do not inspect the Python type.

    ``_reject_kind`` and ``prepare_compute`` run ahead of the dispatcher.
    A ``DTensor`` and an unwrapping subclass never reach ``torch.ops`` that
    way, and ``torch._is_zerotensor`` is not a tensor op, so a fullgraph
    compile stops on it.
    """
    if not tensors:
        raise ValueError(f"rgsafemath::{op_name} received no tensors")
    for tensor in tensors:
        if type(tensor).__name__ == "NestedTensor" or tensor.layout == getattr(
            torch, "jagged", None
        ):
            raise TypeError(
                f"rgsafemath::{op_name} does not support nested tensors. "
                "Nested layouts are jagged, so this op will not flatten them. "
                "Map it over the components you choose."
            )
        if tensor.layout == torch.strided:
            continue
        if tensor.layout in _SPARSE_LAYOUTS and op_name in _SPARSE_SUM_OPS:
            continue
        if tensor.device.type not in {"cpu", "meta"}:
            raise DeviceContractError(
                f"rgsafemath::{op_name} has no native CUDA kernel for layout {tensor.layout}. "
                "Silent host copies (.cpu()) are forbidden."
            )
        raise TypeError(
            f"rgsafemath::{op_name} does not support layout {tensor.layout}. "
            "Implicit zeros are not the additive identity for this op, "
            "and this kernel will not densify. Pass a strided tensor."
        )
    first = tensors[0]
    for other in tensors[1:]:
        if other.device != first.device:
            raise ValueError(
                f"rgsafemath::{op_name} requires inputs on the same device "
                f"(got '{first.device}' and '{other.device}')"
            )
        if other.dtype != first.dtype:
            raise TypeError(
                f"rgsafemath::{op_name} requires matching dtypes "
                f"(got {first.dtype} and {other.dtype})"
            )
    cuda = first.device.type == "cuda"
    if cuda and not cuda_ok:
        raise DeviceContractError(
            f"rgsafemath::{op_name} currently supports CPU tensors only "
            f"(got '{first.device}'). "
            "Silent host copies (.cpu()) are forbidden."
        )
    if not cuda and first.device.type not in {"cpu", "meta"}:
        raise DeviceContractError(
            f"rgsafemath::{op_name} currently supports CPU tensors only "
            f"(got '{first.device}'). "
            "Silent host copies (.cpu()) are forbidden."
        )
    for tensor in tensors:
        _reject_dtype(tensor.dtype, op_name, cuda=cuda)
    _require_storage(op_name, tensors)
    if cuda and not _STABLE_HAS_CUDA:
        _get_cuda_lib(op_name, first.device)


def _require_storage(op_name: str, tensors: tuple[torch.Tensor, ...]) -> None:
    """Reject a subclass that disables dispatch and has no storage.

    PyTorch would read the null pointer in the cast to float64, in a batch rule or
    in a tangent, before a kernel can reject it. Outside of a transform, the kernel
    checks the pointer of a float64 tensor.
    """
    if torch.compiler.is_dynamo_compiling():
        # Dynamo has the real input. The error ends the trace, and the call then runs
        # without it. A check in the graph would come after the first read.
        for tensor in tensors:
            if _traces_no_storage(tensor):
                raise TypeError(f"rgsafemath::{op_name} received a tensor with no storage.")
        return
    dual = forward_ad._current_level >= 0
    is_wrapped = torch._C._functorch.is_functorch_wrapped_tensor
    for tensor in tensors:
        if not dual:
            if is_wrapped(tensor):
                if _points_to_storage(tensor):
                    continue
            elif tensor.dtype == torch.float64 or _points_to_storage(tensor):
                continue
        if not torch.compiler.is_compiling():
            _reject_no_storage(op_name, tensor)


def _points_to_storage(tensor: torch.Tensor) -> bool:
    """A fast test that accepts the common operands of ``_require_storage``.

    ``False`` decides nothing: it leaves the tensor to ``_reject_no_storage``.
    """
    functorch = torch._C._functorch
    while functorch.is_functorch_wrapped_tensor(tensor):
        tensor = functorch.get_unwrapped(tensor)
    return (
        type(tensor) in _PLAIN_TENSORS
        and tensor.layout == torch.strided
        and tensor.data_ptr() != tensor.storage_offset() * tensor.element_size()
    )


def _reject_no_storage(op_name: str, tensor: torch.Tensor) -> None:
    """Raise if a tensor, or one that ``grad``, ``jvp`` or ``vmap`` has wrapped in it,
    has no storage."""
    pending = [tensor]
    while pending:
        inner = pending.pop()
        wrapped = torch._C._functorch.is_functorch_wrapped_tensor(inner)
        if (
            forward_ad._current_level >= 0
            and type(inner) is torch.Tensor
            and not torch._C._functorch.is_batchedtensor(inner)
        ):
            tangent = forward_ad.unpack_dual(inner).tangent
            if tangent is not None:
                pending.append(tangent)
        if wrapped:
            pending.append(torch._C._functorch.get_unwrapped(inner))
        elif _has_no_storage(inner):
            _reject_kind(inner, op_name)
            raise TypeError(
                f"rgsafemath::{op_name} received a tensor with no storage. "
                "Unwrap a subclass inside __torch_dispatch__ before calling the op."
            )


def _has_no_storage(tensor: torch.Tensor) -> bool:
    """Whether a tensor has a null pointer and is not a ZeroTensor.

    ``detach`` reads no element. A subclass that unwraps returns its own type or a
    tensor with storage, and one that disables dispatch returns a plain tensor.
    """
    with torch._C._DisableFuncTorch():
        if type(tensor) not in _PLAIN_TENSORS:
            tensor = tensor.detach()
            if type(tensor) is not torch.Tensor:
                return False
        return (
            tensor.layout == torch.strided
            and tensor.device.type == "cpu"
            and tensor.numel() > 0
            and not torch._is_functional_tensor(tensor)
            and tensor.data_ptr() == tensor.storage_offset() * tensor.element_size()
            and not torch._is_zerotensor(tensor)
        )


# A constant of the trace, like ``_structural_plain``. The guards on the class, the
# dtype and the dispatch keys of an input retrace for another kind of tensor.
_traces_no_storage = (
    torch.compiler.assume_constant_result(_has_no_storage) if _STABLE_LOADED else _has_no_storage
)


def _call_stable(name: str, *args: object) -> torch.Tensor:
    try:
        return _stable_op(name)(*args)
    except RuntimeError as exc:
        # A subclass that disables dispatch reaches the kernel with no storage.
        if "null data pointer" not in str(exc):
            raise
        for arg in args:
            if isinstance(arg, torch.Tensor):
                _reject_no_storage(name, arg)
        raise


def _stable_values(tensor: torch.Tensor, op_name: str) -> torch.Tensor:
    if tensor.layout != torch.strided and op_name in _SPARSE_SUM_OPS:
        tensor = sparse_coefficients(tensor, detach=False)
    # Identity when neither bit is set, including the same object. A negated
    # view becomes a live tensor and keeps the autograd edge.
    # Branching on torch.is_neg here is not an option: AOT traces this body.
    # A ZeroTensor stays a ZeroTensor. PyTorch passes dense zeros to the kernel.
    tensor = torch.resolve_neg(torch.resolve_conj(tensor))
    if tensor.dtype == torch.bfloat16 and op_name in {"sum2", "repro_sum"}:
        return tensor
    return _cast_float64(tensor)


def _stable_f64(tensor: torch.Tensor, op_name: str) -> torch.Tensor:
    """Float64 values for a dimension kernel. bfloat16 sums stay on ``sum2``."""
    ready = _stable_values(tensor, op_name)
    return _cast_float64(ready)


def _structural_plain(tensor: torch.Tensor) -> bool:
    """True for a real ZeroTensor the stable kernel must not dereference."""
    if type(tensor) is not torch.Tensor:
        return False
    if tensor.layout != torch.strided or tensor.device.type != "cpu":
        return False
    if tensor.numel() == 0:
        return False
    return bool(torch._is_zerotensor(tensor))


if _STABLE_LOADED:
    # Dynamo stops on a call that returns a bool, so this one is a constant of
    # the trace. The tensor guard covers the dispatch keys, and a ZeroTensor has
    # its own key, so a later ZeroTensor retraces.
    _structural_plain = torch.compiler.assume_constant_result(_structural_plain)


def _as_float64_kernel(x: torch.Tensor) -> torch.Tensor:
    """The cast for a library built before it had ``as_float64``.

    The result is contiguous, as the fake says.
    """
    _reject_kind(x, "as_float64")
    return x.to(dtype=torch.float64, copy=True, memory_format=torch.contiguous_format)


def _as_float64_fake(x: torch.Tensor) -> torch.Tensor:
    return _abstract_like(x, torch.float64)


def _as_float64_setup(ctx, inputs, output) -> None:
    (x,) = inputs
    ctx.x_dtype = x.dtype


def _as_float64_backward(ctx, grad_output: torch.Tensor) -> torch.Tensor:
    return grad_output.to(dtype=ctx.x_dtype)


_publish_python_kernel("as_float64", "as_float64(Tensor x) -> Tensor", _as_float64_kernel)
if _STABLE_LOADED:
    torch.library.register_fake("rgsafemath::as_float64", _as_float64_fake)
    torch.library.register_autograd(
        "rgsafemath::as_float64", _as_float64_backward, setup_context=_as_float64_setup
    )


# Inductor drops an op that returns its operand unchanged, and the cast then
# loads the operand. A copy can do that, and so can a join of one tensor.
# Arithmetic can when its other operand is this scalar or a constant tensor.
_COPY_OPS = frozenset(
    {
        "_to_copy",
        "clone",
        "conj_physical",
        "constant_pad_nd",
        "convert_element_type",
        "copy",
        "native_dropout",
        "repeat",
        "slice_scatter",
    }
)
# These compute a new value, and ATen has no tag that says so.
_UNTAGGED_DENSE_OPS = frozenset(
    {
        "binary_cross_entropy",
        "binary_cross_entropy_with_logits",
        "huber_loss",
        "kl_div",
        "l1_loss",
        "log_sigmoid",
        "log_sigmoid_forward",
        "log_softmax",
        "matmul",
        "mse_loss",
        "smooth_l1_loss",
        "softmax",
    }
)
_IDENTITY_SCALAR = {"add": 0, "sub": 0, "mul": 1, "div": 1, "pow": 1}


def _op_name(node) -> str:
    return getattr(node.target, "__name__", "").partition(".")[0]


def _tensor_operands(node) -> list:
    return [
        operand
        for operand in node.all_input_nodes
        if not isinstance(operand.meta.get("val"), (int, float, torch.SymInt, torch.SymFloat))
    ]


def _reads_an_input(node) -> bool:
    """Whether the elements of a graph value depend on an input tensor.

    A module attribute counts as a constant, because Inductor can fold it. So does
    a fill, which takes only the shape of its operand, and a power of 0.
    """
    pending, seen = [node], set()
    while pending:
        node = pending.pop()
        if node.op == "placeholder":
            return True
        name = _op_name(node)
        fills = name.endswith("_like") or name.startswith("new_") or name in {"fill", "zero"}
        if node in seen or fills or (name == "pow" and node.args[1] == 0):
            continue
        seen.add(node)
        pending.extend(_tensor_operands(node))
    return False


def _cat_dim(node) -> int:
    """The concat axis as the Inductor ``cat`` decomposition reads it."""
    if len(node.args) > 1 and isinstance(node.args[1], int):
        return node.args[1]
    dim = node.kwargs.get("dim", 0)
    return dim if isinstance(dim, int) else 0


def _cat_input_kind(item, dim: int) -> str:
    """Whether Inductor drops this ``cat`` input before the op runs.

    A 1-D tensor of length 0 is dropped, and so is a tensor whose size on a
    nonnegative concat axis is the concrete integer 0. A negative axis is not
    filtered. A symbolic size is not proven either way.
    """
    if not isinstance(item, torch.fx.Node):
        return "unknown"
    value = item.meta.get("val")
    if not isinstance(value, torch.Tensor):
        return "unknown"
    shape = value.shape
    if len(shape) == 1 and isinstance(shape[0], int) and shape[0] == 0:
        return "empty"
    if 0 <= dim < len(shape):
        size = shape[dim]
        if isinstance(size, int):
            return "empty" if size == 0 else "nonempty"
        return "unknown"
    if dim < 0 and all(isinstance(size, int) and size > 0 for size in shape):
        return "nonempty"
    return "unknown"


def _may_have_null_storage(node) -> bool:
    """Whether a graph value can still be a ZeroTensor that the caller passed in.

    An input can, and so can a view of one. An op that Inductor drops stands for
    its operand. A trace can keep an op that decomposes into one of those later,
    so an op counts as dense only when a tag or the list above says that it
    computes. Inductor leaves complex ops to ATen, which returns a ZeroTensor for
    a product with one. An unknown operator counts as null. A ``cat`` that keeps
    one input after empty tensors are removed is that input.
    """
    computing_tags = {torch.Tag.core, torch.Tag.pointwise, torch.Tag.reduction}
    pending, seen = [node], set()
    while pending:
        node = pending.pop()
        if node in seen:
            continue
        seen.add(node)
        if node.op != "call_function":
            return True
        if node.target is operator.getitem:
            pending.append(node.args[0])
            continue
        namespace = getattr(node.target, "namespace", None)
        if namespace == "rgsafemath":
            continue
        if namespace not in {"aten", "prims"}:
            return True
        name = _op_name(node)
        if name == "_efficientzerotensor":
            return True
        if node.target.is_view:
            pending.append(node.args[0])
            continue
        value = node.meta.get("val")
        is_complex = isinstance(value, torch.Tensor) and value.is_complex()
        computes = name in _UNTAGGED_DENSE_OPS or not computing_tags.isdisjoint(node.target.tags)
        if name == "stack" and not is_complex:
            if len(node.args[0]) == 1:
                pending.extend(node.args[0])
        elif name == "cat" and not is_complex:
            # Inductor deletes an empty input and, when one tensor remains,
            # replaces the cat with that tensor. Two nonempty inputs allocate.
            seq = node.args[0] if node.args else ()
            if not isinstance(seq, (list, tuple)):
                pending.extend(_tensor_operands(node))
            else:
                kept = []
                unproven = False
                dim = _cat_dim(node)
                for item in seq:
                    kind = _cat_input_kind(item, dim)
                    if kind == "empty":
                        continue
                    if kind != "nonempty":
                        unproven = True
                    if isinstance(item, torch.fx.Node):
                        kept.append(item)
                if unproven or len(kept) <= 1:
                    pending.extend(kept)
        elif is_complex or not computes or name in _COPY_OPS:
            pending.extend(_tensor_operands(node))
        elif name in _IDENTITY_SCALAR:
            operands = [arg for arg in node.args if isinstance(arg, torch.fx.Node)]
            sources = [operand for operand in operands if _reads_an_input(operand)]
            scalars = [arg for arg in node.args if isinstance(arg, (int, float))]
            if len(sources) <= 1 and all(arg == _IDENTITY_SCALAR[name] for arg in scalars):
                pending.extend(sources or operands)
    return False


def _traced_node(tensor: torch.Tensor):
    """The graph value of ``tensor`` in the trace of AOTAutograd or export, or None."""
    from torch._subclasses.functional_tensor import FunctionalTensor
    from torch.fx.experimental.proxy_tensor import get_proxy_mode, get_proxy_slot

    mode = get_proxy_mode()
    if mode is None:
        return None
    while torch._C._functorch.is_functorch_wrapped_tensor(tensor):
        tensor = torch._C._functorch.get_unwrapped(tensor)
    if isinstance(tensor, FunctionalTensor):
        torch._sync(tensor)
        tensor = torch._from_functional_tensor(tensor.elem)
    slot = get_proxy_slot(tensor, mode.tracer, None)
    return None if slot is None else slot.proxy.node


def _can_carry_zeros(tensor: torch.Tensor) -> bool:
    """Whether a tensor is of a subclass that can hold a ZeroTensor.

    The tensors of a trace are subclasses too, and their graph shows the source.
    """
    if type(tensor) in _PLAIN_TENSORS:
        return False
    from torch._subclasses.fake_tensor import FakeTensor
    from torch._subclasses.functional_tensor import FunctionalTensor

    return not isinstance(tensor, (FakeTensor, FunctionalTensor))


def _casts_opaquely(tensor: torch.Tensor) -> bool:
    if torch.compiler.is_dynamo_compiling():
        # The public op is the root of the graph, and Dynamo sees the real input.
        # A subclass can carry a ZeroTensor, which no guard sees.
        return (
            torch.compiler.is_exporting()
            or _structural_plain(tensor)
            or type(tensor) not in _PLAIN_TENSORS
        )
    node = _traced_node(tensor)
    # No traced value means this is not a graph tensor. ``_structural_plain``
    # still catches a real ZeroTensor. A dense tensor keeps ``.to``. A subclass
    # that AOTAutograd flattens has graph values inside, and they can be null.
    if node is None:
        return _can_carry_zeros(tensor) or _structural_plain(tensor)
    if _may_have_null_storage(node):
        return True
    # Export traces a write through a view as it is, and the graph value of the
    # base does not show the write.
    return any(
        isinstance(other.target, torch._ops.OpOverload) and other.target._schema.is_mutable
        for other in node.graph.nodes
    )


def _cast_float64(tensor: torch.Tensor, *, part: bool = False) -> torch.Tensor:
    """Float64 values of a tensor that may be a ZeroTensor.

    Inductor fuses ``.to`` into the loop that made the tensor, and into a load
    when the tensor is an input. That load faults on a null pointer. The opaque
    cast gets dense zeros from PyTorch, and it costs a pass over memory. A trace
    uses it only where the tensor can be a ZeroTensor, so a dense intermediate
    stays fused.
    The opaque cast has a CPU kernel only, and other devices keep ``.to``.
    A float64 tensor goes to its kernel as it is. The ``part`` of a complex
    tensor is copied or joined first, and Inductor fuses that read too.
    """
    if tensor.dtype == torch.float64 and not part:
        return tensor
    if tensor.device.type == "cpu" and torch.compiler.is_compiling() and _casts_opaquely(tensor):
        return _call_stable("as_float64", tensor)
    return tensor.to(dtype=torch.float64)


def _stable_input(name: str, tensor: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Storage for a stable kernel, or an early structural-zero result.

    A reduction of a ``ZeroTensor`` returns without reading the null pointer.
    When that tensor requires grad, a dense zero keeps the autograd edge and
    the kernel reads a real pointer. Dots and elementwise ops always receive
    dense zeros, because ``0 * NaN`` is ``NaN`` and ``erfcx(0)`` is ``1``.
    A subclass is not rewritten: it has to reach ``torch.ops`` unchanged.
    """
    if not _structural_plain(tensor):
        if (
            type(tensor) is torch.Tensor
            and tensor.layout == torch.strided
            and tensor.device.type not in {"meta", "cuda"}
            and tensor.dtype.is_complex
        ):
            return torch.resolve_neg(torch.resolve_conj(tensor)), None
        return tensor, None
    needs_edge = tensor.requires_grad
    if torch.compiler.is_compiling() and (needs_edge or name == "log_sum_exp"):
        # ``zeros + tensor`` would load the null pointer, and the length can be
        # symbolic here. PyTorch passes dense zeros to the kernel.
        return tensor, None
    if name in _ZERO_SHORT_CIRCUIT_OPS and not needs_edge:
        if name == "log_sum_exp":
            return tensor, _real_scalar(_lse_of_zeros(tensor.numel()), tensor.device)
        return tensor, torch.zeros((), dtype=reduction_dtype(tensor.dtype), device=tensor.device)
    if needs_edge:
        return _stable_dense_zero(tensor), None
    return torch.zeros(tensor.shape, dtype=tensor.dtype, device=tensor.device), None


def _stable_unary(
    name: str, tensor: torch.Tensor, *, cuda_ok: bool, cast_back: bool
) -> torch.Tensor:
    _stable_guard(name, (tensor,), cuda_ok=cuda_ok)
    storage, early = _stable_input(name, tensor)
    if early is not None:
        return early
    if storage.dtype.is_complex:
        source = storage
        if type(tensor) is not torch.Tensor:
            source = torch.resolve_neg(torch.resolve_conj(tensor))
        real = _call_stable(name, _cast_float64(source.real, part=True).contiguous())
        imag = _call_stable(name, _cast_float64(source.imag, part=True).contiguous())
        return torch.complex(real, imag)
    work = _stable_values(storage, name)
    out = _call_stable(name, work)
    if cast_back and tensor.dtype not in {torch.float64, torch.bfloat16}:
        return out.to(dtype=tensor.dtype)
    if cast_back and tensor.dtype == torch.bfloat16:
        return out.to(dtype=tensor.dtype)
    return out


def _stable_binary(
    name: str,
    left: torch.Tensor,
    right: torch.Tensor,
    *,
    cuda_ok: bool,
    cast_back: bool,
) -> torch.Tensor:
    _stable_guard(name, (left, right), cuda_ok=cuda_ok)
    _require_same_shape(left, right, name)
    left_storage, left_early = _stable_input(name, left)
    right_storage, right_early = _stable_input(name, right)
    if left_early is not None:
        return left_early
    if right_early is not None:
        return right_early
    if left_storage.dtype.is_complex:
        return _stable_dot(name, left_storage, right_storage)
    out = _call_stable(
        name, _stable_values(left_storage, name), _stable_values(right_storage, name)
    )
    if cast_back and left.dtype != torch.float64:
        return out.to(dtype=left.dtype)
    return out


def _stable_matmul(
    name: str,
    a: torch.Tensor,
    b: torch.Tensor,
    c: torch.Tensor | None = None,
) -> torch.Tensor:
    tensors = (a, b) if c is None else (a, b, c)
    _stable_guard(name, tensors, cuda_ok=False)
    _require_matmul_2d(a, b, name, c)
    ready: list[torch.Tensor] = []
    for tensor in tensors:
        storage, early = _stable_input(name, tensor)
        if early is not None:
            return early
        ready.append(storage)
    return _call_stable(name, *(_stable_values(tensor, name) for tensor in ready))


def _stable_dot(name: str, left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
    if left.dtype.is_complex:
        if _can_carry_zeros(left) or _can_carry_zeros(right):
            # ``torch.cat`` reads a null pointer if a subclass holds a ZeroTensor.
            left, right = left.clone(), right.clone()
        left = torch.resolve_neg(torch.resolve_conj(left))
        right = torch.resolve_neg(torch.resolve_conj(right))
        xr = _cast_float64(left.real, part=True).contiguous().reshape(-1)
        xi = _cast_float64(left.imag, part=True).contiguous().reshape(-1)
        yr = _cast_float64(right.real, part=True).contiguous().reshape(-1)
        yi = _cast_float64(right.imag, part=True).contiguous().reshape(-1)
        real = _call_stable(name, *_stable_real_args(torch.cat((xr, xi)), torch.cat((yr, -yi))))
        imag = _call_stable(name, *_stable_real_args(torch.cat((xr, xi)), torch.cat((yi, yr))))
        return torch.complex(real, imag)
    return _call_stable(name, *_stable_real_args(left, right))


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
        return _spread(grad, other.shape) * math_other.conj()
    high = torch.complex128 if other.is_complex() else torch.float64
    grad = grad_output.to(device=other.device, dtype=high)
    return (_spread(grad, other.shape) * math_other.to(dtype=high).conj()).to(dtype=other.dtype)


def _expand_dim(tensor: torch.Tensor, dim: int, size: int) -> torch.Tensor:
    """``Tensor.expand`` along ``dim``. The result shares storage with ``tensor``.

    ``size`` may be a symbolic integer. Forcing it to ``int`` would freeze a
    dynamic batch.
    """
    shape = [*tensor.shape]
    shape[dim] = size
    return tensor.expand(shape)


if not _WASM:

    class _RepeatView(torch.autograd.Function):
        """``Tensor.expand`` of one axis, whose backward is ``sum2_dim``.

        A complex cotangent is reduced on each part. ``sum2_dim`` rejects
        complex storage, and a cancelled unit in one part has to survive.
        """

        generate_vmap_rule = True

        @staticmethod
        def forward(tensor, dim, size):
            return _expand_dim(tensor, dim, size)

        @staticmethod
        def setup_context(ctx, inputs, output):
            _tensor, ctx.dim, ctx.size = inputs
            del output

        @staticmethod
        def backward(ctx, grad):
            if grad is None:
                return None, None, None
            if grad.is_complex():
                # A conj or neg view stores the opposite sign. Resolve it first.
                live = _resolve_live(grad)
                total = torch.complex(
                    sum2_dim_op(live.real, ctx.dim, True),
                    sum2_dim_op(live.imag, ctx.dim, True),
                )
            else:
                total = sum2_dim_op(grad, ctx.dim, True)
            return total.to(dtype=grad.dtype), None, None

        @staticmethod
        def jvp(ctx, tangent, _dim, _size):
            return _RepeatView.apply(tangent, ctx.dim, ctx.size)


def _apply_repeat_view(tensor: torch.Tensor, dim: int, size: int) -> torch.Tensor:
    with _rgs_autograd.function_dispatch():
        return _RepeatView.apply(tensor, dim, size)


if not _WASM:
    # Dynamo refuses a Function that defines jvp. One without jvp loses its
    # second derivative there, and torch.func.jacrev(torch.func.grad(f)) is 0.
    # The graph holds this call instead, and AOTAutograd runs the body.
    _apply_repeat_view = torch.compiler.allow_in_graph(_apply_repeat_view)


def _repeat_view(tensor: torch.Tensor, dim: int, size: int) -> torch.Tensor:
    """Repeat ``tensor`` along ``dim`` without copying it.

    The forward is ``Tensor.expand``. Its usual adjoint is ``torch.sum``, so a
    batch ``[1e16, 1, -1e16]`` contributes 0. This backward is ``sum2_dim``.
    ``broadcast_dim`` copies, and the stable library has no CUDA kernel for it,
    so CUDA uses this view as well. No dispatcher op stands for the view: the
    fake of an op is a new tensor, and a trace would then copy the partner.
    """
    if tensor.shape[dim] == size:
        return tensor
    recording = torch.is_grad_enabled() or torch._C._are_functorch_transforms_active()
    if _WASM or not recording:
        return _expand_dim(tensor, dim, size)
    return _apply_repeat_view(tensor, dim, size)


def _resolved_once(tensor: torch.Tensor) -> torch.Tensor:
    """Resolve conj and neg on one copy of each stride-0 axis, then expand it back."""
    single = tensor
    for axis in range(tensor.dim()):
        if tensor.stride(axis) == 0 and tensor.shape[axis] > 1:
            single = single.narrow(axis, 0, 1)
    return torch.resolve_neg(torch.resolve_conj(single)).expand(tensor.shape)


if not _WASM:

    class _ResolveRepeated(torch.autograd.Function):
        """``_resolved_once`` with the derivative of a plain resolve, the identity.

        Selecting one row and repeating it has the same value. Its backward puts
        the cotangent of every row into row 0, which is not the gradient with
        respect to the repeated tensor.
        """

        @staticmethod
        def forward(tensor):
            return _resolved_once(tensor)

        @staticmethod
        def setup_context(ctx, inputs, output):
            del ctx, inputs, output

        @staticmethod
        def vmap(info, in_dims, tensor):
            # ``apply`` reaches the next transform. A tensor op here does not.
            del info
            return _ResolveRepeated.apply(tensor), in_dims[0]

        @staticmethod
        def backward(ctx, grad):
            return grad

        @staticmethod
        def jvp(ctx, tangent):
            return _resolved_view(tangent)


def _apply_resolve_repeated(tensor: torch.Tensor) -> torch.Tensor:
    with _rgs_autograd.function_dispatch():
        return _ResolveRepeated.apply(tensor)


if not _WASM:
    # Dynamo refuses a Function that defines jvp, as for ``_apply_repeat_view``.
    _apply_resolve_repeated = torch.compiler.allow_in_graph(_apply_resolve_repeated)


def _resolved_view(tensor: torch.Tensor) -> torch.Tensor:
    """``tensor`` without conj or neg. A repeated axis keeps stride 0.

    A view of a conj or neg dual aborts in PyTorch, because the tangent does not
    have the layout of the primal. A vmap rule calls this before it moves,
    selects, or reshapes a tensor. A plain tensor is returned unchanged.
    A functorch batch hides the outer batch axis. The Function's vmap rule reads
    the strides of the tensor below it, where that axis is visible.
    """
    if not (torch.is_conj(tensor) or torch.is_neg(tensor)):
        return tensor
    repeated = torch._C._functorch.is_batchedtensor(tensor) or any(
        tensor.stride(axis) == 0 and tensor.shape[axis] > 1 for axis in range(tensor.dim())
    )
    if not repeated:
        return torch.resolve_neg(torch.resolve_conj(tensor))
    recording = torch.is_grad_enabled() or torch._C._are_functorch_transforms_active()
    if _WASM or not recording:
        return _resolved_once(tensor)
    return _apply_resolve_repeated(tensor)


def _spread_via_view(row: torch.Tensor, shape, dim: int | None) -> torch.Tensor:
    """Broadcast with the repeat view. CUDA has no ``broadcast_dim`` kernel."""
    if row.is_complex():
        return torch.complex(
            _spread_via_view(row.real, shape, dim),
            _spread_via_view(row.imag, shape, dim),
        )
    if dim is None:
        return _repeat_view(row.reshape(1), 0, math.prod(shape)).reshape(shape)
    return _repeat_view(row, dim, shape[dim])


def _spread(row: torch.Tensor, shape, dim: int | None = None) -> torch.Tensor:
    """Broadcast ``row`` to ``shape`` along ``dim``, or a scalar along every axis.

    A dense CPU cotangent that autograd is recording uses ``broadcast_dim``.
    Its adjoint is ``sum2_dim``. A compiled backward has grad mode off, so it
    stays an expand and the pointwise kernel fuses. An opaque ``broadcast_dim``
    there is a copy of the whole cotangent. CUDA has no kernel for that copy,
    so a recorded CUDA cotangent uses the repeat view.
    """
    recording = torch.is_grad_enabled() or torch._C._are_functorch_transforms_active()
    if recording and not _WASM and row.device.type == "cuda":
        return _spread_via_view(row, shape, dim)
    on_kernel = not _WASM and (row.device.type == "cpu" or not _STABLE_LOADED)
    if not recording or not on_kernel:
        return row.expand(shape)
    if row.is_complex() and not _WASM:
        return torch.complex(
            _spread(row.real, shape, dim),
            _spread(row.imag, shape, dim),
        )
    if dim is None:
        return broadcast_dim_op(row.reshape(1), 0, math.prod(shape)).reshape(shape)
    return broadcast_dim_op(row, dim, shape[dim])


def _require_same_shape(x: torch.Tensor, y: torch.Tensor, op_name: str) -> None:
    if x.shape != y.shape:
        raise ValueError(
            f"rgsafemath::{op_name} requires identical shapes, "
            f"got {tuple(x.shape)} and {tuple(y.shape)}"
        )


def _require_same_rows(name: str, x: torch.Tensor, y: torch.Tensor) -> None:
    """The scalar op refuses these shapes. Flattened rows of one size would hide them."""
    if x.shape != y.shape:
        raise ValueError(
            f"rgsafemath::{name} requires identical shapes, "
            f"got {tuple(x.shape[1:])} and {tuple(y.shape[1:])}"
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
    if _STABLE_LOADED and x.device.type != "cuda":
        return _stable_unary("sum2", x, cuda_ok=True, cast_back=False)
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
    return _spread(grad, ctx.x_shape).clone()


_register_autograd(sum2_op, "rgsafemath::sum2", _sum2_backward, _sum2_setup_context)


# ---------------------------------------------------------------------------
# 2. rgsafemath::repro_sum (zero-copy CPU DLPack or bit-exact CUDA ReproAcc)
# ---------------------------------------------------------------------------
@_define_op("rgsafemath::repro_sum")
def repro_sum_op(x: torch.Tensor) -> torch.Tensor:
    if _WASM:
        return _wk.torch_reduction(x, "repro")
    if _STABLE_LOADED and x.device.type != "cuda":
        return _stable_unary("repro_sum", x, cuda_ok=True, cast_back=False)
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


def _vmap_active() -> bool:
    """True when vmap is on the functorch stack, including under grad or jvp.

    The top frame may be grad or jvp. A non-batched grad or jvp has no vmap
    frame, so the scalar body stays in charge.
    """
    if not torch._C._are_functorch_transforms_active():
        return False
    stack = torch._C._functorch.get_interpreter_stack()
    if not stack:
        return False
    vmap = torch._C._functorch.TransformType.Vmap
    return any(frame.key() == vmap for frame in stack)


def _batched_argument(*tensors: torch.Tensor) -> bool:
    """True when vmap has wrapped an argument. A captured tensor is not."""
    return any(torch._C._functorch.is_batchedtensor(tensor) for tensor in tensors)


# ---------------------------------------------------------------------------
# 3. rgsafemath::dot2 (zero-copy CPU DLPack or device-resident CUDA kernel)
# ---------------------------------------------------------------------------
@_define_op("rgsafemath::dot2")
def dot2_op(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    if _WASM:
        _require_same_shape(x, y, "dot2")
        return _wk.torch_dot(x, y, "dot2")
    if _STABLE_LOADED and x.device.type != "cuda":
        # vmap runs this Python body. Packing an empty complex batch with
        # reshape(-1) is ambiguous. The registered op's batch rule owns a
        # batched complex argument. A grad or jvp with no vmap, and a call
        # whose arguments are not batched, stays on the scalar body.
        if (x.is_complex() or y.is_complex()) and _vmap_active() and _batched_argument(x, y):
            _require_storage("dot2", (x, y))
            return _stable_op("dot2")(x, y)
        return _stable_binary("dot2", x, y, cuda_ok=True, cast_back=False)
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
    if _STABLE_LOADED and x.device.type != "cuda":
        if (x.is_complex() or y.is_complex()) and _vmap_active() and _batched_argument(x, y):
            _require_storage("repro_dot", (x, y))
            return _stable_op("repro_dot")(x, y)
        return _stable_binary("repro_dot", x, y, cuda_ok=True, cast_back=False)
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
    if _STABLE_LOADED and x.device.type != "cuda":
        return _stable_unary("erfcx", x, cuda_ok=True, cast_back=True)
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
    if _STABLE_LOADED and x.device.type != "cuda":
        return _stable_binary("erfcx_deriv", x, y, cuda_ok=True, cast_back=True)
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
    if _STABLE_LOADED and z.device.type != "cuda":
        return _stable_unary("lambert_w0", z, cuda_ok=False, cast_back=True)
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
    if _STABLE_LOADED and x.device.type != "cuda":
        return _stable_unary("log_sum_exp", x, cuda_ok=False, cast_back=False)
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
    probs = torch.exp(source.to(dtype=torch.float64) - _spread(lse, x.shape))
    grad = _spread(grad_output.to(dtype=torch.float64), x.shape)
    return (grad * probs).to(dtype=x.dtype)


_register_autograd(log_sum_exp_op, "rgsafemath::log_sum_exp", _lse_backward, _lse_setup)


def _norm_dim(dim: int, ndim: int, op_name: str) -> int:
    original = dim
    if dim < 0:
        dim += ndim
    if dim < 0 or dim >= ndim:
        raise IndexError(f"rgsafemath::{op_name} dim {original} is out of range for rank {ndim}")
    return dim


def _reduced_shape(shape: torch.Size, dim: int, keepdim: bool) -> list[int]:
    sizes = list(shape)
    if keepdim:
        sizes[dim] = 1
    else:
        del sizes[dim]
    return sizes


def _row_counts(moved: torch.Tensor) -> tuple[int, int, tuple[int, ...]]:
    """Row count, reduced width, and the leading shape of ``moved``."""
    width = int(moved.shape[-1])
    leading = tuple(int(size) for size in moved.shape[:-1])
    rows = 1
    for size in leading:
        rows *= size
    return rows, width, leading


def _moved_last(storage: torch.Tensor, dim: int) -> torch.Tensor:
    """Float64 contiguous storage with ``dim`` last. CUDA stays on device."""
    moved = storage.movedim(dim, -1).contiguous()
    if moved.dtype == torch.float64:
        return moved
    if moved.device.type == "cuda":
        raise TypeError(
            f"rgsafemath CUDA kernel requires float64 (got {moved.dtype}); "
            "no silent host upcast and no silent precision downgrade."
        )
    return moved.to(dtype=torch.float64)


def _cpu_matrix(moved: torch.Tensor) -> np.ndarray:
    """C-contiguous ``(rows, width)`` view of ``moved``. An empty matrix is allocated.

    The row kernels only read. A contiguous tensor is the DLPack view, not a copy.
    """
    rows, width, _ = _row_counts(moved)
    if rows == 0 or width == 0:
        return np.zeros((rows, width), dtype=np.float64)
    return _dlpack_array(moved).reshape(rows, width)


def _launch_rows(
    op_name: str,
    symbol: str,
    tensors: tuple[torch.Tensor, ...],
    out: torch.Tensor,
    rows: int,
    width: int,
) -> None:
    """Launch one device kernel for every row. No host copy."""
    device = out.device
    lib = _get_cuda_lib(op_name, device)
    fn = _cuda_symbol(lib, symbol, op_name)
    args: list = [ctypes.c_void_p(tensor.data_ptr()) for tensor in tensors]
    args.extend(
        (
            ctypes.c_size_t(rows),
            ctypes.c_size_t(width),
            ctypes.c_void_p(out.data_ptr()),
        )
    )
    with torch.cuda.device(device):
        stream = torch.cuda.current_stream(device).cuda_stream
        args.append(ctypes.c_void_p(stream))
        rc = fn(*args)
    _check_cuda_rc(rc, op_name)


def _place_reduced(
    values: torch.Tensor,
    leading: tuple[int, ...],
    dim: int,
    keepdim: bool,
) -> torch.Tensor:
    tensor = values.reshape(leading)
    if keepdim:
        return tensor.unsqueeze(dim)
    return tensor


def _fill_reduced(origin: torch.Tensor, dim: int, keepdim: bool, value: float) -> torch.Tensor:
    dim = _norm_dim(dim, origin.dim(), "sum2_dim")
    shape = _reduced_shape(origin.shape, dim, keepdim)
    return torch.full(shape, value, dtype=torch.float64, device=origin.device)


# ---------------------------------------------------------------------------
# 6b. Means and dimension kernels (one rgsafemath call per reduction)
# ---------------------------------------------------------------------------
@_define_op("rgsafemath::mean2")
def mean2_op(x: torch.Tensor) -> torch.Tensor:
    """Mean of a whole tensor. The count divides the Sum2 pair, rounded once."""
    if _WASM:
        return _wk.torch_mean2(x)
    if _STABLE_LOADED and x.device.type != "cuda":
        return _stable_unary("mean2", x, cuda_ok=True, cast_back=False)
    return _mean2_kernel(x)


def _mean2_kernel(x: torch.Tensor) -> torch.Tensor:
    route = _route((x,), "mean2", cuda_ok=True)
    storage, structural_zero = _prepare(x, "mean2", zero_short_circuit=True)
    if structural_zero:
        return _real_scalar(0.0 if x.numel() else math.nan, x.device)
    if route == "cuda":
        wide = storage.reshape(-1).contiguous()
        out = wide.new_empty(())
        count = wide.new_full((), float(wide.numel()))
        lib = _get_cuda_lib("mean2", wide.device)
        fn = _cuda_symbol(lib, "rgsafemath_cuda_mean2_f64", "mean2")
        with torch.cuda.device(wide.device):
            stream = torch.cuda.current_stream(wide.device).cuda_stream
            rc = fn(
                ctypes.c_void_p(wide.data_ptr()),
                ctypes.c_size_t(wide.numel()),
                ctypes.c_void_p(count.data_ptr()),
                ctypes.c_void_p(out.data_ptr()),
                ctypes.c_void_p(stream),
            )
        _check_cuda_rc(rc, "mean2")
        return out
    flat = _dlpack_array(_promote_real(storage)).reshape(-1)
    return _real_scalar(float(_sm.mean2(flat)), x.device)


_publish_python_kernel("mean2", "mean2(Tensor x) -> Tensor", _mean2_kernel)


@_register_fake(mean2_op, "rgsafemath::mean2")
def _mean2_fake(x: torch.Tensor) -> torch.Tensor:
    _route((x,), "mean2", cuda_ok=True)
    return _abstract_scalar(x, torch.float64)


def _mean2_setup(ctx, inputs, output):
    (x,) = inputs
    ctx.x_shape = tuple(x.shape)
    ctx.x_dtype = x.dtype
    ctx.x_device = x.device
    ctx.count = x.numel()


def _mean2_backward(ctx, grad_output: torch.Tensor):
    grad = grad_output.to(device=ctx.x_device, dtype=torch.float64)
    scale = 0.0 if ctx.count == 0 else 1.0 / ctx.count
    return _spread(grad * scale, ctx.x_shape).clone().to(dtype=ctx.x_dtype)


_register_autograd(mean2_op, "rgsafemath::mean2", _mean2_backward, _mean2_setup)


@_define_op("rgsafemath::mean2_by")
def mean2_by_op(x: torch.Tensor, count: torch.Tensor) -> torch.Tensor:
    """Divide the Sum2 accumulator of ``x`` by the scalar ``count``."""
    if _WASM:
        return _wk.torch_mean2_by(x, count)
    if _STABLE_LOADED and x.device.type != "cuda":
        _stable_guard("mean2_by", (x, count), cuda_ok=True)
        if count.ndim != 0:
            raise ValueError("rgsafemath::mean2_by count must be a scalar")
        return _call_stable("mean2_by", _stable_f64(x, "mean2_by"), _stable_f64(count, "mean2_by"))
    route = _route((x, count), "mean2_by", cuda_ok=True)
    if count.ndim != 0:
        raise ValueError("rgsafemath::mean2_by count must be a scalar")
    storage, structural_zero = _prepare(x, "mean2_by", zero_short_circuit=True)
    counted, _ = _prepare(count, "mean2_by", zero_short_circuit=False)
    if structural_zero:
        zero = torch.zeros((), dtype=torch.float64, device=x.device)
        empty = counted.to(dtype=torch.float64)
        return torch.where(empty == 0, torch.full_like(zero, math.nan), zero)
    if route == "cuda":
        wide = storage.reshape(-1).contiguous()
        out = wide.new_empty(())
        lib = _get_cuda_lib("mean2_by", wide.device)
        fn = _cuda_symbol(lib, "rgsafemath_cuda_mean2_f64", "mean2_by")
        with torch.cuda.device(wide.device):
            stream = torch.cuda.current_stream(wide.device).cuda_stream
            rc = fn(
                ctypes.c_void_p(wide.data_ptr()),
                ctypes.c_size_t(wide.numel()),
                ctypes.c_void_p(counted.data_ptr()),
                ctypes.c_void_p(out.data_ptr()),
                ctypes.c_void_p(stream),
            )
        _check_cuda_rc(rc, "mean2_by")
        return out
    flat = _dlpack_array(_promote_real(storage)).reshape(-1)
    divisor = float(_dlpack_array(_promote_real(counted)).reshape(-1)[0])
    return _real_scalar(float(_sm.mean2_by(flat, divisor)), x.device)


@_register_fake(mean2_by_op, "rgsafemath::mean2_by")
def _mean2_by_fake(x: torch.Tensor, count: torch.Tensor) -> torch.Tensor:
    _route((x, count), "mean2_by", cuda_ok=True)
    if count.ndim != 0:
        raise ValueError("rgsafemath::mean2_by count must be a scalar")
    return _abstract_scalar(x, torch.float64)


def _mean2_by_setup(ctx, inputs, output):
    x, count = inputs
    ctx.save_for_backward(count, output)
    ctx.x_shape = tuple(x.shape)
    ctx.x_dtype = x.dtype
    ctx.x_device = x.device


def _mean2_by_backward(ctx, grad_output: torch.Tensor):
    count, mean = ctx.saved_tensors
    grad = grad_output.to(device=ctx.x_device, dtype=torch.float64)
    divisor = count.to(device=ctx.x_device, dtype=torch.float64)
    safe = torch.where(divisor == 0, torch.ones_like(divisor), divisor)
    grad_x = _spread(grad / safe, ctx.x_shape).clone()
    grad_count = torch.where(divisor == 0, torch.zeros_like(grad), -grad * mean / safe)
    return grad_x.to(dtype=ctx.x_dtype), grad_count.to(dtype=count.dtype)


_register_autograd(mean2_by_op, "rgsafemath::mean2_by", _mean2_by_backward, _mean2_by_setup)


@_define_op("rgsafemath::sum2_dim")
def sum2_dim_op(x: torch.Tensor, dim: int, keepdim: bool) -> torch.Tensor:
    """Sum2 along one axis, one kernel for every row."""
    if _WASM:
        return _wk.torch_sum2_dim(x, dim, keepdim)
    if _STABLE_LOADED and x.device.type != "cuda":
        _stable_guard("sum2_dim", (x,), cuda_ok=True)
        dim = _norm_dim(dim, x.dim(), "sum2_dim")
        return _call_stable("sum2_dim", _stable_f64(x, "sum2_dim"), dim, bool(keepdim))
    route = _route((x,), "sum2_dim", cuda_ok=True)
    dim = _norm_dim(dim, x.dim(), "sum2_dim")
    storage, structural_zero = _prepare(x, "sum2_dim", zero_short_circuit=True)
    if structural_zero:
        return _fill_reduced(x, dim, keepdim, 0.0)
    moved = _moved_last(storage, dim)
    rows, width, leading = _row_counts(moved)
    if route == "cuda":
        out = moved.new_empty(leading)
        _launch_rows(
            "sum2_dim",
            "rgsafemath_cuda_sum2_rows_acc_f64",
            (moved,),
            out.reshape(-1),
            rows,
            width,
        )
        return _place_reduced(out, leading, dim, keepdim)
    reduced = torch.from_numpy(np.ascontiguousarray(_sm.sum2_rows(_cpu_matrix(moved))))
    return _place_reduced(reduced, leading, dim, keepdim)


@_register_fake(sum2_dim_op, "rgsafemath::sum2_dim")
def _sum2_dim_fake(x: torch.Tensor, dim: int, keepdim: bool) -> torch.Tensor:
    _route((x,), "sum2_dim", cuda_ok=True)
    dim = _norm_dim(dim, x.dim(), "sum2_dim")
    return x.new_empty(_reduced_shape(x.shape, dim, keepdim), dtype=torch.float64)


def _broadcast_dim_kernel(x: torch.Tensor, dim: int, size: int) -> torch.Tensor:
    _reject_kind(x, "broadcast_dim")
    return x.expand(_broadcast_shape(x, dim, size)).clone()


def _broadcast_shape(x: torch.Tensor, dim: int, size: int) -> list[int]:
    dim = _norm_dim(dim, x.dim(), "broadcast_dim")
    if x.shape[dim] != 1:
        raise ValueError(f"rgsafemath::broadcast_dim needs size 1 at dim {dim}, got {x.shape[dim]}")
    return [*x.shape[:dim], size, *x.shape[dim + 1 :]]


@_define_op("rgsafemath::broadcast_dim")
def broadcast_dim_op(x: torch.Tensor, dim: int, size: int) -> torch.Tensor:
    """Repeat an axis of length 1. This is the adjoint of ``sum2_dim`` with ``keepdim``."""
    if _WASM:
        return _wk.torch_broadcast_dim(x, dim, size)
    if _STABLE_LOADED:
        _require_storage("broadcast_dim", (x,))
        return _call_stable("broadcast_dim", x, dim, size)
    return _broadcast_dim_kernel(x, dim, size)


_publish_python_kernel(
    "broadcast_dim",
    "broadcast_dim(Tensor x, SymInt dim, SymInt size) -> Tensor",
    _broadcast_dim_kernel,
)


@_register_fake(broadcast_dim_op, "rgsafemath::broadcast_dim")
def _broadcast_dim_fake(x: torch.Tensor, dim: int, size: int) -> torch.Tensor:
    return x.new_empty(_broadcast_shape(x, dim, size))


def _broadcast_dim_setup(ctx, inputs, output):
    x, dim, _size = inputs
    ctx.x_dtype = x.dtype
    ctx.dim = dim


def _broadcast_dim_backward(ctx, grad_output: torch.Tensor):
    summed = sum2_dim_op(grad_output, ctx.dim, keepdim=True)
    return summed.to(dtype=ctx.x_dtype), None, None


_register_autograd(
    broadcast_dim_op, "rgsafemath::broadcast_dim", _broadcast_dim_backward, _broadcast_dim_setup
)


def _sum2_dim_setup(ctx, inputs, output):
    x, dim, keepdim = inputs
    ctx.x_shape = tuple(x.shape)
    ctx.x_dtype = x.dtype
    ctx.x_device = x.device
    ctx.dim = _norm_dim(int(dim), x.dim(), "sum2_dim")
    ctx.keepdim = bool(keepdim)


def _sum2_dim_backward(ctx, grad_output: torch.Tensor):
    grad = grad_output.to(device=ctx.x_device, dtype=torch.float64)
    if not ctx.keepdim:
        grad = grad.unsqueeze(ctx.dim)
    expanded = _spread(grad, ctx.x_shape, ctx.dim).clone()
    return expanded.to(dtype=ctx.x_dtype), None, None


_register_autograd(sum2_dim_op, "rgsafemath::sum2_dim", _sum2_dim_backward, _sum2_dim_setup)


@_define_op("rgsafemath::mean2_dim")
def mean2_dim_op(x: torch.Tensor, dim: int, keepdim: bool) -> torch.Tensor:
    """Mean along one axis. The width divides each Sum2 pair, rounded once."""
    if _WASM:
        return _wk.torch_mean2_dim(x, dim, keepdim)
    if _STABLE_LOADED and x.device.type != "cuda":
        _stable_guard("mean2_dim", (x,), cuda_ok=True)
        dim = _norm_dim(dim, x.dim(), "mean2_dim")
        return _call_stable("mean2_dim", _stable_f64(x, "mean2_dim"), dim, bool(keepdim))
    route = _route((x,), "mean2_dim", cuda_ok=True)
    dim = _norm_dim(dim, x.dim(), "mean2_dim")
    storage, structural_zero = _prepare(x, "mean2_dim", zero_short_circuit=True)
    if structural_zero:
        return _fill_reduced(x, dim, keepdim, 0.0 if x.shape[dim] else math.nan)
    moved = _moved_last(storage, dim)
    rows, width, leading = _row_counts(moved)
    if route == "cuda":
        out = moved.new_empty(leading)
        _launch_rows(
            "mean2_dim",
            "rgsafemath_cuda_mean2_rows_f64",
            (moved,),
            out.reshape(-1),
            rows,
            width,
        )
        return _place_reduced(out, leading, dim, keepdim)
    reduced = torch.from_numpy(np.ascontiguousarray(_sm.mean2_rows(_cpu_matrix(moved))))
    return _place_reduced(reduced, leading, dim, keepdim)


@_register_fake(mean2_dim_op, "rgsafemath::mean2_dim")
def _mean2_dim_fake(x: torch.Tensor, dim: int, keepdim: bool) -> torch.Tensor:
    _route((x,), "mean2_dim", cuda_ok=True)
    dim = _norm_dim(dim, x.dim(), "mean2_dim")
    return x.new_empty(_reduced_shape(x.shape, dim, keepdim), dtype=torch.float64)


def _mean2_dim_setup(ctx, inputs, output):
    x, dim, keepdim = inputs
    ctx.x_shape = tuple(x.shape)
    ctx.x_dtype = x.dtype
    ctx.x_device = x.device
    ctx.dim = _norm_dim(int(dim), x.dim(), "mean2_dim")
    ctx.keepdim = bool(keepdim)
    ctx.width = int(x.shape[ctx.dim])


def _mean2_dim_backward(ctx, grad_output: torch.Tensor):
    grad = grad_output.to(device=ctx.x_device, dtype=torch.float64)
    if not ctx.keepdim:
        grad = grad.unsqueeze(ctx.dim)
    scale = 0.0 if ctx.width == 0 else 1.0 / ctx.width
    return _spread(grad * scale, ctx.x_shape, ctx.dim).clone().to(dtype=ctx.x_dtype), None, None


_register_autograd(mean2_dim_op, "rgsafemath::mean2_dim", _mean2_dim_backward, _mean2_dim_setup)


@_define_op("rgsafemath::log_sum_exp_dim")
def log_sum_exp_dim_op(x: torch.Tensor, dim: int, keepdim: bool) -> torch.Tensor:
    """Certified log-sum-exp along one axis, one kernel for every row."""
    if _WASM:
        return _wk.torch_log_sum_exp_dim(x, dim, keepdim)
    if _STABLE_LOADED and x.device.type != "cuda":
        _stable_guard("log_sum_exp_dim", (x,), cuda_ok=True)
        dim = _norm_dim(dim, x.dim(), "log_sum_exp_dim")
        return _call_stable(
            "log_sum_exp_dim", _stable_f64(x, "log_sum_exp_dim"), dim, bool(keepdim)
        )
    route = _route((x,), "log_sum_exp_dim", cuda_ok=True)
    dim = _norm_dim(dim, x.dim(), "log_sum_exp_dim")
    storage, structural_zero = _prepare(x, "log_sum_exp_dim", zero_short_circuit=True)
    if structural_zero:
        return _fill_reduced(x, dim, keepdim, _lse_of_zeros(x.shape[dim]))
    moved = _moved_last(storage, dim)
    rows, width, leading = _row_counts(moved)
    if route == "cuda":
        out = moved.new_empty(leading)
        _launch_rows(
            "log_sum_exp_dim",
            "rgsafemath_cuda_log_sum_exp_rows_f64",
            (moved,),
            out.reshape(-1),
            rows,
            width,
        )
        return _place_reduced(out, leading, dim, keepdim)
    reduced = torch.from_numpy(np.ascontiguousarray(_sm.log_sum_exp_rows(_cpu_matrix(moved))))
    return _place_reduced(reduced, leading, dim, keepdim)


@_register_fake(log_sum_exp_dim_op, "rgsafemath::log_sum_exp_dim")
def _lse_dim_fake(x: torch.Tensor, dim: int, keepdim: bool) -> torch.Tensor:
    _route((x,), "log_sum_exp_dim", cuda_ok=True)
    dim = _norm_dim(dim, x.dim(), "log_sum_exp_dim")
    return x.new_empty(_reduced_shape(x.shape, dim, keepdim), dtype=torch.float64)


def _lse_dim_setup(ctx, inputs, output):
    (x, dim, keepdim) = inputs
    ctx.save_for_backward(x, output)
    ctx.dim = _norm_dim(int(dim), x.dim(), "log_sum_exp_dim")
    ctx.keepdim = bool(keepdim)


def _lse_dim_backward(ctx, grad_output: torch.Tensor):
    x, lse = ctx.saved_tensors
    source = _resolve_live(x) if torch.is_conj(x) or torch.is_neg(x) else x
    shifted = lse if ctx.keepdim else lse.unsqueeze(ctx.dim)
    probs = torch.exp(source.to(dtype=torch.float64) - _spread(shifted, x.shape, ctx.dim))
    grad = grad_output.to(dtype=torch.float64)
    if not ctx.keepdim:
        grad = grad.unsqueeze(ctx.dim)
    return (_spread(grad, x.shape, ctx.dim) * probs).to(dtype=x.dtype), None, None


_register_autograd(
    log_sum_exp_dim_op, "rgsafemath::log_sum_exp_dim", _lse_dim_backward, _lse_dim_setup
)


@_define_op("rgsafemath::log_softmax_dim")
def log_softmax_dim_op(x: torch.Tensor, dim: int) -> torch.Tensor:
    """Log-softmax along one axis. One kernel writes every row."""
    if _WASM:
        return _wk.torch_log_softmax_dim(x, dim)
    if _STABLE_LOADED and x.device.type != "cuda":
        _stable_guard("log_softmax_dim", (x,), cuda_ok=True)
        dim = _norm_dim(dim, x.dim(), "log_softmax_dim")
        return _call_stable("log_softmax_dim", _stable_f64(x, "log_softmax_dim"), dim)
    route = _route((x,), "log_softmax_dim", cuda_ok=True)
    dim = _norm_dim(dim, x.dim(), "log_softmax_dim")
    storage, structural_zero = _prepare(x, "log_softmax_dim", zero_short_circuit=False)
    if structural_zero:
        width = int(x.shape[dim])
        total = _lse_of_zeros(width)
        filled = torch.full(x.shape, -total, dtype=torch.float64, device=x.device)
        return filled
    moved = _moved_last(storage, dim)
    rows, width, _ = _row_counts(moved)
    if route == "cuda":
        out = moved.new_empty(moved.shape)
        _launch_rows(
            "log_softmax_dim",
            "rgsafemath_cuda_log_softmax_rows_f64",
            (moved,),
            out.reshape(-1),
            rows,
            width,
        )
        return out.movedim(-1, dim).contiguous()
    matrix = _sm.log_softmax_rows(_cpu_matrix(moved))
    restored = torch.from_numpy(np.ascontiguousarray(matrix, dtype=np.float64)).reshape(moved.shape)
    return restored.movedim(-1, dim).contiguous()


@_register_fake(log_softmax_dim_op, "rgsafemath::log_softmax_dim")
def _log_softmax_dim_fake(x: torch.Tensor, dim: int) -> torch.Tensor:
    _route((x,), "log_softmax_dim", cuda_ok=True)
    _norm_dim(dim, x.dim(), "log_softmax_dim")
    return _abstract_like(x, torch.float64)


def _log_softmax_dim_setup(ctx, inputs, output):
    x, dim = inputs
    ctx.save_for_backward(output)
    ctx.dim = _norm_dim(int(dim), x.dim(), "log_softmax_dim")
    ctx.x_dtype = x.dtype


def _log_softmax_dim_backward(ctx, grad_output: torch.Tensor):
    (output,) = ctx.saved_tensors
    grad = grad_output.to(dtype=torch.float64)
    summed = sum2_dim_op(grad, ctx.dim, keepdim=True)
    probs = torch.exp(output)
    return (grad - probs * _spread(summed, grad.shape, ctx.dim)).to(dtype=ctx.x_dtype), None


_register_autograd(
    log_softmax_dim_op,
    "rgsafemath::log_softmax_dim",
    _log_softmax_dim_backward,
    _log_softmax_dim_setup,
)


@_define_op("rgsafemath::dot2_dim")
def dot2_dim_op(x: torch.Tensor, y: torch.Tensor, dim: int) -> torch.Tensor:
    """Dot2 along one shared axis, one kernel for every row."""
    if _WASM:
        return _wk.torch_dot2_dim(x, y, dim)
    if _STABLE_LOADED and x.device.type != "cuda":
        _stable_guard("dot2_dim", (x, y), cuda_ok=True)
        _require_same_shape(x, y, "dot2_dim")
        dim = _norm_dim(dim, x.dim(), "dot2_dim")
        return _call_stable("dot2_dim", _stable_f64(x, "dot2_dim"), _stable_f64(y, "dot2_dim"), dim)
    route = _route((x, y), "dot2_dim", cuda_ok=True)
    _require_same_shape(x, y, "dot2_dim")
    dim = _norm_dim(dim, x.dim(), "dot2_dim")
    left, _ = _prepare(x, "dot2_dim", zero_short_circuit=False)
    right, _ = _prepare(y, "dot2_dim", zero_short_circuit=False)
    moved_left = _moved_last(left, dim)
    moved_right = _moved_last(right, dim)
    rows, width, leading = _row_counts(moved_left)
    if route == "cuda":
        out = moved_left.new_empty(leading)
        _launch_rows(
            "dot2_dim",
            "rgsafemath_cuda_dot2_rows_acc_f64",
            (moved_left, moved_right),
            out.reshape(-1),
            rows,
            width,
        )
        return _place_reduced(out, leading, dim, False)
    reduced = torch.from_numpy(
        np.ascontiguousarray(_sm.dot2_rows(_cpu_matrix(moved_left), _cpu_matrix(moved_right)))
    )
    return _place_reduced(reduced, leading, dim, False)


@_register_fake(dot2_dim_op, "rgsafemath::dot2_dim")
def _dot2_dim_fake(x: torch.Tensor, y: torch.Tensor, dim: int) -> torch.Tensor:
    _route((x, y), "dot2_dim", cuda_ok=True)
    _require_same_shape(x, y, "dot2_dim")
    dim = _norm_dim(dim, x.dim(), "dot2_dim")
    return x.new_empty(_reduced_shape(x.shape, dim, False), dtype=torch.float64)


def _dot2_dim_setup(ctx, inputs, output):
    x, y, dim = inputs
    ctx.save_for_backward(x, y)
    ctx.dim = _norm_dim(int(dim), x.dim(), "dot2_dim")


def _dot2_dim_backward(ctx, grad_output: torch.Tensor):
    x, y = ctx.saved_tensors
    grad = _spread(grad_output.to(dtype=torch.float64).unsqueeze(ctx.dim), x.shape, ctx.dim)
    return (
        (grad * _resolve_live(y).to(dtype=torch.float64)).to(dtype=x.dtype),
        (grad * _resolve_live(x).to(dtype=torch.float64)).to(dtype=y.dtype),
        None,
    )


_register_autograd(dot2_dim_op, "rgsafemath::dot2_dim", _dot2_dim_backward, _dot2_dim_setup)


@_define_op("rgsafemath::log1mexp")
def log1mexp_op(x: torch.Tensor) -> torch.Tensor:
    """Elementwise ``log(1 - exp(-x))`` for ``x > 0``. The result stays float64."""
    if _WASM:
        return _wk.torch_log1mexp(x)
    if _STABLE_LOADED and x.device.type != "cuda":
        return _stable_unary("log1mexp", x, cuda_ok=False, cast_back=False)
    return _log1mexp_kernel(x)


def _log1mexp_kernel(x: torch.Tensor) -> torch.Tensor:
    """Certified ``log1mexp`` on the whole buffer. No ``RGSAFEMATH_STABLE_LIB``."""
    _route((x,), "log1mexp", cuda_ok=False)
    storage, _ = _prepare(x, "log1mexp", zero_short_circuit=False)
    out = _sm.log1mexp_slice(_dlpack_array(_promote_real(storage)))
    return torch.from_numpy(out).to(device=x.device)


_publish_python_kernel("log1mexp", "log1mexp(Tensor x) -> Tensor", _log1mexp_kernel)


@_register_fake(log1mexp_op, "rgsafemath::log1mexp")
def _log1mexp_fake(x: torch.Tensor) -> torch.Tensor:
    _route((x,), "log1mexp", cuda_ok=False)
    return _abstract_like(x, torch.float64)


def _log1mexp_setup(ctx, inputs, output):
    (x,) = inputs
    ctx.save_for_backward(x)


def _log1mexp_backward(ctx, grad_output: torch.Tensor) -> torch.Tensor:
    (x,) = ctx.saved_tensors
    high = _resolve_live(x).to(dtype=torch.float64)
    # 1 / expm1(a) stays finite for a tiny positive argument. exp(-a)/(1-exp(-a))
    # flushes the denominator to zero once a is below a float64 ulp of 1.
    # expm1(a) overflows past a = 709, and the derivative of its inverse is NaN
    # there. Far out the inverse is exp(-a) to rounding, whose derivative is not.
    far = high > 300.0
    near = 1.0 / torch.expm1(torch.where(far, torch.ones_like(high), high))
    deriv = torch.where(far, torch.exp(-high), near)
    return (grad_output.to(dtype=torch.float64) * deriv).to(dtype=x.dtype)


_register_autograd(log1mexp_op, "rgsafemath::log1mexp", _log1mexp_backward, _log1mexp_setup)


def _sigmoid_kernel_of(name: str, slice_kernel, x: torch.Tensor) -> torch.Tensor:
    """Float32 stays float32 in the Rust buffer kernel. A narrower dtype rounds from float64."""
    _route((x,), name, cuda_ok=False)
    storage, _ = _prepare(x, name, zero_short_circuit=False)
    work = storage if storage.dtype == torch.float32 else _promote_real(storage)
    out = torch.from_numpy(slice_kernel(_dlpack_array(work)))
    return out.to(device=x.device, dtype=x.dtype)


def _log_sigmoid_kernel(x: torch.Tensor) -> torch.Tensor:
    return _sigmoid_kernel_of("log_sigmoid", _sm.log_sigmoid_slice, x)


def _sigmoid_kernel(x: torch.Tensor) -> torch.Tensor:
    return _sigmoid_kernel_of("sigmoid", _sm.sigmoid_slice, x)


@_define_op("rgsafemath::log_sigmoid")
def log_sigmoid_op(x: torch.Tensor) -> torch.Tensor:
    """``log(1 / (1 + exp(-x)))`` in the dtype of ``x``, accurate in both tails."""
    if _WASM:
        return _wk.torch_log_sigmoid(x)
    if _STABLE_LOADED and x.device.type != "cuda":
        _require_storage("log_sigmoid", (x,))
        return _call_stable("log_sigmoid", x)
    return _log_sigmoid_kernel(x)


@_define_op("rgsafemath::sigmoid")
def sigmoid_op(x: torch.Tensor) -> torch.Tensor:
    """``1 / (1 + exp(-x))`` in the dtype of ``x``, accurate in the lower tail."""
    if _WASM:
        return _wk.torch_sigmoid(x)
    if _STABLE_LOADED and x.device.type != "cuda":
        _require_storage("sigmoid", (x,))
        return _call_stable("sigmoid", x)
    return _sigmoid_kernel(x)


_publish_python_kernel("log_sigmoid", "log_sigmoid(Tensor x) -> Tensor", _log_sigmoid_kernel)
_publish_python_kernel("sigmoid", "sigmoid(Tensor x) -> Tensor", _sigmoid_kernel)


@_register_fake(log_sigmoid_op, "rgsafemath::log_sigmoid")
def _log_sigmoid_fake(x: torch.Tensor) -> torch.Tensor:
    _route((x,), "log_sigmoid", cuda_ok=False)
    return _abstract_like(x, x.dtype)


@_register_fake(sigmoid_op, "rgsafemath::sigmoid")
def _sigmoid_fake(x: torch.Tensor) -> torch.Tensor:
    _route((x,), "sigmoid", cuda_ok=False)
    return _abstract_like(x, x.dtype)


def _sigmoid_setup(ctx, inputs, output):
    (x,) = inputs
    ctx.save_for_backward(x)


def _log_sigmoid_backward(ctx, grad_output: torch.Tensor) -> torch.Tensor:
    """``d log(sigmoid(x)) = sigmoid(-x) dx``, which stays in ``[0, 1]``."""
    (x,) = ctx.saved_tensors
    return grad_output * sigmoid_op(-_resolve_live(x))


def _sigmoid_backward(ctx, grad_output: torch.Tensor) -> torch.Tensor:
    (x,) = ctx.saved_tensors
    live = _resolve_live(x)
    return grad_output * (sigmoid_op(live) * sigmoid_op(-live))


_register_autograd(log_sigmoid_op, "rgsafemath::log_sigmoid", _log_sigmoid_backward, _sigmoid_setup)
_register_autograd(sigmoid_op, "rgsafemath::sigmoid", _sigmoid_backward, _sigmoid_setup)


# ---------------------------------------------------------------------------
# 7. rgsafemath::ozaki2_matmul & gemm_exact_residual (CPU-only, strict contract)
# ---------------------------------------------------------------------------
@_define_op("rgsafemath::ozaki2_matmul")
def ozaki2_matmul_op(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    if _WASM:
        _require_matmul_2d(a, b, "ozaki2_matmul")
        return _wk.torch_ozaki2_matmul(a, b)
    if _STABLE_LOADED and a.device.type != "cuda":
        return _stable_matmul("ozaki2_matmul", a, b)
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
    if _STABLE_LOADED and a.device.type != "cuda":
        return _stable_matmul("gemm_exact_residual", a, b, c)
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

    The kernel refuses an infinity or a NaN, and a cotangent can hold one. An entry
    whose row or column is not finite is the IEEE product instead.
    """
    zeros = torch.zeros((left.shape[0], right.shape[1]), dtype=torch.float64, device=left.device)
    left_ok = torch.isfinite(left)
    right_ok = torch.isfinite(right)
    exact = gemm_exact_residual_op(
        torch.where(left_ok, left, torch.zeros_like(left)),
        torch.where(right_ok, right, torch.zeros_like(right)),
        zeros,
    )
    finite = left_ok.all(dim=1, keepdim=True) & right_ok.all(dim=0, keepdim=True)
    return torch.where(finite, exact, -torch.matmul(left, right))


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
    x = _align_batch(x, x_bdim, info.batch_size)
    y = _align_batch(y, y_bdim, info.batch_size)
    return erfcx_deriv_op(x, y), 0


def _tied_empty(shape: tuple[int, ...], dtype: torch.dtype, *tensors: torch.Tensor) -> torch.Tensor:
    """Zeros of ``shape`` for a batch of size 0, attached to every tensor.

    ``Tensor.new_empty`` has no gradient edge, so ``backward`` raised. Each piece
    is the sum of a length-0 slice, which reads no row. The pieces have length 1,
    and their product keeps the mixed second gradient. ``sum2_dim`` rejects
    complex storage, so each part is reduced. A rule gets its inputs unwrapped, so
    ``sum2_dim`` runs on a plain length-0 slice and no rule at this level re-enters.
    """

    def piece(part: torch.Tensor) -> torch.Tensor:
        return sum2_dim_op(part.to(dtype=torch.float64), 0, False).reshape(1)

    total = None
    for tensor in tensors:
        flat = _resolved_view(tensor).reshape(tensor.numel())[:0]
        if flat.is_complex():
            zero = torch.complex(piece(flat.real), piece(flat.imag))
        else:
            zero = piece(flat)
        total = zero if total is None else total * zero
    return total.to(dtype=dtype).reshape((1,) * len(shape)).expand(shape).contiguous()


def _make_unary_reduction_vmap(op):
    def _vmap(info, in_dims, x):
        (x_bdim,) = in_dims
        if x_bdim is None:
            return op(x), None
        if info.batch_size == 0:
            return _tied_empty((0,), reduction_dtype(x.dtype), x), 0
        x = _resolved_view(_align_batch(x, x_bdim, info.batch_size))
        return torch.stack([op(x[i]) for i in range(info.batch_size)], dim=0), 0

    return _vmap


def _align_batch(tensor: torch.Tensor, bdim, batch: int) -> torch.Tensor:
    """Move a batched axis to the front, or repeat an unbatched tensor as a view.

    A leading batch axis is already in place. ``movedim`` on that axis reads
    storage, and a functorch wrapper around an outer batch has none.
    ``unsqueeze`` or ``movedim`` of a conj or neg dual aborts: the tangent view
    does not have the primal layout, so the forward tangent never runs. Those
    bits are resolved first. A repeated conj or neg row is resolved on that one
    row, on any axis, so the packed leading stride stays 0. A plain tensor stays
    on the view ``unsqueeze`` or ``movedim`` returns.
    A leading conj or neg batch is returned as it is. A rule that then selects
    or reshapes it calls ``_resolved_view`` first.
    """
    if bdim is None:
        return _repeat_view(_resolved_view(tensor).unsqueeze(0), 0, batch)
    if bdim == 0:
        return tensor
    return _resolved_view(tensor).movedim(bdim, 0)


def _as_row_matrix(tensor: torch.Tensor, batch: int) -> torch.Tensor:
    """``(batch, width)`` with an explicit width.

    ``reshape(batch, -1)`` cannot infer the width when an outer batch is empty.
    A matrix that already has that shape is returned unchanged, so a repeated
    row keeps leading stride 0. Any other shape is a view, so conj and neg are
    resolved before it.
    """
    if tensor.ndim == 2 and tensor.shape[0] == batch:
        return tensor
    width = 1
    for size in tensor.shape[1:]:
        width *= size
    return _resolved_view(tensor).reshape(batch, width)


def _repeats_one_complex_row(tensor: torch.Tensor) -> bool:
    """True for a complex matrix with leading stride 0.

    A functorch wrapper is not that expand. Nested vmap still packs the batch.
    """
    return (
        tensor.ndim == 2
        and tensor.is_complex()
        and tensor.shape[0] > 1
        and tensor.stride(0) == 0
        and not torch._C._functorch.is_batchedtensor(tensor)
    )


def _one_repeated_complex_row(tensor: torch.Tensor) -> torch.Tensor | None:
    """The single complex row behind a leading stride of 0.

    Conj and neg are resolved on that row only. Resolving the whole expand
    copies every repeated row, and the packed leading stride is no longer 0.
    A kernel reads this row. A gradient with respect to the repeated matrix
    does not pass through it.
    """
    if not _repeats_one_complex_row(tensor):
        return None
    row = torch.resolve_neg(torch.resolve_conj(tensor[0]))
    if row.is_contiguous():
        return row
    return row.contiguous()


def _pack_complex_parts(real: torch.Tensor, imag: torch.Tensor, rows: int) -> torch.Tensor:
    """``cat(real, imag)``. A 1-D row is packed once and expanded with stride 0."""
    if real.ndim == 1:
        packed = torch.cat((real, imag), dim=0)
        return packed.unsqueeze(0).expand(rows, packed.shape[0])
    return torch.cat((real, imag), dim=-1)


def _packed_complex_matrix(tensor: torch.Tensor) -> torch.Tensor:
    """Real and imag packed on the last axis. A repeated row is packed once."""
    row = _one_repeated_complex_row(tensor)
    if row is not None:
        return _pack_complex_parts(row.real, row.imag, tensor.shape[0])
    plain = torch.resolve_neg(torch.resolve_conj(tensor))
    return torch.cat((plain.real, plain.imag), dim=-1)


def _packed_complex_partners(tensor: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """``(cat(real, -imag), cat(imag, real))`` for the bilinear complex product."""
    row = _one_repeated_complex_row(tensor)
    if row is not None:
        rows = tensor.shape[0]
        return (
            _pack_complex_parts(row.real, -row.imag, rows),
            _pack_complex_parts(row.imag, row.real, rows),
        )
    plain = torch.resolve_neg(torch.resolve_conj(tensor))
    return (
        torch.cat((plain.real, -plain.imag), dim=-1),
        torch.cat((plain.imag, plain.real), dim=-1),
    )


def _conj_row_resolved(tensor: torch.Tensor) -> torch.Tensor:
    """Resolve one repeated conj or neg row before a custom op copies it.

    ``repro_dot_rows`` materializes conj and neg before the kernel runs.
    Doing that to the whole expand would drop leading stride 0. Resolving
    this one row and repeating it keeps the stride, and the kernel packs
    that row once.
    """
    return _resolved_view(tensor) if _repeats_one_complex_row(tensor) else tensor


def _repro_rows_call(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Rows kernel. A repeated conj or neg row is resolved before the op."""
    return _repro_dot_rows_op(_conj_row_resolved(x), _conj_row_resolved(y))


def _complex_rows_value(left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
    """Two real ``dot2_dim`` calls, one packed half each.

    The real part is ``(xr, xi) · (yr, -yi)`` and the imaginary part is
    ``(xr, xi) · (yi, yr)``. Conj and neg are resolved on the row that is
    packed. A repeated row keeps leading stride 0. ``dot2_dim`` has no
    stride-0 kernel, so its contiguous copy still happens inside that op.
    """
    packed = _packed_complex_matrix(left)
    real_partner, imag_partner = _packed_complex_partners(right)
    real = dot2_dim_op(packed, real_partner, -1)
    imag = dot2_dim_op(packed, imag_partner, -1)
    return torch.complex(real, imag)


if not _WASM:

    class _ComplexDot2Rows(torch.autograd.Function):
        """Complex ``dot2`` rows. The value is packed ``dot2``; the tangent is ``repro_dot``.

        Differentiating the packed ``dot2_dim`` calls under ``vmap`` is not the
        scalar ``repro_dot`` tangent. This jvp calls ``repro_dot_rows``.
        """

        @staticmethod
        def forward(x, y):
            with torch.no_grad():
                return _complex_rows_value(x.detach(), y.detach())

        @staticmethod
        def setup_context(ctx, inputs, output):
            del output
            x, y = inputs
            ctx.save_for_backward(x, y)
            ctx.save_for_forward(x, y)

        @staticmethod
        def backward(ctx, grad):
            x, y = ctx.saved_tensors
            return _rows_pullback(grad, y), _rows_pullback(grad, x)

        @staticmethod
        def vmap(info, in_dims, x, y):
            """Batch the packed rows. Drop only the reduced axis."""
            x_bdim, y_bdim = in_dims
            if x_bdim is None and y_bdim is None:
                return _complex_rows_value(x, y), None
            x = _align_batch(x, x_bdim, info.batch_size)
            y = _align_batch(y, y_bdim, info.batch_size)
            if x.shape != y.shape:
                raise ValueError(
                    "rgsafemath::dot2 requires identical shapes, "
                    f"got {tuple(x.shape)} and {tuple(y.shape)}"
                )
            if info.batch_size == 0:
                return _tied_empty(x.shape[:-1], reduction_dtype(x.dtype), x, y), 0
            return _complex_rows_value(x, y), 0

        @staticmethod
        def jvp(ctx, tx, ty):
            """``repro_dot_rows`` of the saved rows.

            ``Function.jvp`` runs with forward mode off, so a second ``jvp``
            of complex ``vmap(dot2)`` was a silent zero. Recording the outer
            level differentiates this tangent. The primal of that dual is the
            first tangent. The rows stay the batched kernel, not one scalar
            call per row.
            """
            x, y = ctx.saved_tensors

            def tangent() -> torch.Tensor:
                terms = []
                if tx is not None:
                    terms.append(_repro_rows_call(y, tx))
                if ty is not None:
                    terms.append(_repro_rows_call(x, ty))
                if not terms:
                    return torch.zeros(x.shape[0], dtype=reduction_dtype(x.dtype), device=x.device)
                total = terms[0]
                for term in terms[1:]:
                    total = total + term
                return total

            if not torch._C._are_functorch_transforms_active():
                return tangent()
            with _rgs_autograd._outer_levels_record():
                recorded = tangent()
                primal, outer = torch._VF._unpack_dual(recorded, level=0)
            if outer is None:
                return recorded
            return primal


def _complex_dot2_rows(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Batched complex ``dot2``. ``dot2_dim`` itself rejects complex dtypes."""
    if x.shape != y.shape:
        raise ValueError(
            f"rgsafemath::dot2 requires identical shapes, got {tuple(x.shape)} and {tuple(y.shape)}"
        )
    if x.dtype != y.dtype:
        raise TypeError(f"rgsafemath::dot2 requires matching dtypes (got {x.dtype} and {y.dtype})")
    if x.device != y.device:
        raise ValueError(
            "rgsafemath::dot2 requires inputs on the same device "
            f"(got '{x.device}' and '{y.device}')"
        )
    if _WASM:
        return _complex_rows_value(x, y)
    # An outer batch is still wrapped. The autograd Function's vmap rule then
    # sees the forward-mode wrapper and cannot read its real and imaginary
    # parts. The packed value on the wrapped rows keeps that outer batch.
    if torch._C._functorch.is_batchedtensor(x) or torch._C._functorch.is_batchedtensor(y):
        return _complex_rows_value(x, y)
    if torch._C._are_functorch_transforms_active():
        with _rgs_autograd.function_dispatch():
            return _ComplexDot2Rows.apply(x, y)
    return _ComplexDot2Rows.apply(x, y)


def _dot2_vmap(info, in_dims, x, y):
    """One ``dot2_dim`` for a real batch. Complex rows use two packed halves.

    An unbatched argument stays an expand view. A conj or neg partner is
    resolved on that one row before the unsqueeze, so the view is not a
    conj dual. Its adjoint is ``sum2_dim``.
    ``dot2_dim`` rejects complex. The batch uses the scalar bilinear product.
    An outer empty batch makes ``reshape(batch, -1)`` ambiguous, so the width
    is explicit. That also leaves a repeated row's leading stride at 0.
    """
    x_bdim, y_bdim = in_dims
    if x_bdim is None and y_bdim is None:
        # Neither argument is batched, so the scalar body is the call.
        # Calling ``dot2_op`` here would route a complex vmap back into this rule.
        if _STABLE_LOADED and x.device.type != "cuda":
            return _stable_binary("dot2", x, y, cuda_ok=True, cast_back=False), None
        return dot2_op(x, y), None
    x = _align_batch(x, x_bdim, info.batch_size)
    y = _align_batch(y, y_bdim, info.batch_size)
    _require_same_rows("dot2", x, y)
    if info.batch_size == 0:
        return _tied_empty((0,), reduction_dtype(x.dtype), x, y), 0
    rows_x = _as_row_matrix(x, info.batch_size)
    rows_y = _as_row_matrix(y, info.batch_size)
    if rows_x.is_complex() or rows_y.is_complex():
        return _complex_dot2_rows(rows_x, rows_y), 0
    return dot2_dim_op(rows_x, rows_y, -1), 0


def _float64_matrix(tensor: torch.Tensor) -> torch.Tensor:
    """Float64 matrix. A repeated row is cast once and expanded again."""
    high = tensor.detach()
    if high.dtype == torch.float64:
        return high
    if high.ndim == 2 and high.shape[0] > 1 and high.stride(0) == 0:
        row = high[0].to(dtype=torch.float64)
        return row.unsqueeze(0).expand(high.shape[0], row.shape[0])
    return high.to(dtype=torch.float64)


def _repeated_row(tensor: torch.Tensor) -> torch.Tensor | None:
    """The one vector shared by every row, when the leading stride is zero."""
    if tensor.ndim != 2 or tensor.shape[0] <= 1 or tensor.stride(0) != 0:
        return None
    row = tensor[0]
    if row.ndim != 1 or row.shape[0] != tensor.shape[1]:
        return None
    if row.is_contiguous():
        return row
    return row.contiguous()


def _launch_repro_dot_rows_strided(
    rows: torch.Tensor,
    partner: torch.Tensor,
    row_stride: int,
    partner_stride: int,
) -> torch.Tensor:
    """One ``repro_dot`` launch for every row. A stride of 0 repeats that operand."""
    count = int(rows.shape[0])
    width = int(rows.shape[1])
    out = rows.new_empty((count,))
    lib = _get_cuda_lib("repro_dot", rows.device)
    fn = _cuda_symbol(lib, "rgsafemath_cuda_repro_dot_rows_strided_f64", "repro_dot")
    with torch.cuda.device(rows.device):
        stream = torch.cuda.current_stream(rows.device).cuda_stream
        rc = fn(
            ctypes.c_void_p(rows.data_ptr()),
            ctypes.c_void_p(partner.data_ptr()),
            ctypes.c_size_t(count),
            ctypes.c_size_t(width),
            ctypes.c_size_t(row_stride),
            ctypes.c_size_t(partner_stride),
            ctypes.c_void_p(out.data_ptr()),
            ctypes.c_void_p(stream),
        )
    _check_cuda_rc(rc, "repro_dot")
    return out


def _repro_dot_against_row(rows: torch.Tensor, partner: torch.Tensor) -> torch.Tensor:
    """``repro_dot`` of each packed row with one partner. The partner is not tiled."""
    packed = rows if rows.is_contiguous() else rows.contiguous()
    vector = partner if partner.is_contiguous() else partner.contiguous()
    width = int(packed.shape[1])
    if packed.device.type == "cuda":
        return _launch_repro_dot_rows_strided(packed, vector, width, 0)
    if packed.device.type != "cpu":
        raise DeviceContractError(
            "rgsafemath repro_dot rows have no kernel for this device. "
            "Silent host copies (.cpu()) are forbidden."
        )
    from rgsafemath._rgsafemath import py_repro_dot_rows_broadcast

    values = py_repro_dot_rows_broadcast(_dlpack_array(packed), _dlpack_array(vector))
    return torch.from_numpy(np.ascontiguousarray(values))


def _repro_dot_rows_f64(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """``repro_dot`` of every row. One native reduction, not a public operator."""
    rows = x.shape[0]
    if x.device.type == "meta" or y.device.type == "meta":
        return x.new_empty((rows,), dtype=torch.float64)
    left = _float64_matrix(x)
    right = _float64_matrix(y)
    if left.shape != right.shape:
        raise ValueError("repro_dot rows require identical shapes")
    if left.ndim != 2:
        raise ValueError("repro_dot rows expect a batch of vectors")
    width = left.shape[1]
    if rows == 0 or width == 0 or torch._is_zerotensor(left) or torch._is_zerotensor(right):
        return left.new_zeros((rows,))
    left_row = _repeated_row(left)
    right_row = _repeated_row(right)
    if left_row is not None and right_row is not None:
        value = _repro_dot_against_row(left_row.reshape(1, -1), right_row)
        return value.expand(rows).clone()
    if left_row is not None:
        dense = right if right.is_contiguous() else right.contiguous()
        return _repro_dot_against_row(dense, left_row)
    if right_row is not None:
        dense = left if left.is_contiguous() else left.contiguous()
        return _repro_dot_against_row(dense, right_row)
    if not left.is_contiguous():
        left = left.contiguous()
    if not right.is_contiguous():
        right = right.contiguous()
    if left.device.type == "cuda":
        out = left.new_empty((rows,))
        _launch_rows(
            "repro_dot",
            "rgsafemath_cuda_repro_dot_rows_f64",
            (left, right),
            out,
            int(rows),
            int(width),
        )
        return out
    if left.device.type != "cpu":
        raise DeviceContractError(
            "rgsafemath repro_dot rows have no kernel for this device. "
            "Silent host copies (.cpu()) are forbidden."
        )
    from rgsafemath._rgsafemath import py_repro_dot_rows

    values = py_repro_dot_rows(_dlpack_array(left), _dlpack_array(right))
    return torch.from_numpy(np.ascontiguousarray(values))


def _repro_dot_rows_kernel(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Batched ``repro_dot``. Complex rows use the same packed product as one row.

    A repeated complex row is packed once. Conj and neg are resolved on that
    row, and the expand keeps leading stride 0, so ``_repro_dot_rows_f64``
    still takes the broadcast rows kernel.
    """
    _reject_kind(x, "repro_dot_rows")
    _reject_kind(y, "repro_dot_rows")
    if x.shape != y.shape:
        raise ValueError(
            f"repro_dot rows require identical shapes, got {tuple(x.shape)} and {tuple(y.shape)}"
        )
    if x.is_complex() or y.is_complex():
        packed = _packed_complex_matrix(x)
        real_partner, imag_partner = _packed_complex_partners(y)
        real = _repro_dot_rows_f64(packed, real_partner)
        imag = _repro_dot_rows_f64(packed, imag_partner)
        return torch.complex(real, imag)
    return _repro_dot_rows_f64(x, y)


def _repro_dot_rows_tangent(x, y, tx, ty):
    """Forward tangent of the rows kernel. Each term is the rows op itself.

    The generic contraction sums with ``torch`` and can sit one ulp off the
    scalar ``repro_dot`` cross term. The batched op is that scalar op per row.
    The call goes through the dispatcher, so a functorch tensor is unwrapped
    before the kernel reads it.
    """
    terms = []
    if tx is not None:
        terms.append(_repro_rows_call(tx, y))
    if ty is not None:
        terms.append(_repro_rows_call(x, ty))
    if not terms:
        high = torch.complex128 if x.is_complex() or y.is_complex() else torch.float64
        return torch.zeros(x.shape[0], dtype=high, device=x.device)
    total = terms[0]
    for term in terms[1:]:
        total = total + term
    return total


@_define_op("rgsafemath::repro_dot_rows")
def _repro_dot_rows_op(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Internal rows reduction. Not part of the public API."""
    if _WASM:
        return _wk.torch_repro_dot_rows(x, y)
    if _STABLE_LOADED:
        _require_storage("repro_dot_rows", (x, y))
        return _call_stable("repro_dot_rows", x, y)
    return _repro_dot_rows_kernel(x, y)


_publish_python_kernel(
    "repro_dot_rows",
    "repro_dot_rows(Tensor x, Tensor y) -> Tensor",
    _repro_dot_rows_kernel,
    devices=("CPU", "CUDA"),
)


@_register_fake(_repro_dot_rows_op, "rgsafemath::repro_dot_rows")
def _repro_dot_rows_fake(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    if x.shape != y.shape:
        raise ValueError("repro_dot rows require identical shapes")
    dtype = torch.complex128 if x.is_complex() or y.is_complex() else torch.float64
    return x.new_empty((x.shape[0],), dtype=dtype)


def _repro_dot_rows_setup(ctx, inputs, output):
    del output
    x, y = inputs
    ctx.save_for_backward(x, y)


def _rows_pullback(grad: torch.Tensor, other: torch.Tensor) -> torch.Tensor:
    """Batched ``grad * conj(other)``. The repeat's backward is ``sum2_dim``.

    A plain expand broadcasts with ``torch.sum`` on the way back. That sum
    drops a cancelled unit, which the nested-derivative test rejects.
    A complex spread uses the same view. Its adjoint reduces each part.
    """
    live = _resolve_live(other)
    high = torch.complex128 if other.is_complex() else torch.float64
    scaled = grad.to(dtype=high).unsqueeze(-1)
    spread = _repeat_view(scaled, -1, live.shape[-1])
    return (spread * live.to(dtype=high).conj()).to(dtype=other.dtype)


def _repro_dot_rows_backward(ctx, grad_output: torch.Tensor):
    x, y = ctx.saved_tensors
    return _rows_pullback(grad_output, y), _rows_pullback(grad_output, x)


_register_autograd(
    _repro_dot_rows_op,
    "rgsafemath::repro_dot_rows",
    _repro_dot_rows_backward,
    _repro_dot_rows_setup,
)


def _repro_dot_rows_vmap(info, in_dims, x, y):
    """Batch the rows reduction. An unbatched argument stays the repeat view.

    A conj or neg partner is resolved on that one row before the unsqueeze.
    The value drops the last axis. An empty batch is that reduced shape,
    not the unreduced input, and a mismatched empty batch is refused.
    ``reshape(-1, 0)`` is ambiguous, so the row count is ``shape[:-1].numel()``.
    The batched rows op then returns one zero per row and keeps the backward.
    """
    x_bdim, y_bdim = in_dims
    if x_bdim is None and y_bdim is None:
        return _repro_rows_call(x, y), None
    x = _align_batch(x, x_bdim, info.batch_size)
    y = _align_batch(y, y_bdim, info.batch_size)
    if x.shape != y.shape:
        raise ValueError(
            f"repro_dot rows require identical shapes, got {tuple(x.shape)} and {tuple(y.shape)}"
        )
    if info.batch_size == 0:
        return _tied_empty(x.shape[:-1], reduction_dtype(x.dtype), x, y), 0
    width = x.shape[-1]
    rows = x.shape[:-1].numel()
    out = _repro_rows_call(
        _resolved_view(x).reshape(rows, width), _resolved_view(y).reshape(rows, width)
    )
    return out.reshape(x.shape[:-1]), 0


def _repro_dot_vmap(info, in_dims, x, y):
    """One rows reduction for the batch. The bits are the scalar kernel's.

    A conj or neg unbatched partner is resolved on that one row before it
    is repeated. An empty outer batch keeps every batch axis and drops only
    the reduced one.
    """
    x_bdim, y_bdim = in_dims
    if x_bdim is None and y_bdim is None:
        if _STABLE_LOADED and x.device.type != "cuda":
            return _stable_binary("repro_dot", x, y, cuda_ok=True, cast_back=False), None
        return repro_dot_op(x, y), None
    x = _align_batch(x, x_bdim, info.batch_size)
    y = _align_batch(y, y_bdim, info.batch_size)
    _require_same_rows("repro_dot", x, y)
    if info.batch_size == 0:
        return _tied_empty((0,), reduction_dtype(x.dtype), x, y), 0
    return _repro_rows_call(
        _as_row_matrix(x, info.batch_size), _as_row_matrix(y, info.batch_size)
    ), 0


def _batch_free_shape(tensor: torch.Tensor, bdim) -> tuple[int, ...]:
    """Shape with the vmap axis removed. ``None`` means the tensor is unbatched."""
    if bdim is None:
        return tensor.shape
    return tensor.shape[:bdim] + tensor.shape[bdim + 1 :]


def _ozaki2_matmul_vmap(info, in_dims, a, b):
    a_bdim, b_bdim = in_dims
    if a_bdim is None and b_bdim is None:
        return ozaki2_matmul_op(a, b), None
    if info.batch_size == 0:
        m = _batch_free_shape(a, a_bdim)[0]
        n = _batch_free_shape(b, b_bdim)[1]
        return _tied_empty((0, m, n), torch.float64, a, b), 0
    a_rows = _resolved_view(_align_batch(a, a_bdim, info.batch_size))
    b_rows = _resolved_view(_align_batch(b, b_bdim, info.batch_size))
    slices = [ozaki2_matmul_op(a_rows[i], b_rows[i]) for i in range(info.batch_size)]
    return torch.stack(slices, dim=0), 0


def _gemm_exact_residual_vmap(info, in_dims, a, b, c):
    a_bdim, b_bdim, c_bdim = in_dims
    if a_bdim is None and b_bdim is None and c_bdim is None:
        return gemm_exact_residual_op(a, b, c), None
    if info.batch_size == 0:
        m = _batch_free_shape(a, a_bdim)[0]
        n = _batch_free_shape(b, b_bdim)[1]
        return _tied_empty((0, m, n), torch.float64, a, b, c), 0
    a_rows = _resolved_view(_align_batch(a, a_bdim, info.batch_size))
    b_rows = _resolved_view(_align_batch(b, b_bdim, info.batch_size))
    c_rows = _resolved_view(_align_batch(c, c_bdim, info.batch_size))
    slices = [
        gemm_exact_residual_op(a_rows[i], b_rows[i], c_rows[i]) for i in range(info.batch_size)
    ]
    return torch.stack(slices, dim=0), 0


def _opaque_to_dynamo(fn):
    """Hide a stable-library kernel from Dynamo.

    The C++ library owns the schema, so the kernel is an ordinary function.
    ``allow_in_graph`` writes a call to it into the graph. AOTAutograd then runs
    the body on fake tensors, and export still sees the C++ op. A public
    function that is itself the root of the graph is read by Dynamo instead.
    """
    if _WASM or not _STABLE_LOADED:
        return fn
    return torch.compiler.allow_in_graph(fn)


def _mean2_dim_vmap(info, in_dims, x, dim, keepdim):
    del info
    x_bdim, dim_bdim, keep_bdim = in_dims
    if dim_bdim is not None or keep_bdim is not None:
        raise RuntimeError("rgsafemath::mean2_dim cannot vmap over dim or keepdim")
    if x_bdim is None:
        return mean2_dim_op(x, dim, keepdim), None
    unbatched = x.dim() - 1
    logical = dim + unbatched if dim < 0 else dim
    physical = logical if logical < x_bdim else logical + 1
    out_bdim = x_bdim
    if not keepdim and physical < x_bdim:
        out_bdim -= 1
    return mean2_dim_op(x, physical, keepdim), out_bdim


def _mean2_by_vmap(info, in_dims, x, count):
    x_bdim, count_bdim = in_dims
    if x_bdim is None and count_bdim is None:
        return mean2_by_op(x, count), None
    if info.batch_size == 0:
        return _tied_empty((0,), torch.float64, x, count), 0
    rows = _resolved_view(_align_batch(x, x_bdim, info.batch_size))
    if count_bdim is None:
        shared = _align_batch(count, None, info.batch_size)
        counts = tuple(shared[i] for i in range(info.batch_size))
    else:
        counted = _resolved_view(_align_batch(count, count_bdim, info.batch_size))
        if counted.ndim != 1:
            counted = counted.reshape(info.batch_size, -1)
            if counted.shape[1] != 1:
                raise RuntimeError("rgsafemath::mean2_by vmap expects a scalar count")
            counted = counted.reshape(info.batch_size)
        counts = tuple(counted[i] for i in range(info.batch_size))
    return (
        torch.stack(
            [mean2_by_op(rows[i], counts[i]) for i in range(info.batch_size)],
            dim=0,
        ),
        0,
    )


def _log_softmax_dim_vmap(info, in_dims, x, dim):
    del info
    x_bdim, dim_bdim = in_dims
    if dim_bdim is not None:
        raise RuntimeError("rgsafemath::log_softmax_dim cannot vmap over dim")
    if x_bdim is None:
        return log_softmax_dim_op(x, dim), None
    unbatched = x.dim() - 1
    logical = dim + unbatched if dim < 0 else dim
    physical = logical if logical < x_bdim else logical + 1
    return log_softmax_dim_op(x, physical), x_bdim


def _sum2_dim_vmap(info, in_dims, x, dim, keepdim):
    del info
    x_bdim, dim_bdim, keep_bdim = in_dims
    if dim_bdim is not None or keep_bdim is not None:
        raise RuntimeError("rgsafemath::sum2_dim cannot vmap over dim or keepdim")
    if x_bdim is None:
        return sum2_dim_op(x, dim, keepdim), None
    unbatched = x.dim() - 1
    logical = dim + unbatched if dim < 0 else dim
    physical = logical if logical < x_bdim else logical + 1
    out_bdim = x_bdim
    if not keepdim and physical < x_bdim:
        out_bdim -= 1
    return sum2_dim_op(x, physical, keepdim), out_bdim


def _broadcast_dim_vmap(info, in_dims, x, dim, size):
    del info
    x_bdim, dim_bdim, size_bdim = in_dims
    if dim_bdim is not None or size_bdim is not None:
        raise RuntimeError("rgsafemath::broadcast_dim cannot vmap over dim or size")
    if x_bdim is None:
        return broadcast_dim_op(x, dim, size), None
    logical = dim + x.dim() - 1 if dim < 0 else dim
    return broadcast_dim_op(x, logical if logical < x_bdim else logical + 1, size), x_bdim


def _log_sum_exp_dim_vmap(info, in_dims, x, dim, keepdim):
    del info
    x_bdim, dim_bdim, keep_bdim = in_dims
    if dim_bdim is not None or keep_bdim is not None:
        raise RuntimeError("rgsafemath::log_sum_exp_dim cannot vmap over dim or keepdim")
    if x_bdim is None:
        return log_sum_exp_dim_op(x, dim, keepdim), None
    unbatched = x.dim() - 1
    logical = dim + unbatched if dim < 0 else dim
    physical = logical if logical < x_bdim else logical + 1
    out_bdim = x_bdim
    if not keepdim and physical < x_bdim:
        out_bdim -= 1
    return log_sum_exp_dim_op(x, physical, keepdim), out_bdim


def _dot2_dim_vmap(info, in_dims, x, y, dim):
    x_bdim, y_bdim, dim_bdim = in_dims
    if dim_bdim is not None:
        raise RuntimeError("rgsafemath::dot2_dim cannot vmap over dim")
    if x_bdim is None and y_bdim is None:
        return dot2_dim_op(x, y, dim), None
    x = _align_batch(x, x_bdim, info.batch_size)
    y = _align_batch(y, y_bdim, info.batch_size)
    unbatched = x.dim() - 1
    logical = dim + unbatched if dim < 0 else dim
    return dot2_dim_op(x, y, logical + 1), 0


def _log1mexp_vmap(info, in_dims, x):
    del info
    (x_bdim,) = in_dims
    if x_bdim is None:
        return log1mexp_op(x), None
    return log1mexp_op(x), x_bdim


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
mean2_by_op = _opaque_to_dynamo(mean2_by_op)
sum2_dim_op = _opaque_to_dynamo(sum2_dim_op)
broadcast_dim_op = _opaque_to_dynamo(broadcast_dim_op)
mean2_dim_op = _opaque_to_dynamo(mean2_dim_op)
log_sum_exp_dim_op = _opaque_to_dynamo(log_sum_exp_dim_op)
log_softmax_dim_op = _opaque_to_dynamo(log_softmax_dim_op)
dot2_dim_op = _opaque_to_dynamo(dot2_dim_op)
mean2_op = _opaque_to_dynamo(mean2_op)
log1mexp_op = _opaque_to_dynamo(log1mexp_op)
log_sigmoid_op = _opaque_to_dynamo(log_sigmoid_op)
sigmoid_op = _opaque_to_dynamo(sigmoid_op)

_register_vmap(sum2_op, "rgsafemath::sum2", _make_unary_reduction_vmap(sum2_op))
_register_vmap(mean2_op, "rgsafemath::mean2", _make_unary_reduction_vmap(mean2_op))
_register_vmap(mean2_by_op, "rgsafemath::mean2_by", _mean2_by_vmap)
_register_vmap(sum2_dim_op, "rgsafemath::sum2_dim", _sum2_dim_vmap)
_register_vmap(broadcast_dim_op, "rgsafemath::broadcast_dim", _broadcast_dim_vmap)
_register_vmap(mean2_dim_op, "rgsafemath::mean2_dim", _mean2_dim_vmap)
_register_vmap(log_sum_exp_dim_op, "rgsafemath::log_sum_exp_dim", _log_sum_exp_dim_vmap)
_register_vmap(log_softmax_dim_op, "rgsafemath::log_softmax_dim", _log_softmax_dim_vmap)
_register_vmap(dot2_dim_op, "rgsafemath::dot2_dim", _dot2_dim_vmap)
_register_vmap(log1mexp_op, "rgsafemath::log1mexp", _log1mexp_vmap)
_register_vmap(
    log_sigmoid_op, "rgsafemath::log_sigmoid", _make_unary_elementwise_vmap(log_sigmoid_op)
)
_register_vmap(sigmoid_op, "rgsafemath::sigmoid", _make_unary_elementwise_vmap(sigmoid_op))
if _STABLE_LOADED:
    torch.library.register_vmap(
        "rgsafemath::as_float64", _make_unary_elementwise_vmap(_stable_op("as_float64"))
    )
_register_vmap(repro_sum_op, "rgsafemath::repro_sum", _make_unary_reduction_vmap(repro_sum_op))
_register_vmap(
    log_sum_exp_op, "rgsafemath::log_sum_exp", _make_unary_reduction_vmap(log_sum_exp_op)
)
_register_vmap(dot2_op, "rgsafemath::dot2", _dot2_vmap)
_register_vmap(repro_dot_op, "rgsafemath::repro_dot", _repro_dot_vmap)
_register_vmap(_repro_dot_rows_op, "rgsafemath::repro_dot_rows", _repro_dot_rows_vmap)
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
            "sum2_dim",
            "mean2",
            "mean2_dim",
            "mean2_by",
            "log_sum_exp",
            "log_sum_exp_dim",
            "log_softmax_dim",
            "dot2_dim",
            "log1mexp",
            "log_sigmoid",
            "sigmoid",
            "ozaki2_matmul",
            "gemm_exact_residual",
            *(("as_float64",) if _STABLE_LOADED else ()),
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
mean2 = mean2_op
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
    "sum2_dim_op",
    "mean2",
    "mean2_op",
    "mean2_by_op",
    "mean2_dim_op",
    "log_sum_exp_dim_op",
    "log_softmax_dim_op",
    "dot2_dim_op",
    "log1mexp_op",
    "log_sigmoid_op",
    "sigmoid_op",
]
