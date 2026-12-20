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
"""

from __future__ import annotations

import ctypes
import math
import os
import pathlib

import numpy as np
import torch

import rgsafemath as _sm
from rgsafemath import torch_autograd as _rgs_autograd

# Patched before register_autograd so torch.func sees setup_context and jvp.
_rgs_autograd.install()

_TWO_OVER_SQRT_PI = 2.0 / math.sqrt(math.pi)
_INV_SQRT_PI = 1.0 / math.sqrt(math.pi)
# c_k = (2*k+1)!! / 2**k for k = 0..13. Each value is an exact float64.
# Horner evaluation stays within 1.5 ulp for x >= 10.
_ERFCX_DERIV_SERIES = (
    1.0,
    1.5,
    3.75,
    13.125,
    59.0625,
    324.84375,
    2111.484375,
    15836.1328125,
    134607.12890625,
    1278767.724609375,
    13427061.108398438,
    154411202.74658203,
    1930140034.3322754,
    26056890463.485718,
)
# (2*k+2) * c_k. Derivative of the x >= 10 series in t = x^{-2}.
_ERFCX_DERIV2_SERIES = tuple((2 * k + 2) * ck for k, ck in enumerate(_ERFCX_DERIV_SERIES))

_CUDA_LIB: ctypes.CDLL | None = None


class DeviceContractError(NotImplementedError):
    """Raised when an op has no native backend for the input tensor's device."""


def register_cuda_ops(lib_path: str | os.PathLike | None = None) -> str:
    """Load `librgsafemath_cuda_ops.so` for zero-host-copy CUDA execution."""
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


def _reject_non_f64(
    dtype: torch.dtype, op_name: str, *, cuda: bool, allow_bf16: bool = False
) -> None:
    """Refuse a non-float64 tensor before any library or kernel lookup."""
    if dtype == torch.float64:
        return
    if allow_bf16 and not cuda and dtype == torch.bfloat16:
        return
    if cuda:
        raise TypeError(
            f"rgsafemath::{op_name} CUDA kernel requires float64 (got {dtype}); "
            "no silent precision downgrade."
        )
    raise TypeError(
        f"rgsafemath::{op_name} requires float64 (got {dtype}); "
        "no silent precision downgrade."
    )


def _guard_supported(
    tensors: tuple[torch.Tensor, ...],
    op_name: str,
    *,
    cuda_ok: bool,
    allow_bf16: bool = False,
) -> None:
    """Device and dtype contract shared by eager ops and fake kernels.

    Float32/float16 are rejected before `_get_cuda_lib` and before DLPack.
    Unsupported devices raise `DeviceContractError` with no host copy.
    """
    first = tensors[0]
    for other in tensors[1:]:
        _require_same_device(first, other, op_name)
    cuda = first.device.type == "cuda"
    if cuda and not cuda_ok:
        raise DeviceContractError(
            f"rgsafemath::{op_name} currently supports CPU tensors only (got '{first.device}'). "
            "Silent host copies (.cpu()) are forbidden."
        )
    if not cuda and first.device.type != "cpu":
        raise DeviceContractError(
            f"rgsafemath::{op_name} currently supports CPU tensors only (got '{first.device}'). "
            "Silent host copies (.cpu()) are forbidden."
        )
    for tensor in tensors:
        _reject_non_f64(tensor.dtype, op_name, cuda=cuda, allow_bf16=allow_bf16)
    if cuda:
        _get_cuda_lib(op_name, first.device)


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


def _contiguous_f64(x: torch.Tensor) -> torch.Tensor:
    """Fake/meta result with the contiguous layout the eager CPU path returns."""
    return torch.empty(tuple(x.shape), dtype=torch.float64, device=x.device)


def _check_cuda_rc(rc: int, op_name: str) -> None:
    if rc != 0:
        raise RuntimeError(f"rgsafemath CUDA kernel '{op_name}' failed with cudaError {rc}")


def _dlpack_array(tensor: torch.Tensor) -> np.ndarray:
    """Zero-copy CPU view. Caller must already have rejected non-CPU devices."""
    return np.from_dlpack(tensor.detach().contiguous())


def _erfcx_deriv_np(x_arr: np.ndarray, y_arr: np.ndarray) -> np.ndarray:
    """d/dx erfcx(x). x >= 10 uses a 14-term series; below that, exact_fma(2*x, y, -2/sqrt(pi))."""
    if x_arr.shape != y_arr.shape:
        raise ValueError(
            f"erfcx derivative inputs must have the same shape, got {x_arr.shape} and {y_arr.shape}"
        )
    out = np.empty_like(x_arr, dtype=np.float64)
    hi_mask = x_arr >= 10.0
    if np.any(hi_mask):
        xh = x_arr[hi_mask]
        t = 1.0 / (xh * xh)
        poly = _ERFCX_DERIV_SERIES[-1]
        for ck in reversed(_ERFCX_DERIV_SERIES[:-1]):
            poly = ck - t * poly
        out[hi_mask] = -(_INV_SQRT_PI * t) * poly
    lo_mask = ~hi_mask
    if np.any(lo_mask):
        xl = x_arr[lo_mask]
        yl = y_arr[lo_mask]
        out[lo_mask] = np.array(
            [
                _sm.exact_fma(2.0 * float(xi), float(yi), -_TWO_OVER_SQRT_PI)
                for xi, yi in zip(xl, yl, strict=True)
            ],
            dtype=np.float64,
        )
    return out


# ---------------------------------------------------------------------------
# 1. rgsafemath::sum2 (zero-copy CPU DLPack or device-resident CUDA kernel)
# ---------------------------------------------------------------------------
@torch.library.custom_op("rgsafemath::sum2", mutates_args=())
def sum2_op(x: torch.Tensor) -> torch.Tensor:
    _guard_supported((x,), "sum2", cuda_ok=True, allow_bf16=True)
    xc = x.detach().contiguous()
    if xc.device.type == "cuda":
        lib = _get_cuda_lib("sum2", xc.device)
        out = xc.new_empty((), dtype=torch.float64)
        with torch.cuda.device(xc.device):
            stream = torch.cuda.current_stream(xc.device).cuda_stream
            rc = lib.rgsafemath_cuda_sum2_f64(
                ctypes.c_void_p(xc.data_ptr()),
                ctypes.c_size_t(xc.numel()),
                ctypes.c_void_p(out.data_ptr()),
                ctypes.c_void_p(stream),
            )
        _check_cuda_rc(rc, "sum2")
        return out
    _require_cpu(xc, "sum2")
    if xc.dtype == torch.bfloat16:
        bits = _dlpack_array(xc.view(torch.uint16)).reshape(-1)
        val = _sm.sum_bf16(bits)
    else:
        val = _sm.dlpack_sum2(xc)
    return torch.tensor(val, dtype=torch.float64, device=x.device)


@sum2_op.register_fake
def _sum2_fake(x: torch.Tensor) -> torch.Tensor:
    _guard_supported((x,), "sum2", cuda_ok=True, allow_bf16=True)
    return x.new_empty((), dtype=torch.float64)


def _sum2_setup_context(ctx, inputs, output):
    (x,) = inputs
    ctx.x_shape = x.shape
    ctx.x_dtype = x.dtype
    ctx.x_device = x.device


def _sum2_backward(ctx, grad_output: torch.Tensor) -> torch.Tensor:
    grad = grad_output.to(device=ctx.x_device, dtype=ctx.x_dtype)
    return grad.expand(ctx.x_shape).clone()


sum2_op.register_autograd(_sum2_backward, setup_context=_sum2_setup_context)


# ---------------------------------------------------------------------------
# 2. rgsafemath::repro_sum (zero-copy CPU DLPack or bit-exact CUDA ReproAcc)
# ---------------------------------------------------------------------------
@torch.library.custom_op("rgsafemath::repro_sum", mutates_args=())
def repro_sum_op(x: torch.Tensor) -> torch.Tensor:
    _guard_supported((x,), "repro_sum", cuda_ok=True, allow_bf16=True)
    xc = x.detach().contiguous()
    if xc.device.type == "cuda":
        lib = _get_cuda_lib("repro_sum", xc.device)
        out = xc.new_empty((), dtype=torch.float64)
        rows_fn = getattr(lib, "rgsafemath_cuda_repro_sum_rows_f64", None)
        with torch.cuda.device(xc.device):
            stream = torch.cuda.current_stream(xc.device).cuda_stream
            if rows_fn is not None:
                rc = rows_fn(
                    ctypes.c_void_p(xc.data_ptr()),
                    ctypes.c_size_t(1),
                    ctypes.c_size_t(xc.numel()),
                    ctypes.c_void_p(out.data_ptr()),
                    ctypes.c_void_p(stream),
                )
            else:
                rc = lib.rgsafemath_cuda_repro_sum_f64(
                    ctypes.c_void_p(xc.data_ptr()),
                    ctypes.c_size_t(xc.numel()),
                    ctypes.c_void_p(out.data_ptr()),
                    ctypes.c_void_p(stream),
                )
        _check_cuda_rc(rc, "repro_sum")
        return out
    _require_cpu(xc, "repro_sum")
    if xc.dtype == torch.bfloat16:
        bits = _dlpack_array(xc.view(torch.uint16)).reshape(-1)
        val = _sm.repro_sum_bf16(bits)
    else:
        val = _sm.dlpack_repro_sum(xc)
    return torch.tensor(val, dtype=torch.float64, device=x.device)


@repro_sum_op.register_fake
def _repro_sum_fake(x: torch.Tensor) -> torch.Tensor:
    _guard_supported((x,), "repro_sum", cuda_ok=True, allow_bf16=True)
    return x.new_empty((), dtype=torch.float64)


repro_sum_op.register_autograd(_sum2_backward, setup_context=_sum2_setup_context)


# ---------------------------------------------------------------------------
# 3. rgsafemath::dot2 (zero-copy CPU DLPack or device-resident CUDA kernel)
# ---------------------------------------------------------------------------
@torch.library.custom_op("rgsafemath::dot2", mutates_args=())
def dot2_op(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    _require_same_device(x, y, "dot2")
    if x.shape != y.shape:
        raise ValueError(
            f"rgsafemath::dot2 requires identical shapes, got {tuple(x.shape)} and {tuple(y.shape)}"
        )
    _guard_supported((x, y), "dot2", cuda_ok=True)
    xc = x.detach().contiguous()
    yc = y.detach().contiguous()
    if xc.device.type == "cuda":
        lib = _get_cuda_lib("dot2", xc.device)
        out = xc.new_empty((), dtype=torch.float64)
        with torch.cuda.device(xc.device):
            stream = torch.cuda.current_stream(xc.device).cuda_stream
            rc = lib.rgsafemath_cuda_dot2_f64(
                ctypes.c_void_p(xc.data_ptr()),
                ctypes.c_void_p(yc.data_ptr()),
                ctypes.c_size_t(xc.numel()),
                ctypes.c_void_p(out.data_ptr()),
                ctypes.c_void_p(stream),
            )
        _check_cuda_rc(rc, "dot2")
        return out
    _require_cpu(xc, "dot2")
    val = _sm.dlpack_dot2(xc, yc)
    return torch.tensor(val, dtype=torch.float64, device=x.device)


@dot2_op.register_fake
def _dot2_fake(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    _require_same_device(x, y, "dot2")
    if x.shape != y.shape:
        raise ValueError(
            f"rgsafemath::dot2 requires identical shapes, got {tuple(x.shape)} and {tuple(y.shape)}"
        )
    _guard_supported((x, y), "dot2", cuda_ok=True)
    return x.new_empty((), dtype=torch.float64)


def _dot2_setup(ctx, inputs, output):
    x, y = inputs
    ctx.save_for_backward(x, y)


def _dot2_backward(ctx, grad_output: torch.Tensor):
    x, y = ctx.saved_tensors
    grad = grad_output.to(device=x.device, dtype=x.dtype)
    return grad * y, grad * x


dot2_op.register_autograd(_dot2_backward, setup_context=_dot2_setup)


# ---------------------------------------------------------------------------
# 3b. rgsafemath::repro_dot (exact full-exponent dot, CPU DLPack or CUDA)
# ---------------------------------------------------------------------------
@torch.library.custom_op("rgsafemath::repro_dot", mutates_args=())
def repro_dot_op(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    _require_same_device(x, y, "repro_dot")
    if x.shape != y.shape:
        raise ValueError(
            f"rgsafemath::repro_dot requires identical shapes, got {tuple(x.shape)} and {tuple(y.shape)}"
        )
    _guard_supported((x, y), "repro_dot", cuda_ok=True)
    xc = x.detach().contiguous()
    yc = y.detach().contiguous()
    if xc.device.type == "cuda":
        lib = _get_cuda_lib("repro_dot", xc.device)
        fn = _cuda_symbol(lib, "rgsafemath_cuda_repro_dot_f64", "repro_dot")
        out = xc.new_empty((), dtype=torch.float64)
        with torch.cuda.device(xc.device):
            stream = torch.cuda.current_stream(xc.device).cuda_stream
            rc = fn(
                ctypes.c_void_p(xc.data_ptr()),
                ctypes.c_void_p(yc.data_ptr()),
                ctypes.c_size_t(xc.numel()),
                ctypes.c_void_p(out.data_ptr()),
                ctypes.c_void_p(stream),
            )
        _check_cuda_rc(rc, "repro_dot")
        return out
    _require_cpu(xc, "repro_dot")
    val = _sm.dlpack_repro_dot(xc, yc)
    return torch.tensor(val, dtype=torch.float64, device=x.device)


@repro_dot_op.register_fake
def _repro_dot_fake(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    _require_same_device(x, y, "repro_dot")
    if x.shape != y.shape:
        raise ValueError(
            f"rgsafemath::repro_dot requires identical shapes, got {tuple(x.shape)} and {tuple(y.shape)}"
        )
    _guard_supported((x, y), "repro_dot", cuda_ok=True)
    if x.device.type == "cuda":
        _cuda_symbol(
            _get_cuda_lib("repro_dot", x.device),
            "rgsafemath_cuda_repro_dot_f64",
            "repro_dot",
        )
    return x.new_empty((), dtype=torch.float64)


repro_dot_op.register_autograd(_dot2_backward, setup_context=_dot2_setup)


# ---------------------------------------------------------------------------
# 4. rgsafemath::erfcx (single-branch Mobius (11,11), CPU SIMD or CUDA)
# ---------------------------------------------------------------------------
@torch.library.custom_op("rgsafemath::erfcx", mutates_args=())
def erfcx_op(x: torch.Tensor) -> torch.Tensor:
    xc = x.detach().contiguous()
    if xc.device.type == "cuda":
        if xc.dtype != torch.float64:
            raise TypeError(
                f"rgsafemath::erfcx CUDA kernel requires float64 (got {xc.dtype})"
            )
        lib = _get_cuda_lib("erfcx", xc.device)
        out = torch.empty_like(xc)
        with torch.cuda.device(xc.device):
            stream = torch.cuda.current_stream(xc.device).cuda_stream
            rc = lib.rgsafemath_cuda_erfcx_f64(
                ctypes.c_void_p(xc.data_ptr()),
                ctypes.c_void_p(out.data_ptr()),
                ctypes.c_size_t(xc.numel()),
                ctypes.c_void_p(stream),
            )
        _check_cuda_rc(rc, "erfcx")
        return out
    _require_cpu(xc, "erfcx")
    if xc.dtype != torch.float64:
        raise TypeError(
            f"rgsafemath::erfcx requires float64 (got {xc.dtype}); "
            "no silent precision downgrade."
        )
    arr = _dlpack_array(xc)
    out = _sm.erfcx_certified_slice(arr.reshape(-1)).reshape(arr.shape)
    return torch.from_numpy(np.ascontiguousarray(out, dtype=np.float64)).to(device=x.device)


@erfcx_op.register_fake
def _erfcx_fake(x: torch.Tensor) -> torch.Tensor:
    _guard_supported((x,), "erfcx", cuda_ok=True)
    return _contiguous_f64(x)


def _erfcx_setup(ctx, inputs, output):
    (x,) = inputs
    ctx.save_for_backward(x, output)


@torch.library.custom_op("rgsafemath::erfcx_deriv", mutates_args=())
def erfcx_deriv_op(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    _require_same_device(x, y, "erfcx_deriv")
    xc = x.detach().contiguous()
    yc = y.detach().contiguous()
    if xc.shape != yc.shape:
        raise ValueError(
            f"rgsafemath::erfcx_deriv requires identical shapes, got {tuple(xc.shape)} and {tuple(yc.shape)}"
        )
    if xc.device.type == "cuda":
        if xc.dtype != torch.float64 or yc.dtype != torch.float64:
            raise TypeError(
                f"rgsafemath::erfcx_deriv CUDA kernel requires float64 (got {xc.dtype}, {yc.dtype})"
            )
        lib = _get_cuda_lib("erfcx_deriv", xc.device)
        out = torch.empty_like(xc)
        with torch.cuda.device(xc.device):
            stream = torch.cuda.current_stream(xc.device).cuda_stream
            rc = lib.rgsafemath_cuda_erfcx_deriv_f64(
                ctypes.c_void_p(xc.data_ptr()),
                ctypes.c_void_p(yc.data_ptr()),
                ctypes.c_void_p(out.data_ptr()),
                ctypes.c_size_t(xc.numel()),
                ctypes.c_void_p(stream),
            )
        _check_cuda_rc(rc, "erfcx_deriv")
        return out
    _require_cpu(xc, "erfcx_deriv")
    if xc.dtype != torch.float64 or yc.dtype != torch.float64:
        raise TypeError(
            f"rgsafemath::erfcx_deriv requires float64 (got {xc.dtype}, {yc.dtype}); "
            "no silent precision downgrade."
        )
    x_np = _dlpack_array(xc).reshape(-1)
    y_np = _dlpack_array(yc).reshape(-1)
    deriv = _erfcx_deriv_np(x_np, y_np).reshape(xc.shape)
    return torch.from_numpy(np.ascontiguousarray(deriv, dtype=np.float64)).to(device=x.device)


@erfcx_deriv_op.register_fake
def _erfcx_deriv_fake(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    _require_same_device(x, y, "erfcx_deriv")
    if x.shape != y.shape:
        raise ValueError(
            f"rgsafemath::erfcx_deriv requires identical shapes, got {tuple(x.shape)} and {tuple(y.shape)}"
        )
    _guard_supported((x, y), "erfcx_deriv", cuda_ok=True)
    return _contiguous_f64(x)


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


erfcx_deriv_op.register_autograd(_erfcx_deriv_backward, setup_context=_erfcx_deriv_setup)


def _erfcx_backward(ctx, grad_output: torch.Tensor) -> torch.Tensor:
    x, y = ctx.saved_tensors
    return grad_output * erfcx_deriv_op(x, y).to(dtype=grad_output.dtype)


erfcx_op.register_autograd(_erfcx_backward, setup_context=_erfcx_setup)


# ---------------------------------------------------------------------------
# 5. rgsafemath::lambert_w0 (CPU-only, strict device contract)
# ---------------------------------------------------------------------------
@torch.library.custom_op("rgsafemath::lambert_w0", mutates_args=())
def lambert_w0_op(z: torch.Tensor) -> torch.Tensor:
    _require_cpu(z, "lambert_w0")
    if z.dtype != torch.float64:
        raise TypeError(
            f"rgsafemath::lambert_w0 requires float64 (got {z.dtype}); "
            "no silent precision downgrade."
        )
    arr = _dlpack_array(z.detach())
    flat = arr.reshape(-1)
    out = np.array([_sm.lambert_w0_certified(float(v)) for v in flat], dtype=np.float64).reshape(
        arr.shape
    )
    return torch.from_numpy(out).to(device=z.device)


@lambert_w0_op.register_fake
def _lambert_w0_fake(z: torch.Tensor) -> torch.Tensor:
    _guard_supported((z,), "lambert_w0", cuda_ok=False)
    return _contiguous_f64(z)


def _lambert_w0_setup(ctx, inputs, output):
    (z,) = inputs
    ctx.save_for_backward(z, output)


def _lambert_w0_backward(ctx, grad_output: torch.Tensor) -> torch.Tensor:
    z, w = ctx.saved_tensors
    z64 = z.to(torch.float64)
    w64 = w.to(torch.float64)
    near_zero = z64.abs() < 1.0e-8
    safe_z = torch.where(near_zero, torch.ones_like(z64), z64)
    deriv = torch.where(
        near_zero,
        1.0 / (torch.exp(w64) * (1.0 + w64)),
        w64 / (safe_z * (1.0 + w64)),
    )
    return grad_output * deriv.to(grad_output.dtype)


lambert_w0_op.register_autograd(_lambert_w0_backward, setup_context=_lambert_w0_setup)


# ---------------------------------------------------------------------------
# 6. rgsafemath::log_sum_exp (CPU-only, strict device contract)
# ---------------------------------------------------------------------------
@torch.library.custom_op("rgsafemath::log_sum_exp", mutates_args=())
def log_sum_exp_op(x: torch.Tensor) -> torch.Tensor:
    _guard_supported((x,), "log_sum_exp", cuda_ok=False)
    arr = _dlpack_array(x.detach()).reshape(-1)
    val = _sm.log_sum_exp_certified(arr)
    return torch.tensor(val, dtype=torch.float64, device=x.device)


@log_sum_exp_op.register_fake
def _lse_fake(x: torch.Tensor) -> torch.Tensor:
    _guard_supported((x,), "log_sum_exp", cuda_ok=False)
    return x.new_empty((), dtype=torch.float64)


def _lse_setup(ctx, inputs, output):
    (x,) = inputs
    ctx.save_for_backward(x, output)


def _lse_backward(ctx, grad_output: torch.Tensor) -> torch.Tensor:
    x, lse = ctx.saved_tensors
    probs = torch.exp(x.to(torch.float64) - lse)
    return (grad_output.to(torch.float64) * probs).to(x.dtype)


log_sum_exp_op.register_autograd(_lse_backward, setup_context=_lse_setup)


# ---------------------------------------------------------------------------
# 7. rgsafemath::ozaki2_matmul & gemm_exact_residual (CPU-only, strict contract)
# ---------------------------------------------------------------------------
@torch.library.custom_op("rgsafemath::ozaki2_matmul", mutates_args=())
def ozaki2_matmul_op(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    _guard_supported((a, b), "ozaki2_matmul", cuda_ok=False)
    _require_matmul_2d(a, b, "ozaki2_matmul")
    an = _dlpack_array(a.detach())
    bn = _dlpack_array(b.detach())
    val, _ = _sm.ozaki2_gemm(an, bn, certified=False)
    return torch.from_numpy(np.ascontiguousarray(val, dtype=np.float64)).to(device=a.device)


@ozaki2_matmul_op.register_fake
def _ozaki2_matmul_fake(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    _guard_supported((a, b), "ozaki2_matmul", cuda_ok=False)
    _require_matmul_2d(a, b, "ozaki2_matmul")
    return a.new_empty((a.shape[0], b.shape[1]), dtype=torch.float64)


def _ozaki2_matmul_setup(ctx, inputs, output):
    a, b = inputs
    ctx.save_for_backward(a, b)


def _ozaki2_matmul_backward(ctx, grad_output: torch.Tensor):
    a, b = ctx.saved_tensors
    return ozaki2_matmul_op(grad_output, b.transpose(0, 1)), ozaki2_matmul_op(
        a.transpose(0, 1), grad_output
    )


ozaki2_matmul_op.register_autograd(_ozaki2_matmul_backward, setup_context=_ozaki2_matmul_setup)


@torch.library.custom_op("rgsafemath::gemm_exact_residual", mutates_args=())
def gemm_exact_residual_op(
    a: torch.Tensor, b: torch.Tensor, c: torch.Tensor
) -> torch.Tensor:
    _require_same_device(a, b, "gemm_exact_residual")
    _require_same_device(a, c, "gemm_exact_residual")
    _require_cpu(a, "gemm_exact_residual")
    _guard_supported((a, b, c), "gemm_exact_residual", cuda_ok=False)
    _require_matmul_2d(a, b, "gemm_exact_residual", c)
    an = _dlpack_array(a.detach())
    bn = _dlpack_array(b.detach())
    cn = _dlpack_array(c.detach())
    val = _sm.gemm_exact_residual(an, bn, cn)
    return torch.from_numpy(np.ascontiguousarray(val, dtype=np.float64)).to(device=a.device)


@gemm_exact_residual_op.register_fake
def _gemm_exact_residual_fake(
    a: torch.Tensor, b: torch.Tensor, c: torch.Tensor
) -> torch.Tensor:
    _guard_supported((a, b, c), "gemm_exact_residual", cuda_ok=False)
    _require_matmul_2d(a, b, "gemm_exact_residual", c)
    return a.new_empty((a.shape[0], b.shape[1]), dtype=torch.float64)


def _neg_exact_matmul(left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
    """One rounding of ``-(left @ right)``, the residual against a zero matrix.

    Ozaki-II and ``torch.matmul`` both return 0 for ``[1e16, 1, -1e16] @ ones``.
    The exact value is 1. The residual kernel is that product, rounded once.
    """
    zeros = torch.zeros(
        (left.shape[0], right.shape[1]), dtype=torch.float64, device=left.device
    )
    return gemm_exact_residual_op(left, right, zeros)


def _gemm_exact_residual_setup(ctx, inputs, output):
    a, b, _c = inputs
    ctx.save_for_backward(a, b)


def _gemm_exact_residual_backward(ctx, grad_output: torch.Tensor):
    """VJP of ``C - A @ B``: ``dA = -(G @ B^T)``, ``dB = -(A^T @ G)``, ``dC = G``."""
    a, b = ctx.saved_tensors
    grad = grad_output.to(device=a.device, dtype=torch.float64)
    grad_a = _neg_exact_matmul(grad, b.transpose(0, 1))
    grad_b = _neg_exact_matmul(a.transpose(0, 1), grad)
    return grad_a, grad_b, grad.to(dtype=grad_output.dtype)


gemm_exact_residual_op.register_autograd(
    _gemm_exact_residual_backward, setup_context=_gemm_exact_residual_setup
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
            return x.new_empty((0,), dtype=torch.float64), 0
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
            return x.new_empty((0,), dtype=torch.float64), 0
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


torch.library.register_vmap(sum2_op, _make_unary_reduction_vmap(sum2_op))
torch.library.register_vmap(repro_sum_op, _make_unary_reduction_vmap(repro_sum_op))
torch.library.register_vmap(log_sum_exp_op, _make_unary_reduction_vmap(log_sum_exp_op))
torch.library.register_vmap(dot2_op, _make_binary_reduction_vmap(dot2_op))
torch.library.register_vmap(repro_dot_op, _make_binary_reduction_vmap(repro_dot_op))
torch.library.register_vmap(erfcx_op, _make_unary_elementwise_vmap(erfcx_op))
torch.library.register_vmap(erfcx_deriv_op, _erfcx_deriv_vmap)
torch.library.register_vmap(lambert_w0_op, _make_unary_elementwise_vmap(lambert_w0_op))
torch.library.register_vmap(ozaki2_matmul_op, _ozaki2_matmul_vmap)
torch.library.register_vmap(gemm_exact_residual_op, _gemm_exact_residual_vmap)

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
    "sum2",
    "sum2_op",
]
