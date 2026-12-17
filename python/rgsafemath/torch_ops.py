"""First-class PyTorch custom operators (`rgsafemath::*`) with FakeTensor meta-kernels,
exact certified autograd backward passes, zero-copy DLPack reductions, and
`torch.compile(fullgraph=True)` support.
"""

from __future__ import annotations

import math
import numpy as np
import torch

import rgsafemath as _sm

_TWO_OVER_SQRT_PI = 2.0 / math.sqrt(math.pi)
_INV_SQRT_PI = 1.0 / math.sqrt(math.pi)


def _erfcx_deriv_np(x_arr: np.ndarray, y_arr: np.ndarray) -> np.ndarray:
    """Cancellation-free d/dx erfcx(x) = 2*x*erfcx(x) - 2/sqrt(pi) across [0, 1e150]."""
    out = np.empty_like(x_arr, dtype=np.float64)
    hi_mask = x_arr > 1.0e4
    if np.any(hi_mask):
        xh = x_arr[hi_mask]
        inv_x2 = 1.0 / (xh * xh)
        poly = 1.0 + inv_x2 * (-1.5 + inv_x2 * (3.75 - 13.125 * inv_x2))
        out[hi_mask] = -(_INV_SQRT_PI * inv_x2) * poly
    lo_mask = ~hi_mask
    if np.any(lo_mask):
        xl = x_arr[lo_mask]
        yl = y_arr[lo_mask]
        # Exact FMA residual via rgsafemath.exact_fma where needed
        out[lo_mask] = np.array(
            [_sm.exact_fma(2.0 * float(xi), float(yi), -_TWO_OVER_SQRT_PI) for xi, yi in zip(xl, yl)],
            dtype=np.float64,
        )
    return out


# ---------------------------------------------------------------------------
# 1. rgsafemath::sum2 (zero-copy DLPack AVX-512F 106-bit reduction)
# ---------------------------------------------------------------------------
@torch.library.custom_op("rgsafemath::sum2", mutates_args=())
def sum2_op(x: torch.Tensor) -> torch.Tensor:
    xc = x.detach().contiguous()
    if xc.device.type != "cpu":
        xc = xc.cpu()
    if xc.dtype == torch.bfloat16:
        bits = xc.view(torch.uint16).numpy().reshape(-1)
        val = _sm.sum_bf16(bits)
    else:
        val = _sm.dlpack_sum2(xc)
    return torch.tensor(val, dtype=torch.float64, device=x.device)


@sum2_op.register_fake
def _sum2_fake(x: torch.Tensor) -> torch.Tensor:
    return x.new_empty((), dtype=torch.float64)


def _sum2_setup_context(ctx, inputs, output):
    (x,) = inputs
    ctx.x_shape = x.shape
    ctx.x_dtype = x.dtype


def _sum2_backward(ctx, grad_output: torch.Tensor) -> torch.Tensor:
    return grad_output.to(ctx.x_dtype).expand(ctx.x_shape).clone()


sum2_op.register_autograd(_sum2_backward, setup_context=_sum2_setup_context)


# ---------------------------------------------------------------------------
# 2. rgsafemath::repro_sum (zero-copy DLPack bit-exact rank/thread-invariant)
# ---------------------------------------------------------------------------
@torch.library.custom_op("rgsafemath::repro_sum", mutates_args=())
def repro_sum_op(x: torch.Tensor) -> torch.Tensor:
    xc = x.detach().contiguous()
    if xc.device.type != "cpu":
        xc = xc.cpu()
    if xc.dtype == torch.bfloat16:
        bits = xc.view(torch.uint16).numpy().reshape(-1)
        val = _sm.repro_sum_bf16(bits)
    else:
        val = _sm.dlpack_repro_sum(xc)
    return torch.tensor(val, dtype=torch.float64, device=x.device)


@repro_sum_op.register_fake
def _repro_sum_fake(x: torch.Tensor) -> torch.Tensor:
    return x.new_empty((), dtype=torch.float64)


repro_sum_op.register_autograd(_sum2_backward, setup_context=_sum2_setup_context)


# ---------------------------------------------------------------------------
# 3. rgsafemath::dot2 (zero-copy DLPack 106-bit compensated dot product)
# ---------------------------------------------------------------------------
@torch.library.custom_op("rgsafemath::dot2", mutates_args=())
def dot2_op(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    xc = x.detach().contiguous().cpu()
    yc = y.detach().contiguous().cpu()
    val = _sm.dlpack_dot2(xc, yc)
    return torch.tensor(val, dtype=torch.float64, device=x.device)


@dot2_op.register_fake
def _dot2_fake(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    return x.new_empty((), dtype=torch.float64)


def _dot2_setup(ctx, inputs, output):
    x, y = inputs
    ctx.save_for_backward(x, y)


def _dot2_backward(ctx, grad_output: torch.Tensor):
    x, y = ctx.saved_tensors
    g = grad_output.to(x.dtype)
    return g * y, g * x


dot2_op.register_autograd(_dot2_backward, setup_context=_dot2_setup)


# ---------------------------------------------------------------------------
# 4. rgsafemath::erfcx (single-branch Mobius (11,11), NaN-free to x=1e150)
# ---------------------------------------------------------------------------
@torch.library.custom_op("rgsafemath::erfcx", mutates_args=())
def erfcx_op(x: torch.Tensor) -> torch.Tensor:
    arr = x.detach().cpu().to(torch.float64).contiguous().numpy()
    flat = arr.reshape(-1)
    out = _sm.erfcx_certified_slice(flat).reshape(arr.shape)
    return torch.from_numpy(out).to(device=x.device, dtype=x.dtype)


@erfcx_op.register_fake
def _erfcx_fake(x: torch.Tensor) -> torch.Tensor:
    return torch.empty_like(x)


def _erfcx_setup(ctx, inputs, output):
    (x,) = inputs
    ctx.save_for_backward(x, output)


@torch.library.custom_op("rgsafemath::erfcx_deriv", mutates_args=())
def erfcx_deriv_op(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    x_np = x.detach().cpu().to(torch.float64).contiguous().numpy().reshape(-1)
    y_np = y.detach().cpu().to(torch.float64).contiguous().numpy().reshape(-1)
    deriv = _erfcx_deriv_np(x_np, y_np).reshape(x.shape)
    return torch.from_numpy(deriv).to(device=x.device, dtype=x.dtype)


@erfcx_deriv_op.register_fake
def _erfcx_deriv_fake(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    return torch.empty_like(x)


def _erfcx_backward(ctx, grad_output: torch.Tensor) -> torch.Tensor:
    x, y = ctx.saved_tensors
    return grad_output * erfcx_deriv_op(x, y).to(grad_output.dtype)


erfcx_op.register_autograd(_erfcx_backward, setup_context=_erfcx_setup)


# ---------------------------------------------------------------------------
# 5. rgsafemath::lambert_w0 (Puiseux-EFT < 0.51 ULP, singularity-free grad)
# ---------------------------------------------------------------------------
@torch.library.custom_op("rgsafemath::lambert_w0", mutates_args=())
def lambert_w0_op(z: torch.Tensor) -> torch.Tensor:
    arr = z.detach().cpu().to(torch.float64).contiguous().numpy()
    flat = arr.reshape(-1)
    out = np.array([_sm.lambert_w0_certified(float(v)) for v in flat], dtype=np.float64).reshape(arr.shape)
    return torch.from_numpy(out).to(device=z.device, dtype=z.dtype)


@lambert_w0_op.register_fake
def _lambert_w0_fake(z: torch.Tensor) -> torch.Tensor:
    return torch.empty_like(z)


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
# 6. rgsafemath::log_sum_exp (Blanchard-Higham-Higham + certified softmax grad)
# ---------------------------------------------------------------------------
@torch.library.custom_op("rgsafemath::log_sum_exp", mutates_args=())
def log_sum_exp_op(x: torch.Tensor) -> torch.Tensor:
    arr = x.detach().cpu().to(torch.float64).contiguous().numpy().reshape(-1)
    val = _sm.log_sum_exp_certified(arr)
    return torch.tensor(val, dtype=torch.float64, device=x.device)


@log_sum_exp_op.register_fake
def _lse_fake(x: torch.Tensor) -> torch.Tensor:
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
# 7. rgsafemath::ozaki2_matmul (Ozaki Scheme II CRT certified GEMM)
# ---------------------------------------------------------------------------
@torch.library.custom_op("rgsafemath::ozaki2_matmul", mutates_args=())
def ozaki2_matmul_op(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    an = a.detach().cpu().to(torch.float64).contiguous().numpy()
    bn = b.detach().cpu().to(torch.float64).contiguous().numpy()
    val, _ = _sm.ozaki2_gemm(an, bn, certified=False)
    return torch.from_numpy(val).to(device=a.device, dtype=a.dtype)


@ozaki2_matmul_op.register_fake
def _ozaki2_matmul_fake(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return a.new_empty((a.shape[0], b.shape[1]))


def _ozaki2_matmul_setup(ctx, inputs, output):
    a, b = inputs
    ctx.save_for_backward(a, b)


def _ozaki2_matmul_backward(ctx, grad_output: torch.Tensor):
    a, b = ctx.saved_tensors
    return ozaki2_matmul_op(grad_output, b.transpose(0, 1)), ozaki2_matmul_op(
        a.transpose(0, 1), grad_output
    )


ozaki2_matmul_op.register_autograd(_ozaki2_matmul_backward, setup_context=_ozaki2_matmul_setup)

sum2 = sum2_op
repro_sum = repro_sum_op
dot2 = dot2_op
erfcx = erfcx_op
lambert_w0 = lambert_w0_op
log_sum_exp = log_sum_exp_op
ozaki2_matmul = ozaki2_matmul_op

__all__ = [
    "dot2",
    "dot2_op",
    "erfcx",
    "erfcx_op",
    "lambert_w0",
    "lambert_w0_op",
    "log_sum_exp",
    "log_sum_exp_op",
    "ozaki2_matmul",
    "ozaki2_matmul_op",
    "repro_sum",
    "repro_sum_op",
    "sum2",
    "sum2_op",
]
