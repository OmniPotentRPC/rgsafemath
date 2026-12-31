"""Dtype and tensor-kind contract for the rgsafemath PyTorch custom ops.

``float16``, ``bfloat16``, and ``float32`` values are exact in ``float64``.
Reductions, dots, ``log_sum_exp``, and both GEMMs run the certified
``float64`` kernel and return ``float64``.
Casting that result back to the source dtype can overflow: ``1000`` times
``float16(65504)`` is ``65504000`` in ``float64`` and ``inf`` in ``float16``.
``erfcx``, ``erfcx_deriv``, ``lambert_w0``, ``log_sigmoid``, and ``sigmoid``
upcast, evaluate in ``float64``, and round once to the input dtype.
``complex64`` and ``complex128`` are bilinear sums and dots only.
Sums run the real kernel on each half.
A dot puts every bilinear product in one real reduction.
The product does not conjugate an operand.
Complex ``erfcx``, Lambert W, ``log_sum_exp``, and the GEMMs raise
``TypeError``.
``sum2``, ``repro_sum``, ``dot2``, ``repro_dot``, ``erfcx``, and
``erfcx_deriv`` have CUDA kernels and require ``float64``.
Row reductions and the compensated mean do too.
That check raises ``TypeError`` before the CUDA library lookup.
``lambert_w0``, ``log_sum_exp``, ``log_sigmoid``, ``sigmoid``,
``ozaki2_matmul``, and ``gemm_exact_residual`` have no CUDA kernel.
Any CUDA tensor on those six raises ``DeviceContractError`` before the
dtype check.
Neither path copies to the host.
Integers, bools, float8, and mixed dtypes raise ``TypeError``.

``erfcx_deriv(x, erfcx(x))`` in ``float16`` is not one rounding of the
``float64`` derivative.
Below 10 the formula is ``2*x*erfcx(x) - 2/sqrt(pi)``, and those terms
cancel.
The single kernel, given the ``y`` it actually received, stays within one
unit in the last place of that ``y``'s dtype.
The composed ``float16`` call can be many units in the last place out
because ``erfcx(x)`` was already rounded.
"""

from __future__ import annotations

import sys

if sys.platform == "emscripten":
    from rgsafemath.wasm_torch import install as _install_torch_shim

    _install_torch_shim()

import torch

_REAL_DTYPES = (
    torch.float16,
    torch.bfloat16,
    torch.float32,
    torch.float64,
)
_COMPLEX_DTYPES = (torch.complex64, torch.complex128)
_COMPLEX_OPS = frozenset({"sum2", "repro_sum", "dot2", "repro_dot"})
# ``dot2_dim`` stays out of this set. ``_dot2_vmap`` packs a complex row and
# calls the real operator twice.
_WIDE_OUTPUT_OPS = frozenset(
    {
        "sum2",
        "sum2_dim",
        "mean2",
        "mean2_dim",
        "mean2_by",
        "repro_sum",
        "dot2",
        "dot2_dim",
        "repro_dot",
        "log_sum_exp",
        "log_sum_exp_dim",
        "log_softmax_dim",
        "log1mexp",
        "ozaki2_matmul",
        "gemm_exact_residual",
    }
)
_ELEMENTWISE_OPS = frozenset(
    {"as_float64", "erfcx", "erfcx_deriv", "lambert_w0", "log1mexp", "log_sigmoid", "sigmoid"}
)
_CUDA_KERNEL_OPS = frozenset(
    {
        "sum2",
        "sum2_dim",
        "mean2",
        "mean2_dim",
        "mean2_by",
        "repro_sum",
        "dot2",
        "dot2_dim",
        "repro_dot",
        "log_sum_exp_dim",
        "log_softmax_dim",
        "erfcx",
        "erfcx_deriv",
    }
)
_SPARSE_SUM_OPS = frozenset({"sum2", "repro_sum"})
_ZERO_SHORT_CIRCUIT_OPS = frozenset(
    {
        "sum2",
        "sum2_dim",
        "mean2",
        "mean2_dim",
        "mean2_by",
        "repro_sum",
        "log_sum_exp",
        "log_sum_exp_dim",
    }
)
_SPARSE_LAYOUTS = frozenset(
    {
        torch.sparse_coo,
        torch.sparse_csr,
        torch.sparse_csc,
        torch.sparse_bsr,
        torch.sparse_bsc,
    }
)
_ABSTRACT_SUBCLASSES = frozenset(
    {"FakeTensor", "FunctionalTensor", "Parameter", "UninitializedParameter"}
)
_NESTED_KEYS = (
    "NestedTensorCPU",
    "NestedTensorCUDA",
    "NestedTensorMeta",
    "CompositeImplicitAutogradNestedTensor",
)

DTYPE_POLICY: dict[str, dict[str, str]] = {}
for _name in (
    "sum2",
    "repro_sum",
    "dot2",
    "repro_dot",
    "sum2_dim",
    "mean2",
    "mean2_dim",
    "mean2_by",
    "dot2_dim",
    "log_sum_exp",
    "log_sum_exp_dim",
    "log_softmax_dim",
    "log1mexp",
    "log_sigmoid",
    "sigmoid",
    "ozaki2_matmul",
    "gemm_exact_residual",
    "erfcx",
    "erfcx_deriv",
    "lambert_w0",
):
    _wide = _name in _WIDE_OUTPUT_OPS
    _complex = "bilinear_complex128" if _name in _COMPLEX_OPS else "rejected"
    DTYPE_POLICY[_name] = {
        "compute": "float64",
        "output": "float64" if _wide else "input_dtype",
        "complex": _complex,
        "cuda": "float64_only" if _name in _CUDA_KERNEL_OPS else "cpu_only",
    }


class DeviceContractError(NotImplementedError):
    """Raised when an op has no native backend for the input tensor's device."""


def reduction_dtype(dtype: torch.dtype) -> torch.dtype:
    """Dtype of a reduction, dot, log-sum-exp, or GEMM result."""
    if dtype.is_complex:
        return torch.complex128
    return torch.float64


def _allowed_dtype_text(op_name: str) -> str:
    if op_name in _COMPLEX_OPS:
        return "float16, bfloat16, float32, float64, complex64, and complex128"
    return "float16, bfloat16, float32, and float64"


def _dtype_allowed(dtype: torch.dtype, op_name: str) -> bool:
    if dtype in _REAL_DTYPES:
        return True
    return dtype in _COMPLEX_DTYPES and op_name in _COMPLEX_OPS


def _reject_dtype(dtype: torch.dtype, op_name: str, *, cuda: bool) -> None:
    if cuda:
        if dtype == torch.float64:
            return
        raise TypeError(
            f"rgsafemath::{op_name} CUDA kernel requires float64 (got {dtype}); "
            "no silent host upcast and no silent precision downgrade."
        )
    if _dtype_allowed(dtype, op_name):
        return
    extra = ""
    if dtype.is_complex and op_name not in _COMPLEX_OPS:
        extra = (
            " Complex support is limited to bilinear sum2, repro_sum, dot2, "
            "and repro_dot. There is no certified complex erfcx, Lambert W, "
            "log_sum_exp, or Ozaki GEMM."
        )
    raise TypeError(
        f"rgsafemath::{op_name} does not accept {dtype}. "
        f"CPU accepts {_allowed_dtype_text(op_name)}.{extra}"
    )


def _is_nested(tensor: torch.Tensor) -> bool:
    kind = type(tensor).__name__
    if kind == "NestedTensor":
        return True
    layout = getattr(tensor, "layout", torch.strided)
    if layout == getattr(torch, "jagged", None):
        return True
    try:
        return bool(tensor.is_nested)
    except RuntimeError:
        return False


def _reject_kind(tensor: torch.Tensor, op_name: str) -> None:
    """Reject kinds whose storage is not the mathematical value.

    FakeTensor, FunctionalTensor, and Parameter pass through.
    A ``DTensor`` is handled by the sharding strategy, which calls this
    kernel on the local tensor.
    A ``DTensor`` that still arrives wrapped is a dispatch subclass and
    raises, so a shard is never summed as if it were the full vector.
    """
    kind = type(tensor).__name__
    module = type(tensor).__module__
    if _is_nested(tensor):
        raise TypeError(
            f"rgsafemath::{op_name} does not support nested tensors. "
            "Nested layouts are jagged, so this op will not flatten them. "
            "Map it over the components you choose."
        )
    if kind in _ABSTRACT_SUBCLASSES:
        return
    if type(tensor) is not torch.Tensor:
        raise TypeError(
            f"rgsafemath::{op_name} received __torch_dispatch__ subclass "
            f"{module}.{kind} that did not unwrap to a strided tensor. "
            "Unwrap inside __torch_dispatch__ before calling the op."
        )
    layout = getattr(tensor, "layout", torch.strided)
    if layout == torch.strided:
        return
    if tensor.device.type not in {"cpu", "meta"}:
        raise DeviceContractError(
            f"rgsafemath::{op_name} has no native CUDA kernel for layout {layout}. "
            "Silent host copies (.cpu()) are forbidden."
        )
    if layout in _SPARSE_LAYOUTS and op_name in _SPARSE_SUM_OPS:
        return
    raise TypeError(
        f"rgsafemath::{op_name} does not support layout {layout}. "
        "Implicit zeros are not the additive identity for this op, "
        "and this kernel will not densify. Pass a strided tensor."
    )


def check_tensors(
    tensors: tuple[torch.Tensor, ...],
    op_name: str,
    *,
    cuda_ok: bool,
) -> str:
    """Validate kind, device, and dtype. Return ``cpu``, ``cuda``, or ``meta``.

    Does not read tensor values.
    A non-float64 CUDA tensor on a CUDA kernel raises ``TypeError`` before
    the library lookup.
    A CUDA tensor on a CPU-only op raises ``DeviceContractError`` first.
    """
    if not tensors:
        raise ValueError(f"rgsafemath::{op_name} received no tensors")
    for tensor in tensors:
        _reject_kind(tensor, op_name)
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
    if first.device.type == "meta":
        return "meta"
    if cuda:
        return "cuda"
    return "cpu"


def _structural_zero(tensor: torch.Tensor) -> bool:
    if type(tensor) is not torch.Tensor:
        return False
    return bool(torch._is_zerotensor(tensor))


def resolve_views(tensor: torch.Tensor, *, detach: bool = True) -> torch.Tensor:
    """Materialize conj and neg bits, then return a contiguous tensor.

    Detach is the default. The stable-library kernels keep the autograd
    edge so the C++ backward still runs.
    """
    if torch.is_conj(tensor):
        tensor = torch.resolve_conj(tensor)
    if torch.is_neg(tensor):
        tensor = torch.resolve_neg(tensor)
    tensor = tensor.contiguous()
    if detach:
        return tensor.detach()
    return tensor


def sparse_coefficients(tensor: torch.Tensor, *, detach: bool = True) -> torch.Tensor:
    """Stored sparse coefficients, including uncoalesced COO duplicates.

    ``coalesce`` first adds duplicates with PyTorch's sum, which rounds.
    Float64 ``[1e16, 1, -1e16]`` at one index coalesces to ``0``.
    Those three plus a ``2`` at that same index coalesce to ``2``.
    A ``2`` at another index stays.
    The certified sum of the uncoalesced stored coefficients is ``3``.
    ``values`` refuses an uncoalesced COO tensor, so the buffer is ``_values``.
    """
    values = tensor._values() if tensor.layout == torch.sparse_coo else tensor.values()
    return resolve_views(values, detach=detach).reshape(-1)


def _unwrap_functional(tensor: torch.Tensor) -> torch.Tensor:
    if type(tensor).__name__ != "FunctionalTensor":
        return tensor
    elem = getattr(tensor, "elem", None)
    converter = getattr(torch, "_from_functional_tensor", None)
    if elem is None or converter is None:
        return tensor
    return converter(elem)


def prepare_compute(
    tensor: torch.Tensor,
    op_name: str,
    *,
    zero_short_circuit: bool,
    detach: bool = True,
) -> tuple[torch.Tensor, bool]:
    """Return ``(storage, structural_zero)`` for an eager kernel.

    A reduction of a ``ZeroTensor`` does not read the null pointer.
    Dots and elementwise ops receive a dense zero instead, because
    ``0 * NaN`` is ``NaN`` and ``erfcx(0)`` is ``1``.
    ``detach=False`` keeps the autograd edge for a caller that is not
    itself inside a custom op, such as the stable-library public functions.
    """
    tensor = _unwrap_functional(tensor)
    if _structural_zero(tensor):
        if zero_short_circuit and op_name in _ZERO_SHORT_CIRCUIT_OPS:
            return tensor, True
        dense = torch.zeros(tensor.shape, dtype=tensor.dtype, device=tensor.device)
        return dense, False
    if type(tensor) is torch.Tensor and tensor.layout != torch.strided:
        return sparse_coefficients(tensor, detach=detach), False
    return resolve_views(tensor, detach=detach), False


_HOOKS_INSTALLED = False


def install_tensor_kind_hooks(op_names: tuple[str, ...]) -> list[str]:
    """Register nested-tensor errors and DTensor placements.

    A missing dispatch key is recorded and does not fail the import.
    Elementwise ops keep a shard.
    Reductions, dots, ``log_sum_exp``, and both GEMMs are ``Replicate``,
    so every rank holds the full certified result.
    """
    global _HOOKS_INSTALLED
    if _HOOKS_INSTALLED:
        return []
    _HOOKS_INSTALLED = True
    notes: list[str] = []
    for op_name in op_names:
        message = (
            f"rgsafemath::{op_name} does not support nested tensors. "
            "Nested layouts are jagged, so this op will not flatten them. "
            "Map it over the components you choose."
        )

        def reject(*_args: object, _message: str = message, **_kwargs: object) -> None:
            raise TypeError(_message)

        for key in _NESTED_KEYS:
            try:
                torch.library.impl(f"rgsafemath::{op_name}", key, reject)
            except RuntimeError as exc:
                notes.append(f"{op_name} {key}: {exc}")
        try:
            from torch.nested._internal.ops import JAGGED_OPS_TABLE

            overload = getattr(torch.ops.rgsafemath, op_name).default
            JAGGED_OPS_TABLE[overload] = reject
        except Exception as exc:
            notes.append(f"{op_name} jagged: {exc}")
    try:
        _install_dtensor_strategies(op_names)
    except Exception as exc:
        notes.append(f"dtensor: {exc}")
    return notes


def _ndim(spec: object) -> int:
    shape = getattr(spec, "shape", None)
    if shape is None:
        meta = getattr(spec, "tensor_meta", None)
        shape = getattr(meta, "shape", None)
    if shape is None:
        return 0
    return len(shape)


def _install_dtensor_strategies(op_names: tuple[str, ...]) -> None:
    from torch.distributed.tensor.experimental import register_sharding

    for op_name in op_names:
        elementwise = op_name in _ELEMENTWISE_OPS
        namespace = getattr(torch.ops, "rgsafemath", None)
        if namespace is None or not hasattr(namespace, op_name):
            # The stable library does not define every Python kernel.
            # Skip the missing schema instead of dropping the strategies
            # already registered for the ops that do exist.
            continue
        overload = getattr(namespace, op_name).default

        def strategy(*args: object, _elementwise: bool = elementwise) -> list:
            from torch.distributed.tensor import Replicate, Shard

            specs = [arg for arg in args if hasattr(arg, "shape")]
            n_inputs = len(specs)
            rules = [([Replicate()], [Replicate()] * n_inputs)]
            if _elementwise and specs:
                for dim in range(_ndim(specs[0])):
                    rules.append(([Shard(dim)], [Shard(dim)] * n_inputs))
            return rules

        register_sharding(overload)(strategy)
