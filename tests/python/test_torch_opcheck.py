"""torch.library.opcheck for every rgsafemath custom op.

Torch is optional. The default CI job does not install it, and this module
skips in that job. The ``python-torch`` job pins the CPU wheel and runs it.
"""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
from rgsafemath import torch_ops

_UTILS = (
    "test_schema",
    "test_faketensor",
    "test_autograd_registration",
    "test_aot_dispatch_dynamic",
)


def _leaf(*shape: int, seed: int) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    return torch.randn(*shape, dtype=torch.float64, generator=generator, requires_grad=True)


def _samples() -> list[tuple[str, object, tuple[torch.Tensor, ...]]]:
    return [
        ("sum2", torch_ops.sum2_op, (_leaf(5, seed=1),)),
        ("repro_sum", torch_ops.repro_sum_op, (_leaf(4, seed=2),)),
        ("dot2", torch_ops.dot2_op, (_leaf(5, seed=3), _leaf(5, seed=4))),
        ("repro_dot", torch_ops.repro_dot_op, (_leaf(4, seed=5), _leaf(4, seed=6))),
        ("erfcx", torch_ops.erfcx_op, (_leaf(4, seed=7),)),
        ("erfcx_deriv", torch_ops.erfcx_deriv_op, (_leaf(4, seed=8), _leaf(4, seed=9))),
        (
            "lambert_w0",
            torch_ops.lambert_w0_op,
            (torch.linspace(0.2, 1.4, 4, dtype=torch.float64).requires_grad_(True),),
        ),
        ("log_sum_exp", torch_ops.log_sum_exp_op, (_leaf(4, seed=10),)),
        (
            "ozaki2_matmul",
            torch_ops.ozaki2_matmul_op,
            (_leaf(2, 3, seed=11), _leaf(3, 2, seed=12)),
        ),
        (
            "gemm_exact_residual",
            torch_ops.gemm_exact_residual_op,
            (_leaf(2, 3, seed=13), _leaf(3, 2, seed=14), _leaf(2, 2, seed=15)),
        ),
    ]


_SAMPLES = _samples()
_OP_NAMES = {op: name for name, op, _args in _SAMPLES}


def _checkable(op: object) -> object:
    """opcheck requires an overload.

    With the stable library loaded the public wrapper is a function. The
    registered operator is ``torch.ops.rgsafemath``.
    """
    if isinstance(op, torch._ops.OpOverload):
        return op
    return getattr(torch.ops.rgsafemath, _OP_NAMES[op]).default


def _as_noncontiguous(tensor: torch.Tensor) -> torch.Tensor:
    base = torch.randn(*tensor.shape, 2, dtype=tensor.dtype)
    view = base[..., 0]
    assert not view.is_contiguous()
    return view.detach().requires_grad_(True)


@pytest.mark.parametrize("noncontiguous", [False, True], ids=["contiguous", "noncontiguous"])
@pytest.mark.parametrize("name,op,args", _SAMPLES, ids=[row[0] for row in _SAMPLES])
def test_opcheck(
    name: str, op: object, args: tuple[torch.Tensor, ...], noncontiguous: bool
) -> None:
    del name
    if noncontiguous:
        if op is torch_ops.lambert_w0_op:
            args = (
                torch.linspace(0.2, 1.4, 8, dtype=torch.float64)[::2].detach().requires_grad_(True),
            )
        else:
            args = tuple(_as_noncontiguous(tensor) for tensor in args)
    result = torch.library.opcheck(_checkable(op), args, test_utils=_UTILS)
    assert result == {key: "SUCCESS" for key in _UTILS}


@pytest.mark.parametrize("dtype", [torch.float64, torch.float32], ids=["f64", "f32"])
def test_opcheck_zero_dim_elementwise(dtype: torch.dtype) -> None:
    point = torch.tensor(0.7, dtype=dtype, requires_grad=True)
    other = torch.tensor(0.3, dtype=dtype, requires_grad=True)
    for op, args in (
        (torch_ops.erfcx_op, (point,)),
        (torch_ops.lambert_w0_op, (point,)),
        (torch_ops.erfcx_deriv_op, (point, other)),
    ):
        assert op(*args).shape == ()
        checked = _checkable(op)
        check_args = args
        if checked is not op and dtype != torch.float64:
            # The C++ kernel is float64. The wrapper upcasts and casts back.
            check_args = tuple(
                tensor.detach().to(dtype=torch.float64).requires_grad_(True) for tensor in args
            )
        result = torch.library.opcheck(checked, check_args, test_utils=_UTILS)
        assert result == {key: "SUCCESS" for key in _UTILS}


def test_opcheck_bf16_sums() -> None:
    values = torch.tensor([1.0, -2.0, 0.5, 4.0], dtype=torch.bfloat16, requires_grad=True)
    skipped = values.detach()[::2].requires_grad_()
    assert not skipped.is_contiguous()
    for op, args in (
        (torch_ops.sum2_op, (values,)),
        (torch_ops.repro_sum_op, (values,)),
        (torch_ops.sum2_op, (skipped,)),
        (torch_ops.repro_sum_op, (skipped,)),
    ):
        result = torch.library.opcheck(_checkable(op), args, test_utils=_UTILS)
        assert result == {key: "SUCCESS" for key in _UTILS}
