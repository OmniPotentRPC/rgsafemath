"""Negated views and ZeroTensor through the stable-library wrappers.

The library is loaded at import, so this process must start with
``RGSAFEMATH_STABLE_LIB`` already set.
"""

from __future__ import annotations

import math

import numpy as np
import torch

import rgsafemath
from rgsafemath import torch_ops


def _bits(tensor: torch.Tensor) -> int:
    return int(tensor.detach().reshape(()).view(torch.int64).item())


def main() -> None:
    assert torch_ops.stable_library_loaded()
    base = torch.tensor([1.0, 2.0, 3.0], dtype=torch.float64)
    negated = torch.ops.aten._neg_view(base)
    assert torch.is_neg(negated)
    assert negated.data_ptr() == base.data_ptr()
    assert torch_ops.repro_sum(negated).item() == -6.0
    assert negated.data_ptr() == base.data_ptr()

    leaf = torch.tensor([1.0, 2.0, 3.0], dtype=torch.float64, requires_grad=True)
    torch_ops.repro_sum(torch.ops.aten._neg_view(leaf)).backward()
    assert torch.equal(leaf.grad, -torch.ones_like(leaf))

    half = torch.tensor([1.0, 2.0, 3.0], dtype=torch.bfloat16)
    assert torch_ops.repro_sum(torch.ops.aten._neg_view(half)).item() == -6.0

    conjugated = torch.tensor([1.0 + 1.0j, 1.0e16, -1.0e16], dtype=torch.complex128).conj()
    assert conjugated.is_conj()
    assert torch_ops.repro_sum(conjugated).item() == 1.0 - 1.0j
    skipped = conjugated[::2]
    assert skipped.is_conj() and not skipped.is_contiguous()
    assert torch_ops.repro_sum(skipped).item() == torch_ops.repro_sum(skipped.resolve_conj()).item()

    dense_neg = torch.tensor([-0.0, -0.0, -0.0], dtype=torch.float64)
    assert _bits(torch_ops.repro_sum(dense_neg)) < 0

    zeros = torch._efficientzerotensor(5, dtype=torch.float64)
    assert torch._is_zerotensor(zeros) and zeros.data_ptr() == 0
    assert torch_ops.repro_sum(zeros).item() == 0.0
    assert _bits(torch_ops.repro_sum(zeros)) == 0
    assert torch_ops.sum2(zeros).item() == 0.0
    assert _bits(torch_ops.sum2(zeros)) == 0
    negated_zeros = torch.ops.aten._neg_view(zeros)
    assert torch.is_neg(negated_zeros) and negated_zeros.data_ptr() == 0
    assert _bits(torch_ops.repro_sum(negated_zeros)) == 0
    assert _bits(torch_ops.sum2(negated_zeros)) == 0
    neg_complex = torch.ops.aten._neg_view(torch._efficientzerotensor(2, dtype=torch.complex128))
    complex_sum = torch_ops.repro_sum(neg_complex)
    assert _bits(complex_sum.real) == 0
    assert _bits(complex_sum.imag) == 0

    dense = torch.zeros(5, dtype=torch.float64)
    assert torch_ops.log_sum_exp(zeros).item() == torch_ops.log_sum_exp(dense).item()
    nan = torch.tensor([float("nan"), 1.0, 2.0, 3.0, 4.0], dtype=torch.float64)
    assert math.isnan(torch_ops.dot2(zeros, nan).item())
    special = torch._efficientzerotensor(3, dtype=torch.float32)
    assert torch.equal(torch_ops.erfcx(special), torch.ones(3, dtype=torch.float32))
    assert torch.equal(torch_ops.lambert_w0(special), torch.zeros(3, dtype=torch.float32))
    left = torch._efficientzerotensor(2, 2, dtype=torch.float64)
    right = torch.ones(2, 2, dtype=torch.float64)
    assert torch.equal(torch_ops.ozaki2_matmul(left, right), torch.zeros(2, 2))
    residual = torch_ops.gemm_exact_residual(left, right, right)
    reference = rgsafemath.gemm_exact_residual(np.zeros((2, 2)), np.ones((2, 2)), np.ones((2, 2)))
    np.testing.assert_array_equal(residual.numpy(), reference)

    grad_zeros = torch._efficientzerotensor(4, dtype=torch.float64, requires_grad=True)
    zero_sum = torch_ops.sum2(grad_zeros)
    assert zero_sum.grad_fn is not None
    zero_sum.backward()
    assert torch.equal(grad_zeros.grad, torch.ones_like(grad_zeros))
    lse_zeros = torch._efficientzerotensor(4, dtype=torch.float64, requires_grad=True)
    lse = torch_ops.log_sum_exp(lse_zeros)
    lse.backward()
    assert torch.allclose(lse_zeros.grad, torch.full((4,), 0.25, dtype=torch.float64))

    names = (
        "mean2",
        "mean2_by",
        "sum2_dim",
        "mean2_dim",
        "log_sum_exp_dim",
        "log_softmax_dim",
        "dot2_dim",
        "log1mexp",
    )
    for name in names:
        assert hasattr(torch.ops.rgsafemath, name), name
    grid = torch._efficientzerotensor(2, 3, dtype=torch.float64)
    summed = torch_ops.sum2_dim_op(grid, 1, False)
    dispatched = torch.ops.rgsafemath.sum2_dim(grid, 1, False)
    assert torch.equal(summed, torch.zeros(2, dtype=torch.float64))
    assert torch.equal(summed, dispatched)
    assert torch_ops.mean2(grid).item() == 0.0
    assert torch.ops.rgsafemath.mean2(grid).item() == 0.0
    signed = torch.ops.aten._neg_view(torch.tensor([1.0, 2.0, 3.0], dtype=torch.float64))
    assert torch_ops.sum2_dim_op(signed, 0, False).item() == -6.0
    print("stable-bits worker ok")


if __name__ == "__main__":
    main()
