"""Ozaki Scheme II certificate for 1e16 + 1 - 1e16.

The exact product is 1. The kernel returns 0 because that unit is a tie on
the quantum-2 grid of the 2^54 row scale. The certified absolute bound is
the outward-rounded truncation certificate, and the error lies inside it.
"""

from __future__ import annotations

import numpy as np
import pytest

import rgsafemath

# 0x1.800000000000bp+3, the certificate produced by the Scheme II formula.
_BOUND_BITS = 0x4028_0000_0000_000B


def _bits(value: float) -> int:
    return int(np.float64(value).view(np.int64))


def test_ozaki2_1e16_product_is_inside_certificate() -> None:
    row = np.array([1.0e16, 1.0, -1.0e16], dtype=np.float64)
    col = np.ones(3, dtype=np.float64)
    value, bound = rgsafemath.ozaki2_gemm(row.reshape(1, 3), col.reshape(3, 1), certified=True)
    dot, dot_bound = rgsafemath.ozaki2_dot(row, col, certified=True)
    exact = rgsafemath.repro_dot(row, col)

    assert value.shape == (1, 1)
    assert exact == 1.0
    assert _bits(value[0, 0]) == 0
    assert _bits(dot) == 0
    assert _bits(bound[0, 0]) == _BOUND_BITS
    assert _bits(dot_bound) == _BOUND_BITS
    assert abs(float(value[0, 0]) - exact) <= float(bound[0, 0])

    accurate, no_bound = rgsafemath.ozaki2_gemm(
        row.reshape(1, 3), col.reshape(3, 1), certified=False
    )
    assert _bits(accurate[0, 0]) == 0
    assert no_bound is None


def test_ozaki2_matmul_matches_scheme_ii_value() -> None:
    torch = pytest.importorskip("torch")
    from rgsafemath import torch_ops

    a = torch.tensor([[1.0e16, 1.0, -1.0e16]], dtype=torch.float64)
    b = torch.tensor([[1.0], [1.0], [1.0]], dtype=torch.float64)
    got = torch_ops.ozaki2_matmul(a, b)
    exact = torch_ops.repro_dot(a.reshape(-1), b.reshape(-1))
    assert int(got.view(torch.int64).item()) == 0
    assert exact.item() == 1.0
    residual = torch_ops.gemm_exact_residual(a, b, torch.zeros(1, 1, dtype=torch.float64))
    assert residual.item() == -1.0
    assert rgsafemath.exact_dot(a.reshape(-1).numpy(), b.reshape(-1).numpy()) == 1.0
