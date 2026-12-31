"""gradcheck coverage for every rgsafemath custom op, including the exact residual VJP."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
from rgsafemath import torch_ops


def test_erfcx_deriv_gradcheck_low_high_and_mixed() -> None:
    x_lo = torch.tensor([-1.5, 0.0, 2.5, 8.0], dtype=torch.float64, requires_grad=True)
    y_lo = torch.tensor([0.3, 1.0, 0.2, 0.07], dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(torch_ops.erfcx_deriv, (x_lo, y_lo))
    assert torch.autograd.gradgradcheck(torch_ops.erfcx_deriv, (x_lo, y_lo))

    x_hi = torch.tensor([11.0, 25.0, 60.0], dtype=torch.float64, requires_grad=True)
    y_hi = torch.tensor([0.05, 0.02, 0.01], dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(torch_ops.erfcx_deriv, (x_hi, y_hi))
    assert torch.autograd.gradgradcheck(torch_ops.erfcx_deriv, (x_hi, y_hi))

    x_mix = torch.tensor([-0.5, 0.0, 3.0, 12.0, 30.0], dtype=torch.float64, requires_grad=True)
    y_mix = torch.tensor([1.4, 1.0, 0.18, 0.047, 0.019], dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(torch_ops.erfcx_deriv, (x_mix, y_mix))
    assert torch.autograd.gradgradcheck(torch_ops.erfcx_deriv, (x_mix, y_mix))


def test_erfcx_deriv_kink_matches_the_right_hand_difference() -> None:
    """``x = 10`` takes the series. A central step crosses into ``x < 10``."""
    x = torch.tensor([10.0], dtype=torch.float64)
    y = torch.tensor([0.4], dtype=torch.float64)
    eps = 1.0e-6
    right = (torch_ops.erfcx_deriv(x + eps, y) - torch_ops.erfcx_deriv(x, y)) / eps
    left = (torch_ops.erfcx_deriv(x, y) - torch_ops.erfcx_deriv(x - eps, y)) / eps
    xg = x.detach().clone().requires_grad_(True)
    yg = y.detach().clone().requires_grad_(True)
    torch_ops.erfcx_deriv(xg, yg).backward()
    assert xg.grad is not None and yg.grad is not None
    assert torch.allclose(xg.grad, right, rtol=1.0e-6, atol=1.0e-8)
    assert yg.grad.item() == 0.0
    assert abs(left.item() - xg.grad.item()) > 1.0e-2

    low = torch.tensor([10.0 - 1.0e-3], dtype=torch.float64, requires_grad=True)
    high = torch.tensor([10.0 + 1.0e-3], dtype=torch.float64, requires_grad=True)
    y_low = torch.tensor([0.4], dtype=torch.float64, requires_grad=True)
    y_high = torch.tensor([0.2], dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(torch_ops.erfcx_deriv, (low, y_low))
    assert torch.autograd.gradgradcheck(torch_ops.erfcx_deriv, (low, y_low))
    assert torch.autograd.gradcheck(torch_ops.erfcx_deriv, (high, y_high))
    assert torch.autograd.gradgradcheck(torch_ops.erfcx_deriv, (high, y_high))

    at_kink = torch.tensor([8.0, 10.0, 12.0], dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(torch_ops.erfcx, (at_kink,))
    assert torch.autograd.gradgradcheck(torch_ops.erfcx, (at_kink,))


def test_scalar_specials_keep_rank_and_match_a_length_one_grad() -> None:
    """A 0-dim input stays 0-dim, so scalar backward matches the length-1 row."""
    scalar = torch.tensor(0.5, dtype=torch.float64, requires_grad=True)
    got = torch_ops.erfcx(scalar)
    assert tuple(got.shape) == ()
    got.backward()
    row = torch.tensor([0.5], dtype=torch.float64, requires_grad=True)
    torch_ops.erfcx(row).sum().backward()
    assert torch.equal(scalar.grad, row.grad[0])
    deriv = torch_ops.erfcx_deriv(scalar.detach(), got.detach())
    assert tuple(deriv.shape) == ()
    assert torch.equal(scalar.grad, deriv)

    scalar_w = torch.tensor(0.3, dtype=torch.float64, requires_grad=True)
    value = torch_ops.lambert_w0(scalar_w)
    assert tuple(value.shape) == ()
    value.backward()
    row_w = torch.tensor([0.3], dtype=torch.float64, requires_grad=True)
    torch_ops.lambert_w0(row_w).sum().backward()
    assert torch.equal(scalar_w.grad, row_w.grad[0])

    assert tuple(torch_ops.erfcx(torch.tensor(-0.25, dtype=torch.float32)).shape) == ()
    assert tuple(torch_ops.lambert_w0(torch.tensor(0.4, dtype=torch.float32)).shape) == ()
    assert torch.autograd.gradcheck(
        torch_ops.erfcx, (torch.tensor(0.5, dtype=torch.float64, requires_grad=True),)
    )
    assert torch.autograd.gradcheck(
        torch_ops.lambert_w0, (torch.tensor(0.3, dtype=torch.float64, requires_grad=True),)
    )


def test_erfcx_gradcheck_uses_deriv_backward() -> None:
    x_lo = torch.tensor([-1.0, 0.0, 1.5, 6.0], dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(torch_ops.erfcx, (x_lo,))
    assert torch.autograd.gradgradcheck(torch_ops.erfcx, (x_lo,))
    x_hi = torch.tensor([12.0, 25.0, 50.0], dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(torch_ops.erfcx, (x_hi,))
    assert torch.autograd.gradgradcheck(torch_ops.erfcx, (x_hi,))


def test_gemm_exact_residual_gradcheck() -> None:
    torch.manual_seed(0)
    a = torch.randn(3, 4, dtype=torch.float64, requires_grad=True)
    b = torch.randn(4, 2, dtype=torch.float64, requires_grad=True)
    c = torch.randn(3, 2, dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(torch_ops.gemm_exact_residual, (a, b, c))
    assert torch.autograd.gradgradcheck(torch_ops.gemm_exact_residual, (a, b, c))


def test_gemm_vjp_keeps_the_cancelled_unit() -> None:
    """``[1e16, 1, -1e16] @ ones`` is 1. matmul and Ozaki-II both return 0."""
    big = 1.0e16
    a = torch.tensor([[1.0]], dtype=torch.float64, requires_grad=True)
    b = torch.tensor([[1.0, 1.0, 1.0]], dtype=torch.float64, requires_grad=True)
    c = torch.zeros(1, 3, dtype=torch.float64, requires_grad=True)
    cotangent = torch.tensor([[big, 1.0, -big]], dtype=torch.float64)
    torch_ops.gemm_exact_residual(a, b, c).backward(cotangent)
    assert a.grad is not None and a.grad.item() == -1.0
    assert torch.equal(b.grad, -cotangent)
    assert torch.equal(c.grad, cotangent)
    naive = -(cotangent @ b.detach().transpose(0, 1))
    assert naive.item() == 0.0


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf")])
def test_gemm_vjp_passes_a_nonfinite_cotangent(bad: float) -> None:
    a = torch.tensor([[1.0, 2.0], [3.0, 4.0]], dtype=torch.float64, requires_grad=True)
    b = torch.tensor([[1.0, 2.0], [3.0, 5.0]], dtype=torch.float64, requires_grad=True)
    c = torch.zeros(2, 2, dtype=torch.float64)
    cotangent = torch.tensor([[bad, 1.0], [1.0, 1.0]], dtype=torch.float64)
    torch_ops.gemm_exact_residual(a, b, c).backward(cotangent)
    for grad, want in (
        (a.grad, -(cotangent @ b.detach().T)),
        (b.grad, -(a.detach().T @ cotangent)),
    ):
        torch.testing.assert_close(grad, want, rtol=0.0, atol=0.0, equal_nan=True)
    assert a.grad[1].tolist() == [-3.0, -8.0]


def test_remaining_ops_gradcheck() -> None:
    x = torch.tensor([1.2, -0.7, 3.4, 0.5], dtype=torch.float64, requires_grad=True)
    y = torch.tensor([-0.4, 2.1, 0.8, -1.3], dtype=torch.float64, requires_grad=True)
    z = torch.tensor([0.2, 0.5, 0.0, 1.5], dtype=torch.float64, requires_grad=True)
    for op in (torch_ops.sum2, torch_ops.repro_sum, torch_ops.log_sum_exp):
        assert torch.autograd.gradcheck(op, (x,))
        assert torch.autograd.gradgradcheck(op, (x,))
    for op in (torch_ops.dot2, torch_ops.repro_dot):
        assert torch.autograd.gradcheck(op, (x, y))
        assert torch.autograd.gradgradcheck(op, (x, y))
    assert torch.autograd.gradcheck(torch_ops.lambert_w0, (z,))
    assert torch.autograd.gradgradcheck(torch_ops.lambert_w0, (z,))
    torch.manual_seed(1)
    a = torch.randn(3, 4, dtype=torch.float64, requires_grad=True)
    b = torch.randn(4, 2, dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(torch_ops.ozaki2_matmul, (a, b))
    assert torch.autograd.gradgradcheck(torch_ops.ozaki2_matmul, (a, b))
