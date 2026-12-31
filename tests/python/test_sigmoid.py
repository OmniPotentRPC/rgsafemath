"""The logistic function and its logarithm against 60-digit decimals, and their PyTorch ops."""

from __future__ import annotations

import math
from decimal import Context, Decimal

import numpy as np
import pytest

import rgsafemath as sm

CONTEXT = Context(prec=60, Emin=-999999, Emax=999999)
KERNELS = [sm.log_sigmoid_slice, sm.sigmoid_slice]


def reference(kernel, x: float) -> Decimal:
    q = CONTEXT.exp(Decimal(-x))
    one = CONTEXT.add(Decimal(1), q)
    if kernel is sm.sigmoid_slice:
        return CONTEXT.divide(Decimal(1), one)
    if abs(q) > Decimal("1e-20"):
        return -CONTEXT.ln(one)
    return -CONTEXT.subtract(q, CONTEXT.divide(CONTEXT.multiply(q, q), Decimal(2)))


@pytest.mark.parametrize("kernel", KERNELS, ids=["log_sigmoid", "sigmoid"])
def test_slice_is_within_the_stated_error(kernel) -> None:
    rng = np.random.default_rng(1225)
    xs = np.concatenate([rng.uniform(-s, s, 400) for s in (1e-9, 1.0, 40.0, 745.0)])
    for x, got in zip(xs.tolist(), kernel(xs).tolist(), strict=True):
        want = reference(kernel, x)
        error = abs(CONTEXT.subtract(Decimal(got), want)) / Decimal(math.ulp(float(want)))
        assert error <= Decimal("0.502"), (x, got)


@pytest.mark.parametrize("kernel", KERNELS, ids=["log_sigmoid", "sigmoid"])
def test_float32_rounds_the_float64_value(kernel) -> None:
    rng = np.random.default_rng(7)
    xs = np.concatenate(
        [rng.uniform(-s, s, 20_000) for s in (1.0, 20.0, 110.0)] + [[0.0, np.inf, -np.inf, np.nan]]
    ).astype(np.float32)
    single = kernel(xs)
    assert single.dtype == np.float32
    np.testing.assert_array_equal(single, kernel(xs.astype(np.float64)).astype(np.float32))
    # A short array has one thread and other lanes.
    for start in (0, 17, 60_001):
        np.testing.assert_array_equal(kernel(xs[start : start + 3]), single[start : start + 3])
    assert kernel(xs[:12].reshape(3, 4).T).shape == (4, 3)


@pytest.mark.parametrize("kernel", KERNELS, ids=["log_sigmoid", "sigmoid"])
def test_out_has_the_dtype_of_the_result(kernel) -> None:
    for dtype, other in [(np.float32, np.float64), (np.float64, np.float32)]:
        xs = np.linspace(-9.0, 9.0, 40, dtype=dtype)
        want = kernel(xs)
        with pytest.raises(TypeError, match="out must have the dtype"):
            kernel(xs, out=np.empty(40, dtype=other))
        assert kernel(xs, out=xs) is xs
        np.testing.assert_array_equal(xs, want)
    assert kernel([0, 1]).dtype == kernel(np.zeros(2, dtype=np.float16)).dtype == np.float64
    assert kernel(np.empty((0, 3), dtype=np.float32)).shape == (0, 3)


def test_the_ends() -> None:
    xs = np.array([-np.inf, -1.0e5, 0.0, np.inf])
    np.testing.assert_array_equal(sm.log_sigmoid_slice(xs), [-np.inf, -1.0e5, -math.log(2.0), 0.0])
    np.testing.assert_array_equal(sm.sigmoid_slice(xs), [0.0, 0.0, 0.5, 1.0])


torch = pytest.importorskip("torch")
from rgsafemath import torch_ops

OPS = [torch_ops.log_sigmoid_op, torch_ops.sigmoid_op]


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32, torch.float64])
def test_ops_keep_the_dtype_and_have_finite_gradients(dtype: torch.dtype) -> None:
    x = torch.tensor(
        [-1000.0, -90.0, -3.0, 0.0, 3.0, 90.0, 1000.0], dtype=dtype, requires_grad=True
    )
    wide = x.detach().double()
    out = torch_ops.log_sigmoid_op(x)
    assert out.dtype == dtype
    assert torch.equal(out, torch_ops.log_sigmoid_op(wide).to(dtype))
    out.sum().backward()
    assert torch.equal(x.grad, torch_ops.sigmoid_op(-wide).to(dtype))
    assert x.grad[0] == 1.0 and x.grad.isfinite().all()


@pytest.mark.parametrize("op", OPS, ids=["log_sigmoid", "sigmoid"])
def test_op_transforms(op) -> None:
    x = torch.linspace(-4.0, 4.0, 12, dtype=torch.float64).reshape(3, 4).requires_grad_()
    assert torch.autograd.gradcheck(op, (x,))
    assert torch.autograd.gradgradcheck(op, (x,))
    detached = x.detach()
    assert torch.equal(torch.vmap(op)(detached), op(detached))
    assert torch.equal(op(detached[:, ::2]), op(detached)[:, ::2])
    name = "log_sigmoid" if op is torch_ops.log_sigmoid_op else "sigmoid"
    result = torch.library.opcheck(
        getattr(torch.ops.rgsafemath, name).default,
        (x,),
        test_utils=(
            "test_schema",
            "test_faketensor",
            "test_autograd_registration",
            "test_aot_dispatch_dynamic",
        ),
    )
    assert set(result.values()) == {"SUCCESS"}
