"""vmap refuses mismatched rows, and a complex redirect needs a batched argument."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from rgsafemath import torch_ops


def _equal(got: torch.Tensor, ref: torch.Tensor) -> None:
    assert got.dtype == ref.dtype
    assert torch.equal(got, ref)


def _scalar_message(fn, left: torch.Tensor, right: torch.Tensor) -> str:
    with pytest.raises(ValueError) as caught:
        fn(left, right)
    return str(caught.value)


@pytest.mark.parametrize("fn", [torch_ops.dot2_op, torch_ops.repro_dot_op])
@pytest.mark.parametrize("dtype", [torch.float64, torch.complex128])
def test_vmap_refuses_rows_whose_shapes_differ(fn, dtype) -> None:
    """(2, 3) and (3, 2) have one length. The scalar op still refuses them."""
    left = torch.randn(4, 2, 3, dtype=torch.float64).to(dtype)
    right = torch.randn(4, 3, 2, dtype=torch.float64).to(dtype)
    message = _scalar_message(fn, left[0], right[0])
    with pytest.raises(ValueError) as caught:
        torch.vmap(fn)(left, right)
    assert str(caught.value) == message
    partner = right[0]
    with pytest.raises(ValueError) as caught:
        torch.vmap(fn, in_dims=(0, None))(left, partner)
    assert str(caught.value) == _scalar_message(fn, left[0], partner)
    empty_left = left[:0]
    empty_right = right[:0]
    with pytest.raises(ValueError) as caught:
        torch.vmap(fn)(empty_left, empty_right)
    assert "(2, 3)" in str(caught.value) and "(3, 2)" in str(caught.value)
    with pytest.raises(ValueError) as caught:
        torch.vmap(fn, in_dims=(0, None))(empty_left, partner)
    assert "(2, 3)" in str(caught.value) and "(3, 2)" in str(caught.value)


@pytest.mark.parametrize("fn", [torch_ops.dot2_op, torch_ops.repro_dot_op])
@pytest.mark.parametrize("dtype", [torch.float64, torch.complex128])
def test_vmap_of_matching_rows_matches_the_scalar_op(fn, dtype) -> None:
    left = torch.randn(4, 2, 3, dtype=torch.float64).to(dtype)
    right = torch.randn(4, 2, 3, dtype=torch.float64).to(dtype)
    got = torch.vmap(fn)(left, right)
    ref = torch.stack([fn(left[i], right[i]) for i in range(left.shape[0])])
    _equal(got, ref)
    partner = right[0]
    got = torch.vmap(fn, in_dims=(0, None))(left, partner)
    ref = torch.stack([fn(row, partner) for row in left])
    _equal(got, ref)
    empty = torch.empty(0, 2, 3, dtype=dtype)
    blank = torch.vmap(fn)(empty, empty)
    assert tuple(blank.shape) == (0,)
    assert blank.dtype == torch.float64 if dtype == torch.float64 else torch.complex128


def test_complex_captured_tensors_under_vmap_do_not_reenter() -> None:
    """A vmap that does not batch the dot must not call the batch rule again."""
    left = torch.tensor([1.0e16 + 1.0e16j, 1.0 + 0.0j], dtype=torch.complex128)
    right = torch.tensor([1.0 + 1.0j, 1.0 + 0.0j], dtype=torch.complex128)
    rows = torch.zeros(4, 3, dtype=torch.float64)

    def body(row):
        return torch_ops.dot2_op(left, right).real + row.sum()

    got = torch.vmap(body)(rows)
    assert tuple(got.shape) == (4,)
    assert got[0].item() == 1.0

    def body_repro(row):
        return torch_ops.repro_dot_op(left, right).real + row.sum()

    got = torch.vmap(body_repro)(rows)
    assert got[0].item() == 1.0


def test_complex_vmap_nested_under_grad_and_jvp_matches_the_scalar() -> None:
    rows = torch.tensor(
        [
            [1.0e16 + 1.0e16j, 1.0 + 0.0j],
            [1.0 + 0.0j, 1.0 + 0.0j],
            [-1.0e16 - 1.0e16j, 1.0 + 0.0j],
        ],
        dtype=torch.complex128,
    )
    partner = torch.tensor([1.0 + 1.0j, 1.0 + 0.0j], dtype=torch.complex128)
    step = torch.full_like(partner, 0.25 + 0.5j)

    def batched(left, right):
        return torch.vmap(torch_ops.dot2_op, in_dims=(0, None))(left, right)

    def mapped(left, right):
        return torch.stack([torch_ops.dot2_op(row, right) for row in left])

    primal, tangent = torch.func.jvp(
        batched, (rows, partner), (torch.ones_like(rows), step)
    )
    ref_primal, ref_tangent = torch.func.jvp(
        mapped, (rows, partner), (torch.ones_like(rows), step)
    )
    _equal(primal, ref_primal)
    _equal(tangent, ref_tangent)
    ones = torch.ones(rows.shape[0], dtype=torch.complex128)
    leaf = partner.detach().requires_grad_(True)
    (got,) = torch.autograd.grad(batched(rows, leaf), leaf, ones)
    leaves = []
    for row in rows:
        side = partner.detach().requires_grad_(True)
        (side_grad,) = torch.autograd.grad(
            torch_ops.dot2_op(row, side), side, torch.ones((), dtype=torch.complex128)
        )
        leaves.append(side_grad)
    stacked = torch.stack(leaves)
    # ``torch.sum`` drops the cancelled unit. The batch adjoint is ``sum2_dim``.
    expect = torch.complex(
        torch_ops.sum2_dim_op(stacked.real, 0, False),
        torch_ops.sum2_dim_op(stacked.imag, 0, False),
    )
    _equal(got, expect)
    assert got[0].item() == 1.0 + 0.0j


def test_batched_complex_pullback_matches_the_scalar_bits() -> None:
    rows = torch.tensor(
        [
            [1.0e16 + 0.0j, 1.0 + 0.0j, -1.0e16 + 0.0j],
            [0.25 - 0.5j, 2.0 + 0.0j, 0.5 + 0.25j],
        ],
        dtype=torch.complex128,
    )
    partner = torch.tensor([1.0 + 1.0j, 0.5 - 2.0j, 1.0 + 0.0j], dtype=torch.complex128)
    cot = torch.tensor([1.0 + 0.5j, 0.25 - 1.0j], dtype=torch.complex128)
    for fn in (torch_ops.dot2_op, torch_ops.repro_dot_op):
        left = rows.detach().requires_grad_(True)
        right = partner.detach().requires_grad_(True)
        mapped = torch.vmap(fn, in_dims=(0, None))(left, right)
        got_left, got_right = torch.autograd.grad(mapped, (left, right), cot)
        scalar_left = []
        scalar_right = []
        for row, weight in zip(rows, cot, strict=True):
            one = row.detach().requires_grad_(True)
            side = partner.detach().requires_grad_(True)
            one_grad, side_grad = torch.autograd.grad(fn(one, side), (one, side), weight)
            scalar_left.append(one_grad)
            scalar_right.append(side_grad)
        _equal(got_left, torch.stack(scalar_left))
        _equal(got_right, torch.stack(scalar_right).sum(0))


def test_second_forward_of_complex_repro_dot_rows_keeps_the_unit() -> None:
    """A nested jvp of the rows kernel matches the bilinear ``repro_dot`` tangent."""
    rows = torch.tensor(
        [[1.0e16 + 0.0j, 1.0 + 0.0j, -1.0e16 + 0.0j]],
        dtype=torch.complex128,
    )
    partner = torch.ones_like(rows)
    dx = rows.clone()
    dy = torch.ones_like(rows)
    ux = torch.zeros_like(rows)
    uy = torch.ones_like(rows)

    def kernel(left, right):
        return torch.ops.rgsafemath.repro_dot_rows(left, right)

    def first(left, right):
        _value, tangent = torch.func.jvp(kernel, (left, right), (dx, dy))
        return tangent

    got = first(rows, partner)
    ref = kernel(dx, partner) + kernel(rows, dy)
    _equal(got, ref)
    _outer, second = torch.func.jvp(first, (rows, partner), (ux, uy))
    ref_second = kernel(dx, uy) + kernel(ux, dy)
    _equal(second, ref_second)
    assert second.reshape(-1)[0].item() == 1.0 + 0.0j
