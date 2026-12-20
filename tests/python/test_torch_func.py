"""torch.func on the raw rgsafemath ops: vmap, grad, jacrev, jvp, jacfwd."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
from rgsafemath import torch_ops

_RAW = torch.ops.rgsafemath


def _equal(got: torch.Tensor, ref: torch.Tensor) -> None:
    assert got.dtype == ref.dtype
    assert torch.equal(got, ref)


def test_vmap_does_not_fold_a_reduction_batch() -> None:
    rows = torch.tensor(
        [[1.0e16, 1.0, -1.0e16, 0.0], [1.0e16, 1.0, -1.0e16, 2.0]],
        dtype=torch.float64,
    )
    for fn in (torch_ops.sum2, _RAW.sum2, torch_ops.repro_sum, _RAW.repro_sum):
        got = torch.vmap(fn)(rows)
        _equal(got, torch.tensor([1.0, 3.0], dtype=torch.float64))


def test_vmap_matches_a_python_map() -> None:
    xs = torch.tensor([[1.0e16, 1.0, -1.0e16], [2.0, 3.0, 4.0]], dtype=torch.float64)
    ys = torch.tensor([[1.0, 1.0, 1.0], [1.0, 0.5, -1.0]], dtype=torch.float64)
    for fn in (torch_ops.dot2, _RAW.dot2, torch_ops.repro_dot, _RAW.repro_dot):
        got = torch.vmap(fn)(xs, ys)
        ref = torch.stack([fn(xs[i], ys[i]) for i in range(xs.shape[0])])
        _equal(got, ref)
        assert got[0].item() == 1.0

    rows = torch.linspace(-1.0, 2.0, 12, dtype=torch.float64).reshape(3, 4)
    for fn in (torch_ops.erfcx, _RAW.erfcx, torch_ops.lambert_w0, _RAW.lambert_w0):
        sample = rows.clamp(min=0.1) if fn in (torch_ops.lambert_w0, _RAW.lambert_w0) else rows
        got = torch.vmap(fn)(sample)
        ref = torch.stack([fn(row) for row in sample])
        _equal(got, ref)

    y = torch.tensor([0.2, -0.1, 0.4, 0.0], dtype=torch.float64)
    got = torch.vmap(lambda row: torch_ops.erfcx_deriv(row, y))(rows)
    ref = torch.stack([torch_ops.erfcx_deriv(row, y) for row in rows])
    _equal(got, ref)

    left = torch.randn(2, 3, 4, dtype=torch.float64)
    right = torch.randn(2, 4, 2, dtype=torch.float64)
    got = torch.vmap(torch_ops.ozaki2_matmul)(left, right)
    ref = torch.stack([torch_ops.ozaki2_matmul(left[i], right[i]) for i in range(2)])
    _equal(got, ref)
    residual_c = torch.randn(2, 3, 2, dtype=torch.float64)
    got = torch.vmap(torch_ops.gemm_exact_residual)(left, right, residual_c)
    ref = torch.stack(
        [torch_ops.gemm_exact_residual(left[i], right[i], residual_c[i]) for i in range(2)]
    )
    _equal(got, ref)


def test_vmap_empty_batch_and_unbatched_partner() -> None:
    empty = torch.empty(0, 4, dtype=torch.float64)
    got = torch.vmap(torch_ops.sum2)(empty)
    assert tuple(got.shape) == (0,)
    partner = torch.tensor([1.0, 2.0, 3.0, 4.0], dtype=torch.float64)
    rows = torch.tensor([[1.0, 0.0, -1.0, 2.0], [1.0e16, 1.0, -1.0e16, 2.0]], dtype=torch.float64)
    got = torch.vmap(torch_ops.repro_dot, in_dims=(0, None))(rows, partner)
    ref = torch.stack([torch_ops.repro_dot(row, partner) for row in rows])
    _equal(got, ref)


def test_grad_jacrev_jvp_jacfwd_on_raw_ops() -> None:
    x = torch.tensor([1.0, -2.0, 0.5], dtype=torch.float64)
    tangent = torch.tensor([0.25, 0.5, -1.0], dtype=torch.float64)
    for fn in (torch_ops.sum2, _RAW.sum2, torch_ops.repro_sum, _RAW.repro_sum):
        grad = torch.func.grad(fn)(x)
        _equal(grad, torch.ones_like(x))
        primal, jvp = torch.func.jvp(fn, (x,), (tangent,), strict=True)
        assert primal.item() == pytest.approx(fn(x).item())
        assert jvp.item() == pytest.approx(tangent.sum().item())
        jac = torch.func.jacrev(fn)(x)
        _equal(jac, torch.ones_like(x))
        fwd = torch.func.jacfwd(fn)(x)
        _equal(fwd, torch.ones_like(x))

    cancelled = torch.tensor([1.0e16, 1.0, -1.0e16], dtype=torch.float64)
    _primal, jvp = torch.func.jvp(_RAW.repro_sum, (cancelled,), (cancelled,), strict=True)
    assert jvp.item() == 1.0
    assert torch.sum(cancelled).item() == 0.0


def test_jvp_of_complex_sums_and_dots_keeps_the_imaginary_part() -> None:
    """The complex ops are bilinear, so the tangent is ``J @ v`` without a conjugate."""
    x = torch.tensor([1.0 + 2.0j, 3.0 - 1.0j], dtype=torch.complex128)
    y = torch.tensor([2.0 - 1.0j, 0.5 + 3.0j], dtype=torch.complex128)
    dx = torch.tensor([0.5 + 1.0j, -1.0 + 0.25j], dtype=torch.complex128)
    dy = torch.tensor([0.25 - 2.0j, 1.0 + 1.0j], dtype=torch.complex128)
    for fn in (_RAW.sum2, _RAW.repro_sum):
        _primal, got = torch.func.jvp(fn, (x,), (dx,), strict=True)
        _equal(got, dx.sum())
    for fn in (_RAW.dot2, _RAW.repro_dot):
        _primal, got = torch.func.jvp(fn, (x, y), (dx, dy), strict=True)
        _equal(got, (dx * y).sum() + (x * dy).sum())
    _primal, got = torch.func.jvp(_RAW.sum2, (x.to(torch.complex64),), (dx.to(torch.complex64),))
    _equal(got, dx.sum())

    cancelled = torch.tensor([1.0e16 + 0.0j, 1.0 + 2.0j, -1.0e16 + 0.0j], dtype=torch.complex128)
    _primal, got = torch.func.jvp(_RAW.repro_sum, (cancelled,), (cancelled,), strict=True)
    assert got.item() == 1.0 + 2.0j


def test_vmap_jvp_of_a_scalar_erfcx_matches_the_derivative() -> None:
    rows = torch.tensor([-0.2, 0.5, 12.0], dtype=torch.float64)

    def tangent(value: torch.Tensor) -> torch.Tensor:
        _primal, out = torch.func.jvp(_RAW.erfcx, (value,), (torch.ones_like(value),), strict=True)
        return out

    got = torch.vmap(tangent)(rows)
    _equal(got, torch_ops.erfcx_deriv(rows, torch_ops.erfcx(rows)))


def test_empty_vmap_jvp_keeps_a_zero_batch() -> None:
    def erfcx_tangent(row: torch.Tensor) -> torch.Tensor:
        _primal, out = torch.func.jvp(_RAW.erfcx, (row,), (torch.ones_like(row),), strict=True)
        return out

    got = torch.vmap(erfcx_tangent)(torch.empty(0, 3, dtype=torch.float64))
    assert tuple(got.shape) == (0, 3)
    assert got.dtype == torch.float64
    got = torch.vmap(erfcx_tangent, in_dims=1)(torch.empty(3, 0, dtype=torch.float64))
    assert tuple(got.shape) == (0, 3)

    def sum_tangent(row: torch.Tensor) -> torch.Tensor:
        _primal, out = torch.func.jvp(_RAW.repro_sum, (row,), (row,), strict=True)
        return out

    got = torch.vmap(sum_tangent)(torch.empty(0, 4, dtype=torch.float64))
    assert tuple(got.shape) == (0,)
    assert got.dtype == torch.float64
    nested = torch.empty(0, 2, 3, dtype=torch.float64)
    got = torch.vmap(torch.vmap(erfcx_tangent))(nested)
    assert tuple(got.shape) == (0, 2, 3)


def test_jvp_of_erfcx_matches_the_derivative() -> None:
    x = torch.tensor([-0.5, 0.25, 1.5, 12.0, 25.0], dtype=torch.float64)
    tangent = torch.tensor([0.1, -0.2, 0.3, -0.4, 0.5], dtype=torch.float64)
    _primal, jvp = torch.func.jvp(_RAW.erfcx, (x,), (tangent,), strict=True)
    y = torch_ops.erfcx(x)
    expect = torch_ops.erfcx_deriv(x, y) * tangent
    assert torch.allclose(jvp, expect, rtol=0.0, atol=0.0)


def test_jvp_when_the_input_already_requires_grad() -> None:
    x = torch.tensor([1.0, 2.0, 3.0], dtype=torch.float64, requires_grad=True)
    tangent = torch.tensor([0.5, -1.0, 2.0], dtype=torch.float64)
    primal, jvp = torch.func.jvp(_RAW.sum2, (x,), (tangent,), strict=True)
    assert primal.item() == 6.0
    assert jvp.item() == 1.5
    assert primal.requires_grad or primal.grad_fn is not None
    primal.backward()
    assert torch.equal(x.grad, torch.ones_like(x))
    # strict=False must not invent a zero tangent either.
    _primal, loose = torch.func.jvp(torch_ops.sum2, (x,), (tangent,), strict=False)
    assert loose.item() == 1.5


def test_nested_vmap_jvp_matches_mapping_the_rows() -> None:
    """Nested vmap must not transpose batch axes or drop a cancelled unit."""
    rows = torch.tensor(
        [
            [1.0e16, 1.0, -1.0e16],
            [2.0, 3.0, 4.0],
            [5.0, -1.0, 0.5],
        ],
        dtype=torch.float64,
    )
    shift = torch.tensor([0.0, 0.0, 1.0], dtype=torch.float64)
    batch = torch.stack((rows, rows + shift), dim=0)

    def along(row: torch.Tensor) -> torch.Tensor:
        _primal, tangent = torch.func.jvp(_RAW.repro_sum, (row,), (row,), strict=True)
        return tangent

    got = torch.vmap(torch.vmap(along))(batch)
    ref = torch.stack([torch.stack([_RAW.repro_sum(row) for row in plane]) for plane in batch])
    _equal(got, ref)
    assert got[0, 0].item() == 1.0

    moved = batch.movedim(0, 1)
    got = torch.vmap(torch.vmap(along, in_dims=0), in_dims=1)(moved)
    _equal(got, ref)

    cube = torch.stack((batch, batch + 0.25), dim=0)
    got = torch.vmap(torch.vmap(torch.vmap(along)))(cube)
    ref = torch.stack(
        [
            torch.stack([torch.stack([_RAW.repro_sum(row) for row in plane]) for plane in slab])
            for slab in cube
        ]
    )
    _equal(got, ref)


def test_nested_vmap_jvp_of_erfcx_and_the_residual() -> None:
    plane = torch.tensor(
        [[-0.5, 1.5, 12.0], [8.0, 10.0, 25.0]],
        dtype=torch.float64,
    )
    cube = torch.stack((plane, plane + 0.1), dim=0)

    def deriv_tangent(row: torch.Tensor) -> torch.Tensor:
        _primal, tangent = torch.func.jvp(
            _RAW.erfcx, (row,), (torch.ones_like(row),), strict=True
        )
        return tangent

    got = torch.vmap(torch.vmap(deriv_tangent))(cube)
    value = torch_ops.erfcx(cube)
    _equal(got, torch_ops.erfcx_deriv(cube, value))

    big = 1.0e16
    a = torch.zeros(2, 2, 1, 3, dtype=torch.float64)
    a[..., 0, 0] = big
    a[..., 0, 1] = 1.0
    a[..., 0, 2] = -big
    a[1, 1, 0, 1] = 3.0
    b = torch.ones(2, 2, 3, 1, dtype=torch.float64)
    c = torch.zeros(2, 2, 1, 1, dtype=torch.float64)
    da = a.clone()
    db = torch.zeros_like(b)
    dc = torch.zeros_like(c)

    def residual_tangent(left, right, bias, dl, dr, dbias):
        _primal, tangent = torch.func.jvp(
            _RAW.gemm_exact_residual,
            (left, right, bias),
            (dl, dr, dbias),
            strict=True,
        )
        return tangent

    got = torch.vmap(torch.vmap(residual_tangent))(a, b, c, da, db, dc)
    _equal(got, torch.tensor([[[[-1.0]], [[-1.0]]], [[[-1.0]], [[-3.0]]]], dtype=torch.float64))


def test_nested_jvp_refuses_a_zero_tangent() -> None:
    """The default strict=False jvp must not report 0 for a curved op."""
    x = torch.tensor([-0.25, 0.5, 1.25], dtype=torch.float64)
    tangent = torch.tensor([0.1, -0.2, 0.3], dtype=torch.float64)

    def value(z: torch.Tensor) -> torch.Tensor:
        return _RAW.erfcx(z).sum()

    def directional(z: torch.Tensor) -> torch.Tensor:
        _primal, inner = torch.func.jvp(value, (z,), (tangent,), strict=False)
        return inner

    with pytest.raises(RuntimeError, match="refuses"):
        torch.func.jvp(directional, (x,), (tangent,), strict=False)
    with pytest.raises(RuntimeError, match="refuses"):
        torch.func.jvp(directional, (x,), (tangent,), strict=True)


def _double_backward_hessian(fn, primal: torch.Tensor) -> torch.Tensor:
    leaf = primal.detach().clone().requires_grad_(True)
    (grad,) = torch.autograd.grad(fn(leaf), leaf, create_graph=True)
    rows = []
    flat = grad.reshape(-1)
    for index in range(flat.numel()):
        (row,) = torch.autograd.grad(flat[index], leaf, retain_graph=True)
        rows.append(row.reshape(-1))
    return torch.stack(rows)


_SECOND_ORDER_CASES = (
    (lambda u: _RAW.sum2(u) ** 2, lambda u: u.sum() ** 2),
    (lambda u: _RAW.dot2(u, u) ** 2, lambda u: (u @ u) ** 2),
    (lambda u: _RAW.log_sum_exp(u) ** 2, lambda u: torch.logsumexp(u, 0) ** 2),
    (lambda u: (_RAW.erfcx(u) ** 2).sum(), lambda u: (torch.special.erfcx(u) ** 2).sum()),
    (lambda u: _RAW.erfcx(u).sum(), lambda u: torch.special.erfcx(u).sum()),
    (lambda u: _RAW.log_sum_exp(u), lambda u: torch.logsumexp(u, 0)),
)


def test_nested_reverse_transforms_refuse_a_dropped_chain() -> None:
    """The op output carries one reverse level, so an outer jacrev would hold it fixed."""
    x = torch.tensor([0.3, -0.7, 1.1, 8.0, 10.0, 12.0], dtype=torch.float64)
    z = torch.tensor([1.0e-12, 0.2, 0.5, 1.2], dtype=torch.float64)
    cases = [(fn, x) for fn, _ref in _SECOND_ORDER_CASES]
    cases.append((lambda u: _RAW.lambert_w0(u).sum(), z))
    cases.append((_RAW.log_sum_exp, x))
    for fn, primal in cases:
        with pytest.raises(RuntimeError, match="refuses grad"):
            torch.func.jacrev(torch.func.jacrev(fn))(primal)
        with pytest.raises(RuntimeError, match="refuses grad"):
            torch.func.jacrev(torch.func.grad(fn))(primal)


def test_double_backward_matches_a_torch_hessian() -> None:
    """create_graph keeps the chain through the op output and its cotangent."""
    x = torch.tensor([0.3, -0.7, 1.1, 8.0, 10.0, 12.0], dtype=torch.float64)
    for fn, ref in _SECOND_ORDER_CASES:
        got = _double_backward_hessian(fn, x)
        expect = torch.func.hessian(ref)(x)
        assert torch.allclose(got, expect, rtol=1.0e-10, atol=0.0)
    z = torch.tensor([0.2, 0.5, 1.2], dtype=torch.float64)
    got = _double_backward_hessian(lambda u: _RAW.lambert_w0(u).sum(), z)
    w = torch_ops.lambert_w0(z)
    closed = -(w**2) * (w + 2.0) / (z**2 * (1.0 + w) ** 3)
    assert torch.allclose(torch.diagonal(got), closed, rtol=1.0e-10, atol=0.0)
    off = got - torch.diag(torch.diagonal(got))
    assert torch.count_nonzero(off).item() == 0


def test_reverse_transform_under_plain_autograd_refuses_a_dropped_chain() -> None:
    """An outer backward through ``grad(op)`` would hold the op output fixed."""
    x = torch.tensor([0.3, -0.7, 1.1, 8.0, 10.0, 12.0], dtype=torch.float64)
    z = torch.tensor([0.2, 0.5, 1.2], dtype=torch.float64)
    cases = [(fn, x) for fn, _ref in _SECOND_ORDER_CASES]
    cases.append((lambda u: _RAW.lambert_w0(u).sum(), z))
    for fn, primal in cases:
        leaf = primal.clone().requires_grad_(True)
        for transform in (torch.func.grad, torch.func.jacrev):
            with pytest.raises(RuntimeError, match="refuses torch.func reverse"):
                transform(fn)(leaf)
        with pytest.raises(RuntimeError, match="refuses torch.func reverse"):
            torch.func.vjp(fn, leaf)
        with torch.no_grad():
            first = torch.func.grad(fn)(leaf)
        _equal(first, torch.func.grad(fn)(primal))

    weights = torch.arange(1.0, 7.0, dtype=torch.float64)
    near = x[:3]

    def outer(u: torch.Tensor) -> torch.Tensor:
        (inner,) = torch.autograd.grad(_RAW.log_sum_exp(u), u, create_graph=True)
        return inner @ weights[:3]

    expect = torch.func.hessian(lambda u: torch.logsumexp(u, 0))(near) @ weights[:3]
    assert torch.allclose(torch.func.grad(outer)(near), expect, rtol=1.0e-10, atol=0.0)


def test_jvp_of_grad_is_the_hessian_vector_or_a_loud_error() -> None:
    """Forward-over-reverse must not report a silent zero for a curved op."""
    x = torch.tensor([-0.25, 0.5, 1.25], dtype=torch.float64)
    tangent = torch.tensor([0.1, -0.2, 0.3], dtype=torch.float64)

    def value(z: torch.Tensor) -> torch.Tensor:
        return _RAW.erfcx(z).sum()

    try:
        _grad, hvp = torch.func.jvp(torch.func.grad(value), (x,), (tangent,), strict=True)
    except RuntimeError as exc:
        message = str(exc)
        assert "silent zero" in message or "refuses" in message, message
        return

    # Finite-difference Hessian-vector product of erfcx's derivative.
    eps = 1.0e-6
    plus = torch.func.grad(value)(x + eps * tangent)
    minus = torch.func.grad(value)(x - eps * tangent)
    fd = (plus - minus) / (2.0 * eps)
    assert torch.allclose(hvp, fd, rtol=1.0e-4, atol=1.0e-5)
    assert hvp.abs().sum().item() > 0.0
