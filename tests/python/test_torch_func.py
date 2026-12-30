"""torch.func on the raw rgsafemath ops: vmap, grad, jacrev, jvp, jacfwd."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
from torch.utils._python_dispatch import TorchDispatchMode

from rgsafemath import torch_autograd, torch_ops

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

    huge = torch.finfo(torch.float64).max
    xs = torch.tensor(
        [[huge, huge], [2.0**-1022, 2.0**-1022]],
        dtype=torch.float64,
    )
    ys = torch.tensor(
        [[2.0, -2.0], [2.0**-53, 2.0**-53]],
        dtype=torch.float64,
    )
    got = torch.vmap(torch_ops.repro_dot)(xs, ys)
    ref = torch.stack([torch_ops.repro_dot(xs[i], ys[i]) for i in range(xs.shape[0])])
    _equal(got, ref)
    assert got[0].item() == 0.0
    assert got[1].item() != 0.0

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


def test_vmap_of_dot2_and_repro_dot_is_one_reduction() -> None:
    """The batch is one reduction. ``repro_dot`` keeps its full-exponent bits."""
    import ast
    import inspect

    rows = torch.randn(4, 8, dtype=torch.float64)
    partner = torch.randn(8, dtype=torch.float64)
    seen: list[str] = []

    class _Mode(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            del types
            seen.append(str(func))
            return func(*args, **(kwargs or {}))

    with _Mode():
        torch.vmap(torch_ops.dot2_op, in_dims=(0, None))(rows, partner)
    assert sum("dot2_dim" in name for name in seen) == 1
    assert not any("dot2" in name and "dot2_dim" not in name for name in seen)

    big = torch.tensor([torch.finfo(torch.float64).max] * 3, dtype=torch.float64)
    other = torch.tensor([2.0, -2.0, 1.0], dtype=torch.float64)
    batch = torch.stack((big, torch.tensor([1.0e16, 1.0, -1.0e16], dtype=torch.float64)))
    got = torch.vmap(torch_ops.repro_dot_op, in_dims=(0, None))(batch, other)
    ref = torch.stack([torch_ops.repro_dot_op(row, other) for row in batch])
    assert torch.equal(got, ref)
    assert got[0].item() == torch.finfo(torch.float64).max
    shared = other.detach().requires_grad_(True)
    torch.vmap(torch_ops.repro_dot_op, in_dims=(0, None))(batch, shared).sum().backward()
    assert torch.isfinite(shared.grad).all()

    copied: list[tuple[int, ...]] = []
    real_contiguous = torch.Tensor.contiguous

    def _spy(self, *args, **kwargs):
        if self.ndim == 2 and self.shape[0] > 1 and self.stride(0) == 0:
            copied.append(tuple(self.shape))
        return real_contiguous(self, *args, **kwargs)

    torch.Tensor.contiguous = _spy
    try:
        torch.vmap(torch_ops.repro_dot_op, in_dims=(0, None))(rows, partner)
    finally:
        torch.Tensor.contiguous = real_contiguous
    assert copied == []
    if torch_ops.stable_library_loaded():
        keys = torch._C._dispatch_dump("rgsafemath::repro_dot_rows")
        assert "CUDA:" in keys

    cuda_body = ast.parse(inspect.getsource(torch_ops._repro_dot_against_row))
    assert not any(isinstance(node, ast.For) for node in ast.walk(cuda_body))
    launch = ast.parse(inspect.getsource(torch_ops._launch_repro_dot_rows_strided))
    assert not any(isinstance(node, ast.For) for node in ast.walk(launch))
    assert "rgsafemath_cuda_repro_dot_rows_strided_f64" in inspect.getsource(
        torch_ops._launch_repro_dot_rows_strided
    )


def test_vmap_empty_batch_and_unbatched_partner() -> None:
    empty = torch.empty(0, 4, dtype=torch.float64)
    got = torch.vmap(torch_ops.sum2)(empty)
    assert tuple(got.shape) == (0,)
    partner = torch.tensor([1.0, 2.0, 3.0, 4.0], dtype=torch.float64)
    rows = torch.tensor([[1.0, 0.0, -1.0, 2.0], [1.0e16, 1.0, -1.0e16, 2.0]], dtype=torch.float64)
    got = torch.vmap(torch_ops.repro_dot, in_dims=(0, None))(rows, partner)
    ref = torch.stack([torch_ops.repro_dot(row, partner) for row in rows])
    _equal(got, ref)


def test_vmap_of_an_unbatched_partner_keeps_a_cancelled_unit() -> None:
    """The batch adjoint is ``sum2_dim``, not ``torch.sum``.

    ``[1e16, 1, -1e16]`` sums to 1. ``Tensor.expand`` adds that batch with
    ``torch.sum``, which returns 0. Below 10, the ``x`` partial of
    ``erfcx_deriv`` is ``2*y``. The forward of the repeat is a view.
    """
    rows = torch.tensor(
        [[1.0e16, 0.0, 0.0], [1.0, 0.0, 0.0], [-1.0e16, 0.0, 0.0]],
        dtype=torch.float64,
    )
    partner = torch.zeros(3, dtype=torch.float64)
    expect = torch.tensor([1.0, 0.0, 0.0], dtype=torch.float64)
    view = torch_ops._repeat_view(partner.unsqueeze(0), 0, 3)
    assert view.untyped_storage().data_ptr() == partner.untyped_storage().data_ptr()
    for fn in (torch_ops.dot2_op, torch_ops.repro_dot_op):

        def loss(vector, fn=fn):
            return torch.vmap(fn, in_dims=(0, None))(rows, vector).sum()

        _equal(torch.func.grad(loss)(partner), expect)

    def dots(vector):
        def one(row):
            return torch_ops.dot2_dim_op(row[None, :], vector[None, :], -1).sum()

        return torch.vmap(one)(rows).sum()

    _equal(torch.func.grad(dots)(partner), expect)

    values = torch.tensor([[1.0e16], [1.0], [-1.0e16]], dtype=torch.float64)

    def means(count):
        return torch.vmap(lambda row: torch_ops.mean2_by_op(row, count))(values).sum()

    assert torch.func.grad(means)(torch.tensor(1.0, dtype=torch.float64)).item() == -1.0

    def deriv(point):
        return torch.vmap(lambda row: torch_ops.erfcx_deriv_op(point, row))(values).sum()

    assert torch.func.grad(deriv)(torch.tensor([0.25], dtype=torch.float64)).item() == 2.0

    plates = values.reshape(3, 1, 1)
    matrix = torch.tensor([[1.0]], dtype=torch.float64)
    bias = torch.zeros(1, 1, dtype=torch.float64)

    def product(right):
        return torch.vmap(torch_ops.ozaki2_matmul_op, in_dims=(0, None))(plates, right).sum()

    _equal(torch.func.grad(product)(matrix), matrix)

    def residual(right):
        def one(left):
            return torch_ops.gemm_exact_residual_op(left, right, bias)

        return torch.vmap(one)(plates).sum()

    _equal(torch.func.grad(residual)(matrix), -matrix)

    def curved(vector):
        dots = torch.vmap(torch_ops.dot2_op, in_dims=(0, None))(rows, vector)
        total = torch_ops.sum2_op(dots)
        return total * total

    point = torch.tensor([1.0, 0.0, 0.0], dtype=torch.float64)
    _equal(torch.func.grad(curved)(point), torch.tensor([2.0, 0.0, 0.0], dtype=torch.float64))


def _ones_like(value: torch.Tensor) -> torch.Tensor:
    return torch.ones_like(value)


def _real_second(grad: torch.Tensor, leaf: torch.Tensor) -> torch.Tensor:
    """Second derivative through a real scalar built from ``grad``.

    A complex sum is not a valid implicit cotangent. A gradient that does not
    depend on ``leaf`` has no ``grad_fn``; that second derivative is zero.
    """
    reduced = grad.real.sum() + grad.imag.sum() if grad.is_complex() else grad.sum()
    if reduced.grad_fn is None and not reduced.requires_grad:
        return torch.zeros_like(leaf)
    (got,) = torch.autograd.grad(reduced, leaf)
    return got


def _per_row(fn, left: torch.Tensor, right: torch.Tensor, *, left_batched: bool, right_batched: bool):
    """Scalar ``fn`` on each batch row, including an unbatched partner."""
    if left_batched and right_batched:
        return torch.stack([fn(left[i], right[i]) for i in range(left.shape[0])])
    if left_batched:
        return torch.stack([fn(left[i], right) for i in range(left.shape[0])])
    return torch.stack([fn(left, right[i]) for i in range(right.shape[0])])


def _vmap_rows(fn, left, right, *, left_batched: bool, right_batched: bool):
    if left_batched and right_batched:
        return torch.vmap(fn)(left, right)
    if left_batched:
        return torch.vmap(fn, in_dims=(0, None))(left, right)
    return torch.vmap(fn, in_dims=(None, 0))(left, right)


def _row_grads(fn, left, right, *, left_batched: bool, right_batched: bool):
    """Gradient of one output row. A shared partner is that row's scalar gradient."""
    count = left.shape[0] if left_batched else right.shape[0]
    mapped_left = left.detach().requires_grad_(True)
    mapped_right = right.detach().requires_grad_(True)
    out = _vmap_rows(
        fn,
        mapped_left,
        mapped_right,
        left_batched=left_batched,
        right_batched=right_batched,
    )
    for index in range(count):
        cot = torch.zeros_like(out)
        cot[index] = 1
        got_left, got_right = torch.autograd.grad(
            out, (mapped_left, mapped_right), cot, retain_graph=True
        )
        scalar_left = (left[index] if left_batched else left).detach().requires_grad_(True)
        scalar_right = (right[index] if right_batched else right).detach().requires_grad_(True)
        scalar = fn(scalar_left, scalar_right)
        want_left, want_right = torch.autograd.grad(
            scalar, (scalar_left, scalar_right), _ones_like(scalar)
        )
        _equal(got_left[index] if left_batched else got_left, want_left)
        _equal(got_right[index] if right_batched else got_right, want_right)


def test_complex_vmap_matches_the_scalar_product_and_its_derivatives() -> None:
    """A complex batch is the scalar product, including a cancelled real part.

    ``[1e16+1e16j, 1] · [1+1j, 1]`` has real part 1. An unbatched partner is
    still an expand view, and the adjoint of that view is ``sum2_dim`` on
    each part. An empty batch stays an empty complex result.
    """
    cancelled = torch.tensor([1.0e16 + 1.0e16j, 1.0 + 0.0j], dtype=torch.complex128)
    other = torch.tensor([1.0 + 1.0j, 1.0 + 0.0j], dtype=torch.complex128)
    for fn in (torch_ops.dot2_op, torch_ops.repro_dot_op):
        for dtype in (torch.complex64, torch.complex128):
            left = torch.stack(
                (
                    cancelled.to(dtype),
                    torch.tensor([1.0 + 2.0j, 3.0 - 1.0j], dtype=dtype),
                    (-cancelled).to(dtype),
                )
            )
            right = torch.stack(
                (
                    other.to(dtype),
                    torch.tensor([2.0 - 1.0j, 0.5 + 3.0j], dtype=dtype),
                    torch.tensor([1.0 + 0.0j, 1.0 + 0.0j], dtype=dtype),
                )
            )
            for flags in ((True, True), (True, False), (False, True)):
                left_batched, right_batched = flags
                batch_left = left if left_batched else left[0]
                batch_right = right if right_batched else right[0]
                got = _vmap_rows(
                    fn,
                    batch_left,
                    batch_right,
                    left_batched=left_batched,
                    right_batched=right_batched,
                )
                ref = _per_row(
                    fn,
                    batch_left,
                    batch_right,
                    left_batched=left_batched,
                    right_batched=right_batched,
                )
                _equal(got, ref)
                assert got.dtype == torch.complex128
                _row_grads(
                    fn,
                    batch_left,
                    batch_right,
                    left_batched=left_batched,
                    right_batched=right_batched,
                )
                step = torch.tensor(0.25 + 0.5j, dtype=dtype)
                primal, tangent = torch.func.jvp(
                    lambda a, b, fn=fn, left_batched=left_batched, right_batched=right_batched: (
                        _vmap_rows(
                            fn,
                            a,
                            b,
                            left_batched=left_batched,
                            right_batched=right_batched,
                        )
                    ),
                    (batch_left, batch_right),
                    (torch.ones_like(batch_left), torch.ones_like(batch_right) * step),
                )
                ref_primal, ref_tangent = torch.func.jvp(
                    lambda a, b, fn=fn, left_batched=left_batched, right_batched=right_batched: (
                        _per_row(
                            fn,
                            a,
                            b,
                            left_batched=left_batched,
                            right_batched=right_batched,
                        )
                    ),
                    (batch_left, batch_right),
                    (torch.ones_like(batch_left), torch.ones_like(batch_right) * step),
                )
                _equal(primal, ref_primal)
                _equal(tangent, ref_tangent)

            wide = torch.complex128
            rows = torch.stack((cancelled, torch.ones(2), -cancelled)).to(wide)
            partner = other.to(wide)
            got = torch.vmap(fn, in_dims=(0, None))(rows, partner)
            _equal(got, torch.stack([fn(row, partner) for row in rows]))
            assert got[0].real.item() == 1.0
            assert got[0].imag.item() == 2.0e16

            rows_g = rows.detach().requires_grad_(True)
            partner_g = torch.zeros(2, dtype=wide, requires_grad=True)
            mapped = torch.vmap(fn, in_dims=(0, None))(rows_g, partner_g)
            _row_grad, partner_grad = torch.autograd.grad(
                mapped, (rows_g, partner_g), torch.ones_like(mapped)
            )
            # Conjugates of the real parts ``1e16``, ``1``, ``-1e16``. ``sum2_dim`` keeps the 1.
            assert partner_grad[0].real.item() == 1.0
            assert partner_grad[0].imag.item() == 0.0
            assert partner_grad[1].real.item() == 1.0
            assert partner_grad[1].imag.item() == 0.0

            repeated = torch.vmap(lambda row, fn=fn: fn(row, row))(rows)
            _equal(repeated, torch.stack([fn(row, row) for row in rows]))
            _equal(
                torch.vmap(fn)(rows.conj(), rows),
                torch.stack([fn(row.conj(), row) for row in rows]),
            )
            _equal(
                torch.vmap(fn)(-rows, rows),
                torch.stack([fn(-row, row) for row in rows]),
            )

            empty = torch.empty(0, 2, dtype=dtype)
            blank = torch.vmap(fn)(empty, empty)
            assert tuple(blank.shape) == (0,)
            assert blank.dtype == torch.complex128
            blank = torch.vmap(fn, in_dims=(0, None))(empty, torch.zeros(2, dtype=dtype))
            assert tuple(blank.shape) == (0,)
            assert blank.dtype == torch.complex128

        base = cancelled.detach().to(torch.complex128).requires_grad_(True)
        side = other.detach().to(torch.complex128)
        scalar_out = fn(base, side)
        (scalar_grad,) = torch.autograd.grad(
            scalar_out, base, _ones_like(scalar_out), create_graph=True
        )
        mapped = base.detach().requires_grad_(True)
        mapped_out = torch.vmap(fn)(mapped.unsqueeze(0), side.unsqueeze(0))
        (mapped_grad,) = torch.autograd.grad(
            mapped_out, mapped, _ones_like(mapped_out), create_graph=True
        )
        _equal(mapped_grad, scalar_grad)
        _equal(_real_second(scalar_grad, base), _real_second(mapped_grad, mapped))


def test_vmap_of_complex_dot2_keeps_the_scalar_product() -> None:
    """Complex ``dot2`` stays the scalar bilinear product under ``vmap``.

    ``dot2_dim`` rejects complex. Each packed half is one real product, and
    the real part of ``[1e16+1e16j, 1] · [1+1j, 1]`` stays 1. The unbatched
    partner's adjoint sums each part, so ``[1e16, 1, -1e16]`` contributes 1.
    """
    x = torch.tensor(
        [[1.0e16 + 1.0e16j, 1.0 + 0.0j], [2.0 - 3.0j, 0.5 + 4.0j]],
        dtype=torch.complex128,
    )
    y = torch.tensor(
        [[1.0 + 1.0j, 1.0 + 0.0j], [0.25 - 2.0j, 1.0 + 1.0j]],
        dtype=torch.complex128,
    )
    got = torch.vmap(torch_ops.dot2_op)(x, y)
    ref = torch.stack([torch_ops.dot2_op(row, col) for row, col in zip(x, y, strict=True)])
    _equal(got, ref)
    assert got[0].real.item() == 1.0
    got = torch.vmap(torch_ops.dot2_op)(x.conj(), y)
    ref = torch.stack([torch_ops.dot2_op(row.conj(), col) for row, col in zip(x, y, strict=True)])
    _equal(got, ref)
    left = x.detach().requires_grad_(True)
    right = y.detach().requires_grad_(True)
    torch.vmap(torch_ops.dot2_op)(left, right).backward(torch.ones(2, dtype=torch.complex128))
    left_ref = x.detach().requires_grad_(True)
    right_ref = y.detach().requires_grad_(True)
    torch.stack(
        [torch_ops.dot2_op(left_ref[i], right_ref[i]) for i in range(left_ref.shape[0])]
    ).backward(torch.ones(2, dtype=torch.complex128))
    _equal(left.grad, left_ref.grad)
    _equal(right.grad, right_ref.grad)
    narrow = x.to(torch.complex64)
    other = y.to(torch.complex64)
    got = torch.vmap(torch_ops.dot2_op)(narrow, other)
    ref = torch.stack(
        [torch_ops.dot2_op(row, col) for row, col in zip(narrow, other, strict=True)]
    )
    _equal(got, ref)

    seen: list[tuple[str, tuple[int, ...]]] = []

    class _Mode(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            del types
            shapes = tuple(tuple(arg.shape) for arg in args if isinstance(arg, torch.Tensor))
            seen.append((str(func), shapes[0] if shapes else ()))
            return func(*args, **(kwargs or {}))

    with _Mode():
        torch.vmap(torch_ops.dot2_op)(x, y)
    # Two packed halves, or one stacked call of twice the batch. The leading
    # size is the whole batch, not one row.
    dim_calls = [shape for name, shape in seen if "dot2_dim" in name]
    assert len(dim_calls) in (1, 2)
    assert all(shape[0] in (x.shape[0], 2 * x.shape[0]) for shape in dim_calls)
    assert not any("dot2" in name and "dot2_dim" not in name for name, _shape in seen)

    rows = torch.tensor(
        [
            [1.0e16 + 0.0j, 0.0j, 0.0j],
            [1.0 + 0.0j, 0.0j, 0.0j],
            [-1.0e16 + 0.0j, 0.0j, 0.0j],
        ],
        dtype=torch.complex128,
    )
    expect = torch.tensor([1.0 + 0.0j, 0.0j, 0.0j], dtype=torch.complex128)
    ones = torch.ones(3, dtype=torch.complex128)
    for fn in (torch_ops.dot2_op, torch_ops.repro_dot_op):
        partner = torch.zeros(3, dtype=torch.complex128, requires_grad=True)
        torch.vmap(fn, in_dims=(0, None))(rows, partner).backward(ones)
        _equal(partner.grad, expect)

    dx = torch.tensor(
        [[0.5 + 1.0j, -1.0 + 0.25j], [0.25 - 2.0j, 1.0 + 1.0j]],
        dtype=torch.complex128,
    )
    dy = torch.tensor(
        [[0.25 - 2.0j, 1.0 + 1.0j], [-1.0 + 0.5j, 0.5 - 0.25j]],
        dtype=torch.complex128,
    )

    def batched(a, b):
        return torch.vmap(torch_ops.dot2_op)(a, b)

    def mapped(a, b):
        return torch.stack([torch_ops.dot2_op(a[i], b[i]) for i in range(a.shape[0])])

    _primal, tangent = torch.func.jvp(batched, (x, y), (dx, dy), strict=True)
    _ref_primal, ref_tangent = torch.func.jvp(mapped, (x, y), (dx, dy), strict=True)
    _equal(_primal, _ref_primal)
    _equal(tangent, ref_tangent)
    empty = torch.empty(0, 4, dtype=torch.complex128)
    assert torch.vmap(torch_ops.dot2_op)(empty, empty).shape == (0,)
    assert torch.vmap(torch_ops.repro_dot_op)(empty, empty).shape == (0,)
    with pytest.raises(TypeError, match="matching dtypes"):
        torch.vmap(torch_ops.dot2_op)(x, narrow)


def test_complex_vmap_nested_under_grad_or_jvp() -> None:
    """vmap under grad or jvp still uses the batch rule's packed product."""
    rows = torch.tensor(
        [[1.0e16 + 1.0e16j, 1.0 + 0.0j], [1.0 + 0.0j, 1.0 + 0.0j], [-1.0e16 - 1.0e16j, 1.0 + 0.0j]],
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
    # The shared partner adds the three rows. ``sum2_dim`` keeps the cancelled 1.
    expect = torch.complex(
        torch_ops.sum2_dim_op(rows.real, 0, False),
        -torch_ops.sum2_dim_op(rows.imag, 0, False),
    )
    _equal(got, expect)
    _equal(got[0], torch.tensor(1.0 + 0.0j, dtype=torch.complex128))

    def value(vector):
        return batched(rows, vector).real.sum()

    _equal(torch.func.grad(value)(partner), expect)


def test_nested_forward_of_complex_vmap_dot_matches_the_scalar() -> None:
    """A second forward mode of complex ``vmap(dot2)`` is the scalar cross term.

    The row tangent is ``repro_dot``. An outer ``jvp`` has to see that
    product. A silent zero disagrees with the scalar op, including when
    the two directions differ and when one of them is zero.
    """
    rows = torch.tensor(
        [[1.0e16 + 1.0e16j, 1.0 + 0.0j], [1.0 + 0.0j, 1.0 + 0.0j], [-1.0e16 - 1.0e16j, 1.0 + 0.0j]],
        dtype=torch.complex128,
    )
    partner = torch.tensor([1.0 + 1.0j, 1.0 + 0.0j], dtype=torch.complex128)
    step_rows = torch.full_like(rows, 0.5 - 0.25j)
    step = torch.full_like(partner, 0.25 + 0.5j)
    other_rows = torch.full_like(rows, 0.0 + 1.0j)
    other = torch.full_like(partner, -0.5 + 0.0j)

    def batched(left, right):
        return torch.vmap(torch_ops.dot2_op, in_dims=(0, None))(left, right)

    def mapped(left, right):
        return torch.stack([torch_ops.dot2_op(row, right) for row in left])

    def check(row_tangent, partner_tangent, outer_rows, outer_partner) -> None:
        primal, tangent = torch.func.jvp(
            batched, (rows, partner), (row_tangent, partner_tangent)
        )
        ref_primal, ref_tangent = torch.func.jvp(
            mapped, (rows, partner), (row_tangent, partner_tangent)
        )
        _equal(primal, ref_primal)
        _equal(tangent, ref_tangent)

        def directional(fn):
            def first(left, right):
                return torch.func.jvp(fn, (left, right), (row_tangent, partner_tangent))[1]

            return torch.func.jvp(first, (rows, partner), (outer_rows, outer_partner))[1]

        _equal(directional(batched), directional(mapped))

    check(step_rows, step, step_rows, step)
    check(step_rows, step, other_rows, other)
    check(step_rows, torch.zeros_like(step), other_rows, torch.zeros_like(step))
    check(torch.zeros_like(step_rows), step, torch.zeros_like(step_rows), other)

    both = torch.tensor(
        [[1.0 + 2.0j, 3.0 - 1.0j], [0.5 + 0.0j, 1.0 + 1.0j]],
        dtype=torch.complex128,
    )
    right = torch.tensor(
        [[2.0 - 1.0j, 0.5 + 3.0j], [1.0 + 0.0j, -1.0 + 0.5j]],
        dtype=torch.complex128,
    )
    left_step = torch.tensor(
        [[0.25 + 0.0j, -0.5 + 0.25j], [0.5 - 0.25j, 0.0 + 0.5j]],
        dtype=torch.complex128,
    )
    right_step = torch.tensor(
        [[0.5 - 0.25j, 0.25 + 0.5j], [-0.25 + 0.0j, 0.5 + 0.25j]],
        dtype=torch.complex128,
    )

    def rows_batched(left, right):
        return torch.vmap(torch_ops.dot2_op)(left, right)

    def rows_mapped(left, right):
        return torch.stack([torch_ops.dot2_op(left[i], right[i]) for i in range(left.shape[0])])

    nested = torch.func.jvp(
        lambda left, right: torch.func.jvp(rows_batched, (left, right), (left_step, right_step))[1],
        (both, right),
        (left_step, right_step),
    )[1]
    nested_ref = torch.func.jvp(
        lambda left, right: torch.func.jvp(rows_mapped, (left, right), (left_step, right_step))[1],
        (both, right),
        (left_step, right_step),
    )[1]
    _equal(nested, nested_ref)

    generator = torch.Generator().manual_seed(1)
    random_rows = torch.randn(4, 5, dtype=torch.complex128, generator=generator)
    random_partner = torch.randn(5, dtype=torch.complex128, generator=generator)
    random_inner_rows = torch.randn(4, 5, dtype=torch.complex128, generator=generator)
    random_inner = torch.randn(5, dtype=torch.complex128, generator=generator)
    random_outer_rows = torch.randn(4, 5, dtype=torch.complex128, generator=generator)
    random_outer = torch.randn(5, dtype=torch.complex128, generator=generator)
    random_nested = torch.func.jvp(
        lambda left, right: torch.func.jvp(
            batched, (left, right), (random_inner_rows, random_inner)
        )[1],
        (random_rows, random_partner),
        (random_outer_rows, random_outer),
    )[1]
    random_ref = torch.func.jvp(
        lambda left, right: torch.func.jvp(
            mapped, (left, right), (random_inner_rows, random_inner)
        )[1],
        (random_rows, random_partner),
        (random_outer_rows, random_outer),
    )[1]
    _equal(random_nested, random_ref)


def test_empty_vmap_of_repro_dot_rows_drops_the_reduced_axis() -> None:
    """An empty rows batch is the reduced shape, and a mismatch is refused."""
    rows = torch.empty(0, 3, 4, dtype=torch.complex128)
    got = torch.vmap(torch_ops._repro_dot_rows_op)(rows, rows)
    assert tuple(got.shape) == (0, 3)
    assert got.dtype == torch.complex128
    partner = torch.zeros(3, 4, dtype=torch.complex128)
    got = torch.vmap(torch_ops._repro_dot_rows_op, in_dims=(0, None))(rows, partner)
    assert tuple(got.shape) == (0, 3)
    real = torch.empty(0, 3, 4, dtype=torch.float64)
    got = torch.vmap(torch_ops._repro_dot_rows_op)(real, real)
    assert tuple(got.shape) == (0, 3)
    assert got.dtype == torch.float64
    other = torch.empty(0, 2, 4, dtype=torch.complex128)
    with pytest.raises(ValueError, match="identical shapes"):
        torch.vmap(torch_ops._repro_dot_rows_op)(rows, other)
    tangent = torch.vmap(
        lambda left, right: torch.func.jvp(
            torch_ops._repro_dot_rows_op,
            (left, right),
            (torch.ones_like(left), torch.ones_like(right)),
        )[1]
    )(rows, rows)
    assert tuple(tangent.shape) == (0, 3)


def test_an_empty_repro_dot_rows_batch_drops_the_width() -> None:
    """A leading empty nested ``vmap`` used to return the unreduced shape.

    Each row is a scalar, so an empty batch of ``(rows, width)`` is ``(0, rows)``.
    A zero width is a zero per row. ``reshape(-1, 0)`` cannot express that.
    The batched rows op keeps that zero attached to an input that requires grad.
    """
    for dtype, out_dtype in (
        (torch.float64, torch.float64),
        (torch.complex128, torch.complex128),
    ):
        empty = torch.empty(0, 2, 4, dtype=dtype)
        got = torch.vmap(torch.vmap(torch_ops.repro_dot_op))(empty, empty)
        assert got.shape == (0, 2) and got.dtype == out_dtype
        width = torch.zeros(2, 3, 0, dtype=dtype)
        got = torch.vmap(torch.vmap(torch_ops.repro_dot_op))(width, width)
        _equal(got, torch.zeros(2, 3, dtype=out_dtype))
        for op in (torch_ops.repro_dot_op, torch_ops.dot2_op):
            nested = torch.vmap(torch.vmap(op))(width, width)
            _equal(nested, torch.zeros(2, 3, dtype=out_dtype))
            plane = torch.zeros(3, 0, dtype=dtype)
            once = torch.vmap(op)(plane, plane)
            ref = torch.stack([op(row, row) for row in plane])
            _equal(once, ref)
            leaf = width.detach().requires_grad_(True)
            attached = torch.vmap(torch.vmap(op))(leaf, leaf)
            assert attached.requires_grad
            loss = attached.real.sum() if attached.is_complex() else attached.sum()
            loss.backward()
            assert leaf.grad is not None and tuple(leaf.grad.shape) == tuple(width.shape)
    rows = torch.empty(0, 3, 4, dtype=torch.float64)
    got = torch.vmap(torch_ops._repro_dot_rows_op)(rows, rows)
    assert got.shape == (0, 3) and got.dtype == torch.float64
    full = torch.tensor([[1.0e16, 1.0, -1.0e16], [2.0, 3.0, 4.0]], dtype=torch.float64)
    batch = torch.stack((full, -full))
    got = torch.vmap(torch_ops._repro_dot_rows_op)(batch, batch)
    ref = torch.stack(
        [torch.stack([torch_ops.repro_dot_op(row, row) for row in slab]) for slab in batch]
    )
    _equal(got, ref)


def _mapped_planes(fn, left, right):
    return torch.stack(
        [
            torch.stack([fn(left[i, j], right[i, j]) for j in range(left.shape[1])])
            for i in range(left.shape[0])
        ]
    )


def test_nested_vmap_of_dot_and_repro_matches_the_scalar() -> None:
    """Nested vmap keeps every outer batch axis and matches the scalar op.

    A leading empty batch drops only the reduced axis. The first and second
    forward derivatives match the scalar op mapped over the same rows.
    """
    for dtype in (torch.float64, torch.complex128):
        cube = torch.randn(2, 3, 4, dtype=dtype)
        other = torch.randn(2, 3, 4, dtype=dtype)
        step = torch.randn(2, 3, 4, dtype=dtype)
        step_other = torch.randn(2, 3, 4, dtype=dtype)
        for fn in (torch_ops.dot2_op, torch_ops.repro_dot_op):
            got = torch.vmap(torch.vmap(fn))(cube, other)
            _equal(got, _mapped_planes(fn, cube, other))
            empty = torch.empty(0, 3, 4, dtype=dtype)
            blank = torch.vmap(torch.vmap(fn))(empty, empty)
            assert tuple(blank.shape) == (0, 3)
            assert blank.dtype == got.dtype
            middle = torch.empty(2, 0, 4, dtype=dtype)
            mid = torch.vmap(torch.vmap(fn))(middle, middle)
            assert tuple(mid.shape) == (2, 0)
            primal, tangent = torch.func.jvp(
                lambda left, right: torch.vmap(torch.vmap(fn))(left, right),
                (cube, other),
                (step, step_other),
            )
            ref_primal, ref_tangent = torch.func.jvp(
                lambda left, right: _mapped_planes(fn, left, right),
                (cube, other),
                (step, step_other),
            )
            _equal(primal, ref_primal)
            _equal(tangent, ref_tangent)

            def second(body, fn=fn):
                def first(left, right):
                    return torch.func.jvp(
                        lambda u, v: body(fn, u, v),
                        (left, right),
                        (step, step_other),
                    )[1]

                return torch.func.jvp(first, (cube, other), (step, step_other))[1]

            _equal(
                second(lambda fn, u, v: torch.vmap(torch.vmap(fn))(u, v)),
                second(_mapped_planes),
            )
            leaf = cube.detach().requires_grad_(True)
            side = other.detach().requires_grad_(True)
            mapped = torch.vmap(torch.vmap(fn))(leaf, side)
            (mapped.real.sum() if mapped.is_complex() else mapped.sum()).backward()
            ref_leaf = cube.detach().requires_grad_(True)
            ref_side = other.detach().requires_grad_(True)
            ref = _mapped_planes(fn, ref_leaf, ref_side)
            (ref.real.sum() if ref.is_complex() else ref.sum()).backward()
            _equal(leaf.grad, ref_leaf.grad)
            _equal(side.grad, ref_side.grad)

    rows = torch.randn(2, 3, 4, dtype=torch.complex128)
    partner = torch.randn(2, 4, dtype=torch.complex128)
    row_step = torch.randn(2, 3, 4, dtype=torch.complex128)
    partner_step = torch.randn(2, 4, dtype=torch.complex128)

    def nested_partner(left, right):
        return torch.vmap(lambda plane, vector: torch.vmap(torch_ops.dot2_op, in_dims=(0, None))(plane, vector))(
            left, right
        )

    def mapped_partner(left, right):
        return torch.stack(
            [
                torch.stack(
                    [torch_ops.dot2_op(left[i, j], right[i]) for j in range(left.shape[1])]
                )
                for i in range(left.shape[0])
            ]
        )

    primal, tangent = torch.func.jvp(
        nested_partner, (rows, partner), (row_step, partner_step)
    )
    ref_primal, ref_tangent = torch.func.jvp(
        mapped_partner, (rows, partner), (row_step, partner_step)
    )
    _equal(primal, ref_primal)
    _equal(tangent, ref_tangent)
    with pytest.raises(RuntimeError):
        torch.func.jacrev(torch_ops.dot2_op)(rows[0, 0], partner[0])


def _sum2_complex(rows: torch.Tensor) -> torch.Tensor:
    """``sum2`` of complex rows, one real reduction per part."""
    return torch.complex(
        torch_ops.sum2_dim_op(rows.real, 0, False),
        torch_ops.sum2_dim_op(rows.imag, 0, False),
    )


def test_nested_vmap_of_a_complex_dot_matches_the_scalar_product() -> None:
    """A second ``vmap`` used to raise: the row Function has no batch rule.

    The value, the cotangent, and the forward-mode tangent stay the batched
    product, including a cancelled unit. A leading empty batch is an empty
    stack of rows, not an ambiguous reshape.
    """
    rows = torch.tensor(
        [[1.0e16 + 1.0e16j, 1.0 + 0.0j, 0.0j], [0.5 - 2.0j, 4.0j, 1.0 + 1.0j]],
        dtype=torch.complex128,
    )
    cube = torch.stack((rows, rows.conj(), -rows))
    partner = torch.tensor([1.0 + 1.0j, 0.25 + 0.0j, -0.5 + 0.0j], dtype=torch.complex128)
    step = torch.zeros_like(cube)
    step[0, 0, 1] = 1
    step[1, 1, 0] = 0.5 + 0.25j
    step[2, 0, 2] = -1
    for op in (torch_ops.dot2_op, torch_ops.repro_dot_op):
        got = torch.vmap(torch.vmap(op))(cube, cube)
        ref = torch.stack([torch.stack([op(row, row) for row in slab]) for slab in cube])
        _equal(got, ref)
        assert got[0, 0].real.item() == 1.0

        def batched(c, p, op=op):
            return torch.vmap(lambda slab: torch.vmap(op, in_dims=(0, None))(slab, p))(c)

        def mapped(c, p, op=op):
            return torch.stack([torch.stack([op(row, p) for row in slab]) for slab in c])

        primal, tangent = torch.func.jvp(
            batched, (cube, partner), (step, torch.zeros_like(partner))
        )
        ref_primal, ref_tangent = torch.func.jvp(
            mapped, (cube, partner), (step, torch.zeros_like(partner))
        )
        _equal(primal, ref_primal)
        _equal(tangent, ref_tangent)

        grads = []
        for slab in cube:
            for row in slab:
                leaf = partner.detach().requires_grad_()
                grads.append(torch.autograd.grad(op(row, leaf).real, leaf)[0])
        leaf = partner.detach().requires_grad_()
        total = torch_ops.sum2_op(batched(cube, leaf).real.reshape(-1))
        _equal(torch.autograd.grad(total, leaf)[0], _sum2_complex(torch.stack(grads)))

    empty = torch.empty(0, 2, 4, dtype=torch.complex128)
    blank = torch.vmap(torch.vmap(torch_ops.dot2_op))(empty, empty)
    assert blank.shape == (0, 2) and blank.dtype == torch.complex128
    real_empty = torch.empty(0, 2, 4, dtype=torch.float64)
    blank = torch.vmap(torch.vmap(torch_ops.dot2_op))(real_empty, real_empty)
    assert blank.shape == (0, 2) and blank.dtype == torch.float64


def test_a_repeated_complex_row_is_packed_once(monkeypatch) -> None:
    """Pack one repeated complex row and keep the packed leading stride at 0.

    Conjugate and negative views, the cancelled unit, and an empty batch keep
    the scalar bits. Saved tensors stay the rows that entered the autograd
    Function. The unbatched forward is still an expand view.
    """
    real_rows = torch_ops._repro_dot_rows_f64
    real_dim = torch_ops.dot2_dim_op
    row_strides = []
    dim_strides = []

    def spy_rows(left, right):
        row_strides.append((int(left.stride(0)), int(right.stride(0))))
        return real_rows(left, right)

    def spy_dim(left, right, dim):
        dim_strides.append((int(left.stride(0)), int(right.stride(0))))
        return real_dim(left, right, dim)

    monkeypatch.setattr(torch_ops, "_repro_dot_rows_f64", spy_rows)
    monkeypatch.setattr(torch_ops, "dot2_dim_op", spy_dim)

    rows = torch.tensor(
        [[1.0e16 + 1.0e16j, 1.0 + 0.0j], [1.0 + 0.0j, 1.0 + 0.0j], [-1.0e16 - 1.0e16j, 1.0 + 0.0j]],
        dtype=torch.complex128,
    )
    partner = torch.tensor([1.0 + 1.0j, 1.0 + 0.0j], dtype=torch.complex128)
    got = torch.vmap(torch_ops.repro_dot_op, in_dims=(0, None))(rows, partner)
    ref = torch.stack([torch_ops.repro_dot_op(row, partner) for row in rows])
    _equal(got, ref)
    assert got[0].real.item() == 1.0
    assert row_strides and any(0 in pair for pair in row_strides)
    got = torch.vmap(torch_ops.dot2_op, in_dims=(0, None))(rows, partner)
    ref = torch.stack([torch_ops.dot2_op(row, partner) for row in rows])
    _equal(got, ref)
    assert dim_strides and any(0 in pair for pair in dim_strides)

    both = torch.vmap(torch_ops.repro_dot_op)(rows, rows)
    _equal(both, torch.stack([torch_ops.repro_dot_op(row, row) for row in rows]))
    for view_rows, view_partner in (
        (rows.conj(), partner),
        (rows, partner.conj()),
        (-rows, partner),
        (rows, -partner),
    ):
        for fn in (torch_ops.dot2_op, torch_ops.repro_dot_op):
            got = torch.vmap(fn, in_dims=(0, None))(view_rows, view_partner)
            ref = torch.stack([fn(row, view_partner) for row in view_rows])
            _equal(got, ref)

    empty = torch.empty(0, 2, dtype=torch.complex128)
    assert torch.vmap(torch_ops.dot2_op)(empty, empty).shape == (0,)
    assert torch.vmap(torch_ops.repro_dot_op)(empty, empty).shape == (0,)

    leaf = rows.detach().requires_grad_(True)
    side = partner.detach().requires_grad_(True)
    expanded = side.unsqueeze(0).expand(leaf.shape[0], -1)
    assert expanded.stride(0) == 0
    out = torch_ops._ComplexDot2Rows.apply(leaf, expanded)
    saved_left, saved_right = out.grad_fn.saved_tensors
    assert saved_left.untyped_storage().data_ptr() == leaf.untyped_storage().data_ptr()
    assert saved_right.stride(0) == 0
    assert saved_right.untyped_storage().data_ptr() == side.untyped_storage().data_ptr()

    repeats = []
    real_repeat = torch_ops._repeat_view

    def spy_repeat(tensor, dim, size):
        view = real_repeat(tensor, dim, size)
        repeats.append(view.stride(dim) == 0)
        return view

    monkeypatch.setattr(torch_ops, "_repeat_view", spy_repeat)
    with torch.no_grad():
        torch.vmap(torch_ops.dot2_op, in_dims=(0, None))(rows, partner)
        torch.vmap(torch_ops.repro_dot_op, in_dims=(0, None))(rows, partner)
    assert repeats and all(repeats)


def test_a_conj_repeated_row_keeps_packed_stride_zero(monkeypatch) -> None:
    """A conjugate view of one repeated row stays packed at leading stride 0.

    ``vmap`` with an unbatched partner repeats that view. Resolving conj on
    the whole expand copies every row, so the packed leading stride that
    reaches ``_repro_dot_rows_f64`` and ``dot2_dim`` is no longer 0. The
    value stays the scalar product. The same packing covers a neg view.
    """
    real_rows = torch_ops._repro_dot_rows_f64
    real_dim = torch_ops.dot2_dim_op
    seen_rows: list[tuple[int, int]] = []
    seen_dim: list[tuple[int, int]] = []

    def spy_rows(left, right):
        seen_rows.append((int(left.stride(0)), int(right.stride(0))))
        return real_rows(left, right)

    def spy_dim(left, right, dim):
        seen_dim.append((int(left.stride(0)), int(right.stride(0))))
        return real_dim(left, right, dim)

    monkeypatch.setattr(torch_ops, "_repro_dot_rows_f64", spy_rows)
    monkeypatch.setattr(torch_ops, "dot2_dim_op", spy_dim)

    row = torch.tensor([1.0e16 + 1.0e16j, 1.0 + 0.0j], dtype=torch.complex128)
    rows = torch.tensor(
        [
            [1.0 + 1.0j, 1.0 + 0.0j],
            [1.0 + 0.0j, 1.0 + 0.0j],
            [0.5 + 0.0j, -1.0 + 0.0j],
            [1.0 - 1.0j, 2.0 + 0.0j],
        ],
        dtype=torch.complex128,
    )
    # ``-row`` is a new tensor. ``_neg_view`` is the lazy form with the neg bit.
    for partner in (row.conj(), torch.ops.aten._neg_view(row)):
        assert partner.is_conj() or partner.is_neg()
        repeated = partner.unsqueeze(0).expand(rows.shape[0], -1)
        assert repeated.stride(0) == 0
        assert repeated.is_conj() == partner.is_conj() and repeated.is_neg() == partner.is_neg()
        assert torch_ops._packed_complex_matrix(repeated).stride(0) == 0
        real_partner, imag_partner = torch_ops._packed_complex_partners(repeated)
        assert real_partner.stride(0) == 0 and imag_partner.stride(0) == 0

        for fn, seen in (
            (torch_ops.repro_dot_op, seen_rows),
            (torch_ops.dot2_op, seen_dim),
        ):
            seen.clear()
            got = torch.vmap(fn, in_dims=(0, None))(rows, partner)
            ref = torch.stack([fn(rows[i], partner) for i in range(rows.shape[0])])
            _equal(got, ref)
            assert set(seen) == {(4, 0)}
            seen.clear()
            got = torch.vmap(fn, in_dims=(None, 0))(partner, rows)
            ref = torch.stack([fn(partner, rows[i]) for i in range(rows.shape[0])])
            _equal(got, ref)
            assert set(seen) == {(0, 4)}

        # The ``dot2_dim`` tangent flattens to this same view before the op.
        ref = torch.stack([torch_ops.repro_dot_op(one, partner) for one in rows])
        for pair, strides in (((rows, repeated), (4, 0)), ((repeated, rows), (0, 4))):
            seen_rows.clear()
            _equal(torch_autograd._repro_rows_along(*pair, -1), ref)
            assert set(seen_rows) == {strides}

    unit = torch.tensor([1.0e16 + 0.0j, 1.0 + 0.0j, -1.0e16 + 0.0j], dtype=torch.complex128)
    ones = torch.ones(4, 3, dtype=torch.complex128)
    for fn in (torch_ops.dot2_op, torch_ops.repro_dot_op):
        leaf = unit.detach().requires_grad_(True)
        other = unit.detach().requires_grad_(True)
        got = torch.vmap(fn, in_dims=(0, None))(ones, leaf.conj())
        ref = torch.stack([fn(ones[i], other.conj()) for i in range(ones.shape[0])])
        _equal(got, ref)
        got.sum().real.backward()
        ref.sum().real.backward()
        _equal(leaf.grad, other.grad)


def test_forward_tangent_of_an_unbatched_conj_row_keeps_stride_zero(monkeypatch) -> None:
    """``jvp`` of ``vmap`` repeats one unbatched conj or neg row at stride 0.

    ``unsqueeze`` of that dual used to abort, so the tangent never ran.
    ``(4, 0)`` is the repeated partner on the right. ``(0, 4)`` is it on
    the left. A zero tangent and a nonzero tangent both match the scalar
    op. A plain row stays on its repeat view. A 2-D repeated conj or neg
    matrix is resolved on its one row, so the packed leading stride stays
    0. A functorch batch is not that row.
    """
    real_rows = torch_ops._repro_dot_rows_f64
    real_repeat = torch_ops._repeat_view
    seen: list[tuple[int, int]] = []
    repeated_from: list[int] = []

    def spy(left, right):
        seen.append((int(left.stride(0)), int(right.stride(0))))
        return real_rows(left, right)

    def spy_repeat(tensor, dim, size):
        # A dual from ``jvp`` has no storage to read. The plain-row check is
        # the value path below, where the unsqueezed partner still shares it.
        try:
            repeated_from.append(tensor.data_ptr())
        except RuntimeError:
            pass
        return real_repeat(tensor, dim, size)

    monkeypatch.setattr(torch_ops, "_repro_dot_rows_f64", spy)
    monkeypatch.setattr(torch_ops, "_repeat_view", spy_repeat)
    row = torch.tensor([1.0e16 + 1.0j, 1.0 + 0.0j], dtype=torch.complex128)
    partner_step = torch.tensor([1.0e8 + 1.0j, -1.0 + 2.0j], dtype=torch.complex128)
    batch = torch.tensor(
        [
            [1.0 + 1.0j, 1.0 + 0.0j],
            [0.5 + 0.0j, -1.0 + 0.0j],
            [1.0 - 1.0j, 2.0 + 0.0j],
            [1.0 + 0.0j, 1.0 + 0.0j],
        ],
        dtype=torch.complex128,
    )
    step = torch.ones_like(batch)
    views = (row.conj(), torch.ops.aten._neg_view(row), row.detach())
    for view in views:
        for fn in (torch_ops.repro_dot_op, torch_ops.dot2_op):

            def batched(left, right, fn=fn):
                return torch.vmap(fn, in_dims=(0, None))(left, right)

            def mapped(left, right, fn=fn):
                return torch.stack([fn(left[i], right) for i in range(left.shape[0])])

            def batched_left(left, right, fn=fn):
                return torch.vmap(fn, in_dims=(None, 0))(left, right)

            def mapped_left(left, right, fn=fn):
                return torch.stack([fn(left, right[i]) for i in range(right.shape[0])])

            for partner_tangent in (torch.zeros_like(row), partner_step):
                seen.clear()
                _value, tangent = torch.func.jvp(
                    batched, (batch, view), (step, partner_tangent)
                )
                _ref, ref_tangent = torch.func.jvp(
                    mapped, (batch, view), (step, partner_tangent)
                )
                _equal(tangent, ref_tangent)
                # ``repro_dot`` keeps the partner on the right. ``dot2``'s
                # tangent also calls ``repro(y, tx)``, so that term carries
                # the same stride-0 partner on the left.
                if fn is torch_ops.repro_dot_op:
                    assert seen and set(seen) == {(4, 0)}, seen
                else:
                    assert seen and (4, 0) in seen and all(0 in pair for pair in seen), seen
                seen.clear()
                _value, tangent = torch.func.jvp(
                    batched_left, (view, batch), (partner_tangent, step)
                )
                _ref, ref_tangent = torch.func.jvp(
                    mapped_left, (view, batch), (partner_tangent, step)
                )
                _equal(tangent, ref_tangent)
                if fn is torch_ops.repro_dot_op:
                    assert seen and set(seen) == {(0, 4)}, seen
                else:
                    assert seen and (0, 4) in seen and all(0 in pair for pair in seen), seen

    repeated_from.clear()
    with torch.no_grad():
        torch.vmap(torch_ops.dot2_op, in_dims=(0, None))(batch, row)
        torch.vmap(torch_ops.repro_dot_op, in_dims=(0, None))(batch, row)
    assert row.data_ptr() in repeated_from

    flags: list[bool] = []

    def under_vmap(tensor):
        flags.append(torch_ops._one_repeated_complex_row(tensor) is None)
        return tensor.reshape(-1)[:1]

    repeated_batch = row.reshape(1, 1, -1).expand(3, 4, -1).conj()
    torch.vmap(under_vmap)(repeated_batch)
    assert flags and all(flags)

    matrix = batch
    for partner in (row.conj(), torch.ops.aten._neg_view(row)):
        repeated = partner.unsqueeze(0).expand(matrix.shape[0], -1)
        assert repeated.stride(0) == 0
        planes = matrix.reshape(1, matrix.shape[0], -1).expand(2, -1, -1).contiguous()

        def rows_right(left, right):
            return torch.vmap(torch_ops._repro_dot_rows_op, in_dims=(0, None))(left, right)

        def rows_left(left, right):
            return torch.vmap(torch_ops._repro_dot_rows_op, in_dims=(None, 0))(left, right)

        seen.clear()
        got = rows_right(planes, repeated)
        right_seen = list(seen)
        ref = torch.stack(
            [torch_ops._repro_dot_rows_op(planes[i], repeated) for i in range(planes.shape[0])]
        )
        _equal(got, ref)
        assert right_seen and all(pair[1] == 0 for pair in right_seen), right_seen
        seen.clear()
        got = rows_left(repeated, planes)
        left_seen = list(seen)
        ref = torch.stack(
            [torch_ops._repro_dot_rows_op(repeated, planes[i]) for i in range(planes.shape[0])]
        )
        _equal(got, ref)
        assert left_seen and all(pair[0] == 0 for pair in left_seen), left_seen

        def tangent_right(left):
            return rows_right(left, repeated)

        seen.clear()
        _value, tangent = torch.func.jvp(tangent_right, (planes,), (torch.ones_like(planes),))
        tangent_seen = list(seen)
        _ref, ref_tangent = torch.func.jvp(
            lambda left: torch.stack(
                [torch_ops._repro_dot_rows_op(left[i], repeated) for i in range(left.shape[0])]
            ),
            (planes,),
            (torch.ones_like(planes),),
        )
        _equal(tangent, ref_tangent)
        assert tangent_seen and all(pair[1] == 0 for pair in tangent_seen), tangent_seen

    monkeypatch.setattr(torch_ops, "_repro_dot_rows_f64", real_rows)
    monkeypatch.setattr(torch_ops, "_repeat_view", real_repeat)

    slabs = torch.stack((batch, batch.conj()))
    vectors = torch.stack((row, row))
    vector_step = torch.tensor(
        [[1.0e8 + 1.0j, -1.0 + 2.0j], [0.25 - 0.5j, 3.0 + 0.0j]],
        dtype=torch.complex128,
    )

    def nested(left, right):
        return torch.vmap(
            lambda plane, vector: torch.vmap(torch_ops.dot2_op, in_dims=(0, None))(plane, vector)
        )(left, right)

    def nested_repro(left, right):
        return torch.vmap(
            lambda plane, vector: torch.vmap(torch_ops.repro_dot_op, in_dims=(0, None))(
                plane, vector
            )
        )(left, right)

    def nested_map(left, right, fn):
        # Indexing a conj dual aborts in PyTorch. The resolved partner is the
        # same value, and its tangent keeps the conjugate.
        resolved = torch.resolve_neg(torch.resolve_conj(right))
        return torch.stack(
            [
                torch.stack([fn(left[i, j], resolved[i]) for j in range(left.shape[1])])
                for i in range(left.shape[0])
            ]
        )

    for partner in (vectors.conj(), torch.ops.aten._neg_view(vectors)):
        for fn, body in (
            (torch_ops.dot2_op, nested),
            (torch_ops.repro_dot_op, nested_repro),
        ):
            for partner_tangent in (torch.zeros_like(vectors), vector_step):
                _value, tangent = torch.func.jvp(
                    body, (slabs, partner), (torch.ones_like(slabs), partner_tangent)
                )
                _ref, ref_tangent = torch.func.jvp(
                    lambda left, right, fn=fn: nested_map(left, right, fn),
                    (slabs, partner),
                    (torch.ones_like(slabs), partner_tangent),
                )
                _equal(tangent, ref_tangent)


def _resolved(tensor: torch.Tensor) -> torch.Tensor:
    return torch.resolve_neg(torch.resolve_conj(tensor))


def test_forward_tangent_of_an_axis1_conj_batch_matches_resolved() -> None:
    """``jvp`` of ``vmap`` moves a conj or neg axis-1 partner after resolving it.

    ``movedim`` of that dual aborts, so ``in_dims`` ``(0, 1)`` and ``(1, 0)``
    never ran. The value and the tangent match the same call on resolved
    inputs, for a zero partner tangent and a nonzero one. A plain partner
    stays on the ``movedim`` view. A leading batch axis is not moved.
    """
    rows = torch.tensor(
        [[1.0 + 1.0j, 1.0], [0.5, -1.0], [1.0 - 1.0j, 2.0], [1.0, 1.0]],
        dtype=torch.complex128,
    )
    plain = rows.T.contiguous()
    moved = torch_ops._align_batch(plain, 1, plain.shape[1])
    assert moved.data_ptr() == plain.data_ptr()
    assert torch_ops._align_batch(plain, 0, plain.shape[0]) is plain
    conj = plain.conj()
    assert torch_ops._align_batch(conj, 0, conj.shape[0]) is conj
    partners = (plain.conj(), torch.ops.aten._neg_view(plain), plain)
    for partner in partners:
        for fn in (torch_ops.dot2_op, torch_ops.repro_dot_op):
            for dims in ((0, 1), (1, 0)):
                left = rows if dims[0] == 0 else partner
                right = partner if dims[0] == 0 else rows

                def batched(left, right, fn=fn, dims=dims):
                    return torch.vmap(fn, in_dims=dims)(left, right)

                for scale in (1.0, 0.0):
                    tangents = (
                        torch.ones_like(left) * scale,
                        torch.ones_like(right) * scale,
                    )
                    value, tangent = torch.func.jvp(batched, (left, right), tangents)
                    ref_value, ref_tangent = torch.func.jvp(
                        batched,
                        (_resolved(left), _resolved(right)),
                        tangents,
                    )
                    _equal(value, ref_value)
                    _equal(tangent, ref_tangent)


def test_forward_tangent_of_an_unbatched_real_neg_partner_matches_resolved() -> None:
    """``jvp`` under ``vmap`` resolves an unbatched real ``aten._neg_view`` partner.

    ``erfcx_deriv``, ``mean2_by``, ``ozaki2_matmul``, ``gemm_exact_residual``,
    and ``dot2_dim`` used to ``unsqueeze`` or ``movedim`` that dual themselves.
    The value and the tangent match the same call on resolved inputs, for a
    zero partner tangent and a nonzero one. A plain partner is included.
    """
    neg = torch.ops.aten._neg_view
    vector = torch.tensor([0.5, 2.0], dtype=torch.float64)
    partner = neg(vector)
    batch = torch.ones(4, 2, dtype=torch.float64)
    count = torch.ones(4, dtype=torch.float64)
    eye = torch.eye(2, dtype=torch.float64)
    slabs = torch.ones(4, 2, 2, dtype=torch.float64)
    wide = torch.ones(4, 3, 2, dtype=torch.float64)
    wide_vector = torch.ones(3, 2, dtype=torch.float64)
    cases = (
        (torch_ops.erfcx_deriv_op, (batch, partner), (0, None)),
        (torch_ops.erfcx_deriv_op, (batch, vector), (0, None)),
        (torch_ops.mean2_by_op, (partner, count), (None, 0)),
        (torch_ops.mean2_by_op, (vector, count), (None, 0)),
        (torch_ops.ozaki2_matmul_op, (slabs, neg(eye)), (0, None)),
        (torch_ops.ozaki2_matmul_op, (slabs, eye), (0, None)),
        (torch_ops.gemm_exact_residual_op, (slabs, neg(eye), slabs), (0, None, 0)),
        (torch_ops.gemm_exact_residual_op, (slabs, eye, slabs), (0, None, 0)),
        (lambda x, y: torch_ops.dot2_dim_op(x, y, -1), (wide, neg(wide_vector)), (0, None)),
        (lambda x, y: torch_ops.dot2_dim_op(x, y, -1), (wide, wide_vector), (0, None)),
    )
    for op, args, dims in cases:

        def batched(*tensors, op=op, dims=dims):
            return torch.vmap(op, in_dims=dims)(*tensors)

        for scale in (1.0, 0.0):
            tangents = tuple(torch.ones_like(tensor) * scale for tensor in args)
            value, tangent = torch.func.jvp(batched, args, tangents)
            resolved = tuple(_resolved(tensor) for tensor in args)
            ref_value, ref_tangent = torch.func.jvp(batched, resolved, tangents)
            _equal(value, ref_value)
            _equal(tangent, ref_tangent)


def test_nonleading_repeated_conj_row_keeps_a_zero_stride() -> None:
    """Resolving a repeated complex row before a later batch axis keeps stride 0.

    ``resolve_conj`` of the whole expand copies every row. The align resolves
    that one row and expands it again. A rank-3 expand keeps a zero stride
    too. A leading batch axis is still the same tensor.
    """
    row = torch.tensor([1.0e16 + 1.0j, 1.0 + 0.0j], dtype=torch.complex128)
    for maker in (torch.conj, torch.ops.aten._neg_view):
        repeated = maker(row).unsqueeze(0).expand(4, -1)
        assert repeated.stride(0) == 0
        aligned = torch_ops._align_batch(repeated, 1, repeated.shape[1])
        assert aligned.stride(1) == 0, aligned.stride()
        assert not torch.is_conj(aligned) and not torch.is_neg(aligned)
        _equal(aligned, _resolved(repeated).movedim(1, 0))
    wide = row.conj().reshape(1, 1, -1).expand(2, 4, -1)
    assert wide.stride(0) == 0 and wide.stride(1) == 0
    aligned = torch_ops._align_batch(wide, 1, wide.shape[1])
    assert 0 in aligned.stride(), aligned.stride()
    _equal(aligned, _resolved(wide).movedim(1, 0))
    assert torch_ops._align_batch(wide, 0, wide.shape[0]) is wide


def test_unary_reduction_vmap_resolves_conj_without_moving_axis_zero() -> None:
    """``jvp`` of a reduction vmap resolves conj and neg before it indexes.

    ``sum2``, ``mean2``, ``repro_sum``, and ``log_sum_exp`` used to
    ``movedim`` that dual, including when the batch axis was already 0.
    A leading axis stays unmoved. The value and the tangent match the
    resolved inputs, and a plain partner is included.
    """
    neg = torch.ops.aten._neg_view
    real = torch.tensor(
        [[0.5, 2.0, -1.0], [1.0, 0.25, 4.0]],
        dtype=torch.float64,
    )
    comp = torch.tensor(
        [[0.5 + 0.25j, -1.0 + 0.5j], [0.25 - 0.5j, 2.0 + 0.0j]],
        dtype=torch.complex128,
    )
    conj = comp.conj()
    assert torch_ops._align_batch(real, 0, real.shape[0]) is real
    assert torch_ops._align_batch(conj, 0, conj.shape[0]) is conj
    real_ops = (
        torch_ops.sum2_op,
        torch_ops.mean2_op,
        torch_ops.repro_sum_op,
        torch_ops.log_sum_exp_op,
    )
    complex_ops = (torch_ops.sum2_op, torch_ops.repro_sum_op)
    samples = [(op, tensor, axis) for op in real_ops for tensor in (neg(real), real) for axis in (0, 1)]
    samples += [
        (op, tensor, axis)
        for op in complex_ops
        for tensor in (comp.conj(), neg(comp), comp)
        for axis in (0, 1)
    ]
    for op, tensor, axis in samples:

        def batched(value, op=op, axis=axis):
            return torch.vmap(op, in_dims=axis)(value)

        for scale in (1.0, 0.0):
            tangent = torch.ones_like(tensor) * scale
            value, got = torch.func.jvp(batched, (tensor,), (tangent,))
            ref_value, ref = torch.func.jvp(batched, (_resolved(tensor),), (tangent,))
            _equal(value, ref_value)
            _equal(got, ref)


def test_forward_tangent_of_a_batched_conj_or_neg_input_matches_resolved(monkeypatch) -> None:
    """A rule that moves, selects, or reshapes a conj or neg batch resolves it.

    The unary reductions moved the batch axis and then selected one element.
    ``mean2_by``, ``ozaki2_matmul``, and ``gemm_exact_residual`` select, and a
    matrix element of ``dot2``, ``repro_dot``, or ``repro_dot_rows`` is
    reshaped. Each of those is a view, so a batch on axis 0 aborted as well.
    The value and the tangent match resolved inputs, also under nested ``vmap``.
    A plain input is the control. A batched count is still 0-dimensional for
    each element, and an empty batch is an empty result.
    """
    real, cplx = torch.float64, torch.complex128
    neg = torch.ops.aten._neg_view
    count_ndims: set[int] = set()
    mean2_by = torch_ops.mean2_by_op

    def spy_mean2_by(x, count):
        count_ndims.add(count.ndim)
        return mean2_by(x, count)

    monkeypatch.setattr(torch_ops, "mean2_by_op", spy_mean2_by)
    vector, matrix, square = (3,), (2, 3), (2, 2)
    cases = (
        (torch_ops.sum2_op, (vector,), (real, cplx)),
        (torch_ops.repro_sum_op, (vector,), (real, cplx)),
        (torch_ops.mean2_op, (vector,), (real,)),
        (torch_ops.log_sum_exp_op, (vector,), (real,)),
        (torch_ops.dot2_op, (matrix, matrix), (real, cplx)),
        (torch_ops.repro_dot_op, (matrix, matrix), (real, cplx)),
        (torch_ops._repro_dot_rows_op, (matrix, matrix), (real, cplx)),
        (lambda x, y: torch_ops.dot2_dim_op(x, y, -1), (matrix, matrix), (real,)),
        (torch_ops.erfcx_deriv_op, (vector, vector), (real,)),
        (mean2_by, (vector, ()), (real,)),
        (torch_ops.ozaki2_matmul_op, (square, square), (real,)),
        (torch_ops.gemm_exact_residual_op, (square, square, square), (real,)),
    )
    generator = torch.Generator().manual_seed(28)

    def sample(shape, dtype):
        return torch.rand(shape, dtype=dtype, generator=generator) + 0.5

    for op, shapes, dtypes in cases:
        for dtype in dtypes:
            views = (torch.conj, neg) if dtype == cplx else (neg,)
            for view in (*views, lambda tensor: tensor):
                for axis in (0, 1):
                    if axis == 1 and () in shapes:
                        dims = tuple(0 if shape == () else 1 for shape in shapes)
                    else:
                        dims = (axis,) * len(shapes)
                    batched = torch.vmap(op, in_dims=dims)
                    full = [
                        (*shape[:dim], 4, *shape[dim:])
                        for shape, dim in zip(shapes, dims, strict=True)
                    ]
                    for outer, fn in (((), batched), ((2,), torch.vmap(batched))):
                        # A count must stay positive, so the neg view is of -x.
                        sign = -1.0 if view is neg else 1.0
                        args = tuple(
                            view(sample((*outer, *shape), dtype) * sign) for shape in full
                        )
                        tangents = tuple(sample(arg.shape, dtype) for arg in args)
                        plain = tuple(_resolved(arg) for arg in args)
                        got = torch.func.jvp(fn, args, tangents)
                        ref = torch.func.jvp(fn, plain, tangents)
                        _equal(got[0], ref[0])
                        _equal(got[1], ref[1])

                    empty = tuple(
                        view(torch.zeros((*shape[:dim], 0, *shape[dim:]), dtype=dtype))
                        for shape, dim in zip(shapes, dims, strict=True)
                    )
                    out = batched(*empty)
                    assert out.shape[0] == 0 and out.shape[1:] == ref[0].shape[2:]
    assert count_ndims == {0}


def test_a_repeated_conj_matrix_keeps_its_stride_and_every_row_gradient(monkeypatch) -> None:
    """A repeated conj or neg partner is packed once, and each row has a gradient.

    The one-row resolve selected row 0, so the backward put the cotangent of
    every row there. The batch axis is 0 or 1, and a nested ``vmap`` hides the
    outer one. A plain partner is the control.
    """
    real_rows = torch_ops._repro_dot_rows_f64
    seen: list[int] = []

    def spy(left, right):
        seen.append(int(right.stride(0)))
        return real_rows(left, right)

    monkeypatch.setattr(torch_ops, "_repro_dot_rows_f64", spy)
    row = torch.tensor([1.5 + 1.0j, -2.0 + 0.5j, 0.25 - 3.0j], dtype=torch.complex128)
    step = torch.tensor([0.5 - 1.0j, 1.0 + 2.0j, -1.0 + 0.0j], dtype=torch.complex128)
    rows = torch.arange(1.0, 25.0, dtype=torch.float64).reshape(4, 3, 2)
    rows = torch.view_as_complex(rows)
    planes = torch.stack((rows, rows.conj() * 2))
    repro = torch_ops.repro_dot_op
    layouts = (
        (torch.vmap(repro), rows, lambda one: one.expand(4, -1)),
        (torch.vmap(repro, in_dims=(0, 1)), rows, lambda one: one.unsqueeze(1).expand(-1, 4)),
        (
            torch.vmap(torch.vmap(repro, in_dims=(0, 1))),
            planes,
            lambda one: one.reshape(1, -1, 1).expand(2, -1, 4),
        ),
        (
            torch.vmap(torch_ops._repro_dot_rows_op, in_dims=(0, None)),
            planes,
            lambda one: one.expand(4, -1),
        ),
    )
    for view in (torch.conj, torch.ops.aten._neg_view, lambda tensor: tensor):
        for batched, left, repeat in layouts:
            partner, tangent = repeat(view(row)), repeat(view(step))
            dense = _resolved(partner).clone()

            def value(right, batched=batched, left=left):
                return batched(left, right)

            seen.clear()
            got = torch.func.jvp(value, (partner,), (tangent,))
            assert seen and set(seen) == {0}, seen
            ref = torch.func.jvp(value, (dense,), (_resolved(tangent).clone(),))
            _equal(got[0], ref[0])
            _equal(got[1], ref[1])

            weights = torch.arange(1.0, got[0].numel() + 1.0, dtype=torch.float64)
            weights = weights.reshape(got[0].shape).to(torch.complex128)
            (grad,) = torch.func.vjp(value, partner)[1](weights)
            (ref_grad,) = torch.func.vjp(value, dense)[1](weights)
            _equal(_resolved(grad), _resolved(ref_grad))
            leaf = partner.detach().requires_grad_(True)
            value(leaf).backward(weights)
            _equal(_resolved(leaf.grad), _resolved(ref_grad))


def test_dot2_dim_tangent_keeps_repeated_conj_stride(monkeypatch) -> None:
    """The tangent keeps one repeated conj or neg row at packed stride 0.

    ``_repro_rows_along`` flattens, then resolves that one row. ``(4, 0)`` is
    the repeated partner on the right and ``(0, 4)`` is the partner on the
    left. A plain repeated row stays on its repeat view. A functorch batch is
    not one repeated row, even when the visible leading stride is 0. A rank-3
    conj or neg row stays a view through ``flatten(0, -2)``.
    The unbatched ``jvp`` of ``vmap`` is the test above this one.
    """
    real_rows = torch_ops._repro_dot_rows_f64
    seen: list[tuple[int, int]] = []

    def spy(left, right):
        seen.append((int(left.stride(0)), int(right.stride(0))))
        return real_rows(left, right)

    monkeypatch.setattr(torch_ops, "_repro_dot_rows_f64", spy)
    row = torch.tensor([1.0e16 + 1.0j, 1.0 + 0.0j], dtype=torch.complex128)
    batch = torch.tensor(
        [
            [1.0 + 1.0j, 1.0 + 0.0j],
            [0.5 + 0.0j, -1.0 + 0.0j],
            [1.0 - 1.0j, 2.0 + 0.0j],
            [1.0 + 0.0j, 1.0 + 0.0j],
        ],
        dtype=torch.complex128,
    )
    step = torch.ones_like(batch)
    plain = row.detach()
    for view in (row.conj(), torch.ops.aten._neg_view(row), plain):
        partner = view.unsqueeze(0).expand(batch.shape[0], -1)
        assert partner.stride(0) == 0
        if view is plain:
            assert torch_ops._conj_row_resolved(partner).data_ptr() == partner.data_ptr()
        seen.clear()
        got = torch_autograd._repro_rows_along(step, partner, -1)
        ref = torch.stack([torch_ops.repro_dot_op(step[i], view) for i in range(batch.shape[0])])
        _equal(got, ref)
        assert seen == [(4, 0), (4, 0)], seen
        seen.clear()
        got = torch_autograd._repro_rows_along(partner, step, -1)
        ref = torch.stack([torch_ops.repro_dot_op(view, step[i]) for i in range(batch.shape[0])])
        _equal(got, ref)
        assert seen == [(0, 4), (0, 4)], seen

    stride_flags: list[bool] = []

    def stride_zero_batch(slab):
        repeated = (
            torch._C._functorch.is_batchedtensor(slab)
            and slab.is_conj()
            and slab.stride(0) == 0
            and torch_ops._one_repeated_complex_row(slab) is None
        )
        stride_flags.append(repeated)
        return slab.reshape(-1)[:1]

    wide_batch = row.conj().reshape(1, 1, -1).expand(3, batch.shape[0], -1)
    torch.vmap(stride_zero_batch)(wide_batch)
    assert stride_flags and all(stride_flags)

    conj = row.conj().unsqueeze(0).expand(batch.shape[0], -1)
    neg = torch.ops.aten._neg_view(row).unsqueeze(0).expand(batch.shape[0], -1)
    flat_conj = conj.flatten(0, -2)
    assert flat_conj.is_conj() and flat_conj.stride(0) == 0
    assert flat_conj.data_ptr() == conj.data_ptr()
    flat_neg = neg.flatten(0, -2)
    assert torch.is_neg(flat_neg) and flat_neg.stride(0) == 0
    assert flat_neg.data_ptr() == neg.data_ptr()
    for bit, maker in (
        ("conj", lambda tensor: tensor.conj()),
        ("neg", lambda tensor: torch.ops.aten._neg_view(tensor)),
    ):
        wide = maker(row).reshape(1, 1, -1).expand(2, batch.shape[0], -1)
        other = batch.reshape(1, batch.shape[0], -1).expand(2, batch.shape[0], -1)
        assert wide.stride(0) == 0 and wide.stride(1) == 0
        flat = wide.flatten(0, -2)
        assert flat.stride(0) == 0 and flat.data_ptr() == wide.data_ptr(), bit
        if bit == "conj":
            assert wide.is_conj() and flat.is_conj()
        else:
            assert torch.is_neg(wide) and torch.is_neg(flat)
        seen.clear()
        torch_autograd._repro_rows_along(wide, other, -1)
        assert seen and all(pair[0] == 0 for pair in seen), (bit, seen)
        seen.clear()
        torch_autograd._repro_rows_along(other, wide, -1)
        assert seen and all(pair[1] == 0 for pair in seen), (bit, seen)


def test_compiled_complex_vmap_matches_the_scalar_product() -> None:
    """Compile complex ``vmap(dot2)`` with and without an unbatched partner."""
    rows = torch.tensor(
        [
            [1.0e16 + 0.0j, 0.0j, 0.0j],
            [1.0 + 0.0j, 0.0j, 0.0j],
            [-1.0e16 + 0.0j, 0.0j, 0.0j],
        ],
        dtype=torch.complex128,
    )
    def batched(left, right):
        return torch.vmap(torch_ops.dot2_op)(left, right)

    def unbatched(left, right):
        return torch.vmap(torch_ops.dot2_op, in_dims=(0, None))(left, right)

    compiled_both = torch.compile(batched, fullgraph=True, backend="aot_eager")
    _equal(compiled_both(rows, rows), batched(rows, rows))
    compiled_one = torch.compile(unbatched, fullgraph=True, backend="aot_eager")
    partner = torch.zeros(3, dtype=torch.complex128)
    _equal(compiled_one(rows, partner), unbatched(rows, partner))
    leaf = partner.detach().requires_grad_(True)
    compiled_one(rows, leaf).real.sum().backward()
    assert leaf.grad is not None
    _equal(leaf.grad, torch.tensor([1.0 + 0.0j, 0.0j, 0.0j], dtype=torch.complex128))


def test_compiled_vmap_of_an_unbatched_partner_keeps_the_expand_view() -> None:
    """Compile ``vmap(dot2)`` while grad is enabled, and a compiled backward.

    Dynamo refuses an autograd Function that defines ``jvp``. The expand
    view and its ``sum2_dim`` adjoint stay, and so does the forward tangent.
    ``rgsafemath::repeat_view`` is not registered.
    """
    rows = torch.tensor(
        [[1.0e16, 0.0, 0.0], [1.0, 0.0, 0.0], [-1.0e16, 0.0, 0.0]],
        dtype=torch.float64,
    )
    partner = torch.tensor([1.0, 0.0, 0.0], dtype=torch.float64)

    def loss(vector):
        return torch.vmap(torch_ops.dot2_op, in_dims=(0, None))(rows, vector).sum()

    eager = torch.func.grad(loss)(partner)
    assert eager[0].item() == 1.0
    try:
        compiled = torch.compile(loss, fullgraph=True, backend="aot_eager")
        leaf = partner.detach().requires_grad_(True)
        compiled(leaf).backward()
    except Exception as exc:
        message = f"{type(exc).__name__}: {exc}"
        assert "jvp" in message.lower() or "autograd.Function" in message
    else:
        _equal(leaf.grad, eager)
    assert not hasattr(torch.ops.rgsafemath, "repeat_view")


_VIEWS = {
    "plain": lambda tensor: tensor,
    "neg": torch.ops.aten._neg_view,
    "conj": torch.conj,
}
_REAL_VIEWS = [
    (dtype, view) for dtype in (torch.float64, torch.float32) for view in ("plain", "neg")
]
_COMPLEX_VIEWS = [
    (dtype, view)
    for dtype in (torch.complex128, torch.complex64)
    for view in ("plain", "neg", "conj")
]


def _zero_gradients(op, leaves, in_dims, shape, view) -> None:
    """First gradients of an empty batch are zero, and a product has a mixed second one."""
    out = torch.vmap(op, in_dims=in_dims)(*(_VIEWS[view](leaf) for leaf in leaves))
    is_complex = any(leaf.is_complex() for leaf in leaves)
    assert out.dtype == (torch.complex128 if is_complex else torch.float64)
    assert out.shape == shape
    assert out.requires_grad

    loss = out.abs().sum() if is_complex else out.sum()
    loss.backward(retain_graph=True)
    grads = torch.autograd.grad(loss, leaves, create_graph=True)
    for leaf, grad in zip(leaves, grads, strict=True):
        assert torch.equal(leaf.grad, torch.zeros_like(leaf))
        assert torch.equal(grad, torch.zeros_like(leaf))
    if len(leaves) == 1:
        return
    for grad, other in ((grads[0], leaves[1]), (grads[1], leaves[0])):
        total = grad.real.sum() + grad.imag.sum() if grad.is_complex() else grad.sum()
        (mixed,) = torch.autograd.grad(total, other, retain_graph=True)
        assert torch.equal(mixed, torch.zeros_like(other))


def _leaf(shape: tuple[int, ...], dtype: torch.dtype) -> torch.Tensor:
    """A leaf whose row 0 is huge, so a rule that reads it is visible."""
    return torch.full(shape, 1.0e16, dtype=dtype, requires_grad=True)


@pytest.mark.parametrize(
    ("name", "dtype", "view"),
    [
        (name, dtype, view)
        for name in ("sum2_op", "repro_sum_op", "mean2_op", "log_sum_exp_op")
        for dtype, view in _REAL_VIEWS
    ]
    + [
        (name, dtype, view)
        for name in ("sum2_op", "repro_sum_op")
        for dtype, view in _COMPLEX_VIEWS
    ],
)
def test_vmap_of_an_empty_batch_keeps_the_gradient_of_a_reduction(name, dtype, view) -> None:
    """``Tensor.new_empty`` has no gradient edge, so ``backward`` raised."""
    op = getattr(torch_ops, name)
    for shape, bdim in (((0, 4), 0), ((4, 0), 1), ((0, 2, 3), 0), ((0, 0), 0)):
        _zero_gradients(op, (_leaf(shape, dtype),), (bdim,), (0,), view)


@pytest.mark.parametrize(("dtype", "view"), _REAL_VIEWS + _COMPLEX_VIEWS)
@pytest.mark.parametrize("name", ["dot2_op", "repro_dot_op"])
@pytest.mark.parametrize(
    ("shapes", "in_dims"),
    [
        (((0, 4), (0, 4)), (0, 0)),
        (((0, 4), (4, 0)), (0, 1)),
        (((0, 4), (4,)), (0, None)),
        (((4,), (0, 4)), (None, 0)),
    ],
    ids=["both", "both-axis-1", "left", "right"],
)
def test_vmap_of_an_empty_batch_keeps_the_gradients_of_a_dot(
    name, shapes, in_dims, dtype, view
) -> None:
    """The unbatched partner gets a zero gradient, not row 0 of the other side."""
    leaves = tuple(_leaf(shape, dtype) for shape in shapes)
    _zero_gradients(getattr(torch_ops, name), leaves, in_dims, (0,), view)


@pytest.mark.parametrize(("dtype", "view"), _REAL_VIEWS)
@pytest.mark.parametrize(
    ("name", "shapes", "in_dims", "shape"),
    [
        ("_repro_dot_rows_op", ((0, 3, 4), (3, 4)), (0, None), (0, 3)),
        ("mean2_by_op", ((0, 4), ()), (0, None), (0,)),
        ("ozaki2_matmul_op", ((0, 2, 3), (3, 4)), (0, None), (0, 2, 4)),
        ("gemm_exact_residual_op", ((0, 2, 3), (3, 4), (2, 4)), (0, None, None), (0, 2, 4)),
    ],
    ids=["rows", "mean2_by", "ozaki2", "residual"],
)
def test_vmap_of_an_empty_batch_keeps_the_gradients_of_the_other_rules(
    name, shapes, in_dims, shape, dtype, view
) -> None:
    leaves = tuple(_leaf(size, dtype) for size in shapes)
    _zero_gradients(getattr(torch_ops, name), leaves, in_dims, shape, view)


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


def test_reverse_over_reverse_of_a_complex_reduction_keeps_a_cancelled_unit() -> None:
    """A second reverse-mode pass must sum each part with ``sum2_dim``.

    ``[1e16, 1, 1e16, -1e16, -1e16]`` sums to 1, and ``torch.sum`` of it is 0.
    The adjoint of ``Tensor.expand`` is that sum, so the old Hessian-vector
    product was 0. The forward tangent of these ops was already exact.
    """
    if torch_ops.stable_library_loaded():
        pytest.skip("the stable CPU kernels are real and reject a complex sum")
    values = [1.0e16, 1.0, 1.0e16, -1.0e16, -1.0e16]
    direction = torch.tensor([complex(value, 0.0) for value in values])
    primal = torch.ones(len(values), dtype=torch.complex128)
    ones = torch.ones_like(primal)
    assert _RAW.repro_sum(direction).item() == 1.0 + 0.0j
    assert torch.sum(direction).item() == 0.0j

    def hvp(fn) -> torch.Tensor:
        leaf = primal.detach().requires_grad_(True)
        value = fn(leaf)
        (grad,) = torch.autograd.grad(value, leaf, create_graph=True)
        (directional,) = torch.autograd.grad(grad, leaf, grad_outputs=direction)
        return directional

    expect = torch.full((len(values),), 2.0 + 0.0j)
    for fn in (
        lambda u: (_RAW.repro_sum(u).conj() * _RAW.repro_sum(u)).real,
        lambda u: (_RAW.sum2(u).conj() * _RAW.sum2(u)).real,
        lambda u: (_RAW.repro_dot(u, ones).conj() * _RAW.repro_dot(u, ones)).real,
        lambda u: (_RAW.dot2(u, ones).conj() * _RAW.dot2(u, ones)).real,
    ):
        assert torch.equal(hvp(fn), expect)


def test_nested_derivatives_of_a_complex_dot() -> None:
    x = torch.tensor([1.0 + 2.0j, 3.0 - 1.0j], dtype=torch.complex128)
    y = torch.tensor([2.0 - 1.0j, 0.5 + 3.0j], dtype=torch.complex128)

    def second(dot):
        def first(u: torch.Tensor) -> torch.Tensor:
            return torch.func.jvp(lambda v: dot(v, v * y), (u,), (y,), strict=True)[1]

        return torch.func.jvp(first, (x,), (x,), strict=True)[1]

    for op in (_RAW.dot2, _RAW.repro_dot):
        assert torch.allclose(second(op), second(lambda a, b: (a * b).sum()), rtol=1e-14, atol=0.0)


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


def _loss_cases() -> list:
    """Every differentiable op, a torch reference for it, and an input."""
    x = torch.tensor([0.3, -0.7, 1.1, 8.0, 10.0, 12.0], dtype=torch.float64)
    z = torch.tensor([1.0e-12, 0.2, 0.5, 1.2], dtype=torch.float64)
    y = torch.linspace(-1.0, 2.0, 6, dtype=torch.float64)
    square = torch.tensor([[0.2, -1.0], [0.7, 0.4]], dtype=torch.float64)

    def cube(fn):
        return lambda u: (fn(u) ** 3).sum()

    def rows(fn):
        return lambda u: (fn(u.reshape(2, 3)) ** 3).sum()

    def lambert(u):
        return (_RAW.lambert_w0(u) ** 2).sum()

    def lambert_ref(u):
        # w exp(w) = u, so five Newton steps from the solved value keep the chain.
        w = _RAW.lambert_w0(u.detach())
        for _ in range(5):
            w = w - (w * torch.exp(w) - u) / (torch.exp(w) * (w + 1.0))
        return (w**2).sum()

    return [
        ("sum2", cube(_RAW.sum2), cube(torch.sum), x),
        ("repro_sum", cube(_RAW.repro_sum), cube(torch.sum), x),
        ("mean2", cube(_RAW.mean2), cube(torch.mean), x),
        (
            "mean2_by",
            lambda u: _RAW.mean2_by(u * y, _RAW.sum2(u**2)) ** 2,
            lambda u: ((u * y).sum() / (u**2).sum()) ** 2,
            x,
        ),
        ("dot2", cube(lambda u: _RAW.dot2(u, u * y)), cube(lambda u: (u * u * y).sum()), x),
        ("repro_dot", cube(lambda u: _RAW.repro_dot(u, y)), cube(lambda u: u @ y), x),
        ("log_sum_exp", cube(_RAW.log_sum_exp), cube(lambda u: torch.logsumexp(u, 0)), x),
        ("sum2_dim", rows(lambda m: _RAW.sum2_dim(m, 1, False)), rows(lambda m: m.sum(1)), x),
        ("mean2_dim", rows(lambda m: _RAW.mean2_dim(m, 0, True)), rows(lambda m: m.mean(0)), x),
        (
            "log_sum_exp_dim",
            rows(lambda m: _RAW.log_sum_exp_dim(m, 1, False)),
            rows(lambda m: m.logsumexp(1)),
            x,
        ),
        (
            "log_softmax_dim",
            rows(lambda m: _RAW.log_softmax_dim(m, 1)),
            rows(lambda m: m.log_softmax(1)),
            x,
        ),
        (
            "dot2_dim",
            rows(lambda m: _RAW.dot2_dim(m, m.cos(), 1)),
            rows(lambda m: (m * m.cos()).sum(1)),
            x,
        ),
        ("log_sigmoid", cube(_RAW.log_sigmoid), cube(torch.nn.functional.logsigmoid), x),
        ("sigmoid", cube(_RAW.sigmoid), cube(torch.sigmoid), x),
        (
            "log1mexp",
            cube(lambda u: _RAW.log1mexp(u.exp())),
            cube(lambda u: torch.log(-torch.expm1(-u.exp()))),
            x[:3],
        ),
        ("erfcx", cube(_RAW.erfcx), cube(torch.special.erfcx), x),
        ("lambert_w0", lambert, lambert_ref, z[1:]),
        (
            "ozaki2_matmul",
            lambda u: (_RAW.ozaki2_matmul(u.reshape(2, 2), square) ** 3).sum(),
            lambda u: ((u.reshape(2, 2) @ square) ** 3).sum(),
            x[:4],
        ),
        (
            "gemm_exact_residual",
            lambda u: (
                _RAW.gemm_exact_residual(u.reshape(2, 2), square, u.reshape(2, 2).sin()) ** 3
            ).sum(),
            lambda u: ((u.reshape(2, 2).sin() - u.reshape(2, 2) @ square) ** 3).sum(),
            x[:4],
        ),
    ]


_NESTINGS = {
    "hessian": torch.func.hessian,
    "jacrev of jacrev": lambda fn: torch.func.jacrev(torch.func.jacrev(fn)),
    "jacfwd of jacfwd": lambda fn: torch.func.jacfwd(torch.func.jacfwd(fn)),
    "jacrev of jacfwd": lambda fn: torch.func.jacrev(torch.func.jacfwd(fn)),
    "jacrev of grad": lambda fn: torch.func.jacrev(torch.func.grad(fn)),
}


@pytest.mark.parametrize("case", _loss_cases(), ids=lambda case: case[0])
def test_nested_transforms_match_a_torch_hessian(case) -> None:
    """Each transform keeps its own level, so no order of two drops the chain."""
    _name, fn, ref, primal = case
    expect = torch.func.jacrev(torch.func.jacrev(ref))(primal)
    assert expect.abs().max().item() > 0.0
    for label, nesting in _NESTINGS.items():
        got = nesting(fn)(primal)
        assert torch.allclose(got, expect, rtol=1.0e-9, atol=1.0e-12), label


@pytest.mark.parametrize("case", _loss_cases(), ids=lambda case: case[0])
def test_a_third_derivative_and_a_vmapped_hessian_keep_the_chain(case) -> None:
    _name, fn, ref, primal = case
    jacrev, jacfwd = torch.func.jacrev, torch.func.jacfwd
    expect = jacrev(jacrev(jacrev(ref)))(primal)
    for got in (jacfwd(jacfwd(jacrev(fn)))(primal), jacrev(jacfwd(jacrev(fn)))(primal)):
        assert torch.allclose(got, expect, rtol=1.0e-8, atol=1.0e-9)
    batch = torch.stack((primal, primal * 0.5))
    got = torch.vmap(torch.func.hessian(fn))(batch)
    looped = torch.stack([torch.func.hessian(fn)(row) for row in batch])
    assert torch.allclose(got, looped, rtol=1.0e-12, atol=1.0e-14)


class _TorchSums(TorchDispatchMode):
    """Record the lengths of the axes that ``aten::sum`` adds along.

    Batching rules sum axes of length 1, which adds nothing.
    """

    def __init__(self) -> None:
        super().__init__()
        self.lengths: set[int] = set()

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        out = func(*args, **(kwargs or {}))
        if func.name().startswith("aten::sum") and out.numel() != args[0].numel():
            self.lengths.add(args[0].numel() // out.numel())
        return out


_REDUCTIONS = {
    "sum2": lambda u: _RAW.sum2(u),
    "repro_sum": lambda u: _RAW.repro_sum(u),
    "mean2": lambda u: _RAW.mean2(u),
    "mean2_by": lambda u: _RAW.mean2_by(u, _RAW.sum2(u)),
    "dot2": lambda u: _RAW.dot2(u, u),
    "repro_dot": lambda u: _RAW.repro_dot(u, u),
    "log_sum_exp": lambda u: _RAW.log_sum_exp(u),
    "sum2_dim": lambda u: _RAW.sum2_dim(u.reshape(2, 3), 1, False),
    "mean2_dim": lambda u: _RAW.mean2_dim(u.reshape(2, 3), 0, True),
    "log_sum_exp_dim": lambda u: _RAW.log_sum_exp_dim(u.reshape(2, 3), 1, False),
    "log_softmax_dim": lambda u: _RAW.log_softmax_dim(u.reshape(2, 3), 1),
    "dot2_dim": lambda u: _RAW.dot2_dim(u.reshape(2, 3), u.reshape(2, 3), 1),
}


@pytest.mark.parametrize("name", sorted(_REDUCTIONS))
def test_a_nested_derivative_never_adds_with_torch_sum(name) -> None:
    op = _REDUCTIONS[name]
    x = torch.tensor([0.3, -0.7, 1.1, 0.4, 0.9, -0.2], dtype=torch.float64)
    # vmap adds along the basis axis, of length 6, where it broadcasts an unbatched
    # primal. The per-axis ops see axes of length 2 and 3, so that sum is told apart.
    basis = {x.numel()} if name.endswith("_dim") else set()

    def scalar(u: torch.Tensor) -> torch.Tensor:
        row = op(u).reshape(-1)
        return _RAW.dot2(row, row)

    for label, nesting in _NESTINGS.items():
        with _TorchSums() as sums:
            nesting(scalar)(x)
        assert sums.lengths <= basis, label


def test_broadcast_dim_is_the_adjoint_of_sum2_dim() -> None:
    row = torch.tensor([[1.0], [2.0]], dtype=torch.float64, requires_grad=True)
    wide = torch_ops.broadcast_dim_op(row, 1, 3)
    _equal(wide.detach(), row.detach().expand(2, 3))
    weights = torch.tensor([[1.0e16, 1.0, -1.0e16], [1.0, 2.0, 3.0]], dtype=torch.float64)
    (grad,) = torch.autograd.grad(wide, row, weights)
    assert grad.tolist() == [[1.0], [6.0]]
    batched = torch.vmap(lambda r: _RAW.broadcast_dim(r, -1, 3), in_dims=1)(row.detach()[None])
    assert batched.shape == (2, 1, 3)
    with pytest.raises(ValueError, match="needs size 1"):
        torch_ops.broadcast_dim_op(wide.detach(), 1, 3)


def test_float32_second_derivatives_of_a_cast_loss() -> None:
    """The kernel answers in float64, and a loss casts back to its input dtype."""
    x = torch.tensor([0.3, -0.7, 1.1], dtype=torch.float32)
    ref = torch.func.hessian(lambda u: -u.log_softmax(0)[1])(x)
    for nesting in _NESTINGS.values():
        got = nesting(lambda u: -torch_ops.log_softmax_dim_op(u, 0)[1].to(dtype=u.dtype))(x)
        assert got.dtype == torch.float32
        assert torch.allclose(got, ref, rtol=1.0e-5, atol=1.0e-6)


@pytest.mark.parametrize("label", ["hessian", "jacrev of jacrev", "jacfwd of jacfwd"])
def test_a_compiled_transform_keeps_the_tangent(label) -> None:
    """The captured graph enters forward mode without the Python level counter."""
    x = torch.tensor([0.3, -0.7, 1.1], dtype=torch.float64)
    nesting = _NESTINGS[label]
    torch._dynamo.reset()
    compiled = torch.compile(
        lambda u: nesting(lambda v: -torch_ops.log_softmax_dim_op(v, 0)[1])(u), backend="aot_eager"
    )
    expect = nesting(lambda v: -v.log_softmax(0)[1])(x)
    assert torch.allclose(compiled(x), expect, rtol=1.0e-12, atol=1.0e-14)


def test_a_compiled_dual_level_keeps_the_tangent() -> None:
    import torch.autograd.forward_ad as fwad

    x = torch.tensor([0.3, -0.7, 1.1], dtype=torch.float64)

    def directional(u: torch.Tensor, direction: torch.Tensor) -> torch.Tensor:
        with fwad.dual_level():
            return fwad.unpack_dual(torch_ops.erfcx_op(fwad.make_dual(u, direction))).tangent

    torch._dynamo.reset()
    got = torch.compile(directional, backend="aot_eager")(x, x)
    _equal(got, directional(x, x))


def test_nested_jvp_keeps_a_cancelled_unit() -> None:
    """The tangent of an exact sum is an exact sum at every level."""
    x = torch.tensor([1.0e16, 1.0, -1.0e16], dtype=torch.float64)

    def directional(scale: torch.Tensor) -> torch.Tensor:
        _primal, tangent = torch.func.jvp(_RAW.repro_sum, (scale * x,), (scale * x,), strict=True)
        return tangent

    one = torch.ones((), dtype=torch.float64)
    primal, tangent = torch.func.jvp(directional, (one,), (one,), strict=True)
    assert primal.item() == 1.0
    assert tangent.item() == 1.0


def test_jvp_along_an_axis_keeps_a_cancelled_unit() -> None:
    """The tangent of an axis reduction is an rgsafemath reduction, not torch's sum."""
    big = torch.tensor([[1.0e16, 1.0, -1.0e16]], dtype=torch.float64)
    ones = torch.ones_like(big)
    third = torch.exp(-_RAW.log_sum_exp(torch.zeros(3, dtype=torch.float64))).item()
    cases = {
        "sum2_dim": (lambda u: _RAW.sum2_dim(u, 1, True), ones, [[1.0]]),
        "mean2_dim": (lambda u: _RAW.mean2_dim(u, 1, False), ones, [1.0 / 3.0]),
        "dot2_dim": (lambda u: _RAW.dot2_dim(u, u, 1), ones, [2.0]),
        "log_sum_exp_dim": (lambda u: _RAW.log_sum_exp_dim(u, 1, False), 0.0 * ones, [third]),
        "log_softmax_dim": (
            lambda u: _RAW.log_softmax_dim(u, 1),
            0.0 * ones,
            [[1.0e16 - third, 1.0 - third, -1.0e16 - third]],
        ),
    }
    for name, (fn, primal, want) in cases.items():
        want = torch.tensor(want, dtype=torch.float64)
        got = torch.func.jvp(fn, (primal,), (big,), strict=True)[1]
        assert got.shape == want.shape and torch.equal(got, want), name
        rows = torch.vmap(lambda p, t, fn=fn: torch.func.jvp(fn, (p,), (t,), strict=True)[1])
        assert torch.equal(rows(primal[None], big[None])[0], want), name


def test_no_grad_inside_a_transform_cuts_the_chain_as_torch_does() -> None:
    x = torch.tensor([0.3, -0.7, 1.1], dtype=torch.float64)

    def held(op):
        def fn(u: torch.Tensor) -> torch.Tensor:
            with torch.no_grad():
                fixed = op(u)
            return (fixed * u).sum()

        return fn

    ours, theirs = held(_RAW.erfcx), held(torch.special.erfcx)
    for nesting in _NESTINGS.values():
        assert torch.allclose(nesting(ours)(x), nesting(theirs)(x), rtol=1.0e-12, atol=1.0e-14)


def test_a_plain_dual_level_records_the_tangent() -> None:
    """Reverse over forward without torch.func."""
    import torch.autograd.forward_ad as fwad

    x = torch.tensor([0.3, -0.7, 1.1], dtype=torch.float64, requires_grad=True)
    direction = torch.tensor([0.5, -1.0, 2.0], dtype=torch.float64)
    for ours, theirs in (
        (_RAW.log_sum_exp, lambda u: torch.logsumexp(u, 0)),
        (lambda u: _RAW.log_softmax_dim(u, 0)[1], lambda u: u.log_softmax(0)[1]),
    ):
        with fwad.dual_level():
            tangent = fwad.unpack_dual(ours(fwad.make_dual(x, direction))).tangent
            (got,) = torch.autograd.grad(tangent, x)
        expect = torch.func.hessian(theirs)(x.detach()) @ direction
        assert torch.allclose(got, expect, rtol=1.0e-12, atol=1.0e-14)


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


def test_plain_autograd_differentiates_a_reverse_transform() -> None:
    """An outer backward through ``grad(op)`` reaches the op output as well."""
    x = torch.tensor([0.3, -0.7, 1.1, 8.0, 10.0, 12.0], dtype=torch.float64)
    weights = torch.arange(1.0, 7.0, dtype=torch.float64)
    for fn, ref in _SECOND_ORDER_CASES:
        expect = torch.func.hessian(ref)(x) @ weights
        leaf = x.clone().requires_grad_(True)
        for transform in (torch.func.grad, torch.func.jacrev, torch.func.jacfwd):
            (got,) = torch.autograd.grad(transform(fn)(leaf) @ weights, leaf)
            assert torch.allclose(got, expect, rtol=1.0e-10, atol=0.0)
        value, pull = torch.func.vjp(fn, leaf)
        (got,) = torch.autograd.grad(pull(torch.ones_like(value))[0] @ weights, leaf)
        assert torch.allclose(got, expect, rtol=1.0e-10, atol=0.0)
        with torch.no_grad():
            first = torch.func.grad(fn)(leaf)
        assert not first.requires_grad
        _equal(first, torch.func.grad(fn)(x))

    def outer(u: torch.Tensor) -> torch.Tensor:
        (inner,) = torch.autograd.grad(_RAW.log_sum_exp(u), u, create_graph=True)
        return inner @ weights[:3]

    near = x[:3]
    expect = torch.func.hessian(lambda u: torch.logsumexp(u, 0))(near) @ weights[:3]
    assert torch.allclose(torch.func.grad(outer)(near), expect, rtol=1.0e-10, atol=0.0)


def test_jvp_of_grad_is_the_hessian_vector() -> None:
    """Forward-over-reverse must not report a silent zero for a curved op."""
    x = torch.tensor([-0.25, 0.5, 1.25], dtype=torch.float64)
    tangent = torch.tensor([0.1, -0.2, 0.3], dtype=torch.float64)

    def value(z: torch.Tensor) -> torch.Tensor:
        return _RAW.erfcx(z).sum()

    _grad, hvp = torch.func.jvp(torch.func.grad(value), (x,), (tangent,), strict=True)
    curvature = torch.diagonal(torch.func.hessian(lambda z: torch.special.erfcx(z).sum())(x))
    assert torch.allclose(hvp, curvature * tangent, rtol=1.0e-10, atol=0.0)


def test_second_derivatives_of_the_pointwise_ops_keep_both_tails() -> None:
    func = torch.func
    wide = torch.float64

    def bump(x: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(x) * torch.sigmoid(-x)

    # d2 log1mexp(x) = -1 / (4 sinh(x / 2)^2), and the last form cannot overflow.
    cases = [
        (torch_ops.log_sigmoid_op, lambda x: -bump(x), [-700.0, -40.0, 0.0, 40.0, 700.0]),
        (
            torch_ops.log1mexp_op,
            lambda x: -torch.exp(-x) / torch.expm1(-x).square(),
            [1e-150, 1e-9, 0.5, 40.0, 400.0, 700.0],
        ),
    ]
    for op, closed, points in cases:
        x = torch.tensor(points, dtype=wide)
        expect = closed(x)
        for second in (
            torch.vmap(func.hessian(op))(x),
            torch.vmap(func.jacrev(func.jacrev(op)))(x),
            func.jvp(torch.vmap(func.grad(op)), (x,), (torch.ones_like(x),))[1],
        ):
            assert torch.allclose(second, expect, rtol=1e-14, atol=0.0), op
    far = torch.tensor(800.0, dtype=wide)
    assert func.hessian(torch_ops.log1mexp_op)(far).item() == 0.0


def test_a_plain_call_dispatches_only_the_op() -> None:
    """The check for a tangent stays out of an op count."""
    seen = []

    class Record(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            seen.append(str(func))
            return func(*args, **(kwargs or {}))

    x = torch.randn(3, 4, dtype=torch.float64, requires_grad=True)
    with Record():
        torch.ops.rgsafemath.sum2_dim(x, 1, False)
    assert [name for name in seen if "detach" not in name] == ["rgsafemath.sum2_dim.default"]


def test_the_repeated_partner_of_a_vmap_is_a_view_in_every_mode(monkeypatch) -> None:
    """The kernel of the batch reads the partner through stride 0, never a copy."""
    from torch._subclasses.fake_tensor import FakeTensorMode

    assert not hasattr(torch.ops.rgsafemath, "repeat_view")
    rows = torch.randn(5, 3, dtype=torch.float64)
    partner = torch.randn(3, dtype=torch.float64)
    real = torch_ops._expand_dim
    seen = []

    def spy(tensor, dim, size):
        out = real(tensor, dim, size)
        shared = out.untyped_storage()._cdata == tensor.untyped_storage()._cdata
        seen.append((shared, out.stride()[dim]))
        return out

    monkeypatch.setattr(torch_ops, "_expand_dim", spy)

    for op in (torch_ops.dot2_op, torch_ops.repro_dot_op):

        def loss(vector, batch, op=op):
            return torch.vmap(op, in_dims=(0, None))(batch, vector).sum()

        seen.clear()
        loss(partner, rows)
        torch.func.grad(loss)(partner, rows)
        with torch.autograd.forward_ad.dual_level():
            dual = torch.autograd.forward_ad.make_dual(partner, torch.ones_like(partner))
            tangent = torch.autograd.forward_ad.unpack_dual(loss(dual, rows)).tangent
        _equal(tangent.round(decimals=12), rows.sum().round(decimals=12))
        assert seen and all(entry == (True, 0) for entry in seen)

    with FakeTensorMode() as mode:
        fake = mode.from_tensor(partner).requires_grad_()
        view = torch_ops._repeat_view(fake.unsqueeze(0), 0, 5)
        assert view.untyped_storage()._cdata == fake.untyped_storage()._cdata
        assert view.stride() == (0, 1)


def _scalar_shape_error(op, left, right) -> str:
    try:
        op(left, right)
    except ValueError as error:
        return str(error)
    raise AssertionError("the scalar op accepted mismatched shapes")


def test_vmap_refuses_mismatched_rows_for_dot2_and_repro_dot() -> None:
    """Flattened rows must not hide a shape the scalar op refuses.

    Real and complex, both arguments batched and one unbatched, including an
    empty batch. The message is the scalar op's message.
    """
    real = torch.float64
    comp = torch.complex128
    for op in (torch_ops.dot2_op, torch_ops.repro_dot_op):
        for dtype in (real, comp):
            batched_x = torch.randn(4, 2, 3, dtype=dtype)
            batched_y = torch.randn(4, 3, 2, dtype=dtype)
            message = _scalar_shape_error(op, batched_x[0], batched_y[0])
            with pytest.raises(ValueError) as both:
                torch.vmap(op)(batched_x, batched_y)
            assert str(both.value) == message
            partner = torch.randn(3, 2, dtype=dtype)
            one = _scalar_shape_error(op, batched_x[0], partner)
            with pytest.raises(ValueError) as left_only:
                torch.vmap(op, in_dims=(0, None))(batched_x, partner)
            assert str(left_only.value) == one
            empty_x = torch.randn(0, 2, 3, dtype=dtype)
            empty_y = torch.randn(0, 3, 2, dtype=dtype)
            empty_message = _scalar_shape_error(
                op, empty_x.new_empty(2, 3), empty_y.new_empty(3, 2)
            )
            with pytest.raises(ValueError) as empty:
                torch.vmap(op)(empty_x, empty_y)
            assert str(empty.value) == empty_message
            matched = torch.randn(3, 2, 3, dtype=dtype)
            vector = torch.randn(2, 3, dtype=dtype)
            got = torch.vmap(op, in_dims=(0, None))(matched, vector)
            expect = torch.stack([op(row, vector) for row in matched])
            _equal(got, expect)


def test_an_unbatched_complex_call_inside_vmap_does_not_recurse() -> None:
    """A captured complex pair is not a batched argument, so the scalar body runs."""
    left = torch.tensor([1.0e16 + 1.0e16j, 1.0 + 0.0j], dtype=torch.complex128)
    right = torch.tensor([1.0 + 1.0j, 1.0 + 0.0j], dtype=torch.complex128)
    expect = torch_ops.dot2_op(left, right)

    def body(seed):
        return torch_ops.dot2_op(left, right) + 0 * seed

    got = torch.vmap(body)(torch.zeros(2, dtype=torch.float64))
    _equal(got, expect.expand_as(got))
    empty = torch.empty(0, 2, dtype=torch.complex128)
    blank = torch.vmap(torch_ops.dot2_op)(empty, empty)
    assert blank.shape == (0,) and blank.dtype == torch.complex128
    blank = torch.vmap(torch_ops.repro_dot_op)(empty, empty)
    assert blank.shape == (0,) and blank.dtype == torch.complex128


def test_the_repeated_view_keeps_the_unit_in_the_second_derivative() -> None:
    column = torch.tensor([1.0e16, 1.0, -1.0e16], dtype=torch.float64)

    def loss(vector, weights):
        view = torch_ops._repeat_view(vector.unsqueeze(0), 0, 3)
        return torch_ops.sum2_op((view * view * 0.5 * weights[:, None]).reshape(-1))

    vector = torch.ones(1, dtype=torch.float64)
    outer = torch.func.jacrev(torch.func.grad(loss))(vector, column)
    _equal(outer, torch.ones(1, 1, dtype=torch.float64))
    mixed = torch.func.jacfwd(torch.func.grad(loss))(vector, column)
    _equal(mixed, torch.ones(1, 1, dtype=torch.float64))
    compiled = torch.compile(loss, backend="aot_eager", fullgraph=True)
    leaf = vector.clone().requires_grad_()
    (first,) = torch.autograd.grad(compiled(leaf, column), leaf)
    _equal(first, torch.ones(1, dtype=torch.float64))


def test_nested_jvp_of_complex_repro_dot_rows_keeps_a_cancelled_unit() -> None:
    """A second forward level of complex rows matches scalar ``repro_dot``.

    The vector path of ``_jvp_from_backward`` contracts with ``autograd.grad``
    and drops a cancelled unit. The tangent is the bilinear rows product.
    """
    rows = torch.tensor(
        [
            [1.0e16 + 0.0j, 1.0 + 2.0j, -1.0e16 + 0.0j],
            [0.0 + 0.0j, 1.0e16 + 1.0e16j, 1.0 + 0.0j],
        ],
        dtype=torch.complex128,
    )
    partner = torch.tensor(
        [
            [1.0 + 0.0j, 1.0 + 0.0j, 1.0 + 0.0j],
            [1.0 + 1.0j, -1.0 + 0.0j, 1.0 + 0.0j],
        ],
        dtype=torch.complex128,
    )
    step = rows.clone()
    quiet = torch.zeros_like(partner)

    def batched(left, right):
        return torch_ops._repro_dot_rows_op(left, right)

    def mapped(left, right):
        return torch.stack(
            [torch_ops.repro_dot_op(left[i], right[i]) for i in range(left.shape[0])]
        )

    _value, got = torch.func.jvp(batched, (rows, partner), (step, quiet))
    _ref, want = torch.func.jvp(mapped, (rows, partner), (step, quiet))
    _equal(got, want)
    assert got[0].item() == 1.0 + 2.0j

    def tangent(left, right):
        _primal, out = torch.func.jvp(batched, (left, right), (step, quiet))
        return out

    def scalar_tangent(left, right):
        _primal, out = torch.func.jvp(mapped, (left, right), (step, quiet))
        return out

    outer = torch.zeros_like(rows)
    shift = partner.clone()
    got_p, got_t = torch.func.jvp(tangent, (rows, partner), (outer, shift))
    want_p, want_t = torch.func.jvp(scalar_tangent, (rows, partner), (outer, shift))
    _equal(got_p, want_p)
    _equal(got_t, want_t)


def test_an_empty_matching_batch_stays_empty() -> None:
    real = torch.empty(0, 2, 3)
    other = torch.empty(0, 2, 3)
    for fn in (torch_ops.dot2_op, torch_ops.repro_dot_op):
        got = torch.vmap(fn)(real, other)
        assert tuple(got.shape) == (0,)
        assert got.dtype == torch.float64
        blank = torch.empty(0, 2, dtype=torch.complex128)
        got = torch.vmap(fn)(blank, blank)
        assert tuple(got.shape) == (0,)
        assert got.dtype == torch.complex128
        partner = torch.zeros(2, 3)
        got = torch.vmap(fn, in_dims=(0, None))(real, partner)
        assert tuple(got.shape) == (0,)


def test_second_forward_mode_of_complex_repro_dot_rows_matches_scalar() -> None:
    """A second forward-mode level keeps the scalar ``repro_dot`` tangent."""
    rows = torch.tensor([[1.0e16 + 1.0e16j, 1.0 + 0.0j]], dtype=torch.complex128)
    partner = torch.tensor([[1.0 + 1.0j, 1.0 + 0.0j]], dtype=torch.complex128)
    dx = torch.tensor([[0.0j, 1.0e16 + 1.0e16j]], dtype=torch.complex128)
    dy = torch.tensor([[-1.0 + 0.0j, 1.0 + 1.0j]], dtype=torch.complex128)

    def batched(left, right):
        return torch.vmap(torch_ops.repro_dot_op)(left, right)

    def scalar(left, right):
        return torch_ops.repro_dot_op(left, right)

    _primal, tangent = torch.func.jvp(batched, (rows, partner), (dx, dy))
    _ref, ref_tangent = torch.func.jvp(scalar, (rows[0], partner[0]), (dx[0], dy[0]))
    _equal(tangent[0], ref_tangent)

    def batched_tangent(left, right):
        _value, direction = torch.func.jvp(batched, (left, right), (dx, dy))
        return direction

    def scalar_tangent(left, right):
        _value, direction = torch.func.jvp(scalar, (left, right), (dx[0], dy[0]))
        return direction

    _outer, second = torch.func.jvp(batched_tangent, (rows, partner), (dx, dy))
    _outer_ref, second_ref = torch.func.jvp(
        scalar_tangent, (rows[0], partner[0]), (dx[0], dy[0])
    )
    _equal(second[0], second_ref)


def test_dot2_forward_tangent_matches_scalar_repro_on_extreme_products() -> None:
    """``dot2_dim`` and nested complex ``vmap(dot2)`` use the repro tangent.

    Another ``dot2`` flushes ``2^-1022 * 2^-53`` to 0 and returns NaN for
    ``max * 2 - max * 2 + max``. The scalar ``dot2`` tangent is ``repro_dot``.
    The tangent is the batched rows kernel. An outer step on the partner
    keeps that cross term.
    """
    under_x = torch.tensor([2.0**-1022, 2.0**-1022], dtype=torch.float64)
    under_y = torch.tensor([2.0**-53, 2.0**-53], dtype=torch.float64)
    over_x = torch.tensor([torch.finfo(torch.float64).max] * 3, dtype=torch.float64)
    over_y = torch.tensor([2.0, -2.0, 1.0], dtype=torch.float64)

    class _Mode(TorchDispatchMode):
        def __init__(self) -> None:
            self.names: list[str] = []

        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            del types
            self.names.append(str(func))
            return func(*args, **(kwargs or {}))

    for x, y in ((under_x, under_y), (over_x, over_y)):
        quiet = torch.zeros_like(y)

        def scalar(a, b):
            return torch_ops.dot2_op(a, b)

        def along(a, b):
            return torch_ops.dot2_dim_op(a, b, -1)

        _value, tangent = torch.func.jvp(scalar, (x, y), (x, quiet))
        _rows, row_tangent = torch.func.jvp(
            along, (x.unsqueeze(0), y.unsqueeze(0)), (x.unsqueeze(0), quiet.unsqueeze(0))
        )
        _equal(row_tangent[0], tangent)

        column = x.reshape(-1, 1)
        column_y = y.reshape(-1, 1)
        _column, column_tangent = torch.func.jvp(
            lambda a, b: torch_ops.dot2_dim_op(a, b, 0),
            (column, column_y),
            (column, torch.zeros_like(column_y)),
        )
        _equal(column_tangent.reshape(()), tangent)

        def scalar_first(a, b):
            return torch.func.jvp(scalar, (a, b), (x, quiet))[1]

        def row_first(a, b):
            return torch.func.jvp(along, (a, b), (x.unsqueeze(0), quiet.unsqueeze(0)))[1]

        _outer, second = torch.func.jvp(scalar_first, (x, y), (quiet, y))
        _outer_rows, row_second = torch.func.jvp(
            row_first,
            (x.unsqueeze(0), y.unsqueeze(0)),
            (quiet.unsqueeze(0), y.unsqueeze(0)),
        )
        _equal(row_second[0], second)

        batch = torch.stack((x, -x, x))
        partners = torch.stack((y, y, y))
        steps = torch.stack((x, -x, x))
        partner_steps = torch.zeros_like(partners)

        def batched(left, right):
            return torch.vmap(torch_ops.dot2_op)(left, right)

        mode = _Mode()
        with mode:
            _primal, got = torch.func.jvp(batched, (batch, partners), (steps, partner_steps))
        ref = torch.stack(
            [
                torch.func.jvp(
                    scalar, (batch[i], partners[i]), (steps[i], partner_steps[i])
                )[1]
                for i in range(batch.shape[0])
            ]
        )
        _equal(got, ref)
        repro_calls = [name for name in mode.names if "repro_dot_rows" in name]
        dim_calls = [
            name for name in mode.names if "dot2_dim" in name and "repro_dot_rows" not in name
        ]
        assert len(dim_calls) == 1, mode.names
        assert len(repro_calls) == 2, mode.names

        plane = torch.complex(batch, torch.zeros_like(batch))
        side = torch.complex(partners, torch.zeros_like(partners))
        cube = torch.stack((plane, plane.conj()))
        other = torch.stack((side, side))
        cube_step = torch.stack((plane, -plane))
        other_step = torch.zeros_like(other)

        def nested(left, right):
            return torch.vmap(torch.vmap(torch_ops.dot2_op))(left, right)

        def mapped(left, right):
            return torch.stack(
                [
                    torch.stack(
                        [
                            torch.func.jvp(
                                scalar,
                                (left[i, j], right[i, j]),
                                (cube_step[i, j], other_step[i, j]),
                            )[1]
                            for j in range(left.shape[1])
                        ]
                    )
                    for i in range(left.shape[0])
                ]
            )

        _primal, got = torch.func.jvp(nested, (cube, other), (cube_step, other_step))
        _equal(got, mapped(cube, other))

        def nested_first(left, right):
            return torch.func.jvp(nested, (left, right), (cube_step, other_step))[1]

        _outer, got = torch.func.jvp(
            nested_first, (cube, other), (torch.zeros_like(cube), other)
        )
        _outer_ref, ref = torch.func.jvp(
            mapped, (cube, other), (torch.zeros_like(cube), other)
        )
        _equal(got, ref)

        planes = torch.stack((plane, plane))
        vectors = torch.stack((side[0], side[0]))

        def nested_partner(slabs, vectors):
            return torch.vmap(
                lambda slab, vector: torch.vmap(torch_ops.dot2_op, in_dims=(0, None))(slab, vector)
            )(slabs, vectors)

        _primal, got = torch.func.jvp(
            nested_partner,
            (planes, vectors),
            (torch.stack((plane, -plane)), torch.zeros_like(vectors)),
        )
        ref = torch.stack(
            [
                torch.stack(
                    [
                        torch.func.jvp(
                            scalar,
                            (planes[i, j], vectors[i]),
                            ((plane if i == 0 else -plane)[j], torch.zeros_like(vectors[i])),
                        )[1]
                        for j in range(planes.shape[1])
                    ]
                )
                for i in range(planes.shape[0])
            ]
        )
        _equal(got, ref)


def test_dot2_dim_forward_tangent_keeps_a_cancelled_unit() -> None:
    """The rows tangent of ``[1e100, 1, 1e100]`` along ``[1e200, 1, -1e200]`` is 1.

    Another ``dot2_dim`` drops that unit. The scalar tangent, ``repro_dot``,
    keeps it, and an outer forward level still sees the cross term.
    """
    base = torch.tensor([1.0e100, 1.0, 1.0e100], dtype=torch.float64)
    rows = base.expand(2, -1).clone()
    step = torch.tensor([1.0e200, 1.0, -1.0e200], dtype=torch.float64).expand(2, -1).clone()
    quiet = torch.zeros_like(rows)

    def batched(left, right):
        return torch_ops.dot2_dim_op(left, right, -1)

    def mapped(left, right):
        return torch.stack([torch_ops.dot2_op(a, b) for a, b in zip(left, right, strict=True)])

    def first(fn):
        def tangent(left, right):
            return torch.func.jvp(fn, (left, right), (step, quiet))[1]

        return tangent

    tangent = first(batched)(rows, rows)
    _equal(tangent, first(mapped)(rows, rows))
    assert tangent.tolist() == [1.0, 1.0]
    _value, cross = torch.func.jvp(first(batched), (rows, rows), (quiet, rows))
    _value, cross_ref = torch.func.jvp(first(mapped), (rows, rows), (quiet, rows))
    _equal(cross, cross_ref)
    assert cross.tolist() == [1.0, 1.0]


def test_dot2_dim_second_jvp_resolves_neg_view() -> None:
    """``jvp(jvp(dot2_dim))`` and ``jvp(jvp(vmap(dot2_dim)))`` accept ``aten._neg_view``."""
    neg = torch.ops.aten._neg_view
    for shape, dims in [((4,), (0,)), ((2, 3), (0, 1, -1)), ((2, 3, 4), (0, 1, -1))]:
        count = torch.Size(shape).numel()
        left = torch.linspace(0.5, 2.5, count, dtype=torch.float64).reshape(shape)
        right = torch.linspace(-1.5, 1.0, count, dtype=torch.float64).reshape(shape)
        dleft = torch.linspace(0.25, 1.25, count, dtype=torch.float64).reshape(shape)
        dright = torch.linspace(-0.5, 0.75, count, dtype=torch.float64).reshape(shape)
        for axis in dims:
            def fn(a, b, axis=axis):
                return torch_ops.dot2_dim_op(a, b, axis)

            def first(a, b, fn=fn, dleft=dleft, dright=dright):
                return torch.func.jvp(fn, (a, b), (dleft, dright))[1]

            primal, tangent = torch.func.jvp(first, (neg(left), right), (dleft, dright))
            want_p, want_t = torch.func.jvp(first, (-left, right), (dleft, dright))
            _equal(primal, want_p)
            _equal(tangent, want_t)

    left = torch.linspace(0.5, 2.5, 6, dtype=torch.float64).reshape(2, 3)
    right = torch.linspace(-1.5, 1.0, 6, dtype=torch.float64).reshape(2, 3)
    dleft = torch.linspace(0.25, 1.25, 6, dtype=torch.float64).reshape(2, 3)
    dright = torch.linspace(-0.5, 0.75, 6, dtype=torch.float64).reshape(2, 3)

    def vmapped(a, b):
        return torch.vmap(lambda x, y: torch_ops.dot2_dim_op(x, y, 0))(a, b)

    def first_vmap(a, b):
        return torch.func.jvp(vmapped, (a, b), (dleft, dright))[1]

    primal, tangent = torch.func.jvp(first_vmap, (neg(left), right), (dleft, dright))
    want_p, want_t = torch.func.jvp(first_vmap, (-left, right), (dleft, dright))
    _equal(primal, want_p)
    _equal(tangent, want_t)
