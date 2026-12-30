"""Public wrappers under the stable library.

The library is loaded at import, so this process must start with
``RGSAFEMATH_STABLE_LIB`` already set.
"""

from __future__ import annotations

import itertools

import torch
from rgsafemath import torch_ops


class _UnwrapTensor(torch.Tensor):
    @staticmethod
    def __new__(cls, elem: torch.Tensor) -> "_UnwrapTensor":
        return torch.Tensor._make_wrapper_subclass(
            cls, elem.shape, dtype=elem.dtype, device=elem.device
        )

    def __init__(self, elem: torch.Tensor) -> None:
        self.elem = elem

    @classmethod
    def __torch_dispatch__(cls, func, types, args=(), kwargs=None):
        import torch.utils._pytree as pytree

        def unwrap(value):
            return value.elem if isinstance(value, _UnwrapTensor) else value

        def wrap(value):
            return _UnwrapTensor(value) if isinstance(value, torch.Tensor) else value

        raw_args, raw_kwargs = pytree.tree_map(unwrap, (args, kwargs or {}))
        return pytree.tree_map(wrap, func(*raw_args, **raw_kwargs))


class _OpaqueTensor(torch.Tensor):
    """A wrapper with no storage that does not unwrap. Its data pointer is null."""

    @staticmethod
    def __new__(cls, shape: tuple[int, ...], dtype=torch.float64) -> "_OpaqueTensor":
        return torch.Tensor._make_wrapper_subclass(cls, shape, dtype=dtype, device="cpu")

    @classmethod
    def __torch_dispatch__(cls, func, types, args=(), kwargs=None):
        with torch._C._DisableTorchDispatch():
            return func(*args, **(kwargs or {}))


def _error_of(call, *args) -> str:
    try:
        value = call(*args)
    except (RuntimeError, TypeError) as error:
        return f"{type(error).__name__}: {error}"
    raise AssertionError(f"a tensor with no storage gave {value}")


def _check_opaque_operands() -> None:
    """An opaque operand raises, also next to a ZeroTensor and in any position."""
    unary = {
        "sum2": (torch_ops.sum2, ()),
        "mean2": (torch_ops.mean2_op, ()),
        "repro_sum": (torch_ops.repro_sum, ()),
        "log_sum_exp": (torch_ops.log_sum_exp, ()),
        "erfcx": (torch_ops.erfcx, ()),
        "lambert_w0": (torch_ops.lambert_w0, ()),
        "log1mexp": (torch_ops.log1mexp_op, ()),
        "sigmoid": (torch_ops.sigmoid_op, ()),
        "log_sigmoid": (torch_ops.log_sigmoid_op, ()),
    }
    for dim in (0, 1):
        for name in ("sum2_dim", "mean2_dim", "log_sum_exp_dim"):
            unary[f"{name} {dim}"] = (getattr(torch_ops, f"{name}_op"), (dim, False))
        unary[f"log_softmax_dim {dim}"] = (torch_ops.log_softmax_dim_op, (dim,))
    unary["broadcast_dim"] = (torch_ops.broadcast_dim_op, (0, 2))
    for name, (function, args) in unary.items():
        shape = (1, 3) if name == "broadcast_dim" else (3, 3)
        overload = getattr(torch.ops.rgsafemath, name.split()[0])
        message = _error_of(function, _OpaqueTensor(shape), *args)
        assert message.startswith("TypeError") and "__torch_dispatch__" in message, (name, message)
        _error_of(overload, _OpaqueTensor(shape), *args)
        narrow = _OpaqueTensor(shape, torch.float32)
        assert _error_of(function, narrow, *args).startswith("TypeError"), name

    square = (3, 3)
    products = {
        "dot2": (torch_ops.dot2, (square, square), ()),
        "repro_dot": (torch_ops.repro_dot, (square, square), ()),
        "erfcx_deriv": (torch_ops.erfcx_deriv, (square, square), ()),
        "mean2_by": (torch_ops.mean2_by_op, (square, ()), ()),
        "dot2_dim": (torch_ops.dot2_dim_op, (square, square), (0,)),
        "repro_dot_rows": (torch_ops._repro_dot_rows_op, (square, square), ()),
        "ozaki2_matmul": (torch_ops.ozaki2_matmul, (square, square), ()),
        "gemm_exact_residual": (torch_ops.gemm_exact_residual, (square, square, square), ()),
    }
    kinds = {
        "opaque": _OpaqueTensor,
        "zero": lambda shape: torch._efficientzerotensor(shape, dtype=torch.float64),
        "dense": lambda shape: torch.ones(shape, dtype=torch.float64),
    }
    for name, (function, shapes, args) in products.items():
        overload = getattr(torch.ops.rgsafemath, name)
        for order in itertools.product(kinds, repeat=len(shapes)):
            if "opaque" not in order:
                continue
            tensors = [kinds[kind](shape) for kind, shape in zip(order, shapes, strict=True)]
            case = (name, order)
            message = _error_of(function, *tensors, *args)
            assert message.startswith("TypeError") and "__torch_dispatch__" in message, (
                case,
                message,
            )
            _error_of(overload, *tensors, *args)
    # The graph of one dtype must not leave a cast behind for the next one.
    narrow = (torch.float32, torch.bfloat16, torch.complex64)
    for function in (torch_ops.sum2, lambda x: torch_ops.dot2(torch.ones_like(x), x)):
        for order in (*((dtype, torch.float64) for dtype in narrow), (torch.float64, *narrow)):
            torch.compiler.reset()
            compiled = torch.compile(function, backend="aot_eager")
            for dtype in order:
                message = _error_of(compiled, _OpaqueTensor((4,), dtype))
                assert message.startswith("TypeError"), (order, dtype, message)
    for dtype in (torch.float32, torch.bfloat16, torch.complex64):
        for view in (_OpaqueTensor((4,), dtype)[1:], _OpaqueTensor((3, 3), dtype).t()):
            assert _error_of(torch_ops.sum2, view).startswith("TypeError"), (dtype, view.shape)
    ops = torch.ops.rgsafemath
    for tensor in (_OpaqueTensor((4,))[1:], _OpaqueTensor((4,))[::2], _OpaqueTensor(square).t()):
        assert "null data pointer" in _error_of(ops.sum2, tensor)
    assert "null data pointer" in _error_of(ops.as_float64, _OpaqueTensor((3,)))


def _check_opaque_transforms() -> None:
    """An opaque operand raises inside ``torch.func`` too, in every dtype."""
    unary = {
        "sum2": torch_ops.sum2,
        "mean2": torch_ops.mean2_op,
        "repro_sum": torch_ops.repro_sum,
        "log_sum_exp": torch_ops.log_sum_exp,
        "erfcx": torch_ops.erfcx,
        "lambert_w0": torch_ops.lambert_w0,
        "log1mexp": torch_ops.log1mexp_op,
        "sigmoid": torch_ops.sigmoid_op,
        "log_sigmoid": torch_ops.log_sigmoid_op,
        "sum2_dim": lambda x: torch_ops.sum2_dim_op(x, 1, False),
        "mean2_dim": lambda x: torch_ops.mean2_dim_op(x, 0, False),
        "log_sum_exp_dim": lambda x: torch_ops.log_sum_exp_dim_op(x, 1, False),
        "log_softmax_dim": lambda x: torch_ops.log_softmax_dim_op(x, 1),
        "broadcast_dim": lambda x: torch_ops.broadcast_dim_op(x[:1], 0, 2),
    }
    binary = {
        "dot2": torch_ops.dot2,
        "repro_dot": torch_ops.repro_dot,
        "erfcx_deriv": torch_ops.erfcx_deriv,
        "mean2_by": lambda x, y: torch_ops.mean2_by_op(x, y[0, 0]),
        "dot2_dim": lambda x, y: torch_ops.dot2_dim_op(x, y, 0),
        "repro_dot_rows": torch_ops._repro_dot_rows_op,
        "ozaki2_matmul": torch_ops.ozaki2_matmul,
        "gemm_exact_residual": lambda x, y: torch_ops.gemm_exact_residual(x, y, y),
    }
    dtypes = (
        torch.float64,
        torch.float32,
        torch.float16,
        torch.bfloat16,
        torch.complex128,
        torch.complex64,
    )

    def grad_of(call):
        def total(*tensors):
            out = call(*tensors)
            return (out.real if out.is_complex() else out).sum()

        return torch.func.grad(total)

    def jvp_of(call, place):
        def run(opaque, *rest):
            pair = [torch.ones(3, 3, dtype=opaque.dtype)] * 2
            pair[place] = opaque
            return torch.func.jvp(call, (pair[0], *rest), (pair[1], *rest))

        return run

    square = (3, 3)
    for dtype in dtypes:
        ones = torch.ones(square, dtype=dtype)
        batch = torch.ones((2, *square), dtype=dtype)
        opaque = _OpaqueTensor(square, dtype)
        opaque_batch = _OpaqueTensor((2, *square), dtype)
        cases = [(name, call, (), ()) for name, call in unary.items()]
        cases += [(name, call, (ones,), (batch,)) for name, call in binary.items()]
        cases += [
            (f"{name} swapped", lambda x, y, call=call: call(y, x), (ones,), (batch,))
            for name, call in binary.items()
        ]
        for name, call, rest, rest_batch in cases:
            transforms = {
                "grad": (grad_of(call), opaque, rest),
                "vmap": (torch.func.vmap(call), opaque_batch, rest_batch),
                "vmap grad": (torch.func.vmap(grad_of(call)), opaque_batch, rest_batch),
                "jvp": (jvp_of(call, 0), opaque, rest),
                "jvp tangent": (jvp_of(call, 1), opaque, rest),
            }
            for transform, (run, first, others) in transforms.items():
                message = _error_of(run, first, *others)
                assert message.startswith("TypeError"), (dtype, name, transform, message)


def _check_wrapped_zero_tensors() -> None:
    """A ZeroTensor inside a subclass that unwraps is a tensor of zeros."""
    for dtype in (torch.float64, torch.float32, torch.complex128):
        zeros = torch._efficientzerotensor((2, 3), dtype=dtype)
        ones = torch.ones((2, 3), dtype=dtype)
        wrapped = _UnwrapTensor(zeros)
        calls = {
            "repro_sum": (torch_ops.repro_sum(wrapped), 0.0),
            "sum2": (torch_ops.sum2(wrapped), 0.0),
            "dot2": (torch_ops.dot2(wrapped, _UnwrapTensor(ones)), 0.0),
            "repro_dot": (torch_ops.repro_dot(wrapped, wrapped), 0.0),
            "repro_dot_rows": (torch_ops._repro_dot_rows_op(wrapped, _UnwrapTensor(ones)), 0.0),
        }
        if not dtype.is_complex:
            calls["sum2_dim"] = (torch_ops.sum2_dim_op(wrapped, 1, False), 0.0)
            calls["mean2"] = (torch_ops.mean2_op(wrapped), 0.0)
            calls["erfcx"] = (torch_ops.erfcx(wrapped), 1.0)
        for name, (got, expected) in calls.items():
            assert isinstance(got, _UnwrapTensor), (name, dtype)
            assert torch.all(got.elem == expected), (name, dtype, got.elem)


def _check_sharded_zero_tensors() -> None:
    """A ZeroTensor inside a DTensor is a tensor of zeros, and a trace of one casts it
    with ``as_float64``. Inductor would read the null pointer in a plain cast."""
    import torch.distributed as dist
    from torch._dynamo.backends.common import aot_autograd
    from torch.distributed.device_mesh import DeviceMesh
    from torch.distributed.tensor import DTensor, Replicate, Shard

    dist.init_process_group("gloo", store=dist.HashStore(), rank=0, world_size=1)
    mesh = DeviceMesh("cpu", [0])
    ops = {
        "sum2": (torch_ops.sum2, 0.0),
        "mean2": (torch_ops.mean2_op, 0.0),
        "dot2": (lambda x: torch_ops.dot2(x, x), 0.0),
        "erfcx": (torch_ops.erfcx, 1.0),
        "sum2_dim": (lambda x: torch_ops.sum2_dim_op(x, 1, False), 0.0),
    }
    for dtype, placement in itertools.product(
        (torch.float64, torch.float32, torch.bfloat16), (Replicate(), Shard(0))
    ):
        zeros = torch._efficientzerotensor((2, 3), dtype=dtype)
        sharded = DTensor.from_local(zeros, mesh, [placement], run_check=False)
        for name, (call, expected) in ops.items():
            got = call(sharded).full_tensor()
            assert torch.all(got == expected), (name, dtype, placement, got)

    traced = []

    def record(graph, _inputs):
        traced.extend(str(node.target) for node in graph.graph.nodes)
        return graph

    zeros = torch._efficientzerotensor((2, 3), dtype=torch.float32)
    sharded = DTensor.from_local(zeros, mesh, [Replicate()], run_check=False)
    for name, (call, expected) in ops.items():
        traced.clear()
        got = torch.compile(call, backend=aot_autograd(fw_compiler=record))(sharded)
        assert torch.all(got.full_tensor() == expected), (name, got)
        assert "rgsafemath.as_float64.default" in traced, (name, traced)
    dist.destroy_process_group()


def main() -> None:
    assert torch_ops.stable_library_loaded()
    _check_opaque_operands()
    _check_opaque_transforms()
    _check_wrapped_zero_tensors()
    _check_sharded_zero_tensors()
    values = torch.tensor([1.0e16, 1.0, -1.0e16, 2.0], dtype=torch.float64)
    wrapped = _UnwrapTensor(values)
    got = torch_ops.repro_sum(wrapped)
    assert isinstance(got, _UnwrapTensor)
    assert got.elem.item() == 3.0
    overload = torch.ops.rgsafemath.repro_sum(wrapped)
    assert isinstance(overload, _UnwrapTensor)
    assert overload.elem.view(torch.int64).item() == got.elem.view(torch.int64).item()

    def public(tensor: torch.Tensor) -> torch.Tensor:
        return torch_ops.repro_sum(tensor)

    compiled = torch.compile(public, fullgraph=True)(values)
    compiled_op = torch.compile(torch.ops.rgsafemath.repro_sum, fullgraph=True)(values)
    assert compiled.view(torch.int64).item() == compiled_op.view(torch.int64).item()

    base = torch.tensor([1.0, 2.0, 3.0], dtype=torch.float64, requires_grad=True)
    negated = torch.ops.aten._neg_view(base)
    assert torch.is_neg(negated)
    negated_sum = torch_ops.repro_sum(negated)
    assert negated_sum.item() == -6.0
    negated_sum.backward()
    assert torch.equal(base.grad, -torch.ones_like(base))

    zeros = torch._efficientzerotensor(5, dtype=torch.float64)
    assert zeros.data_ptr() == 0
    assert torch_ops.repro_sum(zeros).item() == 0.0
    assert torch_ops.sum2(zeros).item() == 0.0
    assert torch_ops.repro_sum(torch.ops.aten._neg_view(zeros)).view(torch.int64).item() == 0
    assert torch.equal(
        torch_ops.erfcx(torch._efficientzerotensor(3, dtype=torch.float32)), torch.ones(3)
    )
    nan = torch.tensor([float("nan"), 1.0, 2.0, 3.0, 4.0], dtype=torch.float64)
    assert torch.isnan(torch_ops.dot2(zeros, nan)).item()
    dense = torch.zeros(4, dtype=torch.float64)
    zero_lse = torch._efficientzerotensor(4, dtype=torch.float64)
    assert torch_ops.log_sum_exp(zero_lse).item() == torch_ops.log_sum_exp(dense).item()

    rows = torch.tensor([[1.0e16, 1.0, -1.0e16], [2.0, 3.0, 4.0]], dtype=torch.float64)
    wrapped_rows = _UnwrapTensor(rows)
    reduced = torch_ops.sum2_dim_op(wrapped_rows, -1, False)
    assert isinstance(reduced, _UnwrapTensor)
    assert reduced.elem.tolist() == [1.0, 9.0]
    direct = torch.ops.rgsafemath.sum2_dim(rows, -1, False)
    assert direct.tolist() == torch_ops.sum2_dim_op(rows, -1, False).tolist()
    simple = torch.tensor([[1.0, 2.0, 3.0], [3.0, 4.0, 5.0]], dtype=torch.float64)
    assert torch_ops.mean2_dim_op(simple, -1, False).tolist() == [2.0, 4.0]
    assert (
        torch_ops.mean2_by_op(simple.reshape(-1), torch.tensor(6.0, dtype=torch.float64)).item()
        == 3.0
    )
    assert torch_ops.log_sum_exp_dim_op(simple, -1, False).shape == (2,)
    zero_rows = torch._efficientzerotensor((2, 3), dtype=torch.float64)
    assert torch_ops.sum2_dim_op(zero_rows, -1, False).tolist() == [0.0, 0.0]
    assert torch_ops.mean2_dim_op(zero_rows, 1, True).tolist() == [[0.0], [0.0]]
    grad_rows = torch._efficientzerotensor((2, 3), dtype=torch.float64, requires_grad=True)
    grad_out = torch_ops.sum2_dim_op(grad_rows, -1, False)
    assert grad_out.grad_fn is not None
    grad_out.sum().backward()
    assert torch.equal(grad_rows.grad, torch.ones_like(grad_rows))
    other = torch.tensor([[1.0, 0.0, 1.0], [0.0, 1.0, 0.0]], dtype=torch.float64)
    assert torch_ops.dot2_dim_op(rows, other, -1).tolist() == [0.0, 3.0]
    softmax = torch_ops.log_softmax_dim_op(simple, -1)
    assert softmax.shape == simple.shape
    assert softmax.is_contiguous()
    assert torch.allclose(torch.exp(softmax).sum(-1), torch.ones(2, dtype=torch.float64))

    mean_values = torch.tensor([1.0, 3.0], dtype=torch.float64)
    wrapped_mean = _UnwrapTensor(mean_values)
    wrapped_got = torch_ops.mean2_op(wrapped_mean)
    assert isinstance(wrapped_got, _UnwrapTensor)
    assert wrapped_got.elem.item() == 2.0
    direct_mean = torch.ops.rgsafemath.mean2(mean_values)
    public_mean = torch_ops.mean2_op(mean_values)
    assert direct_mean.view(torch.int64).item() == public_mean.view(torch.int64).item()

    mean_base = torch.tensor([1.0, 2.0, 3.0], dtype=torch.float64, requires_grad=True)
    mean_neg = torch.ops.aten._neg_view(mean_base)
    assert torch.is_neg(mean_neg)
    mean_out = torch_ops.mean2_op(mean_neg)
    assert mean_out.item() == -2.0
    mean_out.backward()
    assert torch.equal(mean_base.grad, -torch.ones_like(mean_base) / 3)

    mean_zeros = torch._efficientzerotensor(4, dtype=torch.float64)
    assert mean_zeros.data_ptr() == 0
    assert torch_ops.mean2_op(mean_zeros).item() == 0.0
    assert torch_ops.mean2_op(torch.ops.aten._neg_view(mean_zeros)).item() == 0.0

    log_base = torch.tensor([-1.0, -2.0], dtype=torch.float64, requires_grad=True)
    log_view = torch.ops.aten._neg_view(log_base)
    assert torch.is_neg(log_view)
    log_out = torch_ops.log1mexp_op(log_view)
    direct_log = torch.ops.rgsafemath.log1mexp(log_view.resolve_neg())
    assert torch.equal(log_out, direct_log)
    log_out.sum().backward()
    assert log_base.grad is not None
    assert torch.all(log_base.grad < 0)

    log_zeros = torch._efficientzerotensor(3, dtype=torch.float64)
    assert log_zeros.data_ptr() == 0
    assert torch.equal(torch_ops.log1mexp_op(log_zeros), torch.full((3,), float("-inf")))
    print("stable-wrapper worker ok")


if __name__ == "__main__":
    main()
