"""Forward, backward, fake, and vmap of mean2 and log1mexp, and infinite sums.

``test_mean2_log1mexp.py`` starts this process with and without
``RGSAFEMATH_STABLE_LIB``, because the library is loaded at import.
"""

from __future__ import annotations

import math
import os
import subprocess
import sys
import tempfile
import warnings

import numpy as np
import rgsafemath as sm
import torch
from rgsafemath import torch_ops
from torch._dynamo.backends.common import aot_autograd
from torch._subclasses.fake_tensor import FakeTensorMode

_RAW = torch.ops.rgsafemath
_MEAN2 = (torch_ops.mean2_op, _RAW.mean2)
_LOG1MEXP = (torch_ops.log1mexp_op, _RAW.log1mexp)


def _forward() -> None:
    values = torch.tensor([1.0e16, 1.0, -1.0e16, 2.0], dtype=torch.float64)
    exponent = torch.tensor([[1.0e-20, 0.5], [1.0, 40.0]], dtype=torch.float64)
    for op in _MEAN2:
        assert op(values).item() == 0.75
        assert torch.equal(op(values), torch_ops._mean2_kernel(values))
        assert op(torch.ops.aten._neg_view(values)).item() == -0.75
    for op in _LOG1MEXP:
        assert torch.equal(op(exponent), torch_ops._log1mexp_kernel(exponent))
        assert math.isclose(op(exponent)[1, 0].item(), math.log(-math.expm1(-1.0)), rel_tol=1e-15)
        assert torch.equal(op(torch.ops.aten._neg_view(-exponent)), op(exponent))
        single = exponent.float()
        scalar = [sm.log1mexp(value) for value in single.reshape(-1).tolist()]
        assert op(single).reshape(-1).tolist() == scalar and op(single).dtype == torch.float64
        assert torch.equal(op(exponent.T), op(exponent).T)
        assert op(exponent[1, 0]).shape == () and op(exponent[:0]).shape == (0, 2)
    long = np.linspace(-2.0, 40.0, 8192)
    long[0] = 0.0
    long[1] = np.nan
    long[2] = np.inf
    long[3] = -1.0
    long[4096] = 45.0
    long[-1] = 1e-20
    batched = sm.log1mexp_slice(long)
    for index in range(0, long.size, 512):
        value = float(long[index])
        assert np.float64(batched[index]).view(np.uint64) == np.float64(sm.log1mexp(value)).view(
            np.uint64
        )
    # Compare the whole buffer, not only a stride.
    scalar_bits = np.array(
        [np.float64(sm.log1mexp(float(value))).view(np.uint64) for value in long]
    )
    assert np.array_equal(batched.view(np.uint64), scalar_bits)
    # Long enough for several threads, and past both ends of the vector range.
    long = np.concatenate([np.geomspace(1e-310, 800.0, 40_000), [0.0, -1.0, math.inf, math.nan]])
    scalar = np.array([sm.log1mexp(value) for value in long]).view(np.uint64)
    for op in _LOG1MEXP:
        assert np.array_equal(op(torch.from_numpy(long)).numpy().view(np.uint64), scalar)
    assert torch_ops.mean2_op(values.float()).dtype == torch.float64
    zeros = torch._efficientzerotensor(4, dtype=torch.float64)
    assert torch_ops.mean2_op(zeros).item() == 0.0
    # An empty mean has the bits of the default NaN, for a structural zero too.
    empty_bits = np.float64(math.nan).view(np.uint64)
    for empty in (values[:0], zeros[:0], torch._efficientzerotensor(0, dtype=torch.float64)):
        zero = torch.tensor(0.0, dtype=torch.float64)
        means = [op(empty) for op in _MEAN2]
        means += [torch_ops.mean2_dim_op(empty, 0, False), torch_ops.mean2_by_op(empty, zero)]
        for mean in means:
            assert mean.numpy().view(np.uint64) == empty_bits


def _backward() -> None:
    for op in _MEAN2:
        leaf = torch.tensor([1.0, 2.0, 4.0, 5.0], dtype=torch.float64, requires_grad=True)
        op(leaf).backward()
        assert torch.equal(leaf.grad, torch.full_like(leaf, 0.25))
        assert torch.autograd.gradcheck(op, (leaf,))
    for op in _LOG1MEXP:
        leaf = torch.tensor([0.25, 1.0, 3.0], dtype=torch.float64, requires_grad=True)
        op(leaf).sum().backward()
        assert torch.equal(leaf.grad, 1.0 / torch.expm1(leaf.detach()))
        assert torch.autograd.gradcheck(op, (leaf,))


def _fake() -> None:
    with FakeTensorMode():
        rows = torch.empty(3, 4, dtype=torch.float64)
        for op in _MEAN2:
            assert op(rows).shape == () and op(rows).dtype == torch.float64
        for op in _LOG1MEXP:
            assert op(rows).shape == (3, 4) and op(rows).dtype == torch.float64


def _vmap() -> None:
    rows = torch.tensor([[1.0e16, 1.0, -1.0e16, 2.0], [1.0, 2.0, 3.0, 4.0]], dtype=torch.float64)
    for op in _MEAN2:
        assert torch.vmap(op)(rows).tolist() == [0.75, 2.5]
        assert torch.vmap(op, in_dims=1)(rows.T).tolist() == [0.75, 2.5]
        grads = torch.vmap(torch.func.grad(op))(rows)
        assert torch.equal(grads, torch.full_like(rows, 0.25))
    exponent = rows.abs()
    for op in _LOG1MEXP:
        assert torch.equal(torch.vmap(op)(exponent), op(exponent))


def _infinite() -> None:
    inf = math.inf
    for op in (torch_ops.sum2_op, _RAW.sum2, *_MEAN2):
        # Lengths on both sides of every lane width and of the parallel split.
        for size in (1, 2, 3, 7, 8, 9, 31, 33, 257, 5000, 200_000):
            for at in {0, size // 2, size - 1}:
                values = torch.ones(size, dtype=torch.float64)
                values[at] = inf
                assert op(values).item() == inf
                assert op(-values).item() == -inf
                if size > 1:
                    other = (at + 1) % size
                    values[other] = inf
                    assert op(values).item() == inf
                    values[other] = -inf
                    assert math.isnan(op(values).item())
                    values[other] = math.nan
                    assert math.isnan(op(values).item())
        assert math.isnan(op(torch.tensor([1.0, math.nan], dtype=torch.float64)).item())
    rows = torch.tensor(
        [[1.0, inf, 2.0], [1.0, -inf, 2.0], [inf, -inf, 0.0], [math.nan, inf, 0.0]],
        dtype=torch.float64,
    )
    for op in (torch_ops.sum2_dim_op, torch_ops.mean2_dim_op):
        for got in (op(rows, -1, False), op(rows.T.contiguous(), 0, False)):
            assert got[:2].tolist() == [inf, -inf]
            assert got[2:].isnan().all()
    count = torch.tensor(2.0, dtype=torch.float64)
    assert torch_ops.mean2_by_op(rows[0], count).item() == inf
    assert torch_ops.mean2_by_op(rows[1], count).item() == -inf
    assert math.isnan(torch_ops.mean2_by_op(rows[2], count).item())


def _tagged() -> None:
    for op in (_RAW.mean2, _RAW.log1mexp, _RAW.sum2):
        assert torch.Tag.pt2_compliant_tag in op.default.tags, op


def _compiled_inductor_narrow() -> None:
    """Inductor must not load a narrower ZeroTensor. A dense tensor still matches.

    The default backend fuses a dtype cast into a vectorized load. That load
    faults on a ZeroTensor null pointer unless the trace retraces onto the
    short-circuit. A second dense call must reuse the fused graph.
    """
    sample = torch.tensor([0.5, 1.0, 2.0])
    for name in ("sum2", "mean2", "log1mexp"):
        op = getattr(torch_ops, f"{name}_op")
        torch._dynamo.reset()
        compiled = torch.compile(op, fullgraph=True, backend="inductor")
        assert torch.equal(compiled(sample), op(sample)), name
        zeros = torch._efficientzerotensor(sample.shape)
        assert zeros.data_ptr() == 0
        assert torch.equal(compiled(zeros), op(torch.zeros_like(sample))), name
        assert zeros.data_ptr() == 0
        assert torch.equal(compiled(sample), op(sample)), name
    nan = torch.tensor([float("nan"), 1.0])
    left = torch._efficientzerotensor(nan.shape)
    torch._dynamo.reset()
    compiled_dot = torch.compile(torch_ops.dot2_op, fullgraph=True, backend="inductor")
    assert math.isnan(compiled_dot(left, nan).item())
    assert left.data_ptr() == 0
    wide = sample.to(dtype=torch.float64)
    torch._dynamo.reset()
    compiled_sum = torch.compile(torch_ops.sum2_op, fullgraph=True, backend="inductor")
    wide_zero = torch._efficientzerotensor(wide.shape, dtype=wide.dtype)
    assert compiled_sum(wide_zero).item() == 0.0
    assert wide_zero.data_ptr() == 0
    assert torch.equal(compiled_sum(wide), torch_ops.sum2_op(wide))
    torch._dynamo.reset()
    compiled_lse = torch.compile(torch_ops.log_sum_exp_op, fullgraph=True, backend="inductor")
    lse_zero = torch._efficientzerotensor(sample.shape)
    eager_lse = torch_ops.log_sum_exp_op(torch.zeros_like(sample))
    assert torch.equal(compiled_lse(lse_zero), eager_lse)
    assert lse_zero.data_ptr() == 0


def _copied_in(x: torch.Tensor) -> torch.Tensor:
    base = torch.zeros(x.shape)
    base[:].copy_(x)
    return base


def _fused_casts() -> None:
    """A trace casts opaquely only where the tensor can be a ZeroTensor.

    An export keeps ops, such as ``stack``, that later decompose into the operand.
    """
    functional = torch.nn.functional
    other = torch.tensor([[1.0, 0.5, 2.0], [0.25, 3.0, 1.0]])
    fused = {
        "difference": lambda x: (x - other) ** 2,
        "scaled": lambda x: 0.5 * x,
        "view": lambda x: x.exp().T[1:],
        "square": lambda x: x * x,
        "exp": lambda x: x.exp(),
        "joined": lambda x: torch.cat((x, other)),
        "repeated": lambda x: torch.cat((x, x)),
        "all_empty": lambda x: torch.cat((x[:, :0], x[:, :0]), dim=1),
        "joined_past_empty": lambda x: torch.cat((x, x[:, :0], other), dim=1),
        "joined_negative": lambda x: torch.cat((x, other), dim=-1),
        "stacked": lambda x: torch.stack((x, other)),
        "mse_loss": lambda x: functional.mse_loss(x, other, reduction="none"),
        "huber_loss": lambda x: functional.huber_loss(x, other, reduction="none"),
        "bce": lambda x: functional.binary_cross_entropy_with_logits(x, other, reduction="none"),
        "softplus": functional.softplus,
        "logsigmoid": functional.logsigmoid,
        "softmax": lambda x: x.softmax(-1),
        "reflected": lambda x: 1.0 - x,
        "masked": lambda x: x.masked_fill(other > 1.0, 0.0),
    }
    opaque = {
        "input": lambda x: x,
        "round_trip": lambda x: x.double().float(),
        "conj_physical": lambda x: torch.conj_physical(x),
        "view": lambda x: x.T[1:],
        "clone": lambda x: x.clone(),
        "contiguous": lambda x: x.T.contiguous(),
        "plus_zero": lambda x: x + 0,
        "zero_plus": lambda x: 0 + x,
        "minus_zero": lambda x: x - 0,
        "times_one": lambda x: x * 1.0,
        "one_times": lambda x: 1 * x,
        "over_one": lambda x: x / 1,
        "plus_zeros": lambda x: x + torch.zeros_like(x),
        "times_ones": lambda x: torch.ones_like(x) * x,
        "times_full": lambda x: x * torch.full((2, 3), 1.0),
        "times_new_ones": lambda x: x * x.new_ones(2, 3),
        "attribute": lambda x: other + x.new_zeros(2, 3),
        "pad": lambda x: functional.pad(x, (0, 0)),
        "stack_of_one": lambda x: torch.stack((x,)),
        "cat_empty": lambda x: torch.cat((x, x[:, :0]), dim=1),
        "cat_empty_negative": lambda x: torch.cat((x, x[:, :0]), dim=-1),
        "cat_naughty": lambda x: torch.cat((x, torch.empty(0), x[:, :0]), dim=1),
        "rot90": lambda x: torch.rot90(x, 0, (0, 1)),
        "pixel_shuffle": lambda x: functional.pixel_shuffle(x[None], 1),
        "channel_shuffle": lambda x: torch.channel_shuffle(x[None], 1),
        "dropout": lambda x: torch.native_dropout(x, 0.0, False)[0],
        "split": lambda x: torch.unsafe_split(x, 1)[1],
        "copied_in": _copied_in,
        "complex": lambda x: (torch.complex(x, x) * 2.0).real,
    }
    for cases, want in ((fused, 0), (opaque, 1)):
        for name, make in cases.items():

            class Call(torch.nn.Module):
                def forward(self, x: torch.Tensor, make=make) -> torch.Tensor:
                    return torch_ops.sum2_op(make(x)) + 1.0

            targets: list[str] = []

            def record(module, _inputs, targets=targets):
                targets.extend(str(node.target) for node in module.graph.nodes)
                return module

            torch._dynamo.reset()
            torch.compile(Call(), fullgraph=True, backend=aot_autograd(fw_compiler=record))(other)
            assert sum("as_float64" in target for target in targets) == want, name
            program = torch.export.export(Call(), (other,), strict=False)
            targets = [str(node.target) for node in program.graph.nodes]
            assert sum("as_float64" in target for target in targets) == want, name


def _compiled_zero_calls() -> None:
    """A ZeroTensor passes through every call shape, not only a full reduction.

    Dynamo reads a public op at the root of the graph. Inside a larger function
    the op body sees fake tensors, which do not say that the input is a
    ZeroTensor. A tensor that requires grad takes a third path.
    """
    dense = torch.tensor([[0.5, 1.0, 2.0], [3.0, 0.25, 1.5]])
    count = torch.tensor(2.0)
    calls = {
        "sum2_dim": lambda x: torch_ops.sum2_dim_op(x, -1, False),
        "mean2_dim": lambda x: torch_ops.mean2_dim_op(x, -1, True),
        "log_sum_exp_dim": lambda x: torch_ops.log_sum_exp_dim_op(x, 0, False),
        "log_softmax_dim": lambda x: torch_ops.log_softmax_dim_op(x, -1),
        "dot2_dim": lambda x: torch_ops.dot2_dim_op(x, x, -1),
        "mean2_by": lambda x: torch_ops.mean2_by_op(x, count),
        "sum2": lambda x: torch_ops.sum2_op(x) + 1.0,
        "transposed": lambda x: torch_ops.sum2_dim_op(x.T, -1, False) + 1.0,
        "row": lambda x: torch_ops.sum2_op(x[1]) + 1.0,
        "clone": lambda x: torch_ops.sum2_op(x.clone()) + 1.0,
        "times_one": lambda x: torch_ops.sum2_op(x * 1.0) + 1.0,
        "times_ones": lambda x: torch_ops.sum2_op(x * torch.ones_like(x)) + 1.0,
        "cat_of_one": lambda x: torch_ops.sum2_op(torch.cat((x,))) + 1.0,
        "round_trip": lambda x: torch_ops.sum2_op(x.double().float()) + 1.0,
        "times_new_ones": lambda x: torch_ops.sum2_op(x * x.new_ones(2, 3)) + 1.0,
        "copied_in": lambda x: torch_ops.sum2_op(_copied_in(x)) + 1.0,
        "log1mexp": lambda x: torch.exp(torch_ops.log1mexp_op(x)),
        "log_sum_exp": lambda x: 2.0 * torch_ops.log_sum_exp_op(x),
    }
    for name, call in calls.items():
        torch._dynamo.reset()
        compiled = torch.compile(call, fullgraph=True, backend="inductor")
        for values in (dense, torch._efficientzerotensor(dense.shape), dense):
            plain = torch.zeros_like(dense) if values._is_zerotensor() else values
            assert torch.equal(compiled(values), call(plain)), name
    pair = torch.complex(dense, -dense)
    for dtype in (torch.complex64, torch.complex128):
        values, zeros = pair.to(dtype), torch._efficientzerotensor(pair.shape, dtype=dtype)
        for call in (
            lambda x: 2.0 * torch_ops.sum2_op(x),
            lambda x: 2.0 * torch_ops.dot2_op(x, x),
            lambda x: 2.0 * torch_ops.sum2_op(x * x),
            lambda x: 2.0 * torch_ops.sum2_op((x / 2.0).real),
        ):
            torch._dynamo.reset()
            compiled = torch.compile(call, fullgraph=True, backend="inductor")
            assert torch.equal(compiled(values), call(values)), dtype
            assert torch.equal(compiled(zeros), call(torch.zeros_like(values))), dtype
    for name, options in {"sum2": (), "mean2": (), "sum2_dim": (-1, False)}.items():
        op = getattr(torch_ops, f"{name}_op")
        torch._dynamo.reset()
        compiled = torch.compile(op, fullgraph=True, backend="inductor")
        grads = []
        for function, leaf in (
            (compiled, torch._efficientzerotensor(dense.shape)),
            (op, torch.zeros_like(dense)),
        ):
            leaf.requires_grad_()
            function(leaf, *options).sum().backward()
            grads.append(leaf.grad)
        assert torch.equal(*grads), name
    torch._dynamo.reset()
    op = torch_ops.log_sum_exp_op
    compiled = torch.compile(op, fullgraph=True, backend="inductor", dynamic=True)
    for size in (3, 5, 7):
        assert torch.equal(compiled(torch._efficientzerotensor((size,))), op(torch.zeros(size)))


def _opaque_cast() -> None:
    """The cast of a trace is ``Tensor.to`` with a derivative at every level."""
    cast = _RAW.as_float64
    values = torch.tensor([0.5, 1.0, 2.0])
    zeros = torch._efficientzerotensor(values.shape)
    assert torch.equal(cast(zeros), torch.zeros(3, dtype=torch.float64))
    for dtype in (torch.float32, torch.bfloat16, torch.float64):
        assert torch.equal(cast(values.to(dtype)), values.double())
    grid = torch.tensor([[0.5, 1.0], [2.0, 3.0]])
    for dtype in (torch.float32, torch.float64):
        turned = cast(grid.to(dtype).T)
        assert turned.is_contiguous() and torch.equal(turned, grid.T.double())
    with FakeTensorMode():
        fake = cast(torch.empty(3, 4))
        assert fake.shape == (3, 4) and fake.dtype == torch.float64

    def cube(convert):
        return lambda x: (convert(x) ** 3).sum()

    func = torch.func
    for transform in (
        func.grad,
        func.hessian,
        lambda f: func.jacrev(func.jacrev(f)),
        lambda f: func.jacfwd(func.grad(f)),
        lambda f: lambda x: func.jvp(f, (x,), (torch.ones_like(x),))[1],
    ):
        got, want = (transform(cube(c))(values) for c in (cast, torch.Tensor.double))
        assert torch.equal(got, want)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        rows = torch.vmap(cast)(values.expand(2, 3))
    assert torch.equal(rows, values.double().expand(2, 3))


def _aoti_narrow_zero() -> None:
    """A package traced on a dense float32 tensor must not load a ZeroTensor."""

    class Call(torch.nn.Module):
        def __init__(self, function) -> None:
            super().__init__()
            self.function = function

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.function(x)

    sample = torch.tensor([0.5, 1.0, 2.0])
    calls = {name: getattr(torch_ops, f"{name}_op") for name in ("sum2", "mean2", "log1mexp")}
    calls["sum2_dim"] = lambda x: torch_ops.sum2_dim_op(x, 0, True)
    calls["cat_empty"] = lambda x: torch_ops.sum2_op(torch.cat((x, x[:0]))) + 1.0
    calls["cat_empty_negative"] = lambda x: torch_ops.sum2_op(torch.cat((x, x[:0]), dim=-1)) + 1.0
    calls["cat_naughty"] = lambda x: torch_ops.sum2_op(torch.cat((x, x.new_empty(0), x[:0]))) + 1.0
    with tempfile.TemporaryDirectory() as folder:
        for name, call in calls.items():
            program = torch.export.export(Call(call), (sample,), strict=False)
            path = torch._inductor.aoti_compile_and_package(
                program.run_decompositions(),
                package_path=os.path.join(folder, f"{name}.pt2"),
            )
            runner = torch._inductor.aoti_load_package(path)
            zeros = torch._efficientzerotensor(sample.shape)
            assert zeros.data_ptr() == 0
            assert torch.equal(runner(sample), call(sample)), name
            assert torch.equal(runner(zeros), call(torch.zeros_like(sample))), name
        if torch_ops.stable_library_loaded():
            _library_only(os.path.join(folder, "sum2.pt2"))


def _library_only(path: str) -> None:
    """A package needs the C++ library and nothing from the Python package."""
    script = """
import os, sys, torch
torch.ops.load_library(os.environ["RGSAFEMATH_STABLE_LIB"])
runner = torch._inductor.aoti_load_package(sys.argv[1])
assert runner(torch.tensor([0.5, 1.0, 2.0])).item() == 3.5
assert runner(torch._efficientzerotensor((3,))).item() == 0.0
assert "rgsafemath" not in sys.modules
"""
    done = subprocess.run([sys.executable, "-c", script, path], capture_output=True, text=True)
    assert done.returncode == 0, done.stderr


def _compiled() -> None:
    """A public function can be the root of a full graph, also for a ZeroTensor."""
    values = torch.tensor([0.5, 1.0, 2.0], dtype=torch.float64)
    square = torch.tensor([[0.5, 1.0], [2.0, -1.0]], dtype=torch.float64)
    cases = [(op, (values,)) for op in (_RAW.mean2, _RAW.log1mexp)]
    for name in ("sum2", "repro_sum", "mean2", "log1mexp", "erfcx", "lambert_w0", "log_sum_exp"):
        cases.append((getattr(torch_ops, f"{name}_op"), (values,)))
    for name in ("dot2", "repro_dot", "erfcx_deriv"):
        cases.append((getattr(torch_ops, f"{name}_op"), (values, values)))
    cases.append((torch_ops.ozaki2_matmul_op, (square, square)))
    cases.append((torch_ops.gemm_exact_residual_op, (square, square, square)))
    for op, args in cases:
        torch._dynamo.reset()
        compiled = torch.compile(op, fullgraph=True, backend="aot_eager")
        assert torch.equal(compiled(*args), op(*args)), op
        zeros = [torch._efficientzerotensor(arg.shape, dtype=arg.dtype) for arg in args]
        assert torch.equal(compiled(*zeros), op(*(torch.zeros_like(arg) for arg in args))), op


def main() -> None:
    stable = bool(os.environ.get("RGSAFEMATH_STABLE_LIB"))
    assert torch_ops.stable_library_loaded() is stable
    _forward()
    _backward()
    _fake()
    _vmap()
    _infinite()
    _tagged()
    _compiled()
    _compiled_inductor_narrow()
    _compiled_zero_calls()
    if stable:
        _opaque_cast()
        _fused_casts()
    _aoti_narrow_zero()
    print(f"mean2 log1mexp worker ok stable={int(stable)}")


if __name__ == "__main__":
    main()
