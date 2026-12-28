"""Eager, func, and AOTI checks for the optional stable-ABI library.

Run in a fresh interpreter with ``RGSAFEMATH_STABLE_LIB`` set.
The parent pytest process has already imported the Python custom ops.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

import rgsafemath as sm
from rgsafemath import torch_ops


def _bits(got: torch.Tensor, ref: torch.Tensor) -> None:
    assert got.dtype == ref.dtype, (got.dtype, ref.dtype)
    assert got.shape == ref.shape, (got.shape, ref.shape)
    left = got.detach().contiguous().view(torch.int64).reshape(-1)
    right = ref.detach().contiguous().view(torch.int64).reshape(-1)
    assert torch.equal(left, right)


def _f64(values: list[float]) -> torch.Tensor:
    return torch.tensor(values, dtype=torch.float64)


def check_linked_kernels() -> None:
    """Match the loaded library to its build and call its registered operators."""
    assert torch_ops.stable_library_loaded()
    library = torch_ops.stable_library_path()
    assert library is not None
    report = json.loads(Path(library).with_name("build-report.json").read_text(encoding="utf-8"))
    assert report["cuda_linked"] is report["cuda_object_compiled"]
    assert torch_ops.stable_cuda_compiled() is report["cuda_linked"]
    if report["cuda_linked"]:
        assert len(report["cuda_symbols"]) == 6
        assert torch.cuda.is_available()
        ops = torch.ops.rgsafemath
        x = _f64([1.0e16, 1.0, -1.0e16, 2.0])
        y = _f64([1.0, 2.0, 1.0, 0.5])
        z = _f64([0.0, -0.0])
        cases = (
            (ops.repro_sum, (x,)),
            (ops.sum2, (x,)),
            (ops.repro_dot, (x, y)),
            (ops.dot2, (x, y)),
            (ops.erfcx, (z,)),
            (ops.erfcx_deriv, (z, ops.erfcx(z))),
        )
        stream = torch.cuda.Stream()
        with torch.cuda.stream(stream):
            results = [op(*(v.to("cuda") for v in args)) for op, args in cases]
        stream.synchronize()
        for (op, args), result in zip(cases, results, strict=True):
            assert result.is_cuda
            _bits(result.cpu(), op(*args))
        print("stable-abi CUDA operators ok")


def check_eager() -> None:
    cancel = _f64([1.0e16, 1.0, -1.0e16, 2.0])
    summed = torch_ops.repro_sum(cancel)
    assert summed.dtype == torch.float64
    assert float(summed) == 3.0
    assert float(torch_ops.sum2(cancel)) == 3.0
    widened = torch_ops.sum2(cancel.to(dtype=torch.float32))
    assert widened.dtype == torch.float64
    assert float(widened) == 3.0
    try:
        torch.ops.rgsafemath.sum2(cancel.to(dtype=torch.float32))
    except RuntimeError as exc:
        assert "float64" in str(exc)
    else:
        raise AssertionError("raw float32 sum2 did not raise")
    bits = cancel.to(dtype=torch.bfloat16)
    bf = torch_ops.sum2(bits)
    ref_bf = sm.sum_bf16(bits.contiguous().view(torch.uint16).numpy())
    assert bf.dtype == torch.float64
    assert float(bf) == float(ref_bf)
    raw_bf = torch.ops.rgsafemath.sum2(bits)
    assert raw_bf.dtype == torch.float64
    assert float(raw_bf) == float(ref_bf)
    raw_repro = torch.ops.rgsafemath.repro_sum(bits)
    assert raw_repro.dtype == torch.float64
    ref_repro = sm.repro_sum_bf16(bits.contiguous().view(torch.uint16).numpy())
    assert float(raw_repro) == float(ref_repro)
    try:
        torch.ops.rgsafemath.dot2(bits, bits)
    except RuntimeError as exc:
        assert "float64" in str(exc)
    else:
        raise AssertionError("raw bfloat16 dot2 did not raise")
    half = torch.tensor([65504.0, 65504.0], dtype=torch.float16)
    wide_half = torch_ops.sum2(half)
    assert wide_half.dtype == torch.float64
    assert float(wide_half) == 131008.0
    other = _f64([0.5, -0.25, 4.0, 8.0])
    dot_ref = float(sm.dot2(cancel.numpy(), other.numpy()))
    assert float(torch_ops.dot2(cancel, other)) == dot_ref
    assert float(torch_ops.repro_dot(cancel, other)) == float(
        sm.repro_dot(cancel.numpy(), other.numpy())
    )
    x = _f64([-1.0, 0.0, 0.5, 12.5])
    _bits(torch_ops.erfcx(x), torch.from_numpy(np.asarray(sm.erfcx_certified_slice(x.numpy()))))
    y = torch_ops.erfcx(x)
    deriv = torch_ops.erfcx_deriv(x, y)
    ref_d = torch.from_numpy(sm.erfcx_deriv_slice(x.numpy(), y.detach().numpy()))
    _bits(deriv, ref_d)
    z = _f64([0.0, 0.5, 1.0])
    lambert = torch.tensor([sm.lambert_w0_certified(float(v)) for v in z], dtype=torch.float64)
    _bits(torch_ops.lambert_w0(z), lambert)
    lse = _f64([1.0, 2.0, 3.0])
    assert float(torch_ops.log_sum_exp(lse)) == float(sm.log_sum_exp_certified(lse.numpy()))
    a = torch.tensor([[1.0, 2.0], [3.0, 4.0]], dtype=torch.float64)
    b = torch.tensor([[5.0, 6.0], [7.0, 8.0]], dtype=torch.float64)
    oz, _bound = sm.ozaki2_gemm(a.numpy(), b.numpy(), certified=False)
    _bits(torch_ops.ozaki2_matmul(a, b), torch.from_numpy(np.ascontiguousarray(oz)))
    ga = torch.tensor([[1.0e16, 1.0]], dtype=torch.float64)
    gb = torch.tensor([[1.0], [1.0]], dtype=torch.float64)
    gc = torch.tensor([[1.0e16]], dtype=torch.float64)
    residual = sm.gemm_exact_residual(ga.numpy(), gb.numpy(), gc.numpy())
    _bits(
        torch_ops.gemm_exact_residual(ga, gb, gc),
        torch.from_numpy(np.ascontiguousarray(residual, dtype=np.float64)),
    )
    left = torch.tensor([1.0 + 1.0j], dtype=torch.complex128)
    right = torch.tensor([1.0 - 1.0j], dtype=torch.complex128)
    product = torch_ops.dot2(left, right)
    assert product.dtype == torch.complex128
    assert complex(product) == 2.0 + 0.0j


def check_func() -> None:
    cancel = _f64([1.0e16, 1.0, -1.0e16, 2.0])
    batched = cancel.unsqueeze(0).repeat(2, 1)
    mapped = torch.vmap(torch_ops.repro_sum)(batched)
    assert torch.equal(mapped, torch.tensor([3.0, 3.0], dtype=torch.float64))
    x = _f64([-1.0, 0.25, 1.5])
    tangent = torch.ones_like(x)

    def raw(value: torch.Tensor) -> torch.Tensor:
        return torch.ops.rgsafemath.erfcx(value)

    _primal, derivative = torch.func.jvp(raw, (x,), (tangent,))
    expect = torch_ops.erfcx_deriv(x, torch_ops.erfcx(x))
    _bits(derivative, expect)

    positive = _f64([0.25, 0.5, 1.5])
    for name in ("sum2", "repro_sum", "erfcx", "lambert_w0", "log_sum_exp"):
        public = getattr(torch_ops, name)
        native = getattr(torch.ops.rgsafemath, name)
        for dtype in (torch.float64, torch.float32):
            point = positive.to(dtype=dtype)
            _primal, got = torch.func.jvp(public, (point,), (torch.ones_like(point),))
            _primal, ref = torch.func.jvp(
                native, (point.to(torch.float64),), (torch.ones_like(point, dtype=torch.float64),)
            )
            assert got.abs().sum().item() > 0.0, (name, dtype)
            assert torch.allclose(got.to(torch.float64), ref, rtol=1.0e-6, atol=0.0), name
            leaf = point.clone().requires_grad_(True)
            out = public(leaf)
            (out.sum() if out.ndim else out).backward()
            assert leaf.grad is not None and leaf.grad.abs().sum().item() > 0.0, (name, dtype)

    left = torch.tensor([1.0 + 2.0j, 3.0 - 1.0j], dtype=torch.complex128)
    right = torch.tensor([2.0 - 1.0j, 0.5 + 3.0j], dtype=torch.complex128)
    step = torch.tensor([0.5 + 1.0j, -1.0 + 0.25j], dtype=torch.complex128)
    _primal, got = torch.func.jvp(torch_ops.dot2, (left, right), (step, torch.zeros_like(step)))
    assert complex(got) == complex((step * right).sum())
    _primal, got = torch.func.jvp(torch_ops.repro_sum, (left,), (step,))
    assert complex(got) == complex(step.sum())
    live = left.clone().requires_grad_(True)
    torch_ops.dot2(live, right).backward(torch.tensor(1.0 + 0.0j, dtype=torch.complex128))
    assert torch.equal(live.grad, right.conj())


def check_aoti(directory: str) -> None:
    cases = {
        "sum2": (lambda x: torch_ops.sum2(x), (_f64([1.0e16, 1.0, -1.0e16, 2.0]),)),
        "repro_sum": (lambda x: torch_ops.repro_sum(x), (_f64([1.0e16, 1.0, -1.0e16, 2.0]),)),
        "dot2": (
            lambda x, y: torch_ops.dot2(x, y),
            (_f64([1.0e16, 1.0, -1.0e16]), _f64([1.0, 1.0, 1.0])),
        ),
        "repro_dot": (
            lambda x, y: torch_ops.repro_dot(x, y),
            (_f64([1.0e16, 1.0, -1.0e16]), _f64([1.0, 1.0, 1.0])),
        ),
        "erfcx": (lambda x: torch_ops.erfcx(x), (_f64([-1.0, 0.0, 12.5]),)),
        "erfcx_deriv": (
            lambda x, y: torch_ops.erfcx_deriv(x, y),
            (_f64([-1.0, 0.0, 12.5]), torch_ops.erfcx(_f64([-1.0, 0.0, 12.5]))),
        ),
        "lambert_w0": (lambda z: torch_ops.lambert_w0(z), (_f64([0.0, 0.5, 1.0]),)),
        "log_sum_exp": (lambda x: torch_ops.log_sum_exp(x), (_f64([1.0, 2.0, 3.0]),)),
        "ozaki2_matmul": (
            lambda a, b: torch_ops.ozaki2_matmul(a, b),
            (
                torch.tensor([[1.0, 2.0], [3.0, 4.0]], dtype=torch.float64),
                torch.tensor([[5.0, 6.0], [7.0, 8.0]], dtype=torch.float64),
            ),
        ),
        "gemm_exact_residual": (
            lambda a, b, c: torch_ops.gemm_exact_residual(a, b, c),
            (
                torch.tensor([[1.0e16, 1.0]], dtype=torch.float64),
                torch.tensor([[1.0], [1.0]], dtype=torch.float64),
                torch.tensor([[1.0e16]], dtype=torch.float64),
            ),
        ),
    }

    class _Call(torch.nn.Module):
        def __init__(self, fn) -> None:
            super().__init__()
            self._fn = fn

        def forward(self, *args: torch.Tensor) -> torch.Tensor:
            return self._fn(*args)

    for name, (fn, args) in cases.items():
        module = _Call(fn)
        exported = torch.export.export(module, args, strict=False)
        decomposed = exported.run_decompositions()
        graph = str(decomposed.graph)
        assert f"rgsafemath::{name}" in graph or f"rgsafemath.{name}" in graph
        package = str(Path(directory) / f"rgs-stable-{name}.pt2")
        torch._inductor.aoti_compile_and_package(
            decomposed,
            package_path=package,
            # Embedded weights can cause the linker to mark the package's
            # stack executable. The generated wrapper needs only data access.
            inductor_configs={
                "max_autotune": False,
                "cpp.extra_ldflags": [
                    *torch._inductor.config.cpp.extra_ldflags,
                    "-Wl,-z,noexecstack",
                ],
            },
        )
        runner = torch._inductor.aoti_load_package(package)
        got = runner(*args)
        if isinstance(got, tuple | list):
            got = got[0]
        _bits(got, fn(*args))
        for backend in ("aot_eager", "inductor"):
            torch._dynamo.reset()
            compiled = torch.compile(module, fullgraph=True, backend=backend)(*args)
            if isinstance(compiled, tuple | list):
                compiled = compiled[0]
            _bits(compiled, fn(*args))
    zeros = torch._efficientzerotensor(4, dtype=torch.float64)
    conj = torch.tensor([1.0, -2.0, 3.0], dtype=torch.float64).conj()
    torch._dynamo.reset()
    compiled_zeros = torch.compile(_Call(torch_ops.sum2), fullgraph=True, backend="aot_eager")(
        zeros
    )
    assert float(compiled_zeros) == 0.0
    torch._dynamo.reset()
    compiled_conj = torch.compile(_Call(torch_ops.sum2), fullgraph=True, backend="aot_eager")(conj)
    _bits(compiled_conj, torch_ops.sum2(conj))


def check_grad() -> None:
    x = torch.tensor([1.0e16, 1.0, -1.0e16, 2.0], dtype=torch.float64, requires_grad=True)
    summed = torch_ops.sum2(x)
    assert summed.grad_fn is not None
    summed.backward()
    assert x.grad is not None
    assert torch.equal(x.grad, torch.ones_like(x))
    point = torch.tensor([-1.0, 0.25, 1.5], dtype=torch.float64, requires_grad=True)
    value = torch_ops.erfcx(point)
    assert value.grad_fn is not None
    grad = torch.autograd.grad(value.sum(), point)[0]
    _bits(grad, torch_ops.erfcx_deriv(point.detach(), value.detach()))
    left = torch.tensor([1.0 + 1.0j], dtype=torch.complex128, requires_grad=True)
    right = torch.tensor([1.0 - 1.0j], dtype=torch.complex128)
    product = torch_ops.dot2(left, right)
    assert product.grad_fn is not None
    grad_left = torch.autograd.grad(product, left, torch.ones_like(product))[0]
    assert complex(grad_left) == complex(right.conj())
    zeros = torch._efficientzerotensor(4, dtype=torch.float64, requires_grad=True)
    zero_sum = torch_ops.sum2(zeros)
    assert zero_sum.grad_fn is not None
    assert torch.equal(zero_sum.detach(), torch.zeros((), dtype=torch.float64))
    zero_sum.backward()
    assert zeros.grad is not None
    assert torch.equal(zeros.grad, torch.ones_like(zeros))
    zero_lse_in = torch._efficientzerotensor(4, dtype=torch.float64, requires_grad=True)
    zero_lse = torch_ops.log_sum_exp(zero_lse_in)
    assert zero_lse.grad_fn is not None
    _bits(zero_lse, torch_ops.log_sum_exp(torch.zeros(4, dtype=torch.float64)))
    lse_grad = torch.autograd.grad(zero_lse, zero_lse_in)[0]
    assert torch.equal(lse_grad, torch.full((4,), 0.25, dtype=torch.float64))


def main() -> None:
    check_linked_kernels()
    check_eager()
    check_func()
    check_grad()
    with TemporaryDirectory() as directory:
        check_aoti(directory)
    print("stable-abi worker ok")


if __name__ == "__main__":
    try:
        main()
    except Exception:
        sys.stderr.write("stable-abi worker failed\n")
        raise
