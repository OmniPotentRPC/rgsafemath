"""Tests for strict device-contract enforcement and zero silent host copies in torch_ops."""

from __future__ import annotations

import ast
import inspect
import os
import pathlib

import numpy as np
import pytest

torch = pytest.importorskip("torch")
import rgsafemath
from rgsafemath import torch_autograd, torch_contract, torch_ops


def _is_cpu_device(node: ast.AST) -> bool:
    if isinstance(node, ast.Constant) and node.value == "cpu":
        return True
    if isinstance(node, ast.Call) and node.args:
        func = node.func
        is_device = isinstance(func, ast.Attribute) and func.attr == "device"
        is_device = is_device or (isinstance(func, ast.Name) and func.id == "device")
        if is_device and isinstance(node.args[0], ast.Constant) and node.args[0].value == "cpu":
            return True
    return False


def _silent_cpu_calls(module) -> list[str]:
    tree = ast.parse(inspect.getsource(module))
    bad_calls: list[str] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Attribute):
            continue
        attr = node.func.attr
        if attr == "cpu":
            bad_calls.append(f"{module.__name__} line {node.lineno}: .cpu()")
        elif attr == "numpy":
            bad_calls.append(f"{module.__name__} line {node.lineno}: .numpy()")
        elif attr == "to":
            candidates = list(node.args)
            for kw in node.keywords:
                if kw.arg in (None, "device"):
                    candidates.append(kw.value)
            if any(_is_cpu_device(arg) for arg in candidates):
                bad_calls.append(f"{module.__name__} line {node.lineno}: .to(cpu)")
    return bad_calls


def test_no_silent_cpu_calls_in_torch_ops_source() -> None:
    bad_calls = (
        _silent_cpu_calls(torch_ops)
        + _silent_cpu_calls(torch_autograd)
        + _silent_cpu_calls(torch_contract)
    )
    assert not bad_calls, f"torch kernels must not silently copy device tensors to CPU: {bad_calls}"


def test_cpu_ops_bit_exact_and_autograd() -> None:
    x = torch.tensor([1.0e16, 1.0, -1.0e16, 2.0], dtype=torch.float64, requires_grad=True)
    y = torch_ops.repro_sum(x)
    assert y.item() == 3.0
    y.backward()
    assert torch.equal(x.grad, torch.ones_like(x))

    z = torch.tensor([1.0e16, 1.0, -1.0e16, 2.0], dtype=torch.float64)
    assert torch_ops.sum2(z).item() == 3.0

    a = torch.tensor([[1.0e16, 1.0]], dtype=torch.float64)
    b = torch.tensor([[1.0], [1.0]], dtype=torch.float64)
    c = torch.tensor([[1.0e16]], dtype=torch.float64)
    assert torch_ops.gemm_exact_residual(a, b, c).item() == -1.0

    # Verify FakeTensor meta-kernels under torch.compile(fullgraph=True)
    compiled_fn = torch.compile(
        lambda t: torch_ops.repro_sum(t) + torch_ops.sum2(t),
        backend="aot_eager",
        fullgraph=True,
    )
    assert compiled_fn(z).item() == 6.0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU not available")
def test_cuda_contract_or_native_execution() -> None:
    x_cpu = torch.tensor(
        [1.0e16, 1.0, -1.0e16, 2.0, -3.5e-12, 3.5e-12, 7.25], dtype=torch.float64
    )
    x_gpu = x_cpu.to("cuda")
    # Dtype is checked before the CUDA library lookup, so float32 must
    # raise TypeError even when RGSAFEMATH_CUDA_OPS_LIB is unset.
    x32 = torch.tensor([1.0, 2.0, 3.0], device="cuda", dtype=torch.float32)
    y32 = torch.tensor([1.0, 2.0, 3.0], device="cuda", dtype=torch.float32)
    with pytest.raises(TypeError, match="float64"):
        torch_ops.repro_sum(x32)
    with pytest.raises(TypeError, match="float64"):
        torch_ops.sum2(x32)
    with pytest.raises(TypeError, match="float64"):
        torch_ops.repro_dot(x32, y32)
    with pytest.raises(TypeError, match="float64"):
        torch_ops.dot2(x32, y32)

    cuda_lib = os.environ.get("RGSAFEMATH_CUDA_OPS_LIB")
    if cuda_lib and pathlib.Path(cuda_lib).is_file():
        torch_ops.register_cuda_ops(cuda_lib)
        gpu_repro = torch_ops.repro_sum(x_gpu)
        assert gpu_repro.device.type == "cuda"
        cpu_bits = np.float64(rgsafemath.repro_sum(x_cpu.numpy())).view(np.uint64)
        gpu_bits = np.float64(gpu_repro.item()).view(np.uint64)
        assert gpu_bits == cpu_bits

        gpu_sum2 = torch_ops.sum2(x_gpu)
        assert gpu_sum2.device.type == "cuda"
        assert gpu_sum2.item() == pytest.approx(10.25, rel=0.0, abs=1e-15)

        ex_cpu = torch.tensor([0.0, 0.5, 5.0, 100.0, 1e8], dtype=torch.float64)
        ex_gpu = torch_ops.erfcx(ex_cpu.to("cuda"))
        assert ex_gpu.device.type == "cuda"
        ref = rgsafemath.erfcx_certified_slice(ex_cpu.numpy())
        np.testing.assert_allclose(ex_gpu.detach().to("cpu").numpy(), ref, rtol=1e-15, atol=0.0)

        compiled_gpu = torch.compile(
            lambda t: torch_ops.repro_sum(t) + torch_ops.sum2(t),
            backend="aot_eager",
            fullgraph=True,
        )
        cg = compiled_gpu(x_gpu)
        assert cg.device.type == "cuda"
        assert cg.item() == pytest.approx(20.5, rel=0.0, abs=1e-15)
    else:
        with pytest.raises(torch_ops.DeviceContractError):
            torch_ops.repro_sum(x_gpu)

    # CPU-only ops MUST always refuse CUDA tensors rather than silently copying
    with pytest.raises(torch_ops.DeviceContractError):
        torch_ops.lambert_w0(x_gpu)
    with pytest.raises(torch_ops.DeviceContractError):
        torch_ops.log_sum_exp(x_gpu)


def _cuda_bits(tensor: "torch.Tensor") -> int:
    return int(tensor.detach().view(torch.int64).item())


def _cpu_f64_bits(value: float) -> int:
    return int(np.float64(value).view(np.int64))


def _register_cuda_or_skip() -> None:
    cuda_lib = os.environ.get("RGSAFEMATH_CUDA_OPS_LIB")
    if not cuda_lib or not pathlib.Path(cuda_lib).is_file():
        pytest.skip("RGSAFEMATH_CUDA_OPS_LIB not built/set")
    torch_ops.register_cuda_ops(cuda_lib)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU not available")
def test_cuda_erfcx_and_derivative_match_cpu_bits() -> None:
    _register_cuda_or_skip()
    rng = np.random.default_rng(23)
    magnitudes = 10.0 ** rng.uniform(-300.0, 300.0, 4096)
    edges = [0.0, -0.0, -6.5, -26.628735713751489, 10.0, 1.0e15, np.inf, -np.inf]
    x = torch.from_numpy(
        np.concatenate([rng.uniform(-27.0, 12.0, 65536), magnitudes, -magnitudes, edges])
    )
    y = torch_ops.erfcx(x)
    deriv = torch_ops.erfcx_deriv(x, y)
    y_gpu = torch_ops.erfcx(x.to("cuda"))
    deriv_gpu = torch_ops.erfcx_deriv(x.to("cuda"), y_gpu)
    for got, ref in ((y_gpu, y), (deriv_gpu, deriv)):
        assert got.device.type == "cuda"
        assert torch.equal(got.cpu().view(torch.int64), ref.view(torch.int64))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU not available")
def test_cuda_repro_dot_matches_cpu_bits() -> None:
    _register_cuda_or_skip()

    def _check(x_np: np.ndarray, y_np: np.ndarray | None = None) -> None:
        x = torch.tensor(x_np, device="cuda", dtype=torch.float64)
        if y_np is None:
            got = torch_ops.repro_sum(x)
            ref = rgsafemath.repro_sum(np.ascontiguousarray(x_np, dtype=np.float64))
        else:
            y = torch.tensor(y_np, device="cuda", dtype=torch.float64)
            got = torch_ops.repro_dot(x, y)
            ref = rgsafemath.repro_dot(x_np, y_np)
            dot = torch_ops.dot2(x, y)
            assert dot.device.type == "cuda"
            assert _cuda_bits(dot) == _cpu_f64_bits(rgsafemath.dot2(x_np, y_np))
        assert got.device.type == "cuda"
        assert _cuda_bits(got) == _cpu_f64_bits(ref)

    # Adversarial cancellation.
    _check(np.array([1.0e16, 1.0, -1.0e16, 2.0, -3.5e-12, 3.5e-12], dtype=np.float64))

    # Subnormal product 2^-1022 * 2^-53, two terms -> 2^-1074.
    tiny = np.array([np.float64(2.0**-1022), np.float64(2.0**-1022)])
    scale = np.array([np.float64(2.0**-53), np.float64(2.0**-53)])
    _check(tiny, scale)

    # Overflow cancellation: MAX*2 - MAX*2 + MAX.
    huge = np.array([np.finfo(np.float64).max] * 3)
    coef = np.array([2.0, -2.0, 1.0], dtype=np.float64)
    _check(huge, coef)

    # Canonical quiet NaN, payload discarded.
    payload = np.array([0x3FF0000000000000, 0x7FF0000000000001], dtype=np.uint64).view(np.float64)
    _check(payload)

    # Long vector, past the old single-block overflow threshold.
    rng = np.random.default_rng(17)
    long = rng.normal(size=65536).astype(np.float64)
    long[0] = 1.0e16
    long[1] = 1.0
    long[2] = -1.0e16
    long[3] = 2.0
    _check(long)

    # Empty and non-contiguous.
    empty = torch.empty(0, device="cuda", dtype=torch.float64)
    assert torch_ops.repro_sum(empty).item() == 0.0
    assert torch_ops.repro_dot(empty, empty).item() == 0.0
    base = torch.tensor(
        [1.0e16, 0.0, 1.0, 0.0, -1.0e16, 0.0, 2.0], device="cuda", dtype=torch.float64
    )
    skipped = base[::2]
    assert not skipped.is_contiguous()
    got = torch_ops.repro_sum(skipped)
    ref = rgsafemath.repro_sum(skipped.detach().cpu().numpy())
    assert got.device.type == "cuda"
    assert _cuda_bits(got) == _cpu_f64_bits(ref)

    # Backward stays on the input device.
    x = torch.tensor([1.0, -2.0, 3.5], device="cuda", dtype=torch.float64, requires_grad=True)
    y = torch.tensor([4.0, 5.0, -6.0], device="cuda", dtype=torch.float64, requires_grad=True)
    torch_ops.repro_sum(x).backward()
    assert x.grad is not None and x.grad.device.type == "cuda"
    assert torch.equal(x.grad, torch.ones_like(x))
    x.grad = None
    torch_ops.sum2(x).backward()
    assert x.grad is not None and x.grad.device.type == "cuda"
    torch_ops.dot2(x, y).backward()
    assert x.grad is not None and x.grad.device.type == "cuda"
    assert y.grad is not None and y.grad.device.type == "cuda"
    x.grad = None
    y.grad = None
    torch_ops.repro_dot(x, y).backward()
    assert x.grad is not None and x.grad.device.type == "cuda"
    assert y.grad is not None and y.grad.device.type == "cuda"
    assert torch.equal(x.grad, y.detach())
    assert torch.equal(y.grad, x.detach())
