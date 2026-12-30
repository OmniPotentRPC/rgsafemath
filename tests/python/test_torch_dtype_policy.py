"""Dtype policy: wide float64 results, one rounding for specials, bilinear complex."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
from rgsafemath import torch_ops
from rgsafemath.torch_contract import DTYPE_POLICY, DeviceContractError


def test_policy_table_matches_the_split() -> None:
    wide = {
        "sum2",
        "sum2_dim",
        "mean2",
        "mean2_dim",
        "mean2_by",
        "repro_sum",
        "dot2",
        "dot2_dim",
        "repro_dot",
        "log_sum_exp",
        "log_sum_exp_dim",
        "log_softmax_dim",
        "log1mexp",
        "ozaki2_matmul",
        "gemm_exact_residual",
    }
    cuda_kernels = {
        "sum2",
        "sum2_dim",
        "mean2",
        "mean2_dim",
        "mean2_by",
        "repro_sum",
        "dot2",
        "dot2_dim",
        "repro_dot",
        "log_sum_exp_dim",
        "log_softmax_dim",
        "erfcx",
        "erfcx_deriv",
    }
    for name, policy in DTYPE_POLICY.items():
        assert policy["compute"] == "float64"
        assert policy["cuda"] == ("float64_only" if name in cuda_kernels else "cpu_only")
        if name in wide:
            assert policy["output"] == "float64"
        else:
            assert policy["output"] == "input_dtype"
    for name in ("sum2", "repro_sum", "dot2", "repro_dot"):
        assert DTYPE_POLICY[name]["complex"] == "bilinear_complex128"
    for name in (
        "erfcx",
        "erfcx_deriv",
        "lambert_w0",
        "log_sum_exp",
        "log_sigmoid",
        "sigmoid",
        "ozaki2_matmul",
        "gemm_exact_residual",
    ):
        assert DTYPE_POLICY[name]["complex"] == "rejected"


@pytest.mark.parametrize(
    "dtype,big",
    [(torch.float16, 65504.0), (torch.bfloat16, 1.0e16), (torch.float32, 1.0e16)],
)
def test_low_precision_cancellation_returns_float64(dtype: torch.dtype, big: float) -> None:
    values = torch.tensor([big, 1.0, -big], dtype=dtype)
    got = torch_ops.repro_sum(values)
    assert got.dtype == torch.float64
    assert got.item() == 1.0
    partner = torch.ones_like(values)
    dotted = torch_ops.repro_dot(values, partner)
    assert dotted.dtype == torch.float64
    assert dotted.item() == 1.0
    # dot2 and log_sum_exp follow the same wide policy.
    wide_dot = torch_ops.dot2(values, partner)
    assert wide_dot.dtype == torch.float64
    assert wide_dot.item() == 1.0
    modest = torch.tensor([0.5, -0.25, 1.5], dtype=dtype)
    got_lse = torch_ops.log_sum_exp(modest)
    ref_lse = torch_ops.log_sum_exp(modest.to(dtype=torch.float64))
    assert got_lse.dtype == torch.float64
    assert got_lse.item() == ref_lse.item()


def test_f16_sum_is_not_cast_back_to_inf() -> None:
    block = torch.full((1000,), 65504.0, dtype=torch.float16)
    got = torch_ops.sum2(block)
    assert got.dtype == torch.float64
    assert got.item() == 65504.0 * 1000
    assert torch.isinf(got.to(dtype=torch.float16))


def test_f16_square_stays_finite_in_both_gemms() -> None:
    a = torch.tensor([[65504.0]], dtype=torch.float16)
    b = torch.tensor([[65504.0]], dtype=torch.float16)
    product = torch_ops.ozaki2_matmul(a, b)
    residual = torch_ops.gemm_exact_residual(a, b, torch.zeros(1, 1, dtype=torch.float16))
    assert product.dtype == torch.float64
    assert residual.dtype == torch.float64
    assert product.item() == 65504.0**2
    assert residual.item() == -(65504.0**2)
    assert torch.isinf(product.to(dtype=torch.float16))


def test_elementwise_rounds_once_to_the_input_dtype() -> None:
    for dtype in (torch.float16, torch.bfloat16, torch.float32):
        x = torch.tensor([0.25, 0.5, 1.5], dtype=dtype)
        wide = x.to(dtype=torch.float64)
        for op in (torch_ops.erfcx, torch_ops.lambert_w0):
            got = op(x)
            expect = op(wide).to(dtype=dtype)
            assert got.dtype == dtype
            assert torch.equal(got, expect)
        y = torch_ops.erfcx(x)
        deriv = torch_ops.erfcx_deriv(x, y)
        expect = torch_ops.erfcx_deriv(wide, y.to(dtype=torch.float64)).to(dtype=dtype)
        assert torch.equal(deriv, expect)


def test_f16_erfcx_overflows_only_past_the_format_range() -> None:
    inside = torch.tensor([-1.0], dtype=torch.float16)
    assert torch.isfinite(torch_ops.erfcx(inside))
    outside = torch.tensor([-3.25], dtype=torch.float16)
    assert torch.isfinite(torch_ops.erfcx(outside.to(dtype=torch.float64)))
    assert torch.isinf(torch_ops.erfcx(outside))


def test_f16_composed_erfcx_deriv_cancels() -> None:
    """``2*x*erfcx(x)`` cancels ``2/sqrt(pi)`` after ``erfcx`` has been rounded.

    The kernel that receives that rounded ``y`` matches one rounding of the
    float64 derivative of the same ``y``.
    The composed float16 value is a different float16 number.
    """
    x = torch.tensor([-1.5869140625], dtype=torch.float16)
    y = torch_ops.erfcx(x)
    composed = torch_ops.erfcx_deriv(x, y)
    given = torch_ops.erfcx_deriv(x.to(dtype=torch.float64), y.to(dtype=torch.float64))
    assert torch.equal(composed, given.to(dtype=torch.float16))
    true = torch_ops.erfcx_deriv(
        x.to(dtype=torch.float64), torch_ops.erfcx(x.to(dtype=torch.float64))
    )
    assert not torch.equal(composed, true.to(dtype=torch.float16))


def test_complex_sum_and_dot_are_bilinear_complex128() -> None:
    values = torch.tensor([1.0e16 + 0.0j, 1.0 + 2.0j, -1.0e16 + 0.0j], dtype=torch.complex128)
    got = torch_ops.repro_sum(values)
    assert got.dtype == torch.complex128
    assert got.real.item() == 1.0
    assert got.imag.item() == 2.0
    left = torch.tensor([1.0 + 1.0j], dtype=torch.complex128, requires_grad=True)
    right = torch.tensor([1.0 - 1.0j], dtype=torch.complex128, requires_grad=True)
    # (1+i)(1-i) = 2, with no conjugate on the right factor.
    product = torch_ops.dot2(left, right)
    assert product.item() == 2.0 + 0.0j
    product.backward(torch.tensor(1.0 + 0.0j, dtype=torch.complex128))
    assert torch.equal(left.grad, right.detach().conj())
    assert torch.equal(right.grad, left.detach().conj())


def test_complex_dot_keeps_a_cancelled_unit() -> None:
    """``[1e16+1e16i, 1]`` dot ``[1+i, 1]`` has real part 1."""
    x = torch.tensor([1.0e16 + 1.0e16j, 1.0 + 0.0j], dtype=torch.complex128)
    y = torch.tensor([1.0 + 1.0j, 1.0 + 0.0j], dtype=torch.complex128)
    for op in (torch_ops.dot2, torch_ops.repro_dot):
        got = op(x, y)
        assert got.dtype == torch.complex128
        assert got.real.item() == 1.0
        assert got.imag.item() == 2.0e16
    skipped = torch.tensor(
        [1.0e16 + 1.0e16j, 0.0j, 1.0 + 0.0j], dtype=torch.complex128
    )[::2]
    assert torch_ops.repro_dot(skipped, y).real.item() == 1.0
    scalar = torch_ops.dot2(torch.tensor(1.0 + 1.0j), torch.tensor(1.0 - 1.0j))
    assert scalar.item() == 2.0 + 0.0j
    empty = torch.empty(0, dtype=torch.complex128)
    assert torch_ops.repro_dot(empty, empty).item() == 0.0j


def test_complex_specials_and_gemms_are_rejected() -> None:
    z = torch.tensor([0.2, 0.4], dtype=torch.complex64)
    for op in (torch_ops.erfcx, torch_ops.lambert_w0, torch_ops.log_sum_exp):
        with pytest.raises(TypeError, match="Complex support"):
            op(z)
    eye = torch.eye(2, dtype=torch.complex128)
    with pytest.raises(TypeError, match="Complex support"):
        torch_ops.ozaki2_matmul(eye, eye)
    with pytest.raises(TypeError, match="Complex support"):
        torch_ops.gemm_exact_residual(eye, eye, eye)


def test_log_sum_exp_returns_float64() -> None:
    for dtype in (torch.float16, torch.bfloat16, torch.float32):
        values = torch.zeros(3, dtype=dtype)
        got = torch_ops.log_sum_exp(values)
        expect = torch_ops.log_sum_exp(values.to(dtype=torch.float64))
        assert got.dtype == torch.float64
        assert got.item() == expect.item()


def test_f16_composed_erfcx_deriv_cancels_where_the_terms_are_close() -> None:
    """The large cancellation is near 8, away from the negative regression point."""
    x = torch.tensor([8.734375], dtype=torch.float16)
    y = torch_ops.erfcx(x)
    composed = torch_ops.erfcx_deriv(x, y)
    given = torch_ops.erfcx_deriv(x.to(dtype=torch.float64), y.to(dtype=torch.float64))
    assert torch.equal(composed, given.to(dtype=torch.float16))
    true = torch_ops.erfcx_deriv(
        x.to(dtype=torch.float64), torch_ops.erfcx(x.to(dtype=torch.float64))
    )
    assert not torch.equal(composed, true.to(dtype=torch.float16))


def test_mixed_dtypes_are_rejected() -> None:
    a = torch.ones(2, 2, dtype=torch.float32)
    b = torch.ones(2, 2, dtype=torch.float64)
    with pytest.raises(TypeError, match="matching dtypes"):
        torch_ops.ozaki2_matmul(a, b)
    left = torch.ones(4, dtype=torch.float32)
    right = torch.ones(4, dtype=torch.float64)
    with pytest.raises(TypeError, match="matching dtypes"):
        torch_ops.dot2(left, right)
    low = torch.ones(4, dtype=torch.float16)
    wide_bf = torch.ones(4, dtype=torch.bfloat16)
    with pytest.raises(TypeError, match="matching dtypes"):
        torch_ops.repro_dot(low, wide_bf)
    c64 = torch.ones(4, dtype=torch.complex64)
    c128 = torch.ones(4, dtype=torch.complex128)
    with pytest.raises(TypeError, match="matching dtypes"):
        torch_ops.dot2(c64, c128)
    with pytest.raises(TypeError, match="matching dtypes"):
        torch_ops.erfcx_deriv(low, left)
    square = torch.ones(2, 2, dtype=torch.float16)
    other = torch.ones(2, 2, dtype=torch.float32)
    with pytest.raises(TypeError, match="matching dtypes"):
        torch_ops.ozaki2_matmul(square, other)
    with pytest.raises(TypeError, match="matching dtypes"):
        torch_ops.gemm_exact_residual(square, square, other)


@pytest.mark.parametrize(
    "dtype",
    [
        torch.int8,
        torch.int32,
        torch.int64,
        torch.uint8,
        torch.bool,
        torch.float8_e4m3fn,
        torch.float8_e5m2,
        torch.float8_e8m0fnu,
    ],
)
def test_integer_bool_and_float8_are_rejected(dtype: torch.dtype) -> None:
    values = torch.zeros(4, dtype=dtype)
    for op in (torch_ops.sum2, torch_ops.erfcx, torch_ops.lambert_w0):
        with pytest.raises(TypeError, match="does not accept"):
            op(values)


def test_cuda_rejects_non_float64_before_the_library_lookup() -> None:
    if not hasattr(torch, "cuda"):
        pytest.skip("torch.cuda is absent")
    try:
        from torch._subclasses.fake_tensor import FakeTensorMode
    except ImportError:
        pytest.skip("FakeTensor is absent")
    with FakeTensorMode():
        values = torch.empty(4, dtype=torch.float32, device="cuda")
    with pytest.raises(TypeError, match="CUDA kernel requires float64"):
        torch_ops.sum2(values)


def _call_on_cuda(name: str, dtype: torch.dtype) -> None:
    op = getattr(torch_ops, name)
    if name in {"sum2", "repro_sum", "erfcx", "lambert_w0", "log_sum_exp"}:
        op(torch.empty(4, dtype=dtype, device="cuda"))
        return
    if name in {"dot2", "repro_dot", "erfcx_deriv"}:
        op(
            torch.empty(4, dtype=dtype, device="cuda"),
            torch.empty(4, dtype=dtype, device="cuda"),
        )
        return
    square = torch.empty(2, 2, dtype=dtype, device="cuda")
    if name == "ozaki2_matmul":
        op(square, square)
        return
    op(square, square, square)


def test_cuda_error_split_does_not_look_up_the_library(monkeypatch: pytest.MonkeyPatch) -> None:
    if not hasattr(torch, "cuda"):
        pytest.skip("torch.cuda is absent")
    try:
        from torch._subclasses.fake_tensor import FakeTensorMode
    except ImportError:
        pytest.skip("FakeTensor is absent")
    calls: list[str] = []

    def boom(op_name: str, device: torch.device) -> None:
        calls.append(op_name)
        raise RuntimeError("LIBRARY LOOKUP")

    monkeypatch.setattr(torch_ops, "_get_cuda_lib", boom)
    kernels = ("sum2", "repro_sum", "dot2", "repro_dot", "erfcx", "erfcx_deriv")
    cpu_only = ("lambert_w0", "log_sum_exp", "ozaki2_matmul", "gemm_exact_residual")
    rejected = (torch.float32, torch.float16, torch.int64, torch.bool)
    with FakeTensorMode():
        for name in kernels:
            calls.clear()
            with pytest.raises(RuntimeError, match="LIBRARY LOOKUP"):
                _call_on_cuda(name, torch.float64)
            assert calls == [name]
            for dtype in rejected:
                calls.clear()
                with pytest.raises(TypeError, match="CUDA kernel requires float64"):
                    _call_on_cuda(name, dtype)
                assert calls == []
        for name in cpu_only:
            for dtype in (torch.float64, *rejected):
                calls.clear()
                with pytest.raises(DeviceContractError, match="CPU tensors only"):
                    _call_on_cuda(name, dtype)
                assert calls == []
