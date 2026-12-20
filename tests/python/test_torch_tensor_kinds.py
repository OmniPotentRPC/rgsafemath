"""Tensor kinds: meta, fake, functionalize, conj, neg, zero, sparse, nested, DTensor."""

from __future__ import annotations

import json
import math
import subprocess
import sys

import numpy as np
import pytest

torch = pytest.importorskip("torch")
import rgsafemath
from rgsafemath import torch_ops


class _UnwrapTensor(torch.Tensor):
    @staticmethod
    def __new__(cls, elem: torch.Tensor) -> "_UnwrapTensor":
        return torch.Tensor._make_wrapper_subclass(
            cls,
            elem.shape,
            dtype=elem.dtype,
            device=elem.device,
            requires_grad=elem.requires_grad,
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
    @staticmethod
    def __new__(cls, shape: tuple[int, ...]) -> "_OpaqueTensor":
        return torch.Tensor._make_wrapper_subclass(cls, shape, dtype=torch.float64, device="cpu")

    @classmethod
    def __torch_dispatch__(cls, func, types, args=(), kwargs=None):
        return NotImplemented


def test_fake_and_meta_do_not_read_storage() -> None:
    from torch._subclasses.fake_tensor import FakeTensorMode

    with FakeTensorMode():
        values = torch.empty(4, dtype=torch.float32)
        reduced = torch_ops.sum2(values)
        assert type(reduced).__name__ == "FakeTensor"
        assert reduced.dtype == torch.float64
        assert reduced.shape == ()
        special = torch.empty(2, 3, dtype=torch.float16)
        image = torch_ops.erfcx(special)
        assert image.shape == (2, 3)
        assert image.dtype == torch.float16
        with pytest.raises(TypeError, match="does not accept"):
            torch_ops.lambert_w0(torch.empty(2, dtype=torch.complex64))

    meta = torch.empty(3, 5, device="meta", dtype=torch.bfloat16)
    out = torch_ops.erfcx(meta)
    assert out.device.type == "meta"
    assert out.dtype == torch.bfloat16
    assert tuple(out.shape) == (3, 5)
    reduced_meta = torch_ops.repro_sum(meta.reshape(-1))
    assert reduced_meta.device.type == "meta"
    assert reduced_meta.dtype == torch.float64
    paired = torch.empty(4, device="meta", dtype=torch.complex64)
    dotted = torch_ops.dot2(paired, paired)
    assert dotted.dtype == torch.complex128
    assert dotted.device.type == "meta"


def test_functionalize_matches_eager() -> None:
    values = torch.tensor([1.0e16, 1.0, -1.0e16, 2.0], dtype=torch.float64)

    def loss(tensor: torch.Tensor) -> torch.Tensor:
        return torch_ops.repro_sum(tensor) + torch_ops.erfcx(tensor).sum()

    assert torch.func.functionalize(loss)(values).item() == loss(values).item()


def test_conj_and_neg_bits_are_resolved_before_the_read() -> None:
    base = torch.tensor([1.0, 2.0, 3.0], dtype=torch.float64)
    negated = torch.ops.aten._neg_view(base)
    assert torch.is_neg(negated)
    assert negated.data_ptr() == base.data_ptr()
    assert torch_ops.repro_sum(base).item() == 6.0
    assert torch_ops.repro_sum(negated).item() == -6.0

    leaf = torch.tensor([1.0, 2.0, 3.0], dtype=torch.float64, requires_grad=True)
    torch_ops.repro_sum(torch.ops.aten._neg_view(leaf)).backward()
    assert torch.equal(leaf.grad, -torch.ones_like(leaf))

    z = torch.tensor([1.0 + 1.0j, 1.0e16, -1.0e16], dtype=torch.complex128)
    conjugated = z.conj()
    assert conjugated.is_conj()
    assert conjugated.data_ptr() == z.data_ptr()
    assert torch_ops.repro_sum(z).item() == 1.0 + 1.0j
    assert torch_ops.repro_sum(conjugated).item() == 1.0 - 1.0j
    skipped = conjugated[::2]
    assert skipped.is_conj() and not skipped.is_contiguous()
    assert torch_ops.repro_sum(skipped).item() == torch_ops.repro_sum(skipped.resolve_conj()).item()


def test_zerotensor_reductions_do_not_dereference_the_null_pointer() -> None:
    zeros = torch._efficientzerotensor(5, dtype=torch.float64)
    assert torch._is_zerotensor(zeros)
    assert zeros.data_ptr() == 0
    assert torch_ops.repro_sum(zeros).item() == 0.0
    assert torch_ops.repro_sum(zeros).view(torch.int64).item() == 0
    assert torch_ops.sum2(zeros).item() == 0.0
    negated_zeros = torch.ops.aten._neg_view(zeros)
    assert torch.is_neg(negated_zeros) and negated_zeros.data_ptr() == 0
    dense_neg = torch.full((zeros.numel(),), -0.0, dtype=torch.float64)
    # Dense -0 sums to -0. PyTorch resolves a neg-bit ZeroTensor to dense +0
    # before the custom op, so that sum is +0.
    assert torch_ops.repro_sum(dense_neg).view(torch.int64).item() < 0
    assert torch_ops.repro_sum(negated_zeros).view(torch.int64).item() == 0
    assert torch_ops.sum2(dense_neg).view(torch.int64).item() == 0
    assert torch_ops.sum2(negated_zeros).view(torch.int64).item() == 0
    complex_zeros = torch._efficientzerotensor(2, dtype=torch.complex128)
    neg_complex = torch.ops.aten._neg_view(complex_zeros)
    complex_sum = torch_ops.repro_sum(neg_complex)
    assert complex_sum.real.view(torch.int64).item() == 0
    assert complex_sum.imag.view(torch.int64).item() == 0
    dense = torch.zeros(5, dtype=torch.float64)
    assert torch_ops.log_sum_exp(zeros).item() == torch_ops.log_sum_exp(dense).item()

    nan = torch.tensor([float("nan"), 1.0, 2.0, 3.0, 4.0], dtype=torch.float64)
    got = torch_ops.dot2(zeros, nan)
    ref = torch_ops.dot2(dense, nan)
    assert math.isnan(got.item()) and math.isnan(ref.item())

    special = torch._efficientzerotensor(3, dtype=torch.float32)
    assert torch.equal(torch_ops.erfcx(special), torch.ones(3, dtype=torch.float32))
    assert torch.equal(torch_ops.lambert_w0(special), torch.zeros(3, dtype=torch.float32))

    left = torch._efficientzerotensor(2, 2, dtype=torch.float64)
    right = torch.ones(2, 2, dtype=torch.float64)
    assert torch.equal(torch_ops.ozaki2_matmul(left, right), torch.zeros(2, 2))
    residual = torch_ops.gemm_exact_residual(left, right, right)
    reference = rgsafemath.gemm_exact_residual(np.zeros((2, 2)), np.ones((2, 2)), np.ones((2, 2)))
    np.testing.assert_array_equal(residual.numpy(), reference)


def test_nested_tensors_are_rejected() -> None:
    nested = torch.nested.nested_tensor(
        [torch.ones(2, dtype=torch.float64), torch.ones(3, dtype=torch.float64)]
    )
    with pytest.raises(TypeError, match="nested"):
        torch_ops.sum2(nested)
    jagged = torch.nested.nested_tensor(
        [torch.ones(2, dtype=torch.float64), torch.ones(1, dtype=torch.float64)],
        layout=torch.jagged,
    )
    with pytest.raises(TypeError, match="nested"):
        torch_ops.repro_sum(jagged)


def test_sparse_sum_uses_stored_coefficients_not_coalesce() -> None:
    indices = torch.tensor([[0, 0, 0, 1], [0, 0, 0, 0]])
    values = torch.tensor([1.0e16, 1.0, -1.0e16, 2.0], dtype=torch.float64)
    coo = torch.sparse_coo_tensor(indices, values, (2, 1))
    assert not coo.is_coalesced()
    coalesced = coo.coalesce()
    assert coalesced.values().tolist() == [0.0, 2.0]
    assert torch_ops.repro_sum(coalesced).item() == 2.0
    assert torch_ops.repro_sum(coo).item() == 3.0
    assert torch_ops.sum2(coo).item() == 3.0
    same_index = torch.sparse_coo_tensor(torch.zeros(2, 4, dtype=torch.int64), values, (1, 1))
    assert same_index.coalesce().values().item() == 2.0
    assert torch_ops.repro_sum(same_index).item() == 3.0

    narrow = torch.tensor([float(2**24), 1.0, -float(2**24)], dtype=torch.float32)
    narrow_index = torch.tensor([[0, 0, 1], [0, 0, 1]])
    narrow_coo = torch.sparse_coo_tensor(narrow_index, narrow, (2, 2))
    assert torch_ops.repro_sum(narrow_coo).item() == 1.0

    dense = torch.tensor([[1.0e16, 1.0], [-1.0e16, 2.0]], dtype=torch.float64)
    for layout_tensor in (
        dense.to_sparse_coo(),
        dense.to_sparse_csr(),
        dense.to_sparse_csc(),
        dense.to_sparse_bsr((1, 1)),
    ):
        assert torch_ops.sum2(layout_tensor).item() == 3.0
        with pytest.raises(TypeError, match="layout"):
            torch_ops.dot2(layout_tensor, layout_tensor)
        with pytest.raises(TypeError, match="layout"):
            torch_ops.erfcx(layout_tensor)


def test_dtensor_two_rank_replicated_reduction() -> None:
    script = __import__("pathlib").Path(__file__).with_name("dtensor_two_rank_probe.py")
    result = subprocess.run(
        [sys.executable, str(script)],
        check=False,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    reports = json.loads(result.stdout)
    assert len(reports) == 2
    sums = {item["repro_sum"] for item in reports}
    dots = {item["repro_dot"] for item in reports}
    assert sums == {3.0}
    assert dots == {3.0}
    assert {item["repro_sum_placement"] for item in reports} == {"(Replicate(),)"}
    assert {item["repro_dot_placement"] for item in reports} == {"(Replicate(),)"}
    assert all(item["erfcx_equal"] for item in reports)
    assert {item["erfcx_placement"] for item in reports} == {"(Shard(dim=0),)"}
    assert all(item["lse_equal"] for item in reports)
    assert {item["lse_placement"] for item in reports} == {"(Replicate(),)"}
    assert sorted(item["local_numel"] for item in reports) == [2, 2]
    assert {item["ozaki"] for item in reports} == {0.0}
    assert {item["ozaki_placement"] for item in reports} == {"(Replicate(),)"}
    assert {item["residual"] for item in reports} == {-1.0}
    assert {item["residual_placement"] for item in reports} == {"(Replicate(),)"}
    assert {item["partial_sum"] for item in reports} == {0.0}
    assert {item["partial_full_sum"] for item in reports} == {0.0}
    assert {item["partial_stored_sum"] for item in reports} == {1.0}
    assert {item["partial_placement"] for item in reports} == {"(Replicate(),)"}


def test_unwrapping_subclass_is_supported() -> None:
    values = _UnwrapTensor(torch.tensor([1.0e16, 1.0, -1.0e16, 2.0], dtype=torch.float64))
    got = torch_ops.repro_sum(values)
    assert isinstance(got, _UnwrapTensor)
    assert got.elem.item() == 3.0


def test_opaque_subclass_has_a_clear_error() -> None:
    opaque = _OpaqueTensor((4,))
    with pytest.raises((TypeError, NotImplementedError)):
        torch_ops.sum2(opaque)

    class _Reaching(torch.Tensor):
        @staticmethod
        def __new__(cls, shape: tuple[int, ...]) -> "_Reaching":
            return torch.Tensor._make_wrapper_subclass(
                cls, shape, dtype=torch.float64, device="cpu"
            )

        @classmethod
        def __torch_dispatch__(cls, func, types, args=(), kwargs=None):
            # PyTorch 2.16 names this _DisableTorchDispatch. The name without
            # the underscore is absent, so getattr would skip the assertion.
            disabler = getattr(torch._C, "_DisableTorchDispatch", None)
            if disabler is None:
                return NotImplemented
            with disabler():
                return func(*args, **(kwargs or {}))

    if getattr(torch._C, "_DisableTorchDispatch", None) is None:
        return
    with pytest.raises(TypeError, match="__torch_dispatch__"):
        torch_ops.repro_sum(_Reaching((3,)))
