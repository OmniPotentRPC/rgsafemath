"""Export, decompose, and AOTInductor bit-match for every custom op.

The default Python custom ops are enough. The packaged ``.pt2`` does not
link an optional stable-ABI library.
"""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
from rgsafemath import torch_ops


def _bits(got: torch.Tensor, ref: torch.Tensor) -> None:
    assert got.dtype == ref.dtype
    assert got.shape == ref.shape
    if got.numel() == 0:
        return
    left = got.detach().contiguous().view(torch.int64).reshape(-1)
    right = ref.detach().contiguous().view(torch.int64).reshape(-1)
    assert torch.equal(left, right)


class _Sum2(torch.nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch_ops.sum2(x)


class _ReproSum(torch.nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch_ops.repro_sum(x)


class _Dot2(torch.nn.Module):
    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        return torch_ops.dot2(x, y)


class _ReproDot(torch.nn.Module):
    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        return torch_ops.repro_dot(x, y)


class _Erfcx(torch.nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch_ops.erfcx(x)


class _ErfcxDeriv(torch.nn.Module):
    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        return torch_ops.erfcx_deriv(x, y)


class _Lambert(torch.nn.Module):
    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return torch_ops.lambert_w0(z)


class _Lse(torch.nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch_ops.log_sum_exp(x)


class _Ozaki(torch.nn.Module):
    def forward(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        return torch_ops.ozaki2_matmul(a, b)


class _Gemm(torch.nn.Module):
    def forward(self, a: torch.Tensor, b: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        return torch_ops.gemm_exact_residual(a, b, c)


def _cases() -> list[tuple[str, torch.nn.Module, tuple[torch.Tensor, ...]]]:
    cancel = torch.tensor([1.0e16, 1.0, -1.0e16, 2.0], dtype=torch.float64)
    other = torch.tensor([0.5, -0.25, 4.0, 8.0], dtype=torch.float64)
    erfcx_x = torch.tensor([-1.0, 0.0, 0.5, 12.5], dtype=torch.float64)
    erfcx_y = torch_ops.erfcx(erfcx_x)
    lambert = torch.tensor([0.0, 0.5, 1.0], dtype=torch.float64)
    lse = torch.tensor([1.0, 2.0, 3.0], dtype=torch.float64)
    a = torch.tensor([[1.0, 2.0], [3.0, 4.0]], dtype=torch.float64)
    b = torch.tensor([[5.0, 6.0], [7.0, 8.0]], dtype=torch.float64)
    ga = torch.tensor([[1.0e16, 1.0]], dtype=torch.float64)
    gb = torch.tensor([[1.0], [1.0]], dtype=torch.float64)
    gc = torch.tensor([[1.0e16]], dtype=torch.float64)
    return [
        ("sum2", _Sum2(), (cancel,)),
        ("repro_sum", _ReproSum(), (cancel,)),
        ("dot2", _Dot2(), (cancel, other)),
        ("repro_dot", _ReproDot(), (cancel, other)),
        ("erfcx", _Erfcx(), (erfcx_x,)),
        ("erfcx_deriv", _ErfcxDeriv(), (erfcx_x, erfcx_y)),
        ("lambert_w0", _Lambert(), (lambert,)),
        ("log_sum_exp", _Lse(), (lse,)),
        ("ozaki2_matmul", _Ozaki(), (a, b)),
        ("gemm_exact_residual", _Gemm(), (ga, gb, gc)),
    ]


@pytest.mark.parametrize("name,module,args", _cases(), ids=[row[0] for row in _cases()])
def test_export_decompose_aoti_matches_eager(name: str, module: torch.nn.Module, args, tmp_path) -> None:
    exported = torch.export.export(module, args, strict=False)
    decomposed = exported.run_decompositions()
    graph = str(decomposed.graph)
    assert f"rgsafemath::{name}" in graph or f"rgsafemath.{name}" in graph
    package = tmp_path / f"{name}.pt2"
    torch._inductor.aoti_compile_and_package(
        decomposed,
        package_path=str(package),
        inductor_configs={"max_autotune": False},
    )
    runner = torch._inductor.aoti_load_package(str(package))
    got = runner(*args)
    if isinstance(got, (tuple, list)):
        got = got[0]
    _bits(got, module(*args))
