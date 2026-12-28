"""Export, decompose, and AOTInductor bit-match for every custom op.

The default Python custom ops are enough. The packaged ``.pt2`` does not
link an optional stable-ABI library.
"""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
from aoti_support import check_package

from rgsafemath import torch_ops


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


_CASES = _cases()


@pytest.mark.parametrize("name,module,args", _CASES, ids=[row[0] for row in _CASES])
def test_export_decompose_aoti_matches_eager(name: str, module: torch.nn.Module, args, tmp_path) -> None:
    check_package(name, module, args, tmp_path / f"{name}.pt2")

