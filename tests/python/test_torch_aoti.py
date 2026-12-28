"""Export, decompose, and AOTInductor bit-match for every custom op.

The default Python custom ops are enough. The packaged ``.pt2`` does not
link an optional stable-ABI library.
"""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")


def _cases() -> list[tuple[str, torch.nn.Module, tuple[torch.Tensor, ...]]]:
    from aoti_support import Operator

    from rgsafemath import torch_ops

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
        ("sum2", Operator(torch_ops.sum2), (cancel,)),
        ("repro_sum", Operator(torch_ops.repro_sum), (cancel,)),
        ("dot2", Operator(torch_ops.dot2), (cancel, other)),
        ("repro_dot", Operator(torch_ops.repro_dot), (cancel, other)),
        ("erfcx", Operator(torch_ops.erfcx), (erfcx_x,)),
        ("erfcx_deriv", Operator(torch_ops.erfcx_deriv), (erfcx_x, erfcx_y)),
        ("lambert_w0", Operator(torch_ops.lambert_w0), (lambert,)),
        ("log_sum_exp", Operator(torch_ops.log_sum_exp), (lse,)),
        ("ozaki2_matmul", Operator(torch_ops.ozaki2_matmul), (a, b)),
        ("gemm_exact_residual", Operator(torch_ops.gemm_exact_residual), (ga, gb, gc)),
    ]


_CASES = _cases()


@pytest.mark.parametrize("name,module,args", _CASES, ids=[row[0] for row in _CASES])
def test_export_decompose_aoti_matches_eager(
    name: str, module: torch.nn.Module, args, tmp_path
) -> None:
    from aoti_support import check_package

    check_package(name, module, args, tmp_path / f"{name}.pt2")

