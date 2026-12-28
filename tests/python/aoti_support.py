"""Exercise the same exported graph with Python and stable-ABI operators."""

from __future__ import annotations

import sys
from pathlib import Path

import torch


class Operator(torch.nn.Module):
    """Wrap a public callable for export without changing its argument list."""

    def __init__(self, fn) -> None:
        super().__init__()
        self._fn = fn

    def forward(self, *args: torch.Tensor) -> torch.Tensor:
        return self._fn(*args)


def assert_same_bits(got: torch.Tensor, ref: torch.Tensor) -> None:
    assert got.dtype == ref.dtype, (got.dtype, ref.dtype)
    assert got.shape == ref.shape, (got.shape, ref.shape)
    left = got.detach().contiguous().view(torch.int64).reshape(-1)
    right = ref.detach().contiguous().view(torch.int64).reshape(-1)
    assert torch.equal(left, right)


def check_package(
    name: str, module: torch.nn.Module, args: tuple[torch.Tensor, ...], path: Path
) -> None:
    """Verify graph identity and every output bit after a package round trip."""
    exported = torch.export.export(module, args, strict=False)
    decomposed = exported.run_decompositions()
    graph = str(decomposed.graph)
    assert f"rgsafemath::{name}" in graph or f"rgsafemath.{name}" in graph
    options: dict[str, object] = {"max_autotune": False}
    if sys.platform == "linux":
        # The linker can infer an executable stack from embedded weights.
        # The wrapper reads the weights as data.
        options["cpp.extra_ldflags"] = [
            *torch._inductor.config.cpp.extra_ldflags,
            "-Wl,-z,noexecstack",
        ]
    torch._inductor.aoti_compile_and_package(
        decomposed, package_path=str(path), inductor_configs=options
    )
    runner = torch._inductor.aoti_load_package(str(path))
    got = runner(*args)
    if isinstance(got, tuple | list):
        assert len(got) == 1
        got = got[0]
    assert_same_bits(got, module(*args))
