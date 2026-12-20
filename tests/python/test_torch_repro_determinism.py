"""Bitwise determinism of ``rgsafemath::repro_sum`` and ``repro_dot``.

Proves one IEEE-754 bit pattern across permutations, chunk reorderings,
PyTorch intra-op thread counts, eager execution, ``torch.compile``
(``fullgraph=True``, Inductor and ``aot_eager``), ``torch.export`` with its
default ``strict``, ``run_decompositions``, ``use_deterministic_algorithms(True)``,
and a fresh process with ``TORCHINDUCTOR_BATCH_INVARIANT=1``.
"""

from __future__ import annotations

import inspect
import os
import subprocess
import sys

import numpy as np
import pytest

torch = pytest.importorskip("torch")
from rgsafemath import torch_ops

if tuple(int(p) for p in torch.__version__.split("+")[0].split(".")[:2]) < (2, 16):
    pytest.skip("determinism checks target PyTorch 2.16", allow_module_level=True)

import rgsafemath


def _fbits(value: float) -> int:
    return int(np.float64(value).view(np.int64))


def _tbits(tensor: "torch.Tensor") -> int:
    return int(tensor.detach().reshape(()).view(torch.int64).item())


def _vectors() -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(20261219)
    x = rng.normal(size=257).astype(np.float64)
    y = rng.normal(size=257).astype(np.float64)
    x[0] = 1.0e16
    x[1] = 1.0
    x[2] = -1.0e16
    x[3] = 2.0
    y[0] = 1.0
    y[1] = -1.0
    y[2] = 1.0
    x[4] = np.float64(2.0**-1022)
    y[4] = np.float64(2.0**-53)
    return x, y


def _chunk_reverse(values: np.ndarray, chunk: int) -> np.ndarray:
    parts = [values[i : i + chunk] for i in range(0, values.size, chunk)]
    return np.concatenate(parts[::-1])


class _SumMod(torch.nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch_ops.repro_sum(x) + x.new_zeros(())


class _DotMod(torch.nn.Module):
    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        return torch_ops.repro_dot(x, y) + x.new_zeros(())


def _call_targets(exported: "torch.export.ExportedProgram") -> list[str]:
    names: list[str] = []
    for node in exported.graph.nodes:
        if node.op == "call_function":
            names.append(str(node.target))
    return names


def test_repro_matches_reference_bits() -> None:
    x_np, y_np = _vectors()
    x = torch.tensor(x_np, dtype=torch.float64)
    y = torch.tensor(y_np, dtype=torch.float64)
    assert _tbits(torch_ops.repro_sum(x)) == _fbits(rgsafemath.repro_sum(x_np))
    assert _tbits(torch_ops.repro_dot(x, y)) == _fbits(rgsafemath.repro_dot(x_np, y_np))
    empty = torch.empty(0, dtype=torch.float64)
    # ``== 0.0`` is true for -0.0. The contract is positive zero.
    assert _tbits(torch_ops.repro_sum(empty)) == _fbits(0.0)
    assert _tbits(torch_ops.repro_dot(empty, empty)) == _fbits(0.0)


def test_permutations_chunk_orders_and_noncontiguous_views() -> None:
    x_np, y_np = _vectors()
    sum_ref = _fbits(rgsafemath.repro_sum(x_np))
    dot_ref = _fbits(rgsafemath.repro_dot(x_np, y_np))
    rng = np.random.default_rng(7)
    orders = [np.arange(x_np.size), np.arange(x_np.size)[::-1]]
    orders.extend(rng.permutation(x_np.size) for _ in range(4))
    for order in orders:
        xs = x_np[order]
        ys = y_np[order]
        assert _tbits(torch_ops.repro_sum(torch.tensor(xs))) == sum_ref
        assert _tbits(torch_ops.repro_dot(torch.tensor(xs), torch.tensor(ys))) == dot_ref
    for chunk in (1, 3, 7, 16, 64, 100):
        xs = _chunk_reverse(x_np, chunk)
        ys = _chunk_reverse(y_np, chunk)
        assert _tbits(torch_ops.repro_sum(torch.tensor(xs))) == sum_ref
        assert _tbits(torch_ops.repro_dot(torch.tensor(xs), torch.tensor(ys))) == dot_ref

    base = torch.tensor(x_np, dtype=torch.float64)
    wide = torch.stack((base, torch.zeros_like(base)), dim=1)
    taken = wide[:, 0]
    assert not taken.is_contiguous()
    assert _tbits(torch_ops.repro_sum(taken)) == sum_ref
    reshaped = base.reshape(257, 1)
    assert _tbits(torch_ops.repro_sum(reshaped)) == sum_ref

    payload_a = torch.tensor(
        [0x7FF0_0000_0000_0001, 0x3FF0_0000_0000_0000], dtype=torch.int64
    ).view(torch.float64)
    payload_b = torch.tensor(
        [0x3FF0_0000_0000_0000, 0x7FF8_0000_0000_0002], dtype=torch.int64
    ).view(torch.float64)
    canonical = 0x7FF8_0000_0000_0000
    assert _tbits(torch_ops.repro_sum(payload_a)) == canonical
    assert _tbits(torch_ops.repro_sum(payload_b)) == canonical
    neg_zero = torch.tensor([-0.0, -0.0], dtype=torch.float64)
    assert _tbits(torch_ops.repro_sum(neg_zero)) == _fbits(-0.0)


def test_intraop_thread_count_does_not_change_bits() -> None:
    x_np, y_np = _vectors()
    x = torch.tensor(x_np, dtype=torch.float64)
    y = torch.tensor(y_np, dtype=torch.float64)
    previous = torch.get_num_threads()
    try:
        sums: list[int] = []
        dots: list[int] = []
        for count in (1, 2, 4):
            torch.set_num_threads(count)
            assert torch.get_num_threads() == count
            sums.append(_tbits(torch_ops.repro_sum(x)))
            dots.append(_tbits(torch_ops.repro_dot(x, y)))
        assert len(set(sums)) == 1
        assert len(set(dots)) == 1
        assert sums[0] == _fbits(rgsafemath.repro_sum(x_np))
        assert dots[0] == _fbits(rgsafemath.repro_dot(x_np, y_np))
    finally:
        torch.set_num_threads(previous)


def test_compile_export_and_decompositions_match_eager() -> None:
    x_np, y_np = _vectors()
    x = torch.tensor(x_np, dtype=torch.float64)
    y = torch.tensor(y_np, dtype=torch.float64)
    sum_mod = _SumMod()
    dot_mod = _DotMod()
    sum_eager = _tbits(sum_mod(x))
    dot_eager = _tbits(dot_mod(x, y))
    assert sum_eager == _fbits(rgsafemath.repro_sum(x_np))
    assert dot_eager == _fbits(rgsafemath.repro_dot(x_np, y_np))

    for backend in ("inductor", "aot_eager"):
        torch._dynamo.reset()
        summed = torch.compile(sum_mod, fullgraph=True, backend=backend)(x)
        dotted = torch.compile(dot_mod, fullgraph=True, backend=backend)(x, y)
        assert _tbits(summed) == sum_eager
        assert _tbits(dotted) == dot_eager

    strict_default = inspect.signature(torch.export.export).parameters["strict"]
    assert strict_default.default is False
    exported_sum = torch.export.export(sum_mod, (x,))
    exported_dot = torch.export.export(dot_mod, (x, y))
    assert any("repro_sum" in name for name in _call_targets(exported_sum))
    assert any("repro_dot" in name for name in _call_targets(exported_dot))
    assert _tbits(exported_sum.module()(x)) == sum_eager
    assert _tbits(exported_dot.module()(x, y)) == dot_eager

    decomposed_sum = exported_sum.run_decompositions()
    decomposed_dot = exported_dot.run_decompositions()
    assert any("repro_sum" in name for name in _call_targets(decomposed_sum))
    assert any("repro_dot" in name for name in _call_targets(decomposed_dot))
    assert _tbits(decomposed_sum.module()(x)) == sum_eager
    assert _tbits(decomposed_dot.module()(x, y)) == dot_eager


def test_use_deterministic_algorithms_keeps_bits() -> None:
    x_np, y_np = _vectors()
    x = torch.tensor(x_np, dtype=torch.float64)
    y = torch.tensor(y_np, dtype=torch.float64)
    expected_sum = _fbits(rgsafemath.repro_sum(x_np))
    expected_dot = _fbits(rgsafemath.repro_dot(x_np, y_np))
    torch.use_deterministic_algorithms(True)
    try:
        assert torch.are_deterministic_algorithms_enabled()
        assert _tbits(torch_ops.repro_sum(x)) == expected_sum
        assert _tbits(torch_ops.repro_dot(x, y)) == expected_dot
        torch._dynamo.reset()
        compiled = torch.compile(_SumMod(), fullgraph=True)(x)
        assert _tbits(compiled) == expected_sum
    finally:
        torch.use_deterministic_algorithms(False)
    assert not torch.are_deterministic_algorithms_enabled()


_BATCH_INVARIANT_SCRIPT = r"""
import os
import torch
import torch._inductor.config as inductor_config
from rgsafemath import torch_ops

assert os.environ.get("TORCHINDUCTOR_BATCH_INVARIANT") == "1"
assert inductor_config.batch_invariant is True

x = torch.tensor([1.0e16, 1.0, -1.0e16, 2.0], dtype=torch.float64)
y = torch.tensor([1.0, -1.0, 1.0, 0.5], dtype=torch.float64)

def sum_fn(t):
    return torch_ops.repro_sum(t)

def dot_fn(a, b):
    return torch_ops.repro_dot(a, b)

sum_eager = sum_fn(x)
dot_eager = dot_fn(x, y)
sum_compiled = torch.compile(sum_fn, fullgraph=True)(x)
dot_compiled = torch.compile(dot_fn, fullgraph=True)(x, y)
print(int(sum_eager.view(torch.int64)))
print(int(sum_compiled.view(torch.int64)))
print(int(dot_eager.view(torch.int64)))
print(int(dot_compiled.view(torch.int64)))
print(int(bool(inductor_config.deterministic)))
print(int(torch.are_deterministic_algorithms_enabled()))
"""


def test_batch_invariant_process_matches_eager(tmp_path) -> None:
    script = tmp_path / "batch_invariant_repro.py"
    script.write_text(_BATCH_INVARIANT_SCRIPT, encoding="utf-8")
    env = os.environ.copy()
    env["TORCHINDUCTOR_BATCH_INVARIANT"] = "1"
    env.pop("TORCHINDUCTOR_DETERMINISTIC", None)
    completed = subprocess.run(
        [sys.executable, str(script)],
        check=False,
        capture_output=True,
        text=True,
        env=env,
    )
    assert completed.returncode == 0, completed.stderr
    lines = [line for line in completed.stdout.splitlines() if line]
    assert len(lines) == 6, completed.stdout
    sum_eager, sum_compiled, dot_eager, dot_compiled, deterministic, algorithms = (
        int(line) for line in lines
    )
    parent_x = torch.tensor([1.0e16, 1.0, -1.0e16, 2.0], dtype=torch.float64)
    parent_y = torch.tensor([1.0, -1.0, 1.0, 0.5], dtype=torch.float64)
    assert sum_eager == _tbits(torch_ops.repro_sum(parent_x))
    assert sum_compiled == sum_eager
    assert dot_eager == _tbits(torch_ops.repro_dot(parent_x, parent_y))
    assert dot_compiled == dot_eager
    # v2.16.0 torch/_inductor/config.py sets batch_invariant from the env var.
    # Its comment says the mode implies deterministic. The pair below is the
    # measured (config.deterministic, are_deterministic_algorithms_enabled())
    # when only TORCHINDUCTOR_BATCH_INVARIANT=1 is set.
    assert (deterministic, algorithms) == (0, 0)


def test_rounded_chunk_sum_is_a_different_operation() -> None:
    whole = torch.tensor([1.0e16, 1.0, -1.0e16], dtype=torch.float64)
    assert torch_ops.repro_sum(whole).item() == 1.0
    partials = [torch_ops.repro_sum(whole[i : i + 1]) for i in range(3)]
    folded = partials[0]
    for piece in partials[1:]:
        folded = folded + piece
    assert folded.item() == 0.0
    assert _tbits(folded) != _tbits(torch_ops.repro_sum(whole))


def test_jvp_of_repro_sum_along_ones_is_the_exact_count() -> None:
    values = torch.tensor([1.0e16, 1.0, -1.0e16, 2.0], dtype=torch.float64)
    primal, tangent = torch.func.jvp(
        torch_ops.repro_sum,
        (values,),
        (torch.ones_like(values),),
    )
    assert primal.item() == 3.0
    assert tangent.item() == 4.0


def test_torchscript_frontend_names_are_gone() -> None:
    assert not hasattr(torch.jit, "script")
    assert not hasattr(torch.jit, "trace")
    assert not hasattr(torch.jit, "save")
