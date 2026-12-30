"""Optional LibTorch stable ABI. The default import does not load it."""

from __future__ import annotations

import importlib.util
import os
import pathlib
import subprocess
import sys

import pytest

torch = pytest.importorskip("torch")

_ROOT = pathlib.Path(__file__).resolve().parents[2]
_SO = _ROOT / "build" / "stable" / "librgsafemath_stable.so"
_WORKER = pathlib.Path(__file__).resolve().parent / "stable_abi_worker.py"


def test_stable_library_is_opt_in() -> None:
    from rgsafemath import torch_ops

    if os.environ.get("RGSAFEMATH_STABLE_LIB"):
        assert torch_ops.stable_library_loaded() is True
        return
    assert torch_ops.stable_library_loaded() is False
    assert torch_ops.stable_library_path() is None
    assert torch_ops.stable_cuda_compiled() is False


def test_stable_preflight_finds_the_installed_headers(monkeypatch) -> None:
    """conda-forge puts the stable headers in the prefix, not under torch/include."""
    script = _ROOT / "scripts" / "build_stable_torch.py"
    monkeypatch.syspath_prepend(str(script.parent))
    spec = importlib.util.spec_from_file_location("build_stable_torch", script)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    include, torch_lib = module.installed_torch_paths()
    assert (include / "torch/csrc/stable/version.h").is_file()
    assert (torch_lib / "libtorch_cpu.so").is_file() or (torch_lib / "torch_cpu.dll").is_file()
    module.preflight(include, torch_lib, link_cuda=False)


def test_stable_library_matches_eager_and_aoti(tmp_path) -> None:
    if not _SO.is_file():
        pytest.skip("build scripts/build_stable_torch.py to enable the stable ABI")
    env = os.environ.copy()
    env["RGSAFEMATH_STABLE_LIB"] = str(_SO)
    # Identical operator names and shapes can reuse Python-only packages.
    # Compile the stable library in its own cache even in a fresh process.
    root = pathlib.Path(env.get("TORCHINDUCTOR_CACHE_DIR", tmp_path))
    env["TORCHINDUCTOR_CACHE_DIR"] = str(root / "stable-abi")
    proc = subprocess.run(
        [sys.executable, str(_WORKER)],
        env=env,
        cwd=_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stdout + "\n" + proc.stderr
    assert "stable-abi worker ok" in proc.stdout
