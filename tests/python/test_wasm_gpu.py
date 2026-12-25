from __future__ import annotations

import subprocess
import sys

import pytest

from rgsafemath._platform import refuse_cuda_stable_library, require_gpu


def test_require_gpu_returns_on_the_host() -> None:
    if sys.platform == "emscripten":
        with pytest.raises(RuntimeError, match="WebAssembly"):
            require_gpu("CUDA")
        return
    require_gpu("CUDA")
    refuse_cuda_stable_library(True)
    refuse_cuda_stable_library(False)


def test_cuda_stable_library_is_refused_on_emscripten(monkeypatch) -> None:
    monkeypatch.setattr("rgsafemath._platform.emscripten", lambda: True)
    with pytest.raises(RuntimeError, match="WebAssembly") as caught:
        refuse_cuda_stable_library(True)
    text = str(caught.value)
    assert "CUDA" in text
    assert "HIP" in text
    refuse_cuda_stable_library(False)


def test_entry_points_raise_when_platform_is_emscripten() -> None:
    if sys.platform == "emscripten":
        from rgsafemath.jax_ops import register_xla_ffi
        from rgsafemath.torch_ops import register_cuda_ops

        for call in (register_cuda_ops, lambda: register_xla_ffi(platform="cuda")):
            with pytest.raises(RuntimeError, match="WebAssembly") as caught:
                call()
            text = str(caught.value)
            assert "CUDA" in text
            assert "HIP" in text
        return
    script = r"""
import sys
sys.platform = "emscripten"
from rgsafemath.jax_ops import register_xla_ffi
from rgsafemath.torch_ops import register_cuda_ops

calls = (register_cuda_ops, lambda: register_xla_ffi(platform="cuda"))
for call in calls:
    try:
        call()
    except RuntimeError as exc:
        text = str(exc)
        if "WebAssembly" not in text or "CUDA" not in text or "HIP" not in text:
            raise SystemExit("unclear refusal: " + text)
    else:
        raise SystemExit("GPU registration was allowed")
print("refused")
"""
    completed = subprocess.run(
        [sys.executable, "-c", script],
        check=False,
        capture_output=True,
        text=True,
    )
    if completed.returncode != 0:
        raise AssertionError(completed.stdout + completed.stderr)
