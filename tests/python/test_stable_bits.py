"""Negated views and ZeroTensor stay on the stable-library path."""

from __future__ import annotations

import os
import pathlib
import subprocess
import sys

import pytest

pytest.importorskip("torch")

_ROOT = pathlib.Path(__file__).resolve().parents[2]
_SO = _ROOT / "build" / "stable" / "librgsafemath_stable.so"
_HERE = pathlib.Path(__file__).resolve().parent


def test_stable_neg_view_and_zerotensor() -> None:
    if not _SO.is_file():
        pytest.skip("build scripts/build_stable_torch.py to enable the stable ABI")
    env = os.environ.copy()
    env["RGSAFEMATH_STABLE_LIB"] = str(_SO)
    proc = subprocess.run(
        [sys.executable, str(_HERE / "stable_bits_worker.py")],
        env=env,
        cwd=_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stdout + "\n" + proc.stderr
    assert "stable-bits worker ok" in proc.stdout
