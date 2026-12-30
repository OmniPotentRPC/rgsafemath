"""Stable-library public wrappers reach the dispatcher."""

from __future__ import annotations

import json
import os
import pathlib
import subprocess
import sys

import pytest

torch = pytest.importorskip("torch")

_ROOT = pathlib.Path(__file__).resolve().parents[2]
_SO = _ROOT / "build" / "stable" / "librgsafemath_stable.so"
_HERE = pathlib.Path(__file__).resolve().parent


def _env() -> dict[str, str]:
    if not _SO.is_file():
        pytest.skip("build scripts/build_stable_torch.py to enable the stable ABI")
    env = os.environ.copy()
    env["RGSAFEMATH_STABLE_LIB"] = str(_SO)
    return env


def test_stable_public_repro_sum_reaches_the_dispatcher() -> None:
    proc = subprocess.run(
        [sys.executable, str(_HERE / "stable_wrapper_worker.py")],
        env=_env(),
        cwd=_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stdout + "\n" + proc.stderr
    assert "stable-wrapper worker ok" in proc.stdout


def test_stable_public_dtensor_oracles() -> None:
    proc = subprocess.run(
        [sys.executable, str(_HERE / "dtensor_two_rank_probe.py")],
        env=_env(),
        cwd=_ROOT,
        capture_output=True,
        text=True,
        check=False,
        timeout=120,
    )
    assert proc.returncode == 0, proc.stdout + "\n" + proc.stderr
    reports = json.loads(proc.stdout)
    assert {item["repro_sum"] for item in reports} == {3.0}
    assert {item["ozaki"] for item in reports} == {0.0}
    assert {item["residual"] for item in reports} == {-1.0}
    assert {item["partial_stored_sum"] for item in reports} == {1.0}
