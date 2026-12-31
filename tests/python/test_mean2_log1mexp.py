"""mean2 and log1mexp return with and without the stable library."""

from __future__ import annotations

import os
import pathlib
import subprocess
import sys

import pytest

pytest.importorskip("torch")

_ROOT = pathlib.Path(__file__).resolve().parents[2]
_SO = _ROOT / "build" / "stable" / "librgsafemath_stable.so"
_WORKER = pathlib.Path(__file__).resolve().parent / "mean2_log1mexp_worker.py"


@pytest.mark.parametrize("stable", [False, True])
def test_mean2_and_log1mexp_return(stable: bool) -> None:
    env = os.environ.copy()
    env.pop("RGSAFEMATH_STABLE_LIB", None)
    if stable:
        if not _SO.is_file():
            pytest.skip("build scripts/build_stable_torch.py to enable the stable ABI")
        env["RGSAFEMATH_STABLE_LIB"] = str(_SO)
    proc = subprocess.run(
        [sys.executable, str(_WORKER)],
        env=env,
        cwd=_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stdout + "\n" + proc.stderr
    assert f"worker ok stable={int(stable)}" in proc.stdout
