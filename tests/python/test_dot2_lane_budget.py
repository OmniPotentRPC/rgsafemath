"""The long-dot gate pins the native bits. The WGSL shader owns the step count."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]


def _find_grep() -> str | None:
    grep = shutil.which("grep")
    if grep is not None:
        return grep
    if sys.platform != "win32":
        return None
    candidates: list[Path] = []
    git = shutil.which("git")
    if git is not None:
        for parent in Path(git).resolve().parents:
            candidates.append(parent / "usr" / "bin" / "grep.exe")
    for env_var in ("ProgramFiles", "ProgramW6432", "ProgramFiles(x86)"):
        root = os.environ.get(env_var)
        if root:
            candidates.append(Path(root) / "Git" / "usr" / "bin" / "grep.exe")
    local_app_data = os.environ.get("LOCALAPPDATA")
    if local_app_data:
        candidates.append(Path(local_app_data) / "Programs" / "Git" / "usr" / "bin" / "grep.exe")
    for candidate in candidates:
        if candidate.is_file():
            return str(candidate)
    return None


def test_shader_states_the_cutoff_and_the_gate_pins_the_bits():
    shader = (ROOT / "python/rgsafemath/webgpu_f64.wgsl").read_text()
    assert "The count does not depend on the values." in shader
    assert "Lengths through 1456151 stay under" in shader
    assert "A dot of 1456152 values is the first" in shader
    assert "A longer dot still writes status 1." not in shader
    gate = (ROOT / "scripts/wasm_webgpu.sh").read_text()
    assert "ok   dot2 ones n=1456000 4136378000000000" in gate
    probe = (ROOT / "scripts/pyodide_webgpu_probe.py").read_text()
    assert '_hex(native_long) != "4136378000000000"' in probe
    assert 'check("dot2 ones n=1456000"' in probe
    assert 'check_not_silent_zero(\n    "dot2 ones n=1456000"' not in probe


def test_find_grep_falls_back_to_git_for_windows(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    git_dir = tmp_path / "Git"
    git_exe = git_dir / "cmd" / "git.exe"
    grep_exe = git_dir / "usr" / "bin" / "grep.exe"
    git_exe.parent.mkdir(parents=True)
    grep_exe.parent.mkdir(parents=True)
    git_exe.write_text("")
    grep_exe.write_text("")

    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(shutil, "which", lambda name: str(git_exe) if name == "git" else None)
    assert _find_grep() == str(grep_exe)

    monkeypatch.setattr(shutil, "which", lambda _name: None)
    monkeypatch.setenv("ProgramFiles", str(tmp_path))
    monkeypatch.delenv("ProgramW6432", raising=False)
    monkeypatch.delenv("ProgramFiles(x86)", raising=False)
    monkeypatch.delenv("LOCALAPPDATA", raising=False)
    assert _find_grep() == str(grep_exe)


def test_status_error_does_not_satisfy_the_long_dot_grep(tmp_path: Path):
    grep = _find_grep()
    if grep is None:
        pytest.skip("needs grep")
    script_line = "ok   dot2 ones n=1456000 4136378000000000"
    good = tmp_path / "good.txt"
    bad = tmp_path / "bad.txt"
    good.write_text("ok   dot2 ones n=1456000 4136378000000000 45409.7 ms\n")
    bad.write_text("ok   dot2 ones n=1456000 RuntimeError: status 1 45409.7 ms\n")
    assert subprocess.call([grep, "-q", script_line, str(good)]) == 0
    assert subprocess.call([grep, "-q", script_line, str(bad)]) == 1


def test_dot2_lanes_wait_grows_with_the_input():
    node = shutil.which("node")
    if node is None:
        import pytest

        pytest.skip("node is not installed")
    module = (ROOT / "python/rgsafemath/webgpu_dispatch.mjs").as_uri()
    long_bytes = 8 + 16 * 1456000
    script = (
        f"import {{ submitBudget }} from {module!r};"
        f"console.log(submitBudget(0), submitBudget({long_bytes}));"
    )
    out = subprocess.check_output([node, "--input-type=module", "-e", script], text=True)
    base, long_wait = (int(part) for part in out.split())
    assert base == 120000
    # SwiftShader took about 0.19 ms per pair. The long dot needs well over two minutes.
    assert long_wait >= 120000 + 1456000 * 0.4
    source = (ROOT / "python/rgsafemath/webgpu_dispatch.mjs").read_text()
    assert "const timeout = timeoutMs ?? submitBudget(input.byteLength);" in source
    assert 'withTimeout(device.queue.onSubmittedWorkDone(), timeout, "dot2 lanes")' in source


def test_python_waits_longer_than_the_runner(monkeypatch):
    node = shutil.which("node")
    if node is None:
        pytest.skip("node is not installed")
    from rgsafemath import webgpu

    waits = []

    def runner(args, timeout):
        waits.append(timeout)
        return 0, bytes(12), ""

    monkeypatch.setattr(webgpu, "_run", runner)
    pairs = (1, 1456000)
    for count in pairs:
        webgpu.dispatch_many("dot2", [np.zeros(1 + 2 * count)])
    module = (ROOT / "python/rgsafemath/webgpu_dispatch.mjs").as_uri()
    sizes = [8 + 16 * count for count in pairs]
    script = (
        f"import {{ submitBudget }} from {module!r};"
        f"console.log(...{sizes}.map((size) => submitBudget(size)));"
    )
    out = subprocess.check_output([node, "--input-type=module", "-e", script], text=True)
    for wait, inner in zip(waits, out.split(), strict=True):
        assert wait * 1000 > int(inner)
