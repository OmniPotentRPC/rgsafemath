"""The long-dot gate pins the native bits. The WGSL shader owns the step count."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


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


@pytest.mark.skipif(shutil.which("grep") is None, reason="needs grep")
def test_status_error_does_not_satisfy_the_long_dot_grep(tmp_path: Path):
    script_line = "ok   dot2 ones n=1456000 4136378000000000"
    good = tmp_path / "good.txt"
    bad = tmp_path / "bad.txt"
    good.write_text("ok   dot2 ones n=1456000 4136378000000000 45409.7 ms\n")
    bad.write_text("ok   dot2 ones n=1456000 RuntimeError: status 1 45409.7 ms\n")
    grep = shutil.which("grep")
    assert subprocess.call([grep, "-q", script_line, str(good)]) == 0
    assert subprocess.call([grep, "-q", script_line, str(bad)]) == 1
