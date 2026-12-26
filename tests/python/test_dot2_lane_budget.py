"""The long-dot gate pins the native bits. The WGSL shader owns the step count."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import numpy as np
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
