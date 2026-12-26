"""Generated Doxygen and FORD pages keep links that the site can follow."""

from __future__ import annotations

import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def _repair():
    script = ROOT / "scripts" / "repair_api_docs.py"
    spec = importlib.util.spec_from_file_location("repair_api_docs", script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_doxygen_index_letters_get_anchors(tmp_path: Path):
    repair = _repair()
    (tmp_path / "functions_~.html").write_text(
        '<div class="qindex"><a class="qindex" href="functions_~.html#index_~">~</a></div>'
        '<h3 class="doxsection"><a id="index__7E" name="index__7E"></a>- ~ -</h3>'
        "<ul><li>~OrderedF64()</li></ul>",
        encoding="utf-8",
    )
    (tmp_path / "globals_defs.html").write_text(
        '<div class="qindex"><a class="qindex" href="#index_d">D</a>'
        '<a class="qindex" href="#index_r">R</a></div>'
        "<ul><li>DLPACK_H</li><li>RGSAFEMATH_H</li></ul>",
        encoding="utf-8",
    )
    assert repair.repair_doxygen(tmp_path) == 2
    tilde = (tmp_path / "functions_~.html").read_text(encoding="utf-8")
    assert '<a id="index_~" name="index_~"></a>' in tilde
    defs = (tmp_path / "globals_defs.html").read_text(encoding="utf-8")
    assert '<a id="index_d" name="index_d"></a><li>DLPACK_H' in defs
    assert '<a id="index_r" name="index_r"></a><li>RGSAFEMATH_H' in defs
    assert repair.repair_doxygen(tmp_path) == 0


def test_ford_absolute_type_links_become_relative(tmp_path: Path):
    repair = _repair()
    page = tmp_path / "interface" / "rgsafemath_two_sum.html"
    page.parent.mkdir()
    page.write_text(
        "<a href='/tmp/ws/docs/_build/ford/type/rgsafemath_eft_pair_t.html'>pair</a>"
        "<a href='../type/rgsafemath_sum2_t.html'>sum</a>",
        encoding="utf-8",
    )
    assert repair.repair_ford(tmp_path) == 1
    text = page.read_text(encoding="utf-8")
    assert "href='../type/rgsafemath_eft_pair_t.html'" in text
    assert "href='../type/rgsafemath_sum2_t.html'" in text
    assert "/_build/ford/" not in text
    assert repair.repair_ford(tmp_path) == 0


def test_docs_tasks_run_the_repair():
    pixi = (ROOT / "pixi.toml").read_text(encoding="utf-8")
    assert "scripts/repair_api_docs.py doxygen _build/doxygen/html" in pixi
    assert "scripts/repair_api_docs.py ford _build/ford" in pixi
    conf = (ROOT / "docs/source/conf.py").read_text(encoding="utf-8")
    assert 'app.connect("build-finished", _repair_api_docs, priority=900)' in conf
