"""A build must not pick up an old archive from a different Cargo target."""

import json
from pathlib import Path

import pytest


@pytest.fixture
def native(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2]))
    from scripts import native_build

    return native_build


def test_archive_follows_artifact(native, tmp_path):
    output = tmp_path / "custom target" / "librgsafemath.a"
    output.parent.mkdir()
    output.touch()
    item = {
        "reason": "compiler-artifact",
        "manifest_path": str(native.ROOT / "crates" / "rgsafemath-capi" / "Cargo.toml"),
        "target": {"crate_types": ["lib", "staticlib", "cdylib"]},
        "filenames": [str(output.with_suffix(".so")), str(output)],
        "fresh": True,
    }
    assert native.static_archive("a diagnostic\n" + json.dumps(item)) == output
    with pytest.raises(SystemExit, match="librgsafemath.a"):
        native.static_archive(json.dumps(dict(item, manifest_path="other/Cargo.toml")))
    output.rename(output.with_suffix(".old"))
    with pytest.raises(SystemExit, match="librgsafemath.a"):
        native.static_archive(json.dumps(item))


def test_pic_preserves_encoded_flags(native, monkeypatch):
    monkeypatch.setenv("RUSTFLAGS", "-Copt-level=2 -Cpanic=abort")
    monkeypatch.delenv("CARGO_ENCODED_RUSTFLAGS", raising=False)
    assert native.pic_environment()["CARGO_ENCODED_RUSTFLAGS"].split("\x1f") == [
        "-Copt-level=2",
        "-Cpanic=abort",
        "-Crelocation-model=pic",
    ]
    encoded = "-L/path with spaces\x1f-Crelocation-model=static"
    monkeypatch.setenv("CARGO_ENCODED_RUSTFLAGS", encoded)
    env = native.pic_environment()
    assert env["CARGO_ENCODED_RUSTFLAGS"] == encoded + "\x1f-Crelocation-model=pic"
    assert "RUSTFLAGS" not in env
