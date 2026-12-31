"""Shared inputs for the optional Linux tensor and XLA libraries."""

from __future__ import annotations

import json
import os
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

if __package__:
    from .meson_cargo_build import rustflags_from_env
else:
    from meson_cargo_build import rustflags_from_env

ROOT = Path(__file__).resolve().parents[1]
CU = ROOT / "integrations" / "gpu_ozaki" / "rgsafemath_cuda_ops.cu"


def run(cmd: list[str], cwd: Path | None = None, env: dict[str, str] | None = None) -> None:
    print("+", shlex.join(cmd), file=sys.stderr, flush=True)
    subprocess.run(cmd, cwd=cwd, env=env, check=True, stdout=sys.stderr)


def find_nvcc() -> Path | None:
    env = os.environ.get("RGSAFEMATH_NVCC")
    if env:
        if not Path(env).is_file():
            raise SystemExit(f"RGSAFEMATH_NVCC does not name a compiler: {env}")
        return Path(env).resolve()
    for key in ("CUDA_HOME", "CUDA_PATH", "EBROOTCUDA"):
        if os.environ.get(key):
            compiler = Path(os.environ[key]) / "bin" / "nvcc"
            if compiler.is_file():
                return compiler
    found = shutil.which("nvcc")
    if found:
        return Path(found)
    default = Path("/usr/local/cuda/bin/nvcc")
    if default.is_file():
        return default
    return None


def cuda_toolkit(nvcc: Path) -> tuple[Path, Path] | None:
    """Use the headers and dynamic runtime that belong to this compiler."""
    root = nvcc.resolve().parents[1]
    include = root / "include"
    if (include / "cuda_runtime.h").is_file():
        for lib in (root / "lib64", root / "lib"):
            runtime = lib / "libcudart.so"
            if runtime.is_file():
                return include, runtime
    return None


def pic_environment() -> dict[str, str]:
    """Keep the caller's flags, including flags containing spaces, and request PIC."""
    env = os.environ.copy()
    flags = rustflags_from_env(env)
    flags.append("-Crelocation-model=pic")
    env["CARGO_ENCODED_RUSTFLAGS"] = "\x1f".join(flags)
    env.pop("RUSTFLAGS", None)
    return env


def static_archive(messages: str) -> Path:
    """Accept only the C ABI archive emitted by this invocation of Cargo."""
    manifest = ROOT / "crates" / "rgsafemath-capi" / "Cargo.toml"
    for line in messages.splitlines():
        if not line.startswith("{"):
            continue
        item = json.loads(line)
        if (
            item.get("reason") == "compiler-artifact"
            and Path(item["manifest_path"]) == manifest
            and "staticlib" in item["target"]["crate_types"]
        ):
            for filename in item["filenames"]:
                path = Path(filename)
                if path.name == "librgsafemath.a" and path.is_file():
                    return path
    raise SystemExit("Cargo did not produce librgsafemath.a for rgsafemath-capi")


def build_staticlib() -> Path:
    """Honor the selected target, output directory and Cargo configuration."""
    cmd = [
        "cargo",
        "build",
        "--locked",
        "--release",
        "-p",
        "rgsafemath-capi",
        "--message-format=json-render-diagnostics",
    ]
    print("+", shlex.join(cmd), file=sys.stderr, flush=True)
    result = subprocess.run(
        cmd, cwd=ROOT, env=pic_environment(), check=True, text=True, stdout=subprocess.PIPE
    )
    return static_archive(result.stdout)


def embed_ptx(header: Path) -> None:
    """Compile the nvptx kernels and write the header of ``rgsafemath_cuda_rows.hpp``.

    The nvptx ABI is unstable in Rust. A stable compiler takes it with
    ``RUSTC_BOOTSTRAP`` and links with ``llvm-bitcode-linker`` from
    ``rustup component add llvm-bitcode-linker llvm-tools``.
    """
    target = header.parent / "nvptx"
    env = os.environ.copy()
    env["RUSTC_BOOTSTRAP"] = "1"
    env["CARGO_TARGET_DIR"] = str(target)
    run(
        [
            "cargo",
            "rustc",
            "-p",
            "rgsafemath-core",
            "--release",
            "--locked",
            "--no-default-features",
            "--features",
            "nvptx-kernel",
            "--target",
            "nvptx64-nvidia-cuda",
            "--crate-type",
            "cdylib",
            "--",
            "-C",
            "panic=abort",
            "-C",
            "target-cpu=sm_70",
        ],
        cwd=ROOT,
        env=env,
    )
    ptx = target / "nvptx64-nvidia-cuda" / "release" / "rgsafemath_core.ptx"
    text = ptx.read_text(encoding="utf-8")
    if ")RGSPTX" in text:
        raise SystemExit(f"{ptx} contains the embed delimiter")
    header.parent.mkdir(parents=True, exist_ok=True)
    body = '#pragma once\nstatic const char rgsafemath_fold_ptx[] = R"RGSPTX(\n' + text + '\n)RGSPTX";\n'
    if not header.is_file() or header.read_text(encoding="utf-8") != body:
        header.write_text(body, encoding="utf-8")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("usage: native_build.py DIR writes DIR/rgsafemath_fold_ptx.h")
    embed_ptx(Path(sys.argv[1]).resolve() / "rgsafemath_fold_ptx.h")
