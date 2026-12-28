"""Shared inputs for the optional Linux tensor and XLA libraries."""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CU = ROOT / "integrations" / "gpu_ozaki" / "rgsafemath_cuda_ops.cu"
STATIC = ROOT / "target" / "release" / "librgsafemath.a"


def run(cmd: list[str], cwd: Path | None = None, env: dict[str, str] | None = None) -> None:
    print("+", " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=cwd, env=env, check=True)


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


def build_staticlib() -> Path:
    """Let Cargo check all archive inputs, including a change of compiler flags."""
    env = os.environ.copy()
    flags = env.get("RUSTFLAGS", "")
    if "-C relocation-model=pic" not in flags:
        env["RUSTFLAGS"] = (flags + " -C relocation-model=pic").strip()
    run(["cargo", "build", "--locked", "--release", "-p", "rgsafemath-capi"], cwd=ROOT, env=env)
    if not STATIC.is_file():
        raise SystemExit(f"missing {STATIC}")
    return STATIC
