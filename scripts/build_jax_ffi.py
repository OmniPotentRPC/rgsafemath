"""Build XLA FFI handlers against the active JAX install on Linux."""

from __future__ import annotations

import argparse
import os
import re
import shlex
from pathlib import Path

if __package__:
    from . import native_build as native
else:
    import native_build as native

ROOT = native.ROOT
SOURCE = ROOT / "integrations" / "jax_ffi"
OUT = ROOT / "build" / "jax"


def build(arch: str | None) -> dict[str, Path]:
    import jax

    nvcc = native.find_nvcc() if arch else None
    toolkit = native.cuda_toolkit(nvcc) if nvcc else None
    if arch and not toolkit:
        raise SystemExit("CUDA requires nvcc, cuda_runtime.h and libcudart.so in one toolkit")
    archive = native.build_staticlib()
    OUT.mkdir(parents=True, exist_ok=True)
    flags = [
        *shlex.split(os.environ.get("CXX") or "c++"),
        *shlex.split(os.environ.get("CXXFLAGS", "")),
        "-std=c++17",
        "-O2",
        "-fno-fast-math",
        "-ffp-contract=off",
        "-fPIC",
        "-shared",
        "-Wl,-z,defs",
        f"-I{ROOT / 'include'}",
        "-isystem",
        str(jax.ffi.include_dir()),
    ]
    cpu = OUT / "librgsafemath_jax_ffi.so"
    native.run(
        [
            *flags,
            "-fopenmp",
            str(SOURCE / "rgsafemath_jax_ffi.cpp"),
            str(archive),
            "-lm",
            "-ldl",
            "-lpthread",
            "-o",
            str(cpu),
        ]
    )
    paths = {"RGSAFEMATH_JAX_FFI_LIB": cpu}
    if toolkit:
        include, runtime = toolkit
        kernels = OUT / "librgsafemath_cuda_ops.so"
        handler = OUT / "librgsafemath_jax_cuda_ffi.so"
        native.run(
            [
                str(nvcc),
                "-std=c++17",
                "-O3",
                "--fmad=false",
                "-Xcompiler",
                "-fPIC",
                "-shared",
                f"-arch={arch}",
                str(native.CU),
                "-o",
                str(kernels),
            ]
        )
        # The handler uses cudaMemsetAsync on the stream supplied by XLA.
        # Link the runtime here even if another module also loads it.
        native.run(
            [
                *flags,
                "-isystem",
                str(include),
                "-x",
                "c++",
                str(SOURCE / "rgsafemath_jax_cuda_ffi.cu"),
                "-x",
                "none",
                f"-L{OUT}",
                "-lrgsafemath_cuda_ops",
                str(runtime),
                f"-Wl,-rpath,{runtime.parent}",
                "-Wl,-rpath,$ORIGIN",
                "-o",
                str(handler),
            ]
        )
        paths["RGSAFEMATH_CUDA_OPS_LIB"] = kernels
        paths["RGSAFEMATH_JAX_CUDA_FFI_LIB"] = handler
    return paths


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cuda-arch", help="also build CUDA kernels for a target such as sm_90")
    args = parser.parse_args()
    if args.cuda_arch is not None and not re.fullmatch(r"sm_[0-9]+[af]?", args.cuda_arch):
        parser.error("expected a CUDA architecture such as sm_90")
    for name, path in build(args.cuda_arch).items():
        print(f"export {name}={shlex.quote(str(path))}")


if __name__ == "__main__":
    main()
