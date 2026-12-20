#!/usr/bin/env python3
"""Build the optional LibTorch stable-ABI library.

Not part of ``pip install``, Maturin, CMake, or Meson. CPU kernels link
``librgsafemath.a``. When ``nvcc`` is on ``PATH`` or ``RGSAFEMATH_NVCC`` is
set, the existing CUDA translation unit is compiled and linked too.

Every stable-ABI symbol this library calls is checked against the installed
PyTorch headers before the compiler runs.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CPP = ROOT / "integrations" / "torch_stable" / "rgsafemath_stable.cpp"
CU = ROOT / "integrations" / "gpu_ozaki" / "rgsafemath_cuda_ops.cu"
OUT_DIR = ROOT / "build" / "stable"
SO = OUT_DIR / "librgsafemath_stable.so"
CUDA_OBJ = OUT_DIR / "rgsafemath_cuda_ops.o"
REPORT = OUT_DIR / "build-report.json"
STATIC = ROOT / "target" / "release" / "librgsafemath.a"

# Substrings that must appear in the torch 2.16 headers this file includes.
HEADER_NEEDLES: dict[str, tuple[str, ...]] = {
    "torch/csrc/stable/library.h": (
        "STABLE_TORCH_LIBRARY",
        "STABLE_TORCH_LIBRARY_IMPL",
        "TORCH_BOX",
        "torch_library_impl_v2",
        "torch_library_def_with_tags",
    ),
    "torch/csrc/stable/macros.h": ("STABLE_TORCH_ERROR_CODE_CHECK",),
    "torch/headeronly/util/Exception.h": ("STD_TORCH_CHECK",),
    "torch/headeronly/core/enum_tag.h": ("pt2_compliant_tag",),
    "torch/headeronly/core/ScalarType.h": ("Double", "BFloat16"),
    "torch/csrc/stable/ops.h": (
        "inline torch::stable::Tensor empty_like",
        "inline torch::stable::Tensor contiguous",
        "inline torch::stable::Tensor new_empty",
    ),
    "torch/csrc/stable/tensor_struct.h": (
        "get_device_index()",
        "bool is_conj()",
        "bool is_neg()",
        "mutable_data_ptr()",
        "const_data_ptr()",
    ),
    "torch/csrc/stable/version.h": ("TORCH_VERSION_2_16_0",),
    "torch/csrc/inductor/aoti_torch/c/shim.h": ("aoti_torch_get_current_cuda_stream",),
}

CUDA_SYMBOLS = (
    "rgsafemath_cuda_sum2_f64",
    "rgsafemath_cuda_repro_sum_f64",
    "rgsafemath_cuda_dot2_f64",
    "rgsafemath_cuda_repro_dot_f64",
    "rgsafemath_cuda_erfcx_f64",
    "rgsafemath_cuda_erfcx_deriv_f64",
)


def run(cmd: list[str], cwd: Path | None = None, env: dict[str, str] | None = None) -> None:
    print("+", " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=cwd, env=env, check=True)


def nm_defined(path: Path) -> set[str]:
    text = subprocess.check_output(["nm", "-g", str(path)], text=True, errors="replace")
    names: set[str] = set()
    for line in text.splitlines():
        parts = line.split()
        if len(parts) >= 3 and parts[-2] in {"T", "t", "W", "D", "B"}:
            names.add(parts[-1])
    return names


def nm_dynamic(path: Path) -> set[str]:
    text = subprocess.check_output(["nm", "-D", str(path)], text=True, errors="replace")
    names: set[str] = set()
    for line in text.splitlines():
        parts = line.split()
        if len(parts) >= 3 and parts[-2] in {"T", "W"}:
            names.add(parts[-1])
    return names


def preflight(include: Path, torch_lib: Path, link_cuda: bool) -> None:
    missing: list[str] = []
    for rel, needles in HEADER_NEEDLES.items():
        path = include / rel
        if not path.is_file():
            missing.append(f"missing header {path}")
            continue
        text = path.read_text(encoding="utf-8", errors="replace")
        for needle in needles:
            if needle not in text:
                missing.append(f"{rel} does not contain {needle!r}")
    cpu = torch_lib / "libtorch_cpu.so"
    dynamic = nm_dynamic(cpu)
    symbols = (
        "aoti_torch_library_def",
        "torch_library_def_with_tags",
        "torch_library_impl_v2",
    )
    for symbol in symbols:
        if symbol not in dynamic:
            missing.append(f"{cpu} does not export {symbol}")
    if link_cuda:
        cuda = torch_lib / "libtorch_cuda.so"
        cuda_dynamic = nm_dynamic(cuda)
        if "aoti_torch_get_current_cuda_stream" not in cuda_dynamic:
            missing.append(f"{cuda} does not export aoti_torch_get_current_cuda_stream")
    if missing:
        raise SystemExit("stable ABI preflight failed:\n" + "\n".join(missing))


def find_nvcc() -> Path | None:
    env = os.environ.get("RGSAFEMATH_NVCC")
    if env and Path(env).is_file():
        return Path(env)
    found = shutil.which("nvcc")
    if found:
        return Path(found)
    default = Path("/usr/local/cuda/bin/nvcc")
    if default.is_file():
        return default
    return None


def cuda_runtime_include() -> Path | None:
    try:
        import nvidia.cuda_runtime as runtime
    except ImportError:
        runtime = None
    if runtime is not None:
        include = Path(runtime.__file__).resolve().parent / "include"
        if (include / "cuda_runtime.h").is_file():
            return include
    for key in ("CUDA_HOME", "CUDA_PATH"):
        root = os.environ.get(key)
        if root and (Path(root) / "include" / "cuda_runtime.h").is_file():
            return Path(root) / "include"
    return None


def find_libcudart() -> Path | None:
    """Return a libcudart shared object. Prefer the CUDA 12 SONAME for nvcc 12."""
    candidates: list[Path] = []
    try:
        import nvidia
    except ImportError:
        nvidia = None
    if nvidia is not None:
        root = Path(nvidia.__file__).resolve().parent
        candidates.extend(path for path in root.rglob("libcudart.so*") if path.is_file())
    torch_lib = Path(__import__("torch").__file__).resolve().parent / "lib"
    candidates.extend(path for path in torch_lib.glob("libcudart.so*") if path.is_file())
    if not candidates:
        return None
    for path in candidates:
        if path.name == "libcudart.so.12":
            return path
    return candidates[0]


def ensure_staticlib(force: bool) -> Path:
    if STATIC.is_file() and not force:
        return STATIC
    env = os.environ.copy()
    env.setdefault("RUSTFLAGS", "-C relocation-model=pic")
    run(
        ["cargo", "build", "--release", "-p", "rgsafemath-capi"],
        cwd=ROOT,
        env=env,
    )
    if not STATIC.is_file():
        raise SystemExit(f"missing {STATIC}")
    return STATIC


def rebuild_staticlib_pic() -> None:
    env = os.environ.copy()
    flags = env.get("RUSTFLAGS", "")
    if "-C relocation-model=pic" not in flags:
        env["RUSTFLAGS"] = (flags + " -C relocation-model=pic").strip()
    run(
        ["cargo", "build", "--release", "-p", "rgsafemath-capi"],
        cwd=ROOT,
        env=env,
    )


def nvcc_command(nvcc: Path, *, both_archs: bool) -> list[str]:
    include = cuda_runtime_include()
    if include is None:
        raise SystemExit("nvcc is available but cuda_runtime.h was not found")
    nvcc_include = nvcc.resolve().parents[1] / "include"
    cmd = [
        str(nvcc),
        "-O3",
        "-std=c++17",
        "--fmad=false",
        "-Xcompiler",
        "-fPIC",
        "-c",
    ]
    if both_archs:
        cmd.extend(
            [
                "-gencode",
                "arch=compute_80,code=sm_80",
                "-gencode",
                "arch=compute_120,code=sm_120",
            ]
        )
    else:
        cmd.extend(["-arch=sm_120"])
    cmd.append(f"-I{include}")
    if nvcc_include.is_dir():
        cmd.append(f"-I{nvcc_include}")
    cmd.extend([str(CU), "-o", str(CUDA_OBJ)])
    return cmd


def compile_cuda(nvcc: Path) -> list[str]:
    cmd = nvcc_command(nvcc, both_archs=True)
    fresh = CUDA_OBJ.is_file() and CUDA_OBJ.stat().st_mtime >= CU.stat().st_mtime
    if fresh:
        defined = nm_defined(CUDA_OBJ)
        if all(name in defined for name in CUDA_SYMBOLS):
            return cmd
    try:
        run(cmd)
    except subprocess.CalledProcessError:
        cmd = nvcc_command(nvcc, both_archs=False)
        run(cmd)
    defined = nm_defined(CUDA_OBJ)
    missing = [name for name in CUDA_SYMBOLS if name not in defined]
    if missing:
        raise SystemExit(f"{CUDA_OBJ} is missing {missing}")
    return cmd


def cxx_flags(cxx: str, include: Path, cuda: bool) -> list[str]:
    cmd = [
        cxx,
        "-fPIC",
        "-std=c++17",
        "-O2",
        "-ffp-contract=off",
        "-Wall",
        "-Wextra",
        "-Wno-unused-function",
        f"-I{include}",
        f"-I{ROOT / 'include'}",
    ]
    if cuda:
        cmd.append("-DRGSAFEMATH_STABLE_WITH_CUDA")
    return cmd


def link_command(
    cxx: str,
    torch_lib: Path,
    staticlib: Path,
    host_obj: Path,
    cuda_obj: Path | None,
    cudart: Path | None,
) -> list[str]:
    cmd = [
        cxx,
        "-shared",
        "-o",
        str(SO),
        str(host_obj),
    ]
    if cuda_obj is not None:
        cmd.append(str(cuda_obj))
    cmd.extend(
        [
            "-Wl,--whole-archive",
            str(staticlib),
            "-Wl,--no-whole-archive",
            f"-L{torch_lib}",
            "-Wl,--no-as-needed",
        ]
    )
    if cuda_obj is not None:
        cmd.extend(["-ltorch_cuda", "-lc10_cuda"])
    cmd.extend(["-ltorch_cpu", "-ltorch", "-lc10"])
    if cuda_obj is not None and cudart is not None:
        cmd.extend([str(cudart), f"-Wl,-rpath,{cudart.parent}"])
    cmd.extend(
        [
            f"-Wl,-rpath,{torch_lib}",
            "-Wl,-z,defs",
            "-lpthread",
            "-ldl",
            "-lm",
        ]
    )
    return cmd


def newer(path: Path, stamp: float) -> bool:
    return path.is_file() and path.stat().st_mtime >= stamp


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force", action="store_true", help="rebuild even if outputs are newer")
    args = parser.parse_args()

    import torch

    include = Path(torch.__file__).resolve().parent / "include"
    torch_lib = Path(torch.__file__).resolve().parent / "lib"
    nvcc = find_nvcc()
    preflight(include, torch_lib, link_cuda=nvcc is not None)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    inputs = [CPP, Path(__file__), STATIC]
    if nvcc is not None:
        inputs.append(CU)
    if (
        not args.force
        and newer(SO, max(path.stat().st_mtime for path in inputs if path.is_file()))
        and REPORT.is_file()
    ):
        previous = json.loads(REPORT.read_text(encoding="utf-8"))
        cuda_ok = previous.get("cuda_object_compiled") is True or nvcc is None
        if cuda_ok and previous.get("torch_version") == torch.__version__:
            print(
                f"stable up-to-date torch={torch.__version__} so={SO} "
                f"cuda_linked={int(bool(previous.get('cuda_linked')))}",
                flush=True,
            )
            return

    cxx = shutil.which("g++")
    if cxx is None:
        raise SystemExit("g++ is required to build librgsafemath_stable.so")
    staticlib = ensure_staticlib(force=False)
    cuda_cmd: list[str] | None = None
    cuda_obj: Path | None = None
    if nvcc is not None:
        cuda_cmd = compile_cuda(nvcc)
        cuda_obj = CUDA_OBJ
    if cuda_obj is not None:
        cudart = find_libcudart()
        if cudart is None:
            raise SystemExit(f"CUDA object {cuda_obj} is built but libcudart was not found")
    else:
        cudart = None
    host_obj = OUT_DIR / "rgsafemath_stable.o"
    compile_cmd = cxx_flags(cxx, include, cuda_obj is not None) + [
        "-c",
        str(CPP),
        "-o",
        str(host_obj),
    ]
    run(compile_cmd)
    cmd = link_command(cxx, torch_lib, staticlib, host_obj, cuda_obj, cudart)
    note = ""
    try:
        run(cmd)
    except subprocess.CalledProcessError:
        print("link failed; rebuilding librgsafemath.a with -C relocation-model=pic", flush=True)
        rebuild_staticlib_pic()
        try:
            run(cmd)
        except subprocess.CalledProcessError:
            if cuda_obj is not None:
                print(
                    "CUDA link failed. The compiled object is "
                    f"{cuda_obj}. A CPU-only library is not substituted "
                    "when nvcc already compiled the kernels.",
                    flush=True,
                )
            raise
        note = "retried with pic staticlib"
    defined = nm_dynamic(SO)
    if "rgsafemath_stable_cuda_compiled" not in defined:
        # The symbol may be hidden from the dynamic table if the linker dropped it.
        # `nm -g` still sees a defined global in a non-stripped shared object.
        defined |= nm_defined(SO)
    if "rgsafemath_stable_cuda_compiled" not in defined:
        raise SystemExit(f"{SO} does not define rgsafemath_stable_cuda_compiled")
    linked_cuda = cuda_obj is not None and all(
        name in defined or name in nm_defined(SO) for name in CUDA_SYMBOLS
    )
    if cuda_obj is not None and not linked_cuda:
        present = nm_defined(SO)
        missing = [name for name in CUDA_SYMBOLS if name not in present]
        raise SystemExit(f"{SO} does not include CUDA symbols {missing}")
    version = subprocess.check_output([str(nvcc), "--version"], text=True) if nvcc else ""
    report = {
        "torch_version": torch.__version__,
        "cxx": cxx,
        "cxx_command": compile_cmd + cmd,
        "nvcc": str(nvcc) if nvcc else None,
        "nvcc_version": version,
        "nvcc_command": cuda_cmd,
        "cuda_object": str(CUDA_OBJ) if cuda_obj else None,
        "cuda_object_compiled": cuda_obj is not None,
        "cuda_symbols": list(CUDA_SYMBOLS) if cuda_obj is not None else [],
        "cuda_linked": linked_cuda,
        "so": str(SO),
        "staticlib": str(staticlib),
        "preflight_ok": True,
        "note": note,
    }
    # `log` is only set in the except branch. Record the retry honestly.
    REPORT.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(
        f"stable torch={torch.__version__} so={SO} cuda_linked={int(linked_cuda)} "
        f"cuda_syms={len(report['cuda_symbols'])}",
        flush=True,
    )


if __name__ == "__main__":
    try:
        main()
    except subprocess.CalledProcessError as exc:
        raise SystemExit(exc.returncode) from exc
