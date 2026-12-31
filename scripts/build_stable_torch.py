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
from pathlib import Path

if __package__:
    from . import native_build as native
else:
    import native_build as native

ROOT, CU = native.ROOT, native.CU
run = native.run
CPP = ROOT / "integrations" / "torch_stable" / "rgsafemath_stable.cpp"
OUT_DIR = ROOT / "build" / "stable"
SO = OUT_DIR / "librgsafemath_stable.so"
CUDA_OBJ = OUT_DIR / "rgsafemath_cuda_ops.o"
REPORT = OUT_DIR / "build-report.json"

# Substrings that must appear in the torch 2.15 and later headers this file includes.
HEADER_NEEDLES: dict[str, tuple[str, ...]] = {
    "torch/csrc/stable/library.h": (
        "STABLE_TORCH_LIBRARY",
        "STABLE_TORCH_LIBRARY_IMPL",
        "TORCH_BOX",
        "torch_library_impl",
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
        "inline torch::stable::Tensor to(",
    ),
    "torch/csrc/stable/tensor_struct.h": (
        "get_device_index()",
        "mutable_data_ptr()",
        "const_data_ptr()",
        "storage_offset()",
        "element_size()",
    ),
    "torch/csrc/stable/version.h": ("TORCH_VERSION_2_15_0",),
    "torch/csrc/inductor/aoti_torch/c/shim.h": ("aoti_torch_get_current_cuda_stream",),
}

# Also required once the headers define TORCH_VERSION_2_16_0.
HEADER_NEEDLES_2_16: dict[str, tuple[str, ...]] = {
    "torch/csrc/stable/library.h": ("torch_library_impl_v2",),
    "torch/csrc/stable/tensor_struct.h": ("bool is_conj()", "bool is_neg()"),
}

CUDA_SYMBOLS = (
    "rgsafemath_cuda_sum2_f64",
    "rgsafemath_cuda_repro_sum_f64",
    "rgsafemath_cuda_dot2_f64",
    "rgsafemath_cuda_repro_dot_f64",
    "rgsafemath_cuda_erfcx_f64",
    "rgsafemath_cuda_erfcx_deriv_f64",
)


def nm_symbols(path: Path, option: str, kinds: set[str]) -> set[str]:
    nm = shutil.which("nm")
    if nm is None:
        raise SystemExit("nm is required to inspect the native library")
    text = subprocess.check_output([nm, option, str(path)], text=True, errors="replace")
    return {p[-1] for line in text.splitlines() if len(p := line.split()) >= 3 and p[-2] in kinds}


def nm_defined(path: Path) -> set[str]:
    return nm_symbols(path, "-g", {"T", "t", "W", "D", "B"})


def nm_dynamic(path: Path) -> set[str]:
    return nm_symbols(path, "-D", {"T", "W"})


def preflight(include: Path, torch_lib: Path, link_cuda: bool) -> None:
    missing: list[str] = []
    version = include / "torch/csrc/stable/version.h"
    has_2_16 = version.is_file() and "TORCH_VERSION_2_16_0" in version.read_text(encoding="utf-8")
    required = dict(HEADER_NEEDLES)
    if has_2_16:
        for rel, needles in HEADER_NEEDLES_2_16.items():
            required[rel] += needles
    for rel, needles in required.items():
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
        "torch_library_impl_v2" if has_2_16 else "torch_library_impl",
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
        for directory in runtime.__path__:
            include = Path(directory) / "include"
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
        for directory in nvidia.__path__:
            root = Path(directory)
            candidates.extend(path for path in root.rglob("libcudart.so*") if path.is_file())
    torch_lib = Path(__import__("torch").__file__).resolve().parent / "lib"
    candidates.extend(path for path in torch_lib.glob("libcudart.so*") if path.is_file())
    if not candidates:
        return None
    for path in candidates:
        if path.name == "libcudart.so.12":
            return path
    return candidates[0]


def nvcc_command(nvcc: Path) -> list[str]:
    toolkit = native.cuda_toolkit(nvcc)
    include = toolkit[0] if toolkit else cuda_runtime_include()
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
    available = subprocess.check_output([str(nvcc), "--list-gpu-code"], text=True).split()
    targets = [n for n in ("80", "90", "120") if f"sm_{n}" in available]
    if not targets:
        raise SystemExit("nvcc must support at least one of sm_80, sm_90 or sm_120")
    for n in targets:
        cmd.extend(["-gencode", f"arch=compute_{n},code=sm_{n}"])
    # Keep one PTX image for newer devices on a host with an older toolkit.
    cmd.extend(["-gencode", f"arch=compute_{targets[0]},code=compute_{targets[0]}"])
    cmd.append(f"-I{include}")
    if nvcc_include.is_dir():
        cmd.append(f"-I{nvcc_include}")
    cmd.extend([str(CU), "-o", str(CUDA_OBJ)])
    return cmd


def compile_cuda(nvcc: Path) -> list[str]:
    cmd = nvcc_command(nvcc)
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


def installed_torch_paths() -> tuple[Path, Path]:
    """Headers and ``libtorch`` for the installed PyTorch.

    A wheel keeps both under the package directory. conda-forge keeps the
    headers in the prefix include directory. ``cpp_extension`` already
    searches both, which is where a pixi environment with ``pytorch-cpu``
    puts ``torch/csrc/stable/version.h``.
    """
    import torch
    from torch.utils import cpp_extension

    package = Path(torch.__file__).resolve().parent
    include = package / "include"
    torch_lib = package / "lib"
    for candidate in (Path(path) for path in cpp_extension.include_paths()):
        if (candidate / "torch/csrc/stable/version.h").is_file():
            include = candidate
            break
    for candidate in (Path(path) for path in cpp_extension.library_paths()):
        if (candidate / "libtorch_cpu.so").is_file() or (candidate / "torch_cpu.dll").is_file():
            torch_lib = candidate
            break
    return include, torch_lib


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force", action="store_true", help="rebuild even if outputs are newer")
    args = parser.parse_args()

    import torch

    include, torch_lib = installed_torch_paths()
    nvcc = native.find_nvcc()
    preflight(include, torch_lib, link_cuda=nvcc is not None)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    staticlib = native.build_staticlib()
    inputs = [CPP, Path(__file__), Path(native.__file__), staticlib]
    if nvcc is not None:
        inputs.extend([CU, nvcc])
    if (
        not args.force
        and newer(SO, max(path.stat().st_mtime for path in inputs if path.is_file()))
        and REPORT.is_file()
    ):
        previous = json.loads(REPORT.read_text(encoding="utf-8"))
        cuda_ok = previous.get("cuda_linked") is (nvcc is not None)
        if nvcc:
            cuda_ok = cuda_ok and previous.get("nvcc_command") == nvcc_command(nvcc)
        if (
            cuda_ok
            and previous.get("torch_version") == torch.__version__
            and previous.get("staticlib") == str(staticlib)
        ):
            print(
                f"stable up-to-date torch={torch.__version__} so={SO} "
                f"cuda_linked={int(bool(previous.get('cuda_linked')))}",
                flush=True,
            )
            return

    cxx = shutil.which("g++")
    if cxx is None:
        raise SystemExit("g++ is required to build librgsafemath_stable.so")
    cuda_cmd: list[str] | None = None
    cuda_obj: Path | None = None
    if nvcc is not None:
        cuda_cmd = compile_cuda(nvcc)
        cuda_obj = CUDA_OBJ
    if cuda_obj is not None:
        toolkit = native.cuda_toolkit(nvcc)
        cudart = toolkit[1] if toolkit else find_libcudart()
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
    run(cmd)
    defined = nm_dynamic(SO)
    if "rgsafemath_stable_cuda_compiled" not in defined:
        # The symbol may be hidden from the dynamic table if the linker dropped it.
        # `nm -g` still sees a defined global in a non-stripped shared object.
        defined |= nm_defined(SO)
    if "rgsafemath_stable_cuda_compiled" not in defined:
        raise SystemExit(f"{SO} does not define rgsafemath_stable_cuda_compiled")
    if cuda_obj is not None:
        present = defined | nm_defined(SO)
        missing = [name for name in CUDA_SYMBOLS if name not in present]
        if missing:
            raise SystemExit(f"{SO} does not include CUDA symbols {missing}")
    linked_cuda = cuda_obj is not None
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
        "note": "position-independent archive",
    }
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
