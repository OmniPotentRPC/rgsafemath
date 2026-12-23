from __future__ import annotations

import sys

_GPU_ABSENT = (
    "CUDA and HIP are not part of this WebAssembly build. "
    "Their libraries are not loaded, and no host result is substituted."
)


def emscripten() -> bool:
    return sys.platform == "emscripten"


def require_gpu(component: str) -> None:
    if emscripten():
        raise RuntimeError(f"{component} is unavailable: {_GPU_ABSENT}")


def refuse_cuda_stable_library(has_cuda: bool) -> None:
    if has_cuda:
        require_gpu("RGSAFEMATH_STABLE_LIB")
