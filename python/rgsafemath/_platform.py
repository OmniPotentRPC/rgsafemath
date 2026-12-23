from __future__ import annotations

import sys

_GPU_ABSENT = (
    "CUDA and other GPU kernels are not part of the WebAssembly build. "
    "They stay in the native CUDA and HIP sources and are not loaded here."
)


def emscripten() -> bool:
    return sys.platform == "emscripten"


def require_gpu(component: str) -> None:
    if emscripten():
        raise RuntimeError(f"{component} is unavailable: {_GPU_ABSENT}")
