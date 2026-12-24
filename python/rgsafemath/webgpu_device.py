"""Load ``webgpu_dispatch.mjs`` from this package and call it.

Device acquisition, buffer setup, submission, and readback live in that
module. ``webgpu`` and ``webgpu_repro`` call these functions on emscripten.
Host ``wgpu`` stays in ``webgpu_repro``. Storage uploads still go through
``source.assign``. The page does not install a dispatch global.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

_ABSENT = (
    "WebGPU is absent. "
    "CUDA and HIP are not part of this WebAssembly build. "
    "Their libraries are not loaded, and no host result is substituted."
)
_REPRO_SHADER = Path(__file__).resolve().parent / "webgpu_repro.wgsl"
_DISPATCH = Path(__file__).resolve().parent / "webgpu_dispatch.mjs"
_MODULE = None
_DEVICE = None


def navigator_gpu():
    """The page ``navigator.gpu``, or ``None`` when this is not a browser."""
    try:
        from js import navigator
    except ImportError:
        return None
    return getattr(navigator, "gpu", None)


def assign_bytes(payload: bytes):
    """A ``Uint8Array`` filled by ``source.assign(payload)``."""
    from js import Uint8Array

    source = Uint8Array.new(len(payload))
    source.assign(payload)
    return source


def _run(promise):
    from pyodide.ffi import JsException, run_sync

    try:
        return run_sync(promise)
    except JsException as exc:
        raise RuntimeError(str(exc)) from exc


def _as_bytes(raw) -> bytes:
    data = raw.to_py()
    if isinstance(data, bytes):
        return data
    return bytes(data)


def dispatch_module():
    """The package module, imported from its own file."""
    global _MODULE
    if _MODULE is not None:
        return _MODULE
    if not _DISPATCH.is_file():
        raise RuntimeError(f"{_DISPATCH.name} is not packaged. No host result is substituted.")
    from js import Function, encodeURIComponent

    source = _DISPATCH.read_text(encoding="utf-8")
    url = "data:text/javascript;charset=utf-8," + encodeURIComponent(source)
    importer = Function.new("spec", "return import(spec)")
    _MODULE = _run(importer(url))
    return _MODULE


def browser_device():
    """One ``GPUDevice`` for every in-page dispatch."""
    global _DEVICE
    if _DEVICE is not None:
        return _DEVICE
    gpu = navigator_gpu()
    if gpu is None:
        raise RuntimeError(_ABSENT)
    opened = _run(dispatch_module().openDevice(gpu))
    if not opened:
        raise RuntimeError(_ABSENT)
    _DEVICE = opened.device
    return _DEVICE


def _shader_text(shader: Path) -> str:
    if not shader.is_file():
        raise RuntimeError(f"{shader.name} is not packaged. No host result is substituted.")
    return shader.read_text(encoding="utf-8")


def dispatch_mapped(shader: Path, entry: str, payload: bytes, out_bytes: int) -> bytes:
    """One workgroup. The input buffer is ``len(payload)`` bytes."""
    from pyodide.ffi import to_js

    device = browser_device()
    module = dispatch_module()
    pipes = _run(module.cachedPipelines(device, _shader_text(shader), to_js([entry])))
    raw = _run(module.dispatchPair(device, pipes[0], assign_bytes(payload), out_bytes, 1))
    return _as_bytes(raw)


def dispatch_sum2_par(shader: Path, payload: bytes) -> bytes:
    """Fill, merge, and tail in one submit. The result is the first 8 bytes."""
    device = browser_device()
    raw = _run(
        dispatch_module().dispatchSum2Par(device, _shader_text(shader), assign_bytes(payload))
    )
    return _as_bytes(raw)


def _packed_f64(values: np.ndarray | None, count: int) -> bytes:
    if values is not None and count:
        return np.ascontiguousarray(values, dtype=np.float64).reshape(-1).tobytes()
    return np.zeros(1, dtype=np.float64).tobytes()


def dispatch_repro(
    xs: np.ndarray | None,
    ys: np.ndarray | None,
    count: int,
    mode: int,
) -> tuple[np.float64, int]:
    """Submit ``webgpu_repro.wgsl`` once. The flags word is the caller's wide bit.

    Buffer sizes match the page: inputs are at least 8 bytes, the parameter
    buffer is 16 bytes and holds three ``u32`` values, and the partial buffer
    is one 67-limb record per thread.
    """
    device = browser_device()
    raw = _run(
        dispatch_module().dispatchRepro(
            device,
            _shader_text(_REPRO_SHADER),
            int(count),
            int(mode),
            assign_bytes(_packed_f64(xs, count)),
            assign_bytes(_packed_f64(ys, count)),
        )
    )
    data = _as_bytes(raw)
    value = np.float64(np.frombuffer(data[:8], dtype=np.float64).copy()[0])
    flags = int(np.frombuffer(data[8:12], dtype=np.uint32).copy()[0])
    return value, flags
