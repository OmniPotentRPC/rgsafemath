"""WebGPU dispatch for the shaders that ran.

``repro_sum`` and ``sum2`` use the Dawn WGSL module that matched native bits
on lavapipe. ``repro_dot`` uses the wgpu shader that matched native bits on
lavapipe for in-range products. ``dot2``, ``erfcx``, and ``erfcx_deriv`` have
no executed shader and raise. A missing adapter raises ``RuntimeError``.
This module never calls the host kernel in place of a device result.
An empty reduction is the defined ``+0`` and is not dispatched, because a
zero-length storage buffer is not a ``vec2<u32>`` array.
"""

from __future__ import annotations

import os
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np

_ABSENT = (
    "WebGPU is absent. "
    "CUDA and HIP are not part of this WebAssembly build. "
    "Their libraries are not loaded, and no host result is substituted."
)
_NO_HOST = "No host result is substituted."
_HERE = Path(__file__).resolve().parent
_SHADER = _HERE / "webgpu_kernels.wgsl"
_RUNNER = _HERE / "webgpu_run.mjs"
_ENTRIES = {"repro_sum": "main", "sum2": "sum2_main"}
_UNPORTED = {
    "dot2": "WebGPU has no dot2 kernel in this build.",
    "erfcx": (
        "WebGPU has no erfcx kernel in this build. "
        "The device kernel is a double-double special function and was not executed."
    ),
    "erfcx_deriv": (
        "WebGPU has no erfcx_deriv kernel in this build. "
        "The device kernel is a double-double special function and was not executed."
    ),
}
_probe: bool | None = None


def _navigator_gpu():
    if sys.platform != "emscripten":
        return None
    try:
        from js import navigator
    except Exception:
        return None
    gpu = getattr(navigator, "gpu", None)
    if gpu is None:
        return None
    return gpu


def _node() -> str:
    env = os.environ.get("RGSAFEMATH_NODE")
    if env:
        return env
    found = shutil.which("node")
    if not found:
        raise RuntimeError(_ABSENT)
    return found


def _run(args: list[str], timeout: float) -> tuple[int, bytes, str]:
    import subprocess

    try:
        proc = subprocess.run(
            [_node(), str(_RUNNER), *args],
            check=False,
            capture_output=True,
            timeout=timeout,
            env=os.environ.copy(),
        )
    except (OSError, subprocess.SubprocessError) as exc:
        raise RuntimeError(_ABSENT) from exc
    return proc.returncode, proc.stdout, proc.stderr.decode(errors="replace")


def device_available() -> bool:
    """True when a WebGPU adapter can be created. The result is cached."""
    global _probe
    if _probe is not None:
        return _probe
    if sys.platform == "emscripten":
        _probe = _navigator_gpu() is not None
        return _probe
    if not _RUNNER.is_file():
        _probe = False
        return False
    try:
        code, _out, _err = _run(["--probe"], 60)
    except RuntimeError:
        _probe = False
        return False
    _probe = code == 0
    return _probe


def _require_device() -> None:
    if not device_available():
        raise RuntimeError(_ABSENT)


def _refuse_unported(op_name: str) -> None:
    _require_device()
    raise RuntimeError(f"{_UNPORTED[op_name]} {_NO_HOST}")


def _as_f64_1d(values) -> np.ndarray:
    if sys.byteorder != "little":
        raise RuntimeError("WebGPU f64 packing requires a little-endian host.")
    return np.ascontiguousarray(values, dtype=np.float64).reshape(-1)


def _decode_many(raw: bytes, count: int) -> list[np.float64]:
    if len(raw) != 8 * count:
        raise RuntimeError(
            f"WebGPU returned {len(raw)} bytes for {count} results. {_NO_HOST}"
        )
    view = np.frombuffer(raw, dtype=np.float64).copy()
    return [np.float64(view[i]) for i in range(count)]


def _node_dispatch(entry: str, payloads: list[bytes]) -> list[np.float64]:
    if not _SHADER.is_file() or not _RUNNER.is_file():
        raise RuntimeError(f"WebGPU shader is not packaged. {_NO_HOST}")
    paths: list[str] = []
    try:
        for payload in payloads:
            handle = tempfile.NamedTemporaryFile(delete=False)
            handle.write(payload)
            handle.close()
            paths.append(handle.name)
        code, out, err = _run([str(_SHADER), entry, *paths], 180)
    finally:
        for path in paths:
            try:
                os.unlink(path)
            except OSError:
                pass
    if code == 3:
        raise RuntimeError(_ABSENT)
    if code != 0:
        detail = err.strip() or f"webgpu runner exited {code}"
        raise RuntimeError(f"{detail} {_NO_HOST}")
    return _decode_many(out, len(payloads))


def _browser_dispatch(entry: str, payload: bytes) -> np.float64:
    """Dispatch one array through ``navigator.gpu``. Failure does not use the host."""
    gpu = _navigator_gpu()
    if gpu is None:
        raise RuntimeError(_ABSENT)
    from js import GPUBufferUsage, GPUMapMode, Object, Uint8Array
    from pyodide.ffi import run_sync, to_js

    adapter = run_sync(gpu.requestAdapter())
    if not adapter:
        raise RuntimeError(_ABSENT)
    device = run_sync(adapter.requestDevice())
    module = device.createShaderModule(
        to_js({"code": _SHADER.read_text()}, dict_converter=Object.fromEntries)
    )
    info = run_sync(module.getCompilationInfo())
    messages = list(info.messages)
    if any(getattr(message, "type", "") == "error" for message in messages):
        raise RuntimeError(f"WebGPU shader failed to compile. {_NO_HOST}")
    pipeline = run_sync(
        device.createComputePipelineAsync(
            to_js(
                {"layout": "auto", "compute": {"module": module, "entryPoint": entry}},
                dict_converter=Object.fromEntries,
            )
        )
    )
    source = Uint8Array.new(len(payload))
    source.assign(to_js(list(payload)))
    in_buf = device.createBuffer(
        to_js(
            {
                "size": len(payload),
                "usage": GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
            },
            dict_converter=Object.fromEntries,
        )
    )
    out_buf = device.createBuffer(
        to_js(
            {"size": 8, "usage": GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC},
            dict_converter=Object.fromEntries,
        )
    )
    read_buf = device.createBuffer(
        to_js(
            {"size": 8, "usage": GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST},
            dict_converter=Object.fromEntries,
        )
    )
    device.queue.writeBuffer(in_buf, 0, source)
    bind = device.createBindGroup(
        to_js(
            {
                "layout": pipeline.getBindGroupLayout(0),
                "entries": [
                    {"binding": 0, "resource": {"buffer": in_buf}},
                    {"binding": 1, "resource": {"buffer": out_buf}},
                ],
            },
            dict_converter=Object.fromEntries,
        )
    )
    encoder = device.createCommandEncoder()
    pass_ = encoder.beginComputePass()
    pass_.setPipeline(pipeline)
    pass_.setBindGroup(0, bind)
    pass_.dispatchWorkgroups(1)
    pass_.end()
    encoder.copyBufferToBuffer(out_buf, 0, read_buf, 0, 8)
    device.queue.submit(to_js([encoder.finish()]))
    run_sync(device.queue.onSubmittedWorkDone())
    run_sync(read_buf.mapAsync(GPUMapMode.READ))
    mapped = Uint8Array.new(read_buf.getMappedRange())
    raw = bytes(mapped.to_py())
    read_buf.unmap()
    return _decode_many(raw, 1)[0]


def dispatch_many(op_name: str, arrays: list[np.ndarray]) -> list[np.float64]:
    """Run ``op_name`` on each array. One node process compiles the shader once."""
    if op_name not in _ENTRIES:
        raise RuntimeError(f"WebGPU has no {op_name} kernel in this build. {_NO_HOST}")
    prepared = [_as_f64_1d(array) for array in arrays]
    results: list[np.float64 | None] = [None] * len(prepared)
    payloads: list[bytes] = []
    slots: list[int] = []
    for index, array in enumerate(prepared):
        if array.size == 0:
            results[index] = np.float64(0.0)
            continue
        payloads.append(array.tobytes())
        slots.append(index)
    if not payloads:
        return [np.float64(item) for item in results]
    if sys.platform == "emscripten":
        if not device_available():
            raise RuntimeError(_ABSENT)
        if len(payloads) != 1:
            raise RuntimeError(
                "The in-page WebGPU path dispatches one array at a time. "
                + _NO_HOST
            )
        results[slots[0]] = _browser_dispatch(_ENTRIES[op_name], payloads[0])
        return [np.float64(item) for item in results]
    got = _node_dispatch(_ENTRIES[op_name], payloads)
    for slot, value in zip(slots, got):
        results[slot] = value
    return [np.float64(item) for item in results]


def repro_sum(values) -> np.float64:
    """Order-independent sum on the device. Empty input is the defined ``+0``."""
    return dispatch_many("repro_sum", [np.asarray(values)])[0]


def sum2(values) -> np.float64:
    """Canonical lane ``sum2`` on the device. Empty input is the defined ``+0``."""
    return dispatch_many("sum2", [np.asarray(values)])[0]


def dot2(x, y) -> np.float64:
    del x, y
    _refuse_unported("dot2")
    raise AssertionError("unreachable")


def repro_dot(x, y) -> np.float64:
    """In-range reproducible dot from the wgpu shader.

    The shader is the one that ran on lavapipe. A missing device raises.
    This function does not call the host dot.
    """
    from rgsafemath.webgpu_repro import WebGPUUnavailable, repro_dot as run

    try:
        return run(x, y)
    except WebGPUUnavailable as exc:
        raise RuntimeError(f"{exc} {_NO_HOST}") from exc


def erfcx(values) -> np.ndarray:
    del values
    _refuse_unported("erfcx")
    raise AssertionError("unreachable")


def erfcx_deriv(x, y) -> np.ndarray:
    del x, y
    _refuse_unported("erfcx_deriv")
    raise AssertionError("unreachable")


__all__ = [
    "device_available",
    "dispatch_many",
    "dot2",
    "erfcx",
    "erfcx_deriv",
    "repro_dot",
    "repro_sum",
    "sum2",
]
