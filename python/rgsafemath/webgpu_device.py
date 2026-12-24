"""One browser WebGPU owner for device, buffers, submission, and readback.

``webgpu`` and ``webgpu_repro`` both call this module on emscripten.
Host ``wgpu`` stays in ``webgpu_repro`` and is not used here.
Storage uploads go through ``source.assign``. ``dispatch_repro`` matches the
page that submitted ``webgpu_repro.wgsl``: ``accum``, then ``main``, with the
12-byte parameter word in a 16-byte buffer.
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
_PARTIAL_BYTES = 67 * 8 + 8
_PAR_STEPS = ("sum2_par_fill", "sum2_par_merge", "sum2_par_tail")
_PAR_BYTES = 320
_CACHE: dict[str, object] = {}


def navigator_gpu():
    """The page ``navigator.gpu``, or ``None`` when this is not a browser."""
    try:
        from js import navigator
    except ImportError:
        return None
    return getattr(navigator, "gpu", None)


def _js_dict(mapping: dict):
    from js import Object
    from pyodide.ffi import to_js

    return to_js(mapping, dict_converter=Object.fromEntries)


def _run(promise):
    from pyodide.ffi import run_sync

    return run_sync(promise)


def assign_bytes(payload: bytes):
    """A ``Uint8Array`` filled by ``source.assign(payload)``."""
    from js import Uint8Array

    source = Uint8Array.new(len(payload))
    source.assign(payload)
    return source


def browser_device():
    """One ``GPUDevice`` for every in-page dispatch."""
    if "device" in _CACHE:
        return _CACHE["device"]
    gpu = navigator_gpu()
    if gpu is None:
        raise RuntimeError(_ABSENT)
    adapter = _run(gpu.requestAdapter())
    if not adapter:
        raise RuntimeError(_ABSENT)
    device = _run(adapter.requestDevice())
    _CACHE["device"] = device
    return device


def _auto_pipeline(device, shader: Path, entry: str):
    key = (str(shader), entry)
    pipelines = _CACHE.setdefault("pipelines", {})
    if key in pipelines:
        return pipelines[key]
    module = device.createShaderModule(_js_dict({"code": shader.read_text()}))
    info = _run(module.getCompilationInfo())
    messages = list(info.messages)
    if any(getattr(message, "type", "") == "error" for message in messages):
        raise RuntimeError("WebGPU shader failed to compile. No host result is substituted.")
    pipeline = _run(
        device.createComputePipelineAsync(
            _js_dict(
                {
                    "layout": "auto",
                    "compute": {"module": module, "entryPoint": entry},
                }
            )
        )
    )
    pipelines[key] = pipeline
    return pipeline


def _storage_dst(device, payload: bytes, usage: int):
    """Sum2 storage. The size is at least 16 bytes, and the copy flag is set."""
    from js import GPUBufferUsage

    buffer = device.createBuffer(
        _js_dict(
            {
                "size": max(len(payload), 16),
                "usage": usage | GPUBufferUsage.COPY_DST,
            }
        )
    )
    device.queue.writeBuffer(buffer, 0, assign_bytes(payload))
    return buffer


def _readback(device, encoder, source, nbytes: int) -> bytes:
    from js import GPUBufferUsage, GPUMapMode, Uint8Array
    from pyodide.ffi import to_js

    read_buf = device.createBuffer(
        _js_dict(
            {
                "size": nbytes,
                "usage": GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
            }
        )
    )
    encoder.copyBufferToBuffer(source, 0, read_buf, 0, nbytes)
    device.queue.submit(to_js([encoder.finish()]))
    _run(device.queue.onSubmittedWorkDone())
    _run(read_buf.mapAsync(GPUMapMode.READ))
    mapped = Uint8Array.new(read_buf.getMappedRange())
    raw = bytes(mapped.to_py())
    read_buf.unmap()
    read_buf.destroy()
    return raw


def _destroy(buffer) -> None:
    close = getattr(buffer, "destroy", None)
    if close is not None:
        close()


def dispatch_mapped(shader: Path, entry: str, payload: bytes, out_bytes: int) -> bytes:
    """One workgroup. The input buffer is ``len(payload)`` bytes."""
    from js import GPUBufferUsage

    device = browser_device()
    pipeline = _auto_pipeline(device, shader, entry)
    in_buf = device.createBuffer(
        _js_dict(
            {
                "size": len(payload),
                "usage": GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
            }
        )
    )
    out_buf = device.createBuffer(
        _js_dict(
            {
                "size": out_bytes,
                "usage": GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC,
            }
        )
    )
    device.queue.writeBuffer(in_buf, 0, assign_bytes(payload))
    bind = device.createBindGroup(
        _js_dict(
            {
                "layout": pipeline.getBindGroupLayout(0),
                "entries": [
                    {"binding": 0, "resource": {"buffer": in_buf}},
                    {"binding": 1, "resource": {"buffer": out_buf}},
                ],
            }
        )
    )
    encoder = device.createCommandEncoder()
    pass_ = encoder.beginComputePass()
    pass_.setPipeline(pipeline)
    pass_.setBindGroup(0, bind)
    pass_.dispatchWorkgroups(1)
    pass_.end()
    try:
        return _readback(device, encoder, out_buf, out_bytes)
    finally:
        _destroy(in_buf)
        _destroy(out_buf)


def dispatch_sum2_par(shader: Path, payload: bytes) -> bytes:
    """Fill, merge, and tail in one submit. The result is the first 8 bytes."""
    from js import GPUBufferUsage

    device = browser_device()
    pipelines = [_auto_pipeline(device, shader, step) for step in _PAR_STEPS]
    data = _storage_dst(device, payload, GPUBufferUsage.STORAGE)
    partial = _storage_dst(
        device,
        bytes(_PAR_BYTES),
        GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC,
    )
    encoder = device.createCommandEncoder()
    for step, pipeline in zip(_PAR_STEPS, pipelines, strict=True):
        bind = device.createBindGroup(
            _js_dict(
                {
                    "layout": pipeline.getBindGroupLayout(0),
                    "entries": [
                        {"binding": 0, "resource": {"buffer": data}},
                        {"binding": 1, "resource": {"buffer": partial}},
                    ],
                }
            )
        )
        pass_ = encoder.beginComputePass()
        pass_.setPipeline(pipeline)
        pass_.setBindGroup(0, bind)
        # Fill is four workgroups. Merge and tail are one.
        pass_.dispatchWorkgroups(4 if step == "sum2_par_fill" else 1)
        pass_.end()
    try:
        return _readback(device, encoder, partial, 8)
    finally:
        _destroy(data)
        _destroy(partial)


def _repro_pipelines(device):
    """Compile ``webgpu_repro.wgsl`` once. ``accum`` and ``main`` share a layout."""
    cached = _CACHE.get("repro")
    if isinstance(cached, tuple) and cached[0] is device:
        return cached[1], cached[2]
    if not _REPRO_SHADER.is_file():
        raise RuntimeError(f"{_REPRO_SHADER.name} is not packaged. No host result is substituted.")
    from js import GPUShaderStage

    module = device.createShaderModule(_js_dict({"code": _REPRO_SHADER.read_text()}))
    info = _run(module.getCompilationInfo())
    if any(getattr(message, "type", "") == "error" for message in list(info.messages)):
        raise RuntimeError("webgpu_repro.wgsl failed to compile. No host result is substituted.")
    entries = []
    for binding in range(5):
        entries.append(
            {
                "binding": binding,
                "visibility": GPUShaderStage.COMPUTE,
                "buffer": {
                    "type": "storage" if binding in (2, 3) else "read-only-storage",
                },
            }
        )
    layout = device.createBindGroupLayout(_js_dict({"entries": entries}))
    pipe_layout = device.createPipelineLayout(_js_dict({"bindGroupLayouts": [layout]}))
    pipelines = {}
    for entry in ("accum", "main"):
        pipelines[entry] = _run(
            device.createComputePipelineAsync(
                _js_dict(
                    {
                        "layout": pipe_layout,
                        "compute": {"module": module, "entryPoint": entry},
                    }
                )
            )
        )
    _CACHE["repro"] = (device, pipelines, layout)
    return pipelines, layout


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
    from js import GPUBufferUsage

    device = browser_device()
    pipelines, layout = _repro_pipelines(device)
    nthreads = 64 if count >= 64 else max(count, 1)
    groups = (nthreads + 63) // 64
    x_raw = _packed_f64(xs, count)
    y_raw = _packed_f64(ys, count)
    params = np.array([count, nthreads, mode], dtype=np.uint32).tobytes()
    owned: list[object] = []

    def storage(payload: bytes, extra: int, size: int):
        buffer = device.createBuffer(
            _js_dict({"size": size, "usage": GPUBufferUsage.STORAGE | extra})
        )
        if payload:
            device.queue.writeBuffer(buffer, 0, assign_bytes(payload))
        owned.append(buffer)
        return buffer

    try:
        bx = storage(x_raw, GPUBufferUsage.COPY_DST, max(len(x_raw), 8))
        by = storage(y_raw, GPUBufferUsage.COPY_DST, max(len(y_raw), 8))
        bp = storage(params, GPUBufferUsage.COPY_DST, 16)
        bpartial = storage(b"", GPUBufferUsage.COPY_SRC, nthreads * _PARTIAL_BYTES)
        bout = storage(b"", GPUBufferUsage.COPY_SRC, 16)
        bind = device.createBindGroup(
            _js_dict(
                {
                    "layout": layout,
                    "entries": [
                        {"binding": 0, "resource": {"buffer": bx}},
                        {"binding": 1, "resource": {"buffer": bp}},
                        {"binding": 2, "resource": {"buffer": bpartial}},
                        {"binding": 3, "resource": {"buffer": bout}},
                        {"binding": 4, "resource": {"buffer": by}},
                    ],
                }
            )
        )
        encoder = device.createCommandEncoder()
        first = encoder.beginComputePass()
        first.setPipeline(pipelines["accum"])
        first.setBindGroup(0, bind)
        first.dispatchWorkgroups(groups, 1, 1)
        first.end()
        second = encoder.beginComputePass()
        second.setPipeline(pipelines["main"])
        second.setBindGroup(0, bind)
        second.dispatchWorkgroups(1, 1, 1)
        second.end()
        raw = _readback(device, encoder, bout, 16)
    finally:
        for buf in owned:
            _destroy(buf)
    value = np.float64(np.frombuffer(raw[:8], dtype=np.float64).copy()[0])
    flags = int(np.frombuffer(raw[8:12], dtype=np.uint32).copy()[0])
    return value, flags
