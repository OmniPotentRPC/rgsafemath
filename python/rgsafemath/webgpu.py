"""WebGPU dispatch for the shaders that ran.

``repro_sum`` and ``sum2`` use the Dawn WGSL module that matched native bits
on lavapipe. ``repro_dot`` uses the wgpu shader that matched native bits on
lavapipe for in-range products. ``dot2``, ``erfcx``, and ``erfcx_deriv`` use one sequential interpreter
in ``webgpu_f64.wgsl``. Each arithmetic operation has one call site.
An inlined integer ``dot2`` dropped the Chrome device. A missing adapter
raises ``RuntimeError``.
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
_SHADER_F64 = _HERE / "webgpu_f64.wgsl"
_RUNNER = _HERE / "webgpu_run.mjs"
_ENTRIES = {
    "repro_sum": ("main", _SHADER),
    "sum2": ("sum2_main", _SHADER),
    "sum2_par": ("sum2_par", _SHADER),
    "dot2": ("prog_main", _SHADER_F64),
    "erfcx": ("prog_main", _SHADER_F64),
    "erfcx_deriv": ("prog_main", _SHADER_F64),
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


def _as_f64_1d(values) -> np.ndarray:
    if sys.byteorder != "little":
        raise RuntimeError("WebGPU f64 packing requires a little-endian host.")
    return np.ascontiguousarray(values, dtype=np.float64).reshape(-1)


def _record_bytes(entry: str) -> int:
    """``prog_main`` appends a status word. Other kernels stay 8 bytes."""
    return 12 if entry == "prog_main" else 8


def _decode_records(raw: bytes, count: int, entry: str) -> list[np.float64]:
    stride = _record_bytes(entry)
    if len(raw) != stride * count:
        raise RuntimeError(
            f"WebGPU returned {len(raw)} bytes for {count} results. {_NO_HOST}"
        )
    values: list[np.float64] = []
    for index in range(count):
        chunk = raw[index * stride : (index + 1) * stride]
        if stride == 12:
            status = int.from_bytes(chunk[8:12], "little")
            if status != 0:
                raise RuntimeError(
                    f"WebGPU program status {status}. The stored word is not a value. {_NO_HOST}"
                )
        values.append(np.float64(np.frombuffer(chunk[:8], dtype=np.float64).copy()[0]))
    return values


def _node_dispatch(shader: Path, entry: str, payloads: list[bytes]) -> list[np.float64]:
    if not shader.is_file() or not _RUNNER.is_file():
        raise RuntimeError(f"WebGPU shader is not packaged. {_NO_HOST}")
    paths: list[str] = []
    try:
        for payload in payloads:
            handle = tempfile.NamedTemporaryFile(delete=False)
            handle.write(payload)
            handle.close()
            paths.append(handle.name)
        code, out, err = _run([str(shader), entry, *paths], 180)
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
    return _decode_records(out, len(payloads), entry)


_browser_cache: dict = {}


def _js_dict(mapping):
    from js import Object
    from pyodide.ffi import to_js

    return to_js(mapping, dict_converter=Object.fromEntries)


def _browser_device():
    """One ``GPUDevice`` for every in-page dispatch."""
    if "device" in _browser_cache:
        return _browser_cache["device"]
    gpu = _navigator_gpu()
    if gpu is None:
        raise RuntimeError(_ABSENT)
    from pyodide.ffi import run_sync

    adapter = run_sync(gpu.requestAdapter())
    if not adapter:
        raise RuntimeError(_ABSENT)
    device = run_sync(adapter.requestDevice())
    _browser_cache["device"] = device
    return device


def _browser_pipeline(device, shader: Path, entry: str):
    key = (str(shader), entry)
    pipelines = _browser_cache.setdefault("pipelines", {})
    if key in pipelines:
        return pipelines[key]
    from pyodide.ffi import run_sync

    module = device.createShaderModule(_js_dict({"code": shader.read_text()}))
    info = run_sync(module.getCompilationInfo())
    messages = list(info.messages)
    if any(getattr(message, "type", "") == "error" for message in messages):
        raise RuntimeError(f"WebGPU shader failed to compile. {_NO_HOST}")
    pipeline = run_sync(
        device.createComputePipelineAsync(
            _js_dict(
                {"layout": "auto", "compute": {"module": module, "entryPoint": entry}}
            )
        )
    )
    pipelines[key] = pipeline
    return pipeline


def _sum2_cover(n: int) -> int:
    if n < 8:
        return 0
    if n < 16:
        return 8
    blocks = (n // 16) * 16
    return blocks + 8 if n - blocks >= 8 else blocks


def _sum2_fold_words(n: int) -> bytes:
    pairs: list[int] = []
    if n >= 16:
        for lane in range(8):
            pairs.extend((lane, 8 + lane))
    if n >= 8:
        for lane in range(4):
            pairs.extend((lane, lane + 4))
        pairs.extend((0, 2, 1, 3, 0, 1))
    return np.asarray([len(pairs) // 2, *pairs], dtype=np.uint32).tobytes()


def _browser_bytes(payload: bytes):
    from js import Uint8Array
    from pyodide.ffi import to_js

    source = Uint8Array.new(len(payload))
    source.assign(to_js(list(payload)))
    return source


def _browser_storage(device, payload: bytes, usage: int):
    from js import GPUBufferUsage

    buffer = device.createBuffer(
        _js_dict({"size": max(len(payload), 16), "usage": usage | GPUBufferUsage.COPY_DST})
    )
    device.queue.writeBuffer(buffer, 0, _browser_bytes(payload))
    return buffer


def _browser_submit(device, pipeline, entries: list[dict]) -> None:
    from pyodide.ffi import run_sync, to_js

    bind = device.createBindGroup(
        _js_dict({"layout": pipeline.getBindGroupLayout(0), "entries": entries})
    )
    encoder = device.createCommandEncoder()
    pass_ = encoder.beginComputePass()
    pass_.setPipeline(pipeline)
    pass_.setBindGroup(0, bind)
    pass_.dispatchWorkgroups(1)
    pass_.end()
    device.queue.submit(to_js([encoder.finish()]))
    run_sync(device.queue.onSubmittedWorkDone())


def _browser_sum2_par(shader: Path, payloads: list[bytes]) -> list[np.float64]:
    """Lane partials, the runtime merge list, then the scalar tail."""
    from js import GPUBufferUsage, GPUMapMode, Uint8Array
    from pyodide.ffi import run_sync

    device = _browser_device()
    acc = _browser_pipeline(device, shader, "sum2_par")
    fold = _browser_pipeline(device, shader, "sum2_fold")
    finish = _browser_pipeline(device, shader, "sum2_finish")
    values: list[np.float64] = []
    for payload in payloads:
        n = len(payload) // 8
        header = bytearray(320)
        header[256:260] = _sum2_cover(n).to_bytes(4, "little")
        partial = _browser_storage(
            device,
            bytes(header),
            GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC,
        )
        data = _browser_storage(device, payload, GPUBufferUsage.STORAGE)
        if n >= 8:
            _browser_submit(
                device,
                acc,
                [
                    {"binding": 0, "resource": {"buffer": data}},
                    {"binding": 1, "resource": {"buffer": partial}},
                ],
            )
            fold_buf = _browser_storage(
                device, _sum2_fold_words(n), GPUBufferUsage.STORAGE
            )
            _browser_submit(
                device,
                fold,
                [
                    {"binding": 1, "resource": {"buffer": partial}},
                    {"binding": 2, "resource": {"buffer": fold_buf}},
                ],
            )
            fold_buf.destroy()
        _browser_submit(
            device,
            finish,
            [
                {"binding": 0, "resource": {"buffer": data}},
                {"binding": 1, "resource": {"buffer": partial}},
            ],
        )
        read_buf = device.createBuffer(
            _js_dict(
                {
                    "size": 8,
                    "usage": GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
                }
            )
        )
        encoder = device.createCommandEncoder()
        encoder.copyBufferToBuffer(partial, 0, read_buf, 0, 8)
        from pyodide.ffi import to_js

        device.queue.submit(to_js([encoder.finish()]))
        run_sync(device.queue.onSubmittedWorkDone())
        run_sync(read_buf.mapAsync(GPUMapMode.READ))
        mapped = Uint8Array.new(read_buf.getMappedRange())
        raw = bytes(mapped.to_py())
        read_buf.unmap()
        data.destroy()
        partial.destroy()
        read_buf.destroy()
        values.append(_decode_records(raw, 1, "sum2")[0])
    return values


def _browser_dispatch_many(
    shader: Path, entry: str, payloads: list[bytes]
) -> list[np.float64]:
    """Dispatch each payload on the cached device, in input order."""
    if entry == "sum2_par":
        return _browser_sum2_par(shader, payloads)
    from js import GPUBufferUsage, GPUMapMode, Uint8Array
    from pyodide.ffi import run_sync, to_js

    device = _browser_device()
    pipeline = _browser_pipeline(device, shader, entry)
    stride = _record_bytes(entry)
    values: list[np.float64] = []
    for payload in payloads:
        source = Uint8Array.new(len(payload))
        source.assign(to_js(list(payload)))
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
                    "size": stride,
                    "usage": GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC,
                }
            )
        )
        read_buf = device.createBuffer(
            _js_dict(
                {
                    "size": stride,
                    "usage": GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
                }
            )
        )
        device.queue.writeBuffer(in_buf, 0, source)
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
        encoder.copyBufferToBuffer(out_buf, 0, read_buf, 0, stride)
        device.queue.submit(to_js([encoder.finish()]))
        run_sync(device.queue.onSubmittedWorkDone())
        run_sync(read_buf.mapAsync(GPUMapMode.READ))
        mapped = Uint8Array.new(read_buf.getMappedRange())
        raw = bytes(mapped.to_py())
        read_buf.unmap()
        in_buf.destroy()
        out_buf.destroy()
        read_buf.destroy()
        values.append(_decode_records(raw, 1, entry)[0])
    return values


def dispatch_many(op_name: str, arrays: list[np.ndarray]) -> list[np.float64]:
    """Run ``op_name`` on each array. One node process compiles the shader once."""
    if op_name not in _ENTRIES:
        raise RuntimeError(f"WebGPU has no {op_name} kernel in this build. {_NO_HOST}")
    entry, shader = _ENTRIES[op_name]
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
        got = _browser_dispatch_many(shader, entry, payloads)
        for slot, value in zip(slots, got):
            results[slot] = value
        return [np.float64(item) for item in results]
    got = _node_dispatch(shader, entry, payloads)
    for slot, value in zip(slots, got):
        results[slot] = value
    return [np.float64(item) for item in results]


def repro_sum(values) -> np.float64:
    """Order-independent sum on the device. Empty input is the defined ``+0``."""
    return dispatch_many("repro_sum", [np.asarray(values)])[0]


def sum2(values) -> np.float64:
    """Canonical lane ``sum2`` on the device. Empty input is the defined ``+0``.

    Eight or more values use the two-thread tree. Shorter inputs stay sequential.
    """
    array = _as_f64_1d(values)
    name = "sum2_par" if array.size >= 8 else "sum2"
    return dispatch_many(name, [array])[0]


def _program_array(words: list[int]) -> np.ndarray:
    raw = np.asarray(words, dtype=np.uint32).tobytes()
    if len(raw) % 8:
        raw += b"\x00\x00\x00\x00"
    return np.frombuffer(raw, dtype=np.float64)


def dot2(x, y) -> np.float64:
    """Canonical lane ``dot2`` on the device. Empty input is the defined ``+0``."""
    from .webgpu_prog import program_dot2

    left = _as_f64_1d(x)
    right = _as_f64_1d(y)
    if left.shape != right.shape:
        raise ValueError("dot2: slice lengths differ")
    if left.size == 0:
        return np.float64(0.0)
    words = program_dot2([float(item) for item in left], [float(item) for item in right])
    return dispatch_many("dot2", [_program_array(words)])[0]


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
    """``erfcx`` on the device, one value per dispatch, in input order."""
    from .webgpu_prog import program_erfcx

    data = _as_f64_1d(values)
    if data.size == 0:
        return np.zeros((0,), dtype=np.float64)
    programs = [_program_array(program_erfcx(float(item))) for item in data]
    got = dispatch_many("erfcx", programs)
    return np.asarray(got, dtype=np.float64)


def erfcx_deriv(x, y) -> np.ndarray:
    """``erfcx`` derivative on the device. ``y`` is ``erfcx(x)``."""
    from .webgpu_prog import program_erfcx_deriv

    left = _as_f64_1d(x)
    right = _as_f64_1d(y)
    if left.shape != right.shape:
        raise ValueError("erfcx_deriv: slice lengths differ")
    if left.size == 0:
        return np.zeros((0,), dtype=np.float64)
    programs = [
        _program_array(program_erfcx_deriv(float(left[index]), float(right[index])))
        for index in range(left.size)
    ]
    got = dispatch_many("erfcx_deriv", programs)
    return np.asarray(got, dtype=np.float64)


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
