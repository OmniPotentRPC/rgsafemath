"""WebGPU kernels for the reproducible sum and the in-range exact dot.

The computation is ``webgpu_repro.wgsl``. On emscripten, ``repro_sum`` and
``repro_dot`` submit that shader through ``navigator.gpu``. Other platforms
use the wgpu device. A missing device raises ``WebGPUUnavailable``.
``sum2``, ``dot2``, ``erfcx``, and ``erfcx_deriv`` have no binary64 shader
and raise ``WebGPUUnsupported``. Neither path calls a host rgsafemath kernel.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
from numpy.typing import ArrayLike

_SHADER = Path(__file__).resolve().parent / "webgpu_repro.wgsl"

_PARTIAL_BYTES = 67 * 8 + 8
_WIDE_FLAG = 32


class WebGPUUnavailable(RuntimeError):
    """No WebGPU device can run the requested kernel."""


class WebGPUUnsupported(RuntimeError):
    """This kernel has no binary64 WebGPU shader."""


class WideAccumulatorRequired(RuntimeError):
    """The product does not fit in the 67-limb shader accumulator."""


class GpuArray:
    """Values resident in a WebGPU storage buffer.

    ``to_host`` copies that buffer back. Arithmetic reads the buffer on the
    device. It does not recompute from a saved host array.
    """

    device = "webgpu"

    def __init__(self, backend: object, buffer: object, count: int, shape: tuple[int, ...]) -> None:
        self._backend = backend
        self._buffer = buffer
        self._count = count
        self.shape = shape
        self.dtype = np.dtype(np.float64)

    def to_host(self) -> np.ndarray:
        raw = self._backend.read(self._buffer)
        values = np.frombuffer(raw, dtype=np.float64, count=self._count).copy()
        return values.reshape(self.shape)


def _icd_default() -> None:
    icd = "/usr/share/vulkan/icd.d/lvp_icd.json"
    if os.path.isfile(icd):
        os.environ.setdefault("VK_ICD_FILENAMES", icd)


def _navigator_note() -> str:
    try:
        import js
    except ImportError:
        return "This process has no JavaScript navigator.gpu."
    navigator = getattr(js, "navigator", None)
    gpu = getattr(navigator, "gpu", None) if navigator is not None else None
    if gpu is None:
        return "navigator.gpu is absent, so no browser device can be opened."
    return (
        "navigator.gpu is present, but this process has no binding that "
        "submitted the shader. A host kernel is not substituted."
    )


class _WgpuBackend:
    def __init__(self) -> None:
        _icd_default()
        try:
            import wgpu
        except ImportError as exc:
            raise WebGPUUnavailable(
                "The wgpu package is not installed. A host kernel is not substituted. "
                + _navigator_note()
            ) from exc
        try:
            adapter = wgpu.gpu.request_adapter_sync(power_preference="low-power")
        except (RuntimeError, TypeError, ValueError, KeyError, wgpu.GPUError) as exc:
            raise WebGPUUnavailable(
                "WebGPU adapter request failed. A host kernel is not substituted. "
                f"{type(exc).__name__}: {exc}. " + _navigator_note()
            ) from exc
        if adapter is None:
            raise WebGPUUnavailable(
                "No WebGPU adapter is available. A host kernel is not substituted. "
                + _navigator_note()
            )
        try:
            device = adapter.request_device_sync()
        except (RuntimeError, TypeError, ValueError, KeyError, wgpu.GPUError) as exc:
            raise WebGPUUnavailable(
                "WebGPU device request failed. A host kernel is not substituted. "
                f"{type(exc).__name__}: {exc}."
            ) from exc
        self.wgpu = wgpu
        self.adapter = adapter
        self.device = device
        self.shader = device.create_shader_module(code=_SHADER.read_text())
        self._pipelines: dict[str, object] = {}
        self._layout = None
        self._pipe_layout = None

    def info(self) -> dict[str, str]:
        raw = getattr(self.adapter, "info", None)
        found: dict[str, str] = {}
        mapping = dict(raw) if raw is not None else {}
        for key in ("vendor", "device", "description", "adapter_type", "backend_type"):
            value = mapping.get(key)
            if value not in (None, ""):
                found[key] = str(value)
        summary = getattr(self.adapter, "summary", None)
        if summary:
            found["summary"] = str(summary)
        fallback = getattr(raw, "is_fallback_adapter", None) if raw is not None else None
        if fallback is not None:
            found["is_fallback_adapter"] = str(bool(fallback))
        return found

    def upload(self, values: np.ndarray):
        data = np.ascontiguousarray(values, dtype=np.float64).reshape(-1)
        usage = self.wgpu.BufferUsage.STORAGE | self.wgpu.BufferUsage.COPY_SRC
        return self.device.create_buffer_with_data(data=data, usage=usage)

    def read(self, buffer) -> bytes:
        return bytes(self.device.queue.read_buffer(buffer))

    def _layouts(self):
        if self._layout is not None:
            return self._layout, self._pipe_layout
        wgpu = self.wgpu
        entries = []
        for index in (0, 1, 2, 3, 4):
            readonly = index in (0, 1, 4)
            entries.append(
                {
                    "binding": index,
                    "visibility": wgpu.ShaderStage.COMPUTE,
                    "buffer": {
                        "type": (
                            wgpu.BufferBindingType.read_only_storage
                            if readonly
                            else wgpu.BufferBindingType.storage
                        ),
                        "has_dynamic_offset": False,
                    },
                }
            )
        layout = self.device.create_bind_group_layout(entries=entries)
        pipe_layout = self.device.create_pipeline_layout(bind_group_layouts=[layout])
        self._layout = layout
        self._pipe_layout = pipe_layout
        return layout, pipe_layout

    def _pipeline(self, entry: str, pipe_layout):
        cached = self._pipelines.get(entry)
        if cached is not None:
            return cached
        pipe = self.device.create_compute_pipeline(
            layout=pipe_layout,
            compute={"module": self.shader, "entry_point": entry},
        )
        self._pipelines[entry] = pipe
        return pipe

    def reduce(
        self,
        xs: np.ndarray | None,
        ys: np.ndarray | None,
        count: int,
        mode: int,
        x_buffer=None,
        y_buffer=None,
    ) -> tuple[float, int]:
        wgpu = self.wgpu
        nthreads = 64 if count >= 64 else max(count, 1)
        usage_in = wgpu.BufferUsage.STORAGE | wgpu.BufferUsage.COPY_DST
        usage_rw = wgpu.BufferUsage.STORAGE | wgpu.BufferUsage.COPY_SRC
        own = []
        if x_buffer is None:
            data = xs if count else np.zeros(1, dtype=np.float64)
            x_buffer = self.device.create_buffer_with_data(
                data=np.ascontiguousarray(data, dtype=np.float64),
                usage=usage_in,
            )
            own.append(x_buffer)
        if y_buffer is None:
            data = ys if ys is not None and count else np.zeros(1, dtype=np.float64)
            y_buffer = self.device.create_buffer_with_data(
                data=np.ascontiguousarray(data, dtype=np.float64),
                usage=usage_in,
            )
            own.append(y_buffer)
        params = np.array([count, nthreads, mode], dtype=np.uint32)
        bparams = self.device.create_buffer_with_data(data=params, usage=usage_in)
        bpartial = self.device.create_buffer(
            size=nthreads * _PARTIAL_BYTES,
            usage=usage_rw,
        )
        bout = self.device.create_buffer(size=12, usage=usage_rw)
        own.extend([bparams, bpartial, bout])
        try:
            layout, pipe_layout = self._layouts()
            buffers = {
                0: x_buffer,
                1: bparams,
                2: bpartial,
                3: bout,
                4: y_buffer,
            }
            entries = [
                {
                    "binding": index,
                    "resource": {"buffer": buf, "offset": 0, "size": buf.size},
                }
                for index, buf in buffers.items()
            ]
            group = self.device.create_bind_group(layout=layout, entries=entries)

            def dispatch(entry: str, groups: int) -> None:
                pipe = self._pipeline(entry, pipe_layout)
                encoder = self.device.create_command_encoder()
                compute = encoder.begin_compute_pass()
                compute.set_pipeline(pipe)
                compute.set_bind_group(0, group)
                compute.dispatch_workgroups(groups, 1, 1)
                compute.end()
                self.device.queue.submit([encoder.finish()])

            dispatch("accum", (nthreads + 63) // 64)
            dispatch("main", 1)
            raw = np.frombuffer(self.read(bout), dtype=np.uint32).copy()
            value = raw[:2].view(np.float64)[0]
            return value, int(raw[2])
        finally:
            for buf in own:
                destroy = getattr(buf, "destroy", None)
                if destroy is not None:
                    destroy()


class _BrowserBackend:
    """Emscripten device, upload, and readback through ``webgpu_dispatch.mjs``."""

    def info(self) -> dict[str, str]:
        from .webgpu_device import browser_adapter_info

        return browser_adapter_info()

    def upload(self, values: np.ndarray):
        from .webgpu_device import upload_storage

        data = np.ascontiguousarray(values, dtype=np.float64).reshape(-1)
        return upload_storage(data.tobytes())

    def read(self, buffer) -> bytes:
        from .webgpu_device import read_storage

        return read_storage(buffer, int(buffer.size))

    def reduce(
        self,
        xs: np.ndarray | None,
        ys: np.ndarray | None,
        count: int,
        mode: int,
        x_buffer=None,
        y_buffer=None,
    ) -> tuple[float, int]:
        from .webgpu_device import dispatch_repro

        return dispatch_repro(xs, ys, count, mode, x_buffer, y_buffer)


_BACKEND: _WgpuBackend | None = None
_BROWSER: _BrowserBackend | None = None


def _backend() -> _WgpuBackend:
    global _BACKEND
    if _BACKEND is None:
        _BACKEND = _WgpuBackend()
    return _BACKEND


def _browser_backend() -> _BrowserBackend:
    global _BROWSER
    if _BROWSER is None:
        _BROWSER = _BrowserBackend()
    return _BROWSER


def _host_vector(values) -> np.ndarray:
    array = np.asarray(values, dtype=np.float64)
    return np.ascontiguousarray(array, dtype=np.float64).reshape(-1)


def _raise_if_wide(flags: int, dot: bool) -> None:
    if (flags & _WIDE_FLAG) == 0:
        return
    if dot:
        raise WideAccumulatorRequired(
            "This dot needs the wide full-exponent accumulator. The WebGPU shader "
            "keeps products whose bits lie in the 67-limb reproducible sum. "
            "A host kernel is not substituted."
        )
    raise WideAccumulatorRequired(
        "The WebGPU sum overflowed its accumulator. A host kernel is not substituted."
    )


def _browser_pair(xs: np.ndarray | None, ys: np.ndarray | None, count: int, mode: int):
    """Ask the shared browser owner to submit ``webgpu_repro.wgsl``."""
    from .webgpu_device import dispatch_repro

    try:
        return dispatch_repro(xs, ys, count, mode)
    except RuntimeError as exc:
        raise WebGPUUnavailable(f"{exc} A host kernel is not substituted.") from exc


def require_device() -> dict[str, str]:
    """Open a WebGPU device, or raise ``WebGPUUnavailable``.

    Emscripten uses the browser dispatch owner. Other platforms use host wgpu.
    """
    if sys.platform == "emscripten":
        try:
            return _browser_backend().info()
        except (RuntimeError, ImportError) as exc:
            raise WebGPUUnavailable(f"{exc} A host kernel is not substituted.") from exc
    return _backend().info()


def device_info() -> dict[str, str]:
    return require_device()


def to_device(values: ArrayLike) -> GpuArray:
    array = np.ascontiguousarray(values, dtype=np.float64)
    if sys.platform == "emscripten":
        try:
            backend = _browser_backend()
            buffer = backend.upload(array.reshape(-1))
        except (RuntimeError, ImportError) as exc:
            raise WebGPUUnavailable(f"{exc} A host kernel is not substituted.") from exc
    else:
        backend = _backend()
        buffer = backend.upload(array.reshape(-1))
    return GpuArray(backend, buffer, int(array.size), tuple(int(dim) for dim in array.shape))


def _as_pair(values: ArrayLike | GpuArray):
    if isinstance(values, GpuArray):
        return values._count, None, values._buffer, values._backend
    array = np.ascontiguousarray(np.asarray(values, dtype=np.float64), dtype=np.float64)
    backend = _browser_backend() if sys.platform == "emscripten" else _backend()
    return int(array.size), array.reshape(-1), None, backend


def repro_sum(values: ArrayLike | GpuArray) -> np.float64:
    """Reproducible sum. The number is the shader's stored result."""
    if sys.platform == "emscripten" and not isinstance(values, GpuArray):
        host = _host_vector(values)
        value, flags = _browser_pair(host, None, int(host.size), 0)
        _raise_if_wide(flags, False)
        return value
    count, host, buffer, backend = _as_pair(values)
    value, flags = backend.reduce(host, None, count, 0, x_buffer=buffer)
    _raise_if_wide(flags, False)
    return value


def repro_dot(left: ArrayLike | GpuArray, right: ArrayLike | GpuArray) -> np.float64:
    """In-range exact dot. Products outside the 67-limb window raise."""
    if (
        sys.platform == "emscripten"
        and not isinstance(left, GpuArray)
        and not isinstance(right, GpuArray)
    ):
        left_host = _host_vector(left)
        right_host = _host_vector(right)
        if int(left_host.size) != int(right_host.size):
            raise ValueError(
                f"repro_dot lengths differ: {int(left_host.size)} and {int(right_host.size)}"
            )
        value, flags = _browser_pair(left_host, right_host, int(left_host.size), 1)
        _raise_if_wide(flags, True)
        return value
    left_n, left_host, left_buf, left_backend = _as_pair(left)
    right_n, right_host, right_buf, right_backend = _as_pair(right)
    if left_n != right_n:
        raise ValueError(f"repro_dot lengths differ: {left_n} and {right_n}")
    if left_buf is not None and right_buf is not None and left_backend is not right_backend:
        raise ValueError("repro_dot buffers are on different WebGPU devices")
    value, flags = left_backend.reduce(
        left_host,
        right_host,
        left_n,
        1,
        x_buffer=left_buf,
        y_buffer=right_buf,
    )
    _raise_if_wide(flags, True)
    return value


def _refuse_binary64(name: str) -> None:
    raise WebGPUUnsupported(
        f"WebGPU has no binary64 arithmetic, so rgsafemath.webgpu_repro.{name} is refused. "
        f"rgsafemath.webgpu.{name} runs the integer binary64 shader. "
        "A host kernel is not substituted."
    )


def sum2(*_args: object, **_kwargs: object) -> None:
    _refuse_binary64("sum2")


def dot2(*_args: object, **_kwargs: object) -> None:
    _refuse_binary64("dot2")


def erfcx(*_args: object, **_kwargs: object) -> None:
    _refuse_binary64("erfcx")


def erfcx_deriv(*_args: object, **_kwargs: object) -> None:
    _refuse_binary64("erfcx_deriv")


__all__ = [
    "GpuArray",
    "WebGPUUnavailable",
    "WebGPUUnsupported",
    "WideAccumulatorRequired",
    "device_info",
    "dot2",
    "erfcx",
    "erfcx_deriv",
    "repro_dot",
    "repro_sum",
    "require_device",
    "sum2",
    "to_device",
]
