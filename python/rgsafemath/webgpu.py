"""WebGPU dispatch for the shaders that ran.

Emscripten submits ``repro_sum``, ``sum2``, and ``repro_dot`` through
``navigator.gpu``. Dawn is the host path. ``dot2`` is the canonical 16-lane
product in ``webgpu_f64.wgsl``, one workgroup per lane. ``erfcx`` and
``erfcx_deriv`` stay on the interpreter in that file. Each interpreter step
has one call site.
A missing adapter raises ``RuntimeError``.
This module never calls the host kernel in place of a device result.
An empty reduction is the defined ``+0`` and is not dispatched, because a
zero-length storage buffer is not a ``vec2<u32>`` array.
"""

from __future__ import annotations

import contextlib
import os
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
from numpy.typing import ArrayLike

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
    "repro_sum": ("repro_sum", _SHADER),
    "sum2": ("sum2", _SHADER),
    "sum2_par": ("sum2_par", _SHADER),
    "dot2": ("dot2_lanes", _SHADER_F64),
    "erfcx": ("erfcx", _SHADER_F64),
    "erfcx_deriv": ("erfcx_deriv", _SHADER_F64),
}
_F64_ENTRIES = frozenset({"dot2", "dot2_lanes", "erfcx", "erfcx_deriv"})
_probe: bool | None = None


def _navigator_gpu():
    if sys.platform != "emscripten":
        return None
    from .webgpu_device import navigator_gpu

    return navigator_gpu()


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
    """The binary64 interpreter appends a status word. Other kernels stay 8 bytes."""
    return 12 if entry in _F64_ENTRIES else 8


def _decode_records(raw: bytes, count: int, entry: str) -> list[np.float64]:
    stride = _record_bytes(entry)
    if len(raw) != stride * count:
        raise RuntimeError(f"WebGPU returned {len(raw)} bytes for {count} results. {_NO_HOST}")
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
            with tempfile.NamedTemporaryFile(delete=False) as handle:
                handle.write(payload)
                paths.append(handle.name)
        # The runner waits 1 ms more for every 32 input bytes, see submitBudget.
        seconds = 180 + sum(len(payload) for payload in payloads) / 32000
        code, out, err = _run([str(shader), entry, *paths], seconds)
    finally:
        for path in paths:
            with contextlib.suppress(OSError):
                os.unlink(path)
    if code == 3:
        raise RuntimeError(_ABSENT)
    if code != 0:
        detail = err.strip() or f"webgpu runner exited {code}"
        raise RuntimeError(f"{detail} {_NO_HOST}")
    return _decode_records(out, len(payloads), entry)


def _browser_dispatch_many(shader: Path, entry: str, payloads: list[bytes]) -> list[np.float64]:
    """Dispatch each payload on the shared browser device, in input order."""
    from .webgpu_device import dispatch_mapped, dispatch_sum2_par

    if entry == "sum2_par":
        raws = [dispatch_sum2_par(shader, payload) for payload in payloads]
        return [_decode_records(raw, 1, "sum2")[0] for raw in raws]
    if entry == "dot2_lanes":
        from .webgpu_device import dispatch_dot2_lanes

        raws = [dispatch_dot2_lanes(shader, payload) for payload in payloads]
        return [_decode_records(raw, 1, entry)[0] for raw in raws]
    stride = _record_bytes(entry)
    raws = [dispatch_mapped(shader, entry, payload, stride) for payload in payloads]
    return [_decode_records(raw, 1, entry)[0] for raw in raws]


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
        for slot, value in zip(slots, got, strict=True):
            results[slot] = value
        return [np.float64(item) for item in results]
    got = _node_dispatch(shader, entry, payloads)
    for slot, value in zip(slots, got, strict=True):
        results[slot] = value
    return [np.float64(item) for item in results]


def repro_sum(values: ArrayLike) -> np.float64:
    """Order-independent sum on the device. Empty input is the defined ``+0``."""
    return dispatch_many("repro_sum", [np.asarray(values)])[0]


def _number_or(exact: np.float64, value: np.float64) -> np.float64:
    """``exact``, or ``value`` if that is NaN. ``value`` keeps the payload of the first NaN."""
    return value if np.isnan(exact) else exact


def sum2(values: ArrayLike) -> np.float64:
    """Canonical lane ``sum2`` on the device. Empty input is the defined ``+0``.

    Eight or more values use four workgroups of four native lanes.
    Shorter inputs stay sequential.
    A running sum can overflow on the way to a finite sum. Where the result is
    not finite, a second dispatch takes the exact sum, as the native ``sum2`` does.
    """
    array = _as_f64_1d(values)
    name = "sum2_par" if array.size >= 8 else "sum2"
    value = dispatch_many(name, [array])[0]
    return value if np.isfinite(value) else _number_or(repro_sum(array), value)


def _program_array(words: list[int]) -> np.ndarray:
    raw = np.asarray(words, dtype=np.uint32).tobytes()
    if len(raw) % 8:
        raw += b"\x00\x00\x00\x00"
    return np.frombuffer(raw, dtype=np.float64)


def _lane_payload(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    """n, padding, x, then y. The lane shader reads this as u32 pairs."""
    n = int(left.size)
    raw = np.zeros(1 + n * 2, dtype=np.float64)
    raw[:1].view(np.uint32)[0] = n
    raw[1 : 1 + n] = left
    raw[1 + n :] = right
    return raw


def dot2(x: ArrayLike, y: ArrayLike) -> np.float64:
    """Canonical lane ``dot2`` on the device. Empty input is the defined ``+0``.

    Where the result is not finite, ``repro_dot`` takes the exact sum on the
    device, as the native ``dot2`` does. The infinity or NaN of the running sum
    stays where a product needs the wide accumulator, and on a host without the
    ``wgpu`` device that ``repro_dot`` uses.
    """
    left = _as_f64_1d(x)
    right = _as_f64_1d(y)
    if left.shape != right.shape:
        raise ValueError("dot2: slice lengths differ")
    if left.size == 0:
        return np.float64(0.0)
    value = dispatch_many("dot2", [_lane_payload(left, right)])[0]
    return value if np.isfinite(value) else _exact_dot_or(value, left, right)


def _exact_dot_or(value: np.float64, left: np.ndarray, right: np.ndarray) -> np.float64:
    from rgsafemath.webgpu_repro import WebGPUUnavailable, WideAccumulatorRequired
    from rgsafemath.webgpu_repro import repro_dot as run

    try:
        return _number_or(run(left, right), value)
    except WideAccumulatorRequired:
        return value
    except WebGPUUnavailable:
        if sys.platform == "emscripten":
            raise
        return value


def repro_dot(x: ArrayLike, y: ArrayLike) -> np.float64:
    """In-range reproducible dot from ``webgpu_repro.wgsl``.

    Emscripten submits that shader through ``navigator.gpu``. Other platforms
    use the wgpu device. A missing device raises. This function does not call
    the host dot.
    """
    from rgsafemath.webgpu_repro import WebGPUUnavailable
    from rgsafemath.webgpu_repro import repro_dot as run

    try:
        return run(x, y)
    except WebGPUUnavailable as exc:
        raise RuntimeError(f"{exc} {_NO_HOST}") from exc


def erfcx(values: ArrayLike) -> np.ndarray:
    """``erfcx`` on the device, one value per dispatch, in input order."""
    from .webgpu_prog import program_erfcx

    data = _as_f64_1d(values)
    if data.size == 0:
        return np.zeros((0,), dtype=np.float64)
    programs = [_program_array(program_erfcx(float(item))) for item in data]
    got = dispatch_many("erfcx", programs)
    return np.asarray(got, dtype=np.float64)


def erfcx_deriv(x: ArrayLike, y: ArrayLike) -> np.ndarray:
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
