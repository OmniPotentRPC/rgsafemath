"""WebGPU entry for the GPU kernels.

WGSL has no binary64. CUDA and HIP cannot be loaded in a browser. This module
asks the page for a device and for a shader that contains ``f64``. It raises
when either is missing. It does not return a result computed on the host.
"""

from __future__ import annotations

import sys


def probe() -> dict:
    """Describe the WebGPU device visible to this process."""
    report: dict = {
        "platform": sys.platform,
        "navigator_gpu": False,
        "device": None,
        "binary64": False,
        "shader_error": "",
    }
    gpu = _navigator_gpu()
    report["navigator_gpu"] = gpu is not None
    if gpu is None:
        report["shader_error"] = "navigator.gpu is absent"
        return report
    try:
        adapter = gpu.requestAdapter()
        device = getattr(adapter, "requestDevice", lambda: None)()
    except Exception as exc:
        report["shader_error"] = f"requestAdapter failed: {exc}"
        return report
    if device is None:
        report["shader_error"] = "WebGPU adapter has no device"
        return report
    report["device"] = "webgpu"
    source = "fn main() { let x: f64 = 1.0; }"
    try:
        shader = device.createShaderModule(code=source)
        info = getattr(shader, "getCompilationInfo", lambda: None)()
        messages = getattr(info, "messages", None)
        if messages:
            report["shader_error"] = "; ".join(str(item) for item in messages)
        else:
            report["binary64"] = True
    except Exception as exc:
        report["shader_error"] = str(exc)
    return report


def _navigator_gpu():
    try:
        import js
    except Exception:
        return None
    navigator = getattr(js, "navigator", None)
    if navigator is None:
        return None
    return getattr(navigator, "gpu", None)


def run_kernel(name: str, *_args, **_kwargs):
    """Refuse a GPU kernel unless a WebGPU device compiled binary64.

    The refusal is the result. A missing device or a missing ``f64`` type does
    not fall back to a host reduction.
    """
    info = probe()
    if not info["device"]:
        raise RuntimeError(
            f"WebGPU has no device ({info['shader_error']}), so rgsafemath "
            f"did not run GPU kernel {name}. No host result is substituted."
        )
    if not info["binary64"]:
        raise RuntimeError(
            "WebGPU shaders have no binary64 "
            f"({info['shader_error']}), so rgsafemath did not run GPU kernel {name}. "
            "No host result is substituted."
        )
    raise RuntimeError(
        f"WebGPU accepted a binary64 shader, and this build has no WGSL body for {name}. "
        "No host result is substituted."
    )


def repro_sum(values):
    return run_kernel("repro_sum", values)


def sum2(values):
    return run_kernel("sum2", values)


def dot2(left, right):
    return run_kernel("dot2", left, right)


def erfcx(values):
    return run_kernel("erfcx", values)


def erfcx_deriv(values, current):
    return run_kernel("erfcx_deriv", values, current)
