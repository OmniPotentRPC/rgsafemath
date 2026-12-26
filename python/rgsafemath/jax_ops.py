"""Drop-in JAX XLA FFI (`jax.ffi`) integration for rgsafemath.

Provides familiar `axis` / `keepdims` reductions (`repro_sum`, `sum2`,
`repro_dot`) and certified special/matrix operators (`erfcx`, `lambert_w0`,
`log_sum_exp`, `ozaki2_matmul`) with `jax.jit`, nested `jax.vmap`, and
forward/reverse-mode `jax.grad` support.

Strict numerical & device contracts:
- Mode selection is explicit: `mode="repro"` (exact order-independent binary64),
  `mode="accurate"` (106-bit compensated EFT), or `mode="native"` (ordinary JAX).
- Reproducible/accurate modes require `float64` (no silent precision downgrade
  when `jax_enable_x64=False`) and an explicitly registered backend for the
  input array's platform (no silent host copies from GPU to CPU).
"""

from __future__ import annotations

import ctypes
import functools
import math
import os
import pathlib
import sys
import warnings
from typing import Literal

# Pyodide has no JAX package. A CUDA registration still has to import and
# raise before any library search, so the import is native-only.
if sys.platform != "emscripten":
    import jax
    import jax.numpy as jnp

from rgsafemath._platform import require_gpu
from rgsafemath.axes import (
    empty_axis,
    expand_dims,
    moveaxis,
    reduction_sum,
    reshape,
    scalar_dot_axis,
    scalar_dot_sum,
    transpose,
)


class _SkippedJvp:
    def __init__(self, function):
        self.function = function

    def __call__(self, *args, **kwargs):
        return self.function(*args, **kwargs)

    def defjvp(self, jvp):
        return jvp


def _custom_jvp(fn):
    if sys.platform == "emscripten":
        return _SkippedJvp(fn)
    return jax.custom_jvp(fn)


_REGISTERED_PLATFORMS: set[str] = set()
_REGISTERED_TARGETS: dict[str, set[str]] = {}
_LOADED_LIBS: dict[str, ctypes.CDLL] = {}

_CPU_TARGETS = (
    "rgsafemath_xla_repro_sum_f64",
    "rgsafemath_xla_sum2_f64",
    "rgsafemath_xla_repro_sum_rows_f64",
    "rgsafemath_xla_sum2_rows_f64",
    "rgsafemath_xla_dot2_rows_f64",
    "rgsafemath_xla_repro_dot_rows_f64",
    "rgsafemath_xla_erfcx_f64",
    "rgsafemath_xla_erfcx_deriv_f64",
    "rgsafemath_xla_erfcx_deriv_certified_f64",
    "rgsafemath_xla_lambert_w0_f64",
    "rgsafemath_xla_log_sum_exp_f64",
    "rgsafemath_xla_log_sum_exp_rows_f64",
    "rgsafemath_xla_ozaki2_matmul_f64",
    "rgsafemath_xla_ozaki2_matmul_batched_f64",
    "rgsm_repro_rows_f64",
    "rgsm_sum2_rows_f64",
    "rgsm_dot2_rows_f64",
    "rgsm_repro_dot_rows_f64",
    "rgsm_log_sum_exp_rows_f64",
    "rgsm_ozaki2_matmul_batched_f64",
)

# CUDA library exports only device row handlers. Host symbols are never
# registered on the CUDA platform. JAX 0.12 reports that platform as "gpu";
# older JAX reports "cuda". Both names select this library.
_CUDA_PLATFORM_ALIASES = frozenset({"cuda", "gpu"})
_CUDA_TARGETS = (
    "rgsafemath_xla_repro_sum_rows_f64",
    "rgsafemath_xla_sum2_rows_f64",
    "rgsafemath_xla_dot2_rows_f64",
    "rgsafemath_xla_repro_dot_rows_f64",
    "rgsm_repro_rows_f64",
    "rgsm_sum2_rows_f64",
    "rgsm_dot2_rows_f64",
    "rgsm_repro_dot_rows_f64",
)


def _discover_ffi_lib(lib_path: str | os.PathLike | None = None) -> pathlib.Path:
    if lib_path is not None:
        return pathlib.Path(lib_path).resolve()
    env_path = os.environ.get("RGSAFEMATH_JAX_FFI_LIB")
    if env_path:
        return pathlib.Path(env_path).resolve()
    pkg_dir = pathlib.Path(__file__).resolve().parent
    for name in ("librgsafemath_jax_ffi.so", "librgsafemath_jax_ffi.dylib"):
        candidate = pkg_dir / name
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(
        "librgsafemath_jax_ffi not found. Pass lib_path, set RGSAFEMATH_JAX_FFI_LIB, "
        "or call with mode='native' for explicit JAX-native arithmetic."
    )


def _discover_cuda_ffi_lib(lib_path: str | os.PathLike | None = None) -> pathlib.Path:
    """Locate `librgsafemath_jax_cuda_ffi.so`. Never returns the CPU FFI library."""
    if lib_path is not None:
        path = pathlib.Path(lib_path).resolve()
        if not path.is_file():
            raise FileNotFoundError(f"CUDA XLA FFI library not found: {path}")
        return path
    env_path = os.environ.get("RGSAFEMATH_JAX_CUDA_FFI_LIB")
    if env_path:
        path = pathlib.Path(env_path).resolve()
        if not path.is_file():
            raise FileNotFoundError(f"RGSAFEMATH_JAX_CUDA_FFI_LIB does not exist: {path}")
        return path
    search_dirs = [pathlib.Path(__file__).resolve().parent]
    cpu_env = os.environ.get("RGSAFEMATH_JAX_FFI_LIB")
    if cpu_env:
        search_dirs.append(pathlib.Path(cpu_env).resolve().parent)
    for directory in search_dirs:
        candidate = directory / "librgsafemath_jax_cuda_ffi.so"
        if candidate.is_file():
            return candidate.resolve()
    raise FileNotFoundError(
        "librgsafemath_jax_cuda_ffi.so not found. Set RGSAFEMATH_JAX_CUDA_FFI_LIB "
        "or place it next to the CPU FFI library. Silent host copies are forbidden."
    )


def _is_cuda_platform(platform: str) -> bool:
    return platform in _CUDA_PLATFORM_ALIASES


def _cuda_runtime_platform() -> str:
    """Platform string JAX attaches to a CUDA device."""
    for name in ("cuda", "gpu"):
        devs = ()
        try:
            devs = jax.devices(name)
        except Exception:
            devs = ()
        if devs:
            return devs[0].platform
    return "cuda"


def register_xla_ffi(
    lib_path: str | os.PathLike | None = None,
    *,
    platform: str = "cpu",
) -> str:
    """Register XLA FFI targets for `platform`.

    `platform="cuda"` (and JAX 0.12's `"gpu"` alias) loads only
    `librgsafemath_jax_cuda_ffi` and refuses a library that does not export
    `rgsafemath_jax_cuda_ffi_register`, so host handlers are never bound onto
    CUDA. Targets are registered under the platform string the CUDA device
    actually reports.
    On WebAssembly a CUDA platform raises ``RuntimeError`` before that search.
    """
    if sys.platform == "emscripten" and not _is_cuda_platform(platform):
        return "wasm-inproc"
    cuda = _is_cuda_platform(platform)
    if cuda:
        require_gpu("JAX CUDA XLA FFI")
        resolved_path = _discover_cuda_ffi_lib(lib_path)
        names = _CUDA_TARGETS
        platform = _cuda_runtime_platform()
    else:
        resolved_path = _discover_ffi_lib(lib_path)
        names = _CPU_TARGETS
    resolved = str(resolved_path)
    lib = ctypes.cdll.LoadLibrary(resolved)
    if cuda:
        register = getattr(lib, "rgsafemath_jax_cuda_ffi_register", None)
        if register is None:
            raise RuntimeError(
                f"{resolved} is not the rgsafemath CUDA XLA FFI library "
                "(missing rgsafemath_jax_cuda_ffi_register). "
                "Refusing to bind host handlers on platform 'cuda'."
            )
        register.restype = None
        register()
    _LOADED_LIBS[platform] = lib

    found: set[str] = set()
    for name in names:
        fn = getattr(lib, name, None)
        if fn is None:
            continue
        jax.ffi.register_ffi_target(name, jax.ffi.pycapsule(fn), platform=platform)
        found.add(name)
    if cuda:
        required = {
            "rgsafemath_xla_repro_sum_rows_f64",
            "rgsafemath_xla_sum2_rows_f64",
            "rgsafemath_xla_dot2_rows_f64",
            "rgsafemath_xla_repro_dot_rows_f64",
        }
        missing = sorted(required - found)
        if missing:
            raise RuntimeError(f"CUDA XLA FFI library {resolved} is missing handlers: {missing}")
    elif not found:
        raise RuntimeError(f"No rgsafemath XLA FFI symbols found in {resolved}")
    _REGISTERED_TARGETS[platform] = found
    _REGISTERED_PLATFORMS.add(platform)
    return resolved


def _pinned_platform() -> str | None:
    """Platform of `jax_default_device`, if the caller pinned one.

    `Array.devices()` cannot be read while `jit` is tracing. Falling back to
    `jax.default_backend()` would report the CUDA plugin even when the default
    device is the CPU, and the host handlers would be refused.
    """
    try:
        dev = jax.config.jax_default_device
    except Exception:
        return None
    if dev is None:
        return None
    if isinstance(dev, str):
        return dev
    platform = getattr(dev, "platform", None)
    return platform if isinstance(platform, str) else None


def _array_platform(x: jax.Array) -> str:
    try:
        devs = x.devices()
        if devs:
            return next(iter(devs)).platform
    except Exception:
        pinned = _pinned_platform()
        if pinned:
            return pinned
    pinned = _pinned_platform()
    if pinned:
        return pinned
    return jax.default_backend()


def _require_registered_f64(
    x: jax.Array, op_name: str, target: str | None = None, *, backend: bool = True
) -> None:
    if x.dtype != jnp.float64:
        raise TypeError(
            f"rgsafemath.jax_ops.{op_name} requires float64 (got {x.dtype}); "
            "enable jax_enable_x64=True and pass float64, or choose mode='native'."
        )
    if not backend:
        return
    plat = _array_platform(x)
    if _is_cuda_platform(plat) and plat not in _REGISTERED_PLATFORMS:
        try:
            register_xla_ffi(platform=plat)
        except (FileNotFoundError, OSError, RuntimeError) as exc:
            raise RuntimeError(
                f"rgsafemath.jax_ops.{op_name} received {plat} inputs but no CUDA "
                "XLA FFI library is available. Set RGSAFEMATH_JAX_CUDA_FFI_LIB to "
                "librgsafemath_jax_cuda_ffi.so. Silent host copies are forbidden."
            ) from exc
    if plat not in _REGISTERED_PLATFORMS:
        raise RuntimeError(
            f"No rgsafemath XLA FFI backend registered for platform '{plat}' "
            f"(registered: {sorted(_REGISTERED_PLATFORMS)}). "
            "Call register_xla_ffi(...) for this backend or pass mode='native'; "
            "silent host copies are forbidden."
        )
    if target is not None and target not in _REGISTERED_TARGETS.get(plat, set()):
        raise NotImplementedError(
            f"rgsafemath.jax_ops.{op_name} has no XLA FFI target '{target}' "
            f"on platform '{plat}'. Silent host copies are forbidden."
        )


def _normalize_axes(ndim: int, axis: int | tuple[int, ...] | None) -> tuple[int, ...]:
    from rgsafemath.axes import normalize_axes

    return normalize_axes(ndim, axis)


# ---------------------------------------------------------------------------
# Row-batched primitives (jit + nested vmap + custom_jvp / grad)
# ---------------------------------------------------------------------------
@_custom_jvp
def _repro_sum_rows(x: jax.Array) -> jax.Array:
    out_type = jax.ShapeDtypeStruct(x.shape[:-1], jnp.float64)
    return jax.ffi.ffi_call(
        "rgsafemath_xla_repro_sum_rows_f64",
        out_type,
        vmap_method="broadcast_all",
    )(x)


@_repro_sum_rows.defjvp
def _repro_sum_rows_jvp(primals, tangents):
    (x,) = primals
    (dx,) = tangents
    return _repro_sum_rows(x), jnp.sum(dx, axis=-1)


@_custom_jvp
def _sum2_rows(x: jax.Array) -> jax.Array:
    out_type = jax.ShapeDtypeStruct(x.shape[:-1], jnp.float64)
    return jax.ffi.ffi_call(
        "rgsafemath_xla_sum2_rows_f64",
        out_type,
        vmap_method="broadcast_all",
    )(x)


@_sum2_rows.defjvp
def _sum2_rows_jvp(primals, tangents):
    (x,) = primals
    (dx,) = tangents
    return _sum2_rows(x), jnp.sum(dx, axis=-1)


@_custom_jvp
def _repro_dot_rows(x: jax.Array, y: jax.Array) -> jax.Array:
    out_type = jax.ShapeDtypeStruct(x.shape[:-1], jnp.float64)
    return jax.ffi.ffi_call(
        "rgsafemath_xla_repro_dot_rows_f64",
        out_type,
        vmap_method="broadcast_all",
    )(x, y)


@_repro_dot_rows.defjvp
def _repro_dot_rows_jvp(primals, tangents):
    (x, y) = primals
    (dx, dy) = tangents
    return _repro_dot_rows(x, y), jnp.sum(dx * y + x * dy, axis=-1)


@_custom_jvp
def _dot2_rows(x: jax.Array, y: jax.Array) -> jax.Array:
    out_type = jax.ShapeDtypeStruct(x.shape[:-1], jnp.float64)
    return jax.ffi.ffi_call(
        "rgsafemath_xla_dot2_rows_f64",
        out_type,
        vmap_method="broadcast_all",
    )(x, y)


@_dot2_rows.defjvp
def _dot2_rows_jvp(primals, tangents):
    (x, y) = primals
    (dx, dy) = tangents
    return _dot2_rows(x, y), jnp.sum(dx * y + x * dy, axis=-1)


def _reduce_axes(
    x: jax.Array,
    axis: int | tuple[int, ...] | None,
    keepdims: bool,
    row_fn,
) -> jax.Array:
    nd = x.ndim
    axes = _normalize_axes(nd, axis)
    if not axes:
        return x
    if nd == 0:
        return x
    keep = tuple(i for i in range(nd) if i not in axes)
    keep_shape = tuple(x.shape[i] for i in keep)
    red_width = math.prod(x.shape[i] for i in axes)
    perm = keep + axes
    if perm != tuple(range(nd)):
        x = transpose(x, perm)
    x_2d = reshape(x, keep_shape + (red_width,))
    y = row_fn(x_2d)
    if keepdims:
        y = expand_dims(y, axes)
    return y


# ---------------------------------------------------------------------------
# 1. repro_sum & sum2 (drop-in axis/keepdims/jit/vmap/grad reductions)
# ---------------------------------------------------------------------------
def repro_sum(
    x: jax.Array,
    axis: int | tuple[int, ...] | None = None,
    keepdims: bool = False,
    *,
    mode: Literal["repro", "accurate", "native"] = "repro",
) -> jax.Array:
    """Bit-exact, order-independent reduction along `axis`."""
    if sys.platform == "emscripten":
        from rgsafemath.wasm_kernels import jax_reduce

        return jax_reduce("repro", x, axis, keepdims, mode)
    arr = jnp.asarray(x)
    if mode == "native":
        return reduction_sum(arr, axis, keepdims)
    if mode == "accurate":
        return sum2(arr, axis=axis, keepdims=keepdims, mode="accurate")
    if mode != "repro":
        raise ValueError("mode must be 'repro', 'accurate', or 'native'")
    if empty_axis(axis):
        _require_registered_f64(arr, "repro_sum", backend=False)
        return arr
    _require_registered_f64(arr, "repro_sum", "rgsafemath_xla_repro_sum_rows_f64")
    if arr.ndim == 0:
        axes = _normalize_axes(0, axis)
        del axes
        return _repro_sum_rows(reshape(arr, (1,)))
    return _reduce_axes(arr, axis, keepdims, _repro_sum_rows)


def sum2(
    x: jax.Array,
    axis: int | tuple[int, ...] | None = None,
    keepdims: bool = False,
    *,
    mode: Literal["accurate", "repro", "native"] = "accurate",
) -> jax.Array:
    """106-bit compensated Ogita-Rump-Oishi reduction along `axis`."""
    if sys.platform == "emscripten":
        from rgsafemath.wasm_kernels import jax_reduce

        return jax_reduce("sum2", x, axis, keepdims, mode)
    arr = jnp.asarray(x)
    if mode == "native":
        return reduction_sum(arr, axis, keepdims)
    if mode == "repro":
        return repro_sum(arr, axis=axis, keepdims=keepdims, mode="repro")
    if mode != "accurate":
        raise ValueError("mode must be 'accurate', 'repro', or 'native'")
    if empty_axis(axis):
        _require_registered_f64(arr, "sum2", backend=False)
        return arr
    _require_registered_f64(arr, "sum2", "rgsafemath_xla_sum2_rows_f64")
    if arr.ndim == 0:
        _normalize_axes(0, axis)
        return _sum2_rows(reshape(arr, (1,)))
    return _reduce_axes(arr, axis, keepdims, _sum2_rows)


def repro_dot(
    x: jax.Array,
    y: jax.Array,
    axis: int | tuple[int, ...] | None = -1,
    keepdims: bool = False,
    *,
    mode: Literal["repro", "accurate", "native"] = "repro",
) -> jax.Array:
    """Inner product along one `axis`.

    `mode="repro"` is the full-exponent exact dot, `mode="accurate"` is the
    106-bit `dot2` product, and `mode="native"` sums through the array namespace.
    A 0-d native product sums every axis after the shared axis check.
    """
    if sys.platform == "emscripten":
        from rgsafemath.wasm_kernels import jax_dot

        return jax_dot(x, y, axis, keepdims, mode)
    ax = jnp.asarray(x)
    ay = jnp.asarray(y)
    if ax.shape != ay.shape:
        raise ValueError(f"repro_dot requires matching shapes, got {ax.shape} and {ay.shape}")
    if ax.ndim == 0:
        axis = scalar_dot_axis(axis)
    if mode == "native":
        return scalar_dot_sum(ax * ay, axis, keepdims)
    if mode == "accurate":
        row_fn = _dot2_rows
        target = "rgsafemath_xla_dot2_rows_f64"
    elif mode == "repro":
        row_fn = _repro_dot_rows
        target = "rgsafemath_xla_repro_dot_rows_f64"
    else:
        raise ValueError("mode must be 'repro', 'accurate', or 'native'")
    _require_registered_f64(ax, "repro_dot", target)
    _require_registered_f64(ay, "repro_dot", target)
    if ax.ndim == 0:
        prod = row_fn(reshape(ax, (1,)), reshape(ay, (1,)))
        return reshape(prod, ())
    axes = _normalize_axes(ax.ndim, axis)
    if len(axes) != 1:
        raise ValueError(f"repro_dot reduces exactly one axis, got {axis!r}")
    norm_ax = axes[0]
    if norm_ax != ax.ndim - 1:
        ax = moveaxis(ax, norm_ax, -1)
        ay = moveaxis(ay, norm_ax, -1)
    result = row_fn(ax, ay)
    if keepdims:
        result = expand_dims(result, norm_ax)
    return result


# ---------------------------------------------------------------------------
# 2. erfcx and its derivative (one pole-free rational each, XLA FFI)
# ---------------------------------------------------------------------------
@_custom_jvp
def _erfcx_ffi(x64: jax.Array) -> jax.Array:
    out_type = jax.ShapeDtypeStruct(x64.shape, jnp.float64)
    return jax.ffi.ffi_call("rgsafemath_xla_erfcx_f64", out_type, vmap_method="broadcast_all")(x64)


@functools.cache
def _warn_old_erfcx_deriv() -> None:
    warnings.warn(
        "The loaded rgsafemath JAX library was built from 0.13.0 or earlier and has no "
        "rgsafemath_xla_erfcx_deriv_certified_f64. The gradient of erfcx uses the less "
        "accurate derivative of 0.13.0. Build the library again to get the certified one.",
        RuntimeWarning,
        stacklevel=2,
    )


@_erfcx_ffi.defjvp
def _erfcx_jvp(primals, tangents):
    (x64,) = primals
    (dx,) = tangents
    y = _erfcx_ffi(x64)
    out_type = jax.ShapeDtypeStruct(x64.shape, jnp.float64)
    target = "rgsafemath_xla_erfcx_deriv_certified_f64"
    args = (x64,)
    registered = _REGISTERED_TARGETS.get(_array_platform(x64), set())
    if target not in registered and "rgsafemath_xla_erfcx_deriv_f64" in registered:
        _warn_old_erfcx_deriv()
        target = "rgsafemath_xla_erfcx_deriv_f64"
        args = (x64, y)
    dy_dx = jax.ffi.ffi_call(target, out_type, vmap_method="broadcast_all")(*args)
    return y, dy_dx * dx


def erfcx(x: jax.Array) -> jax.Array:
    if sys.platform == "emscripten":
        from rgsafemath.wasm_kernels import jax_erfcx

        return jax_erfcx(x)
    arr = jnp.asarray(x)
    _require_registered_f64(arr, "erfcx", "rgsafemath_xla_erfcx_f64")
    return _erfcx_ffi(arr)


# ---------------------------------------------------------------------------
# 3. lambert_w0 (Puiseux-EFT XLA FFI + singularity-free JVP/VJP)
# ---------------------------------------------------------------------------
@_custom_jvp
def _lambert_w0_ffi(z64: jax.Array) -> jax.Array:
    out_type = jax.ShapeDtypeStruct(z64.shape, jnp.float64)
    return jax.ffi.ffi_call("rgsafemath_xla_lambert_w0_f64", out_type, vmap_method="broadcast_all")(
        z64
    )


@_lambert_w0_ffi.defjvp
def _lambert_w0_jvp(primals, tangents):
    (z64,) = primals
    (dz,) = tangents
    w = _lambert_w0_ffi(z64)
    near_zero = jnp.abs(z64) < 1.0e-8
    safe_z = jnp.where(near_zero, 1.0, z64)
    dw_dz = jnp.where(near_zero, 1.0 / (jnp.exp(w) * (1.0 + w)), w / (safe_z * (1.0 + w)))
    return w, dw_dz * dz


def lambert_w0(z: jax.Array) -> jax.Array:
    if sys.platform == "emscripten":
        from rgsafemath.wasm_kernels import jax_lambert_w0

        return jax_lambert_w0(z)
    arr = jnp.asarray(z)
    _require_registered_f64(arr, "lambert_w0", "rgsafemath_xla_lambert_w0_f64")
    return _lambert_w0_ffi(arr)


# ---------------------------------------------------------------------------
# 4. log_sum_exp (Blanchard-Higham-Higham XLA FFI + overflow-free softmax JVP)
# ---------------------------------------------------------------------------
@_custom_jvp
def _log_sum_exp_ffi(x64: jax.Array) -> jax.Array:
    # Rows kernel reduces the last axis. Its output rank is input rank minus 1.
    out_type = jax.ShapeDtypeStruct(x64.shape[:-1], jnp.float64)
    return jax.ffi.ffi_call(
        "rgsafemath_xla_log_sum_exp_rows_f64",
        out_type,
        vmap_method="broadcast_all",
    )(x64)


@_log_sum_exp_ffi.defjvp
def _log_sum_exp_jvp(primals, tangents):
    (x64,) = primals
    (dx,) = tangents
    y = _log_sum_exp_ffi(x64)
    # custom_vjp cannot be used with jax.jvp. This JVP is linear in dx, so
    # reverse-mode grad is the transpose: g * exp(x - logsumexp(x)).
    extra = (1,) * (x64.ndim - y.ndim)
    y_b = jnp.reshape(y, y.shape + extra)
    return y, jnp.sum(jnp.exp(x64 - y_b) * dx, axis=-1)


def log_sum_exp(x: jax.Array) -> jax.Array:
    if sys.platform == "emscripten":
        from rgsafemath.wasm_kernels import jax_log_sum_exp

        return jax_log_sum_exp(x)
    arr = jnp.asarray(x)
    _require_registered_f64(arr, "log_sum_exp", "rgsafemath_xla_log_sum_exp_rows_f64")
    # One flattened row makes the rows kernel a full reduction. Reshape's
    # own VJP restores the input layout, including under vmap.
    flat = jnp.reshape(arr, (-1,))
    return _log_sum_exp_ffi(flat)


# ---------------------------------------------------------------------------
# 5. ozaki2_matmul (Ozaki Scheme II CRT GEMM inside XLA + custom_jvp)
# ---------------------------------------------------------------------------
@_custom_jvp
def _ozaki2_matmul_ffi(a64: jax.Array, b64: jax.Array) -> jax.Array:
    if a64.ndim < 2 or b64.ndim < 2:
        raise ValueError(
            f"ozaki2_matmul expects (..., m, k) and (..., k, n), got {a64.shape} and {b64.shape}"
        )
    if a64.shape[:-2] != b64.shape[:-2] or a64.shape[-1] != b64.shape[-2]:
        raise ValueError(
            f"ozaki2_matmul batch/contract dimensions mismatch: {a64.shape} vs {b64.shape}"
        )
    out_shape = a64.shape[:-2] + (a64.shape[-2], b64.shape[-1])
    out_type = jax.ShapeDtypeStruct(out_shape, jnp.float64)
    return jax.ffi.ffi_call(
        "rgsafemath_xla_ozaki2_matmul_batched_f64",
        out_type,
        vmap_method="broadcast_all",
    )(a64, b64)


@_ozaki2_matmul_ffi.defjvp
def _ozaki2_matmul_jvp(primals, tangents):
    a64, b64 = primals
    da, db = tangents
    # d(A @ B) = dA @ B + A @ dB. The tangent uses jnp.matmul because the
    # FFI target has no transpose rule; calling this custom op in the tangent
    # makes reverse-mode AD raise. jnp.matmul stays on device and transposes
    # to (G @ B.T, A.T @ G). The primal value still comes from the FFI kernel.
    primal = _ozaki2_matmul_ffi(a64, b64)
    return primal, jnp.matmul(da, b64) + jnp.matmul(a64, db)


def ozaki2_matmul(a: jax.Array, b: jax.Array) -> jax.Array:
    if sys.platform == "emscripten":
        from rgsafemath.wasm_kernels import jax_ozaki2_matmul

        return jax_ozaki2_matmul(a, b)
    a64 = jnp.asarray(a)
    b64 = jnp.asarray(b)
    _require_registered_f64(a64, "ozaki2_matmul", "rgsafemath_xla_ozaki2_matmul_batched_f64")
    _require_registered_f64(b64, "ozaki2_matmul", "rgsafemath_xla_ozaki2_matmul_batched_f64")
    return _ozaki2_matmul_ffi(a64, b64)


def sum(
    x: jax.Array,
    axis: int | tuple[int, ...] | None = None,
    keepdims: bool = False,
    *,
    mode: Literal["repro", "accurate", "native"] = "repro",
) -> jax.Array:
    """Drop-in reduction. Defaults to reproducible `repro_sum`."""
    return repro_sum(x, axis=axis, keepdims=keepdims, mode=mode)


def dot(
    x: jax.Array,
    y: jax.Array,
    axis: int | tuple[int, ...] | None = -1,
    keepdims: bool = False,
    *,
    mode: Literal["repro", "accurate", "native"] = "repro",
) -> jax.Array:
    """Drop-in inner product. Defaults to exact `repro_dot`."""
    return repro_dot(x, y, axis=axis, keepdims=keepdims, mode=mode)


def matmul(
    a: jax.Array,
    b: jax.Array,
    *,
    mode: Literal["repro", "accurate", "native"] = "repro",
) -> jax.Array:
    """Drop-in matmul. Non-native modes use batched Ozaki Scheme II GEMM."""
    if sys.platform == "emscripten":
        from rgsafemath.wasm_kernels import jax_matmul

        return jax_matmul(a, b, mode)
    if mode == "native":
        return jnp.matmul(jnp.asarray(a), jnp.asarray(b))
    if mode not in ("repro", "accurate"):
        raise ValueError("mode must be 'repro', 'accurate', or 'native'")
    return ozaki2_matmul(a, b)


__all__ = [
    "dot",
    "erfcx",
    "lambert_w0",
    "log_sum_exp",
    "matmul",
    "ozaki2_matmul",
    "register_xla_ffi",
    "repro_dot",
    "repro_sum",
    "sum",
    "sum2",
]
