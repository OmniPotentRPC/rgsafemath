"""First-class JAX XLA FFI (`jax.ffi`) integration for rgsafemath with custom_jvp
and custom_vjp rules supporting `jax.jit`, `jax.grad`, `jax.value_and_grad`,
and `jax.vmap` with zero Python callback overhead inside compiled XLA graphs.
"""

from __future__ import annotations

import ctypes
import os
import pathlib
import jax
import jax.numpy as jnp

_REGISTERED = False


def register_xla_ffi(lib_path: str | os.PathLike | None = None) -> str:
    """Load `librgsafemath_jax_ffi.so` and register all XLA FFI CPU targets."""
    global _REGISTERED
    if lib_path is None:
        lib_path = os.environ.get("RGSAFEMATH_JAX_FFI_LIB")
    if lib_path is None:
        raise FileNotFoundError(
            "Provide lib_path or set RGSAFEMATH_JAX_FFI_LIB to librgsafemath_jax_ffi.so"
        )
    lib_path = str(pathlib.Path(lib_path).resolve())
    lib = ctypes.cdll.LoadLibrary(lib_path)

    targets = [
        "rgsafemath_xla_repro_sum_f64",
        "rgsafemath_xla_sum2_f64",
        "rgsafemath_xla_erfcx_f64",
        "rgsafemath_xla_erfcx_deriv_f64",
        "rgsafemath_xla_lambert_w0_f64",
        "rgsafemath_xla_log_sum_exp_f64",
        "rgsafemath_xla_ozaki2_matmul_f64",
    ]
    for name in targets:
        fn = getattr(lib, name)
        jax.ffi.register_ffi_target(name, jax.ffi.pycapsule(fn), platform="cpu")
    _REGISTERED = True
    return lib_path


def _call_scalar_reduction(target: str, x: jax.Array) -> jax.Array:
    x64 = jnp.asarray(x, dtype=jnp.float64)
    out_type = jax.ShapeDtypeStruct((), jnp.float64)
    return jax.ffi.ffi_call(target, out_type)(x64)


# ---------------------------------------------------------------------------
# 1. repro_sum (bit-exact permutation-invariant XLA FFI reduction + VJP)
# ---------------------------------------------------------------------------
@jax.custom_vjp
def repro_sum(x: jax.Array) -> jax.Array:
    return _call_scalar_reduction("rgsafemath_xla_repro_sum_f64", x)


def _repro_sum_fwd(x: jax.Array):
    return repro_sum(x), x


def _repro_sum_bwd(x: jax.Array, g: jax.Array):
    return (jnp.broadcast_to(jnp.asarray(g, dtype=x.dtype), x.shape),)


repro_sum.defvjp(_repro_sum_fwd, _repro_sum_bwd)


# ---------------------------------------------------------------------------
# 2. sum2 (AVX-512F 106-bit XLA FFI reduction + VJP)
# ---------------------------------------------------------------------------
@jax.custom_vjp
def sum2(x: jax.Array) -> jax.Array:
    return _call_scalar_reduction("rgsafemath_xla_sum2_f64", x)


def _sum2_fwd(x: jax.Array):
    return sum2(x), x


sum2.defvjp(_sum2_fwd, _repro_sum_bwd)


# ---------------------------------------------------------------------------
# 3. erfcx (single-branch Mobius (11,11) XLA FFI + EFT/asymptotic JVP/VJP)
# ---------------------------------------------------------------------------
@jax.custom_jvp
def erfcx(x: jax.Array) -> jax.Array:
    x64 = jnp.asarray(x, dtype=jnp.float64)
    out_type = jax.ShapeDtypeStruct(x64.shape, jnp.float64)
    return jax.ffi.ffi_call("rgsafemath_xla_erfcx_f64", out_type, vmap_method="broadcast_all")(x64)


@erfcx.defjvp
def _erfcx_jvp(primals, tangents):
    (x,), (dx,) = primals, tangents
    x64 = jnp.asarray(x, dtype=jnp.float64)
    y = erfcx(x64)
    out_type = jax.ShapeDtypeStruct(x64.shape, jnp.float64)
    dy_dx = jax.ffi.ffi_call(
        "rgsafemath_xla_erfcx_deriv_f64", out_type, vmap_method="broadcast_all"
    )(x64, y)
    return y, dy_dx * jnp.asarray(dx, dtype=jnp.float64)


# ---------------------------------------------------------------------------
# 4. lambert_w0 (Puiseux-EFT XLA FFI + singularity-free JVP/VJP)
# ---------------------------------------------------------------------------
@jax.custom_jvp
def lambert_w0(z: jax.Array) -> jax.Array:
    z64 = jnp.asarray(z, dtype=jnp.float64)
    out_type = jax.ShapeDtypeStruct(z64.shape, jnp.float64)
    return jax.ffi.ffi_call(
        "rgsafemath_xla_lambert_w0_f64", out_type, vmap_method="broadcast_all"
    )(z64)


@lambert_w0.defjvp
def _lambert_w0_jvp(primals, tangents):
    (z,), (dz,) = primals, tangents
    z64 = jnp.asarray(z, dtype=jnp.float64)
    w = lambert_w0(z64)
    near_zero = jnp.abs(z64) < 1.0e-8
    safe_z = jnp.where(near_zero, 1.0, z64)
    dw_dz = jnp.where(near_zero, 1.0 / (jnp.exp(w) * (1.0 + w)), w / (safe_z * (1.0 + w)))
    return w, dw_dz * jnp.asarray(dz, dtype=jnp.float64)


# ---------------------------------------------------------------------------
# 5. log_sum_exp (Blanchard-Higham-Higham XLA FFI + overflow-free softmax VJP)
# ---------------------------------------------------------------------------
@jax.custom_vjp
def log_sum_exp(x: jax.Array) -> jax.Array:
    return _call_scalar_reduction("rgsafemath_xla_log_sum_exp_f64", x)


def _lse_fwd(x: jax.Array):
    y = log_sum_exp(x)
    return y, (x, y)


def _lse_bwd(res, g):
    x, y = res
    return (g * jnp.exp(jnp.asarray(x, dtype=jnp.float64) - y),)


log_sum_exp.defvjp(_lse_fwd, _lse_bwd)


# ---------------------------------------------------------------------------
# 6. ozaki2_matmul (Ozaki Scheme II CRT GEMM inside XLA + custom_vjp)
# ---------------------------------------------------------------------------
@jax.custom_vjp
def ozaki2_matmul(a: jax.Array, b: jax.Array) -> jax.Array:
    a64 = jnp.asarray(a, dtype=jnp.float64)
    b64 = jnp.asarray(b, dtype=jnp.float64)
    out_type = jax.ShapeDtypeStruct((a64.shape[0], b64.shape[1]), jnp.float64)
    return jax.ffi.ffi_call("rgsafemath_xla_ozaki2_matmul_f64", out_type)(a64, b64)


def _ozaki_fwd(a, b):
    return ozaki2_matmul(a, b), (a, b)


def _ozaki_bwd(res, g):
    a, b = res
    return ozaki2_matmul(g, b.T), ozaki2_matmul(a.T, g)


ozaki2_matmul.defvjp(_ozaki_fwd, _ozaki_bwd)

__all__ = [
    "erfcx",
    "lambert_w0",
    "log_sum_exp",
    "ozaki2_matmul",
    "register_xla_ffi",
    "repro_sum",
    "sum2",
]
