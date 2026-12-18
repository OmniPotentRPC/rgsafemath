"""Tests for drop-in row-batched JAX XLA FFI reductions (jit, nested vmap, grad, strict modes)."""

from __future__ import annotations

import math
import os
import pathlib

import numpy as np
import pytest

jax = pytest.importorskip("jax")
jnp = pytest.importorskip("jax.numpy")
from rgsafemath import jax_ops


def _ensure_registered() -> None:
    lib_path = os.environ.get("RGSAFEMATH_JAX_FFI_LIB")
    if not lib_path or not pathlib.Path(lib_path).is_file():
        pytest.skip("RGSAFEMATH_JAX_FFI_LIB not built/set")
    jax_ops.register_xla_ffi(lib_path, platform="cpu")


def test_native_mode_works_without_ffi() -> None:
    x = jnp.array([[1.0, 2.0], [3.0, 4.0]])
    y = jax_ops.repro_sum(x, axis=-1, mode="native")
    np.testing.assert_allclose(np.asarray(y), np.array([3.0, 7.0]))


def test_repro_rejects_f32_without_silent_downgrade() -> None:
    _ensure_registered()
    x32 = jnp.array([1.0, 2.0, 3.0], dtype=jnp.float32)
    with pytest.raises(TypeError, match="float64"):
        jax_ops.repro_sum(x32, mode="repro")


def test_axis_keepdims_jit_nested_vmap_and_grad() -> None:
    jax.config.update("jax_enable_x64", True)
    _ensure_registered()

    rng = np.random.default_rng(1234)
    arr = rng.normal(size=(3, 4, 8)).astype(np.float64)
    arr[:, :, 0] = 1.0e16
    arr[:, :, 1] = 1.0
    arr[:, :, 2] = -1.0e16
    arr[:, :, 3] = 2.0
    x = jnp.asarray(arr)

    # Full reduction, single axis, tuple axes, negative axes, keepdims
    for axis in (None, 0, -1, (0, 2), (2, 0)):
        for keepdims in (False, True):
            got = np.asarray(jax.jit(lambda z: jax_ops.repro_sum(z, axis=axis, keepdims=keepdims))(x))
            axes = tuple(range(arr.ndim)) if axis is None else (
                (axis % arr.ndim,) if isinstance(axis, int) else tuple(a % arr.ndim for a in axis)
            )
            keep = tuple(i for i in range(arr.ndim) if i not in axes)
            reshaped = np.transpose(arr, keep + axes).reshape(
                tuple(arr.shape[i] for i in keep) + (-1,)
            )
            ref = np.apply_along_axis(math.fsum, -1, reshaped)
            if keepdims:
                ref = np.expand_dims(ref, axis=axes)
            np.testing.assert_array_equal(got.view(np.uint64), ref.view(np.uint64))

    # Nested vmap + jit
    fn = jax.jit(jax.vmap(jax.vmap(lambda row: jax_ops.repro_sum(row))))
    got_vmap = np.asarray(fn(x))
    ref_vmap = np.array([[math.fsum(r) for r in mat] for mat in arr], dtype=np.float64)
    np.testing.assert_array_equal(got_vmap.view(np.uint64), ref_vmap.view(np.uint64))

    # Reverse-mode grad through jit
    g = jax.jit(jax.grad(lambda z: jax_ops.repro_sum(z * z)))(x)
    np.testing.assert_allclose(np.asarray(g), 2.0 * arr, rtol=1e-14)

    # Zero-size reduction
    empty = jnp.zeros((2, 0, 3), dtype=jnp.float64)
    z_out = jax.jit(lambda z: jax_ops.repro_sum(z, axis=1))(empty)
    assert z_out.shape == (2, 3)
    np.testing.assert_array_equal(np.asarray(z_out), np.zeros((2, 3)))

    # Row-batched full-exponent repro_dot (underflow recovery)
    tiny_a = jnp.full((2, 2), float.fromhex("0x1.0p-1022"), dtype=jnp.float64)
    tiny_b = jnp.full((2, 2), float.fromhex("0x1.0p-53"), dtype=jnp.float64)
    dot_out = np.asarray(jax.jit(jax_ops.repro_dot)(tiny_a, tiny_b))
    expected_tiny = np.nextafter(0.0, 1.0)
    np.testing.assert_array_equal(
        dot_out.view(np.uint64), np.full((2,), expected_tiny, dtype=np.float64).view(np.uint64)
    )


def test_repro_dot_modes_keepdims_and_aliases() -> None:
    jax.config.update("jax_enable_x64", True)
    x = jnp.array([[1.0e16, 1.0, -1.0e16], [2.0, 3.0, 4.0]], dtype=jnp.float64)
    y = jnp.array([[1.0, 1.0, 1.0], [1.0, 1.0, 1.0]], dtype=jnp.float64)
    native = jax_ops.repro_dot(x, y, axis=-1, keepdims=True, mode="native")
    assert native.shape == (2, 1)
    np.testing.assert_array_equal(np.asarray(native), np.asarray(jax_ops.dot(x, y, keepdims=True, mode="native")))
    aliased = jax_ops.sum(x, axis=-1, mode="native")
    np.testing.assert_array_equal(np.asarray(aliased), np.asarray(jnp.sum(x, axis=-1)))
    a = jnp.ones((2, 2), dtype=jnp.float64)
    np.testing.assert_array_equal(
        np.asarray(jax_ops.matmul(a, a, mode="native")), np.array([[2.0, 2.0], [2.0, 2.0]])
    )
    with pytest.raises(ValueError, match="mode"):
        jax_ops.repro_dot(x, y, mode="nope")  # type: ignore[arg-type]

    _ensure_registered()
    np.testing.assert_array_equal(
        np.asarray(jax_ops.sum(x, axis=-1, mode="repro")), np.array([1.0, 9.0])
    )
    if "rgsafemath_xla_dot2_rows_f64" not in jax_ops._REGISTERED_TARGETS.get("cpu", set()):
        pytest.skip("FFI build has no dot2 row handler")
    exact = np.asarray(jax.jit(lambda u, v: jax_ops.repro_dot(u, v, mode="repro"))(x, y))
    accurate = np.asarray(jax.jit(lambda u, v: jax_ops.repro_dot(u, v, mode="accurate"))(x, y))
    np.testing.assert_array_equal(exact, np.array([1.0, 9.0]))
    np.testing.assert_array_equal(accurate, np.array([1.0, 9.0]))
    kept = jax_ops.repro_dot(x, y, axis=0, keepdims=True, mode="repro")
    assert kept.shape == (1, 3)


def test_log_sum_exp_and_ozaki_nested_vmap_and_empty() -> None:
    jax.config.update("jax_enable_x64", True)
    _ensure_registered()
    targets = jax_ops._REGISTERED_TARGETS.get("cpu", set())
    if "rgsafemath_xla_log_sum_exp_rows_f64" not in targets:
        pytest.skip("FFI build has no batched log_sum_exp handler")
    if "rgsafemath_xla_ozaki2_matmul_batched_f64" not in targets:
        pytest.skip("FFI build has no batched ozaki2 handler")
    import rgsafemath

    rng = np.random.default_rng(7)
    arr = rng.normal(size=(2, 3, 5)).astype(np.float64)
    arr[:, :, 0] = 1000.0
    x = jnp.asarray(arr)
    got = np.asarray(jax.jit(jax.vmap(jax.vmap(jax_ops.log_sum_exp)))(x))
    ref = np.array(
        [[rgsafemath.log_sum_exp_certified(row) for row in mat] for mat in arr],
        dtype=np.float64,
    )
    np.testing.assert_allclose(got, ref, rtol=0.0, atol=0.0)

    empty = jnp.zeros((0,), dtype=jnp.float64)
    assert np.isneginf(float(jax_ops.log_sum_exp(empty)))
    zero_rows = jnp.zeros((2, 0), dtype=jnp.float64)
    lse_rows = np.asarray(jax.vmap(jax_ops.log_sum_exp)(zero_rows))
    assert lse_rows.shape == (2,)
    assert np.all(np.isneginf(lse_rows))

    dot_empty = np.asarray(jax_ops.repro_dot(empty, empty, mode="repro"))
    assert dot_empty.shape == ()
    assert float(dot_empty) == 0.0
    dot_rows = np.asarray(jax_ops.repro_dot(zero_rows, zero_rows, axis=-1, mode="repro"))
    assert dot_rows.shape == (2,)
    np.testing.assert_array_equal(dot_rows, np.zeros(2))

    a = jnp.ones((2, 3, 2, 2), dtype=jnp.float64)
    b = jnp.ones((2, 3, 2, 2), dtype=jnp.float64)
    prod = np.asarray(jax.jit(jax.vmap(jax.vmap(jax_ops.ozaki2_matmul)))(a, b))
    assert prod.shape == (2, 3, 2, 2)
    np.testing.assert_array_equal(prod, np.full((2, 3, 2, 2), 2.0))
    empty_mm = jax_ops.ozaki2_matmul(
        jnp.zeros((0, 2), dtype=jnp.float64), jnp.zeros((2, 0), dtype=jnp.float64)
    )
    assert empty_mm.shape == (0, 0)


def test_cuda_xla_ffi_optional() -> None:
    with pytest.raises(FileNotFoundError):
        jax_ops.register_xla_ffi(
            "/nonexistent/librgsafemath_jax_cuda_ffi.so", platform="cuda"
        )
    cpu_lib = os.environ.get("RGSAFEMATH_JAX_FFI_LIB")
    if cpu_lib and pathlib.Path(cpu_lib).is_file():
        with pytest.raises(RuntimeError, match="rgsafemath_jax_cuda_ffi_register"):
            jax_ops.register_xla_ffi(cpu_lib, platform="cuda")
    lib = os.environ.get("RGSAFEMATH_JAX_CUDA_FFI_LIB")
    if not lib or not pathlib.Path(lib).is_file():
        return
    gpus = [d for d in jax.devices() if d.platform == "cuda"]
    if not gpus:
        pytest.skip("JAX CUDA device not available")
    jax.config.update("jax_enable_x64", True)
    jax_ops.register_xla_ffi(lib, platform="cuda")
    host = np.array([1.0e16, 1.0, -1.0e16, 2.0], dtype=np.float64)
    x = jax.device_put(jnp.asarray(host), gpus[0])
    got = jax.jit(lambda z: jax_ops.repro_sum(z, mode="repro"))(x)
    assert next(iter(got.devices())).platform == "cuda"
    np.testing.assert_array_equal(np.asarray(got), np.array(3.0))
    y = jax.device_put(jnp.ones(4, dtype=jnp.float64), gpus[0])
    dot = jax_ops.repro_dot(x, y, mode="repro")
    assert next(iter(dot.devices())).platform == "cuda"
    np.testing.assert_array_equal(np.asarray(dot), np.array(3.0))
