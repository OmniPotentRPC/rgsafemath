"""Tests for drop-in row-batched JAX XLA FFI reductions (jit, nested vmap, grad, strict modes)."""

from __future__ import annotations

import math
import os
import pathlib
import warnings
from fractions import Fraction

import numpy as np
import pytest

jax = pytest.importorskip("jax")
jnp = pytest.importorskip("jax.numpy")
jax_ops = pytest.importorskip("rgsafemath.jax_ops")


def _pin_cpu_default() -> None:
    """Keep host FFI tests on CPU when a CUDA device is also visible.

    ``jax.devices()`` lists only the default backend, which is CUDA when the
    plugin is installed. Ask for the CPU platform explicitly.
    """
    cpus = list(jax.devices("cpu"))
    if cpus:
        jax.config.update("jax_default_device", cpus[0])


_pin_cpu_default()
jax.config.update("jax_enable_x64", True)


def _ensure_registered() -> None:
    _pin_cpu_default()
    lib_path = os.environ.get("RGSAFEMATH_JAX_FFI_LIB")
    if not lib_path or not pathlib.Path(lib_path).is_file():
        pytest.skip("RGSAFEMATH_JAX_FFI_LIB not built/set")
    jax_ops.register_xla_ffi(lib_path, platform="cpu")


def _bits_equal(got, ref) -> None:
    got_a = np.asarray(got, dtype=np.float64)
    ref_a = np.asarray(ref, dtype=np.float64)
    assert got_a.shape == ref_a.shape
    np.testing.assert_array_equal(got_a.view(np.uint64), ref_a.view(np.uint64))


def _fsum_reduce(arr: np.ndarray, axis, keepdims: bool) -> np.ndarray:
    axes = (
        tuple(range(arr.ndim))
        if axis is None
        else ((axis % arr.ndim,) if isinstance(axis, int) else tuple(a % arr.ndim for a in axis))
    )
    keep = tuple(i for i in range(arr.ndim) if i not in axes)
    reshaped = np.transpose(arr, keep + axes).reshape(tuple(arr.shape[i] for i in keep) + (-1,))
    ref = np.apply_along_axis(math.fsum, -1, reshaped)
    if keepdims:
        ref = np.expand_dims(ref, axis=axes)
    return np.asarray(ref, dtype=np.float64)


def _assert_cuda(arr) -> None:
    """The value lives on the CUDA device JAX enumerated, with no host copy.

    JAX 0.12 labels that device's platform ``gpu`` and still lists it from
    ``jax.devices("cuda")``. Older JAX uses the platform string ``cuda``.
    """
    cuda = set(jax.devices("cuda"))
    got = set(arr.devices())
    assert got and got <= cuda, (got, cuda)


def test_native_mode_works_without_ffi() -> None:
    x = jnp.array([[1.0, 2.0], [3.0, 4.0]])
    y = jax_ops.repro_sum(x, axis=-1, mode="native")
    np.testing.assert_allclose(np.asarray(y), np.array([3.0, 7.0]))


def test_native_scalar_dot_accepts_the_shared_axes() -> None:
    """A 0-d native dot returns the product for every axis the shared rule accepts."""
    jax.config.update("jax_enable_x64", True)
    left = jnp.asarray(np.float64(3.0))
    right = jnp.asarray(np.float64(4.0))
    assert left.ndim == 0
    product = np.float64(12.0)

    def check(got: jax.Array, label: str) -> None:
        assert got.shape == (), (label, got.shape)
        assert float(got) == float(product)
        bits = int(np.asarray(got, dtype=np.float64).view(np.uint64))
        assert bits == int(product.view(np.uint64)), (label, hex(bits))

    check(jax_ops.repro_dot(left, right, mode="native"), "default")
    for axis in (None, (), -1, 0):
        for keepdims in (False, True):
            check(
                jax_ops.repro_dot(left, right, axis=axis, keepdims=keepdims, mode="native"),
                f"axis={axis!r} keepdims={keepdims}",
            )
    with pytest.raises(ValueError, match=r"axis 1 is out of bounds") as raised:
        jax_ops.repro_dot(left, right, axis=1, mode="native")
    assert any(frame.name == "check_scalar_dot_axis" for frame in raised.traceback)
    with pytest.raises(ValueError, match="exactly one axis") as many:
        jax_ops.repro_dot(left, right, axis=(0, 1), mode="native")
    assert any(frame.name == "check_scalar_dot_axis" for frame in many.traceback)
    grid = jnp.asarray([[1.0, 2.0], [3.0, 4.0]])
    ones = jnp.ones((2, 2))
    by_column = np.asarray(jax_ops.repro_dot(grid, ones, axis=0, mode="native"))
    by_row = np.asarray(jax_ops.repro_dot(grid, ones, axis=-1, mode="native"))
    np.testing.assert_array_equal(by_column, np.array([4.0, 6.0]))
    np.testing.assert_array_equal(by_row, np.array([3.0, 7.0]))


class _IndexOnce:
    """Index-like axis. ``__index__`` is not safe to call twice, and ``__eq__`` must not run."""

    def __init__(self, value: int) -> None:
        self.value = value
        self.reads = 0

    def __index__(self) -> int:
        self.reads += 1
        if self.reads != 1:
            raise RuntimeError("axis was read more than once")
        return self.value

    def __eq__(self, other: object) -> bool:
        raise AssertionError("axis compared with ==")


def test_scalar_dot_reads_an_index_like_axis_once() -> None:
    """Host 0-d dots read the original axis with operator.index one time."""
    jax.config.update("jax_enable_x64", True)
    left = jnp.asarray(np.float64(3.0))
    right = jnp.asarray(np.float64(4.0))
    product_bits = int(np.float64(12.0).view(np.uint64))
    axis = _IndexOnce(-1)
    got = jax_ops.repro_dot(left, right, axis=axis, keepdims=True, mode="native")
    assert axis.reads == 1
    assert got.shape == ()
    assert int(np.asarray(got, dtype=np.float64).view(np.uint64)) == product_bits
    bad = _IndexOnce(1)
    with pytest.raises(ValueError, match="out of bounds") as raised:
        jax_ops.repro_dot(left, right, axis=bad, mode="native")
    assert bad.reads == 1
    assert any(frame.name == "check_scalar_dot_axis" for frame in raised.traceback)
    for mode in ("repro", "accurate"):
        once = _IndexOnce(0)
        try:
            got = jax_ops.repro_dot(left, right, axis=once, mode=mode)
        except RuntimeError as exc:
            assert "registered" in str(exc)
        else:
            assert int(np.asarray(got, dtype=np.float64).view(np.uint64)) == product_bits
        assert once.reads == 1


def test_empty_tuple_on_a_scalar_skips_the_kernel() -> None:
    """Host 0-d reductions with an empty tuple return the value."""
    jax.config.update("jax_enable_x64", True)
    payload_bits = 0x7FF8000000000001
    canonical = 0x7FF8000000000000
    payload = jnp.asarray(np.array(np.uint64(payload_bits).view(np.float64)))
    assert payload.ndim == 0

    def bits_of(got: jax.Array) -> int:
        return int(np.asarray(got, dtype=np.float64).view(np.uint64))

    for fn in (
        lambda axis: jax_ops.repro_sum(payload, axis=axis, mode="repro"),
        lambda axis: jax_ops.sum2(payload, axis=axis, mode="accurate"),
        lambda axis: jax_ops.repro_sum(payload, axis=axis, mode="native"),
    ):
        got = fn(())
        assert got.shape == ()
        assert bits_of(got) == payload_bits
    vector = jnp.asarray(np.array([np.float64(np.uint64(payload_bits).view(np.float64)), 1.0]))
    kept = jax_ops.repro_sum(vector, axis=(), mode="repro")
    assert kept.shape == (2,)
    assert int(np.asarray(kept, dtype=np.float64).view(np.uint64)[0]) == payload_bits
    narrow = jnp.asarray(np.float32(1.0))
    with pytest.raises(TypeError, match="float64"):
        jax_ops.repro_sum(narrow, axis=(), mode="repro")
    try:
        got = jax_ops.repro_sum(payload, axis=None, mode="repro")
    except RuntimeError as exc:
        assert "registered" in str(exc)
    else:
        assert bits_of(got) == canonical


def _traceback_names(exc: BaseException) -> list[str]:
    names: list[str] = []
    frame = exc.__traceback__
    while frame is not None:
        names.append(frame.tb_frame.f_code.co_name)
        frame = frame.tb_next
    return names


def test_scalar_dot_accepts_index_like_axes() -> None:
    """A 0-d dot accepts an index-like axis that operator.index can convert."""
    jax.config.update("jax_enable_x64", True)
    left = jnp.asarray(np.float64(3.0))
    right = jnp.asarray(np.float64(4.0))
    product_bits = int(np.float64(12.0).view(np.uint64))
    accepted = (
        np.int64(-1),
        np.int64(0),
        np.asarray(-1, dtype=np.int64),
        np.asarray(0, dtype=np.int64),
        jnp.int64(-1),
        jnp.int64(0),
        jnp.asarray(-1),
        jnp.asarray(0),
    )

    def bits_of(got: jax.Array) -> int:
        return int(np.asarray(got, dtype=np.float64).view(np.uint64))

    for axis in accepted:
        for mode in ("native", "repro", "accurate"):
            for keepdims in (False, True):
                try:
                    got = jax_ops.repro_dot(
                        left,
                        right,
                        axis=axis,
                        keepdims=keepdims,
                        mode=mode,
                    )
                except RuntimeError as exc:
                    assert mode != "native"
                    assert "registered" in str(exc)
                    names = _traceback_names(exc)
                    assert "_require_registered_f64" in names
                    assert "check_scalar_dot_axis" not in names
                    continue
                assert got.shape == ()
                assert bits_of(got) == product_bits

    for mode in ("native", "repro", "accurate"):
        with pytest.raises(ValueError, match=r"axis 1 is out of bounds") as raised:
            jax_ops.repro_dot(left, right, axis=np.int64(1), mode=mode)
        assert any(frame.name == "check_scalar_dot_axis" for frame in raised.traceback)

    grid = jnp.asarray([[1.0, 2.0], [3.0, 4.0]])
    ones = jnp.ones((2, 2))
    forwarded = np.asarray(jax_ops.repro_dot(grid, ones, axis=np.int64(-1), mode="native"))
    np.testing.assert_array_equal(forwarded, np.array([3.0, 7.0]))


def test_repro_rejects_f32_without_silent_downgrade() -> None:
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

            def reduce(z, axis=axis, keepdims=keepdims):
                return jax_ops.repro_sum(z, axis=axis, keepdims=keepdims)

            got = np.asarray(jax.jit(reduce)(x))
            axes = (
                tuple(range(arr.ndim))
                if axis is None
                else (
                    (axis % arr.ndim,)
                    if isinstance(axis, int)
                    else tuple(a % arr.ndim for a in axis)
                )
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


def test_subnormal_numbers_count_on_the_cpu() -> None:
    """XLA takes subnormal numbers for zeros on the threads of the CPU. Exact sums do not."""
    _ensure_registered()
    tiny = math.ldexp(1.0, -1074)
    x = np.array(
        [
            [tiny, 3 * tiny, -5 * tiny, 0.0],
            [math.ldexp(1.5, -1030), -math.ldexp(1.25, -1040), tiny, math.ldexp(1.0, -1022)],
            [math.ldexp(1.0, -600), math.ldexp(1.0, -1025), math.ldexp(-1.0, -1023), 7 * tiny],
        ]
    )
    y = np.array([[math.ldexp(1.0, e) for e in (0, 400, 410, 395)]] * 3)

    def exact(terms) -> float:
        return float(sum(terms, Fraction(0)))

    sums = np.asarray(jax.jit(jax_ops.repro_sum, static_argnames="axis")(x, axis=-1))
    _bits_equal(sums, [exact(map(Fraction, row)) for row in x])
    dots = np.asarray(jax.jit(jax_ops.repro_dot)(x, y))
    products = (
        (Fraction(a) * Fraction(b) for a, b in zip(*rows, strict=True))
        for rows in zip(x, y, strict=True)
    )
    _bits_equal(dots, [exact(row) for row in products])


def test_repro_dot_modes_keepdims_and_aliases() -> None:
    jax.config.update("jax_enable_x64", True)
    x = jnp.array([[1.0e16, 1.0, -1.0e16], [2.0, 3.0, 4.0]], dtype=jnp.float64)
    y = jnp.array([[1.0, 1.0, 1.0], [1.0, 1.0, 1.0]], dtype=jnp.float64)
    native = jax_ops.repro_dot(x, y, axis=-1, keepdims=True, mode="native")
    assert native.shape == (2, 1)
    np.testing.assert_array_equal(
        np.asarray(native),
        np.asarray(jax_ops.dot(x, y, keepdims=True, mode="native")),
    )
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


@pytest.mark.parametrize(
    ("x", "want"),
    [
        (0.0, -1.1283791670955125739),
        (3.0, -0.054372260007172871380),
        (9.75, -0.0058436614816109767572),
        (10.0, -0.0055593122190608567458),
        (1000.0, -5.6418873726549666885e-7),
        (9999.0, -5.6430242992618085963e-9),
    ],
)
def test_erfcx_gradient_survives_cancellation(x: float, want: float) -> None:
    _ensure_registered()
    got = float(jax.jit(jax.grad(jax_ops.erfcx))(jnp.float64(x)))
    assert got == pytest.approx(want, rel=4e-16, abs=0.0)


def test_erfcx_gradient_warns_once_with_a_library_from_0_13_0(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import rgsafemath

    _ensure_registered()
    certified = "rgsafemath_xla_erfcx_deriv_certified_f64"
    monkeypatch.setitem(
        jax_ops._REGISTERED_TARGETS, "cpu", jax_ops._REGISTERED_TARGETS["cpu"] - {certified}
    )
    jax_ops._warn_old_erfcx_deriv.cache_clear()
    x = np.array([0.0, 3.0, 9.75, 1000.0])
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        got = jax.jit(jax.vmap(jax.grad(jax_ops.erfcx)))(jnp.asarray(x))
        jax.grad(jax_ops.erfcx)(jnp.float64(2.0))
    y = rgsafemath.erfcx_certified_slice(x)
    _bits_equal(got, rgsafemath.erfcx_deriv_slice(x, y))
    assert [certified in str(w.message) for w in caught] == [True]


def test_erfcx_gradient_does_not_warn_with_the_current_library() -> None:
    _ensure_registered()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        jax.grad(jax_ops.erfcx)(jnp.float64(3.0))


def test_cuda_xla_ffi_optional() -> None:
    import rgsafemath

    with pytest.raises(FileNotFoundError):
        jax_ops.register_xla_ffi("/nonexistent/librgsafemath_jax_cuda_ffi.so", platform="cuda")
    cpu_lib = os.environ.get("RGSAFEMATH_JAX_FFI_LIB")
    if cpu_lib and pathlib.Path(cpu_lib).is_file():
        with pytest.raises(RuntimeError, match="rgsafemath_jax_cuda_ffi_register"):
            jax_ops.register_xla_ffi(cpu_lib, platform="cuda")
    lib = os.environ.get("RGSAFEMATH_JAX_CUDA_FFI_LIB")
    if not lib or not pathlib.Path(lib).is_file():
        pytest.skip("RGSAFEMATH_JAX_CUDA_FFI_LIB is not a readable CUDA FFI library")
    gpus = list(jax.devices("cuda"))
    if not gpus:
        pytest.skip("JAX CUDA device not available")
    jax.config.update("jax_enable_x64", True)
    jax_ops.register_xla_ffi(lib, platform="cuda")
    gpu = gpus[0]
    # Import pins the default device to CPU so host FFI tests stay off the GPU.
    # This test has to put the default back on the CUDA device, or jit moves
    # the inputs to the host before the custom call.
    cpu_default = jax.devices("cpu")[0]
    jax.config.update("jax_default_device", gpu)
    try:
        _cuda_xla_ffi_live(rgsafemath, gpu)
    finally:
        jax.config.update("jax_default_device", cpu_default)


def _cuda_xla_ffi_live(rgsafemath, gpu) -> None:
    # 1e16 + 1 - 1e16 + 2 == 3, order-independent across rows.
    row = np.array([1.0e16, 1.0, -1.0e16, 2.0], dtype=np.float64)
    host = np.stack([row, row[::-1], np.roll(row, 1)])
    cpu_exact = np.float64(rgsafemath.exact_sum(row))
    cpu_repro = np.float64(rgsafemath.repro_sum(row))
    assert cpu_exact == np.float64(3.0)
    _bits_equal(cpu_repro, cpu_exact)

    def _on_gpu(array: np.ndarray):
        return jax.device_put(jnp.asarray(array, dtype=jnp.float64), gpu)

    x = _on_gpu(host)
    _assert_cuda(x)

    for axis in (None, -1, 0):
        for keepdims in (False, True):
            got = jax.jit(
                lambda z, ax=axis, kd=keepdims: jax_ops.repro_sum(
                    z, axis=ax, keepdims=kd, mode="repro"
                )
            )(x)
            _assert_cuda(got)
            ref = _fsum_reduce(host, axis, keepdims)
            _bits_equal(got, ref)
            if axis in (-1, None) and not keepdims:
                if axis == -1:
                    _bits_equal(got, np.full((host.shape[0],), 3.0, dtype=np.float64))
                else:
                    _bits_equal(got, np.float64(math.fsum(host.reshape(-1))))

    # Per-row identity with the CPU exact and reproducible sums.
    row_gpu = jax.jit(lambda z: jax_ops.repro_sum(z, axis=-1, mode="repro"))(x)
    _assert_cuda(row_gpu)
    for i, gpu_row in enumerate(np.asarray(row_gpu)):
        _bits_equal(gpu_row, np.float64(rgsafemath.exact_sum(host[i])))
        _bits_equal(gpu_row, np.float64(rgsafemath.repro_sum(host[i])))

    flat = _on_gpu(row)
    flat_sum = jax.jit(lambda z: jax_ops.repro_sum(z, axis=None, mode="repro"))(flat)
    _assert_cuda(flat_sum)
    _bits_equal(flat_sum, cpu_exact)
    _bits_equal(flat_sum, cpu_repro)
    _bits_equal(flat_sum, np.float64(math.fsum(row)))

    accurate = jax.jit(lambda z: jax_ops.sum2(z, axis=None, mode="accurate"))(flat)
    _assert_cuda(accurate)
    _bits_equal(accurate, np.float64(rgsafemath.sum2(row)))
    _bits_equal(accurate, np.float64(3.0))

    ones = _on_gpu(np.ones_like(row))
    for mode in ("repro", "accurate"):
        dot = jax.jit(lambda u, v, m=mode: jax_ops.repro_dot(u, v, mode=m))(flat, ones)
        _assert_cuda(dot)
        if mode == "repro":
            _bits_equal(dot, np.float64(rgsafemath.repro_dot(row, np.ones_like(row))))
            _bits_equal(dot, np.float64(3.0))
        else:
            _bits_equal(dot, np.float64(rgsafemath.dot2(row, np.ones_like(row))))
            _bits_equal(dot, np.float64(3.0))

    # Full-exponent underflow: 2^-1022 * 2^-53 twice is the smallest subnormal.
    tiny_h = np.array(
        [float.fromhex("0x1.0p-1022"), float.fromhex("0x1.0p-1022")], dtype=np.float64
    )
    scale_h = np.array([float.fromhex("0x1.0p-53"), float.fromhex("0x1.0p-53")], dtype=np.float64)
    tiny = _on_gpu(tiny_h)
    scale = _on_gpu(scale_h)
    subnorm = np.float64(np.nextafter(0.0, 1.0))
    repro_tiny = jax.jit(lambda u, v: jax_ops.repro_dot(u, v, mode="repro"))(tiny, scale)
    _assert_cuda(repro_tiny)
    _bits_equal(repro_tiny, subnorm)
    _bits_equal(repro_tiny, np.float64(rgsafemath.repro_dot(tiny_h, scale_h)))
    _bits_equal(repro_tiny, np.float64(rgsafemath.exact_dot(tiny_h, scale_h)))
    acc_tiny = jax.jit(lambda u, v: jax_ops.repro_dot(u, v, mode="accurate"))(tiny, scale)
    _assert_cuda(acc_tiny)
    _bits_equal(acc_tiny, np.float64(rgsafemath.dot2(tiny_h, scale_h)))

    # Nested vmap stays on the device. Each length-4 row sums to 3.
    cube = np.stack([host, np.roll(host, 1, axis=0)])
    cube_g = _on_gpu(cube)
    nested = jax.jit(jax.vmap(jax.vmap(lambda row: jax_ops.repro_sum(row, mode="repro"))))
    nested_out = nested(cube_g)
    _assert_cuda(nested_out)
    _bits_equal(nested_out, np.full(cube.shape[:-1], 3.0, dtype=np.float64))
    nested_acc = jax.jit(jax.vmap(jax.vmap(lambda row: jax_ops.sum2(row, mode="accurate"))))
    nested_acc_out = nested_acc(cube_g)
    _assert_cuda(nested_acc_out)
    _bits_equal(nested_acc_out, np.full(cube.shape[:-1], 3.0, dtype=np.float64))

    # Reverse-mode grad of sum(z * z) is 2 z, still on CUDA.
    grad_repro = jax.jit(jax.grad(lambda z: jax_ops.repro_sum(z * z, mode="repro")))(flat)
    _assert_cuda(grad_repro)
    _bits_equal(grad_repro, 2.0 * row)
    grad_acc = jax.jit(jax.grad(lambda z: jax_ops.sum2(z * z, mode="accurate")))(flat)
    _assert_cuda(grad_acc)
    _bits_equal(grad_acc, 2.0 * row)
    grad_dot = jax.jit(jax.grad(lambda z: jax_ops.repro_dot(z, ones, mode="repro")))(flat)
    _assert_cuda(grad_dot)
    _bits_equal(grad_dot, np.ones_like(row))
    grad_dot_acc = jax.jit(jax.grad(lambda z: jax_ops.repro_dot(z, ones, mode="accurate")))(flat)
    _assert_cuda(grad_dot_acc)
    _bits_equal(grad_dot_acc, np.ones_like(row))
