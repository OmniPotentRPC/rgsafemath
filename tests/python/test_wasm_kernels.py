"""Numeric agreement of the WebAssembly adapter kernels with rgsafemath."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

import rgsafemath as sm
from rgsafemath import wasm_kernels as wk
from rgsafemath.webgpu import repro_sum as webgpu_repro_sum


def test_reduction_matches_the_kernel_on_every_axis():
    values = np.array([[1.0e16, 1.0, -1.0e16], [2.0, 3.0, 4.0]])
    got = wk.jax_reduce("repro", values, 1, False, "repro")
    want = np.array([sm.repro_sum(row) for row in values])
    np.testing.assert_array_equal(got.view(np.uint64), want.view(np.uint64))
    total = wk.jax_reduce("sum2", values, None, False, "accurate")
    assert float(total) == sm.sum2(values.reshape(-1))
    native = wk.jax_reduce("repro", values, 0, True, "native")
    np.testing.assert_allclose(native, np.sum(values, axis=0, keepdims=True))


def test_dot_and_complex_bilinear_sum():
    left = np.array([1.0e16, 1.0, -1.0e16])
    right = np.ones(3)
    assert float(wk.jax_dot(left, right, 0, False, "repro")) == sm.repro_dot(left, right)
    real = np.array([1.0, 2.0])
    imag = np.array([3.0, 4.0])
    data = real + 1j * imag
    got = wk.torch_reduction(data, "sum2")
    assert got.dtype == np.complex128
    assert got.real == sm.sum2(real)
    assert got.imag == sm.sum2(imag)


def test_elementwise_rounds_once_to_float32():
    values = np.array([0.0, 1.0], dtype=np.float32)
    got = wk.torch_erfcx(values)
    assert got.dtype == np.float32
    want = sm.erfcx_certified_slice(values.astype(np.float64)).astype(np.float32)
    np.testing.assert_array_equal(got.view(np.uint32), want.view(np.uint32))


def test_torch_and_jax_names_match_on_small_inputs():
    left = np.array([[1.0, 2.0], [3.0, 4.0]])
    right = np.array([[5.0, 6.0], [7.0, 8.0]])
    value, _bound = sm.ozaki2_gemm(left, right, certified=False)
    np.testing.assert_array_equal(wk.torch_ozaki2_matmul(left, right), value)
    residual = wk.torch_gemm_exact_residual(left, right, left @ right)
    np.testing.assert_array_equal(residual, sm.gemm_exact_residual(left, right, left @ right))
    grad = wk.sum2_grad(np.array(2.0), (2, 2))
    assert grad.shape == (2, 2)
    assert np.all(grad == 2.0)


def test_the_new_torch_reductions_return_the_values_of_the_kernels():
    rows = np.array([[1.0e16, 1.0, -1.0e16], [2.0, 3.0, 4.0]])
    assert float(wk.torch_mean2(rows)) == sm.mean2(rows)
    assert float(wk.torch_mean2_by(rows, 7.0)) == sm.mean2_by(rows, 7.0)
    np.testing.assert_array_equal(wk.torch_sum2_dim(rows, 1, False), sm.sum2_rows(rows))
    np.testing.assert_array_equal(wk.torch_mean2_dim(rows, 1, False), sm.mean2_rows(rows))
    np.testing.assert_array_equal(wk.torch_dot2_dim(rows, rows, 1), sm.dot2_rows(rows, rows))
    np.testing.assert_array_equal(
        wk.torch_log_sum_exp_dim(rows, 1, False), sm.log_sum_exp_rows(rows)
    )
    np.testing.assert_array_equal(wk.torch_log_softmax_dim(rows, 1), sm.log_softmax_rows(rows))
    np.testing.assert_array_equal(
        wk.torch_repro_dot_rows(rows, rows), sm.repro_dot_rows(rows, rows)
    )
    np.testing.assert_array_equal(wk.torch_broadcast_dim(rows[:1], 0, 2), rows[[0, 0]])


def test_webgpu_does_not_return_a_host_sum():
    from rgsafemath.webgpu import device_available, dot2, erfcx, erfcx_deriv, sum2

    values = np.array([1.0e16, 1.0, -1.0e16, 2.0])
    if not device_available():
        with pytest.raises(RuntimeError, match="No host result is substituted|WebGPU is absent"):
            webgpu_repro_sum(values)
        return
    got = webgpu_repro_sum(values)
    assert float(got).hex() == float(sm.repro_sum(values)).hex()
    assert float(sum2(values)).hex() == float(sm.sum2(values)).hex()
    ones = np.ones_like(values)
    assert float(dot2(values, ones)).hex() == float(sm.dot2(values, ones)).hex()
    xs = np.array([1.0], dtype=np.float64)
    assert float(erfcx(xs)[0]).hex() == float(sm.erfcx_certified(1.0)).hex()
    deriv = erfcx_deriv(xs, np.array([sm.erfcx_certified(1.0)]))
    want = sm.erfcx_deriv_slice(xs, np.array([sm.erfcx_certified(1.0)]))
    assert float(deriv[0]).hex() == float(want[0]).hex()
    long = np.ones(24)
    assert float(sum2(long)).hex() == float(sm.sum2(long)).hex()


def test_webgpu_dot2_exhaustion_is_a_status_not_a_nan():
    root = Path(__file__).resolve().parents[2]
    shader = (root / "python" / "rgsafemath" / "webgpu_f64.wgsl").read_text()
    assert "1000000u" in shader
    assert "guard >= 1001104u" in shader
    assert "200000u" not in shader
    assert "4000000u" not in shader
    tail = shader.split("pc = next;", 1)[1]
    assert "0xfff80000u" not in tail
    assert "outp[2] = 1u" in tail
    assert "if (mode == 1u && outp[2] != 0u)" in shader
    assert "outp[2] = 0u" in shader
    assert "1000000u" in shader
    assert "fn dot2_lanes(" in shader
    assert "fn f64_apply(" in shader
    assert "F64_OP_NEG" in shader
    assert "var w = Wide();" in shader
    assert "fn dot2(" in shader
    assert "fn erfcx(" in shader
    assert "fn erfcx_deriv(" in shader
    kernels = (root / "python" / "rgsafemath" / "webgpu_kernels.wgsl").read_text()
    assert "fn sum2_par_fill(" in kernels
    assert "fn sum2_par_merge(" in kernels
    assert "fn sum2_par_tail(" in kernels
    assert "workgroup_size(4)" in kernels
    assert "wid.x * 4u" in kernels
    assert "fn sum2_par_fill4(" not in kernels
    assert "workgroup_size(2)" not in kernels
    page = (root / "python" / "rgsafemath" / "webgpu.py").read_text()
    assert "one array at a time" not in page
    assert "fn repro_sum(" in kernels
    assert "fn sum2(" in kernels
    from rgsafemath.webgpu_prog import program_dot2

    short = program_dot2([1.0] * 5316, [1.0] * 5316)
    longer = program_dot2([1.0] * 5318, [1.0] * 5318)
    assert len(short) == 25774
    assert len(longer) > len(short)


def test_scalar_checks_the_axis_before_the_kernel():
    scalar = np.float64(3.0)
    partner = np.float64(4.0)
    with pytest.raises(ValueError, match="out of bounds") as reduced:
        wk.jax_reduce("sum2", scalar, 5, False, "accurate")
    assert type(reduced.value) is ValueError
    with pytest.raises(ValueError, match="out of bounds") as native_reduced:
        wk.jax_reduce("sum2", scalar, 5, False, "native")
    assert type(native_reduced.value) is ValueError
    assert float(wk.jax_reduce("sum2", scalar, None, False, "accurate")) == 3.0
    assert float(wk.jax_reduce("sum2", scalar, (), False, "native")) == 3.0
    with pytest.raises(ValueError, match="out of bounds") as dotted:
        wk.jax_dot(scalar, scalar, 5, False, "repro")
    assert type(dotted.value) is ValueError
    with pytest.raises(ValueError, match="out of bounds") as native_dotted:
        wk.jax_dot(scalar, partner, 5, False, "native")
    assert type(native_dotted.value) is ValueError
    assert float(wk.jax_dot(scalar, partner, None, False, "accurate")) == 12.0
    for mode in ("repro", "accurate", "native"):
        for axis in (-1, 0, None, ()):
            got = wk.jax_dot(scalar, partner, axis, False, mode)
            assert float(got) == 12.0
            assert got.shape == ()


def test_index_like_scalar_dot_axes():
    """A 0-d stand-in dot accepts an index-like axis in every mode."""
    scalar = np.float64(3.0)
    partner = np.float64(4.0)
    product_bits = int(np.float64(12.0).view(np.uint64))
    axes = [
        np.int64(-1),
        np.int64(0),
        np.asarray(-1, dtype=np.int64),
        np.asarray(0, dtype=np.int64),
    ]
    try:
        import jax.numpy as jnp
    except ImportError:
        jnp = None
    if jnp is not None:
        axes.extend(
            (
                jnp.int64(-1),
                jnp.int64(0),
                jnp.asarray(-1),
                jnp.asarray(0),
            )
        )
    for mode in ("repro", "accurate", "native"):
        for axis in axes:
            for keepdims in (False, True):
                got = wk.jax_dot(scalar, partner, axis, keepdims, mode)
                assert got.shape == ()
                bits = int(np.asarray(got, dtype=np.float64).view(np.uint64))
                assert bits == product_bits
        with pytest.raises(ValueError, match="out of bounds") as raised:
            wk.jax_dot(scalar, partner, np.int64(1), False, mode)
        assert any(frame.name == "check_scalar_dot_axis" for frame in raised.traceback)
    grid = np.array([[1.0, 2.0], [3.0, 4.0]])
    ones = np.ones((2, 2))
    forwarded = wk.jax_dot(grid, ones, np.int64(-1), False, "native")
    np.testing.assert_array_equal(forwarded, np.array([3.0, 7.0]))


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


def test_scalar_dot_reads_an_index_like_axis_once():
    """A 0-d dot reads the original axis with operator.index one time."""
    scalar = np.float64(3.0)
    partner = np.float64(4.0)
    product_bits = int(np.float64(12.0).view(np.uint64))
    for mode in ("repro", "accurate", "native"):
        axis = _IndexOnce(-1)
        got = wk.jax_dot(scalar, partner, axis, True, mode)
        assert axis.reads == 1
        assert got.shape == ()
        assert int(np.asarray(got, dtype=np.float64).view(np.uint64)) == product_bits
        bad = _IndexOnce(1)
        with pytest.raises(ValueError, match="out of bounds") as raised:
            wk.jax_dot(scalar, partner, bad, False, mode)
        assert bad.reads == 1
        assert any(frame.name == "check_scalar_dot_axis" for frame in raised.traceback)


def test_native_ops_use_the_array_namespace():
    """Reshape, moveaxis, and the native sum call the array's namespace."""
    from rgsafemath.axes import moveaxis, reduction_sum, reshape, scalar_dot_sum

    class Namespace:
        def __init__(self):
            self.sums = []
            self.shapes = []
            self.moves = []

        def sum(self, array, axis=None, keepdims=False, dtype=None):
            self.sums.append((axis, keepdims, dtype))
            return np.float64(12.0)

        def reshape(self, array, shape):
            self.shapes.append(shape)
            return array

        def moveaxis(self, array, source, destination):
            self.moves.append((source, destination))
            return array

    class Carrier:
        def __init__(self, namespace, ndim):
            self._namespace = namespace
            self.ndim = ndim

        def __array_namespace__(self):
            return self._namespace

    namespace = Namespace()
    scalar = Carrier(namespace, 0)
    got = scalar_dot_sum(scalar, np.int64(-1), True, dtype=np.float64)
    assert float(got) == 12.0
    assert namespace.sums == [(None, True, np.float64)]
    assert reshape(scalar, (1,)) is scalar
    assert namespace.shapes == [(1,)]
    assert moveaxis(scalar, 0, -1) is scalar
    assert namespace.moves == [(0, -1)]
    reduction_sum(Carrier(namespace, 1), np.int64(-1), False)
    assert namespace.sums[-1] == (-1, False, None)
    with pytest.raises(ValueError, match="out of bounds"):
        reduction_sum(scalar, np.int64(0), False)


def test_native_dot_rejects_unequal_shapes():
    left = np.ones((2, 3))
    right = np.array([1.0, 2.0, 3.0])
    with pytest.raises(ValueError, match="dot operands differ"):
        wk.jax_dot(left, right, -1, False, "native")


def test_unknown_reduction_mode_raises():
    values = np.array([1.0, 2.0, 3.0])
    with pytest.raises(ValueError, match="mode must be"):
        wk.jax_reduce("sum2", values, None, False, "nope")
    assert float(wk.jax_reduce("sum2", values, None, False, "repro")) == sm.repro_sum(values)
    assert float(wk.jax_reduce("repro", values, None, False, "accurate")) == sm.sum2(values)


def test_out_of_range_axis_and_duplicate_axis_raise():
    values = np.array([[1.0e16, 1.0, -1.0e16], [2.0, 3.0, 4.0]])
    with pytest.raises(ValueError, match="out of bounds"):
        wk.jax_reduce("sum2", values, 5, False, "accurate")
    with pytest.raises(ValueError, match="out of bounds"):
        wk.jax_reduce("repro", values, 5, False, "repro")
    with pytest.raises(ValueError, match="duplicate axis"):
        wk.jax_reduce("sum2", values, (0, 0), False, "accurate")
    got = wk.jax_reduce("sum2", values, -1, False, "accurate")
    want = np.array([sm.sum2(row) for row in values])
    np.testing.assert_array_equal(got.view(np.uint64), want.view(np.uint64))


def test_emscripten_dot_rejects_unequal_shapes(monkeypatch):
    monkeypatch.setattr(sys, "platform", "emscripten")
    saved = {
        name: sys.modules.pop(name)
        for name in list(sys.modules)
        if name == "torch" or name.startswith("torch.") or name.startswith("rgsafemath.torch")
    }
    try:
        import rgsafemath.torch_ops as torch_ops

        with pytest.raises(ValueError, match="identical shapes"):
            torch_ops.dot2_op(np.zeros((2, 3)), np.zeros(6))
        with pytest.raises(ValueError, match="identical shapes"):
            torch_ops.repro_dot_op(np.zeros((2, 3)), np.zeros(6))
        with pytest.raises(ValueError, match="expects 2D"):
            torch_ops.ozaki2_matmul_op(np.ones(4), np.ones((4, 2)))
        cancel = np.array([1.0e16, 1.0, -1.0e16])
        matched = np.ones(3)
        assert float(torch_ops.dot2_op(cancel, matched)) == sm.dot2(cancel, matched)
    finally:
        for name in list(sys.modules):
            if name == "torch" or name.startswith("torch.") or name.startswith("rgsafemath.torch"):
                sys.modules.pop(name, None)
        sys.modules.update(saved)


def test_emscripten_device_requests_skip_host_wgpu(monkeypatch):
    import rgsafemath.webgpu_repro as repro

    monkeypatch.setattr(sys, "platform", "emscripten")

    def host_backend():
        raise AssertionError("host wgpu backend")

    monkeypatch.setattr(repro, "_backend", host_backend)
    with pytest.raises(repro.WebGPUUnavailable):
        repro.require_device()
    with pytest.raises(repro.WebGPUUnavailable):
        repro.device_info()
    with pytest.raises(repro.WebGPUUnavailable):
        repro.to_device(np.array([1.0, 2.0]))
    count, _host, buffer, backend = repro._as_pair(np.array([1.0, 2.0, 3.0]))
    assert count == 3
    assert buffer is None
    assert isinstance(backend, repro._BrowserBackend)
    resident = repro.GpuArray(backend, object(), 3, (3,))
    with pytest.raises(RuntimeError, match="WebGPU is absent"):
        repro.repro_dot(resident, np.array([1.0, 2.0, 3.0]))


@pytest.mark.parametrize("mode", ["repro", "accurate", "native"])
def test_an_empty_axis_is_positive_zero(mode):
    empty = np.zeros((2, 0, 3))
    for kind in ("repro", "sum2"):
        scalar = wk.jax_reduce(kind, np.zeros(0), None, False, mode)
        assert scalar.shape == ()
        assert float(scalar).hex() == "0x0.0p+0"
        got = wk.jax_reduce(kind, empty, 1, False, mode)
        assert got.shape == (2, 3)
        assert got.tobytes() == bytes(48)
        assert wk.jax_reduce(kind, empty, 1, True, mode).shape == (2, 1, 3)
        assert wk.jax_reduce(kind, empty, 0, False, mode).shape == (0, 3)
    dot = wk.jax_dot(np.zeros(0), np.zeros(0), -1, False, mode)
    assert dot.shape == ()
    assert float(np.asarray(dot)).hex() == "0x0.0p+0"
    row = wk.jax_dot(np.zeros((2, 0)), np.zeros((2, 0)), -1, False, mode)
    assert row.shape == (2,)
    assert row.tobytes() == bytes(16)
    assert wk.jax_dot(empty, empty, 1, True, mode).shape == (2, 1, 3)


def test_empty_tuple_on_a_scalar_does_not_reduce(monkeypatch):
    """An empty tuple is no axis, including on a 0-d value."""
    payload_bits = 0x7FF8000000000001
    canonical = 0x7FF8000000000000
    payload = np.array(np.uint64(payload_bits).view(np.float64))
    assert payload.ndim == 0
    calls = {"n": 0}

    def kernel(_values):
        calls["n"] += 1
        return np.float64(np.uint64(canonical).view(np.float64))

    monkeypatch.setattr(sm, "repro_sum", kernel)
    monkeypatch.setattr(sm, "sum2", kernel)
    for kind, mode in (("repro", "repro"), ("sum2", "accurate")):
        calls["n"] = 0
        got = wk.jax_reduce(kind, payload, (), False, mode)
        assert calls["n"] == 0
        assert got.shape == ()
        assert int(np.asarray(got).view(np.uint64)) == payload_bits
        calls["n"] = 0
        summed = wk.jax_reduce(kind, payload, None, False, mode)
        assert calls["n"] == 1
        assert int(np.asarray(summed).view(np.uint64)) == canonical
    native = wk.jax_reduce("repro", payload, (), False, "native")
    assert int(np.asarray(native).view(np.uint64)) == payload_bits
    vector = np.array([payload, np.float64(1.0)])
    calls["n"] = 0
    kept = wk.jax_reduce("repro", vector, (), True, "repro")
    assert calls["n"] == 0
    assert kept.shape == (2,)
    assert int(kept.view(np.uint64)[0]) == payload_bits

    class _Once:
        def __init__(self, value: int) -> None:
            self.value = value
            self.reads = 0

        def __index__(self) -> int:
            self.reads += 1
            if self.reads != 1:
                raise RuntimeError("axis was read more than once")
            return self.value

        def __eq__(self, _other: object) -> bool:
            raise AssertionError("axis compared with ==")

    calls["n"] = 0
    bad = _Once(1)
    with pytest.raises(ValueError, match="out of bounds"):
        wk.jax_reduce("repro", payload, bad, False, "repro")
    assert bad.reads == 1
    assert calls["n"] == 0


def test_webgpu_takes_the_exact_sum_where_the_running_sum_overflows(monkeypatch):
    from rgsafemath import webgpu, webgpu_repro

    top = np.finfo(np.float64).max
    calls = []

    def device(op_name, arrays):
        calls.append(op_name)
        if op_name == "repro_sum":
            return [np.float64(sm.repro_sum(arrays[0]))]
        return [np.float64(running)]

    monkeypatch.setattr(webgpu, "dispatch_many", device)
    running = 3.0
    assert webgpu.sum2([1.0, 2.0]) == 3.0
    assert calls == ["sum2"]
    running = np.inf
    assert webgpu.sum2([top, top, -top]) == top
    assert webgpu.sum2([top, top]) == np.inf
    running = np.nan
    assert np.isnan(webgpu.sum2([np.inf, -np.inf]))

    monkeypatch.setattr(webgpu_repro, "repro_dot", lambda x, y: np.float64(sm.repro_dot(x, y)))
    assert webgpu.dot2([top, top, -top], [1.0, 1.0, 1.0]) == top

    def wide(x, y):
        raise webgpu_repro.WideAccumulatorRequired("wide")

    monkeypatch.setattr(webgpu_repro, "repro_dot", wide)
    running = np.inf
    assert webgpu.dot2([1e200], [1e200]) == np.inf


def test_the_new_torch_functions_return_the_values_of_the_kernels():
    for dtype in (np.float64, np.float32):
        values = np.array([-8.0, 0.0, 3.0], dtype=dtype)
        positive = np.array([1.0e-6, 0.7, 4.0], dtype=dtype)
        got_log1mexp = wk.torch_log1mexp(positive)
        want_log1mexp = sm.log1mexp_slice(positive.astype(np.float64))
        np.testing.assert_array_equal(got_log1mexp.view(np.uint64), want_log1mexp.view(np.uint64))
        got_sigmoid = wk.torch_sigmoid(values)
        assert got_sigmoid.dtype == dtype
        want_sigmoid = sm.sigmoid_slice(values.astype(np.float64)).astype(dtype)
        np.testing.assert_array_equal(got_sigmoid, want_sigmoid)
        got_log_sigmoid = wk.torch_log_sigmoid(values)
        assert got_log_sigmoid.dtype == dtype
        want_log_sigmoid = sm.log_sigmoid_slice(values.astype(np.float64)).astype(dtype)
        np.testing.assert_array_equal(got_log_sigmoid, want_log_sigmoid)
