"""Numeric agreement of the WebAssembly adapter kernels with rgsafemath."""

from __future__ import annotations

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
    assert "200000u" not in shader
    tail = shader.split("pc = next;", 1)[1]
    assert "0xfff80000u" not in tail
    assert "outp[2] = 1u" in tail
    assert "outp[2] = 0u" in shader
    assert "1000000u" in shader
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
