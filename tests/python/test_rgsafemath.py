"""Python API tests for rgsafemath."""

import math
import numpy as np
import rgsafemath as sm


def test_fp_contraction_guard():
    assert sm.verify_no_fp_contraction() is True
    assert sm.unit_roundoff() == 2.0**-53


def test_sum2_and_dot2_cancellation():
    x = np.array([1e16, 1.0, -1e16, 2.0], dtype=np.float64)
    y = np.array([1.0, 3.0, 1.0, 2.0], dtype=np.float64)
    assert sm.sum2(x) == 3.0
    assert sm.dot2(x, y) == 7.0
    assert sm.dot2_dekker(x, y) == 7.0
    assert sm.dot_k(x, y, 3) == 7.0
    assert sm.exact_sum(x) == 3.0
    assert sm.exact_dot(x, y) == 7.0


def test_ozaki2_dot_and_gemm():
    x = np.array([1e16, 1.0, -1e16, 2.0], dtype=np.float64)
    y = np.array([1.0, 3.0, 1.0, 2.0], dtype=np.float64)
    val, bnd = sm.ozaki2_dot(x, y, certified=True)
    assert bnd is not None
    assert abs(val - 7.0) <= bnd

    a = np.array([[1e16, 1.0], [2.0, 3.0]], dtype=np.float64)
    b = np.array([[1.0, 0.0], [-1e16, 1.0]], dtype=np.float64)
    c, cb = sm.ozaki2_gemm(a, b, certified=True)
    assert cb is not None
    assert abs(c[0, 0] - 0.0) <= cb[0, 0]
    assert abs(c[0, 1] - 1.0) <= cb[0, 1]


def test_gram_kernels():
    rng = np.random.default_rng(42)
    rows = rng.integers(0, 255, size=(64, 16), dtype=np.uint16)
    g_u64, m_u64 = sm.gram_upper_u64(rows)
    g_f64, m_f64 = sm.gram_upper_f64_simd(rows)
    g_oz, m_oz = sm.gram_upper_ozaki_ii(rows)
    np.testing.assert_array_equal(g_u64, g_oz)
    np.testing.assert_array_equal(m_u64, m_oz)
    np.testing.assert_array_equal(g_u64.astype(np.float64), g_f64)
    np.testing.assert_array_equal(m_u64.astype(np.float64), m_f64)


def test_elementary_and_csr():
    assert abs(sm.ln_certified(math.e) - 1.0) < 1e-15
    assert abs(sm.ln1p_certified(1e-12) - 1e-12) < 1e-23
    assert abs(sm.exp_certified(1.0) - math.e) < 1e-15
    assert abs(sm.expm1_certified(1e-12) - 1e-12) < 1e-23
    assert abs(sm.atan_certified(1.0) - math.pi / 4.0) < 1e-15
    assert abs(sm.half_minus_atan_over_pi(1e15) - 1.0 / (math.pi * 1e15)) < 1e-29
    assert sm.one_minus_sum([1.0 - 2.0**-20, 2.0**-21]) == 2.0**-21

    indptr = np.array([0, 2, 4], dtype=np.uintp)
    indices = np.array([0, 1, 0, 1], dtype=np.uintp)
    data = np.array([1e16, 1.0, 2.0, 3.0], dtype=np.float64)
    x = np.array([[1.0], [-1e16]], dtype=np.float64)
    # In float64, -3e16 + 2.0 rounds to -3e16 (ULP at 3e16 is 4.0), so
    # exact residual b - A*x = (-3e16) - (-3e16 + 2.0) = -2.0!
    b = np.array([[0.0], [-3e16]], dtype=np.float64)
    r, abs_b = sm.csr_dot2_residual(indptr, indices, data, x, b)
    assert r[0, 0] == 0.0
    assert r[1, 0] == -2.0
    assert abs_b[0, 0] > 0.0


def test_special_functions_v020():
    assert sm.erfcx_certified(0.0) == 1.0
    assert abs(sm.erfcx_certified(1.0) - 0.42758357615580706) < 1e-15
    assert abs(sm.erfc_certified(26.0) - 5.663192408856143e-296) < 1e-310
    assert abs(sm.erf_certified(0.5) - math.erf(0.5)) < 1e-15
    assert abs(sm.lambert_w0_certified(1.0) - 0.5671432904097838) < 1e-15
    w_m1 = sm.lambert_wm1_certified(-0.2)
    assert abs(w_m1 * math.exp(w_m1) + 0.2) < 1e-15
    assert abs(sm.phi1_certified(1e-12) - (1.0 + 0.5e-12)) < 1e-15
    assert abs(sm.phi2_certified(1e-12) - (0.5 + 1e-12 / 6.0)) < 1e-15
    assert sm.sinpi_certified(1e16) == 0.0
    assert sm.cospi_certified(2.5) == 0.0
    assert abs(sm.log_add_exp_certified(1000.0, 1000.0) - (1000.0 + math.log(2.0))) < 1e-12
    assert abs(sm.log_sum_exp_certified([1000.0, 1000.0]) - (1000.0 + math.log(2.0))) < 1e-12


def test_repro_half_and_dlpack_v030():
    # Rank / permutation invariance under catastrophic cancellation
    base = np.array([1e16, 1.0, 1e-16, -1e16, 2.0, -1e-16, 0.5], dtype=np.float64)
    rng = np.random.default_rng(12345)
    ref = sm.repro_sum(base)
    assert ref == 3.5
    for _ in range(16):
        perm = rng.permutation(base)
        assert sm.repro_sum(perm) == ref

    # Overflow-free f16 and bf16 reductions
    big_f16 = np.full(100, np.float16(65504.0), dtype=np.float16)
    assert sm.sum_f16(big_f16) == 6550400.0
    assert sm.repro_sum_f16(big_f16) == 6550400.0

    # Zero-copy DLPack (NumPy implements __dlpack__)
    assert sm.dlpack_sum2(base) == 3.5
    assert sm.dlpack_repro_sum(base) == 3.5
    assert sm.dlpack_sum2(big_f16) == 6550400.0
    x = np.array([1e16, 1.0, -1e16, 2.0], dtype=np.float64)
    y = np.array([1.0, 3.0, 1.0, 2.0], dtype=np.float64)
    assert sm.dlpack_dot2(x, y) == 7.0
    assert sm.dlpack_repro_dot(x, y) == 7.0
