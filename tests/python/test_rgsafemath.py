"""Python API tests for rgsafemath."""

import importlib.metadata
import math
import random
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction

import numpy as np
import pytest

import rgsafemath as sm

_SEMVER = re.compile(
    r"^(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)"
    r"(?:-[0-9A-Za-z-]+(?:\.[0-9A-Za-z-]+)*)?"
    r"(?:\+[0-9A-Za-z-]+(?:\.[0-9A-Za-z-]+)*)?$"
)


def test_fp_contraction_guard():
    assert sm.verify_no_fp_contraction() is True
    assert sm.unit_roundoff() == 2.0**-53


def test_gpu_gate_matches_the_host():
    from rgsafemath._platform import require_gpu

    if sys.platform == "emscripten":
        with pytest.raises(RuntimeError, match="WebAssembly"):
            require_gpu("CUDA")
    else:
        require_gpu("CUDA")


def test_mean2_by_rounds_the_exact_quotient_once():
    """Two finite terms make an exact Sum2 pair, so the mean is one rational rounding."""

    def reference(first: float, second: float, count: float) -> float:
        exact = (Fraction(first) + Fraction(second)) / Fraction(count)
        try:
            return exact.numerator / exact.denominator
        except OverflowError:
            return math.inf if exact > 0 else -math.inf

    rng = random.Random(20261225)  # noqa: S311
    cases = [(1e308, -1e308, 0.5), (1e308, 5e291, 3.0), (5e-324, 1e-323, 2.0)]
    for low, high in [(-1, 1), (-1060, -1000), (-300, 300), (990, 1023)]:
        for _ in range(2000):
            first = math.ldexp(rng.uniform(-1, 1), rng.randint(low, high))
            second = first * math.ldexp(rng.uniform(-1, 1), -rng.randint(0, 80))
            cases.append((first, second, float(rng.randint(1, 10**6))))
            cases.append((first, second, math.ldexp(rng.uniform(0.5, 1), rng.randint(-20, 20))))
    for first, second, count in cases:
        if math.isinf(first + second):
            continue
        got = sm.mean2_by(np.array([first, second]), count)
        assert got == reference(first, second, count), (first, second, count)
    assert math.isnan(sm.mean2_by(np.array([1.0, 2.0]), 0.0))


def test_rows_return_the_bits_of_the_vector_kernels():
    rng = np.random.default_rng(20261229)
    for rows, width in [(1, 5), (7, 17), (3, 1), (200, 400), (4, 0), (0, 4)]:
        x = rng.standard_normal((rows, width)) * 10.0 ** rng.integers(-9, 9, (rows, width))
        y = rng.standard_normal((rows, width))
        if rows > 2 and width > 1:
            x[0, 1], x[1, 0], x[2, 0], x[2, 1] = math.inf, math.nan, math.inf, -math.inf
        pairs = [
            (sm.sum2_rows(x), [sm.sum2(row) for row in x]),
            (sm.mean2_rows(x), [sm.mean2(row) for row in x]),
            (sm.dot2_rows(x, y), [sm.dot2(a, b) for a, b in zip(x, y, strict=True)]),
            (sm.log_sum_exp_rows(x), [sm.log_sum_exp_certified(row) for row in x]),
        ]
        for got, want in pairs:
            want = np.array(want, dtype=np.float64)
            np.testing.assert_array_equal(got.view(np.uint64), want.view(np.uint64))
        softmax = sm.log_softmax_rows(y)
        assert softmax.shape == y.shape
        np.testing.assert_allclose(np.exp(softmax).sum(axis=1), np.full(rows, float(width > 0)))


def test_repro_dot_rows_have_the_bits_of_repro_dot():
    rng = np.random.default_rng(20261231)
    for rows, width in [(1, 5), (7, 17), (3, 1), (4, 0), (0, 4)]:
        x, y = rng.standard_normal((2, rows, width)) * 1e9
        vector = rng.standard_normal(width)
        want = np.array([sm.repro_dot(a, b) for a, b in zip(x, y, strict=True)], dtype=np.float64)
        np.testing.assert_array_equal(sm.repro_dot_rows(x, y), want)
        want = np.array([sm.repro_dot(a, vector) for a in x], dtype=np.float64)
        np.testing.assert_array_equal(sm.repro_dot_rows_broadcast(x, vector), want)


def test_rows_refuse_other_shapes_and_fill_a_given_array():
    x = np.arange(6.0).reshape(2, 3)
    out = np.empty(2)
    for kernel in (sm.sum2_rows, sm.mean2_rows, sm.log_sum_exp_rows, sm.log_softmax_rows):
        np.testing.assert_array_equal(kernel(x[0]), kernel(x[:1]))
        with pytest.raises(ValueError, match="values must be a 1-D or 2-D array, got 3-D"):
            kernel(x[None])
        with pytest.raises(ValueError, match="out"):
            kernel(x, out=np.empty(5))
    for kernel in (sm.dot2_rows, sm.repro_dot_rows):
        assert kernel(x, x, out=out) is out
        assert out.tolist() == [5.0, 50.0]
        with pytest.raises(ValueError, match="x and y must have identical shapes"):
            kernel(x, x.T)
    assert sm.log_softmax_rows(x, out=x) is x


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
    assert sm.log2_certified(2.0**-1074) == -1074.0
    assert abs(sm.log2_certified(10.0) - math.log2(10.0)) < 1e-15
    assert sm.log10_certified(1e22) == 22.0
    assert abs(sm.log10_certified(2.0) - math.log10(2.0)) < 1e-16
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


def _raises_value_error(fn) -> None:
    try:
        fn()
    except ValueError:
        return
    raise AssertionError("expected ValueError")


def test_version_semver_and_metadata():
    assert _SEMVER.fullmatch(sm.__version__)
    assert sm.__version__ == importlib.metadata.version("rgsafemath")


def test_batched_certified_slices():
    xs2 = np.array(
        [[0.0, 0.25, -0.5, 1.0], [2.0, -1.0, 0.5, 1e-8]],
        dtype=np.float64,
    )
    pairs = [
        (sm.exp_certified_slice, sm.exp_certified),
        (sm.erfcx_certified_slice, sm.erfcx_certified),
        (sm.erfcx_deriv_certified_slice, sm.erfcx_deriv_certified),
        (sm.phi1_certified_slice, sm.phi1_certified),
        (sm.phi2_certified_slice, sm.phi2_certified),
        (sm.sinpi_certified_slice, sm.sinpi_certified),
        (sm.cospi_certified_slice, sm.cospi_certified),
        (sm.sin_certified_slice, sm.sin_certified),
        (sm.cos_certified_slice, sm.cos_certified),
        (sm.sinh_certified_slice, sm.sinh_certified),
        (sm.cosh_certified_slice, sm.cosh_certified),
        (sm.tanh_certified_slice, sm.tanh_certified),
    ]
    empty = np.array([], dtype=np.float64)
    for slice_fn, scalar_fn in pairs:
        out2 = slice_fn(xs2)
        assert out2.shape == xs2.shape
        assert out2.dtype == np.float64
        flat = np.ascontiguousarray(xs2).ravel()
        out1 = slice_fn(flat)
        assert out1.shape == (flat.size,)
        for value, got in zip(flat, out2.ravel(), strict=True):
            assert got == scalar_fn(float(value))
        np.testing.assert_array_equal(out1, out2.ravel())
        emptied = slice_fn(empty)
        assert emptied.shape == (0,)
        assert emptied.dtype == np.float64
    ln_x = np.array(
        [1.0e-320, 0.5, 1.0, np.e, 2.0, 1.0e300, 0.0, -1.0, np.inf, np.nan],
        dtype=np.float64,
    )
    ln_y = sm.ln_certified_slice(ln_x)
    assert ln_y.shape == ln_x.shape
    for value, got in zip(ln_x, ln_y, strict=True):
        want = sm.ln_certified(float(value))
        if np.isnan(want):
            assert np.isnan(got)
        else:
            assert got == want
    positive = np.array([1.0e-320, 0.5, 1.0, np.e, 2.0, 1.0e300], dtype=np.float64)
    fast_out = sm.ln_fast_slice(positive)
    assert fast_out.shape == positive.shape
    for value, got in zip(positive.ravel(), fast_out.ravel(), strict=True):
        want = np.float64(sm.ln_fast(float(value)))
        assert np.float64(got).tobytes() == want.tobytes()
    assert np.isnan(sm.ln_fast(-1.0))
    assert sm.ln_fast(0.0) == -np.inf
    assert sm.ln_fast(np.inf) == np.inf
    scalar = sm.exp_certified_slice(np.array(2.0))
    assert scalar.shape == ()
    assert float(scalar) == sm.exp_certified(2.0)
    flipped = np.arange(6, dtype=np.float64).reshape(2, 3)[:, ::-1]
    flipped_out = sm.sinpi_certified_slice(flipped)
    assert flipped_out.shape == flipped.shape


def test_erfcx_deriv_slice():
    xs = np.array([[-1.0, 0.0, 1.0], [10.0, 1.0e6, 1.0e200]])
    ys = sm.erfcx_certified_slice(xs)
    got = sm.erfcx_deriv_slice(xs, ys)
    assert got.shape == xs.shape
    want = [
        [-11.14633932862008, -1.1283791670955126, -0.27321201478389857],
        [-0.0055593122190608567, -5.6418958354691e-13, 0.0],
    ]
    np.testing.assert_allclose(got, want, rtol=1e-15, atol=0.0)
    np.testing.assert_allclose(sm.erfcx_deriv_certified_slice(xs), want, rtol=3e-16, atol=0.0)
    # From x = 10 on the result does not depend on ys.
    np.testing.assert_array_equal(sm.erfcx_deriv_slice(xs[1], np.full(3, np.nan)), got[1])
    with pytest.raises(ValueError, match="equal shapes"):
        sm.erfcx_deriv_slice(xs, ys[0])


def test_circular_and_hyperbolic_functions():
    for name in ("sin", "cos", "tan", "sinh", "cosh", "tanh", "asinh", "atanh", "cbrt"):
        kernel = getattr(sm, f"{name}_certified")
        reference = getattr(np if name == "cbrt" else math, name)  # math.cbrt needs Python 3.11
        for x in (-0.75, 0.0, 1e-9, 0.5):
            assert abs(kernel(x) - reference(x)) <= 2 * math.ulp(reference(x))
    assert abs(sm.acosh_certified(1.5) - math.acosh(1.5)) < 1e-15
    assert sm.sin_certified(math.pi) == 1.2246467991473532e-16
    assert sm.pow_certified(-2.0, 3.0) == -8.0
    assert sm.hypot_certified(3 * 2.0**660, 4 * 2.0**660) == 5 * 2.0**660
    assert sm.cbrt_certified(-27.0) == -3.0

    xs = np.array([[0.0, 0.5, -3.0], [2.0, 1e-8, 7.0]])
    for pair, first, second in (
        ("sincos", "sin", "cos"),
        ("sinhcosh", "sinh", "cosh"),
    ):
        got = getattr(sm, f"{pair}_certified_slice")(xs)
        for values, name in zip(got, (first, second), strict=True):
            np.testing.assert_array_equal(values, getattr(sm, f"{name}_certified_slice")(xs))
        assert getattr(sm, f"{pair}_certified")(0.5) == tuple(v[0, 1] for v in got)


def test_sincospi_and_sinhc_pair():
    s_val, c_val = sm.sincospi_certified(0.0)
    assert s_val == 0.0 and c_val == 1.0
    s_val, c_val = sm.sincospi_certified(0.5)
    assert s_val == 1.0 and c_val == 0.0
    s_val, c_val = sm.sincospi_certified(750.0)
    assert s_val == 0.0 and c_val == 1.0

    xs = np.array([[0.0, 0.5], [750.0, 0.25]], dtype=np.float64)
    s_out, c_out = sm.sincospi_certified_slice(xs)
    assert s_out.shape == xs.shape and c_out.shape == xs.shape
    for value, got_s, got_c in zip(xs.ravel(), s_out.ravel(), c_out.ravel(), strict=True):
        exp_s, exp_c = sm.sincospi_certified(float(value))
        assert got_s == exp_s and got_c == exp_c
    empty_s, empty_c = sm.sincospi_certified_slice(np.array([], dtype=np.float64))
    assert empty_s.shape == (0,) and empty_c.shape == (0,)

    sinhc, tail = sm.sinhc_pair_certified(0.0)
    assert sinhc == 1.0
    assert tail == 1.0 / 3.0
    sinhc, tail = sm.sinhc_pair_certified(750.0)
    assert sinhc > 0.0 and tail > 0.0
    assert not math.isnan(sinhc) and not math.isnan(tail)
    left, right = sm.sinhc_pair_certified(-0.5)
    pos_s, pos_e = sm.sinhc_pair_certified(0.5)
    assert left == pos_s and right == pos_e


def test_log1mexp_slice_returns_the_scalar_bits():
    rng = np.random.default_rng(20261225)
    values = np.concatenate(
        [
            rng.uniform(0.0, 45.0, 20_000),
            np.ldexp(rng.uniform(1.0, 2.0, 20_000), rng.integers(-1074, 11, 20_000)),
            [0.0, -0.0, -1.0, math.log(2.0), 5e-324, math.inf, -math.inf, math.nan],
        ]
    )
    want = np.array([sm.log1mexp(value) for value in values])
    np.testing.assert_array_equal(sm.log1mexp_slice(values).view(np.uint64), want.view(np.uint64))
    # Every length and offset splits into vectors and single elements in another way.
    for size in range(0, 35):
        got = sm.log1mexp_slice(values[size : 2 * size])
        np.testing.assert_array_equal(got.view(np.uint64), want[size : 2 * size].view(np.uint64))
    grid = values[:12].reshape(3, 4)
    assert sm.log1mexp_slice(grid).shape == (3, 4)
    np.testing.assert_array_equal(sm.log1mexp_slice(grid.T), sm.log1mexp_slice(grid).T)


def test_kahan_siam_scalars():
    assert sm.ldexp_f64(1.0, 10) == 1024.0
    assert sm.ldexp_f64(1.0, -1074) == 5e-324
    assert sm.ldexp_f64(1.0, 2000) == math.inf
    assert sm.ldexp_f64(1.0, -2000) == 0.0
    assert sm.ldexp_f64(-1.5, 7) == math.ldexp(-1.5, 7)
    assert abs(sm.atan2_certified(-1.0, -1.0) - (-3.0 * math.pi / 4.0)) < 1e-15
    assert abs(sm.asin_certified(0.5) - math.asin(0.5)) < 1e-15
    assert abs(sm.acos_certified(0.5) - math.acos(0.5)) < 1e-15
    assert abs(sm.asin_certified(1.0) - 0.5 * math.pi) < 1e-15
    assert sm.acos_certified(1.0) == 0.0

    tiny = 1e-12
    assert abs(sm.log1mexp(tiny) - (math.log(tiny) - 0.5 * tiny)) < 1e-12
    assert abs(sm.log_sinh_positive(1000.0) - (1000.0 - math.log(2.0))) < 1e-9
    assert abs(sm.log_sinh_positive(1e-10) - math.log(1e-10)) < 1e-12
    assert abs(sm.asinc_certified(1.0) - 1.0) < 1e-15
    assert abs(sm.asinc_deriv_certified(1.0) - (-1.0 / 3.0)) < 1e-15

    lo, hi = sm.solve_quadratic_real(1.0, -1e8, 1.0)
    assert abs((lo - 1e-8) / 1e-8) < 1e-12
    assert abs((hi - 1e8) / 1e8) < 1e-12
    delta = 2.0**-24
    d_lo, d_hi = sm.solve_quadratic_real(1.0, -2.0, 1.0 - 2.0**-48)
    assert abs(d_lo - (1.0 - delta)) < 1e-12
    assert abs(d_hi - (1.0 + delta)) < 1e-12
    s_lo, s_hi = sm.solve_quadratic_real(1e250, -3e250, 2e250)
    assert abs(s_lo - 1.0) < 1e-12 and abs(s_hi - 2.0) < 1e-12
    assert sm.solve_quadratic_real(1.0, 0.0, 1.0) is None

    area = sm.kahan_triangle_area(1.0e8, 1.0e8, 1.0)
    assert abs((area - 0.5e8) / 0.5e8) < 1e-12
    needle = sm.kahan_triangle_area(100000.0, 99999.9999999, 2.0e-7)
    # Kahan (2000) needle. Naive Heron collapses; the stable value stays near 8.66e-3.
    assert abs((needle - 0.008660232056579488) / needle) < 1e-12
    big = sm.kahan_triangle_area(1e150, 1e150, 1e150)
    expected_big = (math.sqrt(3.0) / 4.0) * 1e300
    assert abs((big - expected_big) / expected_big) < 1e-12
    assert math.isnan(sm.kahan_triangle_area(-1.0, 1.0, 1.0))

    re_val, im_val = sm.robust_complex_div(1e307, 1e307, 1e307, -1e307)
    assert abs(re_val) < 1e-12 and abs(im_val - 1.0) < 1e-12
    re_val, im_val = sm.robust_complex_div(1e-307, 1e-307, 1e-307, 1e-307)
    assert abs(re_val - 1.0) < 1e-12 and abs(im_val) < 1e-12

    c_val, s_val, r_val = sm.safe_givens(3e305, 4e305)
    assert abs((r_val - 5e305) / 5e305) < 1e-12
    assert abs(c_val - 0.6) < 1e-12 and abs(s_val - 0.8) < 1e-12
    c_val, s_val, r_val = sm.safe_givens(3e-305, 4e-305)
    assert abs((r_val - 5e-305) / 5e-305) < 1e-12
    assert abs(c_val - 0.6) < 1e-12 and abs(s_val - 0.8) < 1e-12

    coeffs = [1.0, -5.0, 10.0, -10.0, 5.0, -1.0]
    eps = 2.0**-10
    got = sm.comp_horner(coeffs, 1.0 + eps)
    true_val = 2.0**-50
    assert abs((got - true_val) / true_val) < 1e-9

    val, bnd = sm.comp_clenshaw([1.0, 2.0], 0.25)
    assert abs(val - 1.5) <= 1e-15
    assert 0.0 < bnd < 1e-12
    assert sm.comp_clenshaw([], 0.5) == (0.0, 0.0)
    assert sm.comp_clenshaw([3.5], 0.5) == (3.5, 0.0)

    def t_half(k: int) -> float:
        return (1.0, 0.5, -0.5, -1.0, -0.5, 0.5)[k % 6]

    series = []
    for k in range(16):
        term = 1.0e16 if k % 2 == 0 else -1.0e16
        if k == 0:
            term += 4096.0
        series.append(term / t_half(k))
    val, bnd = sm.comp_clenshaw(series, 0.5)
    err = abs(val - 4096.0)
    assert err <= 1e-6
    assert math.isfinite(bnd) and bnd >= 0.0
    assert err <= bnd + 4096.0 * 2.0**-52


def test_kahan_siam_arrays():
    norm = sm.blue_norm2([1e305, 1e305, 1e305, 1e305])
    assert abs((norm - 2e305) / 2e305) < 1e-12
    assert abs(sm.blue_norm2([3.0, 4.0]) - 5.0) < 1e-15
    assert sm.blue_norm2_tuned([3.0, 4.0]) == sm.blue_norm2([3.0, 4.0])
    assert sm.blue_norm2_tuned([3.0, 4.0], 2048, 0) == sm.blue_norm2([3.0, 4.0])
    assert sm.dot2_tuned([3.0, 4.0], [3.0, 4.0], 2048, 0) == sm.dot2([3.0, 4.0], [3.0, 4.0])
    assert sm.dot2_tuned([3.0, 4.0], [3.0, 4.0], proof=2) == sm.dot2([3.0, 4.0], [3.0, 4.0])
    assert sm.dot2_tuned_floor([3.0, 4.0], [3.0, 4.0]) == sm.dot2_tuned([3.0, 4.0], [3.0, 4.0])
    for code in range(7):
        assert sm.dot2_tuned_floor([3.0, 4.0], [3.0, 4.0], product_floor=code) == sm.dot2(
            [3.0, 4.0], [3.0, 4.0]
        )
    assert sm.blue_norm2_tuned([3.0, 4.0], share=1, proof=1) == sm.blue_norm2([3.0, 4.0])

    theta = 1e-10
    ang = sm.angle_rad([1.0, 0.0, 0.0], [1.0, theta, 0.0])
    assert abs((ang - theta) / theta) < 1e-12
    acute = sm.acute_angle_rad([1.0, 0.0, 0.0], [-1.0, theta, 0.0])
    assert abs((acute - theta) / theta) < 1e-12
    _raises_value_error(lambda: sm.angle_rad([1.0, 0.0], [1.0]))
    _raises_value_error(lambda: sm.acute_angle_rad([1.0], [1.0, 2.0]))

    t1 = 1e-11
    t2 = 0.7
    q_a = np.array(
        [[1.0, 0.0], [0.0, 1.0], [0.0, 0.0], [0.0, 0.0]],
        dtype=np.float64,
    )
    q_b = np.array(
        [
            [math.sqrt(1.0 - t1 * t1), 0.0],
            [0.0, math.cos(t2)],
            [t1, 0.0],
            [0.0, math.sin(t2)],
        ],
        dtype=np.float64,
    )
    angles = sm.subspace_angles_rad(q_a, q_b)
    assert angles.shape == (2,)
    assert abs((angles[0] - t1) / t1) < 1e-8
    assert abs(angles[1] - t2) < 1e-12
    _raises_value_error(lambda: sm.subspace_angles_rad(np.ones((2, 1)), np.ones((3, 1))))

    hard = np.array([1e16, 1e-16, -1e16], dtype=np.float64)
    assert sm.exact_sum_sign(hard) == 1
    assert abs(sm.fast_acc_sum(hard) - 1e-16) < 1e-30
    assert sm.exact_sum_sign([1e16, -1e-16, -1e16]) == -1
    assert sm.exact_sum_sign([1e16, -1e16, 1e-16, -1e-16]) == 0
    xs = np.array([1.0 if i % 2 == 0 else -1.0 + 1e-12 for i in range(4096)])
    assert abs(sm.fab_sum(xs) - sm.fast_acc_sum(xs)) < 1e-12
    assert sm.fab_sum([1.0, 2.0, 3.0], block_size=0) == 6.0

    offset = np.array([1e9 + 1.0, 1e9 + 2.0, 1e9 + 3.0, 1e9 + 4.0])
    count, _mean, _m2, vpop, vsamp = sm.welford_stats(offset)
    assert count == 4
    assert abs(vpop - 1.25) < 1e-9
    assert abs(vsamp - (1.25 * 4.0 / 3.0)) < 1e-9
    left = sm.welford_stats(offset[:2])
    right = sm.welford_stats(offset[2:])
    merged_n, _merged_mean, merged_m2 = sm.chan_merge(*left[:3], *right[:3])
    assert merged_n == 4
    assert abs(merged_m2 / merged_n - 1.25) < 1e-9
    empty_n, empty_mean, empty_m2, empty_pop, empty_samp = sm.welford_stats([])
    assert empty_n == 0 and empty_mean == 0.0 and empty_m2 == 0.0 and empty_pop == 0.0
    assert math.isnan(empty_samp)

    mixed = np.array(
        [[1e4, 1e-4, 1.0], [1e-4, 1e-4, 1e-2], [1.0, 1e-2, 1e4]],
        dtype=np.float64,
    )
    original = mixed.copy()
    eq, dr, dc, iters = sm.ruiz_equilibrate(mixed)
    assert np.array_equal(mixed, original)
    assert 1 <= iters <= 100
    for row in eq:
        assert abs(np.max(np.abs(row)) - 1.0) < 1e-8
    rebuilt = dr[:, None] * original * dc[None, :]
    np.testing.assert_allclose(rebuilt, eq, atol=1e-12, rtol=0.0)

    eps = 1e-7
    basis = np.array(
        [[1.0, 1.0, 1.0], [eps, 0.0, 0.0], [0.0, eps, 0.0], [0.0, 0.0, eps]],
        dtype=np.float64,
    )
    orth, rank = sm.mgs2_reorthogonalize(basis)
    assert rank == 3
    assert orth.shape == basis.shape
    gram = orth.T @ orth
    assert np.max(np.abs(gram - np.eye(3))) < 1e-12

    for bad in (math.nan, math.inf):
        broken = original.copy()
        broken[1, 2] = bad
        eq, dr, dc, iters = sm.ruiz_equilibrate(broken)
        assert iters == 0
        assert np.isnan(eq).all() and np.isnan(dr).all() and np.isnan(dc).all()

        broken = basis.copy()
        broken[2, 1] = bad
        cut, rank = sm.mgs2_reorthogonalize(broken)
        assert rank == 1
        assert np.array_equal(cut[:, 0], orth[:, 0])
        assert np.isnan(cut[:, 1:]).all()


def test_concurrent_gil_release():
    x = np.linspace(-2.0, 2.0, 8192)
    eye = np.eye(24, dtype=np.float64)

    def work(kind: int):
        if kind == 0:
            return sm.sum2(x)
        if kind == 1:
            return sm.repro_sum(x)
        if kind == 2:
            val, _bound = sm.ozaki2_gemm(eye, eye, certified=False)
            return float(val[0, 0])
        out = sm.erfcx_certified_slice(x)
        return float(out[0])

    if sys.platform == "emscripten":
        # The Pyodide side module is built without pthreads. The four kernels
        # still have to return the sequential results.
        got = [work(i) for i in range(4)]
    else:
        with ThreadPoolExecutor(max_workers=4) as pool:
            got = [fut.result() for fut in (pool.submit(work, i) for i in range(4))]
    assert got[0] == sm.sum2(x)
    assert got[1] == sm.repro_sum(x)
    assert got[2] == 1.0
    assert got[3] == sm.erfcx_certified(float(x[0]))


def test_csr_dot2_residual_validates_indices_and_indptr():
    x = np.ones((2, 1), dtype=np.float64)
    b = np.ones((1, 1), dtype=np.float64)
    with pytest.raises(ValueError):
        sm.csr_dot2_residual([0, 1, 2], [0], [1.0], x, b)
    with pytest.raises(ValueError):
        sm.csr_dot2_residual([0, 5], [0], [1.0], x, b)
    with pytest.raises(ValueError):
        sm.csr_dot2_residual([0, 1], [3], [1.0], x, b)


def test_a_compensated_sum_keeps_an_infinity():
    big = float(np.finfo(np.float64).max)
    for n in (1, 3, 7, 8, 15, 16, 33):
        ones = np.ones(n)
        for i in range(n):
            x = ones.copy()
            x[i] = -np.inf
            assert sm.sum2(x) == -np.inf
            assert sm.dot2(x, ones) == -np.inf
            assert sm.dot2_dekker(ones, x) == -np.inf
            assert sm.sum_k(x, 3) == -np.inf
            assert sm.dot_k(x, ones, 3) == -np.inf
            assert sm.gemv_dot2(x[None, :], ones)[0] == -np.inf
            assert sm.gemm_dot2(x[None, :], ones[:, None])[0, 0] == -np.inf
            x[i - 1] = np.inf
            assert n == 1 or np.isnan(sm.sum2(x))
    assert sm.sum2(np.array([big, big, 1.0])) == np.inf
    assert sm.dot2(np.array([big, 1.0]), np.array([2.0, 1.0])) == np.inf


def test_a_compensated_sum_survives_an_overflow_on_the_way():
    big = float(np.finfo(np.float64).max)
    term = -3.5594711432566133e307
    for n in (2, 3, 7, 8, 15, 16, 33):
        ones = np.ones(n)
        for i in range(n):
            x = np.zeros(n)
            x[i], x[i - 1] = term, big
            if n > 3:
                x[i - 2], x[i - 3] = big, -big
            assert sm.sum2(x) == term + big
            assert sm.sum_k(x, 3) == term + big
            assert sm.fab_sum(x, 4) == term + big
            assert sm.dot_k(x, ones, 3) == term + big
            assert sm.comp_horner(x, 1.0) == term + big
            for a, b in ((x, ones), (x / 512, 512 * ones)):
                assert sm.dot2(a, b) == term + big
                assert sm.dot2_dekker(a, b) == term + big
                assert sm.gemv_dot2(a[None, :], b)[0] == term + big
                assert sm.gemm_dot2(a[None, :], b[:, None])[0, 0] == term + big
    assert sm.sum2(np.array([big, big, -big])) == big


def _bits(value: float) -> int:
    return int(np.array(value, dtype=np.float64).view(np.uint64))


def test_repro_dot_extremes_and_canonical_nan():
    under = sm.repro_dot(
        np.array([np.ldexp(1.0, -1022), np.ldexp(1.0, -1022)]),
        np.array([np.ldexp(1.0, -53), np.ldexp(1.0, -53)]),
    )
    assert under == np.ldexp(1.0, -1074)
    big = float(np.finfo(np.float64).max)
    over = sm.repro_dot(np.array([big, -big, big]), np.array([2.0, 2.0, 1.0]))
    assert over == big
    nan_a = np.array([np.uint64(0x7FF8000000000001)]).view(np.float64)[0]
    nan_b = np.array([np.uint64(0x7FF8000000000002)]).view(np.float64)[0]
    d0 = sm.repro_dot(np.array([nan_a, 1.0, nan_b]), np.array([1.0, 2.0, 3.0]))
    d1 = sm.repro_dot(np.array([nan_b, 1.0, nan_a]), np.array([3.0, 2.0, 1.0]))
    assert _bits(d0) == 0x7FF8000000000000
    assert _bits(d1) == 0x7FF8000000000000


def test_exact_gemm_all_backends_agree():
    a = np.array([[1.0e16, 1.0], [-1.0e16, 0.5]], dtype=np.float64)
    b = np.array([[1.0, -1.0], [1.0, 0.25]], dtype=np.float64)
    names = (
        "auto",
        "bounded_limbs",
        "sparse_panel",
        "output_lattice_crt",
        "output_lattice_sparse_low_byte",
    )
    outs = [sm.exact_gemm(a, b, backend=name) for name in names]
    for out in outs[1:]:
        assert out.tobytes() == outs[0].tobytes()
    with pytest.raises(ValueError):
        sm.exact_gemm(a, b, backend="nope")


def test_centered_crt_and_goal_cert():
    a = np.array([[1000, -3], [2, 4]], dtype=np.int64)
    b = np.array([[5, 6], [7, -8]], dtype=np.int64)
    ref = [
        [int(a[i, 0]) * int(b[0, j]) + int(a[i, 1]) * int(b[1, j]) for j in range(2)]
        for i in range(2)
    ]
    for mode in ("zero", "fp32", "fp64", "mean", "mean_fp32", "mean_fp64"):
        vals, nmod = sm.centered_crt_gemm_i64(a, b, mode=mode)
        assert nmod >= 0
        assert vals.shape == (2, 2)
        assert [[int(vals[i, j]) for j in range(2)] for i in range(2)] == ref
    scalar, _nmod = sm.centered_crt_gemm_i64(
        np.array([[-2]], dtype=np.int64), np.array([[3]], dtype=np.int64), mode="zero"
    )
    assert scalar == -6
    assert isinstance(scalar, int)

    k = np.array([[2.0, 0.0], [0.0, 2.0]])
    rhs = np.array([[1.0, 0.0], [0.0, 1.0]])
    solve = np.array([[0.5, 0.0], [0.0, 0.5]])
    noise = np.array([1.0, 1.0])
    k_star = np.array([2.0])
    _center, half, _lo, _hi, width = sm.goal_cert_gp_posterior(k, rhs, solve, noise, k_star)
    assert half.shape == (1,)
    assert float(half[0]) < 1e-12
    assert float(width[0]) < 1e-12
    unfinished = sm.goal_cert_unfinished_queries(k, rhs, solve, noise, k_star, 1.0, 1.0)
    assert unfinished.size == 0
    factor = np.array([[np.sqrt(2.0), 0.0], [0.0, np.sqrt(2.0)]])
    refined = sm.goal_cert_pcg_refine(k, noise, factor, rhs, k_star, 1e-8, 1e-8, 8)
    assert refined[7] is True
    assert float(refined[1][0]) < 1e-8
    assert refined[5] <= 8
    with pytest.raises(ValueError):
        sm.goal_cert_pcg_refine(k, noise, np.zeros((2, 2)), rhs, k_star, 1e-8, 1e-8, 4)
