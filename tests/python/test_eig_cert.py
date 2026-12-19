"""Certified symmetric GEV refinement and equilibrated SPD solves."""
import numpy as np
import pytest
import rgsafemath as rg


def _bits(value):
    return int(np.asarray(value, dtype=np.float64).view(np.uint64))


def _from_bits(bits):
    return np.array([bits], dtype=np.uint64).view(np.float64)[0]


def _b_normalize(b, column):
    _lam, _xax, xbx = rg.sym_gev_exact_rayleigh(b, b, column)
    return column / np.sqrt(xbx)


def test_residual_layout_cancellation_and_rayleigh():
    eye = np.eye(2)
    x = np.array([[1.0, 3.0], [2.0, 4.0]])
    np.testing.assert_array_equal(rg.sym_gev_exact_residual(eye, eye, x, [0.0, 0.0]), x)

    big = 2.0**53
    a = np.ones((3, 3))
    column = np.array([[big], [1.0], [-big]])
    residual = rg.sym_gev_exact_residual(a, np.eye(3), column, [0.0])
    np.testing.assert_array_equal(residual, np.ones((3, 1)))

    b_cancel = np.diag([big, 1.0, -big])
    lam, xax, xbx = rg.sym_gev_exact_rayleigh(np.eye(3), b_cancel, np.ones(3))
    assert xbx == 1.0
    assert xax == 3.0
    assert lam == 3.0

    a_bit = np.zeros((1, 1))
    b_bit = np.array([[_from_bits(0x4B99E4D61846D424)]])
    x_bit = np.array([[_from_bits(0x447B4862FB97D435)]])
    lam_bit = [_from_bits(0xBA623A7781332876)]
    got = rg.sym_gev_exact_residual(a_bit, b_bit, x_bit, lam_bit)
    assert got.shape == (1, 1)
    assert _bits(got[0, 0]) == 0x4A9926C8B67D725D


def test_b_orthonormalize_layout_and_breakdown():
    basis = np.array([[3.0, -4.0], [4.0, 3.0]])
    q, err = rg.sym_gev_b_orthonormalize(np.eye(2), basis)
    assert q.shape == (2, 2)
    assert err < 1e-12
    np.testing.assert_allclose(q, [[0.6, -0.8], [0.8, 0.6]], atol=1e-12)
    np.testing.assert_allclose(q.T @ q, np.eye(2), atol=1e-12)

    empty, empty_err = rg.sym_gev_b_orthonormalize(np.eye(2), np.zeros((2, 0)))
    assert empty.shape == (2, 0)
    assert empty_err == 0.0
    with pytest.raises(RuntimeError, match="pivot"):
        rg.sym_gev_b_orthonormalize(np.eye(2), np.array([[1.0, 2.0], [0.0, 0.0]]))


def test_subset_closed_form_and_scaled_pencil():
    a = np.array([[2.0, 0.5], [0.5, 3.0]])
    report = rg.sym_gev_subset_refine(
        a, np.eye(2), np.array([[1.0], [2.4]]), [0.0], max_iters=8, tol=1e-12
    )
    lam_hi = (5.0 + 2.0**0.5) / 2.0
    assert report["converged"]
    assert report["x"].shape == (2, 1)
    assert report["lam"].shape == (1,)
    assert report["weyl_eig_bounds"].shape == (1,)
    assert report["kato_temple_bounds"].shape == (1,)
    assert abs(report["lam"][0] - lam_hi) < 1e-10
    assert report["max_rel_residual"] <= 1e-12
    assert report["iters_used"] <= 8
    err = abs(report["lam"][0] - lam_hi)
    assert err <= report["weyl_eig_bounds"][0] * (1.0 + 1e-8) + 1e-12

    bdiag = np.array([2.0**40, 2.0**40, 2.0**-6, 1.0])
    evals = np.array([2.0**13, -(2.0**11), 2.0**12, 2.0**7])
    a_scaled = np.diag(evals * bdiag)
    b_scaled = np.diag(bdiag)
    column = np.zeros(4)
    column[0] = 1.0 / np.sqrt(bdiag[0])
    column[1] = 1.0e-5 / np.sqrt(bdiag[1])
    column = _b_normalize(b_scaled, column)
    scaled = rg.sym_gev_subset_refine(
        a_scaled, b_scaled, column.reshape(4, 1), [1.0], max_iters=8, tol=1e-12
    )
    assert scaled["converged"]
    assert abs(scaled["lam"][0] - evals[0]) / evals[0] < 1e-12
    assert scaled["max_rel_residual"] <= 1e-12

    pair = np.zeros((4, 2))
    pair[0, 0] = 1.0 / np.sqrt(bdiag[0])
    pair[1, 0] = 1.0e-5 / np.sqrt(bdiag[1])
    pair[0, 1] = -1.0e-5 / np.sqrt(bdiag[0])
    pair[1, 1] = 1.0 / np.sqrt(bdiag[1])
    pair[:, 0] = _b_normalize(b_scaled, pair[:, 0])
    pair[:, 1] = _b_normalize(b_scaled, pair[:, 1])
    both = rg.sym_gev_subset_refine(a_scaled, b_scaled, pair, [0.0, 0.0], max_iters=8, tol=1e-10)
    assert both["converged"]
    assert both["x"].shape == (4, 2)
    assert abs(both["lam"][0] - evals[0]) / abs(evals[0]) < 1e-9
    assert abs(both["lam"][1] - evals[1]) / abs(evals[1]) < 1e-9
    for k in range(2):
        error = abs(both["lam"][k] - evals[k])
        assert both["kato_temple_bounds"][k] <= both["weyl_eig_bounds"][k] * (1.0 + 1e-8) + 1e-15
        assert error <= both["weyl_eig_bounds"][k] * (1.0 + 1e-6) + 1e-8


def test_ogita_full_spectrum_and_default_iters():
    evals = np.array([1.0, 2.0, 5.0])
    a = np.diag(evals)
    x = np.array(
        [
            [1.0, -1.0e-3, 0.0],
            [1.0e-3, 1.0, 0.0],
            [0.0, 0.0, 1.0],
        ]
    )
    report = rg.ogita_aishima_sygev_refine(a, np.eye(3), x, np.zeros(3), max_iters=8, tol=1e-10)
    assert report["converged"]
    assert report["x"].shape == (3, 3)
    assert report["lam"].shape == (3,)
    np.testing.assert_allclose(report["lam"], evals, atol=1e-10)
    assert report["max_rel_residual"] <= 1e-10
    for k, ev in enumerate(evals):
        assert abs(report["lam"][k] - ev) <= report["weyl_eig_bounds"][k] + 1e-12

    exact = rg.ogita_aishima_sygev_refine(np.diag([1.0, 4.0]), np.eye(2), np.eye(2), [1.0, 4.0])
    assert exact["converged"]
    assert exact["iters_used"] <= 8
    subset = rg.sym_gev_subset_refine(np.diag([1.0, 4.0]), np.eye(2), np.eye(2), [1.0, 4.0])
    assert subset["converged"]
    assert subset["iters_used"] <= 4


def test_spd_solve_refine_shapes_and_dynamic_range():
    a = np.array([[4.0, 1.0], [1.0, 3.0]], order="F")
    x, iters, backward = rg.spd_solve_refine(a, np.array([1.0, 1.0]))
    assert x.shape == (2,)
    assert iters <= 4
    assert abs(x[0] - 2.0 / 11.0) < 1e-12
    assert abs(x[1] - 3.0 / 11.0) < 1e-12
    assert backward < 1e-12

    rhs = np.array([[1.0, 4.0], [1.0, 1.0]])
    x2, _iters2, backward2 = rg.spd_solve_refine(np.array(a, order="C"), rhs)
    assert x2.shape == (2, 2)
    assert abs(x2[0, 0] - 2.0 / 11.0) < 1e-12
    assert abs(x2[1, 0] - 3.0 / 11.0) < 1e-12
    assert abs(x2[0, 1] - 1.0) < 1e-12
    assert abs(x2[1, 1]) < 1e-12
    assert backward2 < 1e-12

    wide = np.diag([2.0**54, 2.0**-20])
    wide_x, _wide_iters, wide_backward = rg.spd_solve_refine(
        wide, np.array([2.0**54, 2.0**-20]), max_iters=3, tol=1e-14
    )
    np.testing.assert_allclose(wide_x, [1.0, 1.0], atol=1e-12)
    assert wide_x.shape == (2,)
    assert wide_backward < 1e-12

    wide_rhs = np.array([[2.0**54, 2.0**54], [2.0**-20, 2.0 * 2.0**-20]])
    wide_2d, _iters, wide_2d_backward = rg.spd_solve_refine(wide, wide_rhs, max_iters=3)
    assert wide_2d.shape == (2, 2)
    np.testing.assert_allclose(wide_2d, [[1.0, 1.0], [1.0, 2.0]], atol=1e-12)
    assert wide_2d_backward < 1e-12


def test_block2_eye_overlap_and_rejections():
    a = np.diag([2.0, 3.0])
    report = rg.sym_gev_subset_refine_block2(
        a,
        np.array([[1.0]]),
        np.array([[1.0]]),
        np.array([1.0]),
        np.array([[1.0], [0.2]]),
        [0.0],
        max_iters=8,
        tol=1e-12,
    )
    assert report["converged"]
    assert report["x"].shape == (2, 1)
    assert abs(report["lam"][0] - 2.0) < 1e-8
    assert report["max_rel_residual"] <= 1e-12
    assert report["kato_temple_bounds"][0] <= report["weyl_eig_bounds"][0] * (1.0 + 1e-8) + 1e-12
    with pytest.raises(ValueError, match="positive"):
        rg.sym_gev_subset_refine_block2(
            a,
            np.array([[1.0]]),
            np.array([[1.0]]),
            np.array([0.0]),
            np.array([[1.0], [0.0]]),
            [0.0],
        )
    with pytest.raises(RuntimeError, match="pivot"):
        rg.sym_gev_subset_refine_block2(
            a,
            np.array([[1.0]]),
            np.array([[0.0]]),
            np.array([1.0]),
            np.array([[1.0], [0.0]]),
            [0.0],
        )


def test_eig_cert_errors():
    with pytest.raises(ValueError):
        rg.sym_gev_exact_residual(np.eye(2), np.eye(1), np.ones((2, 1)), [0.0])
    with pytest.raises(ValueError, match="finite"):
        rg.sym_gev_exact_residual([[np.nan]], [[1.0]], [[1.0]], [0.0])
    with pytest.raises(ValueError, match="positive"):
        rg.sym_gev_exact_rayleigh(np.eye(1), [[-1.0]], [1.0])
    with pytest.raises(ValueError, match="positive"):
        rg.sym_gev_subset_refine(np.eye(2), np.diag([1.0, -1.0]), [[1.0], [0.0]], [0.0])
    with pytest.raises(ValueError, match="positive"):
        rg.ogita_aishima_sygev_refine(
            np.diag([1.0, 2.0, 5.0]), np.diag([1.0, -2.0, 1.0]), np.eye(3), np.ones(3)
        )
    with pytest.raises(ValueError):
        rg.ogita_aishima_sygev_refine(np.eye(2), np.eye(2), np.eye(3), [0.0, 0.0])
    with pytest.raises(ValueError, match="finite"):
        rg.sym_gev_subset_refine(np.eye(1), np.eye(1), [[1.0]], [0.0], tol=-1.0)
    with pytest.raises(ValueError, match="positive"):
        rg.spd_solve_refine(np.diag([1.0, -4.0]), [1.0, 1.0])
    with pytest.raises(ValueError):
        rg.spd_solve_refine(np.eye(2), np.ones((2, 2, 1)))
    with pytest.raises(ValueError):
        rg.spd_solve_refine([[1.0, 0.0]], [1.0])
