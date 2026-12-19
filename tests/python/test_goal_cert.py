"""Tests for goal_cert_gp_posterior sharp Loewner-interval posterior bounds."""

from __future__ import annotations

import numpy as np
import pytest

import rgsafemath


def test_goal_cert_gp_posterior_encloses_exact_and_refines() -> None:
    rng = np.random.default_rng(77)
    n, q = 32, 6
    pts = rng.normal(size=(n + q, 3))
    d2 = np.sum((pts[:, None, :] - pts[None, :, :]) ** 2, axis=-1)
    K_all = np.exp(-0.5 * d2)
    noise = np.full(n, 1e-4, dtype=np.float64)
    K = K_all[:n, :n] + np.diag(noise)
    y = np.sin(pts[:n, 0]) + 0.1 * pts[:n, 1]
    k_star = K_all[:n, n:]
    k_star_diag = np.diag(K_all[n:, n:]) + 1e-4
    B = np.column_stack([y, k_star])

    X_true = np.linalg.solve(K, B)
    exact_mean = y @ X_true[:, 1:]
    exact_var = k_star_diag - np.sum(k_star * X_true[:, 1:], axis=0)

    # Perturbed coarse solve
    X_coarse = X_true + 1e-3 * rng.normal(size=X_true.shape)
    center, half, var_lo, var_hi, var_w = rgsafemath.goal_cert_gp_posterior(
        K, B, X_coarse, noise, k_star_diag
    )
    assert center.shape == (q,)
    assert np.all(np.abs(exact_mean - center) <= half * (1.0 + 1e-11))
    assert np.all(exact_var >= var_lo - 1e-12)
    assert np.all(exact_var <= var_hi + 1e-12)
    assert np.all(var_w >= 0.0)

    # Exact solve collapses bounds
    _, half_ex, _, _, var_w_ex = rgsafemath.goal_cert_gp_posterior(
        K, B, X_true, noise, k_star_diag
    )
    assert np.max(half_ex) < 1e-11
    assert np.max(var_w_ex) < 1e-11


def _xorshift(state: int) -> tuple[int, float]:
    state ^= (state << 13) & 0xFFFFFFFFFFFFFFFF
    state ^= (state >> 7) & 0xFFFFFFFFFFFFFFFF
    state ^= (state << 17) & 0xFFFFFFFFFFFFFFFF
    state &= 0xFFFFFFFFFFFFFFFF
    unit = ((state >> 11) - (1 << 52)) * 2.0**-52
    return state, unit


def four_atom_energy_force(n_cfg: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Joint (energy, 12-force) SE kernel on 4-atom inverse-distance descriptors."""
    n = n_cfg * 13
    d = 12
    n_pairs = 6
    pair_a = (0, 0, 0, 1, 1, 2)
    pair_b = (1, 2, 3, 2, 3, 3)
    sigma_f2 = 2.5
    inv_l2 = 1.0 / (0.65 * 0.65)
    eq = np.array(
        [[0.0, 0.0, 0.0], [1.8, 0.0, 0.0], [0.9, 1.56, 0.0], [0.9, 0.52, 1.47]],
        dtype=np.float64,
    )
    state = 0x517CC1B727220A95 ^ n
    u_desc = np.zeros((n_cfg, n_pairs))
    jac = np.zeros((n_cfg, n_pairs, d))
    for c in range(n_cfg):
        pos = np.zeros((4, 3))
        for a in range(4):
            for q in range(3):
                state, draw = _xorshift(state)
                pos[a, q] = eq[a, q] + 0.22 * draw
        for p in range(n_pairs):
            a, b = pair_a[p], pair_b[p]
            delta = pos[a] - pos[b]
            r2 = float(np.dot(delta, delta))
            inv_r = 1.0 / np.sqrt(r2)
            inv_r3 = inv_r / r2
            u_desc[c, p] = inv_r
            jac[c, p, 3 * a : 3 * a + 3] = -delta * inv_r3
            jac[c, p, 3 * b : 3 * b + 3] = delta * inv_r3
    y = np.zeros(n)
    for i in range(n):
        state, draw = _xorshift(state)
        sign = 1.0 if (i & 1) else -1.0
        y[i] = 0.5 * draw + 0.1 * sign / (1.0 + 0.01 * i)
    k_mat = np.zeros((n, n))
    for ci in range(n_cfg):
        for cj in range(ci + 1):
            du = u_desc[ci] - u_desc[cj]
            kee = sigma_f2 * np.exp(-0.5 * inv_l2 * float(np.dot(du, du)))
            g_u = kee * inv_l2 * du
            ri0, rj0 = ci * 13, cj * 13
            k_mat[ri0, rj0] = kee
            k_mat[rj0, ri0] = kee
            jf = jac[cj].reshape(n_pairs, d)
            ji = jac[ci].reshape(n_pairs, d)
            k_ef = g_u @ jf
            k_fe = -(g_u @ ji)
            k_mat[ri0, rj0 + 1 : rj0 + 13] = k_ef
            k_mat[rj0 + 1 : rj0 + 13, ri0] = k_ef
            if ci != cj:
                k_mat[ri0 + 1 : ri0 + 13, rj0] = k_fe
                k_mat[rj0, ri0 + 1 : ri0 + 13] = k_fe
            h_jj = kee * inv_l2 * (jf - inv_l2 * du[:, None] * (du @ jf))
            k_ff = ji.T @ h_jj
            k_mat[ri0 + 1 : ri0 + 13, rj0 + 1 : rj0 + 13] = k_ff
            if ci != cj:
                k_mat[rj0 + 1 : rj0 + 13, ri0 + 1 : ri0 + 13] = k_ff.T
    noise = np.where(np.arange(n) % 13 == 0, 1e-6, 1e-5)
    k_mat[np.arange(n), np.arange(n)] += noise
    k_mat = 0.5 * (k_mat + k_mat.T)
    return k_mat, y, noise


def test_goal_cert_four_atom_energy_force_encloses_exact() -> None:
    n_train = 2
    k_all, y_all, noise_all = four_atom_energy_force(n_train + 1)
    n = n_train * 13
    k_mat = k_all[:n, :n].copy()
    noise = noise_all[:n].copy()
    assert np.all(noise > 0.0)
    assert np.all(noise <= np.diag(k_mat))
    y = y_all[:n]
    k_star = k_all[:n, n:]
    k_star_diag = np.diag(k_all[n:, n:]).copy()
    b_mat = np.column_stack([y, k_star])
    x_true = np.linalg.solve(k_mat, b_mat)
    exact_mean = y @ x_true[:, 1:]
    exact_var = k_star_diag - np.sum(k_star * x_true[:, 1:], axis=0)

    center, half, var_lo, var_hi, var_w = rgsafemath.goal_cert_gp_posterior(
        k_mat, b_mat, x_true, noise, k_star_diag
    )
    assert center.shape == (13,)
    assert np.all(np.abs(exact_mean - center) <= half * (1.0 + 1e-8) + 1e-9)
    assert np.all(exact_var >= var_lo - 1e-9)
    assert np.all(exact_var <= var_hi + 1e-9)
    assert np.max(half) < 1e-8
    assert np.max(var_w) < 1e-8

    rng = np.random.default_rng(11)
    x_coarse = x_true + 1e-4 * rng.normal(size=x_true.shape)
    center_c, half_c, var_lo_c, var_hi_c, var_w_c = rgsafemath.goal_cert_gp_posterior(
        k_mat, b_mat, x_coarse, noise, k_star_diag
    )
    assert np.all(np.abs(exact_mean - center_c) <= half_c * (1.0 + 1e-8) + 1e-9)
    assert np.all(exact_var >= var_lo_c - 1e-9)
    assert np.all(exact_var <= var_hi_c + 1e-9)
    assert np.all(var_w_c >= 0.0)
    assert np.max(half_c) > np.max(half)


def test_goal_cert_rejects_nonpositive_noise_floor() -> None:
    K = np.eye(3)
    B = np.ones((3, 2))
    with pytest.raises(ValueError, match="noise floor"):
        rgsafemath.goal_cert_gp_posterior(K, B, B, np.array([1e-3, 0.0, 1e-3]), np.array([1.0]))


def test_goal_cert_rejects_nan_as_nonfinite_or_noise_floor() -> None:
    """NaN noise is InvalidNoiseFloor. NaN data is NonFinite."""
    K = np.eye(3)
    B = np.ones((3, 2))
    noise = np.array([1e-3, 1e-3, 1e-3])
    k_star = np.array([1.0])
    with pytest.raises(ValueError, match="noise floor"):
        rgsafemath.goal_cert_gp_posterior(
            K, B, B, np.array([np.nan, 1e-3, 1e-3]), k_star
        )
    with pytest.raises(ValueError, match="requires finite"):
        rgsafemath.goal_cert_gp_posterior(K, B, B, noise, np.array([np.nan]))
    k_nan = K.copy()
    k_nan[0, 0] = np.nan
    with pytest.raises(ValueError, match="requires finite"):
        rgsafemath.goal_cert_gp_posterior(k_nan, B, B, noise, k_star)
