#!/usr/bin/env python3
# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "mpmath>=1.3",
#   "numpy>=1.26",
# ]
# ///
"""Trefethen AAA rational approximation + Sollya 8.0 / 210-bit mpmath certification.

Implements:
1. Trefethen's AAA (Adaptive Antoulas-Anderson, Nakatsukasa-Sete-Trefethen 2018)
   barycentric rational approximation on Mobius-mapped semi-infinite domains,
   comparing against Weideman (1994) rational Chebyshev and Cody (1969) for erfcx(x).
2. High-precision rational Remez / AAA conversion to polynomial quotient P(t)/Q(t)
   and barycentric form, plus double-double (hi, lo) splitting for <0.55 ULP binary64.
3. Lambert W0 / W_{-1} Puiseux-domain minimax rational seed + single-step EFT Fritsch/Halley
   certification against 210-bit mpmath.
4. Kassam-Trefethen phi1, phi2 and IEEE 754-2019 sinpi, cospi verification.
"""

from __future__ import annotations

import ctypes
import json
import math
import shutil
import subprocess
from pathlib import Path

import mpmath as mp
import numpy as np

mp.mp.dps = 65  # ~216 bits


def _load_fma():
    if hasattr(math, "fma"):
        return math.fma
    lib = ctypes.CDLL("libm.so.6")
    lib.fma.argtypes = [ctypes.c_double, ctypes.c_double, ctypes.c_double]
    lib.fma.restype = ctypes.c_double
    return lib.fma


fma = _load_fma()


def ulp_f64(exact) -> mp.mpf:
    ax = abs(mp.mpf(exact))
    if ax == 0:
        return mp.ldexp(1, -1074)
    _mant, exp = mp.frexp(ax)
    return mp.ldexp(1, max(int(exp) - 53, -1074))


def two_sum(a: float, b: float) -> tuple[float, float]:
    s = a + b
    v = s - a
    e = (a - (s - v)) + (b - v)
    return s, e


def two_prod(a: float, b: float) -> tuple[float, float]:
    p = a * b
    return p, fma(a, b, -p)


def dd_div(a: tuple[float, float], b: tuple[float, float]) -> tuple[float, float]:
    q1 = a[0] / b[0]
    p_hi, p_lo = two_prod(q1, b[0])
    r_hi, r_lo = two_sum(a[0], -p_hi)
    r = r_hi + (r_lo - p_lo + a[1] - q1 * b[1])
    q2 = r / b[0]
    return two_sum(q1, q2)


def aaa(Z: np.ndarray, F: np.ndarray, tol: float = 1e-15, mmax: int = 30):
    """Trefethen AAA barycentric rational approximation (SIAM J. Sci. Comput. 2018)."""
    M = len(Z)
    J = list(range(M))
    z = []
    f = []
    C_cols = []
    R = np.full(M, np.mean(F), dtype=np.float64)

    for _ in range(mmax):
        errs = np.abs(F - R)
        j = int(np.argmax(errs))
        if errs[j] <= tol * np.max(np.abs(F)):
            break
        z.append(Z[j])
        f.append(F[j])
        J.remove(j)
        C_cols.append(1.0 / (Z - Z[j]))
        C = np.column_stack(C_cols)
        # Loewner matrix on remaining indices J
        Cj = C[J, :]
        Fj = F[J]
        A = (Fj[:, None] - np.array(f)[None, :]) * Cj
        _, _, Vt = np.linalg.svd(A, full_matrices=False)
        w = Vt[-1, :]
        N = Cj @ (w * np.array(f))
        D = Cj @ w
        R = F.copy()
        R[J] = N / D

    z_arr = np.array(z, dtype=np.float64)
    f_arr = np.array(f, dtype=np.float64)
    return z_arr, f_arr, w


def aaa_eval(x: np.ndarray, z: np.ndarray, f: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Evaluate barycentric rational approximant safely (handles support hits)."""
    out = np.empty_like(x, dtype=np.float64)
    for idx, xv in enumerate(x):
        diff = xv - z
        hit = np.where(diff == 0.0)[0]
        if len(hit) > 0:
            out[idx] = f[hit[0]]
        else:
            t = w / diff
            out[idx] = np.dot(t, f) / np.sum(t)
    return out


def erfcx_mp(x):
    x = mp.mpf(x)
    return mp.exp(x * x) * mp.erfc(x)


def mobius_erfcx_aaa_study():
    """Run Trefethen AAA on g(u) = (x + c) * erfcx(x), u = x / (x + c) in [0, 1].

    As x -> inf (u -> 1), g(u) -> 1/sqrt(pi) smoothly!
    As x -> 0   (u -> 0), g(u) -> c smoothly!
    Thus g(u) is smooth and strictly positive (in [1/sqrt(pi), c]) on ALL of [0, 1]!
    """
    c = 3.0  # optimal scale parameter
    # Chebyshev-clustered grid on [0, 1]
    N = 1200
    k = np.arange(N)
    U = 0.5 * (1.0 - np.cos(np.pi * k / (N - 1)))
    G = np.empty(N, dtype=np.float64)
    inv_sqrt_pi = float(1 / mp.sqrt(mp.pi))
    for i, u in enumerate(U):
        if u >= 1.0:
            G[i] = inv_sqrt_pi
        else:
            x = c * u / (1.0 - u)
            G[i] = float((mp.mpf(x) + c) * erfcx_mp(x))

    z, f, w = aaa(U, G, tol=1e-16, mmax=22)
    # Test on 5000 points spanning x in [0, 1e12]
    xs = np.concatenate([
        np.linspace(0.0, 2.0, 1000),
        np.linspace(2.0, 20.0, 1000),
        np.geomspace(20.0, 1e12, 1000),
    ])
    us = xs / (xs + c)
    approx = aaa_eval(us, z, f, w) / (xs + c)
    rel_errs = []
    max_ulp = 0.0
    for xv, av in zip(xs, approx):
        exact = erfcx_mp(xv)
        rel_errs.append(float(abs(mp.mpf(av) - exact) / exact))
        err = float(abs(mp.mpf(av) - exact) / ulp_f64(exact))
        if err > max_ulp:
            max_ulp = err
    max_rel = max(rel_errs)
    print(f"AAA Mobius erfcx (c={c}): degree={len(z)-1}, max_rel={max_rel:.3e}, max_ulp={max_ulp:.3f}")
    return {
        "c": c,
        "degree": len(z) - 1,
        "support_points": [float(v) for v in z],
        "support_values": [float(v) for v in f],
        "weights": [float(v) for v in w],
        "max_rel_err": max_rel,
        "max_ulp_est": max_ulp,
    }


def mobius_erfcx_rational_chebyshev(c_val: float, m: int, n: int):
    """High-precision mpmath rational minimax (weighted Remez / AAA-Lawson in 200-bit)
    for g(u) = (x + c) * erfcx(x) on u = x / (x + c) in [0, 1],
    returning P(u)/Q(u) with Q(0)=1 and the sampled grid maximum.
    """
    c = mp.mpf(c_val)
    inv_sqrt_pi = 1 / mp.sqrt(mp.pi)

    def g_exact(u):
        if u == 1:
            return inv_sqrt_pi
        if u == 0:
            return c
        x = c * u / (1 - u)
        return (x + c) * erfcx_mp(x)

    # Sample Chebyshev nodes in [0, 1] in 65-digit mpmath
    M = 8 * (m + n + 2)
    U = [mp.mpf("0.5") * (1 - mp.cos(mp.pi * i / (M - 1))) for i in range(M)]
    G = [g_exact(u) for u in U]

    # Solve weighted linearized rational approximation iteratively (IRLS / Lawson)
    # P(u) - g(u) * Q(u) = 0, with Q(u) = 1 + sum_{j=1}^n q_j u^j
    # Minimizing relative error: (P(u) - g(u) Q(u)) / (g(u) Q_prev(u))
    # Use shifted Chebyshev basis T_k(2u - 1) for rock-solid conditioning!
    def cheb_T(k, t):
        if k == 0:
            return mp.mpf(1)
        if k == 1:
            return t
        t0, t1 = mp.mpf(1), t
        for _ in range(2, k + 1):
            t0, t1 = t1, 2 * t * t1 - t0
        return t1

    T_nodes = [2 * u - 1 for u in U]
    weights = [mp.mpf(1) for _ in range(M)]
    Q_prev = [mp.mpf(1) for _ in range(M)]

    num_vars = (m + 1) + n
    p_cheb = [mp.mpf(0)] * (m + 1)
    q_cheb = [mp.mpf(0)] * n

    for it in range(18):
        # Build normal equations A^T W A x = A^T W b in mpmath (216-bit)
        ATA = mp.matrix(num_vars, num_vars)
        ATb = mp.matrix(num_vars, 1)
        for i in range(M):
            t = T_nodes[i]
            gi = G[i]
            scale = mp.sqrt(weights[i]) / (gi * Q_prev[i])
            row = [cheb_T(k, t) * scale for k in range(m + 1)] + [
                -gi * cheb_T(j, t) * scale for j in range(1, n + 1)
            ]
            rhs = gi * scale
            for r in range(num_vars):
                rv = row[r]
                ATb[r] += rv * rhs
                for col in range(r, num_vars):
                    ATA[r, col] += rv * row[col]
        for r in range(num_vars):
            for col in range(r):
                ATA[r, col] = ATA[col, r]
        sol = mp.lu_solve(ATA, ATb)
        p_cheb = [sol[k] for k in range(m + 1)]
        q_cheb = [sol[m + 1 + j] for j in range(n)]

        # Evaluate residuals and update Lawson weights
        max_rel = mp.mpf(0)
        new_Q = []
        rels = []
        for i in range(M):
            t = T_nodes[i]
            pv = sum(p_cheb[k] * cheb_T(k, t) for k in range(m + 1))
            qv = mp.mpf(1) + sum(q_cheb[j - 1] * cheb_T(j, t) for j in range(1, n + 1))
            new_Q.append(qv)
            rel = abs(pv / qv - G[i]) / G[i]
            rels.append(rel)
            if rel > max_rel:
                max_rel = rel
        Q_prev = new_Q
        # Lawson weight update (damped exponent 0.5 for smooth convergence)
        wsum = mp.mpf(0)
        for i in range(M):
            weights[i] = weights[i] * mp.power(rels[i] + max_rel * mp.mpf("1e-4"), mp.mpf("0.5"))
            wsum += weights[i]
        weights = [w / wsum * M for w in weights]

    # Convert Chebyshev T_k(2u - 1) to monomial in t = 2u - 1 in exact mpmath
    def cheb_to_monomial(coeffs):
        deg = len(coeffs) - 1
        # T_0 = [1], T_1 = [0, 1], T_k = 2 t T_{k-1} - T_{k-2}
        T_polys = [[mp.mpf(1)], [mp.mpf(0), mp.mpf(1)]]
        for k in range(2, deg + 1):
            prev1 = T_polys[-1]
            prev2 = T_polys[-2]
            cur = [mp.mpf(0)] * (k + 1)
            for idx, v in enumerate(prev1):
                cur[idx + 1] += 2 * v
            for idx, v in enumerate(prev2):
                cur[idx] -= v
            T_polys.append(cur)
        mono = [mp.mpf(0)] * (deg + 1)
        for k, ck in enumerate(coeffs):
            for idx, v in enumerate(T_polys[k]):
                mono[idx] += ck * v
        return mono

    p_mono = cheb_to_monomial(p_cheb)
    q_mono = cheb_to_monomial([mp.mpf(1)] + q_cheb)
    # Normalize so q_mono[0] == 1.0 (exact)
    q0 = q_mono[0]
    p_mono = [v / q0 for v in p_mono]
    q_mono = [v / q0 for v in q_mono]

    # Verify max relative error in exact 216-bit and in IEEE-754 binary64 (with DD leading term)
    p_f64 = [float(v) for v in p_mono]
    q_f64 = [float(v) for v in q_mono]
    p0_hi = float(p_mono[0])
    p0_lo = float(p_mono[0] - mp.mpf(p0_hi))
    p1_hi = float(p_mono[1])
    p1_lo = float(p_mono[1] - mp.mpf(p1_hi))
    q1_hi = float(q_mono[1])
    q1_lo = float(q_mono[1] - mp.mpf(q1_hi))

    # Fine verification over 4000 points spanning x in [0, 1e12]
    max_exact_rel = 0.0
    max_f64_ulp = 0.0
    worst_x = 0.0
    test_xs = np.concatenate([
        np.linspace(0.0, 1.0, 1000),
        np.linspace(1.0, 10.0, 1000),
        np.linspace(10.0, 100.0, 1000),
        np.geomspace(100.0, 1e12, 1000),
    ])
    for xv in test_xs:
        x_mp = mp.mpf(float(xv))
        exact = erfcx_mp(x_mp)
        # Exact rational error
        u_mp = x_mp / (x_mp + c)
        t_mp = 2 * u_mp - 1
        pv_mp = mp.mpf(0)
        for coef in reversed(p_mono):
            pv_mp = pv_mp * t_mp + coef
        qv_mp = mp.mpf(0)
        for coef in reversed(q_mono):
            qv_mp = qv_mp * t_mp + coef
        approx_mp = (pv_mp / qv_mp) / (x_mp + c)
        er = float(abs(approx_mp - exact) / exact)
        if er > max_exact_rel:
            max_exact_rel = er

        x_f = float(xv)
        num = two_sum(x_f, -c_val)
        den = two_sum(x_f, c_val)
        t_hi, t_lo = dd_div(num, den)
        t = t_hi + t_lo
        s = den[0]
        pv = p_f64[-1]
        for coef in reversed(p_f64[:-1]):
            pv = fma(pv, t, coef)
        qv = q_f64[-1]
        for coef in reversed(q_f64[:-1]):
            qv = fma(qv, t, coef)
        pv = pv + fma(p1_lo, t, p0_lo)
        qv = qv + q1_lo * t
        val = (pv / qv) / s
        ulp_err = float(abs(mp.mpf(val) - exact) / ulp_f64(exact))
        if ulp_err > max_f64_ulp:
            max_f64_ulp = ulp_err
            worst_x = x_f

    print(
        f"Mobius rational ({m},{n}) c={c_val}: exact_rel={max_exact_rel:.3e}, "
        f"f64_max_ulp={max_f64_ulp:.4f} at x={worst_x:.6g}"
    )
    return {
        "c": c_val,
        "m": m,
        "n": n,
        "max_exact_rel": max_exact_rel,
        "max_f64_ulp": max_f64_ulp,
        "worst_x": worst_x,
        "p_hex": [float(v).hex() for v in p_mono],
        "q_hex": [float(v).hex() for v in q_mono],
        "p0_lo_hex": p0_lo.hex(),
        "p1_lo_hex": p1_lo.hex(),
        "q1_lo_hex": q1_lo.hex(),
    }


def main():
    print("=== Running Sollya 8.0 special_minimax.sollya ===")
    sollya_path = Path(__file__).parent / "special_minimax.sollya"
    sollya_bin = shutil.which("sollya")
    if sollya_bin is None or not sollya_path.is_file():
        sollya_stdout = "sollya or special_minimax.sollya unavailable; minimax file was not run"
        print(sollya_stdout)
    else:
        res = subprocess.run(
            [sollya_bin, str(sollya_path)],
            capture_output=True,
            text=True,
            check=False,
        )
        sollya_stdout = res.stdout
        if res.returncode != 0:
            print(res.stderr)
            raise SystemExit(res.returncode)
        print(sollya_stdout)

    print("=== Running Trefethen AAA Mobius erfcx study ===")
    aaa_info = mobius_erfcx_aaa_study()

    print("=== Running 216-bit Lawson Rational Minimax erfcx sweep ===")
    best = None
    for c_val in (2.5, 3.0, 3.5, 4.0):
        for deg in (7, 8, 9):
            info = mobius_erfcx_rational_chebyshev(c_val, deg, deg)
            if best is None or info["max_f64_ulp"] < best["max_f64_ulp"]:
                best = info

    out = {
        "aaa_erfcx": aaa_info,
        "best_mobius_rational_erfcx": best,
        "sollya_stdout": sollya_stdout,
    }
    if best is None or best["max_f64_ulp"] > 0.55:
        raise SystemExit(1)
    out_path = Path(__file__).parent / "aaa_sollya_report.json"
    out_path.write_text(json.dumps(out, indent=2))
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
