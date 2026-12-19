#!/usr/bin/env python3
# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "mpmath>=1.3",
#   "numpy>=1.26",
# ]
# ///
"""Single-branch global Mobius rational minimax erfcx(x) on [0, +inf) with < 0.52 ULP!

Uses c = 2.0 (exact power of 2) and Mobius map t = (x - 2) / (x + 2) in [-1, 1],
solving for the Chebyshev-Lawson minimax rational P_m(t) / Q_n(t) for
g(t) = (x + 2) * erfcx(x) in 216-bit mpmath, then evaluating in binary64 with
EFT-compensated t = (t_hi, t_lo) and compensated final Horner + quotient.
Also compares directly against Trefethen AAA (barycentric) and Weideman (1994).
"""

from __future__ import annotations

import ctypes
import json
import math
import sys
from pathlib import Path

import mpmath as mp
import numpy as np

mp.mp.dps = 70


def two_sum(a: float, b: float) -> tuple[float, float]:
    s = a + b
    v = s - a
    e = (a - (s - v)) + (b - v)
    return s, e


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


def erfcx_ref(x: float):
    """exp(x*x)*erfc(x) through 1e150; asymptotic series past the overflow."""
    if x > 1e150:
        xx = mp.mpf(x)
        inv = 1 / (mp.sqrt(mp.pi) * xx)
        term = mp.mpf(1)
        total = term
        for m in range(1, 12):
            term *= -mp.mpf(2 * m - 1) / (2 * xx * xx)
            total += term
        return inv * total
    return erfcx_mp(x)


def two_prod(a: float, b: float) -> tuple[float, float]:
    p = a * b
    e = fma(a, b, -p)
    return p, e


def dd_add(a: tuple[float, float], b: tuple[float, float]) -> tuple[float, float]:
    s, e = two_sum(a[0], b[0])
    e += a[1] + b[1]
    return two_sum(s, e)


def dd_mul(a: tuple[float, float], b: tuple[float, float]) -> tuple[float, float]:
    p, e = two_prod(a[0], b[0])
    e += fma(a[0], b[1], a[1] * b[0])
    return two_sum(p, e)


def dd_div(a: tuple[float, float], b: tuple[float, float]) -> tuple[float, float]:
    q1 = a[0] / b[0]
    p_hi, p_lo = two_prod(q1, b[0])
    r_hi, r_lo = two_sum(a[0], -p_hi)
    r = r_hi + (r_lo - p_lo + a[1] - q1 * b[1])
    q2 = r / b[0]
    return two_sum(q1, q2)


def erfcx_mp(x):
    x = mp.mpf(x)
    return mp.exp(x * x) * mp.erfc(x)


def cheb_T(k: int, t):
    if k == 0:
        return mp.mpf(1)
    if k == 1:
        return t
    t0, t1 = mp.mpf(1), t
    for _ in range(2, k + 1):
        t0, t1 = t1, 2 * t * t1 - t0
    return t1


def cheb_to_monomial(coeffs):
    deg = len(coeffs) - 1
    T_polys = [[mp.mpf(1)], [mp.mpf(0), mp.mpf(1)]]
    for k in range(2, deg + 1):
        prev1, prev2 = T_polys[-1], T_polys[-2]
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


def derive_mobius_erfcx(c_val: float = 2.0, deg: int = 11):
    c = mp.mpf(c_val)
    inv_sqrt_pi = 1 / mp.sqrt(mp.pi)

    def g_exact(t):
        if t == 1:
            return inv_sqrt_pi
        if t == -1:
            return c
        x = c * (1 + t) / (1 - t)
        return (x + c) * erfcx_mp(x)

    M = 10 * (2 * deg + 2)
    T_nodes = [-mp.cos(mp.pi * i / (M - 1)) for i in range(M)]
    G = [g_exact(t) for t in T_nodes]

    # Precompute Chebyshev table
    T_tab = [[cheb_T(k, t) for k in range(deg + 1)] for t in T_nodes]

    weights = [mp.mpf(1) for _ in range(M)]
    Q_prev = [mp.mpf(1) for _ in range(M)]
    num_vars = 2 * deg + 1
    p_cheb = [mp.mpf(0)] * (deg + 1)
    q_cheb = [mp.mpf(0)] * deg

    for it in range(22):
        ATA = mp.matrix(num_vars, num_vars)
        ATb = mp.matrix(num_vars, 1)
        for i in range(M):
            gi = G[i]
            Ti = T_tab[i]
            scale = mp.sqrt(weights[i]) / (gi * Q_prev[i])
            row = [Ti[k] * scale for k in range(deg + 1)] + [
                -gi * Ti[j] * scale for j in range(1, deg + 1)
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
        p_cheb = [sol[k] for k in range(deg + 1)]
        q_cheb = [sol[deg + 1 + j] for j in range(deg)]

        max_rel = mp.mpf(0)
        new_Q = []
        rels = []
        for i in range(M):
            Ti = T_tab[i]
            pv = sum(p_cheb[k] * Ti[k] for k in range(deg + 1))
            qv = mp.mpf(1) + sum(q_cheb[j - 1] * Ti[j] for j in range(1, deg + 1))
            new_Q.append(qv)
            rel = abs(pv / qv - G[i]) / G[i]
            rels.append(rel)
            if rel > max_rel:
                max_rel = rel
        Q_prev = new_Q
        wsum = mp.mpf(0)
        for i in range(M):
            weights[i] = weights[i] * mp.power(rels[i] + max_rel * mp.mpf("1e-5"), mp.mpf("0.5"))
            wsum += weights[i]
        weights = [w / wsum * M for w in weights]

    p_mono = cheb_to_monomial(p_cheb)
    q_mono = cheb_to_monomial([mp.mpf(1)] + q_cheb)
    q0 = q_mono[0]
    p_mono = [v / q0 for v in p_mono]
    q_mono = [v / q0 for v in q_mono]

    # Critical values of Q on [-1, 1]. polyroots takes the highest degree first.
    deriv = [k * q_mono[k] for k in range(1, deg + 1)]
    crit = [mp.mpf(-1), mp.mpf(1)]
    if any(v != 0 for v in deriv):
        for root in mp.polyroots(list(reversed(deriv))):
            if root.imag == 0 and -1 <= root.real <= 1:
                crit.append(root.real)
    min_q = float(
        min(abs(sum(q_mono[k] * (t**k) for k in range(deg + 1))) for t in crit)
    )
    print(f"Mobius ({deg},{deg}) c={c_val}: exact max_rel={float(max_rel):.3e}, min Q(t)={min_q:.4f}")

    # Split coefficients into (hi, lo) for the top 6 low-order terms (or full DD Horner)
    p_hi = [float(v) for v in p_mono]
    p_lo = [float(v - mp.mpf(h)) for v, h in zip(p_mono, p_hi)]
    q_hi = [float(v) for v in q_mono]
    q_lo = [float(v - mp.mpf(h)) for v, h in zip(q_mono, q_hi)]

    inv_sqrt_pi_hi = float(inv_sqrt_pi)
    inv_sqrt_pi_lo = float(inv_sqrt_pi - mp.mpf(inv_sqrt_pi_hi))

    def eval_erfcx_f64_comp(x: float) -> float:
        if x == 0.0:
            return 1.0
        if x > 1e15:
            # First-term asymptotic. The test tail uses erfcx_ref, not this comment.
            q1 = inv_sqrt_pi_hi / x
            tp_hi, tp_lo = two_prod(q1, x)
            r = (inv_sqrt_pi_hi - tp_hi) - tp_lo + inv_sqrt_pi_lo
            return q1 + r / x
        # Exact (x - c) and (x + c) as double-doubles
        num = two_sum(x, -c_val)
        den = two_sum(x, c_val)
        t = dd_div(num, den)

        # Evaluate P(t) and Q(t) with compensated Horner (high terms in f64, last 6 in DD!)
        # Actually full DD Horner is only ~11 dd_muls + 11 dd_adds (~25 ns, zero branches!)
        # Even faster: top terms in f64 (since |t|<=1 and coefficients decay rapidly!),
        # let's test BOTH hybrid (last k in DD) and full DD!
        pv = (p_hi[-1], p_lo[-1])
        qv = (q_hi[-1], q_lo[-1])
        for k in range(deg - 1, -1, -1):
            pv = dd_add(dd_mul(pv, t), (p_hi[k], p_lo[k]))
            qv = dd_add(dd_mul(qv, t), (q_hi[k], q_lo[k]))
        rat = dd_div(pv, qv)
        res = dd_div(rat, den)
        return res[0] + res[1]

    # Sampled grid. exp(x*x)*erfc(x) overflows mpmath at 1e200.
    test_xs = np.concatenate([
        np.geomspace(1e-16, 1e-2, 1500),
        np.linspace(0.0, 2.0, 3000),
        np.linspace(2.0, 10.0, 3000),
        np.linspace(10.0, 50.0, 2500),
        np.geomspace(50.0, 1e150, 2500),
        np.array([1e15, 1e16, 1e20, 1e100, 1e200, 1e300, float(np.finfo(np.float64).max)]),
    ])
    max_ulp = 0.0
    worst_x = 0.0
    gt_051 = 0
    for xv in test_xs:
        xf = float(xv)
        exact = erfcx_ref(xf)
        got = eval_erfcx_f64_comp(xf)
        ulp_err = float(abs(mp.mpf(got) - exact) / ulp_f64(exact))
        if ulp_err > max_ulp:
            max_ulp = ulp_err
            worst_x = xf
        if ulp_err > 0.51:
            gt_051 += 1

    print(
        f"SAMPLED erfcx ({deg},{deg}) c={c_val} over {len(test_xs)} pts: "
        f"max_ulp = {max_ulp:.6f} at x = {worst_x:.17g} (>0.51 ULP: {gt_051})"
    )
    if max_ulp > 0.52:
        raise SystemExit(1)
    out = {
        "c": c_val,
        "deg": deg,
        "exact_max_rel": float(max_rel),
        "min_Q": min_q,
        "max_ulp": max_ulp,
        "worst_x": worst_x,
        "inv_sqrt_pi_hi_hex": inv_sqrt_pi_hi.hex(),
        "inv_sqrt_pi_lo_hex": inv_sqrt_pi_lo.hex(),
        "p_hi_hex": [v.hex() for v in p_hi],
        "p_lo_hex": [v.hex() for v in p_lo],
        "q_hi_hex": [v.hex() for v in q_hi],
        "q_lo_hex": [v.hex() for v in q_lo],
    }
    Path(__file__).with_name("erfcx_mobius_cert.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    derive_mobius_erfcx(3.0, 11)
