#!/usr/bin/env python3
# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "mpmath>=1.3",
#   "numpy>=1.26",
# ]
# ///
"""Derive the quotients of two polynomials that `erfcx_certified` and
`erfcx_deriv_certified` evaluate for x > 0.

With t = (x - 3) / (x + 3) in [-1, 1], P(t) / Q(t) approximates

- (x + 3) * erfcx(x) with polynomials of degree 11, for `erfcx_mobius_cert.json`,
- -(x + 3)^2 * erfcx'(x) with polynomials of degree 12, for `erfcx_deriv_mobius_cert.json`, and
- (x + 3) * erfcx(x) with degree 18 to resolve close roundings of erf and erfc.

Neither function has a zero, and both have a finite limit at each end. A
Chebyshev-Lawson fit in 70-digit arithmetic (100 for degree 18) gives the coefficients, each as a sum of two
binary64 numbers.

The script reports the least value of |Q| on [-1, 1] and evaluates each quotient in
double-double at 12,507 arguments. It fails if an error exceeds 0.52 ULP. The JSON files
hold the coefficients, the relative error of the fit, and the largest error of the
evaluation. `audit_v020_binary_ulp.py` measures the kernels of the library.
"""

from __future__ import annotations

import ctypes
import json
import math
import struct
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


def slope_ref(x):
    """-erfcx'(x). Below 200 the two terms agree in up to five digits, and from there on the
    asymptotic series has more digits than the working precision."""
    x = mp.mpf(x)
    if x < 200:
        with mp.extradps(10):
            return 2 / mp.sqrt(mp.pi) - 2 * x * erfcx_mp(x)
    term = total = mp.mpf(1)
    for m in range(1, 40):
        term *= -mp.mpf(2 * m + 1) / (2 * x * x)
        total += term
    return total / (mp.sqrt(mp.pi) * x * x)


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


def derive(c_val: float, deg: int, power: int, exact, ends, name: str):
    """Fit g(t) = (x + c)^power * exact(x), with `ends` for its values at t = -1 and 1."""
    c = mp.mpf(c_val)
    inv_sqrt_pi = 1 / mp.sqrt(mp.pi)

    def g_exact(t):
        if abs(t) == 1:
            return ends[int(t > 0)]
        x = c * (1 + t) / (1 - t)
        return (x + c) ** power * exact(x)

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
        for root in mp.polyroots(list(reversed(deriv)), maxsteps=500, extraprec=128):
            if root.imag == 0 and -1 <= root.real <= 1:
                crit.append(root.real)
    min_q = float(
        min(sum(q_mono[k] * (t**k) for k in range(deg + 1)) for t in crit)
    )
    if min_q <= 0:
        raise ValueError("denominator has a zero in [-1, 1]")
    print(f"Mobius ({deg},{deg}) c={c_val}: exact max_rel={float(max_rel):.3e}, min Q(t)={min_q:.4f}")

    # Each coefficient as a sum of two binary64 numbers
    p_hi = [float(v) for v in p_mono]
    p_lo = [float(v - mp.mpf(h)) for v, h in zip(p_mono, p_hi)]
    q_hi = [float(v) for v in q_mono]
    q_lo = [float(v - mp.mpf(h)) for v, h in zip(q_mono, q_hi)]

    inv_sqrt_pi_hi = float(inv_sqrt_pi)
    inv_sqrt_pi_lo = float(inv_sqrt_pi - mp.mpf(inv_sqrt_pi_hi))

    def eval_quotient(x: float) -> float:
        if x > 1e15:
            # First term of the asymptotic series
            res = inv_sqrt_pi_hi, inv_sqrt_pi_lo
            for _ in range(power):
                res = dd_div(res, (x, 0.0))
            return res[0] + res[1]
        # Exact (x - c) and (x + c) as double-doubles
        num = two_sum(x, -c_val)
        den = two_sum(x, c_val)
        t = dd_div(num, den)

        # P(t) and Q(t) in double-double
        pv = (p_hi[-1], p_lo[-1])
        qv = (q_hi[-1], q_lo[-1])
        for k in range(deg - 1, -1, -1):
            pv = dd_add(dd_mul(pv, t), (p_hi[k], p_lo[k]))
            qv = dd_add(dd_mul(qv, t), (q_hi[k], q_lo[k]))
        res = dd_div(pv, qv)
        for _ in range(power):
            res = dd_div(res, den)
        return res[0] + res[1]

    # Sampled grid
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
        want = exact(xf)
        got = eval_quotient(xf)
        ulp_err = float(abs(mp.mpf(got) - want) / ulp_f64(want))
        if ulp_err > max_ulp:
            max_ulp = ulp_err
            worst_x = xf
        if ulp_err > 0.51:
            gt_051 += 1

    print(
        f"SAMPLED {name} ({deg},{deg}) c={c_val} over {len(test_xs)} pts: "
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
    payload = json.dumps(out, indent=2)
    if name == "erfcx_fine":
        write_refinement(out)
        payload += "\n"
    Path(__file__).with_name(f"{name}_mobius_cert.json").write_text(payload)


def write_refinement(fit: dict) -> None:
    """Write the split coefficients as raw bits so every target loads the same values."""

    def bits(x: str) -> str:
        word = int.from_bytes(struct.pack(">d", float.fromhex(x)), "big")
        return f"0x{word:019_x}"

    path = Path(__file__).resolve().parents[2] / "crates/rgsafemath-core/src/special/erfcx_fine.rs"
    lines = [
        "// MIT License",
        "// Copyright (c) 2026 Rohit Goswami",
        "",
        "// Coefficients from scripts/certify/erfcx_mobius_certify.py, in ascending order.",
    ]
    for label in ("p", "q"):
        hi, lo = fit[f"{label}_hi_hex"], fit[f"{label}_lo_hex"]
        lines.extend(("", f"pub(super) const {label.upper()}: [(u64, u64); {len(hi)}] = ["))
        lines.extend(f"    ({bits(h)}, {bits(l)})," for h, l in zip(hi, lo, strict=True))
        lines.append("];")
    path.write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    limit = 1 / mp.sqrt(mp.pi)
    derive(3.0, 11, 1, erfcx_ref, (mp.mpf(3), limit), "erfcx")
    derive(3.0, 12, 2, slope_ref, (18 * limit, limit), "erfcx_deriv")
    with mp.workdps(100):
        limit = 1 / mp.sqrt(mp.pi)
        derive(3.0, 18, 1, erfcx_ref, (mp.mpf(3), limit), "erfcx_fine")
