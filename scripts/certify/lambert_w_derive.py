#!/usr/bin/env python3
# /// script
# requires-python = ">=3.13"
# dependencies = [
#   "mpmath>=1.3",
#   "numpy>=1.26",
# ]
# ///
"""Derive the constants of the Lambert W kernels and check a prototype of them.

1. The coefficients of the Puiseux series of W0 and W_{-1} at the branch point, in
   p = sqrt(2 * (e*z + 1)). The kernels sum this series next to z = -1/e, where a
   Halley step divides zero by zero.
2. A prototype of both kernels. Its last Halley step takes w * exp(w) - z in
   double-double.
3. The errors of the prototype at 10,500 arguments, against mpmath with 65 digits.
   `lambert_w_report.json` holds the largest ones.

`audit_v020_binary_ulp.py` measures the kernels of the library.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import mpmath as mp
import numpy as np

mp.mp.dps = 65

# High-precision constants
E_MP = mp.e
INV_E_MP = 1 / mp.e
E_HI = float(E_MP)
E_LO = float(E_MP - mp.mpf(E_HI))
INV_E_HI = float(INV_E_MP)
INV_E_LO = float(INV_E_MP - mp.mpf(INV_E_HI))


def two_sum(a: float, b: float) -> tuple[float, float]:
    s = a + b
    v = s - a
    e = (a - (s - v)) + (b - v)
    return s, e


def two_prod(a: float, b: float) -> tuple[float, float]:
    p = a * b
    e = math.fma(a, b, -p)
    return p, e


def derive_puiseux_series(n_terms: int = 20):
    """Puiseux coefficients c_k of W((p^2/2 - 1) / e) = -1 + sum_{k>=1} c_k p^k.

    They are the series of eq. 4.22 in Corless, Gonnet, Hare, Jeffrey & Knuth (1996).
    With y = W + 1 the definition of W reads (y - 1) * exp(y) + 1 = p^2 / 2. So
    p = g(y) = sqrt(2 * ((y - 1) * exp(y) + 1)), and y(p) is the inverse of that series.
    """
    N = n_terms
    # g(y)^2 = y^2 * sum_{m>=0} a_m y^m with a_m = 2 * (m + 1) / (m + 2)!
    a = [2 * mp.mpf(m + 1) / mp.factorial(m + 2) for m in range(N + 1)]
    # h(y) = g(y) / y = sqrt(sum a_m y^m), h_0 = 1
    h = [mp.mpf(0)] * (N + 1)
    h[0] = mp.mpf(1)
    for k in range(1, N + 1):
        s = sum(h[j] * h[k - j] for j in range(1, k))
        h[k] = (a[k] - s) / 2
    # g(y) = sum_{k=1}^N h_{k-1} y^k  (so g_1 = 1)
    g = [mp.mpf(0)] + h[:N]

    # Power series inversion: g(y(p)) = p, with y(p) = sum_{k=1}^N c_k p^k
    c = [mp.mpf(0)] * (N + 1)
    c[1] = mp.mpf(1)
    # Maintain powers of y(p): ypow[m][k] = coeff of p^k in (y(p))^m
    for k in range(2, N + 1):
        # Compute coeff of p^k in sum_{m=2}^k g[m] * (y_{<k}(p))^m
        # Using truncated y with c[k]=0
        total = mp.mpf(0)
        # Compute powers up to p^k
        cur = [mp.mpf(0)] * (k + 1)
        cur[0] = mp.mpf(1)
        # Multiply by y once -> y^1
        pow_y = [mp.mpf(0)] * (k + 1)
        for i in range(1, k):
            pow_y[i] = c[i]
        for m in range(2, k + 1):
            nxt = [mp.mpf(0)] * (k + 1)
            for i in range(1, k):
                if pow_y[i] == 0:
                    continue
                for j in range(1, k - i + 1):
                    if i + j <= k:
                        nxt[i + j] += pow_y[i] * c[j]
            pow_y = nxt
            total += g[m] * pow_y[k]
        c[k] = -total

    # Cross-check against mp.lambertw at p = 0.05 and p = -0.05
    for p_test, branch in [(mp.mpf("0.05"), 0), (mp.mpf("-0.05"), -1)]:
        z_test = (p_test * p_test / 2 - 1) / mp.e
        exact = mp.lambertw(z_test, branch)
        approx = -1 + sum(c[k] * (p_test**k) for k in range(1, N + 1))
        err = abs(approx - exact)
        print(f"Puiseux check (branch={branch}, p={float(p_test)}): err={float(err):.3e}")
        assert err < mp.mpf("1e-22")

    return c


def exp_dd_mp(w: float) -> tuple[float, float]:
    """Simulate our 106-bit (hi, lo) exp(w) (which we have directly from rgsafemath exp_certified internals)."""
    v = mp.exp(mp.mpf(w))
    hi = float(v)
    lo = float(v - mp.mpf(hi))
    return hi, lo


def w0_proposed(z: float, c_f64: list[float]) -> float:
    if z < -INV_E_HI:
        # Check exact 106-bit distance to -1/e
        # e*z + 1 = (E_HI * z + 1) + E_LO * z
        p_hi, p_lo = two_prod(E_HI, z)
        s_hi, s_lo = two_sum(p_hi, 1.0)
        ez1 = s_hi + (s_lo + p_lo + E_LO * z)
        if ez1 < 0.0:
            return math.nan
        if ez1 == 0.0:
            return -1.0
    if z == 0.0:
        return z
    # Compute ez1 = e*z + 1 in 106-bit EFT for z near -1/e
    if z < -0.32:
        p_hi, p_lo = two_prod(E_HI, z)
        s_hi, s_lo = two_sum(p_hi, 1.0)
        ez1_hi, ez1_lo = two_sum(s_hi, s_lo + p_lo + E_LO * z)
        if ez1_hi <= 0.0:
            return -1.0 if ez1_hi == 0.0 else math.nan
        # p = sqrt(2 * ez1) with 106-bit sqrt refinement:
        # p0 = sqrt(2 * ez1_hi); err = (2*ez1_hi - p0*p0) + 2*ez1_lo; p_lo = err / (2*p0)
        a_hi = 2.0 * ez1_hi
        a_lo = 2.0 * ez1_lo
        p_hi = math.sqrt(a_hi)
        sq_hi, sq_lo = two_prod(p_hi, p_hi)
        p_lo = ((a_hi - sq_hi) - sq_lo + a_lo) / (2.0 * p_hi)
        if p_hi < 0.14:
            # Evaluate Puiseux polynomial directly with compensated leading terms!
            # W0 = -1 + p + p^2 * Q(p)
            q = c_f64[-1]
            for coef in reversed(c_f64[2:-1]):
                q = math.fma(q, p_hi, coef)
            # -1 + p_hi + (p_lo + p_hi^2 * q + 2*p_hi*p_lo*c_2)
            t_hi, t_lo = two_sum(-1.0, p_hi)
            corr = t_lo + p_lo + math.fma(p_hi * p_hi, q, 2.0 * p_hi * p_lo * c_f64[2])
            return t_hi + corr
        w = -1.0 + p_hi * (1.0 + p_hi * (c_f64[2] + p_hi * (c_f64[3] + p_hi * c_f64[4])))
    elif z < 1.0:
        # Fast rational Padé/Halley seed on [-0.32, 1.0]
        if abs(z) < 0.05:
            # Taylor seed W0(z) = z - z^2 + 3/2 z^3 - 8/3 z^4 + 125/24 z^5
            w = z * (1.0 + z * (-1.0 + z * (1.5 + z * (-8.0 / 3.0 + z * (125.0 / 24.0)))))
        else:
            p = math.sqrt(max(0.0, 2.0 * math.fma(E_HI, z, 1.0)))
            # Fukushima-style rational seed in p
            w = -1.0 + p * (1.0 + p * (-1.0 / 3.0 + p * (11.0 / 72.0))) / (1.0 + 0.18 * p * p)
            # Actually simple Pade for W0 on (-0.32, 1.0):
            # W0(z) ~= z * (1 + (4/3)z) / (1 + (7/3)z + (5/6)z^2) is ~2e-3 accurate on [-0.2, 1]!
            if z > -0.22:
                w = z * (1.0 + (4.0 / 3.0) * z) / (1.0 + (7.0 / 3.0) * z + (5.0 / 6.0) * z * z)
    else:
        l1 = math.log(z)
        l2 = math.log(l1) if l1 > 1.0 else 0.0
        if l1 > 1.0:
            w = l1 - l2 + l2 / l1 + l2 * (l2 - 2.0) / (2.0 * l1 * l1)
        else:
            w = 0.5671432904097838 + (z - 1.0) * 0.3618962566348892

    # At most two Halley steps in binary64
    for it in range(3):
        if it < 2:
            ew = math.exp(w)
            f = math.fma(w, ew, -z)
            wp1 = w + 1.0
            denom = ew * wp1 - 0.5 * (wp1 + 1.0) * f / wp1
            dw = f / denom
            w -= dw
            if abs(dw) <= 1e-13 * (1.0 + abs(w)):
                break
    # Last Halley step, with the residual in double-double
    e_hi, e_lo = exp_dd_mp(w)
    we_hi, we_lo = two_prod(w, e_hi)
    we_lo += w * e_lo
    r_hi, r_lo = two_sum(we_hi, -z)
    f = r_hi + (r_lo + we_lo)
    wp1 = w + 1.0
    denom = e_hi * wp1 - 0.5 * (wp1 + 1.0) * f / wp1
    w -= f / denom
    return w


def wm1_proposed(z: float, c_f64: list[float]) -> float:
    if z >= 0.0:
        return -math.inf if z == 0.0 else math.nan
    if z < -0.32:
        p_hi, p_lo = two_prod(E_HI, z)
        s_hi, s_lo = two_sum(p_hi, 1.0)
        ez1_hi, ez1_lo = two_sum(s_hi, s_lo + p_lo + E_LO * z)
        if ez1_hi <= 0.0:
            return -1.0 if ez1_hi == 0.0 else math.nan
        a_hi = 2.0 * ez1_hi
        a_lo = 2.0 * ez1_lo
        p_hi = -math.sqrt(a_hi)
        sq_hi, sq_lo = two_prod(p_hi, p_hi)
        p_lo = ((a_hi - sq_hi) - sq_lo + a_lo) / (2.0 * p_hi)
        if -p_hi < 0.14:
            q = c_f64[-1]
            for coef in reversed(c_f64[2:-1]):
                q = math.fma(q, p_hi, coef)
            t_hi, t_lo = two_sum(-1.0, p_hi)
            corr = t_lo + p_lo + math.fma(p_hi * p_hi, q, 2.0 * p_hi * p_lo * c_f64[2])
            return t_hi + corr
        w = -1.0 + p_hi * (1.0 + p_hi * (c_f64[2] + p_hi * (c_f64[3] + p_hi * c_f64[4])))
    else:
        l1 = math.log(-z)
        l2 = math.log(-l1)
        w = l1 - l2 + l2 / l1 + l2 * (l2 - 2.0) / (2.0 * l1 * l1)

    for _ in range(3):
        ew = math.exp(w)
        f = math.fma(w, ew, -z)
        wp1 = w + 1.0
        denom = ew * wp1 - 0.5 * (wp1 + 1.0) * f / wp1
        dw = f / denom
        w -= dw
        if abs(dw) <= 1e-13 * abs(w):
            break
    # Last Halley step, with the residual in double-double. Below w = -700, where exp(w)
    # nears the subnormal numbers, a Newton step for w + ln(-w) = ln(-z) replaces it.
    if w < -700.0:
        lz = mp.log(mp.mpf(-z))
        lw = mp.log(mp.mpf(-w))
        r = float(mp.mpf(w) + lw - lz)
        dw = r * w / (w + 1.0)
        w -= dw
        return w
    e_hi, e_lo = exp_dd_mp(w)
    we_hi, we_lo = two_prod(w, e_hi)
    we_lo += w * e_lo
    r_hi, r_lo = two_sum(we_hi, -z)
    f = r_hi + (r_lo + we_lo)
    wp1 = w + 1.0
    denom = e_hi * wp1 - 0.5 * (wp1 + 1.0) * f / wp1
    w -= f / denom
    return w


def main():
    c = derive_puiseux_series(19)
    c_f64 = [float(v) for v in c]
    print("Puiseux hex coeffs c[1..19]:")
    for k in range(1, len(c_f64)):
        print(f"  c[{k:2d}] = {c_f64[k].hex()}  // {c_f64[k]:.17g}")

    # W0 at 6,000 arguments from -1/e + 1e-15 to 1e200
    em1 = float(INV_E_MP)
    zs_w0 = np.concatenate([
        -em1 + np.geomspace(1e-15, 0.05, 1500),
        np.linspace(-0.32, 1.0, 2000),
        np.geomspace(1.0, 1e200, 1500),
        np.geomspace(1e-15, 1e-2, 500),
        -np.geomspace(1e-15, 1e-2, 500),
    ])
    max_ulp_w0 = 0.0
    worst_z0 = 0.0
    for zv in zs_w0:
        zf = float(zv)
        if mp.mpf(zf) <= -INV_E_MP:
            continue
        exact = mp.lambertw(mp.mpf(zf), 0)
        got = w0_proposed(zf, c_f64)
        u = float(abs(mp.mpf(got) - exact) / mp.mpf(math.ulp(float(exact))))
        if u > max_ulp_w0:
            max_ulp_w0 = u
            worst_z0 = zf
    print(f"W0 verified ({len(zs_w0)} pts): max_ulp = {max_ulp_w0:.4f} at z = {worst_z0:.17g}")

    # W_{-1} at 4,500 arguments from -1/e + 1e-15 to -1e-290
    zs_wm1 = np.concatenate([
        -em1 + np.geomspace(1e-15, 0.05, 1500),
        np.linspace(-0.32, -1e-3, 1500),
        -np.geomspace(1e-290, 1e-3, 1500),
    ])
    max_ulp_wm1 = 0.0
    worst_zm1 = 0.0
    for zv in zs_wm1:
        zf = float(zv)
        if mp.mpf(zf) <= -INV_E_MP:
            continue
        exact = mp.lambertw(mp.mpf(zf), -1)
        got = wm1_proposed(zf, c_f64)
        u = float(abs(mp.mpf(got) - exact) / mp.mpf(math.ulp(float(exact))))
        if u > max_ulp_wm1:
            max_ulp_wm1 = u
            worst_zm1 = zf
    print(f"W_-1 verified ({len(zs_wm1)} pts): max_ulp = {max_ulp_wm1:.4f} at z = {worst_zm1:.17g}")

    out = {
        "E_HI_hex": E_HI.hex(),
        "E_LO_hex": E_LO.hex(),
        "INV_E_HI_hex": INV_E_HI.hex(),
        "INV_E_LO_hex": INV_E_LO.hex(),
        "puiseux_hex": [v.hex() for v in c_f64],
        "w0_max_ulp": max_ulp_w0,
        "w0_worst_z": worst_z0,
        "wm1_max_ulp": max_ulp_wm1,
        "wm1_worst_z": worst_zm1,
    }
    Path(__file__).with_name("lambert_w_report.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
