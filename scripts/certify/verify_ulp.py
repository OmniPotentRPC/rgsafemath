#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "mpmath>=1.3",
# ]
# ///
# MIT License
# Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>
"""200-bit mpmath ULP verification harness for rgsafemath elementary kernels.

Audits:
  1. Existing `ln_reduced`, `ln_certified`, `ln1p_certified` parsed directly
     from `crates/rgsafemath-core/src/elem.rs` across 100,000+ points + edge cases.
  2. Proposed Sollya/Remez-certified `exp_certified`, `expm1_certified`,
     `atan_certified`, and `no_std` `half_minus_atan_over_pi` across 100,000+
     points + edge cases each, in BOTH hardware-FMA (`math.fma`) and non-FMA
     (Dekker `two_prod` + `exact_fma_ro`) binary64 arithmetic modes.
"""

from __future__ import annotations

import json
import math
import random
import re
import struct
import time
from pathlib import Path

import mpmath as mp

# 200+ bit ground truth precision (we use 210 bits for extra guard digits)
mp.mp.prec = 210

MIN_NORMAL = float.fromhex("0x1.0p-1022")
SUBNORMAL_ULP = mp.ldexp(mp.mpf(1), -1074)
F64_MAX = float.fromhex("0x1.fffffffffffffp+1023")
F64_MIN_SUBNORMAL = float.fromhex("0x0.0000000000001p-1022")


def f64_to_u64(x: float) -> int:
    return struct.unpack("<Q", struct.pack("<d", x))[0]


def u64_to_f64(bits: int) -> float:
    return struct.unpack("<d", struct.pack("<Q", bits))[0]


def next_up(x: float) -> float:
    return math.nextafter(x, math.inf)


def next_down(x: float) -> float:
    return math.nextafter(x, -math.inf)


def ulp_error(got: float, exact: mp.mpf) -> float:
    """IEEE-754 binary64 ULP error of `got` vs 210-bit `exact`."""
    if exact == 0:
        if got == 0.0:
            return 0.0
        return float(abs(mp.mpf(got)) / SUBNORMAL_ULP)
    a = abs(exact)
    if a < mp.mpf(MIN_NORMAL):
        u = SUBNORMAL_ULP
    else:
        # Exact binary exponent floor(log2(|exact|))
        _, exp = mp.frexp(a)
        # frexp returns m in [0.5, 1), exp such that a = m * 2^exp -> floor(log2(a)) = exp - 1
        u = mp.ldexp(mp.mpf(1), (exp - 1) - 52)
    return float(abs(mp.mpf(got) - exact) / u)


# ============================================================================
# IEEE-754 binary64 EFT helpers (mirroring crates/rgsafemath-core/src/eft.rs)
# ============================================================================


def two_sum(a: float, b: float) -> tuple[float, float]:
    s = a + b
    z = s - a
    e = (a - (s - z)) + (b - z)
    return s, e


def fast_two_sum(a: float, b: float) -> tuple[float, float]:
    s = a + b
    e = b - (s - a)
    return s, e


def veltkamp_split(a: float) -> tuple[float, float]:
    c = 134_217_729.0 * a
    hi = c - (c - a)
    return hi, a - hi


def two_prod_dekker(a: float, b: float) -> tuple[float, float]:
    p = a * b
    ah, al = veltkamp_split(a)
    bh, bl = veltkamp_split(b)
    e = ((ah * bh - p) + ah * bl + al * bh) + al * bl
    return p, e


def two_prod_fma(a: float, b: float) -> tuple[float, float]:
    p = a * b
    e = math.fma(a, b, -p)
    return p, e


def fma_op(a: float, b: float, c: float, use_fma: bool) -> float:
    return math.fma(a, b, c) if use_fma else (a * b + c)


def two_prod_op(a: float, b: float, use_fma: bool) -> tuple[float, float]:
    return two_prod_fma(a, b) if use_fma else two_prod_dekker(a, b)


# ============================================================================
# 1. Existing `elem.rs` ln_reduced / ln_certified / ln1p_certified parser
# ============================================================================


def parse_existing_elem_rs(elem_path: Path) -> tuple[list[list[float]], float, float]:
    text = elem_path.read_text(encoding="utf-8")
    m_hi = re.search(r"pub const LN2_HI: f64 = f64::from_bits\((0x[0-9a-fA-F_]+)\)", text)
    m_lo = re.search(r"pub const LN2_LO: f64 = f64::from_bits\((0x[0-9a-fA-F_]+)\)", text)
    assert m_hi and m_lo, "Could not parse LN2_HI / LN2_LO from elem.rs"
    ln2_hi = u64_to_f64(int(m_hi.group(1).replace("_", ""), 16))
    ln2_lo = u64_to_f64(int(m_lo.group(1).replace("_", ""), 16))

    m_tab = re.search(
        r"const LN_PANEL_COEFFS: \[\[u64; 9\]; 32\] = \[(.*?)\];", text, re.DOTALL
    )
    assert m_tab, "Could not parse LN_PANEL_COEFFS from elem.rs"
    hex_vals = re.findall(r"0x[0-9a-fA-F_]+", m_tab.group(1))
    assert len(hex_vals) == 32 * 9, f"Expected 288 coeffs, got {len(hex_vals)}"
    panels: list[list[float]] = []
    for k in range(32):
        row = [u64_to_f64(int(h.replace("_", ""), 16)) for h in hex_vals[k * 9 : (k + 1) * 9]]
        panels.append(row)
    return panels, ln2_hi, ln2_lo


def ln_reduced_rs(m: float, panels: list[list[float]], use_fma: bool = True) -> float:
    if m == 1.0:
        return 0.0
    panel = int((m - 1.0) * 32.0)
    if panel >= 32:
        panel = 31
    centre = 1.0 + (panel + 0.5) * (1.0 / 32.0)
    u = m - centre
    c = panels[panel]
    acc = c[8]
    for i in range(7, -1, -1):
        acc = fma_op(acc, u, c[i], use_fma)
    return acc


def ln1p_small_rs(t: float, use_fma: bool = True) -> float:
    f = t / (2.0 + t)
    w = f * f
    p = fma_op(1.0 / 13.0, w, 1.0 / 11.0, use_fma)
    p = fma_op(p, w, 1.0 / 9.0, use_fma)
    p = fma_op(p, w, 1.0 / 7.0, use_fma)
    p = fma_op(p, w, 1.0 / 5.0, use_fma)
    p = fma_op(p, w, 1.0 / 3.0, use_fma)
    c = fma_op(2.0 * f, w * p, 0.0, use_fma)
    h = 0.5 * t * t
    return t - h + f * (h + c)


def ln_certified_rs(
    x: float, panels: list[list[float]], ln2_hi: float, ln2_lo: float, use_fma: bool = True
) -> float:
    if math.isnan(x) or x < 0.0:
        return math.nan
    if x == 0.0:
        return -math.inf
    if math.isinf(x):
        return math.inf
    if x == 1.0:
        return 0.0
    if 0.9375 <= x <= 1.0625:
        return ln1p_small_rs(x - 1.0, use_fma)
    bits = f64_to_u64(x)
    biased = (bits >> 52) & 0x7FF
    if biased == 0:
        scaled = x * float(1 << 54)
        bits = f64_to_u64(scaled)
        biased = (bits >> 52) & 0x7FF
        exp = biased - 1023 - 54
    else:
        exp = biased - 1023
    m = u64_to_f64((bits & ((1 << 52) - 1)) | (1023 << 52))
    r = ln_reduced_rs(m, panels, use_fma)
    if exp == 0:
        return r
    kf = float(exp)
    hi, e_hi = two_prod_op(kf, ln2_hi, use_fma)
    lo = kf * ln2_lo + e_hi
    s, e = two_sum(hi, r)
    return s + (e + lo)


def ln1p_certified_rs(
    t: float, panels: list[list[float]], ln2_hi: float, ln2_lo: float, use_fma: bool = True
) -> float:
    if math.isnan(t) or t < -1.0:
        return math.nan
    if t == -1.0:
        return -math.inf
    if t == 0.0:
        return t
    if abs(t) <= 0.0625:
        return ln1p_small_rs(t, use_fma)
    u = 1.0 + t
    if math.isinf(u):
        return math.inf
    s, err = two_sum(1.0, t)
    return ln_certified_rs(s, panels, ln2_hi, ln2_lo, use_fma) + err / s


# ============================================================================
# 2. Proposed Sollya/Remez-certified kernels (exact mirror of Rust proposal)
# ============================================================================


class CertifiedKernels:
    def __init__(self, cert: dict, use_sollya_coeffs: bool = True):
        t = cert["tables"]
        self.inv_ln2_32 = u64_to_f64(int(t["INV_LN2_32"], 16))
        self.ln2_32_hi = u64_to_f64(int(t["LN2_32_HI"], 16))
        self.ln2_32_lo = u64_to_f64(int(t["LN2_32_LO"], 16))
        self.ln2_32_lo2 = u64_to_f64(int(t["LN2_32_LO2"], 16))
        self.pi_2_hi = u64_to_f64(int(t["PI_2_HI"], 16))
        self.pi_2_lo = u64_to_f64(int(t["PI_2_LO"], 16))
        self.frac_1_pi_hi = u64_to_f64(int(t["FRAC_1_PI_HI"], 16))
        self.frac_1_pi_lo = u64_to_f64(int(t["FRAC_1_PI_LO"], 16))
        self.exp2_hi = [u64_to_f64(int(h, 16)) for h in t["EXP2_TAB_HI"]]
        self.exp2_lo = [u64_to_f64(int(h, 16)) for h in t["EXP2_TAB_LO"]]
        self.atan_hi = [u64_to_f64(int(h, 16)) for h in t["ATAN_TAB_HI"]]
        self.atan_lo = [u64_to_f64(int(h, 16)) for h in t["ATAN_TAB_LO"]]

        if use_sollya_coeffs and "sollya_crosscheck" in cert:
            sc = cert["sollya_crosscheck"]
            self.exp6 = [u64_to_f64(int(h, 16)) for h in sc["exp_deg6_u64"]]
            self.expm1_7 = [u64_to_f64(int(h, 16)) for h in sc["expm1_deg7_u64"]]
            self.atan9 = [u64_to_f64(int(h, 16)) for h in sc["atan_deg9_u64"]]
        else:
            self.exp6 = [u64_to_f64(int(h, 16)) for h in cert["exp"]["deg6"]["coeffs_u64"]]
            self.expm1_7 = [u64_to_f64(int(h, 16)) for h in cert["exp"]["deg7"]["coeffs_u64"]]
            self.atan9 = [u64_to_f64(int(h, 16)) for h in cert["atan"]["coeffs_u64"]]

        # Exact overflow/underflow thresholds
        # ln(f64::MAX) = 709.782712893383973096... -> f64: 0x40862e42fefa39ef
        # ln(2^-1075)  = -745.13321910194120762... -> f64: 0xc0874910d52d3052
        self.exp_ovf = u64_to_f64(0x40862E42FEFA39EF)
        self.exp_udf = u64_to_f64(0xC0874910D52D3052)

    @staticmethod
    def _round_to_i64_no_std(z: float) -> int:
        # Exact IEEE round-to-nearest-even for |z| < 2^51 via magic constant 2^52 + 2^51
        MAGIC = 6755399441055744.0  # 1.5 * 2^52
        return int((z + MAGIC) - MAGIC)

    @staticmethod
    def _pow2(m: int) -> float:
        return u64_to_f64(((m + 1023) & 0x7FF) << 52)

    @staticmethod
    def _scale_pow2_exact_or_ro(hi: float, lo: float, m: int) -> float:
        """Scale positive (hi + lo) by 2^m with single rounding, eliminating
        double rounding across the entire subnormal range using exact bit-0
        tie-breaking for 1-bit shifts and Boldo-Melquiond round-to-odd for >=2-bit shifts.
        """
        s, e = fast_two_sum(hi, lo)
        u = f64_to_u64(s)
        biased = (u >> 52) & 0x7FF
        eff_m = (biased - 1023) + m

        if eff_m >= -1022:
            if m <= 1023 and m >= -1022:
                return s * u64_to_f64((m + 1023) << 52)
            # Split power-of-two scaling (both exact, zero rounding)
            half = m // 2
            s1 = u64_to_f64((half + 1023) << 52)
            s2 = u64_to_f64(((m - half) + 1023) << 52)
            return (s * s1) * s2

        # Subnormal output range: shift = -1022 - eff_m >= 1 mantissa bits dropped.
        shift = -1022 - eff_m
        if shift == 1:
            # Dropping exactly 1 bit (bit 0): round-to-nearest-even at 52 bits directly!
            if (u & 1) != 0:
                if e > 0.0:
                    u += 1
                elif e < 0.0:
                    u -= 1
                elif (u & 2) != 0:
                    u += 1
                else:
                    u -= 1
                s = u64_to_f64(u)
        elif shift <= 54:
            # Dropping >= 2 bits: Boldo-Melquiond round-to-odd at 53 bits guarantees
            # innocuous double rounding when scaling into subnormal range.
            if e != 0.0 and (u & 1) == 0:
                if e > 0.0:
                    u += 1
                else:
                    u -= 1
                s = u64_to_f64(u)
        else:
            return 0.0

        # Scale by 2^m so the final product performs exactly one subnormal rounding
        # (or zero for shift == 1).
        if m >= -1022:
            # 2^m is a normal exact power of two!
            return s * u64_to_f64((m + 1023) << 52)
        if m >= -1074:
            # 2^m is an exact subnormal power of two!
            return s * u64_to_f64(1 << (m + 1074))
        # m < -1074: shift s down by exact normal 2^(m + 1074) first, then multiply by 2^-1074
        rem_shift = m + 1074
        pre = u64_to_f64((rem_shift + 1023) << 52)
        return (s * pre) * u64_to_f64(1)

    def exp_certified(self, x: float, use_fma: bool = True) -> float:
        if math.isnan(x):
            return x
        if x > self.exp_ovf:
            return math.inf
        if x < self.exp_udf:
            return 0.0
        if abs(x) < 1.1102230246251565e-16:  # 2^-53
            return 1.0 + x

        k = self._round_to_i64_no_std(x * self.inv_ln2_32)
        kf = float(k)
        # Exact Cody-Waite reduction: kf * ln2_32_hi is BIT-EXACT in f64 (33+16 <= 53 bits)
        r_hi = x - kf * self.ln2_32_hi
        p_lo, p_lo_err = two_prod_op(kf, self.ln2_32_lo, use_fma)
        r, dr1 = two_sum(r_hi, -p_lo)
        dr = dr1 - (p_lo_err + kf * self.ln2_32_lo2)

        j = k & 31
        m = k >> 5
        th = self.exp2_hi[j]
        tl = self.exp2_lo[j]

        # Degree-6 minimax polynomial: exp(r) - 1 = r + r^2 * (c2 + r*(c3 + r*(c4 + r*(c5 + r*c6))))
        c2, c3, c4, c5, c6 = self.exp6
        q = fma_op(c6, r, c5, use_fma)
        q = fma_op(q, r, c4, use_fma)
        q = fma_op(q, r, c3, use_fma)
        q = fma_op(q, r, c2, use_fma)
        poly_hi = dr + (r * r) * q

        # Exact compensated product th * r eliminates double-rounding even without FMA
        pr_hi, pr_lo = two_prod_op(th, r, use_fma)
        s_hi, s_lo = fast_two_sum(th, pr_hi)
        delta = (s_lo + pr_lo) + (tl + th * poly_hi + tl * r)
        return self._scale_pow2_exact_or_ro(s_hi, delta, m)

    def expm1_certified(self, x: float, use_fma: bool = True) -> float:
        if math.isnan(x):
            return x
        if x == 0.0:
            return x  # preserves -0.0
        if x > self.exp_ovf:
            return math.inf
        if x < -39.0:
            return -1.0
        if abs(x) < 5.551115123125783e-17:  # 2^-54
            return x

        # Near zero (|x| <= ln(2)/64): direct degree-7 minimax with exact c2 = 0.5
        if abs(x) <= 0.010830424696249145:
            _, c3, c4, c5, c6, c7 = self.expm1_7
            h, h_lo = two_prod_op(0.5 * x, x, use_fma)
            q = fma_op(c7, x, c6, use_fma)
            q = fma_op(q, x, c5, use_fma)
            q = fma_op(q, x, c4, use_fma)
            q = fma_op(q, x, c3, use_fma)
            tail = h_lo + (x * x) * (x * q)
            s, e = two_sum(x, h)
            return s + (e + tail)

        # For x >= 45.0, exp(x) > 3.4e19 > 2^64, so subtracting 1 changes < 0.00025 ULP
        if x >= 45.0:
            return self.exp_certified(x, use_fma)

        k = self._round_to_i64_no_std(x * self.inv_ln2_32)
        kf = float(k)
        r_hi = x - kf * self.ln2_32_hi
        p_lo, p_lo_err = two_prod_op(kf, self.ln2_32_lo, use_fma)
        r, dr1 = two_sum(r_hi, -p_lo)
        dr = dr1 - (p_lo_err + kf * self.ln2_32_lo2)

        j = k & 31
        m = k >> 5
        scale = self._pow2(m)
        th = self.exp2_hi[j] * scale
        tl = self.exp2_lo[j] * scale

        c2, c3, c4, c5, c6 = self.exp6
        q = fma_op(c6, r, c5, use_fma)
        q = fma_op(q, r, c4, use_fma)
        q = fma_op(q, r, c3, use_fma)
        q = fma_op(q, r, c2, use_fma)
        poly_hi = dr + (r * r) * q

        # Exact compensated recombination: (th - 1) + th*r + tl + th*poly_hi + tl*r
        u_hi, u_lo = two_sum(th, -1.0)
        p_hi, p_lo2 = two_prod_op(th, r, use_fma)
        v_hi, v_lo = two_sum(u_hi, p_hi)
        # Note: u_lo + v_lo can be comparable when m <= -2 and u_hi = -1 -> sum carefully
        w_hi, w_lo = two_sum(u_lo, v_lo)
        rem = (w_lo + (p_lo2 + tl)) + (th * poly_hi + tl * r)
        s_hi, s_lo = two_sum(v_hi, w_hi)
        return s_hi + (s_lo + rem)

    def _atan_unit_hi_lo(self, x: float, use_fma: bool = True) -> tuple[float, float]:
        """Compute atan(x) for x in [0, 1] as a ~100-bit pair (hi, lo)."""
        c3, c5, c7, c9 = self.atan9
        if x <= 0.015625:  # 1/64
            w = x * x
            q = fma_op(c9, w, c7, use_fma)
            q = fma_op(q, w, c5, use_fma)
            q = fma_op(q, w, c3, use_fma)
            return x, (x * w) * q

        i = self._round_to_i64_no_std(x * 32.0)
        a = float(i) * (1.0 / 32.0)
        num = x - a  # exact by Sterbenz's Lemma
        p_hi, p_lo = two_prod_op(x, a, use_fma)
        d_hi, d_lo1 = two_sum(1.0, p_hi)
        d_lo = d_lo1 + p_lo
        t_hi = num / d_hi
        q_hi, q_lo = two_prod_op(t_hi, d_hi, use_fma)
        t_lo = (((num - q_hi) - q_lo) - t_hi * d_lo) / d_hi

        w = t_hi * t_hi
        q = fma_op(c9, w, c7, use_fma)
        q = fma_op(q, w, c5, use_fma)
        q = fma_op(q, w, c3, use_fma)
        poly_tail = (t_hi * w) * q

        s, e = two_sum(self.atan_hi[i], t_hi)
        lo = (e + self.atan_lo[i]) + (t_lo + poly_tail)
        return fast_two_sum(s, lo)

    def _atan_inv_hi_lo(self, x: float, use_fma: bool = True) -> tuple[float, float]:
        """Compute atan(1/x) for x > 1 as a ~100-bit pair (hi, lo)."""
        if x > 1.0e200:
            # 1/x < 1e-200: atan(1/x) = 1/x to > 1000 bits, avoid two_prod underflow
            return 1.0 / x, 0.0
        u_hi = 1.0 / x
        p_hi, p_lo = two_prod_op(u_hi, x, use_fma)
        u_lo = ((1.0 - p_hi) - p_lo) / x
        a_hi, a_lo = self._atan_unit_hi_lo(u_hi, use_fma)
        # First-order Taylor correction: atan(u_hi + u_lo) = atan(u_hi) + u_lo / (1 + u_hi^2)
        corr = u_lo / (1.0 + u_hi * u_hi)
        return two_sum(a_hi, a_lo + corr)

    def atan_certified(self, x: float, use_fma: bool = True) -> float:
        if math.isnan(x):
            return x
        if x == 0.0:
            return x  # preserves -0.0
        ax = abs(x)
        if ax < 1.0e-8:
            # For |x| < 1e-8, |x^3/3| < 3.3e-25 < 1e-8 ULP(|x|)
            return x if ax < 2.0e-10 else (x - (x * x) * (x * (1.0 / 3.0)))
        if math.isinf(ax) or ax > 1.0e18:
            return math.copysign(self.pi_2_hi, x)
        if ax <= 1.0:
            hi, lo = self._atan_unit_hi_lo(ax, use_fma)
            return math.copysign(hi + lo, x)
        a_hi, a_lo = self._atan_inv_hi_lo(ax, use_fma)
        w_hi, w_lo = two_sum(self.pi_2_hi, -a_hi)
        res = w_hi + (w_lo + (self.pi_2_lo - a_lo))
        return math.copysign(res, x)

    def _mul_hi_lo(
        self, a_hi: float, a_lo: float, b_hi: float, b_lo: float, use_fma: bool
    ) -> tuple[float, float]:
        p_hi, p_lo = two_prod_op(a_hi, b_hi, use_fma)
        lo = p_lo + (a_hi * b_lo + a_lo * b_hi)
        return two_sum(p_hi, lo)

    def half_minus_atan_over_pi(self, t: float, use_fma: bool = True) -> float:
        if math.isnan(t):
            return t
        if t == math.inf:
            return 0.0
        if t == -math.inf:
            return 1.0
        if t > 1.0:
            if t > 1.0e150:
                # Scale t down by 2^-512 so two_prod(q_s, t_s) never underflows,
                # then rescale result by 2^-512 with exact/round-to-odd subnormal handling.
                t_s = t * u64_to_f64((1023 - 512) << 52)
                q_s = self.frac_1_pi_hi / t_s
                p_hi, p_lo = two_prod_op(q_s, t_s, use_fma)
                rem_s = (((self.frac_1_pi_hi - p_hi) - p_lo) + self.frac_1_pi_lo) / t_s
                return self._scale_pow2_exact_or_ro(q_s, rem_s, -512)
            a_hi, a_lo = self._atan_inv_hi_lo(t, use_fma)
            p_hi, p_lo = self._mul_hi_lo(a_hi, a_lo, self.frac_1_pi_hi, self.frac_1_pi_lo, use_fma)
            return p_hi + p_lo
        if t < -1.0:
            if t < -1.0e18:
                return 1.0
            a_hi, a_lo = self._atan_inv_hi_lo(-t, use_fma)
            p_hi, p_lo = self._mul_hi_lo(a_hi, a_lo, self.frac_1_pi_hi, self.frac_1_pi_lo, use_fma)
            s_hi, s_lo = two_sum(1.0, -p_hi)
            return s_hi + (s_lo - p_lo)
        # |t| <= 1.0: 0.5 - atan(t)/pi
        if t == 0.0:
            return 0.5
        a_hi, a_lo = self._atan_unit_hi_lo(abs(t), use_fma)
        if t < 0.0:
            a_hi, a_lo = -a_hi, -a_lo
        p_hi, p_lo = self._mul_hi_lo(a_hi, a_lo, self.frac_1_pi_hi, self.frac_1_pi_lo, use_fma)
        s_hi, s_lo = two_sum(0.5, -p_hi)
        return s_hi + (s_lo - p_lo)


# ============================================================================
# Test point generators (100,000+ stratified + adversarial edge points each)
# ============================================================================


def gen_ln_reduced_points(rng: random.Random) -> list[float]:
    pts: list[float] = [1.0, next_up(1.0), next_down(2.0)]
    # Panel boundaries and midpoints + neighbors
    for k in range(32):
        b = 1.0 + k / 32.0
        c = 1.0 + (k + 0.5) / 32.0
        for p in (b, c):
            pts.extend([next_down(p), p, next_up(p)])
    # Filter to [1, 2)
    pts = [p for p in pts if 1.0 <= p < 2.0]
    # 100,000 uniform + panel-stratified random points
    for _ in range(100_000):
        pts.append(1.0 + rng.random())
    return pts


def gen_ln_certified_points(rng: random.Random) -> list[float]:
    pts: list[float] = [
        F64_MIN_SUBNORMAL,
        next_up(F64_MIN_SUBNORMAL),
        next_down(MIN_NORMAL),
        MIN_NORMAL,
        next_up(MIN_NORMAL),
        1e-310,
        1e-308,
        1e-300,
        0.5,
        next_down(0.9375),
        0.9375,
        next_up(0.9375),
        next_down(1.0),
        1.0,
        next_up(1.0),
        next_down(1.0625),
        1.0625,
        next_up(1.0625),
        2.0,
        math.e,
        1e100,
        1e300,
        F64_MAX,
    ]
    # Powers of 2 and neighbors
    for e in range(-1074, 1024, 13):
        v = math.ldexp(1.0, e)
        if v > 0.0 and math.isfinite(v):
            pts.extend([v, next_up(v)])
            d = next_down(v)
            if d > 0.0:
                pts.append(d)
    # 15,000 subnormals
    for _ in range(15_000):
        mant = rng.randint(1, (1 << 52) - 1)
        pts.append(u64_to_f64(mant))
    # 25,000 near 1.0 (spanning [0.9, 1.1] and ultra-close 1 ± 10^-k)
    for _ in range(15_000):
        pts.append(0.9 + 0.2 * rng.random())
    for _ in range(10_000):
        delta = math.ldexp(rng.random(), rng.randint(-52, -4))
        pts.append(1.0 + (delta if rng.random() < 0.5 else -delta))
    # 60,000 log-uniform across full normal range [2^-1022, 2^1023]
    for _ in range(60_000):
        e = rng.randint(-1022, 1023)
        m = 1.0 + rng.random()
        v = math.ldexp(m, e)
        if math.isfinite(v) and v > 0.0:
            pts.append(v)
    return pts


def gen_ln1p_points(rng: random.Random) -> list[float]:
    pts: list[float] = [
        -1.0 + 1e-15,
        -0.5,
        next_down(-0.0625),
        -0.0625,
        next_up(-0.0625),
        -F64_MIN_SUBNORMAL,
        0.0,
        F64_MIN_SUBNORMAL,
        next_down(0.0625),
        0.0625,
        next_up(0.0625),
        0.5,
        1.0,
        1e100,
        F64_MAX,
    ]
    # 30,000 small |t| <= 0.0625 across log scales
    for _ in range(30_000):
        e = rng.randint(-1074, -5)
        v = math.ldexp(1.0 + rng.random(), e)
        if rng.random() < 0.5:
            v = -v
        if abs(v) <= 0.0625:
            pts.append(v)
    # 20,000 near seams ±0.0625 and (-1, 0)
    for _ in range(20_000):
        pts.append(-0.999999 + 1.999999 * rng.random())
    # 50,000 positive up to F64_MAX
    for _ in range(50_000):
        e = rng.randint(-4, 1023)
        v = math.ldexp(1.0 + rng.random(), e)
        if math.isfinite(v):
            pts.append(v)
    return pts


def gen_exp_points(rng: random.Random) -> list[float]:
    ovf = u64_to_f64(0x40862E42FEFA39EF)
    udf = u64_to_f64(0xC0874910D52D3052)
    pts: list[float] = [
        udf,
        next_up(udf),
        -745.0,
        -708.3964185322641,  # ln(MIN_NORMAL)
        next_down(-708.3964185322641),
        next_up(-708.3964185322641),
        -1.0,
        -F64_MIN_SUBNORMAL,
        0.0,
        F64_MIN_SUBNORMAL,
        1.0,
        next_down(ovf),
        ovf,
    ]
    # Exact multiples and midpoints of ln(2)/32
    ln2_32 = math.log(2.0) / 32.0
    for k in range(-34400, 32768, 37):
        for offset in (0.0, 0.5):
            v = (k + offset) * ln2_32
            if udf <= v <= ovf:
                pts.extend([next_down(v), v, next_up(v)])
    # 20,000 in subnormal output zone [-745.133, -708.39]
    for _ in range(20_000):
        pts.append(rng.uniform(udf, -708.35))
    # 20,000 near zero (log-uniform exponents -1074..-5)
    for _ in range(20_000):
        e = rng.randint(-1074, -5)
        v = math.ldexp(1.0 + rng.random(), e)
        pts.append(v if rng.random() < 0.5 else -v)
    # 60,000 across full finite normal output range [-708.4, 709.78]
    for _ in range(60_000):
        pts.append(rng.uniform(-708.4, ovf))
    return pts


def gen_expm1_points(rng: random.Random) -> list[float]:
    ovf = u64_to_f64(0x40862E42FEFA39EF)
    seam = 0.010830424696249145
    neg54 = -54.0 * math.log(2.0)
    pts: list[float] = [
        -1000.0,
        -40.0,
        next_down(neg54),
        neg54,
        next_up(neg54),
        -1.0,
        next_down(-seam),
        -seam,
        next_up(-seam),
        -F64_MIN_SUBNORMAL,
        0.0,
        F64_MIN_SUBNORMAL,
        next_down(seam),
        seam,
        next_up(seam),
        1.0,
        44.999,
        45.0,
        45.001,
        ovf,
    ]
    # 30,000 in near-zero zone |x| <= seam (log-uniform down to subnormals)
    for _ in range(30_000):
        e = rng.randint(-1074, -7)
        v = math.ldexp(1.0 + rng.random(), e)
        if v <= seam:
            pts.append(v if rng.random() < 0.5 else -v)
    # 30,000 in critical recombination zone [-2.0, 2.0]
    for _ in range(30_000):
        pts.append(rng.uniform(-2.0, 2.0))
    # 15,000 around -54*ln(2) and [-45, -2]
    for _ in range(15_000):
        pts.append(rng.uniform(-45.0, -2.0))
    # 25,000 across [2.0, ovf]
    for _ in range(25_000):
        pts.append(rng.uniform(2.0, ovf))
    return pts


def gen_atan_points(rng: random.Random) -> list[float]:
    pts: list[float] = [
        -F64_MAX,
        -1e18,
        -1e15,
        -64.0,
        -next_up(1.0),
        -1.0,
        -next_down(1.0),
        -0.015625,
        -F64_MIN_SUBNORMAL,
        0.0,
        F64_MIN_SUBNORMAL,
        next_down(0.015625),
        0.015625,
        next_up(0.015625),
        next_down(1.0),
        1.0,
        next_up(1.0),
        64.0,
        1e15,
        1e18,
        F64_MAX,
    ]
    # Table nodes and midpoints
    for i in range(33):
        a = i / 32.0
        pts.extend([next_down(a), a, next_up(a)])
        if i < 32:
            m = (i + 0.5) / 32.0
            pts.extend([next_down(m), m, next_up(m)])
    # 20,000 small |x| <= 1/64
    for _ in range(20_000):
        e = rng.randint(-1074, -7)
        v = math.ldexp(1.0 + rng.random(), e)
        pts.append(v if rng.random() < 0.5 else -v)
    # 40,000 on [-1, 1]
    for _ in range(40_000):
        pts.append(rng.uniform(-1.0, 1.0))
    # 40,000 on |x| > 1 (log-uniform from 1 to 1e300)
    for _ in range(40_000):
        e = rng.randint(0, 1000)
        v = math.ldexp(1.0 + rng.random(), e)
        if math.isfinite(v):
            pts.append(v if rng.random() < 0.5 else -v)
    return pts


def gen_acat_points(rng: random.Random) -> list[float]:
    pts = gen_atan_points(rng)
    # Add extra extreme positive ACAT test statistics
    for exp10 in [5, 8, 12, 15, 20, 50, 100, 150, 200, 300]:
        base = 10.0**exp10
        pts.extend([base, 1.23456789 * base, 9.87654321 * base])
    return pts


def run_benchmark(
    name: str,
    pts: list[float],
    impl_fn,
    oracle_fn,
) -> dict:
    t0 = time.perf_counter()
    max_ulp = 0.0
    worst_x = 0.0
    worst_got = 0.0
    worst_exact = ""
    over_half = 0
    over_052 = 0
    over_1 = 0
    for x in pts:
        got = impl_fn(x)
        ex = oracle_fn(x)
        u = ulp_error(got, ex)
        if u > 0.5:
            over_half += 1
        if u > 0.52:
            over_052 += 1
        if u > 1.0:
            over_1 += 1
        if u > max_ulp:
            max_ulp = u
            worst_x = x
            worst_got = got
            worst_exact = mp.nstr(ex, 22)
    dt = time.perf_counter() - t0
    return {
        "name": name,
        "n_points": len(pts),
        "max_ulp": max_ulp,
        "worst_x": worst_x,
        "worst_x_hex": f"0x{f64_to_u64(worst_x):016x}",
        "worst_got": worst_got,
        "worst_exact": worst_exact,
        "count_gt_0.50_ulp": over_half,
        "count_gt_0.52_ulp": over_052,
        "count_gt_1.00_ulp": over_1,
        "elapsed_s": round(dt, 2),
    }


def main() -> int:
    script_dir = Path(__file__).resolve().parent
    repo_root = script_dir.parent.parent
    elem_path = repo_root / "crates/rgsafemath-core/src/elem.rs"
    cert_path = script_dir / "certificates.json"

    if not cert_path.exists():
        print("certificates.json not found; run remez_certify.py first.", file=sys.stderr)
        return 1

    cert = json.loads(cert_path.read_text(encoding="utf-8"))
    panels, ln2_hi, ln2_lo = parse_existing_elem_rs(elem_path)
    kernels_sollya = CertifiedKernels(cert, use_sollya_coeffs=True)
    kernels_remez = CertifiedKernels(cert, use_sollya_coeffs=False)

    rng = random.Random(20261214)

    # Pre-generate deterministic point sets (>= 100,000 points each)
    pts_ln_red = gen_ln_reduced_points(rng)
    pts_ln = gen_ln_certified_points(rng)
    pts_ln1p = gen_ln1p_points(rng)
    pts_exp = gen_exp_points(rng)
    pts_expm1 = gen_expm1_points(rng)
    pts_atan = gen_atan_points(rng)
    pts_acat = gen_acat_points(rng)

    mp_half = mp.mpf("0.5")
    mp_pi = mp.pi

    results = []

    # 1. Existing elem.rs audit (verbatim + diagnostic breakdown)
    results.append(
        run_benchmark(
            "existing::ln_reduced [1,2) ULP",
            pts_ln_red,
            lambda m: ln_reduced_rs(m, panels, True),
            lambda m: mp.log(mp.mpf(m)),
        )
    )
    pts_ln_red_core = [m for m in pts_ln_red if m >= 1.0625]
    results.append(
        run_benchmark(
            "existing::ln_reduced [1.0625,2) ULP",
            pts_ln_red_core,
            lambda m: ln_reduced_rs(m, panels, True),
            lambda m: mp.log(mp.mpf(m)),
        )
    )
    # Check max absolute error of existing ln_reduced against LN_POLY_ABS_BOUND = 6e-17
    max_abs_ln_red = max(
        float(abs(mp.mpf(ln_reduced_rs(m, panels, True)) - mp.log(mp.mpf(m))))
        for m in pts_ln_red
    )
    print(f"Audit: existing::ln_reduced max |err| on [1, 2) = {max_abs_ln_red:.4e} (bound 6.0e-17)")

    results.append(
        run_benchmark(
            "existing::ln_certified (verbatim, BUG)",
            pts_ln,
            lambda x: ln_certified_rs(x, panels, ln2_hi, ln2_lo, True),
            lambda x: mp.log(mp.mpf(x)),
        )
    )
    results.append(
        run_benchmark(
            "existing::ln1p_certified (verbatim, BUG)",
            pts_ln1p,
            lambda t: ln1p_certified_rs(t, panels, ln2_hi, ln2_lo, True),
            lambda t: mp.log1p(mp.mpf(t)),
        )
    )

    # Diagnostic: verify exact ULP of ln_certified / ln1p_certified if ln1p_small
    # fixes `t - h + f * (h + c)` -> `(t - h) + (f * h + c)` (where c = 2*f*w*p).
    def ln1p_small_fixed(t: float, use_fma: bool = True) -> float:
        f = t / (2.0 + t)
        w = f * f
        p = fma_op(1.0 / 13.0, w, 1.0 / 11.0, use_fma)
        p = fma_op(p, w, 1.0 / 9.0, use_fma)
        p = fma_op(p, w, 1.0 / 7.0, use_fma)
        p = fma_op(p, w, 1.0 / 5.0, use_fma)
        p = fma_op(p, w, 1.0 / 3.0, use_fma)
        c = (2.0 * f) * (w * p)
        h, h_lo = two_prod_op(0.5 * t, t, use_fma)
        s, e = two_sum(t, -h)
        return s + (e - h_lo + (f * h + c))

    def ln_certified_fixed(x: float) -> float:
        if 0.9375 <= x <= 1.0625:
            return ln1p_small_fixed(x - 1.0, True)
        return ln_certified_rs(x, panels, ln2_hi, ln2_lo, True)

    def ln1p_certified_fixed(t: float) -> float:
        if abs(t) <= 0.0625:
            return ln1p_small_fixed(t, True)
        s, err = two_sum(1.0, t)
        return ln_certified_fixed(s) + err / s

    results.append(
        run_benchmark(
            "fixed::ln_certified (ln1p_small fixed)",
            pts_ln,
            ln_certified_fixed,
            lambda x: mp.log(mp.mpf(x)),
        )
    )
    results.append(
        run_benchmark(
            "fixed::ln1p_certified (ln1p_small fixed)",
            pts_ln1p,
            ln1p_certified_fixed,
            lambda t: mp.log1p(mp.mpf(t)),
        )
    )

    # 2. Proposed kernels (FMA and non-FMA, Sollya coeffs)
    for mode_label, use_fma in [("FMA", True), ("non-FMA", False)]:
        results.append(
            run_benchmark(
                f"proposed::exp_certified ({mode_label})",
                pts_exp,
                lambda x, f=use_fma: kernels_sollya.exp_certified(x, f),
                lambda x: mp.exp(mp.mpf(x)),
            )
        )
        results.append(
            run_benchmark(
                f"proposed::expm1_certified ({mode_label})",
                pts_expm1,
                lambda x, f=use_fma: kernels_sollya.expm1_certified(x, f),
                lambda x: mp.expm1(mp.mpf(x)),
            )
        )
        results.append(
            run_benchmark(
                f"proposed::atan_certified ({mode_label})",
                pts_atan,
                lambda x, f=use_fma: kernels_sollya.atan_certified(x, f),
                lambda x: mp.atan(mp.mpf(x)),
            )
        )
        results.append(
            run_benchmark(
                f"proposed::half_minus_atan_over_pi ({mode_label})",
                pts_acat,
                lambda t, f=use_fma: kernels_sollya.half_minus_atan_over_pi(t, f),
                lambda t: mp.atan(mp.mpf(1) / mp.mpf(t)) / mp_pi
                if t > 1.0
                else (
                    mp.mpf(1) - mp.atan(mp.mpf(1) / mp.mpf(-t)) / mp_pi
                    if t < -1.0
                    else mp_half - mp.atan(mp.mpf(t)) / mp_pi
                ),
            )
        )

    # 3. Also verify pure-mpmath Remez fallback coeffs on 25,000 points each
    results.append(
        run_benchmark(
            "remez_fallback::exp_certified (FMA, 25k)",
            pts_exp[:25_000],
            lambda x: kernels_remez.exp_certified(x, True),
            lambda x: mp.exp(mp.mpf(x)),
        )
    )
    results.append(
        run_benchmark(
            "remez_fallback::expm1_certified (FMA, 25k)",
            pts_expm1[:25_000],
            lambda x: kernels_remez.expm1_certified(x, True),
            lambda x: mp.expm1(mp.mpf(x)),
        )
    )
    results.append(
        run_benchmark(
            "remez_fallback::atan_certified (FMA, 25k)",
            pts_atan[:25_000],
            lambda x: kernels_remez.atan_certified(x, True),
            lambda x: mp.atan(mp.mpf(x)),
        )
    )

    # Print formatted table
    print(f"{'Kernel':<46} {'N':>8} {'Max ULP':>10} {'>0.52':>7} {'>1.0':>6} {'Time':>6}")
    print("-" * 90)
    for r in results:
        print(
            f"{r['name']:<46} {r['n_points']:>8} {r['max_ulp']:>10.6f} "
            f"{r['count_gt_0.52_ulp']:>7} {r['count_gt_1.00_ulp']:>6} {r['elapsed_s']:>5.1f}s"
        )
        print(f"    worst x = {r['worst_x']!r} ({r['worst_x_hex']})")

    out_path = script_dir / "ulp_report.json"
    out_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"\nWrote ULP verification report: {out_path}")
    return 0


if __name__ == "__main__":
    import sys

    raise SystemExit(main())
