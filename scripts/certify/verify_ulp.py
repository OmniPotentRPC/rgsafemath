#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.13"
# dependencies = [
#     "mpmath>=1.3",
# ]
# ///
# MIT License
# Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>
"""256-bit mpmath accuracy audit of the elementary kernels of rgsafemath.

The report has one row per kernel and point set. The prefix of the name says what ran:

  elem::            a Python mirror of `crates/rgsafemath-core/src/elem.rs`, with the
                    logarithm table and constants parsed from that file and the other
                    coefficients from `certificates.json`
  binary::          the compiled library (`--lib`) through the C ABI
  remez_fallback::  the mirror with the coefficients of the mpmath Remez exchange, a
                    cross-check of the Sollya coefficients that ship

Each kernel runs on 100,000 or more grid and random points, and the library also runs
on the inputs in `hard_cases.json`, where `sweep_hard_cases.c` found its largest errors.

Exits with status 1 when a shipped kernel exceeds its `max_ulp` in `hard_cases.json`, or
when the library and the mirror return different bits. Needs Python 3.13 or newer, for
`math.fma`.
"""

from __future__ import annotations

import argparse
import ctypes
import json
import math
import random
import re
import struct
import sys
import time
from pathlib import Path

import mpmath as mp
from hard_case_oracles import EXACT, hard_cases, nearest, ulp_error

MIN_NORMAL = float.fromhex("0x1.0p-1022")
F64_MAX = float.fromhex("0x1.fffffffffffffp+1023")
F64_MIN_SUBNORMAL = float.fromhex("0x0.0000000000001p-1022")
MASK64 = (1 << 64) - 1


def f64_to_u64(x: float) -> int:
    return struct.unpack("<Q", struct.pack("<d", x))[0]


def u64_to_f64(bits: int) -> float:
    return struct.unpack("<d", struct.pack("<Q", bits))[0]


def next_up(x: float) -> float:
    return math.nextafter(x, math.inf)


def next_down(x: float) -> float:
    return math.nextafter(x, -math.inf)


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


def two_prod(a: float, b: float) -> tuple[float, float]:
    p = a * b
    return p, math.fma(a, b, -p)


# ============================================================================
# 1. Table-driven logarithms of elem.rs
# ============================================================================


class LogKernels:
    """`ln_certified` and `ln1p_certified` with the table that elem.rs holds."""

    def __init__(self, elem_path: Path):
        text = elem_path.read_text(encoding="utf-8")

        def constant(name: str) -> float:
            m = re.search(rf"const {name}: f64 = f64::from_bits\((0x[0-9a-f_]+)\);", text)
            if m is None:
                raise SystemExit(f"no constant {name} in {elem_path}")
            return u64_to_f64(int(m.group(1), 16))

        self.ln2_hi = constant("LN2_42_HI")
        self.ln2_lo = constant("LN2_42_LO")
        body = re.search(
            r"static LN_TABLE: \[\(f64, u64, u64\); 128\] = \[(.*?)\n\];", text, re.DOTALL
        )
        if body is None:
            raise SystemExit(f"no LN_TABLE in {elem_path}")
        self.table = [
            (float(inv), u64_to_f64(int(hi, 16)), u64_to_f64(int(lo, 16)))
            for inv, hi, lo in re.findall(
                r"\(([0-9.]+), (0x[0-9a-f_]+), (0x[0-9a-f_]+)\),", body.group(1)
            )
        ]
        if len(self.table) != 128:
            raise SystemExit(f"LN_TABLE holds {len(self.table)} entries, not 128")

    @staticmethod
    def _tail(t_hi: float, t_lo: float, r: float) -> tuple[float, float]:
        s, s_lo = fast_two_sum(t_hi, r)
        w = r * 134_217_728.0
        rh = (r + w) - w
        rl = r - rh
        h = 0.5 * rh * rh
        h_lo = 0.5 * rl * (rh + r)
        hi = s - h
        e = (s - hi) - h
        r2 = r * r
        p = ((1.0 / 3.0 - r * 0.25) + r2 * (0.2 - r * (1.0 / 6.0))) + (r2 * r2) * (
            (1.0 / 7.0 - r * 0.125) + r2 * (1.0 / 9.0 - r * 0.1)
        )
        return hi, ((s_lo + e) - h_lo) + (t_lo + (r * r2) * p)

    def _ln_dd(self, x: float) -> tuple[float, float]:
        ix = f64_to_u64(x)
        k = 0
        if ix < 0x0010_0000_0000_0000:
            ix = f64_to_u64(x * 18_014_398_509_481_984.0)
            k = -54
        tmp = (ix - 0x3FE6_0000_0000_0000) & MASK64
        k += (tmp - ((tmp >> 63) << 64)) >> 52
        iz = (ix - (tmp & 0xFFF0_0000_0000_0000)) & MASK64
        inv, l_hi, l_lo = self.table[(tmp >> 45) & 127]
        z = u64_to_f64(iz)
        zh = u64_to_f64(iz & 0xFFFF_FFFF_F800_0000)
        r = (zh * inv - 1.0) + (z - zh) * inv
        kf = float(k)
        return self._tail(kf * self.ln2_hi + l_hi, kf * self.ln2_lo + l_lo, r)

    def ln_certified(self, x: float) -> float:
        if math.isnan(x) or x < 0.0:
            return math.nan
        if x == 0.0:
            return -math.inf
        if math.isinf(x):
            return math.inf
        hi, lo = self._ln_dd(x)
        y = hi + lo
        rest = lo - (y - hi)
        margin = 1.0 / (1.0 - 18_014_398_509_481_984.0 * 3.0e-20)
        if y + rest * margin == y:
            return y
        with mp.workprec(256):
            return nearest(EXACT["ln_certified"](mp.mpf(x)))

    def ln1p_certified(self, t: float) -> float:
        if math.isnan(t) or t < -1.0:
            return math.nan
        if t == -1.0:
            return -math.inf
        if t == 0.0 or t == math.inf:
            return t
        if abs(t) < 0.0078125:
            hi, lo = self._tail(0.0, 0.0, t)
        else:
            s, s_lo = two_sum(1.0, t)
            hi, lo = self._ln_dd(s)
            lo += s_lo / s
        return hi + lo


# ============================================================================
# 2. Kernels on the Sollya or Remez coefficients of certificates.json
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
            self.expm1_7 = [u64_to_f64(int(h, 16)) for h in sc["expm1_deg7_u64"]]
            self.atan9 = [u64_to_f64(int(h, 16)) for h in sc["atan_deg9_u64"]]
        else:
            self.expm1_7 = [u64_to_f64(int(h, 16)) for h in cert["exp"]["deg7"]["coeffs_u64"]]
            self.atan9 = [u64_to_f64(int(h, 16)) for h in cert["atan"]["coeffs_u64"]]

        # Exact overflow/underflow thresholds
        # ln(f64::MAX) = 709.782712893383973096... -> f64: 0x40862e42fefa39ef
        # ln(2^-1075)  = -745.13321910194120762... -> f64: 0xc0874910d52d3052
        self.exp_ovf = u64_to_f64(0x40862E42FEFA39EF)
        self.exp_udf = u64_to_f64(0xC0874910D52D3052)
        self.exp_normal = u64_to_f64(0xC086232BDD7ABCD2)

    @staticmethod
    def _round_to_i64(z: float) -> int:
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

    def _exp_remainder(self, x: float) -> tuple[int, float, float]:
        shift = 1.5 * 2**52
        kf = math.fma(x, self.inv_ln2_32, shift) - shift
        k = int(kf)
        rh = math.fma(-kf, self.ln2_32_hi, x)
        r = math.fma(-kf, self.ln2_32_lo, rh)
        dr = math.fma(-kf, self.ln2_32_lo2, math.fma(-kf, self.ln2_32_lo, rh - r))
        return k, r, dr

    @staticmethod
    def _exp_series(r: float, dr: float) -> tuple[float, float]:
        """Accumulate the degree-twelve series with a low word at each step."""
        hi, lo = 1.0, 0.0
        for j in range(12, 1, -1):
            p, e = two_prod(hi, r)
            v, tail = fast_two_sum(p, e + math.fma(hi, dr, lo * r))
            inv = 1.0 / j
            q = v * inv
            dq = (math.fma(-q, float(j), v) + tail) * inv
            a, b = fast_two_sum(1.0, q)
            hi, lo = fast_two_sum(a, b + dq)
        p, e = two_prod(hi, r)
        return fast_two_sum(p, e + math.fma(hi, dr, lo * r))

    def _exp_close(self, r: float, dr: float, th: float, tl: float) -> tuple[float, float]:
        u, v = self._exp_series(r, dr)
        a, b = fast_two_sum(1.0, u)
        hi, lo = fast_two_sum(a, b + v)
        p, e = two_prod(th, hi)
        return fast_two_sum(p, e + math.fma(th, lo, tl * hi))

    def _exp_window(
        self, r: float, dr: float, th: float, tl: float, eps: float
    ) -> tuple[float, float]:
        _, c3, c4, c5, c6, c7 = self.expm1_7
        rr = r * r
        q76 = math.fma(c7, r, c6)
        q54 = math.fma(c5, r, c4)
        q = math.fma(math.fma(q76, rr, q54), r, c3)
        poly = math.fma(rr, math.fma(q, r, 0.5), dr)
        hi = math.fma(th, r, th)
        lo = math.fma(th, r, th - hi) + math.fma(th, poly, math.fma(tl, r, tl))
        return hi + (lo - eps), hi + (lo + eps)

    def exp_certified(self, x: float) -> float:
        if math.isnan(x):
            return x
        if x > self.exp_ovf:
            return math.inf
        if x < self.exp_udf:
            return 0.0

        k, r, dr = self._exp_remainder(x)
        th, tl = self.exp2_hi[k & 31], self.exp2_lo[k & 31]

        tiny = x < self.exp_normal
        if not tiny:
            left, right = self._exp_window(r, dr, th, tl, 2.0**-63)
            if left == right:
                return self._scale_pow2_exact_or_ro(left, 0.0, k >> 5)

        p, p_lo = self._exp_polynomial(r, dr)
        m, m_lo = self._exp_correction(th, tl, p, p_lo)
        s, s_lo = fast_two_sum(th, m)
        hi, lo = fast_two_sum(s, s_lo + (m_lo + tl))
        eps = 2.0**-68
        close = abs(lo) <= eps if tiny else hi + (lo - eps) != hi + (lo + eps)
        if close:
            with mp.workprec(256):
                return nearest(EXACT["exp_certified"](mp.mpf(x)))
        return self._scale_pow2_exact_or_ro(hi, lo, k >> 5)

    def _exp_polynomial(self, r: float, dr: float) -> tuple[float, float]:
        _, c3, c4, c5, c6, c7 = self.expm1_7
        q = math.fma(c7, r, c6)
        q = math.fma(q, r, c5)
        q = math.fma(q, r, c4)
        q = math.fma(q, r, c3)
        h, h_lo = two_prod(0.5 * r, r)
        p, p_err = fast_two_sum(r, h)
        p_lo = p_err + ((h_lo + (r * r) * (r * q)) + (dr + dr * r))

        return p, p_lo

    @staticmethod
    def _exp_correction(t: float, t_lo: float, p: float, p_lo: float) -> tuple[float, float]:
        m, m_err = two_prod(t, p)
        return m, m_err + (t * p_lo + t_lo * p)

    @staticmethod
    def _expm1_assemble(t: float, t_lo: float, m: float, m_lo: float) -> tuple[float, float]:
        u, u_lo = two_sum(t, -1.0)
        v, v_lo = two_sum(u, m)
        return fast_two_sum(v, v_lo + (u_lo + (m_lo + t_lo)))

    @staticmethod
    def _expm1_small(x: float) -> tuple[float, float]:
        h, dh = two_prod(0.5 * x, x)
        xx = h + h
        q109 = math.fma(1.0 / 3_628_800, x, 1.0 / 362_880)
        q87 = math.fma(1.0 / 40_320, x, 1.0 / 5040)
        q65 = math.fma(1.0 / 720, x, 1.0 / 120)
        q4 = math.fma(math.fma(math.fma(q109, xx, q87), xx, q65), x, 1.0 / 24)
        u, du = two_prod(x, 1.0 / 6)
        tail = du + math.fma(xx, q4, u * 2.0**-54)
        c, dc = two_prod(xx, u)
        dc += math.fma(xx, tail, (dh + dh) * u)
        s, ds = fast_two_sum(x, h)
        p, dp = fast_two_sum(s, c)
        return fast_two_sum(p, dp + (ds + (dh + dc)))

    def expm1_certified(self, x: float) -> float:
        if math.isnan(x) or x == 0.0:
            return x  # preserves -0.0
        if x > self.exp_ovf:
            return math.inf
        if x < -39.0:
            return -1.0
        if abs(x) < 5.551115123125783e-17:  # 2^-54
            return x
        if x >= 45.0:
            k, r, dr = self._exp_remainder(x)
            th, tl = self.exp2_hi[k & 31], self.exp2_lo[k & 31]
            left, right = self._exp_window(r, dr, th, tl, 2.0**-62)
            if left == right:
                return self._scale_pow2_exact_or_ro(left, 0.0, k >> 5)
            if x >= 80.0:
                return self.exp_certified(x)
        if abs(x) <= 0.03125:
            hi, lo = self._expm1_small(x)
            eps = abs(hi) * 2.0**-66
            if hi + (lo - eps) == hi + (lo + eps):
                return hi
        k, r, dr = self._exp_remainder(x)
        scale = self._pow2(k >> 5)
        t, t_lo = self.exp2_hi[k & 31] * scale, self.exp2_lo[k & 31] * scale
        p, p_lo = self._exp_polynomial(r, dr)
        m, m_lo = self._exp_correction(t, t_lo, p, p_lo)
        hi, lo = self._expm1_assemble(t, t_lo, m, m_lo)
        eps = abs(hi) * 2.0**-63
        if hi + (lo - eps) == hi + (lo + eps):
            return hi
        v, tail = self._exp_series(r, dr)
        p, e = two_prod(t, v)
        m, m_lo = fast_two_sum(p, e + math.fma(t, tail, t_lo * v))
        return self._expm1_assemble(t, t_lo, m, m_lo)[0]

    def _atan_unit_hi_lo(self, x: float) -> tuple[float, float]:
        """Compute atan(x) for x in [0, 1] as a ~100-bit pair (hi, lo)."""
        c3, c5, c7, c9 = self.atan9
        if x <= 0.015625:  # 1/64
            w = x * x
            q = math.fma(c9, w, c7)
            q = math.fma(q, w, c5)
            q = math.fma(q, w, c3)
            return x, (x * w) * q

        i = self._round_to_i64(x * 32.0)
        a = float(i) * (1.0 / 32.0)
        num = x - a  # exact by Sterbenz's Lemma
        p_hi, p_lo = two_prod(x, a)
        d_hi, d_lo1 = two_sum(1.0, p_hi)
        d_lo = d_lo1 + p_lo
        t_hi = num / d_hi
        q_hi, q_lo = two_prod(t_hi, d_hi)
        t_lo = (((num - q_hi) - q_lo) - t_hi * d_lo) / d_hi

        w = t_hi * t_hi
        q = math.fma(c9, w, c7)
        q = math.fma(q, w, c5)
        q = math.fma(q, w, c3)
        poly_tail = (t_hi * w) * q

        s, e = two_sum(self.atan_hi[i], t_hi)
        lo = (e + self.atan_lo[i]) + (t_lo + poly_tail)
        return fast_two_sum(s, lo)

    def _atan_inv_hi_lo(self, x: float) -> tuple[float, float]:
        """Compute atan(1/x) for x > 1 as a ~100-bit pair (hi, lo)."""
        if x > 1.0e200:
            # 1/x < 1e-200: atan(1/x) = 1/x to > 1000 bits, avoid two_prod underflow
            return 1.0 / x, 0.0
        u_hi = 1.0 / x
        p_hi, p_lo = two_prod(u_hi, x)
        u_lo = ((1.0 - p_hi) - p_lo) / x
        a_hi, a_lo = self._atan_unit_hi_lo(u_hi)
        # First-order Taylor correction: atan(u_hi + u_lo) = atan(u_hi) + u_lo / (1 + u_hi^2)
        corr = u_lo / (1.0 + u_hi * u_hi)
        return two_sum(a_hi, a_lo + corr)

    def atan_certified(self, x: float) -> float:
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
            hi, lo = self._atan_unit_hi_lo(ax)
            return math.copysign(hi + lo, x)
        a_hi, a_lo = self._atan_inv_hi_lo(ax)
        w_hi, w_lo = two_sum(self.pi_2_hi, -a_hi)
        res = w_hi + (w_lo + (self.pi_2_lo - a_lo))
        return math.copysign(res, x)

    @staticmethod
    def _mul_hi_lo(a_hi: float, a_lo: float, b_hi: float, b_lo: float) -> tuple[float, float]:
        p_hi, p_lo = two_prod(a_hi, b_hi)
        lo = p_lo + (a_hi * b_lo + a_lo * b_hi)
        return two_sum(p_hi, lo)

    def half_minus_atan_over_pi(self, t: float) -> float:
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
                p_hi, p_lo = two_prod(q_s, t_s)
                rem_s = (((self.frac_1_pi_hi - p_hi) - p_lo) + self.frac_1_pi_lo) / t_s
                return self._scale_pow2_exact_or_ro(q_s, rem_s, -512)
            a_hi, a_lo = self._atan_inv_hi_lo(t)
            p_hi, p_lo = self._mul_hi_lo(a_hi, a_lo, self.frac_1_pi_hi, self.frac_1_pi_lo)
            return p_hi + p_lo
        if t < -1.0:
            if t < -1.0e18:
                return 1.0
            a_hi, a_lo = self._atan_inv_hi_lo(-t)
            p_hi, p_lo = self._mul_hi_lo(a_hi, a_lo, self.frac_1_pi_hi, self.frac_1_pi_lo)
            s_hi, s_lo = two_sum(1.0, -p_hi)
            return s_hi + (s_lo - p_lo)
        # |t| <= 1.0: 0.5 - atan(t)/pi
        if t == 0.0:
            return 0.5
        a_hi, a_lo = self._atan_unit_hi_lo(abs(t))
        if t < 0.0:
            a_hi, a_lo = -a_hi, -a_lo
        p_hi, p_lo = self._mul_hi_lo(a_hi, a_lo, self.frac_1_pi_hi, self.frac_1_pi_lo)
        s_hi, s_lo = two_sum(0.5, -p_hi)
        return s_hi + (s_lo - p_lo)


# ============================================================================
# Test point generators (100,000+ stratified + adversarial edge points each)
# ============================================================================


def gen_ln_reduced_points(rng: random.Random) -> list[float]:
    pts: list[float] = [1.0, next_up(1.0), next_down(2.0)]
    # Boundaries and midpoints of the 128 table intervals + neighbors
    for k in range(128):
        b = 1.0 + k / 128.0
        c = 1.0 + (k + 0.5) / 128.0
        for p in (b, c):
            pts.extend([next_down(p), p, next_up(p)])
    # Filter to [1, 2)
    pts = [p for p in pts if 1.0 <= p < 2.0]
    # 100,000 uniform random points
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
        next_down(0.6875),
        0.6875,
        next_down(0.9921875),
        0.9921875,
        next_down(1.0),
        1.0,
        next_up(1.0),
        next_down(1.0078125),
        1.0078125,
        next_down(1.375),
        1.375,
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
        next_down(-0.0078125),
        -0.0078125,
        next_up(-0.0078125),
        -F64_MIN_SUBNORMAL,
        0.0,
        F64_MIN_SUBNORMAL,
        next_down(0.0078125),
        0.0078125,
        next_up(0.0078125),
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
    # 20,000 on (-1, 1)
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


def gen_log1mexp_points(rng: random.Random) -> list[float]:
    ln2 = math.log(2.0)
    pts: list[float] = [
        F64_MIN_SUBNORMAL,
        MIN_NORMAL,
        next_down(ln2),
        ln2,
        next_up(ln2),
        1.0,
        745.0,
    ]
    # 40,000 log-uniform arguments below ln(2), where the result is ln(-expm1(-a))
    for _ in range(40_000):
        v = math.ldexp(1.0 + rng.random(), rng.randint(-1022, -1))
        if v <= ln2:
            pts.append(v)
    # 30,000 on each side of the switch at ln(2)
    for _ in range(30_000):
        pts.append(rng.uniform(0.25 * ln2, ln2))
        pts.append(rng.uniform(ln2, 4.0 * ln2))
    # 20,000 up to the underflow of exp(-a)
    for _ in range(20_000):
        pts.append(rng.uniform(4.0 * ln2, 745.0))
    return pts


# ============================================================================
# Audit
# ============================================================================


def audit(name: str, points: list[float], kernel, exact, mirror=None) -> dict:
    """Largest error of `kernel`, and how often its bits differ from those of `mirror`."""
    t0 = time.perf_counter()
    max_ulp = 0.0
    worst_x = 0.0
    worst_got = 0.0
    worst_exact = ""
    over_half = 0
    over_052 = 0
    over_1 = 0
    mismatches = 0
    for x in points:
        got = kernel(x)
        ex = exact(mp.mpf(x))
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
        if mirror is not None:
            expected = mirror(x)
            if f64_to_u64(expected) != f64_to_u64(got):
                if mismatches == 0:
                    print(
                        f"{name}: x={x.hex()} library={got.hex()} mirror={expected.hex()}",
                        file=sys.stderr,
                    )
                mismatches += 1
    row = {
        "name": name,
        "n_points": len(points),
        "max_ulp": max_ulp,
        "worst_x": worst_x,
        "worst_x_hex": f"0x{f64_to_u64(worst_x):016x}",
        "worst_got": worst_got,
        "worst_exact": worst_exact,
        "count_gt_0.50_ulp": over_half,
        "count_gt_0.52_ulp": over_052,
        "count_gt_1.00_ulp": over_1,
    }
    if mirror is not None:
        row["mirror_bit_mismatches"] = mismatches
    print(
        f"{name:<44} {len(points):>7} {max_ulp:>9.6f} {over_052:>6} {over_1:>5} "
        f"{time.perf_counter() - t0:>6.1f}s  {row['worst_x_hex']}",
        flush=True,
    )
    return row


def main(argv: list[str] | None = None) -> int:
    script_dir = Path(__file__).resolve().parent
    repo_root = script_dir.parent.parent

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--lib",
        type=Path,
        default=None,
        help="Path to compiled librgsafemath.so (default: target/release/librgsafemath.so if present)",
    )
    parser.add_argument(
        "--elem",
        type=Path,
        default=repo_root / "crates/rgsafemath-core/src/elem.rs",
        help="Path to crates/rgsafemath-core/src/elem.rs",
    )
    parser.add_argument(
        "--cert",
        type=Path,
        default=script_dir / "certificates.json",
        help="Path to certificates.json",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=script_dir / "ulp_report.json",
        help="Output JSON report path",
    )
    args = parser.parse_args(argv)

    lib_path = args.lib
    if lib_path is None:
        default_lib = repo_root / "target/release/librgsafemath.so"
        if default_lib.exists():
            lib_path = default_lib
    if not args.cert.exists():
        print(f"{args.cert} not found; run remez_certify.py first.", file=sys.stderr)
        return 1
    if lib_path is not None and not lib_path.exists():
        print(f"Compiled library not found: {lib_path}", file=sys.stderr)
        return 1

    cases = hard_cases()
    cert = json.loads(args.cert.read_text(encoding="utf-8"))
    logs = LogKernels(args.elem)
    sollya = CertifiedKernels(cert, use_sollya_coeffs=True)
    remez = CertifiedKernels(cert, use_sollya_coeffs=False)

    # Deterministic point sets. All generators draw from one stream, in this order.
    rng = random.Random(20261214)
    points = {
        "ln_reduced": gen_ln_reduced_points(rng),
        "ln_certified": gen_ln_certified_points(rng),
        "ln1p_certified": gen_ln1p_points(rng),
        "exp_certified": gen_exp_points(rng),
        "expm1_certified": gen_expm1_points(rng),
        "atan_certified": gen_atan_points(rng),
        "half_minus_atan_over_pi": gen_acat_points(rng),
        "log1mexp": gen_log1mexp_points(rng),
        "log2_certified": gen_ln_certified_points(rng),
        "log10_certified": gen_ln_certified_points(rng),
    }
    mirror = {
        "ln_reduced": logs.ln_certified,  # ln_reduced is ln_certified on [1, 2)
        "ln_certified": logs.ln_certified,
        "ln1p_certified": logs.ln1p_certified,
        "exp_certified": sollya.exp_certified,
        "expm1_certified": sollya.expm1_certified,
        "atan_certified": sollya.atan_certified,
        "half_minus_atan_over_pi": sollya.half_minus_atan_over_pi,
    }

    print(f"{'Kernel':<44} {'N':>7} {'Max ULP':>9} {'>0.52':>6} {'>1.0':>5} {'Time':>7}  Worst x")
    print("-" * 104)
    results = []
    for kernel, fn in mirror.items():
        if kernel == "ln_reduced":
            pts = points[kernel]
            core = [m for m in pts if m >= 1.0625]
            results.append(audit("elem::ln_reduced [1,2) ULP", pts, fn, EXACT[kernel]))
            results.append(audit("elem::ln_reduced [1.0625,2) ULP", core, fn, EXACT[kernel]))
        else:
            results.append(audit(f"elem::{kernel}", points[kernel], fn, EXACT[kernel]))

    if lib_path is not None:
        lib = ctypes.CDLL(str(lib_path))
        for kernel in points:
            # The C ABI has no ln_reduced of its own.
            symbol = "ln_certified" if kernel == "ln_reduced" else kernel
            fn = getattr(lib, f"rgsafemath_{symbol}")
            fn.argtypes = [ctypes.c_double]
            fn.restype = ctypes.c_double
            for label, pts in (
                (kernel, points[kernel]),
                (f"{kernel} (hard cases)", cases[kernel]["inputs"]),
            ):
                results.append(
                    audit(f"binary::{label}", pts, fn, EXACT[kernel], mirror.get(kernel))
                )

    for kernel in ("exp_certified", "expm1_certified", "atan_certified"):
        results.append(
            audit(
                f"remez_fallback::{kernel} (25k)",
                points[kernel][:25_000],
                getattr(remez, kernel),
                EXACT[kernel],
            )
        )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"\nWrote ULP verification report: {args.out}")

    status = 0
    for r in results:
        origin, label = r["name"].split("::")
        limit = cases[label.split(" ")[0]]["max_ulp"]
        # The Remez fallback coefficients are a cross-check, not a shipped kernel.
        if origin != "remez_fallback" and r["max_ulp"] > limit:
            print(f"{r['name']}: {r['max_ulp']:.6f} ULP exceeds {limit} ULP", file=sys.stderr)
            status = 1
        if r.get("mirror_bit_mismatches", 0):
            print(
                f"{r['name']}: {r['mirror_bit_mismatches']} results differ from the mirror",
                file=sys.stderr,
            )
            status = 1
    return status


if __name__ == "__main__":
    raise SystemExit(main())
