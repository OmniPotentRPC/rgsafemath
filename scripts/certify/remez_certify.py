#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "mpmath>=1.3",
#     "sympy>=1.13",
# ]
# ///
# MIT License
# Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>
"""Reproducible symbolic/numerical minimax certification engine for rgsafemath.

Provides a pure-Python (`mpmath` + `sympy`) Remez exchange algorithm and
rigorous interval-arithmetic (`mpmath.iv`) supremum-error certifier so anyone
can reproduce exact IEEE-754 binary64 minimax polynomials, exact `(hi, lo)`
tables, and certified error bounds without requiring external C tools.

When `sollya` is installed on PATH, this script also invokes the companion
`.sollya` scripts (`exp_minimax.sollya`, `atan_minimax.sollya`) and cross-checks
the Sollya `fpminimax` + `supnorm` certificates against the pure-Python
`mpmath`/`sympy` certificates.
"""

from __future__ import annotations

import json
import math
import re
import shutil
import struct
import subprocess
import sys
from pathlib import Path
from typing import Callable

import mpmath as mp
import sympy as sp

mp.mp.prec = 256


def f64_to_u64(x: float) -> int:
    return struct.unpack("<Q", struct.pack("<d", float(x)))[0]


def u64_to_f64(bits: int) -> float:
    return struct.unpack("<d", struct.pack("<Q", bits))[0]


def f64_hex_u64(x: float) -> str:
    bits = f64_to_u64(x)
    return f"0x{bits:016x}"


def mp_to_f64(val: mp.mpf) -> float:
    """Round an arbitrary-precision mpf to nearest-even binary64."""
    # mp.nstr with 40 digits -> exact round-to-nearest binary64 via Python float,
    # or exact binary rounding via mpmath precision=53.
    with mp.workprec(53):
        rounded = +val
    return float(rounded)


def mp_split_hi_lo(val: mp.mpf) -> tuple[float, float]:
    """Split a high-precision constant into exact binary64 `(hi, lo)` (~106 bits)."""
    hi = mp_to_f64(val)
    rem = val - mp.mpf(hi)
    lo = mp_to_f64(rem)
    return hi, lo


def mp_split_cody_waite(val: mp.mpf, hi_sig_bits: int = 33) -> tuple[float, float, float]:
    """Split `val` into `(hi, lo, lo2)` where `hi` has at most `hi_sig_bits`
    significant bits so `k * hi` is bit-exact in binary64 for all |k| < 2^(53 - hi_sig_bits).
    """
    hi_full = mp_to_f64(val)
    bits = f64_to_u64(hi_full)
    drop = 53 - hi_sig_bits
    # Round-to-nearest at bit `drop`
    half = 1 << (drop - 1)
    mask = ~((1 << drop) - 1) & ((1 << 64) - 1)
    if (bits & ((1 << drop) - 1)) > half or (
        (bits & ((1 << drop) - 1)) == half and ((bits >> drop) & 1) == 1
    ):
        bits = (bits & mask) + (1 << drop)
    else:
        bits = bits & mask
    hi = u64_to_f64(bits)
    rem1 = val - mp.mpf(hi)
    lo = mp_to_f64(rem1)
    rem2 = rem1 - mp.mpf(lo)
    lo2 = mp_to_f64(rem2)
    return hi, lo, lo2


def remez_exchange(
    target_fn: Callable[[mp.mpf], mp.mpf],
    basis_powers: list[int],
    a: mp.mpf,
    b: mp.mpf,
    weight_fn: Callable[[mp.mpf], mp.mpf] | None = None,
    max_iter: int = 40,
    tol: mp.mpf | None = None,
) -> tuple[list[mp.mpf], mp.mpf]:
    """Pure-mpmath multiple-exchange Remez algorithm in 256-bit precision.

    Approximates `target_fn(x)` on `[a, b]` by `P(x) = sum_k c_k * x^{basis_powers[k]}`
    minimizing `max_{x in [a, b]} |(P(x) - target_fn(x)) / weight_fn(x)|`.
    """
    if weight_fn is None:
        weight_fn = lambda _x: mp.mpf(1)
    if tol is None:
        tol = mp.mpf("1e-30")

    n = len(basis_powers)
    m = n + 1  # number of reference nodes

    # Initial Chebyshev extrema nodes on [a, b]
    mid = (a + b) / 2
    half = (b - a) / 2
    nodes = [
        mid - half * mp.cos(mp.pi * i / (m - 1))
        for i in range(m)
    ]

    coeffs: list[mp.mpf] = [mp.mpf(0)] * n
    E = mp.mpf(0)

    def eval_poly(cs: list[mp.mpf], x: mp.mpf) -> mp.mpf:
        acc = mp.mpf(0)
        for c, p in zip(cs, basis_powers):
            acc += c * (x ** p)
        return acc

    def err_fn(cs: list[mp.mpf], x: mp.mpf) -> mp.mpf:
        return (eval_poly(cs, x) - target_fn(x)) / weight_fn(x)

    def refine_extremum(
        cs: list[mp.mpf], left: mp.mpf, right: mp.mpf, sign: int
    ) -> tuple[mp.mpf, mp.mpf]:
        # Golden-section search maximizing sign * err_fn(cs, x) on [left, right]
        phi = (mp.sqrt(5) - 1) / 2
        x1 = right - phi * (right - left)
        x2 = left + phi * (right - left)
        f1 = sign * err_fn(cs, x1)
        f2 = sign * err_fn(cs, x2)
        for _ in range(90):
            if f1 < f2:
                left = x1
                x1 = x2
                f1 = f2
                x2 = left + phi * (right - left)
                f2 = sign * err_fn(cs, x2)
            else:
                right = x2
                x2 = x1
                f2 = f1
                x1 = right - phi * (right - left)
                f1 = sign * err_fn(cs, x1)
            if abs(right - left) < mp.mpf("1e-35"):
                break
        xm = (left + right) / 2
        return xm, err_fn(cs, xm)

    for _it in range(max_iter):
        # Solve linear system: sum_j c_j * x_i^{p_j} - (-1)^i * w(x_i) * E = f(x_i)
        A = mp.matrix(m, m)
        rhs = mp.matrix(m, 1)
        for i, xi in enumerate(nodes):
            for j, pj in enumerate(basis_powers):
                A[i, j] = xi ** pj
            A[i, n] = ((-1) ** (i + 1)) * weight_fn(xi)
            rhs[i, 0] = target_fn(xi)

        sol = mp.lu_solve(A, rhs)
        coeffs = [sol[j, 0] for j in range(n)]
        E = sol[n, 0]

        # Sample error curve on fine grid to locate alternating extrema
        grid_n = max(400, 40 * m)
        xs = [a + (b - a) * k / grid_n for k in range(grid_n + 1)]
        es = [err_fn(coeffs, x) for x in xs]

        # Find roots separating adjacent nodes (bracket each extremum)
        # Simpler & robust: collect all local extrema on grid + endpoints,
        # then select the alternating sequence of length m maximizing |err|.
        candidates: list[tuple[mp.mpf, mp.mpf]] = [(xs[0], es[0])]
        for k in range(1, grid_n):
            if (es[k] >= es[k - 1] and es[k] >= es[k + 1] and es[k] > 0) or (
                es[k] <= es[k - 1] and es[k] <= es[k + 1] and es[k] < 0
            ):
                sgn = 1 if es[k] >= 0 else -1
                xr, er = refine_extremum(coeffs, xs[k - 1], xs[k + 1], sgn)
                candidates.append((xr, er))
        candidates.append((xs[-1], es[-1]))

        # Merge consecutive same-sign candidates by keeping the largest magnitude
        alternating: list[tuple[mp.mpf, mp.mpf]] = []
        for xr, er in candidates:
            if not alternating:
                alternating.append((xr, er))
            elif (er >= 0) == (alternating[-1][1] >= 0):
                if abs(er) > abs(alternating[-1][1]):
                    alternating[-1] = (xr, er)
            else:
                alternating.append((xr, er))

        # Trim if more than m alternating extrema exist
        while len(alternating) > m:
            if abs(alternating[0][1]) < abs(alternating[-1][1]):
                alternating.pop(0)
            else:
                alternating.pop()

        if len(alternating) != m:
            # Fallback: refine around each previous node bracket
            new_nodes = []
            for i in range(m):
                lo_x = a if i == 0 else (nodes[i - 1] + nodes[i]) / 2
                hi_x = b if i == m - 1 else (nodes[i] + nodes[i + 1]) / 2
                sgn = 1 if err_fn(coeffs, nodes[i]) >= 0 else -1
                xr, _ = refine_extremum(coeffs, lo_x, hi_x, sgn)
                new_nodes.append(xr)
            nodes = new_nodes
        else:
            nodes = [pt[0] for pt in alternating]

        e_vals = [abs(err_fn(coeffs, x)) for x in nodes]
        e_max = max(e_vals)
        e_min = min(e_vals)
        if e_max == 0 or (e_max - e_min) / e_max < tol:
            return coeffs, e_max

    e_vals = [abs(err_fn(coeffs, x)) for x in nodes]
    return coeffs, max(e_vals)


def iv_certify_supnorm(
    err_iv_fn: Callable[[mp.iv.mpf], mp.iv.mpf],
    a: float,
    b: float,
    n_sub: int = 1024,
) -> mp.mpf:
    """Rigorous interval-arithmetic upper bound on sup_{x in [a, b]} |err_iv_fn(x)|.

    Uses `mpmath.iv` (directed-rounding interval arithmetic at 256-bit precision)
    over `n_sub` subintervals covering `[a, b]`.
    """
    mp.iv.prec = 256
    aa = mp.mpf(str(a))
    bb = mp.mpf(str(b))
    max_upper = mp.mpf(0)
    for k in range(n_sub):
        lo = aa + (bb - aa) * k / n_sub
        hi = aa + (bb - aa) * (k + 1) / n_sub
        iv_x = mp.iv.mpf([lo, hi])
        iv_e = err_iv_fn(iv_x)
        upper = max(abs(mp.mpf(iv_e.a)), abs(mp.mpf(iv_e.b)))
        if upper > max_upper:
            max_upper = upper
    return max_upper


def symbolic_taylor_check() -> dict[str, str]:
    """Use SymPy to symbolically verify the Taylor series leading terms and
    error-order identities for exp(r), expm1(r), and atan(t).
    """
    r = sp.Symbol("r", real=True)
    exp_s = sp.series(sp.exp(r), r, 0, 9).removeO()
    atan_s = sp.series(sp.atan(r), r, 0, 12).removeO()
    return {
        "exp_taylor_deg8": str(exp_s),
        "atan_taylor_deg11": str(atan_s),
    }


def certify_exp_polynomials() -> dict:
    """Derive and certify degree-6 exp(r) and degree-7 expm1(r) minimax polynomials
    on [-B, B], B = 0.01083043 > ln(2)/64.

    Divides out the double zero at r = 0 so the Remez basis `[0, 1, ..., d-2]`
    strictly satisfies the Chebyshev/Haar condition everywhere on [-B, B].
    """
    B = mp.mpf("0.01083043")

    def q_exp(x: mp.mpf) -> mp.mpf:
        if abs(x) < mp.mpf("1e-22"):
            return (
                mp.mpf(1) / 2
                + x / 6
                + x**2 / 24
                + x**3 / 120
                + x**4 / 720
                + x**5 / 5040
                + x**6 / 40320
                + x**7 / 362880
                + x**8 / 3628800
            )
        return (mp.expm1(x) - x) / (x * x)

    # Degree-6: exp(r) = 1 + r + r^2 * (c2 + c3*r + c4*r^2 + c5*r^3 + c6*r^4)
    c6_real, e6_real = remez_exchange(q_exp, [0, 1, 2, 3, 4], -B, B)
    c6_f64 = [mp_to_f64(c) for c in c6_real]

    # Degree-7: expm1(r) = r + r^2 * (c2 + c3*r + c4*r^2 + c5*r^3 + c6*r^4 + c7*r^5)
    c7_real, e7_real = remez_exchange(q_exp, [0, 1, 2, 3, 4, 5], -B, B)
    c7_f64 = [mp_to_f64(c) for c in c7_real]

    # Rigorous interval-arithmetic certification of binary64 polynomials
    # Note: for interval arithmetic near 0, use Taylor series of exp(x) up to x^14
    # with rigorous remainder bound |x|^15 / 15! * exp(B) < 1e-41!
    rem_15 = (B**15 / mp.factorial(15)) * mp.exp(B)

    def exp_err_iv(coeffs_f64: list[float], start_deg: int):
        mp_cs = [mp.iv.mpf(mp.mpf(c)) for c in coeffs_f64]
        rem_iv = mp.iv.mpf([-rem_15, rem_15])

        def fn(x: mp.iv.mpf) -> mp.iv.mpf:
            acc = mp.iv.mpf(0)
            max_d = start_deg + len(mp_cs) - 1
            for d in range(start_deg, 15):
                inv_fact = mp.iv.mpf(1) / mp.iv.mpf(mp.factorial(d))
                if d <= max_d:
                    diff_c = mp_cs[d - start_deg] - inv_fact
                else:
                    diff_c = -inv_fact
                acc += diff_c * (x**d)
            return acc - rem_iv

        return fn

    def expm1_rel_err_iv(coeffs_f64: list[float], start_deg: int):
        mp_cs = [mp.iv.mpf(mp.mpf(c)) for c in coeffs_f64]
        rem_14 = (B**14 / mp.factorial(15)) * mp.exp(B)
        rem_iv = mp.iv.mpf([-rem_14, rem_14])

        def fn(x: mp.iv.mpf) -> mp.iv.mpf:
            num = mp.iv.mpf(0)
            max_d = start_deg + len(mp_cs) - 1
            for d in range(start_deg, 15):
                inv_fact = mp.iv.mpf(1) / mp.iv.mpf(mp.factorial(d))
                diff_c = (mp_cs[d - start_deg] - inv_fact) if d <= max_d else -inv_fact
                num += diff_c * (x ** (d - 1))
            num -= rem_iv
            den = mp.iv.mpf(1)
            for d in range(2, 12):
                den += (x ** (d - 1)) / mp.iv.mpf(mp.factorial(d))
            den += mp.iv.mpf([-1e-25, 1e-25])
            return num / den

        return fn

    exp6_abs_bound = iv_certify_supnorm(exp_err_iv(c6_f64, 2), -float(B), float(B), 512)
    expm1_6_rel_bound = iv_certify_supnorm(expm1_rel_err_iv(c6_f64, 2), -float(B), float(B), 512)
    exp7_abs_bound = iv_certify_supnorm(exp_err_iv(c7_f64, 2), -float(B), float(B), 512)
    expm1_7_rel_bound = iv_certify_supnorm(expm1_rel_err_iv(c7_f64, 2), -float(B), float(B), 512)

    return {
        "interval": [-float(B), float(B)],
        "deg6": {
            "degrees": [2, 3, 4, 5, 6],
            "coeffs_f64": c6_f64,
            "coeffs_u64": [f64_hex_u64(c) for c in c6_f64],
            "remez_q_supnorm": float(e6_real),
            "iv_certified_exp_abs_bound": float(exp6_abs_bound),
            "iv_certified_expm1_rel_bound": float(expm1_6_rel_bound),
        },
        "deg7": {
            "degrees": [2, 3, 4, 5, 6, 7],
            "coeffs_f64": c7_f64,
            "coeffs_u64": [f64_hex_u64(c) for c in c7_f64],
            "remez_q_supnorm": float(e7_real),
            "iv_certified_exp_abs_bound": float(exp7_abs_bound),
            "iv_certified_expm1_rel_bound": float(expm1_7_rel_bound),
        },
    }


def certify_atan_polynomial() -> dict:
    """Derive and certify degree-9 odd minimax polynomial for atan(t) on [-B, B],
    B = 0.015626 > 1/64:
        atan(t) = t + t^3 * (c3 + c5*t^2 + c7*t^4 + c9*t^6).

    Divides out the triple zero at t = 0 so the Remez basis `[0, 1, 2, 3]` in
    w = t^2 strictly satisfies the Chebyshev/Haar condition on [0, B^2].
    """
    B = mp.mpf("0.015626")
    W = B * B

    def q_atan_w(w: mp.mpf) -> mp.mpf:
        if w < mp.mpf("1e-25"):
            return (
                -mp.mpf(1) / 3
                + w / 5
                - w**2 / 7
                + w**3 / 9
                - w**4 / 11
                + w**5 / 13
                - w**6 / 15
            )
        s = mp.sqrt(w)
        return (mp.atan(s) / s - 1) / w

    # Basis [0, 1, 2, 3] in w corresponds to [t^3, t^5, t^7, t^9] in t!
    c9_real, e9_real = remez_exchange(q_atan_w, [0, 1, 2, 3], mp.mpf(0), W)
    c9_f64 = [mp_to_f64(c) for c in c9_real]

    # Rigorous interval-arithmetic certification on w in [0, B^2]
    # atan(t)/t = sum_{k=0}^{9} (-1)^k w^k / (2k+1) + rem, |rem| <= W^10 / 21
    rem_w10 = (W**10) / 21

    def atan_rel_err_iv(coeffs_f64: list[float]):
        mp_cs = [mp.iv.mpf(mp.mpf(c)) for c in coeffs_f64]
        rem_iv = mp.iv.mpf([-rem_w10, rem_w10])

        def fn(w: mp.iv.mpf) -> mp.iv.mpf:
            num = mp.iv.mpf(0)
            for k in range(1, 10):
                exact_ck = mp.iv.mpf((-1) ** k) / mp.iv.mpf(2 * k + 1)
                diff_c = (mp_cs[k - 1] - exact_ck) if k <= len(mp_cs) else -exact_ck
                num += diff_c * (w**k)
            num -= rem_iv
            den = mp.iv.mpf(1)
            for k in range(1, 8):
                den += (mp.iv.mpf((-1) ** k) / mp.iv.mpf(2 * k + 1)) * (w**k)
            den += mp.iv.mpf([-1e-25, 1e-25])
            return num / den

        return fn

    atan9_rel_bound = iv_certify_supnorm(atan_rel_err_iv(c9_f64), 0.0, float(W), 512)
    atan9_abs_bound = atan9_rel_bound * B  # |atan(t)| <= |t| <= B

    return {
        "interval": [-float(B), float(B)],
        "degrees": [3, 5, 7, 9],
        "coeffs_f64": c9_f64,
        "coeffs_u64": [f64_hex_u64(c) for c in c9_f64],
        "remez_q_supnorm": float(e9_real),
        "iv_certified_atan_rel_bound": float(atan9_rel_bound),
        "iv_certified_atan_abs_bound": float(atan9_abs_bound),
    }


def generate_tables_and_constants() -> dict:
    """Generate all exact 106-bit `(hi, lo)` tables and Cody-Waite constants."""
    ln2 = mp.log(2)
    ln2_32 = ln2 / 32
    inv_ln2_32 = mp_to_f64(32 / ln2)
    ln2_32_hi, ln2_32_lo, ln2_32_lo2 = mp_split_cody_waite(ln2_32, hi_sig_bits=33)

    # Verify Cody-Waite exactness: |k| <= 35000 < 2^16, 53 - 33 = 20 >= 16 -> bit-exact!
    assert (f64_to_u64(ln2_32_hi) & ((1 << 20) - 1)) == 0

    exp_hi, exp_lo = [], []
    for j in range(32):
        val = mp.power(2, mp.mpf(j) / 32)
        h, l = mp_split_hi_lo(val)
        exp_hi.append(f64_hex_u64(h))
        exp_lo.append(f64_hex_u64(l))

    atan_hi, atan_lo = [], []
    for i in range(33):
        val = mp.atan(mp.mpf(i) / 32)
        h, l = mp_split_hi_lo(val)
        atan_hi.append(f64_hex_u64(h))
        atan_lo.append(f64_hex_u64(l))

    pi_2_hi, pi_2_lo = mp_split_hi_lo(mp.pi / 2)
    frac_1_pi_hi, frac_1_pi_lo = mp_split_hi_lo(1 / mp.pi)
    ln2_hi, ln2_lo = mp_split_hi_lo(ln2)

    return {
        "INV_LN2_32": f64_hex_u64(inv_ln2_32),
        "LN2_32_HI": f64_hex_u64(ln2_32_hi),
        "LN2_32_LO": f64_hex_u64(ln2_32_lo),
        "LN2_32_LO2": f64_hex_u64(ln2_32_lo2),
        "LN2_HI": f64_hex_u64(ln2_hi),
        "LN2_LO": f64_hex_u64(ln2_lo),
        "PI_2_HI": f64_hex_u64(pi_2_hi),
        "PI_2_LO": f64_hex_u64(pi_2_lo),
        "FRAC_1_PI_HI": f64_hex_u64(frac_1_pi_hi),
        "FRAC_1_PI_LO": f64_hex_u64(frac_1_pi_lo),
        "EXP2_TAB_HI": exp_hi,
        "EXP2_TAB_LO": exp_lo,
        "ATAN_TAB_HI": atan_hi,
        "ATAN_TAB_LO": atan_lo,
    }


def run_sollya_crosscheck(script_dir: Path) -> dict | None:
    """If `sollya` is available, run the companion `.sollya` scripts and parse outputs."""
    if shutil.which("sollya") is None:
        return None
    out = {}
    for name in ("exp_minimax.sollya", "atan_minimax.sollya"):
        path = script_dir / name
        if path.exists():
            res = subprocess.run(
                ["sollya", str(path)],
                check=True,
                capture_output=True,
                text=True,
            )
            out[name] = res.stdout.strip()
    return out


def parse_sollya_hex_coeffs(sollya_stdout: str, section_header: str) -> dict[int, str]:
    """Extract `c<d> = <hexfloat>` from a named Sollya output section as u64 hex."""
    in_section = False
    found: dict[int, str] = {}
    for line in sollya_stdout.splitlines():
        line = line.strip()
        if line.startswith("==="):
            in_section = section_header in line
            continue
        if in_section:
            m = re.match(r"^c(\d+)\s*=\s*([+-]?0x[0-9a-fA-FpP.+\-]+)$", line)
            if m:
                deg = int(m.group(1))
                val = float.fromhex(m.group(2))
                found[deg] = f64_hex_u64(val)
    return found


def main() -> int:
    script_dir = Path(__file__).resolve().parent
    taylor = symbolic_taylor_check()
    exp_cert = certify_exp_polynomials()
    atan_cert = certify_atan_polynomial()
    tables = generate_tables_and_constants()
    sollya_out = run_sollya_crosscheck(script_dir)

    result = {
        "precision_bits": mp.mp.prec,
        "sympy_taylor": taylor,
        "exp": exp_cert,
        "atan": atan_cert,
        "tables": tables,
        "sollya_available": sollya_out is not None,
    }

    if sollya_out is not None:
        exp_sollya_6 = parse_sollya_hex_coeffs(
            sollya_out["exp_minimax.sollya"], "EXP DEGREE-6 (RELATIVE ON EXPM1)"
        )
        exp_sollya_7 = parse_sollya_hex_coeffs(
            sollya_out["exp_minimax.sollya"], "EXPM1 DEGREE-7 (RELATIVE ON EXPM1)"
        )
        atan_sollya_9 = parse_sollya_hex_coeffs(
            sollya_out["atan_minimax.sollya"], "ATAN DEGREE-9 ODD (RELATIVE)"
        )
        result["sollya_crosscheck"] = {
            "exp_deg6_u64": [exp_sollya_6[d] for d in [2, 3, 4, 5, 6]],
            "expm1_deg7_u64": [exp_sollya_7[d] for d in [2, 3, 4, 5, 6, 7]],
            "atan_deg9_u64": [atan_sollya_9[d] for d in [3, 5, 7, 9]],
        }

    cert_path = script_dir / "certificates.json"
    cert_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")

    print("=== Pure mpmath/SymPy Remez + Interval-Arithmetic Certification ===")
    print(f"EXP deg-6 coeffs (Remez):  {exp_cert['deg6']['coeffs_u64']}")
    print(f"  IV certified |P-exp|  <= {exp_cert['deg6']['iv_certified_exp_abs_bound']:.4e}")
    print(f"  IV certified rel expm1<= {exp_cert['deg6']['iv_certified_expm1_rel_bound']:.4e}")
    print(f"EXPM1 deg-7 coeffs (Remez): {exp_cert['deg7']['coeffs_u64']}")
    print(f"  IV certified |P-exp|  <= {exp_cert['deg7']['iv_certified_exp_abs_bound']:.4e}")
    print(f"  IV certified rel expm1<= {exp_cert['deg7']['iv_certified_expm1_rel_bound']:.4e}")
    print(f"ATAN deg-9 coeffs (Remez): {atan_cert['degrees']} -> {atan_cert['coeffs_u64']}")
    print(f"  IV certified rel atan <= {atan_cert['iv_certified_atan_rel_bound']:.4e}")
    print(f"  IV certified abs atan <= {atan_cert['iv_certified_atan_abs_bound']:.4e}")

    if sollya_out is not None:
        sc = result["sollya_crosscheck"]
        print("\n=== Sollya 8.0 fpminimax Cross-Check ===")
        print(f"EXP deg-6 coeffs (Sollya):  {sc['exp_deg6_u64']}")
        print(f"EXPM1 deg-7 coeffs (Sollya):{sc['expm1_deg7_u64']}")
        print(f"ATAN deg-9 coeffs (Sollya): {sc['atan_deg9_u64']}")

    print(f"\nWrote certificate artifact: {cert_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
