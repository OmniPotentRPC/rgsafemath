#!/usr/bin/env python3
"""Exact rational polynomial ODE-residual certificate for the pinned rgsafemath
Mobius rational tables in crates/rgsafemath-core/src/special.rs.

Uses exact rational arithmetic and Bernstein / de Casteljau subdivision over
256 panels on t = (x - 3)/(x + 3) in [-1, 1] (no grid sampling) to prove global
relative error bounds for both ERFCX_P/ERFCX_Q and SLOPE_P/SLOPE_Q over the
entire positive real axis [0, +inf).
"""

from fractions import Fraction as Q
from math import comb, isqrt
import argparse
import json
import math
import re
import struct
from pathlib import Path


def fbits(s: str) -> Q:
    return Q(struct.unpack(">d", int(s.replace("_", ""), 16).to_bytes(8, "big"))[0])


def coef(src: str, name: str) -> list[Q]:
    block = src.split("const " + name + ":", 1)[1].split("= [", 1)[1].split("];", 1)[0]
    return [
        fbits(x) + fbits(y)
        for x, y in re.findall(r"\((0x[0-9a-f_]+),\s*(0x[0-9a-f_]+)\)", block)
    ]


def poly_add(a: list[Q], b: list[Q]) -> list[Q]:
    return [
        (a[k] if k < len(a) else Q(0)) + (b[k] if k < len(b) else Q(0))
        for k in range(max(len(a), len(b)))
    ]


def poly_scale(a: list[Q], s: Q) -> list[Q]:
    return [Q(s) * x for x in a]


def poly_mul(a: list[Q], b: list[Q]) -> list[Q]:
    r = [Q(0)] * (len(a) + len(b) - 1)
    for i, x in enumerate(a):
        for j, y in enumerate(b):
            r[i + j] += x * y
    return r


def poly_diff(a: list[Q]) -> list[Q]:
    return [k * a[k] for k in range(1, len(a))]


def poly_sub(a: list[Q], b: list[Q]) -> list[Q]:
    return poly_add(a, poly_scale(b, Q(-1)))


def deriv_num(p: list[Q], q: list[Q]) -> list[Q]:
    return poly_sub(poly_mul(poly_diff(p), q), poly_mul(p, poly_diff(q)))


def atan_bounds(z: Q, n_terms: int) -> tuple[Q, Q]:
    p = z
    s = Q(0)
    for k in range(n_terms):
        s += (-1) ** k * p / (2 * k + 1)
        p *= z * z
    alt = s + (-1) ** n_terms * p / (2 * n_terms + 1)
    return min(s, alt), max(s, alt)


def sqrt_bound(x: Q, scale2: int) -> tuple[Q, Q]:
    i = isqrt((x.numerator * scale2 * scale2) // x.denominator)
    return Q(i, scale2), Q(i + 1, scale2)


def bernstein(a: list[Q]) -> list[Q]:
    n = len(a) - 1
    p = [
        sum(
            (a[j] * comb(j, k) * (2**k) * ((-1) ** (j - k)) for j in range(k, n + 1)),
            Q(0),
        )
        for k in range(n + 1)
    ]
    return [
        sum((p[k] * Q(comb(i, k), comb(n, k)) for k in range(i + 1)), Q(0))
        for i in range(n + 1)
    ]


def split_bernstein(a: list[Q]) -> tuple[list[Q], list[Q]]:
    left = [a[0]]
    right = [a[-1]]
    cur = a
    while len(cur) > 1:
        cur = [(x + y) / 2 for x, y in zip(cur, cur[1:])]
        left.append(cur[0])
        right.append(cur[-1])
    return left, right[::-1]


def subdivide(a: list[Q], depth: int) -> list[list[Q]]:
    if depth == 0:
        return [a]
    l, r = split_bernstein(a)
    return subdivide(l, depth - 1) + subdivide(r, depth - 1)


def peval(p: list[Q], t: Q) -> Q:
    s = Q(0)
    for v in reversed(p):
        s = s * t + v
    return s


def exp_upper(y: Q) -> Q:
    p = v = Q(1)
    for j in range(1, 25):
        p = p * y / j
        v += p
    nxt = p * y / 25
    return v + nxt / (1 - y / 26)


def upperfloat(x: Q) -> float:
    f = float(x)
    return math.nextafter(f, math.inf) if Q(f) < x else f


def certify(special_rs: Path, out_json: Path | None, panels_depth: int = 8) -> dict:
    """Certify global relative bounds for R0 = (1 - t) P0 / (6 Q0) and
    R1 = (1 - t)^2 P1 / (36 Q1) under t = (x - 3)/(x + 3) via exact rational
    Bernstein subdivision on eps0 = R0' - 2 x R0 + 2 / sqrt(pi) and
    (x + 1) * (R1' - 2 x R1 + 2 R0), combined with the initial-value Green
    function on [0, 1] and 39 exact algebraic identity checks.
    """
    src = special_rs.read_text()
    p0, q0, p1, q1 = [coef(src, name) for name in ["ERFCX_P", "ERFCX_Q", "SLOPE_P", "SLOPE_Q"]]

    a, b = atan_bounds(Q(1, 5), 100)
    c, d = atan_bounds(Q(1, 239), 45)
    pi_lo, pi_hi = 16 * a - 4 * d, 16 * b - 4 * c
    scale2 = 1 << 220
    slo = sqrt_bound(pi_lo, scale2)[0]
    shi = sqrt_bound(pi_hi, scale2)[1]
    c_lo, c_hi = 2 / shi, 2 / slo
    c0 = (c_lo + c_hi) / 2
    c_err = max(c0 - c_lo, c_hi - c0)

    tm = [Q(1), Q(-1)]
    tp = [Q(1), Q(1)]
    tm2 = poly_mul(tm, tm)
    d0 = deriv_num(p0, q0)
    d1 = deriv_num(p1, q1)

    n0 = poly_add(
        poly_sub(
            poly_scale(
                poly_mul(tm2, poly_add(poly_scale(poly_mul(p0, q0), Q(-1)), poly_mul(tm, d0))),
                Q(1, 36),
            ),
            poly_mul(tp, poly_mul(p0, q0)),
        ),
        poly_scale(poly_mul(q0, q0), c0),
    )
    n1 = poly_mul(
        [Q(4), Q(2)],
        poly_add(
            poly_sub(
                poly_scale(
                    poly_mul(
                        poly_mul(
                            tm2,
                            poly_add(poly_scale(poly_mul(p1, q1), Q(-2)), poly_mul(tm, d1)),
                        ),
                        q0,
                    ),
                    Q(1, 216),
                ),
                poly_scale(poly_mul(poly_mul(tp, poly_mul(p1, q1)), q0), Q(1, 6)),
            ),
            poly_scale(poly_mul(p0, poly_mul(q1, q1)), Q(1, 3)),
        ),
    )

    bs = [subdivide(bernstein(x), panels_depth) for x in [q0, q1, n0, n1]]
    per = []
    for c0b, c1b, n0b, n1b in zip(*bs):
        q0min = min(c0b)
        q1min = min(c1b)
        assert q0min > 0 and q1min > 0
        e0 = max(map(abs, n0b)) / (q0min * q0min) + c_err
        e1 = max(map(abs, n1b)) / (q1min * q1min * q0min)
        per.append((q0min, q1min, e0, e1))

    suffix = []
    m0 = m1 = Q(0)
    for _, _, e0, e1 in reversed(per):
        m0 = max(m0, e0)
        m1 = max(m1, e1)
        suffix.append((m0 * shi / 2, (m0 + m1) * shi / 2))
    suffix = suffix[::-1]

    r00 = peval(p0, Q(-1)) / peval(q0, Q(-1)) / 3
    r10 = peval(p1, Q(-1)) / peval(q1, Q(-1)) / 9
    err00 = abs(r00 - 1)
    err10 = max(abs(r10 - c_lo), abs(r10 - c_hi))
    i0 = i1 = Q(0)
    xl = Q(0)
    left_count = 0
    for i, (_, _, e0, e1) in enumerate(per):
        th = Q(-1) + Q(2 * (i + 1), 2**panels_depth)
        if th == 1:
            break
        xh = 3 * (1 + th) / (1 - th)
        if xh > 1:
            break
        dx = xh - xl
        i0 += dx * e0
        ex = exp_upper(xh * xh)
        r0 = ex * (err00 + i0)
        i1 += dx * (e1 / (1 + xl) + 2 * r0)
        r1 = ex * (err10 + i1)
        b0 = r0 * shi * (1 + xh)
        b1 = r1 * shi * (1 + xh) ** 2
        suffix[i] = (min(suffix[i][0], b0), min(suffix[i][1], b1))
        left_count += 1
        xl = xh

    for i in range(1, 40):
        t = Q(i - 20, 20)
        x = 3 * (1 + t) / (1 - t)
        den = x + 3
        dt = Q(6) / (den * den)
        pp0, qq0, pp1, qq1 = [peval(poly, t) for poly in (p0, q0, p1, q1)]
        r0 = pp0 / qq0 / den
        r1 = pp1 / qq1 / (den * den)
        dr0 = peval(d0, t) / (qq0 * qq0) * dt / den - pp0 / qq0 / (den * den)
        dr1 = peval(d1, t) / (qq1 * qq1) * dt / (den * den) - 2 * pp1 / qq1 / (den**3)
        assert peval(n0, t) / (qq0 * qq0) == dr0 - 2 * x * r0 + c0
        assert peval(n1, t) / (qq1 * qq1 * qq0) == (x + 1) * (dr1 - 2 * x * r1 + 2 * r0)

    out = {
        "panels": 2**panels_depth,
        "p0": [str(x) for x in p0],
        "q0": [str(x) for x in q0],
        "p1": [str(x) for x in p1],
        "q1": [str(x) for x in q1],
        "relative_f0_upper": [upperfloat(x[0]) for x in suffix],
        "relative_f1_upper": [upperfloat(x[1]) for x in suffix],
        "q0_lower": float(min(v[0] for v in per)),
        "q1_lower": float(min(v[1] for v in per)),
        "global_residual0": upperfloat(max(v[2] for v in per)),
        "global_residual1": upperfloat(max(v[3] for v in per)),
    }
    if out_json is not None:
        out_json.write_text(json.dumps(out, indent=2) + "\n")
    print(
        f"left panels={left_count}, q0_min={out['q0_lower']:.6f}, q1_min={out['q1_lower']:.6f}, "
        f"global_rel_f0={max(out['relative_f0_upper']):.3e}, global_rel_f1={max(out['relative_f1_upper']):.3e}, "
        f"algebraic_samples=39 OK"
    )
    return out


def main() -> None:
    repo = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--special",
        type=Path,
        default=repo / "crates" / "rgsafemath-core" / "src" / "special.rs",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=repo / "scripts" / "certify" / "erfcx_ode_residual_cert.json",
    )
    parser.add_argument("--check", action="store_true", help="Verify against existing JSON instead of overwriting")
    args = parser.parse_args()
    if args.check:
        got = certify(args.special, None)
        want = json.loads(args.out.read_text())
        assert got == want, "ODE residual certificate mismatch"
        print("ODE residual certificate matches", args.out)
    else:
        certify(args.special, args.out)


if __name__ == "__main__":
    main()
