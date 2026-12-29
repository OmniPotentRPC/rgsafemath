/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Rohit Goswami
 *
 * Header-only counterpart of rgsafemath-core's elem::exp_inline.
 * Requires IEEE binary64, round-to-nearest-even, gradual underflow and
 * ordinary expression ordering. No link to the Rust library is needed.
 */
#ifndef RGSAFEMATH_EXP_H
#define RGSAFEMATH_EXP_H

#include <math.h>
#include <stdint.h>
#include <string.h>

static inline double rgsm_exp_value(uint64_t word) {
    double value;
    memcpy(&value, &word, sizeof(value));
    return value;
}

static inline uint64_t rgsm_exp_bits(double value) {
    uint64_t word;
    memcpy(&word, &value, sizeof(word));
    return word;
}

/* Separate the high product from its residual even with contraction on. */
static inline double rgsm_exp_product(double a, double b) {
#ifdef FP_FAST_FMA
    return fma(a, b, 0.0);
#else
    volatile double hi = a * b;
    return hi;
#endif
}

/* At the bottom of the exponent range, carry the residual into the
 * final rounding. See elem::scale_pow2_exact_or_ro. */
static inline double rgsm_exp_scale(double hi, double lo, int m) {
    const double sum = hi + lo;
    const uint64_t word = rgsm_exp_bits(sum);
    const int exponent = (int)(word >> 52) + m;
    if (exponent > 0) {
        if (exponent >= 2047) return INFINITY;
        return rgsm_exp_value((word & UINT64_C(0xfffffffffffff)) |
                              ((uint64_t)exponent << 52));
    }
    /* Each unit of the result is 2^-1074. The high sum is within
     * half a significand bit of the pair, so only an exact midpoint
     * of the shifted integer needs the sign of the residual. */
    const int shift = 1 - exponent;
    if (shift > 53) return 0.0;
    const uint64_t significand = (word & UINT64_C(0xfffffffffffff)) |
                                 (UINT64_C(1) << 52);
    const uint64_t whole = significand >> shift;
    const uint64_t fraction = significand - (whole << shift);
    const uint64_t half = UINT64_C(1) << (shift - 1);
    const double error = lo - (sum - hi);
    const int above = fraction > half ||
                      (fraction == half &&
                       (error > 0 || (error == 0 && (whole & 1))));
    /* A carry into bit 52 encodes the smallest normal number. */
    return rgsm_exp_value(whole + (uint64_t)above);
}

/* Accumulate 1 + r(1 + r(1 + ...)/2) as a pair. Including the
 * twelfth term leaves less than 6e-36 of the series for |r| < 0.011. */
static inline double rgsm_exp_close(double r, double dr, double th,
                                    double tl, int m) {
    double hi = 1.0, lo = 0.0;
    for (int j = 12; j > 0; --j) {
        const double p = rgsm_exp_product(hi, r);
        const double e = fma(hi, r, -p) + fma(hi, dr, lo * r);
        const double h = p + e;
        const double l = e - (h - p);
        const double inv = 1.0 / j;
        const double q = rgsm_exp_product(h, inv);
        const double dq = rgsm_exp_product(fma(-q, (double)j, h) + l, inv);
        const double a = 1.0 + q;
        const double b = (q - (a - 1.0)) + dq;
        hi = a + b;
        lo = b - (hi - a);
    }
    const double p = rgsm_exp_product(th, hi);
    const double e = fma(th, hi, -p) + fma(th, lo, tl * hi);
    return rgsm_exp_scale(p, e, m);
}

/* Refine a possible midpoint before scaling to the result grid. */
static inline double rgsm_exp_refine(double r, double dr, double th,
                                     double tl, int m, int tiny) {
    double q = rgsm_exp_value(UINT64_C(0x3f2a0197cad13036));
    q = fma(q, r, rgsm_exp_value(UINT64_C(0x3f56c170c64fd0a9)));
    q = fma(q, r, rgsm_exp_value(UINT64_C(0x3f81111111130864)));
    q = fma(q, r, rgsm_exp_value(UINT64_C(0x3fa555555554f078)));
    q = fma(q, r, rgsm_exp_value(UINT64_C(0x3fc5555555555555)));
    const double h = rgsm_exp_product(0.5 * r, r);
    const double h_lo = fma(0.5 * r, r, -h);
    const double p = r + h;
    const double p_err = h - (p - r);
    const double p_lo = p_err + ((h_lo + rgsm_exp_product(r * r, r * q)) +
                                  (dr + rgsm_exp_product(dr, r)));
    const double t = rgsm_exp_product(th, p);
    const double t_lo = fma(th, p, -t) +
                        (rgsm_exp_product(th, p_lo) + rgsm_exp_product(tl, p));
    const double hi = th + t;
    const double lo = (t - (hi - th)) + (t_lo + tl);
    const double sum = hi + lo;
    const double err = lo - (sum - hi);
    const double eps = 0x1p-68;
    if (tiny ? fabs(err) <= eps : sum + (err - eps) != sum + (err + eps))
        return rgsm_exp_close(r, dr, th, tl, m);
    return rgsm_exp_scale(sum, err, m);
}

/** Binary64 exponential with the reduction and rounding of exp_certified. */
static inline double rgsafemath_exp_scalar(double x) {
    /* Constants from crates/rgsafemath-core/src/elem.rs. */
    static const uint64_t table[32][2] = {
        {UINT64_C(0x3ff0000000000000), UINT64_C(0x0000000000000000)},
        {UINT64_C(0x3ff059b0d3158574), UINT64_C(0x3c8d73e2a475b465)},
        {UINT64_C(0x3ff0b5586cf9890f), UINT64_C(0x3c98a62e4adc610b)},
        {UINT64_C(0x3ff11301d0125b51), UINT64_C(0xbc96c51039449b3a)},
        {UINT64_C(0x3ff172b83c7d517b), UINT64_C(0xbc819041b9d78a76)},
        {UINT64_C(0x3ff1d4873168b9aa), UINT64_C(0x3c9e016e00a2643c)},
        {UINT64_C(0x3ff2387a6e756238), UINT64_C(0x3c99b07eb6c70573)},
        {UINT64_C(0x3ff29e9df51fdee1), UINT64_C(0x3c8612e8afad1255)},
        {UINT64_C(0x3ff306fe0a31b715), UINT64_C(0x3c86f46ad23182e4)},
        {UINT64_C(0x3ff371a7373aa9cb), UINT64_C(0xbc963aeabf42eae2)},
        {UINT64_C(0x3ff3dea64c123422), UINT64_C(0x3c8ada0911f09ebc)},
        {UINT64_C(0x3ff44e086061892d), UINT64_C(0x3c489b7a04ef80d0)},
        {UINT64_C(0x3ff4bfdad5362a27), UINT64_C(0x3c7d4397afec42e2)},
        {UINT64_C(0x3ff5342b569d4f82), UINT64_C(0xbc807abe1db13cad)},
        {UINT64_C(0x3ff5ab07dd485429), UINT64_C(0x3c96324c054647ad)},
        {UINT64_C(0x3ff6247eb03a5585), UINT64_C(0xbc9383c17e40b497)},
        {UINT64_C(0x3ff6a09e667f3bcd), UINT64_C(0xbc9bdd3413b26456)},
        {UINT64_C(0x3ff71f75e8ec5f74), UINT64_C(0xbc816e4786887a99)},
        {UINT64_C(0x3ff7a11473eb0187), UINT64_C(0xbc841577ee04992f)},
        {UINT64_C(0x3ff82589994cce13), UINT64_C(0xbc9d4c1dd41532d8)},
        {UINT64_C(0x3ff8ace5422aa0db), UINT64_C(0x3c96e9f156864b27)},
        {UINT64_C(0x3ff93737b0cdc5e5), UINT64_C(0xbc675fc781b57ebc)},
        {UINT64_C(0x3ff9c49182a3f090), UINT64_C(0x3c7c7c46b071f2be)},
        {UINT64_C(0x3ffa5503b23e255d), UINT64_C(0xbc9d2f6edb8d41e1)},
        {UINT64_C(0x3ffae89f995ad3ad), UINT64_C(0x3c97a1cd345dcc81)},
        {UINT64_C(0x3ffb7f76f2fb5e47), UINT64_C(0xbc75584f7e54ac3b)},
        {UINT64_C(0x3ffc199bdd85529c), UINT64_C(0x3c811065895048dd)},
        {UINT64_C(0x3ffcb720dcef9069), UINT64_C(0x3c7503cbd1e949db)},
        {UINT64_C(0x3ffd5818dcfba487), UINT64_C(0x3c82ed02d75b3707)},
        {UINT64_C(0x3ffdfc97337b9b5f), UINT64_C(0xbc91a5cd4f184b5c)},
        {UINT64_C(0x3ffea4afa2a490da), UINT64_C(0xbc9e9c23179c2893)},
        {UINT64_C(0x3fff50765b6e4540), UINT64_C(0x3c99d3e12dd8a18b)},
    };
    if (x != x) return x;
    if (x > rgsm_exp_value(UINT64_C(0x40862e42fefa39ef))) return INFINITY;
    if (x < rgsm_exp_value(UINT64_C(0xc0874910d52d3052))) return 0.0;

    /* t holds the nearest integer to x * 32 / ln(2) in its low bits.
     * The subtraction by the positive table index below is exact. */
    const double shift = 6755399441055744.0;
    const double t = fma(x, rgsm_exp_value(UINT64_C(0x40471547652b82fe)), shift);
    const double k = t - shift;
    const int j = (int)(rgsm_exp_bits(t) & 31);
    const int m = ((int)k - j) / 32;
    const double l = rgsm_exp_value(UINT64_C(0xbd7718432a1b0e26));
    const double rh = fma(-k, rgsm_exp_value(UINT64_C(0x3f962e42ff000000)), x);
    const double r = fma(-k, l, rh);
    const double tail = rgsm_exp_value(UINT64_C(0xba09ff0342542fc3));
    const double dr = fma(-k, tail, fma(-k, l, rh - r));
    const double th = rgsm_exp_value(table[j][0]);
    const double tl = rgsm_exp_value(table[j][1]);
    if (x < rgsm_exp_value(UINT64_C(0xc086232bdd7abcd2))) {
        return rgsm_exp_refine(r, dr, th, tl, m, 1);
    }

    const double rr = r * r;
    const double q76 = fma(r, rgsm_exp_value(UINT64_C(0x3f2a0197cad13036)),
                           rgsm_exp_value(UINT64_C(0x3f56c170c64fd0a9)));
    const double q54 = fma(r, rgsm_exp_value(UINT64_C(0x3f81111111130864)),
                           rgsm_exp_value(UINT64_C(0x3fa555555554f078)));
    const double q = fma(r, fma(q76, rr, q54),
                         rgsm_exp_value(UINT64_C(0x3fc5555555555555)));
    const double poly = fma(rr, fma(q, r, 0.5), dr);
    const double hi = fma(th, r, th);
    const double s_lo = fma(th, r, th - hi);
    const double lo = s_lo + fma(th, poly, fma(tl, r, tl));
    /* Accept a rounded value only if both endpoints give it. */
    const double left = hi + (lo - 0x1p-63);
    const double right = hi + (lo + 0x1p-63);
    if (left != right) return rgsm_exp_refine(r, dr, th, tl, m, 0);
    return rgsm_exp_value(rgsm_exp_bits(left) + ((rgsm_exp_bits(t) >> 5) << 52));
}

#endif
