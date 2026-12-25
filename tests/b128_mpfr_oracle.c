/* MIT License -- Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org> */
/* Compare the binary128 C ABI with MPFR at precision 113, including subnormals. */
#include "rgsafemath.h"

#include <gmp.h>
#include <mpfr.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

static uint64_t state = 0x123456789abcdef0ULL;

static uint64_t lcg(void) {
    state = state * 6364136223846793005ULL + 1ULL;
    return state;
}

static rgsafemath_binary128_t rnd(void) {
    rgsafemath_binary128_t v;
    v.lo = lcg();
    v.hi = lcg();
    /* Sprinkle specials and subnormals so the oracle is not only normals. */
    switch (lcg() % 16U) {
    case 0:
        v.lo = 0;
        v.hi = 0;
        break;
    case 1:
        v.lo = 0;
        v.hi = 0x8000000000000000ULL;
        break;
    case 2:
        v.lo = 0;
        v.hi = 0x7fff000000000000ULL;
        break;
    case 3:
        v.lo = 1;
        v.hi = 0x7fff800000000000ULL;
        break;
    case 4:
        v.hi = (v.hi & 0x8000ffffffffffffULL);
        break;
    default:
        break;
    }
    return v;
}

static void to_mpfr(mpfr_t x, rgsafemath_binary128_t v) {
    int sign = (v.hi >> 63) != 0;
    unsigned exp = (unsigned)((v.hi >> 48) & 0x7fffU);
    uint64_t frac_hi = v.hi & 0x0000ffffffffffffULL;
    unsigned __int128 frac = ((unsigned __int128)frac_hi << 64) | v.lo;
    if (exp == 0x7fffU) {
        if (frac == 0) {
            mpfr_set_inf(x, sign ? -1 : 1);
        } else {
            mpfr_set_nan(x);
        }
        return;
    }
    if (exp == 0 && frac == 0) {
        mpfr_set_zero(x, sign ? -1 : 1);
        return;
    }
    unsigned __int128 sig = frac;
    long power;
    if (exp == 0) {
        power = -16494;
    } else {
        sig |= (unsigned __int128)1 << 112;
        power = (long)exp - 16383 - 112;
    }
    mpfr_t mag;
    mpfr_init2(mag, 256);
    mpfr_set_uj_2exp(mag, (uintmax_t)sig, power, MPFR_RNDN);
    if ((sig >> 64) != 0) {
        mpfr_t hi;
        mpfr_init2(hi, 256);
        mpfr_set_uj_2exp(hi, (uintmax_t)(sig >> 64), power + 64, MPFR_RNDN);
        mpfr_add(mag, mag, hi, MPFR_RNDN);
        mpfr_clear(hi);
    }
    if (sign) {
        mpfr_neg(x, mag, MPFR_RNDN);
    } else {
        mpfr_set(x, mag, MPFR_RNDN);
    }
    mpfr_clear(mag);
}

static rgsafemath_binary128_t pack_rounded(int sign, mpz_t sig, long target_lsb) {
    rgsafemath_binary128_t out = {0, 0};
    if (mpz_sgn(sig) == 0) {
        out.hi = sign ? 0x8000000000000000ULL : 0;
        return out;
    }
    long msb = target_lsb + (long)mpz_sizeinbase(sig, 2) - 1;
    if (msb > 16383) {
        out.hi = sign ? 0xffff000000000000ULL : 0x7fff000000000000ULL;
        return out;
    }
    unsigned long long expf;
    if (msb >= -16382) {
        mpz_clrbit(sig, mpz_sizeinbase(sig, 2) - 1);
        expf = (unsigned long long)(msb + 16383);
    } else {
        expf = 0;
    }
    unsigned long long w0 = mpz_get_ui(sig);
    mpz_fdiv_q_2exp(sig, sig, 64);
    unsigned long long w1 = mpz_get_ui(sig);
    out.lo = w0;
    out.hi = ((unsigned long long)sign << 63) | (expf << 48) | (w1 & 0xffffffffffffULL);
    return out;
}

/* `x` is the truncation of the exact value toward zero. `sticky` is set when the
   exact magnitude is larger than `x`. Precision must reach past the binary128 round bit.
   `toward_zero` keeps that truncation. Otherwise the result is nearest, ties to even. */
static rgsafemath_binary128_t from_mpfr_sticky(mpfr_t x, int sticky, int toward_zero) {
    rgsafemath_binary128_t out = {0, 0};
    if (mpfr_nan_p(x)) {
        out.hi = 0x7fff800000000000ULL;
        return out;
    }
    int sign = mpfr_signbit(x) != 0;
    if (mpfr_inf_p(x)) {
        out.hi = sign ? 0xffff000000000000ULL : 0x7fff000000000000ULL;
        return out;
    }
    if (mpfr_zero_p(x)) {
        out.hi = sign ? 0x8000000000000000ULL : 0;
        return out;
    }
    mpz_t sig;
    mpz_init(sig);
    long scale = (long)mpfr_get_z_2exp(sig, x);
    if (mpz_sgn(sig) < 0) {
        mpz_abs(sig, sig);
    }
    long bits = (long)mpz_sizeinbase(sig, 2);
    long msb = scale + bits - 1;
    if (msb > 16383) {
        out.hi = sign ? 0xffff000000000000ULL : 0x7fff000000000000ULL;
        mpz_clear(sig);
        return out;
    }
    if (msb < -16495) {
        out.hi = sign ? 0x8000000000000000ULL : 0;
        mpz_clear(sig);
        return out;
    }
    if (msb == -16495) {
        int tie = mpz_popcount(sig) == 1 && !sticky;
        out.hi = sign ? 0x8000000000000000ULL : 0;
        out.lo = (toward_zero || tie) ? 0 : 1;
        mpz_clear(sig);
        return out;
    }
    long prec = msb >= -16382 ? 113 : msb + 16495;
    long target_lsb = msb - (prec - 1);
    long drop = bits - prec;
    if (drop < 0) {
        mpz_mul_2exp(sig, sig, (unsigned long)(-drop));
    } else if (drop > 0) {
        int round_bit = mpz_tstbit(sig, (unsigned long)(drop - 1));
        int low = sticky;
        if (drop >= 2) {
            mpz_t extra;
            mpz_init(extra);
            mpz_fdiv_r_2exp(extra, sig, (unsigned long)(drop - 1));
            if (mpz_sgn(extra) != 0) {
                low = 1;
            }
            mpz_clear(extra);
        }
        mpz_fdiv_q_2exp(sig, sig, (unsigned long)drop);
        if (!toward_zero && round_bit && (low || mpz_tstbit(sig, 0))) {
            mpz_add_ui(sig, sig, 1);
        }
    }
    out = pack_rounded(sign, sig, target_lsb);
    mpz_clear(sig);
    return out;
}

static rgsafemath_binary128_t from_mpfr(mpfr_t x) {
    return from_mpfr_sticky(x, 0, 0);
}

static int is_nan(rgsafemath_binary128_t a) {
    return (a.hi & 0x7fff000000000000ULL) == 0x7fff000000000000ULL && (a.lo | (a.hi & 0x0000ffffffffffffULL)) != 0;
}

static rgsafemath_binary128_t quiet(rgsafemath_binary128_t a) {
    a.hi |= 0x0000800000000000ULL;
    return a;
}

/* MPFR carries no NaN payload, so the expected NaN is rebuilt from the operands.
 * The first NaN operand in operand order wins, with its quiet bit set.
 * An invalid operation with no NaN operand gives the positive canonical quiet NaN. */
static rgsafemath_binary128_t nan_rule(rgsafemath_binary128_t expect, const rgsafemath_binary128_t *ops, int count) {
    if (!is_nan(expect)) {
        return expect;
    }
    for (int i = 0; i < count; ++i) {
        if (is_nan(ops[i])) {
            return quiet(ops[i]);
        }
    }
    rgsafemath_binary128_t canon = {0, 0x7fff800000000000ULL};
    return canon;
}

/* Bitwise equality, NaN sign and payload included. */
static int same(rgsafemath_binary128_t a, rgsafemath_binary128_t b) {
    return a.lo == b.lo && a.hi == b.hi;
}

/* MPFR drops the payload of a NaN, so a NaN round trip only checks that it stays a NaN. */
static int round_trip(rgsafemath_binary128_t a, rgsafemath_binary128_t b) {
    if (is_nan(a) && is_nan(b)) {
        return 1;
    }
    return same(a, b);
}

static rgsafemath_binary128_t neg_bits(rgsafemath_binary128_t a) {
    a.hi ^= 0x8000000000000000ULL;
    return a;
}

static rgsafemath_binary128_t ours_add(rgsafemath_binary128_t a, rgsafemath_binary128_t b) {
    rgsafemath_binary128_t o;
    if (rgsafemath_binary128_add(&a, &b, &o) != 0) {
        fprintf(stderr, "add status\n");
        exit(1);
    }
    return o;
}

static rgsafemath_binary128_t ours_sub(rgsafemath_binary128_t a, rgsafemath_binary128_t b) {
    rgsafemath_binary128_t o;
    if (rgsafemath_binary128_sub(&a, &b, &o) != 0) {
        fprintf(stderr, "sub status\n");
        exit(1);
    }
    return o;
}

static rgsafemath_binary128_t ours_mul(rgsafemath_binary128_t a, rgsafemath_binary128_t b) {
    rgsafemath_binary128_t o;
    if (rgsafemath_binary128_mul(&a, &b, &o) != 0) {
        fprintf(stderr, "mul status\n");
        exit(1);
    }
    return o;
}

static rgsafemath_binary128_t ours_div(rgsafemath_binary128_t a, rgsafemath_binary128_t b) {
    rgsafemath_binary128_t o;
    if (rgsafemath_binary128_div(&a, &b, &o) != 0) {
        fprintf(stderr, "div status\n");
        exit(1);
    }
    return o;
}

static rgsafemath_binary128_t ours_sqrt(rgsafemath_binary128_t a) {
    rgsafemath_binary128_t o;
    if (rgsafemath_binary128_sqrt(&a, &o) != 0) {
        fprintf(stderr, "sqrt status\n");
        exit(1);
    }
    return o;
}

static rgsafemath_binary128_t ours_fma(rgsafemath_binary128_t a, rgsafemath_binary128_t b, rgsafemath_binary128_t c) {
    rgsafemath_binary128_t o;
    if (rgsafemath_binary128_fma(&a, &b, &c, &o) != 0) {
        fprintf(stderr, "fma status\n");
        exit(1);
    }
    return o;
}

/* Short subnormals keep an even least-bit exponent, so the square root has to
   normalize the significand before it shifts. Widths 1 through 112 are
   `2^(k-1) + 1`, and the least subnormal is the exact power of two. */
static void check_short_subnormals(int *mismatches) {
    mpfr_t a, r;
    mpfr_init2(a, 256);
    mpfr_init2(r, 256);
    rgsafemath_binary128_t in[112];
    rgsafemath_binary128_t near_e[112];
    rgsafemath_binary128_t tz_e[112];
    for (int k = 1; k <= 112; ++k) {
        rgsafemath_binary128_t v = {0, 0};
        int bit = k - 1;
        v.lo = 1;
        if (bit == 0) {
            v.lo = 2;
        } else if (bit < 64) {
            v.lo |= 1ULL << bit;
        } else {
            v.hi = 1ULL << (bit - 64);
        }
        in[k - 1] = v;
        to_mpfr(a, v);
        int inexact = mpfr_sqrt(r, a, MPFR_RNDZ);
        near_e[k - 1] = from_mpfr_sticky(r, inexact != 0, 0);
        tz_e[k - 1] = from_mpfr_sticky(r, inexact != 0, 1);
        rgsafemath_binary128_t got = ours_sqrt(v);
        if (!same(got, near_e[k - 1])) {
            fprintf(stderr,
                    "short scalar k=%d got %016llx:%016llx expect %016llx:%016llx\n", k,
                    (unsigned long long)got.hi, (unsigned long long)got.lo,
                    (unsigned long long)near_e[k - 1].hi, (unsigned long long)near_e[k - 1].lo);
            (*mismatches)++;
        }
    }
    rgsafemath_binary128_t got[112];
    if (rgsafemath_binary128_sqrt_slice(in, got, 112, NULL) != 0) {
        fprintf(stderr, "short slice status\n");
        (*mismatches)++;
    } else {
        for (int i = 0; i < 112; ++i) {
            if (!same(got[i], near_e[i])) {
                fprintf(stderr, "short slice nearest i=%d\n", i);
                (*mismatches)++;
            }
        }
    }
    rgsafemath_binary128_opts_t opts = {0};
    opts.arith = 2;
    opts.threads = 4;
    opts.tier = 1;
    if (rgsafemath_binary128_sqrt_slice(in, got, 112, &opts) != 0) {
        fprintf(stderr, "short toward-zero slice status\n");
        (*mismatches)++;
    } else {
        for (int i = 0; i < 112; ++i) {
            if (!same(got[i], tz_e[i])) {
                fprintf(stderr,
                        "short slice toward zero i=%d got %016llx:%016llx expect %016llx:%016llx\n",
                        i, (unsigned long long)got[i].hi, (unsigned long long)got[i].lo,
                        (unsigned long long)tz_e[i].hi, (unsigned long long)tz_e[i].lo);
                (*mismatches)++;
            }
        }
    }
    rgsafemath_binary128_t least = {1, 0};
    to_mpfr(a, least);
    int inexact = mpfr_sqrt(r, a, MPFR_RNDZ);
    rgsafemath_binary128_t near = from_mpfr_sticky(r, inexact != 0, 0);
    rgsafemath_binary128_t tz = from_mpfr_sticky(r, inexact != 0, 1);
    rgsafemath_binary128_t got1 = ours_sqrt(least);
    if (!same(got1, near)) {
        fprintf(stderr, "least subnormal sqrt\n");
        (*mismatches)++;
    }
    opts.arith = 2;
    rgsafemath_binary128_t gotz;
    if (rgsafemath_binary128_sqrt_slice(&least, &gotz, 1, &opts) != 0 || !same(gotz, tz)) {
        fprintf(stderr, "least subnormal toward zero\n");
        (*mismatches)++;
    }
    mpfr_clear(a);
    mpfr_clear(r);
}

int main(void) {
    mpfr_t a, b, c, r;
    mpfr_init2(a, 128);
    mpfr_init2(b, 128);
    mpfr_init2(c, 128);
    mpfr_init2(r, 256);
    int mismatches = 0;
    const int n = 2000;
    for (int i = 0; i < n; ++i) {
        rgsafemath_binary128_t xa = rnd();
        rgsafemath_binary128_t xb = rnd();
        rgsafemath_binary128_t xc = rnd();
        to_mpfr(a, xa);
        to_mpfr(b, xb);
        to_mpfr(c, xc);
        if (!round_trip(xa, from_mpfr(a)) || !round_trip(xb, from_mpfr(b)) || !round_trip(xc, from_mpfr(c))) {
            fprintf(stderr, "roundtrip failed i=%d a %016llx:%016llx -> %016llx:%016llx\n", i,
                    (unsigned long long)xa.hi, (unsigned long long)xa.lo, (unsigned long long)from_mpfr(a).hi,
                    (unsigned long long)from_mpfr(a).lo);
            return 1;
        }
        int op;
        rgsafemath_binary128_t got, expect;
        for (op = 0; op < 6; ++op) {
            int inexact = 0;
            switch (op) {
            case 0:
                inexact = mpfr_add(r, a, b, MPFR_RNDZ);
                got = ours_add(xa, xb);
                break;
            case 1:
                inexact = mpfr_sub(r, a, b, MPFR_RNDZ);
                got = ours_sub(xa, xb);
                break;
            case 2:
                inexact = mpfr_mul(r, a, b, MPFR_RNDZ);
                got = ours_mul(xa, xb);
                break;
            case 3:
                inexact = mpfr_div(r, a, b, MPFR_RNDZ);
                got = ours_div(xa, xb);
                break;
            case 4:
                inexact = mpfr_sqrt(r, a, MPFR_RNDZ);
                got = ours_sqrt(xa);
                break;
            default:
                inexact = mpfr_fma(r, a, b, c, MPFR_RNDZ);
                got = ours_fma(xa, xb, xc);
                break;
            }
            expect = from_mpfr_sticky(r, inexact != 0, 0);
            rgsafemath_binary128_t ops[3] = {xa, xb, xc};
            int count = 2;
            if (op == 1) {
                ops[1] = neg_bits(xb);
            } else if (op == 4) {
                count = 1;
            } else if (op == 5) {
                count = 3;
            }
            expect = nan_rule(expect, ops, count);
            if (!same(got, expect)) {
                if (mismatches < 8) {
                    fprintf(stderr, "mismatch op=%d i=%d got %016llx:%016llx expect %016llx:%016llx\n", op, i,
                            (unsigned long long)got.hi, (unsigned long long)got.lo, (unsigned long long)expect.hi,
                            (unsigned long long)expect.lo);
                }
                mismatches++;
            }
        }
    }
    /* Reductions keep the earliest NaN of the input, sign and payload included. */
    rgsafemath_binary128_t na = {0x5555, 0x7fff800000000002ULL};
    rgsafemath_binary128_t nb = {0x1111222233334444ULL, 0xffff400000000001ULL};
    rgsafemath_binary128_t one = {0, 0x3fff000000000000ULL};
    rgsafemath_binary128_t xs[4] = {one, na, nb, one};
    rgsafemath_binary128_t ys[4] = {one, one, one, one};
    rgsafemath_binary128_opts_t o = {0, 0, 0, 1, 1, 0, 0, 0};
    for (uint32_t acc = 0; acc < 3; ++acc) {
        o.accumulate = acc;
        rgsafemath_binary128_t got = {0, 0};
        if (rgsafemath_binary128_sum(xs, 4, &o, &got) != 0 || !same(got, quiet(na))) {
            fprintf(stderr, "sum nan payload accumulate=%u\n", acc);
            mismatches++;
        }
        if (rgsafemath_binary128_dot(xs, ys, 4, &o, &got) != 0 || !same(got, quiet(na))) {
            fprintf(stderr, "dot nan payload accumulate=%u\n", acc);
            mismatches++;
        }
        if (rgsafemath_binary128_dot(ys, xs, 4, &o, &got) != 0 || !same(got, quiet(na))) {
            fprintf(stderr, "dot nan payload accumulate=%u\n", acc);
            mismatches++;
        }
        rgsafemath_binary128_t c1 = {0, 0};
        if (rgsafemath_binary128_gemm(xs, ys, &c1, 1, 1, 4, &o) != 0 || !same(c1, quiet(na))) {
            fprintf(stderr, "gemm nan payload accumulate=%u\n", acc);
            mismatches++;
        }
    }
    check_short_subnormals(&mismatches);
    mpfr_clear(a);
    mpfr_clear(b);
    mpfr_clear(c);
    mpfr_clear(r);
    if (mismatches != 0) {
        fprintf(stderr, "MPFR oracle mismatches: %d\n", mismatches);
        return 1;
    }
    printf("MPFR oracle matched %d binary128 operations\n", n * 6);
    printf("MPFR oracle matched short subnormal square roots\n");
    return 0;
}
