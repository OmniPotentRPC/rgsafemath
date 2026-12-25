/* MIT License -- Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org> */
/* Independent binary128 reference. MPFR at precision 113, round-to-nearest-even. */
#include <mpfr.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

static void export_limbs(mpz_t z, uint64_t *lo, uint64_t *hi) {
    mpz_t tmp;
    mpz_init(tmp);
    *lo = mpz_get_ui(z);
    mpz_fdiv_q_2exp(tmp, z, 64);
    *hi = mpz_get_ui(tmp);
    mpz_clear(tmp);
}

static void set_bits(mpfr_t x, uint64_t lo, uint64_t hi) {
    unsigned sign = (unsigned)(hi >> 63);
    unsigned exp = (unsigned)((hi >> 48) & 0x7fff);
    mpz_t mag;
    mpz_init(mag);
    mpz_set_ui(mag, hi & 0x0000ffffffffffffULL);
    mpz_mul_2exp(mag, mag, 64);
    mpz_add_ui(mag, mag, lo);
    if (exp == 0x7fff) {
        if (mpz_sgn(mag) == 0) {
            mpfr_set_inf(x, sign ? -1 : 1);
        } else {
            mpfr_set_nan(x);
        }
    } else if (exp == 0) {
        if (mpz_sgn(mag) == 0) {
            mpfr_set_zero(x, sign ? -1 : 1);
        } else {
            mpfr_set_z(x, mag, MPFR_RNDN);
            mpfr_mul_2si(x, x, -16494, MPFR_RNDN);
            if (sign) {
                mpfr_neg(x, x, MPFR_RNDN);
            }
        }
    } else {
        mpz_setbit(mag, 112);
        mpfr_set_z(x, mag, MPFR_RNDN);
        mpfr_mul_2si(x, x, (long)exp - 16383 - 112, MPFR_RNDN);
        if (sign) {
            mpfr_neg(x, x, MPFR_RNDN);
        }
    }
    mpz_clear(mag);
}

static void get_bits(mpfr_t x, uint64_t *lo, uint64_t *hi) {
    if (mpfr_nan_p(x)) {
        *lo = 0;
        *hi = 0x7fff800000000000ULL;
        return;
    }
    int sign = mpfr_signbit(x) ? 1 : 0;
    if (mpfr_inf_p(x)) {
        *lo = 0;
        *hi = sign ? 0xffff000000000000ULL : 0x7fff000000000000ULL;
        return;
    }
    if (mpfr_zero_p(x)) {
        *lo = 0;
        *hi = sign ? 0x8000000000000000ULL : 0;
        return;
    }
    mpz_t z;
    mpz_init(z);
    mpfr_exp_t e = mpfr_get_z_2exp(z, x);
    if (mpz_sgn(z) < 0) {
        mpz_neg(z, z);
    }
    size_t bits = mpz_sizeinbase(z, 2);
    long msb = (long)e + (long)bits - 1;
    if (msb > 16383) {
        *lo = 0;
        *hi = sign ? 0xffff000000000000ULL : 0x7fff000000000000ULL;
        mpz_clear(z);
        return;
    }
    if (msb < -16382) {
        long sh = (long)e + 16494;
        if (sh > 0) {
            mpz_mul_2exp(z, z, (mp_bitcnt_t)sh);
        } else if (sh < 0) {
            mpz_fdiv_q_2exp(z, z, (mp_bitcnt_t)(-sh));
        }
        uint64_t lo_b = 0, hi_b = 0;
        export_limbs(z, &lo_b, &hi_b);
        *lo = lo_b;
        *hi = ((uint64_t)sign << 63) | (hi_b & 0x0000ffffffffffffULL);
        mpz_clear(z);
        return;
    }
    if ((long)bits > 113) {
        mpz_fdiv_q_2exp(z, z, (mp_bitcnt_t)(bits - 113));
    } else if ((long)bits < 113) {
        mpz_mul_2exp(z, z, (mp_bitcnt_t)(113 - bits));
    }
    mpz_clrbit(z, 112);
    uint64_t lo_b = 0, hi_b = 0;
    export_limbs(z, &lo_b, &hi_b);
    *lo = lo_b;
    *hi = ((uint64_t)sign << 63) | ((uint64_t)(msb + 16383) << 48) | (hi_b & 0x0000ffffffffffffULL);
    mpz_clear(z);
}

static uint64_t lcg(uint64_t *s) {
    *s = *s * 6364136223846793005ULL + 1ULL;
    return *s;
}

static void random_finite(uint64_t *state, uint64_t *lo, uint64_t *hi) {
    uint64_t kind = lcg(state) % 10;
    uint64_t frac_lo = lcg(state);
    uint64_t frac_hi = lcg(state) & 0x0000ffffffffffffULL;
    unsigned sign = (unsigned)(lcg(state) & 1);
    unsigned exp;
    if (kind == 0) {
        exp = 0;
        if ((frac_lo | frac_hi) == 0) {
            frac_lo = 1;
        }
    } else if (kind == 1) {
        exp = 1;
        frac_lo = 0;
        frac_hi = 0;
    } else if (kind == 2) {
        exp = 0x7ffe;
    } else {
        exp = 1 + (unsigned)(lcg(state) % 0x7ffd);
    }
    *lo = frac_lo;
    *hi = ((uint64_t)sign << 63) | ((uint64_t)exp << 48) | frac_hi;
}

static int nan_bits(uint64_t lo, uint64_t hi) {
    return (hi & 0x7fff000000000000ULL) == 0x7fff000000000000ULL && (lo | (hi & 0x0000ffffffffffffULL)) != 0;
}

/* MPFR carries no NaN payload. The earliest NaN operand keeps its sign and payload,
 * quieted. An invalid operation with no NaN operand gives the canonical quiet NaN. */
static void nan_rule(uint64_t *lo, uint64_t *hi, uint64_t alo, uint64_t ahi, uint64_t blo, uint64_t bhi,
                     uint64_t clo, uint64_t chi, int count) {
    if (!nan_bits(*lo, *hi)) {
        return;
    }
    uint64_t los[3] = {alo, blo, clo};
    uint64_t his[3] = {ahi, bhi, chi};
    *lo = 0;
    *hi = 0x7fff800000000000ULL;
    for (int i = 0; i < count; ++i) {
        if (nan_bits(los[i], his[i])) {
            *lo = los[i];
            *hi = his[i] | 0x0000800000000000ULL;
            return;
        }
    }
}

static void emit(const char *op, uint64_t alo, uint64_t ahi, uint64_t blo, uint64_t bhi,
                 uint64_t clo, uint64_t chi, uint64_t rlo, uint64_t rhi) {
    printf("%s %016llx %016llx %016llx %016llx %016llx %016llx %016llx %016llx\n", op,
           (unsigned long long)alo, (unsigned long long)ahi, (unsigned long long)blo,
           (unsigned long long)bhi, (unsigned long long)clo, (unsigned long long)chi,
           (unsigned long long)rlo, (unsigned long long)rhi);
}

static void cr(mpfr_t r, int ternary) {
    mpfr_subnormalize(r, ternary, MPFR_RNDN);
}

int main(void) {
    /* MPFR's exponent counts a significand in [1/2, 1). Binary128's largest
     * finite power is 2^16383 and its smallest subnormal is 2^-16494. */
    mpfr_set_emin(-16493);
    mpfr_set_emax(16384);
    mpfr_t a, b, c, r;
    mpfr_init2(a, 113);
    mpfr_init2(b, 113);
    mpfr_init2(c, 113);
    mpfr_init2(r, 113);
    uint64_t state = 0x5a17c0deULL;
    for (int i = 0; i < 400; i++) {
        uint64_t alo, ahi, blo, bhi, rlo, rhi;
        random_finite(&state, &alo, &ahi);
        random_finite(&state, &blo, &bhi);
        if (i % 7 == 0) {
            ahi = (ahi & 0x8000ffffffffffffULL) | 0x7fff000000000000ULL;
            alo |= 1;
        }
        if (i % 5 == 0) {
            bhi = (bhi & 0x8000ffffffffffffULL) | 0x7fff000000000000ULL;
            blo |= 1;
        }
        set_bits(a, alo, ahi);
        set_bits(b, blo, bhi);
        cr(r, mpfr_add(r, a, b, MPFR_RNDN));
        get_bits(r, &rlo, &rhi);
        nan_rule(&rlo, &rhi, alo, ahi, blo, bhi, 0, 0, 2);
        emit("add", alo, ahi, blo, bhi, 0, 0, rlo, rhi);
        cr(r, mpfr_sub(r, a, b, MPFR_RNDN));
        get_bits(r, &rlo, &rhi);
        nan_rule(&rlo, &rhi, alo, ahi, blo, bhi ^ 0x8000000000000000ULL, 0, 0, 2);
        emit("sub", alo, ahi, blo, bhi, 0, 0, rlo, rhi);
        cr(r, mpfr_mul(r, a, b, MPFR_RNDN));
        get_bits(r, &rlo, &rhi);
        nan_rule(&rlo, &rhi, alo, ahi, blo, bhi, 0, 0, 2);
        emit("mul", alo, ahi, blo, bhi, 0, 0, rlo, rhi);
        cr(r, mpfr_div(r, a, b, MPFR_RNDN));
        get_bits(r, &rlo, &rhi);
        nan_rule(&rlo, &rhi, alo, ahi, blo, bhi, 0, 0, 2);
        emit("div", alo, ahi, blo, bhi, 0, 0, rlo, rhi);
        cr(r, mpfr_sqrt(r, a, MPFR_RNDN));
        get_bits(r, &rlo, &rhi);
        nan_rule(&rlo, &rhi, alo, ahi, 0, 0, 0, 0, 1);
        emit("sqrt", alo, ahi, 0, 0, 0, 0, rlo, rhi);
        uint64_t clo, chi;
        random_finite(&state, &clo, &chi);
        if (i % 3 == 0) {
            chi = (chi & 0x8000ffffffffffffULL) | 0x7fff000000000000ULL;
            clo |= 1;
        }
        set_bits(c, clo, chi);
        cr(r, mpfr_fma(r, a, b, c, MPFR_RNDN));
        get_bits(r, &rlo, &rhi);
        nan_rule(&rlo, &rhi, alo, ahi, blo, bhi, clo, chi, 3);
        emit("fma", alo, ahi, blo, bhi, clo, chi, rlo, rhi);
    }
    /* Decimal 0.1, correctly rounded. */
    cr(r, mpfr_set_str(r, "0.1", 10, MPFR_RNDN));
    uint64_t rlo, rhi;
    get_bits(r, &rlo, &rhi);
    emit("dec", 0, 0, 0, 0, 0, 0, rlo, rhi);
    cr(r, mpfr_set_str(r, "1e-4960", 10, MPFR_RNDN));
    get_bits(r, &rlo, &rhi);
    emit("tiny", 0, 0, 0, 0, 0, 0, rlo, rhi);
    mpfr_clears(a, b, c, r, (mpfr_ptr)0);
    return 0;
}
