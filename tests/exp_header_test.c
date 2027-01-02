/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Rohit Goswami
 *
 * rgsafemath_exp.h without the Rust library: the fused product, the
 * exponential of one number and the exponential of an array. The digests are
 * the same on every CPU and with every compiler.
 */
#include "rgsafemath_exp.h"

#include <stdio.h>

static uint64_t state = 1;

static uint64_t next(void) {
    state = state * UINT64_C(6364136223846793005) + 1442695040888963407u;
    return state ^ (state >> 32);
}

/* A number with a random sign and significand and this biased exponent.
 * Every other one ends in zeros, which makes ties. */
static double number(int exponent) {
    uint64_t word = next();
    if (next() & 1) word &= ~((UINT64_C(1) << (next() % 52)) - 1);
    if (exponent < 0) exponent = 0;
    if (exponent > 2047) exponent = 2047;
    return rgsm_exp_value((word & UINT64_C(0x800fffffffffffff)) | ((uint64_t)exponent << 52));
}

static int same(double a, double b) {
    return rgsm_exp_bits(a) == rgsm_exp_bits(b) || (a != a && b != b);
}

static uint64_t digest = 0;

static void record(double value) {
    const uint64_t word = value != value ? UINT64_C(0x7ff8000000000000) : rgsm_exp_bits(value);
    digest = (digest ^ word) * UINT64_C(1099511628211);
    digest ^= digest >> 29;
}

static int check_digest(const char *name, uint64_t expected) {
    if (digest == expected) {
        digest = 0;
        return 0;
    }
    fprintf(stderr, "%s: digest %016llx, expected %016llx\n", name, (unsigned long long)digest,
            (unsigned long long)expected);
    return 1;
}

/* The entry point takes the instruction where the CPU has it, so this also
 * compares the software with the hardware. */
static int check_fma(double a, double b, double c) {
    const double value = rgsafemath_fma_scalar(a, b, c);
    const double soft = rgsm_fma_soft(a, b, c);
    const double integer = rgsm_fma_integer(a, b, c);
    record(value);
    if (same(value, soft) && same(value, integer)) return 0;
    fprintf(stderr, "fma(%a, %a, %a) = %a, software %a, integers %a\n", a, b, c, value, soft,
            integer);
    return 1;
}

static int fma_cases(void) {
    /* Expected values from exact rational arithmetic. */
    static const struct {
        double a, b, c;
        uint64_t expected;
    } cases[] = {
        /* The low half of a square */
        {0x1.0000002p+0, 0x1.0000002p+0, -0x1p+0, UINT64_C(0x3e50000001000000)},
        /* A tie that the product breaks */
        {0x1.0000000000001p+0, 0x1.0000000000001p-53, 0x1p+0, UINT64_C(0x3ff0000000000001)},
        /* A tie to even */
        {0x1p-27, 0x1p-26, 0x1p+0, UINT64_C(0x3ff0000000000000)},
        /* A tie broken in the last of 106 bits */
        {0x1.0000000000001p-27, 0x1.fffffffffffffp-27, 0x1p+0, UINT64_C(0x3ff0000000000001)},
        /* All but the last bits cancel */
        {0x1.0000000000001p+0, 0x1.fffffffffffffp-1, -0x1p+0, UINT64_C(0x3c9ffffffffffffe)},
        /* Positive zero from opposite terms */
        {-0x1p+0, 0x1p+0, 0x1p+0, UINT64_C(0x0000000000000000)},
        /* Negative zero */
        {-0.0, 0x1.8p+1, -0.0, UINT64_C(0x8000000000000000)},
        /* The sign of a product that underflows */
        {0x1p-1, -0x0.0000000000001p-1022, 0.0, UINT64_C(0x8000000000000000)},
        /* Half the smallest number */
        {0x0.0000000000001p-1022, 0x1p-1, 0.0, UINT64_C(0x0000000000000000)},
        /* Just above half the smallest number */
        {0x1p-537, 0x1.0000000000001p-538, 0.0, UINT64_C(0x0000000000000001)},
        /* A subnormal tie to even */
        {0x0.0000000000002p-1022, 0x1.8p-1, 0x0.0000000000002p-1022, UINT64_C(0x0000000000000004)},
        /* Two roundings would miss this subnormal */
        {0x1.0000000000001p-540, 0x1p-535, 0x0.0000000000002p-1022, UINT64_C(0x0000000000000003)},
        /* A subnormal minus a tiny product */
        {0x1p-600, -0x1p-600, 0x0.8p-1022, UINT64_C(0x0008000000000000)},
        /* A carry into the smallest normal number */
        {0x0.fffffffffffffp-1022, 0x1p+0, 0x0.0000000000001p-1022, UINT64_C(0x0010000000000000)},
        /* Rounding up into the normal range */
        {0x1.fffffffffffffp-512, 0x1p-511, 0.0, UINT64_C(0x0010000000000000)},
        /* The product overflows and the sum does not */
        {0x1.fffffffffffffp+1023, 0x1p+1, -0x1.fffffffffffffp+1023, UINT64_C(0x7fefffffffffffff)},
        /* The largest number */
        {0x1.fffffffffffffp+1023, 0x1p+0, 0x1.fffffffffffffp+969, UINT64_C(0x7fefffffffffffff)},
        /* Overflow by a tie */
        {0x1.fffffffffffffp+1023, 0x1p+0, 0x1p+970, UINT64_C(0x7ff0000000000000)},
        /* Negative overflow */
        {0x1p+1000, -0x1p+1000, 0x1p+1023, UINT64_C(0xfff0000000000000)},
        /* Huge times tiny */
        {0x1.8p+1023, 0x0.0000000000002p-1022, 0x1p-3, UINT64_C(0x3fc0000000000030)},
        /* An addend far below the product */
        {0x1.0000000000001p+600, 0x1.0000000000001p+400, -0x0.0000000000001p-1022,
         UINT64_C(0x7e70000000000002)},
    };
    const double special[] = {
        0.0, 1.0, 1.5, DBL_MIN, DBL_MIN / 2, DBL_MIN * DBL_EPSILON, DBL_MAX, DBL_MAX / 2,
        DBL_EPSILON, 1.0 / DBL_EPSILON, 1.0 + DBL_EPSILON, INFINITY, NAN,
    };
    const int count = (int)(sizeof(special) / sizeof(*special));
    for (size_t i = 0; i < sizeof(cases) / sizeof(*cases); ++i) {
        const double value = rgsafemath_fma_scalar(cases[i].a, cases[i].b, cases[i].c);
        if (check_fma(cases[i].a, cases[i].b, cases[i].c)) return 1;
        if (rgsm_exp_bits(value) != cases[i].expected) {
            fprintf(stderr, "fma case %d = %a, expected %a\n", (int)i, value,
                    rgsm_exp_value(cases[i].expected));
            return 1;
        }
    }
    for (int i = 0; i < 8 * count * count * count; ++i) {
        const int j = i / 8;
        const double a = special[j % count], b = special[j / count % count];
        const double c = special[j / count / count];
        if (check_fma(i & 1 ? -a : a, i & 2 ? -b : b, i & 4 ? -c : c)) return 1;
    }
    for (int i = 0; i < 1500000; ++i) {
        /* A product anywhere, one near overflow, and one near the smallest
         * numbers, with an addend within 64 powers of two of it or free. */
        const int ea = (int)(next() % 2047);
        const int product = i % 3 == 0   ? (int)(next() % 2047)
                            : i % 3 == 1 ? 2050 - (int)(next() % 8)
                                         : 8 - (int)(next() % 64);
        const double a = number(ea), b = number(product - ea + 1023);
        const double c = number(next() % 4 == 0 ? (int)(next() % 2048)
                                                : product + (int)(next() % 128) - 64);
        if (check_fma(a, b, c)) return 1;
        /* The addend cancels all of the product but the last bits. */
        const double near = -(a * b);
        if (near - near == 0.0 &&
            check_fma(a, b, rgsm_exp_value(rgsm_exp_bits(near) ^ (next() & 3)))) return 1;
    }
    return check_digest("fma", UINT64_C(0x692370a8446eb8b9));
}

enum { LENGTH = 3160 };

/* The array function on x, also in place, against one call per value. */
static int check_array(const double *x, size_t n) {
    static double out[LENGTH + 1];
    out[n] = 42.0;
    rgsafemath_exp_array(x, out, n);
    if (out[n] != 42.0) {
        fprintf(stderr, "exp_array writes past %d values\n", (int)n);
        return 1;
    }
    for (int pass = 0; pass < 2; ++pass) {
        for (size_t i = 0; i < n; ++i) {
            const double one = rgsafemath_exp_scalar(x[i]);
            const double soft = rgsm_exp_soft(x[i]), split = rgsm_exp_split(x[i]);
            if (same(out[i], one) && same(soft, one) && same(split, one)) continue;
            fprintf(stderr, "exp(%a) = %a, in an array of %d %a, without FMA %a and %a\n", x[i],
                    one, (int)n, out[i], soft, split);
            return 1;
        }
        memcpy(out, x, n * sizeof(*x));
        rgsafemath_exp_array(out, out, n);
    }
    return 0;
}

static int exp_cases(void) {
    static double x[LENGTH];
    const double edge[] = {
        -INFINITY, -DBL_MAX, -746, -745.1332191019411, -740, -709, -708.3964185322641,
        -706, -1, -DBL_MIN, -0.0, 0.0, DBL_MIN, 1, 709, 709.782712893384, 710, DBL_MAX,
        INFINITY, NAN,
    };
    const int count = (int)(sizeof(edge) / sizeof(*edge));
    /* Each edge at each place of a short array of ordinary numbers. */
    for (int e = 0; e < 3 * count; ++e) {
        const double middle = edge[e / 3];
        const double value = e % 3 == 0 || middle - middle != 0.0 ? middle
                             : nextafter(middle, e % 3 == 1 ? -INFINITY : INFINITY);
        for (int n = 0; n <= 9; ++n) {
            for (int place = 0; place <= n; ++place) {
                for (int i = 0; i < n; ++i) x[i] = i == place ? value : 0.25 * i - 1.0;
                if (check_array(x, (size_t)n)) return 1;
            }
        }
    }
    for (int round = 0; round < 300; ++round) {
        const int range = round % 3;
        for (int i = 0; i < LENGTH; ++i) {
            const double unit = (double)(next() >> 11) / 9007199254740992.0;
            /* Normal results, all results, and those of a Morse pair. The
             * product keeps x the same under contraction. */
            const double width = range == 0 ? 1417.0 : range == 1 ? 1470.0 : 54.0;
            x[i] = rgsm_exp_product(width, unit) -
                   (range == 0 ? 708.0 : range == 1 ? 750.0 : 48.0);
            if (range != 1) record(rgsafemath_exp_scalar(x[i]));
        }
        if (check_array(x, LENGTH - (size_t)(round % 5))) return 1;
    }
    return check_digest("exp", UINT64_C(0x9c3ce3d3c3782041));
}

int main(void) {
    return fma_cases() || exp_cases();
}
