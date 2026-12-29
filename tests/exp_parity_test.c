/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Rohit Goswami
 */
#include "rgsafemath.h"
#include "rgsafemath_exp.h"

#include <float.h>
#include <stdio.h>

static int check(double x) {
    const double expected = rgsafemath_exp_certified(x);
    const double actual = rgsafemath_exp_scalar(x);
    if (memcmp(&actual, &expected, sizeof(actual)) == 0) return 0;
    fprintf(stderr, "exp(%a) differs: header %a, library %a\n", x, actual, expected);
    return 1;
}

static int check_scale(double hi, double lo, int m, uint64_t expected) {
    const double value = rgsm_exp_scale(hi, lo, m);
    if (rgsm_exp_bits(value) == expected) return 0;
    fprintf(stderr, "scale(%a, %a, %d) = %a, expected %a\n",
            hi, lo, m, value, rgsm_exp_value(expected));
    return 1;
}

static int subnormal_cases(void) {
    /* At 192, 320 and 512 bits, exp(x) * 2^1074 is
     * 278442931975315.49353178..., just below a midpoint. */
    const double x = rgsm_exp_value(UINT64_C(0xc08639704ebcb606));
    if (check(x)) return 1;
    if (rgsm_exp_bits(rgsafemath_exp_scalar(x)) != UINT64_C(0xfd3e0c0cf493)) {
        fprintf(stderr, "exp(%a) misses the high-precision reference\n", x);
        return 1;
    }
    const double second = rgsm_exp_value(UINT64_C(0xc08631f885e2f19e));
    if (check(second)) return 1;
    if (rgsm_exp_bits(rgsafemath_exp_scalar(second)) != UINT64_C(0x28416905eef76)) {
        fprintf(stderr, "exp(%a) misses the high-precision reference\n", second);
        return 1;
    }
    const double small = DBL_EPSILON / 16;
    const uint64_t one = UINT64_C(1) << 52;
    for (int shift = 1; shift <= 53; ++shift) {
        const uint64_t lower = one >> shift;
        const uint64_t midpoint = (lower << shift) + (UINT64_C(1) << (shift - 1));
        const double hi = (double)midpoint * DBL_EPSILON;
        const int m = -1022 - shift;
        if (check_scale(hi, -small, m, lower) ||
            check_scale(hi, 0, m, lower + (lower & 1)) ||
            check_scale(hi, small, m, lower + 1)) return 1;
    }
    const double top = 2.0 - DBL_EPSILON;
    return check_scale(top, -small, -1023, one - 1) ||
           check_scale(top, 0, -1023, one) ||
           check_scale(top, small, -1023, one);
}

int main(void) {
    if (subnormal_cases()) return 1;
    const double edge[] = {
        -INFINITY, -DBL_MAX, -746, -745.1332191019411, -709, -708.3964185322641,
        -706, -1, -DBL_MIN, -0.0, 0.0, DBL_MIN, 1, 709, 709.782712893384,
        710, DBL_MAX, INFINITY, NAN,
    };
    for (size_t i = 0; i < sizeof(edge) / sizeof(*edge); ++i) {
        double x = edge[i];
        if (check(x)) return 1;
        if (isfinite(x) && (check(nextafter(x, -INFINITY)) ||
                            check(nextafter(x, INFINITY)))) return 1;
    }
    /* Both sides of every half-bin, including the subnormal band. */
    for (int k = -34401; k <= 32768; ++k) {
        double x = (k + 0.5) * (0.69314718055994530942 / 32);
        if (check(x) || check(nextafter(x, -INFINITY)) ||
            check(nextafter(x, INFINITY))) return 1;
    }
    /* Irregular arguments inside bins, including the Morse tail. */
    uint64_t state = 1;
    for (int i = 0; i < 500000; ++i) {
        state = state * UINT64_C(6364136223846793005) + 1;
        double x = (double)(state >> 11) / 9007199254740992.0;
        if (check(1456.0 * x - 746.0) || check(6.0 * (1.0 - 9.0 * x))) return 1;
    }
    return 0;
}
