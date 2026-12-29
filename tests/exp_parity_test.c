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

/* MPFR rounds directly to binary64. Keep the first eight inputs in the
 * vector range so that the batch also exercises refinement in a lane. */
static int close_cases(void) {
    static const uint64_t cases[][2] = {
        {UINT64_C(0xc052b93bf3d68a1f), UINT64_C(0x392eeb1395ca804b)},
        {UINT64_C(0xbf82d5e2e23716e7), UINT64_C(0x3fefb500e0ab264e)},
        {UINT64_C(0xc05d201a5ef3a973), UINT64_C(0x356e5a09520224db)},
        {UINT64_C(0x4012f04f10c11786), UINT64_C(0x405c74e7b5be4eb5)},
        {UINT64_C(0x4016232c472df656), UINT64_C(0x406fa7c4c61cadcb)},
        {UINT64_C(0xbf863194fd101af7), UINT64_C(0x3fefa7b45e48ce1e)},
        {UINT64_C(0xbf863378bc43ee11), UINT64_C(0x3fefa7ace427f56f)},
        {UINT64_C(0xc083e958b00b6f26), UINT64_C(0x067b1aafb6ab80eb)},
        {UINT64_C(0xc03f613aab0c95fc), UINT64_C(0x3d1a82cd20f5d26b)},
        {UINT64_C(0xc03f9eee8101b016), UINT64_C(0x3d14d537446d8043)},
        {UINT64_C(0xc08624d11835f472), UINT64_C(0x000d06884b879490)},
        {UINT64_C(0xc08622de028fc3f8), UINT64_C(0x00109eb534eeae5a)},
    };
    enum { count = sizeof(cases) / sizeof(cases[0]) };
    double x[count], out[count];
    for (int i = 0; i < count; ++i) x[i] = rgsm_exp_value(cases[i][0]);
    if (rgsafemath_exp_slice(x, out, count) != 0) return 1;
    for (int i = 0; i < count; ++i) {
        if (check(x[i])) return 1;
        if (rgsm_exp_bits(out[i]) != cases[i][1] ||
            rgsm_exp_bits(rgsafemath_exp_scalar(x[i])) != cases[i][1]) {
            fprintf(stderr, "exp(%a) expected %a, header %a, slice %a\n",
                    x[i], rgsm_exp_value(cases[i][1]), rgsafemath_exp_scalar(x[i]), out[i]);
            return 1;
        }
    }
    return 0;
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
    if (close_cases() || subnormal_cases()) return 1;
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
