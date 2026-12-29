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

int main(void) {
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
