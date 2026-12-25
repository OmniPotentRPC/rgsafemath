/* MIT License -- Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org> */
#include "rgsafemath.h"

#include <stdint.h>
#include <stdio.h>
#include <string.h>

static void hex_f64(const char *label, double value) {
    uint64_t bits = 0;
    memcpy(&bits, &value, sizeof bits);
    printf("%s %016llx\n", label, (unsigned long long)bits);
}

int main(void) {
    const double overflow[2] = {1e308, 1e308};
    hex_f64("sum2_overflow", rgsafemath_sum2(overflow, 2));
    hex_f64("exp_certified_one", rgsafemath_exp_certified(1.0));
    printf("C11 ABI tests PASSED\n");
    return 0;
}
