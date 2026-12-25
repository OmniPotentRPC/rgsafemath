#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include "rgsafemath.h"

int main(void) {
    double x[3] = {1e16, 1.0, -1e16};
    double y[3] = {1.0, 1.0, 1.0};
    double got = rgsafemath_dot2(x, y, 3);
    uint64_t bits = 0;
    size_t workers = rgsafemath_parallel_workers();
    memcpy(&bits, &got, sizeof bits);
    printf("workers %zu\n", workers);
    printf("dot2 %016llx\n", (unsigned long long)bits);
    if (workers < 2) {
        return 1;
    }
    if (bits != 0x3ff0000000000000ULL) {
        return 2;
    }
    return 0;
}
