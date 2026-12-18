#define _POSIX_C_SOURCE 200809L
#include "rgsafemath.h"
#include <assert.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

static double time_s(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (double)t.tv_sec + (double)t.tv_nsec*1e-9;
}

int main(void) {
    const size_t n = (1U << 20) + 1;
    uint64_t *data = malloc(n * sizeof *data);
    assert(data);
    uint64_t s = UINT64_C(0x513d3b079e012fc4);
    for (size_t i = 0; i < n; ++i) {
        s ^= s << 13; s ^= s >> 7; s ^= s << 17;
        data[i] = (s & 0x800fffffffffffffULL) | 0x3fe0000000000000ULL;
    }
    uint64_t ref = 0;
    for (int rep = 0; rep < 11; ++rep) {
        for (int j = 0; j < 2; ++j) {
            int bulk = j ^ (rep & 1);
            rgsafemath_ordered_t *a = rgsafemath_ordered_new(25, n, RGSAFEMATH_ORDERED_SUM);
            assert(a);
            double t0 = time_s();
            // Start at the unaligned interior, then finish the prefix.
            const size_t start = 47;
            if (bulk) {
                assert(rgsafemath_ordered_push_span_bits(a, start, data+start, n-start) == 0);
                assert(rgsafemath_ordered_push_span_bits(a, 0, data, start) == 0);
            } else {
                for (size_t i = start; i < n; ++i) assert(rgsafemath_ordered_push_bits(a, i, data[i]) == 0);
                for (size_t i = 0; i < start; ++i) assert(rgsafemath_ordered_push_bits(a, i, data[i]) == 0);
            }
            uint64_t bits;
            assert(rgsafemath_ordered_finish_bits(a, &bits) == 0);
            double ms = 1000.0 * (time_s() - t0);
            if (rep == 0 && j == 0) ref = bits;
            assert(bits == ref);
            printf("%s %.6f %zu %016llx\n", bulk ? "bulk" : "scalar", ms,
                   rgsafemath_ordered_wire_size(a), (unsigned long long)bits);
            rgsafemath_ordered_free(a);
        }
    }
    free(data);
}
