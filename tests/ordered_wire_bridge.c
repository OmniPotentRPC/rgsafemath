/* Native interop test: change arrival order and C's FP rounding mode. */
#include "rgsafemath.h"
#include <assert.h>
#include <fenv.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

static uint64_t bits(double x) {
    uint64_t b;
    memcpy(&b, &x, sizeof b);
    return b;
}

int main(int argc, char **argv) {
    assert(argc == 3);
    const double seq[] = {1.0e16, 1.0, -1.0e16, 1.0};
    const uint64_t stream = UINT64_C(0x3e775882f16d0001);
    uint8_t buf[256];
    if (!strcmp(argv[1], "emit")) {
        assert(fesetround(FE_UPWARD) == 0);
        rgsafemath_ordered_t *s = rgsafemath_ordered_new(stream, 4, RGSAFEMATH_ORDERED_SUM);
        assert(s != NULL);
        assert(rgsafemath_ordered_push_bits(s, 3, bits(seq[3])) == 0);
        assert(rgsafemath_ordered_push_bits(s, 1, bits(seq[1])) == 0);
        uint64_t sentinel = 33;
        assert(rgsafemath_ordered_finish_bits(s, &sentinel) == RGSAFEMATH_ORDERED_INCOMPLETE);
        assert(sentinel == 33);
        const size_t n = rgsafemath_ordered_wire_size(s);
        assert(n <= sizeof buf);
        assert(rgsafemath_ordered_write_wire(s, buf, n) == 0);
        FILE *f = fopen(argv[2], "wb");
        assert(f != NULL && fwrite(buf, 1, n, f) == n && fclose(f) == 0);
        rgsafemath_ordered_free(s);
        return 0;
    }
    assert(!strcmp(argv[1], "verify"));
    FILE *f = fopen(argv[2], "rb");
    assert(f != NULL);
    size_t n = fread(buf, 1, sizeof buf, f);
    assert(n < sizeof buf && feof(f) && fclose(f) == 0);
    rgsafemath_ordered_t *wire = rgsafemath_ordered_from_wire(buf, n);
    assert(wire != NULL);
    const int modes[] = {FE_UPWARD, FE_DOWNWARD, FE_TOWARDZERO, FE_TONEAREST};
    for (size_t q = 0; q < sizeof modes / sizeof modes[0]; ++q) {
        assert(fesetround(modes[q]) == 0);
        rgsafemath_ordered_t *s = rgsafemath_ordered_new(stream, 4, RGSAFEMATH_ORDERED_SUM);
        assert(s != NULL);
        const uint64_t perm[] = {2, 3, 0, 1};
        for (size_t j = 0; j < 4; ++j)
            assert(rgsafemath_ordered_push_bits(s, perm[j], bits(seq[perm[j]])) == 0);
        uint64_t u = 99, v = 99;
        assert(rgsafemath_ordered_finish_bits(wire, &u) == 0 && u == 0);
        assert(rgsafemath_ordered_finish_bits(s, &v) == 0 && u == v);
        uint8_t out[256];
        assert(rgsafemath_ordered_wire_size(s) == n);
        assert(rgsafemath_ordered_write_wire(s, out, n) == 0 && !memcmp(out, buf, n));
        rgsafemath_ordered_free(s);
    }
    rgsafemath_ordered_free(wire);
    puts("Identical C/Python canonical state and result in four C rounding modes.");
    return 0;
}
