/* Independent bit check for binary128 dots.
 * The mixed pair follows the in-tree generator: seed 21, length 16384.
 * Narrow and all-positive wide fills are printed beside it.
 * This file does not time the library.
 * The process exits 1 when a recorded bit disagrees.
 * Plain accumulation is checked on one thread.
 * The reproducible accumulator is checked on one thread and on four.
 */
#define _GNU_SOURCE
#include <dlfcn.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    uint64_t lo;
    uint64_t hi;
} B128;

typedef struct {
    uint32_t arith;
    uint32_t accumulate;
    uint32_t block;
    uint32_t threads;
    uint32_t tier;
    uint32_t prefetch;
    uint32_t streaming;
    uint32_t share;
} Opts;

typedef int32_t (*dot_fn)(const B128 *, const B128 *, size_t, const Opts *, B128 *);
typedef int32_t (*gemm_fn)(const B128 *, const B128 *, B128 *, size_t, size_t, size_t, const Opts *);

static void mixed_one(uint64_t *state, B128 *out) {
    uint64_t s = *state * 6364136223846793005ull + 1ull;
    uint64_t exp = 0x3ff0 + ((s >> 17) % 32);
    uint64_t sign = (s >> 9) & 1ull;
    *state = s;
    out->lo = s;
    out->hi = (sign << 63) | (exp << 48) | (s & 0x0000ffffffffffffull);
}

/* The in-tree generator fills every x entry, then every y entry. */
static void mixed_pair(B128 *x, B128 *y, size_t n, uint64_t seed) {
    uint64_t state = seed;
    size_t i;
    for (i = 0; i < n; i++) {
        mixed_one(&state, &x[i]);
    }
    for (i = 0; i < n; i++) {
        mixed_one(&state, &y[i]);
    }
}

static void narrow_pair(B128 *x, B128 *y, size_t n, uint64_t salt_x, uint64_t salt_y) {
    size_t i;
    for (i = 0; i < n; i++) {
        uint64_t sx = salt_x + (uint64_t)i * 0x9e3779b97f4a7c15ull;
        uint64_t sy = salt_y + (uint64_t)i * 0x9e3779b97f4a7c15ull;
        uint64_t fx = 0x3ff0 + ((sx >> 17) & 31ull);
        uint64_t fy = 0x3ff0 + ((sy >> 17) & 31ull);
        x[i].lo = sx;
        x[i].hi = ((sx & 4ull) << 61) | (fx << 48) | (sx & 0x0000ffffffffffffull);
        y[i].lo = sy;
        y[i].hi = ((sy & 4ull) << 61) | (fy << 48) | (sy & 0x0000ffffffffffffull);
    }
}

/* All signs are clear. Exponents span 512 binades, more than the 100-binade
 * cluster margin, and the products stay finite. */
static void wide_positive(B128 *x, B128 *y, size_t n) {
    size_t i;
    for (i = 0; i < n; i++) {
        uint64_t ex = 0x3f00ull + ((uint64_t)i * 13ull) % 0x200ull;
        uint64_t ey = 0x3f80ull + ((uint64_t)i * 19ull) % 0x200ull;
        x[i].lo = 1ull + (uint64_t)i * 17ull;
        x[i].hi = (ex << 48) | (0xabcull + (uint64_t)i);
        y[i].lo = 3ull + (uint64_t)i * 29ull;
        y[i].hi = (ey << 48) | (0xdefull + (uint64_t)i * 3ull);
    }
}

/* Exponent fields cover almost the whole binary128 range.
 * This is the fill of gemm_full_order64 in time_b128_lib.c. */
static void full_span(B128 *v, size_t n, uint64_t salt) {
    size_t i;
    for (i = 0; i < n; i++) {
        uint64_t field = 1ull + (((uint64_t)i * 17ull + salt) % 0x7ffdull);
        uint64_t s = salt + (uint64_t)i * 0x9e3779b97f4a7c15ull;
        v[i].lo = s | 1ull;
        v[i].hi = (field << 48) | (s & 0x0000ffffffffffffull);
    }
}

static int expect_bits(const char *label, const B128 *out, uint64_t hi, uint64_t lo) {
    int ok = out->hi == hi && out->lo == lo;
    printf("recorded %s %016llx:%016llx ok %d\n", label, (unsigned long long)hi,
           (unsigned long long)lo, ok);
    return ok ? 0 : 1;
}

static int print_dot(dot_fn fn, const char *name, const B128 *x, const B128 *y, size_t n,
                     uint32_t threads, uint32_t accumulate) {
    Opts o;
    B128 out;
    int32_t rc;
    memset(&o, 0, sizeof o);
    o.threads = threads;
    o.accumulate = accumulate;
    out.lo = 0;
    out.hi = 0;
    rc = fn(x, y, n, &o, &out);
    printf("b128 %s n %zu threads %u accumulate %u rc %d bits %016llx:%016llx\n", name, n, threads,
           accumulate, rc, (unsigned long long)out.hi, (unsigned long long)out.lo);
    if (rc != 0) {
        return 1;
    }
    /* Plain accumulation is not the same bits on one thread and on four. */
    if (strcmp(name, "mixed") == 0 && n == 16384 && threads == 1 && accumulate == 0) {
        return expect_bits("mixed plain", &out, 0x4025f4c1ae44c5b6ull, 0x3134972723b4c50dull);
    }
    if (strcmp(name, "mixed") == 0 && n == 16384 && accumulate == 2) {
        return expect_bits("mixed reproducible", &out, 0x4025f4c1ae44c5b6ull,
                           0x3134972723b4c51dull);
    }
    if (strcmp(name, "narrow") == 0 && n == 16384 && threads == 1 && accumulate == 0) {
        return expect_bits("narrow plain", &out, 0x402063a31587b9cfull, 0xe3a7671f3b3dd1b3ull);
    }
    if (strcmp(name, "narrow") == 0 && n == 16384 && accumulate == 2) {
        return expect_bits("narrow reproducible", &out, 0x402063a31587b9cfull,
                           0xe3a7671f3b3dd1d8ull);
    }
    if (strcmp(name, "wide_positive") == 0 && n == 16384 && threads == 1 && accumulate == 0) {
        return expect_bits("wide positive plain", &out, 0x4267000000029c07ull,
                           0x00044b292167dfffull);
    }
    return 0;
}

/* The wide plain product must keep the exponent.
 * The earlier eight-column tile stored 00016dd47af02627:ee774eb020c4e91a. */
static int wide_gemm(gemm_fn gemm, dot_fn dot, uint32_t threads, uint32_t accumulate) {
    const size_t k = 64;
    const size_t cells = k * k;
    B128 *a = (B128 *)calloc(cells, sizeof(B128));
    B128 *b = (B128 *)calloc(cells, sizeof(B128));
    B128 *c = (B128 *)calloc(cells, sizeof(B128));
    B128 *col = (B128 *)calloc(k, sizeof(B128));
    Opts o;
    B128 serial;
    size_t p;
    int bad = 0;
    int32_t rc;
    if (!a || !b || !c || !col) {
        fprintf(stderr, "memory\n");
        free(a);
        free(b);
        free(c);
        free(col);
        return 1;
    }
    full_span(a, cells, 7);
    full_span(b, cells, 13);
    for (p = 0; p < k; p++) {
        col[p] = b[p * k];
    }
    memset(&o, 0, sizeof o);
    o.threads = threads;
    o.accumulate = accumulate;
    rc = gemm(a, b, c, k, k, k, &o);
    printf("b128 gemm_full_order64 threads %u accumulate %u rc %d bits %016llx:%016llx\n",
           threads, accumulate, rc, (unsigned long long)c[0].hi, (unsigned long long)c[0].lo);
    if (rc != 0) {
        bad = 1;
    }
    bad |= expect_bits(accumulate == 2 ? "wide gemm reproducible" : "wide gemm plain", &c[0],
                       0x43176dd47af02627ull, 0xee774eb020c4e91aull);
    o.threads = 1;
    rc = dot(a, col, k, &o, &serial);
    if (rc != 0 || serial.hi != c[0].hi || serial.lo != c[0].lo) {
        printf("wide gemm disagrees with the one-thread dot\n");
        bad = 1;
    }
    free(a);
    free(b);
    free(c);
    free(col);
    return bad;
}

int main(int argc, char **argv) {
    void *lib;
    dot_fn dot;
    gemm_fn gemm;
    const size_t n = 16384;
    B128 *x = (B128 *)calloc(n, sizeof(B128));
    B128 *y = (B128 *)calloc(n, sizeof(B128));
    int bad = 0;
    if (argc < 2) {
        fprintf(stderr, "usage: bit_b128 LIB\n");
        return 2;
    }
    lib = dlopen(argv[1], RTLD_NOW);
    if (!lib) {
        fprintf(stderr, "dlopen %s\n", dlerror());
        return 1;
    }
    dot = (dot_fn)dlsym(lib, "rgsafemath_binary128_dot");
    gemm = (gemm_fn)dlsym(lib, "rgsafemath_binary128_gemm");
    if (!dot || !gemm || !x || !y) {
        fprintf(stderr, "missing symbol or memory\n");
        return 1;
    }
    printf("lib %s\n", argv[1]);
    mixed_pair(x, y, n, 21);
    bad |= print_dot(dot, "mixed", x, y, n, 1, 0);
    bad |= print_dot(dot, "mixed", x, y, n, 1, 2);
    bad |= print_dot(dot, "mixed", x, y, n, 4, 0);
    bad |= print_dot(dot, "mixed", x, y, n, 4, 2);
    narrow_pair(x, y, n, 3, 9);
    bad |= print_dot(dot, "narrow", x, y, n, 1, 0);
    bad |= print_dot(dot, "narrow", x, y, n, 1, 2);
    bad |= print_dot(dot, "narrow", x, y, n, 4, 2);
    wide_positive(x, y, n);
    bad |= print_dot(dot, "wide_positive", x, y, n, 1, 0);
    bad |= print_dot(dot, "wide_positive", x, y, n, 4, 0);
    bad |= wide_gemm(gemm, dot, 1, 0);
    bad |= wide_gemm(gemm, dot, 4, 0);
    bad |= wide_gemm(gemm, dot, 1, 2);
    bad |= wide_gemm(gemm, dot, 4, 2);
    free(x);
    free(y);
    return bad ? 1 : 0;
}
