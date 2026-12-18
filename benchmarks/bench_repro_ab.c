/*
 * Standalone single-thread reproducible-summation benchmark across six
 * distributions (matching both repro_stress and bench_repro_vs_xsum) at
 * N = 65536 and N = 1000000. Designed for Snakemake interleaved ABBA runs.
 */
#define _POSIX_C_SOURCE 199309L

#include "rgsafemath.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static uint64_t splitmix64(uint64_t *state) {
    uint64_t z = (*state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e3 + (double)ts.tv_nsec * 1e-6;
}

static uint64_t f64_bits(double x) {
    uint64_t b = 0;
    memcpy(&b, &x, sizeof(b));
    return b;
}

static void bench_case(const char *name, const double *xs, size_t n, int reps, int *first) {
    double ref = rgsafemath_repro_sum(xs, n);
    double best = 1e30;
    volatile double sink = 0.0;
    for (int r = 0; r < reps; ++r) {
        double t0 = now_ms();
        double v = rgsafemath_repro_sum(xs, n);
        double t1 = now_ms();
        if (f64_bits(v) != f64_bits(ref)) {
            fprintf(stderr, "NON-DETERMINISTIC on %s\n", name);
            exit(2);
        }
        sink += v;
        if (t1 - t0 < best) {
            best = t1 - t0;
        }
    }
    (void)sink;
    if (!*first) {
        printf(",\n");
    }
    *first = 0;
    printf("    {\"case\": \"%s\", \"n\": %zu, \"bits\": \"0x%016llx\", \"rgsafemath_ms\": %.4f}",
           name, n, (unsigned long long)f64_bits(ref), best);
}

static void run_suite(size_t n, int reps, int *first) {
    double *xs = (double *)malloc(n * sizeof(double));
    if (!xs) {
        fprintf(stderr, "malloc failed\n");
        exit(1);
    }

    uint64_t s = 0x123456789abcdef0ULL;
    for (size_t i = 0; i < n; ++i) {
        xs[i] = (double)(splitmix64(&s) >> 11) * 0x1.0p-53;
    }
    bench_case("uniform_0_1", xs, n, reps, first);

    s = 0x123456789abcdef0ULL;
    for (size_t i = 0; i < n; ++i) {
        xs[i] = ((double)(splitmix64(&s) >> 11) * 0x1.0p-52) - 1.0;
    }
    bench_case("narrow_signed_1", xs, n, reps, first);

    s = 0x123456789abcdef0ULL;
    for (size_t i = 0; i < n; ++i) {
        xs[i] = ((double)(splitmix64(&s) >> 11) * 0x1.0p-53 * 100.0) - 50.0;
    }
    bench_case("narrow_signed_50", xs, n, reps, first);

    s = 0x123456789abcdef0ULL;
    for (size_t i = 0; i < n; ++i) {
        uint64_t u = splitmix64(&s);
        int exp = (int)(u % 1001ULL) - 500;
        double m = 1.0 + (double)((u >> 11) & ((1ULL << 52) - 1ULL)) * 0x1.0p-52;
        if (u & (1ULL << 63)) m = -m;
        xs[i] = ldexp(m, exp);
    }
    bench_case("wide_mixed_exp_500", xs, n, reps, first);

    s = 0x123456789abcdef0ULL;
    for (size_t i = 0; i < n; ++i) {
        switch (i & 3) {
            case 0: xs[i] = 1e300; break;
            case 1: xs[i] = 1.0; break;
            case 2: xs[i] = -1e300; break;
            default: xs[i] = 1e-300; break;
        }
    }
    bench_case("adversarial_cancel", xs, n, reps, first);

    for (size_t i = 0; i < n; ++i) {
        switch (i % 6) {
            case 0: xs[i] = 1e200; break;
            case 1: xs[i] = 1e100; break;
            case 2: xs[i] = 1e-100; break;
            case 3: xs[i] = -1e200; break;
            case 4: xs[i] = -1e100; break;
            default: xs[i] = 1e-200; break;
        }
    }
    bench_case("hard_cancel_cascade", xs, n, reps, first);

    free(xs);
}

int main(void) {
    int first = 1;
    printf("{\n  \"benchmark\": \"repro_sum_ab\",\n  \"results\": [\n");
    run_suite(65536, 15, &first);
    run_suite(1000000, 9, &first);
    printf("\n  ]\n}\n");
    return 0;
}
