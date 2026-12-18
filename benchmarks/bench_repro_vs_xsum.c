/*
 * Head-to-head single-thread CPU benchmark:
 *   rgsafemath_repro_sum (ReproAcc) vs Radford Neal's xsum (small & large).
 *
 * Compile on rg.terra (under srun/sbatch):
 *   gcc -O3 -march=native -ffp-contract=off -Iinclude -I/tmp/xsum \
 *       benchmarks/bench_repro_vs_xsum.c /tmp/xsum/xsum.c \
 *       target/release/librgsafemath.a -lm -lpthread -ldl -o /tmp/bench_repro_vs_xsum
 */
#define _POSIX_C_SOURCE 199309L

#include "rgsafemath.h"
#include "xsum.h"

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

static double run_xsum_small(const double *xs, size_t n) {
    xsum_small_accumulator sacc;
    xsum_small_init(&sacc);
    xsum_small_addv(&sacc, xs, (xsum_length)n);
    return xsum_small_round(&sacc);
}

static double run_xsum_large(const double *xs, size_t n) {
    xsum_large_accumulator lacc;
    xsum_large_init(&lacc);
    xsum_large_addv(&lacc, xs, (xsum_length)n);
    return xsum_large_round(&lacc);
}

static void bench_case(const char *name, const double *xs, size_t n, int reps) {
    /* Correctness + warmup */
    double r_rg = rgsafemath_repro_sum(xs, n);
    double r_xs = run_xsum_small(xs, n);
    double r_xl = run_xsum_large(xs, n);

    if (f64_bits(r_rg) != f64_bits(r_xs) || f64_bits(r_rg) != f64_bits(r_xl)) {
        fprintf(stderr,
                "BIT MISMATCH on %s: rgsafemath=0x%016llx xsum_small=0x%016llx xsum_large=0x%016llx\n",
                name,
                (unsigned long long)f64_bits(r_rg),
                (unsigned long long)f64_bits(r_xs),
                (unsigned long long)f64_bits(r_xl));
        exit(2);
    }

    double best_rg = 1e30, best_xs = 1e30, best_xl = 1e30;
    volatile double sink = 0.0;
    for (int r = 0; r < reps; ++r) {
        double t0 = now_ms();
        sink += rgsafemath_repro_sum(xs, n);
        double t1 = now_ms();
        if (t1 - t0 < best_rg) best_rg = t1 - t0;

        t0 = now_ms();
        sink += run_xsum_small(xs, n);
        t1 = now_ms();
        if (t1 - t0 < best_xs) best_xs = t1 - t0;

        t0 = now_ms();
        sink += run_xsum_large(xs, n);
        t1 = now_ms();
        if (t1 - t0 < best_xl) best_xl = t1 - t0;
    }
    (void)sink;

    printf("  {\"case\": \"%s\", \"n\": %zu, \"bits\": \"0x%016llx\", "
           "\"rgsafemath_ms\": %.4f, \"xsum_small_ms\": %.4f, \"xsum_large_ms\": %.4f, "
           "\"ratio_vs_small\": %.3f, \"ratio_vs_large\": %.3f, \"bit_exact\": true}",
           name, n, (unsigned long long)f64_bits(r_rg),
           best_rg, best_xs, best_xl,
           best_rg / best_xs, best_rg / best_xl);
}

int main(void) {
    const size_t n = 1000000;
    const int reps = 15;
    double *xs = (double *)malloc(n * sizeof(double));
    if (!xs) {
        fprintf(stderr, "malloc failed\n");
        return 1;
    }

    printf("{\n  \"benchmark\": \"repro_sum_vs_xsum\",\n  \"n\": %zu,\n  \"results\": [\n", n);

    uint64_t s = 0x123456789abcdef0ULL;
    /* 1. Uniform [0, 1) */
    for (size_t i = 0; i < n; ++i) {
        xs[i] = (double)(splitmix64(&s) >> 11) * 0x1.0p-53;
    }
    bench_case("uniform_0_1", xs, n, reps);
    printf(",\n");

    /* 2. Narrow signed [-1, 1] */
    for (size_t i = 0; i < n; ++i) {
        xs[i] = ((double)(splitmix64(&s) >> 11) * 0x1.0p-52) - 1.0;
    }
    bench_case("narrow_signed", xs, n, reps);
    printf(",\n");

    /* 3. Wide mixed exponent: 2^{U(-500, 500)} * signed mantissa */
    for (size_t i = 0; i < n; ++i) {
        uint64_t u = splitmix64(&s);
        int exp = (int)(u % 1001ULL) - 500;
        double m = 1.0 + (double)((u >> 11) & ((1ULL << 52) - 1ULL)) * 0x1.0p-52;
        if (u & (1ULL << 63)) m = -m;
        xs[i] = ldexp(m, exp);
    }
    bench_case("wide_mixed_exp_500", xs, n, reps);
    printf(",\n");

    /* 4. Full-range mixed exponent: 2^{U(-1000, 1000)} */
    for (size_t i = 0; i < n; ++i) {
        uint64_t u = splitmix64(&s);
        int exp = (int)(u % 2001ULL) - 1000;
        double m = 1.0 + (double)((u >> 11) & ((1ULL << 52) - 1ULL)) * 0x1.0p-52;
        if (u & (1ULL << 63)) m = -m;
        xs[i] = ldexp(m, exp);
    }
    bench_case("wide_mixed_exp_1000", xs, n, reps);
    printf(",\n");

    /* 5. Adversarial alternating cancellation */
    for (size_t i = 0; i < n; ++i) {
        switch (i & 3) {
            case 0: xs[i] = 1e300; break;
            case 1: xs[i] = 1.0; break;
            case 2: xs[i] = -1e300; break;
            default: xs[i] = 1e-300; break;
        }
    }
    bench_case("adversarial_cancel", xs, n, reps);
    printf("\n  ]\n}\n");

    free(xs);
    return 0;
}
