/* MIT License -- Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org> */
#define _GNU_SOURCE
/* Independent timings and accuracy checks for the binary128 path.
 * The reference is MPFR, not the library's rounder. */
#include "rgsafemath.h"

#include <math.h>
#include <mpfr.h>
#include <quadmath.h>
#include <sched.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static volatile uint64_t sink_word;

static uint64_t lcg(uint64_t *s) {
    *s = *s * 6364136223846793005ULL + 1ULL;
    return *s;
}

static double urand(uint64_t *s) {
    uint64_t u = lcg(s) >> 11;
    return ((double)u + 0.5) * 0x1p-53;
}

static double signed_unit(uint64_t *s) { return 2.0 * urand(s) - 1.0; }

static void export_limbs(mpz_t z, uint64_t *lo, uint64_t *hi) {
    mpz_t tmp;
    mpz_init(tmp);
    *lo = mpz_get_ui(z);
    mpz_fdiv_q_2exp(tmp, z, 64);
    *hi = mpz_get_ui(tmp);
    mpz_clear(tmp);
}

static void get_bits(mpfr_t x, uint64_t *lo, uint64_t *hi) {
    if (mpfr_nan_p(x)) {
        *lo = 0;
        *hi = 0x7fff800000000000ULL;
        return;
    }
    int sign = mpfr_signbit(x) ? 1 : 0;
    if (mpfr_inf_p(x)) {
        *lo = 0;
        *hi = sign ? 0xffff000000000000ULL : 0x7fff000000000000ULL;
        return;
    }
    if (mpfr_zero_p(x)) {
        *lo = 0;
        *hi = sign ? 0x8000000000000000ULL : 0;
        return;
    }
    mpz_t z;
    mpz_init(z);
    mpfr_exp_t e = mpfr_get_z_2exp(z, x);
    if (mpz_sgn(z) < 0) {
        mpz_neg(z, z);
    }
    size_t bits = mpz_sizeinbase(z, 2);
    long msb = (long)e + (long)bits - 1;
    if (msb > 16383) {
        *lo = 0;
        *hi = sign ? 0xffff000000000000ULL : 0x7fff000000000000ULL;
        mpz_clear(z);
        return;
    }
    if (msb < -16382) {
        long sh = (long)e + 16494;
        if (sh > 0) {
            mpz_mul_2exp(z, z, (mp_bitcnt_t)sh);
        } else if (sh < 0) {
            mpz_fdiv_q_2exp(z, z, (mp_bitcnt_t)(-sh));
        }
        uint64_t lo_b = 0, hi_b = 0;
        export_limbs(z, &lo_b, &hi_b);
        *lo = lo_b;
        *hi = ((uint64_t)sign << 63) | (hi_b & 0x0000ffffffffffffULL);
        mpz_clear(z);
        return;
    }
    if ((long)bits > 113) {
        mpz_fdiv_q_2exp(z, z, (mp_bitcnt_t)(bits - 113));
    } else if ((long)bits < 113) {
        mpz_mul_2exp(z, z, (mp_bitcnt_t)(113 - bits));
    }
    mpz_clrbit(z, 112);
    uint64_t lo_b = 0, hi_b = 0;
    export_limbs(z, &lo_b, &hi_b);
    *lo = lo_b;
    *hi = ((uint64_t)sign << 63) | ((uint64_t)(msb + 16383) << 48) | (hi_b & 0x0000ffffffffffffULL);
    mpz_clear(z);
}

static void round_binary128(mpfr_t exact, mpfr_t out) {
    int tern = mpfr_set(out, exact, MPFR_RNDN);
    mpfr_subnormalize(out, tern, MPFR_RNDN);
}

static int same_bits(rgsafemath_binary128_t v, uint64_t lo, uint64_t hi) {
    return v.lo == lo && v.hi == hi;
}

static void check_basic(void) {
    mpfr_t a, b, c, r, q;
    mpfr_inits2(256, a, b, c, r, (mpfr_ptr)0);
    mpfr_init2(q, 113);
    mpfr_set_emin(-16493);
    mpfr_set_emax(16384);
    uint64_t state = 0x5a17c0deULL;
    int mismatches = 0;
    int seen = 0;
    for (int i = 0; i < 200; i++) {
        rgsafemath_binary128_t x = {lcg(&state), (lcg(&state) & 0x7ffeffffffffffffULL) | 0x3fff000000000000ULL};
        rgsafemath_binary128_t y = {lcg(&state), (lcg(&state) & 0x7ffeffffffffffffULL) | 0x3fff000000000000ULL};
        x.hi = (x.hi & 0x8000ffffffffffffULL) | (((lcg(&state) % 200) + 0x3f80ULL) << 48);
        y.hi = (y.hi & 0x8000ffffffffffffULL) | (((lcg(&state) % 200) + 0x3f80ULL) << 48);
        mpfr_set_ui(a, 0, MPFR_RNDN);
        /* Rebuild from the library by parsing hex after a format, so this
         * check does not share the library's binary decoder. The operands
         * are loaded through their integer limbs into MPFR below. */
        {
            mpz_t mag;
            mpz_init(mag);
            mpz_set_ui(mag, x.hi & 0x0000ffffffffffffULL);
            mpz_mul_2exp(mag, mag, 64);
            mpz_add_ui(mag, mag, x.lo);
            mpz_setbit(mag, 112);
            mpfr_set_z(a, mag, MPFR_RNDN);
            mpfr_mul_2si(a, a, (long)((x.hi >> 48) & 0x7fff) - 16383 - 112, MPFR_RNDN);
            if (x.hi >> 63) {
                mpfr_neg(a, a, MPFR_RNDN);
            }
            mpz_set_ui(mag, y.hi & 0x0000ffffffffffffULL);
            mpz_mul_2exp(mag, mag, 64);
            mpz_add_ui(mag, mag, y.lo);
            mpz_setbit(mag, 112);
            mpfr_set_z(b, mag, MPFR_RNDN);
            mpfr_mul_2si(b, b, (long)((y.hi >> 48) & 0x7fff) - 16383 - 112, MPFR_RNDN);
            if (y.hi >> 63) {
                mpfr_neg(b, b, MPFR_RNDN);
            }
            mpz_clear(mag);
        }
        rgsafemath_binary128_t got;
        int tern = mpfr_add(q, a, b, MPFR_RNDN);
        mpfr_subnormalize(q, tern, MPFR_RNDN);
        uint64_t lo = 0, hi = 0;
        get_bits(q, &lo, &hi);
        if (rgsafemath_binary128_add(&x, &y, &got) != 0 || !same_bits(got, lo, hi)) {
            mismatches++;
        }
        seen++;
        tern = mpfr_mul(q, a, b, MPFR_RNDN);
        mpfr_subnormalize(q, tern, MPFR_RNDN);
        get_bits(q, &lo, &hi);
        if (rgsafemath_binary128_mul(&x, &y, &got) != 0 || !same_bits(got, lo, hi)) {
            mismatches++;
        }
        seen++;
    }
    rgsafemath_binary128_t tenth, widened;
    rgsafemath_binary128_parse("0.1", &tenth);
    rgsafemath_binary128_from_f64(0.1, &widened);
    mpfr_set_str(r, "0.1", 10, MPFR_RNDN);
    mpfr_set(q, r, MPFR_RNDN);
    mpfr_subnormalize(q, 0, MPFR_RNDN);
    uint64_t lo = 0, hi = 0;
    get_bits(q, &lo, &hi);
    int text_ok = same_bits(tenth, lo, hi) && !same_bits(widened, lo, hi);
    printf("basic ops checked %d mismatches %d\n", seen, mismatches);
    printf("parse 0.1 lo %llx hi %llx mpfr lo %llx hi %llx text_ok %d widened_differs %d\n",
           (unsigned long long)tenth.lo, (unsigned long long)tenth.hi, (unsigned long long)lo,
           (unsigned long long)hi, text_ok, !same_bits(tenth, widened.lo, widened.hi));
    fflush(stdout);
    mpfr_clears(a, b, c, r, q, (mpfr_ptr)0);
}

static double dot_exact_f64(const double *x, const double *y, int n, mpfr_t acc, mpfr_t term) {
    mpfr_set_zero(acc, 1);
    for (int i = 0; i < n; i++) {
        mpfr_set_d(term, x[i], MPFR_RNDN);
        mpfr_mul_d(term, term, y[i], MPFR_RNDN);
        mpfr_add(acc, acc, term, MPFR_RNDN);
    }
    return mpfr_get_d(acc, MPFR_RNDN);
}

static void gendot(int n, double cond, uint64_t seed) {
    double *x = calloc((size_t)n, sizeof(double));
    double *y = calloc((size_t)n, sizeof(double));
    uint64_t state = seed;
    double b = log2(cond);
    int n2 = (n + 1) / 2;
    for (int i = 0; i < n2; i++) {
        int e = (int)llround(urand(&state) * b / 2.0);
        if (i == 0) {
            e = (int)llround(b / 2.0) + 1;
        }
        if (i == n2 - 1) {
            e = 0;
        }
        x[i] = ldexp(signed_unit(&state), e);
        y[i] = ldexp(signed_unit(&state), e);
    }
    mpfr_t acc, term, exact, rounded;
    mpfr_inits2(256, acc, term, exact, (mpfr_ptr)0);
    mpfr_init2(rounded, 113);
    mpfr_set_emin(-16493);
    mpfr_set_emax(16384);
    int nsecond = n - n2;
    for (int i = n2; i < n; i++) {
        double t = nsecond == 1 ? 0.0 : (double)(i - n2) / (double)(nsecond - 1);
        int e = (int)llround((b / 2.0) * (1.0 - t));
        double xi = ldexp(signed_unit(&state), e);
        if (xi == 0.0) {
            xi = ldexp(1.0, e);
        }
        x[i] = xi;
        double target = ldexp(signed_unit(&state), e);
        double prefix = dot_exact_f64(x, y, i, acc, term);
        y[i] = (target - prefix) / xi;
    }
    for (int i = n - 1; i > 0; i--) {
        int j = (int)(lcg(&state) % (uint64_t)(i + 1));
        double tx = x[i], ty = y[i];
        x[i] = x[j];
        y[i] = y[j];
        x[j] = tx;
        y[j] = ty;
    }
    mpfr_set_zero(exact, 1);
    mpfr_set_zero(acc, 1);
    int finite = 1;
    for (int i = 0; i < n; i++) {
        if (!isfinite(x[i]) || !isfinite(y[i])) {
            finite = 0;
        }
        mpfr_set_d(term, x[i], MPFR_RNDN);
        mpfr_mul_d(term, term, y[i], MPFR_RNDN);
        mpfr_add(exact, exact, term, MPFR_RNDN);
        mpfr_add(acc, acc, term, MPFR_RNDN);
        mpfr_abs(term, term, MPFR_RNDN);
    }
    /* acc held the last absolute term. Recompute the absolute sum. */
    mpfr_set_zero(acc, 1);
    for (int i = 0; i < n; i++) {
        mpfr_set_d(term, x[i], MPFR_RNDN);
        mpfr_mul_d(term, term, y[i], MPFR_RNDN);
        mpfr_abs(term, term, MPFR_RNDN);
        mpfr_add(acc, acc, term, MPFR_RNDN);
    }
    mpfr_mul_ui(acc, acc, 2, MPFR_RNDN);
    mpfr_div(acc, acc, exact, MPFR_RNDN);
    mpfr_abs(acc, acc, MPFR_RNDN);
    double achieved = mpfr_get_d(acc, MPFR_RNDN);
    double f64 = 0.0;
    for (int i = 0; i < n; i++) {
        f64 += x[i] * y[i];
    }
    rgsafemath_binary128_t *xq = aligned_alloc(64, (size_t)n * sizeof(*xq));
    rgsafemath_binary128_t *yq = aligned_alloc(64, (size_t)n * sizeof(*yq));
    for (int i = 0; i < n; i++) {
        rgsafemath_binary128_from_f64(x[i], &xq[i]);
        rgsafemath_binary128_from_f64(y[i], &yq[i]);
    }
    rgsafemath_binary128_opts_t opts = {0};
    opts.accumulate = 2;
    opts.threads = 1;
    rgsafemath_binary128_t got, plain;
    rgsafemath_binary128_dot(xq, yq, (size_t)n, &opts, &got);
    opts.accumulate = 0;
    rgsafemath_binary128_dot(xq, yq, (size_t)n, &opts, &plain);
    opts.threads = 4;
    opts.accumulate = 2;
    rgsafemath_binary128_t thr;
    rgsafemath_binary128_dot(xq, yq, (size_t)n, &opts, &thr);
    round_binary128(exact, rounded);
    uint64_t lo = 0, hi = 0;
    get_bits(rounded, &lo, &hi);
    double exact_d = mpfr_get_d(exact, MPFR_RNDN);
    printf("gendot n %d anticipated %.3e achieved %.6e finite %d\n", n, cond, achieved, finite);
    printf("  f64 dot %.17g exact %.17g\n", f64, exact_d);
    printf("  reproducible match %d plain match %d threads4 match %d\n", same_bits(got, lo, hi),
           same_bits(plain, lo, hi), thr.lo == got.lo && thr.hi == got.hi);
    printf("  reference lo %llx hi %llx library lo %llx hi %llx\n", (unsigned long long)lo,
           (unsigned long long)hi, (unsigned long long)got.lo, (unsigned long long)got.hi);
    fflush(stdout);
    free(x);
    free(y);
    free(xq);
    free(yq);
    mpfr_clears(acc, term, exact, rounded, (mpfr_ptr)0);
}

static double now_s(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static int cmp_double(const void *a, const void *b) {
    double x = *(const double *)a;
    double y = *(const double *)b;
    return (x > y) - (x < y);
}

static double report(const char *name, double *samples, int n, double reference) {
    qsort(samples, (size_t)n, sizeof(double), cmp_double);
    double rank5 = 0.05 * (double)(n - 1);
    double rank95 = 0.95 * (double)(n - 1);
    int i5 = (int)rank5;
    int i95 = (int)rank95;
    double p5 = samples[i5] * (1.0 - (rank5 - i5)) + samples[i5 + 1] * (rank5 - i5);
    double p95 = samples[i95] * (1.0 - (rank95 - i95)) + samples[i95 + 1] * (rank95 - i95);
    double median = samples[n / 2];
    printf("%s median %.9f p5 %.9f p95 %.9f", name, median, p5, p95);
    if (reference > 0.0) {
        double ratio = median / reference;
        printf(" ratio %.4f", ratio);
        if (ratio > 1.0) {
            printf(" slower");
        }
    }
    printf("\n");
    fflush(stdout);
    return median;
}

static void fill_normals(rgsafemath_binary128_t *a, size_t n, uint64_t seed) {
    for (size_t i = 0; i < n; i++) {
        uint64_t bits = lcg(&seed);
        a[i].lo = bits;
        a[i].hi = 0x3fff000000000000ULL | (bits & 0x0000ffffffffffffULL);
    }
}

static double time_add(const char *name, rgsafemath_binary128_t *a, rgsafemath_binary128_t *b,
                       rgsafemath_binary128_t *c, size_t n, rgsafemath_binary128_opts_t opts, double reference) {
    double samples[31];
    for (int i = 0; i < 2; i++) {
        rgsafemath_binary128_add_slice(a, b, c, n, &opts);
    }
    for (int i = 0; i < 31; i++) {
        double t0 = now_s();
        rgsafemath_binary128_add_slice(a, b, c, n, &opts);
        samples[i] = now_s() - t0;
    }
    sink_word ^= c[0].lo ^ c[n - 1].hi;
    return report(name, samples, 31, reference);
}

static double time_quad_add(const char *name, __float128 *a, __float128 *b, __float128 *c, size_t n) {
    double samples[31];
    for (int i = 0; i < 2; i++) {
        for (size_t k = 0; k < n; k++) {
            c[k] = a[k] + b[k];
        }
    }
    for (int i = 0; i < 31; i++) {
        double t0 = now_s();
        for (size_t k = 0; k < n; k++) {
            c[k] = a[k] + b[k];
        }
        samples[i] = now_s() - t0;
    }
    sink_word ^= (uint64_t)c[0];
    return report(name, samples, 31, 0.0);
}

static double time_f64_add(const char *name, double *a, double *b, double *c, size_t n) {
    double samples[31];
    for (int i = 0; i < 2; i++) {
        for (size_t k = 0; k < n; k++) {
            c[k] = a[k] + b[k];
        }
    }
    for (int i = 0; i < 31; i++) {
        double t0 = now_s();
        for (size_t k = 0; k < n; k++) {
            c[k] = a[k] + b[k];
        }
        samples[i] = now_s() - t0;
    }
    sink_word ^= (uint64_t)c[0];
    return report(name, samples, 31, 0.0);
}

static void pin(int cpus) {
    cpu_set_t set;
    CPU_ZERO(&set);
    for (int i = 0; i < cpus; i++) {
        CPU_SET(i, &set);
    }
    if (sched_setaffinity(0, sizeof(set), &set) != 0) {
        perror("sched_setaffinity");
    }
}

static void copy_quad(rgsafemath_binary128_t *src, __float128 *dst, size_t n) {
    for (size_t i = 0; i < n; i++) {
        memcpy(&dst[i], &src[i], sizeof(src[i]));
    }
}

static void time_suite(size_t n, const char *label) {
    rgsafemath_binary128_t *a = aligned_alloc(64, n * sizeof(*a));
    rgsafemath_binary128_t *b = aligned_alloc(64, n * sizeof(*b));
    rgsafemath_binary128_t *c = aligned_alloc(64, n * sizeof(*c));
    __float128 *qa = aligned_alloc(64, n * sizeof(*qa));
    __float128 *qb = aligned_alloc(64, n * sizeof(*qb));
    __float128 *qc = aligned_alloc(64, n * sizeof(*qc));
    double *fa = aligned_alloc(64, n * sizeof(*fa));
    double *fb = aligned_alloc(64, n * sizeof(*fb));
    double *fc = aligned_alloc(64, n * sizeof(*fc));
    if (!a || !b || !c || !qa || !qb || !qc || !fa || !fb || !fc) {
        printf("%s allocation failed\n", label);
        return;
    }
    fill_normals(a, n, 1);
    fill_normals(b, n, 2);
    copy_quad(a, qa, n);
    copy_quad(b, qb, n);
    for (size_t i = 0; i < n; i++) {
        fa[i] = (double)(i + 1);
        fb[i] = 0.5;
    }
    printf("size %s n %zu bytes %zu\n", label, n, n * sizeof(*a) * 3);
    rgsafemath_binary128_opts_t opts = {0};
    opts.tier = 0;
    double auto_add = time_add("  binary128 auto", a, b, c, n, opts, 0.0);
    opts.tier = 1;
    double scalar_add = time_add("  binary128 scalar", a, b, c, n, opts, 0.0);
    double quad_add = time_quad_add("  libquadmath add", qa, qb, qc, n);
    double f64_add = time_f64_add("  float64 add", fa, fb, fc, n);
    printf("  ratio auto/scalar %.4f%s\n", auto_add / scalar_add, auto_add > scalar_add ? " slower" : "");
    printf("  ratio auto/libquadmath %.4f%s\n", auto_add / quad_add, auto_add > quad_add ? " slower" : "");
    printf("  float64 add is a separate cost: binary128 auto / float64 = %.4f\n", auto_add / f64_add);
    double samples[31];
    opts.tier = 0;
    opts.accumulate = 2;
    for (int i = 0; i < 2; i++) {
        rgsafemath_binary128_dot(a, b, n, &opts, c);
    }
    for (int i = 0; i < 31; i++) {
        double t0 = now_s();
        rgsafemath_binary128_dot(a, b, n, &opts, c);
        samples[i] = now_s() - t0;
    }
    sink_word ^= c[0].lo;
    double b128_dot = report("  binary128 reproducible dot", samples, 31, 0.0);
    for (int i = 0; i < 31; i++) {
        double t0 = now_s();
        __float128 acc = 0;
        for (size_t k = 0; k < n; k++) {
            acc += qa[k] * qb[k];
        }
        samples[i] = now_s() - t0;
        sink_word ^= (uint64_t)acc;
    }
    double quad_dot = report("  libquadmath dot", samples, 31, 0.0);
    for (int i = 0; i < 31; i++) {
        double t0 = now_s();
        double acc = rgsafemath_dot2(fa, fb, n);
        samples[i] = now_s() - t0;
        sink_word ^= (uint64_t)acc;
    }
    double f64_dot = report("  float64 dot2", samples, 31, 0.0);
    printf("  ratio dot auto/libquadmath %.4f%s\n", b128_dot / quad_dot, b128_dot > quad_dot ? " slower" : "");
    printf("  float64 dot2 is a separate cost: binary128 dot / float64 = %.4f\n", b128_dot / f64_dot);
    free(a);
    free(b);
    free(c);
    free(qa);
    free(qb);
    free(qc);
    free(fa);
    free(fb);
    free(fc);
}

static void time_options(size_t n) {
    rgsafemath_binary128_t *a = aligned_alloc(64, n * sizeof(*a));
    rgsafemath_binary128_t *b = aligned_alloc(64, n * sizeof(*b));
    rgsafemath_binary128_t *c = aligned_alloc(64, n * sizeof(*c));
    if (!a || !b || !c) {
        printf("options n %zu allocation failed\n", n);
        return;
    }
    fill_normals(a, n, 3);
    fill_normals(b, n, 4);
    rgsafemath_binary128_opts_t opts = {0};
    printf("options n %zu one thread\n", n);
    double base = time_add("  prefetch off streaming off", a, b, c, n, opts, 0.0);
    opts.prefetch = 1;
    double pref = time_add("  prefetch on", a, b, c, n, opts, base);
    opts.prefetch = 0;
    opts.streaming = 1;
    double stream = time_add("  streaming on", a, b, c, n, opts, base);
    printf("  ratio prefetch/base %.4f%s\n", pref / base, pref > base ? " slower" : "");
    printf("  ratio streaming/base %.4f%s\n", stream / base, stream > base ? " slower" : "");
    free(a);
    free(b);
    free(c);
}

static void time_parallel(size_t n, const char *label) {
    rgsafemath_binary128_t *a = aligned_alloc(64, n * sizeof(*a));
    rgsafemath_binary128_t *b = aligned_alloc(64, n * sizeof(*b));
    rgsafemath_binary128_t *c = aligned_alloc(64, n * sizeof(*c));
    if (!a || !b || !c) {
        printf("parallel %s allocation failed\n", label);
        return;
    }
    fill_normals(a, n, 7);
    fill_normals(b, n, 8);
    printf("parallel %s n %zu\n", label, n);
    rgsafemath_binary128_opts_t opts = {0};
    double one = time_add("  add threads 1", a, b, c, n, opts, 0.0);
    opts.threads = 4;
    double four = time_add("  add threads 4", a, b, c, n, opts, one);
    printf("  ratio add threads4/threads1 %.4f%s\n", four / one, four > one ? " slower" : "");
    opts.threads = 1;
    opts.accumulate = 2;
    double samples[31];
    for (int i = 0; i < 2; i++) {
        rgsafemath_binary128_dot(a, b, n, &opts, c);
    }
    for (int i = 0; i < 31; i++) {
        double t0 = now_s();
        rgsafemath_binary128_dot(a, b, n, &opts, c);
        samples[i] = now_s() - t0;
    }
    sink_word ^= c[0].lo;
    double dot1 = report("  dot threads 1", samples, 31, 0.0);
    opts.threads = 4;
    for (int i = 0; i < 31; i++) {
        double t0 = now_s();
        rgsafemath_binary128_dot(a, b, n, &opts, c);
        samples[i] = now_s() - t0;
    }
    sink_word ^= c[0].hi;
    double dot4 = report("  dot threads 4", samples, 31, dot1);
    printf("  ratio dot threads4/threads1 %.4f%s\n", dot4 / dot1, dot4 > dot1 ? " slower" : "");
    free(a);
    free(b);
    free(c);
}

static void time_gemm(size_t n, const char *label, uint32_t threads) {
    size_t nn = n * n;
    rgsafemath_binary128_t *a = aligned_alloc(64, nn * sizeof(*a));
    rgsafemath_binary128_t *b = aligned_alloc(64, nn * sizeof(*b));
    rgsafemath_binary128_t *c = aligned_alloc(64, nn * sizeof(*c));
    if (!a || !b || !c) {
        printf("gemm %s allocation failed\n", label);
        return;
    }
    fill_normals(a, nn, 5);
    fill_normals(b, nn, 6);
    printf("gemm %s n %zu threads %u\n", label, n, threads);
    double blocked = 0.0;
    double unblocked = 0.0;
    for (uint32_t block = 0; block < 2; block++) {
        rgsafemath_binary128_opts_t opts = {0};
        opts.block = block;
        opts.threads = threads;
        double samples[31];
        for (int i = 0; i < 2; i++) {
            rgsafemath_binary128_gemm(a, b, c, n, n, n, &opts);
        }
        for (int i = 0; i < 31; i++) {
            double t0 = now_s();
            rgsafemath_binary128_gemm(a, b, c, n, n, n, &opts);
            samples[i] = now_s() - t0;
        }
        sink_word ^= c[0].lo ^ c[nn - 1].hi;
        double median = report(block ? "  unblocked" : "  blocked", samples, 31, 0.0);
        if (block == 0) {
            blocked = median;
        } else {
            unblocked = median;
        }
    }
    printf("  ratio blocked/unblocked %.4f%s\n", blocked / unblocked, blocked > unblocked ? " slower" : "");
    free(a);
    free(b);
    free(c);
}

int main(int argc, char **argv) {
    if (argc > 1 && strcmp(argv[1], "gemm256") == 0) {
        pin(1);
        printf("affinity 1 cpu\n");
        time_gemm(256, "large", 1);
        pin(4);
        printf("affinity 4 cpus\n");
        time_gemm(256, "large", 4);
        printf("sink %llu\n", (unsigned long long)sink_word);
        return 0;
    }
    printf("selected tier %u\n", rgsafemath_binary128_selected_tier(0));
    check_basic();
    gendot(64, 1e16, 0x1234abcdULL);
    gendot(64, 1e17, 0x1234abcdULL);
    pin(1);
    printf("affinity 1 cpu\n");
    time_suite(512, "L1");
    time_suite(16384, "L2");
    time_suite(1000000, "L3");
    time_suite(8000000, "beyond L3");
    time_options(16384);
    time_options(8000000);
    time_gemm(16, "small", 1);
    time_gemm(64, "medium", 1);
    time_gemm(128, "wider", 1);
    pin(4);
    printf("affinity 4 cpus\n");
    time_parallel(16384, "L2");
    time_parallel(1000000, "L3");
    time_parallel(8000000, "beyond L3");
    time_gemm(64, "medium", 4);
    time_gemm(128, "wider", 4);
    printf("sink %llu\n", (unsigned long long)sink_word);
    return 0;
}
