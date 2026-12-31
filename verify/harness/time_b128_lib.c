/* Library-only binary128 timings.
 * This process does not call QBLAS or libquadmath.
 * A zeroed options struct is plain accumulation.
 * accumulate 2 is the reproducible sum.
 */
#define _GNU_SOURCE
#include "window.h"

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
typedef int32_t (*sqrt_fn)(const B128 *, B128 *, size_t, const Opts *);

struct Job {
    int kind;
    dot_fn dot;
    gemm_fn gemm;
    sqrt_fn sqrt_slice;
    const B128 *a;
    const B128 *b;
    B128 *c;
    size_t n;
    int order;
    Opts opts;
    B128 out;
};

static double job_call(void *p) {
    struct Job *j = (struct Job *)p;
    if (j->kind == 0) {
        j->dot(j->a, j->b, j->n, &j->opts, &j->out);
        return (double)j->out.lo;
    }
    if (j->kind == 1) {
        j->gemm(j->a, j->b, j->c, (size_t)j->order, (size_t)j->order, (size_t)j->order, &j->opts);
        return (double)j->c[0].lo;
    }
    j->sqrt_slice(j->a, j->c, j->n, &j->opts);
    return (double)j->c[0].lo;
}

static void narrow(B128 *v, size_t n, uint64_t salt) {
    size_t i;
    for (i = 0; i < n; i++) {
        uint64_t s = salt + (uint64_t)i * 0x9e3779b97f4a7c15ull;
        uint64_t field = 0x3ff0 + ((s >> 17) & 31ull);
        v[i].lo = s;
        v[i].hi = ((s & 4ull) << 61) | (field << 48) | (s & 0x0000ffffffffffffull);
    }
}

static void full_span(B128 *v, size_t n, uint64_t salt) {
    size_t i;
    for (i = 0; i < n; i++) {
        uint64_t field = 1ull + (((uint64_t)i * 17ull + salt) % 0x7ffdull);
        uint64_t s = salt + (uint64_t)i * 0x9e3779b97f4a7c15ull;
        v[i].lo = s | 1ull;
        v[i].hi = (field << 48) | (s & 0x0000ffffffffffffull);
    }
}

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

static void short_sub(B128 *v, size_t n) {
    size_t i;
    for (i = 0; i < n; i++) {
        v[i].lo = 1ull + (uint64_t)(i % 1024);
        v[i].hi = 0;
    }
}

static void report(const char *name, struct Job *job, double denom, double bytes) {
    int reps = 1;
    double kept = 0.0;
    double per_call = harness_measure(job_call, job, &reps, &kept);
    const B128 *bits = (job->kind == 0) ? &job->out : &job->c[0];
    const char *acc = job->opts.accumulate == 2 ? "reproducible" : "plain";
    printf("lib %s acc %s threads %u reps %d samples %d median_ns %.3f unit_ns %.6f "
           "bytes_per_s %.6e bits %016llx:%016llx\n",
           name, acc, job->opts.threads, reps, HARNESS_SAMPLES, per_call, per_call / denom,
           bytes / (per_call * 1e-9), (unsigned long long)bits->hi, (unsigned long long)bits->lo);
    fflush(stdout);
}

int main(int argc, char **argv) {
    void *lib;
    int threads = argc > 2 ? atoi(argv[2]) : 1;
    const size_t dot_n[] = {1024, 16384, 12000000};
    const char *dot_place[] = {"L1", "L2", "beyondL3"};
    size_t big = 12000000;
    B128 *a;
    B128 *b;
    B128 *c;
    struct Job job;
    int k;
    if (argc < 2) {
        fprintf(stderr, "usage: time_b128_lib LIB THREADS\n");
        return 2;
    }
    if (threads < 1) {
        threads = 1;
    }
    lib = dlopen(argv[1], RTLD_NOW);
    if (!lib) {
        fprintf(stderr, "dlopen %s\n", dlerror());
        return 1;
    }
    memset(&job, 0, sizeof job);
    job.dot = (dot_fn)dlsym(lib, "rgsafemath_binary128_dot");
    job.gemm = (gemm_fn)dlsym(lib, "rgsafemath_binary128_gemm");
    job.sqrt_slice = (sqrt_fn)dlsym(lib, "rgsafemath_binary128_sqrt_slice");
    if (!job.dot || !job.gemm || !job.sqrt_slice) {
        fprintf(stderr, "missing binary128 symbols\n");
        return 1;
    }
    a = (B128 *)aligned_alloc(64, big * sizeof(B128));
    b = (B128 *)aligned_alloc(64, big * sizeof(B128));
    c = (B128 *)aligned_alloc(64, 128ull * 128ull * sizeof(B128));
    if (!a || !b || !c) {
        fprintf(stderr, "alloc failed\n");
        return 1;
    }
    memset(a, 0, big * sizeof(B128));
    memset(b, 0, big * sizeof(B128));
    memset(c, 0, 128ull * 128ull * sizeof(B128));
    job.a = a;
    job.b = b;
    job.c = c;
    job.opts.threads = (uint32_t)threads;
    printf("lib binary128 threads %d\n", threads);
    harness_clock_line();
    static const uint32_t accs[2] = {0, 2};
    int acc_i;
    for (acc_i = 0; acc_i < 2; acc_i++) {
    job.opts.accumulate = accs[acc_i];
    for (k = 0; k < 3; k++) {
        char name[64];
        narrow(a, dot_n[k], 3);
        narrow(b, dot_n[k], 9);
        job.kind = 0;
        job.n = dot_n[k];
        snprintf(name, sizeof name, "dot_narrow_%s_n%zu", dot_place[k], dot_n[k]);
        report(name, &job, (double)dot_n[k], (double)dot_n[k] * 32.0);
    }
    wide_positive(a, b, 16384);
    job.kind = 0;
    job.n = 16384;
    report("dot_wide_positive_n16384", &job, 16384.0, 16384.0 * 32.0);
    full_span(a, 16384, 5);
    full_span(b, 16384, 11);
    job.n = 16384;
    report("dot_full_n16384", &job, 16384.0, 16384.0 * 32.0);
    short_sub(a, 16384);
    job.kind = 2;
    job.n = 16384;
    report("sqrt_short_sub_n16384", &job, 16384.0, 16384.0 * 16.0);
    for (k = 32; k <= 128; k *= 2) {
        char name[64];
        size_t cells = (size_t)k * (size_t)k;
        size_t fma = cells * (size_t)k;
        narrow(a, cells, 1);
        narrow(b, cells, 2);
        job.kind = 1;
        job.order = k;
        snprintf(name, sizeof name, "gemm_narrow_order%d", k);
        report(name, &job, (double)fma, (double)cells * 32.0);
        full_span(a, cells, 7);
        full_span(b, cells, 13);
        snprintf(name, sizeof name, "gemm_full_order%d", k);
        report(name, &job, (double)fma, (double)cells * 32.0);
    }
    }
    free(a);
    free(b);
    free(c);
    return 0;
}
