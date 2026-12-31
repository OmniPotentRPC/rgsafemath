/* QBLAS reference. This process does not call the library.
 * Thread count is set with qblas_set_num_threads and OpenMP together.
 */
#define _GNU_SOURCE
#include "window.h"

#include <omp.h>
#include <qblas/qblas.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

struct Job {
    int kind;
    int threads;
    int order;
    const Sleef_quad *a;
    const Sleef_quad *b;
    Sleef_quad *c;
    size_t n;
    Sleef_quad out;
};

static Sleef_quad bits_to_quad(uint64_t lo, uint64_t hi) {
    struct {
        uint64_t lo;
        uint64_t hi;
    } w;
    Sleef_quad q;
    w.lo = lo;
    w.hi = hi;
    memcpy(&q, &w, sizeof q);
    return q;
}

static void store_bits(Sleef_quad q, uint64_t *lo, uint64_t *hi) {
    struct {
        uint64_t lo;
        uint64_t hi;
    } w;
    memcpy(&w, &q, sizeof w);
    *lo = w.lo;
    *hi = w.hi;
}

static void narrow(Sleef_quad *v, size_t n, uint64_t salt) {
    size_t i;
    for (i = 0; i < n; i++) {
        uint64_t s = salt + (uint64_t)i * 0x9e3779b97f4a7c15ull;
        uint64_t field = 0x3ff0 + ((s >> 17) & 31ull);
        v[i] = bits_to_quad(s, ((s & 4ull) << 61) | (field << 48) | (s & 0x0000ffffffffffffull));
    }
}

static void full_span(Sleef_quad *v, size_t n, uint64_t salt) {
    size_t i;
    for (i = 0; i < n; i++) {
        uint64_t field = 1ull + (((uint64_t)i * 17ull + salt) % 0x7ffdull);
        uint64_t s = salt + (uint64_t)i * 0x9e3779b97f4a7c15ull;
        v[i] = bits_to_quad(s | 1ull, (field << 48) | (s & 0x0000ffffffffffffull));
    }
}

static void wide_positive(Sleef_quad *x, Sleef_quad *y, size_t n) {
    size_t i;
    for (i = 0; i < n; i++) {
        uint64_t ex = 0x3f00ull + ((uint64_t)i * 13ull) % 0x200ull;
        uint64_t ey = 0x3f80ull + ((uint64_t)i * 19ull) % 0x200ull;
        x[i] = bits_to_quad(1ull + (uint64_t)i * 17ull, (ex << 48) | (0xabcull + (uint64_t)i));
        y[i] = bits_to_quad(3ull + (uint64_t)i * 29ull, (ey << 48) | (0xdefull + (uint64_t)i * 3ull));
    }
}

static double job_call(void *p) {
    struct Job *j = (struct Job *)p;
    qblas_set_num_threads(j->threads);
    omp_set_num_threads(j->threads);
    if (j->kind == 0) {
        j->out = cblas_qdot((int)j->n, j->a, 1, j->b, 1);
        return 1.0;
    }
    {
        Sleef_quad one = bits_to_quad(0, 0x3fff000000000000ull);
        Sleef_quad zero = bits_to_quad(0, 0);
        cblas_qgemm(QblasRowMajor, QblasNoTrans, QblasNoTrans, j->order, j->order, j->order, one,
                    j->a, j->order, j->b, j->order, zero, j->c, j->order);
        j->out = j->c[0];
        return 1.0;
    }
}

static void report(const char *name, struct Job *job, double denom, double bytes) {
    int reps = 1;
    double kept = 0.0;
    double per_call = harness_measure(job_call, job, &reps, &kept);
    uint64_t lo = 0;
    uint64_t hi = 0;
    store_bits(job->out, &lo, &hi);
    printf("ref qblas %s threads %d reps %d samples %d median_ns %.3f unit_ns %.6f "
           "bytes_per_s %.6e bits %016llx:%016llx tier %s version %s\n",
           name, job->threads, reps, HARNESS_SAMPLES, per_call, per_call / denom,
           bytes / (per_call * 1e-9), (unsigned long long)hi, (unsigned long long)lo,
           qblas_get_dispatch_tier(), qblas_get_version());
    fflush(stdout);
}

int main(int argc, char **argv) {
    int threads = argc > 1 ? atoi(argv[1]) : 1;
    const size_t dot_n[] = {1024, 16384};
    const char *place[] = {"L1", "L2"};
    Sleef_quad *a = (Sleef_quad *)aligned_alloc(64, 16384 * sizeof(Sleef_quad));
    Sleef_quad *b = (Sleef_quad *)aligned_alloc(64, 16384 * sizeof(Sleef_quad));
    Sleef_quad *c = (Sleef_quad *)aligned_alloc(64, 128ull * 128ull * sizeof(Sleef_quad));
    struct Job job;
    int k;
    if (threads < 1) {
        threads = 1;
    }
    if (!a || !b || !c) {
        fprintf(stderr, "alloc failed\n");
        return 1;
    }
    memset(a, 0, 16384 * sizeof(Sleef_quad));
    memset(b, 0, 16384 * sizeof(Sleef_quad));
    memset(c, 0, 128ull * 128ull * sizeof(Sleef_quad));
    memset(&job, 0, sizeof job);
    job.threads = threads;
    job.a = a;
    job.b = b;
    job.c = c;
    printf("ref qblas threads %d\n", threads);
    harness_clock_line();
    for (k = 0; k < 2; k++) {
        char name[64];
        narrow(a, dot_n[k], 3);
        narrow(b, dot_n[k], 9);
        job.kind = 0;
        job.n = dot_n[k];
        snprintf(name, sizeof name, "dot_narrow_%s_n%zu", place[k], dot_n[k]);
        report(name, &job, (double)dot_n[k], (double)dot_n[k] * 32.0);
    }
    wide_positive(a, b, 16384);
    job.kind = 0;
    job.n = 16384;
    report("dot_wide_positive_n16384", &job, 16384.0, 16384.0 * 32.0);
    full_span(a, 16384, 5);
    full_span(b, 16384, 11);
    report("dot_full_n16384", &job, 16384.0, 16384.0 * 32.0);
    for (k = 32; k <= 128; k *= 2) {
        char name[64];
        size_t cells = (size_t)k * (size_t)k;
        narrow(a, cells, 1);
        narrow(b, cells, 2);
        job.kind = 1;
        job.order = k;
        snprintf(name, sizeof name, "gemm_narrow_order%d", k);
        report(name, &job, (double)cells * (double)k, (double)cells * 32.0);
        full_span(a, cells, 7);
        full_span(b, cells, 13);
        snprintf(name, sizeof name, "gemm_full_order%d", k);
        report(name, &job, (double)cells * (double)k, (double)cells * 32.0);
    }
    free(a);
    free(b);
    free(c);
    return 0;
}
