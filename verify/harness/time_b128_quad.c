/* libquadmath reference for binary128 dot, norm, and gemm.
 * This process does not call the library or QBLAS.
 * One thread is a packed scalar loop.
 * Four threads split the reduction or the gemm rows with OpenMP.
 */
#define _GNU_SOURCE
#include "window.h"

#include <math.h>
#include <omp.h>
#include <quadmath.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef __float128 Q;

struct Pair {
    uint64_t lo;
    uint64_t hi;
};

struct Job {
    int kind;
    int threads;
    int order;
    const Q *a;
    const Q *b;
    Q *c;
    size_t n;
    Q out;
};

static Q from_bits(uint64_t lo, uint64_t hi) {
    struct {
        uint64_t lo;
        uint64_t hi;
    } w;
    Q q;
    w.lo = lo;
    w.hi = hi;
    memcpy(&q, &w, sizeof q);
    return q;
}

static void store_bits(Q q, uint64_t *lo, uint64_t *hi) {
    struct {
        uint64_t lo;
        uint64_t hi;
    } w;
    memcpy(&w, &q, sizeof w);
    *lo = w.lo;
    *hi = w.hi;
}

static void narrow(Q *v, size_t n, uint64_t salt) {
    size_t i;
    for (i = 0; i < n; i++) {
        uint64_t s = salt + (uint64_t)i * 0x9e3779b97f4a7c15ull;
        uint64_t field = 0x3ff0 + ((s >> 17) & 31ull);
        uint64_t hi = ((s & 4ull) << 61) | (field << 48) | (s & 0x0000ffffffffffffull);
        v[i] = from_bits(s, hi);
    }
}

static void full_span(Q *v, size_t n, uint64_t salt) {
    size_t i;
    for (i = 0; i < n; i++) {
        uint64_t field = 1ull + (((uint64_t)i * 17ull + salt) % 0x7ffdull);
        uint64_t s = salt + (uint64_t)i * 0x9e3779b97f4a7c15ull;
        v[i] = from_bits(s | 1ull, (field << 48) | (s & 0x0000ffffffffffffull));
    }
}

static void wide_positive(Q *x, Q *y, size_t n) {
    size_t i;
    for (i = 0; i < n; i++) {
        uint64_t ex = 0x3f00ull + ((uint64_t)i * 13ull) % 0x200ull;
        uint64_t ey = 0x3f80ull + ((uint64_t)i * 19ull) % 0x200ull;
        x[i] = from_bits(1ull + (uint64_t)i * 17ull, (ex << 48) | (0xabcull + (uint64_t)i));
        y[i] = from_bits(3ull + (uint64_t)i * 29ull, (ey << 48) | (0xdefull + (uint64_t)i * 3ull));
    }
}

static Q dot_range(const Q *x, const Q *y, size_t a, size_t b) {
    Q a0 = 0, a1 = 0, a2 = 0, a3 = 0;
    size_t i = a;
    for (; i + 4 <= b; i += 4) {
        a0 += x[i] * y[i];
        a1 += x[i + 1] * y[i + 1];
        a2 += x[i + 2] * y[i + 2];
        a3 += x[i + 3] * y[i + 3];
    }
    {
        Q s = (a0 + a1) + (a2 + a3);
        for (; i < b; i++) {
            s += x[i] * y[i];
        }
        return s;
    }
}

static double job_call(void *p) {
    struct Job *j = (struct Job *)p;
    if (j->kind == 0) {
        Q sum = 0;
        if (j->threads <= 1) {
            sum = dot_range(j->a, j->b, 0, j->n);
        } else {
            int nt = j->threads > 16 ? 16 : j->threads;
            Q parts[16];
            int t;
            for (t = 0; t < 16; t++) {
                parts[t] = 0;
            }
            omp_set_num_threads(nt);
#pragma omp parallel
            {
                int id = omp_get_thread_num();
                int nthreads = omp_get_num_threads();
                size_t a = (j->n * (size_t)id) / (size_t)nthreads;
                size_t b = (j->n * (size_t)(id + 1)) / (size_t)nthreads;
                parts[id] = dot_range(j->a, j->b, a, b);
            }
            for (t = 0; t < nt; t++) {
                sum += parts[t];
            }
        }
        j->out = sum;
        return (double)(sum != 0);
    }
    {
        int m = j->order;
        int nt = j->threads < 1 ? 1 : j->threads;
        omp_set_num_threads(nt);
#pragma omp parallel for schedule(static) if (nt > 1)
        for (int row = 0; row < m; row++) {
            for (int col = 0; col < m; col++) {
                Q s = 0;
                int k;
                for (k = 0; k < m; k++) {
                    s += j->a[(size_t)row * (size_t)m + (size_t)k] *
                         j->b[(size_t)k * (size_t)m + (size_t)col];
                }
                j->c[(size_t)row * (size_t)m + (size_t)col] = s;
            }
        }
        j->out = j->c[0];
        return (double)(j->c[0] != 0);
    }
}

static void report(const char *name, struct Job *job, double denom, double bytes) {
    int reps = 1;
    double kept = 0.0;
    double per_call = harness_measure(job_call, job, &reps, &kept);
    uint64_t lo = 0;
    uint64_t hi = 0;
    store_bits(job->out, &lo, &hi);
    printf("ref quadmath %s threads %d reps %d samples %d median_ns %.3f unit_ns %.6f "
           "bytes_per_s %.6e bits %016llx:%016llx\n",
           name, job->threads, reps, HARNESS_SAMPLES, per_call, per_call / denom,
           bytes / (per_call * 1e-9), (unsigned long long)hi, (unsigned long long)lo);
    fflush(stdout);
}

int main(int argc, char **argv) {
    int threads = argc > 1 ? atoi(argv[1]) : 1;
    const size_t dot_n[] = {1024, 16384};
    const char *place[] = {"L1", "L2"};
    Q *a = (Q *)aligned_alloc(64, 16384 * sizeof(Q));
    Q *b = (Q *)aligned_alloc(64, 16384 * sizeof(Q));
    Q *c = (Q *)aligned_alloc(64, 128ull * 128ull * sizeof(Q));
    struct Job job;
    int k;
    if (threads < 1) {
        threads = 1;
    }
    if (!a || !b || !c) {
        fprintf(stderr, "alloc failed\n");
        return 1;
    }
    memset(a, 0, 16384 * sizeof(Q));
    memset(b, 0, 16384 * sizeof(Q));
    memset(c, 0, 128ull * 128ull * sizeof(Q));
    memset(&job, 0, sizeof job);
    job.threads = threads;
    job.a = a;
    job.b = b;
    job.c = c;
    printf("ref quadmath threads %d\n", threads);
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
    for (k = 32; k <= 64; k *= 2) {
        char name[64];
        size_t cells = (size_t)k * (size_t)k;
        narrow(a, cells, 1);
        narrow(b, cells, 2);
        job.kind = 1;
        job.order = k;
        snprintf(name, sizeof name, "gemm_narrow_order%d", k);
        report(name, &job, (double)cells * (double)k, (double)cells * 32.0);
    }
    free(a);
    free(b);
    free(c);
    return 0;
}
