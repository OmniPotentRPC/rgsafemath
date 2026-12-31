/* Vectorized plain norm and dot.
 * Eight independent vector accumulators keep the sum packed.
 * The horizontal sum stays outside the inner loop.
 * This process does not call the library.
 * OpenMP is used only when the thread argument is greater than one.
 */
#define _GNU_SOURCE
#include "window.h"

#include <math.h>
#include <omp.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

struct Job {
    int kind;
    int threads;
    const double *x;
    const double *y;
    size_t n;
};

/* Eight vector accumulators. Baseline x86-64 gets SSE2 addpd.
 * AVX gets vaddpd. Native C contracts a*b+c only with -ffp-contract=fast.
 * The horizontal sum is outside the inner loop. */
#if defined(__AVX512F__)
typedef double vpd __attribute__((vector_size(64)));
enum { VPD_LANES = 8 };
#elif defined(__AVX__)
typedef double vpd __attribute__((vector_size(32)));
enum { VPD_LANES = 4 };
#else
typedef double vpd __attribute__((vector_size(16)));
enum { VPD_LANES = 2 };
#endif

static vpd vload(const double *p) {
    vpd v;
    memcpy(&v, p, sizeof v);
    return v;
}

static double hsum(vpd v) {
    double t[VPD_LANES];
    double s = 0.0;
    int k;
    memcpy(t, &v, sizeof t);
    for (k = 0; k < VPD_LANES; k++) {
        s += t[k];
    }
    return s;
}

static double packed_norm_range(const double *x, size_t a, size_t b) {
    vpd acc[8] = {{0}};
    size_t i = a;
    size_t step = (size_t)VPD_LANES * 8;
    int k;
    for (; i + step <= b; i += step) {
        for (k = 0; k < 8; k++) {
            vpd u = vload(x + i + (size_t)k * (size_t)VPD_LANES);
            acc[k] += u * u;
        }
    }
    {
        double s = 0.0;
        for (k = 0; k < 8; k++) {
            s += hsum(acc[k]);
        }
        for (; i < b; i++) {
            s += x[i] * x[i];
        }
        return s;
    }
}

static double packed_dot_range(const double *x, const double *y, size_t a, size_t b) {
    vpd acc[8] = {{0}};
    size_t i = a;
    size_t step = (size_t)VPD_LANES * 8;
    int k;
    for (; i + step <= b; i += step) {
        for (k = 0; k < 8; k++) {
            size_t o = i + (size_t)k * (size_t)VPD_LANES;
            vpd u = vload(x + o);
            vpd p = vload(y + o);
            acc[k] += u * p;
        }
    }
    {
        double s = 0.0;
        for (k = 0; k < 8; k++) {
            s += hsum(acc[k]);
        }
        for (; i < b; i++) {
            s += x[i] * y[i];
        }
        return s;
    }
}

static double job_call(void *p) {
    struct Job *j = (struct Job *)p;
    double sum = 0.0;
    if (j->threads <= 1) {
        sum = (j->kind == 0) ? packed_norm_range(j->x, 0, j->n)
                             : packed_dot_range(j->x, j->y, 0, j->n);
    } else {
        int t;
        double parts[16];
        int nt = j->threads;
        if (nt > 16) {
            nt = 16;
        }
        for (t = 0; t < 16; t++) {
            parts[t] = 0.0;
        }
        omp_set_num_threads(nt);
#pragma omp parallel
        {
            int id = omp_get_thread_num();
            int nthreads = omp_get_num_threads();
            size_t a = (j->n * (size_t)id) / (size_t)nthreads;
            size_t b = (j->n * (size_t)(id + 1)) / (size_t)nthreads;
            parts[id] = (j->kind == 0) ? packed_norm_range(j->x, a, b)
                                       : packed_dot_range(j->x, j->y, a, b);
        }
        for (t = 0; t < nt; t++) {
            sum += parts[t];
        }
    }
    if (j->kind == 0) {
        return sqrt(sum < 0.0 ? 0.0 : sum);
    }
    return sum;
}

static void fill(double *x, double *y, size_t n, int zeros) {
    size_t i;
    for (i = 0; i < n; i++) {
        double a = 0.1 + (double)(i % 97) * 0.01;
        x[i] = (zeros && (i % 3) == 0) ? 0.0 : a;
        if (y != NULL) {
            y[i] = 0.2 + (double)(i % 89) * 0.01;
        }
    }
}

static void run_row(const char *march, int threads, const char *kind, int zeros, struct Job *job) {
    int reps = 1;
    double kept = 0.0;
    double per_call = harness_measure(job_call, job, &reps, &kept);
    double bytes = (job->kind == 0) ? (double)job->n * 8.0 : (double)job->n * 16.0;
    printf("ref plain march %s threads %d kind %s n %zu zeros %d reps %d samples %d "
           "median_ns %.3f ns_per_elem %.6f bytes_per_s %.6e value %.17g\n",
           march, threads, kind, job->n, zeros, reps, HARNESS_SAMPLES, per_call,
           per_call / (double)job->n, bytes / (per_call * 1e-9), kept);
    fflush(stdout);
}

int main(int argc, char **argv) {
    int threads = 1;
    const char *march = argc > 1 ? argv[1] : "native";
    const size_t norm_n[] = {2048, 100000, 48000000};
    const size_t dot_n[] = {2048, 100000, 24000000};
    double *x;
    double *y;
    int zeros;
    size_t r;
    if (argc > 2) {
        threads = atoi(argv[2]);
    }
    if (threads < 1) {
        threads = 1;
    }
    x = (double *)aligned_alloc(64, 48000000 * sizeof(double));
    y = (double *)aligned_alloc(64, 24000000 * sizeof(double));
    if (!x || !y) {
        fprintf(stderr, "alloc failed\n");
        return 1;
    }
    printf("ref plain march %s threads %d\n", march, threads);
    harness_clock_line();
    for (zeros = 0; zeros <= 1; zeros++) {
        fill(x, y, 24000000, zeros);
        if (zeros) {
            size_t i;
            for (i = 24000000; i < 48000000; i++) {
                double a = 0.1 + (double)(i % 97) * 0.01;
                x[i] = ((i % 3) == 0) ? 0.0 : a;
            }
        } else {
            fill(x + 24000000, NULL, 24000000, 0);
            /* The second half was filled as y's length only. Refill the whole x. */
            fill(x, NULL, 48000000, 0);
        }
        for (r = 0; r < 3; r++) {
            struct Job job;
            if (zeros && norm_n[r] > 100000) {
                continue;
            }
            memset(&job, 0, sizeof job);
            job.kind = 0;
            job.threads = threads;
            job.x = x;
            job.n = norm_n[r];
            run_row(march, threads, "norm", zeros, &job);
        }
        for (r = 0; r < 3; r++) {
            struct Job job;
            if (zeros && dot_n[r] > 100000) {
                continue;
            }
            memset(&job, 0, sizeof job);
            job.kind = 1;
            job.threads = threads;
            job.x = x;
            job.y = y;
            job.n = dot_n[r];
            run_row(march, threads, "dot", zeros, &job);
        }
    }
    free(x);
    free(y);
    return 0;
}
