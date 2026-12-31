/* Library-only float64 timings.
 * This process does not call Eigen or OpenMP.
 * The clock is the independent window in window.h.
 */
#define _GNU_SOURCE
#include "window.h"

#include <dlfcn.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef double (*norm_fn)(const double *, size_t);
typedef double (*dot_fn)(const double *, const double *, size_t);
typedef double (*norm_with_fn)(const double *, size_t, uint32_t, uint32_t, uint32_t, uint32_t,
                               size_t, size_t, uint32_t, uint32_t);
typedef double (*dot_with_fn)(const double *, const double *, size_t, uint32_t, uint32_t, uint32_t,
                              uint32_t, size_t, size_t, uint32_t, uint32_t);
typedef double (*norm_tuned_fn)(const double *, size_t, uint32_t, uint32_t, uint32_t, uint32_t,
                                size_t, size_t, uint32_t, uint32_t, uint32_t, size_t, uint32_t);
typedef double (*dot_tuned_fn)(const double *, const double *, size_t, uint32_t, uint32_t, uint32_t,
                               uint32_t, size_t, size_t, uint32_t, uint32_t, uint32_t, size_t,
                               uint32_t);

struct Job {
    int kind;
    int force_with;
    int tuned;
    uint32_t share;
    uint32_t proof;
    uint32_t workers;
    size_t parallel_from;
    size_t block;
    uint32_t prefetch_bytes;
    uint32_t prefetch;
    size_t twosum_prefix;
    uint32_t norm_tail;
    const double *x;
    const double *y;
    size_t n;
    norm_fn norm;
    dot_fn dot;
    norm_with_fn norm_with;
    dot_with_fn dot_with;
    norm_tuned_fn norm_tuned;
    dot_tuned_fn dot_tuned;
};

static double job_call(void *p) {
    struct Job *j = (struct Job *)p;
    if (j->kind == 0) {
        if (j->tuned && j->norm_tuned != NULL) {
            return j->norm_tuned(j->x, j->n, j->share, j->proof, 0, j->workers, j->parallel_from,
                                 j->block, j->prefetch_bytes, j->prefetch, 0, j->twosum_prefix,
                                 j->norm_tail);
        }
        if ((!j->force_with && j->share == 0) || j->norm_with == NULL) {
            return j->norm(j->x, j->n);
        }
        return j->norm_with(j->x, j->n, j->share, j->proof, 0, j->workers, j->parallel_from,
                            j->block, j->prefetch_bytes, j->prefetch);
    }
    if (j->tuned && j->dot_tuned != NULL) {
        return j->dot_tuned(j->x, j->y, j->n, j->share, j->proof, 0, j->workers, j->parallel_from,
                            j->block, j->prefetch_bytes, j->prefetch, 0, j->twosum_prefix,
                            j->norm_tail);
    }
    if ((!j->force_with && j->share == 0) || j->dot_with == NULL) {
        return j->dot(j->x, j->y, j->n);
    }
    return j->dot_with(j->x, j->y, j->n, j->share, j->proof, 0, j->workers, j->parallel_from,
                       j->block, j->prefetch_bytes, j->prefetch);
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

static void hex_of(double v, char out[17]) {
    uint64_t u;
    memcpy(&u, &v, sizeof u);
    snprintf(out, 17, "%016llx", (unsigned long long)u);
}

static const char *share_name(uint32_t share) {
    if (share == 1) {
        return "lanes";
    }
    if (share == 2) {
        return "blocks";
    }
    return "serial";
}

static void run_row(const char *label, const char *kind, int zeros, struct Job *job) {
    int reps = 1;
    double kept = 0.0;
    double per_call;
    double bytes;
    char bits[17];
    per_call = harness_measure(job_call, job, &reps, &kept);
    hex_of(kept, bits);
    bytes = (job->kind == 0) ? (double)job->n * 8.0 : (double)job->n * 16.0;
    printf("label %s kind %s n %zu zeros %d share %s proof %u workers %u prefetch %u "
           "prefetch_bytes %u prefix %zu norm_tail %u reps %d samples %d median_ns %.3f "
           "ns_per_elem %.6f bytes_per_s %.6e bits %s\n",
           label, kind, job->n, zeros, share_name(job->share), job->proof, job->workers,
           job->prefetch, job->prefetch_bytes, job->twosum_prefix, job->norm_tail, reps,
           HARNESS_SAMPLES, per_call, per_call / (double)job->n, bytes / (per_call * 1e-9), bits);
    fflush(stdout);
}

int main(int argc, char **argv) {
    void *lib;
    norm_fn norm;
    dot_fn dot;
    norm_with_fn norm_with;
    dot_with_fn dot_with;
    norm_tuned_fn norm_tuned;
    dot_tuned_fn dot_tuned;
    const char *mode;
    const char *label;
    int use_tuned = 0;
    size_t prefix = 256;
    uint32_t tail = 1;
    const size_t norm_n[] = {2048, 100000, 48000000};
    const size_t dot_n[] = {2048, 100000, 24000000};
    double *x;
    double *y;
    size_t xlen = 48000000;
    size_t ylen = 24000000;
    int zeros;
    size_t r;
    if (argc < 4) {
        fprintf(stderr,
                "usage: time_f64_lib LIB LABEL serial|lanes|blocks|onestep|longprefix\n");
        return 2;
    }
    mode = argv[3];
    label = argv[2];
    if (strcmp(mode, "onestep") == 0) {
        use_tuned = 1;
        tail = 0;
    } else if (strcmp(mode, "longprefix") == 0) {
        use_tuned = 1;
        prefix = 2048;
    }
    lib = dlopen(argv[1], RTLD_NOW);
    if (!lib) {
        fprintf(stderr, "dlopen %s\n", dlerror());
        return 1;
    }
    norm = (norm_fn)dlsym(lib, "rgsafemath_blue_norm2");
    dot = (dot_fn)dlsym(lib, "rgsafemath_dot2");
    norm_with = (norm_with_fn)dlsym(lib, "rgsafemath_blue_norm2_with");
    dot_with = (dot_with_fn)dlsym(lib, "rgsafemath_dot2_with");
    norm_tuned = (norm_tuned_fn)dlsym(lib, "rgsafemath_blue_norm2_tuned");
    dot_tuned = (dot_tuned_fn)dlsym(lib, "rgsafemath_dot2_tuned");
    if (!norm || !dot) {
        fprintf(stderr, "missing symbols\n");
        return 1;
    }
    if (use_tuned && (norm_tuned == NULL || dot_tuned == NULL)) {
        fprintf(stderr, "missing tuned symbols\n");
        return 1;
    }
    if (strcmp(mode, "serial") != 0 && (norm_with == NULL || dot_with == NULL)) {
        printf("label %s share %s absent\n", label, mode);
        return 0;
    }
    x = (double *)aligned_alloc(64, xlen * sizeof(double));
    y = (double *)aligned_alloc(64, ylen * sizeof(double));
    if (!x || !y) {
        fprintf(stderr, "alloc failed\n");
        return 1;
    }
    printf("label %s mode %s\n", label, mode);
    harness_clock_line();
    for (zeros = 0; zeros <= 1; zeros++) {
        fill(x, y, ylen, zeros);
        if (!zeros) {
            fill(x, NULL, xlen, 0);
        } else {
            size_t i;
            for (i = ylen; i < xlen; i++) {
                double a = 0.1 + (double)(i % 97) * 0.01;
                x[i] = ((i % 3) == 0) ? 0.0 : a;
            }
        }
        for (r = 0; r < 3; r++) {
            struct Job job;
            size_t n = norm_n[r];
            if (zeros && n > 100000) {
                continue;
            }
            memset(&job, 0, sizeof job);
            job.kind = 0;
            job.x = x;
            job.n = n;
            job.norm = norm;
            job.norm_with = norm_with;
            job.norm_tuned = norm_tuned;
            job.tuned = use_tuned;
            job.twosum_prefix = prefix;
            job.norm_tail = tail;
            if (strcmp(mode, "lanes") == 0) {
                job.share = 1;
                job.workers = 4;
            } else if (strcmp(mode, "blocks") == 0) {
                job.share = 2;
                job.workers = 4;
                job.block = 4096;
                job.proof = 0;
            }
            run_row(label, "norm", zeros, &job);
            if (strcmp(mode, "serial") == 0 && norm_with != NULL && !zeros && n != 2048) {
                job.force_with = 1;
                job.prefetch_bytes = 512;
                job.prefetch = 0;
                run_row(label, "norm", zeros, &job);
                job.force_with = 0;
                job.prefetch_bytes = 0;
                job.prefetch = 0;
            }
            if (strcmp(mode, "lanes") == 0 && n == 100000 && !zeros) {
                job.prefetch_bytes = 512;
                job.prefetch = 3;
                run_row(label, "norm", zeros, &job);
                job.prefetch_bytes = 0;
                job.prefetch = 0;
            }
        }
        for (r = 0; r < 3; r++) {
            struct Job job;
            size_t n = dot_n[r];
            if (zeros && n > 100000) {
                continue;
            }
            memset(&job, 0, sizeof job);
            job.kind = 1;
            job.x = x;
            job.y = y;
            job.n = n;
            job.dot = dot;
            job.dot_with = dot_with;
            job.dot_tuned = dot_tuned;
            job.tuned = use_tuned;
            job.twosum_prefix = prefix;
            job.norm_tail = tail;
            if (strcmp(mode, "lanes") == 0) {
                job.share = 1;
                job.workers = 4;
            } else if (strcmp(mode, "blocks") == 0) {
                job.share = 2;
                job.workers = 4;
                job.block = 4096;
            }
            run_row(label, "dot", zeros, &job);
            if (strcmp(mode, "serial") == 0 && dot_with != NULL && !zeros && n != 2048) {
                job.force_with = 1;
                job.prefetch_bytes = 512;
                job.prefetch = 0;
                run_row(label, "dot", zeros, &job);
                job.force_with = 0;
                job.prefetch_bytes = 0;
                job.prefetch = 0;
            }
            if (strcmp(mode, "blocks") == 0 && n == 100000 && !zeros) {
                job.proof = 1;
                run_row(label, "dot", zeros, &job);
            }
        }
    }
    free(x);
    free(y);
    return 0;
}
