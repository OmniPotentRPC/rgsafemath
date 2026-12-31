/* Time the two-sum prefix and the AVX-512 norm tail.
 * The clock is the independent window in window.h.
 * One process times every option so the rows share the filled vector.
 * Pass "flip" to time the one-step tail before the two-step tail.
 */
#define _GNU_SOURCE
#include "window.h"

#include <dlfcn.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef double (*norm_fn)(const double *, size_t);
typedef double (*tuned_fn)(const double *, size_t, uint32_t, uint32_t, uint32_t, uint32_t, size_t,
                           size_t, uint32_t, uint32_t, uint32_t, size_t, uint32_t);

struct Job {
    const double *x;
    size_t n;
    size_t prefix;
    uint32_t tail;
    tuned_fn tuned;
};

static double job_call(void *p) {
    struct Job *j = (struct Job *)p;
    return j->tuned(j->x, j->n, 0, 0, 0, 0, 16384, 0, 0, 0, 0, j->prefix, j->tail);
}

static void fill(double *x, size_t n, int zeros) {
    size_t i;
    for (i = 0; i < n; i++) {
        double a = 0.1 + (double)(i % 97) * 0.01;
        x[i] = (zeros && (i % 3) == 0) ? 0.0 : a;
    }
}

static void hex_of(double v, char out[17]) {
    uint64_t u;
    memcpy(&u, &v, sizeof u);
    snprintf(out, 17, "%016llx", (unsigned long long)u);
}

static void run_row(const char *name, struct Job *job, double plain) {
    int reps = 1;
    double kept = 0.0;
    double per_call;
    double bytes;
    char bits[17];
    char plain_bits[17];
    per_call = harness_measure(job_call, job, &reps, &kept);
    hex_of(kept, bits);
    hex_of(plain, plain_bits);
    bytes = (double)job->n * 8.0;
    printf("opts name %s n %zu prefix %zu tail %u reps %d median_ns %.3f "
           "ns_per_elem %.6f bytes_per_s %.6e bits %s plain %s match %d\n",
           name, job->n, job->prefix, job->tail, reps, per_call, per_call / (double)job->n,
           bytes / (per_call * 1e-9), bits, plain_bits, strcmp(bits, plain_bits) == 0);
    fflush(stdout);
}

int main(int argc, char **argv) {
    void *lib;
    norm_fn norm;
    tuned_fn tuned;
    int flip;
    const size_t lengths[] = {2048, 100000, 48000000};
    double *x;
    size_t xlen = 48000000;
    int zeros;
    size_t r;
    if (argc < 2) {
        fprintf(stderr, "usage: time_f64_opts LIB [flip]\n");
        return 2;
    }
    flip = argc >= 3 && strcmp(argv[2], "flip") == 0;
    lib = dlopen(argv[1], RTLD_NOW);
    if (!lib) {
        fprintf(stderr, "dlopen %s\n", dlerror());
        return 1;
    }
    norm = (norm_fn)dlsym(lib, "rgsafemath_blue_norm2");
    tuned = (tuned_fn)dlsym(lib, "rgsafemath_blue_norm2_tuned");
    if (!norm || !tuned) {
        fprintf(stderr, "missing symbols\n");
        return 1;
    }
    x = (double *)aligned_alloc(64, xlen * sizeof(double));
    if (!x) {
        fprintf(stderr, "alloc failed\n");
        return 1;
    }
    printf("opts order %s\n", flip ? "flip" : "forward");
    harness_clock_line();
    for (zeros = 0; zeros <= 1; zeros++) {
        fill(x, xlen, zeros);
        for (r = 0; r < 3; r++) {
            struct Job jobs[3];
            double plain;
            int order[3];
            int k;
            size_t n = lengths[r];
            if (zeros && n > 100000) {
                continue;
            }
            plain = norm(x, n);
            jobs[0].prefix = 256;
            jobs[0].tail = 1;
            jobs[1].prefix = 256;
            jobs[1].tail = 0;
            jobs[2].prefix = 2048;
            jobs[2].tail = 1;
            for (k = 0; k < 3; k++) {
                jobs[k].x = x;
                jobs[k].n = n;
                jobs[k].tuned = tuned;
            }
            if (flip) {
                order[0] = 1;
                order[1] = 0;
                order[2] = 2;
            } else {
                order[0] = 0;
                order[1] = 1;
                order[2] = 2;
            }
            for (k = 0; k < 3; k++) {
                const char *name = zeros ? "zero-third" : "positive";
                run_row(name, &jobs[order[k]], plain);
            }
        }
    }
    free(x);
    return 0;
}
