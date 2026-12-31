/* Independent sample window for the measurement harness.
 * The clock is CLOCK_MONOTONIC_RAW and it brackets the calls only.
 * Each sample aims for an 80 ms window.
 * The repetition count comes from a warm call, then a warm window.
 * It is a power of two, capped at 4096.
 * The reported time is the median of 15 samples after 3 warm windows.
 */
#ifndef HARNESS_WINDOW_H
#define HARNESS_WINDOW_H

#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <time.h>

enum { HARNESS_SAMPLES = 15, HARNESS_WARM = 3, HARNESS_WINDOW_NS = 80000000, HARNESS_REP_CAP = 4096 };

static inline uint64_t harness_now(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC_RAW, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ull + (uint64_t)ts.tv_nsec;
}

static inline int harness_reps(uint64_t one_ns) {
    uint64_t need;
    uint64_t p;
    if (one_ns == 0) {
        return 1;
    }
    need = ((uint64_t)HARNESS_WINDOW_NS + one_ns - 1) / one_ns;
    if (need < 1) {
        need = 1;
    }
    if (need > (uint64_t)HARNESS_REP_CAP) {
        need = (uint64_t)HARNESS_REP_CAP;
    }
    p = 1;
    while (p < need) {
        p <<= 1;
    }
    return (int)p;
}

static inline double harness_median(double *v, int n) {
    int i;
    int j;
    for (i = 1; i < n; i++) {
        double key = v[i];
        j = i;
        while (j > 0 && v[j - 1] > key) {
            v[j] = v[j - 1];
            j--;
        }
        v[j] = key;
    }
    return v[n / 2];
}

static inline void harness_clock_line(void) {
    struct timespec res;
    clock_getres(CLOCK_MONOTONIC_RAW, &res);
    printf("clock CLOCK_MONOTONIC_RAW res_ns %ld samples %d warm %d window_ns %d\n", res.tv_nsec,
           HARNESS_SAMPLES, HARNESS_WARM, HARNESS_WINDOW_NS);
}

/* Time `reps` calls. `one` returns the value of a single call and is opaque. */
typedef double (*harness_fn)(void *);

static inline double harness_time_reps(harness_fn fn, void *ctx, int reps, double *kept) {
    double y = 0.0;
    uint64_t t0;
    uint64_t t1;
    int i;
    t0 = harness_now();
    for (i = 0; i < reps; i++) {
        y = fn(ctx);
    }
    t1 = harness_now();
    *kept = y;
    return (double)(t1 - t0) / (double)reps;
}

static inline double harness_measure(harness_fn fn, void *ctx, int *out_reps, double *kept) {
    double probe;
    double samples[HARNESS_SAMPLES];
    int reps;
    int again;
    int i;
    /* A cold first call pages the inputs in and is not the window. */
    (void)harness_time_reps(fn, ctx, 1, kept);
    probe = harness_time_reps(fn, ctx, 1, kept);
    reps = harness_reps((uint64_t)probe);
    probe = harness_time_reps(fn, ctx, reps, kept);
    again = harness_reps((uint64_t)probe);
    if (again > reps) {
        reps = again;
    }
    for (i = 0; i < HARNESS_WARM; i++) {
        (void)harness_time_reps(fn, ctx, reps, kept);
    }
    for (i = 0; i < HARNESS_SAMPLES; i++) {
        samples[i] = harness_time_reps(fn, ctx, reps, kept);
    }
    *out_reps = reps;
    return harness_median(samples, HARNESS_SAMPLES);
}

#endif
