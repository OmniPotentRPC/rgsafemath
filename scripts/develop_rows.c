/* One-thread certified norm and dot at n = 100000.
 * Share 0. The clock surrounds the library call.
 * Median of 31 samples after two warm-ups.
 */
#define _POSIX_C_SOURCE 199309L
#include <rgsafemath.h>

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum { N = 100000, SAMPLES = 31, WARM = 2 };

static uint64_t g_sink;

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

static void fill(double *x, double *y, int zeros) {
    for (size_t i = 0; i < N; i++) {
        double a = 0.1 + (double)(i % 97) * 0.01;
        if (zeros && (i % 3) == 0) {
            a = 0.0;
        }
        x[i] = a;
        y[i] = 0.2 + (double)(i % 89) * 0.01;
    }
}

static int burst_for(double one) {
    if (!(one > 0.0)) {
        return 1;
    }
    double calls = 0.004 / one;
    if (calls < 1.0) {
        return 1;
    }
    if (calls > 100000.0) {
        return 100000;
    }
    return (int)(calls + 0.5);
}

static double time_norm(const double *x) {
    double v = rgsafemath_blue_norm2(x, N);
    g_sink ^= *(uint64_t *)&v;
    double p0 = now_s();
    v = rgsafemath_blue_norm2(x, N);
    g_sink ^= *(uint64_t *)&v;
    int burst = burst_for(now_s() - p0);
    for (int i = 0; i < WARM; i++) {
        for (int b = 0; b < burst; b++) {
            v = rgsafemath_blue_norm2(x, N);
            g_sink ^= *(uint64_t *)&v;
        }
    }
    double got[SAMPLES];
    for (int s = 0; s < SAMPLES; s++) {
        double t0 = now_s();
        for (int b = 0; b < burst; b++) {
            v = rgsafemath_blue_norm2(x, N);
            g_sink ^= *(uint64_t *)&v;
        }
        got[s] = (now_s() - t0) / (double)burst;
    }
    qsort(got, SAMPLES, sizeof(double), cmp_double);
    printf("norm bits %016llx\n", (unsigned long long)*(uint64_t *)&v);
    return got[SAMPLES / 2];
}

static double time_dot(const double *x, const double *y) {
    double v = rgsafemath_dot2(x, y, N);
    g_sink ^= *(uint64_t *)&v;
    double p0 = now_s();
    v = rgsafemath_dot2(x, y, N);
    g_sink ^= *(uint64_t *)&v;
    int burst = burst_for(now_s() - p0);
    for (int i = 0; i < WARM; i++) {
        for (int b = 0; b < burst; b++) {
            v = rgsafemath_dot2(x, y, N);
            g_sink ^= *(uint64_t *)&v;
        }
    }
    double got[SAMPLES];
    for (int s = 0; s < SAMPLES; s++) {
        double t0 = now_s();
        for (int b = 0; b < burst; b++) {
            v = rgsafemath_dot2(x, y, N);
            g_sink ^= *(uint64_t *)&v;
        }
        got[s] = (now_s() - t0) / (double)burst;
    }
    qsort(got, SAMPLES, sizeof(double), cmp_double);
    printf("dot bits %016llx\n", (unsigned long long)*(uint64_t *)&v);
    return got[SAMPLES / 2];
}

int main(void) {
    double *x = malloc(N * sizeof(double));
    double *y = malloc(N * sizeof(double));
    for (int zeros = 0; zeros < 2; zeros++) {
        fill(x, y, zeros);
        const char *name = zeros ? "zero-third" : "positive";
        double ns_n = time_norm(x) / (double)N * 1e9;
        double ns_d = time_dot(x, y) / (double)N * 1e9;
        printf("%s norm %.3f ns/elem\n", name, ns_n);
        printf("%s dot %.3f ns/elem\n", name, ns_d);
    }
    printf("sink %llu\n", (unsigned long long)g_sink);
    free(x);
    free(y);
    return 0;
}
