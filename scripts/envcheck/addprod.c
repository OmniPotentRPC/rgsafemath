/* Time of rgsafemath_repro_acc_add_prod in several builds of the library, in turns.
 *     addprod SEED LIBRARY... */
#define _GNU_SOURCE
#include <dlfcn.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum { PAIRS = 4096, PASSES = 400, ROUNDS = 41, MOST = 8 };
typedef struct { int64_t bins[67]; uint32_t pending, flags; uint64_t nan_bits; } acc_t;
typedef void add_prod_t(acc_t *, double, double);
typedef void add_t(acc_t *, double);
typedef double finalize_t(const acc_t *);

static uint64_t state;
static uint64_t next(void) {
    uint64_t z = state += 0x9e3779b97f4a7c15;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9;
    z = (z ^ (z >> 27)) * 0x94d049bb133111eb;
    return z ^ (z >> 31);
}
static double number(int field) {
    uint64_t bits = (next() & 0x800fffffffffffff) | (uint64_t)field << 52;
    double x;
    memcpy(&x, &bits, 8);
    return x;
}
static double now(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return 1e9 * t.tv_sec + t.tv_nsec;
}
static int by_size(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

int main(int argc, char **argv) {
    static double x[3][PAIRS], y[3][PAIRS], times[3][2][MOST][ROUNDS];
    add_prod_t *add_prod[MOST];
    add_t *add[MOST];
    finalize_t *finalize[MOST];
    const int libraries = argc - 2 > MOST ? MOST : argc - 2;
    state = strtoull(argv[1], NULL, 10);
    for (int i = 0; i < PAIRS; ++i) {
        x[0][i] = number(1023 - 400 + (int)(next() % 800));
        y[0][i] = number(1023 - 400 + (int)(next() % 800));
        x[1][i] = number(1023 - 3 + (int)(next() % 7));
        y[1][i] = number(1023 - 3 + (int)(next() % 7));
        /* Every second product has a subnormal factor. */
        x[2][i] = number(i % 2 ? 0 : 1023);
        y[2][i] = number(1023);
    }
    for (int l = 0; l < libraries; ++l) {
        void *handle = dlmopen(LM_ID_NEWLM, argv[l + 2], RTLD_NOW);
        if (!handle) { fprintf(stderr, "%s\n", dlerror()); return 1; }
        add_prod[l] = (add_prod_t *)dlsym(handle, "rgsafemath_repro_acc_add_prod");
        add[l] = (add_t *)dlsym(handle, "rgsafemath_repro_acc_add");
        finalize[l] = (finalize_t *)dlsym(handle, "rgsafemath_repro_acc_finalize");
    }
    double value[3][MOST];
    for (int round = 0; round < ROUNDS; ++round)
        for (int turn = 0; turn < libraries; ++turn) {
            const int l = (turn + round) % libraries;
            for (int kind = 0; kind < 3; ++kind) {
                acc_t acc = {0};
                double start = now();
                for (int pass = 0; pass < PASSES; ++pass)
                    for (int i = 0; i < PAIRS; ++i) add_prod[l](&acc, x[kind][i], y[kind][i]);
                times[kind][0][l][round] = (now() - start) / ((double)PASSES * PAIRS);
                value[kind][l] = finalize[l](&acc);
                start = now();
                for (int pass = 0; pass < PASSES; ++pass)
                    for (int i = 0; i < PAIRS; ++i) add[l](&acc, x[kind][i]);
                times[kind][1][l][round] = (now() - start) / ((double)PASSES * PAIRS);
            }
        }
    const char *names[3] = {"exponents -400..399", "exponents -3..3", "half with a subnormal factor"};
    for (int kind = 0; kind < 3; ++kind)
        for (int l = 0; l < libraries; ++l) {
            printf("C    %-30s %-28s", names[kind], strrchr(argv[l + 2], '/') + 1);
            for (int f = 0; f < 2; ++f) {
                qsort(times[kind][f][l], ROUNDS, sizeof(double), by_size);
                printf("  %s %6.3f (%6.3f)", f ? "add" : "add_prod", times[kind][f][l][ROUNDS / 2],
                       times[kind][f][l][0]);
            }
            printf("  same value %d\n", value[kind][l] == value[kind][0]);
        }
    return 0;
}
