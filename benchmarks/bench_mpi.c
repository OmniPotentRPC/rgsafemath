/* Times exact sums over processes against MPI_Allreduce with MPI_SUM.
 *
 * mpicc -O3 -march=native -fopenmp-simd -Iinclude -o bench_mpi benchmarks/bench_mpi.c \
 *     -Ltarget/release -lrgsafemath -lm -ldl -lpthread
 * mpirun -n 8 ./bench_mpi [rounds [sum | dot | dots | vector]]
 *
 * With -DWITH_REPROBLAS and the headers and libraries of ReproBLAS, the last column has the times
 * of its sums with three bins. A time is the median over the rounds, and in each round that of the
 * slowest process.
 */
#include "rgsafemath_mpi.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef WITH_REPROBLAS
#include <binned.h>
#include <binnedBLAS.h>
#include <binnedMPI.h>
#endif

enum { METHODS = 3, MOST_ROUNDS = 101 };

/* `count` results over `n` terms in each process. */
typedef struct work {
    const double *x;
    const double *y;
    double *out;
    size_t n;
    size_t count;
    const rgsafemath_mpi_context_t *ctx;
} work_t;

typedef void (*method_fn)(const work_t *w);

static double plain_sum(const double *x, size_t n) {
    double sum = 0.0;
#pragma omp simd reduction(+ : sum)
    for (size_t i = 0; i < n; ++i) sum += x[i];
    return sum;
}

static double plain_dot(const double *x, const double *y, size_t n) {
    double sum = 0.0;
#pragma omp simd reduction(+ : sum)
    for (size_t i = 0; i < n; ++i) sum += x[i] * y[i];
    return sum;
}

static void sum_mpi(const work_t *w) {
    const double sum = plain_sum(w->x, w->n);
    MPI_Allreduce(&sum, w->out, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
}

static void sum_exact(const work_t *w) {
    rgsafemath_mpi_allreduce_repro(w->x, w->n, w->out, MPI_COMM_WORLD, w->ctx);
}

static void dots_mpi(const work_t *w) {
    double *mine = w->out + w->count;
    for (size_t k = 0; k < w->count; ++k) mine[k] = plain_dot(w->x + k * w->n, w->y, w->n);
    MPI_Allreduce(mine, w->out, (int)w->count, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
}

static void dots_exact(const work_t *w) {
    const double *x[1000], *y[1000];
    for (size_t k = 0; k < w->count; ++k) {
        x[k] = w->x + k * w->n;
        y[k] = w->y;
    }
    rgsafemath_mpi_allreduce_repro_dots(x, y, w->n, w->count, w->out, MPI_COMM_WORLD, w->ctx);
}

static void vector_mpi(const work_t *w) {
    MPI_Allreduce(w->x, w->out, (int)w->count, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
}

static void vector_exact(const work_t *w) {
    rgsafemath_mpi_allreduce_repro_vec(w->x, w->out, w->count, MPI_COMM_WORLD, w->ctx);
}

#ifdef WITH_REPROBLAS
enum { FOLD = 3 };

/* Reduces the first half of `sums` into the second one, and rounds. */
static void reduce_binned(double_binned *sums, const work_t *w, size_t count) {
    const size_t each = (size_t)binned_dbnum(FOLD);
    double_binned *all = sums + count * each;
    MPI_Allreduce(sums, all, (int)count, binnedMPI_DOUBLE_BINNED(FOLD), binnedMPI_DBDBADD(FOLD),
                  MPI_COMM_WORLD);
    for (size_t k = 0; k < count; ++k) w->out[k] = binned_ddbconv(FOLD, all + k * each);
}

static double_binned *binned_sums(size_t count) {
    static double_binned *sums = NULL;
    static size_t room = 0;
    if (count > room) {
        free(sums);
        sums = (double_binned *)calloc(2 * count, (size_t)binned_dbsize(FOLD));
        room = count;
        if (!sums) MPI_Abort(MPI_COMM_WORLD, 1);
    }
    return sums;
}

static void sum_binned(const work_t *w) {
    double_binned *sum = binned_sums(1);
    binned_dbsetzero(FOLD, sum);
    binnedBLAS_dbdsum(FOLD, (int)w->n, w->x, 1, sum);
    reduce_binned(sum, w, 1);
}

static void dots_binned(const work_t *w) {
    const size_t each = (size_t)binned_dbnum(FOLD);
    double_binned *sums = binned_sums(w->count);
    for (size_t k = 0; k < w->count; ++k) {
        binned_dbsetzero(FOLD, sums + k * each);
        binnedBLAS_dbddot(FOLD, (int)w->n, w->x + k * w->n, 1, w->y, 1, sums + k * each);
    }
    reduce_binned(sums, w, w->count);
}

static void vector_binned(const work_t *w) {
    const size_t each = (size_t)binned_dbnum(FOLD);
    double_binned *sums = binned_sums(w->count);
    for (size_t k = 0; k < w->count; ++k) binned_dbdconv(FOLD, w->x[k], sums + k * each);
    reduce_binned(sums, w, w->count);
}
#else
#define sum_binned NULL
#define dots_binned NULL
#define vector_binned NULL
#endif

static int in_order(const void *a, const void *b) {
    const double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

static double seconds(method_fn method, const work_t *w, int repeats) {
    double time, slowest;
    MPI_Barrier(MPI_COMM_WORLD);
    time = MPI_Wtime();
    for (int k = 0; k < repeats; ++k) method(w);
    time = (MPI_Wtime() - time) / repeats;
    MPI_Allreduce(&time, &slowest, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
    return slowest;
}

/* What to measure, or NULL for everything. */
static const char *only = NULL;

static void measure(const char *what, const method_fn *methods, const work_t *w, int rounds) {
    static double times[METHODS][MOST_ROUNDS];
    int rank = 0, size = 1, repeats[METHODS];
    if (only && strcmp(only, what) != 0) return;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    for (int m = 0; m < METHODS; ++m) {
        if (!methods[m]) continue;
        seconds(methods[m], w, 2);
        const double guess = 2e-3 / seconds(methods[m], w, 3);
        repeats[m] = guess < 1.0 ? 1 : guess > 2000.0 ? 2000 : (int)guess;
    }
    for (int r = 0; r < rounds; ++r) {
        for (int m = 0; m < METHODS; ++m) {
            if (methods[m]) times[m][r] = seconds(methods[m], w, repeats[m]);
        }
    }
    if (rank != 0) return;
    printf("%-6s %3d %9zu %8zu", what, size, w->n, w->count);
    for (int m = 0; m < METHODS; ++m) {
        if (!methods[m]) continue;
        qsort(times[m], (size_t)rounds, sizeof(double), in_order);
        printf(" %11.2f", 1e6 * times[m][rounds / 2]);
    }
    printf("\n");
    fflush(stdout);
}

int main(int argc, char **argv) {
    static const size_t lengths[] = {1000, 10000, 100000, 1000000, 10000000};
    static const size_t counts[] = {1, 10, 100, 1000, 10000, 100000, 1000000};
    const method_fn sums[METHODS] = {sum_mpi, sum_exact, sum_binned};
    const method_fn dots[METHODS] = {dots_mpi, dots_exact, dots_binned};
    const method_fn vectors[METHODS] = {vector_mpi, vector_exact, vector_binned};
    enum { MOST = 10000000 };
    int rank = 0, rounds = argc > 1 ? atoi(argv[1]) : 11;
    rgsafemath_mpi_context_t ctx;
    only = argc > 2 ? argv[2] : NULL;
    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    if (rounds < 1 || rounds > MOST_ROUNDS || rgsafemath_mpi_init(&ctx) != MPI_SUCCESS) {
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
    double *x = (double *)malloc(MOST * sizeof(double));
    double *y = (double *)malloc(MOST * sizeof(double));
    double *out = (double *)malloc(2 * 1000000 * sizeof(double));
    if (!x || !y || !out) MPI_Abort(MPI_COMM_WORLD, 1);
    uint64_t state = 88172645463325252ULL + (uint64_t)rank;
    for (size_t i = 0; i < MOST; ++i) {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        x[i] = (double)(int64_t)state * 0x1p-63;
        y[i] = x[i] * x[i] - 0.25;
    }
    if (rank == 0) printf("what   processes terms results   microseconds\n");
    for (int k = 0; k < 5; ++k) {
        const work_t w = {x, y, out, lengths[k], 1, &ctx};
        measure("sum", sums, &w, rounds);
        measure("dot", dots, &w, rounds);
    }
    for (int k = 0; k < 2; ++k) {
        const work_t w = {x, y, out, lengths[2 * k], 100, &ctx};
        measure("dots", dots, &w, rounds);
    }
    for (int k = 0; k < 7; ++k) {
        const work_t w = {x, y, out, 1, counts[k], &ctx};
        measure("vector", vectors, &w, rounds);
    }
    rgsafemath_mpi_finalize(&ctx);
    free(x);
    free(y);
    free(out);
    MPI_Finalize();
    return 0;
}
