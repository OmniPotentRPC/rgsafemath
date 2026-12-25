/* Compares results over several processes with those of one process, bit for bit.
 *
 * mpicc -std=c11 -Wall -Wextra -Werror -Iinclude -o mpi_collectives_test \
 *     tests/mpi_collectives_test.c -Ltarget/release -lrgsafemath -lm -ldl -lpthread
 * mpirun -n 4 ./mpi_collectives_test
 */
#include "rgsafemath_mpi.h"

#include <float.h>
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* See `number`. */
enum { KINDS = 12, CANCEL = 11 };

static void fail(const char *what, int kind, size_t n) {
    int rank = 0;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    fprintf(stderr, "process %d: %s, kind %d, %zu\n", rank, what, kind, n);
    MPI_Abort(MPI_COMM_WORLD, 1);
}

static void expect(double got, double want, const char *what, int kind, size_t n) {
    if (memcmp(&got, &want, sizeof(got)) != 0) {
        fprintf(stderr, "%a instead of %a\n", got, want);
        fail(what, kind, n);
    }
}

static void *memory(size_t count, size_t size) {
    void *p = calloc(count ? count : 1, size);
    if (!p) fail("no memory", 0, count);
    return p;
}

/* Splitmix64. */
static uint64_t random_bits(uint64_t place) {
    uint64_t z = (place + 1) * 0x9e3779b97f4a7c15ULL;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

/* All processes get the same number for the same place. */
static double number(int kind, uint64_t place) {
    const uint64_t bits = random_bits(place), more = random_bits(bits);
    const double sign = bits & 1 ? -1.0 : 1.0;
    const double x = sign * ldexp((double)((bits >> 11) | (1ULL << 52)), (int)(more % 7) - 55);
    const int rare = (more >> 32) % 9 == 0;
    switch (kind) {
        case 1: return ldexp(x, (int)((more >> 8) % 1801) - 900);
        /* Integers with up to 53 bits, whose sums often are the middle of two numbers. */
        case 2: return sign * (double)(bits >> 11);
        case 3: return sign * ldexp((double)(bits >> 12), -1074);
        case 4: return sign * DBL_MAX;
        case 5: return rare ? x : sign * 0.0;
        case 6: return -0.0;
        case 7: return rare ? NAN : x;
        case 8: return rare ? INFINITY : x;
        case 9: return rare ? -INFINITY : x;
        case 10: return rare ? sign * INFINITY : x;
        default: return x;
    }
}

/* The numbers from place n / 2 on cancel those before, but for two of them. */
static void fill(double *x, size_t n, int kind, uint64_t seed) {
    for (size_t i = 0; i < n; ++i) x[i] = number(kind == CANCEL ? 1 : kind, seed + i);
    for (size_t i = 1; kind == CANCEL && i < n / 2; ++i) x[n / 2 + i] = -x[i];
}

/* The element of a vector in one process. */
static double element(int kind, uint64_t seed, int rank, size_t k) {
    if (kind != CANCEL) return number(kind, seed + 1000003 * (uint64_t)rank + k);
    if (rank % 3 == 2) return ldexp(number(0, seed + k), -300);
    return rank % 3 == 0 ? number(1, seed + k) : -number(1, seed + k);
}

/* The terms of a process end where those of the next one start. */
enum { LAYOUTS = 4 };
static size_t first_term(int layout, size_t n, int rank, int size) {
    const size_t r = (size_t)rank, p = (size_t)size;
    switch (layout) {
        case 0: return n * r / p;
        case 1: return n * r * r / (p * p);
        case 2: return rank == size ? n : 0;
        default: return rank == 0 ? 0 : n;
    }
}

static void check_sums(MPI_Comm comm, const rgsafemath_mpi_context_t *ctx, uint64_t seed) {
    static const size_t lengths[] = {0, 1, 2, 5, 40, 300, 5000};
    int rank = 0, size = 1;
    MPI_Comm_rank(comm, &rank);
    MPI_Comm_size(comm, &size);
    double *x = (double *)memory(5000, sizeof(double));
    double *y = (double *)memory(5000, sizeof(double));
    for (int test = 0; test < KINDS * 7 * LAYOUTS; ++test) {
        const int kind = test / (7 * LAYOUTS), layout = test % LAYOUTS;
        const size_t n = lengths[test / LAYOUTS % 7];
        const size_t from = first_term(layout, n, rank, size);
        const size_t m = first_term(layout, n, rank + 1, size) - from;
        fill(x, n, kind, seed + 10000 * (uint64_t)test);
        fill(y, n, test % 3 ? 0 : kind, seed + 10000 * (uint64_t)test + 5000);
        const double sum = rgsafemath_repro_sum(x, n), dot = rgsafemath_repro_dot(x, y, n);

        double got = 1.0;
        /* A process without terms needs no buffer. */
        const double *part = m ? x + from : NULL, *other = m ? y + from : NULL;
        rgsafemath_mpi_allreduce_repro(part, m, &got, comm, ctx);
        expect(got, sum, "allreduce_repro", kind, n);
        got = 1.0;
        rgsafemath_mpi_allreduce_sum2(part, m, &got, comm, ctx);
        expect(got, sum, "allreduce_sum2", kind, n);
        got = 1.0;
        const int root = test % size;
        rgsafemath_mpi_reduce_repro(part, m, rank == root ? &got : NULL, root, comm, ctx);
        expect(got, rank == root ? sum : 1.0, "reduce_repro", kind, n);
        got = 1.0;
        rgsafemath_mpi_allreduce_repro_dot(part, other, m, &got, comm, ctx);
        expect(got, dot, "allreduce_repro_dot", kind, n);
        /* The result can replace a term. */
        if (m) {
            const double term = x[from];
            rgsafemath_mpi_allreduce_repro(x + from, m, x + from, comm, ctx);
            expect(x[from], sum, "allreduce_repro over a term", kind, n);
            x[from] = term;
        } else {
            rgsafemath_mpi_allreduce_repro(NULL, 0, &got, comm, ctx);
        }
    }
    free(x);
    free(y);
}

static void check_dots(MPI_Comm comm, const rgsafemath_mpi_context_t *ctx, uint64_t seed) {
    static const size_t counts[] = {0, 1, 3, 256, 300}, lengths[] = {0, 7, 9000};
    enum { MOST = 9300 };
    int rank = 0, size = 1;
    MPI_Comm_rank(comm, &rank);
    MPI_Comm_size(comm, &size);
    double *x = (double *)memory(MOST, sizeof(double));
    double *y = (double *)memory(MOST, sizeof(double));
    const double *xs[300], *ys[300];
    double got[301];
    for (int test = 0; test < 2 * KINDS * 15; ++test) {
        const int kind = test / 2 % KINDS;
        const size_t count = counts[test % 5], n = lengths[test % 3];
        const size_t from = first_term(test % LAYOUTS, n, rank, size);
        const size_t m = first_term(test % LAYOUTS, n, rank + 1, size) - from;
        fill(x, MOST, kind, seed + 10000 * (uint64_t)test);
        fill(y, MOST, test % 7 ? 0 : kind, seed + 10000 * (uint64_t)test + 5000);
        for (size_t k = 0; k < count; ++k) {
            xs[k] = x + k + from;
            ys[k] = y + k % 2 + from;
        }
        got[count] = 1.0;
        const double *const *other = test % 2 ? ys : NULL;
        rgsafemath_mpi_allreduce_repro_dots(xs, other, m, count, got, comm, ctx);
        for (size_t k = 0; k < count; ++k) {
            const double want = other ? rgsafemath_repro_dot(x + k, y + k % 2, n)
                                      : rgsafemath_repro_sum(x + k, n);
            expect(got[k], want, "allreduce_repro_dots", kind, k);
        }
        expect(got[count], 1.0, "behind the results", kind, count);
    }
    free(x);
    free(y);
}

/* The bound of these sums leaves the last bit open. */
static void check_open_sums(MPI_Comm comm, const rgsafemath_mpi_context_t *ctx) {
    static const double terms[][4] = {
        {1.0, DBL_EPSILON / 2, 1e-200, 0.0},
        {1.0, DBL_EPSILON / 2, -1e-200, 0.0},
        {1.0, -1.0, 1e-200, 1e300},
        {1e300, 1.0, 1e-200, -1e300},
        {DBL_MAX, DBL_MAX, -DBL_MAX, 1e-200},
        {-0.0, -0.0, -0.0, -0.0},
    };
    int rank = 0, size = 1;
    MPI_Comm_rank(comm, &rank);
    MPI_Comm_size(comm, &size);
    for (int k = 0; k < 6; ++k) {
        double got = 1.0, mine[4], ones[4] = {1.0, 1.0, 1.0, 1.0};
        size_t n = 0;
        for (int i = 0; i < 4; ++i) {
            if (i % size == rank) mine[n++] = terms[k][i];
        }
        const double want = rgsafemath_repro_sum(terms[k], 4);
        rgsafemath_mpi_allreduce_repro(mine, n, &got, comm, ctx);
        expect(got, want, "open sum", k, 4);
        rgsafemath_mpi_allreduce_repro_dot(mine, ones, n, &got, comm, ctx);
        expect(got, want, "open dot product", k, 4);
    }
}

static void check_vectors(MPI_Comm comm, const rgsafemath_mpi_context_t *ctx, uint64_t seed) {
    int rank = 0, size = 1;
    MPI_Comm_rank(comm, &rank);
    MPI_Comm_size(comm, &size);
    const size_t least = 64 * (size_t)size;
    const size_t counts[] = {0, 1, 3, 100, least - 1, least, least + 1, 5000, 300001};
    double *terms = (double *)memory((size_t)size, sizeof(double));
    for (int test = 0; test < KINDS * 9; ++test) {
        const int kind = test / 9, root = test % size;
        const size_t count = counts[test % 9];
        if (count > 5000 && kind % 5) continue;
        const uint64_t at = seed + 100000007 * (uint64_t)test;
        double *mine = (double *)memory(count, sizeof(double));
        double *got = (double *)memory(4 * count, sizeof(double));
        double *in_place = got + count, *at_root = in_place + count, *over = at_root + count;
        for (size_t k = 0; k < count; ++k) {
            mine[k] = in_place[k] = over[k] = element(kind, at, rank, k);
        }
        rgsafemath_mpi_allreduce_repro_vec(mine, got, count, comm, ctx);
        rgsafemath_mpi_allreduce_repro_vec(
            (const double *)MPI_IN_PLACE, in_place, count, comm, ctx);
        rgsafemath_mpi_reduce_repro_vec(
            mine, rank == root ? at_root : NULL, count, root, comm, ctx);
        rgsafemath_mpi_reduce_repro_vec(
            rank == root ? (const double *)MPI_IN_PLACE : over, over, count, root, comm, ctx);
        for (size_t k = 0; k < count; ++k) {
            for (int r = 0; r < size; ++r) terms[r] = element(kind, at, r, k);
            const double want = rgsafemath_repro_sum(terms, (size_t)size);
            expect(got[k], want, "allreduce_repro_vec", kind, k);
            expect(in_place[k], want, "allreduce_repro_vec in place", kind, k);
            expect(at_root[k], rank == root ? want : 0.0, "reduce_repro_vec", kind, k);
            expect(over[k], rank == root ? want : mine[k], "reduce_repro_vec in place", kind, k);
        }
        free(mine);
        free(got);
    }
    free(terms);
}

static void check_halves(MPI_Comm comm, const rgsafemath_mpi_context_t *ctx, uint64_t seed) {
    static const size_t lengths[] = {0, 1, 255, 256, 257, 20000};
    int rank = 0, size = 1;
    MPI_Comm_rank(comm, &rank);
    MPI_Comm_size(comm, &size);
    uint16_t *x = (uint16_t *)memory(20000, sizeof(uint16_t));
    for (int test = 0; test < 5 * 6 * LAYOUTS; ++test) {
        /* All numbers, small and large ones without an infinity or a NaN, and negative zeros. */
        static const uint16_t masks[] = {0xffff, 0x83ff, 0xbbff, 0xbf7f, 0x0000};
        const int kind = test / (6 * LAYOUTS);
        const size_t n = lengths[test / LAYOUTS % 6];
        const size_t from = first_term(test % LAYOUTS, n, rank, size);
        const size_t m = first_term(test % LAYOUTS, n, rank + 1, size) - from;
        for (size_t i = 0; i < n; ++i) {
            const uint64_t bits = random_bits(seed + 20000 * (uint64_t)test + i);
            x[i] = (uint16_t)((bits & masks[kind]) | (kind == 4 ? 0x8000 : 0));
        }
        double got = 1.0;
        rgsafemath_mpi_allreduce_repro_f16(m ? x + from : NULL, m, &got, comm, ctx);
        expect(got, rgsafemath_repro_sum_f16(x, n), "allreduce_repro_f16", kind, n);
        rgsafemath_mpi_allreduce_repro_bf16(m ? x + from : NULL, m, &got, comm, ctx);
        expect(got, rgsafemath_repro_sum_bf16(x, n), "allreduce_repro_bf16", kind, n);
    }
    free(x);
}

static void check_residues(MPI_Comm comm, uint64_t seed) {
    static const size_t counts[] = {1, 5, 1021, 1022, 1023, 2045, 50000};
    const uint16_t moduli[] = {256, 255, 253, 251, 247, 2};
    int rank = 0, size = 1;
    MPI_Comm_rank(comm, &rank);
    MPI_Comm_size(comm, &size);
    for (int test = 0; test < 7 * 3; ++test) {
        const size_t count = counts[test % 7], nmod = (size_t)(1 + test % 6), n = nmod * count;
        const int root = test % size;
        uint8_t *mine = (uint8_t *)memory(n, 1), *sums = (uint8_t *)memory(n + 1, 1);
        for (size_t i = 0; i < n; ++i) {
            const uint64_t place = seed + 1000003 * (uint64_t)rank + i;
            mine[i] = (uint8_t)(random_bits(place) % moduli[i / count]);
        }
        const uint8_t *from = mine;
        sums[n] = 77;
        if (test % 2 && rank == root) {
            memcpy(sums, mine, n);
            from = (const uint8_t *)MPI_IN_PLACE;
        }
        rgsafemath_mpi_reduce_output_lattice_residues(
            from, rank == root ? sums : NULL, moduli, nmod, count, root, comm);
        for (size_t i = 0; i < n && rank == root; ++i) {
            uint64_t want = 0;
            for (int r = 0; r < size; ++r) {
                want += random_bits(seed + 1000003 * (uint64_t)r + i) % moduli[i / count];
            }
            if (sums[i] != want % moduli[i / count]) fail("residues", test, i);
        }
        if (sums[n] != 77) fail("behind the residues", test, n);
        free(mine);
        free(sums);
    }
}

/* Reductions that a program does on its own with the datatypes and operations of the context. */
static void check_operations(MPI_Comm comm, const rgsafemath_mpi_context_t *ctx, uint64_t seed) {
    enum { COUNT = 20000, ACCS = 500 };
    int rank = 0, size = 1;
    MPI_Comm_rank(comm, &rank);
    MPI_Comm_size(comm, &size);
    double *terms = (double *)memory((size_t)size, sizeof(double));
    double *want = (double *)memory(2 * COUNT, sizeof(double)), *got = want + COUNT;
    size_t *open = (size_t *)memory(COUNT, sizeof(size_t));
    rgsafemath_partial_t *mine =
        (rgsafemath_partial_t *)memory(2 * COUNT, sizeof(rgsafemath_partial_t));
    rgsafemath_repro_acc_t *accs =
        (rgsafemath_repro_acc_t *)memory(ACCS, sizeof(rgsafemath_repro_acc_t));
    rgsafemath_partial_t *all = mine + COUNT;
    for (int kind = 0; kind < KINDS; ++kind) {
        for (size_t k = 0; k < COUNT; ++k) {
            for (int r = 0; r < size; ++r) terms[r] = element(kind, seed, r, k);
            want[k] = rgsafemath_repro_sum(terms, (size_t)size);
            mine[k] = rgsafemath_partial_sum(&terms[rank], 1);
            if (k < ACCS) {
                accs[k] = rgsafemath_repro_acc_init();
                rgsafemath_repro_acc_add(&accs[k], terms[rank]);
            }
        }
        MPI_Request request;
#if MPI_VERSION >= 4
        MPI_Allreduce_init(mine, all, COUNT, ctx->dt_partial, ctx->op_partial, comm,
                           MPI_INFO_NULL, &request);
        MPI_Start(&request);
        MPI_Wait(&request, MPI_STATUS_IGNORE);
        MPI_Request_free(&request);
#else
        MPI_Iallreduce(mine, all, COUNT, ctx->dt_partial, ctx->op_partial, comm, &request);
        MPI_Wait(&request, MPI_STATUS_IGNORE);
#endif
        size_t n_open = 0, next = 0;
        rgsafemath_partial_round(all, COUNT, got, open, &n_open);
        for (size_t k = 0; k < COUNT; ++k) {
            if (next < n_open && open[next] == k) {
                next += 1;
            } else {
                expect(got[k], want[k], "op_partial", kind, k);
            }
        }
        if (next != n_open || (kind == 0 && n_open)) fail("open sums", kind, n_open);
        MPI_Allreduce(MPI_IN_PLACE, accs, ACCS, ctx->dt_repro_acc, ctx->op_repro_sum, comm);
        for (size_t k = 0; k < ACCS; ++k) {
            expect(rgsafemath_repro_acc_finalize(&accs[k]), want[k], "op_repro_sum", kind, k);
        }
    }
    rgsafemath_sum2_t sums[2] = {rgsafemath_sum2_init(), rgsafemath_sum2_init()};
    rgsafemath_sum2_add(&sums[0], 1.0);
    rgsafemath_sum2_add(&sums[1], ldexp(1.0, -60));
    MPI_Allreduce(MPI_IN_PLACE, sums, 2, ctx->dt_sum2, ctx->op_sum2, comm);
    expect(rgsafemath_sum2_value(sums[0]), size, "op_sum2", 0, 0);
    expect(rgsafemath_sum2_value(sums[1]), ldexp(size, -60), "op_sum2", 0, 1);
    free(terms);
    free(want);
    free(open);
    free(mine);
    free(accs);
}

/* Each of two groups gets the sums of the other one. */
static void check_groups(const rgsafemath_mpi_context_t *ctx, uint64_t seed) {
    enum { COUNT = 700 };
    int rank = 0, size = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    if (size < 2) return;
    /* The first group has one process, and the second group has all others. */
    const int second = rank > 0, others = second ? 1 : size - 1;
    MPI_Comm group, comm;
    MPI_Comm_split(MPI_COMM_WORLD, second, rank, &group);
    MPI_Intercomm_create(group, 0, MPI_COMM_WORLD, second ? 0 : 1, 5, &comm);
    double *terms = (double *)memory((size_t)others, sizeof(double));
    for (int kind = 0; kind < KINDS; ++kind) {
        double mine[COUNT], got[COUNT], at_root[COUNT], sum = 1.0, one = 1.0;
        for (size_t k = 0; k < COUNT; ++k) mine[k] = element(kind, seed, rank, k);
        rgsafemath_mpi_allreduce_repro_vec(mine, got, COUNT, comm, ctx);
        /* The root is the first group. */
        const int root = second ? 0 : MPI_ROOT;
        rgsafemath_mpi_reduce_repro_vec(mine, at_root, COUNT, root, comm, ctx);
        rgsafemath_mpi_allreduce_repro(mine, 1, &sum, comm, ctx);
        rgsafemath_mpi_reduce_repro(mine, 1, &one, root, comm, ctx);
        for (size_t k = 0; k < COUNT; ++k) {
            for (int r = 0; r < others; ++r) {
                terms[r] = element(kind, seed, second ? 0 : 1 + r, k);
            }
            const double want = rgsafemath_repro_sum(terms, (size_t)others);
            expect(got[k], want, "allreduce_repro_vec between groups", kind, k);
            if (!second) expect(at_root[k], want, "reduce_repro_vec between groups", kind, k);
            if (k == 0) {
                expect(sum, want, "allreduce_repro between groups", kind, k);
                expect(one, second ? 1.0 : want, "reduce_repro between groups", kind, k);
            }
        }
    }
    free(terms);
    MPI_Comm_free(&comm);
    MPI_Comm_free(&group);
}

static int errors = 0;

static void count_errors(MPI_Comm *comm, int *code, ...) {
    (void)comm;
    (void)code;
    errors += 1;
}

/* A wrong argument in every process calls the error handler, without any communication. */
static void check_errors(const rgsafemath_mpi_context_t *ctx) {
    const double x = 1.0;
    double sum = 0.0;
    int size = 1;
    MPI_Comm comm;
    MPI_Errhandler handler;
    MPI_Comm_dup(MPI_COMM_WORLD, &comm);
    MPI_Comm_size(comm, &size);
    MPI_Comm_create_errhandler(count_errors, &handler);
    MPI_Comm_set_errhandler(comm, handler);
    const uint8_t residue = 1;
    const uint16_t modulus = 251;
    rgsafemath_mpi_context_t none;
    memset(&none, 0, sizeof(none));
    const int codes[] = {
        rgsafemath_mpi_allreduce_repro(NULL, 1, &sum, comm, ctx),
        rgsafemath_mpi_allreduce_repro(&x, 1, NULL, comm, ctx),
        rgsafemath_mpi_allreduce_repro(&x, 1, &sum, comm, NULL),
        rgsafemath_mpi_allreduce_repro(&x, 1, &sum, comm, &none),
        rgsafemath_mpi_allreduce_repro_dot(&x, NULL, 1, &sum, comm, ctx),
        rgsafemath_mpi_allreduce_repro_vec(NULL, &sum, 1, comm, ctx),
        rgsafemath_mpi_allreduce_repro_vec(&x, NULL, 1, comm, ctx),
        rgsafemath_mpi_allreduce_repro_f16(NULL, 1, &sum, comm, ctx),
        rgsafemath_mpi_reduce_output_lattice_residues(&residue, NULL, NULL, 1, 1, 0, comm),
    };
    const int n = (int)(sizeof(codes) / sizeof(codes[0]));
    for (int k = 0; k < n; ++k) {
        if (codes[k] != MPI_ERR_ARG) fail("error code", k, 0);
    }
    if (rgsafemath_mpi_reduce_repro(&x, 1, &sum, size, comm, ctx) != MPI_ERR_ROOT ||
        rgsafemath_mpi_reduce_repro_vec(&x, &sum, 1, -7, comm, ctx) != MPI_ERR_ROOT ||
        rgsafemath_mpi_reduce_output_lattice_residues(
            &residue, NULL, &modulus, 1, 1, size, comm) != MPI_ERR_ROOT) {
        fail("wrong root", 0, 0);
    }
    if (errors != n + 3) fail("calls of the error handler", errors, 0);
    rgsafemath_mpi_allreduce_repro(&x, 1, &sum, comm, ctx);
    expect(sum, size, "after errors", 0, 0);
    MPI_Errhandler_free(&handler);
    MPI_Comm_free(&comm);
}

static void check(MPI_Comm comm, const rgsafemath_mpi_context_t *ctx, uint64_t seed) {
    check_sums(comm, ctx, seed);
    check_dots(comm, ctx, seed);
    check_open_sums(comm, ctx);
    check_vectors(comm, ctx, seed);
    check_halves(comm, ctx, seed);
    check_residues(comm, seed);
    check_operations(comm, ctx, seed);
}

typedef struct job {
    MPI_Comm comm;
    const rgsafemath_mpi_context_t *ctx;
    uint64_t seed;
} job_t;

static void *run(void *job) {
    const job_t *j = (const job_t *)job;
    check_residues(j->comm, j->seed);
    check_open_sums(j->comm, j->ctx);
    check_vectors(j->comm, j->ctx, j->seed);
    return NULL;
}

/* Several threads use one context, each with its own communicator. */
static void check_threads(const rgsafemath_mpi_context_t *ctx) {
    enum { THREADS = 3 };
    pthread_t threads[THREADS];
    job_t jobs[THREADS];
    for (int k = 0; k < THREADS; ++k) {
        MPI_Comm_dup(MPI_COMM_WORLD, &jobs[k].comm);
        jobs[k].ctx = ctx;
        jobs[k].seed = 1000 + (uint64_t)k;
        if (pthread_create(&threads[k], NULL, run, &jobs[k]) != 0) fail("no thread", k, 0);
    }
    for (int k = 0; k < THREADS; ++k) {
        pthread_join(threads[k], NULL);
        MPI_Comm_free(&jobs[k].comm);
    }
}

int main(int argc, char **argv) {
    int threads = 0, rank = 0, size = 1;
    rgsafemath_mpi_context_t ctx;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_MULTIPLE, &threads);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    if (rgsafemath_mpi_init(&ctx) != MPI_SUCCESS) fail("init", 0, 0);
    for (int n = 1; n <= size; ++n) {
        MPI_Comm comm;
        MPI_Comm_split(MPI_COMM_WORLD, rank < n ? 0 : MPI_UNDEFINED, -rank, &comm);
        if (comm == MPI_COMM_NULL) continue;
        check(comm, &ctx, (uint64_t)n);
        MPI_Comm_free(&comm);
    }
    check_groups(&ctx, 77);
    check_errors(&ctx);
    if (threads == MPI_THREAD_MULTIPLE) check_threads(&ctx);
    if (rgsafemath_mpi_finalize(&ctx) != MPI_SUCCESS) fail("finalize", 0, 0);
    /* Only the first call has something to free. */
    if (rgsafemath_mpi_finalize(&ctx) != MPI_SUCCESS) fail("finalize", 1, 0);
    if (rank == 0) printf("%d processes, thread level %d: all bits agree\n", size, threads);
    MPI_Finalize();
    return 0;
}
