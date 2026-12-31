/* MIT License -- Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>
 *
 * Sums over the processes of an MPI communicator that depend neither on the number of processes,
 * nor on how they share the data, nor on the order in which MPI adds up. Each result is the exact
 * sum, rounded once. It has the bits that rgsafemath_repro_sum and rgsafemath_repro_dot return for
 * all data in one process.
 *
 * Each process sends three numbers for a sum, an rgsafemath_partial_t. They mostly settle the last
 * bit. Otherwise all processes find the same sum open, and a second reduction adds up its digits,
 * which are integers.
 *
 * These functions are collective: all processes of the communicator call the same function for the
 * same number of sums. Each process can have a different number of terms, or none. As in MPI, a
 * wrong argument calls the error handler of the communicator. By default that ends all processes,
 * which would wait for this one otherwise.
 *
 * The functions keep no state between calls. With MPI_THREAD_MULTIPLE, several threads can share a
 * context if each of them has its own communicator.
 */
#ifndef RGSAFEMATH_MPI_H
#define RGSAFEMATH_MPI_H

#include "rgsafemath.h"

#include <assert.h>
#include <mpi.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#ifdef __cplusplus
extern "C" {
#endif

/* The MPI datatypes below have the size of the accumulators. */
static_assert(
    sizeof(rgsafemath_repro_acc_t) % sizeof(uint64_t) == 0, "ReproAcc holds 64-bit words");
static_assert(sizeof(rgsafemath_sum2_t) == 2 * sizeof(double), "Sum2 holds two doubles");
static_assert(
    sizeof(rgsafemath_partial_t) == 3 * sizeof(double), "PartialSum holds three doubles");

/* Datatypes and operations for arrays of rgsafemath_repro_acc_t, rgsafemath_sum2_t and
 * rgsafemath_partial_t. All operations commute. Other reductions can use them too, such as
 * MPI_Iallreduce and MPI_Allreduce_init. */
typedef struct rgsafemath_mpi_context {
    MPI_Datatype dt_repro_acc;
    MPI_Datatype dt_sum2;
    MPI_Datatype dt_partial;
    MPI_Op op_repro_sum;
    MPI_Op op_sum2;
    MPI_Op op_partial;
    int initialized;
} rgsafemath_mpi_context_t;

/* MPI does not promise that the arrays of an operation are aligned. */
static inline void rgsafemath_mpi_repro_acc_user_op(
    void *invec, void *inoutvec, int *len, MPI_Datatype *datatype) {
    const char *in = (const char *)invec;
    char *inout = (char *)inoutvec;
    (void)datatype;
    for (int i = 0; i < *len; ++i) {
        rgsafemath_repro_acc_t sum, other;
        memcpy(&other, in + (size_t)i * sizeof(other), sizeof(other));
        memcpy(&sum, inout + (size_t)i * sizeof(sum), sizeof(sum));
        rgsafemath_repro_acc_merge(&sum, &other);
        memcpy(inout + (size_t)i * sizeof(sum), &sum, sizeof(sum));
    }
}

static inline void rgsafemath_mpi_sum2_user_op(
    void *invec, void *inoutvec, int *len, MPI_Datatype *datatype) {
    const char *in = (const char *)invec;
    char *inout = (char *)inoutvec;
    (void)datatype;
    for (int i = 0; i < *len; ++i) {
        rgsafemath_sum2_t sum, other;
        memcpy(&other, in + (size_t)i * sizeof(other), sizeof(other));
        memcpy(&sum, inout + (size_t)i * sizeof(sum), sizeof(sum));
        rgsafemath_sum2_merge(&sum, other);
        memcpy(inout + (size_t)i * sizeof(sum), &sum, sizeof(sum));
    }
}

static inline void rgsafemath_mpi_partial_user_op(
    void *invec, void *inoutvec, int *len, MPI_Datatype *datatype) {
    (void)datatype;
    rgsafemath_partial_merge(
        (rgsafemath_partial_t *)inoutvec, (const rgsafemath_partial_t *)invec, (size_t)*len);
}

/* Frees the datatypes and operations. Call it before MPI_Finalize. */
static inline int rgsafemath_mpi_finalize(rgsafemath_mpi_context_t *ctx) {
    int result = MPI_SUCCESS;
    if (!ctx || !ctx->initialized) return MPI_SUCCESS;
    MPI_Datatype *types[] = {&ctx->dt_repro_acc, &ctx->dt_sum2, &ctx->dt_partial};
    MPI_Op *ops[] = {&ctx->op_repro_sum, &ctx->op_sum2, &ctx->op_partial};
    for (int k = 0; k < 3; ++k) {
        int rc = *types[k] == MPI_DATATYPE_NULL ? MPI_SUCCESS : MPI_Type_free(types[k]);
        if (rc != MPI_SUCCESS) result = rc;
        rc = *ops[k] == MPI_OP_NULL ? MPI_SUCCESS : MPI_Op_free(ops[k]);
        if (rc != MPI_SUCCESS) result = rc;
    }
    ctx->initialized = 0;
    return result;
}

/* Call it after MPI_Init. It does not communicate. */
static inline int rgsafemath_mpi_init(rgsafemath_mpi_context_t *ctx) {
    if (!ctx) return MPI_ERR_ARG;
    ctx->dt_repro_acc = ctx->dt_sum2 = ctx->dt_partial = MPI_DATATYPE_NULL;
    ctx->op_repro_sum = ctx->op_sum2 = ctx->op_partial = MPI_OP_NULL;
    ctx->initialized = 1;
    int rc = MPI_Type_contiguous(
        (int)(sizeof(rgsafemath_repro_acc_t) / sizeof(uint64_t)), MPI_UINT64_T,
        &ctx->dt_repro_acc);
    if (rc == MPI_SUCCESS) rc = MPI_Type_commit(&ctx->dt_repro_acc);
    if (rc == MPI_SUCCESS) rc = MPI_Type_contiguous(2, MPI_DOUBLE, &ctx->dt_sum2);
    if (rc == MPI_SUCCESS) rc = MPI_Type_commit(&ctx->dt_sum2);
    if (rc == MPI_SUCCESS) rc = MPI_Type_contiguous(3, MPI_DOUBLE, &ctx->dt_partial);
    if (rc == MPI_SUCCESS) rc = MPI_Type_commit(&ctx->dt_partial);
    if (rc == MPI_SUCCESS) {
        rc = MPI_Op_create(rgsafemath_mpi_repro_acc_user_op, 1, &ctx->op_repro_sum);
    }
    if (rc == MPI_SUCCESS) rc = MPI_Op_create(rgsafemath_mpi_sum2_user_op, 1, &ctx->op_sum2);
    if (rc == MPI_SUCCESS) {
        rc = MPI_Op_create(rgsafemath_mpi_partial_user_op, 1, &ctx->op_partial);
    }
    if (rc != MPI_SUCCESS) rgsafemath_mpi_finalize(ctx);
    return rc;
}

static inline int rgsafemath_mpi_internal_error(MPI_Comm comm, int code) {
    MPI_Comm_call_errhandler(comm, code);
    return code;
}

static inline size_t rgsafemath_mpi_internal_min(size_t a, size_t b) {
    return a < b ? a : b;
}

/* Writes the digits of sum `k` over the terms of this process. */
typedef void (*rgsafemath_mpi_internal_digits_fn)(const void *terms, size_t k, int64_t *digits);

/* Merges `sums` over all processes and rounds them to `out`. `open` has room for `count` places.
 * `out` must not overlap the terms, which a second reduction reads again. */
static inline int rgsafemath_mpi_internal_settle(
    rgsafemath_partial_t *sums, size_t count, rgsafemath_mpi_internal_digits_fn digits_of,
    const void *terms, double *out, size_t *open, MPI_Comm comm,
    const rgsafemath_mpi_context_t *ctx) {
    enum { AT_ONCE = 16 };
    int inter = 0;
    size_t n_open = 0;
    int rc = MPI_Comm_test_inter(comm, &inter);
    if (rc != MPI_SUCCESS) return rc;
    if (inter) {
        /* A group gets the sums of the other group, and does not see which of its own are open. */
        for (; n_open < count; ++n_open) open[n_open] = n_open;
    } else {
        rc = MPI_Allreduce(
            MPI_IN_PLACE, sums, (int)count, ctx->dt_partial, ctx->op_partial, comm);
        if (rc != MPI_SUCCESS) return rc;
        /* MPI gives the same bits to all processes, so that they find the same sums open. */
        rgsafemath_partial_round(sums, count, out, open, &n_open);
    }
    for (size_t first = 0; first < n_open; first += AT_ONCE) {
        int64_t mine[AT_ONCE][RGSAFEMATH_SUM_DIGITS], all[AT_ONCE][RGSAFEMATH_SUM_DIGITS];
        const size_t some = rgsafemath_mpi_internal_min(n_open - first, AT_ONCE);
        for (size_t k = 0; k < some; ++k) digits_of(terms, open[first + k], mine[k]);
        rc = MPI_Allreduce(
            mine, all, (int)some * RGSAFEMATH_SUM_DIGITS, MPI_INT64_T, MPI_SUM, comm);
        if (rc != MPI_SUCCESS) return rc;
        for (size_t k = 0; k < some; ++k) {
            out[open[first + k]] = rgsafemath_round_digits(all[k]);
        }
    }
    return MPI_SUCCESS;
}

/* The terms of sum k are x[k][i] * y[k][i], or x[k][i] without a `y`. */
typedef struct rgsafemath_mpi_internal_dots {
    const double *const *x;
    const double *const *y;
    size_t n;
} rgsafemath_mpi_internal_dots_t;

static inline void rgsafemath_mpi_internal_dots_digits(
    const void *terms, size_t k, int64_t *digits) {
    const rgsafemath_mpi_internal_dots_t *dots = (const rgsafemath_mpi_internal_dots_t *)terms;
    if (dots->y) {
        rgsafemath_dot_digits(dots->x[k], dots->y[k], dots->n, digits);
    } else {
        rgsafemath_sum_digits(dots->x[k], dots->n, digits);
    }
}

/* out[k] becomes the sum of x[k][i] * y[k][i] over i < n and over all processes, for k < count.
 * If `y` is NULL, it becomes the sum of x[k][i]. Up to 256 sums share a reduction, so that one
 * call for several sums takes less time than several calls. */
static inline int rgsafemath_mpi_allreduce_repro_dots(
    const double *const *x, const double *const *y, size_t n, size_t count, double *out,
    MPI_Comm comm, const rgsafemath_mpi_context_t *ctx) {
    enum { AT_ONCE = 256 };
    /* Often many vectors x[k] meet the same y[k]. A block of it stays in the cache for all. */
    const size_t block = count > 1 ? (size_t)4096 : n;
    int wrong = !ctx || !ctx->initialized || (count && (!x || !out));
    for (size_t k = 0; !wrong && n && k < count; ++k) wrong = !x[k] || (y && !y[k]);
    if (wrong) return rgsafemath_mpi_internal_error(comm, MPI_ERR_ARG);
    for (size_t first = 0; first < count; first += AT_ONCE) {
        rgsafemath_partial_t sums[AT_ONCE];
        double results[AT_ONCE];
        size_t open[AT_ONCE];
        const rgsafemath_mpi_internal_dots_t dots = {x + first, y ? y + first : NULL, n};
        const size_t some = rgsafemath_mpi_internal_min(count - first, AT_ONCE);
        for (size_t k = 0; k < some; ++k) sums[k] = rgsafemath_partial_sum(NULL, 0);
        for (size_t i = 0; i < n; i += block) {
            const size_t m = rgsafemath_mpi_internal_min(n - i, block);
            for (size_t k = 0; k < some; ++k) {
                const rgsafemath_partial_t sum =
                    y ? rgsafemath_partial_dot(dots.x[k] + i, dots.y[k] + i, m)
                      : rgsafemath_partial_sum(dots.x[k] + i, m);
                rgsafemath_partial_merge(&sums[k], &sum, 1);
            }
        }
        const int rc = rgsafemath_mpi_internal_settle(
            sums, some, rgsafemath_mpi_internal_dots_digits, &dots, results, open, comm, ctx);
        if (rc != MPI_SUCCESS) return rc;
        memcpy(out + first, results, some * sizeof(double));
    }
    return MPI_SUCCESS;
}

/* The sum of the numbers of all processes. */
static inline int rgsafemath_mpi_allreduce_repro(
    const double *local_buf, size_t local_n, double *out_sum, MPI_Comm comm,
    const rgsafemath_mpi_context_t *ctx) {
    return rgsafemath_mpi_allreduce_repro_dots(&local_buf, NULL, local_n, 1, out_sum, comm, ctx);
}

/* The dot product of two vectors that the processes share in the same way. */
static inline int rgsafemath_mpi_allreduce_repro_dot(
    const double *x, const double *y, size_t local_n, double *out_dot, MPI_Comm comm,
    const rgsafemath_mpi_context_t *ctx) {
    return rgsafemath_mpi_allreduce_repro_dots(&x, &y, local_n, 1, out_dot, comm, ctx);
}

/* rgsafemath_mpi_allreduce_repro by another name. A sum in twice the working precision needs no
 * less communication. */
static inline int rgsafemath_mpi_allreduce_sum2(
    const double *local_buf, size_t local_n, double *out_sum, MPI_Comm comm,
    const rgsafemath_mpi_context_t *ctx) {
    return rgsafemath_mpi_allreduce_repro(local_buf, local_n, out_sum, comm, ctx);
}

/* Tells whether this process gets the result of a reduction, and whether it has terms for it.
 * Between two groups, `root` is MPI_ROOT or MPI_PROC_NULL in the group that has no terms. */
static inline int rgsafemath_mpi_internal_role(
    int root, MPI_Comm comm, int *is_root, int *has_terms) {
    int inter = 0, rank = 0, size = 0;
    int rc = MPI_Comm_test_inter(comm, &inter);
    if (rc == MPI_SUCCESS) rc = MPI_Comm_rank(comm, &rank);
    if (rc == MPI_SUCCESS) rc = MPI_Comm_size(comm, &size);
    if (rc != MPI_SUCCESS) return rc;
    if (!inter && (root < 0 || root >= size)) {
        return rgsafemath_mpi_internal_error(comm, MPI_ERR_ROOT);
    }
    *is_root = inter ? root == MPI_ROOT : root == rank;
    *has_terms = !inter || (root != MPI_ROOT && root != MPI_PROC_NULL);
    return MPI_SUCCESS;
}

/* The sum of the numbers of all processes. Only `root` gets it. */
static inline int rgsafemath_mpi_reduce_repro(
    const double *local_buf, size_t local_n, double *out_sum, int root, MPI_Comm comm,
    const rgsafemath_mpi_context_t *ctx) {
    int is_root = 0, has_terms = 0;
    double sum = 0.0;
    int rc = rgsafemath_mpi_internal_role(root, comm, &is_root, &has_terms);
    if (rc != MPI_SUCCESS) return rc;
    if (is_root && !out_sum) return rgsafemath_mpi_internal_error(comm, MPI_ERR_ARG);
    /* The process with the result does not know how to round without the others. */
    rc = rgsafemath_mpi_allreduce_repro(
        has_terms ? local_buf : NULL, has_terms ? local_n : 0, &sum, comm, ctx);
    if (rc == MPI_SUCCESS && is_root) *out_sum = sum;
    return rc;
}

/* Numbers of 16 bits. */
typedef struct rgsafemath_mpi_internal_halves {
    const uint16_t *bits;
    size_t n;
    double (*widen)(uint16_t bits);
} rgsafemath_mpi_internal_halves_t;

static inline void rgsafemath_mpi_internal_halves_digits(
    const void *terms, size_t k, int64_t *digits) {
    enum { BLOCK = 256 };
    const rgsafemath_mpi_internal_halves_t *halves =
        (const rgsafemath_mpi_internal_halves_t *)terms;
    (void)k;
    rgsafemath_sum_digits(NULL, 0, digits);
    for (size_t i = 0; i < halves->n; i += BLOCK) {
        double wide[BLOCK];
        int64_t sum[RGSAFEMATH_SUM_DIGITS];
        const size_t m = rgsafemath_mpi_internal_min(halves->n - i, BLOCK);
        for (size_t j = 0; j < m; ++j) wide[j] = halves->widen(halves->bits[i + j]);
        rgsafemath_sum_digits(wide, m, sum);
        for (int d = 0; d < RGSAFEMATH_SUM_DIGITS; ++d) digits[d] += sum[d];
    }
}

static inline int rgsafemath_mpi_internal_allreduce_halves(
    const uint16_t *bits, size_t n, rgsafemath_partial_t (*sum_of)(const uint16_t *, size_t),
    double (*widen)(uint16_t), double *out, MPI_Comm comm, const rgsafemath_mpi_context_t *ctx) {
    const rgsafemath_mpi_internal_halves_t halves = {bits, n, widen};
    size_t open;
    if (!ctx || !ctx->initialized || !out || (n && !bits)) {
        return rgsafemath_mpi_internal_error(comm, MPI_ERR_ARG);
    }
    rgsafemath_partial_t sum = sum_of(bits, n);
    return rgsafemath_mpi_internal_settle(
        &sum, 1, rgsafemath_mpi_internal_halves_digits, &halves, out, &open, comm, ctx);
}

/* The sum of the IEEE 754 binary16 numbers of all processes, as a double. */
static inline int rgsafemath_mpi_allreduce_repro_f16(
    const uint16_t *local_f16, size_t local_n, double *out_sum, MPI_Comm comm,
    const rgsafemath_mpi_context_t *ctx) {
    return rgsafemath_mpi_internal_allreduce_halves(
        local_f16, local_n, rgsafemath_partial_sum_f16, rgsafemath_f16_to_f64, out_sum, comm, ctx);
}

/* The sum of the bfloat16 numbers of all processes, as a double. */
static inline int rgsafemath_mpi_allreduce_repro_bf16(
    const uint16_t *local_bf16, size_t local_n, double *out_sum, MPI_Comm comm,
    const rgsafemath_mpi_context_t *ctx) {
    return rgsafemath_mpi_internal_allreduce_halves(
        local_bf16, local_n, rgsafemath_partial_sum_bf16, rgsafemath_bf16_to_f64, out_sum, comm,
        ctx);
}

/* The sum of one number, or of none without an `x`. */
static inline rgsafemath_partial_t rgsafemath_mpi_internal_one(const double *x) {
    /* Sums of larger numbers can overflow, and rgsafemath_partial_sum takes care of them. */
    const double large = 9e288;
    if (x && *x < large && *x > -large) {
        const rgsafemath_partial_t sum = {*x, 0.0, 0.0};
        return sum;
    }
    return rgsafemath_partial_sum(x, 1);
}

static inline void rgsafemath_mpi_internal_vec_digits(
    const void *terms, size_t k, int64_t *digits) {
    const double *x = (const double *)terms;
    rgsafemath_sum_digits(x ? x + k : NULL, 1, digits);
}

/* The sum of each element of `x` over all processes. A process without terms has no `x`, and one
 * that gets no result has no `out`. All processes get the results if `root` is negative. */
static inline int rgsafemath_mpi_internal_vec(
    const double *x, double *out, size_t count, int root, MPI_Comm comm,
    const rgsafemath_mpi_context_t *ctx) {
    /* With LEAST results per process, each process gets all terms of its share of the results and
     * adds them up. The shares of all processes have up to MOST results at a time. */
    enum { LEAST = 64, MOST = 1 << 17 };
    const size_t each = sizeof(rgsafemath_partial_t) + sizeof(double) + sizeof(size_t);
    int inter = 0, n_ranks = 1;
    if (!ctx || !ctx->initialized) return rgsafemath_mpi_internal_error(comm, MPI_ERR_ARG);
    int rc = MPI_Comm_test_inter(comm, &inter);
    if (rc == MPI_SUCCESS) rc = MPI_Comm_size(comm, &n_ranks);
    if (rc != MPI_SUCCESS || !count) return rc;

    const size_t size = (size_t)n_ranks;
    size_t share = 0;
    if (!inter && count / size >= LEAST) {
        share = MOST / size < LEAST ? (size_t)LEAST : MOST / size;
        share = rgsafemath_mpi_internal_min(count / size, share);
    }
    const size_t bytes = share ? (size + 1) * share * sizeof(double)
                               : rgsafemath_mpi_internal_min(count, MOST) * each;
    double *memory = (double *)malloc(bytes);
    if (!memory) return rgsafemath_mpi_internal_error(comm, MPI_ERR_NO_MEM);

    size_t done = 0;
    while (share && rc == MPI_SUCCESS && count - done >= size) {
        share = rgsafemath_mpi_internal_min(share, (count - done) / size);
        double *sums = memory + size * share, *to = out ? out + done : NULL;
        const int n = (int)share;
        rc = MPI_Alltoall(x + done, n, MPI_DOUBLE, memory, n, MPI_DOUBLE, comm);
        if (rc != MPI_SUCCESS) break;
        rgsafemath_repro_sum_columns(memory, size, share, sums);
        rc = root < 0 ? MPI_Allgather(sums, n, MPI_DOUBLE, to, n, MPI_DOUBLE, comm)
                      : MPI_Gather(sums, n, MPI_DOUBLE, to, n, MPI_DOUBLE, root, comm);
        done += size * share;
    }

    const size_t room = bytes / each;
    rgsafemath_partial_t *sums = (rgsafemath_partial_t *)memory;
    double *results = (double *)(sums + room);
    size_t *open = (size_t *)(results + room);
    while (rc == MPI_SUCCESS && done < count) {
        const size_t some = rgsafemath_mpi_internal_min(count - done, room);
        const double *terms = x ? x + done : NULL;
        for (size_t k = 0; k < some; ++k) {
            sums[k] = rgsafemath_mpi_internal_one(terms ? terms + k : NULL);
        }
        rc = rgsafemath_mpi_internal_settle(
            sums, some, rgsafemath_mpi_internal_vec_digits, terms, results, open, comm, ctx);
        if (rc == MPI_SUCCESS && out) memcpy(out + done, results, some * sizeof(double));
        done += some;
    }
    free(memory);
    return rc;
}

/* The elementwise sum of the vectors of all processes, like MPI_Allreduce with MPI_SUM. `sendbuf`
 * can be MPI_IN_PLACE. */
static inline int rgsafemath_mpi_allreduce_repro_vec(
    const double *sendbuf, double *recvbuf, size_t count, MPI_Comm comm,
    const rgsafemath_mpi_context_t *ctx) {
    const double *x = (const void *)sendbuf == MPI_IN_PLACE ? recvbuf : sendbuf;
    if (count && (!x || !recvbuf)) return rgsafemath_mpi_internal_error(comm, MPI_ERR_ARG);
    return rgsafemath_mpi_internal_vec(x, recvbuf, count, -1, comm, ctx);
}

/* The same sums, like MPI_Reduce with MPI_SUM. Only `root` gets them, and only there `sendbuf` can
 * be MPI_IN_PLACE. */
static inline int rgsafemath_mpi_reduce_repro_vec(
    const double *sendbuf, double *recvbuf, size_t count, int root, MPI_Comm comm,
    const rgsafemath_mpi_context_t *ctx) {
    int is_root = 0, has_terms = 0;
    const int rc = rgsafemath_mpi_internal_role(root, comm, &is_root, &has_terms);
    if (rc != MPI_SUCCESS) return rc;
    const double *x = is_root && (const void *)sendbuf == MPI_IN_PLACE ? recvbuf : sendbuf;
    const int no_terms = !x || (const void *)x == MPI_IN_PLACE;
    if (count && ((has_terms && no_terms) || (is_root && !recvbuf))) {
        return rgsafemath_mpi_internal_error(comm, MPI_ERR_ARG);
    }
    return rgsafemath_mpi_internal_vec(
        has_terms ? x : NULL, is_root ? recvbuf : NULL, count, root, comm, ctx);
}

/* Adds blocks of residues. Each block comes after its modulus. */
static inline void rgsafemath_mpi_internal_residues_op(
    void *invec, void *inoutvec, int *len, MPI_Datatype *datatype) {
    const uint8_t *in = (const uint8_t *)invec;
    uint8_t *inout = (uint8_t *)inoutvec;
    int size = 0;
    MPI_Type_size(*datatype, &size);
    for (int i = 0; i < *len; ++i, in += size, inout += size) {
        uint16_t modulus;
        memcpy(&modulus, in, sizeof(modulus));
        rgsafemath_output_lattice_mod_add_inplace(
            inout + sizeof(modulus), in + sizeof(modulus), (size_t)size - sizeof(modulus),
            modulus);
    }
}

/* Where block `k` begins. A channel has `count` residues, and its last block can be shorter. */
static inline size_t rgsafemath_mpi_internal_block(
    size_t k, size_t count, size_t block, size_t *length) {
    const size_t per_channel = (count - 1) / block + 1, begin = k % per_channel * block;
    *length = rgsafemath_mpi_internal_min(count - begin, block);
    return k / per_channel * count + begin;
}

/* Adds the residues of all processes. The arrays have nmod channels of `count` residues each, and
 * channel h counts modulo moduli[h]. Only `root` gets the sums, for
 * rgsafemath_output_lattice_finalize_from_residues, which rounds once. Only there send_packed can
 * be MPI_IN_PLACE. */
static inline int rgsafemath_mpi_reduce_output_lattice_residues(
    const uint8_t *send_packed, uint8_t *recv_packed, const uint16_t *moduli, size_t nmod,
    size_t count, int root, MPI_Comm comm) {
    enum { MESSAGE = 1 << 14, HEAD = 2, BLOCK = 1022 };
    uint8_t mine[MESSAGE], all[MESSAGE];
    int is_root = 0, has_terms = 0;
    if (nmod == 0 || count == 0) return MPI_SUCCESS;
    int rc = rgsafemath_mpi_internal_role(root, comm, &is_root, &has_terms);
    if (rc != MPI_SUCCESS) return rc;
    if (is_root && (const void *)send_packed == MPI_IN_PLACE) send_packed = recv_packed;
    const int no_terms = !send_packed || (const void *)send_packed == MPI_IN_PLACE;
    if (!moduli || (has_terms && no_terms) || (is_root && !recv_packed) ||
        nmod > SIZE_MAX / count) {
        return rgsafemath_mpi_internal_error(comm, MPI_ERR_ARG);
    }

    const size_t block = rgsafemath_mpi_internal_min(count, BLOCK), size = HEAD + block;
    const size_t blocks = nmod * ((count - 1) / block + 1), at_once = MESSAGE / size;
    MPI_Datatype type = MPI_DATATYPE_NULL;
    MPI_Op op = MPI_OP_NULL;
    rc = MPI_Type_contiguous((int)size, MPI_BYTE, &type);
    if (rc == MPI_SUCCESS) rc = MPI_Type_commit(&type);
    if (rc == MPI_SUCCESS) rc = MPI_Op_create(rgsafemath_mpi_internal_residues_op, 1, &op);
    for (size_t first = 0; rc == MPI_SUCCESS && first < blocks; first += at_once) {
        const size_t some = rgsafemath_mpi_internal_min(blocks - first, at_once);
        size_t length = 0;
        memset(mine, 0, some * size);
        for (size_t k = 0; k < some; ++k) {
            const size_t at = rgsafemath_mpi_internal_block(first + k, count, block, &length);
            memcpy(mine + k * size, &moduli[at / count], HEAD);
            if (has_terms) memcpy(mine + k * size + HEAD, send_packed + at, length);
        }
        rc = MPI_Reduce(mine, all, (int)some, type, op, root, comm);
        for (size_t k = 0; is_root && rc == MPI_SUCCESS && k < some; ++k) {
            const size_t at = rgsafemath_mpi_internal_block(first + k, count, block, &length);
            memcpy(recv_packed + at, all + k * size + HEAD, length);
        }
    }
    if (op != MPI_OP_NULL) MPI_Op_free(&op);
    if (type != MPI_DATATYPE_NULL) MPI_Type_free(&type);
    return rc;
}

#ifdef __cplusplus
}
#endif

#endif /* RGSAFEMATH_MPI_H */
