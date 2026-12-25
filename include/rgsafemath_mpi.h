/* MIT License -- Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>
 *
 * First-class MPI-3+ drop-in reproducible and compensated collective primitives
 * backed by rgsafemath's 552-byte zero-heap ReproAcc superaccumulator and
 * AVX-512F/AVX2/NEON Sum2 kernels.
 *
 * Works seamlessly over OpenMPI (including OMPI_MCA_pml=ucx), MPICH, Intel MPI,
 * and Cray MPICH.
 */
#ifndef RGSAFEMATH_MPI_H
#define RGSAFEMATH_MPI_H

#include "rgsafemath.h"

#include <assert.h>
#include <limits.h>
#include <mpi.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#ifdef __cplusplus
extern "C" {
#endif

/* The MPI datatypes below have the size of the accumulators. */
static_assert(sizeof(rgsafemath_repro_acc_t) % sizeof(uint64_t) == 0, "ReproAcc holds 64-bit words");
static_assert(sizeof(rgsafemath_sum2_t) == 2 * sizeof(double), "Sum2 holds two doubles");

typedef struct rgsafemath_mpi_context {
    MPI_Datatype dt_repro_acc;
    MPI_Datatype dt_sum2;
    MPI_Op op_repro_sum;
    MPI_Op op_sum2;
    int initialized;
} rgsafemath_mpi_context_t;

/* Associative and commutative MPI_Op callback merging arrays of ReproAcc (552 B POD).
 * Copy through unsigned char so a byte-staged reduction buffer is not aliased.
 */
static void rgsafemath_mpi_repro_acc_user_op(
    void *invec, void *inoutvec, int *len, MPI_Datatype *datatype) {
    (void)datatype;
    if (!invec || !inoutvec || !len || *len <= 0) {
        return;
    }
    const unsigned char *in_bytes = (const unsigned char *)invec;
    unsigned char *io_bytes = (unsigned char *)inoutvec;
    const int n = *len;
    for (int i = 0; i < n; ++i) {
        rgsafemath_repro_acc_t in_acc;
        rgsafemath_repro_acc_t io_acc;
        const size_t off = (size_t)i * sizeof(in_acc);
        memcpy(&in_acc, in_bytes + off, sizeof(in_acc));
        memcpy(&io_acc, io_bytes + off, sizeof(io_acc));
        rgsafemath_repro_acc_merge(&io_acc, &in_acc);
        memcpy(io_bytes + off, &io_acc, sizeof(io_acc));
    }
}

/* Associative and commutative MPI_Op callback merging arrays of Sum2 (16 B POD). */
static void rgsafemath_mpi_sum2_user_op(
    void *invec, void *inoutvec, int *len, MPI_Datatype *datatype) {
    (void)datatype;
    if (!invec || !inoutvec || !len || *len <= 0) {
        return;
    }
    const unsigned char *in_bytes = (const unsigned char *)invec;
    unsigned char *io_bytes = (unsigned char *)inoutvec;
    const int n = *len;
    for (int i = 0; i < n; ++i) {
        rgsafemath_sum2_t in_acc;
        rgsafemath_sum2_t io_acc;
        const size_t off = (size_t)i * sizeof(in_acc);
        memcpy(&in_acc, in_bytes + off, sizeof(in_acc));
        memcpy(&io_acc, io_bytes + off, sizeof(io_acc));
        rgsafemath_sum2_merge(&io_acc, in_acc);
        memcpy(io_bytes + off, &io_acc, sizeof(io_acc));
    }
}

static inline int rgsafemath_mpi_init(rgsafemath_mpi_context_t *ctx) {
    if (!ctx) return MPI_ERR_ARG;
    ctx->initialized = 0;
    int rc = MPI_Type_contiguous(
        (int)(sizeof(rgsafemath_repro_acc_t) / sizeof(uint64_t)),
        MPI_UINT64_T, &ctx->dt_repro_acc);
    if (rc != MPI_SUCCESS) return rc;
    rc = MPI_Type_commit(&ctx->dt_repro_acc);
    if (rc != MPI_SUCCESS) {
        MPI_Type_free(&ctx->dt_repro_acc);
        return rc;
    }

    rc = MPI_Type_contiguous(2, MPI_DOUBLE, &ctx->dt_sum2);
    if (rc != MPI_SUCCESS) {
        MPI_Type_free(&ctx->dt_repro_acc);
        return rc;
    }
    rc = MPI_Type_commit(&ctx->dt_sum2);
    if (rc != MPI_SUCCESS) {
        MPI_Type_free(&ctx->dt_sum2);
        MPI_Type_free(&ctx->dt_repro_acc);
        return rc;
    }

    rc = MPI_Op_create(rgsafemath_mpi_repro_acc_user_op, /*commute=*/1, &ctx->op_repro_sum);
    if (rc != MPI_SUCCESS) {
        MPI_Type_free(&ctx->dt_sum2);
        MPI_Type_free(&ctx->dt_repro_acc);
        return rc;
    }
    rc = MPI_Op_create(rgsafemath_mpi_sum2_user_op, /*commute=*/1, &ctx->op_sum2);
    if (rc != MPI_SUCCESS) {
        MPI_Op_free(&ctx->op_repro_sum);
        MPI_Type_free(&ctx->dt_sum2);
        MPI_Type_free(&ctx->dt_repro_acc);
        return rc;
    }

    ctx->initialized = 1;
    return MPI_SUCCESS;
}

static inline int rgsafemath_mpi_finalize(rgsafemath_mpi_context_t *ctx) {
    if (!ctx || !ctx->initialized) return MPI_SUCCESS;
    MPI_Op_free(&ctx->op_repro_sum);
    MPI_Op_free(&ctx->op_sum2);
    MPI_Type_free(&ctx->dt_repro_acc);
    MPI_Type_free(&ctx->dt_sum2);
    ctx->initialized = 0;
    return MPI_SUCCESS;
}

/* Bit-exact, rank-count- and topology-invariant distributed sum across `comm`. */
static inline int rgsafemath_mpi_allreduce_repro(
    const double *local_buf,
    size_t local_n,
    double *out_sum,
    MPI_Comm comm,
    const rgsafemath_mpi_context_t *ctx) {
    if (!out_sum || !ctx || !ctx->initialized) return MPI_ERR_ARG;
    rgsafemath_repro_acc_t local_acc = rgsafemath_repro_acc_init();
    if (local_buf && local_n > 0) {
        rgsafemath_repro_acc_add_slice(&local_acc, local_buf, local_n);
    }
    rgsafemath_repro_acc_t global_acc = rgsafemath_repro_acc_init();
    int rc = MPI_Allreduce(
        &local_acc, &global_acc, 1, ctx->dt_repro_acc, ctx->op_repro_sum, comm);
    if (rc != MPI_SUCCESS) return rc;
    *out_sum = rgsafemath_repro_acc_finalize(&global_acc);
    return MPI_SUCCESS;
}

/* Root-only bit-exact, rank-invariant distributed sum across `comm`. */
static inline int rgsafemath_mpi_reduce_repro(
    const double *local_buf,
    size_t local_n,
    double *out_sum,
    int root,
    MPI_Comm comm,
    const rgsafemath_mpi_context_t *ctx) {
    if (!ctx || !ctx->initialized) return MPI_ERR_ARG;
    int rank = 0;
    MPI_Comm_rank(comm, &rank);
    rgsafemath_repro_acc_t local_acc = rgsafemath_repro_acc_init();
    if (local_buf && local_n > 0) {
        rgsafemath_repro_acc_add_slice(&local_acc, local_buf, local_n);
    }
    rgsafemath_repro_acc_t global_acc = rgsafemath_repro_acc_init();
    int rc = MPI_Reduce(
        &local_acc, &global_acc, 1, ctx->dt_repro_acc, ctx->op_repro_sum, root, comm);
    if (rc != MPI_SUCCESS) return rc;
    if (rank == root && out_sum) {
        *out_sum = rgsafemath_repro_acc_finalize(&global_acc);
    }
    return MPI_SUCCESS;
}

/* Bit-exact, rank-invariant distributed dot product across `comm` (for CG/GMRES/L-BFGS). */
static inline int rgsafemath_mpi_allreduce_repro_dot(
    const double *x,
    const double *y,
    size_t local_n,
    double *out_dot,
    MPI_Comm comm,
    const rgsafemath_mpi_context_t *ctx) {
    if (!out_dot || !ctx || !ctx->initialized) return MPI_ERR_ARG;
    rgsafemath_repro_acc_t local_acc = rgsafemath_repro_acc_init();
    if (x && y) {
        for (size_t i = 0; i < local_n; ++i) {
            rgsafemath_repro_acc_add_prod(&local_acc, x[i], y[i]);
        }
    }
    rgsafemath_repro_acc_t global_acc = rgsafemath_repro_acc_init();
    int rc = MPI_Allreduce(
        &local_acc, &global_acc, 1, ctx->dt_repro_acc, ctx->op_repro_sum, comm);
    if (rc != MPI_SUCCESS) return rc;
    *out_dot = rgsafemath_repro_acc_finalize(&global_acc);
    return MPI_SUCCESS;
}

/* Element-wise bit-exact vector Allreduce of `count` doubles (e.g., distributed gradients/forces). */
static inline int rgsafemath_mpi_allreduce_repro_vec(
    const double *sendbuf,
    double *recvbuf,
    int count,
    MPI_Comm comm,
    const rgsafemath_mpi_context_t *ctx) {
    if (count < 0 || !ctx || !ctx->initialized) return MPI_ERR_ARG;
    if (count == 0) return MPI_SUCCESS;

    /* Chunked staging keeps peak stack/heap footprint bounded even for large gradient vectors. */
    const int CHUNK = 1024;
    int chunk_len = count < CHUNK ? count : CHUNK;
    rgsafemath_repro_acc_t *s_acc = NULL;
    rgsafemath_repro_acc_t *r_acc = NULL;
    if (sendbuf && recvbuf) {
        s_acc = (rgsafemath_repro_acc_t *)malloc((size_t)chunk_len * sizeof(rgsafemath_repro_acc_t));
        r_acc = (rgsafemath_repro_acc_t *)malloc((size_t)chunk_len * sizeof(rgsafemath_repro_acc_t));
    }
    int local_ok = (sendbuf != NULL && recvbuf != NULL && s_acc != NULL && r_acc != NULL);
    if (!local_ok) {
        free(s_acc);
        free(r_acc);
        s_acc = NULL;
        r_acc = NULL;
    }
    int all_ok = 0;
    int arc = MPI_Allreduce(&local_ok, &all_ok, 1, MPI_INT, MPI_MIN, comm);
    if (arc != MPI_SUCCESS) {
        free(s_acc);
        free(r_acc);
        return arc;
    }
    if (!all_ok) {
        free(s_acc);
        free(r_acc);
        if (!sendbuf || !recvbuf) return MPI_ERR_ARG;
        return MPI_ERR_NO_MEM;
    }

    int rc = MPI_SUCCESS;
    for (int offset = 0; offset < count; ) {
        int n = count - offset;
        if (n > chunk_len) n = chunk_len;
        for (int i = 0; i < n; ++i) {
            s_acc[i] = rgsafemath_repro_acc_init();
            rgsafemath_repro_acc_add(&s_acc[i], sendbuf[offset + i]);
        }
        rc = MPI_Allreduce(s_acc, r_acc, n, ctx->dt_repro_acc, ctx->op_repro_sum, comm);
        if (rc != MPI_SUCCESS) break;
        for (int i = 0; i < n; ++i) {
            recvbuf[offset + i] = rgsafemath_repro_acc_finalize(&r_acc[i]);
        }
        offset += n;
    }

    free(s_acc);
    free(r_acc);
    return rc;
}

/* Overflow-free, bit-exact distributed f16 (IEEE binary16) reduction across `comm`. */
static inline int rgsafemath_mpi_allreduce_repro_f16(
    const uint16_t *local_f16,
    size_t local_n,
    double *out_sum,
    MPI_Comm comm,
    const rgsafemath_mpi_context_t *ctx) {
    if (!out_sum || !ctx || !ctx->initialized) return MPI_ERR_ARG;
    rgsafemath_repro_acc_t local_acc = rgsafemath_repro_acc_init();
    if (local_f16) {
        for (size_t i = 0; i < local_n; ++i) {
            rgsafemath_repro_acc_add(&local_acc, rgsafemath_f16_to_f64(local_f16[i]));
        }
    }
    rgsafemath_repro_acc_t global_acc = rgsafemath_repro_acc_init();
    int rc = MPI_Allreduce(
        &local_acc, &global_acc, 1, ctx->dt_repro_acc, ctx->op_repro_sum, comm);
    if (rc != MPI_SUCCESS) return rc;
    *out_sum = rgsafemath_repro_acc_finalize(&global_acc);
    return MPI_SUCCESS;
}

/* Overflow-free, bit-exact distributed bf16 (bfloat16) reduction across `comm`. */
static inline int rgsafemath_mpi_allreduce_repro_bf16(
    const uint16_t *local_bf16,
    size_t local_n,
    double *out_sum,
    MPI_Comm comm,
    const rgsafemath_mpi_context_t *ctx) {
    if (!out_sum || !ctx || !ctx->initialized) return MPI_ERR_ARG;
    rgsafemath_repro_acc_t local_acc = rgsafemath_repro_acc_init();
    if (local_bf16) {
        for (size_t i = 0; i < local_n; ++i) {
            rgsafemath_repro_acc_add(&local_acc, rgsafemath_bf16_to_f64(local_bf16[i]));
        }
    }
    rgsafemath_repro_acc_t global_acc = rgsafemath_repro_acc_init();
    int rc = MPI_Allreduce(
        &local_acc, &global_acc, 1, ctx->dt_repro_acc, ctx->op_repro_sum, comm);
    if (rc != MPI_SUCCESS) return rc;
    *out_sum = rgsafemath_repro_acc_finalize(&global_acc);
    return MPI_SUCCESS;
}

/* Fast SIMD AVX-512F/AVX2/NEON 106-bit compensated distributed sum across `comm`. */
static inline int rgsafemath_mpi_allreduce_sum2(
    const double *local_buf,
    size_t local_n,
    double *out_sum,
    MPI_Comm comm,
    const rgsafemath_mpi_context_t *ctx) {
    if (!out_sum || !ctx || !ctx->initialized) return MPI_ERR_ARG;
    rgsafemath_sum2_t local_acc = rgsafemath_sum2_init();
    if (local_buf && local_n > 0) {
        rgsafemath_sum2_add(&local_acc, rgsafemath_sum2(local_buf, local_n));
    }
    rgsafemath_sum2_t global_acc = rgsafemath_sum2_init();
    int rc = MPI_Allreduce(&local_acc, &global_acc, 1, ctx->dt_sum2, ctx->op_sum2, comm);
    if (rc != MPI_SUCCESS) return rc;
    *out_sum = rgsafemath_sum2_value(global_acc);
    return MPI_SUCCESS;
}

/* Per-translation-unit modulus for the commutative lattice MPI_Op.
 * The helper is not safe to call concurrently on one rank. */
static inline uint16_t *rgsafemath_mpi_lattice_modulus_slot(void) {
    static uint16_t modulus;
    return &modulus;
}

static inline void rgsafemath_mpi_output_lattice_user_op(
    void *invec, void *inoutvec, int *len, MPI_Datatype *datatype) {
    (void)datatype;
    if (!invec || !inoutvec || !len || *len <= 0) {
        return;
    }
    rgsafemath_output_lattice_mod_add_inplace(
        (uint8_t *)inoutvec,
        (const uint8_t *)invec,
        (size_t)(*len),
        *rgsafemath_mpi_lattice_modulus_slot());
}

/* Commutative modular add of channel-major uint8 residues.
 * Each channel uses moduli[h]. Rounding stays with the caller, on root,
 * after this reduction. send_packed and recv_packed hold nmod * count bytes. */
static inline int rgsafemath_mpi_reduce_output_lattice_residues(
    const uint8_t *send_packed,
    uint8_t *recv_packed,
    const uint16_t *moduli,
    size_t nmod,
    size_t count,
    int root,
    MPI_Comm comm) {
    if (nmod == 0 || count == 0) {
        return MPI_SUCCESS;
    }
    if (!send_packed || !recv_packed || !moduli || count > (size_t)INT_MAX) {
        return MPI_ERR_ARG;
    }
    if (nmod > SIZE_MAX / count) {
        return MPI_ERR_ARG;
    }
    MPI_Op op;
    int rc = MPI_Op_create(rgsafemath_mpi_output_lattice_user_op, /*commute=*/1, &op);
    if (rc != MPI_SUCCESS) {
        return rc;
    }
    for (size_t channel = 0; channel < nmod; ++channel) {
        *rgsafemath_mpi_lattice_modulus_slot() = moduli[channel];
        const uint8_t *send = send_packed + channel * count;
        uint8_t *recv = recv_packed + channel * count;
        rc = MPI_Reduce(
            (void *)send, recv, (int)count, MPI_UNSIGNED_CHAR, op, root, comm);
        if (rc != MPI_SUCCESS) {
            break;
        }
    }
    MPI_Op_free(&op);
    return rc;
}

#ifdef __cplusplus
}
#endif

#endif /* RGSAFEMATH_MPI_H */
