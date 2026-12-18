/* MIT License -- Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>
 *
 * Zero-code-change PMPI drop-in interposition library (`librgsafemath_pmpi.so`).
 *
 * Usage:
 *   LD_PRELOAD=/path/to/librgsafemath_pmpi.so mpirun -np 16 ./unmodified_mpi_app
 *
 * Transparently intercepts MPI_Allreduce and MPI_Reduce calls on
 * (MPI_DOUBLE, MPI_SUM) -- including MPI_IN_PLACE -- and executes them via
 * rgsafemath's bit-exact, rank-count-invariant 552-byte ReproAcc (default) or
 * 106-bit Sum2 (RGSAFEMATH_PMPI_MODE=sum2).
 *
 * Environment variables:
 *   RGSAFEMATH_PMPI_MODE  = repro | sum2 | off  (default: repro)
 *   RGSAFEMATH_PMPI_STATS = 1                   (print rank-0 stats on MPI_Finalize)
 */
#include "rgsafemath.h"

#include <mpi.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef enum {
    PMPI_MODE_OFF = 0,
    PMPI_MODE_REPRO = 1,
    PMPI_MODE_SUM2 = 2
} pmpi_mode_t;

static MPI_Datatype g_dt_repro = MPI_DATATYPE_NULL;
static MPI_Datatype g_dt_sum2 = MPI_DATATYPE_NULL;
static MPI_Op g_op_repro = MPI_OP_NULL;
static MPI_Op g_op_sum2 = MPI_OP_NULL;
static int g_initialized = 0;
static pmpi_mode_t g_mode = PMPI_MODE_REPRO;
static int g_print_stats = 0;
static uint64_t g_allreduce_calls = 0;
static uint64_t g_reduce_calls = 0;
static uint64_t g_total_elements = 0;

static void pmpi_repro_op(void *invec, void *inoutvec, int *len, MPI_Datatype *dt) {
    (void)dt;
    const rgsafemath_repro_acc_t *in = (const rgsafemath_repro_acc_t *)invec;
    rgsafemath_repro_acc_t *inout = (rgsafemath_repro_acc_t *)inoutvec;
    const int n = *len;
    for (int i = 0; i < n; ++i) {
        rgsafemath_repro_acc_merge(&inout[i], &in[i]);
    }
}

static void pmpi_sum2_op(void *invec, void *inoutvec, int *len, MPI_Datatype *dt) {
    (void)dt;
    const rgsafemath_sum2_t *in = (const rgsafemath_sum2_t *)invec;
    rgsafemath_sum2_t *inout = (rgsafemath_sum2_t *)inoutvec;
    const int n = *len;
    for (int i = 0; i < n; ++i) {
        rgsafemath_sum2_merge(&inout[i], in[i]);
    }
}

static void pmpi_setup_once(void) {
    if (g_initialized) return;
    const char *env_mode = getenv("RGSAFEMATH_PMPI_MODE");
    if (env_mode) {
        if (strcmp(env_mode, "off") == 0) g_mode = PMPI_MODE_OFF;
        else if (strcmp(env_mode, "sum2") == 0) g_mode = PMPI_MODE_SUM2;
        else g_mode = PMPI_MODE_REPRO;
    }
    const char *env_stats = getenv("RGSAFEMATH_PMPI_STATS");
    if (env_stats && strcmp(env_stats, "1") == 0) g_print_stats = 1;

    PMPI_Type_contiguous((int)sizeof(rgsafemath_repro_acc_t), MPI_BYTE, &g_dt_repro);
    PMPI_Type_commit(&g_dt_repro);
    PMPI_Type_contiguous((int)sizeof(rgsafemath_sum2_t), MPI_BYTE, &g_dt_sum2);
    PMPI_Type_commit(&g_dt_sum2);
    PMPI_Op_create(pmpi_repro_op, 1, &g_op_repro);
    PMPI_Op_create(pmpi_sum2_op, 1, &g_op_sum2);
    g_initialized = 1;
}

int MPI_Init(int *argc, char ***argv) {
    int rc = PMPI_Init(argc, argv);
    if (rc == MPI_SUCCESS) pmpi_setup_once();
    return rc;
}

int MPI_Init_thread(int *argc, char ***argv, int required, int *provided) {
    int rc = PMPI_Init_thread(argc, argv, required, provided);
    if (rc == MPI_SUCCESS) pmpi_setup_once();
    return rc;
}

int MPI_Finalize(void) {
    if (g_initialized) {
        if (g_print_stats) {
            int rank = 0;
            PMPI_Comm_rank(MPI_COMM_WORLD, &rank);
            if (rank == 0) {
                const char *mstr =
                    g_mode == PMPI_MODE_REPRO ? "repro" :
                    (g_mode == PMPI_MODE_SUM2 ? "sum2" : "off");
                fprintf(
                    stderr,
                    "[rgsafemath-pmpi] mode=%s intercepted allreduce=%llu reduce=%llu elements=%llu\n",
                    mstr,
                    (unsigned long long)g_allreduce_calls,
                    (unsigned long long)g_reduce_calls,
                    (unsigned long long)g_total_elements);
            }
        }
        PMPI_Op_free(&g_op_repro);
        PMPI_Op_free(&g_op_sum2);
        PMPI_Type_free(&g_dt_repro);
        PMPI_Type_free(&g_dt_sum2);
        g_initialized = 0;
    }
    return PMPI_Finalize();
}

int MPI_Allreduce(
    const void *sendbuf, void *recvbuf, int count, MPI_Datatype datatype, MPI_Op op, MPI_Comm comm) {
    if (!g_initialized) pmpi_setup_once();
    if (g_mode == PMPI_MODE_OFF || datatype != MPI_DOUBLE || op != MPI_SUM || count <= 0) {
        return PMPI_Allreduce(sendbuf, recvbuf, count, datatype, op, comm);
    }

    const double *src = (sendbuf == MPI_IN_PLACE) ? (const double *)recvbuf : (const double *)sendbuf;
    double *dst = (double *)recvbuf;
    g_allreduce_calls++;
    g_total_elements += (uint64_t)count;

    const int CHUNK = 1024;
    const int clen = count < CHUNK ? count : CHUNK;

    if (g_mode == PMPI_MODE_REPRO) {
        rgsafemath_repro_acc_t *s_acc =
            (rgsafemath_repro_acc_t *)malloc((size_t)clen * sizeof(rgsafemath_repro_acc_t));
        rgsafemath_repro_acc_t *r_acc =
            (rgsafemath_repro_acc_t *)malloc((size_t)clen * sizeof(rgsafemath_repro_acc_t));
        if (!s_acc || !r_acc) {
            free(s_acc);
            free(r_acc);
            return MPI_ERR_NO_MEM;
        }
        int rc = MPI_SUCCESS;
        for (int off = 0; off < count; off += clen) {
            int n = count - off;
            if (n > clen) n = clen;
            for (int i = 0; i < n; ++i) {
                s_acc[i] = rgsafemath_repro_acc_init();
                rgsafemath_repro_acc_add(&s_acc[i], src[off + i]);
            }
            rc = PMPI_Allreduce(s_acc, r_acc, n, g_dt_repro, g_op_repro, comm);
            if (rc != MPI_SUCCESS) break;
            for (int i = 0; i < n; ++i) {
                dst[off + i] = rgsafemath_repro_acc_finalize(&r_acc[i]);
            }
        }
        free(s_acc);
        free(r_acc);
        return rc;
    } else {
        rgsafemath_sum2_t *s_acc = (rgsafemath_sum2_t *)malloc((size_t)clen * sizeof(rgsafemath_sum2_t));
        rgsafemath_sum2_t *r_acc = (rgsafemath_sum2_t *)malloc((size_t)clen * sizeof(rgsafemath_sum2_t));
        if (!s_acc || !r_acc) {
            free(s_acc);
            free(r_acc);
            return MPI_ERR_NO_MEM;
        }
        int rc = MPI_SUCCESS;
        for (int off = 0; off < count; off += clen) {
            int n = count - off;
            if (n > clen) n = clen;
            for (int i = 0; i < n; ++i) {
                s_acc[i] = rgsafemath_sum2_init();
                rgsafemath_sum2_add(&s_acc[i], src[off + i]);
            }
            rc = PMPI_Allreduce(s_acc, r_acc, n, g_dt_sum2, g_op_sum2, comm);
            if (rc != MPI_SUCCESS) break;
            for (int i = 0; i < n; ++i) {
                dst[off + i] = rgsafemath_sum2_value(r_acc[i]);
            }
        }
        free(s_acc);
        free(r_acc);
        return rc;
    }
}

int MPI_Reduce(
    const void *sendbuf,
    void *recvbuf,
    int count,
    MPI_Datatype datatype,
    MPI_Op op,
    int root,
    MPI_Comm comm) {
    if (!g_initialized) pmpi_setup_once();
    if (g_mode == PMPI_MODE_OFF || datatype != MPI_DOUBLE || op != MPI_SUM || count <= 0) {
        return PMPI_Reduce(sendbuf, recvbuf, count, datatype, op, root, comm);
    }

    int rank = 0;
    PMPI_Comm_rank(comm, &rank);
    const double *src =
        (rank == root && sendbuf == MPI_IN_PLACE) ? (const double *)recvbuf : (const double *)sendbuf;
    double *dst = (double *)recvbuf;
    g_reduce_calls++;
    g_total_elements += (uint64_t)count;

    const int CHUNK = 1024;
    const int clen = count < CHUNK ? count : CHUNK;

    rgsafemath_repro_acc_t *s_acc =
        (rgsafemath_repro_acc_t *)malloc((size_t)clen * sizeof(rgsafemath_repro_acc_t));
    rgsafemath_repro_acc_t *r_acc = (rank == root)
        ? (rgsafemath_repro_acc_t *)malloc((size_t)clen * sizeof(rgsafemath_repro_acc_t))
        : NULL;
    if (!s_acc || (rank == root && !r_acc)) {
        free(s_acc);
        free(r_acc);
        return MPI_ERR_NO_MEM;
    }

    int rc = MPI_SUCCESS;
    for (int off = 0; off < count; off += clen) {
        int n = count - off;
        if (n > clen) n = clen;
        for (int i = 0; i < n; ++i) {
            s_acc[i] = rgsafemath_repro_acc_init();
            rgsafemath_repro_acc_add(&s_acc[i], src[off + i]);
        }
        rc = PMPI_Reduce(s_acc, r_acc, n, g_dt_repro, g_op_repro, root, comm);
        if (rc != MPI_SUCCESS) break;
        if (rank == root && dst) {
            for (int i = 0; i < n; ++i) {
                dst[off + i] = rgsafemath_repro_acc_finalize(&r_acc[i]);
            }
        }
    }

    free(s_acc);
    free(r_acc);
    return rc;
}
