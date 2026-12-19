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
#include <stdatomic.h>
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
static int g_ops_live = 0;
static pmpi_mode_t g_mode = PMPI_MODE_REPRO;
static int g_print_stats = 0;
static _Atomic uint64_t g_allreduce_calls = 0;
static _Atomic uint64_t g_reduce_calls = 0;
static _Atomic uint64_t g_total_elements = 0;

static void pmpi_repro_op(void *invec, void *inoutvec, int *len, MPI_Datatype *dt) {
    (void)dt;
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

static void pmpi_sum2_op(void *invec, void *inoutvec, int *len, MPI_Datatype *dt) {
    (void)dt;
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

static void pmpi_free_ops(void) {
    if (!g_ops_live) {
        return;
    }
    PMPI_Op_free(&g_op_repro);
    PMPI_Op_free(&g_op_sum2);
    PMPI_Type_free(&g_dt_repro);
    PMPI_Type_free(&g_dt_sum2);
    g_ops_live = 0;
}

static int pmpi_create_ops(void) {
    int rc;
    if (sizeof(rgsafemath_repro_acc_t) % sizeof(uint64_t) != 0 ||
        sizeof(rgsafemath_sum2_t) != 2 * sizeof(double)) {
        return MPI_ERR_INTERN;
    }
    rc = PMPI_Type_contiguous(
        (int)(sizeof(rgsafemath_repro_acc_t) / sizeof(uint64_t)),
        MPI_UINT64_T, &g_dt_repro);
    if (rc != MPI_SUCCESS) {
        return rc;
    }
    rc = PMPI_Type_commit(&g_dt_repro);
    if (rc != MPI_SUCCESS) {
        PMPI_Type_free(&g_dt_repro);
        return rc;
    }
    rc = PMPI_Type_contiguous(2, MPI_DOUBLE, &g_dt_sum2);
    if (rc != MPI_SUCCESS) {
        PMPI_Type_free(&g_dt_repro);
        return rc;
    }
    rc = PMPI_Type_commit(&g_dt_sum2);
    if (rc != MPI_SUCCESS) {
        PMPI_Type_free(&g_dt_sum2);
        PMPI_Type_free(&g_dt_repro);
        return rc;
    }
    rc = PMPI_Op_create(pmpi_repro_op, 1, &g_op_repro);
    if (rc != MPI_SUCCESS) {
        PMPI_Type_free(&g_dt_sum2);
        PMPI_Type_free(&g_dt_repro);
        return rc;
    }
    rc = PMPI_Op_create(pmpi_sum2_op, 1, &g_op_sum2);
    if (rc != MPI_SUCCESS) {
        PMPI_Op_free(&g_op_repro);
        PMPI_Type_free(&g_dt_sum2);
        PMPI_Type_free(&g_dt_repro);
        return rc;
    }
    g_ops_live = 1;
    return MPI_SUCCESS;
}

static void pmpi_setup_once(int agree_on_world) {
    if (g_initialized) {
        return;
    }
    const char *env_mode = getenv("RGSAFEMATH_PMPI_MODE");
    if (env_mode) {
        if (strcmp(env_mode, "off") == 0) g_mode = PMPI_MODE_OFF;
        else if (strcmp(env_mode, "sum2") == 0) g_mode = PMPI_MODE_SUM2;
        else g_mode = PMPI_MODE_REPRO;
    }
    const char *env_stats = getenv("RGSAFEMATH_PMPI_STATS");
    if (env_stats && strcmp(env_stats, "1") == 0) g_print_stats = 1;

    int local_ok = 1;
    if (g_mode != PMPI_MODE_OFF) {
        local_ok = (pmpi_create_ops() == MPI_SUCCESS);
    }
    int all_ok = local_ok;
    if (agree_on_world) {
        int agreed = 0;
        int arc = PMPI_Allreduce(&local_ok, &agreed, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
        if (arc != MPI_SUCCESS) {
            all_ok = 0;
        } else {
            all_ok = agreed;
        }
    }
    if (!all_ok) {
        pmpi_free_ops();
        g_mode = PMPI_MODE_OFF;
    }
    g_initialized = 1;
}

int MPI_Init(int *argc, char ***argv) {
    int rc = PMPI_Init(argc, argv);
    if (rc == MPI_SUCCESS) pmpi_setup_once(1);
    return rc;
}

int MPI_Init_thread(int *argc, char ***argv, int required, int *provided) {
    int rc = PMPI_Init_thread(argc, argv, required, provided);
    if (rc == MPI_SUCCESS) pmpi_setup_once(1);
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
                    (unsigned long long)atomic_load_explicit(&g_allreduce_calls, memory_order_relaxed),
                    (unsigned long long)atomic_load_explicit(&g_reduce_calls, memory_order_relaxed),
                    (unsigned long long)atomic_load_explicit(&g_total_elements, memory_order_relaxed));
            }
        }
        pmpi_free_ops();
        g_initialized = 0;
    }
    return PMPI_Finalize();
}

int MPI_Allreduce(
    const void *sendbuf, void *recvbuf, int count, MPI_Datatype datatype, MPI_Op op, MPI_Comm comm) {
    if (!g_initialized) pmpi_setup_once(0);
    if (g_mode == PMPI_MODE_OFF || datatype != MPI_DOUBLE || op != MPI_SUM || count <= 0) {
        return PMPI_Allreduce(sendbuf, recvbuf, count, datatype, op, comm);
    }

    const double *src = (sendbuf == MPI_IN_PLACE) ? (const double *)recvbuf : (const double *)sendbuf;
    double *dst = (double *)recvbuf;
    atomic_fetch_add_explicit(&g_allreduce_calls, 1, memory_order_relaxed);
    atomic_fetch_add_explicit(&g_total_elements, (uint64_t)count, memory_order_relaxed);

    const int CHUNK = 1024;
    const int clen = count < CHUNK ? count : CHUNK;

    if (g_mode == PMPI_MODE_REPRO) {
        rgsafemath_repro_acc_t *s_acc =
            (rgsafemath_repro_acc_t *)malloc((size_t)clen * sizeof(rgsafemath_repro_acc_t));
        rgsafemath_repro_acc_t *r_acc =
            (rgsafemath_repro_acc_t *)malloc((size_t)clen * sizeof(rgsafemath_repro_acc_t));
        int local_ok = (src != NULL && dst != NULL && s_acc != NULL && r_acc != NULL);
        if (!local_ok) {
            free(s_acc);
            free(r_acc);
            s_acc = NULL;
            r_acc = NULL;
        }
        int all_ok = 0;
        int arc = PMPI_Allreduce(&local_ok, &all_ok, 1, MPI_INT, MPI_MIN, comm);
        if (arc != MPI_SUCCESS) {
            free(s_acc);
            free(r_acc);
            return arc;
        }
        if (!all_ok) {
            free(s_acc);
            free(r_acc);
            if (!src || !dst) {
                return MPI_ERR_ARG;
            }
            return MPI_ERR_NO_MEM;
        }
        int rc = MPI_SUCCESS;
        for (int off = 0; off < count; ) {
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
            off += n;
        }
        free(s_acc);
        free(r_acc);
        return rc;
    } else {
        rgsafemath_sum2_t *s_acc = (rgsafemath_sum2_t *)malloc((size_t)clen * sizeof(rgsafemath_sum2_t));
        rgsafemath_sum2_t *r_acc = (rgsafemath_sum2_t *)malloc((size_t)clen * sizeof(rgsafemath_sum2_t));
        int local_ok = (src != NULL && dst != NULL && s_acc != NULL && r_acc != NULL);
        if (!local_ok) {
            free(s_acc);
            free(r_acc);
            s_acc = NULL;
            r_acc = NULL;
        }
        int all_ok = 0;
        int arc = PMPI_Allreduce(&local_ok, &all_ok, 1, MPI_INT, MPI_MIN, comm);
        if (arc != MPI_SUCCESS) {
            free(s_acc);
            free(r_acc);
            return arc;
        }
        if (!all_ok) {
            free(s_acc);
            free(r_acc);
            if (!src || !dst) {
                return MPI_ERR_ARG;
            }
            return MPI_ERR_NO_MEM;
        }
        int rc = MPI_SUCCESS;
        for (int off = 0; off < count; ) {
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
            off += n;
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
    if (!g_initialized) pmpi_setup_once(0);
    if (g_mode == PMPI_MODE_OFF || datatype != MPI_DOUBLE || op != MPI_SUM || count <= 0) {
        return PMPI_Reduce(sendbuf, recvbuf, count, datatype, op, root, comm);
    }

    int rank = 0;
    const int rank_rc = PMPI_Comm_rank(comm, &rank);
    const int bad_inplace =
        (rank_rc == MPI_SUCCESS && rank != root && sendbuf == MPI_IN_PLACE);
    const double *src =
        (rank_rc == MPI_SUCCESS && rank == root && sendbuf == MPI_IN_PLACE)
            ? (const double *)recvbuf : (const double *)sendbuf;
    double *dst = (double *)recvbuf;
    atomic_fetch_add_explicit(&g_reduce_calls, 1, memory_order_relaxed);
    atomic_fetch_add_explicit(&g_total_elements, (uint64_t)count, memory_order_relaxed);

    const int CHUNK = 1024;
    const int clen = count < CHUNK ? count : CHUNK;

    if (g_mode == PMPI_MODE_SUM2) {
        rgsafemath_sum2_t *s_acc = (rgsafemath_sum2_t *)malloc((size_t)clen * sizeof(rgsafemath_sum2_t));
        rgsafemath_sum2_t *r_acc = (rank == root)
            ? (rgsafemath_sum2_t *)malloc((size_t)clen * sizeof(rgsafemath_sum2_t))
            : NULL;
        int local_ok = (rank_rc == MPI_SUCCESS && !bad_inplace &&
            src != NULL && s_acc != NULL &&
            (rank != root || (r_acc != NULL && dst != NULL)));
        if (!local_ok) {
            free(s_acc);
            free(r_acc);
            s_acc = NULL;
            r_acc = NULL;
        }
        int all_ok = 0;
        int arc = PMPI_Allreduce(&local_ok, &all_ok, 1, MPI_INT, MPI_MIN, comm);
        if (arc != MPI_SUCCESS) {
            free(s_acc);
            free(r_acc);
            return arc;
        }
        if (!all_ok) {
            free(s_acc);
            free(r_acc);
            if (rank_rc != MPI_SUCCESS) {
                return rank_rc;
            }
            if (bad_inplace || !src || (rank == root && !dst)) {
                return MPI_ERR_ARG;
            }
            return MPI_ERR_NO_MEM;
        }
        int rc = MPI_SUCCESS;
        for (int off = 0; off < count; ) {
            int n = count - off;
            if (n > clen) n = clen;
            for (int i = 0; i < n; ++i) {
                s_acc[i] = rgsafemath_sum2_init();
                rgsafemath_sum2_add(&s_acc[i], src[off + i]);
            }
            rc = PMPI_Reduce(s_acc, r_acc, n, g_dt_sum2, g_op_sum2, root, comm);
            if (rc != MPI_SUCCESS) break;
            if (rank == root && dst) {
                for (int i = 0; i < n; ++i) {
                    dst[off + i] = rgsafemath_sum2_value(r_acc[i]);
                }
            }
            off += n;
        }
        free(s_acc);
        free(r_acc);
        return rc;
    }

    rgsafemath_repro_acc_t *s_acc =
        (rgsafemath_repro_acc_t *)malloc((size_t)clen * sizeof(rgsafemath_repro_acc_t));
    rgsafemath_repro_acc_t *r_acc = (rank == root)
        ? (rgsafemath_repro_acc_t *)malloc((size_t)clen * sizeof(rgsafemath_repro_acc_t))
        : NULL;
        int local_ok = (rank_rc == MPI_SUCCESS && !bad_inplace &&
            src != NULL && s_acc != NULL &&
            (rank != root || (r_acc != NULL && dst != NULL)));
        if (!local_ok) {
            free(s_acc);
            free(r_acc);
            s_acc = NULL;
            r_acc = NULL;
        }
        int all_ok = 0;
        int arc = PMPI_Allreduce(&local_ok, &all_ok, 1, MPI_INT, MPI_MIN, comm);
        if (arc != MPI_SUCCESS) {
            free(s_acc);
            free(r_acc);
            return arc;
        }
        if (!all_ok) {
            free(s_acc);
            free(r_acc);
            if (rank_rc != MPI_SUCCESS) {
                return rank_rc;
            }
            if (bad_inplace || !src || (rank == root && !dst)) {
                return MPI_ERR_ARG;
            }
            return MPI_ERR_NO_MEM;
        }
        int rc = MPI_SUCCESS;
        for (int off = 0; off < count; ) {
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
            off += n;
        }
    free(s_acc);
    free(r_acc);
    return rc;
}
