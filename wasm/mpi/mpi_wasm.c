/* MIT License -- Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>
 *
 * Pthread MPI subset. Rank 0's bytes are the accumulator.
 * Each later rank is merged in rank order, so the tree does not depend on
 * which thread reaches the barrier first.
 */
#include "mpi.h"

#include <pthread.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define TYPE_BASE 16
#define OP_BASE 16
#define MAX_SLOTS 32
#define MAX_RANKS 64

typedef struct rgsafemath_wasm_comm {
    int size;
} rgsafemath_wasm_comm;

static rgsafemath_wasm_comm g_world = {1};
MPI_Comm MPI_COMM_WORLD = &g_world;

typedef struct {
    int used;
    int committed;
    size_t extent;
} type_slot;

typedef struct {
    int used;
    int commute;
    MPI_User_function *fn;
} op_slot;

static type_slot g_types[MAX_SLOTS];
static op_slot g_ops[MAX_SLOTS];

static pthread_mutex_t g_mu = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t g_cv = PTHREAD_COND_INITIALIZER;
static pthread_mutex_t g_meta = PTHREAD_MUTEX_INITIALIZER;
static int g_booted = 0;
static int g_mutex_live = 0;

static _Thread_local int tls_rank = 0;
static _Thread_local int tls_bound = 0;

static int g_phase_in = 0;
static int g_phase_out = 0;
static int g_ready = 0;
static int g_count = 0;
static size_t g_bytes = 0;
static MPI_Datatype g_datatype = MPI_DATATYPE_NULL;
static MPI_Op g_op = MPI_OP_NULL;
static int g_root = 0;
static int g_all = 1;
static int g_is_min = 0;
static MPI_User_function *g_user_fn = NULL;
static unsigned char *g_inbox = NULL;
static unsigned char *g_reduced = NULL;
static int g_failed = MPI_SUCCESS;

static size_t predefined_extent(MPI_Datatype dt) {
    switch (dt) {
    case MPI_UINT64_T:
        return sizeof(uint64_t);
    case MPI_DOUBLE:
        return sizeof(double);
    case MPI_INT:
        return sizeof(int);
    case MPI_UNSIGNED_CHAR:
        return 1;
    default:
        return 0;
    }
}

static size_t datatype_extent(MPI_Datatype dt) {
    size_t ext = predefined_extent(dt);
    if (ext != 0) {
        return ext;
    }
    if (dt < TYPE_BASE || dt >= TYPE_BASE + MAX_SLOTS) {
        return 0;
    }
    type_slot *slot = &g_types[dt - TYPE_BASE];
    if (!slot->used) {
        return 0;
    }
    return slot->extent;
}

void rgsafemath_wasm_mpi_boot(int size) {
    if (size < 1 || size > MAX_RANKS) {
        size = 1;
    }
    g_world.size = size;
    g_booted = 1;
    if (size > 1 && !g_mutex_live) {
        g_mutex_live = 1;
    }
}

void rgsafemath_wasm_mpi_bind(int rank) {
    tls_rank = rank;
    tls_bound = 1;
}

static int current_rank(void) {
    if (tls_bound) {
        return tls_rank;
    }
    return 0;
}

static void ensure_world(void) {
    if (!g_booted) {
        g_world.size = 1;
        g_booted = 1;
    }
}

int MPI_Comm_rank(MPI_Comm comm, int *rank) {
    if (!rank || comm != MPI_COMM_WORLD) {
        return MPI_ERR_ARG;
    }
    ensure_world();
    *rank = current_rank();
    return MPI_SUCCESS;
}

int MPI_Comm_size(MPI_Comm comm, int *size) {
    if (!size || comm != MPI_COMM_WORLD) {
        return MPI_ERR_ARG;
    }
    ensure_world();
    *size = g_world.size;
    return MPI_SUCCESS;
}

int MPI_Type_contiguous(int count, MPI_Datatype oldtype, MPI_Datatype *newtype) {
    size_t old;
    int i;
    int rc = MPI_ERR_INTERN;
    if (!newtype || count <= 0) {
        return MPI_ERR_ARG;
    }
    pthread_mutex_lock(&g_meta);
    old = datatype_extent(oldtype);
    if (old == 0 || (size_t)count > (SIZE_MAX / old)) {
        rc = MPI_ERR_TYPE;
    } else {
        for (i = 0; i < MAX_SLOTS; ++i) {
            if (!g_types[i].used) {
                g_types[i].used = 1;
                g_types[i].committed = 0;
                g_types[i].extent = old * (size_t)count;
                *newtype = TYPE_BASE + i;
                rc = MPI_SUCCESS;
                break;
            }
        }
    }
    pthread_mutex_unlock(&g_meta);
    return rc;
}

int MPI_Type_commit(MPI_Datatype *datatype) {
    int id;
    int rc;
    if (!datatype) {
        return MPI_ERR_ARG;
    }
    if (predefined_extent(*datatype) != 0) {
        return MPI_SUCCESS;
    }
    pthread_mutex_lock(&g_meta);
    id = *datatype - TYPE_BASE;
    if (id < 0 || id >= MAX_SLOTS || !g_types[id].used) {
        rc = MPI_ERR_TYPE;
    } else {
        g_types[id].committed = 1;
        rc = MPI_SUCCESS;
    }
    pthread_mutex_unlock(&g_meta);
    return rc;
}

int MPI_Type_free(MPI_Datatype *datatype) {
    int id;
    int rc;
    if (!datatype) {
        return MPI_ERR_ARG;
    }
    if (predefined_extent(*datatype) != 0) {
        *datatype = MPI_DATATYPE_NULL;
        return MPI_SUCCESS;
    }
    pthread_mutex_lock(&g_meta);
    id = *datatype - TYPE_BASE;
    if (id < 0 || id >= MAX_SLOTS || !g_types[id].used) {
        rc = MPI_ERR_TYPE;
    } else {
        g_types[id].used = 0;
        g_types[id].committed = 0;
        g_types[id].extent = 0;
        *datatype = MPI_DATATYPE_NULL;
        rc = MPI_SUCCESS;
    }
    pthread_mutex_unlock(&g_meta);
    return rc;
}

int MPI_Op_create(MPI_User_function *user_fn, int commute, MPI_Op *op) {
    int i;
    int rc = MPI_ERR_INTERN;
    if (!user_fn || !op) {
        return MPI_ERR_ARG;
    }
    pthread_mutex_lock(&g_meta);
    for (i = 0; i < MAX_SLOTS; ++i) {
        if (!g_ops[i].used) {
            g_ops[i].used = 1;
            g_ops[i].commute = commute;
            g_ops[i].fn = user_fn;
            *op = OP_BASE + i;
            rc = MPI_SUCCESS;
            break;
        }
    }
    pthread_mutex_unlock(&g_meta);
    return rc;
}

int MPI_Op_free(MPI_Op *op) {
    int id;
    int rc;
    if (!op) {
        return MPI_ERR_ARG;
    }
    if (*op == MPI_MIN || *op == MPI_OP_NULL) {
        *op = MPI_OP_NULL;
        return MPI_SUCCESS;
    }
    pthread_mutex_lock(&g_meta);
    id = *op - OP_BASE;
    if (id < 0 || id >= MAX_SLOTS || !g_ops[id].used) {
        rc = MPI_ERR_ARG;
    } else {
        g_ops[id].used = 0;
        g_ops[id].fn = NULL;
        *op = MPI_OP_NULL;
        rc = MPI_SUCCESS;
    }
    pthread_mutex_unlock(&g_meta);
    return rc;
}

static int apply_op(const unsigned char *in, unsigned char *inout, int count, MPI_Datatype datatype) {
    if (g_is_min) {
        const int *src = (const int *)in;
        int *dst = (int *)inout;
        int i;
        for (i = 0; i < count; ++i) {
            if (src[i] < dst[i]) {
                dst[i] = src[i];
            }
        }
        return MPI_SUCCESS;
    }
    if (g_user_fn) {
        int len = count;
        MPI_Datatype dt = datatype;
        g_user_fn((void *)in, inout, &len, &dt);
        return MPI_SUCCESS;
    }
    return MPI_ERR_ARG;
}

static int reduce_inbox(int size) {
    int rank;
    int rc;
    memcpy(g_reduced, g_inbox, g_bytes);
    for (rank = 1; rank < size; ++rank) {
        rc = apply_op(g_inbox + (size_t)rank * g_bytes, g_reduced, g_count, g_datatype);
        if (rc != MPI_SUCCESS) {
            return rc;
        }
    }
    return MPI_SUCCESS;
}

static int collective(
    const void *sendbuf,
    void *recvbuf,
    int count,
    MPI_Datatype datatype,
    MPI_Op op,
    int root,
    int all,
    MPI_Comm comm) {
    size_t extent;
    size_t bytes;
    int size;
    int rank;
    int rc = MPI_SUCCESS;

    if (comm != MPI_COMM_WORLD || count < 0) {
        return MPI_ERR_ARG;
    }
    ensure_world();
    size = g_world.size;
    rank = current_rank();
    if (rank < 0 || rank >= size) {
        return MPI_ERR_ARG;
    }
    if (!all && (root < 0 || root >= size)) {
        return MPI_ERR_ARG;
    }
    if (count == 0) {
        return MPI_SUCCESS;
    }
    if (!sendbuf || (all && !recvbuf) || (!all && rank == root && !recvbuf)) {
        return MPI_ERR_BUFFER;
    }
    pthread_mutex_lock(&g_meta);
    extent = datatype_extent(datatype);
    pthread_mutex_unlock(&g_meta);
    if (extent == 0 || (size_t)count > SIZE_MAX / extent) {
        return MPI_ERR_TYPE;
    }
    bytes = extent * (size_t)count;
    if (size == 1) {
        if (all || root == 0) {
            if (recvbuf != sendbuf) {
                memcpy(recvbuf, sendbuf, bytes);
            }
        }
        return MPI_SUCCESS;
    }

    pthread_mutex_lock(&g_mu);
    while (g_ready) {
        pthread_cond_wait(&g_cv, &g_mu);
    }
    if (g_phase_in == 0) {
        size_t inbox_bytes;
        if ((size_t)size > SIZE_MAX / bytes) {
            g_failed = MPI_ERR_NO_MEM;
        } else {
            inbox_bytes = (size_t)size * bytes;
            g_inbox = (unsigned char *)malloc(inbox_bytes);
            g_reduced = (unsigned char *)malloc(bytes);
            if (!g_inbox || !g_reduced) {
                free(g_inbox);
                free(g_reduced);
                g_inbox = NULL;
                g_reduced = NULL;
                g_failed = MPI_ERR_NO_MEM;
            } else {
                g_failed = MPI_SUCCESS;
                g_count = count;
                g_bytes = bytes;
                g_datatype = datatype;
                g_op = op;
                g_root = root;
                g_all = all;
                g_is_min = (op == MPI_MIN && datatype == MPI_INT);
                g_user_fn = NULL;
                if (!g_is_min && op >= OP_BASE && op < OP_BASE + MAX_SLOTS) {
                    pthread_mutex_lock(&g_meta);
                    if (g_ops[op - OP_BASE].used) {
                        g_user_fn = g_ops[op - OP_BASE].fn;
                    }
                    pthread_mutex_unlock(&g_meta);
                }
            }
        }
    }
    if (g_failed == MPI_SUCCESS) {
        memcpy(g_inbox + (size_t)rank * g_bytes, sendbuf, g_bytes);
    }
    g_phase_in += 1;
    if (g_phase_in == size) {
        if (g_failed == MPI_SUCCESS) {
            g_failed = reduce_inbox(size);
        }
        g_ready = 1;
        pthread_cond_broadcast(&g_cv);
    } else {
        while (!g_ready) {
            pthread_cond_wait(&g_cv, &g_mu);
        }
    }
    rc = g_failed;
    if (rc == MPI_SUCCESS && (g_all || rank == g_root)) {
        memcpy(recvbuf, g_reduced, g_bytes);
    }
    g_phase_out += 1;
    if (g_phase_out == size) {
        free(g_inbox);
        free(g_reduced);
        g_inbox = NULL;
        g_reduced = NULL;
        g_phase_in = 0;
        g_phase_out = 0;
        g_ready = 0;
        g_failed = MPI_SUCCESS;
        pthread_cond_broadcast(&g_cv);
    } else {
        while (g_ready) {
            pthread_cond_wait(&g_cv, &g_mu);
        }
    }
    pthread_mutex_unlock(&g_mu);
    return rc;
}

int MPI_Allreduce(
    const void *sendbuf,
    void *recvbuf,
    int count,
    MPI_Datatype datatype,
    MPI_Op op,
    MPI_Comm comm) {
    return collective(sendbuf, recvbuf, count, datatype, op, 0, 1, comm);
}

int MPI_Reduce(
    const void *sendbuf,
    void *recvbuf,
    int count,
    MPI_Datatype datatype,
    MPI_Op op,
    int root,
    MPI_Comm comm) {
    return collective(sendbuf, recvbuf, count, datatype, op, root, 0, comm);
}
