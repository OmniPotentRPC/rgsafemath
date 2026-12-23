#include "mpi.h"

#include <pthread.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define SLOT_N 48
#define WORLD_MAX 4

static int world_size = 1;
static _Thread_local int world_rank = 0;

static size_t extent_of[SLOT_N];
static int type_used[SLOT_N];
static MPI_User_function *op_fn[SLOT_N];
static int op_used[SLOT_N];

static unsigned char *slot[WORLD_MAX];
static size_t slot_cap[WORLD_MAX];
static unsigned char *reduced;
static size_t reduced_cap;
static int reduce_rc;

static pthread_mutex_t alloc_mu = PTHREAD_MUTEX_INITIALIZER;
static pthread_mutex_t barrier_mu = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t barrier_cv = PTHREAD_COND_INITIALIZER;
static int barrier_waiting;
static int barrier_generation;

void rgsafemath_wasm_mpi_set_world(int size) { world_size = size; }

void rgsafemath_wasm_mpi_bind(int rank) { world_rank = rank; }

static size_t basic_extent(MPI_Datatype datatype) {
    if (datatype == MPI_UINT64_T || datatype == MPI_DOUBLE) {
        return 8;
    }
    if (datatype == MPI_INT) {
        return 4;
    }
    if (datatype == MPI_UNSIGNED_CHAR) {
        return 1;
    }
    if (datatype > 0 && datatype < SLOT_N && type_used[datatype]) {
        return extent_of[datatype];
    }
    return 0;
}

static void barrier(void) {
    if (world_size <= 1) {
        return;
    }
    pthread_mutex_lock(&barrier_mu);
    int generation = barrier_generation;
    barrier_waiting += 1;
    if (barrier_waiting == world_size) {
        barrier_waiting = 0;
        barrier_generation += 1;
        pthread_cond_broadcast(&barrier_cv);
    } else {
        while (generation == barrier_generation) {
            pthread_cond_wait(&barrier_cv, &barrier_mu);
        }
    }
    pthread_mutex_unlock(&barrier_mu);
}

static int ensure(unsigned char **buf, size_t *cap, size_t bytes) {
    if (*cap >= bytes) {
        return MPI_SUCCESS;
    }
    unsigned char *grown = (unsigned char *)realloc(*buf, bytes);
    if (grown == NULL) {
        return MPI_ERR_NO_MEM;
    }
    *buf = grown;
    *cap = bytes;
    return MPI_SUCCESS;
}

static int apply(MPI_Op op, void *invec, void *inoutvec, int count, MPI_Datatype datatype) {
    if (op == MPI_MIN) {
        if (datatype != MPI_INT) {
            return MPI_ERR_ARG;
        }
        const int *in = (const int *)invec;
        int *out = (int *)inoutvec;
        for (int i = 0; i < count; ++i) {
            if (in[i] < out[i]) {
                out[i] = in[i];
            }
        }
        return MPI_SUCCESS;
    }
    if (op <= 0 || op >= SLOT_N || !op_used[op] || op_fn[op] == NULL) {
        return MPI_ERR_ARG;
    }
    MPI_Datatype dt = datatype;
    int len = count;
    op_fn[op](invec, inoutvec, &len, &dt);
    return MPI_SUCCESS;
}

static int collective(
    const void *sendbuf,
    void *recvbuf,
    int count,
    MPI_Datatype datatype,
    MPI_Op op,
    int root,
    int allreduce) {
    if (count < 0 || sendbuf == NULL) {
        return MPI_ERR_ARG;
    }
    if ((allreduce || world_rank == root) && recvbuf == NULL) {
        return MPI_ERR_ARG;
    }
    size_t extent = basic_extent(datatype);
    if (extent == 0 || count > (int)(SIZE_MAX / extent)) {
        return MPI_ERR_ARG;
    }
    size_t bytes = (size_t)count * extent;
    if (world_size == 1) {
        if (recvbuf != NULL && bytes > 0) {
            memcpy(recvbuf, sendbuf, bytes);
        }
        return MPI_SUCCESS;
    }
    if (world_size > WORLD_MAX || world_rank < 0 || world_rank >= world_size) {
        return MPI_ERR_INTERN;
    }
    if (ensure(&slot[world_rank], &slot_cap[world_rank], bytes == 0 ? 1 : bytes) != MPI_SUCCESS) {
        return MPI_ERR_NO_MEM;
    }
    if (bytes > 0) {
        memcpy(slot[world_rank], sendbuf, bytes);
    }
    barrier();
    if (world_rank == 0) {
        reduce_rc = MPI_SUCCESS;
        if (ensure(&reduced, &reduced_cap, bytes == 0 ? 1 : bytes) != MPI_SUCCESS) {
            reduce_rc = MPI_ERR_NO_MEM;
        } else if (bytes > 0) {
            memcpy(reduced, slot[0], bytes);
            for (int rank = 1; rank < world_size && reduce_rc == MPI_SUCCESS; ++rank) {
                reduce_rc = apply(op, slot[rank], reduced, count, datatype);
            }
        }
    }
    barrier();
    int rc = reduce_rc;
    if (rc == MPI_SUCCESS && (allreduce || world_rank == root) && bytes > 0) {
        memcpy(recvbuf, reduced, bytes);
    }
    barrier();
    return rc;
}

int MPI_Type_contiguous(int count, MPI_Datatype oldtype, MPI_Datatype *newtype) {
    if (newtype == NULL || count < 0) {
        return MPI_ERR_ARG;
    }
    size_t old = basic_extent(oldtype);
    if (old == 0) {
        return MPI_ERR_ARG;
    }
    pthread_mutex_lock(&alloc_mu);
    int id = -1;
    for (int i = 16; i < SLOT_N; ++i) {
        if (!type_used[i]) {
            id = i;
            break;
        }
    }
    if (id >= 0) {
        type_used[id] = 1;
        extent_of[id] = old * (size_t)count;
        *newtype = id;
    }
    pthread_mutex_unlock(&alloc_mu);
    return id < 0 ? MPI_ERR_INTERN : MPI_SUCCESS;
}

int MPI_Type_commit(MPI_Datatype *datatype) {
    if (datatype == NULL) {
        return MPI_ERR_ARG;
    }
    return basic_extent(*datatype) == 0 ? MPI_ERR_ARG : MPI_SUCCESS;
}

int MPI_Type_free(MPI_Datatype *datatype) {
    if (datatype == NULL) {
        return MPI_ERR_ARG;
    }
    pthread_mutex_lock(&alloc_mu);
    if (*datatype >= 16 && *datatype < SLOT_N) {
        type_used[*datatype] = 0;
        extent_of[*datatype] = 0;
    }
    pthread_mutex_unlock(&alloc_mu);
    *datatype = 0;
    return MPI_SUCCESS;
}

int MPI_Op_create(MPI_User_function *function, int commute, MPI_Op *op) {
    (void)commute;
    if (function == NULL || op == NULL) {
        return MPI_ERR_ARG;
    }
    pthread_mutex_lock(&alloc_mu);
    for (int i = 16; i < SLOT_N; ++i) {
        if (!op_used[i]) {
            op_used[i] = 1;
            op_fn[i] = function;
            *op = i;
            pthread_mutex_unlock(&alloc_mu);
            return MPI_SUCCESS;
        }
    }
    pthread_mutex_unlock(&alloc_mu);
    return MPI_ERR_INTERN;
}

int MPI_Op_free(MPI_Op *op) {
    if (op == NULL) {
        return MPI_ERR_ARG;
    }
    pthread_mutex_lock(&alloc_mu);
    if (*op >= 16 && *op < SLOT_N) {
        op_used[*op] = 0;
        op_fn[*op] = NULL;
    }
    pthread_mutex_unlock(&alloc_mu);
    *op = 0;
    return MPI_SUCCESS;
}

int MPI_Allreduce(
    const void *sendbuf,
    void *recvbuf,
    int count,
    MPI_Datatype datatype,
    MPI_Op op,
    MPI_Comm comm) {
    (void)comm;
    return collective(sendbuf, recvbuf, count, datatype, op, 0, 1);
}

int MPI_Reduce(
    const void *sendbuf,
    void *recvbuf,
    int count,
    MPI_Datatype datatype,
    MPI_Op op,
    int root,
    MPI_Comm comm) {
    (void)comm;
    return collective(sendbuf, recvbuf, count, datatype, op, root, 0);
}

int MPI_Comm_rank(MPI_Comm comm, int *rank) {
    (void)comm;
    if (rank == NULL) {
        return MPI_ERR_ARG;
    }
    *rank = world_rank;
    return MPI_SUCCESS;
}
