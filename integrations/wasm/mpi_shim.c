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
    if (datatype == MPI_UINT64_T || datatype == MPI_INT64_T || datatype == MPI_DOUBLE) {
        return 8;
    }
    if (datatype == MPI_INT) {
        return 4;
    }
    if (datatype == MPI_UNSIGNED_CHAR || datatype == MPI_BYTE) {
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
    if (op == MPI_SUM) {
        if (datatype == MPI_INT64_T) {
            const int64_t *in = (const int64_t *)invec;
            int64_t *out = (int64_t *)inoutvec;
            for (int i = 0; i < count; ++i) {
                out[i] += in[i];
            }
            return MPI_SUCCESS;
        }
        if (datatype == MPI_UINT64_T) {
            const uint64_t *in = (const uint64_t *)invec;
            uint64_t *out = (uint64_t *)inoutvec;
            for (int i = 0; i < count; ++i) {
                out[i] += in[i];
            }
            return MPI_SUCCESS;
        }
        if (datatype == MPI_DOUBLE) {
            const double *in = (const double *)invec;
            double *out = (double *)inoutvec;
            for (int i = 0; i < count; ++i) {
                out[i] += in[i];
            }
            return MPI_SUCCESS;
        }
        if (datatype == MPI_INT) {
            const int *in = (const int *)invec;
            int *out = (int *)inoutvec;
            for (int i = 0; i < count; ++i) {
                out[i] += in[i];
            }
            return MPI_SUCCESS;
        }
        return MPI_ERR_ARG;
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
    if (count < 0) {
        return MPI_ERR_ARG;
    }
    if (!allreduce && (root < 0 || root >= world_size)) {
        return MPI_ERR_ROOT;
    }
    if (count == 0) {
        return MPI_SUCCESS;
    }
    const void *src = sendbuf;
    if (src == MPI_IN_PLACE) {
        if (!allreduce && world_rank != root) {
            return MPI_ERR_ARG;
        }
        src = recvbuf;
    }
    if (src == NULL) {
        return MPI_ERR_ARG;
    }
    if ((allreduce || world_rank == root) && recvbuf == NULL) {
        return MPI_ERR_ARG;
    }
    size_t extent = basic_extent(datatype);
    if (extent == 0 || (size_t)count > SIZE_MAX / extent) {
        return MPI_ERR_ARG;
    }
    size_t bytes = (size_t)count * extent;
    if (world_size == 1) {
        if ((allreduce || root == 0) && recvbuf != NULL && recvbuf != src && bytes > 0) {
            memcpy(recvbuf, src, bytes);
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
        memcpy(slot[world_rank], src, bytes);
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

int MPI_Comm_size(MPI_Comm comm, int *size) {
    (void)comm;
    if (size == NULL) {
        return MPI_ERR_ARG;
    }
    *size = world_size;
    return MPI_SUCCESS;
}

int MPI_Comm_test_inter(MPI_Comm comm, int *flag) {
    (void)comm;
    if (flag == NULL) {
        return MPI_ERR_ARG;
    }
    *flag = 0;
    return MPI_SUCCESS;
}

int MPI_Comm_call_errhandler(MPI_Comm comm, int errorcode) {
    (void)comm;
    (void)errorcode;
    return MPI_SUCCESS;
}

int MPI_Type_size(MPI_Datatype datatype, int *size) {
    if (size == NULL) {
        return MPI_ERR_ARG;
    }
    size_t ext = basic_extent(datatype);
    if (ext == 0) {
        return MPI_ERR_ARG;
    }
    *size = (int)ext;
    return MPI_SUCCESS;
}

int MPI_Alltoall(
    const void *sendbuf,
    int sendcount,
    MPI_Datatype sendtype,
    void *recvbuf,
    int recvcount,
    MPI_Datatype recvtype,
    MPI_Comm comm) {
    (void)comm;
    if (sendcount < 0 || recvcount < 0) {
        return MPI_ERR_ARG;
    }
    if (sendcount == 0 && recvcount == 0) {
        return MPI_SUCCESS;
    }
    if (sendbuf == NULL || recvbuf == NULL) {
        return MPI_ERR_ARG;
    }
    size_t send_ext = basic_extent(sendtype);
    size_t recv_ext = basic_extent(recvtype);
    if (send_ext == 0 || recv_ext == 0 || (size_t)sendcount > SIZE_MAX / send_ext ||
        (size_t)recvcount > SIZE_MAX / recv_ext) {
        return MPI_ERR_ARG;
    }
    size_t chunk = (size_t)sendcount * send_ext;
    if (chunk != (size_t)recvcount * recv_ext) {
        return MPI_ERR_ARG;
    }
    if (world_size == 1) {
        if (recvbuf != sendbuf) {
            memcpy(recvbuf, sendbuf, chunk);
        }
        return MPI_SUCCESS;
    }
    if (world_size > WORLD_MAX || world_rank < 0 || world_rank >= world_size) {
        return MPI_ERR_INTERN;
    }
    if ((size_t)world_size > SIZE_MAX / chunk) {
        return MPI_ERR_NO_MEM;
    }
    size_t total = (size_t)world_size * chunk;
    if (ensure(&slot[world_rank], &slot_cap[world_rank], total) != MPI_SUCCESS) {
        return MPI_ERR_NO_MEM;
    }
    memcpy(slot[world_rank], sendbuf, total);
    barrier();
    for (int src = 0; src < world_size; ++src) {
        memcpy(
            (unsigned char *)recvbuf + (size_t)src * chunk,
            slot[src] + (size_t)world_rank * chunk,
            chunk);
    }
    barrier();
    return MPI_SUCCESS;
}

static int gather_collective(
    const void *sendbuf,
    int sendcount,
    MPI_Datatype sendtype,
    void *recvbuf,
    int recvcount,
    MPI_Datatype recvtype,
    int root,
    int allgather) {
    if (sendcount < 0 || recvcount < 0) {
        return MPI_ERR_ARG;
    }
    if (!allgather && (root < 0 || root >= world_size)) {
        return MPI_ERR_ROOT;
    }
    const void *src;
    size_t bytes;
    if (sendbuf == MPI_IN_PLACE) {
        if (!allgather && world_rank != root) {
            return MPI_ERR_ARG;
        }
        if (recvcount == 0) {
            return MPI_SUCCESS;
        }
        if (recvbuf == NULL) {
            return MPI_ERR_ARG;
        }
        size_t recv_ext = basic_extent(recvtype);
        if (recv_ext == 0 || (size_t)recvcount > SIZE_MAX / recv_ext) {
            return MPI_ERR_ARG;
        }
        bytes = (size_t)recvcount * recv_ext;
        src = (const unsigned char *)recvbuf + (size_t)world_rank * bytes;
    } else {
        if (sendcount == 0) {
            return MPI_SUCCESS;
        }
        if (sendbuf == NULL || ((allgather || world_rank == root) && recvbuf == NULL)) {
            return MPI_ERR_ARG;
        }
        size_t send_ext = basic_extent(sendtype);
        if (send_ext == 0 || (size_t)sendcount > SIZE_MAX / send_ext) {
            return MPI_ERR_ARG;
        }
        bytes = (size_t)sendcount * send_ext;
        if (allgather || world_rank == root) {
            size_t recv_ext = basic_extent(recvtype);
            if (recv_ext == 0 || (size_t)recvcount > SIZE_MAX / recv_ext ||
                bytes != (size_t)recvcount * recv_ext) {
                return MPI_ERR_ARG;
            }
        }
        src = sendbuf;
    }
    if (world_size == 1) {
        if ((allgather || root == 0) && recvbuf != src) {
            memcpy(recvbuf, src, bytes);
        }
        return MPI_SUCCESS;
    }
    if (world_size > WORLD_MAX || world_rank < 0 || world_rank >= world_size) {
        return MPI_ERR_INTERN;
    }
    if (ensure(&slot[world_rank], &slot_cap[world_rank], bytes) != MPI_SUCCESS) {
        return MPI_ERR_NO_MEM;
    }
    memcpy(slot[world_rank], src, bytes);
    barrier();
    if (allgather || world_rank == root) {
        for (int rank = 0; rank < world_size; ++rank) {
            memcpy((unsigned char *)recvbuf + (size_t)rank * bytes, slot[rank], bytes);
        }
    }
    barrier();
    return MPI_SUCCESS;
}

int MPI_Allgather(
    const void *sendbuf,
    int sendcount,
    MPI_Datatype sendtype,
    void *recvbuf,
    int recvcount,
    MPI_Datatype recvtype,
    MPI_Comm comm) {
    (void)comm;
    return gather_collective(sendbuf, sendcount, sendtype, recvbuf, recvcount, recvtype, 0, 1);
}

int MPI_Gather(
    const void *sendbuf,
    int sendcount,
    MPI_Datatype sendtype,
    void *recvbuf,
    int recvcount,
    MPI_Datatype recvtype,
    int root,
    MPI_Comm comm) {
    (void)comm;
    return gather_collective(sendbuf, sendcount, sendtype, recvbuf, recvcount, recvtype, root, 0);
}
