/* MIT License -- Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>
 *
 * Subset of MPI used by include/rgsafemath_mpi.h.
 * One process hosts every rank. More than one rank uses pthreads.
 * This is the WebAssembly transport. It is not a link to OpenMPI.
 */
#ifndef RGSAFEMATH_WASM_MPI_H
#define RGSAFEMATH_WASM_MPI_H

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef int MPI_Datatype;
typedef int MPI_Op;
typedef struct rgsafemath_wasm_comm *MPI_Comm;

#define MPI_SUCCESS 0
#define MPI_ERR_BUFFER 1
#define MPI_ERR_COUNT 2
#define MPI_ERR_TYPE 3
#define MPI_ERR_ROOT 7
#define MPI_ERR_ARG 16
#define MPI_ERR_INTERN 17
#define MPI_ERR_NO_MEM 34

#define MPI_PROC_NULL (-2)
#define MPI_ROOT (-3)
#define MPI_IN_PLACE ((void *)1)

#define MPI_DATATYPE_NULL 0
#define MPI_UINT64_T 2
#define MPI_DOUBLE 3
#define MPI_INT 4
#define MPI_UNSIGNED_CHAR 5
#define MPI_INT64_T 6
#define MPI_BYTE 7

#define MPI_OP_NULL 0
#define MPI_MIN 1
#define MPI_SUM 2

typedef void(MPI_User_function)(void *invec, void *inoutvec, int *len, MPI_Datatype *datatype);

extern MPI_Comm MPI_COMM_WORLD;

/* Call once on the main thread before any rank calls a collective. */
void rgsafemath_wasm_mpi_boot(int size);
/* Call on the thread that owns `rank`. */
void rgsafemath_wasm_mpi_bind(int rank);

int MPI_Comm_rank(MPI_Comm comm, int *rank);
int MPI_Comm_size(MPI_Comm comm, int *size);
int MPI_Comm_test_inter(MPI_Comm comm, int *flag);
int MPI_Comm_call_errhandler(MPI_Comm comm, int errorcode);
int MPI_Type_contiguous(int count, MPI_Datatype oldtype, MPI_Datatype *newtype);
int MPI_Type_commit(MPI_Datatype *datatype);
int MPI_Type_free(MPI_Datatype *datatype);
int MPI_Type_size(MPI_Datatype datatype, int *size);
int MPI_Op_create(MPI_User_function *user_fn, int commute, MPI_Op *op);
int MPI_Op_free(MPI_Op *op);
int MPI_Allreduce(
    const void *sendbuf,
    void *recvbuf,
    int count,
    MPI_Datatype datatype,
    MPI_Op op,
    MPI_Comm comm);
int MPI_Reduce(
    const void *sendbuf,
    void *recvbuf,
    int count,
    MPI_Datatype datatype,
    MPI_Op op,
    int root,
    MPI_Comm comm);
int MPI_Alltoall(
    const void *sendbuf,
    int sendcount,
    MPI_Datatype sendtype,
    void *recvbuf,
    int recvcount,
    MPI_Datatype recvtype,
    MPI_Comm comm);
int MPI_Allgather(
    const void *sendbuf,
    int sendcount,
    MPI_Datatype sendtype,
    void *recvbuf,
    int recvcount,
    MPI_Datatype recvtype,
    MPI_Comm comm);
int MPI_Gather(
    const void *sendbuf,
    int sendcount,
    MPI_Datatype sendtype,
    void *recvbuf,
    int recvcount,
    MPI_Datatype recvtype,
    int root,
    MPI_Comm comm);

#ifdef __cplusplus
}
#endif

#endif /* RGSAFEMATH_WASM_MPI_H */
