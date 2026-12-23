/* In-process MPI used only by the WebAssembly collective test.
 * Native builds include the system <mpi.h> and never this file.
 * One rank copies. Two or four ranks run the user operation on pthread workers.
 * A one-rank Allreduce does not call the user operation.
 */
#ifndef RGSAFEMATH_WASM_MPI_H
#define RGSAFEMATH_WASM_MPI_H

#include <stddef.h>

typedef int MPI_Datatype;
typedef int MPI_Op;
typedef int MPI_Comm;

typedef void MPI_User_function(
    void *invec, void *inoutvec, int *len, MPI_Datatype *datatype);

#define MPI_SUCCESS 0
#define MPI_ERR_ARG 3
#define MPI_ERR_INTERN 16
#define MPI_ERR_NO_MEM 12

#define MPI_COMM_WORLD ((MPI_Comm)0)
#define MPI_UINT64_T ((MPI_Datatype)1)
#define MPI_DOUBLE ((MPI_Datatype)2)
#define MPI_INT ((MPI_Datatype)3)
#define MPI_UNSIGNED_CHAR ((MPI_Datatype)4)
#define MPI_MIN ((MPI_Op)1)

int MPI_Type_contiguous(int count, MPI_Datatype oldtype, MPI_Datatype *newtype);
int MPI_Type_commit(MPI_Datatype *datatype);
int MPI_Type_free(MPI_Datatype *datatype);
int MPI_Op_create(MPI_User_function *function, int commute, MPI_Op *op);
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
int MPI_Comm_rank(MPI_Comm comm, int *rank);

/* The test calls these before a collective. They are not part of MPI. */
void rgsafemath_wasm_mpi_set_world(int size);
void rgsafemath_wasm_mpi_bind(int rank);

#endif
