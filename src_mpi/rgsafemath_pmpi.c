/* MIT License -- Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>
 *
 * Exact sums for MPI programs as they are. The dynamic linker puts this library before MPI:
 *
 *   mpicc -O2 -shared -fPIC -Iinclude -o librgsafemath_pmpi.so src_mpi/rgsafemath_pmpi.c \
 *       -Ltarget/release -lrgsafemath -Wl,-rpath,$PWD/target/release -ldl -lpthread
 *   LD_PRELOAD=$PWD/librgsafemath_pmpi.so mpirun -n 16 ./program
 *
 * Then MPI_Allreduce and MPI_Reduce with MPI_SUM round the exact sum once, if the numbers are real
 * or complex numbers in double precision. The sums have the same bits for every number of processes
 * that share the same terms. MPI does everything else: sums of other types, other operations, and
 * other functions, such as MPI_Iallreduce, MPI_Reduce_scatter and MPI_Scan.
 *
 * Environment variables:
 *   RGSAFEMATH_PMPI_MODE=off  lets MPI do all sums.
 *   RGSAFEMATH_PMPI_STATS=1   prints the number of exact reductions of process 0 at the end.
 *
 * The Fortran interface of some MPI libraries calls the functions by their PMPI names. So this
 * library has both names, and finds the functions of MPI behind it with dlsym.
 */
#ifndef _GNU_SOURCE
#define _GNU_SOURCE /* for RTLD_NEXT */
#endif
#include "rgsafemath_mpi.h"

#include <dlfcn.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdio.h>

typedef int (*allreduce_fn)(
    const void *, void *, int, MPI_Datatype, MPI_Op, MPI_Comm);
typedef int (*reduce_fn)(
    const void *, void *, int, MPI_Datatype, MPI_Op, int, MPI_Comm);
typedef int (*finalize_fn)(void);

static pthread_once_t once = PTHREAD_ONCE_INIT;
static allreduce_fn mpi_allreduce;
static reduce_fn mpi_reduce;
static finalize_fn mpi_finalize;
static rgsafemath_mpi_context_t context;
static int is_on, prints;
static _Atomic unsigned long long allreduces, reduces, sums;

static void *function_of_mpi(const char *name) {
    void *function = dlsym(RTLD_NEXT, name);
    if (!function) {
        fprintf(stderr, "rgsafemath: there is no %s behind this library\n", name);
        abort();
    }
    return function;
}

static void setup(void) {
    const char *mode = getenv("RGSAFEMATH_PMPI_MODE"), *stats = getenv("RGSAFEMATH_PMPI_STATS");
    is_on = !mode || strcmp(mode, "off") != 0;
    prints = stats && strcmp(stats, "1") == 0;
    mpi_allreduce = (allreduce_fn)function_of_mpi("PMPI_Allreduce");
    mpi_reduce = (reduce_fn)function_of_mpi("PMPI_Reduce");
    mpi_finalize = (finalize_fn)function_of_mpi("PMPI_Finalize");
    if (is_on && rgsafemath_mpi_init(&context) != MPI_SUCCESS) {
        fprintf(stderr, "rgsafemath: MPI has no room for a datatype or an operation\n");
        abort();
    }
}

/* The number of sums in this reduction, or 0 if MPI does it. */
static size_t exact_sums(int count, MPI_Datatype type, MPI_Op op) {
    const MPI_Datatype numbers[] = {
        MPI_DOUBLE, MPI_DOUBLE_PRECISION, MPI_REAL8,
        MPI_C_DOUBLE_COMPLEX, MPI_DOUBLE_COMPLEX, MPI_COMPLEX16, MPI_CXX_DOUBLE_COMPLEX};
    pthread_once(&once, setup);
    if (!is_on || op != MPI_SUM || count <= 0 || type == MPI_DATATYPE_NULL) return 0;
    for (int k = 0; k < 7; ++k) {
        if (type == numbers[k]) return (size_t)count * (k < 3 ? 1 : 2);
    }
    return 0;
}

static void add_to(_Atomic unsigned long long *calls, size_t n) {
    atomic_fetch_add_explicit(calls, 1, memory_order_relaxed);
    atomic_fetch_add_explicit(&sums, n, memory_order_relaxed);
}

int PMPI_Allreduce(
    const void *sendbuf, void *recvbuf, int count, MPI_Datatype type, MPI_Op op, MPI_Comm comm) {
    const size_t n = exact_sums(count, type, op);
    if (n == 0) return mpi_allreduce(sendbuf, recvbuf, count, type, op, comm);
    add_to(&allreduces, n);
    return rgsafemath_mpi_allreduce_repro_vec(
        (const double *)sendbuf, (double *)recvbuf, n, comm, &context);
}

int MPI_Allreduce(
    const void *sendbuf, void *recvbuf, int count, MPI_Datatype type, MPI_Op op, MPI_Comm comm) {
    return PMPI_Allreduce(sendbuf, recvbuf, count, type, op, comm);
}

int PMPI_Reduce(
    const void *sendbuf, void *recvbuf, int count, MPI_Datatype type, MPI_Op op, int root,
    MPI_Comm comm) {
    const size_t n = exact_sums(count, type, op);
    if (n == 0) return mpi_reduce(sendbuf, recvbuf, count, type, op, root, comm);
    add_to(&reduces, n);
    return rgsafemath_mpi_reduce_repro_vec(
        (const double *)sendbuf, (double *)recvbuf, n, root, comm, &context);
}

int MPI_Reduce(
    const void *sendbuf, void *recvbuf, int count, MPI_Datatype type, MPI_Op op, int root,
    MPI_Comm comm) {
    return PMPI_Reduce(sendbuf, recvbuf, count, type, op, root, comm);
}

int PMPI_Finalize(void) {
    int rank = 0;
    pthread_once(&once, setup);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    if (prints && rank == 0) {
        fprintf(stderr, "rgsafemath: %llu MPI_Allreduce and %llu MPI_Reduce with %llu exact sums\n",
                atomic_load(&allreduces), atomic_load(&reduces), atomic_load(&sums));
    }
    rgsafemath_mpi_finalize(&context);
    return mpi_finalize();
}

int MPI_Finalize(void) {
    return PMPI_Finalize();
}
