/* Calls MPI as any program does. With src_mpi/rgsafemath_pmpi.c before MPI, its sums are exact.
 *
 * mpicc -std=c11 -Wall -Wextra -Werror -Iinclude -o mpi_interposer_test \
 *     tests/mpi_interposer_test.c src_mpi/rgsafemath_pmpi.c \
 *     -Ltarget/release -lrgsafemath -lm -ldl -lpthread
 * mpirun -n 4 ./mpi_interposer_test
 */
#include "rgsafemath.h"
#include "split_sums.h"

#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void expect(const double *got, const double *want, int n, const char *what) {
    if (memcmp(got, want, (size_t)n * sizeof(double)) != 0) {
        fprintf(stderr, "wrong bits: %s\n", what);
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
}

int main(int argc, char **argv) {
    enum { N = 3000 };
    static double mine[N], want[N], got[N];
    int rank = 0, size = 1;
    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    double *terms = (double *)malloc((size_t)size * sizeof(double));
    if (!terms) return 1;
    for (int k = 0; k < N; ++k) {
        for (int r = 0; r < size; ++r) terms[r] = element(k % KINDS, 1, r, (size_t)k);
        mine[k] = terms[rank];
        want[k] = rgsafemath_repro_sum(terms, (size_t)size);
    }
    free(terms);

    MPI_Allreduce(mine, got, N, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
    expect(got, want, N, "MPI_Allreduce");
    memcpy(got, mine, sizeof(got));
    MPI_Allreduce(MPI_IN_PLACE, got, 5, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
    expect(got, want, 5, "MPI_Allreduce in place");
    expect(got + 5, mine + 5, N - 5, "behind the results");
    MPI_Allreduce(mine, got, N / 2, MPI_C_DOUBLE_COMPLEX, MPI_SUM, MPI_COMM_WORLD);
    expect(got, want, N, "MPI_Allreduce of complex numbers");
    /* A Fortran program can get here with its own type, which some MPI libraries do not have. */
    memset(got, 0, sizeof(got));
    PMPI_Allreduce(mine, got, N,
                   MPI_DOUBLE_PRECISION != MPI_DATATYPE_NULL ? MPI_DOUBLE_PRECISION : MPI_DOUBLE,
                   MPI_SUM, MPI_COMM_WORLD);
    expect(got, want, N, "PMPI_Allreduce");
    for (int root = 0; root < size; ++root) {
        memcpy(got, mine, sizeof(got));
        MPI_Reduce(rank == root ? MPI_IN_PLACE : mine, rank == root ? got : NULL, N, MPI_DOUBLE,
                   MPI_SUM, root, MPI_COMM_WORLD);
        expect(got, rank == root ? want : mine, N, "MPI_Reduce");
    }

    /* MPI does the other reductions. */
    const double number_of_process = rank;
    double most = 0.0;
    float half = 0.5F, halves = 0.0F;
    int one = 1, ones = 0;
    MPI_Allreduce(&number_of_process, &most, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
    MPI_Allreduce(&half, &halves, 1, MPI_FLOAT, MPI_SUM, MPI_COMM_WORLD);
    MPI_Reduce(&one, &ones, 1, MPI_INT, MPI_SUM, 0, MPI_COMM_WORLD);
    if (most != size - 1 || halves != 0.5F * (float)size || (rank == 0 && ones != size)) {
        fprintf(stderr, "wrong result of MPI\n");
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
    if (rank == 0) printf("%d processes: all bits agree\n", size);
    MPI_Finalize();
    return 0;
}
