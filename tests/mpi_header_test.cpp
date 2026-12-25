// The header for MPI and its test also compile as C++.
#define OMPI_SKIP_MPICXX 1
#define MPICH_SKIP_MPICXX 1
#include "mpi_collectives_test.c"
