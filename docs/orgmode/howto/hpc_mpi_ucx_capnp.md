# Reproducible HPC collectives: MPI, LD<sub>PRELOAD</sub> PMPI, UCX, and Cap'n Proto

A sum of `binary64` numbers over many processes changes with their number. It also changes with the reduction tree and with the order of the messages. `ReproAcc` does not depend on any of these. It is a `#[repr(C)]` superaccumulator of 552 bytes that stores an exact sum. `merge` adds two of them without a rounding, so their order does not matter. The result is rounded once, at the end.

## Header-only MPI collectives (`include/rgsafemath_mpi.h`)

`rgsafemath_mpi_init` creates the `MPI_Datatype` and the `MPI_Op`. A process calls it once, after `MPI_Init`:

``` c
#include "rgsafemath_mpi.h"

rgsafemath_mpi_context_t ctx;
rgsafemath_mpi_init(&ctx);

double global_sum = 0.0;
rgsafemath_mpi_allreduce_repro(local_buf, local_n, &global_sum, MPI_COMM_WORLD, &ctx);

double global_dot = 0.0;
rgsafemath_mpi_allreduce_repro_dot(local_x, local_y, local_n, &global_dot, MPI_COMM_WORLD, &ctx);

rgsafemath_mpi_finalize(&ctx);
```

| Function | Result |
|----|----|
| `rgsafemath_mpi_allreduce_repro` | the exact sum, rounded once, on every rank |
| `rgsafemath_mpi_reduce_repro` | the same on the root |
| `rgsafemath_mpi_allreduce_repro_dot` | the dot product |
| `rgsafemath_mpi_allreduce_repro_vec` | one such sum for each element of a vector |
| `rgsafemath_mpi_allreduce_repro_f16` | the sum of `binary16` numbers |
| `rgsafemath_mpi_allreduce_repro_bf16` | the sum of `bfloat16` numbers |
| `rgsafemath_mpi_allreduce_sum2` | a sum in twice the working precision |

All but the last return the same bits for every number of ranks. `rgsafemath_mpi_allreduce_sum2` rounds in every merge, so its last bits can change with the tree. The dot product drops the bits of a product below 2<sup>-1074</sup>, which `repro_dot` keeps. The vector form sends 552 bytes for each number of 8 bytes.

With OpenMPI 5 on a Ryzen 9 9950X, the sum of 16777216 numbers took 66.65 ms on one rank and 9.59 ms on 16. These times are from 15 December 2026 and v0.3.0.

## Commutative output-lattice residue reduction

`rgsafemath_mpi_reduce_output_lattice_residues` adds packed uint8 residues. Each lane is reduced modulo its output-lattice modulus. The `MPI_Op` is commutative. Each rank may own a different K-slice. The root rounds only after the reduction, inside `output_lattice_finalize_from_residues`. The collective reduces integer residues rather than calling `MPI_SUM` on binary64 entries. `tests/mpi_output_lattice_test.c` checks that split against a serial baseline. CMake builds it when `-DRGSAFEMATH_WITH_MPI=ON` (or `AUTO` and MPI is found). Meson builds it with `-Dwith_mpi=auto` or `enabled`. With OpenMPI it also runs by hand:

``` bash
mpicc -std=c11 -Wall -Wextra -Werror -Iinclude -o mpi_output_lattice_test \
    tests/mpi_output_lattice_test.c -Ltarget/release -lrgsafemath \
    -Wl,-rpath,$PWD/target/release -lm -ldl -lpthread
mpirun --bind-to none -n 4 ./mpi_output_lattice_test
```

## Zero-code-change `LD_PRELOAD` PMPI interposition (`src_mpi/rgsafemath_pmpi.c`)

An MPI program that is not changed gets exact reductions through `LD_PRELOAD`:

``` bash
mpicc -O3 -shared -fPIC src_mpi/rgsafemath_pmpi.c -Iinclude -Ltarget/release \
      -lrgsafemath -Wl,-rpath,$PWD/target/release -o librgsafemath_pmpi.so

LD_PRELOAD=$PWD/librgsafemath_pmpi.so RGSAFEMATH_PMPI_MODE=repro \
  mpirun -np 16 ./unmodified_mpi_code
```

The library takes the calls of `MPI_Allreduce` and `MPI_Reduce` with `MPI_DOUBLE` and `MPI_SUM`, also those with `MPI_IN_PLACE`. Every other call goes to MPI as it is. Each element of the result is the exact sum of what the ranks contribute, rounded once. It does not depend on the tree or rank order. The contributions still come from the program. A partial sum that a rank rounds before the call changes with the number of ranks, and so does the result.

| Variable | Value | Effect |
|----|----|----|
| `RGSAFEMATH_PMPI_MODE` | `repro` or not set | exact sums |
| `RGSAFEMATH_PMPI_MODE` | `sum2` | sums in twice the working precision |
| `RGSAFEMATH_PMPI_MODE` | `off` | the reductions of MPI |
| `RGSAFEMATH_PMPI_STATS` | `1` | rank 0 prints the number of calls at the end |

## Direct UCX UCP collectives (`include/rgsafemath_ucx.h`)

A program that speaks UCX (`<ucp/api/ucp.h>`) needs no MPI for such a sum. The header has two functions:

1.  `rgsafemath_ucx_allreduce_repro_tag` gives the sum to every rank. It doubles recursively over `ucp_tag_send_nbx` and `ucp_tag_recv_nbx`. Ranks beyond a power of two hand their part over first and get the result last.
2.  `rgsafemath_ucx_reduce_repro_am` gives the sum to rank 0 only. Every other rank sends its 552 bytes with `ucp_am_send_nbx`. Rank 0 merges them in the callback for active messages. It calls `rgsafemath_ucx_am_register` before the first reduction.

Both return the same bits as `rgsafemath_mpi_allreduce_repro`.

## Cap'n Proto zero-copy wire and RPC schema (`schemas/rgsafemath.capnp`)

Services can exchange exact states with `schemas/rgsafemath.capnp`. No number goes through a text format, so no bit is lost:

- `ReproAccFrame` has the 67 `Int64` limbs, the flags and the NaN. It takes 576 bytes on the wire, 24 more than `ReproAcc`.
- `Sum2State`, `Interval`, `ErrorCertificate` and `CertifiedMatrix` hold the other results.
- `MatrixOperand` stores a factor of a product.

The interface `SafeMathService` has five methods:

| Method | Task |
|----|----|
| `verifyNoFpContraction` | says whether the remote build keeps every rounding |
| `accumulateRepro` | adds a list of numbers into a `ReproAccFrame` |
| `mergeReproFrames` | merges the frames of multiple workers |
| `ozaki2Gemm` | multiplies two matrices, on request with error bounds |
| `evalSpecialBatch` | applies one of 14 functions to a list of numbers |

The repository has the schema and a test of the wire format in `integrations/capnp`, but no server.
