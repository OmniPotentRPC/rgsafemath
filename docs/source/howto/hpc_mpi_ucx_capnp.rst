=========================================================================
Reproducible HPC collectives: MPI, LD\_PRELOAD PMPI, UCX, and Cap'n Proto
=========================================================================


Distributed ``binary64`` reductions normally vary across process counts.
They also drift with reduction trees and message arrival orders.
``rgsafemath`` solves rank-indeterminism at the transport layer using ``ReproAcc``,
a 552-byte ``no_std``, ``#[repr(C)]``, zero-heap signed radix-2^32 superaccumulator
whose ``merge`` operator is exact, associative, and commutative.

Header-only MPI collectives (``include/rgsafemath_mpi.h``)
----------------------------------------------------------

Register the 552-byte ``MPI_Datatype`` and ``MPI_Op`` once per communicator:

.. code:: c

    #include "rgsafemath_mpi.h"

    rgsafemath_mpi_context_t ctx;
    rgsafemath_mpi_init(&ctx);

    double global_sum = 0.0;
    rgsafemath_mpi_allreduce_repro(local_buf, local_n, &global_sum, MPI_COMM_WORLD, &ctx);

    double global_dot = 0.0;
    rgsafemath_mpi_allreduce_repro_dot(local_x, local_y, local_n, &global_dot, MPI_COMM_WORLD, &ctx);

    rgsafemath_mpi_finalize(&ctx);

Benchmark on OpenMPI 5 and AMD Ryzen 9 9950X (``N = 16,777,216``).
``rgsafemath_mpi_allreduce_repro`` scales 6.95x from ``P = 1`` to ``P = 16``.
Every rank count produces the exact same 64-bit IEEE-754 hex output.
That scaling figure is the ``repro_sum`` collective.
It is not an ``xsum`` comparison, and it is not the ``repro_dot`` fallback.

Commutative output-lattice residue reduction
--------------------------------------------

``rgsafemath_mpi_reduce_output_lattice_residues`` adds packed uint8 residues.
Each lane is reduced modulo its output-lattice modulus.
The ``MPI_Op`` is commutative.
Each rank may own a different K-slice.
The root rounds only after the reduction, inside
``output_lattice_finalize_from_residues``.
This is not an ``MPI_SUM`` of binary64 entries.
``tests/mpi_output_lattice_test.c`` checks that split against a serial baseline.
CMake builds it when ``-DRGSAFEMATH_WITH_MPI=ON`` (or ``AUTO`` and MPI is found).
Meson builds it with ``-Dwith_mpi=auto`` or ``enabled``.
The OpenMPI launch matches the test header:

.. code:: bash

    mpicc -std=c11 -Wall -Wextra -Werror -Iinclude -o mpi_output_lattice_test \
        tests/mpi_output_lattice_test.c -Ltarget/release -lrgsafemath \
        -lm -ldl -lpthread
    mpirun --bind-to none -n 4 ./mpi_output_lattice_test

Zero-code-change ``LD_PRELOAD`` PMPI interposition (``src_mpi/rgsafemath_pmpi.c``)
----------------------------------------------------------------------------------

Unmodified MPI binaries gain rank-invariant reductions via ``LD_PRELOAD``:

.. code:: bash

    mpicc -O3 -shared -fPIC src_mpi/rgsafemath_pmpi.c -Iinclude -Ltarget/release \
          -lrgsafemath -Wl,-rpath,$PWD/target/release -o librgsafemath_pmpi.so

    LD_PRELOAD=$PWD/librgsafemath_pmpi.so RGSAFEMATH_PMPI_MODE=repro \
      mpirun -np 16 ./unmodified_mpi_code

The library intercepts ``MPI_Allreduce`` and ``MPI_Reduce`` on ``MPI_DOUBLE``.
It handles ``MPI_SUM``, including ``MPI_IN_PLACE``, by reducing into ``ReproAcc``.
It then calls ``PMPI_Allreduce`` or ``PMPI_Reduce`` with a commutative ``MPI_Op``.
Set ``RGSAFEMATH_PMPI_MODE=sum2`` for 106-bit EFT mode, ``off`` to bypass, or
``RGSAFEMATH_PMPI_STATS=1`` to report intercepted counts at ``MPI_Finalize``.

Direct UCX UCP collectives (``include/rgsafemath_ucx.h``)
---------------------------------------------------------

Applications speaking UCX directly (``<ucp/api/ucp.h>``) can bypass MPI.
``include/rgsafemath_ucx.h`` provides two zero-MPI collective transports:

1. **Tag-matched recursive doubling:** ``rgsafemath_ucx_allreduce_repro_tag``.
   It handles arbitrary rank counts, including non-power-of-two ``P = 3, 7``.
   Boundary folding runs over ``ucp_tag_send_nbx`` and ``ucp_tag_recv_nbx``.

2. **Inline Active-Message reduction:** ``rgsafemath_ucx_reduce_repro_am``.
   It streams 552-byte ``ReproAcc`` payloads via ``ucp_am_send_nbx``.
   Arriving frames merge directly inside ``ucp_am_recv_callback_t``.

Both transports match ``rgsafemath_mpi.h`` bit-for-bit across all tested counts.
Specifically, parity holds for ``P = 1, 2, 3, 4, 7, 8, 16``.
Direct UCX Active Messages beat ``MPI_Allreduce`` at ``P = 4, 7, 16``.

Cap'n Proto zero-copy wire and RPC schema (``schemas/rgsafemath.capnp``)
------------------------------------------------------------------------

Federated RPC services can exchange exact states via ``schemas/rgsafemath.capnp``.
This transfers superaccumulators and error bounds without JSON or float drift:

- ``ReproAccFrame``: 67 ``Int64`` limbs plus flags (576 bytes on the wire).
  That adds 24 bytes of framing over the 552-byte POD layout.
  Zero-copy decode-and-merge takes 161.5 ns.

- Structs: ``Sum2State``, ``Interval``, ``ErrorCertificate``, and ``CertifiedMatrix``.

- ``SafeMathService`` RPC: ``reduceRepro``, ``mergeReproFrames``, ``certifiedGemm``.
  It also exposes ``evalSpecial``.
