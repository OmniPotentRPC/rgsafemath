# Timings against other libraries

The program `bench_peers` loads one shared object for each library into one process.
It calls them on the same operands.
The objects are the arms, and a row of an arm is a peer.
Rounds visit the peers in a new random order each time, so a change of the clock frequency or of the load reaches all of them alike.

## Arms

| Source | Peers | Library |
|---|---|---|
| `arm_rgsafemath.c` | `rgsafemath-plain`, `rgsafemath-comp`, `rgsafemath-exact`, `rgsafemath-ozaki2` | this library through `include/rgsafemath.h` |
| `arm_cblas.c` | the name given with `-DPEER_NAME` | any library with CBLAS and 32-bit integers, such as OpenBLAS, BLIS, AOCL-BLAS and FlexiBLAS |
| `arm_eigen.cpp` | `eigen-VERSION`, and `-stable` and `-blue` for the two guarded norms | Eigen with dynamic sizes |
| `arm_loops.c` | `loops-o3`, `loops-fast` | loops written by hand, without and with `-ffast-math` |

The tiers of this library are separate peers.
The peer `rgsafemath-plain` holds the plain kernels.
The peer `rgsafemath-comp` holds the compensated kernels, which work in twice the working precision.
The peer `rgsafemath-exact` holds the kernels that return the correctly rounded result.
The script `build.sh` builds the library twice.
The peers without a suffix come from a build for the CPU of the host.
Those that end in `-generic` come from a build for any x86-64 CPU, which picks its kernels when it runs.

A new library needs one file that fills the `peer` structure of `peer.h` and exports `peer_get`.
A kernel that the library lacks stays `NULL`, and the table has no row for it.

## Run

On a Slurm host with EESSI modules, from the root of the repository:

```bash
cp benchmarks/peers/job-config.env.example benchmarks/peers/job-config.env
cargo fetch --locked
sbatch benchmarks/peers/job.sbatch benchmarks/peers/job-config.env
```

The job builds the arms on all its CPUs and pins the timed process to one of them.
Its results go to `OUTPUT_DIR/RUN_NAME-JOBID`.
The file `peers.tsv` is the table.
The file `provenance.txt` names the host, the commit, the compilers and the load.
The file `binaries.sha256` holds the digests of the driver and of every arm that ran.
The job compiles without network access, so `cargo fetch` runs before it.

## Table

| Column | Meaning |
|---|---|
| `kernel` | `dot`, `nrm2`, `sum`, `asum`, `axpy`, `gemv`, `gemm`, `syrk` or `potrf` |
| `m`, `k`, `n` | a vector has `n` numbers; `gemv` has an `m` by `n` matrix; `gemm` multiplies `m` by `k` with `k` by `n`; `syrk` takes an `m` by `k` factor; `potrf` has order `m` |
| `peer` | name of the row of an arm |
| `reps` | calls in one sample |
| `rounds` | samples of each peer |
| `median_ns`, `min_ns`, `q1_ns`, `q3_ns` | time of one call |
| `ns_per_op` | median time for each multiply-add |
| `speed` | median of the reference peer over the median of this peer, so a value above 1 is faster than the reference |
| `error` | for `dot`, `nrm2`, `sum` and `asum`, the relative error against a sum in twice the working precision; for the others, the largest difference from the reference result over its largest entry |

A line that starts with `#` names a peer and its build.
Such a line also records a peer that left a kernel because one call took longer than the cap.
All matrices are column-major.
The operands are drawn evenly from (-1, 1).
The kernel `potrf` copies its matrix before each call, so its rows include the copy.

Every call goes through a function pointer.
Below 16 numbers the rows therefore compare the cost of a call more than the kernels.
Eigen inlines products of sizes fixed at compile time, and this table has no row for them.
