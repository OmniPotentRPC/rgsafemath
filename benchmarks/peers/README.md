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
| `arm_cblas.c` | `rgsafemath-blas` | the BLAS symbols of this library, from `crates/rgsafemath-blas` |
| `arm_eigen.cpp` | `eigen-VERSION`, and `-stable` and `-blue` for the two guarded norms | Eigen with dynamic sizes |
| `arm_loops.c` | `loops-o3`, `loops-fast` | loops written by hand, without and with `-ffast-math` |
| `rust/arm_rust.rs` | `ndarray`, `matrixmultiply`, `faer`, `nalgebra`, and `rgsafemath-rust-plain`, `-comp` and `-exact` | Rust crates, one arm for each feature of `rust/Cargo.toml` |

The tiers of this library are separate peers.
The peer `rgsafemath-plain` exposes the plain kernels.
The peer `rgsafemath-comp` exposes the compensated kernels, which work in twice the working precision.
The peer `rgsafemath-exact` exposes the kernels that return the correctly rounded result.
The peer `rgsafemath-blas` exposes the plain dense kernels behind the CBLAS names, and it goes through the same source file as OpenBLAS and BLIS do.
The script `build.sh` builds the library twice.
The peers without a suffix come from a build for the CPU of the host.
Those that end in `-generic` come from a build for any x86-64 CPU, which picks its kernels when it runs.

The Rust arms come once for each line of `PEER_RUST_VARIANTS`.
The first line is the default build of a Rust program, and the peers of the second end in `-v3` and target `x86-64-v3`.
A crate that does not compile leaves its own arm out and the job goes on.

A new library needs one file that fills the `peer` structure of `peer.h` and exports `peer_get`.
A kernel that the library lacks stays `NULL`, and the table has no row for it.

## Run

On a Slurm host with EESSI modules, from the root of the repository:

```bash
cp benchmarks/peers/job-config.env.example benchmarks/peers/job-config.env
cargo fetch --locked
cargo fetch --locked --manifest-path benchmarks/peers/rust/Cargo.toml
sbatch benchmarks/peers/job.sbatch benchmarks/peers/job-config.env
```

The job builds the arms on all its CPUs and pins the timed process to one of them.
Its results go to `OUTPUT_DIR/RUN_NAME-JOBID`.
The file `peers.tsv` is the table.
The file `provenance.txt` names the host, the commit, the compilers and the load.
It also says whether every hardware thread of the timed core belongs to the job, as `core_owned`.
The file `binaries.sha256` records the digests of the driver and of every arm that ran.
The job compiles without network access, so the two `cargo fetch` lines run before it.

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
On x86-64 a `# probe` line precedes each kernel and ends the table.
Its `cycle_ns` is the length of one cycle of the core.
The figure comes from a chain of dependent integer multiplies of three cycles each.
The quotient `median_ns / cycle_ns` gives a row in cycles.
Its `fma_per_cycle` counts the fused multiply-adds that the core completes in one cycle.
A core with two multiply-add units and an idle sibling thread gives 2, and a lower figure says that something else computed on the core while the rows below it ran.
All matrices are column-major.
The operands are drawn evenly from (-1, 1).
Each operand starts on a 64-byte boundary, so a register of eight numbers lies on one cache line.
The option `-o BYTES` moves every operand that many bytes past the boundary.
The `# budget_ms` line records it as `offset_bytes`.
A block from `malloc` starts 16 bytes past such a boundary.
With `-o 16` the table therefore shows a program that does not align its arrays.
The kernel `potrf` copies its matrix before each call, so its rows include the copy.

Every call goes through a function pointer.
Below 16 numbers the rows therefore compare the cost of a call more than the kernels.
Eigen inlines products of sizes fixed at compile time, and this table has no row for them.
