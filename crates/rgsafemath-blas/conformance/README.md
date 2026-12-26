# Conformance with the reference testers

The reference LAPACK has a tester for each level of the Basic Linear Algebra Subprograms (BLAS) and of their C interface (CBLAS).
The script `run.sh` builds the double precision testers of version 3.12.1.
It links them against this library, with the reference libraries behind it for the routines that this library lacks.

## What a run checks

| Program | Source | Routines of this library |
|---|---|---|
| `xblat1d` | `BLAS/TESTING/dblat1.f` | `ddot_`, `daxpy_`, `dscal_`, `dnrm2_`, `dasum_` |
| `xblat2d` | `BLAS/TESTING/dblat2.f` | `dgemv_` |
| `xblat3d` | `BLAS/TESTING/dblat3.f` | `dgemm_`, `dsyrk_` |
| `xdcblat1` | `CBLAS/testing/c_dblat1.f` | `cblas_ddot`, `cblas_daxpy`, `cblas_dscal`, `cblas_dnrm2`, `cblas_dasum` |
| `xdcblat2` | `CBLAS/testing/c_dblat2.f` | `cblas_dgemv` |
| `xdcblat3` | `CBLAS/testing/c_dblat3.f` | `cblas_dgemm`, `cblas_dsyrk` |

Each program is linked twice, against `librgsafemath_blas.so` and against `librgsafemath_blas.a`.
Each of the twelve programs runs once for each value of `RGSAFEMATH_BLAS`, which are `plain`, `comp` and `repro`.

The testers of levels 2 and 3 compare each result with one that they compute themselves.
They check that a routine leaves its inputs alone and writes nothing outside its result.
They also pass each wrong argument in turn and expect a report with its number.
The C testers do all of this in column-major and in row-major order.
For the reports each tester defines its own `xerbla_` or `cblas_xerbla`, which this library has to find and call.

Two programs of this directory run next to the testers, each against both forms of the library.

| Program | Source | Check |
|---|---|---|
| `describe` | `describe.c` | prints `rgsafemath_blas_config()` once for each mode, and the text has to name that mode |
| `late` | `late.c`, `late_xerbla.c` | loads a library with an `xerbla_` through `dlopen` and expects the report of a wrong argument there |

The program `late` makes one call with a wrong argument before the load and one after it.
The first report has no error routine to go to, so it goes to the standard error stream.
The second one has to reach the routine of the loaded library.
A program that loads its BLAS at run time finds the error routine this way.

The run fails in each of these cases:

- The linker takes one of the routines in the table from another library than this one.
- A tester exits with an error.
- The output of a tester has a line that reports a failure, a suspect result or a wrong argument that went unreported.
- The output lacks the line that reports a pass, for one of the routines in the table.
- The description of the library names another mode than the value of `RGSAFEMATH_BLAS` in that run.
- A report of `late` goes elsewhere than described above, or one of its calls writes its result.

## Run by hand

From the root of the repository, with `gfortran`, `gcc`, `make` and `cargo`:

```bash
SOURCE="$(crates/rgsafemath-blas/conformance/fetch.sh build/reference)"
cargo build --release --locked -p rgsafemath-blas
crates/rgsafemath-blas/conformance/run.sh "${SOURCE}" build/blas-conformance target/release
```

The script `fetch.sh` downloads the archive of the reference and checks it against the SHA-256 digest that it records.
The last line of a run that passes starts with `conformance: passed`.

## Run through Slurm

On a host with the modules of the European Environment for Scientific Software Installations (EESSI), from the root of the repository:

```bash
crates/rgsafemath-blas/conformance/fetch.sh build/reference
cp crates/rgsafemath-blas/conformance/job-config.env.example \
  crates/rgsafemath-blas/conformance/job-config.env
cargo fetch --locked
sbatch crates/rgsafemath-blas/conformance/job.sbatch \
  crates/rgsafemath-blas/conformance/job-config.env
```

The job compiles without network access, so `fetch.sh` and `cargo fetch` run before it.
Its results go to `OUTPUT_DIR/RUN_NAME-JOBID`.

## Output

| Path | Content |
|---|---|
| `conformance.txt` | one line `ok VARIANT MODE` for each form of the library and each mode, and one line `ok VARIANT late-error-routine` for each form |
| `provenance.txt` | the commit, the compilers, the CPU and the directory of the reference |
| `runs/VARIANT/MODE/` | the output of the six testers, as `dblat1.out` to `dblat3.out` and `dtest1.out` to `dtest3.out`, and the description of the library in `config.txt` |
| `runs/VARIANT/late.txt` | both streams of `late` |
| `programs/*.link.log` | for each tester, the file from which the linker took each routine, and the output of the links of `describe` and `late` |
| `reference-build.log` | the build of the reference libraries |
