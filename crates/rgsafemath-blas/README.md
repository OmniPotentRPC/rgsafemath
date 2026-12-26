# rgsafemath-blas

The symbols of the Basic Linear Algebra Subprograms (BLAS) and of their C interface
(CBLAS), over the dense kernels of `rgsafemath-core`.

The library defines the double precision routines that `rgsafemath` has a kernel for,
and no others. It goes in front of a full BLAS. A call to one of the routines below
runs here. Every other routine stays with the full BLAS.

| Routine | Fortran | C |
|---|---|---|
| dot product | `ddot_` | `cblas_ddot` |
| Euclidean norm | `dnrm2_` | `cblas_dnrm2` |
| sum of magnitudes | `dasum_` | `cblas_dasum` |
| sum (an extension that OpenBLAS also has) | `dsum_` | `cblas_dsum` |
| `y <- alpha * x + y` | `daxpy_` | `cblas_daxpy` |
| `x <- alpha * x` | `dscal_` | `cblas_dscal` |
| matrix times vector | `dgemv_` | `cblas_dgemv` |
| matrix times matrix | `dgemm_` | `cblas_dgemm` |
| symmetric rank-k update | `dsyrk_` | `cblas_dsyrk` |

Each name in the table takes 32-bit integers. The same routines with 64-bit integers
are `NAME_64_` in Fortran, and both `cblas_NAME64_` and `cblas_NAME_64` in C. Those
are the names of OpenBLAS built with the suffix `64_` and of the reference BLAS
since LAPACK 3.12.

## Build

```sh
cargo build --release -p rgsafemath-blas
```

The build writes `target/release/librgsafemath_blas.so` and
`target/release/librgsafemath_blas.a`.

## Use it in front of another BLAS

At link time, name the library before the full BLAS:

```sh
cc prog.c -L target/release -lrgsafemath_blas -lopenblas
```

For a program that is already linked against a shared BLAS, preload it:

```sh
LD_PRELOAD=$PWD/target/release/librgsafemath_blas.so ./prog
```

A preload reaches the calls that go through the public names of the BLAS. A library
that carries a private copy of its BLAS under other names, as the NumPy and SciPy
wheels do, keeps that copy.

To see what a process runs, print the description:

```c
#include "rgsafemath_blas.h"
puts(rgsafemath_blas_config());
/* rgsafemath-blas 0.13.0 mode=plain kernels=avx512f kc=256 mc=288 nc=4096 threads=1 */
```

## Modes

The environment variable `RGSAFEMATH_BLAS`, read once in a process, selects how
`ddot`, `dsum`, `dasum` and `dnrm2` add up. Every other routine rounds each operation
once in each mode.

| Value | `ddot`, `dsum`, `dasum` | `dnrm2` |
|---|---|---|
| `plain` (default) | one rounding for each operation, in an order that the length, the increments and the instruction set fix | scaled against overflow and underflow |
| `comp` | as accurate as a sum in twice the working precision, rounded once | compensated, and scaled against overflow and underflow |
| `repro` | the same bits for every order of the summands | as in `comp` |

In `plain` the same numbers at another increment may sum to other last bits, because
the kernel for adjacent numbers adds in another order.

In `comp`, a result that is not finite is computed again as in `plain`, so a vector
with one infinity sums to that infinity. `comp` and `repro` copy a vector whose
increment is not 1 before they add it up, and `dasum` copies its vector at every
increment. `plain` copies nothing.

## Argument errors

The reference BLAS rejects some arguments, and these routines reject the same ones
with the same number. The routine then returns without a change to its output. The
report goes to the first of these that exists:

1. The handler that `rgsafemath_blas_set_error_handler` registered.
2. The error routine of the program or of the full BLAS: `xerbla_` for a Fortran
   routine and `cblas_xerbla` for a C routine. A program that defines its own
   receives the reports, as it does from the reference BLAS. The routines with 64-bit
   integers report to `xerbla_64_` and `cblas_xerbla_64`.
3. One line on the standard error stream.

`cblas_xerbla` receives a report when the program also has the variable `RowMajorStrg`
of the reference C interface. The library sets that variable for a row-major call. It
passes the position as the reference routines do, so an error routine written for the
reference reads the same numbers. The reference C interface and FlexiBLAS have both
symbols.

One number differs. A row-major `cblas_dsyrk` with a wrong `Uplo` reports 2, the
position of that argument. The reference C interface reports 3 there.

Without that pair a C routine reports to `xerbla_`, as the C routines of OpenBLAS do.
The report carries the name of the Fortran routine, for example `DGEMM`. Its number is
the one that the argument has in the column-major call of that routine which computes
the same thing. A wrong storage order has the number 0.

On Linux the library refers to these symbols as weak references, and it looks them up
by name as well when an error occurs. On other Unix systems it has the lookup by name
alone. A program there that defines its own error routine has to export it, for example
with `-rdynamic`.

## Limits

- One thread.
- Double precision, real.
- A Fortran compiler appends the length of each `CHARACTER` argument to the argument
  list. These routines do not read the lengths, and a caller may leave them out.
- The kernels use the 512-bit Advanced Vector Extensions (AVX-512) on a processor
  that has them and portable loops elsewhere.

## Tests

```sh
cargo test -p rgsafemath-blas
```

The tests call every exported name with operands of small integers. Each order of
the additions then gives the same result, so plain loops serve as the oracle. The
comparison covers each output buffer in full, with its padding. The cases cover both
storage orders, every transposition, both triangles, increments of either sign, and
each wrong argument with its position.
