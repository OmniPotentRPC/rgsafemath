/* MIT License
 * Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>
 *
 * The functions of librgsafemath_blas that no BLAS header declares. The BLAS and
 * CBLAS routines themselves have the prototypes of any cblas.h.
 */
#ifndef RGSAFEMATH_BLAS_H
#define RGSAFEMATH_BLAS_H

#ifdef __cplusplus
extern "C" {
#endif

/* A handler of argument errors. `routine` is the name of the routine, for example
 * "DGEMM" or "cblas_dgemm", and `position` counts the arguments of that routine
 * from 1. */
typedef void (*rgsafemath_blas_error_handler)(const char *routine, int position);

/* Sets the handler of argument errors for the process. A null pointer puts the
 * default back: a Fortran routine reports to `xerbla_` and a C routine to
 * `cblas_xerbla`, when the program or the full BLAS behind this library defines them.
 * `cblas_xerbla` receives a report when the program also has the variable
 * `RowMajorStrg` of the reference C interface. Without that pair a C routine reports
 * to `xerbla_` under the name of the Fortran routine, as the C routines of OpenBLAS
 * do. Without any of these, one line goes to the standard error stream. In each case
 * the routine returns and leaves its output as it was. */
void rgsafemath_blas_set_error_handler(rgsafemath_blas_error_handler handler);

/* A description of the library in this process: its version, the mode that the
 * environment variable RGSAFEMATH_BLAS selected, the instruction set of the kernels,
 * the block sizes of the matrix product and the thread count. The text lives as long
 * as the process. */
const char *rgsafemath_blas_config(void);

#ifdef __cplusplus
}
#endif

#endif /* RGSAFEMATH_BLAS_H */
