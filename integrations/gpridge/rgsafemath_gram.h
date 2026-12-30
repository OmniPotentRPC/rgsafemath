// SPDX-License-Identifier: MIT
#ifndef RGSAFEMATH_GRAM_H
#define RGSAFEMATH_GRAM_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* One workspace serves successive calls on its original device. Creation
 * reads RGSAFEMATH_MODULI and RGSAFEMATH_CS_L2 and returns NULL on error. */
void *gpr_training_product_create_v1(char *error, size_t capacity);
void gpr_training_product_destroy_v1(void *workspace);

/* Use a workspace from gpr_training_product_create_v1. For a finite binary64
 * n by k column-major X, return certified entries of X X^T, rounded to nearest
 * with ties to even. Write a quiet NaN for each undecided entry and count
 * these entries in *undecided. A correction of 1 adds one byte matrix product,
 * 0 uses only the modular products. The inputs and outputs must be disjoint.
 * Requires gradual underflow and round-to-nearest, 1 <= k <= 131068.
 * A nonzero return indicates invalid arguments or an execution error. */
int rgsafemath_gram_filter_v1(void *workspace, int64_t n, int64_t k,
                              const double *x, int64_t ldx, int correction,
                              double *out, int64_t ldout, uint64_t *undecided,
                              char *error, size_t capacity);

#ifdef __cplusplus
}
#endif
#endif
