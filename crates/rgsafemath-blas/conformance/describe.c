/*
 * MIT License
 * Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>
 *
 * Prints the description of librgsafemath_blas in this process: its version, the mode that
 * RGSAFEMATH_BLAS selected, the instruction set of the kernels and the block sizes.
 */
#include <stdio.h>

#include "rgsafemath_blas.h"

int main(void) {
  puts(rgsafemath_blas_config());
  return 0;
}
