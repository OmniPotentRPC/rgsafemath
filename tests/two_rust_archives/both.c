/* MIT License -- Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org> */
#include "rgsafemath.h"

size_t second_archive_length(size_t n);

double norm_of_both(const double *x, size_t n) {
    return rgsafemath_blue_norm2(x, second_archive_length(n));
}
