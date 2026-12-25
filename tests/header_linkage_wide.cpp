// MIT License -- Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>
// Built with AVX-512 enabled. Each entry calls the header from this unit.
#include "rgsafemath.hpp"

#include <cstddef>

extern "C" double rgsafemath_wide_norm2_plain(const double *x, std::size_t n) {
    return rgsafemath::norm2_plain(x, n);
}

extern "C" double rgsafemath_wide_dot_plain_simd(const double *x, const double *y, std::size_t n) {
    return rgsafemath::dot_plain_simd(x, y, n);
}

extern "C" double rgsafemath_wide_dot2(const double *x, const double *y, std::size_t n) {
    return rgsafemath::dot2(x, y, n);
}

extern "C" double rgsafemath_wide_blue_norm2(const double *x, std::size_t n) {
    return rgsafemath::blue_norm2(x, n);
}

extern "C" double rgsafemath_wide_sum2(double a, double b) {
    rgsafemath::Sum2 acc;
    acc.add_prod(a, b);
    return acc.value();
}
