// MIT License -- Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>
// Built for baseline x86-64. The wide unit is linked ahead of this unit.
// The wide entries are kept in the link and are not called, so a CPU
// without AVX-512 can run this binary.
#include "rgsafemath.hpp"

#include <cstddef>
#include <cstring>
#include <iostream>

extern "C" double rgsafemath_wide_norm2_plain(const double *x, std::size_t n);
extern "C" double rgsafemath_wide_dot_plain_simd(const double *x, const double *y, std::size_t n);
extern "C" double rgsafemath_wide_dot2(const double *x, const double *y, std::size_t n);
extern "C" double rgsafemath_wide_blue_norm2(const double *x, std::size_t n);
extern "C" double rgsafemath_wide_sum2(double a, double b);

using NormFn = double (*)(const double *, std::size_t);
using DotFn = double (*)(const double *, const double *, std::size_t);
using Sum2Fn = double (*)(double, double);

static volatile NormFn keep_wide_norm = rgsafemath_wide_norm2_plain;
static volatile DotFn keep_wide_dot = rgsafemath_wide_dot_plain_simd;
static volatile DotFn keep_wide_dot2 = rgsafemath_wide_dot2;
static volatile NormFn keep_wide_blue = rgsafemath_wide_blue_norm2;
static volatile Sum2Fn keep_wide_sum2 = rgsafemath_wide_sum2;

static bool same(double a, double b) {
    return std::memcmp(&a, &b, sizeof(double)) == 0;
}

int main() {
    if (keep_wide_norm == nullptr || keep_wide_dot == nullptr || keep_wide_dot2 == nullptr ||
        keep_wide_blue == nullptr || keep_wide_sum2 == nullptr) {
        std::cerr << "wide header entries are missing\n";
        return 1;
    }
    const double x[12] = {1.0, -2.0, 3.0, -4.0, 5.0, -6.0, 7.0, -8.0, 0.5, 1.5, -2.5, 3.5};
    const double y[12] = {0.5, 0.25, -1.0, 2.0, 1.5, -0.75, 0.125, 3.0, -1.0, 2.0, 0.25, -0.5};
    const double odd[7] = {1.0e16, 1.0, -1.0e16, 1.0e200, 1.0e-200, 0.0, -0.0};
    const double alt[7] = {1.0, -1.0, 1.0e16, -1.0e16, 3.0, -2.5, 4.0};
    for (std::size_t n = 1; n < 8; ++n) {
        if (!same(rgsafemath::dot2(odd, alt, n), rgsafemath_dot2(odd, alt, n)) ||
            !same(rgsafemath::blue_norm2(odd, n), rgsafemath_blue_norm2(odd, n))) {
            std::cerr << "baseline short mismatch at length " << n << "\n";
            return 1;
        }
    }
    for (std::size_t n : {std::size_t(3), std::size_t(8), std::size_t(12)}) {
        if (!same(rgsafemath::norm2_plain(x, n), rgsafemath_norm2_plain(x, n)) ||
            !same(rgsafemath::dot_plain_simd(x, y, n), rgsafemath_dot_plain_simd(x, y, n)) ||
            !same(rgsafemath::dot2(x, y, n), rgsafemath_dot2(x, y, n)) ||
            !same(rgsafemath::blue_norm2(x, n), rgsafemath_blue_norm2(x, n))) {
            std::cerr << "baseline header mismatch at length " << n << "\n";
            return 1;
        }
    }
    rgsafemath::Sum2 acc;
    acc.add_prod(1.5, 2.0);
    if (!same(acc.value(), 3.0)) {
        std::cerr << "baseline Sum2 mismatch\n";
        return 1;
    }
    std::cout << "header linkage test PASSED\n";
    return 0;
}
