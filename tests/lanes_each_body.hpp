// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Rohit Goswami

// The loops of lanes_each_test.cpp, compiled once for each set of lanes.

namespace each {
namespace RGSAFEMATH_LANES_NAME {

using namespace rgsafemath::lanes::RGSAFEMATH_LANES_NAME;

// The products of a and the elements of b at `at`, summed as twofold values. n is a multiple of 8.
static inline void dot(const double *a, const double *b, const int *at, int n, double *out) {
    Twofold<Eight> total {Eight(0.0), Eight(0.0)};
    for (int k = 0; k < n; k += 8)
        total = total + two_product(Eight::load(a + k), Eight::at(b, at + k));
    sum(total, out[0], out[1]);
}

// (x + y) (x - y) for twofold x and y, as a square less a square. All arrays have eight elements.
static inline void squares(const double *x, const double *y, double *hi, double *lo) {
    const Eight a = Eight::load(x), b = Eight::load(y);
    const Twofold<Eight> up = two_sum(a, b), down = two_sum(a, b * Eight(-1.0));
    const Twofold<Eight> out = up * down * Eight(3.0) + b;
    out.hi.store(hi);
    out.lo.store(lo);
}

static inline double plain(const double *a, const double *b) {
    return (Eight::load(a) * Eight::load(b) - Eight(1.0)).sum();
}

} // namespace RGSAFEMATH_LANES_NAME
} // namespace each
