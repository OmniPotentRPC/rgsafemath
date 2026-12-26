// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Rohit Goswami

#include <rgsafemath_scalar.hpp>

#include <cmath>
#include <cstdio>
#include <limits>

namespace {
bool check(double x) {
    const double y = rgsafemath::exp_table(x);
    const double ref = static_cast<double>(std::exp(static_cast<long double>(x)));
    if (y == ref) return true;
    if (!std::isfinite(y) || !std::isfinite(ref) || std::nextafter(ref, y) != y) {
        std::fprintf(stderr, "exp_table(%a) = %a, reference %a\n", x, y, ref);
        return false;
    }
    return true;
}
}  // namespace

int main() {
    using rgsafemath::exp_table;
    constexpr double inf = std::numeric_limits<double>::infinity();
    if (exp_table(0.0) != 1.0 || exp_table(-0.0) != 1.0 || exp_table(inf) != inf ||
        exp_table(-inf) != 0.0 || std::signbit(exp_table(-inf)) ||
        !std::isnan(exp_table(std::numeric_limits<double>::quiet_NaN()))) return 1;

    // A covariance argument at which the table and correctly rounded
    // paths differ by one bit pins the evaluation order.
    if (exp_table(-0x1.76f430bff393ep+8) != 0x1.0a1dc2ece362ep-541) return 2;
    const double edges[] = {-745.13321910194110842, -708.3964185322641, -512.0,
                            -0x1p-54, 0x1p-54, 512.0, 709.782712893383973096};
    for (double edge : edges)
        if (!check(std::nextafter(edge, -inf)) || !check(edge) ||
            !check(std::nextafter(edge, inf))) return 3;

    for (int i = -746 * 128; i <= 710 * 128; ++i)
        if (!check(static_cast<double>(i) / 128.0)) return 4;
    int calls = 0;
    const auto fused = [&calls](double a, double b, double c) {
        ++calls;
        return std::fma(a, b, c);
    };
    const double scales[] = {-720.0, 1.0, 700.0};
    for (double x : scales)
        if (exp_table(x, fused) != exp_table(x)) return 5;
    return calls == 3 ? 0 : 6;
}
