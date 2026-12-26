// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Rohit Goswami

#include <rgsafemath_log.hpp>

#include <cmath>
#include <cstdio>
#include <limits>

namespace {
bool check(double x) {
    const double y = rgsafemath::log_table(x);
    const double ref = static_cast<double>(std::log(static_cast<long double>(x)));
    if (y == ref || (std::isfinite(y) && std::nextafter(ref, y) == y)) return true;
    std::fprintf(stderr, "log_table(%a) = %a, reference %a\n", x, y, ref);
    return false;
}
}  // namespace

int main() {
    using rgsafemath::log_table;
    constexpr double inf = std::numeric_limits<double>::infinity();
    if (log_table(1.0) != 0.0 || std::signbit(log_table(1.0)) ||
        log_table(0.0) != -inf || log_table(-0.0) != -inf ||
        log_table(inf) != inf || !std::isnan(log_table(-inf)) ||
        !std::isnan(log_table(-1.0)) ||
        !std::isnan(log_table(std::numeric_limits<double>::quiet_NaN()))) return 1;

    const double edges[] = {0x1p-1022, 1.0 - 0x1p-4, 1.0, 1.0 + 0x1.09p-4};
    for (double x : edges)
        if (!check(std::nextafter(x, 0.0)) || !check(x) || !check(std::nextafter(x, inf))) return 2;
    if (!check(std::numeric_limits<double>::denorm_min()) ||
        !check(std::numeric_limits<double>::max())) return 3;

    // Probe the edges and interiors of the table across the exponent range.
    for (int exponent = -1074; exponent <= 1023; exponent += 7)
        for (int step = 0; step < 512; ++step) {
            const double x = std::ldexp(1.0 + step / 512.0, exponent);
            if (!check(x)) return 4;
        }
    return 0;
}
