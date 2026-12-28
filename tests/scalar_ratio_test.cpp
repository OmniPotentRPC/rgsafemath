// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Rohit Goswami

#include <rgsafemath_scalar.hpp>

#include <cmath>
#include <cstdio>
#include <limits>

int main() {
    using rgsafemath::square_over;
    constexpr double inf = std::numeric_limits<double>::infinity();
    constexpr double max = std::numeric_limits<double>::max();
    constexpr double tiny = std::numeric_limits<double>::denorm_min();
    if (square_over(max, max) != max || square_over(-tiny, tiny) != tiny ||
        square_over(-max, -max) != -max || square_over(tiny, -tiny) != -tiny) return 1;
    if (!std::isnan(square_over(0.0, 0.0)) || !std::isnan(square_over(inf, inf)) ||
        square_over(tiny, -0.0) != -inf || square_over(max, inf) != 0.0 ||
        !std::signbit(square_over(-0.0, -1.0)) || std::signbit(square_over(-0.0, 1.0))) return 2;

    // A binary power has an exact square and quotient at any exponent.
    const int exponents[] = {-1074, -1022, -511, -1, 0, 1, 512, 1023};
    for (int i = -1074; i <= 1023; ++i) {
        const double x = std::ldexp(1.0, i);
        for (int j : exponents) {
            const double weight = std::ldexp(1.0, j);
            const double expected = std::ldexp(1.0, 2 * i - j);
            if (square_over(x, weight) != expected || square_over(-x, -weight) != -expected) {
                std::fprintf(stderr, "wrong square_over(%a, %a), expected %a\n", x, weight, expected);
                return 3;
            }
        }
    }
    return 0;
}
