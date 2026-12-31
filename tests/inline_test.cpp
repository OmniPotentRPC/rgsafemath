// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Rohit Goswami

// The inline scalar functions of rgsafemath.hpp against the library functions
// with the same definition.

#include <rgsafemath.hpp>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>

#define CHECK(cond)                                                                                \
    do {                                                                                           \
        if (!(cond)) {                                                                             \
            std::fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #cond);                        \
            return false;                                                                          \
        }                                                                                          \
    } while (0)

namespace {

constexpr double kInf = std::numeric_limits<double>::infinity();
constexpr double kNan = std::numeric_limits<double>::quiet_NaN();

// The bits, with any two values that are not a number taken as equal.
bool same(double a, double b) {
    return (std::isnan(a) && std::isnan(b)) || std::memcmp(&a, &b, sizeof(a)) == 0;
}

struct Draw {
    std::uint64_t state = 20261229;
    std::uint64_t bits() { return state = state * 6364136223846793005ULL + 1442695040888963407ULL; }
    double operator()(double scale) {
        return scale * (static_cast<double>(bits() >> 11) * 0x1p-52 - 1.0);
    }
    // Any exponent, with special values among them.
    double any() {
        const std::uint64_t raw = bits() ^ (bits() >> 32);
        double v = 0.0;
        std::memcpy(&v, &raw, sizeof(v));
        return v;
    }
};

const double kEdges[] = {0.0,
                         0.5,
                         1.0,
                         1.5,
                         2.5,
                         3.5,
                         0.49999999999999994,
                         0.50000000000000011,
                         0x1p51,
                         0x1p51 + 0.5,
                         0x1p52 - 0.5,
                         0x1p52,
                         0x1p52 + 1.0,
                         0x1p53,
                         1e300,
                         5e-324,
                         0x1p-1022,
                         std::numeric_limits<double>::max(),
                         kInf,
                         kNan};

bool whole_numbers(double x) {
    CHECK(same(rgsafemath::ceil_inline(x), std::ceil(x)));
    CHECK(same(rgsafemath::trunc_inline(x), std::trunc(x)));
    CHECK(same(rgsafemath::rint_inline(x), std::rint(x)));
    // The value, without the sign of a zero.
    CHECK(same(rgsafemath::floor_inline(x) + 0.0, std::floor(x) + 0.0));
    CHECK(same(rgsafemath::round_inline(x) + 0.0, std::round(x) + 0.0));
    if (std::fabs(x) < 0x1p52)
        CHECK(rgsafemath::round_below_2p52_inline(x) == std::round(x));
    if (std::isfinite(x)) {
        int exponent = 0;
        std::frexp(x, &exponent);
        CHECK(rgsafemath::frexp_exponent_inline(x) == exponent);
    }
    for (const int by : {0, 1, -1, 53, -53, 600, -600, 1100, -1100, 2200, -2200})
        CHECK(same(rgsafemath::ldexp_inline(x, by), std::ldexp(x, by)));
    return true;
}

bool rests(double x, double y) {
    CHECK(same(rgsafemath::fmod_inline(x, y), std::fmod(x, y)));
    CHECK(same(rgsafemath::remainder_inline(x, y), std::remainder(x, y)));
    return true;
}

bool rounding(Draw &draw) {
    for (const double x : kEdges) {
        CHECK(whole_numbers(x) && whole_numbers(-x));
        for (const double y : kEdges)
            CHECK(rests(x, y) && rests(-x, y) && rests(x, -y) && rests(-x, -y));
    }
    for (int turn = 0; turn < 200000; ++turn) {
        const double near = draw(20.0), far = draw(0x1p53);
        CHECK(whole_numbers(near) && whole_numbers(far) && whole_numbers(draw.any()));
        CHECK(whole_numbers(std::floor(near) + 0.5));
        const double step = draw(3.0);
        CHECK(rests(near, step) && rests(far, step) && rests(draw.any(), draw.any()));
        // Multiples and half multiples of the step, one unit in the last place to each side.
        const double many = std::floor(std::fabs(near) * 40.0);
        for (const double at : {many * step, (many + 0.5) * step})
            CHECK(rests(at, step) && rests(std::nextafter(at, kInf), step) &&
                  rests(std::nextafter(at, -kInf), step));
    }
    return true;
}

} // namespace

int main() {
    Draw draw;
    return rounding(draw) ? 0 : 1;
}
