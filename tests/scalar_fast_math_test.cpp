// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Rohit Goswami
//
// Compiled without fast-math flags, with -ffast-math, and with
// -funsafe-math-optimizations only. All three have to give the same bits.
// The compiler may fold isnan, isinf and comparisons with infinity, so every
// check compares integer bits.

#include <rgsafemath_exact.hpp>
#include <rgsafemath_log.hpp>

#include <array>
#include <cinttypes>
#include <cstdint>
#include <cstdio>
#include <cstring>

#define CHECK(condition) do { if (!(condition)) { \
    std::fprintf(stderr, "%d: %s\n", __LINE__, #condition); return 1; \
} } while (false)

namespace {
using u64 = std::uint64_t;
constexpr u64 inf = 0x7ff0000000000000;
constexpr u64 sign = 0x8000000000000000;
constexpr u64 big = 0x7fefffffffffffff;

// The volatile variables hide the values from the compiler. Clang assumes that
// no argument or result of a function is infinite or NaN.
u64 bits(double x) {
    u64 u;
    std::memcpy(&u, &x, sizeof(u));
    volatile u64 hidden = u;
    return hidden;
}

double number(u64 u) {
    volatile u64 hidden = u;
    const u64 v = hidden;
    double x;
    std::memcpy(&x, &v, sizeof(x));
    return x;
}

bool nan(double x) { return (bits(x) & ~sign) > inf; }

template <class Sum>
double reduce(const Sum& a, const Sum& b) {
    std::array<std::int64_t, Sum::kReductionWords> x{}, y{};
    a.packReduction(x.data());
    b.packReduction(y.data());
    for (std::size_t i = 0; i < x.size(); ++i) x[i] += y[i];
    Sum sum;
    sum.assignReduction(x.data());
    return sum.value();
}
}  // namespace

int main() {
    using namespace rgsafemath;
    struct Case { u64 x, result; };
    const double negative = number(sign | bits(1.0));

    // Expected bits come from a build without fast-math flags.
    for (const auto& c : {
             Case{0xc000000000000000, 0x3fc152aaa3bf81cc},  // -2
             Case{0x3ff0000000000000, 0x4005bf0a8b145769},  // 1
             Case{0x3fb999999999999a, 0x3ff1aec7b35a00d4},  // 0.1
             Case{0xbe10000000000000, 0x3fefffffff800000},  // -9.31323e-10
             Case{0x4082c40000000000, 0x76143ab129a8811a},  // 600.5
             Case{0xc085e20000000000, 0x00caf5fe9a485c8e},  // -700.25
             Case{0xc086cfd5ffc637e7, 0x00000000001d15c8},  // -729.979
             Case{0xc08748cccccccccd, 0x0000000000000001},  // -745.1
             Case{inf, inf}, Case{sign | inf, 0}, Case{big, inf}, Case{sign | big, 0},
             Case{0, 0x3ff0000000000000}}) {
        const u64 result = bits(exp_table(number(c.x)));
        std::printf("exp_table(%016" PRIx64 ") = %016" PRIx64 "\n", c.x, result);
        CHECK(result == c.result);
    }
    for (const auto& c : {
             Case{0x4000000000000000, 0x3fe62e42fefa39ef},  // 2
             Case{0x3ff0100000000000, 0x3f6ff00aa2b10bc0},  // 1.00391
             Case{0x3fef000000000000, 0xbfa0415d89e74444},  // 0.96875
             Case{0x7e37e43c8800759c, 0x4085963447f87fb5},  // 1e+300
             Case{0x0000000000004000, 0xc086f5e359f105f9},  // 8.09477e-320
             Case{0x3fd3333333333333, 0xbff34378fcbda721},  // 0.3
             Case{inf, inf}, Case{0, sign | inf}, Case{sign, sign | inf}})
        CHECK(bits(log_table(number(c.x))) == c.result);
    for (const auto& c : {
             Case{0xbfe0000000000000, 0xbfe62e42fefa39ef},  // -0.5
             Case{0x3d70000000000000, 0x3d6ffffffffff000},  // 9.09495e-13
             Case{0x3f9eb851eb851eb8, 0x3f9e44a9a3bed663},  // 0.03
             Case{0xbfa47ae147ae147b, 0xbfa4e69ed6d80eae},  // -0.04
             Case{0x3ffb333333333333, 0x3fefc8b7f138bde9},  // 1.7
             Case{0x43abc16d674ec800, 0x4044b927f32bffb8},  // 1e+18
             Case{inf, inf}, Case{sign | bits(1.0), sign | inf}, Case{sign, sign}})
        CHECK(bits(log1p_table(number(c.x))) == c.result);
    const double quiet = number(inf | 1);
    CHECK(nan(exp_table(quiet)) && nan(log_table(quiet)) && nan(log1p_table(quiet)));
    CHECK(nan(log_table(negative)) && nan(log1p_table(number(sign | inf))));

    // The square overflows or underflows, the weighted square does not.
    CHECK(bits(square_over(number(bits(0x1p600)), number(bits(0x1p1000)))) == bits(0x1p200));
    CHECK(bits(square_over(number(bits(0x1p-600)), number(bits(0x1p-1000)))) == bits(0x1p-200));

    ExactSum one, two;
    one.add(number(bits(1.0)));
    two.add(number(bits(0x1p-60)));
    CHECK(bits(reduce(one, two)) == bits(1.0));
    two.add(negative);
    CHECK(bits(reduce(one, two)) == bits(0x1p-60));
    CHECK(bits(one.nonfinite()) == 0);

    ExactSum plus, minus, invalid, product, triple, square, overflow;
    plus.add(number(inf));
    minus.add(number(sign | inf));
    invalid.add(quiet);
    product.addProduct(number(inf), number(0));
    triple.addTripleProduct(number(inf), negative, number(bits(2.0)));
    square.addSquare(number(sign | inf), true);
    overflow.add(number(big));
    overflow.add(number(big));
    CHECK(bits(plus.value()) == inf && bits(reduce(one, plus)) == inf);
    CHECK(bits(minus.value()) == (sign | inf) && bits(reduce(minus, one)) == (sign | inf));
    CHECK(bits(triple.value()) == (sign | inf) && bits(square.value()) == (sign | inf));
    CHECK(bits(overflow.value()) == inf && bits(reduce(overflow, one)) == inf);
    CHECK(nan(invalid.value()) && nan(product.value()));
    CHECK(nan(reduce(one, invalid)) && nan(reduce(plus, minus)));
    plus.merge(minus);
    CHECK(nan(plus.value()) && nan(plus.nonfinite()));
    plus.setNonfinite(number(sign | inf));
    CHECK(bits(plus.nonfinite()) == (sign | inf));
    plus.setNonfinite(0.0);
    CHECK(bits(plus.value()) == 0);

    const auto dot = [](double a, double b, double c, double d) {
        const double u[] = {a, c}, v[] = {b, d};
        return portable::repro_dot(u, v, 2);
    };
    const double unit = number(bits(1.0));
    CHECK(nan(dot(quiet, unit, unit, unit)) && nan(dot(number(inf), number(0), unit, unit)));
    CHECK(nan(dot(number(inf), unit, number(sign | inf), unit)));
    CHECK(bits(dot(number(sign | inf), unit, unit, unit)) == (sign | inf));
    CHECK(bits(dot(number(big), number(big), unit, unit)) == inf);

    // The products nearly cancel, so the total is lost if the compiler drops
    // one rounding error of the certified path.
    std::array<double, 12> x{}, y{};
    u64 state = 1;
    const auto next = [&state] {
        state = state * 6364136223846793005u + 1442695040888963407u;
        return number(bits(1.0) | state >> 12);
    };
    for (int i = 0; i < 1000; ++i) {
        portable::ReproAcc exact;
        for (std::size_t k = 0; k < x.size(); ++k) {
            x[k] = k % 2 ? -x[k - 1] : next();
            y[k] = k % 2 ? y[k - 1] * number(0x3fefffffffffff00) : next();
            exact.add_prod(x[k], y[k]);
        }
        CHECK(bits(portable::repro_dot(x.data(), y.data(), x.size())) == bits(exact.finalize()));
    }
    return 0;
}
