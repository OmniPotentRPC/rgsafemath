// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Rohit Goswami

// The inline scalar functions of rgsafemath.hpp against the library functions
// with the same definition, and the error-free products and sums against
// integers.

#include <rgsafemath.hpp>
#include <rgsafemath_lanes.hpp>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <initializer_list>
#include <limits>

#define CHECK(cond)                                                                                \
    do {                                                                                           \
        if (!(cond)) {                                                                             \
            std::fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #cond);                        \
            return false;                                                                          \
        }                                                                                          \
    } while (0)

namespace {

__extension__ typedef __int128 Wide;

constexpr double kInf = std::numeric_limits<double>::infinity();
constexpr double kNan = std::numeric_limits<double>::quiet_NaN();

// The bits, with any two values that are not a number taken as equal.
bool same(double a, double b) {
    return (std::isnan(a) && std::isnan(b)) || std::memcmp(&a, &b, sizeof(a)) == 0;
}
double apart(double x) {
    volatile double v = x;
    return v;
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
    double whole(int size) {
        const std::uint64_t raw = bits();
        const double v = static_cast<double>(raw >> (64 - size));
        return raw & 1u ? -v : v;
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
                         0.99999999999999989,
                         1.4999999999999998,
                         1.5000000000000002,
                         2.4999999999999996,
                         2.5000000000000004,
                         0x1p51 - 0.5,
                         0x1p51 - 0.25,
                         0x1p51,
                         0x1p51 + 0.5,
                         0x1p51 + 1.5,
                         0x1p52 - 1.5,
                         0x1p52 - 1.0,
                         0x1p52 - 0.5,
                         0x1p52,
                         0x1p52 + 1.0,
                         0x1p53 - 1.0,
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
    CHECK(same(rgsafemath::round_inline(x), std::round(x)));
    // These two give +0 for a zero of either sign.
    CHECK(same(rgsafemath::floor_inline(x), std::floor(x) + 0.0));
    if (std::fabs(x) < 0x1p52)
        CHECK(same(rgsafemath::round_below_2p52_inline(x), std::round(x) + 0.0));
    if (x >= 0.0)
        CHECK(same(rgsafemath::sqrt_inline(x), std::sqrt(x)));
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
        const double period = 1.0 + std::fabs(step);
        const double d = rgsafemath::nearest_period_inline(near, period);
        CHECK(std::fabs(d) <= 0.5 * period * (1.0 + 0x1p-48));
        CHECK(std::fabs(std::remainder(near - d, period)) <= 0x1p-46);
    }
    return true;
}

// Each function is on its own, with arguments that nothing else reads. The compiler can fuse a
// product only where no other use of it is left.
#define ALONE __attribute__((noinline)) static
namespace products {
ALONE rgsafemath::EftPair sum_after(double a, double b, double c) {
    return rgsafemath::two_sum_inline(a * b, c);
}
ALONE rgsafemath::EftPair sum_before(double a, double b, double c) {
    return rgsafemath::two_sum_inline(c, a * b);
}
ALONE double round(double a, double b) { return rgsafemath::round_inline(a * b); }
ALONE double round_square(double a) { return rgsafemath::round_inline(a * a); }
ALONE double round_below(double a, double b) {
    return rgsafemath::round_below_2p52_inline(rgsafemath::rounded_inline(a * b));
}
ALONE double rint(double a, double b) { return rgsafemath::rint_inline(a * b); }
ALONE double floor(double a, double b) { return rgsafemath::floor_inline(a * b); }
ALONE double nearest(double d, double period) {
    return rgsafemath::nearest_period_inline(d, period);
}
ALONE double nearest_of(double a, double b, double period) {
    return rgsafemath::nearest_period_inline(a * b, period);
}

// The macros of the file do not show the fused instructions of these functions.
#if defined(__x86_64__) && defined(__GNUC__)
#define FUSING __attribute__((noinline, target("fma"))) static
FUSING rgsafemath::EftPair fusing_sum_after(double a, double b, double c) {
    return rgsafemath::two_sum_inline(a * b, c);
}
FUSING rgsafemath::EftPair fusing_sum_before(double a, double b, double c) {
    return rgsafemath::two_sum_inline(c, a * b);
}
FUSING rgsafemath::EftPair fusing_sum_wide(double a, double b, double c) {
    return rgsafemath::detail::two_sum_wide(a * b, c);
}
FUSING double fusing_even(double a, double b) {
    return rgsafemath::detail::nearest_even_small(a * b);
}
#if !defined(__SSE4_1__) // with it nearest_period_inline has a barrier only where the file can fuse
FUSING double fusing_nearest(double a, double b, double period) {
    return rgsafemath::nearest_period_inline(a * b, period);
}
#endif
#endif
} // namespace products

// A product of the caller or of the function rounds before it enters a sum.
bool products_round(Draw &draw) {
    for (int turn = 0; turn < 20000; ++turn) {
        const double a = draw(9.0), b = draw(9.0), c = draw(9.0);
        const double p = apart(a * b), square = apart(c * c);
        const auto want = rgsafemath::two_sum_inline(p, c);
        const auto after = products::sum_after(a, b, c), before = products::sum_before(a, b, c);
        CHECK(same(after.hi, want.hi) && same(after.lo, want.lo));
        CHECK(same(before.hi, want.hi) && same(before.lo, want.lo));

        // The double nearest to m / 5 times five is a half in binary64 and just beside it
        // without the rounding.
        const double fifth = (2.0 * draw.whole(8) + 1.0) / 10.0, half = apart(fifth * 5.0);
        CHECK(same(products::round(fifth, 5.0), std::round(half)));
        CHECK(same(products::round_below(fifth, 5.0), std::round(half) + 0.0));
        CHECK(same(products::rint(fifth, 5.0), std::rint(half)));
        CHECK(same(products::floor(a, b), std::floor(p) + 0.0));
        CHECK(same(products::round_square(c), std::round(square)));

        const double period = 1.0 + std::fabs(draw(3.0));
        const auto wrapped = [period](double d) {
            return apart(d - apart(period * std::floor(apart(d / period) + 0.5)));
        };
        CHECK(same(products::nearest(p, period), wrapped(p)));
        CHECK(same(products::nearest_of(a, b, period), wrapped(p)));

#if defined(__x86_64__) && defined(__GNUC__)
        if (__builtin_cpu_supports("fma")) {
            for (const auto &got :
                 {products::fusing_sum_after(a, b, c), products::fusing_sum_before(a, b, c),
                  products::fusing_sum_wide(a, b, c)})
                CHECK(same(got.hi, want.hi) && same(got.lo, want.lo));
            CHECK(products::fusing_even(fifth, 5.0) == std::nearbyint(half));
#if !defined(__SSE4_1__)
            CHECK(same(products::fusing_nearest(a, b, period), wrapped(p)));
#endif
        }
#endif
    }
    return true;
}

// The scalar wrap has the bits of the pair loop in a straight cell.
bool lanes_agree(Draw &draw) {
    constexpr int n = 61;
    for (int turn = 0; turn < 500; ++turn) {
        const double edge[3] = {4.0 + std::fabs(draw(9.0)), 4.0 + std::fabs(draw(9.0)),
                                4.0 + std::fabs(draw(9.0))};
        const rgsafemath::lanes::Cell cell = {edge[0], edge[1], edge[2], false, 0.0,
                                              0.0,     0.0,     0.0,     0.0,   0.0};
        double at[3], to[3][n], d[3][n], square[n];
        for (int k = 0; k < 3; ++k) {
            at[k] = draw(20.0);
            for (double &v : to[k]) v = draw(20.0);
        }
        rgsafemath::lanes::wrap(cell, at[0], at[1], at[2], to[0], to[1], to[2], n, d[0], d[1], d[2],
                                square);
        for (int i = 0; i < n; ++i) {
            for (int k = 0; k < 3; ++k)
                CHECK(same(products::nearest(at[k] - to[k][i], edge[k]), d[k][i]));
        }
    }
    return true;
}

bool exact(Draw &draw) {
    for (int turn = 0; turn < 200000; ++turn) {
        const double a = draw.whole(53), b = draw.whole(53);
        const rgsafemath::SplitParts as = rgsafemath::split_inline(a),
                                     bs = rgsafemath::split_inline(b);
        CHECK(as.hi + as.lo == a);
        // Each part has at most 26 bits, so products of parts have no rounding error.
        for (const double p : {as.hi, as.lo}) {
            int exponent = 0;
            const double most = std::ldexp(std::frexp(p, &exponent), 26);
            CHECK(most == std::trunc(most));
        }
        const auto product = rgsafemath::two_prod_split_inline(a, as, b, bs);
        CHECK(product.hi == apart(a * b));
        CHECK(static_cast<Wide>(product.hi) + static_cast<Wide>(product.lo) ==
              static_cast<Wide>(a) * static_cast<Wide>(b));
        const double c = std::ldexp(b, static_cast<int>(draw.bits() >> 59));
        const auto sum = rgsafemath::two_sum_rounded(a, c);
        CHECK(sum.hi == apart(a + c));
        CHECK(static_cast<Wide>(sum.hi) + static_cast<Wide>(sum.lo) ==
              static_cast<Wide>(a) + static_cast<Wide>(c));
        const double x = draw(3.0), y = draw(3.0), z = draw(3.0);
        CHECK(apart(rgsafemath::rounded_inline(x * y) + z) == apart(apart(x * y) + z));
    }
    return true;
}

template <int N> bool fixed(Draw &draw) {
    double x[N], y[N];
    Wide want = 0;
    for (int k = 0; k < N; ++k) {
        x[k] = draw.whole(20);
        y[k] = draw.whole(20);
        want += static_cast<Wide>(x[k]) * static_cast<Wide>(y[k]);
    }
    return rgsafemath::dot_fixed<N>(x, y) == static_cast<double>(want);
}

bool sums(Draw &draw) {
    for (int turn = 0; turn < 2000; ++turn) {
        CHECK(fixed<1>(draw) && fixed<2>(draw) && fixed<3>(draw) && fixed<4>(draw) &&
              fixed<7>(draw) && fixed<16>(draw) && fixed<49>(draw));
        double a[22], b[22];
        for (int k = 0; k < 22; ++k) {
            a[k] = draw(1.0);
            b[k] = draw(1.0);
        }
        for (std::size_t n = 0; n <= 11; ++n) {
            double sum = 0.0;
            long double re = 0.0L, im = 0.0L, size = 0.0L;
            for (std::size_t k = 0; k < n; ++k) sum = apart(sum + a[k]);
            CHECK(rgsafemath::sum_plain(a, n) == sum);
            for (std::size_t k = 0; k < n; ++k) {
                const long double ar = a[2 * k], ai = a[2 * k + 1], br = b[2 * k],
                                  bi = b[2 * k + 1];
                re += ar * br + ai * bi;
                im += ai * br - ar * bi;
                size += std::fabs(ar * br) + std::fabs(ai * bi) + std::fabs(ai * br) +
                        std::fabs(ar * bi);
            }
            const auto out = rgsafemath::hermitian_plain(a, b, n);
            const long double bound = 24.0L * 0x1p-53L * size;
            CHECK(std::fabs(out.re - re) <= bound && std::fabs(out.im - im) <= bound);
            CHECK(std::fabs(out.size_re + out.size_im - size) <= bound);
            CHECK(std::fabs(rgsafemath::dot_plain(a, b, 2 * n) - re) <= bound);
            double plain = 0.0;
            for (std::size_t k = 0; k < 2 * n; ++k) plain = apart(plain + apart(a[k] * b[k]));
            CHECK(same(rgsafemath::dot_plain(a, b, 2 * n), plain) && same(out.re, plain));
            double across = 0.0, size_re = 0.0, size_im = 0.0;
            for (std::size_t k = 0; k < 2 * n; k += 2) {
                const double ir = apart(a[k + 1] * b[k]), ri = apart(a[k] * b[k + 1]);
                const double rr = apart(a[k] * b[k]), ii = apart(a[k + 1] * b[k + 1]);
                across = apart(apart(across + ir) - ri);
                size_re = apart(size_re + apart(std::fabs(rr) + std::fabs(ii)));
                size_im = apart(size_im + apart(std::fabs(ir) + std::fabs(ri)));
            }
            CHECK(same(out.im, across) && same(out.size_re, size_re));
            CHECK(same(out.size_im, size_im));
            CHECK(same(out.square_a, rgsafemath::dot_plain(a, a, 2 * n)));
            CHECK(same(out.square_b, rgsafemath::dot_plain(b, b, 2 * n)));
        }
    }
    return true;
}

} // namespace

int main() {
#if defined(__FMA__) && defined(__x86_64__)
    // One build of this file has the instruction in all of its code.
    if (!__builtin_cpu_supports("fma")) return 77;
#endif
    Draw draw;
    return rounding(draw) && products_round(draw) && lanes_agree(draw) && exact(draw) && sums(draw)
               ? 0
               : 1;
}
