// MIT License -- Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>
#include "rgsafemath.hpp"
#include "rgsafemath_dlpack.h"
#include "rgsafemath_eigen.hpp"

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <limits>
#include <optional>
#include <stdexcept>
#include <vector>

#define CHECK(cond)                                                               \
    do {                                                                          \
        if (!(cond)) {                                                            \
            std::cerr << "CHECK failed at " << __FILE__ << ":" << __LINE__        \
                      << ": " << #cond << "\n";                                   \
            return EXIT_FAILURE;                                                  \
        }                                                                         \
    } while (0)

template <typename Fn>
static bool threw_gev(Fn fn, bool runtime) {
    try {
        fn();
    } catch (const std::runtime_error &) {
        return runtime;
    } catch (const std::invalid_argument &) {
        return !runtime;
    }
    return false;
}

static int check_binary128_short_sqrt() {
    rgsafemath_binary128_t in[4] = {
        {3, 0},
        {1, 0x10000ULL},
        {1, 0},
        {0, 0x4001000000000000ULL},
    };
    const uint64_t near_lo[4] = {0xa73b25742d7078b8ULL, 0x80000000ULL, 0, 0};
    const uint64_t near_hi[4] = {
        0x1fc8bb67ae8584caULL, 0x1ff0000000000000ULL, 0x1fc8000000000000ULL, 0x4000000000000000ULL,
    };
    const uint64_t tz_lo[4] = {0xa73b25742d7078b8ULL, 0x7fffffffULL, 0, 0};
    const uint64_t tz_hi[4] = {
        0x1fc8bb67ae8584caULL, 0x1ff0000000000000ULL, 0x1fc8000000000000ULL, 0x4000000000000000ULL,
    };
    for (int i = 0; i < 4; ++i) {
        rgsafemath_binary128_t got{};
        CHECK(rgsafemath_binary128_sqrt(&in[i], &got) == RGSAFEMATH_OK);
        CHECK(got.lo == near_lo[i] && got.hi == near_hi[i]);
    }
    rgsafemath_binary128_t out[4]{};
    CHECK(rgsafemath_binary128_sqrt_slice(in, out, 4, nullptr) == RGSAFEMATH_OK);
    for (int i = 0; i < 4; ++i) {
        CHECK(out[i].lo == near_lo[i] && out[i].hi == near_hi[i]);
    }
    rgsafemath_binary128_opts_t opts{};
    opts.arith = 2;
    opts.threads = 4;
    opts.tier = 1;
    CHECK(rgsafemath_binary128_sqrt_slice(in, out, 4, &opts) == RGSAFEMATH_OK);
    for (int i = 0; i < 4; ++i) {
        CHECK(out[i].lo == tz_lo[i] && out[i].hi == tz_hi[i]);
    }
    return EXIT_SUCCESS;
}

// floor_inline and round_inline against the C library around every integer and
// half integer they can meet, and on random bits.
int check_inline_rounding() {
    const double inf = std::numeric_limits<double>::infinity();
    std::vector<double> xs = {0.0, 5e-324, 2.2250738585072014e-308, inf,
                              std::numeric_limits<double>::max(), 0.49999999999999994};
    for (int e = -3; e <= 54; ++e) {
        const double base = std::ldexp(1.0, e);
        for (const double step : {-1.0, -0.5, 0.0, 0.5, 1.0, 1.5}) {
            xs.push_back(std::fabs(base + step));
            xs.push_back(std::fabs(std::nextafter(base + step, inf)));
            xs.push_back(std::fabs(std::nextafter(base + step, -inf)));
        }
    }
    std::uint64_t state = 0x9e3779b97f4a7c15ULL;
    for (int i = 0; i < 200000; ++i) {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        // Exponents from 2^-60 to 2^60.
        const std::uint64_t bits = (state & 0xfffffffffffffULL) | ((963 + (state >> 52) % 121) << 52);
        double x = 0.0;
        std::memcpy(&x, &bits, sizeof(x));
        xs.push_back(x);
    }
    for (const double size : xs) {
        for (const double x : {size, -size}) {
            CHECK(rgsafemath::floor_inline(x) == std::floor(x));
            CHECK(rgsafemath::round_inline(x) == std::round(x));
            CHECK(std::signbit(rgsafemath::round_inline(x)) == std::signbit(std::round(x)));
        }
    }
    const double nan = std::numeric_limits<double>::quiet_NaN();
    CHECK(std::isnan(rgsafemath::floor_inline(nan)) && std::isnan(rgsafemath::round_inline(nan)));
    return EXIT_SUCCESS;
}

int check_scalar_atan2() {
    const double inf = std::numeric_limits<double>::infinity();
    const std::vector<double> parts = {0.0,  -0.0, 1.0,    -1.0,  0.3, -2.5, 1e-300,
                                       -1e-300, 1e300, 5e-324, inf, -inf, 7.0, -1e17};
    for (const double y : parts) {
        for (const double x : parts) {
            const double one = rgsafemath::atan2_certified(y, x);
            double slice = 0.0;
            rgsafemath::atan2_certified_slice(&y, &x, &slice, 1);
            CHECK(std::memcmp(&one, &slice, sizeof(one)) == 0);
            CHECK(std::fabs(one - std::atan2(y, x)) <= 4e-16 * std::fabs(one));
        }
    }
    return EXIT_SUCCESS;
}

// A turned frame gives its rotation back, and a mirrored one a proper rotation.
int check_frame_rotation() {
    const double turn[3][3] = {{2.0 / 3, -1.0 / 3, 2.0 / 3}, {2.0 / 3, 2.0 / 3, -1.0 / 3}, {-1.0 / 3, 2.0 / 3, 2.0 / 3}};
    const double frame[4][3] = {{1.0, 0.5, -0.25}, {-0.75, 1.5, 0.5}, {0.25, -1.0, 2.0}, {-0.5, -1.0, -2.25}};
    for (const double mirror : {1.0, -1.0}) {
        double h[3][3] = {}, squares = 0.0;
        for (const auto &b : frame) {
            for (int j = 0; j < 3; ++j) {
                double a = 0.0;
                for (int k = 0; k < 3; ++k) a += mirror * b[k] * turn[k][j];
                for (int k = 0; k < 3; ++k) h[j][k] += a * b[k];
                squares += b[j] * b[j];
            }
        }
        const rgsafemath::FrameAlign fit = rgsafemath::frame_kabsch_rotation(h);
        const auto &r = fit.rotation;
        const double determinant = r[0][0] * (r[1][1] * r[2][2] - r[1][2] * r[2][1]) -
                                   r[0][1] * (r[1][0] * r[2][2] - r[1][2] * r[2][0]) +
                                   r[0][2] * (r[1][0] * r[2][1] - r[1][1] * r[2][0]);
        CHECK(std::fabs(determinant - 1.0) <= 1e-15 * 8);
        double trace = 0.0;
        for (int j = 0; j < 3; ++j) {
            for (int k = 0; k < 3; ++k) {
                trace += h[j][k] * r[k][j];
                if (mirror > 0.0) CHECK(std::fabs(r[j][k] - turn[j][k]) <= 1e-15 * 8);
            }
        }
        CHECK(std::fabs(trace - fit.lambda) <= 1e-14 * squares);
        CHECK(mirror > 0.0 ? std::fabs(fit.lambda - squares) <= 1e-14 * squares : fit.lambda < squares);
    }
    return EXIT_SUCCESS;
}

int main() {
    CHECK(check_frame_rotation() == EXIT_SUCCESS);
    CHECK(rgsafemath::verify_no_fp_contraction());

    const std::vector<double> xs = {1.0e16, 1.0, -1.0e16, 2.0};
    const std::vector<double> ys = {1.0, 3.0, 1.0, 2.0};

    CHECK(rgsafemath::sum2(xs) == 3.0);
    CHECK(rgsafemath::dot2(xs, ys) == 7.0);

    // Inline header-only Sum2 under -O3 / -ffp-contract=fast guard
    rgsafemath::Sum2 acc;
    for (double v : xs) {
        acc.add(v);
    }
    CHECK(acc.value() == 3.0);

    // A sum that is not finite is that of plain arithmetic, also where the header adds inline.
    {
        const double inf = std::numeric_limits<double>::infinity();
        const double most = std::numeric_limits<double>::max();
        for (std::size_t n = 1; n <= 40; ++n) {
            for (std::size_t i = 0; i < n; ++i) {
                std::vector<double> x(n, 1.0);
                const std::vector<double> ones(n, 1.0);
                for (const double special : {inf, -inf, most}) {
                    std::vector<double> y(n, 2.0);
                    x[i] = special;
                    const double want = special == most ? inf : special;
                    CHECK(rgsafemath::dot2(x, y) == want);
                    rgsafemath::Sum2 left, right, products;
                    for (std::size_t k = 0; k < n; ++k) {
                        (k < n / 2 ? left : right).add(x[k]);
                        products.add_prod(x[k], y[k]);
                    }
                    left.merge(right);
                    CHECK(left.value() == rgsafemath::sum2(x) && left.value() == special + (n > 1 ? 1.0 : 0.0));
                    CHECK(products.value() == want);
                }
                x[i] = inf;
                x[(i + 1) % n] = -inf;
                CHECK(n == 1 || (std::isnan(rgsafemath::dot2(x, ones)) && std::isnan(rgsafemath::sum2(x))));
            }
        }
        // Finite factors whose product or sum leaves the range.
        const double large[3] = {most, most, 1.0};
        const double unit[3] = {1.0, 1.0, 1.0};
        CHECK(rgsafemath::dot2(large, unit, 3) == inf && rgsafemath::dot2(large, unit, 2) == inf);
        // Terms, products and running sums that leave the range where the sum does not.
        const double term = -3.5594711432566133e307;
        for (std::size_t n = 2; n <= 40; ++n) {
            for (std::size_t i = 0; i < n; ++i) {
                std::vector<double> x(n, 0.0), half(n), two(n, 512.0);
                const std::vector<double> ones(n, 1.0);
                x[i] = term;
                x[(i + 1) % n] = most;
                if (n > 3) {
                    x[(i + 2) % n] = most;
                    x[(i + 3) % n] = -most;
                }
                for (std::size_t k = 0; k < n; ++k) half[k] = x[k] / 512.0;
                CHECK(rgsafemath::sum2(x) == term + most);
                CHECK(rgsafemath::dot2(x, ones) == term + most);
                CHECK(rgsafemath::dot2(two, half) == term + most);
            }
        }
        for (const double sign : {1.0, -1.0}) {
            for (double other = most; other > 0x1p960; other *= 0.7) {
                const double a = -sign * other, b = sign * most;
                rgsafemath::Sum2 sums, products, left, right;
                for (const double v : {a, b}) {
                    sums.add(v);
                    products.add_prod(v, 1.0);
                }
                left.add(a);
                right.add(b);
                left.merge(right);
                CHECK(sums.value() == a + b && products.value() == a + b && left.value() == a + b);
            }
        }
    }

    auto oz = rgsafemath::ozaki2_dot(xs, ys);
    CHECK(std::fabs(oz.value - 7.0) <= oz.abs_bound);

    const std::vector<double> a = {1.0e16, 1.0, 2.0, 3.0};
    const std::vector<double> b = {1.0, 0.0, -1.0e16, 1.0};
    auto g = rgsafemath::ozaki2_gemm(a.data(), b.data(), 2, 2, 2);
    CHECK(std::fabs(g.value[0]) <= g.abs_bound[0]);
    CHECK(std::fabs(g.value[1] - 1.0) <= g.abs_bound[1]);

    CHECK(std::fabs(rgsafemath::ln_certified(std::exp(1.0)) - 1.0) < 1e-15);
    CHECK(std::fabs(rgsafemath::exp_certified(1.0) - std::exp(1.0)) < 1e-15);
    CHECK(std::fabs(rgsafemath::expm1_certified(1e-12) - 1e-12) < 1e-23);
    CHECK(std::fabs(rgsafemath::atan_certified(1.0) - std::atan(1.0)) < 1e-15);
    CHECK(std::fabs(rgsafemath::asin_certified(0.5) - std::asin(0.5)) < 1e-15);
    CHECK(std::fabs(rgsafemath::acos_certified(0.5) - std::acos(0.5)) < 1e-15);
    CHECK(std::fabs(rgsafemath::atan2_certified(1.0, 1.0) - std::atan2(1.0, 1.0)) < 1e-15);
    if (check_inline_rounding() != EXIT_SUCCESS || check_scalar_atan2() != EXIT_SUCCESS) {
        return EXIT_FAILURE;
    }
    CHECK(std::fabs(rgsafemath::half_minus_atan_over_pi(1.0e8) - 1.0 / (M_PI * 1.0e8)) < 1e-22);

    CHECK(std::fabs(rgsafemath::erfcx_certified(1.0) - 0.42758357615580706) < 1e-15);
    CHECK(std::fabs(rgsafemath::erfc_certified(1.0) - 0.15729920705028513) < 1e-15);
    CHECK(std::fabs(rgsafemath::lambert_w0_certified(1.0) - 0.5671432904097838) < 1e-15);
    CHECK(std::fabs(rgsafemath::phi2_certified(1e-12) - (0.5 + 1e-12 / 6.0)) < 1e-15);
    CHECK(rgsafemath::sinpi_certified(5.0) == 0.0);
    CHECK(rgsafemath::cospi_certified(2.5) == 0.0);

    // v0.3.0: Rank-invariant ReproAcc (bit-identical regardless of chunking/order)
    rgsafemath::ReproAcc ra, rb;
    ra.add(1.0e16);
    ra.add(1.0);
    rb.add(2.0);
    rb.add(-1.0e16);
    ra.merge(rb);
    CHECK(ra.finalize() == 3.0);
    CHECK(rgsafemath::repro_sum(xs.data(), xs.size()) == 3.0);

    // v0.3.0: 106-bit dd64 scalar + Interval under -O3 -ffp-contract=fast
    const rgsafemath::dd64 d1(1.0e16), d2(1.0), d3(-1.0e16);
    CHECK(static_cast<double>((d1 + d2) + d3) == 1.0);
    const rgsafemath::dd64 s2 = rgsafemath::sqrt(rgsafemath::dd64(2.0));
    CHECK(std::fabs(static_cast<double>(s2 * s2 - rgsafemath::dd64(2.0))) < 1e-30);
    const rgsafemath::Interval iv = rgsafemath::Interval(1.0) / rgsafemath::Interval(3.0);
    CHECK(iv.lo < 1.0 / 3.0 && iv.hi > 1.0 / 3.0);
    {
        using rgsafemath::Interval;
        const double nan = std::numeric_limits<double>::quiet_NaN();
        const double inf = std::numeric_limits<double>::infinity();
        const auto all_nan = [](const Interval &v) { return std::isnan(v.lo) && std::isnan(v.hi); };
        for (const Interval &bad : {Interval(nan), Interval(1.0, nan), Interval(nan, 1.0), Interval(-inf, nan)}) {
            CHECK(all_nan(sqrt(bad)));
            CHECK(all_nan(abs(bad)));
            CHECK(all_nan(bad * Interval(2.0, 3.0)));
            CHECK(all_nan(Interval(2.0, 3.0) * bad));
            CHECK(all_nan(bad / Interval(-1.0, 1.0)));
            CHECK(all_nan(Interval(2.0, 3.0) / bad));
        }
        using rgsafemath::dd64;
        const dd64 top = sqrt(dd64(inf));
        CHECK(top.hi == inf && top.lo == 0.0 && !isnan(top));
        CHECK(isnan(sqrt(dd64(-inf))) && isnan(sqrt(dd64(nan))) && isnan(sqrt(dd64(inf, nan))));
        CHECK(isfinite(sqrt(dd64(std::numeric_limits<double>::max()))));
        {
            const double max = std::numeric_limits<double>::max();
            const auto is = [](const dd64 &v, double hi) {
                return v.hi == hi && v.lo == 0.0 && std::signbit(v.hi) == std::signbit(hi);
            };
            CHECK(is(dd64(inf) + 1.0, inf) && is(dd64(1.0) - dd64(inf), -inf) && is(dd64(inf) + dd64(inf), inf));
            CHECK(is(dd64(inf) * dd64(2.0), inf) && is(dd64(-3.0) * dd64(inf), -inf));
            CHECK(is(dd64(inf) / dd64(2.0), inf) && is(dd64(1.0) / dd64(0.0), inf) && is(dd64(1.0) / dd64(-0.0), -inf));
            CHECK(is(dd64(1.0) / dd64(inf), 0.0) && is(dd64(1.0) / dd64(-inf), -0.0));
            CHECK(is(dd64(max) + dd64(max), inf) && is(dd64(-max) * dd64(2.0), -inf) && is(dd64(max) / dd64(0.5), inf));
            // `max` as an operand, where a step on the way to the error overflows.
            for (double other = max; other > 0x1p960; other *= 0.7) {
                for (const double sign : {1.0, -1.0}) {
                    const dd64 a(-sign * other, sign * 0x1p880), b(sign * max, sign * 0x1p900);
                    const dd64 half = dd64(a.hi / 2, a.lo / 2) + dd64(b.hi / 2, b.lo / 2);
                    const dd64 twice(2 * half.hi, 2 * half.lo);
                    CHECK(isfinite(a + b) && a + b == twice && b + a == twice && a - (-b) == twice);
                }
            }
            // Only the low parts carry these over the largest double.
            const double below_half_ulp = std::nextafter(std::ldexp(1.0, 970), 0.0);
            CHECK(is(dd64(max, below_half_ulp) + dd64(below_half_ulp), inf));
            CHECK(is(dd64(max, below_half_ulp) * dd64(1.0, std::ldexp(1.0, -60)), inf));
            for (const dd64 &v : {dd64(inf) - dd64(inf), dd64(inf) * dd64(0.0), dd64(0.0) / dd64(0.0), dd64(inf) / dd64(inf),
                                  dd64(nan) + dd64(inf), dd64(1.0, nan) + dd64(1.0), dd64(1.0) - dd64(1.0, nan),
                                  dd64(1.0, nan) * dd64(0.0), dd64(inf) * dd64(1.0, nan), dd64(1.0, nan) / dd64(inf)}) {
                CHECK(isnan(v));
            }
            // `q1 * b` overflows, but the quotient is finite.
            int near_top = 0;
            for (int k = 1; k < 200; ++k) {
                const dd64 b(1.0 + k / 64.0);
                const dd64 q = dd64(max) / b;
                const dd64 half = dd64(0.5 * max) / b;
                CHECK(isfinite(q) && q.hi == 2.0 * half.hi && q.lo == 2.0 * half.lo);
                near_top += !std::isfinite((max / b.hi) * b.hi);
            }
            CHECK(near_top > 0);
        }
        const Interval root = sqrt(Interval(4.0, 9.0));
        CHECK(root.lo < 2.0 && root.lo > 1.999 && root.hi > 3.0 && root.hi < 3.001);
        CHECK(sqrt(Interval(-1.0, 4.0)).contains(0.0));
        CHECK(sqrt(Interval(-1.0, 0.0)).contains(0.0));
        CHECK(sqrt(Interval(-1.0, -0.0)).contains(0.0));
        CHECK(all_nan(sqrt(Interval(-2.0, -1.0))));
        CHECK(all_nan(sqrt(Interval(-inf, -5e-324))));
        CHECK(Interval(1.7e308, 1.75e308).mid() == 1.725e308);
        CHECK(Interval(-1.75e308, -1.7e308).mid() == -1.725e308);
        CHECK(Interval(5e-324, 5e-324).mid() == 5e-324);
        CHECK(Interval(1.7e308, 1.71e308) < Interval(1.75e308, 1.76e308));
    }

    // v0.3.0: f16/bf16 & zero-copy DLPack DLTensor dispatch
    std::vector<uint16_t> f16_max(100, rgsafemath_f64_to_f16(65504.0));
    CHECK(rgsafemath::sum_f16(f16_max.data(), f16_max.size()) == 6550400.0);
    int64_t shape[1] = {static_cast<int64_t>(f16_max.size())};
    int64_t strides[1] = {1};
    DLTensor dl{f16_max.data(), {kDLCPU, 0}, 1, {kDLFloat, 16, 1}, shape, strides, 0};
    double dl_out = 0.0;
    CHECK(rgsafemath_dlpack_repro_sum(&dl, &dl_out) == RGSAFEMATH_OK);
    CHECK(dl_out == 6550400.0);

    const rgsafemath_version_t ver = rgsafemath::abi_version();
    CHECK(ver.major == RGSAFEMATH_VERSION_MAJOR);
    CHECK(ver.minor == RGSAFEMATH_VERSION_MINOR);
    CHECK(ver.patch == RGSAFEMATH_VERSION_PATCH);
    CHECK(rgsafemath::unit_roundoff() == 0.5 * std::numeric_limits<double>::epsilon());

    CHECK(rgsafemath::sum_k(xs, 2) == 3.0);
    CHECK(rgsafemath::dot_k(xs, ys, 3) == 7.0);
    CHECK(rgsafemath::dot2_dekker(xs, ys) == 7.0);
    const std::vector<double> probs = {0.5, 0.25, 0.125};
    CHECK(rgsafemath::one_minus_sum(probs) == 0.125);
    const std::vector<double> lse = {1000.0, 1000.0};
    CHECK(std::fabs(rgsafemath::log_sum_exp_certified(lse) - (1000.0 + std::log(2.0))) < 1e-12);
    CHECK(rgsafemath::repro_sum(xs) == 3.0);
    CHECK(rgsafemath::repro_dot(xs, ys) == 7.0);

    const auto sc = rgsafemath::sincospi_certified(0.25);
    CHECK(std::fabs(sc.first - std::sqrt(0.5)) < 1e-15);
    CHECK(std::fabs(sc.second - std::sqrt(0.5)) < 1e-15);
    const auto sh0 = rgsafemath::sinhc_pair_certified(0.0);
    CHECK(sh0.first == 1.0 && sh0.second == 1.0 / 3.0);
    const auto sh = rgsafemath::sinhc_pair_certified(0.5);
    CHECK(std::fabs(sh.first - std::sinh(0.5) / 0.5) < 1e-15);

    const std::vector<double> slice_in = {0.0, 1.0, -1.0, 1.0e-8, 0.5};
    std::vector<double> slice_out(slice_in.size());
    auto matches_scalar = [&](auto scalar, auto slice_fn) -> bool {
        slice_fn(slice_in, slice_out);
        for (std::size_t i = 0; i < slice_in.size(); ++i) {
            const double ref = scalar(slice_in[i]);
            if (!(std::fabs(slice_out[i] - ref) <= 1e-15 * (1.0 + std::fabs(ref)))) {
                return false;
            }
        }
        return true;
    };
    const bool exp_ok = matches_scalar(
        rgsafemath::exp_certified, [](const std::vector<double> &in, std::vector<double> &out) {
            rgsafemath::exp_certified_slice(in, out);
        });
    const bool erfcx_ok = matches_scalar(
        rgsafemath::erfcx_certified, [](const std::vector<double> &in, std::vector<double> &out) {
            rgsafemath::erfcx_certified_slice(in, out);
        });
    const bool erfcx_deriv_ok = matches_scalar(
        rgsafemath::erfcx_deriv_certified,
        [](const std::vector<double> &in, std::vector<double> &out) {
            rgsafemath::erfcx_deriv_certified_slice(in, out);
        });
    const bool phi1_ok = matches_scalar(
        rgsafemath::phi1_certified, [](const std::vector<double> &in, std::vector<double> &out) {
            rgsafemath::phi1_certified_slice(in, out);
        });
    const bool phi2_ok = matches_scalar(
        rgsafemath::phi2_certified, [](const std::vector<double> &in, std::vector<double> &out) {
            rgsafemath::phi2_certified_slice(in, out);
        });
    const bool sinpi_ok = matches_scalar(
        rgsafemath::sinpi_certified, [](const std::vector<double> &in, std::vector<double> &out) {
            rgsafemath::sinpi_certified_slice(in, out);
        });
    const bool cospi_ok = matches_scalar(
        rgsafemath::cospi_certified, [](const std::vector<double> &in, std::vector<double> &out) {
            rgsafemath::cospi_certified_slice(in, out);
        });
    CHECK(matches_scalar(
        rgsafemath::sin_certified, [](const std::vector<double> &in, std::vector<double> &out) {
            rgsafemath::sin_certified_slice(in, out);
        }));
    CHECK(matches_scalar(
        rgsafemath::cos_certified, [](const std::vector<double> &in, std::vector<double> &out) {
            rgsafemath::cos_certified_slice(in, out);
        }));
    CHECK(matches_scalar(
        rgsafemath::sinh_certified, [](const std::vector<double> &in, std::vector<double> &out) {
            rgsafemath::sinh_certified_slice(in, out);
        }));
    CHECK(matches_scalar(
        rgsafemath::cosh_certified, [](const std::vector<double> &in, std::vector<double> &out) {
            rgsafemath::cosh_certified_slice(in, out);
        }));
    CHECK(matches_scalar(
        rgsafemath::tanh_certified, [](const std::vector<double> &in, std::vector<double> &out) {
            rgsafemath::tanh_certified_slice(in, out);
        }));
    {
        std::vector<double> first(slice_in.size());
        std::vector<double> second(slice_in.size());
        rgsafemath::sincos_certified_slice(slice_in, first, second);
        for (std::size_t i = 0; i < slice_in.size(); ++i) {
            CHECK(std::pair(first[i], second[i]) == rgsafemath::sincos_certified(slice_in[i]));
        }
        rgsafemath::sinhcosh_certified_slice(slice_in, first, second);
        for (std::size_t i = 0; i < slice_in.size(); ++i) {
            CHECK(std::pair(first[i], second[i]) == rgsafemath::sinhcosh_certified(slice_in[i]));
        }
    }
    CHECK(std::fabs(rgsafemath::tan_certified(0.5) - std::tan(0.5)) < 1e-15);
    CHECK(std::fabs(rgsafemath::asinh_certified(0.5) - std::asinh(0.5)) < 1e-15);
    CHECK(std::fabs(rgsafemath::acosh_certified(1.5) - std::acosh(1.5)) < 1e-15);
    CHECK(std::fabs(rgsafemath::atanh_certified(0.5) - std::atanh(0.5)) < 1e-15);
    CHECK(rgsafemath::pow_certified(-2.0, 3.0) == -8.0);
    CHECK(rgsafemath::hypot_certified(3.0, 4.0) == 5.0);
    CHECK(rgsafemath::cbrt_certified(-27.0) == -3.0);
    CHECK(exp_ok);
    const std::vector<double> ln_in = {1.0e-300, 0.5, 1.0, std::exp(1.0), 2.0, 1.0e20};
    std::vector<double> ln_out(ln_in.size());
    rgsafemath::ln_certified_slice(ln_in.data(), ln_out.data(), 3);
    for (std::size_t i = 0; i < 3; ++i) {
        const double ref = rgsafemath::ln_certified(ln_in[i]);
        std::uint64_t got_bits = 0;
        std::uint64_t ref_bits = 0;
        std::memcpy(&got_bits, &ln_out[i], sizeof(got_bits));
        std::memcpy(&ref_bits, &ref, sizeof(ref_bits));
        CHECK(got_bits == ref_bits);
    }
    rgsafemath::ln_certified_slice(ln_in, ln_out);
    for (std::size_t i = 0; i < ln_in.size(); ++i) {
        const double ref = rgsafemath::ln_certified(ln_in[i]);
        std::uint64_t got_bits = 0;
        std::uint64_t ref_bits = 0;
        std::memcpy(&got_bits, &ln_out[i], sizeof(got_bits));
        std::memcpy(&ref_bits, &ref, sizeof(ref_bits));
        CHECK(got_bits == ref_bits);
    }
    auto null_ln_throws = [](const double *xs, double *out, std::size_t n) {
        try {
            rgsafemath::ln_certified_slice(xs, out, n);
        } catch (const std::invalid_argument &) {
            return true;
        }
        return false;
    };
    double ln_slot = 0.0;
    CHECK(null_ln_throws(nullptr, &ln_slot, 1));
    CHECK(null_ln_throws(ln_in.data(), nullptr, 1));
    CHECK(null_ln_throws(nullptr, &ln_slot, 2));
    CHECK(null_ln_throws(ln_in.data(), nullptr, 2));
    CHECK(null_ln_throws(nullptr, &ln_slot, 3));
    CHECK(null_ln_throws(ln_in.data(), nullptr, 3));
    CHECK(null_ln_throws(nullptr, nullptr, 3));
    rgsafemath::ln_certified_slice(nullptr, nullptr, 0);
    {
        alignas(double) unsigned char ln_bx[8 * 4 + 8];
        alignas(double) unsigned char ln_by[8 * 4 + 8];
        double ln_vals[4] = {1.0, 0.5, 2.0, 3.0};
        std::memcpy(ln_bx + 4, ln_vals, sizeof ln_vals);
        std::memcpy(ln_by + 4, ln_vals, sizeof ln_vals);
        const double *ln_ux = reinterpret_cast<const double *>(ln_bx + 4);
        double *ln_uy = reinterpret_cast<double *>(ln_by + 4);
        for (std::size_t n = 1; n <= 4; ++n) {
            CHECK(null_ln_throws(ln_ux, ln_out.data(), n));
            CHECK(null_ln_throws(ln_in.data(), ln_uy, n));
        }
    }
    rgsafemath::ln_fast_slice(ln_in, ln_out);
    for (std::size_t i = 0; i < ln_in.size(); ++i) {
        const double ref = rgsafemath::ln_fast(ln_in[i]);
        std::uint64_t got_bits = 0;
        std::uint64_t ref_bits = 0;
        std::memcpy(&got_bits, &ln_out[i], sizeof(got_bits));
        std::memcpy(&ref_bits, &ref, sizeof(ref_bits));
        CHECK(got_bits == ref_bits);
    }
    CHECK(erfcx_ok);
    CHECK(erfcx_deriv_ok);
    CHECK(rgsafemath::erfcx_deriv_certified(0.0) == -1.1283791670955126);
    std::vector<double> erfcx_at(slice_in.size());
    rgsafemath::erfcx_certified_slice(slice_in, erfcx_at);
    rgsafemath::erfcx_deriv_slice(slice_in, erfcx_at, slice_out);
    CHECK(std::fabs(slice_out[0] + 1.1283791670955126) <= 1e-15);
    CHECK(std::fabs(slice_out[1] + 0.27321201478389857) <= 1e-15);
    CHECK(phi1_ok);
    CHECK(phi2_ok);
    CHECK(sinpi_ok);
    CHECK(cospi_ok);
    bool mismatch = false;
    try {
        std::vector<double> short_out(1);
        rgsafemath::exp_certified_slice(slice_in, short_out);
    } catch (const std::invalid_argument &) {
        mismatch = true;
    }
    CHECK(mismatch);

    const std::vector<double> sc_in = {0.0, 0.25, 0.5, 1.0, -0.75};
    std::vector<double> sc_s(sc_in.size()), sc_c(sc_in.size());
    rgsafemath::sincospi_certified_slice(sc_in, sc_s, sc_c);
    CHECK(sc_s[0] == 0.0 && sc_c[0] == 1.0);
    CHECK(sc_s[2] == 1.0 && sc_c[2] == 0.0);
    CHECK(sc_s[3] == 0.0 && sc_c[3] == -1.0);
    CHECK(std::fabs(sc_s[1] - sc.first) < 1e-15);
    CHECK(std::fabs(sc_c[1] - sc.second) < 1e-15);

    const std::vector<double> nrm = {3.0, 4.0};
    CHECK(std::fabs(rgsafemath::blue_norm2(nrm) - 5.0) < 1e-15);
    CHECK(rgsafemath::blue_norm2_tuned(nrm) == rgsafemath::blue_norm2(nrm));
    rgsafemath::ReduceTune tune;
    tune.twosum_prefix = 2048;
    tune.norm_tail = 0;
    tune.proof = 2;
    CHECK(rgsafemath::blue_norm2_tuned(nrm, tune) == rgsafemath::blue_norm2(nrm));
    CHECK(rgsafemath::dot2_tuned(xs, ys) == rgsafemath::dot2(xs, ys));
    CHECK(rgsafemath::dot2_tuned(xs, ys, tune) == rgsafemath::dot2(xs, ys));
    CHECK(rgsafemath::dot2_tuned_floor(xs, ys) == rgsafemath::dot2_tuned(xs, ys));
    for (std::uint32_t code = 0; code < 7; ++code) {
        CHECK(rgsafemath::dot2_tuned_floor(xs, ys, tune, code) == rgsafemath::dot2(xs, ys));
    }
    const std::vector<double> axis_x = {1.0, 0.0};
    const std::vector<double> axis_y = {0.0, 1.0};
    CHECK(std::fabs(rgsafemath::angle_rad(axis_x, axis_y) - std::acos(-1.0) * 0.5) < 1e-14);
    const double theta = 1.0e-12;
    const std::vector<double> tiny_x = {1.0, 0.0, 0.0};
    const std::vector<double> tiny_y = {1.0, theta, 0.0};
    const std::vector<double> tiny_anti = {-1.0, theta, 0.0};
    const double tiny_ang = rgsafemath::angle_rad(tiny_x, tiny_y);
    CHECK(std::fabs((tiny_ang - theta) / theta) < 1e-12);
    const double acute = rgsafemath::acute_angle_rad(tiny_x, tiny_anti);
    CHECK(std::fabs((acute - theta) / theta) < 1e-12);
    const std::vector<double> obtuse_y = {-1.0, 1.0e-8};
    const std::vector<double> obtuse_x = {1.0, 0.0};
    const auto acute_both = rgsafemath::acute_angle_rad_with_norms(obtuse_x, obtuse_y);
    const double acute_ref = rgsafemath::acute_angle_rad(obtuse_x, obtuse_y);
    const double nx_ref = rgsafemath::blue_norm2(obtuse_x);
    const double ny_ref = rgsafemath::blue_norm2(obtuse_y);
    CHECK(std::memcmp(&acute_both.angle, &acute_ref, sizeof(double)) == 0);
    CHECK(std::memcmp(&acute_both.norm_x, &nx_ref, sizeof(double)) == 0);
    CHECK(std::memcmp(&acute_both.norm_y, &ny_ref, sizeof(double)) == 0);
    CHECK(acute_both.angle <= std::acos(-1.0) * 0.5);

    const double t1 = 1.0e-11;
    const double t2 = 0.7;
    const std::vector<double> qa = {1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0};
    const double c1 = std::sqrt(1.0 - t1 * t1);
    const std::vector<double> qb = {c1, 0.0, t1, 0.0, 0.0, std::cos(t2), 0.0, std::sin(t2)};
    const std::vector<double> ang = rgsafemath::subspace_angles_rad(qa, qb, 4, 2, 2);
    CHECK(ang.size() == 2);
    CHECK(std::fabs((ang[0] - t1) / t1) < 1e-8);
    CHECK(std::fabs(ang[1] - t2) < 1e-12);

    const double a_small = 1.0e-12;
    CHECK(std::fabs(rgsafemath::log1mexp(a_small) - (std::log(a_small) - 0.5 * a_small)) < 1e-14);
    CHECK(std::fabs(rgsafemath::log_sinh_positive(1000.0) - (1000.0 - std::log(2.0))) < 1e-12);
    CHECK(std::fabs(rgsafemath::asinc_certified(1.0) - 1.0) < 1e-15);
    CHECK(std::fabs(rgsafemath::asinc_deriv_certified(1.0) - (-1.0 / 3.0)) < 1e-15);
    CHECK(std::fabs(rgsafemath::ln_gamma_certified(6.0) - std::log(120.0)) < 1e-15);
    CHECK(rgsafemath::normal_cdf_certified(-2.0) == rgsafemath::normal_sf_certified(2.0));
    CHECK(std::fabs(rgsafemath::normal_pdf_certified(0.0) - 0.3989422804014327) < 1e-15);
    CHECK(std::fabs(rgsafemath::normal_quantile_certified(0.975) - 1.959963984540054) < 1e-15);
    CHECK(rgsafemath::normal_isf_certified(0.025) == -rgsafemath::normal_quantile_certified(0.025));
    CHECK(rgsafemath::ln_beta_certified(2.0, 3.0) == -rgsafemath::ln_certified(12.0));
    CHECK(rgsafemath::ln_beta_certified(4.0, 1.0) == rgsafemath::ln_beta_certified(1.0, 4.0));
    {
        const auto tails = rgsafemath::beta_inc_certified(1.0, 1.0, 0.3, 0.7);
        CHECK(tails.first == 0.3 && tails.second == 0.7);
    }
    {
        const auto parts = rgsafemath::beta_quantile_certified(2.0, 1.0, 0.0625, 0.9375);
        CHECK(parts.first == 0.25 && parts.second == 0.75);
    }
    {
        const auto tails = rgsafemath::gamma_inc_certified(1.0, 2.0);
        CHECK(tails.first == -rgsafemath::expm1_certified(-2.0));
        CHECK(tails.second == rgsafemath::exp_certified(-2.0));
    }
    CHECK(rgsafemath::log2_certified(8.0) == 3.0 && rgsafemath::log10_certified(0x1p-1074) < -323.0);
    CHECK(rgsafemath::student_t_cdf_certified(-2.0, 5.0) == rgsafemath::student_t_sf_certified(2.0, 5.0));
    CHECK(rgsafemath::student_t_quantile_certified(0.5, 7.0) == 0.0);
    CHECK(std::isnan(rgsafemath::student_t_sf_certified(0.0, -1.0)));

    const std::vector<double> hard = {1.0e16, 1.0e-16, -1.0e16};
    CHECK(std::fabs(rgsafemath::fast_acc_sum(hard) - 1.0e-16) < 1e-30);
    CHECK(rgsafemath::exact_sum_sign(hard) == 1);
    const std::vector<double> hard_neg = {1.0e16, -1.0e-16, -1.0e16};
    CHECK(rgsafemath::exact_sum_sign(hard_neg) == -1);
    const std::vector<double> fab_in = {1.0, 2.0, 3.0, 4.0};
    CHECK(std::fabs(rgsafemath::fab_sum(fab_in, 2) - 10.0) < 1e-15);

    const std::vector<double> wv = {1.0e9 + 1.0, 1.0e9 + 2.0, 1.0e9 + 3.0, 1.0e9 + 4.0};
    const rgsafemath::WelfordPopResult wst = rgsafemath::welford_variance_pop(wv);
    CHECK(std::fabs(wst.mean - (1.0e9 + 2.5)) < 1e-6);
    CHECK(std::fabs(wst.var_pop - 1.25) < 1e-12);

    const auto roots = rgsafemath::solve_quadratic_real(1.0, -1.0e8, 1.0);
    CHECK(roots.has_value());
    CHECK(std::fabs((roots->first - 1.0e-8) / 1.0e-8) < 1e-14);
    CHECK(std::fabs((roots->second - 1.0e8) / 1.0e8) < 1e-14);
    CHECK(!rgsafemath::solve_quadratic_real(1.0, 0.0, 1.0).has_value());

    const double tri = rgsafemath::kahan_triangle_area(1.0e8, 1.0e8, 1.0);
    CHECK(std::fabs((tri - 0.5e8) / 0.5e8) < 1e-14);

    const double horner_c[] = {1.0, -5.0, 10.0, -10.0, 5.0, -1.0};
    const double eps_h = std::ldexp(1.0, -10);
    const double hx = 1.0 + eps_h;
    const double h_true = std::ldexp(1.0, -50);
    const double h_got = rgsafemath::comp_horner(std::span<const double>(horner_c, 6), hx);
    CHECK(std::fabs((h_got - h_true) / h_true) < 1e-12);

    const std::vector<double> cl = {1.0, 2.0};
    const rgsafemath::ClenshawResult cl_res = rgsafemath::comp_clenshaw(cl, 0.25);
    CHECK(std::fabs(cl_res.value - 1.5) < 1e-15 && cl_res.error_bound > 0.0);

    const auto cdiv = rgsafemath::robust_complex_div(1.0e307, 1.0e307, 1.0e307, -1.0e307);
    CHECK(std::fabs(cdiv.first) < 1e-14 && std::fabs(cdiv.second - 1.0) < 1e-14);

    const rgsafemath::GivensRotation gvn = rgsafemath::safe_givens(3.0e305, 4.0e305);
    CHECK(std::fabs((gvn.r - 5.0e305) / 5.0e305) < 1e-14);
    CHECK(std::fabs(gvn.c - 0.6) < 1e-14 && std::fabs(gvn.s - 0.8) < 1e-14);

    const double lauchli_eps = 1.0e-7;
    std::vector<double> q = {
        1.0, lauchli_eps, 0.0, 0.0,
        1.0, 0.0, lauchli_eps, 0.0,
        1.0, 0.0, 0.0, lauchli_eps,
    };
    CHECK(rgsafemath::mgs2_reorthogonalize(q, 4, 3) == 3);
    std::vector<double> q_bad = {3.0, 4.0, std::numeric_limits<double>::quiet_NaN(), 1.0, 0.0, 1.0};
    CHECK(rgsafemath::mgs2_reorthogonalize(q_bad, 2, 3) == 1);
    CHECK(q_bad[0] == 3.0 * (1.0 / 5.0) && q_bad[1] == 4.0 * (1.0 / 5.0));
    for (std::size_t i = 2; i < 6; ++i) {
        CHECK(std::isnan(q_bad[i]));
    }
    for (std::size_t i = 0; i < 3; ++i) {
        for (std::size_t j = 0; j < 3; ++j) {
            double d = 0.0;
            for (std::size_t row = 0; row < 4; ++row) {
                d += q[i * 4 + row] * q[j * 4 + row];
            }
            const double expected = (i == j) ? 1.0 : 0.0;
            CHECK(std::fabs(d - expected) < 1e-14);
        }
    }

    const std::vector<double> er_a = {1.0e16, 1.0};
    const std::vector<double> er_b = {1.0, 1.0};
    const std::vector<double> er_c = {1.0e16};
    const std::vector<double> er_out = rgsafemath::gemm_exact_residual(er_a, er_b, er_c, 1, 2, 1);
    CHECK(er_out.size() == 1 && er_out[0] == -1.0);

    {
        const std::vector<double> eg_a = {1.0e16, 1.0, -1.0e16, 1.5};
        const std::vector<double> eg_b = {1.0, 1.0};
        const auto g0 = rgsafemath::exact_gemm(
            eg_a.data(), eg_b.data(), 2, 2, 1, rgsafemath::ExactGemmBackend::Auto);
        const auto g1 = rgsafemath::exact_gemm(
            eg_a.data(), eg_b.data(), 2, 2, 1, rgsafemath::ExactGemmBackend::BoundedLimbs);
        const auto g2 = rgsafemath::exact_gemm(
            eg_a.data(), eg_b.data(), 2, 2, 1, rgsafemath::ExactGemmBackend::OutputLatticeCrt);
        const auto g3 = rgsafemath::exact_gemm(
            eg_a.data(),
            eg_b.data(),
            2,
            2,
            1,
            rgsafemath::ExactGemmBackend::OutputLatticeCrtSparseLowByte);
        const auto g4 = rgsafemath::exact_gemm(
            eg_a.data(), eg_b.data(), 2, 2, 1, rgsafemath::ExactGemmBackend::SparsePanel);
        CHECK(g0 == g1 && g0 == g2 && g0 == g3 && g0 == g4);
    }

    {
        const double under_x[2] = {std::ldexp(1.0, -1022), std::ldexp(1.0, -1022)};
        const double under_y[2] = {std::ldexp(1.0, -53), std::ldexp(1.0, -53)};
        CHECK(rgsafemath::repro_dot(under_x, under_y, 2) == std::ldexp(1.0, -1074));
        const double big = std::numeric_limits<double>::max();
        const double over_x[3] = {big, -big, big};
        const double over_y[3] = {2.0, 2.0, 1.0};
        CHECK(rgsafemath::repro_dot(over_x, over_y, 3) == big);
        const std::uint64_t nan_a_bits = 0x7ff8000000000001ULL;
        const std::uint64_t nan_b_bits = 0x7ff8000000000002ULL;
        double nan_a = 0.0;
        double nan_b = 0.0;
        std::memcpy(&nan_a, &nan_a_bits, sizeof nan_a);
        std::memcpy(&nan_b, &nan_b_bits, sizeof nan_b);
        const double nan_x0[3] = {nan_a, 1.0, nan_b};
        const double nan_y0[3] = {1.0, 2.0, 3.0};
        const double nan_x1[3] = {nan_b, 1.0, nan_a};
        const double nan_y1[3] = {3.0, 2.0, 1.0};
        const double nan_d0 = rgsafemath::repro_dot(nan_x0, nan_y0, 3);
        const double nan_d1 = rgsafemath::repro_dot(nan_x1, nan_y1, 3);
        std::uint64_t got0 = 0;
        std::uint64_t got1 = 0;
        std::memcpy(&got0, &nan_d0, sizeof got0);
        std::memcpy(&got1, &nan_d1, sizeof got1);
        CHECK(got0 == 0x7ff8000000000000ULL);
        CHECK(got1 == 0x7ff8000000000000ULL);
    }

    {
        const std::int64_t ca[4] = {2, 3, 4, 5};
        const std::int64_t cb[4] = {6, 7, 8, 9};
        const std::uint64_t want[4] = {36, 41, 64, 73};
        const rgsafemath::CenterMode modes[] = {
            rgsafemath::CenterMode::Zero,     rgsafemath::CenterMode::Fp32,
            rgsafemath::CenterMode::Fp64,     rgsafemath::CenterMode::Mean,
            rgsafemath::CenterMode::MeanFp32, rgsafemath::CenterMode::MeanFp64,
        };
        for (rgsafemath::CenterMode mode : modes) {
            const auto got = rgsafemath::centered_crt_gemm_i64(ca, cb, 2, 2, 2, mode);
            CHECK(got.hi.size() == 4 && got.lo.size() == 4 && got.moduli_used > 0);
            for (std::size_t i = 0; i < 4; ++i) {
                CHECK(got.hi[i] == 0);
                CHECK(got.lo[i] == want[i]);
            }
        }
        const std::int64_t neg_a = -2;
        const std::int64_t neg_b = 3;
        const auto neg = rgsafemath::centered_crt_gemm_i64(&neg_a, &neg_b, 1, 1, 1);
        CHECK(neg.hi.size() == 1 && neg.hi[0] == -1);
        CHECK(neg.lo[0] == static_cast<std::uint64_t>(static_cast<std::int64_t>(-6)));
    }

    {
        std::uint8_t acc[2] = {250, 1};
        const std::uint8_t rhs[2] = {2, 255};
        rgsafemath::output_lattice_mod_add_inplace(acc, rhs, 2, 251);
        CHECK(acc[0] == 1 && acc[1] == 5);
        const double la[2] = {1.5, 2.5};
        const double lb[2] = {4.0, 0.5};
        const auto packed = rgsafemath::output_lattice_pack_residues(la, lb, 1, 2, 1, false);
        CHECK(packed.covered);
        const auto rounded = rgsafemath::output_lattice_finalize_from_residues(
            packed.moduli.data(), packed.moduli.size(), packed.packed.data(), 1, 1, packed.lattice_exp);
        const auto exact = rgsafemath::exact_gemm(la, lb, 1, 2, 1);
        CHECK(rounded.size() == 1 && exact.size() == 1);
        CHECK(std::memcmp(&rounded[0], &exact[0], sizeof(double)) == 0);
    }

    {
        const double k_mat[4] = {2.0, 0.0, 0.0, 2.0};
        const double b_mat[4] = {1.0, 0.0, 0.0, 1.0};
        const double x_mat[4] = {0.5, 0.0, 0.0, 0.5};
        const double noise[2] = {1.0, 1.0};
        const double k_star[1] = {2.0};
        const double l_mat[4] = {std::sqrt(2.0), 0.0, 0.0, std::sqrt(2.0)};
        const auto post = rgsafemath::goal_cert_gp_posterior(
            k_mat, b_mat, x_mat, noise, k_star, 2, 2, 1.0, 1.0, true);
        CHECK(post.mean_half_width.size() == 1);
        CHECK(post.mean_half_width[0] < 1e-12);
        CHECK(post.var_width[0] < 1e-12);
        CHECK(post.unfinished.size() == 1 && post.unfinished[0] == 0);
        const auto refined = rgsafemath::goal_cert_pcg_refine(
            k_mat, noise, l_mat, b_mat, k_star, 1e-8, 1e-8, 8, 2, 2);
        CHECK(refined.converged);
        CHECK(refined.bounds.mean_half_width[0] < 1e-8);
        bool pivot_threw = false;
        const double bad_l[4] = {0.0, 0.0, 0.0, 1.0};
        try {
            (void)rgsafemath::goal_cert_pcg_refine(
                k_mat, noise, bad_l, b_mat, k_star, 1e-8, 1e-8, 4, 2, 2);
        } catch (const std::runtime_error &) {
            pivot_threw = true;
        }
        CHECK(pivot_threw);
    }

    {
        rgsafemath::OrderedF64 ord_a(7, 4, rgsafemath::OrderedF64::Op::Sum);
        rgsafemath::OrderedF64 ord_b(7, 4, rgsafemath::OrderedF64::Op::Sum);
        const std::uint64_t b1e16 = 0x4341c37937e08000ULL;
        const std::uint64_t b1 = 0x3ff0000000000000ULL;
        const std::uint64_t bm1e16 = 0xc341c37937e08000ULL;
        const std::uint64_t b2 = 0x4000000000000000ULL;
        ord_a.push_bits(3, b2);
        ord_a.push_bits(1, b1);
        ord_b.push_bits(2, bm1e16);
        ord_b.push_bits(0, b1e16);
        const auto wire = ord_b.to_wire();
        auto ord_b2 = rgsafemath::OrderedF64::from_wire(wire.data(), wire.size());
        ord_a.merge(ord_b2);
        CHECK(ord_a.finish_bits() == 0x4000000000000000ULL);
    }

    std::vector<double> ruiz = {1.0e4, 1.0e-4, 1.0, 1.0e-4, 1.0e-4, 1.0e-2, 1.0, 1.0e-2, 1.0e4};
    const std::vector<double> ruiz_orig = ruiz;
    std::vector<double> dr(3), dc(3);
    std::vector<double> ruiz_bad = ruiz;
    ruiz_bad[5] = std::numeric_limits<double>::quiet_NaN();
    rgsafemath::ruiz_equilibrate(ruiz_bad, 3, 3, 50, 1.0e-12, dr, dc);
    for (std::size_t i = 0; i < 9; ++i) {
        CHECK(std::isnan(ruiz_bad[i]) && std::isnan(dr[i % 3]) && std::isnan(dc[i % 3]));
    }
    rgsafemath::ruiz_equilibrate(ruiz, 3, 3, 50, 1.0e-12, dr, dc);
    for (std::size_t i = 0; i < 3; ++i) {
        double rmax = 0.0;
        for (std::size_t j = 0; j < 3; ++j) {
            const double v = std::fabs(ruiz[i * 3 + j]);
            if (v > rmax) {
                rmax = v;
            }
        }
        CHECK(std::fabs(rmax - 1.0) < 1e-10);
        for (std::size_t j = 0; j < 3; ++j) {
            const double rec = dr[i] * ruiz_orig[i * 3 + j] * dc[j];
            CHECK(std::fabs(rec - ruiz[i * 3 + j]) < 1e-12);
        }
    }

    {
        const std::vector<double> eye2 = {1.0, 0.0, 0.0, 1.0};
        const std::vector<double> eye3 = {1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0};
        const std::vector<double> lam0 = {0.0, 0.0};
        const std::vector<double> x_row = {1.0, 3.0, 2.0, 4.0};
        const auto r_row = rgsafemath::sym_gev_exact_residual(eye2, eye2, x_row, lam0, 2, 2);
        CHECK(r_row == x_row);
        const std::vector<double> x_cm = {1.0, 2.0, 3.0, 4.0};
        const auto r_cm = rgsafemath::sym_gev_exact_residual_cm(
            eye2.data(), eye2.data(), x_cm.data(), lam0.data(), 2, 2);
        CHECK(r_cm.size() == 4);
        CHECK(r_cm[0] == 1.0 && r_cm[1] == 2.0 && r_cm[2] == 3.0 && r_cm[3] == 4.0);

        const double big = std::ldexp(1.0, 53);
        const std::vector<double> ones9(9, 1.0);
        const std::vector<double> x_can = {big, 1.0, -big};
        const std::vector<double> lam_z = {0.0};
        const auto r_can =
            rgsafemath::sym_gev_exact_residual_cm(ones9, eye3, x_can, lam_z, 3, 1);
        CHECK(r_can.size() == 3 && r_can[0] == 1.0 && r_can[1] == 1.0 && r_can[2] == 1.0);

        const double a_bit = 0.0;
        double b_bit = 0.0;
        double x_bit = 0.0;
        double lam_bit = 0.0;
        const std::uint64_t b_bits = 0x4b99e4d61846d424ULL;
        const std::uint64_t x_bits = 0x447b4862fb97d435ULL;
        const std::uint64_t lam_bits = 0xba623a7781332876ULL;
        std::memcpy(&b_bit, &b_bits, sizeof b_bit);
        std::memcpy(&x_bit, &x_bits, sizeof x_bit);
        std::memcpy(&lam_bit, &lam_bits, sizeof lam_bit);
        const auto r_bit =
            rgsafemath::sym_gev_exact_residual(&a_bit, &b_bit, &x_bit, &lam_bit, 1, 1);
        std::uint64_t got_bits = 0;
        std::memcpy(&got_bits, r_bit.data(), sizeof got_bits);
        CHECK(got_bits == 0x4a9926c8b67d725dULL);

        const std::vector<double> b_cancel = {big, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, -big};
        const std::vector<double> ones3 = {1.0, 1.0, 1.0};
        const auto rq = rgsafemath::sym_gev_exact_rayleigh(eye3, b_cancel, ones3, 3);
        CHECK(rq.xax == 3.0 && rq.xbx == 1.0 && rq.lambda == 3.0);
        const auto rq_ptr =
            rgsafemath::sym_gev_exact_rayleigh(eye3.data(), b_cancel.data(), ones3.data(), 3);
        CHECK(rq_ptr.lambda == rq.lambda && rq_ptr.xax == rq.xax && rq_ptr.xbx == rq.xbx);

        std::vector<double> q_axis = {3.0, 0.0, 0.0, 4.0};
        const double axis_err = rgsafemath::sym_gev_b_orthonormalize_cm(eye2, q_axis, 2, 2);
        CHECK(axis_err < 1e-12);
        CHECK(std::fabs(q_axis[0] - 1.0) < 1e-12 && std::fabs(q_axis[3] - 1.0) < 1e-12);
        std::vector<double> q_rot = {3.0, 4.0, -4.0, 3.0};
        const double rot_err =
            rgsafemath::sym_gev_b_orthonormalize_cm(eye2.data(), q_rot.data(), 2, 2);
        CHECK(rot_err < 1e-12);
        CHECK(std::fabs(q_rot[0] - 0.6) < 1e-12 && std::fabs(q_rot[1] - 0.8) < 1e-12);
        CHECK(std::fabs(q_rot[2] + 0.8) < 1e-12 && std::fabs(q_rot[3] - 0.6) < 1e-12);

        const std::vector<double> a22 = {2.0, 0.5, 0.5, 3.0};
        std::vector<double> x22 = {1.0, 2.4};
        std::vector<double> lam22 = {0.0};
        const auto closed = rgsafemath::sym_gev_subset_refine_cm(a22, eye2, x22, lam22, 2, 1, 8, 1e-12);
        const double lam_hi = (5.0 + std::sqrt(2.0)) / 2.0;
        CHECK(std::fabs(lam22[0] - lam_hi) < 1e-10);
        CHECK(closed.max_rel_residual <= 1e-12);
        CHECK(closed.iters_used <= 8);
        CHECK(closed.weyl_eig_bounds.size() == 1 && closed.kato_temple_bounds.size() == 1);
        const double closed_err = std::fabs(lam22[0] - lam_hi);
        CHECK(closed_err <= closed.weyl_eig_bounds[0] * (1.0 + 1e-8) + 1e-12);
        CHECK(closed.kato_temple_bounds[0] <= closed.weyl_eig_bounds[0] * (1.0 + 1e-8) + 1e-12);

        const std::vector<double> block_a = {2.0, 0.0, 0.0, 3.0};
        const std::vector<double> block_s = {1.0};
        const std::vector<double> block_l = {1.0};
        const std::vector<double> block_d = {1.0};
        std::vector<double> block_x = {1.0, 0.2};
        std::vector<double> block_lam = {0.0};
        const auto block = rgsafemath::sym_gev_subset_refine_block2_cm(
            block_a, block_s, block_l, block_d, block_x, block_lam, 1, 1, 8, 1e-12);
        CHECK(std::fabs(block_lam[0] - 2.0) < 1e-8);
        CHECK(block.max_rel_residual <= 1e-12);
        CHECK(block.weyl_eig_bounds.size() == 1 && block.kato_temple_bounds.size() == 1);
        CHECK(std::fabs(block_lam[0] - 2.0) <= block.weyl_eig_bounds[0] * (1.0 + 1e-6) + 1e-12);

        const double bdiag[4] = {
            std::ldexp(1.0, 40), std::ldexp(1.0, 40), std::ldexp(1.0, -6), 1.0};
        const double evals[4] = {
            std::ldexp(1.0, 13), -std::ldexp(1.0, 11), std::ldexp(1.0, 12), std::ldexp(1.0, 7)};
        std::vector<double> a_scaled(16, 0.0);
        std::vector<double> b_scaled(16, 0.0);
        for (std::size_t i = 0; i < 4; ++i) {
            a_scaled[i * 4 + i] = evals[i] * bdiag[i];
            b_scaled[i * 4 + i] = bdiag[i];
        }
        std::vector<double> x_scaled(4, 0.0);
        x_scaled[0] = 1.0 / std::sqrt(bdiag[0]);
        x_scaled[1] = 1.0e-5 / std::sqrt(bdiag[1]);
        {
            const auto nrm =
                rgsafemath::sym_gev_exact_rayleigh(b_scaled, b_scaled, x_scaled, 4);
            const double scale = 1.0 / std::sqrt(nrm.xbx);
            for (double &value : x_scaled) {
                value *= scale;
            }
        }
        std::vector<double> lam_scaled = {1.0};
        const auto scaled = rgsafemath::sym_gev_subset_refine_cm(
            a_scaled.data(),
            b_scaled.data(),
            x_scaled.data(),
            lam_scaled.data(),
            4,
            1,
            8,
            1e-12);
        CHECK(std::fabs((lam_scaled[0] - evals[0]) / evals[0]) < 1e-12);
        CHECK(scaled.max_rel_residual <= 1e-12);
        CHECK(scaled.iters_used <= 8);

        std::vector<double> x_pair(8, 0.0);
        x_pair[0] = 1.0 / std::sqrt(bdiag[0]);
        x_pair[1] = 1.0e-5 / std::sqrt(bdiag[1]);
        x_pair[4] = -1.0e-5 / std::sqrt(bdiag[0]);
        x_pair[5] = 1.0 / std::sqrt(bdiag[1]);
        for (std::size_t col = 0; col < 2; ++col) {
            std::vector<double> column(4);
            for (std::size_t row = 0; row < 4; ++row) {
                column[row] = x_pair[col * 4 + row];
            }
            const auto nrm = rgsafemath::sym_gev_exact_rayleigh(b_scaled, b_scaled, column, 4);
            const double scale = 1.0 / std::sqrt(nrm.xbx);
            for (std::size_t row = 0; row < 4; ++row) {
                x_pair[col * 4 + row] = column[row] * scale;
            }
        }
        std::vector<double> lams = {0.0, 0.0};
        const auto pair =
            rgsafemath::sym_gev_subset_refine_cm(a_scaled, b_scaled, x_pair, lams, 4, 2, 8, 1e-10);
        CHECK(std::fabs((lams[0] - evals[0]) / std::fabs(evals[0])) < 1e-9);
        CHECK(std::fabs((lams[1] - evals[1]) / std::fabs(evals[1])) < 1e-9);
        CHECK(pair.weyl_eig_bounds.size() == 2 && pair.kato_temple_bounds.size() == 2);
        for (std::size_t k = 0; k < 2; ++k) {
            const double error = std::fabs(lams[k] - evals[k]);
            CHECK(pair.kato_temple_bounds[k] <= pair.weyl_eig_bounds[k] * (1.0 + 1e-8) + 1e-15);
            CHECK(error <= pair.weyl_eig_bounds[k] * (1.0 + 1e-6) + 1e-8);
        }

        const std::vector<double> a_og = {1.0, 0.0, 0.0, 0.0, 2.0, 0.0, 0.0, 0.0, 5.0};
        std::vector<double> x_og = {1.0, 1.0e-3, 0.0, -1.0e-3, 1.0, 0.0, 0.0, 0.0, 1.0};
        std::vector<double> lam_og = {0.0, 0.0, 0.0};
        const auto og =
            rgsafemath::ogita_aishima_sygev_refine_cm(a_og, eye3, x_og, lam_og, 3, 8, 1e-10);
        const double og_evals[3] = {1.0, 2.0, 5.0};
        CHECK(og.max_rel_residual <= 1e-10);
        CHECK(og.weyl_eig_bounds.size() == 3 && og.kato_temple_bounds.size() == 3);
        for (std::size_t k = 0; k < 3; ++k) {
            CHECK(std::fabs(lam_og[k] - og_evals[k]) < 1e-10);
            CHECK(std::fabs(lam_og[k] - og_evals[k]) <= og.weyl_eig_bounds[k] + 1e-12);
        }

        const std::vector<double> a_spd = {4.0, 1.0, 1.0, 3.0};
        const std::vector<double> rhs = {1.0, 1.0};
        std::vector<double> x_spd(2, 0.0);
        const auto spd = rgsafemath::spd_solve_refine_cm(a_spd, rhs, x_spd, 2, 1, 4, 1e-14);
        CHECK(spd.iters_used <= 4);
        CHECK(std::fabs(x_spd[0] - 2.0 / 11.0) < 1e-12);
        CHECK(std::fabs(x_spd[1] - 3.0 / 11.0) < 1e-12);
        CHECK(spd.max_backward_err < 1e-12);
        const std::vector<double> rhs2 = {1.0, 1.0, 4.0, 1.0};
        std::vector<double> x_spd2(4, 0.0);
        const auto spd2 =
            rgsafemath::spd_solve_refine_cm(a_spd.data(), rhs2.data(), x_spd2.data(), 2, 2, 4, 1e-14);
        CHECK(std::fabs(x_spd2[0] - 2.0 / 11.0) < 1e-12);
        CHECK(std::fabs(x_spd2[1] - 3.0 / 11.0) < 1e-12);
        CHECK(std::fabs(x_spd2[2] - 1.0) < 1e-12);
        CHECK(std::fabs(x_spd2[3]) < 1e-12);
        CHECK(spd2.max_backward_err < 1e-12);
        const std::vector<double> wide_a = {std::ldexp(1.0, 54), 0.0, 0.0, std::ldexp(1.0, -20)};
        const std::vector<double> wide_b = {std::ldexp(1.0, 54), std::ldexp(1.0, -20)};
        std::vector<double> wide_x(2, 0.0);
        const auto wide = rgsafemath::spd_solve_refine_cm(
            wide_a.data(), wide_b.data(), wide_x.data(), 2, 1, 3, 1e-14);
        CHECK(std::fabs(wide_x[0] - 1.0) < 1e-12);
        CHECK(std::fabs(wide_x[1] - 1.0) < 1e-12);
        CHECK(wide.max_backward_err < 1e-12);

        const std::vector<double> empty;
        CHECK(rgsafemath::sym_gev_exact_residual(empty, empty, empty, empty, 0, 0).empty());

        CHECK(threw_gev(
            [&] {
                const std::vector<double> bad = {1.0, 0.0};
                (void)rgsafemath::sym_gev_exact_residual(eye2, bad, x_row, lam0, 2, 2);
            },
            false));
        CHECK(threw_gev(
            [&] {
                const std::vector<double> nan_a = {std::numeric_limits<double>::quiet_NaN()};
                const std::vector<double> one = {1.0};
                (void)rgsafemath::sym_gev_exact_residual(nan_a, one, one, one, 1, 1);
            },
            false));
        CHECK(threw_gev(
            [&] {
                const std::vector<double> neg = {-1.0};
                const std::vector<double> one = {1.0};
                (void)rgsafemath::sym_gev_exact_rayleigh(one, neg, one, 1);
            },
            false));
        CHECK(threw_gev(
            [&] {
                std::vector<double> dependent = {1.0, 0.0, 2.0, 0.0};
                (void)rgsafemath::sym_gev_b_orthonormalize_cm(eye2, dependent, 2, 2);
            },
            true));
        CHECK(threw_gev(
            [&] {
                const std::vector<double> neg_b = {1.0, 0.0, 0.0, -1.0};
                std::vector<double> xv = {1.0, 0.0};
                std::vector<double> lv = {0.0};
                (void)rgsafemath::sym_gev_subset_refine_cm(eye2, neg_b, xv, lv, 2, 1, 2, 1e-8);
            },
            false));
        CHECK(threw_gev(
            [&] {
                const std::vector<double> indef = {1.0, 0.0, 0.0, -4.0};
                const std::vector<double> bb = {1.0, 1.0};
                std::vector<double> xx = {0.0, 0.0};
                (void)rgsafemath::spd_solve_refine_cm(indef, bb, xx, 2, 1, 2, 1e-8);
            },
            false));
        CHECK(threw_gev(
            [&] {
                const std::vector<double> neg_b = {1.0, 0.0, 0.0, 0.0, -2.0, 0.0, 0.0, 0.0, 1.0};
                std::vector<double> xv = eye3;
                std::vector<double> lv = {1.0, 1.0, 1.0};
                (void)rgsafemath::ogita_aishima_sygev_refine_cm(a_og, neg_b, xv, lv, 3, 2, 1e-8);
            },
            false));
    }

    {
        const std::vector<double> a = {1.0, 2.0, 3.0, 4.0, 5.0, 6.0};
        const std::vector<double> b = {1.0, 0.0, 3.0, 2.0, -1.0, 1.0};
        std::vector<double> c(4, 1.0);
        rgsafemath::gemm_plain(false, false, 2, 2, 3, 2.0, a.data(), 2, b.data(), 3, 1.0, c.data(),
                               2);
        CHECK(c == std::vector<double>({33.0, 41.0, 9.0, 13.0}));
        bool refused = false;
        try {
            rgsafemath::gemm_plain(true, false, 2, 2, 3, 1.0, a.data(), 2, b.data(), 3, 0.0,
                                   c.data(), 2);
        } catch (const std::invalid_argument &) {
            refused = true;
        }
        CHECK(refused);
    }

    /* v0.10.0: column-major C++20 APIs, blue_norm2_rows, sub-1e-154 angles, and dd64 under -O3 -ffp-contract=fast */
    {
        const std::vector<double> a_cm = {1.0e8, 1.0, 2.0, 3.0, -1.0e8, 4.0};
        const std::vector<double> b_cm = {1.0e8, 1.5, 1.0e8, 1.0, 2.0, 1.0};
        const std::vector<double> xv = {1.0e8, 1.5, 1.0e8};

        const auto y_cm = rgsafemath::gemv_dot2_cm(a_cm, 2, 3, xv);
        CHECK(y_cm.size() == 2 && y_cm[0] == 3.0);

        const auto c_cm = rgsafemath::gemm_dot2_cm(a_cm, b_cm, 2, 3, 2);
        CHECK(c_cm.size() == 4 && c_cm[0] == 3.0 && c_cm[2] == 4.0 && c_cm[3] == 11.0);

        const auto oz_cm = rgsafemath::ozaki2_gemm_cm(a_cm, b_cm, 2, 3, 2);
        CHECK(std::fabs(oz_cm.value[0] - 3.0) <= oz_cm.abs_bound[0]);
        CHECK(std::fabs(oz_cm.value[2] - 4.0) <= oz_cm.abs_bound[2]);

        const auto ex_cm = rgsafemath::exact_gemm_cm(a_cm, b_cm, 2, 3, 2);
        CHECK(ex_cm[0] == 3.0 && ex_cm[2] == 4.0 && ex_cm[3] == 11.0);

        const auto res_cm = rgsafemath::gemm_exact_residual_cm(a_cm, b_cm, ex_cm, 2, 3, 2);
        for (double v : res_cm) {
            CHECK(v == 0.0);
        }

        std::vector<double> ruiz_cm = {1.0e6, 1.0, 1.0, 1.0e-6};
        std::vector<double> dr(2), dc(2);
        rgsafemath::ruiz_equilibrate_cm(ruiz_cm, 2, 2, 32, 1.0e-12, dr, dc);
        CHECK(dr[0] > 0.0 && dr[1] > 0.0 && dc[0] > 0.0 && dc[1] > 0.0);

        const std::vector<double> rows = {3.0e200, -4.0e200, 0.0, 3.0e-200, 4.0e-200, 0.0};
        const auto norms = rgsafemath::blue_norm2_rows(rows, 2, 3);
        CHECK(norms.size() == 2);
        CHECK(std::fabs(norms[0] - 5.0e200) <= 1.0e186);
        CHECK(std::fabs(norms[1] - 5.0e-200) <= 1.0e-214);

        const std::vector<double> ax = {1.0, 0.0};
        const std::vector<double> ay = {1.0, 1.0e-160};
        CHECK(std::fabs(rgsafemath::angle_rad(ax, ay) - 1.0e-160) <= 1.0e-174);
        CHECK(std::fabs(rgsafemath::acute_angle_rad(ax, ay) - 1.0e-160) <= 1.0e-174);

        const std::vector<double> k_cm = {2.0, 0.5, 0.5, 2.0};
        const std::vector<double> l_cm = {
            1.4142135623730951, 0.3535533905932738, 0.0, 1.3693063937629153};
        const std::vector<double> b_gp_cm = {1.0, -0.5, 0.8, 0.2};
        const std::vector<double> x_gp_cm = {0.6, -0.4, 0.38, 0.01};
        const std::vector<double> noise = {0.1, 0.1};
        const std::vector<double> k_star = {1.2};
        const auto post_cm = rgsafemath::goal_cert_gp_posterior_cm(
            k_cm.data(), b_gp_cm.data(), x_gp_cm.data(), noise.data(), k_star.data(),
            2, 2, 1.0e-8, 1.0e-8, true);
        CHECK(post_cm.mean_half_width.size() == 1 && post_cm.unfinished.size() == 1);
        const auto pcg_cm = rgsafemath::goal_cert_pcg_refine_cm(
            k_cm.data(), noise.data(), l_cm.data(), b_gp_cm.data(), k_star.data(),
            1.0e-8, 1.0e-8, 8, 2, 2);
        CHECK(pcg_cm.converged && pcg_cm.bounds.mean_half_width[0] <= 1.0e-8);

        /* dd64 contraction safety under -O3 -ffp-contract=fast without GCC optimize attr */
        const rgsafemath::dd64 big(1.0e16);
        const rgsafemath::dd64 one(1.0);
        const rgsafemath::dd64 cancelled = (big + one) - big;
        CHECK(static_cast<double>(cancelled) == 1.0);
        const rgsafemath::dd64 r2 = rgsafemath::sqrt(rgsafemath::dd64(2.0));
        const rgsafemath::dd64 r2_err = r2 * r2 - rgsafemath::dd64(2.0);
        CHECK(std::fabs(static_cast<double>(r2_err)) < 1.0e-30);
        const rgsafemath::dd64 third = rgsafemath::dd64(1.0) / rgsafemath::dd64(3.0);
        const rgsafemath::dd64 third_err = third * rgsafemath::dd64(3.0) - rgsafemath::dd64(1.0);
        CHECK(std::fabs(static_cast<double>(third_err)) < 1.0e-30);
    }

    {
        using rgsafemath::SpdFactor;
        const double nan = std::numeric_limits<double>::quiet_NaN();
        const double a[4] = {4.0, nan, 2.0, 5.0};
        SpdFactor first(a, 2, SpdFactor::row_major);
        const SpdFactor factor = std::move(first);
        CHECK(factor.dimension() == 2 && factor.shift() == 0.0);
        CHECK((factor.lower(SpdFactor::row_major) == std::vector<double>{2.0, 0.0, 1.0, 2.0}));
        CHECK((factor.inverse() == std::vector<double>{0.3125, -0.125, -0.125, 0.25}));
        CHECK(factor.log_det() == 4.0 * rgsafemath::ln_certified(2.0));
        CHECK(factor.cond_one_norm() == 3.0625);
        double x[2] = {8.0, 8.0};
        factor.forward(x, x);
        CHECK(x[0] == 4.0 && x[1] == 2.0);
        factor.backward(x, x);
        CHECK(x[0] == 1.5 && x[1] == 1.0);
        const double b[4] = {8.0, 4.0, 8.0, 2.0};
        double solution[4];
        factor.solve(b, solution, 2, SpdFactor::row_major);
        CHECK(solution[0] == 1.5 && solution[1] == 1.0 && solution[2] == 1.0 && solution[3] == 0.0);
        CHECK(threw_gev([&] { (void)first.lower(SpdFactor::row_major); }, false));
        CHECK(threw_gev([&] { factor.solve(b, solution, 2, 7); }, false));

        // The same factor from elsewhere, with a NaN above its diagonal.
        const double lower[4] = {2.0, nan, 1.0, 2.0};
        const double bad[4] = {2.0, nan, 1.0, 0.0};
        const SpdFactor taken = SpdFactor::from_lower(lower, 2, SpdFactor::row_major);
        const SpdFactor unpacked = SpdFactor::from_lower_packed(taken.lower_packed().data(), 2);
        for (const SpdFactor *other : {&taken, &unpacked}) {
            CHECK(other->lower(SpdFactor::row_major) == factor.lower(SpdFactor::row_major));
            CHECK(other->inverse() == factor.inverse());
            CHECK(other->cond_one_norm() == 3.0625);
            CHECK(other->abs_product_bound() == factor.abs_product_bound());
        }
        CHECK(threw_gev([&] { (void)SpdFactor::from_lower(bad, 2, SpdFactor::row_major); }, true));
        CHECK(threw_gev([&] { (void)SpdFactor::from_lower(bad, 2, SpdFactor::col_major); }, false));
        CHECK(threw_gev([&] { (void)SpdFactor::from_lower_packed(nullptr, 2); }, false));

        const double ones[4] = {1.0, 1.0, 1.0, 1.0};
        CHECK(threw_gev([&] { (void)SpdFactor(ones, 2, SpdFactor::row_major); }, true));
        CHECK(threw_gev([&] { (void)SpdFactor(nullptr, 2, SpdFactor::row_major); }, false));
        const double shifts[2] = {0.0, 3.0};
        CHECK(SpdFactor(ones, 2, SpdFactor::row_major, shifts, 2).shift() == 3.0);
        CHECK(SpdFactor(ones, 2, SpdFactor::row_major, 3.0).lower(SpdFactor::row_major)[0] == 2.0);
        CHECK(rgsafemath::proves_positive_definite(a, 2, SpdFactor::row_major, -2.0));
        CHECK(!rgsafemath::proves_positive_definite(ones, 2, SpdFactor::row_major));

        const double a3_packed[6] = {4.0, 2.0, 5.0, -2.0, 1.0, 11.0};
        SpdFactor pf = SpdFactor::from_packed(a3_packed, 2);
        const double cross[2] = {-2.0, 1.0};
        const double diag1[1] = {11.0};
        pf.border(cross, diag1, 1, SpdFactor::row_major);
        const auto lp = pf.lower_packed();
        CHECK((lp == std::vector<double>{2.0, 1.0, 2.0, -1.0, 1.0, 3.0}));
        SpdFactor pf2 = SpdFactor::from_packed(a3_packed, 1);
        pf2.border_packed_tail(a3_packed + 1, 2);
        CHECK(pf2.lower_packed() == lp);
        CHECK(rgsafemath::proves_positive_definite_packed(a3_packed, 3));
        const double floor3_ok[3] = {1.0, 1.0, 1.0};
        const double floor3_bad[3] = {1.0, 1.0, 12.0};
        const double a3_dense[9] = {4.0, 2.0, -2.0, 2.0, 5.0, 1.0, -2.0, 1.0, 11.0};
        CHECK(rgsafemath::proves_noise_floor(a3_dense, 3, SpdFactor::col_major, floor3_ok));
        CHECK(!rgsafemath::proves_noise_floor(a3_dense, 3, SpdFactor::col_major, floor3_bad));
        CHECK(rgsafemath::proves_noise_floor_packed(a3_packed, 3, floor3_ok));
        CHECK(!rgsafemath::proves_noise_floor_packed(a3_packed, 3, floor3_bad));
        double rhs3[3] = {2.0, 6.0, 10.0};
        double ref3[3];
        pf.solve(rhs3, ref3);
        rgsafemath::packed_trsm_dot2(false, lp.data(), 3, rhs3, rhs3);
        rgsafemath::packed_trsm_dot2(true, lp.data(), 3, rhs3, rhs3);
        CHECK(rhs3[0] == ref3[0] && rhs3[1] == ref3[1] && rhs3[2] == ref3[2]);
    }

    // Length 8 of the optional header follows the same association as the
    // optional C ABI. These inputs separate the SSE tree from AVX2 and from
    // the scalar four-chain, and the SSE tree matches AVX-512.
    {
        const double x8[8] = {
            -0.89050070147787241, -0.19706124735332486, -0.24747139620814096,
            -0.60583536831341878, -0.19239370738378248, -0.58882869027975149,
            0.35073375255657235,  -0.893802692668209};
        const double y8[8] = {
            0.66548417066322552,  0.29606331225144644,  0.35898514166024209,
            -0.99381731651729444, -0.023394032388531882, 0.90756146908720203,
            -0.39127844861433991, -0.51291343204765827};
        const double hn = rgsafemath::norm2_plain(x8, 8);
        const double an = rgsafemath_norm2_plain(x8, 8);
        CHECK(std::memcmp(&hn, &an, sizeof(double)) == 0);
        const double hd = rgsafemath::dot_plain_simd(x8, y8, 8);
        const double ad = rgsafemath_dot_plain_simd(x8, y8, 8);
        CHECK(std::memcmp(&hd, &ad, sizeof(double)) == 0);
        double x9[9];
        double y9[9];
        std::memcpy(x9, x8, sizeof x8);
        std::memcpy(y9, y8, sizeof y8);
        x9[8] = 0.25;
        y9[8] = -0.5;
        const double hn9 = rgsafemath::norm2_plain(x9, 9);
        const double an9 = rgsafemath_norm2_plain(x9, 9);
        CHECK(std::memcmp(&hn9, &an9, sizeof(double)) == 0);
        const double hd9 = rgsafemath::dot_plain_simd(x9, y9, 9);
        const double ad9 = rgsafemath_dot_plain_simd(x9, y9, 9);
        CHECK(std::memcmp(&hd9, &ad9, sizeof(double)) == 0);
        double x33[33];
        double y33[33];
        for (std::size_t i = 0; i < 33; ++i) {
            x33[i] = x8[i % 8] * (1.0 + 0.03 * static_cast<double>(i));
            y33[i] = y8[i % 8] * (1.0 - 0.02 * static_cast<double>(i));
        }
        for (std::size_t n = 8; n <= 33; ++n) {
            const double hni = rgsafemath::norm2_plain(x33, n);
            const double ani = rgsafemath_norm2_plain(x33, n);
            CHECK(std::memcmp(&hni, &ani, sizeof(double)) == 0);
            const double hdi = rgsafemath::dot_plain_simd(x33, y33, n);
            const double adi = rgsafemath_dot_plain_simd(x33, y33, n);
            CHECK(std::memcmp(&hdi, &adi, sizeof(double)) == 0);
        }
    }

    // The length-3 optional dot starts at +0, as the optional C ABI does.
    {
        const double xz[3] = {-0.0, -0.0, -0.0};
        const double yz[3] = {1.0, 1.0, 1.0};
        const double hd = rgsafemath::dot_plain_simd(xz, yz, 3);
        const double ad = rgsafemath_dot_plain_simd(xz, yz, 3);
        CHECK(std::memcmp(&hd, &ad, sizeof(double)) == 0);
        CHECK(!std::signbit(hd));
    }

    // Length 3 inside the top-byte band matches the optional C ABI.
    // 2^390 is inside the old magnitude band and outside that byte range.
    {
        const double x[3] = {1.0, 2.0, 3.0};
        const double y[3] = {4.0, 5.0, 6.0};
        const double hd = rgsafemath::dot_plain_simd(x, y, 3);
        const double ad = rgsafemath_dot_plain_simd(x, y, 3);
        CHECK(std::memcmp(&hd, &ad, sizeof(double)) == 0);
        volatile std::size_t vn = 3;
        const std::size_t n = vn;
        const double hr = rgsafemath::dot_plain_simd(x, y, n);
        CHECK(std::memcmp(&hr, &ad, sizeof(double)) == 0);
        const double hi = std::ldexp(1.0, 384);
        const double xh[3] = {hi, 0.5, -0.25};
        const double yh[3] = {std::ldexp(1.0, -2), 4.0, 8.0};
        const double hh = rgsafemath::dot_plain_simd(xh, yh, 3);
        const double ah = rgsafemath_dot_plain_simd(xh, yh, 3);
        CHECK(std::memcmp(&hh, &ah, sizeof(double)) == 0);
        const double edge = std::ldexp(1.0, 390);
        const double xe[3] = {edge, 1.0, 0.0};
        const double ye[3] = {std::ldexp(1.0, -10), 2.0, 3.0};
        const double he = rgsafemath::dot_plain_simd(xe, ye, 3);
        const double ae = rgsafemath_dot_plain_simd(xe, ye, 3);
        CHECK(std::memcmp(&he, &ae, sizeof(double)) == 0);
    }

    // Short optional dots keep the plain product only inside the magnitude band.
    {
        const double big = std::ldexp(1.0, 900);
        const double tiny = std::ldexp(1.0, -900);
        const double mid = std::ldexp(1.0, -200);
        for (std::size_t n = 2; n < 8; ++n) {
            double xb[7] = {big, mid, 1.0, 1.0, 1.0, 1.0, 1.0};
            double yb[7] = {tiny, big, 1.0, 1.0, 1.0, 1.0, 1.0};
            const double hd = rgsafemath::dot_plain_simd(xb, yb, n);
            const double ad = rgsafemath_dot_plain_simd(xb, yb, n);
            CHECK(std::memcmp(&hd, &ad, sizeof(double)) == 0);
        }
    }

    // Short optional norms on both sides of the plain sum window.
    {
        for (std::size_t n = 2; n < 8; ++n) {
            double low[7] = {std::ldexp(1.0, -420), 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
            double high[7] = {std::nextafter(std::ldexp(1.0, 400), std::numeric_limits<double>::infinity()),
                              0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
            double inside[7] = {1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0};
            for (const double *v : {low, high, inside}) {
                const double hn = rgsafemath::norm2_plain(v, n);
                const double an = rgsafemath_norm2_plain(v, n);
                CHECK(std::memcmp(&hn, &an, sizeof(double)) == 0);
            }
        }
    }

    // An unaligned optional pointer returns the optional C ABI result.
    {
        alignas(double) unsigned char bx[8 * 8 + 8];
        alignas(double) unsigned char by[8 * 8 + 8];
        double xs8[8] = {1.0, -2.0, 3.0, -4.0, 5.0, -6.0, 7.0, -8.0};
        double ys8[8] = {0.5, 0.25, -1.0, 2.0, 1.5, -0.75, 0.125, 3.0};
        std::memcpy(bx + 4, xs8, sizeof xs8);
        std::memcpy(by + 4, ys8, sizeof ys8);
        const double *ux = reinterpret_cast<const double *>(bx + 4);
        const double *uy = reinterpret_cast<const double *>(by + 4);
        for (std::size_t n : {std::size_t(3), std::size_t(8)}) {
            const double hn = rgsafemath::norm2_plain(ux, n);
            const double an = rgsafemath_norm2_plain(ux, n);
            CHECK(std::memcmp(&hn, &an, sizeof(double)) == 0);
            const double hd = rgsafemath::dot_plain_simd(ux, uy, n);
            const double ad = rgsafemath_dot_plain_simd(ux, uy, n);
            CHECK(std::memcmp(&hd, &ad, sizeof(double)) == 0);
        }
    }

    {
        double xs[3] = {3.0, 4.0, 12.0};
        double ys[3] = {1.0, 2.0, 2.0};
        rgsafemath_walk_options_t opts{};
        opts.walk = 0;
        opts.prefetch_from_profile = 1;
        opts.parallel_threshold = 0;
        opts.chunk_elems = 4096;
        CHECK(rgsafemath::norm2_plain_walk(xs, 3, opts) == rgsafemath_norm2_plain(xs, 3));
        opts.walk = 2;
        CHECK(rgsafemath::dot_plain_walk(xs, ys, 3, opts) == rgsafemath_dot_plain_simd(xs, ys, 3));
        CHECK(rgsafemath::norm2_plain_unguarded3(xs) == 13.0);
        CHECK(rgsafemath::dot_plain_unguarded3(xs, ys) == 35.0);
        rgsafemath_grid_layout_t layout{};
        layout.dim = 2;
        layout.order = 3;
        layout.vector = 0;
        layout.extent[0] = 3; layout.extent[1] = 3; layout.extent[2] = 1;
        CHECK(rgsafemath::grid_scalars(layout) == 9);
        std::uint64_t idx = 0;
        std::uint64_t cell[3] = {0, 0, 0};
        CHECK(rgsafemath::grid_index(layout, 2, 1, 0, &idx) == RGSAFEMATH_OK);
        CHECK(rgsafemath::grid_cell(layout, idx, cell) == RGSAFEMATH_OK);
        CHECK(cell[0] == 2 && cell[1] == 1);
        double src[9];
        double mid[9];
        double back[9];
        for (int i = 0; i < 9; ++i) src[i] = static_cast<double>(i);
        CHECK(rgsafemath::grid_from_row_major(layout, src, 9, mid, 9) == RGSAFEMATH_OK);
        CHECK(rgsafemath::grid_to_row_major(layout, mid, 9, back, 9) == RGSAFEMATH_OK);
        for (int i = 0; i < 9; ++i) CHECK(back[i] == src[i]);
        double st[9];
        CHECK(rgsafemath::grid_stencil(layout, mid, st, 9, 1, 0) == RGSAFEMATH_OK);
        rgsafemath_grid_stencil_options_t sopt = rgsafemath::grid_stencil_options_default();
        double st2[9];
        for (std::uint32_t body = 0; body <= 10; ++body) {
            sopt.body = body;
            CHECK(rgsafemath::grid_stencil_with(layout, mid, st2, 9, 1, sopt) == RGSAFEMATH_OK);
            if (body != 6 && body != 7) {
                for (int i = 0; i < 9; ++i) CHECK(std::memcmp(&st[i], &st2[i], sizeof(double)) == 0);
            }
        }
        rgsafemath_grid_neighbors_t *nb = rgsafemath::grid_neighbors_new(layout, 1);
        CHECK(nb != nullptr);
        sopt = rgsafemath::grid_stencil_options_default();
        sopt.body = 4;
        CHECK(rgsafemath::grid_neighbors_stencil(nb, mid, st2, 9, sopt) == RGSAFEMATH_OK);
        for (int i = 0; i < 9; ++i) CHECK(std::memcmp(&st[i], &st2[i], sizeof(double)) == 0);
        rgsafemath::grid_neighbors_free(nb);
        rgsafemath_grid_layout_t row{};
        row.dim = 2;
        row.order = 0;
        row.vector = 0;
        row.extent[0] = 5; row.extent[1] = 7; row.extent[2] = 1;
        double grid[35];
        double want[35];
        double inline_out[35];
        for (int i = 0; i < 35; ++i) grid[i] = static_cast<double>(i % 5) - 2.0;
        CHECK(rgsafemath::grid_stencil(row, grid, want, 35, 1, 0) == RGSAFEMATH_OK);
        rgsafemath::grid_stencil_row_major_2d_periodic(grid, inline_out, 5, 7);
        for (int i = 0; i < 35; ++i) CHECK(std::memcmp(&want[i], &inline_out[i], sizeof(double)) == 0);
    }

    // Short certified kernels stay bit-identical to the C ABI, including the
    // baseline inline and the packed rows of widths 1, 2, and 3.
    {
        const double pool[] = {
            0.0,
            -0.0,
            1.0,
            -2.5,
            1.0e16,
            1.0,
            -1.0e16,
            3.25,
            -0.125,
            1.0e200,
            1.0e-200,
            std::numeric_limits<double>::quiet_NaN(),
            std::numeric_limits<double>::infinity(),
            -std::numeric_limits<double>::infinity(),
            1.0e-320};
        auto same = [](double a, double b) {
            return std::memcmp(&a, &b, sizeof(double)) == 0;
        };
        for (std::size_t n = 1; n < 8; ++n) {
            double x[7];
            double y[7];
            for (std::size_t i = 0; i < n; ++i) {
                x[i] = pool[(i * 3) % 15];
                y[i] = pool[(i * 5 + 1) % 15];
            }
            CHECK(same(rgsafemath::dot2(x, y, n), rgsafemath_dot2(x, y, n)));
            CHECK(same(rgsafemath::blue_norm2(x, n), rgsafemath_blue_norm2(x, n)));
        }
        for (std::size_t cols : {std::size_t{1}, std::size_t{2}, std::size_t{3}, std::size_t{4},
                                 std::size_t{7}}) {
            const std::size_t rows = 11;
            std::vector<double> mat(rows * cols);
            std::vector<double> other(rows * cols);
            std::vector<double> norms(rows);
            std::vector<double> dots(rows);
            for (std::size_t i = 0; i < mat.size(); ++i) {
                mat[i] = pool[i % 15];
                other[i] = pool[(i + 4) % 15];
            }
            rgsafemath::blue_norm2_rows(mat.data(), rows, cols, norms.data());
            rgsafemath::dot2_rows(mat.data(), other.data(), rows, cols, dots.data());
            std::vector<double> from_c(rows);
            std::vector<double> dots_c(rows);
            CHECK(rgsafemath_blue_norm2_rows(mat.data(), rows, cols, from_c.data()) == 0);
            CHECK(rgsafemath_dot2_rows(mat.data(), other.data(), rows, cols, dots_c.data()) == 0);
            for (std::size_t r = 0; r < rows; ++r) {
                const double *a = mat.data() + r * cols;
                const double *b = other.data() + r * cols;
                CHECK(same(norms[r], rgsafemath_blue_norm2(a, cols)));
                CHECK(same(dots[r], rgsafemath_dot2(a, b, cols)));
                CHECK(same(from_c[r], rgsafemath_blue_norm2(a, cols)));
                CHECK(same(dots_c[r], rgsafemath_dot2(a, b, cols)));
            }
        }
        const std::vector<double> row3 = {1.0e16, 1.0, -1.0e16, 1.0e16, 1.0, -1.0e16};
        const auto spanned = rgsafemath::dot2_rows(row3, row3, 2, 3);
        CHECK(spanned.size() == 2);
        CHECK(same(spanned[0], rgsafemath_dot2(row3.data(), row3.data(), 3)));

        double row_out[6];
        rgsafemath::sum2_rows(row3.data(), 2, 3, row_out);
        CHECK(row_out[0] == 1.0 && row_out[1] == 1.0);
        rgsafemath::mean2_rows(row3.data(), 2, 3, row_out);
        CHECK(row_out[1] == rgsafemath::mean2(row3.data(), 3));
        CHECK(row_out[1] == rgsafemath::mean2_by(row3.data(), 3, 3.0) && row_out[1] == 1.0 / 3.0);
        rgsafemath::repro_dot_rows(row3.data(), row3.data(), 2, 3, row_out);
        CHECK(same(row_out[1], rgsafemath_repro_dot(row3.data(), row3.data(), 3)));
        rgsafemath::log_sum_exp_rows(row3.data(), 2, 3, row_out);
        CHECK(row_out[0] == 1.0e16);
        rgsafemath::log_softmax_rows(row3.data(), 2, 3, row_out);
        CHECK(row_out[3] == 0.0 && row_out[4] == -1.0e16);
        CHECK(rgsafemath::sigmoid_certified(0.0) == 0.5);
        CHECK(rgsafemath::log_sigmoid_certified(-1.0e5) == -1.0e5);
        double unit[3] = {-1.0, 0.0, 40.0};
        double image[3];
        CHECK(rgsafemath_sigmoid_slice(unit, image, 3) == RGSAFEMATH_OK);
        CHECK(image[0] == rgsafemath::sigmoid_certified(-1.0) && image[1] == 0.5);
        CHECK(rgsafemath_log_sigmoid_slice(unit, image, 3) == RGSAFEMATH_OK);
        CHECK(image[2] == rgsafemath::log_sigmoid_certified(40.0));
        CHECK(rgsafemath_log1mexp_slice(unit, unit, 3) == RGSAFEMATH_OK);
        CHECK(unit[2] == rgsafemath::log1mexp(40.0));

    }

    const rgsafemath_binary128_t one{0, 0x3fff000000000000ULL};
    const auto two = rgsafemath::binary128_add(one, one);
    CHECK(two.lo == 0 && two.hi == 0x4000000000000000ULL);
    const auto tenth = rgsafemath::binary128_parse("0.1");
    CHECK(tenth.lo == 0x999999999999999aULL && tenth.hi == 0x3ffb999999999999ULL);
    rgsafemath_binary128_t lhs[4] = {one, one, one, one};
    rgsafemath_binary128_t rhs[4] = {one, one, one, one};
    rgsafemath_binary128_t got[4]{};
    rgsafemath::binary128_add_slice(lhs, rhs, got);
    CHECK(got[3].hi == two.hi);
#if defined(RGSAFEMATH_HAS_FLOAT128)
    const rgsafemath::binary128_float_t one_q = 1.0;
    const auto from_q = rgsafemath::binary128_from_float128(one_q);
    CHECK(from_q.lo == one.lo && from_q.hi == one.hi);
    const auto back_q = rgsafemath::binary128_to_float128(two);
    CHECK(back_q == static_cast<rgsafemath::binary128_float_t>(2.0));
#endif
    if (check_binary128_short_sqrt() != EXIT_SUCCESS) {
        return EXIT_FAILURE;
    }

    std::cout << "C++20 API tests PASSED\n";
    return EXIT_SUCCESS;
}
