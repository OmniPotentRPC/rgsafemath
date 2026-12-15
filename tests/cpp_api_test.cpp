// MIT License — Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>
#include "rgsafemath.hpp"

#include <cmath>
#include <cstdlib>
#include <iostream>
#include <vector>

#define CHECK(cond)                                                               \
    do {                                                                          \
        if (!(cond)) {                                                            \
            std::cerr << "CHECK failed at " << __FILE__ << ":" << __LINE__        \
                      << ": " << #cond << "\n";                                   \
            return EXIT_FAILURE;                                                  \
        }                                                                         \
    } while (0)

int main() {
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
    CHECK(std::fabs(rgsafemath::half_minus_atan_over_pi(1.0e8) - 1.0 / (M_PI * 1.0e8)) < 1e-22);

    CHECK(std::fabs(rgsafemath::erfcx_certified(1.0) - 0.42758357615580706) < 1e-15);
    CHECK(std::fabs(rgsafemath::erfc_certified(1.0) - 0.15729920705028513) < 1e-15);
    CHECK(std::fabs(rgsafemath::lambert_w0_certified(1.0) - 0.5671432904097838) < 1e-15);
    CHECK(std::fabs(rgsafemath::phi2_certified(1e-12) - (0.5 + 1e-12 / 6.0)) < 1e-15);
    CHECK(rgsafemath::sinpi_certified(5.0) == 0.0);
    CHECK(rgsafemath::cospi_certified(2.5) == 0.0);

    std::cout << "C++20 API tests PASSED\n";
    return EXIT_SUCCESS;
}
