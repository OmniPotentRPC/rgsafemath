// MIT License — Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>
#include "rgsafemath.hpp"
#include "rgsafemath_dlpack.h"
#include "rgsafemath_eigen.hpp"

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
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

    // v0.3.0: f16/bf16 & zero-copy DLPack DLTensor dispatch
    std::vector<uint16_t> f16_max(100, rgsafemath_f64_to_f16(65504.0));
    CHECK(rgsafemath::sum_f16(f16_max.data(), f16_max.size()) == 6550400.0);
    int64_t shape[1] = {static_cast<int64_t>(f16_max.size())};
    int64_t strides[1] = {1};
    DLTensor dl{f16_max.data(), {kDLCPU, 0}, 1, {kDLFloat, 16, 1}, shape, strides, 0};
    double dl_out = 0.0;
    CHECK(rgsafemath_dlpack_repro_sum(&dl, &dl_out) == RGSAFEMATH_OK);
    CHECK(dl_out == 6550400.0);

    std::cout << "C++20 API tests PASSED\n";
    return EXIT_SUCCESS;
}
