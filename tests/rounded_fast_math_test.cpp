// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Rohit Goswami
//
// Compiled with -ffast-math, where the compiler may reorder the error
// bounds. The proofs then claim nothing and leave their output alone.

#include <rgsafemath_eigensystem.hpp>

#include <array>

int main() {
    using namespace rgsafemath;
    const std::array<double, 4> a{19., -12., -12., 26.};
    const std::array<double, 2> b{7., 14.}, low{};
    const std::array<double, 2> exact{1., 1.};
    std::array<double, 2> x{42., 42.};
    if (certify_spd_solution_cm(a, 2, b, exact, low, x) != SolveStatus::inconclusive)
        return 1;
    if (x != std::array<double, 2>{42., 42.}) return 2;
    std::array<double, 4> q{0.8, 0.6, -0.6, 0.8};
    std::array<double, 2> values{10., 35.};
    if (rounded_symmetric_eigen_cm(a, values, q) != SolveStatus::inconclusive) return 3;

    std::array<double, 2> h{1., 2.}, l{3., 4.}, rad{5., 6.};
    if (compensated_spd_residual_cm(a, 2, b, exact, h, l, rad) != SolveStatus::inconclusive)
        return 4;
    if (h != (std::array<double, 2>{1., 2.})) return 5;

    std::array<double, 2> qout{7., 8.};
    auto trivial = [](std::span<double> v) { v[0] = 1.; v[1] = 1.; return true; };
    if (rounded_spd_queries_cm(a, 2, b, q, qout, 5.0, trivial) != SolveStatus::inconclusive)
        return 6;
    if (qout != (std::array<double, 2>{7., 8.})) return 7;

    const std::array<double, 2> dfloor{5.0, 5.0};
    if (rounded_spd_queries_diag_cm(a, 2, b, q, qout, dfloor, trivial) !=
        SolveStatus::inconclusive)
        return 8;
    if (qout != (std::array<double, 2>{7., 8.})) return 9;

    if (certify_spd_queries_dual_cm(a, 2, b, exact, q, q, qout, 5.0) !=
        SolveStatus::inconclusive)
        return 10;
    if (qout != (std::array<double, 2>{7., 8.})) return 11;
    return 0;
}
