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
    return 0;
}
