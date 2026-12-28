// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Rohit Goswami

#include <rgsafemath_eigensystem.hpp>

#include <array>
#include <bit>
#include <cstdio>
#include <limits>

#define CHECK(condition) do { if (!(condition)) { \
    std::fprintf(stderr, "%d: %s\n", __LINE__, #condition); return 1; \
} } while (false)

int main() {
    using namespace rgsafemath;
    using enum SolveStatus;
    using Pair = std::array<double, 2>;
    using Matrix = std::array<double, 4>;
    // Eigenvalues 10,35 and unit vectors (4,3)/5, (-3,4)/5.
    const Matrix a{19., -12., -12., 26.};
    const Matrix exact{0.8, 0.6, -0.6, 0.8};
    const Pair roots{10., 35.};
    for (const double sign : {1., -1.}) {
        Pair values{10.000000000000004, 34.99999999999999};
        Matrix q{sign * 0.800000000000001, sign * 0.6, 0.6, -0.8};
        const auto backwards = [](std::size_t n, auto work) {
            while (n) work(--n);
        };
        CHECK(rounded_symmetric_eigen_cm(a, values, q, backwards) == certified);
        CHECK(q == exact);
        CHECK(values == roots);
    }
    // Repeated absolute pivot: fix the sign by the first rounded component.
    const double c = 0x1.6a09e667f3bcdp-1;
    Matrix q{-c, c, -c, -c};
    Pair values{1., 3.};
    CHECK(rounded_symmetric_eigen_cm(Matrix{2., 1., 1., 2.}, values, q) == certified);
    CHECK((q == Matrix{c, -c, c, c}));
    CHECK((values == Pair{1., 3.}));

    const double tiny = std::numeric_limits<double>::denorm_min();
    const Matrix diagonal{tiny, 0., 0., 1.};
    values = {tiny, 1.};
    q = {-1., 0., -0., 1.};
    CHECK(rounded_symmetric_eigen_cm(diagonal, values, q) == certified);
    CHECK((q == Matrix{1., 0., 0., 1.}));
    CHECK(!std::signbit(q[1]) && !std::signbit(q[2]));
    CHECK(values[0] == tiny);

    // Duplicate columns cannot establish two eigenvalues. Neither the
    // good first column nor its corrected root may leak out on failure.
    q = {0.8, 0.6, 0.8, 0.6};
    values = {10.000000000000004, 35.};
    const auto saved = q;
    const auto original = values;
    CHECK(rounded_symmetric_eigen_cm(a, values, q) == inconclusive);
    CHECK(q == saved && values == original);
    q = exact;
    CHECK(rounded_symmetric_eigen_cm(a, values, q,
        [](std::size_t, auto work) { work(0); }) == inconclusive);
    CHECK(q == exact && values == original);
    CHECK(rounded_symmetric_eigen_cm(a, values, q,
        [](std::size_t, auto work) { work(0); work(1); work(0); }) == inconclusive);
    CHECK(rounded_symmetric_eigen_cm(a, values, q,
        [](std::size_t n, auto work) { work(n); }) == inconclusive);
    CHECK(q == exact && values == original);

    Matrix aliased = a;
    CHECK(rounded_symmetric_eigen_cm(aliased, values, aliased) == invalid_input);
    auto overlap = std::span<double>(aliased).subspan(1, 2);
    CHECK(rounded_symmetric_eigen_cm(a, overlap, aliased) == invalid_input);
    CHECK(rounded_symmetric_eigen_cm(aliased, overlap, q) == invalid_input);
    CHECK(aliased == a && q == exact && values == original);
    values = {2., 2.};
    CHECK(rounded_symmetric_eigen_cm(Matrix{2., 0., 0., 2.}, values, q) == inconclusive);
    values = {35., 10.};
    CHECK(rounded_symmetric_eigen_cm(a, values, q) == invalid_input);
    values = roots;
    CHECK(rounded_symmetric_eigen_cm(Matrix{1., 2., 3., 4.}, values, q) == invalid_input);
    CHECK(rounded_symmetric_eigen_cm({}, values, q) == invalid_input);
    q[0] = std::numeric_limits<double>::infinity();
    CHECK(rounded_symmetric_eigen_cm(a, values, q) == invalid_input);
    q = exact;
    CHECK(std::fesetround(FE_DOWNWARD) == 0);
    CHECK(rounded_symmetric_eigen_cm(a, values, q) == inconclusive);
    CHECK(std::fesetround(FE_TONEAREST) == 0);
    CHECK(values == roots && q == exact);
}
