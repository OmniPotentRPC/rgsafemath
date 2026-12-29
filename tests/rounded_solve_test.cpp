// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Rohit Goswami

#include <rgsafemath_solve.hpp>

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
    using Four = std::array<double, 4>;
    constexpr Four a = {4.0, 1.0, 1.0, 3.0};
    constexpr Four b = {1.0, 2.0, 3.0, -1.0};
    constexpr Four expected = {1.0/11, 7.0/11, 10.0/11, -7.0/11};
    for (const double sign : {-1.0, 1.0}) {
        int calls = 0;
        auto solve = [&](std::span<double> x) {
            ++calls;
            for (std::size_t j = 0; j < x.size(); j += 2) {
                const double u = x[j], v = x[j + 1];
                x[j] = (3.0 * u - v) / 11.0;
                x[j+1] = (4.0 * v - u) / 11.0;
                if (calls == 1) {
                    x[j] = std::nextafter(x[j], sign);
                    x[j+1] = std::nextafter(x[j+1], -sign);
                }
            }
            return true;
        };
        auto result = b;
        CHECK(rounded_spd_solve_cm(a, 2, result, result, solve) == certified);
        CHECK(calls == 2);
        CHECK(result == expected);
    }

    // Matrix inspection and residuals can use a caller-owned team. A
    // partial sweep must never publish its answer or feed another solve.
    for (const int sweep : {1, 2}) {
        for (const int fault : {0, 1, 2, 3, 4}) {
            int solves = 0;
            auto solve = [&](std::span<double> x) {
                ++solves;
                for (std::size_t j = 0; j < x.size(); j += 2) {
                    const double u = x[j], v = x[j + 1];
                    x[j] = (3.0 * u - v) / 11.0;
                    x[j + 1] = (4.0 * v - u) / 11.0;
                }
                return true;
            };
            auto rows = [&](std::size_t n, auto work) {
                for (std::size_t i = n; i-- > 0;) {
                    if (solves == sweep && fault == 1 && i == 0) continue;
                    if (solves == sweep && fault == 4) std::fesetround(FE_DOWNWARD);
                    work(i);
                    if (solves == sweep && fault == 4) std::fesetround(FE_TONEAREST);
                }
                if (solves == sweep && fault == 2) work(0);
                if (solves == sweep && fault == 3) work(n);
            };
            auto result = b;
            const auto status = rounded_spd_solve_cm(a, 2, result, result, solve, rows);
            CHECK(status == (fault ? inconclusive : certified));
            CHECK(solves == (fault ? sweep : 2));
            CHECK(result == (fault ? b : expected));
        }
    }
    {
        auto result = b;
        CHECK(rounded_spd_solve_cm(a, 2, b, result,
            [](std::span<double>) { return false; },
            [](std::size_t, auto work) { work(0); work(0); }) == inconclusive);
        CHECK(result == b);
    }

    // Simulate a device preconditioner that recovers twelve bits per solve.
    // Rounding each update into a single double would stall near 1/3.
    {
        constexpr Four three = {3, 0, 0, 3};
        constexpr Pair rhs = {1, -1};
        constexpr Pair exact = {1.0 / 3.0, -1.0 / 3.0};
        int calls = 0;
        Pair out{};
        auto biased = [&](std::span<double> x) {
            ++calls;
            for (double& value : x) value = (1.0 - 0x1p-12) * value / 3.0;
            return true;
        };
        CHECK(rounded_spd_solve_cm(three, 2, rhs, out, biased) == certified);
        CHECK(calls > 2);
        CHECK(out == exact);
        auto stalled = [](std::span<double> x) {
            std::fill(x.begin(), x.end(), 0.0);
            return true;
        };
        CHECK(rounded_spd_solve_cm(three, 2, rhs, out, stalled) == inconclusive);
        CHECK(out == exact);
    }

    // A nonzero column norm cannot bound the error at an exact zero to
    // half the distance to the smallest subnormal. Both cancellations
    // share a right-hand side with a non-dyadic solution.
    {
        constexpr std::array<double, 9> blocks{4, 1, 0, 1, 3, 0, 0, 0, 3};
        constexpr std::array<double, 6> rhs{1, 3, 1, 4, 1, -1};
        constexpr std::array<double, 6> exact{0, 1, 1.0 / 3, 1, 0, -1.0 / 3};
        auto solve = [](std::span<double> x) {
            for (std::size_t i = 0; i < x.size(); i += 3) {
                const double u = x[i], v = x[i + 1];
                x[i] = (3 * u - v) / 11;
                x[i + 1] = (4 * v - u) / 11;
                x[i + 2] /= 3;
            }
            return true;
        };
        auto result = rhs;
        CHECK(rounded_spd_solve_cm(blocks, 3, result, result, solve) == certified);
        CHECK(result == exact);
        CHECK(!std::signbit(result[0]) && !std::signbit(result[4]));
    }

    // The same proof has to work without strict diagonal dominance.
    {
        constexpr std::array<double, 9> dense{6, 3, 3, 3, 6, 3, 3, 3, 6};
        std::array<double, 3> rhs{1, 2, 1};
        auto solve = [](std::span<double> x) {
            const double t = (x[0] + x[1] + x[2]) / 4;
            for (auto& v : x) v = (v - t) / 3;
            return true;
        };
        CHECK(rounded_spd_solve_cm(dense, 3, rhs, rhs, solve) == certified);
        CHECK(rhs[0] == 0 && rhs[1] == 1.0 / 3 && rhs[2] == 0);
    }

    // A proposed zero is evidence only if the original matrix maps the
    // scaled column to the exact right-hand side. A tiny coupling rejects
    // the proposal even when the solver never sees its residual.
    {
        constexpr double d = std::numeric_limits<double>::denorm_min();
        constexpr Four coupled{1, d, d, 3};
        constexpr Pair rhs{0, 1};
        Pair result{7, 9};
        auto incomplete = [](std::span<double> x) {
            x[0] = 0;
            x[1] /= 3;
            return true;
        };
        CHECK(rounded_spd_solve_cm(coupled, 2, rhs, result, incomplete) == inconclusive);
        CHECK(result[0] == 7 && result[1] == 9);

        constexpr Four singular{0, 0, 0, 3};
        CHECK(rounded_spd_solve_cm(singular, 2, rhs, result, incomplete) == inconclusive);
        CHECK(result[0] == 7 && result[1] == 9);
    }

    // A wide batch exceeds the residual cache. Replaying each component
    // must handle the same cancellation, corrections and in-place output.
    {
        constexpr Four three = {3, 0, 0, 3};
        std::vector<double> many(8192, 1.0);
        for (std::size_t i = 1; i < many.size(); i += 2) many[i] = -1.0;
        int calls = 0;
        auto biased = [&](std::span<double> x) {
            ++calls;
            for (double& value : x) value = (1.0 - 0x1p-12) * value / 3.0;
            return true;
        };
        CHECK(rounded_spd_solve_cm(three, 2, many, many, biased) == certified);
        CHECK(calls > 2);
        for (std::size_t i = 0; i < many.size(); ++i)
            CHECK(many[i] == (i % 2 ? -1.0 : 1.0) / 3.0);
    }

    // Both halfway parities. The two-term point is an exact solution.
    constexpr Four ties = {1, -0.5, -0.5, 1.25};
    for (double k : {1.0, 3.0}) {
        Pair out{};
        const Pair rhs = {1, -0.5 + k * 0x1p-52};
        const Pair hi = {1, k * 0x1p-52};
        const Pair lo = {k * 0x1p-53, 0.0};
        CHECK(certify_spd_solution_cm(ties, 2, rhs, hi, lo, out) == certified);
        CHECK(out[0] == (k == 1.0 ? 1.0 : 1.0 + 0x1p-51));
        CHECK(out[1] == hi[1]);
    }

    constexpr Four shifted = {1, 2, 2, 5};
    const Pair ones = {1, 1}, zero{}, rhs = {3, 7}, tiny = {0x1p-90, 0};
    Pair result{};
    CHECK(certify_spd_solution_cm(shifted, 2, rhs, ones, tiny, result) == certified);
    CHECK(result == ones);
    const Pair sentinel = {8, 9};
    result = sentinel;
    const Pair wrong = {1, 1.0 + 0x1p-52};
    CHECK(certify_spd_solution_cm(shifted, 2, rhs, wrong, zero, result) == inconclusive);
    CHECK(result == sentinel);
    constexpr Four singular = {1, 1, 1, 1};
    CHECK(certify_spd_solution_cm(singular, 2, zero, zero, zero, result) == inconclusive);
    constexpr Four asymmetric = {1, 2, 3, 9};
    CHECK(certify_spd_solution_cm(asymmetric, 2, rhs, ones, zero, result) == invalid_input);
    CHECK(certify_spd_solution_cm(a, 0, rhs, ones, zero, result) == invalid_input);
    CHECK(certify_spd_solution_cm(a, 2, b, ones, zero, result) == invalid_input);
    CHECK(certify_spd_solution_cm(a, 2, rhs, ones,
                                  Pair{std::numeric_limits<double>::infinity(), 0},
                                  result) == invalid_input);

    // A nonzero residual below the smallest subnormal must not be
    // interpreted as an exact solution.
    const double d = std::numeric_limits<double>::denorm_min();
    constexpr Four diagonal = {1.0 + 0x1p-52, 0, 0, 1};
    CHECK(certify_spd_solution_cm(diagonal, 2, Pair{d, 1}, Pair{d, 1}, zero, result)
          == inconclusive);
    int calls = 0;
    CHECK(rounded_spd_solve_cm(a, 2, rhs, result,
          [&](std::span<double>) { return ++calls == 1; }) == solver_failed);
    CHECK(calls == 2);
    CHECK(result == sentinel);
    CHECK(rounded_spd_solve_cm(a, 2, rhs, result, [](std::span<double> x) {
        x.front() = std::numeric_limits<double>::quiet_NaN();
        return true;
    }) == solver_failed);
    CHECK(result == sentinel);
    return 0;
}
