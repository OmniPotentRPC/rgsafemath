// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Rohit Goswami

#ifndef RGSAFEMATH_SOLVE_HPP
#define RGSAFEMATH_SOLVE_HPP

#include "rgsafemath.h"
#include "rgsafemath_exact.hpp"

#include <algorithm>
#include <array>
#include <cfenv>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <vector>

namespace rgsafemath {

/// @brief Only certified commits the output. An inconclusive bound says
/// nothing about the accuracy of the vendor solve or definiteness of A.
enum class SolveStatus { certified, inconclusive, invalid_input, solver_failed };

namespace solve_detail {
constexpr double infinity = std::numeric_limits<double>::infinity();

inline bool environment_ok() noexcept {
    // The shifted Cholesky proof and the outward quotient require ordinary
    // IEEE arithmetic. A device runtime may change the host environment,
    // and fast-math flags let the compiler reorder the bounds themselves.
#if defined(__FAST_MATH__) || defined(__ASSOCIATIVE_MATH__) || \
    defined(__RECIPROCAL_MATH__) || defined(_M_FP_FAST) || \
    (defined(__FINITE_MATH_ONLY__) && __FINITE_MATH_ONLY__)
    return false;
#else
    volatile double tiny = std::numeric_limits<double>::denorm_min();
    volatile double twice = tiny + tiny;
    return std::fegetround() == FE_TONEAREST && twice > tiny && tiny > 0.0;
#endif
}

inline bool finite(std::span<const double> x) {
    return std::all_of(x.begin(), x.end(), [](double v) { return std::isfinite(v); });
}

// A lower bound on twice the distance from the exact candidate to
// either halfway boundary of its rounding cell. Using adjacent numbers
// handles the unequal gaps at a power of two.
using Terms = std::span<const std::span<const double>>;
inline double twice_margin(Terms terms, std::size_t index, double rounded) {
    const double down = std::nextafter(rounded, -infinity);
    const double up = std::nextafter(rounded, infinity);
    if (!std::isfinite(down) || !std::isfinite(up)) return 0.0;
    ExactAccumulator<1> left, right;
    for (auto term : terms) {
        const double value = term[index];
        left.add(value);
        left.add(value);
        right.add(-value);
        right.add(-value);
    }
    left.add(-down);
    left.add(-rounded);
    right.add(up);
    right.add(rounded);
    const double gap = std::min(left.value(), right.value());
    return gap > 0.0 ? std::nextafter(gap, 0.0) : 0.0;
}

// A rounded zero can hide a product smaller than 2^-1075. Only the
// accumulator digits distinguish it from exact cancellation.
inline double magnitude_bound(ExactAccumulator<2>& sum, double rounded) {
    const double value = std::abs(rounded);
    if (value == 0.0) {
        sum.normalize();
        if (std::all_of(sum.limbs(), sum.limbs() + sum.kLimbs,
                        [](std::int64_t digit) { return digit == 0; }))
            return 0.0;
    }
    return std::nextafter(value, infinity);
}

inline double required_floor(double norm, double margin) {
    if (norm == 0.0) return 0.0;
    if (!(margin > 0.0)) return infinity;
    return 2.0 * std::nextafter(norm / margin, infinity);
}

// Inspect the original matrix once, independently of the solver's
// triangle. A positive row slack implies a lower bound on invertibility.
inline SolveStatus inspect(std::span<const double> a, std::size_t n,
                           std::span<const double> b, std::span<double> result,
                           double& dominance) {
    if (n == 0 || a.size() / n != n || a.size() % n || b.empty() ||
        b.size() % n || result.size() != b.size() || !finite(b))
        return SolveStatus::invalid_input;
    if (!environment_ok()) return SolveStatus::inconclusive;

    dominance = infinity;
    for (std::size_t i = 0; i < n; ++i) {
        ExactAccumulator<1> slack;
        const double* row = a.data() + i * n;
        for (std::size_t j = 0; j < n; ++j) {
            if (!std::isfinite(row[j]) || (j < i && row[j] != a[j * n + i]))
                return SolveStatus::invalid_input;
            slack.add(i == j ? row[j] : -std::abs(row[j]));
        }
        dominance = std::min(dominance, std::nextafter(slack.value(), -infinity));
    }

    return SolveStatus::certified;
}

inline SolveStatus check_solution(std::span<const double> a, std::size_t n,
                                  std::span<const double> b, Terms terms,
                                  std::span<double> result, double dominance,
                                  std::span<double> next) {
    if (!environment_ok()) return SolveStatus::inconclusive;
    std::vector<double> rounded(b.size());
    double required_inf = 0.0, required_two = 0.0;
    for (std::size_t col = 0; col < b.size(); col += n) {
        ExactAccumulator<1> residual_one;
        double residual_inf = 0.0, margin = infinity;
        for (std::size_t i = 0; i < n; ++i) {
            const std::size_t k = col + i;
            ExactAccumulator<1> point;
            for (auto term : terms) point.add(term[k]);
            rounded[k] = point.value();
            if (!std::isfinite(rounded[k])) return SolveStatus::inconclusive;
            margin = std::min(margin, twice_margin(terms, k, rounded[k]));

            // Accumulate all products before rounding. Repeatedly
            // updating a rounded residual loses the error being tested.
            ExactAccumulator<2> residual;
            residual.add(b[k]);
            const double* row = a.data() + i * n;
            for (auto term : terms)
                for (std::size_t j = 0; j < n; ++j)
                    residual.addProduct(-row[j], term[col + j]);
            const double signed_value = residual.value();
            if (!next.empty()) next[k] = signed_value;
            const double r = magnitude_bound(residual, signed_value);
            if (!std::isfinite(r)) return SolveStatus::inconclusive;
            residual_inf = std::max(residual_inf, r);
            residual_one.add(r);
        }
        if (residual_inf == 0.0) continue;
        required_inf = std::max(required_inf, required_floor(residual_inf, margin));
        const double one = std::nextafter(residual_one.value(), infinity);
        required_two = std::max(required_two, required_floor(one, margin));
    }

    // At the component of largest error e, |A e|_inf >= dominance |e|_inf.
    // Otherwise prove A > s I and use |e|_inf <= |r|_2 / s <= |r|_1 / s.
    // An exact zero residual still requires a proof of nonsingularity.
    if (!(dominance > required_inf)) {
        std::int32_t proved = 0;
        if (!std::isfinite(required_two) ||
            rgsafemath_proves_positive_definite(a.data(), n, RGSAFEMATH_ORDER_COL_MAJOR,
                                               -required_two, &proved) != RGSAFEMATH_OK ||
            proved != 1)
            return SolveStatus::inconclusive;
    }
    std::copy(rounded.begin(), rounded.end(), result.begin());
    return SolveStatus::certified;
}

}  // namespace solve_detail

/// @brief Prove nearest-even rounding of the solution of A X = B.
///
/// A is the full symmetric column-major matrix. B, high, low and result
/// have n rows and the same number of columns. The candidate high + low
/// is interpreted as an exact sum. Neither its origin nor the quality of
/// the device factor is an assumption. Output may alias an input.
inline SolveStatus certify_spd_solution_cm(
    std::span<const double> a, std::size_t n, std::span<const double> b,
    std::span<const double> high, std::span<const double> low,
    std::span<double> result) {
    if (high.size() != b.size() || low.size() != b.size() ||
        !solve_detail::finite(high) || !solve_detail::finite(low))
        return SolveStatus::invalid_input;
    double dominance;
    const auto status = solve_detail::inspect(a, n, b, result, dominance);
    if (status != SolveStatus::certified) return status;
    const std::array terms{high, low};
    return solve_detail::check_solution(a, n, b, terms, result, dominance, {});
}

/// @brief Reuse a vendor factor for the initial solve and corrections.
/// solve replaces the column-major right-hand sides in place and returns
/// true after synchronization and checking device and solver status.
template<class Solve>
SolveStatus rounded_spd_solve_cm(std::span<const double> a, std::size_t n,
                                 std::span<const double> b, std::span<double> result,
                                 Solve&& solve) {
    double dominance;
    const auto input = solve_detail::inspect(a, n, b, result, dominance);
    if (input != SolveStatus::certified) return input;

    // Retain corrections as an expansion. Summing them into the leading
    // term loses the very bits needed to decide a hard rounding case.
    constexpr std::size_t limit = 6;
    std::array<std::vector<double>, limit> data;
    std::array<std::span<const double>, limit> terms;
    data[0].assign(b.begin(), b.end());
    for (std::size_t k = 0; k < limit; ++k) {
        if (!solve(std::span<double>(data[k])) || !solve_detail::finite(data[k]))
            return SolveStatus::solver_failed;
        if (!solve_detail::environment_ok()) return SolveStatus::inconclusive;
        terms[k] = data[k];
        std::span<double> next;
        if (k + 1 < limit) {
            data[k + 1].resize(b.size());
            next = data[k + 1];
        }
        if (k == 0) {
            if (rgsafemath_gemm_exact_residual_cm(
                    a.data(), terms[0].data(), b.data(), n, n, b.size() / n,
                    next.data()) != RGSAFEMATH_OK || !solve_detail::finite(next))
                return SolveStatus::inconclusive;
        } else {
            auto status = solve_detail::check_solution(
                a, n, b, solve_detail::Terms(terms).first(k + 1), result,
                dominance, next);
            if (status != SolveStatus::inconclusive || !solve_detail::finite(next) ||
                std::none_of(next.begin(), next.end(), [](double v) { return v != 0; }))
                return status;
        }
    }
    return SolveStatus::inconclusive;
}

}  // namespace rgsafemath
#endif
