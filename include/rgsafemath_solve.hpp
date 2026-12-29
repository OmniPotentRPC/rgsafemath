// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Rohit Goswami

#ifndef RGSAFEMATH_SOLVE_HPP
#define RGSAFEMATH_SOLVE_HPP

#include "rgsafemath.h"
#include "rgsafemath_exact.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cfenv>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numeric>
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

struct SerialColumns {
    template<class Work>
    void operator()(std::size_t n, Work work) const {
        for (std::size_t j = 0; j < n; ++j) work(j);
    }
};

// Each task owns disjoint output. A duplicate must stop before either
// worker can write the same element twice. Inspect the worker's rounding
// environment as well as the calling thread's.
template<class Executor, class Work>
bool checked_tasks(std::size_t n, Executor& executor, Work work) {
    std::vector<std::atomic<bool>> claimed(n);
    std::atomic<bool> failed{false};
    executor(n, [&](std::size_t j) {
        if (failed.load(std::memory_order_relaxed)) return;
        if (j >= n || claimed[j].exchange(true, std::memory_order_relaxed) ||
            !environment_ok() || !work(j))
            failed.store(true, std::memory_order_relaxed);
    });
    return environment_ok() && !failed.load(std::memory_order_relaxed) &&
           std::all_of(claimed.begin(), claimed.end(), [](const auto& done) {
               return done.load(std::memory_order_relaxed);
           });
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
inline bool exact_zero(ExactAccumulator<2>& sum) {
    sum.normalize();
    return sum.nonfinite() == 0 &&
           std::all_of(sum.limbs(), sum.limbs() + sum.kLimbs,
                       [](std::int64_t digit) { return digit == 0; });
}

inline double magnitude_bound(ExactAccumulator<2>& sum, double rounded) {
    if (rounded == 0.0 && exact_zero(sum)) return 0.0;
    return std::nextafter(std::abs(rounded), infinity);
}

// A component can vanish even when the other entries of the column are
// non-dyadic. A norm bound would then have to beat half a subnormal.
// Continued fractions only propose a small common denominator. The proof
// uses the original binary64 inputs and every digit of A p - q b.
constexpr std::uint64_t denominator_limit = 1u << 20;

inline std::uint64_t denominator(double x) {
    double fraction = std::abs(x - std::nearbyint(x));
    std::uint64_t prev = 0, q = 1;
    while (fraction >= 1.0 / denominator_limit) {
        const double inverse = 1.0 / fraction;
        const auto digit = static_cast<std::uint64_t>(inverse);
        const auto next = digit * q + prev;
        if (next > denominator_limit) break;
        prev = q;
        q = next;
        fraction = inverse - static_cast<double>(digit);
    }
    return q;
}

inline bool recover_column(std::span<const double> a, std::span<const double> b,
                           std::span<double> x) {
    // Try this only at a potential cancellation. No nonzero fraction
    // with a denominator in the search range can be this small.
    if (std::none_of(x.begin(), x.end(), [](double v) {
            return std::abs(v) < 0.5 / denominator_limit;
        }))
        return false;

    std::uint64_t q = 1;
    for (double value : x) {
        const auto d = denominator(value);
        q *= d / std::gcd(q, d);
        if (q > denominator_limit) return false;
    }
    const double scale = static_cast<double>(q);
    std::vector<double> p(x.size());
    for (std::size_t j = 0; j < x.size(); ++j) {
        if (std::abs(x[j]) > 0x1p53 / scale) return false;
        p[j] = std::nearbyint(x[j] * scale);
    }
    for (std::size_t i = 0; i < x.size(); ++i) {
        ExactAccumulator<2> residual;
        residual.addProduct(-scale, b[i]);
        for (std::size_t j = 0; j < x.size(); ++j)
            residual.addProduct(a[i * x.size() + j], p[j]);
        if (!exact_zero(residual)) return false;
    }
    // p and q are exactly representable. A single nearest-even division
    // rounds each quotient. An exact cancellation produces positive zero.
    for (std::size_t j = 0; j < x.size(); ++j)
        x[j] = p[j] == 0.0 ? 0.0 : p[j] / scale;
    return true;
}

inline double required_floor(double norm, double margin) {
    if (norm == 0.0) return 0.0;
    if (!(margin > 0.0)) return infinity;
    return 2.0 * std::nextafter(norm / margin, infinity);
}

// Inspect the original matrix once, independently of the solver's
// triangle. A positive row slack implies a lower bound on invertibility.
template<class Rows>
SolveStatus inspect(std::span<const double> a, std::size_t n,
                    std::span<const double> b, std::span<double> result,
                    double& dominance, Rows& rows) {
    if (n == 0 || a.size() / n != n || a.size() % n || b.empty() ||
        b.size() % n || result.size() != b.size() || !finite(b))
        return SolveStatus::invalid_input;
    if (!environment_ok()) return SolveStatus::inconclusive;

    std::vector<double> slack(n);
    std::atomic<bool> invalid{false};
    const bool complete = checked_tasks(n, rows, [&](std::size_t i) {
        ExactAccumulator<1> sum;
        const double* row = a.data() + i * n;
        for (std::size_t j = 0; j < n; ++j) {
            if (!std::isfinite(row[j]) || (j < i && row[j] != a[j * n + i])) {
                invalid.store(true, std::memory_order_relaxed);
                return false;
            }
            sum.add(i == j ? row[j] : -std::abs(row[j]));
        }
        slack[i] = std::nextafter(sum.value(), -infinity);
        return true;
    });
    if (invalid.load(std::memory_order_relaxed)) return SolveStatus::invalid_input;
    if (!complete) return SolveStatus::inconclusive;
    dominance = *std::min_element(slack.begin(), slack.end());
    return SolveStatus::certified;
}

// A second solve may use the residual only after all rows have passed.
struct Assessment {
    SolveStatus status = SolveStatus::inconclusive;
    bool can_refine = false;
};

template<class Rows>
Assessment check_solution(std::span<const double> a, std::size_t n,
                          std::span<const double> b, Terms terms,
                          std::span<double> result, double dominance,
                          std::span<double> next, Rows& rows,
                          std::span<ExactAccumulator<2>> history = {},
                          bool recover_zeros = false) {
    if (!environment_ok()) return {};
    struct Cell { double magnitude, margin; };
    const bool first = terms.size() == 1;
    std::vector<Cell> cells(first ? 0 : b.size());
    std::vector<double> rounded(cells.size());
    const bool complete = checked_tasks(n, rows, [&](std::size_t i) {
        const double* row = a.data() + i * n;
        for (std::size_t k = i; k < b.size(); k += n) {
            // Adding just the newest product to the exact residual gives
            // B - A(H + L + ...). Only the solver sees a rounded residual.
            ExactAccumulator<2> scratch;
            auto& residual = history.empty() ? scratch : history[k];
            if (first || history.empty()) residual.add(b[k]);
            for (auto term : history.empty() ? terms : terms.last(1)) {
                const double* x = term.data() + (k - i);
                for (std::size_t j = 0; j < n; ++j)
                    residual.addProduct(-row[j], x[j]);
            }
            const double value = residual.value();
            if (!std::isfinite(value)) return false;
            if (!next.empty()) next[k] = value;
            if (first) continue;

            ExactAccumulator<1> point;
            for (auto term : terms) point.add(term[k]);
            rounded[k] = point.value();
            if (!std::isfinite(rounded[k])) return false;
            cells[k] = {magnitude_bound(residual, value),
                        twice_margin(terms, k, rounded[k])};
            if (!std::isfinite(cells[k].magnitude)) return false;
        }
        return true;
    });
    if (!complete) return {};
    if (first) return {SolveStatus::inconclusive, true};

    double required_inf = 0.0, required_two = 0.0;
    for (std::size_t col = 0; col < b.size(); col += n) {
        ExactAccumulator<1> residual_one;
        double residual_inf = 0.0, margin = infinity;
        for (std::size_t i = 0; i < n; ++i) {
            const auto& cell = cells[col + i];
            margin = std::min(margin, cell.margin);
            residual_inf = std::max(residual_inf, cell.magnitude);
            residual_one.add(cell.magnitude);
        }
        if (residual_inf == 0.0) continue;
        const double floor = required_floor(residual_inf, margin);
        if (recover_zeros && !(dominance > floor) &&
            recover_column(a, b.subspan(col, n), std::span(rounded).subspan(col, n)))
            continue;
        required_inf = std::max(required_inf, floor);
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
            return {SolveStatus::inconclusive, true};
    }
    std::copy(rounded.begin(), rounded.end(), result.begin());
    return {SolveStatus::certified};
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
    solve_detail::SerialColumns rows;
    const auto status = solve_detail::inspect(a, n, b, result, dominance, rows);
    if (status != SolveStatus::certified) return status;
    const std::array terms{high, low};
    return solve_detail::check_solution(a, n, b, terms, result, dominance, {}, rows).status;
}

/// @brief Reuse a vendor factor for the initial solve and corrections.
/// solve replaces the column-major right-hand sides in place and returns
/// true after synchronization and checking device and solver status.
/// rows(count, work) evaluates each work(i) once, then joins. The caller
/// retains ownership of the factor and invokes solve on its own thread.
template<class Solve, class Rows = solve_detail::SerialColumns>
SolveStatus rounded_spd_solve_cm(std::span<const double> a, std::size_t n,
                                 std::span<const double> b, std::span<double> result,
                                 Solve&& solve, Rows rows = {}) {
    double dominance;
    const auto input = solve_detail::inspect(a, n, b, result, dominance, rows);
    if (input != SolveStatus::certified) return input;

    // Retain corrections as an expansion. Summing them into the leading
    // term loses the very bits needed to decide a hard rounding case.
    constexpr std::size_t limit = 6;
    std::array<std::vector<double>, limit> data;
    std::array<std::span<const double>, limit> terms;
    // Keep the cache bounded even for a dense inverse. For wider batches
    // the same accumulator replays all terms one component at a time.
    constexpr std::size_t capacity = (8u << 20) / sizeof(ExactAccumulator<2>);
    std::vector<ExactAccumulator<2>> history(b.size() <= capacity ? b.size() : 0);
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
        const auto check = solve_detail::check_solution(
            a, n, b, solve_detail::Terms(terms).first(k + 1), result,
            dominance, next, rows, history, true);
        if (!check.can_refine ||
            (k != 0 && std::none_of(next.begin(), next.end(),
                                     [](double v) { return v != 0; })))
            return check.status;
    }
    return SolveStatus::inconclusive;
}

}  // namespace rgsafemath
#endif
