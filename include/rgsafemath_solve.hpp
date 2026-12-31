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
#include <cstring>
#include <limits>
#include <numeric>
#include <span>
#include <utility>
#include <vector>

namespace rgsafemath {

/// @brief Only certified commits the output. An inconclusive bound says
/// nothing about the accuracy of the vendor solve or definiteness of A.
enum class SolveStatus { certified, inconclusive, invalid_input, solver_failed };

/// @brief Options for adaptive correctly-rounded SPD query refinement.
struct AdaptiveQueryOptions {
    /// Maximum number of solve/residual passes (must be at least 1).
    std::size_t max_steps = 6;
    /// When true, verify A > floor * I (or A > diag(diag_floor)) on the
    /// represented matrix via shifted Cholesky before trusting the floor.
    /// Leave false when the caller already proved the floor for this factor.
    bool verify_floor = false;
};

/// @brief Diagnostics from one adaptive correctly-rounded SPD query solve.
struct AdaptiveQueryStats {
    std::size_t steps = 0;         ///< Number of solve/residual passes run.
    std::size_t undecided = 0;     ///< Queries left undecided on return.
    bool exact_first = false;      ///< Pass 0 residual switched to exact accumulation.
    bool escalated_exact = false;  ///< A pass escalated to exact incremental residuals.
};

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

constexpr std::size_t kMaxCompensatedOrder = std::size_t{1} << 20;

inline bool same_bits(double lhs, double rhs) noexcept {
    std::uint64_t lbits = 0, rbits = 0;
    std::memcpy(&lbits, &lhs, sizeof(lbits));
    std::memcpy(&rbits, &rhs, sizeof(rbits));
    return lbits == rbits;
}

inline double up_ieee(double x) noexcept {
    return std::isfinite(x) ? std::nextafter(x, infinity) : infinity;
}

inline double dn_ieee(double x) noexcept {
    return std::isfinite(x) ? std::nextafter(x, -infinity) : -infinity;
}

inline double dn_pos_or_inf(double x) noexcept {
    if (!std::isfinite(x)) return std::isnan(x) ? 0.0 : infinity;
    if (x <= 0.0) return 0.0;
    const double d = std::nextafter(x, -infinity);
    return d > 0.0 ? d : 0.0;
}

inline double dn_one_minus(double x) noexcept {
    RGSAFEMATH_KEEP_ORDER
    return dn_ieee(detail::ordered(1.0 - x));
}

template<int Factors>
inline bool exact_zero_any(ExactAccumulator<Factors>& sum) noexcept {
    sum.normalize();
    return sum.nonfinite() == 0.0 &&
           std::all_of(sum.limbs(), sum.limbs() + sum.kLimbs,
                       [](std::int64_t digit) { return digit == 0; });
}

template<int Factors>
inline double exact_upper_bound(ExactAccumulator<Factors>& sum) noexcept {
    const double val = sum.value();
    if (!std::isfinite(val)) return infinity;
    if (val == 0.0 && exact_zero_any(sum)) return 0.0;
    return up_ieee(val);
}

template<int Factors>
inline double dn_sqrt_from_exact(const ExactAccumulator<Factors>& sum) noexcept {
    const double val = sum.value();
    if (!std::isfinite(val)) return std::isnan(val) ? 0.0 : infinity;
    if (val <= 0.0) return 0.0;
    const double lo = dn_pos_or_inf(val);
    if (!std::isfinite(lo)) return infinity;
    if (lo <= 0.0) return 0.0;
    return dn_pos_or_inf(detail::sqrt_ieee(lo));
}

inline double square_over_upper(double v, double d) noexcept {
    RGSAFEMATH_KEEP_ORDER
    if (v == 0.0) return 0.0;
    if (v < 0x1p-511 || v >= 0x1p511) {
        const double q = up_ieee(detail::div_ieee(v, d));
        return up_ieee(detail::round_barrier(q * v));
    }
    const double sq = up_ieee(detail::round_barrier(v * v));
    return up_ieee(detail::div_ieee(sq, d));
}

inline double square_over_lower(double v, double d) noexcept {
    RGSAFEMATH_KEEP_ORDER
    if (v == 0.0) return 0.0;
    if (v < 0x1p-511 || v >= 0x1p511) {
        const double q = dn_pos_or_inf(detail::div_ieee(v, d));
        if (!std::isfinite(q)) return infinity;
        return dn_pos_or_inf(detail::round_barrier(q * v));
    }
    const double sq = dn_pos_or_inf(detail::round_barrier(v * v));
    if (!std::isfinite(sq)) return infinity;
    return dn_pos_or_inf(detail::div_ieee(sq, d));
}

struct CompensatedConstants {
    double gu = 0.0;
    double tiny = 0.0;
    double one_minus_gu = 0.0;
    double prod_eta = 0.0;

    static CompensatedConstants make(std::size_t n) noexcept {
        RGSAFEMATH_KEEP_ORDER
        constexpr double u = 0x1p-53;
        constexpr double eta = std::numeric_limits<double>::denorm_min();
        const double two_n = static_cast<double>(std::size_t{2} * n);
        const double two_n_u = detail::round_barrier(two_n * u);
        const double denom = dn_one_minus(two_n_u);
        const double gu_val = up_ieee(detail::div_ieee(two_n_u, denom));
        const double tiny_val = up_ieee(
            detail::div_ieee(up_ieee(detail::round_barrier(two_n * eta)), denom));
        const double omg = dn_one_minus(gu_val);
        const double peta = up_ieee(detail::round_barrier(static_cast<double>(n) * eta));
        return {gu_val, tiny_val, omg, peta};
    }
};

// Twofold compensated residual row: r_i = bi - row . x = hi + lo + delta
// with |delta| <= rad_out. Returns false if any intermediate overflows or
// becomes nonfinite.
inline bool compensated_residual_row(
    const double* row, std::size_t n, double bi, const double* x,
    const CompensatedConstants& c,
    double& hi_out, double& lo_out, double& rad_out) noexcept {
    RGSAFEMATH_KEEP_ORDER
    double hi = bi;
    double lo = 0.0;
    double mag = 0.0;
    for (std::size_t t = 0; t < n; ++t) {
        const double neg_a = -row[t];
        const double p = detail::round_barrier(neg_a * x[t]);
        const double pe = detail::fused(neg_a, x[t], -p);
        const double s = detail::ordered(hi + p);
        const double w = detail::ordered(s - hi);
        const double e = detail::ordered(
            detail::ordered(hi - detail::ordered(s - w)) +
            detail::ordered(p - w));
        hi = s;
        lo = detail::ordered(detail::ordered(lo + pe) + e);
        mag = detail::ordered(detail::ordered(mag + std::abs(pe)) + std::abs(e));
    }
    const double m = up_ieee(
        detail::div_ieee(up_ieee(detail::ordered(mag + c.tiny)), c.one_minus_gu));
    const double er = up_ieee(detail::ordered(
        up_ieee(detail::ordered(up_ieee(detail::round_barrier(c.gu * m)) + c.tiny)) +
        c.prod_eta));
    if (!std::isfinite(hi) || !std::isfinite(lo) ||
        !std::isfinite(mag) || !std::isfinite(er))
        return false;
    hi_out = hi;
    lo_out = lo;
    rad_out = er;
    return true;
}

// Collapse hi + lo +/- rad into a rounded center mid_out with outward error
// err_out >= |r_true - mid_out| and return an upper bound >= |r_true|.
inline double abs_residual_bound(double hi, double lo, double rad,
                                 double& mid_out, double& err_out) noexcept {
    RGSAFEMATH_KEEP_ORDER
    const double mid = detail::ordered(hi + lo);
    if (!std::isfinite(mid) || !std::isfinite(rad) || !(rad >= 0.0)) return infinity;
    const double ab = std::abs(mid);
    const double ab_up = up_ieee(ab);
    if (!std::isfinite(ab_up)) return infinity;
    const double ulp = detail::ordered(ab_up - ab);
    const double er = up_ieee(detail::ordered(rad + ulp));
    const double bound = up_ieee(detail::ordered(ab + er));
    if (!std::isfinite(er) || !std::isfinite(bound)) return infinity;
    mid_out = mid;
    err_out = er;
    return bound;
}

template<class Rows>
SolveStatus inspect_symmetric_cm(std::span<const double> a, std::size_t n, Rows& rows) {
    if (n == 0 || a.size() / n != n || a.size() % n != 0)
        return SolveStatus::invalid_input;
    if (!environment_ok()) return SolveStatus::inconclusive;
    std::atomic<bool> invalid{false};
    const bool complete = checked_tasks(n, rows, [&](std::size_t i) {
        const double* row = a.data() + i * n;
        for (std::size_t j = 0; j < n; ++j) {
            if (!std::isfinite(row[j]) || (j < i && row[j] != a[j * n + i])) {
                invalid.store(true, std::memory_order_relaxed);
                return false;
            }
        }
        return true;
    });
    if (invalid.load(std::memory_order_relaxed)) return SolveStatus::invalid_input;
    return complete ? SolveStatus::certified : SolveStatus::inconclusive;
}

struct ScalarFloor {
    double g = 0.0;

    bool valid(std::size_t) const noexcept { return std::isfinite(g) && g > 0.0; }

    bool verify(std::span<const double> a, std::size_t n) const noexcept {
        std::int32_t proved = 0;
        return rgsafemath_proves_positive_definite(
                   a.data(), n, RGSAFEMATH_ORDER_COL_MAJOR, -g, &proved) == RGSAFEMATH_OK &&
               proved == 1;
    }

    void query_norms(const double* q, std::size_t n,
                     double& lo_out, double& hi_out) const noexcept {
        ExactAccumulator<2> sq;
        for (std::size_t i = 0; i < n; ++i) sq.addSquare(q[i]);
        const double sq_hi = exact_upper_bound(sq);
        hi_out = (sq_hi == 0.0) ? 0.0 : up_ieee(detail::sqrt_ieee(sq_hi));
        lo_out = dn_sqrt_from_exact(sq);
    }

    double residual_norm_upper(std::span<const double> abs_bounds) const noexcept {
        ExactAccumulator<2> rr;
        for (double v : abs_bounds) rr.addSquare(v);
        const double rr_hi = exact_upper_bound(rr);
        return (rr_hi == 0.0) ? 0.0 : up_ieee(detail::sqrt_ieee(rr_hi));
    }

    double error_norm_lower(std::span<const double> err) const noexcept {
        ExactAccumulator<2> ee;
        for (double v : err) ee.addSquare(v);
        return dn_sqrt_from_exact(ee);
    }

    double radius_upper(double r_norm_hi, double q_norm_hi) const noexcept {
        RGSAFEMATH_KEEP_ORDER
        if (!std::isfinite(r_norm_hi) || !std::isfinite(q_norm_hi)) return infinity;
        if (r_norm_hi == 0.0 || q_norm_hi == 0.0) return 0.0;
        return up_ieee(detail::div_ieee(
            up_ieee(detail::round_barrier(r_norm_hi * q_norm_hi)), g));
    }

    double radius_lower(double e_norm_lo, double q_norm_lo) const noexcept {
        RGSAFEMATH_KEEP_ORDER
        if (!std::isfinite(e_norm_lo) || !std::isfinite(q_norm_lo)) return infinity;
        if (e_norm_lo == 0.0 || q_norm_lo == 0.0) return 0.0;
        const double prod = dn_pos_or_inf(detail::round_barrier(e_norm_lo * q_norm_lo));
        if (!std::isfinite(prod)) return infinity;
        if (prod == 0.0) return 0.0;
        return dn_pos_or_inf(detail::div_ieee(prod, g));
    }
};

struct DiagonalFloor {
    std::span<const double> diag;

    bool valid(std::size_t n) const noexcept {
        if (diag.size() != n) return false;
        return std::all_of(diag.begin(), diag.end(),
                           [](double v) { return std::isfinite(v) && v > 0.0; });
    }

    bool verify(std::span<const double> a, std::size_t n) const noexcept {
        std::int32_t proved = 0;
        return rgsafemath_proves_noise_floor(
                   a.data(), n, RGSAFEMATH_ORDER_COL_MAJOR, diag.data(), &proved) ==
                   RGSAFEMATH_OK &&
               proved == 1;
    }

    double weighted_norm_upper(const double* v, std::size_t n) const noexcept {
        ExactAccumulator<1> sum;
        for (std::size_t i = 0; i < n; ++i) {
            const double term = square_over_upper(std::abs(v[i]), diag[i]);
            if (!std::isfinite(term)) return infinity;
            sum.add(term);
        }
        const double s_hi = exact_upper_bound(sum);
        return (s_hi == 0.0) ? 0.0 : up_ieee(detail::sqrt_ieee(s_hi));
    }

    double weighted_norm_lower(const double* v, std::size_t n) const noexcept {
        ExactAccumulator<1> sum;
        for (std::size_t i = 0; i < n; ++i) {
            const double term = square_over_lower(std::abs(v[i]), diag[i]);
            if (!std::isfinite(term)) return infinity;
            sum.add(term);
        }
        return dn_sqrt_from_exact(sum);
    }

    void query_norms(const double* q, std::size_t n,
                     double& lo_out, double& hi_out) const noexcept {
        hi_out = weighted_norm_upper(q, n);
        lo_out = weighted_norm_lower(q, n);
    }

    double residual_norm_upper(std::span<const double> abs_bounds) const noexcept {
        return weighted_norm_upper(abs_bounds.data(), abs_bounds.size());
    }

    double error_norm_lower(std::span<const double> err) const noexcept {
        return weighted_norm_lower(err.data(), err.size());
    }

    double radius_upper(double r_norm_hi, double q_norm_hi) const noexcept {
        RGSAFEMATH_KEEP_ORDER
        if (!std::isfinite(r_norm_hi) || !std::isfinite(q_norm_hi)) return infinity;
        if (r_norm_hi == 0.0 || q_norm_hi == 0.0) return 0.0;
        return up_ieee(detail::round_barrier(r_norm_hi * q_norm_hi));
    }

    double radius_lower(double e_norm_lo, double q_norm_lo) const noexcept {
        RGSAFEMATH_KEEP_ORDER
        if (!std::isfinite(e_norm_lo) || !std::isfinite(q_norm_lo)) return infinity;
        if (e_norm_lo == 0.0 || q_norm_lo == 0.0) return 0.0;
        return dn_pos_or_inf(detail::round_barrier(e_norm_lo * q_norm_lo));
    }
};

template<class Floor, class Solve, class Rows>
SolveStatus rounded_spd_queries_impl(
    std::span<const double> a, std::size_t n,
    std::span<const double> b, std::span<const double> queries,
    std::span<double> result, const Floor& floor,
    Solve&& solve, AdaptiveQueryOptions options,
    AdaptiveQueryStats* stats_out, Rows& rows) {
    AdaptiveQueryStats local_stats{};
    auto finish = [&](SolveStatus status) {
        if (stats_out != nullptr) *stats_out = local_stats;
        return status;
    };

    const std::size_t k = result.size();
    local_stats.undecided = k;
    if (n == 0 || k == 0 || options.max_steps == 0 ||
        a.size() / n != n || a.size() % n != 0 ||
        b.size() != n || queries.size() / n != k || queries.size() % n != 0 ||
        !floor.valid(n) || !finite(b) || !finite(queries))
        return finish(SolveStatus::invalid_input);

    const auto sym_status = inspect_symmetric_cm(a, n, rows);
    if (sym_status != SolveStatus::certified) return finish(sym_status);

    if (options.verify_floor && !floor.verify(a, n))
        return finish(SolveStatus::inconclusive);
    if (!environment_ok()) return finish(SolveStatus::inconclusive);

    std::vector<double> q_norm_lo(k, 0.0);
    std::vector<double> q_norm_hi(k, 0.0);
    for (std::size_t j = 0; j < k; ++j) {
        floor.query_norms(queries.data() + j * n, n, q_norm_lo[j], q_norm_hi[j]);
        if (!std::isfinite(q_norm_hi[j]) || !std::isfinite(q_norm_lo[j]))
            return finish(SolveStatus::inconclusive);
    }

    std::vector<double> mid(b.begin(), b.end());
    std::vector<double> err(n, 0.0);
    std::vector<double> next_mid(n, 0.0);
    std::vector<double> next_err(n, 0.0);
    std::vector<double> abs_r(n, 0.0);
    std::vector<double> delta(n, 0.0);
    std::vector<std::vector<double>> deltas;
    std::vector<ExactAccumulator<2>> exact_r;
    std::vector<ExactAccumulator<2>> centers(k);
    std::vector<double> candidate(k, 0.0);
    std::vector<std::uint8_t> decided(k, 0);
    std::size_t undecided = k;

    bool using_exact = (n > kMaxCompensatedOrder);
    if (using_exact) {
        exact_r.resize(n);
        for (std::size_t i = 0; i < n; ++i) exact_r[i].add(b[i]);
    } else {
        deltas.reserve(options.max_steps);
    }

    const CompensatedConstants comp =
        using_exact ? CompensatedConstants{} : CompensatedConstants::make(n);

    auto decide_queries = [&](double r_norm_hi) -> bool {
        if (!std::isfinite(r_norm_hi)) return false;
        for (std::size_t j = 0; j < k; ++j) {
            if (decided[j]) continue;
            const double rad = floor.radius_upper(r_norm_hi, q_norm_hi[j]);
            if (!std::isfinite(rad)) return false;
            auto lo = centers[j];
            auto hi = centers[j];
            if (rad > 0.0) {
                lo.add(-rad);
                hi.add(rad);
            }
            const double aa = lo.value();
            const double bb = hi.value();
            if (std::isfinite(aa) && same_bits(aa, bb)) {
                candidate[j] = aa;
                decided[j] = 1;
                --undecided;
            }
        }
        local_stats.undecided = undecided;
        return true;
    };

    auto cheap_too_wide = [&](std::span<const double> cur_err, double r_norm_hi) -> bool {
        RGSAFEMATH_KEEP_ORDER
        const double e_norm_lo = floor.error_norm_lower(cur_err);
        if (!std::isfinite(e_norm_lo) || !std::isfinite(r_norm_hi)) return true;
        if (e_norm_lo == 0.0) return false;
        // If accumulated cheap rounding uncertainty already accounts for at
        // least half the residual norm bound, further cheap passes cannot
        // halve the radius; escalate to exact residual accumulation.
        if (r_norm_hi > 0.0 && e_norm_lo >= 0.5 * r_norm_hi) return true;
        for (std::size_t j = 0; j < k; ++j) {
            if (decided[j]) continue;
            const double floor_r = floor.radius_lower(e_norm_lo, q_norm_lo[j]);
            if (!std::isfinite(floor_r)) return true;
            const double c_abs = std::abs(centers[j].value());
            const double cur_r = floor.radius_upper(r_norm_hi, q_norm_hi[j]);
            if (!std::isfinite(c_abs) || !std::isfinite(cur_r)) return true;
            const double cap = up_ieee(detail::ordered(up_ieee(c_abs) + cur_r));
            if (!std::isfinite(cap)) return true;
            const double p = up_ieee(cap);
            const double p_up = up_ieee(p);
            if (!std::isfinite(p) || !std::isfinite(p_up)) return true;
            const double cell = detail::ordered(p_up - p);
            const double diam = detail::round_barrier(2.0 * floor_r);
            if (!std::isfinite(diam) || diam > cell) return true;
        }
        return false;
    };

    auto commit = [&]() -> SolveStatus {
        if (!environment_ok()) return finish(SolveStatus::inconclusive);
        std::copy(candidate.begin(), candidate.end(), result.begin());
        return finish(SolveStatus::certified);
    };

    for (std::size_t step = 0; step < options.max_steps; ++step) {
        delta.assign(mid.begin(), mid.end());
        if (!solve(std::span<double>(delta)) || !finite(delta))
            return finish(SolveStatus::solver_failed);
        if (!environment_ok()) return finish(SolveStatus::inconclusive);
        local_stats.steps = step + 1;

        for (std::size_t j = 0; j < k; ++j) {
            if (decided[j]) continue;
            const double* q = queries.data() + j * n;
            for (std::size_t i = 0; i < n; ++i)
                centers[j].addProduct(q[i], delta[i]);
        }

        if (using_exact) {
            const bool complete = checked_tasks(n, rows, [&](std::size_t i) {
                const double* row = a.data() + i * n;
                for (std::size_t t = 0; t < n; ++t)
                    exact_r[i].addProduct(-row[t], delta[t]);
                const double rd = exact_r[i].value();
                if (!std::isfinite(rd)) return false;
                mid[i] = rd;
                const double ab = magnitude_bound(exact_r[i], rd);
                if (!std::isfinite(ab)) return false;
                abs_r[i] = ab;
                return true;
            });
            if (!complete) return finish(SolveStatus::inconclusive);
            const double r_norm_hi = floor.residual_norm_upper(abs_r);
            if (!decide_queries(r_norm_hi)) return finish(SolveStatus::inconclusive);
            if (undecided == 0) return commit();
            if (std::all_of(mid.begin(), mid.end(), [](double v) { return v == 0.0; }))
                return finish(SolveStatus::inconclusive);
            continue;
        }

        deltas.push_back(delta);

        std::atomic<bool> row_overflow{false};
        const bool cheap_complete = checked_tasks(n, rows, [&](std::size_t i) {
            const double* row = a.data() + i * n;
            double hi = 0.0, lo = 0.0, rad = 0.0;
            if (!compensated_residual_row(row, n, mid[i], delta.data(), comp, hi, lo, rad)) {
                row_overflow.store(true, std::memory_order_relaxed);
                return true;
            }
            const double rad_tot = up_ieee(detail::ordered(rad + err[i]));
            double nm = 0.0, ne = 0.0;
            const double ab = abs_residual_bound(hi, lo, rad_tot, nm, ne);
            if (!std::isfinite(ab)) {
                row_overflow.store(true, std::memory_order_relaxed);
                return true;
            }
            next_mid[i] = nm;
            next_err[i] = ne;
            abs_r[i] = ab;
            return true;
        });
        if (!cheap_complete) return finish(SolveStatus::inconclusive);

        const bool overflowed = row_overflow.load(std::memory_order_relaxed);
        bool need_exact = overflowed;
        if (!overflowed) {
            const double r_norm_hi = floor.residual_norm_upper(abs_r);
            if (!std::isfinite(r_norm_hi) || !decide_queries(r_norm_hi)) {
                need_exact = true;
            } else if (undecided == 0) {
                return commit();
            } else {
                const bool all_zero = std::all_of(
                    next_mid.begin(), next_mid.end(), [](double v) { return v == 0.0; });
                const bool last_pass = (step + 1 == options.max_steps);
                need_exact = all_zero || last_pass || cheap_too_wide(next_err, r_norm_hi);
            }
        }

        if (!need_exact) {
            mid.swap(next_mid);
            err.swap(next_err);
            continue;
        }

        // Pass 0 exact-first: recompute only the initial residual b - A * delta_0
        // in exact accumulation, extract its rounded center and exact tail error,
        // and continue cheap updates from the smaller residual scale when viable.
        bool escalate_full = (step > 0) || overflowed || (step + 1 == options.max_steps);
        if (!escalate_full) {
            local_stats.exact_first = true;
            const bool ef_complete = checked_tasks(n, rows, [&](std::size_t i) {
                ExactAccumulator<2> r;
                r.add(b[i]);
                const double* row = a.data() + i * n;
                for (std::size_t t = 0; t < n; ++t)
                    r.addProduct(-row[t], delta[t]);
                const double rd = r.value();
                if (!std::isfinite(rd)) return false;
                r.add(-rd);
                const double tail = magnitude_bound(r, r.value());
                if (!std::isfinite(tail)) return false;
                const double ab = (rd == 0.0 && tail == 0.0)
                    ? 0.0
                    : up_ieee(detail::ordered(std::abs(rd) + tail));
                if (!std::isfinite(ab)) return false;
                next_mid[i] = rd;
                next_err[i] = tail;
                abs_r[i] = ab;
                return true;
            });
            if (!ef_complete) return finish(SolveStatus::inconclusive);
            const double r_norm_hi = floor.residual_norm_upper(abs_r);
            if (!decide_queries(r_norm_hi)) return finish(SolveStatus::inconclusive);
            if (undecided == 0) return commit();
            if (std::all_of(next_mid.begin(), next_mid.end(),
                            [](double v) { return v == 0.0; }))
                return finish(SolveStatus::inconclusive);
            if (!cheap_too_wide(next_err, r_norm_hi)) {
                mid.swap(next_mid);
                err.swap(next_err);
                continue;
            }
            escalate_full = true;
        }

        // Full escalation: switch to exact incremental residual tracking across
        // all trial corrections saved so far.
        using_exact = true;
        local_stats.escalated_exact = true;
        exact_r.assign(n, ExactAccumulator<2>{});
        const bool ex_complete = checked_tasks(n, rows, [&](std::size_t i) {
            const double* row = a.data() + i * n;
            exact_r[i].add(b[i]);
            for (const auto& prev_delta : deltas) {
                for (std::size_t t = 0; t < n; ++t)
                    exact_r[i].addProduct(-row[t], prev_delta[t]);
            }
            const double rd = exact_r[i].value();
            if (!std::isfinite(rd)) return false;
            mid[i] = rd;
            const double ab = magnitude_bound(exact_r[i], rd);
            if (!std::isfinite(ab)) return false;
            abs_r[i] = ab;
            return true;
        });
        deltas.clear();
        if (!ex_complete) return finish(SolveStatus::inconclusive);
        const double r_norm_hi = floor.residual_norm_upper(abs_r);
        if (!decide_queries(r_norm_hi)) return finish(SolveStatus::inconclusive);
        if (undecided == 0) return commit();
        if (std::all_of(mid.begin(), mid.end(), [](double v) { return v == 0.0; }))
            return finish(SolveStatus::inconclusive);
    }

    return finish(SolveStatus::inconclusive);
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

/// @brief Compute a twofold compensated residual r = b - A x with rigorous
/// componentwise error radii |r_i - (hi_i + lo_i)| <= radius_i for a
/// symmetric column-major matrix A of order 1 <= n <= 1048576.
///
/// Only SolveStatus::certified writes hi, lo and radius. Returns
/// SolveStatus::inconclusive on non-IEEE environment, overflow or nonfinite
/// intermediate, and SolveStatus::invalid_input on shape, asymmetry or
/// nonfinite inputs.
template<class Rows = solve_detail::SerialColumns>
SolveStatus compensated_spd_residual_cm(
    std::span<const double> a, std::size_t n,
    std::span<const double> b, std::span<const double> x,
    std::span<double> hi, std::span<double> lo, std::span<double> radius,
    Rows rows = {}) {
    if (n == 0 || n > solve_detail::kMaxCompensatedOrder ||
        a.size() / n != n || a.size() % n != 0 ||
        b.size() != n || x.size() != n ||
        hi.size() != n || lo.size() != n || radius.size() != n ||
        !solve_detail::finite(b) || !solve_detail::finite(x))
        return SolveStatus::invalid_input;
    const auto sym = solve_detail::inspect_symmetric_cm(a, n, rows);
    if (sym != SolveStatus::certified) return sym;

    const auto comp = solve_detail::CompensatedConstants::make(n);
    std::vector<double> hi_buf(n), lo_buf(n), rad_buf(n);
    const bool complete = solve_detail::checked_tasks(n, rows, [&](std::size_t i) {
        const double* row = a.data() + i * n;
        return solve_detail::compensated_residual_row(
            row, n, b[i], x.data(), comp, hi_buf[i], lo_buf[i], rad_buf[i]);
    });
    if (!complete) return SolveStatus::inconclusive;
    std::copy(hi_buf.begin(), hi_buf.end(), hi.begin());
    std::copy(lo_buf.begin(), lo_buf.end(), lo.begin());
    std::copy(rad_buf.begin(), rad_buf.end(), radius.begin());
    return SolveStatus::certified;
}

/// @brief Certify nearest-even binary64 rounding of linear queries q_j^T A^-1 b
/// using an adaptive residual ledger with a scalar floor A >= floor * I > 0.
///
/// A is full symmetric column-major (n x n), b has length n, queries is
/// column-major (n x k) with column j holding q_j, and result has length k.
/// solve replaces a length-n residual in place with an approximate solution of
/// A delta = r and returns true on success.
///
/// The ledger starts with twofold compensated residuals and tracks exact query
/// sums in ExactAccumulator<2>. When accumulated residual uncertainty makes
/// correct rounding impossible under the cheap certificate, it automatically
/// switches to exact residual accumulation without tuning parameters.
///
/// floor must be a verified positive lower bound on the smallest eigenvalue of
/// the represented matrix A (set options.verify_floor = true to prove it via
/// shifted Cholesky inside this call). Only SolveStatus::certified writes
/// result.
template<class Solve, class Rows = solve_detail::SerialColumns>
SolveStatus rounded_spd_queries_cm(
    std::span<const double> a, std::size_t n,
    std::span<const double> b, std::span<const double> queries,
    std::span<double> result, double floor, Solve&& solve,
    AdaptiveQueryOptions options = {},
    AdaptiveQueryStats* stats = nullptr,
    Rows rows = {}) {
    const solve_detail::ScalarFloor policy{floor};
    return solve_detail::rounded_spd_queries_impl(
        a, n, b, queries, result, policy, std::forward<Solve>(solve),
        options, stats, rows);
}

/// @brief Certify nearest-even binary64 rounding of linear queries q_j^T A^-1 b
/// using an adaptive residual ledger with a positive diagonal floor
/// A >= diag(diag_floor) > 0.
///
/// For heterogeneous observation noise (for example GP energy vs gradient
/// noise floors), diag_floor avoids inflating well-conditioned components by
/// the smallest diagonal noise entry. Set options.verify_floor = true to prove
/// A > diag(diag_floor) via shifted Cholesky inside this call. Only
/// SolveStatus::certified writes result.
template<class Solve, class Rows = solve_detail::SerialColumns>
SolveStatus rounded_spd_queries_diag_cm(
    std::span<const double> a, std::size_t n,
    std::span<const double> b, std::span<const double> queries,
    std::span<double> result, std::span<const double> diag_floor,
    Solve&& solve, AdaptiveQueryOptions options = {},
    AdaptiveQueryStats* stats = nullptr,
    Rows rows = {}) {
    const solve_detail::DiagonalFloor policy{diag_floor};
    return solve_detail::rounded_spd_queries_impl(
        a, n, b, queries, result, policy, std::forward<Solve>(solve),
        options, stats, rows);
}

/// @brief Certify nearest-even binary64 rounding of q_j^T A^-1 b from one
/// approximate primal solve x ~= A^-1 b and dual solves Z ~= A^-1 Q using the
/// sharp signed dual-residual contraction bound:
///
///   s_j^T A^-1 r in [(r^T s_j - ||r||_2 ||s_j||_2) / (2 * floor),
///                    (r^T s_j + ||r||_2 ||s_j||_2) / (2 * floor)]
///
/// for A >= floor * I > 0. This interval has half the width of ordinary
/// symmetric Cauchy-Schwarz and preserves the sign of r^T s_j. For one-off
/// right-hand sides, prefer rounded_spd_queries_cm; dual certification
/// amortizes only when (A, Q, Z) is reused across many right-hand sides.
///
/// Only SolveStatus::certified writes result.
template<class Rows = solve_detail::SerialColumns>
SolveStatus certify_spd_queries_dual_cm(
    std::span<const double> a, std::size_t n,
    std::span<const double> b, std::span<const double> x,
    std::span<const double> queries, std::span<const double> dual_solves,
    std::span<double> result, double floor,
    bool verify_floor = false, Rows rows = {}) {
    RGSAFEMATH_KEEP_ORDER
    const std::size_t k = result.size();
    if (n == 0 || k == 0 ||
        a.size() / n != n || a.size() % n != 0 ||
        b.size() != n || x.size() != n ||
        queries.size() / n != k || queries.size() % n != 0 ||
        dual_solves.size() != queries.size() ||
        !std::isfinite(floor) || !(floor > 0.0) ||
        !solve_detail::finite(b) || !solve_detail::finite(x) ||
        !solve_detail::finite(queries) || !solve_detail::finite(dual_solves))
        return SolveStatus::invalid_input;

    const auto sym = solve_detail::inspect_symmetric_cm(a, n, rows);
    if (sym != SolveStatus::certified) return sym;

    if (verify_floor) {
        std::int32_t proved = 0;
        if (rgsafemath_proves_positive_definite(
                a.data(), n, RGSAFEMATH_ORDER_COL_MAJOR, -floor, &proved) != RGSAFEMATH_OK ||
            proved != 1)
            return SolveStatus::inconclusive;
    }
    if (!solve_detail::environment_ok()) return SolveStatus::inconclusive;

    const bool can_comp = (n <= solve_detail::kMaxCompensatedOrder);
    const auto comp = can_comp ? solve_detail::CompensatedConstants::make(n)
                               : solve_detail::CompensatedConstants{};

    auto compute_residual = [&](const double* rhs, const double* sol,
                                std::vector<double>& h_out,
                                std::vector<double>& l_out,
                                std::vector<double>& rad_out) -> bool {
        if (can_comp) {
            std::atomic<bool> overflowed{false};
            const bool ok = solve_detail::checked_tasks(n, rows, [&](std::size_t i) {
                const double* row = a.data() + i * n;
                if (!solve_detail::compensated_residual_row(
                        row, n, rhs[i], sol, comp, h_out[i], l_out[i], rad_out[i])) {
                    overflowed.store(true, std::memory_order_relaxed);
                }
                return true;
            });
            if (!ok) return false;
            if (!overflowed.load(std::memory_order_relaxed)) return true;
        }
        return solve_detail::checked_tasks(n, rows, [&](std::size_t i) {
            ExactAccumulator<2> r;
            r.add(rhs[i]);
            const double* row = a.data() + i * n;
            for (std::size_t t = 0; t < n; ++t) r.addProduct(-row[t], sol[t]);
            const double rd = r.value();
            if (!std::isfinite(rd)) return false;
            r.add(-rd);
            const double tail = solve_detail::magnitude_bound(r, r.value());
            if (!std::isfinite(tail)) return false;
            h_out[i] = rd;
            l_out[i] = 0.0;
            rad_out[i] = tail;
            return true;
        });
    };

    std::vector<double> h_r(n), l_r(n), rad_r(n), rm(n), re(n);
    if (!compute_residual(b.data(), x.data(), h_r, l_r, rad_r))
        return SolveStatus::inconclusive;

    ExactAccumulator<2> rr;
    for (std::size_t i = 0; i < n; ++i) {
        double ar = 0.0;
        if (l_r[i] == 0.0 && rad_r[i] == 0.0) {
            rm[i] = h_r[i];
            re[i] = 0.0;
            ar = std::abs(h_r[i]);
        } else {
            ar = solve_detail::abs_residual_bound(h_r[i], l_r[i], rad_r[i], rm[i], re[i]);
        }
        if (!std::isfinite(ar)) return SolveStatus::inconclusive;
        rr.addSquare(ar);
    }
    const double rr_hi = solve_detail::exact_upper_bound(rr);
    const double nr = (rr_hi == 0.0) ? 0.0 : solve_detail::up_ieee(detail::sqrt_ieee(rr_hi));
    if (!std::isfinite(nr)) return SolveStatus::inconclusive;

    std::vector<double> h_s(n), l_s(n), rad_s(n);
    std::vector<double> candidate(k, 0.0);
    for (std::size_t j = 0; j < k; ++j) {
        const double* qj = queries.data() + j * n;
        const double* zj = dual_solves.data() + j * n;
        if (!compute_residual(qj, zj, h_s, l_s, rad_s))
            return SolveStatus::inconclusive;

        ExactAccumulator<2> center, ss, rs, rse, ce;
        for (std::size_t i = 0; i < n; ++i) {
            center.addProduct(qj[i], x[i]);
            center.addProduct(zj[i], h_r[i]);
            center.addProduct(zj[i], l_r[i]);
            ce.addProduct(std::abs(zj[i]), rad_r[i]);

            double sm = 0.0, se = 0.0, as = 0.0;
            if (l_s[i] == 0.0 && rad_s[i] == 0.0) {
                sm = h_s[i];
                se = 0.0;
                as = std::abs(h_s[i]);
            } else {
                as = solve_detail::abs_residual_bound(h_s[i], l_s[i], rad_s[i], sm, se);
            }
            if (!std::isfinite(as)) return SolveStatus::inconclusive;
            ss.addSquare(as);
            rs.addProduct(rm[i], sm);
            rse.addProduct(std::abs(rm[i]), se);
            rse.addProduct(std::abs(sm), re[i]);
            rse.addProduct(re[i], se);
        }

        const double ss_hi = solve_detail::exact_upper_bound(ss);
        const double ns = (ss_hi == 0.0) ? 0.0 : solve_detail::up_ieee(detail::sqrt_ieee(ss_hi));
        if (!std::isfinite(ns)) return SolveStatus::inconclusive;
        const double w = (nr == 0.0 || ns == 0.0)
            ? 0.0
            : solve_detail::up_ieee(detail::div_ieee(
                  solve_detail::up_ieee(detail::round_barrier(nr * ns)), floor));
        const double c_err = solve_detail::exact_upper_bound(ce);
        const double e_rs = solve_detail::exact_upper_bound(rse);
        const bool rs_zero = solve_detail::exact_zero_any(rs);
        if (!std::isfinite(w) || !std::isfinite(c_err) || !std::isfinite(e_rs))
            return SolveStatus::inconclusive;

        double lo_shift = 0.0, hi_shift = 0.0;
        if (w != 0.0 || c_err != 0.0 || e_rs != 0.0 || !rs_zero) {
            const double t_val = rs.value();
            if (!std::isfinite(t_val)) return SolveStatus::inconclusive;
            const double t_lo = rs_zero ? 0.0 : solve_detail::dn_ieee(t_val);
            const double t_hi = rs_zero ? 0.0 : solve_detail::up_ieee(t_val);
            const double rl = solve_detail::dn_ieee(detail::ordered(t_lo - e_rs));
            const double rh = solve_detail::up_ieee(detail::ordered(t_hi + e_rs));
            const double a_lo = solve_detail::dn_ieee(detail::div_ieee(rl, floor));
            const double b_hi = solve_detail::up_ieee(detail::div_ieee(rh, floor));
            lo_shift = solve_detail::dn_ieee(detail::ordered(
                solve_detail::dn_ieee(detail::round_barrier(
                    solve_detail::dn_ieee(detail::ordered(a_lo - w)) * 0.5)) -
                c_err));
            hi_shift = solve_detail::up_ieee(detail::ordered(
                solve_detail::up_ieee(detail::round_barrier(
                    solve_detail::up_ieee(detail::ordered(b_hi + w)) * 0.5)) +
                c_err));
        }
        if (!std::isfinite(lo_shift) || !std::isfinite(hi_shift))
            return SolveStatus::inconclusive;

        auto lo_acc = center;
        auto hi_acc = center;
        if (lo_shift != 0.0) lo_acc.add(lo_shift);
        if (hi_shift != 0.0) hi_acc.add(hi_shift);
        const double aa = lo_acc.value();
        const double bb = hi_acc.value();
        if (!std::isfinite(aa) || !solve_detail::same_bits(aa, bb))
            return SolveStatus::inconclusive;
        candidate[j] = aa;
    }

    if (!solve_detail::environment_ok()) return SolveStatus::inconclusive;
    std::copy(candidate.begin(), candidate.end(), result.begin());
    return SolveStatus::certified;
}

}  // namespace rgsafemath
#endif
