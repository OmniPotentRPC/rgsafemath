// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Rohit Goswami

#ifndef RGSAFEMATH_EIGENSYSTEM_HPP
#define RGSAFEMATH_EIGENSYSTEM_HPP

#include "rgsafemath_solve.hpp"

#include <atomic>
#include <functional>

namespace rgsafemath {
namespace solve_detail {

// The ordered input values cut the line at exact adjacent midpoints.
// An enclosure strictly inside each of the n cells proves that every
// cell contains exactly one eigenvalue, counting multiplicities.
inline double cell_distance(std::span<const double> centers, std::size_t j,
                            Terms values) {
    double lower = infinity;
    auto boundary = [&](std::size_t other, double sign) {
        ExactAccumulator<1> twice;
        for (auto term : values) {
            twice.add(sign * term[0]);
            twice.add(sign * term[0]);
        }
        twice.add(-sign * centers[j]);
        twice.add(-sign * centers[other]);
        lower = std::min(lower, std::nextafter(twice.value(), -infinity));
    };
    if (j > 0) boundary(j - 1, 1.0);
    if (j + 1 < centers.size()) boundary(j + 1, -1.0);
    return std::nextafter(0.5 * lower, -infinity);
}

inline bool eigenpair(std::span<const double> a, std::span<const double> centers,
                      std::span<const double> basis, std::size_t j, double& value,
                      std::span<double> vector) {
    if (!environment_ok()) return false;
    const auto n = centers.size();
    constexpr std::size_t limit = 6;
    std::array<double, limit> shifts{};
    std::array<std::vector<double>, limit> updates;
    std::array<std::span<const double>, limit> mu{}, x{};
    std::vector<double> residual(n);
    std::vector<ExactAccumulator<2>> sums(n);
    ExactAccumulator<2> normalization;
    normalization.add(-1.0);
    mu[0] = centers.subspan(j, 1);
    x[0] = basis.subspan(j * n, n);

    for (std::size_t pass = 0; pass < limit; ++pass) {
        const Terms m = Terms(mu).first(pass + 1);
        const Terms v = Terms(x).first(pass + 1);
        const double gap = cell_distance(centers, j, m);
        if (!(gap > 0.0)) return false;

        ExactAccumulator<1> center, one;
        for (auto part : m) center.add(part[0]);
        value = center.value();
        if (!std::isfinite(value)) return false;
        double margin = infinity;
        for (std::size_t i = 0; i < n; ++i) {
            ExactAccumulator<1> entry;
            for (auto term : v) entry.add(term[i]);
            // Keep the exact residual between refinements. With the new
            // term (s, y), the increment is A y - mu y - s (x + y).
            // The norm defect gains y^2 + 2 x y, with x the old vector.
            auto& sum = sums[i];
            const auto y = v.back();
            const double s = m.back()[0];
            const double* row = a.data() + i * n;
            for (std::size_t k = 0; k < n; ++k) sum.addProduct(row[k], y[k]);
            sum.addProduct(-s, y[i]);
            normalization.addSquare(y[i]);
            for (std::size_t k = 0; k < pass; ++k) {
                sum.addProduct(-m[k][0], y[i]);
                sum.addProduct(-s, v[k][i]);
                normalization.addProduct(v[k][i], y[i]);
                normalization.addProduct(v[k][i], y[i]);
            }
            vector[i] = entry.value();
            if (!std::isfinite(vector[i])) return false;
            margin = std::min(margin, twice_margin(v, i, vector[i]));
            residual[i] = sum.value();
            const double upper = magnitude_bound(sum, residual[i]);
            if (!std::isfinite(upper)) return false;
            one.add(upper);
        }

        const double defect = normalization.value();
        const double d = magnitude_bound(normalization, defect);
        if (!(d <= 0.5)) return false;
        const double norm = one.value();
        if (!std::isfinite(norm)) return false;
        const double r = norm == 0.0 ? 0.0 : std::nextafter(norm, infinity);
        // ||v|| >= 1/2. A symmetric eigenvalue lies within 2r of mu.
        // All other eigenvalues are at least gap away once every column
        // passes. The perpendicular component then has norm <= r/gap.
        // Choosing the sign with positive overlap gives a unit vector
        // within d + sqrt(2) r/gap of v. Bound sqrt(2) by 2.
        const double radius = 2.0 * r;
        const double error = r == 0.0 ? d : std::nextafter(
            d + 2.0 * std::nextafter(r / gap, infinity), infinity);
        if (radius < gap &&
            (radius == 0.0 || 2.0 * radius < twice_margin(m, 0, value)) &&
            (error == 0.0 || 2.0 * error < margin)) {
            const auto pivot = std::max_element(
                vector.begin(), vector.end(),
                [](double p, double q) { return std::abs(p) < std::abs(q); });
            const bool flip = *pivot < 0.0;
            for (double& y : vector) y = y == 0.0 ? 0.0 : (flip ? -y : y);
            return true;
        }
        if (pass + 1 == limit) break;

        // One approximate Newton correction in the vendor basis. Its
        // quality affects convergence only. Always test the new expansion
        // against the input matrix with exact products.
        auto& delta = updates[pass + 1];
        delta.assign(n, 0.0);
        for (std::size_t k = 0; k < n; ++k) {
            const double* column = basis.data() + k * n;
            double projection = 0.0;
            for (std::size_t i = 0; i < n; ++i)
                projection += column[i] * residual[i];
            if (j == k) shifts[pass + 1] = projection;
            const double weight = j == k ? -0.5 * defect
                                         : projection / (centers[j] - centers[k]);
            for (std::size_t i = 0; i < n; ++i) delta[i] += weight * column[i];
        }
        if (!std::isfinite(shifts[pass + 1]) || !finite(delta)) return false;
        x[pass + 1] = delta;
        mu[pass + 1] = std::span<const double>(shifts).subspan(pass + 1, 1);
    }
    return false;
}

struct SerialColumns {
    template<class Work>
    void operator()(std::size_t n, Work work) const {
        for (std::size_t j = 0; j < n; ++j) work(j);
    }
};

}  // namespace solve_detail

/// @brief Prove nearest-even rounding of a complete real symmetric eigensystem.
///
/// Supply a full symmetric n by n matrix, n ascending eigenvalue estimates
/// and their column-major vectors, all in disjoint storage. Synchronize the
/// device and check its solver status first. On success each unit vector
/// has its first largest-magnitude rounded component positive. Exact zeros
/// are positive. Repeated roots or ambiguous enclosures are inconclusive.
/// Only certified changes the two candidate arrays. An optional columns
/// executor calls work(j) once per j in [0,n) and joins before returning.
template<class Columns = solve_detail::SerialColumns>
SolveStatus rounded_symmetric_eigen_cm(std::span<const double> a,
                                       std::span<double> values,
                                       std::span<double> vectors,
                                       Columns columns = {}) {
    const auto n = values.size();
    if (!n || a.size() / n != n || a.size() % n || vectors.size() != a.size())
        return SolveStatus::invalid_input;
    // The candidate arrays commit separately. Overlapping spans cannot
    // preserve the input matrix or both rounded outputs.
    const auto overlaps = [](std::span<const double> x, std::span<const double> y) {
        const std::less<const double*> less;
        return less(x.data(), y.data() + y.size()) &&
               less(y.data(), x.data() + x.size());
    };
    if (overlaps(a, values) || overlaps(a, vectors) || overlaps(values, vectors))
        return SolveStatus::invalid_input;
    if (!solve_detail::environment_ok()) return SolveStatus::inconclusive;
    if (!solve_detail::finite(a) || !solve_detail::finite(values) ||
        !solve_detail::finite(vectors))
        return SolveStatus::invalid_input;
    for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t j = 0; j < i; ++j)
            if (a[j * n + i] != a[i * n + j]) return SolveStatus::invalid_input;
        if (i && values[i] < values[i - 1]) return SolveStatus::invalid_input;
        if (i && values[i] == values[i - 1]) return SolveStatus::inconclusive;
    }
    std::vector<double> roots(n), basis(vectors.size());
    std::vector<std::atomic<bool>> claimed(n);
    std::atomic<bool> failed{false};
    columns(n, [&](std::size_t j) {
        if (failed.load(std::memory_order_relaxed)) return;
        if (j >= n || claimed[j].exchange(true, std::memory_order_relaxed) ||
            !solve_detail::eigenpair(a, values, vectors, j, roots[j],
                                     std::span<double>(basis).subspan(j * n, n))) {
            failed.store(true, std::memory_order_relaxed);
            return;
        }
    });
    if (failed.load(std::memory_order_relaxed) ||
        std::any_of(claimed.begin(), claimed.end(), [](const auto& done) {
            return !done.load(std::memory_order_relaxed);
        }))
        return SolveStatus::inconclusive;
    std::copy(roots.begin(), roots.end(), values.begin());
    std::copy(basis.begin(), basis.end(), vectors.begin());
    return SolveStatus::certified;
}

}  // namespace rgsafemath
#endif
