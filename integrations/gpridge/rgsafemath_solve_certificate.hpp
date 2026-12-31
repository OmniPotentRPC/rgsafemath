// SPDX-License-Identifier: MIT
// A posteriori rounding certificates for one symmetric positive definite
// system. All checks refer to the binary64 matrix, RHS and query rows.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <rgsafemath_exact.hpp>
#include <stdexcept>
#include <vector>

namespace rgsm::covariance {

struct SolveStep {
  double residual_bound;
  double weight_radius;
  std::size_t undecided_weights;
  std::size_t undecided_queries;
};

struct CertifiedSolve {
  std::vector<SolveStep> steps;
  std::vector<double> weights, predictions;
  bool certified() const noexcept { return !weights.empty(); }
};

class VerifiedSystem {
  using Vec = std::vector<double>;
  using Exact = rgsafemath::ExactAccumulator<2>;
  using Word = std::uint64_t;
  static constexpr Word sign = Word{1} << 63;
  static constexpr Word infinity = Word{2047} << 52;

  const int n_;
  const Vec matrix_;
  double lower_ = 0, defect_ = 0, amplification_ = 0;

  static Word bits(double x) noexcept {
    Word w;
    std::memcpy(&w, &x, sizeof w);
    return w;
  }

  static double number(Word w) noexcept {
    double x;
    std::memcpy(&x, &w, sizeof x);
    return x;
  }

  static double power(int e) noexcept { return number(Word(e + 1023) << 52); }

  static void finite(const Vec &v) {
    for (double x : v)
      if ((bits(x) & ~sign) >= infinity)
        throw std::invalid_argument("nonfinite certificate input");
  }

  // Return the magnitude of the nearest word plus one step, preserving
  // exact zero. The word order agrees with the order of nonnegative
  // finite values, even when the nearest word underflows to zero.
  static Word upper(Exact &x, double rounded) {
    const Word w = bits(rounded) & ~sign;
    if (w >= infinity - 1)
      throw std::overflow_error("certificate bound exceeds binary64");
    if (!w) {
      x.normalize();
      for (int i = 0; i < Exact::kLimbs; ++i)
        if (x.limbs()[i])
          return 1;
      return 0;
    }
    return w + 1;
  }

  static double multiply_up(double x, double y) {
    Exact p;
    p.addProduct(x, y);
    return number(upper(p, p.value()));
  }

  static bool decide(const Exact &center, double radius, double &answer) {
    auto lo = center, hi = center;
    lo.add(-radius);
    hi.add(radius);
    answer = lo.value();
    return bits(answer) == bits(hi.value());
  }

  // Rows of the matrix are symmetric, so a contiguous column supplies
  // each row for residual updates. Each correction remains a separate
  // exact summand. Only the residual fed to the next solve is rounded.
  void add(const Vec &delta, const Vec &rows, std::vector<Exact> &x,
           std::vector<Exact> &r, std::vector<Exact> &q) const {
    for (int i = 0; i < n_; ++i) {
      x[i].add(delta[i]);
      const double *a = matrix_.data() + std::size_t(i) * n_;
      for (int j = 0; j < n_; ++j)
        r[i].addProduct(-a[j], delta[j]);
    }
    for (std::size_t i = 0; i < q.size(); ++i)
      for (int j = 0; j < n_; ++j)
        q[i].addProduct(rows[i * n_ + j], delta[j]);
  }

public:
  // The witness is the lower triangle of an approximate Cholesky
  // factor of A - 2^shift I. Both arrays are column major with ld = n.
  // Its upper triangle is ignored. Prove lambda_min(A) >= 2^(shift-1)
  // using n times the largest absolute defect entry.
  VerifiedSystem(int n, const Vec &matrix, const Vec &witness, int shift)
      : n_(n), matrix_(matrix) {
    if (n <= 0 || matrix.size() / n != std::size_t(n) || matrix.size() % n ||
        matrix.size() != witness.size())
      throw std::invalid_argument("certificate matrix size");
    int ceil_log = 0;
    for (unsigned k = unsigned(n - 1); k; k >>= 1)
      ++ceil_log;
    if (shift < (ceil_log + 1) / 2 - 1022 || shift > 1023 || shift < -1021)
      throw std::invalid_argument("certificate scale");
    const int e = (ceil_log + 1) / 2 + 1 - shift;
    finite(matrix_);
    const double tau = power(shift);
    lower_ = power(shift - 1);
    amplification_ = power(e);
    Word largest = 0;
    for (int j = 0; j < n_; ++j) {
      const auto base = std::size_t(j) * n_;
      for (int i = j; i < n_; ++i) {
        const Word x = bits(matrix_[base + i]),
                   y = bits(matrix_[std::size_t(i) * n_ + j]);
        if (x != y && ((x | y) & ~sign))
          throw std::invalid_argument("nonsymmetric matrix");
        if ((bits(witness[base + i]) & ~sign) >= infinity)
          throw std::invalid_argument("nonfinite lower factor");
        Exact entry;
        entry.add(matrix_[base + i]);
        if (i == j)
          entry.add(-tau);
        for (int k = 0; k <= j; ++k)
          entry.addProduct(-witness[std::size_t(k) * n_ + i],
                           witness[std::size_t(k) * n_ + j]);
        largest = std::max(largest, upper(entry, entry.value()));
      }
    }
    defect_ = multiply_up(double(n_), number(largest));
    if (bits(defect_) > bits(lower_))
      throw std::domain_error("factor does not prove the eigenvalue bound");
  }

  double eigenvalue_lower_bound() const noexcept { return lower_; }
  double defect_bound() const noexcept { return defect_; }

  // The callback takes the rounded residual and returns any finite
  // binary64 correction. Rows contains consecutive length-n query rows.
  // A failure to decide every word returns only the trace. In
  // particular no midpoint guess can escape as a certified result.
  template <class Solve>
  CertifiedSolve refine(Vec rhs, Vec rows, int limit, Solve solve) const {
    if (limit < 1 || rhs.size() != std::size_t(n_) || rows.size() % n_)
      throw std::invalid_argument("certificate vector size or step count");
    finite(rhs);
    finite(rows);
    const auto count = rows.size() / n_;
    std::vector<Exact> x(n_), r(n_), queries(count);
    for (int i = 0; i < n_; ++i)
      r[i].add(rhs[i]);
    CertifiedSolve result;
    Vec weights(n_), predictions(count);
    for (int pass = 0; pass < limit; ++pass) {
      const Vec delta = solve(static_cast<const Vec &>(rhs));
      if (delta.size() != rhs.size())
        throw std::invalid_argument("correction size");
      finite(delta);
      add(delta, rows, x, r, queries);
      Word max_residual = 0;
      for (int i = 0; i < n_; ++i) {
        rhs[i] = r[i].value();
        max_residual = std::max(max_residual, upper(r[i], rhs[i]));
      }
      const double bound = number(max_residual);
      const double radius = multiply_up(bound, amplification_);
      SolveStep step{bound, radius, 0, 0};
      for (int i = 0; i < n_; ++i)
        if (!decide(x[i], radius, weights[i]))
          ++step.undecided_weights;
      for (std::size_t i = 0; i < count; ++i) {
        auto lo = queries[i], hi = lo;
        for (int j = 0; j < n_; ++j) {
          const double coeff = number(bits(rows[i * n_ + j]) & ~sign);
          lo.addProduct(-coeff, radius);
          hi.addProduct(coeff, radius);
        }
        predictions[i] = lo.value();
        if (bits(predictions[i]) != bits(hi.value()))
          ++step.undecided_queries;
      }
      result.steps.push_back(step);
      if (!step.undecided_weights && !step.undecided_queries) {
        result.weights.swap(weights);
        result.predictions.swap(predictions);
        break;
      }
    }
    return result;
  }
};
} // namespace rgsm::covariance
