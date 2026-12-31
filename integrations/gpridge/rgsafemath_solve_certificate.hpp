// SPDX-License-Identifier: MIT
// A posteriori rounding certificates for one symmetric positive definite
// system. All checks refer to the binary64 matrix, RHS and query rows.
#pragma once

#include <algorithm>
#include <cfenv>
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

struct QueryStep {
  double residual_bound;
  std::size_t undecided_queries;
  bool exact_residual;
};

struct CertifiedQueries {
  std::vector<QueryStep> steps;
  std::vector<double> predictions;
  bool exact_first = false;
  bool escalated_exact = false;
  bool certified() const noexcept { return !predictions.empty(); }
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

  static bool env_ok() noexcept {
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

  static double up_ieee(double x) noexcept {
    constexpr double inf = std::numeric_limits<double>::infinity();
    return std::isfinite(x) ? std::nextafter(x, inf) : inf;
  }

  static double dn_ieee(double x) noexcept {
    constexpr double inf = std::numeric_limits<double>::infinity();
    return std::isfinite(x) ? std::nextafter(x, -inf) : -inf;
  }

  static double dn_pos_or_inf(double x) noexcept {
    constexpr double inf = std::numeric_limits<double>::infinity();
    if (!std::isfinite(x))
      return std::isnan(x) ? 0.0 : inf;
    if (x <= 0.0)
      return 0.0;
    const double d = std::nextafter(x, -inf);
    return d > 0.0 ? d : 0.0;
  }

  static bool exact_zero(Exact &x) noexcept {
    x.normalize();
    if (x.nonfinite() != 0.0)
      return false;
    for (int i = 0; i < Exact::kLimbs; ++i)
      if (x.limbs()[i] != 0)
        return false;
    return true;
  }

  static double exact_upper(Exact &x) noexcept {
    constexpr double inf = std::numeric_limits<double>::infinity();
    const double v = x.value();
    if (!std::isfinite(v))
      return inf;
    if (v == 0.0 && exact_zero(x))
      return 0.0;
    return up_ieee(v);
  }

  static double exact_mag_bound(Exact &x, double rounded) noexcept {
    if (rounded == 0.0 && exact_zero(x))
      return 0.0;
    return up_ieee(std::abs(rounded));
  }

  static double dn_sqrt_exact(const Exact &x) noexcept {
    constexpr double inf = std::numeric_limits<double>::infinity();
    const double v = x.value();
    if (!std::isfinite(v))
      return std::isnan(v) ? 0.0 : inf;
    if (v <= 0.0)
      return 0.0;
    const double lo = dn_pos_or_inf(v);
    if (!std::isfinite(lo))
      return inf;
    if (lo <= 0.0)
      return 0.0;
    return dn_pos_or_inf(rgsafemath::detail::sqrt_ieee(lo));
  }

  static bool compensated_row(const double *row, int n, double bi,
                              const double *x, double gu, double tiny,
                              double one_minus_gu, double prod_eta,
                              double &hi_out, double &lo_out,
                              double &rad_out) noexcept {
    RGSAFEMATH_KEEP_ORDER
    using rgsafemath::detail::div_ieee;
    using rgsafemath::detail::fused;
    using rgsafemath::detail::ordered;
    using rgsafemath::detail::round_barrier;
    double hi = bi;
    double lo = 0.0;
    double mag = 0.0;
    for (int t = 0; t < n; ++t) {
      const double neg_a = -row[t];
      const double p = round_barrier(neg_a * x[t]);
      const double pe = fused(neg_a, x[t], -p);
      const double s = ordered(hi + p);
      const double w = ordered(s - hi);
      const double e =
          ordered(ordered(hi - ordered(s - w)) + ordered(p - w));
      hi = s;
      lo = ordered(ordered(lo + pe) + e);
      mag = ordered(ordered(mag + std::abs(pe)) + std::abs(e));
    }
    const double m =
        up_ieee(div_ieee(up_ieee(ordered(mag + tiny)), one_minus_gu));
    const double er = up_ieee(ordered(
        up_ieee(ordered(up_ieee(round_barrier(gu * m)) + tiny)) + prod_eta));
    if (!std::isfinite(hi) || !std::isfinite(lo) || !std::isfinite(mag) ||
        !std::isfinite(er))
      return false;
    hi_out = hi;
    lo_out = lo;
    rad_out = er;
    return true;
  }

  static double abs_res_bound(double hi, double lo, double rad, double &mid_out,
                              double &err_out) noexcept {
    RGSAFEMATH_KEEP_ORDER
    constexpr double inf = std::numeric_limits<double>::infinity();
    const double mid = rgsafemath::detail::ordered(hi + lo);
    if (!std::isfinite(mid) || !std::isfinite(rad) || !(rad >= 0.0))
      return inf;
    const double ab = std::abs(mid);
    const double ab_up = up_ieee(ab);
    if (!std::isfinite(ab_up))
      return inf;
    const double ulp = rgsafemath::detail::ordered(ab_up - ab);
    const double er = up_ieee(rgsafemath::detail::ordered(rad + ulp));
    const double bound = up_ieee(rgsafemath::detail::ordered(ab + er));
    if (!std::isfinite(er) || !std::isfinite(bound))
      return inf;
    mid_out = mid;
    err_out = er;
    return bound;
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

  // Certify only the linear query predictions q_j^T A^-1 b using the verified
  // eigenvalue lower bound and an adaptive compensated-to-exact residual
  // ledger with L2 Cauchy-Schwarz bounds. Returns an empty predictions vector
  // on inconclusive refinement or non-IEEE rounding environment.
  template <class Solve>
  CertifiedQueries refine_queries(Vec rhs, Vec rows, int limit,
                                  Solve solve) const {
    if (limit < 1 || rhs.size() != std::size_t(n_) || rows.empty() ||
        rows.size() % n_)
      throw std::invalid_argument("certificate vector size or step count");
    finite(rhs);
    finite(rows);
    CertifiedQueries result;
    if (!env_ok())
      return result;

    const auto count = rows.size() / std::size_t(n_);
    const Vec b_orig = rhs;
    Vec q_norm_lo(count, 0.0), q_norm_hi(count, 0.0);
    for (std::size_t j = 0; j < count; ++j) {
      Exact sq;
      for (int i = 0; i < n_; ++i)
        sq.addSquare(rows[j * std::size_t(n_) + std::size_t(i)]);
      const double sq_hi = exact_upper(sq);
      q_norm_hi[j] =
          (sq_hi == 0.0) ? 0.0 : up_ieee(rgsafemath::detail::sqrt_ieee(sq_hi));
      q_norm_lo[j] = dn_sqrt_exact(sq);
      if (!std::isfinite(q_norm_hi[j]) || !std::isfinite(q_norm_lo[j]))
        return result;
    }

    constexpr int kMaxCompN = 1 << 20;
    bool using_exact = (n_ > kMaxCompN);
    double gu = 0.0, tiny = 0.0, one_minus_gu = 1.0, prod_eta = 0.0;
    if (!using_exact) {
      constexpr double u = 0x1p-53;
      constexpr double eta = std::numeric_limits<double>::denorm_min();
      const double two_n = static_cast<double>(2 * n_);
      const double two_n_u = rgsafemath::detail::round_barrier(two_n * u);
      const double denom = dn_ieee(rgsafemath::detail::ordered(1.0 - two_n_u));
      gu = up_ieee(rgsafemath::detail::div_ieee(two_n_u, denom));
      tiny = up_ieee(rgsafemath::detail::div_ieee(
          up_ieee(rgsafemath::detail::round_barrier(two_n * eta)), denom));
      one_minus_gu = dn_ieee(rgsafemath::detail::ordered(1.0 - gu));
      prod_eta =
          up_ieee(rgsafemath::detail::round_barrier(static_cast<double>(n_) * eta));
    }

    Vec mid = b_orig;
    Vec err(std::size_t(n_), 0.0);
    Vec next_mid(std::size_t(n_), 0.0);
    Vec next_err(std::size_t(n_), 0.0);
    Vec abs_r(std::size_t(n_), 0.0);
    std::vector<Vec> deltas;
    std::vector<Exact> exact_r;
    if (using_exact) {
      exact_r.resize(std::size_t(n_));
      for (int i = 0; i < n_; ++i)
        exact_r[std::size_t(i)].add(b_orig[std::size_t(i)]);
    }

    std::vector<Exact> centers(count);
    Vec predictions(count, 0.0);
    std::vector<std::uint8_t> decided(count, 0);
    std::size_t undecided = count;

    auto radius_hi = [&](double nr, double qh) noexcept {
      RGSAFEMATH_KEEP_ORDER
      if (!std::isfinite(nr) || !std::isfinite(qh))
        return std::numeric_limits<double>::infinity();
      if (nr == 0.0 || qh == 0.0)
        return 0.0;
      return up_ieee(rgsafemath::detail::div_ieee(
          up_ieee(rgsafemath::detail::round_barrier(nr * qh)), lower_));
    };

    auto radius_lo = [&](double el, double ql) noexcept {
      RGSAFEMATH_KEEP_ORDER
      if (!std::isfinite(el) || !std::isfinite(ql))
        return std::numeric_limits<double>::infinity();
      if (el == 0.0 || ql == 0.0)
        return 0.0;
      const double prod =
          dn_pos_or_inf(rgsafemath::detail::round_barrier(el * ql));
      if (!std::isfinite(prod))
        return std::numeric_limits<double>::infinity();
      if (prod == 0.0)
        return 0.0;
      return dn_pos_or_inf(rgsafemath::detail::div_ieee(prod, lower_));
    };

    auto residual_norm_hi = [&]() noexcept {
      Exact rr;
      for (double v : abs_r)
        rr.addSquare(v);
      const double rr_hi = exact_upper(rr);
      return (rr_hi == 0.0) ? 0.0
                            : up_ieee(rgsafemath::detail::sqrt_ieee(rr_hi));
    };

    auto decide_all = [&](double nr) noexcept {
      if (!std::isfinite(nr))
        return false;
      for (std::size_t j = 0; j < count; ++j) {
        if (decided[j])
          continue;
        const double rad = radius_hi(nr, q_norm_hi[j]);
        if (!std::isfinite(rad))
          return false;
        Exact lo = centers[j], hi = centers[j];
        if (rad > 0.0) {
          lo.add(-rad);
          hi.add(rad);
        }
        const double aa = lo.value();
        const double bb = hi.value();
        if (std::isfinite(aa) && bits(aa) == bits(bb)) {
          predictions[j] = aa;
          decided[j] = 1;
          --undecided;
        }
      }
      return true;
    };

    auto too_wide = [&](const Vec &cur_err, double nr) noexcept {
      RGSAFEMATH_KEEP_ORDER
      Exact ee;
      for (double v : cur_err)
        ee.addSquare(v);
      const double el = dn_sqrt_exact(ee);
      if (!std::isfinite(el) || !std::isfinite(nr))
        return true;
      if (el == 0.0)
        return false;
      if (nr > 0.0 && el >= 0.5 * nr)
        return true;
      for (std::size_t j = 0; j < count; ++j) {
        if (decided[j])
          continue;
        const double fl = radius_lo(el, q_norm_lo[j]);
        if (!std::isfinite(fl))
          return true;
        const double c_abs = std::abs(centers[j].value());
        const double cur_r = radius_hi(nr, q_norm_hi[j]);
        if (!std::isfinite(c_abs) || !std::isfinite(cur_r))
          return true;
        const double cap =
            up_ieee(rgsafemath::detail::ordered(up_ieee(c_abs) + cur_r));
        const double p = up_ieee(cap);
        const double p_up = up_ieee(p);
        if (!std::isfinite(cap) || !std::isfinite(p) || !std::isfinite(p_up))
          return true;
        const double cell = rgsafemath::detail::ordered(p_up - p);
        const double diam = rgsafemath::detail::round_barrier(2.0 * fl);
        if (!std::isfinite(diam) || diam > cell)
          return true;
      }
      return false;
    };

    for (int pass = 0; pass < limit; ++pass) {
      const Vec delta = solve(static_cast<const Vec &>(mid));
      if (delta.size() != std::size_t(n_))
        throw std::invalid_argument("correction size");
      finite(delta);
      if (!env_ok())
        return result;

      for (std::size_t j = 0; j < count; ++j) {
        if (decided[j])
          continue;
        for (int i = 0; i < n_; ++i)
          centers[j].addProduct(rows[j * std::size_t(n_) + std::size_t(i)],
                                delta[std::size_t(i)]);
      }

      if (using_exact) {
        for (int i = 0; i < n_; ++i) {
          const double *row = matrix_.data() + std::size_t(i) * std::size_t(n_);
          for (int t = 0; t < n_; ++t)
            exact_r[std::size_t(i)].addProduct(-row[t], delta[std::size_t(t)]);
          const double rd = exact_r[std::size_t(i)].value();
          if (!std::isfinite(rd))
            return result;
          mid[std::size_t(i)] = rd;
          const double ab = exact_mag_bound(exact_r[std::size_t(i)], rd);
          if (!std::isfinite(ab))
            return result;
          abs_r[std::size_t(i)] = ab;
        }
        const double nr = residual_norm_hi();
        if (!decide_all(nr))
          return result;
        result.steps.push_back(QueryStep{nr, undecided, true});
        if (!undecided) {
          if (env_ok())
            result.predictions.swap(predictions);
          return result;
        }
        if (std::all_of(mid.begin(), mid.end(),
                        [](double v) { return v == 0.0; }))
          return result;
        continue;
      }

      deltas.push_back(delta);
      bool overflowed = false;
      for (int i = 0; i < n_; ++i) {
        const double *row = matrix_.data() + std::size_t(i) * std::size_t(n_);
        double hi = 0.0, lo = 0.0, rad = 0.0;
        if (!compensated_row(row, n_, mid[std::size_t(i)], delta.data(), gu,
                             tiny, one_minus_gu, prod_eta, hi, lo, rad)) {
          overflowed = true;
          break;
        }
        const double rad_tot =
            up_ieee(rgsafemath::detail::ordered(rad + err[std::size_t(i)]));
        double nm = 0.0, ne = 0.0;
        const double ab = abs_res_bound(hi, lo, rad_tot, nm, ne);
        if (!std::isfinite(ab)) {
          overflowed = true;
          break;
        }
        next_mid[std::size_t(i)] = nm;
        next_err[std::size_t(i)] = ne;
        abs_r[std::size_t(i)] = ab;
      }

      bool need_exact = overflowed;
      double nr = std::numeric_limits<double>::infinity();
      if (!overflowed) {
        nr = residual_norm_hi();
        if (!std::isfinite(nr) || !decide_all(nr)) {
          need_exact = true;
        } else if (!undecided) {
          result.steps.push_back(QueryStep{nr, 0, false});
          if (env_ok())
            result.predictions.swap(predictions);
          return result;
        } else {
          const bool all_zero = std::all_of(next_mid.begin(), next_mid.end(),
                                            [](double v) { return v == 0.0; });
          need_exact =
              all_zero || (pass + 1 == limit) || too_wide(next_err, nr);
        }
      }

      if (!need_exact) {
        result.steps.push_back(QueryStep{nr, undecided, false});
        mid.swap(next_mid);
        err.swap(next_err);
        continue;
      }

      bool escalate_full = (pass > 0) || overflowed || (pass + 1 == limit);
      if (!escalate_full) {
        result.exact_first = true;
        for (int i = 0; i < n_; ++i) {
          Exact r;
          r.add(b_orig[std::size_t(i)]);
          const double *row = matrix_.data() + std::size_t(i) * std::size_t(n_);
          for (int t = 0; t < n_; ++t)
            r.addProduct(-row[t], delta[std::size_t(t)]);
          const double rd = r.value();
          if (!std::isfinite(rd))
            return result;
          r.add(-rd);
          const double tail = exact_mag_bound(r, r.value());
          if (!std::isfinite(tail))
            return result;
          const double ab =
              (rd == 0.0 && tail == 0.0)
                  ? 0.0
                  : up_ieee(rgsafemath::detail::ordered(std::abs(rd) + tail));
          if (!std::isfinite(ab))
            return result;
          next_mid[std::size_t(i)] = rd;
          next_err[std::size_t(i)] = tail;
          abs_r[std::size_t(i)] = ab;
        }
        nr = residual_norm_hi();
        if (!decide_all(nr))
          return result;
        if (!undecided) {
          result.steps.push_back(QueryStep{nr, 0, true});
          if (env_ok())
            result.predictions.swap(predictions);
          return result;
        }
        if (std::all_of(next_mid.begin(), next_mid.end(),
                        [](double v) { return v == 0.0; })) {
          result.steps.push_back(QueryStep{nr, undecided, true});
          return result;
        }
        if (!too_wide(next_err, nr)) {
          result.steps.push_back(QueryStep{nr, undecided, true});
          mid.swap(next_mid);
          err.swap(next_err);
          continue;
        }
        escalate_full = true;
      }

      using_exact = true;
      result.escalated_exact = true;
      exact_r.assign(std::size_t(n_), Exact{});
      for (int i = 0; i < n_; ++i) {
        const double *row = matrix_.data() + std::size_t(i) * std::size_t(n_);
        exact_r[std::size_t(i)].add(b_orig[std::size_t(i)]);
        for (const auto &d_prev : deltas) {
          for (int t = 0; t < n_; ++t)
            exact_r[std::size_t(i)].addProduct(-row[t], d_prev[std::size_t(t)]);
        }
        const double rd = exact_r[std::size_t(i)].value();
        if (!std::isfinite(rd))
          return result;
        mid[std::size_t(i)] = rd;
        const double ab = exact_mag_bound(exact_r[std::size_t(i)], rd);
        if (!std::isfinite(ab))
          return result;
        abs_r[std::size_t(i)] = ab;
      }
      deltas.clear();
      nr = residual_norm_hi();
      if (!decide_all(nr))
        return result;
      result.steps.push_back(QueryStep{nr, undecided, true});
      if (!undecided) {
        if (env_ok())
          result.predictions.swap(predictions);
        return result;
      }
      if (std::all_of(mid.begin(), mid.end(),
                      [](double v) { return v == 0.0; }))
        return result;
    }
    return result;
  }
};
} // namespace rgsm::covariance
