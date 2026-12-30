// SPDX-License-Identifier: MIT
#include "../integrations/gpridge/rgsafemath_covariance.hpp"

#include <stdexcept>

namespace {
namespace cov = rgsm::covariance;
using Vector = std::vector<double>;

void require(bool ok, const char *why) {
  if (!ok)
    throw std::runtime_error(why);
}

template <class F> void invalid(F f) {
  try {
    f();
  } catch (const std::invalid_argument &) {
    return;
  }
  throw std::runtime_error("accepted inconsistent matrix dimensions");
}
} // namespace

int main() {
  // K = L L^T. Unit diagonal and small dyadic entries give an exact
  // factorization, two trailing updates and a one-row final panel.
  constexpr int n = 513;
  Vector l(n * n), k(n * n), x(n), rhs(n), weights;
  for (int i = 0; i < n; ++i) {
    x[i] = (i % 5) - 2;
    l[i + i * n] = 1;
    for (int j = 0; j < i; ++j)
      if (i / 256 != j / 256)
        l[i + j * n] = ((i + 3 * j) % 7 - 3) * 0x1p-4;
  }
  for (int j = 0; j < n; ++j)
    for (int i = 0; i < n; ++i) {
      double sum = 0;
      for (int t = 0; t <= std::min(i, j); ++t)
        sum += l[i + t * n] * l[j + t * n];
      k[i + j * n] = sum;
      rhs[i] += sum * x[j];
    }

  int calls = 0;
  auto update = [&](int rows, int width, const double *a, double *c, int ld) {
    ++calls;
    require(ld == n && width == 256 && rows == n - calls * width, "panel");
    require(c - a == ld * width, "panel offset");
    for (int j = 0; j < rows; ++j)
      for (int i = j; i < rows; ++i) {
        double sum = 0;
        for (int t = 0; t < width; ++t)
          sum += a[i + t * ld] * a[j + t * ld];
        c[i + j * ld] -= sum;
      }
    return true;
  };
  const auto fit = cov::factor_and_solve(k, rhs, n, update, &weights);
  require(fit.ok && calls == 2 && weights == x && fit.rel_res == 0,
          "exact blocked solve");
  require(fit.digest_L == cov::fnv1a_f64(l.data(), l.size()), "factor");

  auto reject = [](int, int, const double *, double *, int) { return false; };
  weights.clear();
  require(!cov::factor_and_solve(k, rhs, n, reject, &weights).ok &&
              weights.empty(),
          "failed product");
  require(!cov::factor_and_solve({-1.0}, {1.0}, 1, reject).ok, "pivot");
  invalid([&] { cov::factor_and_solve({1, 2}, {1}, 1, reject); });
  invalid([&] { cov::factor_and_solve({1}, {1, 2}, 1, reject); });
  invalid([&] { cov::factor_and_solve({}, {}, 0, reject); });
  double gain;
  invalid([&] {
    cov::build_sexpat_invdist_gp(1, 1, 1.5, 0.35, 1e-8, 1e-6, k, rhs, gain);
  });
}
