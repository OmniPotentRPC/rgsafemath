// SPDX-License-Identifier: MIT
// Analytical systems, bad witnesses and residuals below the first subnormal.
#include "../integrations/gpridge/rgsafemath_solve_certificate.hpp"
#include <climits>
#include <cstdio>

namespace {
using rgsm::covariance::VerifiedSystem;
using Vec = std::vector<double>;
void check(bool ok) {
  if (!ok)
    throw std::runtime_error("incorrect solve certificate");
}
template <class Exception, class F> void rejects(F f) {
  try {
    f();
  } catch (const Exception &) {
    return;
  }
  throw std::runtime_error("accepted invalid certificate");
}
const double tiny = std::numeric_limits<double>::denorm_min();
const double nan_value = std::numeric_limits<double>::quiet_NaN();

void fractions() {
  VerifiedSystem a(1, {3}, {1}, 1);
  check(a.defect_bound() == 0 && a.eigenvalue_lower_bound() == 1);
  int cases = 0;
  for (int m = 1; m <= 1024; ++m)
    for (int sign : {-1, 1}) {
      const double rhs = sign * m;
      auto solve = [](const Vec &r) { return Vec{r[0] / 3}; };
      auto v = a.refine({rhs}, {1, 3, 5, -7}, 4, solve);
      check(v.certified() && v.weights == Vec{rhs / 3});
      check(v.predictions == Vec{rhs / 3, rhs, 5 * rhs / 3, -7 * rhs / 3});
      if (m == 1)
        check(v.weights[0] * 5 != v.predictions[2]);
      ++cases;
    }
  std::printf("Certified %d scalar solves and %d query words.\n", cases,
              4 * cases);
}

void coupled() {
  VerifiedSystem a(2, {3, 1, 1, 3}, {1, 1, nan_value, 0}, 1);
  check(a.defect_bound() == 0);
  int i = 0;
  auto solve = [&](const Vec &r) {
    if (!i++) {
      check(r == Vec{1, 0});
      return Vec{0.375 + 0x1p-54, -0.125};
    }
    check(r == Vec{-3 * 0x1p-54, -0x1p-54});
    return Vec{-0x1p-54, 0};
  };
  auto x = a.refine({1, 0}, {1, 1, 3, -1, 3, 1}, 2, solve);
  check(x.certified() && x.steps.size() == 2 && i == 2);
  check(x.steps[0].undecided_weights == 2 && x.steps[1].weight_radius == 0);
  check(x.weights == Vec{0.375, -0.125} && x.predictions == Vec{0.25, 1.25, 1});
  auto no = a.refine({1, 0}, {1, 0}, 4, [](const Vec &) { return Vec{0, 0}; });
  check(!no.certified() && no.predictions.empty() && no.steps.size() == 4);
  check(no.steps.back().undecided_weights == 2 &&
        no.steps.back().undecided_queries == 1);
}

void endpoints() {
  auto identity = [](const Vec &v) { return v; };
  VerifiedSystem a(2, {1, 0, -0., 1}, {0, 0, 0, 0}, 0);
  auto s = a.refine({1, 0x1p-53}, {1, 1, 1, 3, 0, -tiny}, 1, identity);
  check(s.certified() && s.predictions == Vec{1, 1 + 0x1p-51, 0});
  check(std::signbit(s.predictions.back()));
  auto z = a.refine({-0., 0}, {}, 1, identity);
  check(z.certified() && z.weights[0] == 0 && !std::signbit(z.weights[0]));
  // The exact residual is -2^-1075. Treating its rounded zero as
  // exact would certify two subnormal units for a query equal to one.
  VerifiedSystem b(1, {1.5}, {0.75}, 0);
  auto v = b.refine({tiny}, {1.5}, 1, identity);
  check(!v.certified() && v.steps[0].residual_bound == tiny &&
        v.steps[0].undecided_queries == 1);
}

void invalid() {
  using Bad = std::invalid_argument;
  rejects<Bad>([] { VerifiedSystem a(0, {}, {}, 0); });
  rejects<Bad>([] { VerifiedSystem a(2, {1, 2, 3}, {1, 2, 3}, 0); });
  rejects<Bad>([] { VerifiedSystem a(2, {2, 0, tiny, 2}, {1, 0, 0, 1}, 0); });
  rejects<Bad>([] { VerifiedSystem a(1, {nan_value}, {0}, 0); });
  rejects<Bad>([] { VerifiedSystem a(1, {1}, {nan_value}, 0); });
  for (int k : {INT_MIN, INT_MAX, -1022, 1024})
    rejects<Bad>([k] { VerifiedSystem a(1, {1}, {0}, k); });
  rejects<std::domain_error>([] { VerifiedSystem a(1, {0}, {0}, 0); });
  rejects<std::domain_error>([] { VerifiedSystem a(1, {3}, {0}, 1); });
  rejects<std::overflow_error>([] { VerifiedSystem a(1, {1}, {0x1p700}, 0); });
  VerifiedSystem a(1, {1}, {0}, 0);
  auto id = [](const Vec &v) { return v; };
  rejects<Bad>([&] { a.refine({1}, {}, 0, id); });
  rejects<Bad>([&] { a.refine({}, {}, 1, id); });
  rejects<Bad>([&] { a.refine({1}, {nan_value}, 1, id); });
  rejects<Bad>([&] {
    a.refine({1}, {}, 1, [](const Vec &) { return Vec{nan_value}; });
  });
  rejects<Bad>(
      [&] { a.refine({1}, {}, 1, [](const Vec &) { return Vec{}; }); });
}
} // namespace

int main() {
  fractions();
  coupled();
  endpoints();
  invalid();
  std::puts("Checked coupled solves, subnormal endpoints and rejection paths.");
}
