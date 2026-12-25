// MIT License — Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>
//
// Compares the Highway kernels (`rgsafemath_highway.cc`) bit for bit with the C ABI
// functions on every vector target this CPU supports, then times the best target.
#include "rgsafemath.h"
#include "rgsafemath_highway.h"

#include "hwy/highway.h"

#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <random>
#include <string>
#include <vector>

namespace {

struct SliceKernel {
  const char *name;
  void (*slice)(const double *, double *, size_t);
  double (*scalar)(double);
  double lo, hi;            // covered by the vector code
  double wide_lo, wide_hi;  // reaches into the ranges left to the scalar function
};

const SliceKernel kSlices[] = {
    {"erfcx", rgsafemath_hwy_erfcx_slice, rgsafemath_erfcx_certified, 0x1p-40, 100.0,
     -30.0, 30.0},
    {"exp", rgsafemath_hwy_exp_slice, rgsafemath_exp_certified, -706.0, 709.0, -760.0,
     720.0},
    {"phi1", rgsafemath_hwy_phi1_slice, rgsafemath_phi1_certified, -0.5, 0.5, -50.0,
     50.0},
    {"phi2", rgsafemath_hwy_phi2_slice, rgsafemath_phi2_certified, -0.5, 0.5, -50.0,
     50.0},
};

std::mt19937_64 rng(20261222);

double uniform(double lo, double hi) {
  return lo + (hi - lo) * (static_cast<double>(rng() >> 11) * 0x1p-53);
}

std::vector<double> slice_inputs(const SliceKernel &k) {
  std::vector<double> xs;
  for (int i = 0; i < 8192; ++i) xs.push_back(uniform(k.lo, k.hi));
  for (int i = 0; i < 8192; ++i) xs.push_back(uniform(k.wide_lo, k.wide_hi));
  // Each edge case sits alone between values the vector code covers.
  const double inf = std::numeric_limits<double>::infinity();
  for (const double edge : {0.0, -0.0, 0x1p-1074, -0x1p-1074, 0x1p-1022, k.lo, k.hi,
                            std::nextafter(k.lo, -inf), std::nextafter(k.hi, inf),
                            1.0e15, 1.0e20, 1.0e300, -1.0e300, inf, -inf,
                            std::numeric_limits<double>::quiet_NaN()}) {
    xs.push_back(edge);
    for (int i = 0; i < 16; ++i) xs.push_back(uniform(k.lo, k.hi));
  }
  return xs;
}

bool same(double a, double b) {
  return std::memcmp(&a, &b, sizeof(a)) == 0 || (std::isnan(a) && std::isnan(b));
}

// The lengths 0 to 67 cover every tail; `n` is the whole input.
template <class Check>
void for_lengths(size_t n, Check &&check) {
  for (size_t len = 0; len <= 67; ++len) check(len);
  for (size_t len : {size_t{255}, size_t{256}, size_t{257}, size_t{1000}, n}) check(len);
}

size_t slice_mismatches(const SliceKernel &k, const std::vector<double> &xs) {
  std::vector<double> got(xs.size());
  size_t bad = 0;
  for_lengths(xs.size(), [&](size_t len) {
    k.slice(xs.data(), got.data(), len);
    for (size_t i = 0; i < len; ++i) bad += !same(got[i], k.scalar(xs[i]));
  });
  return bad;
}

template <class Fn>
double bench_us(Fn &&fn, int iters) {
  for (int w = 0; w < 5; ++w) fn();
  const auto t0 = std::chrono::steady_clock::now();
  for (int i = 0; i < iters; ++i) fn();
  const auto t1 = std::chrono::steady_clock::now();
  return std::chrono::duration<double, std::micro>(t1 - t0).count() / iters;
}

}  // namespace

int main() {
  const size_t m = 65536;
  std::vector<double> a(m), b(m), exponents(4096);
  for (size_t i = 0; i < m; ++i) {
    a[i] = std::ldexp(uniform(-1.0, 1.0), static_cast<int>(rng() % 61) - 30);
    b[i] = std::ldexp(uniform(-1.0, 1.0), static_cast<int>(rng() % 61) - 30);
  }
  for (double &x : exponents) x = uniform(-40.0, 40.0);
  std::vector<std::vector<double>> inputs;
  for (const SliceKernel &k : kSlices) inputs.push_back(slice_inputs(k));

  size_t mismatches = 0;
  std::string targets;
  for (const int64_t target : hwy::SupportedAndGeneratedTargets()) {
    hwy::SetSupportedTargetsForTest(target);
    const std::string name = hwy::TargetName(target);
    targets += (targets.empty() ? "\"" : ", \"") + name + "\"";
    const auto report = [&](const char *what, size_t bad) {
      if (bad != 0) std::fprintf(stderr, "%s on %s: %zu mismatches\n", what, name.c_str(), bad);
      mismatches += bad;
    };
    report("target selection", name != rgsafemath_hwy_target_name());
    for (size_t k = 0; k < inputs.size(); ++k) {
      report(kSlices[k].name, slice_mismatches(kSlices[k], inputs[k]));
    }
    size_t sum2 = 0, dot2 = 0, lse = 0;
    for_lengths(m, [&](size_t len) {
      sum2 += !same(rgsafemath_hwy_sum2(a.data(), len), rgsafemath_sum2(a.data(), len));
      dot2 += !same(rgsafemath_hwy_dot2(a.data(), b.data(), len),
                    rgsafemath_dot2(a.data(), b.data(), len));
    });
    // An infinite term, and factors whose product or sum overflows.
    const double inf = std::numeric_limits<double>::infinity();
    const double most = std::numeric_limits<double>::max();
    for (size_t len = 1; len <= 67; ++len) {
      for (size_t i = 0; i < len; ++i) {
        for (const double special : {inf, -inf, most}) {
          std::vector<double> x(len, 1.0), y(len, 2.0);
          x[i] = x[(i + 9) % len] = special;
          const double want = special == most ? inf : special;
          sum2 += rgsafemath_hwy_sum2(x.data(), len) != rgsafemath_sum2(x.data(), len);
          dot2 += rgsafemath_hwy_dot2(x.data(), y.data(), len) != want;
        }
      }
    }
    // The largest numbers cancel, so the sum is finite and a running sum may not be.
    for (size_t len = 2; len <= 67; ++len) {
      for (size_t i = 0; i < len; ++i) {
        const double term = -3.5594711432566133e307;
        std::vector<double> x(len, 0.0), y(len, 1.0), half(len), two(len, 512.0);
        x[i] = term;
        x[(i + 1) % len] = most;
        if (len > 9) {
          x[(i + 3) % len] = most;
          x[(i + 9) % len] = -most;
        }
        for (size_t k = 0; k < len; ++k) half[k] = x[k] / 512.0;
        sum2 += rgsafemath_hwy_sum2(x.data(), len) != term + most;
        dot2 += rgsafemath_hwy_dot2(x.data(), y.data(), len) != term + most;
        dot2 += rgsafemath_hwy_dot2(half.data(), two.data(), len) != term + most;
      }
    }
    for_lengths(exponents.size(), [&](size_t len) {
      lse += !same(rgsafemath_hwy_log_sum_exp(exponents.data(), len),
                   rgsafemath_log_sum_exp_certified(exponents.data(), len));
    });
    report("sum2", sum2);
    report("dot2", dot2);
    report("log_sum_exp", lse);
  }
  hwy::SetSupportedTargetsForTest(0);
  if (targets.empty()) ++mismatches;

  std::printf("{\"highway_ok\": %s, \"targets\": [%s]", mismatches == 0 ? "true" : "false",
              targets.c_str());
  std::vector<double> out(1024);
  for (size_t k = 0; k < inputs.size(); ++k) {
    const double us = bench_us(
        [&] { kSlices[k].slice(inputs[k].data(), out.data(), out.size()); }, 1000);
    std::printf(", \"%s_1024_us\": %.3f", kSlices[k].name, us);
  }
  volatile double sink = 0.0;
  std::printf(", \"sum2_65536_us\": %.3f",
              bench_us([&] { sink = rgsafemath_hwy_sum2(a.data(), m); }, 500));
  std::printf(", \"dot2_65536_us\": %.3f",
              bench_us([&] { sink = rgsafemath_hwy_dot2(a.data(), b.data(), m); }, 500));
  std::printf(", \"lse_1024_us\": %.3f}\n",
              bench_us([&] { sink = rgsafemath_hwy_log_sum_exp(exponents.data(), 1024); }, 1000));
  (void)sink;
  return mismatches == 0 ? 0 : 1;
}
