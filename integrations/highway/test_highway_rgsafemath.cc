// MIT License — Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>
//
// Verification & benchmark harness for Google Highway portable SIMD backend
// (`rgsafemath_highway.cc`) vs hand-written Rust AVX-512F kernels and scalar.
#include "rgsafemath.h"
#include "rgsafemath_highway.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

static int64_t ulp_ordered(uint64_t bits) {
  int64_t ai;
  std::memcpy(&ai, &bits, sizeof(ai));
  if (ai < 0) {
    ai = INT64_MIN - ai;
  }
  return ai;
}

static int64_t ulp_dist(double a, double b) {
  uint64_t ua, ub;
  std::memcpy(&ua, &a, 8);
  std::memcpy(&ub, &b, 8);
  const int64_t oa = ulp_ordered(ua);
  const int64_t ob = ulp_ordered(ub);
  if (oa > ob) {
    return oa - ob;
  }
  return ob - oa;
}

template <class Fn>
static double bench_us(Fn &&fn, int iters) {
  for (int w = 0; w < 5; ++w) fn();
  auto t0 = std::chrono::steady_clock::now();
  for (int i = 0; i < iters; ++i) fn();
  auto t1 = std::chrono::steady_clock::now();
  return std::chrono::duration<double, std::micro>(t1 - t0).count() / iters;
}

int main() {
  const char *target = rgsafemath_hwy_target_name();

  // 1. Accuracy audit vs Rust scalar certified kernels across 4096 points.
  const size_t N = 4096;
  std::vector<double> xs_erfcx(N), out_hwy(N), out_rust(N);
  std::vector<double> xs_exp(N), xs_phi(N);
  for (size_t i = 0; i < N; ++i) {
    xs_erfcx[i] = 0.001 + static_cast<double>(i) * 0.025;
    xs_exp[i] = -10.0 + static_cast<double>(i) * (20.0 / N);
    xs_phi[i] = -0.49 + static_cast<double>(i) * (0.98 / N);
  }
  // Inject negative / zero / asymptotic edge lanes to verify fallback paths.
  xs_erfcx[3] = 0.0;
  xs_erfcx[17] = -1.5;
  xs_erfcx[99] = 1.0e20;

  rgsafemath_hwy_erfcx_slice(xs_erfcx.data(), out_hwy.data(), N);
  rgsafemath_erfcx_slice(xs_erfcx.data(), out_rust.data(), N);
  int64_t max_erfcx_ulp = 0;
  for (size_t i = 0; i < N; ++i) {
    int64_t d = ulp_dist(out_hwy[i], rgsafemath_erfcx_certified(xs_erfcx[i]));
    if (d > max_erfcx_ulp) max_erfcx_ulp = d;
  }

  rgsafemath_hwy_exp_slice(xs_exp.data(), out_hwy.data(), N);
  int64_t max_exp_ulp = 0;
  for (size_t i = 0; i < N; ++i) {
    int64_t d = ulp_dist(out_hwy[i], rgsafemath_exp_certified(xs_exp[i]));
    if (d > max_exp_ulp) max_exp_ulp = d;
  }

  rgsafemath_hwy_phi1_slice(xs_phi.data(), out_hwy.data(), N);
  int64_t max_phi1_ulp = 0;
  for (size_t i = 0; i < N; ++i) {
    int64_t d = ulp_dist(out_hwy[i], rgsafemath_phi1_certified(xs_phi[i]));
    if (d > max_phi1_ulp) max_phi1_ulp = d;
  }

  rgsafemath_hwy_phi2_slice(xs_phi.data(), out_hwy.data(), N);
  int64_t max_phi2_ulp = 0;
  for (size_t i = 0; i < N; ++i) {
    int64_t d = ulp_dist(out_hwy[i], rgsafemath_phi2_certified(xs_phi[i]));
    if (d > max_phi2_ulp) max_phi2_ulp = d;
  }

  // 2. Sum2 / Dot2 / LogSumExp accuracy + throughput on 65,536 elements.
  const size_t M = 65536;
  std::vector<double> a(M), b(M);
  for (size_t i = 0; i < M; ++i) {
    a[i] = std::sin(static_cast<double>(i) * 0.37);
    b[i] = std::cos(static_cast<double>(i) * 0.61);
  }
  const double s_hwy = rgsafemath_hwy_sum2(a.data(), M);
  const double s_rust = rgsafemath_sum2(a.data(), M);
  const double d_hwy = rgsafemath_hwy_dot2(a.data(), b.data(), M);
  const double d_rust = rgsafemath_dot2(a.data(), b.data(), M);
  const double lse_hwy = rgsafemath_hwy_log_sum_exp(xs_exp.data(), N);
  const double lse_rust = rgsafemath_log_sum_exp_certified(xs_exp.data(), N);

  volatile double sink = 0.0;
  const double sum2_hwy_us =
      bench_us([&] { sink = rgsafemath_hwy_sum2(a.data(), M); }, 500);
  const double sum2_rust_us =
      bench_us([&] { sink = rgsafemath_sum2(a.data(), M); }, 500);
  const double dot2_hwy_us =
      bench_us([&] { sink = rgsafemath_hwy_dot2(a.data(), b.data(), M); }, 500);
  const double erfcx_hwy_us = bench_us(
      [&] { rgsafemath_hwy_erfcx_slice(xs_erfcx.data(), out_hwy.data(), 1024); },
      500);
  const double erfcx_rust_us = bench_us(
      [&] { rgsafemath_erfcx_slice(xs_erfcx.data(), out_rust.data(), 1024); },
      500);
  const double exp_hwy_us = bench_us(
      [&] { rgsafemath_hwy_exp_slice(xs_exp.data(), out_hwy.data(), 1024); },
      1000);
  const double phi1_hwy_us = bench_us(
      [&] { rgsafemath_hwy_phi1_slice(xs_phi.data(), out_hwy.data(), 1024); },
      2000);
  const double lse_hwy_us =
      bench_us([&] { sink = rgsafemath_hwy_log_sum_exp(xs_exp.data(), 1024); },
               1000);
  (void)sink;

  int64_t sum2_ulp = ulp_dist(s_hwy, s_rust);
  int64_t dot2_ulp = ulp_dist(d_hwy, d_rust);
  int64_t lse_ulp = ulp_dist(lse_hwy, lse_rust);
  for (size_t len = 0; len <= 67; ++len) {
    sum2_ulp = std::max(
        sum2_ulp, ulp_dist(rgsafemath_hwy_sum2(a.data(), len),
                           rgsafemath_sum2(a.data(), len)));
    dot2_ulp = std::max(
        dot2_ulp, ulp_dist(rgsafemath_hwy_dot2(a.data(), b.data(), len),
                           rgsafemath_dot2(a.data(), b.data(), len)));
    lse_ulp = std::max(
        lse_ulp, ulp_dist(rgsafemath_hwy_log_sum_exp(xs_exp.data(), len),
                          rgsafemath_log_sum_exp_certified(xs_exp.data(), len)));
  }
  const bool ok = (max_erfcx_ulp == 0) && (max_exp_ulp == 0) &&
                  (max_phi1_ulp == 0) && (max_phi2_ulp == 0) &&
                  (sum2_ulp == 0) && (dot2_ulp == 0) && (lse_ulp == 0);

  std::printf(
      "{\"highway_ok\": %s, \"target\": \"%s\", "
      "\"max_erfcx_ulp\": %lld, \"max_exp_ulp\": %lld, "
      "\"max_phi1_ulp\": %lld, \"max_phi2_ulp\": %lld, "
      "\"sum2_ulp\": %lld, \"dot2_ulp\": %lld, \"lse_ulp\": %lld, "
      "\"sum2_65536_hwy_us\": %.3f, \"sum2_65536_rust_us\": %.3f, "
      "\"dot2_65536_hwy_us\": %.3f, "
      "\"erfcx_1024_hwy_us\": %.3f, \"erfcx_1024_rust_us\": %.3f, "
      "\"exp_1024_hwy_us\": %.3f, \"phi1_1024_hwy_us\": %.3f, "
      "\"lse_1024_hwy_us\": %.3f}\n",
      ok ? "true" : "false", target,
      static_cast<long long>(max_erfcx_ulp),
      static_cast<long long>(max_exp_ulp),
      static_cast<long long>(max_phi1_ulp),
      static_cast<long long>(max_phi2_ulp),
      static_cast<long long>(sum2_ulp),
      static_cast<long long>(dot2_ulp),
      static_cast<long long>(lse_ulp),
      sum2_hwy_us, sum2_rust_us, dot2_hwy_us,
      erfcx_hwy_us, erfcx_rust_us,
      exp_hwy_us, phi1_hwy_us, lse_hwy_us);
  return ok ? 0 : 1;
}
