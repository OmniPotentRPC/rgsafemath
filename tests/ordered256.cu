// SPDX-License-Identifier: MIT
#include "../integrations/gpridge/rgsafemath_covariance.hpp"
#include "../integrations/gpu_ozaki/ordered256.cuh"
#include "panel_memory.cuh"
#include <limits>
#include <random>
#include <rgsafemath_exact.hpp>

namespace {
using namespace panel_test;
namespace p = rgsm::round24::panel256;
using Vec = std::vector<double>;

template <class E, class F> void reject(F f) {
  try {
    f();
  } catch (const E &) {
    return;
  }
  throw std::runtime_error("invalid input accepted");
}

bool same(double a, double b) { return !std::memcmp(&a, &b, sizeof a); }

// Use the host panel order and an integer accumulator on the unscaled
// binary64 words. Save the entire factor for a word-by-word comparison.
Vec reference(Vec &matrix, const Vec &rhs, int n, int ld, p::Operation rule) {
  namespace h = rgsm::covariance;
  for (int start = 0; start < n; start += 256) {
    const int rows = n - start;
    auto d = matrix.data() + start + start * ld;
    require(h::factor_panel_colmajor(d, ld, rows, std::min(rows, 256)),
            "host factor");
    for (int j = 256; j < rows; ++j) {
      for (int i = j; i < rows; ++i) {
        auto &z = d[i + j * ld];
        rgsafemath::ExactAccumulator<2> sum;
        if (rule == p::Operation::fused)
          sum.add(z);
        for (int k = 0; k < 256; ++k) {
          const double v = d[i + k * ld];
          sum.addProduct(rule == p::Operation::fused ? -v : v, d[j + k * ld]);
        }
        z = rule == p::Operation::fused ? sum.value() : z - sum.value();
      }
    }
  }
  Vec lower(n * n);
  for (int j = 0; j < n; ++j)
    std::copy_n(matrix.data() + j * ld, n, lower.data() + j * n);
  double logdet;
  return h::solve_cholesky(lower, n, rhs, logdet);
}

int verify(int n, cudaStream_t stream) {
  const int ld = n + 3;
  Memory<double> a(n * ld), b(n + 2);
  std::mt19937_64 random(4512 + n);
  auto draw = [&]() { return std::ldexp(double(int(random() % 2049) - 1024), -20); };
  Vec source(n * ld, std::numeric_limits<double>::quiet_NaN()), rhs(n);
  for (int j = 0; j < n; ++j) {
    rhs[j] = draw();
    for (int i = j; i < n; ++i)
      source[i + j * ld] = (i == j ? 2.0 : 0.0) + draw();
  }
  if (n > 1) {
    source[1] = std::numeric_limits<double>::denorm_min();
    rhs[0] = -0.0;
  }
  // The short final panel and the strict upper triangle include guards.
  int tested = 0;
  for (auto op : {p::Operation::subtract, p::Operation::fused}) {
    auto expected = source;
    const Vec x = reference(expected, rhs, n, ld, op);
    int queued = -1;
    for (auto reader : {p::Reader::compact, p::Reader::linear,
                        p::Reader::adaptive, p::Reader::fixed}) {
      p::OrderedCholesky plan(n, stream, reader);
      a.h = source;
      b.h.front() = -5.0;
      b.h.back() = 8.0;
      std::copy(rhs.begin(), rhs.end(), b.h.begin() + 1);
      a.put();
      b.put();
      check(cudaDeviceSynchronize());
      int count = plan.solve(n, a.p, ld, b.p + 1, op);
      if (queued == -1)
        queued = count;
      require(queued == count, "reader completion counts");
      a.get();
      b.get();
      require(b.h.front() == -5.0 && b.h.back() == 8.0, "rhs padding");
      for (int i = 0; i < n; ++i)
        require(same(x[i], b.h[i + 1]), "solution word");
      for (int i = 0; i < ld * n; ++i)
        require(same(expected[i], a.h[i]), "factor or matrix padding");
      ++tested;
    }
  }
  return tested;
}

void invalid() {
  using A = std::invalid_argument;
  using D = std::domain_error;
  constexpr auto op = p::Operation::fused;
  reject<A>([] { p::OrderedCholesky q(0); });
  reject<A>([] { p::OrderedCholesky q(9713); });
  reject<A>([] { p::OrderedCholesky q(4, nullptr, p::Reader(10)); });
  p::OrderedCholesky plan(257);
  Memory<double> a(257 * 257), b(257);
  reject<A>([&] { plan.solve(0, a.p, 1, b.p, op); });
  reject<A>([&] { plan.solve(258, a.p, 258, b.p, op); });
  reject<A>([&] { plan.solve(2, a.p, INT_MAX, b.p, op); });
  reject<A>([&] { plan.solve(2, a.p, 1, b.p, op); });
  reject<A>([&] { plan.solve(2, nullptr, 2, b.p, op); });
  reject<A>([&] { plan.solve(2, a.p, 2, nullptr, op); });
  reject<A>([&] { plan.solve(2, a.p, 2, a.p + 1, op); });
  reject<A>([&] { plan.solve(2, a.p + 1, 2, a.p, op); });
  reject<A>([&] { plan.solve(2, a.p, 2, b.p, p::Operation::product); });
  for (int i = 0; i < 257; ++i)
    a.h[i + 257 * i] = 1.0;
  auto attempt = [&] {
    a.put();
    b.put();
    return plan.solve(257, a.p, 257, b.p, op);
  };
  a.h.back() = -1;
  reject<D>(attempt);
  a.h.back() = 1;
  const double inf = std::numeric_limits<double>::infinity();
  for (int i : {0, 1, 256}) {
    a.h[i] = inf;
    reject<D>(attempt);
    a.h[i] = i == 0 ? 1.0 : 0.0;
  }
  b.h[1] = inf;
  reject<D>(attempt);
  b.h[1] = 1;
  attempt();
  b.get();
  require(b.h[1] == 1.0, "plan reuse");
}
} // namespace

int main() {
  try {
    invalid();
    cudaStream_t stream;
    check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    int tested = 0;
    for (int n : {1, 2, 13, 255, 256, 257, 261, 511, 512, 513})
      tested += verify(n, stream);
    check(cudaStreamDestroy(stream));
    std::printf("Checked %d factors, solutions and guard regions\n", tested);
    return 0;
  } catch (const std::exception &e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
  }
}
