// SPDX-License-Identifier: MIT
// Check padding, indexing, and mixed scales independently of panel timings.
#include "../integrations/gpu_ozaki/gram_certificate.hpp"
#include "rgsafemath_gram.h"

#include <cstdio>
#include <cstdlib>
#include <random>
#include <stdexcept>
#include <vector>

extern "C" int gpr_training_product_gemm_v1(void *, int, int, int64_t, int64_t,
                                            int64_t, double, const double *,
                                            int64_t, const double *, int64_t,
                                            double, double *, int64_t, char *,
                                            size_t);

namespace {
void require(bool ok, const char *msg) {
  if (!ok)
    throw std::runtime_error(msg);
}

void grids() {
  using rgsm::gram::u128;
  std::mt19937_64 random(372);
  // Split both numerators into quotient and remainder independently.
  for (int a = 14; a <= 40; ++a)
    for (int b = 14; b <= 40; ++b)
      for (int i = 0; i < 128; ++i) {
        const u128 x = (u128(random()) << 47) | (random() >> 17);
        const u128 y = (u128(random()) << 47) | (random() >> 17);
        const u128 p = u128(1) << (42 - a), q = u128(1) << (42 - b);
        const u128 rem = (x % p) * q + (y % q) * p;
        const u128 expected = x / p + y / q + (rem + p * q - 1) / (p * q);
        require(rgsm::gram::add_bound(x, a, y, b) == expected,
                "inexact outward sum");
      }
}

void call(void *handle, int m, int n, int k, int ta, int tb) {
  constexpr double pad = 0x1.749p24;
  const int lda = (ta ? k : m) + 1;
  const int ldb = (tb ? n : k) + 2;
  const int ldc = m + 3;
  std::vector<double> a(lda * (ta ? m : k), pad), b(ldb * (tb ? k : n), pad);
  std::vector<double> out(ldc * n, pad), expected(ldc * n, pad);
  for (int t = 0; t < k; ++t) {
    for (int i = 0; i < m; ++i)
      a[ta ? t + lda * i : i + lda * t] = ((3 * t + 11 * i) % 23) - 9;
    for (int j = 0; j < n; ++j)
      b[tb ? j + ldb * t : t + ldb * j] = ((7 * t + 5 * j) % 17) - 6;
  }
  for (int j = 0; j < n; ++j)
    for (int i = 0; i < m; ++i) {
      int64_t sum = 0;
      for (int t = 0; t < k; ++t)
        sum += static_cast<int64_t>(a[ta ? t + lda * i : i + lda * t]) *
               static_cast<int64_t>(b[tb ? j + ldb * t : t + ldb * j]);
      out[i + j * ldc] = 2 * (i - j);
      expected[i + j * ldc] = 2 * sum + i - j;
    }
  char error[256]{};
  require(gpr_training_product_gemm_v1(handle, ta, tb, m, n, k, 2, a.data(),
                                       lda, b.data(), ldb, 0.5, out.data(), ldc,
                                       error, sizeof(error)) == 0,
          error);
  require(out == expected, "rectangular update or padding");
}

void layouts(void *handle) {
  char error[256]{};
  uint64_t count = 77;
  double x = 1.0, y = 9.0;
  require(rgsafemath_gram_filter_v1(handle, 2, 2, &x, INT64_MAX, 1, &y, 2,
                                    &count, error, sizeof(error)) != 0,
          "input stride exceeds the addressable layout");
  require(rgsafemath_gram_filter_v1(handle, 2, 1, &x, 2, 1, &y, INT64_MAX,
                                    &count, error, sizeof(error)) != 0,
          "output stride exceeds the addressable layout");
  require(y == 9.0 && count == 77, "failed call wrote an output");
}
} // namespace

int main() {
  grids();
  require(setenv("RGSAFEMATH_MODULI", "16", 1) == 0, "moduli");
  char error[256]{};
  void *handle = gpr_training_product_create_v1(error, sizeof(error));
  require(handle, error);
  for (int ta : {0, 1})
    for (int tb : {0, 1}) {
      call(handle, 1, 1, 1, ta, tb);
      call(handle, 3, 5, 7, ta, tb);
      call(handle, 7, 2, 29, ta, tb);
      call(handle, 5, 3, 131069, ta, tb);
    }
  layouts(handle);
  gpr_training_product_destroy_v1(handle);
  std::puts("All 16 rectangular products and 93312 mixed norm sums agree.");
}
