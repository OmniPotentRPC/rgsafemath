// SPDX-License-Identifier: MIT
// Compare long training products with a dyadic reference. The factors
// produce many centered byte residues of magnitude 125 modulo 251.
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <vector>

extern "C" {
void *gpr_training_product_create_v1(char *, size_t);
void gpr_training_product_destroy_v1(void *);
int gpr_training_product_gemm_v1(void *, int, int, int64_t, int64_t, int64_t,
                                 double, const double *, int64_t,
                                 const double *, int64_t, double, double *,
                                 int64_t, char *, size_t);
}

namespace {
int check_length(void *handle, int k, int ta, int tb) {
  constexpr int m = 4, n = 4;
  // The long cases choose shifts 20 and 19 at eight moduli. The short
  // case has more precision available and preserves the same dyadics.
  const int exponent = k < 262144 ? 20 : 19;
  int z = (1 << exponent) + 128;
  while (z % 251 != 125)
    z += 256;
  const int lda = ta ? k : m;
  const int ldb = tb ? n : k;
  std::vector<double> a(static_cast<size_t>(k) * m),
      b(static_cast<size_t>(k) * n), c(m * n);
  std::uint64_t exact = 0;
  for (int t = 0; t < k; ++t) {
    // Distinguish the first and last positions. Repeating the same slice
    // cannot accidentally reproduce the reference on all lengths.
    int x = z + (t == k - 1 && k != 131072 ? 1 : 0);
    int y = z - (t == 0 && k != 131072 ? 3 : 0);
    exact += std::uint64_t(x) * y;
    for (int i = 0; i < m; ++i) {
      double av = std::ldexp((i % 2 ? -x : x), -exponent);
      a[ta ? static_cast<size_t>(t) + static_cast<size_t>(k) * i
           : static_cast<size_t>(i) + static_cast<size_t>(m) * t] = av;
    }
    for (int j = 0; j < n; ++j) {
      double bv = std::ldexp((j < 2 ? y : -y), -exponent);
      b[tb ? static_cast<size_t>(j) + static_cast<size_t>(n) * t
           : static_cast<size_t>(t) + static_cast<size_t>(k) * j] = bv;
    }
  }
  char error[512]{};
  if (gpr_training_product_gemm_v1(handle, ta, tb, m, n, k, 1, a.data(), lda,
                                   b.data(), ldb, 0, c.data(), m, error,
                                   sizeof error))
    throw std::runtime_error(error);
  int failures = 0;
  const double value = std::ldexp(double(exact), -2 * exponent);
  for (int j = 0; j < n; ++j)
    for (int i = 0; i < m; ++i) {
      const double expected = ((i % 2 != 0) != (j >= 2)) ? -value : value;
      if (c[i + m * j] != expected) {
        if (failures++ == 0)
          std::fprintf(stderr, "k=%d ta=%d tb=%d got %a expected %a\n", k, ta,
                       tb, c[i + m * j], expected);
      }
    }
  std::printf("{\"k\":%d,\"ta\":%d,\"tb\":%d,\"entries\":%d,\"mismatches\":%d}\n",
              k, ta, tb, m * n, failures);
  return failures;
}
} // namespace

int main() {
  if (setenv("RGSAFEMATH_CS_L2", "1", 1) || setenv("RGSAFEMATH_MODULI", "8", 1))
    return 2;
  char error[512]{};
  void *handle = gpr_training_product_create_v1(error, sizeof error);
  if (!handle)
    throw std::runtime_error(error);
  int failures = 0;
  for (int k : {3, 131068, 131069, 131072, 131073, 147456, 294912})
    failures += check_length(handle, k, 1, 0);
  failures += check_length(handle, 131069, 0, 1);
  gpr_training_product_destroy_v1(handle);
  return failures ? 1 : 0;
}
