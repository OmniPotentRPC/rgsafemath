// SPDX-License-Identifier: MIT
// Exercise the column-major training product through its external C interface.
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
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
constexpr int m = 8, n = 12, k = 16;
constexpr double rate = 1e-16;
constexpr double near_one = 0x1.0000000000001p0;
constexpr double pad = -0x1.2abp13;

// Each dot on the diagonal of the four blocks has exactly three terms.
// The last block loses the rate at assembly, before the call.
constexpr double left[4][3] = {
    {1, 1, 0x1p-59}, {1, 1, 0x1p-52}, {1, 0x1p-26, 0x1p-52}, {1, 1, 0}};
constexpr double right[4][3] = {{1, -1, 0x1p-59},
                                {1, -1, 0x1p52 * rate},
                                {1, 0x1p-27, 0x1p-53},
                                {1 + rate, -1, 0}};
constexpr double result[] = {0x1p-118, rate, near_one, 0};

double entry(int i, int j) {
  if (i % 4 != j % 4 || i % 4 == 3)
    return 0;
  double z = result[i % 4];
  return std::ldexp(i >= 4 ? -z : z, (i >= 4 ? -900 : 0) - (j >= 8 ? 56 : 0));
}

int run(void *handle, int ta, int tb, bool update) {
  const int lda = (ta ? k : m) + 3, ldb = (tb ? n : k) + 2, ldc = m + 5;
  std::vector<double> a(lda * (ta ? m : k), pad), b(ldb * (tb ? k : n), pad);
  std::vector<double> c(ldc * n, pad), expected(ldc * n, pad);
  for (int i = 0; i < m; ++i)
    for (int l = 0; l < k; ++l) {
      int t = l - 4 * (i % 4);
      double v = t >= 0 && t < 3 ? left[i % 4][t] : 0;
      a[ta ? l + lda * i : i + lda * l] = i >= 4 ? -std::ldexp(v, -900) : v;
    }
  for (int j = 0; j < n; ++j) {
    for (int l = 0; l < k; ++l) {
      int t = l - 4 * (j % 4);
      double v = t >= 0 && t < 3 ? right[j % 4][t] : 0;
      b[tb ? j + ldb * l : l + ldb * j] = j >= 8 ? std::ldexp(v, -56) : v;
    }
    for (int i = 0; i < m; ++i) {
      const double v = entry(i, j);
      const int at = i + j * ldc;
      c[at] = update ? 2 * v : std::numeric_limits<double>::quiet_NaN();
      expected[at] = update && v != 0 ? -v : v;
    }
  }

  char error[512]{};
  if (gpr_training_product_gemm_v1(
          handle, ta, tb, m, n, k, update ? -2.0 : 1.0, a.data(), lda, b.data(),
          ldb, update ? 0.5 : 0.0, c.data(), ldc, error, sizeof error))
    throw std::runtime_error(error);

  int mismatches = 0;
  for (size_t i = 0; i < c.size(); ++i)
    if (std::memcmp(&c[i], &expected[i], sizeof(double))) {
      if (mismatches++ == 0)
        std::fprintf(stderr, "trans=%d%d update=%d row=%zu col=%zu: %a != %a\n",
                     ta, tb, int(update), i % ldc, i / ldc, c[i], expected[i]);
    }
  return mismatches;
}
} // namespace

int main() {
  int failures = 0;
  if (setenv("RGSAFEMATH_CS_L2", "1", 1))
    return 2;
  for (const char *s : {"16", "20", "24"}) {
    if (setenv("RGSAFEMATH_MODULI", s, 1))
      return 2;
    char error[512]{};
    void *handle = gpr_training_product_create_v1(error, sizeof error);
    if (!handle)
      throw std::runtime_error(error);
    int mismatches = 0;
    for (int ta : {0, 1})
      for (int tb : {0, 1})
        for (bool update : {false, true})
          mismatches += run(handle, ta, tb, update);
    gpr_training_product_destroy_v1(handle);
    std::printf("{\"s\":%s,\"calls\":8,\"entries\":%d,\"padding\":%d,"
                "\"mismatches\":%d}\n",
                s, 8 * m * n, 8 * 5 * n, mismatches);
    failures += mismatches;
  }
  return failures ? 1 : 0;
}
