// SPDX-License-Identifier: MIT
#include "../integrations/gpridge/rgsafemath_kernel_exp.hpp"

#include <cstdio>
#include <limits>
#include <stdexcept>

namespace {
using rgsm::covariance::enclosed_kernel_exp;

void verify(double x, double expected) {
  double y = -1;
  if (!enclosed_kernel_exp(x, y) || y != expected || std::signbit(y)) {
    std::fprintf(stderr, "exp(%a): got %a, expected %a\n", x, y, expected);
    throw std::runtime_error("kernel value");
  }
}
} // namespace

int main(int argc, char **argv) {
  using Limits = std::numeric_limits<double>;
  for (double x : {Limits::quiet_NaN(), Limits::infinity(), -Limits::infinity(),
                   Limits::denorm_min(), 1.0}) {
    double y = -1;
    if (enclosed_kernel_exp(x, y) || y != -1)
      throw std::runtime_error("invalid argument changed the output");
  }
  // Independent 1216-bit interval arithmetic brackets the exact value
  // between the same two rounding boundaries in each of these cases.
  const double examples[][2] = {
      {0.0, 1.0},
      {-0.0, 1.0},
      {-0.125, 0x1.c3d6a24ed8222p-1},
      {-0.5, 0x1.368b2fc6f960ap-1},
      {-1.0, 0x1.78b56362cef38p-2},
      {-2.0, 0x1.152aaa3bf81ccp-3},
      {-32.0, 0x1.c8464f7616468p-47},
      {-708.0, 0x1.7c8ab2288c9abp-1022},
      {-710.0, 0x0.33802fd28b3c3p-1022},
      {-744.0, 0x0.0000000000002p-1022},
      {-745.0, 0x0.0000000000001p-1022},
      {-746.0, 0.0},
      {-747.0, 0.0},
      {-0x1p-54, 1.0},
      {-0x1.0000000000001p-54, 0x1.fffffffffffffp-1},
      {-0x1.47cdd54c90f44p-5, 0x1.ebeaafc69cc25p-1},
  };
  for (auto &pair : examples)
    verify(pair[0], pair[1]);
  if (argc == 1)
    return 0;
  if (argc != 2)
    throw std::invalid_argument(
        "expected one file of hex input and output pairs");
  auto *f = std::fopen(argv[1], "r");
  if (!f)
    throw std::runtime_error("cannot open input");
  int n = 0;
  double x, expected;
  while (true) {
    const int fields = std::fscanf(f, "%la %la", &x, &expected);
    if (fields == EOF)
      break;
    if (fields != 2)
      throw std::runtime_error("incomplete pair");
    verify(x, expected);
    ++n;
  }
  if (!n || std::ferror(f) || std::fclose(f))
    throw std::runtime_error("empty input or failed read");
  std::printf("Checked %d kernel evaluations\n", n);
}
