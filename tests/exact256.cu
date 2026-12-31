// SPDX-License-Identifier: MIT
#include "../integrations/gpu_ozaki/exact256.cuh"
#include "panel_memory.cuh"
#include <cmath>
#include <limits>
#include <random>

namespace p = rgsm::round24::panel256;
using rgsm::round24::u64;
namespace {
using namespace panel_test;
__global__ void pairs(int n, int ld, const double *a, u64 *result) {
  __shared__ p::detail::ExactScratch scratch;
  for (int i = blockIdx.x; i < n; i += gridDim.x) {
    const auto word = p::detail::exact_pair(a, ld, 2 * i, 2 * i + 1, scratch);
    if (!threadIdx.x)
      result[i] = word;
  }
}

u64 bits(double value) {
  u64 b;
  std::memcpy(&b, &value, sizeof b);
  return b;
}
double from(u64 b) {
  double value;
  std::memcpy(&value, &b, sizeof value);
  return value;
}

void exercise() {
  constexpr int edges = 2046 * 2 * 2 * 3, n = edges + 8192, ld = 2 * n + 7;
  const double big = std::numeric_limits<double>::max();
  const double tiny = std::numeric_limits<double>::denorm_min();
  Memory<double> a(256 * ld);
  Memory<u64> b(n);
  std::vector<u64> ref(n);
  std::mt19937_64 gen(56233011);
  auto finite = [&] {
    u64 x = gen();
    if (((x >> 52) & 2047) == 2047)
      x ^= u64{1} << 52;
    return from(x);
  };
  int zero = 0, minus_zero = 0, subnormal = 0, infinity = 0, normal = 0;
  for (int i = 0; i < n; ++i) {
    auto put = [&](int k, double x, double y) {
      a.h[2 * i + k * ld] = x;
      a.h[2 * i + 1 + k * ld] = y;
    };
    if (i < edges) {
      // Sweep normal binades and step one least product to either
      // side of an exact midpoint. The overflow tie is included.
      const int exponent = (i % 2046) - 1022;
      const bool odd = (i / 2046) & 1;
      const int offset = (i / 4092) & 1;
      const double sign = offset ? -1 : 1;
      put(0, big, big);
      put(1, big, -big);
      put(2, sign * std::ldexp(odd ? 0x1.fffffffffffffp0 : 1., exponent), 1);
      put(3, sign * std::ldexp(1., exponent), 0x1p-53);
      put(4, tiny, double(i / 8184 - 1) * tiny);
    } else if (i < edges + 4096) {
      // Half a subnormal step plus a low bit, and supernormal
      // products which cancel exactly before the last rounding.
      for (int k = 0; k < 252; k += 2) {
        const double x = finite(), y = finite();
        put(k, x, y);
        put(k + 1, -x, y);
      }
      put(252, (i & 1) ? -tiny : tiny, double((i / 2) % 16) + 0.5);
      put(253, double((i / 32) % 3 - 1) * tiny, tiny);
    } else if (i < edges + 6144) {
      for (int k = 0; k < 256; ++k)
        put(k, finite(), finite());
    } else {
      for (int k = 0; k < 256; ++k)
        put(k, big, (k < i % 257) ? -big : big);
    }
    rgsafemath::ExactAccumulator<2> dot;
    for (int k = 0; k < 256; ++k)
      dot.addProduct(a.h[2 * i + k * ld], a.h[2 * i + 1 + k * ld]);
    const double target = dot.value();
    ref[i] = bits(target);
    if (target == 0)
      std::signbit(target) ? ++minus_zero : ++zero;
    else if (std::isinf(target))
      ++infinity;
    else if (std::isnormal(target))
      ++normal;
    else if (std::isfinite(target))
      ++subnormal;
    else
      throw std::runtime_error("nonfinite reference");
  }
  require(zero && minus_zero && subnormal && infinity && normal, "coverage");
  a.put();
  pairs<<<73, 256>>>(n, ld, a.p, b.p);
  check(cudaGetLastError());
  b.get();
  for (int i = 0; i < n; ++i) {
    if (ref[i] != b.h[i]) {
      std::fprintf(stderr, "case %d target %a result %a\n", i, from(ref[i]),
                   from(b.h[i]));
      throw std::runtime_error("device exact dot");
    }
  }
  std::printf(
      "%d exact pairs, +0 %d, -0 %d, subnormal %d, normal %d, infinite %d\n", n,
      zero, minus_zero, subnormal, normal, infinity);
}
} // namespace
int main() {
  try {
    exercise();
  } catch (const std::exception &e) {
    std::fprintf(stderr, "%s\n", e.what());
    return EXIT_FAILURE;
  }
}
