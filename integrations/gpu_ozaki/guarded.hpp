// SPDX-License-Identifier: MIT
// Encode nearest multiples of a rational with a small dyadic correction.
#pragma once
#include <cstdint>
#include <initializer_list>
#include <stdexcept>

namespace rgsm::guarded {
inline constexpr int scale = 1 << 14;

// Find k such that c*k/2^14 rounds exactly as c*d/m for every centered
// residue c. Precondition: m is odd, |2d| < m, or the term is exact.
// Break no ties. The open interval of valid slopes has length at least
// 2/(m*floor(m/2)), so one of the two adjacent grid points is inside.
inline std::int16_t encode(int d, int m) {
  if (m < 2 || m > 256 || d < -m / 2 || d > m / 2 || (m % 2 == 0 && d))
    throw std::invalid_argument("invalid byte correction");
  if (!d)
    return 0;
  int a = d < 0 ? -d : d;
  int low = (a * scale) / m;
  for (int k : {low, low + 1}) {
    bool fits = true;
    for (int c = 1; c <= m / 2; ++c) {
      int y = (a * c + m / 2) / m;
      int r = c * k - scale * y;
      if (r <= -scale / 2 || r >= scale / 2) {
        fits = false;
        break;
      }
    }
    if (fits)
      return static_cast<std::int16_t>(d < 0 ? -k : k);
  }
  throw std::logic_error("no short correction");
}

// Return the correction plus 64. A nonnegative numerator makes the
// shift portable in C++17, including for a negative residue.
#if defined(__CUDACC__) || defined(__HIPCC__)
__host__ __device__ __forceinline__
#else
inline
#endif
    unsigned biased(int c, int k) {
  return unsigned(64 * scale + scale / 2 + c * k) >> 14;
}
} // namespace rgsm::guarded
