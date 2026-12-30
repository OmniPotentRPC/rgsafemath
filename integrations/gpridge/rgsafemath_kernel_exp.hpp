// SPDX-License-Identifier: MIT
// Enclose exp(x) for one nonpositive binary64 kernel argument. The
// returned word is usable only when both endpoints round identically.
#pragma once

#include "../gpu_ozaki/q112_recovery.hpp"

#include <cmath>

namespace rgsm::covariance {
namespace kernel_detail {
using q112::u128;
using q112::u64;
using q112::unit;

inline u128 down(u128 a, u128 b) {
  return q112::floor_scaled(q112::multiply(a, b));
}

inline u128 up(u128 a, u128 b) {
  const auto p = q112::multiply(a, b);
  return q112::floor_scaled(p) + ((p.lo & (unit - 1)) != 0);
}

inline q112::Integer magnitude(u128 x) {
  return {{u64(x), u64(x >> 64), 0}, false};
}
} // namespace kernel_detail

// Requires binary64 arithmetic with gradual underflow. On failure out
// retains its input value. The function makes no call to the system exp.
inline bool enclosed_kernel_exp(double x, double &out) {
  using namespace kernel_detail;
  if (!std::isfinite(x) || x > 0)
    return false;
  if (x >= -0x1p-54) {
    // exp(x) >= 1 + x, at or above the midpoint below one.
    out = 1;
    return true;
  }
  if (x <= -747) {
    // log(2) < 0.694 and 1075 * 0.694 < 747.
    out = 0;
    return true;
  }

  // Reduce to z in (0, 1/2]. The input is dyadic, so multiplying
  // the reduced argument by 2^112 gives an integer exactly.
  double z = -x;
  int squares = 0;
  while (z > 0.5) {
    z *= 0.5;
    ++squares;
  }
  const u128 t = u128(std::ldexp(z, 112));
  u128 lo = unit, hi = unit;
  u128 a = unit, b = unit;
  // Alternate the bounds on z^k/k!. The odd partial sum at 31 is
  // below exp(-z) and the even partial sum at 32 is above it.
  for (unsigned k = 1; k <= 32; ++k) {
    a = down(a, t) / k;
    b = (up(b, t) + k - 1) / k;
    if (k % 2) {
      if (lo < b || hi < a)
        return false;
      lo -= b;
      hi -= a;
    } else {
      if (k < 32)
        lo += a;
      hi += b;
    }
  }

  if (lo < unit / 2 || hi > 2 * unit || lo > hi)
    return false;

  // The interval represents [lo, hi] * 2^(scale-112). Renormalize
  // each square so the lower mantissa is at least one half.
  // Each product is at most 2^226 and fits in the four limbs.
  int scale = 0;
  for (int j = 0; j < squares; ++j) {
    lo = down(lo, lo);
    hi = up(hi, hi);
    scale *= 2;
    if (lo < unit / 2) {
      lo *= 2;
      hi *= 2;
      --scale;
    }
    if (lo < unit / 2 || hi > 2 * unit || lo > hi)
      return false;
  }
  const auto lower = magnitude(lo);
  const auto upper = magnitude(hi);
  if (q112::rounded_bits(lower, scale - 112) !=
      q112::rounded_bits(upper, scale - 112))
    return false;
  out = q112::rounded(lower, scale - 112);
  return true;
}
} // namespace rgsm::covariance
