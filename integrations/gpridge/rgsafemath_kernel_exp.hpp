// SPDX-License-Identifier: MIT
// Enclose exp(x) for one nonpositive binary64 kernel argument. The
// returned word is usable only when both endpoints round identically.
#pragma once

#include "../gpu_ozaki/q112_recovery.hpp"

#include <cmath>
#include <cstring>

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

// Work with the representation throughout. Integer classification also
// distinguishes the least positive subnormal from either signed zero.
inline bool enclosed_kernel_exp_bits(q112::u64 input, q112::u64 &out) {
  using namespace kernel_detail;
  constexpr u64 sign = u64{1} << 63;
  constexpr u64 leading = u64{1} << 52;
  constexpr u64 one = u64{1023} << 52;
  constexpr u64 cutoff = u64{969} << 52; // 2^-54
  constexpr u64 last = (u64{1032} << 52) | (u64{747 - 512} << 43);
  const u64 mag = input & ~sign;
  if (mag >= 2047 * leading || (mag && !(input & sign)))
    return false;
  if (mag <= cutoff) {
    // exp(x) >= 1 + x, at or above the midpoint below one.
    out = one;
    return true;
  }
  if (mag >= last) {
    // log(2) < 0.694 and 1075 * 0.694 < 747.
    out = 0;
    return true;
  }

  // For 2^-54 < -x < 747, write -x = (2^52+f) 2^(e-52).
  // One fewer halving suffices at an exact power of two.
  const int e = int(mag >> 52) - 1023;
  const u64 f = mag & (leading - 1);
  const int n = e + 1 + int(f != 0);
  const int squares = n > 0 ? n : 0;
  const u128 t = u128(leading + f) << (60 + e - squares);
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
  const u64 word = q112::rounded_bits(lower, scale - 112);
  if (word != q112::rounded_bits(upper, scale - 112))
    return false;
  out = word;
  return true;
}

// Leave the destination unchanged if the input is outside the
// nonpositive finite range or the two endpoints round differently.
inline bool enclosed_kernel_exp(double x, double &out) {
  q112::u64 input, result;
  static_assert(sizeof(input) == sizeof(x), "binary64 required");
  std::memcpy(&input, &x, sizeof input);
  if (!enclosed_kernel_exp_bits(input, result))
    return false;
  std::memcpy(&out, &result, sizeof result);
  return true;
}
} // namespace rgsm::covariance
