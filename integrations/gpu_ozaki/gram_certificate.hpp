// SPDX-License-Identifier: MIT
// Outward integer bounds for a Gram product computed on a dyadic grid.
#pragma once
#include "../../include/rgsafemath_gram.h"
#include "q112_recovery.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>

#if defined(__CUDACC__) || defined(__HIPCC__)
#define RGSM_GRAM_INLINE __host__ __device__ __forceinline__
#else
#define RGSM_GRAM_INLINE inline
#endif

namespace rgsm::gram {
using q112::u128;
using q112::u64;

// The large norms use a common row unit 2^grid. The small ones use 2^-42.
// A row has at most 131068 entries, each scaled magnitude below 2^92.
// The integer sums of squares need at most 122 bits.
struct Row {
  u64 a, error, tail, error_tail, error_head;
  int power, grid;
  bool valid;
};

inline u64 root_up(u128 s) {
  if (s == 0)
    return 0;
  u64 lo = 0, hi = u64{1} << 63;
  while (lo + 1 < hi) {
    const u64 mid = (lo + hi) / 2;
    if (u128(mid) * mid < s)
      lo = mid;
    else
      hi = mid;
  }
  return hi;
}

inline u128 square_up(double v, int shift) {
  const u64 u = u64(std::ceil(std::ldexp(std::abs(v), shift)));
  return u128(u) * u;
}

inline int8_t byte(double v) {
  return int8_t(std::max(-128.0, std::min(127.0, std::nearbyint(v))));
}

namespace detail {
struct Scaled {
  double value;
  bool tiny, valid;
};

// Return the exact scaled word, or reject a shift that discards a bit.
// A nonzero magnitude below 2^-42 contributes one unit to the outward
// error grid and zero to each integer plane. Keep that case separate
// so a subnormal operand is never consumed by floating-point arithmetic.
inline Scaled scaled(const double &x, int shift) {
  constexpr u64 sign = u64{1} << 63, leading = u64{1} << 52;
  u64 word;
  static_assert(sizeof(word) == sizeof(x), "binary64 required");
  std::memcpy(&word, &x, sizeof word);
  int e = int((word & ~sign) >> 52);
  if (e == 2047)
    return {};
  u64 significand = word & (leading - 1);
  if (e) {
    significand += leading;
  } else {
    if (!significand)
      return {0., false, true};
    e = 1;
    while (significand < leading) {
      significand <<= 1;
      --e;
    }
  }
  e += shift;
  if (e >= 1023 + 92)
    return {};
  if (e <= 0) {
    const int drop = 1 - e;
    if (drop > 52 || (significand & ((u64{1} << drop) - 1)))
      return {};
  }
  if (e < 1023 - 42)
    return {0., true, true};
  word = (word & sign) | (u64(e) << 52) | (significand - leading);
  double y;
  std::memcpy(&y, &word, sizeof y);
  return {y, false, true};
}
} // namespace detail

// In scaled units X = A + E, with A the nearest integer. U approximates
// 256 E, V approximates 2^-power A. The subtractions are exact by Sterbenz
// or involve a zero. Reject rows for which scaling loses information.
inline Row prepare(const double *x, std::int64_t stride, int n, int shift,
                   const q112::Plan &plan, int8_t *u, int8_t *v) {
  if (n < 1 || n > RGSAFEMATH_GRAM_MAX_K || shift < -2048 || shift > 2048)
    return {};
  double peak = 0;
  for (int j = 0; j < n; ++j) {
    const auto scaled = detail::scaled(x[j * stride], shift);
    if (!scaled.valid)
      return {};
    peak = std::max(peak, std::abs(std::nearbyint(scaled.value)));
  }
  int e = 0;
  std::frexp(peak, &e);
  const int power = std::max(8, e - 7);
  // Each large coordinate rounds up to at most 2^52 before squaring. The
  // upper limit e <= 92 leaves at least two fractional bits in a cross term.
  const int grid = std::max(14, e - 52);
  u128 aa = 0, ee = 0, at = 0, et = 0, eh = 0;
  for (int j = 0; j < n; ++j) {
    const auto scaled = detail::scaled(x[j * stride], shift);
    if (scaled.tiny) {
      ++ee;
      if (u && v) {
        u[j] = v[j] = 0;
        ++et;
      }
      continue;
    }
    const double y = scaled.value;
    const double a = std::nearbyint(y);
    const double r = y - a;
    aa += square_up(a, -grid);
    ee += square_up(r, 42);
    if (u && v) {
      u[j] = byte(r * 256);
      v[j] = byte(std::ldexp(a, -power));
      const double rh = std::ldexp(double(u[j]), -8);
      const double ah = std::ldexp(double(v[j]), power);
      eh += square_up(rh, 42);
      et += square_up(r - rh, 42);
      at += square_up(a - ah, -grid);
    }
  }
  const u64 a = root_up(aa);
  const u128 norm = u128(a) << grid;
  const auto sq = q112::multiply(norm, norm);
  // Requiring each squared norm below P/2 suffices for a Gram product.
  const bool valid =
      sq.hi < plan.half.hi || (sq.hi == plan.half.hi && sq.lo < plan.half.lo);
  return {a,           root_up(ee), root_up(at), root_up(et),
          root_up(eh), power,       grid,        valid};
}

RGSM_GRAM_INLINE u128 ceil_shift(u128 x, int d) {
  return (x >> d) + ((x & ((u128(1) << d) - 1)) != 0);
}

// Compute ceil((u * 2^a + v * 2^b) / 2^42) without a wide left shift.
// The inner ceiling leaves the outer one unchanged since v is integral.
RGSM_GRAM_INLINE u128 add_bound(u128 u, int a, u128 v, int b) {
  if (a > b)
    return ceil_shift(u + ceil_shift(v, a - b), 42 - a);
  return ceil_shift(ceil_shift(u, b - a) + v, 42 - b);
}

// Shift a signed integer by an additive offset without rounding. Every
// possible endpoint has magnitude below 2^192.
RGSM_GRAM_INLINE q112::Integer offset(q112::Integer z, __int128 by) {
  q112::Wide t{u128(z.word[1]) << 64 | z.word[0], z.word[2]};
  if (z.negative)
    t = q112::subtract({0, 0}, t);
  t = by < 0 ? q112::subtract(t, {u128(-by), 0}) : q112::add(t, u128(by));
  const bool negative = (t.hi >> 127) != 0;
  if (negative)
    t = q112::subtract({0, 0}, t);
  return {{u64(t.lo), u64(t.lo >> 64), u64(t.hi)}, negative};
}

RGSM_GRAM_INLINE bool enclosure(q112::Integer z, int shift, __int128 center,
                                u128 radius, double &word) {
  const auto lo = offset(z, center - __int128(radius));
  const auto hi = offset(z, center + __int128(radius));
  if (q112::rounded_bits(lo, shift) != q112::rounded_bits(hi, shift))
    return false;
  word = q112::rounded(lo, shift);
  return true;
}

// T = U V^T. A single extra byte matrix product supplies both cross terms
// since the other product is its transpose. Test the old enclosure first.
RGSM_GRAM_INLINE bool decide(const Row &x, const Row &y, q112::Integer z,
                             int shift, bool correct, int32_t xy, int32_t yx,
                             double &word) {
  if (!x.valid || !y.valid)
    return false;
  const auto low = ceil_shift(u128(x.error) * y.error, 84);
  const auto cross =
      add_bound(u128(x.a) * y.error, x.grid, u128(y.a) * x.error, y.grid);
  if (enclosure(z, shift, 0, low + cross, word))
    return true;
  if (!correct)
    return false;
  const auto rest =
      add_bound(u128(y.error_tail) * x.a + u128(y.error_head) * x.tail, x.grid,
                u128(x.error_tail) * y.a + u128(x.error_head) * y.tail, y.grid);
  const __int128 correction = __int128(xy) * (__int128(1) << (y.power - 8)) +
                              __int128(yx) * (__int128(1) << (x.power - 8));
  return enclosure(z, shift, correction, low + rest, word);
}
} // namespace rgsm::gram

#undef RGSM_GRAM_INLINE
