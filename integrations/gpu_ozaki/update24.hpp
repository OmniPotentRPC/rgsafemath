// SPDX-License-Identifier: MIT
// One final rounding of a finite binary64 entry minus a scaled dot.
// Work with encodings throughout to retain sticky bits on underflow.
#pragma once
#include "round24.hpp"

#if defined(__CUDACC__) || defined(__HIPCC__)
#define RGSM_UPDATE_INLINE __host__ __device__ __forceinline__
#else
#define RGSM_UPDATE_INLINE inline
#endif

namespace rgsm::round24 {
namespace update_detail {
using q112::Wide;

RGSM_UPDATE_INLINE int top(u64 digit) {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
  return 63 - __clzll(digit);
#else
  return 63 - __builtin_clzll(digit);
#endif
}

RGSM_UPDATE_INLINE int leading(const q112::Integer &z) {
  return z.word[2]   ? 128 + top(z.word[2])
         : z.word[1] ? 64 + top(z.word[1])
         : z.word[0] ? top(z.word[0])
                     : -1;
}

// Return a times 2^d in a common 192-bit field. Jam any lost tail
// into the bottom bit. The leading bit after alignment is at most 190.
RGSM_UPDATE_INLINE Wide align(Wide a, int d) {
  if (d == 0)
    return a;
  if (d >= 128)
    return {0, a.lo << (d - 128)};
  if (d > 0)
    return {a.lo << d, (a.hi << d) | (a.lo >> (128 - d))};
  if (d <= -192)
    return {u128((a.lo | a.hi) != 0), 0};
  if (d <= -128) {
    const int b = -d - 128;
    const auto lost = a.lo | (a.hi & ((u128{1} << b) - 1));
    return {(a.hi >> b) | u128(lost != 0), 0};
  }
  const int b = -d;
  return {(a.lo >> b) | (a.hi << (128 - b)) | u128((a.lo << (128 - b)) != 0),
          a.hi >> b};
}

RGSM_UPDATE_INLINE Wide negative(Wide a) { return q112::subtract({0, 0}, a); }

RGSM_UPDATE_INLINE q112::Integer offset(const q112::Integer &z, u128 radius,
                                        bool farther) {
  const auto a = detail::magnitude(z);
  if (farther)
    return detail::from_wide(q112::add(a, radius), z.negative);
  if (!a.hi && a.lo < radius)
    return detail::from_wide({radius - a.lo, 0}, !z.negative);
  return detail::from_wide(q112::subtract(a, {radius, 0}), z.negative);
}
} // namespace update_detail

// Return RN(C - Z * 2^shift). C is the encoding of a finite binary64
// number. The magnitude of Z is below 2^183. Exact zero maps to +0.
RGSM_UPDATE_INLINE u64 rounded_update_bits(u64 c, const q112::Integer &z,
                                           int shift) {
  using namespace update_detail;
  const int exponent = int((c >> 52) & 2047);
  const u64 m = (c & ((u64{1} << 52) - 1)) | (u64(exponent != 0) << 52);
  const int bit = leading(z);
  if (bit < 0)
    return m ? c : 0;
  if (!m || shift > 4096)
    return q112::rounded_bits(z, shift) ^ (u64{1} << 63);
  if (shift < -4096)
    return c;
  const int power = (exponent ? exponent : 1) - 1075;
  const int high = power + top(m);
  const int origin = (high > bit + shift ? high : bit + shift) - 190;
  const auto a = align({m, 0}, power - origin);
  const auto b = align(detail::magnitude(z), shift - origin);
  // The larger operand is exact and divisible by 256. If the other
  // operand needs jamming it has magnitude below 2^183. The result is
  // then far from cancellation, odd and less than one integer unit
  // from the exact value. It stays on the same side of every midpoint.
  const auto diff =
      q112::subtract((c >> 63) ? negative(a) : a, z.negative ? negative(b) : b);
  const bool sign = (diff.hi >> 127) != 0;
  return q112::rounded_bits(
      detail::from_wide(sign ? negative(diff) : diff, sign), origin);
}

// Enclose a dot whose scaled value is within radius of Z. Compare the
// translated endpoints before doing any binary64 rounding. The result
// word is defined only on success. Require |Z|+radius < 2^183.
RGSM_UPDATE_INLINE bool certify_update(u64 c, const q112::Integer &z, int shift,
                                       u128 radius, u64 &word) {
  using update_detail::offset;
  word = rounded_update_bits(c, offset(z, radius, false), shift);
  return !radius ||
         word == rounded_update_bits(c, offset(z, radius, true), shift);
}

namespace update_detail {
template <class View>
RGSM_UPDATE_INLINE bool evaluate(const View &p, const int *c, int shift,
                                 u128 radius, u64 addend, u64 &word,
                                 q112::Integer &unresolved, unsigned *lookups) {
  if (lookups)
    *lookups = 24;
  u64 u[3]{};
  u[2] = detail::fraction<0>(p, c, std::make_index_sequence<24>{});
  u64 z;
  bool minus;
  if (radius <= (u128{1} << 116) / 20 &&
      detail::first_center<116>(p.product, u[2], z, minus)) {
    word = rounded_update_bits(addend, {{z - 10, 0, 0}, minus}, shift + 116);
    if (word ==
        rounded_update_bits(addend, {{z + 10, 0, 0}, minus}, shift + 116))
      return true;
  }
  if (lookups)
    *lookups = 40;
  u[1] = detail::fraction<1>(p, c, std::make_index_sequence<16>{});
  q112::Integer lo, hi;
  if (detail::second_bounds(p, u[2], u[1], lo, hi)) {
    word = rounded_update_bits(addend, update_detail::offset(lo, radius, false),
                               shift);
    if (word == rounded_update_bits(
                    addend, update_detail::offset(hi, radius, true), shift))
      return true;
  }
  if (lookups)
    *lookups = 48;
  u[0] = detail::fraction<2>(p, c, std::make_index_sequence<8>{});
  unresolved = prefix64::combine(p, [&](const auto &s) { return u[s.slot]; });
  return certify_update(addend, unresolved, shift, radius, word);
}
} // namespace update_detail

// Read the same three table sums in reverse, testing the translated
// endpoints before each additional read. If an interval does not
// determine the word, return the exact scaled integer in unresolved.
// When supplied, lookups receives 24, 40 or 48 on every exit.
// Read word only on success.
// Require a finite addend and -2324 <= shift <= 1888 for scaled rows.
RGSM_UPDATE_INLINE bool
certify_reduced_update(const range24::TableView &p, const int *c, int shift,
                       u128 radius, u64 addend, u64 &word,
                       q112::Integer &unresolved, unsigned *lookups = nullptr) {
  return update_detail::evaluate(p, c, shift, radius, addend, word, unresolved,
                                 lookups);
}
} // namespace rgsm::round24
#undef RGSM_UPDATE_INLINE
