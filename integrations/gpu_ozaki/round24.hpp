// SPDX-License-Identifier: MIT
// Read the 24-channel tables from the largest product down. An early
// result is a binary64 encoding, never an approximation to the integer.
#pragma once

#include "lookup24.hpp"
#include "range24.hpp"

#if defined(__CUDACC__) || defined(__HIPCC__)
#define RGSM_ROUND_INLINE __host__ __device__ __forceinline__
#else
#define RGSM_ROUND_INLINE inline
#endif

namespace rgsm::round24 {
using q112::u128;
using q112::u64;
using FullView =
    lookup64::View24<lookup64::Order::Reordered, lookup64::Storage::ByResidue>;

struct Result {
  u64 bits;
  unsigned lookups;
};

struct Certificate {
  Result value;
  bool certain;
};

// For k <= 131071 and both scaled input norms below 2^89, nearest
// integer rounding changes a dot product by at most
// 2^89 * sqrt(k) + k/4 < 2^98 before the binary rescaling.
inline constexpr u128 scaled_radius = u128{1} << 98;

namespace detail {
constexpr u64 half = u64{1} << 63;

// The last table in a row supplies the largest product. Depth is the
// distance from that table, independent of the number of stages.
template <int Depth, int I>
RGSM_ROUND_INLINE u64 term(const range24::TableView &p, const int *c) {
  constexpr int width = 3 - I / 8;
  static_assert(Depth < width);
  int v = c[range24::detail::source(I)];
  if constexpr (I == 0)
    v = int((unsigned(v) + 16) & 31) - 16;
  return p.entries[p.offset[I] + v * width + width - 1 - Depth];
}

template <int Depth, int I>
RGSM_ROUND_INLINE u64 term(const FullView &p, const int *c) {
  constexpr int width =
      4 - lookup64::detail::first_stage<I, lookup64::Order::Reordered>;
  static_assert(Depth < width);
  const int v = c[lookup64::detail::channel<I, lookup64::Order::Reordered>];
  return p.entries[p.offset[I][0] + v * width + width - 1 - Depth];
}

template <int Depth, class View, std::size_t... I>
RGSM_ROUND_INLINE u64 fraction(const View &p, const int *c,
                               std::index_sequence<I...>) {
  return (term<Depth, int(I)>(p, c) + ...);
}

// The two positive endpoints usually have the same normal exponent.
// In that binade both use the same shift. Adding half a unit minus
// one plus the retained parity rounds ties to even. The sum is below
// 2^64 since z < 2^63 and at most ten low bits are discarded.
RGSM_ROUND_INLINE bool first_word(u64 z, bool negative, int power, u64 &bits) {
  const u64 lo = z - 10, hi = z + 10;
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
  const int top = 63 - __clzll(hi);
#else
  const int top = 63 - __builtin_clzll(hi);
#endif
  const int exponent = power + top;
  if ((lo >> top) && exponent >= -1022 && exponent <= 1023) {
    if (top < 57)
      return false; // A 20-unit interval is wider than an entire cell.
    const int d = top - 52;
    const u64 bias = (u64{1} << (d - 1)) - 1;
    const u64 a = (lo + bias + ((lo >> d) & 1)) >> d;
    const u64 b = (hi + bias + ((hi >> d) & 1)) >> d;
    bits = (u64(negative) << 63) | ((u64(exponent + 1022) << 52) + a);
    return a == b;
  }
  bits = q112::rounded_bits({{lo, 0, 0}, negative}, power);
  return bits == q112::rounded_bits({{hi, 0, 0}, negative}, power);
}

// H is the largest product, L = 2^64 and theta = 2^Grid. A centered
// numerator differs from L*Z/H by less than 23/2, away from the cut.
// Compress H/theta to the nearest word and retain the rounded high
// product. The errors in units of theta are < (23/2)*0.8 + 1/4 + 1/2.
template <int Grid>
RGSM_ROUND_INLINE bool first_center(q112::Wide h, u64 u, u64 &z,
                                    bool &negative) {
  negative = u > half;
  const u64 a = negative ? -u : u;
  if (a <= 11 || a >= half - 11 || h.hi >= (u128{4} << (Grid - 64)) / 5)
    return false;
  const u64 scale = u64((h.hi << (128 - Grid)) | (h.lo >> Grid)) +
                    (u64(h.lo >> (Grid - 1)) & 1);
  z = u64((u128(a) * scale + half) >> 64);
  return z > 10;
}

template <int Grid>
RGSM_ROUND_INLINE bool first(q112::Wide h, u64 u, int shift, u64 &bits) {
  u64 z;
  bool negative;
  if (!first_center<Grid>(h, u, z, negative))
    return false;
  // Saturation here only affects exponents that already imply infinity.
  const int power = shift > 2048 ? 2048 : shift + Grid;
  return first_word(z, negative, power, bits);
}

// Floor of d*w/L. Both true endpoints are nonnegative. Since the target
// magnitude is integral, flooring the upper endpoint is safe as well.
RGSM_ROUND_INLINE q112::Integer endpoint(u128 d, u128 w, bool negative) {
  const auto v = q112::multiply(d, w);
  return {{u64(v.lo >> 64), u64(v.hi), u64(v.hi >> 64)}, negative};
}

// Enclose a second error measured in the same units as the integer.
// A zero crossing cannot give one word on both sides, even under
// underflow. At zero itself rounded_bits returns positive zero.
RGSM_ROUND_INLINE q112::Wide magnitude(const q112::Integer &x) {
  return {u128(x.word[0]) | (u128(x.word[1]) << 64), x.word[2]};
}

RGSM_ROUND_INLINE q112::Integer from_wide(q112::Wide x, bool negative) {
  return {{u64(x.lo), u64(x.lo >> 64), u64(x.hi)}, negative};
}

RGSM_ROUND_INLINE bool enclosed(q112::Integer lo, q112::Integer hi, u128 radius,
                                int shift, u64 &bits) {
  if (radius) {
    const auto a = magnitude(lo);
    if (!a.hi && a.lo < radius)
      return false;
    const auto b = magnitude(hi);
    lo = from_wide(q112::subtract(a, {radius, 0}), lo.negative);
    hi = from_wide(q112::add(b, radius), hi.negative);
  }
  bits = q112::rounded_bits(lo, shift);
  return bits == q112::rounded_bits(hi, shift);
}

template <class View>
RGSM_ROUND_INLINE bool second_bounds(const View &p, u64 u, u64 v,
                                     q112::Integer &lo, q112::Integer &hi) {
  // Snap R*u to the nearest number congruent to v modulo L. The
  // certified last digit makes this lift unique modulo R*L. Adding
  // half before the correction keeps even a negative digit unsigned.
  const u64 ratio = p.stage[View::size - 1].ratio;
  const u128 period = u128(ratio) << 64;
  const u128 a = u128(ratio) * u;
  u128 w = a + u64(v - u64(a) + half);
  if (w < half)
    w += period;
  w -= half;
  if (w >= period)
    w -= period;
  const bool negative = w > period / 2;
  if (negative)
    w = period - w;
  // Fifteen odd channels and one exact power of two give error < 8.
  if (w < 8 || w > period / 2 - 8)
    return false;
  u128 d = 1;
  for (int i = 0; i < View::size - 1; ++i)
    d *= p.stage[i].ratio;
  lo = endpoint(d, w - 8, negative);
  hi = endpoint(d, w + 8, negative);
  return true;
}

template <class View>
RGSM_ROUND_INLINE bool second(const View &p, u64 u, u64 v, int shift,
                              u128 radius, u64 &bits) {
  q112::Integer lo, hi;
  return second_bounds(p, u, v, lo, hi) &&
         enclosed(lo, hi, radius, shift, bits);
}

template <class View>
RGSM_ROUND_INLINE Certificate evaluate(const View &p, const int *c, int shift,
                                       u128 radius,
                                       q112::Integer *unresolved = nullptr) {
  constexpr int n = View::size;
  u64 u[n]{};
  u[n - 1] = fraction<0>(p, c, std::make_index_sequence<24>{});
  u64 bits;
  // The high product error is strictly below 9.95 grid units.
  constexpr int grid = n == 3 ? 116 : 119;
  if (radius <= (u128{1} << grid) / 20 &&
      first<grid>(p.product, u[n - 1], shift, bits))
    return {{bits, 24}, true};
  u[n - 2] = fraction<1>(p, c, std::make_index_sequence<16>{});
  if (second(p, u[n - 1], u[n - 2], shift, radius, bits))
    return {{bits, 40}, true};
  u[n - 3] = fraction<2>(p, c, std::make_index_sequence<8>{});
  if constexpr (n == 4)
    u[0] = term<3, 0>(p, c);
  const auto z = prefix64::combine(p, [&](const auto &s) { return u[s.slot]; });
  const bool certain = !radius || enclosed(z, z, radius, shift, bits);
  if (!certain && unresolved)
    *unresolved = z;
  return {{q112::rounded_bits(z, shift), n == 3 ? 48u : 49u}, certain};
}
} // namespace detail

// Pass 24 centered residues in q112::moduli order, each in
// [-floor(m/2), ceil(m/2)). The view must reference its own table data.
// Round Z * 2^shift once for the representative in (-P/2, P/2].
RGSM_ROUND_INLINE Result rounded_bits(const FullView &p, const int *c,
                                      int shift) {
  return detail::evaluate(p, c, shift, 0).value;
}

// Same residue contract. The representative is in (-P/16, P/16].
// Use for an ordinary dot product only with a separate range bound.
RGSM_ROUND_INLINE Result rounded_reduced_bits(const range24::TableView &p,
                                              const int *c, int shift) {
  return detail::evaluate(p, c, shift, 0).value;
}

// As in rounded_reduced_bits, with a nonnegative integer radius.
// The caller guarantees |T - Z| <= radius, in integer units. The
// returned value always encodes Z * 2^shift rounded to nearest even.
// When certain is true, T * 2^shift rounds to the same word. Otherwise
// use the original data if a correctly rounded value of T is required.
// On an undecided result, store Z in unresolved when supplied.
RGSM_ROUND_INLINE Certificate
certify_reduced_bits(const range24::TableView &p, const int *c, int shift,
                     u128 radius, q112::Integer *unresolved = nullptr) {
  return detail::evaluate(p, c, shift, radius, unresolved);
}

// Test a tighter input bound without reading the residues again.
RGSM_ROUND_INLINE bool accepts_radius(const q112::Integer &z, int shift,
                                      u128 radius) {
  u64 bits;
  return detail::enclosed(z, z, radius, shift, bits);
}
} // namespace rgsm::round24

#undef RGSM_ROUND_INLINE
