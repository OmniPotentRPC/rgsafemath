// SPDX-License-Identifier: MIT
// Two 64-bit words suffice for RN(D) and every later RN(a-D).
// The inputs to the exact accumulator and the query a must be finite.
#pragma once

#include "update24.hpp"
#include <algorithm>
#include <array>
#include <cstring>
#include <rgsafemath_exact.hpp>
#include <stdexcept>

namespace rgsm::round24 {

namespace deferred_detail {
enum class Mode { nearest, down, up };

struct Mesh {
  u64 index;
  bool open;
};

// Invert k = 2*j + round(j/2^d) at the largest j with key <= k.
// The right end of the rounding cell is included at a nearest-even tie
// only for even k. Its width in integer units is then 2^d+1, otherwise
// 2^d-1. A directed cell always contains 2^d integers.
inline Mesh fractional(u64 k, unsigned d, Mode m) {
  const u64 scale = u64{1} << d;
  const u64 stride = 2 * scale + 1;
  const u64 offset = m == Mode::nearest ? scale / 2 - (k & 1)
                     : m == Mode::down  ? scale - 1
                                        : 0;
  const u64 width = m == Mode::nearest ? scale + 1 - 2 * (k & 1) : scale;
  const u128 top = (u128(k) << d) + offset;
  const u64 j = u64(top / stride);
  return {j, top - u128(j) * stride >= width};
}

// At j*2^power the key is 2*j plus the binary64 rank of that point.
// Return the mesh point or the open interval immediately to its right.
// Only keys from the encoder, with 0 <= j <= 2^54, enter this function.
inline Mesh locate(u64 key, int power, Mode m) {
  constexpr u64 B = u64{1} << 52;
  const int p = power + 1074;
  if (p < 0)
    return fractional(key, -p, m);
  if (key < u64(std::max(0, p - 52)) * B + (u64{1} << std::min(p, 52)) + 2)
    return {0, key != 0};

  // At and above 2B the rank grows by half a unit per step. The
  // boundary at 4B gives the same value from either side.
  if (key >= u64(p + 6) * B)
    return fractional(key - u64(p + 1) * B, 1, m);
  auto divide = [](u64 k, u64 stride) -> Mesh {
    return {k / stride, k % stride != 0};
  };
  if (p == 0 || key >= u64(p + 3) * B)
    return divide(key - u64(p) * B, 3);
  if (key >= u64(p + 1) * B)
    return divide(key - u64(p - 1) * B, 4);

  // Below B/2 the contribution 2*j changes the rank exponent by at
  // most one. Compare with the first mesh point of that binade.
  int e = int(key >> 52);
  if (e && key - u64(e) * B < ((2 * B) >> (p + 1 - e)))
    --e;
  const int base = std::max(0, e - 1);
  return divide(key - u64(base) * B, (u64{1} << (p - base)) + 2);
}
} // namespace deferred_detail

/// A stored dot product for deferred subtraction. This is a final result,
/// not a partial sum. Complete all reductions before constructing it.
class DeferredDot {
  using Sum = rgsafemath::ExactAccumulator<2>;
  static constexpr u64 sign = u64{1} << 63;
  static constexpr u64 unit = u64{1} << 52;
  static constexpr u64 inf = 2047 * unit;

  // hi stores sign, the smaller of e and 2047-e, the fraction and the
  // direction from |RN(D)|. lo stores the choice of endpoint and the rank.
  u64 hi, lo;

  static u64 word(double x) {
    u64 w;
    std::memcpy(&w, &x, sizeof w);
    return w;
  }
  static double number(u64 w) {
    double x;
    std::memcpy(&x, &w, sizeof x);
    return x;
  }

  static void negate(Sum &s) {
    for (int i = 0; i < Sum::kLimbs; ++i)
      s.limbs()[i] = -s.limbs()[i];
    s.normalize();
  }

  // Bit coordinates relative to one. The zero sentinel is below the
  // smallest index used by any subsequent test.
  static int top(const Sum &s) {
    for (int i = Sum::kLimbs - 1; i >= 0; --i) {
      const u64 v = s.limbs()[i];
      if (v)
        return 32 * i + 63 - __builtin_clzll(v) - Sum::kOrigin;
    }
    return -Sum::kOrigin - 1;
  }

  static u64 digits(const Sum &s, int power) {
    const int k = (power + Sum::kOrigin) / 32;
    const int b = (power + Sum::kOrigin) % 32;
    const auto p = s.limbs() + k;
    return u64((u128(p[0]) | (u128(p[1]) << 32) | (u128(p[2]) << 64)) >> b);
  }

  static bool sticky(const Sum &s, int power) {
    const int k = (power + Sum::kOrigin) / 32;
    const int b = (power + Sum::kOrigin) % 32;
    if (s.limbs()[k] & ((u64{1} << b) - 1))
      return true;
    for (int i = k - 1; i >= 0; --i)
      if (s.limbs()[i])
        return true;
    return false;
  }

  using Mode = deferred_detail::Mode;
  struct Parts {
    u64 floor;
    unsigned tail; // exact, below half, half, above half
    u64 round(Mode m) const {
      if (m == Mode::nearest)
        return floor + (tail == 3 || (tail == 2 && (floor & 1)));
      return floor + (m == Mode::up && tail);
    }
  };

  static Parts split(const Sum &s, int lead) {
    const int cut = std::max(-1074, lead - 52);
    return {u64(cut + 1074) * unit + digits(s, cut),
            unsigned(digits(s, cut - 1) & 1) * 2 + sticky(s, cut - 1)};
  }

  // The endpoint of the cell belongs to an even s. For a query near
  // zero, flooring the distance records a strict crossing. Rounding
  // upwards records an inclusive crossing at an odd s.
  static Mode mode(bool edge, u64 mag) {
    return edge ? (mag & 1 ? Mode::up : Mode::down) : Mode::nearest;
  }

  static u64 budget(int e) { return u64(std::max(10, e - 44)) * unit; }
  static int spacing(int e) { return std::max(1, e) - 1075; }
  static int half_gap(int e, u64 mag, bool lower) {
    return spacing(e) - 1 - (lower && e > 1 && !(mag & (unit - 1)));
  }

  struct Cell {
    u64 mag, key;
    int e;
    bool lower, edge;
  };

  Cell cell() const {
    int e = int((hi >> 53) & 1023);
    u64 k = lo & ~sign;
    if (k >= budget(e)) {
      k -= budget(e);
      e = 2047 - e;
    }
    const u64 fraction = e == 2047 ? 0 : (hi >> 1) & (unit - 1);
    return {u64(e) * unit + fraction, k, e, bool(hi & 1), bool(lo & sign)};
  }

  // For overflow use the excess above the rounding threshold, clipped
  // at the largest finite number. Every possible cut in the excess is
  // a multiple of half its local spacing. A quarter-step represents the
  // corresponding open half interval.
  double overflow(double a, Cell c) const {
    const u64 floor = ((hi >> 1) & (unit - 1)) * unit + c.key;
    const unsigned tail = unsigned(c.edge) * 2 + c.lower;
    const double direction = hi & sign ? 1.0 : -1.0;
    Sum diff;
    diff.add(a);
    diff.add(direction * number(inf - 1));
    diff.add(direction * 0x1p970);
    diff.add(direction * number(floor));
    if (tail) {
      const int power = spacing(int(floor >> 52));
      const u64 gap =
          power < -1022 ? u64{1} << (power + 1074) : u64(power + 1023) * unit;
      diff.addProduct(direction * number(gap), 0.25 * tail);
    }
    return diff.value();
  }

public:
  explicit DeferredDot(Sum dot) {
    if (word(dot.nonfinite()) & ~sign)
      throw std::domain_error("deferred dot requires finite terms");
    dot.normalize();
    const u64 s = word(dot.value());
    const u64 mag = s & ~sign;
    const int e = int(mag >> 52);
    if (s & sign)
      negate(dot);
    if (mag == inf) {
      dot.add(-number(inf - 1));
      dot.add(-0x1p970);
      dot.normalize();
      const int lead = top(dot);
      const auto t = lead >= 1024 ? Parts{inf - 1, 0} : split(dot, lead);
      const unsigned tail = t.floor == inf - 1 ? 0 : t.tail;
      hi = (s & sign) | ((t.floor >> 52) << 1) | (tail & 1);
      lo = (u64(tail >> 1) << 63) | (budget(0) + (t.floor & (unit - 1)));
      return;
    }
    dot.add(-number(mag));
    dot.normalize();
    const bool lower = dot.limbs()[Sum::kLimbs - 1] < 0;
    if (lower)
      negate(dot);
    const int g = half_gap(e, mag, lower);
    const bool edge = top(dot) >= g - 1;
    if (edge) {
      negate(dot);
      const int bit = g + Sum::kOrigin;
      dot.limbs()[bit / 32] += std::int64_t{1} << (bit % 32);
      dot.normalize();
    }
    const int power = spacing(e) - 56;
    const u64 r = split(dot, top(dot)).round(mode(edge, mag));
    const u64 k = r + 2 * digits(dot, power) + sticky(dot, power);
    const int p = std::min(e, 2047 - e);
    hi = (s & sign) | (u64(p) << 53) | ((mag & (unit - 1)) << 1) | lower;
    lo = (u64(edge) << 63) | (k + (e == p ? 0 : budget(p)));
  }

  /// The two words are opaque. Retain them together.
  std::array<u64, 2> words() const { return {hi, lo}; }

  /// Return RN(D), with round-to-nearest, ties-to-even throughout.
  double rounded() const { return number((hi & sign) | cell().mag); }

  /// Return RN(a-D) including signed underflow. Exact zero maps to +0.
  double update(double a) const {
    const u64 bits = word(a);
    const u64 x = bits & ~sign;
    if (x >= inf)
      throw std::domain_error("deferred update requires a finite entry");
    const Cell c = cell();
    if (c.e == 2047)
      return overflow(a, c);
    const Mode m = mode(c.edge, c.mag);
    const int h = spacing(c.e);
    const int power = h - 56;
    const auto [j, lost] = deferred_detail::locate(c.key, power, m);
    const u64 r = c.key - 2 * j - lost;
    const bool equal = x == c.mag && (!x || !((bits ^ hi) & sign));
    if (equal && !c.edge) {
      if (c.key == 0)
        return 0.0;
      return number(r | (u64(c.lower == bool(hi & sign)) << 63));
    }
    const u64 limit = h - 3 < -1074   ? 1
                      : h - 3 < -1022 ? u64{1} << (h - 3 + 1074)
                                      : u64(h - 3 + 1023) * unit;
    const bool tiny = x < limit;
    if (c.edge && tiny && !equal) {
      const bool toward = c.lower != bool((bits ^ hi) & sign);
      const bool cross = x && toward && ((c.mag & 1) ? x >= r : x > r);
      const u64 out = cross ? (c.lower ? c.mag - 1 : c.mag + 1) : c.mag;
      return number(out | ((hi ^ sign) & sign));
    }
    // Use the point itself or the center of the open mesh interval.
    // The significand of the reconstructed dot has at most 110 bits.
    const u128 center = u128((c.mag & (unit - 1)) | (c.e ? unit : 0)) << 57;
    const u64 t = 2 * j + lost;
    const int g = half_gap(c.e, c.mag, c.lower);
    const u64 delta = c.edge ? (u64{1} << (g - power + 1)) - t : t;
    const u128 z = c.lower ? center - delta : center + delta;
    return number(rounded_update_bits(
        bits, detail::from_wide({z, 0}, hi & sign), power - 1));
  }
};
static_assert(sizeof(DeferredDot) == 16, "a deferred dot occupies two words");

} // namespace rgsm::round24
