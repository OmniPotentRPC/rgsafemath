// SPDX-License-Identifier: MIT
// Recover the signed integer of an Ozaki-II product from two fixed-point sums.
// All operations after table construction are integer operations.
#pragma once

#include <cstdint>
#include <cstring>
#include <stdexcept>

#if defined(__CUDACC__) || defined(__HIPCC__)
#define RGSM_Q112_INLINE __host__ __device__ __forceinline__
#else
#define RGSM_Q112_INLINE inline
#endif

namespace rgsm::q112 {
using u64 = std::uint64_t;
using u128 = unsigned __int128;
inline constexpr u128 unit = u128{1} << 112;
inline constexpr int moduli[] = {
    256, 243, 251, 241, 239, 233, 229, 227, 223, 211, 199, 197,
    193, 191, 181, 179, 173, 169, 167, 163, 157, 151, 149, 139};

// A decoder product needs at most 214 bits, including the fractional bits.
struct Wide {
  u128 lo, hi;
};

RGSM_Q112_INLINE Wide multiply(u128 a, u128 b) {
  const u64 a0 = u64(a), a1 = u64(a >> 64);
  const u64 b0 = u64(b), b1 = u64(b >> 64);
  const u128 x = u128(a0) * b0;
  const u128 y = u128(a1) * b0 + (x >> 64);
  const u128 z = u128(a0) * b1 + u64(y);
  return {u64(x) | (z << 64), u128(a1) * b1 + (y >> 64) + (z >> 64)};
}

RGSM_Q112_INLINE Wide add(Wide x, u128 y) {
  return {x.lo + y, x.hi + (x.lo + y < x.lo)};
}

RGSM_Q112_INLINE Wide subtract(Wide x, Wide y) {
  return {x.lo - y.lo, x.hi - y.hi - (x.lo < y.lo)};
}

RGSM_Q112_INLINE u128 floor_scaled(Wide x) {
  return (x.lo >> 112) | (x.hi << 16);
}

struct Plan {
  u128 weight[24], low_weight[11];
  u128 d, r;
  Wide p, half;
  int count, prefix;
};

// CRT weights for a prefix. All moduli except 256 are odd, so no rounding
// tie is possible. The dyadic weight is exact.
inline u128 make_weights(u128 *weights, int n) {
  unsigned height = 0;
  for (int i = 0; i < n; ++i) {
    int m = moduli[i], v = 1;
    for (int j = 0; j < n; ++j) {
      if (i != j) v = v * moduli[j] % m;
    }
    int inverse = 1;
    while (inverse < m && (inverse * v) % m != 1) ++inverse;
    if (inverse == m) throw std::logic_error("non-coprime modulus table");
    weights[i] = (unit * inverse + m / 2) / m;
    if (unit % m) height += m / 2;
  }
  return height;
}

inline Plan make_plan(int count) {
  if (count < 1 || count > 24) throw std::invalid_argument("Q112 prefix outside [1,24]");
  Plan plan{};
  plan.count = count;
  plan.prefix = count > 13 ? count - 13 : 0;
  const u128 h = make_weights(plan.weight, count);
  const u128 low_h = make_weights(plan.low_weight, plan.prefix);
  plan.d = plan.r = 1;
  for (int i = 0; i < plan.prefix; ++i) plan.d *= moduli[i];
  for (int i = plan.prefix; i < count; ++i) plan.r *= moduli[i];
  // The two errors are bounded by D H_d / (2 L) and (R H_s + H_d) / (2 L).
  // Both must be strictly below 1/2 before the decoder may run.
  if (plan.d * low_h >= unit || plan.r * h + low_h >= unit)
    throw std::logic_error("uncertified Q112 split");
  plan.p = multiply(plan.d, plan.r);
  plan.half = {(plan.p.lo >> 1) | (plan.p.hi << 127), plan.p.hi >> 1};
  return plan;
}

struct Integer {
  u64 word[3];
  bool negative;
};

struct Sum {
  u128 full, low;

  // c is the centered residue. Unsigned wrapping preserves all 112 low bits.
  RGSM_Q112_INLINE void append(const Plan &plan, int i, int c) {
    full += u128(c) * plan.weight[i];
    if (i < plan.prefix) low += u128(c) * plan.low_weight[i];
  }

  // U/L and V/L approximate Z/P and Z/D modulo one. If their respective
  // integer offsets are h and k, rounding D V/L gives Z+kD, while rounding
  // (R U-V)/L gives hR-k. The offsets cancel after recombination.
  RGSM_Q112_INLINE Integer recover(const Plan &plan) const {
    const u128 u = full & (unit - 1);
    const u128 v = low & (unit - 1);
    const u128 a = floor_scaled(add(multiply(plan.d, v), unit / 2));
    // Bias the quotient by one to avoid a negative numerator when U is zero.
    const u128 q1 = floor_scaled(add(multiply(plan.r, u), unit + unit / 2 - v));
    Wide z = subtract(add(multiply(plan.d, q1), a), {plan.d, 0});
    // The representative is within D/2 of [0,P). One subtraction suffices.
    // The exact integer kernel represents the half modulus by +P/2.
    if (!(z.hi >> 127) &&
        (z.hi > plan.half.hi || (z.hi == plan.half.hi && z.lo > plan.half.lo)))
      z = subtract(z, plan.p);
    const bool negative = (z.hi >> 127) != 0;
    if (negative) z = subtract({0, 0}, z);
    return {{u64(z.lo), u64(z.lo >> 64), u64(z.hi)}, negative};
  }
};

// Return the binary64 encoding of the scaled integer, including signed
// underflow. The power of two is applied before the single rounding.
RGSM_Q112_INLINE u64 rounded_bits(const Integer &z, int shift) {
  int top = 2;
  while (top >= 0 && !z.word[top]) --top;
  if (top < 0) return 0;
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
  const int bit = 64 * top + 63 - __clzll(z.word[top]);
#else
  const int bit = 64 * top + 63 - __builtin_clzll(z.word[top]);
#endif
  const u64 sign = u64(z.negative) << 63;
  const u64 infinity = u64{0x7ff} << 52;
  if (shift > 1023 - bit) return sign | infinity;
  if (shift < -1075 - bit) return sign;
  const int exponent = bit + shift;
  const int drop = exponent < -1022 ? -1074 - shift : bit - 52;
  u64 sig;
  if (drop <= 0) {
    sig = z.word[0] << (-drop);
  } else {
    const int i = drop / 64, b = drop % 64;
    sig = i < 3 ? z.word[i] >> b : 0;
    if (b && i < 2) sig |= z.word[i + 1] << (64 - b);
    const int j = (drop - 1) / 64, k = (drop - 1) % 64;
    const u64 mask = u64{1} << k;
    bool sticky = (z.word[j] & (mask - 1)) != 0;
    for (int t = 0; t < j; ++t) sticky |= z.word[t] != 0;
    if ((z.word[j] & mask) && (sticky || (sig & 1))) ++sig;
  }
  // Addition propagates a carry into the next binade, including at the
  // subnormal boundary and the overflow midpoint.
  const u64 base = exponent < -1022 ? 0 : u64(exponent + 1022) << 52;
  return sign | (base + sig);
}

RGSM_Q112_INLINE double rounded(const Integer &z, int shift) {
  const u64 bits = rounded_bits(z, shift);
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
  return __longlong_as_double(static_cast<long long>(bits));
#else
  double result;
  std::memcpy(&result, &bits, sizeof result);
  return result;
#endif
}
} // namespace rgsm::q112

#undef RGSM_Q112_INLINE
