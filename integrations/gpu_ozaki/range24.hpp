// SPDX-License-Identifier: MIT
// Three table sums or four linear forms for scaled products over all 24 byte
// channels.
#pragma once

#include "prefix64.hpp"

#include <utility>
#include <vector>

#if defined(__CUDACC__) || defined(__HIPCC__)
#define RGSM_RANGE_INLINE __host__ __device__ __forceinline__
#else
#define RGSM_RANGE_INLINE inline
#endif

namespace rgsm::range24 {
using q112::u128;
using q112::u64;

struct Range {
  q112::Wide product, half;
  q112::Wide full, full_half;
};

struct Layout : Range {
  struct Digit {
    u64 ratio;
    int slot;
  };
  static constexpr int size = 3;
  Digit stage[size];
  int offset[24];
};

struct Plan : Layout {
  std::vector<u64> entries;
};

// Copy the weights separately. The pointer must address the copy in the
// memory space of the caller of recover and stay valid throughout the call.
struct TableView : Layout {
  const u64 *entries;
};

inline TableView view(const Plan &p, const u64 *entries) {
  return {static_cast<const Layout &>(p), entries};
}

namespace detail {
RGSM_RANGE_INLINE constexpr int source(int i) {
  if (i == 8 || i == 9)
    return i + 12;
  if (i == 20 || i == 21)
    return i - 12;
  return i;
}

constexpr int modulus(int i) { return i == 0 ? 32 : q112::moduli[source(i)]; }

inline q112::Wide halve(q112::Wide a) {
  return {(a.lo >> 1) | (a.hi << 127), a.hi >> 1};
}

RGSM_RANGE_INLINE q112::Wide times(q112::Wide a, u64 b) {
  auto v = q112::multiply(a.lo, b);
  v.hi += a.hi * b;
  return v;
}
inline void finish(Range &p) {
  p.half = halve(p.product);
  p.full = times(p.product, 8);
  p.full_half = halve(p.full);
  if ((p.product.lo & 255) != 96)
    throw std::logic_error("unexpected high digit inverse");
  const auto base = q112::make_plan(24);
  if (base.p.lo != p.full.lo || base.p.hi != p.full.hi)
    throw std::logic_error("incorrect reduced product");
}
} // namespace detail

inline Plan make_plan() {
  constexpr u128 scale = prefix64::scale;
  Plan p{};
  p.product.lo = 1;
  int cells = 0;
  u128 bounds[3]{};
  for (int k = 0; k < 3; ++k) {
    u128 ratio = 1;
    for (int j = 8 * k; j < 8 * (k + 1); ++j) {
      const int m = detail::modulus(j);
      cells += (3 - k) * m;
      ratio *= m;
    }
    if (ratio + 1 >= scale)
      throw std::logic_error("oversized table radix");
    p.stage[k] = {u64(ratio), k};
    p.product = detail::times(p.product, u64(ratio));
  }
  detail::finish(p);

  p.entries.reserve(cells);
  for (int i = 0; i < 24; ++i) {
    const int m = detail::modulus(i);
    const int start = i / 8;
    int inv[3]{};
    for (int k = start; k < 3; ++k) {
      int a = 1;
      for (int j = 0; j < 8 * (k + 1); ++j)
        if (j != i)
          a = (a * detail::modulus(j)) % m;
      int t = 1;
      while (t < m && t * a % m != 1)
        ++t;
      if (t == m)
        throw std::logic_error("non-coprime reduced moduli");
      inv[k] = t;
      if (m % 2)
        bounds[k] += (u128(p.stage[k].ratio) * (m / 2) + m / 2) / m;
    }
    p.offset[i] = int(p.entries.size()) + (m / 2) * (3 - start);
    for (int c = -m / 2; c < m - m / 2; ++c)
      for (int k = start; k < 3; ++k) {
        const int v = (c * inv[k] % m + m) % m;
        p.entries.push_back(u64((v * scale + m / 2) / m));
      }
  }
  for (auto bound : bounds)
    if (2 * bound >= scale)
      throw std::logic_error("uncertified reduced fraction");
  return p;
}

namespace detail {
template <int I>
RGSM_RANGE_INLINE void append(const Layout &p, const u64 *words, const int *c,
                              u64 (&u)[3]) {
  constexpr int start = I / 8;
  int value = c[source(I)];
  if constexpr (I == 0)
    value = int((unsigned(value) + 16) & 31) - 16;
  const int row = p.offset[I] + value * (3 - start);
  for (int k = start; k < 3; ++k)
    u[k] += words[row + k - start];
}

template <std::size_t... J>
RGSM_RANGE_INLINE q112::Integer reduce(const Layout &p, const u64 *words,
                                       const int *c,
                                       std::index_sequence<J...>) {
  u64 u[3]{};
  (append<int(J)>(p, words, c, u), ...);
  return prefix64::combine(p, [&](const auto &digit) { return u[digit.slot]; });
}
} // namespace detail

// Supply 24 centered residues in q112::moduli order. The result represents
// Z modulo P/8, in (-P/16,P/16]. Use this operation alone only with a bound
// on Z or when the reduced modulus is the desired result.
inline q112::Integer recover_reduced(const Plan &p, const int *c) {
  return detail::reduce(p, p.entries.data(), c, std::make_index_sequence<24>{});
}

RGSM_RANGE_INLINE q112::Integer recover_reduced(const TableView &p,
                                                const int *c) {
  return detail::reduce(p, p.entries, c, std::make_index_sequence<24>{});
}

// Two powers of two enter separately. The third divisor contains 16 and
// the fourth contains 32. Coefficients still take the original byte.
struct LinearPlan : Range {
  struct Digit {
    u64 ratio;
    int slot;
  };
  static constexpr int size = 4;
  Digit stage[size];
  u64 weight[52];
};

namespace detail {
constexpr int order[24] = {2,  3,  4,  5,  6, 7, 8,  9,  11, 16, 17, 18,
                           19, 20, 21, 22, 0, 1, 10, 12, 13, 14, 15, 23};
constexpr int count[4] = {2, 9, 17, 24};
constexpr int factor(int k, int i) {
  if (order[i] == 0)
    return k == 2 ? 16 : 32;
  return q112::moduli[order[i]];
}

template <std::size_t J> inline constexpr int input = order[J];
template <std::size_t... J>
RGSM_RANGE_INLINE u64 dot(const u64 *w, const int *c,
                          std::index_sequence<J...>) {
  return ((w[J] * u64(c[input<J>])) + ...);
}
} // namespace detail

inline LinearPlan make_linear_plan() {
  constexpr u128 scale = prefix64::scale;
  LinearPlan p{};
  p.product.lo = 1;
  int old[24]{};
  int pos = 0;
  for (int k = 0; k < 4; ++k) {
    const int end = detail::count[k];
    u128 ratio = k == 3 ? 2 : 1;
    for (int j = k ? detail::count[k - 1] : 0; j < end; ++j)
      ratio *= detail::factor(k, j);
    if (ratio + 1 >= scale)
      throw std::logic_error("oversized linear radix");
    p.stage[k] = {u64(ratio), k};
    p.product = detail::times(p.product, u64(ratio));
    u128 error = 0;
    for (int i = 0; i < end; ++i) {
      const int m = q112::moduli[detail::order[i]];
      const int e = detail::factor(k, i);
      int a = 1;
      for (int j = 0; j < end; ++j)
        if (i != j)
          a = a * detail::factor(k, j) % e;
      int inv = 1;
      while (inv < e && a * inv % e != 1)
        ++inv;
      if (inv == e)
        throw std::logic_error("non-coprime linear factors");
      const u128 w = (scale * inv + e / 2) / e;
      p.weight[pos++] = u64(w);
      // Express the defect on the original residue interval before
      // subtracting the contribution at the preceding divisor.
      const int defect = int(__int128(w * e) - __int128(scale * inv)) * (m / e);
      const __int128 change = __int128(ratio) * defect - old[i];
      if (change % m)
        throw std::logic_error("nonintegral reduced edge");
      error += u128(change < 0 ? -change : change) / m * (m / 2);
      old[i] = defect;
    }
    if (2 * error >= scale)
      throw std::logic_error("uncertified linear fraction");
  }
  detail::finish(p);
  return p;
}

RGSM_RANGE_INLINE q112::Integer recover_reduced(const LinearPlan &p,
                                                const int *c) {
  const u64 u[] = {
      detail::dot(p.weight, c, std::make_index_sequence<2>{}),
      detail::dot(p.weight + 2, c, std::make_index_sequence<9>{}),
      detail::dot(p.weight + 11, c, std::make_index_sequence<17>{}),
      detail::dot(p.weight + 28, c, std::make_index_sequence<24>{})};
  return prefix64::combine(p, [&](const auto &stage) { return u[stage.slot]; });
}

// Recover the full representative in (-P/2,P/2] from the same input.
// The first residue determines the remaining three bits since P/8 is
// 96 modulo 256 and the inverse of 3 modulo 8 is 3.
namespace detail {
RGSM_RANGE_INLINE q112::Integer lift(const Range &p, const int *c,
                                     q112::Integer z) {
  const unsigned byte = unsigned(z.word[0]);
  const unsigned difference =
      (unsigned(c[0]) - (z.negative ? -byte : byte)) & 255;
  if (!difference)
    return z;
  const unsigned k = (3 * (difference >> 5)) & 7;
  const auto shift = detail::times(p.product, k);
  const q112::Wide magnitude = {u128(z.word[0]) | (u128(z.word[1]) << 64),
                                z.word[2]};
  auto value = shift;
  if (z.negative)
    value = q112::subtract(shift, magnitude);
  else {
    value = q112::add(shift, magnitude.lo);
    value.hi += magnitude.hi;
  }
  // For a nonzero digit the lifted value is strictly between 0 and P.
  const bool negative =
      value.hi > p.full_half.hi ||
      (value.hi == p.full_half.hi && value.lo > p.full_half.lo);
  if (negative)
    value = q112::subtract(p.full, value);
  return {{u64(value.lo), u64(value.lo >> 64), u64(value.hi)}, negative};
}
} // namespace detail

inline q112::Integer recover(const Plan &p, const int *c) {
  return detail::lift(p, c, recover_reduced(p, c));
}
RGSM_RANGE_INLINE q112::Integer recover(const TableView &p, const int *c) {
  return detail::lift(p, c, recover_reduced(p, c));
}
RGSM_RANGE_INLINE q112::Integer recover(const LinearPlan &p, const int *c) {
  return detail::lift(p, c, recover_reduced(p, c));
}
} // namespace rgsm::range24

#undef RGSM_RANGE_INLINE
