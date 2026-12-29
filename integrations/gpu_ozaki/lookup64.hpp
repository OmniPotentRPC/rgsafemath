// SPDX-License-Identifier: MIT
// Round the entire contribution of a residue instead of its coefficient.
// The table has one 64-bit value per possible residue in each prefix.
#pragma once

#include "prefix64.hpp"

#include <vector>

#if defined(__CUDACC__) || defined(__HIPCC__)
#define RGSM_TABLE_INLINE __host__ __device__ __forceinline__
#else
#define RGSM_TABLE_INLINE inline
#endif

namespace rgsm::lookup64 {
using q112::u128;
using q112::u64;

struct Stage {
  u64 ratio;
  int count;
  int start[24];
};

struct Plan {
  Stage stage[4];
  int size;
  q112::Wide product, half;
  std::vector<u64> entries;
};

namespace detail {
template <class Predecessor, class Index>
inline Plan build(int s, Predecessor prev, Index idx) {
  const auto base = q112::make_plan(s);
  Plan plan{};
  plan.product = base.p;
  plan.half = base.half;

  int capacity = 0;
  for (int j = s; j; j = prev(j)) {
    ++plan.size;
    for (int i = 0; i < j; ++i)
      capacity += q112::moduli[idx(i)];
  }
  if (plan.size > 4)
    throw std::logic_error("too many table stages");
  plan.entries.reserve(capacity);

  constexpr u128 scale = prefix64::scale;
  int j = s;
  for (int k = plan.size; k-- > 0; j = prev(j)) {
    Stage &row = plan.stage[k];
    row.count = j;
    u128 ratio = 1;
    for (int i = prev(j); i < j; ++i) {
      ratio *= q112::moduli[idx(i)];
      if (ratio >= scale)
        throw std::logic_error("table radix exceeds one word");
    }
    row.ratio = u64(ratio);
    u128 error = 0;
    for (int r = 0; r < j; ++r) {
      const int m = q112::moduli[idx(r)];
      int v = 1;
      for (int t = 0; t < j; ++t)
        if (r != t)
          v = v * q112::moduli[idx(t)] % m;
      int inv = 1;
      while (inv < m && (v * inv) % m != 1)
        ++inv;
      if (inv == m)
        throw std::logic_error("non-coprime prefix");
      row.start[r] = int(plan.entries.size()) + m / 2;
      for (int c = -m / 2; c < m - m / 2; ++c) {
        const int a = (c * inv % m + m) % m;
        plan.entries.push_back(u64((scale * a + m / 2) / m));
      }
      // At odd m the signed rounding defect permutes all centered
      // residues. The dyadic contribution is exact.
      if (m % 2)
        error += (ratio * (m / 2) + m / 2) / m;
    }
    if (2 * error >= scale)
      throw std::logic_error("uncertified table edge");
  }
  return plan;
}

// Retain the first eight moduli. Move positions 9 through 11
// immediately after 19, counting from one.
RGSM_TABLE_INLINE constexpr int index24(int r) {
  if (r < 8 || r >= 19)
    return r;
  return r < 16 ? r + 3 : r - 8;
}

// combine is shared with device code. Keep its callback independent of
// the host vector that owns the table.
template <bool Reorder> struct Numerator {
  const u64 *entries;
  const int *centered;

  RGSM_TABLE_INLINE u64 operator()(const Stage &stage) const {
    u64 sum = 0;
    for (int r = 0; r < stage.count; ++r)
      sum += entries[stage.start[r] + centered[Reorder ? index24(r) : r]];
    return sum;
  }
};
} // namespace detail

inline Plan make_plan(int s) {
  // Minimum total lookup count over strict chains for this order.
  constexpr int prev[] = {0, 0, 0, 0, 0,  0,  0,  0,  1,  2,  3,  4, 5,
                          6, 7, 8, 9, 10, 11, 12, 12, 13, 14, 15, 16};
  return detail::build(
      s, [&](int j) { return prev[j]; }, [](int i) { return i; });
}

// This plan consumes all 24 residues in the caller's usual order.
// Its stages have 1, 8, 16 and 24 terms. The distinct type keeps the
// table permutation paired with its evaluation.
struct Reordered24 {
  Plan table;
};

inline Reordered24 make_reordered24() {
  auto prev = [](int j) {
    if (j == 24 || j == 16)
      return j - 8;
    return j == 8 ? 1 : 0;
  };
  return {detail::build(24, prev, detail::index24)};
}

// Supply one centered residue in [-m/2,m/2) for each of the s moduli.
inline q112::Integer recover(const Plan &plan, const int *centered) {
  return prefix64::combine(
      plan, detail::Numerator<false>{plan.entries.data(), centered});
}

inline q112::Integer recover(const Reordered24 &plan, const int *centered) {
  return prefix64::combine(
      plan.table, detail::Numerator<true>{plan.table.entries.data(), centered});
}
} // namespace rgsm::lookup64

#undef RGSM_TABLE_INLINE
