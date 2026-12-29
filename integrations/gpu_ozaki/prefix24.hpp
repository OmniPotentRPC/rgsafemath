// SPDX-License-Identifier: MIT
// Use the fixed 3, 10, 17, 24 chain when the residue count is known.
#pragma once

#include "prefix64.hpp"

#if defined(__CUDACC__) || defined(__HIPCC__)
#define RGSM_FIXED_INLINE __host__ __device__ __forceinline__
#else
#define RGSM_FIXED_INLINE inline
#endif

namespace rgsm::prefix64 {
struct Plan24 {
  struct Digit {
    u64 ratio;
    int slot;
  };
  static constexpr int size = 4;
  Digit stage[size];
  q112::Wide product, half;
  u64 weight[54];
};

inline Plan24 make_plan24() {
  const Plan p = make_plan(24);
  Plan24 out{};
  out.product = p.product;
  out.half = p.half;
  if (p.size != out.size)
    throw std::logic_error("unexpected prefix depth");
  int next = 0;
  for (int k = 0; k < out.size; ++k) {
    if (p.stage[k].count != 3 + 7 * k)
      throw std::logic_error("unexpected prefix length");
    out.stage[k] = {p.stage[k].ratio, k};
    for (int r = 0; r < p.stage[k].count; ++r)
      out.weight[next++] = p.stage[k].weight[r];
  }
  return out;
}

namespace detail {
template <int Count> RGSM_FIXED_INLINE u64 dot(const u64 *w, const int *centered) {
  u64 sum = 0;
  for (int r = 0; r < Count; ++r)
    sum += w[r] * u64(centered[r]);
  return sum;
}
} // namespace detail

RGSM_FIXED_INLINE q112::Integer recover(const Plan24 &p, const int *c) {
  const u64 sums[] = {
      detail::dot<3>(p.weight, c), detail::dot<10>(p.weight + 3, c),
      detail::dot<17>(p.weight + 13, c), detail::dot<24>(p.weight + 30, c)};
  return combine(p, [&](const auto &d) { return sums[d.slot]; });
}
} // namespace rgsm::prefix64

#undef RGSM_FIXED_INLINE
