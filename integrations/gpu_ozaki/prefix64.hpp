// SPDX-License-Identifier: MIT
// Prefix reconstruction using 64-bit residue sums. The products at digit
// boundaries need two words. The centered answer fits in three words.
#pragma once

#include "q112_recovery.hpp"

#if defined(__CUDACC__) || defined(__HIPCC__)
#define RGSM_PREFIX_INLINE __host__ __device__ __forceinline__
#else
#define RGSM_PREFIX_INLINE inline
#endif

namespace rgsm::prefix64 {
using q112::u64;
using q112::u128;
constexpr u128 scale = u128{1} << 64;

struct Stage {
  u64 weight[24];
  u64 ratio;
  int count;
};

struct Plan {
  Stage stage[4];
  int size;
  q112::Wide product, half;
};

inline Plan make_plan(int s) {
  const auto base = q112::make_plan(s);
  Plan plan{};
  plan.product = base.p;
  plan.half = base.half;

  // Least number of coefficient accumulations for the ordered table.
  // Each entry gives the preceding endpoint. The certificate is recomputed
  // below, so these choices alone cannot authorize unsafe rounding.
  constexpr int previous[] = {0, 0, 0, 0, 0, 0, 0, 0, 2, 3, 3, 4, 5,
                              6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17};
  for (int j = s; j; j = previous[j]) ++plan.size;
  if (plan.size > 4) throw std::logic_error("too many prefix stages");
  int end = s;
  for (int k = plan.size; k-- > 0;) {
    plan.stage[k].count = end;
    end = previous[end];
  }

  int old[24]{};
  for (int k = 0; k < plan.size; ++k) {
    auto &stage = plan.stage[k];
    u128 ratio = 1;
    for (int r = k ? plan.stage[k - 1].count : 0; r < stage.count; ++r)
      ratio *= q112::moduli[r];
    if (ratio >= scale) throw std::logic_error("radix exceeds one word");
    stage.ratio = u64(ratio);
    u128 error = 0;
    for (int r = 0; r < stage.count; ++r) {
      const int m = q112::moduli[r];
      int v = 1;
      for (int l = 0; l < stage.count; ++l)
        if (l != r) v = v * q112::moduli[l] % m;
      int inverse = 1;
      while (inverse < m && inverse * v % m != 1) ++inverse;
      if (inverse == m) throw std::logic_error("non-coprime prefix");
      const u128 a = (scale * inverse + m / 2) / m;
      stage.weight[r] = u64(a);
      const int defect = int(__int128(a * m) - __int128(scale * inverse));
      // Shared residues contribute once, with their signed joint defect.
      const __int128 d = __int128(ratio) * defect - old[r];
      if (d % m) throw std::logic_error("nonintegral edge coefficient");
      error += u128(d < 0 ? -d : d) / m * (m / 2);
      old[r] = defect;
    }
    if (2 * error >= scale) throw std::logic_error("uncertified prefix edge");
  }
  return plan;
}

// Digit rounding and the final centering are common to linear weights
// and per-residue lookup tables. Only the numerator calculation differs.
template <class Stages, class Numerator>
RGSM_PREFIX_INLINE q112::Integer combine(const Stages &plan, Numerator numerator) {
  u64 previous = 0;
  u64 biased[4];
  for (int k = 0; k < plan.size; ++k) {
    const auto &stage = plan.stage[k];
    const u64 sum = numerator(stage);
    // The unrounded digit is in (-1,R). A positive unit bias admits -1.
    biased[k] = u64((u128(stage.ratio) * sum + 3 * (scale / 2) - previous) >> 64);
    previous = sum;
  }

  // Horner evaluation in unsigned arithmetic modulo 2^256. The final
  // representative lies strictly between -P/2 and 3P/2.
  q112::Wide z{};
  for (int k = plan.size; k-- > 0;) {
    const u64 r = plan.stage[k].ratio;
    const u128 a = u128(u64(z.lo)) * r + biased[k];
    const u128 b = (z.lo >> 64) * r + (a >> 64);
    z = q112::subtract({u64(a) | (b << 64), z.hi * r + (b >> 64)}, {1, 0});
  }
  if (!(z.hi >> 127) &&
      (z.hi > plan.half.hi || (z.hi == plan.half.hi && z.lo > plan.half.lo)))
    z = q112::subtract(z, plan.product);
  const bool negative = (z.hi >> 127) != 0;
  if (negative) z = q112::subtract({0, 0}, z);
  return {{u64(z.lo), u64(z.lo >> 64), u64(z.hi)}, negative};
}

RGSM_PREFIX_INLINE q112::Integer recover(const Plan &plan, const int *centered) {
  return combine(plan, [&](const Stage &stage) {
    u64 sum = 0;
    for (int r = 0; r < stage.count; ++r)
      sum += stage.weight[r] * u64(centered[r]);
    return sum;
  });
}
} // namespace rgsm::prefix64

#undef RGSM_PREFIX_INLINE
