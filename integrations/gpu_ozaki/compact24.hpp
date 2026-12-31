// SPDX-License-Identifier: MIT
// Generate the nearest 64-bit contributions with one signed correction.
// Both plans use fixed addresses, independent of the residues.
#pragma once

#include "guarded.hpp"
#include "update24.hpp"

#if defined(__CUDACC__) || defined(__HIPCC__)
#define RGSM_COMPACT_INLINE __host__ __device__ __forceinline__
#else
#define RGSM_COMPACT_INLINE inline
#endif

namespace rgsm::compact24 {
using q112::u128;
using q112::u64;

template <bool Small> struct Plan {
  static constexpr int size = Small ? 3 : 4;
  static constexpr int terms = Small ? 48 : 49;
  struct Stage {
    u64 ratio;
    int slot;
  };
  Stage stage[size];
  q112::Wide product, half;
  u64 weight[terms];
  std::int16_t tail[terms];
};
using Full = Plan<false>;
using Reduced = Plan<true>;

namespace detail {
RGSM_COMPACT_INLINE constexpr int length(int depth) {
  return depth == 3 ? 1 : 24 - 8 * depth;
}
RGSM_COMPACT_INLINE constexpr int base(int depth) {
  return depth == 0 ? 0 : depth == 1 ? 24 : depth == 2 ? 40 : 48;
}
template <bool Small> RGSM_COMPACT_INLINE constexpr int source(int i) {
  if constexpr (Small)
    return range24::detail::source(i);
  return lookup64::detail::index24(i);
}

template <bool Small> inline Plan<Small> build() {
  Plan<Small> p{};
  auto modulus = [](int i) {
    return Small && i == 0 ? 32 : q112::moduli[source<Small>(i)];
  };
  p.product.lo = 1;
  int first = 0;
  for (int j = 0; j < p.size; ++j) {
    int depth = p.size - 1 - j, n = length(depth);
    u128 ratio = 1;
    for (int i = first; i < n; ++i)
      ratio *= modulus(i);
    if (ratio + 1 >= prefix64::scale)
      throw std::logic_error("table digit too large");
    first = n;
    p.product = range24::detail::times(p.product, u64(ratio));
    p.stage[j] = {u64(ratio), j};
    u128 bound = 0;
    for (int i = 0; i < n; ++i) {
      int m = modulus(i), a = 1;
      for (int k = 0; k < n; ++k)
        if (i != k)
          a = a * modulus(k) % m;
      int inv = 1;
      while (inv < m && a * inv % m != 1)
        ++inv;
      if (inv == m)
        throw std::logic_error("non-coprime moduli");
      const u128 t = prefix64::scale * inv;
      u64 w = u64((t + m / 2) / m);
      int d = int(__int128(t) - __int128(u128(w) * m));
      p.weight[base(depth) + i] = w;
      p.tail[base(depth) + i] = guarded::encode(d, m);
      // The table defects at an odd modulus permute its centered
      // residues. Each digit uses nearest rounding at the two ends.
      if (m % 2)
        bound += (ratio * (m / 2) + m / 2) / m;
    }
    if (2 * bound >= prefix64::scale)
      throw std::logic_error("uncertified table digit");
  }
  p.half = range24::detail::halve(p.product);
  return p;
}
} // namespace detail

inline Full make_full() { return detail::build<false>(); }
inline Reduced make_reduced() { return detail::build<true>(); }

// For the reduced plan the first coefficient is an exact multiple of
// 2^64/32, so the low five bits of the byte suffice without a mask.
template <int Depth, int I, bool Small>
RGSM_COMPACT_INLINE u64 term(const Plan<Small> &p, const int *c) {
  static_assert(Depth < Plan<Small>::size && I < detail::length(Depth));
  constexpr int k = detail::base(Depth) + I;
  int v = c[detail::source<Small>(I)];
  return u64(v) * p.weight[k] + guarded::biased(v, p.tail[k]) - 64;
}

// Input order and centered intervals are the same as in round24.
// The reduced plan represents (-P/16,P/16]. It needs a range check
// before use on a dot product. The full plan represents (-P/2,P/2].
template <bool Small>
RGSM_COMPACT_INLINE q112::Integer recover(const Plan<Small> &p, const int *c) {
  using round24::detail::fraction;
  constexpr int n = Plan<Small>::size;
  u64 u[n];
  u[n - 1] = fraction<0>(p, c, std::make_index_sequence<24>{});
  u[n - 2] = fraction<1>(p, c, std::make_index_sequence<16>{});
  u[n - 3] = fraction<2>(p, c, std::make_index_sequence<8>{});
  if constexpr (!Small)
    u[0] = term<3, 0>(p, c);
  return prefix64::combine(p, [&](const auto &s) { return u[s.slot]; });
}

template <bool Small>
RGSM_COMPACT_INLINE round24::Result rounded_bits(const Plan<Small> &p,
                                                 const int *c, int shift) {
  return round24::detail::evaluate(p, c, shift, 0).value;
}

// Counts denote generated terms. These two operations share the
// interval tests, reconstruction and rounding code with the stored tables.
RGSM_COMPACT_INLINE round24::Certificate
certify_reduced_bits(const Reduced &p, const int *c, int shift, u128 radius,
                     q112::Integer *z = nullptr) {
  return round24::detail::evaluate(p, c, shift, radius, z);
}

RGSM_COMPACT_INLINE bool certify_reduced_update(const Reduced &p, const int *c,
                                                int shift, u128 radius,
                                                u64 addend, u64 &word,
                                                q112::Integer &z,
                                                unsigned *terms = nullptr) {
  return round24::update_detail::evaluate(p, c, shift, radius, addend, word, z,
                                          terms);
}
} // namespace rgsm::compact24
#undef RGSM_COMPACT_INLINE
