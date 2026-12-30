// SPDX-License-Identifier: MIT
// Specialize the four lookup sums to all 24 byte moduli. The two layouts
// store identical words, either by stage or by the residue that selects them.
#pragma once

#include "lookup64.hpp"

#include <utility>

#if defined(__CUDACC__) || defined(__HIPCC__)
#define RGSM_LOOKUP_INLINE __host__ __device__ __forceinline__
#else
#define RGSM_LOOKUP_INLINE inline
#endif

namespace rgsm::lookup64 {
enum class Order { Given, Reordered };
enum class Storage { ByStage, ByResidue };

template <Order O, Storage S> struct Layout24 {
  struct Digit {
    u64 ratio;
    int slot;
  };
  static constexpr int size = 4;
  Digit stage[size];
  q112::Wide product, half;
  int offset[24][S == Storage::ByStage ? size : 1];
};

template <Order O, Storage S> struct Plan24 : Layout24<O, S> {
  std::vector<u64> entries;
};

// The borrowed array has the same order and length as the owning plan.
// Its address may refer to a separate copy in device memory.
template <Order O, Storage S> struct View24 : Layout24<O, S> {
  const u64 *entries;
};

template <Order O, Storage S>
inline View24<O, S> view(const Plan24<O, S> &p, const u64 *entries) {
  return {static_cast<const Layout24<O, S> &>(p), entries};
}

namespace detail {
template <Order O> constexpr int source(int r) {
  return O == Order::Given ? r : index24(r);
}

template <Order O> constexpr int first(int r) {
  if (r < (O == Order::Given ? 2 : 1))
    return 0;
  if (r < (O == Order::Given ? 9 : 8))
    return 1;
  return r < 16 ? 2 : 3;
}
} // namespace detail

// Take the checked, rounded entries from the general table builder. With
// residue storage, a single address gives all terms for one input residue.
template <Order O, Storage S> inline Plan24<O, S> make_plan24() {
  Plan raw;
  if constexpr (O == Order::Given)
    raw = make_plan(24);
  else
    raw = make_reordered24().table;
  Plan24<O, S> p{};
  if (raw.size != p.size)
    throw std::logic_error("unexpected table depth");
  p.product = raw.product;
  p.half = raw.half;
  for (int k = 0; k < p.size; ++k)
    p.stage[k] = {raw.stage[k].ratio, k};
  if constexpr (S == Storage::ByResidue)
    p.entries.reserve(raw.entries.size());

  for (int r = 0; r < 24; ++r) {
    const int first = detail::first<O>(r);
    for (int k = 0; k < p.size; ++k)
      if ((k >= first) != (r < raw.stage[k].count))
        throw std::logic_error("unexpected table support");
    if constexpr (S == Storage::ByStage) {
      for (int k = first; k < p.size; ++k)
        p.offset[r][k] = raw.stage[k].start[r];
    } else {
      const int m = q112::moduli[detail::source<O>(r)];
      p.offset[r][0] = int(p.entries.size()) + (m / 2) * (p.size - first);
      for (int c = -m / 2; c < m - m / 2; ++c)
        for (int k = first; k < p.size; ++k)
          p.entries.push_back(raw.entries[raw.stage[k].start[r] + c]);
    }
  }
  if constexpr (S == Storage::ByStage)
    p.entries = std::move(raw.entries);
  return p;
}

namespace detail {
template <int R, Order O> inline constexpr int first_stage = first<O>(R);
template <int R, Order O> inline constexpr int channel = source<O>(R);
template <int R, Order O, Storage S>
RGSM_LOOKUP_INLINE void append(const Layout24<O, S> &p, const u64 *words,
                               const int *c, u64 (&sums)[4]) {
  constexpr int k0 = first_stage<R, O>;
  const int v = c[channel<R, O>];
  if constexpr (S == Storage::ByStage) {
    for (int k = k0; k < p.size; ++k)
      sums[k] += words[p.offset[R][k] + v];
  } else {
    const int base = p.offset[R][0] + v * (p.size - k0);
    for (int k = k0; k < p.size; ++k)
      sums[k] += words[base + k - k0];
  }
}

template <Order O, Storage S, std::size_t... R>
RGSM_LOOKUP_INLINE q112::Integer evaluate(const Layout24<O, S> &p,
                                          const u64 *words, const int *c,
                                          std::index_sequence<R...>) {
  u64 sums[4]{};
  (append<int(R)>(p, words, c, sums), ...);
  return prefix64::combine(p, [&](const auto &d) { return sums[d.slot]; });
}
} // namespace detail

// The input always follows q112::moduli. Resolve all index translations
// at compile time, independently of the choice of storage.
template <Order O, Storage S>
inline q112::Integer recover(const Plan24<O, S> &p, const int *centered) {
  return detail::evaluate(p, p.entries.data(), centered,
                          std::make_index_sequence<24>{});
}

template <Order O, Storage S>
RGSM_LOOKUP_INLINE q112::Integer recover(const View24<O, S> &p,
                                         const int *centered) {
  return detail::evaluate(p, p.entries, centered,
                          std::make_index_sequence<24>{});
}
} // namespace rgsm::lookup64

#undef RGSM_LOOKUP_INLINE
