// SPDX-License-Identifier: MIT
// Three rounded fractions for the 24 centered byte residues.
#pragma once

#include "q112_recovery.hpp"

#include <cstddef>
#include <utility>
#include <vector>

namespace rgsm::triple24 {
using q112::u64;
using q112::u128;
enum class Method { Linear72, Linear70, Table67, Table65 };

template <Method M> struct Plan {
  static constexpr bool table = M == Method::Table65 || M == Method::Table67;
  static constexpr int bits = M == Method::Linear72 ? 72
                            : M == Method::Linear70 ? 70
                            : M == Method::Table67  ? 67
                                                    : 65;
  static constexpr u128 scale = u128{1} << bits;
  u64 radix[3];
  u128 bound[3];
  q112::Wide product, half;
  int offset[3][24];
  // Split the entries into a word and a byte to avoid structure padding.
  std::vector<u64> low;
  std::vector<std::uint8_t> high;
};

namespace detail {
// Amount of input modulus i present in the endpoint of stage k.
// The linear chain splits 256 into factors 2, 64 and 2.
template <Method M> constexpr int factor(int k, int i) {
  if (k == 2)
    return q112::moduli[i];
  if constexpr (M == Method::Linear70) {
    if (!i)
      return k == 0 ? 2 : 128;
    if (k == 0) {
      constexpr bool first[] = {
          false, true, false, true, false, false, true, true,
          true, true, false, false, true, false, false, false,
          true, false, false, false, false, false, false, false};
      return first[i] ? q112::moduli[i] : 1;
    }
    return i < 15 || i == 16 ? q112::moduli[i] : 1;
  }
  if constexpr (M == Method::Table65) {
    // Distribute the moduli cyclically and exchange positions 3 and 13.
    const int j = i == 2 ? 12 : i == 12 ? 2 : i;
    return j % 3 <= k ? q112::moduli[i] : 1;
  }
  return i < 8 * (k + 1) ? q112::moduli[i] : 1;
}

template <Method M> int inverse(int k, int i) {
  const int g = factor<M>(k, i);
  int other = 1;
  for (int j = 0; j < 24; ++j)
    if (j != i)
      other = other * factor<M>(k, j) % g;
  for (int w = 1; w < g; ++w)
    if (other * w % g == 1)
      return w;
  throw std::logic_error("non-coprime endpoint");
}
} // namespace detail

template <Method M> Plan<M> make_plan() {
  using P = Plan<M>;
  P p{};
  for (int k = 0; k < 3; ++k) {
    u128 r = 1;
    for (int i = 0; i < 24; ++i) {
      const int g = detail::factor<M>(k, i);
      const int prior = k ? detail::factor<M>(k - 1, i) : 1;
      if (g % prior)
        throw std::logic_error("endpoints are not nested");
      r *= g / prior;
    }
    if (r < 2 || r >= (u128{1} << 64) - 1)
      throw std::logic_error("radix outside word range");
    p.radix[k] = u64(r);
  }
  const u128 d = u128(p.radix[0]) * p.radix[1];
  if (d >= (u128{1} << 127))
    throw std::logic_error("second endpoint exceeds digit workspace");
  p.product = q112::multiply(d, p.radix[2]);
  p.half = {(p.product.lo >> 1) | (p.product.hi << 127), p.product.hi >> 1};

  for (int i = 0; i < 24; ++i) {
    const int m = q112::moduli[i];
    int prior[129]{};
    for (int k = 0; k < 3; ++k) {
      const int g = detail::factor<M>(k, i);
      if (g == 1)
        continue;
      const int w = detail::inverse<M>(k, i);
      p.offset[k][i] = int(p.low.size());
      u128 peak = 0;
      for (int c = P::table ? 0 : 1; c <= (P::table ? m / 2 : 1); ++c) {
        const u128 exact = P::scale * w * c;
        const u128 a = (exact + g / 2) / g;
        const u128 u = a & (P::scale - 1);
        p.low.push_back(u64(u));
        p.high.push_back(std::uint8_t(u >> 64));
        const int err = int(__int128(a * g) - __int128(exact)) * (m / g);
        const __int128 t = __int128(p.radix[k]) * err - prior[c];
        if (t % m)
          throw std::logic_error("nonintegral three-stage defect");
        const u128 v = u128(t < 0 ? -t : t) / m;
        if (v > peak)
          peak = v;
        prior[c] = err;
      }
      p.bound[k] += peak * (P::table ? 1 : m / 2);
    }
  }
  for (auto b : p.bound)
    if (2 * b >= P::scale)
      throw std::logic_error("uncertified three-stage digit");
  return p;
}

namespace detail {
template <int K, int I, Method M>
inline void add(const Plan<M> &p, int c, u128 *sums) {
  if constexpr (factor<M>(K, I) != 1) {
    const int index = p.offset[K][I] + (Plan<M>::table ? (c < 0 ? -c : c) : 0);
    const u128 a = u128(p.high[index]) << 64 | p.low[index];
    if constexpr (Plan<M>::table) {
      const u128 mask = u128{0} - u128(c < 0);
      sums[K] += (a ^ mask) - mask;
    } else {
      sums[K] += u128(c) * a;
    }
  }
}

template <int I, Method M>
inline void append(const Plan<M> &p, int c, u128 *sums) {
  constexpr int m = q112::moduli[I];
  if (c < -m / 2 || c >= m - m / 2)
    throw std::out_of_range("uncentered residue");
  add<0, I>(p, c, sums);
  add<1, I>(p, c, sums);
  add<2, I>(p, c, sums);
}

template <Method M, std::size_t... I>
inline q112::Integer apply(const Plan<M> &p, const int *c,
                           std::index_sequence<I...>) {
  u128 sums[3]{};
  (append<int(I)>(p, c[I], sums), ...);
  u128 previous = 0;
  u64 biased[3];
  for (int k = 0; k < 3; ++k) {
    // Align with the common digit multiplier. The unit bias represents
    // a possible digit -1. The strict bounds exclude all rounding ties.
    const u128 u = (sums[k] & (Plan<M>::scale - 1)) << (112 - Plan<M>::bits);
    const auto v = q112::multiply(p.radix[k], u);
    const u128 shift = q112::unit + q112::unit / 2 - previous;
    biased[k] = u64(q112::floor_scaled(q112::add(v, shift)));
    previous = u;
  }
  const u128 r = p.radix[0], d = r * p.radix[1];
  auto z = q112::add(q112::multiply(d, biased[2]), r * biased[1] + biased[0]);
  z = q112::subtract(z, {d + r + 1, 0});
  if (!(z.hi >> 127) &&
      (z.hi > p.half.hi || (z.hi == p.half.hi && z.lo > p.half.lo)))
    z = q112::subtract(z, p.product);
  const bool negative = (z.hi >> 127) != 0;
  if (negative)
    z = q112::subtract({0, 0}, z);
  return {{u64(z.lo), u64(z.lo >> 64), u64(z.hi)}, negative};
}
} // namespace detail

// The residue order is q112::moduli even when the plan splits a modulus.
template <Method M>
inline q112::Integer recover(const Plan<M> &p, const int *c) {
  return detail::apply(p, c, std::make_index_sequence<24>{});
}
} // namespace rgsm::triple24
