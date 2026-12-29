// SPDX-License-Identifier: MIT
// Two fractions over the 24 byte moduli. Both orders read the input in
// q112::moduli order and round the two mixed-radix digits only once.
#pragma once

#include "q112_recovery.hpp"

#include <array>
#include <type_traits>
#include <utility>
#include <vector>

namespace rgsm::paired24 {
using q112::u128;
enum class Method { Linear104, Linear101, Table98, Table96 };

template <Method M> struct Plan {
  static constexpr int bits = M == Method::Linear104   ? 104
                              : M == Method::Linear101 ? 101
                              : M == Method::Table98   ? 98
                                                       : 96;
  static constexpr bool table = M == Method::Table98 || M == Method::Table96;
  static constexpr u128 scale = u128{1} << bits;
  struct Entry {
    std::uint32_t part[(bits + 31) / 32];
    explicit Entry(u128 v) {
      v &= scale - 1;
      for (auto &x : part) {
        x = std::uint32_t(v);
        v >>= 32;
      }
    }
    u128 value() const {
      u128 v = 0;
      for (int i = (bits + 31) / 32; i; --i)
        v = (v << 32) | part[i - 1];
      return v;
    }
  };

  u128 d, r;
  q112::Wide product, half;
  u128 first_bound, second_bound;
  int offset[24];
  std::conditional_t<table, std::vector<Entry>, std::array<u128, 36>> data;
};

namespace detail {
template <Method M> constexpr int source(int j) {
  if constexpr (M == Method::Linear101) {
    constexpr int order[] = {0, 1, 2, 3, 4,  5,  15, 19, 20, 21, 22, 23,
                             6, 7, 8, 9, 10, 11, 12, 13, 14, 16, 17, 18};
    return order[j];
  }
  if constexpr (M == Method::Table96)
    return (2 * j) % 24 + j / 12;
  return j;
}

template <Method M> constexpr int modulus(int j) {
  return q112::moduli[source<M>(j)];
}

template <Method M> int inverse(int j, int n) {
  const int m = modulus<M>(j);
  int a = 1;
  for (int i = 0; i < n; ++i)
    if (i != j)
      a = (a * modulus<M>(i)) % m;
  for (int v = 1; v < m; ++v)
    if ((v * a) % m == 1)
      return v;
  throw std::logic_error("non-coprime byte moduli");
}

inline u128 magnitude(__int128 a, int m) {
  if (a % m)
    throw std::logic_error("nonintegral digit defect");
  return u128(a < 0 ? -a : a) / m;
}
} // namespace detail

template <Method M> inline Plan<M> make_plan() {
  using P = Plan<M>;
  P p{};
  p.d = p.r = 1;
  int cells = 0;
  for (int j = 0; j < 24; ++j) {
    const int m = detail::modulus<M>(j);
    (j < 12 ? p.d : p.r) *= m;
    if constexpr (P::table)
      cells += (1 + m / 2) * (j < 12 ? 2 : 1);
  }
  if constexpr (P::table)
    p.data.reserve(cells);
  p.product = q112::multiply(p.d, p.r);
  p.half = {(p.product.lo >> 1) | (p.product.hi << 127), p.product.hi >> 1};
  for (int j = 0; j < 24; ++j) {
    int m = detail::modulus<M>(j);
    u128 full = P::scale * detail::inverse<M>(j, 24);
    u128 low = j < 12 ? P::scale * detail::inverse<M>(j, 12) : 0;
    u128 peak1 = 0, peak2 = 0;
    if constexpr (P::table)
      p.offset[j] = int(p.data.size());

    // Rounding is odd: a dyadic weight is exact, and odd denominators
    // exclude a tie. A table therefore stores only nonnegative magnitudes.
    const int begin = P::table ? 0 : 1, end = P::table ? m / 2 : 1;
    for (int c = begin; c <= end; ++c) {
      u128 a = (c * full + m / 2) / m;
      u128 b = (c * low + m / 2) / m;
      if constexpr (P::table) {
        p.data.emplace_back(a);
        if (j < 12)
          p.data.emplace_back(b);
      } else {
        p.data[j] = a;
        if (j < 12)
          p.data[j + 24] = b;
      }
      // Both defects are at most 128. Combine their signs before
      // taking the maximum for this residue.
      const __int128 ea = __int128(m * a) - __int128(c * full);
      const __int128 eb = __int128(m * b) - __int128(c * low);
      u128 x = detail::magnitude(__int128(p.d) * eb, m);
      u128 y = detail::magnitude(__int128(p.r) * ea - eb, m);
      if (x > peak1)
        peak1 = x;
      if (y > peak2)
        peak2 = y;
    }
    p.first_bound += peak1 * (P::table ? 1 : m / 2);
    p.second_bound += peak2 * (P::table ? 1 : m / 2);
  }
  if (2 * p.first_bound >= P::scale || 2 * p.second_bound >= P::scale)
    throw std::logic_error("uncertified pair of fractions");
  return p;
}

namespace detail {
// Restore the sign in unsigned arithmetic. An all-ones mask complements
// the magnitude and adds one, also for the residue -128 modulo 256.
struct RestoreSign {
  u128 operator()(u128 x, int c) const {
    const u128 mask = u128{0} - u128(c < 0);
    return (x ^ mask) - mask;
  }
};

template <int J, Method M, class Sign>
inline void add(const Plan<M> &p, const int *input, u128 &full, u128 &low,
                Sign sign) {
  const int c = input[source<M>(J)];
  if constexpr (Plan<M>::table) {
    // Fold the sign after reading the stored magnitude.
    constexpr int m = modulus<M>(J);
    if (c < -m / 2 || c >= m - m / 2)
      throw std::out_of_range("uncentered table index");
    const int start = p.offset[J] + (c < 0 ? -c : c) * (J < 12 ? 2 : 1);
    const u128 a = p.data[start].value();
    full += sign(a, c);
    if constexpr (J < 12) {
      const u128 b = p.data[start + 1].value();
      low += sign(b, c);
    }
  } else {
    full += u128(c) * p.data[J];
    if constexpr (J < 12)
      low += u128(c) * p.data[J + 24];
  }
}

template <Method M, class Sign, std::size_t... J>
inline q112::Integer evaluate(const Plan<M> &p, const int *input, Sign sign,
                              std::index_sequence<J...>) {
  u128 full = 0, low = 0;
  (add<int(J)>(p, input, full, low, sign), ...);
  // Align the fractions with the digit arithmetic in Sum::recover.
  // The inserted zero bits do not change either fraction.
  constexpr int pad = 112 - Plan<M>::bits;
  q112::Plan base{};
  base.d = p.d;
  base.r = p.r;
  base.p = p.product;
  base.half = p.half;
  return q112::Sum{full << pad, low << pad}.recover(base);
}
} // namespace detail

// Supply one centered value per modulus in the original byte order.
template <Method M>
inline q112::Integer recover(const Plan<M> &p, const int *input) {
  return detail::evaluate(p, input, detail::RestoreSign{},
                          std::make_index_sequence<24>{});
}
} // namespace rgsm::paired24
