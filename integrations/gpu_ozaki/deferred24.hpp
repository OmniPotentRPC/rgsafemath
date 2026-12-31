// SPDX-License-Identifier: MIT
// Certify both words of a deferred dot before the query is known.
#pragma once

#include "deferred_dot.hpp"
#include "scaled_dot24.hpp"
#include <optional>

namespace rgsm::round24 {
struct Stored {
  DeferredDot record;
  unsigned lookups;
  Decision decision;
  std::size_t examined;
};

namespace detail {
// A given record has an interval as its preimage. Equality of both
// endpoint codes therefore certifies every later query. Decline the
// test if a bound cannot be deposited exactly in the product grid.
inline std::optional<DeferredDot> record_interval(const q112::Integer &lo,
                                                  const q112::Integer &hi,
                                                  int shift, u128 radius) {
  Accumulator a, b;
  if (!accumulate_grid<false>(update_detail::offset(lo, radius, false), shift,
                              nullptr, 0, 0.0, a) ||
      !accumulate_grid<false>(update_detail::offset(hi, radius, true), shift,
                              nullptr, 0, 0.0, b))
    return std::nullopt;
  const DeferredDot left(a), right(b);
  if (left.words() != right.words())
    return std::nullopt;
  return left;
}
} // namespace detail

// Use the same channel order and signed sums as finish(). There is no
// query here. The first sum alone cannot decide a record on the test
// binade, so read the first two sums together.
inline Stored finish_deferred(const range24::TableView &plan, const Row &x,
                              const Row &y, const int *sums) {
  if (!plan.entries || !sums || x.size() != y.size())
    throw std::invalid_argument("invalid dot plan, sums or dimensions");
  int c[24];
  for (int r = 0; r < 24; ++r)
    c[r] = detail::centered(sums[r], q112::moduli[r]);

  const int shift = -x.scale() - y.scale();
  const auto radius = input_radius(x, y);
  u64 u[3]{};
  u[2] = detail::fraction<0>(plan, c, std::make_index_sequence<24>{});
  u[1] = detail::fraction<1>(plan, c, std::make_index_sequence<16>{});
  q112::Integer lo, hi;
  if (detail::second_bounds(plan, u[2], u[1], lo, hi))
    if (const auto record = detail::record_interval(lo, hi, shift, radius))
      return {*record, 40, Decision::enclosure, 0};

  u[0] = detail::fraction<2>(plan, c, std::make_index_sequence<8>{});
  const auto z =
      prefix64::combine(plan, [&](const auto &s) { return u[s.slot]; });
  if (const auto record = detail::record_interval(z, z, shift, radius))
    return {*record, 48, Decision::enclosure, 0};

  std::size_t count = 0;
  const auto tighter = detail::coordinate_radius(x, y, count);
  if (tighter < radius)
    if (const auto record = detail::record_interval(z, z, shift, tighter))
      return {*record, 48, Decision::coordinate_bound, count};

  if (2 * count + 6 < x.size()) {
    const auto changes = detail::changed_pairs(x, y, count);
    detail::Accumulator sum;
    if (detail::accumulate_grid<false>(z, shift, changes.data(), count, 0, sum))
      return {DeferredDot(sum), 48, Decision::correction, count};
  }
  detail::Accumulator sum;
  for (std::size_t i = 0; i < x.size(); ++i)
    sum.addProduct(x.original()[i], y.original()[i]);
  return {DeferredDot(sum), 48, Decision::exact, count};
}

inline Stored defer(const range24::TableView &plan, const Row &x,
                    const Row &y) {
  if (x.size() != y.size())
    throw std::invalid_argument("different dot lengths");
  int sums[24]{};
  for (int r = 0; r < 24; ++r)
    for (std::size_t i = 0; i < x.size(); ++i)
      sums[r] += int(x.channel(r)[i]) * y.channel(r)[i];
  return finish_deferred(plan, x, y, sums);
}
} // namespace rgsm::round24
