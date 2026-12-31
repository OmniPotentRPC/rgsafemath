// SPDX-License-Identifier: MIT
// Host completion for a sparse set of rounded input pairs.
#pragma once

#include "round24.hpp"
#include <rgsafemath_exact.hpp>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>

namespace rgsm::round24 {
// All four entries are finite binary64 numbers in the original units.
// The last two are the quantized inputs after undoing the input scales.
struct Change {
  double x, y, grid_x, grid_y;
};

namespace detail {
// Supply each coordinate where either input changed exactly once.
// Z * 2^shift must equal the exact dot product of the grid inputs.
// If a limb cannot be represented as a product of finite binary64
// numbers, return false and discard the partial sum. Supply an
// empty accumulator. No floating-point product is rounded here.
template <bool subtract>
inline bool accumulate_grid(const q112::Integer &z, int shift,
                            const Change *changes, std::size_t count,
                            double entry,
                            rgsafemath::ExactAccumulator<2> &sum) {
  if ((!changes && count) || count > 131071)
    return false;
  if constexpr (subtract) {
    if (!std::isfinite(entry))
      return false;
    sum.add(entry);
  }
  for (int j = 0; j < 6; ++j) {
    const auto part = std::uint32_t(z.word[j / 2] >> (32 * (j % 2)));
    if (!part)
      continue;
    const int zeros = __builtin_ctz(part);
    const u64 odd = part >> zeros;
    const std::int64_t e = std::int64_t(shift) + 32 * j + zeros;
    // The factors are odd * 2^a and 2^b. Test the low bit and the
    // high bit before narrowing any exponent to int.
    if (e < -2148 || e + (63 - __builtin_clzll(odd)) > 2046)
      return false;
    const int b = e < -1074 ? -1074 : (e > 1023 ? 1023 : int(e));
    const int a = int(e) - b;
    sum.addProduct(q112::rounded({{odd, 0, 0}, z.negative != subtract}, a),
                   q112::rounded({{1, 0, 0}, false}, b));
  }
  for (std::size_t i = 0; i < count; ++i) {
    const auto &p = changes[i];
    if (!std::isfinite(p.x) || !std::isfinite(p.y) ||
        !std::isfinite(p.grid_x) || !std::isfinite(p.grid_y))
      return false;
    sum.addProduct(subtract ? p.grid_x : -p.grid_x, p.grid_y);
    sum.addProduct(subtract ? -p.x : p.x, p.y);
  }
  return true;
}

template <bool subtract>
inline bool replace_grid(const q112::Integer &z, int shift,
                         const Change *changes, std::size_t count, double entry,
                         u64 &bits) {
  rgsafemath::ExactAccumulator<2> sum;
  if (!accumulate_grid<subtract>(z, shift, changes, count, entry, sum))
    return false;
  const double result = sum.value();
  std::memcpy(&bits, &result, sizeof(bits));
  return true;
}
} // namespace detail

// Round the corrected dot once. Each changed pair occurs exactly once.
inline bool complete_changed(const q112::Integer &z, int shift,
                             const Change *changes, std::size_t count,
                             u64 &bits) {
  return detail::replace_grid<false>(z, shift, changes, count, 0.0, bits);
}

// Include the finite matrix entry in the same exact sum as the
// negated dot. A false result leaves bits unchanged.
inline bool complete_changed_update(const q112::Integer &z, int shift,
                                    const Change *changes, std::size_t count,
                                    double entry, u64 &bits) {
  return detail::replace_grid<true>(z, shift, changes, count, entry, bits);
}
} // namespace rgsm::round24
