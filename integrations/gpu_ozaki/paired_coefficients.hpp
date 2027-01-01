// SPDX-License-Identifier: MIT
// Generate the two nearest table sums without indexing memory by residue.
#pragma once

#include "guarded.hpp"
#include "paired24.hpp"

namespace rgsm::paired24 {
template <Method M> class Coefficients {
  static_assert(Plan<M>::table, "choose Table96 or Table98");
  static constexpr int limbs = (Plan<M>::bits + 31) / 32;

  struct Payload {
    std::uint32_t word[36][limbs];
    std::int16_t slope[36];
  } data_{};
  u128 d_ = 1, r_ = 1;
  u128 first_ = 0, second_ = 0;
  q112::Wide product_{}, half_{};

  void encode(int slot, int m, int inverse) {
    const u128 exact = scale * inverse;
    u128 w = (exact + m / 2) / m;
    const int delta = int(__int128(exact) - __int128(w * m));
    data_.slope[slot] = guarded::encode(delta, m);
    for (auto &part : data_.word[slot]) {
      part = std::uint32_t(w);
      w >>= 32;
    }
  }

  u128 contribution(int slot, int c) const {
    u128 w = 0;
    for (int i = limbs; i; --i)
      w = (w << 32) | data_.word[slot][i - 1];
    // The bias permits a nonnegative shift for either sign of c.
    return u128(c) * w + guarded::biased(c, data_.slope[slot]) - 64;
  }

public:
  static constexpr int bits = Plan<M>::bits;
  static constexpr u128 scale = Plan<M>::scale;
  static constexpr std::size_t payload_bytes = sizeof(Payload);

  Coefficients() {
    for (int j = 0; j < 24; ++j) {
      const int m = detail::modulus<M>(j);
      (j < 12 ? d_ : r_) *= m;
      encode(j, m, detail::inverse<M>(j, 24));
      if (j < 12)
        encode(j + 24, m, detail::inverse<M>(j, 12));
    }
    product_ = q112::multiply(d_, r_);
    half_ = {(product_.lo >> 1) | (product_.hi << 127), product_.hi >> 1};
    for (int j = 0; j < 24; ++j) {
      const int m = detail::modulus<M>(j);
      if (m == 256)
        continue;
      // The shared digit defect is integral. Subtracting the prefix
      // defect rounds r times the full defect to the nearest integer.
      if (j < 12)
        first_ += (d_ * (m / 2) + m / 2) / m;
      second_ += (r_ * (m / 2) + m / 2) / m;
    }
    if (2 * first_ >= scale || 2 * second_ >= scale)
      throw std::logic_error("uncertified pair of table sums");
  }

  u128 first_bound() const { return first_; }
  u128 second_bound() const { return second_; }

  // Align the low bits to the common 112-bit digit arithmetic.
  q112::Sum fractions(const int *input) const {
    if (!input)
      throw std::invalid_argument("missing centered residues");
    u128 full = 0, low = 0;
    for (int j = 0; j < 24; ++j) {
      const int c = input[detail::source<M>(j)];
      const int m = detail::modulus<M>(j);
      if (c < -m / 2 || c >= m - m / 2)
        throw std::out_of_range("uncentered table index");
      full += contribution(j, c);
      if (j < 12)
        low += contribution(j + 24, c);
    }
    constexpr int pad = 112 - bits;
    return {(full & (scale - 1)) << pad, (low & (scale - 1)) << pad};
  }

  q112::Integer recover(const int *input) const {
    q112::Plan base{};
    base.d = d_;
    base.r = r_;
    base.p = product_;
    base.half = half_;
    return fractions(input).recover(base);
  }
};
} // namespace rgsm::paired24
