// SPDX-License-Identifier: MIT
// Store RN(D) and the two updates at its finite numerical neighbors.
#pragma once

#include "deferred_dot.hpp"
#include <array>
#include <cstdint>
#include <cstring>
#include <stdexcept>

namespace rgsm::round24 {

class AdjacentDot {
  static constexpr u64 sign = u64{1} << 63;
  static constexpr u64 unit = u64{1} << 52;
  static constexpr u64 largest = 2047 * unit - 1;

  u64 center_, rank_;

  static double number(u64 bits) {
    double x;
    std::memcpy(&x, &bits, sizeof x);
    return x;
  }

  static u64 word(double x) {
    u64 bits;
    std::memcpy(&bits, &x, sizeof x);
    return bits;
  }

  struct Shape {
    u64 mag;
    bool edge;
    unsigned j;
    u64 q;
    u64 base;
    u64 states;

    // Reflect negative centers. The left gap is h = 2^j least subnormals.
    // The right gap doubles at a power of two above the smallest normal.
    explicit Shape(u64 center) : mag(center & ~sign) {
      if (mag >= largest)
        throw std::domain_error("two finite neighbors required");
      const unsigned e = unsigned(mag >> 52);
      edge = e > 1 && !(mag & (unit - 1));
      j = e > 1 ? e - 1 - unsigned(edge) : 0;
      q = j < 52 ? u64{1} << j : u64(j - 51) * unit; // bits of h
      if (!j) {
        base = mag && !(mag & 1) ? 1 : 0;
        states = edge ? 4 : !mag ? 2 : 1 + 2 * base;
      } else if (j + unsigned(edge) <= 52) {
        base = q / 2;
        states = (edge ? 3 : 2) * base + 1;
      } else if (edge) {
        base = (j > 52 ? 5 : 3) * unit / 4;
        states = base + unit + 1;
      } else {
        base = 3 * unit / 2;
        states = 2 * base + 1;
      }
    }

    // Rank the answer pair by increasing reflected dot. At coincident
    // midpoint crossings a single answer already locates the pair.
    u64 encode(u64 left, u64 right) const {
      if (!j)
        return edge ? left + 2 - right : left + base - 1;
      if (j + unsigned(edge) <= 52)
        return left - base;
      if (edge) {
        if (left > q)
          return base + (left - q);
        return base - (q - left) - (right - (q + unit));
      }
      if (left >= q && right <= q)
        return base + (left - q) + (q - right);
      return base - (q - left) - (right - q);
    }

    std::array<u64, 2> decode(u64 rank) const {
      if (!j) {
        if (edge)
          return {rank < 2 ? rank : 2, rank < 3 ? 2u : 1u};
        const u64 left = rank + 1 - base;
        return {left, 2 - left};
      }
      if (j + unsigned(edge) <= 52) {
        const u64 left = rank + base;
        return {left, (edge ? 3 : 2) * q - left};
      }
      if (edge) {
        if (rank >= base) {
          const u64 steps = rank - base;
          return {q + steps, q + unit - steps};
        }
        // On the shorter side the far answer changes at the middle
        // crossing in each group of five (three at minimum normal h).
        const u64 steps = base - rank;
        const u64 period = j > 52 ? 5 : 3;
        const u64 far = (steps + period / 2) / period;
        return {q - (steps - far), q + unit + far};
      }
      const u64 steps = rank < base ? base - rank : rank - base;
      const u64 far = (steps + 1) / 3;
      const u64 small = q - (steps - far);
      const u64 large = q + far;
      if (rank < base)
        return {small, large};
      return {large, small};
    }
  };

  AdjacentDot(u64 center, u64 rank) : center_(center), rank_(rank) {
    if (rank >= Shape(center).states)
      throw std::invalid_argument("invalid adjacent answer rank");
  }

public:
  /// Four records in 472 bits. All multi-byte fields are little endian.
  using Block = std::array<std::uint8_t, 59>;

  /// Compress a general record before the two input rows are discarded
  /// or at any later time. Only the two neighboring queries remain.
  explicit AdjacentDot(const DeferredDot &dot) : center_(word(dot.rounded())) {
    const Shape cell(center_);
    const u64 flip = center_ & sign;
    const u64 prev = cell.mag ? cell.mag - 1 : sign | 1;
    const u64 next = cell.mag + 1;
    const u64 left = word(dot.update(number(prev ^ flip))) & ~sign;
    const u64 right = word(dot.update(number(next ^ flip))) & ~sign;
    rank_ = cell.encode(left, right);
  }

  /// The literal binary64 center followed by its 54-bit conditional rank.
  std::array<u64, 2> words() const { return {center_, rank_}; }

  static AdjacentDot from_words(u64 center, u64 rank) {
    return AdjacentDot(center, rank);
  }

  double rounded() const { return number(center_); }

  /// Return RN(prev(s)-D) then RN(next(s)-D), preserving signed underflow.
  std::array<double, 2> updates() const {
    const auto a = Shape(center_).decode(rank_);
    if (center_ & sign)
      return {number(sign | a[1]), number(a[0])};
    return {number(sign | a[0]), number(a[1])};
  }

  /// The first 56 bytes hold four 14-byte rows. Each row has its center
  /// followed by the low 48 rank bits. The last three bytes concatenate
  /// the four remaining six-bit fields, first row in the low six bits.
  static Block pack(const std::array<AdjacentDot, 4> &records) {
    Block out{};
    unsigned high = 0;
    for (unsigned i = 0; i < 4; ++i) {
      const auto [center, rank] = records[i].words();
      for (unsigned j = 0; j < 8; ++j)
        out[14 * i + j] = std::uint8_t(center >> (8 * j));
      for (unsigned j = 0; j < 6; ++j)
        out[14 * i + 8 + j] = std::uint8_t(rank >> (8 * j));
      high |= unsigned(rank >> 48) << (6 * i);
    }
    for (unsigned i = 0; i < 3; ++i)
      out[56 + i] = std::uint8_t(high >> (8 * i));
    return out;
  }

  static std::array<AdjacentDot, 4> unpack(const Block &bytes) {
    unsigned high = 0;
    for (unsigned i = 0; i < 3; ++i)
      high |= unsigned(bytes[56 + i]) << (8 * i);
    auto read = [&](unsigned i) {
      u64 center = 0, rank = u64((high >> (6 * i)) & 63) << 48;
      for (unsigned j = 0; j < 8; ++j)
        center |= u64(bytes[14 * i + j]) << (8 * j);
      for (unsigned j = 0; j < 6; ++j)
        rank |= u64(bytes[14 * i + 8 + j]) << (8 * j);
      return from_words(center, rank);
    };
    return {read(0), read(1), read(2), read(3)};
  }
};

} // namespace rgsm::round24
