// SPDX-License-Identifier: MIT
// A fixed-width reduction state for the full 24-channel modulus product.
#pragma once

#include "q112_recovery.hpp"

namespace rgsm::wire24 {
struct Message {
  std::uint8_t byte[23];
};

// Eight 183-bit messages. The high seven bits of the last word occupy
// the spare bits of the first seven words, in order of increasing weight.
struct Block {
  std::uint8_t byte[183];
};
static_assert(sizeof(Message) == 23 && sizeof(Block) == 183);

class Codec {
  using Wide = q112::Wide;
  using u128 = q112::u128;
  using u64 = q112::u64;
  const q112::Plan plan_ = q112::make_plan(24);

  static bool less(Wide a, Wide b) {
    return a.hi < b.hi || (a.hi == b.hi && a.lo < b.lo);
  }

  static Wide read(const Message &m) {
    Wide v{};
    for (int i = 0; i < 16; ++i)
      v.lo |= u128(m.byte[i]) << (8 * i);
    for (int i = 16; i < 23; ++i)
      v.hi |= u128(m.byte[i]) << (8 * (i - 16));
    return v;
  }

  static Message write(Wide v) {
    Message m{};
    for (int i = 0; i < 16; ++i)
      m.byte[i] = std::uint8_t(v.lo >> (8 * i));
    for (int i = 16; i < 23; ++i)
      m.byte[i] = std::uint8_t(v.hi >> (8 * (i - 16)));
    return m;
  }

  static Message invalid() {
    Message m{};
    m.byte[22] = 128;
    return m;
  }

public:
  // A valid message contains the least nonnegative representative in
  // little-endian order. The all-zero message is the additive identity.
  bool valid(const Message &m) const { return less(read(m), plan_.p); }

  // Inputs must be centered in q112::moduli order, with -128 for 128 mod 256.
  Message encode(const int *c) const {
    q112::Sum sum{};
    for (int i = 0; i < 24; ++i) {
      const int m = q112::moduli[i];
      if (c[i] < -(m / 2) || c[i] > (m - 1) / 2)
        return invalid();
      sum.append(plan_, i, c[i]);
    }
    const auto v = sum.recover(plan_);
    const Wide a{u128(v.word[0]) | (u128(v.word[1]) << 64), v.word[2]};
    return write(v.negative ? q112::subtract(plan_.p, a) : a);
  }

  // Sum modulo P. Both operands are below P, so one subtraction suffices.
  // Every malformed message maps to the same absorbing error state.
  Message combine(const Message &a, const Message &b) const {
    const auto x = read(a), y = read(b);
    if (!less(x, plan_.p) || !less(y, plan_.p))
      return invalid();
    auto z = q112::add(x, y.lo);
    z.hi += y.hi;
    return write(less(z, plan_.p) ? z : q112::subtract(z, plan_.p));
  }

  // Return the representative in (-P/2,P/2]. The caller checks the range
  // of the mathematical result. A failed decode leaves out unchanged.
  bool decode(const Message &m, q112::Integer &out) const {
    auto z = read(m);
    if (!less(z, plan_.p))
      return false;
    const bool negative = less(plan_.half, z);
    if (negative)
      z = q112::subtract(plan_.p, z);
    out = {{u64(z.lo), u64(z.lo >> 64), u64(z.hi)}, negative};
    return true;
  }

  bool rounded_bits(const Message &m, int shift, u64 &out) const {
    q112::Integer z;
    if (!decode(m, z))
      return false;
    out = q112::rounded_bits(z, shift);
    return true;
  }

  // Packing and unpacking reject noncanonical messages without partial output.
  bool pack(const Message (&v)[8], Block &out) const {
    for (const auto &m : v)
      if (!valid(m))
        return false;
    for (int i = 0; i < 183; ++i)
      out.byte[i] = v[i / 23].byte[i % 23];
    for (int j = 0; j < 7; ++j)
      out.byte[23 * j + 22] |= std::uint8_t(((v[7].byte[22] >> j) & 1) << 7);
    return true;
  }

  bool unpack(const Block &b, Message (&out)[8]) const {
    Message v[8]{};
    for (int i = 0; i < 183; ++i)
      v[i / 23].byte[i % 23] = b.byte[i];
    for (int j = 0; j < 7; ++j) {
      v[7].byte[22] |= std::uint8_t((v[j].byte[22] >> 7) << j);
      v[j].byte[22] &= 127;
    }
    for (const auto &m : v)
      if (!valid(m))
        return false;
    for (int i = 0; i < 8; ++i)
      out[i] = v[i];
    return true;
  }
};
} // namespace rgsm::wire24
