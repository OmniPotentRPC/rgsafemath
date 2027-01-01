// SPDX-License-Identifier: MIT
#include "../integrations/gpu_ozaki/wire24.hpp"

#include <array>
#include <climits>
#include <iostream>
#include <random>

namespace w = rgsm::wire24;
namespace q = rgsm::q112;
using Input = std::array<int, 24>;
using w::Message;

static void require(bool test, const char *what) {
  if (!test)
    throw std::logic_error(what);
}

static bool same(const Message &a, const Message &b) {
  return std::memcmp(a.byte, b.byte, sizeof(a.byte)) == 0;
}

// Independent byte arithmetic. No reconstruction or wide multiplication.
static Message modulus() {
  Message p{{1}};
  for (const int m : q::moduli) {
    unsigned carry = 0;
    for (auto &x : p.byte) {
      carry += unsigned(m) * x;
      x = std::uint8_t(carry);
      carry >>= 8;
    }
    require(!carry, "word overflow");
  }
  return p;
}

static unsigned remainder(const Message &z, unsigned m) {
  unsigned v = 0;
  for (int i = 22; i >= 0; --i)
    v = (256 * v + z.byte[i]) % m;
  return v;
}

static void endpoints(const w::Codec &codec) {
  Message p = modulus(), last = p;
  for (auto &b : last.byte)
    if (b-- != 0)
      break;
  Message zero{}, one{{1}}, half{};
  for (int i = 0; i < 23; ++i)
    half.byte[i] = std::uint8_t((p.byte[i] >> 1) |
                                (i == 22 ? 0 : int(p.byte[i + 1]) << 7));
  require(!codec.valid(p) && codec.valid(last), "range");
  require(same(codec.combine(last, one), zero), "wrap");
  require(same(codec.combine(half, half), zero), "half plus half");
  require(same(codec.combine(last, half), codec.combine(half, last)), "commute");
  q::Integer z{};
  require(codec.decode(half, z) && !z.negative, "positive half");
  require(codec.decode(codec.combine(half, one), z) && z.negative, "negative side");
  require(codec.decode(last, z) && z.negative && z.word[0] == 1 && !z.word[1] &&
              !z.word[2],
          "negative one");
  require(!codec.decode(p, z) && z.negative && z.word[0] == 1, "failed decode");
  q::u64 bits = 37;
  require(!codec.rounded_bits(p, 0, bits) && bits == 37, "failed round");
  require(codec.rounded_bits(last, INT_MIN, bits) && bits == (q::u64(1) << 63),
          "negative underflow");
  require(codec.rounded_bits(one, INT_MAX, bits) && bits == (q::u64(2047) << 52),
          "positive overflow");
  Message bad{};
  bad.byte[22] = 128;
  require(!codec.valid(bad) && same(codec.combine(one, bad), bad) &&
              same(codec.combine(p, one), bad),
          "invalid propagation");
  for (int i = 0; i < 24; ++i) {
    const int m = q::moduli[i];
    Input c{};
    for (int d : {INT_MIN, -(m / 2) - 1, (m + 1) / 2, INT_MAX}) {
      c[i] = d;
      require(!codec.valid(codec.encode(c.data())), "invalid input accepted");
    }
    for (int d = -(m / 2); d <= (m - 1) / 2; ++d) {
      c[i] = d;
      const auto u = codec.encode(c.data());
      require(codec.valid(u) && int(remainder(u, m)) == (d + m) % m,
              "single channel");
    }
  }
  for (int i = 0; i < 8; ++i) {
    Message words[8]{};
    w::Block block{};
    words[i] = p;
    require(!codec.pack(words, block), "invalid block input");
    for (auto v : block.byte)
      require(v == 0, "modified pack output");
    for (int j = 0; j < 183; ++j)
      block.byte[j] = words[j / 23].byte[j % 23];
    if (i == 7)
      for (int j = 0; j < 7; ++j)
        block.byte[23 * j + 22] |= std::uint8_t(((p.byte[22] >> j) & 1) << 7);
    for (auto &m : words)
      m = one;
    require(!codec.unpack(block, words), "invalid packed word");
    for (const auto &m : words)
      require(same(m, one), "modified unpack output");
  }
}

int main() {
  const w::Codec codec;
  endpoints(codec);
  std::mt19937_64 gen(735);
  for (int j = 0; j < 10000; ++j) {
    Message v[8], out[8];
    Input sums{};
    for (auto &m : v) {
      Input c{};
      for (int i = 0; i < 24; ++i) {
        int n = q::moduli[i];
        c[i] = int(gen() % n) - n / 2;
        sums[i] += c[i];
      }
      m = codec.encode(c.data());
      require(codec.valid(m), "invalid encoding");
      for (int i = 0; i < 24; ++i) {
        int n = q::moduli[i];
        require(int(remainder(m, n)) == (c[i] + n) % n, "wrong residue");
      }
    }
    w::Block block;
    require(codec.pack(v, block) && codec.unpack(block, out), "batch");
    Message total{};
    for (int i = 0; i < 8; ++i) {
      require(same(v[i], out[i]), "batch order");
      total = codec.combine(total, v[i]);
    }
    for (int n = 8; n > 1; n /= 2)
      for (int i = 0; i < n / 2; ++i)
        out[i] = codec.combine(out[2 * i + 1], out[2 * i]);
    require(same(total, out[0]) && codec.valid(total), "reduction tree");
    for (int i = 0; i < 24; ++i) {
      int n = q::moduli[i];
      require(int(remainder(total, n)) == (sums[i] % n + n) % n, "sum");
    }
  }
  std::cout << "80000 messages and 10000 reductions passed\n";
}
