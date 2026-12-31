// SPDX-License-Identifier: MIT
#include "../integrations/gpu_ozaki/update24.hpp"
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <random>
#include <rgsafemath_exact.hpp>
#include <stdexcept>

namespace q = rgsm::q112;
namespace r = rgsm::round24;
using q::u128;
using q::u64;
namespace {
u64 bits(double x) {
  u64 t;
  std::memcpy(&t, &x, sizeof x);
  return t;
}

void check(u64 c, const q::Integer &z, int shift, u128 rad, u64 target,
           bool certain) {
  u64 word = 0;
  const auto center = r::rounded_update_bits(c, z, shift);
  const auto ok = r::certify_update(c, z, shift, rad, word);
  if (center != target || ok != certain || (ok && word != target))
    throw std::runtime_error("incorrect translated interval");
}

// Deposit signed 32-bit chunks as exact products of two finite doubles.
// The checked shift range keeps both factors representable.
u64 oracle(double c, const q::Integer &z, int shift, u128 radius,
           bool subtract) {
  rgsafemath::ExactAccumulator<2> sum;
  sum.add(c);
  auto term = [&](unsigned x, int i, bool neg) {
    int p = shift + 32 * i;
    int a = p / 2;
    if (a > 992)
      a = 992;
    sum.addProduct(std::ldexp(neg ? -double(x) : double(x), a),
                   std::ldexp(1.0, p - a));
  };
  for (int i = 0; i < 6; ++i)
    term(unsigned(z.word[i / 2] >> (32 * (i & 1))), i, !z.negative);
  for (int i = 0; i < 4; ++i)
    term(unsigned(radius >> (32 * i)), i, subtract);
  return bits(sum.value());
}

int random_cases() {
  std::mt19937_64 g(1933812);
  constexpr int n = 65536;
  for (int i = 0; i < n; ++i) {
    const int shift = int(g() % 4004) - 2148;
    const int limbs = i % 3;
    q::Integer z{{g(), g(), g() & ((u64{1} << 54) - 1)}, bool(g() & 1)};
    for (int j = limbs + 1; j < 3; ++j)
      z.word[j] = 0;
    u64 word = g();
    if (((word >> 52) & 2047) == 2047)
      word ^= u64{1} << 52;
    double c;
    std::memcpy(&c, &word, sizeof c);
    const u128 radius = (u128(g()) << 64) | g();
    check(word, z, shift, radius, oracle(c, z, shift, 0, false),
          oracle(c, z, shift, radius, false) ==
              oracle(c, z, shift, radius, true));
  }
  return n;
}

int file_cases(const char *name) {
  std::ifstream in(name);
  int count = 0;
  while (in >> std::ws && !in.eof()) {
    u64 c, low, high, target;
    bool known;
    int exponent;
    q::Integer z;
    if (!(in >> c >> exponent >> z.negative >> z.word[0] >> z.word[1] >>
          z.word[2] >> low >> high >> target >> known))
      throw std::runtime_error("bad translated input");
    check(c, z, exponent, (u128(high) << 64) | low, target, known);
    ++count;
  }
  if (!in.eof() || !count)
    throw std::runtime_error("missing translated input");
  return count;
}
} // namespace

int main(int argc, char **argv) {
  try {
    if (argc > 2)
      throw std::runtime_error("usage: update24 [vectors]");
    check(bits(1), {{0, u64(0) - (u64{1} << 24), (u64{1} << 48) - 1}, false},
          -176, 0, bits(0x1p-88), true);
    check(bits(-0.), {{0, 0, 0}, false}, -176, 0, 0, true);
    check(bits(1), {{1, 0, 0}, false}, 0, 1, 0, false);
    const int n = random_cases();
    const int m = argc > 1 ? file_cases(argv[1]) : 0;
    std::printf("Checked %d random translations and %d external vectors.\n", n,
                m);
  } catch (const std::exception &e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
  }
}
