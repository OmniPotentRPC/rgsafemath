// SPDX-License-Identifier: MIT
#include "../integrations/gpu_ozaki/compact24.hpp"
#include "../integrations/gpu_ozaki/word187.hpp"
#include <array>
#include <climits>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <random>
#include <type_traits>

namespace q = rgsm::q112;
namespace t = rgsm::lookup64;
namespace c = rgsm::compact24;
namespace r = rgsm::round24;
namespace a = rgsm::range24;
using q::u128;
using q::u64;
using Input = std::array<int, 24>;

static void require(bool ok, const char *message) {
  if (!ok)
    throw std::logic_error(message);
}

static void same(const q::Integer &x, const q::Integer &y) {
  require(x.negative == y.negative, "integer sign");
  for (int j = 0; j < 3; ++j)
    require(x.word[j] == y.word[j], "integer word");
}

static void slopes() {
  long long count = 0;
  for (int m = 3; m < 256; m += 2)
    for (int d = -m / 2; d <= m / 2; ++d) {
      const int k = rgsm::guarded::encode(d, m);
      for (int i = -m / 2; i <= m / 2; ++i) {
        const int val = int(rgsm::guarded::biased(i, k)) - 64;
        require(2 * std::abs(m * val - i * d) < m, "rounded correction");
        require(std::abs(k * i - 16384 * val) < 8192, "open interval");
        ++count;
      }
    }
  for (int m : {2, 4, 8, 16, 32, 64, 128, 256})
    require(rgsm::guarded::encode(0, m) == 0, "dyadic term");
  std::cout << count << " odd modulus corrections\n";
}

// Sweep one residue at a time with the others zero. This isolates
// every contribution, including the byte under both interpretations.
template <int Depth, int I, class Stored, bool Small>
static void column(const Stored &p, const c::Plan<Small> &plan) {
  int z[24]{};
  constexpr int j = Small ? a::detail::source(I) : t::detail::index24(I);
  int m = q::moduli[j];
  for (int v = -m / 2; v < m - m / 2; ++v) {
    z[j] = v;
    require(r::detail::term<Depth, I>(p, z) == c::term<Depth, I>(plan, z),
            "raw table entry");
  }
  if constexpr (I > 0)
    column<Depth, I - 1>(p, plan);
}

template <class Stored, bool Small>
static void columns(const Stored &p, const c::Plan<Small> &plan) {
  column<0, 23>(p, plan);
  column<1, 15>(p, plan);
  column<2, 7>(p, plan);
  if constexpr (!Small)
    column<3, 0>(p, plan);
}

static const rgsm::word187::Coefficients single;

static void check(Input x, int shift, u128 radius, u64 addend) {
  static const auto full =
      t::make_plan24<t::Order::Reordered, t::Storage::ByResidue>();
  static const auto small = a::make_plan();
  static const auto u = t::view(full, full.entries.data());
  static const auto v = a::view(small, small.entries.data());
  static const auto p = c::make_full();
  static const auto h = c::make_reduced();
  auto z = x.data();
  same(t::recover(u, z), c::recover(p, z));
  same(a::recover_reduced(v, z), c::recover(h, z));
  auto s = r::rounded_bits(u, z, shift), t1 = c::rounded_bits(p, z, shift);
  require(s.bits == t1.bits && s.lookups == t1.lookups, "full adaptive");
  require(single.rounded_bits(z, shift) == s.bits, "single word");
  q::Integer y1{}, y2{};
  auto low = r::certify_reduced_bits(v, z, shift, radius, &y1);
  auto high = c::certify_reduced_bits(h, z, shift, radius, &y2);
  require(low.value.bits == high.value.bits &&
              low.value.lookups == high.value.lookups &&
              low.certain == high.certain,
          "reduced certificate");
  if (!low.certain)
    same(y1, y2);
  u64 b1 = 0, b2 = 0;
  unsigned n1 = 0, n2 = 0;
  bool a1 = r::certify_reduced_update(v, z, shift, radius, addend, b1, y1, &n1);
  bool a2 = c::certify_reduced_update(h, z, shift, radius, addend, b2, y2, &n2);
  require(a1 == a2 && n1 == n2, "translated certificate");
  if (a1)
    require(b1 == b2, "translated word");
  else
    same(y1, y2);
}
static void vectors(const char *path) {
  std::ifstream in(path);
  require(bool(in), "open input");
  int n, count = 0;
  while (in >> n) {
    int shift = 0;
    q::Integer z{};
    u64 bits = 0;
    in >> shift >> z.negative >> z.word[0] >> z.word[1] >> z.word[2] >> bits;
    Input x{};
    for (int &v : x)
      in >> v;
    require(bool(in) && n == 24, "vector format");
    require(single.rounded_bits(x.data(), shift) == bits, "reference word");
    check(x, shift, 1, bits & ~(u64{1} << 52));
    ++count;
  }
  require(in.eof() && count, "input length");
  std::cout << count << " scaled words\n";
}

int main(int argc, char **argv) {
  static_assert(std::is_trivially_copyable_v<c::Full> &&
                std::is_trivially_copyable_v<c::Reduced>);
  static_assert(std::is_trivially_copyable_v<rgsm::word187::Coefficients>);
  slopes();
  const auto full =
      t::make_plan24<t::Order::Reordered, t::Storage::ByResidue>();
  const auto small = a::make_plan();
  columns(t::view(full, full.entries.data()), c::make_full());
  columns(a::view(small, small.entries.data()), c::make_reduced());
  std::cout << sizeof(c::Full) << " " << sizeof(c::Reduced) << " "
            << sizeof(single) << " bytes for full, reduced and one sum\n";
  std::cout << full.entries.size() * 8 << " " << small.entries.size() * 8
            << " bytes of entries\n";
  Input x{};
  for (int i = 0; i < 24; ++i) {
    int m = q::moduli[i];
    for (int v : {INT_MIN, -m / 2 - 1, m - m / 2, INT_MAX}) {
      x[i] = v;
      u64 b = 17;
      require(!single.try_rounded_bits(x.data(), 0, b) && b == 17,
              "invalid residue");
    }
    x[i] = 0;
  }
  std::mt19937_64 gen(614187);
  for (int i = 0; i < 32768; ++i) {
    for (int j = 0; j < 24; ++j)
      x[j] = int(gen() % q::moduli[j]) - q::moduli[j] / 2;
    const u128 radius = i % 3 == 0   ? 0
                        : i % 3 == 1 ? u128{1} << 98
                                     : u128(gen());
    int shift = int(gen() % 4213) - 2324;
    check(x, shift, radius, gen() & ~(u64{1} << 52));
  }
  for (int i = 1; i < argc; ++i)
    vectors(argv[i]);
}
