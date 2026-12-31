// SPDX-License-Identifier: MIT
#include "../integrations/gpu_ozaki/word187.hpp"
#include <array>
#include <climits>
#include <fstream>
#include <iostream>
#include <random>
#include <type_traits>

namespace q = rgsm::q112;
using Table = rgsm::word187::Table;
using Input = std::array<int, 24>;

static void require(bool ok, const char *msg) {
  if (!ok)
    throw std::runtime_error(msg);
}

static void checked_domain(const Table &p) {
  Input c{};
  q::u64 y = 37;
  require(!p.try_rounded_bits(nullptr, 0, y) && y == 37, "null input");
  for (int i = 0; i < 24; ++i) {
    int m = q::moduli[i];
    for (int a : {INT_MIN, -m / 2 - 1, m - m / 2, INT_MAX}) {
      c[i] = a;
      require(!p.try_rounded_bits(c.data(), 0, y) && y == 37,
              "changed output on failure");
      bool caught = false;
      try {
        (void)p.rounded_bits(c.data(), 0);
      } catch (const std::out_of_range &) {
        caught = true;
      }
      require(caught, "invalid input");
    }
    c[i] = 0;
  }
}

// At either extreme of the total table error, integer rounding loses
// a unit. Change the byte independently and exercise all binary scales.
static Input extreme(int sign) {
  Input c{};
  for (int j = 1; j < 24; ++j) {
    const int m = q::moduli[j];
    int a = 1;
    for (int i = 0; i < 24; ++i)
      if (i != j)
        a = a * q::moduli[i] % m;
    int k = 1;
    for (int i = 0; i < 187; ++i)
      k = (k * 2) % m;
    c[j] = -m / 2;
    while (c[j] <= m / 2 && (k * c[j] + sign * a * (m / 2)) % m)
      ++c[j];
    require(c[j] <= m / 2, "extreme residue");
  }
  return c;
}

static q::Integer exact(const Input &c) {
  static const auto plan = q::make_plan(24);
  q::Sum sum{};
  for (int j = 0; j < 24; ++j)
    sum.append(plan, j, c[j]);
  return sum.recover(plan);
}

static void probes(const Table &p) {
  Input c{};
  auto probe = [&] {
    auto z = exact(c);
    for (int k : {INT_MIN, -1257, -1256, -1204, -1129, -1075, -1074, -1022,
                  -176, 0, 842, 971, 1023, INT_MAX})
      require(p.rounded_bits(c.data(), k) == q::rounded_bits(z, k),
              "scaled word");
  };
  for (int j = 0; j < 24; ++j) {
    const int m = q::moduli[j];
    for (int a = -m / 2; a < m - m / 2; ++a) {
      c[j] = a;
      probe();
    }
    c[j] = 0;
  }
  // The two neighbors of the signed cut and the endpoint itself.
  for (int t : {-1, 0, 1}) {
    c.fill(t);
    c[0] = t < 0 ? 127 : t - 128;
    probe();
  }
  std::mt19937_64 g(187);
  for (int i = 0; i < 4096; ++i) {
    for (int j = 0; j < 24; ++j)
      c[j] = int(g() % q::moduli[j]) - q::moduli[j] / 2;
    probe();
  }
  for (int sign : {-1, 1}) {
    c = extreme(sign);
    for (int byte = -128; byte < 128; ++byte) {
      c[0] = byte;
      auto z = exact(c);
      for (int k = -1258; k <= 1024; ++k)
        require(p.rounded_bits(c.data(), k) == q::rounded_bits(z, k),
                "aligned defects");
    }
  }
}

// Read the same scaled integers as the exact recovery tests.
static void vectors(const Table &p, const char *path) {
  std::ifstream stream(path);
  require(bool(stream), "open word vectors");
  unsigned long long count = 0;
  int n;
  while (stream >> n) {
    require(n >= 1 && n <= 24, "number of moduli");
    int shift = 0;
    q::Integer x{};
    q::u64 bits = 0;
    stream >> shift >> x.negative >> x.word[0] >> x.word[1] >> x.word[2] >>
        bits;
    Input c{};
    for (int j = 0; j < n; ++j)
      stream >> c[j];
    require(bool(stream), "truncated vector");
    if (n != 24)
      continue;
    require(p.rounded_bits(c.data(), shift) == bits, "187-bit word mismatch");
    ++count;
  }
  require(stream.eof() && count, "empty or corrupt input");
  std::cout << count << " full-length word vectors\n";
}
int main(int argc, char **argv) {
  static_assert(std::is_trivially_copyable_v<Table>);
  static_assert(sizeof(Table) <= 65536);
  const Table p;
  checked_domain(p);
  probes(p);
  std::cout << Table::entries << " entries in " << sizeof(p) << " bytes\n";
  for (int i = 1; i < argc; ++i)
    vectors(p, argv[i]);
}
