// SPDX-License-Identifier: MIT
#include "../integrations/gpu_ozaki/paired_coefficients.hpp"
#include <array>
#include <climits>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <random>
#include <type_traits>

namespace q = rgsm::q112;
namespace p = rgsm::paired24;
using q::u128;
using Input = std::array<int, 24>;

static void check(bool ok, const char *why) {
  if (!ok)
    throw std::logic_error(why);
}

static void same(const q::Integer &a, const q::Integer &b) {
  check(a.negative == b.negative, "integer sign");
  for (int i = 0; i < 3; ++i)
    check(a.word[i] == b.word[i], "integer magnitude");
}

template <p::Method M> static void exercise(int argc, char **argv) {
  using Plan = p::Coefficients<M>;
  static_assert(std::is_trivially_copyable_v<Plan>);
  static_assert(Plan::payload_bytes == (Plan::bits == 96 ? 504 : 648));
  const Plan plan;
  const auto table = p::make_plan<M>();
  const auto exact = q::make_plan(24);
  check(plan.first_bound() == table.first_bound, "first digit peak");
  check(plan.second_bound() == table.second_bound, "second digit peak");
  check(2 * plan.first_bound() < Plan::scale, "first digit range");
  check(2 * plan.second_bound() < Plan::scale, "second digit range");
  Input c{};
  int tuples = 0, entries = 0, rejected = 0;
  auto compare = [&]() {
    const auto z = plan.recover(c.data());
    same(z, p::recover(table, c.data()));
    q::Sum s{};
    for (int i = 0; i < 24; ++i)
      s.append(exact, i, c[i]);
    same(z, s.recover(exact));
    ++tuples;
    return z;
  };

  for (int j = 0; j < 24; ++j) {
    const int slot = Plan::bits == 96 ? (2 * j) % 24 + j / 12 : j;
    const int m = q::moduli[slot];
    for (int value = -m / 2; value < m - m / 2; ++value) {
      c[slot] = value;
      const int start = table.offset[j] + std::abs(value) * (j < 12 ? 2 : 1);
      auto aligned = [&](int idx) -> u128 {
        const u128 a = table.data.at(idx).value();
        return ((value < 0 ? -a : a) & (Plan::scale - 1)) << (112 - Plan::bits);
      };
      const auto u = plan.fractions(c.data());
      check(u.full == aligned(start), "full contribution");
      check(u.low == (j < 12 ? aligned(start + 1) : 0), "prefix contribution");
      entries += j < 12 ? 2 : 1;
      compare();
    }
    for (int bad : {-m / 2 - 1, m - m / 2, INT_MIN, INT_MAX}) {
      c[slot] = bad;
      try {
        (void)plan.recover(c.data());
        throw std::logic_error("accepted uncentered residue");
      } catch (const std::out_of_range &) {
        ++rejected;
      }
    }
    c[slot] = 0;
  }
  try {
    (void)plan.fractions(nullptr);
    throw std::logic_error("accepted null input");
  } catch (const std::invalid_argument &) {
    ++rejected;
  }

  // The product is even. A zero at every odd modulus and the signed
  // byte cut select P/2. The neighboring vectors exercise both signs.
  for (int offset : {-1, 0, 1}) {
    c.fill(offset);
    c[0] = offset < 0 ? 127 : -128 + offset;
    const auto z = compare();
    check(z.negative == (offset > 0), "signed cut");
  }
  std::mt19937_64 random(96);
  for (int i = 0; i < 32768; ++i) {
    for (int j = 0; j < 24; ++j)
      c[j] = int(random() % q::moduli[j]) - q::moduli[j] / 2;
    compare();
  }
  for (int i = 1; i < argc; ++i) {
    std::ifstream file(argv[i]);
    check(bool(file), "open exact controls");
    int count = 0, n;
    while (file >> n) {
      check(n >= 1 && n <= 24, "modulus count");
      int shift;
      q::Integer z{};
      q::u64 bits;
      file >> shift >> z.negative >> z.word[0] >> z.word[1] >> z.word[2] >> bits;
      for (int j = 0; j < n; ++j)
        file >> c[j];
      check(bool(file), "truncated controls");
      if (n == 24) {
        const auto actual = compare();
        same(actual, z);
        check(q::rounded_bits(actual, shift) == bits, "scaled word");
        ++count;
      }
    }
    check(file.eof() && count, "missing complete controls");
    std::cout << count << " controls at " << Plan::bits << " bits\n";
  }
  std::cout << Plan::bits << " bits, " << entries << " signed entries, "
            << tuples << " integers, " << rejected << " rejected, "
            << Plan::payload_bytes << " bytes of coefficients, " << sizeof(plan)
            << " bytes with metadata\n";
}

int main(int argc, char **argv) {
  exercise<p::Method::Table96>(argc, argv);
  exercise<p::Method::Table98>(argc, argv);
}
