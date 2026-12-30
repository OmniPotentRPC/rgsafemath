// SPDX-License-Identifier: MIT
#include "../integrations/gpu_ozaki/q112_recovery.hpp"
#include "../integrations/gpu_ozaki/prefix24.hpp"
#include "../integrations/gpu_ozaki/lookup24.hpp"

#include "../integrations/gpu_ozaki/paired24.hpp"
#include "../integrations/gpu_ozaki/range24.hpp"
#include "../integrations/gpu_ozaki/triple24.hpp"

#include <array>
#include <fstream>
#include <iostream>
#include <random>

namespace q = rgsm::q112;

static void require(bool value, const char *what) {
  if (!value) throw std::runtime_error(what);
}

static int residue(const q::Integer &z, int m) {
  q::u128 r = 0;
  for (int i = 2; i >= 0; --i) r = ((r << 64) | z.word[i]) % m;
  int c = z.negative && r ? m - int(r) : int(r);
  return c * 2 >= m ? c - m : c;
}

namespace triple = rgsm::triple24;

template <triple::Method M>
static void compare_triple(const int *c, const q::Integer &expected) {
  static const auto plan = triple::make_plan<M>();
  const auto z = triple::recover(plan, c);
  require(z.negative == expected.negative, "wrong three-sum sign");
  for (int i = 0; i < 3; ++i)
    require(z.word[i] == expected.word[i], "wrong three-sum magnitude");
}

template <triple::Method M>
static void check_table_domain() {
  const auto plan = triple::make_plan<M>();
  int c[24]{};
  for (int i = 0; i < 24; ++i) {
    const int m = q::moduli[i];
    for (int v : {-m / 2 - 1, m - m / 2}) {
      c[i] = v;
      bool caught = false;
      try {
        (void)triple::recover(plan, c);
      } catch (const std::out_of_range &) {
        caught = true;
      }
      require(caught, "uncentered three-sum input accepted");
    }
    c[i] = 0;
  }
}

namespace paired = rgsm::paired24;

template <paired::Method M>
static void compare_pair(const int *c, const q::Integer &expected) {
  static const auto plan = paired::make_plan<M>();
  const auto z = paired::recover(plan, c);
  require(z.negative == expected.negative, "wrong paired sign");
  for (int i = 0; i < 3; ++i)
    require(z.word[i] == expected.word[i], "wrong paired magnitude");
}

namespace tab = rgsm::lookup64;

template <tab::Order O, tab::Storage S>
static void check_layout(const int *c, const q::Integer &expected) {
  static const auto p = tab::make_plan24<O, S>();
  const auto value = tab::recover(p, c);
  static const auto words = p.entries;
  static const auto ref = tab::view(p, words.data());
  const auto other = tab::recover(ref, c);
  require(other.negative == expected.negative, "wrong view sign");
  for (int i = 0; i < 3; ++i)
    require(other.word[i] == expected.word[i], "wrong view magnitude");
  require(value.negative == expected.negative, "wrong table layout sign");
  for (int i = 0; i < 3; ++i)
    require(value.word[i] == expected.word[i], "wrong table layout magnitude");
}

static void compare_chain(const rgsm::prefix64::Plan &plan,
                          const rgsm::lookup64::Plan &lookup, const int *c,
                          const q::Integer &expected) {
  if (lookup.stage[lookup.size - 1].count == 24) {
    static const auto reduced = rgsm::range24::make_plan();
    const auto lift = rgsm::range24::recover(reduced, c);
    static const auto copy = reduced.entries;
    static const auto view = rgsm::range24::view(reduced, copy.data());
    const auto borrowed = rgsm::range24::recover(view, c);
    require(borrowed.negative == expected.negative, "wrong table view sign");
    for (int i = 0; i < 3; ++i)
      require(borrowed.word[i] == expected.word[i], "wrong table view magnitude");
    require(lift.negative == expected.negative, "wrong lifted sign");
    for (int i = 0; i < 3; ++i)
      require(lift.word[i] == expected.word[i], "wrong lifted magnitude");
    static const auto short_linear = rgsm::range24::make_linear_plan();
    const auto exact = rgsm::range24::recover(short_linear, c);
    require(exact.negative == expected.negative, "wrong lifted linear sign");
    for (int i = 0; i < 3; ++i)
      require(exact.word[i] == expected.word[i], "wrong lifted linear magnitude");
    compare_triple<triple::Method::Linear72>(c, expected);
    compare_triple<triple::Method::Linear70>(c, expected);
    compare_triple<triple::Method::Table67>(c, expected);
    compare_triple<triple::Method::Table65>(c, expected);
    compare_pair<paired::Method::Linear104>(c, expected);
    compare_pair<paired::Method::Linear101>(c, expected);
    compare_pair<paired::Method::Table98>(c, expected);
    compare_pair<paired::Method::Table96>(c, expected);
    static const auto linear = rgsm::prefix64::make_plan24();
    const auto y = rgsm::prefix64::recover(linear, c);
    require(y.negative == expected.negative, "wrong fixed prefix sign");
    for (int i = 0; i < 3; ++i)
      require(y.word[i] == expected.word[i], "wrong fixed prefix magnitude");
    check_layout<tab::Order::Given, tab::Storage::ByStage>(c, expected);
    check_layout<tab::Order::Given, tab::Storage::ByResidue>(c, expected);
    check_layout<tab::Order::Reordered, tab::Storage::ByStage>(c, expected);
    check_layout<tab::Order::Reordered, tab::Storage::ByResidue>(c, expected);
    static const auto order = rgsm::lookup64::make_reordered24();
    const auto &p = order.table;
    require(p.size == 4 && p.stage[0].count == 1 && p.stage[1].count == 8 &&
                p.stage[2].count == 16 && p.stage[3].count == 24,
            "wrong reordered lookup count");
    const auto w = rgsm::lookup64::recover(order, c);
    require(w.negative == expected.negative, "wrong reordered sign");
    for (int i = 0; i < 3; ++i)
      require(w.word[i] == expected.word[i], "wrong reordered magnitude");
  }
  const auto t = rgsm::lookup64::recover(lookup, c);
  require(t.negative == expected.negative, "wrong lookup sign");
  for (int i = 0; i < 3; ++i)
    require(t.word[i] == expected.word[i], "wrong lookup magnitude");
  const auto z = rgsm::prefix64::recover(plan, c);
  require(z.negative == expected.negative, "wrong prefix chain sign");
  for (int i = 0; i < 3; ++i)
    require(z.word[i] == expected.word[i], "wrong prefix chain magnitude");
}

static void check(const q::Plan &p, const rgsm::prefix64::Plan &chain,
                  const rgsm::lookup64::Plan &lookup,
                  const std::array<int, 24> &c) {
  q::Sum sum{};
  for (int i = 0; i < p.count; ++i) sum.append(p, i, c[i]);
  const auto z = sum.recover(p);
  compare_chain(chain, lookup, c.data(), z);
  const q::u128 lo = (q::u128(z.word[1]) << 64) | z.word[0];
  const auto hi = z.word[2];
  require(hi < p.half.hi ||
              (hi == p.half.hi && (lo < p.half.lo || (lo == p.half.lo && !z.negative))),
          "representative outside (-P/2,P/2]");
  require(hi || lo || !z.negative, "negative integer zero");
  for (int i = 0; i < p.count; ++i)
    require(residue(z, q::moduli[i]) == c[i], "wrong residue");
}

// Each line has count, shift, sign, three little-endian magnitude words,
// expected binary64 encoding and one signed value for each modulus.
static void compare_vectors(const char *path) {
  std::ifstream file(path);
  require(bool(file), "cannot open integer vectors");
  int n, shift;
  std::size_t count = 0;
  q::Plan p{};
  rgsm::prefix64::Plan chain{};
  rgsm::lookup64::Plan lookup{};
  while (file >> n) {
    if (p.count != n) {
      p = q::make_plan(n);
      chain = rgsm::prefix64::make_plan(n);
      lookup = rgsm::lookup64::make_plan(n);
    }
    q::Integer expected{};
    q::u64 bits;
    file >> shift >> expected.negative;
    for (auto &w : expected.word) file >> w;
    file >> bits;
    q::Sum sum{};
    std::array<int, 24> residues{};
    for (int i = 0; i < n; ++i) {
      int c = 0;
      file >> c;
      residues[i] = c;
      sum.append(p, i, c);
    }
    require(bool(file), "truncated vector");
    compare_chain(chain, lookup, residues.data(), expected);
    const auto z = sum.recover(p);
    require(z.negative == expected.negative, "wrong sign");
    for (int i = 0; i < 3; ++i)
      require(z.word[i] == expected.word[i], "wrong magnitude");
    require(q::rounded_bits(z, shift) == bits, "wrong rounded word");
    ++count;
  }
  require(file.eof() && count, "empty or malformed vector file");
  std::cout << "External integer and binary64 pairs: " << count << '\n';
}

// The reduced representative repeats eight times in the full interval.
// Exercise every lift at both signed cuts and on both sides of each cut.
static void check_reduced_cuts(const q::Plan &p) {
  const auto plan = rgsm::range24::make_plan();
  const auto linear = rgsm::range24::make_linear_plan();
  require(p.p.lo == plan.full.lo && p.p.hi == plan.full.hi,
          "wrong reduced product");
  for (int delta : {-1, 0, 1}) {
    const auto w = delta < 0 ? q::subtract(plan.half, {1, 0})
                             : q::add(plan.half, delta);
    const q::Integer z{{q::u64(w.lo), q::u64(w.lo >> 64), q::u64(w.hi)}, false};
    std::array<int, 24> c{};
    for (int i = 0; i < 24; ++i) c[i] = residue(z, q::moduli[i]);
    for (int k = 0; k < 8; ++k) {
      const auto short_z = rgsm::range24::recover_reduced(plan, c.data());
      const auto full_z = rgsm::range24::recover(plan, c.data());
      const auto a = rgsm::range24::recover_reduced(linear, c.data());
      const auto b = rgsm::range24::recover(linear, c.data());
      require(a.negative == short_z.negative && b.negative == full_z.negative,
              "wrong linear sign at cut");
      for (int i = 0; i < 3; ++i)
        require(a.word[i] == short_z.word[i] && b.word[i] == full_z.word[i],
                "wrong linear magnitude at cut");
      require(short_z.negative == (delta == 1), "wrong reduced cut");
      for (int i = 0; i < 24; ++i) {
        const int m = q::moduli[i];
        require(residue(full_z, m) == c[i], "lost high digit");
        require(residue(short_z, m) == c[i] || (i == 0 && (residue(short_z, m) - c[i]) % 32 == 0),
                "wrong reduced residue");
      }
      q::Sum sum{};
      for (int i = 0; i < 24; ++i) sum.append(p, i, c[i]);
      const auto target = sum.recover(p);
      require(full_z.negative == target.negative, "wrong high digit sign");
      for (int i = 0; i < 3; ++i)
        require(full_z.word[i] == target.word[i], "wrong lifted result");
      c[0] = (c[0] + 128 + 96) % 256 - 128;
    }
  }
}

static void check_words(const q::Plan &p, const rgsm::prefix64::Plan &chain,
                        const rgsm::lookup64::Plan &lookup) {
  auto trial = [&](q::Integer z, int shift, double word) {
    std::array<int, 24> c{};
    for (int i = 0; i < 24; ++i) c[i] = residue(z, q::moduli[i]);
    check(p, chain, lookup, c);
    compare_chain(chain, lookup, c.data(), z);
    require(q::rounded(z, shift) == (z.negative ? -word : word),
            "wrong word for short dot");
  };
  for (bool neg : {false, true}) {
    // (1,1,z*t) dot (1,-1,t) at t=2^-88. The two high products cancel.
    for (q::u64 z : {457950ULL, 5724142ULL})
      trial({{z, 0, 0}, neg}, -176, z * 0x1p-176);
    // Exact midpoints above 2^130. The even neighbor changes sides.
    trial({{0, 1ULL << 13, 4}, neg}, 0, 0x1p130);
    trial({{0, 3ULL << 13, 4}, neg}, 0, 0x1.0000000000002p130);
  }
  const auto table = paired::make_plan<paired::Method::Table96>();
  for (int invalid : {-129, 128}) {
    std::array<int, 24> c{};
    c[0] = invalid;
    bool caught = false;
    try {
      (void)paired::recover(table, c.data());
    } catch (const std::out_of_range &) {
      caught = true;
    }
    require(caught, "uncentered table input accepted");
  }
}

int main(int argc, char **argv) {
  for (int invalid : {-1, 0, 25}) {
    bool caught = false;
    try {
      (void)q::make_plan(invalid);
    } catch (const std::invalid_argument &) {
      caught = true;
    }
    require(caught, "invalid prefix accepted");
  }
  std::mt19937_64 random(1122026);
  for (int s = 1; s <= 24; ++s) {
    const q::Plan p = q::make_plan(s);
    const auto chain = rgsm::prefix64::make_plan(s);
    const auto lookup = rgsm::lookup64::make_plan(s);
    std::array<int, 24> c{};
    for (int sign : {-1, 0, 1}) {
      c.fill(sign);
      check(p, chain, lookup, c);
      // P/2 equals 128 modulo 256 and zero modulo every odd factor.
      c.fill(0);
      c[0] = -128;
      check(p, chain, lookup, c);
      if (sign) {
        c.fill(sign);
        c[0] = sign > 0 ? -127 : 127;
        check(p, chain, lookup, c);
      }
    }
    if (s == 24) {
      check_table_domain<triple::Method::Linear72>();
      check_table_domain<triple::Method::Linear70>();
      check_table_domain<triple::Method::Table67>();
      check_table_domain<triple::Method::Table65>();
      check_words(p, chain, lookup);
      check_reduced_cuts(p);
      // Visit every entry, including the one-sided endpoint at modulus 256.
      c.fill(0);
      for (int r = 0; r < s; ++r) {
        const int m = q::moduli[r];
        for (int v = -m / 2; v < m - m / 2; ++v) {
          c[r] = v;
          check(p, chain, lookup, c);
        }
        c[r] = 0;
      }
    }
    for (int trial = 0; trial < 4096; ++trial) {
      for (int i = 0; i < s; ++i)
        c[i] = int(random() % q::moduli[i]) - q::moduli[i] / 2;
      check(p, chain, lookup, c);
    }
  }
  require(q::rounded({{1, 0, 0}, false}, -118) == 0x1p-118, "unit residual");
  require(q::rounded({{(1ULL << 53) + 1, 0, 0}, false}, -53) == 1.0, "even tie");
  require(q::rounded({{(1ULL << 53) + 3, 0, 0}, false}, -53) == 0x1.0000000000002p0,
          "odd tie");
  require(q::rounded_bits({{1, 0, 0}, true}, -1075) == 1ULL << 63, "negative zero");
  require(q::rounded_bits({{3, 0, 0}, false}, -1075) == 2, "subnormal tie");
  require(q::rounded_bits({{(1ULL << 53) - 1, 0, 0}, false}, -1075) == 1ULL << 52,
          "carry from subnormal to normal");
  require(q::rounded_bits({{(1ULL << 54) - 1, 0, 0}, false}, 970) == 0x7ff0000000000000ULL,
          "overflow tie");
  std::cout << "Residues, range and rounding checked for all 24 prefixes\n";
  if (argc == 2) compare_vectors(argv[1]);
  return 0;
}
