// SPDX-License-Identifier: MIT
// Check each stored dot both as a rounded product and as the subtrahend
// of queries made after the input rows have been discarded.
#include "../integrations/gpu_ozaki/deferred_dot.hpp"
#include <cstdio>
#include <fstream>
#include <iostream>
#include <limits>

namespace {
using Sum = rgsafemath::ExactAccumulator<2>;
using rgsm::round24::DeferredDot;
using rgsm::round24::u64;
constexpr u64 unit = u64{1} << 52;
constexpr u64 max_finite = 2047 * unit - 1;
std::size_t cases = 0, queries = 0;

double number(u64 w) {
  double x;
  std::memcpy(&x, &w, 8);
  return x;
}
u64 word(double x) {
  u64 w;
  std::memcpy(&w, &x, 8);
  return w;
}
void require(bool ok, const char *message) {
  if (!ok)
    throw std::runtime_error(message);
}

double power(int e) {
  require(e >= -1074 && e < 1024, "power");
  return number(e < -1022 ? u64{1} << (e + 1074) : u64(e + 1023) * unit);
}

using rgsm::round24::deferred_detail::Mode;

u64 key_at(u64 j, int power, Mode mode) {
  if (!j)
    return 0;
  int lead = power + 63 - __builtin_clzll(j);
  int cut = std::max(-1074, lead - 52);
  int drop = cut - power;
  u64 r = u64(cut + 1074) * unit;
  if (drop <= 0)
    r += j << -drop;
  else {
    r += j >> drop;
    const u64 half = u64{1} << (drop - 1);
    const u64 extra = j & (2 * half - 1);
    if (mode == Mode::up && extra)
      ++r;
    if (mode == Mode::nearest && (extra > half || (extra == half && (r & 1))))
      ++r;
  }
  return r + 2 * j;
}

void check_mesh() {
  using rgsm::round24::deferred_detail::locate;
  std::size_t intervals = 0;
  u64 state = 17;
  for (int power = -1130; power <= 915; ++power)
    for (auto m : {Mode::down, Mode::up, Mode::nearest}) {
      auto check = [&](u64 j) {
        if (j > 4 * unit)
          return;
        const u64 k = key_at(j, power, m);
        const auto hit = locate(k, power, m);
        require(hit.index == j && !hit.open, "mesh equality");
        if (j == 4 * unit)
          return;
        const u64 next = key_at(j + 1, power, m);
        require(next >= k + 2, "mesh spacing");
        for (auto test : {k + 1, k + (next - k) / 2, next - 1}) {
          const auto between = locate(test, power, m);
          require(between.index == j && between.open, "mesh interval");
        }
        ++intervals;
      };
      check(0);
      for (int bit = 0; bit <= 54; ++bit) {
        const u64 edge = u64{1} << bit;
        for (int i = -3; i <= 3; ++i)
          if (i >= 0 || edge >= u64(-i))
            check(i < 0 ? edge - u64(-i) : edge + u64(i));
        state = state * 6364136223846793005ULL + 1;
        check(edge + ((state >> 10) & (edge - 1)));
      }
    }
  std::printf("%zu ordinal intervals\n", intervals);
}

struct Pair {
  Sum dot, negative;

  void append(double a, double b) {
    dot.addProduct(a, b);
    negative.addProduct(-a, b);
  }
  void offset(int e, int direction) {
    const int hi = std::min(1023, std::max(-1074, e));
    append(direction * power(hi), power(e - hi));
  }

  void query(DeferredDot rec, double entry) const {
    Sum exact = negative;
    exact.add(entry);
    const u64 expected = word(exact.value());
    const u64 got = word(rec.update(entry));
    if (expected != got) {
      std::cerr << "case " << cases << " input " << std::hex << word(entry)
                << " dot " << word(dot.value()) << " got " << got << " wanted "
                << expected << " code " << rec.words()[0] << " "
                << rec.words()[1] << '\n';
      throw std::runtime_error("incorrect subtraction");
    }
    ++queries;
  }

  void check(double s, int h) const {
    DeferredDot rec(dot);
    require(word(rec.rounded()) == word(dot.value()), "stored dot");
    const int small = std::max(-1074, h - 4);
    for (double entry :
         {0.0, -0.0, s, -s, power(-1074), -power(-1074), power(small),
          -power(small), number(max_finite), -number(max_finite)})
      query(rec, entry);
    ++cases;
  }
};

void coverage() {
  // Both halves of each cell, including unequal gaps at powers of two.
  for (int e = 0; e < 2047; ++e) {
    const int h = std::max(e, 1) - 1075;
    for (u64 f : {u64{0}, u64{1}, unit - 1}) {
      const double s = number(e * unit + f);
      for (int dir : {-1, 1}) {
        Pair p;
        p.append(s, 1);
        p.check(s, h);
        const int g = h - 1 - (dir < 0 && e > 1 && !f);
        p.offset(g, dir);
        p.check(s, h);
        for (int offset : {1, 2, 54, 56, 135}) {
          Pair q = p;
          q.offset(g - offset, -dir);
          q.check(s, h);
          q.offset(-2148, dir);
          q.check(s, h);
          Pair neg;
          neg.dot = q.negative;
          neg.negative = q.dot;
          neg.check(-s, h);
        }
      }
    }
  }
  for (int direction : {-1, 1}) {
    Pair t;
    t.append(direction * number(max_finite), 1);
    t.offset(970, direction);
    t.check(number(max_finite), 971);
    for (int e : {-2148, -1075, -1074, -1022, -1, 914, 970, 971, 1022, 1023,
                  1024, 2046}) {
      Pair large = t;
      large.offset(e, direction);
      large.check(number(max_finite), 971);
    }
    Pair v;
    v.offset(-2148, direction);
    v.check(0, -1074);
  }
}

void vectors(const char *file) {
  std::ifstream in(file);
  require(bool(in), "vector file");
  std::size_t n, count, read = 0;
  while (in >> std::dec >> n >> count) {
    require(n > 0 && n <= 256 && count > 0 && count <= 1024, "dimensions");
    u64 hi, lo, rounded;
    require(bool(in >> std::hex >> hi >> lo >> rounded), "code");
    Pair p;
    for (std::size_t i = 0; i < n; ++i) {
      u64 x, y;
      require(bool(in >> x >> y), "pair");
      p.append(number(x), number(y));
    }
    const DeferredDot rec(p.dot);
    require(rec.words() == std::array<u64, 2>{hi, lo}, "integer code");
    require(word(rec.rounded()) == rounded, "integer rounded dot");
    for (std::size_t i = 0; i < count; ++i) {
      u64 a, w;
      require(bool(in >> a >> w), "update");
      p.query(rec, number(a));
      require(word(rec.update(number(a))) == w,
              "independent integer subtraction");
    }
    ++read;
    ++cases;
  }
  require(in.eof() && read > 0, "malformed vector file");
  std::printf("%zu independent dots\n", read);
}
} // namespace

int main(int argc, char **argv) {
  require(argc <= 2, "usage: deferred_dot [vectors]");
  check_mesh();
  coverage();
  if (argc == 2)
    vectors(argv[1]);
  for (double a : {std::numeric_limits<double>::infinity(),
                   -std::numeric_limits<double>::infinity(),
                   std::numeric_limits<double>::quiet_NaN()}) {
    Sum bad;
    bad.add(a);
    try {
      DeferredDot ignored(bad);
      require(false, "nonfinite input accepted");
    } catch (const std::domain_error &) {
    }
    try {
      DeferredDot(Sum{}).update(a);
      require(false, "nonfinite entry accepted");
    } catch (const std::domain_error &) {
    }
  }
  std::printf("%zu deferred dots and %zu updates\n", cases, queries);
}
