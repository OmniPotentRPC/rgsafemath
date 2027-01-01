// SPDX-License-Identifier: MIT
// The vector file gives three binary64 operands a, b, c for a+b+c/4,
// followed by the three answer words and the number of ranks at RN(D).
#include "../integrations/gpu_ozaki/adjacent_dot.hpp"
#include <cmath>
#include <cstdio>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>

namespace {
using rgsm::round24::AdjacentDot;
using rgsm::round24::DeferredDot;
using rgsm::round24::u64;
using Sum = rgsafemath::ExactAccumulator<2>;
constexpr u64 sign = u64{1} << 63;
constexpr u64 unit = u64{1} << 52;
constexpr u64 largest = 2047 * unit - 1;
unsigned checks = 0, blocks = 0, rejected = 0;

void require(bool ok, const char *reason) {
  if (!ok)
    throw std::logic_error(reason);
}

double number(u64 w) {
  double x;
  std::memcpy(&x, &w, 8);
  return x;
}

u64 bits(double x) {
  u64 w;
  std::memcpy(&w, &x, 8);
  return w;
}

template <class Exception, class F> void rejects(F f) {
  try {
    f();
  } catch (const Exception &) {
    ++rejected;
    return;
  }
  throw std::logic_error("invalid adjacent code accepted");
}

using Four = std::array<AdjacentDot, 4>;

void block(const Four &records) {
  static_assert(sizeof(AdjacentDot::Block) == 59);
  auto bytes = AdjacentDot::pack(records);
  const auto decoded = AdjacentDot::unpack(bytes);
  for (unsigned i = 0; i < 4; ++i) {
    const auto v = records[i].words();
    require(decoded[i].words() == v, "packed answers");
    for (unsigned j = 0; j < 118; ++j) {
      unsigned k = j < 112 ? i * 112 + j : 448 + i * 6 + (j - 112);
      require(((bytes[k / 8] >> (k % 8)) & 1) == ((v[j / 64] >> (j % 64)) & 1),
              "wire layout");
    }
  }
  ++blocks;
}

void controls() {
  const double inf = std::numeric_limits<double>::infinity();
  for (u64 side : {u64(0), sign}) {
    for (u64 mag : {largest, largest + 1, largest + 2, largest + unit}) {
      rejects<std::domain_error>([=] { AdjacentDot::from_words(side | mag, 0); });
    }
    Sum extreme;
    extreme.add(number(side | largest));
    rejects<std::domain_error>([&] { (void)AdjacentDot(DeferredDot(extreme)); });
    extreme.add(number(side | largest));
    rejects<std::domain_error>([&] { (void)AdjacentDot(DeferredDot(extreme)); });
  }
  const auto one = AdjacentDot::from_words(bits(1.5), 3 * unit / 2);
  Four codes{one, one, one, one};
  std::mt19937_64 rng(7291);
  for (unsigned i = 0; i < 4096; ++i) {
    for (auto &code : codes) {
      const u64 index = rng() % (3 * unit + 1);
      code = AdjacentDot::from_words((rng() & sign) | bits(1.5), index);
    }
    block(codes);
  }
  auto raw = AdjacentDot::pack(codes);
  for (unsigned i = 0; i < 4; ++i) {
    auto invalid = raw;
    // All 54 ones exceed every rank. Set the fields one bit at a time.
    for (unsigned j = 0; j < 54; ++j) {
      const unsigned k = j < 48 ? i * 112 + j + 64 : 448 + i * 6 + j - 48;
      invalid[k / 8] |= std::uint8_t(1 << (k % 8));
    }
    rejects<std::invalid_argument>([&] { AdjacentDot::unpack(invalid); });
  }
  const auto answers = one.updates();
  require(answers[0] == std::nextafter(1.5, -inf) - 1.5 &&
              answers[1] == std::nextafter(1.5, inf) - 1.5,
          "central rank");
}

void vectors(const char *path) {
  std::ifstream file(path);
  require(bool(file), "input file");
  const auto zero = AdjacentDot::from_words(0, 0);
  Four batch{zero, zero, zero, zero};
  u64 a, b, c, s, left, right, count;
  while (file >> std::hex >> a) {
    require(bool(file >> b >> c >> s >> left >> right >> count), "vector row");
    Sum total;
    total.add(number(a));
    total.add(number(b));
    total.addProduct(number(c), .25);
    const DeferredDot dot(total);
    const AdjacentDot record(dot);
    const auto [center, rank] = record.words();
    const auto answers = record.updates();
    if (center != s || rank >= count || bits(record.rounded()) != s ||
        bits(answers[0]) != left || bits(answers[1]) != right) {
      std::cerr << "row " << checks << std::hex << " inputs " << a << ' ' << b
                << ' ' << c << " center " << center << " rank " << rank
                << " answers " << bits(answers[0]) << ' ' << bits(answers[1])
                << " expected " << s << ' ' << left << ' ' << right << '\n';
      throw std::logic_error("independent integer oracle");
    }
    if (checks % 19 == 0) {
      (void)AdjacentDot::from_words(s, count - 1);
      rejects<std::invalid_argument>([=] { AdjacentDot::from_words(s, count); });
    }
    batch[checks % 4] = record;
    if (++checks % 4 == 0)
      block(batch);
  }
  if (checks % 4)
    block(batch);
  require(file.eof() && checks == 239235, "incomplete vectors");
}
} // namespace

int main(int argc, char **argv) {
  try {
    require(argc == 2, "usage: adjacent_dot adjacent.txt");
    controls();
    vectors(argv[1]);
    std::cout << checks << " adjacent triples, " << blocks << " blocks, "
              << rejected << " rejected inputs\n";
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
