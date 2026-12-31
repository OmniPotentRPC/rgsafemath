// SPDX-License-Identifier: MIT
#include "../integrations/gpu_ozaki/scaled_dot24.hpp"

#include <array>
#include <cfenv>
#include <cstdio>
#include <fstream>
#include <limits>
#include <random>
#include <vector>

namespace rd = rgsm::round24;
namespace q = rgsm::q112;
using Vec = std::vector<double>;
using u64 = std::uint64_t;

namespace {
const auto plan = rgsm::range24::make_plan();
const auto view = rgsm::range24::view(plan, plan.entries.data());
std::array<unsigned, 4> exits{};

void require(bool ok, const char *why) {
  if (!ok)
    throw std::runtime_error(why);
}

template <class Exception, class Operation> void rejected(Operation op) {
  try {
    op();
  } catch (const Exception &) {
    return;
  }
  throw std::runtime_error("accepted an invalid row");
}

double from_bits(u64 bits) {
  double value;
  std::memcpy(&value, &bits, sizeof bits);
  return value;
}

u64 bits(double value) {
  u64 word;
  std::memcpy(&word, &value, sizeof word);
  return word;
}

u64 reference(const Vec &x, const Vec &y) {
  rgsafemath::ExactAccumulator<2> sum;
  for (std::size_t i = 0; i < x.size(); ++i)
    sum.addProduct(x[i], y[i]);
  return bits(sum.value());
}

rd::Dot check(const Vec &x, const Vec &y) {
  require(x.size() == y.size(), "shape of test vectors");
  rd::Row a(x.data(), x.size()), b(y.data(), y.size());
  const auto out = rd::dot(view, a, b);
  require(rd::input_radius(a, b) <= rd::scaled_radius, "radius");
  require(out.bits == reference(x, y) && out.bits == bits(out.value()),
          "original dot");
  require(out.grid.bits == reference(a.grid(), b.grid()), "rounded inputs");

  // Add the same bytes in five cyclic partitions. Supply congruent
  // sums of opposite signs to exercise centering after the collective.
  int totals[24]{};
  for (int r = 0; r < 24; ++r) {
    const int m = q::moduli[r];
    for (std::size_t k = 0; k < 5; ++k) {
      int part = 0;
      for (std::size_t i = k; i < x.size(); i += 5) {
        const int p = a.channel(r)[i], s = b.channel(r)[i];
        require(std::abs(2 * p + 1) <= m && 2 * p < m && 2 * p >= -m,
                "first residue");
        require(2 * s < m && 2 * s >= -m, "second residue");
        part += p * s;
      }
      totals[r] += part % m;
    }
    totals[r] += (r % 2 ? 1 : -1) * 19 * m;
  }
  const auto alt = rd::finish(view, a, b, totals);
  require(alt.bits == out.bits && alt.grid.bits == out.grid.bits &&
              alt.decision == out.decision &&
              alt.grid.lookups == out.grid.lookups &&
              alt.examined == out.examined,
          "partition changed a result");
  ++exits.at(std::size_t(out.decision));
  return out;
}

void midpoint(std::size_t n, bool odd, bool negative, bool zero) {
  Vec x(n), y(n);
  x[0] = y[0] = 0x1.8p88;
  x[1] = 0x1p87;
  y[1] = 0x1p87 + (odd ? 3 : 1) * 0x1p37;
  x[2] = odd ? -0.5 : 0.5;
  y[2] = zero ? 0 : 1;
  if (negative)
    for (auto &v : x)
      v = -v;
  const auto dot = check(x, y);
  require(dot.examined == 1 && dot.grid.lookups == 48, "undecided midpoint");
  require((dot.bits == dot.grid.bits) == zero, "midpoint parity");
  const auto path = zero     ? rd::Decision::coordinate_bound
                    : n == 3 ? rd::Decision::exact
                             : rd::Decision::correction;
  require(dot.decision == path, "completion route");
}

void shapes() {
  using Invalid = std::invalid_argument;
  const double t[] = {1.0, 5.0, -2.0, 3.0};
  const rd::Row a(t, 2, 2), b(t + 1, 2, 2), one(t, 1);
  require(rd::dot(view, a, b).value() == -1, "strided rows");
  require(check({}, {}).bits == 0, "empty dot");
  rejected<Invalid>([] { rd::Row(nullptr, 1); });
  rejected<Invalid>([&] { rd::Row(t, 1, 0); });
  rejected<Invalid>([&] { rd::Row(t, 2, -1); });
  rejected<Invalid>([&] { rd::Row(t, rd::Row::max_size + 1); });
  rejected<Invalid>(
      [&] { rd::Row(t, 3, std::numeric_limits<std::ptrdiff_t>::max()); });
  rejected<Invalid>([&] { rd::dot(view, a, one); });
  rejected<Invalid>([&] { rd::finish(view, a, b, nullptr); });
  rejected<std::out_of_range>([&] { a.channel(-1); });
  rejected<std::out_of_range>([&] { a.channel(24); });
  for (u64 word :
       {0x7ff0000000000000ULL, 0xfff0000000000000ULL, 0x7ff8000000000001ULL}) {
    const double v = from_bits(word);
    rejected<Invalid>([&] { rd::Row(&v, 1); });
  }
}

// A separate exact-integer implementation can supply all original
// operands, both scale exponents and the two expected rounded words.
void vectors(const char *path) {
  std::ifstream file(path);
  int count;
  require(bool(file >> count) && count > 0, "number of cases");
  for (int k = 0; k < count; ++k) {
    int n, u, v;
    u64 expected, grid;
    require(bool(file >> n >> u >> v >> expected >> grid) && n > 0 &&
                n <= int(rd::Row::max_size),
            "case header");
    Vec x(n), y(n);
    for (auto *row : {&x, &y})
      for (auto &value : *row) {
        u64 word;
        require(bool(file >> word), "input word");
        value = from_bits(word);
      }
    const auto out = check(x, y);
    require(rd::Row(x.data(), x.size()).scale() == u &&
                rd::Row(y.data(), y.size()).scale() == v,
            "exact norm scale");
    require(out.bits == expected && out.grid.bits == grid,
            "independent oracle");
  }
  file >> std::ws;
  require(file.eof(), "trailing test data");
  std::printf("Matched %d independent pairs and scales.\n", count);
}
} // namespace

int main(int argc, char **argv) {
  require(argc <= 2, "expected at most one data file");
  shapes();
  for (bool sign : {false, true})
    for (bool odd : {false, true})
      for (bool zero : {false, true}) {
        midpoint(3, odd, sign, zero);
        midpoint(64, odd, sign, zero);
      }
  const double high = std::numeric_limits<double>::max();
  const double low = std::numeric_limits<double>::denorm_min();
  require(check({high}, {high}).bits == 0x7ff0000000000000ULL, "overflow");
  require(check({-high}, {high}).bits == 0xfff0000000000000ULL,
          "negative overflow");
  require(check({high, -low, high}, {high, 1, -high}).bits ==
              (u64{1} << 63 | 1),
          "cancellation across the exponent range");
  require(check({low}, {-0.5}).bits == (u64{1} << 63), "negative zero");
  require(check({low}, {low}).bits == 0, "smallest product");
  Vec x(rd::Row::max_size, 128);
  x.front() = 0x1p88;
  check(x, x);

  std::mt19937_64 gen(1122051);
  for (int k = 0; k < 2048; ++k) {
    const auto n = 1 + gen() % 67;
    Vec a(n), b(n);
    for (auto *row : {&a, &b})
      for (auto &v : *row) {
        u64 word = gen();
        if (((word >> 52) & 2047) == 2047)
          word ^= u64{1} << 52;
        v = from_bits(word);
      }
    check(a, b);
  }
  if (argc == 2)
    vectors(argv[1]);
  for (auto count : exits)
    require(count > 0, "missing decision");
  std::printf(
      "Enclosures %u, coordinate bounds %u, corrections %u, full dots %u.\n",
      exits[0], exits[1], exits[2], exits[3]);
}
