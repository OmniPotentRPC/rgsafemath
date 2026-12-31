// SPDX-License-Identifier: MIT
// Cross-check fused updates with exact products, distributed channel
// sums and optional integer-reference rows.
#include "../integrations/gpu_ozaki/scaled_dot24.hpp"
#include <array>
#include <cstdio>
#include <fstream>

namespace {
using Vec = std::vector<double>;
namespace r = rgsm::round24;
using r::u64;
const auto plan = rgsm::range24::make_plan();
const auto view = rgsm::range24::view(plan, plan.entries.data());
std::array<int, 4> routes{};
std::array<int, 3> stages{};

void require(bool ok, const char *why) {
  if (!ok)
    throw std::runtime_error(why);
}

double number(u64 w) {
  double x;
  std::memcpy(&x, &w, 8);
  return x;
}

r::Dot test(const Vec &a, const Vec &b, double c) {
  r::Row x(a.data(), a.size()), y(b.data(), b.size());
  auto v = r::update(view, x, y, c);
  int sums[24]{};
  for (int k = 0; k < 24; ++k) {
    int p[3]{};
    for (std::size_t j = 0; j < x.size(); ++j)
      p[j % 3] += x.channel(k)[j] * y.channel(k)[j];
    for (int term : p)
      sums[k] += term % rgsm::q112::moduli[k];
  }
  auto w = r::finish_update(view, x, y, sums, c);
  require(v.bits == w.bits && v.decision == w.decision &&
              v.examined == w.examined && v.grid.lookups == w.grid.lookups &&
              v.grid.bits == w.grid.bits,
          "split input");
  rgsafemath::ExactAccumulator<2> exact, grid;
  exact.add(c);
  grid.add(c);
  for (std::size_t i = 0; i < x.size(); ++i) {
    exact.addProduct(-a[i], b[i]);
    grid.addProduct(-x.grid()[i], y.grid()[i]);
  }
  require(v.bits == r::detail::encoding(exact.value()) &&
              v.grid.bits == r::detail::encoding(grid.value()),
          "exact comparison");
  require(v.grid.lookups == 24 || v.grid.lookups == 40 || v.grid.lookups == 48,
          "lookup count");
  if (v.decision != r::Decision::enclosure)
    require(v.grid.lookups == 48, "input test");
  ++stages[v.grid.lookups == 24 ? 0 : v.grid.lookups == 40 ? 1 : 2];
  ++routes.at(std::size_t(v.decision));
  return v;
}

void cases() {
  require(test({1, 0x1p-44}, {1, -0x1p-44}, 1).value() == 0x1p-88,
          "cancellation");
  require(test({}, {}, -0.).bits == 0, "exact zero");
  require(test({1}, {2}, 4).value() == 2, "two");
  const auto tiny = std::numeric_limits<double>::denorm_min();
  require(test({tiny}, {tiny}, 0.).bits == (u64{1} << 63), "negative zero");
  for (int n : {3, 256, 131071}) {
    for (double sign : {1., -1.}) {
      Vec a(n), b(n);
      a[0] = b[0] = 1;
      a[2] = sign * 0x1p-89;
      b[2] = 1;
      auto v = test(a, b, 1);
      require(v.grid.bits == 0 && v.value() == -a[2] && v.examined == 1,
              "grid tie");
      require(v.decision ==
                  (n == 3 ? r::Decision::exact : r::Decision::correction),
              "route");
      b[2] = 0;
      auto z = test(a, b, 1);
      require(z.decision == r::Decision::coordinate_bound && z.bits == 0,
              "coordinate bound");
    }
  }
  double one = 1.0;
  r::Row row(&one, 1);
  for (double bad : {std::numeric_limits<double>::quiet_NaN(),
                     std::numeric_limits<double>::infinity()}) {
    bool threw = false;
    try {
      r::update(view, row, row, bad);
    } catch (const std::invalid_argument &) {
      threw = true;
    }
    require(threw, "nonfinite");
    u64 bits = 7;
    require(!r::complete_changed_update({}, 0, nullptr, 0, bad, bits) &&
                bits == 7,
            "changed output");
  }
}

void file(const char *path) {
  std::ifstream in(path);
  require(bool(in), "input file");
  std::size_t n;
  int rows = 0;
  while (in >> n) {
    u64 c, v, g;
    require(n <= r::Row::max_size && bool(in >> c >> v >> g), "header");
    Vec a(n), b(n);
    for (Vec *row : {&a, &b})
      for (auto &x : *row) {
        u64 w;
        require(bool(in >> w), "coordinates");
        x = number(w);
      }
    auto out = test(a, b, number(c));
    require(v == out.bits && g == out.grid.bits, "integer reference");
    ++rows;
  }
  require(rows > 0 && in.eof(), "vectors");
  std::printf("%d external updates\n", rows);
}
} // namespace
int main(int argc, char **argv) {
  cases();
  for (int i = 1; i < argc; ++i)
    file(argv[i]);
  for (int count : routes)
    require(count > 0, "untested completion");
  std::printf("Stages %d %d %d. Routes %d %d %d %d.\n", stages[0], stages[1],
              stages[2], routes[0], routes[1], routes[2], routes[3]);
}
