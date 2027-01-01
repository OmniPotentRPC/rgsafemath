// SPDX-License-Identifier: MIT
// c++ -std=c++17 -O2 -ffp-contract=off -Iinclude examples/round_once.cpp -o round_once
#include "../integrations/gpu_ozaki/scaled_dot24.hpp"
#include <cmath>
#include <cstring>
#include <iostream>
#include <stdexcept>

namespace {
namespace q = rgsm::q112;
namespace r = rgsm::range24;
namespace d = rgsm::round24;

double value(q::u64 bits) {
  double x;
  static_assert(sizeof(x) == sizeof(bits), "binary64 required");
  std::memcpy(&x, &bits, sizeof x);
  return x;
}

int residue(std::int64_t x, int m) {
  const int u = int(x % m);
  return (u + m + m / 2) % m - m / 2;
}

// Scale (1,1,t) and (1,-1,t) by 2^59, with t = 2^-59.
// Reduce before multiplying. Neither 118-bit product needs to be formed.
void recover_unit() {
  constexpr std::int64_t a = std::int64_t{1} << 59;
  const std::int64_t x[] = {a, a, 1}, y[] = {a, -a, 1};
  const auto plan = q::make_plan(16);
  q::Sum sums{};
  for (int i = 0; i < plan.count; ++i) {
    const int m = q::moduli[i];
    int z = 0;
    for (int j = 0; j < 3; ++j)
      z += residue(x[j], m) * residue(y[j], m);
    const int c = residue(z, m);
    if (c != 1)
      throw std::logic_error("channel sum");
    sums.append(plan, i, c);
  }

  const auto u = sums.full % q::unit;
  const auto z = sums.recover(plan);
  const double dot = q::rounded(z, -118);
  if (u || z.negative || z.word[0] != 1 || z.word[1] || z.word[2] ||
      dot != 0x1p-118)
    throw std::logic_error("conversion");
  std::cout << "full_numerator " << q::u64(u) << '\n'
            << "prefix_moduli " << plan.prefix << '\n'
            << "prefix_product " << q::u64(plan.d) << '\n'
            << "recovered_integer " << z.word[0] << '\n'
            << "scaled_dot " << dot << '\n';
}

// Reuse the same channel products for the dot and for the update.
// The exact dot lies just below one. Rounding it first loses the update.
void subtract_once() {
  constexpr double t = 0x1p-44;
  const double x[] = {1., t}, y[] = {1., -t};
  const d::Row a(x, 2), b(y, 2);
  const auto table = r::make_plan();
  const auto view = r::view(table, table.entries.data());
  int sums[24]{};
  for (int i = 0; i < 24; ++i)
    for (int j = 0; j < 2; ++j)
      sums[i] += int(a.channel(i)[j]) * int(b.channel(i)[j]);
  const double dot = value(d::finish(view, a, b, sums).bits);
  const double update = value(d::finish_update(view, a, b, sums, 1.).bits);
  const double separate = 1. - dot;
  if (separate != 0 || std::signbit(separate) || update != t * t)
    throw std::logic_error("subtraction");
  std::cout << "rounded_dot " << dot << '\n'
            << "separate " << separate << '\n'
            << "fused " << update << '\n';
}
} // namespace

int main() {
  std::cout << std::hexfloat;
  recover_unit();
  subtract_once();
}
