// SPDX-License-Identifier: MIT
#include "../integrations/gpu_ozaki/repair24.hpp"

#include <climits>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>

namespace q = rgsm::q112;
namespace rd = rgsm::round24;

static void require(bool ok) {
  if (!ok)
    throw std::logic_error("incorrect sparse dot completion");
}

static int residue(const q::Integer &z, int m) {
  int v = 0;
  for (int i = 2; i >= 0; --i)
    v = int(((q::u128(v) << 64) + z.word[i]) % m);
  if (z.negative && v)
    v = m - v;
  return 2 * v >= m ? v - m : v;
}

// The last product is +/-1/2. Its first input rounds to zero.
// The two other products sum to a midpoint of the chosen parity.
static void check_tie(bool negative, bool odd) {
  const q::Integer tie{{0, q::u64(odd ? 3 : 1) << 60, q::u64{5} << 47},
                       negative};
  int c[24];
  for (int r = 0; r < 24; ++r)
    c[r] = residue(tie, q::moduli[r]);
  static const auto p = rgsm::range24::make_plan();
  const auto view = rgsm::range24::view(p, p.entries.data());
  q::Integer z{};
  const auto cert = rd::certify_reduced_bits(view, c, 0, 1, &z);
  require(!cert.certain && cert.value.lookups == 48);
  require(z.negative == negative);
  for (int j = 0; j < 3; ++j)
    require(z.word[j] == tie.word[j]);
  require(rd::accepts_radius(z, 0, 0) && !rd::accepts_radius(z, 0, 1));
  const rd::Change change{negative == odd ? 0.5 : -0.5, 1, 0, 1};
  q::u64 result = 0;
  require(rd::complete_changed(z, 0, &change, 1, result));
  q::Integer exact = tie;
  exact.word[1] = q::u64{1} << 61;
  require(result == q::rounded_bits(exact, 0));
  require(result != cert.value.bits);
}

int main() {
  for (bool sign : {false, true}) {
    check_tie(sign, false);
    check_tie(sign, true);
  }
  q::u64 bits = 7;
  const q::Integer unit{{1, 0, 0}, false};
  // A large grid product cancels, exposing a negative subnormal.
  const rd::Change cancel[]{{0x1p1023, 0x1p1022, 0x1p1023, 0x1p1023},
                            {-0x1p1023, 0x1p1022, 0., 0.},
                            {-0x1p-537, 0x1p-537, 0., 0.}};
  require(rd::complete_changed(unit, 2046, cancel, 3, bits));
  require(bits == ((q::u64{1} << 63) | 1));
  require(!rd::complete_changed(unit, INT_MAX, nullptr, 0, bits));
  require(!rd::complete_changed(unit, INT_MIN, nullptr, 0, bits));
  require(!rd::complete_changed(unit, 0, nullptr, 1, bits));
  const rd::Change bad{1, std::numeric_limits<double>::infinity(), 1, 1};
  require(!rd::complete_changed(unit, 0, &bad, 1, bits));
  require(bits == ((q::u64{1} << 63) | 1));
  std::mt19937_64 gen(1122050);
  for (int i = 0; i < 4096; ++i) {
    const q::Integer z{{gen(), gen(), gen() >> 13}, bool(i % 2)};
    for (int e : {-2148, -1256, -1200, -1075, -130, 0, 845, 846, 1860}) {
      require(rd::complete_changed(z, e, nullptr, 0, bits));
      require(bits == q::rounded_bits(z, e));
    }
  }
  std::cout << "Sparse corrections and 36864 exact scale comparisons passed\n";
}
