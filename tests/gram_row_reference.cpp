// SPDX-License-Identifier: MIT
// Recompute all five Gram bounds for a single coordinate. Independent
// binary arithmetic avoids using the host's subnormal arithmetic.
#include "../integrations/gpu_ozaki/gram_certificate.hpp"
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <random>
#include <stdexcept>
#include <mpfr.h>

namespace {
using Word = std::uint64_t;
constexpr Word unit = Word{1} << 52;
constexpr Word sign = Word{1} << 63;

struct Reference {
  const rgsm::q112::Plan plan = rgsm::q112::make_plan(24);
  mpfr_t x, a, r, t, work, product;
  unsigned accepted = 0, invalid = 0, outside = 0;

  Reference() {
    mpfr_inits2(256, x, a, r, t, work, product, static_cast<mpfr_ptr>(nullptr));
    mpfr_set_ui(product, 1, MPFR_RNDN);
    for (int m : rgsm::q112::moduli)
      if (mpfr_mul_ui(product, product, m, MPFR_RNDN))
        throw std::logic_error("inexact period");
  }
  ~Reference() { mpfr_clears(x, a, r, t, work, product, static_cast<mpfr_ptr>(nullptr)); }

  Word ceiling(mpfr_srcptr v, int shift) {
    mpfr_abs(work, v, MPFR_RNDN);
    mpfr_mul_2si(work, work, shift, MPFR_RNDN);
    return mpfr_get_uj(work, MPFR_RNDU);
  }

  int plane(mpfr_srcptr v, int shift) {
    mpfr_mul_2si(work, v, shift, MPFR_RNDN);
    return int(std::clamp(mpfr_get_si(work, MPFR_RNDN), -128L, 127L));
  }

  void check(Word word, int shift) {
    double value;
    std::memcpy(&value, &word, sizeof word);
    std::int8_t u = 17, v = -17;
    auto row = rgsm::gram::prepare(&value, 1, 1, shift, plan, &u, &v);
    const int e = int((word & ~sign) >> 52);
    Word mag = (word % unit) + (e ? unit : 0);
    if (mpfr_set_uj_2exp(x, mag, std::max(1, e) - 1075 + shift, MPFR_RNDN))
      throw std::logic_error("inexact input");
    mpfr_mul_2si(t, x, 1074, MPFR_RNDN);
    if (e == 2047 || !mpfr_integer_p(t) || mpfr_cmp_ui_2exp(x, 1, 92) >= 0 ||
        shift < -2048 || shift > 2048) {
      if (row.valid || u != 17 || v != -17)
        throw std::logic_error("invalid scaling");
      ++invalid;
      return;
    }
    if (word & sign)
      mpfr_neg(x, x, MPFR_RNDN);
    mpfr_rint(a, x, MPFR_RNDN);
    mpfr_sub(r, x, a, MPFR_RNDN);
    const int binade = mpfr_zero_p(a) ? 0 : int(mpfr_get_exp(a));
    const int grid = std::max(14, binade - 52);
    const int power = std::max(8, binade - 7);
    const int lo = plane(r, 8), hi = plane(a, -power);
    if (u != lo || v != hi || row.power != power || row.grid != grid ||
        row.error != ceiling(r, 42) || row.a != ceiling(a, -grid))
      throw std::logic_error("planes or norms");
    mpfr_set_si_2exp(t, lo, -8, MPFR_RNDN);
    if (row.error_head != ceiling(t, 42))
      throw std::logic_error("correction norm");
    mpfr_sub(t, r, t, MPFR_RNDN);
    if (row.error_tail != ceiling(t, 42))
      throw std::logic_error("error tail");
    mpfr_set_si_2exp(t, hi, power, MPFR_RNDN);
    mpfr_sub(t, a, t, MPFR_RNDN);
    if (row.tail != ceiling(t, -grid))
      throw std::logic_error("integer tail");
    mpfr_set_uj_2exp(t, row.a, grid, MPFR_RNDN);
    mpfr_sqr(t, t, MPFR_RNDN);
    mpfr_mul_2si(t, t, 1, MPFR_RNDN);
    if (row.valid != (mpfr_cmp(t, product) < 0))
      throw std::logic_error("period bound");
    const auto plain = rgsm::gram::prepare(&value, 1, 1, shift, plan, nullptr, nullptr);
    if (plain.valid != row.valid || plain.a != row.a || plain.error != row.error)
      throw std::logic_error("uncorrected row");
    if (row.valid)
      ++accepted;
    else
      ++outside;
  }
};
} // namespace

int main() {
  Reference ref;
  for (int e = 0; e < 2048; ++e)
    for (Word f : {Word{0}, Word{1}, unit / 2, unit - 1})
      for (Word s : {Word{0}, sign})
        for (int target : {-52, 0, 1, 980, 981, 1022, 1023, 1114, 1115})
          ref.check(s | (Word(e) << 52) | f, target - e);
  std::mt19937_64 random(112);
  for (int i = 0; i < 65536; ++i) {
    const Word w = random();
    ref.check(w, int(random() % 140) + 977 - int((w & ~sign) >> 52));
  }
  for (int shift : {-2049, -2048, 2048, 2049})
    for (Word word : {Word{0}, Word{1}, unit})
      ref.check(word, shift);
  if (!ref.accepted || !ref.invalid || !ref.outside)
    throw std::logic_error("missing case");
  std::cout << ref.accepted << " accepted, " << ref.invalid << " invalid scales, "
            << ref.outside << " outside period\n";
}
