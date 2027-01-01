// SPDX-License-Identifier: MIT
// Compare the kernel enclosure with both directed MPFR endpoints.
// Construct the operands and round the endpoints with integers so
// subnormals survive the floating-point settings of the caller.
#include "../integrations/gpridge/rgsafemath_kernel_exp.hpp"
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <random>
#include <stdexcept>
#include <mpfr.h>

namespace {
using Word = std::uint64_t;
constexpr Word sign = Word{1} << 63;
constexpr Word unit = Word{1} << 52;
constexpr Word infinity = 2047 * unit;

double number(Word v) {
  double x;
  std::memcpy(&x, &v, sizeof x);
  return x;
}

Word bits(double x) {
  Word v;
  std::memcpy(&v, &x, sizeof v);
  return v;
}

Word encode(mpfr_ptr y) {
  if (mpfr_zero_p(y) || mpfr_get_exp(y) < -1074)
    return 0;
  // The exponential is in (0, 1]. A carry from the rounded
  // significand increases the binade, including at minimum normal.
  const int e = std::max(-1022, int(mpfr_get_exp(y)) - 1);
  if (mpfr_mul_2si(y, y, 52 - e, MPFR_RNDN))
    throw std::logic_error("inexact endpoint scaling");
  return (Word(e + 1022) << 52) + mpfr_get_uj(y, MPFR_RNDN);
}

struct Reference {
  mpfr_t x, lo, hi;
  unsigned accepted = 0, rejected = 0, subnormal = 0, zero = 0;

  Reference() { mpfr_inits2(192, x, lo, hi, static_cast<mpfr_ptr>(nullptr)); }
  ~Reference() { mpfr_clears(x, lo, hi, static_cast<mpfr_ptr>(nullptr)); }

  void check(Word v) {
    double out = -1;
    const bool ok = rgsm::covariance::enclosed_kernel_exp(number(v), out);
    const Word m = v & ~sign;
    if (m >= infinity || (v && !(v & sign))) {
      ++rejected;
      if (ok || bits(out) != bits(-1.0))
        throw std::logic_error("invalid kernel argument");
      return;
    }
    const int field = int(m >> 52);
    const Word significand = m % unit + (field ? unit : 0);
    if (mpfr_set_uj_2exp(x, significand, std::max(1, field) - 1075, MPFR_RNDN))
      throw std::logic_error("inexact input");
    mpfr_neg(x, x, MPFR_RNDN);
    mpfr_exp(lo, x, MPFR_RNDD);
    mpfr_exp(hi, x, MPFR_RNDU);
    const Word a = encode(lo), b = encode(hi);
    if (a != b)
      throw std::logic_error("ambiguous reference");
    if (!ok || bits(out) != a) {
      std::cerr << std::hex << v << " gives " << bits(out) << ", expected " << a << '\n';
      throw std::logic_error("kernel word");
    }
    ++accepted;
    subnormal += a && a < unit;
    zero += a == 0;
  }
};
} // namespace

int main() {
  Reference ref;
  for (Word e = 0; e < 2048; ++e)
    for (Word f : {Word{0}, Word{1}, unit / 2, unit - 1})
      for (Word s : {Word{0}, sign})
        ref.check(s | (e << 52) | f);
  for (double x : {-0x1p-54, -0.5, -1., -708., -710., -744., -745., -746., -747.})
    for (int i = -256; i <= 256; ++i)
      ref.check(bits(x) + i);
  // Concentrate on the transition from normal to subnormal and zero.
  std::mt19937_64 gen(186);
  for (unsigned i = 0; i < 65536; ++i) {
    ref.check(bits(-700.) + gen() % (bits(-750.) - bits(-700.)));
    ref.check(sign | ((969 + gen() % 64) << 52) | (gen() % unit));
  }
  if (!ref.rejected || !ref.subnormal || !ref.zero)
    throw std::logic_error("missing edge cases");
  std::cout << ref.accepted << " words, " << ref.subnormal << " subnormal, "
            << ref.zero << " zero, " << ref.rejected << " rejected\n";
}
