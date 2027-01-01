// SPDX-License-Identifier: MIT
// Check classification without evaluating nonfinite floating-point literals.
#include "../integrations/gpridge/rgsafemath_kernel_exp.hpp"
#include "../integrations/gpu_ozaki/gram_certificate.hpp"
#include <cstdint>
#include <cstring>
#include <stdexcept>

namespace {
using Word = std::uint64_t;
constexpr Word sign = Word{1} << 63;
constexpr Word unit = Word{1} << 52;
constexpr Word inf = 2047 * unit;
constexpr Word one = 1023 * unit;
constexpr Word mark = sign | one;

double number(Word bits) {
  double x;
  std::memcpy(&x, &bits, sizeof x);
  return x;
}

Word bits(double x) {
  Word w;
  std::memcpy(&w, &x, sizeof w);
  return w;
}

void check_kernel(Word input, bool valid, Word expected) {
  Word out = mark;
  double y = number(mark);
  using namespace rgsm::covariance;
  if (enclosed_kernel_exp_bits(input, out) != valid || out != expected ||
      enclosed_kernel_exp(number(input), y) != valid || bits(y) != expected)
    throw std::logic_error("kernel classification or rounding");
}
} // namespace

int main() {
  const auto plan = rgsm::q112::make_plan(24);
  for (Word s : {Word{0}, sign}) {
    for (Word payload : {Word{0}, Word{1}, unit / 2, unit - 1}) {
      const Word word = s | inf | payload;
      check_kernel(word, false, mark);
      const double row[] = {1., number(word), 2.};
      std::int8_t u[3] = {7, 8, 9}, v[3] = {-7, -8, -9};
      if (rgsm::gram::prepare(row, 1, 3, 0, plan, u, v).valid ||
          u[0] != 7 || v[0] != -7 || u[2] != 9 || v[2] != -9)
        throw std::logic_error("nonfinite row");
    }
    check_kernel(s, true, one);
    for (Word m : {Word{1}, unit - 1, unit, 969 * unit}) {
      check_kernel(s | m, s != 0, s ? one : mark);
      const double row[] = {number(s | m), 1., number(m), 2., number(sign | m)};
      std::int8_t u[3] = {7, 8, 9}, v[3] = {-7, -8, -9};
      auto r = rgsm::gram::prepare(row, 2, 3, 0, plan, u, v);
      if (!r.valid || r.a || r.tail || r.error != 2 || r.error_tail != 2 || r.error_head)
        throw std::logic_error("three nonzero residuals");
      for (int j = 0; j < 3; ++j)
        if (u[j] || v[j])
          throw std::logic_error("tiny plane");
    }
    const double tiny = number(s | 1);
    if (rgsm::gram::prepare(&tiny, 1, 1, -1, plan, nullptr, nullptr).valid)
      throw std::logic_error("discarded bit");
    auto r = rgsm::gram::prepare(&tiny, 1, 1, 1074, plan, nullptr, nullptr);
    if (!r.valid || r.a != 1 || r.error)
      throw std::logic_error("exact scale to unity");
  }
  check_kernel(sign | (969 * unit + 1), true, one - 1);
  check_kernel(bits(-745.), true, 1);
  check_kernel(bits(-746.), true, 0);
}
