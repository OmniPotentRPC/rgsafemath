// SPDX-License-Identifier: MIT
// Recompute both subtractions from the original products at every spacing.
#include "../integrations/gpu_ozaki/adjacent_dot.hpp"
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <limits>
#include <stdexcept>

namespace {
using rgsm::round24::AdjacentDot;
using rgsm::round24::DeferredDot;
using Sum = rgsafemath::ExactAccumulator<2>;
using Word = std::uint64_t;
constexpr Word unit = Word{1} << 52;
constexpr Word sign = Word{1} << 63;
constexpr double tiny = std::numeric_limits<double>::denorm_min();
constexpr double large = std::numeric_limits<double>::max();
constexpr double inf = std::numeric_limits<double>::infinity();

Word bits(double value) {
  Word word;
  std::memcpy(&word, &value, sizeof word);
  return word;
}

double number(Word word) {
  double value;
  std::memcpy(&value, &word, sizeof value);
  return value;
}

void require(bool ok, const char *reason) {
  if (!ok)
    throw std::runtime_error(reason);
}

struct Mesh {
  unsigned cases = 0, outside = 0, negative_zero = 0, positive_zero = 0;
  std::array<AdjacentDot, 4> batch;
  std::array<std::array<Word, 3>, 4> expected{};

  explicit Mesh(AdjacentDot zero) : batch{zero, zero, zero, zero} {}

  void compare(unsigned used) {
    const auto decoded = AdjacentDot::unpack(AdjacentDot::pack(batch));
    for (unsigned i = 0; i < used; ++i) {
      require(decoded[i].words() == batch[i].words(), "packed words");
      const auto answers = decoded[i].updates();
      require(bits(decoded[i].rounded()) == expected[i][0], "rounded dot");
      require(bits(answers[0]) == expected[i][1], "lower neighbor");
      require(bits(answers[1]) == expected[i][2], "upper neighbor");
    }
  }

  void check(double s, double gap, double factor, int perturb) {
    // The last product is either zero or one unit of the exact accumulator.
    // Its sign decides which side of a midpoint the sum lies on.
    Sum value;
    value.add(s);
    value.addProduct(gap, factor);
    value.addProduct(perturb * tiny, tiny);
    const double center = value.value();
    const DeferredDot saved(value);
    if (std::abs(center) >= large) {
      try {
        (void)AdjacentDot(saved);
      } catch (const std::domain_error &) {
        ++outside;
        return;
      }
      throw std::logic_error("missing finite neighbor");
    }
    const auto answer = [&](double direction) {
      Sum result;
      result.add(std::nextafter(center, direction));
      result.add(-s);
      result.addProduct(-gap, factor);
      result.addProduct(-perturb * tiny, tiny);
      return bits(result.value());
    };
    const unsigned row = cases % 4;
    batch[row] = AdjacentDot(saved);
    expected[row] = {bits(center), answer(-inf), answer(inf)};
    negative_zero += bits(center) == sign;
    positive_zero += bits(center) == 0;
    if (++cases % 4 == 0)
      compare(4);
  }
};
} // namespace

int main() {
  Mesh mesh(AdjacentDot::from_words(0, 0));
  for (Word e = 0; e < 2047; ++e)
    for (Word f : {Word{0}, Word{1}, Word{2}, unit / 2, unit - 2, unit - 1})
      for (Word bit : {Word{0}, sign}) {
        const double s = number(bit | (e * unit + f));
        for (double direction : {-inf, inf}) {
          const double neighbor = std::nextafter(s, direction);
          const double gap = std::isfinite(neighbor)
                                 ? neighbor - s
                                 : s - std::nextafter(s, 0.);
          for (double factor : {0., 0x1p-55, 0x1p-54, 0x1p-53, 0x1.8p-53,
                                0.25, 0x1.fffffffffffffp-2, 0.5})
            for (int perturb : {-1, 0, 1})
              mesh.check(s, gap, factor, perturb);
        }
      }
  if (mesh.cases % 4)
    mesh.compare(mesh.cases % 4);
  require(mesh.cases + mesh.outside == 2047U * 6 * 2 * 2 * 8 * 3, "mesh size");
  require(mesh.outside && mesh.negative_zero && mesh.positive_zero, "edge cases");
  std::cout << mesh.cases << " records, " << mesh.outside << " rejected, "
            << mesh.negative_zero << " negative and " << mesh.positive_zero
            << " positive zero centers\n";
}
