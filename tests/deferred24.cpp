// SPDX-License-Identifier: MIT
// Validate the interval certificate against the exact sum after reduction.
#include "../integrations/gpu_ozaki/deferred24.hpp"
#include <array>
#include <cstdio>
#include <fstream>

namespace {
namespace r = rgsm::round24;
using r::u64;
using Vec = std::vector<double>;
const auto plan = rgsm::range24::make_plan();
const auto view = rgsm::range24::view(plan, plan.entries.data());
std::array<std::size_t, 4> routes{};
std::size_t short_reads = 0, dots = 0;

void require(bool ok, const char *why) {
  if (!ok)
    throw std::runtime_error(why);
}

double number(u64 w) {
  double x;
  std::memcpy(&x, &w, sizeof x);
  return x;
}

r::Stored check(const Vec &a, const Vec &b) {
  r::Row x(a.data(), a.size()), y(b.data(), b.size());
  int sums[24]{};
  for (int k = 0; k < 24; ++k) {
    int p[3]{};
    for (std::size_t i = 0; i < a.size(); ++i)
      p[i % 3] += x.channel(k)[i] * y.channel(k)[i];
    for (int part : p)
      sums[k] += part % rgsm::q112::moduli[k];
  }
  const auto s = r::finish_deferred(view, x, y, sums);
  const auto sequential = r::defer(view, x, y);
  require(s.record.words() == sequential.record.words() &&
              s.examined == sequential.examined &&
              s.lookups == sequential.lookups &&
              s.decision == sequential.decision,
          "distributed record");
  rgsafemath::ExactAccumulator<2> exact;
  for (std::size_t i = 0; i < a.size(); ++i)
    exact.addProduct(a[i], b[i]);
  require(s.record.words() == r::DeferredDot(exact).words(),
          "record endpoints");
  require(s.lookups == 48 ||
              (s.lookups == 40 && s.decision == r::Decision::enclosure &&
               !s.examined),
          "read count");
  ++routes.at(std::size_t(s.decision));
  short_reads += s.lookups == 40;
  ++dots;
  return s;
}

void cases() {
  require(check({}, {}).record.update(1) == 1, "empty");
  const auto simple = check({1, 0x1p-44}, {1, -0x1p-44});
  require(simple.record.update(1) == 0x1p-88 && simple.record.rounded() == 1,
          "cancellation");
  for (int n : {3, 256, 131071}) {
    Vec a(n), b(n);
    a[0] = b[0] = b[1] = 1;
    a[1] = 0x1p-89;
    const auto p = check(a, b);
    require(p.record.update(1) == -a[1] && p.examined == 1, "lost coordinate");
    require(p.decision ==
                (n == 3 ? r::Decision::exact : r::Decision::correction),
            "completion");
    b[1] = 0;
    require(check(a, b).decision == r::Decision::coordinate_bound,
            "coordinate radius");
  }
  const double tiny = number(1), big = std::numeric_limits<double>::max();
  check({tiny}, {tiny});
  check({big, big}, {big, -big});
  check({big, big}, {big, big});
  const auto p = check({big, big}, {1, 1});
  require(p.record.update(big) == -big, "finite after overflow");
  r::Row x(&tiny, 1), y(nullptr, 0);
  try {
    r::defer(view, x, y);
    require(false, "unequal sizes");
  } catch (const std::invalid_argument &) {
  }
  try {
    r::finish_deferred(view, x, x, nullptr);
    require(false, "null sums");
  } catch (const std::invalid_argument &) {
  }
}

void vectors(const char *filename) {
  std::ifstream in(filename);
  require(bool(in), "input");
  std::size_t n, count, read = 0;
  while (in >> std::dec >> n >> count) {
    u64 hi, lo, s;
    require(n && n <= r::Row::max_size && count &&
                bool(in >> std::hex >> hi >> lo >> s),
            "header");
    Vec a(n), b(n);
    for (std::size_t i = 0; i < n; ++i) {
      u64 x, y;
      require(bool(in >> x >> y), "coordinate");
      a[i] = number(x);
      b[i] = number(y);
    }
    auto saved = check(a, b);
    require(saved.record.words() == std::array<u64, 2>{hi, lo} &&
                r::detail::encoding(saved.record.rounded()) == s,
            "integer record");
    for (std::size_t i = 0; i < count; ++i) {
      u64 q, ans;
      require(bool(in >> q >> ans), "query");
      require(r::detail::encoding(saved.record.update(number(q))) == ans,
              "query answer");
    }
    ++read;
  }
  require(in.eof() && read, "incomplete file");
}
} // namespace

int main(int argc, char **argv) {
  cases();
  for (int i = 1; i < argc; ++i)
    vectors(argv[i]);
  std::printf("%zu dots, %zu at 40, %zu at 48, decisions %zu %zu %zu %zu\n",
              dots, short_reads, dots - short_reads, routes[0], routes[1],
              routes[2], routes[3]);
}
