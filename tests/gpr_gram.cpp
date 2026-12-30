// SPDX-License-Identifier: MIT
// Exercise both the certificate alone and its exact completion.
#include "rgsafemath_gram.hpp"

#include <algorithm>
#include <cfenv>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
constexpr double pad = -0x1.1d9p-33;
constexpr int n = 32, ld = n + 3, pitch = n + 4;

void require(bool ok, const char *message) {
  if (!ok)
    throw std::runtime_error(message);
}

bool same(double x, double y) { return std::memcmp(&x, &y, sizeof(x)) == 0; }

struct Counts {
  int cases = 0, words = 0, plain = 0, assisted = 0;
};

void exercise(void *handle, int k, Counts &stats) {
  std::mt19937_64 gen(4471 + k);
  std::vector<double> x(ld * k, pad);
  for (int t = 0; t < k; ++t) {
    for (int i = 0; i < n; ++i) {
      const int bits = 1 + int(gen() % 18);
      const double mant = std::ldexp(double(gen() >> 11), -52) - 1;
      double z = std::ldexp(mant, -bits);
      if (i == 0)
        z = 0;
      if (i == 1)
        z = t < 2 ? 1 : (t == 2 ? 0x1p-59 : 0);
      if (i == 2)
        z = t == 0 ? 1 : (t == 1 ? -1 : (t == 2 ? 0x1p-59 : 0));
      if (i == 3)
        z = t == 0 ? 0x1p-1074 : 0;
      if (i == 4)
        z = t == 0 ? -0.5 : 0;
      if (i == 5)
        z = t == 0 ? 0x1.fffffffffffffp1023 : (t == 1 ? 0x1p-1074 : 0);
      if (i == 6)
        z = t == 0 ? 0x1.fffffffffffffp1023 : 0;
      if (i == 7)
        z = t == 0 ? 0x1p-512 : (t == 1 ? 0x1p-538 : 0);
      if (i == 8)
        z = t == 0 ? 1 : (t == 1 ? 0x1p-26 : (t == 2 ? 0x1p-52 : 0));
      if (i == 9)
        z = t == 0 ? 1 : (t == 1 ? 0x1p-27 : (t == 2 ? 0x1p-53 : 0));
      x[i + ld * t] = z;
    }
  }
  const auto before = x;
  std::vector<double> truth(n * n);
  for (int j = 0; j < n; ++j)
    for (int i = 0; i < n; ++i) {
      rgsafemath::ExactAccumulator<2> acc;
      for (int t = 0; t < k; ++t)
        acc.addProduct(x[i + t * ld], x[j + t * ld]);
      truth[i + n * j] = acc.value();
    }
  require(same(truth[1 + n * 2], 0x1p-118), "unit residual");
  require(same(truth[3 + n * 4], -0.0), "negative underflow");
  require(same(truth[8 + n * 9], 0x1.0000000000001p0), "midpoint");
  require(std::isinf(truth[6 + n * 6]), "overflow");
  const int width = k + 3;
  std::vector<double> rows(n * width, pad), packed(n * pitch, pad);
  for (int i = 0; i < n; ++i)
    for (int t = 0; t < k; ++t)
      rows[i * width + t] = x[i + t * ld];
  for (int j = n - 1; j >= 0; --j)
    rgsafemath::exact_gram_column(n, k, rows.data(), width, 1, packed.data(),
                                   pitch, j, false);
  for (int j = 0; j < n; ++j)
    for (int i = 0; i < pitch; ++i)
      require(same(packed[i + j * pitch], i < n ? truth[i + n * j] : pad),
              "row product differs from the exact dot or changes padding");
  char error[512]{};
  std::vector<double> base;
  for (int correct : {0, 1}) {
    std::vector<double> g(pitch * n, pad);
    uint64_t pending = UINT64_MAX;
    require(!rgsafemath_gram_filter_v1(handle, n, k, x.data(), ld, correct,
                                       g.data(), pitch, &pending, error,
                                       sizeof(error)),
            error);
    uint64_t actual = 0;
    for (int j = 0; j < n; ++j)
      for (int i = 0; i < pitch; ++i) {
        const int pos = i + pitch * j;
        const double v = g[pos];
        if (i >= n) {
          require(same(v, pad), "filter padding");
          continue;
        }
        if (correct && !std::isnan(base[pos]))
          require(same(base[pos], v), "lost prior certificate");
        if (std::isnan(v))
          ++actual;
        else
          require(same(v, truth[i + n * j]), "false certificate");
        require(same(v, g[j + pitch * i]), "asymmetric enclosure");
      }
    require(pending == actual, "undecided count");
    if (!correct)
      base = g;
    (correct ? stats.assisted : stats.plain) += n * n - int(pending);
    std::fill(g.begin(), g.end(), pad);
    uint64_t completed = UINT64_MAX;
    require(!rgsafemath::certified_gram(handle, n, k, x.data(), ld, correct,
                                        g.data(), pitch, &completed, error,
                                        sizeof(error)),
            error);
    require(completed == actual, "fallback count");
    for (int j = 0; j < n; ++j)
      for (int i = 0; i < pitch; ++i)
        require(same(g[i + pitch * j], i < n ? truth[i + n * j] : pad),
                "incorrect completion or padding");
    require(x == before, "input changed");
  }
  stats.words += n * n;
  ++stats.cases;
}

// A certificate and an uncorrected word answer different questions.
// The smaller prefix uses zero shifts. Its successor uses the
// difference of the two scale exponents. Each input is column-major.
void matched_widths(void *handle, int prefix, bool wider) {
  constexpr int powers[] = {55, 59, 63, 66, 70, 74, 77, 81, 84, 88};
  const int e = powers[prefix - 15];
  const int extra = powers[prefix - 14] - e;
  const double k = std::ldexp(1.0, e);
  const double step = std::ldexp(1.0, e - 52);
  const double t = std::ldexp(1.0, -extra);
  const double y = 3 * 0x1p52 * t;
  const double unit = 2 * k * t;
  const double odd = (k + 2 * step) * y;
  const double next = (k + step) * t;
  struct Test {
    double rows[4];
    double exact_word, base_word, wider_word;
    bool plain, corrected, expanded;
  };
  const Test tests[] = {
      // The small coordinate is represented exactly in the residual
      // byte. Even the finer uncorrected input grid rounds it to zero.
      {{k, 0, 0x1p-8, k}, k * 0x1p-8, 0, 0, false, true, false},
      // The leading byte loses the last bit of k+step. The wider grid
      // represents both coordinates exactly.
      {{k, 0, t, k + step}, next, 0, next, false, false, true},
      // Three eighths of a step round down. Refining the input grid
      // moves the product to a tie above an odd significand.
      {{k + 2 * step, y, 3 * t / 4, k},
       odd,
       odd,
       odd + unit,
       true,
       true,
       false},
  };
  for (const auto &test : tests) {
    rgsafemath::ExactAccumulator<2> reference;
    reference.addProduct(test.rows[0], test.rows[1]);
    reference.addProduct(test.rows[2], test.rows[3]);
    require(same(reference.value(), test.exact_word), "two-term reference");
    char error[512]{};
    double output[4]{};
    require(!gpr_training_product_gemm_v1(handle, 0, 1, 2, 2, 2, 1.0, test.rows,
                                          2, test.rows, 2, 0.0, output, 2,
                                          error, sizeof(error)),
            error);
    for (int pos : {1, 2})
      require(same(output[pos], wider ? test.wider_word : test.base_word),
              "uncorrected word on a two-term product");

    for (int corrected : {0, 1}) {
      const bool certified = wider ? (corrected || test.expanded)
                                   : (corrected ? test.corrected : test.plain);
      uint64_t count = UINT64_MAX;
      require(!rgsafemath_gram_filter_v1(handle, 2, 2, test.rows, 2, corrected,
                                         output, 2, &count, error,
                                         sizeof(error)),
              error);
      for (int pos : {1, 2})
        require(certified ? same(output[pos], test.exact_word)
                          : std::isnan(output[pos]),
                "certificate on a two-term product");
      uint64_t fallback = UINT64_MAX;
      require(!rgsafemath::certified_gram(handle, 2, 2, test.rows, 2, corrected,
                                          output, 2, &fallback, error,
                                          sizeof(error)),
              error);
      require(fallback == count && same(output[1], test.exact_word) &&
                  same(output[2], test.exact_word),
              "completed two-term product");
    }
  }
}

void boundary(void *handle) {
  // At full width every scaled nonzero input is a large exact integer.
  // No rounding error is left to justify a fallback.
  constexpr int rows = 3, stride = 5, k = 131068;
  constexpr double tiny = -0x1p-600;
  std::vector<double> x(stride * k, pad);
  for (int t = 0; t < k; ++t) {
    x[t * stride] = t % 2 ? -1 : 1;
    x[t * stride + 1] = 1;
    x[t * stride + 2] = t == 0 ? tiny : 0;
  }
  const double truth[] = {k, 0, tiny, 0, k, tiny, tiny, tiny, 0};
  for (int correction : {0, 1}) {
    char error[512]{};
    std::vector<double> out(stride * rows, pad);
    uint64_t pending = UINT64_MAX;
    require(!rgsafemath_gram_filter_v1(handle, rows, k, x.data(), stride,
                                       correction, out.data(), stride, &pending,
                                       error, sizeof(error)),
            error);
    require(pending == 0, "full-width exact panel left undecided");
    for (int j = 0; j < rows; ++j)
      for (int i = 0; i < stride; ++i)
        require(same(out[i + stride * j], i < rows ? truth[i + rows * j] : pad),
                "incorrect boundary product or padding");
  }
}

void columns() {
  static_assert(RGSAFEMATH_GRAM_MAX_K == 131068);
  constexpr int rows = 2, stride = 3;
  const double tiny = 0x1p-59;
  const double x[] = {1, 1, pad, 1, -1, pad, tiny, tiny, pad};
  double g[] = {pad, pad, pad, pad, pad, pad};
  auto column = [&](int j, bool filtered) {
    rgsafemath::exact_gram_column(rows, 3, x, 1, stride, g, stride, j, filtered);
  };
  rgsafemath::exact_gram_column(rows, 0, nullptr, 0, 1, g, stride, 0, false);
  require(same(g[0], 0) && same(g[1], 0) && same(g[3], 0), "empty rows");
  g[0] = g[1] = g[3] = pad;
  column(1, false);
  require(same(g[4], 2) && same(g[0], pad) && same(g[1], pad) && same(g[3], pad),
          "column ownership");
  column(0, false);
  require(same(g[0], 2) && same(g[1], 0x1p-118) && same(g[3], g[1]),
          "unfiltered cancellation");
  for (int missing : {1, 3}) {
    g[0] = -0.0;
    g[missing] = std::numeric_limits<double>::quiet_NaN();
    column(0, true);
    require(same(g[0], -0.0) && same(g[1], 0x1p-118) && same(g[3], g[1]),
            "completion preserves certified words and fills either triangle");
    require(same(g[2], pad) && same(g[5], pad), "padding changed");
  }
}

void invalid(void *handle) {
  double x = 1, g = pad;
  uint64_t count = 0;
  char err[128]{};
  auto call = [&](int k, int correction) {
    return rgsafemath_gram_filter_v1(handle, 1, k, &x, 1, correction, &g, 1,
                                     &count, err, sizeof(err));
  };
  require(call(0, 0) && call(131069, 1) && call(1, 2), "invalid geometry");
  require(std::fesetround(FE_DOWNWARD) == 0, "directed rounding unavailable");
  require(call(1, 1), "wrong rounding mode");
  require(std::fesetround(FE_TONEAREST) == 0, "failed to restore rounding");
  x = std::numeric_limits<double>::quiet_NaN();
  require(call(1, 0) && same(g, pad), "nonfinite input");
}
} // namespace

int main() {
  columns();
  Counts stats;
  for (int s : {8, 14, 15, 16, 17, 24})
    for (int l2 : {0, 1}) {
      require(setenv("RGSAFEMATH_MODULI", std::to_string(s).c_str(), 1) == 0 &&
                  setenv("RGSAFEMATH_CS_L2", l2 ? "1" : "0", 1) == 0,
              "scale configuration");
      char error[512]{};
      void *handle = gpr_training_product_create_v1(error, sizeof(error));
      require(handle, error);
      for (int k : {3, 32, 255, 256, 257})
        exercise(handle, k, stats);
      if (s == 16 || s == 17)
        matched_widths(handle, 16, s == 17);
      if (s == 24)
        boundary(handle);
      invalid(handle);
      gpr_training_product_destroy_v1(handle);
    }
  for (int prefix : {15, 17, 18, 19, 20, 21, 22, 23}) {
    for (bool wider : {false, true}) {
      for (int l2 : {0, 1}) {
        const std::string s = std::to_string(prefix + wider);
        require(setenv("RGSAFEMATH_MODULI", s.c_str(), 1) == 0 &&
                    setenv("RGSAFEMATH_CS_L2", l2 ? "1" : "0", 1) == 0,
                "two-term scale configuration");
        char error[512]{};
        void *handle = gpr_training_product_create_v1(error, sizeof(error));
        require(handle, error);
        matched_widths(handle, prefix, wider);
        gpr_training_product_destroy_v1(handle);
      }
    }
  }
  require(stats.assisted > stats.plain && stats.assisted < stats.words,
          "exercise correction and fallback");
  std::printf("{\"cases\":%d,\"words\":%d,\"plain\":%d,\"assisted\":%d,"
              "\"false_certificates\":0,\"fallback_errors\":0}\n",
              stats.cases, stats.words, stats.plain, stats.assisted);
}
