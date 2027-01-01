// SPDX-License-Identifier: MIT
#include "../integrations/gpu_ozaki/gram256.cuh"
#include "panel_memory.cuh"
#include <cmath>
#include <limits>
#include <random>

namespace p = rgsm::round24::panel256;
namespace {
using namespace panel_test;
using rgsm::round24::u64;

template <class Error, class F> void reject(F f) {
  try {
    f();
  } catch (const Error &) {
    return;
  }
  throw std::runtime_error("accepted invalid call");
}

u64 bits(double value) {
  u64 word;
  std::memcpy(&word, &value, sizeof word);
  return word;
}

struct Stream {
  cudaStream_t s{};
  Stream() { check(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking)); }
  ~Stream() { cudaStreamDestroy(s); }
  Stream(const Stream &) = delete;
  Stream &operator=(const Stream &) = delete;
};

void workspace(cudaStream_t stream) {
  const auto bad = static_cast<p::Reader>(99);
  reject<std::invalid_argument>([&] { p::Gram plan(1, stream, bad); });
  Memory<double> x(256), y(1);
  x.h[0] = 3;
  x.put();
  check(cudaDeviceSynchronize());
  for (auto mode : {p::Reader::compact, p::Reader::linear}) {
    p::Gram gram(1, stream, mode);
    require(gram.lookup_bytes() == 0, "eager table allocation");
    reject<std::invalid_argument>(
        [&] { gram.enqueue(1, x.p, 1, y.p, 1, p::Operation::product, bad); });
    gram.enqueue(1, x.p, 1, y.p, 1);
    require(gram.finish() == 0 && !gram.lookup_bytes(), "default reader");
    y.get();
    require(y.h[0] == 9, "product without a table");
    gram.enqueue(1, x.p, 1, y.p, 1, p::Operation::fused, p::Reader::fixed);
    require(gram.finish() == 0 && gram.lookup_bytes() == 75000,
            "missing table on first use");
    y.get();
    require(bits(y.h[0]) == 0, "fused update after reader change");
    gram.enqueue(1, x.p, 1, y.p, 1, p::Operation::subtract);
    require(gram.finish() == 0 && gram.lookup_bytes() == 75000, "table cache");
    y.get();
    require(y.h[0] == -9, "restored default reader");
  }
}

int exercise(p::Gram &gram, int n, bool ties, int &changed) {
  const int ldx = n + 3, ldy = n + 7;
  Memory<double> x(ldx * 256), y(ldy * n);
  std::mt19937_64 rng(193471 + n);
  auto put = [&](int i, int k, double value) { x.h[i + k * ldx] = value; };
  const double big = std::numeric_limits<double>::max();
  const double tiny = std::numeric_limits<double>::denorm_min();
  for (int i = 0; i < n; ++i) {
    if (ties) {
      // 5*2^175 + 2^124 lies at a midpoint. The final coordinate
      // rounds to zero for every row. Every pair needs completion.
      put(i, 0, 0x1.8p88);
      put(i, 1, 0x1p87);
      put(i, 2, 0x1p62);
      put(i, 255, (i & 1) ? -0.5 : 0.5);
    } else if (i < 2) {
      put(i, 0, big);
      put(i, 1, i ? -big : big);
      put(i, 2, i ? 1 : -tiny);
    } else if (i == 2) {
      put(i, 0, -tiny);
      put(i, 2, tiny);
    } else if (i > 3) {
      for (int k = 0; k < 256; ++k) {
        const auto a = static_cast<int>(rng() % 2001) - 1000;
        put(i, k, std::ldexp(double(a), int(rng() % 153) - 92));
      }
    }
  }
  for (int k = 0; k < 256; ++k)
    put(n, k, std::numeric_limits<double>::infinity());
  for (std::size_t k = 0; k < y.h.size(); ++k)
    y.h[k] =
        k % 11 == 0 ? -0.0 : std::ldexp(double(k % 257 + 1), int(k % 220) - 32);
  const auto start = y.h;
  auto ref = start;
  for (int j = 0; j < n; ++j) {
    for (int i = j; i < n; ++i) {
      rgsafemath::ExactAccumulator<2> exact;
      for (int k = 0; k < 256; ++k)
        exact.addProduct(x.h[i + ldx * k], x.h[j + ldx * k]);
      ref[i + ldy * j] = exact.value();
    }
  }
  x.put();
  int count = -1;
  for (auto reader :
       {p::Reader::adaptive, p::Reader::fixed, p::Reader::linear,
        p::Reader::compact}) {
    for (auto operation : {p::Operation::product, p::Operation::subtract}) {
      y.h = start;
      y.put();
      check(cudaDeviceSynchronize());
      gram.enqueue(n, x.p, ldx, y.p, ldy, operation, reader);
      reject<std::logic_error>([&] { gram.enqueue(n, x.p, ldx, y.p, ldy); });
      const int queued = gram.finish();
      if (ties)
        require(queued == n * (n + 1) / 2, "queue coverage");
      if (count < 0)
        count = queued;
      require(queued == count, "completion count");
      y.get();
      for (int j = 0; j < n; ++j)
        for (int i = 0; i < ldy; ++i) {
          const int l = i + j * ldy;
          double word = ref[l];
          if (operation == p::Operation::subtract && i >= j && i < n)
            word = start[l] - word;
          if (bits(y.h[l]) != bits(word)) {
            std::fprintf(stderr, "n %d i %d j %d got %a expected %a\n", n, i, j,
                         y.h[l], word);
            throw std::runtime_error("incorrect Gram result or stray store");
          }
          if (i >= j && i < n)
            ++changed;
        }
      reject<std::logic_error>([&] { gram.finish(); });
    }
  }

  reject<std::invalid_argument>([&] { gram.enqueue(0, x.p, ldx, y.p, ldy); });
  reject<std::invalid_argument>([&] { gram.enqueue(258, x.p, 258, y.p, 258); });
  reject<std::invalid_argument>([&] { gram.enqueue(n, x.p, n - 1, y.p, ldy); });
  reject<std::invalid_argument>([&] { gram.enqueue(n, x.p, ldx, y.p, n - 1); });
  reject<std::invalid_argument>([&] { gram.enqueue(n, x.p, ldx, x.p, ldx); });
  reject<std::invalid_argument>(
      [&] { gram.enqueue(n, nullptr, ldx, y.p, ldy); });
  for (double bad : {std::numeric_limits<double>::quiet_NaN(),
                     std::numeric_limits<double>::infinity()}) {
    put(n - 1, 255, bad);
    x.put();
    y.h = start;
    y.put();
    check(cudaDeviceSynchronize());
    gram.enqueue(n, x.p, ldx, y.p, ldy);
    reject<std::domain_error>([&] { gram.finish(); });
    y.get();
    require(std::memcmp(start.data(), y.h.data(),
                        start.size() * sizeof(double)) == 0,
            "invalid input changes output");
  }
  return count;
}
} // namespace

int main() {
  try {
    Stream stream;
    reject<std::invalid_argument>([] { p::Gram plan(0); });
    reject<std::invalid_argument>([] { p::Gram plan(INT_MAX); });
    workspace(stream.s);
    p::Gram gram(257, stream.s);
    require(gram.lookup_bytes() == 75000, "default table workspace");
    int count = 0, pending = 0;
    for (int n : {1, 3, 4, 17, 32, 91, 257})
      for (bool ties : {true, false})
        pending += exercise(gram, n, ties, count);
    std::printf("Checked %d lower entries in eight variants. %d exact dots per "
                "variant.\n",
                count, pending);
  } catch (const std::exception &e) {
    std::fprintf(stderr, "%s\n", e.what());
    return EXIT_FAILURE;
  }
}
