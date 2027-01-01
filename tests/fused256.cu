// SPDX-License-Identifier: MIT
#include "../integrations/gpu_ozaki/gram256.cuh"
#include "panel_memory.cuh"
#include <cmath>
#include <fstream>
#include <limits>
#include <random>

namespace p = rgsm::round24::panel256;
namespace r = rgsm::round24;
namespace q = rgsm::q112;
using r::u64;
namespace {
using namespace panel_test;

struct Record {
  u64 c, rlo, rhi, target;
  q::Integer z;
  int shift;
  bool certain;
};
__global__ void validate(const Record *records, int n, int *errors) {
  const int i = threadIdx.x + blockIdx.x * blockDim.x;
  if (i >= n)
    return;
  const auto v = records[i];
  u64 word = 0;
  const auto radius = (r::u128(v.rhi) << 64) | v.rlo;
  const bool determined = r::certify_update(v.c, v.z, v.shift, radius, word);
  if (r::rounded_update_bits(v.c, v.z, v.shift) != v.target ||
      v.certain != determined || (determined && word != v.target))
    atomicAdd(errors, 1);
}

void vectors(const char *path) {
  std::ifstream in(path);
  std::vector<Record> input;
  while (in >> std::ws && !in.eof()) {
    Record row{};
    require(bool(in >> row.c >> row.shift >> row.z.negative >> row.z.word[0] >>
                 row.z.word[1] >> row.z.word[2] >> row.rlo >> row.rhi >>
                 row.target >> row.certain),
            "malformed reference");
    input.push_back(row);
  }
  require(in.eof() && !input.empty(), "missing reference");
  Memory<Record> data(input.size());
  data.h.swap(input);
  data.put();
  Memory<int> errors(1);
  errors.put();
  validate<<<(data.h.size() + 127) / 128, 128>>>(data.p, int(data.h.size()),
                                                 errors.p);
  check(cudaGetLastError());
  errors.get();
  require(!errors.h[0], "translated reference");
  std::printf("%zu exact update vectors.\n", data.h.size());
}

u64 bits(double value) {
  u64 t;
  std::memcpy(&t, &value, sizeof t);
  return t;
}

enum Case { cancellation, low_bits, small, arbitrary };

void exercise(p::Gram &gram, int n, Case which) {
  int ldx = n + 13, ld = n + 5;
  Memory<double> x(ldx * 256), y(ld * n);
  const double tiny = std::numeric_limits<double>::denorm_min();
  const double big = std::numeric_limits<double>::max();
  std::mt19937_64 g(1439831 + n);
  const auto random = [&]() {
    return std::ldexp(double(int(g() % 2049) - 1024), int(g() % 251) - 200);
  };
  for (int i = 0; i < n; ++i) {
    if (which == cancellation) {
      x.h[i] = 0x1p88;
      x.h[i + 255 * ldx] = i & 1 ? -0.5 : 0.5;
    } else if (which == low_bits) {
      x.h[i] = 1;
      x.h[i + 127 * ldx] = (i & 1 ? -1.0 : 1.0) * 0x1p-44;
    } else if (which == small) {
      x.h[i] = big;
      x.h[i + ldx] = i & 1 ? big : -big;
      x.h[i + 2 * ldx] = i & 1 ? tiny : 0.5;
      x.h[i + 3 * ldx] = i % 3 == 0 ? tiny : -tiny;
    } else {
      for (int k = 0; k < 256; ++k)
        x.h[i + k * ldx] = random();
    }
    x.h[n + (i % 256) * ldx] = big;
  }
  for (int j = 0; j < n; ++j)
    for (int i = 0; i < ld; ++i)
      y.h[i + ld * j] = i < j || i >= n         ? -0.0
                        : which == cancellation ? 0x1p176
                        : which == low_bits     ? 1.
                        : which == small        ? (i % 2 ? 0. : tiny)
                                                : random();
  const auto initial = y.h;
  auto expected = initial;
  int changed = 0;
  for (int j = 0; j < n; ++j) {
    for (int i = j; i < n; ++i) {
      rgsafemath::ExactAccumulator<2> dot, sum;
      const int l = i + j * ld;
      sum.add(initial[l]);
      for (int k = 0; k < 256; ++k) {
        const auto a = x.h[i + ldx * k], b = x.h[j + ldx * k];
        dot.addProduct(a, b);
        sum.addProduct(-a, b);
      }
      expected[l] = sum.value();
      changed += bits(initial[l] - dot.value()) != bits(expected[l]);
    }
  }
  if (which == low_bits || which == cancellation)
    require(changed == n * (n + 1) / 2, "separate subtraction");
  x.put();
  int reference_pending = -1;
  for (auto mode : {p::Reader::linear, p::Reader::adaptive, p::Reader::fixed,
                    p::Reader::compact}) {
    y.h = initial;
    y.put();
    gram.enqueue(n, x.p, ldx, y.p, ld, p::Operation::fused, mode);
    const int pending = gram.finish();
    if (reference_pending < 0)
      reference_pending = pending;
    require(pending == reference_pending, "inconsistent fused completion");
    if (which == cancellation)
      require(pending == n * (n + 1) / 2, "full translated queue");
    if (which == low_bits)
      require(!pending, "unexpected translated queue");
    y.get();
    for (int i = 0; i < ld * n; ++i) {
      if (bits(y.h[i]) != bits(expected[i])) {
        std::fprintf(stderr, "mode %d case %d index %d got %a expected %a\n",
                     int(mode), int(which), i, y.h[i], expected[i]);
        throw std::runtime_error("translated update");
      }
    }
  }
  std::printf("n %d, case %d, %d changed updates in %d lower entries\n", n,
              int(which), changed, n * (n + 1) / 2);
  y.h = initial;
  y.h[n - 1] = std::numeric_limits<double>::infinity();
  y.put();
  gram.enqueue(n, x.p, ldx, y.p, ld, p::Operation::fused);
  try {
    gram.finish();
  } catch (const std::domain_error &) {
    return;
  }
  throw std::runtime_error("accepted infinite addend");
}
} // namespace
int main(int argc, char **argv) {
  try {
    if (argc > 2)
      throw std::runtime_error("usage: fused256 [vectors]");
    p::Gram gram(257);
    exercise(gram, 257, cancellation);
    exercise(gram, 31, low_bits);
    exercise(gram, 45, small);
    exercise(gram, 123, arbitrary);
    if (argc == 2)
      vectors(argv[1]);
  } catch (const std::exception &e) {
    std::fprintf(stderr, "%s\n", e.what());
    return EXIT_FAILURE;
  }
}
