// SPDX-License-Identifier: MIT
#include "../integrations/gpu_ozaki/pack256.cuh"

#include <cstdio>
#include <limits>
#include <random>

namespace rd = rgsm::round24;
namespace p = rd::panel256;
using rd::u128;
using rd::u64;
namespace {
void require(bool value, const char *why) {
  if (!value)
    throw std::runtime_error(why);
}
void check(cudaError_t status) {
  require(status == cudaSuccess, cudaGetErrorString(status));
}

template <class T> struct Memory {
  T *p;
  std::vector<T> h;
  explicit Memory(std::size_t n) : h(n) {
    check(cudaMalloc(&p, n * sizeof(T)));
  }
  Memory(const Memory &) = delete;
  Memory &operator=(const Memory &) = delete;
  ~Memory() { cudaFree(p); }
  void put() {
    check(
        cudaMemcpy(p, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice));
  }
  void get() {
    check(
        cudaMemcpy(h.data(), p, h.size() * sizeof(T), cudaMemcpyDeviceToHost));
  }
};

struct Radii {
  u128 initial, refined;
};
__global__ void bounds(int n, int ld, const double *values,
                       const p::RowInfo *rows, const p::Mask *mask,
                       Radii *radii) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n)
    return;
  const int j = (i + 103) % n;
  radii[i] = {p::input_radius(rows[i], rows[j]),
              p::coordinate_radius(values, ld, rows, mask, i, j)};
}

double from_bits(u64 word) {
  double value;
  std::memcpy(&value, &word, sizeof word);
  return value;
}
u128 magnitude(const rd::Row &x, int k) {
  return u128(std::abs(std::ldexp(x.grid()[k], x.scale())));
}
u128 refined(const rd::Row &x, const rd::Row &y) {
  u128 quarters = 0;
  for (int k = 0; k < 256; ++k) {
    const bool a = x.grid()[k] != x.original()[k];
    const bool b = y.grid()[k] != y.original()[k];
    if (a)
      quarters += 2 * magnitude(y, k);
    if (b)
      quarters += 2 * magnitude(x, k);
    quarters += a && b;
  }
  return (quarters + 3) / 4;
}
} // namespace

int main() {
  constexpr int n = 8192, ld = n + 7;
  Memory<double> x(ld * 256);
  Memory<std::int8_t> bytes(24 * n * 256);
  Memory<p::RowInfo> rows(n);
  Memory<p::Mask> masks(n);
  Memory<Radii> radius(n);
  Memory<int> error(1);
  std::mt19937_64 gen(2562026);
  for (int k = 0; k < 256; ++k) {
    auto *col = x.h.data() + k * ld;
    col[1] = std::numeric_limits<double>::max();
    col[2] = std::numeric_limits<double>::denorm_min();
    col[3] = -0.0;
    for (int e = 1; e < 2047; ++e) {
      const u64 base = u64(e) << 52;
      const int offset = 3 * e + 1;
      col[offset] = from_bits(base - 1);
      col[offset + 1] = from_bits(base);
      col[offset + 2] = from_bits(base + 1);
    }
    for (int i = 6142; i < n; ++i) {
      u64 v = gen();
      if (((v >> 52) & 2047) == 2047)
        v ^= u64{1} << 52;
      col[i] = from_bits(v);
    }
  }
  x.put();
  error.put();
  p::pack<<<n, 256>>>(n, ld, x.p, bytes.p, rows.p, masks.p, error.p);
  check(cudaGetLastError());
  bounds<<<n / 128, 128>>>(n, ld, x.p, rows.p, masks.p, radius.p);
  check(cudaGetLastError());
  error.get();
  require(!error.h[0], "rejected a finite panel");
  rows.get();
  bytes.get();
  masks.get();
  radius.get();
  for (int i = 0; i < n; ++i) {
    rd::Row a(x.h.data() + i, 256, ld);
    rd::Row b(x.h.data() + (i + 103) % n, 256, ld);
    const auto info = rows.h[i];
    require(info.scale == a.scale() && info.changed == a.changed().size() &&
                info.root == a.error_root(),
            "row metadata");
    for (int r = 0; r < 24; ++r)
      require(
          !std::memcmp(a.channel(r), bytes.h.data() + (r * n + i) * 256, 256),
          "byte residues");
    for (int k = 0; k < 256; ++k)
      require(((masks.h[i].word[k / 32] >> (k % 32)) & 1) ==
                  (a.original()[k] != a.grid()[k]),
              "coordinate mask");
    require(radius.h[i].initial == rd::input_radius(a, b) &&
                radius.h[i].refined == refined(a, b),
            "row radii");
  }
  auto invalid = [&](int threads) {
    error.h[0] = 0;
    error.put();
    p::pack<<<1, threads>>>(1, ld, x.p, bytes.p, rows.p, masks.p, error.p);
    check(cudaGetLastError());
    error.get();
    require(error.h[0] != 0, "invalid panel accepted");
  };
  invalid(128);
  for (auto v : {std::numeric_limits<double>::infinity(),
                 std::numeric_limits<double>::quiet_NaN()}) {
    x.h[ld * 255] = v;
    x.put();
    invalid(256);
  }
  std::printf("Matched %d rows, %zu residues and both radii.\n", n,
              bytes.h.size());
}
