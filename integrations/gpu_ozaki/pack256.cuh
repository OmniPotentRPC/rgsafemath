// SPDX-License-Identifier: MIT
// Pack a column-major panel with 256 columns. Launch one block of
// 256 threads for each row. Each thread owns one input and writes
// one byte to each of the 24 consecutive row-major channel matrices.
#pragma once

#include "scaled_dot24.hpp"
#include <cuda_runtime.h>

namespace rgsm::round24::panel256 {
struct RowInfo {
  int scale;
  unsigned root;
  unsigned changed;
};

struct Mask {
  unsigned word[8];
};

namespace detail {
// The grid magnitude fits in 89 bits. Six products of a 16-bit digit
// by a residue below 256 fit in an unsigned 32-bit accumulator.
template <unsigned M, int J>
__device__ __forceinline__ unsigned contribution(u128 a) {
  // Both the shift and the power of two modulo M are constants.
  constexpr unsigned weight = unsigned((u128{1} << (16 * J)) % M);
  return (unsigned(a >> (16 * J)) & 65535) * weight;
}

template <int R>
__device__ __forceinline__ void store(u128 a, bool minus, std::int8_t *out,
                                      int stride) {
  constexpr unsigned m = q112::moduli[R];
  const unsigned total = contribution<m, 0>(a) + contribution<m, 1>(a) +
                         contribution<m, 2>(a) + contribution<m, 3>(a) +
                         contribution<m, 4>(a) + contribution<m, 5>(a);
  const int t = int(total % m) * (minus ? -1 : 1);
  out[R * stride] = std::int8_t(
      t < -int(m) / 2 ? t + int(m) : (2 * t >= int(m) ? t - int(m) : t));
  if constexpr (R < 23)
    store<R + 1>(a, minus, out, stride);
}

// In units of 2^-2148 the largest square has at most 4196 bits.
// Adding 256 terms takes at most 4204 bits. A base-2^32 column
// holds fewer than 2^40 units before propagation.
using Column = unsigned long long;
constexpr int columns = 132;

// Inputs are finite. A product is an integer in units of 2^-2148.
// Its lowest possible position is 0 and its highest start is 4090.
// The fifth atomic addition thus fits even at the largest exponent.
__device__ __forceinline__ void deposit_product(u64 a, u64 b, Column *sum) {
  const int x = int((a >> 52) & 2047), y = int((b >> 52) & 2047);
  constexpr u64 mask = (u64{1} << 52) - 1;
  const u64 m = (a & mask) | (u64(x != 0) << 52);
  const u64 n = (b & mask) | (u64(y != 0) << 52);
  if (!m || !n)
    return;
  const int power = (x ? x - 1 : 0) + (y ? y - 1 : 0);
  const int shift = power & 31;
  const u128 p = u128(m) * n;
  const u128 low = p << shift;
  Column *first = sum + (power >> 5);
#pragma unroll
  for (int j = 0; j < 4; ++j)
    atomicAdd(first + j, Column(unsigned(low >> (32 * j))));
  atomicAdd(first + 4, Column(p >> 96) >> (32 - shift));
}

__device__ __forceinline__ int scale(const Column *sum) {
  int top = -1;
  Column carry = 0;
#pragma unroll 4
  for (int j = 0; j < columns; ++j) {
    carry += sum[j];
    if (const auto digit = unsigned(carry))
      top = 32 * j + 31 - __clz(digit);
    carry >>= 32;
  }
  return top < 0 ? 0 : 1162 - top / 2;
}

__device__ __forceinline__ u128 magnitude(double x, int exponent) {
  bool changed;
  return round24::detail::quantize(u64(__double_as_longlong(x)), exponent,
                                   changed);
}
} // namespace detail

// The input has n rows with leading dimension ld >= n. The caller
// provides 1 <= n <= INT_MAX/(24*256), n metadata and mask records,
// 24*n*256 bytes and an error flag initialized to zero. Discard the
// result if any input is nonfinite or the launch shape is invalid.
// With Pad, allocate and launch the row count rounded up to four.
// The extra rows of each byte matrix are zero. Metadata stay unpadded.
template <bool Pad = false>
static __global__ void pack(int n, int ld, const double *x, std::int8_t *bytes,
                            RowInfo *rows, Mask *changes, int *error) {
  const unsigned pitch = Pad ? (unsigned(n) + 3u) & ~3u : unsigned(n);
  if (n < 1 || pitch < unsigned(n) || pitch > 0x7fffffff / (24 * 256) ||
      ld < n || gridDim.x != pitch || gridDim.y != 1 || gridDim.z != 1 ||
      blockDim.x != 256 || blockDim.y != 1 || blockDim.z != 1) {
    atomicExch(error, 1);
    return;
  }
  __shared__ detail::Column sum[detail::columns];
  __shared__ int exponent;
  const int i = int(blockIdx.x), k = int(threadIdx.x);
  if (Pad && i >= n) {
#pragma unroll
    for (int j = 0; j < 24; ++j)
      bytes[256 * (j * pitch + i) + k] = 0;
    return;
  }
  if (k < detail::columns)
    sum[k] = 0;
  u64 word = u64(__double_as_longlong(x[std::size_t(k) * ld + i]));
  if (((word >> 52) & 2047) == 2047) {
    atomicExch(error, 1);
    word = 0;
  }
  __syncthreads();
  detail::deposit_product(word, word, sum);
  __syncthreads();
  if (k == 0)
    exponent = detail::scale(sum);
  __syncthreads();
  bool touched;
  const auto value = round24::detail::quantize(word, exponent, touched);
  const unsigned mask = __ballot_sync(~0u, touched);
  if ((k & 31) == 0)
    changes[i].word[k >> 5] = mask;
  const unsigned count = __syncthreads_count(touched);
  if (k == 0) {
    unsigned root = 0;
    while (root * root < count)
      ++root;
    rows[i] = {exponent, root, count};
  }
  detail::store<0>(value, word >> 63, bytes + 256 * i + k, int(pitch) * 256);
}

__device__ __forceinline__ u128 input_radius(RowInfo x, RowInfo y) {
  const unsigned common = x.changed < y.changed ? x.changed : y.changed;
  return (u128(x.root + y.root) << 88) + (common + 3) / 4;
}

// Revisit only coordinates where at least one input changed. The
// metadata and masks must come from the same packing as the product.
__device__ __forceinline__ u128 coordinate_radius(const double *x, int ld,
                                                  const RowInfo *rows,
                                                  const Mask *changes, int i,
                                                  int j) {
  u128 quarters = 0;
  for (int k = 0; k < 8; ++k) {
    const auto a = changes[i].word[k], b = changes[j].word[k];
    for (auto bits = a | b; bits; bits &= bits - 1) {
      const unsigned t = __ffs(int(bits)) - 1;
      const auto offset = std::size_t(32 * k + t) * ld;
      const unsigned key = 1u << t;
      if (a & key)
        quarters += 2 * detail::magnitude(x[offset + j], rows[j].scale);
      if (b & key)
        quarters += 2 * detail::magnitude(x[offset + i], rows[i].scale);
      quarters += (a & b & key) != 0;
    }
  }
  return (quarters + 3) / 4;
}
} // namespace rgsm::round24::panel256
