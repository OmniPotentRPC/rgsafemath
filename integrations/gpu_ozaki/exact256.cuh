// SPDX-License-Identifier: MIT
// Resolve a finite 256-term dot on the device, including cancellation
// across the entire binary64 exponent range.
#pragma once

#include "pack256.cuh"

namespace rgsm::round24::panel256::detail {
struct ExactScratch {
  Column positive[columns], negative[columns];
};

// Carry the two magnitudes separately. A column holds at most 257
// base-2^32 digits plus a carry of at most 256. The extra digit
// is for an optional binary64 addend, deposited as a product with 1.
__device__ __forceinline__ u64 difference(ExactScratch &s) {
  Column pos = 0, neg = 0;
  bool minus = false;
  for (int i = 0; i < columns; ++i) {
    pos += s.positive[i];
    neg += s.negative[i];
    const auto a = unsigned(pos), b = unsigned(neg);
    if (a != b)
      minus = a < b;
    s.positive[i] = a;
    s.negative[i] = b;
    pos >>= 32;
    neg >>= 32;
  }

  int top = -1;
  Column borrow = 0;
  for (int i = 0; i < columns; ++i) {
    const Column a = minus ? s.negative[i] : s.positive[i];
    const Column b = minus ? s.positive[i] : s.negative[i];
    const Column digit = a - b - borrow;
    borrow = digit >> 63;
    s.positive[i] = unsigned(digit);
    if (unsigned(digit))
      top = i;
  }
  if (top < 0)
    return 0;

  // Keep six digits, hence at least 161 significant bits whenever
  // we drop a digit. The lowest bit can then only affect stickiness,
  // including for subnormals. Reuse the integer decoder for the tie.
  const int first = top > 5 ? top - 5 : 0;
  q112::Integer z{{0, 0, 0}, minus};
  for (int i = 0; i < first; ++i)
    z.word[0] |= u64(s.positive[i] != 0);
  for (int i = first; i <= top; ++i)
    z.word[(i - first) / 2] |= u64(s.positive[i]) << (32 * ((i - first) & 1));
  return q112::rounded_bits(z, 32 * first - 2148);
}

// All 256 threads of the one-dimensional block participate. The return
// value is valid in thread zero. Use a different scratch area per block.
__device__ inline u64 exact_pair(const double *x, int ld, int i, int j,
                                 ExactScratch &s, bool fused = false,
                                 u64 addend = 0) {
  const int k = int(threadIdx.x);
  if (k < columns) {
    s.positive[k] = 0;
    s.negative[k] = 0;
  }
  const auto offset = std::size_t(k) * ld;
  const auto a = u64(__double_as_longlong(x[offset + i]));
  const auto b = u64(__double_as_longlong(x[offset + j]));
  __syncthreads();
  const auto left = a ^ (u64(fused) << 63);
  deposit_product(left, b, ((left ^ b) >> 63) ? s.negative : s.positive);
  if (fused && !k)
    deposit_product(addend, u64{1023} << 52,
                    (addend >> 63) ? s.negative : s.positive);
  __syncthreads();
  const auto word = k == 0 ? difference(s) : 0;
  __syncthreads();
  return word;
}
} // namespace rgsm::round24::panel256::detail
