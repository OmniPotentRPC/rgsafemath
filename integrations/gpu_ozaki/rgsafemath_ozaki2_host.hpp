// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>
//
// The scales, the residues and the reconstruction of rgsafemath_ozaki2_v2_gpu.cu on a
// CPU, bit for bit. The GPU program checks itself against these functions, and the AMX
// and VNNI programs compute with them. Compile with -ffp-contract=off.
#pragma once

#include <algorithm>
#include <cfloat>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstring>

namespace ozaki2_host {

using u128 = unsigned __int128;
using i128 = __int128;

inline constexpr int kMaxModuli = 16;
inline constexpr int kModuli[kMaxModuli] = {256, 243, 251, 241, 239, 233, 229, 227,
                                            223, 211, 199, 197, 193, 191, 181, 179};
// The shift of a row or a column with NaN or an infinity.
inline constexpr int kNotFinite = INT_MIN;

struct Tables {
  int s;
  double log2_P = 0.0;
  u128 P = 1;                    // product of the moduli, below 2^125
  double recip[kMaxModuli];      // 1 / m
  int64_t pow16[kMaxModuli];     // 2^16 modulo m, in [-m/2, m/2]
  int64_t pow32[kMaxModuli];     // 2^32 modulo m, in [-m/2, m/2]
  double inverse[kMaxModuli];    // of P / m modulo m, in [-m/2, m/2]
  int64_t cofactor[kMaxModuli][4];  // P / m in words of 32 bits

  explicit Tables(int moduli) : s(moduli) {
    for (int r = 0; r < s; ++r) {
      P *= static_cast<unsigned>(kModuli[r]);
      log2_P += std::log2(static_cast<double>(kModuli[r]));
    }
    for (int r = 0; r < s; ++r) {
      const int m = kModuli[r];
      const auto centered = [m](uint64_t v) {
        const int x = static_cast<int>(v % static_cast<unsigned>(m));
        return x > m / 2 ? x - m : x;
      };
      const u128 c = P / static_cast<unsigned>(m);
      const uint64_t c_mod = static_cast<uint64_t>(c % static_cast<unsigned>(m));
      uint64_t inv = 1;
      while (c_mod * inv % static_cast<unsigned>(m) != 1) ++inv;
      recip[r] = 1.0 / m;
      pow16[r] = centered(1ULL << 16);
      pow32[r] = centered(1ULL << 32);
      inverse[r] = centered(inv);
      for (int j = 0; j < 4; ++j) cofactor[r][j] = static_cast<int64_t>((c >> (32 * j)) & 0xffffffffU);
    }
  }
};

inline uint64_t bits_of(double x) {
  uint64_t u;
  std::memcpy(&u, &x, 8);
  return u;
}

// Sums of f(0), f(1), ... in `LANES` interleaved parts, which are added in pairs.
template <int LANES, class T, class F>
T sum_in_lanes(int n, F f) {
  T sum[LANES] = {};
  for (int k = 0; k < n; k += LANES) {
    const int lanes = std::min(LANES, n - k);
    for (int t = 0; t < lanes; ++t) {
      const T v = f(k + t);
      sum[t] = std::fma(v, v, sum[t]);
    }
  }
  for (int off = LANES / 2; off > 0; off /= 2) {
    for (int t = 0; t < off; ++t) sum[t] += sum[t + off];
  }
  return sum[0];
}

// The largest a with 2^a |x|_2 + sqrt(K) / 2 + 1 < sqrt(P / 2). The norm is rounded up
// from binary32 squares that are summed in the order of the device: 256 parts for a
// row of A, one for a column of B.
template <int LANES>
int scale_shift(const double *x, int K, double log2_P) {
  uint64_t u_max = 0;
  for (int k = 0; k < K; ++k) u_max = std::max(u_max, bits_of(x[k]) & 0x7fffffffffffffffULL);
  if (u_max == 0) return 0;
  if (u_max >= 0x7ff0000000000000ULL) return kNotFinite;

  const int raw = static_cast<int>(u_max >> 52);
  double sum;
  int unit;  // the norm counts in units of 2^unit
  if (raw >= 40) {
    unit = raw - 1023;
    const double scale = std::ldexp(1.0, -unit);
    const double cut = std::ldexp(1.0, unit - 30);
    const float f = sum_in_lanes<LANES, float>(K, [=](int k) {
      const double v = std::fabs(x[k]);
      return v >= cut ? static_cast<float>(v * scale) : 0.0f;
    });
    sum = static_cast<double>(f) * (1.0 + std::max(K * 1.2e-7, 1e-4)) + K * 0x1p-60;
  } else {
    double largest;
    std::memcpy(&largest, &u_max, 8);
    std::frexp(largest, &unit);
    sum = sum_in_lanes<LANES, double>(K, [=](int k) { return std::ldexp(std::fabs(x[k]), -unit); }) *
          (1.0 + std::max(K * 2.5e-16, 1e-11));
  }

  const double norm = std::sqrt(sum);
  const double limit = std::exp2(0.5 * (log2_P - 1.0));
  const double slack = 0.5 * std::sqrt(static_cast<double>(K)) + 1.0;
  const double target = std::max(limit - slack, 1.0);
  int a = static_cast<int>(std::floor(std::log2(target) - (unit + std::log2(norm))));
  for (int i = 0; i < 3 && std::ldexp(norm, a + unit) + slack >= limit; ++i) --a;
  return a;
}

// The integers nearest to x 2^shift, ties to even. They are below 2^62.
inline void quantize(const double *x, int n, int shift, int64_t *q) {
  if (shift == kNotFinite) {
    std::fill_n(q, n, 0);
    return;
  }
  const double f = std::ldexp(1.0, shift / 2);
  const double g = std::ldexp(1.0, shift - shift / 2);
  for (int i = 0; i < n; ++i) q[i] = static_cast<int64_t>(std::rint(x[i] * f * g));
}

// Residues of q modulo m_r in [-m/2, m/2], with the bits of `flip` inverted.
inline void residues(const int64_t *q, int n, const Tables &T, int r, int flip, int8_t *out) {
  const int64_t p16 = T.pow16[r], p32 = T.pow32[r];
  const double m = kModuli[r], recip = T.recip[r];
  for (int i = 0; i < n; ++i) {
    const int64_t low = q[i] & 0xffffffffLL;
    const double v = static_cast<double>((q[i] >> 32) * p32 + (low >> 16) * p16 + (low & 0xffff));
    out[i] = static_cast<int8_t>(static_cast<int>(v - m * std::rint(v * recip)) ^ flip);
  }
}

// v 2^-shift as a binary64 number, for |v| < 2^126: the nearest one with ties to even,
// or with a direction of 1 or -1 the nearest one that is not below or not above.
inline double round_scaled(i128 v, int shift, int direction = 0) {
  if (v == 0) return 0.0;
  const int sign = v < 0 ? -1 : 1;
  const u128 u = static_cast<u128>(v < 0 ? -v : v);
  const uint64_t high = static_cast<uint64_t>(u >> 64);
  const int lead = high ? 127 - __builtin_clzll(high) : 63 - __builtin_clzll(static_cast<uint64_t>(u));
  // Bit `last` of u counts one unit in the last place of the result.
  const int last = std::max({lead - 52, shift - 1074, 0});
  const int cut = std::min(last, 127);
  const uint64_t sig = static_cast<uint64_t>(u >> cut);
  const u128 unit = static_cast<u128>(1) << cut;
  const u128 rest = u & (unit - 1);
  const bool up = direction ? rest != 0 && direction == sign
                            : 2 * rest > unit || (2 * rest == unit && (sig & 1));
  double r = std::ldexp(static_cast<double>(sig + up), last - shift);
  if (std::isinf(r) && direction == -sign) r = DBL_MAX;
  return sign * r;
}

// Entries of a row of C from their sums modulo each m, which are `plane` apart. The
// value is the sum of d P / m for d = sum (P / m)^-1 modulo m, less the multiple of P
// that leaves it within P / 2. Columns without a finite scale are left out.
inline void reconstruct(const int32_t *sums, size_t plane, int n, const Tables &T, int alpha,
                        const int *beta, double *out) {
  constexpr int kChunk = 256;
  for (int first = 0; first < n; first += kChunk) {
    const int len = std::min(kChunk, n - first);
    int64_t word[4][kChunk] = {};
    double turns[kChunk] = {};
    for (int r = 0; r < T.s; ++r) {
      const double m = kModuli[r], recip = T.recip[r], inverse = T.inverse[r];
      const int64_t *c = T.cofactor[r];
      const int32_t *sum = sums + static_cast<size_t>(r) * plane + first;
      for (int j = 0; j < len; ++j) {
        const double v = sum[j] * inverse;
        const double d = v - m * std::rint(v * recip);
        turns[j] += d * recip;
        const int64_t t = static_cast<int64_t>(d);
        word[0][j] += t * c[0];
        word[1][j] += t * c[1];
        word[2][j] += t * c[2];
        word[3][j] += t * c[3];
      }
    }
    for (int j = 0; j < len; ++j) {
      if (beta[first + j] == kNotFinite) continue;
      u128 v = -static_cast<u128>(static_cast<i128>(std::rint(turns[j]))) * T.P;
      for (int i = 0; i < 4; ++i) v += static_cast<u128>(static_cast<i128>(word[i][j])) << (32 * i);
      out[first + j] = round_scaled(static_cast<i128>(v), alpha + beta[first + j]);
    }
  }
}

inline uint64_t digest(const double *x, size_t n) {
  uint64_t h = 14695981039346656037ULL;
  for (size_t i = 0; i < n; ++i) h = (h ^ bits_of(x[i])) * 1099511628211ULL;
  return h;
}

// Is this the digest of C = A B for the benchmark matrices of order N with s moduli?
// Every engine gives these bits. The double-double product with s = 24 has matrices of
// its own, and its value is the exclusive or of the digests of both parts.
inline bool known_digest(int N, int s, uint64_t value) {
  constexpr struct {
    int N, s;
    uint64_t digest;
  } kKnown[] = {
      {1024, 10, 0x0826c77214259455}, {1024, 12, 0x45140e62e10e8917}, {1024, 14, 0xd6e9c2366840c8c3},
      {1024, 16, 0x7392718c912a6715}, {2048, 10, 0x73cf8c763ae1d61c}, {2048, 12, 0x47f2f6951ade6f7c},
      {2048, 14, 0x26c85af1219b2aef}, {2048, 16, 0xdc730dfa65fb87ab}, {4096, 10, 0xfd45dbe2ccf43b27},
      {4096, 12, 0xb85417d7e28eb3a1}, {4096, 14, 0x2fd276bf2c61d3fc}, {4096, 16, 0x406f1189b1db8058},
      {8192, 10, 0x960aeffa0ff13b6b}, {8192, 12, 0x8b2e9b6b17d15a5d}, {8192, 14, 0x66c369878e52b7c6},
      {8192, 16, 0xf24508a12407dab1}, {1024, 24, 0x1442850157e157f0},
  };
  for (const auto &k : kKnown) {
    if (k.N == N && k.s == s) return k.digest == value;
  }
  return false;
}

}  // namespace ozaki2_host
