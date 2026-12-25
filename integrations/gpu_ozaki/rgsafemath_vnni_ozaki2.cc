// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>
//
// The INT8 product with AVX-512 VNNI (vpdpbusd), with the bits of the GPU program.
//
//   g++ -O3 -std=c++17 -fopenmp -march=native -ffp-contract=off \
//       rgsafemath_vnni_ozaki2.cc -o rgsafemath_vnni_ozaki2

#include "rgsafemath_ozaki2_cpu.hpp"

namespace {

// vpdpbusd multiplies unsigned by signed bytes. With the sign bit inverted a residue a
// of A reads as a + 128, so every sum starts at -128 times the sum of its column of B.
struct Vnni {
  static constexpr int kPanel = 32;
  static constexpr int kFlip = 0x80;

  static __m512i four_bytes(const int8_t *a) {
    int32_t w;
    std::memcpy(&w, a, 4);
    return _mm512_set1_epi32(w);
  }

  static void six_rows(const int8_t *A, const int8_t *B, __m512i start0, __m512i start1,
                       int32_t *C, size_t N) {
    __m512i c00 = start0, c01 = start1, c10 = start0, c11 = start1;
    __m512i c20 = start0, c21 = start1, c30 = start0, c31 = start1;
    __m512i c40 = start0, c41 = start1, c50 = start0, c51 = start1;
    for (size_t k = 0; k < N; k += 4) {
      const __m512i b0 = _mm512_loadu_si512(B + kPanel * k);
      const __m512i b1 = _mm512_loadu_si512(B + kPanel * k + 64);
      const __m512i a0 = four_bytes(A + k), a1 = four_bytes(A + N + k);
      const __m512i a2 = four_bytes(A + 2 * N + k), a3 = four_bytes(A + 3 * N + k);
      const __m512i a4 = four_bytes(A + 4 * N + k), a5 = four_bytes(A + 5 * N + k);
      c00 = _mm512_dpbusd_epi32(c00, a0, b0); c01 = _mm512_dpbusd_epi32(c01, a0, b1);
      c10 = _mm512_dpbusd_epi32(c10, a1, b0); c11 = _mm512_dpbusd_epi32(c11, a1, b1);
      c20 = _mm512_dpbusd_epi32(c20, a2, b0); c21 = _mm512_dpbusd_epi32(c21, a2, b1);
      c30 = _mm512_dpbusd_epi32(c30, a3, b0); c31 = _mm512_dpbusd_epi32(c31, a3, b1);
      c40 = _mm512_dpbusd_epi32(c40, a4, b0); c41 = _mm512_dpbusd_epi32(c41, a4, b1);
      c50 = _mm512_dpbusd_epi32(c50, a5, b0); c51 = _mm512_dpbusd_epi32(c51, a5, b1);
    }
    _mm512_storeu_si512(C, c00);         _mm512_storeu_si512(C + 16, c01);
    _mm512_storeu_si512(C + N, c10);     _mm512_storeu_si512(C + N + 16, c11);
    _mm512_storeu_si512(C + 2 * N, c20); _mm512_storeu_si512(C + 2 * N + 16, c21);
    _mm512_storeu_si512(C + 3 * N, c30); _mm512_storeu_si512(C + 3 * N + 16, c31);
    _mm512_storeu_si512(C + 4 * N, c40); _mm512_storeu_si512(C + 4 * N + 16, c41);
    _mm512_storeu_si512(C + 5 * N, c50); _mm512_storeu_si512(C + 5 * N + 16, c51);
  }

  static void one_row(const int8_t *A, const int8_t *B, __m512i start0, __m512i start1,
                      int32_t *C, size_t N) {
    for (size_t k = 0; k < N; k += 4) {
      const __m512i a = four_bytes(A + k);
      start0 = _mm512_dpbusd_epi32(start0, a, _mm512_loadu_si512(B + kPanel * k));
      start1 = _mm512_dpbusd_epi32(start1, a, _mm512_loadu_si512(B + kPanel * k + 64));
    }
    _mm512_storeu_si512(C, start0);
    _mm512_storeu_si512(C + 16, start1);
  }

  static void product(const int8_t *A, const int8_t *B, int32_t *C, int order) {
    const size_t N = static_cast<size_t>(order);
#pragma omp parallel for schedule(static)
    for (int j = 0; j < order; j += kPanel) {
      const int8_t *b = B + j * N;
      const __m512i all_128 = _mm512_set1_epi8(static_cast<char>(-128));
      __m512i sum0 = _mm512_setzero_si512(), sum1 = _mm512_setzero_si512();
      for (size_t k = 0; k < N; k += 4) {
        sum0 = _mm512_dpbusd_epi32(sum0, all_128, _mm512_loadu_si512(b + kPanel * k));
        sum1 = _mm512_dpbusd_epi32(sum1, all_128, _mm512_loadu_si512(b + kPanel * k + 64));
      }
      const __m512i start0 = _mm512_sub_epi32(_mm512_setzero_si512(), sum0);
      const __m512i start1 = _mm512_sub_epi32(_mm512_setzero_si512(), sum1);
      size_t i = 0;
      for (; i + 6 <= N; i += 6) six_rows(A + i * N, b, start0, start1, C + i * N + j, N);
      for (; i < N; ++i) one_row(A + i * N, b, start0, start1, C + i * N + j, N);
    }
  }
};

}  // namespace

int main() { return ozaki2_host::benchmark<Vnni>("AVX-512 VNNI", {10, 12, 14, 16}); }
