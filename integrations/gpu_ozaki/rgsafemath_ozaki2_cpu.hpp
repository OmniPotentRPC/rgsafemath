// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>
//
// The driver and the benchmark that the AMX program and the VNNI program share.
#pragma once

#include <immintrin.h>
#include <omp.h>

#include <chrono>
#include <cstdio>
#include <initializer_list>
#include <vector>

#include "rgsafemath_ozaki2_host.hpp"

namespace ozaki2_host {

// C = A B for N x N matrices in row-major order, N a multiple of 64. An engine has
//   static constexpr int kPanel;  columns of B in a packed panel
//   static constexpr int kFlip;   bits to invert in the residues of A
//   static void product(const int8_t *A, const int8_t *B, int32_t *C, int N);
// B is packed as N / kPanel panels of N / 4 rows of kPanel groups of 4 bytes.
template <class Engine>
struct Product {
  int N;
  size_t plane;
  Tables T;
  std::vector<int> alpha, beta;
  std::vector<int8_t> A_mod, B_mod;
  std::vector<int32_t> C_mod;

  Product(int order, int s)
      : N(order), plane(static_cast<size_t>(order) * order), T(s), alpha(order), beta(order),
        A_mod(s * plane), B_mod(s * plane), C_mod(s * plane) {}

  void products() {
    for (int r = 0; r < T.s; ++r) {
      Engine::product(&A_mod[r * plane], &B_mod[r * plane], &C_mod[r * plane], N);
    }
  }

  void run(const double *A, const double *B, double *C) {
    constexpr int W = Engine::kPanel;
#pragma omp parallel
    {
      std::vector<int64_t> q(N);
      std::vector<double> column(static_cast<size_t>(W) * N);
      std::vector<int8_t> rows(static_cast<size_t>(W) * N);
#pragma omp for schedule(static)
      for (int i = 0; i < N; ++i) {
        const double *x = A + static_cast<size_t>(i) * N;
        alpha[i] = scale_shift<256>(x, N, T.log2_P);
        quantize(x, N, alpha[i], q.data());
        for (int r = 0; r < T.s; ++r) {
          residues(q.data(), N, T, r, Engine::kFlip, &A_mod[r * plane + static_cast<size_t>(i) * N]);
        }
      }
      std::vector<int64_t> q_panel(static_cast<size_t>(W) * N);
#pragma omp for schedule(static)
      for (int panel = 0; panel < N / W; ++panel) {
        for (int k = 0; k < N; ++k) {
          const double *x = B + static_cast<size_t>(k) * N + panel * W;
          for (int j = 0; j < W; ++j) column[static_cast<size_t>(j) * N + k] = x[j];
        }
        for (int j = 0; j < W; ++j) {
          const double *x = &column[static_cast<size_t>(j) * N];
          const int shift = scale_shift<1>(x, N, T.log2_P);
          beta[panel * W + j] = shift;
          quantize(x, N, shift, &q_panel[static_cast<size_t>(j) * N]);
        }
        for (int r = 0; r < T.s; ++r) {
          residues(q_panel.data(), W * N, T, r, 0, rows.data());
          int8_t *out = &B_mod[r * plane + static_cast<size_t>(panel) * W * N];
          for (int k = 0; k < N; k += 4) {
            for (int j = 0; j < W; ++j) {
              std::memcpy(out + static_cast<size_t>(k) * W + 4 * j, &rows[static_cast<size_t>(j) * N + k], 4);
            }
          }
        }
      }
    }
    products();
#pragma omp parallel for schedule(static)
    for (int i = 0; i < N; ++i) {
      double *c = C + static_cast<size_t>(i) * N;
      if (alpha[i] != kNotFinite) reconstruct(&C_mod[static_cast<size_t>(i) * N], plane, N, T, alpha[i], beta.data(), c);
      // A row or a column with NaN or an infinity takes the plain binary64 sum.
      for (int j = 0; j < N; ++j) {
        if (alpha[i] != kNotFinite && beta[j] != kNotFinite) continue;
        double sum = 0.0;
        for (int k = 0; k < N; ++k) sum += A[static_cast<size_t>(i) * N + k] * B[static_cast<size_t>(k) * N + j];
        c[j] = sum;
      }
    }
  }
};

// The binary64 product by a plain AVX-512 loop, 4 x 16 entries at a time, without
// blocking for the caches.
inline void avx512_dgemm(const double *A, const double *B, double *C, int N) {
#pragma omp parallel for schedule(static) collapse(2)
  for (int i = 0; i < N; i += 4) {
    for (int j = 0; j < N; j += 16) {
      __m512d c00 = _mm512_setzero_pd(), c01 = _mm512_setzero_pd();
      __m512d c10 = _mm512_setzero_pd(), c11 = _mm512_setzero_pd();
      __m512d c20 = _mm512_setzero_pd(), c21 = _mm512_setzero_pd();
      __m512d c30 = _mm512_setzero_pd(), c31 = _mm512_setzero_pd();
      const double *a = A + static_cast<size_t>(i) * N;
      const size_t row = static_cast<size_t>(N);
      for (int k = 0; k < N; ++k) {
        const __m512d b0 = _mm512_loadu_pd(B + k * row + j);
        const __m512d b1 = _mm512_loadu_pd(B + k * row + j + 8);
        const __m512d a0 = _mm512_set1_pd(a[k]);
        const __m512d a1 = _mm512_set1_pd(a[k + row]);
        const __m512d a2 = _mm512_set1_pd(a[k + 2 * row]);
        const __m512d a3 = _mm512_set1_pd(a[k + 3 * row]);
        c00 = _mm512_fmadd_pd(a0, b0, c00); c01 = _mm512_fmadd_pd(a0, b1, c01);
        c10 = _mm512_fmadd_pd(a1, b0, c10); c11 = _mm512_fmadd_pd(a1, b1, c11);
        c20 = _mm512_fmadd_pd(a2, b0, c20); c21 = _mm512_fmadd_pd(a2, b1, c21);
        c30 = _mm512_fmadd_pd(a3, b0, c30); c31 = _mm512_fmadd_pd(a3, b1, c31);
      }
      double *c = C + static_cast<size_t>(i) * N + j;
      _mm512_storeu_pd(c, c00);           _mm512_storeu_pd(c + 8, c01);
      _mm512_storeu_pd(c + row, c10);     _mm512_storeu_pd(c + row + 8, c11);
      _mm512_storeu_pd(c + 2 * row, c20); _mm512_storeu_pd(c + 2 * row + 8, c21);
      _mm512_storeu_pd(c + 3 * row, c30); _mm512_storeu_pd(c + 3 * row + 8, c31);
    }
  }
}

template <class F>
double mean_ms(int reps, F f) {
  const auto t0 = std::chrono::steady_clock::now();
  for (int r = 0; r < reps; ++r) f();
  const auto t1 = std::chrono::steady_clock::now();
  return std::chrono::duration<double, std::milli>(t1 - t0).count() / reps;
}

// Prints times, rates, errors and digests as JSON. Returns 1 when a digest is wrong.
template <class Engine>
int benchmark(const char *engine, std::initializer_list<int> moduli) {
  int status = 0;
  const char *separator = "";
  std::printf("{\n  \"engine\": \"%s\",\n  \"threads\": %d,\n  \"results\": [", engine, omp_get_max_threads());
  for (int N : {1024, 2048}) {
    const size_t elems = static_cast<size_t>(N) * N;
    const int reps = N == 1024 ? 5 : 2;
    const double flops = 2.0 * static_cast<double>(N) * N * N;
    std::vector<double> A(elems), B(elems), C_ref(elems), C(elems);
    uint64_t rng = 0x9E3779B97F4A7C15ULL ^ static_cast<uint64_t>(N);
    const auto next = [&rng] {
      rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17;
      return static_cast<double>(static_cast<int64_t>(rng >> 11) - (1LL << 52)) * 0x1p-52;
    };
    for (size_t i = 0; i < elems; ++i) { A[i] = next(); B[i] = next(); }

    avx512_dgemm(A.data(), B.data(), C_ref.data(), N);
    const double ref_ms = mean_ms(reps, [&] { avx512_dgemm(A.data(), B.data(), C_ref.data(), N); });

    for (int s : moduli) {
      Product<Engine> product(N, s);
      product.run(A.data(), B.data(), C.data());
      const double ms = mean_ms(reps, [&] { product.run(A.data(), B.data(), C.data()); });
      const double int8_ms = mean_ms(reps, [&] { product.products(); });

      double err_sq = 0.0, ref_sq = 0.0;
      for (size_t i = 0; i < elems; ++i) {
        const double d = C[i] - C_ref[i];
        err_sq += d * d;
        ref_sq += C_ref[i] * C_ref[i];
      }
      const uint64_t bits = digest(C.data(), elems);
      const bool agrees = known_digest(N, s, bits);
      if (!agrees) status = 1;
      std::printf(
          "%s\n    {\"N\": %d, \"s\": %d, \"plain_avx512_ms\": %.2f, \"ozaki_ms\": %.2f, "
          "\"int8_ms\": %.2f, \"int8_tops\": %.2f, \"speedup_vs_plain_avx512\": %.2f, "
          "\"rel_frob_err\": %.3e, \"digest_hex\": \"0x%016llx\", \"digest_ok\": %s}",
          separator, N, s, ref_ms, ms, int8_ms, flops * s / int8_ms * 1e-9, ref_ms / ms,
          std::sqrt(err_sq / ref_sq), static_cast<unsigned long long>(bits), agrees ? "true" : "false");
      separator = ",";
    }
  }
  std::printf("\n  ]\n}\n");
  return status;
}

}  // namespace ozaki2_host
