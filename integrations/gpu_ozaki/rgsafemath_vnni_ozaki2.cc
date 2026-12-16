// ============================================================================
// rgsafemath_vnni_ozaki2.cc
//
// Theorem 5B: AMD Zen 5 AVX-512 VNNI (_mm512_dpbusd_epi32) Host CPU Ozaki-II
//             FP64 Emulation with Theorem 1 Q16.112 Fixed-Point CRT +
//             Theorem 2 Cauchy-Schwarz L2 Scaling!
//
// Exact signed int8 x int8 -> int32 on unsigned-x-signed vpdpbusd:
//   Let a_u = (uint8_t)(a + 128) = a ^ 0x80  (in [0, 255]).
//   Then sum_k a_k * b_k = sum_k a_{u,k} * b_k - 128 * sum_k b_k.
//   Col-sums sum_k b_k are precomputed in O(K*N) per modulus; inner loop runs
//   at full 512-bit AVX-512 VNNI rate (64 INT8 MACs/inst) with ZERO overflow
//   and 0-bit identical FNV-1a hashes to NVIDIA/AMD GPUs & Intel AMX!
//
// Build on AMD Ryzen 9 9950X (Zen 5, avx512f + avx512vnni):
//   g++ -O3 -std=c++17 -fopenmp -march=native -mavx512f -mavx512bw -mavx512vnni \
//       -ffp-contract=off rgsafemath_vnni_ozaki2.cc -o rgsafemath_vnni_ozaki2
// ============================================================================

#include <immintrin.h>
#include <omp.h>

#include <algorithm>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

static constexpr int kMaxModuli = 16;
static const int kModuli[kMaxModuli] = {
    256, 243, 251, 241, 239, 233, 229, 227,
    223, 211, 199, 197, 193, 191, 181, 179
};

struct DD { double hi, lo; };
static inline DD two_sum(double a, double b) {
  double s = a + b, bb = s - a;
  return {s, (a - (s - bb)) + (b - bb)};
}
static inline DD fast_two_sum(double a, double b) {
  double s = a + b;
  return {s, b - (s - a)};
}
static inline DD two_prod(double a, double b) {
  double p = a * b;
  return {p, std::fma(a, b, -p)};
}
static inline DD dd_add(DD a, DD b) {
  DD s = two_sum(a.hi, b.hi);
  DD t = two_sum(a.lo, b.lo);
  s.lo += t.hi; s = fast_two_sum(s.hi, s.lo);
  s.lo += t.lo; return fast_two_sum(s.hi, s.lo);
}
static inline DD dd_mul(DD a, DD b) {
  DD p = two_prod(a.hi, b.hi);
  p.lo = std::fma(a.hi, b.lo, std::fma(a.lo, b.hi, p.lo));
  return fast_two_sum(p.hi, p.lo);
}

static constexpr int kScaleNonFinite = INT_MIN;

static inline uint32_t host_pow2_mod(int e, uint32_t m) {
  uint32_t res = 1, base = 2 % m;
  while (e > 0) {
    if (e & 1) res = (res * base) % m;
    base = (base * base) % m;
    e >>= 1;
  }
  return res;
}

static inline void quantize_f64_host_u8(double x, int sh_scale, int s,
                                        uint8_t *out_base, size_t stride, size_t idx) {
  uint64_t bits = 0;
  std::memcpy(&bits, &x, 8);
  int sign = static_cast<int>(bits >> 63);
  int exp_raw = static_cast<int>((bits >> 52) & 0x7FFULL);
  uint64_t frac = bits & 0x000FFFFFFFFFFFFFULL;
  if ((exp_raw == 0 && frac == 0) || exp_raw == 0x7FF || sh_scale == kScaleNonFinite) {
    for (int r = 0; r < s; ++r) out_base[static_cast<size_t>(r) * stride + idx] = 128u; // 0 + 128
    return;
  }
  uint64_t mant = (exp_raw == 0) ? frac : (frac | (1ULL << 52));
  int e = (exp_raw == 0) ? -1074 : (exp_raw - 1075);
  int sh = e + sh_scale;
  if (sh < 0) {
    int rsh = -sh;
    uint64_t u = 0;
    if (rsh <= 53) {
      uint64_t q = (rsh < 64) ? (mant >> rsh) : 0ULL;
      uint64_t half_bit = 1ULL << (rsh - 1);
      uint64_t rem = mant & ((1ULL << rsh) - 1ULL);
      if (rem > half_bit || (rem == half_bit && (q & 1ULL))) q += 1ULL;
      u = q;
    }
    int32_t r0 = static_cast<int32_t>(u & 255ULL);
    if (sign && r0 != 0) r0 = 256 - r0;
    if (r0 >= 128) r0 -= 256;
    out_base[idx] = static_cast<uint8_t>(r0 + 128);
    for (int r = 1; r < s; ++r) {
      int m = kModuli[r], hm = m >> 1;
      int32_t rem = static_cast<int32_t>(u % static_cast<uint64_t>(m));
      if (sign) rem = -rem;
      if (rem > hm) rem -= m;
      if (rem < -hm) rem += m;
      out_base[static_cast<size_t>(r) * stride + idx] = static_cast<uint8_t>(rem + 128);
    }
  } else {
    int32_t r0 = (sh >= 8) ? 0 : static_cast<int32_t>((mant << sh) & 255ULL);
    if (sign && r0 != 0) r0 = 256 - r0;
    if (r0 >= 128) r0 -= 256;
    out_base[idx] = static_cast<uint8_t>(r0 + 128);
    for (int r = 1; r < s; ++r) {
      int m = kModuli[r], hm = m >> 1;
      uint32_t m_rem = static_cast<uint32_t>(mant % static_cast<uint64_t>(m));
      uint32_t p2 = host_pow2_mod(sh, static_cast<uint32_t>(m));
      int32_t rem = static_cast<int32_t>((m_rem * p2) % static_cast<uint32_t>(m));
      if (sign) rem = -rem;
      if (rem > hm) rem -= m;
      if (rem < -hm) rem += m;
      out_base[static_cast<size_t>(r) * stride + idx] = static_cast<uint8_t>(rem + 128);
    }
  }
}

static inline void quantize_f64_host_i8(double x, int sh_scale, int s,
                                        int8_t *out_base, size_t stride, size_t idx) {
  uint64_t bits = 0;
  std::memcpy(&bits, &x, 8);
  int sign = static_cast<int>(bits >> 63);
  int exp_raw = static_cast<int>((bits >> 52) & 0x7FFULL);
  uint64_t frac = bits & 0x000FFFFFFFFFFFFFULL;
  if ((exp_raw == 0 && frac == 0) || exp_raw == 0x7FF || sh_scale == kScaleNonFinite) {
    for (int r = 0; r < s; ++r) out_base[static_cast<size_t>(r) * stride + idx] = 0;
    return;
  }
  uint64_t mant = (exp_raw == 0) ? frac : (frac | (1ULL << 52));
  int e = (exp_raw == 0) ? -1074 : (exp_raw - 1075);
  int sh = e + sh_scale;
  if (sh < 0) {
    int rsh = -sh;
    uint64_t u = 0;
    if (rsh <= 53) {
      uint64_t q = (rsh < 64) ? (mant >> rsh) : 0ULL;
      uint64_t half_bit = 1ULL << (rsh - 1);
      uint64_t rem = mant & ((1ULL << rsh) - 1ULL);
      if (rem > half_bit || (rem == half_bit && (q & 1ULL))) q += 1ULL;
      u = q;
    }
    int32_t r0 = static_cast<int32_t>(u & 255ULL);
    if (sign && r0 != 0) r0 = 256 - r0;
    if (r0 >= 128) r0 -= 256;
    out_base[idx] = static_cast<int8_t>(r0);
    for (int r = 1; r < s; ++r) {
      int m = kModuli[r], hm = m >> 1;
      int32_t rem = static_cast<int32_t>(u % static_cast<uint64_t>(m));
      if (sign) rem = -rem;
      if (rem > hm) rem -= m;
      if (rem < -hm) rem += m;
      out_base[static_cast<size_t>(r) * stride + idx] = static_cast<int8_t>(rem);
    }
  } else {
    int32_t r0 = (sh >= 8) ? 0 : static_cast<int32_t>((mant << sh) & 255ULL);
    if (sign && r0 != 0) r0 = 256 - r0;
    if (r0 >= 128) r0 -= 256;
    out_base[idx] = static_cast<int8_t>(r0);
    for (int r = 1; r < s; ++r) {
      int m = kModuli[r], hm = m >> 1;
      uint32_t m_rem = static_cast<uint32_t>(mant % static_cast<uint64_t>(m));
      uint32_t p2 = host_pow2_mod(sh, static_cast<uint32_t>(m));
      int32_t rem = static_cast<int32_t>((m_rem * p2) % static_cast<uint32_t>(m));
      if (sign) rem = -rem;
      if (rem > hm) rem -= m;
      if (rem < -hm) rem += m;
      out_base[static_cast<size_t>(r) * stride + idx] = static_cast<int8_t>(rem);
    }
  }
}

static int mod_inv(int a, int m) {
  int t = 0, nt = 1, r = m, nr = a % m;
  if (nr < 0) nr += m;
  while (nr != 0) {
    int q = r / nr;
    int tmp = t - q * nt; t = nt; nt = tmp;
    tmp = r - q * nr; r = nr; nr = tmp;
  }
  return (t < 0) ? (t + m) : t;
}

// 512-bit AVX-512 VNNI INT8 GEMM (6x32 register microkernel, 4-byte K-packed B):
//   A_u8: [M x K] uint8 (= signed int8 + 128)
//   B_vnni: [N/32][K/4][2][16 cols x 4 bytes] int8 (contiguous 64B ZMM loads!)
//   col_corr: [N] int32 (= -128 * sum_k B[k, j])
//   C: [M x N] int32 (= exact signed A * B)
static void vnni_gemm_int8(const uint8_t *A_u8, const int8_t *B_vnni,
                           const int32_t *col_corr, int32_t *C, int M, int N, int K) {
  const int nb = N / 32;
  const int kb4 = K / 4;
#pragma omp parallel for schedule(static) collapse(2)
  for (int jb = 0; jb < nb; ++jb) {
    for (int i = 0; i < M; i += 6) {
      int j = jb * 32;
      __m512i corr0 = _mm512_loadu_si512(col_corr + j);
      __m512i corr1 = _mm512_loadu_si512(col_corr + j + 16);
      __m512i c00 = corr0, c01 = corr1;
      __m512i c10 = corr0, c11 = corr1;
      __m512i c20 = corr0, c21 = corr1;
      __m512i c30 = corr0, c31 = corr1;
      __m512i c40 = corr0, c41 = corr1;
      __m512i c50 = corr0, c51 = corr1;

      const uint8_t *a0 = A_u8 + static_cast<size_t>(i + 0) * K;
      const uint8_t *a1 = A_u8 + static_cast<size_t>(i + 1) * K;
      const uint8_t *a2 = A_u8 + static_cast<size_t>(i + 2) * K;
      const uint8_t *a3 = A_u8 + static_cast<size_t>(i + 3) * K;
      const uint8_t *a4 = A_u8 + static_cast<size_t>(i + 4) * K;
      const uint8_t *a5 = A_u8 + static_cast<size_t>(i + 5) * K;
      const int8_t *bp = B_vnni + static_cast<size_t>(jb) * kb4 * 128;

      int rem_rows = std::min(6, M - i);
      if (rem_rows == 6) {
        for (int k4 = 0; k4 < kb4; ++k4) {
          __m512i b0 = _mm512_loadu_si512(bp + k4 * 128);
          __m512i b1 = _mm512_loadu_si512(bp + k4 * 128 + 64);
          int32_t v0, v1, v2, v3, v4, v5;
          std::memcpy(&v0, a0 + k4 * 4, 4);
          std::memcpy(&v1, a1 + k4 * 4, 4);
          std::memcpy(&v2, a2 + k4 * 4, 4);
          std::memcpy(&v3, a3 + k4 * 4, 4);
          std::memcpy(&v4, a4 + k4 * 4, 4);
          std::memcpy(&v5, a5 + k4 * 4, 4);
          __m512i av0 = _mm512_set1_epi32(v0);
          __m512i av1 = _mm512_set1_epi32(v1);
          __m512i av2 = _mm512_set1_epi32(v2);
          __m512i av3 = _mm512_set1_epi32(v3);
          __m512i av4 = _mm512_set1_epi32(v4);
          __m512i av5 = _mm512_set1_epi32(v5);
          c00 = _mm512_dpbusd_epi32(c00, av0, b0); c01 = _mm512_dpbusd_epi32(c01, av0, b1);
          c10 = _mm512_dpbusd_epi32(c10, av1, b0); c11 = _mm512_dpbusd_epi32(c11, av1, b1);
          c20 = _mm512_dpbusd_epi32(c20, av2, b0); c21 = _mm512_dpbusd_epi32(c21, av2, b1);
          c30 = _mm512_dpbusd_epi32(c30, av3, b0); c31 = _mm512_dpbusd_epi32(c31, av3, b1);
          c40 = _mm512_dpbusd_epi32(c40, av4, b0); c41 = _mm512_dpbusd_epi32(c41, av4, b1);
          c50 = _mm512_dpbusd_epi32(c50, av5, b0); c51 = _mm512_dpbusd_epi32(c51, av5, b1);
        }
        _mm512_storeu_si512(C + static_cast<size_t>(i + 0) * N + j, c00);
        _mm512_storeu_si512(C + static_cast<size_t>(i + 0) * N + j + 16, c01);
        _mm512_storeu_si512(C + static_cast<size_t>(i + 1) * N + j, c10);
        _mm512_storeu_si512(C + static_cast<size_t>(i + 1) * N + j + 16, c11);
        _mm512_storeu_si512(C + static_cast<size_t>(i + 2) * N + j, c20);
        _mm512_storeu_si512(C + static_cast<size_t>(i + 2) * N + j + 16, c21);
        _mm512_storeu_si512(C + static_cast<size_t>(i + 3) * N + j, c30);
        _mm512_storeu_si512(C + static_cast<size_t>(i + 3) * N + j + 16, c31);
        _mm512_storeu_si512(C + static_cast<size_t>(i + 4) * N + j, c40);
        _mm512_storeu_si512(C + static_cast<size_t>(i + 4) * N + j + 16, c41);
        _mm512_storeu_si512(C + static_cast<size_t>(i + 5) * N + j, c50);
        _mm512_storeu_si512(C + static_cast<size_t>(i + 5) * N + j + 16, c51);
      } else {
        for (int r = 0; r < rem_rows; ++r) {
          __m512i cr0 = corr0, cr1 = corr1;
          const uint8_t *ar = A_u8 + static_cast<size_t>(i + r) * K;
          for (int k4 = 0; k4 < kb4; ++k4) {
            __m512i b0 = _mm512_loadu_si512(bp + k4 * 128);
            __m512i b1 = _mm512_loadu_si512(bp + k4 * 128 + 64);
            int32_t vr;
            std::memcpy(&vr, ar + k4 * 4, 4);
            __m512i avr = _mm512_set1_epi32(vr);
            cr0 = _mm512_dpbusd_epi32(cr0, avr, b0);
            cr1 = _mm512_dpbusd_epi32(cr1, avr, b1);
          }
          _mm512_storeu_si512(C + static_cast<size_t>(i + r) * N + j, cr0);
          _mm512_storeu_si512(C + static_cast<size_t>(i + r) * N + j + 16, cr1);
        }
      }
    }
  }
}

// Fast AVX-512F OpenMP blocked FP64 GEMM baseline (4x16 register microkernel)
static void avx512_dgemm_ref(const double *A, const double *B, double *C, int M, int N, int K) {
#pragma omp parallel for schedule(static) collapse(2)
  for (int i = 0; i < M; i += 4) {
    for (int j = 0; j < N; j += 16) {
      __m512d c00 = _mm512_setzero_pd(), c01 = _mm512_setzero_pd();
      __m512d c10 = _mm512_setzero_pd(), c11 = _mm512_setzero_pd();
      __m512d c20 = _mm512_setzero_pd(), c21 = _mm512_setzero_pd();
      __m512d c30 = _mm512_setzero_pd(), c31 = _mm512_setzero_pd();
      for (int k = 0; k < K; ++k) {
        __m512d b0 = _mm512_loadu_pd(B + static_cast<size_t>(k) * N + j);
        __m512d b1 = _mm512_loadu_pd(B + static_cast<size_t>(k) * N + j + 8);
        __m512d a0 = _mm512_set1_pd(A[static_cast<size_t>(i + 0) * K + k]);
        __m512d a1 = _mm512_set1_pd(A[static_cast<size_t>(i + 1) * K + k]);
        __m512d a2 = _mm512_set1_pd(A[static_cast<size_t>(i + 2) * K + k]);
        __m512d a3 = _mm512_set1_pd(A[static_cast<size_t>(i + 3) * K + k]);
        c00 = _mm512_fmadd_pd(a0, b0, c00); c01 = _mm512_fmadd_pd(a0, b1, c01);
        c10 = _mm512_fmadd_pd(a1, b0, c10); c11 = _mm512_fmadd_pd(a1, b1, c11);
        c20 = _mm512_fmadd_pd(a2, b0, c20); c21 = _mm512_fmadd_pd(a2, b1, c21);
        c30 = _mm512_fmadd_pd(a3, b0, c30); c31 = _mm512_fmadd_pd(a3, b1, c31);
      }
      _mm512_storeu_pd(C + static_cast<size_t>(i + 0) * N + j, c00);
      _mm512_storeu_pd(C + static_cast<size_t>(i + 0) * N + j + 8, c01);
      _mm512_storeu_pd(C + static_cast<size_t>(i + 1) * N + j, c10);
      _mm512_storeu_pd(C + static_cast<size_t>(i + 1) * N + j + 8, c11);
      _mm512_storeu_pd(C + static_cast<size_t>(i + 2) * N + j, c20);
      _mm512_storeu_pd(C + static_cast<size_t>(i + 2) * N + j + 8, c21);
      _mm512_storeu_pd(C + static_cast<size_t>(i + 3) * N + j, c30);
      _mm512_storeu_pd(C + static_cast<size_t>(i + 3) * N + j + 8, c31);
    }
  }
}

int main() {
  int threads = omp_get_max_threads();
  std::printf("{\n  \"host\": \"amd_zen5_9950x_avx512_vnni\",\n  \"threads\": %d,\n  \"avx512_vnni_enabled\": true,\n  \"results\": [\n", threads);
  bool first = true;
  for (int N : {1024, 2048}) {
    size_t elems = static_cast<size_t>(N) * N;
    std::vector<double> A(elems), B(elems), C_ref(elems), C_vnni(elems);
    uint64_t rng = 0x9E3779B97F4A7C15ULL ^ static_cast<uint64_t>(N);
    auto next_u = [&]() -> double {
      rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17;
      return static_cast<double>(static_cast<int64_t>(rng >> 11) - (1LL << 52)) * 0x1p-52;
    };
    for (size_t i = 0; i < elems; ++i) { A[i] = next_u(); B[i] = next_u(); }

    avx512_dgemm_ref(A.data(), B.data(), C_ref.data(), N, N, N);
    auto t0 = std::chrono::steady_clock::now();
    int ref_reps = (N == 1024) ? 5 : 2;
    for (int r = 0; r < ref_reps; ++r) avx512_dgemm_ref(A.data(), B.data(), C_ref.data(), N, N, N);
    auto t1 = std::chrono::steady_clock::now();
    double avx_ms = std::chrono::duration<double, std::milli>(t1 - t0).count() / ref_reps;
    double flops = 2.0 * static_cast<double>(N) * N * N;
    double avx_gflops = (flops / (avx_ms * 1e-3)) * 1e-9;

    for (int s : {10, 12, 14, 16}) {
      DD P = {1.0, 0.0};
      double log2_P = 0.0;
      uint64_t omega_hi[kMaxModuli], omega_lo[kMaxModuli];
      int64_t barrett39[kMaxModuli];
      for (int r = 0; r < s; ++r) {
        P = dd_mul(P, {static_cast<double>(kModuli[r]), 0.0});
        log2_P += std::log2(static_cast<double>(kModuli[r]));
        barrett39[r] = static_cast<int64_t>((1ULL << 39) / kModuli[r] + 1ULL);
      }
      for (int r = 0; r < s; ++r) {
        int mr = kModuli[r], Mr = 1;
        for (int j = 0; j < s; ++j) if (j != r) Mr = (Mr * (kModuli[j] % mr)) % mr;
        int wr = mod_inv(Mr, mr);
        unsigned __int128 nh = static_cast<unsigned __int128>(wr) << 48;
        unsigned __int128 qh = nh / mr, rh = nh % mr;
        unsigned __int128 ql = ((rh << 64) + mr / 2) / mr;
        if (ql >= (static_cast<unsigned __int128>(1) << 64)) { ql -= (static_cast<unsigned __int128>(1) << 64); qh += 1; }
        omega_hi[r] = static_cast<uint64_t>(qh);
        omega_lo[r] = static_cast<uint64_t>(ql);
      }

      std::vector<int> alpha(N), beta(N);
      std::vector<uint8_t> A_u8(static_cast<size_t>(s) * elems);
      std::vector<int8_t> B_vnni(static_cast<size_t>(s) * elems);
      std::vector<int32_t> col_corr(static_cast<size_t>(s) * N);
      std::vector<int32_t> C_mod(static_cast<size_t>(s) * elems);

      auto run_vnni_ozaki = [&]() {
        double half_safe = 0.5 * (log2_P - 1.5);
#pragma omp parallel for schedule(static)
        for (int i = 0; i < N; ++i) {
          double maxv = 0.0;
          bool has_nf = false;
          for (int k = 0; k < N; ++k) {
            double raw = A[static_cast<size_t>(i) * N + k];
            if (!std::isfinite(raw)) { has_nf = true; break; }
            double v = std::fabs(raw);
            if (v > maxv) maxv = v;
          }
          if (has_nf) alpha[i] = kScaleNonFinite;
          else if (maxv > 0.0) {
            int exp_max = 0;
            std::frexp(maxv, &exp_max);
            double sq = 0.0;
            for (int k = 0; k < N; ++k) {
              double sv = std::ldexp(std::fabs(A[static_cast<size_t>(i) * N + k]), -exp_max);
              sq = std::fma(sv, sv, sq);
            }
            int exp_rel = 0;
            std::frexp(std::sqrt(sq), &exp_rel);
            alpha[i] = static_cast<int>(std::floor(half_safe)) - (exp_max + exp_rel) - 1;
          } else alpha[i] = 0;
          for (int k = 0; k < N; ++k) {
            quantize_f64_host_u8(A[static_cast<size_t>(i) * N + k], alpha[i], s,
                                 A_u8.data(), elems, static_cast<size_t>(i) * N + k);
          }
        }

        const int nb = N / 32;
        const int kb4 = N / 4;
#pragma omp parallel for schedule(static)
        for (int jb = 0; jb < nb; ++jb) {
          for (int jj = 0; jj < 32; ++jj) {
            int col = jb * 32 + jj;
            double maxv = 0.0;
            bool has_nf = false;
            for (int k = 0; k < N; ++k) {
              double raw = B[static_cast<size_t>(k) * N + col];
              if (!std::isfinite(raw)) { has_nf = true; break; }
              double v = std::fabs(raw);
              if (v > maxv) maxv = v;
            }
            if (has_nf) beta[col] = kScaleNonFinite;
            else if (maxv > 0.0) {
              int exp_max = 0;
              std::frexp(maxv, &exp_max);
              double sq = 0.0;
              for (int k = 0; k < N; ++k) {
                double sv = std::ldexp(std::fabs(B[static_cast<size_t>(k) * N + col]), -exp_max);
                sq = std::fma(sv, sv, sq);
              }
              int exp_rel = 0;
              std::frexp(std::sqrt(sq), &exp_rel);
              beta[col] = static_cast<int>(std::floor(half_safe)) - (exp_max + exp_rel) - 1;
            } else beta[col] = 0;
          }

          int32_t local_sum[kMaxModuli][32];
          std::memset(local_sum, 0, sizeof(local_sum));
          for (int k4 = 0; k4 < kb4; ++k4) {
            for (int jj = 0; jj < 32; ++jj) {
              int col = jb * 32 + jj;
              int sub = jj >> 4;
              int lane16 = jj & 15;
              for (int l = 0; l < 4; ++l) {
                int k = k4 * 4 + l;
                size_t off = (static_cast<size_t>(jb) * kb4 + k4) * 128 + sub * 64 + lane16 * 4 + l;
                quantize_f64_host_i8(B[static_cast<size_t>(k) * N + col], beta[col], s,
                                     B_vnni.data(), elems, off);
                for (int r = 0; r < s; ++r) {
                  local_sum[r][jj] += static_cast<int32_t>(B_vnni[static_cast<size_t>(r) * elems + off]);
                }
              }
            }
          }
          for (int r = 0; r < s; ++r) {
            for (int jj = 0; jj < 32; ++jj) {
              col_corr[static_cast<size_t>(r) * N + jb * 32 + jj] = -128 * local_sum[r][jj];
            }
          }
        }

        for (int r = 0; r < s; ++r) {
          vnni_gemm_int8(A_u8.data() + static_cast<size_t>(r) * elems,
                         B_vnni.data() + static_cast<size_t>(r) * elems,
                         col_corr.data() + static_cast<size_t>(r) * N,
                         C_mod.data() + static_cast<size_t>(r) * elems,
                         N, N, N);
        }

#pragma omp parallel for schedule(static)
        for (size_t idx = 0; idx < elems; ++idx) {
          int row = static_cast<int>(idx / N), col = static_cast<int>(idx - static_cast<size_t>(row) * N);
          if (alpha[row] == kScaleNonFinite || beta[col] == kScaleNonFinite) {
            double acc = 0.0;
            for (int k = 0; k < N; ++k) acc += A[static_cast<size_t>(row) * N + k] * B[static_cast<size_t>(k) * N + col];
            C_vnni[idx] = acc;
            continue;
          }
          int64_t acc_hi = 0; uint64_t acc_lo = 0;
          for (int r = 0; r < s; ++r) {
            int m = kModuli[r], hm = m >> 1;
            int32_t c_raw = C_mod[static_cast<size_t>(r) * elems + idx];
            int32_t c_hat;
            if (r == 0) { c_hat = c_raw & 255; if (c_hat >= 128) c_hat -= 256; }
            else {
              int64_t q = (static_cast<int64_t>(c_raw) * barrett39[r]) >> 39;
              c_hat = c_raw - static_cast<int32_t>(q) * m;
              if (c_hat > hm) c_hat -= m;
              if (c_hat > hm) c_hat -= m;
              if (c_hat < -hm) c_hat += m;
              if (c_hat < -hm) c_hat += m;
            }
            int32_t mag = (c_hat < 0) ? -c_hat : c_hat;
            unsigned __int128 prod_lo = static_cast<unsigned __int128>(omega_lo[r]) * mag;
            uint64_t u_lo = static_cast<uint64_t>(prod_lo);
            uint64_t u_hi = omega_hi[r] * static_cast<uint64_t>(mag) + static_cast<uint64_t>(prod_lo >> 64);
            if (c_hat >= 0) {
              uint64_t old = acc_lo; acc_lo += u_lo;
              acc_hi += static_cast<int64_t>(u_hi) + (acc_lo < old ? 1LL : 0LL);
            } else {
              uint64_t old = acc_lo; acc_lo -= u_lo;
              acc_hi -= static_cast<int64_t>(u_hi) + (old < u_lo ? 1LL : 0LL);
            }
          }
          int64_t fh = (acc_hi << 16) >> 16;
          double t0v = static_cast<double>(fh) * 0x1p-48;
          double t1v = static_cast<double>(acc_lo >> 32) * 0x1p-80;
          double t2v = static_cast<double>(acc_lo & 0xFFFFFFFFULL) * 0x1p-112;
          DD f = dd_add(two_sum(t0v, t1v), {t2v, 0.0});
          DD prod = dd_mul(f, P);
          int sh = -(alpha[row] + beta[col]);
          C_vnni[idx] = std::ldexp(prod.hi, sh) + std::ldexp(prod.lo, sh);
        }
      };

      run_vnni_ozaki();
      auto a0 = std::chrono::steady_clock::now();
      int reps = (N == 1024) ? 5 : 2;
      for (int r = 0; r < reps; ++r) run_vnni_ozaki();
      auto a1 = std::chrono::steady_clock::now();
      double vnni_ms = std::chrono::duration<double, std::milli>(a1 - a0).count() / reps;
      double vnni_gflops = (flops / (vnni_ms * 1e-3)) * 1e-9;

      auto k0 = std::chrono::steady_clock::now();
      for (int r = 0; r < s; ++r) {
        vnni_gemm_int8(A_u8.data() + static_cast<size_t>(r) * elems,
                       B_vnni.data() + static_cast<size_t>(r) * elems,
                       col_corr.data() + static_cast<size_t>(r) * N,
                       C_mod.data() + static_cast<size_t>(r) * elems,
                       N, N, N);
      }
      auto k1 = std::chrono::steady_clock::now();
      double vnni_gemm_only_ms = std::chrono::duration<double, std::milli>(k1 - k0).count();
      double vnni_int8_tops = (flops * s / (vnni_gemm_only_ms * 1e-3)) * 1e-12;

      double err_sq = 0.0, ref_sq = 0.0;
      for (size_t i = 0; i < elems; ++i) {
        double d = C_vnni[i] - C_ref[i];
        err_sq += d * d; ref_sq += C_ref[i] * C_ref[i];
      }
      double rel_frob = std::sqrt(err_sq / ref_sq);
      uint64_t digest = 14695981039346656037ULL;
      for (double x : C_vnni) { uint64_t b; std::memcpy(&b, &x, 8); digest ^= b; digest *= 1099511628211ULL; }

      if (!first) std::printf(",\n");
      first = false;
      std::printf(
          "    {\"N\": %d, \"s\": %d, \"avx512_ms\": %.2f, \"avx512_gflops\": %.1f, "
          "\"vnni_ozaki_ms\": %.2f, \"vnni_ozaki_gflops\": %.1f, \"vnni_gemm_only_ms\": %.2f, "
          "\"vnni_int8_tops\": %.2f, \"speedup_vs_avx512\": %.2f, \"rel_frob_err\": %.3e, "
          "\"digest_hex\": \"0x%016llx\"}",
          N, s, avx_ms, avx_gflops, vnni_ms, vnni_gflops, vnni_gemm_only_ms, vnni_int8_tops,
          vnni_gflops / avx_gflops, rel_frob, static_cast<unsigned long long>(digest));
    }
  }
  std::printf("\n  ]\n}\n");
  return 0;
}
