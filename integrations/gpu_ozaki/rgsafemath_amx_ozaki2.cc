// ============================================================================
// rgsafemath_amx_ozaki2.cc
//
// Theorem 5: Intel AMX INT8 (_tile_dpbssd) Host CPU Ozaki-II FP64 Emulation
//            with Theorem 1 Q16.112 Fixed-Point CRT + Theorem 2 Cauchy-Schwarz
//            Scaling on Intel Xeon Emerald Rapids (j20n3, 32 cores, AMX-INT8)!
//
// Build on Intel Emerald Rapids (j20n3):
//   g++ -O3 -std=c++17 -fopenmp -mamx-tile -mamx-int8 -mavx512f -ffp-contract=off \
//       rgsafemath_amx_ozaki2.cc -o rgsafemath_amx_ozaki2
// ============================================================================

#include <immintrin.h>
#include <omp.h>
#include <sys/syscall.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#define ARCH_GET_XCOMP_PERM 0x1022
#define ARCH_REQ_XCOMP_PERM 0x1023
#define XFEATURE_XTILEDATA 18

struct TileConfig {
  uint8_t palette_id;
  uint8_t start_row;
  uint8_t reserved_0[14];
  uint16_t colsb[16];
  uint8_t rows[16];
};

static bool enable_amx_thread() {
  return syscall(SYS_arch_prctl, ARCH_REQ_XCOMP_PERM, XFEATURE_XTILEDATA) == 0;
}

static void configure_amx_tiles() {
  alignas(64) TileConfig cfg{};
  cfg.palette_id = 1;
  // Tiles 0..3: C accumulators (16 rows x 16 int32 = 64 bytes/row)
  for (int t = 0; t < 4; ++t) { cfg.rows[t] = 16; cfg.colsb[t] = 64; }
  // Tiles 4..5: A panels (16 rows x 64 int8 = 64 bytes/row)
  for (int t = 4; t < 6; ++t) { cfg.rows[t] = 16; cfg.colsb[t] = 64; }
  // Tiles 6..7: B VNNI-packed panels (16 rows of 16x4 int8 = 64 bytes/row)
  for (int t = 6; t < 8; ++t) { cfg.rows[t] = 16; cfg.colsb[t] = 64; }
  _tile_loadconfig(&cfg);
}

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

// Kahan §2 hardened exact IEEE-754 bit-extraction quantizer (zero llrint UB / zero int64 overflow)
static inline void quantize_f64_host(double x, int sh_scale, int s, int8_t *out_base, size_t stride, size_t idx) {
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

// AMX INT8 GEMM for one modulus: C[M x N] (int32) = A[M x K] (int8) * B_vnni[K/64 x N/16 x 16x64]
// M, N multiples of 32; K multiple of 64.
static void amx_gemm_int8(const int8_t *A, const int8_t *B_vnni, int32_t *C, int M, int N, int K) {
  int nb = N / 16;
  int kb = K / 64;
#pragma omp parallel
  {
    configure_amx_tiles();
#pragma omp for schedule(static) collapse(2)
    for (int i = 0; i < M; i += 32) {
      for (int j = 0; j < N; j += 32) {
        _tile_zero(0); _tile_zero(1); _tile_zero(2); _tile_zero(3);
        int jb0 = j / 16;
        int jb1 = jb0 + 1;
        for (int bk = 0; bk < kb; ++bk) {
          const int8_t *a0 = A + static_cast<size_t>(i) * K + bk * 64;
          const int8_t *a1 = A + static_cast<size_t>(i + 16) * K + bk * 64;
          const int8_t *b0 = B_vnni + (static_cast<size_t>(jb0) * kb + bk) * 1024;
          const int8_t *b1 = B_vnni + (static_cast<size_t>(jb1) * kb + bk) * 1024;
          _tile_loadd(4, a0, K);
          _tile_loadd(5, a1, K);
          _tile_loadd(6, b0, 64);
          _tile_loadd(7, b1, 64);
          _tile_dpbssd(0, 4, 6);
          _tile_dpbssd(1, 4, 7);
          _tile_dpbssd(2, 5, 6);
          _tile_dpbssd(3, 5, 7);
        }
        _tile_stored(0, C + static_cast<size_t>(i) * N + j, N * sizeof(int32_t));
        _tile_stored(1, C + static_cast<size_t>(i) * N + j + 16, N * sizeof(int32_t));
        _tile_stored(2, C + static_cast<size_t>(i + 16) * N + j, N * sizeof(int32_t));
        _tile_stored(3, C + static_cast<size_t>(i + 16) * N + j + 16, N * sizeof(int32_t));
      }
    }
    _tile_release();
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
  bool amx_ok = enable_amx_thread();
  if (!amx_ok) {
    std::fprintf(stderr, "AMX XFEATURE_XTILEDATA request failed!\n");
    return 1;
  }
  int threads = omp_get_max_threads();
  // Ensure every OpenMP thread has AMX permission enabled
#pragma omp parallel
  {
    if (!enable_amx_thread()) {
      std::fprintf(stderr, "AMX thread enable failed\n");
      std::exit(1);
    }
  }

  std::printf("{\n  \"host\": \"intel_emerald_rapids_amx\",\n  \"threads\": %d,\n  \"amx_int8_enabled\": true,\n  \"results\": [\n", threads);
  bool first = true;
  for (int N : {1024, 2048}) {
    size_t elems = static_cast<size_t>(N) * N;
    std::vector<double> A(elems), B(elems), C_ref(elems), C_amx(elems);
    uint64_t rng = 0x9E3779B97F4A7C15ULL ^ static_cast<uint64_t>(N);
    auto next_u = [&]() -> double {
      rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17;
      return static_cast<double>(static_cast<int64_t>(rng >> 11) - (1LL << 52)) * 0x1p-52;
    };
    for (size_t i = 0; i < elems; ++i) { A[i] = next_u(); B[i] = next_u(); }

    // Reference AVX-512F FP64 GEMM
    avx512_dgemm_ref(A.data(), B.data(), C_ref.data(), N, N, N);
    auto t0 = std::chrono::steady_clock::now();
    int ref_reps = (N == 1024) ? 5 : 2;
    for (int r = 0; r < ref_reps; ++r) avx512_dgemm_ref(A.data(), B.data(), C_ref.data(), N, N, N);
    auto t1 = std::chrono::steady_clock::now();
    double avx_ms = std::chrono::duration<double, std::milli>(t1 - t0).count() / ref_reps;
    double flops = 2.0 * static_cast<double>(N) * N * N;
    double avx_gflops = (flops / (avx_ms * 1e-3)) * 1e-9;

    for (int s : {10, 14}) {
      // Precompute Q16.112 CRT tables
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
      std::vector<int8_t> A_mod(static_cast<size_t>(s) * elems);
      std::vector<int8_t> B_vnni(static_cast<size_t>(s) * elems);
      std::vector<int32_t> C_mod(static_cast<size_t>(s) * elems);

      auto run_amx_ozaki = [&]() {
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
          if (has_nf) {
            alpha[i] = kScaleNonFinite;
          } else if (maxv > 0.0) {
            int exp_max = 0;
            std::frexp(maxv, &exp_max);
            double sq = 0.0;
            for (int k = 0; k < N; ++k) {
              double s_val = std::ldexp(std::fabs(A[static_cast<size_t>(i) * N + k]), -exp_max);
              sq = std::fma(s_val, s_val, sq);
            }
            int exp_rel = 0;
            std::frexp(std::sqrt(sq), &exp_rel);
            alpha[i] = static_cast<int>(std::floor(half_safe)) - (exp_max + exp_rel) - 1;
          } else {
            alpha[i] = 0;
          }
          for (int k = 0; k < N; ++k) {
            quantize_f64_host(A[static_cast<size_t>(i) * N + k], alpha[i], s,
                              A_mod.data(), elems, static_cast<size_t>(i) * N + k);
          }
        }
        int kb = N / 64, nb = N / 16;
#pragma omp parallel for schedule(static)
        for (int jb = 0; jb < nb; ++jb) {
          for (int jj = 0; jj < 16; ++jj) {
            int col = jb * 16 + jj;
            double maxv = 0.0;
            bool has_nf = false;
            for (int k = 0; k < N; ++k) {
              double raw = B[static_cast<size_t>(k) * N + col];
              if (!std::isfinite(raw)) { has_nf = true; break; }
              double v = std::fabs(raw);
              if (v > maxv) maxv = v;
            }
            if (has_nf) {
              beta[col] = kScaleNonFinite;
            } else if (maxv > 0.0) {
              int exp_max = 0;
              std::frexp(maxv, &exp_max);
              double sq = 0.0;
              for (int k = 0; k < N; ++k) {
                double s_val = std::ldexp(std::fabs(B[static_cast<size_t>(k) * N + col]), -exp_max);
                sq = std::fma(s_val, s_val, sq);
              }
              int exp_rel = 0;
              std::frexp(std::sqrt(sq), &exp_rel);
              beta[col] = static_cast<int>(std::floor(half_safe)) - (exp_max + exp_rel) - 1;
            } else {
              beta[col] = 0;
            }
          }
          // Pack B into AMX VNNI layout: [jb][bk][k4_row 0..15][jj 0..15][lane 0..3]
          for (int bk = 0; bk < kb; ++bk) {
            for (int k16 = 0; k16 < 16; ++k16) {
              for (int jj = 0; jj < 16; ++jj) {
                int col = jb * 16 + jj;
                for (int l = 0; l < 4; ++l) {
                  int k = bk * 64 + k16 * 4 + l;
                  size_t off = (static_cast<size_t>(jb) * kb + bk) * 1024 + k16 * 64 + jj * 4 + l;
                  quantize_f64_host(B[static_cast<size_t>(k) * N + col], beta[col], s,
                                    B_vnni.data(), elems, off);
                }
              }
            }
          }
        }
        // AMX INT8 GEMMs across all s moduli!
        for (int r = 0; r < s; ++r) {
          amx_gemm_int8(A_mod.data() + static_cast<size_t>(r) * elems,
                        B_vnni.data() + static_cast<size_t>(r) * elems,
                        C_mod.data() + static_cast<size_t>(r) * elems,
                        N, N, N);
        }
        // Q16.112 Fixed-Point CRT reconstruction (+ Kahan §2 exact IEEE-754 NaN/Inf fallback)!
#pragma omp parallel for schedule(static)
        for (size_t idx = 0; idx < elems; ++idx) {
          int row = static_cast<int>(idx / N), col = static_cast<int>(idx - static_cast<size_t>(row) * N);
          if (alpha[row] == kScaleNonFinite || beta[col] == kScaleNonFinite) {
            double acc = 0.0;
            for (int k = 0; k < N; ++k) acc += A[static_cast<size_t>(row) * N + k] * B[static_cast<size_t>(k) * N + col];
            C_amx[idx] = acc;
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
          C_amx[idx] = std::ldexp(prod.hi, sh) + std::ldexp(prod.lo, sh);
        }
      };

      run_amx_ozaki(); // warmup
      auto a0 = std::chrono::steady_clock::now();
      int reps = (N == 1024) ? 5 : 2;
      for (int r = 0; r < reps; ++r) run_amx_ozaki();
      auto a1 = std::chrono::steady_clock::now();
      double amx_ms = std::chrono::duration<double, std::milli>(a1 - a0).count() / reps;
      double amx_gflops = (flops / (amx_ms * 1e-3)) * 1e-9;

      // Also time pure AMX INT8 GEMM kernel throughput (s moduli) for roofline breakdown!
      auto k0 = std::chrono::steady_clock::now();
      for (int r = 0; r < s; ++r) {
        amx_gemm_int8(A_mod.data() + static_cast<size_t>(r) * elems,
                      B_vnni.data() + static_cast<size_t>(r) * elems,
                      C_mod.data() + static_cast<size_t>(r) * elems,
                      N, N, N);
      }
      auto k1 = std::chrono::steady_clock::now();
      double amx_gemm_only_ms = std::chrono::duration<double, std::milli>(k1 - k0).count();
      double amx_int8_tops = (flops * s / (amx_gemm_only_ms * 1e-3)) * 1e-12;

      double err_sq = 0.0, ref_sq = 0.0;
      for (size_t i = 0; i < elems; ++i) {
        double d = C_amx[i] - C_ref[i];
        err_sq += d * d; ref_sq += C_ref[i] * C_ref[i];
      }
      double rel_frob = std::sqrt(err_sq / ref_sq);
      uint64_t digest = 14695981039346656037ULL;
      for (double x : C_amx) { uint64_t b; std::memcpy(&b, &x, 8); digest ^= b; digest *= 1099511628211ULL; }

      if (!first) std::printf(",\n");
      first = false;
      std::printf(
          "    {\"N\": %d, \"s\": %d, \"avx512_ms\": %.2f, \"avx512_gflops\": %.1f, "
          "\"amx_ozaki_ms\": %.2f, \"amx_ozaki_gflops\": %.1f, \"amx_gemm_only_ms\": %.2f, "
          "\"amx_int8_tops\": %.2f, \"speedup_vs_avx512\": %.2f, \"rel_frob_err\": %.3e, "
          "\"digest_hex\": \"0x%016llx\"}",
          N, s, avx_ms, avx_gflops, amx_ms, amx_gflops, amx_gemm_only_ms, amx_int8_tops,
          amx_gflops / avx_gflops, rel_frob, static_cast<unsigned long long>(digest));
    }
  }
  std::printf("\n  ]\n}\n");
  return 0;
}
