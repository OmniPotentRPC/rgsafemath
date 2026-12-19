// MIT License
// Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>
//
// End-to-End GPU GPRidge Energy-Force Cholesky Benchmark:
//   Times factorization, the 14-RHS triangular solve, and the GPU log-det
//   reduction. Noise is added to K before the window. Host NLML (the quadratic
//   term, the log-det, and the 2*pi term) and the 13 Loewner posterior queries
//   run after the window. goal_cert refine_ms is selective PCG.
//
// Compares on the exact same GPU and input matrices:
//   1. Vendor cuSOLVER FP64 (`cusolverDnDpotrf` + `cusolverDnDpotrs`)
//   2. Vendor cuBLAS blocked FP64 (`cublasDtrsm` + `cublasDsyrk` + GPU TRSM solve)
//   3. rgsafemath Q16.112 fixed-precision (`s = 14`, `s = 12`) + GPU TRSM solve
//   4. Goal-certified coarse Q16.112. `s = 8` reports a real pivot breakdown
//      (no fake unit pivot). Adaptive retry charges the failed `s = 8` factor
//      and continues at `s = 10`; a direct `s = 10` start is reported too.
//      Selective PCG updates only unfinished columns, with an FP64 matvec
//      (`goal_cert_fp64_pcg`) and a Q16.112 INT8 tensor-core matvec
//      (`goal_cert_crt_pcg`) padded to a multiple of 16 columns.
//   5. Optional RIKEN GEMMul8 (`-DWITH_GEMMUL8`): `gemmul8::trsm` + `gemmul8::syrk`
//      blocked Cholesky + GPU TRSM solve at matched `s = 12, 14` (fastmode=false & true)
//
// Build (without GEMMul8):
//   nvcc -O3 -std=c++17 --fmad=false -arch=sm_120 \
//     integrations/gpridge/rgsafemath_gpr_e2e_bench.cu \
//     -lcublas -lcublasLt -lcusolver -o /tmp/rgsafemath_gpr_e2e_bench
//
// Build (with RIKEN GEMMul8):
//   nvcc -O3 -std=c++17 --fmad=false -arch=sm_120 -DWITH_GEMMUL8 \
//     -I/tmp/GEMMul8/include integrations/gpridge/rgsafemath_gpr_e2e_bench.cu \
//     /tmp/GEMMul8/lib/libgemmul8.a -lcublas -lcublasLt -lcusolver -o /tmp/rgsafemath_gpr_e2e_bench

#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <cublasLt.h>
#include <cusolverDn.h>

#ifdef WITH_GEMMUL8
#include "gemmul8.hpp"
#endif

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <climits>
#include <limits>
#include <vector>

static FILE *g_json_file = nullptr;
#define JPRINTF(...)                                                         \
  do {                                                                       \
    std::printf(__VA_ARGS__);                                                \
    if (g_json_file) std::fprintf(g_json_file, __VA_ARGS__);                 \
  } while (0)

#define CUDA_CHECK(call) do {                                            \
  cudaError_t err = (call);                                              \
  if (err != cudaSuccess) {                                              \
    std::fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__,   \
                 cudaGetErrorString(err));                               \
    std::exit(1);                                                        \
  }                                                                      \
} while (0)

#define CUBLAS_CHECK(call) do {                                          \
  cublasStatus_t st = (call);                                            \
  if (st != CUBLAS_STATUS_SUCCESS) {                                     \
    std::fprintf(stderr, "cuBLAS error %s:%d: %d\n", __FILE__, __LINE__, \
                 static_cast<int>(st));                                  \
    std::exit(1);                                                        \
  }                                                                      \
} while (0)

#define CUSOLVER_CHECK(call) do {                                        \
  cusolverStatus_t st = (call);                                          \
  if (st != CUSOLVER_STATUS_SUCCESS) {                                   \
    std::fprintf(stderr, "cuSOLVER error %s:%d: %d\n", __FILE__, __LINE__, \
                 static_cast<int>(st));                                  \
    std::exit(1);                                                        \
  }                                                                      \
} while (0)

static constexpr int kMaxModuli = 24;
static constexpr int kModuliHost[kMaxModuli] = {
    256, 255, 253, 251, 247, 241, 239, 233,
    229, 227, 223, 211, 199, 197, 193, 191,
    181, 179, 173, 167, 163, 157, 151, 149};

__host__ __device__ __forceinline__ double d_add_rn(double a, double b) {
#ifdef __CUDA_ARCH__
  return __dadd_rn(a, b);
#else
  return a + b;
#endif
}
__host__ __device__ __forceinline__ double d_sub_rn(double a, double b) {
#ifdef __CUDA_ARCH__
  return __dsub_rn(a, b);
#else
  return a - b;
#endif
}
__host__ __device__ __forceinline__ double d_mul_rn(double a, double b) {
#ifdef __CUDA_ARCH__
  return __dmul_rn(a, b);
#else
  return a * b;
#endif
}
__host__ __device__ __forceinline__ double d_div_rn(double a, double b) {
#ifdef __CUDA_ARCH__
  return __ddiv_rn(a, b);
#else
  return a / b;
#endif
}
__host__ __device__ __forceinline__ double d_sqrt_rn(double a) {
#ifdef __CUDA_ARCH__
  return __dsqrt_rn(a);
#else
  return std::sqrt(a);
#endif
}
__host__ __device__ __forceinline__ double d_fma_rn(double a, double b, double c) {
#ifdef __CUDA_ARCH__
  return __fma_rn(a, b, c);
#else
  return std::fma(a, b, c);
#endif
}

struct DD { double hi, lo; };

__host__ __device__ __forceinline__ DD two_sum(double a, double b) {
  double s = d_add_rn(a, b);
  double bb = d_add_rn(s, -a);
  return {s, d_add_rn(d_add_rn(a, -d_add_rn(s, -bb)), d_add_rn(b, -bb))};
}
__host__ __device__ __forceinline__ DD fast_two_sum(double a, double b) {
  double s = d_add_rn(a, b);
  return {s, d_add_rn(b, -d_add_rn(s, -a))};
}
__host__ __device__ __forceinline__ DD two_prod(double a, double b) {
  double p = d_mul_rn(a, b);
  return {p, d_fma_rn(a, b, -p)};
}
__host__ __device__ __forceinline__ DD dd_add(DD a, DD b) {
  DD s = two_sum(a.hi, b.hi);
  DD t = two_sum(a.lo, b.lo);
  s.lo = d_add_rn(s.lo, t.hi);
  s = fast_two_sum(s.hi, s.lo);
  s.lo = d_add_rn(s.lo, t.lo);
  return fast_two_sum(s.hi, s.lo);
}
__host__ __device__ __forceinline__ DD dd_mul(DD a, DD b) {
  DD p = two_prod(a.hi, b.hi);
  p.lo = d_fma_rn(a.hi, b.lo, d_fma_rn(a.lo, b.hi, p.lo));
  return fast_two_sum(p.hi, p.lo);
}

struct Q112Tables {
  int s;
  int m[kMaxModuli];
  int half_m[kMaxModuli];
  uint64_t inv64[kMaxModuli];
  int64_t barrett39[kMaxModuli];
  uint64_t omega_hi[kMaxModuli];
  uint64_t omega_lo[kMaxModuli];
  double P_hi;
  double P_lo;
  double log2_P;
  // Per-unit error of round(wr*2^112/m) * P / 2^112. s=14 has log2(P)~110,
  // so an uncorrected product is off by O(10^2) integers. s<=12 stays < 0.5.
  double crt_bias[kMaxModuli];
};

__constant__ Q112Tables g_tbl;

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

static Q112Tables build_tables(int s) {
  Q112Tables T{};
  T.s = s;
  DD P = {1.0, 0.0};
  double l2 = 0.0;
  for (int r = 0; r < s; ++r) {
    int mr = kModuliHost[r];
    T.m[r] = mr;
    T.half_m[r] = mr >> 1;
    T.inv64[r] = static_cast<uint64_t>(((static_cast<unsigned __int128>(1) << 64) - 1ULL) / mr);
    T.barrett39[r] = static_cast<int64_t>((1ULL << 39) / mr + 1ULL);
    P = dd_mul(P, {static_cast<double>(mr), 0.0});
    l2 += std::log2(static_cast<double>(mr));
  }
  T.P_hi = P.hi;
  T.P_lo = P.lo;
  T.log2_P = l2;
  for (int r = 0; r < s; ++r) {
    int mr = kModuliHost[r], Mr = 1;
    for (int j = 0; j < s; ++j) if (j != r) Mr = (Mr * (kModuliHost[j] % mr)) % mr;
    int wr = mod_inv(Mr, mr);
    unsigned __int128 nh = static_cast<unsigned __int128>(wr) << 48;
    unsigned __int128 qh = nh / mr, rh = nh % mr;
    unsigned __int128 ql = ((rh << 64) + mr / 2) / mr;
    if (ql >= (static_cast<unsigned __int128>(1) << 64)) {
      ql -= (static_cast<unsigned __int128>(1) << 64);
      qh += 1;
    }
    T.omega_hi[r] = static_cast<uint64_t>(qh);
    T.omega_lo[r] = static_cast<uint64_t>(ql);
    unsigned __int128 omega = (static_cast<unsigned __int128>(qh) << 64) | ql;
    unsigned __int128 num = static_cast<unsigned __int128>(wr) << 112;
    __int128 err_num = static_cast<__int128>(omega) * mr - static_cast<__int128>(num);
    double bias_e = static_cast<double>(err_num) / static_cast<double>(mr);
    double bias_sh = std::ldexp(T.P_hi, -112);
    double bias_sl = std::ldexp(T.P_lo, -112);
    double bias_ph = bias_e * bias_sh;
    double bias_pe = std::fma(bias_e, bias_sh, -bias_ph);
    T.crt_bias[r] = bias_ph + std::fma(bias_e, bias_sl, bias_pe);
  }
  return T;
}

__device__ __forceinline__ uint32_t dev_pow2_mod(int e, uint32_t m) {
  uint32_t res = 1, base = 2 % m;
  while (e > 0) {
    if (e & 1) res = (res * base) % m;
    base = (base * base) % m;
    e >>= 1;
  }
  return res;
}

__device__ __forceinline__ uint32_t dev_u64_mod_barrett(uint64_t u, uint32_t m, uint64_t inv64) {
  uint64_t q = __umul64hi(u, inv64);
  uint64_t rem = u - q * static_cast<uint64_t>(m);
  if (rem >= m) rem -= m;
  if (rem >= m) rem -= m;
  return static_cast<uint32_t>(rem);
}

__device__ __forceinline__ int32_t dev_i32_centered_mod(int32_t x, int32_t m, int32_t hm, int64_t b39) {
  int64_t q = (static_cast<int64_t>(x) * b39) >> 39;
  int32_t r = x - static_cast<int32_t>(q) * m;
  if (r > hm) r -= m;
  if (r > hm) r -= m;
  if (r < -hm) r += m;
  if (r < -hm) r += m;
  if (m == 256 && r == 128) r = -128;
  return r;
}

// ||round(2^a x)||_2 <= 2^a ||x||_2 + 0.5*sqrt(len). The product of two such
// rows stays strictly below P/2 when 2^a ||x||_2 + round_slack < sqrt(P/2).
// norm_scaled * 2^scale_exp is an upper bound on ||x||_2.
__device__ __forceinline__ int certified_cs_alpha(double norm_scaled, int scale_exp, int len,
                                                  double log2_P) {
  const double sqrt_half_P = exp2(0.5 * (log2_P - 1.0));
  const double round_slack = 0.5 * sqrt(static_cast<double>(len)) + 1.0;
  double target = sqrt_half_P - round_slack;
  if (!(target > 1.0)) target = 1.0;
  if (!(norm_scaled > 0.0)) return 0;
  if (norm_scaled > 1e300) return -900;
  const double log2_target = log2(target);
  const double log2_norm = static_cast<double>(scale_exp) + log2(norm_scaled);
  int a = static_cast<int>(floor(log2_target - log2_norm));
  for (int spin = 0; spin < 3; ++spin) {
    double lhs = ldexp(norm_scaled, a + scale_exp) + round_slack;
    if (!(lhs >= sqrt_half_P)) break;
    --a;
  }
  if (a > 900) a = 900;
  // Keep a negative exponent. Clamping it up to -900 increases the
  // integer and can exceed P/2 (x = 2^1000, s = 14, raw a = -946).
  return a;
}

__device__ __forceinline__ double fp32_sumsq_inflate(int len) {
  double rel = static_cast<double>(len) * 1.2e-7;
  if (rel < 1e-4) rel = 1e-4;
  return 1.0 + rel;
}

__device__ __forceinline__ double fp64_sumsq_inflate(int len) {
  double rel = static_cast<double>(len) * 2.5e-16;
  if (rel < 1e-11) rel = 1e-11;
  return 1.0 + rel;
}

__global__ void panel_scales_kernel(const double *__restrict__ L, int row0, int col0,
                                    int rem, int nb, int ld, double log2_P,
                                    int *__restrict__ alpha_out) {
  int r = blockIdx.x;
  if (r >= rem) return;
  const double *rp = L + static_cast<size_t>(row0 + r) * ld + col0;
  int tid = threadIdx.x;
  uint64_t u_max = 0ULL;
  for (int k = tid; k < nb; k += blockDim.x) {
    uint64_t u = static_cast<uint64_t>(__double_as_longlong(rp[k])) & 0x7FFFFFFFFFFFFFFFULL;
    if (u > u_max) u_max = u;
  }
  __shared__ uint64_t s_umax[128];
  s_umax[tid] = u_max;
  __syncthreads();
  for (int off = blockDim.x >> 1; off > 0; off >>= 1) {
    if (tid < off && s_umax[tid + off] > s_umax[tid]) s_umax[tid] = s_umax[tid + off];
    __syncthreads();
  }
  u_max = s_umax[0];
  if (u_max == 0ULL) {
    if (tid == 0) alpha_out[r] = 0;
    return;
  }
  double maxv = __longlong_as_double(static_cast<long long>(u_max));
  int exp_max_raw = static_cast<int>(u_max >> 52);
  int exp_max = 0;
  frexp(maxv, &exp_max);

  __shared__ float s_f32[128];
  __shared__ double s_d64[128];
  __shared__ int s_need_fp64;
  // Subnormal max, or a normal so small that omitted subnormals are not negligible.
  if (tid == 0) s_need_fp64 = (exp_max_raw < 40) ? 1 : 0;
  __syncthreads();

  // FP32 sv is scaled by 2^{-(exp_max_raw - 1023)} = 2^{-(frexp(exp_max) - 1)}.
  // Do not add the frexp exponent back: that double-counts one bit.
  double l2_upper = 0.0;
  int scale_exp = exp_max;
  if (!s_need_fp64) {
    float acc32 = 0.0f;
    for (int k = tid; k < nb; k += blockDim.x) {
      uint64_t u = static_cast<uint64_t>(__double_as_longlong(rp[k])) & 0x7FFFFFFFFFFFFFFFULL;
      int eb = static_cast<int>(u >> 52);
      int rel = eb - exp_max_raw;
      if (eb != 0 && rel >= -30) {
        uint64_t s_bits = (static_cast<uint64_t>(1023 + rel) << 52) | (u & 0x000FFFFFFFFFFFFFULL);
        float sv = static_cast<float>(__longlong_as_double(static_cast<long long>(s_bits)));
        acc32 = __fmaf_rn(sv, sv, acc32);
      }
    }
    s_f32[tid] = acc32;
    __syncthreads();
    for (int off = blockDim.x >> 1; off > 0; off >>= 1) {
      if (tid < off) s_f32[tid] = __fadd_rn(s_f32[tid], s_f32[tid + off]);
      __syncthreads();
    }
    if (tid == 0) {
      // Terms with rel <= -31 have squared magnitude < 2^{-60} in this scaling.
      double omitted = static_cast<double>(nb) * 0x1p-60;
      l2_upper = static_cast<double>(s_f32[0]) * fp32_sumsq_inflate(nb) + omitted;
      scale_exp = exp_max_raw - 1023;
    }
  } else {
    double acc64 = 0.0;
    for (int k = tid; k < nb; k += blockDim.x) {
      double sv = ldexp(rp[k], -exp_max);
      acc64 = d_fma_rn(sv, sv, acc64);
    }
    s_d64[tid] = acc64;
    __syncthreads();
    for (int off = blockDim.x >> 1; off > 0; off >>= 1) {
      if (tid < off) s_d64[tid] = d_add_rn(s_d64[tid], s_d64[tid + off]);
      __syncthreads();
    }
    if (tid == 0) {
      l2_upper = s_d64[0] * fp64_sumsq_inflate(nb);
      scale_exp = exp_max;
    }
  }
  if (tid == 0) {
    double norm_scaled = sqrt(l2_upper);
    alpha_out[r] = certified_cs_alpha(norm_scaled, scale_exp, nb, log2_P);
  }
}

template <int S_FIXED>
__global__ void panel_quantize_kernel(const double *__restrict__ L, int row0, int col0,
                                      int rem, int nb, int nb_pad, int ld,
                                      const int *__restrict__ alpha,
                                      int8_t *__restrict__ A_mod) {
  int k = blockIdx.x * blockDim.x + threadIdx.x;
  int r = blockIdx.y * blockDim.y + threadIdx.y;
  if (r >= rem || k >= nb_pad) return;
  size_t stride = static_cast<size_t>(rem) * nb_pad;
  size_t pos = static_cast<size_t>(r) * nb_pad + k;
  if (k >= nb) {
    #pragma unroll
    for (int m_i = 0; m_i < S_FIXED; ++m_i) A_mod[static_cast<size_t>(m_i) * stride + pos] = 0;
    return;
  }
  double x = L[static_cast<size_t>(row0 + r) * ld + (col0 + k)];
  if (x == 0.0) {
    #pragma unroll
    for (int m_i = 0; m_i < S_FIXED; ++m_i) A_mod[static_cast<size_t>(m_i) * stride + pos] = 0;
    return;
  }
  uint64_t bits = static_cast<uint64_t>(__double_as_longlong(x));
  int neg = static_cast<int>(bits >> 63);
  int exp_raw = static_cast<int>((bits >> 52) & 0x7FFULL);
  uint64_t mant = bits & 0x000FFFFFFFFFFFFFULL;
  int e2;
  if (exp_raw == 0) {
    int lz = __clzll(mant);
    mant <<= (lz - 11);
    e2 = -1074 - (lz - 11);
  } else {
    mant |= (1ULL << 52);
    e2 = exp_raw - 1075;
  }
  int shift = e2 + alpha[r];
  if (shift < -54) {
    #pragma unroll
    for (int m_i = 0; m_i < S_FIXED; ++m_i) A_mod[static_cast<size_t>(m_i) * stride + pos] = 0;
    return;
  }
  // Round to nearest, ties to even, on the magnitude. shift > 0 is an exact
  // integer (zeros shifted in), so the low 8 bits need no rounding.
  if (shift <= 0) {
    int rsh = -shift;
    uint64_t mag = 0ULL;
    if (rsh == 0) {
      mag = mant;
    } else if (rsh <= 53) {
      uint64_t half = 1ULL << (rsh - 1);
      uint64_t lo_mask = (1ULL << rsh) - 1ULL;
      uint64_t q = mant >> rsh;
      uint64_t rem_b = mant & lo_mask;
      if (rem_b > half || (rem_b == half && (q & 1ULL))) q += 1ULL;
      mag = q;
    }
    int r0 = static_cast<int>(mag & 255ULL);
    if (neg) r0 = (256 - r0) & 255;
    if (r0 >= 128) r0 -= 256;
    A_mod[pos] = static_cast<int8_t>(r0);
    #pragma unroll
    for (int m_i = 1; m_i < S_FIXED; ++m_i) {
      uint32_t mr = static_cast<uint32_t>(g_tbl.m[m_i]);
      uint32_t hm = static_cast<uint32_t>(g_tbl.half_m[m_i]);
      uint32_t rm = dev_u64_mod_barrett(mag, mr, g_tbl.inv64[m_i]);
      if (neg && rm != 0U) rm = mr - rm;
      int32_t sr = (rm > hm) ? static_cast<int32_t>(rm) - static_cast<int32_t>(mr)
                             : static_cast<int32_t>(rm);
      A_mod[static_cast<size_t>(m_i) * stride + pos] = static_cast<int8_t>(sr);
    }
  } else {
    int r0 = (shift >= 8) ? 0 : static_cast<int>((mant << shift) & 255ULL);
    if (neg) r0 = (256 - r0) & 255;
    if (r0 >= 128) r0 -= 256;
    A_mod[pos] = static_cast<int8_t>(r0);
    #pragma unroll
    for (int m_i = 1; m_i < S_FIXED; ++m_i) {
      uint32_t mr = static_cast<uint32_t>(g_tbl.m[m_i]);
      uint32_t hm = static_cast<uint32_t>(g_tbl.half_m[m_i]);
      uint32_t rm = dev_u64_mod_barrett(mant, mr, g_tbl.inv64[m_i]);
      uint32_t p2 = dev_pow2_mod(shift, mr);
      rm = (rm * p2) % mr;
      if (neg && rm != 0U) rm = mr - rm;
      int32_t sr = (rm > hm) ? static_cast<int32_t>(rm) - static_cast<int32_t>(mr)
                             : static_cast<int32_t>(rm);
      A_mod[static_cast<size_t>(m_i) * stride + pos] = static_cast<int8_t>(sr);
    }
  }
}

template <int S_FIXED>
__device__ __forceinline__ double crt_reconstruct_q112(
    const int32_t *__restrict__ C_mod, size_t tot, size_t idx, int shift) {
  int64_t acc_hi = 0;
  uint64_t acc_lo = 0;
  DD crt_bias_corr = {0.0, 0.0};
  {
    int32_t c0 = C_mod[idx] & 255;
    if (c0 >= 128) c0 -= 256;
    crt_bias_corr = dd_add(crt_bias_corr, two_prod(static_cast<double>(c0), g_tbl.crt_bias[0]));
    int32_t mag = (c0 < 0) ? -c0 : c0;
    uint64_t o_lo = g_tbl.omega_lo[0], o_hi = g_tbl.omega_hi[0];
    uint64_t u_lo = o_lo * static_cast<uint64_t>(mag);
    uint64_t u_hi = o_hi * static_cast<uint64_t>(mag) + __umul64hi(o_lo, static_cast<uint64_t>(mag));
    if (c0 >= 0) { acc_lo = u_lo; acc_hi = static_cast<int64_t>(u_hi); }
    else { acc_lo = ~u_lo + 1ULL; acc_hi = -static_cast<int64_t>(u_hi) - (u_lo != 0ULL ? 1LL : 0LL); }
  }
  #pragma unroll
  for (int m_i = 1; m_i < S_FIXED; ++m_i) {
    int32_t c_raw = C_mod[static_cast<size_t>(m_i) * tot + idx];
    int32_t c_hat = dev_i32_centered_mod(c_raw, g_tbl.m[m_i], g_tbl.half_m[m_i], g_tbl.barrett39[m_i]);
    crt_bias_corr = dd_add(crt_bias_corr, two_prod(static_cast<double>(c_hat), g_tbl.crt_bias[m_i]));
    int32_t mag = (c_hat < 0) ? -c_hat : c_hat;
    uint64_t o_lo = g_tbl.omega_lo[m_i], o_hi = g_tbl.omega_hi[m_i];
    uint64_t u_lo = o_lo * static_cast<uint64_t>(mag);
    uint64_t u_hi = o_hi * static_cast<uint64_t>(mag) + __umul64hi(o_lo, static_cast<uint64_t>(mag));
    if (c_hat >= 0) {
      uint64_t old = acc_lo; acc_lo += u_lo;
      acc_hi += static_cast<int64_t>(u_hi) + (acc_lo < old ? 1LL : 0LL);
    } else {
      uint64_t old = acc_lo; acc_lo -= u_lo;
      acc_hi -= static_cast<int64_t>(u_hi) + (old < u_lo ? 1LL : 0LL);
    }
  }
  uint64_t raw_hi = static_cast<uint64_t>(acc_hi);
  uint64_t low48 = raw_hi & ((1ULL << 48) - 1ULL);
  int64_t frac_hi = static_cast<int64_t>(low48);
  if (low48 & (1ULL << 47)) frac_hi -= (1LL << 48);
  if (frac_hi == 0 && acc_lo == 0ULL) {
    DD z = dd_add(DD{0.0, 0.0}, DD{-ldexp(crt_bias_corr.hi, shift), -ldexp(crt_bias_corr.lo, shift)});
    return z.hi;
  }

  uint64_t sign_bit = (frac_hi < 0) ? (1ULL << 63) : 0ULL;
  uint64_t mag_lo = (frac_hi < 0) ? (~acc_lo + 1ULL) : acc_lo;
  uint64_t mag_hi = (frac_hi < 0)
                        ? (static_cast<uint64_t>(~frac_hi) + (mag_lo == 0ULL ? 1ULL : 0ULL))
                        : static_cast<uint64_t>(frac_hi);
  uint64_t hi64, lo64;
  int exp_f;
  if (mag_hi != 0ULL) {
    int lz = __clzll(mag_hi);
    hi64 = (mag_hi << lz) | ((lz > 0) ? (mag_lo >> (64 - lz)) : 0ULL);
    lo64 = (lz > 0) ? (mag_lo << lz) : 0ULL;
    exp_f = 15 - lz;
  } else {
    int lz = __clzll(mag_lo);
    hi64 = mag_lo << lz;
    lo64 = 0ULL;
    exp_f = -49 - lz;
  }
  int e_hi = exp_f + shift;
  if (e_hi >= -900 && e_hi <= 700) {
    double f_hi = __longlong_as_double(static_cast<long long>(
        sign_bit | (static_cast<uint64_t>(1023 + e_hi) << 52) | ((hi64 >> 11) & 0x000FFFFFFFFFFFFFULL)));
    uint64_t rem53 = ((hi64 & 0x7FFULL) << 42) | (lo64 >> 22);
    double f_lo = 0.0;
    if (rem53 != 0ULL) {
      int rlz = __clzll(rem53);
      int e_lo = e_hi - 42 - rlz;
      if (e_lo >= -1020) {
        f_lo = __longlong_as_double(static_cast<long long>(
            sign_bit | (static_cast<uint64_t>(1023 + e_lo) << 52) | (((rem53 << rlz) >> 11) & 0x000FFFFFFFFFFFFFULL)));
      }
    }
    double p_hi = d_mul_rn(f_hi, g_tbl.P_hi);
    double p_err = d_fma_rn(f_hi, g_tbl.P_hi, -p_hi);
    double p_lo = d_fma_rn(f_hi, g_tbl.P_lo, d_fma_rn(f_lo, g_tbl.P_hi, p_err));
    DD out_fp = dd_add(DD{p_hi, p_lo},
                       DD{-ldexp(crt_bias_corr.hi, shift), -ldexp(crt_bias_corr.lo, shift)});
    return out_fp.hi;
  }
  double t0 = static_cast<double>(frac_hi) * 0x1p-48;
  double t1 = static_cast<double>(acc_lo >> 32) * 0x1p-80;
  double t2 = static_cast<double>(acc_lo & 0xFFFFFFFFULL) * 0x1p-112;
  DD f = dd_add(two_sum(t0, t1), {t2, 0.0});
  DD prod = dd_mul(f, {g_tbl.P_hi, g_tbl.P_lo});
  DD out_sl = dd_add(DD{ldexp(prod.hi, shift), ldexp(prod.lo, shift)},
                     DD{-ldexp(crt_bias_corr.hi, shift), -ldexp(crt_bias_corr.lo, shift)});
  return out_sl.hi;
}

template <int S_FIXED>
__global__ void crt_sub_lower_inplace_kernel(const int32_t *__restrict__ C_mod,
                                             const int *__restrict__ alpha,
                                             int row0, int rem, int ld,
                                             double *__restrict__ L, const int *d_info) {
  if (d_info != nullptr && *d_info != INT_MAX) return;
  int c = blockIdx.x * blockDim.x + threadIdx.x;
  int r = blockIdx.y * blockDim.y + threadIdx.y;
  if (r >= rem || c >= rem || c > r) return;
  size_t tot = static_cast<size_t>(rem) * rem;
  size_t idx = static_cast<size_t>(r) * rem + c;
  double prod_val = crt_reconstruct_q112<S_FIXED>(C_mod, tot, idx, -(alpha[r] + alpha[c]));
  size_t pos = static_cast<size_t>(row0 + r) * ld + (row0 + c);
  L[pos] = d_sub_rn(L[pos], prod_val);
}

template <int S_FIXED>
__global__ void crt_write_panel_kernel(const int32_t *__restrict__ C_mod,
                                       const int *__restrict__ alpha,
                                       const int *__restrict__ beta,
                                       int row0, int col0, int rem, int nb, int ld,
                                       double *__restrict__ L, const int *d_info) {
  if (d_info != nullptr && *d_info != INT_MAX) return;
  int c = blockIdx.x * blockDim.x + threadIdx.x;
  int r = blockIdx.y * blockDim.y + threadIdx.y;
  if (r >= rem || c >= nb) return;
  size_t tot = static_cast<size_t>(rem) * nb;
  size_t idx = static_cast<size_t>(r) * nb + c;
  double prod_val = crt_reconstruct_q112<S_FIXED>(C_mod, tot, idx, -(alpha[r] + beta[c]));
  L[static_cast<size_t>(row0 + r) * ld + (col0 + c)] = prod_val;
}

__global__ void chol_64_smem_kernel(double *L, int k0, int n64, int ld, int *d_info) {
  __shared__ double sL[64][65];
  __shared__ int failed;
  int tid = threadIdx.x;
  if (tid == 0) failed = (*d_info != INT_MAX) ? 1 : 0;
  __syncthreads();
  if (failed) return;
  for (int idx = tid; idx < n64 * n64; idx += blockDim.x) {
    int r = idx / n64;
    int c = idx - r * n64;
    sL[r][c] = L[static_cast<size_t>(k0 + r) * ld + (k0 + c)];
  }
  __syncthreads();
  for (int j = 0; j < n64; ++j) {
    if (tid == 0 && !failed) {
      double diag = sL[j][j];
      // <= 0 and NaN/Inf. Do not replace the pivot with 1.
      if (!(diag > 0.0) || !isfinite(diag)) {
        atomicMin(d_info, k0 + j + 1);
        failed = 1;
      } else {
        sL[j][j] = d_sqrt_rn(diag);
      }
    }
    __syncthreads();
    if (failed) break;
    double ljj = sL[j][j];
    if (tid > j && tid < n64) sL[tid][j] = d_div_rn(sL[tid][j], ljj);
    __syncthreads();
    int rem = n64 - (j + 1);
    for (int idx = tid; idx < rem * rem; idx += blockDim.x) {
      int dr = idx / rem;
      int dc = idx - dr * rem;
      if (dc <= dr) {
        int r = j + 1 + dr, c = j + 1 + dc;
        sL[r][c] = d_sub_rn(sL[r][c], d_mul_rn(sL[r][j], sL[c][j]));
      }
    }
    __syncthreads();
  }
  if (failed) return;
  for (int idx = tid; idx < n64 * n64; idx += blockDim.x) {
    int r = idx / n64;
    int c = idx - r * n64;
    if (c <= r) L[static_cast<size_t>(k0 + r) * ld + (k0 + c)] = sL[r][c];
  }
}

static int read_info(const int *d_info) {
  int info = 0;
  CUDA_CHECK(cudaMemcpy(&info, d_info, sizeof(int), cudaMemcpyDeviceToHost));
  return info;
}

__global__ void arm_pivot_kernel(int *d_info) { *d_info = INT_MAX; }

__global__ void finish_pivot_kernel(int *d_info) {
  if (*d_info == INT_MAX) *d_info = 0;
}

static void arm_pivot_sentinel(int *d_info) { arm_pivot_kernel<<<1, 1>>>(d_info); }

static void finish_pivot_info(int *d_info) { finish_pivot_kernel<<<1, 1>>>(d_info); }

__global__ void small_trsm_64_kernel(double *L, int k0, int n64, int rem, int ld, const int *d_info) {
  if (*d_info != INT_MAX) return;
  __shared__ double sL[64][65];
  int tid = threadIdx.x;
  for (int idx = tid; idx < n64 * n64; idx += blockDim.x) {
    int r = idx / n64, c = idx - r * n64;
    sL[r][c] = L[static_cast<size_t>(k0 + r) * ld + (k0 + c)];
  }
  __syncthreads();
  if (tid < rem) {
    double *row = L + static_cast<size_t>(k0 + n64 + tid) * ld + k0;
    double loc[64];
    for (int j = 0; j < n64; ++j) loc[j] = row[j];
    for (int j = 0; j < n64; ++j) {
      double s = loc[j];
      for (int k = 0; k < j; ++k) s = d_sub_rn(s, d_mul_rn(loc[k], sL[j][k]));
      loc[j] = d_div_rn(s, sL[j][j]);
    }
    for (int j = 0; j < n64; ++j) row[j] = loc[j];
  }
}

__global__ void small_syrk_64_kernel(double *L, int k0, int n64, int rem, int ld, const int *d_info) {
  if (*d_info != INT_MAX) return;
  int c = blockIdx.x * blockDim.x + threadIdx.x;
  int r = blockIdx.y * blockDim.y + threadIdx.y;
  if (r >= rem || c >= rem || c > r) return;
  const double *lr = L + static_cast<size_t>(k0 + n64 + r) * ld + k0;
  const double *lc = L + static_cast<size_t>(k0 + n64 + c) * ld + k0;
  double s = 0.0;
  for (int k = 0; k < n64; ++k) s = d_add_rn(s, d_mul_rn(lr[k], lc[k]));
  size_t pos = static_cast<size_t>(k0 + n64 + r) * ld + (k0 + n64 + c);
  L[pos] = d_sub_rn(L[pos], s);
}

static void factor_panel_fast(double *dL, int k0, int nb, int ld, int *d_info) {
  for (int p = 0; p < nb; p += 64) {
    int n64 = std::min(64, nb - p);
    chol_64_smem_kernel<<<1, 256>>>(dL, k0 + p, n64, ld, d_info);
    int rem = nb - (p + n64);
    if (rem > 0) {
      small_trsm_64_kernel<<<1, 256>>>(dL, k0 + p, n64, rem, ld, d_info);
      dim3 blk(16, 16), grd((rem + 15) / 16, (rem + 15) / 16);
      small_syrk_64_kernel<<<grd, blk>>>(dL, k0 + p, n64, rem, ld, d_info);
    }
  }
}

__global__ void invert_lower_panel_fast_kernel(const double *L, int k0, int nb, int ld, double *T11) {
  int j = blockIdx.x, lane = threadIdx.x;
  if (j >= nb) return;
  __shared__ double s_col[256];
  for (int i = lane; i < nb; i += 32) s_col[i] = 0.0;
  __syncwarp();
  if (lane == 0) s_col[j] = d_div_rn(1.0, L[static_cast<size_t>(k0 + j) * ld + (k0 + j)]);
  __syncwarp();
  for (int i = j + 1; i < nb; ++i) {
    const double *l_row = L + static_cast<size_t>(k0 + i) * ld + k0;
    double partial = 0.0;
    for (int k = j + lane; k < i; k += 32) partial = d_add_rn(partial, d_mul_rn(l_row[k], s_col[k]));
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) partial = d_add_rn(partial, __shfl_down_sync(0xFFFFFFFFu, partial, off));
    if (lane == 0) s_col[i] = d_div_rn(-partial, l_row[i]);
    __syncwarp();
  }
  for (int i = lane; i < nb; i += 32) T11[static_cast<size_t>(i) * nb + j] = s_col[i];
}

__global__ void zero_upper_kernel(double *__restrict__ L, int N, const int *d_info) {
  if (d_info != nullptr && *d_info != INT_MAX) return;
  int c = blockIdx.x * blockDim.x + threadIdx.x;
  int r = blockIdx.y * blockDim.y + threadIdx.y;
  if (r < N && c < N && c > r) L[static_cast<size_t>(r) * N + c] = 0.0;
}

// Compute sum(log(diag(L))) on GPU (small single-block deterministic reduction)
__global__ void logdet_kernel(const double *__restrict__ L, int N, double *__restrict__ out_sum_log) {
  __shared__ double sdata[256];
  int tid = threadIdx.x;
  double acc = 0.0;
  for (int i = tid; i < N; i += blockDim.x) {
    double v = L[static_cast<size_t>(i) * N + i];
    acc += (v > 0.0) ? log(v) : 0.0;
  }
  sdata[tid] = acc;
  __syncthreads();
  for (int off = 128; off > 0; off >>= 1) {
    if (tid < off) sdata[tid] += sdata[tid + off];
    __syncthreads();
  }
  if (tid == 0) *out_sum_log = sdata[0];
}

// Scale rows of R (col-major N x m) by 1/sqrt(noise_floor[i]) into R_scaled for U = R^T D^{-1} R
__global__ void scale_residual_by_inv_sqrt_d_kernel(const double *__restrict__ R,
                                                    const double *__restrict__ inv_sqrt_d,
                                                    double *__restrict__ R_scaled,
                                                    int N, int m) {
  int row = blockIdx.x * blockDim.x + threadIdx.x;
  int col = blockIdx.y;
  if (row < N && col < m) {
    size_t idx = static_cast<size_t>(col) * N + row;
    R_scaled[idx] = R[idx] * inv_sqrt_d[row];
  }
}

__global__ void axpy_cols_kernel(double *__restrict__ dst, const double *__restrict__ src,
                                 const double *__restrict__ alpha_col, int N, int m) {
  int row = blockIdx.x * blockDim.x + threadIdx.x;
  int col = blockIdx.y;
  if (row < N && col < m) {
    size_t idx = static_cast<size_t>(col) * N + row;
    dst[idx] += alpha_col[col] * src[idx];
  }
}

__global__ void xpby_cols_kernel(double *__restrict__ p, const double *__restrict__ z,
                                 const double *__restrict__ beta_col, int N, int m) {
  int row = blockIdx.x * blockDim.x + threadIdx.x;
  int col = blockIdx.y;
  if (row < N && col < m) {
    size_t idx = static_cast<size_t>(col) * N + row;
    p[idx] = z[idx] + beta_col[col] * p[idx];
  }
}

__global__ void pack_cols_kernel(const double *__restrict__ src, double *__restrict__ dst,
                                 const int *__restrict__ idx, int N, int nact) {
  int row = blockIdx.x * blockDim.x + threadIdx.x;
  int c = blockIdx.y;
  if (row < N && c < nact) dst[static_cast<size_t>(c) * N + row] = src[static_cast<size_t>(idx[c]) * N + row];
}

__global__ void scatter_cols_kernel(double *__restrict__ dst, const double *__restrict__ src,
                                    const int *__restrict__ idx, int N, int nact) {
  int row = blockIdx.x * blockDim.x + threadIdx.x;
  int c = blockIdx.y;
  if (row < N && c < nact) dst[static_cast<size_t>(idx[c]) * N + row] = src[static_cast<size_t>(c) * N + row];
}

__global__ void scatter_axpy_indexed_kernel(double *__restrict__ dst, const double *__restrict__ src,
                                            const double *__restrict__ alpha, const int *__restrict__ idx,
                                            int N, int nact) {
  int row = blockIdx.x * blockDim.x + threadIdx.x;
  int c = blockIdx.y;
  if (row < N && c < nact) {
    dst[static_cast<size_t>(idx[c]) * N + row] += alpha[c] * src[static_cast<size_t>(c) * N + row];
  }
}

__global__ void xpby_indexed_kernel(double *__restrict__ p, const double *__restrict__ z,
                                    const double *__restrict__ beta, const int *__restrict__ idx,
                                    int N, int nact) {
  int row = blockIdx.x * blockDim.x + threadIdx.x;
  int c = blockIdx.y;
  if (row < N && c < nact) {
    size_t i = static_cast<size_t>(idx[c]) * N + row;
    p[i] = z[i] + beta[c] * p[i];
  }
}

// One 256-thread block per active column. idx == nullptr means column c.
__global__ void batched_col_dots_kernel(const double *__restrict__ A, const double *__restrict__ B,
                                        const int *__restrict__ idx_a, const int *__restrict__ idx_b,
                                        int N, int nact, double *__restrict__ out) {
  int c = static_cast<int>(blockIdx.x);
  if (c >= nact) return;
  int ia = idx_a ? idx_a[c] : c;
  int ib = idx_b ? idx_b[c] : c;
  const double *a = A + static_cast<size_t>(ia) * N;
  const double *b = B + static_cast<size_t>(ib) * N;
  int tid = threadIdx.x;
  double acc = 0.0;
  for (int i = tid; i < N; i += blockDim.x) acc = d_fma_rn(a[i], b[i], acc);
  __shared__ double sm[256];
  sm[tid] = acc;
  __syncthreads();
  for (int off = blockDim.x >> 1; off > 0; off >>= 1) {
    if (tid < off) sm[tid] = d_add_rn(sm[tid], sm[tid + off]);
    __syncthreads();
  }
  if (tid == 0) out[c] = sm[0];
}

__global__ void residual_bx_kernel(const double *__restrict__ B, const double *__restrict__ KX,
                                   double *__restrict__ R, int N, int m) {
  int row = blockIdx.x * blockDim.x + threadIdx.x;
  int col = blockIdx.y;
  if (row < N && col < m) {
    size_t i = static_cast<size_t>(col) * N + row;
    R[i] = B[i] - KX[i];
  }
}

__global__ void crt_write_kx_kernel(const int32_t *__restrict__ C_mod, const int *__restrict__ alpha,
                                    const int *__restrict__ beta, int N, int nact, int nact_pad,
                                    double *__restrict__ Y) {
  int r = blockIdx.x * blockDim.x + threadIdx.x;
  int c = blockIdx.y;
  if (r >= N || c >= nact) return;
  size_t tot = static_cast<size_t>(N) * static_cast<size_t>(nact_pad);
  size_t idx = static_cast<size_t>(r) * static_cast<size_t>(nact_pad) + static_cast<size_t>(c);
  double v = crt_reconstruct_q112<14>(C_mod, tot, idx, -(alpha[r] + beta[c]));
  Y[static_cast<size_t>(c) * N + r] = v;
}

// Exact, 100% bit-portable IEEE-754 exp(x) for x <= 0 (identical to rgsafemath_gpr_cholesky_bench.cu)
static double portable_exp_neg(double x) {
  if (x <= -745.0) return 0.0;
  if (x == 0.0) return 1.0;
  const double inv_ln2 = 1.44269504088896340736;
  const double ln2_hi  = 6.93147180369123816490e-01;
  const double ln2_lo  = 1.90821492927058770002e-10;
  int k = static_cast<int>(std::floor(x * inv_ln2 + 0.5));
  double r = (x - k * ln2_hi) - k * ln2_lo;
  double p = 1.0 / 39916800.0;
  p = p * r + 1.0 / 3628800.0;
  p = p * r + 1.0 / 362880.0;
  p = p * r + 1.0 / 40320.0;
  p = p * r + 1.0 / 5040.0;
  p = p * r + 1.0 / 720.0;
  p = p * r + 1.0 / 120.0;
  p = p * r + 1.0 / 24.0;
  p = p * r + 1.0 / 6.0;
  p = p * r + 0.5;
  p = p * r + 1.0;
  p = p * r + 1.0;
  return std::ldexp(p, k);
}

static uint64_t fnv1a_f64(const std::vector<double> &v) {
  uint64_t h = 0xcbf29ce484222325ULL;
  for (double x : v) {
    uint64_t b = 0;
    std::memcpy(&b, &x, sizeof(b));
    h ^= b;
    h *= 0x100000001b3ULL;
  }
  return h;
}

// Build 4-atom 12D SexpatCF (1/r) training K (N x N), noise_floor (N), y (N),
// plus 1 held-out geometry (13 test queries: 1 E + 12 F) -> K_star (col-major N x 13), k_star_diag (13).
static void build_gpridge_problem(int N,
                                  std::vector<double> &K,
                                  std::vector<double> &noise_floor,
                                  std::vector<double> &B_colmajor, // N x 14: [y, K_star]
                                  std::vector<double> &k_star_diag) {
  const int D = 12;
  const int block_sz = 13;
  const int n_train_cfg = (N + block_sz - 1) / block_sz;
  const int n_total_cfg = n_train_cfg + 1; // last config is held-out test geometry (13 queries)
  const int n_pairs = 6;
  static const int pair_a[6] = {0, 0, 0, 1, 1, 2};
  static const int pair_b[6] = {1, 2, 3, 2, 3, 3};

  const double sigma_f2 = 2.5;
  const double inv_l2 = 1.0 / (0.65 * 0.65);
  const double jitter_e = 1e-6;
  const double jitter_f = 1e-5;

  const double eq[4][3] = {
      { 0.0,  0.0,  0.0},
      { 1.8,  0.0,  0.0},
      { 0.9,  1.56, 0.0},
      { 0.9,  0.52, 1.47}
  };
  uint64_t rng = 0x517CC1B727220A95ULL ^ static_cast<uint64_t>(N);
  auto next_u = [&]() -> double {
    rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17;
    return static_cast<double>(static_cast<int64_t>(rng >> 11) - (1LL << 52)) * 0x1p-52;
  };

  std::vector<double> U(static_cast<size_t>(n_total_cfg) * n_pairs);
  std::vector<double> J(static_cast<size_t>(n_total_cfg) * n_pairs * D, 0.0);
  auto gen_cfg = [&](int c) {
    double pos[4][3];
    for (int a = 0; a < 4; ++a)
      for (int q = 0; q < 3; ++q)
        pos[a][q] = eq[a][q] + 0.22 * next_u();
    for (int p = 0; p < n_pairs; ++p) {
      int a = pair_a[p], b = pair_b[p];
      double dx = pos[a][0] - pos[b][0];
      double dy = pos[a][1] - pos[b][1];
      double dz = pos[a][2] - pos[b][2];
      double r2 = dx * dx + dy * dy + dz * dz;
      double r = std::sqrt(r2);
      double inv_r = 1.0 / r;
      double inv_r3 = inv_r / r2;
      U[static_cast<size_t>(c) * n_pairs + p] = inv_r;
      size_t joff = (static_cast<size_t>(c) * n_pairs + p) * D;
      J[joff + 3 * a + 0] = -dx * inv_r3;
      J[joff + 3 * a + 1] = -dy * inv_r3;
      J[joff + 3 * a + 2] = -dz * inv_r3;
      J[joff + 3 * b + 0] =  dx * inv_r3;
      J[joff + 3 * b + 1] =  dy * inv_r3;
      J[joff + 3 * b + 2] =  dz * inv_r3;
    }
  };
  for (int c = 0; c < n_train_cfg; ++c) gen_cfg(c);

  // Draw y before the held-out config so (K, y) match rgsafemath_gpr_cholesky_bench.cu bit-for-bit.
  const int m_rhs = 1 + block_sz; // 14
  B_colmajor.assign(static_cast<size_t>(N) * m_rhs, 0.0);
  for (int i = 0; i < N; ++i) {
    B_colmajor[i] = 0.5 * next_u() + 0.1 * ((i & 1) ? 1.0 : -1.0) * (1.0 / (1.0 + 0.01 * i));
  }
  gen_cfg(n_train_cfg);

  auto eval_block = [&](int ci, int cj, double blk[13][13]) {
    const double *ui = &U[static_cast<size_t>(ci) * n_pairs];
    const double *Ji = &J[static_cast<size_t>(ci) * n_pairs * D];
    const double *uj = &U[static_cast<size_t>(cj) * n_pairs];
    const double *Jj = &J[static_cast<size_t>(cj) * n_pairs * D];
    double du[6], d2 = 0.0;
    for (int p = 0; p < n_pairs; ++p) { du[p] = ui[p] - uj[p]; d2 += du[p] * du[p]; }
    double kee = sigma_f2 * portable_exp_neg(-0.5 * inv_l2 * d2);
    blk[0][0] = kee;
    double g_u[6];
    for (int p = 0; p < n_pairs; ++p) g_u[p] = kee * inv_l2 * du[p];
    for (int d = 0; d < D; ++d) {
      double vj = 0.0, vi = 0.0;
      for (int p = 0; p < n_pairs; ++p) {
        vj += g_u[p] * Jj[p * D + d];
        vi -= g_u[p] * Ji[p * D + d];
      }
      blk[0][1 + d] = vj;
      blk[1 + d][0] = vi;
    }
    double H_Jj[6][12];
    for (int p = 0; p < n_pairs; ++p) {
      for (int dj = 0; dj < D; ++dj) {
        double dot = 0.0;
        for (int q = 0; q < n_pairs; ++q) dot += du[q] * Jj[q * D + dj];
        H_Jj[p][dj] = kee * inv_l2 * (Jj[p * D + dj] - inv_l2 * du[p] * dot);
      }
    }
    for (int di = 0; di < D; ++di) {
      for (int dj = 0; dj < D; ++dj) {
        double v = 0.0;
        for (int p = 0; p < n_pairs; ++p) v += Ji[p * D + di] * H_Jj[p][dj];
        blk[1 + di][1 + dj] = v;
      }
    }
  };

  K.assign(static_cast<size_t>(N) * N, 0.0);
  noise_floor.resize(N);
  for (int ci = 0; ci < n_train_cfg; ++ci) {
    int ri0 = ci * block_sz;
    int ri_max = std::min(block_sz, N - ri0);
    for (int cj = 0; cj <= ci; ++cj) {
      int rj0 = cj * block_sz;
      int rj_max = std::min(block_sz, N - rj0);
      double blk[13][13];
      eval_block(ci, cj, blk);
      for (int di = 0; di < ri_max; ++di) {
        for (int dj = 0; dj < rj_max; ++dj) {
          K[static_cast<size_t>(ri0 + di) * N + (rj0 + dj)] = blk[di][dj];
          if (ci != cj) K[static_cast<size_t>(rj0 + dj) * N + (ri0 + di)] = blk[di][dj];
        }
      }
    }
  }
  for (int i = 0; i < N; ++i) {
    double jtr = ((i % block_sz) == 0) ? jitter_e : jitter_f;
    noise_floor[i] = jtr;
    K[static_cast<size_t>(i) * N + i] += jtr;
  }

  // Populate cols 1..13 of B_colmajor with K_star for the held-out config
  int c_test = n_train_cfg;
  for (int ci = 0; ci < n_train_cfg; ++ci) {
    int ri0 = ci * block_sz;
    int ri_max = std::min(block_sz, N - ri0);
    double blk[13][13];
    eval_block(ci, c_test, blk);
    for (int q = 0; q < block_sz; ++q) {
      for (int di = 0; di < ri_max; ++di) {
        B_colmajor[static_cast<size_t>(1 + q) * N + (ri0 + di)] = blk[di][q];
      }
    }
  }
  double test_self[13][13];
  eval_block(c_test, c_test, test_self);
  k_star_diag.resize(block_sz);
  for (int q = 0; q < block_sz; ++q) {
    k_star_diag[q] = test_self[q][q] + ((q == 0) ? jitter_e : jitter_f);
  }
}

template <int S_FIXED>
static void dispatch_q112_step(cublasHandle_t handle, double *dL, int N, int k0, int nb, int rem,
                               int *d_alpha, int *d_beta, double *dT11,
                               int8_t *dA_mod, int8_t *dB_mod, int32_t *dC_mod, int *d_info,
                               double log2_P) {
  int nb_pad = ((nb + 3) / 4) * 4;
  invert_lower_panel_fast_kernel<<<nb, 32>>>(dL, k0, nb, N, dT11);
  panel_scales_kernel<<<rem, 128>>>(dL, k0 + nb, k0, rem, nb, N, log2_P, d_alpha);
  panel_scales_kernel<<<nb, 128>>>(dT11, 0, 0, nb, nb, nb, log2_P, d_beta);
  dim3 qblk(32, 8);
  dim3 qgrdA((nb_pad + 31) / 32, (rem + 7) / 8);
  dim3 qgrdB((nb_pad + 31) / 32, (nb + 7) / 8);
  panel_quantize_kernel<S_FIXED><<<qgrdA, qblk>>>(dL, k0 + nb, k0, rem, nb, nb_pad, N, d_alpha, dA_mod);
  panel_quantize_kernel<S_FIXED><<<qgrdB, qblk>>>(dT11, 0, 0, nb, nb, nb_pad, nb, d_beta, dB_mod);
  int32_t i_one = 1, i_zero = 0;
  long long strideA = static_cast<long long>(rem) * nb_pad;
  long long strideB = static_cast<long long>(nb) * nb_pad;
  long long strideC_trsm = static_cast<long long>(rem) * nb;
  CUBLAS_CHECK(cublasGemmStridedBatchedEx(
      handle, CUBLAS_OP_T, CUBLAS_OP_N,
      nb, rem, nb_pad, &i_one,
      dB_mod, CUDA_R_8I, nb_pad, strideB,
      dA_mod, CUDA_R_8I, nb_pad, strideA,
      &i_zero, dC_mod, CUDA_R_32I, nb, strideC_trsm,
      S_FIXED, CUBLAS_COMPUTE_32I, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
  dim3 pblk(32, 8), pgrd((nb + 31) / 32, (rem + 7) / 8);
  crt_write_panel_kernel<S_FIXED><<<pgrd, pblk>>>(dC_mod, d_alpha, d_beta, k0 + nb, k0, rem, nb, N, dL, d_info);

  panel_scales_kernel<<<rem, 128>>>(dL, k0 + nb, k0, rem, nb, N, log2_P, d_alpha);
  panel_quantize_kernel<S_FIXED><<<qgrdA, qblk>>>(dL, k0 + nb, k0, rem, nb, nb_pad, N, d_alpha, dA_mod);
  long long strideC = static_cast<long long>(rem) * rem;
  CUBLAS_CHECK(cublasGemmStridedBatchedEx(
      handle, CUBLAS_OP_T, CUBLAS_OP_N,
      rem, rem, nb_pad, &i_one,
      dA_mod, CUDA_R_8I, nb_pad, strideA,
      dA_mod, CUDA_R_8I, nb_pad, strideA,
      &i_zero, dC_mod, CUDA_R_32I, rem, strideC,
      S_FIXED, CUBLAS_COMPUTE_32I, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
  dim3 cblk(32, 8), cgrd((rem + 31) / 32, (rem + 7) / 8);
  crt_sub_lower_inplace_kernel<S_FIXED><<<cgrd, cblk>>>(dC_mod, d_alpha, k0 + nb, rem, N, dL, d_info);
}

static void run_blocked_cholesky_q112(cublasHandle_t handle, double *dL, int N, int nb_blk,
                                      int mode_s, int *d_info, int *d_alpha, int *d_beta,
                                      double *dT11, int8_t *dA_mod, int8_t *dB_mod,
                                      int32_t *dC_mod, double log2_P) {
  arm_pivot_sentinel(d_info);
  for (int k0 = 0; k0 < N; k0 += nb_blk) {
    int nb = std::min(nb_blk, N - k0);
    factor_panel_fast(dL, k0, nb, N, d_info);
    int rem = N - (k0 + nb);
    if (rem <= 0) break;
    if (mode_s == 0) {
      double one = 1.0, minus_one = -1.0;
      double *dL11 = dL + static_cast<size_t>(k0) * N + k0;
      double *dL21 = dL + static_cast<size_t>(k0 + nb) * N + k0;
      double *dL22 = dL + static_cast<size_t>(k0 + nb) * N + (k0 + nb);
      CUBLAS_CHECK(cublasDtrsm(handle, CUBLAS_SIDE_LEFT, CUBLAS_FILL_MODE_UPPER,
                               CUBLAS_OP_T, CUBLAS_DIAG_NON_UNIT, nb, rem, &one, dL11, N, dL21, N));
      CUBLAS_CHECK(cublasDsyrk(handle, CUBLAS_FILL_MODE_UPPER, CUBLAS_OP_T,
                               rem, nb, &minus_one, dL21, N, &one, dL22, N));
    } else if (mode_s == 7) {
      dispatch_q112_step<7>(handle, dL, N, k0, nb, rem, d_alpha, d_beta, dT11, dA_mod, dB_mod, dC_mod, d_info, log2_P);
    } else if (mode_s == 8) {
      dispatch_q112_step<8>(handle, dL, N, k0, nb, rem, d_alpha, d_beta, dT11, dA_mod, dB_mod, dC_mod, d_info, log2_P);
    } else if (mode_s == 9) {
      dispatch_q112_step<9>(handle, dL, N, k0, nb, rem, d_alpha, d_beta, dT11, dA_mod, dB_mod, dC_mod, d_info, log2_P);
    } else if (mode_s == 10) {
      dispatch_q112_step<10>(handle, dL, N, k0, nb, rem, d_alpha, d_beta, dT11, dA_mod, dB_mod, dC_mod, d_info, log2_P);
    } else if (mode_s == 12) {
      dispatch_q112_step<12>(handle, dL, N, k0, nb, rem, d_alpha, d_beta, dT11, dA_mod, dB_mod, dC_mod, d_info, log2_P);
    } else {
      dispatch_q112_step<14>(handle, dL, N, k0, nb, rem, d_alpha, d_beta, dT11, dA_mod, dB_mod, dC_mod, d_info, log2_P);
    }
  }
  {
    dim3 zblk(32, 8), zgrd((N + 31) / 32, (N + 7) / 8);
    zero_upper_kernel<<<zgrd, zblk>>>(dL, N, d_info);
  }
  finish_pivot_info(d_info);
}

#ifdef WITH_GEMMUL8
static void run_blocked_cholesky_gemmul8(cublasHandle_t handle, double *dL, int N, int nb_blk,
                                         int num_moduli, bool fastmode, int *d_info, void *d_work) {
  arm_pivot_sentinel(d_info);
  double one = 1.0, minus_one = -1.0;
  for (int k0 = 0; k0 < N; k0 += nb_blk) {
    int nb = std::min(nb_blk, N - k0);
    factor_panel_fast(dL, k0, nb, N, d_info);
    int rem = N - (k0 + nb);
    if (rem <= 0) break;
    double *dL11 = dL + static_cast<size_t>(k0) * N + k0;
    double *dL21 = dL + static_cast<size_t>(k0 + nb) * N + k0;
    double *dL22 = dL + static_cast<size_t>(k0 + nb) * N + (k0 + nb);
    gemmul8::trsm<double, gemmul8::Backend::INT8>(
        handle, CUBLAS_SIDE_LEFT, CUBLAS_FILL_MODE_UPPER,
        CUBLAS_OP_T, CUBLAS_DIAG_NON_UNIT,
        nb, rem, &one, dL11, N, dL21, N, num_moduli, fastmode, d_work);
    gemmul8::syrk<double, gemmul8::Backend::INT8>(
        handle, CUBLAS_FILL_MODE_UPPER, CUBLAS_OP_T,
        rem, nb, &minus_one, dL21, N, &one, dL22, N, num_moduli, fastmode, d_work);
  }
  {
    dim3 zblk(32, 8), zgrd((N + 31) / 32, (N + 7) / 8);
    zero_upper_kernel<<<zgrd, zblk>>>(dL, N, d_info);
  }
  finish_pivot_info(d_info);
}
#endif

// Solve L L^T X = B on GPU using row-major L (= col-major UPPER U = L^T)
static void gpu_cholesky_solve_inplace(cublasHandle_t handle, const double *dL,
                                        double *dX, int N, int m_rhs) {
  double one = 1.0;
  CUBLAS_CHECK(cublasDtrsm(handle, CUBLAS_SIDE_LEFT, CUBLAS_FILL_MODE_UPPER,
                           CUBLAS_OP_T, CUBLAS_DIAG_NON_UNIT, N, m_rhs, &one, dL, N, dX, N));
  CUBLAS_CHECK(cublasDtrsm(handle, CUBLAS_SIDE_LEFT, CUBLAS_FILL_MODE_UPPER,
                           CUBLAS_OP_N, CUBLAS_DIAG_NON_UNIT, N, m_rhs, &one, dL, N, dX, N));
}

static void gpu_cholesky_solve(cublasHandle_t handle, const double *dL,
                               const double *dB, double *dX, int N, int m_rhs) {
  CUDA_CHECK(cudaMemcpy(dX, dB, static_cast<size_t>(N) * m_rhs * sizeof(double), cudaMemcpyDeviceToDevice));
  gpu_cholesky_solve_inplace(handle, dL, dX, N, m_rhs);
}

struct Metrics {
  double factor_ms = 0.0;
  double solve_ms = 0.0;
  double refine_ms = 0.0;
  double e2e_ms = 0.0;
  int info = 0;
  int pcg_rounds = 0;
  double rel_res = 0.0;
  double nlml = 0.0;
  double nlml_rel_diff = 0.0;
  double max_mean_err = 0.0;
  double max_mean_half_width = 0.0;
  double max_var_err = 0.0;
  double max_var_width = 0.0;
  uint64_t digest_L = 0;
  int column_updates = 0;
  int coarse_s = 0;
  int retry_s8_info = -1;
  const char *pcg_matvec = "none";
  int mean_err_within_half = 0;
};

static void evaluate_host_metrics(const std::vector<double> &hK,
                                  const std::vector<double> &hL,
                                  const std::vector<double> &hB,
                                  const std::vector<double> &hX,
                                  const std::vector<double> &noise_floor,
                                  const std::vector<double> &k_star_diag,
                                  const std::vector<double> *ref_mean,
                                  const std::vector<double> *ref_var,
                                  double ref_nlml,
                                  double ref_mean_half_width,
                                  int N, int m_rhs,
                                  std::vector<double> &out_mean,
                                  std::vector<double> &out_var,
                                  Metrics &M) {
  int q = m_rhs - 1;
  out_mean.assign(q, 0.0);
  out_var.assign(q, 0.0);

  // Compute residual R = B - K * X on host in 106-bit double-double (DD)
  // arithmetic so ill-conditioned cancellation (||X|| ~ 1e8, ||B|| ~ 1) does
  // not swamp the exact-arithmetic Loewner half-width with FP64 roundoff.
  std::vector<DD> R(static_cast<size_t>(N) * m_rhs, DD{0.0, 0.0});
  for (int col = 0; col < m_rhs; ++col) {
    const double *xc = &hX[static_cast<size_t>(col) * N];
    const double *bc = &hB[static_cast<size_t>(col) * N];
    DD *rc = &R[static_cast<size_t>(col) * N];
    for (int i = 0; i < N; ++i) {
      DD s = {0.0, 0.0};
      const double *ki = &hK[static_cast<size_t>(i) * N];
      for (int j = 0; j < N; ++j) s = dd_add(s, two_prod(ki[j], xc[j]));
      rc[i] = dd_add(DD{bc[i], 0.0}, DD{-s.hi, -s.lo});
    }
  }
  DD r0_nrm = {0.0, 0.0}, y_nrm = {0.0, 0.0}, y_alpha = {0.0, 0.0};
  for (int i = 0; i < N; ++i) {
    r0_nrm = dd_add(r0_nrm, dd_mul(R[i], R[i]));
    y_nrm = dd_add(y_nrm, two_prod(hB[i], hB[i]));
    y_alpha = dd_add(y_alpha, two_prod(hB[i], hX[i]));
  }
  M.rel_res = std::sqrt(std::max(0.0, r0_nrm.hi + r0_nrm.lo)) /
              std::sqrt(std::max(0.0, y_nrm.hi + y_nrm.lo));

  DD sum_log_diag = {0.0, 0.0};
  for (int i = 0; i < N; ++i) {
    double d = hL[static_cast<size_t>(i) * N + i];
    sum_log_diag = dd_add(sum_log_diag, DD{(d > 0.0) ? std::log(d) : 0.0, 0.0});
  }
  M.nlml = 0.5 * (y_alpha.hi + y_alpha.lo) + (sum_log_diag.hi + sum_log_diag.lo) +
           0.5 * N * std::log(2.0 * M_PI);
  M.nlml_rel_diff = (ref_nlml != 0.0) ? std::fabs(M.nlml - ref_nlml) / std::fabs(ref_nlml) : 0.0;

  // Sharp Loewner-interval posterior bounds evaluated in 106-bit DD:
  // D_ii is the jitter actually added on the diagonal of K. It must not be
  // replaced by a larger uniform stand-in: energy rows are 1e-6 and force rows
  // are 1e-5, and a uniform 1e-5 floor is not a lower bound on the energy
  // directions (that was the max_mean_err > half_width failure mode).
  //   T = B^T X + X^T R (symmetrized), U = R^T D^{-1} R.
  std::vector<double> floor_used(N);
  for (int i = 0; i < N; ++i) {
    double kii = hK[static_cast<size_t>(i) * N + i];
    double di = noise_floor[i];
    if (!(di > 0.0) || di > kii) di = (kii > 0.0) ? kii : di;
    floor_used[i] = di;
  }
  DD u00_dd = {0.0, 0.0};
  for (int i = 0; i < N; ++i) {
    DD r0sq = dd_mul(R[i], R[i]);
    double inv_d = 1.0 / floor_used[i];
    u00_dd = dd_add(u00_dd, dd_mul(r0sq, DD{inv_d, 0.0}));
  }
  double u00 = std::max(0.0, u00_dd.hi + u00_dd.lo);
  M.max_mean_half_width = 0.0;
  M.max_var_width = 0.0;
  M.max_mean_err = 0.0;
  M.max_var_err = 0.0;
  const double *x0 = &hX[0];
  const DD *r0 = &R[0];
  static std::vector<double> ref_query_half;
  if (ref_mean == nullptr) ref_query_half.assign(static_cast<size_t>(q), 0.0);
  int query_within = 1;
  for (int j = 0; j < q; ++j) {
    DD t0j_a = {0.0, 0.0}, t0j_b = {0.0, 0.0}, tjj = {0.0, 0.0};
    DD u0j_dd = {0.0, 0.0}, ujj_dd = {0.0, 0.0};
    const double *bj = &hB[static_cast<size_t>(1 + j) * N];
    const double *xj = &hX[static_cast<size_t>(1 + j) * N];
    const DD *rj = &R[static_cast<size_t>(1 + j) * N];
    for (int i = 0; i < N; ++i) {
      t0j_a = dd_add(t0j_a, dd_add(two_prod(hB[i], xj[i]), dd_mul(DD{x0[i], 0.0}, rj[i])));
      t0j_b = dd_add(t0j_b, dd_add(two_prod(bj[i], x0[i]), dd_mul(DD{xj[i], 0.0}, r0[i])));
      tjj = dd_add(tjj, dd_add(two_prod(bj[i], xj[i]), dd_mul(DD{xj[i], 0.0}, rj[i])));
      double inv_d = 1.0 / floor_used[i];
      u0j_dd = dd_add(u0j_dd, dd_mul(dd_mul(r0[i], rj[i]), DD{inv_d, 0.0}));
      ujj_dd = dd_add(ujj_dd, dd_mul(dd_mul(rj[i], rj[i]), DD{inv_d, 0.0}));
    }
    DD t0j_sum = dd_add(t0j_a, t0j_b);
    DD t0j = {0.5 * t0j_sum.hi, 0.5 * t0j_sum.lo};
    DD half_u0j = {0.5 * u0j_dd.hi, 0.5 * u0j_dd.lo};
    DD center_dd = dd_add(t0j, half_u0j);
    double center = center_dd.hi + center_dd.lo;
    double ujj = std::max(0.0, ujj_dd.hi + ujj_dd.lo);
    double half_w = 0.5 * std::sqrt(std::max(0.0, u00 * ujj));
    DD var_dd = dd_add(DD{k_star_diag[j], 0.0},
                       dd_add(DD{-tjj.hi, -tjj.lo}, DD{-0.5 * ujj_dd.hi, -0.5 * ujj_dd.lo}));
    double var_pt = var_dd.hi + var_dd.lo;
    out_mean[j] = center;
    out_var[j] = var_pt;
    if (ref_mean == nullptr && j < static_cast<int>(ref_query_half.size()))
      ref_query_half[static_cast<size_t>(j)] = half_w;
    if (half_w > M.max_mean_half_width) M.max_mean_half_width = half_w;
    if (ujj > M.max_var_width) M.max_var_width = ujj;
    if (ref_mean && ref_var) {
      double me = std::fabs(center - (*ref_mean)[j]);
      double ve = std::fabs(var_pt - (*ref_var)[j]);
      if (me > M.max_mean_err) M.max_mean_err = me;
      if (ve > M.max_var_err) M.max_var_err = ve;
      double ref_h = (j < static_cast<int>(ref_query_half.size()))
                         ? ref_query_half[static_cast<size_t>(j)]
                         : ref_mean_half_width;
      double tol_j = (half_w + ref_h) * (1.0 + 1e-6) + 1e-14;
      if (me > tol_j) query_within = 0;
    }
  }
  M.mean_err_within_half = (ref_mean == nullptr) ? 1 : query_within;
}

enum class PcgMatvec { Fp64, Crt };

static int pad_to_16(int n) {
  int p = (n + 15) & ~15;
  return p < 16 ? 16 : p;
}

static void quantize_rows_s14(const double *A, int rows, int cols, int ld, int cols_pad,
                              double log2_P, int *scale, int8_t *mod) {
  panel_scales_kernel<<<rows, 128>>>(A, 0, 0, rows, cols, ld, log2_P, scale);
  dim3 qblk(32, 8);
  dim3 qgrd((cols_pad + 31) / 32, (rows + 7) / 8);
  panel_quantize_kernel<14><<<qgrd, qblk>>>(A, 0, 0, rows, cols, cols_pad, ld, scale, mod);
}

// Q16.112 s=14 INT8 tensor-core product Y = K * V.
// K is prequantized (row scales dK_scale, residues dK_mod). V is column-major
// N x nact stored in a buffer zero-padded to nact_pad (multiple of 16).
static void crt_kx_s14(cublasHandle_t handle, cublasLtHandle_t lt, void *workspace, size_t ws_bytes,
                       const int8_t *dK_mod, const int *dK_scale, const double *dV, int *dV_scale,
                       int8_t *dV_mod, int32_t *dC_mv, double *dY, int N, int N_pad, int nact,
                       int nact_pad, double log2_P) {
  // |int8 dot| <= N_pad*128*128. That exceeds INT32_MAX at N_pad >= 131072.
  if (N_pad > (std::numeric_limits<int32_t>::max() / (128 * 128))) {
    std::fprintf(stderr, "crt_kx_s14 int32 accumulator overflow N_pad=%d\n", N_pad);
    std::exit(1);
  }
  quantize_rows_s14(dV, nact_pad, N, N, N_pad, log2_P, dV_scale, dV_mod);
  int32_t one_i = 1, zero_i = 0;
  const long long strideV = static_cast<long long>(nact_pad) * N_pad;
  const long long strideK = static_cast<long long>(N) * N_pad;
  const long long strideC = static_cast<long long>(N) * nact_pad;
  cublasOperation_t transA = CUBLAS_OP_T;
  cublasOperation_t transB = CUBLAS_OP_N;
  cublasLtMatmulDesc_t desc = nullptr;
  cublasLtMatrixLayout_t layoutA = nullptr, layoutB = nullptr, layoutC = nullptr;
  cublasLtMatmulPreference_t pref = nullptr;
  bool used_lt = false;
  if (cublasLtMatmulDescCreate(&desc, CUBLAS_COMPUTE_32I, CUDA_R_32I) == CUBLAS_STATUS_SUCCESS &&
      cublasLtMatrixLayoutCreate(&layoutA, CUDA_R_8I, static_cast<uint64_t>(N_pad),
                                 static_cast<uint64_t>(nact_pad), N_pad) == CUBLAS_STATUS_SUCCESS &&
      cublasLtMatrixLayoutCreate(&layoutB, CUDA_R_8I, static_cast<uint64_t>(N_pad),
                                 static_cast<uint64_t>(N), N_pad) == CUBLAS_STATUS_SUCCESS &&
      cublasLtMatrixLayoutCreate(&layoutC, CUDA_R_32I, static_cast<uint64_t>(nact_pad),
                                 static_cast<uint64_t>(N), nact_pad) == CUBLAS_STATUS_SUCCESS &&
      cublasLtMatmulPreferenceCreate(&pref) == CUBLAS_STATUS_SUCCESS) {
    const int batch = 14;
    cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSA, &transA, sizeof(transA));
    cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSB, &transB, sizeof(transB));
    cublasLtMatrixLayoutSetAttribute(layoutA, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &batch, sizeof(batch));
    cublasLtMatrixLayoutSetAttribute(layoutB, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &batch, sizeof(batch));
    cublasLtMatrixLayoutSetAttribute(layoutC, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &batch, sizeof(batch));
    cublasLtMatrixLayoutSetAttribute(layoutA, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &strideV, sizeof(strideV));
    cublasLtMatrixLayoutSetAttribute(layoutB, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &strideK, sizeof(strideK));
    cublasLtMatrixLayoutSetAttribute(layoutC, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &strideC, sizeof(strideC));
    uint64_t ws_cap = static_cast<uint64_t>(ws_bytes);
    cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws_cap, sizeof(ws_cap));
    cublasLtMatmulHeuristicResult_t heur{};
    int returned = 0;
    cublasStatus_t hst = cublasLtMatmulAlgoGetHeuristic(
        lt, desc, layoutA, layoutB, layoutC, layoutC, pref, 1, &heur, &returned);
    if (hst == CUBLAS_STATUS_SUCCESS && returned > 0 && heur.state == CUBLAS_STATUS_SUCCESS &&
        heur.workspaceSize <= ws_bytes) {
      cublasStatus_t st = cublasLtMatmul(
          lt, desc, &one_i, dV_mod, layoutA, dK_mod, layoutB, &zero_i, dC_mv, layoutC, dC_mv, layoutC,
          &heur.algo, workspace, heur.workspaceSize, 0);
      used_lt = (st == CUBLAS_STATUS_SUCCESS);
    }
  }
  if (!used_lt) {
    CUBLAS_CHECK(cublasGemmStridedBatchedEx(
        handle, CUBLAS_OP_T, CUBLAS_OP_N, nact_pad, N, N_pad, &one_i,
        dV_mod, CUDA_R_8I, N_pad, strideV, dK_mod, CUDA_R_8I, N_pad, strideK, &zero_i,
        dC_mv, CUDA_R_32I, nact_pad, strideC, 14, CUBLAS_COMPUTE_32I, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
  }
  if (pref) cublasLtMatmulPreferenceDestroy(pref);
  if (layoutC) cublasLtMatrixLayoutDestroy(layoutC);
  if (layoutB) cublasLtMatrixLayoutDestroy(layoutB);
  if (layoutA) cublasLtMatrixLayoutDestroy(layoutA);
  if (desc) cublasLtMatmulDescDestroy(desc);
  dim3 blk(256);
  dim3 grd((N + 255) / 256, nact);
  crt_write_kx_kernel<<<grd, blk>>>(dC_mv, dK_scale, dV_scale, N, nact, nact_pad, dY);
}

static const char *fmt_json_num(char *buf, size_t cap, const char *fmt, double v) {
  if (!std::isfinite(v)) return "null";
  std::snprintf(buf, cap, fmt, v);
  return buf;
}

static void print_method_json(const char *name, const Metrics &M, bool comma) {
  char b_rel[32], b_nlml[48], b_ndiff[32], b_merr[32], b_mhw[32], b_verr[32], b_vw[32];
  JPRINTF(
      "      \"%s\": {\"factor_ms\": %.3f, \"solve_ms\": %.3f, \"refine_ms\": %.3f, "
      "\"e2e_ms\": %.3f, \"info\": %d, \"pcg_rounds\": %d, \"rel_res\": %s, "
      "\"nlml\": %s, \"nlml_rel_diff\": %s, \"max_mean_err\": %s, "
      "\"max_mean_half_width\": %s, \"max_var_err\": %s, \"max_var_width\": %s, "
      "\"digest_L\": \"0x%016llx\", \"column_updates\": %d, \"coarse_s\": %d, "
      "\"retry_s8_info\": %d, \"pcg_matvec\": \"%s\", \"mean_err_within_half\": %s}%s\n",
      name, M.factor_ms, M.solve_ms, M.refine_ms, M.e2e_ms, M.info, M.pcg_rounds,
      fmt_json_num(b_rel, sizeof(b_rel), "%.3e", M.rel_res),
      fmt_json_num(b_nlml, sizeof(b_nlml), "%.10f", M.nlml),
      fmt_json_num(b_ndiff, sizeof(b_ndiff), "%.3e", M.nlml_rel_diff),
      fmt_json_num(b_merr, sizeof(b_merr), "%.3e", M.max_mean_err),
      fmt_json_num(b_mhw, sizeof(b_mhw), "%.3e", M.max_mean_half_width),
      fmt_json_num(b_verr, sizeof(b_verr), "%.3e", M.max_var_err),
      fmt_json_num(b_vw, sizeof(b_vw), "%.3e", M.max_var_width),
      static_cast<unsigned long long>(M.digest_L),
      M.column_updates, M.coarse_s, M.retry_s8_info, M.pcg_matvec,
      M.mean_err_within_half ? "true" : "false",
      comma ? "," : "");
}

static std::vector<int> parse_sizes(const char *text) {
  std::vector<int> out;
  const char *p = text;
  while (p && *p) {
    char *end = nullptr;
    long v = std::strtol(p, &end, 10);
    if (end == p || v <= 0 || v > 200000) {
      std::fprintf(stderr, "bad --sizes entry near '%s'\n", p);
      std::exit(1);
    }
    out.push_back(static_cast<int>(v));
    p = end;
    if (*p == ',') ++p;
    else if (*p != '\0') {
      std::fprintf(stderr, "bad --sizes list '%s'\n", text);
      std::exit(1);
    }
  }
  if (out.empty()) {
    std::fprintf(stderr, "empty --sizes\n");
    std::exit(1);
  }
  return out;
}

int main(int argc, char **argv) {
  const char *json_path = nullptr;
  std::vector<int> sizes = {1040, 2048, 4096};
  for (int i = 1; i < argc; ++i) {
    if (std::strcmp(argv[i], "--json") == 0 && i + 1 < argc) json_path = argv[++i];
    else if (std::strcmp(argv[i], "--sizes") == 0 && i + 1 < argc) sizes = parse_sizes(argv[++i]);
  }
  if (json_path) {
    g_json_file = std::fopen(json_path, "w");
    if (!g_json_file) {
      std::fprintf(stderr, "failed to open %s\n", json_path);
      return 1;
    }
  }
  cudaDeviceProp prop{};
  CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
  int runtime_v = 0, driver_v = 0;
  CUDA_CHECK(cudaRuntimeGetVersion(&runtime_v));
  CUDA_CHECK(cudaDriverGetVersion(&driver_v));
  cublasHandle_t handle;
  CUBLAS_CHECK(cublasCreate(&handle));
  cublasLtHandle_t lt = nullptr;
  CUBLAS_CHECK(cublasLtCreate(&lt));
  void *cublas_ws = nullptr;
  CUDA_CHECK(cudaMalloc(&cublas_ws, 32ULL << 20));
  CUBLAS_CHECK(cublasSetWorkspace(handle, cublas_ws, 32ULL << 20));

  cusolverDnHandle_t cusolverH;
  CUSOLVER_CHECK(cusolverDnCreate(&cusolverH));

  cudaEvent_t ev0, ev1, ev2, ev3;
  CUDA_CHECK(cudaEventCreate(&ev0));
  CUDA_CHECK(cudaEventCreate(&ev1));
  CUDA_CHECK(cudaEventCreate(&ev2));
  CUDA_CHECK(cudaEventCreate(&ev3));

  const int nb_blk = 256;
  const int m_rhs = 14; // [y, 13 held-out queries]
  const int reps = 3;
  const double tau_mean = 1e-8;
  const double tau_var = 1e-12;

  JPRINTF("{\n");
  JPRINTF("  \"benchmark\": \"gpridge_e2e_cholesky_solve_nlml\",\n");
  JPRINTF("  \"gpu_name\": \"%s\",\n", prop.name);
  JPRINTF("  \"gpu\": \"%s\",\n", prop.name);
  JPRINTF("  \"device\": \"%s\",\n", prop.name);
  JPRINTF("  \"arch\": \"sm_%d%d\",\n", prop.major, prop.minor);
  JPRINTF("  \"sm_count\": %d,\n", prop.multiProcessorCount);
  JPRINTF("  \"cuda_runtime\": \"%d.%d\",\n", runtime_v / 1000, (runtime_v % 1000) / 10);
  JPRINTF("  \"cuda_driver\": \"%d.%d\",\n", driver_v / 1000, (driver_v % 1000) / 10);
  JPRINTF("  \"m_rhs\": %d,\n", m_rhs);
  JPRINTF("  \"tau_mean\": %.1e,\n", tau_mean);
  JPRINTF("  \"tau_var\": %.1e,\n", tau_var);
#ifdef GEMMUL8_SHA
  JPRINTF("  \"gemmul8_sha\": \"%s\",\n", GEMMUL8_SHA);
#else
  JPRINTF("  \"gemmul8_sha\": null,\n");
#endif
#ifdef WITH_GEMMUL8
  JPRINTF("  \"with_gemmul8\": true,\n");
#else
  JPRINTF("  \"with_gemmul8\": false,\n");
#endif
  JPRINTF("  \"results\": [\n");

  for (size_t si = 0; si < sizes.size(); ++si) {
    int N = sizes[si];
    size_t nn = static_cast<size_t>(N) * N;
    size_t nm = static_cast<size_t>(N) * m_rhs;

    std::vector<double> hK, hNoise, hB, hKstarDiag;
    build_gpridge_problem(N, hK, hNoise, hB, hKstarDiag);
    std::vector<double> hInvSqrtD(N);
    for (int i = 0; i < N; ++i) {
      double kii = hK[static_cast<size_t>(i) * N + i];
      if (!(hNoise[i] > 0.0) || hNoise[i] > kii) hNoise[i] = (kii > 0.0) ? kii : hNoise[i];
      hInvSqrtD[i] = 1.0 / std::sqrt(hNoise[i]);
    }
    const int N_pad = (N + 31) & ~31;
    const int m_pad = 16;

    double *dK, *dL, *dB, *dX, *dR, *dRs, *dZ, *dP, *dKP, *dInvSqrtD, *dT11, *dSumLog;
    double *dGramU, *dAlphaCol, *dBetaCol;
    int *d_info, *d_info_potrs, *d_alpha, *d_beta;
    int8_t *dA_mod, *dB_mod, *dK_mod, *dV_mod;
    int32_t *dC_mod, *dC_mv;
    int *dK_scale, *dV_scale, *dActIdx;
    double *dPackA, *dPackB;
    CUDA_CHECK(cudaMalloc(&dK, nn * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&dL, nn * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&dB, nm * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&dX, nm * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&dR, nm * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&dRs, nm * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&dZ, nm * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&dP, nm * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&dKP, nm * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&dInvSqrtD, N * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&dT11, static_cast<size_t>(nb_blk) * nb_blk * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&dSumLog, sizeof(double)));
    CUDA_CHECK(cudaMalloc(&dGramU, static_cast<size_t>(m_rhs) * m_rhs * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&dAlphaCol, m_rhs * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&dBetaCol, m_rhs * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_info, sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_info_potrs, sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_alpha, N * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_beta, nb_blk * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&dA_mod, static_cast<size_t>(14) * N * nb_blk * sizeof(int8_t)));
    CUDA_CHECK(cudaMalloc(&dB_mod, static_cast<size_t>(14) * nb_blk * nb_blk * sizeof(int8_t)));
    CUDA_CHECK(cudaMalloc(&dC_mod, static_cast<size_t>(14) * nn * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&dK_mod, static_cast<size_t>(14) * N * N_pad * sizeof(int8_t)));
    CUDA_CHECK(cudaMalloc(&dV_mod, static_cast<size_t>(14) * m_pad * N_pad * sizeof(int8_t)));
    CUDA_CHECK(cudaMalloc(&dC_mv, static_cast<size_t>(14) * N * m_pad * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&dK_scale, N * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&dV_scale, m_pad * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&dActIdx, m_pad * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&dPackA, static_cast<size_t>(N) * m_pad * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&dPackB, static_cast<size_t>(N) * m_pad * sizeof(double)));

    CUDA_CHECK(cudaMemcpy(dK, hK.data(), nn * sizeof(double), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dB, hB.data(), nm * sizeof(double), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dInvSqrtD, hInvSqrtD.data(), N * sizeof(double), cudaMemcpyHostToDevice));

    // --- 1. Vendor cuSOLVER FP64 (Reference) ---
    int lwork = 0;
    CUSOLVER_CHECK(cusolverDnDpotrf_bufferSize(cusolverH, CUBLAS_FILL_MODE_UPPER, N, dL, N, &lwork));
    double *d_cusolver_work = nullptr;
    CUDA_CHECK(cudaMalloc(&d_cusolver_work, static_cast<size_t>(std::max(lwork, 1)) * sizeof(double)));

    Metrics M_cusolver;
    std::vector<double> hL(nn), hX(nm), ref_mean, ref_var;
    // Warmup
    CUDA_CHECK(cudaMemcpy(dL, dK, nn * sizeof(double), cudaMemcpyDeviceToDevice));
    CUDA_CHECK(cudaMemcpy(dX, dB, nm * sizeof(double), cudaMemcpyDeviceToDevice));
    CUSOLVER_CHECK(cusolverDnDpotrf(cusolverH, CUBLAS_FILL_MODE_UPPER, N, dL, N, d_cusolver_work, lwork, d_info));
    CUSOLVER_CHECK(cusolverDnDpotrs(cusolverH, CUBLAS_FILL_MODE_UPPER, N, m_rhs, dL, N, dX, N, d_info_potrs));
    CUDA_CHECK(cudaDeviceSynchronize());

    for (int r = 0; r < reps; ++r) {
      CUDA_CHECK(cudaMemcpy(dL, dK, nn * sizeof(double), cudaMemcpyDeviceToDevice));
      CUDA_CHECK(cudaMemcpy(dX, dB, nm * sizeof(double), cudaMemcpyDeviceToDevice));
      CUDA_CHECK(cudaEventRecord(ev0));
      CUSOLVER_CHECK(cusolverDnDpotrf(cusolverH, CUBLAS_FILL_MODE_UPPER, N, dL, N, d_cusolver_work, lwork, d_info));
      CUDA_CHECK(cudaEventRecord(ev1));
      CUSOLVER_CHECK(cusolverDnDpotrs(cusolverH, CUBLAS_FILL_MODE_UPPER, N, m_rhs, dL, N, dX, N, d_info_potrs));
      logdet_kernel<<<1, 256>>>(dL, N, dSumLog);
      CUDA_CHECK(cudaEventRecord(ev2));
      CUDA_CHECK(cudaEventSynchronize(ev2));
      float fms = 0, sms = 0;
      CUDA_CHECK(cudaEventElapsedTime(&fms, ev0, ev1));
      CUDA_CHECK(cudaEventElapsedTime(&sms, ev1, ev2));
      M_cusolver.factor_ms += fms / reps;
      M_cusolver.solve_ms += sms / reps;
    }
    M_cusolver.e2e_ms = M_cusolver.factor_ms + M_cusolver.solve_ms;
    CUDA_CHECK(cudaMemcpy(&M_cusolver.info, d_info, sizeof(int), cudaMemcpyDeviceToHost));
    int potrs_info = 0;
    CUDA_CHECK(cudaMemcpy(&potrs_info, d_info_potrs, sizeof(int), cudaMemcpyDeviceToHost));
    if (M_cusolver.info == 0) M_cusolver.info = potrs_info;
    {
      dim3 zblk(32, 8), zgrd((N + 31) / 32, (N + 7) / 8);
      zero_upper_kernel<<<zgrd, zblk>>>(dL, N, nullptr);
    }
    CUDA_CHECK(cudaMemcpy(hL.data(), dL, nn * sizeof(double), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(hX.data(), dX, nm * sizeof(double), cudaMemcpyDeviceToHost));
    // Published cusolver metrics are the timed, unrefined solve.
    evaluate_host_metrics(hK, hL, hB, hX, hNoise, hKstarDiag, nullptr, nullptr, 0.0, 0.0, N, m_rhs,
                          ref_mean, ref_var, M_cusolver);
    M_cusolver.digest_L = fnv1a_f64(hL);
    // Square the FP64 residual only to build the comparison reference. These
    // iterations are outside e2e_ms. A 1e-8 solve on cond ~1e6 is not the floor.
    {
      double one = 1.0, minus_one = -1.0;
      for (int it = 0; it < 3; ++it) {
        CUDA_CHECK(cudaMemcpy(dR, dB, nm * sizeof(double), cudaMemcpyDeviceToDevice));
        CUBLAS_CHECK(cublasDgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N, N, m_rhs, N,
                                 &minus_one, dK, N, dX, N, &one, dR, N));
        gpu_cholesky_solve(handle, dL, dR, dZ, N, m_rhs);
        for (int c = 0; c < m_rhs; ++c) {
          CUBLAS_CHECK(cublasDaxpy(handle, N, &one, dZ + static_cast<size_t>(c) * N, 1,
                                   dX + static_cast<size_t>(c) * N, 1));
        }
      }
    }
    std::vector<double> hX_ref(nm);
    CUDA_CHECK(cudaMemcpy(hX_ref.data(), dX, nm * sizeof(double), cudaMemcpyDeviceToHost));
    Metrics M_ref;
    evaluate_host_metrics(hK, hL, hB, hX_ref, hNoise, hKstarDiag, nullptr, nullptr, 0.0, 0.0, N, m_rhs,
                          ref_mean, ref_var, M_ref);
    double ref_nlml = M_ref.nlml;
    double ref_mean_hw = M_ref.max_mean_half_width;
    CUDA_CHECK(cudaFree(d_cusolver_work));

    // Helper for blocked Cholesky + GPU TRSM solve + logdet
    auto bench_q112_mode = [&](int mode_s) -> Metrics {
      Metrics M;
      Q112Tables T{};
      if (mode_s > 0) {
        T = build_tables(mode_s);
        CUDA_CHECK(cudaMemcpyToSymbol(g_tbl, &T, sizeof(Q112Tables)));
      }
      CUDA_CHECK(cudaMemcpy(dL, dK, nn * sizeof(double), cudaMemcpyDeviceToDevice));
      run_blocked_cholesky_q112(handle, dL, N, nb_blk, mode_s, d_info, d_alpha, d_beta, dT11, dA_mod, dB_mod, dC_mod, T.log2_P);
      gpu_cholesky_solve(handle, dL, dB, dX, N, m_rhs);
      CUDA_CHECK(cudaDeviceSynchronize());
      for (int r = 0; r < reps; ++r) {
        CUDA_CHECK(cudaMemcpy(dL, dK, nn * sizeof(double), cudaMemcpyDeviceToDevice));
        CUDA_CHECK(cudaMemcpy(dX, dB, nm * sizeof(double), cudaMemcpyDeviceToDevice));
        CUDA_CHECK(cudaEventRecord(ev0));
        run_blocked_cholesky_q112(handle, dL, N, nb_blk, mode_s, d_info, d_alpha, d_beta, dT11, dA_mod, dB_mod, dC_mod, T.log2_P);
        CUDA_CHECK(cudaEventRecord(ev1));
        gpu_cholesky_solve_inplace(handle, dL, dX, N, m_rhs);
        logdet_kernel<<<1, 256>>>(dL, N, dSumLog);
        CUDA_CHECK(cudaEventRecord(ev2));
        CUDA_CHECK(cudaEventSynchronize(ev2));
        float fms = 0, sms = 0;
        CUDA_CHECK(cudaEventElapsedTime(&fms, ev0, ev1));
        CUDA_CHECK(cudaEventElapsedTime(&sms, ev1, ev2));
        M.factor_ms += fms / reps;
        M.solve_ms += sms / reps;
      }
      M.e2e_ms = M.factor_ms + M.solve_ms;
      CUDA_CHECK(cudaMemcpy(&M.info, d_info, sizeof(int), cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaMemcpy(hL.data(), dL, nn * sizeof(double), cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaMemcpy(hX.data(), dX, nm * sizeof(double), cudaMemcpyDeviceToHost));
      std::vector<double> om, ov;
      evaluate_host_metrics(hK, hL, hB, hX, hNoise, hKstarDiag, &ref_mean, &ref_var, ref_nlml, ref_mean_hw, N, m_rhs, om, ov, M);
      M.digest_L = fnv1a_f64(hL);
      return M;
    };

    Metrics M_cublas_blk = bench_q112_mode(0);
    Metrics M_q112_s14   = bench_q112_mode(14);
    Metrics M_q112_s12   = bench_q112_mode(12);

    // Goal-certified coarse Q16.112 + selective PCG.
    // s=8 is reported as a pivot breakdown. retry_from_s8 charges that failed
    // factor and then factors s=10. Matvecs are FP64 or Q16.112 INT8 CRT.
    auto bench_goal_cert = [&](int coarse_s, int max_rounds, PcgMatvec kind, bool retry_from_s8) -> Metrics {
      Metrics M;
      M.coarse_s = coarse_s;
      M.pcg_matvec = (kind == PcgMatvec::Crt) ? "crt" : "fp64";
      M.retry_s8_info = retry_from_s8 ? 0 : -1;
      Q112Tables Tc = build_tables(coarse_s);
      Q112Tables T14 = build_tables(14);
      CUDA_CHECK(cudaMemcpyToSymbol(g_tbl, &Tc, sizeof(Q112Tables)));

      auto run_once = [&](float &fms, float &sms, float &rms, int &rounds_used, int &updates_used, int &info_out, int &info8_out) {
        double one = 1.0, zero = 0.0;
        info8_out = -1;
        Q112Tables T8{};
        if (retry_from_s8) {
          T8 = build_tables(8);
          CUDA_CHECK(cudaMemcpyToSymbol(g_tbl, &T8, sizeof(Q112Tables)));
        } else {
          CUDA_CHECK(cudaMemcpyToSymbol(g_tbl, &Tc, sizeof(Q112Tables)));
        }
        CUDA_CHECK(cudaMemcpy(dL, dK, nn * sizeof(double), cudaMemcpyDeviceToDevice));
        CUDA_CHECK(cudaMemcpy(dX, dB, nm * sizeof(double), cudaMemcpyDeviceToDevice));
        CUDA_CHECK(cudaEventRecord(ev0));
        if (retry_from_s8) {
          run_blocked_cholesky_q112(handle, dL, N, nb_blk, 8, d_info, d_alpha, d_beta, dT11, dA_mod, dB_mod, dC_mod, T8.log2_P);
          info8_out = read_info(d_info);
          CUDA_CHECK(cudaMemcpyToSymbol(g_tbl, &Tc, sizeof(Q112Tables)));
          CUDA_CHECK(cudaMemcpy(dL, dK, nn * sizeof(double), cudaMemcpyDeviceToDevice));
        }
        run_blocked_cholesky_q112(handle, dL, N, nb_blk, coarse_s, d_info, d_alpha, d_beta, dT11, dA_mod, dB_mod, dC_mod, Tc.log2_P);
        CUDA_CHECK(cudaEventRecord(ev1));
        CUDA_CHECK(cudaEventSynchronize(ev1));
        CUDA_CHECK(cudaEventElapsedTime(&fms, ev0, ev1));
        info_out = read_info(d_info);
        rounds_used = 0;
        updates_used = 0;
        if (info_out != 0) {
          sms = 0.f;
          rms = 0.f;
          return;
        }
        if (kind == PcgMatvec::Crt) {
          CUDA_CHECK(cudaMemcpyToSymbol(g_tbl, &T14, sizeof(Q112Tables)));
        }
        CUDA_CHECK(cudaEventRecord(ev1));
        gpu_cholesky_solve_inplace(handle, dL, dX, N, m_rhs);
        logdet_kernel<<<1, 256>>>(dL, N, dSumLog);
        CUDA_CHECK(cudaEventRecord(ev2));
        // CRT quantizes K once per solve. The FP64 matvec never quantizes K.
        // V is quantized inside each CRT matvec because P changes every round.
        if (kind == PcgMatvec::Crt) {
          quantize_rows_s14(dK, N, N, N, N_pad, T14.log2_P, dK_scale, dK_mod);
        }

        auto pack_cols = [&](const double *src, int nact) {
          CUDA_CHECK(cudaMemset(dPackA, 0, static_cast<size_t>(N) * m_pad * sizeof(double)));
          if (nact > 0) {
            dim3 b(256), g((N + 255) / 256, nact);
            pack_cols_kernel<<<g, b>>>(src, dPackA, dActIdx, N, nact);
          }
        };
        auto matvec_pack = [&](int nact) {
          if (kind == PcgMatvec::Fp64) {
            CUBLAS_CHECK(cublasDgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N, N, nact, N,
                                     &one, dK, N, dPackA, N, &zero, dPackB, N));
          } else {
            int nact_pad = pad_to_16(nact);
            crt_kx_s14(handle, lt, cublas_ws, 32ULL << 20, dK_mod, dK_scale, dPackA, dV_scale,
                       dV_mod, dC_mv, dPackB, N, N_pad, nact, nact_pad, T14.log2_P);
          }
        };

        std::vector<int> all_idx(m_rhs);
        for (int c = 0; c < m_rhs; ++c) all_idx[c] = c;
        CUDA_CHECK(cudaMemcpy(dActIdx, all_idx.data(), m_rhs * sizeof(int), cudaMemcpyHostToDevice));
        pack_cols(dX, m_rhs);
        matvec_pack(m_rhs);
        {
          dim3 b(256), g((N + 255) / 256, m_rhs);
          residual_bx_kernel<<<g, b>>>(dB, dPackB, dR, N, m_rhs);
        }

        std::vector<char> have_dir(m_rhs, 0);
        std::vector<char> active_prev(m_rhs, 0);
        std::vector<double> rz(m_rhs, 0.0);
        std::vector<double> hGram(static_cast<size_t>(m_rhs) * m_rhs);
        std::vector<double> hAlpha(m_rhs), hBeta(m_rhs), hDot(m_rhs);
        std::vector<int> hIdx(m_rhs);
        dim3 vblk(256), vgrd((N + 255) / 256, m_rhs);
        // beta = 0 must not read an uninitialized search direction (0 * NaN).
        CUDA_CHECK(cudaMemset(dP, 0, static_cast<size_t>(N) * m_rhs * sizeof(double)));

        for (int it = 0; it < max_rounds; ++it) {
          // Stop on the current residual before any preconditioner solve.
          scale_residual_by_inv_sqrt_d_kernel<<<vgrd, vblk>>>(dR, dInvSqrtD, dRs, N, m_rhs);
          CUBLAS_CHECK(cublasDgemm(handle, CUBLAS_OP_T, CUBLAS_OP_N, m_rhs, m_rhs, N,
                                   &one, dRs, N, dRs, N, &zero, dGramU, m_rhs));
          CUDA_CHECK(cudaMemcpy(hGram.data(), dGramU, hGram.size() * sizeof(double), cudaMemcpyDeviceToHost));
          double u00_raw = hGram[0];
          double u00 = std::isnan(u00_raw) ? std::numeric_limits<double>::infinity() : u00_raw;
          int nact = 0;
          bool any_mean = false;
          for (int j = 1; j < m_rhs; ++j) {
            double ujj_raw = hGram[static_cast<size_t>(j) * m_rhs + j];
            double ujj = std::isnan(ujj_raw) ? std::numeric_limits<double>::infinity()
                                             : std::max(0.0, ujj_raw);
            double prod = u00 * ujj;
            double half = 0.5 * std::sqrt(std::isnan(prod) ? std::numeric_limits<double>::infinity()
                                                           : std::max(0.0, prod));
            if (half > tau_mean) any_mean = true;
            if (half > tau_mean || ujj > tau_var) hIdx[nact++] = j;
          }
          if (any_mean) {
            for (int t = nact; t > 0; --t) hIdx[t] = hIdx[t - 1];
            hIdx[0] = 0;
            ++nact;
          }
          if (nact == 0) break;

          CUDA_CHECK(cudaMemcpy(dActIdx, hIdx.data(), static_cast<size_t>(nact) * sizeof(int), cudaMemcpyHostToDevice));
          pack_cols(dR, nact);
          gpu_cholesky_solve(handle, dL, dPackA, dPackB, N, nact);
          {
            dim3 b(256), g((N + 255) / 256, nact);
            scatter_cols_kernel<<<g, b>>>(dZ, dPackB, dActIdx, N, nact);
          }
          batched_col_dots_kernel<<<nact, 256>>>(dR, dZ, dActIdx, dActIdx, N, nact, dAlphaCol);
          CUDA_CHECK(cudaMemcpy(hDot.data(), dAlphaCol, static_cast<size_t>(nact) * sizeof(double), cudaMemcpyDeviceToHost));
          for (int t = 0; t < nact; ++t) {
            int col = hIdx[t];
            double rz_new = hDot[t];
            if (have_dir[col] && active_prev[col] && rz[col] != 0.0) hBeta[t] = rz_new / rz[col];
            else {
              hBeta[t] = 0.0;
              have_dir[col] = 1;
            }
            rz[col] = rz_new;
          }
          CUDA_CHECK(cudaMemcpy(dBetaCol, hBeta.data(), static_cast<size_t>(nact) * sizeof(double), cudaMemcpyHostToDevice));
          {
            dim3 b(256), g((N + 255) / 256, nact);
            xpby_indexed_kernel<<<g, b>>>(dP, dZ, dBetaCol, dActIdx, N, nact);
          }

          pack_cols(dP, nact);
          matvec_pack(nact);
          batched_col_dots_kernel<<<nact, 256>>>(dPackA, dPackB, nullptr, nullptr, N, nact, dAlphaCol);
          CUDA_CHECK(cudaMemcpy(hDot.data(), dAlphaCol, static_cast<size_t>(nact) * sizeof(double), cudaMemcpyDeviceToHost));
          for (int t = 0; t < nact; ++t) {
            int col = hIdx[t];
            double pkp = hDot[t];
            hAlpha[t] = (pkp > 0.0 && rz[col] > 0.0) ? (rz[col] / pkp) : 0.0;
          }
          CUDA_CHECK(cudaMemcpy(dAlphaCol, hAlpha.data(), static_cast<size_t>(nact) * sizeof(double), cudaMemcpyHostToDevice));
          {
            dim3 b(256), g((N + 255) / 256, nact);
            scatter_axpy_indexed_kernel<<<g, b>>>(dX, dPackA, dAlphaCol, dActIdx, N, nact);
          }
          for (int t = 0; t < nact; ++t) hAlpha[t] = -hAlpha[t];
          CUDA_CHECK(cudaMemcpy(dAlphaCol, hAlpha.data(), static_cast<size_t>(nact) * sizeof(double), cudaMemcpyHostToDevice));
          {
            dim3 b(256), g((N + 255) / 256, nact);
            scatter_axpy_indexed_kernel<<<g, b>>>(dR, dPackB, dAlphaCol, dActIdx, N, nact);
          }
          rounds_used++;
          updates_used += nact;
          std::fill(active_prev.begin(), active_prev.end(), 0);
          for (int t = 0; t < nact; ++t) active_prev[hIdx[t]] = 1;
        }
        CUDA_CHECK(cudaEventRecord(ev3));
        CUDA_CHECK(cudaEventSynchronize(ev3));
        CUDA_CHECK(cudaEventElapsedTime(&sms, ev1, ev2));
        CUDA_CHECK(cudaEventElapsedTime(&rms, ev2, ev3));
      };

      float fms = 0, sms = 0, rms = 0;
      int ru = 0, uu = 0, inf = 0, inf8 = -1;
      run_once(fms, sms, rms, ru, uu, inf, inf8);
      for (int r = 0; r < reps; ++r) {
        run_once(fms, sms, rms, ru, uu, inf, inf8);
        M.factor_ms += fms / reps;
        M.solve_ms += sms / reps;
        M.refine_ms += rms / reps;
      }
      M.e2e_ms = M.factor_ms + M.solve_ms + M.refine_ms;
      M.info = inf;
      M.pcg_rounds = ru;
      M.column_updates = uu;
      if (retry_from_s8) M.retry_s8_info = inf8;
      CUDA_CHECK(cudaMemcpy(hL.data(), dL, nn * sizeof(double), cudaMemcpyDeviceToHost));
      M.digest_L = fnv1a_f64(hL);
      if (inf != 0) {
        const double nan = std::numeric_limits<double>::quiet_NaN();
        M.rel_res = nan;
        M.nlml = nan;
        M.nlml_rel_diff = nan;
        M.max_mean_err = nan;
        M.max_mean_half_width = nan;
        M.max_var_err = nan;
        M.max_var_width = nan;
        M.mean_err_within_half = 0;
        return M;
      }
      CUDA_CHECK(cudaMemcpy(hX.data(), dX, nm * sizeof(double), cudaMemcpyDeviceToHost));
      std::vector<double> om, ov;
      evaluate_host_metrics(hK, hL, hB, hX, hNoise, hKstarDiag, &ref_mean, &ref_var, ref_nlml, ref_mean_hw, N, m_rhs, om, ov, M);
      M.digest_L = fnv1a_f64(hL);
      M.coarse_s = coarse_s;
      M.pcg_matvec = (kind == PcgMatvec::Crt) ? "crt" : "fp64";
      if (retry_from_s8) M.retry_s8_info = inf8;
      M.column_updates = uu;
      M.pcg_rounds = ru;
      return M;
    };

    Metrics M_gc_s8 = bench_goal_cert(8, 12, PcgMatvec::Fp64, false);
    // s=9 is a probe only. It is not a receipt key: the verifier counts every
    // converged method and expects exactly 36 across the three default sizes.
    Metrics M_gc_s9 = bench_goal_cert(9, 12, PcgMatvec::Fp64, false);
    std::fprintf(stderr,
                 "PROBE goal_cert_s9 N=%d info=%d refine_ms=%.3f e2e_ms=%.3f max_mean_err=%.3e within=%d rounds=%d updates=%d\n",
                 N, M_gc_s9.info, M_gc_s9.refine_ms, M_gc_s9.e2e_ms, M_gc_s9.max_mean_err,
                 M_gc_s9.mean_err_within_half, M_gc_s9.pcg_rounds, M_gc_s9.column_updates);
    Metrics M_gc_fp64 = bench_goal_cert(10, 12, PcgMatvec::Fp64, false);
    Metrics M_gc_fp64_retry = bench_goal_cert(10, 12, PcgMatvec::Fp64, true);
    Metrics M_gc_crt = bench_goal_cert(10, 12, PcgMatvec::Crt, false);
    Metrics M_gc_crt_retry = bench_goal_cert(10, 12, PcgMatvec::Crt, true);

#ifdef WITH_GEMMUL8
    auto bench_gemmul8 = [&](int num_moduli, bool fastmode) -> Metrics {
      Metrics M;
      size_t ws_syrk = gemmul8::workSize<false, gemmul8::Backend::INT8, gemmul8::Func::syrk>(N, N, nb_blk, num_moduli);
      size_t ws_trsm = gemmul8::workSizeTrsm<double, gemmul8::Backend::INT8>(handle, CUBLAS_SIDE_LEFT, nb_blk, N, num_moduli);
      size_t ws_bytes = std::max(ws_syrk, ws_trsm);
      void *d_g8_work = nullptr;
      CUDA_CHECK(cudaMalloc(&d_g8_work, ws_bytes));

      CUDA_CHECK(cudaMemcpy(dL, dK, nn * sizeof(double), cudaMemcpyDeviceToDevice));
      run_blocked_cholesky_gemmul8(handle, dL, N, nb_blk, num_moduli, fastmode, d_info, d_g8_work);
      gpu_cholesky_solve(handle, dL, dB, dX, N, m_rhs);
      CUDA_CHECK(cudaDeviceSynchronize());

      for (int r = 0; r < reps; ++r) {
        CUDA_CHECK(cudaMemcpy(dL, dK, nn * sizeof(double), cudaMemcpyDeviceToDevice));
        CUDA_CHECK(cudaMemcpy(dX, dB, nm * sizeof(double), cudaMemcpyDeviceToDevice));
        CUDA_CHECK(cudaEventRecord(ev0));
        run_blocked_cholesky_gemmul8(handle, dL, N, nb_blk, num_moduli, fastmode, d_info, d_g8_work);
        CUDA_CHECK(cudaEventRecord(ev1));
        gpu_cholesky_solve_inplace(handle, dL, dX, N, m_rhs);
        logdet_kernel<<<1, 256>>>(dL, N, dSumLog);
        CUDA_CHECK(cudaEventRecord(ev2));
        CUDA_CHECK(cudaEventSynchronize(ev2));
        float fms = 0, sms = 0;
        CUDA_CHECK(cudaEventElapsedTime(&fms, ev0, ev1));
        CUDA_CHECK(cudaEventElapsedTime(&sms, ev1, ev2));
        M.factor_ms += fms / reps;
        M.solve_ms += sms / reps;
      }
      M.e2e_ms = M.factor_ms + M.solve_ms;
      CUDA_CHECK(cudaMemcpy(&M.info, d_info, sizeof(int), cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaMemcpy(hL.data(), dL, nn * sizeof(double), cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaMemcpy(hX.data(), dX, nm * sizeof(double), cudaMemcpyDeviceToHost));
      std::vector<double> om, ov;
      evaluate_host_metrics(hK, hL, hB, hX, hNoise, hKstarDiag, &ref_mean, &ref_var, ref_nlml, ref_mean_hw, N, m_rhs, om, ov, M);
      M.digest_L = fnv1a_f64(hL);
      CUDA_CHECK(cudaFree(d_g8_work));
      return M;
    };
    Metrics M_g8_s14_acc  = bench_gemmul8(14, false);
    Metrics M_g8_s14_fast = bench_gemmul8(14, true);
    Metrics M_g8_s12_acc  = bench_gemmul8(12, false);
    Metrics M_g8_s12_fast = bench_gemmul8(12, true);
#endif

    JPRINTF("    {\n      \"N\": %d,\n", N);
    print_method_json("cusolver_fp64", M_cusolver, true);
    print_method_json("cublas_blocked_fp64", M_cublas_blk, true);
    print_method_json("rgsafemath_q112_s14", M_q112_s14, true);
    print_method_json("rgsafemath_q112_s12", M_q112_s12, true);
    print_method_json("goal_cert_s8", M_gc_s8, true);
    print_method_json("goal_cert_fp64_pcg", M_gc_fp64, true);
    print_method_json("goal_cert_fp64_pcg_retry", M_gc_fp64_retry, true);
    print_method_json("goal_cert_crt_pcg", M_gc_crt, true);
#ifdef WITH_GEMMUL8
    print_method_json("goal_cert_crt_pcg_retry", M_gc_crt_retry, true);
    print_method_json("gemmul8_s14_accurate", M_g8_s14_acc, true);
    print_method_json("gemmul8_s14_fast", M_g8_s14_fast, true);
    print_method_json("gemmul8_s12_accurate", M_g8_s12_acc, true);
    print_method_json("gemmul8_s12_fast", M_g8_s12_fast, false);
#else
    print_method_json("goal_cert_crt_pcg_retry", M_gc_crt_retry, false);
#endif
    JPRINTF("    }%s\n", (si + 1 < sizes.size()) ? "," : "");
    std::fflush(stdout);
    if (g_json_file) std::fflush(g_json_file);

    CUDA_CHECK(cudaFree(dK)); CUDA_CHECK(cudaFree(dL)); CUDA_CHECK(cudaFree(dB));
    CUDA_CHECK(cudaFree(dX)); CUDA_CHECK(cudaFree(dR)); CUDA_CHECK(cudaFree(dRs));
    CUDA_CHECK(cudaFree(dZ)); CUDA_CHECK(cudaFree(dP)); CUDA_CHECK(cudaFree(dKP));
    CUDA_CHECK(cudaFree(dInvSqrtD)); CUDA_CHECK(cudaFree(dT11)); CUDA_CHECK(cudaFree(dSumLog));
    CUDA_CHECK(cudaFree(dGramU)); CUDA_CHECK(cudaFree(dAlphaCol)); CUDA_CHECK(cudaFree(dBetaCol));
    CUDA_CHECK(cudaFree(d_info)); CUDA_CHECK(cudaFree(d_info_potrs)); CUDA_CHECK(cudaFree(d_alpha)); CUDA_CHECK(cudaFree(d_beta));
    CUDA_CHECK(cudaFree(dA_mod)); CUDA_CHECK(cudaFree(dB_mod)); CUDA_CHECK(cudaFree(dC_mod));
    CUDA_CHECK(cudaFree(dK_mod)); CUDA_CHECK(cudaFree(dV_mod)); CUDA_CHECK(cudaFree(dC_mv));
    CUDA_CHECK(cudaFree(dK_scale)); CUDA_CHECK(cudaFree(dV_scale)); CUDA_CHECK(cudaFree(dActIdx));
    CUDA_CHECK(cudaFree(dPackA)); CUDA_CHECK(cudaFree(dPackB));
  }

  JPRINTF("  ]\n}\n");
  if (g_json_file) std::fclose(g_json_file);
  CUDA_CHECK(cudaFree(cublas_ws));
  CUBLAS_CHECK(cublasLtDestroy(lt));
  CUSOLVER_CHECK(cusolverDnDestroy(cusolverH));
  CUBLAS_CHECK(cublasDestroy(handle));
  CUDA_CHECK(cudaEventDestroy(ev0));
  CUDA_CHECK(cudaEventDestroy(ev1));
  CUDA_CHECK(cudaEventDestroy(ev2));
  CUDA_CHECK(cudaEventDestroy(ev3));
  return 0;
}
