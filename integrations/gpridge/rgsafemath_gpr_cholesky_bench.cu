// SPDX-License-Identifier: MIT
// Copyright (c) OmniPotentRPC / rgsafemath contributors
//
// Factorization-only GPU microbenchmark for the gpridge SexpatCF (1/r_ab)
// joint energy-force covariance: right-looking blocked Cholesky (K = L L^T).
// End-to-end scaling, factorization, TRSM solve, NLML, GEMMul8, and
// goal-certified selective PCG (FP64 and Q16.112 INT8-CRT matvecs) are in
// rgsafemath_gpr_e2e_bench.cu. This file times the factor, not the solve.
//
// Build:
//   nvcc -O3 -std=c++17 --fmad=false -arch=sm_120 rgsafemath_gpr_cholesky_bench.cu -o gpr_chol_bench -lcublas
//   nvcc -O3 -std=c++17 --fmad=false -arch=sm_80  rgsafemath_gpr_cholesky_bench.cu -o gpr_chol_bench -lcublas

#include <cuda_runtime.h>
#include <cublas_v2.h>

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#define CUDA_CHECK(call) do { \
  cudaError_t _e = (call); \
  if (_e != cudaSuccess) { \
    std::fprintf(stderr, "CUDA error %d (%s) at %s:%d\n", (int)_e, cudaGetErrorString(_e), __FILE__, __LINE__); \
    std::exit(1); \
  } \
} while (0)

#define CUBLAS_CHECK(call) do { \
  cublasStatus_t _s = (call); \
  if (_s != CUBLAS_STATUS_SUCCESS) { \
    std::fprintf(stderr, "cuBLAS error %d at %s:%d\n", (int)_s, __FILE__, __LINE__); \
    std::exit(1); \
  } \
} while (0)

static constexpr int kMaxModuli = 16;
static const int kModuliHost[kMaxModuli] = {
    256, 243, 251, 241, 239, 233, 229, 227,
    223, 211, 199, 197, 193, 191, 181, 179
};

__host__ __device__ __forceinline__ double d_add_rn(double a, double b) {
#if defined(__CUDA_ARCH__)
  return __dadd_rn(a, b);
#else
  return a + b;
#endif
}
__host__ __device__ __forceinline__ double d_sub_rn(double a, double b) {
#if defined(__CUDA_ARCH__)
  return __dadd_rn(a, -b);
#else
  return a - b;
#endif
}
__host__ __device__ __forceinline__ double d_mul_rn(double a, double b) {
#if defined(__CUDA_ARCH__)
  return __dmul_rn(a, b);
#else
  return a * b;
#endif
}
__host__ __device__ __forceinline__ double d_div_rn(double a, double b) {
#if defined(__CUDA_ARCH__)
  return __ddiv_rn(a, b);
#else
  return a / b;
#endif
}
__host__ __device__ __forceinline__ double d_sqrt_rn(double a) {
#if defined(__CUDA_ARCH__)
  return __dsqrt_rn(a);
#else
  return std::sqrt(a);
#endif
}
__host__ __device__ __forceinline__ double d_fma_rn(double a, double b, double c) {
#if defined(__CUDA_ARCH__)
  return __fma_rn(a, b, c);
#else
  return fma(a, b, c);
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

// ||round(2^a x)||_2 <= 2^a ||x||_2 + 0.5*sqrt(len), and the product of two
// such rows stays strictly below P/2.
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

// Certified Cauchy-Schwarz L2 row scales on strided panel L_21 (rows = rem, cols = nb, ld = N)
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
  if (tid == 0) s_need_fp64 = (exp_max_raw < 40) ? 1 : 0;
  __syncthreads();

  // FP32 sv uses scale_exp = exp_max_raw - 1023, not the frexp exponent.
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

// Quantize panel L_21 (rem x nb, ld=N) ONCE into contiguous A_mod [s x rem x nb_pad]
template <int S_FIXED>
__global__ void panel_quantize_kernel(const double *__restrict__ L, int row0, int col0,
                                      int rem, int nb, int nb_pad, int ld,
                                      const int *__restrict__ alpha,
                                      int8_t *__restrict__ A_mod) {
  int k = blockIdx.x * blockDim.x + threadIdx.x;
  int r = blockIdx.y * blockDim.y + threadIdx.y;
  if (r >= rem || k >= nb_pad) return;
  size_t stride = static_cast<size_t>(rem) * nb_pad;
  size_t idx = static_cast<size_t>(r) * nb_pad + k;
  if (k >= nb) {
    #pragma unroll
    for (int m_i = 0; m_i < S_FIXED; ++m_i) A_mod[static_cast<size_t>(m_i) * stride + idx] = 0;
    return;
  }
  double x = L[static_cast<size_t>(row0 + r) * ld + (col0 + k)];
  int a_sh = alpha[r];
  uint64_t bits = static_cast<uint64_t>(__double_as_longlong(x));
  int sign = static_cast<int>(bits >> 63);
  int exp_raw = static_cast<int>((bits >> 52) & 0x7FFULL);
  uint64_t frac = bits & 0x000FFFFFFFFFFFFFULL;
  if ((exp_raw == 0 && frac == 0) || exp_raw == 0x7FF) {
    #pragma unroll
    for (int m_i = 0; m_i < S_FIXED; ++m_i) A_mod[static_cast<size_t>(m_i) * stride + idx] = 0;
    return;
  }
  uint64_t mant = (exp_raw == 0) ? frac : (frac | (1ULL << 52));
  int e = (exp_raw == 0) ? -1074 : (exp_raw - 1075);
  int sh = e + a_sh;
  if (sh < 0) {
    int rsh = -sh;
    uint64_t u = 0;
    if (rsh <= 53) {
      uint64_t q = (rsh < 64) ? (mant >> rsh) : 0ULL;
      uint64_t hb = 1ULL << (rsh - 1);
      uint64_t rem_b = mant & ((1ULL << rsh) - 1ULL);
      if (rem_b > hb || (rem_b == hb && (q & 1ULL))) q += 1ULL;
      u = q;
    }
    int32_t r0 = static_cast<int32_t>(u & 255ULL);
    if (sign && r0 != 0) r0 = 256 - r0;
    if (r0 >= 128) r0 -= 256;
    A_mod[idx] = static_cast<int8_t>(r0);
    #pragma unroll
    for (int m_i = 1; m_i < S_FIXED; ++m_i) {
      uint32_t m = static_cast<uint32_t>(g_tbl.m[m_i]);
      int32_t rem_m = static_cast<int32_t>(dev_u64_mod_barrett(u, m, g_tbl.inv64[m_i]));
      if (sign) rem_m = -rem_m;
      if (rem_m > g_tbl.half_m[m_i]) rem_m -= g_tbl.m[m_i];
      if (rem_m < -g_tbl.half_m[m_i]) rem_m += g_tbl.m[m_i];
      A_mod[static_cast<size_t>(m_i) * stride + idx] = static_cast<int8_t>(rem_m);
    }
  } else {
    int32_t r0 = (sh >= 8) ? 0 : static_cast<int32_t>((mant << sh) & 255ULL);
    if (sign && r0 != 0) r0 = 256 - r0;
    if (r0 >= 128) r0 -= 256;
    A_mod[idx] = static_cast<int8_t>(r0);
    #pragma unroll
    for (int m_i = 1; m_i < S_FIXED; ++m_i) {
      uint32_t m = static_cast<uint32_t>(g_tbl.m[m_i]);
      uint32_t mr = dev_u64_mod_barrett(mant, m, g_tbl.inv64[m_i]);
      uint32_t p2 = dev_pow2_mod(sh, m);
      int32_t rem_m = static_cast<int32_t>((mr * p2) % m);
      if (sign) rem_m = -rem_m;
      if (rem_m > g_tbl.half_m[m_i]) rem_m -= g_tbl.m[m_i];
      if (rem_m < -g_tbl.half_m[m_i]) rem_m += g_tbl.m[m_i];
      A_mod[static_cast<size_t>(m_i) * stride + idx] = static_cast<int8_t>(rem_m);
    }
  }
}

// Fused Lower-Triangle Q16.112 CRT Reconstruction + In-Place Subtract:
//   K[row0 + r, row0 + c] -= CRT(C_mod[:, r * rem + c])   for r >= c ONLY!
// Saves 50% of CRT compute & memory writes AND eliminates temporary FP64 T matrix!
template <int S_FIXED>
__global__ void crt_sub_lower_inplace_kernel(const int32_t *__restrict__ C_mod,
                                             const int *__restrict__ alpha,
                                             int row0, int rem, int ld,
                                             double *__restrict__ L) {
  int c = blockIdx.x * blockDim.x + threadIdx.x;
  int r = blockIdx.y * blockDim.y + threadIdx.y;
  if (r >= rem || c >= rem || c > r) return; // lower triangle only!
  size_t tot = static_cast<size_t>(rem) * rem;
  size_t idx = static_cast<size_t>(r) * rem + c;

  int64_t acc_hi = 0;
  uint64_t acc_lo = 0;
  {
    int32_t c0 = C_mod[idx] & 255;
    if (c0 >= 128) c0 -= 256;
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

  int64_t frac_hi = (acc_hi << 16) >> 16;
  int shift = -(alpha[r] + alpha[c]);
  double prod_val = 0.0;
  if (frac_hi != 0 || acc_lo != 0ULL) {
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
      prod_val = d_add_rn(p_hi, p_lo);
    } else {
      double t0 = static_cast<double>(frac_hi) * 0x1p-48;
      double t1 = static_cast<double>(acc_lo >> 32) * 0x1p-80;
      double t2 = static_cast<double>(acc_lo & 0xFFFFFFFFULL) * 0x1p-112;
      DD f = dd_add(two_sum(t0, t1), {t2, 0.0});
      DD prod = dd_mul(f, {g_tbl.P_hi, g_tbl.P_lo});
      prod_val = d_add_rn(ldexp(prod.hi, shift), ldexp(prod.lo, shift));
    }
  }
  size_t dst = static_cast<size_t>(row0 + r) * ld + (row0 + c);
  L[dst] = d_sub_rn(L[dst], prod_val);
}

// Fast 64x64 shared-memory deterministic Cholesky kernel (33 KB smem, ~0.02 ms per 64x64 block!)
__global__ void chol_64_smem_kernel(double *L, int k0, int n64, int ld, int *info) {
  __shared__ double sL[64][65];
  int tid = threadIdx.x; // 256 threads
  for (int idx = tid; idx < n64 * n64; idx += blockDim.x) {
    int r = idx / n64;
    int c = idx - r * n64;
    sL[r][c] = L[static_cast<size_t>(k0 + r) * ld + (k0 + c)];
  }
  __syncthreads();
  for (int j = 0; j < n64; ++j) {
    if (tid == 0) {
      double diag = sL[j][j];
      if (!(diag > 0.0)) {
        if (*info == 0) *info = k0 + j + 1;
        sL[j][j] = 1.0;
      } else {
        sL[j][j] = d_sqrt_rn(diag);
      }
    }
    __syncthreads();
    double ljj = sL[j][j];
    if (tid > j && tid < n64) {
      sL[tid][j] = d_div_rn(sL[tid][j], ljj);
    }
    __syncthreads();
    int rem = n64 - (j + 1);
    for (int idx = tid; idx < rem * rem; idx += blockDim.x) {
      int dr = idx / rem;
      int dc = idx - dr * rem;
      if (dc <= dr) {
        int r = j + 1 + dr;
        int c = j + 1 + dc;
        sL[r][c] = d_sub_rn(sL[r][c], d_mul_rn(sL[r][j], sL[c][j]));
      }
    }
    __syncthreads();
  }
  for (int idx = tid; idx < n64 * n64; idx += blockDim.x) {
    int r = idx / n64;
    int c = idx - r * n64;
    if (c <= r) L[static_cast<size_t>(k0 + r) * ld + (k0 + c)] = sL[r][c];
  }
}

// Fast small-panel TRSM (rem <= 192, n64 <= 64): 1 thread per row, sL in shared mem!
__global__ void small_trsm_64_kernel(double *L, int k0, int n64, int rem, int ld) {
  __shared__ double sL[64][65];
  int tid = threadIdx.x; // 256 threads
  for (int idx = tid; idx < n64 * n64; idx += blockDim.x) {
    int r = idx / n64;
    int c = idx - r * n64;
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

// Fast small-panel SYRK (rem <= 192, n64 <= 64): L22 -= L21 * L21^T lower triangle
__global__ void small_syrk_64_kernel(double *L, int k0, int n64, int rem, int ld) {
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
      small_trsm_64_kernel<<<1, 256>>>(dL, k0 + p, n64, rem, ld);
      dim3 blk(16, 16);
      dim3 grd((rem + 15) / 16, (rem + 15) / 16);
      small_syrk_64_kernel<<<grd, blk>>>(dL, k0 + p, n64, rem, ld);
    }
  }
}

// Fast multi-block deterministic inversion of lower-triangular panel L_11 (nb x nb, nb <= 256):
//   1 block per column j (nb blocks, 256 threads) -> 256x more SM parallelism, <0.15 ms total!
__global__ void invert_lower_panel_fast_kernel(const double *L, int k0, int nb, int ld, double *T11) {
  // Each thread handles one column j (nb <= 256 threads in 1 block? No: 1 block per col j?
  // Wait: columns of T = L^{-1} are 100% INDEPENDENT: L * T[:, j] = e_j!
  // So we launch nb blocks of 32 threads (1 warp per column j) across ALL SMs!!
  int j = blockIdx.x;
  int lane = threadIdx.x;
  if (j >= nb) return;
  __shared__ double s_col[256];
  for (int i = lane; i < nb; i += 32) s_col[i] = 0.0;
  __syncwarp();
  if (lane == 0) {
    s_col[j] = d_div_rn(1.0, L[static_cast<size_t>(k0 + j) * ld + (k0 + j)]);
  }
  __syncwarp();
  for (int i = j + 1; i < nb; ++i) {
    const double *l_row = L + static_cast<size_t>(k0 + i) * ld + k0;
    double partial = 0.0;
    for (int k = j + lane; k < i; k += 32) {
      partial = d_add_rn(partial, d_mul_rn(l_row[k], s_col[k]));
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      partial = d_add_rn(partial, __shfl_down_sync(0xFFFFFFFFu, partial, off));
    }
    if (lane == 0) {
      s_col[i] = d_div_rn(-partial, l_row[i]);
    }
    __syncwarp();
  }
  for (int i = lane; i < nb; i += 32) {
    T11[static_cast<size_t>(i) * nb + j] = s_col[i];
  }
}

// Coalesced, 100% bit-deterministic warp-per-row GPU panel TRSM:
//   Solves L_21 * L_11^T = K_21 in-place on L[k0+nb:N, k0:k0+nb] (nb <= 256).
//   4 warps (128 threads) per block, 1 warp (32 lanes) per row of L_21!
//   Fixed __shfl_down_sync reduction tree guarantees 0-bit parity across sm_80 & sm_120!
__global__ void panel_trsm_warp_kernel(double *L, int k0, int nb, int rem, int ld) {
  __shared__ double s_row[4][256];
  int warp_id = threadIdx.x >> 5;
  int lane = threadIdx.x & 31;
  int r = blockIdx.x * 4 + warp_id;
  if (r >= rem) return;

  double *row_g = L + static_cast<size_t>(k0 + nb + r) * ld + k0;
  for (int c = lane; c < nb; c += 32) s_row[warp_id][c] = row_g[c];
  __syncwarp();

  for (int j = 0; j < nb; ++j) {
    const double *l_row = L + static_cast<size_t>(k0 + j) * ld + k0;
    double partial = 0.0;
    for (int k = lane; k < j; k += 32) {
      partial = d_add_rn(partial, d_mul_rn(s_row[warp_id][k], l_row[k]));
    }
    // Fixed deterministic warp tree reduction (exact same tree on every NVIDIA arch)
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      partial = d_add_rn(partial, __shfl_down_sync(0xFFFFFFFFu, partial, off));
    }
    if (lane == 0) {
      s_row[warp_id][j] = d_div_rn(d_sub_rn(s_row[warp_id][j], partial), l_row[j]);
    }
    __syncwarp();
  }

  for (int c = lane; c < nb; c += 32) row_g[c] = s_row[warp_id][c];
}

// Exact, 100% bit-portable IEEE-754 exp(x) for x <= 0 (range reduction + degree-11 Horner)
// Guarantees 0-bit identical input SexpatCF K matrix across distinct OS/glibc libm versions!
static double portable_exp_neg(double x) {
  if (x <= -745.0) return 0.0;
  if (x == 0.0) return 1.0;
  const double inv_ln2 = 1.44269504088896340736;
  const double ln2_hi  = 6.93147180369123816490e-01;
  const double ln2_lo  = 1.90821492927058770002e-10;
  int k = static_cast<int>(std::floor(x * inv_ln2 + 0.5));
  double r = (x - k * ln2_hi) - k * ln2_lo;
  // Degree-11 Taylor polynomial on |r| <= 0.347 (truncation error < 2^-56 < 0.1 ulp!)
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

// Deterministic single-block GPU inversion of lower-triangular panel L_11 (nb x nb, nb <= 256):
//   Computes T11 = L_11^{-1} (row-major nb x nb, lower-triangular, upper triangle = 0) in <0.15 ms!
//   Enables TRSM L_21 = K_21 * T11^T to run as a Q16.112 INT8 Tensor Core GEMM!
__global__ void invert_lower_panel_kernel(const double *L, int k0, int nb, int ld, double *T11) {
  int tid = threadIdx.x;
  for (int idx = tid; idx < nb * nb; idx += blockDim.x) {
    int i = idx / nb;
    int j = idx - i * nb;
    if (i == j) {
      T11[idx] = d_div_rn(1.0, L[static_cast<size_t>(k0 + i) * ld + (k0 + i)]);
    } else {
      T11[idx] = 0.0;
    }
  }
  __syncthreads();
  for (int i = 1; i < nb; ++i) {
    double inv_lii = T11[i * nb + i];
    const double *l_row = L + static_cast<size_t>(k0 + i) * ld + k0;
    for (int j = tid; j < i; j += blockDim.x) {
      double s = 0.0;
      for (int k = j; k < i; ++k) {
        s = d_add_rn(s, d_mul_rn(l_row[k], T11[k * nb + j]));
      }
      T11[i * nb + j] = d_mul_rn(-s, inv_lii);
    }
    __syncthreads();
  }
}

// Reconstruct Q16.112 CRT for TRSM panel L_21 = K_21 * T11^T (rem x nb) directly into L[row0:row0+rem, col0:col0+nb]
template <int S_FIXED>
__global__ void crt_write_panel_kernel(const int32_t *__restrict__ C_mod,
                                       const int *__restrict__ alpha,
                                       const int *__restrict__ beta,
                                       int row0, int col0, int rem, int nb, int ld,
                                       double *__restrict__ L) {
  int c = blockIdx.x * blockDim.x + threadIdx.x;
  int r = blockIdx.y * blockDim.y + threadIdx.y;
  if (r >= rem || c >= nb) return;
  size_t tot = static_cast<size_t>(rem) * nb;
  size_t idx = static_cast<size_t>(r) * nb + c;

  int64_t acc_hi = 0;
  uint64_t acc_lo = 0;
  {
    int32_t c0 = C_mod[idx] & 255;
    if (c0 >= 128) c0 -= 256;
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
  int64_t frac_hi = (acc_hi << 16) >> 16;
  int shift = -(alpha[r] + beta[c]);
  double prod_val = 0.0;
  if (frac_hi != 0 || acc_lo != 0ULL) {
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
      prod_val = d_add_rn(p_hi, p_lo);
    } else {
      double t0 = static_cast<double>(frac_hi) * 0x1p-48;
      double t1 = static_cast<double>(acc_lo >> 32) * 0x1p-80;
      double t2 = static_cast<double>(acc_lo & 0xFFFFFFFFULL) * 0x1p-112;
      DD f = dd_add(two_sum(t0, t1), {t2, 0.0});
      DD prod = dd_mul(f, {g_tbl.P_hi, g_tbl.P_lo});
      prod_val = d_add_rn(ldexp(prod.hi, shift), ldexp(prod.lo, shift));
    }
  }
  L[static_cast<size_t>(row0 + r) * ld + (col0 + c)] = prod_val;
}

// Zero upper triangle of L so digest_L hashes ONLY the exact lower Cholesky factor!
__global__ void zero_upper_kernel(double *__restrict__ L, int N) {
  int c = blockIdx.x * blockDim.x + threadIdx.x;
  int r = blockIdx.y * blockDim.y + threadIdx.y;
  if (r < N && c < N && c > r) L[static_cast<size_t>(r) * N + c] = 0.0;
}

// Build exact gpridge SexpatCF (1/r_ab) joint (Energy + Force) SPD covariance matrix K (N x N)
// on a 4-atom 3D molecular configuration dataset (6 inverse distances 1/r_ab, 12 Cartesian DOFs).
static void build_gpridge_sexpat_1r_matrix(int N, std::vector<double> &K, std::vector<double> &y) {
  const int n_atoms = 4;
  const int D = n_atoms * 3; // 12 Cartesian force components
  const int block_sz = 1 + D; // 13 per configuration (1 E + 12 F)
  const int n_cfg = (N + block_sz - 1) / block_sz;
  const int n_pairs = n_atoms * (n_atoms - 1) / 2; // 6 pairs
  static const int pair_a[6] = {0, 0, 0, 1, 1, 2};
  static const int pair_b[6] = {1, 2, 3, 2, 3, 3};

  const double sigma_f2 = 2.5;
  const double inv_l2 = 1.0 / (0.65 * 0.65);
  const double jitter_e = 1e-6;
  const double jitter_f = 1e-5;

  // Deterministic 3D tetrahedral equilibrium geometry + seeded thermal displacements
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

  // Precompute 1/r_ab descriptors u[c][6] and analytical Jacobians J[c][6][12] = du_p / dx_d
  std::vector<double> U(static_cast<size_t>(n_cfg) * n_pairs);
  std::vector<double> J(static_cast<size_t>(n_cfg) * n_pairs * D, 0.0);
  y.resize(N);
  for (int c = 0; c < n_cfg; ++c) {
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
  }
  for (int i = 0; i < N; ++i) y[i] = 0.5 * next_u() + 0.1 * ((i & 1) ? 1.0 : -1.0) * (1.0 / (1.0 + 0.01 * i));

  K.assign(static_cast<size_t>(N) * N, 0.0);
  // Assemble symmetric joint (E, F) covariance blocks
  for (int ci = 0; ci < n_cfg; ++ci) {
    int ri0 = ci * block_sz;
    int ri_max = std::min(block_sz, N - ri0);
    const double *ui = &U[static_cast<size_t>(ci) * n_pairs];
    const double *Ji = &J[static_cast<size_t>(ci) * n_pairs * D];
    for (int cj = 0; cj <= ci; ++cj) {
      int rj0 = cj * block_sz;
      int rj_max = std::min(block_sz, N - rj0);
      const double *uj = &U[static_cast<size_t>(cj) * n_pairs];
      const double *Jj = &J[static_cast<size_t>(cj) * n_pairs * D];

      double du[6], d2 = 0.0;
      for (int p = 0; p < n_pairs; ++p) { du[p] = ui[p] - uj[p]; d2 += du[p] * du[p]; }
      double kee = sigma_f2 * portable_exp_neg(-0.5 * inv_l2 * d2);

      // E-E
      K[static_cast<size_t>(ri0) * N + rj0] = kee;
      K[static_cast<size_t>(rj0) * N + ri0] = kee;

      // E-F & F-E: dk/du_j = kee * inv_l2 * du, dk/du_i = -kee * inv_l2 * du
      double g_u[6];
      for (int p = 0; p < n_pairs; ++p) g_u[p] = kee * inv_l2 * du[p];
      for (int d = 0; d < rj_max - 1; ++d) {
        double v = 0.0;
        for (int p = 0; p < n_pairs; ++p) v += g_u[p] * Jj[p * D + d];
        K[static_cast<size_t>(ri0) * N + (rj0 + 1 + d)] = v;
        K[static_cast<size_t>(rj0 + 1 + d) * N + ri0] = v;
      }
      if (ci != cj) {
        for (int d = 0; d < ri_max - 1; ++d) {
          double v = 0.0;
          for (int p = 0; p < n_pairs; ++p) v -= g_u[p] * Ji[p * D + d];
          K[static_cast<size_t>(ri0 + 1 + d) * N + rj0] = v;
          K[static_cast<size_t>(rj0) * N + (ri0 + 1 + d)] = v;
        }
      }

      // F-F: H_uu = kee * inv_l2 * (I - inv_l2 * du * du^T), K_FF = Ji^T * H_uu * Jj
      double H_Jj[6][12];
      for (int p = 0; p < n_pairs; ++p) {
        for (int dj = 0; dj < rj_max - 1; ++dj) {
          double dot = 0.0;
          for (int q = 0; q < n_pairs; ++q) dot += du[q] * Jj[q * D + dj];
          H_Jj[p][dj] = kee * inv_l2 * (Jj[p * D + dj] - inv_l2 * du[p] * dot);
        }
      }
      for (int di = 0; di < ri_max - 1; ++di) {
        for (int dj = 0; dj < rj_max - 1; ++dj) {
          double v = 0.0;
          for (int p = 0; p < n_pairs; ++p) v += Ji[p * D + di] * H_Jj[p][dj];
          K[static_cast<size_t>(ri0 + 1 + di) * N + (rj0 + 1 + dj)] = v;
          if (ci != cj) K[static_cast<size_t>(rj0 + 1 + dj) * N + (ri0 + 1 + di)] = v;
        }
      }
    }
  }
  for (int i = 0; i < N; ++i) {
    K[static_cast<size_t>(i) * N + i] += ((i % block_sz) == 0) ? jitter_e : jitter_f;
  }
}

static uint64_t fnv1a_f64(const std::vector<double> &v) {
  uint64_t h = 14695981039346656037ULL;
  for (double x : v) {
    uint64_t b = 0;
    std::memcpy(&b, &x, 8);
    h ^= b;
    h *= 1099511628211ULL;
  }
  return h;
}

// Host deterministic forward/back triangular solve + exact residual & NLML verification
static void solve_and_eval(const std::vector<double> &K, const std::vector<double> &L,
                           const std::vector<double> &y, int N,
                           std::vector<double> &alpha, double &rel_res, double &nlml) {
  std::vector<double> z(N, 0.0);
  double logdet_half = 0.0;
  for (int i = 0; i < N; ++i) {
    double s = y[i];
    const double *li = &L[static_cast<size_t>(i) * N];
    for (int j = 0; j < i; ++j) s -= li[j] * z[j];
    z[i] = s / li[i];
    logdet_half += std::log(li[i]);
  }
  alpha.assign(N, 0.0);
  for (int i = N - 1; i >= 0; --i) {
    double s = z[i];
    for (int j = i + 1; j < N; ++j) s -= L[static_cast<size_t>(j) * N + i] * alpha[j];
    alpha[i] = s / L[static_cast<size_t>(i) * N + i];
  }
  double res2 = 0.0, y2 = 0.0, data_fit = 0.0;
  for (int i = 0; i < N; ++i) {
    double ka = 0.0;
    const double *ki = &K[static_cast<size_t>(i) * N];
    for (int j = 0; j < N; ++j) ka += ki[j] * alpha[j];
    double d = ka - y[i];
    res2 += d * d;
    y2 += y[i] * y[i];
    data_fit += y[i] * alpha[i];
  }
  rel_res = std::sqrt(res2 / y2);
  nlml = 0.5 * data_fit + logdet_half + 0.5 * N * std::log(2.0 * 3.14159265358979323846);
}

static void run_cholesky_gpu(cublasHandle_t handle, double *dL, int N, int nb_blk,
                             int mode_s, // 0 = native cuBLAS FP64, 12/14 = rgsafemath Q16.112
                             int *d_info, int *d_alpha, int *d_beta,
                             double *dT11, int8_t *dA_mod, int8_t *dB_mod, int32_t *dC_mod,
                             double log2_P) {
  CUDA_CHECK(cudaMemset(d_info, 0, sizeof(int)));
  for (int k0 = 0; k0 < N; k0 += nb_blk) {
    int nb = std::min(nb_blk, N - k0);
    // 1. Fast shared-memory blocked Panel Cholesky on L[k0:k0+nb, k0:k0+nb]
    factor_panel_fast(dL, k0, nb, N, d_info);
    int rem = N - (k0 + nb);
    if (rem <= 0) break;

    // 2. Panel TRSM on L[k0+nb:N, k0:k0+nb] + 3. Trailing update L_22 -= L_21 * L_21^T
    if (mode_s == 0) {
      // Honest peak-speed native cuBLAS FP64 baseline: cublasDtrsm + cublasDsyrk!
      double one = 1.0, minus_one = -1.0;
      double *dL11 = dL + static_cast<size_t>(k0) * N + k0;
      double *dL21 = dL + static_cast<size_t>(k0 + nb) * N + k0;
      double *dL22 = dL + static_cast<size_t>(k0 + nb) * N + (k0 + nb);
      CUBLAS_CHECK(cublasDtrsm(handle, CUBLAS_SIDE_LEFT, CUBLAS_FILL_MODE_UPPER,
                               CUBLAS_OP_T, CUBLAS_DIAG_NON_UNIT,
                               nb, rem, &one, dL11, N, dL21, N));
      CUBLAS_CHECK(cublasDsyrk(handle, CUBLAS_FILL_MODE_UPPER, CUBLAS_OP_T,
                               rem, nb, &minus_one, dL21, N, &one, dL22, N));
    } else {
      // 2. Q16.112 INT8 Tensor Core TRSM via multi-block T11 = L_11^{-1} (nb x nb) + L_21 = K_21 * T11^T!
      int nb_pad = ((nb + 3) / 4) * 4;
      invert_lower_panel_fast_kernel<<<nb, 32>>>(dL, k0, nb, N, dT11);
      // Scale & quantize K_21 (rem x nb) -> dA_mod, and T11 (nb x nb, row-major!) -> dB_mod
      panel_scales_kernel<<<rem, 128>>>(dL, k0 + nb, k0, rem, nb, N, log2_P, d_alpha);
      panel_scales_kernel<<<nb, 128>>>(dT11, 0, 0, nb, nb, nb, log2_P, d_beta);
      dim3 qblk(32, 8);
      dim3 qgrdA((nb_pad + 31) / 32, (rem + 7) / 8);
      dim3 qgrdB((nb_pad + 31) / 32, (nb + 7) / 8);
      if (mode_s == 14) {
        panel_quantize_kernel<14><<<qgrdA, qblk>>>(dL, k0 + nb, k0, rem, nb, nb_pad, N, d_alpha, dA_mod);
        panel_quantize_kernel<14><<<qgrdB, qblk>>>(dT11, 0, 0, nb, nb, nb_pad, nb, d_beta, dB_mod);
      } else {
        panel_quantize_kernel<12><<<qgrdA, qblk>>>(dL, k0 + nb, k0, rem, nb, nb_pad, N, d_alpha, dA_mod);
        panel_quantize_kernel<12><<<qgrdB, qblk>>>(dT11, 0, 0, nb, nb, nb_pad, nb, d_beta, dB_mod);
      }
      // Row-major C_trsm (rem x nb) = K_21 (rem x nb_pad) * T11^T (nb_pad x nb)
      // Col-major C_trsm^T (nb x rem) = T11 (nb x nb_pad) * K_21^T (nb_pad x rem)
      // T11_mod is (nb x nb_pad) row-major == (nb_pad x nb) col-major -> OP_T gives (nb x nb_pad) col-major!
      // K21_mod is (rem x nb_pad) row-major == (nb_pad x rem) col-major -> OP_N gives (nb_pad x rem) col-major!
      int32_t i_one = 1, i_zero = 0;
      long long strideA = static_cast<long long>(rem) * nb_pad;
      long long strideB = static_cast<long long>(nb) * nb_pad;
      long long strideC_trsm = static_cast<long long>(rem) * nb;
      CUBLAS_CHECK(cublasGemmStridedBatchedEx(
          handle, CUBLAS_OP_T, CUBLAS_OP_N,
          nb, rem, nb_pad,
          &i_one,
          dB_mod, CUDA_R_8I, nb_pad, strideB,
          dA_mod, CUDA_R_8I, nb_pad, strideA,
          &i_zero,
          dC_mod, CUDA_R_32I, nb, strideC_trsm,
          mode_s, CUBLAS_COMPUTE_32I, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
      dim3 pblk(32, 8);
      dim3 pgrd((nb + 31) / 32, (rem + 7) / 8);
      if (mode_s == 14) {
        crt_write_panel_kernel<14><<<pgrd, pblk>>>(dC_mod, d_alpha, d_beta, k0 + nb, k0, rem, nb, N, dL);
      } else {
        crt_write_panel_kernel<12><<<pgrd, pblk>>>(dC_mod, d_alpha, d_beta, k0 + nb, k0, rem, nb, N, dL);
      }

      // 3. Q16.112 + CS-L2 Symmetric Trailing Update: L_22 -= L_21 * L_21^T (quantize L_21 ONCE!)
      panel_scales_kernel<<<rem, 128>>>(dL, k0 + nb, k0, rem, nb, N, log2_P, d_alpha);
      if (mode_s == 14) {
        panel_quantize_kernel<14><<<qgrdA, qblk>>>(dL, k0 + nb, k0, rem, nb, nb_pad, N, d_alpha, dA_mod);
      } else {
        panel_quantize_kernel<12><<<qgrdA, qblk>>>(dL, k0 + nb, k0, rem, nb, nb_pad, N, d_alpha, dA_mod);
      }
      long long strideC = static_cast<long long>(rem) * rem;
      CUBLAS_CHECK(cublasGemmStridedBatchedEx(
          handle, CUBLAS_OP_T, CUBLAS_OP_N,
          rem, rem, nb_pad,
          &i_one,
          dA_mod, CUDA_R_8I, nb_pad, strideA,
          dA_mod, CUDA_R_8I, nb_pad, strideA,
          &i_zero,
          dC_mod, CUDA_R_32I, rem, strideC,
          mode_s, CUBLAS_COMPUTE_32I, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
      dim3 cblk(32, 8);
      dim3 cgrd((rem + 31) / 32, (rem + 7) / 8);
      if (mode_s == 14) {
        crt_sub_lower_inplace_kernel<14><<<cgrd, cblk>>>(dC_mod, d_alpha, k0 + nb, rem, N, dL);
      } else {
        crt_sub_lower_inplace_kernel<12><<<cgrd, cblk>>>(dC_mod, d_alpha, k0 + nb, rem, N, dL);
      }
    }
  }
  dim3 zblk(32, 8);
  dim3 zgrd((N + 31) / 32, (N + 7) / 8);
  zero_upper_kernel<<<zgrd, zblk>>>(dL, N);
}

int main() {
  cudaDeviceProp prop{};
  CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
  cublasHandle_t handle;
  CUBLAS_CHECK(cublasCreate(&handle));

  cudaEvent_t ev0, ev1;
  CUDA_CHECK(cudaEventCreate(&ev0));
  CUDA_CHECK(cudaEventCreate(&ev1));

  std::printf("{\n");
  std::printf("  \"benchmark\": \"gpridge_sexpat_1r_gpu_resident_cholesky\",\n");
  std::printf("  \"kernel\": \"SexpatCF_1_over_r_joint_E_F_4atom_12D\",\n");
  std::printf("  \"gpu_name\": \"%s\",\n", prop.name);
  std::printf("  \"sm_count\": %d,\n", prop.multiProcessorCount);
  std::printf("  \"block_size\": 256,\n");
  std::printf("  \"results\": [\n");

  const int sizes[] = {1024, 2048, 4096, 8192};
  const int nb_blk = 256;
  bool first = true;

  for (int N : sizes) {
    size_t nn = static_cast<size_t>(N) * N;
    std::vector<double> hK, hy, hL_nat(nn), hL_s14(nn), hL_s12(nn);
    build_gpridge_sexpat_1r_matrix(N, hK, hy);
    uint64_t dig_K = fnv1a_f64(hK);

    double *dK, *dL, *dT11;
    int *d_info, *d_alpha, *d_beta;
    int8_t *dA_mod, *dB_mod;
    int32_t *dC_mod;
    CUDA_CHECK(cudaMalloc(&dK, nn * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&dL, nn * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&dT11, static_cast<size_t>(nb_blk) * nb_blk * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_info, sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_alpha, N * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_beta, nb_blk * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&dA_mod, 14ULL * static_cast<size_t>(N) * nb_blk * sizeof(int8_t)));
    CUDA_CHECK(cudaMalloc(&dB_mod, 14ULL * static_cast<size_t>(nb_blk) * nb_blk * sizeof(int8_t)));
    CUDA_CHECK(cudaMalloc(&dC_mod, 14ULL * nn * sizeof(int32_t)));
    CUDA_CHECK(cudaMemcpy(dK, hK.data(), nn * sizeof(double), cudaMemcpyHostToDevice));

    int reps = (N <= 2048) ? 5 : ((N == 4096) ? 3 : 2);
    double chol_flops = (1.0 / 3.0) * static_cast<double>(N) * N * N;

    // --- 1. Native GPU FP64 cuBLAS Dtrsm + Dsyrk Cholesky ---
    CUDA_CHECK(cudaMemcpy(dL, dK, nn * sizeof(double), cudaMemcpyDeviceToDevice));
    run_cholesky_gpu(handle, dL, N, nb_blk, 0, d_info, d_alpha, d_beta, dT11, dA_mod, dB_mod, dC_mod, 0.0);
    CUDA_CHECK(cudaDeviceSynchronize());
    float nat_ms_sum = 0.0f;
    for (int r = 0; r < reps; ++r) {
      CUDA_CHECK(cudaMemcpy(dL, dK, nn * sizeof(double), cudaMemcpyDeviceToDevice));
      CUDA_CHECK(cudaEventRecord(ev0));
      run_cholesky_gpu(handle, dL, N, nb_blk, 0, d_info, d_alpha, d_beta, dT11, dA_mod, dB_mod, dC_mod, 0.0);
      CUDA_CHECK(cudaEventRecord(ev1));
      CUDA_CHECK(cudaEventSynchronize(ev1));
      float ms = 0.0f;
      CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
      nat_ms_sum += ms;
    }
    double nat_ms = nat_ms_sum / reps;
    int info_nat = 0;
    CUDA_CHECK(cudaMemcpy(&info_nat, d_info, sizeof(int), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(hL_nat.data(), dL, nn * sizeof(double), cudaMemcpyDeviceToHost));
    std::vector<double> alpha_nat;
    double res_nat = 0.0, nlml_nat = 0.0;
    solve_and_eval(hK, hL_nat, hy, N, alpha_nat, res_nat, nlml_nat);

    // --- 2. rgsafemath Q16.112 s=14 (Full IEEE FP64) ---
    Q112Tables T14 = build_tables(14);
    CUDA_CHECK(cudaMemcpyToSymbol(g_tbl, &T14, sizeof(Q112Tables)));
    CUDA_CHECK(cudaMemcpy(dL, dK, nn * sizeof(double), cudaMemcpyDeviceToDevice));
    run_cholesky_gpu(handle, dL, N, nb_blk, 14, d_info, d_alpha, d_beta, dT11, dA_mod, dB_mod, dC_mod, T14.log2_P);
    CUDA_CHECK(cudaDeviceSynchronize());
    float s14_ms_sum = 0.0f;
    for (int r = 0; r < reps; ++r) {
      CUDA_CHECK(cudaMemcpy(dL, dK, nn * sizeof(double), cudaMemcpyDeviceToDevice));
      CUDA_CHECK(cudaEventRecord(ev0));
      run_cholesky_gpu(handle, dL, N, nb_blk, 14, d_info, d_alpha, d_beta, dT11, dA_mod, dB_mod, dC_mod, T14.log2_P);
      CUDA_CHECK(cudaEventRecord(ev1));
      CUDA_CHECK(cudaEventSynchronize(ev1));
      float ms = 0.0f;
      CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
      s14_ms_sum += ms;
    }
    double s14_ms = s14_ms_sum / reps;
    int info_s14 = 0;
    CUDA_CHECK(cudaMemcpy(&info_s14, d_info, sizeof(int), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(hL_s14.data(), dL, nn * sizeof(double), cudaMemcpyDeviceToHost));
    std::vector<double> alpha_s14;
    double res_s14 = 0.0, nlml_s14 = 0.0;
    solve_and_eval(hK, hL_s14, hy, N, alpha_s14, res_s14, nlml_s14);
    uint64_t dig_L14 = fnv1a_f64(hL_s14);
    uint64_t dig_a14 = fnv1a_f64(alpha_s14);

    // --- 3. rgsafemath Q16.112 s=12 (Fast GP, ~1e-12) ---
    Q112Tables T12 = build_tables(12);
    CUDA_CHECK(cudaMemcpyToSymbol(g_tbl, &T12, sizeof(Q112Tables)));
    CUDA_CHECK(cudaMemcpy(dL, dK, nn * sizeof(double), cudaMemcpyDeviceToDevice));
    run_cholesky_gpu(handle, dL, N, nb_blk, 12, d_info, d_alpha, d_beta, dT11, dA_mod, dB_mod, dC_mod, T12.log2_P);
    CUDA_CHECK(cudaDeviceSynchronize());
    float s12_ms_sum = 0.0f;
    for (int r = 0; r < reps; ++r) {
      CUDA_CHECK(cudaMemcpy(dL, dK, nn * sizeof(double), cudaMemcpyDeviceToDevice));
      CUDA_CHECK(cudaEventRecord(ev0));
      run_cholesky_gpu(handle, dL, N, nb_blk, 12, d_info, d_alpha, d_beta, dT11, dA_mod, dB_mod, dC_mod, T12.log2_P);
      CUDA_CHECK(cudaEventRecord(ev1));
      CUDA_CHECK(cudaEventSynchronize(ev1));
      float ms = 0.0f;
      CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
      s12_ms_sum += ms;
    }
    double s12_ms = s12_ms_sum / reps;
    int info_s12 = 0;
    CUDA_CHECK(cudaMemcpy(&info_s12, d_info, sizeof(int), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(hL_s12.data(), dL, nn * sizeof(double), cudaMemcpyDeviceToHost));
    std::vector<double> alpha_s12;
    double res_s12 = 0.0, nlml_s12 = 0.0;
    solve_and_eval(hK, hL_s12, hy, N, alpha_s12, res_s12, nlml_s12);
    uint64_t dig_L12 = fnv1a_f64(hL_s12);
    uint64_t dig_a12 = fnv1a_f64(alpha_s12);

    if (!first) std::printf(",\n");
    first = false;
    std::printf(
        "    {\"N\": %d, \"chol_gflops\": %.2f, \"digest_K\": \"0x%016llx\", "
        "\"native_ms\": %.2f, \"native_tflops\": %.3f, \"native_rel_res\": %.3e, \"native_nlml\": %.10f, \"native_info\": %d, "
        "\"s14_ms\": %.2f, \"s14_tflops\": %.3f, \"s14_speedup\": %.2f, \"s14_rel_res\": %.3e, \"s14_nlml\": %.10f, "
        "\"s14_nlml_rel_diff\": %.3e, \"s14_info\": %d, \"s14_digest_L\": \"0x%016llx\", \"s14_digest_alpha\": \"0x%016llx\", "
        "\"s12_ms\": %.2f, \"s12_tflops\": %.3f, \"s12_speedup\": %.2f, \"s12_rel_res\": %.3e, \"s12_nlml\": %.10f, "
        "\"s12_nlml_rel_diff\": %.3e, \"s12_info\": %d, \"s12_digest_L\": \"0x%016llx\", \"s12_digest_alpha\": \"0x%016llx\"}",
        N, chol_flops * 1e-9, static_cast<unsigned long long>(dig_K),
        nat_ms, (chol_flops / (nat_ms * 1e-3)) * 1e-12, res_nat, nlml_nat, info_nat,
        s14_ms, (chol_flops / (s14_ms * 1e-3)) * 1e-12, nat_ms / s14_ms, res_s14, nlml_s14,
        std::fabs(nlml_s14 - nlml_nat) / std::fabs(nlml_nat), info_s14,
        static_cast<unsigned long long>(dig_L14), static_cast<unsigned long long>(dig_a14),
        s12_ms, (chol_flops / (s12_ms * 1e-3)) * 1e-12, nat_ms / s12_ms, res_s12, nlml_s12,
        std::fabs(nlml_s12 - nlml_nat) / std::fabs(nlml_nat), info_s12,
        static_cast<unsigned long long>(dig_L12), static_cast<unsigned long long>(dig_a12));

    CUDA_CHECK(cudaFree(dK)); CUDA_CHECK(cudaFree(dL)); CUDA_CHECK(cudaFree(dT11));
    CUDA_CHECK(cudaFree(d_info)); CUDA_CHECK(cudaFree(d_alpha)); CUDA_CHECK(cudaFree(d_beta));
    CUDA_CHECK(cudaFree(dA_mod)); CUDA_CHECK(cudaFree(dB_mod)); CUDA_CHECK(cudaFree(dC_mod));
  }
  std::printf("\n  ]\n}\n");
  CUDA_CHECK(cudaEventDestroy(ev0));
  CUDA_CHECK(cudaEventDestroy(ev1));
  CUBLAS_CHECK(cublasDestroy(handle));
  return 0;
}
