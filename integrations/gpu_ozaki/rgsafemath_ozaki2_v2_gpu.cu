// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>
//
// C = A B in binary64 or double-double from INT8 matrix products (Ozaki scheme II), for
// CUDA and HIP. Rows of A and columns of B are scaled by powers of two and rounded to
// integers. The integers are multiplied modulo s coprime numbers up to 256, and the
// Chinese remainder theorem gives the exact integer product, which is rounded once.
//
// Scales: the largest ones for which the Cauchy-Schwarz bound keeps every entry of the
//   integer product below half the product of the moduli.
// Bits: they follow from the scales and the exact integers, so no device, tile size or
//   order of the products changes them.
//
//   nvcc -O3 -std=c++17 --fmad=false -Xcompiler -ffp-contract=off -arch=native \
//       rgsafemath_ozaki2_v2_gpu.cu -o rgsafemath_ozaki2_v2_cuda -lcublas
//   hipcc -O3 -std=c++17 --offload-arch=gfx90a -ffp-contract=off -x hip \
//       rgsafemath_ozaki2_v2_gpu.cu -o rgsafemath_ozaki2_v2_hip -lhipblas
//
//   rgsafemath_ozaki2_v2_cuda                        benchmark and guards, as JSON
//   rgsafemath_ozaki2_v2_cuda --verify               exact comparison on the host
//   rgsafemath_ozaki2_v2_cuda --sustained N S ITERS  steady load, S = native or s

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <type_traits>
#include <vector>

#include "rgsafemath_ozaki2_host.hpp"

#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__) || defined(__HIP__)
#define RGSM_HIP 1
#endif

#ifdef RGSM_HIP
#include <hip/hip_runtime.h>
#include <hipblas/hipblas.h>
#define GPU_CHECK(call) do { hipError_t _e = (call); if (_e != hipSuccess) { \
  fprintf(stderr, "HIP error %d (%s) at %s:%d\n", (int)_e, hipGetErrorString(_e), __FILE__, __LINE__); exit(1); } } while (0)
#define BLAS_CHECK(call) do { hipblasStatus_t _st = (call); if (_st != HIPBLAS_STATUS_SUCCESS) { \
  fprintf(stderr, "hipBLAS error %d at %s:%d\n", (int)_st, __FILE__, __LINE__); exit(1); } } while (0)
using gpuEvent_t = hipEvent_t;
using blasHandle_t = hipblasHandle_t;
using gpuDeviceProp = hipDeviceProp_t;
#define gpuMalloc hipMalloc
#define gpuFree hipFree
#define gpuMemcpy hipMemcpy
#define gpuMemcpyToSymbol hipMemcpyToSymbol
#define gpuMemset hipMemset
#define gpuMemcpyHostToDevice hipMemcpyHostToDevice
#define gpuMemcpyDeviceToHost hipMemcpyDeviceToHost
#define gpuDeviceSynchronize hipDeviceSynchronize
#define gpuEventCreate hipEventCreate
#define gpuEventDestroy hipEventDestroy
#define gpuEventRecord hipEventRecord
#define gpuEventSynchronize hipEventSynchronize
#define gpuEventElapsedTime hipEventElapsedTime
#define gpuGetDeviceProperties hipGetDeviceProperties
#define blasCreate hipblasCreate
#define blasDestroy hipblasDestroy
#define GPU_BACKEND_NAME "HIP/ROCm"
#else
#include <cuda_runtime.h>
#include <cublas_v2.h>
#define GPU_CHECK(call) do { cudaError_t _e = (call); if (_e != cudaSuccess) { \
  fprintf(stderr, "CUDA error %d (%s) at %s:%d\n", (int)_e, cudaGetErrorString(_e), __FILE__, __LINE__); exit(1); } } while (0)
#define BLAS_CHECK(call) do { cublasStatus_t _st = (call); if (_st != CUBLAS_STATUS_SUCCESS) { \
  fprintf(stderr, "cuBLAS error %d at %s:%d\n", (int)_st, __FILE__, __LINE__); exit(1); } } while (0)
using gpuEvent_t = cudaEvent_t;
using blasHandle_t = cublasHandle_t;
using gpuDeviceProp = cudaDeviceProp;
#define gpuMalloc cudaMalloc
#define gpuFree cudaFree
#define gpuMemcpy cudaMemcpy
#define gpuMemcpyToSymbol cudaMemcpyToSymbol
#define gpuMemset cudaMemset
#define gpuMemcpyHostToDevice cudaMemcpyHostToDevice
#define gpuMemcpyDeviceToHost cudaMemcpyDeviceToHost
#define gpuDeviceSynchronize cudaDeviceSynchronize
#define gpuEventCreate cudaEventCreate
#define gpuEventDestroy cudaEventDestroy
#define gpuEventRecord cudaEventRecord
#define gpuEventSynchronize cudaEventSynchronize
#define gpuEventElapsedTime cudaEventElapsedTime
#define gpuGetDeviceProperties cudaGetDeviceProperties
#define blasCreate cublasCreate
#define blasDestroy cublasDestroy
#define GPU_BACKEND_NAME "CUDA"
#endif

// ============================================================================
// 1. Binary64 and double-double operations without contraction
// ============================================================================
__host__ __device__ __forceinline__ double d_add_rn(double a, double b) {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
  return __dadd_rn(a, b);
#else
  return a + b;
#endif
}

// The sum rounded down, and rounded up. The HIP headers declare __dadd_rd and
// __dadd_ru only under a macro that a source file cannot set in time, so this
// calls the functions behind them.
__host__ __device__ __forceinline__ double d_add_rd(double a, double b) {
#if defined(__CUDA_ARCH__)
  return __dadd_rd(a, b);
#elif defined(__HIP_DEVICE_COMPILE__)
  return __ocml_add_rtn_f64(a, b);
#else
  double s = a + b;
  double bb = s - a;
  double e = (a - (s - bb)) + (b - bb);
  return (e < 0.0) ? std::nextafter(s, -INFINITY) : s;
#endif
}

__host__ __device__ __forceinline__ double d_add_ru(double a, double b) {
#if defined(__CUDA_ARCH__)
  return __dadd_ru(a, b);
#elif defined(__HIP_DEVICE_COMPILE__)
  return __ocml_add_rtp_f64(a, b);
#else
  double s = a + b;
  double bb = s - a;
  double e = (a - (s - bb)) + (b - bb);
  return (e > 0.0) ? std::nextafter(s, INFINITY) : s;
#endif
}

__device__ __forceinline__ double dev_nextafter_up(double x) {
  if (isnan(x) || (isinf(x) && x > 0.0)) return x;
  if (x == 0.0) return __longlong_as_double(1LL);
  uint64_t b = static_cast<uint64_t>(__double_as_longlong(x));
  b = (x > 0.0) ? (b + 1ULL) : (b - 1ULL);
  return __longlong_as_double(static_cast<long long>(b));
}

__device__ __forceinline__ double dev_nextafter_down(double x) {
  return -dev_nextafter_up(-x);
}

enum RgsmRoundMode : int {
  RGSM_ROUND_RN = 0,
  RGSM_ROUND_RD = 1,
  RGSM_ROUND_RU = 2,
  RGSM_ROUND_RZ = 3,
  RGSM_ROUND_INTERVAL = 4
};

static constexpr int kScaleNonFinite = ozaki2_host::kNotFinite;

__host__ __device__ __forceinline__ double d_mul_rn(double a, double b) {
#if defined(__CUDA_ARCH__)
  return __dmul_rn(a, b);
#elif defined(__HIP_DEVICE_COMPILE__)
  return __dmul_rn(a, b);
#else
  return a * b;
#endif
}

__host__ __device__ __forceinline__ double d_fma_rn(double a, double b, double c) {
#if defined(__CUDA_ARCH__)
  return __fma_rn(a, b, c);
#elif defined(__HIP_DEVICE_COMPILE__)
  return __fma_rn(a, b, c);
#else
  return std::fma(a, b, c);
#endif
}

struct DD {
  double hi;
  double lo;
};

__host__ __device__ __forceinline__ DD two_sum(double a, double b) {
  double s = d_add_rn(a, b);
  double bb = d_add_rn(s, -a);
  double e = d_add_rn(d_add_rn(a, -d_add_rn(s, -bb)), d_add_rn(b, -bb));
  return {s, e};
}

__host__ __device__ __forceinline__ DD fast_two_sum(double a, double b) {
  double s = d_add_rn(a, b);
  double e = d_add_rn(b, -d_add_rn(s, -a));
  return {s, e};
}

__host__ __device__ __forceinline__ DD two_prod(double a, double b) {
  double p = d_mul_rn(a, b);
  double e = d_fma_rn(a, b, -p);
  return {p, e};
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

// ============================================================================
// 2. Moduli and the tables of the Chinese remainder theorem
// ============================================================================
static constexpr int kMaxModuli = 24;
static constexpr int kModuliHost[kMaxModuli] = {
    256, 243, 251, 241, 239, 233, 229, 227,
    223, 211, 199, 197, 193, 191, 181, 179,
    173, 169, 167, 163, 157, 151, 149, 139
};

// Bits of f * P, where P is the product of the first s moduli.
constexpr int product_bits(uint32_t f, int s) {
  uint32_t w[7] = {f, 0, 0, 0, 0, 0, 0};
  for (int r = 0; r < s; ++r) {
    uint64_t carry = 0;
    for (int i = 0; i < 7; ++i) {
      carry += static_cast<uint64_t>(w[i]) * static_cast<uint32_t>(kModuliHost[r]);
      w[i] = static_cast<uint32_t>(carry);
      carry >>= 32;
    }
  }
  int bits = 0;
  for (int b = 0; b < 224; ++b) {
    if ((w[b >> 5] >> (b & 31)) & 1U) bits = b + 1;
  }
  return bits;
}

// Sizes for S moduli. S = 0 serves any number of them, with the largest sizes.
template <int S>
struct CrtShape {
  static constexpr int moduli = (S > 0) ? S : kMaxModuli;
  // 32-bit words of a signed number of magnitude below 3 P / 2.
  static constexpr int words = (product_bits(3, moduli) + 31) / 32;
  // Limbs of 16 bits of a scaled entry. Its magnitude is below sqrt(P / 2),
  // which is 2^61.6 with 16 moduli and 2^90.8 with 24.
  static constexpr int limbs = (moduli <= 16) ? 4 : 6;
  // A sum V < 2^14 P has V >> quot_shift < 2^32.
  static constexpr int quot_shift = (product_bits(1, moduli) > 18) ? product_bits(1, moduli) - 18 : 0;
};

static constexpr int kMaxCrtWords = CrtShape<0>::words;

struct CrtTables {
  int s;
  double P_hi;                                // P rounded to binary64
  double log2_P;
  uint32_t m[kMaxModuli];
  uint32_t inv32[kMaxModuli];                 // floor(2^32 / m)
  uint32_t bias[kMaxModuli];                  // smallest multiple of m that is >= 2^31
  int32_t pow16[kMaxModuli][5];               // 2^(16 (j + 1)) mod m, nearest to zero
  uint32_t weight[kMaxModuli][kMaxCrtWords];  // y_r P / m_r, which is 1 mod m_r and 0 mod the others
  uint32_t neg_P[kMaxCrtWords];               // -P in two's complement
  uint32_t P[kMaxCrtWords];
  uint32_t half_P[kMaxCrtWords];              // P / 2, exact because m_0 is even
  int quot_shift;                             // CrtShape<s>::quot_shift
  int quot_post;
  uint32_t quot_inv;                          // floor(2^(32 + quot_shift + quot_post) / P)
};

static int mod_inv_i32(int a, int m) {
  int t = 0, newt = 1;
  int r = m, newr = a % m;
  if (newr < 0) newr += m;
  while (newr != 0) {
    int q = r / newr;
    int tmp = t - q * newt; t = newt; newt = tmp;
    tmp = r - q * newr; r = newr; newr = tmp;
  }
  if (t < 0) t += m;
  return t;
}

static CrtTables build_crt_tables(int s) {
  CrtTables T{};
  T.s = s;
  T.log2_P = 0.0;
  DD P_dd = {1.0, 0.0};
  uint32_t P[kMaxCrtWords] = {1};
  auto mul_small = [](uint32_t *w, uint32_t f) {
    uint64_t carry = 0;
    for (int i = 0; i < kMaxCrtWords; ++i) {
      carry += static_cast<uint64_t>(w[i]) * f;
      w[i] = static_cast<uint32_t>(carry);
      carry >>= 32;
    }
  };
  auto div_small = [](const uint32_t *w, uint32_t d, uint32_t *q) -> uint32_t {
    uint64_t rem = 0;
    for (int i = kMaxCrtWords - 1; i >= 0; --i) {
      rem = (rem << 32) | w[i];
      if (q) q[i] = static_cast<uint32_t>(rem / d);
      rem %= d;
    }
    return static_cast<uint32_t>(rem);
  };
  for (int r = 0; r < s; ++r) {
    const uint32_t m = static_cast<uint32_t>(kModuliHost[r]);
    T.m[r] = m;
    T.inv32[r] = static_cast<uint32_t>((1ULL << 32) / m);
    T.bias[r] = m * static_cast<uint32_t>(((1ULL << 31) + m - 1) / m);
    uint32_t pw = 1;
    for (int j = 0; j < 5; ++j) {
      pw = (pw << 16) % m;
      T.pow16[r][j] = static_cast<int32_t>(pw) - ((pw > m / 2) ? static_cast<int32_t>(m) : 0);
    }
    P_dd = dd_mul(P_dd, {static_cast<double>(m), 0.0});
    T.log2_P += std::log2(static_cast<double>(m));
    mul_small(P, m);
  }
  T.P_hi = P_dd.hi;

  uint64_t borrow = 0;
  for (int i = 0; i < kMaxCrtWords; ++i) {
    T.P[i] = P[i];
    T.half_P[i] = (P[i] >> 1) | ((i + 1 < kMaxCrtWords) ? (P[i + 1] << 31) : 0U);
    const uint64_t d = 0ULL - P[i] - borrow;
    T.neg_P[i] = static_cast<uint32_t>(d);
    borrow = (d >> 32) ? 1ULL : 0ULL;
  }
  // For V < 2^14 P the estimate
  //   ((V >> quot_shift) * quot_inv) >> (32 + quot_post)
  // is floor(V / P) or one less.
  const int bits = product_bits(1, s);
  T.quot_shift = std::max(bits - 18, 0);
  T.quot_post = std::min(bits - 2, 16);
  {
    uint32_t num[kMaxCrtWords + 2] = {0};  // long division of 2^k by P, bit by bit
    uint32_t rem[kMaxCrtWords + 1] = {0};
    const int k = 32 + T.quot_shift + T.quot_post;
    num[k >> 5] = 1U << (k & 31);
    uint64_t q = 0;
    for (int b = k; b >= 0; --b) {
      uint32_t in = (num[b >> 5] >> (b & 31)) & 1U;
      for (int i = 0; i <= kMaxCrtWords; ++i) {
        const uint32_t out = rem[i] >> 31;
        rem[i] = (rem[i] << 1) | in;
        in = out;
      }
      uint32_t dif[kMaxCrtWords + 1];
      uint64_t br = 0;
      for (int i = 0; i <= kMaxCrtWords; ++i) {
        const uint64_t d = static_cast<uint64_t>(rem[i]) - ((i < kMaxCrtWords) ? P[i] : 0U) - br;
        dif[i] = static_cast<uint32_t>(d);
        br = (d >> 32) ? 1ULL : 0ULL;
      }
      q <<= 1;
      if (!br) {
        std::memcpy(rem, dif, sizeof(rem));
        q |= 1ULL;
      }
    }
    T.quot_inv = static_cast<uint32_t>(q);
  }

  for (int r = 0; r < s; ++r) {
    const uint32_t m = T.m[r];
    uint32_t W[kMaxCrtWords];
    if (div_small(P, m, W) != 0) {
      fprintf(stderr, "ozaki2_v2: P is not divisible by modulus (s=%d r=%d)\n", s, r);
      exit(1);
    }
    const uint32_t cofactor = div_small(W, m, nullptr);
    mul_small(W, static_cast<uint32_t>(mod_inv_i32(static_cast<int>(cofactor), static_cast<int>(m))));
    std::memcpy(T.weight[r], W, sizeof(W));
  }
  return T;
}

__constant__ CrtTables g_crt;

static inline void upload_crt_tables(const CrtTables &T) {
  static int cached_s = -1;
  if (cached_s != T.s) {
    GPU_CHECK(gpuMemcpyToSymbol(g_crt, &T, sizeof(CrtTables)));
    cached_s = T.s;
  }
}

// The integer nearest to x * 2^alpha, ties to even, as limbs of 16 bits that all
// carry the sign of x. NaN, infinities and a row or column without a finite scale
// give 0: the reconstruction computes their results from the original entries.
template <int L>
__device__ __forceinline__ void quantize_limbs(double x, int alpha, int32_t (&limb)[L]) {
  const uint64_t bits = static_cast<uint64_t>(__double_as_longlong(x));
  const int exp_raw = static_cast<int>((bits >> 52) & 0x7FFULL);
  uint64_t mant = bits & 0x000FFFFFFFFFFFFFULL;
  if (exp_raw != 0) mant |= 1ULL << 52;
  if (exp_raw == 0x7FF || alpha == kScaleNonFinite) {
    mant = 0ULL;
    alpha = 0;
  }
  const int sh = ((exp_raw != 0) ? exp_raw : 1) - 1075 + alpha;
  uint64_t lo = 0ULL, hi = 0ULL;
  if (sh < 0) {
    const int rsh = (sh > -63) ? -sh : 63;
    lo = mant >> rsh;
    const uint64_t rest = mant << (64 - rsh);
    if (rest + (lo & 1ULL) > (1ULL << 63)) lo += 1ULL;
  } else if (sh < 64) {
    lo = mant << sh;
    if (L > 4) hi = (mant >> 1) >> (63 - sh);
  } else if (L > 4) {
    hi = mant << (sh - 64);
  }
  const int32_t sign = -static_cast<int32_t>(bits >> 63);
  #pragma unroll
  for (int j = 0; j < L; ++j) {
    const uint64_t part = (j < 4) ? (lo >> (16 * j)) : (hi >> (16 * (j - 4)));
    limb[j] = (static_cast<int32_t>(part & 0xFFFFULL) ^ sign) - sign;
  }
}

// A residue mod m_r in [-128, 127]. The sum x is below 2^26 in magnitude, so the
// rounded quotient leaves a remainder of at most 0.51 m_r.
template <int L>
__device__ __forceinline__ int32_t residue_of_limbs(const int32_t (&limb)[L], int r) {
  int32_t x = limb[0];
  #pragma unroll
  for (int j = 1; j < L; ++j) x += limb[j] * g_crt.pow16[r][j - 1];
  const int64_t prod = static_cast<int64_t>(x) * static_cast<int32_t>(g_crt.inv32[r]);
  const int32_t q = static_cast<int32_t>((prod + 0x80000000LL) >> 32);
  return x - q * static_cast<int32_t>(g_crt.m[r]);
}

// The residues of four neighbouring entries, stored as one 32-bit word per modulus.
template <int S_FIXED>
__device__ __forceinline__ void store_residues(const double (&x)[4], int alpha, int s_dyn,
                                               int8_t *out, size_t plane) {
  constexpr int L = CrtShape<S_FIXED>::limbs;
  const int s = (S_FIXED > 0) ? S_FIXED : s_dyn;
  int32_t limb[4][L];
  #pragma unroll
  for (int i = 0; i < 4; ++i) quantize_limbs<L>(x[i], alpha, limb[i]);
  #pragma unroll
  for (int r = 0; r < s; ++r) {
    uint32_t w = 0U;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
      w |= (static_cast<uint32_t>(residue_of_limbs<L>(limb[i], r)) & 255U) << (8 * i);
    }
    *reinterpret_cast<uint32_t *>(out + static_cast<size_t>(r) * plane) = w;
  }
}

// ============================================================================
// 3. Scales and residues
//    |round(2^a x)|_2 <= 2^a |x|_2 + sqrt(K) / 2, and a is the largest shift that
//    keeps this below sqrt(P / 2). The norm comes from binary32 squares in units of
//    the largest exponent, rounded up.
// ============================================================================
__device__ __forceinline__ int certified_cs_alpha(double norm_scaled, int scale_exp, int len,
                                                  double log2_P) {
  const double sqrt_half_P = exp2(0.5 * (log2_P - 1.0));
  const double round_slack = 0.5 * sqrt(static_cast<double>(len)) + 1.0;
  double target = sqrt_half_P - round_slack;
  if (!(target > 1.0)) target = 1.0;
  if (!(norm_scaled > 0.0)) return 0;
  if (!isfinite(norm_scaled)) return -4096;
  const double log2_target = log2(target);
  const double log2_norm = static_cast<double>(scale_exp) + log2(norm_scaled);
  double ad = floor(log2_target - log2_norm);
  int a = (ad > 4096.0) ? 4096 : ((ad < -4096.0) ? -4096 : static_cast<int>(ad));
  for (int spin = 0; spin < 3; ++spin) {
    double lhs = ldexp(norm_scaled, a + scale_exp) + round_slack;
    if (!(lhs >= sqrt_half_P)) break;
    --a;
  }
  if (a > 4096) a = 4096;
  if (a < -4096) a = -4096;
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

__device__ __forceinline__ int ozaki_row_shift(double sumsq, int scale_exp, double maxv, int exp_max,
                                              int K, int use_cs_l2, double log2_P) {
  double bound_scaled;
  int bound_scale;
  if (use_cs_l2) {
    bound_scaled = sqrt(sumsq);
    bound_scale = scale_exp;
  } else {
    bound_scaled = sqrt(static_cast<double>(K)) * ldexp(maxv, -exp_max);
    bound_scale = exp_max;
  }
  return certified_cs_alpha(bound_scaled, bound_scale, K, log2_P);
}

__device__ __forceinline__ double ozaki_cs_gain(double sumsq, int scale_exp, double maxv, int K) {
  double l2u = ldexp(sqrt(sumsq), scale_exp);
  double infu = sqrt(static_cast<double>(K)) * maxv;
  if (!(l2u > 0.0)) return 0.0;
  return log2(infu / l2u);
}

__device__ __forceinline__ uint64_t magnitude_bits(double x) {
  return static_cast<uint64_t>(__double_as_longlong(x)) & 0x7FFFFFFFFFFFFFFFULL;
}

// The binary32 number nearest to |x| 2^(1023 - ref), ties to even, from the bits of |x|.
__device__ __forceinline__ float scaled_magnitude(uint64_t u, int ref) {
  const uint64_t w = u - (static_cast<uint64_t>(static_cast<int64_t>(ref - 127)) << 52);
  const uint32_t f = static_cast<uint32_t>((w + 0x0FFFFFFFULL + ((w >> 29) & 1ULL)) >> 29);
  return __int_as_float(static_cast<int>(f));
}

// Largest and smallest nonzero magnitude of a run of entries, and the sum of the
// squares of its normal entries in units of 4^(ref - 1023).
struct ScaleScan {
  uint64_t u_max;
  uint64_t u_min;
  int ref;  // biased exponent
  float sumsq;
};

// Scans x[0], x[stride], ... in this order. ref = 0 takes the exponent of the first
// normal entry. Entries with a biased exponent below cut >= 1 have no square.
// UNROLL loads are in flight at a time.
template <int UNROLL>
__device__ __forceinline__ ScaleScan scan_entries(const double *__restrict__ x, size_t stride, int n,
                                                  int ref, int cut) {
  ScaleScan a = {0ULL, ~0ULL, ref, 0.0f};
  for (int i = 0; i < n; i += UNROLL) {
    double v[UNROLL];
    #pragma unroll
    for (int j = 0; j < UNROLL; ++j) v[j] = (i + j < n) ? x[static_cast<size_t>(i + j) * stride] : 0.0;
    #pragma unroll
    for (int j = 0; j < UNROLL; ++j) {
      const uint64_t u = magnitude_bits(v[j]);
      const int eb = static_cast<int>(u >> 52);
      if (u > a.u_max) a.u_max = u;
      if (u != 0ULL && u < a.u_min) a.u_min = u;
      if (a.ref == 0) a.ref = eb;
      const float s = (eb >= cut) ? scaled_magnitude(u, a.ref) : 0.0f;
      a.sumsq = __fmaf_rn(s, s, a.sumsq);
    }
  }
  return a;
}

// Squares count down to 2^-30 of the largest magnitude, whose biased exponent is
// exp_max_raw >= 40. When every entry of the first scan is above that, its sum differs
// from the sum in units of the largest exponent by a power of two only, because
// binary32 rounding does not depend on the unit. Otherwise the entries are read again.
template <int UNROLL>
__device__ __forceinline__ float scan_sumsq(const ScaleScan &a, const double *__restrict__ x,
                                            size_t stride, int n, int exp_max_raw) {
  if (a.u_min == ~0ULL) return 0.0f;
  const int cut = exp_max_raw - 30;
  if (static_cast<int>(a.u_min >> 52) >= cut) {
    return a.sumsq * __int_as_float((127 - 2 * (exp_max_raw - a.ref)) << 23);
  }
  return scan_entries<UNROLL>(x, stride, n, exp_max_raw, cut).sumsq;
}

// The same sum in binary64, for magnitudes whose squares need it.
__device__ __forceinline__ double scan_sumsq_f64(const double *__restrict__ x, size_t stride, int n,
                                                 int exp_max) {
  double sum = 0.0;
  for (int i = 0; i < n; ++i) {
    const double s = ldexp(fabs(x[static_cast<size_t>(i) * stride]), -exp_max);
    sum = d_fma_rn(s, s, sum);
  }
  return sum;
}

__device__ __forceinline__ int frexp_exponent(uint64_t u) {
  int e = 0;
  frexp(__longlong_as_double(static_cast<long long>(u)), &e);
  return e;
}

// One block of 256 threads per row.
__global__ void compute_scales_A_kernel(const double *__restrict__ A, int M, int K,
                                        double log2_P, int use_cs_l2,
                                        int *__restrict__ alpha_out,
                                        double *__restrict__ cs_gain_out,
                                        int *__restrict__ dr_bits_out = nullptr) {
  constexpr int kLoads = 4;
  __shared__ uint64_t s_umax[256];
  __shared__ uint64_t s_umin[256];
  __shared__ double s_sum[256];
  const int row = blockIdx.x;
  if (row >= M) return;
  const int tid = threadIdx.x;
  const int width = blockDim.x;
  const double *x = A + static_cast<size_t>(row) * K + tid;
  const int n = (tid < K) ? (K - tid + width - 1) / width : 0;
  const ScaleScan a = scan_entries<kLoads>(x, width, n, 0, 1);
  s_umax[tid] = a.u_max;
  s_umin[tid] = a.u_min;
  __syncthreads();
  for (int off = width >> 1; off > 0; off >>= 1) {
    if (tid < off) {
      if (s_umax[tid + off] > s_umax[tid]) s_umax[tid] = s_umax[tid + off];
      if (s_umin[tid + off] < s_umin[tid]) s_umin[tid] = s_umin[tid + off];
    }
    __syncthreads();
  }
  const uint64_t u_max = s_umax[0];
  if (u_max == 0ULL || u_max >= 0x7FF0000000000000ULL) {
    if (tid == 0) {
      alpha_out[row] = (u_max == 0ULL) ? 0 : kScaleNonFinite;
      if (cs_gain_out) cs_gain_out[row] = 0.0;
      if (dr_bits_out) dr_bits_out[row] = 0;
    }
    return;
  }
  const int exp_max_raw = static_cast<int>(u_max >> 52);
  const int exp_max = frexp_exponent(u_max);
  const bool use_f32 = exp_max_raw >= 40;
  if (use_f32) {
    float *s_f32 = reinterpret_cast<float *>(s_sum);
    s_f32[tid] = scan_sumsq<kLoads>(a, x, width, n, exp_max_raw);
    __syncthreads();
    for (int off = width >> 1; off > 0; off >>= 1) {
      if (tid < off) s_f32[tid] += s_f32[tid + off];
      __syncthreads();
    }
  } else {
    s_sum[tid] = scan_sumsq_f64(x, width, n, exp_max);
    __syncthreads();
    for (int off = width >> 1; off > 0; off >>= 1) {
      if (tid < off) s_sum[tid] = d_add_rn(s_sum[tid], s_sum[tid + off]);
      __syncthreads();
    }
  }
  if (tid == 0) {
    const double maxv = __longlong_as_double(static_cast<long long>(u_max));
    const double sum = use_f32 ? static_cast<double>(reinterpret_cast<float *>(s_sum)[0]) : s_sum[0];
    const double sumsq = use_f32 ? sum * fp32_sumsq_inflate(K) + static_cast<double>(K) * 0x1p-60
                                 : sum * fp64_sumsq_inflate(K);
    const int scale_exp = use_f32 ? exp_max_raw - 1023 : exp_max;
    if (dr_bits_out) dr_bits_out[row] = exp_max - frexp_exponent(s_umin[0]);
    alpha_out[row] = ozaki_row_shift(sumsq, scale_exp, maxv, exp_max, K, use_cs_l2, log2_P);
    if (cs_gain_out) cs_gain_out[row] = ozaki_cs_gain(sumsq, scale_exp, maxv, K);
  }
}

// Rows that a block of 8 warps reads at a time from its 32 columns.
static constexpr int kScanRows = 64;

// Scans rows 0 to K - 1 of the columns of a block. Every warp reads 8 of 64 rows and
// writes their magnitudes to shared memory, as binary32 numbers in units of
// 2^(ref - 1023). Meanwhile the first warp adds the squares of the 64 rows before, one
// by one in the order of the rows, and it alone returns the sum. The first scan finds
// the extremes of the rows of each thread, and takes its unit from the largest entry of
// the first 64 rows.
template <bool kFirst>
__device__ __forceinline__ ScaleScan scan_columns(const double *__restrict__ B, int K, int N, int col,
                                                  int ref, int cut, float (*s_mag)[kScanRows][32],
                                                  uint64_t (*s_max)[32]) {
  constexpr int kLoads = kScanRows / 8;
  const int tx = threadIdx.x;
  const int ty = threadIdx.y;
  ScaleScan a = {0ULL, ~0ULL, ref, 0.0f};
  for (int k = 0, half = 0;; k += kScanRows, half ^= 1) {
    uint64_t u[kLoads];
    #pragma unroll
    for (int j = 0; j < kLoads; ++j) {
      const int row = k + 8 * j + ty;
      u[j] = (row < K && col < N) ? magnitude_bits(B[static_cast<size_t>(row) * N + col]) : 0ULL;
    }
    if (ty == 0 && k > 0) {
      #pragma unroll 8
      for (int r = 0; r < kScanRows; ++r) {
        const float s = s_mag[half ^ 1][r][tx];
        a.sumsq = __fmaf_rn(s, s, a.sumsq);
      }
    }
    if (k >= K) return a;
    if (kFirst) {
      #pragma unroll
      for (int j = 0; j < kLoads; ++j) {
        if (u[j] > a.u_max) a.u_max = u[j];
        if (u[j] != 0ULL && u[j] < a.u_min) a.u_min = u[j];
      }
      if (k == 0) {
        s_max[ty][tx] = a.u_max;
        __syncthreads();
        a.ref = 0;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
          const int eb = static_cast<int>(s_max[w][tx] >> 52);
          if (eb > a.ref) a.ref = eb;
        }
        if (a.ref == 0) a.ref = 1023;
      }
    }
    #pragma unroll
    for (int j = 0; j < kLoads; ++j) {
      s_mag[half][8 * j + ty][tx] =
          (static_cast<int>(u[j] >> 52) >= cut) ? scaled_magnitude(u[j], a.ref) : 0.0f;
    }
    __syncthreads();
  }
}

// 32 columns per block. blockDim = (32, 8).
__global__ void compute_scales_B_kernel(const double *__restrict__ B, int K, int N,
                                        double log2_P, int use_cs_l2,
                                        int *__restrict__ beta_out,
                                        double *__restrict__ cs_gain_out,
                                        int *__restrict__ dr_bits_out = nullptr) {
  __shared__ float s_mag[2][kScanRows][32];
  __shared__ uint64_t s_max[8][32];
  __shared__ uint64_t s_min[8][32];
  const int tx = threadIdx.x;
  const int ty = threadIdx.y;
  const int col = blockIdx.x * blockDim.x + tx;
  const ScaleScan a = scan_columns<true>(B, K, N, col, 0, 1, s_mag, s_max);
  s_max[ty][tx] = a.u_max;
  s_min[ty][tx] = a.u_min;
  __syncthreads();
  uint64_t u_max = 0ULL;
  uint64_t u_min = ~0ULL;
  #pragma unroll
  for (int w = 0; w < 8; ++w) {
    if (s_max[w][tx] > u_max) u_max = s_max[w][tx];
    if (s_min[w][tx] < u_min) u_min = s_min[w][tx];
  }

  // As for the rows of A: the sum of the first scan serves when every entry counts and
  // the unit is near the largest one. Otherwise the block reads its columns again.
  const int exp_max_raw = static_cast<int>(u_max >> 52);
  const bool finite = u_max != 0ULL && exp_max_raw < 0x7FF;
  const bool use_f32 = finite && exp_max_raw >= 40;
  const int cut = exp_max_raw - 30;
  const int up = exp_max_raw - a.ref;
  const bool again = use_f32 && (static_cast<int>(u_min >> 52) < cut || up > 30 || up < -30);
  float sum = again ? 0.0f : a.sumsq * __int_as_float((127 - 2 * up) << 23);
  if (__syncthreads_or(again)) {
    const float second = scan_columns<false>(B, K, N, col, exp_max_raw, cut, s_mag, s_max).sumsq;
    if (again) sum = second;
  }

  if (ty != 0 || col >= N) return;
  if (!finite) {
    beta_out[col] = (u_max == 0ULL) ? 0 : kScaleNonFinite;
    if (cs_gain_out) cs_gain_out[col] = 0.0;
    if (dr_bits_out) dr_bits_out[col] = 0;
    return;
  }
  const double maxv = __longlong_as_double(static_cast<long long>(u_max));
  const int exp_max = frexp_exponent(u_max);
  const double sumsq =
      use_f32 ? static_cast<double>(sum) * fp32_sumsq_inflate(K) + static_cast<double>(K) * 0x1p-60
              : scan_sumsq_f64(B + col, static_cast<size_t>(N), K, exp_max) * fp64_sumsq_inflate(K);
  const int scale_exp = use_f32 ? exp_max_raw - 1023 : exp_max;
  if (dr_bits_out) dr_bits_out[col] = exp_max - frexp_exponent(u_min);
  beta_out[col] = ozaki_row_shift(sumsq, scale_exp, maxv, exp_max, K, use_cs_l2, log2_P);
  if (cs_gain_out) cs_gain_out[col] = ozaki_cs_gain(sumsq, scale_exp, maxv, K);
}

// The BLAS refuses INT8 products of many shapes. It takes those with sides that are
// multiples of 32 and rows of residues that are multiples of 64, so the residues are
// padded with zeros to such a shape. Four residues of a row form an aligned word.
__host__ __device__ __forceinline__ int residue_pitch(int K) { return (K + 63) & ~63; }
__host__ __device__ __forceinline__ int padded_rows(int rows) { return (rows + 31) & ~31; }

// A (M x K, row-major) -> s planes of padded_rows(M) x pitch residues.
// blockDim = (32, 8).
template <int S_FIXED>
__global__ void quantize_A_v2_kernel(const double *__restrict__ A, const int *__restrict__ alpha,
                                     int M, int K, int s_dyn, int8_t *__restrict__ A_mod) {
  const int k = 4 * (blockIdx.x * blockDim.x + threadIdx.x);
  const int row = blockIdx.y * blockDim.y + threadIdx.y;
  const size_t pitch = residue_pitch(K);
  if (row >= padded_rows(M) || k >= residue_pitch(K)) return;
  const double *src = A + static_cast<size_t>(row) * K + k;
  double x[4];
  #pragma unroll
  for (int i = 0; i < 4; ++i) x[i] = (row < M && k + i < K) ? src[i] : 0.0;
  store_residues<S_FIXED>(x, (row < M) ? alpha[row] : 0, s_dyn,
                          A_mod + static_cast<size_t>(row) * pitch + k, padded_rows(M) * pitch);
}

// B (K x N, row-major) -> s planes of padded_rows(N) x pitch residues of its
// transpose. A block transposes 64 rows and 32 columns in shared memory, so the
// blocks cover the padding too. blockDim = (32, 8).
template <int S_FIXED>
__global__ void quantize_BT_v2_kernel(const double *__restrict__ B, const int *__restrict__ beta,
                                      int K, int N, int s_dyn, int8_t *__restrict__ BT_mod) {
  __shared__ double tile[64][33];
  const int bk = blockIdx.y * 64;
  const int bn = blockIdx.x * 32;
  const int tx = threadIdx.x;
  const int ty = threadIdx.y;
  #pragma unroll
  for (int i = 0; i < 64; i += 8) {
    const int k = bk + ty + i;
    const int col = bn + tx;
    tile[ty + i][tx] = (k < K && col < N) ? B[static_cast<size_t>(k) * N + col] : 0.0;
  }
  __syncthreads();

  const size_t pitch = residue_pitch(K);
  const int tk = 4 * (tx & 15);
  #pragma unroll
  for (int i = 0; i < 32; i += 16) {
    const int tn = 2 * ty + (tx >> 4) + i;
    const int col = bn + tn;
    double x[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) x[j] = tile[tk + j][tn];
    store_residues<S_FIXED>(x, (col < N) ? beta[col] : 0, s_dyn,
                            BT_mod + static_cast<size_t>(col) * pitch + bk + tk, padded_rows(N) * pitch);
  }
}

// ============================================================================
// 4. Reconstruction
//    The exact integer product in 32-bit words, rounded once: to nearest, down, up or
//    to zero, as a double-double pair, or as an interval that holds the exact A B.
//    Entries in a row or a column with NaN or an infinity are plain binary64 sums.
// ============================================================================
__global__ void compute_quant_err_A_kernel(const double *__restrict__ A,
                                           const int *__restrict__ alpha,
                                           int M, int K,
                                           double *__restrict__ norm_a_out,
                                           double *__restrict__ err_a_out) {
  int row = blockIdx.x * blockDim.x + threadIdx.x;
  if (row >= M) return;
  int a_sh = alpha[row];
  if (a_sh == kScaleNonFinite) {
    norm_a_out[row] = 0.0;
    err_a_out[row] = 0.0;
    return;
  }
  const double *rp = A + static_cast<size_t>(row) * K;
  double sum_q2 = 0.0;
  double sum_e2 = 0.0;
  for (int k = 0; k < K; ++k) {
    double scaled = ldexp(rp[k], a_sh);
    double q = rint(scaled);
    double e = scaled - q;
    sum_q2 = d_fma_rn(q, q, sum_q2);
    sum_e2 = d_fma_rn(e, e, sum_e2);
  }
  const double up = 1.0 + 1e-14;
  norm_a_out[row] = sqrt(sum_q2) * up;
  err_a_out[row] = sqrt(sum_e2) * up;
}

__global__ void compute_quant_err_B_kernel(const double *__restrict__ B,
                                           const int *__restrict__ beta,
                                           int K, int N,
                                           double *__restrict__ norm_b_out,
                                           double *__restrict__ err_b_out) {
  int col = blockIdx.x * blockDim.x + threadIdx.x;
  if (col >= N) return;
  int b_sh = beta[col];
  if (b_sh == kScaleNonFinite) {
    norm_b_out[col] = 0.0;
    err_b_out[col] = 0.0;
    return;
  }
  double sum_q2 = 0.0;
  double sum_e2 = 0.0;
  for (int k = 0; k < K; ++k) {
    double scaled = ldexp(B[static_cast<size_t>(k) * N + col], b_sh);
    double q = rint(scaled);
    double e = scaled - q;
    sum_q2 = d_fma_rn(q, q, sum_q2);
    sum_e2 = d_fma_rn(e, e, sum_e2);
  }
  const double up = 1.0 + 1e-14;
  norm_b_out[col] = sqrt(sum_q2) * up;
  err_b_out[col] = sqrt(sum_e2) * up;
}

struct CrtAcc { uint64_t w[4]; };

__device__ __forceinline__ void crt_clear(CrtAcc& a) {
  a.w[0] = a.w[1] = a.w[2] = a.w[3] = 0ULL;
}

__device__ __forceinline__ void crt_sub(CrtAcc& acc, const CrtAcc& p) {
  uint64_t br = 0ULL;
  for (int i = 0; i < 4; ++i) {
    uint64_t ai = acc.w[i], pi = p.w[i];
    uint64_t s1 = ai - pi;
    uint64_t b1 = (ai < pi) ? 1ULL : 0ULL;
    uint64_t s2 = s1 - br;
    uint64_t b2 = (s1 < br) ? 1ULL : 0ULL;
    acc.w[i] = s2;
    br = b1 | b2;
  }
}

__device__ __forceinline__ int crt_cmp(const CrtAcc& a, const uint64_t b[4]) {
  for (int i = 3; i >= 0; --i) {
    if (a.w[i] != b[i]) return (a.w[i] > b[i]) ? 1 : -1;
  }
  return 0;
}

__device__ __forceinline__ int crt_bit_at(const uint64_t mag[4], int b) {
  if (b < 0 || b >= 256) return 0;
  return static_cast<int>((mag[b >> 6] >> (b & 63)) & 1ULL);
}

__device__ __forceinline__ int crt_any_below(const uint64_t mag[4], int b) {
  if (b <= 0) return 0;
  int limb = b >> 6, k = b & 63;
  for (int i = 0; i < limb && i < 4; ++i) if (mag[i]) return 1;
  if (limb < 4 && k) {
    uint64_t mask = (k == 64) ? ~0ULL : ((1ULL << k) - 1ULL);
    if (mag[limb] & mask) return 1;
  }
  return 0;
}

// The integer in (-P/2, P/2] that is c_r mod m_r for every r, as magnitude and sign.
// |c_r| <= 2^31 - 2^14. Every step works on 32-bit words with 64-bit partial sums.
template <int S_FIXED>
__device__ __forceinline__ void crt_reduce(const int32_t *c, int s, CrtAcc& mag, int& neg) {
  constexpr int W = CrtShape<S_FIXED>::words;
  // V = sum of u_r weight_r with u_r in [0, 2 m_r). A partial sum stays below 2^47.
  uint64_t acc[W];
  #pragma unroll
  for (int j = 0; j < W; ++j) acc[j] = 0ULL;
  #pragma unroll
  for (int r = 0; r < s; ++r) {
    uint32_t u = static_cast<uint32_t>(c[r]) + g_crt.bias[r];
    const uint32_t q = static_cast<uint32_t>((static_cast<uint64_t>(u) * g_crt.inv32[r]) >> 32);
    u -= q * g_crt.m[r];
    #pragma unroll
    for (int j = 0; j < W; ++j) acc[j] += static_cast<uint64_t>(u) * g_crt.weight[r][j];
  }
  // q = floor((V + P/2) / P), or one less.
  uint32_t v[W + 1];
  uint64_t t = 0ULL;
  #pragma unroll
  for (int j = 0; j < W; ++j) {
    t += acc[j] + g_crt.half_P[j];
    v[j] = static_cast<uint32_t>(t);
    t >>= 32;
  }
  v[W] = static_cast<uint32_t>(t);
  const int shift = (S_FIXED > 0) ? CrtShape<S_FIXED>::quot_shift : g_crt.quot_shift;
  uint64_t lead = 0ULL;
  #pragma unroll
  for (int j = 0; j < W; ++j) {
    if (j == (shift >> 5)) lead = (static_cast<uint64_t>(v[j + 1]) << 32) | v[j];
  }
  const uint32_t top = static_cast<uint32_t>(lead >> (shift & 31));
  const uint32_t q =
      static_cast<uint32_t>((static_cast<uint64_t>(top) * g_crt.quot_inv) >> 32) >> g_crt.quot_post;
  // D = V - q P in (-P/2, 3 P/2), in two's complement.
  uint32_t d[W];
  t = 0ULL;
  #pragma unroll
  for (int j = 0; j < W; ++j) {
    t += acc[j] + static_cast<uint64_t>(q) * g_crt.neg_P[j];
    d[j] = static_cast<uint32_t>(t);
    t >>= 32;
  }
  // The leading words show whether D can be above P/2, which is rare.
  const int64_t d_top = static_cast<int64_t>((static_cast<uint64_t>(d[W - 1]) << 32) | d[W - 2]);
  const int64_t h_top = static_cast<int64_t>(
      (static_cast<uint64_t>(g_crt.half_P[W - 1]) << 32) | g_crt.half_P[W - 2]);
  if (d_top >= h_top) {
    uint64_t borrow = 0ULL;
    #pragma unroll
    for (int j = 0; j < W; ++j) {
      borrow = ((static_cast<uint64_t>(g_crt.half_P[j]) - d[j] - borrow) >> 32) & 1ULL;
    }
    if (borrow) {
      t = 0ULL;
      #pragma unroll
      for (int j = 0; j < W; ++j) {
        t += static_cast<uint64_t>(d[j]) + g_crt.neg_P[j];
        d[j] = static_cast<uint32_t>(t);
        t >>= 32;
      }
    }
  }
  neg = static_cast<int>(d[W - 1] >> 31);
  const uint32_t flip = 0U - static_cast<uint32_t>(neg);
  t = static_cast<uint64_t>(neg);
  #pragma unroll
  for (int j = 0; j < W; ++j) {
    t += d[j] ^ flip;
    d[j] = static_cast<uint32_t>(t);
    t >>= 32;
  }
  #pragma unroll
  for (int i = 0; i < 4; ++i) {
    const uint64_t lo = (2 * i < W) ? d[(2 * i < W) ? 2 * i : 0] : 0U;
    const uint64_t hi = (2 * i + 1 < W) ? d[(2 * i + 1 < W) ? 2 * i + 1 : 0] : 0U;
    mag.w[i] = (hi << 32) | lo;
  }
}

__device__ __forceinline__ double crt_pack(int neg, int exp, uint64_t frac) {
  uint64_t bits;
  if (exp > 1023) bits = (neg ? (1ULL << 63) : 0ULL) | (0x7FFULL << 52);
  else if (exp < -1022) bits = (neg ? (1ULL << 63) : 0ULL) | (frac & 0x000FFFFFFFFFFFFFULL);
  else bits = (neg ? (1ULL << 63) : 0ULL) | (static_cast<uint64_t>(exp + 1023) << 52) | (frac & 0x000FFFFFFFFFFFFFULL);
  return __longlong_as_double(static_cast<long long>(bits));
}

__device__ __forceinline__ double crt_overflow(int neg, int mode) {
  int to_inf = (mode == 0) || (mode == 1 && neg) || (mode == 2 && !neg);
  if (to_inf) return crt_pack(neg, 1024, 0ULL);
  return crt_pack(neg, 1023, 0x000FFFFFFFFFFFFFULL);
}

// Round mag * 2^shift. mode: 0 RN, 1 RD, 2 RU, 3 RZ.
// Returns 0 and writes sig/exp_out/normal for the rounded magnitude in units of 2^shift.
// Returns 1 for exact 0, 2 when the result is an overflow (Inf or max finite).
__device__ __forceinline__ int crt_round_mag(const CrtAcc& mag_in, int shift, int neg, int mode,
                                             double& hi, uint64_t& sig, int& exp_out, int& normal) {
  uint64_t mag[4] = {mag_in.w[0], mag_in.w[1], mag_in.w[2], mag_in.w[3]};
  hi = 0.0;
  sig = 0ULL;
  exp_out = 0;
  normal = 0;
  int msb = -1;
  for (int i = 3; i >= 0; --i) {
    if (mag[i]) { msb = i * 64 + (63 - __clzll(mag[i])); break; }
  }
  if (msb < 0) { hi = 0.0; return 1; }
  int e = msb + shift;
  if (e > 1023) { hi = crt_overflow(neg, mode); return 2; }
  normal = (e >= -1022) ? 1 : 0;
  int rsh = normal ? (msb - 52) : (-1074 - shift);
  int gt = 0, eq = 0, nz = 0;
  if (rsh <= 0) {
    int lsh = -rsh;
    sig = mag[0] << lsh;
    if (lsh && mag[1]) sig |= mag[1] << lsh;
    gt = eq = nz = 0;
  } else {
    int halfb = crt_bit_at(mag, rsh - 1);
    int sticky = crt_any_below(mag, rsh - 1);
    nz = halfb || sticky;
    gt = halfb && sticky;
    eq = halfb && !sticky;
    int limb = rsh >> 6;
    int b = rsh & 63;
    uint64_t lo64 = (limb < 4) ? mag[limb] : 0ULL;
    uint64_t hi64 = (limb + 1 < 4) ? mag[limb + 1] : 0ULL;
    sig = (b == 0) ? lo64 : ((lo64 >> b) | (hi64 << (64 - b)));
  }
  int bump = 0;
  if (mode == 0) bump = gt || (eq && (sig & 1ULL));
  else if (mode == 1) bump = neg && nz;
  else if (mode == 2) bump = (!neg) && nz;
  else bump = 0;
  if (bump) sig += 1ULL;
  exp_out = e;
  if (normal) {
    if (sig >= (1ULL << 53)) { sig >>= 1; exp_out += 1; }
    if (exp_out > 1023) { hi = crt_overflow(neg, mode); return 2; }
    hi = crt_pack(neg, exp_out, sig & 0x000FFFFFFFFFFFFFULL);
  } else {
    if (sig >= (1ULL << 52)) {
      hi = crt_pack(neg, -1022, 0ULL);
      sig = 1ULL << 52;
      exp_out = -1022;
      normal = 1;
    } else {
      hi = crt_pack(neg, -1023, sig);
      exp_out = -1074;
    }
  }
  return 0;
}

__device__ __forceinline__ double crt_to_f64(const CrtAcc& mag, int shift, int neg, int mode) {
  double hi;
  uint64_t sig;
  int exp_out, normal;
  crt_round_mag(mag, shift, neg, mode, hi, sig, exp_out, normal);
  return hi;
}

__device__ __forceinline__ void crt_to_dd(const CrtAcc& mag_in, int shift, int neg, double& hi, double& lo) {
  uint64_t sig;
  int exp_out, normal;
  int st = crt_round_mag(mag_in, shift, neg, 0, hi, sig, exp_out, normal);
  if (st != 0) { lo = 0.0; return; }
  int shH = normal ? (exp_out - 52 - shift) : (-1074 - shift);
  CrtAcc H;
  crt_clear(H);
  if (shH >= 0) {
    int limb = shH >> 6;
    int b = shH & 63;
    if (limb < 4) {
      H.w[limb] = (b == 0) ? sig : (sig << b);
      if (b && limb + 1 < 4) H.w[limb + 1] = sig >> (64 - b);
    }
  } else {
    int r = -shH;
    H.w[0] = sig >> r;
  }
  uint64_t mv[4] = {mag_in.w[0], mag_in.w[1], mag_in.w[2], mag_in.w[3]};
  int h_gt = crt_cmp(H, mv) > 0;
  CrtAcc diff;
  if (h_gt) {
    diff = H;
    CrtAcc mm;
    mm.w[0] = mv[0]; mm.w[1] = mv[1]; mm.w[2] = mv[2]; mm.w[3] = mv[3];
    crt_sub(diff, mm);
  } else {
    diff.w[0] = mv[0]; diff.w[1] = mv[1]; diff.w[2] = mv[2]; diff.w[3] = mv[3];
    crt_sub(diff, H);
  }
  int diff_neg = neg ? !h_gt : h_gt;
  if ((diff.w[0] | diff.w[1] | diff.w[2] | diff.w[3]) == 0ULL) diff_neg = 0;
  uint64_t dsig;
  int de, dn;
  crt_round_mag(diff, shift, diff_neg, 0, lo, dsig, de, dn);
}

// mag * 2^shift to nearest, ties to even, for a magnitude of at most LIMBS words.
// Zero and results outside the normal range take the general path.
template <int LIMBS>
__device__ __forceinline__ double crt_to_nearest(const CrtAcc& mag, int shift, int neg) {
  uint64_t hi = mag.w[LIMBS - 1];
  uint64_t lo = mag.w[LIMBS - 2];
  uint64_t rest = (LIMBS > 2) ? mag.w[(LIMBS > 2) ? LIMBS - 3 : 0] : 0ULL;
  int e = 64 * LIMBS - 1 + shift;
  #pragma unroll
  for (int i = 1; i < LIMBS; ++i) {
    if (hi == 0ULL) {
      hi = lo;
      lo = rest;
      rest = 0ULL;
      e -= 64;
    }
  }
  const int lz = __clzll(static_cast<long long>(hi));
  e -= lz;
  if (hi == 0ULL || e < -1022 || e > 1023) return crt_to_f64(mag, shift, neg, RGSM_ROUND_RN);
  uint64_t sig = (hi << lz) | ((lo >> 1) >> (63 - lz));
  if (((lo << lz) | rest) != 0ULL) sig |= 1ULL;
  const uint64_t odd = (sig >> 11) & 1ULL;
  const uint64_t up = ((sig & 0x7FFULL) + odd > 0x400ULL) ? 1ULL : 0ULL;
  // The leading bit of the significand and a carry out of it add to the exponent.
  const uint64_t bits = (static_cast<uint64_t>(neg) << 63) +
                        (static_cast<uint64_t>(e + 1022) << 52) + (sig >> 11) + up;
  return __longlong_as_double(static_cast<long long>(bits));
}

// Part of C with its first entry at (row, col).
struct Tile {
  int row;
  int col;
  int rows;
  int cols;
};

// C_mod holds s planes of padded_rows(tile.rows) x padded_rows(tile.cols) sums. With
// lower_only the entries above the diagonal of C stay as they are.
template <int S_FIXED>
__global__ void reconstruct_kernel(const int32_t *__restrict__ C_mod,
                                            const int *__restrict__ alpha,
                                            const int *__restrict__ beta,
                                            Tile tile, int N, int K,
                                            int s_dyn, int lower_only,
                                            const double *__restrict__ A_orig,
                                            const double *__restrict__ B_orig,
                                            size_t b_along_k, size_t b_along_n,
                                            int round_mode,
                                            const double *__restrict__ norm_a,
                                            const double *__restrict__ err_a,
                                            const double *__restrict__ norm_b,
                                            const double *__restrict__ err_b,
                                            double *__restrict__ C_hi,
                                            double *__restrict__ C_lo) {
  const int s = (S_FIXED > 0) ? S_FIXED : s_dyn;
  const int tile_col = blockIdx.x * blockDim.x + threadIdx.x;
  const int tile_row = blockIdx.y * blockDim.y + threadIdx.y;
  if (tile_row >= tile.rows || tile_col >= tile.cols) return;
  const int row = tile.row + tile_row;
  const int col = tile.col + tile_col;
  if (lower_only && col > row) return;
  const size_t pitch = padded_rows(tile.cols);
  const size_t plane = padded_rows(tile.rows) * pitch;
  const int32_t *sums = C_mod + tile_row * pitch + tile_col;
  const size_t idx = static_cast<size_t>(row) * N + col;

  int a_sh = alpha[row];
  int b_sh = beta[col];

  if (a_sh == kScaleNonFinite || b_sh == kScaleNonFinite) {
    double acc = 0.0;
    if (A_orig && B_orig) {
      const double *rp = A_orig + static_cast<size_t>(row) * K;
      for (int k = 0; k < K; ++k) {
        acc = d_add_rn(acc, d_mul_rn(rp[k], B_orig[k * b_along_k + col * b_along_n]));
      }
    } else {
      acc = NAN;
    }
    C_hi[idx] = acc;
    if (C_lo != nullptr) C_lo[idx] = (round_mode == RGSM_ROUND_INTERVAL) ? acc : 0.0;
    return;
  }

  int32_t c[CrtShape<S_FIXED>::moduli];
  #pragma unroll
  for (int r = 0; r < s; ++r) c[r] = sums[static_cast<size_t>(r) * plane];
  CrtAcc mag;
  int neg = 0;
  crt_reduce<S_FIXED>(c, s, mag, neg);
  int shift = -(a_sh + b_sh);

  if (round_mode == RGSM_ROUND_INTERVAL && C_lo != nullptr) {
    double out_hi = 0.0, out_lo = 0.0;
    crt_to_dd(mag, shift, neg, out_hi, out_lo);
    double rad_scaled = static_cast<double>(s) * 0x1p-104 * g_crt.P_hi;
    if (norm_a && err_a && norm_b && err_b) {
      double qa = err_a[row] * norm_b[col] + norm_a[row] * err_b[col] + err_a[row] * err_b[col];
      rad_scaled = (rad_scaled + qa) * (1.0 + 1e-13);
    }
    double rad = ldexp(rad_scaled, shift);
    double lo_val = d_add_rd(d_add_rd(out_hi, out_lo), -rad);
    double hi_val = d_add_ru(d_add_ru(out_hi, out_lo), rad);
    C_hi[idx] = dev_nextafter_down(lo_val);
    C_lo[idx] = dev_nextafter_up(hi_val);
  } else if (C_lo != nullptr) {
    double out_hi = 0.0, out_lo = 0.0;
    crt_to_dd(mag, shift, neg, out_hi, out_lo);
    DD norm = fast_two_sum(out_hi, out_lo);
    C_hi[idx] = norm.hi;
    C_lo[idx] = norm.lo;
  } else if (round_mode == RGSM_ROUND_RD) {
    C_hi[idx] = crt_to_f64(mag, shift, neg, RGSM_ROUND_RD);
  } else if (round_mode == RGSM_ROUND_RU) {
    C_hi[idx] = crt_to_f64(mag, shift, neg, RGSM_ROUND_RU);
  } else if (round_mode == RGSM_ROUND_RZ) {
    C_hi[idx] = crt_to_f64(mag, shift, neg, RGSM_ROUND_RZ);
  } else {
    C_hi[idx] = crt_to_nearest<(CrtShape<S_FIXED>::words + 1) / 2>(mag, shift, neg);
  }
}

// ============================================================================
// 5. A = A_hi + A_lo for rows whose entries span more bits than one scale holds
// ============================================================================
__global__ void split_A_high_low_kernel(const double *__restrict__ A,
                                        const int *__restrict__ alpha,
                                        int M, int K, int keep_bits,
                                        double *__restrict__ A_hi,
                                        double *__restrict__ A_lo) {
  size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  size_t tot = static_cast<size_t>(M) * K;
  if (idx >= tot) return;
  int row = static_cast<int>(idx / K);
  double v = A[idx];
  int a_sh = alpha[row];
  if (a_sh == kScaleNonFinite || !isfinite(v) || v == 0.0) {
    A_hi[idx] = v;
    A_lo[idx] = 0.0;
    return;
  }
  int split_sh = a_sh - (keep_bits > 0 ? keep_bits : 0);
  double q = rint(ldexp(v, split_sh));
  double hi = ldexp(q, -split_sh);
  A_hi[idx] = hi;
  A_lo[idx] = d_add_rn(v, -hi);
}

__global__ void split_B_high_low_kernel(const double *__restrict__ B,
                                        const int *__restrict__ beta,
                                        int K, int N, int keep_bits,
                                        double *__restrict__ B_hi,
                                        double *__restrict__ B_lo) {
  size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  size_t tot = static_cast<size_t>(K) * N;
  if (idx >= tot) return;
  int col = static_cast<int>(idx % N);
  double v = B[idx];
  int b_sh = beta[col];
  if (b_sh == kScaleNonFinite || !isfinite(v) || v == 0.0) {
    B_hi[idx] = v;
    B_lo[idx] = 0.0;
    return;
  }
  int split_sh = b_sh - (keep_bits > 0 ? keep_bits : 0);
  double q = rint(ldexp(v, split_sh));
  double hi = ldexp(q, -split_sh);
  B_hi[idx] = hi;
  B_lo[idx] = d_add_rn(v, -hi);
}

__global__ void dd_accum_inplace_kernel(double *__restrict__ acc_hi,
                                        double *__restrict__ acc_lo,
                                        const double *__restrict__ term_hi,
                                        const double *__restrict__ term_lo,
                                        size_t tot) {
  size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= tot) return;
  DD s = dd_add({acc_hi[idx], acc_lo[idx]}, {term_hi[idx], term_lo[idx]});
  acc_hi[idx] = s.hi;
  acc_lo[idx] = s.lo;
}

// ============================================================================
// 6. Drivers
// ============================================================================

// C is computed in tiles of at most this size. The INT32 sums of one tile, 44 MB
// with 14 moduli, are read right after they are written, and no other sums are kept.
static constexpr int kTileRows = 768;
static constexpr int kTileCols = 1024;
static_assert(kTileRows % 32 == 0 && kTileCols % 32 == 0, "only the last tiles have padding");

// Bytes for the residues of rows x K entries, and for the sums of an M x N product.
static size_t residue_bytes(int rows, int K, int s) {
  return static_cast<size_t>(s) * padded_rows(rows) * residue_pitch(K);
}
static size_t sum_bytes(int M, int N, int s) {
  return static_cast<size_t>(s) * padded_rows(std::min(M, kTileRows)) * padded_rows(std::min(N, kTileCols)) *
         sizeof(int32_t);
}

// Calls f with s as a type where there is a kernel for s, and with 0 elsewhere.
template <class F>
static void with_moduli(int s, F &&f) {
  switch (s) {
    case 8: f(std::integral_constant<int, 8>{}); break;
    case 9: f(std::integral_constant<int, 9>{}); break;
    case 10: f(std::integral_constant<int, 10>{}); break;
    case 12: f(std::integral_constant<int, 12>{}); break;
    case 14: f(std::integral_constant<int, 14>{}); break;
    case 16: f(std::integral_constant<int, 16>{}); break;
    case 24: f(std::integral_constant<int, 24>{}); break;
    default: f(std::integral_constant<int, 0>{}); break;
  }
}

static const dim3 kBlock2d(32, 8);
static dim3 blocks_for(int width, int per_block_x, int height, int per_block_y) {
  return dim3((width + per_block_x - 1) / per_block_x, (height + per_block_y - 1) / per_block_y);
}

static CrtTables begin_ozaki2_v2(int K, int s) {
  if (K > 131071 || s < 1 || s > kMaxModuli) {
    fprintf(stderr, "ozaki2_v2: K=%d s=%d outside certified range (K<=131071, 1<=s<=%d)\n",
            K, s, kMaxModuli);
    exit(1);
  }
  const CrtTables T = build_crt_tables(s);
  upload_crt_tables(T);
  return T;
}

// The second operand of the products: residues of N rows of length K, its scales,
// and the original entries at b[k * along_k + n * along_n].
struct SecondOperand {
  const int8_t *residues;
  const int *shift;
  const double *b;
  size_t along_k;
  size_t along_n;
};

// Residues to C, tile by tile. Every tile takes one batched INT8 product for all
// moduli and one reconstruction.
static void run_ozaki2_v2_tiles(blasHandle_t handle, const double *dA, const int *d_alpha,
                                const int8_t *dA_mod, const SecondOperand &op,
                                int32_t *dC_mod, int M, int N, int K, int s, int lower_only,
                                int round_mode, const double *d_na, const double *d_ea,
                                const double *d_nb, const double *d_eb,
                                double *dC_hi, double *dC_lo) {
  const int pitch = residue_pitch(K);
  const long long planeA = static_cast<long long>(padded_rows(M)) * pitch;
  const long long planeB = static_cast<long long>(padded_rows(N)) * pitch;
  const int32_t one = 1, zero = 0;
  for (int row = 0; row < M; row += kTileRows) {
    const int rows = std::min(kTileRows, M - row);
    const int width = lower_only ? std::min(N, row + rows) : N;
    for (int col = 0; col < width; col += kTileCols) {
      const Tile tile = {row, col, rows, std::min(kTileCols, width - col)};
      const int8_t *a = dA_mod + static_cast<size_t>(row) * pitch;
      const int8_t *b = op.residues + static_cast<size_t>(col) * pitch;
      const int m = padded_rows(tile.rows);
      const int n = padded_rows(tile.cols);
      const long long planeC = static_cast<long long>(m) * n;
#ifdef RGSM_HIP
      BLAS_CHECK(hipblasGemmStridedBatchedEx(
          handle, HIPBLAS_OP_T, HIPBLAS_OP_N, n, m, pitch, &one,
          b, HIP_R_8I, pitch, planeB, a, HIP_R_8I, pitch, planeA, &zero,
          dC_mod, HIP_R_32I, n, planeC, s, HIPBLAS_COMPUTE_32I, HIPBLAS_GEMM_DEFAULT));
#else
      BLAS_CHECK(cublasGemmStridedBatchedEx(
          handle, CUBLAS_OP_T, CUBLAS_OP_N, n, m, pitch, &one,
          b, CUDA_R_8I, pitch, planeB, a, CUDA_R_8I, pitch, planeA, &zero,
          dC_mod, CUDA_R_32I, n, planeC, s, CUBLAS_COMPUTE_32I, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
#endif
      with_moduli(s, [&](auto tag) {
        reconstruct_kernel<decltype(tag)::value><<<blocks_for(tile.cols, 32, tile.rows, 8), kBlock2d>>>(
            dC_mod, d_alpha, op.shift, tile, N, K, s, lower_only, dA, op.b, op.along_k, op.along_n,
            round_mode, d_na, d_ea, d_nb, d_eb, dC_hi, dC_lo);
      });
    }
  }
}

// C = A B with A (M x K), B (K x N) and C (M x N) in row-major order.
// dA_mod and dBT_mod hold residue_bytes(M, K, s) and residue_bytes(N, K, s) bytes,
// dC_mod holds sum_bytes(M, N, s).
static void run_ozaki2_v2_gemm(blasHandle_t handle, const double *dA, const double *dB,
                               double *dC_hi, double *dC_lo, int M, int N, int K,
                               int s, int use_cs_l2,
                               int *d_alpha, int *d_beta,
                               int8_t *dA_mod, int8_t *dBT_mod, int32_t *dC_mod,
                               double *d_cs_A = nullptr, double *d_cs_B = nullptr,
                               int round_mode = RGSM_ROUND_RN,
                               int *d_dr_A = nullptr, int *d_dr_B = nullptr,
                               double *d_na = nullptr, double *d_ea = nullptr,
                               double *d_nb = nullptr, double *d_eb = nullptr) {
  const CrtTables T = begin_ozaki2_v2(K, s);
  compute_scales_A_kernel<<<M, 256>>>(dA, M, K, T.log2_P, use_cs_l2, d_alpha, d_cs_A, d_dr_A);
  compute_scales_B_kernel<<<(N + 31) / 32, kBlock2d>>>(dB, K, N, T.log2_P, use_cs_l2, d_beta, d_cs_B, d_dr_B);
  if (round_mode == RGSM_ROUND_INTERVAL && d_na && d_ea && d_nb && d_eb) {
    compute_quant_err_A_kernel<<<(M + 255) / 256, 256>>>(dA, d_alpha, M, K, d_na, d_ea);
    compute_quant_err_B_kernel<<<(N + 255) / 256, 256>>>(dB, d_beta, K, N, d_nb, d_eb);
  }
  with_moduli(s, [&](auto tag) {
    constexpr int S = decltype(tag)::value;
    quantize_A_v2_kernel<S><<<blocks_for(K, 128, padded_rows(M), 8), kBlock2d>>>(dA, d_alpha, M, K, s, dA_mod);
    quantize_BT_v2_kernel<S><<<blocks_for(N, 32, K, 64), kBlock2d>>>(dB, d_beta, K, N, s, dBT_mod);
  });
  const SecondOperand op = {dBT_mod, d_beta, dB, static_cast<size_t>(N), 1};
  run_ozaki2_v2_tiles(handle, dA, d_alpha, dA_mod, op, dC_mod, M, N, K, s, 0, round_mode,
                      d_na, d_ea, d_nb, d_eb, dC_hi, dC_lo);
}

// The lower triangle of C = A A^T with A (N x K) and C (N x N) in row-major order.
// The entries above the diagonal are not written. A is scaled and quantized once,
// and only tiles that touch the lower triangle are computed. The scale of a row
// serves both factors, so C(i, j) has the bits of the gemm whose column scales
// are the row scales.
static void run_ozaki2_v2_syrk(blasHandle_t handle, const double *dA, double *dC_hi, double *dC_lo,
                               int N, int K, int s, int use_cs_l2, int *d_alpha,
                               int8_t *dA_mod, int32_t *dC_mod, int round_mode = RGSM_ROUND_RN) {
  const CrtTables T = begin_ozaki2_v2(K, s);
  compute_scales_A_kernel<<<N, 256>>>(dA, N, K, T.log2_P, use_cs_l2, d_alpha, nullptr, nullptr);
  with_moduli(s, [&](auto tag) {
    quantize_A_v2_kernel<decltype(tag)::value><<<blocks_for(K, 128, padded_rows(N), 8), kBlock2d>>>(
        dA, d_alpha, N, K, s, dA_mod);
  });
  const SecondOperand op = {dA_mod, d_alpha, dA, 1, static_cast<size_t>(K)};
  run_ozaki2_v2_tiles(handle, dA, d_alpha, dA_mod, op, dC_mod, N, N, K, s, 1, round_mode,
                      nullptr, nullptr, nullptr, nullptr, dC_hi, dC_lo);
}

static void run_ozaki2_v2_hybrid_split_gemm(blasHandle_t handle, const double *dA, const double *dB,
                                            double *dC_hi, double *dC_lo, int M, int N, int K,
                                            int s, int use_cs_l2,
                                            int *d_alpha, int *d_beta,
                                            int8_t *dA_mod, int8_t *dBT_mod, int32_t *dC_mod) {
  CrtTables T = build_crt_tables(s);
  int th = 256;
  size_t totA = static_cast<size_t>(M) * K;
  size_t totB = static_cast<size_t>(K) * N;
  size_t totC = static_cast<size_t>(M) * N;

  double *dA_hi, *dA_lo, *dB_hi, *dB_lo, *dT_hi, *dT_lo;
  GPU_CHECK(gpuMalloc(&dA_hi, totA * sizeof(double)));
  GPU_CHECK(gpuMalloc(&dA_lo, totA * sizeof(double)));
  GPU_CHECK(gpuMalloc(&dB_hi, totB * sizeof(double)));
  GPU_CHECK(gpuMalloc(&dB_lo, totB * sizeof(double)));
  GPU_CHECK(gpuMalloc(&dT_hi, totC * sizeof(double)));
  GPU_CHECK(gpuMalloc(&dT_lo, totC * sizeof(double)));

  compute_scales_A_kernel<<<M, th>>>(dA, M, K, T.log2_P, use_cs_l2, d_alpha, nullptr, nullptr);
  compute_scales_B_kernel<<<(N + 31) / 32, kBlock2d>>>(dB, K, N, T.log2_P, use_cs_l2, d_beta, nullptr, nullptr);
  split_A_high_low_kernel<<<(totA + th - 1) / th, th>>>(dA, d_alpha, M, K, 4, dA_hi, dA_lo);
  split_B_high_low_kernel<<<(totB + th - 1) / th, th>>>(dB, d_beta, K, N, 4, dB_hi, dB_lo);

  run_ozaki2_v2_gemm(handle, dA_hi, dB_hi, dC_hi, dC_lo, M, N, K, s, use_cs_l2, d_alpha, d_beta, dA_mod, dBT_mod, dC_mod);
  run_ozaki2_v2_gemm(handle, dA_hi, dB_lo, dT_hi, dT_lo, M, N, K, s, use_cs_l2, d_alpha, d_beta, dA_mod, dBT_mod, dC_mod);
  dd_accum_inplace_kernel<<<(totC + th - 1) / th, th>>>(dC_hi, dC_lo, dT_hi, dT_lo, totC);
  run_ozaki2_v2_gemm(handle, dA_lo, dB_hi, dT_hi, dT_lo, M, N, K, s, use_cs_l2, d_alpha, d_beta, dA_mod, dBT_mod, dC_mod);
  dd_accum_inplace_kernel<<<(totC + th - 1) / th, th>>>(dC_hi, dC_lo, dT_hi, dT_lo, totC);
  run_ozaki2_v2_gemm(handle, dA_lo, dB_lo, dT_hi, dT_lo, M, N, K, s, use_cs_l2, d_alpha, d_beta, dA_mod, dBT_mod, dC_mod);
  dd_accum_inplace_kernel<<<(totC + th - 1) / th, th>>>(dC_hi, dC_lo, dT_hi, dT_lo, totC);

  GPU_CHECK(gpuFree(dA_hi)); GPU_CHECK(gpuFree(dA_lo));
  GPU_CHECK(gpuFree(dB_hi)); GPU_CHECK(gpuFree(dB_lo));
  GPU_CHECK(gpuFree(dT_hi)); GPU_CHECK(gpuFree(dT_lo));
}

static void run_native_dgemm(blasHandle_t handle, const double *dA, const double *dB,
                             double *dC, int M, int N, int K) {
  double one = 1.0, zero = 0.0;
#ifdef RGSM_HIP
  BLAS_CHECK(hipblasDgemm(handle, HIPBLAS_OP_N, HIPBLAS_OP_N,
                          N, M, K, &one, dB, N, dA, K, &zero, dC, N));
#else
  BLAS_CHECK(cublasDgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N,
                         N, M, K, &one, dB, N, dA, K, &zero, dC, N));
#endif
}

// The product in double-double arithmetic, as a reference for time and bits.
__global__ void naive_dd_gemm_tile_kernel(const double *__restrict__ A,
                                          const double *__restrict__ B,
                                          double *__restrict__ C_hi,
                                          double *__restrict__ C_lo,
                                          int M, int N, int K) {
  int row = blockIdx.y * blockDim.y + threadIdx.y;
  int col = blockIdx.x * blockDim.x + threadIdx.x;
  if (row >= M || col >= N) return;
  DD acc = {0.0, 0.0};
  const double *rp = A + static_cast<size_t>(row) * K;
  for (int k = 0; k < K; ++k) {
    DD p = two_prod(rp[k], B[static_cast<size_t>(k) * N + col]);
    acc = dd_add(acc, p);
  }
  C_hi[static_cast<size_t>(row) * N + col] = acc.hi;
  C_lo[static_cast<size_t>(row) * N + col] = acc.lo;
}

// Exact sums on the host, in 67 limbs of 32 bits.
static constexpr int REPRO_LIMBS = 67;
struct HostReproAcc { int64_t limbs[REPRO_LIMBS]; };
static inline void repro_zero(HostReproAcc &a) { std::memset(a.limbs, 0, sizeof(a.limbs)); }
static inline void repro_add(HostReproAcc &acc, double x) {
  uint64_t bits; std::memcpy(&bits, &x, 8);
  int64_t sign = (bits >> 63) ? -1 : 1;
  uint64_t exp_raw = (bits >> 52) & 0x7FFULL;
  uint64_t frac = bits & 0x000FFFFFFFFFFFFFULL;
  if (exp_raw == 0x7FFULL || (exp_raw == 0 && frac == 0)) return;
  int32_t e = (exp_raw == 0) ? -1074 : (static_cast<int32_t>(exp_raw) - 1075);
  uint64_t m = (exp_raw == 0) ? frac : (frac | (1ULL << 52));
  int32_t bp = e + 1074;
  int32_t li = bp >> 5;
  int32_t sh = bp & 31;
  uint64_t lo = (m << sh) & 0xFFFFFFFFULL;
  uint64_t mid = (m >> (32 - sh)) & 0xFFFFFFFFULL;
  uint64_t hi = (sh > 11) ? (m >> (64 - sh)) : 0ULL;
  acc.limbs[li] += sign * static_cast<int64_t>(lo);
  if (li + 1 < REPRO_LIMBS) acc.limbs[li + 1] += sign * static_cast<int64_t>(mid);
  if (hi && li + 2 < REPRO_LIMBS) acc.limbs[li + 2] += sign * static_cast<int64_t>(hi);
}
static inline void repro_add_prod(HostReproAcc &acc, double a, double b) {
  DD p = two_prod(a, b);
  repro_add(acc, p.hi);
  repro_add(acc, p.lo);
}
static double repro_finalize(const HostReproAcc &in) {
  int64_t w[REPRO_LIMBS];
  for (int i = 0; i < REPRO_LIMBS; ++i) w[i] = in.limbs[i];
  for (int i = 0; i < REPRO_LIMBS - 1; ++i) {
    int64_t c = w[i] >> 32; w[i] &= 0xFFFFFFFFLL; w[i + 1] += c;
  }
  bool neg = (w[REPRO_LIMBS - 1] < 0);
  uint32_t mag[REPRO_LIMBS];
  if (!neg) {
    for (int i = 0; i < REPRO_LIMBS; ++i) mag[i] = static_cast<uint32_t>(w[i]);
  } else {
    uint64_t borrow = 0;
    for (int i = 0; i < REPRO_LIMBS; ++i) {
      int64_t v = -w[i] - static_cast<int64_t>(borrow);
      if (v < 0) { int64_t b = ((-v) + 0xFFFFFFFFLL) >> 32; v += b << 32; borrow = b; }
      else borrow = 0;
      mag[i] = static_cast<uint32_t>(v & 0xFFFFFFFFLL);
    }
  }
  int top = REPRO_LIMBS - 1;
  while (top >= 0 && mag[top] == 0) --top;
  if (top < 0) return 0.0;
  int msb = top * 32 + (31 - __builtin_clz(mag[top]));
  int uexp = msb - 1074;
  if (uexp > 1023) return neg ? -INFINITY : INFINITY;
  if (msb < 52) {
    uint64_t sig = 0;
    for (int i = 0; i <= top && i < 3; ++i) sig |= static_cast<uint64_t>(mag[i]) << (i * 32);
    uint64_t bits = (neg ? (1ULL << 63) : 0ULL) | (sig & 0x000FFFFFFFFFFFFFULL);
    double out; std::memcpy(&out, &bits, 8); return out;
  }
  int sh = msb - 52;
  auto gb = [&](int pos) -> uint64_t {
    if (pos < 0 || pos >= REPRO_LIMBS * 32) return 0ULL;
    return (mag[pos >> 5] >> (pos & 31)) & 1ULL;
  };
  uint64_t sig = 0;
  for (int b = 52; b >= 0; --b) sig = (sig << 1) | gb(sh + b);
  uint64_t g = gb(sh - 1), st = 0;
  for (int pos = sh - 2; pos >= 0; --pos) if (gb(pos)) { st = 1; break; }
  if (g && (st || (sig & 1ULL))) {
    ++sig;
    if (sig == (1ULL << 53)) { sig >>= 1; ++uexp; }
  }
  if (uexp > 1023) return neg ? -INFINITY : INFINITY;
  uint64_t bits = (neg ? (1ULL << 63) : 0ULL) | (static_cast<uint64_t>(uexp + 1023) << 52) | (sig & 0x000FFFFFFFFFFFFFULL);
  double out; std::memcpy(&out, &bits, 8); return out;
}

// ============================================================================
// 7. Exact comparison on the host
// ============================================================================

// Entry k of row i of a test matrix.
static double test_entry(int kind, int i, int k, uint64_t random) {
  const double unit = static_cast<double>(static_cast<int64_t>(random >> 11) - (1LL << 52)) * 0x1p-52;
  const int digit = static_cast<int>(random % 1009);
  switch (kind) {
    case 0: return unit;                                            // multiples of 2^-52
    case 1: return std::ldexp(unit, digit % 81 - 40);               // entries of any size
    case 2: return std::ldexp(unit, (i % 5 - 2) * 300 + digit % 9); // rows of any size
    case 3: return std::ldexp(unit, -1040 - digit % 34);            // subnormal numbers
    case 4: return std::ldexp(1.0, -988 + digit % 10);              // near the binary64 norms
    case 5:                                                         // zeros of both signs, some rows begin with 70
      if (digit % 7 || (i % 3 && k < 70)) return digit % 2 ? 0.0 : -0.0;
      return std::ldexp(unit, i % 3 == 2 ? -200 : 0);
    case 6: return digit % 2 ? 1.0 : -1.0;                          // norms at powers of two
    case 7: return std::ldexp(unit, 512 + digit % 2);               // products that overflow
    default:                                                        // NaN and infinities
      return digit > 2 ? unit : (digit == 0 ? NAN : (digit == 1 ? INFINITY : -INFINITY));
  }
}

static bool same_value(double x, double y) {
  return ozaki2_host::bits_of(x) == ozaki2_host::bits_of(y) || (std::isnan(x) && std::isnan(y));
}

template <class T>
struct DeviceArray {
  T *data = nullptr;
  size_t n;
  explicit DeviceArray(size_t count) : n(count) { GPU_CHECK(gpuMalloc(&data, n * sizeof(T))); }
  DeviceArray(const DeviceArray &) = delete;
  DeviceArray &operator=(const DeviceArray &) = delete;
  ~DeviceArray() { gpuFree(data); }
  void set(const std::vector<T> &x) {
    GPU_CHECK(gpuMemcpy(data, x.data(), x.size() * sizeof(T), gpuMemcpyHostToDevice));
  }
  std::vector<T> get() const {
    std::vector<T> x(n);
    GPU_CHECK(gpuMemcpy(x.data(), data, n * sizeof(T), gpuMemcpyDeviceToHost));
    return x;
  }
};

// Compares scales and products with exact integers on the host, for shapes at the edges
// of words, blocks and tiles. Returns the number of values that differ.
static long verify(blasHandle_t handle) {
  using ozaki2_host::i128;
  using ozaki2_host::quantize;
  using ozaki2_host::round_scaled;
  using ozaki2_host::scale_shift;
  long compared = 0, differ = 0;
  const auto check = [&](double got, double want, const char *what, int kind, int s, int i, int j) {
    ++compared;
    if (same_value(got, want)) return;
    if (differ++ < 10) {
      std::fprintf(stderr, "%s, matrix %d, s = %d, entry (%d, %d): %a instead of %a\n", what, kind, s, i, j, got, want);
    }
  };
  const struct { int M, N, K; } shapes[] = {
      {1, 1, 1}, {7, 5, 3}, {96, 96, 96}, {33, 65, 129}, {64, 64, 1000}, {20, 48, 257}, {1, 33, 4099},
      {300, 1, 2050}, {kTileRows + 2, kTileCols + 6, 65}};
  for (const auto &shape : shapes) {
    const int M = shape.M, N = shape.N, K = shape.K, L = std::max(M, N);
    const size_t entries = static_cast<size_t>(L) * L;
    std::vector<double> A(static_cast<size_t>(M) * K), B(static_cast<size_t>(N) * K), BT(B.size());
    DeviceArray<double> dA(A.size()), dB(B.size()), dC(entries), dD(entries);
    DeviceArray<int> d_alpha(L), d_beta(N);
    DeviceArray<int8_t> dA_mod(residue_bytes(M, K, kMaxModuli)), dB_mod(residue_bytes(N, K, kMaxModuli));
    DeviceArray<int32_t> dC_mod(sum_bytes(L, L, kMaxModuli) / sizeof(int32_t));
    for (int kind = 0; kind <= 8; ++kind) {
      uint64_t rng = 0x9E3779B97F4A7C15ULL + static_cast<uint64_t>(kind);
      const auto next = [&rng] { rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17; return rng; };
      for (int i = 0; i < M; ++i) {
        for (int k = 0; k < K; ++k) A[static_cast<size_t>(i) * K + k] = test_entry(kind, i, k, next());
      }
      for (int j = 0; j < N; ++j) {
        for (int k = 0; k < K; ++k) {
          // Subnormal rows meet subnormal columns, and columns that make normal products.
          const double b = std::ldexp(test_entry(kind, j, k, next()), kind == 3 && j % 2 ? 1060 : 0);
          BT[static_cast<size_t>(j) * K + k] = B[static_cast<size_t>(k) * N + j] = b;
        }
      }
      dA.set(A);
      dB.set(B);

      for (int s = 8; s <= 16; ++s) {
        const double log2_P = ozaki2_host::Tables(s).log2_P;
        // Row i of X and row j of Y, multiplied exactly and rounded once.
        std::vector<int64_t> qx(A.size()), qy(B.size());
        const auto exact = [&](const double *x, const double *y, const int64_t *p, const int64_t *q,
                               int a, int b, int direction) {
          if (a == kScaleNonFinite || b == kScaleNonFinite) {
            double sum = 0.0;
            for (int k = 0; k < K; ++k) sum = d_add_rn(sum, d_mul_rn(x[k], y[k]));
            return sum;
          }
          i128 sum = 0;
          for (int k = 0; k < K; ++k) sum += static_cast<i128>(p[k]) * q[k];
          return round_scaled(sum, a + b, direction == 2 ? (sum < 0 ? 1 : -1) : direction);
        };
        const auto quantized = [K](const std::vector<double> &x, const std::vector<int> &shift, int rows,
                                   std::vector<int64_t> &q) {
          for (int i = 0; i < rows; ++i) {
            const size_t row = static_cast<size_t>(i) * K;
            quantize(&x[row], K, shift[i], &q[row]);
          }
        };

        for (int l2 = 0; l2 < 2; ++l2) {
          const struct { int mode, direction; const char *name; } roundings[] = {
              {RGSM_ROUND_RN, 0, "gemm"}, {RGSM_ROUND_RD, -1, "gemm down"},
              {RGSM_ROUND_RU, 1, "gemm up"}, {RGSM_ROUND_RZ, 2, "gemm to zero"}};
          for (const auto &rounding : roundings) {
            if (rounding.mode != RGSM_ROUND_RN && (!l2 || M > kTileRows)) continue;
            run_ozaki2_v2_gemm(handle, dA.data, dB.data, dC.data, nullptr, M, N, K, s, l2, d_alpha.data,
                               d_beta.data, dA_mod.data, dB_mod.data, dC_mod.data, nullptr, nullptr, rounding.mode);
            GPU_CHECK(gpuDeviceSynchronize());
            const std::vector<double> C = dC.get();
            const std::vector<int> alpha = d_alpha.get(), beta = d_beta.get();
            quantized(A, alpha, M, qx);
            quantized(BT, beta, N, qy);
            for (int i = 0; i < M; ++i) {
              const size_t x = static_cast<size_t>(i) * K;
              if (l2) check(alpha[i], scale_shift<256>(&A[x], K, log2_P), "scale of a row", kind, s, i, 0);
              for (int j = 0; j < N; ++j) {
                const size_t y = static_cast<size_t>(j) * K;
                check(C[static_cast<size_t>(i) * N + j],
                      exact(&A[x], &BT[y], &qx[x], &qy[y], alpha[i], beta[j], rounding.direction),
                      rounding.name, kind, s, i, j);
              }
            }
            for (int j = 0; j < N && l2; ++j) {
              check(beta[j], scale_shift<1>(&BT[static_cast<size_t>(j) * K], K, log2_P), "scale of a column", kind, s, 0, j);
            }
          }
        }

        // The lower triangle of A A^T. Entries above the diagonal keep their value.
        dC.set(std::vector<double>(entries, 7.0));
        run_ozaki2_v2_syrk(handle, dA.data, dC.data, nullptr, M, K, s, 1, d_alpha.data, dA_mod.data, dC_mod.data);
        GPU_CHECK(gpuDeviceSynchronize());
        const std::vector<double> C = dC.get();
        const std::vector<int> alpha = d_alpha.get();
        quantized(A, alpha, M, qx);
        for (int i = 0; i < M; ++i) {
          for (int j = 0; j < M; ++j) {
            const size_t x = static_cast<size_t>(i) * K, y = static_cast<size_t>(j) * K;
            const double want = j > i ? 7.0 : exact(&A[x], &A[y], &qx[x], &qx[y], alpha[i], alpha[j], 0);
            check(C[static_cast<size_t>(i) * M + j], want, "syrk", kind, s, i, j);
          }
        }
      }

      // With s > 16 the integers hold every bit of these entries, so the double-double
      // result is the exact sum rounded to two binary64 numbers.
      if (kind != 0) continue;
      for (int s : {17, 20, 24}) {
        run_ozaki2_v2_gemm(handle, dA.data, dB.data, dC.data, dD.data, M, N, K, s, 1, d_alpha.data,
                           d_beta.data, dA_mod.data, dB_mod.data, dC_mod.data);
        GPU_CHECK(gpuDeviceSynchronize());
        const std::vector<double> hi = dC.get(), lo = dD.get();
        for (int i = 0; i < M; ++i) {
          for (int j = 0; j < N; ++j) {
            HostReproAcc acc;
            repro_zero(acc);
            for (int k = 0; k < K; ++k) {
              repro_add_prod(acc, A[static_cast<size_t>(i) * K + k], BT[static_cast<size_t>(j) * K + k]);
            }
            const double want = repro_finalize(acc);
            repro_add(acc, -want);
            check(hi[static_cast<size_t>(i) * N + j], want, "high part", kind, s, i, j);
            check(lo[static_cast<size_t>(i) * N + j], repro_finalize(acc), "low part", kind, s, i, j);
          }
        }
      }
    }
  }
  std::printf("{\"verify\": true, \"compared\": %ld, \"differ\": %ld}\n", compared, differ);
  return differ;
}

int main(int argc, char **argv) {
  gpuDeviceProp prop;
  GPU_CHECK(gpuGetDeviceProperties(&prop, 0));
  blasHandle_t handle;
  BLAS_CHECK(blasCreate(&handle));
  gpuEvent_t ev0, ev1;
  GPU_CHECK(gpuEventCreate(&ev0));
  GPU_CHECK(gpuEventCreate(&ev1));

  if (argc >= 5 && std::strcmp(argv[1], "--sustained") == 0) {
    int N = std::atoi(argv[2]);
    bool is_native = (std::strcmp(argv[3], "native") == 0);
    int s = is_native ? 0 : std::atoi(argv[3]);
    int iters = std::atoi(argv[4]);
    size_t elems = static_cast<size_t>(N) * N;
    std::vector<double> hA(elems, 0.37), hB(elems, -0.41);
    double *dA, *dB, *dC;
    int *d_alpha = nullptr, *d_beta = nullptr;
    int8_t *dA_mod = nullptr, *dBT_mod = nullptr;
    int32_t *dC_mod = nullptr;
    GPU_CHECK(gpuMalloc(&dA, elems * sizeof(double)));
    GPU_CHECK(gpuMalloc(&dB, elems * sizeof(double)));
    GPU_CHECK(gpuMalloc(&dC, elems * sizeof(double)));
    GPU_CHECK(gpuMemcpy(dA, hA.data(), elems * sizeof(double), gpuMemcpyHostToDevice));
    GPU_CHECK(gpuMemcpy(dB, hB.data(), elems * sizeof(double), gpuMemcpyHostToDevice));
    if (!is_native) {
      GPU_CHECK(gpuMalloc(&d_alpha, N * sizeof(int)));
      GPU_CHECK(gpuMalloc(&d_beta, N * sizeof(int)));
      GPU_CHECK(gpuMalloc(&dA_mod, residue_bytes(N, N, s)));
      GPU_CHECK(gpuMalloc(&dBT_mod, residue_bytes(N, N, s)));
      GPU_CHECK(gpuMalloc(&dC_mod, sum_bytes(N, N, s)));
      run_ozaki2_v2_gemm(handle, dA, dB, dC, nullptr, N, N, N, s, 1, d_alpha, d_beta, dA_mod, dBT_mod, dC_mod);
    } else {
      run_native_dgemm(handle, dA, dB, dC, N, N, N);
    }
    GPU_CHECK(gpuDeviceSynchronize());
    GPU_CHECK(gpuEventRecord(ev0));
    for (int it = 0; it < iters; ++it) {
      if (is_native) run_native_dgemm(handle, dA, dB, dC, N, N, N);
      else run_ozaki2_v2_gemm(handle, dA, dB, dC, nullptr, N, N, N, s, 1, d_alpha, d_beta, dA_mod, dBT_mod, dC_mod);
    }
    GPU_CHECK(gpuEventRecord(ev1));
    GPU_CHECK(gpuEventSynchronize(ev1));
    float ms = 0.0f;
    GPU_CHECK(gpuEventElapsedTime(&ms, ev0, ev1));
    double sec = ms * 1e-3;
    double tot_tflops = 2.0 * static_cast<double>(N) * N * N * iters * 1e-12;
    std::printf("{\"mode\":\"%s\",\"N\":%d,\"iters\":%d,\"sec\":%.4f,\"tflops\":%.3f}\n",
                argv[3], N, iters, sec, tot_tflops / sec);
    return 0;
  }

  if (argc >= 2 && std::strcmp(argv[1], "--verify") == 0) return verify(handle) ? 1 : 0;

  bool all_ok = true;
  double mem_gb = static_cast<double>(prop.totalGlobalMem) / (1024.0 * 1024.0 * 1024.0);
  std::printf("{\n");
  std::printf("  \"version\": \"ozaki2_v2\",\n");
  std::printf("  \"backend\": \"%s\",\n", GPU_BACKEND_NAME);
  std::printf("  \"gpu_name\": \"%s\",\n", prop.name);
  std::printf("  \"sm_count\": %d,\n", prop.multiProcessorCount);
  std::printf("  \"mem_gb\": %.2f,\n", mem_gb);

  // Random matrices: times against the binary64 product of the BLAS, and digests.
  std::vector<int> sizes = {1024, 2048, 4096};
  if (mem_gb >= 10.5) sizes.push_back(8192);
  std::vector<int> moduli_list = {10, 12, 14, 16};

  std::printf("  \"gemm\": [\n");
  bool first = true;
  for (int N : sizes) {
    size_t elems = static_cast<size_t>(N) * N;
    std::vector<double> hA(elems), hB(elems), hC_ref(elems), hC_oz(elems);
    uint64_t rng = 0x9E3779B97F4A7C15ULL ^ static_cast<uint64_t>(N);
    auto next_u = [&]() -> double {
      rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17;
      return static_cast<double>(static_cast<int64_t>(rng >> 11) - (1LL << 52)) * 0x1p-52;
    };
    for (size_t i = 0; i < elems; ++i) { hA[i] = next_u(); hB[i] = next_u(); }

    double *dA, *dB, *dC_ref, *dC_oz;
    int *d_alpha, *d_beta;
    int8_t *dA_mod, *dBT_mod;
    int32_t *dC_mod;
    GPU_CHECK(gpuMalloc(&dA, elems * sizeof(double)));
    GPU_CHECK(gpuMalloc(&dB, elems * sizeof(double)));
    GPU_CHECK(gpuMalloc(&dC_ref, elems * sizeof(double)));
    GPU_CHECK(gpuMalloc(&dC_oz, elems * sizeof(double)));
    GPU_CHECK(gpuMalloc(&d_alpha, N * sizeof(int)));
    GPU_CHECK(gpuMalloc(&d_beta, N * sizeof(int)));
    GPU_CHECK(gpuMalloc(&dA_mod, residue_bytes(N, N, 16)));
    GPU_CHECK(gpuMalloc(&dBT_mod, residue_bytes(N, N, 16)));
    GPU_CHECK(gpuMalloc(&dC_mod, sum_bytes(N, N, 16)));
    GPU_CHECK(gpuMemcpy(dA, hA.data(), elems * sizeof(double), gpuMemcpyHostToDevice));
    GPU_CHECK(gpuMemcpy(dB, hB.data(), elems * sizeof(double), gpuMemcpyHostToDevice));

    int reps = (N <= 2048) ? 10 : ((N == 4096) ? 6 : 4);
    run_native_dgemm(handle, dA, dB, dC_ref, N, N, N);
    GPU_CHECK(gpuDeviceSynchronize());
    GPU_CHECK(gpuEventRecord(ev0));
    for (int r = 0; r < reps; ++r) run_native_dgemm(handle, dA, dB, dC_ref, N, N, N);
    GPU_CHECK(gpuEventRecord(ev1));
    GPU_CHECK(gpuEventSynchronize(ev1));
    float ref_ms_tot = 0.0f;
    GPU_CHECK(gpuEventElapsedTime(&ref_ms_tot, ev0, ev1));
    double ms_ref = ref_ms_tot / reps;
    double flops = 2.0 * static_cast<double>(N) * N * N;
    double tflops_ref = (flops / (ms_ref * 1e-3)) * 1e-12;
    GPU_CHECK(gpuMemcpy(hC_ref.data(), dC_ref, elems * sizeof(double), gpuMemcpyDeviceToHost));

    for (int s : moduli_list) {
      run_ozaki2_v2_gemm(handle, dA, dB, dC_oz, nullptr, N, N, N, s, 1,
                         d_alpha, d_beta, dA_mod, dBT_mod, dC_mod);
      GPU_CHECK(gpuDeviceSynchronize());
      GPU_CHECK(gpuEventRecord(ev0));
      for (int r = 0; r < reps; ++r) {
        run_ozaki2_v2_gemm(handle, dA, dB, dC_oz, nullptr, N, N, N, s, 1,
                           d_alpha, d_beta, dA_mod, dBT_mod, dC_mod);
      }
      GPU_CHECK(gpuEventRecord(ev1));
      GPU_CHECK(gpuEventSynchronize(ev1));
      float oz_ms_tot = 0.0f;
      GPU_CHECK(gpuEventElapsedTime(&oz_ms_tot, ev0, ev1));
      double ms_oz = oz_ms_tot / reps;
      double tflops_oz = (flops / (ms_oz * 1e-3)) * 1e-12;
      GPU_CHECK(gpuMemcpy(hC_oz.data(), dC_oz, elems * sizeof(double), gpuMemcpyDeviceToHost));

      double err_sq = 0.0, ref_sq = 0.0;
      for (size_t i = 0; i < elems; ++i) {
        double d = hC_oz[i] - hC_ref[i];
        err_sq += d * d;
        ref_sq += hC_ref[i] * hC_ref[i];
      }
      double rel_frob = std::sqrt(err_sq / ref_sq);
      const uint64_t digest = ozaki2_host::digest(hC_oz.data(), elems);
      const bool digest_ok = ozaki2_host::known_digest(N, s, digest);
      all_ok = all_ok && digest_ok;
      if (!first) std::printf(",\n");
      first = false;
      std::printf(
          "    {\"N\": %d, \"s\": %d, \"native_ms\": %.3f, \"native_tflops\": %.3f, "
          "\"ozaki2_ms\": %.3f, \"ozaki2_tflops\": %.3f, \"speedup\": %.3f, "
          "\"rel_frob_err\": %.3e, \"digest_hex\": \"0x%016llx\", \"digest_ok\": %s}",
          N, s, ms_ref, tflops_ref, ms_oz, tflops_oz, tflops_oz / tflops_ref,
          rel_frob, static_cast<unsigned long long>(digest), digest_ok ? "true" : "false");
    }
    GPU_CHECK(gpuFree(dA)); GPU_CHECK(gpuFree(dB));
    GPU_CHECK(gpuFree(dC_ref)); GPU_CHECK(gpuFree(dC_oz));
    GPU_CHECK(gpuFree(d_alpha)); GPU_CHECK(gpuFree(d_beta));
    GPU_CHECK(gpuFree(dA_mod)); GPU_CHECK(gpuFree(dBT_mod)); GPU_CHECK(gpuFree(dC_mod));
  }
  std::printf("\n  ],\n");

  // A kernel matrix exp(-(i - j)^2 / 18) with few large entries in each row: scales from
  // the largest entry against scales from the norm.
  {
    const int N = 2048;
    size_t elems = static_cast<size_t>(N) * N;
    std::vector<double> hK(elems), hC_ref(elems), hC_linf(elems), hC_cs(elems);
    for (int i = 0; i < N; ++i) {
      for (int j = 0; j < N; ++j) {
        double d = static_cast<double>(i - j);
        hK[static_cast<size_t>(i) * N + j] = std::exp(-(d * d) / 18.0);
      }
    }
    double *dK, *dC_ref, *dC_oz, *d_gainA, *d_gainB;
    int *d_alpha, *d_beta;
    int8_t *dA_mod, *dBT_mod;
    int32_t *dC_mod;
    GPU_CHECK(gpuMalloc(&dK, elems * sizeof(double)));
    GPU_CHECK(gpuMalloc(&dC_ref, elems * sizeof(double)));
    GPU_CHECK(gpuMalloc(&dC_oz, elems * sizeof(double)));
    GPU_CHECK(gpuMalloc(&d_gainA, N * sizeof(double)));
    GPU_CHECK(gpuMalloc(&d_gainB, N * sizeof(double)));
    GPU_CHECK(gpuMalloc(&d_alpha, N * sizeof(int)));
    GPU_CHECK(gpuMalloc(&d_beta, N * sizeof(int)));
    GPU_CHECK(gpuMalloc(&dA_mod, residue_bytes(N, N, 16)));
    GPU_CHECK(gpuMalloc(&dBT_mod, residue_bytes(N, N, 16)));
    GPU_CHECK(gpuMalloc(&dC_mod, sum_bytes(N, N, 16)));
    GPU_CHECK(gpuMemcpy(dK, hK.data(), elems * sizeof(double), gpuMemcpyHostToDevice));
    run_native_dgemm(handle, dK, dK, dC_ref, N, N, N);
    GPU_CHECK(gpuMemcpy(hC_ref.data(), dC_ref, elems * sizeof(double), gpuMemcpyDeviceToHost));

    std::printf("  \"scales_from_norms\": [\n");
    bool f2 = true;
    for (int s : {10, 12, 14}) {
      run_ozaki2_v2_gemm(handle, dK, dK, dC_oz, nullptr, N, N, N, s, 0,
                         d_alpha, d_beta, dA_mod, dBT_mod, dC_mod, d_gainA, d_gainB);
      GPU_CHECK(gpuMemcpy(hC_linf.data(), dC_oz, elems * sizeof(double), gpuMemcpyDeviceToHost));
      run_ozaki2_v2_gemm(handle, dK, dK, dC_oz, nullptr, N, N, N, s, 1,
                         d_alpha, d_beta, dA_mod, dBT_mod, dC_mod, d_gainA, d_gainB);
      GPU_CHECK(gpuMemcpy(hC_cs.data(), dC_oz, elems * sizeof(double), gpuMemcpyDeviceToHost));
      std::vector<double> h_gainA(N);
      GPU_CHECK(gpuMemcpy(h_gainA.data(), d_gainA, N * sizeof(double), gpuMemcpyDeviceToHost));
      double avg_bits_gained = 0.0;
      for (double g : h_gainA) avg_bits_gained += 2.0 * g; // a row of A and a column of B
      avg_bits_gained /= N;

      double e_inf = 0.0, e_cs = 0.0, rn = 0.0;
      for (size_t i = 0; i < elems; ++i) {
        double di = hC_linf[i] - hC_ref[i];
        double dc = hC_cs[i] - hC_ref[i];
        e_inf += di * di; e_cs += dc * dc; rn += hC_ref[i] * hC_ref[i];
      }
      double rf_inf = std::sqrt(e_inf / rn);
      double rf_cs = std::sqrt(e_cs / rn);
      if (!f2) std::printf(",\n");
      f2 = false;
      std::printf(
          "    {\"N\": %d, \"s\": %d, \"linf_rel_frob\": %.3e, \"cs_l2_rel_frob\": %.3e, "
          "\"error_reduction_x\": %.1f, \"certified_bits_gained\": %.2f}",
          N, s, rf_inf, rf_cs, (rf_cs > 0 ? rf_inf / rf_cs : 0.0), avg_bits_gained);
    }
    std::printf("\n  ],\n");
    GPU_CHECK(gpuFree(dK)); GPU_CHECK(gpuFree(dC_ref)); GPU_CHECK(gpuFree(dC_oz));
    GPU_CHECK(gpuFree(d_gainA)); GPU_CHECK(gpuFree(d_gainB));
    GPU_CHECK(gpuFree(d_alpha)); GPU_CHECK(gpuFree(d_beta));
    GPU_CHECK(gpuFree(dA_mod)); GPU_CHECK(gpuFree(dBT_mod)); GPU_CHECK(gpuFree(dC_mod));
  }

  // Double-double results with s = 24 against the product in double-double arithmetic.
  {
    const int N = 1024;
    size_t elems = static_cast<size_t>(N) * N;
    std::vector<double> hA(elems), hB(elems), hC_dd_hi(elems), hC_dd_lo(elems);
    std::vector<double> hC_oz_hi(elems), hC_oz_lo(elems);
    uint64_t rng = 0xCAFEBABE12345678ULL;
    auto next_u = [&]() -> double {
      rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17;
      return static_cast<double>(static_cast<int64_t>(rng >> 11) - (1LL << 52)) * 0x1p-52;
    };
    for (size_t i = 0; i < elems; ++i) { hA[i] = next_u(); hB[i] = next_u(); }

    double *dA, *dB, *dC_dd_hi, *dC_dd_lo, *dC_oz_hi, *dC_oz_lo;
    int *d_alpha, *d_beta;
    int8_t *dA_mod, *dBT_mod;
    int32_t *dC_mod;
    GPU_CHECK(gpuMalloc(&dA, elems * sizeof(double)));
    GPU_CHECK(gpuMalloc(&dB, elems * sizeof(double)));
    GPU_CHECK(gpuMalloc(&dC_dd_hi, elems * sizeof(double)));
    GPU_CHECK(gpuMalloc(&dC_dd_lo, elems * sizeof(double)));
    GPU_CHECK(gpuMalloc(&dC_oz_hi, elems * sizeof(double)));
    GPU_CHECK(gpuMalloc(&dC_oz_lo, elems * sizeof(double)));
    GPU_CHECK(gpuMalloc(&d_alpha, N * sizeof(int)));
    GPU_CHECK(gpuMalloc(&d_beta, N * sizeof(int)));
    GPU_CHECK(gpuMalloc(&dA_mod, residue_bytes(N, N, 24)));
    GPU_CHECK(gpuMalloc(&dBT_mod, residue_bytes(N, N, 24)));
    GPU_CHECK(gpuMalloc(&dC_mod, sum_bytes(N, N, 24)));
    GPU_CHECK(gpuMemcpy(dA, hA.data(), elems * sizeof(double), gpuMemcpyHostToDevice));
    GPU_CHECK(gpuMemcpy(dB, hB.data(), elems * sizeof(double), gpuMemcpyHostToDevice));

    dim3 blk(16, 16), grd((N + 15) / 16, (N + 15) / 16);
    naive_dd_gemm_tile_kernel<<<grd, blk>>>(dA, dB, dC_dd_hi, dC_dd_lo, N, N, N);
    GPU_CHECK(gpuDeviceSynchronize());
    GPU_CHECK(gpuEventRecord(ev0));
    naive_dd_gemm_tile_kernel<<<grd, blk>>>(dA, dB, dC_dd_hi, dC_dd_lo, N, N, N);
    GPU_CHECK(gpuEventRecord(ev1));
    GPU_CHECK(gpuEventSynchronize(ev1));
    float dd_ms = 0.0f;
    GPU_CHECK(gpuEventElapsedTime(&dd_ms, ev0, ev1));

    run_ozaki2_v2_gemm(handle, dA, dB, dC_oz_hi, dC_oz_lo, N, N, N, 24, 1,
                       d_alpha, d_beta, dA_mod, dBT_mod, dC_mod);
    GPU_CHECK(gpuDeviceSynchronize());
    GPU_CHECK(gpuEventRecord(ev0));
    for (int r = 0; r < 5; ++r) {
      run_ozaki2_v2_gemm(handle, dA, dB, dC_oz_hi, dC_oz_lo, N, N, N, 24, 1,
                         d_alpha, d_beta, dA_mod, dBT_mod, dC_mod);
    }
    GPU_CHECK(gpuEventRecord(ev1));
    GPU_CHECK(gpuEventSynchronize(ev1));
    float oz24_tot = 0.0f;
    GPU_CHECK(gpuEventElapsedTime(&oz24_tot, ev0, ev1));
    double oz24_ms = oz24_tot / 5.0;

    GPU_CHECK(gpuMemcpy(hC_dd_hi.data(), dC_dd_hi, elems * sizeof(double), gpuMemcpyDeviceToHost));
    GPU_CHECK(gpuMemcpy(hC_dd_lo.data(), dC_dd_lo, elems * sizeof(double), gpuMemcpyDeviceToHost));
    GPU_CHECK(gpuMemcpy(hC_oz_hi.data(), dC_oz_hi, elems * sizeof(double), gpuMemcpyDeviceToHost));
    GPU_CHECK(gpuMemcpy(hC_oz_lo.data(), dC_oz_lo, elems * sizeof(double), gpuMemcpyDeviceToHost));

    // Compare 106-bit DD difference |(oz_hi + oz_lo) - (dd_hi + dd_lo)|
    long double err_sq = 0.0L, ref_sq = 0.0L;
    for (size_t i = 0; i < elems; ++i) {
      long double v_oz = static_cast<long double>(hC_oz_hi[i]) + static_cast<long double>(hC_oz_lo[i]);
      long double v_dd = static_cast<long double>(hC_dd_hi[i]) + static_cast<long double>(hC_dd_lo[i]);
      long double diff = v_oz - v_dd;
      err_sq += diff * diff;
      ref_sq += v_dd * v_dd;
    }
    double dd_rel_frob = static_cast<double>(std::sqrt(err_sq / ref_sq));
    double flops = 2.0 * static_cast<double>(N) * N * N;
    double sw_dd_tflops = (flops / (dd_ms * 1e-3)) * 1e-12;
    double oz24_tflops = (flops / (oz24_ms * 1e-3)) * 1e-12;
    const uint64_t dd_digest = ozaki2_host::digest(hC_oz_hi.data(), elems) ^ ozaki2_host::digest(hC_oz_lo.data(), elems);
    const bool digest_ok = ozaki2_host::known_digest(N, 24, dd_digest);
    all_ok = all_ok && digest_ok;

    std::printf("  \"double_double_s24\": {\n");
    std::printf("    \"N\": %d, \"s\": 24, \"sw_dd_ms\": %.3f, \"sw_dd_tflops\": %.4f, "
                "\"oz24_ms\": %.3f, \"oz24_tflops\": %.4f, \"speedup_over_sw_dd\": %.2f, "
                "\"rel_frob_vs_106bit_dd\": %.3e, \"digest_hex\": \"0x%016llx\", \"digest_ok\": %s\n",
                N, dd_ms, sw_dd_tflops, oz24_ms, oz24_tflops, dd_ms / oz24_ms,
                dd_rel_frob, static_cast<unsigned long long>(dd_digest), digest_ok ? "true" : "false");
    std::printf("  },\n");

    GPU_CHECK(gpuFree(dA)); GPU_CHECK(gpuFree(dB));
    GPU_CHECK(gpuFree(dC_dd_hi)); GPU_CHECK(gpuFree(dC_dd_lo));
    GPU_CHECK(gpuFree(dC_oz_hi)); GPU_CHECK(gpuFree(dC_oz_lo));
    GPU_CHECK(gpuFree(d_alpha)); GPU_CHECK(gpuFree(d_beta));
    GPU_CHECK(gpuFree(dA_mod)); GPU_CHECK(gpuFree(dBT_mod)); GPU_CHECK(gpuFree(dC_mod));
  }

  // Gram matrices X^T X with condition numbers from 1e2 to 1e12: the smallest eigenvalue
  // from binary32, binary64, s = 14 and s = 24.
  {
    const int n = 256;
    std::printf("  \"ill_conditioned_gram\": [\n");
    bool f3 = true;
    // Build deterministic orthogonal matrix Q via Householder-like DCT-II
    std::vector<double> Q(n * n);
    double inv_s = std::sqrt(2.0 / n);
    for (int i = 0; i < n; ++i) {
      for (int j = 0; j < n; ++j) {
        double c = (i == 0) ? std::sqrt(1.0 / n) : inv_s;
        Q[i * n + j] = c * std::cos(M_PI * i * (j + 0.5) / n);
      }
    }
    double *dX, *dXT, *dG, *dG_lo;
    int *d_alpha, *d_beta;
    int8_t *dA_mod, *dBT_mod;
    int32_t *dC_mod;
    GPU_CHECK(gpuMalloc(&dX, n * n * sizeof(double)));
    GPU_CHECK(gpuMalloc(&dXT, n * n * sizeof(double)));
    GPU_CHECK(gpuMalloc(&dG, n * n * sizeof(double)));
    GPU_CHECK(gpuMalloc(&dG_lo, n * n * sizeof(double)));
    GPU_CHECK(gpuMalloc(&d_alpha, n * sizeof(int)));
    GPU_CHECK(gpuMalloc(&d_beta, n * sizeof(int)));
    GPU_CHECK(gpuMalloc(&dA_mod, residue_bytes(n, n, 24)));
    GPU_CHECK(gpuMalloc(&dBT_mod, residue_bytes(n, n, 24)));
    GPU_CHECK(gpuMalloc(&dC_mod, sum_bytes(n, n, 24)));

    for (double log10_k : {2.0, 4.0, 6.0, 8.0, 10.0, 12.0}) {
      double kappa_x = std::pow(10.0, 0.5 * log10_k); // G = X^T X has its square
      std::vector<double> X(n * n), XT(n * n), G_exact(n * n, 0.0);
      std::vector<double> sig(n);
      for (int i = 0; i < n; ++i) sig[i] = std::pow(kappa_x, -static_cast<double>(i) / (n - 1));
      // X = diag(sig) Q, so G = Q^T diag(sig^2) Q has the eigenvalues sig[i]^2.
      for (int i = 0; i < n; ++i) {
        for (int j = 0; j < n; ++j) {
          X[i * n + j] = sig[i] * Q[i * n + j];
          XT[j * n + i] = X[i * n + j];
        }
      }
      // G with every entry rounded once.
      for (int i = 0; i < n; ++i) {
        for (int j = 0; j < n; ++j) {
          HostReproAcc acc; repro_zero(acc);
          for (int k = 0; k < n; ++k) repro_add_prod(acc, XT[i * n + k], X[k * n + j]);
          G_exact[i * n + j] = repro_finalize(acc);
        }
      }
      // G in binary32.
      std::vector<double> G_fp32(n * n, 0.0);
      for (int i = 0; i < n; ++i) {
        for (int j = 0; j < n; ++j) {
          float acc = 0.0f;
          for (int k = 0; k < n; ++k) acc += static_cast<float>(XT[i * n + k]) * static_cast<float>(X[k * n + j]);
          G_fp32[i * n + j] = static_cast<double>(acc);
        }
      }
      // The error of the smallest eigenvalue, and whether G has a Cholesky factor.
      auto check_cholesky_ok = [&](const std::vector<double> &G, double &min_eig_err) -> bool {
        // Row n - 1 of Q is the eigenvector of the smallest eigenvalue, sig[n - 1]^2.
        double rq = 0.0;
        for (int i = 0; i < n; ++i) {
          double row_s = 0.0;
          for (int j = 0; j < n; ++j) row_s += G[i * n + j] * Q[(n - 1) * n + j];
          rq += Q[(n - 1) * n + i] * row_s;
        }
        double true_lam = sig[n - 1] * sig[n - 1];
        min_eig_err = std::fabs(rq - true_lam) / true_lam;
        std::vector<double> L = G;
        for (int j = 0; j < n; ++j) {
          double s = L[j * n + j];
          for (int k = 0; k < j; ++k) s -= L[j * n + k] * L[j * n + k];
          if (!(s > 0.0)) return false;
          double ljj = std::sqrt(s);
          L[j * n + j] = ljj;
          for (int i = j + 1; i < n; ++i) {
            double t = L[i * n + j];
            for (int k = 0; k < j; ++k) t -= L[i * n + k] * L[j * n + k];
            L[i * n + j] = t / ljj;
          }
        }
        return true;
      };

      double fp32_eig_err = 0.0;
      bool fp32_chol = check_cholesky_ok(G_fp32, fp32_eig_err);

      GPU_CHECK(gpuMemcpy(dXT, XT.data(), n * n * sizeof(double), gpuMemcpyHostToDevice));
      GPU_CHECK(gpuMemcpy(dX, X.data(), n * n * sizeof(double), gpuMemcpyHostToDevice));

      // Native FP64
      run_native_dgemm(handle, dXT, dX, dG, n, n, n);
      std::vector<double> G_f64(n * n);
      GPU_CHECK(gpuMemcpy(G_f64.data(), dG, n * n * sizeof(double), gpuMemcpyDeviceToHost));
      double f64_eig_err = 0.0;
      bool f64_chol = check_cholesky_ok(G_f64, f64_eig_err);

      // Ozaki-II s=14 (FP64)
      run_ozaki2_v2_gemm(handle, dXT, dX, dG, nullptr, n, n, n, 14, 1,
                         d_alpha, d_beta, dA_mod, dBT_mod, dC_mod);
      std::vector<double> G_oz14(n * n);
      GPU_CHECK(gpuMemcpy(G_oz14.data(), dG, n * n * sizeof(double), gpuMemcpyDeviceToHost));
      double oz14_eig_err = 0.0;
      bool oz14_chol = check_cholesky_ok(G_oz14, oz14_eig_err);

      // Ozaki-II s=24 (106-bit DD)
      run_ozaki2_v2_gemm(handle, dXT, dX, dG, dG_lo, n, n, n, 24, 1,
                         d_alpha, d_beta, dA_mod, dBT_mod, dC_mod);
      std::vector<double> G_oz24(n * n);
      GPU_CHECK(gpuMemcpy(G_oz24.data(), dG, n * n * sizeof(double), gpuMemcpyDeviceToHost));
      double oz24_eig_err = 0.0;
      bool oz24_chol = check_cholesky_ok(G_oz24, oz24_eig_err);

      if (!f3) std::printf(",\n");
      f3 = false;
      std::printf(
          "    {\"kappa_G\": %.0e, \"fp32_chol\": %s, \"fp32_min_eig_rel_err\": %.3e, "
          "\"f64_chol\": %s, \"f64_min_eig_rel_err\": %.3e, "
          "\"oz14_chol\": %s, \"oz14_min_eig_rel_err\": %.3e, "
          "\"oz24_chol\": %s, \"oz24_min_eig_rel_err\": %.3e}",
          std::pow(10.0, log10_k),
          fp32_chol ? "true" : "false", fp32_eig_err,
          f64_chol ? "true" : "false", f64_eig_err,
          oz14_chol ? "true" : "false", oz14_eig_err,
          oz24_chol ? "true" : "false", oz24_eig_err);
    }
    std::printf("\n  ],\n");
    GPU_CHECK(gpuFree(dX)); GPU_CHECK(gpuFree(dXT)); GPU_CHECK(gpuFree(dG)); GPU_CHECK(gpuFree(dG_lo));
    GPU_CHECK(gpuFree(d_alpha)); GPU_CHECK(gpuFree(d_beta));
    GPU_CHECK(gpuFree(dA_mod)); GPU_CHECK(gpuFree(dBT_mod)); GPU_CHECK(gpuFree(dC_mod));
  }

  // NaN and infinities, extreme scales, intervals, and rows with a wide range of entries.
  {
    const int n = 64;
    size_t nn = static_cast<size_t>(n) * n;
    double *dA, *dB, *dC, *dC2, *d_na, *d_ea, *d_nb, *d_eb;
    int *d_alpha, *d_beta, *d_drA, *d_drB;
    int8_t *dA_mod, *dBT_mod;
    int32_t *dC_mod;
    GPU_CHECK(gpuMalloc(&dA, nn * sizeof(double)));
    GPU_CHECK(gpuMalloc(&dB, nn * sizeof(double)));
    GPU_CHECK(gpuMalloc(&dC, nn * sizeof(double)));
    GPU_CHECK(gpuMalloc(&dC2, nn * sizeof(double)));
    GPU_CHECK(gpuMalloc(&d_na, n * sizeof(double)));
    GPU_CHECK(gpuMalloc(&d_ea, n * sizeof(double)));
    GPU_CHECK(gpuMalloc(&d_nb, n * sizeof(double)));
    GPU_CHECK(gpuMalloc(&d_eb, n * sizeof(double)));
    GPU_CHECK(gpuMalloc(&d_alpha, n * sizeof(int)));
    GPU_CHECK(gpuMalloc(&d_beta, n * sizeof(int)));
    GPU_CHECK(gpuMalloc(&d_drA, n * sizeof(int)));
    GPU_CHECK(gpuMalloc(&d_drB, n * sizeof(int)));
    GPU_CHECK(gpuMalloc(&dA_mod, residue_bytes(n, n, 24)));
    GPU_CHECK(gpuMalloc(&dBT_mod, residue_bytes(n, n, 24)));
    GPU_CHECK(gpuMalloc(&dC_mod, sum_bytes(n, n, 24)));

    // NaN and infinities propagate as in a binary64 sum.
    std::vector<double> A(nn, 1.0), B(nn, 1.0), C_out(nn), C_out2(nn);
    A[0 * n + 3] = NAN;
    A[1 * n + 5] = INFINITY;
    A[2 * n + 7] = -INFINITY;
    B[5 * n + 1] = 0.0; // row 1 of A with column 1 of B has the term inf * 0
    GPU_CHECK(gpuMemcpy(dA, A.data(), nn * sizeof(double), gpuMemcpyHostToDevice));
    GPU_CHECK(gpuMemcpy(dB, B.data(), nn * sizeof(double), gpuMemcpyHostToDevice));
    run_ozaki2_v2_gemm(handle, dA, dB, dC, nullptr, n, n, n, 14, 1,
                       d_alpha, d_beta, dA_mod, dBT_mod, dC_mod);
    GPU_CHECK(gpuMemcpy(C_out.data(), dC, nn * sizeof(double), gpuMemcpyDeviceToHost));
    bool nan_ok = std::isnan(C_out[0 * n + 0]) &&
                  std::isinf(C_out[1 * n + 0]) && C_out[1 * n + 0] > 0.0 &&
                  std::isnan(C_out[1 * n + 1]) &&
                  std::isinf(C_out[2 * n + 0]) && C_out[2 * n + 0] < 0.0 &&
                  std::fabs(C_out[3 * n + 0] - static_cast<double>(n)) < 1e-12;

    // Rows and columns with extreme scales, one with subnormal entries.
    std::fill(A.begin(), A.end(), 1e200);
    std::fill(B.begin(), B.end(), 1e-200);
    // Row 1 is subnormal: 1e-315 has fewer bits, so the reference is its product.
    const double sub_a = 1e-315, big_b = 1e305;
    for (int k = 0; k < n; ++k) { A[1 * n + k] = sub_a; B[k * n + 1] = big_b; }
    // Row 2 is small and normal.
    for (int k = 0; k < n; ++k) { A[2 * n + k] = 1e-200; B[k * n + 2] = 1e200; }
    GPU_CHECK(gpuMemcpy(dA, A.data(), nn * sizeof(double), gpuMemcpyHostToDevice));
    GPU_CHECK(gpuMemcpy(dB, B.data(), nn * sizeof(double), gpuMemcpyHostToDevice));
    run_ozaki2_v2_gemm(handle, dA, dB, dC, nullptr, n, n, n, 14, 1,
                       d_alpha, d_beta, dA_mod, dBT_mod, dC_mod);
    GPU_CHECK(gpuMemcpy(C_out.data(), dC, nn * sizeof(double), gpuMemcpyDeviceToHost));
    double err_hi_scale = std::fabs(C_out[0 * n + 0] - static_cast<double>(n)) / static_cast<double>(n);
    double exp_sub = static_cast<double>(n) * (sub_a * big_b);
    double err_sub_scale = std::fabs(C_out[1 * n + 1] - exp_sub) / exp_sub;
    double err_lo_scale = std::fabs(C_out[2 * n + 2] - static_cast<double>(n)) / static_cast<double>(n);
    bool extreme_scale_ok = std::isfinite(C_out[0 * n + 0]) && err_hi_scale < 1e-14 &&
                            std::isfinite(C_out[1 * n + 1]) && err_sub_scale < 1e-14 &&
                            std::isfinite(C_out[2 * n + 2]) && err_lo_scale < 1e-14;

    // The interval holds the exact product.
    uint64_t rng = 0xCAFEBABE12345678ULL;
    auto next_u = [&]() -> double {
      rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17;
      return static_cast<double>(static_cast<int64_t>(rng >> 11) - (1LL << 52)) * 0x1p-52;
    };
    for (size_t i = 0; i < nn; ++i) { A[i] = next_u(); B[i] = next_u(); }
    std::vector<double> C_exact(nn);
    for (int i = 0; i < n; ++i) {
      for (int j = 0; j < n; ++j) {
        HostReproAcc acc; repro_zero(acc);
        for (int k = 0; k < n; ++k) repro_add_prod(acc, A[i * n + k], B[k * n + j]);
        C_exact[i * n + j] = repro_finalize(acc);
      }
    }
    GPU_CHECK(gpuMemcpy(dA, A.data(), nn * sizeof(double), gpuMemcpyHostToDevice));
    GPU_CHECK(gpuMemcpy(dB, B.data(), nn * sizeof(double), gpuMemcpyHostToDevice));
    run_ozaki2_v2_gemm(handle, dA, dB, dC, dC2, n, n, n, 14, 1,
                       d_alpha, d_beta, dA_mod, dBT_mod, dC_mod,
                       nullptr, nullptr, RGSM_ROUND_INTERVAL,
                       d_drA, d_drB, d_na, d_ea, d_nb, d_eb);
    GPU_CHECK(gpuMemcpy(C_out.data(), dC, nn * sizeof(double), gpuMemcpyDeviceToHost));
    GPU_CHECK(gpuMemcpy(C_out2.data(), dC2, nn * sizeof(double), gpuMemcpyDeviceToHost));
    int enclosed = 0;
    double max_rel_width = 0.0;
    for (size_t i = 0; i < nn; ++i) {
      if (C_out[i] <= C_exact[i] && C_exact[i] <= C_out2[i]) ++enclosed;
      double denom = std::max(std::fabs(C_exact[i]), 1e-30);
      double rw = (C_out2[i] - C_out[i]) / denom;
      if (rw > max_rel_width) max_rel_width = rw;
    }
    bool interval_ok = (enclosed == static_cast<int>(nn));

    // The row 1e18, -1e18, 1, 1, ... has more bits than one scale holds with s = 14. The
    // small entries round to zero there, and the split product keeps them.
    std::fill(A.begin(), A.end(), 0.0);
    std::fill(B.begin(), B.end(), 0.0);
    A[0 * n + 0] = 1e18;  B[0 * n + 0] = 1.0;
    A[0 * n + 1] = -1e18; B[1 * n + 0] = 1.0;
    for (int k = 2; k < n; ++k) { A[0 * n + k] = 1.0; B[k * n + 0] = 1e-3; }
    double exact_flea = static_cast<double>(n - 2) * 1e-3;
    GPU_CHECK(gpuMemcpy(dA, A.data(), nn * sizeof(double), gpuMemcpyHostToDevice));
    GPU_CHECK(gpuMemcpy(dB, B.data(), nn * sizeof(double), gpuMemcpyHostToDevice));
    run_ozaki2_v2_gemm(handle, dA, dB, dC, nullptr, n, n, n, 14, 1,
                       d_alpha, d_beta, dA_mod, dBT_mod, dC_mod,
                       nullptr, nullptr, RGSM_ROUND_RN, d_drA, d_drB);
    int dr_row0 = 0;
    GPU_CHECK(gpuMemcpy(&dr_row0, d_drA, sizeof(int), gpuMemcpyDeviceToHost));
    GPU_CHECK(gpuMemcpy(C_out.data(), dC, nn * sizeof(double), gpuMemcpyDeviceToHost));
    double single_slice_err = std::fabs(C_out[0] - exact_flea) / exact_flea;

    run_ozaki2_v2_hybrid_split_gemm(handle, dA, dB, dC, dC2, n, n, n, 14, 1,
                                    d_alpha, d_beta, dA_mod, dBT_mod, dC_mod);
    GPU_CHECK(gpuMemcpy(C_out.data(), dC, nn * sizeof(double), gpuMemcpyDeviceToHost));
    double hybrid_split_err = std::fabs(C_out[0] - exact_flea) / exact_flea;

    std::printf(
        "  \"guards\": {\n"
        "    \"nan_inf_propagation_ok\": %s,\n"
        "    \"extreme_scale_l2_ok\": %s, \"err_1e200\": %.3e, \"err_subnormal_1e_315\": %.3e,\n"
        "    \"interval_enclosure_ok\": %s, \"enclosed_entries\": %d, \"total_entries\": %d, \"max_rel_width\": %.3e,\n"
        "    \"flea_elephant_dr_bits\": %d, \"single_slice_rel_err\": %.3e, \"hybrid_split_rel_err\": %.3e\n"
        "  }\n",
        nan_ok ? "true" : "false",
        extreme_scale_ok ? "true" : "false", err_hi_scale, err_sub_scale,
        interval_ok ? "true" : "false", enclosed, static_cast<int>(nn), max_rel_width,
        dr_row0, single_slice_err, hybrid_split_err);
    all_ok = all_ok && nan_ok && extreme_scale_ok && interval_ok && hybrid_split_err < 1e-15;

    GPU_CHECK(gpuFree(dA)); GPU_CHECK(gpuFree(dB)); GPU_CHECK(gpuFree(dC)); GPU_CHECK(gpuFree(dC2));
    GPU_CHECK(gpuFree(d_na)); GPU_CHECK(gpuFree(d_ea)); GPU_CHECK(gpuFree(d_nb)); GPU_CHECK(gpuFree(d_eb));
    GPU_CHECK(gpuFree(d_alpha)); GPU_CHECK(gpuFree(d_beta)); GPU_CHECK(gpuFree(d_drA)); GPU_CHECK(gpuFree(d_drB));
    GPU_CHECK(gpuFree(dA_mod)); GPU_CHECK(gpuFree(dBT_mod)); GPU_CHECK(gpuFree(dC_mod));
  }

  std::printf("}\n");
  GPU_CHECK(gpuEventDestroy(ev0));
  GPU_CHECK(gpuEventDestroy(ev1));
  BLAS_CHECK(blasDestroy(handle));
  return all_ok ? 0 : 1;
}
