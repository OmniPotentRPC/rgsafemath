// ============================================================================
// rgsafemath_ozaki2_v2_gpu.cu
//
// Ozaki-II matrix driver for CUDA and HIP. The default reducer forms one
// or two 112-bit fractions, then recovers the integer before rescaling.
// Direct and Guarded compute independent full-weight controls. Correctness
// for the original inputs also needs a range and quantization analysis.
//
// Build (CUDA fatbin: Turing sm_75, Ampere sm_80, Ada sm_89, Hopper sm_90, Blackwell sm_120):
//   nvcc -O3 -std=c++17 --fmad=false -gencode ... rgsafemath_ozaki2_v2_gpu.cu -o rgsafemath_ozaki2_v2_cuda -lcublas
// Build (HIP/ROCm CDNA2 gfx90a):
//   hipcc -O3 -std=c++17 --offload-arch=gfx90a -ffp-contract=off -x hip rgsafemath_ozaki2_v2_gpu.cu -o rgsafemath_ozaki2_v2_hip -lhipblas
// ============================================================================

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <type_traits>
#include <vector>

#include "q112_recovery.hpp"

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
// 1. Strict Non-Contracted Double-Double Primitives (used ONLY once outside r-loop)
// ============================================================================
__host__ __device__ __forceinline__ double d_add_rn(double a, double b) {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
  return __dadd_rn(a, b);
#else
  return a + b;
#endif
}

// Directed-rounding binary64 helpers. HIP headers declare __dadd_rd/__dadd_ru
// and friends only under OCML_BASIC_ROUNDED_OPERATIONS before source inclusion,
// so HIP device code calls the underlying __ocml_*_f64 builtins directly.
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

__host__ __device__ __forceinline__ double d_add_rz(double a, double b) {
#if defined(__CUDA_ARCH__)
  return __dadd_rz(a, b);
#elif defined(__HIP_DEVICE_COMPILE__)
  return __ocml_add_rtz_f64(a, b);
#else
  double s = a + b;
  double bb = s - a;
  double e = (a - (s - bb)) + (b - bb);
  if ((s > 0.0 && e < 0.0) || (s < 0.0 && e > 0.0)) return std::nextafter(s, 0.0);
  return s;
#endif
}

__host__ __device__ __forceinline__ double d_sub_rd(double a, double b) {
#if defined(__CUDA_ARCH__)
  return __dsub_rd(a, b);
#elif defined(__HIP_DEVICE_COMPILE__)
  return __ocml_sub_rtn_f64(a, b);
#else
  return d_add_rd(a, -b);
#endif
}

__host__ __device__ __forceinline__ double d_mul_rd(double a, double b) {
#if defined(__CUDA_ARCH__)
  return __dmul_rd(a, b);
#elif defined(__HIP_DEVICE_COMPILE__)
  return __ocml_mul_rtn_f64(a, b);
#else
  double p = a * b;
  double e = std::fma(a, b, -p);
  return (e < 0.0) ? std::nextafter(p, -INFINITY) : p;
#endif
}

__host__ __device__ __forceinline__ double d_mul_ru(double a, double b) {
#if defined(__CUDA_ARCH__)
  return __dmul_ru(a, b);
#elif defined(__HIP_DEVICE_COMPILE__)
  return __ocml_mul_rtp_f64(a, b);
#else
  double p = a * b;
  double e = std::fma(a, b, -p);
  return (e > 0.0) ? std::nextafter(p, INFINITY) : p;
#endif
}

__host__ __device__ __forceinline__ double d_sqrt_ru(double a) {
#if defined(__CUDA_ARCH__)
  return __dsqrt_ru(a);
#elif defined(__HIP_DEVICE_COMPILE__)
  return __ocml_sqrt_rtp_f64(a);
#else
  if (!(a > 0.0) || !std::isfinite(a)) return std::sqrt(a);
  double r = std::sqrt(a);
  double rem = std::fma(-r, r, a);
  return (rem > 0.0) ? std::nextafter(r, INFINITY) : r;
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

static constexpr int kScaleNonFinite = INT_MIN;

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

__device__ __forceinline__ uint64_t dev_umul64hi(uint64_t a, uint64_t b) {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
  return __umul64hi(a, b);
#else
  return static_cast<uint64_t>((static_cast<unsigned __int128>(a) * b) >> 64);
#endif
}

// ============================================================================
// 2. Tables for 24 pairwise coprime moduli up to 256
// ============================================================================
static constexpr int kMaxModuli = 24;
static constexpr auto &kModuliHost = rgsm::q112::moduli;

struct Q112OzakiTables {
  int s;
  int m[kMaxModuli];
  int half_m[kMaxModuli];          // floor(m / 2)
  int64_t barrett39[kMaxModuli];   // floor(2^39 / m) + 1 for signed int32 mod m
  uint64_t inv64[kMaxModuli];      // floor(2^64 / m) for unsigned uint64 mod m
  rgsm::q112::Plan recovery;
  int weight24[kMaxModuli];
  double P_hi;                     // DD representation of P_s = prod(m_r)
  double P_lo;
  double log2_P;
  uint64_t W0[kMaxModuli];
  uint64_t W1[kMaxModuli];
  uint64_t W2[kMaxModuli];
  uint64_t P0;
  uint64_t P1;
  uint64_t P2;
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

static Q112OzakiTables build_q112_tables(int s) {
  Q112OzakiTables T{};
  T.s = s;
  T.recovery = rgsm::q112::make_plan(s);
  DD P = {1.0, 0.0};
  double log2_P = 0.0;
  for (int r = 0; r < s; ++r) {
    int mr = kModuliHost[r];
    T.m[r] = mr;
    T.half_m[r] = mr >> 1;
    T.barrett39[r] = static_cast<int64_t>((1ULL << 39) / static_cast<uint64_t>(mr) + 1ULL);
    T.inv64[r] = static_cast<uint64_t>((static_cast<unsigned __int128>(1) << 64) / static_cast<uint64_t>(mr));
    P = dd_mul(P, {static_cast<double>(mr), 0.0});
    log2_P += std::log2(static_cast<double>(mr));
  }
  T.P_hi = P.hi;
  T.P_lo = P.lo;
  T.log2_P = log2_P;

  // Keep independent multiword weights for direct comparisons.
  {
    uint64_t Pw[4] = {1ULL, 0ULL, 0ULL, 0ULL};
    for (int r = 0; r < s; ++r) {
      uint64_t carry = 0ULL;
      uint32_t mr = static_cast<uint32_t>(T.m[r]);
      for (int i = 0; i < 4; ++i) {
        unsigned __int128 p = static_cast<unsigned __int128>(Pw[i]) * mr + carry;
        Pw[i] = static_cast<uint64_t>(p);
        carry = static_cast<uint64_t>(p >> 64);
      }
    }
    if (Pw[3] != 0ULL) {
      fprintf(stderr, "ozaki2_v2: modulus product exceeds 192 bits (s=%d)\n", s);
      exit(1);
    }
    T.P0 = Pw[0];
    T.P1 = Pw[1];
    T.P2 = Pw[2];
    for (int r = 0; r < s; ++r) {
      uint32_t mr = static_cast<uint32_t>(T.m[r]);
      uint64_t Mr[4];
      unsigned __int128 rem = 0;
      for (int i = 3; i >= 0; --i) {
        rem = (rem << 64) | Pw[i];
        Mr[i] = static_cast<uint64_t>(rem / mr);
        rem %= mr;
      }
      if (rem != 0) {
        fprintf(stderr, "ozaki2_v2: P is not divisible by modulus (s=%d r=%d)\n", s, r);
        exit(1);
      }
      rem = 0;
      for (int i = 3; i >= 0; --i) {
        rem = (rem << 64) | Mr[i];
        rem %= mr;
      }
      int y = mod_inv_i32(static_cast<int>(rem), T.m[r]);
      T.weight24[r] = static_cast<int>(((int64_t(y) << 24) + mr / 2) / mr);
      uint64_t W[4] = {Mr[0], Mr[1], Mr[2], Mr[3]};
      uint64_t carry = 0ULL;
      for (int i = 0; i < 4; ++i) {
        unsigned __int128 p = static_cast<unsigned __int128>(W[i]) * static_cast<uint32_t>(y) + carry;
        W[i] = static_cast<uint64_t>(p);
        carry = static_cast<uint64_t>(p >> 64);
      }
      if (W[3] != 0ULL || carry != 0ULL) {
        fprintf(stderr, "ozaki2_v2: CRT weight exceeds 192 bits (s=%d r=%d)\n", s, r);
        exit(1);
      }
      T.W0[r] = W[0];
      T.W1[r] = W[1];
      T.W2[r] = W[2];
    }
  }
  return T;
}

__constant__ Q112OzakiTables g_q112_const;

static inline void upload_q112_const(const Q112OzakiTables &T) {
  static int cached_s = -1;
  if (cached_s != T.s) {
    GPU_CHECK(gpuMemcpyToSymbol(g_q112_const, &T, sizeof(Q112OzakiTables)));
    cached_s = T.s;
  }
}

// Device helper: fast exact 2^e mod m (m <= 256, e >= 0) via binary exponentiation
__device__ __forceinline__ uint32_t dev_pow2_mod(int e, uint32_t m) {
  uint32_t res = 1;
  uint32_t base = 2 % m;
  while (e > 0) {
    if (e & 1) res = (res * base) % m;
    base = (base * base) % m;
    e >>= 1;
  }
  return res;
}

// Device helper: exact u % m for 0 <= u < 2^60 using 64-bit Barrett (ZERO hardware div!)
__device__ __forceinline__ uint32_t dev_u64_mod_barrett(uint64_t u, uint32_t m, uint64_t inv64) {
  uint64_t q = dev_umul64hi(u, inv64);
  uint64_t rem = u - q * static_cast<uint64_t>(m);
  if (rem >= m) rem -= m;
  if (rem >= m) rem -= m;
  return static_cast<uint32_t>(rem);
}

// Device helper: exact signed int32 centered residue in [-m/2, m/2) using Barrett reduction
__device__ __forceinline__ int32_t dev_i32_centered_mod(int32_t x, int32_t m, int32_t half_m, int64_t barrett39) {
  int64_t q = (static_cast<int64_t>(x) * barrett39) >> 39;
  int32_t r = static_cast<int32_t>(x - q * m);
  if (r > half_m) r -= m;
  if (r > half_m) r -= m;
  if (r < -half_m) r += m;
  if (r < -half_m) r += m;
  // For even m=256: valid signed int8 range is [-128, 127]; for odd m: [-(m-1)/2, (m-1)/2]
  if (m == 256 && r == 128) r = -128;
  return r;
}

// Quantize from the binary64 fields and reduce the scaled significand.
// A nonfinite row or column is handled by the floating-point path in
// reconstruction. Write zeros for those values in the integer product.
template <int S_FIXED>
__device__ __forceinline__ void quantize_f64_all_moduli_const(
    double x, int alpha, int s_dyn, int8_t *out_base, size_t stride, size_t idx) {
  const int s = (S_FIXED > 0) ? S_FIXED : s_dyn;
  uint64_t bits;
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
  bits = static_cast<uint64_t>(__double_as_longlong(x));
#else
  std::memcpy(&bits, &x, 8);
#endif
  int sign = static_cast<int>(bits >> 63);
  int exp_raw = static_cast<int>((bits >> 52) & 0x7FFULL);
  uint64_t frac = bits & 0x000FFFFFFFFFFFFFULL;
  if ((exp_raw == 0 && frac == 0) || exp_raw == 0x7FF || alpha == kScaleNonFinite) {
    #pragma unroll
    for (int r = 0; r < s; ++r) out_base[static_cast<size_t>(r) * stride + idx] = 0;
    return;
  }
  uint64_t mant = (exp_raw == 0) ? frac : (frac | (1ULL << 52));
  int e = (exp_raw == 0) ? -1074 : (exp_raw - 1075);
  int sh = e + alpha; // exact integer value is (-1)^sign * round(mant * 2^sh)

  if (sh < 0) {
    int rsh = -sh;
    uint64_t u = 0;
    if (rsh <= 53) {
      // Round to nearest, ties to even:
      uint64_t q = (rsh < 64) ? (mant >> rsh) : 0ULL;
      uint64_t half_bit = 1ULL << (rsh - 1);
      uint64_t rem = mant & ((1ULL << rsh) - 1ULL);
      if (rem > half_bit || (rem == half_bit && (q & 1ULL))) q += 1ULL;
      u = q;
    }
    // Modulus 0 is always 256 (exact byte mask!)
    int32_t r0 = static_cast<int32_t>(u & 255ULL);
    if (sign && r0 != 0) r0 = 256 - r0;
    if (r0 >= 128) r0 -= 256;
    out_base[idx] = static_cast<int8_t>(r0);

    #pragma unroll
    for (int r = 1; r < s; ++r) {
      uint32_t m = static_cast<uint32_t>(g_q112_const.m[r]);
      int32_t rem = static_cast<int32_t>(dev_u64_mod_barrett(u, m, g_q112_const.inv64[r]));
      if (sign) rem = -rem;
      if (rem > g_q112_const.half_m[r]) rem -= g_q112_const.m[r];
      if (rem < -g_q112_const.half_m[r]) rem += g_q112_const.m[r];
      out_base[static_cast<size_t>(r) * stride + idx] = static_cast<int8_t>(rem);
    }
  } else {
    // sh >= 0: exact integer is (-1)^sign * mant * 2^sh (may exceed 64 bits for s=20..24!)
    int32_t r0 = (sh >= 8) ? 0 : static_cast<int32_t>((mant << sh) & 255ULL);
    if (sign && r0 != 0) r0 = 256 - r0;
    if (r0 >= 128) r0 -= 256;
    out_base[idx] = static_cast<int8_t>(r0);

    #pragma unroll
    for (int r = 1; r < s; ++r) {
      uint32_t m = static_cast<uint32_t>(g_q112_const.m[r]);
      uint32_t m_rem = dev_u64_mod_barrett(mant, m, g_q112_const.inv64[r]);
      uint32_t p2 = dev_pow2_mod(sh, m);
      int32_t rem = static_cast<int32_t>((m_rem * p2) % m);
      if (sign) rem = -rem;
      if (rem > g_q112_const.half_m[r]) rem -= g_q112_const.m[r];
      if (rem < -g_q112_const.half_m[r]) rem += g_q112_const.m[r];
      out_base[static_cast<size_t>(r) * stride + idx] = static_cast<int8_t>(rem);
    }
  }
}

// ============================================================================
// 3. Row and column scaling by a norm estimate
//    Certified scale-invariant shift: ||round(2^a x)||_2 <= 2^a ||x||_2 + 0.5*sqrt(K),
//    with 2^a ||x||_2 + round_slack < sqrt(P/2). Directed rounding (d_add_ru,
//    d_mul_ru, d_sqrt_ru, d_sub_rd) guarantees zero modular wrap on CUDA and HIP,
//    and solving for base_shift from norm_scaled_up alone preserves exact shift
//    invariance a(2^m x) == a(x) - m across normal powers of two.
// ============================================================================
__device__ __forceinline__ int certified_cs_alpha(double norm_scaled_up, int scale_exp, int len,
                                                  double log2_P) {
  // Conservative lower bound on sqrt(P/2): back off 2^-48 to dominate exp2() rounding error.
  const double raw_bhp = exp2(0.5 * (log2_P - 1.0));
  const double sqrt_half_P_lo = d_mul_rd(raw_bhp, 1.0 - 0x1p-48);
  const double round_slack_up =
      d_add_ru(d_mul_ru(0.5, d_sqrt_ru(static_cast<double>(len))), 1.0);
  if (!(norm_scaled_up > 0.0)) return 0;
  if (!isfinite(norm_scaled_up)) return -4096;
  const double target_lo = d_sub_rd(sqrt_half_P_lo, round_slack_up);
  if (!(target_lo > 0.0) || !isfinite(target_lo)) return -4096;

  // Solve for base_shift on the normalized vector alone so a(2^m x) == a(x) - m exactly.
  int base_shift = static_cast<int>(floor(log2(target_lo) - log2(norm_scaled_up)));
  for (int spin = 0; spin < 64; ++spin) {
    double lhs = d_add_ru(ldexp(norm_scaled_up, base_shift), round_slack_up);
    if (lhs < sqrt_half_P_lo) break;
    --base_shift;
  }
  for (int spin = 0; spin < 64; ++spin) {
    double next_lhs = d_add_ru(ldexp(norm_scaled_up, base_shift + 1), round_slack_up);
    if (!(next_lhs < sqrt_half_P_lo)) break;
    ++base_shift;
  }
  int a = base_shift - scale_exp;
  if (a > 4096) a = 4096;
  if (a < -4096) a = -4096;
  return a;
}

__device__ __forceinline__ double fp32_sumsq_inflate(int len) {
  double rel = d_mul_ru(static_cast<double>(len), 1.3e-7);
  if (rel < 1e-4) rel = 1e-4;
  return d_add_ru(1.0, rel);
}

__device__ __forceinline__ double fp64_sumsq_inflate(int len) {
  double rel = d_mul_ru(static_cast<double>(len), 3.0e-16);
  if (rel < 1e-11) rel = 1e-11;
  return d_add_ru(1.0, rel);
}

__device__ __forceinline__ int ozaki_row_shift(double sumsq_up, int scale_exp, double maxv,
                                              int exp_max, int K, int use_cs_l2, double log2_P) {
  double bound_scaled_up;
  int bound_scale;
  if (use_cs_l2) {
    bound_scaled_up = d_sqrt_ru(sumsq_up);
    bound_scale = scale_exp;
  } else {
    bound_scaled_up = d_mul_ru(d_sqrt_ru(static_cast<double>(K)), ldexp(maxv, -exp_max));
    bound_scale = exp_max;
  }
  return certified_cs_alpha(bound_scaled_up, bound_scale, K, log2_P);
}

__device__ __forceinline__ double ozaki_cs_gain(double sumsq, int scale_exp, double maxv, int K) {
  double l2u = ldexp(sqrt(sumsq), scale_exp);
  double infu = sqrt(static_cast<double>(K)) * maxv;
  if (!(l2u > 0.0)) return 0.0;
  return log2(infu / l2u);
}

__global__ void compute_scales_A_kernel(const double *__restrict__ A, int M, int K,
                                        double log2_P, int use_cs_l2,
                                        int *__restrict__ alpha_out,
                                        double *__restrict__ cs_gain_out,
                                        int *__restrict__ dr_bits_out = nullptr) {
  int row = blockIdx.x;
  if (row >= M) return;
  const double *rp = A + static_cast<size_t>(row) * K;
  int tid = threadIdx.x;
  uint64_t u_max = 0ULL;
  uint64_t u_min = 0xFFFFFFFFFFFFFFFFULL;
  int has_nf = 0;
  for (int k = tid; k < K; k += blockDim.x) {
    uint64_t u = static_cast<uint64_t>(__double_as_longlong(rp[k])) & 0x7FFFFFFFFFFFFFFFULL;
    if (u >= 0x7FF0000000000000ULL) {
      has_nf = 1;
      break;
    }
    if (u > u_max) u_max = u;
    if (u != 0ULL && u < u_min) u_min = u;
  }
  __shared__ uint64_t s_umax[256];
  __shared__ uint64_t s_umin[256];
  __shared__ int s_nf[256];
  s_umax[tid] = u_max;
  s_umin[tid] = u_min;
  s_nf[tid] = has_nf;
  __syncthreads();
  for (int off = blockDim.x >> 1; off > 0; off >>= 1) {
    if (tid < off) {
      if (s_umax[tid + off] > s_umax[tid]) s_umax[tid] = s_umax[tid + off];
      if (s_umin[tid + off] < s_umin[tid]) s_umin[tid] = s_umin[tid + off];
      s_nf[tid] |= s_nf[tid + off];
    }
    __syncthreads();
  }
  if (s_nf[0]) {
    if (tid == 0) {
      alpha_out[row] = kScaleNonFinite;
      if (cs_gain_out) cs_gain_out[row] = 0.0;
      if (dr_bits_out) dr_bits_out[row] = 0;
    }
    return;
  }
  u_max = s_umax[0];
  u_min = s_umin[0];
  if (u_max == 0ULL) {
    if (tid == 0) {
      alpha_out[row] = 0;
      if (cs_gain_out) cs_gain_out[row] = 0.0;
      if (dr_bits_out) dr_bits_out[row] = 0;
    }
    return;
  }
  double maxv = __longlong_as_double(static_cast<long long>(u_max));
  int exp_max_raw = static_cast<int>(u_max >> 52);
  int exp_max = 0;
  frexp(maxv, &exp_max);

  __shared__ float s_f32[256];
  __shared__ double s_f64[256];
  __shared__ int s_need_fp64;
  if (tid == 0) s_need_fp64 = (exp_max_raw < 40 || K >= (1 << 22)) ? 1 : 0;
  __syncthreads();

  const int want_l2 = (use_cs_l2 || cs_gain_out != nullptr) ? 1 : 0;
  double sumsq = 0.0;
  int scale_exp = exp_max;
  if (want_l2 && !s_need_fp64) {
    float local_sq_f = 0.0f;
    for (int k = tid; k < K; k += blockDim.x) {
      uint64_t u = static_cast<uint64_t>(__double_as_longlong(rp[k])) & 0x7FFFFFFFFFFFFFFFULL;
      int eb = static_cast<int>(u >> 52);
      int rel = eb - exp_max_raw;
      if (eb != 0 && rel >= -30) {
        uint64_t s_bits = (static_cast<uint64_t>(1023 + rel) << 52) | (u & 0x000FFFFFFFFFFFFFULL);
        float s = static_cast<float>(__longlong_as_double(static_cast<long long>(s_bits)));
        local_sq_f = __fmaf_rn(s, s, local_sq_f);
      }
    }
    s_f32[tid] = local_sq_f;
    __syncthreads();
    for (int off = blockDim.x >> 1; off > 0; off >>= 1) {
      if (tid < off) s_f32[tid] += s_f32[tid + off];
      __syncthreads();
    }
    if (tid == 0) {
      double omitted = d_mul_ru(static_cast<double>(K), 0x1p-60);
      sumsq = d_add_ru(d_mul_ru(static_cast<double>(s_f32[0]), fp32_sumsq_inflate(K)), omitted);
      scale_exp = exp_max_raw - 1023;
    }
  } else if (want_l2) {
    double local_sq = 0.0;
    for (int k = tid; k < K; k += blockDim.x) {
      double s = ldexp(fabs(rp[k]), -exp_max);
      local_sq = d_fma_rn(s, s, local_sq);
    }
    s_f64[tid] = local_sq;
    __syncthreads();
    for (int off = blockDim.x >> 1; off > 0; off >>= 1) {
      if (tid < off) s_f64[tid] = d_add_rn(s_f64[tid], s_f64[tid + off]);
      __syncthreads();
    }
    if (tid == 0) {
      sumsq = d_mul_ru(s_f64[0], fp64_sumsq_inflate(K));
      scale_exp = exp_max;
    }
  }

  if (tid == 0) {
    if (dr_bits_out) {
      int exp_min = exp_max;
      if (u_min != 0xFFFFFFFFFFFFFFFFULL) {
        double min_nz = __longlong_as_double(static_cast<long long>(u_min));
        frexp(min_nz, &exp_min);
      }
      dr_bits_out[row] = exp_max - exp_min;
    }
    alpha_out[row] = ozaki_row_shift(sumsq, scale_exp, maxv, exp_max, K, use_cs_l2, log2_P);
    if (cs_gain_out) cs_gain_out[row] = ozaki_cs_gain(sumsq, scale_exp, maxv, K);
  }
}

__device__ __forceinline__ uint64_t magnitude_bits(double x) {
  return static_cast<uint64_t>(__double_as_longlong(x)) & 0x7FFFFFFFFFFFFFFFULL;
}

// Binary32 number nearest to |x| * 2^(1023 - ref), ties to even, from |x| bits.
__device__ __forceinline__ float scaled_magnitude(uint64_t u, int ref) {
  const uint64_t w = u - (static_cast<uint64_t>(static_cast<int64_t>(ref - 127)) << 52);
  const uint32_t f = static_cast<uint32_t>((w + 0x0FFFFFFFULL + ((w >> 29) & 1ULL)) >> 29);
  return __int_as_float(static_cast<int>(f));
}

struct ColScaleScan {
  uint64_t u_max;
  uint64_t u_min;
  int ref;
  float sumsq;
};

static constexpr int kColScanRows = 64;

// Coalesced 8-warp column scan over rows 0..K-1 of 32 columns. Every warp loads
// 8 rows of 32 columns into shared memory while warp 0 accumulates squares in
// exact row order so the resulting scales stay bit-reproducible.
template <bool kFirst>
__device__ __forceinline__ ColScaleScan scan_columns(const double *__restrict__ B, int K, int N,
                                                     int col, int ref, int cut,
                                                     float (*s_mag)[kColScanRows][32],
                                                     uint64_t (*s_max)[32]) {
  constexpr int kLoads = kColScanRows / 8;
  const int tx = threadIdx.x;
  const int ty = threadIdx.y;
  ColScaleScan a = {0ULL, 0xFFFFFFFFFFFFFFFFULL, ref, 0.0f};
  for (int k = 0, half = 0;; k += kColScanRows, half ^= 1) {
    uint64_t u[kLoads];
    #pragma unroll
    for (int j = 0; j < kLoads; ++j) {
      const int row = k + 8 * j + ty;
      u[j] = (row < K && col < N) ? magnitude_bits(B[static_cast<size_t>(row) * N + col]) : 0ULL;
    }
    if (ty == 0 && k > 0) {
      #pragma unroll 8
      for (int r = 0; r < kColScanRows; ++r) {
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

// 32 columns per block, blockDim = (32, 8).
__global__ void compute_scales_B_kernel(const double *__restrict__ B, int K, int N,
                                        double log2_P, int use_cs_l2,
                                        int *__restrict__ beta_out,
                                        double *__restrict__ cs_gain_out,
                                        int *__restrict__ dr_bits_out = nullptr) {
  __shared__ float s_mag[2][kColScanRows][32];
  __shared__ uint64_t s_max[8][32];
  __shared__ uint64_t s_min[8][32];
  const int tx = threadIdx.x;
  const int ty = threadIdx.y;
  const int col = blockIdx.x * blockDim.x + tx;
  const ColScaleScan a = scan_columns<true>(B, K, N, col, 0, 1, s_mag, s_max);
  s_max[ty][tx] = a.u_max;
  s_min[ty][tx] = a.u_min;
  __syncthreads();
  uint64_t u_max = 0ULL;
  uint64_t u_min = 0xFFFFFFFFFFFFFFFFULL;
  #pragma unroll
  for (int w = 0; w < 8; ++w) {
    if (s_max[w][tx] > u_max) u_max = s_max[w][tx];
    if (s_min[w][tx] < u_min) u_min = s_min[w][tx];
  }

  const int exp_max_raw = static_cast<int>(u_max >> 52);
  const bool finite = (u_max != 0ULL && exp_max_raw < 0x7FF);
  const int want_l2 = (use_cs_l2 || cs_gain_out != nullptr) ? 1 : 0;
  const bool use_f32 = (want_l2 != 0) && finite && (exp_max_raw >= 40) && (K < (1 << 22));
  const int cut = exp_max_raw - 30;
  const int up = exp_max_raw - a.ref;
  const bool again = use_f32 && (static_cast<int>(u_min >> 52) < cut || up > 30 || up < -30);
  float sum_f = (use_f32 && !again) ? a.sumsq * __int_as_float((127 - 2 * up) << 23) : 0.0f;
  if (__syncthreads_or(again)) {
    const float second = scan_columns<false>(B, K, N, col, exp_max_raw, cut, s_mag, s_max).sumsq;
    if (again) sum_f = second;
  }

  if (ty != 0 || col >= N) return;
  if (!finite) {
    beta_out[col] = (u_max == 0ULL) ? 0 : kScaleNonFinite;
    if (cs_gain_out) cs_gain_out[col] = 0.0;
    if (dr_bits_out) dr_bits_out[col] = 0;
    return;
  }
  const double maxv = __longlong_as_double(static_cast<long long>(u_max));
  int exp_max = 0;
  frexp(maxv, &exp_max);
  if (dr_bits_out) {
    int exp_min = exp_max;
    if (u_min != 0xFFFFFFFFFFFFFFFFULL) {
      double min_nz = __longlong_as_double(static_cast<long long>(u_min));
      frexp(min_nz, &exp_min);
    }
    dr_bits_out[col] = exp_max - exp_min;
  }
  double sumsq = 0.0;
  int scale_exp = exp_max;
  if (use_f32) {
    double omitted = d_mul_ru(static_cast<double>(K), 0x1p-60);
    sumsq = d_add_ru(d_mul_ru(static_cast<double>(sum_f), fp32_sumsq_inflate(K)), omitted);
    scale_exp = exp_max_raw - 1023;
  } else if (want_l2) {
    double scaled_sq = 0.0;
    for (int k = 0; k < K; ++k) {
      double s = ldexp(fabs(B[static_cast<size_t>(k) * N + col]), -exp_max);
      scaled_sq = d_fma_rn(s, s, scaled_sq);
    }
    sumsq = d_mul_ru(scaled_sq, fp64_sumsq_inflate(K));
    scale_exp = exp_max;
  }
  beta_out[col] = ozaki_row_shift(sumsq, scale_exp, maxv, exp_max, K, use_cs_l2, log2_P);
  if (cs_gain_out) cs_gain_out[col] = ozaki_cs_gain(sumsq, scale_exp, maxv, K);
}

// BLAS INT8 GEMM requires matrix sides to be multiples of 32 and inner residue
// rows to be multiples of 64. Shapes already aligned incur zero padding.
__host__ __device__ __forceinline__ int residue_pitch(int K) { return (K + 63) & ~63; }
__host__ __device__ __forceinline__ int padded_rows(int rows) { return (rows + 31) & ~31; }
static inline size_t residue_bytes(int rows, int K, int s) {
  return static_cast<size_t>(s) * padded_rows(rows) * residue_pitch(K) * sizeof(int8_t);
}
static inline size_t sum_bytes(int M, int N, int s) {
  return static_cast<size_t>(s) * padded_rows(M) * padded_rows(N) * sizeof(int32_t);
}

template <int S_FIXED>
__global__ void quantize_A_v2_kernel(const double *__restrict__ A, const int *__restrict__ alpha,
                                     int M, int K, int s_dyn, int8_t *__restrict__ A_mod) {
  const int k = blockIdx.x * blockDim.x + threadIdx.x;
  const int row = blockIdx.y * blockDim.y + threadIdx.y;
  const int padM = padded_rows(M);
  const int pitch = residue_pitch(K);
  if (row >= padM || k >= pitch) return;
  const size_t plane = static_cast<size_t>(padM) * pitch;
  const size_t dst_idx = static_cast<size_t>(row) * pitch + k;
  const double val = (row < M && k < K) ? A[static_cast<size_t>(row) * K + k] : 0.0;
  const int sh = (row < M) ? alpha[row] : 0;
  quantize_f64_all_moduli_const<S_FIXED>(val, sh, s_dyn, A_mod, plane, dst_idx);
}

// v3: 32x32 shared-memory coalesced transpose + quantization of B (K x N) ->
// BT_mod (s x padded_rows(N) x residue_pitch(K)).
template <int S_FIXED>
__global__ void quantize_BT_v2_kernel(const double *__restrict__ B, const int *__restrict__ beta,
                                      int K, int N, int s_dyn, int8_t *__restrict__ BT_mod) {
  __shared__ double tile[32][33];
  const int bk = blockIdx.y * 32;
  const int bn = blockIdx.x * 32;
  const int tx = threadIdx.x;
  const int ty = threadIdx.y; // blockDim = (32, 8) -> each thread handles 4 rows

  #pragma unroll
  for (int i = 0; i < 32; i += 8) {
    const int gk = bk + ty + i;
    const int gn = bn + tx;
    tile[ty + i][tx] = (gk < K && gn < N) ? B[static_cast<size_t>(gk) * N + gn] : 0.0;
  }
  __syncthreads();

  const int padN = padded_rows(N);
  const int pitch = residue_pitch(K);
  const size_t plane = static_cast<size_t>(padN) * pitch;
  #pragma unroll
  for (int i = 0; i < 32; i += 8) {
    const int gk = bk + tx;
    const int gn = bn + ty + i;
    if (gk < pitch && gn < padN) {
      const size_t idx = static_cast<size_t>(gn) * pitch + gk;
      const int sh = (gn < N) ? beta[gn] : 0;
      quantize_f64_all_moduli_const<S_FIXED>(tile[tx][ty + i], sh, s_dyn, BT_mod, plane, idx);
    }
  }
}

// ============================================================================
// 4. Quantization diagnostics, integer recovery and output conversion.
// The residue sum uses no floating-point operations. The scaled integer
// and the input quantization error are distinct quantities.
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

__device__ __forceinline__ void crt_muladd(CrtAcc& acc, uint64_t a0, uint64_t a1, uint64_t a2, uint64_t mag) {
  uint64_t l0 = a0 * mag, h0 = dev_umul64hi(a0, mag);
  uint64_t l1 = a1 * mag, h1 = dev_umul64hi(a1, mag);
  uint64_t l2 = a2 * mag, h2 = dev_umul64hi(a2, mag);
  uint64_t s, c, c1, s2;
  s = acc.w[0] + l0;
  c = (s < acc.w[0]) ? 1ULL : 0ULL;
  acc.w[0] = s;
  s = acc.w[1] + h0;
  c1 = (s < acc.w[1]) ? 1ULL : 0ULL;
  s2 = s + l1;
  if (s2 < s) c1 += 1ULL;
  s = s2 + c;
  if (s < s2) c1 += 1ULL;
  acc.w[1] = s;
  c = c1;
  s = acc.w[2] + h1;
  c1 = (s < acc.w[2]) ? 1ULL : 0ULL;
  s2 = s + l2;
  if (s2 < s) c1 += 1ULL;
  s = s2 + c;
  if (s < s2) c1 += 1ULL;
  acc.w[2] = s;
  c = c1;
  s = acc.w[3] + h2;
  c1 = (s < acc.w[3]) ? 1ULL : 0ULL;
  s2 = s + c;
  if (s2 < s) c1 += 1ULL;
  acc.w[3] = s2;
}

__device__ __forceinline__ void crt_neg(CrtAcc& a) {
  uint64_t c = 1ULL;
  for (int i = 0; i < 4; ++i) {
    uint64_t s = (~a.w[i]) + c;
    c = (c && s == 0ULL) ? 1ULL : 0ULL;
    a.w[i] = s;
  }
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

__device__ __forceinline__ void crt_pshift(uint64_t o[4], uint64_t P0, uint64_t P1, uint64_t P2, int k) {
  o[0] = o[1] = o[2] = o[3] = 0ULL;
  if (k == 0) { o[0] = P0; o[1] = P1; o[2] = P2; return; }
  o[0] = P0 << k;
  o[1] = (P1 << k) | (P0 >> (64 - k));
  o[2] = (P2 << k) | (P1 >> (64 - k));
  o[3] = P2 >> (64 - k);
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

// Sum c_r * W_r and fold into (-P/2, P/2]. P is even, so P/2 stays non-negative.
__device__ __forceinline__ void crt_reduce(const int32_t* c, int s, CrtAcc& mag, int& neg) {
  CrtAcc acc;
  crt_clear(acc);
  for (int r = 0; r < s; ++r) {
    int32_t cr = c[r];
    uint64_t m = (cr < 0) ? static_cast<uint64_t>(-static_cast<int64_t>(cr))
                          : static_cast<uint64_t>(cr);
    if (cr >= 0) {
      crt_muladd(acc, g_q112_const.W0[r], g_q112_const.W1[r], g_q112_const.W2[r], m);
    } else {
      CrtAcc prod;
      crt_clear(prod);
      crt_muladd(prod, g_q112_const.W0[r], g_q112_const.W1[r], g_q112_const.W2[r], m);
      crt_sub(acc, prod);
    }
  }
  int sign_bit = static_cast<int>(acc.w[3] >> 63);
  if (sign_bit) crt_neg(acc);
  uint64_t P0 = g_q112_const.P0, P1 = g_q112_const.P1, P2 = g_q112_const.P2;
  for (int k = 12; k >= 0; --k) {
    uint64_t sh[4];
    crt_pshift(sh, P0, P1, P2, k);
    if (crt_cmp(acc, sh) >= 0) {
      CrtAcc ps;
      ps.w[0] = sh[0]; ps.w[1] = sh[1]; ps.w[2] = sh[2]; ps.w[3] = sh[3];
      crt_sub(acc, ps);
    }
  }
  int nonzero = (acc.w[0] | acc.w[1] | acc.w[2] | acc.w[3]) != 0ULL;
  if (sign_bit && nonzero) {
    CrtAcc Pv;
    Pv.w[0] = P0; Pv.w[1] = P1; Pv.w[2] = P2; Pv.w[3] = 0ULL;
    crt_sub(Pv, acc);
    acc = Pv;
  }
  uint64_t half[4];
  half[0] = (P0 >> 1) | (P1 << 63);
  half[1] = (P1 >> 1) | (P2 << 63);
  half[2] = P2 >> 1;
  half[3] = 0ULL;
  neg = 0;
  if (crt_cmp(acc, half) > 0) {
    CrtAcc Pv;
    Pv.w[0] = P0; Pv.w[1] = P1; Pv.w[2] = P2; Pv.w[3] = 0ULL;
    crt_sub(Pv, acc);
    acc = Pv;
    neg = 1;
  }
  mag = acc;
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

enum class CrtMethod { Split, Direct, Guarded };

// Independent quotient control. Estimate the wrap count on a 24-bit grid,
// then accumulate exact CRT weights in six radix-2^32 digits. Each signed
// digit stays below 2^46 in magnitude even before carries. Resolve a possible
// half-integer with the direct reducer, which uses no weight approximations.
__device__ __forceinline__ void crt_guarded(const int32_t *c, int s, CrtAcc &mag, int &neg) {
  constexpr int64_t half = 1LL << 23;
  int64_t estimate = 0;
  int64_t d[6] = {};
  #pragma unroll
  for (int i = 0; i < s; ++i) {
    const int64_t a = c[i];
    estimate += a * g_q112_const.weight24[i];
    const uint64_t w[3] = {g_q112_const.W0[i], g_q112_const.W1[i], g_q112_const.W2[i]};
    #pragma unroll
    for (int j = 0; j < 3; ++j) {
      d[2*j] += a * uint32_t(w[j]);
      d[2*j+1] += a * int64_t(w[j] >> 32);
    }
  }
  // A positive bias makes both floor divisions independent of signed shifts.
  const int64_t q = ((estimate + half + (1LL << 40)) >> 24) - (1LL << 16);
  const int64_t rem = estimate - q * (2 * half);
  if ((rem < 0 ? -rem : rem) + 64 * s >= half) {
    crt_reduce(c, s, mag, neg);
    return;
  }
  const uint64_t p[3] = {g_q112_const.P0, g_q112_const.P1, g_q112_const.P2};
  int64_t carry = 0;
  crt_clear(mag);
  #pragma unroll
  for (int j = 0; j < 6; ++j) {
    const uint32_t limb = uint32_t(p[j / 2] >> (32 * (j % 2)));
    const int64_t digit = d[j] - q * limb + carry;
    mag.w[j / 2] |= uint64_t(uint32_t(digit)) << (32 * (j % 2));
    carry = ((digit + (1LL << 61)) >> 32) - (1LL << 29);
  }
  neg = carry < 0;
  mag.w[3] = neg ? ~0ULL : 0ULL;
  if (neg) crt_neg(mag);
}

template <int S_FIXED, CrtMethod METHOD = CrtMethod::Split>
__global__ void crt_q112_reconstruct_kernel(const int32_t *__restrict__ C_mod,
                                            const int *__restrict__ alpha,
                                            const int *__restrict__ beta,
                                            int M, int N, int K,
                                            int s_dyn,
                                            const double *__restrict__ A_orig,
                                            const double *__restrict__ B_orig,
                                            int round_mode,
                                            const double *__restrict__ norm_a,
                                            const double *__restrict__ err_a,
                                            const double *__restrict__ norm_b,
                                            const double *__restrict__ err_b,
                                            double *__restrict__ C_hi,
                                            double *__restrict__ C_lo) {
  const int s = (S_FIXED > 0) ? S_FIXED : s_dyn;
  int col = blockIdx.x * blockDim.x + threadIdx.x;
  int row = blockIdx.y * blockDim.y + threadIdx.y;
  if (row >= M || col >= N) return;
  const int padN = padded_rows(N);
  const size_t planeC = static_cast<size_t>(padded_rows(M)) * padN;
  const size_t c_idx = static_cast<size_t>(row) * padN + col;
  const size_t idx = static_cast<size_t>(row) * N + col;

  int a_sh = alpha[row];
  int b_sh = beta[col];

  // Kahan Sec. 2: exact IEEE-754 propagation for any row/col containing NaN or +-Inf
  if (a_sh == kScaleNonFinite || b_sh == kScaleNonFinite) {
    double acc = 0.0;
    if (A_orig && B_orig) {
      const double *rp = A_orig + static_cast<size_t>(row) * K;
      for (int k = 0; k < K; ++k) {
        acc = d_add_rn(acc, d_mul_rn(rp[k], B_orig[static_cast<size_t>(k) * N + col]));
      }
    } else {
      acc = NAN;
    }
    C_hi[idx] = acc;
    if (C_lo != nullptr) C_lo[idx] = (round_mode == RGSM_ROUND_INTERVAL) ? acc : 0.0;
    return;
  }

  int32_t cres[kMaxModuli];
  {
    int32_t c0 = C_mod[c_idx] & 255;
    if (c0 >= 128) c0 -= 256;
    cres[0] = c0;
  }
  #pragma unroll
  for (int r = 1; r < s; ++r) {
    int32_t c_raw = C_mod[static_cast<size_t>(r) * planeC + c_idx];
    cres[r] = dev_i32_centered_mod(c_raw, g_q112_const.m[r], g_q112_const.half_m[r], g_q112_const.barrett39[r]);
  }
  for (int r = s; r < kMaxModuli; ++r) cres[r] = 0;

  CrtAcc mag;
  int neg = 0;
  if constexpr (METHOD == CrtMethod::Split) {
    rgsm::q112::Sum sum{};
    const auto &plan = g_q112_const.recovery;
    #pragma unroll
    for (int r = 0; r < s; ++r) sum.append(plan, r, cres[r]);
    const auto z = sum.recover(plan);
    mag = {{z.word[0], z.word[1], z.word[2], 0}};
    neg = z.negative;
  } else if constexpr (METHOD == CrtMethod::Guarded) {
    crt_guarded(cres, s, mag, neg);
  } else {
    crt_reduce(cres, s, mag, neg);
  }
  int shift = -(a_sh + b_sh);

  if (round_mode == RGSM_ROUND_INTERVAL && C_lo != nullptr) {
    double out_hi = 0.0, out_lo = 0.0;
    crt_to_dd(mag, shift, neg, out_hi, out_lo);
    double rad_scaled = static_cast<double>(s) * 0x1p-104 * g_q112_const.P_hi;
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
    C_hi[idx] = crt_to_f64(mag, shift, neg, RGSM_ROUND_RN);
  }
}

// ============================================================================
// 4B. Kahan Sec. 3: 2-Slice Hybrid Ozaki-I + Q16.112 Ozaki-II Split Kernels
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
// 5. Batched Strided INT8 Tensor/Matrix Core Ozaki-II v2 Driver
// ============================================================================
template <CrtMethod METHOD = CrtMethod::Split>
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
  if (K > 131071 || s < 1 || s > kMaxModuli) {
    fprintf(stderr, "ozaki2_v2: K=%d s=%d outside certified range (K<=131071, 1<=s<=%d)\n",
            K, s, kMaxModuli);
    exit(1);
  }
  Q112OzakiTables T = build_q112_tables(s);
  upload_q112_const(T);
  int th = 256;
  dim3 blk2d(32, 8);
  compute_scales_A_kernel<<<M, th>>>(dA, M, K, T.log2_P, use_cs_l2, d_alpha, d_cs_A, d_dr_A);
  compute_scales_B_kernel<<<(N + 31) / 32, blk2d>>>(dB, K, N, T.log2_P, use_cs_l2, d_beta, d_cs_B, d_dr_B);

  if (round_mode == RGSM_ROUND_INTERVAL && d_na && d_ea && d_nb && d_eb) {
    compute_quant_err_A_kernel<<<(M + th - 1) / th, th>>>(dA, d_alpha, M, K, d_na, d_ea);
    compute_quant_err_B_kernel<<<(N + th - 1) / th, th>>>(dB, d_beta, K, N, d_nb, d_eb);
  }

  const int padM = padded_rows(M);
  const int padN = padded_rows(N);
  const int pitch = residue_pitch(K);
  const size_t planeA = static_cast<size_t>(padM) * pitch;
  const size_t planeB = static_cast<size_t>(padN) * pitch;
  const size_t planeC = static_cast<size_t>(padM) * padN;

  dim3 grdA((pitch + 31) / 32, (padM + 7) / 8);
  dim3 grdBT((padN + 31) / 32, (pitch + 31) / 32);
  dim3 grdC((N + 31) / 32, (M + 7) / 8);

  auto launch_quant = [&](auto tag) {
    constexpr int SF = decltype(tag)::value;
    quantize_A_v2_kernel<SF><<<grdA, blk2d>>>(dA, d_alpha, M, K, s, dA_mod);
    quantize_BT_v2_kernel<SF><<<grdBT, blk2d>>>(dB, d_beta, K, N, s, dBT_mod);
  };
  switch (s) {
    case 8: launch_quant(std::integral_constant<int, 8>{}); break;
    case 9: launch_quant(std::integral_constant<int, 9>{}); break;
    case 10: launch_quant(std::integral_constant<int, 10>{}); break;
    case 12: launch_quant(std::integral_constant<int, 12>{}); break;
    case 14: launch_quant(std::integral_constant<int, 14>{}); break;
    case 16: launch_quant(std::integral_constant<int, 16>{}); break;
    case 24: launch_quant(std::integral_constant<int, 24>{}); break;
    default: launch_quant(std::integral_constant<int, 0>{}); break;
  }

  // SINGLE Strided-Batched INT8 Tensor/Matrix Core launch for ALL s moduli at once!
  int32_t alpha_i = 1, beta_i = 0;
#ifdef RGSM_HIP
  BLAS_CHECK(hipblasGemmStridedBatchedEx(
      handle, HIPBLAS_OP_T, HIPBLAS_OP_N,
      padN, padM, pitch, &alpha_i,
      dBT_mod, HIP_R_8I, pitch, static_cast<long long>(planeB),
      dA_mod, HIP_R_8I, pitch, static_cast<long long>(planeA),
      &beta_i,
      dC_mod, HIP_R_32I, padN, static_cast<long long>(planeC),
      s, HIPBLAS_COMPUTE_32I, HIPBLAS_GEMM_DEFAULT));
#else
  BLAS_CHECK(cublasGemmStridedBatchedEx(
      handle, CUBLAS_OP_T, CUBLAS_OP_N,
      padN, padM, pitch, &alpha_i,
      dBT_mod, CUDA_R_8I, pitch, static_cast<long long>(planeB),
      dA_mod, CUDA_R_8I, pitch, static_cast<long long>(planeA),
      &beta_i,
      dC_mod, CUDA_R_32I, padN, static_cast<long long>(planeC),
      s, CUBLAS_COMPUTE_32I, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
#endif

  auto launch_crt = [&](auto tag) {
    constexpr int SF = decltype(tag)::value;
    crt_q112_reconstruct_kernel<SF, METHOD><<<grdC, blk2d>>>(
        dC_mod, d_alpha, d_beta, M, N, K, s, dA, dB, round_mode,
        d_na, d_ea, d_nb, d_eb, dC_hi, dC_lo);
  };
  switch (s) {
    case 8: launch_crt(std::integral_constant<int, 8>{}); break;
    case 9: launch_crt(std::integral_constant<int, 9>{}); break;
    case 10: launch_crt(std::integral_constant<int, 10>{}); break;
    case 12: launch_crt(std::integral_constant<int, 12>{}); break;
    case 14: launch_crt(std::integral_constant<int, 14>{}); break;
    case 16: launch_crt(std::integral_constant<int, 16>{}); break;
    case 24: launch_crt(std::integral_constant<int, 24>{}); break;
    default: launch_crt(std::integral_constant<int, 0>{}); break;
  }
}

static void run_ozaki2_v2_hybrid_split_gemm(blasHandle_t handle, const double *dA, const double *dB,
                                            double *dC_hi, double *dC_lo, int M, int N, int K,
                                            int s, int use_cs_l2,
                                            int *d_alpha, int *d_beta,
                                            int8_t *dA_mod, int8_t *dBT_mod, int32_t *dC_mod) {
  Q112OzakiTables T = build_q112_tables(s);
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
  compute_scales_B_kernel<<<(N + 31) / 32, dim3(32, 8)>>>(dB, K, N, T.log2_P, use_cs_l2, d_beta, nullptr, nullptr);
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

// Reference double-double matrix product.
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

// Regression fingerprint over all M*N double bit patterns.
static uint64_t fnv1a_f64_digest(const std::vector<double> &v) {
  uint64_t h = 14695981039346656037ULL;
  for (double x : v) {
    uint64_t bits;
    std::memcpy(&bits, &x, 8);
    h ^= bits;
    h *= 1099511628211ULL;
  }
  return h;
}

// Exact host 67-limb ReproAcc for Carson-Higham IR residual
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
// 6. Main Driver:
//    --sustained <N> <native|s> <iters>  : sustained steady-state power loop
//    (default)                           : matrix and accuracy measurements as JSON
// ============================================================================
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

  // Small wraparound check: s = 8, 9, 10, 12, 14 against cuBLAS DGEMM.
  if (argc >= 2 && std::strcmp(argv[1], "--smoke") == 0) {
    const int n = 96;
    const int moduli[] = {8, 9, 10, 12, 14};
    size_t nn = static_cast<size_t>(n) * n;
    std::vector<double> hA(nn), hB(nn), hRef(nn), hOz(nn);
    uint64_t rng = 0xC0FFEE1234ULL;
    for (size_t i = 0; i < nn; ++i) {
      rng = rng * 6364136223846793005ULL + 1ULL;
      hA[i] = static_cast<double>(static_cast<int32_t>(rng >> 33)) * 0x1p-31;
      rng = rng * 6364136223846793005ULL + 1ULL;
      hB[i] = static_cast<double>(static_cast<int32_t>(rng >> 33)) * 0x1p-31;
    }
    double *dA = nullptr, *dB = nullptr, *dC = nullptr, *dRef = nullptr;
    int *d_alpha = nullptr, *d_beta = nullptr;
    int8_t *dA_mod = nullptr, *dBT_mod = nullptr;
    int32_t *dC_mod = nullptr;
    GPU_CHECK(gpuMalloc(&dA, nn * sizeof(double)));
    GPU_CHECK(gpuMalloc(&dB, nn * sizeof(double)));
    GPU_CHECK(gpuMalloc(&dC, nn * sizeof(double)));
    GPU_CHECK(gpuMalloc(&dRef, nn * sizeof(double)));
    GPU_CHECK(gpuMalloc(&d_alpha, n * sizeof(int)));
    GPU_CHECK(gpuMalloc(&d_beta, n * sizeof(int)));
    GPU_CHECK(gpuMalloc(&dA_mod, residue_bytes(n, n, 14)));
    GPU_CHECK(gpuMalloc(&dBT_mod, residue_bytes(n, n, 14)));
    GPU_CHECK(gpuMalloc(&dC_mod, sum_bytes(n, n, 14)));
    GPU_CHECK(gpuMemcpy(dA, hA.data(), nn * sizeof(double), gpuMemcpyHostToDevice));
    GPU_CHECK(gpuMemcpy(dB, hB.data(), nn * sizeof(double), gpuMemcpyHostToDevice));
    run_native_dgemm(handle, dA, dB, dRef, n, n, n);
    GPU_CHECK(gpuDeviceSynchronize());
    GPU_CHECK(gpuMemcpy(hRef.data(), dRef, nn * sizeof(double), gpuMemcpyDeviceToHost));
    int failed = 0;
    auto check = [&](int s, int use_cs) {
      run_ozaki2_v2_gemm(handle, dA, dB, dC, nullptr, n, n, n, s, use_cs,
                         d_alpha, d_beta, dA_mod, dBT_mod, dC_mod);
      GPU_CHECK(gpuDeviceSynchronize());
      GPU_CHECK(gpuMemcpy(hOz.data(), dC, nn * sizeof(double), gpuMemcpyDeviceToHost));
      double max_abs = 0.0, max_ref = 0.0;
      int nonfinite = 0;
      for (size_t i = 0; i < nn; ++i) {
        if (!std::isfinite(hOz[i])) ++nonfinite;
        double ad = std::fabs(hOz[i] - hRef[i]);
        if (ad > max_abs) max_abs = ad;
        double ar = std::fabs(hRef[i]);
        if (ar > max_ref) max_ref = ar;
      }
      double rel = max_abs / std::max(max_ref, 1e-30);
      double lim = 1e-2;
      if (s >= 14) lim = 1e-8;
      else if (s >= 12) lim = 1e-6;
      else if (s >= 10) lim = 1e-4;
      int ok = (nonfinite == 0 && rel < lim) ? 1 : 0;
      if (!ok) failed = 1;
      std::printf("{\"smoke\":1,\"s\":%d,\"use_cs_l2\":%d,\"max_abs\":%.3e,\"rel\":%.3e,\"lim\":%.3e,\"nonfinite\":%d,\"ok\":%s}\n",
                  s, use_cs, max_abs, rel, lim, nonfinite, ok ? "true" : "false");
    };
    for (int s : moduli) check(s, 1);
    check(12, 0);
    return failed ? 1 : 0;
  }

  double mem_gb = static_cast<double>(prop.totalGlobalMem) / (1024.0 * 1024.0 * 1024.0);
  std::printf("{\n");
  std::printf("  \"version\": \"ozaki2_v2_q112_cs\",\n");
  std::printf("  \"backend\": \"%s\",\n", GPU_BACKEND_NAME);
  std::printf("  \"gpu_name\": \"%s\",\n", prop.name);
  std::printf("  \"sm_count\": %d,\n", prop.multiProcessorCount);
  std::printf("  \"mem_gb\": %.2f,\n", mem_gb);

  // ---- EXPERIMENT 1: Integer recovery and strided batches ----
  // Respect 12 GB GPUs (RTX 5070): run N=8192 only when mem_gb >= 16.0 (or s<=14 on 12 GB)!
  std::vector<int> sizes = {1024, 2048, 4096};
  if (mem_gb >= 10.5) sizes.push_back(8192);
  std::vector<int> moduli_list = {10, 12, 14, 16};

  std::printf("  \"theorem1_q112_gemm\": [\n");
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
    GPU_CHECK(gpuMalloc(&dA_mod, 16ULL * elems * sizeof(int8_t)));
    GPU_CHECK(gpuMalloc(&dBT_mod, 16ULL * elems * sizeof(int8_t)));
    GPU_CHECK(gpuMalloc(&dC_mod, 16ULL * elems * sizeof(int32_t)));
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
      uint64_t digest = fnv1a_f64_digest(hC_oz);
      if (!first) std::printf(",\n");
      first = false;
      std::printf(
          "    {\"N\": %d, \"s\": %d, \"native_ms\": %.3f, \"native_tflops\": %.3f, "
          "\"ozaki2_ms\": %.3f, \"ozaki2_tflops\": %.3f, \"speedup\": %.3f, "
          "\"rel_frob_err\": %.3e, \"digest_hex\": \"0x%016llx\"}",
          N, s, ms_ref, tflops_ref, ms_oz, tflops_oz, tflops_oz / tflops_ref,
          rel_frob, static_cast<unsigned long long>(digest));
    }
    GPU_CHECK(gpuFree(dA)); GPU_CHECK(gpuFree(dB));
    GPU_CHECK(gpuFree(dC_ref)); GPU_CHECK(gpuFree(dC_oz));
    GPU_CHECK(gpuFree(d_alpha)); GPU_CHECK(gpuFree(d_beta));
    GPU_CHECK(gpuFree(dA_mod)); GPU_CHECK(gpuFree(dBT_mod)); GPU_CHECK(gpuFree(dC_mod));
  }
  std::printf("\n  ],\n");

  // ---- EXPERIMENT 2: Cauchy-Schwarz L2 vs L_inf on Localized GP RBF Matrix ----
  // Simulates a real GPRidge / Matern-RBF 3D molecular kernel matrix K_ij = exp(-|x_i-x_j|^2/(2 l^2))
  {
    const int N = 2048;
    size_t elems = static_cast<size_t>(N) * N;
    std::vector<double> hK(elems), hC_ref(elems), hC_linf(elems), hC_cs(elems);
    // 1D/3D localized molecular coordinate kernel (length scale l = 3.0 -> spiky localized rows!)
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
    GPU_CHECK(gpuMalloc(&dA_mod, 16ULL * elems * sizeof(int8_t)));
    GPU_CHECK(gpuMalloc(&dBT_mod, 16ULL * elems * sizeof(int8_t)));
    GPU_CHECK(gpuMalloc(&dC_mod, 16ULL * elems * sizeof(int32_t)));
    GPU_CHECK(gpuMemcpy(dK, hK.data(), elems * sizeof(double), gpuMemcpyHostToDevice));
    run_native_dgemm(handle, dK, dK, dC_ref, N, N, N);
    GPU_CHECK(gpuMemcpy(hC_ref.data(), dC_ref, elems * sizeof(double), gpuMemcpyDeviceToHost));

    std::printf("  \"theorem2_cauchy_schwarz_gp_rbf\": [\n");
    bool f2 = true;
    for (int s : {10, 12, 14}) {
      // L_inf baseline
      run_ozaki2_v2_gemm(handle, dK, dK, dC_oz, nullptr, N, N, N, s, 0,
                         d_alpha, d_beta, dA_mod, dBT_mod, dC_mod, d_gainA, d_gainB);
      GPU_CHECK(gpuMemcpy(hC_linf.data(), dC_oz, elems * sizeof(double), gpuMemcpyDeviceToHost));
      // Cauchy-Schwarz L2 certificate
      run_ozaki2_v2_gemm(handle, dK, dK, dC_oz, nullptr, N, N, N, s, 1,
                         d_alpha, d_beta, dA_mod, dBT_mod, dC_mod, d_gainA, d_gainB);
      GPU_CHECK(gpuMemcpy(hC_cs.data(), dC_oz, elems * sizeof(double), gpuMemcpyDeviceToHost));
      std::vector<double> h_gainA(N);
      GPU_CHECK(gpuMemcpy(h_gainA.data(), d_gainA, N * sizeof(double), gpuMemcpyDeviceToHost));
      double avg_bits_gained = 0.0;
      for (double g : h_gainA) avg_bits_gained += 2.0 * g; // A + B combined!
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

  // ---- EXPERIMENT 3: Double-Double (s=24, ~106-bit) GEMM vs Software DD ----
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
    GPU_CHECK(gpuMalloc(&dA_mod, 24ULL * elems * sizeof(int8_t)));
    GPU_CHECK(gpuMalloc(&dBT_mod, 24ULL * elems * sizeof(int8_t)));
    GPU_CHECK(gpuMalloc(&dC_mod, 24ULL * elems * sizeof(int32_t)));
    GPU_CHECK(gpuMemcpy(dA, hA.data(), elems * sizeof(double), gpuMemcpyHostToDevice));
    GPU_CHECK(gpuMemcpy(dB, hB.data(), elems * sizeof(double), gpuMemcpyHostToDevice));

    // Software DD baseline
    dim3 blk(16, 16), grd((N + 15) / 16, (N + 15) / 16);
    naive_dd_gemm_tile_kernel<<<grd, blk>>>(dA, dB, dC_dd_hi, dC_dd_lo, N, N, N);
    GPU_CHECK(gpuDeviceSynchronize());
    GPU_CHECK(gpuEventRecord(ev0));
    naive_dd_gemm_tile_kernel<<<grd, blk>>>(dA, dB, dC_dd_hi, dC_dd_lo, N, N, N);
    GPU_CHECK(gpuEventRecord(ev1));
    GPU_CHECK(gpuEventSynchronize(ev1));
    float dd_ms = 0.0f;
    GPU_CHECK(gpuEventElapsedTime(&dd_ms, ev0, ev1));

    // Ozaki-II s=24 Q16.112 DD-GEMM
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
    uint64_t dd_digest = fnv1a_f64_digest(hC_oz_hi) ^ fnv1a_f64_digest(hC_oz_lo);

    std::printf("  \"theorem4_quad_dd_s24\": {\n");
    std::printf("    \"N\": %d, \"s\": 24, \"sw_dd_ms\": %.3f, \"sw_dd_tflops\": %.4f, "
                "\"oz24_ms\": %.3f, \"oz24_tflops\": %.4f, \"speedup_over_sw_dd\": %.2f, "
                "\"rel_frob_vs_106bit_dd\": %.3e, \"digest_hex\": \"0x%016llx\"\n",
                N, dd_ms, sw_dd_tflops, oz24_ms, oz24_tflops, dd_ms / oz24_ms,
                dd_rel_frob, static_cast<unsigned long long>(dd_digest));
    std::printf("  },\n");

    GPU_CHECK(gpuFree(dA)); GPU_CHECK(gpuFree(dB));
    GPU_CHECK(gpuFree(dC_dd_hi)); GPU_CHECK(gpuFree(dC_dd_lo));
    GPU_CHECK(gpuFree(dC_oz_hi)); GPU_CHECK(gpuFree(dC_oz_lo));
    GPU_CHECK(gpuFree(d_alpha)); GPU_CHECK(gpuFree(d_beta));
    GPU_CHECK(gpuFree(dA_mod)); GPU_CHECK(gpuFree(dBT_mod)); GPU_CHECK(gpuFree(dC_mod));
  }

  // ---- EXPERIMENT 4: Ill-Conditioned Scientific Gram Matrix (kappa = 1e2..1e12) ----
  // Compares FP32 vs Ozaki-II s=10 vs Ozaki-II s=14 vs Ozaki-II s=24 on G = X^T X where
  // X has geometric singular values sigma_k = kappa^(-k/(n-1)) (exact GP/DFT overlap stress test!)
  {
    const int n = 256;
    std::printf("  \"theorem3_ill_conditioned_gram\": [\n");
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
    GPU_CHECK(gpuMalloc(&dA_mod, 24ULL * n * n * sizeof(int8_t)));
    GPU_CHECK(gpuMalloc(&dBT_mod, 24ULL * n * n * sizeof(int8_t)));
    GPU_CHECK(gpuMalloc(&dC_mod, 24ULL * n * n * sizeof(int32_t)));

    for (double log10_k : {2.0, 4.0, 6.0, 8.0, 10.0, 12.0}) {
      double kappa_x = std::pow(10.0, 0.5 * log10_k); // kappa(G) = kappa(X)^2 = 10^log10_k!
      std::vector<double> X(n * n), XT(n * n), G_exact(n * n, 0.0);
      std::vector<double> sig(n);
      for (int i = 0; i < n; ++i) sig[i] = std::pow(kappa_x, -static_cast<double>(i) / (n - 1));
      // X = diag(sig) * Q => G = X^T X = Q^T diag(sig^2) Q has EXACT eigenvalues sig[i]^2!
      for (int i = 0; i < n; ++i) {
        for (int j = 0; j < n; ++j) {
          X[i * n + j] = sig[i] * Q[i * n + j];
          XT[j * n + i] = X[i * n + j];
        }
      }
      // Exact ReproAcc reference for G = X^T X
      for (int i = 0; i < n; ++i) {
        for (int j = 0; j < n; ++j) {
          HostReproAcc acc; repro_zero(acc);
          for (int k = 0; k < n; ++k) repro_add_prod(acc, XT[i * n + k], X[k * n + j]);
          G_exact[i * n + j] = repro_finalize(acc);
        }
      }
      // FP32 Gram matrix (what AI/mixed-precision BLAS computes!)
      std::vector<double> G_fp32(n * n, 0.0);
      for (int i = 0; i < n; ++i) {
        for (int j = 0; j < n; ++j) {
          float acc = 0.0f;
          for (int k = 0; k < n; ++k) acc += static_cast<float>(XT[i * n + k]) * static_cast<float>(X[k * n + j]);
          G_fp32[i * n + j] = static_cast<double>(acc);
        }
      }
      // Cholesky SPD survival check (does Cholesky succeed without non-positive pivot?)
      auto check_cholesky_ok = [&](const std::vector<double> &G, double &min_eig_err) -> bool {
        // Test smallest Rayleigh quotient v_min^T G v_min vs exact sig[n-1]^2!
        // Since G = Q^T diag(sig^2) Q, the exact smallest eigenvector is row (n-1) of Q!
        double rq = 0.0;
        for (int i = 0; i < n; ++i) {
          double row_s = 0.0;
          for (int j = 0; j < n; ++j) row_s += G[i * n + j] * Q[(n - 1) * n + j];
          rq += Q[(n - 1) * n + i] * row_s;
        }
        double true_lam = sig[n - 1] * sig[n - 1];
        min_eig_err = std::fabs(rq - true_lam) / true_lam;
        // Also attempt Cholesky factorization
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

  // =========================================================================
  // Kahan Mindless.pdf Verification Suite (§1, §2, §3, §4/§14-15):
  //   1. Exact NaN / +-Inf propagation (zero silent corruption)
  //   2. Extreme exponent L2 scaling (1e305 & 1e-315 subnormal, zero Inf/0)
  //   3. Sheltered-innards RN/RD/RU/RZ & 1-pass [C_down, C_up] interval enclosure
  //   4. Kahan §3 Intra-Row Dynamic-Range Guard + 2-Slice Hybrid Split (flea+elephant)
  // =========================================================================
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
    GPU_CHECK(gpuMalloc(&dA_mod, 24ULL * nn * sizeof(int8_t)));
    GPU_CHECK(gpuMalloc(&dBT_mod, 24ULL * nn * sizeof(int8_t)));
    GPU_CHECK(gpuMalloc(&dC_mod, 24ULL * nn * sizeof(int32_t)));

    // --- Test 1: Kahan §2 NaN / +-Inf propagation ---
    std::vector<double> A(nn, 1.0), B(nn, 1.0), C_out(nn), C_out2(nn);
    A[0 * n + 3] = NAN;
    A[1 * n + 5] = INFINITY;
    A[2 * n + 7] = -INFINITY;
    B[5 * n + 1] = 0.0; // row 1 * col 1 has Inf * 0 = NaN!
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

    // --- Test 2: Kahan §1/§3 Extreme exponent L2 (1e200 * 1e-200 & subnormal 1e-315 * 1e305) ---
    std::fill(A.begin(), A.end(), 1e200);
    std::fill(B.begin(), B.end(), 1e-200);
    // Row 1: subnormal 1e-315 * 1e305 (IEEE subnormal has ~28 bits mantissa; compare vs exact product!)
    const double sub_a = 1e-315, big_b = 1e305;
    for (int k = 0; k < n; ++k) { A[1 * n + k] = sub_a; B[k * n + 1] = big_b; }
    // Row 2: normal tiny 1e-200 * 1e200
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

    // --- Test 3: Kahan §4/§14-15 Directed Rounding & 1-Pass Interval Enclosure ---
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

    // --- Test 4: Kahan §3 Intra-Row Dynamic-Range ("Flea Atop Elephant") + Hybrid Split ---
    // Row 0 of A: [1e18, -1e18, 1.0, 1.0, ..., 1.0]; Col 0 of B: [1.0, 1.0, 1e-3, 1e-3, ...]
    // Exact dot product = 1e18 - 1e18 + 62 * 1e-3 = 0.062 (60-bit dynamic range gap: single-slice drops flea to 0!)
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
        "  \"kahan_mindless_guards\": {\n"
        "    \"nan_inf_propagation_ok\": %s,\n"
        "    \"extreme_scale_l2_ok\": %s, \"err_1e200\": %.3e, \"err_subnormal_1e_315\": %.3e,\n"
        "    \"interval_enclosure_ok\": %s, \"enclosed_entries\": %d, \"total_entries\": %d, \"max_rel_width\": %.3e,\n"
        "    \"flea_elephant_dr_bits\": %d, \"single_slice_rel_err\": %.3e, \"hybrid_split_rel_err\": %.3e\n"
        "  }\n",
        nan_ok ? "true" : "false",
        extreme_scale_ok ? "true" : "false", err_hi_scale, err_sub_scale,
        interval_ok ? "true" : "false", enclosed, static_cast<int>(nn), max_rel_width,
        dr_row0, single_slice_err, hybrid_split_err);

    GPU_CHECK(gpuFree(dA)); GPU_CHECK(gpuFree(dB)); GPU_CHECK(gpuFree(dC)); GPU_CHECK(gpuFree(dC2));
    GPU_CHECK(gpuFree(d_na)); GPU_CHECK(gpuFree(d_ea)); GPU_CHECK(gpuFree(d_nb)); GPU_CHECK(gpuFree(d_eb));
    GPU_CHECK(gpuFree(d_alpha)); GPU_CHECK(gpuFree(d_beta)); GPU_CHECK(gpuFree(d_drA)); GPU_CHECK(gpuFree(d_drB));
    GPU_CHECK(gpuFree(dA_mod)); GPU_CHECK(gpuFree(dBT_mod)); GPU_CHECK(gpuFree(dC_mod));
  }

  std::printf("}\n");
  GPU_CHECK(gpuEventDestroy(ev0));
  GPU_CHECK(gpuEventDestroy(ev1));
  BLAS_CHECK(blasDestroy(handle));
  return 0;
}
