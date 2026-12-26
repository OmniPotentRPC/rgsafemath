// SPDX-License-Identifier: MIT
// Copyright (c) OmniPotentRPC / rgsafemath contributors
//
// Drop-in gpridge (TheochemUI/gpr_optim) TrainingProductApi.h v1 C ABI plugin
// powered by rgsafemath Theorems 1 & 2:
//   - Theorem 1 : Zero-FP64-Loop Q16.112 Fixed-Point CRT + Barrett39 + Exact IEEE-754 Bit-Extraction
//   - Theorem 2 : Cauchy-Schwarz Online L2-Scaled Dynamic-Range Certificate (ideal for GP RBF kernels!)
//   - Single Strided-Batched INT8 Tensor/Matrix Core GEMM (CUDA cuBLAS + ROCm hipBLAS)
//
// Build (CUDA shared library):
//   nvcc -O3 -std=c++17 --fmad=false -Xcompiler -fPIC -shared \
//     -gencode arch=compute_89,code=sm_89 ... \
//     rgsafemath_gpr_training_product.cu -o librgsafemath_gpr_training_product.so -lcublas
// Build (HIP/ROCm shared library):
//   hipcc -O3 -std=c++17 -ffp-contract=off -fPIC -shared --offload-arch=gfx90a -x hip \
//     rgsafemath_gpr_training_product.cu -o librgsafemath_gpr_training_product.so -lhipblas
//
// Usage with gpridge / gpr_optim:
//   gpr_neb --training-product-library /path/to/librgsafemath_gpr_training_product.so ...
//   (Optional env: RGSAFEMATH_MODULI=14 [10..24], RGSAFEMATH_CS_L2=1 [0|1])

#include <stddef.h>
#include <stdint.h>
#include <algorithm>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#if defined(RGSM_WASM_CPU)
#include "rgsafemath_wasm_cuda.h"
#define GPU_MALLOC cudaMalloc
#define GPU_FREE cudaFree
#define GPU_COPY_2D cudaMemcpy2D
#define GPU_GET_DEVICE cudaGetDevice
#define GPU_SET_DEVICE cudaSetDevice
#define GPU_SYNC cudaDeviceSynchronize
#define BLAS_CREATE cublasCreate
#define BLAS_DESTROY cublasDestroy
using BlasHandle = cublasHandle_t;
constexpr auto kToDevice = cudaMemcpyHostToDevice;
constexpr auto kToHost = cudaMemcpyDeviceToHost;
static inline long long __double_as_longlong(double x) {
  long long bits = 0;
  std::memcpy(&bits, &x, sizeof(bits));
  return bits;
}
using std::isfinite;
#elif defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__) || defined(__HIP__)
#define RGSM_HIP 1
#include <hip/hip_runtime.h>
#include <hipblas/hipblas.h>
#define RGSM_LAUNCH(kernel, n, ...) kernel<<<((n) + 255) / 256, 256>>>(__VA_ARGS__)
#define GPU_MALLOC hipMalloc
#define GPU_FREE hipFree
#define GPU_COPY_2D hipMemcpy2D
#define GPU_GET_DEVICE hipGetDevice
#define GPU_SET_DEVICE hipSetDevice
#define GPU_SYNC hipDeviceSynchronize
#define BLAS_CREATE hipblasCreate
#define BLAS_DESTROY hipblasDestroy
using BlasHandle = hipblasHandle_t;
constexpr auto kToDevice = hipMemcpyHostToDevice;
constexpr auto kToHost = hipMemcpyDeviceToHost;
#else
#include <cuda_runtime.h>
#include <cublas_v2.h>
#define RGSM_LAUNCH(kernel, n, ...) kernel<<<((n) + 255) / 256, 256>>>(__VA_ARGS__)
#define GPU_MALLOC cudaMalloc
#define GPU_FREE cudaFree
#define GPU_COPY_2D cudaMemcpy2D
#define GPU_GET_DEVICE cudaGetDevice
#define GPU_SET_DEVICE cudaSetDevice
#define GPU_SYNC cudaDeviceSynchronize
#define BLAS_CREATE cublasCreate
#define BLAS_DESTROY cublasDestroy
using BlasHandle = cublasHandle_t;
constexpr auto kToDevice = cudaMemcpyHostToDevice;
constexpr auto kToHost = cudaMemcpyDeviceToHost;
#endif

extern "C" {
void* gpr_training_product_create_v1(char* error, size_t capacity);
void  gpr_training_product_destroy_v1(void* workspace);
int   gpr_training_product_gemm_v1(void* workspace, int transpose_a,
                                   int transpose_b, int64_t m, int64_t n,
                                   int64_t k, double alpha, const double* a,
                                   int64_t lda, const double* b, int64_t ldb,
                                   double beta, double* c, int64_t ldc,
                                   char* error, size_t capacity);
}

namespace {

constexpr int kMaxModuli = 24;
constexpr int kScaleNonFinite = INT_MIN;
static const int kModuliHost[kMaxModuli] = {
    256, 243, 251, 241, 239, 233, 229, 227,
    223, 211, 199, 197, 193, 191, 181, 179,
    173, 169, 167, 163, 157, 151, 149, 139
};

__host__ __device__ __forceinline__ double d_add_rn(double a, double b) {
#if defined(__CUDA_ARCH__)
  return __dadd_rn(a, b);
#else
  return a + b;
#endif
}
__host__ __device__ __forceinline__ double d_mul_rn(double a, double b) {
#if defined(__CUDA_ARCH__)
  return __dmul_rn(a, b);
#else
  return a * b;
#endif
}
__host__ __device__ __forceinline__ double d_fma_rn(double a, double b, double c) {
#if defined(__CUDA_ARCH__)
  return __fma_rn(a, b, c);
#else
  return fma(a, b, c);
#endif
}
__device__ __forceinline__ uint64_t dev_umul64hi(uint64_t a, uint64_t b) {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
  return __umul64hi(a, b);
#else
  return static_cast<uint64_t>((static_cast<unsigned __int128>(a) * b) >> 64);
#endif
}

struct DD { double hi, lo; };
__host__ __device__ __forceinline__ DD two_sum(double a, double b) {
  double s = d_add_rn(a, b);
  double v = d_add_rn(s, -a);
  double e = d_add_rn(d_add_rn(a, -d_add_rn(s, -v)), d_add_rn(b, -v));
  return {s, e};
}
__host__ __device__ __forceinline__ DD two_prod(double a, double b) {
  double p = d_mul_rn(a, b);
  double e = d_fma_rn(a, b, -p);
  return {p, e};
}
__host__ __device__ __forceinline__ DD dd_add(DD a, DD b) {
  DD s = two_sum(a.hi, b.hi);
  double lo = d_add_rn(d_add_rn(s.lo, a.lo), b.lo);
  return two_sum(s.hi, lo);
}
__host__ __device__ __forceinline__ DD dd_mul(DD a, DD b) {
  DD p = two_prod(a.hi, b.hi);
  double lo = d_add_rn(p.lo, d_add_rn(d_mul_rn(a.hi, b.lo), d_mul_rn(a.lo, b.hi)));
  return two_sum(p.hi, lo);
}

struct Q112Tables {
  int s;
  int m[kMaxModuli];
  int half_m[kMaxModuli];
  int64_t barrett39[kMaxModuli];
  uint64_t inv64[kMaxModuli];
  uint64_t omega_hi[kMaxModuli];
  uint64_t omega_lo[kMaxModuli];
  double P_hi;
  double P_lo;
  double log2_P;
};

static int mod_inv_i32(int a, int m) {
  int t = 0, newt = 1, r = m, newr = a % m;
  if (newr < 0) newr += m;
  while (newr != 0) {
    int q = r / newr;
    int tmp = t - q * newt; t = newt; newt = tmp;
    tmp = r - q * newr; r = newr; newr = tmp;
  }
  if (t < 0) t += m;
  return t;
}

static Q112Tables build_tables(int s) {
  Q112Tables T{};
  T.s = s;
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
  for (int r = 0; r < s; ++r) {
    int mr = T.m[r];
    int Mr_mod_mr = 1;
    for (int j = 0; j < s; ++j) {
      if (j != r) Mr_mod_mr = (Mr_mod_mr * (T.m[j] % mr)) % mr;
    }
    int wr = mod_inv_i32(Mr_mod_mr, mr);
    unsigned __int128 num_hi = static_cast<unsigned __int128>(wr) << 48;
    unsigned __int128 q_hi = num_hi / static_cast<unsigned __int128>(mr);
    unsigned __int128 rem_hi = num_hi % static_cast<unsigned __int128>(mr);
    unsigned __int128 num_lo = (rem_hi << 64) + static_cast<unsigned __int128>(mr / 2);
    unsigned __int128 q_lo = num_lo / static_cast<unsigned __int128>(mr);
    if (q_lo >= (static_cast<unsigned __int128>(1) << 64)) {
      q_lo -= (static_cast<unsigned __int128>(1) << 64);
      q_hi += 1;
    }
    T.omega_hi[r] = static_cast<uint64_t>(q_hi);
    T.omega_lo[r] = static_cast<uint64_t>(q_lo);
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
  uint64_t q = dev_umul64hi(u, inv64);
  uint64_t rem = u - q * static_cast<uint64_t>(m);
  if (rem >= m) rem -= m;
  if (rem >= m) rem -= m;
  return static_cast<uint32_t>(rem);
}

__device__ __forceinline__ int32_t dev_i32_centered_mod(int32_t x, int32_t m, int32_t half_m, int64_t barrett39) {
  int64_t q = (static_cast<int64_t>(x) * barrett39) >> 39;
  int32_t r = x - static_cast<int32_t>(q) * m;
  if (r > half_m) r -= m;
  if (r > half_m) r -= m;
  if (r < -half_m) r += m;
  if (r < -half_m) r += m;
  return r;
}

__device__ __forceinline__ void quantize_f64_all_moduli(
    double x, int sh_scale, const Q112Tables &T, int8_t *out_base, size_t stride, size_t idx) {
  uint64_t bits = static_cast<uint64_t>(__double_as_longlong(x));
  int sign = static_cast<int>(bits >> 63);
  int exp_raw = static_cast<int>((bits >> 52) & 0x7FFULL);
  uint64_t frac = bits & 0x000FFFFFFFFFFFFFULL;
  if ((exp_raw == 0 && frac == 0) || exp_raw == 0x7FF || sh_scale == kScaleNonFinite) {
    for (int r = 0; r < T.s; ++r) out_base[static_cast<size_t>(r) * stride + idx] = 0;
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
    for (int r = 1; r < T.s; ++r) {
      uint32_t m = static_cast<uint32_t>(T.m[r]);
      int32_t rem = static_cast<int32_t>(dev_u64_mod_barrett(u, m, T.inv64[r]));
      if (sign) rem = -rem;
      if (rem > T.half_m[r]) rem -= T.m[r];
      if (rem < -T.half_m[r]) rem += T.m[r];
      out_base[static_cast<size_t>(r) * stride + idx] = static_cast<int8_t>(rem);
    }
  } else {
    int32_t r0 = (sh >= 8) ? 0 : static_cast<int32_t>((mant << sh) & 255ULL);
    if (sign && r0 != 0) r0 = 256 - r0;
    if (r0 >= 128) r0 -= 256;
    out_base[idx] = static_cast<int8_t>(r0);
    for (int r = 1; r < T.s; ++r) {
      uint32_t m = static_cast<uint32_t>(T.m[r]);
      uint32_t m_rem = dev_u64_mod_barrett(mant, m, T.inv64[r]);
      uint32_t p2 = dev_pow2_mod(sh, m);
      int32_t rem = static_cast<int32_t>((m_rem * p2) % m);
      if (sign) rem = -rem;
      if (rem > T.half_m[r]) rem -= T.m[r];
      if (rem < -T.half_m[r]) rem += T.m[r];
      out_base[static_cast<size_t>(r) * stride + idx] = static_cast<int8_t>(rem);
    }
  }
}

// Column-major operand reader (Kahan §1/§2/§3 hardened: exact power-of-two L2 scaling + NaN/Inf sentinel):
// op(A) is M x K: if trans_a==0, A is col-major M x K -> A[i + k*M]; if trans_a==1, A is col-major K x M -> A[k + i*K].
// op(B) is K x N: if trans_b==0, B is col-major K x N -> B[k + j*K]; if trans_b==1, B is col-major N x K -> B[j + k*N].
__global__ void scales_opA_kernel(const double *__restrict__ A, int M, int K, int trans_a,
                                  double log2_P, int use_cs_l2, int *__restrict__ alpha_out) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= M) return;
  double maxv = 0.0;
  for (int k = 0; k < K; ++k) {
    double raw = trans_a ? A[static_cast<size_t>(i) * K + k]
                         : A[static_cast<size_t>(k) * M + i];
    if (!isfinite(raw)) { alpha_out[i] = kScaleNonFinite; return; }
    double v = fabs(raw);
    if (v > maxv) maxv = v;
  }
  double half_safe = 0.5 * (log2_P - 1.5);
  int sh = 0;
  if (maxv > 0.0) {
    int exp_max = 0;
    frexp(maxv, &exp_max);
    double scaled_sq = 0.0;
    for (int k = 0; k < K; ++k) {
      double raw = trans_a ? A[static_cast<size_t>(i) * K + k]
                           : A[static_cast<size_t>(k) * M + i];
      double s = ldexp(fabs(raw), -exp_max);
      scaled_sq = d_fma_rn(s, s, scaled_sq);
    }
    double l2_sc = sqrt(scaled_sq);
    double bval = use_cs_l2 ? l2_sc : (sqrt(static_cast<double>(K)) * ldexp(maxv, -exp_max));
    int exp_rel = 0;
    frexp(bval, &exp_rel);
    sh = static_cast<int>(floor(half_safe)) - (exp_max + exp_rel) - 1;
  }
  alpha_out[i] = sh;
}

__global__ void scales_opB_kernel(const double *__restrict__ B, int K, int N, int trans_b,
                                  double log2_P, int use_cs_l2, int *__restrict__ beta_out) {
  int j = blockIdx.x * blockDim.x + threadIdx.x;
  if (j >= N) return;
  double maxv = 0.0;
  for (int k = 0; k < K; ++k) {
    double raw = trans_b ? B[static_cast<size_t>(k) * N + j]
                         : B[static_cast<size_t>(j) * K + k];
    if (!isfinite(raw)) { beta_out[j] = kScaleNonFinite; return; }
    double v = fabs(raw);
    if (v > maxv) maxv = v;
  }
  double half_safe = 0.5 * (log2_P - 1.5);
  int sh = 0;
  if (maxv > 0.0) {
    int exp_max = 0;
    frexp(maxv, &exp_max);
    double scaled_sq = 0.0;
    for (int k = 0; k < K; ++k) {
      double raw = trans_b ? B[static_cast<size_t>(k) * N + j]
                           : B[static_cast<size_t>(j) * K + k];
      double s = ldexp(fabs(raw), -exp_max);
      scaled_sq = d_fma_rn(s, s, scaled_sq);
    }
    double l2_sc = sqrt(scaled_sq);
    double bval = use_cs_l2 ? l2_sc : (sqrt(static_cast<double>(K)) * ldexp(maxv, -exp_max));
    int exp_rel = 0;
    frexp(bval, &exp_rel);
    sh = static_cast<int>(floor(half_safe)) - (exp_max + exp_rel) - 1;
  }
  beta_out[j] = sh;
}

// Store A_mod as col-major K x M (i.e. op(A)^T, ld=K) and B_mod as col-major K x N (ld=K).
// Then cuBLAS/hipBLAS: C_mod (col-major M x N, ld=M) = A_mod^T (M x K) * B_mod (K x N)!
__global__ void quantize_opA_kernel(const double *__restrict__ A, const int *__restrict__ alpha,
                                    int M, int K, int trans_a, Q112Tables T,
                                    int8_t *__restrict__ A_mod) {
  size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  size_t tot = static_cast<size_t>(M) * K;
  if (idx >= tot) return;
  int i = static_cast<int>(idx / K);
  int k = static_cast<int>(idx - static_cast<size_t>(i) * K);
  double v = trans_a ? A[static_cast<size_t>(i) * K + k]
                     : A[static_cast<size_t>(k) * M + i];
  quantize_f64_all_moduli(v, alpha[i], T, A_mod, tot, idx);
}

__global__ void quantize_opB_kernel(const double *__restrict__ B, const int *__restrict__ beta,
                                    int K, int N, int trans_b, Q112Tables T,
                                    int8_t *__restrict__ B_mod) {
  size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  size_t tot = static_cast<size_t>(K) * N;
  if (idx >= tot) return;
  int j = static_cast<int>(idx / K);
  int k = static_cast<int>(idx - static_cast<size_t>(j) * K);
  double v = trans_b ? B[static_cast<size_t>(k) * N + j]
                     : B[static_cast<size_t>(j) * K + k];
  quantize_f64_all_moduli(v, beta[j], T, B_mod, tot, idx);
}

// C_mod is col-major M x N (idx = i + j*M). Computes C[idx] = alpha * CRT(C_mod[idx]) + beta * C[idx]
__global__ void crt_q112_axpby_kernel(const int32_t *__restrict__ C_mod,
                                      const int *__restrict__ scA,
                                      const int *__restrict__ scB,
                                      int M, int N, int K,
                                      const double *__restrict__ A, int trans_a,
                                      const double *__restrict__ B, int trans_b,
                                      Q112Tables T,
                                      double alpha_s, double beta_s,
                                      double *__restrict__ C) {
  size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  size_t tot = static_cast<size_t>(M) * N;
  if (idx >= tot) return;

  int j = static_cast<int>(idx / M);
  int i = static_cast<int>(idx - static_cast<size_t>(j) * M);
  int a_sh = scA[i];
  int b_sh = scB[j];
  if (a_sh == kScaleNonFinite || b_sh == kScaleNonFinite) {
    double acc = 0.0;
    for (int k = 0; k < K; ++k) {
      double av = trans_a ? A[static_cast<size_t>(i) * K + k] : A[static_cast<size_t>(k) * M + i];
      double bv = trans_b ? B[static_cast<size_t>(k) * N + j] : B[static_cast<size_t>(j) * K + k];
      acc = d_add_rn(acc, d_mul_rn(av, bv));
    }
    C[idx] = (beta_s == 0.0) ? d_mul_rn(alpha_s, acc)
                             : d_add_rn(d_mul_rn(alpha_s, acc), d_mul_rn(beta_s, C[idx]));
    return;
  }

  int64_t acc_hi = 0;
  uint64_t acc_lo = 0;
  {
    int32_t c0 = C_mod[idx] & 255;
    if (c0 >= 128) c0 -= 256;
    int32_t mag = (c0 < 0) ? -c0 : c0;
    uint64_t o_lo = T.omega_lo[0], o_hi = T.omega_hi[0];
    uint64_t u_lo = o_lo * static_cast<uint64_t>(mag);
    uint64_t u_hi = o_hi * static_cast<uint64_t>(mag) + dev_umul64hi(o_lo, static_cast<uint64_t>(mag));
    if (c0 >= 0) {
      acc_lo = u_lo; acc_hi = static_cast<int64_t>(u_hi);
    } else {
      acc_lo = ~u_lo + 1ULL;
      acc_hi = -static_cast<int64_t>(u_hi) - (u_lo != 0ULL ? 1LL : 0LL);
    }
  }
  for (int r = 1; r < T.s; ++r) {
    int32_t c_raw = C_mod[static_cast<size_t>(r) * tot + idx];
    int32_t c_hat = dev_i32_centered_mod(c_raw, T.m[r], T.half_m[r], T.barrett39[r]);
    int32_t mag = (c_hat < 0) ? -c_hat : c_hat;
    uint64_t o_lo = T.omega_lo[r], o_hi = T.omega_hi[r];
    uint64_t u_lo = o_lo * static_cast<uint64_t>(mag);
    uint64_t u_hi = o_hi * static_cast<uint64_t>(mag) + dev_umul64hi(o_lo, static_cast<uint64_t>(mag));
    if (c_hat >= 0) {
      uint64_t old_lo = acc_lo;
      acc_lo += u_lo;
      acc_hi += static_cast<int64_t>(u_hi) + (acc_lo < old_lo ? 1LL : 0LL);
    } else {
      uint64_t old_lo = acc_lo;
      acc_lo -= u_lo;
      acc_hi -= static_cast<int64_t>(u_hi) + (old_lo < u_lo ? 1LL : 0LL);
    }
  }
  int64_t frac_hi = (acc_hi << 16) >> 16;
  double t0 = static_cast<double>(frac_hi) * 0x1p-48;
  double t1 = static_cast<double>(acc_lo >> 32) * 0x1p-80;
  double t2 = static_cast<double>(acc_lo & 0xFFFFFFFFULL) * 0x1p-112;
  DD f = dd_add(two_sum(t0, t1), {t2, 0.0});
  DD prod = dd_mul(f, {T.P_hi, T.P_lo});

  int shift = -(a_sh + b_sh);
  double val = d_add_rn(ldexp(prod.hi, shift), ldexp(prod.lo, shift));
  if (beta_s == 0.0) {
    C[idx] = d_mul_rn(alpha_s, val);
  } else {
    C[idx] = d_add_rn(d_mul_rn(alpha_s, val), d_mul_rn(beta_s, C[idx]));
  }
}

static void check(int status, const char *op) {
  if (status != 0) throw std::runtime_error(std::string(op) + " returned " + std::to_string(status));
}

struct DevBuf {
  void *ptr = nullptr;
  size_t cap = 0;
  ~DevBuf() { if (ptr) GPU_FREE(ptr); }
  void reserve(size_t bytes) {
    if (bytes <= cap) return;
    if (ptr) check(GPU_FREE(ptr), "device free");
    ptr = nullptr; cap = 0;
    check(GPU_MALLOC(&ptr, bytes), "device alloc");
    cap = bytes;
  }
};

struct Workspace {
  int device = 0;
  int moduli = 14;
  int use_cs_l2 = 1;
  Q112Tables T{};
  BlasHandle handle = nullptr;
  DevBuf dA, dB, dC, dScA, dScB, dAmod, dBmod, dCmod;
  std::vector<double> hostC;
  size_t calls = 0;
  double seconds = 0.0;
  ~Workspace() {
    GPU_SET_DEVICE(device);
    if (handle) BLAS_DESTROY(handle);
    std::fprintf(stderr,
        "[rgsafemath-training-product] Q16.112+CS-L2 calls=%zu wall_seconds=%.6f moduli=%d cs_l2=%d\n",
        calls, seconds, moduli, use_cs_l2);
  }
};

void diagnostic(char *err, size_t cap, const char *msg) {
  if (err && cap) std::snprintf(err, cap, "%s", msg);
}

} // namespace

extern "C" void* gpr_training_product_create_v1(char* error, size_t capacity) {
  try {
    auto st = std::make_unique<Workspace>();
    if (const char *env_s = std::getenv("RGSAFEMATH_MODULI")) {
      int v = std::atoi(env_s);
      if (v >= 8 && v <= kMaxModuli) st->moduli = v;
    }
    if (const char *env_cs = std::getenv("RGSAFEMATH_CS_L2")) {
      st->use_cs_l2 = (std::atoi(env_cs) != 0) ? 1 : 0;
    }
    st->T = build_tables(st->moduli);
    check(GPU_GET_DEVICE(&st->device), "get device");
    check(BLAS_CREATE(&st->handle), "BLAS create");
    return st.release();
  } catch (const std::exception &ex) {
    diagnostic(error, capacity, ex.what());
    return nullptr;
  }
}

extern "C" void gpr_training_product_destroy_v1(void* workspace) {
  delete static_cast<Workspace*>(workspace);
}

extern "C" int gpr_training_product_gemm_v1(
    void* workspace, int transpose_a, int transpose_b,
    int64_t m, int64_t n, int64_t k, double alpha,
    const double* a, int64_t lda, const double* b, int64_t ldb,
    double beta, double* c, int64_t ldc, char* error, size_t capacity) {
  try {
    if (!workspace || !a || !b || !c || m <= 0 || n <= 0 || k <= 0 || ldc < m ||
        (transpose_a != 0 && transpose_a != 1) ||
        (transpose_b != 0 && transpose_b != 1) ||
        !std::isfinite(alpha) || !std::isfinite(beta)) {
      throw std::invalid_argument("invalid rgsafemath training product arguments");
    }
    auto &st = *static_cast<Workspace*>(workspace);
    const auto t0 = std::chrono::steady_clock::now();
    check(GPU_SET_DEVICE(st.device), "set device");

    const int64_t ar = transpose_a ? k : m;
    const int64_t ac = transpose_a ? m : k;
    const int64_t br = transpose_b ? n : k;
    const int64_t bc = transpose_b ? k : n;
    if (lda < ar || ldb < br) throw std::invalid_argument("invalid leading dimension");

    const size_t totA = static_cast<size_t>(m) * k;
    const size_t totB = static_cast<size_t>(k) * n;
    const size_t totC = static_cast<size_t>(m) * n;
    st.dA.reserve(totA * sizeof(double));
    st.dB.reserve(totB * sizeof(double));
    st.dC.reserve(totC * sizeof(double));
    st.dScA.reserve(static_cast<size_t>(m) * sizeof(int));
    st.dScB.reserve(static_cast<size_t>(n) * sizeof(int));
    st.dAmod.reserve(static_cast<size_t>(st.moduli) * totA * sizeof(int8_t));
    st.dBmod.reserve(static_cast<size_t>(st.moduli) * totB * sizeof(int8_t));
    st.dCmod.reserve(static_cast<size_t>(st.moduli) * totC * sizeof(int32_t));

    check(GPU_COPY_2D(st.dA.ptr, ar * sizeof(double), a, lda * sizeof(double),
                      ar * sizeof(double), ac, kToDevice), "copy A");
    check(GPU_COPY_2D(st.dB.ptr, br * sizeof(double), b, ldb * sizeof(double),
                      br * sizeof(double), bc, kToDevice), "copy B");
    if (beta != 0.0) {
      check(GPU_COPY_2D(st.dC.ptr, m * sizeof(double), c, ldc * sizeof(double),
                        m * sizeof(double), n, kToDevice), "copy C");
    }

    RGSM_LAUNCH(scales_opA_kernel, static_cast<int>(m),
        static_cast<const double*>(st.dA.ptr), static_cast<int>(m), static_cast<int>(k),
        transpose_a, st.T.log2_P, st.use_cs_l2, static_cast<int*>(st.dScA.ptr));
    RGSM_LAUNCH(scales_opB_kernel, static_cast<int>(n),
        static_cast<const double*>(st.dB.ptr), static_cast<int>(k), static_cast<int>(n),
        transpose_b, st.T.log2_P, st.use_cs_l2, static_cast<int*>(st.dScB.ptr));
    RGSM_LAUNCH(quantize_opA_kernel, static_cast<int>(totA),
        static_cast<const double*>(st.dA.ptr), static_cast<const int*>(st.dScA.ptr),
        static_cast<int>(m), static_cast<int>(k), transpose_a, st.T,
        static_cast<int8_t*>(st.dAmod.ptr));
    RGSM_LAUNCH(quantize_opB_kernel, static_cast<int>(totB),
        static_cast<const double*>(st.dB.ptr), static_cast<const int*>(st.dScB.ptr),
        static_cast<int>(k), static_cast<int>(n), transpose_b, st.T,
        static_cast<int8_t*>(st.dBmod.ptr));

    int32_t one_i = 1, zero_i = 0;
#ifdef RGSM_HIP
    check(hipblasGemmStridedBatchedEx(
        st.handle, HIPBLAS_OP_T, HIPBLAS_OP_N,
        static_cast<int>(m), static_cast<int>(n), static_cast<int>(k), &one_i,
        st.dAmod.ptr, HIP_R_8I, static_cast<int>(k), static_cast<long long>(totA),
        st.dBmod.ptr, HIP_R_8I, static_cast<int>(k), static_cast<long long>(totB),
        &zero_i,
        st.dCmod.ptr, HIP_R_32I, static_cast<int>(m), static_cast<long long>(totC),
        st.moduli, HIPBLAS_COMPUTE_32I, HIPBLAS_GEMM_DEFAULT), "hipblasGemmStridedBatchedEx");
#else
    check(cublasGemmStridedBatchedEx(
        st.handle, CUBLAS_OP_T, CUBLAS_OP_N,
        static_cast<int>(m), static_cast<int>(n), static_cast<int>(k), &one_i,
        st.dAmod.ptr, CUDA_R_8I, static_cast<int>(k), static_cast<long long>(totA),
        st.dBmod.ptr, CUDA_R_8I, static_cast<int>(k), static_cast<long long>(totB),
        &zero_i,
        st.dCmod.ptr, CUDA_R_32I, static_cast<int>(m), static_cast<long long>(totC),
        st.moduli, CUBLAS_COMPUTE_32I, CUBLAS_GEMM_DEFAULT_TENSOR_OP), "cublasGemmStridedBatchedEx");
#endif

    RGSM_LAUNCH(crt_q112_axpby_kernel, static_cast<int>(totC),
        static_cast<const int32_t*>(st.dCmod.ptr),
        static_cast<const int*>(st.dScA.ptr), static_cast<const int*>(st.dScB.ptr),
        static_cast<int>(m), static_cast<int>(n), static_cast<int>(k),
        static_cast<const double*>(st.dA.ptr), transpose_a,
        static_cast<const double*>(st.dB.ptr), transpose_b,
        st.T, alpha, beta,
        static_cast<double*>(st.dC.ptr));
    check(GPU_SYNC(), "rgsafemath training product sync");

    st.hostC.resize(totC);
    check(GPU_COPY_2D(st.hostC.data(), m * sizeof(double), st.dC.ptr, m * sizeof(double),
                      m * sizeof(double), n, kToHost), "copy result");
    for (int64_t j = 0; j < n; ++j) {
      std::memcpy(c + j * ldc, st.hostC.data() + j * m, static_cast<size_t>(m) * sizeof(double));
    }
    ++st.calls;
    st.seconds += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    return 0;
  } catch (const std::exception &ex) {
    diagnostic(error, capacity, ex.what());
    return 1;
  }
}
