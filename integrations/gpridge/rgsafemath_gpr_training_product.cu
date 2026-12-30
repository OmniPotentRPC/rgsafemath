// SPDX-License-Identifier: MIT
// Copyright (c) OmniPotentRPC / rgsafemath contributors
//
// Drop-in gpridge (TheochemUI/gpr_optim) TrainingProductApi.h v1 C ABI plugin
// Scale the operands, multiply their signed-byte residues and reconstruct
// the integer from at most two 112-bit sums before applying alpha and beta.
// This recovers the scaled integer when it lies in the signed modulus range.
// The accuracy of the original dot product also depends on input scaling.
//
// CUDA: nvcc -O3 -std=c++17 --fmad=false -Xcompiler=-fPIC -shared
//       rgsafemath_gpr_training_product.cu -o libtraining.so -lcublas
// HIP:  hipcc -O3 -std=c++17 -ffp-contract=off -fPIC -shared -x hip
//       rgsafemath_gpr_training_product.cu -o libtraining.so -lhipblas
//
// Usage with gpridge / gpr_optim:
//   gpr_neb --training-product-library /path/to/librgsafemath_gpr_training_product.so ...
//   (Optional env: RGSAFEMATH_MODULI=14 [8..24], RGSAFEMATH_CS_L2=1 [0|1])

#include <stddef.h>
#include <stdint.h>
#include <algorithm>
#include <cfenv>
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
#define RGSM_LAUNCH(kernel, n, ...)                                            \
  kernel<<<static_cast<unsigned int>((static_cast<size_t>(n) + 255u) / 256u),  \
           256u>>>(__VA_ARGS__)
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
#define RGSM_LAUNCH(kernel, n, ...)                                            \
  kernel<<<static_cast<unsigned int>((static_cast<size_t>(n) + 255u) / 256u),  \
           256u>>>(__VA_ARGS__)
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

#include "../gpu_ozaki/gram_certificate.hpp"
#include "rgsafemath_gram.h"

extern "C" {
int   gpr_training_product_gemm_v1(void* workspace, int transpose_a,
                                   int transpose_b, int64_t m, int64_t n,
                                   int64_t k, double alpha, const double* a,
                                   int64_t lda, const double* b, int64_t ldb,
                                   double beta, double* c, int64_t ldc,
                                   char* error, size_t capacity);
}

namespace {

constexpr int kMaxModuli = 24;
// Largest multiple of four whose worst-case byte dot product (k * 128^2)
// stays strictly inside signed 32-bit accumulation.
constexpr int64_t kMaxKBlock = 131068;
constexpr int kScaleNonFinite = INT_MIN;
constexpr double kUndecided = std::numeric_limits<double>::quiet_NaN();
static constexpr auto &kModuliHost = rgsm::q112::moduli;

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

struct Q112Tables {
  int s;
  int m[kMaxModuli];
  int half_m[kMaxModuli];
  int64_t barrett39[kMaxModuli];
  uint64_t inv64[kMaxModuli];
  rgsm::q112::Plan recovery;
  double log2_P;
};

static Q112Tables build_tables(int s) {
  Q112Tables T{};
  T.s = s;
  T.recovery = rgsm::q112::make_plan(s);
  double log2_P = 0.0;
  for (int r = 0; r < s; ++r) {
    int mr = kModuliHost[r];
    T.m[r] = mr;
    T.half_m[r] = mr >> 1;
    T.barrett39[r] = static_cast<int64_t>((1ULL << 39) / static_cast<uint64_t>(mr) + 1ULL);
    T.inv64[r] = static_cast<uint64_t>((static_cast<unsigned __int128>(1) << 64) / static_cast<uint64_t>(mr));
    log2_P += std::log2(static_cast<double>(mr));
  }
  T.log2_P = log2_P;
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
  int32_t r = static_cast<int32_t>(static_cast<int64_t>(x) - q * static_cast<int64_t>(m));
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
__global__ void scales_opA_kernel(const double *__restrict__ A, int M, int64_t K, int trans_a,
                                  double log2_P, int use_cs_l2, int *__restrict__ alpha_out) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= M) return;
  double maxv = 0.0;
  for (int64_t k = 0; k < K; ++k) {
    double raw = trans_a ? A[static_cast<size_t>(i) * static_cast<size_t>(K) + static_cast<size_t>(k)]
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
    for (int64_t k = 0; k < K; ++k) {
      double raw = trans_a ? A[static_cast<size_t>(i) * static_cast<size_t>(K) + static_cast<size_t>(k)]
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

__global__ void scales_opB_kernel(const double *__restrict__ B, int64_t K, int N, int trans_b,
                                  double log2_P, int use_cs_l2, int *__restrict__ beta_out) {
  int j = blockIdx.x * blockDim.x + threadIdx.x;
  if (j >= N) return;
  double maxv = 0.0;
  for (int64_t k = 0; k < K; ++k) {
    double raw = trans_b ? B[static_cast<size_t>(k) * N + j]
                         : B[static_cast<size_t>(j) * static_cast<size_t>(K) + static_cast<size_t>(k)];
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
    for (int64_t k = 0; k < K; ++k) {
      double raw = trans_b ? B[static_cast<size_t>(k) * N + j]
                           : B[static_cast<size_t>(j) * static_cast<size_t>(K) + static_cast<size_t>(k)];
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

// Only the byte operands and their int32 products use padded dimensions.
// The external matrices keep their original shapes and leading dimensions.
__host__ __device__ __forceinline__ int byte_extent(int n) {
  return (n + 3) & ~3;
}

__global__ void quantize_opA_kernel(const double *__restrict__ A, const int *__restrict__ alpha,
                                    int M, int64_t K, int64_t k0, int blk, int blk_pad,
                                    int trans_a, Q112Tables T,
                                    int8_t *__restrict__ A_mod) {
  size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  size_t tot = static_cast<size_t>(byte_extent(M)) * blk_pad;
  if (idx >= tot) return;
  int i = static_cast<int>(idx / static_cast<size_t>(blk_pad));
  int t = static_cast<int>(idx - static_cast<size_t>(i) * static_cast<size_t>(blk_pad));
  if (i >= M || t >= blk) {
    for (int r = 0; r < T.s; ++r) A_mod[static_cast<size_t>(r) * tot + idx] = 0;
    return;
  }
  size_t k_idx = static_cast<size_t>(k0 + t);
  double v = trans_a ? A[static_cast<size_t>(i) * static_cast<size_t>(K) + k_idx]
                     : A[k_idx * M + i];
  quantize_f64_all_moduli(v, alpha[i], T, A_mod, tot, idx);
}

__global__ void quantize_opB_kernel(const double *__restrict__ B, const int *__restrict__ beta,
                                    int64_t K, int N, int64_t k0, int blk, int blk_pad,
                                    int trans_b, Q112Tables T,
                                    int8_t *__restrict__ B_mod) {
  size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  size_t tot = static_cast<size_t>(blk_pad) * byte_extent(N);
  if (idx >= tot) return;
  int j = static_cast<int>(idx / static_cast<size_t>(blk_pad));
  int t = static_cast<int>(idx - static_cast<size_t>(j) * static_cast<size_t>(blk_pad));
  if (j >= N || t >= blk) {
    for (int r = 0; r < T.s; ++r) B_mod[static_cast<size_t>(r) * tot + idx] = 0;
    return;
  }
  size_t k_idx = static_cast<size_t>(k0 + t);
  double v = trans_b ? B[k_idx * N + j]
                     : B[static_cast<size_t>(j) * static_cast<size_t>(K) + k_idx];
  quantize_f64_all_moduli(v, beta[j], T, B_mod, tot, idx);
}

// Reduce one block's int32_t partial product modulo each channel and fold into C_acc.
__global__ void accumulate_mod_kernel(const int32_t *__restrict__ C_block,
                                      int32_t *__restrict__ C_acc,
                                      size_t totC, Q112Tables T, int first_block) {
  size_t pos = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  size_t total = static_cast<size_t>(T.s) * totC;
  if (pos >= total) return;
  int r = static_cast<int>(pos / totC);
  if (r == 0) {
    int32_t delta = static_cast<int32_t>(static_cast<uint32_t>(C_block[pos]) & 255u);
    int32_t prev = first_block ? 0 : C_acc[pos];
    C_acc[pos] = (prev + delta) & 255;
    return;
  }
  int32_t c = dev_i32_centered_mod(C_block[pos], T.m[r], T.half_m[r], T.barrett39[r]);
  int32_t acc = first_block ? c : (C_acc[pos] + c);
  if (acc > T.half_m[r]) acc -= T.m[r];
  else if (acc < -T.half_m[r]) acc += T.m[r];
  C_acc[pos] = acc;
}

__device__ __forceinline__ rgsm::q112::Integer recover_entry(
    const int32_t *C_mod, size_t idx, size_t tot, const Q112Tables &T) {
  rgsm::q112::Sum sum{};
  int32_t c0 = static_cast<int32_t>(static_cast<uint32_t>(C_mod[idx]) & 255u);
  sum.append(T.recovery, 0, c0 >= 128 ? c0 - 256 : c0);
  for (int r = 1; r < T.s; ++r) {
    const int32_t raw = C_mod[static_cast<size_t>(r) * tot + idx];
    const int c = dev_i32_centered_mod(raw, T.m[r], T.half_m[r], T.barrett39[r]);
    sum.append(T.recovery, r, c);
  }
  return sum.recover(T.recovery);
}

__global__ void filter_gram_kernel(const int32_t *products, const int *shifts,
                                    int n, Q112Tables T, const rgsm::gram::Row *rows,
                                    bool correction, double *output) {
  const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const size_t total = static_cast<size_t>(n) * n;
  if (idx >= total) return;
  const int i = static_cast<int>(idx % n), j = static_cast<int>(idx / n);
  const size_t pitch = byte_extent(n);
  const size_t plane = pitch * pitch;
  const size_t pos = i + pitch * j;
  const auto z = recover_entry(products, pos, plane, T);
  const int32_t *cross = products + T.s * plane;
  double word;
  const bool ok = rgsm::gram::decide(
      rows[i], rows[j], z, -(shifts[i] + shifts[j]), correction,
      correction ? cross[pos] : 0, correction ? cross[j + pitch * i] : 0, word);
  output[idx] = ok ? word : kUndecided;
}

// The result is dense, while the input residue planes have padded pitch.
__global__ void crt_q112_axpby_kernel(const int32_t *__restrict__ C_mod,
                                      const int *__restrict__ scA,
                                      const int *__restrict__ scB,
                                      int M, int N, int64_t K,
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
    for (int64_t k = 0; k < K; ++k) {
      double av = trans_a ? A[static_cast<size_t>(i) * static_cast<size_t>(K) + static_cast<size_t>(k)]
                          : A[static_cast<size_t>(k) * M + i];
      double bv = trans_b ? B[static_cast<size_t>(k) * N + j]
                          : B[static_cast<size_t>(j) * static_cast<size_t>(K) + static_cast<size_t>(k)];
      acc = d_add_rn(acc, d_mul_rn(av, bv));
    }
    C[idx] = (beta_s == 0.0) ? d_mul_rn(alpha_s, acc)
                             : d_add_rn(d_mul_rn(alpha_s, acc), d_mul_rn(beta_s, C[idx]));
    return;
  }

  const size_t pitch = byte_extent(M);
  const auto integer = recover_entry(C_mod, i + j * pitch, pitch * byte_extent(N), T);
  const double val = rgsm::q112::rounded(integer, -(a_sh + b_sh));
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
  DevBuf dA, dB, dC, dScA, dScB, dAmod, dBmod, dCmod, dCacc, dRows;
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

static int training_product(
    void* workspace, int transpose_a, int transpose_b,
    int64_t m, int64_t n, int64_t k, double alpha,
    const double* a, int64_t lda, const double* b, int64_t ldb,
    double beta, double* c, int64_t ldc, char* error, size_t capacity,
    uint64_t* undecided, bool correction) {
  try {
    const bool certify = undecided != nullptr;
    if (certify) {
      if (k > kMaxKBlock || std::fegetround() != FE_TONEAREST)
        throw std::invalid_argument("Gram filter requires one block and round-to-nearest");
      // Test both production and consumption of subnormals at the call site.
      volatile double smallest = std::numeric_limits<double>::min();
      volatile double half = smallest * 0.5;
      if (half * 2.0 != smallest)
        throw std::invalid_argument("Gram filter requires gradual underflow");
    }
    if (!workspace || !a || !b || !c || m <= 0 || n <= 0 || k <= 0 || ldc < m ||
        m > INT_MAX - 3 || n > INT_MAX - 3 ||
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
    const auto layout_ok = [](int64_t rows, int64_t cols, int64_t stride) {
      const int64_t limit = PTRDIFF_MAX / sizeof(double);
      return rows <= stride && stride <= limit && cols - 1 <= (limit - rows) / stride;
    };
    if (!layout_ok(ar, ac, lda) || !layout_ok(br, bc, ldb) || !layout_ok(m, n, ldc))
      throw std::invalid_argument("invalid training product dimensions or pitch");

    const size_t totA = static_cast<size_t>(m) * static_cast<size_t>(k);
    const size_t totB = static_cast<size_t>(k) * static_cast<size_t>(n);
    const size_t totC = static_cast<size_t>(m) * static_cast<size_t>(n);
    const int64_t block_cap = std::min<int64_t>(k, kMaxKBlock);
    const int64_t block_cap_pad = (block_cap + 3) & ~int64_t(3);
    const bool multi_block = k > kMaxKBlock;

    const int batches = st.moduli + (correction ? 1 : 0);
    const int padded_m = byte_extent(static_cast<int>(m));
    const int padded_n = byte_extent(static_cast<int>(n));
    // The host adapter visits one entry per block. Device grids visit
    // 256 entries per block. Check counts before allocation and launch.
#if defined(RGSM_WASM_CPU)
    constexpr uint64_t limit = UINT_MAX;
#else
    constexpr uint64_t limit = uint64_t(INT_MAX) * 256;
#endif
    const uint64_t cells = uint64_t(padded_m) * padded_n;
    const uint64_t slice = uint64_t(std::max(padded_m, padded_n)) * block_cap_pad;
    if (cells > limit / (multi_block ? st.moduli : 1) || slice > limit ||
        cells > SIZE_MAX / sizeof(int32_t) / batches || slice > SIZE_MAX / batches)
      throw std::invalid_argument("training product exceeds the launch grid");
    const size_t planeC = static_cast<size_t>(padded_m) * padded_n;
    st.dA.reserve(totA * sizeof(double));
    st.dB.reserve(totB * sizeof(double));
    st.dC.reserve(totC * sizeof(double));
    st.dScA.reserve(static_cast<size_t>(m) * sizeof(int));
    st.dScB.reserve(static_cast<size_t>(n) * sizeof(int));
    st.dAmod.reserve(static_cast<size_t>(batches) * padded_m *
                     static_cast<size_t>(block_cap_pad) * sizeof(int8_t));
    st.dBmod.reserve(static_cast<size_t>(batches) * static_cast<size_t>(block_cap_pad) *
                     padded_n * sizeof(int8_t));
    st.dCmod.reserve(static_cast<size_t>(batches) * planeC * sizeof(int32_t));
    if (multi_block) {
      st.dCacc.reserve(static_cast<size_t>(st.moduli) * planeC * sizeof(int32_t));
    }

    check(GPU_COPY_2D(st.dA.ptr, ar * sizeof(double), a, lda * sizeof(double),
                      ar * sizeof(double), ac, kToDevice), "copy A");
    check(GPU_COPY_2D(st.dB.ptr, br * sizeof(double), b, ldb * sizeof(double),
                      br * sizeof(double), bc, kToDevice), "copy B");
    if (beta != 0.0) {
      check(GPU_COPY_2D(st.dC.ptr, m * sizeof(double), c, ldc * sizeof(double),
                        m * sizeof(double), n, kToDevice), "copy C");
    }

    RGSM_LAUNCH(scales_opA_kernel, static_cast<size_t>(m),
        static_cast<const double*>(st.dA.ptr), static_cast<int>(m), k,
        transpose_a, st.T.log2_P, st.use_cs_l2, static_cast<int*>(st.dScA.ptr));
    RGSM_LAUNCH(scales_opB_kernel, static_cast<size_t>(n),
        static_cast<const double*>(st.dB.ptr), k, static_cast<int>(n),
        transpose_b, st.T.log2_P, st.use_cs_l2, static_cast<int*>(st.dScB.ptr));

    if (certify) {
      // The Gram operands are the same array. Use exactly the exponents
      // chosen for the integer products, including at a binade boundary.
      std::vector<int> shifts(m), second(m);
      const size_t bytes = m * sizeof(int);
      check(GPU_COPY_2D(shifts.data(), bytes, st.dScA.ptr, bytes,
                        bytes, 1, kToHost), "Gram row exponents");
      check(GPU_COPY_2D(second.data(), bytes, st.dScB.ptr, bytes,
                        bytes, 1, kToHost), "Gram column exponents");
      if (shifts != second) throw std::runtime_error("inconsistent Gram exponents");
      const size_t plane = static_cast<size_t>(padded_m) * block_cap_pad;
      std::vector<int8_t> u(correction ? plane : 0), v(u.size());
      std::vector<rgsm::gram::Row> rows(m);
      for (int64_t i = 0; i < m; ++i) {
        if (shifts[i] == kScaleNonFinite)
          throw std::invalid_argument("Gram filter requires finite inputs");
        const size_t offset = i * block_cap_pad;
        rows[i] = rgsm::gram::prepare(
            a + i, lda, static_cast<int>(k), shifts[i], st.T.recovery,
            correction ? u.data() + offset : nullptr,
            correction ? v.data() + offset : nullptr);
      }
      const size_t meta = rows.size() * sizeof(rows.front());
      st.dRows.reserve(meta);
      check(GPU_COPY_2D(st.dRows.ptr, meta, rows.data(), meta, meta, 1,
                        kToDevice), "Gram norm bounds");
      if (correction) {
        int8_t *du = static_cast<int8_t*>(st.dAmod.ptr) + st.moduli * plane;
        int8_t *dv = static_cast<int8_t*>(st.dBmod.ptr) + st.moduli * plane;
        const size_t pitch = static_cast<size_t>(block_cap_pad);
        check(GPU_COPY_2D(du, pitch, u.data(), pitch, pitch, padded_m, kToDevice), "Gram U");
        check(GPU_COPY_2D(dv, pitch, v.data(), pitch, pitch, padded_m, kToDevice), "Gram V");
      }
    }

    int32_t one_i = 1, zero_i = 0;
    for (int64_t k0 = 0; k0 < k; k0 += kMaxKBlock) {
      const int64_t blk = std::min<int64_t>(k - k0, kMaxKBlock);
      const int64_t blk_pad = (blk + 3) & ~int64_t(3);
      const size_t totA_blk = static_cast<size_t>(padded_m) * blk_pad;
      const size_t totB_blk = static_cast<size_t>(blk_pad) * padded_n;

      RGSM_LAUNCH(quantize_opA_kernel, totA_blk,
          static_cast<const double*>(st.dA.ptr), static_cast<const int*>(st.dScA.ptr),
          static_cast<int>(m), k, k0, static_cast<int>(blk), static_cast<int>(blk_pad),
          transpose_a, st.T, static_cast<int8_t*>(st.dAmod.ptr));
      RGSM_LAUNCH(quantize_opB_kernel, totB_blk,
          static_cast<const double*>(st.dB.ptr), static_cast<const int*>(st.dScB.ptr),
          k, static_cast<int>(n), k0, static_cast<int>(blk), static_cast<int>(blk_pad),
          transpose_b, st.T, static_cast<int8_t*>(st.dBmod.ptr));

#ifdef RGSM_HIP
      check(hipblasGemmStridedBatchedEx(
          st.handle, HIPBLAS_OP_T, HIPBLAS_OP_N,
          padded_m, padded_n, static_cast<int>(blk_pad), &one_i,
          st.dAmod.ptr, HIP_R_8I, static_cast<int>(blk_pad), static_cast<long long>(totA_blk),
          st.dBmod.ptr, HIP_R_8I, static_cast<int>(blk_pad), static_cast<long long>(totB_blk),
          &zero_i,
          st.dCmod.ptr, HIP_R_32I, padded_m, static_cast<long long>(planeC),
          batches, HIPBLAS_COMPUTE_32I, HIPBLAS_GEMM_DEFAULT), "hipblasGemmStridedBatchedEx");
#else
      check(cublasGemmStridedBatchedEx(
          st.handle, CUBLAS_OP_T, CUBLAS_OP_N,
          padded_m, padded_n, static_cast<int>(blk_pad), &one_i,
          st.dAmod.ptr, CUDA_R_8I, static_cast<int>(blk_pad), static_cast<long long>(totA_blk),
          st.dBmod.ptr, CUDA_R_8I, static_cast<int>(blk_pad), static_cast<long long>(totB_blk),
          &zero_i,
          st.dCmod.ptr, CUDA_R_32I, padded_m, static_cast<long long>(planeC),
          batches, CUBLAS_COMPUTE_32I, CUBLAS_GEMM_DEFAULT_TENSOR_OP), "cublasGemmStridedBatchedEx");
#endif

      if (multi_block) {
        RGSM_LAUNCH(accumulate_mod_kernel, static_cast<size_t>(st.moduli) * planeC,
            static_cast<const int32_t*>(st.dCmod.ptr),
            static_cast<int32_t*>(st.dCacc.ptr),
            planeC, st.T, k0 == 0 ? 1 : 0);
      }
    }

    const int32_t *final_cmod = static_cast<const int32_t*>(
        multi_block ? st.dCacc.ptr : st.dCmod.ptr);
    if (certify) {
      RGSM_LAUNCH(filter_gram_kernel, totC, final_cmod,
          static_cast<const int*>(st.dScA.ptr), static_cast<int>(m), st.T,
          static_cast<const rgsm::gram::Row*>(st.dRows.ptr), correction,
          static_cast<double*>(st.dC.ptr));
    } else {
      RGSM_LAUNCH(crt_q112_axpby_kernel, totC,
          final_cmod,
          static_cast<const int*>(st.dScA.ptr), static_cast<const int*>(st.dScB.ptr),
          static_cast<int>(m), static_cast<int>(n), k,
          static_cast<const double*>(st.dA.ptr), transpose_a,
          static_cast<const double*>(st.dB.ptr), transpose_b,
          st.T, alpha, beta,
          static_cast<double*>(st.dC.ptr));
    }
    check(GPU_SYNC(), "rgsafemath training product sync");

    st.hostC.resize(totC);
    check(GPU_COPY_2D(st.hostC.data(), m * sizeof(double), st.dC.ptr, m * sizeof(double),
                      m * sizeof(double), n, kToHost), "copy result");
    for (int64_t j = 0; j < n; ++j) {
      std::memcpy(c + j * ldc, st.hostC.data() + j * m, static_cast<size_t>(m) * sizeof(double));
    }
    if (certify) {
      *undecided = std::count_if(st.hostC.begin(), st.hostC.end(),
                                 [](double x) { return std::isnan(x); });
    }
    ++st.calls;
    st.seconds += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    return 0;
  } catch (const std::exception &ex) {
    diagnostic(error, capacity, ex.what());
    return 1;
  }
}

extern "C" int gpr_training_product_gemm_v1(
    void* workspace, int transpose_a, int transpose_b,
    int64_t m, int64_t n, int64_t k, double alpha,
    const double* a, int64_t lda, const double* b, int64_t ldb,
    double beta, double* c, int64_t ldc, char* error, size_t capacity) {
  return training_product(workspace, transpose_a, transpose_b, m, n, k, alpha,
                          a, lda, b, ldb, beta, c, ldc, error, capacity, nullptr, false);
}

extern "C" int rgsafemath_gram_filter_v1(
    void* workspace, int64_t n, int64_t k, const double* x, int64_t ldx,
    int correction, double* out, int64_t ldout, uint64_t* undecided,
    char* error, size_t capacity) {
  if (!undecided || (correction != 0 && correction != 1)) {
    diagnostic(error, capacity, "invalid Gram filter arguments");
    return 1;
  }
  return training_product(workspace, 0, 1, n, n, k, 1.0, x, ldx, x, ldx,
                          0.0, out, ldout, error, capacity, undecided, correction != 0);
}
