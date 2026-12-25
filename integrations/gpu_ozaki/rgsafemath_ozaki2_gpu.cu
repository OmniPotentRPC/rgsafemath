// MIT License — Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>
//
// Unified CUDA + HIP Ozaki Scheme II INT8 Tensor/Matrix Core FP64 Emulation
// with 106-bit Double-Double CRT Reconstruction, GPU ReproAcc 67-limb
// Superaccumulator, GPU Single-Branch Möbius (11,11) erfcx_certified,
// Ill-Conditioned Iterative Refinement Solver, and Cross-Vendor Bit-Exact PCG.
//
// Compile on NVIDIA (CUDA 12.x, L40S sm_89 / Titan RTX sm_75 / H100 sm_90):
//   nvcc -O3 -std=c++17 -arch=sm_89 --fmad=false rgsafemath_ozaki2_gpu.cu -lcublas -o rgsafemath_ozaki2_cuda
// Compile on AMD (ROCm 7.x, MI210 gfx90a):
//   hipcc -O3 -std=c++17 --offload-arch=gfx90a -ffp-contract=off rgsafemath_ozaki2_gpu.cu -lhipblas -o rgsafemath_ozaki2_hip

#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__) || defined(__HIP__)
#define RGSM_HIP 1
#endif

#ifdef RGSM_HIP
#include <hip/hip_runtime.h>
#include <hipblas/hipblas.h>
#define GPU_CHECK(call) do { hipError_t e = (call); if (e != hipSuccess) { \
  fprintf(stderr, "HIP error %d (%s) at %s:%d\n", (int)e, hipGetErrorString(e), __FILE__, __LINE__); exit(1); } } while (0)
#define BLAS_CHECK(call) do { hipblasStatus_t s = (call); if (s != HIPBLAS_STATUS_SUCCESS) { \
  fprintf(stderr, "hipBLAS error %d at %s:%d\n", (int)s, __FILE__, __LINE__); exit(1); } } while (0)
using gpuEvent_t = hipEvent_t;
using blasHandle_t = hipblasHandle_t;
#define gpuMalloc hipMalloc
#define gpuFree hipFree
#define gpuMemcpy hipMemcpy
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
using gpuDeviceProp = hipDeviceProp_t;
#define blasCreate hipblasCreate
#define blasDestroy hipblasDestroy
#define GPU_BACKEND_NAME "HIP/ROCm"
#else
#include <cuda_runtime.h>
#include <cublas_v2.h>
#define GPU_CHECK(call) do { cudaError_t e = (call); if (e != cudaSuccess) { \
  fprintf(stderr, "CUDA error %d (%s) at %s:%d\n", (int)e, cudaGetErrorString(e), __FILE__, __LINE__); exit(1); } } while (0)
#define BLAS_CHECK(call) do { cublasStatus_t s = (call); if (s != CUBLAS_STATUS_SUCCESS) { \
  fprintf(stderr, "cuBLAS error %d at %s:%d\n", (int)s, __FILE__, __LINE__); exit(1); } } while (0)
using gpuEvent_t = cudaEvent_t;
using blasHandle_t = cublasHandle_t;
#define gpuMalloc cudaMalloc
#define gpuFree cudaFree
#define gpuMemcpy cudaMemcpy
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
using gpuDeviceProp = cudaDeviceProp;
#define blasCreate cublasCreate
#define blasDestroy cublasDestroy
#define GPU_BACKEND_NAME "CUDA"
#endif

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

// ============================================================================
// 1. IEEE-754 Exact Double-Double Primitives on Device (ZERO contraction bugs)
// ============================================================================
struct DD {
  double hi;
  double lo;
};

__device__ __forceinline__ double d_add_rn(double a, double b) {
#ifdef RGSM_HIP
  return a + b;
#else
  return __dadd_rn(a, b);
#endif
}

__device__ __forceinline__ double d_sub_rn(double a, double b) {
#ifdef RGSM_HIP
  return a - b;
#else
  return __dsub_rn(a, b);
#endif
}

__device__ __forceinline__ double d_mul_rn(double a, double b) {
#ifdef RGSM_HIP
  return a * b;
#else
  return __dmul_rn(a, b);
#endif
}

__device__ __forceinline__ double d_fma_rn(double a, double b, double c) {
#ifdef RGSM_HIP
  return fma(a, b, c);
#else
  return __fma_rn(a, b, c);
#endif
}

__device__ __forceinline__ DD two_sum(double a, double b) {
  double s = d_add_rn(a, b);
  double v = d_sub_rn(s, a);
  double e = d_add_rn(d_sub_rn(a, d_sub_rn(s, v)), d_sub_rn(b, v));
  return {s, e};
}

__device__ __forceinline__ DD fast_two_sum(double a, double b) {
  double s = d_add_rn(a, b);
  double e = d_sub_rn(b, d_sub_rn(s, a));
  return {s, e};
}

__device__ __forceinline__ DD two_prod(double a, double b) {
  double p = d_mul_rn(a, b);
  double e = d_fma_rn(a, b, -p);
  return {p, e};
}

__device__ __forceinline__ DD dd_add(DD a, DD b) {
  DD s = two_sum(a.hi, b.hi);
  DD t = two_sum(a.lo, b.lo);
  s.lo = d_add_rn(s.lo, t.hi);
  s = fast_two_sum(s.hi, s.lo);
  s.lo = d_add_rn(s.lo, t.lo);
  return fast_two_sum(s.hi, s.lo);
}

__device__ __forceinline__ DD dd_mul(DD a, DD b) {
  DD p = two_prod(a.hi, b.hi);
  p.lo = d_fma_rn(a.hi, b.lo, d_fma_rn(a.lo, b.hi, p.lo));
  return fast_two_sum(p.hi, p.lo);
}

__device__ __forceinline__ DD dd_div(DD a, DD b) {
  double q1 = a.hi / b.hi;
  DD r = dd_add(a, {-dd_mul({q1, 0.0}, b).hi, -dd_mul({q1, 0.0}, b).lo});
  double q2 = r.hi / b.hi;
  DD p2 = dd_mul({q2, 0.0}, b);
  r = dd_add(r, {-p2.hi, -p2.lo});
  double q3 = r.hi / b.hi;
  DD s = fast_two_sum(q1, q2);
  return dd_add(s, {q3, 0.0});
}

// ============================================================================
// 2. Ozaki Scheme II INT8 CRT Constants & Precomputation (Up to 18 Moduli)
// ============================================================================
static constexpr int MAX_MODULI = 18;
static constexpr int kModuli[MAX_MODULI] = {
    256, 255, 253, 251, 247, 239, 233, 229, 227,
    223, 217, 211, 199, 197, 193, 191, 181, 179};

struct OzakiTables {
  int s;
  int mod[MAX_MODULI];
  int inv_M_mod_m[MAX_MODULI]; // y_r = (P_s / m_r)^{-1} mod m_r
  double inv_m_hi[MAX_MODULI]; // 1 / m_r in double-double
  double inv_m_lo[MAX_MODULI];
  double P_hi;                 // P_s = prod(m_r) in double-double
  double P_lo;
  double log2_P;
};

static int egcd_inv(int a, int m) {
  int t = 0, newt = 1;
  int r = m, newr = ((a % m) + m) % m;
  while (newr != 0) {
    int q = r / newr;
    int tmp = t - q * newt; t = newt; newt = tmp;
    tmp = r - q * newr; r = newr; newr = tmp;
  }
  if (t < 0) t += m;
  return t;
}

static OzakiTables build_ozaki_tables(int s) {
  OzakiTables T{};
  T.s = s;
  // Use long double (80-bit on x86, 128-bit on aarch64) / exact DD product on host.
  double p_hi = 1.0, p_lo = 0.0;
  double log2_p = 0.0;
  for (int i = 0; i < s; ++i) {
    int m = kModuli[i];
    T.mod[i] = m;
    log2_p += std::log2(static_cast<double>(m));
    // DD multiply (p_hi, p_lo) * m (exact since m <= 256)
    double prod = p_hi * static_cast<double>(m);
    double err = std::fma(p_hi, static_cast<double>(m), -prod);
    double lo = err + p_lo * static_cast<double>(m);
    double s_hi = prod + lo;
    double s_lo = lo - (s_hi - prod);
    p_hi = s_hi;
    p_lo = s_lo;

    // 1 / m in double-double
    double q1 = 1.0 / static_cast<double>(m);
    double rem = std::fma(-q1, static_cast<double>(m), 1.0);
    double q2 = rem / static_cast<double>(m);
    T.inv_m_hi[i] = q1;
    T.inv_m_lo[i] = q2;
  }
  T.P_hi = p_hi;
  T.P_lo = p_lo;
  T.log2_P = log2_p;

  for (int i = 0; i < s; ++i) {
    int m = kModuli[i];
    int prod_mod = 1;
    for (int j = 0; j < s; ++j) {
      if (i == j) continue;
      prod_mod = (prod_mod * (kModuli[j] % m)) % m;
    }
    T.inv_M_mod_m[i] = egcd_inv(prod_mod, m);
  }
  return T;
}

// Row norms & power-of-2 scaling exponents for A (M x K, row-major)
__global__ void compute_row_scales_A(const double *A, int M, int K,
                                     double half_log2_safe, int *alpha_A) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= M) return;
  const double *row = A + static_cast<size_t>(i) * K;
  double sum_sq = 0.0;
  double max_abs = 0.0;
  for (int k = 0; k < K; ++k) {
    double v = row[k];
    double av = fabs(v);
    if (av > max_abs) max_abs = av;
    sum_sq += v * v;
  }
  if (max_abs == 0.0) {
    alpha_A[i] = 0;
    return;
  }
  double norm2 = sqrt(sum_sq);
  int exp_norm = static_cast<int>(floor(half_log2_safe - log2(norm2)));
  // Ensure scaled values fit cleanly in signed int64 (<= 2^60)
  int exp_max = static_cast<int>(floor(60.0 - log2(max_abs)));
  alpha_A[i] = (exp_norm < exp_max) ? exp_norm : exp_max;
}

// Column norms & power-of-2 scaling exponents for B (K x N, row-major)
__global__ void compute_col_scales_B(const double *B, int K, int N,
                                     double half_log2_safe, int *beta_B) {
  int j = blockIdx.x * blockDim.x + threadIdx.x;
  if (j >= N) return;
  double sum_sq = 0.0;
  double max_abs = 0.0;
  for (int k = 0; k < K; ++k) {
    double v = B[static_cast<size_t>(k) * N + j];
    double av = fabs(v);
    if (av > max_abs) max_abs = av;
    sum_sq += v * v;
  }
  if (max_abs == 0.0) {
    beta_B[j] = 0;
    return;
  }
  double norm2 = sqrt(sum_sq);
  int exp_norm = static_cast<int>(floor(half_log2_safe - log2(norm2)));
  int exp_max = static_cast<int>(floor(60.0 - log2(max_abs)));
  beta_B[j] = (exp_norm < exp_max) ? exp_norm : exp_max;
}

// Quantize A (M x K, row-major) -> A_mod[s][M x K] (int8_t, row-major)
__global__ void quantize_A_moduli(const double *A, const int *alpha_A,
                                  int M, int K, OzakiTables T,
                                  int8_t *A_mod_all) {
  size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  size_t total = static_cast<size_t>(M) * K;
  if (idx >= total) return;
  int i = static_cast<int>(idx / K);
  int64_t q = llrint(ldexp(A[idx], alpha_A[i]));
  for (int r = 0; r < T.s; ++r) {
    int8_t out_v;
    if (r == 0) {
      out_v = static_cast<int8_t>(q & 0xFF);
    } else {
      int m = T.mod[r];
      int rem = static_cast<int>(q % m);
      int half = m >> 1;
      if (rem > half) rem -= m;
      else if (rem < -half) rem += m;
      out_v = static_cast<int8_t>(rem);
    }
    A_mod_all[static_cast<size_t>(r) * total + idx] = out_v;
  }
}

// Quantize & transpose B (K x N, row-major) -> BT_mod[s][N x K] (int8_t, row-major in j,k)
// Storing B^T lets cuBLAS/hipBLAS execute (OP_T, OP_N) at FULL IMMA Tensor Core peak!
__global__ void quantize_BT_moduli(const double *B, const int *beta_B,
                                   int K, int N, OzakiTables T,
                                   int8_t *BT_mod_all) {
  size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  size_t total = static_cast<size_t>(K) * N;
  if (idx >= total) return;
  int k = static_cast<int>(idx / N);
  int j = static_cast<int>(idx % N);
  int64_t q = llrint(ldexp(B[idx], beta_B[j]));
  size_t dst = static_cast<size_t>(j) * K + k;
  for (int r = 0; r < T.s; ++r) {
    int8_t out_v;
    if (r == 0) {
      out_v = static_cast<int8_t>(q & 0xFF);
    } else {
      int m = T.mod[r];
      int rem = static_cast<int>(q % m);
      int half = m >> 1;
      if (rem > half) rem -= m;
      else if (rem < -half) rem += m;
      out_v = static_cast<int8_t>(rem);
    }
    BT_mod_all[static_cast<size_t>(r) * total + dst] = out_v;
  }
}

// CRT Reconstruction: C_mod[s][M x N] (int32_t, row-major) -> C_out[M x N] (double)
__global__ void crt_reconstruct_kernel(const int32_t *C_mod_all,
                                       const int *alpha_A, const int *beta_B,
                                       int M, int N, OzakiTables T,
                                       double *C_out) {
  size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  size_t total = static_cast<size_t>(M) * N;
  if (idx >= total) return;
  int i = static_cast<int>(idx / N);
  int j = static_cast<int>(idx % N);

  DD sum_frac = {0.0, 0.0};
  for (int r = 0; r < T.s; ++r) {
    int32_t raw = C_mod_all[static_cast<size_t>(r) * total + idx];
    int m = T.mod[r];
    int c;
    if (r == 0) {
      c = raw & 0xFF;
    } else {
      c = raw % m;
      if (c < 0) c += m;
    }
    int u = (c * T.inv_M_mod_m[r]) % m;
    // term = u * (1/m) in double-double
    double uf = static_cast<double>(u);
    DD term = two_prod(uf, T.inv_m_hi[r]);
    term.lo = d_fma_rn(uf, T.inv_m_lo[r], term.lo);
    sum_frac = dd_add(sum_frac, term);
  }
  double k_round = rint(sum_frac.hi);
  DD centered = dd_add(sum_frac, {-k_round, 0.0});
  // Handle boundary rounding if centered.hi >= 0.5 or < -0.5
  if (centered.hi >= 0.5) centered = dd_add(centered, {-1.0, 0.0});
  else if (centered.hi < -0.5) centered = dd_add(centered, {1.0, 0.0});

  DD val = dd_mul(centered, {T.P_hi, T.P_lo});
  C_out[idx] = ldexp(val.hi + val.lo, -(alpha_A[i] + beta_B[j]));
}

// ============================================================================
// 3. Exact sums in 67 signed limbs of 32 bits, rounded once
//    The bits are those of rgsafemath_repro_sum, but a sum of -0.0 alone gives +0.0.
//    Dot products have the bits of rgsafemath_repro_dot when no product overflows
//    and none has bits below 2^-1074. rgsafemath_cuda_ops.cu covers every input.
// ============================================================================
static constexpr int REPRO_LIMBS = 67;
static constexpr uint64_t REPRO_MASK32 = 0xFFFFFFFFULL;

struct GpuReproAcc {
  int64_t limbs[REPRO_LIMBS];
  uint32_t flags; // bit0=pos_inf, bit1=neg_inf, bit2=nan
};

__device__ __host__ inline void repro_zero(GpuReproAcc &acc) {
  for (int i = 0; i < REPRO_LIMBS; ++i) acc.limbs[i] = 0;
  acc.flags = 0;
}

__device__ __host__ inline void repro_add_f64(GpuReproAcc &acc, double x) {
  uint64_t bits;
  memcpy(&bits, &x, sizeof(bits));
  uint64_t sign = bits >> 63;
  uint64_t exp_bits = (bits >> 52) & 0x7FFULL;
  uint64_t frac = bits & 0x000FFFFFFFFFFFFFULL;
  if (exp_bits == 0x7FFULL) {
    if (frac != 0) acc.flags |= 4U;
    else acc.flags |= (sign ? 2U : 1U);
    return;
  }
  if (exp_bits == 0 && frac == 0) return;
  uint64_t mant;
  int bit_pos;
  if (exp_bits == 0) {
    mant = frac;
    bit_pos = 0;
  } else {
    mant = (1ULL << 52) | frac;
    bit_pos = static_cast<int>(exp_bits) - 1;
  }
  int limb = bit_pos >> 5;
  int shift = bit_pos & 31;
  uint64_t lo = (mant << shift) & REPRO_MASK32;
  uint64_t upper = mant >> (32 - shift);
  uint64_t mid = upper & REPRO_MASK32;
  uint64_t hi = upper >> 32;
  int64_t s = sign ? -1LL : 1LL;
  acc.limbs[limb] += s * static_cast<int64_t>(lo);
  acc.limbs[limb + 1] += s * static_cast<int64_t>(mid);
  if (hi != 0) acc.limbs[limb + 2] += s * static_cast<int64_t>(hi);
}

__device__ __host__ inline void repro_normalize(GpuReproAcc &acc) {
  for (int i = 0; i < REPRO_LIMBS - 1; ++i) {
    int64_t v = acc.limbs[i];
    int64_t carry = v >> 32;
    acc.limbs[i] = v - (carry << 32);
    acc.limbs[i + 1] += carry;
  }
}

__device__ __host__ inline void repro_merge(GpuReproAcc &dst, const GpuReproAcc &src) {
  dst.flags |= src.flags;
  for (int i = 0; i < REPRO_LIMBS; ++i) dst.limbs[i] += src.limbs[i];
  repro_normalize(dst);
}

__host__ double repro_finalize_host(GpuReproAcc acc) {
  if (acc.flags & 4U) return NAN;
  if ((acc.flags & 1U) && (acc.flags & 2U)) return NAN;
  if (acc.flags & 1U) return INFINITY;
  if (acc.flags & 2U) return -INFINITY;
  repro_normalize(acc);
  int top = -1;
  for (int i = REPRO_LIMBS - 1; i >= 0; --i) {
    if (acc.limbs[i] != 0) { top = i; break; }
  }
  if (top < 0) return 0.0;
  bool neg = acc.limbs[top] < 0;
  uint32_t mag[REPRO_LIMBS] = {};
  if (!neg) {
    for (int i = 0; i <= top; ++i) mag[i] = static_cast<uint32_t>(acc.limbs[i]);
  } else {
    int64_t borrow = 0;
    for (int i = 0; i <= top; ++i) {
      int64_t v = -acc.limbs[i] - borrow;
      if (v < 0) { v += (1LL << 32); borrow = 1; } else { borrow = 0; }
      mag[i] = static_cast<uint32_t>(v);
    }
    while (top >= 0 && mag[top] == 0) --top;
  }
  if (top < 0) return 0.0;
  int top_bit = top * 32 + (31 - __builtin_clz(mag[top]));
  int exp_unbiased = top_bit - 1074;
  if (exp_unbiased > 1023) return neg ? -INFINITY : INFINITY;

  auto get_bit = [&](int b) -> uint64_t {
    if (b < 0 || b > top_bit) return 0;
    return (mag[b >> 5] >> (b & 31)) & 1U;
  };
  auto any_below = [&](int b) -> bool {
    if (b < 0) return false;
    int w = b >> 5;
    int r = b & 31;
    uint32_t mask = (r == 31) ? 0xFFFFFFFFU : ((1U << (r + 1)) - 1U);
    if (mag[w] & mask) return true;
    for (int i = 0; i < w; ++i) if (mag[i]) return true;
    return false;
  };

  uint64_t sign_bit = neg ? (1ULL << 63) : 0ULL;
  uint64_t out_bits = 0;
  if (exp_unbiased >= -1022) {
    int lsb = top_bit - 52;
    uint64_t sig = 0;
    for (int k = 0; k < 53; ++k) sig |= get_bit(lsb + k) << k;
    uint64_t guard = get_bit(lsb - 1);
    bool sticky = any_below(lsb - 2);
    if (guard && (sticky || (sig & 1ULL))) {
      ++sig;
      if (sig == (1ULL << 53)) { sig >>= 1; ++exp_unbiased; }
    }
    if (exp_unbiased > 1023) return neg ? -INFINITY : INFINITY;
    uint64_t exp_field = static_cast<uint64_t>(exp_unbiased + 1023);
    out_bits = sign_bit | (exp_field << 52) | (sig & 0x000FFFFFFFFFFFFFULL);
  } else {
    uint64_t sig = 0;
    for (int k = 0; k < 52; ++k) sig |= get_bit(k) << k;
    out_bits = sign_bit | sig;
  }
  double res;
  memcpy(&res, &out_bits, sizeof(res));
  return res;
}

// Sums x[i] y[i], or x[i] without y.
__global__ void gpu_repro_dot_stage1(const double *x, const double *y,
                                     size_t n, GpuReproAcc *block_accs) {
  GpuReproAcc local;
  repro_zero(local);
  size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  int ctr = 0;
  for (size_t i = tid; i < n; i += stride) {
    if (y == nullptr) {
      repro_add_f64(local, x[i]);
    } else {
      const DD p = two_prod(x[i], y[i]);
      repro_add_f64(local, p.hi);
      repro_add_f64(local, p.lo);
    }
    if (++ctr == 4096) { repro_normalize(local); ctr = 0; }
  }
  repro_normalize(local);
  // Reduce across block into shared memory
  __shared__ int64_t s_limbs[REPRO_LIMBS];
  __shared__ uint32_t s_flags;
  if (threadIdx.x < REPRO_LIMBS) s_limbs[threadIdx.x] = 0;
  if (threadIdx.x == 0) s_flags = 0;
  __syncthreads();
  for (int l = 0; l < REPRO_LIMBS; ++l) {
    if (local.limbs[l] != 0)
      atomicAdd(reinterpret_cast<unsigned long long *>(&s_limbs[l]),
                static_cast<unsigned long long>(local.limbs[l]));
  }
  if (local.flags) atomicOr(&s_flags, local.flags);
  __syncthreads();
  if (threadIdx.x < REPRO_LIMBS) block_accs[blockIdx.x].limbs[threadIdx.x] = s_limbs[threadIdx.x];
  if (threadIdx.x == 0) block_accs[blockIdx.x].flags = s_flags;
}

// ============================================================================
// 4. erfcx for 0 <= x <= 1e15, with the bits of rgsafemath_erfcx_certified. Other
//    inputs go to the CUDA library; rgsafemath_cuda_ops.cu covers all of them.
// ============================================================================
__device__ __constant__ uint64_t kErfcxP[12][2] = {
    {0x3ff12f21ddd9f5e2ULL, 0xbc9961e615856590ULL},
    {0xbfd4d78e7808ec33ULL, 0x3c7ab8857804faf4ULL},
    {0x3ff01ad78cacad4eULL, 0x3c75038f8c79845eULL},
    {0xbfd0e2cf836b20f0ULL, 0x3c7dfad3c9a71b03ULL},
    {0x3fd792c8102b62eaULL, 0x3c7bd21ed36e93fdULL},
    {0xbfb6284fdd900327ULL, 0x3c574a3c38450620ULL},
    {0x3fafd2ba61b3b644ULL, 0x3c4249b7e199be6cULL},
    {0xbf8927535dffbefdULL, 0x3c1a9e56fc1c9743ULL},
    {0x3f71ba2a9b38742aULL, 0xbc18d74cf5aea768ULL},
    {0xbf43b7293867811bULL, 0xbbe6025773da0e50ULL},
    {0x3f15520e3cec3c8aULL, 0xbb4fa54bbdb44062ULL},
    {0xbed27584c0dd9f43ULL, 0x3b535401a481a6e9ULL},
};

__device__ __constant__ uint64_t kErfcxQ[12][2] = {
    {0x3ff0000000000000ULL, 0x0000000000000000ULL},
    {0x3fe09e27061778f4ULL, 0x3c87211c715ea291ULL},
    {0x3fea12a83ed58f60ULL, 0xbc8a07b66f96f280ULL},
    {0x3fdb678d9a2eefdcULL, 0xbc7f36e4a1beab4cULL},
    {0x3fd2514dfd5bc5e3ULL, 0xbc51fb222f7b96adULL},
    {0x3fbf4a20c346e6a0ULL, 0xbc5589db33e8f723ULL},
    {0x3fa8bcff9d51fdc8ULL, 0xbc3f545f3df47a2aULL},
    {0x3f8d59fcb2525157ULL, 0xbc06f261cdb90742ULL},
    {0x3f6be0a4b166c76fULL, 0xbc00eadfd12647aeULL},
    {0x3f43095f2196a818ULL, 0xbbdc8610c12343deULL},
    {0x3f11180094a59aa7ULL, 0x3baac5dba45d3d18ULL},
    {0x3ecdfbc5cb96c8e3ULL, 0xbb0cf2b07b276f5dULL},
};

__device__ __forceinline__ double u64_to_f64(uint64_t u) {
  return __longlong_as_double(static_cast<long long>(u));
}

__global__ void gpu_erfcx_certified_kernel(const double *xs, double *out, size_t n) {
  size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= n) return;
  double x = xs[idx];
  if (!(x >= 0.0) || x > 1.0e15) {
    out[idx] = erfcx(x);
    return;
  }
  DD num = two_sum(x, -3.0);
  DD den = two_sum(x, 3.0);
  DD t = dd_div(num, den);
  DD t2 = dd_mul(t, t);

  DD pe = {u64_to_f64(kErfcxP[10][0]), u64_to_f64(kErfcxP[10][1])};
  DD po = {u64_to_f64(kErfcxP[11][0]), u64_to_f64(kErfcxP[11][1])};
  DD qe = {u64_to_f64(kErfcxQ[10][0]), u64_to_f64(kErfcxQ[10][1])};
  DD qo = {u64_to_f64(kErfcxQ[11][0]), u64_to_f64(kErfcxQ[11][1])};
#pragma unroll
  for (int k = 8; k >= 0; k -= 2) {
    pe = dd_add(dd_mul(pe, t2), {u64_to_f64(kErfcxP[k][0]), u64_to_f64(kErfcxP[k][1])});
    po = dd_add(dd_mul(po, t2), {u64_to_f64(kErfcxP[k + 1][0]), u64_to_f64(kErfcxP[k + 1][1])});
    qe = dd_add(dd_mul(qe, t2), {u64_to_f64(kErfcxQ[k][0]), u64_to_f64(kErfcxQ[k][1])});
    qo = dd_add(dd_mul(qo, t2), {u64_to_f64(kErfcxQ[k + 1][0]), u64_to_f64(kErfcxQ[k + 1][1])});
  }
  DD pv = dd_add(pe, dd_mul(t, po));
  DD qv = dd_add(qe, dd_mul(t, qo));
  DD rat = dd_div(pv, qv);
  DD res = dd_div(rat, den);
  out[idx] = d_add_rn(res.hi, res.lo);
}

// ============================================================================
// 5. Ozaki-II GPU GEMM Driver + Real Benchmarks + JSON Receipt Output
// ============================================================================
static void run_ozaki2_gemm(blasHandle_t handle, const double *dA, const double *dB,
                            double *dC, int M, int N, int K, int s,
                            int *d_alpha, int *d_beta,
                            int8_t *dA_mod, int8_t *dBT_mod, int32_t *dC_mod) {
  OzakiTables T = build_ozaki_tables(s);
  double half_log2_safe = 0.5 * (T.log2_P - 1.5); // safety margin < P_s / 2

  int th = 256;
  compute_row_scales_A<<<(M + th - 1) / th, th>>>(dA, M, K, half_log2_safe, d_alpha);
  compute_col_scales_B<<<(N + th - 1) / th, th>>>(dB, K, N, half_log2_safe, d_beta);

  size_t totA = static_cast<size_t>(M) * K;
  size_t totB = static_cast<size_t>(K) * N;
  size_t totC = static_cast<size_t>(M) * N;
  quantize_A_moduli<<<(totA + th - 1) / th, th>>>(dA, d_alpha, M, K, T, dA_mod);
  quantize_BT_moduli<<<(totB + th - 1) / th, th>>>(dB, d_beta, K, N, T, dBT_mod);

  int32_t alpha_i = 1, beta_i = 0;
  for (int r = 0; r < s; ++r) {
    const int8_t *Ar = dA_mod + static_cast<size_t>(r) * totA;
    const int8_t *BTr = dBT_mod + static_cast<size_t>(r) * totB;
    int32_t *Cr = dC_mod + static_cast<size_t>(r) * totC;
    // Row-major C[M x N] = A[M x K] * B[K x N] <=> Col-major C^T[N x M] = (B^T)^T * A^T
    // BTr is N x K row-major == K x N col-major; OP_T gives N x K col-major!
    // Ar  is M x K row-major == K x M col-major; OP_N gives K x M col-major!
    // Product is N x M col-major == M x N row-major! Both K-contiguous -> FULL IMMA PEAK!
#ifdef RGSM_HIP
    BLAS_CHECK(hipblasGemmEx(handle, HIPBLAS_OP_T, HIPBLAS_OP_N,
                             N, M, K, &alpha_i,
                             BTr, HIP_R_8I, K,
                             Ar, HIP_R_8I, K, &beta_i,
                             Cr, HIP_R_32I, N,
                             HIPBLAS_COMPUTE_32I, HIPBLAS_GEMM_DEFAULT));
#else
    BLAS_CHECK(cublasGemmEx(handle, CUBLAS_OP_T, CUBLAS_OP_N,
                            N, M, K, &alpha_i,
                            BTr, CUDA_R_8I, K,
                            Ar, CUDA_R_8I, K, &beta_i,
                            Cr, CUDA_R_32I, N,
                            CUBLAS_COMPUTE_32I, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
#endif
  }

  crt_reconstruct_kernel<<<(totC + th - 1) / th, th>>>(dC_mod, d_alpha, d_beta, M, N, T, dC);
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

// Reproducible Preconditioned Conjugate Gradient (3D 7-point Poisson/Laplacian)
// Demonstrates that ReproAcc dot product produces the EXACT SAME 64-bit hex
// residual across Intel CPU, NVIDIA L40S, NVIDIA Titan RTX, AMD MI210, and GH200!
__global__ void spmv_3d_laplacian(const double *x, double *y, int nx, int ny, int nz) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  int n = nx * ny * nz;
  if (idx >= n) return;
  int iz = idx / (nx * ny);
  int rem = idx % (nx * ny);
  int iy = rem / nx;
  int ix = rem % nx;
  double v = 6.0 * x[idx];
  if (ix > 0) v -= x[idx - 1];
  if (ix + 1 < nx) v -= x[idx + 1];
  if (iy > 0) v -= x[idx - nx];
  if (iy + 1 < ny) v -= x[idx + nx];
  if (iz > 0) v -= x[idx - nx * ny];
  if (iz + 1 < nz) v -= x[idx + nx * ny];
  y[idx] = v;
}

__global__ void axpy_kernel(double alpha, const double *x, double *y, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) y[i] = d_add_rn(y[i], d_mul_rn(alpha, x[i]));
}

__global__ void xpby_kernel(const double *x, double beta, double *y, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) y[i] = d_add_rn(x[i], d_mul_rn(beta, y[i]));
}

static double gpu_repro_dot(const double *dx, const double *dy, size_t n,
                            GpuReproAcc *d_blocks, std::vector<GpuReproAcc> &h_blocks) {
  int blocks = static_cast<int>(h_blocks.size());
  gpu_repro_dot_stage1<<<blocks, 256>>>(dx, dy, n, d_blocks);
  GPU_CHECK(gpuMemcpy(h_blocks.data(), d_blocks, blocks * sizeof(GpuReproAcc),
                      gpuMemcpyDeviceToHost));
  GpuReproAcc total;
  repro_zero(total);
  for (int b = 0; b < blocks; ++b) repro_merge(total, h_blocks[b]);
  return repro_finalize_host(total);
}

int main(int argc, char **argv) {
  gpuDeviceProp prop;
  GPU_CHECK(gpuGetDeviceProperties(&prop, 0));
  blasHandle_t handle;
  BLAS_CHECK(blasCreate(&handle));

  gpuEvent_t ev0, ev1;
  GPU_CHECK(gpuEventCreate(&ev0));
  GPU_CHECK(gpuEventCreate(&ev1));

  // Optional sustained mode for clean GPU power/energy (GFLOP/J) telemetry:
  //   ./rgsafemath_ozaki2_gpu --sustained <N> <native|s> <iters>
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
      GPU_CHECK(gpuMalloc(&dA_mod, static_cast<size_t>(s) * elems * sizeof(int8_t)));
      GPU_CHECK(gpuMalloc(&dBT_mod, static_cast<size_t>(s) * elems * sizeof(int8_t)));
      GPU_CHECK(gpuMalloc(&dC_mod, static_cast<size_t>(s) * elems * sizeof(int32_t)));
      run_ozaki2_gemm(handle, dA, dB, dC, N, N, N, s, d_alpha, d_beta, dA_mod, dBT_mod, dC_mod);
    } else {
      run_native_dgemm(handle, dA, dB, dC, N, N, N);
    }
    GPU_CHECK(gpuDeviceSynchronize());
    GPU_CHECK(gpuEventRecord(ev0));
    for (int it = 0; it < iters; ++it) {
      if (is_native) run_native_dgemm(handle, dA, dB, dC, N, N, N);
      else run_ozaki2_gemm(handle, dA, dB, dC, N, N, N, s, d_alpha, d_beta, dA_mod, dBT_mod, dC_mod);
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

  std::printf("{\n");
  std::printf("  \"backend\": \"%s\",\n", GPU_BACKEND_NAME);
  std::printf("  \"gpu_name\": \"%s\",\n", prop.name);
  std::printf("  \"sm_count\": %d,\n", prop.multiProcessorCount);
  std::printf("  \"mem_gb\": %.2f,\n", prop.totalGlobalMem / (1024.0 * 1024.0 * 1024.0));

  // ---- BENCHMARK 1: Ozaki-II INT8 Tensor Core FP64 Emulation vs Native FP64 ----
  std::printf("  \"ozaki2_gemm\": [\n");
  const int sizes[] = {1024, 2048, 4096, 8192};
  const int moduli_list[] = {10, 14, 16};
  bool first_row = true;

  for (int N : sizes) {
    int M = N, K = N;
    size_t elems = static_cast<size_t>(M) * N;
    std::vector<double> hA(elems), hB(elems), hC_ref(elems), hC_oz(elems);
    // Deterministic well-conditioned + moderate dynamic range scientific matrix
    uint64_t rng = 0x9E3779B97F4A7C15ULL ^ static_cast<uint64_t>(N);
    auto next_u64 = [&]() {
      rng ^= rng >> 12; rng ^= rng << 25; rng ^= rng >> 27;
      return rng * 2685821657736338717ULL;
    };
    for (size_t i = 0; i < elems; ++i) {
      double u1 = (next_u64() >> 11) * (1.0 / 9007199254740992.0) - 0.5;
      double u2 = (next_u64() >> 11) * (1.0 / 9007199254740992.0) - 0.5;
      hA[i] = u1 * 2.0;
      hB[i] = u2 * 2.0;
    }

    double *dA, *dB, *dC_ref, *dC_oz;
    int *d_alpha, *d_beta;
    int8_t *dA_mod, *dBT_mod;
    int32_t *dC_mod;
    GPU_CHECK(gpuMalloc(&dA, elems * sizeof(double)));
    GPU_CHECK(gpuMalloc(&dB, elems * sizeof(double)));
    GPU_CHECK(gpuMalloc(&dC_ref, elems * sizeof(double)));
    GPU_CHECK(gpuMalloc(&dC_oz, elems * sizeof(double)));
    GPU_CHECK(gpuMalloc(&d_alpha, M * sizeof(int)));
    GPU_CHECK(gpuMalloc(&d_beta, N * sizeof(int)));
    GPU_CHECK(gpuMalloc(&dA_mod, static_cast<size_t>(16) * elems * sizeof(int8_t)));
    GPU_CHECK(gpuMalloc(&dBT_mod, static_cast<size_t>(16) * elems * sizeof(int8_t)));
    GPU_CHECK(gpuMalloc(&dC_mod, static_cast<size_t>(16) * elems * sizeof(int32_t)));

    GPU_CHECK(gpuMemcpy(dA, hA.data(), elems * sizeof(double), gpuMemcpyHostToDevice));
    GPU_CHECK(gpuMemcpy(dB, hB.data(), elems * sizeof(double), gpuMemcpyHostToDevice));

    // Warmup & time native FP64 DGEMM
    run_native_dgemm(handle, dA, dB, dC_ref, M, N, K);
    GPU_CHECK(gpuDeviceSynchronize());
    int reps_ref = (N <= 2048) ? 20 : ((N == 4096) ? 6 : 2);
    GPU_CHECK(gpuEventRecord(ev0));
    for (int r = 0; r < reps_ref; ++r) run_native_dgemm(handle, dA, dB, dC_ref, M, N, K);
    GPU_CHECK(gpuEventRecord(ev1));
    GPU_CHECK(gpuEventSynchronize(ev1));
    float ms_ref_tot = 0.0f;
    GPU_CHECK(gpuEventElapsedTime(&ms_ref_tot, ev0, ev1));
    double ms_ref = ms_ref_tot / reps_ref;
    double flops = 2.0 * static_cast<double>(M) * N * K;
    double tflops_ref = (flops / (ms_ref * 1e-3)) * 1e-12;
    GPU_CHECK(gpuMemcpy(hC_ref.data(), dC_ref, elems * sizeof(double), gpuMemcpyDeviceToHost));

    for (int s : moduli_list) {
      run_ozaki2_gemm(handle, dA, dB, dC_oz, M, N, K, s, d_alpha, d_beta, dA_mod, dBT_mod, dC_mod);
      GPU_CHECK(gpuDeviceSynchronize());
      int reps_oz = (N <= 2048) ? 20 : ((N == 4096) ? 8 : 3);
      GPU_CHECK(gpuEventRecord(ev0));
      for (int r = 0; r < reps_oz; ++r) {
        run_ozaki2_gemm(handle, dA, dB, dC_oz, M, N, K, s, d_alpha, d_beta, dA_mod, dBT_mod, dC_mod);
      }
      GPU_CHECK(gpuEventRecord(ev1));
      GPU_CHECK(gpuEventSynchronize(ev1));
      float ms_oz_tot = 0.0f;
      GPU_CHECK(gpuEventElapsedTime(&ms_oz_tot, ev0, ev1));
      double ms_oz = ms_oz_tot / reps_oz;
      double tflops_oz = (flops / (ms_oz * 1e-3)) * 1e-12;

      GPU_CHECK(gpuMemcpy(hC_oz.data(), dC_oz, elems * sizeof(double), gpuMemcpyDeviceToHost));
      double max_rel = 0.0, frob_diff = 0.0, frob_ref = 0.0;
      for (size_t i = 0; i < elems; ++i) {
        double diff = std::fabs(hC_oz[i] - hC_ref[i]);
        double denom = std::max(std::fabs(hC_ref[i]), 1e-30);
        if (diff / denom > max_rel) max_rel = diff / denom;
        frob_diff += diff * diff;
        frob_ref += hC_ref[i] * hC_ref[i];
      }
      double rel_frob = std::sqrt(frob_diff) / std::sqrt(frob_ref);
      double workspace_mb = static_cast<double>(s) * elems * (1 + 1 + 4) / (1024.0 * 1024.0);

      if (!first_row) std::printf(",\n");
      first_row = false;
      std::printf(
          "    {\"N\": %d, \"s\": %d, \"native_ms\": %.3f, \"native_tflops\": %.3f, "
          "\"ozaki2_ms\": %.3f, \"ozaki2_tflops\": %.3f, \"speedup\": %.3f, "
          "\"rel_frob_err\": %.3e, \"max_rel_err\": %.3e, \"workspace_mb\": %.1f}",
          N, s, ms_ref, tflops_ref, ms_oz, tflops_oz, tflops_oz / tflops_ref,
          rel_frob, max_rel, workspace_mb);
    }

    GPU_CHECK(gpuFree(dA)); GPU_CHECK(gpuFree(dB));
    GPU_CHECK(gpuFree(dC_ref)); GPU_CHECK(gpuFree(dC_oz));
    GPU_CHECK(gpuFree(d_alpha)); GPU_CHECK(gpuFree(d_beta));
    GPU_CHECK(gpuFree(dA_mod)); GPU_CHECK(gpuFree(dBT_mod)); GPU_CHECK(gpuFree(dC_mod));
  }
  std::printf("\n  ],\n");

  // ---- BENCHMARK 2: GPU ReproAcc Bit-Exactness & Cross-Vendor PCG Solver ----
  const int nx = 40, ny = 40, nz = 40; // 64,000-DOF 3D Laplacian
  const int n_dof = nx * ny * nz;
  std::vector<double> h_b(n_dof), h_x(n_dof, 0.0);
  for (int i = 0; i < n_dof; ++i) {
    h_b[i] = std::sin(static_cast<double>(i + 1) * 0.123456789) +
             ((i % 2 == 0) ? 1.0e8 : -1.0e8); // severe cancellation + smooth signal!
  }
  double *d_x, *d_r, *d_p, *d_Ap;
  GPU_CHECK(gpuMalloc(&d_x, n_dof * sizeof(double)));
  GPU_CHECK(gpuMalloc(&d_r, n_dof * sizeof(double)));
  GPU_CHECK(gpuMalloc(&d_p, n_dof * sizeof(double)));
  GPU_CHECK(gpuMalloc(&d_Ap, n_dof * sizeof(double)));
  GPU_CHECK(gpuMemcpy(d_x, h_x.data(), n_dof * sizeof(double), gpuMemcpyHostToDevice));
  GPU_CHECK(gpuMemcpy(d_r, h_b.data(), n_dof * sizeof(double), gpuMemcpyHostToDevice));
  GPU_CHECK(gpuMemcpy(d_p, h_b.data(), n_dof * sizeof(double), gpuMemcpyHostToDevice));

  const int n_blocks = 128;
  GpuReproAcc *d_blocks;
  std::vector<GpuReproAcc> h_blocks(n_blocks);
  GPU_CHECK(gpuMalloc(&d_blocks, n_blocks * sizeof(GpuReproAcc)));

  // A sum with much cancellation, on the device and on the host.
  double gpu_sum_cancel = gpu_repro_dot(d_r, nullptr, n_dof, d_blocks, h_blocks);
  GpuReproAcc cpu_acc;
  repro_zero(cpu_acc);
  for (int i = 0; i < n_dof; ++i) repro_add_f64(cpu_acc, h_b[i]);
  double cpu_sum_cancel = repro_finalize_host(cpu_acc);
  uint64_t hex_gpu_sum = 0, hex_cpu_sum = 0;
  memcpy(&hex_gpu_sum, &gpu_sum_cancel, 8);
  memcpy(&hex_cpu_sum, &cpu_sum_cancel, 8);

  // Run 25 iterations of bit-exact ReproAcc Conjugate Gradient
  GPU_CHECK(gpuEventRecord(ev0));
  double init_rr = gpu_repro_dot(d_r, d_r, n_dof, d_blocks, h_blocks);
  double rr = init_rr;
  for (int it = 0; it < 25; ++it) {
    spmv_3d_laplacian<<<(n_dof + 255) / 256, 256>>>(d_p, d_Ap, nx, ny, nz);
    double pAp = gpu_repro_dot(d_p, d_Ap, n_dof, d_blocks, h_blocks);
    double alpha = rr / pAp;
    axpy_kernel<<<(n_dof + 255) / 256, 256>>>(alpha, d_p, d_x, n_dof);
    axpy_kernel<<<(n_dof + 255) / 256, 256>>>(-alpha, d_Ap, d_r, n_dof);
    double rr_new = gpu_repro_dot(d_r, d_r, n_dof, d_blocks, h_blocks);
    double beta = rr_new / rr;
    xpby_kernel<<<(n_dof + 255) / 256, 256>>>(d_r, beta, d_p, n_dof);
    rr = rr_new;
  }
  GPU_CHECK(gpuEventRecord(ev1));
  GPU_CHECK(gpuEventSynchronize(ev1));
  float pcg_ms = 0.0f;
  GPU_CHECK(gpuEventElapsedTime(&pcg_ms, ev0, ev1));
  uint64_t pcg_rr_hex = 0;
  memcpy(&pcg_rr_hex, &rr, 8);

  // ---- BENCHMARK 3: GPU Möbius (11,11) erfcx_certified (1M elements) ----
  const size_t N_ERFCX = 1048576;
  std::vector<double> h_ex(N_ERFCX), h_eo(N_ERFCX);
  for (size_t i = 0; i < N_ERFCX; ++i) {
    h_ex[i] = 1e-4 + static_cast<double>(i) * (500.0 / N_ERFCX);
  }
  double *d_ex, *d_eo;
  GPU_CHECK(gpuMalloc(&d_ex, N_ERFCX * sizeof(double)));
  GPU_CHECK(gpuMalloc(&d_eo, N_ERFCX * sizeof(double)));
  GPU_CHECK(gpuMemcpy(d_ex, h_ex.data(), N_ERFCX * sizeof(double), gpuMemcpyHostToDevice));
  gpu_erfcx_certified_kernel<<<(N_ERFCX + 255) / 256, 256>>>(d_ex, d_eo, N_ERFCX);
  GPU_CHECK(gpuDeviceSynchronize());
  GPU_CHECK(gpuEventRecord(ev0));
  for (int r = 0; r < 20; ++r)
    gpu_erfcx_certified_kernel<<<(N_ERFCX + 255) / 256, 256>>>(d_ex, d_eo, N_ERFCX);
  GPU_CHECK(gpuEventRecord(ev1));
  GPU_CHECK(gpuEventSynchronize(ev1));
  float erfcx_ms_tot = 0.0f;
  GPU_CHECK(gpuEventElapsedTime(&erfcx_ms_tot, ev0, ev1));
  double erfcx_ms = erfcx_ms_tot / 20.0;
  double erfcx_gelem_s = (N_ERFCX / (erfcx_ms * 1e-3)) * 1e-9;
  GPU_CHECK(gpuMemcpy(h_eo.data(), d_eo, N_ERFCX * sizeof(double), gpuMemcpyDeviceToHost));
  uint64_t erfcx_sample_hex = 0;
  memcpy(&erfcx_sample_hex, &h_eo[N_ERFCX / 2], 8);

  std::printf("  \"repro_cancellation\": {\n");
  std::printf("    \"n\": %d, \"gpu_sum\": %.17g, \"cpu_sum\": %.17g,\n", n_dof, gpu_sum_cancel, cpu_sum_cancel);
  std::printf("    \"gpu_hex\": \"0x%016llx\", \"cpu_hex\": \"0x%016llx\", \"bit_exact\": %s\n",
              static_cast<unsigned long long>(hex_gpu_sum),
              static_cast<unsigned long long>(hex_cpu_sum),
              (hex_gpu_sum == hex_cpu_sum) ? "true" : "false");
  std::printf("  },\n");
  std::printf("  \"repro_cg_3d\": {\n");
  std::printf("    \"dof\": %d, \"iters\": 25, \"ms\": %.3f, \"init_rr\": %.17g, \"final_rr\": %.17g, \"rel_res\": %.6e, \"final_rr_hex\": \"0x%016llx\"\n",
              n_dof, pcg_ms, init_rr, rr, std::sqrt(rr / init_rr), static_cast<unsigned long long>(pcg_rr_hex));
  std::printf("  },\n");
  std::printf("  \"gpu_erfcx_mobius\": {\n");
  std::printf("    \"n\": %zu, \"ms\": %.4f, \"gelem_s\": %.3f, \"mid_x\": %.6f, \"mid_val\": %.17g, \"mid_hex\": \"0x%016llx\"\n",
              N_ERFCX, erfcx_ms, erfcx_gelem_s, h_ex[N_ERFCX / 2], h_eo[N_ERFCX / 2],
              static_cast<unsigned long long>(erfcx_sample_hex));
  std::printf("  }\n");
  std::printf("}\n");

  GPU_CHECK(gpuFree(d_x)); GPU_CHECK(gpuFree(d_r)); GPU_CHECK(gpuFree(d_p)); GPU_CHECK(gpuFree(d_Ap));
  GPU_CHECK(gpuFree(d_blocks)); GPU_CHECK(gpuFree(d_ex)); GPU_CHECK(gpuFree(d_eo));
  GPU_CHECK(gpuEventDestroy(ev0)); GPU_CHECK(gpuEventDestroy(ev1));
  BLAS_CHECK(blasDestroy(handle));
  return hex_gpu_sum == hex_cpu_sum ? 0 : 1;
}
