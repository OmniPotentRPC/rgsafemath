// SPDX-License-Identifier: MIT
// Real gpridge Inverse-Distance SexpatCF Joint Energy+Force GP Training Benchmark
//
// Builds the EXACT gpridge atomistic covariance kernel on inverse interatomic
// distances u_{ab}(R) = 1 / ||r_a - r_b||_2 with analytical 1st & 2nd derivatives:
//   k(R, R') = sigma_m^2 * exp(-0.5 * sum_{a<b} (u_{ab}(R) - u_{ab}(R'))^2 / ell^2)
//   K_{IJ}   = [ k,             nabla_{R'}^T k         ]
//              [ nabla_R k,     nabla_R nabla_{R'}^T k ]  in R^{(1+3A)x(1+3A)}
//
// Compares blocked Cholesky (TrainingCholesky.cpp panel_width=256) + NLML + GP weights:
//   (A) WITHOUT rgsafemath: native GPU FP64 cuBLAS/hipBLAS trailing updates
//   (B) WITH    rgsafemath (L_inf scaling, cs_l2=0)
//   (C) WITH    rgsafemath (Theorem 2 Cauchy-Schwarz L2 scaling, cs_l2=1, Q16.112 CRT)
//
// Proves real-world computational-chemistry impact on inverse-distance derivative GPs:
//   1. Exact Cauchy-Schwarz L2 bits gained & residual reduction on 1/r, 1/r^3, 1/r^6 blocks
//   2. Posterior energy+force weight residual ||K*alpha - y||_2 / ||y||_2 vs native FP64
//   3. 0-bit cross-vendor determinism of L, alpha_E, alpha_F, and NLML across GPUs!

#include <dlfcn.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#if defined(RGSM_WASM_CPU)
#include "rgsafemath_wasm_cuda.h"
#elif defined(RGSM_HIP)
#include <hip/hip_runtime.h>
#include <hipblas/hipblas.h>
#else
#include <cuda_runtime.h>
#include <cublas_v2.h>
#endif

#if defined(RGSM_GPRIDGE_STATIC)
extern "C" {
void* gpr_training_product_create_v1(char* error, size_t capacity);
void gpr_training_product_destroy_v1(void* workspace);
int gpr_training_product_gemm_v1(void* workspace, int transpose_a, int transpose_b,
                                 int64_t m, int64_t n, int64_t k, double alpha,
                                 const double* a, int64_t lda, const double* b,
                                 int64_t ldb, double beta, double* c, int64_t ldc,
                                 char* error, size_t capacity);
}
#endif

extern "C" {
using CreateFn = void* (*)(char*, size_t);
using DestroyFn = void (*)(void*);
using GemmFn = int (*)(void*, int, int, int64_t, int64_t, int64_t, double,
                       const double*, int64_t, const double*, int64_t, double,
                       double*, int64_t, char*, size_t);
}

#if defined(RGSM_WASM_CPU)
// glibc and Emscripten exp differ by one ulp on some arguments. The WebAssembly
// CPU run and the native CPU run of this same source both use this reduction
// so the covariance, the factor, and the weights compare bit for bit.
static double rgsm_exp(double x) {
  if (!(x == x)) return x;
  if (x > 709.78271289338397) return INFINITY;
  if (x < -745.1332191019412) return 0.0;
  const double inv_ln2 = 0x1.71547652b82fep+0;
  const double ln2 = 0x1.62e42fefa39efp-1;
  double n_d = std::floor(x * inv_ln2 + 0.5);
  double r = x - n_d * ln2;
  // Horner form of the degree-14 Taylor polynomial. Every rounding is a
  // plain multiply or add, so both compilers produce the same bits.
  double p = 0x1.93974a8c07c9dp-37;  // 1/14!
  p = p * r + 0x1.6124613a86d09p-33; // 1/13!
  p = p * r + 0x1.1eed8eff8d898p-29; // 1/12!
  p = p * r + 0x1.ae64567f544e4p-26; // 1/11!
  p = p * r + 0x1.27e4fb7789f5cp-22; // 1/10!
  p = p * r + 0x1.71de3a556c734p-19; // 1/9!
  p = p * r + 0x1.a01a01a01a01ap-16; // 1/8!
  p = p * r + 0x1.a01a01a01a01ap-13; // 1/7!
  p = p * r + 0x1.6c16c16c16c17p-10; // 1/6!
  p = p * r + 0x1.1111111111111p-7;  // 1/5!
  p = p * r + 0x1.5555555555555p-5;  // 1/4!
  p = p * r + 0x1.5555555555555p-3;  // 1/3!
  p = p * r + 0.5;
  p = p * r + 1.0;
  p = p * r + 1.0;
  return std::ldexp(p, static_cast<int>(n_d));
}

// sin and cos of the geometry. glibc and Emscripten differ by one ulp.
static double rgsm_sin(double x) {
  if (!(x == x)) return x;
  const double two_pi = 0x1.921fb54442d18p+2;
  const double pi = 0x1.921fb54442d18p+1;
  const double inv_two_pi = 0x1.45f306dc9c883p-3;
  double n_d = std::floor(x * inv_two_pi);
  double r = x - n_d * two_pi;
  if (r > pi) r -= two_pi;
  double r2 = r * r;
  double p = 0x1.259f98b4358adp-103;
  p = p * r2 + -0x1.d1ab1c2dccea3p-94;
  p = p * r2 + 0x1.3f3ccdd165fa9p-84;
  p = p * r2 + -0x1.761b41316381ap-75;
  p = p * r2 + 0x1.71b8ef6dcf572p-66;
  p = p * r2 + -0x1.2f49b46814157p-57;
  p = p * r2 + 0x1.952c77030ad4ap-49;
  p = p * r2 + -0x1.ae7f3e733b81fp-41;
  p = p * r2 + 0x1.6124613a86d09p-33;
  p = p * r2 + -0x1.ae64567f544e4p-26;
  p = p * r2 + 0x1.71de3a556c734p-19;
  p = p * r2 + -0x1.a01a01a01a01ap-13;
  p = p * r2 + 0x1.1111111111111p-7;
  p = p * r2 + -0x1.5555555555555p-3;
  p = p * r2 + 1.0;
  return p * r;
}

static double rgsm_cos(double x) {
  if (!(x == x)) return x;
  const double two_pi = 0x1.921fb54442d18p+2;
  const double pi = 0x1.921fb54442d18p+1;
  const double inv_two_pi = 0x1.45f306dc9c883p-3;
  double n_d = std::floor(x * inv_two_pi);
  double r = x - n_d * two_pi;
  if (r > pi) r -= two_pi;
  double r2 = r * r;
  double p = 0x1.0a18a2635085dp-98;
  p = p * r2 + -0x1.88e85fc6a4e5ap-89;
  p = p * r2 + 0x1.f2cf01972f578p-80;
  p = p * r2 + -0x1.0ce396db7f853p-70;
  p = p * r2 + 0x1.e542ba4020225p-62;
  p = p * r2 + -0x1.6827863b97d97p-53;
  p = p * r2 + 0x1.ae7f3e733b81fp-45;
  p = p * r2 + -0x1.93974a8c07c9dp-37;
  p = p * r2 + 0x1.1eed8eff8d898p-29;
  p = p * r2 + -0x1.27e4fb7789f5cp-22;
  p = p * r2 + 0x1.a01a01a01a01ap-16;
  p = p * r2 + -0x1.6c16c16c16c17p-10;
  p = p * r2 + 0x1.5555555555555p-5;
  p = p * r2 + -0.5;
  p = p * r2 + 1.0;
  return p;
}
#endif

static uint64_t fnv1a_f64(const double *p, size_t n) {
  uint64_t h = 14695981039346656037ULL;
  for (size_t i = 0; i < n; ++i) {
    uint64_t b = 0;
    std::memcpy(&b, &p[i], 8);
    if ((b << 1) == 0) b = 0;
    for (int k = 0; k < 8; ++k) {
      h ^= (b >> (k * 8)) & 0xFFULL;
      h *= 1099511628211ULL;
    }
  }
  return h;
}

static bool factor_panel_colmajor(double *L, int64_t ld, int64_t rows, int64_t width) {
  for (int64_t j = 0; j < width; ++j) {
    double diag = L[j + j * ld];
    for (int64_t k = 0; k < j; ++k) {
      double v = L[j + k * ld];
      diag -= v * v;
    }
    if (!(diag > 0.0)) return false;
    double ljj = std::sqrt(diag);
    L[j + j * ld] = ljj;
    double inv_ljj = 1.0 / ljj;
    for (int64_t i = j + 1; i < rows; ++i) {
      double sum = L[i + j * ld];
      for (int64_t k = 0; k < j; ++k) sum -= L[i + k * ld] * L[j + k * ld];
      L[i + j * ld] = sum * inv_ljj;
    }
  }
  return true;
}

struct NativeGpuBlas {
#if defined(RGSM_HIP)
  hipblasHandle_t h{};
#else
  cublasHandle_t h{};
#endif
  double *dA = nullptr, *dB = nullptr, *dC = nullptr;
  size_t capA = 0, capB = 0, capC = 0;
  NativeGpuBlas() {
#if defined(RGSM_HIP)
    hipblasCreate(&h);
#else
    cublasCreate(&h);
#endif
  }
  ~NativeGpuBlas() {
#if defined(RGSM_HIP)
    if (dA) hipFree(dA); if (dB) hipFree(dB); if (dC) hipFree(dC);
    hipblasDestroy(h);
#else
    if (dA) cudaFree(dA); if (dB) cudaFree(dB); if (dC) cudaFree(dC);
    cublasDestroy(h);
#endif
  }
  void gemm_nt(int64_t m, int64_t n, int64_t k, double alpha,
               const double *A, int64_t lda, const double *B, int64_t ldb,
               double beta, double *C, int64_t ldc) {
    size_t bA = static_cast<size_t>(m) * k * sizeof(double);
    size_t bB = static_cast<size_t>(n) * k * sizeof(double);
    size_t bC = static_cast<size_t>(m) * n * sizeof(double);
#if defined(RGSM_HIP)
    if (bA > capA) { if (dA) hipFree(dA); hipMalloc(&dA, bA); capA = bA; }
    if (bB > capB) { if (dB) hipFree(dB); hipMalloc(&dB, bB); capB = bB; }
    if (bC > capC) { if (dC) hipFree(dC); hipMalloc(&dC, bC); capC = bC; }
    hipMemcpy2D(dA, m * 8, A, lda * 8, m * 8, k, hipMemcpyHostToDevice);
    hipMemcpy2D(dB, n * 8, B, ldb * 8, n * 8, k, hipMemcpyHostToDevice);
    hipMemcpy2D(dC, m * 8, C, ldc * 8, m * 8, n, hipMemcpyHostToDevice);
    hipblasDgemm(h, HIPBLAS_OP_N, HIPBLAS_OP_T, m, n, k, &alpha, dA, m, dB, n, &beta, dC, m);
    hipDeviceSynchronize();
    hipMemcpy2D(C, ldc * 8, dC, m * 8, m * 8, n, hipMemcpyDeviceToHost);
#else
    if (bA > capA) { if (dA) cudaFree(dA); cudaMalloc(&dA, bA); capA = bA; }
    if (bB > capB) { if (dB) cudaFree(dB); cudaMalloc(&dB, bB); capB = bB; }
    if (bC > capC) { if (dC) cudaFree(dC); cudaMalloc(&dC, bC); capC = bC; }
    cudaMemcpy2D(dA, m * 8, A, lda * 8, m * 8, k, cudaMemcpyHostToDevice);
    cudaMemcpy2D(dB, n * 8, B, ldb * 8, n * 8, k, cudaMemcpyHostToDevice);
    cudaMemcpy2D(dC, m * 8, C, ldc * 8, m * 8, n, cudaMemcpyHostToDevice);
    cublasDgemm(h, CUBLAS_OP_N, CUBLAS_OP_T, m, n, k, &alpha, dA, m, dB, n, &beta, dC, m);
    cudaDeviceSynchronize();
    cudaMemcpy2D(C, ldc * 8, dC, m * 8, m * 8, n, cudaMemcpyDeviceToHost);
#endif
  }
};

// Build EXACT gpridge Inverse-Distance SexpatCF Joint Energy+Force Covariance Matrix K
// A = 8 moving atoms -> P = 28 inverse-distance pairs u_{ab} = 1/r_{ab}, D = 1 + 3A = 25 obs/image.
// Total dimension N = M_images * D (e.g. M=80 -> N=2000, M=160 -> N=4000).
static void build_sexpat_invdist_gp(int M_images, int A, double sigma_m2, double ell,
                                    double noise_E, double noise_F,
                                    std::vector<double> &K, std::vector<double> &y,
                                    double &mean_cs_bits_gained) {
  const int P = A * (A - 1) / 2;
  const int F = 3 * A;
  const int D = 1 + F;
  const int N = M_images * D;
  const double inv_ell2 = 1.0 / (ell * ell);

  // Generate M_images molecular geometries along an isomerization / bond-breaking path
  // plus thermal dimer/NEB perturbations (interatomic distances in [1.05, 4.5] Angstrom!)
  uint64_t rng = 0x517cc1b727220a95ULL;
  auto next_u = [&]() -> double {
    rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
    return static_cast<double>(rng >> 11) * 0x1.0p-53;
  };
  std::vector<double> R(static_cast<size_t>(M_images) * F, 0.0);
  for (int m = 0; m < M_images; ++m) {
    double s = static_cast<double>(m) / std::max(1, M_images - 1); // reaction coord in [0,1]
    for (int a = 0; a < A; ++a) {
      double angle = 2.0 * M_PI * static_cast<double>(a) / static_cast<double>(A);
      double rad = 1.55 + 0.35 * (a % 2) + 0.45 * s * (a == 0 ? 1.4 : (a == 1 ? -0.5 : 0.15));
#if defined(RGSM_WASM_CPU)
      double z = 0.65 * rgsm_sin(angle + 1.1 * s) + (a == 0 ? 0.9 * s : 0.0);
      R[static_cast<size_t>(m) * F + 3 * a + 0] = rad * rgsm_cos(angle) + 0.06 * (next_u() - 0.5);
      R[static_cast<size_t>(m) * F + 3 * a + 1] = rad * rgsm_sin(angle) + 0.06 * (next_u() - 0.5);
#else
      double z = 0.65 * std::sin(angle + 1.1 * s) + (a == 0 ? 0.9 * s : 0.0);
      R[static_cast<size_t>(m) * F + 3 * a + 0] = rad * std::cos(angle) + 0.06 * (next_u() - 0.5);
      R[static_cast<size_t>(m) * F + 3 * a + 1] = rad * std::sin(angle) + 0.06 * (next_u() - 0.5);
#endif
      R[static_cast<size_t>(m) * F + 3 * a + 2] = z + 0.06 * (next_u() - 0.5);
    }
  }

  // Precompute inverse distances u[m][p] = 1/r_{ab} and Jacobians J[m][p][c] = du_p / dR_c
  std::vector<double> U(static_cast<size_t>(M_images) * P, 0.0);
  std::vector<double> J(static_cast<size_t>(M_images) * P * F, 0.0);
  y.assign(N, 0.0);

  for (int m = 0; m < M_images; ++m) {
    const double *Rm = &R[static_cast<size_t>(m) * F];
    double *Um = &U[static_cast<size_t>(m) * P];
    double *Jm = &J[static_cast<size_t>(m) * P * F];
    int p = 0;
    double E_m = 0.0;
    double *Fm = &y[static_cast<size_t>(m) * D + 1];
    for (int a = 0; a < A; ++a) {
      for (int b = a + 1; b < A; ++b, ++p) {
        double dx = Rm[3 * a + 0] - Rm[3 * b + 0];
        double dy = Rm[3 * a + 1] - Rm[3 * b + 1];
        double dz = Rm[3 * a + 2] - Rm[3 * b + 2];
        double r2 = dx * dx + dy * dy + dz * dz;
        double r = std::sqrt(r2);
        double inv_r = 1.0 / r;
        double inv_r3 = inv_r / r2;
        Um[p] = inv_r;
        // du_p / dr_a = -(r_a - r_b) / r^3 ; du_p / dr_b = +(r_a - r_b) / r^3
        Jm[p * F + 3 * a + 0] = -dx * inv_r3;
        Jm[p * F + 3 * a + 1] = -dy * inv_r3;
        Jm[p * F + 3 * a + 2] = -dz * inv_r3;
        Jm[p * F + 3 * b + 0] = +dx * inv_r3;
        Jm[p * F + 3 * b + 1] = +dy * inv_r3;
        Jm[p * F + 3 * b + 2] = +dz * inv_r3;

        // Smooth physical Morse/LJ-like energy + analytical forces in inverse-distance u = 1/r!
        double u_eq = 0.48;
        double du = inv_r - u_eq;
        E_m += 0.5 * du * du + 0.1 * inv_r;
        double dE_du = du + 0.1;
        for (int c = 0; c < 3; ++c) {
          Fm[3 * a + c] += dE_du * Jm[p * F + 3 * a + c];
          Fm[3 * b + c] += dE_du * Jm[p * F + 3 * b + c];
        }
      }
    }
    y[static_cast<size_t>(m) * D] = E_m;
  }

  // Assemble exact joint (1+3A)x(1+3A) block SPD covariance matrix K (col-major N x N)
  K.assign(static_cast<size_t>(N) * N, 0.0);
  std::vector<double> d_vec(P), gI(F), gJ(F);
  for (int I = 0; I < M_images; ++I) {
    const double *UI = &U[static_cast<size_t>(I) * P];
    const double *JI = &J[static_cast<size_t>(I) * P * F];
    for (int Jidx = I; Jidx < M_images; ++Jidx) {
      const double *UJ = &U[static_cast<size_t>(Jidx) * P];
      const double *JJ = &J[static_cast<size_t>(Jidx) * P * F];
      double q = 0.0;
      for (int p = 0; p < P; ++p) {
        double diff = UI[p] - UJ[p];
        q += diff * diff * inv_ell2;
        d_vec[p] = diff * inv_ell2;
      }
#if defined(RGSM_WASM_CPU)
      double k_val = sigma_m2 * rgsm_exp(-0.5 * q);
#else
      double k_val = sigma_m2 * std::exp(-0.5 * q);
#endif
      // gI = JI^T * d_vec, gJ = JJ^T * d_vec
      std::fill(gI.begin(), gI.end(), 0.0);
      std::fill(gJ.begin(), gJ.end(), 0.0);
      for (int p = 0; p < P; ++p) {
        double dp = d_vec[p];
        const double *JIp = &JI[p * F];
        const double *JJp = &JJ[p * F];
        for (int c = 0; c < F; ++c) {
          gI[c] += JIp[c] * dp;
          gJ[c] += JJp[c] * dp;
        }
      }

      int r0 = I * D;
      int c0 = Jidx * D;
      // Energy-Energy
      K[r0 + static_cast<size_t>(c0) * N] = k_val;
      K[c0 + static_cast<size_t>(r0) * N] = k_val;
      // Energy-Force & Force-Energy
      for (int c = 0; c < F; ++c) {
        double k_EF = +k_val * gJ[c];
        double k_FE = -k_val * gI[c];
        K[r0 + static_cast<size_t>(c0 + 1 + c) * N] = k_EF;
        K[(c0 + 1 + c) + static_cast<size_t>(r0) * N] = k_EF;
        K[(r0 + 1 + c) + static_cast<size_t>(c0) * N] = k_FE;
        K[c0 + static_cast<size_t>(r0 + 1 + c) * N] = k_FE;
      }
      // Force-Force Hessian block: k * (JI^T * diag(inv_ell2) * JJ - gI * gJ^T)
      for (int ci = 0; ci < F; ++ci) {
        for (int cj = 0; cj < F; ++cj) {
          double dot = 0.0;
          for (int p = 0; p < P; ++p) dot += JI[p * F + ci] * JJ[p * F + cj];
          double h_ij = k_val * (inv_ell2 * dot - gI[ci] * gJ[cj]);
          K[(r0 + 1 + ci) + static_cast<size_t>(c0 + 1 + cj) * N] = h_ij;
          K[(c0 + 1 + cj) + static_cast<size_t>(r0 + 1 + ci) * N] = h_ij;
        }
      }
    }
    // Diagonal noise floors (separate energy vs force noise as in gpridge!)
    int r0 = I * D;
    K[r0 + static_cast<size_t>(r0) * N] += noise_E;
    for (int c = 0; c < F; ++c) {
      K[(r0 + 1 + c) + static_cast<size_t>(r0 + 1 + c) * N] += noise_F;
    }
  }

  // Measure exact Theorem 2 Cauchy-Schwarz L2 bits gained across rows of K!
  double sum_bits = 0.0;
  for (int i = 0; i < N; ++i) {
    double maxv = 0.0, s2 = 0.0;
    for (int j = 0; j < N; ++j) {
      double v = std::fabs(K[i + static_cast<size_t>(j) * N]);
      if (v > maxv) maxv = v;
      s2 += v * v;
    }
    double l2 = std::sqrt(s2);
    if (l2 > 0.0 && maxv > 0.0) {
      sum_bits += 2.0 * std::log2((std::sqrt(static_cast<double>(N)) * maxv) / l2);
    }
  }
  mean_cs_bits_gained = sum_bits / static_cast<double>(N);
}

static std::vector<double> solve_cholesky(const std::vector<double> &L, int N,
                                          const std::vector<double> &y, double &logdet) {
  std::vector<double> z = y;
  logdet = 0.0;
  for (int i = 0; i < N; ++i) {
    double s = z[i];
    for (int k = 0; k < i; ++k) s -= L[i + static_cast<size_t>(k) * N] * z[k];
    double d = L[i + static_cast<size_t>(i) * N];
    z[i] = s / d;
    logdet += 2.0 * std::log(d);
  }
  std::vector<double> alpha = z;
  for (int i = N - 1; i >= 0; --i) {
    double s = alpha[i];
    for (int k = i + 1; k < N; ++k) s -= L[k + static_cast<size_t>(i) * N] * alpha[k];
    alpha[i] = s / L[i + static_cast<size_t>(i) * N];
  }
  return alpha;
}

static double gp_residual(const std::vector<double> &K, int N,
                          const std::vector<double> &alpha, const std::vector<double> &y) {
  double num = 0.0, den = 0.0;
  for (int i = 0; i < N; ++i) {
    double s = 0.0;
    for (int j = 0; j < N; ++j) s += K[i + static_cast<size_t>(j) * N] * alpha[j];
    double r = s - y[i];
    num += r * r;
    den += y[i] * y[i];
  }
  return std::sqrt(num / den);
}

struct BenchOut {
  bool ok;
  double wall_ms;
  double gemm_ms;
  double rel_res;
  double nlml;
  uint64_t digest_L;
  uint64_t digest_alpha;
};

static BenchOut run_blocked_cholesky(const std::vector<double> &K_orig,
                                     const std::vector<double> &y, int N,
                                     bool use_plugin, NativeGpuBlas *native_gpu,
                                     void *ws, GemmFn gemm_fn) {
  constexpr int pw = 256;
  std::vector<double> L = K_orig;
  for (int j = 0; j < N; ++j)
    for (int i = 0; i < j; ++i)
      L[i + static_cast<size_t>(j) * N] = 0.0;

  double gemm_ms = 0.0;
  auto t0 = std::chrono::steady_clock::now();
  bool ok = true;
  for (int first = 0; first < N; first += pw) {
    int rows = N - first;
    int width = std::min(pw, rows);
    if (!factor_panel_colmajor(L.data() + first + static_cast<size_t>(first) * N, N, rows, width)) {
      ok = false; break;
    }
    int rem = rows - width;
    if (rem > 0) {
      const double *border = L.data() + (first + width) + static_cast<size_t>(first) * N;
      double *trailing = L.data() + (first + width) + static_cast<size_t>(first + width) * N;
      auto tg0 = std::chrono::steady_clock::now();
      if (use_plugin) {
        char err[512]{};
        int rc = gemm_fn(ws, 0, 1, rem, rem, width, -1.0, border, N, border, N, 1.0, trailing, N, err, sizeof(err));
        if (rc != 0) { fprintf(stderr, "plugin error: %s\n", err); ok = false; break; }
      } else {
        native_gpu->gemm_nt(rem, rem, width, -1.0, border, N, border, N, 1.0, trailing, N);
      }
      gemm_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tg0).count();
    }
  }
  double wall_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  if (!ok) return {false, wall_ms, gemm_ms, 1.0, 0.0, 0, 0};

  for (int j = 0; j < N; ++j)
    for (int i = 0; i < j; ++i)
      L[i + static_cast<size_t>(j) * N] = 0.0;

  double logdet = 0.0;
  auto alpha = solve_cholesky(L, N, y, logdet);
  double quad = 0.0;
  for (int i = 0; i < N; ++i) quad += y[i] * alpha[i];
  double nlml = 0.5 * (quad + logdet + N * std::log(2.0 * M_PI));
  double res = gp_residual(K_orig, N, alpha, y);
  return {true, wall_ms, gemm_ms, res, nlml,
          fnv1a_f64(L.data(), L.size()), fnv1a_f64(alpha.data(), alpha.size())};
}

int main(int argc, char **argv) {
#if defined(RGSM_GPRIDGE_STATIC)
  void *dl = nullptr;
  CreateFn create_fn = gpr_training_product_create_v1;
  DestroyFn destroy_fn = gpr_training_product_destroy_v1;
  GemmFn gemm_fn = gpr_training_product_gemm_v1;
  int max_m = 160;
  if (argc >= 2) max_m = std::atoi(argv[1]);
#else
  if (argc < 2) {
    fprintf(stderr, "Usage: %s /path/to/librgsafemath_gpr_training_product.so\n", argv[0]);
    return 1;
  }
  void *dl = dlopen(argv[1], RTLD_NOW | RTLD_LOCAL);
  if (!dl) { fprintf(stderr, "dlopen failed: %s\n", dlerror()); return 1; }
  auto create_fn = reinterpret_cast<CreateFn>(dlsym(dl, "gpr_training_product_create_v1"));
  auto destroy_fn = reinterpret_cast<DestroyFn>(dlsym(dl, "gpr_training_product_destroy_v1"));
  auto gemm_fn = reinterpret_cast<GemmFn>(dlsym(dl, "gpr_training_product_gemm_v1"));
  if (!create_fn || !destroy_fn || !gemm_fn) { fprintf(stderr, "missing ABI symbols\n"); return 1; }
  int max_m = 160;
#endif

  NativeGpuBlas native_gpu;
  printf("{\n  \"benchmark\": \"gpridge_sexpat_invdist_energy_force_cholesky\",\n"
         "  \"kernel\": \"SexpatCF inverse-distance 1/r_ab joint (E, F) derivative covariance\",\n"
#if defined(RGSM_WASM_CPU)
         "  \"backend\": \"webassembly-cpu\",\n"
         "  \"cuda\": false,\n"
         "  \"note\": \"The blocked Cholesky ran on the CPU. The CUDA device path was not used.\",\n"
#endif
         "  \"atoms\": 8,\n  \"obs_per_image\": 25,\n  \"runs\": [\n");
  bool first = true;
  std::vector<int> image_counts;
  if (max_m >= 80) image_counts.push_back(80);
  if (max_m >= 160) image_counts.push_back(160);
  if (image_counts.empty() && max_m > 0) image_counts.push_back(max_m);
  for (int M_images : image_counts) {
    const int A = 8;
    const int N = M_images * (1 + 3 * A);
    std::vector<double> K, y;
    double cs_bits = 0.0;
    build_sexpat_invdist_gp(M_images, A, 1.5, 0.35, 1e-8, 1e-6, K, y, cs_bits);

    if (M_images == 80) {
      run_blocked_cholesky(K, y, N, false, &native_gpu, nullptr, nullptr);
      setenv("RGSAFEMATH_MODULI", "14", 1);
      setenv("RGSAFEMATH_CS_L2", "1", 1);
      char err[256]{};
      void *w = create_fn(err, sizeof(err));
      run_blocked_cholesky(K, y, N, true, nullptr, w, gemm_fn);
      destroy_fn(w);
    }

    BenchOut nat = run_blocked_cholesky(K, y, N, false, &native_gpu, nullptr, nullptr);
    for (int s : {14, 16}) {
      char buf[16]; std::snprintf(buf, sizeof(buf), "%d", s);
      setenv("RGSAFEMATH_MODULI", buf, 1);
      setenv("RGSAFEMATH_CS_L2", "0", 1);
      char err[256]{};
      void *ws_inf = create_fn(err, sizeof(err));
      BenchOut rg_inf = run_blocked_cholesky(K, y, N, true, nullptr, ws_inf, gemm_fn);
      destroy_fn(ws_inf);

      setenv("RGSAFEMATH_CS_L2", "1", 1);
      void *ws_cs = create_fn(err, sizeof(err));
      BenchOut rg_cs = run_blocked_cholesky(K, y, N, true, nullptr, ws_cs, gemm_fn);
      destroy_fn(ws_cs);

      if (!first) printf(",\n");
      first = false;
      printf("    {\"M_images\": %d, \"N\": %d, \"s\": %d, \"cs_bits_gained\": %.2f, "
             "\"native_wall_ms\": %.2f, \"native_gemm_ms\": %.2f, "
             "\"rgsafemath_wall_ms\": %.2f, \"rgsafemath_gemm_ms\": %.2f, "
             "\"native_rel_res\": %.3e, \"linf_rel_res\": %.3e, \"rgsafemath_rel_res\": %.3e, "
             "\"cs_vs_linf_res_gain\": %.2f, \"native_vs_rg_res_gain\": %.2f, "
             "\"nlml_diff\": %.3e, \"rgsafemath_nlml\": %.12f, "
             "\"digest_L\": \"0x%016llx\", \"digest_alpha\": \"0x%016llx\"}",
             M_images, N, s, cs_bits,
             nat.wall_ms, nat.gemm_ms, rg_cs.wall_ms, rg_cs.gemm_ms,
             nat.rel_res, rg_inf.rel_res, rg_cs.rel_res,
             rg_inf.rel_res / std::max(rg_cs.rel_res, 1e-30),
             nat.rel_res / std::max(rg_cs.rel_res, 1e-30),
             std::fabs(nat.nlml - rg_cs.nlml), rg_cs.nlml,
             (unsigned long long)rg_cs.digest_L, (unsigned long long)rg_cs.digest_alpha);
    }
  }
  printf("\n  ]\n}\n");
  if (dl) dlclose(dl);
  return 0;
}
