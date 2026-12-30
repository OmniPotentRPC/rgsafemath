// SPDX-License-Identifier: MIT
// Inverse-distance covariance benchmark for the GPRidge training interface.
//
// Builds an energy and gradient covariance on inverse interatomic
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
// Compare relative residuals and digests of the factors and weights.
// A digest covers one run and cannot certify numerical accuracy.

#include <dlfcn.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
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

#include "rgsafemath_covariance.hpp"

using rgsm::covariance::BenchOut;
using rgsm::covariance::build_sexpat_invdist_gp;
using rgsm::covariance::fnv1a_f64;
using rgsm::covariance::synthetic_positions;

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
    if (dA) hipFree(dA);
    if (dB) hipFree(dB);
    if (dC) hipFree(dC);
    hipblasDestroy(h);
#else
    if (dA) cudaFree(dA);
    if (dB) cudaFree(dB);
    if (dC) cudaFree(dC);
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

static BenchOut run_blocked_cholesky(const std::vector<double> &K_orig,
                                     const std::vector<double> &y, int N,
                                     bool use_plugin, NativeGpuBlas *native_gpu,
                                     void *ws, GemmFn gemm_fn,
                                     std::vector<double> *weights = nullptr) {
  auto update = [&](int rem, int width, const double *border, double *trailing, int ld) {
    if (!use_plugin) {
      native_gpu->gemm_nt(rem, rem, width, -1.0, border, ld, border, ld, 1.0, trailing, ld);
      return true;
    }
    char err[512]{};
    int rc = gemm_fn(ws, 0, 1, rem, rem, width, -1.0, border, ld, border, ld,
                     1.0, trailing, ld, err, sizeof(err));
    if (rc != 0) fprintf(stderr, "plugin error: %s\n", err);
    return rc == 0;
  };
  return rgsm::covariance::factor_and_solve(K_orig, y, N, update, weights);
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
