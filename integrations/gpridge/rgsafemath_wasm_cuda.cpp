/* CPU replacements for the CUDA and cuBLAS calls this benchmark makes.
 * Nothing here talks to a GPU.
 */
#include "rgsafemath_wasm_cuda.h"

#include <cstdint>
#include <cstring>
#include <stdlib.h>

cudaError_t cuda_malloc_raw(void** devPtr, size_t bytes) {
    if (!devPtr) return cudaErrorInvalidValue;
    if (bytes == 0) bytes = 1;
    void* p = malloc(bytes);
    if (!p) return cudaErrorMemoryAllocation;
    *devPtr = p;
    return cudaSuccess;
}

cudaError_t cudaFree(void* devPtr) {
    free(devPtr);
    return cudaSuccess;
}

cudaError_t cudaMemcpy2D(void* dst, size_t dpitch, const void* src, size_t spitch,
                         size_t width, size_t height, cudaMemcpyKind) {
    if ((!dst && width && height) || (!src && width && height)) return cudaErrorInvalidValue;
    auto* d = static_cast<unsigned char*>(dst);
    auto* s = static_cast<const unsigned char*>(src);
    for (size_t row = 0; row < height; ++row) {
        std::memcpy(d + row * dpitch, s + row * spitch, width);
    }
    return cudaSuccess;
}

cudaError_t cudaDeviceSynchronize(void) { return cudaSuccess; }

cudaError_t cudaGetDevice(int* device) {
    if (!device) return cudaErrorInvalidValue;
    *device = 0;
    return cudaSuccess;
}

cudaError_t cudaSetDevice(int device) {
    return device == 0 ? cudaSuccess : cudaErrorInvalidValue;
}

cublasStatus_t cublasCreate_v2(cublasHandle_t* handle) {
    if (!handle) return CUBLAS_STATUS_INVALID_VALUE;
    *handle = reinterpret_cast<cublasHandle_t>(1);
    return CUBLAS_STATUS_SUCCESS;
}

cublasStatus_t cublasDestroy_v2(cublasHandle_t) { return CUBLAS_STATUS_SUCCESS; }

static double at(const double* A, int lda, cublasOperation_t trans, int row, int col) {
    if (trans == CUBLAS_OP_N) return A[row + static_cast<size_t>(col) * lda];
    return A[col + static_cast<size_t>(row) * lda];
}

cublasStatus_t cublasDgemm_v2(cublasHandle_t, cublasOperation_t transa,
                              cublasOperation_t transb, int m, int n, int k,
                              const double* alpha, const double* A, int lda,
                              const double* B, int ldb, const double* beta,
                              double* C, int ldc) {
    if (!alpha || !beta || !A || !B || !C || m < 0 || n < 0 || k < 0) {
        return CUBLAS_STATUS_INVALID_VALUE;
    }
    if (transa == CUBLAS_OP_C || transb == CUBLAS_OP_C) return CUBLAS_STATUS_NOT_SUPPORTED;
    const double a = *alpha;
    const double b = *beta;
    for (int j = 0; j < n; ++j) {
        for (int i = 0; i < m; ++i) {
            double acc = 0.0;
            for (int p = 0; p < k; ++p) {
                acc += at(A, lda, transa, i, p) * at(B, ldb, transb, p, j);
            }
            double& slot = C[i + static_cast<size_t>(j) * ldc];
            slot = a * acc + b * slot;
        }
    }
    return CUBLAS_STATUS_SUCCESS;
}

cublasStatus_t cublasGemmStridedBatchedEx(
    cublasHandle_t, cublasOperation_t transa, cublasOperation_t transb, int m, int n,
    int k, const void* alpha, const void* A, cudaDataType_t Atype, int lda,
    long long strideA, const void* B, cudaDataType_t Btype, int ldb, long long strideB,
    const void* beta, void* C, cudaDataType_t Ctype, int ldc, long long strideC,
    int batchCount, cublasComputeType_t computeType, cublasGemmAlgo_t) {
    if (transa != CUBLAS_OP_T || transb != CUBLAS_OP_N || Atype != CUDA_R_8I ||
        Btype != CUDA_R_8I || Ctype != CUDA_R_32I || computeType != CUBLAS_COMPUTE_32I) {
        return CUBLAS_STATUS_NOT_SUPPORTED;
    }
    if (!alpha || !beta || !A || !B || !C || m < 0 || n < 0 || k < 0 || batchCount < 0) {
        return CUBLAS_STATUS_INVALID_VALUE;
    }
    const int one = *static_cast<const int*>(alpha);
    const int zero = *static_cast<const int*>(beta);
    if (one != 1 || zero != 0) return CUBLAS_STATUS_NOT_SUPPORTED;
    const auto* a = static_cast<const int8_t*>(A);
    const auto* b = static_cast<const int8_t*>(B);
    auto* c = static_cast<int32_t*>(C);
    for (int batch = 0; batch < batchCount; ++batch) {
        const int8_t* Ab = a + static_cast<long long>(batch) * strideA;
        const int8_t* Bb = b + static_cast<long long>(batch) * strideB;
        int32_t* Cb = c + static_cast<long long>(batch) * strideC;
        for (int j = 0; j < n; ++j) {
            for (int i = 0; i < m; ++i) {
                int32_t acc = 0;
                for (int p = 0; p < k; ++p) {
                    // A is K by M, column major, then transposed. B is K by N.
                    int av = Ab[p + static_cast<size_t>(i) * lda];
                    int bv = Bb[p + static_cast<size_t>(j) * ldb];
                    acc += av * bv;
                }
                Cb[i + static_cast<size_t>(j) * ldc] = acc;
            }
        }
    }
    return CUBLAS_STATUS_SUCCESS;
}
