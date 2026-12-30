/* Host stand-in for the CUDA calls in the gpridge benchmark.
 * Device memory is ordinary malloc. This is not a CUDA runtime.
 */
#ifndef RGSAFEMATH_WASM_CUDA_H
#define RGSAFEMATH_WASM_CUDA_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef enum cudaError {
    cudaSuccess = 0,
    cudaErrorInvalidValue = 1,
    cudaErrorMemoryAllocation = 2
} cudaError_t;

typedef enum cudaMemcpyKind {
    cudaMemcpyHostToHost = 0,
    cudaMemcpyHostToDevice = 1,
    cudaMemcpyDeviceToHost = 2,
    cudaMemcpyDeviceToDevice = 3
} cudaMemcpyKind;

typedef enum cudaDataType {
    CUDA_R_8I = 0,
    CUDA_R_32I = 1,
    CUDA_R_64F = 2
} cudaDataType_t;

typedef enum cublasStatus {
    CUBLAS_STATUS_SUCCESS = 0,
    CUBLAS_STATUS_NOT_SUPPORTED = 1,
    CUBLAS_STATUS_INVALID_VALUE = 2
} cublasStatus_t;

typedef enum cublasOperation {
    CUBLAS_OP_N = 0,
    CUBLAS_OP_T = 1,
    CUBLAS_OP_C = 2
} cublasOperation_t;

typedef enum cublasComputeType {
    CUBLAS_COMPUTE_32I = 0,
    CUBLAS_COMPUTE_64F = 1
} cublasComputeType_t;

typedef enum cublasGemmAlgo {
    CUBLAS_GEMM_DEFAULT = 0,
    CUBLAS_GEMM_DEFAULT_TENSOR_OP = 1
} cublasGemmAlgo_t;

typedef struct CublasContext* cublasHandle_t;

cudaError_t cuda_malloc_raw(void** devPtr, size_t bytes);
#define cudaMalloc(ptr, bytes) cuda_malloc_raw(reinterpret_cast<void**>(ptr), (bytes))
cudaError_t cudaFree(void* devPtr);
cudaError_t cudaMemcpy2D(void* dst, size_t dpitch, const void* src, size_t spitch,
                         size_t width, size_t height, cudaMemcpyKind kind);
cudaError_t cudaDeviceSynchronize(void);
cudaError_t cudaGetDevice(int* device);
cudaError_t cudaSetDevice(int device);

cublasStatus_t cublasCreate_v2(cublasHandle_t* handle);
cublasStatus_t cublasDestroy_v2(cublasHandle_t handle);
cublasStatus_t cublasDgemm_v2(cublasHandle_t handle, cublasOperation_t transa,
                              cublasOperation_t transb, int m, int n, int k,
                              const double* alpha, const double* A, int lda,
                              const double* B, int ldb, const double* beta,
                              double* C, int ldc);
cublasStatus_t cublasGemmStridedBatchedEx(
    cublasHandle_t handle, cublasOperation_t transa, cublasOperation_t transb,
    int m, int n, int k, const void* alpha, const void* A, cudaDataType_t Atype,
    int lda, long long strideA, const void* B, cudaDataType_t Btype, int ldb,
    long long strideB, const void* beta, void* C, cudaDataType_t Ctype, int ldc,
    long long strideC, int batchCount, cublasComputeType_t computeType,
    cublasGemmAlgo_t algo);

#define cublasCreate cublasCreate_v2
#define cublasDestroy cublasDestroy_v2
#define cublasDgemm cublasDgemm_v2

#ifdef __cplusplus
}
#endif

#ifdef __cplusplus
struct dim3 {
    unsigned x;
    unsigned y;
    unsigned z;
};

inline dim3 blockIdx{1, 1, 1};
inline dim3 threadIdx{0, 0, 0};
inline dim3 blockDim{1, 1, 1};

template <class Kernel, class... Args>
void rgs_launch_linear(size_t n, Kernel kernel, Args... args) {
    blockDim = {1u, 1u, 1u};
    threadIdx = {0u, 0u, 0u};
    for (size_t i = 0; i < n; ++i) {
        blockIdx = {static_cast<unsigned>(i), 0u, 0u};
        kernel(args...);
    }
}

#define RGSM_LAUNCH(kernel, n, ...) rgs_launch_linear((n), kernel, __VA_ARGS__)
#define __global__
#define __host__
#define __device__
#define __forceinline__ inline
#endif

#endif
