// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>
//
// Device-resident CUDA host launchers for row-major packed lower-triangular
// Cholesky factorization, in-place contiguous-tail rank-b bordering, and
// compensated Dot2 packed triangular solves. Zero host-device transfers and
// zero synchronization.
//
// Build (shared object):
//   nvcc -O3 -std=c++17 --fmad=false --compiler-options -fPIC -shared \
//     integrations/gpu_ozaki/rgsafemath_packed_spd_gpu.cu \
//     -o librgsafemath_packed_spd_gpu.so

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>

#include "rgsafemath_packed_spd_gpu.h"
#include "../../crates/rgsafemath-core/src/cuda/packed_spd_kernels.cu"

namespace {

static constexpr int kThreads = 256;
static constexpr int64_t kPanelNb = RGS_PACKED_SPD_PANEL_NB;

static inline int grid_1d(int64_t n, int block = kThreads) {
    if (n <= 0) {
        return 1;
    }
    int64_t g = (n + block - 1) / block;
    if (g > 65535) {
        g = 65535;
    }
    return static_cast<int>(g);
}

} // namespace

extern "C" {

int rgsafemath_cuda_packed_spd_border_f64(
    double *d_l_packed,
    int *d_status,
    int64_t *d_fail_col,
    double *d_fail_val,
    int64_t old_n,
    int64_t b,
    double shift,
    void *stream_ptr) {
    if (old_n < 0 || b < 0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    cudaStream_t stream = static_cast<cudaStream_t>(stream_ptr);
    if (d_status != nullptr) {
        cudaError_t ce = cudaMemsetAsync(d_status, 0, sizeof(int), stream);
        if (ce != cudaSuccess) {
            return static_cast<int>(ce);
        }
    }
    if (b == 0) {
        return 0;
    }
    if (d_l_packed == nullptr) {
        return static_cast<int>(cudaErrorInvalidValue);
    }

    int64_t total_n = old_n + b;
    if (old_n > 0) {
        rgs_packed_spd_l21_f64<<<grid_1d(b), kThreads, 0, stream>>>(
            d_l_packed,
            d_status,
            static_cast<long long>(old_n),
            static_cast<long long>(b));
        cudaError_t ce = cudaGetLastError();
        if (ce != cudaSuccess) {
            return static_cast<int>(ce);
        }
    }

    for (int64_t col0 = old_n; col0 < total_n; col0 += kPanelNb) {
        int64_t nb = std::min(kPanelNb, total_n - col0);
        rgs_packed_spd_panel_f64<<<1, kThreads, 0, stream>>>(
            d_l_packed,
            d_status,
            reinterpret_cast<long long *>(d_fail_col),
            d_fail_val,
            static_cast<long long>(col0),
            static_cast<long long>(nb),
            shift);
        cudaError_t ce = cudaGetLastError();
        if (ce != cudaSuccess) {
            return static_cast<int>(ce);
        }

        int64_t rem = total_n - (col0 + nb);
        if (rem > 0) {
            rgs_packed_spd_trailing_f64<<<grid_1d(rem), kThreads, 0, stream>>>(
                d_l_packed,
                d_status,
                static_cast<long long>(col0),
                static_cast<long long>(nb),
                static_cast<long long>(total_n));
            ce = cudaGetLastError();
            if (ce != cudaSuccess) {
                return static_cast<int>(ce);
            }
        }
    }
    return 0;
}

int rgsafemath_cuda_packed_spd_factor_f64(
    double *d_l_packed,
    int *d_status,
    int64_t *d_fail_col,
    double *d_fail_val,
    int64_t n,
    double shift,
    void *stream_ptr) {
    return rgsafemath_cuda_packed_spd_border_f64(
        d_l_packed, d_status, d_fail_col, d_fail_val, 0, n, shift, stream_ptr);
}

int rgsafemath_cuda_packed_trsm_dot2_f64(
    int trans,
    const double *d_l_packed,
    double *d_x,
    int *d_status,
    int64_t n,
    int64_t nrhs,
    int order,
    void *stream_ptr) {
    if (n < 0 || nrhs < 0 || (trans != 0 && trans != 1) ||
        (order != RGSAFEMATH_GPU_ORDER_ROW_MAJOR && order != RGSAFEMATH_GPU_ORDER_COL_MAJOR)) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    cudaStream_t stream = static_cast<cudaStream_t>(stream_ptr);
    if (d_status != nullptr) {
        cudaError_t ce = cudaMemsetAsync(d_status, 0, sizeof(int), stream);
        if (ce != cudaSuccess) {
            return static_cast<int>(ce);
        }
    }
    if (n == 0 || nrhs == 0) {
        return 0;
    }
    if (d_l_packed == nullptr || d_x == nullptr) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    int row_major = (order == RGSAFEMATH_GPU_ORDER_ROW_MAJOR) ? 1 : 0;
    rgs_packed_trsm_dot2_f64<<<grid_1d(nrhs), kThreads, 0, stream>>>(
        trans,
        d_l_packed,
        d_x,
        d_status,
        static_cast<long long>(n),
        static_cast<long long>(nrhs),
        row_major);
    return static_cast<int>(cudaGetLastError());
}

int rgsafemath_cuda_packed_spd_solve_f64(
    const double *d_l_packed,
    double *d_x,
    int *d_status,
    int64_t n,
    int64_t nrhs,
    int order,
    void *stream_ptr) {
    if (n < 0 || nrhs < 0 ||
        (order != RGSAFEMATH_GPU_ORDER_ROW_MAJOR && order != RGSAFEMATH_GPU_ORDER_COL_MAJOR)) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    cudaStream_t stream = static_cast<cudaStream_t>(stream_ptr);
    if (d_status != nullptr) {
        cudaError_t ce = cudaMemsetAsync(d_status, 0, sizeof(int), stream);
        if (ce != cudaSuccess) {
            return static_cast<int>(ce);
        }
    }
    if (n == 0 || nrhs == 0) {
        return 0;
    }
    if (d_l_packed == nullptr || d_x == nullptr) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    int row_major = (order == RGSAFEMATH_GPU_ORDER_ROW_MAJOR) ? 1 : 0;
    rgs_packed_trsm_dot2_f64<<<grid_1d(nrhs), kThreads, 0, stream>>>(
        0,
        d_l_packed,
        d_x,
        d_status,
        static_cast<long long>(n),
        static_cast<long long>(nrhs),
        row_major);
    cudaError_t ce = cudaGetLastError();
    if (ce != cudaSuccess) {
        return static_cast<int>(ce);
    }
    rgs_packed_trsm_dot2_f64<<<grid_1d(nrhs), kThreads, 0, stream>>>(
        1,
        d_l_packed,
        d_x,
        d_status,
        static_cast<long long>(n),
        static_cast<long long>(nrhs),
        row_major);
    return static_cast<int>(cudaGetLastError());
}

} // extern "C"
