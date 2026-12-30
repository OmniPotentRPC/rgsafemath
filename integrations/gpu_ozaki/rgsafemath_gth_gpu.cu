// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>
//
// Device-resident CUDA host launchers for subtraction-free GTH (I - L)(S - U),
// symmetric conductance (I - L) D (I - L)^T, cuBLAS FP64 Tensor Core (DMMA)
// Schur updates, compensated Dot2 batched triangular solves, and CSR Dot2
// residuals. Zero host-device transfers and zero synchronization.
//
// Build (shared object):
//   nvcc -O3 -std=c++17 --fmad=false --compiler-options -fPIC -shared \
//     integrations/gpu_ozaki/rgsafemath_gth_gpu.cu -o librgsafemath_gth_gpu.so -lcublas

#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>

#include "rgsafemath_gth_gpu.h"
#include "../../crates/rgsafemath-core/src/cuda/gth_kernels.cu"

namespace {

static constexpr int kThreads = 256;
static constexpr int64_t kPanelNb = RGS_GTH_PANEL_MAX_NB;
static constexpr int64_t kSymSyrkTile = 256;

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

// Lower-triangle tiled `C_lo += A * B^T` (column-major `n x n`, `A` and `B`
// are `n x k`, `ldc >= n`). Calls `cublasDgemm` only on blocks `bi >= bj`,
// engaging FP64 Tensor Cores (DMMA) while doing ~half the FLOPs of full GEMM.
static int launch_lower_tiled_gemm_nt(
    cublasHandle_t handle,
    int64_t n,
    int64_t k,
    const double *d_a,
    int64_t lda,
    const double *d_b,
    int64_t ldb,
    double *d_c,
    int64_t ldc,
    double beta) {
    const double one = 1.0;
    for (int64_t bj = 0; bj < n; bj += kSymSyrkTile) {
        int64_t tn = std::min(kSymSyrkTile, n - bj);
        for (int64_t bi = bj; bi < n; bi += kSymSyrkTile) {
            int64_t tm = std::min(kSymSyrkTile, n - bi);
            cublasStatus_t st = cublasDgemm(
                handle,
                CUBLAS_OP_N,
                CUBLAS_OP_T,
                static_cast<int>(tm),
                static_cast<int>(tn),
                static_cast<int>(k),
                &one,
                d_a + bi,
                static_cast<int>(lda),
                d_b + bj,
                static_cast<int>(ldb),
                &beta,
                d_c + bj * ldc + bi,
                static_cast<int>(ldc));
            if (st != CUBLAS_STATUS_SUCCESS) {
                return static_cast<int>(st) + 10000;
            }
        }
    }
    return 0;
}

} // namespace

extern "C" {

size_t rgsafemath_cuda_gth_front_scratch_doubles(int64_t p, int64_t c, int symmetric) {
    if (p <= 0) {
        return 0;
    }
    // `d_out[p]` + `d_past[kPanelNb]` + optional `d_w_panel[(p + c) * kPanelNb]`
    size_t base = static_cast<size_t>(p) + static_cast<size_t>(kPanelNb);
    if (symmetric != 0) {
        base += static_cast<size_t>(p + c) * static_cast<size_t>(kPanelNb);
    }
    return base;
}

int rgsafemath_cuda_gth_elim_batched_f64(
    double *d_low,
    double *d_up,
    double *d_pivot,
    double *d_next,
    double *d_out_scratch,
    int *d_status,
    int64_t p,
    int64_t c,
    int64_t cols,
    int64_t out_cols,
    int64_t batch,
    int coalesced_soa,
    double min_pivot,
    void *stream_ptr) {
    if (batch <= 0 || p < 0 || c < 0 || cols < 0 || out_cols < 0 || out_cols > cols) {
        return (batch == 0) ? 0 : static_cast<int>(cudaErrorInvalidValue);
    }
    cudaStream_t stream = static_cast<cudaStream_t>(stream_ptr);
    int64_t m = p + c;
    int64_t es = (coalesced_soa != 0) ? batch : 1;
    int64_t low_bs = (coalesced_soa != 0) ? 1 : (m * p);
    int64_t up_bs = (coalesced_soa != 0) ? 1 : (p * cols);
    int64_t piv_bs = (coalesced_soa != 0) ? 1 : p;
    int64_t next_bs = (coalesced_soa != 0) ? 1 : (c * cols);
    int64_t out_bs = (coalesced_soa != 0) ? 1 : p;

    rgs_gth_elim_batched_f64<<<grid_1d(batch), kThreads, 0, stream>>>(
        d_low,
        d_up,
        d_pivot,
        d_next,
        d_out_scratch,
        d_status,
        p,
        c,
        cols,
        out_cols,
        batch,
        es,
        low_bs,
        es,
        up_bs,
        es,
        piv_bs,
        es,
        next_bs,
        es,
        out_bs,
        min_pivot);
    return static_cast<int>(cudaGetLastError());
}

int rgsafemath_cuda_gth_sym_elim_batched_f64(
    double *d_low,
    double *d_up,
    double *d_pivot,
    double *d_next_low,
    double *d_next_up,
    double *d_out_scratch,
    double *d_w_scratch,
    int *d_status,
    int64_t p,
    int64_t c,
    int64_t cols,
    int64_t out_cols,
    int64_t batch,
    int coalesced_soa,
    double min_pivot,
    void *stream_ptr) {
    if (batch <= 0 || p < 0 || c < 0 || cols < 0 || out_cols < 0 || out_cols > cols) {
        return (batch == 0) ? 0 : static_cast<int>(cudaErrorInvalidValue);
    }
    cudaStream_t stream = static_cast<cudaStream_t>(stream_ptr);
    int64_t m = p + c;
    int64_t es = (coalesced_soa != 0) ? batch : 1;
    int64_t low_bs = (coalesced_soa != 0) ? 1 : (m * p);
    int64_t up_bs = (coalesced_soa != 0) ? 1 : (p * cols);
    int64_t piv_bs = (coalesced_soa != 0) ? 1 : p;
    int64_t nlow_bs = (coalesced_soa != 0) ? 1 : (c * c);
    int64_t nup_bs = (coalesced_soa != 0) ? 1 : (c * cols);
    int64_t out_bs = (coalesced_soa != 0) ? 1 : p;

    rgs_gth_sym_elim_batched_f64<<<grid_1d(batch), kThreads, 0, stream>>>(
        d_low,
        d_up,
        d_pivot,
        d_next_low,
        d_next_up,
        d_out_scratch,
        d_w_scratch,
        d_status,
        p,
        c,
        cols,
        out_cols,
        batch,
        es,
        low_bs,
        es,
        up_bs,
        es,
        piv_bs,
        es,
        nlow_bs,
        es,
        nup_bs,
        es,
        out_bs,
        es,
        out_bs,
        min_pivot);
    return static_cast<int>(cudaGetLastError());
}

int rgsafemath_cuda_trsm_dot2_batched_f64(
    int uplo,
    int diag_unit,
    int trans,
    int sub_free,
    const double *d_a,
    const double *d_diag_piv,
    double *d_b,
    int *d_status,
    int64_t p,
    int64_t ld,
    int64_t nrhs,
    int64_t ldb,
    int64_t batch,
    int coalesced_soa,
    void *stream_ptr) {
    if (batch <= 0 || nrhs <= 0 || p <= 0) {
        return 0;
    }
    if (ld < p || ldb < p) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    cudaStream_t stream = static_cast<cudaStream_t>(stream_ptr);
    int64_t es = (coalesced_soa != 0) ? batch : 1;
    int64_t a_bs = (coalesced_soa != 0) ? 1 : (ld * p);
    int64_t piv_bs = (coalesced_soa != 0) ? 1 : p;
    int64_t b_bs = (coalesced_soa != 0) ? 1 : (ldb * nrhs);
    int64_t total = batch * nrhs;

    rgs_trsm_dot2_batched_f64<<<grid_1d(total), kThreads, 0, stream>>>(
        uplo,
        diag_unit,
        trans,
        sub_free,
        d_a,
        d_diag_piv,
        d_b,
        d_status,
        p,
        ld,
        nrhs,
        ldb,
        batch,
        es,
        a_bs,
        es,
        piv_bs,
        es,
        b_bs);
    return static_cast<int>(cudaGetLastError());
}

int rgsafemath_cuda_gth_solve_batched_f64(
    const double *d_low,
    const double *d_pivot,
    double *d_b,
    int *d_status,
    int64_t p,
    int64_t ld,
    int64_t nrhs,
    int64_t ldb,
    int64_t batch,
    int trans,
    int coalesced_soa,
    void *stream_ptr) {
    if (batch <= 0 || nrhs <= 0 || p <= 0) {
        return 0;
    }
    cudaStream_t stream = static_cast<cudaStream_t>(stream_ptr);
    if (d_status != nullptr) {
        cudaError_t ce =
            cudaMemsetAsync(d_status, 0, static_cast<size_t>(batch) * sizeof(int), stream);
        if (ce != cudaSuccess) {
            return static_cast<int>(ce);
        }
    }
    if (trans == 0) {
        int rc = rgsafemath_cuda_trsm_dot2_batched_f64(
            0, 1, 0, 1, d_low, nullptr, d_b, d_status, p, ld, nrhs, ldb, batch, coalesced_soa, stream_ptr);
        if (rc != 0) {
            return rc;
        }
        return rgsafemath_cuda_trsm_dot2_batched_f64(
            1, 0, 0, 1, d_low, d_pivot, d_b, d_status, p, ld, nrhs, ldb, batch, coalesced_soa, stream_ptr);
    } else {
        int rc = rgsafemath_cuda_trsm_dot2_batched_f64(
            1, 0, 1, 1, d_low, d_pivot, d_b, d_status, p, ld, nrhs, ldb, batch, coalesced_soa, stream_ptr);
        if (rc != 0) {
            return rc;
        }
        return rgsafemath_cuda_trsm_dot2_batched_f64(
            0, 1, 1, 1, d_low, nullptr, d_b, d_status, p, ld, nrhs, ldb, batch, coalesced_soa, stream_ptr);
    }
}

int rgsafemath_cuda_gth_sym_solve_batched_f64(
    const double *d_low,
    const double *d_pivot,
    double *d_b,
    int *d_status,
    int64_t p,
    int64_t ld,
    int64_t nrhs,
    int64_t ldb,
    int64_t batch,
    int coalesced_soa,
    void *stream_ptr) {
    if (batch <= 0 || nrhs <= 0 || p <= 0) {
        return 0;
    }
    cudaStream_t stream = static_cast<cudaStream_t>(stream_ptr);
    if (d_status != nullptr) {
        cudaError_t ce =
            cudaMemsetAsync(d_status, 0, static_cast<size_t>(batch) * sizeof(int), stream);
        if (ce != cudaSuccess) {
            return static_cast<int>(ce);
        }
    }
    int rc = rgsafemath_cuda_trsm_dot2_batched_f64(
        0, 1, 0, 1, d_low, nullptr, d_b, d_status, p, ld, nrhs, ldb, batch, coalesced_soa, stream_ptr);
    if (rc != 0) {
        return rc;
    }

    int64_t es = (coalesced_soa != 0) ? batch : 1;
    int64_t piv_bs = (coalesced_soa != 0) ? 1 : p;
    int64_t b_bs = (coalesced_soa != 0) ? 1 : (ldb * nrhs);
    int64_t total = batch * nrhs * p;
    rgs_scale_inv_piv_batched_f64<<<grid_1d(total), kThreads, 0, stream>>>(
        d_pivot, d_b, d_status, p, nrhs, ldb, batch, es, piv_bs, es, b_bs);
    cudaError_t ce = cudaGetLastError();
    if (ce != cudaSuccess) {
        return static_cast<int>(ce);
    }

    return rgsafemath_cuda_trsm_dot2_batched_f64(
        0, 1, 1, 1, d_low, nullptr, d_b, d_status, p, ld, nrhs, ldb, batch, coalesced_soa, stream_ptr);
}

int rgsafemath_cuda_gth_elim_front_cublas_f64(
    void *cublas_handle_ptr,
    double *d_low,
    double *d_up,
    double *d_pivot,
    double *d_next,
    double *d_scratch,
    int *d_status,
    int64_t p,
    int64_t c,
    int64_t cols,
    int64_t out_cols,
    double min_pivot,
    void *stream_ptr) {
    if (p == 0) {
        return 0;
    }
    if (cublas_handle_ptr == nullptr || p < 0 || c < 0 || cols < 0 || out_cols < 0 || out_cols > cols) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    cudaStream_t stream = static_cast<cudaStream_t>(stream_ptr);
    cublasHandle_t handle = static_cast<cublasHandle_t>(cublas_handle_ptr);
    cublasStatus_t cst = cublasSetStream(handle, stream);
    if (cst != CUBLAS_STATUS_SUCCESS) {
        return static_cast<int>(cst) + 10000;
    }
    cst = cublasSetMathMode(handle, CUBLAS_DEFAULT_MATH);
    if (cst != CUBLAS_STATUS_SUCCESS) {
        return static_cast<int>(cst) + 10000;
    }

    int64_t m = p + c;
    double *d_out = d_scratch;
    double *d_past = d_scratch + p;
    const double one = 1.0;
    const double zero = 0.0;

    cudaError_t ce = cudaMemsetAsync(d_status, 0, sizeof(int), stream);
    if (ce != cudaSuccess) {
        return static_cast<int>(ce);
    }
    int64_t val_n = std::max(m * p, std::max(p * cols, p));
    rgs_gth_validate_and_colsum_nonsym_f64<<<grid_1d(val_n), kThreads, 0, stream>>>(
        d_low, d_up, d_out, d_status, p, m, cols, out_cols);
    ce = cudaGetLastError();
    if (ce != cudaSuccess) {
        return static_cast<int>(ce);
    }

    for (int64_t k0 = 0; k0 < p; k0 += kPanelNb) {
        int64_t nb = std::min(kPanelNb, p - k0);
        int64_t k1 = k0 + nb;
        int64_t p2 = p - k1;
        int64_t rem_rows = m - k1;

        rgs_gth_panel_past_nonsym_f64<<<1, static_cast<int>(std::max<int64_t>(32, nb)), 0, stream>>>(
            d_low, d_out, d_past, d_status, p, m, k0, nb);
        rgs_gth_panel_factor_nonsym_f64<<<1, kThreads, 0, stream>>>(
            d_low, d_past, d_pivot, d_status, m, k0, nb, min_pivot);
        ce = cudaGetLastError();
        if (ce != cudaSuccess) {
            return static_cast<int>(ce);
        }

        if (p2 > 0) {
            // U_{12} <- (I - L_{11})^{-1} U_{12}
            rgs_gth_apply_inv_l_panel_f64<<<grid_1d(p2), kThreads, 0, stream>>>(
                d_low, d_low + k1 * m + k0, d_status, m, k0, nb, p2, m);
            // d_out[k0..k1] <- (I - L_{11})^{-1} d_out[k0..k1]
            rgs_gth_apply_inv_l_panel_f64<<<1, 32, 0, stream>>>(
                d_low, d_out + k0, d_status, m, k0, nb, 1, p);
            ce = cudaGetLastError();
            if (ce != cudaSuccess) {
                return static_cast<int>(ce);
            }

            // Trailing Schur update via cuBLAS FP64 Tensor Cores (DMMA):
            // low[k1..m, k1..p] += L_{tail, 1} * U_{12}
            cst = cublasDgemm(
                handle,
                CUBLAS_OP_N,
                CUBLAS_OP_N,
                static_cast<int>(rem_rows),
                static_cast<int>(p2),
                static_cast<int>(nb),
                &one,
                d_low + k0 * m + k1,
                static_cast<int>(m),
                d_low + k1 * m + k0,
                static_cast<int>(m),
                &one,
                d_low + k1 * m + k1,
                static_cast<int>(m));
            if (cst != CUBLAS_STATUS_SUCCESS) {
                return static_cast<int>(cst) + 10000;
            }

            // d_out[k1..p] += L_{21} * d_out[k0..k1]
            cst = cublasDgemv(
                handle,
                CUBLAS_OP_N,
                static_cast<int>(p2),
                static_cast<int>(nb),
                &one,
                d_low + k0 * m + k1,
                static_cast<int>(m),
                d_out + k0,
                1,
                &one,
                d_out + k1,
                1);
            if (cst != CUBLAS_STATUS_SUCCESS) {
                return static_cast<int>(cst) + 10000;
            }
        }
    }

    if (cols > 0) {
        // Blocked `up <- (I - L_11)^{-1} up` using diagonal panels + cuBLAS DMMA.
        for (int64_t k0 = 0; k0 < p; k0 += kPanelNb) {
            int64_t nb = std::min(kPanelNb, p - k0);
            int64_t k1 = k0 + nb;
            int64_t p2 = p - k1;
            rgs_gth_apply_inv_l_panel_f64<<<grid_1d(cols), kThreads, 0, stream>>>(
                d_low, d_up + k0, d_status, m, k0, nb, cols, p);
            ce = cudaGetLastError();
            if (ce != cudaSuccess) {
                return static_cast<int>(ce);
            }
            if (p2 > 0) {
                cst = cublasDgemm(
                    handle,
                    CUBLAS_OP_N,
                    CUBLAS_OP_N,
                    static_cast<int>(p2),
                    static_cast<int>(cols),
                    static_cast<int>(nb),
                    &one,
                    d_low + k0 * m + k1,
                    static_cast<int>(m),
                    d_up + k0,
                    static_cast<int>(p),
                    &one,
                    d_up + k1,
                    static_cast<int>(p));
                if (cst != CUBLAS_STATUS_SUCCESS) {
                    return static_cast<int>(cst) + 10000;
                }
            }
        }
        if (c > 0) {
            // `next = L_21 * up` via FP64 Tensor Cores (DMMA).
            cst = cublasDgemm(
                handle,
                CUBLAS_OP_N,
                CUBLAS_OP_N,
                static_cast<int>(c),
                static_cast<int>(cols),
                static_cast<int>(p),
                &one,
                d_low + p,
                static_cast<int>(m),
                d_up,
                static_cast<int>(p),
                &zero,
                d_next,
                static_cast<int>(c));
            if (cst != CUBLAS_STATUS_SUCCESS) {
                return static_cast<int>(cst) + 10000;
            }
        }
    }
    return 0;
}

int rgsafemath_cuda_gth_sym_elim_front_cublas_f64(
    void *cublas_handle_ptr,
    double *d_low,
    double *d_up,
    double *d_pivot,
    double *d_next_low,
    double *d_next_up,
    double *d_scratch,
    int *d_status,
    int64_t p,
    int64_t c,
    int64_t cols,
    int64_t out_cols,
    double min_pivot,
    void *stream_ptr) {
    if (p == 0) {
        return 0;
    }
    if (cublas_handle_ptr == nullptr || p < 0 || c < 0 || cols < 0 || out_cols < 0 || out_cols > cols) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    cudaStream_t stream = static_cast<cudaStream_t>(stream_ptr);
    cublasHandle_t handle = static_cast<cublasHandle_t>(cublas_handle_ptr);
    cublasStatus_t cst = cublasSetStream(handle, stream);
    if (cst != CUBLAS_STATUS_SUCCESS) {
        return static_cast<int>(cst) + 10000;
    }
    cst = cublasSetMathMode(handle, CUBLAS_DEFAULT_MATH);
    if (cst != CUBLAS_STATUS_SUCCESS) {
        return static_cast<int>(cst) + 10000;
    }

    int64_t m = p + c;
    double *d_out = d_scratch;
    double *d_past = d_scratch + p;
    double *d_w_panel = d_past + kPanelNb;
    const double one = 1.0;
    const double zero = 0.0;

    cudaError_t ce = cudaMemsetAsync(d_status, 0, sizeof(int), stream);
    if (ce != cudaSuccess) {
        return static_cast<int>(ce);
    }
    int64_t val_n = std::max(m * p, std::max(p * cols, p));
    rgs_gth_validate_and_colsum_sym_f64<<<grid_1d(val_n), kThreads, 0, stream>>>(
        d_low, d_up, d_out, d_status, p, m, cols, out_cols);
    ce = cudaGetLastError();
    if (ce != cudaSuccess) {
        return static_cast<int>(ce);
    }

    int first_border_panel = 1;
    for (int64_t k0 = 0; k0 < p; k0 += kPanelNb) {
        int64_t nb = std::min(kPanelNb, p - k0);
        int64_t k1 = k0 + nb;
        int64_t p2 = p - k1;
        int64_t rem_rows = m - k1;

        rgs_gth_panel_past_sym_f64<<<1, static_cast<int>(std::max<int64_t>(32, nb)), 0, stream>>>(
            d_low, d_out, d_past, d_status, p, m, k0, nb);
        rgs_gth_panel_factor_sym_f64<<<1, kThreads, 0, stream>>>(
            d_low, d_past, d_pivot, d_status, m, k0, nb, min_pivot);
        ce = cudaGetLastError();
        if (ce != cudaSuccess) {
            return static_cast<int>(ce);
        }

        if (rem_rows > 0) {
            // Save unscaled `W_{tail, 1}` into `d_w_panel` (`rem_rows x nb`)
            // and scale `low[k1..m, k0..k1]` in-place to `L_{tail, 1}`.
            rgs_gth_sym_scale_panel_f64<<<grid_1d(rem_rows * nb), kThreads, 0, stream>>>(
                d_low, d_pivot, d_w_panel, d_status, m, k0, nb);
            ce = cudaGetLastError();
            if (ce != cudaSuccess) {
                return static_cast<int>(ce);
            }

            if (p2 > 0) {
                // Lower-triangle tiled pivot-pivot Schur update:
                // low[k1..p, k1..p] += L_{21} * W_{21}^T
                int rc = launch_lower_tiled_gemm_nt(
                    handle,
                    p2,
                    nb,
                    d_low + k0 * m + k1,
                    m,
                    d_w_panel,
                    rem_rows,
                    d_low + k1 * m + k1,
                    m,
                    1.0);
                if (rc != 0) {
                    return rc;
                }

                // Rectangular border-pivot Schur update:
                // low[p..m, k1..p] += L_{31} * W_{21}^T
                if (c > 0) {
                    cst = cublasDgemm(
                        handle,
                        CUBLAS_OP_N,
                        CUBLAS_OP_T,
                        static_cast<int>(c),
                        static_cast<int>(p2),
                        static_cast<int>(nb),
                        &one,
                        d_low + k0 * m + p,
                        static_cast<int>(m),
                        d_w_panel,
                        static_cast<int>(rem_rows),
                        &one,
                        d_low + k1 * m + p,
                        static_cast<int>(m));
                    if (cst != CUBLAS_STATUS_SUCCESS) {
                        return static_cast<int>(cst) + 10000;
                    }
                }

                // Update `d_out[k0..k1]` and `d_out[k1..p] += L_{21} * d_out[k0..k1]`.
                rgs_gth_apply_inv_l_panel_f64<<<1, 32, 0, stream>>>(
                    d_low, d_out + k0, d_status, m, k0, nb, 1, p);
                ce = cudaGetLastError();
                if (ce != cudaSuccess) {
                    return static_cast<int>(ce);
                }
                cst = cublasDgemv(
                    handle,
                    CUBLAS_OP_N,
                    static_cast<int>(p2),
                    static_cast<int>(nb),
                    &one,
                    d_low + k0 * m + k1,
                    static_cast<int>(m),
                    d_out + k0,
                    1,
                    &one,
                    d_out + k1,
                    1);
                if (cst != CUBLAS_STATUS_SUCCESS) {
                    return static_cast<int>(cst) + 10000;
                }
            }

            if (c > 0) {
                // Border-border symmetric lower-triangle Schur update:
                // next_low (+)= L_{31} * W_{31}^T
                int rc = launch_lower_tiled_gemm_nt(
                    handle,
                    c,
                    nb,
                    d_low + k0 * m + p,
                    m,
                    d_w_panel + p2,
                    rem_rows,
                    d_next_low,
                    c,
                    first_border_panel ? 0.0 : 1.0);
                if (rc != 0) {
                    return rc;
                }
                first_border_panel = 0;
            }
        }
    }

    if (c > 0) {
        rgs_gth_zero_upper_f64<<<grid_1d(c * c), kThreads, 0, stream>>>(d_next_low, c);
        ce = cudaGetLastError();
        if (ce != cudaSuccess) {
            return static_cast<int>(ce);
        }
    }

    if (cols > 0) {
        for (int64_t k0 = 0; k0 < p; k0 += kPanelNb) {
            int64_t nb = std::min(kPanelNb, p - k0);
            int64_t k1 = k0 + nb;
            int64_t p2 = p - k1;
            rgs_gth_apply_inv_l_panel_f64<<<grid_1d(cols), kThreads, 0, stream>>>(
                d_low, d_up + k0, d_status, m, k0, nb, cols, p);
            ce = cudaGetLastError();
            if (ce != cudaSuccess) {
                return static_cast<int>(ce);
            }
            if (p2 > 0) {
                cst = cublasDgemm(
                    handle,
                    CUBLAS_OP_N,
                    CUBLAS_OP_N,
                    static_cast<int>(p2),
                    static_cast<int>(cols),
                    static_cast<int>(nb),
                    &one,
                    d_low + k0 * m + k1,
                    static_cast<int>(m),
                    d_up + k0,
                    static_cast<int>(p),
                    &one,
                    d_up + k1,
                    static_cast<int>(p));
                if (cst != CUBLAS_STATUS_SUCCESS) {
                    return static_cast<int>(cst) + 10000;
                }
            }
        }
        if (c > 0) {
            cst = cublasDgemm(
                handle,
                CUBLAS_OP_N,
                CUBLAS_OP_N,
                static_cast<int>(c),
                static_cast<int>(cols),
                static_cast<int>(p),
                &one,
                d_low + p,
                static_cast<int>(m),
                d_up,
                static_cast<int>(p),
                &zero,
                d_next_up,
                static_cast<int>(c));
            if (cst != CUBLAS_STATUS_SUCCESS) {
                return static_cast<int>(cst) + 10000;
            }
        }
    }
    return 0;
}

int rgsafemath_cuda_csr_dot2_residual_f64(
    const uint64_t *d_row_ptr,
    const uint64_t *d_row_col,
    const double *d_row_val,
    const double *d_x,
    const double *d_b,
    double *d_r,
    uint64_t n,
    uint64_t k,
    void *stream_ptr) {
    if (n == 0 || k == 0) {
        return 0;
    }
    cudaStream_t stream = static_cast<cudaStream_t>(stream_ptr);
    int64_t total = static_cast<int64_t>(n * k);
    rgs_csr_dot2_residual_f64<<<grid_1d(total), kThreads, 0, stream>>>(
        reinterpret_cast<const unsigned long long *>(d_row_ptr),
        reinterpret_cast<const unsigned long long *>(d_row_col),
        d_row_val,
        d_x,
        d_b,
        d_r,
        static_cast<unsigned long long>(n),
        static_cast<unsigned long long>(k));
    return static_cast<int>(cudaGetLastError());
}

int rgsafemath_cuda_csr_abs_times_f64(
    const uint64_t *d_row_ptr,
    const uint64_t *d_row_col,
    const double *d_row_val,
    const double *d_x,
    double *d_out,
    uint64_t n,
    uint64_t m,
    void *stream_ptr) {
    if (n == 0 || m == 0) {
        return 0;
    }
    cudaStream_t stream = static_cast<cudaStream_t>(stream_ptr);
    int64_t total = static_cast<int64_t>(n * m);
    rgs_csr_abs_times_f64<<<grid_1d(total), kThreads, 0, stream>>>(
        reinterpret_cast<const unsigned long long *>(d_row_ptr),
        reinterpret_cast<const unsigned long long *>(d_row_col),
        d_row_val,
        d_x,
        d_out,
        static_cast<unsigned long long>(n),
        static_cast<unsigned long long>(m));
    return static_cast<int>(cudaGetLastError());
}

} // extern "C"
