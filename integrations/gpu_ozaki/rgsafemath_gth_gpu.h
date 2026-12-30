/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>
 *
 * Device-resident CUDA API for subtraction-free GTH (I - L)(S - U) and
 * symmetric conductance (I - L) D (I - L)^T frontal elimination, compensated
 * Dot2 batched triangular solves, cuBLAS FP64 Tensor Core (DMMA) Schur
 * updates, and host-bit-identical CSR Dot2 residuals.
 *
 * All launches stay asynchronously on the caller stream with zero host-device
 * transfers and zero `cudaDeviceSynchronize()`.
 */
#ifndef RGSAFEMATH_GTH_GPU_H
#define RGSAFEMATH_GTH_GPU_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Status values written into device-resident status slots (`d_status`). */
#define RGSAFEMATH_GPU_GTH_OK 0
#define RGSAFEMATH_GPU_GTH_NONFINITE 1
#define RGSAFEMATH_GPU_GTH_NEGATIVE 2
#define RGSAFEMATH_GPU_GTH_PIVOT_SMALL 3
#define RGSAFEMATH_GPU_GTH_PIVOT_OVERFLOW 4

/* Batched small/medium nonsymmetric GTH elimination across `batch` fronts.
 * `d_out_scratch` has `batch * p` doubles; `d_status` has `batch` ints.
 * Set `coalesced_soa != 0` for AoS/SoA lane-interleaved layout (`elem_stride = batch,
 * batch_stride = 1`), or `0` for contiguous per-front layout. */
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
    void *stream_ptr);

/* Batched small/medium symmetric conductance LDL^T elimination across `batch` fronts.
 * `d_out_scratch` and `d_w_scratch` each hold `batch * p` doubles; `d_status` holds `batch` ints. */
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
    void *stream_ptr);

/* Batched compensated Dot2 triangular solve on `batch` fronts x `nrhs` columns.
 * `uplo`: 0=Lower, 1=Upper; `diag_unit`: 0=NonUnit, 1=Unit;
 * `trans`: 0=NoTrans, 1=Trans; `sub_free`: 0=Standard, 1=SubtractionFree. */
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
    void *stream_ptr);

/* Batched nonsymmetric GTH solve M X = B (`trans=0`) or M^T X = B (`trans=1`). */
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
    void *stream_ptr);

/* Batched symmetric conductance GTH solve (I - L) D (I - L)^T X = B. */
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
    void *stream_ptr);

/* Required scratch double count for `rgsafemath_cuda_gth_elim_front_cublas_f64`. */
size_t rgsafemath_cuda_gth_front_scratch_doubles(int64_t p, int64_t c, int symmetric);

/* Large single-front nonsymmetric GTH elimination using cuBLAS FP64 Tensor Core
 * (DMMA) Schur updates on `cublas_handle` (bound to `stream_ptr`).
 * Zero host transfers and zero synchronization. `d_status` points to 1 device int. */
int rgsafemath_cuda_gth_elim_front_cublas_f64(
    void *cublas_handle,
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
    void *stream_ptr);

/* Large single-front symmetric conductance LDL^T elimination using lower-triangle
 * tiled cuBLAS FP64 Tensor Core (DMMA) Schur updates. */
int rgsafemath_cuda_gth_sym_elim_front_cublas_f64(
    void *cublas_handle,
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
    void *stream_ptr);

/* Host-bit-identical CSR Dot2 residual r = b - A x (row-major n x k). */
int rgsafemath_cuda_csr_dot2_residual_f64(
    const uint64_t *d_row_ptr,
    const uint64_t *d_row_col,
    const double *d_row_val,
    const double *d_x,
    const double *d_b,
    double *d_r,
    uint64_t n,
    uint64_t k,
    void *stream_ptr);

/* Host-bit-identical CSR |A| |x| (row-major n x m). */
int rgsafemath_cuda_csr_abs_times_f64(
    const uint64_t *d_row_ptr,
    const uint64_t *d_row_col,
    const double *d_row_val,
    const double *d_x,
    double *d_out,
    uint64_t n,
    uint64_t m,
    void *stream_ptr);

#ifdef __cplusplus
}
#endif

#endif /* RGSAFEMATH_GTH_GPU_H */
