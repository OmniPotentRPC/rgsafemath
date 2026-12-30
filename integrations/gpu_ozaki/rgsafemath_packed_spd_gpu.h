/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>
 *
 * Device-resident CUDA API for row-major packed lower-triangular Cholesky
 * factorization (`n * (n + 1) / 2` doubles), in-place contiguous-tail rank-b
 * bordering, and compensated Dot2 packed triangular solves.
 *
 * All launches stay asynchronously on the caller stream with zero host-device
 * transfers and zero `cudaDeviceSynchronize()`. Every inner product uses
 * compensated Dot2 arithmetic under `--fmad=false` in exact host order.
 */
#ifndef RGSAFEMATH_PACKED_SPD_GPU_H
#define RGSAFEMATH_PACKED_SPD_GPU_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Status values written into device-resident status slot (`d_status`). */
#define RGSAFEMATH_GPU_PACKED_SPD_OK 0
#define RGSAFEMATH_GPU_PACKED_SPD_PIVOT 1
#define RGSAFEMATH_GPU_PACKED_SPD_NONFINITE 2

/* Storage order constants matching `rgsafemath.h`. */
#define RGSAFEMATH_GPU_ORDER_ROW_MAJOR 0
#define RGSAFEMATH_GPU_ORDER_COL_MAJOR 1

/* Full row-major packed lower-triangular Cholesky factorization of `A + shift I`
 * in place on `d_l_packed` (`n * (n + 1) / 2` doubles).
 * `d_status` points to 1 device int; `d_fail_col` and `d_fail_val` may be NULL. */
int rgsafemath_cuda_packed_spd_factor_f64(
    double *d_l_packed,
    int *d_status,
    int64_t *d_fail_col,
    double *d_fail_val,
    int64_t n,
    double shift,
    void *stream_ptr);

/* In-place rank-b bordering of a row-major packed lower Cholesky factor.
 * Rows `0..old_n` already hold `L_{11}`; rows `old_n..old_n+b` hold the new
 * lower-triangular entries `[A_{21}, A_{22}]` in the contiguous tail starting
 * at `old_n * (old_n + 1) / 2`. Only the tail is written; `L_{11}` is untouched. */
int rgsafemath_cuda_packed_spd_border_f64(
    double *d_l_packed,
    int *d_status,
    int64_t *d_fail_col,
    double *d_fail_val,
    int64_t old_n,
    int64_t b,
    double shift,
    void *stream_ptr);

/* Compensated Dot2 packed triangular solve on `nrhs` columns of `d_x` in place.
 * `trans = 0` solves `L y = x`; `trans = 1` solves `L^T y = x`.
 * `order = 0` is row-major (`x[i * nrhs + r]`), `1` is column-major (`x[r * n + i]`). */
int rgsafemath_cuda_packed_trsm_dot2_f64(
    int trans,
    const double *d_l_packed,
    double *d_x,
    int *d_status,
    int64_t n,
    int64_t nrhs,
    int order,
    void *stream_ptr);

/* Full Cholesky solve `(A + shift I) y = x` via stream-ordered forward then
 * backward compensated Dot2 packed TRSM in place on `d_x`. */
int rgsafemath_cuda_packed_spd_solve_f64(
    const double *d_l_packed,
    double *d_x,
    int *d_status,
    int64_t n,
    int64_t nrhs,
    int order,
    void *stream_ptr);

#ifdef __cplusplus
}
#endif

#endif /* RGSAFEMATH_PACKED_SPD_GPU_H */
