// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>
//
// Pure-NVRTC and NVCC device kernels for lower-triangular row-major packed
// Cholesky factorization, in-place contiguous-tail rank-b bordering, and
// compensated Dot2 packed triangular solves.
//
// Layout: row `i` (`0 <= i < n`) of the lower triangle occupies `i + 1`
// contiguous doubles starting at `i * (i + 1) / 2`. Appending `b` new rows
// to an `old_n x old_n` factor only writes to the contiguous tail starting at
// `old_n * (old_n + 1) / 2`, leaving all existing factor entries untouched.
//
// Single source of truth:
// - Compiled at runtime via NVRTC with `--fmad=false` from `rgsafemath-core`
//   (zero external headers required).
// - Included by `integrations/gpu_ozaki/rgsafemath_packed_spd_gpu.cu` for
//   NVCC builds.
//
// Every inner product accumulates in exact `k = 0..j` (or `k = n - 1` down to
// `i + 1` for `L^T`) compensated `Dot2` order with IEEE-754 round-to-nearest
// intrinsics (`--fmad=false`), matching the host `SpdFactor` bit for bit.

#ifndef RGSAFEMATH_PACKED_SPD_KERNELS_CU
#define RGSAFEMATH_PACKED_SPD_KERNELS_CU

#define RGS_PACKED_SPD_STATUS_OK 0
#define RGS_PACKED_SPD_STATUS_PIVOT 1
#define RGS_PACKED_SPD_STATUS_NONFINITE 2

#define RGS_PACKED_SPD_PANEL_NB 64

__device__ __forceinline__ int rgs_pspd_isfinite_f64(double x) {
    unsigned long long bits =
        static_cast<unsigned long long>(__double_as_longlong(x));
    return ((bits >> 52) & 0x7ffULL) != 0x7ffULL;
}

__device__ __forceinline__ long long rgs_pspd_row_start(long long i) {
    return (i * (i + 1)) / 2;
}

__device__ __forceinline__ void rgs_pspd_two_sum(
    double a, double b, double *sum_out, double *err_out) {
    double s = __dadd_rn(a, b);
    double bb = __dadd_rn(s, -a);
    double err = __dadd_rn(__dadd_rn(a, -__dadd_rn(s, -bb)), __dadd_rn(b, -bb));
    *sum_out = s;
    *err_out = err;
}

__device__ __forceinline__ void rgs_pspd_two_prod(
    double a, double b, double *prod_out, double *err_out) {
    double p = __dmul_rn(a, b);
    double err = __fma_rn(a, b, -p);
    *prod_out = p;
    *err_out = err;
}

__device__ __forceinline__ void rgs_pspd_sum2_add_prod(
    double *s, double *c, double a, double b) {
    double p = 0.0;
    double pe = 0.0;
    double ns = 0.0;
    double se = 0.0;
    rgs_pspd_two_prod(a, b, &p, &pe);
    rgs_pspd_two_sum(*s, p, &ns, &se);
    *s = ns;
    *c = __dadd_rn(*c, __dadd_rn(se, pe));
}

// ===========================================================================
// 1. Cross-block triangular solve: `L_{21} = A_{21} L_{11}^{-T}`
//    Computes columns `0..old_n` of rows `old_n .. old_n + b` in parallel.
//    Each row `r in 0..b` is independent and runs in exact `k = 0..j` Dot2.
// ===========================================================================
extern "C" __global__ void rgs_packed_spd_l21_f64(
    double *l_packed,
    const int *d_status,
    long long old_n,
    long long b) {
    if (d_status != nullptr && *d_status != RGS_PACKED_SPD_STATUS_OK) {
        return;
    }
    if (old_n <= 0 || b <= 0) {
        return;
    }
    long long tid =
        static_cast<long long>(blockIdx.x) * static_cast<long long>(blockDim.x) +
        static_cast<long long>(threadIdx.x);
    long long stride =
        static_cast<long long>(gridDim.x) * static_cast<long long>(blockDim.x);

    for (long long r = tid; r < b; r += stride) {
        long long i = old_n + r;
        double *row_i = l_packed + rgs_pspd_row_start(i);
        for (long long j = 0; j < old_n; ++j) {
            const double *row_j = l_packed + rgs_pspd_row_start(j);
            double s = row_i[j];
            double comp = 0.0;
            for (long long k = 0; k < j; ++k) {
                rgs_pspd_sum2_add_prod(&s, &comp, row_i[k], -row_j[k]);
            }
            row_i[j] = __ddiv_rn(__dadd_rn(s, comp), row_j[j]);
        }
    }
}

// ===========================================================================
// 2. Single-CTA diagonal panel factorization of rows `[col0, col0 + nb)`
//    inside the bordered lower-right block (`col0 >= old_n`, `nb <= 64`).
//    All threads in the CTA cooperate on the rows below each pivot `j`.
// ===========================================================================
extern "C" __global__ void rgs_packed_spd_panel_f64(
    double *l_packed,
    int *d_status,
    long long *d_fail_col,
    double *d_fail_val,
    long long col0,
    long long nb,
    double shift) {
    __shared__ int s_bad;
    __shared__ double s_diag;

    if (threadIdx.x == 0) {
        s_bad = (d_status != nullptr && *d_status != RGS_PACKED_SPD_STATUS_OK) ? 1 : 0;
    }
    __syncthreads();
    if (s_bad != 0) {
        return;
    }

    long long col1 = col0 + nb;
    for (long long j = col0; j < col1; ++j) {
        double *row_j = l_packed + rgs_pspd_row_start(j);
        if (threadIdx.x == 0) {
            double s = __dadd_rn(row_j[j], shift);
            double comp = 0.0;
            for (long long k = 0; k < j; ++k) {
                double ljk = row_j[k];
                rgs_pspd_sum2_add_prod(&s, &comp, ljk, -ljk);
            }
            double val = __dadd_rn(s, comp);
            if (!(val > 0.0 && rgs_pspd_isfinite_f64(val))) {
                if (d_status != nullptr) {
                    *d_status = RGS_PACKED_SPD_STATUS_PIVOT;
                }
                if (d_fail_col != nullptr) {
                    *d_fail_col = j;
                }
                if (d_fail_val != nullptr) {
                    *d_fail_val = val;
                }
                s_bad = 1;
            } else {
                double root = __dsqrt_rn(val);
                row_j[j] = root;
                s_diag = root;
            }
        }
        __syncthreads();
        if (s_bad != 0) {
            return;
        }

        double diag = s_diag;
        for (long long i = j + 1 + static_cast<long long>(threadIdx.x);
             i < col1;
             i += static_cast<long long>(blockDim.x)) {
            double *row_i = l_packed + rgs_pspd_row_start(i);
            double s = row_i[j];
            double comp = 0.0;
            for (long long k = 0; k < j; ++k) {
                rgs_pspd_sum2_add_prod(&s, &comp, row_i[k], -row_j[k]);
            }
            row_i[j] = __ddiv_rn(__dadd_rn(s, comp), diag);
        }
        __syncthreads();
    }
}

// ===========================================================================
// 3. Multi-SM trailing-row update for columns `[col0, col0 + nb)` on rows
//    `[col0 + nb, total_n)`. Each trailing row `i` is independent.
// ===========================================================================
extern "C" __global__ void rgs_packed_spd_trailing_f64(
    double *l_packed,
    const int *d_status,
    long long col0,
    long long nb,
    long long total_n) {
    if (d_status != nullptr && *d_status != RGS_PACKED_SPD_STATUS_OK) {
        return;
    }
    long long col1 = col0 + nb;
    long long rem = total_n - col1;
    if (rem <= 0) {
        return;
    }
    long long tid =
        static_cast<long long>(blockIdx.x) * static_cast<long long>(blockDim.x) +
        static_cast<long long>(threadIdx.x);
    long long stride =
        static_cast<long long>(gridDim.x) * static_cast<long long>(blockDim.x);

    for (long long t = tid; t < rem; t += stride) {
        long long i = col1 + t;
        double *row_i = l_packed + rgs_pspd_row_start(i);
        for (long long j = col0; j < col1; ++j) {
            const double *row_j = l_packed + rgs_pspd_row_start(j);
            double s = row_i[j];
            double comp = 0.0;
            for (long long k = 0; k < j; ++k) {
                rgs_pspd_sum2_add_prod(&s, &comp, row_i[k], -row_j[k]);
            }
            row_i[j] = __ddiv_rn(__dadd_rn(s, comp), row_j[j]);
        }
    }
}

// ===========================================================================
// 4. Compensated Dot2 packed triangular solve:
//    `trans == 0`: solves `L y = x` (forward, `k = 0..i`)
//    `trans != 0`: solves `L^T y = x` (backward, `k = n - 1` down to `i + 1`)
//    `row_major == 0`: column-major `x[r * n + i]`
//    `row_major != 0`: row-major `x[i * nrhs + r]`
//    One thread per right-hand-side column `r in 0..nrhs`.
// ===========================================================================
extern "C" __global__ void rgs_packed_trsm_dot2_f64(
    int trans,
    const double *l_packed,
    double *x,
    int *d_status,
    long long n,
    long long nrhs,
    int row_major) {
    if (n <= 0 || nrhs <= 0) {
        return;
    }
    long long tid =
        static_cast<long long>(blockIdx.x) * static_cast<long long>(blockDim.x) +
        static_cast<long long>(threadIdx.x);
    long long stride =
        static_cast<long long>(gridDim.x) * static_cast<long long>(blockDim.x);

    for (long long r = tid; r < nrhs; r += stride) {
        if (trans == 0) {
            for (long long i = 0; i < n; ++i) {
                const double *row_i = l_packed + rgs_pspd_row_start(i);
                double diag = row_i[i];
                if (!rgs_pspd_isfinite_f64(diag) || diag == 0.0) {
                    if (d_status != nullptr) {
                        atomicMax(d_status, RGS_PACKED_SPD_STATUS_PIVOT);
                    }
                    break;
                }
                long long idx_i = (row_major != 0) ? (i * nrhs + r) : (r * n + i);
                double s = x[idx_i];
                double comp = 0.0;
                for (long long k = 0; k < i; ++k) {
                    long long idx_k = (row_major != 0) ? (k * nrhs + r) : (r * n + k);
                    rgs_pspd_sum2_add_prod(&s, &comp, row_i[k], -x[idx_k]);
                }
                double val = __ddiv_rn(__dadd_rn(s, comp), diag);
                x[idx_i] = val;
                if (!rgs_pspd_isfinite_f64(val) && d_status != nullptr) {
                    atomicMax(d_status, RGS_PACKED_SPD_STATUS_NONFINITE);
                }
            }
        } else {
            for (long long i = n - 1; i >= 0; --i) {
                double diag = l_packed[rgs_pspd_row_start(i) + i];
                if (!rgs_pspd_isfinite_f64(diag) || diag == 0.0) {
                    if (d_status != nullptr) {
                        atomicMax(d_status, RGS_PACKED_SPD_STATUS_PIVOT);
                    }
                    break;
                }
                long long idx_i = (row_major != 0) ? (i * nrhs + r) : (r * n + i);
                double s = x[idx_i];
                double comp = 0.0;
                for (long long k = n - 1; k > i; --k) {
                    long long idx_k = (row_major != 0) ? (k * nrhs + r) : (r * n + k);
                    double l_ki = l_packed[rgs_pspd_row_start(k) + i];
                    rgs_pspd_sum2_add_prod(&s, &comp, l_ki, -x[idx_k]);
                }
                double val = __ddiv_rn(__dadd_rn(s, comp), diag);
                x[idx_i] = val;
                if (!rgs_pspd_isfinite_f64(val) && d_status != nullptr) {
                    atomicMax(d_status, RGS_PACKED_SPD_STATUS_NONFINITE);
                }
            }
        }
    }
}

#endif /* RGSAFEMATH_PACKED_SPD_KERNELS_CU */
