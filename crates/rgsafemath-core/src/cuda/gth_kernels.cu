// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>
//
// Pure-NVRTC and NVCC device kernels for subtraction-free Grassmann-Taksar-
// Heyman (GTH) nonsymmetric (I - L)(S - U) and symmetric conductance
// (I - L) D (I - L)^T frontal elimination, compensated Dot2 batched triangular
// solves, and exact host-bit-identical CSR Dot2 residuals.
//
// Single source of truth:
// - Compiled at runtime via NVRTC with `--fmad=false` from `rgsafemath-core`
//   and `amsel-net` (zero external headers required).
// - Included by `integrations/gpu_ozaki/rgsafemath_gth_gpu.cu` for NVCC
//   builds paired with cuBLAS FP64 Tensor Core (DMMA) Schur updates.

#ifndef RGSAFEMATH_GTH_KERNELS_CU
#define RGSAFEMATH_GTH_KERNELS_CU

#define RGS_GTH_STATUS_OK 0
#define RGS_GTH_STATUS_NONFINITE 1
#define RGS_GTH_STATUS_NEGATIVE 2
#define RGS_GTH_STATUS_PIVOT_SMALL 3
#define RGS_GTH_STATUS_PIVOT_OVERFLOW 4

#define RGS_GTH_PANEL_MAX_NB 64

__device__ __forceinline__ int rgs_isfinite_f64(double x) {
    unsigned long long bits =
        static_cast<unsigned long long>(__double_as_longlong(x));
    return ((bits >> 52) & 0x7ffULL) != 0x7ffULL;
}

__device__ __forceinline__ double rgs_fabs_f64(double x) {
    unsigned long long bits =
        static_cast<unsigned long long>(__double_as_longlong(x));
    return __longlong_as_double(static_cast<long long>(bits & 0x7fffffffffffffffULL));
}

__device__ __forceinline__ void rgs_two_sum(
    double a, double b, double *sum_out, double *err_out) {
    double s = __dadd_rn(a, b);
    double bb = __dadd_rn(s, -a);
    double err = __dadd_rn(__dadd_rn(a, -__dadd_rn(s, -bb)), __dadd_rn(b, -bb));
    *sum_out = s;
    *err_out = err;
}

__device__ __forceinline__ void rgs_two_prod(
    double a, double b, double *prod_out, double *err_out) {
    double p = __dmul_rn(a, b);
    double err = __fma_rn(a, b, -p);
    *prod_out = p;
    *err_out = err;
}

__device__ __forceinline__ void rgs_sum2_add(double *s, double *c, double x) {
    double ns = 0.0;
    double err = 0.0;
    rgs_two_sum(*s, x, &ns, &err);
    *s = ns;
    *c = __dadd_rn(*c, err);
}

__device__ __forceinline__ void rgs_sum2_add_prod(
    double *s, double *c, double a, double b) {
    double p = 0.0;
    double pe = 0.0;
    double ns = 0.0;
    double se = 0.0;
    rgs_two_prod(a, b, &p, &pe);
    rgs_two_sum(*s, p, &ns, &se);
    *s = ns;
    *c = __dadd_rn(*c, __dadd_rn(se, pe));
}

__device__ __forceinline__ int rgs_check_pivot(double piv, double min_pivot) {
    if (!rgs_isfinite_f64(piv)) {
        return RGS_GTH_STATUS_PIVOT_OVERFLOW;
    }
    if (!(piv > 0.0) || piv < min_pivot) {
        return RGS_GTH_STATUS_PIVOT_SMALL;
    }
    return RGS_GTH_STATUS_OK;
}

// ===========================================================================
// 1. Batched small/medium nonsymmetric GTH elimination (1 thread per front)
//    Supports coalesced SoA (`elem_stride = batch, batch_stride = 1`) and
//    contiguous front-major (`elem_stride = 1, batch_stride = front_elems`).
// ===========================================================================
extern "C" __global__ void rgs_gth_elim_batched_f64(
    double *low,
    double *up,
    double *pivot,
    double *next,
    double *out_scratch,
    int *status,
    long long p,
    long long c,
    long long cols,
    long long out_cols,
    long long batch,
    long long low_elem_stride,
    long long low_batch_stride,
    long long up_elem_stride,
    long long up_batch_stride,
    long long piv_elem_stride,
    long long piv_batch_stride,
    long long next_elem_stride,
    long long next_batch_stride,
    long long out_elem_stride,
    long long out_batch_stride,
    double min_pivot) {
    long long tid =
        static_cast<long long>(blockIdx.x) * static_cast<long long>(blockDim.x) +
        static_cast<long long>(threadIdx.x);
    long long stride =
        static_cast<long long>(gridDim.x) * static_cast<long long>(blockDim.x);
    long long m = p + c;
    for (long long lane = tid; lane < batch; lane += stride) {
        if (p <= 0) {
            status[lane] = RGS_GTH_STATUS_OK;
            continue;
        }

        double *low_l = low + lane * low_batch_stride;
        double *up_l = up + lane * up_batch_stride;
        double *piv_l = pivot + lane * piv_batch_stride;
        double *next_l = next + lane * next_batch_stride;
        double *out_l = out_scratch + lane * out_batch_stride;
        int lane_err = RGS_GTH_STATUS_OK;

        // Validate `low` (nonnegative finite).
        long long low_n = m * p;
        for (long long idx = 0; idx < low_n; ++idx) {
            double v = low_l[idx * low_elem_stride];
            if (!rgs_isfinite_f64(v)) {
                lane_err = RGS_GTH_STATUS_NONFINITE;
                break;
            }
            if (v < 0.0) {
                lane_err = RGS_GTH_STATUS_NEGATIVE;
                break;
            }
        }
        if (lane_err != RGS_GTH_STATUS_OK) {
            status[lane] = lane_err;
            continue;
        }
        // Validate `up`: first `out_cols` nonnegative finite, remainder finite.
        long long out_n = p * out_cols;
        long long up_n = p * cols;
        for (long long idx = 0; idx < out_n; ++idx) {
            double v = up_l[idx * up_elem_stride];
            if (!rgs_isfinite_f64(v)) {
                lane_err = RGS_GTH_STATUS_NONFINITE;
                break;
            }
            if (v < 0.0) {
                lane_err = RGS_GTH_STATUS_NEGATIVE;
                break;
            }
        }
        if (lane_err != RGS_GTH_STATUS_OK) {
            status[lane] = lane_err;
            continue;
        }
        for (long long idx = out_n; idx < up_n; ++idx) {
            double v = up_l[idx * up_elem_stride];
            if (!rgs_isfinite_f64(v)) {
                lane_err = RGS_GTH_STATUS_NONFINITE;
                break;
            }
        }
        if (lane_err != RGS_GTH_STATUS_OK) {
            status[lane] = lane_err;
            continue;
        }

        // Sum external outgoing columns into `out_l[0..p)`.
        for (long long i = 0; i < p; ++i) {
            double s = 0.0;
            double comp = 0.0;
            for (long long q = 0; q < out_cols; ++q) {
                rgs_sum2_add(&s, &comp, up_l[(q * p + i) * up_elem_stride]);
            }
            out_l[i * out_elem_stride] = __dadd_rn(s, comp);
        }

        // Subtraction-free GTH elimination loop.
        for (long long k = 0; k < p; ++k) {
            double s = out_l[k * out_elem_stride];
            double comp = 0.0;
            for (long long j = k + 1; j < p; ++j) {
                rgs_sum2_add(&s, &comp, low_l[(j * m + k) * low_elem_stride]);
            }
            double piv = __dadd_rn(s, comp);
            int st = rgs_check_pivot(piv, min_pivot);
            if (st != RGS_GTH_STATUS_OK) {
                lane_err = st;
                break;
            }
            piv_l[k * piv_elem_stride] = piv;

            for (long long i = k + 1; i < m; ++i) {
                long long off = (k * m + i) * low_elem_stride;
                low_l[off] = __ddiv_rn(low_l[off], piv);
            }
            for (long long j = k + 1; j < p; ++j) {
                double rate = low_l[(j * m + k) * low_elem_stride];
                for (long long i = k + 1; i < m; ++i) {
                    double lv = low_l[(k * m + i) * low_elem_stride];
                    long long dst = (j * m + i) * low_elem_stride;
                    low_l[dst] = __fma_rn(lv, rate, low_l[dst]);
                }
            }
            double own = out_l[k * out_elem_stride];
            for (long long i = k + 1; i < p; ++i) {
                double lv = low_l[(k * m + i) * low_elem_stride];
                long long dst = i * out_elem_stride;
                out_l[dst] = __fma_rn(lv, own, out_l[dst]);
            }
        }
        if (lane_err != RGS_GTH_STATUS_OK) {
            status[lane] = lane_err;
            continue;
        }

        // Update `up <- (I - L_11)^{-1} up` and `next <- L_21 * up`.
        for (long long q = 0; q < cols; ++q) {
            for (long long k = 0; k < p - 1; ++k) {
                double rate = up_l[(q * p + k) * up_elem_stride];
                for (long long i = k + 1; i < p; ++i) {
                    double lv = low_l[(k * m + i) * low_elem_stride];
                    long long dst = (q * p + i) * up_elem_stride;
                    up_l[dst] = __fma_rn(lv, rate, up_l[dst]);
                }
            }
            if (c > 0) {
                for (long long b = 0; b < c; ++b) {
                    double acc = 0.0;
                    for (long long k = 0; k < p; ++k) {
                        double lv = low_l[(k * m + p + b) * low_elem_stride];
                        double uk = up_l[(q * p + k) * up_elem_stride];
                        acc = __fma_rn(lv, uk, acc);
                    }
                    next_l[(q * c + b) * next_elem_stride] = acc;
                }
            }
        }
        status[lane] = RGS_GTH_STATUS_OK;
    }
}

// ===========================================================================
// 2. Batched small/medium symmetric conductance LDL^T elimination
//    Strict lower triangle `i > j` only (2x fewer FLOPs & memory accesses).
// ===========================================================================
extern "C" __global__ void rgs_gth_sym_elim_batched_f64(
    double *low,
    double *up,
    double *pivot,
    double *next_low,
    double *next_up,
    double *out_scratch,
    double *w_scratch,
    int *status,
    long long p,
    long long c,
    long long cols,
    long long out_cols,
    long long batch,
    long long low_elem_stride,
    long long low_batch_stride,
    long long up_elem_stride,
    long long up_batch_stride,
    long long piv_elem_stride,
    long long piv_batch_stride,
    long long nlow_elem_stride,
    long long nlow_batch_stride,
    long long nup_elem_stride,
    long long nup_batch_stride,
    long long out_elem_stride,
    long long out_batch_stride,
    long long w_elem_stride,
    long long w_batch_stride,
    double min_pivot) {
    long long tid =
        static_cast<long long>(blockIdx.x) * static_cast<long long>(blockDim.x) +
        static_cast<long long>(threadIdx.x);
    long long stride =
        static_cast<long long>(gridDim.x) * static_cast<long long>(blockDim.x);
    long long m = p + c;
    for (long long lane = tid; lane < batch; lane += stride) {
        if (p <= 0) {
            status[lane] = RGS_GTH_STATUS_OK;
            continue;
        }

        double *low_l = low + lane * low_batch_stride;
        double *up_l = up + lane * up_batch_stride;
        double *piv_l = pivot + lane * piv_batch_stride;
        double *nlow_l = next_low + lane * nlow_batch_stride;
        double *nup_l = next_up + lane * nup_batch_stride;
        double *out_l = out_scratch + lane * out_batch_stride;
        double *w_l = w_scratch + lane * w_batch_stride;
        int lane_err = RGS_GTH_STATUS_OK;

        // Validate strict lower triangle of `low`.
        for (long long j = 0; j < p && lane_err == RGS_GTH_STATUS_OK; ++j) {
            for (long long i = j + 1; i < m; ++i) {
                double v = low_l[(j * m + i) * low_elem_stride];
                if (!rgs_isfinite_f64(v)) {
                    lane_err = RGS_GTH_STATUS_NONFINITE;
                    break;
                }
                if (v < 0.0) {
                    lane_err = RGS_GTH_STATUS_NEGATIVE;
                    break;
                }
            }
        }
        if (lane_err != RGS_GTH_STATUS_OK) {
            status[lane] = lane_err;
            continue;
        }
        long long out_n = p * out_cols;
        long long up_n = p * cols;
        for (long long idx = 0; idx < out_n; ++idx) {
            double v = up_l[idx * up_elem_stride];
            if (!rgs_isfinite_f64(v)) {
                lane_err = RGS_GTH_STATUS_NONFINITE;
                break;
            }
            if (v < 0.0) {
                lane_err = RGS_GTH_STATUS_NEGATIVE;
                break;
            }
        }
        if (lane_err != RGS_GTH_STATUS_OK) {
            status[lane] = lane_err;
            continue;
        }
        for (long long idx = out_n; idx < up_n; ++idx) {
            double v = up_l[idx * up_elem_stride];
            if (!rgs_isfinite_f64(v)) {
                lane_err = RGS_GTH_STATUS_NONFINITE;
                break;
            }
        }
        if (lane_err != RGS_GTH_STATUS_OK) {
            status[lane] = lane_err;
            continue;
        }

        for (long long idx = 0; idx < c * c; ++idx) {
            nlow_l[idx * nlow_elem_stride] = 0.0;
        }

        // `out_l[k]` = sum of external exit conductances + border conductances.
        for (long long k = 0; k < p; ++k) {
            double s = 0.0;
            double comp = 0.0;
            for (long long q = 0; q < out_cols; ++q) {
                rgs_sum2_add(&s, &comp, up_l[(q * p + k) * up_elem_stride]);
            }
            for (long long i = p; i < m; ++i) {
                rgs_sum2_add(&s, &comp, low_l[(k * m + i) * low_elem_stride]);
            }
            out_l[k * out_elem_stride] = __dadd_rn(s, comp);
        }

        for (long long k = 0; k < p; ++k) {
            double s = out_l[k * out_elem_stride];
            double comp = 0.0;
            for (long long i = k + 1; i < p; ++i) {
                rgs_sum2_add(&s, &comp, low_l[(k * m + i) * low_elem_stride]);
            }
            double d = __dadd_rn(s, comp);
            int st = rgs_check_pivot(d, min_pivot);
            if (st != RGS_GTH_STATUS_OK) {
                lane_err = st;
                break;
            }
            piv_l[k * piv_elem_stride] = d;

            for (long long j = k + 1; j < p; ++j) {
                long long off = (k * m + j) * low_elem_stride;
                double wj = low_l[off];
                w_l[j * w_elem_stride] = wj;
                low_l[off] = __ddiv_rn(wj, d);
            }

            for (long long j = k + 1; j < p; ++j) {
                double wj = w_l[j * w_elem_stride];
                for (long long i = j + 1; i < p; ++i) {
                    double li = low_l[(k * m + i) * low_elem_stride];
                    long long dst = (j * m + i) * low_elem_stride;
                    low_l[dst] = __fma_rn(li, wj, low_l[dst]);
                }
                double lj = low_l[(k * m + j) * low_elem_stride];
                for (long long i = p; i < m; ++i) {
                    double wi = low_l[(k * m + i) * low_elem_stride];
                    long long dst = (j * m + i) * low_elem_stride;
                    low_l[dst] = __fma_rn(wi, lj, low_l[dst]);
                }
            }

            double own = out_l[k * out_elem_stride];
            for (long long i = k + 1; i < p; ++i) {
                double li = low_l[(k * m + i) * low_elem_stride];
                long long dst = i * out_elem_stride;
                out_l[dst] = __fma_rn(li, own, out_l[dst]);
            }

            for (long long j = 0; j < c; ++j) {
                long long joff = (k * m + p + j) * low_elem_stride;
                double lj = __ddiv_rn(low_l[joff], d);
                low_l[joff] = lj;
                for (long long i = j + 1; i < c; ++i) {
                    double wi = low_l[(k * m + p + i) * low_elem_stride];
                    long long dst = (j * c + i) * nlow_elem_stride;
                    nlow_l[dst] = __fma_rn(wi, lj, nlow_l[dst]);
                }
            }
        }
        if (lane_err != RGS_GTH_STATUS_OK) {
            status[lane] = lane_err;
            continue;
        }

        for (long long q = 0; q < cols; ++q) {
            for (long long k = 0; k < p - 1; ++k) {
                double rate = up_l[(q * p + k) * up_elem_stride];
                for (long long i = k + 1; i < p; ++i) {
                    double li = low_l[(k * m + i) * low_elem_stride];
                    long long dst = (q * p + i) * up_elem_stride;
                    up_l[dst] = __fma_rn(li, rate, up_l[dst]);
                }
            }
            if (c > 0) {
                for (long long b = 0; b < c; ++b) {
                    double acc = 0.0;
                    for (long long k = 0; k < p; ++k) {
                        double lb = low_l[(k * m + p + b) * low_elem_stride];
                        double uk = up_l[(q * p + k) * up_elem_stride];
                        acc = __fma_rn(lb, uk, acc);
                    }
                    nup_l[(q * c + b) * nup_elem_stride] = acc;
                }
            }
        }
        status[lane] = RGS_GTH_STATUS_OK;
    }
}

// ===========================================================================
// 3. Batched compensated Dot2 triangular solve + diagonal pivot scaling
//    1 thread per (lane, rhs) pair across `batch * nrhs`.
// ===========================================================================
extern "C" __global__ void rgs_trsm_dot2_batched_f64(
    int uplo,
    int diag_unit,
    int trans,
    int sub_free,
    const double *a,
    const double *diag_piv,
    double *b,
    int *status,
    long long p,
    long long ld,
    long long nrhs,
    long long ldb,
    long long batch,
    long long a_elem_stride,
    long long a_batch_stride,
    long long piv_elem_stride,
    long long piv_batch_stride,
    long long b_elem_stride,
    long long b_batch_stride) {
    if (p <= 0 || nrhs <= 0) {
        return;
    }
    long long tid =
        static_cast<long long>(blockIdx.x) * static_cast<long long>(blockDim.x) +
        static_cast<long long>(threadIdx.x);
    long long stride =
        static_cast<long long>(gridDim.x) * static_cast<long long>(blockDim.x);
    long long total = batch * nrhs;
    double sign = (sub_free != 0) ? 1.0 : -1.0;

    // Effective triangular orientation after transpose:
    // Lower + NoTrans -> forward; Upper + Trans -> forward
    // Upper + NoTrans -> backward; Lower + Trans -> backward
    int forward = ((uplo == 0 && trans == 0) || (uplo != 0 && trans != 0)) ? 1 : 0;

    for (long long id = tid; id < total; id += stride) {
        long long lane = id / nrhs;
        long long rhs = id - lane * nrhs;

        const double *a_l = a + lane * a_batch_stride;
        const double *piv_l =
            (diag_piv != nullptr) ? (diag_piv + lane * piv_batch_stride) : nullptr;
        double *b_l = b + lane * b_batch_stride;

        if (forward != 0) {
            for (long long i = 0; i < p; ++i) {
                double s = b_l[(rhs * ldb + i) * b_elem_stride];
                double comp = 0.0;
                for (long long k = 0; k < i; ++k) {
                    double a_ik = (trans == 0)
                                      ? a_l[(k * ld + i) * a_elem_stride]
                                      : a_l[(i * ld + k) * a_elem_stride];
                    double x_k = b_l[(rhs * ldb + k) * b_elem_stride];
                    rgs_sum2_add_prod(&s, &comp, __dmul_rn(sign, a_ik), x_k);
                }
                double val = __dadd_rn(s, comp);
                if (diag_unit == 0) {
                    double d = (piv_l != nullptr) ? piv_l[i * piv_elem_stride]
                                                  : a_l[(i * ld + i) * a_elem_stride];
                    if (!rgs_isfinite_f64(d)) {
                        if (status != nullptr) {
                            atomicMax(&status[lane], RGS_GTH_STATUS_PIVOT_OVERFLOW);
                        }
                        break;
                    }
                    if (d == 0.0) {
                        if (status != nullptr) {
                            atomicMax(&status[lane], RGS_GTH_STATUS_PIVOT_SMALL);
                        }
                        break;
                    }
                    val = __ddiv_rn(val, d);
                }
                b_l[(rhs * ldb + i) * b_elem_stride] = val;
            }
        } else {
            for (long long i = p - 1; i >= 0; --i) {
                double s = b_l[(rhs * ldb + i) * b_elem_stride];
                double comp = 0.0;
                for (long long k = i + 1; k < p; ++k) {
                    double a_ik = (trans == 0)
                                      ? a_l[(k * ld + i) * a_elem_stride]
                                      : a_l[(i * ld + k) * a_elem_stride];
                    double x_k = b_l[(rhs * ldb + k) * b_elem_stride];
                    rgs_sum2_add_prod(&s, &comp, __dmul_rn(sign, a_ik), x_k);
                }
                double val = __dadd_rn(s, comp);
                if (diag_unit == 0) {
                    double d = (piv_l != nullptr) ? piv_l[i * piv_elem_stride]
                                                  : a_l[(i * ld + i) * a_elem_stride];
                    if (!rgs_isfinite_f64(d)) {
                        if (status != nullptr) {
                            atomicMax(&status[lane], RGS_GTH_STATUS_PIVOT_OVERFLOW);
                        }
                        break;
                    }
                    if (d == 0.0) {
                        if (status != nullptr) {
                            atomicMax(&status[lane], RGS_GTH_STATUS_PIVOT_SMALL);
                        }
                        break;
                    }
                    val = __ddiv_rn(val, d);
                }
                b_l[(rhs * ldb + i) * b_elem_stride] = val;
            }
        }
    }
}

extern "C" __global__ void rgs_scale_inv_piv_batched_f64(
    const double *pivot,
    double *b,
    int *status,
    long long p,
    long long nrhs,
    long long ldb,
    long long batch,
    long long piv_elem_stride,
    long long piv_batch_stride,
    long long b_elem_stride,
    long long b_batch_stride) {
    if (p <= 0 || nrhs <= 0) {
        return;
    }
    long long tid =
        static_cast<long long>(blockIdx.x) * static_cast<long long>(blockDim.x) +
        static_cast<long long>(threadIdx.x);
    long long stride =
        static_cast<long long>(gridDim.x) * static_cast<long long>(blockDim.x);
    long long total = batch * nrhs * p;
    for (long long id = tid; id < total; id += stride) {
        long long i = id % p;
        long long tmp = id / p;
        long long rhs = tmp % nrhs;
        long long lane = tmp / nrhs;
        double d = pivot[lane * piv_batch_stride + i * piv_elem_stride];
        if (!rgs_isfinite_f64(d)) {
            if (status != nullptr) {
                atomicMax(&status[lane], RGS_GTH_STATUS_PIVOT_OVERFLOW);
            }
            continue;
        }
        if (!(d > 0.0)) {
            if (status != nullptr) {
                atomicMax(&status[lane], RGS_GTH_STATUS_PIVOT_SMALL);
            }
            continue;
        }
        long long boff = lane * b_batch_stride + (rhs * ldb + i) * b_elem_stride;
        b[boff] = __ddiv_rn(b[boff], d);
    }
}

// ===========================================================================
// 4. Large-Front Right-Looking Panel Kernels (for cuBLAS FP64 DMMA Schur)
//    All kernels run asynchronously on the caller stream with zero host sync.
// ===========================================================================
extern "C" __global__ void rgs_gth_validate_and_colsum_nonsym_f64(
    const double *low,
    const double *up,
    double *d_out,
    int *d_status,
    long long p,
    long long m,
    long long cols,
    long long out_cols) {
    long long tid =
        static_cast<long long>(blockIdx.x) * static_cast<long long>(blockDim.x) +
        static_cast<long long>(threadIdx.x);
    long long stride =
        static_cast<long long>(gridDim.x) * static_cast<long long>(blockDim.x);

    long long low_n = m * p;
    for (long long idx = tid; idx < low_n; idx += stride) {
        double v = low[idx];
        if (!rgs_isfinite_f64(v)) {
            atomicMax(d_status, RGS_GTH_STATUS_NONFINITE);
        } else if (v < 0.0) {
            atomicMax(d_status, RGS_GTH_STATUS_NEGATIVE);
        }
    }
    long long out_n = p * out_cols;
    long long up_n = p * cols;
    for (long long idx = tid; idx < up_n; idx += stride) {
        double v = up[idx];
        if (!rgs_isfinite_f64(v)) {
            atomicMax(d_status, RGS_GTH_STATUS_NONFINITE);
        } else if (idx < out_n && v < 0.0) {
            atomicMax(d_status, RGS_GTH_STATUS_NEGATIVE);
        }
    }
    for (long long i = tid; i < p; i += stride) {
        double s = 0.0;
        double comp = 0.0;
        for (long long q = 0; q < out_cols; ++q) {
            rgs_sum2_add(&s, &comp, up[q * p + i]);
        }
        d_out[i] = __dadd_rn(s, comp);
    }
}

extern "C" __global__ void rgs_gth_validate_and_colsum_sym_f64(
    const double *low,
    const double *up,
    double *d_out,
    int *d_status,
    long long p,
    long long m,
    long long cols,
    long long out_cols) {
    long long tid =
        static_cast<long long>(blockIdx.x) * static_cast<long long>(blockDim.x) +
        static_cast<long long>(threadIdx.x);
    long long stride =
        static_cast<long long>(gridDim.x) * static_cast<long long>(blockDim.x);

    for (long long idx = tid; idx < m * p; idx += stride) {
        long long col = idx / m;
        long long row = idx - col * m;
        if (row > col) {
            double v = low[idx];
            if (!rgs_isfinite_f64(v)) {
                atomicMax(d_status, RGS_GTH_STATUS_NONFINITE);
            } else if (v < 0.0) {
                atomicMax(d_status, RGS_GTH_STATUS_NEGATIVE);
            }
        }
    }
    long long out_n = p * out_cols;
    long long up_n = p * cols;
    for (long long idx = tid; idx < up_n; idx += stride) {
        double v = up[idx];
        if (!rgs_isfinite_f64(v)) {
            atomicMax(d_status, RGS_GTH_STATUS_NONFINITE);
        } else if (idx < out_n && v < 0.0) {
            atomicMax(d_status, RGS_GTH_STATUS_NEGATIVE);
        }
    }
    for (long long k = tid; k < p; k += stride) {
        double s = 0.0;
        double comp = 0.0;
        for (long long q = 0; q < out_cols; ++q) {
            rgs_sum2_add(&s, &comp, up[q * p + k]);
        }
        for (long long i = p; i < m; ++i) {
            rgs_sum2_add(&s, &comp, low[k * m + i]);
        }
        d_out[k] = __dadd_rn(s, comp);
    }
}

// Computes `d_past[i] = d_out[k0 + i] + sum_{j = k1 .. p-1} low[j * m + k0 + i]`
// for nonsymmetric panel `[k0, k1)`.
extern "C" __global__ void rgs_gth_panel_past_nonsym_f64(
    const double *low,
    const double *d_out,
    double *d_past,
    const int *d_status,
    long long p,
    long long m,
    long long k0,
    long long nb) {
    if (*d_status != RGS_GTH_STATUS_OK) {
        return;
    }
    long long i =
        static_cast<long long>(blockIdx.x) * static_cast<long long>(blockDim.x) +
        static_cast<long long>(threadIdx.x);
    if (i >= nb) {
        return;
    }
    long long k1 = k0 + nb;
    double s = d_out[k0 + i];
    double comp = 0.0;
    for (long long j = k1; j < p; ++j) {
        rgs_sum2_add(&s, &comp, low[j * m + k0 + i]);
    }
    d_past[i] = __dadd_rn(s, comp);
}

// Computes `d_past[k] = d_out[k0 + k] + sum_{i = k1 .. p-1} low[(k0 + k) * m + i]`
// for symmetric conductance panel `[k0, k1)`.
extern "C" __global__ void rgs_gth_panel_past_sym_f64(
    const double *low,
    const double *d_out,
    double *d_past,
    const int *d_status,
    long long p,
    long long m,
    long long k0,
    long long nb) {
    if (*d_status != RGS_GTH_STATUS_OK) {
        return;
    }
    long long k =
        static_cast<long long>(blockIdx.x) * static_cast<long long>(blockDim.x) +
        static_cast<long long>(threadIdx.x);
    if (k >= nb) {
        return;
    }
    long long k1 = k0 + nb;
    double s = d_out[k0 + k];
    double comp = 0.0;
    for (long long i = k1; i < p; ++i) {
        rgs_sum2_add(&s, &comp, low[(k0 + k) * m + i]);
    }
    d_past[k] = __dadd_rn(s, comp);
}

// Single-CTA nonsymmetric panel factorization of columns `[k0, k0 + nb)` (`nb <= 64`).
extern "C" __global__ void rgs_gth_panel_factor_nonsym_f64(
    double *low,
    double *d_past,
    double *pivot,
    int *d_status,
    long long m,
    long long k0,
    long long nb,
    double min_pivot) {
    __shared__ double s_row[RGS_GTH_PANEL_MAX_NB];
    __shared__ double s_piv;
    __shared__ double s_own;
    __shared__ int s_bad;

    if (threadIdx.x == 0) {
        s_bad = (*d_status != RGS_GTH_STATUS_OK) ? 1 : 0;
    }
    __syncthreads();
    if (s_bad != 0) {
        return;
    }

    long long k1 = k0 + nb;
    for (long long k = 0; k < nb; ++k) {
        long long gk = k0 + k;
        if (threadIdx.x == 0) {
            double s = d_past[k];
            double comp = 0.0;
            for (long long j = k + 1; j < nb; ++j) {
                double rate = low[(k0 + j) * m + gk];
                s_row[j] = rate;
                rgs_sum2_add(&s, &comp, rate);
            }
            double piv = __dadd_rn(s, comp);
            int st = rgs_check_pivot(piv, min_pivot);
            if (st != RGS_GTH_STATUS_OK) {
                atomicMax(d_status, st);
                s_bad = 1;
            } else {
                pivot[gk] = piv;
                s_piv = piv;
                s_own = d_past[k];
            }
        }
        __syncthreads();
        if (s_bad != 0) {
            return;
        }

        double piv = s_piv;
        for (long long i = gk + 1 + static_cast<long long>(threadIdx.x);
             i < m;
             i += static_cast<long long>(blockDim.x)) {
            double lv = __ddiv_rn(low[gk * m + i], piv);
            low[gk * m + i] = lv;
            for (long long j = k + 1; j < nb; ++j) {
                long long dst = (k0 + j) * m + i;
                low[dst] = __fma_rn(lv, s_row[j], low[dst]);
            }
            if (i < k1) {
                d_past[i - k0] = __fma_rn(lv, s_own, d_past[i - k0]);
            }
        }
        __syncthreads();
    }
}

// Single-CTA symmetric conductance panel factorization of columns `[k0, k0 + nb)`.
// Leaves `L_{11}` in strict lower of `[k0..k1, k0..k1]` and unscaled
// `W_{tail, 1} = C_{tail, 1} (I - L_{11})^{-T}` in `low[k1..m, k0..k1]`.
extern "C" __global__ void rgs_gth_panel_factor_sym_f64(
    double *low,
    double *d_past,
    double *pivot,
    int *d_status,
    long long m,
    long long k0,
    long long nb,
    double min_pivot) {
    __shared__ double s_w[RGS_GTH_PANEL_MAX_NB];
    __shared__ double s_l[RGS_GTH_PANEL_MAX_NB];
    __shared__ double s_piv;
    __shared__ double s_own;
    __shared__ int s_bad;

    if (threadIdx.x == 0) {
        s_bad = (*d_status != RGS_GTH_STATUS_OK) ? 1 : 0;
    }
    __syncthreads();
    if (s_bad != 0) {
        return;
    }

    long long k1 = k0 + nb;
    for (long long k = 0; k < nb; ++k) {
        long long gk = k0 + k;
        if (threadIdx.x == 0) {
            double s = d_past[k];
            double comp = 0.0;
            for (long long i = k + 1; i < nb; ++i) {
                rgs_sum2_add(&s, &comp, low[gk * m + k0 + i]);
            }
            double piv = __dadd_rn(s, comp);
            int st = rgs_check_pivot(piv, min_pivot);
            if (st != RGS_GTH_STATUS_OK) {
                atomicMax(d_status, st);
                s_bad = 1;
            } else {
                pivot[gk] = piv;
                s_piv = piv;
                s_own = d_past[k];
            }
        }
        __syncthreads();
        if (s_bad != 0) {
            return;
        }

        double piv = s_piv;
        double own = s_own;
        for (long long t = k + 1 + static_cast<long long>(threadIdx.x);
             t < nb;
             t += static_cast<long long>(blockDim.x)) {
            double wt = low[gk * m + k0 + t];
            double lt = __ddiv_rn(wt, piv);
            s_w[t] = wt;
            s_l[t] = lt;
            low[gk * m + k0 + t] = lt;
            d_past[t] = __fma_rn(lt, own, d_past[t]);
        }
        __syncthreads();

        // Update strict lower triangle inside diagonal block `[k0..k1, k0..k1]`.
        for (long long t = k + 2 + static_cast<long long>(threadIdx.x);
             t < nb;
             t += static_cast<long long>(blockDim.x)) {
            double li = s_l[t];
            long long gi = k0 + t;
            for (long long j = k + 1; j < t; ++j) {
                long long dst = (k0 + j) * m + gi;
                low[dst] = __fma_rn(li, s_w[j], low[dst]);
            }
        }
        // Update trailing rows `k1..m` (still holding unscaled `W`).
        for (long long i = k1 + static_cast<long long>(threadIdx.x);
             i < m;
             i += static_cast<long long>(blockDim.x)) {
            double wi = low[gk * m + i];
            for (long long j = k + 1; j < nb; ++j) {
                long long dst = (k0 + j) * m + i;
                low[dst] = __fma_rn(wi, s_l[j], low[dst]);
            }
        }
        __syncthreads();
    }
}

// Copies `W_{tail, 1}` (`rows x nb`) from `low[k1..m, k0..k1]` into `d_w_panel`
// (contiguous column-major `rows x nb`) and divides `low[k1..m, k0..k1]` in-place
// by `pivot[k0..k1]` to produce `L_{tail, 1}`.
extern "C" __global__ void rgs_gth_sym_scale_panel_f64(
    double *low,
    const double *pivot,
    double *d_w_panel,
    const int *d_status,
    long long m,
    long long k0,
    long long nb) {
    if (*d_status != RGS_GTH_STATUS_OK) {
        return;
    }
    long long k1 = k0 + nb;
    long long rows = m - k1;
    long long tid =
        static_cast<long long>(blockIdx.x) * static_cast<long long>(blockDim.x) +
        static_cast<long long>(threadIdx.x);
    long long stride =
        static_cast<long long>(gridDim.x) * static_cast<long long>(blockDim.x);
    long long total = rows * nb;
    for (long long idx = tid; idx < total; idx += stride) {
        long long j = idx / rows;
        long long r = idx - j * rows;
        long long off = (k0 + j) * m + (k1 + r);
        double w = low[off];
        d_w_panel[j * rows + r] = w;
        low[off] = __ddiv_rn(w, pivot[k0 + j]);
    }
}

// Applies `(I - L_{panel})^{-1}` (`nb x nb` strict lower in `low[k0..k1, k0..k1]`,
// leading dim `ld_low`) in-place to column-major `B` (`nb x ncols`, leading dim `ldb`).
// One thread per column `col < ncols` (grid-stride).
extern "C" __global__ void rgs_gth_apply_inv_l_panel_f64(
    const double *low,
    double *b,
    const int *d_status,
    long long ld_low,
    long long k0,
    long long nb,
    long long ncols,
    long long ldb) {
    if (*d_status != RGS_GTH_STATUS_OK) {
        return;
    }
    long long tid =
        static_cast<long long>(blockIdx.x) * static_cast<long long>(blockDim.x) +
        static_cast<long long>(threadIdx.x);
    long long stride =
        static_cast<long long>(gridDim.x) * static_cast<long long>(blockDim.x);
    for (long long col = tid; col < ncols; col += stride) {
        double *b_col = b + col * ldb;
        for (long long k = 0; k < nb - 1; ++k) {
            double rate = b_col[k];
            const double *l_col = low + (k0 + k) * ld_low + k0;
            for (long long i = k + 1; i < nb; ++i) {
                b_col[i] = __fma_rn(l_col[i], rate, b_col[i]);
            }
        }
    }
}

// Zeros diagonal and strict upper triangle (`i <= j`) of column-major `c x c`.
extern "C" __global__ void rgs_gth_zero_upper_f64(double *mat, long long c) {
    long long tid =
        static_cast<long long>(blockIdx.x) * static_cast<long long>(blockDim.x) +
        static_cast<long long>(threadIdx.x);
    long long stride =
        static_cast<long long>(gridDim.x) * static_cast<long long>(blockDim.x);
    long long total = c * c;
    for (long long idx = tid; idx < total; idx += stride) {
        long long j = idx / c;
        long long i = idx - j * c;
        if (i <= j) {
            mat[idx] = 0.0;
        }
    }
}

// ===========================================================================
// 5. Exact Host-Bit-Identical CSR Dot2 Residual & |A||x| Kernels
//    r = b - A x by Dot2 (Ogita, Rump, Oishi 2005, Algorithm 5.3) in ascending
//    column order, matching `rgsafemath_core::csr_dot2_residual` bit-for-bit.
// ===========================================================================
extern "C" __global__ void rgs_csr_dot2_residual_f64(
    const unsigned long long *row_ptr,
    const unsigned long long *row_col,
    const double *row_val,
    const double *x,
    const double *b,
    double *r,
    unsigned long long n,
    unsigned long long k) {
    unsigned long long tid =
        static_cast<unsigned long long>(blockIdx.x) * static_cast<unsigned long long>(blockDim.x) +
        static_cast<unsigned long long>(threadIdx.x);
    unsigned long long stride =
        static_cast<unsigned long long>(gridDim.x) * static_cast<unsigned long long>(blockDim.x);
    unsigned long long total = n * k;
    for (unsigned long long id = tid; id < total; id += stride) {
        unsigned long long row = id / k;
        unsigned long long t = id - row * k;
        double s = b[row * k + t];
        double c = 0.0;
        for (unsigned long long e = row_ptr[row]; e < row_ptr[row + 1]; ++e) {
            double value = row_val[e];
            if (value == 0.0) {
                continue;
            }
            double xv = x[row_col[e] * k + t];
            double p = __dmul_rn(value, xv);
            double err = __fma_rn(value, xv, -p);
            double sum = __dsub_rn(s, p);
            double z = __dsub_rn(sum, s);
            double q = __dadd_rn(__dsub_rn(s, __dsub_rn(sum, z)), __dsub_rn(-p, z));
            s = sum;
            c = __dadd_rn(c, __dsub_rn(q, err));
        }
        r[row * k + t] = __dadd_rn(s, c);
    }
}

extern "C" __global__ void rgs_csr_abs_times_f64(
    const unsigned long long *row_ptr,
    const unsigned long long *row_col,
    const double *row_val,
    const double *x,
    double *out,
    unsigned long long n,
    unsigned long long m) {
    unsigned long long tid =
        static_cast<unsigned long long>(blockIdx.x) * static_cast<unsigned long long>(blockDim.x) +
        static_cast<unsigned long long>(threadIdx.x);
    unsigned long long stride =
        static_cast<unsigned long long>(gridDim.x) * static_cast<unsigned long long>(blockDim.x);
    unsigned long long total = n * m;
    for (unsigned long long id = tid; id < total; id += stride) {
        unsigned long long row = id / m;
        unsigned long long j = id - row * m;
        double acc = 0.0;
        for (unsigned long long e = row_ptr[row]; e < row_ptr[row + 1]; ++e) {
            acc = __dadd_rn(
                acc, __dmul_rn(rgs_fabs_f64(row_val[e]), rgs_fabs_f64(x[row_col[e] * m + j])));
        }
        out[row * m + j] = acc;
    }
}

#endif /* RGSAFEMATH_GTH_KERNELS_CU */
