/* MIT License — Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org> */
#ifndef RGSAFEMATH_H
#define RGSAFEMATH_H

#include "rgsafemath_version.h"

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Status codes */
#define RGSAFEMATH_OK              0
#define RGSAFEMATH_ERR_INVALID_ARG 1
#define RGSAFEMATH_ERR_SHAPE       2
#define RGSAFEMATH_ERR_RANGE       3

typedef struct rgsafemath_version {
    uint32_t major;
    uint32_t minor;
    uint32_t patch;
} rgsafemath_version_t;

typedef struct rgsafemath_eft_pair {
    double hi;
    double lo;
} rgsafemath_eft_pair_t;

typedef struct rgsafemath_sum2 {
    double sum;
    double comp;
} rgsafemath_sum2_t;

/* Metadata & IEEE-754 contraction audit */
rgsafemath_version_t rgsafemath_abi_version(void);
double rgsafemath_unit_roundoff(void);
int32_t rgsafemath_verify_no_fp_contraction(void);

/* Scalar error-free transformations */
rgsafemath_eft_pair_t rgsafemath_two_sum(double a, double b);
rgsafemath_eft_pair_t rgsafemath_fast_two_sum(double a, double b);
rgsafemath_eft_pair_t rgsafemath_two_prod(double a, double b);
rgsafemath_eft_pair_t rgsafemath_two_prod_fma(double a, double b);
double rgsafemath_exact_fma(double a, double b, double c);

/* Streaming compensated Sum2 accumulator */
rgsafemath_sum2_t rgsafemath_sum2_init(void);
void rgsafemath_sum2_add(rgsafemath_sum2_t *acc, double x);
void rgsafemath_sum2_add_prod(rgsafemath_sum2_t *acc, double a, double b);
void rgsafemath_sum2_merge(rgsafemath_sum2_t *dst, rgsafemath_sum2_t other);
double rgsafemath_sum2_value(rgsafemath_sum2_t acc);

/* Vector compensated sums and dot products (runtime AVX-512 / AVX2 / NEON) */
double rgsafemath_sum2(const double *values, size_t n);
double rgsafemath_sum2_seq(const double *values, size_t n);
double rgsafemath_sum_k(const double *values, size_t n, size_t k);

double rgsafemath_dot2(const double *x, const double *y, size_t n);
double rgsafemath_dot2_seq(const double *x, const double *y, size_t n);
double rgsafemath_dot2_dekker(const double *x, const double *y, size_t n);
double rgsafemath_dot_k(const double *x, const double *y, size_t n, size_t k);

/* Compensated dense & sparse linear algebra */
int32_t rgsafemath_gemv_dot2(
    const double *a, size_t m, size_t k, const double *x, double *out);
int32_t rgsafemath_gemm_dot2(
    const double *a, const double *b, size_t m, size_t k, size_t n, double *out);
int32_t rgsafemath_csr_dot2_residual(
    const size_t *indptr,
    const size_t *indices,
    const double *data,
    size_t nnz,
    const double *x,
    const double *b,
    size_t m,
    size_t n_cols,
    size_t rhs_cols,
    double *out_r,
    double *out_abs);

/* Ozaki Scheme II CRT exact-mantissa dot & GEMM (out_bound may be NULL) */
int32_t rgsafemath_ozaki2_dot(
    const double *x, const double *y, size_t n, double *out_val, double *out_bound);
int32_t rgsafemath_ozaki2_gemm(
    const double *a,
    const double *b,
    size_t m,
    size_t k,
    size_t n,
    double *out_val,
    double *out_bound);

/* Exact / SIMD integer Gram matrices for u16 row-major observation matrices */
int32_t rgsafemath_gram_upper_u64(
    const uint16_t *rows, size_t n_rows, size_t cols, uint64_t *out_gram, uint64_t *out_mean);
int32_t rgsafemath_gram_upper_f64_simd(
    const uint16_t *rows, size_t n_rows, size_t cols, double *out_gram, double *out_mean);
int32_t rgsafemath_gram_upper_ozaki_ii(
    const uint16_t *rows, size_t n_rows, size_t cols, uint64_t *out_gram, uint64_t *out_mean);

/* Certified Sollya elementary functions & cancellation-free transforms */
double rgsafemath_ln_certified(double x);
double rgsafemath_ln1p_certified(double t);
double rgsafemath_exp_certified(double x);
double rgsafemath_expm1_certified(double x);
double rgsafemath_atan_certified(double x);
double rgsafemath_half_minus_atan_over_pi(double t);
double rgsafemath_one_minus_sum(const double *probs, size_t n);

/* Certified AAA/Mobius & Sollya special functions (v0.2.0, < 0.52 ULP, no_std) */
double rgsafemath_erfcx_certified(double x);
double rgsafemath_erfc_certified(double x);
double rgsafemath_erf_certified(double x);
double rgsafemath_lambert_w0_certified(double z);
double rgsafemath_lambert_wm1_certified(double z);
double rgsafemath_phi1_certified(double x);
double rgsafemath_phi2_certified(double x);
double rgsafemath_sinpi_certified(double x);
double rgsafemath_cospi_certified(double x);
double rgsafemath_log_add_exp_certified(double a, double b);
double rgsafemath_log_sum_exp_certified(const double *xs, size_t n);

/* Batched SIMD slice entry points (v0.4.0, AVX-512F / AVX2+FMA runtime dispatch) */
int32_t rgsafemath_exp_slice(const double *xs, double *out, size_t n);
int32_t rgsafemath_erfcx_slice(const double *xs, double *out, size_t n);
int32_t rgsafemath_phi1_slice(const double *xs, double *out, size_t n);
int32_t rgsafemath_phi2_slice(const double *xs, double *out, size_t n);
int32_t rgsafemath_sinpi_slice(const double *xs, double *out, size_t n);
int32_t rgsafemath_cospi_slice(const double *xs, double *out, size_t n);

/* Rank-invariant bit-exact reproducible superaccumulator (v0.3.0, 560 bytes, MPI-safe POD) */
#define RGSAFEMATH_REPRO_LIMBS 67

typedef struct rgsafemath_repro_acc {
    int64_t bins[RGSAFEMATH_REPRO_LIMBS];
    uint32_t pending;
    uint32_t flags;
    uint64_t nan_bits;
} rgsafemath_repro_acc_t;

rgsafemath_repro_acc_t rgsafemath_repro_acc_init(void);
void rgsafemath_repro_acc_add(rgsafemath_repro_acc_t *acc, double x);
void rgsafemath_repro_acc_add_slice(rgsafemath_repro_acc_t *acc, const double *xs, size_t n);
void rgsafemath_repro_acc_add_prod(rgsafemath_repro_acc_t *acc, double a, double b);
void rgsafemath_repro_acc_merge(rgsafemath_repro_acc_t *dst, const rgsafemath_repro_acc_t *other);
double rgsafemath_repro_acc_finalize(const rgsafemath_repro_acc_t *acc);
double rgsafemath_repro_sum(const double *xs, size_t n);
double rgsafemath_repro_dot(const double *x, const double *y, size_t n);

/* IEEE 754 binary16 (f16) and bfloat16 (bf16) certified & rank-invariant kernels */
double rgsafemath_f16_to_f64(uint16_t bits);
uint16_t rgsafemath_f64_to_f16(double x);
double rgsafemath_bf16_to_f64(uint16_t bits);
uint16_t rgsafemath_f64_to_bf16(double x);
double rgsafemath_sum_f16(const uint16_t *bits, size_t n);
double rgsafemath_sum_bf16(const uint16_t *bits, size_t n);
double rgsafemath_repro_sum_f16(const uint16_t *bits, size_t n);
double rgsafemath_repro_sum_bf16(const uint16_t *bits, size_t n);
double rgsafemath_dot_f16(const uint16_t *a, const uint16_t *b, size_t n);
double rgsafemath_dot_bf16(const uint16_t *a, const uint16_t *b, size_t n);
int32_t rgsafemath_gemm_f16(
    const uint16_t *a, const uint16_t *b, size_t m, size_t k, size_t n, double *out);
int32_t rgsafemath_gemm_bf16(
    const uint16_t *a, const uint16_t *b, size_t m, size_t k, size_t n, double *out);

#ifdef __cplusplus
}
#endif

#endif /* RGSAFEMATH_H */
