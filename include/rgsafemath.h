/* MIT License -- Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org> */
#ifndef RGSAFEMATH_H
#define RGSAFEMATH_H

#include "rgsafemath_version.h"

#include <stddef.h>
#include <stdint.h>
#include <string.h>

#ifdef __cplusplus
extern "C" {
#endif

/* General status codes (returned by all routines except rgsafemath_ordered_*,
 * which use the separate RGSAFEMATH_ORDERED_* vocabulary below). */
#define RGSAFEMATH_OK              0
#define RGSAFEMATH_ERR_INVALID_ARG 1
#define RGSAFEMATH_ERR_SHAPE       2
#define RGSAFEMATH_ERR_RANGE       3
#define RGSAFEMATH_ERR_PIVOT       4
#define RGSAFEMATH_ERR_NOT_CONVERGED 5

/* Exact products and residuals, reproducible and exact sums, exact functions of frames, and
 * binary128 return the same bits in every floating-point environment of x86-64 and AArch64: in all
 * rounding modes, and where subnormal numbers count as zeros. They leave the environment of the
 * caller as it is. All other functions need the default environment. */

typedef struct rgsafemath_version {
    uint32_t major;
    uint32_t minor;
    uint32_t patch;
} rgsafemath_version_t;

typedef struct rgsafemath_eft_pair {
    double hi;
    double lo;
} rgsafemath_eft_pair_t;

/* The tag differs from the name of the function `rgsafemath_sum2`. A C++ compiler reports a struct
 * whose constructor has the name of a function. */
typedef struct rgsafemath_sum2_state {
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
/* Mean, the sum2 pair divided once. mean2_by takes the divisor. An empty mean is NaN. */
double rgsafemath_mean2(const double *values, size_t n);
double rgsafemath_mean2_by(const double *values, size_t n, double count);
double rgsafemath_sum_k(const double *values, size_t n, size_t k);

double rgsafemath_dot2(const double *x, const double *y, size_t n);
/* Optional plain dot. `rgsafemath_dot2` stays the certified default. */
double rgsafemath_dot_plain_simd(const double *x, const double *y, size_t n);
/* Caller plus extra workers. One when this build has no threads. */
size_t rgsafemath_parallel_workers(void);
double rgsafemath_dot2_seq(const double *x, const double *y, size_t n);
double rgsafemath_dot2_dekker(const double *x, const double *y, size_t n);
double rgsafemath_dot_k(const double *x, const double *y, size_t n, size_t k);

/* Logical-order reproducible binary64 states (RGO1).
 * Caller owns handles and synchronizes access. Nonempty buffers must be
 * valid for their declared sizes and not overlap handles. */
typedef struct rgsafemath_ordered rgsafemath_ordered_t;
enum { RGSAFEMATH_ORDERED_SUM = 0, RGSAFEMATH_ORDERED_PRODUCT = 1, RGSAFEMATH_ORDERED_DIFFERENCE = 2 };
enum {
    RGSAFEMATH_ORDERED_INVALID = 1, RGSAFEMATH_ORDERED_RANGE = 2,
    RGSAFEMATH_ORDERED_OVERLAP = 3, RGSAFEMATH_ORDERED_INCOMPATIBLE = 4,
    RGSAFEMATH_ORDERED_INCOMPLETE = 5, RGSAFEMATH_ORDERED_BUFFER = 6,
    RGSAFEMATH_ORDERED_WIRE = 7
};
rgsafemath_ordered_t *rgsafemath_ordered_new(uint64_t stream, uint64_t len, uint8_t operation);
void rgsafemath_ordered_free(rgsafemath_ordered_t *state);
int32_t rgsafemath_ordered_push_bits(rgsafemath_ordered_t *state, uint64_t index, uint64_t value_bits);
int32_t rgsafemath_ordered_push_span_bits(rgsafemath_ordered_t *state, uint64_t start, const uint64_t *data, size_t n);
int32_t rgsafemath_ordered_merge(rgsafemath_ordered_t *state, const rgsafemath_ordered_t *other);
int32_t rgsafemath_ordered_finish_bits(const rgsafemath_ordered_t *state, uint64_t *out);
size_t rgsafemath_ordered_wire_size(const rgsafemath_ordered_t *state);
int32_t rgsafemath_ordered_write_wire(const rgsafemath_ordered_t *state, uint8_t *out, size_t n);
rgsafemath_ordered_t *rgsafemath_ordered_from_wire(const uint8_t *data, size_t n);

/* Compensated dense & sparse linear algebra */
int32_t rgsafemath_gemv_dot2(
    const double *a, size_t m, size_t k, const double *x, double *out);
int32_t rgsafemath_gemv_dot2_cm(
    const double *a, size_t m, size_t k, const double *x, double *out);
int32_t rgsafemath_gemm_dot2(
    const double *a, const double *b, size_t m, size_t k, size_t n, double *out);
int32_t rgsafemath_gemm_dot2_cm(
    const double *a, const double *b, size_t m, size_t k, size_t n, double *out);
/* C = alpha * op(A) * op(B) + beta * C in working precision, column-major. op(A) is m by k and
 * op(B) is k by n. A trans flag of 1 transposes that operand. Each entry of C has a rounding error
 * of at most (k + 2) * 2^-53 times the sum of the magnitudes, to first order. The bits depend on
 * the instruction set and the caches of the CPU, not on the addresses. With beta == 0 the old
 * entries of C are not read. No output/input overlap. */
int32_t rgsafemath_gemm_plain(uint32_t trans_a, uint32_t trans_b, size_t m, size_t n, size_t k,
    double alpha, const double *a, size_t lda, const double *b, size_t ldb,
    double beta, double *c, size_t ldc);
/* C - A*B for finite row-major or column-major (_cm) binary64, rounded once to nearest-even.
 * A[m*k], B[k*n], C[m*n], out[m*n]. No output/input overlap.
 * Zero-length buffers may be NULL. Exact zero is +0. */
int32_t rgsafemath_gemm_exact_residual(
    const double *a, const double *b, const double *c,
    size_t m, size_t k, size_t n, double *out);
int32_t rgsafemath_gemm_exact_residual_cm(
    const double *a, const double *b, const double *c,
    size_t m, size_t k, size_t n, double *out);

/* Selectable same-bit exact binary64 GEMM (A*B, single nearest-even rounding).
 * Every backend produces bit-identical output for all finite inputs. */
enum {
    RGSAFEMATH_EXACT_GEMM_AUTO = 0,
    RGSAFEMATH_EXACT_GEMM_BOUNDED_LIMBS = 1,
    RGSAFEMATH_EXACT_GEMM_OUTPUT_LATTICE_CRT = 2,
    RGSAFEMATH_EXACT_GEMM_OUTPUT_LATTICE_CRT_SPARSE_LOW_BYTE = 3,
    RGSAFEMATH_EXACT_GEMM_SPARSE_PANEL = 4
};
int32_t rgsafemath_exact_gemm(
    const double *a, const double *b,
    size_t m, size_t k, size_t n, uint32_t backend, double *out);
int32_t rgsafemath_exact_gemm_cm(
    const double *a, const double *b,
    size_t m, size_t k, size_t n, uint32_t backend, double *out);

/* Center modes for rgsafemath_centered_crt_gemm_i64. All six return the
 * same integer product. They differ only in the proved radius. */
enum {
    RGSAFEMATH_CENTER_ZERO = 0,
    RGSAFEMATH_CENTER_FP32 = 1,
    RGSAFEMATH_CENTER_FP64 = 2,
    RGSAFEMATH_CENTER_MEAN = 3,
    RGSAFEMATH_CENTER_MEAN_FP32 = 4,
    RGSAFEMATH_CENTER_MEAN_FP64 = 5
};
/* Exact i128 product, split as signed high limb and unsigned low limb.
 * out_moduli receives the residue-pass count. */
int32_t rgsafemath_centered_crt_gemm_i64(
    const int64_t *a, const int64_t *b,
    size_t m, size_t k, size_t n, uint32_t mode,
    int64_t *out_hi, uint64_t *out_lo, size_t *out_moduli);

/* Channel-major uint8 residues. Null out_packed and out_moduli query
 * *out_nmod, *out_lattice_exp, and *out_covered. A short buffer returns
 * RGSAFEMATH_ERR_SHAPE after those fields are written. */
int32_t rgsafemath_output_lattice_pack_residues(
    const double *a, const double *b,
    size_t m, size_t k, size_t n, int32_t use_sparse_low_byte,
    uint8_t *out_packed, size_t packed_cap,
    uint16_t *out_moduli, size_t moduli_cap,
    size_t *out_nmod, int32_t *out_lattice_exp, int32_t *out_covered);
/* acc[i] = (acc[i] + rhs[i]) mod modulus. Modulus 256 wraps in a byte.
 * With any other modulus, both bytes must be below it, as packed residues are. */
void rgsafemath_output_lattice_mod_add_inplace(
    uint8_t *acc, const uint8_t *rhs, size_t n, uint16_t modulus);
/* One nearest-even rounding after residues have been reduced. */
int32_t rgsafemath_output_lattice_finalize_from_residues(
    const uint16_t *moduli, size_t nmod, const uint8_t *packed,
    size_t m, size_t n, int32_t lattice_exp, double *out);

/* Sharp Loewner posterior bounds for q = m_rhs - 1 queries.
 * out_unfinished_mask may be NULL. When set, it receives q bytes under
 * (tau_mu, tau_var): 1 if that query is still unfinished. */
int32_t rgsafemath_goal_cert_gp_posterior(
    const double *k_mat, const double *b_mat, const double *x_mat,
    const double *noise_floor, const double *k_star_diag,
    size_t n, size_t m_rhs, double tau_mu, double tau_var,
    double *out_mean_center, double *out_mean_half_width,
    double *out_var_lo, double *out_var_hi, double *out_var_width,
    uint8_t *out_unfinished_mask);
int32_t rgsafemath_goal_cert_gp_posterior_cm(
    const double *k_mat, const double *b_mat, const double *x_mat,
    const double *noise_floor, const double *k_star_diag,
    size_t n, size_t m_rhs, double tau_mu, double tau_var,
    double *out_mean_center, double *out_mean_half_width,
    double *out_var_lo, double *out_var_hi, double *out_var_width,
    uint8_t *out_unfinished_mask);
/* Goal-certified PCG. A bad coarse pivot returns RGSAFEMATH_ERR_PIVOT. */
int32_t rgsafemath_goal_cert_pcg_refine(
    const double *k_mat, const double *sigma2, const double *l_mat,
    const double *b_mat, const double *k_star_star,
    double tau_mu, double tau_var, size_t max_rounds,
    size_t n, size_t m_rhs,
    double *out_mean_center, double *out_mean_half_width,
    double *out_var_lo, double *out_var_hi, double *out_var_width,
    size_t *out_rounds_used, size_t *out_column_updates, int32_t *out_converged);
int32_t rgsafemath_goal_cert_pcg_refine_cm(
    const double *k_mat, const double *sigma2, const double *l_mat,
    const double *b_mat, const double *k_star_star,
    double tau_mu, double tau_var, size_t max_rounds,
    size_t n, size_t m_rhs,
    double *out_mean_center, double *out_mean_half_width,
    double *out_var_lo, double *out_var_hi, double *out_var_width,
    size_t *out_rounds_used, size_t *out_column_updates, int32_t *out_converged);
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
int32_t rgsafemath_ozaki2_gemm_cm(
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

/* Elementary and special functions. They call no libm and return the same bits on every
 * architecture.
 *
 * Largest errors found by a random search, in ULP. These are measurements, not proved
 * bounds. docs/orgmode/reference/kernels.org describes the search.
 *   ln 0.501, ln1p 0.501, log2 0.501, log10 0.501, exp 0.502, expm1 0.502, atan 0.501,
 *   half_minus_atan_over_pi 0.501, erfcx 0.510, erfcx_deriv 0.503, erfc 0.511, erf 0.505,
 *   lambert_w0 0.519, lambert_wm1 0.509, phi1 0.519, phi2 0.508,
 *   sinpi 0.511, cospi 0.511, sinhc_pair 0.514 and 0.510, log1mexp 0.502,
 *   sin 0.52, cos 0.52, tan 0.501, sinh 0.502, cosh 0.502, tanh 0.501, asinh 0.501,
 *   acosh 0.501, atanh 0.501, pow 0.501, hypot 0.501, cbrt 0.501.
 *
 * log_add_exp and log_sinh_positive reach 0.501 away from their zeros. Next to a zero
 * their relative error has no bound. log_sum_exp rounds several times and can be off by a
 * few ULP. */
double rgsafemath_ln_certified(double x);
/* Optional logarithm. Same special values as rgsafemath_ln_certified.
 * The series stops after the eighth power.
 * ln_fast stays within 1 ULP of ln_certified. */
double rgsafemath_ln_fast(double x);
double rgsafemath_ln1p_certified(double t);
double rgsafemath_log2_certified(double x);
double rgsafemath_log10_certified(double x);
double rgsafemath_exp_certified(double x);
double rgsafemath_expm1_certified(double x);
double rgsafemath_atan_certified(double x);
double rgsafemath_asin_certified(double x);
double rgsafemath_acos_certified(double x);
double rgsafemath_atan2_certified(double y, double x);

/* The proper rotation R that brings the rows b_i R closest to the rows a_i, from the covariance
   h[3 j + k] = sum_i a_i[j] b_i[k] of two centered frames. Both matrices are row by row. lambda,
   when not null, is the trace of h R. A zero matrix gives the identity, and an entry that is not
   finite makes the output NaN. */
int32_t rgsafemath_frame_kabsch_rotation(const double *h, double *rotation, double *lambda);
double rgsafemath_half_minus_atan_over_pi(double t);
double rgsafemath_one_minus_sum(const double *probs, size_t n);

double rgsafemath_erfcx_certified(double x);
/* d/dx erfcx(x) = 2*x*erfcx(x) - 2/sqrt(pi), without the cancellation of these terms. */
double rgsafemath_erfcx_deriv_certified(double x);
double rgsafemath_erfc_certified(double x);
double rgsafemath_erf_certified(double x);
double rgsafemath_lambert_w0_certified(double z);
double rgsafemath_lambert_wm1_certified(double z);
double rgsafemath_phi1_certified(double x);
double rgsafemath_phi2_certified(double x);
double rgsafemath_sinpi_certified(double x);
double rgsafemath_cospi_certified(double x);
void rgsafemath_sincospi(double x, double *s_out, double *c_out);
void rgsafemath_sinhc_pair(double x, double *sinhc_out, double *e_out);

/* Circular functions of an angle in radians, over the full range of binary64. For a
 * multiple of pi, rgsafemath_sinpi_certified and rgsafemath_cospi_certified take the
 * factor itself, and have exact zeros. */
double rgsafemath_sin_certified(double x);
double rgsafemath_cos_certified(double x);
double rgsafemath_tan_certified(double x);
/* sin(x) and cos(x) from one argument reduction. A null pointer is skipped. Nothing is
 * written if both pointers are the same. */
void rgsafemath_sincos(double x, double *s_out, double *c_out);

/* Hyperbolic functions and their inverses. acosh is NaN below 1. atanh is infinite at -1
 * and 1, and NaN beyond. */
double rgsafemath_sinh_certified(double x);
double rgsafemath_cosh_certified(double x);
double rgsafemath_tanh_certified(double x);
/* sinh(x) and cosh(x) from one exponential, with the pointer rules of rgsafemath_sincos. */
void rgsafemath_sinhcosh(double x, double *s_out, double *c_out);
double rgsafemath_asinh_certified(double x);
double rgsafemath_acosh_certified(double x);
double rgsafemath_atanh_certified(double x);

/* x^y with the special cases of C99, sqrt(x^2 + y^2) without overflow or underflow on the
 * way, and the cube root. */
double rgsafemath_pow_certified(double x, double y);
double rgsafemath_hypot_certified(double x, double y);
double rgsafemath_cbrt_certified(double x);

double rgsafemath_log_add_exp_certified(double a, double b);
double rgsafemath_log_sum_exp_certified(const double *xs, size_t n);

/* Functions behind error bars and tests, from the same kernels. Largest errors found:
 *   ln_gamma 0.506 ULP. Below x = -2, where it has two zeros between any two poles, an
 *   absolute error of 1.1e-19 comes on top.
 *   normal_cdf and normal_sf 0.511 ULP, normal_pdf 0.502 ULP, normal_quantile and
 *   normal_isf 0.508 ULP.
 *   ln_beta 0.501 ULP. It vanishes on a curve through (1, 1). Next to it an absolute error
 *   of 8.5e-22 comes on top.
 *   beta_inc, beta_quantile, student_t_sf and student_t_cdf 0.501 ULP, gamma_inc and
 *   student_t_quantile 0.502 ULP. */

/* ln|Gamma(x)| for every real x, infinite at 0 and at the negative integers. */
double rgsafemath_ln_gamma_certified(double x);

/* Standard normal distribution: the probability below x, the one above x, and the density. */
double rgsafemath_normal_cdf_certified(double x);
double rgsafemath_normal_sf_certified(double x);
double rgsafemath_normal_pdf_certified(double x);

/* The x with probability p below it, and the x with probability q above it. Pass a small
 * tail probability to the function of its side: 1 - q has fewer digits. */
double rgsafemath_normal_quantile_certified(double p);
double rgsafemath_normal_isf_certified(double q);

/* ln B(a, b) for a, b >= 0. It is infinite where an argument is 0, minus infinity where the
 * larger one is infinite, and NaN for a negative argument. */
double rgsafemath_ln_beta_certified(double a, double b);

/* Both tails of the regularized incomplete beta function for 0 < a, b <= 2^900 and
 * y = 1 - x: I_x(a, b) goes to lower, and 1 - I_x(a, b) = I_y(b, a) to upper. Each tail
 * keeps its digits however small it is. The smaller one of x and y counts as exact, so a
 * caller that knows a small 1 - x passes it as y. Arguments outside of the domain give NaN.
 * A null pointer is skipped. Nothing is written if both pointers are the same. */
void rgsafemath_beta_inc_certified(
    double a, double b, double x, double y, double *lower, double *upper);

/* Quantile of the beta distribution for 0 < a, b <= 2^900 and q = 1 - p: the x with
 * I_x(a, b) = p goes to x, and 1 - x to y. Each of the two keeps its digits however small it
 * is. The smaller one of p and q counts as exact, so a caller with a small probability above x
 * passes it as q. Arguments outside of the domain give NaN. A null pointer is skipped. Nothing
 * is written if both pointers are the same. */
void rgsafemath_beta_quantile_certified(
    double a, double b, double p, double q, double *x, double *y);

/* Both tails of the regularized incomplete gamma function for 0 < a <= 2^900 and x >= 0:
 * P(a, x), the integral of t^(a - 1) exp(-t) / Gamma(a) from 0 to x, goes to lower, and
 * Q(a, x) = 1 - P(a, x) to upper. Each tail keeps its digits however small it is. A
 * chi-squared variable with nu degrees of freedom exceeds t with the probability
 * Q(nu / 2, t / 2). Arguments outside of the domain give NaN. A null pointer is skipped.
 * Nothing is written if both pointers are the same. */
void rgsafemath_gamma_inc_certified(double a, double x, double *lower, double *upper);

/* Student t distribution with a real number nu > 0 of degrees of freedom: the probability
 * above t, the one below t, and the t with probability p below it. An infinite nu is the
 * normal distribution. Arguments outside of the domain give NaN. */
double rgsafemath_student_t_sf_certified(double t, double nu);
double rgsafemath_student_t_cdf_certified(double t, double nu);
double rgsafemath_student_t_quantile_certified(double p, double nu);

/* Batched SIMD slice entry points (v0.4.0, AVX-512F / AVX2+FMA runtime dispatch).
 * rgsafemath_ln_slice returns the bits of rgsafemath_ln_certified. */
int32_t rgsafemath_exp_slice(const double *xs, double *out, size_t n);
int32_t rgsafemath_expm1_slice(const double *xs, double *out, size_t n);
int32_t rgsafemath_expm1_slice_parallel(const double *xs, double *out, size_t n);
int32_t rgsafemath_ln_slice(const double *xs, double *out, size_t n);
int32_t rgsafemath_ln1p_slice(const double *xs, double *out, size_t n);
int32_t rgsafemath_ln1p_slice_parallel(const double *xs, double *out, size_t n);
int32_t rgsafemath_atan_slice(const double *xs, double *out, size_t n);
int32_t rgsafemath_atan_slice_parallel(const double *xs, double *out, size_t n);
int32_t rgsafemath_atan2_slice(const double *ys, const double *xs, double *out, size_t n);
int32_t rgsafemath_atan2_slice_parallel(const double *ys, const double *xs, double *out, size_t n);
int32_t rgsafemath_asin_slice(const double *xs, double *out, size_t n);
int32_t rgsafemath_asin_slice_parallel(const double *xs, double *out, size_t n);
int32_t rgsafemath_acos_slice(const double *xs, double *out, size_t n);
int32_t rgsafemath_acos_slice_parallel(const double *xs, double *out, size_t n);
int32_t rgsafemath_erf_slice(const double *xs, double *out, size_t n);
int32_t rgsafemath_erf_slice_parallel(const double *xs, double *out, size_t n);
int32_t rgsafemath_erfc_slice(const double *xs, double *out, size_t n);
int32_t rgsafemath_erfc_slice_parallel(const double *xs, double *out, size_t n);
/* rgsafemath_ln_fast_slice returns the bits of rgsafemath_ln_fast. */
int32_t rgsafemath_ln_fast_slice(const double *xs, double *out, size_t n);
int32_t rgsafemath_erfcx_slice(const double *xs, double *out, size_t n);
int32_t rgsafemath_erfcx_deriv_certified_slice(const double *xs, double *out, size_t n);
/* The same derivative, given ys[i] = erfcx(xs[i]). Below x = 10 it is 2*x*y - 2/sqrt(pi),
 * where the rounding error of y grows to about 2e-14 of the result. From x = 10 on it is
 * an asymptotic series that does not read y. */
int32_t rgsafemath_erfcx_deriv_slice(
    const double *xs, const double *ys, double *out, size_t n);
int32_t rgsafemath_phi1_slice(const double *xs, double *out, size_t n);
int32_t rgsafemath_phi2_slice(const double *xs, double *out, size_t n);
int32_t rgsafemath_sinpi_slice(const double *xs, double *out, size_t n);
int32_t rgsafemath_cospi_slice(const double *xs, double *out, size_t n);
void rgsafemath_sincospi_slice(const double *xs, size_t n, double *s_out, double *c_out);
int32_t rgsafemath_sin_slice(const double *xs, double *out, size_t n);
int32_t rgsafemath_cos_slice(const double *xs, double *out, size_t n);
void rgsafemath_sincos_slice(const double *xs, size_t n, double *s_out, double *c_out);
int32_t rgsafemath_sinh_slice(const double *xs, double *out, size_t n);
int32_t rgsafemath_cosh_slice(const double *xs, double *out, size_t n);
void rgsafemath_sinhcosh_slice(const double *xs, size_t n, double *s_out, double *c_out);
int32_t rgsafemath_tanh_slice(const double *xs, double *out, size_t n);

/* Rank-invariant bit-exact reproducible superaccumulator (v0.3.0, 552 bytes, MPI-safe POD) */
#define RGSAFEMATH_REPRO_LIMBS 67
#define RGSAFEMATH_REPRO_ACC_WIRE_BYTES 552
#define RGSAFEMATH_TRIPLE_LIMBS 100
#define RGSAFEMATH_EXACT_TRIPLE_ACC_WIRE_BYTES 816

typedef struct rgsafemath_repro_acc {
    int64_t bins[RGSAFEMATH_REPRO_LIMBS];
    uint32_t pending;
    uint32_t flags;
    uint64_t nan_bits;
} rgsafemath_repro_acc_t;

typedef struct rgsafemath_exact_triple_acc {
    uint64_t words[RGSAFEMATH_TRIPLE_LIMBS];
    uint32_t flags;
    uint32_t reserved;
    uint64_t nan_bits;
} rgsafemath_exact_triple_acc_t;

rgsafemath_repro_acc_t rgsafemath_repro_acc_init(void);
void rgsafemath_repro_acc_add(rgsafemath_repro_acc_t *acc, double x);
void rgsafemath_repro_acc_add_slice(rgsafemath_repro_acc_t *acc, const double *xs, size_t n);
void rgsafemath_repro_acc_add_prod(rgsafemath_repro_acc_t *acc, double a, double b);
void rgsafemath_repro_acc_add_prod3(rgsafemath_repro_acc_t *acc, double a, double b, double c);
void rgsafemath_repro_acc_merge(rgsafemath_repro_acc_t *dst, const rgsafemath_repro_acc_t *other);
double rgsafemath_repro_acc_finalize(const rgsafemath_repro_acc_t *acc);
int32_t rgsafemath_repro_acc_to_bytes(const rgsafemath_repro_acc_t *acc, uint8_t *out);
int32_t rgsafemath_repro_acc_from_bytes(const uint8_t *bytes, rgsafemath_repro_acc_t *out);
rgsafemath_exact_triple_acc_t rgsafemath_exact_triple_acc_init(void);
void rgsafemath_exact_triple_acc_add(rgsafemath_exact_triple_acc_t *acc, double x);
void rgsafemath_exact_triple_acc_add_prod(rgsafemath_exact_triple_acc_t *acc, double a, double b);
void rgsafemath_exact_triple_acc_add_prod3(
    rgsafemath_exact_triple_acc_t *acc, double a, double b, double c);
void rgsafemath_exact_triple_acc_merge(
    rgsafemath_exact_triple_acc_t *dst, const rgsafemath_exact_triple_acc_t *other);
double rgsafemath_exact_triple_acc_finalize(const rgsafemath_exact_triple_acc_t *acc);
int32_t rgsafemath_exact_triple_acc_to_bytes(
    const rgsafemath_exact_triple_acc_t *acc, uint8_t *out);
int32_t rgsafemath_exact_triple_acc_from_bytes(
    const uint8_t *bytes, rgsafemath_exact_triple_acc_t *out);
double rgsafemath_exact_dot3(const double *a, const double *b, const double *c, size_t n);
double rgsafemath_repro_sum(const double *xs, size_t n);
double rgsafemath_repro_dot(const double *x, const double *y, size_t n);
/* out[j] is rgsafemath_repro_sum of column j of a matrix that is stored row by row. */
int32_t rgsafemath_repro_sum_columns(
    const double *xs, size_t rows, size_t columns, double *out);

/* Sums whose terms lie in several processes or threads. Each of them adds up its own terms and
 * gets three numbers: the exact sum of these terms lies within `bound` of `high + low`. An
 * infinity or a NaN in `high` is the sum itself. */
typedef struct rgsafemath_partial {
    double high;
    double low;
    double bound;
} rgsafemath_partial_t;

rgsafemath_partial_t rgsafemath_partial_sum(const double *xs, size_t n);
rgsafemath_partial_t rgsafemath_partial_dot(const double *x, const double *y, size_t n);
rgsafemath_partial_t rgsafemath_partial_sum_f16(const uint16_t *bits, size_t n);
rgsafemath_partial_t rgsafemath_partial_sum_bf16(const uint16_t *bits, size_t n);
/* sums[k] becomes the sum of the terms of sums[k] and others[k]. The order makes no difference,
 * and the arrays need no alignment. */
void rgsafemath_partial_merge(
    rgsafemath_partial_t *sums, const rgsafemath_partial_t *others, size_t count);
/* out[k] becomes the exact sum, rounded once, with the bits of rgsafemath_repro_sum or
 * rgsafemath_repro_dot over all terms. In rare cases the bound leaves the last bit open, or it is
 * a zero whose sign is open. Then out[k] is a NaN, and k is among the *n_open entries of `open`,
 * which has room for `count` of them. */
int32_t rgsafemath_partial_round(
    const rgsafemath_partial_t *sums, size_t count, double *out, size_t *open, size_t *n_open);

/* The exact sum of some terms as integers. For the terms of up to 2^31 processes together, add
 * the integers at each place. No sum is open. */
#define RGSAFEMATH_SUM_DIGITS 139
void rgsafemath_sum_digits(const double *xs, size_t n, int64_t *digits);
void rgsafemath_dot_digits(const double *x, const double *y, size_t n, int64_t *digits);
double rgsafemath_round_digits(const int64_t *digits);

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

/* Kahan Mindless.pdf & SIAM SISC/SIMAX Numerical Safety Primitives */
double rgsafemath_blue_norm2(const double *x, size_t n);
/* Certified norm under a chosen schedule.
 * share 0 is serial, 1 is lanes, and 2 is blocks.
 * proof 1 uses Knuth's two-sum inside a block.
 * On the serial dot, proof 1 keeps the previous two-sum tail.
 * proof 2 runs the dominating dot on the calling thread.
 * That dot uses the proved tail.
 * merge 1 merges blocks in a pairwise tree.
 * workers 0 uses the pool.
 * Lane workers stay on 8-lane groups for one or two workers, and on
 * 4-lane groups after that. At most four lane workers run.
 * prefetch 0 to 3 is T0, T1, T2, and non-temporal.
 * A block prefetch warms each cache line of the L1 lead-in.
 * Serial and lanes keep the bits of rgsafemath_blue_norm2. */
double rgsafemath_blue_norm2_with(const double *x, size_t n, uint32_t share, uint32_t proof,
                                  uint32_t merge, uint32_t workers, size_t parallel_from,
                                  size_t block_elems, uint32_t prefetch_bytes, uint32_t prefetch);
/* Certified dot under the schedule codes of rgsafemath_blue_norm2_with.
 * Serial and lanes keep the bits of rgsafemath_dot2. */
double rgsafemath_dot2_with(const double *x, const double *y, size_t n, uint32_t share,
                            uint32_t proof, uint32_t merge, uint32_t workers,
                            size_t parallel_from, size_t block_elems, uint32_t prefetch_bytes,
                            uint32_t prefetch);
/* Certified norm under the codes of rgsafemath_blue_norm2_with and a lane split.
 * lane_split 0 keeps the SIMD groups.
 * lane_split 1 runs the requested lane workers, up to 16. */
double rgsafemath_blue_norm2_split(const double *x, size_t n, uint32_t share, uint32_t proof,
                                   uint32_t merge, uint32_t workers, size_t parallel_from,
                                   size_t block_elems, uint32_t prefetch_bytes, uint32_t prefetch,
                                   uint32_t lane_split);
/* Certified dot under the codes of rgsafemath_blue_norm2_split. */
double rgsafemath_dot2_split(const double *x, const double *y, size_t n, uint32_t share,
                             uint32_t proof, uint32_t merge, uint32_t workers,
                             size_t parallel_from, size_t block_elems, uint32_t prefetch_bytes,
                             uint32_t prefetch, uint32_t lane_split);
/* Certified norm under the codes of rgsafemath_blue_norm2_split.
 * twosum_prefix is the aligned entries on Knuth's two-sum before a proved tail.
 * The default is 256, and 2048 selects the earlier prefix.
 * norm_tail 0 loads one 16-element AVX-512 step per turn.
 * Any other norm_tail loads two steps per turn, which is the default.
 * Serial and lanes keep the bits of rgsafemath_blue_norm2. */
double rgsafemath_blue_norm2_tuned(const double *x, size_t n, uint32_t share, uint32_t proof,
                                   uint32_t merge, uint32_t workers, size_t parallel_from,
                                   size_t block_elems, uint32_t prefetch_bytes, uint32_t prefetch,
                                   uint32_t lane_split, size_t twosum_prefix, uint32_t norm_tail);
/* Certified dot under the codes of rgsafemath_blue_norm2_tuned.
 * The default proof uses the proved tail.
 * A non-default twosum_prefix on that proof is honored.
 * proof 1 keeps the previous two-sum tail on the serial dot.
 * proof 2 runs the dominating dot on the calling thread.
 * That dot uses the proved tail and honors twosum_prefix. */
double rgsafemath_dot2_tuned(const double *x, const double *y, size_t n, uint32_t share,
                             uint32_t proof, uint32_t merge, uint32_t workers,
                             size_t parallel_from, size_t block_elems, uint32_t prefetch_bytes,
                             uint32_t prefetch, uint32_t lane_split, size_t twosum_prefix,
                             uint32_t norm_tail);
/* Certified dot under the codes of rgsafemath_dot2_tuned and a product floor.
 * product_floor 0 is the decremented-magnitude minimum.
 * 1 compares the product and the two factors.
 * 2 keeps a raw minimum and scans when that minimum is zero.
 * 3 is the repaired product step.
 * 4 records a lane whose sum did not keep the product.
 * 5 xors the magnitude bits of the lane step and the product.
 * Any other code selects the repaired step.
 * rgsafemath_dot2_tuned is unchanged.
 * Lane and block shares stay on Knuth's two-sum. */
double rgsafemath_dot2_tuned_floor(
    const double *x, const double *y, size_t n, uint32_t share, uint32_t proof, uint32_t merge,
    uint32_t workers, size_t parallel_from, size_t block_elems, uint32_t prefetch_bytes,
    uint32_t prefetch, uint32_t lane_split, size_t twosum_prefix, uint32_t norm_tail,
    uint32_t product_floor);
/* One pass of both certified norms and dot2. The three results keep those bits.
 * The parallel form merges chunks and can change the bits. */
int32_t rgsafemath_fused_norm_dot(
    const double *x, const double *y, size_t n, double *norm_x, double *norm_y, double *dot);
int32_t rgsafemath_fused_norm_dot_parallel(
    const double *x, const double *y, size_t n, double *norm_x, double *norm_y, double *dot);
/* Returns 1 when the full pages of buf were placed on the calling thread's node.
 * Returns 0 when this host cannot place them. Values are unchanged. */
int32_t rgsafemath_place_local(double *buf, size_t n);
/* Optional plain norm. `rgsafemath_blue_norm2` stays the certified default. */
double rgsafemath_norm2_plain(const double *x, size_t n);
int32_t rgsafemath_blue_norm2_rows(
    const double *data, size_t rows, size_t cols, double *out);
/* Certified dot of each row. `out[r]` matches `rgsafemath_dot2` on that row.
 * `x` and `y` may alias. `out` must not overlap either input. */
int32_t rgsafemath_dot2_rows(
    const double *x, const double *y, size_t rows, size_t cols, double *out);
/* One result per row, or `rows * cols` for log_softmax. `out` must not overlap `data`. */
int32_t rgsafemath_sum2_rows(const double *data, size_t rows, size_t cols, double *out);
int32_t rgsafemath_mean2_rows(const double *data, size_t rows, size_t cols, double *out);
int32_t rgsafemath_log_sum_exp_rows(const double *data, size_t rows, size_t cols, double *out);
int32_t rgsafemath_log_softmax_rows(const double *data, size_t rows, size_t cols, double *out);
int32_t rgsafemath_repro_dot_rows(
    const double *x, const double *y, size_t rows, size_t cols, double *out);
double rgsafemath_angle_rad(const double *x, const double *y, size_t n);
/* Optional angle from plain norms. `rgsafemath_angle_rad` stays the certified default. */
double rgsafemath_angle_rad_plain(const double *x, const double *y, size_t n);
/* Angle and acute angle, each with both input norms.
 * The angle matches rgsafemath_angle_rad.
 * The acute angle matches rgsafemath_acute_angle_rad.
 * Each norm matches rgsafemath_blue_norm2. */
#define RGSAFEMATH_HAS_ANGLE_WITH_NORMS 1
int32_t rgsafemath_angle_rad_with_norms(
    const double *x, const double *y, size_t n, double *angle_out, double *norm_x, double *norm_y);
double rgsafemath_acute_angle_rad(const double *x, const double *y, size_t n);
int32_t rgsafemath_acute_angle_rad_with_norms(
    const double *x, const double *y, size_t n, double *angle_out, double *norm_x, double *norm_y);
int32_t rgsafemath_subspace_angles_rad(
    const double *q_a, const double *q_b, size_t m, size_t pa, size_t pb, double *out_angles);
double rgsafemath_log1mexp(double a);
/* 1 / (1 + exp(-x)) and its logarithm, with their relative precision in both tails. */
double rgsafemath_sigmoid_certified(double x);
double rgsafemath_log_sigmoid_certified(double x);
/* Slices with the bits of the scalar functions. `out` may be the input. */
int32_t rgsafemath_log1mexp_slice(const double *a, double *out, size_t n);
int32_t rgsafemath_sigmoid_slice(const double *xs, double *out, size_t n);
int32_t rgsafemath_log_sigmoid_slice(const double *xs, double *out, size_t n);
double rgsafemath_log_sinh_positive(double x);
double rgsafemath_asinc_certified(double x);
double rgsafemath_asinc_deriv_certified(double x);
double rgsafemath_fast_acc_sum(const double *xs, size_t n);
int8_t rgsafemath_exact_sum_sign(const double *xs, size_t n);
double rgsafemath_fab_sum(const double *xs, size_t n, size_t block_size);
int32_t rgsafemath_welford_variance_pop(
    const double *xs, size_t n, double *out_mean, double *out_var);
/* A matrix with a NaN or an infinity has no equilibration. a, out_dr and out_dc are then all
 * NaN, and the status is RGSAFEMATH_OK. */
int32_t rgsafemath_ruiz_equilibrate(
    double *a, size_t m, size_t n, size_t max_iters, double tol, double *out_dr, double *out_dc);
int32_t rgsafemath_ruiz_equilibrate_cm(
    double *a, size_t m, size_t n, size_t max_iters, double tol, double *out_dr, double *out_dc);
int32_t rgsafemath_solve_quadratic_real(
    double a, double b, double c, double *out_r1, double *out_r2);
double rgsafemath_kahan_triangle_area(double a, double b, double c);
double rgsafemath_comp_horner(const double *coeffs, size_t n_coeffs, double x);
double rgsafemath_comp_clenshaw(const double *coeffs, size_t n, double x, double *err_out);
int32_t rgsafemath_robust_complex_div(
    double ar, double ai, double br, double bi, double *out_re, double *out_im);
int32_t rgsafemath_safe_givens(
    double f, double g, double *out_c, double *out_s, double *out_r);
/* Returns the rank. A column with a NaN or an infinity and every column after it are all NaN, and
 * the rank counts only the columns before them. */
size_t rgsafemath_mgs2_reorthogonalize(double *q, size_t m, size_t k);

/* Certified symmetric GEV refinement and equilibrated SPD iterative refinement.
 * A and B are full symmetric n x n (row-major storage; a symmetric matrix has
 * identical bytes in column-major order). Non-output buffers must not alias
 * output buffers; zero-length buffers may be NULL. Nullable bound/stat pointers
 * may be NULL.
 *
 * Row-major X and r_out: row i is at x[i * m]. */
int32_t rgsafemath_sym_gev_exact_residual(
    const double *a, const double *b, const double *x, const double *lambda,
    size_t n, size_t m, double *r_out);
/* Column-major (_cm) X, B_rhs, and r_out: column k is at x[k * n]. */
int32_t rgsafemath_sym_gev_exact_residual_cm(
    const double *a, const double *b, const double *x, const double *lambda,
    size_t n, size_t m, double *r_out);
int32_t rgsafemath_sym_gev_exact_rayleigh(
    const double *a, const double *b, const double *x, size_t n,
    double *lambda_out, double *xax_out, double *xbx_out);
int32_t rgsafemath_sym_gev_b_orthonormalize_cm(
    const double *b, double *x, size_t n, size_t m, double *orth_err_out);
int32_t rgsafemath_sym_gev_subset_refine_cm(
    const double *a, const double *b, double *x, double *lambda,
    size_t n, size_t m, size_t max_iters, double tol,
    double *out_weyl_bounds, double *out_kato_bounds,
    double *out_max_rel_res, size_t *out_iters);
int32_t rgsafemath_sym_gev_subset_refine_compact_wy_cm(
    const double *a, const double *b, double *x, double *lambda,
    size_t n, size_t m, size_t max_iters, double tol,
    double *out_weyl_bounds, double *out_kato_bounds,
    double *out_max_rel_res, size_t *out_iters);
/* B = blkdiag(S11, S11), n = 2 * nb. l11_cm is column-major L of D_s S11 D_s. */
int32_t rgsafemath_sym_gev_subset_refine_block2_cm(
    const double *a, const double *s11, const double *l11_cm, const double *d_scale,
    double *x, double *lambda, size_t nb, size_t m, size_t max_iters, double tol,
    double *out_weyl_bounds, double *out_kato_bounds,
    double *out_max_rel_res, size_t *out_iters);
int32_t rgsafemath_ogita_aishima_sygev_refine_cm(
    const double *a, const double *b, double *x, double *lambda,
    size_t n, size_t max_iters, double tol,
    double *out_weyl_bounds, double *out_kato_bounds,
    double *out_max_rel_res, size_t *out_iters);
int32_t rgsafemath_spd_solve_refine_cm(
    const double *a, const double *b, double *x,
    size_t n, size_t nrhs, size_t max_iters, double tol,
    double *out_max_bwd_err, size_t *out_iters);

/* Cholesky factor L of A + shift I, from the lower triangle of a symmetric A of order n.
 * Every int32_t order is one of the two constants. */
#define RGSAFEMATH_ORDER_ROW_MAJOR 0
#define RGSAFEMATH_ORDER_COL_MAJOR 1

typedef struct rgsafemath_spd_factor rgsafemath_spd_factor;

/* Uses the first of the shifts for which the factorization completes; n_shifts = 0 is no shift.
 * RGSAFEMATH_ERR_PIVOT: column and value of the pivot that is not finite and positive, for the
 * last shift, are written where these pointers are not null. *out is null after every error. */
int32_t rgsafemath_spd_factor_new(
    const double *a, size_t n, int32_t order, const double *shifts, size_t n_shifts,
    rgsafemath_spd_factor **out, size_t *out_column, double *out_value);

typedef struct {
    size_t blocks_total;
    size_t blocks_ozaki;
    size_t blocks_upgraded;
    size_t moduli_min;
    size_t moduli_max;
} rgsafemath_ozaki_cholesky_stats_t;

int32_t rgsafemath_spd_factor_new_ozaki_adaptive(
    const double *a, size_t n, int32_t order, double shift, double target_rel_tol,
    size_t block_size, rgsafemath_spd_factor **out, rgsafemath_ozaki_cholesky_stats_t *out_stats,
    size_t *out_column, double *out_value);
/* Takes over a factor L that something else has made, such as dpotrf or a GPU, with the shift 0.
 * Only the lower triangle of L is read. A packed one is row-major with n * (n + 1) / 2 entries.
 * RGSAFEMATH_ERR_PIVOT: a diagonal entry is not finite and positive; column and value as above.
 * RGSAFEMATH_ERR_INVALID_ARG: another entry is not finite. */
int32_t rgsafemath_spd_factor_from_lower(
    const double *lower, size_t n, int32_t order,
    rgsafemath_spd_factor **out, size_t *out_column, double *out_value);
int32_t rgsafemath_spd_factor_from_lower_packed(
    const double *lower_packed, size_t n,
    rgsafemath_spd_factor **out, size_t *out_column, double *out_value);
void rgsafemath_spd_factor_free(rgsafemath_spd_factor *factor);
size_t rgsafemath_spd_factor_dim(const rgsafemath_spd_factor *factor);
double rgsafemath_spd_factor_shift(const rgsafemath_spd_factor *factor);
double rgsafemath_spd_factor_log_det(const rgsafemath_spd_factor *factor);
/* Estimate of the condition number in the 1-norm, a lower bound but for rounding errors. */
double rgsafemath_spd_factor_cond_one(const rgsafemath_spd_factor *factor);
/* Upper bound ||L||_1 ||L||_inf of the 2-norm of |L| |L^T|, which scales the errors of L and of
 * its solutions. */
double rgsafemath_spd_factor_abs_product_bound(const rgsafemath_spd_factor *factor);
/* n * n values: L with zeros above the diagonal, and the symmetric inverse of A + shift I. */
int32_t rgsafemath_spd_factor_lower(
    const rgsafemath_spd_factor *factor, double *out, int32_t order);
int32_t rgsafemath_spd_factor_inverse(const rgsafemath_spd_factor *factor, double *out);
/* Solutions of L x = b, L^T x = b and (A + shift I) x = b for nrhs columns. x may be b. A solution
 * that is not finite is RGSAFEMATH_ERR_INVALID_ARG. */
int32_t rgsafemath_spd_factor_forward(
    const rgsafemath_spd_factor *factor, const double *b, double *x, size_t nrhs, int32_t order);
int32_t rgsafemath_spd_factor_backward(
    const rgsafemath_spd_factor *factor, const double *b, double *x, size_t nrhs, int32_t order);
int32_t rgsafemath_spd_factor_solve(
    const rgsafemath_spd_factor *factor, const double *b, double *x, size_t nrhs, int32_t order);
/* Writes 1 when A + shift I is proved to be positive definite. 0 is no statement. */
int32_t rgsafemath_proves_positive_definite(
    const double *a, size_t n, int32_t order, double shift, int32_t *out);

/* Row-major packed lower-triangular Cholesky (`n * (n + 1) / 2` entries), rank-b bordering,
 * and compensated Dot2 packed triangular solves. */
int32_t rgsafemath_spd_packed_len(size_t n, size_t *out_len);
int32_t rgsafemath_spd_factor_new_packed(
    const double *a_packed, size_t n, const double *shifts, size_t n_shifts,
    rgsafemath_spd_factor **out, size_t *out_column, double *out_value);
int32_t rgsafemath_spd_factor_lower_packed(
    const rgsafemath_spd_factor *factor, double *out);
int32_t rgsafemath_spd_factor_border(
    rgsafemath_spd_factor *factor, const double *cross, const double *diag_packed,
    size_t b, int32_t cross_order, size_t *out_column, double *out_value);
int32_t rgsafemath_spd_factor_border_packed_tail(
    rgsafemath_spd_factor *factor, const double *tail,
    size_t b, size_t *out_column, double *out_value);
int32_t rgsafemath_proves_positive_definite_packed(
    const double *a_packed, size_t n, double shift, int32_t *out);
/* Writes 1 when A - diag(floor) is proved strictly positive definite (A > diag(floor)).
 * 0 is no statement. */
int32_t rgsafemath_proves_noise_floor(
    const double *a, size_t n, int32_t order, const double *floor, int32_t *out);
int32_t rgsafemath_proves_noise_floor_packed(
    const double *a_packed, size_t n, const double *floor, int32_t *out);
/* trans: 0 solves L x = b, 1 solves L^T x = b. x may alias b; lower_packed must not overlap x. */
int32_t rgsafemath_packed_trsm_dot2(
    uint32_t trans, const double *lower_packed, size_t n,
    const double *b, double *x, size_t nrhs, int32_t order);

/* Hardware topology (libhwloc / sysfs / CPUID) and online Bayesian exact-GEMM dispatcher */
typedef struct {
    uint32_t source; /* 0 = compile_time, 1 = sysfs, 2 = hwloc */
    uint32_t physical_cores;
    uint32_t logical_cpus;
    uint32_t numa_nodes;
    uint64_t l1d_bytes;
    uint64_t l2_bytes;
    uint64_t l3_bytes;
    uint32_t simd_flags; /* bit0=avx512f, bit1=avx512vnni, bit2=avx2, bit3=fma, bit4=neon, bit5=simd128 */
} rgsafemath_hardware_topology_t;

int32_t rgsafemath_hardware_topology(rgsafemath_hardware_topology_t *out);
void rgsafemath_dispatcher_reset(void);
int32_t rgsafemath_dispatcher_set_policy(int32_t policy, double beta);


/* Optional memory walk for long plain reductions.
 * walk: 0 serial, 1 prefetch, 2 parallel, 3 parallel prefetch,
 * 4 L1-blocked, 5 streaming, 6 parallel streaming.
 * 5 and 6 are the same as 0 and 2, for ordinary memory has no loads that pass
 * the caches.
 * prefetch_from_profile nonzero selects the tuned profile distance.
 * parallel_threshold, chunk_elems and l1_block_elems are in elements.
 * A null opts selects the serial walk. */
typedef struct rgsafemath_walk_options {
    uint32_t walk;
    uint32_t prefetch_bytes;
    uint32_t prefetch_from_profile;
    size_t parallel_threshold;
    size_t chunk_elems;
    size_t l1_block_elems;
} rgsafemath_walk_options_t;

double rgsafemath_norm2_plain_walk(const double *x, size_t n, const rgsafemath_walk_options_t *opts);
double rgsafemath_dot_plain_walk(const double *x, const double *y, size_t n, const rgsafemath_walk_options_t *opts);
double rgsafemath_norm2_plain_masked(const double *x, size_t n);
double rgsafemath_dot_plain_masked(const double *x, const double *y, size_t n);
double rgsafemath_norm2_plain_unguarded3(const double *x);
double rgsafemath_dot_plain_unguarded3(const double *x, const double *y);

/* Storage layout of a grid.
 * order: 0 row-major, 1 Morton, 2 Hilbert, 3 Peano, 4 blocked.
 * vector: 0 scalar, 1 array-of-structures, 2 structure-of-arrays.
 * tile 0 keeps one cell at each Morton, Hilbert, or Peano index.
 * A tile side above 1 on every used axis stores that index as one
 * contiguous brick. Inside the brick the last axis varies fastest. */
typedef struct rgsafemath_grid_layout {
    uint32_t dim;
    uint32_t order;
    uint32_t vector;
    uint64_t extent[3];
    uint64_t tile[3];
} rgsafemath_grid_layout_t;

size_t rgsafemath_grid_scalars(const rgsafemath_grid_layout_t *layout);
int32_t rgsafemath_grid_index(const rgsafemath_grid_layout_t *layout, uint64_t c0, uint64_t c1, uint64_t c2, uint64_t *out);
int32_t rgsafemath_grid_cell(const rgsafemath_grid_layout_t *layout, uint64_t d, uint64_t *out);
int32_t rgsafemath_grid_from_row_major(const rgsafemath_grid_layout_t *layout, const double *src, size_t src_len, double *dst, size_t dst_len);
int32_t rgsafemath_grid_to_row_major(const rgsafemath_grid_layout_t *layout, const double *src, size_t src_len, double *dst, size_t dst_len);
/* Face-neighbor stencil in the layout's storage order.
 * A zero parallel flag uses the default body on one thread.
 * A nonzero parallel flag uses that body on chunks of storage cells.
 * A row-major chunk of 0 grows to about four tasks per thread.
 * A blocked chunk grows to whole lines.
 * Each chunk visits only its own lines and prepared runs.
 * The default body is strided SIMD.
 * A cell curve reads a prepared table built on this call.
 * A curve of bricks reads fixed strides inside each brick.
 * The default row-major strided SIMD body reads its neighbors directly.
 * The bits match the decode body. */
int32_t rgsafemath_grid_stencil(const rgsafemath_grid_layout_t *layout, const double *src, double *dst, size_t len, uint32_t boundary, uint32_t parallel);

/* Options for a face-neighbor stencil.
 * body is 0 decode, 1 strided, 2 strided SIMD, 3 table, 4 table SIMD,
 * 5 runs, 6 pairwise, 7 fused, 8 shift, 9 brick, 10 contiguous centers,
 * or 11 curve brick.
 * Pairwise and fused can change bits.
 * Shift, brick, contiguous centers, and curve brick keep the decode bits.
 * A blocked brick carries the neighboring tile faces.
 * Curve brick requires a Morton, Hilbert, or Peano layout whose tile
 * names a contiguous brick. Any other layout rejects that body.
 * memory is 0 cached, 1 prefetch, or 2 streaming.
 * threads is 0 serial or 1 parallel.
 * chunk_cells is 0 for the default chunk, and a row-major chunk of 0 grows.
 * A blocked chunk grows to whole lines.
 * parallel_threshold is the stored-scalar floor for a parallel call.
 * Zero is no floor. The default floor is 65536 scalars.
 * table is 0 rebuild on every call that needs a table, or 1 reuse.
 * Rebuild is the default.
 * Reuse keeps a four-slot process-wide cache for a grid of at most one million cells.
 * A null opts selects the strided SIMD body on one thread.
 * The caller-owned neighbor table does not use this cache.
 * reserved is the step count. Zero and one run one step.
 * A count from 2 to 64 runs that many steps of the same body.
 * Row-major, blocked, and curve-brick layouts keep those steps in a
 * cache tile of contiguous runs.
 * A larger count is rejected. The default count is zero. */
typedef struct rgsafemath_grid_stencil_options {
    uint32_t body;
    uint32_t memory;
    uint32_t threads;
    uint32_t prefetch_bytes;
    size_t chunk_cells;
    size_t parallel_threshold;
    uint32_t table;
    uint32_t reserved;
} rgsafemath_grid_stencil_options_t;

rgsafemath_grid_stencil_options_t rgsafemath_grid_stencil_options_default(void);
int32_t rgsafemath_grid_stencil_with(const rgsafemath_grid_layout_t *layout, const double *src, double *dst, size_t len, uint32_t boundary, const rgsafemath_grid_stencil_options_t *opts);

/* Prepared face-neighbor table. */
typedef struct rgsafemath_grid_neighbors rgsafemath_grid_neighbors_t;
rgsafemath_grid_neighbors_t *rgsafemath_grid_neighbors_new(const rgsafemath_grid_layout_t *layout, uint32_t boundary);
void rgsafemath_grid_neighbors_free(rgsafemath_grid_neighbors_t *nb);
int32_t rgsafemath_grid_neighbors_stencil(const rgsafemath_grid_neighbors_t *nb, const double *src, double *dst, size_t len, const rgsafemath_grid_stencil_options_t *opts);
/* Optional IEEE 754 binary128 stored as two little-endian limbs.
 * A null opts pointer is the correctly rounded one-thread default.
 * arith: 0 nearest-even, 1 approximate, 2 toward zero.
 * accumulate: 0 plain, 1 compensated, 2 reproducible.
 * block: 0 blocked, 1 unblocked.
 * tier: 0 auto, 1 scalar, 2 SSE2, 3 AVX2, 4 AVX-512, 5 NEON.
 * threads: 0 or 1 runs on the calling thread.
 * prefetch and streaming: nonzero turns those on.
 * share: elements per worker before a split. 0 keeps the built-in floor. */
typedef struct rgsafemath_binary128 {
    uint64_t lo;
    uint64_t hi;
} rgsafemath_binary128_t;

typedef struct rgsafemath_binary128_opts {
    uint32_t arith;
    uint32_t accumulate;
    uint32_t block;
    uint32_t threads;
    uint32_t tier;
    uint32_t prefetch;
    uint32_t streaming;
    uint32_t share;
} rgsafemath_binary128_opts_t;

int32_t rgsafemath_binary128_add(const rgsafemath_binary128_t *a, const rgsafemath_binary128_t *b, rgsafemath_binary128_t *out);
int32_t rgsafemath_binary128_sub(const rgsafemath_binary128_t *a, const rgsafemath_binary128_t *b, rgsafemath_binary128_t *out);
int32_t rgsafemath_binary128_mul(const rgsafemath_binary128_t *a, const rgsafemath_binary128_t *b, rgsafemath_binary128_t *out);
int32_t rgsafemath_binary128_div(const rgsafemath_binary128_t *a, const rgsafemath_binary128_t *b, rgsafemath_binary128_t *out);
int32_t rgsafemath_binary128_sqrt(const rgsafemath_binary128_t *a, rgsafemath_binary128_t *out);
int32_t rgsafemath_binary128_fma(const rgsafemath_binary128_t *a, const rgsafemath_binary128_t *b,
    const rgsafemath_binary128_t *c, rgsafemath_binary128_t *out);
int32_t rgsafemath_binary128_add_slice(const rgsafemath_binary128_t *a, const rgsafemath_binary128_t *b,
    rgsafemath_binary128_t *out, size_t n, const rgsafemath_binary128_opts_t *opts);
int32_t rgsafemath_binary128_sub_slice(const rgsafemath_binary128_t *a, const rgsafemath_binary128_t *b,
    rgsafemath_binary128_t *out, size_t n, const rgsafemath_binary128_opts_t *opts);
int32_t rgsafemath_binary128_mul_slice(const rgsafemath_binary128_t *a, const rgsafemath_binary128_t *b,
    rgsafemath_binary128_t *out, size_t n, const rgsafemath_binary128_opts_t *opts);
int32_t rgsafemath_binary128_div_slice(const rgsafemath_binary128_t *a, const rgsafemath_binary128_t *b,
    rgsafemath_binary128_t *out, size_t n, const rgsafemath_binary128_opts_t *opts);
int32_t rgsafemath_binary128_sqrt_slice(const rgsafemath_binary128_t *a, rgsafemath_binary128_t *out,
    size_t n, const rgsafemath_binary128_opts_t *opts);
int32_t rgsafemath_binary128_fma_slice(const rgsafemath_binary128_t *a, const rgsafemath_binary128_t *b,
    const rgsafemath_binary128_t *c, rgsafemath_binary128_t *out, size_t n,
    const rgsafemath_binary128_opts_t *opts);
int32_t rgsafemath_binary128_sum(const rgsafemath_binary128_t *values, size_t n,
    const rgsafemath_binary128_opts_t *opts, rgsafemath_binary128_t *out);
int32_t rgsafemath_binary128_dot(const rgsafemath_binary128_t *x, const rgsafemath_binary128_t *y,
    size_t n, const rgsafemath_binary128_opts_t *opts, rgsafemath_binary128_t *out);
int32_t rgsafemath_binary128_norm2(const rgsafemath_binary128_t *values, size_t n,
    const rgsafemath_binary128_opts_t *opts, rgsafemath_binary128_t *out);
int32_t rgsafemath_binary128_gemv(const rgsafemath_binary128_t *a, size_t m, size_t k,
    const rgsafemath_binary128_t *x, rgsafemath_binary128_t *y, const rgsafemath_binary128_opts_t *opts);
/* C = A B. A is m by k, B is k by n, and C is m by n, all row-major.
 * The argument order is (a, b, c, m, n, k, opts), and k is the shared dimension.
 * C is overwritten. A null opts pointer is the default. */
int32_t rgsafemath_binary128_gemm(const rgsafemath_binary128_t *a, const rgsafemath_binary128_t *b,
    rgsafemath_binary128_t *c, size_t m, size_t n, size_t k, const rgsafemath_binary128_opts_t *opts);
int32_t rgsafemath_binary128_gemm_ozaki2(const rgsafemath_binary128_t *a, const rgsafemath_binary128_t *b,
    rgsafemath_binary128_t *c, size_t m, size_t n, size_t k, const rgsafemath_binary128_opts_t *opts);
uint32_t rgsafemath_binary128_selected_tier(uint32_t requested);
int32_t rgsafemath_binary128_from_f64(double x, rgsafemath_binary128_t *out);
int32_t rgsafemath_binary128_to_f64(const rgsafemath_binary128_t *x, double *out);
int32_t rgsafemath_binary128_from_f32(float x, rgsafemath_binary128_t *out);
int32_t rgsafemath_binary128_to_f32(const rgsafemath_binary128_t *x, float *out);
int32_t rgsafemath_binary128_from_f16(uint16_t bits, rgsafemath_binary128_t *out);
int32_t rgsafemath_binary128_to_f16(const rgsafemath_binary128_t *x, uint16_t *out);
int32_t rgsafemath_binary128_from_bf16(uint16_t bits, rgsafemath_binary128_t *out);
int32_t rgsafemath_binary128_to_bf16(const rgsafemath_binary128_t *x, uint16_t *out);
int32_t rgsafemath_binary128_from_i64(int64_t x, rgsafemath_binary128_t *out);
int32_t rgsafemath_binary128_to_i64(const rgsafemath_binary128_t *x, int64_t *out);
int32_t rgsafemath_binary128_from_u64(uint64_t x, rgsafemath_binary128_t *out);
int32_t rgsafemath_binary128_to_u64(const rgsafemath_binary128_t *x, uint64_t *out);
int32_t rgsafemath_binary128_from_i128(uint64_t lo, uint64_t hi, rgsafemath_binary128_t *out);
int32_t rgsafemath_binary128_to_i128(const rgsafemath_binary128_t *x, uint64_t *lo, uint64_t *hi);
int32_t rgsafemath_binary128_parse(const char *text, rgsafemath_binary128_t *out);
int32_t rgsafemath_binary128_format_hex(const rgsafemath_binary128_t *x, char *buf, size_t buflen, size_t *out_len);
int32_t rgsafemath_binary128_format_decimal(const rgsafemath_binary128_t *x, char *buf, size_t buflen, size_t *out_len);

/* Conversion only.
 * The compiler type is IEEE binary128, with 113 significand bits.
 * GCC names that type `__float128` on x86 and `_Float128` elsewhere.
 * Clang names `__float128` where that keyword exists.
 * Clang on aarch64 Linux names `long double`, which is binary128 there. */
#if defined(__clang__)
#if defined(__FLOAT128__) && defined(__SIZEOF_FLOAT128__) && \
    __SIZEOF_FLOAT128__ == 16
typedef __float128 rgsafemath_float128_t;
#define RGSAFEMATH_HAS_FLOAT128 1
#elif defined(__aarch64__) && defined(__LDBL_MANT_DIG__) && \
    __LDBL_MANT_DIG__ == 113 && defined(__SIZEOF_LONG_DOUBLE__) && \
    __SIZEOF_LONG_DOUBLE__ == 16
typedef long double rgsafemath_float128_t;
#define RGSAFEMATH_HAS_FLOAT128 1
#endif
#elif defined(__FLT128_MANT_DIG__) && __FLT128_MANT_DIG__ == 113
#if defined(__x86_64__) || defined(__i386__)
typedef __float128 rgsafemath_float128_t;
#else
typedef _Float128 rgsafemath_float128_t;
#endif
#define RGSAFEMATH_HAS_FLOAT128 1
#endif
#if defined(RGSAFEMATH_HAS_FLOAT128)
static inline rgsafemath_binary128_t rgsafemath_binary128_from_float128(rgsafemath_float128_t value) {
    rgsafemath_binary128_t out;
    memcpy(&out, &value, sizeof(out));
#if __BYTE_ORDER__ == __ORDER_BIG_ENDIAN__
    uint64_t swap = out.lo;
    out.lo = out.hi;
    out.hi = swap;
#endif
    return out;
}

static inline rgsafemath_float128_t rgsafemath_binary128_to_float128(rgsafemath_binary128_t value) {
#if __BYTE_ORDER__ == __ORDER_BIG_ENDIAN__
    uint64_t swap = value.lo;
    value.lo = value.hi;
    value.hi = swap;
#endif
    rgsafemath_float128_t out;
    memcpy(&out, &value, sizeof(value));
    return out;
}
#endif

/* Certified Layer-1 numerical primitives & outward matrix residual bounds */
double rgsafemath_division_cutoff_ge(double bound, double divisor);
int32_t rgsafemath_affine_norm_sq_cmp(const double *p, const double *q, const double *h,
    const int32_t *s, double radius, int32_t *out_cmp);
int32_t rgsafemath_exact_weighted_dot(const double *a, const double *b, const double *w,
    size_t n, double *out);
int32_t rgsafemath_logdet_moment_bounds(double trace_lo, double trace_hi, double sq_lo,
    double sq_hi, double rho, double *out_lo, double *out_hi);
int32_t rgsafemath_erfcx_moments_certified(double x, size_t max_order, double *out_lo,
    double *out_hi, uint32_t *out_method);
int32_t rgsafemath_erfcx_gap_certified(double x, double *out_lo, double *out_hi,
    uint32_t *out_method);
int32_t rgsafemath_row_abs_upper_cm(size_t m, size_t k, const double *a, double *row_out);
int32_t rgsafemath_fma_residual_bound_cm(size_t m, size_t k, size_t n, const double *a,
    const double *b, const double *c, const double *row_abs, double *r_out, double *e_out);
int32_t rgsafemath_inverse_residual_bound(size_t n, const double *a, const double *z,
    double *out_r_inf, double *out_z_inf, double *out_inv_error);

typedef struct {
    uint64_t count;
    double w_sum;
    double w_sum2;
    double mean;
    double m2;
} rgsafemath_weighted_welford_t;

typedef struct {
    size_t block_size;
    size_t n_blocks;
    double mean;
    double variance;
    double se;
    double se_uncertainty;
} rgsafemath_blocking_level_t;

typedef struct {
    size_t burn_in;
    size_t n_eff;
    double mean;
    double variance;
    double se;
} rgsafemath_equilibration_t;

int32_t rgsafemath_weighted_welford_stats(const double *xs, const double *ws, size_t n,
    rgsafemath_weighted_welford_t *out);
int32_t rgsafemath_weighted_chan_merge(const rgsafemath_weighted_welford_t *a,
    const rgsafemath_weighted_welford_t *b, rgsafemath_weighted_welford_t *out);
int32_t rgsafemath_flyvbjerg_petersen_blocking(const double *xs, size_t n,
    rgsafemath_blocking_level_t *out_levels, size_t cap, size_t *out_len);
int32_t rgsafemath_flyvbjerg_petersen_weighted_blocking(const double *xs, const double *ws,
    size_t n, rgsafemath_blocking_level_t *out_levels, size_t cap, size_t *out_len);
int32_t rgsafemath_flyvbjerg_petersen_certified_se(const double *xs, size_t n,
    rgsafemath_blocking_level_t *out);
int32_t rgsafemath_suffix_scatter_equilibration(const double *xs, size_t n,
    rgsafemath_equilibration_t *out);
int32_t rgsafemath_mser_equilibration(const double *xs, size_t n, size_t max_discard,
    rgsafemath_equilibration_t *out);
int32_t rgsafemath_l1_distance_certified(const double *x, const double *y, size_t n, double *out);
int32_t rgsafemath_lp_norm_certified(const double *x, size_t n, double p, double *out);
int32_t rgsafemath_lp_distance_certified(const double *x, const double *y, size_t n, double p,
    double *out);

typedef struct {
    uint64_t count;
    double mean_x;
    double mean_y;
    double m2_x;
    double m2_y;
    double c_xy;
} rgsafemath_pebay_cov_t;

double rgsafemath_entropy_bits_certified(const double *weights, size_t n, int32_t miller_madow);
rgsafemath_pebay_cov_t rgsafemath_pebay_cov_init(void);
void rgsafemath_pebay_cov_push(rgsafemath_pebay_cov_t *state, double x, double y);
int32_t rgsafemath_pebay_cov_merge(const rgsafemath_pebay_cov_t *a,
    const rgsafemath_pebay_cov_t *b, rgsafemath_pebay_cov_t *out);
int32_t rgsafemath_pebay_cov_stats(const double *x, const double *y, size_t n,
    rgsafemath_pebay_cov_t *out);
double rgsafemath_pebay_cov_pearson_r(const rgsafemath_pebay_cov_t *state);
double rgsafemath_lag1_autocorr_certified(const double *xs, size_t n);
double rgsafemath_brier_score_certified(const double *probs, const double *outcomes, size_t n);
double rgsafemath_log_loss_certified(const double *probs, const double *outcomes, size_t n,
    double eps);

typedef struct {
    double signed_volume;
    double volume;
    double singular_values[3];
    double condition_number;
    uint32_t rank;
    uint32_t reserved;
} rgsafemath_cell_geometry_t;

typedef struct {
    double h[9];
    double volume;
    double singular_values[3];
    double condition_number;
    uint32_t rank;
    uint32_t reserved;
} rgsafemath_triclinic_cell_t;

double rgsafemath_sin_deg_certified(double deg);
double rgsafemath_cos_deg_certified(double deg);
int32_t rgsafemath_sincos_deg_certified(double deg, double *s_out, double *c_out);
int32_t rgsafemath_cell_geometry_certified(const double *h, double tol,
    rgsafemath_cell_geometry_t *out);
int32_t rgsafemath_triclinic_cell_certified(double a, double b, double c, double alpha_deg,
    double beta_deg, double gamma_deg, rgsafemath_triclinic_cell_t *out);

double rgsafemath_schur_rank1_residual_certified(double diag_orig, const double *c_row, size_t len);
int32_t rgsafemath_schur_rank1_update_certified(
    const double *diag_orig, const double *kernel_col, double *c_mat, double *d2,
    size_t n, size_t stride, size_t step, size_t pivot, double *out_log_gain);
int32_t rgsafemath_dpp_greedy_map_certified(
    const double *kernel, size_t n, int32_t order, size_t max_select, double min_gain,
    size_t *out_selected, double *out_gains, size_t *out_count, double *out_log_det);

typedef struct {
    double res_frob;
    double res_spectral;
    double orth_defect;
    double effective_gap;
    double sin_theta_frob;
    double sin_theta_spectral;
    uint32_t certified;
    uint32_t reserved;
} rgsafemath_cluster_subspace_bound_t;

typedef struct {
    double res_a_frob;
    double res_b_frob;
    double orth_u_frob;
    double orth_v_frob;
    double max_cs_norm_err;
    double pair_angle_bound;
    uint32_t certified;
    uint32_t reserved;
} rgsafemath_gsvd_cert_bound_t;

double rgsafemath_erf_diff_certified(double a, double b);
double rgsafemath_ewald_split_lambda_certified(double alpha, double beta, double r);
int32_t rgsafemath_sym_matrix_exp_certified(
    const double *a, size_t n, double *out_matrix, double *out_eigenvalues,
    double *out_eig_bound, double *out_func_bound);
int32_t rgsafemath_sym_matrix_sqrt_certified(
    const double *a, size_t n, double *out_matrix, double *out_eigenvalues,
    double *out_eig_bound, double *out_func_bound);
int32_t rgsafemath_sym_gev_cluster_subspace_bound(
    const double *a, const double *b, const double *x_cm, const double *lambda,
    size_t n, size_t m, double external_gap, rgsafemath_cluster_subspace_bound_t *out);
int32_t rgsafemath_gsvd_certified_bounds(
    const double *a, const double *b, const double *u_mat, const double *v_mat,
    const double *x_mat, const double *c, const double *s,
    size_t m_a, size_t m_b, size_t n, size_t k, rgsafemath_gsvd_cert_bound_t *out);

/* Subtraction-free dense GTH (I - L)(S - U), symmetric conductance LDL^T,
 * and compensated Dot2 column-major triangular solves.
 * Pass min_pivot = 0.0 for the default pivot floor (2^-960). */
double rgsafemath_equilibrate_pow2(double max_rate);
int32_t rgsafemath_trsm_dot2_cm(
    uint32_t uplo, uint32_t diag_unit, uint32_t trans, uint32_t sub_free,
    const double *a, size_t n, size_t lda, const double *diag_override,
    double *b, size_t nrhs, size_t ldb);
int32_t rgsafemath_gth_eliminate_front(
    double *low, double *up, size_t p, size_t c, size_t cols, size_t out_cols,
    double *pivot, double *next, double min_pivot);
int32_t rgsafemath_gth_sym_eliminate_front(
    double *low, double *up, size_t p, size_t c, size_t cols, size_t out_cols,
    double *pivot, double *next_low, double *next_up, double min_pivot);
int32_t rgsafemath_gth_solve_cm(
    const double *low, size_t p, size_t ld, const double *pivot,
    double *b, size_t nrhs, size_t ldb, uint32_t trans);
int32_t rgsafemath_gth_sym_solve_cm(
    const double *low, size_t p, size_t ld, const double *pivot,
    double *b, size_t nrhs, size_t ldb);

/* General triplet M-matrix (N, u, v), opinion dynamics, certified interval GTH,
 * HRA graph-Laplacian effective resistance, and certified Weiszfeld median. */
int32_t rgsafemath_gth_triplet_solve(
    const double *n_mat, const double *u, const double *v, const double *b,
    size_t n, uint32_t trans, double *out_x);
int32_t rgsafemath_gth_friedkin_johnsen_solve(
    const double *w, const double *anchor, const double *s0,
    size_t n, double *out_x);
int32_t rgsafemath_gth_degroot_stationary(
    const double *w, size_t n, double *out_pi);
int32_t rgsafemath_gth_triplet_interval_certify(
    const double *n_lo, const double *n_hi, const double *u,
    const double *v_lo, const double *v_hi,
    const double *rhs_lo, const double *rhs_hi, size_t n,
    double *out_lo, double *out_hi, double *out_contraction, uint32_t *out_certified);
int32_t rgsafemath_graph_laplacian_effective_resistance(
    const double *conductances, size_t n, size_t s, size_t t, double *out_reff);
int32_t rgsafemath_weiszfeld_geometric_median_certified(
    const double *points, const double *weights, size_t n, size_t d,
    size_t max_iters, double tol, double *out_median, double *out_objective,
    double *out_subgrad_norm, double *out_step_norm, size_t *out_iters,
    uint32_t *out_converged);

/* OCP FP8 E4M3FN / IEEE FP8 E5M2 codecs and adaptive sliced Ozaki GEMM. */
uint8_t rgsafemath_f64_to_fp8_e4m3(double x);
double rgsafemath_fp8_e4m3_to_f64(uint8_t bits);
uint8_t rgsafemath_f64_to_fp8_e5m2(double x);
double rgsafemath_fp8_e5m2_to_f64(uint8_t bits);
size_t rgsafemath_plan_ozaki_fp8_slices(double target_rel_tol, size_t k, int32_t e5m2);
int32_t rgsafemath_ozaki_fp8_e4m3_gemm(
    const double *a, const double *b, size_t m, size_t k, size_t n,
    size_t slices, double *out_val, double *out_bound);
int32_t rgsafemath_ozaki_fp8_e5m2_gemm(
    const double *a, const double *b, size_t m, size_t k, size_t n,
    size_t slices, double *out_val, double *out_bound);

/* Rectangular assignment. A null config, and a zero-initialized config, are the
 * default: minimize, crossover at 98, matching only, reject non-finite entries,
 * fall back when Kuhn-Munkres gives up, and repair a coarse walk.
 * objective: 0 minimize, 1 maximize.
 * solver: 0 crossover, 1 Kuhn-Munkres, 2 shortest paths.
 * crossover_from: 0 means 98. Any other value is that square order.
 * detail: 0 matching, 1 uniqueness, 2 certificate.
 * non_finite: 0 reject, 1 forbid +inf under minimize and -inf under maximize.
 * stall: 0 fall back to shortest paths, 1 refuse.
 * guard: 0 repair, 1 preserve the unguarded walk.
 * costs has rows * columns entries. matched_rows and matched_columns need
 * matched_cap >= min(rows, columns) entries. matched_count and total are required.
 * unique, solver_used, the dual pointers, has_certificate, and non_finite_index
 * may be null. When the smaller side is not empty, a non-null row_duals has rows
 * entries and a non-null column_duals has columns entries. An empty side does not
 * read either dual pointer, and it returns no pairs.
 * Written buffers do not overlap each other or costs.
 * unique receives -1, 0, or 1. solver_used receives 1 or 2. has_certificate
 * receives 1 only when a certificate exists, and only then are the dual buffers
 * written. A unique value of 1 can leave has_certificate at 0.
 * For a maximum, those duals are the duals of the negated costs.
 * A matched sum that is not finite is still status 0.
 * RGSAFEMATH_ERR_SHAPE: the dimension product overflows, or matched_cap is short.
 * RGSAFEMATH_ERR_RANGE: the solver's arithmetic left binary64.
 * RGSAFEMATH_ERR_PIVOT: no matching of the smaller side exists.
 * RGSAFEMATH_ERR_NOT_CONVERGED: Kuhn-Munkres gave up.
 * RGSAFEMATH_ERR_INVALID_ARG: a pointer, an overlap, an enumerator, a refused
 * non-finite entry, or a solver that does not apply. non_finite_index is written
 * only for a refused non-finite entry, and then receives that row-major index. */
#define RGSAFEMATH_ASSIGN_MINIMIZE 0
#define RGSAFEMATH_ASSIGN_MAXIMIZE 1
#define RGSAFEMATH_ASSIGN_CROSSOVER 0
#define RGSAFEMATH_ASSIGN_KUHN_MUNKRES 1
#define RGSAFEMATH_ASSIGN_SHORTEST_PATHS 2
#define RGSAFEMATH_ASSIGN_MATCHING 0
#define RGSAFEMATH_ASSIGN_UNIQUENESS 1
#define RGSAFEMATH_ASSIGN_CERTIFICATE 2
#define RGSAFEMATH_ASSIGN_REJECT 0
#define RGSAFEMATH_ASSIGN_FORBID 1
#define RGSAFEMATH_ASSIGN_FALLBACK 0
#define RGSAFEMATH_ASSIGN_REFUSE 1
#define RGSAFEMATH_ASSIGN_REPAIR 0
#define RGSAFEMATH_ASSIGN_PRESERVE 1

typedef struct rgsafemath_assignment_config {
    int32_t objective;
    int32_t solver;
    uint32_t crossover_from;
    int32_t detail;
    int32_t non_finite;
    int32_t stall;
    int32_t guard;
} rgsafemath_assignment_config_t;

int32_t rgsafemath_solve_assignment(
    const double *costs, size_t rows, size_t columns,
    const rgsafemath_assignment_config_t *config, size_t *matched_rows,
    size_t *matched_columns, size_t matched_cap, size_t *matched_count, double *total,
    int32_t *unique, int32_t *solver_used, double *row_duals, double *column_duals,
    int32_t *has_certificate, size_t *non_finite_index);

#ifdef __cplusplus
}
#endif

#endif /* RGSAFEMATH_H */
