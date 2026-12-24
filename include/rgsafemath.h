/* MIT License -- Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org> */
#ifndef RGSAFEMATH_H
#define RGSAFEMATH_H

#include "rgsafemath_version.h"

#include <stddef.h>
#include <stdint.h>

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
rgsafemath_ordered_t *rgsafemath_ordered_new(uint64_t stream, uint64_t length, uint8_t operation);
void rgsafemath_ordered_free(rgsafemath_ordered_t *state);
int32_t rgsafemath_ordered_push_bits(rgsafemath_ordered_t *state, uint64_t index, uint64_t bits);
int32_t rgsafemath_ordered_push_span_bits(rgsafemath_ordered_t *state, uint64_t start, const uint64_t *bits, size_t n);
int32_t rgsafemath_ordered_merge(rgsafemath_ordered_t *state, const rgsafemath_ordered_t *other);
int32_t rgsafemath_ordered_finish_bits(const rgsafemath_ordered_t *state, uint64_t *bits);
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
/* acc[i] = (acc[i] + rhs[i]) mod modulus. Modulus 256 wraps in a byte. */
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
 *   ln 0.501, ln1p 0.501, exp 0.502, expm1 0.502, atan 0.501,
 *   half_minus_atan_over_pi 0.501, erfcx 0.510, erfc 0.511, erf 0.505,
 *   lambert_w0 0.519, lambert_wm1 0.509, phi1 0.519, phi2 0.508,
 *   sinpi 0.511, cospi 0.511, sinhc_pair 0.514 and 0.510, log1mexp 0.502.
 *
 * log_add_exp and log_sinh_positive reach 0.501 away from their zeros. Next to a zero
 * their relative error has no bound. log_sum_exp rounds several times and can be off by a
 * few ULP. */
double rgsafemath_ln_certified(double x);
double rgsafemath_ln1p_certified(double t);
double rgsafemath_exp_certified(double x);
double rgsafemath_expm1_certified(double x);
double rgsafemath_atan_certified(double x);
double rgsafemath_half_minus_atan_over_pi(double t);
double rgsafemath_one_minus_sum(const double *probs, size_t n);

double rgsafemath_erfcx_certified(double x);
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
double rgsafemath_log_add_exp_certified(double a, double b);
double rgsafemath_log_sum_exp_certified(const double *xs, size_t n);

/* Functions behind error bars and tests, from the same kernels. Largest errors found
 * by `cargo +1.89.0 test -p rgsafemath-core --test statistics_oracle --release --
 * values_stay_within_the_stated_errors`:
 *   ln_gamma 0.506 ULP. Below x = -2, where it has two zeros between any two poles, an
 *   absolute error of 1.1e-19 comes on top.
 *   normal_cdf and normal_sf 0.511 ULP, normal_pdf 0.502 ULP, normal_quantile and
 *   normal_isf 0.508 ULP.
 *   ln_beta 0.4998984824292378 ULP, plus an absolute error of 5.1341027811617788e-22
 *   on a result smaller than 1e-6.
 *   beta_inc 19.7015816754290647 ULP, plus an absolute error of 4.8569107175459381e-22
 *   on a tail smaller than 1e-6.
 *   student_t_sf and student_t_cdf 0.7061146787012031 ULP.
 *   student_t_quantile 5.8906022012233734 ULP. */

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

/* ln B(a, b) for nonnegative arguments. Infinite at 0, minus infinity when the larger
 * argument is infinite, and NaN for a negative argument. */
double rgsafemath_ln_beta_certified(double a, double b);

/* Both tails (I_x(a, b), I_y(b, a)) for a > 0, b > 0 and x, y in [0, 1]. y is 1 - x.
 * A null pointer is skipped. The pointers are not written when they alias. */
void rgsafemath_beta_inc_certified(
    double a, double b, double x, double y, double *lower, double *upper);

/* Student t distribution with nu > 0 real degrees of freedom. The survival function,
 * the distribution function, and the quantile. NaN outside that domain. */
double rgsafemath_student_t_sf_certified(double t, double nu);
double rgsafemath_student_t_cdf_certified(double t, double nu);
double rgsafemath_student_t_quantile_certified(double p, double nu);

/* Batched SIMD slice entry points (v0.4.0, AVX-512F / AVX2+FMA runtime dispatch) */
int32_t rgsafemath_exp_slice(const double *xs, double *out, size_t n);
int32_t rgsafemath_erfcx_slice(const double *xs, double *out, size_t n);
/* d/dx erfcx(x) at xs, given ys[i] = erfcx(xs[i]). Below x = 10 it is 2*x*y - 2/sqrt(pi),
 * where the rounding error of y grows to about 2e-14 of the result. From x = 10 on it is
 * an asymptotic series that does not read y. */
int32_t rgsafemath_erfcx_deriv_slice(
    const double *xs, const double *ys, double *out, size_t n);
int32_t rgsafemath_phi1_slice(const double *xs, double *out, size_t n);
int32_t rgsafemath_phi2_slice(const double *xs, double *out, size_t n);
int32_t rgsafemath_sinpi_slice(const double *xs, double *out, size_t n);
int32_t rgsafemath_cospi_slice(const double *xs, double *out, size_t n);
void rgsafemath_sincospi_slice(const double *xs, size_t n, double *s_out, double *c_out);

/* Rank-invariant bit-exact reproducible superaccumulator (v0.3.0, 552 bytes, MPI-safe POD) */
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

/* Kahan Mindless.pdf & SIAM SISC/SIMAX Numerical Safety Primitives */
double rgsafemath_blue_norm2(const double *x, size_t n);
int32_t rgsafemath_blue_norm2_rows(
    const double *data, size_t rows, size_t cols, double *out);
double rgsafemath_angle_rad(const double *x, const double *y, size_t n);
double rgsafemath_acute_angle_rad(const double *x, const double *y, size_t n);
int32_t rgsafemath_subspace_angles_rad(
    const double *q_a, const double *q_b, size_t m, size_t pa, size_t pb, double *out_angles);
double rgsafemath_log1mexp(double a);
double rgsafemath_log_sinh_positive(double x);
double rgsafemath_asinc_certified(double x);
double rgsafemath_asinc_deriv_certified(double x);
double rgsafemath_fast_acc_sum(const double *xs, size_t n);
int8_t rgsafemath_exact_sum_sign(const double *xs, size_t n);
double rgsafemath_fab_sum(const double *xs, size_t n, size_t block_size);
int32_t rgsafemath_welford_variance_pop(
    const double *xs, size_t n, double *out_mean, double *out_var);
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

/* Lower Cholesky factor of a shifted symmetric matrix.
 * Order is RGSAFEMATH_ORDER_ROW_MAJOR (0) or RGSAFEMATH_ORDER_COL_MAJOR (1).
 * Only the lower triangle is read. A null out-parameter is skipped.
 * Counts are signed: a negative count is RGSAFEMATH_ERR_INVALID_ARG, and a
 * product that does not fit is RGSAFEMATH_ERR_SHAPE. A null pointer with a
 * positive count is RGSAFEMATH_ERR_INVALID_ARG.
 * On RGSAFEMATH_ERR_PIVOT the pivot column, the Schur value, and the bound
 * are written when those pointers are non-null. The handle is null on failure.
 * forward and backward solve L Y = B and L^T X = Y for nrhs columns. */
#define RGSAFEMATH_ORDER_ROW_MAJOR 0
#define RGSAFEMATH_ORDER_COL_MAJOR 1

typedef struct rgsafemath_spd_factor rgsafemath_spd_factor;

int32_t rgsafemath_spd_factor_new(
    const double *a, ptrdiff_t n, int32_t order, rgsafemath_spd_factor **out,
    size_t *out_pivot, double *out_value, double *out_bound);
int32_t rgsafemath_spd_factor_new_shift(
    const double *a, ptrdiff_t n, int32_t order, double shift, rgsafemath_spd_factor **out,
    size_t *out_pivot, double *out_value, double *out_bound);
int32_t rgsafemath_spd_factor_new_shifts(
    const double *a, ptrdiff_t n, int32_t order, const double *shifts, ptrdiff_t n_shifts,
    rgsafemath_spd_factor **out, double *out_shift,
    size_t *out_pivot, double *out_value, double *out_bound);
int32_t rgsafemath_spd_factor_new_equilibrated(
    const double *a, ptrdiff_t n, int32_t order, double shift, ptrdiff_t max_iters, double tol,
    rgsafemath_spd_factor **out, size_t *out_pivot, double *out_value, double *out_bound);
int32_t rgsafemath_spd_factor_new_into(
    double *a, ptrdiff_t n, int32_t order, rgsafemath_spd_factor **out,
    size_t *out_pivot, double *out_value, double *out_bound);
void rgsafemath_spd_factor_free(rgsafemath_spd_factor *factor);
size_t rgsafemath_spd_factor_dim(const rgsafemath_spd_factor *factor);
int32_t rgsafemath_spd_factor_order(const rgsafemath_spd_factor *factor);
double rgsafemath_spd_factor_shift(const rgsafemath_spd_factor *factor);
int32_t rgsafemath_spd_factor_scale(
    const rgsafemath_spd_factor *factor, double *out, int32_t *out_present);
int32_t rgsafemath_spd_factor_lower(const rgsafemath_spd_factor *factor, double *out);
int32_t rgsafemath_spd_factor_forward(
    const rgsafemath_spd_factor *factor, const double *b, double *y, ptrdiff_t nrhs, int32_t order);
int32_t rgsafemath_spd_factor_backward(
    const rgsafemath_spd_factor *factor, const double *y, double *x, ptrdiff_t nrhs, int32_t order);
int32_t rgsafemath_spd_factor_solve(
    const rgsafemath_spd_factor *factor, const double *b, double *x, ptrdiff_t nrhs, int32_t order);
double rgsafemath_spd_factor_log_det(const rgsafemath_spd_factor *factor);
int32_t rgsafemath_spd_factor_inverse(
    const rgsafemath_spd_factor *factor, double *out, int32_t order);
int32_t rgsafemath_spd_factor_cond_one(const rgsafemath_spd_factor *factor, double *out);
int32_t rgsafemath_spd_factor_proved(const rgsafemath_spd_factor *factor, int32_t *out);
int32_t rgsafemath_spd_factor_lambda_min_lower(
    const rgsafemath_spd_factor *factor, double *out, int32_t *out_present);

/* Hardware topology (libhwloc / sysfs / CPUID) and online Bayesian exact-GEMM dispatcher */
typedef struct {
    uint32_t source; /* 0 = compile_time, 1 = sysfs, 2 = hwloc */
    uint32_t physical_cores;
    uint32_t logical_cpus;
    uint32_t numa_nodes;
    uint64_t l1d_bytes;
    uint64_t l2_bytes;
    uint64_t l3_bytes;
    uint32_t simd_flags; /* bit0=avx512f, bit1=avx512vnni, bit2=avx2, bit3=fma, bit4=neon */
} rgsafemath_hardware_topology_t;

int32_t rgsafemath_hardware_topology(rgsafemath_hardware_topology_t *out);
void rgsafemath_dispatcher_reset(void);
int32_t rgsafemath_dispatcher_set_policy(int32_t policy, double beta);

#ifdef __cplusplus
}
#endif

#endif /* RGSAFEMATH_H */
