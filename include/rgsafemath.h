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

/* Sizes and buffers.
 *
 * A size may be zero, and a buffer without elements may be NULL. Only rgsafemath_goal_cert_*,
 * rgsafemath_subspace_angles_rad and rgsafemath_ruiz_equilibrate need at least one row and one
 * column. Every other buffer is aligned for its type and holds the elements that the sizes give.
 *
 * Inputs may overlap each other. An output over another output is an error. An output over an
 * input is an error too, or gives the results of separate buffers. A handle is NULL or the live
 * result of the function that makes it.
 *
 * After an error the outputs are as before, unless a function says otherwise. If there is nothing
 * to compute, a function can return at once without a look at the other arguments.
 *
 * A function without a status returns NaN, 0 or a NULL handle when it cannot use a buffer, and one
 * without a result does nothing. */

/* Status codes of all functions but rgsafemath_ordered_*, which have their own codes below.
 *   INVALID_ARG    a pointer that is NULL or misaligned, an output over another buffer, a code
 *                  without a meaning, or a value that the function does not take
 *   SHAPE          sizes that do not fit together, or that no memory can hold
 *   RANGE          a result that does not fit into its type, or a matrix that is not positive
 *                  definite where it has to be
 *   PIVOT          a pivot that is not finite and positive
 *   NOT_CONVERGED  a refinement whose equation for the next step has no solution */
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

typedef struct rgsafemath_sum2 {
    double sum;
    double comp;
} rgsafemath_sum2_t;

/* Metadata & IEEE-754 contraction audit */
rgsafemath_version_t rgsafemath_abi_version(void);
double rgsafemath_unit_roundoff(void);
/* 1 if this build keeps the error-free transformations exact, and 0 if it breaks them. */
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

/* Vector compensated sums and dot products (runtime AVX-512 / AVX2 / NEON). The functions with
 * a k compute as if in k-fold precision: k <= 1 is a plain sum, and k = 2 is sum2 or dot2. */
double rgsafemath_sum2(const double *values, size_t n);
double rgsafemath_sum2_seq(const double *values, size_t n);
double rgsafemath_sum_k(const double *values, size_t n, size_t k);

double rgsafemath_dot2(const double *x, const double *y, size_t n);
/* Optional plain dot. `rgsafemath_dot2` stays the certified default. */
double rgsafemath_dot_plain_simd(const double *x, const double *y, size_t n);
double rgsafemath_dot2_seq(const double *x, const double *y, size_t n);
double rgsafemath_dot2_dekker(const double *x, const double *y, size_t n);
double rgsafemath_dot_k(const double *x, const double *y, size_t n, size_t k);

/* Logical-order reproducible binary64 states (RGO1).
 * Caller owns handles and synchronizes access.
 *
 * The functions with a status return 0 or one of the codes below, and an error changes neither a
 * state nor an output:
 *   INVALID       a handle or a buffer that is NULL or misaligned
 *   RANGE         a position that is not below the length
 *   OVERLAP       a position that has a value already, or a state merged with itself
 *   INCOMPATIBLE  states that differ in stream, length or operation
 *   INCOMPLETE    a state that lacks values at some positions
 *   BUFFER        an output that is NULL or shorter than rgsafemath_ordered_wire_size
 * rgsafemath_ordered_new returns NULL for an unknown operation and for a difference of length 0,
 * and rgsafemath_ordered_from_wire for bytes that are no state. */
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

/* Compensated dense & sparse linear algebra.
 * out = A x with A[m*k], x[k], out[m], and out = A B with A[m*k], B[k*n], out[m*n]. The matrices
 * are row-major, or column-major in the functions with _cm. */
int32_t rgsafemath_gemv_dot2(
    const double *a, size_t m, size_t k, const double *x, double *out);
int32_t rgsafemath_gemv_dot2_cm(
    const double *a, size_t m, size_t k, const double *x, double *out);
int32_t rgsafemath_gemm_dot2(
    const double *a, const double *b, size_t m, size_t k, size_t n, double *out);
int32_t rgsafemath_gemm_dot2_cm(
    const double *a, const double *b, size_t m, size_t k, size_t n, double *out);
/* C - A*B for finite row-major or column-major (_cm) binary64, rounded once to nearest-even.
 * A[m*k], B[k*n], C[m*n], out[m*n]. Exact zero is +0. A NaN or an infinity in an input is
 * RGSAFEMATH_ERR_INVALID_ARG. */
int32_t rgsafemath_gemm_exact_residual(
    const double *a, const double *b, const double *c,
    size_t m, size_t k, size_t n, double *out);
int32_t rgsafemath_gemm_exact_residual_cm(
    const double *a, const double *b, const double *c,
    size_t m, size_t k, size_t n, double *out);

/* Selectable same-bit exact binary64 GEMM (A*B, single nearest-even rounding).
 * Every backend produces bit-identical output for all finite inputs. Any other input is
 * RGSAFEMATH_ERR_INVALID_ARG. */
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
 * out_moduli receives the residue-pass count. RGSAFEMATH_ERR_RANGE is a product that can need
 * more than 128 bits. */
int32_t rgsafemath_centered_crt_gemm_i64(
    const int64_t *a, const int64_t *b,
    size_t m, size_t k, size_t n, uint32_t mode,
    int64_t *out_hi, uint64_t *out_lo, size_t *out_moduli);

/* Channel-major uint8 residues, *out_nmod channels of m * n bytes. Null out_packed and out_moduli
 * query *out_nmod, *out_lattice_exp, and *out_covered. The last two pointers may be NULL. A short
 * buffer returns RGSAFEMATH_ERR_SHAPE after those fields are written. A product that needs more
 * moduli than there are returns RGSAFEMATH_OK with *out_covered = 0, *out_nmod = 0 and no
 * residues. */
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
/* One nearest-even rounding after residues have been reduced. The moduli, the channels and the
 * exponent are those of rgsafemath_output_lattice_pack_residues. */
int32_t rgsafemath_output_lattice_finalize_from_residues(
    const uint16_t *moduli, size_t nmod, const uint8_t *packed,
    size_t m, size_t n, int32_t lattice_exp, double *out);

/* Sharp Loewner posterior bounds for q = m_rhs - 1 queries.
 * k_mat[n*n], b_mat[n*m_rhs], x_mat[n*m_rhs], noise_floor[n], k_star_diag[q], and q values for
 * each output. n = 0 and m_rhs < 2 are RGSAFEMATH_ERR_SHAPE.
 * out_unfinished_mask may be NULL. When set, it receives q bytes under
 * (tau_mu, tau_var): 1 if that query is still unfinished. The two tolerances are then finite and
 * not negative. */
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
/* Goal-certified PCG with the lower triangular factor l_mat[n*n] of a preconditioner. A bad
 * coarse pivot returns RGSAFEMATH_ERR_PIVOT. *out_converged is 0 if max_rounds are not enough. */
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
/* R = B - A X for a sparse matrix A of m rows and n_cols columns with nnz entries: indptr[m+1],
 * indices[nnz], data[nnz], and row-major X[n_cols*rhs_cols], B[m*rhs_cols], out_r[m*rhs_cols].
 * out_abs receives |A| |X| and may be NULL. indptr that does not rise from 0 to nnz and a column
 * that A does not have are RGSAFEMATH_ERR_INVALID_ARG. */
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

/* Exact / SIMD integer Gram matrices for u16 row-major observation matrices.
 * out_gram[cols*cols] receives the upper triangle and zeros below it, and out_mean[cols] the sum
 * of each column. rgsafemath_gram_upper_ozaki_ii returns RGSAFEMATH_ERR_RANGE for an entry that
 * needs more than 64 bits. */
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
 *   sinpi 0.511, cospi 0.511, sinhc_pair 0.514 and 0.510, log1mexp 0.502.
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
/* The next two functions skip a null pointer, and write nothing if both pointers are the same. */
void rgsafemath_sincospi(double x, double *s_out, double *c_out);
void rgsafemath_sinhc_pair(double x, double *sinhc_out, double *e_out);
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
 * rgsafemath_ln_slice returns the bits of rgsafemath_ln_certified.
 * out may be an input or overlap one. The functions with _parallel return the same bits. */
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

/* Rank-invariant bit-exact reproducible superaccumulator (v0.3.0, 552 bytes, MPI-safe POD).
 * Its memory comes from rgsafemath_repro_acc_init or is a copy of such an accumulator. */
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
/* Certified dot of each row. `out[r]` matches `rgsafemath_dot2` on that row. */
int32_t rgsafemath_dot2_rows(
    const double *x, const double *y, size_t rows, size_t cols, double *out);
/* The angle between two vectors in radians. It is NaN for a vector that is zero. */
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
/* The min(pa, pb) angles between the spaces of two column-major bases q_a[m*pa] and q_b[m*pb]
 * with orthonormal columns, in ascending order. */
int32_t rgsafemath_subspace_angles_rad(
    const double *q_a, const double *q_b, size_t m, size_t pa, size_t pb, double *out_angles);
double rgsafemath_log1mexp(double a);
double rgsafemath_log_sinh_positive(double x);
double rgsafemath_asinc_certified(double x);
double rgsafemath_asinc_deriv_certified(double x);
double rgsafemath_fast_acc_sum(const double *xs, size_t n);
/* -1, 0 or 1. A sum that is NaN has the sign 0. */
int8_t rgsafemath_exact_sum_sign(const double *xs, size_t n);
/* A plain sum for each block, and a compensated sum of these. */
double rgsafemath_fab_sum(const double *xs, size_t n, size_t block_size);
/* The mean, and the mean square of the distances from it. Both are 0 for n = 0. */
int32_t rgsafemath_welford_variance_pop(
    const double *xs, size_t n, double *out_mean, double *out_var);
int32_t rgsafemath_ruiz_equilibrate(
    double *a, size_t m, size_t n, size_t max_iters, double tol, double *out_dr, double *out_dc);
int32_t rgsafemath_ruiz_equilibrate_cm(
    double *a, size_t m, size_t n, size_t max_iters, double tol, double *out_dr, double *out_dc);
/* The real roots of a x^2 + b x + c, the smaller one first. RGSAFEMATH_ERR_INVALID_ARG: there is
 * none, a and b are both 0, or a coefficient is not finite. */
int32_t rgsafemath_solve_quadratic_real(
    double a, double b, double c, double *out_r1, double *out_r2);
/* NaN if no triangle has these sides. */
double rgsafemath_kahan_triangle_area(double a, double b, double c);
/* A polynomial with the coefficient of the highest power first. */
double rgsafemath_comp_horner(const double *coeffs, size_t n_coeffs, double x);
/* The sum of coeffs[k] T_k(x). err_out receives a bound of the error and may be NULL. */
double rgsafemath_comp_clenshaw(const double *coeffs, size_t n, double x, double *err_out);
int32_t rgsafemath_robust_complex_div(
    double ar, double ai, double br, double bi, double *out_re, double *out_im);
int32_t rgsafemath_safe_givens(
    double f, double g, double *out_c, double *out_s, double *out_r);
size_t rgsafemath_mgs2_reorthogonalize(double *q, size_t m, size_t k);

/* Certified symmetric GEV refinement and equilibrated SPD iterative refinement.
 * A and B are full symmetric n x n (row-major storage; a symmetric matrix has
 * identical bytes in column-major order). The outputs of the bounds, of the
 * largest residual or error and of the iterations may be NULL. x and lambda
 * hold the start values and receive the results.
 *
 * A refinement that ends after max_iters returns RGSAFEMATH_OK. Compare the
 * largest residual or error with tol.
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
void rgsafemath_spd_factor_free(rgsafemath_spd_factor *factor);
size_t rgsafemath_spd_factor_dim(const rgsafemath_spd_factor *factor);
double rgsafemath_spd_factor_shift(const rgsafemath_spd_factor *factor);
double rgsafemath_spd_factor_log_det(const rgsafemath_spd_factor *factor);
/* Estimate of the condition number in the 1-norm, a lower bound but for rounding errors. */
double rgsafemath_spd_factor_cond_one(const rgsafemath_spd_factor *factor);
/* n * n values: L with zeros above the diagonal, and the symmetric inverse of A + shift I. */
int32_t rgsafemath_spd_factor_lower(
    const rgsafemath_spd_factor *factor, double *out, int32_t order);
int32_t rgsafemath_spd_factor_inverse(const rgsafemath_spd_factor *factor, double *out);
/* Solutions of L x = b, L^T x = b and (A + shift I) x = b for nrhs columns. x may be b. A solution
 * that is not finite is RGSAFEMATH_ERR_INVALID_ARG, and x holds it. */
int32_t rgsafemath_spd_factor_forward(
    const rgsafemath_spd_factor *factor, const double *b, double *x, size_t nrhs, int32_t order);
int32_t rgsafemath_spd_factor_backward(
    const rgsafemath_spd_factor *factor, const double *b, double *x, size_t nrhs, int32_t order);
int32_t rgsafemath_spd_factor_solve(
    const rgsafemath_spd_factor *factor, const double *b, double *x, size_t nrhs, int32_t order);
/* Writes 1 when A + shift I is proved to be positive definite. 0 is no statement. */
int32_t rgsafemath_proves_positive_definite(
    const double *a, size_t n, int32_t order, double shift, int32_t *out);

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
/* policy is 0 for the cost model alone, 1 for a lower confidence bound with a finite beta >= 0,
 * and 2 for Thompson sampling. */
int32_t rgsafemath_dispatcher_set_policy(int32_t policy, double beta);


/* Optional memory walk for long plain reductions.
 * walk: 0 serial, 1 prefetch, 2 parallel, 3 parallel prefetch,
 * 4 L1-blocked, 5 streaming, 6 parallel streaming.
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

/* Values in the storage of a grid with its padding, or 0 for a layout without a meaning. dst of
 * rgsafemath_grid_from_row_major, src of rgsafemath_grid_to_row_major and both buffers of a stencil
 * have this length. The row-major array has one value for each component of each cell, and a vector
 * has three components in two dimensions too. Padding is zero. An index or a cell outside of the
 * storage and a length that is not the one of the layout are RGSAFEMATH_ERR_INVALID_ARG.
 * rgsafemath_grid_cell writes three numbers. */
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
 * share: elements per worker before a split. 0 keeps the built-in floor.
 * An unknown code of the first three is 0, and a tier that this CPU lacks is the widest one. */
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
/* out of a slice function may be an input or overlap one. */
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
/* The conversions to integers round to nearest-even. RGSAFEMATH_ERR_RANGE: NaN, or no such integer
 * in the type. */
int32_t rgsafemath_binary128_to_i64(const rgsafemath_binary128_t *x, int64_t *out);
int32_t rgsafemath_binary128_from_u64(uint64_t x, rgsafemath_binary128_t *out);
int32_t rgsafemath_binary128_to_u64(const rgsafemath_binary128_t *x, uint64_t *out);
int32_t rgsafemath_binary128_from_i128(uint64_t lo, uint64_t hi, rgsafemath_binary128_t *out);
int32_t rgsafemath_binary128_to_i128(const rgsafemath_binary128_t *x, uint64_t *lo, uint64_t *hi);
/* A text that ends with a zero byte and is no number is RGSAFEMATH_ERR_INVALID_ARG. */
int32_t rgsafemath_binary128_parse(const char *text, rgsafemath_binary128_t *out);
/* Texts with a zero byte at the end. out_len receives the length without that byte and may be NULL.
 * buf = NULL with buflen = 0 asks for the length alone. A short buffer is RGSAFEMATH_ERR_SHAPE after
 * the length is written. */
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

#ifdef __cplusplus
}
#endif

#endif /* RGSAFEMATH_H */
