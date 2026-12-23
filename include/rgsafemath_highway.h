/* MIT License — Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org> */
/**
 * @file rgsafemath_highway.h
 * @brief Slice and reduction kernels on Google Highway vectors.
 *
 * Highway compiles one implementation for each vector instruction set of the
 * architecture and picks the best one at run time. Every function returns the bits
 * of the `rgsafemath.h` function named in its comment, on every target.
 */
#ifndef RGSAFEMATH_HIGHWAY_H
#define RGSAFEMATH_HIGHWAY_H

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

/** Name of the Highway target in use, for example "AVX3_ZEN4". */
const char *rgsafemath_hwy_target_name(void);

/** `rgsafemath_sum2`. */
double rgsafemath_hwy_sum2(const double *xs, size_t n);

/** `rgsafemath_dot2`. */
double rgsafemath_hwy_dot2(const double *x, const double *y, size_t n);

/** `rgsafemath_erfcx_slice`. */
void rgsafemath_hwy_erfcx_slice(const double *xs, double *out, size_t n);

/** `rgsafemath_exp_slice`. */
void rgsafemath_hwy_exp_slice(const double *xs, double *out, size_t n);

/** `rgsafemath_phi1_slice`. */
void rgsafemath_hwy_phi1_slice(const double *xs, double *out, size_t n);

/** `rgsafemath_phi2_slice`. */
void rgsafemath_hwy_phi2_slice(const double *xs, double *out, size_t n);

/** `rgsafemath_log_sum_exp_certified`. */
double rgsafemath_hwy_log_sum_exp(const double *xs, size_t n);

#ifdef __cplusplus
}
#endif

#endif /* RGSAFEMATH_HIGHWAY_H */
