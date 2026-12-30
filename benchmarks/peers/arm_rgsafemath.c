/*
 * Peers for rgsafemath through its C interface.
 *
 *   cc -O2 -fPIC -shared -Iinclude arm_rgsafemath.c librgsafemath.a -lm -lpthread -ldl \
 *       -o arm_rgsafemath.so
 *
 * -DPEER_SUFFIX names a second build of the library, such as one for any x86-64 CPU.
 *
 * The rows are the tiers of the library: plain kernels, compensated kernels with twice the
 * working precision, kernels that return the correctly rounded result, and the Ozaki product
 * with its error bound.
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

#include "peer.h"
#include "rgsafemath.h"

#ifndef PEER_SUFFIX
#define PEER_SUFFIX ""
#endif

static void must(int32_t status, const char *what) {
  if (status != 0) {
    fprintf(stderr, "arm_rgsafemath: %s returned %d\n", what, (int)status);
    abort();
  }
}

static void gemv_comp(const double *a, size_t m, size_t n, const double *x, double *y) {
  must(rgsafemath_gemv_dot2_cm(a, m, n, x, y), "gemv_dot2_cm");
}

static void gemm_comp(const double *a, const double *b, size_t m, size_t k, size_t n,
                      double *c) {
  must(rgsafemath_gemm_dot2_cm(a, b, m, k, n, c), "gemm_dot2_cm");
}

static void gemm_exact(const double *a, const double *b, size_t m, size_t k, size_t n,
                       double *c) {
  must(rgsafemath_exact_gemm_cm(a, b, m, k, n, RGSAFEMATH_EXACT_GEMM_AUTO, c), "exact_gemm_cm");
}

static void gemm_ozaki(const double *a, const double *b, size_t m, size_t k, size_t n,
                       double *c) {
  /* The bound has no place in the common interface, so it goes to a buffer of this file. */
  static double *bound;
  static size_t bound_len;
  if (m * n > bound_len) {
    free(bound);
    bound_len = m * n;
    bound = malloc(bound_len * sizeof *bound);
    if (!bound) abort();
  }
  must(rgsafemath_ozaki2_gemm_cm(a, b, m, k, n, c, bound), "ozaki2_gemm_cm");
}

static const peer rows[] = {
    {
        .name = "rgsafemath-plain" PEER_SUFFIX,
        .detail = RGSAFEMATH_VERSION_STRING,
        .dot = rgsafemath_dot_plain_simd,
        .nrm2 = rgsafemath_norm2_plain,
    },
    {
        .name = "rgsafemath-comp" PEER_SUFFIX,
        .detail = RGSAFEMATH_VERSION_STRING,
        .dot = rgsafemath_dot2,
        .nrm2 = rgsafemath_blue_norm2,
        .sum = rgsafemath_sum2,
        .gemv = gemv_comp,
        .gemm = gemm_comp,
    },
    {
        .name = "rgsafemath-exact" PEER_SUFFIX,
        .detail = RGSAFEMATH_VERSION_STRING,
        .dot = rgsafemath_repro_dot,
        .sum = rgsafemath_repro_sum,
        .gemm = gemm_exact,
    },
    {
        .name = "rgsafemath-ozaki2" PEER_SUFFIX,
        .detail = RGSAFEMATH_VERSION_STRING,
        .gemm = gemm_ozaki,
    },
};

const peer *peer_get(int index) {
  const int count = (int)(sizeof rows / sizeof rows[0]);
  return index >= 0 && index < count ? &rows[index] : NULL;
}
