/*
 * Peers that are the loops a user writes by hand. The compiler flags decide what they become:
 *
 *   cc -O3 -march=native -fPIC -shared -DPEER_NAME='"loops-o3"' arm_loops.c -o arm_loops-o3.so
 *   cc -O3 -march=native -ffast-math -fPIC -shared -DPEER_NAME='"loops-fast"' arm_loops.c \
 *       -o arm_loops-fast.so
 *
 * Without -ffast-math the sums keep their order, so the compiler cannot split them over
 * vector lanes. With it the compiler may reorder them.
 */
#include <math.h>

#include "peer.h"

#ifndef PEER_NAME
#error "define PEER_NAME"
#endif

static double dot(const double *x, const double *y, size_t n) {
  double s = 0.0;
  for (size_t i = 0; i < n; ++i) s += x[i] * y[i];
  return s;
}

static double nrm2(const double *x, size_t n) {
  double s = 0.0;
  for (size_t i = 0; i < n; ++i) s += x[i] * x[i];
  return sqrt(s);
}

static double sum(const double *x, size_t n) {
  double s = 0.0;
  for (size_t i = 0; i < n; ++i) s += x[i];
  return s;
}

static double asum(const double *x, size_t n) {
  double s = 0.0;
  for (size_t i = 0; i < n; ++i) s += fabs(x[i]);
  return s;
}

static void axpy(double alpha, const double *restrict x, double *restrict y, size_t n) {
  for (size_t i = 0; i < n; ++i) y[i] += alpha * x[i];
}

static void gemv(const double *restrict a, size_t m, size_t n, const double *restrict x,
                 double *restrict y) {
  for (size_t i = 0; i < m; ++i) y[i] = 0.0;
  for (size_t j = 0; j < n; ++j) {
    const double xj = x[j];
    for (size_t i = 0; i < m; ++i) y[i] += a[i + j * m] * xj;
  }
}

static void gemm(const double *restrict a, const double *restrict b, size_t m, size_t k,
                 size_t n, double *restrict c) {
  for (size_t j = 0; j < n; ++j) {
    for (size_t i = 0; i < m; ++i) c[i + j * m] = 0.0;
    for (size_t t = 0; t < k; ++t) {
      const double btj = b[t + j * k];
      for (size_t i = 0; i < m; ++i) c[i + j * m] += a[i + t * m] * btj;
    }
  }
}

static const peer row = {
    .name = PEER_NAME,
    .dot = dot,
    .nrm2 = nrm2,
    .sum = sum,
    .asum = asum,
    .axpy = axpy,
    .gemv = gemv,
    .gemm = gemm,
};

const peer *peer_get(int index) { return index == 0 ? &row : NULL; }
