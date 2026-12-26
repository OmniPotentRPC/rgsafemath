/*
 * A peer for any library with the standard CBLAS interface and 32-bit integers.
 *
 *   cc -O2 -fPIC -shared -DPEER_NAME='"openblas"' arm_cblas.c -lopenblas -o arm_openblas.so
 *
 * -DPEER_LAPACK adds potrf through `dpotrf_`. -DPEER_DSUM adds sum through `cblas_dsum`, an
 * extension of OpenBLAS. The prototypes are written out here, so one source serves every
 * library and no header of theirs decides the integer width.
 */
#include <stdio.h>

#include "peer.h"

#ifndef PEER_NAME
#error "define PEER_NAME"
#endif

enum { COL_MAJOR = 102, NO_TRANS = 111, LOWER = 122 };

double cblas_ddot(int n, const double *x, int incx, const double *y, int incy);
double cblas_dnrm2(int n, const double *x, int incx);
double cblas_dasum(int n, const double *x, int incx);
void cblas_daxpy(int n, double alpha, const double *x, int incx, double *y, int incy);
void cblas_dgemv(int order, int trans, int m, int n, double alpha, const double *a, int lda,
                 const double *x, int incx, double beta, double *y, int incy);
void cblas_dgemm(int order, int trans_a, int trans_b, int m, int n, int k, double alpha,
                 const double *a, int lda, const double *b, int ldb, double beta, double *c,
                 int ldc);
void cblas_dsyrk(int order, int uplo, int trans, int n, int k, double alpha, const double *a,
                 int lda, double beta, double *c, int ldc);
#ifdef PEER_DSUM
double cblas_dsum(int n, const double *x, int incx);
#endif
#ifdef PEER_LAPACK
void dpotrf_(const char *uplo, const int *n, double *a, const int *lda, int *info, size_t len);
#endif

/* Present in OpenBLAS, in BLIS and in the BLAS symbols of this library. A library without
 * them leaves the pointers NULL. */
__attribute__((weak)) char *openblas_get_config(void);
__attribute__((weak)) char *openblas_get_corename(void);
__attribute__((weak)) const char *bli_info_get_version_str(void);
__attribute__((weak)) const char *rgsafemath_blas_config(void);

static double dot(const double *x, const double *y, size_t n) {
  return cblas_ddot((int)n, x, 1, y, 1);
}

static double nrm2(const double *x, size_t n) { return cblas_dnrm2((int)n, x, 1); }

static double asum(const double *x, size_t n) { return cblas_dasum((int)n, x, 1); }

#ifdef PEER_DSUM
static double sum(const double *x, size_t n) { return cblas_dsum((int)n, x, 1); }
#endif

static void axpy(double alpha, const double *x, double *y, size_t n) {
  cblas_daxpy((int)n, alpha, x, 1, y, 1);
}

static void gemv(const double *a, size_t m, size_t n, const double *x, double *y) {
  cblas_dgemv(COL_MAJOR, NO_TRANS, (int)m, (int)n, 1.0, a, (int)m, x, 1, 0.0, y, 1);
}

static void gemm(const double *a, const double *b, size_t m, size_t k, size_t n, double *c) {
  cblas_dgemm(COL_MAJOR, NO_TRANS, NO_TRANS, (int)m, (int)n, (int)k, 1.0, a, (int)m, b, (int)k,
              0.0, c, (int)m);
}

static void syrk(const double *a, size_t n, size_t k, double *c) {
  cblas_dsyrk(COL_MAJOR, LOWER, NO_TRANS, (int)n, (int)k, 1.0, a, (int)n, 0.0, c, (int)n);
}

#ifdef PEER_LAPACK
static int potrf(double *a, size_t n) {
  const int order = (int)n;
  int info = 0;
  dpotrf_("L", &order, a, &order, &info, 1);
  return info;
}
#endif

static char detail[256];

static peer row = {
    .name = PEER_NAME,
    .dot = dot,
    .nrm2 = nrm2,
    .asum = asum,
#ifdef PEER_DSUM
    .sum = sum,
#endif
    .axpy = axpy,
    .gemv = gemv,
    .gemm = gemm,
    .syrk = syrk,
#ifdef PEER_LAPACK
    .potrf = potrf,
#endif
};

const peer *peer_get(int index) {
  if (index != 0) return NULL;
  if (openblas_get_config) {
    snprintf(detail, sizeof detail, "%s core=%s", openblas_get_config(),
             openblas_get_corename ? openblas_get_corename() : "?");
    row.detail = detail;
  } else if (bli_info_get_version_str) {
    snprintf(detail, sizeof detail, "BLIS %s", bli_info_get_version_str());
    row.detail = detail;
  } else if (rgsafemath_blas_config) {
    snprintf(detail, sizeof detail, "%s", rgsafemath_blas_config());
    row.detail = detail;
  }
  for (char *at = detail; *at; ++at)
    if (*at == '\t' || *at == '\n') *at = ' ';
  return &row;
}
