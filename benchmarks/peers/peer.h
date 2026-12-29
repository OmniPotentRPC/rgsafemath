/*
 * The interface between the peer benchmark driver and one library under test.
 *
 * A shared object exports `peer_get`. The driver calls it with 0, 1, 2 and so on until it
 * returns NULL, so one object can offer several rows, such as a plain and a compensated
 * kernel of the same library. A kernel that the library does not have is a NULL pointer.
 *
 * All matrices are column-major with no padding between columns.
 */
#ifndef RGSAFEMATH_BENCH_PEER_H
#define RGSAFEMATH_BENCH_PEER_H

#include <stddef.h>

typedef struct peer {
  /* Short name of the row, without spaces. */
  const char *name;
  /* Version and build of the library, or NULL. */
  const char *detail;
  /* Sum of x[i] * y[i]. */
  double (*dot)(const double *x, const double *y, size_t n);
  /* Euclidean norm of x. */
  double (*nrm2)(const double *x, size_t n);
  /* Sum of x[i]. */
  double (*sum)(const double *x, size_t n);
  /* Sum of |x[i]|. */
  double (*asum)(const double *x, size_t n);
  /* y += alpha x. */
  void (*axpy)(double alpha, const double *x, double *y, size_t n);
  /* y = A x for an m by n matrix A. */
  void (*gemv)(const double *a, size_t m, size_t n, const double *x, double *y);
  /* C = A B for an m by k matrix A and a k by n matrix B. */
  void (*gemm)(const double *a, const double *b, size_t m, size_t k, size_t n, double *c);
  /* The lower triangle of C = A A^T for an n by k matrix A. The rest of C is not read. */
  void (*syrk)(const double *a, size_t n, size_t k, double *c);
  /* Lower Cholesky factor in place. Zero on success. */
  int (*potrf)(double *a, size_t n);
} peer;

#if defined(__GNUC__)
#define PEER_EXPORT __attribute__((visibility("default")))
#else
#define PEER_EXPORT
#endif

#ifdef __cplusplus
extern "C" {
#endif
PEER_EXPORT const peer *peer_get(int index);
#ifdef __cplusplus
}
#endif

#endif
