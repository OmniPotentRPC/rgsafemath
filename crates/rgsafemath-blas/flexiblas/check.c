/*
 * MIT License
 * Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>
 *
 * Calls the BLAS through FlexiBLAS and checks what comes back.
 *
 *   check LIBRARY MODE
 *   check LIBRARY error
 *
 * LIBRARY is the path of librgsafemath_blas.so when the run expects that library in the
 * process, in a backend of FlexiBLAS or as a preload, and "-" otherwise. MODE is the
 * value of RGSAFEMATH_BLAS in the run: plain, comp or repro.
 *
 * The operands hold small integers, so every order of the additions gives the same result
 * and plain loops serve as the oracle. One dot product is the exception. Its operands make
 * the loop of the reference, the plain kernel and the compensated kernel each return
 * another number, which shows who answered.
 *
 * With `error` the program calls DGEMM with a wrong first argument and prints whether the
 * call came back.
 */
#define _GNU_SOURCE
#include <dlfcn.h>
#include <stdio.h>
#include <string.h>

#include <cblas.h>
#include <flexiblas_api.h>

/* The Fortran names. The lengths of the character arguments come last. */
extern double ddot_(const int *n, const double *x, const int *incx, const double *y,
                    const int *incy);
extern double dnrm2_(const int *n, const double *x, const int *incx);
extern double dasum_(const int *n, const double *x, const int *incx);
extern void daxpy_(const int *n, const double *alpha, const double *x, const int *incx,
                   double *y, const int *incy);
extern void dscal_(const int *n, const double *alpha, double *x, const int *incx);
extern void dcopy_(const int *n, const double *x, const int *incx, double *y, const int *incy);
extern void dgemv_(const char *trans, const int *m, const int *n, const double *alpha,
                   const double *a, const int *lda, const double *x, const int *incx,
                   const double *beta, double *y, const int *incy, size_t trans_len);
extern void dgemm_(const char *transa, const char *transb, const int *m, const int *n,
                   const int *k, const double *alpha, const double *a, const int *lda,
                   const double *b, const int *ldb, const double *beta, double *c,
                   const int *ldc, size_t transa_len, size_t transb_len);
extern void dsyrk_(const char *uplo, const char *trans, const int *n, const int *k,
                   const double *alpha, const double *a, const int *lda, const double *beta,
                   double *c, const int *ldc, size_t uplo_len, size_t trans_len);
extern void dtrsm_(const char *side, const char *uplo, const char *transa, const char *diag,
                   const int *m, const int *n, const double *alpha, const double *a,
                   const int *lda, double *b, const int *ldb, size_t side_len, size_t uplo_len,
                   size_t transa_len, size_t diag_len);

enum { M = 9, N = 7, K = 11, LD = 13 };

/* The number in every place of a buffer that no routine may read or write. */
static const double GUARD = 7777.0;

static int failures;

static void expect(int ok, const char *what) {
  if (!ok) {
    printf("FAILED\t%s\n", what);
    ++failures;
  }
}

static int same(const double *got, const double *want, int len) {
  for (int i = 0; i < len; ++i)
    if (!(got[i] == want[i])) return 0;
  return 1;
}

/* Entry (i, j) of a matrix of small integers. `salt` tells the matrices apart. */
static double entry(int i, int j, int salt) { return (double)((3 * i + 5 * j + salt) % 7 - 3); }

/* A column-major matrix of `rows` by `cols` in a buffer of LD by `cols`. */
static void fill(double *a, int rows, int cols, int salt) {
  for (int j = 0; j < cols; ++j)
    for (int i = 0; i < LD; ++i) a[i + j * LD] = i < rows ? entry(i, j, salt) : GUARD;
}

/* The same matrix transposed, column-major, in a buffer of LD by `rows`. */
static void fill_transposed(double *a, int rows, int cols, int salt) {
  for (int i = 0; i < rows; ++i)
    for (int j = 0; j < LD; ++j) a[j + i * LD] = j < cols ? entry(i, j, salt) : GUARD;
}

/* The same matrix row-major, in a buffer of `rows` by LD. */
static void fill_rows(double *a, int rows, int cols, int salt) {
  for (int i = 0; i < rows; ++i)
    for (int j = 0; j < LD; ++j) a[i * LD + j] = j < cols ? entry(i, j, salt) : GUARD;
}

static void check_dot(void) {
  enum { LEN = 100 };
  static const int sizes[] = {1, 7, 8, 9, 100};
  double x[2 * LEN], y[2 * LEN];
  for (int i = 0; i < 2 * LEN; ++i) {
    x[i] = (double)(i % 9 - 4);
    y[i] = (double)(i % 5 - 2);
  }
  for (size_t s = 0; s < sizeof sizes / sizeof sizes[0]; ++s) {
    const int n = sizes[s], one = 1, two = 2, back = -2;
    double near = 0.0, apart = 0.0, turned = 0.0;
    for (int i = 0; i < n; ++i) {
      near += x[i] * y[i];
      apart += x[2 * i] * y[i];
      turned += x[2 * (n - 1 - i)] * y[i];
    }
    expect(ddot_(&n, x, &one, y, &one) == near, "ddot_ with adjacent numbers");
    expect(ddot_(&n, x, &two, y, &one) == apart, "ddot_ with a step of 2");
    expect(ddot_(&n, x, &back, y, &one) == turned, "ddot_ with a step of -2");
    expect(cblas_ddot(n, x, 1, y, 1) == near, "cblas_ddot with adjacent numbers");
    expect(cblas_ddot(n, x, 2, y, 1) == apart, "cblas_ddot with a step of 2");
  }
}

static void check_level1(void) {
  enum { LEN = 40 };
  double x[LEN], y[LEN], want[LEN];
  const int n = LEN - 3, one = 1, squares = 16;
  const double alpha = -3.0;
  double magnitudes = 0.0;
  for (int i = 0; i < LEN; ++i) x[i] = (double)(i % 11 - 5);
  for (int i = 0; i < n; ++i) magnitudes += x[i] < 0.0 ? -x[i] : x[i];
  expect(dasum_(&n, x, &one) == magnitudes, "dasum_");
  expect(cblas_dasum(n, x, 1) == magnitudes, "cblas_dasum");

  /* Sixteen threes have the norm 12. */
  for (int i = 0; i < LEN; ++i) y[i] = 3.0;
  expect(dnrm2_(&squares, y, &one) == 12.0, "dnrm2_");
  expect(cblas_dnrm2(squares, y, 1) == 12.0, "cblas_dnrm2");

  for (int i = 0; i < LEN; ++i) {
    y[i] = (double)(i % 4);
    want[i] = i < n ? y[i] + alpha * x[i] : y[i];
  }
  daxpy_(&n, &alpha, x, &one, y, &one);
  expect(same(y, want, LEN), "daxpy_");
  for (int i = 0; i < LEN; ++i) want[i] = i < n ? want[i] + alpha * x[i] : want[i];
  cblas_daxpy(n, alpha, x, 1, y, 1);
  expect(same(y, want, LEN), "cblas_daxpy");

  for (int i = 0; i < LEN; ++i) want[i] = i < n ? alpha * want[i] : want[i];
  dscal_(&n, &alpha, y, &one);
  expect(same(y, want, LEN), "dscal_");
  for (int i = 0; i < LEN; ++i) want[i] = i < n ? alpha * want[i] : want[i];
  cblas_dscal(n, alpha, y, 1);
  expect(same(y, want, LEN), "cblas_dscal");
}

static void check_gemv(void) {
  double a[LD * N], x[N], xt[M], y[M], yt[N], want[M], want_t[N];
  const int m = M, n = N, ld = LD, one = 1;
  const double alpha = 2.0, beta = -1.0;
  fill(a, M, N, 2);
  for (int j = 0; j < N; ++j) x[j] = (double)(j % 3 - 1);
  for (int i = 0; i < M; ++i) xt[i] = (double)(i % 4 - 2);
  for (int i = 0; i < M; ++i) {
    y[i] = (double)(i % 5);
    want[i] = beta * y[i];
    for (int j = 0; j < N; ++j) want[i] += alpha * entry(i, j, 2) * x[j];
  }
  for (int j = 0; j < N; ++j) {
    yt[j] = (double)(j % 2);
    want_t[j] = beta * yt[j];
    for (int i = 0; i < M; ++i) want_t[j] += alpha * entry(i, j, 2) * xt[i];
  }
  dgemv_("N", &m, &n, &alpha, a, &ld, x, &one, &beta, y, &one, 1);
  expect(same(y, want, M), "dgemv_ N");
  dgemv_("T", &m, &n, &alpha, a, &ld, xt, &one, &beta, yt, &one, 1);
  expect(same(yt, want_t, N), "dgemv_ T");

  for (int i = 0; i < M; ++i) {
    double old = want[i];
    want[i] = beta * old;
    for (int j = 0; j < N; ++j) want[i] += alpha * entry(i, j, 2) * x[j];
  }
  cblas_dgemv(CblasColMajor, CblasNoTrans, m, n, alpha, a, ld, x, 1, beta, y, 1);
  expect(same(y, want, M), "cblas_dgemv column-major");

  double rows[M * LD];
  fill_rows(rows, M, N, 2);
  for (int i = 0; i < M; ++i) {
    double old = want[i];
    want[i] = beta * old;
    for (int j = 0; j < N; ++j) want[i] += alpha * entry(i, j, 2) * x[j];
  }
  cblas_dgemv(CblasRowMajor, CblasNoTrans, m, n, alpha, rows, ld, x, 1, beta, y, 1);
  expect(same(y, want, M), "cblas_dgemv row-major");
}

/* `c` and `want` are column-major buffers of LD by N. */
static void product(double *want, const double *c, double alpha, double beta) {
  for (int j = 0; j < N; ++j)
    for (int i = 0; i < LD; ++i) {
      double sum = 0.0;
      if (i >= M) {
        want[i + j * LD] = GUARD;
        continue;
      }
      for (int p = 0; p < K; ++p) sum += entry(i, p, 1) * entry(p, j, 4);
      want[i + j * LD] = beta * c[i + j * LD] + alpha * sum;
    }
}

static void check_gemm(void) {
  double a[LD * K], at[LD * M], b[LD * N], c[LD * N], want[LD * N];
  const int m = M, n = N, k = K, ld = LD;
  const double alpha = 2.0, beta = -1.0;
  fill(a, M, K, 1);
  fill_transposed(at, M, K, 1);
  fill(b, K, N, 4);
  fill(c, M, N, 6);

  product(want, c, alpha, beta);
  dgemm_("N", "N", &m, &n, &k, &alpha, a, &ld, b, &ld, &beta, c, &ld, 1, 1);
  expect(same(c, want, LD * N), "dgemm_ N N");

  product(want, c, alpha, beta);
  dgemm_("T", "N", &m, &n, &k, &alpha, at, &ld, b, &ld, &beta, c, &ld, 1, 1);
  expect(same(c, want, LD * N), "dgemm_ T N");

  product(want, c, alpha, beta);
  cblas_dgemm(CblasColMajor, CblasNoTrans, CblasNoTrans, m, n, k, alpha, a, ld, b, ld, beta, c,
              ld);
  expect(same(c, want, LD * N), "cblas_dgemm column-major");

  double ar[M * LD], br[K * LD], cr[M * LD], want_r[M * LD];
  fill_rows(ar, M, K, 1);
  fill_rows(br, K, N, 4);
  fill_rows(cr, M, N, 6);
  for (int i = 0; i < M; ++i)
    for (int j = 0; j < LD; ++j) {
      double sum = 0.0;
      if (j >= N) {
        want_r[i * LD + j] = GUARD;
        continue;
      }
      for (int p = 0; p < K; ++p) sum += entry(i, p, 1) * entry(p, j, 4);
      want_r[i * LD + j] = beta * cr[i * LD + j] + alpha * sum;
    }
  cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, m, n, k, alpha, ar, ld, br, ld, beta,
              cr, ld);
  expect(same(cr, want_r, M * LD), "cblas_dgemm row-major");
}

/* The triangle `lower` of `beta * c + alpha * A * A^T` for the M by K matrix of salt 3. */
static void rank_k(double *want, const double *c, int lower, double alpha, double beta) {
  for (int j = 0; j < M; ++j)
    for (int i = 0; i < LD; ++i) {
      const int inside = i < M && (lower ? i >= j : i <= j);
      double sum = 0.0;
      want[i + j * LD] = c[i + j * LD];
      if (!inside) continue;
      for (int p = 0; p < K; ++p) sum += entry(i, p, 3) * entry(j, p, 3);
      want[i + j * LD] = beta * c[i + j * LD] + alpha * sum;
    }
}

static void check_syrk(void) {
  double a[LD * K], at[LD * M], c[LD * M], want[LD * M];
  const int n = M, k = K, ld = LD;
  const double alpha = 3.0, beta = 2.0;
  fill(a, M, K, 3);
  fill_transposed(at, M, K, 3);
  fill(c, M, M, 5);

  rank_k(want, c, 1, alpha, beta);
  dsyrk_("L", "N", &n, &k, &alpha, a, &ld, &beta, c, &ld, 1, 1);
  expect(same(c, want, LD * M), "dsyrk_ L N");

  rank_k(want, c, 0, alpha, beta);
  dsyrk_("U", "T", &n, &k, &alpha, at, &ld, &beta, c, &ld, 1, 1);
  expect(same(c, want, LD * M), "dsyrk_ U T");

  rank_k(want, c, 0, alpha, beta);
  cblas_dsyrk(CblasColMajor, CblasUpper, CblasNoTrans, n, k, alpha, a, ld, beta, c, ld);
  expect(same(c, want, LD * M), "cblas_dsyrk column-major");

  /* Row-major: the lower triangle by rows is the upper triangle of the transposed buffer. */
  double ar[M * LD];
  fill_rows(ar, M, K, 3);
  rank_k(want, c, 0, alpha, beta);
  cblas_dsyrk(CblasRowMajor, CblasLower, CblasNoTrans, n, k, alpha, ar, ld, beta, c, ld);
  expect(same(c, want, LD * M), "cblas_dsyrk row-major");
}

/* Routines that librgsafemath_blas does not have: another library answers. */
static void check_others(void) {
  enum { ROWS = 6, COLS = 3 };
  double x[N], y[N], l[LD * ROWS], b[LD * COLS], want[LD * COLS];
  const int n = N, one = 1, rows = ROWS, cols = COLS, ld = LD;
  const double alpha = 2.0;
  for (int i = 0; i < N; ++i) {
    x[i] = (double)(i + 1);
    y[i] = GUARD;
  }
  dcopy_(&n, x, &one, y, &one);
  expect(same(y, x, N), "dcopy_");
  for (int i = 0; i < N; ++i) y[i] = GUARD;
  cblas_dcopy(n, x, 1, y, 1);
  expect(same(y, x, N), "cblas_dcopy");

  /* L * X = alpha * B with ones on the diagonal of L, so every number stays an integer. */
  fill(l, ROWS, ROWS, 2);
  fill(b, ROWS, COLS, 5);
  for (int j = 0; j < COLS; ++j)
    for (int i = 0; i < LD; ++i) {
      double sum = alpha * b[i + j * LD];
      if (i >= ROWS) {
        want[i + j * LD] = GUARD;
        continue;
      }
      for (int p = 0; p < i; ++p) sum -= l[i + p * LD] * want[p + j * LD];
      want[i + j * LD] = sum;
    }
  dtrsm_("L", "L", "N", "U", &rows, &cols, &alpha, l, &ld, b, &ld, 1, 1, 1, 1);
  expect(same(b, want, LD * COLS), "dtrsm_");
}

/* The exact sum is 2. A loop from the first number to the last returns 0. */
static void who_answers(double *fortran, double *c) {
  const double big = 0x1p53;
  const double x[4] = {big, 1.0, 1.0, -big};
  const double y[4] = {1.0, 1.0, 1.0, 1.0};
  const int n = 4, one = 1;
  *fortran = ddot_(&n, x, &one, y, &one);
  *c = cblas_ddot(n, x, 1, y, 1);
}

static int wrong_argument(void) {
  double a[4] = {1.0, 2.0, 3.0, 4.0}, c[4] = {5.0, 6.0, 7.0, 8.0};
  const double kept[4] = {5.0, 6.0, 7.0, 8.0};
  const int two = 2;
  const double one = 1.0;
  printf("calling DGEMM with a wrong first argument\n");
  fflush(stdout);
  dgemm_("X", "N", &two, &two, &two, &one, a, &two, a, &two, &one, c, &two, 1, 1);
  printf("the call came back, and C is %s\n", same(c, kept, 4) ? "unchanged" : "CHANGED");
  return same(c, kept, 4) ? 0 : 1;
}

int main(int argc, char **argv) {
  if (argc != 3) {
    fprintf(stderr, "usage: check LIBRARY MODE | check LIBRARY error\n");
    return 2;
  }
  const char *library = argv[1], *mode = argv[2];
  /* A line reaches a file as soon as it is complete, so a run that stops early keeps the
   * lines before the stop. */
  setvbuf(stdout, NULL, _IOLBF, 0);
  if (strcmp(mode, "error") == 0) return wrong_argument();

  int major = 0, minor = 0, patch = 0;
  char backend[256] = "";
  flexiblas_get_version(&major, &minor, &patch);
  flexiblas_current_backend(backend, sizeof backend);
  printf("flexiblas\t%d.%d.%d\n", major, minor, patch);
  printf("backend\t%s\n", backend);

  const int ours = strcmp(library, "-") != 0;
  if (ours) {
    /* RTLD_NOLOAD returns the library when the process has it and loads nothing. */
    void *handle = dlopen(library, RTLD_LAZY | RTLD_NOLOAD);
    expect(handle != NULL, "the library is in the process");
    if (handle) {
      const char *(*config)(void) = (const char *(*)(void))dlsym(handle, "rgsafemath_blas_config");
      expect(config != NULL, "the library has rgsafemath_blas_config");
      if (config) {
        char wanted[64];
        const char *text = config();
        printf("library\t%s\n", text);
        snprintf(wanted, sizeof wanted, "mode=%s ", mode);
        expect(strstr(text, wanted) != NULL, "the library runs the mode of the run");
      }
    }
  }

  double fortran = 0.0, c = 0.0;
  who_answers(&fortran, &c);
  printf("answer\tddot_ %.17g\tcblas_ddot %.17g\n", fortran, c);
  if (ours && strcmp(mode, "plain") != 0) {
    expect(fortran == 2.0, "ddot_ returns the exact sum in this mode");
    expect(c == 2.0, "cblas_ddot returns the exact sum in this mode");
  }

  check_dot();
  check_level1();
  check_gemv();
  check_gemm();
  check_syrk();
  check_others();

  printf("values\t%s\n", failures == 0 ? "ok" : "FAILED");
  return failures == 0 ? 0 : 1;
}
