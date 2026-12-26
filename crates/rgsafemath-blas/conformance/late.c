/*
 * MIT License
 * Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>
 *
 * Loads a library with an error routine after librgsafemath_blas is in the process, and
 * expects the report of a wrong argument there.
 *
 *   late LIBRARY
 *
 * LIBRARY is the shared library of late_xerbla.c. A program finds the error routine of a
 * BLAS that it loads at run time this way, as an interpreter does with its extension
 * modules. Before the load the process has no error routine, so the first report goes to
 * the standard error stream. The program exits with 0 when the second report reached the
 * routine of LIBRARY with argument 3 of DGEMM and neither call wrote its result.
 */
#include <dlfcn.h>
#include <stdio.h>
#include <string.h>

void dgemm_(const char *transa, const char *transb, const int *m, const int *n, const int *k,
            const double *alpha, const double *a, const int *lda, const double *b,
            const int *ldb, const double *beta, double *c, const int *ldc);

int main(int argc, char **argv) {
  const int minus = -1, one = 1;
  const double zero = 0.0, a[1] = {1.0};
  double c[1] = {7.0};

  if (argc != 2) {
    fprintf(stderr, "usage: late LIBRARY\n");
    return 2;
  }
  dgemm_("N", "N", &one, &minus, &one, &zero, a, &one, a, &one, &zero, c, &one);

  void *library = dlopen(argv[1], RTLD_NOW | RTLD_GLOBAL);
  if (library == NULL) {
    fprintf(stderr, "late: %s\n", dlerror());
    return 2;
  }
  const int *info = dlsym(library, "late_info");
  const char *name = dlsym(library, "late_name");
  if (info == NULL || name == NULL) {
    fprintf(stderr, "late: %s lacks late_info or late_name\n", argv[1]);
    return 2;
  }
  if (*info != 0) {
    fprintf(stderr, "late: a report reached %s before any call\n", argv[1]);
    return 1;
  }
  dgemm_("N", "N", &minus, &one, &one, &zero, a, &one, a, &one, &zero, c, &one);
  printf("late: routine=%s info=%d result=%g\n", name, *info, c[0]);
  return (*info == 3 && strcmp(name, "DGEMM ") == 0 && c[0] == 7.0) ? 0 : 1;
}
