/*
 * MIT License
 * Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>
 *
 * An error routine of the Fortran interface in a library of its own, which late.c loads
 * after the BLAS. It keeps the last report.
 */
#include <stddef.h>
#include <string.h>

/* The number of the argument in the last report, and 0 before any. */
int late_info = 0;

/* The name of the routine in the last report, as the caller passed it. */
char late_name[7] = "";

void xerbla_(const char *name, const int *info, size_t length) {
  size_t count = length < 6 ? length : 6;
  memcpy(late_name, name, count);
  late_name[count] = '\0';
  late_info = *info;
}
