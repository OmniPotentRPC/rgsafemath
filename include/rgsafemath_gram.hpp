// SPDX-License-Identifier: MIT
#pragma once

#include "rgsafemath_gram.h"
#include <rgsafemath_exact.hpp>

#include <cmath>

namespace rgsafemath {
/// @brief Evaluate column j of the lower triangle and mirror its entries.
///
/// X (n by k) and out (n by n) are disjoint column-major buffers with
/// leading dimensions ldx and ldout at least n. The caller supplies
/// 0 <= j < n, k >= 0 and storage for every addressed element. Different
/// columns own disjoint pairs of entries and may run concurrently.
/// With a filter result, skip pairs already certified in both triangles.
/// Without one, compute every pair without reading the output buffer.
inline void exact_gram_column(int64_t n, int64_t k, const double *x, int64_t ldx,
                              double *out, int64_t ldout, int64_t j,
                              bool filtered) {
  for (int64_t i = j; i < n; ++i) {
    double &lower = out[j * ldout + i];
    double &upper = out[i * ldout + j];
    if (filtered && !std::isnan(lower) && !std::isnan(upper))
      continue;
    ExactAccumulator<2> sum;
    for (int64_t t = 0; t < k; ++t)
      sum.addProduct(x[t * ldx + i], x[t * ldx + j]);
    lower = sum.value();
    upper = lower;
  }
}

/// @brief Complete the Gram filter with an exact binary64 dot product for each
// unresolved entry. The count reports entries, including both triangles.
inline int certified_gram(void *workspace, int64_t n, int64_t k,
                          const double *x, int64_t ldx, bool correction,
                          double *out, int64_t ldout, uint64_t *undecided,
                          char *error, size_t capacity) {
  const int rc =
      rgsafemath_gram_filter_v1(workspace, n, k, x, ldx, correction, out, ldout,
                                undecided, error, capacity);
  if (rc != 0 || !*undecided)
    return rc;
  for (int64_t j = 0; j < n; ++j)
    exact_gram_column(n, k, x, ldx, out, ldout, j, true);
  return 0;
}
} // namespace rgsafemath
