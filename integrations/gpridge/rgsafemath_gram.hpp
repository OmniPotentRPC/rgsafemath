// SPDX-License-Identifier: MIT
#pragma once

#include "rgsafemath_gram.h"
#include <rgsafemath_exact.hpp>

#include <cmath>

namespace rgsafemath {
// Complete the Gram filter with an exact binary64 dot product for each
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
  for (int64_t j = 0; j < n; ++j) {
    for (int64_t i = j; i < n; ++i) {
      double &v = out[j * ldout + i];
      if (!std::isnan(v))
        continue;
      ExactAccumulator<2> sum;
      for (int64_t t = 0; t < k; ++t)
        sum.addProduct(x[t * ldx + i], x[t * ldx + j]);
      v = sum.value();
      out[i * ldout + j] = v;
    }
  }
  return 0;
}
} // namespace rgsafemath
