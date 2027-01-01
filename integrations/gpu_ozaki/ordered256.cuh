// SPDX-License-Identifier: MIT
// Match the column order, rounded reciprocal and substitutions of the
// covariance reference. Only the 256-column trailing products use residues.
#pragma once
#include "gram256.cuh"
#include <cstdint>

namespace rgsm::round24::panel256 {
namespace ordered {
constexpr int width = 256;

// One thread per row of the diagonal block. All dependencies for column
// j are in columns < j. Do not contract the multiply and the subtraction.
static __device__ double numerator(const double *a, int ld, int i, int j) {
  double sum = a[i + j * ld];
  for (int k = 0; k < j; ++k)
    sum = __dsub_rn(sum, __dmul_rn(a[i + k * ld], a[j + k * ld]));
  return sum;
}

static __global__ void diagonal(double *a, int ld, int columns, double *inverse,
                                int *failure) {
  const int i = int(threadIdx.x);
  for (int j = 0; j < columns; ++j) {
    const double s = i >= j && i < columns ? numerator(a, ld, i, j) : 0.0;
    if (i == j) {
      const bool valid = s > 0.0 && isfinite(s);
      if (!valid)
        atomicCAS(failure, 0, j + 1);
      // Keep every thread at both barriers even on an invalid pivot.
      const double d = valid ? __dsqrt_rn(s) : 1.0;
      a[j + j * ld] = d;
      inverse[j] = __ddiv_rn(1.0, d);
    }
    __syncthreads();
    if (i > j && i < columns) {
      const double v = __dmul_rn(s, inverse[j]);
      if (!isfinite(v))
        atomicCAS(failure, 0, -1);
      a[i + j * ld] = v;
    }
    __syncthreads();
  }
}

// A row below the diagonal block depends on that block and on itself.
static __global__ void border(double *a, int ld, int rows, const double *inverse,
                              int *failure) {
  const int i = width + int(blockIdx.x * blockDim.x + threadIdx.x);
  if (i >= rows)
    return;
  for (int j = 0; j < width; ++j) {
    const double v = __dmul_rn(numerator(a, ld, i, j), inverse[j]);
    if (!isfinite(v))
      atomicCAS(failure, 0, -1);
    a[i + j * ld] = v;
  }
}

// A single right hand side. Both sums visit columns in increasing order,
// including the backward substitution. No reassociation or FMA is allowed.
static __global__ void substitute(const double *a, int ld, double *b, int n,
                                  int *failure) {
  for (int i = 0; i < n; ++i) {
    double s = b[i];
    for (int k = 0; k < i; ++k)
      s = __dsub_rn(s, __dmul_rn(a[i + k * ld], b[k]));
    b[i] = __ddiv_rn(s, a[i + i * ld]);
    if (!isfinite(b[i])) {
      *failure = -1;
      return;
    }
  }
  for (int i = n - 1; i >= 0; --i) {
    double s = b[i];
    for (int k = i + 1; k < n; ++k)
      s = __dsub_rn(s, __dmul_rn(a[k + i * ld], b[k]));
    b[i] = __ddiv_rn(s, a[i + i * ld]);
    if (!isfinite(b[i])) {
      *failure = -1;
      return;
    }
  }
}

inline int capacity(int n, Reader reader) {
  if (reader != Reader::linear && reader != Reader::adaptive &&
      reader != Reader::compact && reader != Reader::fixed)
    throw std::invalid_argument("invalid Cholesky reader");
  if (n < 1)
    throw std::invalid_argument("invalid Cholesky capacity");
  if (n > width)
    detail::size(n - width);
  return n;
}
} // namespace ordered

// This is a fixed arithmetic order for comparing complete factorizations.
// It guarantees neither positive pivots nor a correctly rounded solution.
// The caller owns the stream and uses one plan on one device at a time.
class OrderedCholesky {
  const int capacity_;
  cudaStream_t stream_;
  std::optional<Gram> gram_;
  detail::Space<double> inverse_{ordered::width};
  detail::Space<int> failure_{1};

  void status(int first) {
    int code;
    detail::check_cuda(cudaMemcpyAsync(&code, failure_.data, sizeof code,
                                       cudaMemcpyDeviceToHost, stream_));
    detail::check_cuda(cudaStreamSynchronize(stream_));
    if (code > 0)
      throw std::domain_error("invalid Cholesky pivot " +
                              std::to_string(first + code));
    if (code < 0)
      throw std::domain_error("nonfinite Cholesky result");
  }

public:
  explicit OrderedCholesky(int capacity, cudaStream_t stream = nullptr,
                           Reader reader = Reader::compact)
      : capacity_(ordered::capacity(capacity, reader)), stream_(stream) {
    if (capacity_ > ordered::width)
      gram_.emplace(capacity_ - ordered::width, stream_, reader);
  }

  // On success the lower triangle of column-major A contains L and b
  // contains the solution. The strict upper triangle and padding are
  // untouched. Failures may leave partial results. Return the number
  // of trailing entries completed with exact device accumulators.
  int solve(int n, double *a, int ld, double *b, Operation rounding) {
    if (n < 1 || n > capacity_ || !a || !b || ld < n || ld > INT_MAX / n ||
        (rounding != Operation::fused && rounding != Operation::subtract))
      throw std::invalid_argument("invalid ordered Cholesky arguments");
    const auto x = reinterpret_cast<std::uintptr_t>(a);
    const auto y = reinterpret_cast<std::uintptr_t>(b);
    if (x <= y ? y - x < sizeof(double) * ((n - 1) * ld + n)
               : x - y < sizeof(double) * n)
      throw std::invalid_argument("overlapping matrix and right hand side");
    constexpr int width = ordered::width;
    detail::check_cuda(cudaMemsetAsync(failure_.data, 0, sizeof(int), stream_));
    int completed = 0;
    for (int j = 0; j < n; j += width) {
      const int rows = n - j, m = rows - width;
      double *d = a + j + j * ld;
      ordered::diagonal<<<1, width, 0, stream_>>>(
          d, ld, rows < width ? rows : width, inverse_.data, failure_.data);
      detail::check_cuda(cudaGetLastError());
      if (m > 0) {
        ordered::border<<<(m + 127) / 128, 128, 0, stream_>>>(
            d, ld, rows, inverse_.data, failure_.data);
        detail::check_cuda(cudaGetLastError());
      }
      status(j);
      if (m > 0) {
        gram_->enqueue(m, d + width, ld, d + width + width * ld, ld, rounding);
        completed += gram_->finish();
      }
    }
    ordered::substitute<<<1, 1, 0, stream_>>>(a, ld, b, n, failure_.data);
    detail::check_cuda(cudaGetLastError());
    status(0);
    return completed;
  }
};
} // namespace rgsm::round24::panel256
