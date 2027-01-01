// SPDX-License-Identifier: MIT
// Lower-triangle Gram products for one column-major double panel with
// 256 columns. The scale, byte products and final rounding stay on the
// same device. Only three status integers return to the caller.
#pragma once
#include "compact24.hpp"
#include "exact256.cuh"
#include <climits>
#include <cublas_v2.h>
#include <optional>
#include <string>

namespace rgsm::round24::panel256 {
enum class Reader { adaptive, fixed, linear, compact };
enum class Operation { product, subtract, fused };

namespace detail {
struct Status {
  int invalid;
  int pending;
  int bad_addend;
};

struct Output {
  double *value;
  int ld;
  Operation operation;

  __device__ __forceinline__ u64 read(int i, int j) const {
    return u64(__double_as_longlong(value[i + std::size_t(j) * ld]));
  }

  __device__ __forceinline__ void accept(int i, int j, u64 word) const {
    const double product = __longlong_as_double(static_cast<long long>(word));
    double *cell = value + i + std::size_t(j) * ld;
    *cell =
        operation == Operation::subtract ? __dsub_rn(*cell, product) : product;
  }
};

struct Work {
  int n;
  int ld;
  const double *x;
  const RowInfo *meta;
  const Mask *masks;
  const int *channels;
  int *queue;
  Status *status;
  Output out;
};

// Each modulus is a compile-time constant. The 24 signed matrix
// products are at most 2^22 in magnitude for a 256-entry row.
template <int I>
__device__ __forceinline__ void remainders(const int *source, int stride,
                                           int *c) {
  constexpr int m = q112::moduli[I];
  const int t = source[I * stride] % m;
  c[I] = t < -m / 2 ? t + m : (2 * t >= m ? t - m : t);
  if constexpr (I < 23)
    remainders<I + 1>(source, stride, c);
}

template <Reader method, bool fused, class Plan>
__global__ void convert(Work w, Plan plan) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  const int j = blockIdx.y * blockDim.y + threadIdx.y;
  if (i >= w.n || i < j || w.status->invalid)
    return;
  const int idx = i + j * w.n;
  int c[24];
  const int pitch = (w.n + 3) & ~3;
  remainders<0>(w.channels + i + j * pitch, pitch * pitch, c);
  const RowInfo x = w.meta[i], y = w.meta[j];
  const int shift = -x.scale - y.scale;
  const auto radius = input_radius(x, y);
  q112::Integer z{};
  u64 word;
  bool certain;
  constexpr bool adaptive =
      method == Reader::adaptive || method == Reader::compact;
  u64 addend = 0;
  if constexpr (fused) {
    addend = w.out.read(i, j);
    if (((addend >> 52) & 2047) == 2047) {
      atomicExch(&w.status->bad_addend, 1);
      return;
    }
    if constexpr (adaptive)
      certain = certify_reduced_update(plan, c, shift, radius, addend, word, z);
    else {
      z = range24::recover_reduced(plan, c);
      certain = certify_update(addend, z, shift, radius, word);
    }
  } else if constexpr (adaptive) {
    const auto cert = certify_reduced_bits(plan, c, shift, radius, &z);
    certain = cert.certain;
    word = cert.value.bits;
  } else {
    z = range24::recover_reduced(plan, c);
    word = q112::rounded_bits(z, shift);
    certain = accepts_radius(z, shift, radius);
  }
  if (!certain) {
    const auto refined = coordinate_radius(w.x, w.ld, w.meta, w.masks, i, j);
    if constexpr (fused)
      certain = certify_update(addend, z, shift, refined, word);
    else
      certain = accepts_radius(z, shift, refined);
    if (!certain) {
      w.queue[atomicAdd(&w.status->pending, 1)] = idx;
      return;
    }
  }
  w.out.accept(i, j, word);
}

// Conversion and completion run in the same stream. The full queue
// fits even if every entry requires an exact dot. No thread of one
// block depends on progress in another block.
static __global__ void complete(Work w) {
  __shared__ ExactScratch s;
  const int n = w.status->pending;
  for (int k = int(blockIdx.x); k < n; k += int(gridDim.x)) {
    const int idx = w.queue[k], i = idx % w.n, j = idx / w.n;
    const bool fused = w.out.operation == Operation::fused;
    const auto addend = fused && !threadIdx.x ? w.out.read(i, j) : u64{0};
    const auto word = exact_pair(w.x, w.ld, i, j, s, fused, addend);
    if (!threadIdx.x)
      w.out.accept(i, j, word);
  }
}

inline void check_cuda(cudaError_t status) {
  if (status != cudaSuccess)
    throw std::runtime_error(cudaGetErrorString(status));
}
inline void check_blas(cublasStatus_t status) {
  if (status != CUBLAS_STATUS_SUCCESS)
    throw std::runtime_error("panel256 cuBLAS status " +
                             std::to_string(int(status)));
}

template <class T> struct Space {
  T *data{};
  explicit Space(std::size_t count) {
    check_cuda(cudaMalloc(&data, count * sizeof(T)));
  }
  Space(const Space &) = delete;
  Space &operator=(const Space &) = delete;
  ~Space() { cudaFree(data); }
};

// Materialize the residue-indexed entries only for the two table readers.
struct Lookup {
  const range24::Plan layout = range24::make_plan();
  Space<u64> entries{layout.entries.size()};
  const range24::TableView view = range24::view(layout, entries.data);

  explicit Lookup(cudaStream_t stream) {
    check_cuda(cudaMemcpyAsync(entries.data, layout.entries.data(),
                               sizeof(u64) * layout.entries.size(),
                               cudaMemcpyHostToDevice, stream));
    check_cuda(cudaStreamSynchronize(stream));
  }
};

struct Context {
  cublasHandle_t handle{};
  Context() { check_blas(cublasCreate(&handle)); }
  Context(const Context &) = delete;
  Context &operator=(const Context &) = delete;
  ~Context() { cublasDestroy(handle); }
};

inline int size(int n) {
  constexpr int limit = 9456;
  static_assert(24LL * limit * limit <= INT_MAX &&
                24LL * (limit + 4) * (limit + 4) > INT_MAX);
  if (n < 1 || n > limit)
    throw std::invalid_argument("panel256 requires 1 to 9456 rows");
  return n;
}
} // namespace detail

// Own the workspace and the cuBLAS handle. Construct and destroy on
// the same device. The caller owns the stream and keeps it alive.
// Call finish after each enqueue before using the result or reusing
// the plan. One plan supports one operation at a time.
class Gram {
  const int capacity_, storage_;
  cudaStream_t stream_;
  detail::Context context_;
  detail::Space<std::int8_t> bytes_;
  detail::Space<RowInfo> rows_;
  detail::Space<Mask> masks_;
  detail::Space<int> raw_, queue_;
  detail::Space<detail::Status> status_{1};
  const Reader default_reader_;
  std::optional<detail::Lookup> lookup_;
  std::optional<compact24::Reduced> compact_;
  const range24::LinearPlan linear_ = range24::make_linear_plan();
  bool active_ = false, submitted_ = false;

  void prepare(Reader reader) {
    if (reader == Reader::adaptive || reader == Reader::fixed) {
      if (!lookup_)
        lookup_.emplace(stream_);
    } else if (reader == Reader::compact) {
      if (!compact_)
        compact_.emplace(compact24::make_reduced());
    } else if (reader != Reader::linear) {
      throw std::invalid_argument("invalid panel256 reader");
    }
  }

  template <bool fused> void launch(const detail::Work &w, Reader reader) {
    const int n = w.n;
    const dim3 threads(32, 4), blocks((n + 31) / 32, (n + 3) / 4);
    if (reader == Reader::adaptive)
      detail::convert<Reader::adaptive, fused>
          <<<blocks, threads, 0, stream_>>>(w, lookup_->view);
    else if (reader == Reader::compact)
      detail::convert<Reader::compact, fused>
          <<<blocks, threads, 0, stream_>>>(w, *compact_);
    else if (reader == Reader::fixed)
      detail::convert<Reader::fixed, fused>
          <<<blocks, threads, 0, stream_>>>(w, lookup_->view);
    else
      detail::convert<Reader::linear, fused>
          <<<blocks, threads, 0, stream_>>>(w, linear_);
  }

public:
  // A compact or linear default avoids the lookup allocation and upload.
  // An explicit table operation prepares and caches its entries on first use.
  explicit Gram(int capacity, cudaStream_t stream = nullptr,
                Reader reader = Reader::adaptive)
      : capacity_(detail::size(capacity)), storage_((capacity_ + 3) & ~3),
        stream_(stream), bytes_(24 * 256 * storage_), rows_(capacity_),
        masks_(capacity_), raw_(24 * storage_ * storage_),
        queue_(capacity_ * (capacity_ + 1) / 2), default_reader_(reader) {
    detail::check_blas(cublasSetStream(context_.handle, stream_));
    prepare(default_reader_);
  }

  // Device storage in bytes for residue-indexed entries only.
  std::size_t lookup_bytes() const {
    return lookup_ ? sizeof(u64) * lookup_->layout.entries.size() : 0;
  }
  Gram(const Gram &) = delete;
  Gram &operator=(const Gram &) = delete;
  ~Gram() {
    if (active_)
      cudaStreamSynchronize(stream_);
  }

  // X and the lower triangle of Y must be disjoint, with column-major
  // leading dimensions ldx and ldy. X is n by 256, Y is n by n.
  // The upper triangle and padding remain untouched. The subtract
  // operation rounds the dot and the difference separately. The fused
  // operation requires finite lower entries and rounds Y-X*X' once.
  void enqueue(int n, const double *x, int ldx, double *y, int ldy,
               Operation op = Operation::product) {
    enqueue(n, x, ldx, y, ldy, op, default_reader_);
  }

  void enqueue(int n, const double *x, int ldx, double *y, int ldy,
               Operation op, Reader reader) {
    if (active_)
      throw std::logic_error("call finish before reusing a panel256 plan");
    if (!x || !y || x == y || n < 1 || n > capacity_ || ldx < n || ldy < n ||
        (op != Operation::product && op != Operation::subtract &&
         op != Operation::fused))
      throw std::invalid_argument("invalid panel256 arguments");
    prepare(reader);
    // Some integer kernels reject odd matrix dimensions even with
    // aligned strides. Pad both dimensions and ignore the extra cells.
    const int pitch = (n + 3) & ~3;
    const int cells = pitch * pitch;
    detail::Work w{n,           ldx,          x,
                   rows_.data,  masks_.data,  raw_.data,
                   queue_.data, status_.data, {y, ldy, op}};
    const int one = 1, zero = 0;
    submitted_ = false;
    active_ = true;
    detail::check_cuda(
        cudaMemsetAsync(status_.data, 0, sizeof(detail::Status), stream_));
    pack<true><<<pitch, 256, 0, stream_>>>(n, ldx, x, bytes_.data, rows_.data,
                                           masks_.data, &status_.data->invalid);
    detail::check_cuda(cudaGetLastError());
    detail::check_blas(cublasGemmStridedBatchedEx(
        context_.handle, CUBLAS_OP_T, CUBLAS_OP_N, pitch, pitch, 256, &one,
        bytes_.data, CUDA_R_8I, 256, pitch * 256, bytes_.data, CUDA_R_8I, 256,
        pitch * 256, &zero, raw_.data, CUDA_R_32I, pitch, cells, 24,
        CUBLAS_COMPUTE_32I, CUBLAS_GEMM_DEFAULT));
    if (op == Operation::fused)
      launch<true>(w, reader);
    else
      launch<false>(w, reader);
    detail::check_cuda(cudaGetLastError());
    const int workers = n < 256 ? n : 256;
    detail::complete<<<workers, 256, 0, stream_>>>(w);
    detail::check_cuda(cudaGetLastError());
    submitted_ = true;
  }

  // The result is valid only on success. Return the number of
  // lower-triangle entries that needed the exact device accumulator.
  int finish() {
    if (!active_ || !submitted_)
      throw std::logic_error("no panel256 operation");
    detail::Status status{};
    detail::check_cuda(cudaMemcpyAsync(&status, status_.data, sizeof status,
                                       cudaMemcpyDeviceToHost, stream_));
    detail::check_cuda(cudaStreamSynchronize(stream_));
    active_ = false;
    if (status.invalid)
      throw std::domain_error("nonfinite panel256 input");
    if (status.bad_addend)
      throw std::domain_error("nonfinite panel256 update");
    return status.pending;
  }
};
} // namespace rgsm::round24::panel256
