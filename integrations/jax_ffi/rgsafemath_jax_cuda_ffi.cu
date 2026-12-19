// MIT License -- Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>
//
// CUDA XLA FFI handlers. Buffers are device-resident `ffi::Buffer<ffi::F64>`
// and the stream is `ffi::PlatformStream<cudaStream_t>`. Kernels live in
// librgsafemath_cuda_ops; this translation unit only launches them.
// No host staging, no cudaMemcpy.

#include <cuda_runtime.h>

#include "xla/ffi/api/ffi.h"

#include <cstddef>
#include <cstdint>

namespace ffi = xla::ffi;

extern "C" {

int rgsafemath_cuda_repro_sum_rows_f64(
    const double *d_x, size_t rows, size_t width, double *d_out, void *stream);
int rgsafemath_cuda_sum2_rows_f64(
    const double *d_x, size_t rows, size_t width, double *d_out, void *stream);
int rgsafemath_cuda_dot2_rows_f64(
    const double *d_x, const double *d_y, size_t rows, size_t width, double *d_out, void *stream);
int rgsafemath_cuda_repro_dot_rows_f64(
    const double *d_x, const double *d_y, size_t rows, size_t width, double *d_out, void *stream);

} // extern "C"

namespace {

static ffi::Error CheckCuda(int rc, const char *what) {
    if (rc == 0) {
        return ffi::Error::Success();
    }
    return ffi::Error::Internal(what);
}

static ffi::Error ValidateRowBatchDims(
    ffi::Span<const int64_t> dx,
    ffi::Span<const int64_t> dy,
    std::size_t &width_out,
    std::size_t &count_out) {
    if (dx.size() == 0 || dy.size() + 1 != dx.size()) {
        return ffi::Error::InvalidArgument(
            "row reduction requires rank(x) >= 1 and rank(out) == rank(x) - 1");
    }
    std::size_t count = 1;
    for (std::size_t i = 0; i < dy.size(); ++i) {
        if (dx[i] != dy[i]) {
            return ffi::Error::InvalidArgument(
                "row reduction batch dimensions mismatch between input and output");
        }
        if (dy[i] < 0) {
            return ffi::Error::InvalidArgument("row reduction dimension is negative");
        }
        const std::size_t dim = static_cast<std::size_t>(dy[i]);
        if (dim != 0 && count > (static_cast<std::size_t>(-1) / dim)) {
            return ffi::Error::InvalidArgument("row reduction batch count overflows size_t");
        }
        count *= dim;
    }
    if (dx[dx.size() - 1] < 0) {
        return ffi::Error::InvalidArgument("row reduction width is negative");
    }
    const std::size_t width = static_cast<std::size_t>(dx[dx.size() - 1]);
    if (width != 0 && count > (static_cast<std::size_t>(-1) / width)) {
        return ffi::Error::InvalidArgument("row reduction index overflows size_t");
    }
    if (count > 2147483647u || width > 2147483647u) {
        return ffi::Error::InvalidArgument(
            "row batch or width exceeds the CUDA 2^31-1 grid index limit");
    }
    width_out = width;
    count_out = count;
    return ffi::Error::Success();
}

enum class CudaRowAction { Run, Done };

static ffi::Error PrepareCudaRows(
    cudaStream_t stream, std::size_t count, std::size_t width, double *dst, CudaRowAction &action) {
    if (stream == nullptr) {
        return ffi::Error::InvalidArgument("null CUDA stream; refusing the default stream");
    }
    if (count == 0) {
        action = CudaRowAction::Done;
        return ffi::Error::Success();
    }
    if (width == 0) {
        // +0 bits, on the caller stream, matching an empty CPU row sum.
        cudaError_t err = cudaMemsetAsync(dst, 0, count * sizeof(double), stream);
        if (err != cudaSuccess) {
            return ffi::Error::Internal("rgsafemath CUDA zero-width fill failed");
        }
        action = CudaRowAction::Done;
        return ffi::Error::Success();
    }
    action = CudaRowAction::Run;
    return ffi::Error::Success();
}

static ffi::Error ReproSumRowsCuda(
    cudaStream_t stream, ffi::Buffer<ffi::F64> x, ffi::ResultBuffer<ffi::F64> out) {
    std::size_t width = 0;
    std::size_t count = 0;
    if (auto err = ValidateRowBatchDims(x.dimensions(), out->dimensions(), width, count);
        err.failure()) {
        return err;
    }
    CudaRowAction action = CudaRowAction::Run;
    if (auto err = PrepareCudaRows(stream, count, width, out->typed_data(), action); err.failure()) {
        return err;
    }
    if (action == CudaRowAction::Done) {
        return ffi::Error::Success();
    }
    return CheckCuda(
        rgsafemath_cuda_repro_sum_rows_f64(
            x.typed_data(), count, width, out->typed_data(), stream),
        "rgsafemath CUDA repro_sum rows failed");
}

static ffi::Error Sum2RowsCuda(
    cudaStream_t stream, ffi::Buffer<ffi::F64> x, ffi::ResultBuffer<ffi::F64> out) {
    std::size_t width = 0;
    std::size_t count = 0;
    if (auto err = ValidateRowBatchDims(x.dimensions(), out->dimensions(), width, count);
        err.failure()) {
        return err;
    }
    CudaRowAction action = CudaRowAction::Run;
    if (auto err = PrepareCudaRows(stream, count, width, out->typed_data(), action); err.failure()) {
        return err;
    }
    if (action == CudaRowAction::Done) {
        return ffi::Error::Success();
    }
    return CheckCuda(
        rgsafemath_cuda_sum2_rows_f64(x.typed_data(), count, width, out->typed_data(), stream),
        "rgsafemath CUDA sum2 rows failed");
}

static ffi::Error ValidateDotRows(
    ffi::Buffer<ffi::F64> x,
    ffi::Buffer<ffi::F64> y,
    ffi::ResultBuffer<ffi::F64> out,
    std::size_t &width,
    std::size_t &count) {
    const auto dx = x.dimensions();
    const auto dy = y.dimensions();
    if (dx.size() != dy.size()) {
        return ffi::Error::InvalidArgument("dot rows requires equal ranks for x and y");
    }
    for (std::size_t i = 0; i < dx.size(); ++i) {
        if (dx[i] != dy[i]) {
            return ffi::Error::InvalidArgument("dot rows requires matching x and y shapes");
        }
    }
    return ValidateRowBatchDims(dx, out->dimensions(), width, count);
}

static ffi::Error Dot2RowsCuda(
    cudaStream_t stream,
    ffi::Buffer<ffi::F64> x,
    ffi::Buffer<ffi::F64> y,
    ffi::ResultBuffer<ffi::F64> out) {
    std::size_t width = 0;
    std::size_t count = 0;
    if (auto err = ValidateDotRows(x, y, out, width, count); err.failure()) {
        return err;
    }
    CudaRowAction action = CudaRowAction::Run;
    if (auto err = PrepareCudaRows(stream, count, width, out->typed_data(), action); err.failure()) {
        return err;
    }
    if (action == CudaRowAction::Done) {
        return ffi::Error::Success();
    }
    return CheckCuda(
        rgsafemath_cuda_dot2_rows_f64(
            x.typed_data(), y.typed_data(), count, width, out->typed_data(), stream),
        "rgsafemath CUDA dot2 rows failed");
}

static ffi::Error ReproDotRowsCuda(
    cudaStream_t stream,
    ffi::Buffer<ffi::F64> x,
    ffi::Buffer<ffi::F64> y,
    ffi::ResultBuffer<ffi::F64> out) {
    std::size_t width = 0;
    std::size_t count = 0;
    if (auto err = ValidateDotRows(x, y, out, width, count); err.failure()) {
        return err;
    }
    CudaRowAction action = CudaRowAction::Run;
    if (auto err = PrepareCudaRows(stream, count, width, out->typed_data(), action); err.failure()) {
        return err;
    }
    if (action == CudaRowAction::Done) {
        return ffi::Error::Success();
    }
    return CheckCuda(
        rgsafemath_cuda_repro_dot_rows_f64(
            x.typed_data(), y.typed_data(), count, width, out->typed_data(), stream),
        "rgsafemath CUDA repro_dot rows failed");
}

} // namespace

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    rgsafemath_xla_repro_sum_rows_f64,
    ReproSumRowsCuda,
    ffi::Ffi::Bind()
        .Ctx<ffi::PlatformStream<cudaStream_t>>()
        .Arg<ffi::Buffer<ffi::F64>>()
        .Ret<ffi::Buffer<ffi::F64>>());

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    rgsm_repro_rows_f64,
    ReproSumRowsCuda,
    ffi::Ffi::Bind()
        .Ctx<ffi::PlatformStream<cudaStream_t>>()
        .Arg<ffi::Buffer<ffi::F64>>()
        .Ret<ffi::Buffer<ffi::F64>>());

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    rgsafemath_xla_sum2_rows_f64,
    Sum2RowsCuda,
    ffi::Ffi::Bind()
        .Ctx<ffi::PlatformStream<cudaStream_t>>()
        .Arg<ffi::Buffer<ffi::F64>>()
        .Ret<ffi::Buffer<ffi::F64>>());

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    rgsm_sum2_rows_f64,
    Sum2RowsCuda,
    ffi::Ffi::Bind()
        .Ctx<ffi::PlatformStream<cudaStream_t>>()
        .Arg<ffi::Buffer<ffi::F64>>()
        .Ret<ffi::Buffer<ffi::F64>>());

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    rgsafemath_xla_dot2_rows_f64,
    Dot2RowsCuda,
    ffi::Ffi::Bind()
        .Ctx<ffi::PlatformStream<cudaStream_t>>()
        .Arg<ffi::Buffer<ffi::F64>>()
        .Arg<ffi::Buffer<ffi::F64>>()
        .Ret<ffi::Buffer<ffi::F64>>());

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    rgsm_dot2_rows_f64,
    Dot2RowsCuda,
    ffi::Ffi::Bind()
        .Ctx<ffi::PlatformStream<cudaStream_t>>()
        .Arg<ffi::Buffer<ffi::F64>>()
        .Arg<ffi::Buffer<ffi::F64>>()
        .Ret<ffi::Buffer<ffi::F64>>());

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    rgsafemath_xla_repro_dot_rows_f64,
    ReproDotRowsCuda,
    ffi::Ffi::Bind()
        .Ctx<ffi::PlatformStream<cudaStream_t>>()
        .Arg<ffi::Buffer<ffi::F64>>()
        .Arg<ffi::Buffer<ffi::F64>>()
        .Ret<ffi::Buffer<ffi::F64>>());

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    rgsm_repro_dot_rows_f64,
    ReproDotRowsCuda,
    ffi::Ffi::Bind()
        .Ctx<ffi::PlatformStream<cudaStream_t>>()
        .Arg<ffi::Buffer<ffi::F64>>()
        .Arg<ffi::Buffer<ffi::F64>>()
        .Ret<ffi::Buffer<ffi::F64>>());

extern "C" void rgsafemath_jax_cuda_ffi_register(void) {
    // XLA_FFI_DEFINE_HANDLER_SYMBOL exports each handler as
    // `XLA_FFI_Error *(*)(XLA_FFI_CallFrame *)`. Reference them so a
    // registration-only link keeps the symbols.
    const void *keep[] = {
        reinterpret_cast<const void *>(&rgsafemath_xla_repro_sum_rows_f64),
        reinterpret_cast<const void *>(&rgsafemath_xla_sum2_rows_f64),
        reinterpret_cast<const void *>(&rgsafemath_xla_dot2_rows_f64),
        reinterpret_cast<const void *>(&rgsafemath_xla_repro_dot_rows_f64),
        reinterpret_cast<const void *>(&rgsm_repro_rows_f64),
        reinterpret_cast<const void *>(&rgsm_sum2_rows_f64),
        reinterpret_cast<const void *>(&rgsm_dot2_rows_f64),
        reinterpret_cast<const void *>(&rgsm_repro_dot_rows_f64),
    };
    (void)keep;
}
