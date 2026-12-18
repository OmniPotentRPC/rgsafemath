// MIT License -- Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>
//
// Native zero-Python-overhead XLA FFI CPU kernels for JAX (`jax.ffi`).
// Compiled against `jax.ffi.include_dir()` (`xla/ffi/api/ffi.h`) and linked
// directly to `librgsafemath.a` so `jax.jit`, nested `jax.vmap`, and
// `jax.grad` execute rgsafemath kernels natively inside XLA with zero Python
// host callbacks.
//
// Offline Kernel Tuner profiles may define `RGS_OMP_THREADS` and
// `RGS_ROW_TILE` at compile time (`-fopenmp -DRGS_OMP_THREADS=T -DRGS_ROW_TILE=B`)
// to parallelize independent row reductions without changing output bits.
#include "rgsafemath.h"
#include "xla/ffi/api/ffi.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>

#if defined(_OPENMP)
#include <omp.h>
#endif

namespace ffi = xla::ffi;

// Compiled defaults. RGS_OMP_THREADS / RGS_ROW_TILE environment variables
// override them at runtime. OpenMP is required for the thread count to run
// in parallel; without it the same tile loop stays serial.
#ifndef RGS_OMP_THREADS
#define RGS_OMP_THREADS 1
#endif
#ifndef RGS_ROW_TILE
#define RGS_ROW_TILE 64
#endif

namespace {

struct RowProfile {
    int threads;
    std::size_t tile;
};

static int parse_positive_int(const char *text, int fallback) {
    if (text == nullptr || text[0] == '\0') {
        return fallback;
    }
    char *end = nullptr;
    const long parsed = std::strtol(text, &end, 10);
    if (end == text || parsed <= 0 || parsed > 1000000L) {
        return fallback;
    }
    return static_cast<int>(parsed);
}

static RowProfile load_row_profile() {
    const int threads = parse_positive_int(std::getenv("RGS_OMP_THREADS"), RGS_OMP_THREADS);
    const int tile = parse_positive_int(std::getenv("RGS_ROW_TILE"), RGS_ROW_TILE);
    return RowProfile{threads > 0 ? threads : 1, static_cast<std::size_t>(tile > 0 ? tile : 1)};
}

template <typename Fn>
static void for_each_row(std::size_t count, Fn &&fn) {
    const RowProfile profile = load_row_profile();
    const std::size_t tile = profile.tile;
#if defined(_OPENMP)
    if (profile.threads > 1 && count > 1) {
        const std::size_t ntiles = (count + tile - 1) / tile;
#pragma omp parallel for schedule(static) num_threads(profile.threads)
        for (std::size_t t = 0; t < ntiles; ++t) {
            const std::size_t first = t * tile;
            const std::size_t last = std::min(count, first + tile);
            for (std::size_t i = first; i < last; ++i) {
                fn(i);
            }
        }
        return;
    }
#else
    (void)profile;
#endif
    for (std::size_t i = 0; i < count; ++i) {
        fn(i);
    }
}

static ffi::Error ReproSumF64Impl(
    ffi::Buffer<ffi::F64> x, ffi::ResultBuffer<ffi::F64> out) {
    const std::size_t n = static_cast<std::size_t>(x.element_count());
    out->typed_data()[0] = rgsafemath_repro_sum(x.typed_data(), n);
    return ffi::Error::Success();
}

static ffi::Error Sum2F64Impl(
    ffi::Buffer<ffi::F64> x, ffi::ResultBuffer<ffi::F64> out) {
    const std::size_t n = static_cast<std::size_t>(x.element_count());
    out->typed_data()[0] = rgsafemath_sum2(x.typed_data(), n);
    return ffi::Error::Success();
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
        count *= static_cast<std::size_t>(dy[i]);
    }
    width_out = static_cast<std::size_t>(dx[dx.size() - 1]);
    count_out = count;
    return ffi::Error::Success();
}

static ffi::Error ReproSumRowsF64Impl(
    ffi::Buffer<ffi::F64> x, ffi::ResultBuffer<ffi::F64> out) {
    std::size_t width = 0;
    std::size_t count = 0;
    if (auto err = ValidateRowBatchDims(x.dimensions(), out->dimensions(), width, count);
        err.failure()) {
        return err;
    }
    const double *xp = x.typed_data();
    double *yp = out->typed_data();
    for_each_row(count, [&](std::size_t i) {
        yp[i] = width ? rgsafemath_repro_sum(xp + i * width, width) : 0.0;
    });
    return ffi::Error::Success();
}

static ffi::Error Sum2RowsF64Impl(
    ffi::Buffer<ffi::F64> x, ffi::ResultBuffer<ffi::F64> out) {
    std::size_t width = 0;
    std::size_t count = 0;
    if (auto err = ValidateRowBatchDims(x.dimensions(), out->dimensions(), width, count);
        err.failure()) {
        return err;
    }
    const double *xp = x.typed_data();
    double *yp = out->typed_data();
    for_each_row(count, [&](std::size_t i) {
        yp[i] = width ? rgsafemath_sum2(xp + i * width, width) : 0.0;
    });
    return ffi::Error::Success();
}

static ffi::Error ReproDotRowsF64Impl(
    ffi::Buffer<ffi::F64> x, ffi::Buffer<ffi::F64> y, ffi::ResultBuffer<ffi::F64> out) {
    const auto dx = x.dimensions();
    const auto dy = y.dimensions();
    if (dx.size() != dy.size()) {
        return ffi::Error::InvalidArgument("repro_dot_rows requires equal ranks for x and y");
    }
    for (std::size_t i = 0; i < dx.size(); ++i) {
        if (dx[i] != dy[i]) {
            return ffi::Error::InvalidArgument("repro_dot_rows requires matching x and y shapes");
        }
    }
    std::size_t width = 0;
    std::size_t count = 0;
    if (auto err = ValidateRowBatchDims(dx, out->dimensions(), width, count); err.failure()) {
        return err;
    }
    const double *xp = x.typed_data();
    const double *yp = y.typed_data();
    double *op = out->typed_data();
    for_each_row(count, [&](std::size_t i) {
        op[i] = width ? rgsafemath_repro_dot(xp + i * width, yp + i * width, width) : 0.0;
    });
    return ffi::Error::Success();
}

static ffi::Error Dot2RowsF64Impl(
    ffi::Buffer<ffi::F64> x, ffi::Buffer<ffi::F64> y, ffi::ResultBuffer<ffi::F64> out) {
    const auto dx = x.dimensions();
    const auto dy = y.dimensions();
    if (dx.size() != dy.size()) {
        return ffi::Error::InvalidArgument("dot2_rows requires equal ranks for x and y");
    }
    for (std::size_t i = 0; i < dx.size(); ++i) {
        if (dx[i] != dy[i]) {
            return ffi::Error::InvalidArgument("dot2_rows requires matching x and y shapes");
        }
    }
    std::size_t width = 0;
    std::size_t count = 0;
    if (auto err = ValidateRowBatchDims(dx, out->dimensions(), width, count); err.failure()) {
        return err;
    }
    const double *xp = x.typed_data();
    const double *yp = y.typed_data();
    double *op = out->typed_data();
    for_each_row(count, [&](std::size_t i) {
        op[i] = width ? rgsafemath_dot2(xp + i * width, yp + i * width, width) : 0.0;
    });
    return ffi::Error::Success();
}

static ffi::Error ErfcxF64Impl(
    ffi::Buffer<ffi::F64> x, ffi::ResultBuffer<ffi::F64> out) {
    const std::size_t n = static_cast<std::size_t>(x.element_count());
    rgsafemath_erfcx_slice(x.typed_data(), out->typed_data(), n);
    return ffi::Error::Success();
}

static ffi::Error ErfcxDerivF64Impl(
    ffi::Buffer<ffi::F64> x, ffi::Buffer<ffi::F64> y, ffi::ResultBuffer<ffi::F64> out) {
    const std::size_t n = static_cast<std::size_t>(x.element_count());
    const double *xp = x.typed_data();
    const double *yp = y.typed_data();
    double *op = out->typed_data();
    constexpr double TWO_OVER_SQRT_PI_HI =
        1.1283791670955125585606992899556644260883331298828125;
    constexpr double TWO_OVER_SQRT_PI_LO =
        1.5335459613165880745464615153517486366579837705288e-17;
    constexpr double INV_SQRT_PI = 0.564189583547756286948079451560772585844;
    for (std::size_t i = 0; i < n; ++i) {
        double xi = xp[i];
        if (xi > 1.0e4) {
            double inv_x2 = 1.0 / (xi * xi);
            double poly = 1.0 + inv_x2 * (-1.5 + inv_x2 * (3.75 - 13.125 * inv_x2));
            op[i] = -(INV_SQRT_PI * inv_x2) * poly;
        } else {
            rgsafemath_eft_pair_t p = rgsafemath_two_prod_fma(2.0 * xi, yp[i]);
            rgsafemath_eft_pair_t s = rgsafemath_two_sum(p.hi, -TWO_OVER_SQRT_PI_HI);
            op[i] = s.hi + (s.lo + p.lo - TWO_OVER_SQRT_PI_LO);
        }
    }
    return ffi::Error::Success();
}

static ffi::Error LambertW0F64Impl(
    ffi::Buffer<ffi::F64> z, ffi::ResultBuffer<ffi::F64> out) {
    const std::size_t n = static_cast<std::size_t>(z.element_count());
    const double *zp = z.typed_data();
    double *op = out->typed_data();
    for (std::size_t i = 0; i < n; ++i) {
        op[i] = rgsafemath_lambert_w0_certified(zp[i]);
    }
    return ffi::Error::Success();
}

// Batch rank is the output rank. Trailing input dimensions are one reduction.
// A direct call has a scalar output (full reduction). vmap(broadcast_all)
// prepends matching batch dimensions to the input and the output.
static ffi::Error LogSumExpRowsF64Impl(
    ffi::Buffer<ffi::F64> x, ffi::ResultBuffer<ffi::F64> out) {
    const auto dx = x.dimensions();
    const auto dy = out->dimensions();
    if (dx.size() < dy.size()) {
        return ffi::Error::InvalidArgument("log_sum_exp output rank exceeds input rank");
    }
    std::size_t count = 1;
    for (std::size_t i = 0; i < dy.size(); ++i) {
        if (dx[i] != dy[i]) {
            return ffi::Error::InvalidArgument("log_sum_exp batch dimensions mismatch");
        }
        count *= static_cast<std::size_t>(dy[i]);
    }
    std::size_t width = 1;
    for (std::size_t i = dy.size(); i < dx.size(); ++i) {
        width *= static_cast<std::size_t>(dx[i]);
    }
    const double *xp = x.typed_data();
    double *yp = out->typed_data();
    for_each_row(count, [&](std::size_t i) {
        yp[i] = rgsafemath_log_sum_exp_certified(xp + i * width, width);
    });
    return ffi::Error::Success();
}

static ffi::Error Ozaki2MatmulBatchedF64Impl(
    ffi::Buffer<ffi::F64> a, ffi::Buffer<ffi::F64> b, ffi::ResultBuffer<ffi::F64> out) {
    const auto ad = a.dimensions();
    const auto bd = b.dimensions();
    const auto cd = out->dimensions();
    if (ad.size() < 2 || bd.size() < 2 || cd.size() < 2 || ad.size() != bd.size() ||
        ad.size() != cd.size()) {
        return ffi::Error::InvalidArgument(
            "ozaki2_matmul expects matching batched matrices (..., m, k) @ (..., k, n)");
    }
    const std::size_t batch_rank = ad.size() - 2;
    std::size_t batch = 1;
    for (std::size_t i = 0; i < batch_rank; ++i) {
        if (ad[i] != bd[i] || ad[i] != cd[i]) {
            return ffi::Error::InvalidArgument("ozaki2_matmul batch dimensions mismatch");
        }
        batch *= static_cast<std::size_t>(ad[i]);
    }
    const std::size_t m = static_cast<std::size_t>(ad[batch_rank]);
    const std::size_t k = static_cast<std::size_t>(ad[batch_rank + 1]);
    const std::size_t k2 = static_cast<std::size_t>(bd[batch_rank]);
    const std::size_t n = static_cast<std::size_t>(bd[batch_rank + 1]);
    if (k != k2 || static_cast<std::size_t>(cd[batch_rank]) != m ||
        static_cast<std::size_t>(cd[batch_rank + 1]) != n) {
        return ffi::Error::InvalidArgument("ozaki2_matmul matrix dimensions mismatch");
    }
    const double *ap = a.typed_data();
    const double *bp = b.typed_data();
    double *cp = out->typed_data();
    const std::size_t a_stride = m * k;
    const std::size_t b_stride = k * n;
    const std::size_t c_stride = m * n;
    for (std::size_t i = 0; i < batch; ++i) {
        const int32_t rc = rgsafemath_ozaki2_gemm(
            ap + i * a_stride,
            bp + i * b_stride,
            m,
            k,
            n,
            cp + i * c_stride,
            nullptr);
        if (rc != RGSAFEMATH_OK) {
            return ffi::Error::Internal("rgsafemath_ozaki2_gemm failed");
        }
    }
    return ffi::Error::Success();
}

} // namespace

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    rgsafemath_xla_repro_sum_f64,
    ReproSumF64Impl,
    ffi::Ffi::Bind().Arg<ffi::Buffer<ffi::F64>>().Ret<ffi::Buffer<ffi::F64>>());

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    rgsafemath_xla_sum2_f64,
    Sum2F64Impl,
    ffi::Ffi::Bind().Arg<ffi::Buffer<ffi::F64>>().Ret<ffi::Buffer<ffi::F64>>());

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    rgsafemath_xla_repro_sum_rows_f64,
    ReproSumRowsF64Impl,
    ffi::Ffi::Bind().Arg<ffi::Buffer<ffi::F64>>().Ret<ffi::Buffer<ffi::F64>>());

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    rgsafemath_xla_sum2_rows_f64,
    Sum2RowsF64Impl,
    ffi::Ffi::Bind().Arg<ffi::Buffer<ffi::F64>>().Ret<ffi::Buffer<ffi::F64>>());

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    rgsafemath_xla_repro_dot_rows_f64,
    ReproDotRowsF64Impl,
    ffi::Ffi::Bind()
        .Arg<ffi::Buffer<ffi::F64>>()
        .Arg<ffi::Buffer<ffi::F64>>()
        .Ret<ffi::Buffer<ffi::F64>>());

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    rgsm_repro_dot_rows_f64,
    ReproDotRowsF64Impl,
    ffi::Ffi::Bind()
        .Arg<ffi::Buffer<ffi::F64>>()
        .Arg<ffi::Buffer<ffi::F64>>()
        .Ret<ffi::Buffer<ffi::F64>>());

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    rgsafemath_xla_dot2_rows_f64,
    Dot2RowsF64Impl,
    ffi::Ffi::Bind()
        .Arg<ffi::Buffer<ffi::F64>>()
        .Arg<ffi::Buffer<ffi::F64>>()
        .Ret<ffi::Buffer<ffi::F64>>());

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    rgsm_dot2_rows_f64,
    Dot2RowsF64Impl,
    ffi::Ffi::Bind()
        .Arg<ffi::Buffer<ffi::F64>>()
        .Arg<ffi::Buffer<ffi::F64>>()
        .Ret<ffi::Buffer<ffi::F64>>());

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    rgsm_repro_rows_f64,
    ReproSumRowsF64Impl,
    ffi::Ffi::Bind().Arg<ffi::Buffer<ffi::F64>>().Ret<ffi::Buffer<ffi::F64>>());

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    rgsm_sum2_rows_f64,
    Sum2RowsF64Impl,
    ffi::Ffi::Bind().Arg<ffi::Buffer<ffi::F64>>().Ret<ffi::Buffer<ffi::F64>>());

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    rgsafemath_xla_erfcx_f64,
    ErfcxF64Impl,
    ffi::Ffi::Bind().Arg<ffi::Buffer<ffi::F64>>().Ret<ffi::Buffer<ffi::F64>>());

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    rgsafemath_xla_erfcx_deriv_f64,
    ErfcxDerivF64Impl,
    ffi::Ffi::Bind()
        .Arg<ffi::Buffer<ffi::F64>>()
        .Arg<ffi::Buffer<ffi::F64>>()
        .Ret<ffi::Buffer<ffi::F64>>());

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    rgsafemath_xla_lambert_w0_f64,
    LambertW0F64Impl,
    ffi::Ffi::Bind().Arg<ffi::Buffer<ffi::F64>>().Ret<ffi::Buffer<ffi::F64>>());

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    rgsafemath_xla_log_sum_exp_f64,
    LogSumExpRowsF64Impl,
    ffi::Ffi::Bind().Arg<ffi::Buffer<ffi::F64>>().Ret<ffi::Buffer<ffi::F64>>());

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    rgsafemath_xla_log_sum_exp_rows_f64,
    LogSumExpRowsF64Impl,
    ffi::Ffi::Bind().Arg<ffi::Buffer<ffi::F64>>().Ret<ffi::Buffer<ffi::F64>>());

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    rgsm_log_sum_exp_rows_f64,
    LogSumExpRowsF64Impl,
    ffi::Ffi::Bind().Arg<ffi::Buffer<ffi::F64>>().Ret<ffi::Buffer<ffi::F64>>());

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    rgsafemath_xla_ozaki2_matmul_f64,
    Ozaki2MatmulBatchedF64Impl,
    ffi::Ffi::Bind()
        .Arg<ffi::Buffer<ffi::F64>>()
        .Arg<ffi::Buffer<ffi::F64>>()
        .Ret<ffi::Buffer<ffi::F64>>());

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    rgsafemath_xla_ozaki2_matmul_batched_f64,
    Ozaki2MatmulBatchedF64Impl,
    ffi::Ffi::Bind()
        .Arg<ffi::Buffer<ffi::F64>>()
        .Arg<ffi::Buffer<ffi::F64>>()
        .Ret<ffi::Buffer<ffi::F64>>());

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    rgsm_ozaki2_matmul_batched_f64,
    Ozaki2MatmulBatchedF64Impl,
    ffi::Ffi::Bind()
        .Arg<ffi::Buffer<ffi::F64>>()
        .Arg<ffi::Buffer<ffi::F64>>()
        .Ret<ffi::Buffer<ffi::F64>>());
