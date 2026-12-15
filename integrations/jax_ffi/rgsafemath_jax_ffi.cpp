// MIT License — Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>
//
// Native zero-Python-overhead XLA FFI CPU kernels for JAX (`jax.ffi`).
// Compiled against `jax.ffi.include_dir()` (`xla/ffi/api/ffi.h`) and linked
// directly to `librgsafemath.a` so `jax.jit` executes rgsafemath kernels
// natively inside the XLA runtime with zero host callback overhead.
#include "rgsafemath.h"
#include "xla/ffi/api/ffi.h"

#include <cmath>
#include <cstddef>
#include <cstdint>

namespace ffi = xla::ffi;

namespace {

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

static ffi::Error ErfcxF64Impl(
    ffi::Buffer<ffi::F64> x, ffi::ResultBuffer<ffi::F64> out) {
    const std::size_t n = static_cast<std::size_t>(x.element_count());
    const double *in_ptr = x.typed_data();
    double *out_ptr = out->typed_data();
    for (std::size_t i = 0; i < n; ++i) {
        out_ptr[i] = rgsafemath_erfcx_certified(in_ptr[i]);
    }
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

static ffi::Error LogSumExpF64Impl(
    ffi::Buffer<ffi::F64> x, ffi::ResultBuffer<ffi::F64> out) {
    const std::size_t n = static_cast<std::size_t>(x.element_count());
    out->typed_data()[0] = rgsafemath_log_sum_exp_certified(x.typed_data(), n);
    return ffi::Error::Success();
}

static ffi::Error Ozaki2MatmulF64Impl(
    ffi::Buffer<ffi::F64> a, ffi::Buffer<ffi::F64> b, ffi::ResultBuffer<ffi::F64> out) {
    auto ad = a.dimensions();
    auto bd = b.dimensions();
    if (ad.size() != 2 || bd.size() != 2 || ad[1] != bd[0]) {
        return ffi::Error::InvalidArgument("ozaki2_matmul expects matching 2D matrices");
    }
    const int32_t rc = rgsafemath_ozaki2_gemm(
        a.typed_data(),
        b.typed_data(),
        static_cast<std::size_t>(ad[0]),
        static_cast<std::size_t>(ad[1]),
        static_cast<std::size_t>(bd[1]),
        out->typed_data(),
        nullptr);
    return rc == RGSAFEMATH_OK
        ? ffi::Error::Success()
        : ffi::Error::Internal("rgsafemath_ozaki2_gemm failed");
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
    LogSumExpF64Impl,
    ffi::Ffi::Bind().Arg<ffi::Buffer<ffi::F64>>().Ret<ffi::Buffer<ffi::F64>>());

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    rgsafemath_xla_ozaki2_matmul_f64,
    Ozaki2MatmulF64Impl,
    ffi::Ffi::Bind()
        .Arg<ffi::Buffer<ffi::F64>>()
        .Arg<ffi::Buffer<ffi::F64>>()
        .Ret<ffi::Buffer<ffi::F64>>());
