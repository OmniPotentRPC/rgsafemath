// MIT License -- Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>
#ifndef RGSAFEMATH_HPP
#define RGSAFEMATH_HPP

#include "rgsafemath.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#if defined(__cplusplus) && __cplusplus >= 202002L
#include <span>
#endif

// Prevent implicit FP contraction in inline EFT helpers without leaking a
// file-scope pragma into consumer translation units and without attaching
// GCC's optimize("fp-contract=off") attribute (which blocks inlining into -O3
// callers). GCC and Clang both honor a zero-instruction SIMD register barrier.
// On Clang 18, `#pragma clang fp contract(off)` does not override
// -ffp-contract=fast, so the barrier is used on Clang as well.
namespace rgsafemath {

namespace detail {
static inline double round_barrier(double x) noexcept {
#if defined(__GNUC__) && (defined(__x86_64__) || defined(__i386__)) && defined(__SSE2__)
    __asm__ volatile("" : "+x"(x));
    return x;
#elif defined(__GNUC__) && defined(__aarch64__)
    __asm__ volatile("" : "+w"(x));
    return x;
#elif defined(__GNUC__)
    volatile double v = x;
    return v;
#else
    return x;
#endif
}
} // namespace detail

struct EftPair {
    double hi;
    double lo;
};

/// Inline header-only Knuth TwoSum (FP-contraction guarded, inlining-safe).
inline EftPair two_sum_inline(double a, double b) noexcept {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
    const double s = detail::round_barrier(a + b);
    const double v = detail::round_barrier(s - a);
    const double e = (a - detail::round_barrier(s - v)) + (b - v);
    return {s, e};
}

/// Inline header-only FMA-backed TwoProd (requires hardware/libm std::fma).
inline EftPair two_prod_fma_inline(double a, double b) noexcept {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
    const double p = detail::round_barrier(a * b);
    const double e = std::fma(a, b, -p);
    return {p, e};
}

/// Inline header-only streaming compensated Sum2 accumulator (zero FFI overhead).
class Sum2 {
public:
    constexpr Sum2() noexcept : sum_(0.0), comp_(0.0) {}
    constexpr Sum2(double s, double c) noexcept : sum_(s), comp_(c) {}

    inline void add(double x) noexcept {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
        const auto [s, e] = two_sum_inline(sum_, x);
        sum_ = s;
        comp_ += e;
    }

    inline void add_prod(double a, double b) noexcept {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
        const auto [p, ep] = two_prod_fma_inline(a, b);
        const auto [s, es] = two_sum_inline(sum_, p);
        sum_ = s;
        comp_ += es + ep;
    }

    inline void merge(const Sum2 &other) noexcept {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
        const auto [s, e] = two_sum_inline(sum_, other.sum_);
        sum_ = s;
        comp_ += e + other.comp_;
    }

    [[nodiscard]] constexpr double value() const noexcept { return sum_ + comp_; }
    [[nodiscard]] constexpr double raw_sum() const noexcept { return sum_; }
    [[nodiscard]] constexpr double raw_comp() const noexcept { return comp_; }

private:
    double sum_;
    double comp_;
};

/// Runtime check that the linked Rust core passes the IEEE-754 FP-contraction guard.
inline bool verify_no_fp_contraction() noexcept {
    return rgsafemath_verify_no_fp_contraction() != 0;
}

/// Linked library ABI version (`CARGO_PKG_VERSION` of `rgsafemath-capi`).
inline rgsafemath_version_t abi_version() noexcept { return rgsafemath_abi_version(); }

/// IEEE-754 binary64 unit roundoff `u = 2^-53`.
inline double unit_roundoff() noexcept { return rgsafemath_unit_roundoff(); }

/// ABI-backed SIMD Sum2.
inline double sum2(const double *values, std::size_t n) noexcept {
    return rgsafemath_sum2(values, n);
}

/// ABI-backed SIMD Dot2.
inline double dot2(const double *x, const double *y, std::size_t n) noexcept {
    return rgsafemath_dot2(x, y, n);
}

/// ABI-backed `K`-fold compensated summation (`k == 2` is Sum2).
inline double sum_k(const double *values, std::size_t n, std::size_t k) noexcept {
    return rgsafemath_sum_k(values, n, k);
}

/// ABI-backed Veltkamp-Dekker Dot2 (no FMA).
inline double dot2_dekker(const double *x, const double *y, std::size_t n) noexcept {
    return rgsafemath_dot2_dekker(x, y, n);
}

/// ABI-backed `K`-fold compensated dot product.
inline double dot_k(const double *x, const double *y, std::size_t n, std::size_t k) noexcept {
    return rgsafemath_dot_k(x, y, n, k);
}

/// ABI-backed Boldo-Melquiond exact FMA.
inline double exact_fma(double a, double b, double c) noexcept {
    return rgsafemath_exact_fma(a, b, c);
}

/// Elementary and special functions without libm. `rgsafemath.h` lists the largest error
/// found for each.
inline double ln_certified(double x) noexcept { return rgsafemath_ln_certified(x); }
inline double ln1p_certified(double t) noexcept { return rgsafemath_ln1p_certified(t); }
inline double exp_certified(double x) noexcept { return rgsafemath_exp_certified(x); }
inline double expm1_certified(double x) noexcept { return rgsafemath_expm1_certified(x); }
inline double atan_certified(double x) noexcept { return rgsafemath_atan_certified(x); }
inline double half_minus_atan_over_pi(double t) noexcept {
    return rgsafemath_half_minus_atan_over_pi(t);
}
inline double erfcx_certified(double x) noexcept { return rgsafemath_erfcx_certified(x); }
inline double erfc_certified(double x) noexcept { return rgsafemath_erfc_certified(x); }
inline double erf_certified(double x) noexcept { return rgsafemath_erf_certified(x); }
inline double lambert_w0_certified(double z) noexcept { return rgsafemath_lambert_w0_certified(z); }
inline double lambert_wm1_certified(double z) noexcept {
    return rgsafemath_lambert_wm1_certified(z);
}
inline double phi1_certified(double x) noexcept { return rgsafemath_phi1_certified(x); }
inline double phi2_certified(double x) noexcept { return rgsafemath_phi2_certified(x); }
inline double sinpi_certified(double x) noexcept { return rgsafemath_sinpi_certified(x); }
inline double cospi_certified(double x) noexcept { return rgsafemath_cospi_certified(x); }
inline double log_add_exp_certified(double a, double b) noexcept {
    return rgsafemath_log_add_exp_certified(a, b);
}
inline double log_sum_exp_certified(const double *xs, std::size_t n) noexcept {
    return rgsafemath_log_sum_exp_certified(xs, n);
}
inline double ln_gamma_certified(double x) noexcept { return rgsafemath_ln_gamma_certified(x); }
inline double normal_cdf_certified(double x) noexcept {
    return rgsafemath_normal_cdf_certified(x);
}
inline double normal_sf_certified(double x) noexcept { return rgsafemath_normal_sf_certified(x); }
inline double normal_pdf_certified(double x) noexcept {
    return rgsafemath_normal_pdf_certified(x);
}
inline double normal_quantile_certified(double p) noexcept {
    return rgsafemath_normal_quantile_certified(p);
}
inline double normal_isf_certified(double q) noexcept {
    return rgsafemath_normal_isf_certified(q);
}
inline double ln_beta_certified(double a, double b) noexcept {
    return rgsafemath_ln_beta_certified(a, b);
}
inline std::pair<double, double> beta_inc_certified(double a, double b, double x, double y) noexcept {
    double lower = 0.0;
    double upper = 0.0;
    rgsafemath_beta_inc_certified(a, b, x, y, &lower, &upper);
    return {lower, upper};
}
inline double student_t_sf_certified(double t, double nu) noexcept {
    return rgsafemath_student_t_sf_certified(t, nu);
}
inline double student_t_cdf_certified(double t, double nu) noexcept {
    return rgsafemath_student_t_cdf_certified(t, nu);
}
inline double student_t_quantile_certified(double p, double nu) noexcept {
    return rgsafemath_student_t_quantile_certified(p, nu);
}

/// Cancellation-free probability complement `1 - sum(probs)`.
inline double one_minus_sum(const double *probs, std::size_t n) noexcept {
    return rgsafemath_one_minus_sum(probs, n);
}

/// Certified `(sin(pi*x), cos(pi*x))`.
inline std::pair<double, double> sincospi_certified(double x) noexcept {
    double s = 0.0;
    double c = 0.0;
    rgsafemath_sincospi(x, &s, &c);
    return {s, c};
}

/// Certified `(sinh(x)/x, (x*cosh(x) - sinh(x))/x^3)`, exact `(1, 1/3)` at 0.
inline std::pair<double, double> sinhc_pair_certified(double x) noexcept {
    double sinhc = 0.0;
    double e = 0.0;
    rgsafemath_sinhc_pair(x, &sinhc, &e);
    return {sinhc, e};
}

namespace detail {

inline void require_ok(int32_t rc, const char *what) {
    if (rc != RGSAFEMATH_OK) {
        throw std::invalid_argument(what);
    }
}

/// Shape, domain, and non-finite GEV statuses are invalid arguments. A pivot
/// breakdown or a zero bordered pivot is a runtime failure.
inline void require_gev(int32_t rc, const char *what) {
    if (rc == RGSAFEMATH_OK) {
        return;
    }
    if (rc == RGSAFEMATH_ERR_PIVOT || rc == RGSAFEMATH_ERR_NOT_CONVERGED) {
        throw std::runtime_error(what);
    }
    throw std::invalid_argument(what);
}

inline std::size_t checked_prod(std::size_t left, std::size_t right, const char *what) {
    if (left != 0 && right > std::numeric_limits<std::size_t>::max() / left) {
        throw std::invalid_argument(what);
    }
    return left * right;
}

inline bool byte_ranges_overlap(
    const void *left, std::size_t left_bytes, const void *right, std::size_t right_bytes) noexcept {
    if (left == nullptr || right == nullptr || left_bytes == 0 || right_bytes == 0) {
        return false;
    }
    const auto lb = reinterpret_cast<std::uintptr_t>(left);
    const auto rb = reinterpret_cast<std::uintptr_t>(right);
    if (lb < rb) {
        return left_bytes > rb - lb;
    }
    return right_bytes > lb - rb;
}

inline void require_disjoint(
    const void *left,
    std::size_t left_n,
    const void *right,
    std::size_t right_n,
    std::size_t elem,
    const char *what) {
    const std::size_t left_bytes = checked_prod(left_n, elem, what);
    const std::size_t right_bytes = checked_prod(right_n, elem, what);
    if (byte_ranges_overlap(left, left_bytes, right, right_bytes)) {
        throw std::invalid_argument(what);
    }
}

} // namespace detail

/// Batched certified `exp`. Throws `std::invalid_argument` on a null buffer.
inline void exp_certified_slice(const double *xs, double *out, std::size_t n) {
    const char *what = "rgsafemath::exp_certified_slice failed";
    detail::require_disjoint(xs, n, out, n, sizeof(double), what);
    detail::require_ok(rgsafemath_exp_slice(xs, out, n), what);
}

/// Batched certified scaled complementary error function.
inline void erfcx_certified_slice(const double *xs, double *out, std::size_t n) {
    const char *what = "rgsafemath::erfcx_certified_slice failed";
    detail::require_disjoint(xs, n, out, n, sizeof(double), what);
    detail::require_ok(rgsafemath_erfcx_slice(xs, out, n), what);
}

/// Derivative of `erfcx` at `xs`, given `ys[i] = erfcx(xs[i])`.
inline void erfcx_deriv_slice(const double *xs, const double *ys, double *out, std::size_t n) {
    const char *what = "rgsafemath::erfcx_deriv_slice failed";
    detail::require_disjoint(xs, n, out, n, sizeof(double), what);
    detail::require_disjoint(ys, n, out, n, sizeof(double), what);
    detail::require_ok(rgsafemath_erfcx_deriv_slice(xs, ys, out, n), what);
}

/// Batched certified `phi1`.
inline void phi1_certified_slice(const double *xs, double *out, std::size_t n) {
    const char *what = "rgsafemath::phi1_certified_slice failed";
    detail::require_disjoint(xs, n, out, n, sizeof(double), what);
    detail::require_ok(rgsafemath_phi1_slice(xs, out, n), what);
}

/// Batched certified `phi2`.
inline void phi2_certified_slice(const double *xs, double *out, std::size_t n) {
    const char *what = "rgsafemath::phi2_certified_slice failed";
    detail::require_disjoint(xs, n, out, n, sizeof(double), what);
    detail::require_ok(rgsafemath_phi2_slice(xs, out, n), what);
}

/// Batched certified `sin(pi*x)`.
inline void sinpi_certified_slice(const double *xs, double *out, std::size_t n) {
    const char *what = "rgsafemath::sinpi_certified_slice failed";
    detail::require_disjoint(xs, n, out, n, sizeof(double), what);
    detail::require_ok(rgsafemath_sinpi_slice(xs, out, n), what);
}

/// Batched certified `cos(pi*x)`.
inline void cospi_certified_slice(const double *xs, double *out, std::size_t n) {
    const char *what = "rgsafemath::cospi_certified_slice failed";
    detail::require_disjoint(xs, n, out, n, sizeof(double), what);
    detail::require_ok(rgsafemath_cospi_slice(xs, out, n), what);
}

/// Batched certified `(sin(pi*x), cos(pi*x))`.
inline void sincospi_certified_slice(
    const double *xs, std::size_t n, double *s_out, double *c_out) {
    const char *what = "rgsafemath::sincospi_certified_slice failed";
    detail::require_disjoint(xs, n, s_out, n, sizeof(double), what);
    detail::require_disjoint(xs, n, c_out, n, sizeof(double), what);
    detail::require_disjoint(s_out, n, c_out, n, sizeof(double), what);
    rgsafemath_sincospi_slice(xs, n, s_out, c_out);
}

/// Rank-invariant, bit-exact reproducible superaccumulator (MPI / OpenMP safe).
class ReproAcc {
public:
    ReproAcc() noexcept : raw_(rgsafemath_repro_acc_init()) {}
    inline void add(double x) noexcept { rgsafemath_repro_acc_add(&raw_, x); }
    inline void add_slice(const double *xs, std::size_t n) noexcept {
        rgsafemath_repro_acc_add_slice(&raw_, xs, n);
    }
    inline void add_prod(double a, double b) noexcept { rgsafemath_repro_acc_add_prod(&raw_, a, b); }
    inline void merge(const ReproAcc &other) noexcept {
        rgsafemath_repro_acc_merge(&raw_, &other.raw_);
    }
    [[nodiscard]] inline double finalize() const noexcept {
        return rgsafemath_repro_acc_finalize(&raw_);
    }
    [[nodiscard]] rgsafemath_repro_acc_t &raw() noexcept { return raw_; }
    [[nodiscard]] const rgsafemath_repro_acc_t &raw() const noexcept { return raw_; }

private:
    rgsafemath_repro_acc_t raw_;
};

inline double repro_sum(const double *xs, std::size_t n) noexcept {
    return rgsafemath_repro_sum(xs, n);
}
inline double repro_dot(const double *x, const double *y, std::size_t n) noexcept {
    return rgsafemath_repro_dot(x, y, n);
}
inline double sum_f16(const std::uint16_t *bits, std::size_t n) noexcept {
    return rgsafemath_sum_f16(bits, n);
}
inline double sum_bf16(const std::uint16_t *bits, std::size_t n) noexcept {
    return rgsafemath_sum_bf16(bits, n);
}
inline double repro_sum_f16(const std::uint16_t *bits, std::size_t n) noexcept {
    return rgsafemath_repro_sum_f16(bits, n);
}
inline double repro_sum_bf16(const std::uint16_t *bits, std::size_t n) noexcept {
    return rgsafemath_repro_sum_bf16(bits, n);
}

struct OzakiDotResult {
    double value;
    double abs_bound;
};

inline OzakiDotResult ozaki2_dot(const double *x, const double *y, std::size_t n) {
    double v = 0.0, b = 0.0;
    const int32_t rc = rgsafemath_ozaki2_dot(x, y, n, &v, &b);
    if (rc != RGSAFEMATH_OK) {
        throw std::invalid_argument("rgsafemath::ozaki2_dot failed");
    }
    return {v, b};
}

struct OzakiGemmResult {
    std::vector<double> value;
    std::vector<double> abs_bound;
};

/// Row-major `C = A * B` with `A` stored `m x k` and `B` stored `k x n`.
inline OzakiGemmResult ozaki2_gemm(
    const double *a, const double *b, std::size_t m, std::size_t k, std::size_t n) {
    const char *what = "rgsafemath::ozaki2_gemm failed";
    (void)detail::checked_prod(m, k, what);
    (void)detail::checked_prod(k, n, what);
    const std::size_t mn = detail::checked_prod(m, n, what);
    OzakiGemmResult res;
    res.value.resize(mn);
    res.abs_bound.resize(mn);
    const int32_t rc = rgsafemath_ozaki2_gemm(
        a,
        b,
        m,
        k,
        n,
        mn == 0 ? nullptr : res.value.data(),
        mn == 0 ? nullptr : res.abs_bound.data());
    if (rc != RGSAFEMATH_OK) {
        throw std::invalid_argument("rgsafemath::ozaki2_gemm failed");
    }
    return res;
}

/// Column-major `C = A * B` with `A` stored `m x k` and `B` stored `k x n`.
inline OzakiGemmResult ozaki2_gemm_cm(
    const double *a, const double *b, std::size_t m, std::size_t k, std::size_t n) {
    const char *what = "rgsafemath::ozaki2_gemm_cm failed";
    (void)detail::checked_prod(m, k, what);
    (void)detail::checked_prod(k, n, what);
    const std::size_t mn = detail::checked_prod(m, n, what);
    OzakiGemmResult res;
    res.value.resize(mn);
    res.abs_bound.resize(mn);
    const int32_t rc = rgsafemath_ozaki2_gemm_cm(
        a,
        b,
        m,
        k,
        n,
        mn == 0 ? nullptr : res.value.data(),
        mn == 0 ? nullptr : res.abs_bound.data());
    if (rc != RGSAFEMATH_OK) {
        throw std::invalid_argument(what);
    }
    return res;
}

/// Row-major compensated matrix-vector product `out = A * x`.
inline void gemv_dot2(
    const double *a, std::size_t m, std::size_t k, const double *x, double *out) {
    const char *what = "rgsafemath::gemv_dot2 failed";
    const std::size_t mk = detail::checked_prod(m, k, what);
    detail::require_disjoint(a, mk, out, m, sizeof(double), what);
    detail::require_disjoint(x, k, out, m, sizeof(double), what);
    detail::require_ok(rgsafemath_gemv_dot2(a, m, k, x, out), what);
}

/// Column-major compensated matrix-vector product `out = A * x`.
inline void gemv_dot2_cm(
    const double *a, std::size_t m, std::size_t k, const double *x, double *out) {
    const char *what = "rgsafemath::gemv_dot2_cm failed";
    const std::size_t mk = detail::checked_prod(m, k, what);
    detail::require_disjoint(a, mk, out, m, sizeof(double), what);
    detail::require_disjoint(x, k, out, m, sizeof(double), what);
    detail::require_ok(rgsafemath_gemv_dot2_cm(a, m, k, x, out), what);
}

/// Row-major compensated matrix-matrix product `out = A * B`.
inline void gemm_dot2(
    const double *a,
    const double *b,
    std::size_t m,
    std::size_t k,
    std::size_t n,
    double *out) {
    const char *what = "rgsafemath::gemm_dot2 failed";
    const std::size_t mk = detail::checked_prod(m, k, what);
    const std::size_t kn = detail::checked_prod(k, n, what);
    const std::size_t mn = detail::checked_prod(m, n, what);
    detail::require_disjoint(a, mk, out, mn, sizeof(double), what);
    detail::require_disjoint(b, kn, out, mn, sizeof(double), what);
    detail::require_ok(rgsafemath_gemm_dot2(a, b, m, k, n, out), what);
}

/// Column-major compensated matrix-matrix product `out = A * B`.
inline void gemm_dot2_cm(
    const double *a,
    const double *b,
    std::size_t m,
    std::size_t k,
    std::size_t n,
    double *out) {
    const char *what = "rgsafemath::gemm_dot2_cm failed";
    const std::size_t mk = detail::checked_prod(m, k, what);
    const std::size_t kn = detail::checked_prod(k, n, what);
    const std::size_t mn = detail::checked_prod(m, n, what);
    detail::require_disjoint(a, mk, out, mn, sizeof(double), what);
    detail::require_disjoint(b, kn, out, mn, sizeof(double), what);
    detail::require_ok(rgsafemath_gemm_dot2_cm(a, b, m, k, n, out), what);
}

/// Move-only RAII wrapper for opt-in logical-order binary64 reductions (`RGO1`).
///
/// Order-independent exact summation (`repro_sum` / `ReproAcc`) remains the
/// default reduction contract; use `OrderedF64` only when logical pairing order
/// is part of the calculation.
class OrderedF64 {
public:
    enum class Op : std::uint8_t {
        Sum = RGSAFEMATH_ORDERED_SUM,
        Product = RGSAFEMATH_ORDERED_PRODUCT,
        Difference = RGSAFEMATH_ORDERED_DIFFERENCE,
    };

    OrderedF64(std::uint64_t stream, std::uint64_t length, Op op = Op::Sum)
        : handle_(rgsafemath_ordered_new(stream, length, static_cast<std::uint8_t>(op))) {
        if (!handle_) {
            throw std::invalid_argument("rgsafemath::OrderedF64 invalid stream parameters");
        }
    }

    ~OrderedF64() noexcept {
        if (handle_) {
            rgsafemath_ordered_free(handle_);
        }
    }

    OrderedF64(const OrderedF64 &) = delete;
    OrderedF64 &operator=(const OrderedF64 &) = delete;

    OrderedF64(OrderedF64 &&other) noexcept : handle_(std::exchange(other.handle_, nullptr)) {}

    OrderedF64 &operator=(OrderedF64 &&other) noexcept {
        if (this != &other) {
            if (handle_) {
                rgsafemath_ordered_free(handle_);
            }
            handle_ = std::exchange(other.handle_, nullptr);
        }
        return *this;
    }

    void push_bits(std::uint64_t index, std::uint64_t bits) {
        if (rgsafemath_ordered_push_bits(handle_, index, bits) != 0) {
            throw std::invalid_argument("rgsafemath::OrderedF64::push_bits failed");
        }
    }

    void push_span_bits(std::uint64_t start, const std::uint64_t *bits, std::size_t n) {
        if (rgsafemath_ordered_push_span_bits(handle_, start, bits, n) != 0) {
            throw std::invalid_argument("rgsafemath::OrderedF64::push_span_bits failed");
        }
    }

    void merge(const OrderedF64 &other) {
        if (rgsafemath_ordered_merge(handle_, other.handle_) != 0) {
            throw std::invalid_argument("rgsafemath::OrderedF64::merge failed");
        }
    }

    [[nodiscard]] std::uint64_t finish_bits() const {
        std::uint64_t out = 0;
        if (rgsafemath_ordered_finish_bits(handle_, &out) != 0) {
            throw std::invalid_argument("rgsafemath::OrderedF64::finish_bits failed");
        }
        return out;
    }

    [[nodiscard]] std::vector<std::uint8_t> to_wire() const {
        const std::size_t sz = rgsafemath_ordered_wire_size(handle_);
        std::vector<std::uint8_t> buf(sz);
        if (sz == 0 || rgsafemath_ordered_write_wire(handle_, buf.data(), buf.size()) != 0) {
            throw std::runtime_error("rgsafemath::OrderedF64::to_wire failed");
        }
        return buf;
    }

    [[nodiscard]] static OrderedF64 from_wire(const std::uint8_t *data, std::size_t n) {
        rgsafemath_ordered_t *raw = rgsafemath_ordered_from_wire(data, n);
        if (!raw) {
            throw std::invalid_argument("rgsafemath::OrderedF64::from_wire failed");
        }
        return OrderedF64(raw);
    }

private:
    explicit OrderedF64(rgsafemath_ordered_t *raw) noexcept : handle_(raw) {}
    rgsafemath_ordered_t *handle_;
};

/// Exact row-major dense residual `C - A * B` with a single nearest-even rounding.
inline std::vector<double> gemm_exact_residual(
    const double *a,
    const double *b,
    const double *c,
    std::size_t m,
    std::size_t k,
    std::size_t n) {
    const char *what = "rgsafemath::gemm_exact_residual failed";
    (void)detail::checked_prod(m, k, what);
    (void)detail::checked_prod(k, n, what);
    const std::size_t mn = detail::checked_prod(m, n, what);
    std::vector<double> out(mn);
    detail::require_ok(
        rgsafemath_gemm_exact_residual(a, b, c, m, k, n, out.empty() ? nullptr : out.data()),
        what);
    return out;
}

/// Exact column-major dense residual `C - A * B` with a single nearest-even rounding.
inline std::vector<double> gemm_exact_residual_cm(
    const double *a,
    const double *b,
    const double *c,
    std::size_t m,
    std::size_t k,
    std::size_t n) {
    const char *what = "rgsafemath::gemm_exact_residual_cm failed";
    (void)detail::checked_prod(m, k, what);
    (void)detail::checked_prod(k, n, what);
    const std::size_t mn = detail::checked_prod(m, n, what);
    std::vector<double> out(mn);
    detail::require_ok(
        rgsafemath_gemm_exact_residual_cm(a, b, c, m, k, n, out.empty() ? nullptr : out.data()),
        what);
    return out;
}

/// Selectable same-bit exact binary64 GEMM (`A * B`, single nearest-even rounding).
enum class ExactGemmBackend : std::uint32_t {
    Auto = RGSAFEMATH_EXACT_GEMM_AUTO,
    BoundedLimbs = RGSAFEMATH_EXACT_GEMM_BOUNDED_LIMBS,
    OutputLatticeCrt = RGSAFEMATH_EXACT_GEMM_OUTPUT_LATTICE_CRT,
    OutputLatticeCrtSparseLowByte = RGSAFEMATH_EXACT_GEMM_OUTPUT_LATTICE_CRT_SPARSE_LOW_BYTE,
    SparsePanel = RGSAFEMATH_EXACT_GEMM_SPARSE_PANEL,
};

enum class CenterMode : std::uint32_t {
    Zero = RGSAFEMATH_CENTER_ZERO,
    Fp32 = RGSAFEMATH_CENTER_FP32,
    Fp64 = RGSAFEMATH_CENTER_FP64,
    Mean = RGSAFEMATH_CENTER_MEAN,
    MeanFp32 = RGSAFEMATH_CENTER_MEAN_FP32,
    MeanFp64 = RGSAFEMATH_CENTER_MEAN_FP64,
};

/// Exact i128 product. `hi` is the signed high limb and `lo` the low limb.
struct CenteredCrtI128 {
    std::vector<std::int64_t> hi;
    std::vector<std::uint64_t> lo;
    std::size_t moduli_used = 0;
};

inline CenteredCrtI128 centered_crt_gemm_i64(
    const std::int64_t *a,
    const std::int64_t *b,
    std::size_t m,
    std::size_t k,
    std::size_t n,
    CenterMode mode = CenterMode::Mean) {
    const char *what = "rgsafemath::centered_crt_gemm_i64 failed";
    (void)detail::checked_prod(m, k, what);
    (void)detail::checked_prod(k, n, what);
    const std::size_t mn = detail::checked_prod(m, n, what);
    CenteredCrtI128 out;
    out.hi.resize(mn);
    out.lo.resize(mn);
    detail::require_ok(
        rgsafemath_centered_crt_gemm_i64(
            a,
            b,
            m,
            k,
            n,
            static_cast<std::uint32_t>(mode),
            mn == 0 ? nullptr : out.hi.data(),
            mn == 0 ? nullptr : out.lo.data(),
            &out.moduli_used),
        what);
    return out;
}

struct OutputLatticePacked {
    std::vector<std::uint8_t> packed;
    std::vector<std::uint16_t> moduli;
    std::int32_t lattice_exp = 0;
    bool covered = false;
};

/// Row-major residue packing for `A` (`m x k`) and `B` (`k x n`).
inline OutputLatticePacked output_lattice_pack_residues(
    const double *a,
    const double *b,
    std::size_t m,
    std::size_t k,
    std::size_t n,
    bool use_sparse_low_byte = false) {
    const char *what = "rgsafemath::output_lattice_pack_residues failed";
    (void)detail::checked_prod(m, k, what);
    (void)detail::checked_prod(k, n, what);
    const std::size_t mn = detail::checked_prod(m, n, what);
    std::size_t nmod = 0;
    std::int32_t lattice_exp = 0;
    std::int32_t covered = 0;
    detail::require_ok(
        rgsafemath_output_lattice_pack_residues(
            a,
            b,
            m,
            k,
            n,
            use_sparse_low_byte ? 1 : 0,
            nullptr,
            0,
            nullptr,
            0,
            &nmod,
            &lattice_exp,
            &covered),
        "rgsafemath::output_lattice_pack_residues failed");
    OutputLatticePacked out;
    out.lattice_exp = lattice_exp;
    out.covered = covered != 0;
    if (!out.covered || nmod == 0) {
        return out;
    }
    const std::size_t need = detail::checked_prod(nmod, mn, what);
    out.packed.resize(need);
    out.moduli.resize(nmod);
    detail::require_ok(
        rgsafemath_output_lattice_pack_residues(
            a,
            b,
            m,
            k,
            n,
            use_sparse_low_byte ? 1 : 0,
            out.packed.data(),
            out.packed.size(),
            out.moduli.data(),
            out.moduli.size(),
            &nmod,
            &out.lattice_exp,
            &covered),
        "rgsafemath::output_lattice_pack_residues failed");
    out.covered = covered != 0;
    return out;
}

inline void output_lattice_mod_add_inplace(
    std::uint8_t *acc, const std::uint8_t *rhs, std::size_t n, std::uint16_t modulus) {
    const char *what = "rgsafemath::output_lattice_mod_add_inplace failed";
    detail::require_disjoint(acc, n, rhs, n, sizeof(std::uint8_t), what);
    rgsafemath_output_lattice_mod_add_inplace(acc, rhs, n, modulus);
}

inline std::vector<double> output_lattice_finalize_from_residues(
    const std::uint16_t *moduli,
    std::size_t nmod,
    const std::uint8_t *packed,
    std::size_t m,
    std::size_t n,
    std::int32_t lattice_exp) {
    const char *what = "rgsafemath::output_lattice_finalize_from_residues failed";
    const std::size_t mn = detail::checked_prod(m, n, what);
    (void)detail::checked_prod(nmod, mn, what);
    std::vector<double> out(mn);
    detail::require_ok(
        rgsafemath_output_lattice_finalize_from_residues(
            moduli, nmod, packed, m, n, lattice_exp, out.empty() ? nullptr : out.data()),
        what);
    return out;
}

struct GoalCertGpPosterior {
    std::vector<double> mean_center;
    std::vector<double> mean_half_width;
    std::vector<double> var_lo;
    std::vector<double> var_hi;
    std::vector<double> var_width;
    std::vector<std::uint8_t> unfinished;
};

inline GoalCertGpPosterior goal_cert_gp_posterior(
    const double *k_mat,
    const double *b_mat,
    const double *x_mat,
    const double *noise_floor,
    const double *k_star_diag,
    std::size_t n,
    std::size_t m_rhs,
    double tau_mu = 0.0,
    double tau_var = 0.0,
    bool write_unfinished = false) {
    if (m_rhs < 2) {
        throw std::invalid_argument("rgsafemath::goal_cert_gp_posterior failed");
    }
    const std::size_t q = m_rhs - 1;
    GoalCertGpPosterior out;
    out.mean_center.resize(q);
    out.mean_half_width.resize(q);
    out.var_lo.resize(q);
    out.var_hi.resize(q);
    out.var_width.resize(q);
    if (write_unfinished) {
        out.unfinished.resize(q);
    }
    detail::require_ok(
        rgsafemath_goal_cert_gp_posterior(
            k_mat,
            b_mat,
            x_mat,
            noise_floor,
            k_star_diag,
            n,
            m_rhs,
            tau_mu,
            tau_var,
            out.mean_center.data(),
            out.mean_half_width.data(),
            out.var_lo.data(),
            out.var_hi.data(),
            out.var_width.data(),
            write_unfinished ? out.unfinished.data() : nullptr),
        "rgsafemath::goal_cert_gp_posterior failed");
    return out;
}

/// Column-major sharp Loewner posterior bounds (`K`, `B`, `X` column-major).
inline GoalCertGpPosterior goal_cert_gp_posterior_cm(
    const double *k_mat,
    const double *b_mat,
    const double *x_mat,
    const double *noise_floor,
    const double *k_star_diag,
    std::size_t n,
    std::size_t m_rhs,
    double tau_mu = 0.0,
    double tau_var = 0.0,
    bool write_unfinished = false) {
    if (m_rhs < 2) {
        throw std::invalid_argument("rgsafemath::goal_cert_gp_posterior_cm failed");
    }
    const std::size_t q = m_rhs - 1;
    GoalCertGpPosterior out;
    out.mean_center.resize(q);
    out.mean_half_width.resize(q);
    out.var_lo.resize(q);
    out.var_hi.resize(q);
    out.var_width.resize(q);
    if (write_unfinished) {
        out.unfinished.resize(q);
    }
    detail::require_ok(
        rgsafemath_goal_cert_gp_posterior_cm(
            k_mat,
            b_mat,
            x_mat,
            noise_floor,
            k_star_diag,
            n,
            m_rhs,
            tau_mu,
            tau_var,
            out.mean_center.data(),
            out.mean_half_width.data(),
            out.var_lo.data(),
            out.var_hi.data(),
            out.var_width.data(),
            write_unfinished ? out.unfinished.data() : nullptr),
        "rgsafemath::goal_cert_gp_posterior_cm failed");
    return out;
}

struct GoalCertRefine {
    GoalCertGpPosterior bounds;
    std::size_t rounds_used = 0;
    std::size_t column_updates = 0;
    bool converged = false;
};

inline GoalCertRefine goal_cert_pcg_refine(
    const double *k_mat,
    const double *sigma2,
    const double *l_mat,
    const double *b_mat,
    const double *k_star_star,
    double tau_mu,
    double tau_var,
    std::size_t max_rounds,
    std::size_t n,
    std::size_t m_rhs) {
    if (m_rhs < 2) {
        throw std::invalid_argument("rgsafemath::goal_cert_pcg_refine failed");
    }
    const std::size_t q = m_rhs - 1;
    GoalCertRefine out;
    out.bounds.mean_center.resize(q);
    out.bounds.mean_half_width.resize(q);
    out.bounds.var_lo.resize(q);
    out.bounds.var_hi.resize(q);
    out.bounds.var_width.resize(q);
    std::int32_t converged = 0;
    detail::require_gev(
        rgsafemath_goal_cert_pcg_refine(
            k_mat,
            sigma2,
            l_mat,
            b_mat,
            k_star_star,
            tau_mu,
            tau_var,
            max_rounds,
            n,
            m_rhs,
            out.bounds.mean_center.data(),
            out.bounds.mean_half_width.data(),
            out.bounds.var_lo.data(),
            out.bounds.var_hi.data(),
            out.bounds.var_width.data(),
            &out.rounds_used,
            &out.column_updates,
            &converged),
        "rgsafemath::goal_cert_pcg_refine failed");
    out.converged = converged != 0;
    return out;
}

/// Column-major goal-certified PCG (`K`, `L`, `B` column-major).
inline GoalCertRefine goal_cert_pcg_refine_cm(
    const double *k_mat,
    const double *sigma2,
    const double *l_mat,
    const double *b_mat,
    const double *k_star_star,
    double tau_mu,
    double tau_var,
    std::size_t max_rounds,
    std::size_t n,
    std::size_t m_rhs) {
    if (m_rhs < 2) {
        throw std::invalid_argument("rgsafemath::goal_cert_pcg_refine_cm failed");
    }
    const std::size_t q = m_rhs - 1;
    GoalCertRefine out;
    out.bounds.mean_center.resize(q);
    out.bounds.mean_half_width.resize(q);
    out.bounds.var_lo.resize(q);
    out.bounds.var_hi.resize(q);
    out.bounds.var_width.resize(q);
    std::int32_t converged = 0;
    detail::require_gev(
        rgsafemath_goal_cert_pcg_refine_cm(
            k_mat,
            sigma2,
            l_mat,
            b_mat,
            k_star_star,
            tau_mu,
            tau_var,
            max_rounds,
            n,
            m_rhs,
            out.bounds.mean_center.data(),
            out.bounds.mean_half_width.data(),
            out.bounds.var_lo.data(),
            out.bounds.var_hi.data(),
            out.bounds.var_width.data(),
            &out.rounds_used,
            &out.column_updates,
            &converged),
        "rgsafemath::goal_cert_pcg_refine_cm failed");
    out.converged = converged != 0;
    return out;
}

inline std::vector<double> exact_gemm(
    const double *a,
    const double *b,
    std::size_t m,
    std::size_t k,
    std::size_t n,
    ExactGemmBackend backend = ExactGemmBackend::Auto) {
    const char *what = "rgsafemath::exact_gemm failed";
    (void)detail::checked_prod(m, k, what);
    (void)detail::checked_prod(k, n, what);
    const std::size_t mn = detail::checked_prod(m, n, what);
    std::vector<double> out(mn);
    detail::require_ok(
        rgsafemath_exact_gemm(
            a, b, m, k, n, static_cast<std::uint32_t>(backend), out.empty() ? nullptr : out.data()),
        what);
    return out;
}

/// Column-major selectable same-bit exact binary64 GEMM (`A * B`).
inline std::vector<double> exact_gemm_cm(
    const double *a,
    const double *b,
    std::size_t m,
    std::size_t k,
    std::size_t n,
    ExactGemmBackend backend = ExactGemmBackend::Auto) {
    const char *what = "rgsafemath::exact_gemm_cm failed";
    (void)detail::checked_prod(m, k, what);
    (void)detail::checked_prod(k, n, what);
    const std::size_t mn = detail::checked_prod(m, n, what);
    std::vector<double> out(mn);
    detail::require_ok(
        rgsafemath_exact_gemm_cm(
            a, b, m, k, n, static_cast<std::uint32_t>(backend), out.empty() ? nullptr : out.data()),
        what);
    return out;
}

/// Overflow-free Euclidean 2-norm (Blue 1978 / Kahan).
inline double blue_norm2(const double *x, std::size_t n) noexcept {
    return rgsafemath_blue_norm2(x, n);
}

/// Batched Euclidean 2-norms for each row of a contiguous row-major `rows x cols` matrix.
inline void blue_norm2_rows(
    const double *data, std::size_t rows, std::size_t cols, double *out) {
    const char *what = "rgsafemath::blue_norm2_rows failed";
    const std::size_t total = detail::checked_prod(rows, cols, what);
    detail::require_disjoint(data, total, out, rows, sizeof(double), what);
    detail::require_ok(rgsafemath_blue_norm2_rows(data, rows, cols, out), what);
}

/// Singularity-free angle in `[0, pi]` between `x` and `y`.
inline double angle_rad(const double *x, const double *y, std::size_t n) noexcept {
    return rgsafemath_angle_rad(x, y, n);
}

/// Unsigned acute angle in `[0, pi/2]` between `x` and `y`.
inline double acute_angle_rad(const double *x, const double *y, std::size_t n) noexcept {
    return rgsafemath_acute_angle_rad(x, y, n);
}

/// Principal angles in `[0, pi/2]` (ascending) between column-major bases.
inline std::vector<double> subspace_angles_rad(
    const double *q_a, const double *q_b, std::size_t m, std::size_t pa, std::size_t pb) {
    if (pa == 0 || pb == 0) {
        throw std::invalid_argument("rgsafemath::subspace_angles_rad failed");
    }
    const char *what = "rgsafemath::subspace_angles_rad failed";
    (void)detail::checked_prod(m, pa, what);
    (void)detail::checked_prod(m, pb, what);
    const std::size_t k = pa < pb ? pa : pb;
    std::vector<double> angles(k);
    detail::require_ok(
        rgsafemath_subspace_angles_rad(q_a, q_b, m, pa, pb, angles.data()),
        "rgsafemath::subspace_angles_rad failed");
    return angles;
}

/// Cancellation-free `ln(1 - exp(-a))` for `a > 0` (Machler 2012).
inline double log1mexp(double a) noexcept { return rgsafemath_log1mexp(a); }

/// Overflow-free `ln(sinh(x))` for `x > 0`.
inline double log_sinh_positive(double x) noexcept { return rgsafemath_log_sinh_positive(x); }

/// Cancellation-free `arccos(x) / sqrt(1 - x^2)` on `(-1, 1]`.
inline double asinc_certified(double x) noexcept { return rgsafemath_asinc_certified(x); }

/// Analytic derivative of `asinc_certified`.
inline double asinc_deriv_certified(double x) noexcept {
    return rgsafemath_asinc_deriv_certified(x);
}

/// Faithfully rounded summation (Rump-Ogita-Oishi).
inline double fast_acc_sum(const double *xs, std::size_t n) noexcept {
    return rgsafemath_fast_acc_sum(xs, n);
}

/// Exact sign of `sum(xs)`: `-1`, `0`, or `+1`.
inline int8_t exact_sum_sign(const double *xs, std::size_t n) noexcept {
    return rgsafemath_exact_sum_sign(xs, n);
}

/// Block summation (Blanchard-Higham-Mary FABsum).
inline double fab_sum(const double *xs, std::size_t n, std::size_t block_size) noexcept {
    return rgsafemath_fab_sum(xs, n, block_size);
}

struct WelfordPopResult {
    double mean;
    double var_pop;
};

/// Welford population mean and variance. Throws on a null buffer.
inline WelfordPopResult welford_variance_pop(const double *xs, std::size_t n) {
    WelfordPopResult result{0.0, 0.0};
    detail::require_ok(
        rgsafemath_welford_variance_pop(xs, n, &result.mean, &result.var_pop),
        "rgsafemath::welford_variance_pop failed");
    return result;
}

/// Real roots of `a x^2 + b x + c = 0`, ordered `r_min <= r_max`.
/// Empty when there is no real root.
inline std::optional<std::pair<double, double>> solve_quadratic_real(double a, double b, double c) {
    double r1 = 0.0;
    double r2 = 0.0;
    if (rgsafemath_solve_quadratic_real(a, b, c, &r1, &r2) != RGSAFEMATH_OK) {
        return std::nullopt;
    }
    return std::optional<std::pair<double, double>>{std::in_place, r1, r2};
}

/// Kahan's sorted Heron formula for a triangle with sides `a, b, c`.
inline double kahan_triangle_area(double a, double b, double c) noexcept {
    return rgsafemath_kahan_triangle_area(a, b, c);
}

/// Compensated Horner evaluation, descending powers.
inline double comp_horner(const double *coeffs, std::size_t n_coeffs, double x) noexcept {
    return rgsafemath_comp_horner(coeffs, n_coeffs, x);
}

struct ClenshawResult {
    double value;
    double error_bound;
};

/// Compensated Clenshaw evaluation of `sum coeffs[k] T_k(x)`.
inline ClenshawResult comp_clenshaw(const double *coeffs, std::size_t n, double x) noexcept {
    ClenshawResult result{0.0, 0.0};
    result.value = rgsafemath_comp_clenshaw(coeffs, n, x, &result.error_bound);
    return result;
}

/// Overflow-safe complex division `(ar + i ai) / (br + i bi)`.
inline std::pair<double, double> robust_complex_div(double ar, double ai, double br, double bi) {
    double re = 0.0;
    double im = 0.0;
    detail::require_ok(
        rgsafemath_robust_complex_div(ar, ai, br, bi, &re, &im),
        "rgsafemath::robust_complex_div failed");
    return {re, im};
}

struct GivensRotation {
    double c;
    double s;
    double r;
};

/// Overflow-safe Givens rotation `(c, s, r)` (Anderson, ACM TOMS 2017).
inline GivensRotation safe_givens(double f, double g) {
    GivensRotation gvn{0.0, 0.0, 0.0};
    detail::require_ok(
        rgsafemath_safe_givens(f, g, &gvn.c, &gvn.s, &gvn.r), "rgsafemath::safe_givens failed");
    return gvn;
}

/// Two-sided Ruiz infinity-norm equilibration. `a` is row-major `m x n` and is updated
/// in place. `out_dr` has length `m` and `out_dc` has length `n`.
inline void ruiz_equilibrate(
    double *a,
    std::size_t m,
    std::size_t n,
    std::size_t max_iters,
    double tol,
    double *out_dr,
    double *out_dc) {
    const char *what = "rgsafemath::ruiz_equilibrate failed";
    const std::size_t mn = detail::checked_prod(m, n, what);
    detail::require_disjoint(a, mn, out_dr, m, sizeof(double), what);
    detail::require_disjoint(a, mn, out_dc, n, sizeof(double), what);
    detail::require_disjoint(out_dr, m, out_dc, n, sizeof(double), what);
    detail::require_ok(
        rgsafemath_ruiz_equilibrate(a, m, n, max_iters, tol, out_dr, out_dc), what);
}

/// Two-sided Ruiz infinity-norm equilibration on a column-major `m x n` matrix.
inline void ruiz_equilibrate_cm(
    double *a,
    std::size_t m,
    std::size_t n,
    std::size_t max_iters,
    double tol,
    double *out_dr,
    double *out_dc) {
    const char *what = "rgsafemath::ruiz_equilibrate_cm failed";
    const std::size_t mn = detail::checked_prod(m, n, what);
    detail::require_disjoint(a, mn, out_dr, m, sizeof(double), what);
    detail::require_disjoint(a, mn, out_dc, n, sizeof(double), what);
    detail::require_disjoint(out_dr, m, out_dc, n, sizeof(double), what);
    detail::require_ok(
        rgsafemath_ruiz_equilibrate_cm(a, m, n, max_iters, tol, out_dr, out_dc), what);
}

/// Two-pass DGKS reorthogonalized MGS on a column-major `m x k` matrix. Returns the rank.
inline std::size_t mgs2_reorthogonalize(double *q, std::size_t m, std::size_t k) {
    const char *what = "rgsafemath::mgs2_reorthogonalize failed";
    (void)detail::checked_prod(m, k, what);
    return rgsafemath_mgs2_reorthogonalize(q, m, k);
}

/// Certified symmetric definite refinement summary.
///
/// `weyl_eig_bounds` and `kato_temple_bounds` have one entry per column.
struct GevRefineResult {
    std::size_t iters_used;
    double max_rel_residual;
    std::vector<double> weyl_eig_bounds;
    std::vector<double> kato_temple_bounds;
};

/// Equilibrated SPD iterative-refinement summary. The solution is written in place.
struct SpdRefineResult {
    std::size_t iters_used;
    double max_backward_err;
};

/// Exact Rayleigh quotient `lambda = xax / xbx` for one column.
struct ExactRayleighResult {
    double lambda;
    double xax;
    double xbx;
};

/// Exact single-rounding residual `r = A X - B X diag(lambda)`, row-major `X` and `r`.
///
/// `A` and `B` are full symmetric `n x n`. `X` and the result are `n x m`.
inline std::vector<double> sym_gev_exact_residual(
    const double *a,
    const double *b,
    const double *x,
    const double *lambda,
    std::size_t n,
    std::size_t m) {
    const char *what = "rgsafemath::sym_gev_exact_residual failed";
    (void)detail::checked_prod(n, n, what);
    const std::size_t nm = detail::checked_prod(n, m, what);
    std::vector<double> out(nm);
    detail::require_gev(
        rgsafemath_sym_gev_exact_residual(
            a, b, x, lambda, n, m, out.empty() ? nullptr : out.data()),
        what);
    return out;
}

/// Exact single-rounding residual `r = A X - B X diag(lambda)`, column-major `X` and `r`.
///
/// Column `k` is stored at `x[k * n]`.
inline std::vector<double> sym_gev_exact_residual_cm(
    const double *a,
    const double *b,
    const double *x,
    const double *lambda,
    std::size_t n,
    std::size_t m) {
    const char *what = "rgsafemath::sym_gev_exact_residual_cm failed";
    (void)detail::checked_prod(n, n, what);
    const std::size_t nm = detail::checked_prod(n, m, what);
    std::vector<double> out(nm);
    detail::require_gev(
        rgsafemath_sym_gev_exact_residual_cm(
            a, b, x, lambda, n, m, out.empty() ? nullptr : out.data()),
        what);
    return out;
}

/// Exact Rayleigh quotient and the two quadratic forms for one length-`n` column.
inline ExactRayleighResult sym_gev_exact_rayleigh(
    const double *a, const double *b, const double *x, std::size_t n) {
    (void)detail::checked_prod(n, n, "rgsafemath::sym_gev_exact_rayleigh failed");
    ExactRayleighResult out{0.0, 0.0, 0.0};
    detail::require_gev(
        rgsafemath_sym_gev_exact_rayleigh(a, b, x, n, &out.lambda, &out.xax, &out.xbx),
        "rgsafemath::sym_gev_exact_rayleigh failed");
    return out;
}

/// Two-pass modified Gram-Schmidt in the exact `B`-inner product.
///
/// `x` is column-major `n x m` and is overwritten by a `B`-orthonormal basis.
/// Returns `max |x_i^T B x_j - delta_ij|`.
inline double sym_gev_b_orthonormalize_cm(const double *b, double *x, std::size_t n, std::size_t m) {
    const char *what = "rgsafemath::sym_gev_b_orthonormalize_cm failed";
    const std::size_t nn = detail::checked_prod(n, n, what);
    const std::size_t nm = detail::checked_prod(n, m, what);
    detail::require_disjoint(b, nn, x, nm, sizeof(double), what);
    double orth_err = 0.0;
    detail::require_gev(
        rgsafemath_sym_gev_b_orthonormalize_cm(b, x, n, m, &orth_err),
        "rgsafemath::sym_gev_b_orthonormalize_cm failed");
    return orth_err;
}

/// Column-major symmetric definite subset refinement. `x` and `lambda` are updated in place.
inline GevRefineResult sym_gev_subset_refine_cm(
    const double *a,
    const double *b,
    double *x,
    double *lambda,
    std::size_t n,
    std::size_t m,
    std::size_t max_iters,
    double tol) {
    const char *what = "rgsafemath::sym_gev_subset_refine_cm failed";
    const std::size_t nn = detail::checked_prod(n, n, what);
    const std::size_t nm = detail::checked_prod(n, m, what);
    detail::require_disjoint(a, nn, x, nm, sizeof(double), what);
    detail::require_disjoint(b, nn, x, nm, sizeof(double), what);
    detail::require_disjoint(a, nn, lambda, m, sizeof(double), what);
    detail::require_disjoint(b, nn, lambda, m, sizeof(double), what);
    detail::require_disjoint(x, nm, lambda, m, sizeof(double), what);
    GevRefineResult out;
    out.iters_used = 0;
    out.max_rel_residual = 0.0;
    out.weyl_eig_bounds.resize(m);
    out.kato_temple_bounds.resize(m);
    detail::require_gev(
        rgsafemath_sym_gev_subset_refine_cm(
            a,
            b,
            x,
            lambda,
            n,
            m,
            max_iters,
            tol,
            m == 0 ? nullptr : out.weyl_eig_bounds.data(),
            m == 0 ? nullptr : out.kato_temple_bounds.data(),
            &out.max_rel_residual,
            &out.iters_used),
        "rgsafemath::sym_gev_subset_refine_cm failed");
    return out;
}

/// Column-major subset refinement for `B = blkdiag(S11, S11)`, `n = 2 * nb`.
///
/// `l11_cm` is the column-major lower Cholesky factor of `D_s S11 D_s`.
inline GevRefineResult sym_gev_subset_refine_block2_cm(
    const double *a,
    const double *s11,
    const double *l11_cm,
    const double *d_scale,
    double *x,
    double *lambda,
    std::size_t nb,
    std::size_t m,
    std::size_t max_iters,
    double tol) {
    const char *what = "rgsafemath::sym_gev_subset_refine_block2_cm failed";
    const std::size_t n = detail::checked_prod(nb, 2, what);
    const std::size_t nn = detail::checked_prod(n, n, what);
    const std::size_t nbs = detail::checked_prod(nb, nb, what);
    const std::size_t nm = detail::checked_prod(n, m, what);
    detail::require_disjoint(a, nn, x, nm, sizeof(double), what);
    detail::require_disjoint(s11, nbs, x, nm, sizeof(double), what);
    detail::require_disjoint(l11_cm, nbs, x, nm, sizeof(double), what);
    detail::require_disjoint(d_scale, nb, x, nm, sizeof(double), what);
    detail::require_disjoint(a, nn, lambda, m, sizeof(double), what);
    detail::require_disjoint(s11, nbs, lambda, m, sizeof(double), what);
    detail::require_disjoint(l11_cm, nbs, lambda, m, sizeof(double), what);
    detail::require_disjoint(d_scale, nb, lambda, m, sizeof(double), what);
    detail::require_disjoint(x, nm, lambda, m, sizeof(double), what);
    GevRefineResult out;
    out.iters_used = 0;
    out.max_rel_residual = 0.0;
    out.weyl_eig_bounds.resize(m);
    out.kato_temple_bounds.resize(m);
    detail::require_gev(
        rgsafemath_sym_gev_subset_refine_block2_cm(
            a,
            s11,
            l11_cm,
            d_scale,
            x,
            lambda,
            nb,
            m,
            max_iters,
            tol,
            m == 0 ? nullptr : out.weyl_eig_bounds.data(),
            m == 0 ? nullptr : out.kato_temple_bounds.data(),
            &out.max_rel_residual,
            &out.iters_used),
        "rgsafemath::sym_gev_subset_refine_block2_cm failed");
    return out;
}

/// Full-spectrum Ogita-Aishima refinement. `x` is column-major `n x n` and is updated in place.
inline GevRefineResult ogita_aishima_sygev_refine_cm(
    const double *a,
    const double *b,
    double *x,
    double *lambda,
    std::size_t n,
    std::size_t max_iters,
    double tol) {
    const char *what = "rgsafemath::ogita_aishima_sygev_refine_cm failed";
    const std::size_t nn = detail::checked_prod(n, n, what);
    detail::require_disjoint(a, nn, x, nn, sizeof(double), what);
    detail::require_disjoint(b, nn, x, nn, sizeof(double), what);
    detail::require_disjoint(a, nn, lambda, n, sizeof(double), what);
    detail::require_disjoint(b, nn, lambda, n, sizeof(double), what);
    detail::require_disjoint(x, nn, lambda, n, sizeof(double), what);
    GevRefineResult out;
    out.iters_used = 0;
    out.max_rel_residual = 0.0;
    out.weyl_eig_bounds.resize(n);
    out.kato_temple_bounds.resize(n);
    detail::require_gev(
        rgsafemath_ogita_aishima_sygev_refine_cm(
            a,
            b,
            x,
            lambda,
            n,
            max_iters,
            tol,
            n == 0 ? nullptr : out.weyl_eig_bounds.data(),
            n == 0 ? nullptr : out.kato_temple_bounds.data(),
            &out.max_rel_residual,
            &out.iters_used),
        "rgsafemath::ogita_aishima_sygev_refine_cm failed");
    return out;
}

/// Equilibrated Cholesky solve of `A X = B` plus exact-residual iterative refinement.
///
/// `b` and `x` are column-major `n x nrhs`. `x` must be finite on entry and is overwritten
/// by the solution.
inline SpdRefineResult spd_solve_refine_cm(
    const double *a,
    const double *b,
    double *x,
    std::size_t n,
    std::size_t nrhs,
    std::size_t max_iters,
    double tol) {
    const char *what = "rgsafemath::spd_solve_refine_cm failed";
    const std::size_t nn = detail::checked_prod(n, n, what);
    const std::size_t nr = detail::checked_prod(n, nrhs, what);
    detail::require_disjoint(a, nn, x, nr, sizeof(double), what);
    detail::require_disjoint(b, nr, x, nr, sizeof(double), what);
    SpdRefineResult out{0, 0.0};
    detail::require_gev(
        rgsafemath_spd_solve_refine_cm(
            a, b, x, n, nrhs, max_iters, tol, &out.max_backward_err, &out.iters_used),
        "rgsafemath::spd_solve_refine_cm failed");
    return out;
}

#if defined(__cplusplus) && __cplusplus >= 202002L
inline double sum2(std::span<const double> xs) noexcept {
    return rgsafemath_sum2(xs.data(), xs.size());
}

inline double dot2(std::span<const double> x, std::span<const double> y) {
    if (x.size() != y.size()) {
        throw std::invalid_argument("rgsafemath::dot2 length mismatch");
    }
    return rgsafemath_dot2(x.data(), y.data(), x.size());
}

inline OzakiDotResult ozaki2_dot(std::span<const double> x, std::span<const double> y) {
    if (x.size() != y.size()) {
        throw std::invalid_argument("rgsafemath::ozaki2_dot length mismatch");
    }
    return ozaki2_dot(x.data(), y.data(), x.size());
}

inline double sum_k(std::span<const double> values, std::size_t k) noexcept {
    return sum_k(values.data(), values.size(), k);
}

inline double dot2_dekker(std::span<const double> x, std::span<const double> y) {
    if (x.size() != y.size()) {
        throw std::invalid_argument("rgsafemath::dot2_dekker length mismatch");
    }
    return dot2_dekker(x.data(), y.data(), x.size());
}

inline double dot_k(std::span<const double> x, std::span<const double> y, std::size_t k) {
    if (x.size() != y.size()) {
        throw std::invalid_argument("rgsafemath::dot_k length mismatch");
    }
    return dot_k(x.data(), y.data(), x.size(), k);
}

inline double one_minus_sum(std::span<const double> probs) noexcept {
    return one_minus_sum(probs.data(), probs.size());
}

inline double log_sum_exp_certified(std::span<const double> xs) noexcept {
    return log_sum_exp_certified(xs.data(), xs.size());
}

inline double repro_sum(std::span<const double> xs) noexcept {
    return repro_sum(xs.data(), xs.size());
}

inline double repro_dot(std::span<const double> x, std::span<const double> y) {
    if (x.size() != y.size()) {
        throw std::invalid_argument("rgsafemath::repro_dot length mismatch");
    }
    return repro_dot(x.data(), y.data(), x.size());
}

inline void exp_certified_slice(std::span<const double> xs, std::span<double> out) {
    if (xs.size() != out.size()) {
        throw std::invalid_argument("rgsafemath::exp_certified_slice length mismatch");
    }
    exp_certified_slice(xs.data(), out.data(), xs.size());
}

inline void erfcx_certified_slice(std::span<const double> xs, std::span<double> out) {
    if (xs.size() != out.size()) {
        throw std::invalid_argument("rgsafemath::erfcx_certified_slice length mismatch");
    }
    erfcx_certified_slice(xs.data(), out.data(), xs.size());
}

inline void erfcx_deriv_slice(
    std::span<const double> xs, std::span<const double> ys, std::span<double> out) {
    if (xs.size() != ys.size() || xs.size() != out.size()) {
        throw std::invalid_argument("rgsafemath::erfcx_deriv_slice length mismatch");
    }
    erfcx_deriv_slice(xs.data(), ys.data(), out.data(), xs.size());
}

inline void phi1_certified_slice(std::span<const double> xs, std::span<double> out) {
    if (xs.size() != out.size()) {
        throw std::invalid_argument("rgsafemath::phi1_certified_slice length mismatch");
    }
    phi1_certified_slice(xs.data(), out.data(), xs.size());
}

inline void phi2_certified_slice(std::span<const double> xs, std::span<double> out) {
    if (xs.size() != out.size()) {
        throw std::invalid_argument("rgsafemath::phi2_certified_slice length mismatch");
    }
    phi2_certified_slice(xs.data(), out.data(), xs.size());
}

inline void sinpi_certified_slice(std::span<const double> xs, std::span<double> out) {
    if (xs.size() != out.size()) {
        throw std::invalid_argument("rgsafemath::sinpi_certified_slice length mismatch");
    }
    sinpi_certified_slice(xs.data(), out.data(), xs.size());
}

inline void cospi_certified_slice(std::span<const double> xs, std::span<double> out) {
    if (xs.size() != out.size()) {
        throw std::invalid_argument("rgsafemath::cospi_certified_slice length mismatch");
    }
    cospi_certified_slice(xs.data(), out.data(), xs.size());
}

inline void sincospi_certified_slice(
    std::span<const double> xs, std::span<double> s_out, std::span<double> c_out) {
    if (xs.size() != s_out.size() || xs.size() != c_out.size()) {
        throw std::invalid_argument("rgsafemath::sincospi_certified_slice length mismatch");
    }
    sincospi_certified_slice(xs.data(), xs.size(), s_out.data(), c_out.data());
}

inline double blue_norm2(std::span<const double> x) noexcept {
    return blue_norm2(x.data(), x.size());
}

inline std::vector<double> blue_norm2_rows(
    std::span<const double> data, std::size_t rows, std::size_t cols) {
    const char *what = "rgsafemath::blue_norm2_rows shape mismatch";
    const std::size_t total = detail::checked_prod(rows, cols, what);
    if (data.size() != total) {
        throw std::invalid_argument(what);
    }
    std::vector<double> out(rows);
    blue_norm2_rows(
        data.empty() ? nullptr : data.data(), rows, cols, out.empty() ? nullptr : out.data());
    return out;
}

inline double angle_rad(std::span<const double> x, std::span<const double> y) {
    if (x.size() != y.size()) {
        throw std::invalid_argument("rgsafemath::angle_rad length mismatch");
    }
    return angle_rad(x.data(), y.data(), x.size());
}

inline double acute_angle_rad(std::span<const double> x, std::span<const double> y) {
    if (x.size() != y.size()) {
        throw std::invalid_argument("rgsafemath::acute_angle_rad length mismatch");
    }
    return acute_angle_rad(x.data(), y.data(), x.size());
}

inline std::vector<double> subspace_angles_rad(
    std::span<const double> q_a,
    std::span<const double> q_b,
    std::size_t m,
    std::size_t pa,
    std::size_t pb) {
    if (q_a.size() != m * pa || q_b.size() != m * pb) {
        throw std::invalid_argument("rgsafemath::subspace_angles_rad shape mismatch");
    }
    return subspace_angles_rad(q_a.data(), q_b.data(), m, pa, pb);
}

inline double fast_acc_sum(std::span<const double> xs) noexcept {
    return fast_acc_sum(xs.data(), xs.size());
}

inline int8_t exact_sum_sign(std::span<const double> xs) noexcept {
    return exact_sum_sign(xs.data(), xs.size());
}

inline double fab_sum(std::span<const double> xs, std::size_t block_size) noexcept {
    return fab_sum(xs.data(), xs.size(), block_size);
}

inline WelfordPopResult welford_variance_pop(std::span<const double> xs) {
    if (xs.empty()) {
        return {0.0, 0.0};
    }
    return welford_variance_pop(xs.data(), xs.size());
}

inline double comp_horner(std::span<const double> coeffs, double x) noexcept {
    return comp_horner(coeffs.data(), coeffs.size(), x);
}

inline ClenshawResult comp_clenshaw(std::span<const double> coeffs, double x) noexcept {
    return comp_clenshaw(coeffs.data(), coeffs.size(), x);
}

inline void ruiz_equilibrate(
    std::span<double> a,
    std::size_t m,
    std::size_t n,
    std::size_t max_iters,
    double tol,
    std::span<double> out_dr,
    std::span<double> out_dc) {
    if (a.size() != m * n || out_dr.size() != m || out_dc.size() != n) {
        throw std::invalid_argument("rgsafemath::ruiz_equilibrate shape mismatch");
    }
    ruiz_equilibrate(a.data(), m, n, max_iters, tol, out_dr.data(), out_dc.data());
}

inline void ruiz_equilibrate_cm(
    std::span<double> a,
    std::size_t m,
    std::size_t n,
    std::size_t max_iters,
    double tol,
    std::span<double> out_dr,
    std::span<double> out_dc) {
    if (a.size() != m * n || out_dr.size() != m || out_dc.size() != n) {
        throw std::invalid_argument("rgsafemath::ruiz_equilibrate_cm shape mismatch");
    }
    ruiz_equilibrate_cm(a.data(), m, n, max_iters, tol, out_dr.data(), out_dc.data());
}

inline std::vector<double> gemv_dot2(
    std::span<const double> a, std::size_t m, std::size_t k, std::span<const double> x) {
    const char *what = "rgsafemath::gemv_dot2 shape mismatch";
    const std::size_t mk = detail::checked_prod(m, k, what);
    if (a.size() != mk || x.size() != k) {
        throw std::invalid_argument(what);
    }
    std::vector<double> out(m);
    gemv_dot2(
        a.empty() ? nullptr : a.data(),
        m,
        k,
        x.empty() ? nullptr : x.data(),
        out.empty() ? nullptr : out.data());
    return out;
}

inline std::vector<double> gemv_dot2_cm(
    std::span<const double> a, std::size_t m, std::size_t k, std::span<const double> x) {
    const char *what = "rgsafemath::gemv_dot2_cm shape mismatch";
    const std::size_t mk = detail::checked_prod(m, k, what);
    if (a.size() != mk || x.size() != k) {
        throw std::invalid_argument(what);
    }
    std::vector<double> out(m);
    gemv_dot2_cm(
        a.empty() ? nullptr : a.data(),
        m,
        k,
        x.empty() ? nullptr : x.data(),
        out.empty() ? nullptr : out.data());
    return out;
}

inline std::vector<double> gemm_dot2(
    std::span<const double> a,
    std::span<const double> b,
    std::size_t m,
    std::size_t k,
    std::size_t n) {
    const char *what = "rgsafemath::gemm_dot2 shape mismatch";
    const std::size_t mk = detail::checked_prod(m, k, what);
    const std::size_t kn = detail::checked_prod(k, n, what);
    const std::size_t mn = detail::checked_prod(m, n, what);
    if (a.size() != mk || b.size() != kn) {
        throw std::invalid_argument(what);
    }
    std::vector<double> out(mn);
    gemm_dot2(
        a.empty() ? nullptr : a.data(),
        b.empty() ? nullptr : b.data(),
        m,
        k,
        n,
        out.empty() ? nullptr : out.data());
    return out;
}

inline std::vector<double> gemm_dot2_cm(
    std::span<const double> a,
    std::span<const double> b,
    std::size_t m,
    std::size_t k,
    std::size_t n) {
    const char *what = "rgsafemath::gemm_dot2_cm shape mismatch";
    const std::size_t mk = detail::checked_prod(m, k, what);
    const std::size_t kn = detail::checked_prod(k, n, what);
    const std::size_t mn = detail::checked_prod(m, n, what);
    if (a.size() != mk || b.size() != kn) {
        throw std::invalid_argument(what);
    }
    std::vector<double> out(mn);
    gemm_dot2_cm(
        a.empty() ? nullptr : a.data(),
        b.empty() ? nullptr : b.data(),
        m,
        k,
        n,
        out.empty() ? nullptr : out.data());
    return out;
}

inline OzakiGemmResult ozaki2_gemm_cm(
    std::span<const double> a,
    std::span<const double> b,
    std::size_t m,
    std::size_t k,
    std::size_t n) {
    const char *what = "rgsafemath::ozaki2_gemm_cm shape mismatch";
    const std::size_t mk = detail::checked_prod(m, k, what);
    const std::size_t kn = detail::checked_prod(k, n, what);
    if (a.size() != mk || b.size() != kn) {
        throw std::invalid_argument(what);
    }
    return ozaki2_gemm_cm(
        a.empty() ? nullptr : a.data(), b.empty() ? nullptr : b.data(), m, k, n);
}

inline std::vector<double> gemm_exact_residual_cm(
    std::span<const double> a,
    std::span<const double> b,
    std::span<const double> c,
    std::size_t m,
    std::size_t k,
    std::size_t n) {
    const char *what = "rgsafemath::gemm_exact_residual_cm shape mismatch";
    const std::size_t mk = detail::checked_prod(m, k, what);
    const std::size_t kn = detail::checked_prod(k, n, what);
    const std::size_t mn = detail::checked_prod(m, n, what);
    if (a.size() != mk || b.size() != kn || c.size() != mn) {
        throw std::invalid_argument(what);
    }
    return gemm_exact_residual_cm(
        a.empty() ? nullptr : a.data(),
        b.empty() ? nullptr : b.data(),
        c.empty() ? nullptr : c.data(),
        m,
        k,
        n);
}

inline std::vector<double> exact_gemm_cm(
    std::span<const double> a,
    std::span<const double> b,
    std::size_t m,
    std::size_t k,
    std::size_t n,
    ExactGemmBackend backend = ExactGemmBackend::Auto) {
    const char *what = "rgsafemath::exact_gemm_cm shape mismatch";
    const std::size_t mk = detail::checked_prod(m, k, what);
    const std::size_t kn = detail::checked_prod(k, n, what);
    if (a.size() != mk || b.size() != kn) {
        throw std::invalid_argument(what);
    }
    return exact_gemm_cm(
        a.empty() ? nullptr : a.data(), b.empty() ? nullptr : b.data(), m, k, n, backend);
}

inline std::size_t mgs2_reorthogonalize(std::span<double> q, std::size_t m, std::size_t k) {
    if (q.size() != m * k) {
        throw std::invalid_argument("rgsafemath::mgs2_reorthogonalize shape mismatch");
    }
    return mgs2_reorthogonalize(q.data(), m, k);
}

inline std::vector<double> gemm_exact_residual(
    std::span<const double> a,
    std::span<const double> b,
    std::span<const double> c,
    std::size_t m,
    std::size_t k,
    std::size_t n) {
    if (a.size() != m * k || b.size() != k * n || c.size() != m * n) {
        throw std::invalid_argument("rgsafemath::gemm_exact_residual shape mismatch");
    }
    return gemm_exact_residual(
        a.empty() ? nullptr : a.data(),
        b.empty() ? nullptr : b.data(),
        c.empty() ? nullptr : c.data(),
        m,
        k,
        n);
}

inline std::vector<double> sym_gev_exact_residual(
    std::span<const double> a,
    std::span<const double> b,
    std::span<const double> x,
    std::span<const double> lambda,
    std::size_t n,
    std::size_t m) {
    const char *what = "rgsafemath::sym_gev_exact_residual shape mismatch";
    const std::size_t nn = detail::checked_prod(n, n, what);
    const std::size_t nm = detail::checked_prod(n, m, what);
    if (a.size() != nn || b.size() != nn || x.size() != nm || lambda.size() != m) {
        throw std::invalid_argument(what);
    }
    return sym_gev_exact_residual(
        a.empty() ? nullptr : a.data(),
        b.empty() ? nullptr : b.data(),
        x.empty() ? nullptr : x.data(),
        lambda.empty() ? nullptr : lambda.data(),
        n,
        m);
}

inline std::vector<double> sym_gev_exact_residual_cm(
    std::span<const double> a,
    std::span<const double> b,
    std::span<const double> x,
    std::span<const double> lambda,
    std::size_t n,
    std::size_t m) {
    const char *what = "rgsafemath::sym_gev_exact_residual_cm shape mismatch";
    const std::size_t nn = detail::checked_prod(n, n, what);
    const std::size_t nm = detail::checked_prod(n, m, what);
    if (a.size() != nn || b.size() != nn || x.size() != nm || lambda.size() != m) {
        throw std::invalid_argument(what);
    }
    return sym_gev_exact_residual_cm(
        a.empty() ? nullptr : a.data(),
        b.empty() ? nullptr : b.data(),
        x.empty() ? nullptr : x.data(),
        lambda.empty() ? nullptr : lambda.data(),
        n,
        m);
}

inline ExactRayleighResult sym_gev_exact_rayleigh(
    std::span<const double> a, std::span<const double> b, std::span<const double> x, std::size_t n) {
    const char *what = "rgsafemath::sym_gev_exact_rayleigh shape mismatch";
    const std::size_t nn = detail::checked_prod(n, n, what);
    if (a.size() != nn || b.size() != nn || x.size() != n) {
        throw std::invalid_argument(what);
    }
    return sym_gev_exact_rayleigh(
        a.empty() ? nullptr : a.data(),
        b.empty() ? nullptr : b.data(),
        x.empty() ? nullptr : x.data(),
        n);
}

inline double sym_gev_b_orthonormalize_cm(
    std::span<const double> b, std::span<double> x, std::size_t n, std::size_t m) {
    const char *what = "rgsafemath::sym_gev_b_orthonormalize_cm shape mismatch";
    const std::size_t nn = detail::checked_prod(n, n, what);
    const std::size_t nm = detail::checked_prod(n, m, what);
    if (b.size() != nn || x.size() != nm) {
        throw std::invalid_argument(what);
    }
    return sym_gev_b_orthonormalize_cm(
        b.empty() ? nullptr : b.data(), x.empty() ? nullptr : x.data(), n, m);
}

inline GevRefineResult sym_gev_subset_refine_cm(
    std::span<const double> a,
    std::span<const double> b,
    std::span<double> x,
    std::span<double> lambda,
    std::size_t n,
    std::size_t m,
    std::size_t max_iters,
    double tol) {
    const char *what = "rgsafemath::sym_gev_subset_refine_cm shape mismatch";
    const std::size_t nn = detail::checked_prod(n, n, what);
    const std::size_t nm = detail::checked_prod(n, m, what);
    if (a.size() != nn || b.size() != nn || x.size() != nm || lambda.size() != m) {
        throw std::invalid_argument(what);
    }
    return sym_gev_subset_refine_cm(
        a.empty() ? nullptr : a.data(),
        b.empty() ? nullptr : b.data(),
        x.empty() ? nullptr : x.data(),
        lambda.empty() ? nullptr : lambda.data(),
        n,
        m,
        max_iters,
        tol);
}

inline GevRefineResult sym_gev_subset_refine_block2_cm(
    std::span<const double> a,
    std::span<const double> s11,
    std::span<const double> l11_cm,
    std::span<const double> d_scale,
    std::span<double> x,
    std::span<double> lambda,
    std::size_t nb,
    std::size_t m,
    std::size_t max_iters,
    double tol) {
    const char *what = "rgsafemath::sym_gev_subset_refine_block2_cm shape mismatch";
    const std::size_t n = detail::checked_prod(nb, 2, what);
    const std::size_t nn = detail::checked_prod(n, n, what);
    const std::size_t nbs = detail::checked_prod(nb, nb, what);
    const std::size_t nm = detail::checked_prod(n, m, what);
    if (a.size() != nn || s11.size() != nbs || l11_cm.size() != nbs || d_scale.size() != nb
        || x.size() != nm || lambda.size() != m) {
        throw std::invalid_argument(what);
    }
    return sym_gev_subset_refine_block2_cm(
        a.empty() ? nullptr : a.data(),
        s11.empty() ? nullptr : s11.data(),
        l11_cm.empty() ? nullptr : l11_cm.data(),
        d_scale.empty() ? nullptr : d_scale.data(),
        x.empty() ? nullptr : x.data(),
        lambda.empty() ? nullptr : lambda.data(),
        nb,
        m,
        max_iters,
        tol);
}

inline GevRefineResult ogita_aishima_sygev_refine_cm(
    std::span<const double> a,
    std::span<const double> b,
    std::span<double> x,
    std::span<double> lambda,
    std::size_t n,
    std::size_t max_iters,
    double tol) {
    const char *what = "rgsafemath::ogita_aishima_sygev_refine_cm shape mismatch";
    const std::size_t nn = detail::checked_prod(n, n, what);
    if (a.size() != nn || b.size() != nn || x.size() != nn || lambda.size() != n) {
        throw std::invalid_argument(what);
    }
    return ogita_aishima_sygev_refine_cm(
        a.empty() ? nullptr : a.data(),
        b.empty() ? nullptr : b.data(),
        x.empty() ? nullptr : x.data(),
        lambda.empty() ? nullptr : lambda.data(),
        n,
        max_iters,
        tol);
}

inline SpdRefineResult spd_solve_refine_cm(
    std::span<const double> a,
    std::span<const double> b,
    std::span<double> x,
    std::size_t n,
    std::size_t nrhs,
    std::size_t max_iters,
    double tol) {
    const char *what = "rgsafemath::spd_solve_refine_cm shape mismatch";
    const std::size_t nn = detail::checked_prod(n, n, what);
    const std::size_t nm = detail::checked_prod(n, nrhs, what);
    if (a.size() != nn || b.size() != nm || x.size() != nm) {
        throw std::invalid_argument(what);
    }
    return spd_solve_refine_cm(
        a.empty() ? nullptr : a.data(),
        b.empty() ? nullptr : b.data(),
        x.empty() ? nullptr : x.data(),
        n,
        nrhs,
        max_iters,
        tol);
}
#endif

namespace detail {
inline void require_spd(
    int32_t rc, std::size_t pivot, double value, double bound, const char *what) {
    if (rc == RGSAFEMATH_OK) {
        return;
    }
    if (rc == RGSAFEMATH_ERR_PIVOT) {
        throw std::runtime_error(
            std::string(what) + ": pivot " + std::to_string(pivot) + " value " +
            std::to_string(value) + " bound " + std::to_string(bound));
    }
    throw std::invalid_argument(what);
}

inline void require_square(std::size_t got, std::ptrdiff_t n, const char *what) {
    if (n < 0) {
        throw std::invalid_argument(what);
    }
    const auto need = checked_prod(static_cast<std::size_t>(n), static_cast<std::size_t>(n), what);
    if (got != need) {
        throw std::invalid_argument(what);
    }
}

inline void require_rhs(std::size_t got, std::size_t n, std::ptrdiff_t nrhs, const char *what) {
    if (nrhs < 0) {
        throw std::invalid_argument(what);
    }
    const auto need = checked_prod(n, static_cast<std::size_t>(nrhs), what);
    if (got != need) {
        throw std::invalid_argument(what);
    }
}
} // namespace detail

/// Deletes a factor by `rgsafemath_spd_factor_free`, including a null handle.
struct SpdFactorFree {
    void operator()(rgsafemath_spd_factor *factor) const noexcept {
        rgsafemath_spd_factor_free(factor);
    }
};

/// Lower factor of a shifted symmetric matrix. The handle is a `std::unique_ptr`
/// with [`SpdFactorFree`]. A pivot failure throws `std::runtime_error`. A shape,
/// null, negative, or wrong-length failure throws `std::invalid_argument`.
class SpdFactor {
public:
    static constexpr int row_major = RGSAFEMATH_ORDER_ROW_MAJOR;
    static constexpr int col_major = RGSAFEMATH_ORDER_COL_MAJOR;

    static SpdFactor factor(const double *a, std::ptrdiff_t n, int order) {
        return from_create([&](rgsafemath_spd_factor **out, std::size_t *pivot, double *value, double *bound) {
            return rgsafemath_spd_factor_new(a, n, order, out, pivot, value, bound);
        });
    }

    static SpdFactor factor_with_shift(const double *a, std::ptrdiff_t n, int order, double shift) {
        return from_create([&](rgsafemath_spd_factor **out, std::size_t *pivot, double *value, double *bound) {
            return rgsafemath_spd_factor_new_shift(a, n, order, shift, out, pivot, value, bound);
        });
    }

    static std::pair<SpdFactor, double> factor_with_shifts(
        const double *a, std::ptrdiff_t n, int order, const double *shifts, std::ptrdiff_t n_shifts) {
        rgsafemath_spd_factor *handle = nullptr;
        std::size_t pivot = 0;
        double value = 0.0;
        double bound = 0.0;
        double used = 0.0;
        detail::require_spd(
            rgsafemath_spd_factor_new_shifts(
                a, n, order, shifts, n_shifts, &handle, &used, &pivot, &value, &bound),
            pivot,
            value,
            bound,
            "rgsafemath::SpdFactor::factor_with_shifts failed");
        return {SpdFactor(handle), used};
    }

    static SpdFactor factor_equilibrated(
        const double *a,
        std::ptrdiff_t n,
        int order,
        double shift,
        std::ptrdiff_t max_iters,
        double tol) {
        return from_create([&](rgsafemath_spd_factor **out, std::size_t *pivot, double *value, double *bound) {
            return rgsafemath_spd_factor_new_equilibrated(
                a, n, order, shift, max_iters, tol, out, pivot, value, bound);
        });
    }

    static SpdFactor factor_into(double *a, std::ptrdiff_t n, int order) {
        return from_create([&](rgsafemath_spd_factor **out, std::size_t *pivot, double *value, double *bound) {
            return rgsafemath_spd_factor_new_into(a, n, order, out, pivot, value, bound);
        });
    }

#if defined(__cplusplus) && __cplusplus >= 202002L
    static SpdFactor factor(std::span<const double> a, std::ptrdiff_t n, int order) {
        detail::require_square(a.size(), n, "rgsafemath::SpdFactor::factor");
        return factor(a.empty() ? nullptr : a.data(), n, order);
    }

    static SpdFactor factor_with_shift(std::span<const double> a, std::ptrdiff_t n, int order, double shift) {
        detail::require_square(a.size(), n, "rgsafemath::SpdFactor::factor_with_shift");
        return factor_with_shift(a.empty() ? nullptr : a.data(), n, order, shift);
    }

    static std::pair<SpdFactor, double> factor_with_shifts(
        std::span<const double> a, std::ptrdiff_t n, int order, std::span<const double> shifts) {
        detail::require_square(a.size(), n, "rgsafemath::SpdFactor::factor_with_shifts");
        if (shifts.size() > static_cast<std::size_t>(std::numeric_limits<std::ptrdiff_t>::max())) {
            throw std::invalid_argument("rgsafemath::SpdFactor::factor_with_shifts");
        }
        return factor_with_shifts(
            a.empty() ? nullptr : a.data(),
            n,
            order,
            shifts.empty() ? nullptr : shifts.data(),
            static_cast<std::ptrdiff_t>(shifts.size()));
    }
#endif

    SpdFactor(const SpdFactor &) = delete;
    SpdFactor &operator=(const SpdFactor &) = delete;
    SpdFactor(SpdFactor &&) noexcept = default;
    SpdFactor &operator=(SpdFactor &&) noexcept = default;
    ~SpdFactor() = default;

    std::size_t dimension() const {
        require_handle("rgsafemath::SpdFactor::dimension");
        return rgsafemath_spd_factor_dim(handle_.get());
    }

    int order() const {
        require_handle("rgsafemath::SpdFactor::order");
        return rgsafemath_spd_factor_order(handle_.get());
    }

    double shift() const {
        require_handle("rgsafemath::SpdFactor::shift");
        return rgsafemath_spd_factor_shift(handle_.get());
    }

    std::optional<std::vector<double>> scale() const {
        require_handle("rgsafemath::SpdFactor::scale");
        const std::size_t n = rgsafemath_spd_factor_dim(handle_.get());
        std::vector<double> out(n);
        int32_t present = 0;
        detail::require_ok(
            rgsafemath_spd_factor_scale(handle_.get(), n == 0 ? nullptr : out.data(), &present),
            "rgsafemath::SpdFactor::scale failed");
        if (present == 0) {
            return std::nullopt;
        }
        return out;
    }

    std::vector<double> lower() const {
        require_handle("rgsafemath::SpdFactor::lower");
        const std::size_t n = rgsafemath_spd_factor_dim(handle_.get());
        const std::size_t nn = detail::checked_prod(n, n, "rgsafemath::SpdFactor::lower");
        std::vector<double> out(nn);
        detail::require_ok(
            rgsafemath_spd_factor_lower(handle_.get(), out.empty() ? nullptr : out.data()),
            "rgsafemath::SpdFactor::lower failed");
        return out;
    }

    void forward(const double *b, double *y, std::ptrdiff_t nrhs, int order) const {
        require_handle("rgsafemath::SpdFactor::forward");
        detail::require_ok(
            rgsafemath_spd_factor_forward(handle_.get(), b, y, nrhs, order),
            "rgsafemath::SpdFactor::forward failed");
    }

    void backward(const double *y, double *x, std::ptrdiff_t nrhs, int order) const {
        require_handle("rgsafemath::SpdFactor::backward");
        detail::require_ok(
            rgsafemath_spd_factor_backward(handle_.get(), y, x, nrhs, order),
            "rgsafemath::SpdFactor::backward failed");
    }

    void solve(const double *b, double *x, std::ptrdiff_t nrhs, int order) const {
        require_handle("rgsafemath::SpdFactor::solve");
        detail::require_ok(
            rgsafemath_spd_factor_solve(handle_.get(), b, x, nrhs, order),
            "rgsafemath::SpdFactor::solve failed");
    }

#if defined(__cplusplus) && __cplusplus >= 202002L
    void forward(std::span<const double> b, std::span<double> y, std::ptrdiff_t nrhs, int order) const {
        const char *what = "rgsafemath::SpdFactor::forward";
        detail::require_rhs(b.size(), dimension(), nrhs, what);
        detail::require_rhs(y.size(), dimension(), nrhs, what);
        forward(b.empty() ? nullptr : b.data(), y.empty() ? nullptr : y.data(), nrhs, order);
    }

    void backward(std::span<const double> y, std::span<double> x, std::ptrdiff_t nrhs, int order) const {
        const char *what = "rgsafemath::SpdFactor::backward";
        detail::require_rhs(y.size(), dimension(), nrhs, what);
        detail::require_rhs(x.size(), dimension(), nrhs, what);
        backward(y.empty() ? nullptr : y.data(), x.empty() ? nullptr : x.data(), nrhs, order);
    }

    void solve(std::span<const double> b, std::span<double> x, std::ptrdiff_t nrhs, int order) const {
        const char *what = "rgsafemath::SpdFactor::solve";
        detail::require_rhs(b.size(), dimension(), nrhs, what);
        detail::require_rhs(x.size(), dimension(), nrhs, what);
        solve(b.empty() ? nullptr : b.data(), x.empty() ? nullptr : x.data(), nrhs, order);
    }
#endif

    double log_det() const {
        require_handle("rgsafemath::SpdFactor::log_det");
        return rgsafemath_spd_factor_log_det(handle_.get());
    }

    std::vector<double> inverse(int order) const {
        require_handle("rgsafemath::SpdFactor::inverse");
        const std::size_t n = rgsafemath_spd_factor_dim(handle_.get());
        const std::size_t nn = detail::checked_prod(n, n, "rgsafemath::SpdFactor::inverse");
        std::vector<double> out(nn);
        detail::require_ok(
            rgsafemath_spd_factor_inverse(handle_.get(), out.empty() ? nullptr : out.data(), order),
            "rgsafemath::SpdFactor::inverse failed");
        return out;
    }

    double cond_one_norm() const {
        require_handle("rgsafemath::SpdFactor::cond_one_norm");
        double out = 0.0;
        detail::require_spd(
            rgsafemath_spd_factor_cond_one(handle_.get(), &out),
            0,
            0.0,
            0.0,
            "rgsafemath::SpdFactor::cond_one_norm failed");
        return out;
    }

    bool proves_positive_definite() const {
        require_handle("rgsafemath::SpdFactor::proves_positive_definite");
        int32_t out = 0;
        detail::require_ok(
            rgsafemath_spd_factor_proved(handle_.get(), &out),
            "rgsafemath::SpdFactor::proves_positive_definite failed");
        return out == 1;
    }

    std::optional<double> lambda_min_lower() const {
        require_handle("rgsafemath::SpdFactor::lambda_min_lower");
        double out = 0.0;
        int32_t present = 0;
        detail::require_ok(
            rgsafemath_spd_factor_lambda_min_lower(handle_.get(), &out, &present),
            "rgsafemath::SpdFactor::lambda_min_lower failed");
        if (present == 0) {
            return std::nullopt;
        }
        return out;
    }

private:
    explicit SpdFactor(rgsafemath_spd_factor *handle) noexcept : handle_(handle) {}

    template <typename Create>
    static SpdFactor from_create(Create create) {
        rgsafemath_spd_factor *handle = nullptr;
        std::size_t pivot = 0;
        double value = 0.0;
        double bound = 0.0;
        detail::require_spd(
            create(&handle, &pivot, &value, &bound),
            pivot,
            value,
            bound,
            "rgsafemath::SpdFactor create failed");
        return SpdFactor(handle);
    }

    void require_handle(const char *what) const {
        if (handle_ == nullptr) {
            throw std::invalid_argument(what);
        }
    }

    std::unique_ptr<rgsafemath_spd_factor, SpdFactorFree> handle_;
};

} // namespace rgsafemath

#endif // RGSAFEMATH_HPP
