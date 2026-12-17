// MIT License — Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>
#ifndef RGSAFEMATH_HPP
#define RGSAFEMATH_HPP

#include "rgsafemath.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

#if defined(__cplusplus) && __cplusplus >= 202002L
#include <span>
#endif

// Disable implicit FP contraction in inline EFT helpers so -O3 -ffp-contract=fast
// cannot destroy TwoSum / Veltkamp-Dekker rounding invariants.
// GCC's optimize attribute takes the option name without a leading -f
// ("fp-contract=off" becomes -ffp-contract=off). Clang rejects that attribute
// (-Wunknown-attributes); the clang fp pragma covers those translation units.
#if !defined(__GNUC__) || defined(__clang__)
#pragma STDC FP_CONTRACT OFF
#endif
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
#if defined(__GNUC__) && !defined(__clang__)
#define RGSAFEMATH_NO_CONTRACT __attribute__((optimize("fp-contract=off")))
#else
#define RGSAFEMATH_NO_CONTRACT
#endif

namespace rgsafemath {

struct EftPair {
    double hi;
    double lo;
};

/// Inline header-only Knuth TwoSum (FP-contraction guarded).
RGSAFEMATH_NO_CONTRACT inline EftPair two_sum_inline(double a, double b) noexcept {
    const double s = a + b;
    const double v = s - a;
    const double e = (a - (s - v)) + (b - v);
    return {s, e};
}

/// Inline header-only FMA-backed TwoProd (requires hardware/libm std::fma).
inline EftPair two_prod_fma_inline(double a, double b) noexcept {
    const double p = a * b;
    const double e = std::fma(a, b, -p);
    return {p, e};
}

/// Inline header-only streaming compensated Sum2 accumulator (zero FFI overhead).
class Sum2 {
public:
    constexpr Sum2() noexcept : sum_(0.0), comp_(0.0) {}
    constexpr Sum2(double s, double c) noexcept : sum_(s), comp_(c) {}

    RGSAFEMATH_NO_CONTRACT inline void add(double x) noexcept {
        const auto [s, e] = two_sum_inline(sum_, x);
        sum_ = s;
        comp_ += e;
    }

    inline void add_prod(double a, double b) noexcept {
        const auto [p, ep] = two_prod_fma_inline(a, b);
        const auto [s, es] = two_sum_inline(sum_, p);
        sum_ = s;
        comp_ += es + ep;
    }

    RGSAFEMATH_NO_CONTRACT inline void merge(const Sum2 &other) noexcept {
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

/// ABI-backed SIMD Sum2.
inline double sum2(const double *values, std::size_t n) noexcept {
    return rgsafemath_sum2(values, n);
}

/// ABI-backed SIMD Dot2.
inline double dot2(const double *x, const double *y, std::size_t n) noexcept {
    return rgsafemath_dot2(x, y, n);
}

/// ABI-backed Boldo-Melquiond exact FMA.
inline double exact_fma(double a, double b, double c) noexcept {
    return rgsafemath_exact_fma(a, b, c);
}

/// ABI-backed Sollya-certified elementary & special functions (`< 0.52 ULP`, `no_std`).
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

inline OzakiGemmResult ozaki2_gemm(
    const double *a, const double *b, std::size_t m, std::size_t k, std::size_t n) {
    OzakiGemmResult res;
    res.value.resize(m * n);
    res.abs_bound.resize(m * n);
    const int32_t rc = rgsafemath_ozaki2_gemm(
        a, b, m, k, n, res.value.data(), res.abs_bound.data());
    if (rc != RGSAFEMATH_OK) {
        throw std::invalid_argument("rgsafemath::ozaki2_gemm failed");
    }
    return res;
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
#endif

} // namespace rgsafemath

#undef RGSAFEMATH_NO_CONTRACT

#endif // RGSAFEMATH_HPP
