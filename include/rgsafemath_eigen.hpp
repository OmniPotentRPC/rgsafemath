// MIT License — Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>
//
// Zero-heap, trivially-copyable 106-bit double-double (`rgsafemath::dd64`) and
// outward-rounded `rgsafemath::Interval` scalar types with first-class Eigen3
// `Eigen::NumTraits` integration and zero-copy Eigen matrix/vector adapters.
//
// Designed to be dramatically faster than GNU MPFR (`mpfr::mpreal`) inside
// Eigen GEMM, LU, QR, and Cholesky solves while eliminating dynamic allocation.
#ifndef RGSAFEMATH_EIGEN_HPP
#define RGSAFEMATH_EIGEN_HPP

#include "rgsafemath.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <ostream>
#include <type_traits>

// Prevent implicit FP contraction in inline dd64 helpers without leaking a
// file-scope pragma into consumer translation units and without attaching
// GCC's optimize("fp-contract=off") attribute (which blocks inlining into -O3
// callers). Each helper uses rgsafemath::detail::round_barrier plus a
// function-scoped Clang pragma, matching include/rgsafemath.hpp.
#if defined(__GNUC__)
#define RGSAFEMATH_DD64_UNLIKELY(x) __builtin_expect(!!(x), 0)
#define RGSAFEMATH_DD64_COLD __attribute__((cold, noinline))
#else
#define RGSAFEMATH_DD64_UNLIKELY(x) (x)
#define RGSAFEMATH_DD64_COLD
#endif

namespace rgsafemath {

/// 106-bit IEEE 754 double-double scalar (`hi + lo`, `|lo| <= 0.5 ulp(hi)`).
///
/// `+`, `-`, `*` and `/` give the same infinity or NaN as `double`, with `lo == 0`, and a finite
/// value where `double` gives one. The error terms of an infinity are `inf - inf`, so each operator
/// tests its result once. That branch costs less than a mask on the error terms, which adds to the
/// latency of every operation.
///
/// Trivially copyable, 16-byte aligned, zero heap allocation — drop-in scalar
/// for `Eigen::Matrix<rgsafemath::dd64, Dynamic, Dynamic>`.
struct alignas(16) dd64 {
    double hi;
    double lo;

    constexpr dd64() noexcept : hi(0.0), lo(0.0) {}
    constexpr dd64(double x) noexcept : hi(x), lo(0.0) {}
    constexpr dd64(double h, double l) noexcept : hi(h), lo(l) {}
    constexpr dd64(int x) noexcept : hi(static_cast<double>(x)), lo(0.0) {}
    constexpr dd64(long x) noexcept : hi(static_cast<double>(x)), lo(0.0) {}

    [[nodiscard]] constexpr explicit operator double() const noexcept { return hi + lo; }

    [[nodiscard]] constexpr dd64 operator-() const noexcept { return {-hi, -lo}; }
    [[nodiscard]] constexpr dd64 operator+() const noexcept { return *this; }

    static inline EftPair quick_two_sum(double a, double b) noexcept {
        RGSAFEMATH_KEEP_ORDER
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
        const double s = detail::round_barrier(a + b);
        const double e = detail::round_barrier(b - detail::round_barrier(s - a));
        return {s, e};
    }

    static inline EftPair two_sum(double a, double b) noexcept {
        RGSAFEMATH_KEEP_ORDER
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
        const double s = detail::round_barrier(a + b);
        const double v = detail::round_barrier(s - a);
        const double da = detail::round_barrier(a - detail::round_barrier(s - v));
        const double db = detail::round_barrier(b - v);
        const double e = detail::round_barrier(da + db);
        return {s, e};
    }

    static inline EftPair two_prod(double a, double b) noexcept {
        RGSAFEMATH_KEEP_ORDER
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
        const double p = detail::round_barrier(a * b);
        const double e = detail::round_barrier(detail::fused(a, b, -p));
        return {p, e};
    }

    inline dd64 &operator+=(const dd64 &rhs) noexcept {
        RGSAFEMATH_KEEP_ORDER
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
        const auto s = two_sum(hi, rhs.hi);
        const auto t = two_sum(lo, rhs.lo);
        const auto c = quick_two_sum(s.hi, detail::round_barrier(s.lo + t.hi));
        const auto r = quick_two_sum(c.hi, detail::round_barrier(c.lo + t.lo));
        if (RGSAFEMATH_DD64_UNLIKELY(!detail::f64_finite(r.hi))) {
            // The barrier copies `t.lo` here, on the rare path, and not in every pass of a loop.
            return *this = add_special(s.hi, {t.hi, detail::round_barrier(t.lo)});
        }
        hi = r.hi;
        lo = r.lo;
        return *this;
    }

    inline dd64 &operator-=(const dd64 &rhs) noexcept {
        return (*this) += (-rhs);
    }

    inline dd64 &operator*=(const dd64 &rhs) noexcept {
        RGSAFEMATH_KEEP_ORDER
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
        const auto p = two_prod(hi, rhs.hi);
        const double c = detail::round_barrier(
            detail::fused(hi, rhs.lo, detail::round_barrier(detail::fused(lo, rhs.hi, p.lo))));
        const auto r = quick_two_sum(p.hi, c);
        if (RGSAFEMATH_DD64_UNLIKELY(!detail::f64_finite(r.hi))) {
            return *this = detail::round_barrier(p.hi + p.hi) + detail::round_barrier(lo + rhs.lo);
        }
        hi = r.hi;
        lo = r.lo;
        return *this;
    }

    inline dd64 &operator/=(const dd64 &rhs) noexcept {
        const dd64 r = quotient(*this, rhs);
        if (RGSAFEMATH_DD64_UNLIKELY(!detail::f64_finite(r.hi))) {
            return *this = div_special(*this, rhs);
        }
        return *this = r;
    }

    friend inline dd64 operator+(dd64 a, const dd64 &b) noexcept {
        a += b;
        return a;
    }
    friend inline dd64 operator-(dd64 a, const dd64 &b) noexcept {
        a -= b;
        return a;
    }
    friend inline dd64 operator*(dd64 a, const dd64 &b) noexcept {
        a *= b;
        return a;
    }
    friend inline dd64 operator/(dd64 a, const dd64 &b) noexcept {
        a /= b;
        return a;
    }

    friend constexpr bool operator==(const dd64 &a, const dd64 &b) noexcept {
        return a.hi == b.hi && a.lo == b.lo;
    }
    friend constexpr bool operator!=(const dd64 &a, const dd64 &b) noexcept {
        return !(a == b);
    }
    friend constexpr bool operator<(const dd64 &a, const dd64 &b) noexcept {
        return a.hi < b.hi || (a.hi == b.hi && a.lo < b.lo);
    }
    friend constexpr bool operator<=(const dd64 &a, const dd64 &b) noexcept {
        return !(b < a);
    }
    friend constexpr bool operator>(const dd64 &a, const dd64 &b) noexcept {
        return b < a;
    }
    friend constexpr bool operator>=(const dd64 &a, const dd64 &b) noexcept {
        return !(a < b);
    }

    friend inline std::ostream &operator<<(std::ostream &os, const dd64 &v) {
        return os << (v.hi + v.lo);
    }

private:
    /// The sum for rounded high parts `s` and low parts `t`, where the usual steps gave no number.
    static inline dd64 add_special(double s, const EftPair &t) noexcept {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
        constexpr double largest = std::numeric_limits<double>::max();
        if (s > -largest && s < largest && detail::f64_finite(t.hi)) {
            // `two_sum(a, b)` overflows for a finite `s` only if `b` is the largest double or its
            // negative and `s` is half a unit, 2^970, further from zero than `a + b`.
            const double e = s > 0.0 ? -0x1p970 : 0x1p970;
            const auto c = quick_two_sum(s, detail::round_barrier(e + t.hi));
            const auto r = quick_two_sum(c.hi, detail::round_barrier(c.lo + t.lo));
            return {r.hi, r.lo};
        }
        // `s`, or its overflow when the low parts carry it over. `t.hi` keeps their NaN.
        return detail::round_barrier(s + s) + t.hi;
    }

    /// `a - b q` for a finite result.
    static inline EftPair remainder(const EftPair &a, const dd64 &b, double q) noexcept {
        RGSAFEMATH_KEEP_ORDER
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
        const auto p = two_prod(b.hi, q);
        const auto m = quick_two_sum(p.hi, detail::round_barrier(detail::fused(b.lo, q, p.lo)));
        const auto s = two_sum(a.hi, -m.hi);
        const auto t = two_sum(a.lo, -m.lo);
        const auto c = quick_two_sum(s.hi, detail::round_barrier(s.lo + t.hi));
        return quick_two_sum(c.hi, detail::round_barrier(c.lo + t.lo));
    }

    /// `a / b`, where `hi` is not finite if a step overflowed or an operand is not finite.
    static inline dd64 quotient(const dd64 &a, const dd64 &b) noexcept {
        RGSAFEMATH_KEEP_ORDER
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
        const double q1 = detail::div_ieee(a.hi, b.hi);
        const auto r1 = remainder({a.hi, a.lo}, b, q1);
        const double q2 = detail::div_ieee(r1.hi, b.hi);
        const auto r2 = remainder(r1, b, q2);
        const double q3 = detail::div_ieee(r2.hi, b.hi);
        const auto s = quick_two_sum(q1, q2);
        const auto r = two_sum(s.hi, detail::round_barrier(s.lo + q3));
        return {r.hi, r.lo};
    }

    RGSAFEMATH_DD64_COLD static dd64 div_special(dd64 a, dd64 b) noexcept {
        if (!detail::f64_finite(a.lo) || !detail::f64_finite(b.lo)) {
            return std::numeric_limits<double>::quiet_NaN();
        }
        const double q = detail::div_ieee(a.hi, b.hi);
        if (!detail::f64_finite(q) || !detail::f64_finite(b.hi)) return q;
        // The quotient is finite, but `q b` overflowed.
        const dd64 half = quotient(
            {detail::round_barrier(0.5 * a.hi), detail::round_barrier(0.5 * a.lo)}, b);
        const double hi = detail::round_barrier(2.0 * half.hi);
        return detail::f64_finite(hi) ? dd64(hi, detail::round_barrier(2.0 * half.lo)) : dd64(hi);
    }
};

#undef RGSAFEMATH_DD64_UNLIKELY
#undef RGSAFEMATH_DD64_COLD

static_assert(std::is_trivially_copyable_v<dd64>, "dd64 must be trivially copyable");
static_assert(sizeof(dd64) == 16, "dd64 must occupy 16 bytes");

// ADL math functions required by Eigen3 solvers (LLT, QR, SVD, LU, Jacobi)
inline dd64 abs(const dd64 &x) noexcept { return x.hi < 0.0 ? -x : x; }
inline dd64 fabs(const dd64 &x) noexcept { return abs(x); }
inline bool isfinite(const dd64 &x) noexcept { return detail::f64_finite(x.hi) && detail::f64_finite(x.lo); }
inline bool isinf(const dd64 &x) noexcept { return detail::f64_inf(x.hi); }
inline bool isnan(const dd64 &x) noexcept { return detail::f64_nan(x.hi) || detail::f64_nan(x.lo); }

/// Square root to 106 bits. NaN below zero, and infinity for infinity.
inline dd64 sqrt(const dd64 &x) noexcept {
    RGSAFEMATH_KEEP_ORDER
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
    if (x.hi <= 0.0) {
        return x.hi == 0.0 ? dd64(0.0) : dd64(std::numeric_limits<double>::quiet_NaN());
    }
    // The Newton step below would subtract infinities.
    if (detail::f64_inf(x.hi)) {
        return x;
    }
    const double s0 = detail::sqrt_ieee(x.hi);
    // One Newton-Heron refinement step doubles 53 bits -> full 106 bits!
    const dd64 s(s0);
    const dd64 rem = x - s * s;
    const double corr = detail::div_ieee(
        detail::round_barrier(rem.hi + rem.lo), detail::round_barrier(2.0 * s0));
    const auto r = dd64::quick_two_sum(s0, corr);
    return {r.hi, r.lo};
}

/// Outward-rounded directed interval `[lo, hi]` using IEEE 754 `std::nextafter`
/// (never mutates CPU rounding-mode registers — safe in multi-threaded Eigen/OpenMP).
struct alignas(16) Interval {
    double lo;
    double hi;

    constexpr Interval() noexcept : lo(0.0), hi(0.0) {}
    constexpr Interval(double x) noexcept : lo(x), hi(x) {}
    constexpr Interval(double l, double h) noexcept : lo(l), hi(h) {}
    constexpr Interval(int x) noexcept : lo(static_cast<double>(x)), hi(static_cast<double>(x)) {}

    [[nodiscard]] constexpr double width() const noexcept { return hi - lo; }
    /// Midpoint, finite for finite ends. Large ends are halved first, so that their sum cannot overflow.
    [[nodiscard]] constexpr double mid() const noexcept {
        constexpr double big = 0.5 * std::numeric_limits<double>::max();
        if (lo > big || lo < -big || hi > big || hi < -big) {
            return 0.5 * lo + 0.5 * hi;
        }
        return 0.5 * (lo + hi);
    }
    [[nodiscard]] constexpr bool contains(double x) const noexcept { return lo <= x && x <= hi; }
    /// `true` if an end is NaN. `std::min` and `std::max` drop a NaN, so functions that use them
    /// check this first and return `nan()`.
    [[nodiscard]] bool has_nan() const noexcept { return detail::f64_nan(lo) || detail::f64_nan(hi); }
    [[nodiscard]] static constexpr Interval nan() noexcept {
        return {std::numeric_limits<double>::quiet_NaN(), std::numeric_limits<double>::quiet_NaN()};
    }

    static inline double down(double x) noexcept {
        return std::nextafter(x, -std::numeric_limits<double>::infinity());
    }
    static inline double up(double x) noexcept {
        return std::nextafter(x, std::numeric_limits<double>::infinity());
    }

    constexpr Interval operator-() const noexcept { return {-hi, -lo}; }
    constexpr Interval operator+() const noexcept { return *this; }

    friend inline Interval operator+(const Interval &a, const Interval &b) noexcept {
        return {down(a.lo + b.lo), up(a.hi + b.hi)};
    }
    friend inline Interval operator-(const Interval &a, const Interval &b) noexcept {
        return {down(a.lo - b.hi), up(a.hi - b.lo)};
    }
    friend inline Interval operator*(const Interval &a, const Interval &b) noexcept {
        if (a.has_nan() || b.has_nan()) return nan();
        const double p1 = a.lo * b.lo;
        const double p2 = a.lo * b.hi;
        const double p3 = a.hi * b.lo;
        const double p4 = a.hi * b.hi;
        return {down(std::min({p1, p2, p3, p4})), up(std::max({p1, p2, p3, p4}))};
    }
    friend inline Interval operator/(const Interval &a, const Interval &b) noexcept {
        if (a.has_nan() || b.has_nan()) return nan();
        if (b.lo <= 0.0 && b.hi >= 0.0) {
            return {-std::numeric_limits<double>::infinity(),
                    std::numeric_limits<double>::infinity()};
        }
        const double q1 = detail::div_ieee(a.lo, b.lo);
        const double q2 = detail::div_ieee(a.lo, b.hi);
        const double q3 = detail::div_ieee(a.hi, b.lo);
        const double q4 = detail::div_ieee(a.hi, b.hi);
        return {down(std::min({q1, q2, q3, q4})), up(std::max({q1, q2, q3, q4}))};
    }

    Interval &operator+=(const Interval &b) noexcept { return (*this = *this + b); }
    Interval &operator-=(const Interval &b) noexcept { return (*this = *this - b); }
    Interval &operator*=(const Interval &b) noexcept { return (*this = *this * b); }
    Interval &operator/=(const Interval &b) noexcept { return (*this = *this / b); }

    friend constexpr bool operator==(const Interval &a, const Interval &b) noexcept {
        return a.lo == b.lo && a.hi == b.hi;
    }
    friend constexpr bool operator!=(const Interval &a, const Interval &b) noexcept {
        return !(a == b);
    }
    friend constexpr bool operator<(const Interval &a, const Interval &b) noexcept {
        return a.mid() < b.mid();
    }
    friend constexpr bool operator<=(const Interval &a, const Interval &b) noexcept {
        return a.mid() <= b.mid();
    }
    friend constexpr bool operator>(const Interval &a, const Interval &b) noexcept {
        return a.mid() > b.mid();
    }
    friend constexpr bool operator>=(const Interval &a, const Interval &b) noexcept {
        return a.mid() >= b.mid();
    }
};

inline Interval abs(const Interval &x) noexcept {
    if (x.has_nan()) return Interval::nan();
    if (x.lo >= 0.0) return x;
    if (x.hi <= 0.0) return {-x.hi, -x.lo};
    return {0.0, std::max(-x.lo, x.hi)};
}
/// Square roots of the nonnegative numbers in `x`. NaN if `x` has none.
inline Interval sqrt(const Interval &x) noexcept {
    if (x.has_nan() || x.hi < 0.0) return Interval::nan();
    return {Interval::down(detail::sqrt_ieee(std::max(0.0, x.lo))),
            Interval::up(detail::sqrt_ieee(std::max(0.0, x.hi)))};
}

} // namespace rgsafemath

namespace std {
template <>
struct numeric_limits<rgsafemath::dd64> : numeric_limits<double> {
    static constexpr int digits = 106;
    static constexpr int digits10 = 31;
    static constexpr rgsafemath::dd64 epsilon() noexcept {
        return rgsafemath::dd64(4.9303806576313238e-32); // 2^{-104}
    }
    static constexpr rgsafemath::dd64 min() noexcept {
        return rgsafemath::dd64(numeric_limits<double>::min());
    }
    static constexpr rgsafemath::dd64 max() noexcept {
        return rgsafemath::dd64(numeric_limits<double>::max());
    }
    static constexpr rgsafemath::dd64 lowest() noexcept {
        return rgsafemath::dd64(numeric_limits<double>::lowest());
    }
};
} // namespace std

// First-class Eigen3 NumTraits & zero-copy matrix adapters (activated automatically
// whenever <Eigen/Core> is included before this header).
#if defined(EIGEN_WORLD_VERSION)
namespace Eigen {

template <>
struct NumTraits<rgsafemath::dd64> : GenericNumTraits<rgsafemath::dd64> {
    using Real = rgsafemath::dd64;
    using NonInteger = rgsafemath::dd64;
    using Nested = rgsafemath::dd64;
    using Literal = double;

    enum {
        IsComplex = 0,
        IsInteger = 0,
        IsSigned = 1,
        RequireInitialization = 0,
        ReadCost = 2,
        AddCost = 14,
        MulCost = 10
    };

    static inline Real epsilon() noexcept { return rgsafemath::dd64(4.9303806576313238e-32); }
    static inline Real dummy_precision() noexcept { return rgsafemath::dd64(1e-28); }
    static inline Real highest() noexcept { return rgsafemath::dd64(std::numeric_limits<double>::max()); }
    static inline Real lowest() noexcept { return rgsafemath::dd64(std::numeric_limits<double>::lowest()); }
    static inline int digits10() noexcept { return 31; }
};

template <typename BinaryOp>
struct ScalarBinaryOpTraits<rgsafemath::dd64, double, BinaryOp> {
    using ReturnType = rgsafemath::dd64;
};
template <typename BinaryOp>
struct ScalarBinaryOpTraits<double, rgsafemath::dd64, BinaryOp> {
    using ReturnType = rgsafemath::dd64;
};

template <>
struct NumTraits<rgsafemath::Interval> : GenericNumTraits<rgsafemath::Interval> {
    using Real = rgsafemath::Interval;
    using NonInteger = rgsafemath::Interval;
    using Nested = rgsafemath::Interval;
    using Literal = double;

    enum {
        IsComplex = 0,
        IsInteger = 0,
        IsSigned = 1,
        RequireInitialization = 0,
        ReadCost = 2,
        AddCost = 6,
        MulCost = 12
    };
};

} // namespace Eigen

namespace rgsafemath::eigen {

/// Zero-copy AVX-512F/AVX2/NEON 106-bit `sum2` on any contiguous Eigen vector/matrix.
template <typename Derived>
inline double sum2(const Eigen::PlainObjectBase<Derived> &v) noexcept {
    static_assert(std::is_same_v<typename Derived::Scalar, double>);
    return rgsafemath_sum2(v.data(), static_cast<std::size_t>(v.size()));
}

/// Zero-copy bit-exact, rank-invariant `repro_sum` on any contiguous Eigen vector/matrix.
template <typename Derived>
inline double repro_sum(const Eigen::PlainObjectBase<Derived> &v) noexcept {
    static_assert(std::is_same_v<typename Derived::Scalar, double>);
    return rgsafemath_repro_sum(v.data(), static_cast<std::size_t>(v.size()));
}

/// Zero-copy AVX-512F/AVX2/NEON 106-bit `dot2` on two contiguous Eigen vectors.
template <typename D1, typename D2>
inline double dot2(const Eigen::PlainObjectBase<D1> &x, const Eigen::PlainObjectBase<D2> &y) {
    static_assert(std::is_same_v<typename D1::Scalar, double>);
    static_assert(std::is_same_v<typename D2::Scalar, double>);
    if (x.size() != y.size()) {
        rgsafemath::detail::fail_invalid("rgsafemath::eigen::dot2 size mismatch");
    }
    // Plain Matrix/Array storage is packed, but row-major and column-major
    // order the same logical entries differently. Vectors are the exception:
    // Eigen stores every 1 x n vector row-major and every n x 1 vector
    // column-major, and both sequences are the logical coefficient order.
    const bool x_vec = x.rows() <= 1 || x.cols() <= 1;
    const bool y_vec = y.rows() <= 1 || y.cols() <= 1;
    const bool same_shape = x.rows() == y.rows() && x.cols() == y.cols();
    const bool same_order = (D1::IsRowMajor != 0) == (D2::IsRowMajor != 0);
    if (!(same_shape && same_order) && !(x_vec && y_vec)) {
        rgsafemath::detail::fail_invalid("rgsafemath::eigen::dot2 layout mismatch");
    }
    return rgsafemath_dot2(x.data(), y.data(), static_cast<std::size_t>(x.size()));
}

/// Optional plain SIMD dot. Lengths below 8 use the header when it has SSE2.
/// Length 8 uses the SSE tree only when the CPU has AVX-512.
/// Otherwise lengths 8 through 32 use the header FMA body when the CPU has it.
template <typename D1, typename D2>
#if defined(__GNUC__)
__attribute__((always_inline))
#endif
static inline double dot_plain_simd(
    const Eigen::PlainObjectBase<D1> &x, const Eigen::PlainObjectBase<D2> &y) {
    static_assert(std::is_same_v<typename D1::Scalar, double>);
    static_assert(std::is_same_v<typename D2::Scalar, double>);
    if (x.size() != y.size()) {
        rgsafemath::detail::fail_invalid("rgsafemath::eigen::dot_plain_simd size mismatch");
    }
    const bool x_vec = x.rows() <= 1 || x.cols() <= 1;
    const bool y_vec = y.rows() <= 1 || y.cols() <= 1;
    const bool same_shape = x.rows() == y.rows() && x.cols() == y.cols();
    const bool same_order = (D1::IsRowMajor != 0) == (D2::IsRowMajor != 0);
    if (!(same_shape && same_order) && !(x_vec && y_vec)) {
        rgsafemath::detail::fail_invalid("rgsafemath::eigen::dot_plain_simd layout mismatch");
    }
    return ::rgsafemath::dot_plain_simd(x.data(), y.data(), static_cast<std::size_t>(x.size()));
}

/// Elementwise certified logarithm. `out[i]` has the bits of `ln_certified` on the
/// packed coefficients. Vectors may differ in orientation. A matrix pair must share
/// shape and storage order.
template <typename In, typename Out>
inline void ln_certified_slice(
    const Eigen::PlainObjectBase<In> &xs, Eigen::PlainObjectBase<Out> &out) {
    static_assert(std::is_same_v<typename In::Scalar, double>);
    static_assert(std::is_same_v<typename Out::Scalar, double>);
    const bool xs_vec = xs.rows() <= 1 || xs.cols() <= 1;
    const bool out_vec = out.rows() <= 1 || out.cols() <= 1;
    const bool same_shape = xs.rows() == out.rows() && xs.cols() == out.cols();
    const bool same_order = (In::IsRowMajor != 0) == (Out::IsRowMajor != 0);
    if (xs_vec && out_vec) {
        if (xs.size() != out.size()) {
            rgsafemath::detail::fail_invalid("rgsafemath::eigen::ln_certified_slice size mismatch");
        }
    } else if (!(same_shape && same_order)) {
        rgsafemath::detail::fail_invalid("rgsafemath::eigen::ln_certified_slice layout mismatch");
    }
    rgsafemath::ln_certified_slice(xs.data(), out.data(), static_cast<std::size_t>(xs.size()));
}

/// Elementwise optional logarithm. `out[i]` has the bits of `ln_fast`.
template <typename In, typename Out>
inline void ln_fast_slice(const Eigen::PlainObjectBase<In> &xs, Eigen::PlainObjectBase<Out> &out) {
    static_assert(std::is_same_v<typename In::Scalar, double>);
    static_assert(std::is_same_v<typename Out::Scalar, double>);
    const bool xs_vec = xs.rows() <= 1 || xs.cols() <= 1;
    const bool out_vec = out.rows() <= 1 || out.cols() <= 1;
    const bool same_shape = xs.rows() == out.rows() && xs.cols() == out.cols();
    const bool same_order = (In::IsRowMajor != 0) == (Out::IsRowMajor != 0);
    if (xs_vec && out_vec) {
        if (xs.size() != out.size()) {
            rgsafemath::detail::fail_invalid("rgsafemath::eigen::ln_fast_slice size mismatch");
        }
    } else if (!(same_shape && same_order)) {
        rgsafemath::detail::fail_invalid("rgsafemath::eigen::ln_fast_slice layout mismatch");
    }
    rgsafemath::ln_fast_slice(xs.data(), out.data(), static_cast<std::size_t>(xs.size()));
}

/// Zero-copy overflow-free Euclidean 2-norm on any contiguous Eigen vector/matrix.
template <typename Derived>
inline double blue_norm2(const Eigen::PlainObjectBase<Derived> &v) noexcept {
    static_assert(std::is_same_v<typename Derived::Scalar, double>);
    return rgsafemath_blue_norm2(v.data(), static_cast<std::size_t>(v.size()));
}

/// Optional plain SIMD Euclidean norm. Lengths below 8 use the header when it has SSE2.
/// Length 8 uses the SSE tree only when the CPU has AVX-512.
/// Otherwise lengths 8 through 32 use the header FMA body when the CPU has it.
template <typename Derived>
#if defined(__GNUC__)
__attribute__((always_inline))
#endif
static inline double norm2_plain(const Eigen::PlainObjectBase<Derived> &v) noexcept {
    static_assert(std::is_same_v<typename Derived::Scalar, double>);
    return ::rgsafemath::norm2_plain(v.data(), static_cast<std::size_t>(v.size()));
}

/// Zero-copy Kahan angle in `[0, pi]` between two contiguous Eigen vectors.
template <typename D1, typename D2>
inline double angle_rad(
    const Eigen::PlainObjectBase<D1> &x, const Eigen::PlainObjectBase<D2> &y) {
    static_assert(std::is_same_v<typename D1::Scalar, double>);
    static_assert(std::is_same_v<typename D2::Scalar, double>);
    if (x.size() != y.size()) {
        rgsafemath::detail::fail_invalid("rgsafemath::eigen::angle_rad size mismatch");
    }
    const bool x_vec = x.rows() <= 1 || x.cols() <= 1;
    const bool y_vec = y.rows() <= 1 || y.cols() <= 1;
    const bool same_shape = x.rows() == y.rows() && x.cols() == y.cols();
    const bool same_order = (D1::IsRowMajor != 0) == (D2::IsRowMajor != 0);
    if (!(same_shape && same_order) && !(x_vec && y_vec)) {
        rgsafemath::detail::fail_invalid("rgsafemath::eigen::angle_rad layout mismatch");
    }
    return rgsafemath_angle_rad(x.data(), y.data(), static_cast<std::size_t>(x.size()));
}

/// Optional plain-norm angle. This function still calls the C ABI.
template <typename D1, typename D2>
inline double angle_rad_plain(
    const Eigen::PlainObjectBase<D1> &x, const Eigen::PlainObjectBase<D2> &y) {
    static_assert(std::is_same_v<typename D1::Scalar, double>);
    static_assert(std::is_same_v<typename D2::Scalar, double>);
    if (x.size() != y.size()) {
        rgsafemath::detail::fail_invalid("rgsafemath::eigen::angle_rad_plain size mismatch");
    }
    const bool x_vec = x.rows() <= 1 || x.cols() <= 1;
    const bool y_vec = y.rows() <= 1 || y.cols() <= 1;
    const bool same_shape = x.rows() == y.rows() && x.cols() == y.cols();
    const bool same_order = (D1::IsRowMajor != 0) == (D2::IsRowMajor != 0);
    if (!(same_shape && same_order) && !(x_vec && y_vec)) {
        rgsafemath::detail::fail_invalid("rgsafemath::eigen::angle_rad_plain layout mismatch");
    }
    return rgsafemath_angle_rad_plain(x.data(), y.data(), static_cast<std::size_t>(x.size()));
}

/// Angle plus both input norms. The angle matches `angle_rad`.
template <typename D1, typename D2>
inline AngleWithNorms angle_rad_with_norms(
    const Eigen::PlainObjectBase<D1> &x, const Eigen::PlainObjectBase<D2> &y) {
    static_assert(std::is_same_v<typename D1::Scalar, double>);
    static_assert(std::is_same_v<typename D2::Scalar, double>);
    if (x.size() != y.size()) {
        rgsafemath::detail::fail_invalid("rgsafemath::eigen::angle_rad_with_norms size mismatch");
    }
    const bool x_vec = x.rows() <= 1 || x.cols() <= 1;
    const bool y_vec = y.rows() <= 1 || y.cols() <= 1;
    const bool same_shape = x.rows() == y.rows() && x.cols() == y.cols();
    const bool same_order = (D1::IsRowMajor != 0) == (D2::IsRowMajor != 0);
    if (!(same_shape && same_order) && !(x_vec && y_vec)) {
        rgsafemath::detail::fail_invalid("rgsafemath::eigen::angle_rad_with_norms layout mismatch");
    }
    return rgsafemath::angle_rad_with_norms(x.data(), y.data(), static_cast<std::size_t>(x.size()));
}

/// Zero-copy Kahan acute axis angle in `[0, pi/2]` between two contiguous Eigen vectors.
template <typename D1, typename D2>
inline double acute_angle_rad(
    const Eigen::PlainObjectBase<D1> &x, const Eigen::PlainObjectBase<D2> &y) {
    static_assert(std::is_same_v<typename D1::Scalar, double>);
    static_assert(std::is_same_v<typename D2::Scalar, double>);
    if (x.size() != y.size()) {
        rgsafemath::detail::fail_invalid("rgsafemath::eigen::acute_angle_rad size mismatch");
    }
    const bool x_vec = x.rows() <= 1 || x.cols() <= 1;
    const bool y_vec = y.rows() <= 1 || y.cols() <= 1;
    const bool same_shape = x.rows() == y.rows() && x.cols() == y.cols();
    const bool same_order = (D1::IsRowMajor != 0) == (D2::IsRowMajor != 0);
    if (!(same_shape && same_order) && !(x_vec && y_vec)) {
        rgsafemath::detail::fail_invalid("rgsafemath::eigen::acute_angle_rad layout mismatch");
    }
    return rgsafemath_acute_angle_rad(x.data(), y.data(), static_cast<std::size_t>(x.size()));
}

/// Acute angle plus both input norms. The angle matches `acute_angle_rad`.
template <typename D1, typename D2>
inline AngleWithNorms acute_angle_rad_with_norms(
    const Eigen::PlainObjectBase<D1> &x, const Eigen::PlainObjectBase<D2> &y) {
    static_assert(std::is_same_v<typename D1::Scalar, double>);
    static_assert(std::is_same_v<typename D2::Scalar, double>);
    if (x.size() != y.size()) {
        rgsafemath::detail::fail_invalid("rgsafemath::eigen::acute_angle_rad_with_norms size mismatch");
    }
    const bool x_vec = x.rows() <= 1 || x.cols() <= 1;
    const bool y_vec = y.rows() <= 1 || y.cols() <= 1;
    const bool same_shape = x.rows() == y.rows() && x.cols() == y.cols();
    const bool same_order = (D1::IsRowMajor != 0) == (D2::IsRowMajor != 0);
    if (!(same_shape && same_order) && !(x_vec && y_vec)) {
        rgsafemath::detail::fail_invalid("rgsafemath::eigen::acute_angle_rad_with_norms layout mismatch");
    }
    return rgsafemath::acute_angle_rad_with_norms(
        x.data(), y.data(), static_cast<std::size_t>(x.size()));
}

/// Zero-copy column-major compensated GEMV `A * x`.
inline Eigen::VectorXd gemv_dot2(const Eigen::MatrixXd &a, const Eigen::VectorXd &x) {
    if (a.cols() != x.size()) {
        rgsafemath::detail::fail_invalid("rgsafemath::eigen::gemv_dot2 dimension mismatch");
    }
    Eigen::VectorXd out(a.rows());
    const int32_t rc = rgsafemath_gemv_dot2_cm(
        a.data(),
        static_cast<std::size_t>(a.rows()),
        static_cast<std::size_t>(a.cols()),
        x.data(),
        out.data());
    detail::require_ok(rc, "rgsafemath::eigen::gemv_dot2 failed");
    return out;
}

/// Zero-copy column-major compensated GEMM `A * B`.
inline Eigen::MatrixXd gemm_dot2(const Eigen::MatrixXd &a, const Eigen::MatrixXd &b) {
    if (a.cols() != b.rows()) {
        rgsafemath::detail::fail_invalid("rgsafemath::eigen::gemm_dot2 inner dimension mismatch");
    }
    Eigen::MatrixXd out(a.rows(), b.cols());
    const int32_t rc = rgsafemath_gemm_dot2_cm(
        a.data(),
        b.data(),
        static_cast<std::size_t>(a.rows()),
        static_cast<std::size_t>(a.cols()),
        static_cast<std::size_t>(b.cols()),
        out.data());
    detail::require_ok(rc, "rgsafemath::eigen::gemm_dot2 failed");
    return out;
}

/// Zero-copy column-major Ozaki Scheme II certified GEMM returning `(value, abs_bound)`.
inline std::pair<Eigen::MatrixXd, Eigen::MatrixXd> ozaki2_gemm(
    const Eigen::MatrixXd &a, const Eigen::MatrixXd &b) {
    if (a.cols() != b.rows()) {
        rgsafemath::detail::fail_invalid("rgsafemath::eigen::ozaki2_gemm inner dimension mismatch");
    }
    Eigen::MatrixXd val(a.rows(), b.cols());
    Eigen::MatrixXd bnd(a.rows(), b.cols());
    const int32_t rc = rgsafemath_ozaki2_gemm_cm(
        a.data(),
        b.data(),
        static_cast<std::size_t>(a.rows()),
        static_cast<std::size_t>(a.cols()),
        static_cast<std::size_t>(b.cols()),
        val.data(),
        bnd.data());
    detail::require_ok(rc, "rgsafemath::eigen::ozaki2_gemm failed");
    return {std::move(val), std::move(bnd)};
}

/// Zero-copy column-major exact single-rounding residual `C - A * B`.
inline Eigen::MatrixXd gemm_exact_residual(
    const Eigen::MatrixXd &a, const Eigen::MatrixXd &b, const Eigen::MatrixXd &c) {
    if (a.cols() != b.rows() || a.rows() != c.rows() || b.cols() != c.cols()) {
        rgsafemath::detail::fail_invalid("rgsafemath::eigen::gemm_exact_residual shape mismatch");
    }
    Eigen::MatrixXd out(a.rows(), b.cols());
    const int32_t rc = rgsafemath_gemm_exact_residual_cm(
        a.data(),
        b.data(),
        c.data(),
        static_cast<std::size_t>(a.rows()),
        static_cast<std::size_t>(a.cols()),
        static_cast<std::size_t>(b.cols()),
        out.data());
    detail::require_ok(rc, "rgsafemath::eigen::gemm_exact_residual failed");
    return out;
}

/// Zero-copy column-major selectable exact binary64 GEMM `A * B`.
inline Eigen::MatrixXd exact_gemm(
    const Eigen::MatrixXd &a,
    const Eigen::MatrixXd &b,
    ExactGemmBackend backend = ExactGemmBackend::Auto) {
    if (a.cols() != b.rows()) {
        rgsafemath::detail::fail_invalid("rgsafemath::eigen::exact_gemm inner dimension mismatch");
    }
    Eigen::MatrixXd out(a.rows(), b.cols());
    const int32_t rc = rgsafemath_exact_gemm_cm(
        a.data(),
        b.data(),
        static_cast<std::size_t>(a.rows()),
        static_cast<std::size_t>(a.cols()),
        static_cast<std::size_t>(b.cols()),
        static_cast<std::uint32_t>(backend),
        out.data());
    detail::require_ok(rc, "rgsafemath::eigen::exact_gemm failed");
    return out;
}

/// Zero-copy column-major in-place Ruiz equilibration returning `(dr, dc)`. A matrix with a NaN
/// or an infinity gives NaN in `a`, `dr` and `dc`.
inline std::pair<Eigen::VectorXd, Eigen::VectorXd> ruiz_equilibrate(
    Eigen::MatrixXd &a, std::size_t max_iters = 64, double tol = 1e-12) {
    Eigen::VectorXd dr(a.rows());
    Eigen::VectorXd dc(a.cols());
    const int32_t rc = rgsafemath_ruiz_equilibrate_cm(
        a.data(),
        static_cast<std::size_t>(a.rows()),
        static_cast<std::size_t>(a.cols()),
        max_iters,
        tol,
        dr.data(),
        dc.data());
    detail::require_ok(rc, "rgsafemath::eigen::ruiz_equilibrate failed");
    return {std::move(dr), std::move(dc)};
}

/// Zero-copy Ozaki Scheme II certified GEMM returning `(value, abs_bound)` Eigen row-major matrices.
using RowMatrixXd = Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;

inline std::pair<RowMatrixXd, RowMatrixXd> ozaki2_gemm(
    const RowMatrixXd &a, const RowMatrixXd &b) {
    if (a.cols() != b.rows()) {
        rgsafemath::detail::fail_invalid("rgsafemath::eigen::ozaki2_gemm inner dimension mismatch");
    }
    RowMatrixXd val(a.rows(), b.cols());
    RowMatrixXd bnd(a.rows(), b.cols());
    const int32_t rc = rgsafemath_ozaki2_gemm(
        a.data(),
        b.data(),
        static_cast<std::size_t>(a.rows()),
        static_cast<std::size_t>(a.cols()),
        static_cast<std::size_t>(b.cols()),
        val.data(),
        bnd.data());
    detail::require_ok(rc, "rgsafemath::eigen::ozaki2_gemm failed");
    return {std::move(val), std::move(bnd)};
}

} // namespace rgsafemath::eigen
#endif // EIGEN_WORLD_VERSION

#endif // RGSAFEMATH_EIGEN_HPP
