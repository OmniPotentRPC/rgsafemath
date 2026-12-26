// MIT License -- Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>
#ifndef RGSAFEMATH_HPP
#define RGSAFEMATH_HPP

#include "rgsafemath.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <memory>
#include <optional>
#include <stdexcept>
#include <utility>
#include <vector>

#if defined(__cplusplus) && __cplusplus >= 202002L
#include <span>
#endif

#if defined(__x86_64__) && defined(__GNUC__)
#include <immintrin.h>
#elif defined(__AVX512F__)
#include <immintrin.h>
#elif defined(__SSE2__)
#include <emmintrin.h>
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

#if defined(__x86_64__) && defined(__GNUC__)
/// `vaddsd` with `a` as the first source. A commuted add selects the other NaN.
static inline double add_ord(double a, double b) noexcept {
    double dst;
    __asm__("vaddsd %2, %1, %0" : "=x"(dst) : "x"(a), "x"(b));
    return dst;
}

static inline double sub_ord(double a, double b) noexcept {
    double dst;
    __asm__("vsubsd %2, %1, %0" : "=x"(dst) : "x"(a), "x"(b));
    return dst;
}

static inline double mul_ord(double a, double b) noexcept {
    double dst;
    __asm__("vmulsd %2, %1, %0" : "=x"(dst) : "x"(a), "x"(b));
    return dst;
}

/// `vfmsub213sd` so the residual matches the certified scalar product.
static inline double fmsub_ord(double a, double b, double h) noexcept {
    __asm__("vfmsub213sd %2, %1, %0" : "+x"(b) : "x"(a), "x"(h));
    return b;
}

/// Stable after the first call. A baseline unit reads this before any FMA.
/// The instructions stay behind the branch, including under a CPU without FMA.
__attribute__((const, unused)) static int cpu_has_fma() noexcept {
    static const int yes = []() noexcept {
        __builtin_cpu_init();
        return __builtin_cpu_supports("fma") != 0;
    }();
    return yes;
}
#endif

static inline std::uint64_t f64_bits(double x) noexcept {
    std::uint64_t bits = 0;
    std::memcpy(&bits, &x, sizeof(bits));
    return bits;
}

// Integer tests. The C++ library predicates can carry AVX in another unit.
static inline bool f64_finite(double v) noexcept {
    return (f64_bits(v) & 0x7ff0000000000000ULL) != 0x7ff0000000000000ULL;
}

/// `sum + comp`, or `sum` alone where it is not finite. An infinity has the error NaN.
#if defined(__GNUC__)
__attribute__((always_inline))
#endif
static inline double compensated(double sum, double comp) noexcept {
    return f64_finite(sum) ? sum + comp : sum;
}
} // namespace detail

struct EftPair {
    double hi;
    double lo;
};

/// Inline header-only Knuth TwoSum (FP-contraction guarded, inlining-safe).
/// For `b = ±DBL_MAX` the error can be NaN, because `s - a` can overflow. `Sum2` handles that.
#if defined(__GNUC__)
__attribute__((always_inline))
#endif
static inline EftPair two_sum_inline(double a, double b) noexcept {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
    const double s = detail::round_barrier(a + b);
    const double v = detail::round_barrier(s - a);
    const double e = (a - detail::round_barrier(s - v)) + (b - v);
    return {s, e};
}

namespace detail {
/// `two_sum_inline` that also holds for `b = ±DBL_MAX`, where `s - a` can overflow and makes the
/// error NaN. It cannot once the operands are swapped. The barriers keep the swap on that path.
#if defined(__GNUC__)
__attribute__((always_inline))
#endif
static inline EftPair two_sum_wide(double a, double b) noexcept {
    const EftPair r = two_sum_inline(a, b);
#if defined(__GNUC__) && !defined(__clang__) && !__FINITE_MATH_ONLY__
    const bool holds = r.lo == r.lo;
#else
    // Clang makes better loops of an integer test, and finite-math flags leave no other.
    const bool holds = (f64_bits(b) << 1) != 0xffdffffffffffffeULL;
#endif
#if defined(__GNUC__)
    if (__builtin_expect(holds, 1)) return r;
#else
    if (holds) return r;
#endif
    return two_sum_inline(round_barrier(b), round_barrier(a));
}
} // namespace detail

/// Inline header-only FMA-backed TwoProd (requires hardware/libm std::fma).
#if defined(__GNUC__)
__attribute__((always_inline))
#endif
static inline EftPair two_prod_fma_inline(double a, double b) noexcept {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
    const double p = detail::round_barrier(a * b);
    const double e = std::fma(a, b, -p);
    return {p, e};
}

/// Inline header-only streaming compensated Sum2 accumulator (zero FFI overhead).
/// It does not keep its terms, so a running sum that overflows stays infinite. `sum2` and `dot2`
/// return the finite sum where there is one.
class Sum2 {
public:
#if defined(__GNUC__)
    __attribute__((always_inline))
#endif
    constexpr Sum2() noexcept : sum_(0.0), comp_(0.0) {}
#if defined(__GNUC__)
    __attribute__((always_inline))
#endif
    constexpr Sum2(double s, double c) noexcept : sum_(s), comp_(c) {}

    // Always inlined so a wider translation unit cannot lend this body.
#if defined(__GNUC__)
    __attribute__((always_inline))
#endif
    inline void add(double x) noexcept {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
        const auto [s, e] = detail::two_sum_wide(sum_, x);
        sum_ = s;
        comp_ += e;
    }

#if defined(__GNUC__)
    __attribute__((always_inline))
#endif
    inline void add_prod(double a, double b) noexcept {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
        const auto [p, ep] = two_prod_fma_inline(a, b);
        const auto [s, es] = detail::two_sum_wide(sum_, p);
        sum_ = s;
        comp_ += es + ep;
    }

#if defined(__GNUC__)
    __attribute__((always_inline))
#endif
    inline void merge(const Sum2 &other) noexcept {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
        const auto [s, e] = detail::two_sum_wide(sum_, other.sum_);
        sum_ = s;
        comp_ += e + other.comp_;
    }

    [[nodiscard]]
#if defined(__GNUC__)
    __attribute__((always_inline))
#endif
    inline double value() const noexcept {
        return detail::compensated(sum_, comp_);
    }
    [[nodiscard]]
#if defined(__GNUC__)
    __attribute__((always_inline))
#endif
    constexpr double raw_sum() const noexcept { return sum_; }
    [[nodiscard]]
#if defined(__GNUC__)
    __attribute__((always_inline))
#endif
    constexpr double raw_comp() const noexcept { return comp_; }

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
static inline double unit_roundoff() noexcept { return rgsafemath_unit_roundoff(); }

/// ABI-backed SIMD Sum2.
static inline double sum2(const double *values, std::size_t n) noexcept {
    return rgsafemath_sum2(values, n);
}

namespace detail {

static inline bool f64_aligned(const double *p) noexcept {
    return p != nullptr && (reinterpret_cast<std::uintptr_t>(p) % alignof(double)) == 0;
}

static inline double f64_from_bits(std::uint64_t bits) noexcept {
    double x = 0.0;
    std::memcpy(&x, &bits, sizeof(x));
    return x;
}

static inline bool f64_nan(double v) noexcept {
    return (f64_bits(v) & 0x7fffffffffffffffULL) > 0x7ff0000000000000ULL;
}

static inline bool f64_inf(double v) noexcept {
    return (f64_bits(v) & 0x7fffffffffffffffULL) == 0x7ff0000000000000ULL;
}

/// Canonical Rust `f64::NAN` (`0x7ff8000000000000`).
static inline double rust_nan() noexcept { return f64_from_bits(0x7ff8000000000000ull); }

/// Inclusive Blue band `[2^-420, 2^480]`.
static inline double norm_safe_min() noexcept { return f64_from_bits(0x25b0000000000000ull); }
static inline double norm_safe_max() noexcept { return f64_from_bits(0x5df0000000000000ull); }

static inline double pi() noexcept { return f64_from_bits(0x400921fb54442d18ull); }
static inline double half_pi() noexcept { return f64_from_bits(0x3ff921fb54442d18ull); }
static inline double quarter_pi() noexcept { return f64_from_bits(0x3fe921fb54442d18ull); }

/// `f64::max(v, 0.0)` in Rust 1.89: NaN and negatives become `+0`, and `-0` stays `-0`.
static inline double max_with_zero(double v) noexcept {
    if (f64_nan(v) || v < 0.0) {
        return 0.0;
    }
    return v;
}

/// Exact `x * 2^exp`, matching `ldexp_f64`. Each scale multiply rounds on its own.
static inline double ldexp_f64(double x, int exp) noexcept {
    if (exp == 0 || x == 0.0 || !f64_finite(x)) {
        return x;
    }
    double y = x;
    const double up = f64_from_bits(0x7fe0000000000000ull);
    const double down = f64_from_bits(0x0360000000000000ull);
    if (exp > 1023) {
        y = round_barrier(y * up);
        exp -= 1023;
        if (exp > 1023) {
            y = round_barrier(y * up);
            exp -= 1023;
            if (exp > 1023) {
                exp = 1023;
            }
        }
    } else if (exp < -1022) {
        y = round_barrier(y * down);
        exp += 1022 - 53;
        if (exp < -1022) {
            y = round_barrier(y * down);
            exp += 1022 - 53;
            if (exp < -1022) {
                exp = -1022;
            }
        }
    }
    const double scale = f64_from_bits(static_cast<std::uint64_t>(exp + 1023) << 52);
    return round_barrier(y * scale);
}

/// Unbiased exponent of finite nonzero `x`, matching `frexp_exp`.
static inline int frexp_exp(double x) noexcept {
    const std::uint64_t bits = f64_bits(std::fabs(x));
    const int exp_raw = static_cast<int>((bits >> 52) & 0x7ffu);
    if (exp_raw == 0) {
        const double norm = round_barrier(std::fabs(x) * f64_from_bits(0x4350000000000000ull));
        const int e2 = static_cast<int>((f64_bits(norm) >> 52) & 0x7ffu);
        return (e2 - 1022) - 54;
    }
    return exp_raw - 1022;
}

static inline Sum2 reduce_lanes4(const double s[4], const double c[4]) noexcept {
    Sum2 a0(s[0], c[0]);
    a0.merge(Sum2(s[2], c[2]));
    Sum2 a1(s[1], c[1]);
    a1.merge(Sum2(s[3], c[3]));
    a0.merge(a1);
    return a0;
}

/// Product step of the short paths.
/// On x86-64 the instruction order matches `Sum2::add_prod`: `q` is the
/// left error plus the right error, then `comp + (q + r)`, and the value is
/// `sum + comp`. Callers on x86-64 enter this only when the CPU has FMA.
/// Internal linkage keeps this body in the translation unit that compiled it.
static inline void short_add_prod(Sum2 &acc, double a, double b) noexcept {
#if defined(__x86_64__) && defined(__GNUC__)
    const double sum = acc.raw_sum();
    const double comp = acc.raw_comp();
    const double h = mul_ord(a, b);
    const double r = fmsub_ord(a, b, h);
    const double s = add_ord(sum, h);
    const double z = sub_ord(s, sum);
    const double left = sub_ord(sum, sub_ord(s, z));
    const double right = sub_ord(h, z);
    const double q = add_ord(left, right);
    acc = Sum2(s, add_ord(comp, add_ord(q, r)));
#else
    acc.add_prod(a, b);
#endif
}

#if defined(__x86_64__) && defined(__GNUC__)
/// First product against a zero accumulator. Finite products match `TwoSum(0, h)`.
static inline void short_open_prod(double &sum, double &comp, double a, double b) noexcept {
    const double h = mul_ord(a, b);
    const double r = fmsub_ord(a, b, h);
    sum = add_ord(0.0, h);
    comp = add_ord(0.0, add_ord(0.0, r));
}

static inline void short_step_prod(double &sum, double &comp, double a, double b) noexcept {
    const double h = mul_ord(a, b);
    const double r = fmsub_ord(a, b, h);
    const double s = add_ord(sum, h);
    const double z = sub_ord(s, sum);
    const double left = sub_ord(sum, sub_ord(s, z));
    const double right = sub_ord(h, z);
    const double q = add_ord(left, right);
    comp = add_ord(comp, add_ord(q, r));
    sum = s;
}
#endif

static inline double short_value(const Sum2 &acc) noexcept {
#if defined(__x86_64__) && defined(__GNUC__)
    return f64_finite(acc.raw_sum()) ? add_ord(acc.raw_sum(), acc.raw_comp()) : acc.raw_sum();
#else
    return acc.value();
#endif
}

static inline double short_sqrt(double v) noexcept {
#if defined(__GNUC__)
    return __builtin_sqrt(v);
#else
    return std::sqrt(v);
#endif
}

static inline void lane_add_sq(double &sum, double &comp, double v) noexcept {
    Sum2 lane(sum, comp);
    short_add_prod(lane, v, v);
    sum = lane.raw_sum();
    comp = lane.raw_comp();
}

/// A non-finite factor can change the sign of a NaN. Those lengths call the C ABI.
static inline bool short_inputs_finite(const double *x, const double *y, std::size_t n) noexcept {
    for (std::size_t i = 0; i < n; ++i) {
        if (!f64_finite(x[i]) || !f64_finite(y[i])) {
            return false;
        }
    }
    return true;
}

/// Sequential `Dot2` for `n < 8`. The product residual is `std::fma`, so it
/// stays correctly rounded without a compile-time FMA flag. A product or a
/// running sum that overflows takes the exact sum of the C ABI.
static inline double dot2_short(const double *x, const double *y, std::size_t n) noexcept {
#if defined(__x86_64__) && defined(__GNUC__)
    if (n == 3) {
        double sum = 0.0;
        double comp = 0.0;
        short_open_prod(sum, comp, x[0], y[0]);
        short_step_prod(sum, comp, x[1], y[1]);
        short_step_prod(sum, comp, x[2], y[2]);
        const double value = add_ord(sum, comp);
        return f64_finite(value) ? value : rgsafemath_dot2(x, y, n);
    }
#endif
    Sum2 acc;
    for (std::size_t i = 0; i < n; ++i) {
        short_add_prod(acc, x[i], y[i]);
    }
    const double value = short_value(acc);
    return f64_finite(value) ? value : rgsafemath_dot2(x, y, n);
}

static inline double blue_norm2_scaled_short(const double *x, std::size_t n) noexcept {
    double maxv = 0.0;
    bool has_inf = false;
    for (std::size_t i = 0; i < n; ++i) {
        const double v = x[i];
        if (f64_nan(v)) {
            return rust_nan();
        }
        if (f64_inf(v)) {
            has_inf = true;
        }
        const double mag = std::fabs(v);
        if (mag > maxv) {
            maxv = mag;
        }
    }
    if (has_inf) {
        return std::numeric_limits<double>::infinity();
    }
    if (maxv == 0.0) {
        return 0.0;
    }
    const int exp_max = frexp_exp(maxv);
    Sum2 acc;
    for (std::size_t i = 0; i < n; ++i) {
        const double scaled = ldexp_f64(x[i], -exp_max);
        short_add_prod(acc, scaled, scaled);
    }
    return ldexp_f64(short_sqrt(max_with_zero(short_value(acc))), exp_max);
}

/// Sequential compensated norm for `n < 8`, including the Blue scaled fallback.
static inline double blue_norm2_short(const double *x, std::size_t n) noexcept {
#if defined(__x86_64__) && defined(__GNUC__)
    if (n == 3) {
        const double v0 = x[0];
        const double v1 = x[1];
        const double v2 = x[2];
        double maxv = std::fabs(v0);
        const double m1 = std::fabs(v1);
        const double m2 = std::fabs(v2);
        if (m1 > maxv) {
            maxv = m1;
        }
        if (m2 > maxv) {
            maxv = m2;
        }
        double sum = 0.0;
        double comp = 0.0;
        short_open_prod(sum, comp, v0, v0);
        short_step_prod(sum, comp, v1, v1);
        short_step_prod(sum, comp, v2, v2);
        if (f64_finite(sum) && f64_finite(comp)) {
            if (maxv >= norm_safe_min() && maxv <= norm_safe_max()) {
                return short_sqrt(max_with_zero(add_ord(sum, comp)));
            }
            if (maxv == 0.0 && sum == 0.0 && comp == 0.0) {
                return 0.0;
            }
        }
        return blue_norm2_scaled_short(x, n);
    }
#endif
    double maxv = 0.0;
    Sum2 acc;
    for (std::size_t i = 0; i < n; ++i) {
        const double v = x[i];
        const double mag = std::fabs(v);
        if (mag > maxv) {
            maxv = mag;
        }
        short_add_prod(acc, v, v);
    }
    if (f64_finite(acc.raw_sum()) && f64_finite(acc.raw_comp())) {
        if (maxv >= norm_safe_min() && maxv <= norm_safe_max()) {
            return short_sqrt(max_with_zero(short_value(acc)));
        }
        if (maxv == 0.0 && acc.raw_sum() == 0.0 && acc.raw_comp() == 0.0) {
            return 0.0;
        }
    }
    return blue_norm2_scaled_short(x, n);
}
} // namespace detail

/// Dot product. Lengths below 8 run inline on every x86-64 unit whose CPU has
/// FMA, including a baseline unit that did not pass `-mfma`.
/// A CPU without FMA, and every other target without `__FMA__`, calls the C ABI.
/// Internal linkage keeps each translation unit on the copy it compiled.
static inline double dot2(const double *x, const double *y, std::size_t n) noexcept {
#if defined(__x86_64__) && defined(__GNUC__)
#if defined(__FMA__)
    if (n < 8 && detail::f64_aligned(x) && detail::f64_aligned(y) &&
        detail::short_inputs_finite(x, y, n)) {
        return detail::dot2_short(x, y, n);
    }
#else
    if (n < 8 && detail::f64_aligned(x) && detail::f64_aligned(y) && detail::cpu_has_fma() &&
        detail::short_inputs_finite(x, y, n)) {
        return detail::dot2_short(x, y, n);
    }
#endif
#elif defined(__FMA__)
    if (n < 8 && detail::f64_aligned(x) && detail::f64_aligned(y) &&
        detail::short_inputs_finite(x, y, n)) {
        return detail::dot2_short(x, y, n);
    }
#endif
    return rgsafemath_dot2(x, y, n);
}

#if defined(__SSE2__)
namespace detail {
// Lengths below 8 use SSE multiply and add, so this block does not require
// `__FMA__`. Length 8 uses the SSE horizontal tree only when the cached ISA
// check reports AVX-512, because that tree matches the AVX-512 association.
// A baseline translation unit sends lengths 8 through 32 through that check.
// A constant length from 9 through 32 inlines the AVX-512 FMA body.
// AVX2 plus FMA uses the target body. Any other CPU returns to the C ABI.
// A sum outside the normal window returns false so the caller uses the C ABI.

static inline double abs_bits(double x) noexcept {
    std::uint64_t bits;
    std::memcpy(&bits, &x, sizeof bits);
    bits &= 0x7fffffffffffffffULL;
    return f64_from_bits(bits);
}

// Three products in one xmm. The first pair is a packed multiply. The third
// product is a scalar multiply and a scalar add, the same association as
// (p0 + p1) + p2. An fma of the third product would round differently.
static inline double sum3_sq(const double *x) noexcept {
    const __m128d v = _mm_loadu_pd(x);
    const __m128d p = _mm_mul_pd(v, v);
    const __m128d hi = _mm_unpackhi_pd(p, p);
    const __m128d c = _mm_load_sd(x + 2);
    return _mm_cvtsd_f64(_mm_add_sd(_mm_add_sd(p, hi), _mm_mul_sd(c, c)));
}

static inline double sum3_dot(const double *x, const double *y) noexcept {
    const __m128d p = _mm_mul_pd(_mm_loadu_pd(x), _mm_loadu_pd(y));
    const __m128d hi = _mm_unpackhi_pd(p, p);
    const __m128d c = _mm_mul_sd(_mm_load_sd(x + 2), _mm_load_sd(y + 2));
    const __m128d s = _mm_add_sd(_mm_add_sd(p, hi), c);
    // The optional C ABI starts its sum at +0, so a -0 sum becomes +0.
    // Clearing the sign bit of a zero keeps those bits without a trailing add.
    const double out = _mm_cvtsd_f64(s);
    const std::uint64_t bits = f64_bits(out);
    if ((bits & 0x7fffffffffffffffULL) == 0) {
        return 0.0;
    }
    return out;
}

// Sign-cleared top byte of one entry. Magnitude order follows that byte.
static inline unsigned abs_top_byte(const double *p) noexcept {
    return reinterpret_cast<const unsigned char *>(p)[7] & 0x7fu;
}

// True when the largest of three magnitudes sits in a band inside
// [2^-400, 2^400]. A top byte of 0x27 is 2^-399 and a top byte of 0x57
// stays below 2^385. The plain length-3 sum then matches the optional
// C ABI. A smaller or larger entry returns false and the caller uses
// the general short path.
static inline bool dot3_top_ok(const double *p) noexcept {
    unsigned m = abs_top_byte(p);
    unsigned t = abs_top_byte(p + 1);
    if (t > m) {
        m = t;
    }
    t = abs_top_byte(p + 2);
    if (t > m) {
        m = t;
    }
    return (m - 0x27u) <= 0x30u;
}

static inline double left_prod(const double *x, const double *y, std::size_t n) noexcept {
    __m128d s = _mm_setzero_pd();
    for (std::size_t i = 0; i < n; ++i) {
        const __m128d a = _mm_load_sd(x + i);
        const __m128d b = _mm_load_sd(y + i);
        s = _mm_add_sd(s, _mm_mul_sd(a, b));
    }
    return _mm_cvtsd_f64(s);
}

static inline __m128d abs_mask_pd() noexcept {
    return _mm_castsi128_pd(_mm_set1_epi64x(0x7fffffffffffffffLL));
}

// Largest magnitude of three entries. A NaN entry is dropped here and
// reaches the caller through the product sum.
static inline double max3_abs(const double *x) noexcept {
    const __m128d mask = abs_mask_pd();
    const __m128d v = _mm_and_pd(_mm_loadu_pd(x), mask);
    const __m128d c = _mm_and_pd(_mm_load_sd(x + 2), mask);
    const __m128d m = _mm_max_pd(v, _mm_unpackhi_pd(v, v));
    return _mm_cvtsd_f64(_mm_max_sd(m, c));
}

// Left-to-right product sum and the largest magnitude of each input.
static inline double left_prod_max(
    const double *x, const double *y, std::size_t n, double &max_x, double &max_y) noexcept {
    const __m128d mask = abs_mask_pd();
    __m128d s = _mm_setzero_pd();
    __m128d mx = _mm_setzero_pd();
    __m128d my = _mm_setzero_pd();
    for (std::size_t i = 0; i < n; ++i) {
        const __m128d a = _mm_load_sd(x + i);
        const __m128d b = _mm_load_sd(y + i);
        s = _mm_add_sd(s, _mm_mul_sd(a, b));
        mx = _mm_max_sd(_mm_and_pd(a, mask), mx);
        my = _mm_max_sd(_mm_and_pd(b, mask), my);
    }
    max_x = _mm_cvtsd_f64(mx);
    max_y = _mm_cvtsd_f64(my);
    return _mm_cvtsd_f64(s);
}

// Eight products, then the same horizontal tree as the AVX-512 kernel.
// One product into a zero accumulator matches a multiply. A second chunk
// would be an FMA, which SSE2 does not have, so this stops at length 8.
static inline double hsum_sse8(__m128d l0, __m128d l1, __m128d l2, __m128d l3) noexcept {
    const __m128d low = _mm_add_pd(l0, l2);
    const __m128d high = _mm_add_pd(l1, l3);
    const __m128d both = _mm_add_pd(low, high);
    const __m128d hi = _mm_unpackhi_pd(both, both);
    return _mm_cvtsd_f64(_mm_add_sd(both, hi));
}

static inline double sumsq_sse8(const double *x) noexcept {
    const __m128d p0 = _mm_mul_pd(_mm_loadu_pd(x), _mm_loadu_pd(x));
    const __m128d p1 = _mm_mul_pd(_mm_loadu_pd(x + 2), _mm_loadu_pd(x + 2));
    const __m128d p2 = _mm_mul_pd(_mm_loadu_pd(x + 4), _mm_loadu_pd(x + 4));
    const __m128d p3 = _mm_mul_pd(_mm_loadu_pd(x + 6), _mm_loadu_pd(x + 6));
    return hsum_sse8(p0, p1, p2, p3);
}

static inline double dot_sse8(const double *x, const double *y) noexcept {
    const __m128d p0 = _mm_mul_pd(_mm_loadu_pd(x), _mm_loadu_pd(y));
    const __m128d p1 = _mm_mul_pd(_mm_loadu_pd(x + 2), _mm_loadu_pd(y + 2));
    const __m128d p2 = _mm_mul_pd(_mm_loadu_pd(x + 4), _mm_loadu_pd(y + 4));
    const __m128d p3 = _mm_mul_pd(_mm_loadu_pd(x + 6), _mm_loadu_pd(y + 6));
    return hsum_sse8(p0, p1, p2, p3);
}

static inline bool mag_in_dot_band(double maxv) noexcept {
    return maxv == 0.0 || (maxv >= f64_from_bits(0x26f0000000000000ULL) &&
                           maxv <= f64_from_bits(0x58f0000000000000ULL));
}

static inline bool norm_sum_in_window(double sum, std::size_t n) noexcept {
    if (sum <= 0.0 || !f64_finite(sum) || sum > f64_from_bits(0x71f0000000000000ULL)) {
        return false;
    }
    // `1 << 40` does not fit in a 32-bit `std::size_t`.
    // The cap is a `std::uint64_t`.
    const std::uint64_t wide = n;
    const std::uint64_t cap = std::uint64_t{1} << 40;
    const double scale = static_cast<double>(wide < cap ? wide : cap);
    return sum >= scale * f64_from_bits(0x07b0000000000000ULL);
}

static inline bool dot_sum_in_window(double sum) noexcept {
    const double mag = abs_bits(sum);
    return mag >= f64_from_bits(0x0df0000000000000ULL) && mag <= f64_from_bits(0x71f0000000000000ULL);
}

#if defined(__GNUC__)
static inline double sqrt_plain(double sum) noexcept { return __builtin_sqrt(sum); }
#else
static inline double sqrt_plain(double sum) noexcept { return std::sqrt(sum); }
#endif

#if defined(__AVX512F__)
static inline double hsum512(__m512d v) noexcept {
    const __m256d lo = _mm512_castpd512_pd256(v);
    const __m256d hi = _mm512_extractf64x4_pd(v, 1);
    const __m256d s256 = _mm256_add_pd(lo, hi);
    const __m128d lo128 = _mm256_castpd256_pd128(s256);
    const __m128d hi128 = _mm256_extractf128_pd(s256, 1);
    const __m128d s128 = _mm_add_pd(lo128, hi128);
    const __m128d hi64 = _mm_unpackhi_pd(s128, s128);
    return _mm_cvtsd_f64(_mm_add_sd(s128, hi64));
}

static inline double sumsq_fma512(const double *x, std::size_t n) noexcept {
    // Lengths through 32 use one 8-wide accumulator.
    __m512d s0 = _mm512_setzero_pd();
    std::size_t i = 0;
    while (i + 8 <= n) {
        const __m512d a = _mm512_loadu_pd(x + i);
        s0 = _mm512_fmadd_pd(a, a, s0);
        i += 8;
    }
    double sum = hsum512(s0);
    while (i < n) {
        sum = __builtin_fma(x[i], x[i], sum);
        i += 1;
    }
    return sum;
}

static inline double dot_fma512(const double *x, const double *y, std::size_t n) noexcept {
    // Lengths through 32 use one 8-wide accumulator.
    __m512d s0 = _mm512_setzero_pd();
    std::size_t i = 0;
    while (i + 8 <= n) {
        const __m512d a = _mm512_loadu_pd(x + i);
        const __m512d b = _mm512_loadu_pd(y + i);
        s0 = _mm512_fmadd_pd(a, b, s0);
        i += 8;
    }
    double sum = hsum512(s0);
    while (i < n) {
        sum = __builtin_fma(x[i], y[i], sum);
        i += 1;
    }
    return sum;
}
#endif

// Same FMA body the header uses when the translation unit enables AVX-512.
// A baseline translation unit cannot compile it inline, so the attribute
// puts the body in its own function. The caller selects it from the cache.
// The caller only reaches these functions for lengths through 32.
#if !defined(__AVX512F__) && defined(__GNUC__) && defined(__x86_64__)
struct IsaLevel {
    bool avx512f;
    bool avx2_fma;
};

// At most seven scalar products remain after an 8-wide or 4-wide chunk.
__attribute__((always_inline)) static inline double fma_tail(
    double sum, const double *a, const double *b, std::size_t i, std::size_t n) noexcept {
    if (i < n) {
        sum = __builtin_fma(a[i], b[i], sum);
        i += 1;
    }
    if (i < n) {
        sum = __builtin_fma(a[i], b[i], sum);
        i += 1;
    }
    if (i < n) {
        sum = __builtin_fma(a[i], b[i], sum);
        i += 1;
    }
    if (i < n) {
        sum = __builtin_fma(a[i], b[i], sum);
        i += 1;
    }
    if (i < n) {
        sum = __builtin_fma(a[i], b[i], sum);
        i += 1;
    }
    if (i < n) {
        sum = __builtin_fma(a[i], b[i], sum);
        i += 1;
    }
    if (i < n) {
        sum = __builtin_fma(a[i], b[i], sum);
    }
    return sum;
}

static const IsaLevel &isa_level() noexcept {
    static const IsaLevel level = []() noexcept {
        IsaLevel out{false, false};
        __builtin_cpu_init();
        out.avx512f = __builtin_cpu_supports("avx512f") != 0;
        out.avx2_fma =
            __builtin_cpu_supports("avx2") != 0 && __builtin_cpu_supports("fma") != 0;
        return out;
    }();
    return level;
}

// Stable after the first call. const lets a baseline loop hoist this read.
__attribute__((const, noinline)) static int isa_avx512_cached() noexcept {
    return isa_level().avx512f ? 1 : 0;
}

__attribute__((target("avx512f"))) static double hsum512_target(__m512d v) noexcept {
    const __m256d lo = _mm512_castpd512_pd256(v);
    const __m256d hi = _mm512_extractf64x4_pd(v, 1);
    const __m256d s256 = _mm256_add_pd(lo, hi);
    const __m128d lo128 = _mm256_castpd256_pd128(s256);
    const __m128d hi128 = _mm256_extractf128_pd(s256, 1);
    const __m128d s128 = _mm_add_pd(lo128, hi128);
    const __m128d hi64 = _mm_unpackhi_pd(s128, s128);
    return _mm_cvtsd_f64(_mm_add_sd(s128, hi64));
}

__attribute__((target("avx512f"))) static double sumsq_fma512_target(
    const double *x, std::size_t n) noexcept {
    __m512d s0 = _mm512_setzero_pd();
    std::size_t i = 0;
    while (i + 8 <= n) {
        const __m512d a = _mm512_loadu_pd(x + i);
        s0 = _mm512_fmadd_pd(a, a, s0);
        i += 8;
    }
    return fma_tail(hsum512_target(s0), x, x, i, n);
}

__attribute__((target("avx512f"))) static double dot_fma512_target(
    const double *x, const double *y, std::size_t n) noexcept {
    __m512d s0 = _mm512_setzero_pd();
    std::size_t i = 0;
    while (i + 8 <= n) {
        const __m512d a = _mm512_loadu_pd(x + i);
        const __m512d b = _mm512_loadu_pd(y + i);
        s0 = _mm512_fmadd_pd(a, b, s0);
        i += 8;
    }
    return fma_tail(hsum512_target(s0), x, y, i, n);
}


// A baseline caller cannot inline a function marked target("avx512f").
// Constant lengths 9 through 32 therefore carry the same one-accumulator
// FMA body as ordinary instructions. The horizontal sum is the AVX-512
// lane tree, then the scalar FMA tail in order. Other lengths use the
// out-of-line target. The lengths share that instruction string.
#define RG_FMA_HSUM \
    "vextractf64x4 $1, %%zmm0, %%ymm1\n\t" \
    "vaddpd %%ymm0, %%ymm1, %%ymm0\n\t" \
    "vextractf128 $1, %%ymm0, %%xmm1\n\t" \
    "vaddpd %%xmm1, %%xmm0, %%xmm0\n\t" \
    "vunpckhpd %%xmm0, %%xmm0, %%xmm1\n\t" \
    "vaddsd %%xmm1, %%xmm0, %%xmm0\n\t"
#define RG_SQ_Z(off) \
    "vmovupd " off "(%[x]), %%zmm1\n\t" \
    "vfmadd231pd %%zmm1, %%zmm1, %%zmm0\n\t"
#define RG_SQ_S(off) \
    "vmovsd " off "(%[x]), %%xmm1\n\t" \
    "vfmadd231sd %%xmm1, %%xmm1, %%xmm0\n\t"
#define RG_DT_Z(off) \
    "vmovupd " off "(%[x]), %%zmm1\n\t" \
    "vfmadd231pd " off "(%[y]), %%zmm1, %%zmm0\n\t"
#define RG_DT_S(off) \
    "vmovsd " off "(%[y]), %%xmm1\n\t" \
    "vfmadd231sd " off "(%[x]), %%xmm1, %%xmm0\n\t"
#define RG_SQ_ASM(body) \
    asm volatile( \
        "vxorpd %%zmm0, %%zmm0, %%zmm0\n\t" \
        body \
        "vmovapd %%xmm0, %0\n\t" \
        "vzeroupper\n\t" \
        : "=Yz"(sum) \
        : [x] "r"(x) \
        : "zmm1", "memory"); \
    return sum
#define RG_DT_ASM(body) \
    asm volatile( \
        "vxorpd %%zmm0, %%zmm0, %%zmm0\n\t" \
        body \
        "vmovapd %%xmm0, %0\n\t" \
        "vzeroupper\n\t" \
        : "=Yz"(sum) \
        : [x] "r"(x), [y] "r"(y) \
        : "zmm1", "memory"); \
    return sum

__attribute__((always_inline)) static inline double sumsq_fma512_const(const double *x, std::size_t n) noexcept {
    double sum;
    switch (n) {
    case 9:
        RG_SQ_ASM(RG_SQ_Z("0") RG_FMA_HSUM RG_SQ_S("64"));
    case 10:
        RG_SQ_ASM(RG_SQ_Z("0") RG_FMA_HSUM RG_SQ_S("64") RG_SQ_S("72"));
    case 11:
        RG_SQ_ASM(RG_SQ_Z("0") RG_FMA_HSUM RG_SQ_S("64") RG_SQ_S("72") RG_SQ_S("80"));
    case 12:
        RG_SQ_ASM(RG_SQ_Z("0") RG_FMA_HSUM RG_SQ_S("64") RG_SQ_S("72") RG_SQ_S("80") RG_SQ_S("88"));
    case 13:
        RG_SQ_ASM(RG_SQ_Z("0") RG_FMA_HSUM RG_SQ_S("64") RG_SQ_S("72") RG_SQ_S("80") RG_SQ_S("88") RG_SQ_S("96"));
    case 14:
        RG_SQ_ASM(RG_SQ_Z("0") RG_FMA_HSUM RG_SQ_S("64") RG_SQ_S("72") RG_SQ_S("80") RG_SQ_S("88") RG_SQ_S("96") RG_SQ_S("104"));
    case 15:
        RG_SQ_ASM(RG_SQ_Z("0") RG_FMA_HSUM RG_SQ_S("64") RG_SQ_S("72") RG_SQ_S("80") RG_SQ_S("88") RG_SQ_S("96") RG_SQ_S("104") RG_SQ_S("112"));
    case 16:
        RG_SQ_ASM(RG_SQ_Z("0") RG_SQ_Z("64") RG_FMA_HSUM);
    case 17:
        RG_SQ_ASM(RG_SQ_Z("0") RG_SQ_Z("64") RG_FMA_HSUM RG_SQ_S("128"));
    case 18:
        RG_SQ_ASM(RG_SQ_Z("0") RG_SQ_Z("64") RG_FMA_HSUM RG_SQ_S("128") RG_SQ_S("136"));
    case 19:
        RG_SQ_ASM(RG_SQ_Z("0") RG_SQ_Z("64") RG_FMA_HSUM RG_SQ_S("128") RG_SQ_S("136") RG_SQ_S("144"));
    case 20:
        RG_SQ_ASM(RG_SQ_Z("0") RG_SQ_Z("64") RG_FMA_HSUM RG_SQ_S("128") RG_SQ_S("136") RG_SQ_S("144") RG_SQ_S("152"));
    case 21:
        RG_SQ_ASM(RG_SQ_Z("0") RG_SQ_Z("64") RG_FMA_HSUM RG_SQ_S("128") RG_SQ_S("136") RG_SQ_S("144") RG_SQ_S("152") RG_SQ_S("160"));
    case 22:
        RG_SQ_ASM(RG_SQ_Z("0") RG_SQ_Z("64") RG_FMA_HSUM RG_SQ_S("128") RG_SQ_S("136") RG_SQ_S("144") RG_SQ_S("152") RG_SQ_S("160") RG_SQ_S("168"));
    case 23:
        RG_SQ_ASM(RG_SQ_Z("0") RG_SQ_Z("64") RG_FMA_HSUM RG_SQ_S("128") RG_SQ_S("136") RG_SQ_S("144") RG_SQ_S("152") RG_SQ_S("160") RG_SQ_S("168") RG_SQ_S("176"));
    case 24:
        RG_SQ_ASM(RG_SQ_Z("0") RG_SQ_Z("64") RG_SQ_Z("128") RG_FMA_HSUM);
    case 25:
        RG_SQ_ASM(RG_SQ_Z("0") RG_SQ_Z("64") RG_SQ_Z("128") RG_FMA_HSUM RG_SQ_S("192"));
    case 26:
        RG_SQ_ASM(RG_SQ_Z("0") RG_SQ_Z("64") RG_SQ_Z("128") RG_FMA_HSUM RG_SQ_S("192") RG_SQ_S("200"));
    case 27:
        RG_SQ_ASM(RG_SQ_Z("0") RG_SQ_Z("64") RG_SQ_Z("128") RG_FMA_HSUM RG_SQ_S("192") RG_SQ_S("200") RG_SQ_S("208"));
    case 28:
        RG_SQ_ASM(RG_SQ_Z("0") RG_SQ_Z("64") RG_SQ_Z("128") RG_FMA_HSUM RG_SQ_S("192") RG_SQ_S("200") RG_SQ_S("208") RG_SQ_S("216"));
    case 29:
        RG_SQ_ASM(RG_SQ_Z("0") RG_SQ_Z("64") RG_SQ_Z("128") RG_FMA_HSUM RG_SQ_S("192") RG_SQ_S("200") RG_SQ_S("208") RG_SQ_S("216") RG_SQ_S("224"));
    case 30:
        RG_SQ_ASM(RG_SQ_Z("0") RG_SQ_Z("64") RG_SQ_Z("128") RG_FMA_HSUM RG_SQ_S("192") RG_SQ_S("200") RG_SQ_S("208") RG_SQ_S("216") RG_SQ_S("224") RG_SQ_S("232"));
    case 31:
        RG_SQ_ASM(RG_SQ_Z("0") RG_SQ_Z("64") RG_SQ_Z("128") RG_FMA_HSUM RG_SQ_S("192") RG_SQ_S("200") RG_SQ_S("208") RG_SQ_S("216") RG_SQ_S("224") RG_SQ_S("232") RG_SQ_S("240"));
    case 32:
        RG_SQ_ASM(RG_SQ_Z("0") RG_SQ_Z("64") RG_SQ_Z("128") RG_SQ_Z("192") RG_FMA_HSUM);
    default:
        return sumsq_fma512_target(x, n);
    }
}

__attribute__((always_inline)) static inline double dot_fma512_const(const double *x, const double *y, std::size_t n) noexcept {
    double sum;
    switch (n) {
    case 9:
        RG_DT_ASM(RG_DT_Z("0") RG_FMA_HSUM RG_DT_S("64"));
    case 10:
        RG_DT_ASM(RG_DT_Z("0") RG_FMA_HSUM RG_DT_S("64") RG_DT_S("72"));
    case 11:
        RG_DT_ASM(RG_DT_Z("0") RG_FMA_HSUM RG_DT_S("64") RG_DT_S("72") RG_DT_S("80"));
    case 12:
        RG_DT_ASM(RG_DT_Z("0") RG_FMA_HSUM RG_DT_S("64") RG_DT_S("72") RG_DT_S("80") RG_DT_S("88"));
    case 13:
        RG_DT_ASM(RG_DT_Z("0") RG_FMA_HSUM RG_DT_S("64") RG_DT_S("72") RG_DT_S("80") RG_DT_S("88") RG_DT_S("96"));
    case 14:
        RG_DT_ASM(RG_DT_Z("0") RG_FMA_HSUM RG_DT_S("64") RG_DT_S("72") RG_DT_S("80") RG_DT_S("88") RG_DT_S("96") RG_DT_S("104"));
    case 15:
        RG_DT_ASM(RG_DT_Z("0") RG_FMA_HSUM RG_DT_S("64") RG_DT_S("72") RG_DT_S("80") RG_DT_S("88") RG_DT_S("96") RG_DT_S("104") RG_DT_S("112"));
    case 16:
        RG_DT_ASM(RG_DT_Z("0") RG_DT_Z("64") RG_FMA_HSUM);
    case 17:
        RG_DT_ASM(RG_DT_Z("0") RG_DT_Z("64") RG_FMA_HSUM RG_DT_S("128"));
    case 18:
        RG_DT_ASM(RG_DT_Z("0") RG_DT_Z("64") RG_FMA_HSUM RG_DT_S("128") RG_DT_S("136"));
    case 19:
        RG_DT_ASM(RG_DT_Z("0") RG_DT_Z("64") RG_FMA_HSUM RG_DT_S("128") RG_DT_S("136") RG_DT_S("144"));
    case 20:
        RG_DT_ASM(RG_DT_Z("0") RG_DT_Z("64") RG_FMA_HSUM RG_DT_S("128") RG_DT_S("136") RG_DT_S("144") RG_DT_S("152"));
    case 21:
        RG_DT_ASM(RG_DT_Z("0") RG_DT_Z("64") RG_FMA_HSUM RG_DT_S("128") RG_DT_S("136") RG_DT_S("144") RG_DT_S("152") RG_DT_S("160"));
    case 22:
        RG_DT_ASM(RG_DT_Z("0") RG_DT_Z("64") RG_FMA_HSUM RG_DT_S("128") RG_DT_S("136") RG_DT_S("144") RG_DT_S("152") RG_DT_S("160") RG_DT_S("168"));
    case 23:
        RG_DT_ASM(RG_DT_Z("0") RG_DT_Z("64") RG_FMA_HSUM RG_DT_S("128") RG_DT_S("136") RG_DT_S("144") RG_DT_S("152") RG_DT_S("160") RG_DT_S("168") RG_DT_S("176"));
    case 24:
        RG_DT_ASM(RG_DT_Z("0") RG_DT_Z("64") RG_DT_Z("128") RG_FMA_HSUM);
    case 25:
        RG_DT_ASM(RG_DT_Z("0") RG_DT_Z("64") RG_DT_Z("128") RG_FMA_HSUM RG_DT_S("192"));
    case 26:
        RG_DT_ASM(RG_DT_Z("0") RG_DT_Z("64") RG_DT_Z("128") RG_FMA_HSUM RG_DT_S("192") RG_DT_S("200"));
    case 27:
        RG_DT_ASM(RG_DT_Z("0") RG_DT_Z("64") RG_DT_Z("128") RG_FMA_HSUM RG_DT_S("192") RG_DT_S("200") RG_DT_S("208"));
    case 28:
        RG_DT_ASM(RG_DT_Z("0") RG_DT_Z("64") RG_DT_Z("128") RG_FMA_HSUM RG_DT_S("192") RG_DT_S("200") RG_DT_S("208") RG_DT_S("216"));
    case 29:
        RG_DT_ASM(RG_DT_Z("0") RG_DT_Z("64") RG_DT_Z("128") RG_FMA_HSUM RG_DT_S("192") RG_DT_S("200") RG_DT_S("208") RG_DT_S("216") RG_DT_S("224"));
    case 30:
        RG_DT_ASM(RG_DT_Z("0") RG_DT_Z("64") RG_DT_Z("128") RG_FMA_HSUM RG_DT_S("192") RG_DT_S("200") RG_DT_S("208") RG_DT_S("216") RG_DT_S("224") RG_DT_S("232"));
    case 31:
        RG_DT_ASM(RG_DT_Z("0") RG_DT_Z("64") RG_DT_Z("128") RG_FMA_HSUM RG_DT_S("192") RG_DT_S("200") RG_DT_S("208") RG_DT_S("216") RG_DT_S("224") RG_DT_S("232") RG_DT_S("240"));
    case 32:
        RG_DT_ASM(RG_DT_Z("0") RG_DT_Z("64") RG_DT_Z("128") RG_DT_Z("192") RG_FMA_HSUM);
    default:
        return dot_fma512_target(x, y, n);
    }
}

#undef RG_DT_ASM
#undef RG_SQ_ASM
#undef RG_DT_S
#undef RG_DT_Z
#undef RG_SQ_S
#undef RG_SQ_Z
#undef RG_FMA_HSUM

__attribute__((target("avx2,fma"))) static double sumsq_fma256_target(
    const double *x, std::size_t n) noexcept {
    __m256d s0 = _mm256_setzero_pd();
    __m256d s1 = _mm256_setzero_pd();
    __m256d s2 = _mm256_setzero_pd();
    __m256d s3 = _mm256_setzero_pd();
    std::size_t i = 0;
    while (i + 16 <= n) {
        const __m256d a0 = _mm256_loadu_pd(x + i);
        const __m256d a1 = _mm256_loadu_pd(x + i + 4);
        const __m256d a2 = _mm256_loadu_pd(x + i + 8);
        const __m256d a3 = _mm256_loadu_pd(x + i + 12);
        s0 = _mm256_fmadd_pd(a0, a0, s0);
        s1 = _mm256_fmadd_pd(a1, a1, s1);
        s2 = _mm256_fmadd_pd(a2, a2, s2);
        s3 = _mm256_fmadd_pd(a3, a3, s3);
        i += 16;
    }
    while (i + 4 <= n) {
        const __m256d a0 = _mm256_loadu_pd(x + i);
        s0 = _mm256_fmadd_pd(a0, a0, s0);
        i += 4;
    }
    s0 = _mm256_add_pd(s0, s1);
    s2 = _mm256_add_pd(s2, s3);
    const __m256d red = _mm256_add_pd(s0, s2);
    const __m128d lo = _mm256_castpd256_pd128(red);
    const __m128d hi = _mm256_extractf128_pd(red, 1);
    const __m128d s128 = _mm_add_pd(lo, hi);
    const __m128d hi64 = _mm_unpackhi_pd(s128, s128);
    return fma_tail(_mm_cvtsd_f64(_mm_add_sd(s128, hi64)), x, x, i, n);
}

__attribute__((target("avx2,fma"))) static double dot_fma256_target(
    const double *x, const double *y, std::size_t n) noexcept {
    __m256d s0 = _mm256_setzero_pd();
    __m256d s1 = _mm256_setzero_pd();
    __m256d s2 = _mm256_setzero_pd();
    __m256d s3 = _mm256_setzero_pd();
    std::size_t i = 0;
    while (i + 16 <= n) {
        const __m256d a0 = _mm256_loadu_pd(x + i);
        const __m256d a1 = _mm256_loadu_pd(x + i + 4);
        const __m256d a2 = _mm256_loadu_pd(x + i + 8);
        const __m256d a3 = _mm256_loadu_pd(x + i + 12);
        s0 = _mm256_fmadd_pd(a0, _mm256_loadu_pd(y + i), s0);
        s1 = _mm256_fmadd_pd(a1, _mm256_loadu_pd(y + i + 4), s1);
        s2 = _mm256_fmadd_pd(a2, _mm256_loadu_pd(y + i + 8), s2);
        s3 = _mm256_fmadd_pd(a3, _mm256_loadu_pd(y + i + 12), s3);
        i += 16;
    }
    while (i + 4 <= n) {
        const __m256d a0 = _mm256_loadu_pd(x + i);
        s0 = _mm256_fmadd_pd(a0, _mm256_loadu_pd(y + i), s0);
        i += 4;
    }
    s0 = _mm256_add_pd(s0, s1);
    s2 = _mm256_add_pd(s2, s3);
    const __m256d red = _mm256_add_pd(s0, s2);
    const __m128d lo = _mm256_castpd256_pd128(red);
    const __m128d hi = _mm256_extractf128_pd(red, 1);
    const __m128d s128 = _mm_add_pd(lo, hi);
    const __m128d hi64 = _mm_unpackhi_pd(s128, s128);
    return fma_tail(_mm_cvtsd_f64(_mm_add_sd(s128, hi64)), x, y, i, n);
}
#endif

static inline bool norm2_plain_short(const double *x, std::size_t n, double &out) noexcept {
    if (n == 0) {
        out = 0.0;
        return true;
    }
    if (!f64_aligned(x) || n > 32) {
        return false;
    }
    if (n == 1) {
        out = abs_bits(x[0]);
        return true;
    }
    if (n < 8) {
        const double sum = (n == 3) ? sum3_sq(x) : left_prod(x, x, n);
        // sum >= n * 2^-836 puts the largest magnitude at or above 2^-420.
        // sum <= 2^800 keeps that magnitude at or below 2^400.
        // That window implies mag_in_norm_band, so the plain root matches.
        if (sum <= f64_from_bits(0x71f0000000000000ULL) &&
            sum >= static_cast<double>(n) * f64_from_bits(0x0bb0000000000000ULL)) {
            out = sqrt_plain(sum);
            return true;
        }
        return false;
    }
#if defined(__AVX512F__)
    const double sum = sumsq_fma512(x, n);
    if (norm_sum_in_window(sum, n)) {
        out = sqrt_plain(sum);
        return true;
    }
#elif defined(__SSE2__) && defined(__GNUC__) && defined(__x86_64__)
    const IsaLevel &isa = isa_level();
    if (isa.avx512f) {
        const double sum = (n == 8) ? sumsq_sse8(x) : sumsq_fma512_target(x, n);
        if (norm_sum_in_window(sum, n)) {
            out = sqrt_plain(sum);
            return true;
        }
    } else if (isa.avx2_fma) {
        const double sum = sumsq_fma256_target(x, n);
        if (norm_sum_in_window(sum, n)) {
            out = sqrt_plain(sum);
            return true;
        }
    }
#endif
    return false;
}

static inline bool dot_plain_short(
    const double *x, const double *y, std::size_t n, double &out) noexcept {
    if (n == 0) {
        out = 0.0;
        return true;
    }
    if (!f64_aligned(x) || !f64_aligned(y) || n > 32) {
        return false;
    }
    if (n == 1) {
        const double ax = abs_bits(x[0]);
        const double ay = abs_bits(y[0]);
        if (ax == 0.0 || ay == 0.0) {
            if (f64_nan(x[0]) || f64_nan(y[0]) || f64_inf(ax) || f64_inf(ay)) {
                return false;
            }
            out = 0.0;
            return true;
        }
        const double sum = x[0] * y[0];
        if (f64_finite(sum) && mag_in_dot_band(ax) && mag_in_dot_band(ay)) {
            out = sum;
            return true;
        }
        return false;
    }
    if (n < 8) {
        double max_x = 0.0;
        double max_y = 0.0;
        double sum = 0.0;
        if (n == 3) {
            if (dot3_top_ok(x) && dot3_top_ok(y)) {
                out = sum3_dot(x, y);
                return true;
            }
            sum = sum3_dot(x, y);
            max_x = max3_abs(x);
            max_y = max3_abs(y);
        } else {
            sum = left_prod_max(x, y, n, max_x, max_y);
        }
        if (f64_finite(sum) && mag_in_dot_band(max_x) && mag_in_dot_band(max_y)) {
            out = sum;
            return true;
        }
        return false;
    }
#if defined(__AVX512F__)
    const double sum = dot_fma512(x, y, n);
    if (dot_sum_in_window(sum)) {
        out = sum;
        return true;
    }
#elif defined(__SSE2__) && defined(__GNUC__) && defined(__x86_64__)
    const IsaLevel &isa = isa_level();
    if (isa.avx512f) {
        const double sum = (n == 8) ? dot_sse8(x, y) : dot_fma512_target(x, y, n);
        if (dot_sum_in_window(sum)) {
            out = sum;
            return true;
        }
    } else if (isa.avx2_fma) {
        const double sum = dot_fma256_target(x, y, n);
        if (dot_sum_in_window(sum)) {
            out = sum;
            return true;
        }
    }
#endif
    return false;
}
} // namespace detail
#endif

/// Optional plain dot. `dot2` stays the certified default.
/// A constant length 3 returns the plain sum when the top bytes sit inside the band.
/// Lengths below 8 run here when the translation unit has SSE2.
/// Length 8 keeps the SSE tree only when the cached ISA check reports AVX-512.
/// Lengths 9 through 32 use the FMA body on an AVX-512 translation unit,
/// or when a cached ISA check selects that body.
/// A constant length from 9 through 32 inlines that body on a baseline unit.
/// Internal linkage keeps each translation unit on the copy it compiled.
#if defined(__GNUC__)
__attribute__((always_inline))
#endif
static inline double dot_plain_simd(const double *x, const double *y, std::size_t n) noexcept {
#if defined(__SSE2__) && defined(__GNUC__)
    // A constant length 3 skips the short-dispatch compares.
    // The top-byte test is the magnitude guard for ordinary inputs.
    if (__builtin_constant_p(n) && n == 3 && detail::f64_aligned(x) && detail::f64_aligned(y) &&
        detail::dot3_top_ok(x) && detail::dot3_top_ok(y)) {
        return detail::sum3_dot(x, y);
    }
#endif
#if !defined(__AVX512F__) && defined(__GNUC__) && defined(__x86_64__) && defined(__SSE2__)
    if (__builtin_constant_p(n) && n >= 9 && n <= 32 && detail::f64_aligned(x) &&
        detail::f64_aligned(y) && detail::isa_avx512_cached()) {
        const double sum = detail::dot_fma512_const(x, y, n);
        if (detail::dot_sum_in_window(sum)) {
            return sum;
        }
    }
#endif
#if defined(__SSE2__)
    double out = 0.0;
    if (detail::dot_plain_short(x, y, n, out)) {
        return out;
    }
#endif
    return rgsafemath_dot_plain_simd(x, y, n);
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

/// Optional logarithm. Same special values as `ln_certified`.
/// `ln_fast` stays within 1 ULP of `ln_certified`.
inline double ln_fast(double x) noexcept { return rgsafemath_ln_fast(x); }
inline double ln1p_certified(double t) noexcept { return rgsafemath_ln1p_certified(t); }
inline double exp_certified(double x) noexcept { return rgsafemath_exp_certified(x); }
inline double expm1_certified(double x) noexcept { return rgsafemath_expm1_certified(x); }
inline double atan_certified(double x) noexcept { return rgsafemath_atan_certified(x); }
inline double half_minus_atan_over_pi(double t) noexcept {
    return rgsafemath_half_minus_atan_over_pi(t);
}
inline double erfcx_certified(double x) noexcept { return rgsafemath_erfcx_certified(x); }
inline double erfcx_deriv_certified(double x) noexcept {
    return rgsafemath_erfcx_deriv_certified(x);
}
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

/// `sin(x)` of an angle in radians.
inline double sin_certified(double x) noexcept { return rgsafemath_sin_certified(x); }
/// `cos(x)` of an angle in radians.
inline double cos_certified(double x) noexcept { return rgsafemath_cos_certified(x); }
/// `tan(x)` of an angle in radians.
inline double tan_certified(double x) noexcept { return rgsafemath_tan_certified(x); }
/// `(sin(x), cos(x))` from one argument reduction.
inline std::pair<double, double> sincos_certified(double x) noexcept {
    double s = 0.0;
    double c = 0.0;
    rgsafemath_sincos(x, &s, &c);
    return {s, c};
}
inline double sinh_certified(double x) noexcept { return rgsafemath_sinh_certified(x); }
inline double cosh_certified(double x) noexcept { return rgsafemath_cosh_certified(x); }
inline double tanh_certified(double x) noexcept { return rgsafemath_tanh_certified(x); }
/// `(sinh(x), cosh(x))` from one exponential.
inline std::pair<double, double> sinhcosh_certified(double x) noexcept {
    double s = 0.0;
    double c = 0.0;
    rgsafemath_sinhcosh(x, &s, &c);
    return {s, c};
}
inline double asinh_certified(double x) noexcept { return rgsafemath_asinh_certified(x); }
/// Inverse hyperbolic cosine, NaN below 1.
inline double acosh_certified(double x) noexcept { return rgsafemath_acosh_certified(x); }
/// Inverse hyperbolic tangent, infinite at -1 and 1 and NaN beyond.
inline double atanh_certified(double x) noexcept { return rgsafemath_atanh_certified(x); }
/// `x^y` with the special cases of C99.
inline double pow_certified(double x, double y) noexcept { return rgsafemath_pow_certified(x, y); }
/// `sqrt(x^2 + y^2)` without overflow or underflow on the way.
inline double hypot_certified(double x, double y) noexcept {
    return rgsafemath_hypot_certified(x, y);
}
inline double cbrt_certified(double x) noexcept { return rgsafemath_cbrt_certified(x); }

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

inline void slice_call(int32_t (*kernel)(const double *, double *, std::size_t), const char *what,
                       const double *xs, double *out, std::size_t n) {
    require_disjoint(xs, n, out, n, sizeof(double), what);
    require_ok(kernel(xs, out, n), what);
}

} // namespace detail

/// Batched certified `exp`. Throws `std::invalid_argument` on a null buffer.
inline void exp_certified_slice(const double *xs, double *out, std::size_t n) {
    const char *what = "rgsafemath::exp_certified_slice failed";
    detail::require_disjoint(xs, n, out, n, sizeof(double), what);
    detail::require_ok(rgsafemath_exp_slice(xs, out, n), what);
}

/// Batched `expm1_certified`. The parallel form is a separate option.
inline void expm1_certified_slice(const double *xs, double *out, std::size_t n) {
    detail::slice_call(rgsafemath_expm1_slice, "rgsafemath::expm1_certified_slice failed", xs, out, n);
}
inline void expm1_certified_slice_parallel(const double *xs, double *out, std::size_t n) {
    detail::slice_call(rgsafemath_expm1_slice_parallel, "rgsafemath::expm1_certified_slice_parallel failed",
               xs, out, n);
}
inline void ln1p_certified_slice(const double *xs, double *out, std::size_t n) {
    detail::slice_call(rgsafemath_ln1p_slice, "rgsafemath::ln1p_certified_slice failed", xs, out, n);
}
inline void ln1p_certified_slice_parallel(const double *xs, double *out, std::size_t n) {
    detail::slice_call(rgsafemath_ln1p_slice_parallel, "rgsafemath::ln1p_certified_slice_parallel failed",
               xs, out, n);
}
inline void atan_certified_slice(const double *xs, double *out, std::size_t n) {
    detail::slice_call(rgsafemath_atan_slice, "rgsafemath::atan_certified_slice failed", xs, out, n);
}
inline void atan_certified_slice_parallel(const double *xs, double *out, std::size_t n) {
    detail::slice_call(rgsafemath_atan_slice_parallel, "rgsafemath::atan_certified_slice_parallel failed",
               xs, out, n);
}
inline void asin_certified_slice(const double *xs, double *out, std::size_t n) {
    detail::slice_call(rgsafemath_asin_slice, "rgsafemath::asin_certified_slice failed", xs, out, n);
}
inline void asin_certified_slice_parallel(const double *xs, double *out, std::size_t n) {
    detail::slice_call(rgsafemath_asin_slice_parallel, "rgsafemath::asin_certified_slice_parallel failed",
               xs, out, n);
}
inline void acos_certified_slice(const double *xs, double *out, std::size_t n) {
    detail::slice_call(rgsafemath_acos_slice, "rgsafemath::acos_certified_slice failed", xs, out, n);
}
inline void acos_certified_slice_parallel(const double *xs, double *out, std::size_t n) {
    detail::slice_call(rgsafemath_acos_slice_parallel, "rgsafemath::acos_certified_slice_parallel failed",
               xs, out, n);
}
inline void erf_certified_slice(const double *xs, double *out, std::size_t n) {
    detail::slice_call(rgsafemath_erf_slice, "rgsafemath::erf_certified_slice failed", xs, out, n);
}
inline void erf_certified_slice_parallel(const double *xs, double *out, std::size_t n) {
    detail::slice_call(rgsafemath_erf_slice_parallel, "rgsafemath::erf_certified_slice_parallel failed", xs,
               out, n);
}
inline void erfc_certified_slice(const double *xs, double *out, std::size_t n) {
    detail::slice_call(rgsafemath_erfc_slice, "rgsafemath::erfc_certified_slice failed", xs, out, n);
}
inline void erfc_certified_slice_parallel(const double *xs, double *out, std::size_t n) {
    detail::slice_call(rgsafemath_erfc_slice_parallel, "rgsafemath::erfc_certified_slice_parallel failed",
               xs, out, n);
}

inline void atan2_certified_slice(const double *ys, const double *xs, double *out, std::size_t n) {
    const char *what = "rgsafemath::atan2_certified_slice failed";
    detail::require_disjoint(ys, n, out, n, sizeof(double), what);
    detail::require_disjoint(xs, n, out, n, sizeof(double), what);
    detail::require_ok(rgsafemath_atan2_slice(ys, xs, out, n), what);
}
inline void atan2_certified_slice_parallel(const double *ys, const double *xs, double *out,
                                           std::size_t n) {
    const char *what = "rgsafemath::atan2_certified_slice_parallel failed";
    detail::require_disjoint(ys, n, out, n, sizeof(double), what);
    detail::require_disjoint(xs, n, out, n, sizeof(double), what);
    detail::require_ok(rgsafemath_atan2_slice_parallel(ys, xs, out, n), what);
}

/// Batched certified `ln`.
/// Same bits as `ln_certified`.
/// Throws `std::invalid_argument` on a positive-length null or unaligned buffer,
/// or on an overlapping output.
/// A length below 4 calls `ln_certified`.
/// A zero length accepts a null pointer.
inline void ln_certified_slice(const double *xs, double *out, std::size_t n) {
    const char *what = "rgsafemath::ln_certified_slice failed";
    if (n > 0 && (!detail::f64_aligned(xs) || !detail::f64_aligned(out))) {
        throw std::invalid_argument(what);
    }
    detail::require_disjoint(xs, n, out, n, sizeof(double), what);
    if (n < 4) {
        for (std::size_t i = 0; i < n; ++i) {
            out[i] = ln_certified(xs[i]);
        }
        return;
    }
    detail::require_ok(rgsafemath_ln_slice(xs, out, n), what);
}

/// Optional batched logarithm.
/// Same bits as `ln_fast`.
/// `ln_certified_slice` stays the default.
inline void ln_fast_slice(const double *xs, double *out, std::size_t n) {
    const char *what = "rgsafemath::ln_fast_slice failed";
    detail::require_disjoint(xs, n, out, n, sizeof(double), what);
    detail::require_ok(rgsafemath_ln_fast_slice(xs, out, n), what);
}

/// Batched certified scaled complementary error function.
inline void erfcx_certified_slice(const double *xs, double *out, std::size_t n) {
    const char *what = "rgsafemath::erfcx_certified_slice failed";
    detail::require_disjoint(xs, n, out, n, sizeof(double), what);
    detail::require_ok(rgsafemath_erfcx_slice(xs, out, n), what);
}

/// Batched certified derivative of `erfcx`.
inline void erfcx_deriv_certified_slice(const double *xs, double *out, std::size_t n) {
    const char *what = "rgsafemath::erfcx_deriv_certified_slice failed";
    detail::require_disjoint(xs, n, out, n, sizeof(double), what);
    detail::require_ok(rgsafemath_erfcx_deriv_certified_slice(xs, out, n), what);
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

/// Batched certified `sin(x)`.
inline void sin_certified_slice(const double *xs, double *out, std::size_t n) {
    const char *what = "rgsafemath::sin_certified_slice failed";
    detail::require_disjoint(xs, n, out, n, sizeof(double), what);
    detail::require_ok(rgsafemath_sin_slice(xs, out, n), what);
}

/// Batched certified `cos(x)`.
inline void cos_certified_slice(const double *xs, double *out, std::size_t n) {
    const char *what = "rgsafemath::cos_certified_slice failed";
    detail::require_disjoint(xs, n, out, n, sizeof(double), what);
    detail::require_ok(rgsafemath_cos_slice(xs, out, n), what);
}

/// Batched certified `(sin(x), cos(x))`.
inline void sincos_certified_slice(
    const double *xs, std::size_t n, double *s_out, double *c_out) {
    const char *what = "rgsafemath::sincos_certified_slice failed";
    detail::require_disjoint(xs, n, s_out, n, sizeof(double), what);
    detail::require_disjoint(xs, n, c_out, n, sizeof(double), what);
    detail::require_disjoint(s_out, n, c_out, n, sizeof(double), what);
    rgsafemath_sincos_slice(xs, n, s_out, c_out);
}

/// Batched certified `sinh(x)`.
inline void sinh_certified_slice(const double *xs, double *out, std::size_t n) {
    const char *what = "rgsafemath::sinh_certified_slice failed";
    detail::require_disjoint(xs, n, out, n, sizeof(double), what);
    detail::require_ok(rgsafemath_sinh_slice(xs, out, n), what);
}

/// Batched certified `cosh(x)`.
inline void cosh_certified_slice(const double *xs, double *out, std::size_t n) {
    const char *what = "rgsafemath::cosh_certified_slice failed";
    detail::require_disjoint(xs, n, out, n, sizeof(double), what);
    detail::require_ok(rgsafemath_cosh_slice(xs, out, n), what);
}

/// Batched certified `(sinh(x), cosh(x))`.
inline void sinhcosh_certified_slice(
    const double *xs, std::size_t n, double *s_out, double *c_out) {
    const char *what = "rgsafemath::sinhcosh_certified_slice failed";
    detail::require_disjoint(xs, n, s_out, n, sizeof(double), what);
    detail::require_disjoint(xs, n, c_out, n, sizeof(double), what);
    detail::require_disjoint(s_out, n, c_out, n, sizeof(double), what);
    rgsafemath_sinhcosh_slice(xs, n, s_out, c_out);
}

/// Batched certified `tanh(x)`.
inline void tanh_certified_slice(const double *xs, double *out, std::size_t n) {
    const char *what = "rgsafemath::tanh_certified_slice failed";
    detail::require_disjoint(xs, n, out, n, sizeof(double), what);
    detail::require_ok(rgsafemath_tanh_slice(xs, out, n), what);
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
/// Lengths below 8 run inline on every x86-64 unit whose CPU has FMA,
/// including a baseline unit that did not pass `-mfma`.
/// A CPU without FMA, and every other target without `__FMA__`, calls the C ABI.
/// Internal linkage keeps each translation unit on the copy it compiled.
static inline double blue_norm2(const double *x, std::size_t n) noexcept {
#if defined(__x86_64__) && defined(__GNUC__)
#if defined(__FMA__)
    if (n > 0 && n < 8 && detail::f64_aligned(x)) {
        return detail::blue_norm2_short(x, n);
    }
#else
    if (n > 0 && n < 8 && detail::f64_aligned(x) && detail::cpu_has_fma()) {
        return detail::blue_norm2_short(x, n);
    }
#endif
#elif defined(__FMA__)
    if (n > 0 && n < 8 && detail::f64_aligned(x)) {
        return detail::blue_norm2_short(x, n);
    }
#endif
    return rgsafemath_blue_norm2(x, n);
}

/// Optional plain norm. `blue_norm2` stays the certified default.
/// Lengths below 8 run here when the translation unit has SSE2.
/// Length 8 keeps the SSE tree only when the cached ISA check reports AVX-512.
/// Lengths 9 through 32 use the FMA body on an AVX-512 translation unit,
/// or when a cached ISA check selects that body.
/// A constant length from 9 through 32 inlines that body on a baseline unit.
/// Internal linkage keeps each translation unit on the copy it compiled.
#if defined(__GNUC__)
__attribute__((always_inline))
#endif
static inline double norm2_plain(const double *x, std::size_t n) noexcept {
#if !defined(__AVX512F__) && defined(__GNUC__) && defined(__x86_64__) && defined(__SSE2__)
    if (__builtin_constant_p(n) && n >= 9 && n <= 32 && detail::f64_aligned(x) &&
        detail::isa_avx512_cached()) {
        const double sum = detail::sumsq_fma512_const(x, n);
        if (detail::norm_sum_in_window(sum, n)) {
            return detail::sqrt_plain(sum);
        }
    }
#endif
#if defined(__SSE2__)
    double out = 0.0;
    if (detail::norm2_plain_short(x, n, out)) {
        return out;
    }
#endif
    return rgsafemath_norm2_plain(x, n);
}

#if defined(__GNUC__) && defined(__x86_64__)
namespace detail {

/// AVX-512 is selected at runtime on a baseline unit, and at compile time
/// when the translation unit already enables it.
static inline bool rows_use_avx512() noexcept {
#if defined(__AVX512F__)
    return true;
#else
    return isa_avx512_cached() != 0;
#endif
}

static inline double lane_norm_finish(
    double maxv, double sum, double comp, const double *row, std::size_t cols) noexcept {
    if (f64_finite(sum) && f64_finite(comp)) {
        if (maxv >= norm_safe_min() && maxv <= norm_safe_max()) {
            return short_sqrt(max_with_zero(add_ord(sum, comp)));
        }
        if (maxv == 0.0 && sum == 0.0 && comp == 0.0) {
            return 0.0;
        }
    }
    return rgsafemath_blue_norm2(row, cols);
}

static inline double lane_dot_finish(
    double sum, double comp, const double *x, const double *y, std::size_t cols) noexcept {
    if (!f64_finite(sum) || !f64_finite(comp)) {
        return rgsafemath_dot2(x, y, cols);
    }
    return add_ord(sum, comp);
}

/// A lambda would be compiled for the caller's ISA, so these stay real functions.
__attribute__((target("avx512f"), unused)) static void prod_open_pd(
    __m512d &sum, __m512d &comp, __m512d a, __m512d b) noexcept {
    const __m512d zero = _mm512_setzero_pd();
    const __m512d h = _mm512_mul_pd(a, b);
    const __m512d r = _mm512_fmsub_pd(a, b, h);
    sum = _mm512_add_pd(zero, h);
    comp = _mm512_add_pd(zero, _mm512_add_pd(zero, r));
}

__attribute__((target("avx512f"), unused)) static __mmask8 nonfinite_pd(__m512d v) noexcept {
    const __m512i exp = _mm512_set1_epi64(0x7ff0000000000000LL);
    const __m512i bits = _mm512_and_si512(_mm512_castpd_si512(v), exp);
    return _mm512_cmpeq_epi64_mask(bits, exp);
}

__attribute__((target("avx512f"), unused)) static void prod_step_pd(
    __m512d &sum, __m512d &comp, __m512d a, __m512d b) noexcept {
    const __m512d h = _mm512_mul_pd(a, b);
    const __m512d r = _mm512_fmsub_pd(a, b, h);
    const __m512d s = _mm512_add_pd(sum, h);
    const __m512d z = _mm512_sub_pd(s, sum);
    const __m512d q = _mm512_add_pd(_mm512_sub_pd(sum, _mm512_sub_pd(s, z)), _mm512_sub_pd(h, z));
    comp = _mm512_add_pd(comp, _mm512_add_pd(q, r));
    sum = s;
}

__attribute__((target("avx512f"), unused)) static void abs_max_pd(
    __m512d &m, __m512d v, __m512d abs_bits) noexcept {
    const __m512d av = _mm512_castsi512_pd(
        _mm512_and_si512(_mm512_castpd_si512(v), _mm512_castpd_si512(abs_bits)));
    const __mmask8 gt = _mm512_cmp_pd_mask(av, m, _CMP_GT_OQ);
    m = _mm512_mask_blend_pd(gt, m, av);
}

__attribute__((target("avx512f"), unused)) static void columns_3(
    const double *origin, std::size_t cols, __m512d &v0, __m512d &v1, __m512d &v2) noexcept {
    if (cols == 1) {
        v0 = _mm512_loadu_pd(origin);
        return;
    }
    if (cols == 2) {
        const __m512d a = _mm512_loadu_pd(origin);
        const __m512d b = _mm512_loadu_pd(origin + 8);
        v0 = _mm512_permutex2var_pd(a, _mm512_setr_epi64(0, 2, 4, 6, 8, 10, 12, 14), b);
        v1 = _mm512_permutex2var_pd(a, _mm512_setr_epi64(1, 3, 5, 7, 9, 11, 13, 15), b);
        return;
    }
    const __m512d a = _mm512_loadu_pd(origin);
    const __m512d b = _mm512_loadu_pd(origin + 8);
    const __m512d c0 = _mm512_loadu_pd(origin + 16);
    const __mmask8 hi = 0xE0;
    const __m512d ab0 = _mm512_permutex2var_pd(a, _mm512_setr_epi64(0, 3, 6, 9, 12, 15, 0, 0), b);
    const __m512d bc0 = _mm512_permutex2var_pd(b, _mm512_setr_epi64(0, 0, 0, 0, 0, 0, 10, 13), c0);
    const __m512d ab1 = _mm512_permutex2var_pd(a, _mm512_setr_epi64(1, 4, 7, 10, 13, 0, 0, 0), b);
    const __m512d bc1 = _mm512_permutex2var_pd(b, _mm512_setr_epi64(0, 0, 0, 0, 0, 8, 11, 14), c0);
    const __m512d ab2 = _mm512_permutex2var_pd(a, _mm512_setr_epi64(2, 5, 8, 11, 14, 0, 0, 0), b);
    const __m512d bc2 = _mm512_permutex2var_pd(b, _mm512_setr_epi64(0, 0, 0, 0, 0, 9, 12, 15), c0);
    v0 = _mm512_mask_blend_pd(0xC0, ab0, bc0);
    v1 = _mm512_mask_blend_pd(hi, ab1, bc1);
    v2 = _mm512_mask_blend_pd(hi, ab2, bc2);
}

/// Eight short rows in one register. Widths 1, 2, and 3 are transposed.
/// Wider short rows stay on the C kernel, which gathers them.
__attribute__((target("avx512f"), unused)) static void pack_norm_rows_3(
    const double *data, std::size_t rows, std::size_t cols, double *out) noexcept {
    const __m512d abs_bits = _mm512_castsi512_pd(_mm512_set1_epi64(0x7fffffffffffffffLL));
    std::size_t row = 0;
    while (row + 8 <= rows) {
        const double *origin = data + row * cols;
        __m512d p = _mm512_setzero_pd();
        __m512d comp = _mm512_setzero_pd();
        __m512d m = _mm512_setzero_pd();
        __m512d v0 = _mm512_setzero_pd();
        __m512d v1 = _mm512_setzero_pd();
        __m512d v2 = _mm512_setzero_pd();
        columns_3(origin, cols, v0, v1, v2);
        prod_open_pd(p, comp, v0, v0);
        abs_max_pd(m, v0, abs_bits);
        if (cols > 1) {
            prod_step_pd(p, comp, v1, v1);
            abs_max_pd(m, v1, abs_bits);
        }
        if (cols > 2) {
            prod_step_pd(p, comp, v2, v2);
            abs_max_pd(m, v2, abs_bits);
        }
        const __m512d zero = _mm512_setzero_pd();
        const __mmask8 finite =
            static_cast<__mmask8>(~(nonfinite_pd(p) | nonfinite_pd(comp)));
        const __mmask8 in_band = static_cast<__mmask8>(
            _mm512_cmp_pd_mask(m, _mm512_set1_pd(norm_safe_min()), _CMP_GE_OQ) &
            _mm512_cmp_pd_mask(m, _mm512_set1_pd(norm_safe_max()), _CMP_LE_OQ));
        const __mmask8 is_zero = static_cast<__mmask8>(
            _mm512_cmp_pd_mask(m, zero, _CMP_EQ_OQ) & _mm512_cmp_pd_mask(p, zero, _CMP_EQ_OQ) &
            _mm512_cmp_pd_mask(comp, zero, _CMP_EQ_OQ));
        const __mmask8 good = static_cast<__mmask8>(finite & (in_band | is_zero));
        if (good == 0xff) {
            const __m512d sum = _mm512_add_pd(p, comp);
            const __mmask8 neg = _mm512_cmp_pd_mask(sum, zero, _CMP_LT_OQ);
            const __m512d rooted = _mm512_sqrt_pd(_mm512_mask_blend_pd(neg, sum, zero));
            _mm512_storeu_pd(out + row, _mm512_mask_blend_pd(in_band, zero, rooted));
        } else {
            double ps[8];
            double cs[8];
            double ms[8];
            _mm512_storeu_pd(ps, p);
            _mm512_storeu_pd(cs, comp);
            _mm512_storeu_pd(ms, m);
            for (int k = 0; k < 8; ++k) {
                out[row + static_cast<std::size_t>(k)] = lane_norm_finish(
                    ms[k], ps[k], cs[k], data + (row + static_cast<std::size_t>(k)) * cols, cols);
            }
        }
        row += 8;
    }
    while (row < rows) {
        out[row] = blue_norm2(data + row * cols, cols);
        row += 1;
    }
}

__attribute__((target("avx512f"), unused)) static void pack_dot_rows_3(
    const double *x, const double *y, std::size_t rows, std::size_t cols, double *out) noexcept {
    std::size_t row = 0;
    while (row + 8 <= rows) {
        __m512d x0 = _mm512_setzero_pd();
        __m512d x1 = _mm512_setzero_pd();
        __m512d x2 = _mm512_setzero_pd();
        __m512d y0 = _mm512_setzero_pd();
        __m512d y1 = _mm512_setzero_pd();
        __m512d y2 = _mm512_setzero_pd();
        columns_3(x + row * cols, cols, x0, x1, x2);
        columns_3(y + row * cols, cols, y0, y1, y2);
        __m512d p = _mm512_setzero_pd();
        __m512d comp = _mm512_setzero_pd();
        prod_open_pd(p, comp, x0, y0);
        if (cols > 1) {
            prod_step_pd(p, comp, x1, y1);
        }
        if (cols > 2) {
            prod_step_pd(p, comp, x2, y2);
        }
        if ((nonfinite_pd(p) | nonfinite_pd(comp)) == 0) {
            _mm512_storeu_pd(out + row, _mm512_add_pd(p, comp));
        } else {
            double ps[8];
            double cs[8];
            _mm512_storeu_pd(ps, p);
            _mm512_storeu_pd(cs, comp);
            for (int k = 0; k < 8; ++k) {
                const std::size_t idx = row + static_cast<std::size_t>(k);
                out[idx] = lane_dot_finish(ps[k], cs[k], x + idx * cols, y + idx * cols, cols);
            }
        }
        row += 8;
    }
    while (row < rows) {
        out[row] = dot2(x + row * cols, y + row * cols, cols);
        row += 1;
    }
}

} // namespace detail
#endif

/// Batched Euclidean 2-norms for each row of a contiguous row-major `rows x cols` matrix.
/// Widths 1, 2, and 3 with at least eight rows and fewer than 65536 entries are
/// packed in this header on AVX-512. Larger batches and other short widths use
/// the C kernel, which reuses the worker pool.
inline void blue_norm2_rows(
    const double *data, std::size_t rows, std::size_t cols, double *out) {
    const char *what = "rgsafemath::blue_norm2_rows failed";
    const std::size_t total = detail::checked_prod(rows, cols, what);
    detail::require_disjoint(data, total, out, rows, sizeof(double), what);
#if defined(__GNUC__) && defined(__x86_64__)
    // Below this product the inline pack stays on the caller. At or above it
    // the C kernel reuses the worker pool, and this header does not.
    if (cols >= 1 && cols <= 3 && rows >= 8 && total < 65536 && detail::f64_aligned(data) &&
        detail::f64_aligned(out) && detail::rows_use_avx512()) {
        detail::pack_norm_rows_3(data, rows, cols, out);
        return;
    }
#endif
    detail::require_ok(rgsafemath_blue_norm2_rows(data, rows, cols, out), what);
}

/// Certified dot of each row of `x` with the same row of `y`.
/// `out[r]` matches `dot2` on that row. `x` and `y` may alias. `out` must not.
/// Widths 1, 2, and 3 with at least eight rows and fewer than 65536 entries are
/// packed in this header on AVX-512. Larger batches and other short widths use
/// the C kernel, which reuses the worker pool.
inline void dot2_rows(
    const double *x, const double *y, std::size_t rows, std::size_t cols, double *out) {
    const char *what = "rgsafemath::dot2_rows failed";
    const std::size_t total = detail::checked_prod(rows, cols, what);
    detail::require_disjoint(x, total, out, rows, sizeof(double), what);
    detail::require_disjoint(y, total, out, rows, sizeof(double), what);
#if defined(__GNUC__) && defined(__x86_64__)
    // Below this product the inline pack stays on the caller. At or above it
    // the C kernel reuses the worker pool, and this header does not.
    if (cols >= 1 && cols <= 3 && rows >= 8 && total < 65536 && detail::f64_aligned(x) &&
        detail::f64_aligned(y) && detail::f64_aligned(out) && detail::rows_use_avx512()) {
        detail::pack_dot_rows_3(x, y, rows, cols, out);
        return;
    }
#endif
    detail::require_ok(rgsafemath_dot2_rows(x, y, rows, cols, out), what);
}

/// Singularity-free angle in `[0, pi]` between `x` and `y`.
inline double angle_rad(const double *x, const double *y, std::size_t n) noexcept {
    return rgsafemath_angle_rad(x, y, n);
}

/// Optional angle from plain norms. `angle_rad` stays the certified default.
inline double angle_rad_plain(const double *x, const double *y, std::size_t n) noexcept {
    return rgsafemath_angle_rad_plain(x, y, n);
}

/// Angle together with both input norms. The angle matches `angle_rad`.
struct AngleWithNorms {
    double angle;
    double norm_x;
    double norm_y;
};

inline AngleWithNorms angle_rad_with_norms(const double *x, const double *y, std::size_t n) {
    AngleWithNorms out{0.0, 0.0, 0.0};
    detail::require_ok(
        rgsafemath_angle_rad_with_norms(x, y, n, &out.angle, &out.norm_x, &out.norm_y),
        "rgsafemath::angle_rad_with_norms failed");
    return out;
}

/// Unsigned acute angle in `[0, pi/2]` between `x` and `y`.
inline double acute_angle_rad(const double *x, const double *y, std::size_t n) noexcept {
    return rgsafemath_acute_angle_rad(x, y, n);
}

/// Acute angle together with both input norms.
/// The angle matches `acute_angle_rad` and each norm matches `blue_norm2`.
inline AngleWithNorms acute_angle_rad_with_norms(const double *x, const double *y, std::size_t n) {
    AngleWithNorms out{0.0, 0.0, 0.0};
    detail::require_ok(
        rgsafemath_acute_angle_rad_with_norms(x, y, n, &out.angle, &out.norm_x, &out.norm_y),
        "rgsafemath::acute_angle_rad_with_norms failed");
    return out;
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
/// in place. `out_dr` has length `m` and `out_dc` has length `n`. A matrix with a NaN or an
/// infinity gives NaN in all three.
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

/// Two-sided Ruiz infinity-norm equilibration on a column-major `m x n` matrix. A matrix with a
/// NaN or an infinity gives NaN in `a`, `out_dr` and `out_dc`.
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
/// A column with a NaN or an infinity and every column after it are all NaN, and the rank counts
/// only the columns before them.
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

static inline double dot2(std::span<const double> x, std::span<const double> y) {
    if (x.size() != y.size()) {
        throw std::invalid_argument("rgsafemath::dot2 length mismatch");
    }
    return dot2(x.data(), y.data(), x.size());
}

#if defined(__GNUC__)
__attribute__((always_inline))
#endif
static inline double dot_plain_simd(std::span<const double> x, std::span<const double> y) {
    if (x.size() != y.size()) {
        throw std::invalid_argument("rgsafemath::dot_plain_simd length mismatch");
    }
    return dot_plain_simd(x.data(), y.data(), x.size());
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

inline void ln_certified_slice(std::span<const double> xs, std::span<double> out) {
    if (xs.size() != out.size()) {
        throw std::invalid_argument("rgsafemath::ln_certified_slice length mismatch");
    }
    ln_certified_slice(xs.data(), out.data(), xs.size());
}

inline void ln_fast_slice(std::span<const double> xs, std::span<double> out) {
    if (xs.size() != out.size()) {
        throw std::invalid_argument("rgsafemath::ln_fast_slice length mismatch");
    }
    ln_fast_slice(xs.data(), out.data(), xs.size());
}

inline void erfcx_certified_slice(std::span<const double> xs, std::span<double> out) {
    if (xs.size() != out.size()) {
        throw std::invalid_argument("rgsafemath::erfcx_certified_slice length mismatch");
    }
    erfcx_certified_slice(xs.data(), out.data(), xs.size());
}

inline void erfcx_deriv_certified_slice(std::span<const double> xs, std::span<double> out) {
    if (xs.size() != out.size()) {
        throw std::invalid_argument("rgsafemath::erfcx_deriv_certified_slice length mismatch");
    }
    erfcx_deriv_certified_slice(xs.data(), out.data(), xs.size());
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

inline void sin_certified_slice(std::span<const double> xs, std::span<double> out) {
    if (xs.size() != out.size()) {
        throw std::invalid_argument("rgsafemath::sin_certified_slice length mismatch");
    }
    sin_certified_slice(xs.data(), out.data(), xs.size());
}

inline void cos_certified_slice(std::span<const double> xs, std::span<double> out) {
    if (xs.size() != out.size()) {
        throw std::invalid_argument("rgsafemath::cos_certified_slice length mismatch");
    }
    cos_certified_slice(xs.data(), out.data(), xs.size());
}

inline void sincos_certified_slice(
    std::span<const double> xs, std::span<double> s_out, std::span<double> c_out) {
    if (xs.size() != s_out.size() || xs.size() != c_out.size()) {
        throw std::invalid_argument("rgsafemath::sincos_certified_slice length mismatch");
    }
    sincos_certified_slice(xs.data(), xs.size(), s_out.data(), c_out.data());
}

inline void sinh_certified_slice(std::span<const double> xs, std::span<double> out) {
    if (xs.size() != out.size()) {
        throw std::invalid_argument("rgsafemath::sinh_certified_slice length mismatch");
    }
    sinh_certified_slice(xs.data(), out.data(), xs.size());
}

inline void cosh_certified_slice(std::span<const double> xs, std::span<double> out) {
    if (xs.size() != out.size()) {
        throw std::invalid_argument("rgsafemath::cosh_certified_slice length mismatch");
    }
    cosh_certified_slice(xs.data(), out.data(), xs.size());
}

inline void sinhcosh_certified_slice(
    std::span<const double> xs, std::span<double> s_out, std::span<double> c_out) {
    if (xs.size() != s_out.size() || xs.size() != c_out.size()) {
        throw std::invalid_argument("rgsafemath::sinhcosh_certified_slice length mismatch");
    }
    sinhcosh_certified_slice(xs.data(), xs.size(), s_out.data(), c_out.data());
}

inline void tanh_certified_slice(std::span<const double> xs, std::span<double> out) {
    if (xs.size() != out.size()) {
        throw std::invalid_argument("rgsafemath::tanh_certified_slice length mismatch");
    }
    tanh_certified_slice(xs.data(), out.data(), xs.size());
}

static inline double blue_norm2(std::span<const double> x) noexcept {
    return blue_norm2(x.data(), x.size());
}

#if defined(__GNUC__)
__attribute__((always_inline))
#endif
static inline double norm2_plain(std::span<const double> x) noexcept {
    return norm2_plain(x.data(), x.size());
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

inline std::vector<double> dot2_rows(
    std::span<const double> x, std::span<const double> y, std::size_t rows, std::size_t cols) {
    const char *what = "rgsafemath::dot2_rows shape mismatch";
    const std::size_t total = detail::checked_prod(rows, cols, what);
    if (x.size() != total || y.size() != total) {
        throw std::invalid_argument(what);
    }
    std::vector<double> out(rows);
    dot2_rows(
        x.empty() ? nullptr : x.data(), y.empty() ? nullptr : y.data(), rows, cols,
        out.empty() ? nullptr : out.data());
    return out;
}

inline double angle_rad(std::span<const double> x, std::span<const double> y) {
    if (x.size() != y.size()) {
        throw std::invalid_argument("rgsafemath::angle_rad length mismatch");
    }
    return angle_rad(x.data(), y.data(), x.size());
}

inline double angle_rad_plain(std::span<const double> x, std::span<const double> y) {
    if (x.size() != y.size()) {
        throw std::invalid_argument("rgsafemath::angle_rad_plain length mismatch");
    }
    return angle_rad_plain(x.data(), y.data(), x.size());
}

inline AngleWithNorms angle_rad_with_norms(std::span<const double> x, std::span<const double> y) {
    if (x.size() != y.size()) {
        throw std::invalid_argument("rgsafemath::angle_rad_with_norms length mismatch");
    }
    return angle_rad_with_norms(x.data(), y.data(), x.size());
}

inline double acute_angle_rad(std::span<const double> x, std::span<const double> y) {
    if (x.size() != y.size()) {
        throw std::invalid_argument("rgsafemath::acute_angle_rad length mismatch");
    }
    return acute_angle_rad(x.data(), y.data(), x.size());
}

inline AngleWithNorms acute_angle_rad_with_norms(
    std::span<const double> x, std::span<const double> y) {
    if (x.size() != y.size()) {
        throw std::invalid_argument("rgsafemath::acute_angle_rad_with_norms length mismatch");
    }
    return acute_angle_rad_with_norms(x.data(), y.data(), x.size());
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

/// Cholesky factor `L` of `A + shift I`, from the lower triangle of a symmetric `A` of order `n`.
///
/// A pivot that is not finite and positive throws `std::runtime_error`, every other failure
/// `std::invalid_argument`. The object can be moved but not copied.
class SpdFactor {
public:
    static constexpr int row_major = RGSAFEMATH_ORDER_ROW_MAJOR;
    static constexpr int col_major = RGSAFEMATH_ORDER_COL_MAJOR;

    SpdFactor(const double *a, std::size_t n, int order, double shift = 0.0)
        : SpdFactor(a, n, order, &shift, 1) {}

    /// Uses the first of `shifts` for which the factorization completes, see `shift()`.
    SpdFactor(
        const double *a, std::size_t n, int order, const double *shifts, std::size_t n_shifts) {
        rgsafemath_spd_factor *handle = nullptr;
        std::size_t column = 0;
        double value = 0.0;
        const int32_t rc =
            rgsafemath_spd_factor_new(a, n, order, shifts, n_shifts, &handle, &column, &value);
        handle_.reset(handle);
        if (rc == RGSAFEMATH_ERR_PIVOT) {
            char text[128];
            std::snprintf(
                text, sizeof text,
                "rgsafemath::SpdFactor: pivot %.17g of column %zu is not finite and positive",
                value, column);
            throw std::runtime_error(text);
        }
        detail::require_ok(rc, "rgsafemath::SpdFactor: invalid matrix");
    }

    std::size_t dimension() const noexcept { return rgsafemath_spd_factor_dim(handle_.get()); }
    double shift() const noexcept { return rgsafemath_spd_factor_shift(handle_.get()); }
    double log_det() const noexcept { return rgsafemath_spd_factor_log_det(handle_.get()); }
    double cond_one_norm() const noexcept { return rgsafemath_spd_factor_cond_one(handle_.get()); }

    /// `L` with zeros above the diagonal.
    std::vector<double> lower(int order) const {
        std::vector<double> out(dimension() * dimension());
        detail::require_ok(
            rgsafemath_spd_factor_lower(handle_.get(), out.data(), order),
            "rgsafemath::SpdFactor::lower failed");
        return out;
    }

    /// The symmetric inverse of `A + shift I`.
    std::vector<double> inverse() const {
        std::vector<double> out(dimension() * dimension());
        detail::require_ok(
            rgsafemath_spd_factor_inverse(handle_.get(), out.data()),
            "rgsafemath::SpdFactor::inverse failed");
        return out;
    }

    /// Solves `L x = b` for `nrhs` columns. `x` may be `b`, here and in the next two.
    void forward(
        const double *b, double *x, std::size_t nrhs = 1, int order = col_major) const {
        detail::require_ok(
            rgsafemath_spd_factor_forward(handle_.get(), b, x, nrhs, order),
            "rgsafemath::SpdFactor::forward failed");
    }

    /// Solves `L^T x = b`.
    void backward(
        const double *b, double *x, std::size_t nrhs = 1, int order = col_major) const {
        detail::require_ok(
            rgsafemath_spd_factor_backward(handle_.get(), b, x, nrhs, order),
            "rgsafemath::SpdFactor::backward failed");
    }

    /// Solves `(A + shift I) x = b`.
    void solve(const double *b, double *x, std::size_t nrhs = 1, int order = col_major) const {
        detail::require_ok(
            rgsafemath_spd_factor_solve(handle_.get(), b, x, nrhs, order),
            "rgsafemath::SpdFactor::solve failed");
    }

private:
    struct Free {
        void operator()(rgsafemath_spd_factor *factor) const noexcept {
            rgsafemath_spd_factor_free(factor);
        }
    };
    std::unique_ptr<rgsafemath_spd_factor, Free> handle_;
};

/// Proves that `A + shift I` is positive definite, from its lower triangle. `false` is no
/// statement.
inline bool proves_positive_definite(
    const double *a, std::size_t n, int order, double shift = 0.0) {
    int32_t proved = 0;
    detail::require_ok(
        rgsafemath_proves_positive_definite(a, n, order, shift, &proved),
        "rgsafemath::proves_positive_definite failed");
    return proved == 1;
}

/// Optional memory walk for a long plain norm.
/// `norm2_plain` stays the serial plain kernel.
static inline double norm2_plain_walk(const double *x, std::size_t n, const rgsafemath_walk_options_t &opts) noexcept {
    return rgsafemath_norm2_plain_walk(x, n, &opts);
}

/// Optional memory walk for a long plain dot.
static inline double dot_plain_walk(const double *x, const double *y, std::size_t n, const rgsafemath_walk_options_t &opts) noexcept {
    return rgsafemath_dot_plain_walk(x, y, n, &opts);
}

/// Optional masked-tail norm for lengths 9 through 31.
///
/// A masked AVX-512 load takes the tail. Other lengths use the serial plain norm.
static inline double norm2_plain_masked(const double *x, std::size_t n) noexcept {
#if defined(__AVX512F__)
    if (n >= 9 && n <= 31 && (n % 8) != 0) {
        __m512d s = _mm512_setzero_pd();
        std::size_t i = 0;
        for (; i + 8 <= n; i += 8) {
            const __m512d a = _mm512_loadu_pd(x + i);
            s = _mm512_fmadd_pd(a, a, s);
        }
        const __mmask8 mask = static_cast<__mmask8>((1u << (n - i)) - 1u);
        const __m512d a = _mm512_maskz_loadu_pd(mask, x + i);
        s = _mm512_fmadd_pd(a, a, s);
        const double sum = detail::hsum512(s);
        if (detail::norm_sum_in_window(sum, n)) {
            return detail::sqrt_plain(sum);
        }
    }
#endif
    return rgsafemath_norm2_plain_masked(x, n);
}

/// Optional masked-tail dot for lengths 9 through 31.
///
/// A masked AVX-512 load takes the tail. Other lengths use the serial plain dot.
static inline double dot_plain_masked(const double *x, const double *y, std::size_t n) noexcept {
#if defined(__AVX512F__)
    if (n >= 9 && n <= 31 && (n % 8) != 0) {
        __m512d s = _mm512_setzero_pd();
        std::size_t i = 0;
        for (; i + 8 <= n; i += 8) {
            s = _mm512_fmadd_pd(_mm512_loadu_pd(x + i), _mm512_loadu_pd(y + i), s);
        }
        const __mmask8 mask = static_cast<__mmask8>((1u << (n - i)) - 1u);
        s = _mm512_fmadd_pd(_mm512_maskz_loadu_pd(mask, x + i), _mm512_maskz_loadu_pd(mask, y + i), s);
        const double sum = detail::hsum512(s);
        if (detail::dot_sum_in_window(sum)) {
            return sum;
        }
    }
#endif
    return rgsafemath_dot_plain_masked(x, y, n);
}

/// Optional unguarded length-3 norm.
///
/// The square sum is not checked against the normal band.
static inline double norm2_plain_unguarded3(const double *x) noexcept {
    return std::sqrt(x[0] * x[0] + x[1] * x[1] + x[2] * x[2]);
}

/// Optional unguarded length-3 dot.
///
/// The product sum is not checked against the normal band.
static inline double dot_plain_unguarded3(const double *x, const double *y) noexcept {
    const double sum = (x[0] * y[0] + x[1] * y[1]) + x[2] * y[2];
    return sum == 0.0 ? 0.0 : sum;
}

/// Stored scalars of a grid layout.
static inline std::size_t grid_scalars(const rgsafemath_grid_layout_t &layout) noexcept {
    return rgsafemath_grid_scalars(&layout);
}

/// Storage index of a cell.
static inline std::int32_t grid_index(const rgsafemath_grid_layout_t &layout, std::uint64_t c0, std::uint64_t c1, std::uint64_t c2, std::uint64_t *out) noexcept {
    return rgsafemath_grid_index(&layout, c0, c1, c2, out);
}

/// Cell of a storage index.
static inline std::int32_t grid_cell(const rgsafemath_grid_layout_t &layout, std::uint64_t d, std::uint64_t *out) noexcept {
    return rgsafemath_grid_cell(&layout, d, out);
}

/// Copy a row-major grid into the layout's storage order.
static inline std::int32_t grid_from_row_major(const rgsafemath_grid_layout_t &layout, const double *src, std::size_t src_len, double *dst, std::size_t dst_len) noexcept {
    return rgsafemath_grid_from_row_major(&layout, src, src_len, dst, dst_len);
}

/// Copy the layout's storage order back into row-major order.
static inline std::int32_t grid_to_row_major(const rgsafemath_grid_layout_t &layout, const double *src, std::size_t src_len, double *dst, std::size_t dst_len) noexcept {
    return rgsafemath_grid_to_row_major(&layout, src, src_len, dst, dst_len);
}

/// Face-neighbor stencil over a grid in the layout's storage order.
///
/// A zero `parallel` flag uses the default body on one thread.
/// A nonzero flag uses that body on chunks of storage cells.
/// A row-major chunk of 0 grows to about four tasks per thread.
/// A blocked chunk grows to whole lines.
/// Each chunk visits only its own lines and prepared runs.
/// A row-major chunk visits only the rows in its range.
/// The bits match the decode body.
static inline std::int32_t grid_stencil(const rgsafemath_grid_layout_t &layout, const double *src, double *dst, std::size_t len, std::uint32_t boundary, std::uint32_t parallel) noexcept {
    return rgsafemath_grid_stencil(&layout, src, dst, len, boundary, parallel);
}

/// Default options for a face-neighbor stencil.
static inline rgsafemath_grid_stencil_options_t grid_stencil_options_default() noexcept {
    return rgsafemath_grid_stencil_options_default();
}

/// Face-neighbor stencil with chosen options.
static inline std::int32_t grid_stencil_with(const rgsafemath_grid_layout_t &layout, const double *src, double *dst, std::size_t len, std::uint32_t boundary, const rgsafemath_grid_stencil_options_t &opts) noexcept {
    return rgsafemath_grid_stencil_with(&layout, src, dst, len, boundary, &opts);
}

/// Build a prepared face-neighbor table.
static inline rgsafemath_grid_neighbors_t *grid_neighbors_new(const rgsafemath_grid_layout_t &layout, std::uint32_t boundary) noexcept {
    return rgsafemath_grid_neighbors_new(&layout, boundary);
}

/// Free a prepared face-neighbor table.
static inline void grid_neighbors_free(rgsafemath_grid_neighbors_t *nb) noexcept {
    rgsafemath_grid_neighbors_free(nb);
}

/// Face-neighbor stencil over a prepared table.
static inline std::int32_t grid_neighbors_stencil(const rgsafemath_grid_neighbors_t *nb, const double *src, double *dst, std::size_t len, const rgsafemath_grid_stencil_options_t &opts) noexcept {
    return rgsafemath_grid_neighbors_stencil(nb, src, dst, len, &opts);
}

/// Inline row-major scalar face-neighbor stencil over a 2D periodic grid.
///
/// Interior cells use fixed strides.
/// The bits match the ordered stencil.
static inline void grid_stencil_row_major_2d_periodic(const double *src, double *dst, std::size_t ny, std::size_t nx) noexcept {
    if (ny == 0 || nx == 0) {
        return;
    }
    for (std::size_t y = 0; y < ny; ++y) {
        const std::size_t ym = y == 0 ? ny - 1 : y - 1;
        const std::size_t yp = y + 1 == ny ? 0 : y + 1;
        const double *row = src + y * nx;
        const double *up = src + ym * nx;
        const double *dn = src + yp * nx;
        double *out = dst + y * nx;
        const std::size_t left = nx - 1;
        const std::size_t right = nx == 1 ? 0 : 1;
        double acc0 = 0.0;
        acc0 += up[0];
        acc0 += dn[0];
        acc0 += row[left];
        acc0 += row[right];
        out[0] = acc0 - 4.0 * row[0];
        std::size_t x = 1;
        if (nx >= 3) {
            for (; x + 1 < nx; ++x) {
                double acc = 0.0;
                acc += up[x];
                acc += dn[x];
                acc += row[x - 1];
                acc += row[x + 1];
                out[x] = acc - 4.0 * row[x];
            }
        }
        if (nx >= 2) {
            double acc = 0.0;
            acc += up[nx - 1];
            acc += dn[nx - 1];
            acc += row[nx - 2];
            acc += row[0];
            out[nx - 1] = acc - 4.0 * row[nx - 1];
        }
        (void)x;
    }
}

inline rgsafemath_binary128_t binary128_add(rgsafemath_binary128_t a, rgsafemath_binary128_t b) {
    rgsafemath_binary128_t out{};
    if (rgsafemath_binary128_add(&a, &b, &out) != RGSAFEMATH_OK) {
        throw std::invalid_argument("rgsafemath::binary128_add");
    }
    return out;
}

inline rgsafemath_binary128_t binary128_mul(rgsafemath_binary128_t a, rgsafemath_binary128_t b) {
    rgsafemath_binary128_t out{};
    if (rgsafemath_binary128_mul(&a, &b, &out) != RGSAFEMATH_OK) {
        throw std::invalid_argument("rgsafemath::binary128_mul");
    }
    return out;
}

inline rgsafemath_binary128_t binary128_fma(
    rgsafemath_binary128_t a, rgsafemath_binary128_t b, rgsafemath_binary128_t c) {
    rgsafemath_binary128_t out{};
    if (rgsafemath_binary128_fma(&a, &b, &c, &out) != RGSAFEMATH_OK) {
        throw std::invalid_argument("rgsafemath::binary128_fma");
    }
    return out;
}

inline rgsafemath_binary128_t binary128_parse(const char *text) {
    rgsafemath_binary128_t out{};
    if (rgsafemath_binary128_parse(text, &out) != RGSAFEMATH_OK) {
        throw std::invalid_argument("rgsafemath::binary128_parse");
    }
    return out;
}

// C = A B with A m by k, B k by n, and C m by n.
// All three matrices are row-major, and k is the shared dimension.
// C is overwritten.
inline void binary128_gemm(
    const rgsafemath_binary128_t *a,
    const rgsafemath_binary128_t *b,
    rgsafemath_binary128_t *c,
    std::size_t m,
    std::size_t n,
    std::size_t k,
    rgsafemath_binary128_opts_t opts = {}) {
    if (rgsafemath_binary128_gemm(a, b, c, m, n, k, &opts) != RGSAFEMATH_OK) {
        throw std::invalid_argument("rgsafemath::binary128_gemm");
    }
}

#if defined(__cplusplus) && __cplusplus >= 202002L
inline void binary128_add_slice(
    std::span<const rgsafemath_binary128_t> a,
    std::span<const rgsafemath_binary128_t> b,
    std::span<rgsafemath_binary128_t> out,
    rgsafemath_binary128_opts_t opts = {}) {
    if (a.size() != b.size() || a.size() != out.size()) {
        throw std::invalid_argument("rgsafemath::binary128_add_slice");
    }
    const auto *ap = a.empty() ? nullptr : a.data();
    const auto *bp = b.empty() ? nullptr : b.data();
    auto *op = out.empty() ? nullptr : out.data();
    if (rgsafemath_binary128_add_slice(ap, bp, op, a.size(), &opts) != RGSAFEMATH_OK) {
        throw std::invalid_argument("rgsafemath::binary128_add_slice");
    }
}
#endif

#if defined(RGSAFEMATH_HAS_FLOAT128)
using binary128_float_t = rgsafemath_float128_t;
inline rgsafemath_binary128_t binary128_from_float128(binary128_float_t value) {
    rgsafemath_binary128_t out{};
    static_assert(sizeof(value) == sizeof(out), "float128 must be the IEEE binary128 encoding");
    std::memcpy(&out, &value, sizeof(out));
#if __BYTE_ORDER__ == __ORDER_BIG_ENDIAN__
    uint64_t swap = out.lo;
    out.lo = out.hi;
    out.hi = swap;
#endif
    return out;
}

inline binary128_float_t binary128_to_float128(rgsafemath_binary128_t value) {
#if __BYTE_ORDER__ == __ORDER_BIG_ENDIAN__
    uint64_t swap = value.lo;
    value.lo = value.hi;
    value.hi = swap;
#endif
    binary128_float_t out{};
    std::memcpy(&out, &value, sizeof(value));
    return out;
}
#endif

} // namespace rgsafemath

#endif // RGSAFEMATH_HPP
