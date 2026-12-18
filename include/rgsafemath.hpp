// MIT License -- Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>
#ifndef RGSAFEMATH_HPP
#define RGSAFEMATH_HPP

#include "rgsafemath.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <stdexcept>
#include <utility>
#include <vector>

#if defined(__cplusplus) && __cplusplus >= 202002L
#include <span>
#endif

// Prevent implicit FP contraction in inline EFT helpers without leaking a
// file-scope pragma into consumer translation units and without attaching
// GCC's optimize("fp-contract=off") attribute (which blocks inlining into -O3
// callers). Clang scopes `#pragma clang fp contract(off)` to a compound
// statement; GCC uses a zero-instruction register value barrier on intermediate
// rounded values.
namespace rgsafemath {

namespace detail {
inline double round_barrier(double x) noexcept {
#if defined(__GNUC__) && !defined(__clang__) && (defined(__x86_64__) || defined(__i386__)) && defined(__SSE2__)
    __asm__("" : "+x"(x));
    return x;
#elif defined(__GNUC__) && !defined(__clang__) && defined(__aarch64__)
    __asm__("" : "+w"(x));
    return x;
#elif defined(__GNUC__) && !defined(__clang__)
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
    const double s = a + b;
    const double v = s - a;
    const double e = (a - (s - v)) + (b - v);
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

} // namespace detail

/// Batched certified `exp`. Throws `std::invalid_argument` on a null buffer.
inline void exp_certified_slice(const double *xs, double *out, std::size_t n) {
    detail::require_ok(rgsafemath_exp_slice(xs, out, n), "rgsafemath::exp_certified_slice failed");
}

/// Batched certified scaled complementary error function.
inline void erfcx_certified_slice(const double *xs, double *out, std::size_t n) {
    detail::require_ok(
        rgsafemath_erfcx_slice(xs, out, n), "rgsafemath::erfcx_certified_slice failed");
}

/// Batched certified `phi1`.
inline void phi1_certified_slice(const double *xs, double *out, std::size_t n) {
    detail::require_ok(rgsafemath_phi1_slice(xs, out, n), "rgsafemath::phi1_certified_slice failed");
}

/// Batched certified `phi2`.
inline void phi2_certified_slice(const double *xs, double *out, std::size_t n) {
    detail::require_ok(rgsafemath_phi2_slice(xs, out, n), "rgsafemath::phi2_certified_slice failed");
}

/// Batched certified `sin(pi*x)`.
inline void sinpi_certified_slice(const double *xs, double *out, std::size_t n) {
    detail::require_ok(
        rgsafemath_sinpi_slice(xs, out, n), "rgsafemath::sinpi_certified_slice failed");
}

/// Batched certified `cos(pi*x)`.
inline void cospi_certified_slice(const double *xs, double *out, std::size_t n) {
    detail::require_ok(
        rgsafemath_cospi_slice(xs, out, n), "rgsafemath::cospi_certified_slice failed");
}

/// Batched certified `(sin(pi*x), cos(pi*x))`.
inline void sincospi_certified_slice(
    const double *xs, std::size_t n, double *s_out, double *c_out) noexcept {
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
    std::vector<double> out(m * n);
    detail::require_ok(
        rgsafemath_gemm_exact_residual(a, b, c, m, k, n, out.empty() ? nullptr : out.data()),
        "rgsafemath::gemm_exact_residual failed");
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
    const std::size_t mn = m * n;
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
        "rgsafemath::centered_crt_gemm_i64 failed");
    return out;
}

struct OutputLatticePacked {
    std::vector<std::uint8_t> packed;
    std::vector<std::uint16_t> moduli;
    std::int32_t lattice_exp = 0;
    bool covered = false;
};

inline OutputLatticePacked output_lattice_pack_residues(
    const double *a,
    const double *b,
    std::size_t m,
    std::size_t k,
    std::size_t n,
    bool use_sparse_low_byte = false) {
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
    const std::size_t need = nmod * m * n;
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
    std::uint8_t *acc, const std::uint8_t *rhs, std::size_t n, std::uint16_t modulus) noexcept {
    rgsafemath_output_lattice_mod_add_inplace(acc, rhs, n, modulus);
}

inline std::vector<double> output_lattice_finalize_from_residues(
    const std::uint16_t *moduli,
    std::size_t nmod,
    const std::uint8_t *packed,
    std::size_t m,
    std::size_t n,
    std::int32_t lattice_exp) {
    std::vector<double> out(m * n);
    detail::require_ok(
        rgsafemath_output_lattice_finalize_from_residues(
            moduli, nmod, packed, m, n, lattice_exp, out.empty() ? nullptr : out.data()),
        "rgsafemath::output_lattice_finalize_from_residues failed");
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
    detail::require_ok(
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

inline std::vector<double> exact_gemm(
    const double *a,
    const double *b,
    std::size_t m,
    std::size_t k,
    std::size_t n,
    ExactGemmBackend backend = ExactGemmBackend::Auto) {
    std::vector<double> out(m * n);
    detail::require_ok(
        rgsafemath_exact_gemm(
            a, b, m, k, n, static_cast<std::uint32_t>(backend), out.empty() ? nullptr : out.data()),
        "rgsafemath::exact_gemm failed");
    return out;
}

/// Overflow-free Euclidean 2-norm (Blue 1978 / Kahan).
inline double blue_norm2(const double *x, std::size_t n) noexcept {
    return rgsafemath_blue_norm2(x, n);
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
    detail::require_ok(
        rgsafemath_ruiz_equilibrate(a, m, n, max_iters, tol, out_dr, out_dc),
        "rgsafemath::ruiz_equilibrate failed");
}

/// Two-pass DGKS reorthogonalized MGS on a column-major `m x k` matrix. Returns the rank.
inline std::size_t mgs2_reorthogonalize(double *q, std::size_t m, std::size_t k) noexcept {
    return rgsafemath_mgs2_reorthogonalize(q, m, k);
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
#endif

} // namespace rgsafemath

#endif // RGSAFEMATH_HPP
