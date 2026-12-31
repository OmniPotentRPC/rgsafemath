/* MIT License -- Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>
 *
 * Derivatives that Enzyme takes from the rules of `include/rgsafemath_enzyme.h`,
 * in forward mode (__enzyme_fwddiff) and in reverse mode (__enzyme_autodiff).
 * The references are closed forms in `long double`.
 *
 * Build and run from the root of the repository, with the Clang of the plugin:
 *   cargo build --release -p rgsafemath-capi
 *   clang++-21 -std=c++20 -O2 -fplugin=ClangEnzyme-21.so -Iinclude \
 *     integrations/enzyme/test_enzyme_ad.cpp target/release/librgsafemath.a \
 *     -lpthread -ldl -lm -o test_enzyme_ad
 *   ./test_enzyme_ad
 */
#include "rgsafemath.h"
#include "rgsafemath_enzyme.h"

#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstring>

extern int enzyme_dup;
extern int enzyme_const;
extern int enzyme_out;

extern double __enzyme_autodiff(void *, ...);
extern double __enzyme_fwddiff(void *, ...);

namespace {

constexpr std::size_t N = 4;
int failures = 0;

/// `ulps` bounds the relative error in units of 2^-53.
void check(const char *name, double got, long double want, double ulps) {
    const long double error = std::fabs((got - want) / want) * 0x1p53L;
    const bool ok = error <= ulps;
    std::printf("%-28s %24.17g  error %.3Lg  %s\n", name, got, error, ok ? "ok" : "WRONG");
    failures += !ok;
}

void check_unchanged(const char *name, const double *got, const double *want) {
    const bool ok = std::memcmp(got, want, N * sizeof(double)) == 0;
    std::printf("%-28s %s\n", name, ok ? "unchanged" : "OVERWRITTEN");
    failures += !ok;
}

__attribute__((noinline)) double objective(
    double alpha, double beta, const double *v, const double *w, std::size_t n) {
    return rgsafemath_erfcx_certified(alpha) + rgsafemath_lambert_w0_certified(beta) +
           rgsafemath_phi1_certified(beta - 0.5) + rgsafemath_log_sum_exp_certified(v, n) +
           0.1 * rgsafemath_repro_sum(v, n) + 0.5 * rgsafemath_sum2(w, n) + 0.25 * rgsafemath_dot2(v, w, n);
}

__attribute__((noinline)) double erfcx(double x) { return rgsafemath_erfcx_certified(x); }
__attribute__((noinline)) double phi1(double x) { return rgsafemath_phi1_certified(x); }
__attribute__((noinline)) double lse(const double *v, std::size_t n) {
    return rgsafemath_log_sum_exp_certified(v, n);
}
__attribute__((noinline)) double dot(const double *x, const double *y, std::size_t n) {
    return rgsafemath_dot2(x, y, n);
}

long double softmax(const double *v, std::size_t i) {
    long double total = 0.0L;
    for (std::size_t j = 0; j < N; ++j) total += std::exp(static_cast<long double>(v[j]) - v[i]);
    return 1.0L / total;
}

} // namespace

int main() {
    const double alpha = 1.75;
    const double beta = 0.5;
    double v[N] = {1000.0, 1001.0, 1002.0, 999.5};
    double w[N] = {1.5, -2.0, 0.75, 4.0};
    const long double d_alpha = rgsafemath_erfcx_deriv(alpha);
    const long double d_beta =
        static_cast<long double>(rgsafemath_lambert_w0_deriv(beta)) + rgsafemath_phi1_deriv(beta - 0.5);
    long double d_v[N];
    long double d_w[N];
    for (std::size_t i = 0; i < N; ++i) {
        d_v[i] = softmax(v, i) + 0.1L + 0.25L * w[i];
        d_w[i] = 0.5L + 0.25L * v[i];
    }

    struct Pair {
        double alpha;
        double beta;
    };
    double dv[N] = {};
    double dw[N] = {};
    const auto reverse = reinterpret_cast<Pair (*)(void *, ...)>(__enzyme_autodiff);
    const Pair d = reverse(
        (void *)objective, enzyme_out, alpha, enzyme_out, beta, enzyme_dup, v, dv, enzyme_dup, w, dw, enzyme_const, N);
    check("reverse, alpha", d.alpha, d_alpha, 1.0);
    check("reverse, beta", d.beta, d_beta, 2.0);
    for (std::size_t i = 0; i < N; ++i) check("reverse, v", dv[i], d_v[i], 8.0);
    for (std::size_t i = 0; i < N; ++i) check("reverse, w", dw[i], d_w[i], 4.0);

    const double along_v[N] = {1.0, -0.5, 0.25, 2.0};
    const double along_w[N] = {0.5, 1.0, -3.0, 0.125};
    long double along = 0.75L * d_alpha - 2.0L * d_beta;
    for (std::size_t i = 0; i < N; ++i) along += along_v[i] * d_v[i] + along_w[i] * d_w[i];
    check("forward, all arguments",
          __enzyme_fwddiff((void *)objective, enzyme_dup, alpha, 0.75, enzyme_dup, beta, -2.0, enzyme_dup, v, along_v,
                           enzyme_dup, w, along_w, enzyme_const, N),
          along, 8.0);
    const double fwd_alpha =
        __enzyme_fwddiff((void *)objective, enzyme_dup, alpha, 1.0, enzyme_const, beta, enzyme_const, v, enzyme_const,
                         w, enzyme_const, N);
    check("forward, alpha", fwd_alpha, d_alpha, 1.0);
    const double fwd_beta =
        __enzyme_fwddiff((void *)objective, enzyme_const, alpha, enzyme_dup, beta, 1.0, enzyme_const, v, enzyme_const,
                         w, enzyme_const, N);
    check("forward, beta", fwd_beta, d_beta, 2.0);

    // Enzyme gives a rule the vector itself as the shadow of a constant vector.
    const double v_before[N] = {v[0], v[1], v[2], v[3]};
    const double w_before[N] = {w[0], w[1], w[2], w[3]};
    double only_v[N] = {};
    double only_w[N] = {};
    __enzyme_autodiff((void *)dot, enzyme_dup, v, only_v, enzyme_const, w, enzyme_const, N);
    __enzyme_autodiff((void *)dot, enzyme_const, v, enzyme_dup, w, only_w, enzyme_const, N);
    check_unchanged("constant w", w, w_before);
    check_unchanged("constant v", v, v_before);
    check_unchanged("dot, derivative in v", only_v, w_before);
    check_unchanged("dot, derivative in w", only_w, v_before);
    double both[N] = {};
    __enzyme_autodiff((void *)dot, enzyme_dup, w, both, enzyme_dup, w, both, enzyme_const, N);
    for (std::size_t i = 0; i < N; ++i) check("dot of w with itself", both[i], 2.0L * w[i], 0.0);

    // A large common part of the elements costs no digits.
    double far[N];
    double d_far[N] = {};
    for (std::size_t i = 0; i < N; ++i) far[i] = v[i] + 0x1p40;
    __enzyme_autodiff((void *)lse, enzyme_dup, far, d_far, enzyme_const, N);
    for (std::size_t i = 0; i < N; ++i) check("lse, elements near 2^40", d_far[i], softmax(far, i), 4.0);

    const long double x = 1.0e6L;
    const long double asymptote = -(1.0L - 1.5L / (x * x)) / (std::sqrt(std::acos(-1.0L)) * x * x);
    const double d_erfcx_enzyme_rev = __enzyme_autodiff((void *)erfcx, enzyme_out, 1.0e6);
    const double d_erfcx_enzyme_fwd = __enzyme_fwddiff((void *)erfcx, enzyme_dup, 1.0e6, 1.0);
    check("reverse, erfcx at 1e6", d_erfcx_enzyme_rev, asymptote, 2.0);
    check("forward, erfcx at 1e6", d_erfcx_enzyme_fwd, asymptote, 2.0);
    check("reverse, phi1 at -1e6", __enzyme_autodiff((void *)phi1, enzyme_out, -1.0e6), 1.0L / (x * x), 2.0);
    check("forward, phi1 at -1e6", __enzyme_fwddiff((void *)phi1, enzyme_dup, -1.0e6, 1.0), 1.0L / (x * x), 2.0);

    std::printf("%s\n", failures == 0 ? "PASSED" : "FAILED");
    std::printf(
        "{\"enzyme_ok\": %s, \"d_alpha_rev\": %.17g, \"d_alpha_fwd\": %.17g, "
        "\"d_beta_rev\": %.17g, \"d_beta_fwd\": %.17g, "
        "\"d_erfcx_enzyme_rev\": %.17g, \"d_erfcx_enzyme_fwd\": %.17g}\n",
        failures == 0 ? "true" : "false", d.alpha, fwd_alpha, d.beta, fwd_beta,
        d_erfcx_enzyme_rev, d_erfcx_enzyme_fwd);
    return failures == 0 ? 0 : 1;
}
