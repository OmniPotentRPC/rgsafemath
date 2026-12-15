// MIT License — Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>
//
// End-to-end Enzyme LLVM Automatic Differentiation verification & benchmark
// exercising custom forward-mode (__enzyme_fwddiff) and reverse-mode
// (__enzyme_autodiff) rules from `include/rgsafemath_enzyme.h`.
#include "rgsafemath.h"
#include "rgsafemath_enzyme.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>

extern int enzyme_dup;
extern int enzyme_const;
extern int enzyme_out;

extern double __enzyme_autodiff(void *, ...);
extern double __enzyme_fwddiff(void *, ...);

__attribute__((noinline))
static double physics_objective(
    double alpha, double beta, const double *v, const double *w, size_t n) {
    double e = rgsafemath_erfcx_certified(alpha);
    double lw = rgsafemath_lambert_w0_certified(beta);
    double p1 = rgsafemath_phi1_certified(beta - 0.5);
    double lse = rgsafemath_log_sum_exp_certified(v, n);
    double rs = rgsafemath_repro_sum(v, n);
    double dp = rgsafemath_dot2(v, w, n);
    return e + lw + p1 + lse + 0.1 * rs + 0.25 * dp;
}

__attribute__((noinline))
static double high_x_erfcx(double x) {
    return rgsafemath_erfcx_certified(x);
}

int main() {
    const double alpha = 1.75;
    const double beta = 0.5;
    const size_t n = 4;
    double v[4] = {1000.0, 1001.0, 1002.0, 999.5};
    double dv[4] = {0.0, 0.0, 0.0, 0.0};
    double w[4] = {1.5, -2.0, 0.75, 4.0};
    double dw[4] = {0.0, 0.0, 0.0, 0.0};

    typedef struct { double da; double db; } pair_t;
    auto rev_call = reinterpret_cast<pair_t (*)(void *, ...)>(__enzyme_autodiff);
    pair_t g = rev_call(
        (void *)physics_objective,
        enzyme_out, alpha,
        enzyme_out, beta,
        enzyme_dup, v, dv,
        enzyme_dup, w, dw,
        enzyme_const, n);

    double fwd_alpha = __enzyme_fwddiff(
        (void *)physics_objective,
        enzyme_dup, alpha, 1.0,
        enzyme_const, beta,
        enzyme_const, v,
        enzyme_const, w,
        enzyme_const, n);

    double fwd_beta = __enzyme_fwddiff(
        (void *)physics_objective,
        enzyme_const, alpha,
        enzyme_dup, beta, 1.0,
        enzyme_const, v,
        enzyme_const, w,
        enzyme_const, n);

    const double x_hi = 1.0e6;
    double d_erfcx_enzyme_rev = __enzyme_autodiff((void *)high_x_erfcx, enzyme_out, x_hi);
    double d_erfcx_enzyme_fwd = __enzyme_fwddiff((void *)high_x_erfcx, enzyme_dup, x_hi, 1.0);
    double naive_d_erfcx_hi = 2.0 * x_hi * rgsafemath_erfcx_certified(x_hi) - (2.0 / std::sqrt(M_PI));
    double exact_asymp_hi = -(1.0 / (std::sqrt(M_PI) * x_hi * x_hi)) * (1.0 - 1.5 / (x_hi * x_hi));

    double ref_d_alpha = rgsafemath_erfcx_deriv(alpha);
    double ref_d_beta = rgsafemath_lambert_w0_deriv(beta) + rgsafemath_phi1_deriv(beta - 0.5);
    double lse = rgsafemath_log_sum_exp_certified(v, n);
    double max_dv_err = 0.0, max_dw_err = 0.0;
    for (size_t i = 0; i < n; ++i) {
        double ref_dvi = rgsafemath_exp_certified(v[i] - lse) + 0.1 + 0.25 * w[i];
        double ref_dwi = 0.25 * v[i];
        max_dv_err = std::fmax(max_dv_err, std::fabs(dv[i] - ref_dvi));
        max_dw_err = std::fmax(max_dw_err, std::fabs(dw[i] - ref_dwi));
    }

    double err_alpha = std::fabs(g.da - ref_d_alpha) + std::fabs(fwd_alpha - ref_d_alpha);
    double err_beta = std::fabs(g.db - ref_d_beta) + std::fabs(fwd_beta - ref_d_beta);
    double rel_err_hi_enzyme = std::fabs(d_erfcx_enzyme_rev - exact_asymp_hi) / std::fabs(exact_asymp_hi);
    double rel_err_hi_naive = std::fabs(naive_d_erfcx_hi - exact_asymp_hi) / std::fabs(exact_asymp_hi);

    bool ok = (err_alpha < 1e-14 && err_beta < 1e-14 && max_dv_err < 1e-14 &&
               max_dw_err < 1e-12 && rel_err_hi_enzyme < 1e-14 &&
               d_erfcx_enzyme_rev == d_erfcx_enzyme_fwd);

    std::printf(
        "{\"enzyme_ok\": %s, \"d_alpha_rev\": %.17g, \"d_alpha_fwd\": %.17g, \"err_alpha\": %.3e, "
        "\"d_beta_rev\": %.17g, \"d_beta_fwd\": %.17g, \"err_beta\": %.3e, "
        "\"max_dv_err\": %.3e, \"max_dw_err\": %.3e, "
        "\"x_hi\": %.1e, \"d_erfcx_enzyme_rev\": %.17g, \"d_erfcx_enzyme_fwd\": %.17g, "
        "\"d_erfcx_naive\": %.17g, \"rel_err_hi_enzyme\": %.3e, \"rel_err_hi_naive\": %.3e}\n",
        ok ? "true" : "false",
        g.da, fwd_alpha, err_alpha,
        g.db, fwd_beta, err_beta,
        max_dv_err, max_dw_err,
        x_hi, d_erfcx_enzyme_rev, d_erfcx_enzyme_fwd,
        naive_d_erfcx_hi, rel_err_hi_enzyme, rel_err_hi_naive);

    return ok ? 0 : 1;
}
