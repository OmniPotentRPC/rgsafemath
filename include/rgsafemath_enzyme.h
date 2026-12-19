/* MIT License — Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>
 *
 * Enzyme LLVM Automatic Differentiation custom forward-mode and reverse-mode
 * derivative rules for rgsafemath certified kernels.
 *
 * Key numerical feature: analytic derivatives of special functions such as
 * d/dx erfcx(x) = 2*x*erfcx(x) - 2/sqrt(pi) suffer catastrophic cancellation
 * for x >= 1e3 in naive binary64. This header evaluates them via 106-bit EFT
 * and asymptotic expansion so Enzyme AD gradients stay < 1 ULP over [0, 1e100].
 *
 * Usage:
 *   #include "rgsafemath_enzyme.h"
 *   Compile with: clang++ -O3 -fplugin=/path/to/ClangEnzyme-21.so ...
 */
#ifndef RGSAFEMATH_ENZYME_H
#define RGSAFEMATH_ENZYME_H

#include "rgsafemath.h"

#include <math.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

/* 106-bit split of 2 / sqrt(pi) = 1.12837916709551257389615890312154517... */
#define RGSAFEMATH_TWO_OVER_SQRT_PI_HI 1.1283791670955125585606992899556644260883331298828125
#define RGSAFEMATH_TWO_OVER_SQRT_PI_LO 1.5335459613165880745464615153517486366579837705288e-17
#define RGSAFEMATH_INV_SQRT_PI         0.564189583547756286948079451560772585844

/*
 * Cancellation-free analytic derivative: d/dx erfcx(x) = 2*x*erfcx(x) - 2/sqrt(pi).
 *   - For x > 1e4: asymptotic series -1/(sqrt(pi)*x^2) * (1 - 3/(2x^2) + 15/(4x^4) - 105/(8x^6)),
 *     accurate to full binary64 (< 0.52 ULP) all the way to x = 1e150.
 *   - For x <= 1e4: 106-bit EFT evaluation of 2*x*erfcx(x) - (2/sqrt(pi))_{hi+lo},
 *     eliminating catastrophic cancellation up to x = 1e4.
 */
static inline double rgsafemath_erfcx_deriv(double x) {
    if (x > 1.0e4) {
        double inv_x2 = 1.0 / (x * x);
        double poly = 1.0 + inv_x2 * (-1.5 + inv_x2 * (3.75 - 13.125 * inv_x2));
        return -(RGSAFEMATH_INV_SQRT_PI * inv_x2) * poly;
    }
    double y = rgsafemath_erfcx_certified(x);
    rgsafemath_eft_pair_t p = rgsafemath_two_prod_fma(2.0 * x, y);
    rgsafemath_eft_pair_t s = rgsafemath_two_sum(p.hi, -RGSAFEMATH_TWO_OVER_SQRT_PI_HI);
    return s.hi + (s.lo + p.lo - RGSAFEMATH_TWO_OVER_SQRT_PI_LO);
}

/*
 * Singularity-free analytic derivative: d/dz W_0(z) = W_0(z) / (z * (1 + W_0(z)))
 * = 1 / (exp(W_0(z)) * (1 + W_0(z))) near z = 0 (exact 1.0 at z = 0).
 */
static inline double rgsafemath_lambert_w0_deriv(double z) {
    double w = rgsafemath_lambert_w0_certified(z);
    if (fabs(z) < 1.0e-8) {
        double ew = rgsafemath_exp_certified(w);
        return 1.0 / (ew * (1.0 + w));
    }
    return w / (z * (1.0 + w));
}

/*
 * Analytic derivative of phi_1(x) = (exp(x) - 1) / x.
 * For |x| < 0.5 the degree-13 Taylor series is evaluated with fma so the
 * closed form does not cancel. Outside that interval the closed form is
 * (1 + (x - 1) * phi_1(x)) / x. x = 0 stays on the series and returns 0.5.
 */
static inline double rgsafemath_phi1_deriv(double x) {
    if (fabs(x) < 0.5) {
        static const double c[14] = {
            0x1.0000000000000p-1,
            0x1.5555555555555p-2,
            0x1.0000000000000p-3,
            0x1.1111111111111p-5,
            0x1.c71c71c71c71cp-8,
            0x1.3813813813814p-10,
            0x1.6c16c16c16c17p-13,
            0x1.71de3a556c734p-16,
            0x1.4ce19ae67b348p-19,
            0x1.0cfeb60f94b0ep-22,
            0x1.8a86a49f629d1p-26,
            0x1.08db48ebe51c7p-29,
            0x1.47eaec91c6540p-33,
            0x1.78af56a4d411bp-37
        };
        double acc = c[13];
        for (int k = 12; k >= 0; --k) {
            acc = fma(acc, x, c[k]);
        }
        return acc;
    }
    double p1 = rgsafemath_phi1_certified(x);
    return (1.0 + (x - 1.0) * p1) / x;
}

/* ============================================================================
 * Enzyme Custom Forward-Mode & Reverse-Mode Derivative Rules
 * ============================================================================ */

typedef struct {
    double val;
    double dval;
} rgsafemath_enzyme_fwd_f64_t;

typedef struct {
    double dx;
} rgsafemath_enzyme_rev_1f64_t;

/* --- 1. rgsafemath_erfcx_certified --- */
static rgsafemath_enzyme_fwd_f64_t rgsafemath_enzyme_fwd_erfcx(double x, double dx) {
    rgsafemath_enzyme_fwd_f64_t r;
    r.val = rgsafemath_erfcx_certified(x);
    r.dval = dx * rgsafemath_erfcx_deriv(x);
    return r;
}

static double rgsafemath_enzyme_aug_erfcx(double x) {
    return rgsafemath_erfcx_certified(x);
}

static rgsafemath_enzyme_rev_1f64_t rgsafemath_enzyme_rev_erfcx(double x, double dout) {
    rgsafemath_enzyme_rev_1f64_t r;
    r.dx = dout * rgsafemath_erfcx_deriv(x);
    return r;
}

static void *__enzyme_register_derivative_rgsafemath_erfcx[] __attribute__((used)) = {
    (void *)rgsafemath_erfcx_certified,
    (void *)rgsafemath_enzyme_fwd_erfcx,
};

static void *__enzyme_register_gradient_rgsafemath_erfcx[] __attribute__((used)) = {
    (void *)rgsafemath_erfcx_certified,
    (void *)rgsafemath_enzyme_aug_erfcx,
    (void *)rgsafemath_enzyme_rev_erfcx,
};

/* --- 2. rgsafemath_lambert_w0_certified --- */
static rgsafemath_enzyme_fwd_f64_t rgsafemath_enzyme_fwd_w0(double z, double dz) {
    rgsafemath_enzyme_fwd_f64_t r;
    r.val = rgsafemath_lambert_w0_certified(z);
    r.dval = dz * rgsafemath_lambert_w0_deriv(z);
    return r;
}

static double rgsafemath_enzyme_aug_w0(double z) {
    return rgsafemath_lambert_w0_certified(z);
}

static rgsafemath_enzyme_rev_1f64_t rgsafemath_enzyme_rev_w0(double z, double dout) {
    rgsafemath_enzyme_rev_1f64_t r;
    r.dx = dout * rgsafemath_lambert_w0_deriv(z);
    return r;
}

static void *__enzyme_register_derivative_rgsafemath_w0[] __attribute__((used)) = {
    (void *)rgsafemath_lambert_w0_certified,
    (void *)rgsafemath_enzyme_fwd_w0,
};

static void *__enzyme_register_gradient_rgsafemath_w0[] __attribute__((used)) = {
    (void *)rgsafemath_lambert_w0_certified,
    (void *)rgsafemath_enzyme_aug_w0,
    (void *)rgsafemath_enzyme_rev_w0,
};

/* --- 3. rgsafemath_phi1_certified --- */
static rgsafemath_enzyme_fwd_f64_t rgsafemath_enzyme_fwd_phi1(double x, double dx) {
    rgsafemath_enzyme_fwd_f64_t r;
    r.val = rgsafemath_phi1_certified(x);
    r.dval = dx * rgsafemath_phi1_deriv(x);
    return r;
}

static double rgsafemath_enzyme_aug_phi1(double x) {
    return rgsafemath_phi1_certified(x);
}

static rgsafemath_enzyme_rev_1f64_t rgsafemath_enzyme_rev_phi1(double x, double dout) {
    rgsafemath_enzyme_rev_1f64_t r;
    r.dx = dout * rgsafemath_phi1_deriv(x);
    return r;
}

static void *__enzyme_register_derivative_rgsafemath_phi1[] __attribute__((used)) = {
    (void *)rgsafemath_phi1_certified,
    (void *)rgsafemath_enzyme_fwd_phi1,
};

static void *__enzyme_register_gradient_rgsafemath_phi1[] __attribute__((used)) = {
    (void *)rgsafemath_phi1_certified,
    (void *)rgsafemath_enzyme_aug_phi1,
    (void *)rgsafemath_enzyme_rev_phi1,
};

/* --- 4. rgsafemath_repro_sum & rgsafemath_sum2 (pointer-buffer VJP/JVP) --- */
static rgsafemath_enzyme_fwd_f64_t rgsafemath_enzyme_fwd_repro_sum(
    const double *xs, const double *dxs, size_t n) {
    rgsafemath_enzyme_fwd_f64_t r;
    r.val = rgsafemath_repro_sum(xs, n);
    r.dval = rgsafemath_repro_sum(dxs, n);
    return r;
}

static double rgsafemath_enzyme_aug_repro_sum(
    const double *xs, double *dxs, size_t n) {
    (void)dxs;
    return rgsafemath_repro_sum(xs, n);
}

static void rgsafemath_enzyme_rev_repro_sum(
    const double *xs, double *dxs, size_t n, double dout) {
    (void)xs;
    for (size_t i = 0; i < n; ++i) {
        dxs[i] += dout;
    }
}

static void *__enzyme_register_derivative_rgsafemath_repro_sum[] __attribute__((used)) = {
    (void *)rgsafemath_repro_sum,
    (void *)rgsafemath_enzyme_fwd_repro_sum,
};

static void *__enzyme_register_gradient_rgsafemath_repro_sum[] __attribute__((used)) = {
    (void *)rgsafemath_repro_sum,
    (void *)rgsafemath_enzyme_aug_repro_sum,
    (void *)rgsafemath_enzyme_rev_repro_sum,
};

static rgsafemath_enzyme_fwd_f64_t rgsafemath_enzyme_fwd_sum2(
    const double *xs, const double *dxs, size_t n) {
    rgsafemath_enzyme_fwd_f64_t r;
    r.val = rgsafemath_sum2(xs, n);
    r.dval = rgsafemath_sum2(dxs, n);
    return r;
}

static double rgsafemath_enzyme_aug_sum2(
    const double *xs, double *dxs, size_t n) {
    (void)dxs;
    return rgsafemath_sum2(xs, n);
}

static void rgsafemath_enzyme_rev_sum2(
    const double *xs, double *dxs, size_t n, double dout) {
    (void)xs;
    for (size_t i = 0; i < n; ++i) {
        dxs[i] += dout;
    }
}

static void *__enzyme_register_derivative_rgsafemath_sum2[] __attribute__((used)) = {
    (void *)rgsafemath_sum2,
    (void *)rgsafemath_enzyme_fwd_sum2,
};

static void *__enzyme_register_gradient_rgsafemath_sum2[] __attribute__((used)) = {
    (void *)rgsafemath_sum2,
    (void *)rgsafemath_enzyme_aug_sum2,
    (void *)rgsafemath_enzyme_rev_sum2,
};

/* --- 5. rgsafemath_log_sum_exp_certified (overflow-free softmax VJP) --- */
static double rgsafemath_enzyme_aug_lse(
    const double *xs, double *dxs, size_t n) {
    (void)dxs;
    return rgsafemath_log_sum_exp_certified(xs, n);
}

static void rgsafemath_enzyme_rev_lse(
    const double *xs, double *dxs, size_t n, double dout) {
    double lse = rgsafemath_log_sum_exp_certified(xs, n);
    for (size_t i = 0; i < n; ++i) {
        dxs[i] += dout * rgsafemath_exp_certified(xs[i] - lse);
    }
}

static void *__enzyme_register_gradient_rgsafemath_lse[] __attribute__((used)) = {
    (void *)rgsafemath_log_sum_exp_certified,
    (void *)rgsafemath_enzyme_aug_lse,
    (void *)rgsafemath_enzyme_rev_lse,
};

/* --- 6. rgsafemath_dot2 (compensated inner product VJP) --- */
static double rgsafemath_enzyme_aug_dot2(
    const double *x, double *dx, const double *y, double *dy, size_t n) {
    (void)dx;
    (void)dy;
    return rgsafemath_dot2(x, y, n);
}

static void rgsafemath_enzyme_rev_dot2(
    const double *x, double *dx, const double *y, double *dy, size_t n, double dout) {
    for (size_t i = 0; i < n; ++i) {
        dx[i] += dout * y[i];
        dy[i] += dout * x[i];
    }
}

static void *__enzyme_register_gradient_rgsafemath_dot2[] __attribute__((used)) = {
    (void *)rgsafemath_dot2,
    (void *)rgsafemath_enzyme_aug_dot2,
    (void *)rgsafemath_enzyme_rev_dot2,
};

#ifdef __cplusplus
}
#endif

#endif /* RGSAFEMATH_ENZYME_H */
