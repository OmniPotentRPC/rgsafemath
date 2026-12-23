/* MIT License — Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>
 *
 * Enzyme LLVM Automatic Differentiation custom forward-mode and reverse-mode
 * derivative rules for rgsafemath certified kernels.
 *
 * Products that feed a sum use fma(), so the bits of a rule do not depend on whether
 * the compiler contracts them.
 *
 * Usage:
 *   #include "rgsafemath_enzyme.h"
 *   Compile with: clang++ -O2 -fplugin=/path/to/ClangEnzyme-18.so ...
 *
 * Enzyme 0.0.320 duplicates a constant integer in a custom rule and
 * passes an unused shadow length. The dn arguments are that shadow.
 * ClangEnzyme-21.so built from that same tag against LLVM 21.1.8
 * accepts these signatures. Its six derivative keys match ClangEnzyme-18.
 */
#ifndef RGSAFEMATH_ENZYME_H
#define RGSAFEMATH_ENZYME_H

#include "rgsafemath.h"

#include <math.h>
#include <stddef.h>

/* Entry of a registration table. Enzyme reads these tables as arrays of void *, and
 * ISO C has no conversion from a function pointer to void *, so the cast is marked as
 * an extension. This keeps the header usable with -Wpedantic -Werror. */
#define RGSAFEMATH_ENZYME_FN(function) __extension__(void *)(function)

#ifdef __cplusplus
extern "C" {
#endif

/* Derivative of erfcx at x. rgsafemath.h describes its error. */
static inline double rgsafemath_erfcx_deriv(double x) {
    return rgsafemath_erfcx_deriv_certified(x);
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
    return fma(x - 1.0, p1, 1.0) / x;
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
    RGSAFEMATH_ENZYME_FN(rgsafemath_erfcx_certified),
    RGSAFEMATH_ENZYME_FN(rgsafemath_enzyme_fwd_erfcx),
};

static void *__enzyme_register_gradient_rgsafemath_erfcx[] __attribute__((used)) = {
    RGSAFEMATH_ENZYME_FN(rgsafemath_erfcx_certified),
    RGSAFEMATH_ENZYME_FN(rgsafemath_enzyme_aug_erfcx),
    RGSAFEMATH_ENZYME_FN(rgsafemath_enzyme_rev_erfcx),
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
    RGSAFEMATH_ENZYME_FN(rgsafemath_lambert_w0_certified),
    RGSAFEMATH_ENZYME_FN(rgsafemath_enzyme_fwd_w0),
};

static void *__enzyme_register_gradient_rgsafemath_w0[] __attribute__((used)) = {
    RGSAFEMATH_ENZYME_FN(rgsafemath_lambert_w0_certified),
    RGSAFEMATH_ENZYME_FN(rgsafemath_enzyme_aug_w0),
    RGSAFEMATH_ENZYME_FN(rgsafemath_enzyme_rev_w0),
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
    RGSAFEMATH_ENZYME_FN(rgsafemath_phi1_certified),
    RGSAFEMATH_ENZYME_FN(rgsafemath_enzyme_fwd_phi1),
};

static void *__enzyme_register_gradient_rgsafemath_phi1[] __attribute__((used)) = {
    RGSAFEMATH_ENZYME_FN(rgsafemath_phi1_certified),
    RGSAFEMATH_ENZYME_FN(rgsafemath_enzyme_aug_phi1),
    RGSAFEMATH_ENZYME_FN(rgsafemath_enzyme_rev_phi1),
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
    const double *xs, double *dxs, size_t n, size_t dn) {
    (void)dxs;
    (void)dn;
    return rgsafemath_repro_sum(xs, n);
}

static void rgsafemath_enzyme_rev_repro_sum(
    const double *xs, double *dxs, size_t n, size_t dn, double dout) {
    (void)xs;
    (void)dn;
    for (size_t i = 0; i < n; ++i) {
        dxs[i] += dout;
    }
}

static void *__enzyme_register_derivative_rgsafemath_repro_sum[] __attribute__((used)) = {
    RGSAFEMATH_ENZYME_FN(rgsafemath_repro_sum),
    RGSAFEMATH_ENZYME_FN(rgsafemath_enzyme_fwd_repro_sum),
};

static void *__enzyme_register_gradient_rgsafemath_repro_sum[] __attribute__((used)) = {
    RGSAFEMATH_ENZYME_FN(rgsafemath_repro_sum),
    RGSAFEMATH_ENZYME_FN(rgsafemath_enzyme_aug_repro_sum),
    RGSAFEMATH_ENZYME_FN(rgsafemath_enzyme_rev_repro_sum),
};

static rgsafemath_enzyme_fwd_f64_t rgsafemath_enzyme_fwd_sum2(
    const double *xs, const double *dxs, size_t n) {
    rgsafemath_enzyme_fwd_f64_t r;
    r.val = rgsafemath_sum2(xs, n);
    r.dval = rgsafemath_sum2(dxs, n);
    return r;
}

static double rgsafemath_enzyme_aug_sum2(
    const double *xs, double *dxs, size_t n, size_t dn) {
    (void)dxs;
    (void)dn;
    return rgsafemath_sum2(xs, n);
}

static void rgsafemath_enzyme_rev_sum2(
    const double *xs, double *dxs, size_t n, size_t dn, double dout) {
    (void)xs;
    (void)dn;
    for (size_t i = 0; i < n; ++i) {
        dxs[i] += dout;
    }
}

static void *__enzyme_register_derivative_rgsafemath_sum2[] __attribute__((used)) = {
    RGSAFEMATH_ENZYME_FN(rgsafemath_sum2),
    RGSAFEMATH_ENZYME_FN(rgsafemath_enzyme_fwd_sum2),
};

static void *__enzyme_register_gradient_rgsafemath_sum2[] __attribute__((used)) = {
    RGSAFEMATH_ENZYME_FN(rgsafemath_sum2),
    RGSAFEMATH_ENZYME_FN(rgsafemath_enzyme_aug_sum2),
    RGSAFEMATH_ENZYME_FN(rgsafemath_enzyme_rev_sum2),
};

/* --- 5. rgsafemath_log_sum_exp_certified (overflow-free softmax VJP) --- */
static double rgsafemath_enzyme_aug_lse(
    const double *xs, double *dxs, size_t n, size_t dn) {
    (void)dxs;
    (void)dn;
    return rgsafemath_log_sum_exp_certified(xs, n);
}

static void rgsafemath_enzyme_rev_lse(
    const double *xs, double *dxs, size_t n, size_t dn, double dout) {
    (void)dn;
    double lse = rgsafemath_log_sum_exp_certified(xs, n);
    for (size_t i = 0; i < n; ++i) {
        dxs[i] = fma(dout, rgsafemath_exp_certified(xs[i] - lse), dxs[i]);
    }
}

static void *__enzyme_register_gradient_rgsafemath_lse[] __attribute__((used)) = {
    RGSAFEMATH_ENZYME_FN(rgsafemath_log_sum_exp_certified),
    RGSAFEMATH_ENZYME_FN(rgsafemath_enzyme_aug_lse),
    RGSAFEMATH_ENZYME_FN(rgsafemath_enzyme_rev_lse),
};

/* --- 6. rgsafemath_dot2 (compensated inner product VJP) --- */
static double rgsafemath_enzyme_aug_dot2(
    const double *x, double *dx, const double *y, double *dy, size_t n,
    size_t dn) {
    (void)dx;
    (void)dy;
    (void)dn;
    return rgsafemath_dot2(x, y, n);
}

static void rgsafemath_enzyme_rev_dot2(
    const double *x, double *dx, const double *y, double *dy, size_t n,
    size_t dn, double dout) {
    (void)dn;
    for (size_t i = 0; i < n; ++i) {
        dx[i] = fma(dout, y[i], dx[i]);
        dy[i] = fma(dout, x[i], dy[i]);
    }
}

static void *__enzyme_register_gradient_rgsafemath_dot2[] __attribute__((used)) = {
    RGSAFEMATH_ENZYME_FN(rgsafemath_dot2),
    RGSAFEMATH_ENZYME_FN(rgsafemath_enzyme_aug_dot2),
    RGSAFEMATH_ENZYME_FN(rgsafemath_enzyme_rev_dot2),
};

#ifdef __cplusplus
}
#endif

#endif /* RGSAFEMATH_ENZYME_H */
