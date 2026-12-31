/* MIT License -- Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>
 *
 * Enzyme LLVM Automatic Differentiation custom forward-mode and reverse-mode
 * derivative rules for rgsafemath certified kernels.
 *
 * Products that feed a sum use fma(), so the bits of a rule do not depend on whether
 * the compiler contracts them.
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
 * Derivative of phi_1(x) = (exp(x) - 1) / x.
 * Between -0.5 and 0.5 both closed forms cancel, so a Taylor polynomial of degree 13 gives it.
 * Below, it is (exp(x) - phi_1(x)) / x, where exp(x) soon is small beside phi_1(x).
 * Above, it is (1 + (x - 1) phi_1(x)) / x, where all terms soon are positive.
 */
static inline double rgsafemath_phi1_deriv(double x) {
    if (fabs(x) < 0.5) {
        /* (k + 1) / (k + 2)! */
        static const double c[14] = {
            1.0 / 2.0,
            1.0 / 3.0,
            1.0 / 8.0,
            1.0 / 30.0,
            1.0 / 144.0,
            1.0 / 840.0,
            1.0 / 5760.0,
            1.0 / 45360.0,
            1.0 / 403200.0,
            1.0 / 3991680.0,
            1.0 / 43545600.0,
            1.0 / 518918400.0,
            1.0 / 6706022400.0,
            1.0 / 93405312000.0
        };
        double acc = c[13];
        for (int k = 12; k >= 0; --k) {
            acc = fma(acc, x, c[k]);
        }
        return acc;
    }
    double p1 = rgsafemath_phi1_certified(x);
    if (x < 0.0) {
        return (rgsafemath_exp_certified(x) - p1) / x;
    }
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

/*
 * Rules of functions with vectors.
 * Enzyme gives a rule two copies of each argument that is not a double. For an active vector the
 * second copy is its shadow. For the length, and in reverse mode for a constant vector, it is the
 * argument itself. A rule therefore takes the length twice, and a reverse rule does not write to
 * a shadow that is the vector. In forward mode Enzyme has no call for a constant vector beside an
 * active one: pass a shadow of zeros.
 */

/* --- 4. rgsafemath_repro_sum and rgsafemath_sum2 --- */
static rgsafemath_enzyme_fwd_f64_t rgsafemath_enzyme_fwd_repro_sum(
    const double *xs, const double *dxs, size_t n, size_t n_copy) {
    (void)n_copy;
    rgsafemath_enzyme_fwd_f64_t r;
    r.val = rgsafemath_repro_sum(xs, n);
    r.dval = rgsafemath_repro_sum(dxs, n);
    return r;
}

static double rgsafemath_enzyme_aug_repro_sum(
    const double *xs, double *dxs, size_t n, size_t n_copy) {
    (void)dxs;
    (void)n_copy;
    return rgsafemath_repro_sum(xs, n);
}

static rgsafemath_enzyme_fwd_f64_t rgsafemath_enzyme_fwd_sum2(
    const double *xs, const double *dxs, size_t n, size_t n_copy) {
    (void)n_copy;
    rgsafemath_enzyme_fwd_f64_t r;
    r.val = rgsafemath_sum2(xs, n);
    r.dval = rgsafemath_sum2(dxs, n);
    return r;
}

static double rgsafemath_enzyme_aug_sum2(
    const double *xs, double *dxs, size_t n, size_t n_copy) {
    (void)dxs;
    (void)n_copy;
    return rgsafemath_sum2(xs, n);
}

/* Both sums have the same reverse rule. */
static void rgsafemath_enzyme_rev_sum(
    const double *xs, double *dxs, size_t n, size_t n_copy, double dout) {
    (void)xs;
    (void)n_copy;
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
    RGSAFEMATH_ENZYME_FN(rgsafemath_enzyme_rev_sum),
};

static void *__enzyme_register_derivative_rgsafemath_sum2[] __attribute__((used)) = {
    RGSAFEMATH_ENZYME_FN(rgsafemath_sum2),
    RGSAFEMATH_ENZYME_FN(rgsafemath_enzyme_fwd_sum2),
};

static void *__enzyme_register_gradient_rgsafemath_sum2[] __attribute__((used)) = {
    RGSAFEMATH_ENZYME_FN(rgsafemath_sum2),
    RGSAFEMATH_ENZYME_FN(rgsafemath_enzyme_aug_sum2),
    RGSAFEMATH_ENZYME_FN(rgsafemath_enzyme_rev_sum),
};

/* --- 5. rgsafemath_log_sum_exp_certified ---
 * The derivative in xs[i] is exp(xs[i] - top) / total, where top is the largest element and total
 * the sum of these powers. exp(xs[i] - log_sum_exp(xs)) would have a relative error that grows
 * with the size of the elements, because the rounding error of the logarithm is in the exponent. */
static inline double rgsafemath_enzyme_lse_top(const double *xs, size_t n) {
    double top = -HUGE_VAL;
    for (size_t i = 0; i < n; ++i) {
        if (xs[i] > top) top = xs[i];
    }
    return top;
}

/* Also 1 for an infinite element that is the largest one. */
static inline double rgsafemath_enzyme_lse_power(double x, double top) {
    return x == top ? 1.0 : rgsafemath_exp_certified(x - top);
}

static rgsafemath_enzyme_fwd_f64_t rgsafemath_enzyme_fwd_lse(
    const double *xs, const double *dxs, size_t n, size_t n_copy) {
    (void)n_copy;
    const double top = rgsafemath_enzyme_lse_top(xs, n);
    rgsafemath_sum2_t total = rgsafemath_sum2_init();
    rgsafemath_sum2_t change = rgsafemath_sum2_init();
    for (size_t i = 0; i < n; ++i) {
        const double power = rgsafemath_enzyme_lse_power(xs[i], top);
        rgsafemath_sum2_add(&total, power);
        rgsafemath_sum2_add_prod(&change, power, dxs[i]);
    }
    rgsafemath_enzyme_fwd_f64_t r;
    r.val = rgsafemath_log_sum_exp_certified(xs, n);
    r.dval = n == 0 ? 0.0 : rgsafemath_sum2_value(change) / rgsafemath_sum2_value(total);
    return r;
}

static double rgsafemath_enzyme_aug_lse(
    const double *xs, double *dxs, size_t n, size_t n_copy) {
    (void)dxs;
    (void)n_copy;
    return rgsafemath_log_sum_exp_certified(xs, n);
}

static void rgsafemath_enzyme_rev_lse(
    const double *xs, double *dxs, size_t n, size_t n_copy, double dout) {
    (void)n_copy;
    const double top = rgsafemath_enzyme_lse_top(xs, n);
    rgsafemath_sum2_t total = rgsafemath_sum2_init();
    for (size_t i = 0; i < n; ++i) {
        rgsafemath_sum2_add(&total, rgsafemath_enzyme_lse_power(xs[i], top));
    }
    const double sum = rgsafemath_sum2_value(total);
    for (size_t i = 0; i < n; ++i) {
        dxs[i] = fma(dout, rgsafemath_enzyme_lse_power(xs[i], top) / sum, dxs[i]);
    }
}

static void *__enzyme_register_derivative_rgsafemath_lse[] __attribute__((used)) = {
    RGSAFEMATH_ENZYME_FN(rgsafemath_log_sum_exp_certified),
    RGSAFEMATH_ENZYME_FN(rgsafemath_enzyme_fwd_lse),
};

static void *__enzyme_register_gradient_rgsafemath_lse[] __attribute__((used)) = {
    RGSAFEMATH_ENZYME_FN(rgsafemath_log_sum_exp_certified),
    RGSAFEMATH_ENZYME_FN(rgsafemath_enzyme_aug_lse),
    RGSAFEMATH_ENZYME_FN(rgsafemath_enzyme_rev_lse),
};

/* --- 6. rgsafemath_dot2 --- */
static rgsafemath_enzyme_fwd_f64_t rgsafemath_enzyme_fwd_dot2(
    const double *x, const double *dx, const double *y, const double *dy, size_t n, size_t n_copy) {
    (void)n_copy;
    rgsafemath_enzyme_fwd_f64_t r;
    r.val = rgsafemath_dot2(x, y, n);
    r.dval = rgsafemath_dot2(dx, y, n) + rgsafemath_dot2(x, dy, n);
    return r;
}

static double rgsafemath_enzyme_aug_dot2(
    const double *x, double *dx, const double *y, double *dy, size_t n, size_t n_copy) {
    (void)dx;
    (void)dy;
    (void)n_copy;
    return rgsafemath_dot2(x, y, n);
}

static void rgsafemath_enzyme_rev_dot2(
    const double *x, double *dx, const double *y, double *dy, size_t n, size_t n_copy, double dout) {
    (void)n_copy;
    if (dx != x) {
        for (size_t i = 0; i < n; ++i) dx[i] = fma(dout, y[i], dx[i]);
    }
    if (dy != y) {
        for (size_t i = 0; i < n; ++i) dy[i] = fma(dout, x[i], dy[i]);
    }
}

static void *__enzyme_register_derivative_rgsafemath_dot2[] __attribute__((used)) = {
    RGSAFEMATH_ENZYME_FN(rgsafemath_dot2),
    RGSAFEMATH_ENZYME_FN(rgsafemath_enzyme_fwd_dot2),
};

static void *__enzyme_register_gradient_rgsafemath_dot2[] __attribute__((used)) = {
    RGSAFEMATH_ENZYME_FN(rgsafemath_dot2),
    RGSAFEMATH_ENZYME_FN(rgsafemath_enzyme_aug_dot2),
    RGSAFEMATH_ENZYME_FN(rgsafemath_enzyme_rev_dot2),
};

#ifdef __cplusplus
}
#endif

#endif /* RGSAFEMATH_ENZYME_H */
