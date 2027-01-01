/* MIT License -- Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org> */
#include "rgsafemath.h"
#include "rgsafemath_enzyme.h"

#include <fenv.h>
#include <float.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CHECK(cond)                                                              \
    do {                                                                         \
        if (!(cond)) {                                                           \
            fprintf(stderr, "CHECK failed at %s:%d: %s\n", __FILE__, __LINE__,   \
                    #cond);                                                      \
            return EXIT_FAILURE;                                                 \
        }                                                                        \
    } while (0)

static int same128(rgsafemath_binary128_t v, uint64_t lo, uint64_t hi) {
    return v.lo == lo && v.hi == hi;
}

static int check_binary128_short_sqrt(void) {
    rgsafemath_binary128_t in[4] = {
        {3, 0},
        {1, 0x10000ULL},
        {1, 0},
        {0, 0x4001000000000000ULL},
    };
    const uint64_t near_lo[4] = {
        0xa73b25742d7078b8ULL, 0x80000000ULL, 0, 0,
    };
    const uint64_t near_hi[4] = {
        0x1fc8bb67ae8584caULL, 0x1ff0000000000000ULL, 0x1fc8000000000000ULL, 0x4000000000000000ULL,
    };
    const uint64_t tz_lo[4] = {
        0xa73b25742d7078b8ULL, 0x7fffffffULL, 0, 0,
    };
    const uint64_t tz_hi[4] = {
        0x1fc8bb67ae8584caULL, 0x1ff0000000000000ULL, 0x1fc8000000000000ULL, 0x4000000000000000ULL,
    };
    for (int i = 0; i < 4; ++i) {
        rgsafemath_binary128_t got;
        CHECK(rgsafemath_binary128_sqrt(&in[i], &got) == RGSAFEMATH_OK);
        CHECK(same128(got, near_lo[i], near_hi[i]));
    }
    rgsafemath_binary128_t out[4];
    CHECK(rgsafemath_binary128_sqrt_slice(in, out, 4, NULL) == RGSAFEMATH_OK);
    for (int i = 0; i < 4; ++i) {
        CHECK(same128(out[i], near_lo[i], near_hi[i]));
    }
    rgsafemath_binary128_opts_t opts = {0};
    opts.threads = 4;
    opts.tier = 1;
    CHECK(rgsafemath_binary128_sqrt_slice(in, out, 4, &opts) == RGSAFEMATH_OK);
    for (int i = 0; i < 4; ++i) {
        CHECK(same128(out[i], near_lo[i], near_hi[i]));
    }
    opts.arith = 2;
    CHECK(rgsafemath_binary128_sqrt_slice(in, out, 4, &opts) == RGSAFEMATH_OK);
    for (int i = 0; i < 4; ++i) {
        CHECK(same128(out[i], tz_lo[i], tz_hi[i]));
    }
    return EXIT_SUCCESS;
}

/* Exact functions round to the nearest number in every rounding mode of the caller. */
static int check_rounding_modes(void) {
    /* WebAssembly has only round-to-nearest; guard directed modes accordingly. */
    const int modes[] = {
        FE_TONEAREST,
#if defined(FE_UPWARD) && !defined(__wasm__) && !defined(__EMSCRIPTEN__)
        FE_UPWARD,
#endif
#if defined(FE_DOWNWARD) && !defined(__wasm__) && !defined(__EMSCRIPTEN__)
        FE_DOWNWARD,
#endif
#if defined(FE_TOWARDZERO) && !defined(__wasm__) && !defined(__EMSCRIPTEN__)
        FE_TOWARDZERO,
#endif
    };
    const size_t n_modes = sizeof(modes) / sizeof(modes[0]);
    /* One row just above the middle between 1 and the next number, and one just above 1. */
    const double a[6] = {1.0, 0x1p-53, 0x1p-80, 1.0, 0x1p-80, 0.0};
    const double b[3] = {1.0, 1.0, 1.0};
    const double c[2] = {0.0, 0.0};
    const double want[2] = {1.0 + DBL_EPSILON, 1.0};
    for (size_t i = 0; i < n_modes; ++i) {
        double sums[2], dots[2], products[2], residuals[2];
        CHECK(fesetround(modes[i]) == 0);
        for (int row = 0; row < 2; ++row) {
            sums[row] = rgsafemath_repro_sum(a + 3 * row, 3);
            dots[row] = rgsafemath_repro_dot(a + 3 * row, b, 3);
        }
        const int status = rgsafemath_exact_gemm(a, b, 2, 3, 1, 0, products)
            | rgsafemath_gemm_exact_residual(a, b, c, 2, 3, 1, residuals);
        const int mode = fegetround();
        CHECK(fesetround(FE_TONEAREST) == 0);
        CHECK(status == RGSAFEMATH_OK);
        CHECK(mode == modes[i]);
        for (int row = 0; row < 2; ++row) {
            CHECK(sums[row] == want[row]);
            CHECK(dots[row] == want[row]);
            CHECK(products[row] == want[row]);
            CHECK(residuals[row] == -want[row]);
        }
    }
    return EXIT_SUCCESS;
}

static int check_assignment(void);

int main(void) {
    CHECK(check_rounding_modes() == EXIT_SUCCESS);
    rgsafemath_version_t ver = rgsafemath_abi_version();
    CHECK(ver.major == RGSAFEMATH_VERSION_MAJOR);
    CHECK(ver.minor == RGSAFEMATH_VERSION_MINOR);
    CHECK(ver.patch == RGSAFEMATH_VERSION_PATCH);

    CHECK(rgsafemath_verify_no_fp_contraction() == 1);

    const double xs[4] = {1.0e16, 1.0, -1.0e16, 2.0};
    const double ys[4] = {1.0, 3.0, 1.0, 2.0};
    CHECK(rgsafemath_sum2(xs, 4) == 3.0);
    CHECK(rgsafemath_dot2(xs, ys, 4) == 7.0);
    CHECK(rgsafemath_dot2_dekker(xs, ys, 4) == 7.0);
    CHECK(rgsafemath_dot_k(xs, ys, 4, 3) == 7.0);

    rgsafemath_sum2_t acc = rgsafemath_sum2_init();
    rgsafemath_sum2_add(&acc, 1.0e16);
    rgsafemath_sum2_add(&acc, 1.0);
    rgsafemath_sum2_add(&acc, -1.0e16);
    CHECK(rgsafemath_sum2_value(acc) == 1.0);

    double oz_v = 0.0, oz_b = 0.0;
    CHECK(rgsafemath_ozaki2_dot(xs, ys, 4, &oz_v, &oz_b) == RGSAFEMATH_OK);
    CHECK(fabs(oz_v - 7.0) <= oz_b);

    const double a[4] = {1.0e16, 1.0, 2.0, 3.0};
    const double b[4] = {1.0, 0.0, -1.0e16, 1.0};
    double c[4] = {0}, cb[4] = {0};
    CHECK(rgsafemath_ozaki2_gemm(a, b, 2, 2, 2, c, cb) == RGSAFEMATH_OK);
    CHECK(fabs(c[0] - 0.0) <= cb[0]);
    CHECK(fabs(c[1] - 1.0) <= cb[1]);

    const uint16_t rows[6] = {1, 2, 3, 4, 5, 6};
    uint64_t gram_u64[9] = {0}, mean_u64[3] = {0};
    uint64_t gram_oz[9] = {0}, mean_oz[3] = {0};
    CHECK(rgsafemath_gram_upper_u64(rows, 2, 3, gram_u64, mean_u64) == RGSAFEMATH_OK);
    CHECK(rgsafemath_gram_upper_ozaki_ii(rows, 2, 3, gram_oz, mean_oz) == RGSAFEMATH_OK);
    for (size_t i = 0; i < 9; ++i) {
        CHECK(gram_u64[i] == gram_oz[i]);
    }

    CHECK(fabs(rgsafemath_ln_certified(exp(1.0)) - 1.0) < 1e-15);
    {
        const double xs[4] = {0.5, 1.0, 2.0, 10.0};
        double out[4];
        CHECK(rgsafemath_ln_fast_slice(xs, out, 4) == RGSAFEMATH_OK);
        for (size_t i = 0; i < 4; ++i) {
            const double ref = rgsafemath_ln_fast(xs[i]);
            CHECK(memcmp(&out[i], &ref, sizeof(ref)) == 0);
        }
    }
    CHECK(fabs(rgsafemath_ln1p_certified(1e-12) - 1e-12) < 1e-23);
    CHECK(rgsafemath_log2_certified(0x1p-1074) == -1074.0);
    CHECK(rgsafemath_log10_certified(1e22) == 22.0);
    CHECK(fabs(rgsafemath_exp_certified(1.0) - exp(1.0)) < 1e-15);
    CHECK(fabs(rgsafemath_expm1_certified(1e-12) - 1e-12) < 1e-23);
    CHECK(fabs(rgsafemath_atan_certified(1.0) - atan(1.0)) < 1e-15);
    CHECK(fabs(rgsafemath_asin_certified(0.5) - asin(0.5)) < 1e-15);
    CHECK(fabs(rgsafemath_acos_certified(0.5) - acos(0.5)) < 1e-15);
    CHECK(fabs(rgsafemath_atan2_certified(1.0, 1.0) - atan2(1.0, 1.0)) < 1e-15);
    /* atan2(1, -3) and atan2(-2, 5) to 40 digits, rounded to binary64. */
    CHECK(rgsafemath_atan2_certified(1.0, -3.0) == 2.8198420991931510);
    CHECK(rgsafemath_atan2_certified(-2.0, 5.0) == -0.38050637711236490);
    CHECK(rgsafemath_atan2_certified(0.0, -1.0) == 3.14159265358979323846);
    {
        /* The three axes, and the same turned a quarter about z. */
        const double h[9] = {0.0, 1.0, 0.0, -1.0, 0.0, 0.0, 0.0, 0.0, 1.0};
        const double want[9] = {0.0, -1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0};
        double rotation[9], lambda = 0.0;
        CHECK(rgsafemath_frame_kabsch_rotation(h, rotation, &lambda) == RGSAFEMATH_OK);
        for (size_t i = 0; i < 9; ++i) CHECK(fabs(rotation[i] - want[i]) <= 1e-15);
        CHECK(fabs(lambda - 3.0) <= 1e-15);
        CHECK(rgsafemath_frame_kabsch_rotation(h, rotation, NULL) == RGSAFEMATH_OK);
        CHECK(rgsafemath_frame_kabsch_rotation(NULL, rotation, NULL) == RGSAFEMATH_ERR_INVALID_ARG);
        CHECK(rgsafemath_frame_kabsch_rotation(h, NULL, NULL) == RGSAFEMATH_ERR_INVALID_ARG);
    }
    CHECK(fabs(rgsafemath_half_minus_atan_over_pi(1.0e15) - 1.0 / (3.14159265358979323846 * 1.0e15)) < 1e-29);

    /* v0.2.0 AAA/Mobius & Sollya special functions */
    CHECK(fabs(rgsafemath_erfcx_certified(1.0) - 0.42758357615580706) < 1e-15);
    CHECK(fabs(rgsafemath_erfc_certified(1.0) - 0.15729920705028513) < 1e-15);
    CHECK(fabs(rgsafemath_erf_certified(0.5) - erf(0.5)) < 1e-15);
    CHECK(fabs(rgsafemath_lambert_w0_certified(1.0) - 0.5671432904097838) < 1e-15);
    CHECK(fabs(rgsafemath_lambert_wm1_certified(-0.2) * exp(rgsafemath_lambert_wm1_certified(-0.2)) + 0.2) < 1e-15);
    CHECK(fabs(rgsafemath_phi1_certified(1e-12) - (1.0 + 0.5e-12)) < 1e-15);
    CHECK(fabs(rgsafemath_phi2_certified(1e-12) - (0.5 + 1e-12 / 6.0)) < 1e-15);
    CHECK(rgsafemath_sinpi_certified(7.0) == 0.0);
    CHECK(rgsafemath_cospi_certified(3.5) == 0.0);
    const double lse_xs[2] = {1000.0, 1000.0};
    CHECK(fabs(rgsafemath_log_sum_exp_certified(lse_xs, 2) - (1000.0 + log(2.0))) < 1e-12);

    /* Derivative rule of rgsafemath_enzyme.h against 20-digit values */
    {
        static const struct {
            double x, want;
        } rule[] = {
            {-2.0, -436.89199672700740222},
            {0.0, -1.1283791670955125739},
            {1.0, -0.27321201478389856507},
            {3.0, -0.054372260007172871380},
            {9.75, -0.0058436614816109767572},
            {10.0, -0.0055593122190608567458},
            {12.5, -0.0035766920698145527735},
            {1000.0, -5.6418873726549666885e-7},
            {9999.0, -5.6430242992618085963e-9},
            {1.0e6, -5.6418958354691000257e-13},
        };
        for (size_t i = 0; i < sizeof rule / sizeof rule[0]; ++i) {
            CHECK(fabs(rgsafemath_erfcx_deriv(rule[i].x) / rule[i].want - 1.0) <= 4e-16);
        }
        CHECK(rgsafemath_erfcx_deriv(-30.0) == -INFINITY);
    }

    /* Every row has the bits of the vector function. The output must not overlap the input. */
    {
        enum { ROWS = 3, COLS = 17 };
        double x[ROWS * COLS], out[ROWS * COLS];
        for (size_t i = 0; i < ROWS * COLS; ++i) x[i] = (double)((i * 37) % 23) * 0.37 - 3.0;
        x[4] = INFINITY;
        CHECK(rgsafemath_sum2_rows(x, ROWS, COLS, out) == RGSAFEMATH_OK);
        for (size_t r = 0; r < ROWS; ++r) CHECK(out[r] == rgsafemath_sum2(x + r * COLS, COLS));
        CHECK(rgsafemath_mean2_rows(x, ROWS, COLS, out) == RGSAFEMATH_OK);
        for (size_t r = 0; r < ROWS; ++r) {
            CHECK(out[r] == rgsafemath_mean2(x + r * COLS, COLS));
            CHECK(out[r] == rgsafemath_mean2_by(x + r * COLS, COLS, COLS));
        }
        CHECK(rgsafemath_log_sum_exp_rows(x, ROWS, COLS, out) == RGSAFEMATH_OK);
        for (size_t r = 0; r < ROWS; ++r) {
            CHECK(out[r] == rgsafemath_log_sum_exp_certified(x + r * COLS, COLS));
        }
        const double total = out[1];
        CHECK(rgsafemath_log_softmax_rows(x, ROWS, COLS, out) == RGSAFEMATH_OK);
        CHECK(out[COLS] == x[COLS] - total);
        CHECK(rgsafemath_sum2_rows(x, ROWS, COLS, x + 1) == RGSAFEMATH_ERR_INVALID_ARG);
        CHECK(rgsafemath_sum2_rows(NULL, ROWS, COLS, out) != RGSAFEMATH_OK);
        CHECK(rgsafemath_sum2_rows(x, SIZE_MAX, 2, out) != RGSAFEMATH_OK);
        CHECK(rgsafemath_sum2_rows(NULL, 2, 0, out) == RGSAFEMATH_OK && out[0] == 0.0);
        CHECK(rgsafemath_mean2_rows(NULL, 2, 0, out) == RGSAFEMATH_OK && isnan(out[1]));
        CHECK(isnan(rgsafemath_mean2(NULL, 0)));
    }

    /* A compensated sum that is not finite is that of plain arithmetic. */
    for (size_t n = 1; n <= 40; ++n) {
        for (size_t i = 0; i < n; ++i) {
            double x[40], ones[40], out[2];
            for (size_t k = 0; k < n; ++k) x[k] = ones[k] = 1.0;
            x[i] = -INFINITY;
            CHECK(rgsafemath_sum2(x, n) == -INFINITY && rgsafemath_sum2_seq(x, n) == -INFINITY);
            CHECK(rgsafemath_dot2(x, ones, n) == -INFINITY && rgsafemath_dot2_dekker(ones, x, n) == -INFINITY);
            CHECK(rgsafemath_dot2_rows(x, ones, 1, n, out) == RGSAFEMATH_OK && out[0] == -INFINITY);
            rgsafemath_sum2_t left = rgsafemath_sum2_init(), right = rgsafemath_sum2_init();
            for (size_t k = 0; k < n; ++k) rgsafemath_sum2_add(k < n / 2 ? &left : &right, x[k]);
            rgsafemath_sum2_merge(&left, right);
            CHECK(rgsafemath_sum2_value(left) == -INFINITY);
            x[(i + 1) % n] = INFINITY;
            CHECK(n == 1 || (isnan(rgsafemath_sum2(x, n)) && isnan(rgsafemath_dot2(x, ones, n))));
        }
    }

    /* A term, a product or a running sum may overflow where the sum does not. */
    for (size_t n = 2; n <= 40; ++n) {
        for (size_t i = 0; i < n; ++i) {
            const double term = -3.5594711432566133e307, sum = 1.4417460205366545e308;
            double x[40] = {0}, ones[40], half[40], two[40], out[1];
            for (size_t k = 0; k < n; ++k) ones[k] = 1.0;
            x[i] = term;
            x[(i + 1) % n] = DBL_MAX;
            if (n > 3) x[(i + 2) % n] = DBL_MAX, x[(i + 3) % n] = -DBL_MAX;
            for (size_t k = 0; k < n; ++k) half[k] = x[k] * 0x1p-9, two[k] = 0x1p9;
            CHECK(rgsafemath_sum2(x, n) == sum && rgsafemath_sum2_seq(x, n) == sum);
            CHECK(rgsafemath_sum_k(x, n, 3) == sum && rgsafemath_dot_k(x, ones, n, 3) == sum);
            CHECK(rgsafemath_dot2(x, ones, n) == sum && rgsafemath_dot2(half, two, n) == sum);
            CHECK(rgsafemath_dot2_seq(x, ones, n) == sum && rgsafemath_dot2_dekker(half, two, n) == sum);
            CHECK(rgsafemath_dot2_rows(x, ones, 1, n, out) == RGSAFEMATH_OK && out[0] == sum);
            CHECK(rgsafemath_gemv_dot2(half, 1, n, two, out) == RGSAFEMATH_OK && out[0] == sum);
            if (n < 4) {
                rgsafemath_sum2_t left = rgsafemath_sum2_init(), right = rgsafemath_sum2_init();
                for (size_t k = 0; k < n; ++k) rgsafemath_sum2_add(k % 2 ? &left : &right, x[k]);
                rgsafemath_sum2_merge(&left, right);
                CHECK(rgsafemath_sum2_value(left) == sum);
            }
        }
    }

    /* v0.5.1+ sincospi, sinhc_pair, comp_clenshaw */
    double sc_s = 0.0, sc_c = 0.0;
    rgsafemath_sincospi(0.25, &sc_s, &sc_c);
    CHECK(fabs(sc_s - sqrt(0.5)) < 1e-15);
    CHECK(fabs(sc_c - sqrt(0.5)) < 1e-15);

    const double sc_in[5] = {0.0, 0.25, 0.5, 1.0, -0.75};
    double sc_so[5] = {0}, sc_co[5] = {0};
    rgsafemath_sincospi_slice(sc_in, 5, sc_so, sc_co);
    CHECK(sc_so[0] == 0.0 && sc_co[0] == 1.0);
    CHECK(sc_so[2] == 1.0 && sc_co[2] == 0.0);
    CHECK(sc_so[3] == 0.0 && sc_co[3] == -1.0);

    double sh_v = 0.0, sh_e = 0.0;
    rgsafemath_sinhc_pair(0.0, &sh_v, &sh_e);
    CHECK(sh_v == 1.0 && sh_e == 1.0 / 3.0);
    rgsafemath_sinhc_pair(0.5, &sh_v, &sh_e);
    CHECK(fabs(sh_v - sinh(0.5) / 0.5) < 1e-15);

    /* Circular functions in radians, hyperbolic functions, powers and roots */
    CHECK(fabs(rgsafemath_sin_certified(0.5) - sin(0.5)) < 1e-15);
    CHECK(fabs(rgsafemath_cos_certified(0.5) - cos(0.5)) < 1e-15);
    CHECK(fabs(rgsafemath_tan_certified(0.5) - tan(0.5)) < 1e-15);
    CHECK(fabs(rgsafemath_sinh_certified(0.5) - sinh(0.5)) < 1e-15);
    CHECK(fabs(rgsafemath_cosh_certified(0.5) - cosh(0.5)) < 1e-15);
    CHECK(fabs(rgsafemath_tanh_certified(0.5) - tanh(0.5)) < 1e-15);
    CHECK(fabs(rgsafemath_asinh_certified(0.5) - asinh(0.5)) < 1e-15);
    CHECK(fabs(rgsafemath_acosh_certified(1.5) - acosh(1.5)) < 1e-15);
    CHECK(fabs(rgsafemath_atanh_certified(0.5) - atanh(0.5)) < 1e-15);
    CHECK(rgsafemath_pow_certified(-2.0, 3.0) == -8.0);
    CHECK(rgsafemath_hypot_certified(3.0, 4.0) == 5.0);
    CHECK(rgsafemath_cbrt_certified(-27.0) == -3.0);
    {
        const double in[9] = {0.0, 0.5, -1.0, 2.0, -3.5, 7.25, 1e-8, -20.0, 3.0};
        void (*const pair[2])(double, double *, double *) = {rgsafemath_sincos, rgsafemath_sinhcosh};
        void (*const pair_slice[2])(const double *, size_t, double *, double *) = {
            rgsafemath_sincos_slice, rgsafemath_sinhcosh_slice};
        for (int k = 0; k < 2; ++k) {
            double first[9], second[9];
            pair_slice[k](in, 9, first, second);
            for (size_t i = 0; i < 9; ++i) {
                double a = 0.0, b = 0.0;
                pair[k](in[i], &a, &b);
                CHECK(first[i] == a && second[i] == b);
                pair[k](in[i], &a, NULL);
                CHECK(first[i] == a);
            }
        }
        double same = -1.0;
        rgsafemath_sincos(0.5, &same, &same);
        CHECK(same == -1.0);

        double (*const scalar[5])(double) = {
            rgsafemath_sin_certified, rgsafemath_cos_certified, rgsafemath_sinh_certified,
            rgsafemath_cosh_certified, rgsafemath_tanh_certified};
        int32_t (*const batch[5])(const double *, double *, size_t) = {
            rgsafemath_sin_slice, rgsafemath_cos_slice, rgsafemath_sinh_slice, rgsafemath_cosh_slice,
            rgsafemath_tanh_slice};
        for (int k = 0; k < 5; ++k) {
            double out[9];
            CHECK(batch[k](in, out, 9) == RGSAFEMATH_OK);
            for (size_t i = 0; i < 9; ++i) {
                CHECK(out[i] == scalar[k](in[i]));
            }
        }
    }

    const double cl_c[2] = {1.0, 2.0};
    double cl_err = 0.0;
    double cl_val = rgsafemath_comp_clenshaw(cl_c, 2, 0.25, &cl_err);
    CHECK(fabs(cl_val - 1.5) < 1e-15 && cl_err > 0.0);

    /* Batched SIMD slices */
    CHECK(rgsafemath_exp_slice(NULL, NULL, 0) == RGSAFEMATH_OK);
    const double xin[5] = {0.0, 1.0, -1.0, 1.0e-8, 0.5};
    double xout[5] = {0};
    CHECK(rgsafemath_exp_slice(xin, xout, 5) == RGSAFEMATH_OK);
    CHECK(xout[0] == 1.0);
    for (size_t i = 0; i < 5; ++i) {
        const double ref = rgsafemath_exp_certified(xin[i]);
        CHECK(fabs(xout[i] - ref) <= 1e-15 * (1.0 + fabs(ref)));
    }
    const double erfcx_in[1] = {1.0};
    double erfcx_out[1] = {0};
    CHECK(rgsafemath_erfcx_slice(erfcx_in, erfcx_out, 1) == RGSAFEMATH_OK);
    CHECK(fabs(erfcx_out[0] - 0.42758357615580706) < 1e-15);
    double erfcx_slope[1] = {0};
    CHECK(rgsafemath_erfcx_deriv_slice(erfcx_in, erfcx_out, erfcx_slope, 1) == RGSAFEMATH_OK);
    CHECK(fabs(erfcx_slope[0] - rgsafemath_erfcx_deriv_certified(1.0)) <= 1e-15);
    CHECK(rgsafemath_erfcx_deriv_certified_slice(erfcx_in, erfcx_slope, 1) == RGSAFEMATH_OK);
    CHECK(erfcx_slope[0] == rgsafemath_erfcx_deriv_certified(1.0));

    /* Kahan / SIAM primitives */
    const double nrm_xy[2] = {3.0, 4.0};
    CHECK(fabs(rgsafemath_blue_norm2(nrm_xy, 2) - 5.0) < 1e-15);

    const double axis_x[2] = {1.0, 0.0};
    const double axis_y[2] = {0.0, 1.0};
    CHECK(fabs(rgsafemath_angle_rad(axis_x, axis_y, 2) - acos(-1.0) * 0.5) < 1e-14);
    double ang_out = 0.0, nx_out = 0.0, ny_out = 0.0;
    CHECK(rgsafemath_angle_rad_with_norms(axis_x, axis_y, 2, &ang_out, &nx_out, &ny_out) ==
          RGSAFEMATH_OK);
    const double ang_ref = rgsafemath_angle_rad(axis_x, axis_y, 2);
    const double nx_ref = rgsafemath_blue_norm2(axis_x, 2);
    const double ny_ref = rgsafemath_blue_norm2(axis_y, 2);
    CHECK(memcmp(&ang_out, &ang_ref, sizeof(double)) == 0);
    CHECK(memcmp(&nx_out, &nx_ref, sizeof(double)) == 0);
    CHECK(memcmp(&ny_out, &ny_ref, sizeof(double)) == 0);
    const double obtuse_y[2] = {-1.0, 1.0e-8};
    double ac_out = 0.0, acx = 0.0, acy = 0.0;
    CHECK(rgsafemath_acute_angle_rad_with_norms(axis_x, obtuse_y, 2, &ac_out, &acx, &acy) ==
          RGSAFEMATH_OK);
    const double ac_ref = rgsafemath_acute_angle_rad(axis_x, obtuse_y, 2);
    const double acx_ref = rgsafemath_blue_norm2(axis_x, 2);
    const double acy_ref = rgsafemath_blue_norm2(obtuse_y, 2);
    CHECK(memcmp(&ac_out, &ac_ref, sizeof(double)) == 0);
    CHECK(memcmp(&acx, &acx_ref, sizeof(double)) == 0);
    CHECK(memcmp(&acy, &acy_ref, sizeof(double)) == 0);
    CHECK(ac_out <= acos(-1.0) * 0.5);
    CHECK(rgsafemath_angle_rad(axis_x, obtuse_y, 2) > acos(-1.0) * 0.5);
    CHECK(rgsafemath_acute_angle_rad_with_norms(axis_x, axis_y, 0, &ac_out, &acx, &acy) ==
          RGSAFEMATH_OK);
    const double ac_empty = rgsafemath_acute_angle_rad(axis_x, axis_y, 0);
    CHECK(memcmp(&ac_out, &ac_empty, sizeof(double)) == 0);
    CHECK(acx == 0.0 && acy == 0.0);
    CHECK(rgsafemath_acute_angle_rad_with_norms(NULL, axis_y, 2, &ac_out, &acx, &acy) ==
          RGSAFEMATH_ERR_INVALID_ARG);
    const double theta = 1.0e-12;
    const double tiny_x[3] = {1.0, 0.0, 0.0};
    const double tiny_y[3] = {1.0, theta, 0.0};
    const double tiny_ang = rgsafemath_angle_rad(tiny_x, tiny_y, 3);
    CHECK(fabs((tiny_ang - theta) / theta) < 1e-12);

    const double a_small = 1.0e-12;
    CHECK(fabs(rgsafemath_log1mexp(a_small) - (log(a_small) - 0.5 * a_small)) < 1e-14);
    CHECK(fabs(rgsafemath_log_sinh_positive(1000.0) - (1000.0 - log(2.0))) < 1e-12);

    /* Functions behind error bars and tests */
    CHECK(rgsafemath_ln_gamma_certified(2.0) == 0.0);
    CHECK(fabs(rgsafemath_ln_gamma_certified(6.0) - log(120.0)) < 1e-15);
    CHECK(rgsafemath_ln_gamma_certified(-3.0) == HUGE_VAL);
    CHECK(rgsafemath_normal_cdf_certified(0.0) == 0.5);
    CHECK(rgsafemath_normal_cdf_certified(-2.0) == rgsafemath_normal_sf_certified(2.0));
    CHECK(fabs(rgsafemath_normal_sf_certified(2.0) - 0.5 * erfc(sqrt(2.0))) < 1e-16);
    CHECK(fabs(rgsafemath_normal_pdf_certified(0.0) - 0.3989422804014327) < 1e-15);
    CHECK(fabs(rgsafemath_normal_quantile_certified(0.975) - 1.959963984540054) < 1e-15);
    CHECK(rgsafemath_normal_isf_certified(1e-300) == -rgsafemath_normal_quantile_certified(1e-300));
    CHECK(rgsafemath_ln_beta_certified(2.0, 3.0) == -rgsafemath_ln_certified(12.0));
    CHECK(rgsafemath_ln_beta_certified(3.0, 2.0) == rgsafemath_ln_beta_certified(2.0, 3.0));
    CHECK(isnan(rgsafemath_ln_beta_certified(-1.0, 2.0)));
    {
        double lower = 0.0, upper = 0.0;
        rgsafemath_beta_inc_certified(1.0, 1.0, 0.3, 0.7, &lower, &upper);
        CHECK(lower == 0.3 && upper == 0.7);
        rgsafemath_beta_inc_certified(1.0, 1.0, 0.3, 0.7, NULL, &upper);
        CHECK(upper == 0.7);
        lower = 1.0;
        rgsafemath_beta_inc_certified(1.0, 1.0, 0.3, 0.7, &lower, &lower);
        CHECK(lower == 1.0);
        rgsafemath_beta_inc_certified(1.0, 1.0, -0.1, 1.1, &lower, &upper);
        CHECK(isnan(lower) && isnan(upper));
    }
    {
        double x = 0.0, y = 0.0;
        rgsafemath_beta_quantile_certified(2.0, 1.0, 0.0625, 0.9375, &x, &y);
        CHECK(x == 0.25 && y == 0.75);
        y = 0.0;
        rgsafemath_beta_quantile_certified(1.0, 2.0, 1.0, 0x1p-80, NULL, &y);
        CHECK(y == 0x1p-40);
        x = 2.0;
        rgsafemath_beta_quantile_certified(2.0, 1.0, 0.0625, 0.9375, &x, &x);
        CHECK(x == 2.0);
        rgsafemath_beta_quantile_certified(0.0, 1.0, 0.5, 0.5, &x, &y);
        CHECK(isnan(x) && isnan(y));
    }
    {
        double lower = 0.0, upper = 0.0;
        rgsafemath_gamma_inc_certified(1.0, 2.0, &lower, &upper);
        CHECK(lower == -rgsafemath_expm1_certified(-2.0));
        CHECK(upper == rgsafemath_exp_certified(-2.0));
        upper = 0.0;
        rgsafemath_gamma_inc_certified(1.0, 2.0, NULL, &upper);
        CHECK(upper == rgsafemath_exp_certified(-2.0));
        lower = 1.0;
        rgsafemath_gamma_inc_certified(1.0, 2.0, &lower, &lower);
        CHECK(lower == 1.0);
        rgsafemath_gamma_inc_certified(1.0, -0.5, &lower, &upper);
        CHECK(isnan(lower) && isnan(upper));
    }
    CHECK(rgsafemath_student_t_sf_certified(0.0, 3.5) == 0.5);
    CHECK(rgsafemath_student_t_cdf_certified(-1.0, 4.0) == rgsafemath_student_t_sf_certified(1.0, 4.0));
    CHECK(rgsafemath_student_t_quantile_certified(0.75, 1.0) == 1.0);
    CHECK(isnan(rgsafemath_student_t_sf_certified(1.0, 0.0)));
    CHECK(isnan(rgsafemath_student_t_quantile_certified(1.5, 2.0)));

    const double hard[3] = {1.0e16, 1.0e-16, -1.0e16};
    CHECK(fabs(rgsafemath_fast_acc_sum(hard, 3) - 1.0e-16) < 1e-30);
    CHECK(rgsafemath_exact_sum_sign(hard, 3) == 1);
    const double hard_neg[3] = {1.0e16, -1.0e-16, -1.0e16};
    CHECK(rgsafemath_exact_sum_sign(hard_neg, 3) == -1);
    const double fab_in[4] = {1.0, 2.0, 3.0, 4.0};
    CHECK(fabs(rgsafemath_fab_sum(fab_in, 4, 2) - 10.0) < 1e-15);

    const double wv[4] = {1.0e9 + 1.0, 1.0e9 + 2.0, 1.0e9 + 3.0, 1.0e9 + 4.0};
    double w_mean = 0.0, w_var = 0.0;
    CHECK(rgsafemath_welford_variance_pop(wv, 4, &w_mean, &w_var) == RGSAFEMATH_OK);
    CHECK(fabs(w_mean - (1.0e9 + 2.5)) < 1e-6);
    CHECK(fabs(w_var - 1.25) < 1e-12);
    CHECK(rgsafemath_welford_variance_pop(NULL, 0, &w_mean, &w_var) == RGSAFEMATH_OK);
    CHECK(w_mean == 0.0 && w_var == 0.0);
    CHECK(rgsafemath_welford_variance_pop(NULL, 2, &w_mean, &w_var) == RGSAFEMATH_ERR_INVALID_ARG);

    double r1 = 0.0, r2 = 0.0;
    CHECK(rgsafemath_solve_quadratic_real(1.0, -1.0e8, 1.0, &r1, &r2) == RGSAFEMATH_OK);
    CHECK(fabs((r1 - 1.0e-8) / 1.0e-8) < 1e-14);
    CHECK(fabs((r2 - 1.0e8) / 1.0e8) < 1e-14);
    CHECK(rgsafemath_solve_quadratic_real(1.0, 0.0, 1.0, &r1, &r2) == RGSAFEMATH_ERR_INVALID_ARG);

    const double tri = rgsafemath_kahan_triangle_area(1.0e8, 1.0e8, 1.0);
    CHECK(fabs((tri - 0.5e8) / 0.5e8) < 1e-14);

    double cre = 0.0, cim = 0.0;
    CHECK(rgsafemath_robust_complex_div(1.0e307, 1.0e307, 1.0e307, -1.0e307, &cre, &cim) ==
          RGSAFEMATH_OK);
    CHECK(fabs(cre) < 1e-14 && fabs(cim - 1.0) < 1e-14);

    double gc = 0.0, gs = 0.0, gr = 0.0;
    CHECK(rgsafemath_safe_givens(3.0e305, 4.0e305, &gc, &gs, &gr) == RGSAFEMATH_OK);
    CHECK(fabs((gr - 5.0e305) / 5.0e305) < 1e-14);
    CHECK(fabs(gc - 0.6) < 1e-14 && fabs(gs - 0.8) < 1e-14);

    const double eps = 1.0e-7;
    double q[12] = {
        1.0, eps, 0.0, 0.0,
        1.0, 0.0, eps, 0.0,
        1.0, 0.0, 0.0, eps,
    };
    CHECK(rgsafemath_mgs2_reorthogonalize(q, 4, 3) == 3);
    double q_bad[4] = {3.0, 4.0, 1.0, NAN};
    CHECK(rgsafemath_mgs2_reorthogonalize(q_bad, 2, 2) == 1);
    CHECK(!isnan(q_bad[0]) && !isnan(q_bad[1]) && isnan(q_bad[2]) && isnan(q_bad[3]));
    for (size_t i = 0; i < 3; ++i) {
        for (size_t j = 0; j < 3; ++j) {
            double d = 0.0;
            for (size_t row = 0; row < 4; ++row) {
                d += q[i * 4 + row] * q[j * 4 + row];
            }
            const double expected = (i == j) ? 1.0 : 0.0;
            CHECK(fabs(d - expected) < 1e-14);
        }
    }

    const double ra[] = {0x1.0000000000001p+0};
    const double rb[] = {0x1.ffffffffffffep-1};
    double rc[] = {1.0};
    double rr[] = {-3.0};
    CHECK(rgsafemath_gemm_exact_residual(ra, rb, rc, 1, 1, 1, rr) == RGSAFEMATH_OK);
    CHECK(rr[0] == 0x1p-104);
    CHECK(rgsafemath_gemm_exact_residual(ra, rb, rc, 1, 1, 1, rc) == RGSAFEMATH_ERR_INVALID_ARG);
    CHECK(rc[0] == 1.0);
    CHECK(rgsafemath_gemm_exact_residual(ra, rb, rc, (size_t)-1, 2, 1, rr) == RGSAFEMATH_ERR_SHAPE);
    rc[0] = -0.0;
    CHECK(rgsafemath_gemm_exact_residual(NULL, NULL, rc, 1, 0, 1, rr) == RGSAFEMATH_OK);
    CHECK(rr[0] == 0.0 && !signbit(rr[0]));
    const double invalid_k[] = {INFINITY};
    rr[0] = 42.0;
    CHECK(rgsafemath_gemm_exact_residual(ra, invalid_k, rc, 1, 1, 1, rr) == RGSAFEMATH_ERR_INVALID_ARG);
    CHECK(rr[0] == 42.0);

    const double eg_a[] = {1.0e16, 1.0, -1.0e16, 0.5};
    const double eg_b[] = {1.0, -1.0, 1.0, 0.25};
    double eg_out[5][4];
    for (uint32_t bk = 0; bk <= 4; ++bk) {
        CHECK(rgsafemath_exact_gemm(eg_a, eg_b, 2, 2, 2, bk, eg_out[bk]) == RGSAFEMATH_OK);
        for (int idx = 0; idx < 4; ++idx) {
            CHECK(memcmp(&eg_out[bk][idx], &eg_out[0][idx], sizeof(double)) == 0);
        }
    }
    CHECK(rgsafemath_exact_gemm(eg_a, eg_b, 2, 2, 2, 99, eg_out[0]) == RGSAFEMATH_ERR_INVALID_ARG);

    {
        const double under_x[2] = {ldexp(1.0, -1022), ldexp(1.0, -1022)};
        const double under_y[2] = {ldexp(1.0, -53), ldexp(1.0, -53)};
        CHECK(rgsafemath_repro_dot(under_x, under_y, 2) == ldexp(1.0, -1074));
        const double over_x[3] = {DBL_MAX, -DBL_MAX, DBL_MAX};
        const double over_y[3] = {2.0, 2.0, 1.0};
        CHECK(rgsafemath_repro_dot(over_x, over_y, 3) == DBL_MAX);
        const uint64_t nan_a_bits = 0x7ff8000000000001ULL;
        const uint64_t nan_b_bits = 0x7ff8000000000002ULL;
        double nan_a = 0.0;
        double nan_b = 0.0;
        memcpy(&nan_a, &nan_a_bits, sizeof nan_a);
        memcpy(&nan_b, &nan_b_bits, sizeof nan_b);
        const double nan_x0[3] = {nan_a, 1.0, nan_b};
        const double nan_y0[3] = {1.0, 2.0, 3.0};
        const double nan_x1[3] = {nan_b, 1.0, nan_a};
        const double nan_y1[3] = {3.0, 2.0, 1.0};
        const double nan_d0 = rgsafemath_repro_dot(nan_x0, nan_y0, 3);
        const double nan_d1 = rgsafemath_repro_dot(nan_x1, nan_y1, 3);
        uint64_t got0 = 0;
        uint64_t got1 = 0;
        memcpy(&got0, &nan_d0, sizeof got0);
        memcpy(&got1, &nan_d1, sizeof got1);
        CHECK(got0 == 0x7ff8000000000000ULL);
        CHECK(got1 == 0x7ff8000000000000ULL);
    }

    {
        const int64_t ca[4] = {2, 3, 4, 5};
        const int64_t cb[4] = {6, 7, 8, 9};
        const int64_t want_lo[4] = {36, 41, 64, 73};
        int64_t hi[4];
        uint64_t lo[4];
        size_t nmod = 0;
        for (uint32_t mode = 0; mode <= 5; ++mode) {
            CHECK(rgsafemath_centered_crt_gemm_i64(ca, cb, 2, 2, 2, mode, hi, lo, &nmod) == RGSAFEMATH_OK);
            for (int idx = 0; idx < 4; ++idx) {
                CHECK(hi[idx] == 0);
                CHECK(lo[idx] == (uint64_t)want_lo[idx]);
            }
            CHECK(nmod > 0);
        }
        const int64_t neg_a = -2;
        const int64_t neg_b = 3;
        int64_t neg_hi = 0;
        uint64_t neg_lo = 0;
        CHECK(rgsafemath_centered_crt_gemm_i64(
                  &neg_a, &neg_b, 1, 1, 1, RGSAFEMATH_CENTER_MEAN, &neg_hi, &neg_lo, &nmod)
              == RGSAFEMATH_OK);
        CHECK(neg_hi == -1);
        CHECK(neg_lo == (uint64_t)(int64_t)-6);
        CHECK(rgsafemath_centered_crt_gemm_i64(ca, cb, 2, 2, 2, 9, hi, lo, &nmod) == RGSAFEMATH_ERR_INVALID_ARG);
    }

    {
        uint8_t acc[2] = {250, 1};
        const uint8_t rhs[2] = {2, 255};
        rgsafemath_output_lattice_mod_add_inplace(acc, rhs, 2, 251);
        CHECK(acc[0] == 1 && acc[1] == 5);
        uint8_t wrap = 200;
        const uint8_t add = 100;
        rgsafemath_output_lattice_mod_add_inplace(&wrap, &add, 1, 256);
        CHECK(wrap == 44);
        const double la[2] = {1.5, 2.5};
        const double lb[2] = {4.0, 0.5};
        double lattice_out = 0.0;
        double exact_out = 0.0;
        size_t nmod = 0;
        int32_t lattice_exp = 0;
        int32_t covered = 0;
        CHECK(rgsafemath_output_lattice_pack_residues(
                  la, lb, 1, 2, 1, 0, NULL, 0, NULL, 0, &nmod, &lattice_exp, &covered)
              == RGSAFEMATH_OK);
        CHECK(covered == 1 && nmod > 0);
        uint8_t *packed = (uint8_t *)calloc(nmod, 1);
        uint16_t *moduli = (uint16_t *)calloc(nmod, sizeof(uint16_t));
        CHECK(packed && moduli);
        CHECK(rgsafemath_output_lattice_pack_residues(
                  la, lb, 1, 2, 1, 0, packed, nmod, moduli, nmod, &nmod, &lattice_exp, &covered)
              == RGSAFEMATH_OK);
        CHECK(rgsafemath_output_lattice_finalize_from_residues(
                  moduli, nmod, packed, 1, 1, lattice_exp, &lattice_out)
              == RGSAFEMATH_OK);
        CHECK(rgsafemath_exact_gemm(la, lb, 1, 2, 1, RGSAFEMATH_EXACT_GEMM_AUTO, &exact_out) == RGSAFEMATH_OK);
        CHECK(memcmp(&lattice_out, &exact_out, sizeof(double)) == 0);
        free(packed);
        free(moduli);
    }

    {
        const double k_mat[4] = {2.0, 0.0, 0.0, 2.0};
        const double b_mat[4] = {1.0, 0.0, 0.0, 1.0};
        const double x_mat[4] = {0.5, 0.0, 0.0, 0.5};
        const double noise[2] = {1.0, 1.0};
        const double k_star[1] = {2.0};
        const double l_mat[4] = {sqrt(2.0), 0.0, 0.0, sqrt(2.0)};
        double mean_c = 0.0;
        double mean_w = 1.0;
        double var_lo = 0.0;
        double var_hi = 0.0;
        double var_w = 1.0;
        uint8_t unfinished = 1;
        CHECK(rgsafemath_goal_cert_gp_posterior(
                  k_mat, b_mat, x_mat, noise, k_star, 2, 2, 1.0, 1.0,
                  &mean_c, &mean_w, &var_lo, &var_hi, &var_w, &unfinished)
              == RGSAFEMATH_OK);
        CHECK(mean_w < 1e-12);
        CHECK(var_w < 1e-12);
        CHECK(unfinished == 0);
        size_t rounds = 0;
        size_t updates = 0;
        int32_t converged = 0;
        CHECK(rgsafemath_goal_cert_pcg_refine(
                  k_mat, noise, l_mat, b_mat, k_star, 1e-8, 1e-8, 8, 2, 2,
                  &mean_c, &mean_w, &var_lo, &var_hi, &var_w, &rounds, &updates, &converged)
              == RGSAFEMATH_OK);
        CHECK(converged == 1);
        CHECK(mean_w < 1e-8);
        const double bad_l[4] = {0.0, 0.0, 0.0, 1.0};
        CHECK(rgsafemath_goal_cert_pcg_refine(
                  k_mat, noise, bad_l, b_mat, k_star, 1e-8, 1e-8, 4, 2, 2,
                  &mean_c, &mean_w, &var_lo, &var_hi, &var_w, &rounds, &updates, &converged)
              == RGSAFEMATH_ERR_PIVOT);
    }

    {
        rgsafemath_hardware_topology_t topo;
        memset(&topo, 0, sizeof(topo));
        CHECK(rgsafemath_hardware_topology(NULL) == RGSAFEMATH_ERR_INVALID_ARG);
        CHECK(rgsafemath_hardware_topology(&topo) == RGSAFEMATH_OK);
        CHECK(topo.source <= 2);
        CHECK(topo.physical_cores >= 1);
        CHECK(topo.logical_cpus >= topo.physical_cores);
        CHECK(topo.l1d_bytes > 0);
        CHECK(topo.l2_bytes > 0);
        rgsafemath_dispatcher_reset();
        CHECK(rgsafemath_dispatcher_set_policy(0, 0.25) == RGSAFEMATH_OK);
        CHECK(rgsafemath_dispatcher_set_policy(1, 0.25) == RGSAFEMATH_OK);
        CHECK(rgsafemath_dispatcher_set_policy(2, 0.25) == RGSAFEMATH_OK);
        CHECK(rgsafemath_dispatcher_set_policy(99, 0.25) == RGSAFEMATH_ERR_INVALID_ARG);
        CHECK(rgsafemath_dispatcher_set_policy(1, -0.5) == RGSAFEMATH_ERR_INVALID_ARG);
        CHECK(rgsafemath_dispatcher_set_policy(1, NAN) == RGSAFEMATH_ERR_INVALID_ARG);
        CHECK(rgsafemath_dispatcher_set_policy(1, 0.25) == RGSAFEMATH_OK);
    }

    {
        const double eye2[4] = {1.0, 0.0, 0.0, 1.0};
        const double diag_a[4] = {2.0, 0.0, 0.0, 3.0};
        double x_cm[2] = {1.0, 1.0e-4};
        double lambda = 1.0;
        double residual[2] = {0.0, 0.0};
        double rayleigh = 0.0;
        double xax = 0.0;
        double xbx = 0.0;
        CHECK(rgsafemath_sym_gev_exact_residual_cm(
                  diag_a, eye2, x_cm, &lambda, 2, 1, residual) == RGSAFEMATH_OK);
        CHECK(rgsafemath_sym_gev_exact_rayleigh(
                  diag_a, eye2, x_cm, 2, &rayleigh, &xax, &xbx) == RGSAFEMATH_OK);
        CHECK(xbx > 0.0 && fabs(rayleigh - 2.0) < 1.0e-3);
        CHECK(rgsafemath_sym_gev_exact_rayleigh(
                  NULL, NULL, NULL, 2, &rayleigh, &xax, &xbx) == RGSAFEMATH_ERR_INVALID_ARG);
        CHECK(rgsafemath_sym_gev_exact_residual(
                  NULL, NULL, NULL, NULL, 0, 0, NULL) == RGSAFEMATH_OK);
        double big = ldexp(1.0, 53);
        const double ones[9] = {1, 1, 1, 1, 1, 1, 1, 1, 1};
        const double eye3[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
        const double cancel_x[3] = {big, 1.0, -big};
        const double zero_lam[1] = {0.0};
        double cancel_r[3] = {0.0, 0.0, 0.0};
        CHECK(rgsafemath_sym_gev_exact_residual(
                  ones, eye3, cancel_x, zero_lam, 3, 1, cancel_r) == RGSAFEMATH_OK);
        CHECK(cancel_r[0] == 1.0 && cancel_r[1] == 1.0 && cancel_r[2] == 1.0);
        double weyl = 0.0;
        double kato = 0.0;
        double rel = 1.0;
        size_t iters = 0;
        CHECK(rgsafemath_sym_gev_subset_refine_cm(
                  diag_a, eye2, x_cm, &lambda, 2, 1, 8, 1.0e-12,
                  &weyl, &kato, &rel, &iters) == RGSAFEMATH_OK);
        CHECK(rel <= 1.0e-12);
        CHECK(fabs(lambda - 2.0) < 1.0e-8);
        const double indefinite_b[4] = {1.0, 2.0, 2.0, 1.0};
        double bad_x[2] = {1.0, 0.0};
        double bad_lam = 0.0;
        CHECK(rgsafemath_sym_gev_subset_refine_cm(
                  eye2, indefinite_b, bad_x, &bad_lam, 2, 1, 2, 1.0e-8,
                  NULL, NULL, NULL, NULL) == RGSAFEMATH_ERR_PIVOT);
        const double neg_b[4] = {1.0, 0.0, 0.0, -1.0};
        CHECK(rgsafemath_sym_gev_subset_refine_cm(
                  eye2, neg_b, bad_x, &bad_lam, 2, 1, 2, 1.0e-8,
                  NULL, NULL, NULL, NULL) == RGSAFEMATH_ERR_RANGE);
        const double block_a[4] = {2.0, 0.0, 0.0, 3.0};
        const double block_s[1] = {1.0};
        const double block_l[1] = {1.0};
        const double block_d[1] = {1.0};
        double block_x[2] = {1.0, 0.2};
        double block_lam = 0.0;
        double block_weyl = 0.0;
        double block_kato = 0.0;
        double block_rel = 1.0;
        size_t block_iters = 0;
        CHECK(rgsafemath_sym_gev_subset_refine_block2_cm(
                  block_a, block_s, block_l, block_d, block_x, &block_lam, 1, 1, 8,
                  1.0e-12, &block_weyl, &block_kato, &block_rel, &block_iters)
              == RGSAFEMATH_OK);
        CHECK(block_rel <= 1.0e-12);
        CHECK(fabs(block_lam - 2.0) < 1.0e-8);
        const double block_d0[1] = {0.0};
        CHECK(rgsafemath_sym_gev_subset_refine_block2_cm(
                  block_a, block_s, block_l, block_d0, block_x, &block_lam, 1, 1, 2,
                  1.0e-8, NULL, NULL, NULL, NULL)
              == RGSAFEMATH_ERR_RANGE);
        CHECK(rgsafemath_sym_gev_subset_refine_block2_cm(
                  NULL, NULL, NULL, NULL, NULL, NULL, 1, 1, 1, 0.0, NULL, NULL, NULL,
                  NULL)
              == RGSAFEMATH_ERR_INVALID_ARG);
        const double spd_a[4] = {4.0, 1.0, 1.0, 3.0};
        const double spd_b[2] = {1.0, 1.0};
        double spd_x[2] = {0.0, 0.0};
        double bwd = 1.0;
        CHECK(rgsafemath_spd_solve_refine_cm(
                  spd_a, spd_b, spd_x, 2, 1, 4, 1.0e-14, &bwd, &iters) == RGSAFEMATH_OK);
        CHECK(fabs(spd_x[0] - 2.0 / 11.0) < 1.0e-10);
        CHECK(fabs(spd_x[1] - 3.0 / 11.0) < 1.0e-10);
        CHECK(bwd < 1.0e-12);
    }

    /* The product in working precision: 2 A B + C with a gap below each column of C, then the
     * transposed operands, an unread old C and the refusals. */
    {
        /* A = [[1, 3, 5], [2, 4, 6]], B = [[1, 2], [0, -1], [3, 1]], A B = [[16, 4], [20, 6]]. */
        const double a[6] = {1.0, 2.0, 3.0, 4.0, 5.0, 6.0};
        const double b[6] = {1.0, 0.0, 3.0, 2.0, -1.0, 1.0};
        const double a_t[6] = {1.0, 3.0, 5.0, 2.0, 4.0, 6.0};
        const double b_t[6] = {1.0, 2.0, 0.0, -1.0, 3.0, 1.0};
        double c[6] = {1.0, 1.0, -7.0, 1.0, 1.0, -7.0};
        CHECK(rgsafemath_gemm_plain(0, 0, 2, 2, 3, 2.0, a, 2, b, 3, 1.0, c, 3) == RGSAFEMATH_OK);
        CHECK(c[0] == 33.0 && c[1] == 41.0 && c[2] == -7.0);
        CHECK(c[3] == 9.0 && c[4] == 13.0 && c[5] == -7.0);
        c[0] = NAN;
        CHECK(rgsafemath_gemm_plain(1, 1, 2, 2, 3, 1.0, a_t, 3, b_t, 2, 0.0, c, 2) ==
              RGSAFEMATH_OK);
        CHECK(c[0] == 16.0 && c[1] == 20.0 && c[2] == 4.0 && c[3] == 6.0);
        CHECK(rgsafemath_gemm_plain(0, 0, 2, 2, 3, 0.0, NULL, 2, NULL, 3, 0.0, c, 2) ==
              RGSAFEMATH_OK);
        CHECK(c[0] == 0.0 && c[3] == 0.0);
        CHECK(rgsafemath_gemm_plain(0, 0, 0, 2, 3, 1.0, NULL, 1, NULL, 3, 0.0, NULL, 1) ==
              RGSAFEMATH_OK);
        CHECK(rgsafemath_gemm_plain(2, 0, 2, 2, 3, 1.0, a, 2, b, 3, 0.0, c, 2) ==
              RGSAFEMATH_ERR_INVALID_ARG);
        CHECK(rgsafemath_gemm_plain(0, 0, 2, 2, 3, 1.0, a, 1, b, 3, 0.0, c, 2) ==
              RGSAFEMATH_ERR_SHAPE);
        CHECK(rgsafemath_gemm_plain(0, 0, 2, 2, 3, 1.0, NULL, 2, b, 3, 0.0, c, 2) ==
              RGSAFEMATH_ERR_INVALID_ARG);
        CHECK(rgsafemath_gemm_plain(0, 0, 2, 2, 2, 1.0, c, 2, b, 3, 0.0, c, 2) ==
              RGSAFEMATH_ERR_INVALID_ARG);
        CHECK(rgsafemath_gemm_plain(0, 0, 2, 2, SIZE_MAX, 1.0, a, 2, b, SIZE_MAX, 0.0, c, 2) ==
              RGSAFEMATH_ERR_SHAPE);
        CHECK(c[0] == 0.0 && c[3] == 0.0);
    }

    /* v0.10.0: column-major (_cm) APIs, batched blue_norm2_rows, and sub-1e-154 angles */
    {
        /* A (2x3) = [[1e8, 2.0, -1e8], [1.0, 3.0, 4.0]] in column-major order */
        const double a_cm[6] = {1.0e8, 1.0, 2.0, 3.0, -1.0e8, 4.0};
        /* B (3x2) = [[1e8, 1.0], [1.5, 2.0], [1e8, 1.0]] in column-major order */
        const double b_cm[6] = {1.0e8, 1.5, 1.0e8, 1.0, 2.0, 1.0};
        const double x_vec[3] = {1.0e8, 1.5, 1.0e8};
        double y_cm[2] = {0.0, 0.0};
        CHECK(rgsafemath_gemv_dot2_cm(a_cm, 2, 3, x_vec, y_cm) == RGSAFEMATH_OK);
        CHECK(fabs(y_cm[0] - 3.0) == 0.0);
        CHECK(fabs(y_cm[1] - (5.0e8 + 4.5)) < 1.0e-7);

        double c_cm[4] = {0.0, 0.0, 0.0, 0.0};
        CHECK(rgsafemath_gemm_dot2_cm(a_cm, b_cm, 2, 3, 2, c_cm) == RGSAFEMATH_OK);
        CHECK(fabs(c_cm[0] - 3.0) == 0.0);
        CHECK(fabs(c_cm[2] - 4.0) == 0.0);
        CHECK(fabs(c_cm[3] - 11.0) == 0.0);

        double oz_val[4] = {0.0, 0.0, 0.0, 0.0};
        double oz_bnd[4] = {0.0, 0.0, 0.0, 0.0};
        CHECK(rgsafemath_ozaki2_gemm_cm(a_cm, b_cm, 2, 3, 2, oz_val, oz_bnd) == RGSAFEMATH_OK);
        CHECK(fabs(oz_val[0] - 3.0) <= oz_bnd[0]);
        CHECK(fabs(oz_val[2] - 4.0) <= oz_bnd[2]);
        CHECK(fabs(oz_val[3] - 11.0) <= oz_bnd[3]);

        double ex_cm[4] = {0.0, 0.0, 0.0, 0.0};
        CHECK(rgsafemath_exact_gemm_cm(
                  a_cm, b_cm, 2, 3, 2, RGSAFEMATH_EXACT_GEMM_AUTO, ex_cm) == RGSAFEMATH_OK);
        CHECK(ex_cm[0] == 3.0 && ex_cm[2] == 4.0 && ex_cm[3] == 11.0);

        double res_cm[4] = {0.0, 0.0, 0.0, 0.0};
        CHECK(rgsafemath_gemm_exact_residual_cm(a_cm, b_cm, ex_cm, 2, 3, 2, res_cm)
              == RGSAFEMATH_OK);
        for (int i = 0; i < 4; ++i) {
            CHECK(res_cm[i] == 0.0);
        }

        double ruiz_cm[4] = {1.0e6, 1.0, 1.0, 1.0e-6};
        double dr[2] = {0.0, 0.0};
        double dc[2] = {0.0, 0.0};
        CHECK(rgsafemath_ruiz_equilibrate_cm(ruiz_cm, 2, 2, 32, 1.0e-12, dr, dc)
              == RGSAFEMATH_OK);
        CHECK(dr[0] > 0.0 && dr[1] > 0.0 && dc[0] > 0.0 && dc[1] > 0.0);
        ruiz_cm[1] = NAN;
        CHECK(rgsafemath_ruiz_equilibrate_cm(ruiz_cm, 2, 2, 32, 1.0e-12, dr, dc)
              == RGSAFEMATH_OK);
        for (int i = 0; i < 2; ++i) {
            CHECK(isnan(dr[i]) && isnan(dc[i]) && isnan(ruiz_cm[i]) && isnan(ruiz_cm[2 + i]));
        }

        const double rows[6] = {3.0e200, -4.0e200, 0.0, 3.0e-200, 4.0e-200, 0.0};
        double norms[2] = {0.0, 0.0};
        CHECK(rgsafemath_blue_norm2_rows(rows, 2, 3, norms) == RGSAFEMATH_OK);
        CHECK(fabs(norms[0] - 5.0e200) <= 1.0e186);
        CHECK(fabs(norms[1] - 5.0e-200) <= 1.0e-214);
        CHECK(rgsafemath_blue_norm2_rows(rows, 2, 3, (double *)rows)
              == RGSAFEMATH_ERR_INVALID_ARG);

        /* Sub-1e-154 angle chord underflow fix */
        const double ax[2] = {1.0, 0.0};
        const double ay[2] = {1.0, 1.0e-160};
        const double ang = rgsafemath_angle_rad(ax, ay, 2);
        const double ac = rgsafemath_acute_angle_rad(ax, ay, 2);
        CHECK(fabs(ang - 1.0e-160) <= 1.0e-174);
        CHECK(fabs(ac - 1.0e-160) <= 1.0e-174);

        /* Column-major goal-certified GP posterior + PCG */
        const double k_cm[4] = {2.0, 0.5, 0.5, 2.0};
        const double l_cm[4] = {1.4142135623730951, 0.3535533905932738,
                                0.0, 1.3693063937629153};
        const double b_gp_cm[4] = {1.0, -0.5, 0.8, 0.2};
        const double x_gp_cm[4] = {0.6, -0.4, 0.38, 0.01};
        const double noise[2] = {0.1, 0.1};
        const double k_star[1] = {1.2};
        double mc = 0.0, mw = 0.0, vlo = 0.0, vhi = 0.0, vw = 0.0;
        uint8_t mask = 0;
        CHECK(rgsafemath_goal_cert_gp_posterior_cm(
                  k_cm, b_gp_cm, x_gp_cm, noise, k_star, 2, 2, 1.0e-8, 1.0e-8,
                  &mc, &mw, &vlo, &vhi, &vw, &mask) == RGSAFEMATH_OK);
        CHECK(mw > 0.0 && vw >= 0.0 && vlo <= vhi);

        size_t rounds = 0, updates = 0;
        int32_t converged = 0;
        CHECK(rgsafemath_goal_cert_pcg_refine_cm(
                  k_cm, noise, l_cm, b_gp_cm, k_star, 1.0e-8, 1.0e-8, 8, 2, 2,
                  &mc, &mw, &vlo, &vhi, &vw, &rounds, &updates, &converged) == RGSAFEMATH_OK);
        CHECK(converged == 1 && mw <= 1.0e-8 && vw <= 1.0e-8);
    }

    {
        /* A = L L^T with L = [2 0; 1 2]. The NaN above the diagonal is not read. */
        const double a[4] = {4.0, NAN, 2.0, 5.0};
        rgsafemath_spd_factor *factor = NULL;
        CHECK(rgsafemath_spd_factor_new(
                  a, 2, RGSAFEMATH_ORDER_ROW_MAJOR, NULL, 0, &factor, NULL, NULL) == RGSAFEMATH_OK);
        CHECK(rgsafemath_spd_factor_dim(factor) == 2);
        CHECK(rgsafemath_spd_factor_shift(factor) == 0.0);
        double out[4];
        CHECK(rgsafemath_spd_factor_lower(factor, out, RGSAFEMATH_ORDER_ROW_MAJOR) == RGSAFEMATH_OK);
        CHECK(out[0] == 2.0 && out[1] == 0.0 && out[2] == 1.0 && out[3] == 2.0);
        CHECK(rgsafemath_spd_factor_lower(factor, out, RGSAFEMATH_ORDER_COL_MAJOR) == RGSAFEMATH_OK);
        CHECK(out[0] == 2.0 && out[1] == 1.0 && out[2] == 0.0 && out[3] == 2.0);
        CHECK(rgsafemath_spd_factor_inverse(factor, out) == RGSAFEMATH_OK);
        CHECK(out[0] == 0.3125 && out[1] == -0.125 && out[2] == -0.125 && out[3] == 0.25);
        CHECK(rgsafemath_spd_factor_log_det(factor) == 4.0 * rgsafemath_ln_certified(2.0));
        CHECK(rgsafemath_spd_factor_cond_one(factor) == 3.0625);

        const double b[2] = {8.0, 8.0};
        double x[2];
        CHECK(rgsafemath_spd_factor_forward(factor, b, x, 1, RGSAFEMATH_ORDER_COL_MAJOR) ==
              RGSAFEMATH_OK);
        CHECK(x[0] == 4.0 && x[1] == 2.0);
        CHECK(rgsafemath_spd_factor_backward(factor, x, x, 1, RGSAFEMATH_ORDER_COL_MAJOR) ==
              RGSAFEMATH_OK);
        CHECK(x[0] == 1.5 && x[1] == 1.0);
        double columns[4] = {8.0, 4.0, 8.0, 2.0};
        CHECK(rgsafemath_spd_factor_solve(
                  factor, columns, columns, 2, RGSAFEMATH_ORDER_ROW_MAJOR) == RGSAFEMATH_OK);
        CHECK(columns[0] == 1.5 && columns[1] == 1.0 && columns[2] == 1.0 && columns[3] == 0.0);
        const double infinite[2] = {INFINITY, 0.0};
        CHECK(rgsafemath_spd_factor_solve(factor, infinite, x, 1, RGSAFEMATH_ORDER_COL_MAJOR) ==
              RGSAFEMATH_ERR_INVALID_ARG);
        CHECK(rgsafemath_spd_factor_solve(factor, b, NULL, 1, RGSAFEMATH_ORDER_COL_MAJOR) ==
              RGSAFEMATH_ERR_INVALID_ARG);
        CHECK(rgsafemath_spd_factor_solve(factor, b, x, 1, 2) == RGSAFEMATH_ERR_INVALID_ARG);
        CHECK(rgsafemath_spd_factor_solve(factor, b, x, SIZE_MAX, RGSAFEMATH_ORDER_COL_MAJOR) ==
              RGSAFEMATH_ERR_SHAPE);
        rgsafemath_spd_factor_free(factor);

        /* The same factor from elsewhere, with a NaN above its diagonal. */
        const double lower[4] = {2.0, NAN, 1.0, 2.0};
        const double lower_packed[3] = {2.0, 1.0, 2.0};
        size_t column = 9;
        double value = 1.0;
        for (int packed = 0; packed < 2; ++packed) {
            factor = NULL;
            CHECK((packed ? rgsafemath_spd_factor_from_lower_packed(
                                lower_packed, 2, &factor, NULL, NULL)
                          : rgsafemath_spd_factor_from_lower(
                                lower, 2, RGSAFEMATH_ORDER_ROW_MAJOR, &factor, NULL, NULL)) ==
                  RGSAFEMATH_OK);
            CHECK(rgsafemath_spd_factor_dim(factor) == 2);
            CHECK(rgsafemath_spd_factor_solve(factor, b, x, 1, RGSAFEMATH_ORDER_COL_MAJOR) ==
                  RGSAFEMATH_OK);
            CHECK(x[0] == 1.5 && x[1] == 1.0);
            CHECK(rgsafemath_spd_factor_cond_one(factor) == 3.0625);
            /* The largest column sum is 3 and so is the largest row sum. */
            const double bound = rgsafemath_spd_factor_abs_product_bound(factor);
            CHECK(bound >= 9.0 && bound < 9.0 + 1e-14);
            rgsafemath_spd_factor_free(factor);
        }
        const double negative[4] = {2.0, 0.0, 1.0, -2.0};
        CHECK(rgsafemath_spd_factor_from_lower(
                  negative, 2, RGSAFEMATH_ORDER_ROW_MAJOR, &factor, &column, &value) ==
              RGSAFEMATH_ERR_PIVOT);
        CHECK(factor == NULL && column == 1 && value == -2.0);
        CHECK(rgsafemath_spd_factor_from_lower(
                  lower, 2, RGSAFEMATH_ORDER_COL_MAJOR, &factor, NULL, NULL) ==
              RGSAFEMATH_ERR_INVALID_ARG);
        CHECK(rgsafemath_spd_factor_from_lower(lower, 2, 2, &factor, NULL, NULL) ==
              RGSAFEMATH_ERR_INVALID_ARG);
        CHECK(rgsafemath_spd_factor_from_lower_packed(NULL, 2, &factor, NULL, NULL) ==
              RGSAFEMATH_ERR_INVALID_ARG);
        CHECK(rgsafemath_spd_factor_from_lower_packed(
                  lower_packed, SIZE_MAX, &factor, NULL, NULL) == RGSAFEMATH_ERR_SHAPE);
        CHECK(factor == NULL);
        CHECK(isnan(rgsafemath_spd_factor_abs_product_bound(NULL)));

        const double ones[4] = {1.0, 1.0, 1.0, 1.0};
        const double shifts[2] = {0.0, 3.0};
        CHECK(rgsafemath_spd_factor_new(
                  ones, 2, RGSAFEMATH_ORDER_COL_MAJOR, shifts, 1, &factor, &column, &value) ==
              RGSAFEMATH_ERR_PIVOT);
        CHECK(factor == NULL && column == 1 && value == 0.0);
        CHECK(rgsafemath_spd_factor_new(
                  ones, 2, RGSAFEMATH_ORDER_COL_MAJOR, shifts, 2, &factor, &column, &value) ==
              RGSAFEMATH_OK);
        CHECK(rgsafemath_spd_factor_shift(factor) == 3.0);
        rgsafemath_spd_factor_free(factor);
        CHECK(rgsafemath_spd_factor_new(
                  NULL, 2, RGSAFEMATH_ORDER_COL_MAJOR, NULL, 0, &factor, &column, &value) ==
              RGSAFEMATH_ERR_INVALID_ARG);
        CHECK(factor == NULL);
        CHECK(rgsafemath_spd_factor_new(
                  ones, SIZE_MAX, RGSAFEMATH_ORDER_COL_MAJOR, NULL, 0, &factor, &column, &value) ==
              RGSAFEMATH_ERR_SHAPE);
        CHECK(rgsafemath_spd_factor_new(ones, 2, 2, NULL, 0, &factor, &column, &value) ==
              RGSAFEMATH_ERR_INVALID_ARG);

        CHECK(rgsafemath_spd_factor_new(
                  NULL, 0, RGSAFEMATH_ORDER_ROW_MAJOR, NULL, 0, &factor, NULL, NULL) ==
              RGSAFEMATH_OK);
        CHECK(rgsafemath_spd_factor_log_det(factor) == 0.0);
        CHECK(rgsafemath_spd_factor_solve(factor, NULL, NULL, 3, RGSAFEMATH_ORDER_ROW_MAJOR) ==
              RGSAFEMATH_OK);
        rgsafemath_spd_factor_free(factor);
        rgsafemath_spd_factor_free(NULL);
        CHECK(rgsafemath_spd_factor_dim(NULL) == 0);
        CHECK(isnan(rgsafemath_spd_factor_log_det(NULL)));
        CHECK(rgsafemath_spd_factor_lower(NULL, out, RGSAFEMATH_ORDER_ROW_MAJOR) ==
              RGSAFEMATH_ERR_INVALID_ARG);

        int32_t proved = 9;
        CHECK(rgsafemath_proves_positive_definite(
                  a, 2, RGSAFEMATH_ORDER_ROW_MAJOR, -2.0, &proved) == RGSAFEMATH_OK);
        CHECK(proved == 1);
        CHECK(rgsafemath_proves_positive_definite(
                  ones, 2, RGSAFEMATH_ORDER_ROW_MAJOR, 0.0, &proved) == RGSAFEMATH_OK);
        CHECK(proved == 0);
        CHECK(rgsafemath_proves_positive_definite(
                  ones, 2, RGSAFEMATH_ORDER_ROW_MAJOR, 0.0, NULL) == RGSAFEMATH_ERR_INVALID_ARG);

        /* Row-major packed lower Cholesky, bordering, and packed Dot2 TRSM. */
        size_t plen = 0;
        CHECK(rgsafemath_spd_packed_len(3, &plen) == RGSAFEMATH_OK && plen == 6);
        CHECK(rgsafemath_spd_packed_len(SIZE_MAX, &plen) == RGSAFEMATH_ERR_SHAPE);
        /* L = [2 0 0; 1 2 0; -1 1 3] -> A = L L^T packed: [4; 2 5; -2 1 11]. */
        const double a3_packed[6] = {4.0, 2.0, 5.0, -2.0, 1.0, 11.0};
        rgsafemath_spd_factor *pf = NULL;
        CHECK(rgsafemath_spd_factor_new_packed(a3_packed, 2, NULL, 0, &pf, NULL, NULL) ==
              RGSAFEMATH_OK);
        const double cross[2] = {-2.0, 1.0};
        const double diag1[1] = {11.0};
        CHECK(rgsafemath_spd_factor_border(
                  pf, cross, diag1, 1, RGSAFEMATH_ORDER_ROW_MAJOR, NULL, NULL) == RGSAFEMATH_OK);
        CHECK(rgsafemath_spd_factor_dim(pf) == 3);
        double lp[6];
        CHECK(rgsafemath_spd_factor_lower_packed(pf, lp) == RGSAFEMATH_OK);
        CHECK(lp[0] == 2.0 && lp[1] == 1.0 && lp[2] == 2.0 &&
              lp[3] == -1.0 && lp[4] == 1.0 && lp[5] == 3.0);
        rgsafemath_spd_factor *pf_tail = NULL;
        CHECK(rgsafemath_spd_factor_new_packed(a3_packed, 1, NULL, 0, &pf_tail, NULL, NULL) ==
              RGSAFEMATH_OK);
        CHECK(rgsafemath_spd_factor_border_packed_tail(
                  pf_tail, a3_packed + 1, 2, NULL, NULL) == RGSAFEMATH_OK);
        double lp_tail[6];
        CHECK(rgsafemath_spd_factor_lower_packed(pf_tail, lp_tail) == RGSAFEMATH_OK);
        for (size_t i = 0; i < 6; ++i) {
            CHECK(lp_tail[i] == lp[i]);
        }
        /* Failed border leaves handle intact. */
        const double bad_tail[4] = {0.0, 0.0, 0.0, -1.0};
        size_t bad_col = 0;
        double bad_val = 0.0;
        CHECK(rgsafemath_spd_factor_border_packed_tail(
                  pf_tail, bad_tail, 1, &bad_col, &bad_val) == RGSAFEMATH_ERR_PIVOT);
        CHECK(bad_col == 3 && bad_val == -1.0 && rgsafemath_spd_factor_dim(pf_tail) == 3);

        /* Packed TRSM forward + backward matches factor solve. */
        const double b3[3] = {2.0, 6.0, 10.0};
        double x3_ref[3], x3_got[3];
        CHECK(rgsafemath_spd_factor_solve(pf, b3, x3_ref, 1, RGSAFEMATH_ORDER_COL_MAJOR) ==
              RGSAFEMATH_OK);
        CHECK(rgsafemath_packed_trsm_dot2(
                  0, lp, 3, b3, x3_got, 1, RGSAFEMATH_ORDER_COL_MAJOR) == RGSAFEMATH_OK);
        CHECK(rgsafemath_packed_trsm_dot2(
                  1, lp, 3, x3_got, x3_got, 1, RGSAFEMATH_ORDER_COL_MAJOR) == RGSAFEMATH_OK);
        for (size_t i = 0; i < 3; ++i) {
            CHECK(x3_got[i] == x3_ref[i]);
        }
        CHECK(rgsafemath_packed_trsm_dot2(
                  2, lp, 3, b3, x3_got, 1, RGSAFEMATH_ORDER_COL_MAJOR) ==
              RGSAFEMATH_ERR_INVALID_ARG);
        CHECK(rgsafemath_proves_positive_definite_packed(a3_packed, 3, 0.0, &proved) ==
                  RGSAFEMATH_OK &&
              proved == 1);
        const double floor3_ok[3] = {1.0, 1.0, 1.0};
        const double floor3_bad[3] = {1.0, 1.0, 12.0};
        const double a3_dense[9] = {4.0, 2.0, -2.0, 2.0, 5.0, 1.0, -2.0, 1.0, 11.0};
        CHECK(rgsafemath_proves_noise_floor(
                  a3_dense, 3, RGSAFEMATH_ORDER_COL_MAJOR, floor3_ok, &proved) ==
                  RGSAFEMATH_OK &&
              proved == 1);
        CHECK(rgsafemath_proves_noise_floor(
                  a3_dense, 3, RGSAFEMATH_ORDER_COL_MAJOR, floor3_bad, &proved) ==
                  RGSAFEMATH_OK &&
              proved == 0);
        CHECK(rgsafemath_proves_noise_floor(
                  a3_dense, 3, RGSAFEMATH_ORDER_COL_MAJOR, NULL, &proved) ==
              RGSAFEMATH_ERR_INVALID_ARG);
        CHECK(rgsafemath_proves_noise_floor_packed(a3_packed, 3, floor3_ok, &proved) ==
                  RGSAFEMATH_OK &&
              proved == 1);
        CHECK(rgsafemath_proves_noise_floor_packed(a3_packed, 3, floor3_bad, &proved) ==
                  RGSAFEMATH_OK &&
              proved == 0);
        rgsafemath_spd_factor_free(pf);
        rgsafemath_spd_factor_free(pf_tail);
    }

    {
        double xs[3] = {3.0, 4.0, 12.0};
        double ys[3] = {1.0, 2.0, 2.0};
        rgsafemath_walk_options_t opts;
        opts.walk = 0;
        opts.prefetch_bytes = 0;
        opts.prefetch_from_profile = 1;
        opts.parallel_threshold = 0;
        opts.chunk_elems = 4096;
        opts.l1_block_elems = 0;
        CHECK(rgsafemath_norm2_plain_walk(xs, 3, &opts) == rgsafemath_norm2_plain(xs, 3));
        opts.walk = 2;
        CHECK(rgsafemath_dot_plain_walk(xs, ys, 3, &opts) == rgsafemath_dot_plain_simd(xs, ys, 3));
        CHECK(rgsafemath_norm2_plain_unguarded3(xs) == 13.0);
        CHECK(rgsafemath_dot_plain_unguarded3(xs, ys) == 35.0);
        rgsafemath_grid_layout_t layout;
        layout.dim = 2;
        layout.order = 2;
        layout.vector = 0;
        layout.extent[0] = 4; layout.extent[1] = 4; layout.extent[2] = 1;
        layout.tile[0] = 0; layout.tile[1] = 0; layout.tile[2] = 0;
        CHECK(rgsafemath_grid_scalars(&layout) == 16);
        uint64_t idx = 0;
        uint64_t cell[3] = {0, 0, 0};
        CHECK(rgsafemath_grid_index(&layout, 3, 2, 0, &idx) == RGSAFEMATH_OK);
        CHECK(rgsafemath_grid_cell(&layout, idx, cell) == RGSAFEMATH_OK);
        CHECK(cell[0] == 3 && cell[1] == 2);
        double src[16];
        double mid[16];
        double back[16];
        for (int i = 0; i < 16; ++i) src[i] = (double)i;
        CHECK(rgsafemath_grid_from_row_major(&layout, src, 16, mid, 16) == RGSAFEMATH_OK);
        CHECK(rgsafemath_grid_to_row_major(&layout, mid, 16, back, 16) == RGSAFEMATH_OK);
        for (int i = 0; i < 16; ++i) CHECK(back[i] == src[i]);
        double st[16];
        CHECK(rgsafemath_grid_stencil(&layout, mid, st, 16, 1, 0) == RGSAFEMATH_OK);
        rgsafemath_grid_stencil_options_t sopt = rgsafemath_grid_stencil_options_default();
        double st2[16];
        for (uint32_t body = 0; body <= 10; ++body) {
            sopt.body = body;
            CHECK(rgsafemath_grid_stencil_with(&layout, mid, st2, 16, 1, &sopt) == RGSAFEMATH_OK);
            if (body != 6 && body != 7) {
                for (int i = 0; i < 16; ++i) CHECK(memcmp(&st[i], &st2[i], sizeof(double)) == 0);
            }
        }
        rgsafemath_grid_neighbors_t *nb = rgsafemath_grid_neighbors_new(&layout, 1);
        CHECK(nb != NULL);
        sopt = rgsafemath_grid_stencil_options_default();
        sopt.body = 4;
        CHECK(rgsafemath_grid_neighbors_stencil(nb, mid, st2, 16, &sopt) == RGSAFEMATH_OK);
        for (int i = 0; i < 16; ++i) CHECK(memcmp(&st[i], &st2[i], sizeof(double)) == 0);
        rgsafemath_grid_neighbors_free(nb);
        rgsafemath_grid_layout_t aos;
        aos.dim = 3;
        aos.order = 0;
        aos.vector = 1;
        aos.extent[0] = 4; aos.extent[1] = 5; aos.extent[2] = 3;
        aos.tile[0] = 0; aos.tile[1] = 0; aos.tile[2] = 0;
        CHECK(rgsafemath_grid_scalars(&aos) == 180);
        double aos_src[180];
        double aos_decode[180];
        double aos_got[180];
        for (int i = 0; i < 180; ++i) aos_src[i] = (i % 6 == 0) ? -0.0 : (double)(i % 7) - 3.0;
        rgsafemath_grid_stencil_options_t aos_opt = rgsafemath_grid_stencil_options_default();
        aos_opt.body = 0;
        CHECK(rgsafemath_grid_stencil_with(&aos, aos_src, aos_decode, 180, 1, &aos_opt) == RGSAFEMATH_OK);
        for (uint32_t body = 0; body <= 5; ++body) {
            aos_opt.body = body;
            CHECK(rgsafemath_grid_stencil_with(&aos, aos_src, aos_got, 180, 1, &aos_opt) == RGSAFEMATH_OK);
            for (int i = 0; i < 180; ++i) CHECK(memcmp(&aos_decode[i], &aos_got[i], sizeof(double)) == 0);
        }

    }

    rgsafemath_binary128_t one = {0, 0x3fff000000000000ULL};
    rgsafemath_binary128_t sum;
    CHECK(rgsafemath_binary128_add(&one, &one, &sum) == RGSAFEMATH_OK);
    CHECK(sum.lo == 0 && sum.hi == 0x4000000000000000ULL);
    rgsafemath_binary128_t tenth;
    CHECK(rgsafemath_binary128_parse("0.1", &tenth) == RGSAFEMATH_OK);
    CHECK(tenth.lo == 0x999999999999999aULL && tenth.hi == 0x3ffb999999999999ULL);
    rgsafemath_binary128_t widened;
    CHECK(rgsafemath_binary128_from_f64(0.1, &widened) == RGSAFEMATH_OK);
    CHECK(widened.lo != tenth.lo || widened.hi != tenth.hi);
    rgsafemath_binary128_t lhs[5] = {one, one, one, one, one};
    rgsafemath_binary128_t rhs[5] = {one, one, one, one, one};
    rgsafemath_binary128_t outq[5];
    CHECK(rgsafemath_binary128_add_slice(lhs, rhs, outq, 5, NULL) == RGSAFEMATH_OK);
    CHECK(outq[4].hi == 0x4000000000000000ULL);
    int64_t back = 0;
    CHECK(rgsafemath_binary128_from_i64(3, &sum) == RGSAFEMATH_OK);
    CHECK(rgsafemath_binary128_to_i64(&sum, &back) == RGSAFEMATH_OK && back == 3);
    CHECK(rgsafemath_binary128_to_i64(&tenth, &back) == RGSAFEMATH_OK && back == 0);
    char text[64];
    size_t len = 0;
    CHECK(rgsafemath_binary128_format_hex(&one, text, sizeof text, &len) == RGSAFEMATH_OK);
    CHECK(len > 0 && text[0] == '0');
    if (check_binary128_short_sqrt() != EXIT_SUCCESS) {
        return EXIT_FAILURE;
    }

    {
        /* Dense subtraction-free GTH & symmetric conductance LDL^T C ABI checks */
        double eq = rgsafemath_equilibrate_pow2(3.5e-80);
        CHECK(eq > 0.0 && (3.5e-80 * eq) >= 1.0 && (3.5e-80 * eq) < 2.0);

        double low[6] = {0.0, 2.0, 1.0, 3.0, 0.0, 4.0}; /* m=3 (p=2, c=1), col-major */
        double up[4] = {1.0, 2.0, 1.0, 1.0};           /* p=2, cols=2, out_cols=1 */
        double piv[2] = {0.0, 0.0};
        double next[2] = {0.0, 0.0};
        CHECK(rgsafemath_gth_eliminate_front(low, up, 2, 1, 2, 1, piv, next, 0.0) == RGSAFEMATH_OK);
        CHECK(piv[0] > 0.0 && piv[1] > 0.0);
        double rhs[2] = {1.0, 1.0};
        CHECK(rgsafemath_gth_solve_cm(low, 2, 3, piv, rhs, 1, 2, 0) == RGSAFEMATH_OK);
        CHECK(rhs[0] > 0.0 && rhs[1] > 0.0);
        double adj[2] = {1.0, 0.0};
        CHECK(rgsafemath_gth_solve_cm(low, 2, 3, piv, adj, 1, 2, 1) == RGSAFEMATH_OK);
        CHECK(adj[0] > 0.0 && adj[1] >= 0.0);

        double slow[6] = {0.0, 2.5, 1.0, 0.0, 0.0, 3.5};
        double sup[4] = {1.0, 2.0, 0.5, 0.5};
        double spiv[2] = {0.0, 0.0};
        double snlow[1] = {0.0};
        double snup[2] = {0.0, 0.0};
        CHECK(rgsafemath_gth_sym_eliminate_front(
                  slow, sup, 2, 1, 2, 1, spiv, snlow, snup, 0.0) == RGSAFEMATH_OK);
        CHECK(spiv[0] > 0.0 && spiv[1] > 0.0 && snlow[0] == 0.0);
        double srhs[2] = {0.5, 0.5};
        CHECK(rgsafemath_gth_sym_solve_cm(slow, 2, 3, spiv, srhs, 1, 2) == RGSAFEMATH_OK);
        CHECK(srhs[0] > 0.0 && srhs[1] > 0.0);
    }

    if (check_assignment() != EXIT_SUCCESS) {
        return EXIT_FAILURE;
    }

    printf("C11 ABI tests PASSED\n");
    return EXIT_SUCCESS;
}

static int check_assignment(void) {
    const double costs[9] = {4.0, 1.0, 3.0, 2.0, 0.0, 5.0, 3.0, 2.0, 2.0};
    size_t rows[3], columns[3], count = 99, index = 99;
    double total = -1.0, row_duals[3], column_duals[3];
    int32_t unique = 7, solver = 7, certified = 7;
    CHECK(rgsafemath_solve_assignment(
              costs, 3, 3, NULL, rows, columns, 3, &count, &total, &unique, &solver, row_duals,
              column_duals, &certified, &index) == RGSAFEMATH_OK);
    CHECK(count == 3 && rows[0] == 0 && rows[1] == 1 && rows[2] == 2);
    CHECK(columns[0] == 1 && columns[1] == 0 && columns[2] == 2);
    CHECK(total == 5.0 && unique == -1 && solver == 1 && certified == 0);

    const double wide[6] = {1.0, 2.0, 3.0, 4.0, 0.0, 5.0};
    rgsafemath_assignment_config_t paths = {
        RGSAFEMATH_ASSIGN_MINIMIZE, RGSAFEMATH_ASSIGN_SHORTEST_PATHS, 1,
        RGSAFEMATH_ASSIGN_UNIQUENESS, RGSAFEMATH_ASSIGN_REJECT, RGSAFEMATH_ASSIGN_REFUSE,
        RGSAFEMATH_ASSIGN_REPAIR,
    };
    CHECK(rgsafemath_solve_assignment(
              wide, 2, 3, &paths, rows, columns, 3, &count, &total, &unique, &solver, NULL, NULL,
              &certified, NULL) == RGSAFEMATH_OK);
    CHECK(count == 2 && columns[0] == 0 && columns[1] == 1 && total == 1.0);
    CHECK(unique == 1 && solver == 2);
    double row_pad[3] = {42.0, 42.0, 42.0};
    double column_pad[4] = {42.0, 42.0, 42.0, 42.0};
    paths.detail = RGSAFEMATH_ASSIGN_CERTIFICATE;
    CHECK(rgsafemath_solve_assignment(
              wide, 2, 3, &paths, rows, columns, 2, &count, &total, &unique, &solver, row_pad,
              column_pad, &certified, NULL) == RGSAFEMATH_OK);
    CHECK(certified == 1 && row_pad[0] == 1.0 && row_pad[1] == 0.0 && row_pad[2] == 42.0);
    CHECK(column_pad[0] == 0.0 && column_pad[1] == 0.0 && column_pad[2] == 0.0);
    CHECK(column_pad[3] == 42.0);
    paths.detail = RGSAFEMATH_ASSIGN_UNIQUENESS;

    const double high[4] = {1.0, 5.0, 4.0, 2.0};
    rgsafemath_assignment_config_t maximize = {
        RGSAFEMATH_ASSIGN_MAXIMIZE, RGSAFEMATH_ASSIGN_KUHN_MUNKRES, 98,
        RGSAFEMATH_ASSIGN_MATCHING, RGSAFEMATH_ASSIGN_REJECT, RGSAFEMATH_ASSIGN_FALLBACK,
        RGSAFEMATH_ASSIGN_REPAIR,
    };
    CHECK(rgsafemath_solve_assignment(
              high, 2, 2, &maximize, rows, columns, 2, &count, &total, NULL, &solver, NULL, NULL,
              NULL, NULL) == RGSAFEMATH_OK);
    CHECK(columns[0] == 1 && columns[1] == 0 && total == 9.0 && solver == 1);

    const double blocked[4] = {INFINITY, 1.0, 2.0, INFINITY};
    rgsafemath_assignment_config_t forbid = {
        RGSAFEMATH_ASSIGN_MINIMIZE, RGSAFEMATH_ASSIGN_CROSSOVER, 1,
        RGSAFEMATH_ASSIGN_CERTIFICATE, RGSAFEMATH_ASSIGN_FORBID, RGSAFEMATH_ASSIGN_FALLBACK,
        RGSAFEMATH_ASSIGN_REPAIR,
    };
    CHECK(rgsafemath_solve_assignment(
              blocked, 2, 2, &forbid, rows, columns, 2, &count, &total, &unique, &solver,
              row_duals, column_duals, &certified, &index) == RGSAFEMATH_OK);
    CHECK(columns[0] == 1 && columns[1] == 0 && total == 3.0 && unique == 1 && solver == 2);
    CHECK(certified == 1);

    const double tied[4] = {1.0, 1.0, 1.0, 1.0};
    CHECK(rgsafemath_solve_assignment(
              tied, 2, 2, &forbid, rows, columns, 2, &count, &total, &unique, &solver, row_duals,
              column_duals, &certified, NULL) == RGSAFEMATH_OK);
    CHECK(total == 2.0 && unique == 0 && certified == 0);

    index = 77;
    CHECK(rgsafemath_solve_assignment(
              NULL, 2, 2, NULL, rows, columns, 2, &count, &total, NULL, NULL, NULL, NULL, NULL,
              &index) == RGSAFEMATH_ERR_INVALID_ARG);
    CHECK(index == 77);
    CHECK(rgsafemath_solve_assignment(
              costs, 3, 3, NULL, rows, columns, 2, &count, &total, NULL, NULL, NULL, NULL, NULL,
              NULL) == RGSAFEMATH_ERR_SHAPE);
    const double bad[4] = {1.0, NAN, 2.0, 3.0};
    CHECK(rgsafemath_solve_assignment(
              bad, 2, 2, NULL, rows, columns, 2, &count, &total, NULL, NULL, NULL, NULL, NULL,
              &index) == RGSAFEMATH_ERR_INVALID_ARG);
    CHECK(index == 1);
    rgsafemath_assignment_config_t square = {
        RGSAFEMATH_ASSIGN_MINIMIZE, RGSAFEMATH_ASSIGN_KUHN_MUNKRES, 98,
        RGSAFEMATH_ASSIGN_MATCHING, RGSAFEMATH_ASSIGN_REJECT, RGSAFEMATH_ASSIGN_REFUSE,
        RGSAFEMATH_ASSIGN_REPAIR,
    };
    index = 77;
    CHECK(rgsafemath_solve_assignment(
              wide, 2, 3, &square, rows, columns, 2, &count, &total, NULL, NULL, NULL, NULL, NULL,
              &index) == RGSAFEMATH_ERR_INVALID_ARG);
    CHECK(index == 77);
    CHECK(rgsafemath_solve_assignment(
              NULL, 0, 3, &square, rows, columns, 0, &count, &total, NULL, &solver, NULL, NULL,
              NULL, NULL) == RGSAFEMATH_OK);
    CHECK(count == 0 && total == 0.0 && solver == 1);
    rgsafemath_assignment_config_t zeroed;
    memset(&zeroed, 0, sizeof zeroed);
    CHECK(rgsafemath_solve_assignment(
              costs, 3, 3, &zeroed, rows, columns, 3, &count, &total, &unique, &solver, NULL, NULL,
              &certified, NULL) == RGSAFEMATH_OK);
    CHECK(columns[0] == 1 && columns[1] == 0 && columns[2] == 2 && total == 5.0);
    CHECK(unique == -1 && solver == 1 && certified == 0);
    double untouched = 4.0;
    int32_t certified_empty = 7;
    CHECK(rgsafemath_solve_assignment(
              NULL, 0, (size_t)1 << (sizeof(size_t) * 8 - 4), &zeroed, NULL, NULL, 0, &count, &total,
              NULL, &solver, NULL,
              &untouched, &certified_empty, NULL) == RGSAFEMATH_OK);
    CHECK(count == 0 && total == 0.0 && solver == 1 && certified_empty == 0 && untouched == 4.0);
    double sentinel[16];
    for (size_t index = 0; index < 16; ++index) {
        sentinel[index] = (double)(index % 7);
    }
    sentinel[0] = 1.0e100;
    size_t wide_rows[4], wide_columns[4];
    zeroed.guard = RGSAFEMATH_ASSIGN_PRESERVE;
    CHECK(rgsafemath_solve_assignment(
              sentinel, 4, 4, &zeroed, wide_rows, wide_columns, 4, &count, &total, NULL, &solver,
              NULL, NULL, NULL, NULL) == RGSAFEMATH_OK);
    CHECK(wide_columns[0] == 3 && wide_columns[1] == 2 && total == 16.0 && solver == 1);
    zeroed.guard = RGSAFEMATH_ASSIGN_REPAIR;
    CHECK(rgsafemath_solve_assignment(
              sentinel, 4, 4, &zeroed, wide_rows, wide_columns, 4, &count, &total, NULL, &solver,
              NULL, NULL, NULL, NULL) == RGSAFEMATH_OK);
    CHECK(wide_columns[0] == 1 && wide_columns[1] == 3 && total == 2.0 && solver == 2);
    const double huge[4] = {1e308, 1e308, 1e308, 1e308};
    CHECK(rgsafemath_solve_assignment(
              huge, 2, 2, NULL, rows, columns, 2, &count, &total, NULL, NULL, NULL, NULL, NULL,
              NULL) == RGSAFEMATH_OK);
    CHECK(count == 2 && columns[0] == 1 && columns[1] == 0 && isinf(total));
    const double stalled[4] = {1e308, -1e308, 1e308, -1e308};
    rgsafemath_assignment_config_t refuse_walk = {
        RGSAFEMATH_ASSIGN_MINIMIZE, RGSAFEMATH_ASSIGN_KUHN_MUNKRES, 98,
        RGSAFEMATH_ASSIGN_MATCHING, RGSAFEMATH_ASSIGN_REJECT, RGSAFEMATH_ASSIGN_REFUSE,
        RGSAFEMATH_ASSIGN_REPAIR,
    };
    CHECK(rgsafemath_solve_assignment(
              stalled, 2, 2, &refuse_walk, rows, columns, 2, &count, &total, NULL, NULL, NULL,
              NULL, NULL, NULL) == RGSAFEMATH_ERR_NOT_CONVERGED);
    refuse_walk.stall = RGSAFEMATH_ASSIGN_FALLBACK;
    CHECK(rgsafemath_solve_assignment(
              stalled, 2, 2, &refuse_walk, rows, columns, 2, &count, &total, NULL, NULL, NULL,
              NULL, NULL, NULL) == RGSAFEMATH_ERR_RANGE);
    const double none[4] = {INFINITY, INFINITY, INFINITY, INFINITY};
    CHECK(rgsafemath_solve_assignment(
              none, 2, 2, &forbid, rows, columns, 2, &count, &total, NULL, NULL, NULL, NULL, NULL,
              NULL) == RGSAFEMATH_ERR_PIVOT);
    square.solver = 9;
    index = 77;
    CHECK(rgsafemath_solve_assignment(
              costs, 3, 3, &square, rows, columns, 3, &count, &total, NULL, NULL, NULL, NULL, NULL,
              &index) == RGSAFEMATH_ERR_INVALID_ARG);
    CHECK(index == 77);
    return EXIT_SUCCESS;
}
