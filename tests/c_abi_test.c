/* MIT License -- Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org> */
#include "rgsafemath.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>

#define CHECK(cond)                                                              \
    do {                                                                         \
        if (!(cond)) {                                                           \
            fprintf(stderr, "CHECK failed at %s:%d: %s\n", __FILE__, __LINE__,   \
                    #cond);                                                      \
            return EXIT_FAILURE;                                                 \
        }                                                                        \
    } while (0)

int main(void) {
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
    CHECK(fabs(rgsafemath_ln1p_certified(1e-12) - 1e-12) < 1e-23);
    CHECK(fabs(rgsafemath_exp_certified(1.0) - exp(1.0)) < 1e-15);
    CHECK(fabs(rgsafemath_expm1_certified(1e-12) - 1e-12) < 1e-23);
    CHECK(fabs(rgsafemath_atan_certified(1.0) - atan(1.0)) < 1e-15);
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

    /* Kahan / SIAM primitives */
    const double nrm_xy[2] = {3.0, 4.0};
    CHECK(fabs(rgsafemath_blue_norm2(nrm_xy, 2) - 5.0) < 1e-15);

    const double axis_x[2] = {1.0, 0.0};
    const double axis_y[2] = {0.0, 1.0};
    CHECK(fabs(rgsafemath_angle_rad(axis_x, axis_y, 2) - acos(-1.0) * 0.5) < 1e-14);
    const double theta = 1.0e-12;
    const double tiny_x[3] = {1.0, 0.0, 0.0};
    const double tiny_y[3] = {1.0, theta, 0.0};
    const double tiny_ang = rgsafemath_angle_rad(tiny_x, tiny_y, 3);
    CHECK(fabs((tiny_ang - theta) / theta) < 1e-12);

    const double a_small = 1.0e-12;
    CHECK(fabs(rgsafemath_log1mexp(a_small) - (log(a_small) - 0.5 * a_small)) < 1e-14);
    CHECK(fabs(rgsafemath_log_sinh_positive(1000.0) - (1000.0 - log(2.0))) < 1e-12);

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

    printf("C11 ABI tests PASSED\n");
    return EXIT_SUCCESS;
}
