/* MIT License -- Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org> */
#include "rgsafemath.h"
#include "rgsafemath_enzyme.h"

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

    /* Derivative rule of rgsafemath_enzyme.h against 20-digit values. The tolerance grows
       with x up to the series at x = 10, because 2*x*erfcx(x) and 2/sqrt(pi) cancel. */
    {
        static const struct {
            double x, want, tol;
        } rule[] = {
            {-2.0, -436.89199672700740222, 4e-16},
            {0.0, -1.1283791670955125739, 4e-16},
            {1.0, -0.27321201478389856507, 1e-15},
            {3.0, -0.054372260007172871380, 5e-15},
            {9.75, -0.0058436614816109767572, 3e-14},
            {10.0, -0.0055593122190608567458, 4e-16},
            {12.5, -0.0035766920698145527735, 4e-16},
            {1000.0, -5.6418873726549666885e-7, 4e-16},
            {9999.0, -5.6430242992618085963e-9, 4e-16},
            {1.0e6, -5.6418958354691000257e-13, 4e-16},
        };
        for (size_t i = 0; i < sizeof rule / sizeof rule[0]; ++i) {
            CHECK(fabs(rgsafemath_erfcx_deriv(rule[i].x) / rule[i].want - 1.0) <= rule[i].tol);
        }
        CHECK(rgsafemath_erfcx_deriv(-30.0) == -INFINITY);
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
    CHECK(erfcx_slope[0] == rgsafemath_erfcx_deriv(1.0));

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
    CHECK(rgsafemath_ln_beta_certified(2.0, 3.0) == -log(12.0));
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
        const double row[4] = {4.0, 99.0, 2.0, 5.0};
        const double col[4] = {4.0, 2.0, 99.0, 5.0};
        rgsafemath_spd_factor *factor = NULL;
        size_t pivot = 9;
        double value = 1.0;
        double bound = 1.0;
        double cond = 0.0;
        CHECK(rgsafemath_spd_factor_new(
                  NULL, 2, RGSAFEMATH_ORDER_ROW_MAJOR, &factor, &pivot, &value, &bound) ==
              RGSAFEMATH_ERR_INVALID_ARG);
        CHECK(rgsafemath_spd_factor_new(
                  row, -1, RGSAFEMATH_ORDER_ROW_MAJOR, &factor, &pivot, &value, &bound) ==
              RGSAFEMATH_ERR_INVALID_ARG);
        CHECK(rgsafemath_spd_factor_new(
                  row, PTRDIFF_MAX, RGSAFEMATH_ORDER_ROW_MAJOR, &factor, &pivot, &value, &bound) ==
              RGSAFEMATH_ERR_SHAPE);
        CHECK(rgsafemath_spd_factor_new(
                  row, 2, 7, &factor, &pivot, &value, &bound) == RGSAFEMATH_ERR_INVALID_ARG);
        CHECK(rgsafemath_spd_factor_new(
                  row, 2, RGSAFEMATH_ORDER_ROW_MAJOR, NULL, &pivot, &value, &bound) ==
              RGSAFEMATH_ERR_INVALID_ARG);
        CHECK(rgsafemath_spd_factor_new(
                  (const double *)((uintptr_t)row + 1), 2, RGSAFEMATH_ORDER_ROW_MAJOR, &factor,
                  &pivot, &value, &bound) == RGSAFEMATH_ERR_INVALID_ARG);

        CHECK(rgsafemath_spd_factor_new(
                  row, 2, RGSAFEMATH_ORDER_ROW_MAJOR, &factor, &pivot, &value, &bound) ==
              RGSAFEMATH_OK);
        CHECK(factor != NULL);
        CHECK(rgsafemath_spd_factor_dim(factor) == 2);
        CHECK(rgsafemath_spd_factor_order(factor) == RGSAFEMATH_ORDER_ROW_MAJOR);
        CHECK(rgsafemath_spd_factor_shift(factor) == 0.0);
        CHECK(rgsafemath_spd_factor_dim(NULL) == 0);
        CHECK(rgsafemath_spd_factor_order(NULL) == -1);
        CHECK(isnan(rgsafemath_spd_factor_shift(NULL)));
        double lower[4];
        CHECK(rgsafemath_spd_factor_lower(factor, lower) == RGSAFEMATH_OK);
        CHECK(lower[0] == 2.0 && lower[1] == 0.0 && lower[2] == 1.0 && lower[3] == 2.0);
        CHECK(rgsafemath_spd_factor_lower(factor, NULL) == RGSAFEMATH_ERR_INVALID_ARG);
        int32_t present = 1;
        CHECK(rgsafemath_spd_factor_scale(factor, NULL, &present) == RGSAFEMATH_OK);
        CHECK(present == 0);
        double rhs[4] = {4.0, 2.0, 2.0, 5.0};
        double image[4];
        CHECK(rgsafemath_spd_factor_forward(
                  factor, rhs, image, 2, RGSAFEMATH_ORDER_ROW_MAJOR) == RGSAFEMATH_OK);
        CHECK(image[0] == 2.0 && image[1] == 1.0 && image[2] == 0.0 && image[3] == 2.0);
        double solved[4];
        CHECK(rgsafemath_spd_factor_backward(
                  factor, image, solved, 2, RGSAFEMATH_ORDER_ROW_MAJOR) == RGSAFEMATH_OK);
        CHECK(solved[0] == 1.0 && solved[1] == 0.0 && solved[2] == 0.0 && solved[3] == 1.0);
        CHECK(rgsafemath_spd_factor_solve(
                  factor, rhs, solved, 2, RGSAFEMATH_ORDER_ROW_MAJOR) == RGSAFEMATH_OK);
        CHECK(solved[0] == 1.0 && solved[1] == 0.0 && solved[2] == 0.0 && solved[3] == 1.0);
        CHECK(rgsafemath_spd_factor_forward(factor, NULL, image, 2, RGSAFEMATH_ORDER_ROW_MAJOR) ==
              RGSAFEMATH_ERR_INVALID_ARG);
        CHECK(rgsafemath_spd_factor_forward(factor, rhs, image, -1, RGSAFEMATH_ORDER_ROW_MAJOR) ==
              RGSAFEMATH_ERR_INVALID_ARG);
        CHECK(rgsafemath_spd_factor_solve(factor, rhs, solved, PTRDIFF_MAX, RGSAFEMATH_ORDER_ROW_MAJOR) ==
              RGSAFEMATH_ERR_SHAPE);
        double inv[4];
        CHECK(rgsafemath_spd_factor_inverse(factor, inv, RGSAFEMATH_ORDER_ROW_MAJOR) == RGSAFEMATH_OK);
        CHECK(inv[0] == 0.3125 && inv[1] == -0.125 && inv[2] == -0.125 && inv[3] == 0.25);
        int32_t proved = 0;
        CHECK(rgsafemath_spd_factor_proved(factor, &proved) == RGSAFEMATH_OK);
        CHECK(proved == 1);
        CHECK(rgsafemath_spd_factor_proved(factor, NULL) == RGSAFEMATH_ERR_INVALID_ARG);
        CHECK(rgsafemath_spd_factor_cond_one(factor, &cond) == RGSAFEMATH_OK);
        CHECK(cond == 3.0625);
        CHECK(rgsafemath_spd_factor_cond_one(factor, NULL) == RGSAFEMATH_ERR_INVALID_ARG);
        double lambda = 1.0;
        present = 1;
        CHECK(rgsafemath_spd_factor_lambda_min_lower(factor, &lambda, &present) == RGSAFEMATH_OK);
        CHECK(present == 0);
        CHECK(isfinite(rgsafemath_spd_factor_log_det(factor)));
        rgsafemath_spd_factor_free(factor);

        CHECK(rgsafemath_spd_factor_new(
                  col, 2, RGSAFEMATH_ORDER_COL_MAJOR, &factor, &pivot, &value, &bound) ==
              RGSAFEMATH_OK);
        CHECK(rgsafemath_spd_factor_order(factor) == RGSAFEMATH_ORDER_COL_MAJOR);
        CHECK(rgsafemath_spd_factor_lower(factor, lower) == RGSAFEMATH_OK);
        CHECK(lower[0] == 2.0 && lower[1] == 1.0 && lower[2] == 0.0 && lower[3] == 2.0);
        CHECK(rgsafemath_spd_factor_forward(
                  factor, rhs, image, 2, RGSAFEMATH_ORDER_COL_MAJOR) == RGSAFEMATH_OK);
        CHECK(image[0] == 2.0 && image[1] == 0.0 && image[2] == 1.0 && image[3] == 2.0);
        CHECK(rgsafemath_spd_factor_backward(
                  factor, image, solved, 2, RGSAFEMATH_ORDER_COL_MAJOR) == RGSAFEMATH_OK);
        CHECK(solved[0] == 1.0 && solved[1] == 0.0 && solved[2] == 0.0 && solved[3] == 1.0);
        CHECK(rgsafemath_spd_factor_inverse(factor, inv, RGSAFEMATH_ORDER_COL_MAJOR) == RGSAFEMATH_OK);
        CHECK(inv[0] == 0.3125 && inv[1] == -0.125 && inv[2] == -0.125 && inv[3] == 0.25);
        rgsafemath_spd_factor_free(factor);

        const double semi[4] = {1.0, 1.0, 1.0, 1.0};
        factor = (rgsafemath_spd_factor *)(uintptr_t)1;
        CHECK(rgsafemath_spd_factor_new(
                  semi, 2, RGSAFEMATH_ORDER_ROW_MAJOR, &factor, &pivot, &value, &bound) ==
              RGSAFEMATH_ERR_PIVOT);
        CHECK(factor == NULL);
        CHECK(pivot == 1 && value == 0.0 && bound == 0.0);
        factor = (rgsafemath_spd_factor *)(uintptr_t)1;
        CHECK(rgsafemath_spd_factor_new(
                  semi, 2, RGSAFEMATH_ORDER_COL_MAJOR, &factor, &pivot, &value, &bound) ==
              RGSAFEMATH_ERR_PIVOT);
        CHECK(factor == NULL && pivot == 1);

        const double one = 1.0;
        CHECK(rgsafemath_spd_factor_new_shift(
                  &one, 1, RGSAFEMATH_ORDER_ROW_MAJOR, 3.0, &factor, &pivot, &value, &bound) ==
              RGSAFEMATH_OK);
        CHECK(rgsafemath_spd_factor_shift(factor) == 3.0);
        CHECK(rgsafemath_spd_factor_lower(factor, lower) == RGSAFEMATH_OK);
        CHECK(lower[0] == 2.0);
        rgsafemath_spd_factor_free(factor);

        const double zero = 0.0;
        const double shifts[3] = {0.0, -1.0, 4.0};
        double used = -1.0;
        CHECK(rgsafemath_spd_factor_new_shifts(
                  &zero, 1, RGSAFEMATH_ORDER_COL_MAJOR, shifts, 3, &factor, &used, &pivot, &value,
                  &bound) == RGSAFEMATH_OK);
        CHECK(used == 4.0);
        double root = 0.0;
        CHECK(rgsafemath_spd_factor_lower(factor, &root) == RGSAFEMATH_OK);
        CHECK(root == 2.0);
        present = 0;
        lambda = 0.0;
        CHECK(rgsafemath_spd_factor_lambda_min_lower(factor, &lambda, &present) == RGSAFEMATH_OK);
        CHECK(present == 1 && lambda == 4.0);
        rgsafemath_spd_factor_free(factor);
        CHECK(rgsafemath_spd_factor_new_shifts(
                  &zero, 1, RGSAFEMATH_ORDER_ROW_MAJOR, shifts, 0, &factor, &used, &pivot, &value,
                  &bound) == RGSAFEMATH_ERR_SHAPE);
        CHECK(rgsafemath_spd_factor_new_shifts(
                  &zero, 1, RGSAFEMATH_ORDER_ROW_MAJOR, NULL, 2, &factor, &used, &pivot, &value,
                  &bound) == RGSAFEMATH_ERR_INVALID_ARG);
        CHECK(rgsafemath_spd_factor_new_shifts(
                  &zero, 1, RGSAFEMATH_ORDER_ROW_MAJOR, shifts, -3, &factor, &used, &pivot, &value,
                  &bound) == RGSAFEMATH_ERR_INVALID_ARG);

        double into_row[4] = {4.0, 99.0, 2.0, 5.0};
        CHECK(rgsafemath_spd_factor_new_into(
                  into_row, 2, RGSAFEMATH_ORDER_ROW_MAJOR, &factor, &pivot, &value, &bound) ==
              RGSAFEMATH_OK);
        CHECK(into_row[0] == 2.0 && into_row[1] == 0.0 && into_row[2] == 1.0 && into_row[3] == 2.0);
        rgsafemath_spd_factor_free(factor);
        double into_col[4] = {4.0, 2.0, 77.0, 5.0};
        CHECK(rgsafemath_spd_factor_new_into(
                  into_col, 2, RGSAFEMATH_ORDER_COL_MAJOR, &factor, &pivot, &value, &bound) ==
              RGSAFEMATH_OK);
        CHECK(into_col[0] == 2.0 && into_col[1] == 1.0 && into_col[2] == 0.0 && into_col[3] == 2.0);
        rgsafemath_spd_factor_free(factor);

        const double diag[4] = {1.0, 0.0, 0.0, 4.0};
        CHECK(rgsafemath_spd_factor_new_equilibrated(
                  diag, 2, RGSAFEMATH_ORDER_ROW_MAJOR, 0.0, 8, 1.0e-12, &factor, &pivot, &value,
                  &bound) == RGSAFEMATH_OK);
        double scale[2];
        present = 0;
        CHECK(rgsafemath_spd_factor_scale(factor, scale, &present) == RGSAFEMATH_OK);
        CHECK(present == 1 && scale[0] > 0.0 && scale[1] > 0.0);
        rgsafemath_spd_factor_free(factor);
        CHECK(rgsafemath_spd_factor_new_equilibrated(
                  diag, 2, RGSAFEMATH_ORDER_ROW_MAJOR, 0.0, -1, 1.0e-12, &factor, &pivot, &value,
                  &bound) == RGSAFEMATH_ERR_INVALID_ARG);

        CHECK(rgsafemath_spd_factor_new(
                  NULL, 0, RGSAFEMATH_ORDER_ROW_MAJOR, &factor, &pivot, &value, &bound) ==
              RGSAFEMATH_OK);
        CHECK(rgsafemath_spd_factor_log_det(factor) == 0.0);
        CHECK(rgsafemath_spd_factor_cond_one(factor, &cond) == RGSAFEMATH_ERR_SHAPE);
        CHECK(rgsafemath_spd_factor_forward(
                  factor, NULL, NULL, 0, RGSAFEMATH_ORDER_COL_MAJOR) == RGSAFEMATH_OK);
        rgsafemath_spd_factor_free(factor);
        rgsafemath_spd_factor_free(NULL);
    }

    printf("C11 ABI tests PASSED\n");
    return EXIT_SUCCESS;
}
