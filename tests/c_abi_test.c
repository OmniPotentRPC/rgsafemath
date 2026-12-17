/* MIT License — Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org> */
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

    printf("C11 ABI tests PASSED\n");
    return EXIT_SUCCESS;
}
