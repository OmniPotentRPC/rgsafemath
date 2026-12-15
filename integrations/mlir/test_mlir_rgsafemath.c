/* MIT License — Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>
 *
 * Host C11 driver invoking compiled MLIR object code (lowered via mlir-opt ->
 * mlir-translate -> llc) linked directly against librgsafemath.a.
 */
#include "rgsafemath.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>

extern double mlir_naive_erfcx(double x);
extern double mlir_certified_tunneling_rate(double x, double z);
extern double mlir_naive_sum(
    double *alloc, double *aligned, int64_t offset, int64_t size, int64_t stride, int64_t n);
extern double mlir_certified_reduce_pack(const double *x, const double *y, int64_t n);

int main(void) {
    const double x_hi = 30.0;
    const double z = 1.0;
    double naive_ex = mlir_naive_erfcx(x_hi);
    double cert_rate = mlir_certified_tunneling_rate(x_hi, z);
    double ref_rate = rgsafemath_erfcx_certified(x_hi) + rgsafemath_lambert_w0_certified(z);

    double xs[6] = {1.0e16, 1.0, 2.0, -1.0e16, 0.5, 0.25};
    double ys[6] = {1.0, 2.0, 3.0, 1.0, 4.0, 8.0};
    double naive_s = mlir_naive_sum(xs, xs, 0, 6, 1, 6);
    double pack_out = mlir_certified_reduce_pack(xs, ys, 6);
    double ref_pack =
        rgsafemath_repro_sum(xs, 6) +
        rgsafemath_dot2(xs, ys, 6) +
        rgsafemath_log_sum_exp_certified(ys, 6);

    int ok = isnan(naive_ex) &&
             fabs(cert_rate - ref_rate) == 0.0 &&
             fabs(naive_s - 3.75) >= 0.5 &&
             fabs(pack_out - ref_pack) == 0.0;

    printf(
        "{\"mlir_ok\": %s, \"x_hi\": %.1f, \"mlir_naive_erfcx_is_nan\": %s, "
        "\"mlir_cert_rate\": %.17g, \"mlir_naive_sum\": %.17g, \"exact_sum\": 3.75, "
        "\"mlir_cert_pack\": %.17g, \"bit_exact_match\": %s}\n",
        ok ? "true" : "false",
        x_hi,
        isnan(naive_ex) ? "true" : "false",
        cert_rate,
        naive_s,
        pack_out,
        (cert_rate == ref_rate && pack_out == ref_pack) ? "true" : "false");

    return ok ? 0 : 1;
}
