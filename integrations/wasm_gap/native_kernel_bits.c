/* MIT License -- Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org> */
/* Native rgsafemath bits for the same inputs the wasm handlers run. */
#include "rgsafemath.h"
#include "kernel_cases.h"

#include <stdint.h>
#include <stdio.h>
#include <string.h>

static void print_hex(const char *name, const double *values, size_t n) {
    printf("%s", name);
    for (size_t i = 0; i < n; ++i) {
        uint64_t bits = 0;
        memcpy(&bits, &values[i], sizeof(bits));
        printf(" %016llx", (unsigned long long)bits);
    }
    printf("\n");
}

static void print_one(const char *name, double value) {
    print_hex(name, &value, 1);
}

static void rows_of(const char *name, const double *data, size_t rows, size_t width,
                    double (*reduce)(const double *, size_t)) {
    double out[8];
    if (rows > 8) {
        fprintf(stderr, "row buffer is too small\n");
        return;
    }
    for (size_t i = 0; i < rows; ++i) {
        out[i] = reduce(data + i * width, width);
    }
    print_hex(name, out, rows);
}

static double sum2_row(const double *data, size_t n) { return rgsafemath_sum2(data, n); }
static double repro_row(const double *data, size_t n) { return rgsafemath_repro_sum(data, n); }
static double lse_row(const double *data, size_t n) {
    return rgsafemath_log_sum_exp_certified(data, n);
}

/* The reductions of a 2 by 3 input along its first axis. */
static int print_cols(void) {
    double turned[6];
    double sums[3];
    double means[3];
    double turned_out[6];
    double out[6];
    for (size_t i = 0; i < 6; ++i) {
        turned[i % 3 * 2 + i / 3] = k_row[i];
    }
    if (rgsafemath_sum2_rows(turned, 3, 2, sums) != RGSAFEMATH_OK ||
        rgsafemath_mean2_rows(turned, 3, 2, means) != RGSAFEMATH_OK) {
        return 1;
    }
    print_hex("sum2_cols", sums, 3);
    print_hex("mean2_cols", means, 3);
    for (size_t i = 0; i < 6; ++i) {
        turned[i % 3 * 2 + i / 3] = k_lse_rows[i];
    }
    if (rgsafemath_log_softmax_rows(turned, 3, 2, turned_out) != RGSAFEMATH_OK) {
        return 1;
    }
    for (size_t i = 0; i < 6; ++i) {
        out[i] = turned_out[i % 3 * 2 + i / 3];
    }
    print_hex("log_softmax_cols", out, 6);
    return 0;
}

int main(void) {
    double erfcx[3];
    double deriv[3];
    double lambert[2];
    double product[4];
    double bounds[4];
    double residual[4];
    double dot_row[2];
    double repro_dot_row[2];
    const double zeros[6] = {0.0};
    double widened[3];

    print_one("sum2", rgsafemath_sum2(k_cancel, 3));
    print_one("sum2_overflow", rgsafemath_sum2(k_overflow, 2));
    print_one("repro_sum", rgsafemath_repro_sum(k_cancel, 3));
    rows_of("sum2_rows", k_row, 2, 3, sum2_row);
    rows_of("repro_sum_rows", k_row, 2, 3, repro_row);
    for (size_t i = 0; i < 2; ++i) {
        dot_row[i] = rgsafemath_dot2(k_row + i * 3, k_row_b + i * 3, 3);
        repro_dot_row[i] = rgsafemath_repro_dot(k_row + i * 3, k_row_b + i * 3, 3);
    }
    print_hex("dot2_rows", dot_row, 2);
    print_hex("repro_dot_rows", repro_dot_row, 2);
    if (rgsafemath_erfcx_slice(k_erfcx, erfcx, 3) != RGSAFEMATH_OK) {
        fprintf(stderr, "erfcx_slice failed\n");
        return 1;
    }
    print_hex("erfcx", erfcx, 3);
    if (rgsafemath_erfcx_deriv_slice(k_erfcx, erfcx, deriv, 3) != RGSAFEMATH_OK) {
        fprintf(stderr, "erfcx_deriv_slice failed\n");
        return 1;
    }
    print_hex("erfcx_deriv", deriv, 3);
    for (size_t i = 0; i < 2; ++i) {
        lambert[i] = rgsafemath_lambert_w0_certified(k_lambert[i]);
    }
    print_hex("lambert_w0", lambert, 2);
    print_one("log_sum_exp", rgsafemath_log_sum_exp_certified(k_lse, 3));
    rows_of("log_sum_exp_rows", k_lse_rows, 2, 3, lse_row);
    if (rgsafemath_ozaki2_gemm(k_A, k_B, 2, 2, 2, product, bounds) != RGSAFEMATH_OK) {
        fprintf(stderr, "ozaki2_gemm failed\n");
        return 1;
    }
    print_hex("ozaki2", product, 4);
    print_hex("ozaki2_batch", product, 4);
    if (rgsafemath_gemm_exact_residual(k_A, k_B, k_C, 2, 2, 2, residual) != RGSAFEMATH_OK) {
        fprintf(stderr, "gemm_exact_residual failed\n");
        return 1;
    }
    print_hex("gemm_residual", residual, 4);
    print_one("sum2_bf16", rgsafemath_sum_bf16(k_bf16_one_one, 2));
    if (print_cols() != 0) {
        fprintf(stderr, "column reductions failed\n");
        return 1;
    }
    print_one("mean2_by", rgsafemath_mean2_by(k_row, 6, 4.0));
    for (size_t i = 0; i < 3; ++i) {
        widened[i] = k_f32[i];
    }
    print_hex("as_float64", widened, 3);
    rows_of("sum2_zero_rows", zeros, 2, 3, sum2_row);
    print_hex("as_float64_zero", zeros, 6);
    print_one("dot2", rgsafemath_dot2(k_row, k_row_b, 6));
    print_one("repro_dot", rgsafemath_repro_dot(k_row, k_row_b, 6));
    return 0;
}
