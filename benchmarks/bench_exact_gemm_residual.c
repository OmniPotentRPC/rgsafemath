/* Standalone timing for the exact residual and selectable exact GEMM backends.
 * Every time is the median of seven calls after an untimed one. RAYON_NUM_THREADS sets the
 * number of threads and goes into the output.
 * Link against the C ABI:
 *   cc -O3 -o bench_exact_gemm_residual benchmarks/bench_exact_gemm_residual.c \
 *     -Iinclude target/release/librgsafemath.a -lm -lpthread -ldl
 */
#define _POSIX_C_SOURCE 199309L
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

int32_t rgsafemath_gemm_exact_residual(
    const double *a, const double *b, const double *c,
    size_t m, size_t k, size_t n, double *out);
int32_t rgsafemath_exact_gemm(
    const double *a, const double *b,
    size_t m, size_t k, size_t n, uint32_t backend, double *out);

enum {
    RGSAFEMATH_EXACT_GEMM_AUTO = 0,
    RGSAFEMATH_EXACT_GEMM_BOUNDED_LIMBS = 1,
    RGSAFEMATH_EXACT_GEMM_OUTPUT_LATTICE_CRT = 2,
    RGSAFEMATH_EXACT_GEMM_OUTPUT_LATTICE_CRT_SPARSE_LOW_BYTE = 3,
    RGSAFEMATH_EXACT_GEMM_SPARSE_PANEL = 4
};

static double now_ms(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return 1000.0 * (double)t.tv_sec + 1e-6 * (double)t.tv_nsec;
}

static uint64_t mix(uint64_t *s) {
    *s = *s * 6364136223846793005ULL + 1ULL;
    return *s;
}

static void fill(double *a, double *b, size_t m, size_t k, size_t n, double density) {
    uint64_t state = 0x5a17ULL;
    size_t i, t, j;
    memset(a, 0, m * k * sizeof(double));
    memset(b, 0, k * n * sizeof(double));
    if (density == 0.0) {
        for (i = 0; i < m; ++i) {
            size_t tmax = i < k ? i : k - 1;
            for (t = 0; t <= tmax; ++t) {
                if (((i + t) % 3u) == 0u) {
                    double mag = (double)((mix(&state) % 17u) - 8u);
                    a[i * k + t] = mag * (double)(1 << ((t % 9u) > 4u ? 0u : (unsigned)(t % 9u)));
                }
            }
        }
        for (t = 0; t < k; ++t) {
            size_t j0 = t < n ? t : n - 1;
            for (j = j0; j < n; ++j) {
                if (((t + j) % 2u) == 0u) {
                    b[t * n + j] = (double)((mix(&state) % 13u) - 6u);
                }
            }
        }
        return;
    }
    for (i = 0; i < m * k; ++i) {
        uint64_t bits = mix(&state);
        if (density < 1.0 && (double)(bits % 1000u) > density * 1000.0) continue;
        a[i] = ((bits & 1u) ? -1.0 : 1.0) * (double)((bits % 50u) + 1u);
    }
    for (i = 0; i < k * n; ++i) {
        uint64_t bits = mix(&state);
        if (density < 1.0 && (double)(bits % 1000u) > density * 1000.0) continue;
        b[i] = ((bits & 1u) ? -1.0 : 1.0) * (double)((bits % 50u) + 1u);
    }
}

enum { SAMPLES = 7 };

static double median(double *ts) {
    int i;
    for (i = 1; i < SAMPLES; ++i) {
        double v = ts[i];
        int j = i;
        while (j > 0 && ts[j - 1] > v) {
            ts[j] = ts[j - 1];
            --j;
        }
        ts[j] = v;
    }
    return ts[SAMPLES / 2];
}

static double median_residual(const double *a, const double *b, const double *c,
                              double *out, size_t m, size_t k, size_t n) {
    double ts[SAMPLES];
    int i;
    if (rgsafemath_gemm_exact_residual(a, b, c, m, k, n, out) != 0) abort();
    for (i = 0; i < SAMPLES; ++i) {
        double t0 = now_ms();
        if (rgsafemath_gemm_exact_residual(a, b, c, m, k, n, out) != 0) abort();
        ts[i] = now_ms() - t0;
    }
    return median(ts);
}

static double median_exact(const double *a, const double *b, double *out,
                           size_t m, size_t k, size_t n, uint32_t backend) {
    double ts[SAMPLES];
    int i;
    if (rgsafemath_exact_gemm(a, b, m, k, n, backend, out) != 0) abort();
    for (i = 0; i < SAMPLES; ++i) {
        double t0 = now_ms();
        if (rgsafemath_exact_gemm(a, b, m, k, n, backend, out) != 0) abort();
        ts[i] = now_ms() - t0;
    }
    return median(ts);
}

/* Quotes and backslashes only; model names are otherwise copied through. */
static void json_escape(char *dst, size_t dst_n, const char *src) {
    size_t i = 0;
    size_t j = 0;
    if (dst_n == 0) return;
    for (; src[i] != '\0'; ++i) {
        char c = src[i];
        size_t need = (c == '"' || c == '\\') ? 2u : 1u;
        if (j + need >= dst_n) break;
        if (need == 2u) dst[j++] = '\\';
        dst[j++] = c;
    }
    dst[j] = '\0';
}

static void cpu_model(char *dst, size_t dst_n) {
    FILE *fp;
    char line[512];
    if (dst_n == 0) return;
    fp = fopen("/proc/cpuinfo", "r");
    if (fp == NULL) {
        json_escape(dst, dst_n, "unknown");
        return;
    }
    while (fgets(line, (int)sizeof line, fp) != NULL) {
        const char *colon;
        const char *start;
        size_t len;
        char raw[256];
        if (strncmp(line, "model name", 10) != 0) continue;
        colon = strchr(line, ':');
        if (colon == NULL) continue;
        start = colon + 1;
        while (*start == ' ' || *start == '\t') ++start;
        len = strlen(start);
        while (len > 0) {
            char tail = start[len - 1];
            if (tail != '\n' && tail != '\r' && tail != ' ' && tail != '\t') break;
            --len;
        }
        if (len == 0) continue;
        if (len >= sizeof raw) len = sizeof raw - 1;
        memcpy(raw, start, len);
        raw[len] = '\0';
        json_escape(dst, dst_n, raw);
        fclose(fp);
        return;
    }
    fclose(fp);
    json_escape(dst, dst_n, "unknown");
}

static int same_bits(const double *x, const double *y, size_t n) {
    if (n == 0) return 1;
    return memcmp(x, y, n * sizeof(double)) == 0;
}

static void one(const char *name, size_t m, size_t k, size_t n, double density, int trailing_comma) {
    double *a = calloc(m * k, sizeof(double));
    double *b = calloc(k * n, sizeof(double));
    double *c = calloc(m * n, sizeof(double));
    double *out_res = calloc(m * n, sizeof(double));
    double *out_auto = calloc(m * n, sizeof(double));
    double *out_crt = calloc(m * n, sizeof(double));
    double *out_bounded = calloc(m * n, sizeof(double));
    double *out_sparse = calloc(m * n, sizeof(double));
    double *out_ref = calloc(m * n, sizeof(double));
    double residual, auto_ms, crt, bounded, sparse;
    size_t i, cells;
    if (!a || !b || !c || !out_res || !out_auto || !out_crt
        || !out_bounded || !out_sparse || !out_ref) {
        abort();
    }
    fill(a, b, m, k, n, density);
    residual = median_residual(a, b, c, out_res, m, k, n);
    auto_ms = median_exact(a, b, out_auto, m, k, n, RGSAFEMATH_EXACT_GEMM_AUTO);
    crt = median_exact(a, b, out_crt, m, k, n, RGSAFEMATH_EXACT_GEMM_OUTPUT_LATTICE_CRT);
    bounded = median_exact(a, b, out_bounded, m, k, n, RGSAFEMATH_EXACT_GEMM_BOUNDED_LIMBS);
    sparse = median_exact(a, b, out_sparse, m, k, n, RGSAFEMATH_EXACT_GEMM_SPARSE_PANEL);
    /* 0 - (-A)*B = +A*B, signed zero included. Negating the residual flips it. */
    for (i = 0; i < m * k; ++i) a[i] = -a[i];
    if (rgsafemath_gemm_exact_residual(a, b, c, m, k, n, out_ref) != 0) abort();
    cells = m * n;
    if (!same_bits(out_auto, out_bounded, cells)
        || !same_bits(out_auto, out_crt, cells)
        || !same_bits(out_auto, out_sparse, cells)
        || !same_bits(out_auto, out_ref, cells)) {
        fprintf(stderr, "bit mismatch: %s\n", name);
        abort();
    }
    printf(
        "  {\"case\": \"%s\", \"shape\": [%zu, %zu, %zu], "
        "\"gemm_exact_residual_ms\": %.4f, \"exact_gemm_auto_ms\": %.4f, "
        "\"exact_gemm_output_lattice_ms\": %.4f, "
        "\"bounded_limbs_ms\": %.4f, \"sparse_panel_ms\": %.4f, "
        "\"bit_exact\": true}%s\n",
        name, m, k, n, residual, auto_ms, crt, bounded, sparse,
        trailing_comma ? "," : "");
    free(a);
    free(b);
    free(c);
    free(out_res);
    free(out_auto);
    free(out_crt);
    free(out_bounded);
    free(out_sparse);
    free(out_ref);
}

int main(void) {
    char cpu[512];
    char threads[32];
    const char *set = getenv("RAYON_NUM_THREADS");
    cpu_model(cpu, sizeof cpu);
    json_escape(threads, sizeof threads, set ? set : "unset");
    printf("{\n  \"cpu\": \"%s\",\n  \"rayon_num_threads\": \"%s\",\n  \"cases\": [\n", cpu, threads);
    one("dense96x768x96", 96, 768, 96, 1.0, 1);
    one("half_dense96x768x96", 96, 768, 96, 0.5, 1);
    one("sparse_lu_panel96", 96, 96, 96, 0.0, 0);
    printf("  ]\n}\n");
    return 0;
}
