/* Independent bit check for the certified float64 norm and dot.
 * The oracle is a scalar 16-lane Knuth two-sum with an FMA product split.
 * It does not call the library's reduction.
 * The library is loaded with dlopen so this file links neither build.
 * The process exits 1 when the library disagrees with that oracle,
 * with a recorded bit, or with the lane schedule.
 * Block workers may change the low bits, so those rows are printed only.
 */
#define _GNU_SOURCE
#include <dlfcn.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef double (*norm_fn)(const double *, size_t);
typedef double (*dot_fn)(const double *, const double *, size_t);
typedef double (*norm_with_fn)(const double *, size_t, uint32_t, uint32_t, uint32_t, uint32_t,
                               size_t, size_t, uint32_t, uint32_t);
typedef double (*dot_with_fn)(const double *, const double *, size_t, uint32_t, uint32_t, uint32_t,
                              uint32_t, size_t, size_t, uint32_t, uint32_t);

typedef struct {
    double sum;
    double comp;
} Sum2;

static Sum2 two_sum(double a, double b) {
    double s = a + b;
    double z = s - a;
    double e = (a - (s - z)) + (b - z);
    Sum2 r;
    r.sum = s;
    r.comp = e;
    return r;
}

static void merge(Sum2 *a, Sum2 b) {
    Sum2 t = two_sum(a->sum, b.sum);
    a->sum = t.sum;
    a->comp = a->comp + (t.comp + b.comp);
}

static void add_prod(Sum2 *a, double x, double y) {
    double h = x * y;
    double r = fma(x, y, -h);
    Sum2 t = two_sum(a->sum, h);
    a->sum = t.sum;
    a->comp = a->comp + (t.comp + r);
}

static Sum2 reduce4(const double *s, const double *c) {
    Sum2 a0 = {s[0], c[0]};
    Sum2 a1 = {s[1], c[1]};
    merge(&a0, (Sum2){s[2], c[2]});
    merge(&a1, (Sum2){s[3], c[3]});
    merge(&a0, a1);
    return a0;
}

static Sum2 reduce8(const double *s, const double *c) {
    double s4[4];
    double c4[4];
    int k;
    for (k = 0; k < 4; k++) {
        Sum2 a = {s[k], c[k]};
        merge(&a, (Sum2){s[k + 4], c[k + 4]});
        s4[k] = a.sum;
        c4[k] = a.comp;
    }
    return reduce4(s4, c4);
}

static Sum2 reduce16(const double *s, const double *c) {
    double s8[8];
    double c8[8];
    int k;
    for (k = 0; k < 8; k++) {
        Sum2 a = {s[k], c[k]};
        merge(&a, (Sum2){s[k + 8], c[k + 8]});
        s8[k] = a.sum;
        c8[k] = a.comp;
    }
    return reduce8(s8, c8);
}

static void lane_prod(double *p, double *c, int k, double a, double b) {
    double h = a * b;
    double r = fma(a, b, -h);
    Sum2 t = two_sum(p[k], h);
    p[k] = t.sum;
    c[k] = c[k] + (t.comp + r);
}

static double oracle_dot(const double *x, const double *y, size_t n) {
    Sum2 acc;
    size_t i;
    int k;
    if (n < 8) {
        acc.sum = 0.0;
        acc.comp = 0.0;
        for (i = 0; i < n; i++) {
            add_prod(&acc, x[i], y[i]);
        }
        return acc.sum + acc.comp;
    }
    if (n < 16) {
        double p[8] = {0};
        double c[8] = {0};
        for (k = 0; k < 8; k++) {
            lane_prod(p, c, k, x[k], y[k]);
        }
        acc = reduce8(p, c);
        for (i = 8; i < n; i++) {
            add_prod(&acc, x[i], y[i]);
        }
        return acc.sum + acc.comp;
    }
    {
        double p[16] = {0};
        double c[16] = {0};
        i = 0;
        while (i + 16 <= n) {
            for (k = 0; k < 16; k++) {
                lane_prod(p, c, k, x[i + (size_t)k], y[i + (size_t)k]);
            }
            i += 16;
        }
        if (i + 8 <= n) {
            for (k = 0; k < 8; k++) {
                lane_prod(p, c, k, x[i + (size_t)k], y[i + (size_t)k]);
            }
            i += 8;
        }
        acc = reduce16(p, c);
        while (i < n) {
            add_prod(&acc, x[i], y[i]);
            i++;
        }
        return acc.sum + acc.comp;
    }
}

static double oracle_norm(const double *x, size_t n) {
    double *y = (double *)malloc(n * sizeof(double));
    double s;
    size_t i;
    if (n == 0) {
        free(y);
        return 0.0;
    }
    for (i = 0; i < n; i++) {
        y[i] = x[i];
    }
    s = oracle_dot(x, y, n);
    free(y);
    if (s < 0.0) {
        s = 0.0;
    }
    return sqrt(s);
}

static void fill(double *x, double *y, size_t n, int zeros) {
    size_t i;
    for (i = 0; i < n; i++) {
        double a = 0.1 + (double)(i % 97) * 0.01;
        x[i] = (zeros && (i % 3) == 0) ? 0.0 : a;
        y[i] = 0.2 + (double)(i % 89) * 0.01;
    }
}

static void hex_of(double v, char out[17]) {
    uint64_t u;
    memcpy(&u, &v, sizeof u);
    snprintf(out, 17, "%016llx", (unsigned long long)u);
}

static int same_bits(double a, double b) {
    uint64_t ua;
    uint64_t ub;
    memcpy(&ua, &a, sizeof ua);
    memcpy(&ub, &b, sizeof ub);
    return ua == ub;
}

static int check_row(const char *name, size_t n, int zeros, norm_fn norm, dot_fn dot,
                     norm_with_fn norm_with, dot_with_fn dot_with) {
    double *x = (double *)calloc(n ? n : 1, sizeof(double));
    double *y = (double *)calloc(n ? n : 1, sizeof(double));
    double lib_n;
    double lib_d;
    double ora_n;
    double ora_d;
    int norm_match;
    int dot_match;
    int bad = 0;
    char hn[17];
    char hd[17];
    char on[17];
    char od[17];
    if (n > 0) {
        fill(x, y, n, zeros);
    }
    lib_n = norm(x, n);
    lib_d = (n == 0) ? 0.0 : dot(x, y, n);
    ora_n = oracle_norm(x, n);
    ora_d = (n == 0) ? 0.0 : oracle_dot(x, y, n);
    norm_match = same_bits(lib_n, ora_n);
    dot_match = same_bits(lib_d, ora_d);
    hex_of(lib_n, hn);
    hex_of(lib_d, hd);
    hex_of(ora_n, on);
    hex_of(ora_d, od);
    printf("bits %s n %zu zeros %d lib_norm %s oracle_norm %s norm_match %d "
           "lib_dot %s oracle_dot %s dot_match %d\n",
           name, n, zeros, hn, on, norm_match, hd, od, dot_match);
    if (!norm_match || !dot_match) {
        bad = 1;
    }
    if (n == 100000 && !zeros) {
        int rec_n = strcmp(hn, "406974f8151d9abb") == 0;
        int rec_d = strcmp(hd, "40e21e60a0902de0") == 0;
        printf("recorded positive norm %s dot %s norm_ok %d dot_ok %d\n", "406974f8151d9abb",
               "40e21e60a0902de0", rec_n, rec_d);
        if (!rec_n || !rec_d) {
            bad = 1;
        }
    }
    if (n == 100000 && zeros) {
        int rec_n = strcmp(hn, "4064c903bf232729") == 0;
        int rec_d = strcmp(hd, "40d8283a0aa64c30") == 0;
        printf("recorded zero_third norm %s dot %s norm_ok %d dot_ok %d\n", "4064c903bf232729",
               "40d8283a0aa64c30", rec_n, rec_d);
        if (!rec_n || !rec_d) {
            bad = 1;
        }
    }
    if (norm_with && dot_with && n >= 16) {
        double lane_n = norm_with(x, n, 1, 0, 0, 4, 0, 0, 0, 0);
        double lane_d = dot_with(x, y, n, 1, 0, 0, 4, 0, 0, 0, 0);
        double block_n = norm_with(x, n, 2, 0, 0, 4, 0, 4096, 0, 0);
        double block_d = dot_with(x, y, n, 2, 0, 0, 4, 0, 4096, 0, 0);
        int lane_n_ok = same_bits(lane_n, lib_n);
        int lane_d_ok = same_bits(lane_d, lib_d);
        char bn[17];
        char bd[17];
        hex_of(block_n, bn);
        hex_of(block_d, bd);
        /* Block workers may change the low bits, so that row is only printed. */
        printf("schedule %s n %zu zeros %d lanes_match_norm %d lanes_match_dot %d "
               "blocks_norm %s blocks_dot %s blocks_match_norm %d blocks_match_dot %d\n",
               name, n, zeros, lane_n_ok, lane_d_ok, bn, bd, same_bits(block_n, lib_n),
               same_bits(block_d, lib_d));
        if (!lane_n_ok || !lane_d_ok) {
            bad = 1;
        }
    }
    free(x);
    free(y);
    return bad;
}

typedef double (*norm_tuned_fn)(const double *, size_t, uint32_t, uint32_t, uint32_t, uint32_t,
                                size_t, size_t, uint32_t, uint32_t, uint32_t, size_t, uint32_t);
typedef double (*dot_tuned_fn)(const double *, const double *, size_t, uint32_t, uint32_t,
                               uint32_t, uint32_t, size_t, size_t, uint32_t, uint32_t, uint32_t,
                               size_t, uint32_t);

/* Each prefix and tail choice must keep the bits of the default kernel. */
static int check_tuned(norm_fn norm, dot_fn dot, norm_tuned_fn norm_tuned, dot_tuned_fn dot_tuned) {
    const size_t n = 20011;
    const size_t prefixes[2] = {256, 2048};
    double *x = (double *)calloc(n, sizeof(double));
    double *y = (double *)calloc(n, sizeof(double));
    int bad = 0;
    int zeros;
    if (!x || !y) {
        free(x);
        free(y);
        return 1;
    }
    for (zeros = 0; zeros < 2; zeros++) {
        double base_n;
        double base_d;
        size_t pi;
        uint32_t tail;
        fill(x, y, n, zeros);
        base_n = norm(x, n);
        base_d = dot(x, y, n);
        for (pi = 0; pi < 2; pi++) {
            for (tail = 0; tail < 2; tail++) {
                double got_n = norm_tuned(x, n, 0, 0, 0, 0, 0, 0, 0, 0, 0, prefixes[pi], tail);
                double got_d = dot_tuned(x, y, n, 0, 2, 0, 0, 0, 0, 0, 0, 0, prefixes[pi], tail);
                int ok = same_bits(got_n, base_n) && same_bits(got_d, base_d);
                printf("tuned zeros %d prefix %zu tail %u ok %d\n", zeros, prefixes[pi], tail, ok);
                if (!ok) {
                    bad = 1;
                }
            }
        }
    }
    free(x);
    free(y);
    return bad;
}

int main(int argc, char **argv) {
    void *lib;
    norm_tuned_fn norm_tuned;
    dot_tuned_fn dot_tuned;
    norm_fn norm;
    dot_fn dot;
    norm_with_fn norm_with;
    dot_with_fn dot_with;
    const size_t ns[] = {0, 1, 7, 8, 15, 16, 17, 1000, 2048, 4096, 20011, 100000};
    size_t k;
    int bad = 0;
    if (argc < 2) {
        fprintf(stderr, "usage: bit_f64 LIB\n");
        return 2;
    }
    lib = dlopen(argv[1], RTLD_NOW);
    if (!lib) {
        fprintf(stderr, "dlopen %s\n", dlerror());
        return 1;
    }
    norm = (norm_fn)dlsym(lib, "rgsafemath_blue_norm2");
    dot = (dot_fn)dlsym(lib, "rgsafemath_dot2");
    norm_with = (norm_with_fn)dlsym(lib, "rgsafemath_blue_norm2_with");
    dot_with = (dot_with_fn)dlsym(lib, "rgsafemath_dot2_with");
    if (!norm || !dot) {
        fprintf(stderr, "missing norm or dot symbol\n");
        return 1;
    }
    printf("lib %s with_api %d\n", argv[1], norm_with && dot_with);
    for (k = 0; k < sizeof ns / sizeof ns[0]; k++) {
        bad |= check_row("positive", ns[k], 0, norm, dot, norm_with, dot_with);
        if (ns[k] > 0) {
            bad |= check_row("zero_third", ns[k], 1, norm, dot, norm_with, dot_with);
        }
    }
    norm_tuned = (norm_tuned_fn)dlsym(lib, "rgsafemath_blue_norm2_tuned");
    dot_tuned = (dot_tuned_fn)dlsym(lib, "rgsafemath_dot2_tuned");
    if (norm_tuned && dot_tuned) {
        bad |= check_tuned(norm, dot, norm_tuned, dot_tuned);
    }
    return bad ? 1 : 0;
}
