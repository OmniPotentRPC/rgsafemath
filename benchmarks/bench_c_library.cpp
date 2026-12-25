// MIT License -- Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>
// Time the functions of several builds of the C library side by side.
// Usage: bench_c_library LIBRARY...
// Each argument is the path of a shared library. A round calls every library
// once, so that a change of the clock rate meets all of them. A row prints the
// median time of one call in nanoseconds for each library, the ratio to the
// first library, and `bits` where a result differs from the first library.
#include "rgsafemath.h"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <dlfcn.h>
#include <vector>

#define FUNCTIONS(F)                                                                                                   \
    F(two_sum)                                                                                                         \
    F(sum2)                                                                                                            \
    F(dot2)                                                                                                            \
    F(dot_plain_simd)                                                                                                  \
    F(norm2_plain)                                                                                                     \
    F(blue_norm2)                                                                                                      \
    F(repro_sum)                                                                                                       \
    F(repro_dot)                                                                                                       \
    F(repro_acc_init)                                                                                                  \
    F(repro_acc_add)                                                                                                   \
    F(repro_acc_add_prod)                                                                                              \
    F(repro_acc_finalize)                                                                                              \
    F(angle_rad)                                                                                                       \
    F(exp_certified)                                                                                                   \
    F(ln_certified)                                                                                                    \
    F(erfcx_certified)                                                                                                 \
    F(lambert_w0_certified)                                                                                            \
    F(phi1_certified)                                                                                                  \
    F(sinpi_certified)                                                                                                 \
    F(normal_quantile_certified)                                                                                       \
    F(log_sum_exp_certified)                                                                                           \
    F(exp_slice)                                                                                                       \
    F(ln_slice)                                                                                                        \
    F(erfcx_slice)                                                                                                     \
    F(gemv_dot2_cm)                                                                                                    \
    F(gemm_dot2_cm)                                                                                                    \
    F(exact_gemm_cm)                                                                                                   \
    F(gemm_exact_residual_cm)                                                                                          \
    F(binary128_add)                                                                                                   \
    F(binary128_mul)

struct Library {
#define FIELD(name) decltype(&rgsafemath_##name) name;
    FUNCTIONS(FIELD)
#undef FIELD
};

static Library load(const char *path) {
    void *handle = dlopen(path, RTLD_NOW | RTLD_LOCAL);
    if (!handle) {
        std::fprintf(stderr, "%s\n", dlerror());
        std::exit(2);
    }
    Library library;
#define LOAD(name)                                                                                                     \
    library.name = reinterpret_cast<decltype(library.name)>(dlsym(handle, "rgsafemath_" #name));                       \
    if (!library.name) {                                                                                               \
        std::fprintf(stderr, "%s has no rgsafemath_%s\n", path, #name);                                                \
        std::exit(2);                                                                                                  \
    }
    FUNCTIONS(LOAD)
#undef LOAD
    return library;
}

static constexpr std::size_t kLongest = 1 << 16;
static constexpr std::size_t kOrder = 48;
static double x[kLongest], y[kLongest], z[kLongest], out[kLongest];

/// Calls a function `calls` times on `n` numbers and returns a value that depends on the results.
struct Row {
    const char *name;
    std::size_t n;
    std::size_t calls;
    double (*run)(const Library &, std::size_t n, std::size_t calls);
};

#define VECTOR(NAME, N, EXPR)                                                                                          \
    {NAME, N, N < 64 ? 512 : (N < 4096 ? 32 : 2), [](const Library &f, std::size_t n, std::size_t calls) {             \
         double s = 0.0;                                                                                               \
         for (std::size_t k = 0; k < calls; ++k) {                                                                     \
             const double *a = x + (n < 64 ? k * n % 4096 : 0);                                                        \
             const double *b = y + (n < 64 ? k * n % 4096 : 0);                                                        \
             (void)b;                                                                                                  \
             s += EXPR;                                                                                                \
         }                                                                                                             \
         return s;                                                                                                     \
     }}
#define SCALAR(NAME, EXPR)                                                                                             \
    {NAME, 1, 512, [](const Library &f, std::size_t, std::size_t calls) {                                              \
         double s = 0.0;                                                                                               \
         for (std::size_t k = 0; k < calls; ++k) {                                                                     \
             const double a = x[k];                                                                                    \
             s += EXPR;                                                                                                \
         }                                                                                                             \
         return s;                                                                                                     \
     }}

static double sum_of_out(std::size_t n) {
    double s = 0.0;
    for (std::size_t i = 0; i < n; ++i) s += out[i];
    return s;
}

static const Row rows[] = {
    SCALAR("two_sum", f.two_sum(a, 3.0).lo),
    VECTOR("sum2", 3, f.sum2(a, n)),
    VECTOR("sum2", 16, f.sum2(a, n)),
    VECTOR("sum2", 1000, f.sum2(a, n)),
    VECTOR("sum2", 65536, f.sum2(a, n)),
    VECTOR("dot2", 3, f.dot2(a, b, n)),
    VECTOR("dot2", 16, f.dot2(a, b, n)),
    VECTOR("dot2", 1000, f.dot2(a, b, n)),
    VECTOR("dot2", 65536, f.dot2(a, b, n)),
    VECTOR("dot_plain_simd", 3, f.dot_plain_simd(a, b, n)),
    VECTOR("dot_plain_simd", 16, f.dot_plain_simd(a, b, n)),
    VECTOR("norm2_plain", 3, f.norm2_plain(a, n)),
    VECTOR("norm2_plain", 16, f.norm2_plain(a, n)),
    VECTOR("blue_norm2", 3, f.blue_norm2(a, n)),
    VECTOR("blue_norm2", 1000, f.blue_norm2(a, n)),
    VECTOR("angle_rad", 3, f.angle_rad(a, b, n)),
    VECTOR("repro_sum", 3, f.repro_sum(a, n)),
    VECTOR("repro_sum", 1000, f.repro_sum(a, n)),
    VECTOR("repro_sum", 65536, f.repro_sum(a, n)),
    VECTOR("repro_dot", 1000, f.repro_dot(a, b, n)),
    {"repro_acc_add", 1, 4096, [](const Library &f, std::size_t, std::size_t calls) {
         rgsafemath_repro_acc_t acc = f.repro_acc_init();
         for (std::size_t k = 0; k < calls; ++k) f.repro_acc_add(&acc, x[k]);
         return f.repro_acc_finalize(&acc);
     }},
    {"repro_acc_add_prod", 1, 4096, [](const Library &f, std::size_t, std::size_t calls) {
         rgsafemath_repro_acc_t acc = f.repro_acc_init();
         for (std::size_t k = 0; k < calls; ++k) f.repro_acc_add_prod(&acc, x[k], y[k]);
         return f.repro_acc_finalize(&acc);
     }},
    SCALAR("exp", f.exp_certified(a)),
    SCALAR("ln", f.ln_certified(a)),
    SCALAR("erfcx", f.erfcx_certified(a)),
    SCALAR("lambert_w0", f.lambert_w0_certified(a)),
    SCALAR("phi1", f.phi1_certified(a)),
    SCALAR("sinpi", f.sinpi_certified(a)),
    SCALAR("normal_quantile", f.normal_quantile_certified(0.5 * a)),
    VECTOR("log_sum_exp", 100, f.log_sum_exp_certified(a, n)),
    VECTOR("exp_slice", 1000, (f.exp_slice(a, out, n), sum_of_out(n))),
    VECTOR("ln_slice", 1000, (f.ln_slice(a, out, n), sum_of_out(n))),
    VECTOR("erfcx_slice", 1000, (f.erfcx_slice(a, out, n), sum_of_out(n))),
    {"gemv_dot2_cm", kOrder, 16, [](const Library &f, std::size_t n, std::size_t calls) {
         for (std::size_t k = 0; k < calls; ++k) f.gemv_dot2_cm(x, n, n, y, out);
         return sum_of_out(n);
     }},
    {"gemm_dot2_cm", kOrder, 1, [](const Library &f, std::size_t n, std::size_t) {
         f.gemm_dot2_cm(x, y, n, n, n, out);
         return sum_of_out(n * n);
     }},
    {"exact_gemm_cm", kOrder, 1, [](const Library &f, std::size_t n, std::size_t) {
         f.exact_gemm_cm(x, y, n, n, n, RGSAFEMATH_EXACT_GEMM_AUTO, out);
         return sum_of_out(n * n);
     }},
    {"exact_gemm_cm", 8, 16, [](const Library &f, std::size_t n, std::size_t calls) {
         for (std::size_t k = 0; k < calls; ++k) f.exact_gemm_cm(x, y, n, n, n, RGSAFEMATH_EXACT_GEMM_AUTO, out);
         return sum_of_out(n * n);
     }},
    {"gemm_exact_residual_cm", kOrder, 1, [](const Library &f, std::size_t n, std::size_t) {
         f.gemm_exact_residual_cm(x, y, z, n, n, n, out);
         return sum_of_out(n * n);
     }},
    {"binary128_add", 1, 512, [](const Library &f, std::size_t, std::size_t calls) {
         rgsafemath_binary128_t s = {0, 0x3fff000000000000ULL};
         const rgsafemath_binary128_t step = {12345, 0x3ff0123456789abcULL};
         for (std::size_t k = 0; k < calls; ++k) f.binary128_add(&s, &step, &s);
         return static_cast<double>(s.lo >> 12) + static_cast<double>(s.hi);
     }},
    {"binary128_mul", 1, 512, [](const Library &f, std::size_t, std::size_t calls) {
         rgsafemath_binary128_t s = {0, 0x3fff000000000000ULL};
         const rgsafemath_binary128_t step = {12345, 0x3fff000056789abcULL};
         for (std::size_t k = 0; k < calls; ++k) f.binary128_mul(&s, &step, &s);
         return static_cast<double>(s.lo >> 12) + static_cast<double>(s.hi);
     }},
};

static double median(std::vector<double> &v) {
    std::nth_element(v.begin(), v.begin() + static_cast<std::ptrdiff_t>(v.size() / 2), v.end());
    return v[v.size() / 2];
}

int main(int argc, char **argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: %s LIBRARY...\n", argv[0]);
        return 2;
    }
    std::vector<Library> libraries;
    for (int i = 1; i < argc; ++i) libraries.push_back(load(argv[i]));
    std::uint64_t state = 1;
    const auto next = [&state] {
        state = state * 6364136223846793005ULL + 1442695040888963407ULL;
        return static_cast<double>(state >> 11) * 0x1p-53 + 0.25;
    };
    for (double &v : x) v = next();
    for (double &v : y) v = next() - 0.75;
    for (double &v : z) v = next();
    using Clock = std::chrono::steady_clock;
    bool same = true;
    for (const Row &row : rows) {
        std::vector<std::vector<double>> times(libraries.size());
        std::vector<double> results(libraries.size());
        for (int round = 0; round < 101; ++round) {
            for (std::size_t i = 0; i < libraries.size(); ++i) {
                const auto start = Clock::now();
                results[i] = row.run(libraries[i], row.n, row.calls);
                const std::chrono::duration<double, std::nano> time = Clock::now() - start;
                times[i].push_back(time.count() / static_cast<double>(row.calls));
            }
        }
        std::printf("%-22s %6zu", row.name, row.n);
        double first = 0.0;
        for (std::size_t i = 0; i < libraries.size(); ++i) {
            const double t = median(times[i]);
            if (i == 0) {
                first = t;
                std::printf(" %12.2f", t);
                continue;
            }
            const bool equal = std::memcmp(&results[i], &results[0], sizeof(double)) == 0;
            same = same && equal;
            std::printf(" %12.2f %5.3f%s", t, t / first, equal ? "" : " bits");
        }
        std::printf("\n");
    }
    return same ? 0 : 1;
}
