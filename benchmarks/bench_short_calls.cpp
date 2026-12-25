#include "rgsafemath.hpp"
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
extern "C" {
double bare_call(const double *, const double *, size_t);
double bare_dot(const double *, const double *, size_t);
double bare_dot2(const double *, const double *, size_t);
double bare_sum2(const double *, const double *, size_t);
}
using Clock = std::chrono::steady_clock;
static volatile double sink;
static size_t vectors;

template <class F>
__attribute__((noinline)) static double many(F f, const double *x, const double *y, size_t n) {
    double s = 0.0;
    for (size_t k = 0; k < vectors; ++k) s += f(x + k * n, y + k * n, n);
    return s;
}
// The address of the next vector depends on the last result.
template <class F>
__attribute__((noinline)) static double chain(F f, const double *x, const double *y, size_t n) {
    double r = 0.0;
    for (size_t k = 0; k < vectors; ++k) r = f(x + k * n + (r != r), y + k * n, n);
    return r;
}
struct Row {
    const char *name;
    double (*many)(const double *, const double *, size_t);
    double (*chain)(const double *, const double *, size_t);
};
#define ROW(NAME, EXPR)                                                                          \
    {NAME,                                                                                       \
     [](const double *x, const double *y, size_t n) {                                            \
         return many([](const double *x, const double *y, size_t n) { (void)y; return EXPR; }, x, y, n); }, \
     [](const double *x, const double *y, size_t n) {                                            \
         return chain([](const double *x, const double *y, size_t n) { (void)y; return EXPR; }, x, y, n); }}
static double header_sum2(const double *x, size_t n) {
    rgsafemath::Sum2 s;
    for (size_t i = 0; i < n; ++i) s.add(x[i]);
    return s.value();
}
static const Row rows[] = {
    ROW("bare call", bare_call(x, y, n)),
    ROW("bare dot", bare_dot(x, y, n)),
    ROW("C dot_plain_simd", rgsafemath_dot_plain_simd(x, y, n)),
    ROW("header dot_plain_simd", rgsafemath::dot_plain_simd(x, y, n)),
    ROW("C norm2_plain", rgsafemath_norm2_plain(x, n)),
    ROW("header norm2_plain", rgsafemath::norm2_plain(x, n)),
    ROW("bare dot2", bare_dot2(x, y, n)),
    ROW("C dot2", rgsafemath_dot2(x, y, n)),
    ROW("header dot2", rgsafemath::dot2(x, y, n)),
    ROW("C blue_norm2", rgsafemath_blue_norm2(x, n)),
    ROW("header blue_norm2", rgsafemath::blue_norm2(x, n)),
    ROW("bare sum2", bare_sum2(x, y, n)),
    ROW("C sum2", rgsafemath_sum2(x, n)),
    ROW("header Sum2", header_sum2(x, n)),
    ROW("C repro_sum", rgsafemath_repro_sum(x, n)),
};
static double once(double (*f)(const double *, const double *, size_t), const double *x, const double *y, size_t n) {
    const auto t0 = Clock::now();
    for (int r = 0; r < 64; ++r) sink = f(x, y, n);
    const std::chrono::duration<double, std::nano> d = Clock::now() - t0;
    return d.count() / (64.0 * static_cast<double>(vectors));
}
int main() {
    const size_t lengths[] = {1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 64, 128};
    const int rounds = 25;
    std::vector<double> x(1 << 13), y(1 << 13);
    unsigned long long state = 1;
    auto next = [&] {
        state = state * 6364136223846793005ULL + 1442695040888963407ULL;
        return static_cast<double>(state >> 11) * 0x1p-53 + 0.25;
    };
    for (auto &v : x) v = next();
    for (auto &v : y) v = next();
    for (int mode = 0; mode < 2; ++mode) {
        std::printf("%-24s", mode ? "latency, ns per call" : "throughput, ns per call");
        for (size_t n : lengths) std::printf("%8zu", n);
        std::printf("\n");
        const size_t count = sizeof(rows) / sizeof(rows[0]);
        std::vector<std::vector<double>> table(count);
        for (size_t n : lengths) {
            vectors = std::min<size_t>(256, 2048 / n);
            std::vector<std::vector<double>> t(count);
            for (int r = 0; r < rounds; ++r)
                for (size_t i = 0; i < count; ++i)
                    t[i].push_back(once(mode ? rows[i].chain : rows[i].many, x.data(), y.data(), n));
            for (size_t i = 0; i < count; ++i) {
                std::nth_element(t[i].begin(), t[i].begin() + rounds / 2, t[i].end());
                table[i].push_back(t[i][rounds / 2]);
            }
        }
        for (size_t i = 0; i < count; ++i) {
            std::printf("%-24s", rows[i].name);
            for (double v : table[i]) std::printf("%8.2f", v);
            std::printf("\n");
        }
    }
}
