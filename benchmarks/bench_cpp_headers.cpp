// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Rohit Goswami

// Times of the C++ header kernels beside plain loops, <cmath> and Eigen 3.
// Each round runs both forms of a case and swaps their order.
//
//   c++ -std=c++20 -O3 -Iinclude -I/usr/include/eigen3 benchmarks/bench_cpp_headers.cpp
//       target/release/librgsafemath.a -lpthread -ldl -lm -o bench_cpp_headers

#include <Eigen/Dense>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <complex>
#include <cstdio>
#include <numeric>
#include <random>
#include <rgsafemath.hpp>
#include <rgsafemath_geometry.hpp>
#include <rgsafemath_lanes.hpp>
#include <vector>

namespace g = rgsafemath::geometry;
namespace lanes = rgsafemath::lanes;
using Clock = std::chrono::steady_clock;
template <class T> void keep(const T &v) { __asm__ volatile("" : : "r,m"(&v) : "memory"); }

template <class F> double once(F &&f, long turns) {
    const auto start = Clock::now();
    for (long i = 0; i < turns; ++i) f();
    return std::chrono::duration<double, std::nano>(Clock::now() - start).count() /
           static_cast<double>(turns);
}
// Type 7 quantile.
double quantile(std::vector<double> v, double p) {
    std::sort(v.begin(), v.end());
    const double at = p * static_cast<double>(v.size() - 1);
    const std::size_t k = static_cast<std::size_t>(at);
    return v[k] + (at - static_cast<double>(k)) * (v[std::min(k + 1, v.size() - 1)] - v[k]);
}
template <class A, class B> void run(const char *name, double items, A &&before, B &&after) {
    long turns = 1;
    while (once(before, turns) * static_cast<double>(turns) < 4e6) turns *= 2;
    std::vector<double> a, b;
    for (int round = 0; round < 15; ++round) {
        if (round % 2 == 0) {
            a.push_back(once(before, turns) / items);
            b.push_back(once(after, turns) / items);
        } else {
            b.push_back(once(after, turns) / items);
            a.push_back(once(before, turns) / items);
        }
    }
    const double old = quantile(a, 0.5), now = quantile(b, 0.5);
    std::printf("%-34s %9.3f [%8.3f %8.3f] %9.3f [%8.3f %8.3f] %+7.1f%%\n", name, old,
                quantile(a, 0.25), quantile(a, 0.75), now, quantile(b, 0.25), quantile(b, 0.75),
                100.0 * (now / old - 1.0));
}

int main() {
    constexpr int N = 1024;
    std::mt19937_64 rng(20261229);
    std::uniform_real_distribution<double> u(-1.0, 1.0);
    std::vector<double> x(N), y(N), z(N), v(N), w(N), o(N), dx(N), dy(N), dz(N), sq(N);
    std::vector<int> bin(N + 16);
    for (int i = 0; i < N; ++i) {
        x[i] = 15 * u(rng);
        y[i] = 15 * u(rng);
        z[i] = 15 * u(rng);
        v[i] = 100 * u(rng);
        w[i] = 3 + u(rng);
    }
    std::printf("nanoseconds per element, median [quartiles] of 15 rounds; lanes %d\n",
                lanes::width());
    std::printf("%-34s %9s %19s %9s %19s %8s\n", "kernel", "before", "", "after", "", "change");
#define EACH(name, before, after)                                                                  \
    run(                                                                                           \
        name, N,                                                                                   \
        [&] {                                                                                      \
            for (int i = 0; i < N; ++i) o[i] = before;                                             \
            keep(o[0]);                                                                            \
        },                                                                                         \
        [&] {                                                                                      \
            for (int i = 0; i < N; ++i) o[i] = after;                                              \
            keep(o[0]);                                                                            \
        })
    EACH("floor_inline / std::floor", std::floor(v[i]), rgsafemath::floor_inline(v[i]));
    EACH("round_inline / std::round", std::round(v[i]), rgsafemath::round_inline(v[i]));
    EACH("ceil_inline / std::ceil", std::ceil(v[i]), rgsafemath::ceil_inline(v[i]));
    EACH("trunc_inline / std::trunc", std::trunc(v[i]), rgsafemath::trunc_inline(v[i]));
    EACH("rint_inline / std::nearbyint", std::nearbyint(v[i]), rgsafemath::rint_inline(v[i]));
    EACH("fmod_inline / std::fmod", std::fmod(v[i], w[i]), rgsafemath::fmod_inline(v[i], w[i]));
    EACH("remainder_inline / std::remainder", std::remainder(v[i], w[i]),
         rgsafemath::remainder_inline(v[i], w[i]));
    EACH("ldexp_inline / std::ldexp", std::ldexp(v[i], i & 15),
         rgsafemath::ldexp_inline(v[i], i & 15));
    run(
        "frexp_exponent_inline / std::frexp", N,
        [&] {
            for (int i = 0; i < N; ++i) {
                int e;
                std::frexp(v[i], &e);
                bin[i] = e;
            }
            keep(bin[0]);
        },
        [&] {
            for (int i = 0; i < N; ++i) bin[i] = rgsafemath::frexp_exponent_inline(v[i]);
            keep(bin[0]);
        });
    EACH("sqrt_inline / std::sqrt", std::sqrt(w[i]), rgsafemath::sqrt_inline(w[i]));
    EACH("nearest_period_inline / d - L round", v[i] - w[i] * std::round(v[i] / w[i]),
         rgsafemath::nearest_period_inline(v[i], w[i]));

    for (const int n : {12, 96, N}) {
        char name[64];
        std::snprintf(name, sizeof name, "lanes::squares, %d / loop", n);
        run(
            name, n,
            [&] {
                for (int i = 0; i < n; ++i) {
                    const double a = 1.0 - x[i], b = 2.0 - y[i], c = 3.0 - z[i];
                    sq[i] = a * a + b * b + c * c;
                }
                keep(sq[0]);
            },
            [&] {
                lanes::squares(1.0, 2.0, 3.0, x.data(), y.data(), z.data(), n, sq.data());
                keep(sq[0]);
            });
        for (const bool tilted : {false, true}) {
            const lanes::Cell cell{30, 31, 32, tilted, 4, 3, -5, 0, 0, 0};
            std::snprintf(name, sizeof name, "lanes::wrap%s, %d / loop", tilted ? " tilted" : "",
                          n);
            run(
                name, n,
                [&] {
                    for (int i = 0; i < n; ++i) {
                        double a = 1.0 - x[i], b = 2.0 - y[i], c = 3.0 - z[i];
                        if (tilted) {
                            double fc = c / 32, fb = (b + 5 * fc) / 31,
                                   fa = (a - 4 * fb - 3 * fc) / 30;
                            fa -= std::round(fa);
                            fb -= std::round(fb);
                            fc -= std::round(fc);
                            a = 30 * fa + 4 * fb + 3 * fc;
                            b = 31 * fb - 5 * fc;
                            c = 32 * fc;
                        } else {
                            a -= 30 * std::round(a / 30);
                            b -= 31 * std::round(b / 31);
                            c -= 32 * std::round(c / 32);
                        }
                        dx[i] = a;
                        dy[i] = b;
                        dz[i] = c;
                        sq[i] = a * a + b * b + c * c;
                    }
                    keep(sq[0]);
                },
                [&] {
                    lanes::wrap(cell, 1.0, 2.0, 3.0, x.data(), y.data(), z.data(), n, dx.data(),
                                dy.data(), dz.data(), sq.data());
                    keep(sq[0]);
                });
        }
    }
    run(
        "lanes::line_bins / floor loop", N,
        [&] {
            for (int i = 0; i < N; ++i) {
                const double at = std::floor((x[i] + 15.0) / 0.1);
                bin[i] = at < 0 ? -1 : at >= 300 ? 300 : static_cast<int>(at);
            }
            keep(bin[0]);
        },
        [&] {
            lanes::line_bins(x.data(), N, -15.0, 0.1, 300, bin.data());
            keep(bin[0]);
        });
    run(
        "lanes::periodic_bins / fmod loop", N,
        [&] {
            for (int i = 0; i < N; ++i) {
                double at = std::fmod(v[i], 30.0);
                if (at < 0)
                    at += 30.0;
                bin[i] = std::min(static_cast<int>(at / 0.1), 299);
            }
            keep(bin[0]);
        },
        [&] {
            lanes::periodic_bins(v.data(), N, 0.0, 30.0, 0.1, 300, bin.data());
            keep(bin[0]);
        });
    run(
        "lanes::ascending, 16 / std::sort", 16,
        [&] {
            std::iota(bin.begin(), bin.begin() + 16, 0);
            std::sort(bin.begin(), bin.begin() + 16,
                      [&](int a, int b) { return x[a] < x[b] || (x[a] == x[b] && a < b); });
            keep(bin[0]);
        },
        [&] {
            lanes::ascending(x.data(), 16, bin.data());
            keep(bin[0]);
        });
    {
        const int m = 256;
        std::vector<double> a(m * m), b(m * m), c(m * m);
        for (auto *f : {&a, &b})
            for (double &q : *f) q = u(rng);
        run(
            "gemm_plain, 256 / row loop", m * m,
            [&] {
                std::fill(c.begin(), c.end(), 0.0);
                for (int i = 0; i < m; ++i)
                    for (int k = 0; k < m; ++k) {
                        const double f = a[i * m + k];
                        for (int j = 0; j < m; ++j) c[i * m + j] += f * b[k * m + j];
                    }
                keep(c[0]);
            },
            [&] {
                rgsafemath::gemm_plain(false, false, m, m, m, 1.0, b.data(), m, a.data(), m, 0.0,
                                       c.data(), m);
                keep(c[0]);
            });
    }
    run(
        "two_prod_split_inline / two_prod_fma", N,
        [&] {
            double t = 0;
            for (int i = 0; i < N; ++i) t += rgsafemath_two_prod_fma(v[i], w[i]).lo;
            keep(t);
        },
        [&] {
            double t = 0;
            const auto as = rgsafemath::split_inline(v[7]);
            for (int i = 0; i < N; ++i)
                t += rgsafemath::two_prod_split_inline(v[7], as, w[i],
                                                       rgsafemath::split_inline(w[i]))
                         .lo;
            keep(t);
        });
    run(
        "hermitian_plain, 13 / std::complex", 13,
        [&] {
            std::complex<double> s;
            double p = 0, q = 0, r = 0, m = 0;
            const auto *a = reinterpret_cast<const std::complex<double> *>(x.data()),
                       *b = reinterpret_cast<const std::complex<double> *>(y.data());
            for (int i = 0; i < 13; ++i) {
                s += a[i] * std::conj(b[i]);
                p += std::norm(a[i]);
                q += std::norm(b[i]);
                r += std::fabs(a[i].real() * b[i].real()) + std::fabs(a[i].imag() * b[i].imag());
                m += std::fabs(a[i].imag() * b[i].real()) + std::fabs(a[i].real() * b[i].imag());
            }
            keep(s);
            keep(p);
            keep(q);
            keep(r);
            keep(m);
        },
        [&] {
            const auto s = rgsafemath::hermitian_plain(x.data(), y.data(), 13);
            keep(s);
        });

    std::vector<Eigen::Matrix3d> m3(64);
    std::vector<Eigen::Matrix4d> m4(64);
    for (auto &m : m3) {
        m = Eigen::Matrix3d::NullaryExpr([&] { return u(rng); });
        m = (m + m.transpose()).eval();
    }
    for (auto &m : m4) {
        m = Eigen::Matrix4d::NullaryExpr([&] { return u(rng); });
        m = (m + m.transpose()).eval();
    }
    run(
        "symmetric_eigen<3> / Eigen", 64,
        [&] {
            for (auto &m : m3) {
                Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> s(m);
                keep(s);
            }
        },
        [&] {
            for (auto &m : m3) {
                double a[3][3], e[3], q[3][3];
                std::copy_n(m.data(), 9, a[0]);
                g::symmetric_eigen(a, e, q);
                keep(e);
                keep(q);
            }
        });
    run(
        "symmetric_eigen<4> / Eigen", 64,
        [&] {
            for (auto &m : m4) {
                Eigen::SelfAdjointEigenSolver<Eigen::Matrix4d> s(m);
                keep(s);
            }
        },
        [&] {
            for (auto &m : m4) {
                double a[4][4], e[4], q[4][4];
                std::copy_n(m.data(), 16, a[0]);
                g::symmetric_eigen(a, e, q);
                keep(e);
                keep(q);
            }
        });
    run(
        "frame_kabsch_rotation / Eigen SVD", 64,
        [&] {
            for (auto &m : m3) {
                Eigen::JacobiSVD<Eigen::Matrix3d> s(m, Eigen::ComputeFullU | Eigen::ComputeFullV);
                Eigen::Matrix3d r = s.matrixV() * s.matrixU().transpose();
                if (r.determinant() < 0)
                    r = s.matrixV() * Eigen::Vector3d(1, 1, -1).asDiagonal() *
                        s.matrixU().transpose();
                keep(r);
            }
        },
        [&] {
            for (auto &m : m3) {
                double a[3][3];
                std::copy_n(m.data(), 9, a[0]);
                const auto r = rgsafemath::frame_kabsch_rotation(a);
                keep(r);
            }
        });
    run(
        "invert3 / Eigen inverse", 64,
        [&] {
            for (auto &m : m3) {
                const Eigen::Matrix3d r = m.inverse();
                keep(r);
            }
        },
        [&] {
            for (auto &m : m3) {
                double r[3][3];
                const double d = g::invert3(reinterpret_cast<const double (*)[3]>(m.data()), r);
                keep(d);
                keep(r);
            }
        });
    run(
        "cross3 / Eigen cross", N - 2,
        [&] {
            double t = 0;
            for (int i = 0; i < N - 2; ++i)
                t += Eigen::Vector3d(x[i], y[i], z[i])
                         .cross(Eigen::Vector3d(x[i + 1], y[i + 1], z[i + 1]))
                         .z();
            keep(t);
        },
        [&] {
            double t = 0;
            for (int i = 0; i < N - 2; ++i)
                t += g::cross3(x[i], y[i], z[i], x[i + 1], y[i + 1], z[i + 1]).z;
            keep(t);
        });
    run(
        "LowerCell::fraction_gap / two calls", N - 1,
        [&] {
            const g::LowerCell c{30, 31, 32, 4, 3, -5};
            double t = 0;
            for (int i = 0; i < N - 1; ++i) {
                const auto a = c.fractions(x[i], y[i], z[i]),
                           b = c.fractions(x[i + 1], y[i + 1], z[i + 1]);
                t += (a.x - b.x) + (a.y - b.y) + (a.z - b.z);
            }
            keep(t);
        },
        [&] {
            const g::LowerCell c{30, 31, 32, 4, 3, -5};
            double t = 0;
            for (int i = 0; i < N - 1; ++i) {
                const auto a = c.fraction_gap(x[i], y[i], z[i], x[i + 1], y[i + 1], z[i + 1]);
                t += a.x + a.y + a.z;
            }
            keep(t);
        });
}
