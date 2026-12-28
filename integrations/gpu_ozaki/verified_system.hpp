// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Rohit Goswami

#pragma once

#include "verified_tasks.hpp"

#include <rgsafemath_solve.hpp>

#include <chrono>
#include <cstdint>
#include <cstring>
#include <cstdio>
#include <random>
#include <stdexcept>
#include <vector>

namespace verified_system {

using Clock = std::chrono::steady_clock;
inline double elapsed(Clock::time_point start) {
    return std::chrono::duration<double>(Clock::now() - start).count();
}

// Dyadic rank-one updates give a dense problem with an independent
// rational oracle for every entry, even when the matrix is large.
template<class Factorize>
void measure(Factorize& factorize, int n, int denominator, std::mt19937& random) {
    constexpr int columns = 4;
    std::vector<double> u(n), a(static_cast<std::size_t>(n) * n), b(n * columns);
    for (auto& v : u)
        v = (static_cast<int>(random() % 17) - 8) / static_cast<double>(denominator);
    for (auto& v : b)
        v = (static_cast<int>(random() % 131071) - 65535) * 0x1p-11;
    for (int j = 0; j < n; ++j)
        for (int i = 0; i < n; ++i)
            a[static_cast<std::size_t>(j) * n + i] = u[i] * u[j] + (i == j);
    auto start = Clock::now();
    auto factor = factorize(n, columns, a);
    const double factor_s = elapsed(start);
    auto vendor = b;
    if (!factor(vendor)) throw std::runtime_error("POTRS info");
    std::vector<double> rounded(b.size()), first;
    for (int sample = 0; sample < 5; ++sample) {
        double direct_s = 0.0, certified_s = 0.0;
        for (int phase = 0; phase < 2; ++phase) {
            if ((phase + sample) % 2 == 0) {
                auto x = b;
                start = Clock::now();
                if (!factor(x)) throw std::runtime_error("POTRS info");
                direct_s = elapsed(start);
            } else {
                start = Clock::now();
                const auto status = rgsafemath::rounded_spd_solve_cm(
                    a, n, b, rounded, factor, verified_tasks);
                certified_s = elapsed(start);
                if (status != rgsafemath::SolveStatus::certified)
                    throw std::runtime_error("rounding is unproved");
                if (sample == 0) first = rounded;
                else if (std::memcmp(first.data(), rounded.data(), b.size() * sizeof(double)))
                    throw std::runtime_error("certified result changed between repetitions");
            }
        }
        std::fprintf(stderr, "sample,%d,%d,%d,%.12g,%.12g,%.12g\n", n,
                     denominator, sample, factor_s, direct_s, certified_s);
    }
    for (int col = 0; col < columns; ++col)
        for (int i = 0; i < n; ++i) {
            const int k = n * col + i;
            std::printf("%d,%d,%d,%d,%a,%a,%a,%a\n", n, denominator, col, i,
                        u[i], b[k], vendor[k], rounded[k]);
        }
}

template<class Factorize>
int run(Factorize factorize) {
    try {
        std::mt19937 random(1789);
        std::puts("order,denominator,rhs,row,u,b,vendor,certified");
        for (const int n : {32, 128, 512, 1024})
            for (const int denominator : {512, 16})
                measure(factorize, n, denominator, random);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "%s\n", e.what());
        return 1;
    }
    return 0;
}
}  // namespace verified_system
