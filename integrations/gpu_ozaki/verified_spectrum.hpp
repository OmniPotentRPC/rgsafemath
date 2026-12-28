// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Rohit Goswami

#pragma once

#include <rgsafemath_eigensystem.hpp>

#include <bit>
#include <chrono>
#include <cstdio>
#include <stdexcept>
#include <vector>

namespace verified_spectrum {

// The normalized Walsh matrix is orthogonal. The entries of A are
// dyadic. Every intermediate below fits in the binary64 significand.
inline double sign(unsigned i, unsigned k) {
    return std::popcount(i & k) % 2 ? -1.0 : 1.0;
}

inline double root(int k, int n) {
    return 1.0 + ((k + 1) * 1024 + ((k * 811 + 73) % 1024)) / (1024.0 * n);
}

inline std::vector<double> input(int n) {
    std::vector<double> sums(n), a(static_cast<std::size_t>(n) * n);
    for (int i = 0; i < n; ++i)
        for (int k = 0; k < n; ++k) sums[i] += sign(i, k) * root(k, n);
    for (int j = 0; j < n; ++j)
        for (int i = 0; i < n; ++i) a[j * n + i] = sums[i ^ j] / n;
    return a;
}

template<class Work>
void parallel(std::size_t n, Work work) {
#pragma omp parallel for schedule(static)
    for (std::size_t j = 0; j < n; ++j) work(j);
}

template<class Solve>
int run(Solve solve) {
    using Clock = std::chrono::steady_clock;
    using Seconds = std::chrono::duration<double>;
    std::puts("n,column,row,raw,certified");
    std::fprintf(stderr, "n,rep,solve_s,proof_s,raw_differences,certified_differences\n");
    for (int n : {32, 64, 128, 256}) {
        const auto a = input(n);
        const double q = std::sqrt(1.0 / n);
        for (int rep = 0; rep < 3; ++rep) {
            auto x = a;
            std::vector<double> mu(n);
            const auto start = Clock::now();
            solve(n, x.data(), mu.data());
            const double wall = Seconds(Clock::now() - start).count();
            const auto raw = x;
            const auto initial = mu;
            const auto before = Clock::now();
            auto columns = [](std::size_t count, auto work) { parallel(count, work); };
            const auto status = rgsafemath::rounded_symmetric_eigen_cm(a, mu, x, columns);
            const double proof = Seconds(Clock::now() - before).count();
            if (status != rgsafemath::SolveStatus::certified) {
                std::fprintf(stderr, "unresolved n=%d rep=%d\n", n, rep);
                return 1;
            }
            int raw_diff = 0, diff = 0;
            for (int j = 0; j < n; ++j) {
                const double orientation = raw[j * n] < 0 ? -1.0 : 1.0;
                for (int i = -1; i < n; ++i) {
                    const double target = i < 0 ? root(j, n) : q * sign(i, j);
                    const double candidate = i < 0 ? initial[j] : orientation * raw[j * n + i];
                    const double result = i < 0 ? mu[j] : x[j * n + i];
                    raw_diff += candidate != target;
                    diff += result != target;
                    if (rep == 0)
                        std::printf("%d,%d,%d,%a,%a\n", n, j, i, candidate, result);
                }
            }
            std::fprintf(stderr, "%d,%d,%.9f,%.9f,%d,%d\n", n, rep, wall, proof, raw_diff, diff);
            if (diff != 0) return 1;
        }
    }
    return 0;
}

}  // namespace verified_spectrum
