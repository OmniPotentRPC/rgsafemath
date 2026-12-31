// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Rohit Goswami

#include <rgsafemath_solve.hpp>

#include <array>
#include <bit>
#include <cstdio>
#include <limits>

#define CHECK(condition) do { if (!(condition)) { \
    std::fprintf(stderr, "%d: %s\n", __LINE__, #condition); return 1; \
} } while (false)

int main() {
    using namespace rgsafemath;
    using enum SolveStatus;
    using Pair = std::array<double, 2>;
    using Four = std::array<double, 4>;
    constexpr Four a = {4.0, 1.0, 1.0, 3.0};
    constexpr Four b = {1.0, 2.0, 3.0, -1.0};
    constexpr Four expected = {1.0/11, 7.0/11, 10.0/11, -7.0/11};
    for (const double sign : {-1.0, 1.0}) {
        int calls = 0;
        auto solve = [&](std::span<double> x) {
            ++calls;
            for (std::size_t j = 0; j < x.size(); j += 2) {
                const double u = x[j], v = x[j + 1];
                x[j] = (3.0 * u - v) / 11.0;
                x[j+1] = (4.0 * v - u) / 11.0;
                if (calls == 1) {
                    x[j] = std::nextafter(x[j], sign);
                    x[j+1] = std::nextafter(x[j+1], -sign);
                }
            }
            return true;
        };
        auto result = b;
        CHECK(rounded_spd_solve_cm(a, 2, result, result, solve) == certified);
        CHECK(calls == 2);
        CHECK(result == expected);
    }

    // Matrix inspection and residuals can use a caller-owned team. A
    // partial sweep must never publish its answer or feed another solve.
    for (const int sweep : {1, 2}) {
        for (const int fault : {0, 1, 2, 3, 4}) {
            int solves = 0;
            auto solve = [&](std::span<double> x) {
                ++solves;
                for (std::size_t j = 0; j < x.size(); j += 2) {
                    const double u = x[j], v = x[j + 1];
                    x[j] = (3.0 * u - v) / 11.0;
                    x[j + 1] = (4.0 * v - u) / 11.0;
                }
                return true;
            };
            auto rows = [&](std::size_t n, auto work) {
                for (std::size_t i = n; i-- > 0;) {
                    if (solves == sweep && fault == 1 && i == 0) continue;
                    if (solves == sweep && fault == 4) std::fesetround(FE_DOWNWARD);
                    work(i);
                    if (solves == sweep && fault == 4) std::fesetround(FE_TONEAREST);
                }
                if (solves == sweep && fault == 2) work(0);
                if (solves == sweep && fault == 3) work(n);
            };
            auto result = b;
            const auto status = rounded_spd_solve_cm(a, 2, result, result, solve, rows);
            CHECK(status == (fault ? inconclusive : certified));
            CHECK(solves == (fault ? sweep : 2));
            CHECK(result == (fault ? b : expected));
        }
    }
    {
        auto result = b;
        CHECK(rounded_spd_solve_cm(a, 2, b, result,
            [](std::span<double>) { return false; },
            [](std::size_t, auto work) { work(0); work(0); }) == inconclusive);
        CHECK(result == b);
    }

    // Simulate a device preconditioner that recovers twelve bits per solve.
    // Rounding each update into a single double would stall near 1/3.
    {
        constexpr Four three = {3, 0, 0, 3};
        constexpr Pair rhs = {1, -1};
        constexpr Pair exact = {1.0 / 3.0, -1.0 / 3.0};
        int calls = 0;
        Pair out{};
        auto biased = [&](std::span<double> x) {
            ++calls;
            for (double& value : x) value = (1.0 - 0x1p-12) * value / 3.0;
            return true;
        };
        CHECK(rounded_spd_solve_cm(three, 2, rhs, out, biased) == certified);
        CHECK(calls > 2);
        CHECK(out == exact);
        auto stalled = [](std::span<double> x) {
            std::fill(x.begin(), x.end(), 0.0);
            return true;
        };
        CHECK(rounded_spd_solve_cm(three, 2, rhs, out, stalled) == inconclusive);
        CHECK(out == exact);
    }

    // A nonzero column norm cannot bound the error at an exact zero to
    // half the distance to the smallest subnormal. Both cancellations
    // share a right-hand side with a non-dyadic solution.
    {
        constexpr std::array<double, 9> blocks{4, 1, 0, 1, 3, 0, 0, 0, 3};
        constexpr std::array<double, 6> rhs{1, 3, 1, 4, 1, -1};
        constexpr std::array<double, 6> exact{0, 1, 1.0 / 3, 1, 0, -1.0 / 3};
        auto solve = [](std::span<double> x) {
            for (std::size_t i = 0; i < x.size(); i += 3) {
                const double u = x[i], v = x[i + 1];
                x[i] = (3 * u - v) / 11;
                x[i + 1] = (4 * v - u) / 11;
                x[i + 2] /= 3;
            }
            return true;
        };
        auto result = rhs;
        CHECK(rounded_spd_solve_cm(blocks, 3, result, result, solve) == certified);
        CHECK(result == exact);
        CHECK(!std::signbit(result[0]) && !std::signbit(result[4]));
    }

    // The same proof has to work without strict diagonal dominance.
    {
        constexpr std::array<double, 9> dense{6, 3, 3, 3, 6, 3, 3, 3, 6};
        std::array<double, 3> rhs{1, 2, 1};
        auto solve = [](std::span<double> x) {
            const double t = (x[0] + x[1] + x[2]) / 4;
            for (auto& v : x) v = (v - t) / 3;
            return true;
        };
        CHECK(rounded_spd_solve_cm(dense, 3, rhs, rhs, solve) == certified);
        CHECK(rhs[0] == 0 && rhs[1] == 1.0 / 3 && rhs[2] == 0);
    }

    // A proposed zero is evidence only if the original matrix maps the
    // scaled column to the exact right-hand side. A tiny coupling rejects
    // the proposal even when the solver never sees its residual.
    {
        constexpr double d = std::numeric_limits<double>::denorm_min();
        constexpr Four coupled{1, d, d, 3};
        constexpr Pair rhs{0, 1};
        Pair result{7, 9};
        auto incomplete = [](std::span<double> x) {
            x[0] = 0;
            x[1] /= 3;
            return true;
        };
        CHECK(rounded_spd_solve_cm(coupled, 2, rhs, result, incomplete) == inconclusive);
        CHECK(result[0] == 7 && result[1] == 9);

        constexpr Four singular{0, 0, 0, 3};
        CHECK(rounded_spd_solve_cm(singular, 2, rhs, result, incomplete) == inconclusive);
        CHECK(result[0] == 7 && result[1] == 9);
    }

    // A wide batch exceeds the residual cache. Replaying each component
    // must handle the same cancellation, corrections and in-place output.
    {
        constexpr Four three = {3, 0, 0, 3};
        std::vector<double> many(8192, 1.0);
        for (std::size_t i = 1; i < many.size(); i += 2) many[i] = -1.0;
        int calls = 0;
        auto biased = [&](std::span<double> x) {
            ++calls;
            for (double& value : x) value = (1.0 - 0x1p-12) * value / 3.0;
            return true;
        };
        CHECK(rounded_spd_solve_cm(three, 2, many, many, biased) == certified);
        CHECK(calls > 2);
        for (std::size_t i = 0; i < many.size(); ++i)
            CHECK(many[i] == (i % 2 ? -1.0 : 1.0) / 3.0);
    }

    // Both halfway parities. The two-term point is an exact solution.
    constexpr Four ties = {1, -0.5, -0.5, 1.25};
    for (double k : {1.0, 3.0}) {
        Pair out{};
        const Pair rhs = {1, -0.5 + k * 0x1p-52};
        const Pair hi = {1, k * 0x1p-52};
        const Pair lo = {k * 0x1p-53, 0.0};
        CHECK(certify_spd_solution_cm(ties, 2, rhs, hi, lo, out) == certified);
        CHECK(out[0] == (k == 1.0 ? 1.0 : 1.0 + 0x1p-51));
        CHECK(out[1] == hi[1]);
    }

    constexpr Four shifted = {1, 2, 2, 5};
    const Pair ones = {1, 1}, zero{}, rhs = {3, 7}, tiny = {0x1p-90, 0};
    Pair result{};
    CHECK(certify_spd_solution_cm(shifted, 2, rhs, ones, tiny, result) == certified);
    CHECK(result == ones);
    const Pair sentinel = {8, 9};
    result = sentinel;
    const Pair wrong = {1, 1.0 + 0x1p-52};
    CHECK(certify_spd_solution_cm(shifted, 2, rhs, wrong, zero, result) == inconclusive);
    CHECK(result == sentinel);
    constexpr Four singular = {1, 1, 1, 1};
    CHECK(certify_spd_solution_cm(singular, 2, zero, zero, zero, result) == inconclusive);
    constexpr Four asymmetric = {1, 2, 3, 9};
    CHECK(certify_spd_solution_cm(asymmetric, 2, rhs, ones, zero, result) == invalid_input);
    CHECK(certify_spd_solution_cm(a, 0, rhs, ones, zero, result) == invalid_input);
    CHECK(certify_spd_solution_cm(a, 2, b, ones, zero, result) == invalid_input);
    CHECK(certify_spd_solution_cm(a, 2, rhs, ones,
                                  Pair{std::numeric_limits<double>::infinity(), 0},
                                  result) == invalid_input);

    // A nonzero residual below the smallest subnormal must not be
    // interpreted as an exact solution.
    const double d = std::numeric_limits<double>::denorm_min();
    constexpr Four diagonal = {1.0 + 0x1p-52, 0, 0, 1};
    CHECK(certify_spd_solution_cm(diagonal, 2, Pair{d, 1}, Pair{d, 1}, zero, result)
          == inconclusive);
    int calls = 0;
    CHECK(rounded_spd_solve_cm(a, 2, rhs, result,
          [&](std::span<double>) { return ++calls == 1; }) == solver_failed);
    CHECK(calls == 2);
    CHECK(result == sentinel);
    CHECK(rounded_spd_solve_cm(a, 2, rhs, result, [](std::span<double> x) {
        x.front() = std::numeric_limits<double>::quiet_NaN();
        return true;
    }) == solver_failed);
    CHECK(result == sentinel);

    // Twofold compensated residual: exact enclosure, invalid input and overflow refusal.
    {
        Pair h{}, l{}, rad{};
        const Pair x_approx{1.0 / 11.0, 7.0 / 11.0};
        CHECK(compensated_spd_residual_cm(a, 2, Pair{1.0, 2.0}, x_approx, h, l, rad) ==
              certified);
        for (std::size_t i = 0; i < 2; ++i) {
            ExactAccumulator<2> exact_r;
            exact_r.add(i == 0 ? 1.0 : 2.0);
            for (std::size_t t = 0; t < 2; ++t)
                exact_r.addProduct(-a[i * 2 + t], x_approx[t]);
            exact_r.add(-h[i]);
            exact_r.add(-l[i]);
            CHECK(std::abs(exact_r.value()) <= rad[i]);
        }
        Pair bad_h{5.0, 6.0}, bad_l{7.0, 8.0}, bad_rad{9.0, 10.0};
        CHECK(compensated_spd_residual_cm(asymmetric, 2, rhs, ones, bad_h, bad_l, bad_rad) ==
              invalid_input);
        CHECK(bad_h == (Pair{5.0, 6.0}) && bad_l == (Pair{7.0, 8.0}) &&
              bad_rad == (Pair{9.0, 10.0}));
        constexpr Four huge_a{0x1p600, 0.0, 0.0, 0x1p600};
        const Pair huge_x{0x1p600, 0x1p600};
        CHECK(compensated_spd_residual_cm(huge_a, 2, rhs, huge_x, bad_h, bad_l, bad_rad) ==
              inconclusive);
        CHECK(bad_h == (Pair{5.0, 6.0}));
    }

    // Adaptive query ledger: cheap path, verify_floor, exact-first and full escalation.
    {
        // A = [[4, 1], [1, 3]], lambda_min = (7 - sqrt(5))/2 > 2.38 > 2.0.
        // b = [1, 2], x = [1/11, 7/11]. Queries: [1, 0], [0, 1], [1, 1], [3, -5].
        constexpr std::array<double, 8> queries{
            1.0, 0.0,
            0.0, 1.0,
            1.0, 1.0,
            3.0, -5.0
        };
        constexpr std::array<double, 4> exact_q{
            1.0 / 11.0, 7.0 / 11.0, 8.0 / 11.0, -32.0 / 11.0
        };
        auto direct_solve = [](std::span<double> x) {
            const double u = x[0], v = x[1];
            x[0] = (3.0 * u - v) / 11.0;
            x[1] = (4.0 * v - u) / 11.0;
            return true;
        };
        std::array<double, 4> q_out{};
        AdaptiveQueryStats stats{};
        CHECK(rounded_spd_queries_cm(
                  a, 2, Pair{1.0, 2.0}, queries, q_out, 2.0, direct_solve,
                  AdaptiveQueryOptions{6, true}, &stats) == certified);
        CHECK(q_out == exact_q);
        CHECK(stats.undecided == 0 && stats.steps >= 1 && stats.steps <= 3);

        // Overstated floor rejected when verify_floor = true; output preserved.
        const std::array<double, 4> q_sentinel{11.0, 12.0, 13.0, 14.0};
        q_out = q_sentinel;
        CHECK(rounded_spd_queries_cm(
                  a, 2, Pair{1.0, 2.0}, queries, q_out, 3.0, direct_solve,
                  AdaptiveQueryOptions{6, true}, &stats) == inconclusive);
        CHECK(q_out == q_sentinel);

        // Wrong rounding mode rejected without modifying output.
        std::fesetround(FE_UPWARD);
        CHECK(rounded_spd_queries_cm(
                  a, 2, Pair{1.0, 2.0}, queries, q_out, 2.0, direct_solve) == inconclusive);
        std::fesetround(FE_TONEAREST);
        CHECK(q_out == q_sentinel);

        // Low-noise ill-conditioned SPD system forces exact-first escalation.
        // A = [[1 + eps, 1], [1, 1 + eps]] with exact power-of-two eps = 2^-20,
        // lambda_min = 2^-20 > 2^-21.
        // b = [2 + eps, 2 - eps] gives x0 + x1 = 4 / (2 + eps) and x0 - x1 = 2.
        constexpr double eps = 0x1p-20;
        constexpr Four ill_a{1.0 + eps, 1.0, 1.0, 1.0 + eps};
        constexpr Pair ill_b{2.0 + eps, 2.0 - eps};
        constexpr std::array<double, 4> ill_q{1.0, 1.0, 1.0, -1.0};
        int ill_calls = 0;
        auto ill_solve = [&](std::span<double> x) {
            ++ill_calls;
            const double u = x[0], v = x[1];
            const double det = eps * (2.0 + eps);
            x[0] = ((1.0 + eps) * u - v) / det;
            x[1] = ((1.0 + eps) * v - u) / det;
            if (ill_calls == 1) {
                x[0] *= (1.0 - 0x1p-16);
                x[1] *= (1.0 + 0x1p-16);
            }
            return true;
        };
        Pair ill_out{};
        AdaptiveQueryStats ill_stats{};
        CHECK(rounded_spd_queries_cm(
                  ill_a, 2, ill_b, ill_q, ill_out, 0x1p-21, ill_solve,
                  AdaptiveQueryOptions{6, true}, &ill_stats) == certified);
        CHECK(ill_out[0] == 4.0 / (2.0 + eps));
        CHECK(ill_out[1] == 2.0);
        CHECK(ill_stats.undecided == 0 && ill_stats.exact_first);

        // Coarse 12-bit preconditioner escalates to exact incremental mode and certifies.
        constexpr Four three{3.0, 0.0, 0.0, 3.0};
        constexpr Pair rhs3{1.0, -1.0};
        constexpr std::array<double, 4> q3{5.0, 0.0, 1.0, -2.0};
        Pair out3{};
        AdaptiveQueryStats stats3{};
        auto biased3 = [](std::span<double> x) {
            for (double& v : x) v = (1.0 - 0x1p-12) * v / 3.0;
            return true;
        };
        CHECK(rounded_spd_queries_cm(
                  three, 2, rhs3, q3, out3, 2.5, biased3,
                  AdaptiveQueryOptions{8, true}, &stats3) == certified);
        CHECK(out3[0] == 5.0 / 3.0);
        CHECK(out3[1] == 1.0);
        CHECK(stats3.undecided == 0);

        // Faulty Rows executor must never publish output or escalate past a fault.
        Pair fault_out{33.0, 44.0};
        auto bad_rows = [](std::size_t, auto work) { work(0); work(0); };
        CHECK(rounded_spd_queries_cm(
                  three, 2, rhs3, q3, fault_out, 2.5, biased3,
                  AdaptiveQueryOptions{6, false}, nullptr, bad_rows) == inconclusive);
        CHECK(fault_out == (Pair{33.0, 44.0}));
    }

    // Diagonal floor: heterogeneous noise A = diag(1e-6, 1.0).
    // A query touching only component 1 certifies in 1 pass under diagonal floor
    // diag(5e-7, 0.5) when component 0 has residual 1e-20 (radius 2e-17 < 2^-54),
    // whereas scalar floor 5e-7 inflates the radius by sqrt(0.5 / 5e-7) = 1000x
    // to 2e-14 >> 2^-54 and refuses in 1 pass.
    {
        constexpr Four het_a{1e-6, 0.0, 0.0, 1.0};
        constexpr Pair het_b{1e-6, 1.0};
        constexpr Pair het_q{0.0, 1.0};
        constexpr Pair diag_ok{5e-7, 0.5};
        constexpr Pair diag_bad{5e-7, 1.5};
        auto one_shot = [](std::span<double> x) {
            // Component 0 has relative error 1e-14 -> residual 1e-20;
            // Component 1 is exact -> residual 0.
            x[0] = (1.0 - 1e-14) * x[0] / 1e-6;
            x[1] = x[1];
            return true;
        };
        std::array<double, 1> out_diag{99.0};
        std::array<double, 1> out_scalar{99.0};
        AdaptiveQueryStats dstats{};
        CHECK(rounded_spd_queries_diag_cm(
                  het_a, 2, het_b, het_q, out_diag, diag_ok, one_shot,
                  AdaptiveQueryOptions{1, true}, &dstats) == certified);
        CHECK(out_diag[0] == 1.0 && dstats.steps == 1);
        // Scalar floor 5e-7 with max_steps=1 cannot decide because residual 1e-20 / 5e-7 = 2e-14 >> 2^-54.
        CHECK(rounded_spd_queries_cm(
                  het_a, 2, het_b, het_q, out_scalar, 5e-7, one_shot,
                  AdaptiveQueryOptions{1, true}) == inconclusive);
        CHECK(out_scalar[0] == 99.0);
        // Invalid overstated diagonal floor refused when verify_floor = true.
        out_diag[0] = 77.0;
        CHECK(rounded_spd_queries_diag_cm(
                  het_a, 2, het_b, het_q, out_diag, diag_bad, one_shot,
                  AdaptiveQueryOptions{2, true}) == inconclusive);
        CHECK(out_diag[0] == 77.0);
    }

    // Sharp signed dual-residual contraction witness:
    // A = g = q = b = 1, x = 1 - 2^-27, z = 1 - 2^-28.
    // Exact center q*x + z*r = 1 - 2^-55, r*s = 2^-55.
    // Ordinary symmetric Cauchy touches 1 - 2^-54 and refuses; sharp signed dual certifies 1.0.
    {
        constexpr std::array<double, 1> a1{1.0};
        constexpr std::array<double, 1> b1{1.0};
        constexpr std::array<double, 1> q1{1.0};
        constexpr std::array<double, 1> x1{1.0 - 0x1p-27};
        constexpr std::array<double, 1> z1{1.0 - 0x1p-28};
        std::array<double, 1> out1{42.0};
        CHECK(certify_spd_queries_dual_cm(a1, 1, b1, x1, q1, z1, out1, 1.0, false) ==
              certified);
        CHECK(out1[0] == 1.0);
        // Wrong rounding mode refused without mutating output.
        out1[0] = 42.0;
        std::fesetround(FE_UPWARD);
        CHECK(certify_spd_queries_dual_cm(a1, 1, b1, x1, q1, z1, out1, 1.0, false) ==
              inconclusive);
        std::fesetround(FE_TONEAREST);
        CHECK(out1[0] == 42.0);
        // Overstated floor rejected when verify_floor = true.
        CHECK(certify_spd_queries_dual_cm(a1, 1, b1, x1, q1, z1, out1, 1.5, true) ==
              inconclusive);
        CHECK(out1[0] == 42.0);
        // Coupled 2x2 system with verify_floor = true.
        constexpr std::array<double, 4> q2{1.0, 0.0, 1.0, 1.0};
        const Pair x2{1.0 / 11.0, 7.0 / 11.0};
        const std::array<double, 4> z2{3.0 / 11.0, -1.0 / 11.0, 2.0 / 11.0, 3.0 / 11.0};
        Pair out2{};
        CHECK(certify_spd_queries_dual_cm(a, 2, Pair{1.0, 2.0}, x2, q2, z2, out2, 2.0, true) ==
              certified);
        CHECK(out2[0] == 1.0 / 11.0 && out2[1] == 8.0 / 11.0);
    }

    return 0;
}
