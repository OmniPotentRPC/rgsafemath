// MIT License -- Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>
#include "rgsafemath.hpp"
#include "rgsafemath_dlpack.h"
#include "rgsafemath_eigen.hpp"

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <vector>

#define CHECK(cond)                                                               \
    do {                                                                          \
        if (!(cond)) {                                                            \
            std::cerr << "CHECK failed at " << __FILE__ << ":" << __LINE__        \
                      << ": " << #cond << "\n";                                   \
            return EXIT_FAILURE;                                                  \
        }                                                                         \
    } while (0)

int main() {
    CHECK(rgsafemath::verify_no_fp_contraction());

    const std::vector<double> xs = {1.0e16, 1.0, -1.0e16, 2.0};
    const std::vector<double> ys = {1.0, 3.0, 1.0, 2.0};

    CHECK(rgsafemath::sum2(xs) == 3.0);
    CHECK(rgsafemath::dot2(xs, ys) == 7.0);

    // Inline header-only Sum2 under -O3 / -ffp-contract=fast guard
    rgsafemath::Sum2 acc;
    for (double v : xs) {
        acc.add(v);
    }
    CHECK(acc.value() == 3.0);

    auto oz = rgsafemath::ozaki2_dot(xs, ys);
    CHECK(std::fabs(oz.value - 7.0) <= oz.abs_bound);

    const std::vector<double> a = {1.0e16, 1.0, 2.0, 3.0};
    const std::vector<double> b = {1.0, 0.0, -1.0e16, 1.0};
    auto g = rgsafemath::ozaki2_gemm(a.data(), b.data(), 2, 2, 2);
    CHECK(std::fabs(g.value[0]) <= g.abs_bound[0]);
    CHECK(std::fabs(g.value[1] - 1.0) <= g.abs_bound[1]);

    CHECK(std::fabs(rgsafemath::ln_certified(std::exp(1.0)) - 1.0) < 1e-15);
    CHECK(std::fabs(rgsafemath::exp_certified(1.0) - std::exp(1.0)) < 1e-15);
    CHECK(std::fabs(rgsafemath::expm1_certified(1e-12) - 1e-12) < 1e-23);
    CHECK(std::fabs(rgsafemath::atan_certified(1.0) - std::atan(1.0)) < 1e-15);
    CHECK(std::fabs(rgsafemath::half_minus_atan_over_pi(1.0e8) - 1.0 / (M_PI * 1.0e8)) < 1e-22);

    CHECK(std::fabs(rgsafemath::erfcx_certified(1.0) - 0.42758357615580706) < 1e-15);
    CHECK(std::fabs(rgsafemath::erfc_certified(1.0) - 0.15729920705028513) < 1e-15);
    CHECK(std::fabs(rgsafemath::lambert_w0_certified(1.0) - 0.5671432904097838) < 1e-15);
    CHECK(std::fabs(rgsafemath::phi2_certified(1e-12) - (0.5 + 1e-12 / 6.0)) < 1e-15);
    CHECK(rgsafemath::sinpi_certified(5.0) == 0.0);
    CHECK(rgsafemath::cospi_certified(2.5) == 0.0);

    // v0.3.0: Rank-invariant ReproAcc (bit-identical regardless of chunking/order)
    rgsafemath::ReproAcc ra, rb;
    ra.add(1.0e16);
    ra.add(1.0);
    rb.add(2.0);
    rb.add(-1.0e16);
    ra.merge(rb);
    CHECK(ra.finalize() == 3.0);
    CHECK(rgsafemath::repro_sum(xs.data(), xs.size()) == 3.0);

    // v0.3.0: 106-bit dd64 scalar + Interval under -O3 -ffp-contract=fast
    const rgsafemath::dd64 d1(1.0e16), d2(1.0), d3(-1.0e16);
    CHECK(static_cast<double>((d1 + d2) + d3) == 1.0);
    const rgsafemath::dd64 s2 = rgsafemath::sqrt(rgsafemath::dd64(2.0));
    CHECK(std::fabs(static_cast<double>(s2 * s2 - rgsafemath::dd64(2.0))) < 1e-30);
    const rgsafemath::Interval iv = rgsafemath::Interval(1.0) / rgsafemath::Interval(3.0);
    CHECK(iv.lo < 1.0 / 3.0 && iv.hi > 1.0 / 3.0);

    // v0.3.0: f16/bf16 & zero-copy DLPack DLTensor dispatch
    std::vector<uint16_t> f16_max(100, rgsafemath_f64_to_f16(65504.0));
    CHECK(rgsafemath::sum_f16(f16_max.data(), f16_max.size()) == 6550400.0);
    int64_t shape[1] = {static_cast<int64_t>(f16_max.size())};
    int64_t strides[1] = {1};
    DLTensor dl{f16_max.data(), {kDLCPU, 0}, 1, {kDLFloat, 16, 1}, shape, strides, 0};
    double dl_out = 0.0;
    CHECK(rgsafemath_dlpack_repro_sum(&dl, &dl_out) == RGSAFEMATH_OK);
    CHECK(dl_out == 6550400.0);

    const rgsafemath_version_t ver = rgsafemath::abi_version();
    CHECK(ver.major == RGSAFEMATH_VERSION_MAJOR);
    CHECK(ver.minor == RGSAFEMATH_VERSION_MINOR);
    CHECK(ver.patch == RGSAFEMATH_VERSION_PATCH);
    CHECK(rgsafemath::unit_roundoff() == 0.5 * std::numeric_limits<double>::epsilon());

    CHECK(rgsafemath::sum_k(xs, 2) == 3.0);
    CHECK(rgsafemath::dot_k(xs, ys, 3) == 7.0);
    CHECK(rgsafemath::dot2_dekker(xs, ys) == 7.0);
    const std::vector<double> probs = {0.5, 0.25, 0.125};
    CHECK(rgsafemath::one_minus_sum(probs) == 0.125);
    const std::vector<double> lse = {1000.0, 1000.0};
    CHECK(std::fabs(rgsafemath::log_sum_exp_certified(lse) - (1000.0 + std::log(2.0))) < 1e-12);
    CHECK(rgsafemath::repro_sum(xs) == 3.0);
    CHECK(rgsafemath::repro_dot(xs, ys) == 7.0);

    const auto sc = rgsafemath::sincospi_certified(0.25);
    CHECK(std::fabs(sc.first - std::sqrt(0.5)) < 1e-15);
    CHECK(std::fabs(sc.second - std::sqrt(0.5)) < 1e-15);
    const auto sh0 = rgsafemath::sinhc_pair_certified(0.0);
    CHECK(sh0.first == 1.0 && sh0.second == 1.0 / 3.0);
    const auto sh = rgsafemath::sinhc_pair_certified(0.5);
    CHECK(std::fabs(sh.first - std::sinh(0.5) / 0.5) < 1e-15);

    const std::vector<double> slice_in = {0.0, 1.0, -1.0, 1.0e-8, 0.5};
    std::vector<double> slice_out(slice_in.size());
    auto matches_scalar = [&](auto scalar, auto slice_fn) -> bool {
        slice_fn(slice_in, slice_out);
        for (std::size_t i = 0; i < slice_in.size(); ++i) {
            const double ref = scalar(slice_in[i]);
            if (!(std::fabs(slice_out[i] - ref) <= 1e-15 * (1.0 + std::fabs(ref)))) {
                return false;
            }
        }
        return true;
    };
    const bool exp_ok = matches_scalar(
        rgsafemath::exp_certified, [](const std::vector<double> &in, std::vector<double> &out) {
            rgsafemath::exp_certified_slice(in, out);
        });
    const bool erfcx_ok = matches_scalar(
        rgsafemath::erfcx_certified, [](const std::vector<double> &in, std::vector<double> &out) {
            rgsafemath::erfcx_certified_slice(in, out);
        });
    const bool phi1_ok = matches_scalar(
        rgsafemath::phi1_certified, [](const std::vector<double> &in, std::vector<double> &out) {
            rgsafemath::phi1_certified_slice(in, out);
        });
    const bool phi2_ok = matches_scalar(
        rgsafemath::phi2_certified, [](const std::vector<double> &in, std::vector<double> &out) {
            rgsafemath::phi2_certified_slice(in, out);
        });
    const bool sinpi_ok = matches_scalar(
        rgsafemath::sinpi_certified, [](const std::vector<double> &in, std::vector<double> &out) {
            rgsafemath::sinpi_certified_slice(in, out);
        });
    const bool cospi_ok = matches_scalar(
        rgsafemath::cospi_certified, [](const std::vector<double> &in, std::vector<double> &out) {
            rgsafemath::cospi_certified_slice(in, out);
        });
    CHECK(exp_ok);
    CHECK(erfcx_ok);
    CHECK(phi1_ok);
    CHECK(phi2_ok);
    CHECK(sinpi_ok);
    CHECK(cospi_ok);
    bool mismatch = false;
    try {
        std::vector<double> short_out(1);
        rgsafemath::exp_certified_slice(slice_in, short_out);
    } catch (const std::invalid_argument &) {
        mismatch = true;
    }
    CHECK(mismatch);

    const std::vector<double> sc_in = {0.0, 0.25, 0.5, 1.0, -0.75};
    std::vector<double> sc_s(sc_in.size()), sc_c(sc_in.size());
    rgsafemath::sincospi_certified_slice(sc_in, sc_s, sc_c);
    CHECK(sc_s[0] == 0.0 && sc_c[0] == 1.0);
    CHECK(sc_s[2] == 1.0 && sc_c[2] == 0.0);
    CHECK(sc_s[3] == 0.0 && sc_c[3] == -1.0);
    CHECK(std::fabs(sc_s[1] - sc.first) < 1e-15);
    CHECK(std::fabs(sc_c[1] - sc.second) < 1e-15);

    const std::vector<double> nrm = {3.0, 4.0};
    CHECK(std::fabs(rgsafemath::blue_norm2(nrm) - 5.0) < 1e-15);
    const std::vector<double> axis_x = {1.0, 0.0};
    const std::vector<double> axis_y = {0.0, 1.0};
    CHECK(std::fabs(rgsafemath::angle_rad(axis_x, axis_y) - std::acos(-1.0) * 0.5) < 1e-14);
    const double theta = 1.0e-12;
    const std::vector<double> tiny_x = {1.0, 0.0, 0.0};
    const std::vector<double> tiny_y = {1.0, theta, 0.0};
    const std::vector<double> tiny_anti = {-1.0, theta, 0.0};
    const double tiny_ang = rgsafemath::angle_rad(tiny_x, tiny_y);
    CHECK(std::fabs((tiny_ang - theta) / theta) < 1e-12);
    const double acute = rgsafemath::acute_angle_rad(tiny_x, tiny_anti);
    CHECK(std::fabs((acute - theta) / theta) < 1e-12);

    const double t1 = 1.0e-11;
    const double t2 = 0.7;
    const std::vector<double> qa = {1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0};
    const double c1 = std::sqrt(1.0 - t1 * t1);
    const std::vector<double> qb = {c1, 0.0, t1, 0.0, 0.0, std::cos(t2), 0.0, std::sin(t2)};
    const std::vector<double> ang = rgsafemath::subspace_angles_rad(qa, qb, 4, 2, 2);
    CHECK(ang.size() == 2);
    CHECK(std::fabs((ang[0] - t1) / t1) < 1e-8);
    CHECK(std::fabs(ang[1] - t2) < 1e-12);

    const double a_small = 1.0e-12;
    CHECK(std::fabs(rgsafemath::log1mexp(a_small) - (std::log(a_small) - 0.5 * a_small)) < 1e-14);
    CHECK(std::fabs(rgsafemath::log_sinh_positive(1000.0) - (1000.0 - std::log(2.0))) < 1e-12);
    CHECK(std::fabs(rgsafemath::asinc_certified(1.0) - 1.0) < 1e-15);
    CHECK(std::fabs(rgsafemath::asinc_deriv_certified(1.0) - (-1.0 / 3.0)) < 1e-15);

    const std::vector<double> hard = {1.0e16, 1.0e-16, -1.0e16};
    CHECK(std::fabs(rgsafemath::fast_acc_sum(hard) - 1.0e-16) < 1e-30);
    CHECK(rgsafemath::exact_sum_sign(hard) == 1);
    const std::vector<double> hard_neg = {1.0e16, -1.0e-16, -1.0e16};
    CHECK(rgsafemath::exact_sum_sign(hard_neg) == -1);
    const std::vector<double> fab_in = {1.0, 2.0, 3.0, 4.0};
    CHECK(std::fabs(rgsafemath::fab_sum(fab_in, 2) - 10.0) < 1e-15);

    const std::vector<double> wv = {1.0e9 + 1.0, 1.0e9 + 2.0, 1.0e9 + 3.0, 1.0e9 + 4.0};
    const rgsafemath::WelfordPopResult wst = rgsafemath::welford_variance_pop(wv);
    CHECK(std::fabs(wst.mean - (1.0e9 + 2.5)) < 1e-6);
    CHECK(std::fabs(wst.var_pop - 1.25) < 1e-12);

    const auto roots = rgsafemath::solve_quadratic_real(1.0, -1.0e8, 1.0);
    CHECK(roots.has_value());
    CHECK(std::fabs((roots->first - 1.0e-8) / 1.0e-8) < 1e-14);
    CHECK(std::fabs((roots->second - 1.0e8) / 1.0e8) < 1e-14);
    CHECK(!rgsafemath::solve_quadratic_real(1.0, 0.0, 1.0).has_value());

    const double tri = rgsafemath::kahan_triangle_area(1.0e8, 1.0e8, 1.0);
    CHECK(std::fabs((tri - 0.5e8) / 0.5e8) < 1e-14);

    const double horner_c[] = {1.0, -5.0, 10.0, -10.0, 5.0, -1.0};
    const double eps_h = std::ldexp(1.0, -10);
    const double hx = 1.0 + eps_h;
    const double h_true = std::ldexp(1.0, -50);
    const double h_got = rgsafemath::comp_horner(std::span<const double>(horner_c, 6), hx);
    CHECK(std::fabs((h_got - h_true) / h_true) < 1e-12);

    const std::vector<double> cl = {1.0, 2.0};
    const rgsafemath::ClenshawResult cl_res = rgsafemath::comp_clenshaw(cl, 0.25);
    CHECK(std::fabs(cl_res.value - 1.5) < 1e-15 && cl_res.error_bound > 0.0);

    const auto cdiv = rgsafemath::robust_complex_div(1.0e307, 1.0e307, 1.0e307, -1.0e307);
    CHECK(std::fabs(cdiv.first) < 1e-14 && std::fabs(cdiv.second - 1.0) < 1e-14);

    const rgsafemath::GivensRotation gvn = rgsafemath::safe_givens(3.0e305, 4.0e305);
    CHECK(std::fabs((gvn.r - 5.0e305) / 5.0e305) < 1e-14);
    CHECK(std::fabs(gvn.c - 0.6) < 1e-14 && std::fabs(gvn.s - 0.8) < 1e-14);

    const double lauchli_eps = 1.0e-7;
    std::vector<double> q = {
        1.0, lauchli_eps, 0.0, 0.0,
        1.0, 0.0, lauchli_eps, 0.0,
        1.0, 0.0, 0.0, lauchli_eps,
    };
    CHECK(rgsafemath::mgs2_reorthogonalize(q, 4, 3) == 3);
    for (std::size_t i = 0; i < 3; ++i) {
        for (std::size_t j = 0; j < 3; ++j) {
            double d = 0.0;
            for (std::size_t row = 0; row < 4; ++row) {
                d += q[i * 4 + row] * q[j * 4 + row];
            }
            const double expected = (i == j) ? 1.0 : 0.0;
            CHECK(std::fabs(d - expected) < 1e-14);
        }
    }

    const std::vector<double> er_a = {1.0e16, 1.0};
    const std::vector<double> er_b = {1.0, 1.0};
    const std::vector<double> er_c = {1.0e16};
    const std::vector<double> er_out = rgsafemath::gemm_exact_residual(er_a, er_b, er_c, 1, 2, 1);
    CHECK(er_out.size() == 1 && er_out[0] == -1.0);

    {
        const std::vector<double> eg_a = {1.0e16, 1.0, -1.0e16, 1.5};
        const std::vector<double> eg_b = {1.0, 1.0};
        const auto g0 = rgsafemath::exact_gemm(
            eg_a.data(), eg_b.data(), 2, 2, 1, rgsafemath::ExactGemmBackend::Auto);
        const auto g1 = rgsafemath::exact_gemm(
            eg_a.data(), eg_b.data(), 2, 2, 1, rgsafemath::ExactGemmBackend::BoundedLimbs);
        const auto g2 = rgsafemath::exact_gemm(
            eg_a.data(), eg_b.data(), 2, 2, 1, rgsafemath::ExactGemmBackend::OutputLatticeCrt);
        const auto g3 = rgsafemath::exact_gemm(
            eg_a.data(),
            eg_b.data(),
            2,
            2,
            1,
            rgsafemath::ExactGemmBackend::OutputLatticeCrtSparseLowByte);
        const auto g4 = rgsafemath::exact_gemm(
            eg_a.data(), eg_b.data(), 2, 2, 1, rgsafemath::ExactGemmBackend::SparsePanel);
        CHECK(g0 == g1 && g0 == g2 && g0 == g3 && g0 == g4);
    }

    {
        const double under_x[2] = {std::ldexp(1.0, -1022), std::ldexp(1.0, -1022)};
        const double under_y[2] = {std::ldexp(1.0, -53), std::ldexp(1.0, -53)};
        CHECK(rgsafemath::repro_dot(under_x, under_y, 2) == std::ldexp(1.0, -1074));
        const double big = std::numeric_limits<double>::max();
        const double over_x[3] = {big, -big, big};
        const double over_y[3] = {2.0, 2.0, 1.0};
        CHECK(rgsafemath::repro_dot(over_x, over_y, 3) == big);
        const std::uint64_t nan_a_bits = 0x7ff8000000000001ULL;
        const std::uint64_t nan_b_bits = 0x7ff8000000000002ULL;
        double nan_a = 0.0;
        double nan_b = 0.0;
        std::memcpy(&nan_a, &nan_a_bits, sizeof nan_a);
        std::memcpy(&nan_b, &nan_b_bits, sizeof nan_b);
        const double nan_x0[3] = {nan_a, 1.0, nan_b};
        const double nan_y0[3] = {1.0, 2.0, 3.0};
        const double nan_x1[3] = {nan_b, 1.0, nan_a};
        const double nan_y1[3] = {3.0, 2.0, 1.0};
        const double nan_d0 = rgsafemath::repro_dot(nan_x0, nan_y0, 3);
        const double nan_d1 = rgsafemath::repro_dot(nan_x1, nan_y1, 3);
        std::uint64_t got0 = 0;
        std::uint64_t got1 = 0;
        std::memcpy(&got0, &nan_d0, sizeof got0);
        std::memcpy(&got1, &nan_d1, sizeof got1);
        CHECK(got0 == 0x7ff8000000000000ULL);
        CHECK(got1 == 0x7ff8000000000000ULL);
    }

    {
        const std::int64_t ca[4] = {2, 3, 4, 5};
        const std::int64_t cb[4] = {6, 7, 8, 9};
        const std::uint64_t want[4] = {36, 41, 64, 73};
        const rgsafemath::CenterMode modes[] = {
            rgsafemath::CenterMode::Zero,     rgsafemath::CenterMode::Fp32,
            rgsafemath::CenterMode::Fp64,     rgsafemath::CenterMode::Mean,
            rgsafemath::CenterMode::MeanFp32, rgsafemath::CenterMode::MeanFp64,
        };
        for (rgsafemath::CenterMode mode : modes) {
            const auto got = rgsafemath::centered_crt_gemm_i64(ca, cb, 2, 2, 2, mode);
            CHECK(got.hi.size() == 4 && got.lo.size() == 4 && got.moduli_used > 0);
            for (std::size_t i = 0; i < 4; ++i) {
                CHECK(got.hi[i] == 0);
                CHECK(got.lo[i] == want[i]);
            }
        }
        const std::int64_t neg_a = -2;
        const std::int64_t neg_b = 3;
        const auto neg = rgsafemath::centered_crt_gemm_i64(&neg_a, &neg_b, 1, 1, 1);
        CHECK(neg.hi.size() == 1 && neg.hi[0] == -1);
        CHECK(neg.lo[0] == static_cast<std::uint64_t>(static_cast<std::int64_t>(-6)));
    }

    {
        std::uint8_t acc[2] = {250, 1};
        const std::uint8_t rhs[2] = {2, 255};
        rgsafemath::output_lattice_mod_add_inplace(acc, rhs, 2, 251);
        CHECK(acc[0] == 1 && acc[1] == 5);
        const double la[2] = {1.5, 2.5};
        const double lb[2] = {4.0, 0.5};
        const auto packed = rgsafemath::output_lattice_pack_residues(la, lb, 1, 2, 1, false);
        CHECK(packed.covered);
        const auto rounded = rgsafemath::output_lattice_finalize_from_residues(
            packed.moduli.data(), packed.moduli.size(), packed.packed.data(), 1, 1, packed.lattice_exp);
        const auto exact = rgsafemath::exact_gemm(la, lb, 1, 2, 1);
        CHECK(rounded.size() == 1 && exact.size() == 1);
        CHECK(std::memcmp(&rounded[0], &exact[0], sizeof(double)) == 0);
    }

    {
        const double k_mat[4] = {2.0, 0.0, 0.0, 2.0};
        const double b_mat[4] = {1.0, 0.0, 0.0, 1.0};
        const double x_mat[4] = {0.5, 0.0, 0.0, 0.5};
        const double noise[2] = {1.0, 1.0};
        const double k_star[1] = {2.0};
        const double l_mat[4] = {std::sqrt(2.0), 0.0, 0.0, std::sqrt(2.0)};
        const auto post = rgsafemath::goal_cert_gp_posterior(
            k_mat, b_mat, x_mat, noise, k_star, 2, 2, 1.0, 1.0, true);
        CHECK(post.mean_half_width.size() == 1);
        CHECK(post.mean_half_width[0] < 1e-12);
        CHECK(post.var_width[0] < 1e-12);
        CHECK(post.unfinished.size() == 1 && post.unfinished[0] == 0);
        const auto refined = rgsafemath::goal_cert_pcg_refine(
            k_mat, noise, l_mat, b_mat, k_star, 1e-8, 1e-8, 8, 2, 2);
        CHECK(refined.converged);
        CHECK(refined.bounds.mean_half_width[0] < 1e-8);
        bool pivot_threw = false;
        const double bad_l[4] = {0.0, 0.0, 0.0, 1.0};
        try {
            (void)rgsafemath::goal_cert_pcg_refine(
                k_mat, noise, bad_l, b_mat, k_star, 1e-8, 1e-8, 4, 2, 2);
        } catch (const std::invalid_argument &) {
            pivot_threw = true;
        }
        CHECK(pivot_threw);
    }

    {
        rgsafemath::OrderedF64 ord_a(7, 4, rgsafemath::OrderedF64::Op::Sum);
        rgsafemath::OrderedF64 ord_b(7, 4, rgsafemath::OrderedF64::Op::Sum);
        const std::uint64_t b1e16 = 0x4341c37937e08000ULL;
        const std::uint64_t b1 = 0x3ff0000000000000ULL;
        const std::uint64_t bm1e16 = 0xc341c37937e08000ULL;
        const std::uint64_t b2 = 0x4000000000000000ULL;
        ord_a.push_bits(3, b2);
        ord_a.push_bits(1, b1);
        ord_b.push_bits(2, bm1e16);
        ord_b.push_bits(0, b1e16);
        const auto wire = ord_b.to_wire();
        auto ord_b2 = rgsafemath::OrderedF64::from_wire(wire.data(), wire.size());
        ord_a.merge(ord_b2);
        CHECK(ord_a.finish_bits() == 0x4000000000000000ULL);
    }

    std::vector<double> ruiz = {1.0e4, 1.0e-4, 1.0, 1.0e-4, 1.0e-4, 1.0e-2, 1.0, 1.0e-2, 1.0e4};
    const std::vector<double> ruiz_orig = ruiz;
    std::vector<double> dr(3), dc(3);
    rgsafemath::ruiz_equilibrate(ruiz, 3, 3, 50, 1.0e-12, dr, dc);
    for (std::size_t i = 0; i < 3; ++i) {
        double rmax = 0.0;
        for (std::size_t j = 0; j < 3; ++j) {
            const double v = std::fabs(ruiz[i * 3 + j]);
            if (v > rmax) {
                rmax = v;
            }
        }
        CHECK(std::fabs(rmax - 1.0) < 1e-10);
        for (std::size_t j = 0; j < 3; ++j) {
            const double rec = dr[i] * ruiz_orig[i * 3 + j] * dc[j];
            CHECK(std::fabs(rec - ruiz[i * 3 + j]) < 1e-12);
        }
    }

    std::cout << "C++20 API tests PASSED\n";
    return EXIT_SUCCESS;
}
