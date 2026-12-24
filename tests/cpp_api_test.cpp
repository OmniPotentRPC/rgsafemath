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
#include <optional>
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

template <typename Fn>
static bool threw_gev(Fn fn, bool runtime) {
    try {
        fn();
    } catch (const std::runtime_error &) {
        return runtime;
    } catch (const std::invalid_argument &) {
        return !runtime;
    }
    return false;
}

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
    std::vector<double> erfcx_at(slice_in.size());
    rgsafemath::erfcx_certified_slice(slice_in, erfcx_at);
    rgsafemath::erfcx_deriv_slice(slice_in, erfcx_at, slice_out);
    CHECK(std::fabs(slice_out[0] + 1.1283791670955126) <= 1e-15);
    CHECK(std::fabs(slice_out[1] + 0.27321201478389857) <= 1e-15);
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
    CHECK(std::fabs(rgsafemath::ln_gamma_certified(6.0) - std::log(120.0)) < 1e-15);
    CHECK(rgsafemath::normal_cdf_certified(-2.0) == rgsafemath::normal_sf_certified(2.0));
    CHECK(std::fabs(rgsafemath::normal_pdf_certified(0.0) - 0.3989422804014327) < 1e-15);
    CHECK(std::fabs(rgsafemath::normal_quantile_certified(0.975) - 1.959963984540054) < 1e-15);
    CHECK(rgsafemath::normal_isf_certified(0.025) == -rgsafemath::normal_quantile_certified(0.025));
    CHECK(rgsafemath::ln_beta_certified(2.0, 3.0) == -std::log(12.0));
    CHECK(rgsafemath::ln_beta_certified(4.0, 1.0) == rgsafemath::ln_beta_certified(1.0, 4.0));
    {
        const auto tails = rgsafemath::beta_inc_certified(1.0, 1.0, 0.3, 0.7);
        CHECK(tails.first == 0.3 && tails.second == 0.7);
    }
    CHECK(rgsafemath::student_t_cdf_certified(-2.0, 5.0) == rgsafemath::student_t_sf_certified(2.0, 5.0));
    CHECK(rgsafemath::student_t_quantile_certified(0.5, 7.0) == 0.0);
    CHECK(std::isnan(rgsafemath::student_t_sf_certified(0.0, -1.0)));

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
        } catch (const std::runtime_error &) {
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

    {
        const std::vector<double> eye2 = {1.0, 0.0, 0.0, 1.0};
        const std::vector<double> eye3 = {1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0};
        const std::vector<double> lam0 = {0.0, 0.0};
        const std::vector<double> x_row = {1.0, 3.0, 2.0, 4.0};
        const auto r_row = rgsafemath::sym_gev_exact_residual(eye2, eye2, x_row, lam0, 2, 2);
        CHECK(r_row == x_row);
        const std::vector<double> x_cm = {1.0, 2.0, 3.0, 4.0};
        const auto r_cm = rgsafemath::sym_gev_exact_residual_cm(
            eye2.data(), eye2.data(), x_cm.data(), lam0.data(), 2, 2);
        CHECK(r_cm.size() == 4);
        CHECK(r_cm[0] == 1.0 && r_cm[1] == 2.0 && r_cm[2] == 3.0 && r_cm[3] == 4.0);

        const double big = std::ldexp(1.0, 53);
        const std::vector<double> ones9(9, 1.0);
        const std::vector<double> x_can = {big, 1.0, -big};
        const std::vector<double> lam_z = {0.0};
        const auto r_can =
            rgsafemath::sym_gev_exact_residual_cm(ones9, eye3, x_can, lam_z, 3, 1);
        CHECK(r_can.size() == 3 && r_can[0] == 1.0 && r_can[1] == 1.0 && r_can[2] == 1.0);

        const double a_bit = 0.0;
        double b_bit = 0.0;
        double x_bit = 0.0;
        double lam_bit = 0.0;
        const std::uint64_t b_bits = 0x4b99e4d61846d424ULL;
        const std::uint64_t x_bits = 0x447b4862fb97d435ULL;
        const std::uint64_t lam_bits = 0xba623a7781332876ULL;
        std::memcpy(&b_bit, &b_bits, sizeof b_bit);
        std::memcpy(&x_bit, &x_bits, sizeof x_bit);
        std::memcpy(&lam_bit, &lam_bits, sizeof lam_bit);
        const auto r_bit =
            rgsafemath::sym_gev_exact_residual(&a_bit, &b_bit, &x_bit, &lam_bit, 1, 1);
        std::uint64_t got_bits = 0;
        std::memcpy(&got_bits, r_bit.data(), sizeof got_bits);
        CHECK(got_bits == 0x4a9926c8b67d725dULL);

        const std::vector<double> b_cancel = {big, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, -big};
        const std::vector<double> ones3 = {1.0, 1.0, 1.0};
        const auto rq = rgsafemath::sym_gev_exact_rayleigh(eye3, b_cancel, ones3, 3);
        CHECK(rq.xax == 3.0 && rq.xbx == 1.0 && rq.lambda == 3.0);
        const auto rq_ptr =
            rgsafemath::sym_gev_exact_rayleigh(eye3.data(), b_cancel.data(), ones3.data(), 3);
        CHECK(rq_ptr.lambda == rq.lambda && rq_ptr.xax == rq.xax && rq_ptr.xbx == rq.xbx);

        std::vector<double> q_axis = {3.0, 0.0, 0.0, 4.0};
        const double axis_err = rgsafemath::sym_gev_b_orthonormalize_cm(eye2, q_axis, 2, 2);
        CHECK(axis_err < 1e-12);
        CHECK(std::fabs(q_axis[0] - 1.0) < 1e-12 && std::fabs(q_axis[3] - 1.0) < 1e-12);
        std::vector<double> q_rot = {3.0, 4.0, -4.0, 3.0};
        const double rot_err =
            rgsafemath::sym_gev_b_orthonormalize_cm(eye2.data(), q_rot.data(), 2, 2);
        CHECK(rot_err < 1e-12);
        CHECK(std::fabs(q_rot[0] - 0.6) < 1e-12 && std::fabs(q_rot[1] - 0.8) < 1e-12);
        CHECK(std::fabs(q_rot[2] + 0.8) < 1e-12 && std::fabs(q_rot[3] - 0.6) < 1e-12);

        const std::vector<double> a22 = {2.0, 0.5, 0.5, 3.0};
        std::vector<double> x22 = {1.0, 2.4};
        std::vector<double> lam22 = {0.0};
        const auto closed = rgsafemath::sym_gev_subset_refine_cm(a22, eye2, x22, lam22, 2, 1, 8, 1e-12);
        const double lam_hi = (5.0 + std::sqrt(2.0)) / 2.0;
        CHECK(std::fabs(lam22[0] - lam_hi) < 1e-10);
        CHECK(closed.max_rel_residual <= 1e-12);
        CHECK(closed.iters_used <= 8);
        CHECK(closed.weyl_eig_bounds.size() == 1 && closed.kato_temple_bounds.size() == 1);
        const double closed_err = std::fabs(lam22[0] - lam_hi);
        CHECK(closed_err <= closed.weyl_eig_bounds[0] * (1.0 + 1e-8) + 1e-12);
        CHECK(closed.kato_temple_bounds[0] <= closed.weyl_eig_bounds[0] * (1.0 + 1e-8) + 1e-12);

        const std::vector<double> block_a = {2.0, 0.0, 0.0, 3.0};
        const std::vector<double> block_s = {1.0};
        const std::vector<double> block_l = {1.0};
        const std::vector<double> block_d = {1.0};
        std::vector<double> block_x = {1.0, 0.2};
        std::vector<double> block_lam = {0.0};
        const auto block = rgsafemath::sym_gev_subset_refine_block2_cm(
            block_a, block_s, block_l, block_d, block_x, block_lam, 1, 1, 8, 1e-12);
        CHECK(std::fabs(block_lam[0] - 2.0) < 1e-8);
        CHECK(block.max_rel_residual <= 1e-12);
        CHECK(block.weyl_eig_bounds.size() == 1 && block.kato_temple_bounds.size() == 1);
        CHECK(std::fabs(block_lam[0] - 2.0) <= block.weyl_eig_bounds[0] * (1.0 + 1e-6) + 1e-12);

        const double bdiag[4] = {
            std::ldexp(1.0, 40), std::ldexp(1.0, 40), std::ldexp(1.0, -6), 1.0};
        const double evals[4] = {
            std::ldexp(1.0, 13), -std::ldexp(1.0, 11), std::ldexp(1.0, 12), std::ldexp(1.0, 7)};
        std::vector<double> a_scaled(16, 0.0);
        std::vector<double> b_scaled(16, 0.0);
        for (std::size_t i = 0; i < 4; ++i) {
            a_scaled[i * 4 + i] = evals[i] * bdiag[i];
            b_scaled[i * 4 + i] = bdiag[i];
        }
        std::vector<double> x_scaled(4, 0.0);
        x_scaled[0] = 1.0 / std::sqrt(bdiag[0]);
        x_scaled[1] = 1.0e-5 / std::sqrt(bdiag[1]);
        {
            const auto nrm =
                rgsafemath::sym_gev_exact_rayleigh(b_scaled, b_scaled, x_scaled, 4);
            const double scale = 1.0 / std::sqrt(nrm.xbx);
            for (double &value : x_scaled) {
                value *= scale;
            }
        }
        std::vector<double> lam_scaled = {1.0};
        const auto scaled = rgsafemath::sym_gev_subset_refine_cm(
            a_scaled.data(),
            b_scaled.data(),
            x_scaled.data(),
            lam_scaled.data(),
            4,
            1,
            8,
            1e-12);
        CHECK(std::fabs((lam_scaled[0] - evals[0]) / evals[0]) < 1e-12);
        CHECK(scaled.max_rel_residual <= 1e-12);
        CHECK(scaled.iters_used <= 8);

        std::vector<double> x_pair(8, 0.0);
        x_pair[0] = 1.0 / std::sqrt(bdiag[0]);
        x_pair[1] = 1.0e-5 / std::sqrt(bdiag[1]);
        x_pair[4] = -1.0e-5 / std::sqrt(bdiag[0]);
        x_pair[5] = 1.0 / std::sqrt(bdiag[1]);
        for (std::size_t col = 0; col < 2; ++col) {
            std::vector<double> column(4);
            for (std::size_t row = 0; row < 4; ++row) {
                column[row] = x_pair[col * 4 + row];
            }
            const auto nrm = rgsafemath::sym_gev_exact_rayleigh(b_scaled, b_scaled, column, 4);
            const double scale = 1.0 / std::sqrt(nrm.xbx);
            for (std::size_t row = 0; row < 4; ++row) {
                x_pair[col * 4 + row] = column[row] * scale;
            }
        }
        std::vector<double> lams = {0.0, 0.0};
        const auto pair =
            rgsafemath::sym_gev_subset_refine_cm(a_scaled, b_scaled, x_pair, lams, 4, 2, 8, 1e-10);
        CHECK(std::fabs((lams[0] - evals[0]) / std::fabs(evals[0])) < 1e-9);
        CHECK(std::fabs((lams[1] - evals[1]) / std::fabs(evals[1])) < 1e-9);
        CHECK(pair.weyl_eig_bounds.size() == 2 && pair.kato_temple_bounds.size() == 2);
        for (std::size_t k = 0; k < 2; ++k) {
            const double error = std::fabs(lams[k] - evals[k]);
            CHECK(pair.kato_temple_bounds[k] <= pair.weyl_eig_bounds[k] * (1.0 + 1e-8) + 1e-15);
            CHECK(error <= pair.weyl_eig_bounds[k] * (1.0 + 1e-6) + 1e-8);
        }

        const std::vector<double> a_og = {1.0, 0.0, 0.0, 0.0, 2.0, 0.0, 0.0, 0.0, 5.0};
        std::vector<double> x_og = {1.0, 1.0e-3, 0.0, -1.0e-3, 1.0, 0.0, 0.0, 0.0, 1.0};
        std::vector<double> lam_og = {0.0, 0.0, 0.0};
        const auto og =
            rgsafemath::ogita_aishima_sygev_refine_cm(a_og, eye3, x_og, lam_og, 3, 8, 1e-10);
        const double og_evals[3] = {1.0, 2.0, 5.0};
        CHECK(og.max_rel_residual <= 1e-10);
        CHECK(og.weyl_eig_bounds.size() == 3 && og.kato_temple_bounds.size() == 3);
        for (std::size_t k = 0; k < 3; ++k) {
            CHECK(std::fabs(lam_og[k] - og_evals[k]) < 1e-10);
            CHECK(std::fabs(lam_og[k] - og_evals[k]) <= og.weyl_eig_bounds[k] + 1e-12);
        }

        const std::vector<double> a_spd = {4.0, 1.0, 1.0, 3.0};
        const std::vector<double> rhs = {1.0, 1.0};
        std::vector<double> x_spd(2, 0.0);
        const auto spd = rgsafemath::spd_solve_refine_cm(a_spd, rhs, x_spd, 2, 1, 4, 1e-14);
        CHECK(spd.iters_used <= 4);
        CHECK(std::fabs(x_spd[0] - 2.0 / 11.0) < 1e-12);
        CHECK(std::fabs(x_spd[1] - 3.0 / 11.0) < 1e-12);
        CHECK(spd.max_backward_err < 1e-12);
        const std::vector<double> rhs2 = {1.0, 1.0, 4.0, 1.0};
        std::vector<double> x_spd2(4, 0.0);
        const auto spd2 =
            rgsafemath::spd_solve_refine_cm(a_spd.data(), rhs2.data(), x_spd2.data(), 2, 2, 4, 1e-14);
        CHECK(std::fabs(x_spd2[0] - 2.0 / 11.0) < 1e-12);
        CHECK(std::fabs(x_spd2[1] - 3.0 / 11.0) < 1e-12);
        CHECK(std::fabs(x_spd2[2] - 1.0) < 1e-12);
        CHECK(std::fabs(x_spd2[3]) < 1e-12);
        CHECK(spd2.max_backward_err < 1e-12);
        const std::vector<double> wide_a = {std::ldexp(1.0, 54), 0.0, 0.0, std::ldexp(1.0, -20)};
        const std::vector<double> wide_b = {std::ldexp(1.0, 54), std::ldexp(1.0, -20)};
        std::vector<double> wide_x(2, 0.0);
        const auto wide = rgsafemath::spd_solve_refine_cm(
            wide_a.data(), wide_b.data(), wide_x.data(), 2, 1, 3, 1e-14);
        CHECK(std::fabs(wide_x[0] - 1.0) < 1e-12);
        CHECK(std::fabs(wide_x[1] - 1.0) < 1e-12);
        CHECK(wide.max_backward_err < 1e-12);

        const std::vector<double> empty;
        CHECK(rgsafemath::sym_gev_exact_residual(empty, empty, empty, empty, 0, 0).empty());

        CHECK(threw_gev(
            [&] {
                const std::vector<double> bad = {1.0, 0.0};
                (void)rgsafemath::sym_gev_exact_residual(eye2, bad, x_row, lam0, 2, 2);
            },
            false));
        CHECK(threw_gev(
            [&] {
                const std::vector<double> nan_a = {std::numeric_limits<double>::quiet_NaN()};
                const std::vector<double> one = {1.0};
                (void)rgsafemath::sym_gev_exact_residual(nan_a, one, one, one, 1, 1);
            },
            false));
        CHECK(threw_gev(
            [&] {
                const std::vector<double> neg = {-1.0};
                const std::vector<double> one = {1.0};
                (void)rgsafemath::sym_gev_exact_rayleigh(one, neg, one, 1);
            },
            false));
        CHECK(threw_gev(
            [&] {
                std::vector<double> dependent = {1.0, 0.0, 2.0, 0.0};
                (void)rgsafemath::sym_gev_b_orthonormalize_cm(eye2, dependent, 2, 2);
            },
            true));
        CHECK(threw_gev(
            [&] {
                const std::vector<double> neg_b = {1.0, 0.0, 0.0, -1.0};
                std::vector<double> xv = {1.0, 0.0};
                std::vector<double> lv = {0.0};
                (void)rgsafemath::sym_gev_subset_refine_cm(eye2, neg_b, xv, lv, 2, 1, 2, 1e-8);
            },
            false));
        CHECK(threw_gev(
            [&] {
                const std::vector<double> indef = {1.0, 0.0, 0.0, -4.0};
                const std::vector<double> bb = {1.0, 1.0};
                std::vector<double> xx = {0.0, 0.0};
                (void)rgsafemath::spd_solve_refine_cm(indef, bb, xx, 2, 1, 2, 1e-8);
            },
            false));
        CHECK(threw_gev(
            [&] {
                const std::vector<double> neg_b = {1.0, 0.0, 0.0, 0.0, -2.0, 0.0, 0.0, 0.0, 1.0};
                std::vector<double> xv = eye3;
                std::vector<double> lv = {1.0, 1.0, 1.0};
                (void)rgsafemath::ogita_aishima_sygev_refine_cm(a_og, neg_b, xv, lv, 3, 2, 1e-8);
            },
            false));
    }

    /* v0.10.0: column-major C++20 APIs, blue_norm2_rows, sub-1e-154 angles, and dd64 under -O3 -ffp-contract=fast */
    {
        const std::vector<double> a_cm = {1.0e8, 1.0, 2.0, 3.0, -1.0e8, 4.0};
        const std::vector<double> b_cm = {1.0e8, 1.5, 1.0e8, 1.0, 2.0, 1.0};
        const std::vector<double> xv = {1.0e8, 1.5, 1.0e8};

        const auto y_cm = rgsafemath::gemv_dot2_cm(a_cm, 2, 3, xv);
        CHECK(y_cm.size() == 2 && y_cm[0] == 3.0);

        const auto c_cm = rgsafemath::gemm_dot2_cm(a_cm, b_cm, 2, 3, 2);
        CHECK(c_cm.size() == 4 && c_cm[0] == 3.0 && c_cm[2] == 4.0 && c_cm[3] == 11.0);

        const auto oz_cm = rgsafemath::ozaki2_gemm_cm(a_cm, b_cm, 2, 3, 2);
        CHECK(std::fabs(oz_cm.value[0] - 3.0) <= oz_cm.abs_bound[0]);
        CHECK(std::fabs(oz_cm.value[2] - 4.0) <= oz_cm.abs_bound[2]);

        const auto ex_cm = rgsafemath::exact_gemm_cm(a_cm, b_cm, 2, 3, 2);
        CHECK(ex_cm[0] == 3.0 && ex_cm[2] == 4.0 && ex_cm[3] == 11.0);

        const auto res_cm = rgsafemath::gemm_exact_residual_cm(a_cm, b_cm, ex_cm, 2, 3, 2);
        for (double v : res_cm) {
            CHECK(v == 0.0);
        }

        std::vector<double> ruiz_cm = {1.0e6, 1.0, 1.0, 1.0e-6};
        std::vector<double> dr(2), dc(2);
        rgsafemath::ruiz_equilibrate_cm(ruiz_cm, 2, 2, 32, 1.0e-12, dr, dc);
        CHECK(dr[0] > 0.0 && dr[1] > 0.0 && dc[0] > 0.0 && dc[1] > 0.0);

        const std::vector<double> rows = {3.0e200, -4.0e200, 0.0, 3.0e-200, 4.0e-200, 0.0};
        const auto norms = rgsafemath::blue_norm2_rows(rows, 2, 3);
        CHECK(norms.size() == 2);
        CHECK(std::fabs(norms[0] - 5.0e200) <= 1.0e186);
        CHECK(std::fabs(norms[1] - 5.0e-200) <= 1.0e-214);

        const std::vector<double> ax = {1.0, 0.0};
        const std::vector<double> ay = {1.0, 1.0e-160};
        CHECK(std::fabs(rgsafemath::angle_rad(ax, ay) - 1.0e-160) <= 1.0e-174);
        CHECK(std::fabs(rgsafemath::acute_angle_rad(ax, ay) - 1.0e-160) <= 1.0e-174);

        const std::vector<double> k_cm = {2.0, 0.5, 0.5, 2.0};
        const std::vector<double> l_cm = {
            1.4142135623730951, 0.3535533905932738, 0.0, 1.3693063937629153};
        const std::vector<double> b_gp_cm = {1.0, -0.5, 0.8, 0.2};
        const std::vector<double> x_gp_cm = {0.6, -0.4, 0.38, 0.01};
        const std::vector<double> noise = {0.1, 0.1};
        const std::vector<double> k_star = {1.2};
        const auto post_cm = rgsafemath::goal_cert_gp_posterior_cm(
            k_cm.data(), b_gp_cm.data(), x_gp_cm.data(), noise.data(), k_star.data(),
            2, 2, 1.0e-8, 1.0e-8, true);
        CHECK(post_cm.mean_half_width.size() == 1 && post_cm.unfinished.size() == 1);
        const auto pcg_cm = rgsafemath::goal_cert_pcg_refine_cm(
            k_cm.data(), noise.data(), l_cm.data(), b_gp_cm.data(), k_star.data(),
            1.0e-8, 1.0e-8, 8, 2, 2);
        CHECK(pcg_cm.converged && pcg_cm.bounds.mean_half_width[0] <= 1.0e-8);

        /* dd64 contraction safety under -O3 -ffp-contract=fast without GCC optimize attr */
        const rgsafemath::dd64 big(1.0e16);
        const rgsafemath::dd64 one(1.0);
        const rgsafemath::dd64 cancelled = (big + one) - big;
        CHECK(static_cast<double>(cancelled) == 1.0);
        const rgsafemath::dd64 r2 = rgsafemath::sqrt(rgsafemath::dd64(2.0));
        const rgsafemath::dd64 r2_err = r2 * r2 - rgsafemath::dd64(2.0);
        CHECK(std::fabs(static_cast<double>(r2_err)) < 1.0e-30);
        const rgsafemath::dd64 third = rgsafemath::dd64(1.0) / rgsafemath::dd64(3.0);
        const rgsafemath::dd64 third_err = third * rgsafemath::dd64(3.0) - rgsafemath::dd64(1.0);
        CHECK(std::fabs(static_cast<double>(third_err)) < 1.0e-30);
    }

    {
        const double a[4] = {4.0, 99.0, 2.0, 5.0};
        const auto factor = rgsafemath::SpdFactor::factor(a, 2, rgsafemath::SpdFactor::row_major);
        CHECK(factor.dimension() == 2);
        CHECK(factor.order() == rgsafemath::SpdFactor::row_major);
        const auto lower = factor.lower();
        CHECK(lower.size() == 4 && lower[0] == 2.0 && lower[1] == 0.0 && lower[2] == 1.0 &&
              lower[3] == 2.0);
        double x[2] = {4.0, 2.0};
        factor.solve(x, x, 1, rgsafemath::SpdFactor::row_major);
        CHECK(x[0] == 1.0 && x[1] == 0.0);
        CHECK(factor.proves_positive_definite());
        CHECK(factor.cond_one_norm() == 3.0625);
        CHECK(!factor.scale().has_value());
        CHECK(!factor.lambda_min_lower().has_value());

        const double semi[4] = {1.0, 1.0, 1.0, 1.0};
        CHECK(threw_gev(
            [&] {
                (void)rgsafemath::SpdFactor::factor(semi, 2, rgsafemath::SpdFactor::row_major);
            },
            true));

        const double zero = 0.0;
        const double shifts[3] = {0.0, -1.0, 4.0};
        const auto shifted = rgsafemath::SpdFactor::factor_with_shifts(
            &zero, 1, rgsafemath::SpdFactor::col_major, shifts, 3);
        CHECK(shifted.second == 4.0);
        CHECK(shifted.first.lower()[0] == 2.0);
        CHECK(shifted.first.lambda_min_lower() == std::optional<double>(4.0));

        std::vector<double> into = {4.0, 2.0, 77.0, 5.0};
        const auto in_place =
            rgsafemath::SpdFactor::factor_into(into.data(), 2, rgsafemath::SpdFactor::col_major);
        CHECK(into[0] == 2.0 && into[1] == 1.0 && into[2] == 0.0 && into[3] == 2.0);
        CHECK(in_place.lower() == into);

        const double diag[4] = {1.0, 0.0, 0.0, 4.0};
        const auto scaled = rgsafemath::SpdFactor::factor_equilibrated(
            diag, 2, rgsafemath::SpdFactor::row_major, 0.0, 8, 1.0e-12);
        CHECK(scaled.scale().has_value());
        double solution[2] = {0.0, 0.0};
        const double rhs[2] = {1.0, 4.0};
        scaled.solve(rhs, solution, 1, rgsafemath::SpdFactor::col_major);
        CHECK(solution[0] == 1.0 && solution[1] == 1.0);
        CHECK(scaled.lambda_min_lower() == std::optional<double>(1.0));

        const double columns[4] = {4.0, 2.0, 99.0, 5.0};
        auto moved_from = rgsafemath::SpdFactor::factor(columns, 2, rgsafemath::SpdFactor::col_major);
        auto moved_to = std::move(moved_from);
        CHECK(moved_to.order() == rgsafemath::SpdFactor::col_major);
        CHECK(moved_to.shift() == 0.0);
        CHECK(std::isfinite(moved_to.log_det()));
        CHECK(threw_gev([&] { (void)moved_from.dimension(); }, false));
        const std::vector<double> several = {4.0, 2.0, 2.0, 5.0};
        std::vector<double> image(4);
        std::vector<double> back(4);
        moved_to.forward(several, image, 2, rgsafemath::SpdFactor::col_major);
        CHECK(image[0] == 2.0 && image[1] == 0.0 && image[2] == 1.0 && image[3] == 2.0);
        moved_to.backward(image, back, 2, rgsafemath::SpdFactor::col_major);
        CHECK(back[0] == 1.0 && back[1] == 0.0 && back[2] == 0.0 && back[3] == 1.0);
        const auto inv = moved_to.inverse(rgsafemath::SpdFactor::col_major);
        CHECK(inv[0] == 0.3125 && inv[1] == -0.125 && inv[2] == -0.125 && inv[3] == 0.25);

        const std::vector<double> short_row = {4.0, 2.0};
        CHECK(threw_gev(
            [&] {
                (void)rgsafemath::SpdFactor::factor(
                    std::span<const double>(short_row), 2, rgsafemath::SpdFactor::row_major);
            },
            false));
        CHECK(threw_gev(
            [&] { (void)rgsafemath::SpdFactor::factor(a, -2, rgsafemath::SpdFactor::row_major); },
            false));
        CHECK(threw_gev(
            [&] {
                (void)rgsafemath::SpdFactor::factor(
                    a, std::numeric_limits<std::ptrdiff_t>::max(), rgsafemath::SpdFactor::row_major);
            },
            false));
        CHECK(threw_gev(
            [&] { (void)rgsafemath::SpdFactor::factor(nullptr, 2, rgsafemath::SpdFactor::col_major); },
            false));
        CHECK(threw_gev(
            [&] { factor.forward(several.data(), image.data(), -1, rgsafemath::SpdFactor::row_major); },
            false));
        const auto empty = rgsafemath::SpdFactor::factor(nullptr, 0, rgsafemath::SpdFactor::row_major);
        CHECK(empty.log_det() == 0.0);
        CHECK(threw_gev([&] { (void)empty.cond_one_norm(); }, false));
        const double one = 1.0;
        const auto shifted_one = rgsafemath::SpdFactor::factor_with_shift(
            &one, 1, rgsafemath::SpdFactor::row_major, 3.0);
        CHECK(shifted_one.shift() == 3.0);
        CHECK(shifted_one.lower()[0] == 2.0);
    }

    std::cout << "C++20 API tests PASSED\n";
    return EXIT_SUCCESS;
}
