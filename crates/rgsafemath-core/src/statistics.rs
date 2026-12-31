// MIT License
// Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>

//! Functions behind error bars and tests, on double-double arithmetic (`no_std`, no
//! `libm` dependency).
//!
//! - [`ln_gamma_certified`]: `ln |Gamma(x)|` for every real `x`
//! - [`normal_cdf_certified`], [`normal_sf_certified`] and [`normal_pdf_certified`]: the
//!   probability below `x`, the one above it, and the density of the standard normal
//!   distribution
//! - [`normal_quantile_certified`] and [`normal_isf_certified`]: their inverses, from the
//!   probability below or above
//! - [`ln_beta_certified`]: `ln B(a, b)` for nonnegative arguments
//! - [`beta_inc_certified`]: both tails of the regularized incomplete beta function
//! - [`beta_quantile_certified`]: its inverse, the quantile of the beta distribution, as `x`
//!   and `1 - x`
//! - [`gamma_inc_certified`]: both tails of the regularized incomplete gamma function, and
//!   with them those of the gamma, chi-squared and Poisson distributions
//! - [`student_t_sf_certified`], [`student_t_cdf_certified`] and
//!   [`student_t_quantile_certified`]: the Student t distribution for a real number of
//!   degrees of freedom
//!
//! The error quoted with each function is the largest one found by a random search,
//! re-evaluated against 256-bit values. It is a measurement, not a proved bound. Output
//! bits do not depend on the architecture, nor on whether an FMA runs in hardware.
//!
//! # Choice of the methods
//!
//! **Gamma function.** The recurrence leads to an argument within 1/2 of 2, where the
//! power series about 2 has both zeros as exact factors. The formula of Lanczos (1964,
//! <https://doi.org/10.1137/0701008>) and Stirling's series after an upward shift (Hare
//! 1997, <https://doi.org/10.1006/jagm.1997.0881>) subtract rounded terms of the size of 1
//! there, which leaves no relative accuracy. Rational fits with the same factors exist
//! (Cody and Hillstrom 1967, <https://doi.org/10.2307/2004160>). Here the coefficients
//! `(zeta(k) - 1) / k` fall like `2^-k`, so a polynomial of degree 24 has a relative error
//! of 5e-23 and needs no division. Stirling's series takes over at 8.
//!
//! **Normal distribution.** `erfc(x / sqrt(2)) / 2` loses up to 700 ULP in the tail, because
//! the rounding error of `x / sqrt(2)` grows by the factor `x^2`. The kernels of
//! [`crate::special`] therefore run on the exact `x^2 / 2` and on `x / sqrt(2)` in
//! double-double. The quantile starts from the algorithm AS 241 of Wichura (1988,
//! <https://doi.org/10.2307/2347330>), which has a relative error of 1e-16 down to the
//! smallest subnormal probability. One Newton step with a residual in double-double then
//! suffices, where a start value with fewer digits needs a step of higher order.
//!
//! **Beta function.** The three large logarithms in
//! `ln Gamma(a) + ln Gamma(b) - ln Gamma(a + b)` cancel. Stirling's formula for them is
//! combined by hand, so that their large parts cancel before they are rounded, and a
//! divided difference gives what is left of its correction series. DiDonato and Morris
//! (1992, Algorithm 708, <https://doi.org/10.1145/131766.131776>) arrange the terms in the
//! same way for 14 digits. Eight steps of the recurrence lead a small argument above 8, and
//! one vector takes their logarithms.
//!
//! **Incomplete beta function.** Each tail has to keep its digits when it is small. For
//! `b x <= 3`, and for `a < 12` up to the mean, the power series in DiDonato and Morris gives
//! `ln I_x`, and `-expm1` of it is the other tail. Elsewhere the tail on the side of `x` away
//! from the mean is formed, and the other one is its complement, which is not small. This tail
//! is the integral of the density over the logarithm of the odds. The integrand is analytic,
//! so a Gauss-Legendre rule converges geometrically (Trefethen 2008,
//! <https://doi.org/10.1137/060659831>), and one fixed number of nodes serves every pair of
//! parameters. A vector takes eight terms of the series, or eight nodes of the rule, at a
//! time. A continued fraction (Lentz 1976, <https://doi.org/10.1364/AO.15.000668>) takes more
//! and more terms next to the mean as the parameters grow. The uniform asymptotic expansion
//! that replaces it there (Temme 1987, <https://doi.org/10.1137/0518118>) needs many
//! coefficients for more than 16 digits.
//!
//! **Quantile of the beta distribution.** The logarithm of either tail is a concave function of
//! `ln(x / (1 - x))`. Newton's method on it therefore converges from every start value, and its
//! next two terms cost no evaluation of the tail, because the density gives every derivative.
//! The first value comes from the expansion of Carter (1947,
//! <https://doi.org/10.1093/biomet/34.3-4.352>) about the normal quantile, as in the algorithm
//! AS 109 (Cran, Martin and Thomas 1977, <https://doi.org/10.2307/2346887>), and for small
//! parameters and far tails from the first terms of the power series. Where a parameter tends
//! to 0, `I_x` is nearly constant. An exact residual of the products of `a`, `b` and `p` keeps
//! the digits there.
//!
//! **Incomplete gamma function.** `P(a, x)` is the limit of `I_{x / b}(a, b)` for a growing
//! `b`, and the same methods give it: the power series for `ln P` where `a < 12` and `x` is at
//! most 3 or not above the mean, and the integral of the density over the logarithm of its
//! argument elsewhere. Procedures for 14 digits combine power series with a continued fraction
//! (Gautschi 1979, <https://doi.org/10.1145/355853.355863>) and with the uniform expansion for
//! large parameters (DiDonato and Morris 1986, <https://doi.org/10.1145/22721.23109>), which
//! have the limits named above.
//!
//! **Student t distribution.** The tail above `t > 0` is `I_x(nu / 2, 1 / 2) / 2` at
//! `x = nu / (nu + t^2)`. The same code runs on `x` and `1 - x` in double-double. The
//! quantile solves `ln P(T > t) = ln q` for `ln t` by Newton's method with a residual in
//! double-double. It starts from Hill (1970, Algorithm 396,
//! <https://doi.org/10.1145/355598.355600>), and for `nu < 3` from the first terms of the
//! power series.

// `!(x > 0)` is true when `x` is NaN, and that is how a domain check refuses NaN.
// The reversed comparison is false for NaN, so the tests stay in this form.
#![allow(clippy::neg_cmp_op_on_partial_ord)]

use crate::eft::{fma_dispatch, fma_f64, two_prod_fma};
use crate::elem::{
    PI_2_HI, abs_f64, copysign_f64, exp_fine_unscaled, exp_inline, expm1_dd, expm1_inline, ln_dd,
    ln_inline, ln_reduce, ln1p_certified, ln1p_dd, ln1p_dd_lanes, pow2_normal, quiet_nan,
    scale_pow2_exact_or_ro,
};
use crate::lanes::packed::{Eight, Job, dispatch};
use crate::lanes::{fast_two_sum, two_sum};
use crate::siam::sqrt_f64;
use crate::special::{
    INV_SQRT_PI_HI, abs_sinpi_dd, dd_add, dd_div, dd_mul, dd_sqrt, erf_ratio_dd, erfcx_pos_dd,
    exp_minus_dd, horner_dd,
};

mod series;
mod tail;
use series::{beta_series, gamma_series};
use tail::{beta_tail_integral, gamma_tail_integral, sum_of_lanes};

/// An unevaluated sum `hi + lo`.
type Dd = (f64, f64);

const TWO_M60: f64 = f64::from_bits(0x3c30_0000_0000_0000);

/// `sum_k c[k] x^k` for a number of terms that is a multiple of 4, as four interleaved
/// Horner schemes in `x^4`.
#[inline(always)]
fn polynomial<const N: usize>(c: &[u64; N], x: f64) -> f64 {
    let x2 = x * x;
    let x4 = x2 * x2;
    let mut sums = [0.0; 4];
    for row in c.as_chunks::<4>().0.iter().rev() {
        for (sum, &bits) in sums.iter_mut().zip(row) {
            *sum = fma_f64(*sum, x4, f64::from_bits(bits));
        }
    }
    let low = fma_f64(sums[1], x, sums[0]);
    let high = fma_f64(sums[3], x, sums[2]);
    fma_f64(high, x2, low)
}

#[inline(always)]
fn dd_sub(a: Dd, b: Dd) -> Dd {
    dd_add(a, (-b.0, -b.1))
}

/// `ln(q + q_lo)` for a positive double-double value.
#[inline(always)]
fn ln_of_dd(q: Dd) -> Dd {
    let (l, l_lo) = ln_dd(q.0);
    (l, l_lo + q.1 / q.0)
}

// ============================================================================
// 1. Logarithm of the gamma function
// ============================================================================

/// First coefficients of `ln Gamma(2 + z)` to ~106 bits: `1 - gamma` and
/// `(-1)^k (zeta(k) - 1) / k`.
const LN_GAMMA_HEAD: [(u64, u64); 4] = [
    (0x3fdb_0ee6_0720_93ce, 0x3c56_cb90_701f_bfab), // z^1
    (0x3fd4_a34c_c4a6_0fa6, 0x3c71_873d_8912_200c), // z^2
    (0xbfb1_3e00_1a55_7607, 0x3c5f_b68b_e2f8_821f), // z^3
    (0x3f95_1322_ac7d_8483, 0x3c3a_fc89_088c_b729), // z^4
];
/// Minimax coefficients of the remaining terms on `|z| <= 1/2`, fitted with the ones above
/// held at their exact values (`scripts/certify/kernel_tables_derive.py`).
const LN_GAMMA_TAIL: [u64; 20] = [
    0xbf7e_404f_c218_f5f1, // z^5
    0x3f67_add6_eadb_6c29, // z^6
    0xbf53_8ac5_c2bf_8f38, // z^7
    0x3f40_b36a_f863_a115, // z^8
    0xbf2d_3fd4_c76b_2f03, // z^9
    0x3f1a_127b_0f0b_8099, // z^10
    0xbf07_8de5_be5c_ca1c, // z^11
    0x3ef5_80dc_f27b_68ae, // z^12
    0xbee3_cbc9_29a6_1c07, // z^13
    0x3ed2_5979_6698_af3a, // z^14
    0xbec1_1b38_3eac_b0b6, // z^15
    0x3eb0_0668_7222_9013, // z^16
    0xbe9e_23fa_a290_4972, // z^17
    0x3e8c_7202_33c8_c8b9, // z^18
    0xbe7b_192c_083a_07b5, // z^19
    0x3e69_dee2_5cd7_3c11, // z^20
    0xbe56_e125_a19d_4e06, // z^21
    0x3e44_f4d9_c586_7e1f, // z^22
    0xbe3f_48c5_cd01_5b69, // z^23
    0x3e30_4481_a870_8910, // z^24
];

/// `1/12` to ~106 bits, the first coefficient of the correction `mu(x)` of Stirling's
/// formula in odd powers of `1/x`.
const STIRLING_FIRST_HI: f64 = f64::from_bits(0x3fb5_5555_5555_5555);
const STIRLING_FIRST_LO: f64 = f64::from_bits(0x3c55_5555_5555_5555);
/// Minimax coefficients of the terms that follow, for `x >= 8`
/// (`scripts/certify/kernel_tables_derive.py`).
const STIRLING_TAIL: [u64; 8] = [
    0xbf66_c16c_16c1_6c12, // x^-3
    0x3f4a_01a0_1a00_ffcc, // x^-5
    0xbf43_8138_11b8_3b61, // x^-7
    0x3f4b_951b_b605_08c7, // x^-9
    0xbf5f_69c0_6672_774e, // x^-11
    0x3f7a_2695_b2b8_fb48, // x^-13
    0xbf9c_73b6_8120_5858, // x^-15
    0x3fbc_54b7_4e7b_7f52, // x^-17
];

/// `ln(2 pi) / 2` to ~106 bits.
const HALF_LN_2PI_HI: f64 = f64::from_bits(0x3fed_67f1_c864_beb5);
const HALF_LN_2PI_LO: f64 = f64::from_bits(0xbc86_5b5a_1b7f_f5df);
/// `ln(pi / 2) / 2` to ~106 bits.
const HALF_LN_HALF_PI_HI: f64 = f64::from_bits(0x3fcc_e6bb_25aa_1316);
const HALF_LN_HALF_PI_LO: f64 = f64::from_bits(0xbc5d_cd49_c8e5_aff6);

/// The largest argument whose `ln Gamma` rounds to a finite binary64 number.
const LN_GAMMA_MAX_ARGUMENT: f64 = f64::from_bits(0x7f57_54d9_278b_51a7);

/// `ln Gamma(2 + z)` for `|z| <= 1/2`, with `z` as an exact factor.
///
/// The terms up to `z^4` keep their low parts. What follows is below 0.2% of the result.
#[inline(always)]
fn ln_gamma_near_two(z: f64) -> Dd {
    let [c1, c2, c3, c4] = LN_GAMMA_HEAD.map(|(hi, lo)| (f64::from_bits(hi), f64::from_bits(lo)));
    let (y, y_lo) = fast_two_sum(c4.0, z * polynomial(&LN_GAMMA_TAIL, z));
    let mut y = (y, y_lo + c4.1);
    for c in [c3, c2, c1] {
        y = horner_dd(y, (z, 0.0), c);
    }
    dd_mul(y, (z, 0.0))
}

/// `mu(x) = ln Gamma(x) - (x - 1/2) ln(x) + x - ln(2 pi) / 2` for `x >= 8`, where it is at
/// most 0.0105. The absolute error is about `2^-70`.
#[inline(always)]
fn stirling_correction(x: Dd) -> Dd {
    let r = dd_div((1.0, 0.0), x);
    let (first, first_lo) = dd_mul(r, (STIRLING_FIRST_HI, STIRLING_FIRST_LO));
    let w = r.0 * r.0;
    (first, first_lo + r.0 * w * polynomial(&STIRLING_TAIL, w))
}

/// `c + mu` for a constant `c` of at least 0.1 in magnitude.
#[inline(always)]
fn add_correction((c, c_lo): Dd, (mu, mu_lo): Dd) -> Dd {
    let (s, s_lo) = fast_two_sum(c, mu);
    (s, s_lo + (c_lo + mu_lo))
}

/// `x (ln(x) - 1)` and `ln(x)` for `x >= 8`.
///
/// Every partial sum of Stirling's formula that starts with the product is smaller than
/// the product, so none of them overflows before the result does.
#[inline(always)]
fn stirling_main(x: f64) -> (Dd, Dd) {
    let l = ln_dd(x);
    let (m, m_lo) = fast_two_sum(l.0, -1.0);
    (dd_mul((x, 0.0), (m, m_lo + l.1)), l)
}

/// `ln Gamma(x)` for `x >= 8`.
#[inline(always)]
fn ln_gamma_stirling(x: f64) -> Dd {
    let (main, l) = stirling_main(x);
    let sum = dd_add(main, (-0.5 * l.0, -0.5 * l.1));
    let constant = (HALF_LN_2PI_HI, HALF_LN_2PI_LO);
    dd_add(sum, add_correction(constant, stirling_correction((x, 0.0))))
}

/// `ln |Gamma(x)|` for `-18 < x < 8` and `|x| >= 2^-60`, infinite at a pole.
///
/// The recurrence `Gamma(x + 1) = x Gamma(x)` leads to an argument within 1/2 of 2. All of its
/// factors but `1 + z` are binary64 numbers, and one logarithm takes their product.
#[inline(always)]
fn ln_gamma_shifted(x: f64) -> Dd {
    let mut q = (1.0, 0.0);
    if x >= 1.5 {
        // Gamma(x) = (x - 1) (x - 2) ... f Gamma(f) with f in [1.5, 2.5)
        let mut f = x;
        while f >= 2.5 {
            f -= 1.0;
            q = dd_mul(q, (f, 0.0));
        }
        let near_two = ln_gamma_near_two(f - 2.0);
        return if x < 2.5 {
            near_two
        } else {
            dd_add(ln_of_dd(q), near_two)
        };
    }
    // Gamma(x) = Gamma(2 + z) / (x (x + 1) ... (z + 1))
    let mut z = x;
    while z < -0.5 {
        q = dd_mul(q, (z, 0.0));
        z += 1.0;
    }
    if z == 0.0 {
        return (f64::INFINITY, 0.0);
    }
    if z < 0.5 {
        q = dd_mul(q, (z, 0.0));
    } else {
        z -= 1.0;
    }
    q = dd_mul(q, two_sum(1.0, z));
    dd_sub(
        ln_gamma_near_two(z),
        ln_of_dd(if q.0 < 0.0 { (-q.0, -q.1) } else { q }),
    )
}

/// `ln |Gamma(x)|` for `x <= -18` from `Gamma(-y) Gamma(y) = -pi / (y sin(pi y))`, infinite
/// at a pole.
#[inline(always)]
fn ln_gamma_reflected(x: f64) -> Dd {
    let y = -x;
    // From 2^52 on, every binary64 number is an integer.
    let s = if y < 4_503_599_627_370_496.0 {
        abs_sinpi_dd(y)
    } else {
        (0.0, 0.0)
    };
    if s.0 == 0.0 {
        return (f64::INFINITY, 0.0);
    }
    let (main, l) = stirling_main(y);
    let sum = dd_add(dd_add(main, (0.5 * l.0, 0.5 * l.1)), ln_of_dd(s));
    let constant = (-HALF_LN_HALF_PI_HI, -HALF_LN_HALF_PI_LO);
    let (hi, lo) = dd_add(sum, add_correction(constant, stirling_correction((y, 0.0))));
    (-hi, -lo)
}

/// Body of [`ln_gamma_certified`].
#[inline(always)]
fn ln_gamma_inline(x: f64) -> f64 {
    if x.is_nan() {
        return quiet_nan(x);
    }
    if x > LN_GAMMA_MAX_ARGUMENT || x == 0.0 {
        return f64::INFINITY;
    }
    let (hi, lo) = if x >= 8.0 {
        ln_gamma_stirling(x)
    } else if abs_f64(x) < TWO_M60 {
        // Gamma(x) = 1 / x to 2^-60
        let (l, l_lo) = ln_dd(abs_f64(x));
        (-l, -l_lo)
    } else if x > -18.0 {
        ln_gamma_shifted(x)
    } else {
        ln_gamma_reflected(x)
    };
    hi + lo
}

fma_dispatch! {
    /// Logarithm of the absolute value of the gamma function, `ln |Gamma(x)|`, for every
    /// real `x`. It is infinite at zero and at the negative integers.
    ///
    /// The largest error found is `0.506 ULP`, next to the zeros at 1 and 2 too. Below
    /// `x = -2` the function has two zeros between any two poles. There an absolute error
    /// of `2^-63` (`1.1e-19`) comes on top.
    pub fn ln_gamma_certified(x: f64) -> f64 => ln_gamma_inline;
}

// ============================================================================
// 2. Normal distribution
// ============================================================================

/// `1 / sqrt(2)` to ~106 bits.
const INV_SQRT_2_HI: f64 = f64::from_bits(0x3fe6_a09e_667f_3bcd);
const INV_SQRT_2_LO: f64 = f64::from_bits(0xbc8b_dd34_13b2_6456);
/// `1 / sqrt(2 pi)` to ~106 bits.
const INV_SQRT_2PI_HI: f64 = f64::from_bits(0x3fd9_8845_33d4_3651);
const INV_SQRT_2PI_LO: f64 = f64::from_bits(0xbc7c_bc0d_30eb_fd15);

/// Numerator and denominator of the algorithm AS 241 (PPND16) of Wichura (1988,
/// <https://doi.org/10.2307/2347330>) for `|p - 1/2| <= 0.425`, with
/// `r = 0.425^2 - (p - 1/2)^2`.
const QUANTILE_CENTER: [[u64; 8]; 2] = [
    [
        0x400b_18d9_1e9e_ef75, // r^0
        0x4060_a488_8b1a_436e, // r^1
        0x409e_ce5d_2213_c0cc, // r^2
        0x40ca_d1d8_cd4e_e71d, // r^3
        0x40e6_6c3e_869b_752a, // r^4
        0x40f0_6c1c_55b7_8f20, // r^5
        0x40e0_52d2_6b2e_45e4, // r^6
        0x40a3_9a29_6f7d_925e, // r^7
    ],
    [
        0x3ff0_0000_0000_0000, // r^0
        0x4045_281b_386e_1ab5, // r^1
        0x4085_797e_fdc8_b3f7, // r^2
        0x40b5_1232_2e75_c89f, // r^3
        0x40d4_b772_d5d6_5266, // r^4
        0x40e3_317c_aa64_f4be, // r^5
        0x40dc_0e45_7cb1_ae76, // r^6
        0x40b4_6a7e_ca98_4b69, // r^7
    ],
];
/// The same for smaller tail probabilities `t >= exp(-25)`, with
/// `r = sqrt(-ln(t)) - 1.6`.
const QUANTILE_MIDDLE: [[u64; 8]; 2] = [
    [
        0x3ff6_c665_fde9_526a, // r^0
        0x4012_8577_48ca_b19b, // r^1
        0x4017_13f7_1462_256a, // r^2
        0x400d_2ecb_1a3d_02c4, // r^3
        0x3ff4_53cc_0853_75b2, // r^4
        0x3fce_f2ab_b9b8_5c37, // r^5
        0x3f97_44eb_6c45_ec67, // r^6
        0x3f49_615a_c0b7_ace9, // r^7
    ],
    [
        0x3ff0_0000_0000_0000, // r^0
        0x4000_6cef_bb46_a449, // r^1
        0x3ffa_d278_e652_6633, // r^2
        0x3fe6_1292_f233_85c9, // r^3
        0x3fc2_f512_3394_f040, // r^4
        0x3f8f_207a_7eab_17bf, // r^5
        0x3f41_f18c_bfdf_2728, // r^6
        0x3e12_0d3f_6864_39e4, // r^7
    ],
];
/// The same for `t < exp(-25)`, with `r = sqrt(-ln(t)) - 5`.
const QUANTILE_FAR: [[u64; 8]; 2] = [
    [
        0x401a_a1b1_c13e_e526, // r^0
        0x4015_daea_6e87_5003, // r^1
        0x3ffc_8ea6_461f_a445, // r^2
        0x3fd2_fad9_3152_55cf, // r^3
        0x3f9b_2b41_193b_4ee7, // r^4
        0x3f54_5c19_0842_5345, // r^5
        0x3efc_6ec6_cc59_e02a, // r^6
        0x3e8a_fb74_d693_bf93, // r^7
    ],
    [
        0x3ff0_0000_0000_0000, // r^0
        0x3fe3_31d3_4fc7_d77f, // r^1
        0x3fc1_86eb_1834_43fb, // r^2
        0x3f8e_76f9_3215_462a, // r^3
        0x3f49_c8bc_979d_c5d7, // r^4
        0x3ef3_5c2c_4963_74bf, // r^5
        0x3e83_1446_f740_b9e0, // r^6
        0x3ce2_69bf_f1f8_c190, // r^7
    ],
];

/// `N(r) / D(r)` from the coefficients of the numerator and the denominator.
#[inline(always)]
fn rational([n, d]: &[[u64; 8]; 2], r: f64) -> f64 {
    polynomial(n, r) / polynomial(d, r)
}

/// The probability between 0 and `x`, `erf(x / sqrt(2)) / 2`, for `|x| <= 0.7`.
#[inline(always)]
fn normal_center_dd(x: f64) -> Dd {
    let ratio = erf_ratio_dd(two_prod_fma(0.5 * x, x));
    let half_inv_sqrt_2 = (0.5 * INV_SQRT_2_HI, 0.5 * INV_SQRT_2_LO);
    dd_mul((x, 0.0), dd_mul(half_inv_sqrt_2, ratio))
}

/// The probability above `x`, `exp(-x^2 / 2) erfcx(x / sqrt(2)) / 2 = (hi + lo) * 2^m`,
/// and `exp(-x^2 / 2) / 2^m`, for `0.5 < x <= 38.6`.
#[inline(always)]
fn normal_tail_dd(x: f64) -> (Dd, f64, i32) {
    let (z, z_err) = two_prod_fma(x, INV_SQRT_2_HI);
    let z_lo = fma_f64(x, INV_SQRT_2_LO, z_err);
    let (w, w_lo) = erfcx_pos_dd(z);
    // erfcx'(z) = 2 (z erfcx(z) - 1 / sqrt(pi))
    let slope = 2.0 * fma_f64(z, w, -INV_SQRT_PI_HI);
    let (e, m) = exp_minus_dd(two_prod_fma(0.5 * x, x));
    let tail = dd_mul(e, (0.5 * w, 0.5 * fma_f64(z_lo, slope, w_lo)));
    (tail, e.0, m)
}

/// Body of [`normal_sf_certified`].
#[inline(always)]
fn normal_sf_inline(x: f64) -> f64 {
    let ax = abs_f64(x);
    if ax < TWO_M60 {
        return 0.5;
    }
    if ax <= 0.7 {
        let (c, c_lo) = normal_center_dd(-x);
        let (s, s_lo) = fast_two_sum(0.5, c);
        return s + (s_lo + c_lo);
    }
    if x.is_nan() {
        return quiet_nan(x);
    }
    // The tail is below 2^-1075.
    if x > 38.6 {
        return 0.0;
    }
    // The tail is below 2^-54.
    if x < -8.3 {
        return 1.0;
    }
    let ((t, t_lo), _, m) = normal_tail_dd(ax);
    if x > 0.0 {
        return scale_pow2_exact_or_ro(t, t_lo, m);
    }
    let scale = pow2_normal(m);
    let (s, s_lo) = fast_two_sum(1.0, -t * scale);
    s + (s_lo - t_lo * scale)
}

fma_dispatch! {
    /// Probability that a standard normal variable exceeds `x`,
    /// `erfc(x / sqrt(2)) / 2`, down to subnormal underflow near `x = 38.5`. The largest
    /// error found is `0.511 ULP`.
    pub fn normal_sf_certified(x: f64) -> f64 => normal_sf_inline;
}

/// Body of [`normal_cdf_certified`].
#[inline(always)]
fn normal_cdf_inline(x: f64) -> f64 {
    normal_sf_inline(-x)
}

fma_dispatch! {
    /// Probability that a standard normal variable is below `x`. The same bits as
    /// [`normal_sf_certified`] at `-x`.
    pub fn normal_cdf_certified(x: f64) -> f64 => normal_cdf_inline;
}

/// Body of [`normal_pdf_certified`].
#[inline(always)]
fn normal_pdf_inline(x: f64) -> f64 {
    if x.is_nan() {
        return quiet_nan(x);
    }
    // The density is below 2^-1075.
    if abs_f64(x) > 38.6 {
        return 0.0;
    }
    let (e, m) = exp_minus_dd(two_prod_fma(0.5 * x, x));
    let (d, d_lo) = dd_mul(e, (INV_SQRT_2PI_HI, INV_SQRT_2PI_LO));
    scale_pow2_exact_or_ro(d, d_lo, m)
}

fma_dispatch! {
    /// Density of the standard normal distribution, `exp(-x^2 / 2) / sqrt(2 pi)`. The
    /// largest error found is `0.502 ULP`.
    pub fn normal_pdf_certified(x: f64) -> f64 => normal_pdf_inline;
}

/// `|x|` for `q = |p - 1/2|` and the smaller tail probability `t = 1/2 - q`, with a
/// relative error of about 1e-16.
#[inline(always)]
fn normal_quantile_start(q: f64, t: f64) -> f64 {
    if q <= 0.425 {
        return q * rational(&QUANTILE_CENTER, 0.180_625 - q * q);
    }
    let r = sqrt_f64(-ln_inline(t));
    if r <= 5.0 {
        rational(&QUANTILE_MIDDLE, r - 1.6)
    } else {
        rational(&QUANTILE_FAR, r - 5.0)
    }
}

/// Body of [`normal_quantile_certified`].
#[inline(always)]
fn normal_quantile_inline(p: f64) -> f64 {
    if !(p > 0.0 && p < 1.0) {
        return if p == 0.0 {
            f64::NEG_INFINITY
        } else if p == 1.0 {
            f64::INFINITY
        } else {
            f64::NAN
        };
    }
    // t is exact for every p, and the difference for t >= 1/4.
    let signed = p - 0.5;
    let q = abs_f64(signed);
    let t = if signed < 0.0 { p } else { 1.0 - p };
    let x = normal_quantile_start(q, t);
    // One Newton step. Its error is about x^3 1e-32.
    let step = if t >= 0.25 {
        let (c, c_lo) = normal_center_dd(x);
        ((q - c) - c_lo) / (INV_SQRT_2PI_HI * exp_inline(-0.5 * x * x))
    } else {
        let ((s, s_lo), e, m) = normal_tail_dd(x);
        // t / 2^m in two exact steps, because 2^-m can overflow.
        let half = m / 2;
        let t = t * pow2_normal(-half) * pow2_normal(half - m);
        ((s - t) + s_lo) / (INV_SQRT_2PI_HI * e)
    };
    copysign_f64(x + step, signed)
}

fma_dispatch! {
    /// Quantile of the standard normal distribution: the `x` with
    /// `normal_cdf(x) = p`. It is infinite at 0 and 1, and NaN outside of `[0, 1]`. The
    /// largest error found is `0.508 ULP`.
    ///
    /// For a probability near 1, use [`normal_isf_certified`] with the small tail
    /// probability above `x`.
    pub fn normal_quantile_certified(p: f64) -> f64 => normal_quantile_inline;
}

/// Body of [`normal_isf_certified`].
#[inline(always)]
fn normal_isf_inline(q: f64) -> f64 {
    // A subtraction, so that the zero at q = 1/2 is +0.
    0.0 - normal_quantile_inline(q)
}

fma_dispatch! {
    /// The `x` that a standard normal variable exceeds with probability `q`, the inverse
    /// of [`normal_sf_certified`]. The negative of [`normal_quantile_certified`] at `q`,
    /// which keeps every digit of a small `q`.
    pub fn normal_isf_certified(q: f64) -> f64 => normal_isf_inline;
}

// ============================================================================
// 3. Beta function
// ============================================================================

const ONE: Dd = (1.0, 0.0);
const TWO_M7: f64 = 0.007_812_5;
const TWO_80: f64 = f64::from_bits(0x44f0_0000_0000_0000);

/// `1/3` to ~106 bits.
const ONE_THIRD_HI: f64 = f64::from_bits(0x3fd5_5555_5555_5555);
const ONE_THIRD_LO: f64 = f64::from_bits(0x3c75_5555_5555_5555);

/// `(-1)^k / k` for `k = 5..=12`, the coefficients of `u - ln(1 + u)`.
const LN1P_GAP_TAIL: [u64; 8] = {
    let mut c = [0; 8];
    let mut i = 0;
    while i < 8 {
        let inverse = 1.0 / (i + 5) as f64;
        c[i] = (if i % 2 == 0 { -inverse } else { inverse }).to_bits();
        i += 1;
    }
    c
};

/// `a / b` for two binary64 numbers. Unlike [`dd_div`] it cannot overflow before the
/// quotient does.
#[inline(always)]
fn quotient(a: f64, b: f64) -> Dd {
    let q = a / b;
    fast_two_sum(q, fma_f64(-q, b, a) / b)
}

/// `u - ln(1 + u)` for `|u| <= 2^-7`. The degree-12 tail sits below the last place of
/// the double-double value.
#[inline(always)]
fn ln1p_gap_series(u: Dd) -> Dd {
    let y = fast_two_sum(0.25, u.0 * polynomial(&LN1P_GAP_TAIL, u.0));
    let y = horner_dd(y, u, (-ONE_THIRD_HI, -ONE_THIRD_LO));
    let y = horner_dd(y, u, (0.5, 0.0));
    dd_mul(dd_mul(u, u), y)
}

/// `ln(x)` for a positive double-double value. The extra residual makes this finer than
/// [`ln_dd`], which stops at the table term.
#[inline(always)]
fn ln_fine(x: Dd) -> Dd {
    let (t, t_lo, r) = ln_reduce(x.0);
    let r_lo = x.1 / x.0 * (1.0 + r);
    let (gap, gap_lo) = ln1p_gap_series((r, r_lo));
    let (s, s_lo) = two_sum(t, r);
    let (l, l_lo) = two_sum(s, -gap);
    fast_two_sum(l, l_lo + (s_lo + (r_lo + (t_lo - gap_lo))))
}

/// [`ln_fine`] of one finite positive number, with the same bits and no division.
#[inline(always)]
pub(crate) fn ln_fine_of(x: f64) -> Dd {
    let (t, t_lo, r) = ln_reduce(x);
    // ln1p_gap_series((r, 0.0)) without the products with zero.
    let mut y = fast_two_sum(0.25, r * polynomial(&LN1P_GAP_TAIL, r));
    for c in [(-ONE_THIRD_HI, -ONE_THIRD_LO), (0.5, 0.0)] {
        let (p, p_err) = two_prod_fma(y.0, r);
        let (s, s_err) = fast_two_sum(c.0, p);
        y = (s, s_err + (fma_f64(y.1, r, p_err) + c.1));
    }
    let (gap, gap_lo) = dd_mul(two_prod_fma(r, r), y);
    let (s, s_lo) = two_sum(t, r);
    let (l, l_lo) = two_sum(s, -gap);
    fast_two_sum(l, l_lo + (s_lo + (t_lo - gap_lo)))
}

/// `ln(v)` for `v = 1 + u`, with a small relative error for a small `u` too.
#[inline(always)]
fn ln1p_fine(u: Dd, v: Dd) -> Dd {
    if abs_f64(u.0) <= TWO_M7 {
        dd_sub(u, ln1p_gap_series(u))
    } else {
        ln_fine(v)
    }
}

/// `mu(c) - mu(s)` for `s = c + a >= c >= 8` and `h = a / c`, where `mu` is the correction
/// that [`stirling_correction`] returns.
///
/// `1/c - 1/s = h / s` is a factor of the difference. The other one comes from Horner's
/// scheme for the divided difference of a polynomial.
#[inline(always)]
fn stirling_correction_drop(c: Dd, s: Dd, h: Dd) -> Dd {
    let d = dd_div(h, s);
    let (r, t) = (1.0 / c.0, 1.0 / s.0);
    let (p, q) = (r * r, t * t);
    let (mut value, mut slope) = (0.0, 0.0);
    for &bits in STIRLING_TAIL.iter().rev() {
        slope = fma_f64(slope, q, value);
        value = fma_f64(value, p, f64::from_bits(bits));
    }
    slope = fma_f64(slope, q, value);
    let tail = d.0 * (value * p + t * (r + t) * slope);
    let (first, first_lo) = dd_mul(d, (STIRLING_FIRST_HI, STIRLING_FIRST_LO));
    (first, first_lo + tail)
}

/// The sum of `ln(1 + a / (b + k))` for `k` from 0 to 7.
#[derive(Clone, Copy)]
struct EightSteps {
    a: f64,
    b: f64,
}

impl Job for EightSteps {
    type Out = Dd;

    #[inline(always)]
    fn run<E: Eight>(self) -> Dd {
        let k = E::load(&[0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0]);
        let (a, (d, d_lo)) = if self.b < TINY_PARAMETER {
            // Scale lane 0 (k = 0) by 2^TINY_SHIFT so 1 / d never overflows and
            // fma(-t, d, a) stays normal for subnormal inputs down to 2^-1074.
            let scale = pow2_normal(TINY_SHIFT);
            let a_lanes = E::load(&[
                self.a * scale,
                self.a,
                self.a,
                self.a,
                self.a,
                self.a,
                self.a,
                self.a,
            ]);
            let b_lanes = E::load(&[
                self.b * scale,
                self.b,
                self.b,
                self.b,
                self.b,
                self.b,
                self.b,
                self.b,
            ]);
            (a_lanes, two_sum(b_lanes, k))
        } else {
            (E::splat(self.a), two_sum(E::splat(self.b), k))
        };
        let inverse = E::splat(1.0) / d;
        let t = a * inverse;
        let left = (-t).fma(d, a) - t * d_lo;
        let (l, l_lo) = ln1p_dd_lanes(t, left * inverse);
        sum_of_lanes(l, l_lo)
    }
}

/// `ln Gamma(b) - ln Gamma(a + b)` for `0 < a < 12` and `b >= min(a, 1)`. The large terms
/// cancel before they are rounded, so the difference keeps its leading digits.
///
/// Stirling's formula gives the difference at `c >= 8`, with its large terms cancelled by
/// hand. For a smaller `b`, eight steps of the recurrence lead to `c = b + 8`.
#[inline(always)]
fn ln_gamma_drop(b: f64, a: f64) -> Dd {
    if b > TWO_80 {
        // The next term a (a - 1) / (2 b) is below the last place of a double-double
        // value of size `a`: `b` exceeds 2^80 and `a` is below 12.
        let l = ln_fine_of(b);
        return dd_mul((a, 0.0), (-l.0, -l.1));
    }
    let near = b < 8.0;
    let c = if near { fast_two_sum(8.0, b) } else { (b, 0.0) };
    let h = dd_div((a, 0.0), c);
    let s = dd_add(c, (a, 0.0));
    let (l, l_lo) = ln_fine(c);
    let (m, m_lo) = fast_two_sum(l, -1.0);
    let falling = dd_add(
        dd_mul(dd_add(s, (-0.5, 0.0)), ln1p_fine(h, dd_add(ONE, h))),
        dd_mul((a, 0.0), (m, m_lo + l_lo)),
    );
    let drop = dd_sub(stirling_correction_drop(c, s, h), falling);
    if near {
        dd_add(drop, dispatch(EightSteps { a, b }))
    } else {
        drop
    }
}

/// `ln(a B(a, b))` for `0 < a < 8` and `a <= b`, which stays finite for `a -> 0`.
#[inline(always)]
fn ln_beta_times_small(a: f64, b: f64) -> Dd {
    // ln Gamma(1 + a) is the negative of the second difference.
    dd_sub(ln_gamma_drop(b, a), ln_gamma_drop(1.0, a))
}

/// `mu(a) + mu(b) - mu(a + b)` for `8 <= a <= b` and `h = a / b`, the correction of Stirling's
/// formula for the beta function.
#[inline(always)]
fn beta_correction(a: f64, b: f64, h: Dd) -> Dd {
    let mu = stirling_correction((a, 0.0));
    if b > TWO_80 {
        return mu;
    }
    dd_add(mu, stirling_correction_drop((b, 0.0), two_sum(b, a), h))
}

/// `ln B(a, b)` for `8 <= a <= b` and `a <= 2^1004`, from Stirling's formula with its large
/// terms cancelled by hand. The terms that are left have the same sign.
#[inline(always)]
fn ln_beta_large(a: f64, b: f64) -> Dd {
    let h = quotient(a, b);
    let u = dd_mul(two_sum(a, -0.5), ln_fine(dd_add(ONE, quotient(b, a))));
    let v = dd_mul((b, 0.0), ln1p_fine(h, dd_add(ONE, h)));
    let l = ln_fine_of(b);
    let mu = beta_correction(a, b, h);
    let falling = dd_add(dd_add((0.5 * l.0, 0.5 * l.1), u), v);
    dd_sub(
        add_correction((HALF_LN_2PI_HI, HALF_LN_2PI_LO), mu),
        falling,
    )
}

/// Body of [`ln_beta_certified`].
#[inline(always)]
fn ln_beta_inline(a: f64, b: f64) -> f64 {
    const TWO_1000: f64 = f64::from_bits(0x7e70_0000_0000_0000);
    const TWO_20: f64 = 1_048_576.0;
    if !(a >= 0.0 && b >= 0.0) {
        return f64::NAN;
    }
    let (a, b) = if a <= b { (a, b) } else { (b, a) };
    if a == 0.0 {
        return f64::INFINITY;
    }
    if b == f64::INFINITY {
        return f64::NEG_INFINITY;
    }
    // B(a, 1) = 1 / a
    if a == 1.0 || b == 1.0 {
        return 0.0 - ln_inline(a * b);
    }
    if a < 8.0 {
        let (hi, lo) = dd_sub(ln_beta_times_small(a, b), ln_fine_of(a));
        return hi + lo;
    }
    // ln B(a, b) is proportional to (a, b) up to terms far below its last place.
    let scale = if a > TWO_1000 { TWO_20 } else { 1.0 };
    let (hi, lo) = ln_beta_large(a / scale, b / scale);
    (hi + lo) * scale
}

fma_dispatch! {
    /// Logarithm of the beta function, `ln B(a, b)` with
    /// `B(a, b) = Gamma(a) Gamma(b) / Gamma(a + b)`, for `a, b >= 0`. The same bits for
    /// `(b, a)`. It is infinite where an argument is 0, minus infinity where the larger one
    /// is infinite, and NaN for a negative argument.
    ///
    /// The largest error found is `0.501 ULP`. The function vanishes on a curve through
    /// `(1, 1)`. Next to it an absolute error of `2^-70` (`8.5e-22`) comes on top.
    pub fn ln_beta_certified(a: f64, b: f64) -> f64
        => #[inline(never)] ln_beta_inline;
}

// ============================================================================
// 4. Regularized incomplete beta function, both tails
// ============================================================================

/// The largest parameter of the incomplete beta and gamma functions, `2^900`.
const LARGEST_PARAMETER: f64 = f64::from_bits(0x7830_0000_0000_0000);
/// The products of a parameter below `2^-900` can lose digits. It takes the factor
/// `2^TINY_SHIFT` first.
const TINY_PARAMETER: f64 = f64::from_bits(0x07b0_0000_0000_0000);
const TINY_SHIFT: i32 = 200;

/// `1/2!` to `1/6!` to ~106 bits, the first coefficients of `exp(t) - 1 - t`.
const EXPM1_GAP_HEAD: [(u64, u64); 5] = [
    (0x3fe0_0000_0000_0000, 0x0000_0000_0000_0000), // t^2
    (0x3fc5_5555_5555_5555, 0x3c65_5555_5555_5555), // t^3
    (0x3fa5_5555_5555_5555, 0x3c45_5555_5555_5555), // t^4
    (0x3f81_1111_1111_1111, 0x3c01_1111_1111_1111), // t^5
    (0x3f56_c16c_16c1_6c17, 0xbbef_49f4_9f49_f49f), // t^6
];
/// `1/7!` to `1/18!`. Every factorial here is a binary64 number.
const EXPM1_GAP_TAIL: [u64; 12] = {
    let mut c = [0; 12];
    let mut factorial = 720.0;
    let mut i = 0;
    while i < 12 {
        factorial *= (i + 7) as f64;
        c[i] = (1.0 / factorial).to_bits();
        i += 1;
    }
    c
};

#[inline(always)]
fn dd_neg((hi, lo): Dd) -> Dd {
    (-hi, -lo)
}

/// `(v.0 + v.1) * 2^m`, so that a probability below the range of binary64 keeps its digits.
#[derive(Clone, Copy)]
struct Scaled {
    v: Dd,
    m: i32,
}

impl Scaled {
    #[inline(always)]
    fn times(self, factor: Dd) -> Self {
        Self {
            v: dd_mul(self.v, factor),
            m: self.m,
        }
    }

    /// `self * 2^m`
    #[inline(always)]
    fn times_pow2(self, m: i32) -> Self {
        Self {
            v: self.v,
            m: self.m + m,
        }
    }

    /// `1 - self` for a value between 0 and 1.
    #[inline(always)]
    fn complement(self) -> Dd {
        if self.m < -120 {
            return ONE;
        }
        let scale = pow2_normal(self.m);
        let (s, s_lo) = two_sum(1.0, -self.v.0 * scale);
        fast_two_sum(s, s_lo - self.v.1 * scale)
    }

    /// The nearest binary64 number, rounded once.
    #[inline(always)]
    fn round(self) -> f64 {
        if self.m == 0 {
            self.v.0 + self.v.1
        } else {
            scale_pow2_exact_or_ro(self.v.0, self.v.1, self.m)
        }
    }
}

impl From<Dd> for Scaled {
    #[inline(always)]
    fn from(v: Dd) -> Self {
        Self { v, m: 0 }
    }
}

/// `ln(tail / p)`, with a small relative error where the two are close.
#[inline(always)]
fn ln_ratio(tail: Scaled, p: f64) -> f64 {
    if tail.m < -2000 {
        return f64::NEG_INFINITY;
    }
    // p / 2^m in two exact steps, because 2^-m can overflow.
    let step = tail.m / 2;
    let goal = p * pow2_normal(-step) * pow2_normal(step - tail.m);
    let excess = ((tail.v.0 - goal) + tail.v.1) / goal;
    if abs_f64(excess) <= 0.5 {
        let (l, l_lo) = ln1p_dd(excess, 0.0);
        l + l_lo
    } else {
        ln_inline(tail.v.0 / goal)
    }
}

/// `exp(x)` for `x <= 1`. A value below `exp(-2000)` is 0.
#[inline(always)]
fn exp_scaled((x, x_lo): Dd) -> Scaled {
    if x < -2000.0 {
        return Scaled::from((0.0, 0.0));
    }
    let (v, m) = exp_fine_unscaled(x);
    Scaled {
        v: dd_mul(v, (1.0, x_lo)),
        m,
    }
}

/// `1 - exp(l)` for `l <= 0`, with a small relative error next to 0 too.
#[inline(always)]
fn one_minus_exp(l: Dd) -> Dd {
    if l.0 < -0.5 {
        return exp_scaled(l).complement();
    }
    let (gap, gap_lo) = expm1_gap(l.0);
    let (s, s_lo) = two_sum(-l.0, -gap);
    fast_two_sum(s, s_lo - (gap_lo + l.1 * (1.0 - s)))
}

/// `exp(t) - 1 - t` for `|t| <= 700`, with a small relative error.
#[inline(always)]
fn expm1_gap(t: f64) -> Dd {
    if abs_f64(t) > 0.25 {
        let (e, e_lo) = expm1_dd(t);
        let (s, s_lo) = two_sum(e, -t);
        return fast_two_sum(s, s_lo + e_lo);
    }
    let [c2, c3, c4, c5, c6] =
        EXPM1_GAP_HEAD.map(|(hi, lo)| (f64::from_bits(hi), f64::from_bits(lo)));
    let (y, y_lo) = fast_two_sum(c6.0, t * polynomial(&EXPM1_GAP_TAIL, t));
    let mut y = (y, y_lo + c6.1);
    for c in [c5, c4, c3, c2] {
        y = horner_dd(y, (t, 0.0), c);
    }
    dd_mul(two_prod_fma(t, t), y)
}

/// `u - ln(1 + u)` for `v = 1 + u`, with a small relative error.
#[inline(always)]
fn ln1p_gap(u: Dd, v: Dd) -> Dd {
    if abs_f64(u.0) <= TWO_M7 {
        ln1p_gap_series(u)
    } else {
        dd_sub(u, ln_fine(v))
    }
}

/// `ln(p)` for `p + q = 1`.
#[inline(always)]
fn ln_part(p: Dd, q: Dd) -> Dd {
    ln1p_fine(dd_neg(q), p)
}

/// `ln(c B(a, b))` for one or both of `c = a` and `c = b`. It tends to 0 with `c`.
#[inline(always)]
fn ln_beta_times<const N: usize>(a: f64, b: f64, factors: [f64; N]) -> [Dd; N] {
    let (small, large) = if a <= b { (a, b) } else { (b, a) };
    if small >= 8.0 {
        let l = ln_beta_large(small, large);
        return factors.map(|c| dd_add(l, ln_fine_of(c)));
    }
    let l = ln_beta_times_small(small, large);
    factors.map(|c| {
        if c == small {
            l
        } else {
            dd_add(l, dd_sub(ln_fine_of(c), ln_fine_of(small)))
        }
    })
}

/// `a y - b x` for binary64 numbers `a`, `b` and `x`. It is `a + b` times the distance of `x`
/// from the mean `a / (a + b)`.
///
/// The exact products cancel next to the mean. Four passes of error-free sums over them give
/// the result as if in fivefold precision.
#[inline(always)]
fn excess(a: f64, b: f64, x: f64, y: Dd) -> Dd {
    let (p, p_err) = two_prod_fma(a, y.0);
    let (q, q_err) = two_prod_fma(-b, x);
    let (r, r_err) = two_prod_fma(a, y.1);
    let mut t = [r_err, q_err, p_err, r, q, p];
    for _ in 0..4 {
        for i in 1..6 {
            (t[i], t[i - 1]) = two_sum(t[i], t[i - 1]);
        }
    }
    fast_two_sum(t[5], (((t[0] + t[1]) + t[2]) + t[3]) + t[4])
}

/// Whether [`beta_series`] gives both tails at `x <= 1/2`, for `lambda = a y - b x`.
///
/// It reaches `b x = 13`. The upper tail loses digits where it is small, so from `b x = 3` on the
/// series ends a little above the mean.
#[inline(always)]
fn series_serves(a: f64, b: f64, x: f64, lambda: f64) -> bool {
    b * x <= 3.0 || a < 12.0 && lambda >= -1.0
}

/// `I_x(a, b)` and its complement where [`series_serves`], given `ln(x)` and `ln(a B(a, b))`. Both
/// come from the logarithm of `I_x`, so neither loses digits.
#[inline(always)]
fn beta_tails_by_series(a: f64, b: f64, x: Dd, ln_x: Dd, ln_ab: Dd) -> (Scaled, Scaled) {
    let u = dd_mul((a, 0.0), beta_series(a, b, x));
    let power = dd_sub(dd_mul((a, 0.0), ln_x), ln_ab);
    let l = dd_add(power, ln1p_fine(u, dd_add(ONE, u)));
    (exp_scaled(l), one_minus_exp(l).into())
}

/// `x^a y^b / B(a, b)` for `a < 8` and `a <= b`, given the logarithms of `x`, of `y` and of
/// `a B(a, b)`.
#[inline(always)]
fn beta_density_small(a: f64, b: f64, ln_x: Dd, ln_y: Dd, ln_ab: Dd) -> Scaled {
    let l = dd_add(dd_mul((a, 0.0), ln_x), dd_mul((b, 0.0), ln_y));
    exp_scaled(dd_sub(l, ln_ab)).times((a, 0.0))
}

/// `x^a y^b / B(a, b)` for `a, b >= 8` and `lambda = a y - b x`.
///
/// Stirling's formula for the beta function leaves `a g(-lambda / a) + b g(lambda / b)` with
/// `g(u) = u - ln(1 + u)` in the exponent. Both terms are positive.
#[inline(always)]
fn beta_density_large(a: f64, b: f64, x: Dd, y: Dd, lambda: Dd) -> Scaled {
    let n = two_sum(a, b);
    let gap = |c: f64, part: Dd, distance: Dd| {
        let u = dd_div(distance, (c, 0.0));
        let v = dd_div(dd_mul(part, n), (c, 0.0));
        dd_mul((c, 0.0), ln1p_gap(u, v))
    };
    let exponent = dd_add(gap(a, x, dd_neg(lambda)), gap(b, y, lambda));
    let (small, large) = if a <= b { (a, b) } else { (b, a) };
    let h = quotient(small, large);
    let mu = beta_correction(small, large, h);
    // a b / (a + b)
    let mass = dd_div((small, 0.0), dd_add(ONE, h));
    let root = dd_mul(dd_sqrt(mass), (INV_SQRT_2PI_HI, INV_SQRT_2PI_LO));
    exp_scaled(dd_neg(dd_add(exponent, mu))).times(root)
}

/// `x^a y^b / B(a, b)` for `lambda = a y - b x`.
#[inline(always)]
fn beta_density(a: f64, b: f64, x: Dd, y: Dd, lambda: Dd) -> Scaled {
    if a >= 8.0 && b >= 8.0 {
        return beta_density_large(a, b, x, y, lambda);
    }
    let (a, b, x, y) = if a <= b { (a, b, x, y) } else { (b, a, y, x) };
    let ln_ab = ln_beta_times_small(a, b);
    beta_density_small(a, b, ln_part(x, y), ln_part(y, x), ln_ab)
}

/// `I_x(a, b)` and its complement for `x <= y = 1 - x` and `lambda = a y - b x`, given
/// `x^a y^b / B(a, b)`, where the series does not serve.
#[inline(always)]
fn beta_tails_by_density(
    a: f64,
    b: f64,
    x: Dd,
    y: Dd,
    lambda: Dd,
    density: Scaled,
) -> (Scaled, Scaled) {
    let tail = if density.v.0 == 0.0 {
        density
    } else {
        density.times(beta_tail_integral(a, two_sum(a, b), x, y, lambda))
    };
    let other = tail.complement().into();
    if lambda.0 >= 0.0 {
        (tail, other)
    } else {
        (other, tail)
    }
}

/// `I_x(a, b)` and its complement for `x <= y = 1 - x` and `lambda = a y - b x`.
#[inline(always)]
fn beta_tails(a: f64, b: f64, x: Dd, y: Dd, lambda: Dd) -> (Scaled, Scaled) {
    if series_serves(a, b, x.0, lambda.0) {
        let [ln_ab] = ln_beta_times(a, b, [a]);
        return beta_tails_by_series(a, b, x, ln_fine(x), ln_ab);
    }
    let density = beta_density(a, b, x, y, lambda);
    beta_tails_by_density(a, b, x, y, lambda, density)
}

/// Whether both parameters are in the domain, and `x` and `y` the parts of 1.
#[inline(always)]
fn beta_arguments(a: f64, b: f64, x: f64, y: f64) -> bool {
    const TWO_M50: f64 = f64::from_bits(0x3cd0_0000_0000_0000);
    let parameters = a > 0.0 && b > 0.0 && a <= LARGEST_PARAMETER && b <= LARGEST_PARAMETER;
    let parts = x >= 0.0 && y >= 0.0 && abs_f64((x + y) - 1.0) <= TWO_M50;
    parameters && parts
}

/// The exponents of the factors `2^m` that `a` and `b` take before the incomplete beta function.
///
/// Where both parameters are tiny, the function depends on their ratio alone. Elsewhere the
/// upper tail is proportional to a tiny `a`, and the lower one to a tiny `b`, while the other
/// tail rounds to 1. What this leaves out is below `2^-98`.
#[inline(always)]
fn tiny_parameter_shifts(a: f64, b: f64) -> (i32, i32) {
    const TWO_M600: f64 = f64::from_bits(0x1a70_0000_0000_0000);
    let shift = |c: f64, other: f64| {
        if c < TINY_PARAMETER || c < TWO_M600 && other < TINY_PARAMETER {
            TINY_SHIFT
        } else {
            0
        }
    };
    (shift(a, b), shift(b, a))
}

/// Body of [`beta_inc_certified`].
#[inline(always)]
fn beta_inc_inline(a: f64, b: f64, x: f64, y: f64) -> (f64, f64) {
    if !beta_arguments(a, b, x, y) {
        return (f64::NAN, f64::NAN);
    }
    if x == 0.0 {
        return (0.0, 1.0);
    }
    if y == 0.0 {
        return (1.0, 0.0);
    }
    let swap = x > y;
    let (a, b, x) = if swap { (b, a, y) } else { (a, b, x) };
    let y = two_sum(1.0, -x);
    let (a_shift, b_shift) = tiny_parameter_shifts(a, b);
    let (a, b) = (a * pow2_normal(a_shift), b * pow2_normal(b_shift));
    let (lower, upper) = beta_tails(a, b, (x, 0.0), y, excess(a, b, x, y));
    let lower = lower.times_pow2((a_shift - b_shift).min(0));
    let upper = upper.times_pow2((b_shift - a_shift).min(0));
    if swap {
        (upper.round(), lower.round())
    } else {
        (lower.round(), upper.round())
    }
}

fma_dispatch! {
    /// Both tails of the regularized incomplete beta function: `I_x(a, b)` and
    /// `1 - I_x(a, b) = I_y(b, a)`, for `a, b > 0` and `y = 1 - x`.
    ///
    /// Each tail has a small relative error until it underflows. The largest one found is
    /// `0.501 ULP`.
    ///
    /// The smaller one of `x` and `y` counts as exact, and the other one is its rounded
    /// complement. A caller that knows a small `1 - x` passes it as `y` and keeps its
    /// digits. The result is NaN for `x` or `y` below 0, for an `x + y` that differs from 1
    /// by more than `2^-50`, and for a parameter that is not positive or exceeds `2^900`.
    pub fn beta_inc_certified(a: f64, b: f64, x: f64, y: f64) -> (f64, f64)
        => #[inline(never)] beta_inc_inline;
}

// ============================================================================
// 5. Quantile of the beta distribution
// ============================================================================

const ZETA_2: f64 = 1.644_934_066_848_226_4;
const ZETA_3: f64 = 1.202_056_903_159_594_2;

/// The smaller one of `x` and `1 - x`. It is `x` if `first` is set.
#[derive(Clone, Copy)]
struct Part {
    value: f64,
    first: bool,
}

impl Part {
    /// The part for the odds `x / (1 - x)`.
    #[inline(always)]
    fn from_odds(odds: f64) -> Self {
        let first = odds <= 1.0;
        let value = if first {
            odds / (1.0 + odds)
        } else {
            1.0 / (1.0 + odds)
        };
        Self { value, first }
    }
}

/// The root of `a ln(x) + ln(1 + a S) = c` with the `S` of [`beta_series`], if `S` is so small that
/// the root is `exp(c / a)`.
#[inline(always)]
fn power_law(c: Dd, a: f64, b: f64) -> Option<f64> {
    const TWO_M66: f64 = f64::from_bits(0x3bd0_0000_0000_0000);
    let l = c.0 / a;
    if l < -2000.0 {
        return Some(0.0);
    }
    if l > -45.0 {
        return None;
    }
    let x = exp_scaled(dd_div(c, (a, 0.0))).round();
    (x * b.max(1.0) <= TWO_M66).then_some(x)
}

/// The smaller root of `ln(x) + k ln(1 - x) = l` for `k >= -1`, to a few digits, or `None` if there
/// is no root.
#[inline(always)]
fn power_start(l: f64, k: f64) -> Option<Part> {
    const LN_2: f64 = core::f64::consts::LN_2;
    let n = 1.0 + k;
    // For k > 0 the left side has its largest value at x = 1 / n.
    let ln_rest = if k >= 1.0 {
        ln1p_certified(-1.0 / n)
    } else {
        ln_inline(k / n)
    };
    if k > 0.0 && l >= k * ln_rest - ln_inline(n) {
        return None;
    }
    if k >= 1.0 || l <= -n * LN_2 {
        // x <= 1/2. The left side is concave in t = ln(x / (1 - x)), and l is below the root, so
        // Newton's method ascends to it.
        let mut t = l;
        for _ in 0..8 {
            let odds = exp_inline(t);
            let value = (t - l) - n * ln1p_certified(odds);
            t -= value / (1.0 - n * (odds / (1.0 + odds))).max(0.01);
        }
        return Some(Part::from_odds(exp_inline(t)));
    }
    // y = 1 - x < 1/2. Newton's method for s = ln(y) on s = ln(1 - exp(l - k s)) descends to the
    // root.
    let rest = |s: f64| -expm1_inline(l - k * s);
    let mut s = if l > 0.0 { l / k - 1.0 } else { -LN_2 };
    let mut y = rest(s);
    if l > 0.0 && s <= ln_inline(y) {
        // The root lies between s and l / k.
        let value = exp_inline(l / k).min(0.5);
        return Some(Part {
            value,
            first: false,
        });
    }
    for _ in 0..8 {
        s -= (s - ln_inline(y)) / (1.0 - k * (1.0 - y) / y);
        y = rest(s);
    }
    let value = y.min(0.5);
    Some(Part {
        value,
        first: false,
    })
}

/// The equation `I_x(a, b) = p` for `0 < p <= 1/2`.
///
/// With the `S` of [`beta_series`] it is `a ln(x) + ln(1 + a S) = ln(p a B(a, b))`. For
/// `y = 1 - x` the same holds with `b`, `a` and `1 - p`.
struct BetaQuantile {
    a: f64,
    b: f64,
    p: f64,
    /// `ln(p a B(a, b))`
    ln_lower: Dd,
    /// `ln((1 - p) b B(a, b))`
    ln_upper: Dd,
}

/// The equation at one `x`, as a function of the logarithm of the odds of a part.
struct Residual {
    /// `1 - part`
    rest: Dd,
    /// The logarithm of a tail, less that of its goal, and the derivative
    value: f64,
    slope: f64,
    /// The logarithmic derivative of the density of the odds, and minus the next one
    lambda: f64,
    spread: f64,
}

impl BetaQuantile {
    /// A start value.
    ///
    /// For parameters from 1 on it is the expansion of Carter (1947,
    /// <https://doi.org/10.1093/biomet/34.3-4.352>) about the normal quantile. For smaller ones and
    /// far out in the tail, `(1 - x)^(a k)` with `k = (b - 1) / (a + 1)` replaces `1 + a S`. The two
    /// agree up to the term in `x`.
    #[inline(always)]
    fn start(&self) -> Part {
        let (a, b, p) = (self.a, self.b, self.p);
        if a >= 1.0 && b >= 1.0 {
            let t = normal_quantile_start(0.5 - p, p);
            let (r, s) = (1.0 / (2.0 * a - 1.0), 1.0 / (2.0 * b - 1.0));
            let h = 2.0 / (r + s);
            let l = (t * t - 3.0) / 6.0;
            if l <= 0.25 * h {
                let w = t * sqrt_f64(h + l) / h - (s - r) * (l + 5.0 / 6.0 - 2.0 / (3.0 * h));
                return Part::from_odds(a / b * exp_inline(-2.0 * w));
            }
        }
        if b < 1.0
            && let Some(Part { value, first: true }) =
                power_start(self.ln_upper.0 / b, (a - 1.0) / (b + 1.0))
        {
            return Part {
                value,
                first: false,
            };
        }
        let k = (b - 1.0) / (a + 1.0);
        power_start(self.ln_lower.0 / a, k).unwrap_or_else(|| Part::from_odds(1.0 / k))
    }

    /// The [`Residual`] for a part of at most 1/2.
    #[inline(always)]
    fn at(&self, Part { value: z, first }: Part) -> Residual {
        let (a, b, goal) = if first {
            (self.a, self.b, self.ln_lower)
        } else {
            (self.b, self.a, self.ln_upper)
        };
        let x = (z, 0.0);
        let y = two_sum(1.0, -z);
        let lambda = excess(a, b, z, y);
        let (value, slope) = if series_serves(a, b, z, lambda.0) {
            let u = dd_mul((a, 0.0), beta_series(a, b, x));
            let v = dd_add(ONE, u);
            let l = dd_add(dd_mul((a, 0.0), ln_fine(x)), ln1p_fine(u, v));
            let (r, r_lo) = dd_sub(l, goal);
            // y^b from the logarithm, because the rounding error of y grows with b.
            let power = exp_inline(b * ln1p_certified(-z));
            (r + r_lo, a * power / v.0)
        } else {
            let density = beta_density(a, b, x, y, lambda);
            let (lower, upper) = beta_tails_by_density(a, b, x, y, lambda, density);
            // I_x(a, b) is the lower tail for x and the upper one for 1 - x.
            let tail = if first { lower } else { upper };
            let shift = density.m - tail.m;
            let ratio = if tail.v.0 == 0.0 || shift < -1000 {
                0.0
            } else {
                density.v.0 / tail.v.0 * pow2_normal(shift)
            };
            (ln_ratio(tail, self.p), if first { ratio } else { -ratio })
        };
        Residual {
            rest: y,
            value,
            slope,
            lambda: lambda.0,
            spread: (a + b) * z * y.0,
        }
    }

    /// `x` and `1 - x`.
    ///
    /// Newton's method with two more terms solves for the logarithm of the odds. The logarithm of
    /// either tail is concave in it, which makes the iteration converge from every start value. A
    /// step of `2^-16`, in units of the length on which the function bends, leaves an error of
    /// about `2^-62`.
    #[inline(always)]
    fn solve(&self) -> (f64, f64) {
        const TWO_M16: f64 = f64::from_bits(0x3ef0_0000_0000_0000);
        if let Some(x) = power_law(self.ln_lower, self.a, self.b) {
            return (x, 1.0);
        }
        if let Some(y) = power_law(self.ln_upper, self.b, self.a) {
            return (1.0, y);
        }
        let in_order = |first: bool, part: f64, rest: f64| {
            if first { (part, rest) } else { (rest, part) }
        };
        let mut part = self.start();
        for _ in 0..60 {
            let at = self.at(part);
            // The second and third derivative, divided by the first
            let second = at.lambda - at.slope;
            let third = second * second - at.spread - at.slope * second;
            let newton = -at.value / at.slope;
            let bend = abs_f64(second).max(sqrt_f64(at.spread)).max(1.0);
            let size = abs_f64(newton) * bend;
            let change = if size <= 0.125 {
                let cubic = 0.5 * second * second - third / 6.0;
                newton * (1.0 + newton * (cubic * newton - 0.5 * second))
            } else {
                let limit = (4.0 / sqrt_f64(1.0 + at.spread)).min(2.0);
                newton.clamp(-limit, limit)
            };
            // The odds z / y become exp(change) z / y.
            let e = expm1_inline(change);
            let d = 1.0 + part.value * e;
            let shift = part.value * e * at.rest.0 / d;
            if size <= TWO_M16 {
                let rest = at.rest.0 + (at.rest.1 - shift);
                return in_order(part.first, part.value + shift, rest);
            }
            part.value += shift;
            if part.value > 0.5 {
                part = Part {
                    value: at.rest.0 / d,
                    first: !part.first,
                };
            }
        }
        in_order(part.first, part.value, 1.0 - part.value)
    }
}

/// `x` and `1 - x` for `a + b < 2^-300`.
///
/// `I_x(a, b)` is `(b + a b ln(x / y)) / (a + b)` there, to more digits than a double-double value
/// has. The exact `e = b (1 - p) - a p` gives `ln(y / x) = e / (a b)`. A factor of `2^700` on the
/// parameters keeps the digits of the products.
#[inline(always)]
fn tiny_beta_quantile(a: f64, b: f64, p: f64) -> (f64, f64) {
    const TWO_700: f64 = f64::from_bits(0x6bb0_0000_0000_0000);
    let (a, b) = (a * TWO_700, b * TWO_700);
    let e = excess(b, a, p, two_sum(1.0, -p));
    let e = (e.0 * TWO_700, e.1 * TWO_700);
    // From 1000 on, the smaller part is below the range of binary64.
    if abs_f64(e.0) / a / b > 1000.0 {
        return if e.0 > 0.0 { (0.0, 1.0) } else { (1.0, 0.0) };
    }
    let l = dd_div(dd_div(e, (a, 0.0)), (b, 0.0));
    let odds = exp_scaled(if l.0 > 0.0 { dd_neg(l) } else { l });
    let sum = Scaled {
        v: dd_neg(odds.v),
        m: odds.m,
    }
    .complement();
    let large = dd_div(ONE, sum);
    let small = odds.times(large).round();
    let large = large.0 + large.1;
    if l.0 > 0.0 {
        (small, large)
    } else {
        (large, small)
    }
}

/// `x` and `1 - x` for `a, b >= 2^60`, where the expansion in [`BetaQuantile::start`] leaves out less
/// than `2^-70`.
#[inline(always)]
fn large_beta_quantile(a: f64, b: f64, p: f64) -> (f64, f64) {
    let t = normal_quantile_start(0.5 - p, p);
    let (r, s) = (1.0 / a, 1.0 / b);
    // The odds x / y of the mean become (1 + e) x / y.
    let e = expm1_inline((s - r) * ((t * t + 2.0) / 6.0) - t * sqrt_f64(r + s));
    let n = two_sum(a, b);
    let (x, y) = (dd_div((a, 0.0), n), dd_div((b, 0.0), n));
    let shift = x.0 * y.0 * e / (1.0 + x.0 * e);
    (x.0 + (x.1 + shift), y.0 + (y.1 - shift))
}

/// `x` and `1 - x` with `I_x(a, b) = p` for `0 < p <= 1/2`.
#[inline(always)]
fn lower_beta_quantile(a: f64, b: f64, p: f64) -> (f64, f64) {
    const TWO_60: f64 = f64::from_bits(0x43b0_0000_0000_0000);
    const TWO_M25: f64 = f64::from_bits(0x3e60_0000_0000_0000);
    const TWO_M260: f64 = f64::from_bits(0x2fb0_0000_0000_0000);
    const TWO_M300: f64 = f64::from_bits(0x2d30_0000_0000_0000);
    if a + b < TWO_M300 {
        return tiny_beta_quantile(a, b, p);
    }
    if a >= TWO_60 && b >= TWO_60 {
        return large_beta_quantile(a, b, p);
    }
    // Only the ratio of such a small `b` and `p` counts.
    let (b, p) = if b < TINY_PARAMETER && p < TWO_M260 {
        let factor = pow2_normal(TINY_SHIFT);
        (b * factor, p * factor)
    } else {
        (b, p)
    };
    let q = two_sum(1.0, -p);
    let (ln_lower, ln_upper) = if a + b < TWO_M25 {
        // a B(a, b) is (a + b) / b up to a small factor, and p (a + b) / b = 1 - e / b with the
        // exact e = b (1 - p) - a p. The same holds for b B(a, b) and 1 + e / a.
        let e = excess(b, a, p, q);
        // ln(y / x) to a few digits
        let l = e.0 / a / b;
        if abs_f64(l) > 1000.0 {
            return if l > 0.0 { (0.0, 1.0) } else { (1.0, 0.0) };
        }
        let factor = (-a * b * (ZETA_2 - ZETA_3 * (a + b)), 0.0);
        let ln = |u: Dd| dd_add(ln1p_fine(u, dd_add(ONE, u)), factor);
        (ln(dd_neg(dd_div(e, (b, 0.0)))), ln(dd_div(e, (a, 0.0))))
    } else {
        let [ln_ab, ln_ba] = ln_beta_times(a, b, [a, b]);
        (
            dd_add(ln_fine((p, 0.0)), ln_ab),
            dd_add(ln1p_fine((-p, 0.0), q), ln_ba),
        )
    };
    BetaQuantile {
        a,
        b,
        p,
        ln_lower,
        ln_upper,
    }
    .solve()
}

/// Body of [`beta_quantile_certified`].
#[inline(always)]
fn beta_quantile_inline(a: f64, b: f64, p: f64, q: f64) -> (f64, f64) {
    if !beta_arguments(a, b, p, q) {
        return (f64::NAN, f64::NAN);
    }
    if p == 0.0 {
        return (0.0, 1.0);
    }
    if q == 0.0 {
        return (1.0, 0.0);
    }
    let swap = p > q;
    let (a, b, p) = if swap { (b, a, q) } else { (a, b, p) };
    let (x, y) = lower_beta_quantile(a, b, p);
    if swap { (y, x) } else { (x, y) }
}

fma_dispatch! {
    /// Quantile of the beta distribution: the `x` with `I_x(a, b) = p`, and `1 - x`, for `a, b > 0`
    /// and `q = 1 - p`. The inverse of [`beta_inc_certified`].
    ///
    /// Each of the two has a small relative error until it underflows. The largest one found is
    /// `0.501 ULP`.
    ///
    /// The smaller one of `p` and `q` counts as exact, and the other one is its rounded
    /// complement. A caller that knows a small probability above `x` passes it as `q` and keeps
    /// its digits. The result is NaN for `p` or `q` below 0, for a `p + q` that differs from 1 by
    /// more than `2^-50`, and for a parameter that is not positive or exceeds `2^900`.
    pub fn beta_quantile_certified(a: f64, b: f64, p: f64, q: f64) -> (f64, f64)
        => #[inline(never)] beta_quantile_inline;
}

// ============================================================================
// 6. Regularized incomplete gamma function, both tails
// ============================================================================

/// `ln(x^a / Gamma(a + 1))` for `a < 12`, which tends to 0 with `a`.
#[inline(always)]
fn ln_gamma_power(a: f64, x: f64) -> Dd {
    dd_add(dd_mul((a, 0.0), ln_fine((x, 0.0))), ln_gamma_drop(1.0, a))
}

/// `P(a, x)` and its complement for `a < 12`, where [`gamma_series`] serves. Both come from the
/// logarithm of `P(a, x)`, so neither loses digits.
#[inline(always)]
fn gamma_tails_by_series(a: f64, x: f64) -> (Scaled, Scaled) {
    let u = dd_mul((a, 0.0), gamma_series(a, x));
    let l = dd_add(ln_gamma_power(a, x), ln1p_fine(u, dd_add(ONE, u)));
    (exp_scaled(l), one_minus_exp(l).into())
}

/// `x^a exp(-x) / Gamma(a)` for `a < 8`.
#[inline(always)]
fn gamma_density_small(a: f64, x: f64) -> Scaled {
    exp_scaled(dd_sub(ln_gamma_power(a, x), (x, 0.0))).times((a, 0.0))
}

/// `x^a exp(-x) / Gamma(a)` for `a >= 8` and `lambda = a - x`.
///
/// Stirling's formula leaves `a g(-lambda / a)` with `g(u) = u - ln(1 + u)` in the exponent,
/// which is not negative.
#[inline(always)]
fn gamma_density_large(a: f64, x: f64, lambda: Dd) -> Scaled {
    let u = dd_div(dd_neg(lambda), (a, 0.0));
    let gap = dd_mul((a, 0.0), ln1p_gap(u, quotient(x, a)));
    let mu = stirling_correction((a, 0.0));
    let root = dd_mul(dd_sqrt((a, 0.0)), (INV_SQRT_2PI_HI, INV_SQRT_2PI_LO));
    exp_scaled(dd_neg(dd_add(gap, mu))).times(root)
}

/// `P(a, x)` and its complement for `x > 0`.
#[inline(always)]
fn gamma_tails(a: f64, x: f64) -> (Scaled, Scaled) {
    // The limits of the series are those of the beta distribution.
    if a < 12.0 && x <= (a + 1.0).max(3.0) {
        return gamma_tails_by_series(a, x);
    }
    let lambda = two_sum(a, -x);
    let density = if a >= 8.0 {
        gamma_density_large(a, x, lambda)
    } else {
        gamma_density_small(a, x)
    };
    let tail = if density.v.0 == 0.0 {
        density
    } else {
        density.times(gamma_tail_integral(a, x, lambda))
    };
    let other = tail.complement().into();
    if lambda.0 >= 0.0 {
        (tail, other)
    } else {
        (other, tail)
    }
}

/// Body of [`gamma_inc_certified`].
#[inline(always)]
fn gamma_inc_inline(a: f64, x: f64) -> (f64, f64) {
    const TWO_910: f64 = f64::from_bits(0x78d0_0000_0000_0000);
    const TWO_M200: f64 = f64::from_bits(0x3370_0000_0000_0000);
    if !(a > 0.0 && a <= LARGEST_PARAMETER && x >= 0.0) {
        return (f64::NAN, f64::NAN);
    }
    // From a = 8 on, P(a, x) <= (e x / a)^a is below 2^-1500 for x < 2^-200 a.
    if x == 0.0 || a >= 8.0 && x / a < TWO_M200 {
        return (0.0, 1.0);
    }
    // The upper tail is below exp(-x / 2).
    if x > TWO_910 {
        return (1.0, 0.0);
    }
    // The upper tail is proportional to such a small `a`, and the lower one rounds to 1.
    let shift = if a < TINY_PARAMETER { TINY_SHIFT } else { 0 };
    let (lower, upper) = gamma_tails(a * pow2_normal(shift), x);
    (lower.round(), upper.times_pow2(-shift).round())
}

fma_dispatch! {
    /// Both tails of the regularized incomplete gamma function: `P(a, x)`, the integral of
    /// `t^(a - 1) exp(-t) / Gamma(a)` from 0 to `x`, and `Q(a, x) = 1 - P(a, x)`, for `a > 0` and
    /// `x >= 0`.
    ///
    /// Each tail has a small relative error until it underflows. The largest one found is
    /// `0.502 ULP`. The result is NaN for a negative `x`, and for an `a` that is not positive or
    /// exceeds `2^900`.
    ///
    /// A chi-squared variable with `nu` degrees of freedom exceeds `t` with the probability
    /// `Q(nu / 2, t / 2)`. A Poisson variable with the mean `x` is below the integer `k` with the
    /// probability `Q(k, x)`.
    pub fn gamma_inc_certified(a: f64, x: f64) -> (f64, f64)
        => #[inline(never)] gamma_inc_inline;
}

// ============================================================================
// 7. Student t distribution
// ============================================================================

/// From `2^90` degrees of freedom on, the distribution is the normal one to `2^-70`, down to
/// the underflow of the tail.
const NORMAL_FREEDOM: f64 = f64::from_bits(0x4590_0000_0000_0000);

/// The Student t distribution with `0 < nu < 2^90` degrees of freedom.
struct StudentT {
    nu: f64,
    ln_nu: Dd,
    /// `ln(B(1/2, nu / 2) / 2)`
    ln_center: Dd,
    /// `ln(nu B(1/2, nu / 2) / 2)`
    ln_tail: Dd,
}

/// `P(|T| < t)`, `P(|T| > t)` and `t f(t)` with the density `f`.
struct StudentTails {
    center: Scaled,
    tail: Scaled,
    density: Scaled,
}

impl StudentT {
    #[inline(always)]
    fn new(nu: f64) -> Self {
        let ln_nu = ln_fine_of(nu);
        let (ln_center, ln_tail) = if nu < 1.0 {
            let ln_tail = ln_beta_times_small(0.5 * nu, 0.5);
            (dd_sub(ln_tail, ln_nu), ln_tail)
        } else {
            let ln_center = ln_beta_times_small(0.5, 0.5 * nu);
            (ln_center, dd_add(ln_center, ln_nu))
        };
        Self {
            nu,
            ln_nu,
            ln_center,
            ln_tail,
        }
    }

    /// The probabilities at a finite `t >= 2^-60`.
    ///
    /// With `x = nu / (nu + t^2)` and `y = 1 - x`, they are `I_y(1/2, nu / 2)` and
    /// `I_x(nu / 2, 1/2)`.
    #[inline(always)]
    fn at(&self, t: f64) -> StudentTails {
        const TWO_M110: f64 = f64::from_bits(0x3910_0000_0000_0000);
        let half_nu = 0.5 * self.nu;
        if self.nu / t / t < TWO_M110 {
            // x = nu / t^2, and the power series is 1.
            let l = ln_fine_of(t);
            let ln_x = dd_sub(self.ln_nu, (2.0 * l.0, 2.0 * l.1));
            let l = dd_sub(dd_mul((half_nu, 0.0), ln_x), self.ln_tail);
            let tail = exp_scaled(l);
            return StudentTails {
                center: one_minus_exp(l).into(),
                tail,
                density: tail.times((half_nu, 0.0)),
            };
        }
        let t2 = two_prod_fma(t, t);
        let s = dd_add(t2, (self.nu, 0.0));
        let (x, y) = (dd_div((self.nu, 0.0), s), dd_div(t2, s));
        let (ln_x, ln_y) = (ln_part(x, y), ln_part(y, x));
        let density = beta_density_small(0.5, half_nu, ln_y, ln_x, self.ln_center);
        let (center, tail) = if x.0 <= 0.5 {
            let (tail, center) = beta_tails_by_series(half_nu, 0.5, x, ln_x, self.ln_tail);
            (center, tail)
        } else if half_nu * y.0 <= 3.0 {
            beta_tails_by_series(0.5, half_nu, y, ln_y, self.ln_center)
        } else {
            let lambda = dd_mul((0.5 * x.0, 0.5 * x.1), dd_sub(ONE, t2));
            let n = two_sum(half_nu, 0.5);
            let tail = density.times(beta_tail_integral(0.5, n, y, x, lambda));
            (tail.complement().into(), tail)
        };
        StudentTails {
            center,
            tail,
            density,
        }
    }

    /// A start value for the `t > 0` with `P(T > t) = q`, `0 < q < 1/2`. It is infinite if `t`
    /// exceeds the range of binary64.
    #[inline(always)]
    fn isf_start(&self, q: f64) -> f64 {
        let nu = self.nu;
        if nu >= 3.0 {
            return hill_start(q, nu);
        }
        // The first terms of beta_series.
        let series = |a: f64, b: f64, x: f64| {
            let (mut product, mut sum) = (1.0, 0.0);
            for n in 1..8 {
                let n = f64::from(n);
                product *= x * (n - b) / n;
                sum += product / (a + n);
            }
            a * sum
        };
        let a = 0.5 * nu;
        // P(|T| > t) = x^a (1 + a S(x)) / (a B(a, 1/2)) for x up to about 1/2
        let l = (ln_inline(2.0 * q) + self.ln_tail.0) / a;
        if l < -0.5 {
            let mut ln_x = l;
            for _ in 0..3 {
                ln_x = l - ln_inline(1.0 + series(a, 0.5, exp_inline(ln_x))) / a;
            }
            let ln_t = 0.5 * (self.ln_nu.0 + ln_inline(1.0 - exp_inline(ln_x)) - ln_x);
            return if ln_t > 710.0 {
                f64::INFINITY
            } else {
                exp_inline(if ln_t > 709.0 { 709.0 } else { ln_t })
            };
        }
        // P(|T| < t) = y^(1/2) (1 + S(y) / 2) / (B(1/2, a) / 2)
        let root = (1.0 - 2.0 * q) * exp_inline(self.ln_center.0);
        let mut r = root;
        for _ in 0..3 {
            r = root / (1.0 + series(0.5, a, r * r));
        }
        sqrt_f64(nu / (1.0 - r * r)) * r
    }

    /// The `t > 0` with `P(T > t) = q` for `0 < q < 1/2`.
    ///
    /// Newton's method with two more terms solves for `ln t` on the logarithm of the tail, or
    /// of the probability between 0 and `t` from `q = 1/4` on. Both are concave, which makes
    /// the iteration converge from every start value. They bend little, so that a step of
    /// `2^-16` leaves an error of about `2^-62`.
    #[inline(always)]
    fn isf(&self, q: f64) -> f64 {
        const TWO_M16: f64 = f64::from_bits(0x3ef0_0000_0000_0000);
        let mut t = self.isf_start(q);
        if t == f64::INFINITY {
            return t;
        }
        let central = q >= 0.25;
        for _ in 0..60 {
            let at = self.at(t);
            let p = if central { at.center } else { at.tail }.times_pow2(-1);
            let value = ln_ratio(p, if central { 0.5 - q } else { q });
            // The first three derivatives of ln p for ln t, the last two divided by the first
            let ratio = at.density.v.0 / p.v.0 * pow2_normal(at.density.m - p.m);
            let first = if central { ratio } else { -ratio };
            let x = self.nu / t / t;
            let alpha = (self.nu + 1.0) / (1.0 + x);
            let second = 1.0 - alpha - first;
            let third = second * second - 2.0 * alpha * (x / (1.0 + x)) - first * second;
            let newton = -value / first;
            if abs_f64(newton) > 0.125 {
                t *= exp_inline(newton.clamp(-1.0, 1.0));
                continue;
            }
            let cubic = 0.5 * second * second - third / 6.0;
            let change = newton * (1.0 + newton * (cubic * newton - 0.5 * second));
            t += t * expm1_inline(change);
            if abs_f64(newton) <= TWO_M16 {
                break;
            }
        }
        t
    }
}

/// Start value of the quantile for `nu >= 3`: the `t` with `P(T > t) = q` from Algorithm 396 of
/// Hill (1970, <https://doi.org/10.1145/355598.355600>), an expansion about the normal
/// quantile or, in the far tail, about the power law.
#[inline(always)]
fn hill_start(q: f64, nu: f64) -> f64 {
    let a = 1.0 / (nu - 0.5);
    let b = 48.0 / (a * a);
    let mut c = ((20_700.0 * a / b - 98.0) * a - 16.0) * a + 96.36;
    let d = ((94.5 / (b + c) - 3.0) / b + 1.0) * sqrt_f64(a * PI_2_HI) * nu;
    let y = exp_inline(2.0 / nu * ln_inline(2.0 * q * d));
    let square = if y > 0.05 + a {
        let x = -normal_quantile_start(0.5 - q, q);
        let y = x * x;
        if nu < 5.0 {
            c += 0.3 * (nu - 4.5) * (x + 0.6);
        }
        c += (((0.05 * d * x - 5.0) * x - 7.0) * x - 2.0) * x + b;
        let y = ((((0.4 * y + 6.3) * y + 36.0) * y + 94.5) / c - y - 3.0) / b;
        let y = (y + 1.0) * x;
        expm1_inline(a * y * y)
    } else {
        let tail = ((nu + 6.0) / (nu * y) - 0.089 * d - 0.822) * (nu + 2.0) * 3.0;
        let first = (1.0 / tail + 0.5 / (nu + 4.0)) * y - 1.0;
        first * (nu + 1.0) / (nu + 2.0) + 1.0 / y
    };
    sqrt_f64(nu * square)
}

/// Body of [`student_t_sf_certified`].
#[inline(always)]
fn student_t_sf_inline(t: f64, nu: f64) -> f64 {
    if t.is_nan() || !(nu > 0.0) {
        return f64::NAN;
    }
    if nu >= NORMAL_FREEDOM {
        return normal_sf_inline(t);
    }
    let at = abs_f64(t);
    if at < TWO_M60 {
        return 0.5;
    }
    if at == f64::INFINITY {
        return if t > 0.0 { 0.0 } else { 1.0 };
    }
    let tail = StudentT::new(nu).at(at).tail.times_pow2(-1);
    if t > 0.0 {
        tail.round()
    } else {
        tail.complement().0
    }
}

fma_dispatch! {
    /// Probability that a Student t variable with `nu > 0` degrees of freedom exceeds `t`.
    /// `nu` is a real number, and infinity stands for the normal distribution. NaN for
    /// another `nu`.
    ///
    /// The largest error found is `0.501 ULP`, down to the underflow of the tail.
    pub fn student_t_sf_certified(t: f64, nu: f64) -> f64
        => #[inline(never)] student_t_sf_inline;
}

/// Probability that a Student t variable with `nu > 0` degrees of freedom is below `t`. The
/// same bits as [`student_t_sf_certified`] at `-t`, so a small probability keeps its digits.
#[inline]
#[must_use]
pub fn student_t_cdf_certified(t: f64, nu: f64) -> f64 {
    student_t_sf_certified(-t, nu)
}

/// Body of [`student_t_quantile_certified`].
#[inline(always)]
fn student_t_quantile_inline(p: f64, nu: f64) -> f64 {
    if !(nu > 0.0) {
        return f64::NAN;
    }
    if nu >= NORMAL_FREEDOM || !(p > 0.0 && p < 1.0) || p == 0.5 {
        return normal_quantile_inline(p);
    }
    let q = if p < 0.5 { p } else { 1.0 - p };
    copysign_f64(StudentT::new(nu).isf(q), p - 0.5)
}

fma_dispatch! {
    /// Quantile of the Student t distribution with `nu > 0` degrees of freedom: the `t` with
    /// `student_t_cdf(t, nu) = p`. It is infinite at 0 and 1, and NaN outside of `[0, 1]` or
    /// for another `nu`. The largest error found is `0.502 ULP`.
    ///
    /// The distribution is symmetric: for a small probability `q` above `t`, take
    /// `-student_t_quantile_certified(q, nu)`, which keeps every digit of `q`.
    pub fn student_t_quantile_certified(p: f64, nu: f64) -> f64
        => #[inline(never)] student_t_quantile_inline;
}

// ============================================================================
// 8. Certified Shannon / Miller-Madow entropy, Pebay covariance, and proper scoring rules
// ============================================================================

/// `1 / ln(2)` to ~106 bits for exact bit-entropy conversion.
const INV_LN2_HI: f64 = f64::from_bits(0x3ff7_1547_652b_82fe);
const INV_LN2_LO: f64 = f64::from_bits(0x3c77_77d0_ffda_0d24);
/// `ln(2)` to ~106 bits.
const LN2_DD_HI: f64 = crate::elem::LN2_HI;
const LN2_DD_LO: f64 = crate::elem::LN2_LO;

/// Rank-invariant certified Shannon entropy in bits (`-sum_{w_i > 0} p_i log2(p_i)`),
/// optionally with the Miller--Madow finite-sample bias correction `(m - 1) / (2 W ln 2)`.
///
/// Uses exact superaccumulation (`ReproAcc`) for the total weight `W` and entropy sum,
/// double-double `p_i = w_i / W`, and cancellation-free `ln1p` near `p_i -> 1`.
/// Returns `0.0` for empty slices, zero total weight, or a single active category;
/// returns `NaN` if any entry is negative, NaN, or infinite.
#[must_use]
pub fn entropy_bits_certified(weights: &[f64], miller_madow: bool) -> f64 {
    use crate::repro::ReproAcc;

    if weights.is_empty() {
        return 0.0;
    }
    let mut total_acc = ReproAcc::new();
    let mut active = 0usize;
    for &w in weights {
        if !(w >= 0.0) || !w.is_finite() {
            return f64::NAN;
        }
        if w > 0.0 {
            total_acc.add(w);
            active += 1;
        }
    }
    let w_total = total_acc.finalize();
    if !(w_total > 0.0) || !w_total.is_finite() {
        return if w_total == 0.0 { 0.0 } else { f64::NAN };
    }
    if active <= 1 {
        return 0.0;
    }

    // Refine W = w_hi + w_lo so that w_total - w_i is accurate when one category dominates.
    let mut rem_acc = ReproAcc::new();
    rem_acc.add(-w_total);
    for &w in weights {
        if w > 0.0 {
            rem_acc.add(w);
        }
    }
    let w_dd = fast_two_sum(w_total, rem_acc.finalize());

    let mut h_acc = ReproAcc::new();
    for &w in weights {
        if w == 0.0 {
            continue;
        }
        let p = dd_div((w, 0.0), w_dd);
        let ln_p = if w > 0.5 * w_dd.0 {
            // Compute 1 - p = (W - w) / W without cancellation when p -> 1.
            let mut other_acc = ReproAcc::new();
            let mut skipped_self = false;
            for &wj in weights {
                if wj > 0.0 {
                    if !skipped_self && wj.to_bits() == w.to_bits() {
                        skipped_self = true;
                        continue;
                    }
                    other_acc.add(wj);
                }
            }
            let q = dd_div((other_acc.finalize(), 0.0), w_dd);
            ln1p_fine((-q.0, -q.1), p)
        } else {
            ln_fine(p)
        };
        let log2_p = dd_mul(ln_p, (INV_LN2_HI, INV_LN2_LO));
        let (term_hi, term_lo) = dd_mul((-p.0, -p.1), log2_p);
        h_acc.add(term_hi);
        h_acc.add(term_lo);
    }

    if miller_madow {
        let denom = dd_mul((2.0 * w_dd.0, 2.0 * w_dd.1), (LN2_DD_HI, LN2_DD_LO));
        let bias = dd_div(((active - 1) as f64, 0.0), denom);
        h_acc.add(bias.0);
        h_acc.add(bias.1);
    }

    let h = h_acc.finalize();
    if h < 0.0 { 0.0 } else { h }
}

/// Pairwise-mergeable Pebay (2008) online mean, variance, and covariance accumulator.
///
/// Tracks `count`, means `(mean_x, mean_y)`, centered sums of squares `(m2_x, m2_y)`,
/// and centered cross-product `c_xy = sum_i (x_i - mean_x)(y_i - mean_y)` with
/// double-double step updates to suppress catastrophic cancellation on offset series.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PebayCovState {
    pub count: u64,
    pub mean_x: f64,
    pub mean_y: f64,
    pub m2_x: f64,
    pub m2_y: f64,
    pub c_xy: f64,
}

impl Default for PebayCovState {
    fn default() -> Self {
        Self::new()
    }
}

impl PebayCovState {
    /// Create an empty `PebayCovState`.
    #[inline]
    #[must_use]
    pub const fn new() -> Self {
        Self {
            count: 0,
            mean_x: 0.0,
            mean_y: 0.0,
            m2_x: 0.0,
            m2_y: 0.0,
            c_xy: 0.0,
        }
    }

    /// Push one paired observation `(x, y)` using compensated Pebay updates.
    #[inline]
    pub fn push(&mut self, x: f64, y: f64) {
        if self.count == 0 {
            self.count = 1;
            self.mean_x = x;
            self.mean_y = y;
            self.m2_x = 0.0;
            self.m2_y = 0.0;
            self.c_xy = 0.0;
            return;
        }
        let n_prev = self.count as f64;
        self.count += 1;
        let n_next = self.count as f64;

        let dx = two_sum(x, -self.mean_x);
        let dy = two_sum(y, -self.mean_y);
        let inv_n = quotient(1.0, n_next);
        let step_x = dd_mul(dx, inv_n);
        let step_y = dd_mul(dy, inv_n);

        let mean_x_new = dd_add((self.mean_x, 0.0), step_x);
        let mean_y_new = dd_add((self.mean_y, 0.0), step_y);
        self.mean_x = mean_x_new.0 + mean_x_new.1;
        self.mean_y = mean_y_new.0 + mean_y_new.1;

        let weight = quotient(n_prev, n_next);
        let d_m2_x = dd_mul(dd_mul(dx, dx), weight);
        let d_m2_y = dd_mul(dd_mul(dy, dy), weight);
        let d_c_xy = dd_mul(dd_mul(dx, dy), weight);

        self.m2_x += d_m2_x.0 + d_m2_x.1;
        self.m2_y += d_m2_y.0 + d_m2_y.1;
        self.c_xy += d_c_xy.0 + d_c_xy.1;
    }

    /// Merge two disjoint [`PebayCovState`] accumulators via Pebay (2008) exact formulas.
    #[inline]
    #[must_use]
    pub fn merge(a: Self, b: Self) -> Self {
        if a.count == 0 {
            return b;
        }
        if b.count == 0 {
            return a;
        }
        let count = a.count.saturating_add(b.count);
        let na = a.count as f64;
        let nb = b.count as f64;
        let nn = count as f64;
        let dx = two_sum(b.mean_x, -a.mean_x);
        let dy = two_sum(b.mean_y, -a.mean_y);

        let (mean_x_dd, mean_y_dd) = if a.count >= b.count {
            let f = quotient(nb, nn);
            (
                dd_add((a.mean_x, 0.0), dd_mul(dx, f)),
                dd_add((a.mean_y, 0.0), dd_mul(dy, f)),
            )
        } else {
            let f = quotient(na, nn);
            (
                dd_sub((b.mean_x, 0.0), dd_mul(dx, f)),
                dd_sub((b.mean_y, 0.0), dd_mul(dy, f)),
            )
        };
        let scale = dd_mul(quotient(na, nn), (nb, 0.0));
        let add_m2_x = dd_mul(dd_mul(dx, dx), scale);
        let add_m2_y = dd_mul(dd_mul(dy, dy), scale);
        let add_c_xy = dd_mul(dd_mul(dx, dy), scale);

        let m2_x = (a.m2_x + b.m2_x) + (add_m2_x.0 + add_m2_x.1);
        let m2_y = (a.m2_y + b.m2_y) + (add_m2_y.0 + add_m2_y.1);
        let c_xy = (a.c_xy + b.c_xy) + (add_c_xy.0 + add_c_xy.1);

        Self {
            count,
            mean_x: mean_x_dd.0 + mean_x_dd.1,
            mean_y: mean_y_dd.0 + mean_y_dd.1,
            m2_x,
            m2_y,
            c_xy,
        }
    }

    /// Population variance of `x` (`m2_x / count`), or `NaN` when empty.
    #[inline]
    #[must_use]
    pub fn var_x_pop(&self) -> f64 {
        if self.count == 0 {
            f64::NAN
        } else {
            self.m2_x / (self.count as f64)
        }
    }

    /// Population variance of `y` (`m2_y / count`), or `NaN` when empty.
    #[inline]
    #[must_use]
    pub fn var_y_pop(&self) -> f64 {
        if self.count == 0 {
            f64::NAN
        } else {
            self.m2_y / (self.count as f64)
        }
    }

    /// Sample variance of `x` (`m2_x / (count - 1)`), or `NaN` when `count < 2`.
    #[inline]
    #[must_use]
    pub fn var_x_sample(&self) -> f64 {
        if self.count < 2 {
            f64::NAN
        } else {
            self.m2_x / ((self.count - 1) as f64)
        }
    }

    /// Sample variance of `y` (`m2_y / (count - 1)`), or `NaN` when `count < 2`.
    #[inline]
    #[must_use]
    pub fn var_y_sample(&self) -> f64 {
        if self.count < 2 {
            f64::NAN
        } else {
            self.m2_y / ((self.count - 1) as f64)
        }
    }

    /// Population covariance (`c_xy / count`), or `NaN` when empty.
    #[inline]
    #[must_use]
    pub fn cov_pop(&self) -> f64 {
        if self.count == 0 {
            f64::NAN
        } else {
            self.c_xy / (self.count as f64)
        }
    }

    /// Sample covariance (`c_xy / (count - 1)`), or `NaN` when `count < 2`.
    #[inline]
    #[must_use]
    pub fn cov_sample(&self) -> f64 {
        if self.count < 2 {
            f64::NAN
        } else {
            self.c_xy / ((self.count - 1) as f64)
        }
    }

    /// Scale-invariant Pearson correlation coefficient `c_xy / sqrt(m2_x * m2_y)` clamped to
    /// `[-1, 1]`, or `NaN` when `count < 2` or either variance is non-positive or non-finite.
    #[inline]
    #[must_use]
    pub fn pearson_r(&self) -> f64 {
        use crate::siam::{frexp_exp, ldexp_f64};

        if self.count < 2
            || !(self.m2_x > 0.0)
            || !(self.m2_y > 0.0)
            || !self.m2_x.is_finite()
            || !self.m2_y.is_finite()
            || !self.c_xy.is_finite()
        {
            return f64::NAN;
        }
        // Scale by even powers of two so m2_x * m2_y stays in [0.0625, 4.0) with no overflow or
        // underflow, then evaluate c_xy / sqrt(m2_x * m2_y) in double-double before rounding once.
        let hx = frexp_exp(self.m2_x) / 2;
        let hy = frexp_exp(self.m2_y) / 2;
        let mx_s = ldexp_f64(self.m2_x, -2 * hx);
        let my_s = ldexp_f64(self.m2_y, -2 * hy);
        let num = ldexp_f64(self.c_xy, -(hx + hy));
        if !num.is_finite() {
            return if self.c_xy.is_sign_negative() {
                -1.0
            } else {
                1.0
            };
        }
        let prod = crate::eft::two_prod(mx_s, my_s);
        let denom = crate::special::dd_sqrt(prod);
        let r = crate::special::dd_div((num, 0.0), denom).0;
        r.clamp(-1.0, 1.0)
    }
}

/// Rank-invariant, cancellation-free two-pass [`PebayCovState`] over paired slices `(x, y)`.
///
/// Computes exact `ReproAcc` double-double means before accumulating exact centered squares
/// and cross-products in `ReproAcc`, eliminating catastrophic cancellation even on large-offset
/// series (e.g. `1e12 + O(1)`).
///
/// # Panics
/// Panics if `x.len() != y.len()`.
#[must_use]
pub fn pebay_cov_stats(x: &[f64], y: &[f64]) -> PebayCovState {
    use crate::repro::{ReproAcc, repro_sum};

    assert_eq!(x.len(), y.len(), "pebay_cov_stats: slice lengths differ");
    let n = x.len();
    if n == 0 {
        return PebayCovState::new();
    }
    let nf = n as f64;
    let sum_x = repro_sum(x);
    let sum_y = repro_sum(y);
    if !sum_x.is_finite() || !sum_y.is_finite() {
        let mut st = PebayCovState::new();
        for (&xi, &yi) in x.iter().zip(y.iter()) {
            st.push(xi, yi);
        }
        return st;
    }

    let mx0 = sum_x / nf;
    let my0 = sum_y / nf;
    let mut rem_x = ReproAcc::new();
    let mut rem_y = ReproAcc::new();
    for (&xi, &yi) in x.iter().zip(y.iter()) {
        let (dx_hi, dx_lo) = two_sum(xi, -mx0);
        rem_x.add(dx_hi);
        rem_x.add(dx_lo);
        let (dy_hi, dy_lo) = two_sum(yi, -my0);
        rem_y.add(dy_hi);
        rem_y.add(dy_lo);
    }
    let mean_x_dd = fast_two_sum(mx0, rem_x.finalize() / nf);
    let mean_y_dd = fast_two_sum(my0, rem_y.finalize() / nf);

    let mut m2_x = ReproAcc::new();
    let mut m2_y = ReproAcc::new();
    let mut c_xy = ReproAcc::new();
    for (&xi, &yi) in x.iter().zip(y.iter()) {
        let dx = dd_sub((xi, 0.0), mean_x_dd);
        let dy = dd_sub((yi, 0.0), mean_y_dd);
        let (xx_hi, xx_lo) = dd_mul(dx, dx);
        let (yy_hi, yy_lo) = dd_mul(dy, dy);
        let (xy_hi, xy_lo) = dd_mul(dx, dy);
        m2_x.add(xx_hi);
        m2_x.add(xx_lo);
        m2_y.add(yy_hi);
        m2_y.add(yy_lo);
        c_xy.add(xy_hi);
        c_xy.add(xy_lo);
    }

    let vx = m2_x.finalize();
    let vy = m2_y.finalize();
    PebayCovState {
        count: n as u64,
        mean_x: mean_x_dd.0 + mean_x_dd.1,
        mean_y: mean_y_dd.0 + mean_y_dd.1,
        m2_x: if vx < 0.0 { 0.0 } else { vx },
        m2_y: if vy < 0.0 { 0.0 } else { vy },
        c_xy: c_xy.finalize(),
    }
}

/// Certified lag-1 autocorrelation (Pearson correlation between `xs[0..n-1]` and `xs[1..n]`)
/// computed via cancellation-free [`pebay_cov_stats`].
///
/// Returns `NaN` when `xs.len() < 3` or either lagged view has zero variance.
#[must_use]
pub fn lag1_autocorr_certified(xs: &[f64]) -> f64 {
    if xs.len() < 3 {
        return f64::NAN;
    }
    pebay_cov_stats(&xs[..xs.len() - 1], &xs[1..]).pearson_r()
}

/// Rank-invariant certified Brier score `(1 / n) * sum_i (p_i - y_i)^2`.
///
/// Evaluates every residual `(p_i - y_i)` in double-double and accumulates squares in
/// `ReproAcc`. Returns `NaN` on empty input, mismatched lengths, or non-finite entries.
#[must_use]
pub fn brier_score_certified(probs: &[f64], outcomes: &[f64]) -> f64 {
    use crate::repro::ReproAcc;

    if probs.is_empty() || probs.len() != outcomes.len() {
        return f64::NAN;
    }
    let mut acc = ReproAcc::new();
    for (&p, &y) in probs.iter().zip(outcomes.iter()) {
        if !p.is_finite() || !y.is_finite() {
            return f64::NAN;
        }
        let d = two_sum(p, -y);
        let (sq_hi, sq_lo) = dd_mul(d, d);
        acc.add(sq_hi);
        acc.add(sq_lo);
    }
    let sum = acc.finalize();
    if sum < 0.0 {
        0.0
    } else {
        sum / (probs.len() as f64)
    }
}

/// Rank-invariant certified binary log-loss (cross-entropy):
/// `-(1 / n) * sum_i [ y_i * ln(p_i) + (1 - y_i) * ln(1 - p_i) ]`.
///
/// Probabilities are clamped to `[eps, 1 - eps]` when `eps > 0` (`eps == 0` disables clamping).
/// Uses cancellation-free `ln1p_certified(-p)` for `ln(1 - p)` when `p <= 0.5` and skips exact
/// zero-weight terms so `0 * (-inf)` never becomes `NaN`. Returns `NaN` on empty/mismatched
/// slices, invalid `eps` outside `[0, 0.5)`, or entries outside `[0, 1]`.
#[must_use]
pub fn log_loss_certified(probs: &[f64], outcomes: &[f64], eps: f64) -> f64 {
    use crate::repro::ReproAcc;

    if probs.is_empty() || probs.len() != outcomes.len() || !(0.0..0.5).contains(&eps) {
        return f64::NAN;
    }
    let mut acc = ReproAcc::new();
    let one_minus_eps = 1.0 - eps;
    for (&p_raw, &y) in probs.iter().zip(outcomes.iter()) {
        if !(0.0..=1.0).contains(&p_raw) || !(0.0..=1.0).contains(&y) {
            return f64::NAN;
        }
        let p = if eps > 0.0 {
            p_raw.clamp(eps, one_minus_eps)
        } else {
            p_raw
        };
        if y > 0.0 {
            if p == 0.0 {
                return f64::INFINITY;
            }
            let ln_p = if p >= 0.5 {
                let q = two_sum(p, -1.0);
                ln1p_fine(q, (p, 0.0))
            } else {
                ln_fine_of(p)
            };
            let (t_hi, t_lo) = dd_mul((-y, 0.0), ln_p);
            acc.add(t_hi);
            acc.add(t_lo);
        }
        let om_y = 1.0 - y;
        if om_y > 0.0 {
            if p == 1.0 {
                return f64::INFINITY;
            }
            let ln_omp = if p <= 0.5 {
                ln1p_fine((-p, 0.0), two_sum(1.0, -p))
            } else {
                ln_fine(two_sum(1.0, -p))
            };
            let (t_hi, t_lo) = dd_mul((-om_y, 0.0), ln_omp);
            acc.add(t_hi);
            acc.add(t_lo);
        }
    }
    let sum = acc.finalize();
    if sum < 0.0 {
        0.0
    } else {
        sum / (probs.len() as f64)
    }
}

#[cfg(test)]
mod scimap_stats_tests {
    use super::*;

    #[test]
    fn entropy_bits_exact_and_miller_madow() {
        assert_eq!(entropy_bits_certified(&[], false), 0.0);
        assert_eq!(entropy_bits_certified(&[0.0, 0.0], false), 0.0);
        assert_eq!(entropy_bits_certified(&[5.0], true), 0.0);
        assert!(entropy_bits_certified(&[-1.0, 2.0], false).is_nan());
        assert!(entropy_bits_certified(&[1.0, f64::INFINITY], false).is_nan());

        // Uniform 8-bin distribution -> exact 3.0 bits.
        let unif = [10.0; 8];
        let h = entropy_bits_certified(&unif, false);
        assert!((h - 3.0).abs() <= 2.0 * f64::EPSILON);

        // Miller-Madow adds (8 - 1) / (2 * 80 * ln 2).
        let h_mm = entropy_bits_certified(&unif, true);
        let expected_bias = 7.0 / (160.0 * core::f64::consts::LN_2);
        assert!((h_mm - (3.0 + expected_bias)).abs() <= 4.0 * f64::EPSILON);

        // Extreme skew p0 = 1 - 1e-12, p1 = 1e-12 without cancellation.
        let skewed = [1.0, 1e-12];
        let hs = entropy_bits_certified(&skewed, false);
        let hs_rev = entropy_bits_certified(&[1e-12, 1.0], false);
        assert_eq!(hs.to_bits(), hs_rev.to_bits());
        assert!(hs > 4e-11 && hs < 5e-11);
    }

    #[test]
    fn pebay_cov_offset_cancellation_merge_and_lag1() {
        // Large constant offset 1e12 + small signal where naive E[XY] - E[X]E[Y] collapses.
        let base = 1e12;
        let x = [base + 1.0, base + 2.0, base + 3.0, base + 4.0, base + 5.0];
        let y = [base + 2.0, base + 4.0, base + 6.0, base + 8.0, base + 10.0];
        let st = pebay_cov_stats(&x, &y);
        assert_eq!(st.count, 5);
        assert!((st.var_x_pop() - 2.0).abs() <= 1e-12);
        assert!((st.var_y_pop() - 8.0).abs() <= 1e-12);
        assert!((st.cov_pop() - 4.0).abs() <= 1e-12);
        assert!((st.cov_sample() - 5.0).abs() <= 1e-12);
        assert!((st.pearson_r() - 1.0).abs() <= 1e-15);

        // Online push + split merge matches two-pass.
        let mut left = PebayCovState::new();
        for i in 0..2 {
            left.push(x[i], y[i]);
        }
        let mut right = PebayCovState::new();
        for i in 2..5 {
            right.push(x[i], y[i]);
        }
        let merged = PebayCovState::merge(left, right);
        let merged_rev = PebayCovState::merge(right, left);
        assert!((merged.cov_pop() - 4.0).abs() <= 1e-11);
        assert!((merged_rev.cov_pop() - 4.0).abs() <= 1e-11);
        assert!((merged.pearson_r() - 1.0).abs() <= 1e-14);

        // Lag-1 autocorrelation of alternating +/-1 sequence is -1.
        let alt = [1.0, -1.0, 1.0, -1.0, 1.0, -1.0];
        assert!((lag1_autocorr_certified(&alt) + 1.0).abs() <= 1e-15);
        // Constant sequence -> NaN.
        assert!(lag1_autocorr_certified(&[3.0, 3.0, 3.0, 3.0]).is_nan());
        assert!(lag1_autocorr_certified(&[1.0, 2.0]).is_nan());
    }

    #[test]
    fn brier_and_log_loss_certified_edge_cases() {
        let p = [0.2, 0.8, 0.5];
        let y = [0.0, 1.0, 1.0];
        let brier = brier_score_certified(&p, &y);
        assert!((brier - (0.04 + 0.04 + 0.25) / 3.0).abs() <= 4.0 * f64::EPSILON);

        // Permutation invariance for Brier and log-loss.
        let brier_rev = brier_score_certified(&[0.5, 0.8, 0.2], &[1.0, 1.0, 0.0]);
        assert_eq!(brier.to_bits(), brier_rev.to_bits());

        // Exact boundary y = 0, p = 0 with eps = 0 must return 0.0 (not NaN from 0 * -inf).
        assert_eq!(log_loss_certified(&[0.0, 1.0], &[0.0, 1.0], 0.0), 0.0);
        // Tiny p = 1e-16, y = 0 -> -ln(1 - 1e-16) ~= 1e-16 (naive ln(1 - 1e-16) gives 0.0!).
        let ll_tiny = log_loss_certified(&[1e-16], &[0.0], 0.0);
        assert!((ll_tiny - 1e-16).abs() <= 1e-30);
        // Invalid inputs -> NaN.
        assert!(log_loss_certified(&[1.5], &[0.0], 1e-15).is_nan());
        assert!(log_loss_certified(&[0.5], &[0.0], 0.5).is_nan());
        assert!(brier_score_certified(&[], &[]).is_nan());
    }
}
