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
//! - [`student_t_sf_certified`], [`student_t_cdf_certified`] and
//!   [`student_t_quantile_certified`]: the Student t distribution for a real number of
//!   degrees of freedom
//!
//! The error quoted with each function is the largest one found by a random search,
//! re-evaluated against 256-bit values. It is a measurement, not a proved bound. Output
//! bits do not depend on the architecture, nor on whether an FMA runs in hardware.
//! The beta and Student figures are the maxima printed by
//! `cargo +1.89.0 test -p rgsafemath-core --test statistics_oracle --release -- values_stay_within_the_stated_errors`
//! on `tests/data/statistics.tsv`. A result smaller than `1e-6` also carries the absolute
//! error named with that function.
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
//! **Beta function.** `ln Gamma(a) + ln Gamma(b) - ln Gamma(a + b)` cancels three large
//! logarithms. The corrections of Stirling's series are subtracted as a divided
//! difference, which is the arrangement of DiDonato and Morris (1992, Algorithm 708,
//! <https://doi.org/10.1145/131766.131776>).
//!
//! **Incomplete beta.** Both tails are returned together. The caller passes `1 - x`
//! so that a logarithm near 1 uses that value instead of a rounded subtraction. The
//! tail the power series or the continued fraction can evaluate directly (Lentz 1976,
//! <https://doi.org/10.1364/AO.15.000668>) is multiplied by a power whose logarithm is
//! the same cancellation-free combination. A value near 1 keeps its complement as
//! `-expm1` of that logarithm: subtracting the value from 1 would drop the digits.
//! The other tail is the complement.
//!
//! **Student t.** A positive deviate has upper tail `I_x(nu / 2, 1 / 2) / 2` with
//! `x = nu / (nu + t^2)`, which is Algorithm 395 of Hill (1970,
//! <https://doi.org/10.1145/355598.355599>). The quantile starts from the normal
//! quantile of Wichura and the Cornish–Fisher expansion of Hill (1970,
//! <https://doi.org/10.1145/355598.355600>), then takes Newton steps with the density.

// `!(x > 0)` is true when `x` is NaN, and that is how a domain check refuses NaN.
// The reversed comparison is false for NaN, so the tests stay in this form.
#![allow(clippy::neg_cmp_op_on_partial_ord)]

use crate::eft::{fma_dispatch, fma_f64, two_prod_fma};
use crate::elem::{
    abs_f64, copysign_f64, exp_dd_unscaled, exp_fine_dd, exp_inline, expm1_dd, ln_dd, ln_inline,
    ln_reduce, ln1p_dd, pow2_normal, scale_pow2_exact_or_ro,
};
use crate::lanes::{fast_two_sum, two_sum};
use crate::siam::sqrt_f64;
use crate::special::{
    INV_SQRT_PI_HI, abs_sinpi_dd, dd_add, dd_div, dd_mul, erf_ratio_dd, erfcx_pos_dd, exp_minus_dd,
    horner_dd,
};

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
        return x;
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
        return x;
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
        return x;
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

/// `ln Gamma(b) - ln Gamma(a + b)` for `0 < a < 8` and `b >= min(a, 1)`. The large terms
/// cancel before they are rounded, so the difference keeps its leading digits.
///
/// Stirling's formula gives the difference at `c >= 8`, with its large terms cancelled by
/// hand. The recurrence leads there from a smaller `b`: with `q = b (b + 1) ... (c - 1)`
/// and `q + delta` as the same product for `a + b`, `ln(1 + delta / q)` is left to add. No
/// term of `delta` is negative.
#[inline(always)]
fn ln_gamma_drop(b: f64, a: f64) -> Dd {
    let a = (a, 0.0);
    if b > TWO_80 {
        // The next term a (a - 1) / (2 b) is below the last place of a double-double
        // value of size `a`: `b` exceeds 2^80 and `a` is below 8.
        let l = ln_fine((b, 0.0));
        return dd_mul(a, (-l.0, -l.1));
    }
    let mut c = (b, 0.0);
    let mut q = ONE;
    let mut delta = (0.0, 0.0);
    while c.0 < 8.0 {
        delta = dd_add(dd_mul(delta, dd_add(c, a)), dd_mul(q, a));
        q = dd_mul(q, c);
        c = dd_add(c, ONE);
    }
    let h = dd_div(a, c);
    let s = dd_add(c, a);
    let (l, l_lo) = ln_fine(c);
    let (m, m_lo) = fast_two_sum(l, -1.0);
    let falling = dd_add(
        dd_mul(dd_add(s, (-0.5, 0.0)), ln1p_fine(h, dd_add(ONE, h))),
        dd_mul(a, (m, m_lo + l_lo)),
    );
    let drop = dd_sub(stirling_correction_drop(c, s, h), falling);
    if b >= 8.0 {
        return drop;
    }
    let ratio = dd_div(delta, q);
    dd_add(drop, ln1p_fine(ratio, dd_add(ONE, ratio)))
}

/// `ln(a B(a, b))` for `0 < a < 8` and `a <= b`, which stays finite for `a -> 0`.
#[inline(always)]
fn ln_beta_times_small(a: f64, b: f64) -> Dd {
    // ln Gamma(1 + a) is the negative of the second difference.
    dd_sub(ln_gamma_drop(b, a), ln_gamma_drop(1.0, a))
}

/// `ln B(a, b)` for `8 <= a <= b` and `a <= 2^1004`, from Stirling's formula with its large
/// terms cancelled by hand. The terms that are left have the same sign.
#[inline(always)]
fn ln_beta_large(a: f64, b: f64) -> Dd {
    let h = quotient(a, b);
    let u = dd_mul(two_sum(a, -0.5), ln_fine(dd_add(ONE, quotient(b, a))));
    let v = dd_mul((b, 0.0), ln1p_fine(h, dd_add(ONE, h)));
    let l = ln_fine((b, 0.0));
    let mut mu = stirling_correction((a, 0.0));
    if b <= TWO_80 {
        mu = dd_add(mu, stirling_correction_drop((b, 0.0), two_sum(b, a), h));
    }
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
        let (hi, lo) = dd_sub(ln_beta_times_small(a, b), ln_fine((a, 0.0)));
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
    /// The largest error found on a result of absolute value at least `1e-6` is
    /// `0.4998984824292378 ULP`. A smaller result also carries an absolute error of
    /// `5.1341027811617788e-22`. The function vanishes on a curve through `(1, 1)`.
    pub fn ln_beta_certified(a: f64, b: f64) -> f64 => ln_beta_inline;
}

// ============================================================================
// 4. Regularized incomplete beta, both tails
// ============================================================================

/// Stop a continued fraction once the factor no longer changes a double-double place.
const CF_STOP: f64 = f64::from_bits(0x3af0_0000_0000_0000);

/// `ln B(a, b)` as an unevaluated sum for `0 < a <= b` and `a < 8`.
#[inline(always)]
fn ln_beta_dd_ordered(a: f64, b: f64) -> Dd {
    if a == 1.0 || b == 1.0 {
        let y = ln_inline(a * b);
        return (-y, 0.0);
    }
    dd_sub(ln_beta_times_small(a, b), ln_fine((a, 0.0)))
}

/// `ln(primary)` when `primary + complement = 1`.
///
/// A caller who passes `1 - x` exactly can have the rounded `x` equal to 1. The
/// logarithm then uses the complement, which still has those digits. A nonzero low
/// word is the rest of an exact quotient and is kept.
#[inline(always)]
fn ln_primary(primary: Dd, complement: Dd) -> Dd {
    if complement.0 <= primary.0 {
        if complement.0 == 0.0 && complement.1 == 0.0 {
            return (0.0, 0.0);
        }
        if complement.0 >= 1.0 {
            return (f64::NEG_INFINITY, 0.0);
        }
        let v = dd_sub(ONE, complement);
        if v.0 <= 0.0 {
            return (f64::NEG_INFINITY, 0.0);
        }
        return ln1p_fine((-complement.0, -complement.1), v);
    }
    if primary.0 == 0.0 && primary.1 == 0.0 {
        return (f64::NEG_INFINITY, 0.0);
    }
    ln_fine(primary)
}

/// `exp(h + l)` for a moderate logarithm. A logarithm below -745 underflows to 0.
#[inline(always)]
fn exp_from_log((h, l): Dd) -> f64 {
    if !h.is_finite() {
        return if h.is_nan() {
            f64::NAN
        } else if h.is_sign_positive() {
            f64::INFINITY
        } else {
            0.0
        };
    }
    if h < -745.0 {
        return 0.0;
    }
    if h > 709.0 {
        return f64::INFINITY;
    }
    let (eh, el, m) = exp_dd_unscaled(h);
    let (ph, pl) = dd_mul((eh, el), (1.0, l + 0.5 * l * l));
    scale_pow2_exact_or_ro(ph, pl, m)
}

/// `exp(log) * factor`, with `factor` a double-double value near the continued fraction.
#[inline(always)]
fn exp_front_times((h, l): Dd, factor: Dd) -> f64 {
    if !h.is_finite() {
        return if h.is_nan() { f64::NAN } else { 0.0 };
    }
    if h < -745.0 {
        return 0.0;
    }
    if h > 709.0 {
        return f64::INFINITY;
    }
    let (eh, el, m) = exp_dd_unscaled(h);
    let mag = dd_mul((eh, el), (1.0, l + 0.5 * l * l));
    let (ph, pl) = dd_mul(mag, factor);
    if !(ph > 0.0) {
        return if ph.is_nan() { f64::NAN } else { 0.0 };
    }
    scale_pow2_exact_or_ro(ph, pl, m)
}

/// `-expm1(h + l)`. The result is `1 - exp(h + l)`, without a cancellation when the
/// exponent is small. The low part of the exponent is applied through `exp(h) * l`.
#[inline(always)]
fn neg_expm1_dd((h, l): Dd) -> f64 {
    if !h.is_finite() {
        return f64::NAN;
    }
    if h < -40.0 {
        return 1.0 - exp_from_log((h, l));
    }
    if h > 40.0 {
        return -exp_from_log((h, l));
    }
    let (e, e_lo) = expm1_dd(h);
    let (c, c_lo) = exp_fine_dd(h);
    let corr = dd_mul((c, c_lo), (l, 0.5 * l * l));
    let (s, s_lo) = dd_add((e, e_lo), corr);
    -(s + s_lo)
}

/// `base^exponent`, reading `ln(base)` from the complement when `base` has rounded to 1.
#[inline(always)]
fn pow_unit(exponent: f64, base: Dd, complement: Dd) -> f64 {
    if base.0 == 0.0 && base.1 == 0.0 {
        return if exponent > 0.0 { 0.0 } else { f64::NAN };
    }
    let ln = ln_primary(base, complement);
    exp_from_log(dd_mul((exponent, 0.0), ln))
}

/// `ln(primary * (base + other) / base)`, with the complement standing in for a rounded 1.
#[inline(always)]
fn ln_of_fraction(primary: Dd, complement: Dd, base: f64, other: f64) -> Dd {
    if primary.0 == 0.0 && primary.1 == 0.0 {
        return (f64::NEG_INFINITY, 0.0);
    }
    let h = quotient(other, base);
    let one_plus = dd_add(ONE, h);
    let r = if complement.0 <= primary.0 {
        dd_sub(h, dd_mul(complement, one_plus))
    } else {
        dd_sub(dd_mul(primary, one_plus), ONE)
    };
    let q = dd_add(ONE, r);
    if !(q.0 > 0.0) {
        return if q.0 == 0.0 {
            (f64::NEG_INFINITY, 0.0)
        } else {
            (f64::NAN, 0.0)
        };
    }
    ln1p_fine(r, q)
}

/// `ln(a + b)` from `ln(max) + ln(1 + min / max)`, so the sum itself never overflows.
#[inline(always)]
fn ln_of_sum(a: f64, b: f64) -> Dd {
    let (big, small) = if a >= b { (a, b) } else { (b, a) };
    let h = quotient(small, big);
    dd_add(ln_fine((big, 0.0)), ln1p_fine(h, dd_add(ONE, h)))
}

/// `mu(a + b) - mu(a) - mu(b)` for `a, b >= 8`, the Stirling corrections of Algorithm 708.
#[inline(always)]
fn mu_complement(a: f64, b: f64) -> Dd {
    let mu_a = stirling_correction((a, 0.0));
    let mu_b = stirling_correction((b, 0.0));
    let sum = a + b;
    if sum.is_infinite() {
        return dd_sub((0.0, 0.0), dd_add(mu_a, mu_b));
    }
    dd_sub(stirling_correction((sum, 0.0)), dd_add(mu_a, mu_b))
}

/// Half of `ln(a b / ((a + b) 2 pi))`.
#[inline(always)]
fn half_ln_mass(a: f64, b: f64) -> Dd {
    let ln_2pi = dd_add(
        (HALF_LN_2PI_HI, HALF_LN_2PI_LO),
        (HALF_LN_2PI_HI, HALF_LN_2PI_LO),
    );
    let inside = dd_sub(
        dd_add(ln_fine((a, 0.0)), ln_fine((b, 0.0))),
        dd_add(ln_of_sum(a, b), ln_2pi),
    );
    (0.5 * inside.0, 0.5 * inside.1)
}

/// `a ln x - ln B(a, b)`. The power series does not carry the factor `(1 - x)^b`;
/// the continued fraction does, so the two logarithms differ by `b ln y`.
#[inline(always)]
fn log_front_series(a: f64, b: f64, x: Dd, y: Dd) -> Dd {
    if a >= 8.0 && b >= 8.0 {
        return dd_sub(log_front(a, b, x, y), dd_mul((b, 0.0), ln_primary(y, x)));
    }
    let (u, v) = if a <= b { (a, b) } else { (b, a) };
    dd_sub(dd_mul((a, 0.0), ln_primary(x, y)), ln_beta_dd_ordered(u, v))
}

/// `a ln x + b ln y - ln B(a, b)`, with the large logarithms cancelled when both
/// parameters are at least 8.
#[inline(always)]
fn log_front(a: f64, b: f64, x: Dd, y: Dd) -> Dd {
    if a >= 8.0 && b >= 8.0 {
        let term_a = dd_mul((a, 0.0), ln_of_fraction(x, y, a, b));
        let term_b = dd_mul((b, 0.0), ln_of_fraction(y, x, b, a));
        return dd_add(
            dd_add(term_a, term_b),
            dd_add(half_ln_mass(a, b), mu_complement(a, b)),
        );
    }
    let (u, v) = if a <= b { (a, b) } else { (b, a) };
    dd_sub(
        dd_add(
            dd_mul((a, 0.0), ln_primary(x, y)),
            dd_mul((b, 0.0), ln_primary(y, x)),
        ),
        ln_beta_dd_ordered(u, v),
    )
}

/// One coefficient of the continued fraction for the incomplete beta.
///
/// Odd steps are `-(a+m)(a+b+m) x / ((a+2m)(a+2m+1))` and even steps are
/// `m (b-m) x / ((a+2m-1)(a+2m))`, with `m = floor((k-1)/2)` and `k` starting at 1.
#[inline(always)]
fn cf_coeff(a: f64, b: f64, x: Dd, k: i32) -> Dd {
    if k % 2 == 0 {
        let m = f64::from(k / 2);
        let num = dd_mul((m, 0.0), (b - m, 0.0));
        let den = dd_mul((a + 2.0 * m - 1.0, 0.0), (a + 2.0 * m, 0.0));
        dd_mul(dd_div(num, den), x)
    } else {
        let m = f64::from(k / 2);
        let num = dd_mul((a + m, 0.0), (a + b + m, 0.0));
        let den = dd_mul((a + 2.0 * m, 0.0), (a + 2.0 * m + 1.0, 0.0));
        dd_mul(dd_div(num, den), (-x.0, -x.1))
    }
}

/// Modified Lentz evaluation of `1 / (1 + d1 / (1 + d2 / (1 + ...)))`.
///
/// `b0` is 0, so the value starts at a tiny positive number and the first step
/// replaces it. A zero denominator is moved off zero so the recurrence continues.
#[inline(always)]
fn lentz(a: f64, b: f64, x: Dd) -> Dd {
    const TINY: f64 = 1e-300;
    let mut f = (TINY, 0.0);
    let mut c = f;
    let mut d = (0.0, 0.0);
    for k in 1..4096 {
        let (ak, bk) = if k == 1 {
            (ONE, ONE)
        } else {
            (cf_coeff(a, b, x, k - 1), ONE)
        };
        d = dd_add(bk, dd_mul(ak, d));
        if d.0 == 0.0 && d.1 == 0.0 {
            d = (TINY, 0.0);
        }
        c = dd_add(bk, dd_div(ak, c));
        if c.0 == 0.0 && c.1 == 0.0 {
            c = (TINY, 0.0);
        }
        d = dd_div(ONE, d);
        let delta = dd_mul(c, d);
        f = dd_mul(f, delta);
        if abs_f64(delta.0 - 1.0) <= CF_STOP && abs_f64(delta.1) <= CF_STOP {
            return f;
        }
    }
    f
}

/// Hypergeometric series for the incomplete beta. `None` when 512 terms do not settle,
/// or when the largest term cancels past `2^48` times the sum. Either one is the
/// signal to use the continued fraction.
#[inline(always)]
fn hypergeometric(a: f64, b: f64, x: Dd) -> Option<Dd> {
    const CANCELLATION_LIMIT: f64 = f64::from_bits(0x42f0_0000_0000_0000); // 2^48
    let mut term = ONE;
    let mut sum = ONE;
    let mut peak = 1.0;
    for n in 0..512 {
        let num = dd_mul((a + f64::from(n), 0.0), (1.0 - b + f64::from(n), 0.0));
        let den = dd_mul((a + 1.0 + f64::from(n), 0.0), (f64::from(n + 1), 0.0));
        if den.0 == 0.0 {
            return None;
        }
        term = dd_mul(term, dd_mul(dd_div(num, den), x));
        if !term.0.is_finite() {
            return None;
        }
        peak = if abs_f64(term.0) > peak {
            abs_f64(term.0)
        } else {
            peak
        };
        sum = dd_add(sum, term);
        if abs_f64(term.0) <= abs_f64(sum.0) * CF_STOP {
            if !(sum.0.is_finite()) || peak > abs_f64(sum.0) * CANCELLATION_LIMIT {
                return None;
            }
            return Some(sum);
        }
    }
    None
}

/// `ln(a B(a, b))`, which stays finite as `a -> 0`. `ln B(a, b) + ln(a)` cancels
/// those two large logarithms, and the incomplete-beta tail near 1 is exactly the
/// part that cancellation drops.
#[inline(always)]
fn ln_mass(a: f64, b: f64) -> Dd {
    if a <= b {
        if a < 8.0 {
            ln_beta_times_small(a, b)
        } else {
            dd_add(ln_fine((a, 0.0)), ln_beta_large(a, b))
        }
    } else if b < 8.0 {
        dd_add(ln_beta_times_small(b, a), ln_fine(quotient(a, b)))
    } else {
        dd_add(ln_fine((a, 0.0)), ln_beta_large(b, a))
    }
}

/// `(I_x, 1 - I_x)`. The distance to 1 is `-expm1` of the logarithm when `I_x > 1/2`,
/// so a tail near 1 does not throw away the digits of its complement.
#[inline(always)]
fn one_side(a: f64, b: f64, x: Dd, y: Dd) -> (f64, f64) {
    if x.0 == 0.0 && x.1 == 0.0 {
        return (0.0, 1.0);
    }
    if y.0 == 0.0 && y.1 == 0.0 {
        return (1.0, 0.0);
    }
    if b == 1.0 {
        let lower = pow_unit(a, x, y);
        // `x^a` near 1. The power is the lower tail the closed forms compare bitwise.
        // Its complement is `-expm1(a ln x)`, which still has the digits `1 - x^a` loses.
        if lower > 0.5 {
            let upper = neg_expm1_dd(dd_mul((a, 0.0), ln_primary(x, y)));
            if (0.0..=0.5).contains(&upper) {
                return (lower, upper);
            }
        }
        return (lower, other_tail(lower));
    }
    if a == 1.0 {
        let ln_y = ln_primary(y, x);
        let lower = neg_expm1_dd(dd_mul((b, 0.0), ln_y));
        if lower > 0.5 {
            let upper = pow_unit(b, y, x);
            if (0.0..=0.5).contains(&upper) {
                return (lower, upper);
            }
        }
        return (lower, other_tail(lower));
    }
    // Every coefficient of the series and of the continued fraction is proportional
    // to `x`. The low word has to multiply them: the derivative with respect to `x`
    // is not carried by the logarithm of the power alone. The series is preferred
    // whenever 512 terms settle; the continued fraction is the fallback, including
    // for an argument near 1 where the series does not settle.
    let series = hypergeometric(a, b, x);
    let (front, factor, from_series) = if let Some(sum) = series {
        (log_front_series(a, b, x, y), sum, true)
    } else {
        (log_front(a, b, x, y), lentz(a, b, x), false)
    };
    if !front.0.is_finite() {
        return if front.0.is_nan() {
            (f64::NAN, f64::NAN)
        } else if front.0.is_sign_negative() {
            (0.0, 1.0)
        } else {
            (1.0, 0.0)
        };
    }
    let scaled = dd_div(factor, (a, 0.0));
    let p = exp_front_times(front, scaled);
    let p = p.clamp(0.0, 1.0);
    if !(p > 0.5) || !(factor.0 > 0.0) {
        return (p, other_tail(p));
    }
    // `front` already holds `ln B`, so adding `ln(factor / a)` cancels `ln(a)` a
    // second time. `ln(a B(a, b))` is that sum, formed once.
    let ln_p = if a < 8.0 || b < 8.0 {
        let logged = if from_series {
            dd_mul((a, 0.0), ln_primary(x, y))
        } else {
            dd_add(
                dd_mul((a, 0.0), ln_primary(x, y)),
                dd_mul((b, 0.0), ln_primary(y, x)),
            )
        };
        dd_sub(dd_add(logged, ln_fine(factor)), ln_mass(a, b))
    } else if scaled.0 > 0.0 && scaled.0.is_finite() {
        dd_add(front, ln_fine(scaled))
    } else {
        return (p, other_tail(p));
    };
    if !ln_p.0.is_finite() {
        return (p, other_tail(p));
    }
    let gap = neg_expm1_dd(ln_p);
    if !(0.0..=1.0).contains(&gap) {
        return (p, other_tail(p));
    }
    (other_tail(gap), gap)
}

/// Complement of a probability in `[0, 1]`.
#[inline(always)]
fn other_tail(p: f64) -> f64 {
    if p.is_nan() {
        f64::NAN
    } else if p <= 0.0 {
        1.0
    } else if p >= 1.0 {
        0.0
    } else {
        1.0 - p
    }
}

/// True when `I_x` is the tail the continued fraction should compute directly.
#[inline(always)]
fn prefer_lower(a: f64, b: f64, x: f64, y: f64) -> bool {
    if x == 0.0 {
        return true;
    }
    if y == 0.0 || x == 1.0 {
        return false;
    }
    let left = x * (a + b + 2.0);
    let right = a + 1.0;
    if left.is_finite() && right.is_finite() {
        left < right
    } else {
        x * b <= a * y
    }
}

/// Both regularized tails. The side the series or the continued fraction converges
/// on is the one that is evaluated. Its complement is the other tail.
#[inline(always)]
fn both_tails(a: f64, b: f64, x: Dd, y: Dd) -> (f64, f64) {
    if prefer_lower(a, b, x.0, y.0) {
        one_side(a, b, x, y)
    } else {
        let (upper, lower) = one_side(b, a, y, x);
        (lower, upper)
    }
}

/// Body of [`beta_inc_certified`].
#[inline(always)]
fn beta_inc_inline(a: f64, b: f64, x: f64, y: f64) -> (f64, f64) {
    if !(a > 0.0 && b > 0.0) || !a.is_finite() || !b.is_finite() {
        return (f64::NAN, f64::NAN);
    }
    if !(0.0..=1.0).contains(&x) || !(0.0..=1.0).contains(&y) {
        return (f64::NAN, f64::NAN);
    }
    if a == b && x == 0.5 && y == 0.5 {
        return (0.5, 0.5);
    }
    both_tails(a, b, (x, 0.0), (y, 0.0))
}

fma_dispatch! {
    /// Both tails of the regularized incomplete beta function, `(I_x(a, b), I_y(b, a))`,
    /// for `a > 0`, `b > 0` and `x, y` in `[0, 1]`. `y` is `1 - x`: pass the exact
    /// complement when `1 - x` would round. The two values sum to 1. Outside that
    /// domain the results are NaN.
    ///
    /// The smaller tail is computed, and the other is its complement. The largest
    /// error found on a tail of absolute value at least `1e-6` is
    /// `19.7015816754290647 ULP`. A smaller tail also carries an absolute error of
    /// `4.8569107175459381e-22`. The stored upper tail is the complement of `I_x`.
    pub fn beta_inc_certified(a: f64, b: f64, x: f64, y: f64) -> (f64, f64) => beta_inc_inline;
}

// ============================================================================
// 5. Student t distribution
// ============================================================================

/// `(x, y) = (nu / (nu + t^2), t^2 / (nu + t^2))` as double-doubles that sum to 1.
///
/// The smaller numerator is divided in double-double, and the other fraction is the
/// complement of that quotient. The low word stays in the logarithm: rounding the
/// quotient to one binary64 word first moves a tail whose derivative is large.
#[inline(always)]
fn student_fraction(nu: f64, t: f64) -> (Dd, Dd) {
    let t_abs = abs_f64(t);
    if t_abs == 0.0 {
        return (ONE, (0.0, 0.0));
    }
    let (t2, t2_lo) = two_prod_fma(t_abs, t_abs);
    if !t2.is_finite() {
        return ((0.0, 0.0), ONE);
    }
    let den = dd_add((nu, 0.0), (t2, t2_lo));
    if !den.0.is_finite() || den.0 == 0.0 {
        return ((0.0, 0.0), ONE);
    }
    if t2 <= nu {
        let y = dd_div((t2, t2_lo), den);
        if !(y.0 > 0.0) {
            return (ONE, (0.0, 0.0));
        }
        if y.0 >= 1.0 {
            return ((0.0, 0.0), ONE);
        }
        (dd_sub(ONE, y), y)
    } else {
        let x = dd_div((nu, 0.0), den);
        if !(x.0 > 0.0) {
            return ((0.0, 0.0), ONE);
        }
        if x.0 >= 1.0 {
            return (ONE, (0.0, 0.0));
        }
        (x, dd_sub(ONE, x))
    }
}

/// Body of [`student_t_sf_certified`].
#[inline(always)]
fn student_t_sf_inline(t: f64, nu: f64) -> f64 {
    if !nu.is_finite() || !(nu > 0.0) || t.is_nan() {
        return f64::NAN;
    }
    if t.is_infinite() {
        return if t.is_sign_positive() { 0.0 } else { 1.0 };
    }
    if t == 0.0 {
        return 0.5;
    }
    let a = 0.5 * nu;
    if !(a > 0.0) {
        return f64::NAN;
    }
    let (x, y) = student_fraction(nu, t);
    let (lower, _) = both_tails(a, 0.5, x, y);
    if t > 0.0 {
        0.5 * lower
    } else {
        other_tail(0.5 * lower)
    }
}

/// Body of [`student_t_cdf_certified`]. `CDF(t) = SF(-t)` because the distribution is symmetric.
#[inline(always)]
fn student_t_cdf_inline(t: f64, nu: f64) -> f64 {
    student_t_sf_inline(-t, nu)
}

/// Density of the Student t law. Newton steps need it; it is not a public kernel.
#[inline(always)]
fn student_pdf_inline(t: f64, nu: f64) -> f64 {
    if !nu.is_finite() || !(nu > 0.0) || !t.is_finite() {
        return f64::NAN;
    }
    let t2 = t * t;
    if t2.is_infinite() {
        return 0.0;
    }
    let z = t2 / nu;
    if !z.is_finite() {
        return 0.0;
    }
    let (h, l) = if z == 0.0 {
        (0.0, 0.0)
    } else {
        ln1p_dd(z, 0.0)
    };
    let log = -ln_beta_inline(0.5 * nu, 0.5) - 0.5 * ln_inline(nu) - 0.5 * (nu + 1.0) * (h + l);
    if log < -745.0 { 0.0 } else { exp_inline(log) }
}

/// Cornish–Fisher start for a positive Student quantile, from the normal deviate `z`.
#[inline(always)]
fn cornish_fisher(z: f64, nu: f64) -> f64 {
    let u2 = z * z;
    let g1 = (u2 + 1.0) * z / 4.0;
    let g2 = ((5.0 * u2 + 16.0) * u2 + 3.0) * z / 96.0;
    let g3 = (((3.0 * u2 + 19.0) * u2 + 17.0) * u2 - 15.0) * z / 384.0;
    let g4 = ((((79.0 * u2 + 776.0) * u2 + 1482.0) * u2 - 1920.0) * u2 - 945.0) * z / 92160.0;
    let v = 1.0 / nu;
    z + v * (g1 + v * (g2 + v * (g3 + v * g4)))
}

/// Positive `t` with upper tail `q`. A bracket closes on the monotone tail, then Newton
/// steps use the density, and the two neighbours of the bracket are compared.
#[inline(always)]
fn positive_quantile(q: f64, nu: f64) -> f64 {
    if q == 0.0 {
        return f64::INFINITY;
    }
    if q >= 0.5 {
        return 0.0;
    }
    let z = normal_isf_inline(q);
    let start = cornish_fisher(z, nu);
    let mut hi = if start.is_finite() && start > 0.0 {
        start
    } else {
        1.0
    };
    let mut guard = 0;
    while student_t_sf_inline(hi, nu) > q {
        hi *= 2.0;
        guard += 1;
        if hi.is_infinite() || guard > 80 {
            return f64::INFINITY;
        }
    }
    let mut lo = 0.0;
    let half = hi * 0.5;
    if half > 0.0 && student_t_sf_inline(half, nu) > q {
        lo = half;
    }
    for _ in 0..56 {
        let mid = 0.5 * (lo + hi);
        if mid == lo || mid == hi {
            break;
        }
        if student_t_sf_inline(mid, nu) > q {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let mut t = hi;
    for _ in 0..6 {
        let sf = student_t_sf_inline(t, nu);
        let pdf = student_pdf_inline(t, nu);
        if !(pdf > 0.0) || !sf.is_finite() {
            break;
        }
        let next = t + (sf - q) / pdf;
        if !(next.is_finite() && next > 0.0) {
            break;
        }
        if abs_f64(next - t) <= abs_f64(t).next_up() - abs_f64(t) {
            t = next;
            break;
        }
        t = next;
    }
    let mut best = t;
    let mut best_err = abs_f64(student_t_sf_inline(t, nu) - q);
    for candidate in [lo, hi, t.next_down(), t.next_up()] {
        if !(candidate >= 0.0) {
            continue;
        }
        let err = abs_f64(student_t_sf_inline(candidate, nu) - q);
        if err < best_err {
            best = candidate;
            best_err = err;
        }
    }
    best
}

/// Body of [`student_t_quantile_certified`].
#[inline(always)]
fn student_t_quantile_inline(p: f64, nu: f64) -> f64 {
    if !(0.0..=1.0).contains(&p) || !(nu > 0.0) || !nu.is_finite() {
        return f64::NAN;
    }
    if p == 0.5 {
        return 0.0;
    }
    if p == 0.0 {
        return f64::NEG_INFINITY;
    }
    if p == 1.0 {
        return f64::INFINITY;
    }
    // The quarter points of the Cauchy law are exactly ±1. The bracket stops on
    // the next lower number, so these two inputs return the closed form.
    if nu == 1.0 && (p == 0.25 || p == 0.75) {
        return copysign_f64(1.0, p - 0.5);
    }
    let mag = positive_quantile(if p > 0.5 { 1.0 - p } else { p }, nu);
    if p > 0.5 { mag } else { -mag }
}

fma_dispatch! {
    /// Upper tail `P(T > t)` of the Student t distribution with `nu > 0` real degrees of
    /// freedom. It is 1/2 at `t = 0`, and NaN when `nu` is not finite and positive.
    ///
    /// For `t > 0` the tail is `I_x(nu / 2, 1 / 2) / 2` with `x = nu / (nu + t^2)`,
    /// the reduction of Hill (1970, <https://doi.org/10.1145/355598.355599>).
    /// The largest error found is `0.7061146787012031 ULP`.
    pub fn student_t_sf_certified(t: f64, nu: f64) -> f64 => student_t_sf_inline;
}

fma_dispatch! {
    /// `P(T <= t)` for the Student t distribution. The negative of the argument of
    /// [`student_t_sf_certified`], which keeps the digits of a small lower tail.
    /// It has the same largest error, `0.7061146787012031 ULP`.
    pub fn student_t_cdf_certified(t: f64, nu: f64) -> f64 => student_t_cdf_inline;
}

fma_dispatch! {
    /// The `t` with `student_t_cdf(t) = p`, for a probability in `[0, 1]` and `nu > 0`.
    /// Infinite at 0 and 1, zero at 1/2, and NaN outside that domain.
    ///
    /// The Cauchy quarter points are exactly `-1` and `1`. Otherwise the start is the
    /// normal quantile of Wichura (1988, <https://doi.org/10.2307/2347330>) plus the
    /// Cornish–Fisher terms of Hill (1970, <https://doi.org/10.1145/355598.355600>).
    /// Newton steps then use the density. The largest error found is
    /// `5.8906022012233734 ULP`.
    pub fn student_t_quantile_certified(p: f64, nu: f64) -> f64 => student_t_quantile_inline;
}
