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

use crate::eft::{fma_dispatch, fma_f64, two_prod_fma};
use crate::elem::{
    abs_f64, copysign_f64, exp_inline, ln_dd, ln_inline, pow2_normal, scale_pow2_exact_or_ro,
};
use crate::lanes::{fast_two_sum, two_sum};
use crate::siam::sqrt_f64;
use crate::special::{
    INV_SQRT_PI_HI, abs_sinpi_dd, dd_add, dd_div, dd_mul, erf_ratio_dd, erfcx_pos_dd, exp_minus_dd,
    horner_dd,
};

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

/// `ln(q + q_lo)` for a positive double-double value.
#[inline(always)]
fn ln_of_dd(q: (f64, f64)) -> (f64, f64) {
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
fn ln_gamma_near_two(z: f64) -> (f64, f64) {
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
fn stirling_correction(x: (f64, f64)) -> (f64, f64) {
    let r = dd_div((1.0, 0.0), x);
    let (first, first_lo) = dd_mul(r, (STIRLING_FIRST_HI, STIRLING_FIRST_LO));
    let w = r.0 * r.0;
    (first, first_lo + r.0 * w * polynomial(&STIRLING_TAIL, w))
}

/// `c + mu` for a constant `c` of at least 0.1 in magnitude.
#[inline(always)]
fn add_correction((c, c_lo): (f64, f64), (mu, mu_lo): (f64, f64)) -> (f64, f64) {
    let (s, s_lo) = fast_two_sum(c, mu);
    (s, s_lo + (c_lo + mu_lo))
}

/// `x (ln(x) - 1)` and `ln(x)` for `x >= 8`.
///
/// Every partial sum of Stirling's formula that starts with the product is smaller than
/// the product, so none of them overflows before the result does.
#[inline(always)]
fn stirling_main(x: f64) -> ((f64, f64), (f64, f64)) {
    let l = ln_dd(x);
    let (m, m_lo) = fast_two_sum(l.0, -1.0);
    (dd_mul((x, 0.0), (m, m_lo + l.1)), l)
}

/// `ln Gamma(x)` for `x >= 8`.
#[inline(always)]
fn ln_gamma_stirling(x: f64) -> (f64, f64) {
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
fn ln_gamma_shifted(x: f64) -> (f64, f64) {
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
    let l = ln_of_dd(if q.0 < 0.0 { (-q.0, -q.1) } else { q });
    dd_add(ln_gamma_near_two(z), (-l.0, -l.1))
}

/// `ln |Gamma(x)|` for `x <= -18` from `Gamma(-y) Gamma(y) = -pi / (y sin(pi y))`, infinite
/// at a pole.
#[inline(always)]
fn ln_gamma_reflected(x: f64) -> (f64, f64) {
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
fn normal_center_dd(x: f64) -> (f64, f64) {
    let ratio = erf_ratio_dd(two_prod_fma(0.5 * x, x));
    let half_inv_sqrt_2 = (0.5 * INV_SQRT_2_HI, 0.5 * INV_SQRT_2_LO);
    dd_mul((x, 0.0), dd_mul(half_inv_sqrt_2, ratio))
}

/// The probability above `x`, `exp(-x^2 / 2) erfcx(x / sqrt(2)) / 2 = (hi + lo) * 2^m`,
/// and `exp(-x^2 / 2) / 2^m`, for `0.5 < x <= 38.6`.
#[inline(always)]
fn normal_tail_dd(x: f64) -> ((f64, f64), f64, i32) {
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
