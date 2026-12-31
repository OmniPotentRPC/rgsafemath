// MIT License
// Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>

//! Special functions on double-double arithmetic (`no_std`, no `libm` dependency).
//!
//! - [`erfcx_certified`]: one pole-free Mobius `(11, 11)` rational on
//!   `t = (x - 3) / (x + 3)` for all `x >= 0` (`exact_rel <= 1.09e-18`,
//!   `min Q(t) = 0.9014`)
//! - [`erfcx_deriv_certified`]: its derivative, as a rational of degree `(12, 12)` in the
//!   same `t`, and [`erfcx_deriv`] from the value of `erfcx` at hand
//! - [`erfc_certified`] and [`erf_certified`]: exact split of `x^2` with `exp` and
//!   `erfcx` in double-double, which avoids the ~200-ULP rounding cliff of
//!   `exp(-x^2)`, and a series on `|x| <= 0.5`
//! - [`lambert_w0_certified`] and [`lambert_wm1_certified`]: branch-point Puiseux series
//!   around `-1/e` (Corless et al. 1996) and Halley steps with a double-double residual
//! - [`phi1_certified`] and [`phi2_certified`]: Kassam--Trefethen (2005)
//!   exponential-integrator functions `(exp(x) - 1)/x` and `(exp(x) - 1 - x)/x^2`
//! - [`sinpi_certified`] and [`cospi_certified`]: IEEE 754-2019 recommended functions
//!   with exact zeros at integers and half-integers
//! - [`sinhc_pair_certified`]: `sinh(x)/x` and `(x cosh(x) - sinh(x))/x^3`
//! - [`log_add_exp_certified`] and [`log_sum_exp_certified`]: shifted by the maximum
//!   (Blanchard, Higham & Higham 2021)
//!
//! Every series starts with its exact leading coefficients, held to ~106 bits where
//! rounding them would show. The remaining coefficients are minimax fits from Sollya 8.0
//! or from `scripts/certify/kernel_tables_derive.py`. Output bits do not depend on the
//! architecture, nor on whether an FMA runs in hardware. The `*_slice` functions run the
//! same kernels on several elements at a time.
//!
//! The error quoted with each kernel is the largest one found by the random searches of
//! `scripts/certify/sweep_hard_cases.c`, re-evaluated against 256-bit values. It is a
//! measurement, not a proved bound.

mod erfcx_fine;

use crate::eft::{Sum2, fma_dispatch, fma_f64, sum2, two_prod_fma};
use crate::elem::{
    abs_f64, copysign_f64, exp_certified, exp_certified_slice, exp_dd, exp_dd_unscaled,
    exp_dd_unscaled_lanes, exp_fine_dd, exp_inline, ln_dd, ln_inline, ln1p_certified, ln1p_dd,
    pow2_normal, quiet_nan, scale_pow2_exact_or_ro,
};
use crate::elem::{exp_close_unscaled, exp_scale_exponent};
use crate::lanes::{
    Kernel, Lanes, TableLanes, fast_two_sum, map_slice, map_slice_switch, map_switch_parallel,
    sign_not, two_sum,
};

// ============================================================================
// Internal 106-bit double-double arithmetic helpers (no_std, zero libm)
// ============================================================================

#[inline(always)]
pub(crate) fn dd_add<L: Lanes>(a: (L, L), b: (L, L)) -> (L, L) {
    let (s, e) = two_sum(a.0, b.0);
    fast_two_sum(s, e + (a.1 + b.1))
}

/// A double-double constant in every lane.
#[inline(always)]
fn splat_dd<L: Lanes>((hi, lo): (u64, u64)) -> (L, L) {
    (L::splat_bits(hi), L::splat_bits(lo))
}

#[inline(always)]
pub(crate) fn dd_mul<L: Lanes>(a: (L, L), b: (L, L)) -> (L, L) {
    let (p, e) = a.0.two_prod(b.0);
    fast_two_sum(p, e + a.0.fma(b.1, a.1 * b.0))
}

#[inline(always)]
pub(crate) fn dd_div<L: Lanes>(a: (L, L), b: (L, L)) -> (L, L) {
    let q1 = a.0 / b.0;
    let (p_hi, p_lo) = q1.two_prod(b.0);
    let (r_hi, r_lo) = two_sum(a.0, -p_hi);
    let r = r_hi + (r_lo - p_lo + a.1 - q1 * b.1);
    let q2 = r / b.0;
    fast_two_sum(q1, q2)
}

/// `1 / b` as an unevaluated sum, with one division.
///
/// The sum is not normalized, and its relative error is about `2^-104`.
#[inline(always)]
pub(crate) fn dd_recip<L: Lanes>(b: (L, L)) -> (L, L) {
    let one = L::splat(1.0);
    let r = one / b.0;
    (r, ((-r).fma(b.0, one) - r * b.1) * r)
}

/// `a / b` as an unevaluated sum, with one division where [`dd_div`] takes two.
///
/// The sum is not normalized, and its relative error is about `2^-103`.
#[inline(always)]
pub(crate) fn dd_ratio<L: Lanes>(a: (L, L), b: (L, L)) -> (L, L) {
    let r = L::splat(1.0) / b.0;
    let q = a.0 * r;
    (q, ((-q).fma(b.0, a.0) + (a.1 - q * b.1)) * r)
}

/// Square root of a positive double-double value.
#[inline(always)]
pub(crate) fn dd_sqrt<L: Lanes>(q: (L, L)) -> (L, L) {
    let s = q.0.sqrt();
    let (p, p_err) = s.two_prod(s);
    fast_two_sum(s, ((q.0 - p) - p_err + q.1) / (L::splat(2.0) * s))
}

/// `s = x y + c` rounded once, and the rounded value of `x y + c - s`.
///
/// Requires `|x y| <= |c| / 2` or `c == 0`, which makes `c - s` exact.
#[inline(always)]
fn fma_with_error<L: Lanes>(x: L, y: L, c: L) -> (L, L) {
    let s = x.fma(y, c);
    (s, x.fma(y, c - s))
}

/// `2^-900`. Below it, the low part of a product `c x` can underflow.
pub(crate) const TINY: f64 = f64::from_bits(0x07b0_0000_0000_0000);

/// `(c_hi + c_lo) * ax` rounded once, for `0 < ax < TINY`. Scaling by `2^200` keeps the
/// low part.
#[inline]
fn mul_tiny(c_hi: f64, c_lo: f64, ax: f64) -> f64 {
    const TWO_200: f64 = f64::from_bits(0x4c70_0000_0000_0000);
    let xs = ax * TWO_200;
    let (h, h_lo) = two_prod_fma(c_hi, xs);
    scale_pow2_exact_or_ro(h, h_lo + c_lo * xs, -200)
}

use crate::siam::sqrt_f64;

// ============================================================================
// 1. erfcx (Mobius (11, 11) rational), erfc, erf
// ============================================================================

/// Certified supnorm relative error of the Mobius `(11, 11)` rational core of
/// [`erfcx_certified`] across `[0, +inf)` (`min Q(t) = 0.9014 > 0`, pole-free).
pub const ERFCX_MOBIUS_REL_BOUND: f64 = 1.1e-18;

pub(crate) const INV_SQRT_PI_HI: f64 = f64::from_bits(0x3fe2_0dd7_5042_9b6d);
pub(crate) const INV_SQRT_PI_LO: f64 = f64::from_bits(0x3c61_ae3a_914f_ed80);

/// Degree-11 numerator `(hi, lo)` of `g(t) = (x + 3) * erfcx(x)` for `t = (x - 3)/(x + 3)`.
const ERFCX_P: [(u64, u64); 12] = [
    (0x3ff1_2f21_ddd9_f5e2, 0xbc99_61e6_1585_6590),
    (0xbfd4_d78e_7808_ec33, 0x3c7a_b885_7804_faf4),
    (0x3ff0_1ad7_8cac_ad4e, 0x3c75_038f_8c79_845e),
    (0xbfd0_e2cf_836b_20f0, 0x3c7d_fad3_c9a7_1b03),
    (0x3fd7_92c8_102b_62ea, 0x3c7b_d21e_d36e_93fd),
    (0xbfb6_284f_dd90_0327, 0x3c57_4a3c_3845_0620),
    (0x3faf_d2ba_61b3_b644, 0x3c42_49b7_e199_be6c),
    (0xbf89_2753_5dff_befd, 0x3c1a_9e56_fc1c_9743),
    (0x3f71_ba2a_9b38_742a, 0xbc18_d74c_f5ae_a768),
    (0xbf43_b729_3867_811b, 0xbbe6_0257_73da_0e50),
    (0x3f15_520e_3cec_3c8a, 0xbb4f_a54b_bdb4_4062),
    (0xbed2_7584_c0dd_9f43, 0x3b53_5401_a481_a6e9),
];

/// Degree-11 denominator `(hi, lo)` of `g(t) = (x + 3) * erfcx(x)` (`Q(t) >= 0.9014` on `[-1, 1]`).
const ERFCX_Q: [(u64, u64); 12] = [
    (0x3ff0_0000_0000_0000, 0x0000_0000_0000_0000),
    (0x3fe0_9e27_0617_78f4, 0x3c87_211c_715e_a291),
    (0x3fea_12a8_3ed5_8f60, 0xbc8a_07b6_6f96_f280),
    (0x3fdb_678d_9a2e_efdc, 0xbc7f_36e4_a1be_ab4c),
    (0x3fd2_514d_fd5b_c5e3, 0xbc51_fb22_2f7b_96ad),
    (0x3fbf_4a20_c346_e6a0, 0xbc55_89db_33e8_f723),
    (0x3fa8_bcff_9d51_fdc8, 0xbc3f_545f_3df4_7a2a),
    (0x3f8d_59fc_b252_5157, 0xbc06_f261_cdb9_0742),
    (0x3f6b_e0a4_b166_c76f, 0xbc00_eadf_d126_47ae),
    (0x3f43_095f_2196_a818, 0xbbdc_8610_c123_43de),
    (0x3f11_1800_94a5_9aa7, 0x3baa_c5db_a45d_3d18),
    (0x3ecd_fbc5_cb96_c8e3, 0xbb0c_f2b0_7b27_6f5d),
];

/// First two coefficients of `erf(x) / x` in `x^2`, `2 / sqrt(pi)` and
/// `-2 / (3 sqrt(pi))`, to ~106 bits.
const ERF_C1_HI: f64 = f64::from_bits(0x3ff2_0dd7_5042_9b6d);
const ERF_C1_LO: f64 = f64::from_bits(0x3c71_ae3a_914f_ed80);
const ERF_C3_HI: f64 = f64::from_bits(0xbfd8_1274_6b03_79e7);
const ERF_C3_LO: f64 = f64::from_bits(0x3c6e_e12e_49ca_b700);
/// Minimax coefficients of the remaining terms on `|x| <= 0.5`, fitted with `c1` and
/// `c3` held at their exact values (`scripts/certify/kernel_tables_derive.py`).
const ERF_TAIL: [u64; 8] = [
    0x3fbc_e2f2_1a04_2bab, // c5
    0xbf9b_82ce_3128_4158, // c7
    0x3f75_65bc_d0c0_05a4, // c9
    0xbf4c_02db_2b0d_ba43, // c11
    0x3f1f_9a2b_d61a_42d4, // c13
    0xbeef_4be5_0f2e_e67c, // c15
    0x3ebb_7a22_c8bf_d15d, // c17
    0xbe83_b277_a960_b090, // c19
];

/// Degree-12 numerator `(hi, lo)` of `g(t) = -(x + 3)^2 * erfcx'(x)` for `t = (x - 3)/(x + 3)`.
/// `P / Q` has a relative error of at most `2.3e-19`.
const SLOPE_P: [(u64, u64); 13] = [
    (0x3fff_5184_16b7_479d, 0xbc8e_3901_a9eb_bcfd),
    (0xc005_4f4a_3143_52f4, 0xbc74_e3ed_200c_af16),
    (0x400f_4278_9198_08f8, 0xbc80_8481_77e1_965f),
    (0xc00a_7efb_03e5_4268, 0xbca1_8b9a_175d_4f8f),
    (0x4004_c7b8_8799_16e3, 0x3c9c_febc_f0f2_eeeb),
    (0xbff7_e9f7_2fb7_d6b2, 0xbc86_b999_e2f3_b0d7),
    (0x3fe7_da8d_7101_b43e, 0xbc69_ba88_2142_ea80),
    (0xbfd2_7413_7e51_b58b, 0xbc56_84f6_fff1_22f4),
    (0x3fb7_3d1d_f4c0_41c7, 0x3c4e_dcaf_70f7_2ed0),
    (0xbf96_1c65_0234_2099, 0xbbb4_722c_b1da_b43f),
    (0x3f6e_a9b9_d591_5c14, 0xbbdb_a7e5_de9c_1723),
    (0xbf3b_5e52_7f3b_04e1, 0x3bda_c4b5_38b3_23a4),
    (0x3ef7_c067_cf95_a1ca, 0x3b92_0245_9825_715b),
];

/// Degree-12 denominator `(hi, lo)` of the same `g(t)` (`Q(t) >= 0.99` on `[-1, 1]`).
const SLOPE_Q: [(u64, u64); 13] = [
    (0x3ff0_0000_0000_0000, 0x0000_0000_0000_0000),
    (0x3fc2_8a73_2bda_e0c0, 0x3c6a_bf86_be51_132b),
    (0x3fea_af50_d5c8_6125, 0x3c65_8181_32ec_e716),
    (0x3fcf_03e5_1cdd_64b2, 0x3c40_027a_a638_29de),
    (0x3fd2_d32c_9b0d_8f23, 0xbc79_e8d9_2d79_b365),
    (0x3fba_1883_7f8d_a9f1, 0xbc40_b985_f756_b87c),
    (0x3fac_aa99_f022_d0c3, 0xbc46_eb00_f3b2_24e0),
    (0x3f91_99e6_dbf1_2031, 0xbc33_6ce2_4f92_f3f3),
    (0x3f76_1597_144f_1543, 0x3c0e_9fe1_0dd9_ff1f),
    (0x3f52_f63a_e324_44f8, 0x3bf6_1bd9_4ae4_d9f5),
    (0x3f2a_12e7_5694_a783, 0x3bbe_cc75_7c39_c641),
    (0x3ef6_6e68_3d28_ec49, 0xbb33_d158_3306_7226),
    (0x3eb3_e1ce_f07c_08eb, 0x3b4f_1f57_470b_b800),
];

/// `(t, x + 3)` in double-double, with `t = (x - 3) / (x + 3)`.
#[inline(always)]
fn mobius<L: Lanes>(x: L) -> ((L, L), (L, L)) {
    let three = L::splat(3.0);
    let den = two_sum(x, three);
    (dd_div(two_sum(x, -three), den), den)
}

/// `p(t)` and `q(t)` in double-double. The coefficients start with the constant ones.
///
/// Splits both polynomials into even and odd parts in `t`, which halves the length of the
/// chains of operations that wait for each other.
#[inline(always)]
fn quotient_parts<L: Lanes, const N: usize>(
    p: &[(u64, u64); N],
    q: &[(u64, u64); N],
    t: (L, L),
) -> ((L, L), (L, L)) {
    let t2 = dd_mul(t, t);
    // The highest even power, and the highest odd one next to it.
    let mut k = (N - 1) & !1;
    let odd = (N - 2) | 1;
    let (mut p_even, mut p_odd) = (splat_dd(p[k]), splat_dd(p[odd]));
    let (mut q_even, mut q_odd) = (splat_dd(q[k]), splat_dd(q[odd]));
    while k > 0 {
        k -= 2;
        p_even = dd_add(dd_mul(p_even, t2), splat_dd(p[k]));
        if k + 1 < odd {
            p_odd = dd_add(dd_mul(p_odd, t2), splat_dd(p[k + 1]));
        }
        q_even = dd_add(dd_mul(q_even, t2), splat_dd(q[k]));
        if k + 1 < odd {
            q_odd = dd_add(dd_mul(q_odd, t2), splat_dd(q[k + 1]));
        }
    }
    (
        dd_add(p_even, dd_mul(t, p_odd)),
        dd_add(q_even, dd_mul(t, q_odd)),
    )
}

/// The rational of [`erfcx_certified`] for `0 < x <= 1e15`, in double-double.
#[inline(always)]
fn erfcx_rational<L: Lanes>(x: L) -> (L, L) {
    let (t, den) = mobius(x);
    let (p, q) = quotient_parts(&ERFCX_P, &ERFCX_Q, t);
    dd_div(dd_div(p, q), den)
}

/// `-erfcx'(x)` for `0 <= x <= 1e15`, in double-double. It is positive.
#[inline(always)]
fn slope_rational<L: Lanes>(x: L) -> (L, L) {
    let (t, den) = mobius(x);
    let (p, q) = quotient_parts(&SLOPE_P, &SLOPE_Q, t);
    dd_div(p, dd_mul(q, dd_mul(den, den)))
}

/// Double-double `erfcx(x)` for `x >= 0`.
#[inline(always)]
pub(crate) fn erfcx_pos_dd(x: f64) -> (f64, f64) {
    if x == 0.0 {
        return (1.0, 0.0);
    }
    if x > 1.0e15 {
        return dd_div((INV_SQRT_PI_HI, INV_SQRT_PI_LO), (x, 0.0));
    }
    erfcx_rational(x)
}

struct Erfcx;

impl Kernel<1> for Erfcx {
    #[inline(always)]
    fn covers<L: Lanes>(x: L) -> bool {
        // Subtracting 1 makes a zero negative, like the negative numbers.
        x.sub_bits(1.0e15_f64.to_bits() + 1)
            .and_not(x.sub_bits(1))
            .all_negative()
    }
    #[inline(always)]
    fn eval<L: Lanes + TableLanes>(x: L) -> [L; 1] {
        let (hi, lo) = erfcx_rational(x);
        [hi + lo]
    }
    #[inline(always)]
    fn scalar(x: f64) -> [f64; 1] {
        [erfcx_certified(x)]
    }
}

/// `exp(x^2) = (hi + lo) * 2^m` for `|x| <= 27`.
#[inline(always)]
fn exp_square_dd(x: f64) -> ((f64, f64), i32) {
    let (x2_hi, x2_lo) = two_prod_fma(x, x);
    let (eh, el, m) = exp_dd_unscaled(x2_hi);
    // Multiply by exp(x2_lo) ~ 1 + x2_lo + 0.5*x2_lo^2 (|x2_lo| < 1e-13).
    let corr = x2_lo + 0.5 * x2_lo * x2_lo;
    (dd_mul((eh, el), (1.0, corr)), m)
}

/// Body of [`erfcx_certified`].
#[inline(always)]
pub(crate) fn erfcx_inline(x: f64) -> f64 {
    if x.is_nan() {
        return quiet_nan(x);
    }
    if x == f64::INFINITY {
        return 0.0;
    }
    if x == f64::NEG_INFINITY {
        return f64::INFINITY;
    }
    if x >= 0.0 {
        let (hi, lo) = erfcx_pos_dd(x);
        return hi + lo;
    }
    let ax = -x;
    // 2*exp(x*x) first overflows at this binary64. The previous float stays finite.
    if ax >= 26.628_735_713_751_492 {
        return f64::INFINITY;
    }
    let (e_unscaled, m) = exp_square_dd(ax);
    let two_e_hi = scale_pow2_exact_or_ro(e_unscaled.0, e_unscaled.1, m + 1);
    if ax > 6.5 {
        return two_e_hi;
    }
    let scale = pow2_normal(m + 1);
    let two_e = (e_unscaled.0 * scale, e_unscaled.1 * scale);
    let neg = erfcx_pos_dd(ax);
    let res = dd_add(two_e, (-neg.0, -neg.1));
    res.0 + res.1
}

fma_dispatch! {
    /// Scaled complementary error function `erfcx(x) = exp(x^2) * erfc(x)`.
    ///
    /// For `x >= 0` it evaluates one pole-free Mobius `(11, 11)` rational on
    /// `t = (x - 3) / (x + 3)` in double-double, without calling `exp`. For `x < 0` it
    /// evaluates `2 * exp(x^2) - erfcx(-x)` with an exact split of `x^2`. The largest
    /// error found is `0.510 ULP`.
    pub fn erfcx_certified(x: f64) -> f64 => crate::quick::erfcx, else erfcx_inline;
}

struct ErfcxDeriv;

impl Kernel<1> for ErfcxDeriv {
    #[inline(always)]
    fn covers<L: Lanes>(x: L) -> bool {
        x.sub_bits(1.0e15_f64.to_bits() + 1)
            .and_not(x)
            .all_negative()
    }
    #[inline(always)]
    fn eval<L: Lanes + TableLanes>(x: L) -> [L; 1] {
        let (hi, lo) = slope_rational(x);
        [-(hi + lo)]
    }
    #[inline(always)]
    fn scalar(x: f64) -> [f64; 1] {
        [erfcx_deriv_certified(x)]
    }
}

/// Body of [`erfcx_deriv_certified`].
#[inline(always)]
fn erfcx_deriv_certified_inline(x: f64) -> f64 {
    if x.is_nan() {
        return quiet_nan(x);
    }
    if x > 1.0e15 {
        // The exact value is below half of the smallest binary64 number.
        if x > 1.0e162 {
            return -0.0;
        }
        // The first term of the asymptotic series, 1 / (sqrt(pi) x^2). The next one is below
        // 2^-98 of it. With a scaled x every step stays among the normal numbers.
        let xs = (x * pow2_normal(-400), 0.0);
        let (hi, lo) = dd_div(dd_div((INV_SQRT_PI_HI, INV_SQRT_PI_LO), xs), xs);
        return -scale_pow2_exact_or_ro(hi, lo, -800);
    }
    if x >= 0.0 {
        let (hi, lo) = slope_rational(x);
        return -(hi + lo);
    }
    // erfcx(x) = 2 exp(x^2) - erfcx(-x), so that two terms of the same sign are left.
    let ax = -x;
    // Here 4 ax exp(ax^2) is above the largest binary64 number.
    if ax > 26.6 {
        return f64::NEG_INFINITY;
    }
    let (e, m) = exp_square_dd(ax);
    let (hi, lo) = dd_mul(e, (4.0 * ax, 0.0));
    // The other term is below 2^-71 of this one.
    if ax > 6.5 {
        return -scale_pow2_exact_or_ro(hi, lo, m);
    }
    let scale = pow2_normal(m);
    let (hi, lo) = dd_add((hi * scale, lo * scale), slope_rational(ax));
    -(hi + lo)
}

fma_dispatch! {
    /// Derivative of [`erfcx_certified`], `erfcx'(x) = 2 x erfcx(x) - 2/sqrt(pi)`.
    ///
    /// For a large `x` the two terms agree in about `2 log2(x)` bits. For `x >= 0` this
    /// therefore evaluates one pole-free rational of degree `(12, 12)` in
    /// `t = (x - 3) / (x + 3)` for the difference itself, in double-double. For `x < 0` it
    /// is `-4 |x| exp(x^2) + erfcx'(|x|)`, where nothing cancels. The largest error found is
    /// `0.503 ULP`, subnormal results included.
    pub fn erfcx_deriv_certified(x: f64) -> f64 => erfcx_deriv_certified_inline;
}

/// `c_k = (2k + 1)!! / 2^k` for `k = 1..=16`. Only the last two products round.
///
/// With `t = 1/x^2`, `erfcx'(x) ~ -(1 - c_1 t + c_2 t^2 - ...) t / sqrt(pi)`.
const ERFCX_DERIV_SERIES: [f64; 16] = {
    let mut c = [1.5; 16];
    let mut k = 1;
    while k < c.len() {
        c[k] = c[k - 1] * (k as f64 + 1.5);
        k += 1;
    }
    c
};

/// Body of [`erfcx_deriv`].
#[inline(always)]
fn erfcx_deriv_inline(x: f64, y: f64) -> f64 {
    if x >= 10.0 {
        // The exact value is below half of the smallest binary64 number.
        if x > 1.0e162 {
            return -0.0;
        }
        let r = 1.0 / x;
        // b + b_lo = 1 / (sqrt(pi) x^2)
        let a = INV_SQRT_PI_HI * r;
        let a_lo = (fma_f64(-a, x, INV_SQRT_PI_HI) + INV_SQRT_PI_LO) * r;
        let b = a * r;
        let b_lo = (fma_f64(-b, x, a) + a_lo) * r;
        // t + t_lo = 1 / x^2
        let t = r * r;
        let t_lo = fma_f64(r, r, -t) + 2.0 * t * fma_f64(-r, x, 1.0);

        let mut tail = ERFCX_DERIV_SERIES[15];
        for &c in ERFCX_DERIV_SERIES[1..15].iter().rev() {
            tail = fma_f64(-t, tail, c);
        }
        let (q, q_lo) = fma_with_error(-t, tail, ERFCX_DERIV_SERIES[0]);
        // The sum of the series is 1 - w - w_lo.
        let w = t * q;
        let w_lo = fma_f64(t, q, -w) + (t_lo * q + t * q_lo);
        return -(b + fma_f64(b, -w, b_lo - (b * w_lo + b_lo * w)));
    }
    let two_y = 2.0 * y;
    let p = x * two_y;
    if !p.is_finite() {
        return p;
    }
    let p_lo = fma_f64(x, two_y, -p);
    let (s, s_lo) = two_sum(p, -2.0 * INV_SQRT_PI_HI);
    s + (s_lo + p_lo - 2.0 * INV_SQRT_PI_LO)
}

fma_dispatch! {
    /// Derivative of `erfcx` at `x`, given `y = erfcx(x)`.
    ///
    /// Below `x = 10` this is `2 x y - 2/sqrt(pi)` in double-double. For `x > 0` the two
    /// terms cancel, which multiplies the rounding error of `y` by about `2 x^2`, so the
    /// relative error grows to about `2e-14` at `x = 10`. From there on the value comes
    /// from 17 terms of the asymptotic series, and `y` is not used. The largest error
    /// found is then `0.510 ULP` up to `x = 1e152`. Above that the correction term
    /// underflows and the error stays below 1 ULP. [`erfcx_deriv_certified`] does not need
    /// `y` and has a small error everywhere, at the cost of a second rational.
    ///
    /// The automatic-differentiation rule for PyTorch calls this function, and the CUDA
    /// kernel repeats its steps.
    pub fn erfcx_deriv(x: f64, y: f64) -> f64 => erfcx_deriv_inline;
}

/// Double-double Horner step `c + w y` for `|c| > |w y|`. The low part collects the
/// rounding errors of the leading product and sum.
#[inline(always)]
pub(crate) fn horner_dd<L: Lanes>(y: (L, L), w: (L, L), c: (L, L)) -> (L, L) {
    let (p, p_err) = y.0.two_prod(w.0);
    let p_lo = y.0.fma(w.1, y.1.fma(w.0, p_err));
    let (s, s_err) = fast_two_sum(c.0, p);
    (s, s_err + (p_lo + c.1))
}

/// Double-double `erf(x) / x` as a function of `w = x^2`, for `w <= 1/4`.
#[inline(always)]
pub(crate) fn erf_ratio_dd<L: Lanes>(w: (L, L)) -> (L, L) {
    let mut p = L::splat_bits(ERF_TAIL[7]);
    for i in (1..7).rev() {
        p = p.fma(w.0, L::splat_bits(ERF_TAIL[i]));
    }
    let y = fast_two_sum(L::splat_bits(ERF_TAIL[0]), p * w.0);
    let y = horner_dd(y, w, (L::splat(ERF_C3_HI), L::splat(ERF_C3_LO)));
    horner_dd(y, w, (L::splat(ERF_C1_HI), L::splat(ERF_C1_LO)))
}

/// If both ends round alike, keep that result. Each window is narrower
/// than one spacing, so adjacent answers differ in the low bit. A close
/// neighbor in the vector must leave every other lane unchanged.
#[inline(always)]
fn round_gaussian<L: Lanes>(hi: L, lo: L, radius: L, refine: impl FnOnce() -> L) -> L {
    let left = hi + (lo - radius);
    let right = hi + (lo + radius);
    if left.all_equal(right) {
        return left;
    }
    L::blend(right.sub_bits_lanes(left), left, refine())
}

/// For |x| <= 1/2 the first omitted term in erf(x) / x is below 1.1e-32.
#[inline(always)]
pub(crate) fn erf_series<L: Lanes>(x: L) -> (L, L) {
    let zero = L::splat(0.0);
    let one = (L::splat(1.0), zero);
    let w = (-x).two_prod(x);
    let mut y = dd_ratio(one, (L::splat(39.0), zero));
    for k in (1..=19).rev() {
        let c = dd_ratio(one, (L::splat(f64::from(2 * k - 1)), zero));
        let term = dd_ratio(dd_mul(w, y), (L::splat(f64::from(k)), zero));
        y = dd_add(c, term);
    }
    let scale = (L::splat(ERF_C1_HI), L::splat(ERF_C1_LO));
    dd_mul(dd_mul((x, zero), scale), y)
}

/// Signed erf, or 1 + erf when evaluating erfc with the negated argument.
#[inline(always)]
fn small_gaussian<L: Lanes, const ADD_ONE: bool>(x: L) -> L {
    let add = |(h, l)| {
        if ADD_ONE {
            let (s, e) = fast_two_sum(L::splat(1.0), h);
            (s, e + l)
        } else {
            (h, l)
        }
    };
    let (q, q_lo) = erf_ratio_dd(x.two_prod(x));
    let (h, h_err) = x.two_prod(q);
    let (hi, lo) = add(fast_two_sum(h, x.fma(q_lo, h_err)));
    round_gaussian(hi, lo, h.abs() * L::splat(1.0e-18), || {
        let (s, e) = add(erf_series(x));
        s + e
    })
}

/// `exp(-h - l) = (hi + lo) * 2^m` for `|h| <= 750` and `|l| <= 2^-43`.
///
/// With `h + l` an exact square, `exp(-h) * (1 - l + l^2/2)` avoids the ~200-ULP
/// rounding cliff of `exp(-x^2)`.
#[inline(always)]
pub(crate) fn exp_minus_dd((h, l): (f64, f64)) -> ((f64, f64), i32) {
    let (eh, el, m) = exp_dd_unscaled(-h);
    (correct_square((eh, el), l), m)
}

/// exp(-x^2) times erfcx(x). Keep the scaling word for the final
/// round-to-odd step when the result can be subnormal.
#[inline(always)]
pub(crate) fn erfc_close<L: Lanes + TableLanes>(x: L) -> ((L, L), L) {
    let (t, den) = mobius(x);
    let (p, q) = quotient_parts(&erfcx_fine::P, &erfcx_fine::Q, t);
    let value = dd_div(dd_div(p, q), den);
    let (h, l) = x.two_prod(x);
    let (e, word) = exp_close_unscaled(-h);
    (dd_mul(correct_square(e, l), value), word)
}

#[inline(always)]
fn correct_square<L: Lanes>(e: (L, L), l: L) -> (L, L) {
    dd_mul(e, (L::splat(1.0), -l + (L::splat(0.5) * l) * l))
}

/// Body of [`erfc_certified`].
#[inline(always)]
pub(crate) fn erfc_inline(x: f64) -> f64 {
    if x.is_nan() {
        return quiet_nan(x);
    }
    let ax = abs_f64(x);
    if ax <= 0.5 {
        return erfc_lanes(x);
    }
    if x < -6.5 {
        return 2.0;
    }
    // Past x = 27.3, erfc(x) < 2^-1075 (rounds to 0.0 in binary64).
    if x > 27.3 {
        return 0.0;
    }
    if x > ERFC_VECTOR_MAX {
        let ((c, lo), word) = erfc_close(x);
        return scale_pow2_exact_or_ro(c, lo, exp_scale_exponent(word));
    }
    if x > 0.0 {
        erfc_pos_rounded(x)
    } else {
        erfc_neg_rounded(x)
    }
}

fma_dispatch! {
    /// Complementary error function `erfc(x) = 1 - erf(x)`, down to subnormal
    /// underflow near `x = 27.28`.
    ///
    /// Every branch is a double-double value that is rounded once, with a
    /// Boldo--Melquiond round-to-odd step in the subnormal range. Close
    /// roundings use a longer series or a degree-eighteen quotient.
    pub fn erfc_certified(x: f64) -> f64 => crate::quick::erfc, else erfc_inline;
}

/// Body of [`erf_certified`].
#[inline(always)]
pub(crate) fn erf_inline(x: f64) -> f64 {
    if x.is_nan() {
        return quiet_nan(x);
    }
    if x == 0.0 {
        return x;
    }
    let ax = abs_f64(x);
    let y = if ax < TINY {
        mul_tiny(ERF_C1_HI, ERF_C1_LO, ax)
    } else if ax <= 0.5 {
        small_gaussian::<_, false>(ax)
    } else if ax >= 6.0 {
        1.0
    } else {
        erf_mag_from_erfc(ax)
    };
    copysign_f64(y, x)
}

fma_dispatch! {
    /// Error function `erf(x)`, subnormal inputs included.
    ///
    /// Uses a double-double series for `|x| <= 0.5` and `1 - erfc(|x|)` in
    /// double-double above. The scalar and vector kernels refine the same midpoints.
    pub fn erf_certified(x: f64) -> f64 => crate::quick::erf, else erf_inline;
}

#[inline(always)]
fn erf_fast<L: Lanes>(x: L) -> L {
    let wide = x.abs().abs_within(0.5);
    let below = x.abs() - L::splat(TINY);
    wide.and_not(below)
}

/// Sign bit set except on NaN and on the open interval `(0, TINY)`.
#[inline(always)]
fn erf_domain<L: Lanes>(x: L) -> L {
    let ax = x.abs();
    let not_nan = ax.sub_bits(0x7ff0_0000_0000_0001);
    let below = ax.abs_within(f64::from_bits(TINY.to_bits() - 1));
    let zero = ax.sub_bits(1);
    let tiny_open = below.and(sign_not(zero));
    not_nan.and(sign_not(tiny_open))
}

#[inline(always)]
fn erf_lanes<L: Lanes>(x: L) -> L {
    small_gaussian::<_, false>(x.abs()).negate_by_bit(x, 63)
}

/// `1 - erfc(|x|)` with the scalar split, for `0.5 < |x| < 6`.
#[inline(always)]
fn erf_mag_from_erfc<L: Lanes + TableLanes>(ax: L) -> L {
    gaussian_tail(ax, L::splat_bits(1), 1.0)
}

#[inline(always)]
fn erf_mid<L: Lanes>(x: L) -> L {
    let ax = x.abs();
    let above = L::splat(0.5) - ax;
    let below = ax - L::splat(6.0);
    above.and(below)
}

#[inline(always)]
fn erf_big<L: Lanes>(x: L) -> L {
    let ax = x.abs();
    let not_nan = ax.sub_bits(0x7ff0_0000_0000_0001);
    let prev = f64::from_bits(6.0_f64.to_bits() - 1);
    sign_not(ax.abs_within(prev)).and(not_nan)
}

#[inline(always)]
fn erf_wide<L: Lanes + TableLanes>(x: L) -> L {
    if erf_fast(x).all_negative() {
        return erf_lanes(x);
    }
    if erf_mid(x).all_negative() {
        return erf_mag_from_erfc(x.abs()).negate_by_bit(x, 63);
    }
    if erf_big(x).all_negative() {
        return L::splat(1.0).negate_by_bit(x, 63);
    }
    let ax = x.abs();
    let small_bit = ax.abs_within(0.5).shr_bits::<63>();
    let big_bit = erf_big(x).shr_bits::<63>();
    let small = small_gaussian::<_, false>(L::blend(small_bit, L::splat(0.0), ax));
    let mid = erf_mag_from_erfc(L::blend(erf_mid(x).shr_bits::<63>(), L::splat(1.0), ax));
    let mag = L::blend(big_bit, L::blend(small_bit, mid, small), L::splat(1.0));
    let y = mag.negate_by_bit(x, 63);
    L::blend(ax.sub_bits(1).shr_bits::<63>(), y, x)
}

struct ErfSmall;

impl Kernel<1> for ErfSmall {
    const SEPARATE: bool = true;
    #[inline(always)]
    fn covers<L: Lanes>(x: L) -> bool {
        erf_fast(x).all_negative()
    }
    #[inline(always)]
    fn eval<L: Lanes + TableLanes>(x: L) -> [L; 1] {
        [erf_lanes(x)]
    }
    #[inline(always)]
    fn scalar(x: f64) -> [f64; 1] {
        [erf_certified(x)]
    }
}

struct ErfMid;

impl Kernel<1> for ErfMid {
    const SEPARATE: bool = true;
    #[inline(always)]
    fn covers<L: Lanes>(x: L) -> bool {
        erf_mid(x).all_negative()
    }
    #[inline(always)]
    fn eval<L: Lanes + TableLanes>(x: L) -> [L; 1] {
        [erf_mag_from_erfc(x.abs()).negate_by_bit(x, 63)]
    }
    #[inline(always)]
    fn scalar(x: f64) -> [f64; 1] {
        [erf_certified(x)]
    }
}

struct ErfBig;

impl Kernel<1> for ErfBig {
    const SEPARATE: bool = true;
    #[inline(always)]
    fn covers<L: Lanes>(x: L) -> bool {
        erf_big(x).all_negative()
    }
    #[inline(always)]
    fn eval<L: Lanes + TableLanes>(x: L) -> [L; 1] {
        [L::splat(1.0).negate_by_bit(x, 63)]
    }
    #[inline(always)]
    fn scalar(x: f64) -> [f64; 1] {
        [erf_certified(x)]
    }
}

struct Erf;

impl Kernel<1> for Erf {
    const SEPARATE: bool = true;
    #[inline(always)]
    fn covers<L: Lanes>(x: L) -> bool {
        erf_domain(x).all_negative()
    }
    #[inline(always)]
    fn eval<L: Lanes + TableLanes>(x: L) -> [L; 1] {
        [erf_wide(x)]
    }
    #[inline(always)]
    fn scalar(x: f64) -> [f64; 1] {
        [erf_certified(x)]
    }
    #[inline(always)]
    fn repairs_uncovered_lanes() -> bool {
        true
    }
    #[inline(always)]
    fn lane_in_domain(x: f64) -> bool {
        erf_domain(x).is_sign_negative()
    }
}

/// `out[i] = erf_certified(xs[i])`, with the same bits.
///
/// A nonzero subnormal argument is evaluated on its own. Every other argument
/// uses the vector body.
///
/// # Panics
/// If the slices differ in length.
#[inline]
pub fn erf_certified_slice(xs: &[f64], out: &mut [f64]) {
    map_slice_switch::<ErfSmall, ErfMid, ErfBig, Erf>(xs, out);
}

/// [`erf_certified_slice`] over chunks on the thread pool.
///
/// Without feature `par` this is the serial slice.
///
/// # Panics
/// If the slices differ in length.
#[inline]
pub fn erf_certified_slice_parallel(xs: &[f64], out: &mut [f64]) {
    map_switch_parallel::<ErfSmall, ErfMid, ErfBig, Erf>(xs, out);
}

/// `2^-60`. [`erfc_inline`] returns `1` below this magnitude.
const ERFC_TINY: f64 = 8.673_617_379_884_035e-19;

/// Largest `|x|` whose `erfc` vector body multiplies by a normal power of two.
///
/// Past this magnitude the scalar function still handles the subnormal tail.
const ERFC_VECTOR_MAX: f64 = 26.0;

#[inline(always)]
fn erfc_small<L: Lanes>(x: L) -> L {
    x.abs().abs_within(0.5)
}

#[inline(always)]
fn erfc_domain<L: Lanes>(x: L) -> L {
    x.abs().abs_within(ERFC_VECTOR_MAX)
}

/// Evaluate erfc(x) or subtract it from 1 (erf) or 2 (negative erfc).
/// The error scales with the tail. Keep the last subtraction compensated
/// so the test uses the rounding boundary of the requested function.
#[inline(always)]
fn gaussian_tail<L: Lanes + TableLanes>(ax: L, subtract: L, offset: f64) -> L {
    let one = L::splat(1.0);
    let parts = |(c, lo): (L, L), scale: L| {
        let (s, e) = fast_two_sum(L::splat(offset), -c * scale);
        (
            L::blend(subtract, c, s),
            L::blend(subtract, lo, e - lo * scale),
        )
    };
    let (h, l) = ax.two_prod(ax);
    let (eh, el, scale) = exp_dd_unscaled_lanes(-h);
    let c = dd_mul(correct_square((eh, el), l), erfcx_rational(ax));
    let (hi, lo) = parts(c, scale);
    let unit = L::blend(subtract, scale, one);
    // The degree-eleven quotient contributes 1.1e-18 relative error
    // and the reduced exponential about 2^-62.
    let radius = c.0 * L::splat(2.0e-18) * L::blend(subtract, one, scale);
    unit * round_gaussian(hi, lo, radius, || {
        let (v, word) = erfc_close(ax);
        let precise_scale = one.scale_by_bits5(word);
        let (s, e) = parts(v, precise_scale);
        // The fused and unfused reductions may choose adjacent table
        // entries. Express both answers in units of the first scale.
        let ratio = L::blend(subtract, precise_scale / scale, one);
        (s + e) * ratio
    })
}

#[inline(always)]
fn erfc_pos_rounded<L: Lanes + TableLanes>(x: L) -> L {
    gaussian_tail(x, L::splat(0.0), 2.0)
}

#[inline(always)]
fn erfc_neg_rounded<L: Lanes + TableLanes>(x: L) -> L {
    gaussian_tail(x.abs(), L::splat_bits(1), 2.0)
}

#[inline(always)]
fn erfc_pos_band<L: Lanes>(x: L) -> L {
    let above = L::splat(0.5) - x;
    above.and(x.abs_within(ERFC_VECTOR_MAX))
}

#[inline(always)]
fn erfc_neg_band<L: Lanes>(x: L) -> L {
    let below_half = x + L::splat(0.5);
    let at_least = sign_not(x + L::splat(6.5));
    below_half.and(at_least)
}

#[inline(always)]
fn erfc_lanes<L: Lanes>(x: L) -> L {
    let end = f64::from_bits(ERFC_TINY.to_bits() - 1);
    let tiny = x.abs().abs_within(end).shr_bits::<63>();
    let full = small_gaussian::<_, true>(-x);
    L::blend(tiny, full, L::splat(1.0))
}

#[inline(always)]
fn erfc_wide<L: Lanes + TableLanes>(x: L) -> L {
    if erfc_small(x).all_negative() {
        return erfc_lanes(x);
    }
    if erfc_pos_band(x).all_negative() {
        return erfc_pos_rounded(x);
    }
    if erfc_neg_band(x).all_negative() {
        return erfc_neg_rounded(x);
    }
    if (x + L::splat(6.5)).all_negative() {
        return L::splat(2.0);
    }
    let ax = x.abs();
    let small_bit = erfc_small(x).shr_bits::<63>();
    let small = erfc_lanes(L::blend(small_bit, L::splat(0.0), x));
    let tail = L::blend(small_bit, ax, L::splat(1.0));
    let signed = gaussian_tail(tail, x.shr_bits::<63>(), 2.0);
    let saturated = L::blend((x + L::splat(6.5)).shr_bits::<63>(), signed, L::splat(2.0));
    L::blend(small_bit, saturated, small)
}

struct ErfcSmall;

impl Kernel<1> for ErfcSmall {
    const SEPARATE: bool = true;
    #[inline(always)]
    fn covers<L: Lanes>(x: L) -> bool {
        erfc_small(x).all_negative()
    }
    #[inline(always)]
    fn eval<L: Lanes + TableLanes>(x: L) -> [L; 1] {
        [erfc_lanes(x)]
    }
    #[inline(always)]
    fn scalar(x: f64) -> [f64; 1] {
        [erfc_certified(x)]
    }
}

struct ErfcPos;

impl Kernel<1> for ErfcPos {
    const SEPARATE: bool = true;
    #[inline(always)]
    fn covers<L: Lanes>(x: L) -> bool {
        erfc_pos_band(x).all_negative()
    }
    #[inline(always)]
    fn eval<L: Lanes + TableLanes>(x: L) -> [L; 1] {
        [erfc_pos_rounded(x)]
    }
    #[inline(always)]
    fn scalar(x: f64) -> [f64; 1] {
        [erfc_certified(x)]
    }
}

struct ErfcNeg;

impl Kernel<1> for ErfcNeg {
    const SEPARATE: bool = true;
    #[inline(always)]
    fn covers<L: Lanes>(x: L) -> bool {
        erfc_neg_band(x).all_negative()
    }
    #[inline(always)]
    fn eval<L: Lanes + TableLanes>(x: L) -> [L; 1] {
        [erfc_neg_rounded(x)]
    }
    #[inline(always)]
    fn scalar(x: f64) -> [f64; 1] {
        [erfc_certified(x)]
    }
}

struct Erfc;

impl Kernel<1> for Erfc {
    const SEPARATE: bool = true;
    #[inline(always)]
    fn covers<L: Lanes>(x: L) -> bool {
        erfc_domain(x).all_negative()
    }
    #[inline(always)]
    fn eval<L: Lanes + TableLanes>(x: L) -> [L; 1] {
        [erfc_wide(x)]
    }
    #[inline(always)]
    fn scalar(x: f64) -> [f64; 1] {
        [erfc_certified(x)]
    }
    #[inline(always)]
    fn repairs_uncovered_lanes() -> bool {
        true
    }
    #[inline(always)]
    fn lane_in_domain(x: f64) -> bool {
        erfc_domain(x).is_sign_negative()
    }
}

/// `out[i] = erfc_certified(xs[i])`, with the same bits.
///
/// An argument outside `[-26, 26]` is evaluated on its own. Every argument
/// inside that interval uses the vector body.
///
/// # Panics
/// If the slices differ in length.
#[inline]
pub fn erfc_certified_slice(xs: &[f64], out: &mut [f64]) {
    map_slice_switch::<ErfcPos, ErfcNeg, ErfcSmall, Erfc>(xs, out);
}

/// [`erfc_certified_slice`] over chunks on the thread pool.
///
/// Without feature `par` this is the serial slice.
///
/// # Panics
/// If the slices differ in length.
#[inline]
pub fn erfc_certified_slice_parallel(xs: &[f64], out: &mut [f64]) {
    map_switch_parallel::<ErfcPos, ErfcNeg, ErfcSmall, Erfc>(xs, out);
}

// ============================================================================
// 2. Certified Lambert W0 and W_{-1} (Puiseux EFT + 106-bit DD Halley)
// ============================================================================

const E_HI: f64 = f64::from_bits(0x4005_bf0a_8b14_5769);
const E_LO: f64 = f64::from_bits(0x3ca4_d57e_e2b1_013a);
/// High binary64 part of `1 / e` (branch point `-1 / e` of Lambert `W`).
pub const INV_E_HI: f64 = f64::from_bits(0x3fd7_8b56_362c_ef38);

/// Exact Puiseux coefficients `c[k]` of `W((p^2/2 - 1)/e) = -1 + sum_{k=1}^{19} c[k] p^k`
/// (Corless, Gonnet, Hare, Jeffrey & Knuth 1996, Adv. Comput. Math. 5, 329--359).
const LAMBERT_PUISEUX: [u64; 20] = [
    0x0000_0000_0000_0000, // c[0]
    0x3ff0_0000_0000_0000, // c[1] = 1
    0xbfd5_5555_5555_5555, // c[2] = -1/3
    0x3fc3_8e38_e38e_38e4, // c[3] = 11/72
    0xbfb4_629b_7f0d_462a, // c[4]
    0x3fa6_c901_e573_ac90, // c[5]
    0xbf9a_9bbc_b24f_e29f, // c[6]
    0x3f90_02c9_8983_bc43, // c[7]
    0xbf83_b205_65de_449c, // c[8]
    0x3f78_a2b4_a926_30e7, // c[9]
    0xbf6f_38df_0d49_1306, // c[10]
    0x3f63_fee4_64a7_d9c5, // c[11]
    0xbf59_d620_108b_4284, // c[12]
    0x3f50_d075_d983_b845, // c[13]
    0xbf46_05a9_5d04_e643, // c[14]
    0x3f3c_ff77_5471_5cf2, // c[15]
    0xbf33_2e4f_1bc6_82e6, // c[16]
    0x3f29_7a8d_fca0_9940, // c[17]
    0xbf20_fbca_7a21_5b09, // c[18]
    0x3f16_b701_d0ea_b7e4, // c[19]
];

/// Compute `2 * (e * z + 1)` in 106-bit EFT for `z` near `-1/e`.
#[inline(always)]
fn branch_distance_2ez1(z: f64) -> (f64, f64) {
    let (p_hi, p_lo) = two_prod_fma(E_HI, z);
    let (s_hi, s_lo) = two_sum(p_hi, 1.0);
    let (ez1_hi, ez1_lo) = two_sum(s_hi, s_lo + p_lo + E_LO * z);
    (2.0 * ez1_hi, 2.0 * ez1_lo)
}

#[inline(always)]
fn eval_puiseux_dd(p_hi: f64, p_lo: f64) -> f64 {
    let mut q = f64::from_bits(LAMBERT_PUISEUX[19]);
    let mut k = 19usize;
    while k > 2 {
        k -= 1;
        q = fma_f64(q, p_hi, f64::from_bits(LAMBERT_PUISEUX[k]));
    }
    let c2 = f64::from_bits(LAMBERT_PUISEUX[2]);
    let (t_hi, t_lo) = two_sum(-1.0, p_hi);
    let corr = t_lo + p_lo + fma_f64(p_hi * p_hi, q, 2.0 * p_hi * p_lo * c2);
    t_hi + corr
}

#[inline(always)]
fn halley_dd_polish(mut w: f64, z: f64) -> f64 {
    let (e_hi, e_lo) = exp_dd(w);
    let (we_hi, mut we_lo) = two_prod_fma(w, e_hi);
    we_lo += w * e_lo;
    let (r_hi, r_lo) = two_sum(we_hi, -z);
    let f = r_hi + (r_lo + we_lo);
    let wp1 = w + 1.0;
    let denom = e_hi * wp1 - 0.5 * (wp1 + 1.0) * f / wp1;
    w -= f / denom;
    w
}

/// Newton correction for `w + ln|w| = ln|z|` with a double-double residual, where `lz`
/// is `ln|z|`. The caller subtracts it from `w`.
#[inline(always)]
fn lambert_log_correction(w: f64, lz: (f64, f64)) -> f64 {
    let (lw, lw_lo) = ln_dd(abs_f64(w));
    let (s, s_lo) = two_sum(w, lw);
    let (r, r_lo) = two_sum(s, -lz.0);
    let residual = r + (r_lo + (s_lo + (lw_lo - lz.1)));
    residual * w / (w + 1.0)
}

/// Body of [`lambert_w0_certified`].
#[inline(always)]
fn lambert_w0_inline(z: f64) -> f64 {
    if z.is_nan() {
        return quiet_nan(z);
    }
    if z == f64::INFINITY {
        return f64::INFINITY;
    }
    if z == 0.0 {
        return z;
    }
    let mut w = if z < -0.32 {
        let (a_hi, a_lo) = branch_distance_2ez1(z);
        if a_hi <= 0.0 {
            return if a_hi == 0.0 { -1.0 } else { f64::NAN };
        }
        let p_hi = sqrt_f64(a_hi);
        let (sq_hi, sq_lo) = two_prod_fma(p_hi, p_hi);
        let p_lo = ((a_hi - sq_hi) - sq_lo + a_lo) / (2.0 * p_hi);
        if p_hi < 0.14 {
            return eval_puiseux_dd(p_hi, p_lo);
        }
        let c2 = f64::from_bits(LAMBERT_PUISEUX[2]);
        let c3 = f64::from_bits(LAMBERT_PUISEUX[3]);
        let c4 = f64::from_bits(LAMBERT_PUISEUX[4]);
        -1.0 + p_hi * (1.0 + p_hi * (c2 + p_hi * (c3 + p_hi * c4)))
    } else if z < 1.0 {
        if abs_f64(z) < 0.05 {
            z * (1.0 + z * (-1.0 + z * (1.5 + z * (-8.0 / 3.0 + z * (125.0 / 24.0)))))
        } else if z > -0.22 {
            z * (1.0 + (4.0 / 3.0) * z) / (1.0 + (7.0 / 3.0) * z + (5.0 / 6.0) * z * z)
        } else {
            let (a_hi, _) = branch_distance_2ez1(z);
            let p = sqrt_f64(if a_hi > 0.0 { a_hi } else { 0.0 });
            -1.0 + p * (1.0 + p * (-1.0 / 3.0 + p * (11.0 / 72.0))) / (1.0 + 0.18 * p * p)
        }
    } else {
        let l1 = ln_inline(z);
        if l1 > 1.0 {
            let l2 = ln_inline(l1);
            l1 - l2 + l2 / l1 + l2 * (l2 - 2.0) / (2.0 * l1 * l1)
        } else {
            0.567_143_290_409_783_8 + (z - 1.0) * 0.361_896_256_634_889_2
        }
    };

    for _ in 0..3 {
        let ew = exp_inline(w);
        let f = fma_f64(w, ew, -z);
        let wp1 = w + 1.0;
        let denom = ew * wp1 - 0.5 * (wp1 + 1.0) * f / wp1;
        let dw = f / denom;
        w -= dw;
        if abs_f64(dw) <= 1.0e-13 * (1.0 + abs_f64(w)) {
            break;
        }
    }
    if w > 680.0 {
        // The logarithmic form avoids exp(w) overflow near z ~ 1e300.
        return w - lambert_log_correction(w, ln_dd(z));
    }
    halley_dd_polish(w, z)
}

fma_dispatch! {
    /// Principal branch of the Lambert function, `W_0(z)` for `z >= -1/e`.
    ///
    /// Uses a branch-point Puiseux series near `-1/e`, where Halley steps would divide
    /// `0/0`, and Halley steps with a double-double residual elsewhere. The largest
    /// error found is `0.519 ULP`, near `z = -0.3646`. Away from the branch point it is
    /// `0.502 ULP`.
    pub fn lambert_w0_certified(z: f64) -> f64 => lambert_w0_inline;
}

/// Body of [`lambert_wm1_certified`].
#[inline(always)]
fn lambert_wm1_inline(z: f64) -> f64 {
    if z.is_nan() || z > 0.0 {
        return f64::NAN;
    }
    if z == 0.0 {
        return f64::NEG_INFINITY;
    }
    let mut w = if z < -0.32 {
        let (a_hi, a_lo) = branch_distance_2ez1(z);
        if a_hi <= 0.0 {
            return if a_hi == 0.0 { -1.0 } else { f64::NAN };
        }
        let p_hi = -sqrt_f64(a_hi);
        let (sq_hi, sq_lo) = two_prod_fma(p_hi, p_hi);
        let p_lo = ((a_hi - sq_hi) - sq_lo + a_lo) / (2.0 * p_hi);
        if -p_hi < 0.14 {
            return eval_puiseux_dd(p_hi, p_lo);
        }
        let c2 = f64::from_bits(LAMBERT_PUISEUX[2]);
        let c3 = f64::from_bits(LAMBERT_PUISEUX[3]);
        let c4 = f64::from_bits(LAMBERT_PUISEUX[4]);
        -1.0 + p_hi * (1.0 + p_hi * (c2 + p_hi * (c3 + p_hi * c4)))
    } else {
        let l1 = ln_inline(-z);
        let l2 = ln_inline(-l1);
        l1 - l2 + l2 / l1 + l2 * (l2 - 2.0) / (2.0 * l1 * l1)
    };

    if w < -680.0 {
        // The logarithmic form avoids exp(w) underflow for z near -1e-308.
        let lz = ln_dd(-z);
        for _ in 0..3 {
            let dw = lambert_log_correction(w, lz);
            w -= dw;
            if abs_f64(dw) <= 1.0e-15 * abs_f64(w) {
                break;
            }
        }
        return w;
    }

    for _ in 0..3 {
        let ew = exp_inline(w);
        let f = fma_f64(w, ew, -z);
        let wp1 = w + 1.0;
        let denom = ew * wp1 - 0.5 * (wp1 + 1.0) * f / wp1;
        let dw = f / denom;
        w -= dw;
        if abs_f64(dw) <= 1.0e-13 * abs_f64(w) {
            break;
        }
    }
    halley_dd_polish(w, z)
}

fma_dispatch! {
    /// Branch `-1` of the Lambert function, `W_{-1}(z)` for `-1/e <= z < 0`, subnormal
    /// `z` included. The largest error found is `0.509 ULP`.
    pub fn lambert_wm1_certified(z: f64) -> f64 => lambert_wm1_inline;
}

// ============================================================================
// 3. Kassam-Trefethen (2005) Exponential Integrator Functions phi_1, phi_2
// ============================================================================

/// `1/6` to ~106 bits.
const ONE_SIXTH_HI: f64 = f64::from_bits(0x3fc5_5555_5555_5555);
const ONE_SIXTH_LO: f64 = f64::from_bits(0x3c65_5555_5555_5555);
/// `1/24`, rounded.
const ONE_24TH: f64 = f64::from_bits(0x3fa5_5555_5555_5555);

/// Minimax coefficients of `phi1` from `x^3` on, on `|x| <= 0.5`, fitted with the
/// constants above in front of them (`scripts/certify/kernel_tables_derive.py`).
static PHI1_TAIL: [u64; 10] = [
    0x3fa5_5555_5555_558d, // c3
    0x3f81_1111_1111_1119, // c4
    0x3f56_c16c_16c0_0b4e, // c5
    0x3f2a_01a0_1a03_df8a, // c6
    0x3efa_01a0_1fdd_d605, // c7
    0x3ec7_1de3_9f02_fc3b, // c8
    0x3e92_7e44_9f2b_f751, // c9
    0x3e5a_e64f_021f_01d5, // c10
    0x3e22_022a_76ac_1df8, // c11
    0x3de6_164f_a40a_086b, // c12
];

/// Minimax coefficients of `phi2` from `x^3` on, in the same way.
static PHI2_TAIL: [u64; 10] = [
    0x3f81_1111_1111_111d, // c3
    0x3f56_c16c_16c1_6d6c, // c4
    0x3f2a_01a0_1a00_f95a, // c5
    0x3efa_01a0_19fd_d0ae, // c6
    0x3ec7_1de3_a841_418a, // c7
    0x3e92_7e4f_bcd0_cec0, // c8
    0x3e5a_e63a_0206_60f6, // c9
    0x3e21_eecf_f24b_6bb5, // c10
    0x3de6_268e_292a_20f8, // c11
    0x3da9_4e88_489d_46d2, // c12
];

/// `c0 + c1 x + c2 x^2 + x^3 P(x)` for `|x| <= 0.5` and the coefficients of `phi1` or
/// `phi2`.
///
/// The first three terms are within 1% of the sum, and both of their Horner steps have a
/// known error. The rest is small, so only the last addition has an error of half an ULP.
#[inline(always)]
fn phi_small<L: Lanes>(x: L, c0: f64, c1: (f64, f64), c2: f64, tail: &[u64; 10]) -> L {
    let x2 = x * x;
    let p = every_second(x2, tail, 1).fma(x, every_second(x2, tail, 0));
    let (s, s_err) = fma_with_error(x, L::splat(c2), L::splat(c1.0));
    let (r, r_err) = fma_with_error(x, s, L::splat(c0));
    r + x.fma(x2.fma(p, s_err + L::splat(c1.1)), r_err)
}

/// `c[i] + c[i + 2] y + ... + c[i + 8] y^4`.
#[inline(always)]
fn every_second<L: Lanes>(y: L, c: &[u64; 10], i: usize) -> L {
    L::splat_bits(c[i + 8])
        .fma(y, L::splat_bits(c[i + 6]))
        .fma(y, L::splat_bits(c[i + 4]))
        .fma(y, L::splat_bits(c[i + 2]))
        .fma(y, L::splat_bits(c[i]))
}

struct Phi1;

impl Kernel<1> for Phi1 {
    #[inline(always)]
    fn covers<L: Lanes>(x: L) -> bool {
        x.abs_within(0.5).all_negative()
    }
    #[inline(always)]
    fn eval<L: Lanes + TableLanes>(x: L) -> [L; 1] {
        // Adding -0.0 changes nothing, and the compiler drops it.
        [phi_small(x, 1.0, (0.5, -0.0), ONE_SIXTH_HI, &PHI1_TAIL)]
    }
    #[inline(always)]
    fn scalar(x: f64) -> [f64; 1] {
        [phi1_certified(x)]
    }
}

struct Phi2;

impl Kernel<1> for Phi2 {
    #[inline(always)]
    fn covers<L: Lanes>(x: L) -> bool {
        x.abs_within(0.5).all_negative()
    }
    #[inline(always)]
    fn eval<L: Lanes + TableLanes>(x: L) -> [L; 1] {
        let c1 = (ONE_SIXTH_HI, ONE_SIXTH_LO);
        [phi_small(x, 0.5, c1, ONE_24TH, &PHI2_TAIL)]
    }
    #[inline(always)]
    fn scalar(x: f64) -> [f64; 1] {
        [phi2_certified(x)]
    }
}

/// Body of [`phi1_certified`].
#[inline(always)]
fn phi1_inline(x: f64) -> f64 {
    if Phi1::covers(x) {
        return Phi1::eval(x)[0];
    }
    if x.is_nan() {
        return quiet_nan(x);
    }
    // exp(-45) < 2^-64
    if x < -45.0 {
        return -1.0 / x;
    }
    // phi_1(x) ~ exp(x)/x first overflows at this binary64, not at 716.
    if x >= 716.356_891_387_817_9 {
        return f64::INFINITY;
    }
    if x <= 709.0 {
        let (eh, el) = exp_dd(x);
        let num = dd_add((eh, el), (-1.0, 0.0));
        let res = dd_div(num, (x, 0.0));
        return res.0 + res.1;
    }
    let (mh, ml, k) = exp_dd_unscaled(x);
    let (qh, ql) = dd_div((mh, ml), (x, 0.0));
    scale_pow2_exact_or_ro(qh, ql, k)
}

fma_dispatch! {
    /// Kassam--Trefethen exponential-integrator function
    /// `phi_1(x) = (exp(x) - 1) / x`, with `phi_1(0) = 1` and no cancellation near 0.
    /// The largest error found is `0.519 ULP`.
    pub fn phi1_certified(x: f64) -> f64 => phi1_inline;
}

/// Body of [`phi2_certified`].
#[inline(always)]
fn phi2_inline(x: f64) -> f64 {
    if Phi2::covers(x) {
        return Phi2::eval(x)[0];
    }
    if x.is_nan() {
        return quiet_nan(x);
    }
    if x < -1.0e18 {
        return -1.0 / x;
    }
    if x < -40.0 {
        let (x2_hi, x2_lo) = two_prod_fma(x, x);
        let num = two_sum(-1.0, -x);
        let res = dd_div(num, (x2_hi, x2_lo));
        return res.0 + res.1;
    }
    if x > 723.0 {
        return f64::INFINITY;
    }
    if x <= 709.0 {
        let (eh, el) = exp_dd(x);
        let num = dd_add(dd_add((eh, el), (-1.0, 0.0)), (-x, 0.0));
        let (x2_hi, x2_lo) = two_prod_fma(x, x);
        let res = dd_div(num, (x2_hi, x2_lo));
        return res.0 + res.1;
    }
    let (mh, ml, k) = exp_dd_unscaled(x);
    let (x2_hi, x2_lo) = two_prod_fma(x, x);
    let (qh, ql) = dd_div((mh, ml), (x2_hi, x2_lo));
    scale_pow2_exact_or_ro(qh, ql, k)
}

fma_dispatch! {
    /// Kassam--Trefethen exponential-integrator function
    /// `phi_2(x) = (exp(x) - 1 - x) / x^2`, with `phi_2(0) = 1/2` and no cancellation
    /// near 0. The largest error found is `0.508 ULP`.
    pub fn phi2_certified(x: f64) -> f64 => phi2_inline;
}

// ============================================================================
// 4. IEEE 754-2019 sinpi(x) and cospi(x)
// ============================================================================

// For |r| <= 1/4 and w = r^2, both functions have the form a + b (d1 + d2 w + w^2 P(w)):
// sin(pi r) with a = 0 and b = r, cos(pi r) with a = 1 and b = w. Each constant holds
// the value of the sine, then the value of the cosine.

/// `d1` to ~106 bits: `pi` and `-pi^2 / 2`.
static TRIG_D1_HI: [u64; 2] = [0x4009_21fb_5444_2d18, 0xc013_bd3c_c9be_45de];
static TRIG_D1_LO: [u64; 2] = [0x3ca1_a626_3314_5c07, 0xbcb6_92b7_1366_cc04];
/// `d2`, rounded: `-pi^3 / 6` and `pi^4 / 24`.
static TRIG_D2: [u64; 2] = [0xc014_abbc_e625_be53, 0x4010_3c1f_081b_5ac4];
/// Minimax coefficients of `P`, fitted with the constants above in front of them
/// (`scripts/certify/kernel_tables_derive.py`).
static TRIG_TAIL: [[u64; 2]; 6] = [
    [0x4004_66bc_6775_ab7c, 0xbff5_5d3c_7e3c_b854], // r^5 and r^6
    [0xbfe3_2d2c_ce63_af7f, 0x3fce_1f50_686f_af13], // r^7 and r^8
    [0x3fb5_0783_49d9_d9c9, 0xbf9a_6d1e_f2d9_6ac8], // r^9 and r^10
    [0xbf7e_3076_ec7e_be8d, 0x3f5f_9ce3_95b5_6a2c], // r^11 and r^12
    [0x3f3e_908d_670b_0bc6, 0xbf1b_2f43_cca1_c49a], // r^13 and r^14
    [0xbef7_3d47_8b05_36f7, 0x0000_0000_0000_0000], // r^15 and none
];

/// `2^49`, the largest argument of [`trig_reduce`].
const TRIG_MAX: f64 = 562_949_953_421_312.0;

/// `ax = k / 2 + r` without rounding, for `0 <= ax <= 2^49`, an integer `k` and
/// `|r| <= 1/4`. Returns `(t, r)`, where the lowest bits of `t` are those of `k`.
#[inline(always)]
pub(crate) fn trig_reduce<L: Lanes>(ax: L) -> (L, L) {
    // 1.5 * 2^51, where neighbouring binary64 numbers are 1/2 apart.
    let shift = L::splat(3_377_699_720_527_872.0);
    let t = ax + shift;
    (t, ax - (t - shift))
}

/// `d1 + d2 w + w^2 P(w)` in double-double at `w + w_lo`, with the constants of the sine in
/// the lanes with bit 0 of `bits` clear and those of the cosine in the others. The first
/// two terms are within 1% of the sum.
#[inline(always)]
pub(crate) fn trig_series<L: Lanes>(w: L, w_lo: L, bits: L) -> (L, L) {
    let w2 = w * w;
    let p01 = trig_linear(w, bits, 0);
    let p = trig_linear(w, bits, 4)
        .fma(w2, trig_linear(w, bits, 2))
        .fma(w2, p01);

    let d2 = L::pick(bits, &TRIG_D2);
    let (q, q_err) = fma_with_error(w, d2, L::pick(bits, &TRIG_D1_HI));
    let q_err = q_err + L::pick(bits, &TRIG_D1_LO);
    (q, w_lo.fma(d2, w2.fma(p, q_err)))
}

/// [`trig_series`] with the last three steps of Horner's rule in double-double.
///
/// The rounding errors of [`trig_series`] reach 2% of a unit in the last place. That is
/// enough for a sum rounded once, but they add up in the quotient of two.
#[inline(always)]
pub(crate) fn trig_series_dd<L: Lanes>(w: L, w_lo: L, bits: L) -> (L, L) {
    let w2 = w * w;
    let tail = L::pick(bits, &TRIG_TAIL[5])
        .fma(w2, trig_linear(w, bits, 3))
        .fma(w2, trig_linear(w, bits, 1));

    let (c, c_err) = fma_with_error(w, tail, L::pick(bits, &TRIG_TAIL[0]));
    let (d, d_err) = fma_with_error(w, c, L::pick(bits, &TRIG_D2));
    let (q, q_err) = fma_with_error(w, d, L::pick(bits, &TRIG_D1_HI));
    let q_err = q_err + L::pick(bits, &TRIG_D1_LO);
    let slope = w.fma(c, d);
    (q, w_lo.fma(slope, w.fma(w.fma(c_err, d_err), q_err)))
}

/// `c[i] + c[i + 1] w` for the coefficients `c` of `P`.
#[inline(always)]
fn trig_linear<L: Lanes>(w: L, bits: L, i: usize) -> L {
    L::pick(bits, &TRIG_TAIL[i + 1]).fma(w, L::pick(bits, &TRIG_TAIL[i]))
}

/// `a + b q` as an unevaluated sum.
#[inline(always)]
pub(crate) fn trig_sum_dd<L: Lanes>(a: L, b: (L, L), q: (L, L)) -> (L, L) {
    let (h, h_err) = fma_with_error(b.0, q.0, a);
    (h, b.0.fma(q.1, b.1.fma(q.0, h_err)))
}

/// `a + b q` rounded once.
#[inline(always)]
pub(crate) fn trig_sum<L: Lanes>(a: L, b: (L, L), q: (L, L)) -> L {
    let (h, h_lo) = trig_sum_dd(a, b, q);
    h + h_lo
}

/// `sin(pi (k / 2 + r))` for the integer `k` in the lowest bits of `t`. Zeros are `+0`.
#[inline(always)]
fn sinpi_quadrant<L: Lanes>(t: L, r: L) -> L {
    // An odd k turns the sine into a cosine, and bit 1 of k is the sign.
    let zero = L::splat(0.0);
    let (w, w_lo) = r.two_prod(r);
    let a = L::pick(t, &[0, 0x3ff0_0000_0000_0000]);
    let b = (L::blend(t, r, w), L::blend(t, zero, w_lo));
    trig_sum(a, b, trig_series(w, w_lo, t)).negate_by_bit(t, 1) + zero
}

/// Sign bit set in the lanes that hold a zero or a magnitude from [`TINY`] to `limit`.
#[inline(always)]
pub(crate) fn zero_or_within<L: Lanes>(x: L, limit: f64) -> L {
    let ax = x.abs();
    // Subtracting 1 makes a zero negative, so a zero does not count as tiny.
    let tiny = ax.sub_bits(TINY.to_bits()).and_not(ax.sub_bits(1));
    ax.abs_within(limit).and_not(tiny)
}

struct SinPi;

impl Kernel<1> for SinPi {
    #[inline(always)]
    fn covers<L: Lanes>(x: L) -> bool {
        zero_or_within(x, TRIG_MAX).all_negative()
    }
    #[inline(always)]
    fn eval<L: Lanes + TableLanes>(x: L) -> [L; 1] {
        let (t, r) = trig_reduce(x.abs());
        [sinpi_quadrant(t, r).negate_by_bit(x, 63)]
    }
    #[inline(always)]
    fn scalar(x: f64) -> [f64; 1] {
        [sinpi_certified(x)]
    }
}

struct CosPi;

impl Kernel<1> for CosPi {
    #[inline(always)]
    fn covers<L: Lanes>(x: L) -> bool {
        x.abs_within(TRIG_MAX).all_negative()
    }
    #[inline(always)]
    fn eval<L: Lanes + TableLanes>(x: L) -> [L; 1] {
        // cos(pi x) = sin(pi (x + 1/2)), and t + 1/2 is exact.
        let (t, r) = trig_reduce(x.abs());
        [sinpi_quadrant(t + L::splat(0.5), r)]
    }
    #[inline(always)]
    fn scalar(x: f64) -> [f64; 1] {
        [cospi_certified(x)]
    }
}

/// [`SinPi`] and [`CosPi`] with one reduction.
struct SinCosPi;

impl Kernel<2> for SinCosPi {
    const SHORTEST: usize = 2;

    #[inline(always)]
    fn covers<L: Lanes>(x: L) -> bool {
        SinPi::covers(x)
    }
    #[inline(always)]
    fn eval<L: Lanes + TableLanes>(x: L) -> [L; 2] {
        let zero = L::splat(0.0);
        let (t, r) = trig_reduce(x.abs());
        let (w, w_lo) = r.two_prod(r);
        let sine = trig_series(w, w_lo, L::splat_bits(0));
        let cosine = trig_series(w, w_lo, L::splat_bits(1));
        let even = trig_sum(zero, (r, zero), sine);
        let odd = trig_sum(L::splat(1.0), (w, w_lo), cosine);
        // The cosine is one quadrant ahead of the sine.
        let u = t + L::splat(0.5);
        let s = L::blend(t, even, odd).negate_by_bit(t, 1) + zero;
        let c = L::blend(u, even, odd).negate_by_bit(u, 1) + zero;
        [s.negate_by_bit(x, 63), c]
    }
    #[inline(always)]
    fn scalar(x: f64) -> [f64; 2] {
        sincospi_certified(x).into()
    }
}

/// Exact IEEE-754 `floor(x)` without `std`.
#[inline(always)]
fn floor_f64(x: f64) -> f64 {
    const TWO52: f64 = 4_503_599_627_370_496.0; // 2^52
    let ax = abs_f64(x);
    if ax >= TWO52 || x.is_nan() {
        return x;
    }
    let t = if x >= 0.0 {
        (x + TWO52) - TWO52
    } else {
        (x - TWO52) + TWO52
    };
    if t > x { t - 1.0 } else { t }
}

/// [`sincospi_certified`] for the arguments that [`SinCosPi`] does not cover.
#[cold]
fn sincospi_extreme(x: f64) -> [f64; 2] {
    if !x.is_finite() {
        return [f64::NAN; 2];
    }
    let ax = abs_f64(x);
    let [s, c] = if ax < TINY {
        let [pi, pi_lo] = [TRIG_D1_HI[0], TRIG_D1_LO[0]].map(f64::from_bits);
        [mul_tiny(pi, pi_lo, ax), 1.0]
    } else {
        // ax mod 2, without rounding.
        SinCosPi::eval(ax - 2.0 * floor_f64(0.5 * ax))
    };
    [s.negate_by_bit(x, 63), c]
}

/// `|sin(pi ax)|` in double-double for `0 <= ax < 2^52`.
#[inline(always)]
pub(crate) fn abs_sinpi_dd(ax: f64) -> (f64, f64) {
    // ax mod 2, without rounding.
    let (t, r) = trig_reduce(ax - 2.0 * floor_f64(0.5 * ax));
    let (w, w_lo) = two_prod_fma(r, r);
    let q = trig_series(w, w_lo, t);
    let (h, h_lo) = if t.to_bits() & 1 == 0 {
        trig_sum_dd(0.0, (r, 0.0), q)
    } else {
        trig_sum_dd(1.0, (w, w_lo), q)
    };
    // The second term of the series makes h_lo up to 1% of h.
    let (hi, lo) = fast_two_sum(h, h_lo);
    if hi < 0.0 { (-hi, -lo) } else { (hi, lo) }
}

/// Body of [`sinpi_certified`].
#[inline(always)]
fn sinpi_inline(x: f64) -> f64 {
    if SinPi::covers(x) {
        SinPi::eval(x)[0]
    } else {
        sincospi_extreme(x)[0]
    }
}

fma_dispatch! {
    /// IEEE 754-2019 `sinpi(x) = sin(pi * x)` with exact zeros at the integers. The
    /// largest error found is `0.511 ULP`.
    pub fn sinpi_certified(x: f64) -> f64 => sinpi_inline;
}

/// Body of [`cospi_certified`].
#[inline(always)]
fn cospi_inline(x: f64) -> f64 {
    if CosPi::covers(x) {
        CosPi::eval(x)[0]
    } else {
        sincospi_extreme(x)[1]
    }
}

fma_dispatch! {
    /// IEEE 754-2019 `cospi(x) = cos(pi * x)` with exact `+0.0` at the half-integers.
    /// The largest error found is `0.511 ULP`.
    pub fn cospi_certified(x: f64) -> f64 => cospi_inline;
}

/// Body of [`sincospi_certified`].
#[inline(always)]
fn sincospi_inline(x: f64) -> (f64, f64) {
    if SinCosPi::covers(x) {
        SinCosPi::eval(x).into()
    } else {
        sincospi_extreme(x).into()
    }
}

fma_dispatch! {
    /// `(sin(pi * x), cos(pi * x))` from one argument reduction. Same bits as
    /// [`sinpi_certified`] and [`cospi_certified`].
    pub fn sincospi_certified(x: f64) -> (f64, f64) => sincospi_inline;
}

/// Exact `2^exp mod 360` for exact degree-angle reduction of huge binary64 integers (`|deg| >= 2^52`).
#[inline]
fn mod_pow2_360(mut exp: u32) -> u64 {
    let mut base = 2_u64;
    let mut acc = 1_u64;
    while exp > 0 {
        if (exp & 1) != 0 {
            acc = (acc * base) % 360;
        }
        base = (base * base) % 360;
        exp >>= 1;
    }
    acc
}

/// Reduce any finite degree angle to `(quadrant in 0..4, remainder in [-45, 45])` exactly.
#[inline(always)]
fn reduce_deg_exact(deg: f64) -> (u8, f64) {
    const TWO52: f64 = 4_503_599_627_370_496.0;
    if abs_f64(deg) < TWO52 {
        let q = floor_f64(deg / 90.0 + 0.5);
        let r = fma_f64(-q, 90.0, deg);
        let quad = (q as i64).rem_euclid(4) as u8;
        (quad, r)
    } else {
        let (neg, ma, ea) = crate::cert::decode_f64(deg);
        let mut rem = ((ma % 360) * mod_pow2_360(ea as u32)) % 360;
        if neg && rem != 0 {
            rem = 360 - rem;
        }
        let q = (rem + 45) / 90;
        let quad = (q & 3) as u8;
        let r = (rem as i64 - (q as i64) * 90) as f64;
        (quad, r)
    }
}

/// Double-double `(sin(deg * pi / 180), cos(deg * pi / 180))` with exact quadrant symmetry
/// and exact `{0, +-0.5, +-1}` at every multiple of `30` and `90` degrees.
#[inline(always)]
pub(crate) fn sincos_deg_dd(deg: f64) -> ((f64, f64), (f64, f64)) {
    if !deg.is_finite() {
        let nan = if deg.is_nan() {
            quiet_nan(deg)
        } else {
            f64::NAN
        };
        return ((nan, 0.0), (nan, 0.0));
    }
    if deg == 0.0 {
        return ((deg, deg), (1.0, 0.0));
    }
    let (quad, r) = reduce_deg_exact(deg);
    let (sin_r, cos_r) = if r == 0.0 {
        ((0.0, 0.0), (1.0, 0.0))
    } else if r == 30.0 {
        ((0.5, 0.0), dd_sqrt((0.75, 0.0)))
    } else if r == -30.0 {
        ((-0.5, 0.0), dd_sqrt((0.75, 0.0)))
    } else if abs_f64(r) < 1e-100 {
        let pi_dd = (f64::from_bits(TRIG_D1_HI[0]), f64::from_bits(TRIG_D1_LO[0]));
        let (q_hi, q_lo) = dd_div(pi_dd, (180.0, 0.0));
        let s = copysign_f64(mul_tiny(q_hi, q_lo, abs_f64(r)), r);
        ((s, 0.0), (1.0, 0.0))
    } else {
        let x0 = r / 180.0;
        let x1 = fma_f64(-x0, 180.0, r) / 180.0;
        let x = fast_two_sum(x0, x1);
        let (w, w_lo) = dd_mul(x, x);
        let (s_hi, s_lo) = trig_sum_dd(0.0, x, trig_series(w, w_lo, f64::from_bits(0)));
        let (c_hi, c_lo) = trig_sum_dd(1.0, (w, w_lo), trig_series(w, w_lo, f64::from_bits(1)));
        (fast_two_sum(s_hi, s_lo), fast_two_sum(c_hi, c_lo))
    };

    let neg = |(h, l): (f64, f64)| -> (f64, f64) {
        if h == 0.0 && l == 0.0 {
            (0.0, 0.0)
        } else {
            (-h, -l)
        }
    };
    match quad {
        0 => (sin_r, cos_r),
        1 => (cos_r, neg(sin_r)),
        2 => (neg(sin_r), neg(cos_r)),
        _ => (neg(cos_r), sin_r),
    }
}

#[inline(always)]
fn sin_deg_inline(deg: f64) -> f64 {
    let ((s_hi, s_lo), _) = sincos_deg_dd(deg);
    s_hi + s_lo
}

#[inline(always)]
fn cos_deg_inline(deg: f64) -> f64 {
    let (_, (c_hi, c_lo)) = sincos_deg_dd(deg);
    c_hi + c_lo
}

#[inline(always)]
fn sincos_deg_inline(deg: f64) -> (f64, f64) {
    let ((s_hi, s_lo), (c_hi, c_lo)) = sincos_deg_dd(deg);
    (s_hi + s_lo, c_hi + c_lo)
}

fma_dispatch! {
    /// Certified sine of an angle in degrees with exact quadrant reduction and exact
    /// `{0, +-0.5, +-1}` at every multiple of `30` and `90` degrees.
    pub fn sin_deg_certified(deg: f64) -> f64 => sin_deg_inline;
}

fma_dispatch! {
    /// Certified cosine of an angle in degrees with exact quadrant reduction and exact
    /// `{0, +-0.5, +-1}` at every multiple of `30` and `90` degrees.
    pub fn cos_deg_certified(deg: f64) -> f64 => cos_deg_inline;
}

fma_dispatch! {
    /// Certified `(sin_deg, cos_deg)` from a single exact quadrant reduction.
    pub fn sincos_deg_certified(deg: f64) -> (f64, f64) => sincos_deg_inline;
}

// ============================================================================
// 4b. sinhc_pair: (sinh(x)/x, (x*cosh(x) - sinh(x))/x^3)
// ============================================================================

/// Sollya 8.0 minimax coefficients for `sinhc(x) = 1 + (c2_hi + c2_lo)*w + w^2*tail(w)`
/// on `|x| <= 1` (`w = x^2`), relative error `< 3.1e-19`.
const SINHC_C2_HI: f64 = f64::from_bits(0x3fc5_5555_5555_5556);
const SINHC_C2_LO: f64 = f64::from_bits(0xbc69_19e1_3085_dc6e);
const SINHC_TAIL: [u64; 6] = [
    0x3f81_1111_1111_10a1,
    0x3f2a_01a0_1a02_91e2,
    0x3ec7_1de3_a45f_83d0,
    0x3e5a_e646_765c_0a48,
    0x3de6_11a3_a67f_e5ad,
    0x3d6b_4cf6_49aa_99a0,
];

/// First two coefficients of `(x*cosh(x) - sinh(x))/x^3` in `x^2`, `1/3` and `1/30`, to
/// ~106 bits.
const SINHC_E0_HI: f64 = f64::from_bits(0x3fd5_5555_5555_5555);
const SINHC_E0_LO: f64 = f64::from_bits(0x3c75_5555_5555_5555);
const SINHC_E1_HI: f64 = f64::from_bits(0x3fa1_1111_1111_1111);
const SINHC_E1_LO: f64 = f64::from_bits(0x3c21_1111_1111_1111);
/// Minimax coefficients of the remaining terms on `|x| <= 1`, fitted with `e0` and `e1`
/// held at their exact values (`scripts/certify/kernel_tables_derive.py`).
const SINHC_E_TAIL: [u64; 6] = [
    0x3f53_8138_1381_3802, // e2
    0x3ef7_1de3_a557_02c2, // e3
    0x3e90_cfeb_60ad_ce5a, // e4
    0x3e20_8db4_ec8d_f0ca, // e5
    0x3da7_8a7a_a777_f2d6, // e6
    0x3d29_a3f4_b1a3_82ec, // e7
];

/// Body of [`sinhc_pair_certified`].
#[inline(always)]
fn sinhc_pair_inline(x: f64) -> (f64, f64) {
    if x.is_nan() {
        return (f64::NAN, f64::NAN);
    }
    if x == 0.0 {
        return (1.0, 1.0 / 3.0);
    }
    let ax = abs_f64(x);
    if ax.is_infinite() {
        return (f64::INFINITY, f64::INFINITY);
    }
    if ax <= 1.0 {
        let (w_hi, w_lo) = two_prod_fma(ax, ax);
        let mut ps = f64::from_bits(SINHC_TAIL[5]);
        for i in (0..5).rev() {
            ps = fma_f64(ps, w_hi, f64::from_bits(SINHC_TAIL[i]));
        }
        let (t1, e1) = two_prod_fma(SINHC_C2_HI, w_hi);
        let (s1, es1) = two_sum(1.0, t1);
        let corr_s = es1 + e1 + fma_f64(SINHC_C2_HI, w_lo, SINHC_C2_LO * w_hi) + (w_hi * w_hi) * ps;
        let sinhc = s1 + corr_s;

        let mut pe = f64::from_bits(SINHC_E_TAIL[5]);
        for i in (0..5).rev() {
            pe = fma_f64(pe, w_hi, f64::from_bits(SINHC_E_TAIL[i]));
        }
        let (a, a_lo) = two_prod_fma(SINHC_E1_HI, w_hi);
        let (s2, s2_lo) = fast_two_sum(SINHC_E0_HI, a);
        let tail = fma_f64(SINHC_E1_HI, w_lo, w_hi * fma_f64(pe, w_hi, SINHC_E1_LO));
        let e_val = s2 + (s2_lo + ((a_lo + SINHC_E0_LO) + tail));
        return (sinhc, e_val);
    }
    if ax <= 680.0 {
        // Double-double sinh and cosh, so x*cosh(x) - sinh(x) keeps the cancelled bits.
        let ep = exp_dd(ax);
        let em = exp_dd(-ax);
        let sh = dd_mul((0.5, 0.0), dd_add(ep, (-em.0, -em.1)));
        let ch = dd_mul((0.5, 0.0), dd_add(ep, em));
        let sinhc = dd_div(sh, (ax, 0.0));
        let (x2_hi, x2_lo) = two_prod_fma(ax, ax);
        let x3 = dd_mul((x2_hi, x2_lo), (ax, 0.0));
        let num = dd_add(dd_mul((ax, 0.0), ch), (-sh.0, -sh.1));
        let e_dd = dd_div(num, x3);
        return (sinhc.0 + sinhc.1, e_dd.0 + e_dd.1);
    }
    // Both sinh(x)/x (~ exp(x)/(2x)) and (x*cosh(x)-sinh(x))/x^3 (~ exp(x)/(2x^2))
    // overflow f64::MAX well before x = 730 (thresholds ~717.05 and ~723.65), so guard
    // early to keep ax - SHIFT strictly inside exp_dd_unscaled's |x| <= 750 contract.
    if ax >= 730.0 {
        return (f64::INFINITY, f64::INFINITY);
    }
    // Shift by 16 so exp(ax - 16) stays inside exp_dd_unscaled (|x| <= 750).
    // exp(-2*ax) is 0 in binary64 here, so both components are pure exponentials.
    const SHIFT: f64 = 16.0;
    let (th, tl, m) = exp_dd_unscaled(ax - SHIFT);
    let half = dd_mul(exp_dd(SHIFT), (0.5, 0.0));
    let q = dd_div(dd_mul((th, tl), half), (ax, 0.0));
    let sinhc = scale_pow2_exact_or_ro(q.0, q.1, m);
    let (x2_hi, x2_lo) = two_prod_fma(ax, ax);
    let x3 = dd_mul((x2_hi, x2_lo), (ax, 0.0));
    let num = dd_mul(dd_mul((th, tl), half), (ax - 1.0, 0.0));
    let qe = dd_div(num, x3);
    let e_val = scale_pow2_exact_or_ro(qe.0, qe.1, m);
    (sinhc, e_val)
}

fma_dispatch! {
    /// `(sinh(x)/x, (x*cosh(x) - sinh(x))/x^3)`.
    ///
    /// Both components are even in `x`, smooth and cancellation-free across `x = 0`
    /// (`(1.0, 1.0/3.0)` at `0.0`), and finite up to their true binary64 overflow
    /// thresholds (`|x| ~ 717` and `|x| ~ 723.6`). The largest errors found are
    /// `0.514 ULP` and `0.510 ULP`.
    pub fn sinhc_pair_certified(x: f64) -> (f64, f64) => sinhc_pair_inline;
}

// ============================================================================
// 5. Blanchard-Higham-Higham (2021) Compensated log_add_exp and log_sum_exp
// ============================================================================

/// Body of [`log_add_exp_certified`].
#[inline(always)]
fn log_add_exp_inline(a: f64, b: f64) -> f64 {
    if a.is_nan() || b.is_nan() {
        return f64::NAN;
    }
    if a == f64::NEG_INFINITY {
        return b;
    }
    if b == f64::NEG_INFINITY {
        return a;
    }
    if a == f64::INFINITY || b == f64::INFINITY {
        return f64::INFINITY;
    }
    let (hi, lo) = if a >= b { (a, b) } else { (b, a) };
    let (d, d_lo) = two_sum(lo, -hi);
    if d <= -746.0 {
        return hi + 0.0;
    }
    if d < -700.0 {
        // exp(d) is below 2^-1009.
        if abs_f64(hi) >= TINY {
            return hi;
        }
        // The sum may be subnormal. It is formed at 2^1000 times its size and rounds once.
        let (e, e_lo, m) = exp_dd_unscaled(d);
        let unit = pow2_normal(m + 1000);
        let (s, s_lo) = two_sum(hi * pow2_normal(1000), e * unit);
        let (s, s_lo) = two_sum(s, s_lo + e_lo * unit);
        let sign = copysign_f64(1.0, s);
        return sign * scale_pow2_exact_or_ro(sign * s, sign * s_lo, -1000);
    }
    let (q, q_lo) = exp_fine_dd(d);
    let (l, l_lo) = ln1p_dd(q, q_lo + q * d_lo);
    let (s, s_lo) = two_sum(hi, l);
    s + (s_lo + l_lo)
}

fma_dispatch! {
    /// `ln(exp(a) + exp(b))` without overflow.
    ///
    /// Adds `ln(1 + exp(min - max))` to the larger argument in double-double. The
    /// largest error found is `0.501 ULP` away from the zero of the result. The result
    /// crosses zero where `exp(a) + exp(b) = 1`. Next to that curve the absolute error
    /// stays small, but the relative error is not bounded.
    pub fn log_add_exp_certified(a: f64, b: f64) -> f64 => log_add_exp_inline;
}

/// `ln(sum_i exp(x_i))` with a compensated sum (Blanchard, Higham & Higham 2021).
///
/// Shifts by `m = max_i x_i` and leaves one occurrence of `m` out of the sum
/// `s = sum_{i != k} exp(x_i - m)`, so that `m + ln(1 + s)` keeps terms with `s << 1`
/// that `1 + s` would absorb. The sum runs on [`Sum2`].
///
/// Each `x_i - m`, each exponential, the sum and the logarithm are rounded, so the
/// error can reach a few ULP. Next to a zero of the result only the absolute error is
/// small.
#[inline]
#[must_use]
pub fn log_sum_exp_certified(xs: &[f64]) -> f64 {
    if xs.is_empty() {
        return f64::NEG_INFINITY;
    }
    if xs.len() >= 16 {
        // A NaN near the start costs no more than the look at it.
        if xs[..16].iter().any(|x| x.is_nan()) {
            return f64::NAN;
        }
        return log_sum_exp_vectors(xs);
    }
    let mut max_idx = 0usize;
    let mut max_val = xs[0];
    if max_val.is_nan() {
        return f64::NAN;
    }
    for (i, &v) in xs.iter().enumerate().skip(1) {
        if v.is_nan() {
            return f64::NAN;
        }
        if v > max_val {
            max_val = v;
            max_idx = i;
        }
    }
    if max_val.is_infinite() {
        return max_val;
    }
    let mut acc = Sum2::new();
    for (i, &v) in xs.iter().enumerate() {
        if i == max_idx {
            continue;
        }
        let d = v - max_val;
        if d > -746.0 {
            acc.step(exp_certified(d));
        }
    }
    max_val + ln1p_certified(acc.value())
}

/// [`log_sum_exp_certified`] of 16 values or more, of which the first 16 are not NaN.
///
/// The frame of the blocks comes after the test of the others.
#[inline(never)]
fn log_sum_exp_vectors(xs: &[f64]) -> f64 {
    match first_max(xs) {
        None => f64::NAN,
        Some(at) if xs.len() <= 32 => log_sum_exp_blocks::<32>(xs, at),
        Some(at) if xs.len() <= 64 => log_sum_exp_blocks::<64>(xs, at),
        Some(at) => log_sum_exp_blocks::<256>(xs, at),
    }
}

/// [`log_sum_exp_vectors`] in blocks of 256.
///
/// A slice of at most `N` values is one block, so it can take a smaller frame. `at` is the
/// place of the maximum.
#[inline(never)]
fn log_sum_exp_blocks<const N: usize>(xs: &[f64], at: usize) -> f64 {
    let max = xs[at];
    if max.is_infinite() {
        return max;
    }
    let mut acc = Sum2::new();
    let mut shifted = [0.0; N];
    let mut terms = [0.0; N];
    for (part, xs) in xs.chunks(N).enumerate() {
        let (shifted, terms) = (&mut shifted[..xs.len()], &mut terms[..xs.len()]);
        if shift(xs, max, at.checked_sub(N * part), shifted) {
            exp_certified_slice(shifted, terms);
            acc.step(sum2(terms));
        }
    }
    max + ln1p_certified(acc.value())
}

/// A function whose loops the compiler puts into vectors, for AVX2 as well.
macro_rules! in_vectors {
    ($(#[$meta:meta])* fn $name:ident($($arg:ident: $ty:ty),+) -> $ret:ty $body:block) => {
        $(#[$meta])*
        fn $name($($arg: $ty),+) -> $ret {
            #[inline(always)]
            fn plain($($arg: $ty),+) -> $ret $body
            #[cfg(all(feature = "std", target_arch = "x86_64"))]
            {
                #[target_feature(enable = "avx2")]
                fn with_avx2($($arg: $ty),+) -> $ret {
                    plain($($arg),+)
                }
                if std::is_x86_feature_detected!("avx2") {
                    // Safety: the CPU has AVX2.
                    return unsafe { with_avx2($($arg),+) };
                }
            }
            plain($($arg),+)
        }
    };
}

/// The two scans of [`log_sum_exp_certified`] in vectors of eight.
#[cfg(all(feature = "std", target_arch = "x86_64"))]
mod scans_avx512 {
    use core::arch::x86_64::*;

    #[inline]
    #[target_feature(enable = "avx512f")]
    fn load(xs: &[f64; 8]) -> __m512d {
        // Safety: the array has eight values.
        unsafe { _mm512_loadu_pd(xs.as_ptr()) }
    }

    /// The values of a slice shorter than eight, and `rest` in the other lanes.
    #[inline]
    #[target_feature(enable = "avx512f")]
    fn load_part(xs: &[f64], rest: __m512d) -> __m512d {
        let lanes = (1 << xs.len().min(7)) - 1;
        // Safety: the mask leaves out every lane past the end of `xs`.
        unsafe { _mm512_mask_loadu_pd(rest, lanes, xs.as_ptr()) }
    }

    /// See [`super::first_max`].
    #[target_feature(enable = "avx512f")]
    pub(super) fn first_max(xs: &[f64]) -> Option<usize> {
        let low = _mm512_set1_pd(f64::NEG_INFINITY);
        let (mut first, mut top) = (0, f64::NEG_INFINITY);
        for (part, xs) in xs.chunks(256).enumerate() {
            let (xs, rest) = xs.as_chunks::<8>();
            let (fours, few) = xs.as_chunks::<4>();
            let mut max = [low; 4];
            for xs in fours {
                let x = [load(&xs[0]), load(&xs[1]), load(&xs[2]), load(&xs[3])];
                let nan = _mm512_cmp_pd_mask::<_CMP_UNORD_Q>(x[0], x[1])
                    | _mm512_cmp_pd_mask::<_CMP_UNORD_Q>(x[2], x[3]);
                if nan != 0 {
                    return None;
                }
                for (max, x) in max.iter_mut().zip(x) {
                    *max = _mm512_max_pd(x, *max);
                }
            }
            let [mut a, b, c, d] = max;
            a = _mm512_max_pd(_mm512_max_pd(a, b), _mm512_max_pd(c, d));
            let mut nan = 0;
            for xs in few {
                let x = load(xs);
                nan |= _mm512_cmp_pd_mask::<_CMP_UNORD_Q>(x, x);
                a = _mm512_max_pd(x, a);
            }
            if !rest.is_empty() {
                let x = load_part(rest, low);
                nan |= _mm512_cmp_pd_mask::<_CMP_UNORD_Q>(x, x);
                a = _mm512_max_pd(x, a);
            }
            if nan != 0 {
                return None;
            }
            let max = _mm512_reduce_max_pd(a);
            if max > top {
                (first, top) = (256 * part, max);
            }
        }
        let top = _mm512_set1_pd(top);
        let (eights, rest) = xs[first..].as_chunks::<8>();
        for (i, xs) in eights.iter().enumerate() {
            let found = _mm512_cmp_pd_mask::<_CMP_EQ_OQ>(load(xs), top);
            if found != 0 {
                return Some(first + 8 * i + found.trailing_zeros() as usize);
            }
        }
        let x = load_part(rest, _mm512_set1_pd(f64::NAN));
        let found = _mm512_cmp_pd_mask::<_CMP_EQ_OQ>(x, top);
        (found != 0).then(|| first + 8 * eights.len() + found.trailing_zeros() as usize)
    }

    /// See [`super::shift`].
    #[target_feature(enable = "avx512f")]
    pub(super) fn shift(xs: &[f64], max: f64, at: Option<usize>, out: &mut [f64]) -> bool {
        let (max, least) = (_mm512_set1_pd(max), _mm512_set1_pd(-746.0));
        let sink = _mm512_set1_pd(-1000.0);
        let mut left = 0;
        let (xs, xs_rest) = xs.as_chunks::<8>();
        let (outs, out_rest) = out.as_chunks_mut::<8>();
        for (xs, out) in xs.iter().zip(outs) {
            let d = _mm512_sub_pd(load(xs), max);
            let keep = _mm512_cmp_pd_mask::<_CMP_GT_OQ>(d, least);
            // Safety: the array has eight values.
            unsafe { _mm512_storeu_pd(out.as_mut_ptr(), _mm512_mask_blend_pd(keep, sink, d)) };
            left += keep.count_ones();
        }
        let d = _mm512_sub_pd(load_part(xs_rest, _mm512_set1_pd(f64::NEG_INFINITY)), max);
        let keep = _mm512_cmp_pd_mask::<_CMP_GT_OQ>(d, least);
        let lanes = (1 << out_rest.len().min(7)) - 1;
        // Safety: the mask leaves out every lane past the end of `out`.
        unsafe {
            let d = _mm512_mask_blend_pd(keep, sink, d);
            _mm512_mask_storeu_pd(out_rest.as_mut_ptr(), lanes, d);
        }
        left += keep.count_ones();
        if let Some(out) = at.and_then(|at| out.get_mut(at)) {
            // The distance of the maximum is zero, so it was counted.
            *out = -1000.0;
            left -= 1;
        }
        left != 0
    }
}

/// The place of the first of the largest values. `None` with a NaN after the first 16 values,
/// which the caller has tested.
#[inline]
fn first_max(xs: &[f64]) -> Option<usize> {
    #[cfg(all(feature = "std", target_arch = "x86_64"))]
    if std::is_x86_feature_detected!("avx512f") {
        // Safety: the CPU has AVX-512F.
        return unsafe { scans_avx512::first_max(xs) };
    }
    if xs.len() >= 64 {
        return first_max_long(xs);
    }
    let (tested, rest) = xs.split_at(16);
    let (mut at, mut max) = (0, xs[0]);
    for (i, &x) in tested.iter().enumerate() {
        if x > max {
            (at, max) = (i, x);
        }
    }
    for (i, &x) in (16..).zip(rest) {
        if x.is_nan() {
            return None;
        }
        if x > max {
            (at, max) = (i, x);
        }
    }
    Some(at)
}

in_vectors! {
    /// [`first_max`] of a slice that repays the setup.
    fn first_max_long(xs: &[f64]) -> Option<usize> {
        let (mut first, mut top) = (0, f64::NEG_INFINITY);
        for (part, xs) in xs.chunks(256).enumerate() {
            let nans = |xs: &[f64]| xs.iter().fold(0, |any, x| any | u64::from(x.is_nan()));
            if xs.chunks(32).any(|xs| nans(xs) != 0) {
                return None;
            }
            let mut max = [f64::NEG_INFINITY; 16];
            let mut step = |xs: &[f64]| {
                for (max, &x) in max.iter_mut().zip(xs) {
                    *max = if x > *max { x } else { *max };
                }
            };
            let (lanes, rest) = xs.as_chunks::<16>();
            lanes.iter().for_each(|xs| step(xs));
            step(rest);
            let max = max.into_iter().fold(top, f64::max);
            if max > top {
                (first, top) = (256 * part, max);
            }
        }
        let at = xs[first..].iter().position(|&x| x == top)?;
        Some(first + at)
    }
}

/// `out = xs - max`, with -1000 for a term that underflows and for the entry `at`, if it is
/// one of these. Returns whether another term is left.
#[inline]
fn shift(xs: &[f64], max: f64, at: Option<usize>, out: &mut [f64]) -> bool {
    #[cfg(all(feature = "std", target_arch = "x86_64"))]
    if std::is_x86_feature_detected!("avx512f") {
        // Safety: the CPU has AVX-512F.
        return unsafe { scans_avx512::shift(xs, max, at, out) };
    }
    shift_loop(xs, max, at, out)
}

in_vectors! {
    /// [`shift`] one value at a time.
    fn shift_loop(xs: &[f64], max: f64, at: Option<usize>, out: &mut [f64]) -> bool {
        for (out, x) in out.iter_mut().zip(xs) {
            let d = x - max;
            *out = if d <= -746.0 { -1000.0 } else { d };
        }
        if let Some(out) = at.and_then(|at| out.get_mut(at)) {
            *out = -1000.0;
        }
        out.iter().fold(0, |any, &d| any | u64::from(d > -746.0)) != 0
    }
}

/// One [`log_sum_exp_certified`] per row of a C-contiguous `rows × width` matrix.
///
/// An empty width writes negative infinity.
pub fn log_sum_exp_rows(data: &[f64], width: usize, out: &mut [f64]) {
    if width == 0 {
        out.fill(f64::NEG_INFINITY);
        return;
    }
    assert_eq!(
        data.len(),
        out.len() * width,
        "log_sum_exp_rows: length mismatch"
    );
    for (slot, row) in out.iter_mut().zip(data.chunks_exact(width)) {
        *slot = log_sum_exp_certified(row);
    }
}

/// Log-softmax along the last axis, one row at a time inside this kernel.
///
/// `data` and `out` have the same length. `width` is the reduced axis.
pub fn log_softmax_rows(data: &[f64], width: usize, out: &mut [f64]) {
    assert_eq!(data.len(), out.len(), "log_softmax_rows: length mismatch");
    if width == 0 {
        return;
    }
    assert_eq!(
        data.len() % width,
        0,
        "log_softmax_rows: width does not divide the buffer"
    );
    for (out, row) in out.chunks_exact_mut(width).zip(data.chunks_exact(width)) {
        let total = log_sum_exp_certified(row);
        for (out, x) in out.iter_mut().zip(row) {
            *out = x - total;
        }
    }
}

// ============================================================================
// 6. Slices
// ============================================================================

/// `out[i] = erfcx_certified(xs[i])`, with the same bits.
///
/// Runs on AVX-512F or AVX2 with FMA where the CPU has them. A vector with an element
/// outside `(0, 1e15]` is evaluated element by element.
///
/// # Panics
/// If the slices differ in length.
#[inline]
pub fn erfcx_certified_slice(xs: &[f64], out: &mut [f64]) {
    map_slice::<Erfcx, 1>(xs, [out]);
}

/// `out[i] = erfcx_deriv_certified(xs[i])`, with the same bits.
///
/// Runs on AVX-512F or AVX2 with FMA where the CPU has them. A vector with an element
/// outside `[0, 1e15]` is evaluated element by element.
///
/// # Panics
/// If the slices differ in length.
#[inline]
pub fn erfcx_deriv_certified_slice(xs: &[f64], out: &mut [f64]) {
    map_slice::<ErfcxDeriv, 1>(xs, [out]);
}

/// `out[i] = erfcx_deriv(xs[i], ys[i])`, with the same bits.
///
/// # Panics
/// If the slices differ in length.
pub fn erfcx_deriv_slice(xs: &[f64], ys: &[f64], out: &mut [f64]) {
    assert!(
        xs.len() == out.len() && ys.len() == out.len(),
        "slice lengths differ"
    );
    for ((o, &x), &y) in out.iter_mut().zip(xs).zip(ys) {
        *o = erfcx_deriv(x, y);
    }
}

/// `out[i] = phi1_certified(xs[i])`, with the same bits.
///
/// Runs on AVX-512F or AVX2 with FMA where the CPU has them. A vector with an element
/// outside `[-0.5, 0.5]` is evaluated element by element.
///
/// # Panics
/// If the slices differ in length.
#[inline]
pub fn phi1_certified_slice(xs: &[f64], out: &mut [f64]) {
    map_slice::<Phi1, 1>(xs, [out]);
}

/// `out[i] = phi2_certified(xs[i])`, with the same bits.
///
/// Runs on AVX-512F or AVX2 with FMA where the CPU has them. A vector with an element
/// outside `[-0.5, 0.5]` is evaluated element by element.
///
/// # Panics
/// If the slices differ in length.
#[inline]
pub fn phi2_certified_slice(xs: &[f64], out: &mut [f64]) {
    map_slice::<Phi2, 1>(xs, [out]);
}

/// `out[i] = sinpi_certified(xs[i])`, with the same bits.
///
/// Runs on AVX-512F or AVX2 with FMA where the CPU has them. A vector with an element
/// above `2^49`, or a nonzero one below `2^-900`, is evaluated element by element.
///
/// # Panics
/// If the slices differ in length.
#[inline]
pub fn sinpi_certified_slice(xs: &[f64], out: &mut [f64]) {
    map_slice::<SinPi, 1>(xs, [out]);
}

/// `out[i] = cospi_certified(xs[i])`, with the same bits.
///
/// Runs on AVX-512F or AVX2 with FMA where the CPU has them. A vector with an element
/// above `2^49` is evaluated element by element.
///
/// # Panics
/// If the slices differ in length.
#[inline]
pub fn cospi_certified_slice(xs: &[f64], out: &mut [f64]) {
    map_slice::<CosPi, 1>(xs, [out]);
}

/// `(s_out[i], c_out[i]) = sincospi_certified(xs[i])`, with the same bits and one
/// argument reduction per element. Vectorized like [`sinpi_certified_slice`].
///
/// # Panics
/// If the slices differ in length.
#[inline]
pub fn sincospi_certified_slice(xs: &[f64], s_out: &mut [f64], c_out: &mut [f64]) {
    map_slice::<SinCosPi, 2>(xs, [s_out, c_out]);
}

/// 12-point Gauss-Legendre positive nodes and weights on `[-1, 1]`, verified to 120 bits.
const GL12_NODES: [f64; 6] = [
    0.981_560_634_246_719_3,
    0.904_117_256_370_474_9,
    0.769_902_674_194_304_7,
    0.587_317_954_286_617_5,
    0.367_831_498_998_180_2,
    0.125_233_408_511_468_9,
];

const GL12_WEIGHTS: [f64; 6] = [
    0.047_175_336_386_511_83,
    0.106_939_325_995_318_43,
    0.160_078_328_543_346_23,
    0.203_167_426_723_065_92,
    0.233_492_536_538_354_8,
    0.249_147_045_813_402_78,
];

/// Double-double split of `2 / sqrt(pi)`.
const FRAC_2_SQRT_PI_HI: f64 = core::f64::consts::FRAC_2_SQRT_PI;
const FRAC_2_SQRT_PI_LO: f64 = 1.474_514_954_580_286e-17;

/// Evaluates `(2 / sqrt(pi)) * half_width * sum_k w_k * [exp(-(m + h x_k)^2) + exp(-(m - h x_k)^2)]`
/// with exact midpoint exponent reduction so subnormal tails (`m <= 27.2`) do not underflow early.
///
/// Requires `m >= 0`, `half_width >= 0`, and `2 * m * half_width + half_width^2 <= 2.5`.
fn erf_gl12_integral(m_hi: f64, m_lo: f64, h_hi: f64, h_lo: f64) -> f64 {
    let (m2_hi, m2_lo) = two_prod_fma(m_hi, m_hi);
    let (ms_hi, ms_lo) = two_sum(m2_hi, m2_lo + 2.0 * m_hi * m_lo);
    if ms_hi > 750.0 {
        return 0.0;
    }
    let k_pow = (ms_hi / crate::elem::LN2_HI) as i32;
    let kf = k_pow as f64;
    let (kl_hi, kl_lo) = two_prod_fma(kf, crate::elem::LN2_HI);
    let rem = (ms_hi - kl_hi) + (ms_lo - kl_lo - kf * crate::elem::LN2_LO);

    let mut q_sum = Sum2::new();
    for (&xk, &wk) in GL12_NODES.iter().zip(&GL12_WEIGHTS) {
        let u = h_hi * xk;
        let two_m_u = 2.0 * m_hi * u;
        let u2 = u * u;
        let e_plus = exp_certified(-(two_m_u + u2 + rem));
        let e_minus = exp_certified((two_m_u - u2) - rem);
        q_sum.add(wk * (e_plus + e_minus));
    }
    let q = q_sum.value();
    let (c_hi, c_lo) = dd_mul((FRAC_2_SQRT_PI_HI, FRAC_2_SQRT_PI_LO), (h_hi, h_lo));
    let (p_hi, p_lo) = dd_mul((c_hi, c_lo), (q, 0.0));
    crate::siam::ldexp_f64(p_hi + p_lo, -k_pow)
}

/// Cancellation-free certified difference `erf(a) - erf(b)`.
///
/// Avoids catastrophic cancellation both in the same-sign tail regime (`|a|, |b| >= 6`, where
/// naive `erf(a)` and `erf(b)` both round to `+-1`) and for near-coincident arguments (`a ~ b`),
/// using strictly positive 12-point Gauss-Legendre quadrature with exact midpoint exponent
/// splitting when `|a^2 - b^2| <= 2` and certified `erfc` / `erf` differences otherwise.
#[must_use]
pub fn erf_diff_certified(a: f64, b: f64) -> f64 {
    if a.is_nan() {
        return quiet_nan(a);
    }
    if b.is_nan() {
        return quiet_nan(b);
    }
    if a == b {
        return 0.0;
    }
    if a.is_infinite() {
        if a > 0.0 {
            if b == f64::NEG_INFINITY {
                return 2.0;
            }
            return if b >= 0.0 {
                erfc_certified(b)
            } else {
                (1.0 + erf_certified(-b)).min(2.0)
            };
        }
        if b == f64::INFINITY {
            return -2.0;
        }
        return -erf_diff_certified(f64::INFINITY, -b);
    }
    if b.is_infinite() {
        return -erf_diff_certified(b, a);
    }
    if a > 0.0 && b < 0.0 {
        return (erf_certified(a) + erf_certified(-b)).min(2.0);
    }
    if a < 0.0 && b > 0.0 {
        return -(erf_certified(-a) + erf_certified(b)).min(2.0);
    }
    if b == 0.0 {
        return erf_certified(a);
    }
    if a == 0.0 {
        return -erf_certified(b);
    }

    // Both `a` and `b` are finite, nonzero, and have the same sign.
    // Reduce to `0 < lo < hi` with odd symmetry `erf(-x) = -erf(x)`.
    let (lo, hi, sign) = if a > 0.0 {
        if a > b { (b, a, 1.0) } else { (a, b, -1.0) }
    } else {
        let aa = -a;
        let bb = -b;
        if aa > bb {
            (bb, aa, -1.0)
        } else {
            (aa, bb, 1.0)
        }
    };

    if lo > 27.3 {
        return 0.0;
    }

    let (d_hi, d_lo) = two_sum(hi, -lo);
    let (s_hi, s_lo) = two_sum(hi, lo);
    let delta_sq = d_hi * s_hi;
    let mag = if delta_sq <= 2.0 {
        erf_gl12_integral(0.5 * s_hi, 0.5 * s_lo, 0.5 * d_hi, 0.5 * d_lo)
    } else if lo >= 0.5 {
        erfc_certified(lo) - erfc_certified(hi)
    } else {
        erf_certified(hi) - erf_certified(lo)
    };
    sign * mag
}

/// Certified Ewald range-separated Coulomb splitting kernel `[erf(alpha * r) - erf(beta * r)] / r`.
///
/// Smoothly removes both the `r -> 0` removable `0 / 0` singularity (exact limit
/// `(2 / sqrt(pi)) * (alpha - beta)`) and tail/near-coincident cancellation (`alpha ~ beta` or
/// large `alpha * r, beta * r`), preserving even symmetry in `r`.
#[must_use]
pub fn ewald_split_lambda_certified(alpha: f64, beta: f64, r: f64) -> f64 {
    if !alpha.is_finite() || !beta.is_finite() || r.is_nan() {
        return f64::NAN;
    }
    if alpha == beta {
        return 0.0;
    }
    let ar = abs_f64(r);
    if ar.is_infinite() {
        return 0.0;
    }
    let (d_hi, d_lo) = two_sum(alpha, -beta);
    if ar == 0.0 {
        let (p_hi, p_lo) = dd_mul((FRAC_2_SQRT_PI_HI, FRAC_2_SQRT_PI_LO), (d_hi, d_lo));
        return p_hi + p_lo;
    }

    let (s_hi, s_lo) = two_sum(alpha, beta);
    let sign_ab = if d_hi >= 0.0 { 1.0 } else { -1.0 };
    let abs_d_hi = abs_f64(d_hi);
    let abs_d_lo = sign_ab * d_lo;
    let abs_s_hi = abs_f64(s_hi);
    let abs_s_lo = if s_hi >= 0.0 { s_lo } else { -s_lo };

    // Use the denominator-free positive integral whenever `r * (alpha - beta)` and `r * (alpha + beta)`
    // satisfy `|r^2 * (alpha^2 - beta^2)| <= 2.0` and `alpha`, `beta` have the same sign (or `r` is
    // small enough that the full integrand stays within `<= 2.0` of the midpoint).
    let ar_d = ar * abs_d_hi;
    let ar_s = ar * abs_s_hi;
    let same_sign_or_zero = (alpha >= 0.0 && beta >= 0.0) || (alpha <= 0.0 && beta <= 0.0);
    let use_integral = if same_sign_or_zero {
        ar_d.is_finite() && ar_s.is_finite() && (ar_d * ar_s) <= 2.0
    } else {
        let max_ab = abs_f64(alpha).max(abs_f64(beta));
        let bound = ar * max_ab;
        bound.is_finite() && bound <= 1.25
    };

    if use_integral {
        // `(2 / sqrt(pi)) * (alpha - beta) * 0.5 * int_{-1}^1 exp(-r^2 * (m + h * xi)^2) dxi`
        // where `m = 0.5 * (alpha + beta)`, `h = 0.5 * (alpha - beta)`.
        let (rm_hi, rm_lo) = two_prod_fma(ar, 0.5 * abs_s_hi);
        let rm_err = rm_lo + ar * (0.5 * abs_s_lo);
        let rh = fma_f64(ar, 0.5 * abs_d_hi, ar * (0.5 * abs_d_lo));
        let (m2_hi, m2_lo) = two_prod_fma(rm_hi, rm_hi);
        let (ms_hi, ms_lo) = two_sum(m2_hi, m2_lo + 2.0 * rm_hi * rm_err);
        if ms_hi > 750.0 {
            return 0.0;
        }
        let k_pow = (ms_hi / crate::elem::LN2_HI) as i32;
        let kf = k_pow as f64;
        let (kl_hi, kl_lo) = two_prod_fma(kf, crate::elem::LN2_HI);
        let rem = (ms_hi - kl_hi) + (ms_lo - kl_lo - kf * crate::elem::LN2_LO);

        let mut q_sum = Sum2::new();
        for (&xk, &wk) in GL12_NODES.iter().zip(&GL12_WEIGHTS) {
            let u = rh * xk;
            let two_m_u = 2.0 * rm_hi * u;
            let u2 = u * u;
            let e_plus = exp_certified(-(two_m_u + u2 + rem));
            let e_minus = exp_certified((two_m_u - u2) - rem);
            q_sum.add(wk * (e_plus + e_minus));
        }
        let half_q = 0.5 * q_sum.value();
        let (c_hi, c_lo) = dd_mul((FRAC_2_SQRT_PI_HI, FRAC_2_SQRT_PI_LO), (d_hi, d_lo));
        let (p_hi, p_lo) = dd_mul((c_hi, c_lo), (half_q, 0.0));
        return crate::siam::ldexp_f64(p_hi + p_lo, -k_pow);
    }

    let ar_a = alpha * ar;
    let ar_b = beta * ar;
    erf_diff_certified(ar_a, ar_b) / ar
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lanes::check_limits;

    /// One value at a time, with the terms in the blocks of [`log_sum_exp_certified`].
    fn log_sum_exp_scan(xs: &[f64]) -> f64 {
        let (mut at, mut max) = (0, f64::NEG_INFINITY);
        for (i, &x) in xs.iter().enumerate() {
            if x.is_nan() {
                return f64::NAN;
            }
            if x > max {
                (at, max) = (i, x);
            }
        }
        if max.is_infinite() {
            return max;
        }
        let mut acc = Sum2::new();
        let term = |(i, x): (usize, &f64)| match x - max {
            d if i != at && d > -746.0 => exp_certified(d),
            _ => 0.0,
        };
        let terms: alloc::vec::Vec<f64> = xs.iter().enumerate().map(term).collect();
        for block in terms.chunks(if xs.len() < 16 { 1 } else { 256 }) {
            if block.iter().any(|&term| term != 0.0) {
                acc.step(sum2(block));
            }
        }
        max + ln1p_certified(acc.value())
    }

    #[test]
    fn log_sum_exp_matches_a_scalar_scan() {
        let odd = [
            0.0,
            -0.0,
            7.0,
            7.0,
            -739.5,
            -800.0,
            f64::NAN,
            f64::INFINITY,
            f64::NEG_INFINITY,
        ];
        for n in (0..70).chain([255, 256, 257, 272, 1000]) {
            let xs: alloc::vec::Vec<f64> = (0..n).map(|i| ((i * 17) % 101) as f64 * 0.05).collect();
            for (seed, odd) in (0..).zip(odd) {
                for zero in [false, true] {
                    let mut xs = if zero {
                        alloc::vec![-0.0; n]
                    } else {
                        xs.clone()
                    };
                    for place in [n / 2, (seed * 31) % n.max(1), n.saturating_sub(1)] {
                        if let Some(x) = xs.get_mut(place) {
                            *x = odd;
                        }
                        let (got, want) = (log_sum_exp_certified(&xs), log_sum_exp_scan(&xs));
                        assert_eq!(got.to_bits(), want.to_bits(), "{n} {odd} {place} {zero}");
                    }
                }
            }
        }
    }

    #[test]
    fn lanes_cover_their_intervals() {
        check_limits::<Erfcx, 1>(&[1.0e15], |x| x > 0.0 && x <= 1.0e15);
        check_limits::<ErfcxDeriv, 1>(&[1.0e15], |x| x.is_sign_positive() && x <= 1.0e15);
        check_limits::<Phi1, 1>(&[0.5], |x| x.abs() <= 0.5);
        check_limits::<Phi2, 1>(&[0.5], |x| x.abs() <= 0.5);
        check_limits::<CosPi, 1>(&[TRIG_MAX], |x| x.abs() <= TRIG_MAX);
        let sine = |x: f64| x == 0.0 || (TINY..=TRIG_MAX).contains(&x.abs());
        check_limits::<SinPi, 1>(&[TINY, TRIG_MAX], sine);
        check_limits::<SinCosPi, 2>(&[TINY, TRIG_MAX], sine);
        check_limits::<Erf, 1>(&[TINY, 0.5, 6.0], |x| {
            !x.is_nan() && (x == 0.0 || x.abs() >= TINY)
        });
        check_limits::<Erfc, 1>(&[0.5, ERFC_TINY, 6.5, ERFC_VECTOR_MAX], |x| {
            x.abs() <= ERFC_VECTOR_MAX
        });
    }

    #[test]
    fn erf_and_erfc_slices_match_scalar_on_a_fine_grid() {
        let n = 4096;
        let mut xs: alloc::vec::Vec<f64> = (0..n)
            .map(|i| -4.0 + 20.0 * (i as f64) / (n as f64))
            .collect();
        xs.extend_from_slice(&[
            0.0,
            -0.0,
            TINY,
            -TINY,
            0.5,
            -0.5,
            6.0,
            -6.0,
            6.5,
            -6.5,
            16.0,
            -16.0,
            26.0,
            -26.0,
            27.3,
            30.0,
            f64::NAN,
            f64::INFINITY,
            f64::NEG_INFINITY,
        ]);
        let mut erf_out = alloc::vec![0.0; xs.len()];
        let mut erfc_out = alloc::vec![0.0; xs.len()];
        erf_certified_slice(&xs, &mut erf_out);
        erfc_certified_slice(&xs, &mut erfc_out);
        for (i, x) in xs.iter().enumerate() {
            assert_eq!(
                erf_out[i].to_bits(),
                erf_certified(*x).to_bits(),
                "erf {x:e}"
            );
            assert_eq!(
                erfc_out[i].to_bits(),
                erfc_certified(*x).to_bits(),
                "erfc {x:e}"
            );
        }
        erf_certified_slice_parallel(&xs, &mut erf_out);
        erfc_certified_slice_parallel(&xs, &mut erfc_out);
        for (i, x) in xs.iter().enumerate() {
            assert_eq!(erf_out[i].to_bits(), erf_certified(*x).to_bits(), "par erf");
            assert_eq!(
                erfc_out[i].to_bits(),
                erfc_certified(*x).to_bits(),
                "par erfc"
            );
        }
    }

    #[test]
    fn erfcx_matches_known_values_to_sub_ulp() {
        assert_eq!(erfcx_certified(0.0), 1.0);
        // erfcx(1) = e * erfc(1) = 0.42758357615580700441
        let e1 = erfcx_certified(1.0);
        assert!((e1 - 0.427_583_576_155_807).abs() < 2.0e-16, "e1={e1}");
        // erfcx(10) = 0.056140992743822585858
        let e10 = erfcx_certified(10.0);
        assert!(
            (e10 - 0.056_140_992_743_822_59).abs() < 2.0e-17,
            "e10={e10}"
        );
        // Large asymptotic: erfcx(1e20) = 1/(sqrt(pi)*1e20)
        let big = erfcx_certified(1.0e20);
        assert!((big - INV_SQRT_PI_HI * 1.0e-20).abs() <= 1.0e-35);
    }

    #[test]
    fn erfcx_deriv_matches_known_values() {
        // Values to 17 digits. Below 10 the tolerance follows the cancellation, 2 x^2 + 1
        // rounding errors of erfcx(x).
        let below = [
            (-2.0, -436.891_996_727_007_4),
            (0.0, -core::f64::consts::FRAC_2_SQRT_PI),
            (1.0, -0.273_212_014_783_898_56),
            (3.0, -0.054_372_260_007_172_87),
            (9.75, -0.005_843_661_481_610_977),
        ];
        for (x, want) in below {
            let got = erfcx_deriv(x, erfcx_certified(x));
            let tol = (2.0 * x * x + 1.0) * 1.2e-16 * f64::abs(want);
            assert!((got - want).abs() <= tol, "x = {x}: {got} vs {want}");
        }
        let above = [
            (10.0, -0.005_559_312_219_060_857),
            (12.5, -0.003_576_692_069_814_553),
            (1.0e3, -5.641_887_372_654_967e-7),
            (9999.0, -5.643_024_299_261_808e-9),
            (1.0e6, -5.641_895_835_469_1e-13),
        ];
        for (x, want) in above {
            let got = erfcx_deriv(x, f64::NAN);
            assert!(
                got.to_bits().abs_diff(f64::to_bits(want)) <= 1,
                "x = {x}: {got} vs {want}"
            );
        }
    }

    #[test]
    fn erfcx_deriv_at_the_ends_of_the_range() {
        // erfcx overflows below -26.6, and its derivative with it.
        assert_eq!(erfcx_deriv(-30.0, f64::INFINITY), f64::NEG_INFINITY);
        assert_eq!(
            erfcx_deriv(f64::NEG_INFINITY, f64::INFINITY),
            f64::NEG_INFINITY
        );
        assert!(erfcx_deriv(f64::NAN, 1.0).is_nan());
        // 2 x overflows here, 2 y does not.
        assert_eq!(erfcx_deriv(-1.0e308, 0.0), -2.0 * INV_SQRT_PI_HI);

        // The last results are subnormal, then the value rounds to zero.
        let exact = INV_SQRT_PI_HI * 1.0e-160 * 1.0e-160;
        assert_eq!(erfcx_deriv(1.0e160, 0.0), -exact);
        assert!(erfcx_deriv(4.7e161, 0.0) < 0.0);
        for x in [4.8e161, 1.0e162, 1.0e163, f64::MAX, f64::INFINITY] {
            assert_eq!(erfcx_deriv(x, 0.0).to_bits(), (-0.0_f64).to_bits());
        }
    }

    #[test]
    fn erfcx_deriv_certified_matches_the_other_kernels() {
        // From y = erfcx(x) the derivative gets the error of y times 2 x^2 + 1. Each of the
        // two results adds the error of its last rounding.
        for i in -2650..1000 {
            let x = f64::from(i) * 0.01;
            let (got, other) = (erfcx_deriv_certified(x), erfcx_deriv(x, erfcx_certified(x)));
            let tol = (2.0 * x * x + 4.0) * 1.2e-16 * f64::abs(got);
            assert!((got - other).abs() <= tol, "x = {x}: {got} vs {other}");
        }
        for i in 0..2000 {
            let x = 10.0 * crate::elem::exp_certified(f64::from(i) * 0.17);
            let (got, other) = (erfcx_deriv_certified(x), erfcx_deriv(x, f64::NAN));
            assert!(
                got.to_bits().abs_diff(other.to_bits()) <= 1,
                "x = {x}: {got} vs {other}"
            );
        }
    }

    #[test]
    fn erfcx_deriv_certified_at_the_ends_of_the_range() {
        let at_zero = -core::f64::consts::FRAC_2_SQRT_PI;
        for x in [0.0, -0.0, 5.0e-324, -5.0e-324, 1.0e-17, -1.0e-17] {
            assert_eq!(erfcx_deriv_certified(x), at_zero, "x = {x:e}");
        }
        assert!(erfcx_deriv_certified(f64::NAN).is_nan());
        // The last finite value, and the first one that rounds to infinity.
        assert!(erfcx_deriv_certified(-26.554_043_693_782_734).is_finite());
        for x in [
            -26.554_043_693_782_738,
            -26.6,
            -26.7,
            -1.0e300,
            f64::NEG_INFINITY,
        ] {
            assert_eq!(erfcx_deriv_certified(x), f64::NEG_INFINITY, "x = {x}");
        }
        // The last results are subnormal, then the value rounds to zero.
        let exact = INV_SQRT_PI_HI * 1.0e-160 * 1.0e-160;
        assert_eq!(erfcx_deriv_certified(1.0e160), -exact);
        assert_eq!(erfcx_deriv_certified(4.77e161), -5.0e-324);
        for x in [4.78e161, 1.0e162, 1.0e163, f64::MAX, f64::INFINITY] {
            let got = erfcx_deriv_certified(x);
            assert_eq!(got.to_bits(), (-0.0_f64).to_bits(), "x = {x:e}");
        }
    }

    /// The derivative rises on the whole line, and neighbours keep that order across the
    /// limits between the formulas.
    #[test]
    fn erfcx_deriv_certified_rises_across_its_branches() {
        for limit in [-6.5, 0.0, 3.0, 1.0e15] {
            let mut x = limit;
            for _ in 0..200 {
                x = f64::next_down(x);
            }
            for _ in 0..400 {
                let next = f64::next_up(x);
                assert!(
                    erfcx_deriv_certified(x) <= erfcx_deriv_certified(next),
                    "x = {x:e}"
                );
                x = next;
            }
        }
    }

    #[test]
    fn erfcx_deriv_slice_returns_the_scalar_bits() {
        let xs: alloc::vec::Vec<f64> = (0..70).map(|i| f64::from(i) * 0.37 - 9.0).collect();
        let mut ys = alloc::vec![0.0; xs.len()];
        erfcx_certified_slice(&xs, &mut ys);
        let mut out = alloc::vec![0.0; xs.len()];
        erfcx_deriv_slice(&xs, &ys, &mut out);
        for ((&x, &y), &d) in xs.iter().zip(&ys).zip(&out) {
            assert_eq!(d.to_bits(), erfcx_deriv(x, y).to_bits(), "x = {x}");
        }
    }

    #[test]
    fn erfc_and_erf_subnormal_and_symmetry() {
        assert_eq!(erfc_certified(0.0), 1.0);
        assert_eq!(erf_certified(0.0), 0.0);
        // erfc(1) = 0.15729920705028513066
        let c1 = erfc_certified(1.0);
        assert!((c1 - 0.157_299_207_050_285_13).abs() < 2.0e-16, "c1={c1}");
        // Deep tail where naive exp(-x^2) loses >150 ULPs: erfc(26) = 5.6631924088561428465e-296
        let c26 = erfc_certified(26.0);
        assert!(
            (c26 - 5.663_192_408_856_143e-296).abs() < 1.0e-310,
            "c26={c26:e}"
        );
        // Subnormal tail: erfc(27.0) = 5.23705e-319 > 0
        let c27 = erfc_certified(27.0);
        assert!(
            c27 > 0.0 && (c27 - 5.237_05e-319).abs() < 1.0e-322,
            "c27={c27:e}"
        );
        assert_eq!(erf_certified(-0.25), -erf_certified(0.25));
        assert!((erfc_certified(-0.3) + erfc_certified(0.3) - 2.0).abs() < 1.0e-15);
    }

    #[test]
    fn lambert_w0_and_wm1_identities() {
        assert_eq!(lambert_w0_certified(0.0), 0.0);
        // Omega constant: W_0(1) = 0.567143290409783873
        let omega = lambert_w0_certified(1.0);
        assert!((omega - 0.567_143_290_409_783_8).abs() <= 2.0e-16);
        // W_0(e) = 1.0
        assert!((lambert_w0_certified(core::f64::consts::E) - 1.0).abs() <= 2.0e-16);
        // Exact 50-digit check at z = 1e12
        assert!((lambert_w0_certified(1.0e12) - 24.435_004_404_934_91).abs() <= 1.0e-14);
        // Branch point: W_0(-1/e) == W_{-1}(-1/e) == -1
        let z_bp = -INV_E_HI + 1.0e-14;
        let w0 = lambert_w0_certified(z_bp);
        let wm1 = lambert_wm1_certified(z_bp);
        assert!(w0 > -1.0 && w0 < -0.999_999);
        assert!(wm1 < -1.0 && wm1 > -1.000_001);
        // Round-trip w * exp(w) == z on both branches (scaled by condition number |w + 1|)
        for &z in &[-0.36, -0.2, -0.01, 0.5, 10.0, 1.0e12] {
            let w = lambert_w0_certified(z);
            let resid = (w * exp_certified(w) - z).abs();
            let cond = (w + 1.0).abs().max(1.0);
            assert!(
                resid <= 4.0 * cond * f64::EPSILON * z.abs().max(1.0),
                "w0({z})={w}"
            );
        }
        for &z in &[-0.36, -0.2, -0.01, -1.0e-10] {
            let w = lambert_wm1_certified(z);
            let resid = (w * exp_certified(w) - z).abs();
            let cond = (w + 1.0).abs().max(1.0);
            assert!(
                resid <= 4.0 * cond * f64::EPSILON * z.abs().max(1.0e-15),
                "wm1({z})={w}"
            );
        }
    }

    #[test]
    fn phi1_and_phi2_no_cancellation() {
        assert_eq!(phi1_certified(0.0), 1.0);
        assert_eq!(phi2_certified(0.0), 0.5);
        // At x = 1e-12, naive (exp(x) - 1 - x)/x^2 returns 0.0 (total cancellation)!
        let p1 = phi1_certified(1.0e-12);
        let p2 = phi2_certified(1.0e-12);
        assert!((p1 - (1.0 + 0.5e-12)).abs() <= 1.0e-15, "p1={p1}");
        assert!((p2 - (0.5 + 1.0e-12 / 6.0)).abs() <= 1.0e-15, "p2={p2}");
        // At x = 1.0: phi1(1) = e - 1, phi2(1) = e - 2
        assert!((phi1_certified(1.0) - (core::f64::consts::E - 1.0)).abs() < 2.0e-15);
        assert!((phi2_certified(1.0) - (core::f64::consts::E - 2.0)).abs() < 2.0e-15);
    }

    #[test]
    fn sinpi_cospi_exact_nodes() {
        for n in -10..=10 {
            let nf = n as f64;
            assert_eq!(sinpi_certified(nf), 0.0);
            assert_eq!(cospi_certified(nf), if n % 2 == 0 { 1.0 } else { -1.0 });
            assert_eq!(cospi_certified(nf + 0.5), 0.0);
            assert_eq!(
                sinpi_certified(nf + 0.5),
                if n % 2 == 0 { 1.0 } else { -1.0 }
            );
        }
        assert_eq!(sinpi_certified(1.0e16), 0.0);
        assert_eq!(cospi_certified(1.0e16), 1.0);
        let s = sinpi_certified(0.25);
        let c = cospi_certified(0.25);
        assert!((s - core::f64::consts::FRAC_1_SQRT_2).abs() < 2.0e-16);
        assert!((c - core::f64::consts::FRAC_1_SQRT_2).abs() < 2.0e-16);
    }

    #[test]
    fn log_sum_exp_precision_and_overflow_safety() {
        let big = [1000.0, 1000.0];
        assert!((log_sum_exp_certified(&big) - (1000.0 + core::f64::consts::LN_2)).abs() < 2.0e-13);
        let tiny_tail = [0.0, -35.0];
        let got = log_sum_exp_certified(&tiny_tail);
        let expected = exp_certified(-35.0);
        assert!((got - expected).abs() <= 2.0 * f64::EPSILON * expected);
        assert!(
            (log_add_exp_certified(1000.0, 1000.0) - (1000.0 + core::f64::consts::LN_2)).abs()
                < 2.0e-13
        );
    }

    #[test]
    fn simd_slice_kernels_match_scalar_exactly() {
        let mut xs_pos = alloc::vec::Vec::new();
        for i in 0..73usize {
            xs_pos.push((i as f64) * 0.37 + 0.01);
        }
        // Include boundary/special lanes in a mixed slice.
        let mut xs_mix = xs_pos.clone();
        xs_mix[3] = 0.0;
        xs_mix[19] = -1.25;
        xs_mix[37] = 1.0e20;

        let mut out = alloc::vec![0.0; xs_mix.len()];
        erfcx_certified_slice(&xs_mix, &mut out);
        for (i, (&x, &y)) in xs_mix.iter().zip(out.iter()).enumerate() {
            let ref_y = erfcx_certified(x);
            assert_eq!(
                y.to_bits(),
                ref_y.to_bits(),
                "erfcx_slice bit mismatch at i={i} x={x}: {y} vs {ref_y}"
            );
        }

        let xs_exp: alloc::vec::Vec<f64> = (0..73).map(|i| (i as f64) * 0.23 - 8.5).collect();
        let mut out_exp = alloc::vec![0.0; xs_exp.len()];
        exp_certified_slice(&xs_exp, &mut out_exp);
        for (i, (&x, &y)) in xs_exp.iter().zip(out_exp.iter()).enumerate() {
            let ref_y = exp_certified(x);
            assert_eq!(
                y.to_bits(),
                ref_y.to_bits(),
                "exp_slice bit mismatch at i={i} x={x}: {y} vs {ref_y}"
            );
        }

        let xs_phi: alloc::vec::Vec<f64> = (0..73).map(|i| ((i as f64) / 73.0) - 0.5).collect();
        let mut out_p1 = alloc::vec![0.0; xs_phi.len()];
        let mut out_p2 = alloc::vec![0.0; xs_phi.len()];
        phi1_certified_slice(&xs_phi, &mut out_p1);
        phi2_certified_slice(&xs_phi, &mut out_p2);
        for (i, &x) in xs_phi.iter().enumerate() {
            assert_eq!(
                out_p1[i].to_bits(),
                phi1_certified(x).to_bits(),
                "phi1 mismatch at {i}"
            );
            assert_eq!(
                out_p2[i].to_bits(),
                phi2_certified(x).to_bits(),
                "phi2 mismatch at {i}"
            );
        }

        let xs_trig: alloc::vec::Vec<f64> = (0..73).map(|i| (i as f64) * 0.25 - 9.0).collect();
        let mut out_s = alloc::vec![0.0; xs_trig.len()];
        let mut out_c = alloc::vec![0.0; xs_trig.len()];
        sinpi_certified_slice(&xs_trig, &mut out_s);
        cospi_certified_slice(&xs_trig, &mut out_c);
        for (i, &x) in xs_trig.iter().enumerate() {
            let rs = sinpi_certified(x);
            let rc = cospi_certified(x);
            assert_eq!(
                out_s[i].to_bits(),
                rs.to_bits(),
                "sinpi bit mismatch at i={i} x={x}: {} vs {rs}",
                out_s[i]
            );
            assert_eq!(
                out_c[i].to_bits(),
                rc.to_bits(),
                "cospi bit mismatch at i={i} x={x}: {} vs {rc}",
                out_c[i]
            );
        }

        // Verify SIMD chunked log_sum_exp_certified against scalar reference on 300 elements.
        let xs_lse: alloc::vec::Vec<f64> =
            (0..300).map(|i| ((i as f64) * 0.19).sin() * 5.0).collect();
        let got_lse = log_sum_exp_certified(&xs_lse);
        let max_v = xs_lse.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let ref_lse = max_v + xs_lse.iter().map(|&v| (v - max_v).exp()).sum::<f64>().ln();
        assert!(
            (got_lse - ref_lse).abs() < 1e-13,
            "lse={got_lse} ref={ref_lse}"
        );

        // Verify sincospi_certified and sincospi_certified_slice across lengths 0..=73
        let mut sc_s = alloc::vec![0.0; xs_trig.len()];
        let mut sc_c = alloc::vec![0.0; xs_trig.len()];
        sincospi_certified_slice(&xs_trig, &mut sc_s, &mut sc_c);
        for (i, &x) in xs_trig.iter().enumerate() {
            let (rs, rc) = sincospi_certified(x);
            assert_eq!(
                rs.to_bits(),
                sinpi_certified(x).to_bits(),
                "sincospi s mismatch at {i}"
            );
            assert_eq!(
                rc.to_bits(),
                cospi_certified(x).to_bits(),
                "sincospi c mismatch at {i}"
            );
            assert_eq!(
                sc_s[i].to_bits(),
                rs.to_bits(),
                "sincospi_slice s mismatch at i={i} x={x}: {} vs {rs}",
                sc_s[i]
            );
            assert_eq!(
                sc_c[i].to_bits(),
                rc.to_bits(),
                "sincospi_slice c mismatch at i={i} x={x}: {} vs {rc}",
                sc_c[i]
            );
        }
    }

    #[test]
    fn sinhc_pair_certified_accuracy_and_overflow_safety() {
        let (s0, e0) = sinhc_pair_certified(0.0);
        assert_eq!(s0.to_bits(), 1.0_f64.to_bits());
        assert_eq!(e0.to_bits(), (1.0_f64 / 3.0).to_bits());

        let (sn, en) = sinhc_pair_certified(f64::NAN);
        assert!(sn.is_nan() && en.is_nan());
        assert_eq!(
            sinhc_pair_certified(f64::INFINITY),
            (f64::INFINITY, f64::INFINITY)
        );
        assert_eq!(
            sinhc_pair_certified(f64::NEG_INFINITY),
            (f64::INFINITY, f64::INFINITY)
        );

        // Even symmetry
        assert_eq!(sinhc_pair_certified(-0.75), sinhc_pair_certified(0.75));
        assert_eq!(sinhc_pair_certified(-5.25), sinhc_pair_certified(5.25));

        // Small x: no catastrophic cancellation
        for &x in &[1.0e-12, 1.0e-6, 0.5, 1.0, 1.0001, 10.0, 50.0] {
            let (sv, ev) = sinhc_pair_certified(x);
            let (s_ref, e_ref) = if x < 1.0e-3 {
                let w = x * x;
                (
                    1.0 + w * (1.0 / 6.0 + w / 120.0),
                    1.0 / 3.0 + w * (1.0 / 30.0 + w / 840.0),
                )
            } else {
                let sh = x.sinh();
                let ch = x.cosh();
                (sh / x, (x * ch - sh) / (x * x * x))
            };
            assert!(
                (sv - s_ref).abs() <= 4.0 * f64::EPSILON * s_ref.abs(),
                "sinhc({x})={sv} ref={s_ref}"
            );
            assert!(
                (ev - e_ref).abs() <= 8.0 * f64::EPSILON * e_ref.abs(),
                "E({x})={ev} ref={e_ref}"
            );
        }

        // Shifted high-exponent regime (naive sinh(709.5) overflows!)
        let (s709, e709) = sinhc_pair_certified(709.0);
        assert!(s709.is_finite() && s709 > 0.0, "s709={s709}");
        assert!(e709.is_finite() && e709 > 0.0, "e709={e709}");
        let (s710, e710) = sinhc_pair_certified(710.0);
        assert!(s710.is_finite() && s710 > s709, "s710={s710}");
        assert!(e710.is_finite() && e710 > 0.0, "e710={e710}");

        // E(x) stays finite up to ~723.6 even where sinhc(x) itself overflows.
        // E(720) = 0.5 * exp(704) * exp(16) * 719 / 720^3 ~= 4.739e306.
        // The ratio is applied before exp(16) so the product does not overflow.
        let (s720, e720) = sinhc_pair_certified(720.0);
        assert!(s720.is_infinite(), "sinhc(720) genuinely overflows: {s720}");
        let ref_e720 =
            0.5 * (704.0_f64).exp() * (719.0 / (720.0 * 720.0 * 720.0)) * (16.0_f64).exp();
        assert!(
            e720.is_finite() && (e720 - ref_e720).abs() <= 8.0 * f64::EPSILON * ref_e720,
            "e720={e720:e} ref={ref_e720:e}"
        );
    }

    #[test]
    fn log_add_exp_certified_preserves_small_hi_past_minus_40() {
        let got = log_add_exp_certified(0.0, -41.0);
        let expected = (-41.0_f64).exp().ln_1p();
        assert!(
            (got - expected).abs() <= 2.0 * f64::EPSILON * expected,
            "got={got:e} expected={expected:e}"
        );
        // hi + ln1p(exp(lo - hi)) = 1e-50 + ln1p(exp(-100 - 1e-50)),
        // which is 1e-50 + exp(-100) in binary64, not bare exp(-100).
        let got2 = log_add_exp_certified(1.0e-50, -100.0);
        let exp2 = 1.0e-50 + (-100.0_f64).exp();
        assert!(
            (got2 - exp2).abs() <= 4.0 * f64::EPSILON * exp2,
            "got2={got2:e} exp2={exp2:e}"
        );
    }

    #[test]
    fn log_add_exp_rounds_once_next_to_the_smallest_numbers() {
        // The larger argument, the smaller one, and a + exp(b) from bc(1) with 420 digits, all
        // but the second in units of 2^-1074. ln(1 + exp(b - a)) exp(a) is the same to 300 digits.
        let unit = f64::from_bits(1);
        let cases = [
            (
                (1_i64 << 52) + 255,
                -702.0 - 155.0 / 8_796_093_022_208.0,
                2_705_282_593_025_263_612_i64,
            ),
            (0, -705.0, 134_463_868_393_161_102),
            (0, -744.5, 1),
            (0, -745.25, 0),
            (2 * ((1 << 53) - 1), -701.3125, 5_389_154_779_835_264_020),
            (-(1 << 52), -708.390625, 26_167_477_616_098),
            (-(1 << 52), -708.40625, -44_060_052_046_891),
            ((1 << 54) + 4_000_012, -703.5, 620_639_647_846_488_074),
            ((1 << 54) + 4_000_012, -702.0625, 2_555_161_464_728_400_863),
        ];
        for (a, b, want) in cases {
            let want = (want as f64) * unit;
            let a = (a as f64) * unit;
            assert_eq!(
                log_add_exp_certified(a, b).to_bits(),
                want.to_bits(),
                "{a:e} {b}"
            );
            assert_eq!(
                log_add_exp_certified(b, a).to_bits(),
                want.to_bits(),
                "{a:e} {b}"
            );
        }
        // A larger number does not notice the smaller one.
        for a in [TINY, -TINY, 1.0, -1.0] {
            assert_eq!(log_add_exp_certified(a, a - 701.0), a);
        }
    }

    #[test]
    fn phi2_certified_large_negative_no_overflow() {
        let v = phi2_certified(-1.0e200);
        assert!(v.is_finite(), "phi2(-1e200)={v}");
        assert!(
            (v - 1.0e-200).abs() <= 2.0 * f64::EPSILON * 1.0e-200,
            "v={v:e}"
        );
        assert_eq!(phi2_certified(f64::NEG_INFINITY), 0.0);
    }

    #[cfg(all(feature = "std", target_arch = "x86_64"))]
    #[test]
    fn special_slices_cross_isa_bit_exact() {
        use crate::lanes::assert_isas_match_scalar;

        let mut xs_erfcx: alloc::vec::Vec<f64> =
            (0..137).map(|i| 0.001 + (i as f64) * 0.37).collect();
        xs_erfcx[0] = 0.0;
        xs_erfcx[1] = -0.0;
        xs_erfcx[9] = -1.5;
        xs_erfcx[25] = 1.0e20;
        xs_erfcx[33] = f64::INFINITY;
        assert_isas_match_scalar::<Erfcx, 1>(&xs_erfcx);
        assert_isas_match_scalar::<ErfcxDeriv, 1>(&xs_erfcx);

        let mut xs_phi: alloc::vec::Vec<f64> =
            (0..137).map(|i| -0.5 + (i as f64) / 136.0).collect();
        xs_phi[0] = -0.0;
        xs_phi[1] = 0.0;
        xs_phi[17] = -1.5;
        xs_phi[35] = 2.5;
        assert_isas_match_scalar::<Phi1, 1>(&xs_phi);
        assert_isas_match_scalar::<Phi2, 1>(&xs_phi);

        let mut xs_trig: alloc::vec::Vec<f64> =
            (0..137).map(|i| -9.25 + (i as f64) * 0.137).collect();
        let special = [
            0.0,
            -0.0,
            -1.0,
            1.0,
            0.5,
            -0.5,
            1.5,
            -1.5,
            4_503_599_627_370_496.0,
            f64::from_bits(1),
            -1.0e-300,
            1.0e300,
            f64::NEG_INFINITY,
            f64::NAN,
        ];
        xs_trig[..special.len()].copy_from_slice(&special);
        assert_isas_match_scalar::<SinPi, 1>(&xs_trig);
        assert_isas_match_scalar::<CosPi, 1>(&xs_trig);
        assert_isas_match_scalar::<SinCosPi, 2>(&xs_trig);
    }

    /// Subnormal and tiny arguments of `sinpi`, and arguments past `2^49`.
    #[test]
    fn sinpi_cospi_extreme_arguments() {
        // pi * 2^-1074 = 3.14 ulp and pi * 1.5 * 2^-1000, each rounded once.
        assert_eq!(sinpi_certified(f64::from_bits(1)), f64::from_bits(3));
        assert_eq!(sinpi_certified(-f64::from_bits(1)), -f64::from_bits(3));
        let two_m1000 = pow2_normal(-1000);
        assert_eq!(
            sinpi_certified(1.5 * two_m1000),
            1.5 * core::f64::consts::PI * two_m1000
        );
        assert_eq!(cospi_certified(1.0e-300), 1.0);
        for (x, c) in [
            (4_503_599_627_370_497.0, -1.0), // 2^52 + 1
            (9_007_199_254_740_991.0, -1.0), // 2^53 - 1
            (1.0e300, 1.0),
        ] {
            assert_eq!(sinpi_certified(x).to_bits(), 0.0_f64.to_bits());
            assert_eq!(sinpi_certified(-x).to_bits(), (-0.0_f64).to_bits());
            assert_eq!(sincospi_certified(-x), (-0.0, c));
            assert_eq!(cospi_certified(x), c);
        }
        // The first arguments past 2^49, one eighth of an integer apart.
        let x = 562_949_953_421_312.0 + 0.125;
        assert_eq!(sinpi_certified(x), sinpi_certified(0.125));
        assert_eq!(cospi_certified(x), cospi_certified(0.125));
        assert!(sinpi_certified(f64::INFINITY).is_nan() && cospi_certified(f64::NAN).is_nan());
    }

    #[test]
    fn erf_diff_and_ewald_split_lambda_cancellation_free() {
        assert_eq!(erf_diff_certified(3.0, 3.0), 0.0);
        assert_eq!(erf_diff_certified(f64::INFINITY, f64::INFINITY), 0.0);
        assert_eq!(erf_diff_certified(f64::INFINITY, f64::NEG_INFINITY), 2.0);
        assert_eq!(erf_diff_certified(f64::NEG_INFINITY, f64::INFINITY), -2.0);
        assert!(erf_diff_certified(f64::NAN, 1.0).is_nan());

        // Odd & antisymmetry.
        let d_pos = erf_diff_certified(4.2, 3.9);
        assert_eq!(erf_diff_certified(3.9, 4.2), -d_pos);
        assert_eq!(erf_diff_certified(-4.2, -3.9), -d_pos);

        // Large same-sign tail where naive `erf(10) - erf(10 - 1e-10)` is identically 0.0.
        let a = 10.0;
        let b = 10.0 - 1.0e-10;
        let exact_approx =
            core::f64::consts::FRAC_2_SQRT_PI * (a - b) * exp_certified(-0.25 * (a + b) * (a + b));
        let got = erf_diff_certified(a, b);
        assert!(got > 0.0, "got={got:e}");
        assert!(
            (got - exact_approx).abs() <= 1.0e-13 * exact_approx,
            "got={got:e} expected={exact_approx:e}"
        );

        // Separated tail agrees with `erfc(b) - erfc(a)`.
        let sep = erf_diff_certified(5.0, 3.0);
        let ref_sep = erfc_certified(3.0) - erfc_certified(5.0);
        assert!((sep - ref_sep).abs() <= 4.0 * f64::EPSILON * ref_sep);

        // Subnormal tail does not prematurely underflow.
        let sub = erf_diff_certified(26.8, 26.79);
        assert!(sub > 0.0 && sub.is_finite(), "sub={sub:e}");

        // Ewald split lambda: exact removable singularity at r = 0 and tiny r.
        let lim = core::f64::consts::FRAC_2_SQRT_PI * (1.7 - 0.5);
        assert!((ewald_split_lambda_certified(1.7, 0.5, 0.0) - lim).abs() <= 4.0 * f64::EPSILON);
        assert!(
            (ewald_split_lambda_certified(1.7, 0.5, 1.0e-150) - lim).abs() <= 4.0 * f64::EPSILON
        );
        // Even in r.
        let lam_r = ewald_split_lambda_certified(2.5, 0.7, 1.3);
        assert_eq!(ewald_split_lambda_certified(2.5, 0.7, -1.3), lam_r);
        // Tail cancellation eliminated in Ewald split.
        let lam_tail = ewald_split_lambda_certified(10.0, 10.0 - 1.0e-10, 1.0);
        assert!(
            (lam_tail - exact_approx).abs() <= 1.0e-13 * exact_approx,
            "lam_tail={lam_tail:e} expected={exact_approx:e}"
        );
    }
}
