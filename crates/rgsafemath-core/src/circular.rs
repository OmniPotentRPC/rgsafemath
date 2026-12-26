// MIT License
// Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>

//! Circular functions of an angle in radians (`no_std`, no `libm` dependency).
//!
//! `x / pi`, the angle in half turns, is an unevaluated sum. Its whole number of quarter
//! turns comes off without rounding, and the series of
//! [`sinpi_certified`](crate::sinpi_certified) takes what is left.
//!
//! - [`sin_certified`], [`cos_certified`] and [`sincos_certified`], each with a slice
//! - [`tan_certified`], the quotient of the two before either is rounded
//!
//! `1 / pi` has 160 bits up to `|x| = 2^30`. A larger angle is reduced by the 192 bits of
//! `1 / pi` that decide the result (Payne & Hanek 1983,
//! <https://doi.org/10.1145/1057600.1057602>).
//!
//! For a multiple of `pi`, [`sinpi_certified`](crate::sinpi_certified) and
//! [`cospi_certified`](crate::cospi_certified) take the factor itself. The product with a
//! rounded `pi` is then never formed, and the zeros are exact.
//!
//! The error quoted with each kernel is the largest one found by the random searches of
//! `scripts/certify/sweep_hard_cases.c`, re-evaluated against 256-bit values. It is a
//! measurement, not a proved bound.

use crate::eft::fma_dispatch;
use crate::elem::{FRAC_1_PI_HI, FRAC_1_PI_LO, abs_f64, pow2_normal};
use crate::lanes::{Kernel, Lanes, fast_two_sum, map_slice, two_sum};
use crate::special::{
    TINY, dd_div, trig_reduce, trig_series, trig_sum, trig_sum_dd, zero_or_within,
};

/// `2^30`, the largest angle of [`half_turns`].
const ANGLE_MAX: f64 = 1_073_741_824.0;

/// `1/pi - FRAC_1_PI_HI - FRAC_1_PI_LO`, rounded.
const FRAC_1_PI_LO2: f64 = f64::from_bits(0xb916_447e_493a_d4ce);

/// `x / pi = k / 2 + r + r_lo` for `0 <= x <= ANGLE_MAX`, an integer `k` and
/// `|r| <= 1/4`. Returns `(t, r, r_lo)`, where the lowest bits of `t` are those of `k`.
///
/// The relative error of `r + r_lo` is below `2^-68`, also where most of `x / pi` cancels:
/// no binary64 angle up to `2^30` is closer than about `2^-60` half turns to a multiple of
/// `pi / 2`.
#[inline(always)]
fn half_turns<L: Lanes>(x: L) -> (L, L, L) {
    let (p, p_err) = x.two_prod(L::splat(FRAC_1_PI_HI));
    let (q, q_err) = x.two_prod(L::splat(FRAC_1_PI_LO));
    let (t, r) = trig_reduce(p);
    // r can cancel against p_err, and what is left of them against q.
    let (s, s_err) = two_sum(r, p_err);
    let (h, h_err) = two_sum(s, q);
    let low = s_err + h_err + x.fma(L::splat(FRAC_1_PI_LO2), q_err);
    let (r, r_lo) = fast_two_sum(h, low);
    (t, r, r_lo)
}

/// `(r + r_lo)^2`.
#[inline(always)]
fn square<L: Lanes>(r: L, r_lo: L) -> (L, L) {
    let (w, w_err) = r.two_prod(r);
    (w, (r + r).fma(r_lo, w_err))
}

/// `sin(pi (k / 2 + r + r_lo))` for the integer `k` in the lowest bits of `t`.
#[inline(always)]
fn sine<L: Lanes>(t: L, r: L, r_lo: L) -> L {
    // An odd k turns the sine into a cosine, and bit 1 of k is the sign.
    let (w, w_lo) = square(r, r_lo);
    let a = L::pick(t, &[0, 0x3ff0_0000_0000_0000]);
    let b = (L::blend(t, r, w), L::blend(t, r_lo, w_lo));
    trig_sum(a, b, trig_series(w, w_lo, t)).negate_by_bit(t, 1)
}

struct Sin;

impl Kernel<1> for Sin {
    #[inline(always)]
    fn covers<L: Lanes>(x: L) -> bool {
        zero_or_within(x, ANGLE_MAX).all_negative()
    }
    #[inline(always)]
    fn eval<L: Lanes>(x: L) -> [L; 1] {
        let (t, r, r_lo) = half_turns(x.abs());
        [sine(t, r, r_lo).negate_by_bit(x, 63)]
    }
    #[inline(always)]
    fn scalar(x: f64) -> [f64; 1] {
        [sin_certified(x)]
    }
}

struct Cos;

impl Kernel<1> for Cos {
    #[inline(always)]
    fn covers<L: Lanes>(x: L) -> bool {
        x.abs_within(ANGLE_MAX).all_negative()
    }
    #[inline(always)]
    fn eval<L: Lanes>(x: L) -> [L; 1] {
        // The cosine is one quarter turn ahead of the sine, and t + 1/2 is exact.
        let (t, r, r_lo) = half_turns(x.abs());
        [sine(t + L::splat(0.5), r, r_lo)]
    }
    #[inline(always)]
    fn scalar(x: f64) -> [f64; 1] {
        [cos_certified(x)]
    }
}

/// [`Sin`] and [`Cos`] with one reduction.
struct SinCos;

impl Kernel<2> for SinCos {
    #[inline(always)]
    fn covers<L: Lanes>(x: L) -> bool {
        Sin::covers(x)
    }
    #[inline(always)]
    fn eval<L: Lanes>(x: L) -> [L; 2] {
        let (t, r, r_lo) = half_turns(x.abs());
        let (w, w_lo) = square(r, r_lo);
        let zero = L::splat(0.0);
        let even = trig_sum(zero, (r, r_lo), trig_series(w, w_lo, L::splat_bits(0)));
        let odd = trig_sum(
            L::splat(1.0),
            (w, w_lo),
            trig_series(w, w_lo, L::splat_bits(1)),
        );
        let u = t + L::splat(0.5);
        let s = L::blend(t, even, odd).negate_by_bit(t, 1);
        let c = L::blend(u, even, odd).negate_by_bit(u, 1);
        [s.negate_by_bit(x, 63), c]
    }
    #[inline(always)]
    fn scalar(x: f64) -> [f64; 2] {
        sincos_certified(x).into()
    }
}

/// `64` zeros and then the first `1216` binary digits of `1 / pi` behind the point.
static FRAC_1_PI_BITS: [u64; 20] = [
    0x0000_0000_0000_0000,
    0x517c_c1b7_2722_0a94,
    0xfe13_abe8_fa9a_6ee0,
    0x6db1_4acc_9e21_c820,
    0xff28_b1d5_ef5d_e2b0,
    0xdb92_371d_2126_e970,
    0x0324_9775_04e8_c90e,
    0x7f0e_f58e_5894_d39f,
    0x7441_1afa_975d_a242,
    0x74ce_3813_5a2f_bf20,
    0x9cc8_eb1c_c1a9_9cfa,
    0x4e42_2fc5_defc_941d,
    0x8ffc_4bff_ef02_cc07,
    0xf797_88c5_ad05_368f,
    0xb69b_3f67_93e5_84db,
    0xa7a3_1fb3_4f2f_f516,
    0xba93_dd63_f5f2_f8bd,
    0x9e83_9cfb_c529_4975,
    0x35fd_afd8_8fc6_ae84,
    0x2b01_9823_7e3d_b5d5,
];

/// [`half_turns`] for a finite `x > ANGLE_MAX`, with the bits of `k mod 4` in `t`.
///
/// With `x = m 2^e` for the integer significand `m`, the digits of `1 / pi` in front of
/// `2^-e` only add whole turns. The product of `m` with the 192 digits from there on is
/// `x / pi` modulo 2, in units of `2^-191` and off by less than `2^-138`.
fn distant_half_turns(x: f64) -> (f64, f64, f64) {
    let bits = x.to_bits();
    let m = (bits & 0x000f_ffff_ffff_ffff) | 0x0010_0000_0000_0000;
    let e = (bits >> 52) as i32 - 1075;

    // The digit of weight 2^-e has the index e + 63, which is between 41 and 1034.
    let first = (e + 63) as usize;
    let digits = |word: usize| {
        let pair = [FRAC_1_PI_BITS[word], FRAC_1_PI_BITS[word + 1]].map(u128::from);
        (((pair[0] << 64) | pair[1]) >> (64 - first % 64)) as u64
    };
    let f = [0, 1, 2].map(|i| digits(first / 64 + i));

    // The low 192 bits of the product: 128 in `top` and 64 in `bottom`.
    let low = u128::from(m) * u128::from(f[2]);
    let middle = u128::from(m) * u128::from(f[1]) + (low >> 64);
    let top = (u128::from(m.wrapping_mul(f[0])) << 64).wrapping_add(middle);
    let bottom = low as u64;

    // The first two bits count the quarter turns. The third one rounds up, and leaves a
    // negative rest.
    let negative = (top >> 125) & 1 == 1;
    let k = (top >> 126) as u64 + u64::from(negative);
    let rest = top & (u128::MAX >> 2);
    let (rest, bottom) = if negative {
        let (bottom, borrow) = 0u64.overflowing_sub(bottom);
        ((1 << 126) - rest - u128::from(borrow), bottom)
    } else {
        (rest, bottom)
    };

    // No binary64 angle leaves more than about 64 zeros in front.
    let zeros = rest.leading_zeros();
    let rest = (rest << zeros) | ((u128::from(bottom) << 64) >> (128 - zeros));
    let hi = (rest >> 75) as f64;
    let lo = ((rest >> 22) as u64 & 0x001f_ffff_ffff_ffff) as f64;
    // The leading bit has the weight 2^-zeros, and `hi` has 53 bits.
    let unit = pow2_normal(-(zeros as i32) - 52);
    let (r, r_lo) = fast_two_sum(hi * unit, lo * unit * pow2_normal(-53));
    let sign = if negative { -1.0 } else { 1.0 };
    (f64::from_bits(k & 3), sign * r, sign * r_lo)
}

/// [`sincos_certified`] for the arguments that [`SinCos`] does not cover.
#[cold]
fn sincos_extreme(x: f64) -> [f64; 2] {
    if !x.is_finite() {
        return [f64::NAN; 2];
    }
    let ax = abs_f64(x);
    if ax < TINY {
        return [x, 1.0];
    }
    let (t, r, r_lo) = distant_half_turns(ax);
    let ahead = f64::from_bits(t.to_bits() + 1);
    [sine(t, r, r_lo).negate_by_bit(x, 63), sine(ahead, r, r_lo)]
}

/// Body of [`sin_certified`].
#[inline(always)]
fn sin_inline(x: f64) -> f64 {
    if Sin::covers(x) {
        Sin::eval(x)[0]
    } else {
        sincos_extreme(x)[0]
    }
}

fma_dispatch! {
    /// Sine of an angle in radians over the full binary64 domain, with no `libm`
    /// dependency. The largest error found is `0.511 ULP`.
    ///
    /// ```
    /// use rgsafemath_core::sin_certified;
    ///
    /// // The angle nearest to pi is short of it by 1.2246467991473532e-16.
    /// assert_eq!(sin_certified(std::f64::consts::PI), 1.224_646_799_147_353_2e-16);
    /// assert_eq!(sin_certified(-0.0).to_bits(), (-0.0_f64).to_bits());
    /// ```
    pub fn sin_certified(x: f64) -> f64 => sin_inline;
}

/// Body of [`cos_certified`].
#[inline(always)]
fn cos_inline(x: f64) -> f64 {
    if Cos::covers(x) {
        Cos::eval(x)[0]
    } else {
        sincos_extreme(x)[1]
    }
}

fma_dispatch! {
    /// Cosine of an angle in radians over the full binary64 domain, with no `libm`
    /// dependency. The largest error found is `0.511 ULP`.
    pub fn cos_certified(x: f64) -> f64 => cos_inline;
}

/// Body of [`sincos_certified`].
#[inline(always)]
fn sincos_inline(x: f64) -> (f64, f64) {
    if SinCos::covers(x) {
        SinCos::eval(x).into()
    } else {
        sincos_extreme(x).into()
    }
}

fma_dispatch! {
    /// `(sin(x), cos(x))` from one argument reduction. Same bits as [`sin_certified`] and
    /// [`cos_certified`].
    pub fn sincos_certified(x: f64) -> (f64, f64) => sincos_inline;
}

/// Body of [`tan_certified`].
#[inline(always)]
fn tan_inline(x: f64) -> f64 {
    let ax = abs_f64(x);
    let (t, r, r_lo) = if Sin::covers(x) {
        half_turns(ax)
    } else if !x.is_finite() {
        return f64::NAN;
    } else if ax < TINY {
        return x;
    } else {
        distant_half_turns(ax)
    };
    let (w, w_lo) = square(r, r_lo);
    let sine = trig_sum_dd(0.0, (r, r_lo), trig_series(w, w_lo, f64::from_bits(0)));
    let cosine = trig_sum_dd(1.0, (w, w_lo), trig_series(w, w_lo, f64::from_bits(1)));
    // The second term of the series leaves a low part of up to 1%.
    let sine = fast_two_sum(sine.0, sine.1);
    let cosine = fast_two_sum(cosine.0, cosine.1);
    let (hi, lo) = if t.to_bits() & 1 == 0 {
        dd_div(sine, cosine)
    } else {
        dd_div((-cosine.0, -cosine.1), sine)
    };
    (hi + lo).negate_by_bit(x, 63)
}

fma_dispatch! {
    /// Tangent of an angle in radians over the full binary64 domain, with no `libm`
    /// dependency. The largest error found is `0.501 ULP`.
    pub fn tan_certified(x: f64) -> f64 => tan_inline;
}

/// `out[i] = sin_certified(xs[i])`, with the same bits.
///
/// Runs on AVX-512F or AVX2 with FMA where the CPU has them. A vector with an angle above
/// `2^30`, below `2^-900` but not zero, infinite or NaN is evaluated element by element.
///
/// # Panics
/// If the slices differ in length.
#[inline]
pub fn sin_certified_slice(xs: &[f64], out: &mut [f64]) {
    map_slice::<Sin, 1>(xs, [out]);
}

/// `out[i] = cos_certified(xs[i])`, with the same bits. Vectorized like
/// [`sin_certified_slice`].
///
/// # Panics
/// If the slices differ in length.
#[inline]
pub fn cos_certified_slice(xs: &[f64], out: &mut [f64]) {
    map_slice::<Cos, 1>(xs, [out]);
}

/// `(s_out[i], c_out[i]) = sincos_certified(xs[i])`, with the same bits and one argument
/// reduction per element. Vectorized like [`sin_certified_slice`].
///
/// # Panics
/// If the slices differ in length.
#[inline]
pub fn sincos_certified_slice(xs: &[f64], s_out: &mut [f64], c_out: &mut [f64]) {
    map_slice::<SinCos, 2>(xs, [s_out, c_out]);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lanes::check_limits;
    use core::f64::consts::{FRAC_1_SQRT_2, FRAC_PI_2, FRAC_PI_4, PI};

    #[test]
    fn lanes_cover_their_intervals() {
        let sine = |x: f64| x == 0.0 || (TINY..=ANGLE_MAX).contains(&x.abs());
        check_limits::<Sin, 1>(&[TINY, ANGLE_MAX], sine);
        check_limits::<SinCos, 2>(&[TINY, ANGLE_MAX], sine);
        check_limits::<Cos, 1>(&[ANGLE_MAX], |x| x.abs() <= ANGLE_MAX);
    }

    #[cfg(all(feature = "std", target_arch = "x86_64"))]
    #[test]
    fn every_instruction_set_has_the_bits_of_the_scalar_kernels() {
        let mut xs: alloc::vec::Vec<f64> = (-400..400).map(|i| 0.137 * f64::from(i)).collect();
        xs.extend([
            1.0e5,
            1.0e9,
            ANGLE_MAX,
            1.0e10,
            1.0e300,
            1.0e-300,
            f64::INFINITY,
        ]);
        crate::lanes::assert_isas_match_scalar::<Sin, 1>(&xs);
        crate::lanes::assert_isas_match_scalar::<Cos, 1>(&xs);
        crate::lanes::assert_isas_match_scalar::<SinCos, 2>(&xs);
    }

    #[test]
    fn a_pair_has_the_bits_of_the_two_functions() {
        for i in -3000..3000 {
            let x = 0.0317 * f64::from(i) * (1.0 + f64::from(i * i));
            let (s, c) = sincos_certified(x);
            assert_eq!(s.to_bits(), sin_certified(x).to_bits(), "{x:e}");
            assert_eq!(c.to_bits(), cos_certified(x).to_bits(), "{x:e}");
        }
    }

    /// The binary64 numbers next to a multiple of `pi / 2` cancel most of the first part of
    /// the reduction. The last one is the worst of all of them.
    #[test]
    fn angles_next_to_a_multiple_of_a_right_angle_keep_their_digits() {
        assert_eq!(sin_certified(PI), 1.224_646_799_147_353_2e-16);
        assert_eq!(cos_certified(FRAC_PI_2), 6.123_233_995_736_766e-17);
        assert_eq!(tan_certified(FRAC_PI_2), 16_331_239_353_195_370.0);
        assert_eq!(sin_certified(2.0 * PI), -2.449_293_598_294_706_4e-16);
        assert_eq!(cos_certified(3.0 * FRAC_PI_2), -1.836_970_198_721_029_7e-16);
        let worst = 6_381_956_970_095_103.0 * f64::from_bits((1023 + 797) << 52);
        assert_eq!(cos_certified(worst), -4.687_165_924_254_628e-19);
        assert_eq!(sin_certified(worst), 1.0);
    }

    #[test]
    fn large_angles_have_the_values_of_the_exact_reduction() {
        assert_eq!(sin_certified(1.0e22), -0.852_200_849_767_188_8);
        assert_eq!(cos_certified(1.0e22), 0.523_214_785_395_139);
        assert_eq!(sin_certified(f64::MAX), 0.004_961_954_789_184_062);
        assert_eq!(cos_certified(f64::MAX), -0.999_987_689_426_559_9);
        assert_eq!(tan_certified(f64::MAX), -0.004_962_015_874_444_895);
    }

    /// The two reductions agree on the angles that both of them take.
    #[test]
    fn the_exact_reduction_agrees_with_the_one_of_the_lanes() {
        let mut x = ANGLE_MAX;
        for _ in 0..2000 {
            x = (x - 104_729.123).next_down();
            let (t, r, r_lo) = half_turns(x);
            let (u, s, s_lo) = distant_half_turns(x);
            assert_eq!(t.to_bits() & 3, u.to_bits(), "{x:e}");
            assert!(((r - s) + (r_lo - s_lo)).abs() <= 1.0e-31, "{x:e}");
        }
    }

    #[test]
    fn small_angles_and_the_ends_of_the_number_line() {
        for x in [0.0, -0.0, 5.0e-324, -1.0e-310, 1.0e-280, -1.0e-9] {
            assert_eq!(sin_certified(x).to_bits(), x.to_bits());
            assert_eq!(tan_certified(x).to_bits(), x.to_bits());
            assert_eq!(cos_certified(x), 1.0);
        }
        for x in [f64::INFINITY, f64::NEG_INFINITY, f64::NAN] {
            assert!(sin_certified(x).is_nan() && cos_certified(x).is_nan());
            assert!(tan_certified(x).is_nan());
        }
        assert_eq!(tan_certified(FRAC_PI_4), 0.999_999_999_999_999_9);
        assert_eq!(sin_certified(FRAC_PI_4), 0.707_106_781_186_547_5);
        assert_eq!(cos_certified(FRAC_PI_4), FRAC_1_SQRT_2);
    }
}
