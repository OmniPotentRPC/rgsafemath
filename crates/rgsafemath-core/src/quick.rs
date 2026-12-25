// MIT License
// Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>

//! Quick paths of the scalar functions, for CPUs with a fused multiply-add.
//!
//! A kernel of [`crate::elem`] or [`crate::special`] computes an unevaluated sum within a
//! relative distance `K` of the function and rounds it once. Its quick path computes a sum
//! within the distance `Q`, with fewer operations. Rounding is monotone: if every number
//! within `K + Q` of the second sum rounds to the same `y`, then the kernel returns `y`.
//! [`settle`] tests that. Where the test fails, for one argument in 40 to 1000, the quick
//! path returns `None` and the caller runs the kernel. So a quick path never changes a
//! result.
//!
//! `K` and `Q` beside each function add up the largest rounding errors of its steps, in
//! units of `u = 2^-53`, and the error of its polynomials. They are bounds and not
//! measurements.

use crate::eft::{fast_two_sum, two_sum};
use crate::elem::{
    INV_LN2_HI, INV_LN2_LO, INV_LN10_HI, INV_LN10_LO, LN_TABLE, LN2_42_HI, LN2_42_LO,
    LOG10_2_42_HI, LOG10_2_42_LO, PI_2_HI, PI_2_LO, abs_f64, copysign_f64,
};
use crate::quick_tables::{ATAN, ERF, ERFCX, EXP2};

/// Fused multiply-add. A quick path runs only where this is an instruction.
#[inline(always)]
fn fma(a: f64, b: f64, c: f64) -> f64 {
    a.mul_add(b, c)
}

/// `a * b` as an unevaluated sum.
#[inline(always)]
fn two_prod(a: f64, b: f64) -> (f64, f64) {
    let p = a * b;
    (p, fma(a, b, -p))
}

/// Whether `lo <= x < hi`, for bounds that are not negative.
#[inline(always)]
fn within(x: f64, lo: f64, hi: f64) -> bool {
    x.to_bits().wrapping_sub(lo.to_bits()) < hi.to_bits() - lo.to_bits()
}

/// The factor of [`settle`] for the relative distance `distance`.
const fn margin(distance: f64) -> f64 {
    // 2^54
    1.0 / (1.0 - 18_014_398_509_481_984.0 * distance)
}

/// `hi + lo` rounded, if every number within the relative distance of `margin` around that
/// sum rounds to the same. Requires `|hi| >= |lo|`.
///
/// `rest` has no rounding error. If `margin * rest` does not reach past the middle between
/// `y` and its neighbour at the distance `d`, then `rest` stays away from that middle by at
/// least `2^54 distance d / 2`. That is `distance * |y|` or more, because `|y| <= 2^53 d`.
#[inline(always)]
fn settle(hi: f64, lo: f64, margin: f64) -> Option<f64> {
    let y = hi + lo;
    let rest = lo - (y - hi);
    if fma(rest, margin, y) == y {
        Some(y)
    } else {
        None
    }
}

/// `128 / ln(2)`.
const INV_LN2_128: f64 = f64::from_bits(0x4067_1547_652b_82fe);
/// `ln(2) / 128` as a sum of two numbers.
const LN2_128_HI: f64 = f64::from_bits(0x3f76_2e42_fefa_39ef);
const LN2_128_LO: f64 = f64::from_bits(0x3c0a_bc9e_3b39_803f);

/// `(t, r, r_lo)` with `x = k ln(2) / 128 + r + r_lo` and `|r| <= ln(2) / 256`, for
/// `|x| <= 750`. The integer `k` is in the low bits of `t`.
///
/// `x - k * LN2_128_HI` is a multiple of `2^-61` below `2^-8`, so it has no rounding error.
#[inline(always)]
fn exp_split(x: f64) -> (f64, f64, f64) {
    const SHIFT: f64 = 6_755_399_441_055_744.0; // 1.5 * 2^52
    let t = fma(x, INV_LN2_128, SHIFT);
    let k = t - SHIFT;
    let first = fma(-k, LN2_128_HI, x);
    let r = fma(-k, LN2_128_LO, first);
    (t, r, fma(-k, LN2_128_LO, first - r))
}

/// `(h, l, m)` with `2^(k / 128) = (h + l) 2^m` for the `k` in the low bits of `t`. `m` is in
/// the place of the exponent of a number.
#[inline(always)]
fn exp_table(t: f64) -> (f64, f64, u64) {
    let [h, l] = EXP2[t.to_bits() as usize & 127];
    (h, l, (t.to_bits() >> 7) << 52)
}

/// Coefficients of `r^3` to `r^5` in `exp(r)`, with an error of `2^-63.9` in total.
const EXP_POLY: [f64; 3] = [
    f64::from_bits(0x3fc5_5555_5555_5471),
    f64::from_bits(0x3fa5_5555_a392_eae4),
    f64::from_bits(0x3f81_1111_60c2_5b68),
];

/// Coefficients of `r^3` to `r^6` in `exp(r)`, with an error of `2^-68.7 |r|` in total.
const EXP_LONG: [f64; 4] = [
    f64::from_bits(0x3fc5_5555_5555_548f),
    f64::from_bits(0x3fa5_5555_5555_552b),
    f64::from_bits(0x3f81_1111_5b91_f25e),
    f64::from_bits(0x3f56_c16c_4be7_bbc7),
];

/// `(exp(r) - 1 - r) / r^2` for `|r| <= ln(2) / 256`, with [`EXP_LONG`].
#[inline(always)]
fn exp_tail(r: f64, r2: f64) -> f64 {
    let [c3, c4, c5, c6] = EXP_LONG;
    fma(fma(c6, r2, fma(c5, r, c4)), r2, fma(c3, r, 0.5))
}

/// [`crate::elem::exp_certified`] for `|x| < 706`.
///
/// `K = 1.9e-19`, of which the polynomial takes `1.35e-19`. In `Q = 1.06e-18` the sum
/// `h * q + l` has an error of `2^-61.5`, the product `l * q` that is left out `2^-61.7`,
/// `r` and `q` have `2^-62` each, and the polynomial has `2^-63.9`.
#[inline(always)]
pub(crate) fn exp(x: f64) -> Option<f64> {
    const MARGIN: f64 = margin(1.3e-18);
    if !within(abs_f64(x), 0.0, 706.0) {
        return None;
    }
    let (t, r, _) = exp_split(x);
    let (h, l, m) = exp_table(t);
    let [c3, c4, c5] = EXP_POLY;
    let r2 = r * r;
    let q = fma(fma(fma(c5, r, c4), r2, fma(c3, r, 0.5)), r2, r);
    let y = settle(h, fma(h, q, l), MARGIN)?;
    Some(f64::from_bits(y.to_bits().wrapping_add(m)))
}

/// [`crate::elem::expm1_certified`] for `2^-54 <= |x| < 36`.
///
/// `K = 4.5e-20`. `Q = 6.7e-19` comes from the roundings of the square term and from the
/// product `l * q` that is left out. The square term is at most `2^-9.5` of the result, for
/// `|x|` near `ln(2) / 256`.
#[inline(always)]
pub(crate) fn expm1(x: f64) -> Option<f64> {
    const MARGIN: f64 = margin(7.5e-19);
    // 2^-54
    if !within(abs_f64(x), 5.551_115_123_125_783e-17, 36.0) {
        return None;
    }
    let (t, r, r_lo) = exp_split(x);
    let (h, l, m) = exp_table(t);
    let scale = f64::from_bits(1.0_f64.to_bits().wrapping_add(m));
    let (h, l) = (h * scale, l * scale);
    // Both sums are exact. The second one is 0 for h >= 1/2.
    let u = h - 1.0;
    let u_lo = h - (u + 1.0);
    let (p, p_lo) = two_prod(h, r);
    let (s, s_lo) = fast_two_sum(u, p);
    let r2 = r * r;
    let q = fma(exp_tail(r, r2), r2, r_lo);
    settle(s, fma(h, q, (s_lo + p_lo) + fma(l, r, u_lo + l)), MARGIN)
}

/// Coefficients of `r^3` to `r^8` in `ln(1 + r)` for `|r| <= 2^-7`, with an error of at most
/// `2^-65.2 |r|` and `2^-73.6` in total.
const LN_POLY: [f64; 6] = [
    f64::from_bits(0x3fd5_5555_5555_55c7),
    f64::from_bits(0xbfd0_0000_0000_00c3),
    f64::from_bits(0x3fc9_9999_9870_c337),
    f64::from_bits(0xbfc5_5555_53d1_95fb),
    f64::from_bits(0x3fc2_4999_2200_5759),
    f64::from_bits(0xbfc0_007b_c3b3_b2fa),
];

/// `(k, [l, l_lo], r, slope)` with `ln(x) = k ln(2) + l + l_lo + ln(1 + r)`, `|r| <= 2^-7` and
/// `r = slope * x - 1`, for a normal `x > 0`. Neither `k` nor `r` has a rounding error.
#[inline(always)]
fn ln_split(x: f64) -> (f64, [f64; 2], f64, f64) {
    // x = 2^k z with z in [0.6875, 1.375). The exponent k stays in its place.
    let offset = x.to_bits().wrapping_sub(0x3fe6_0000_0000_0000);
    let k = offset & 0xfff0_0000_0000_0000;
    let z = f64::from_bits(x.to_bits().wrapping_sub(k));
    let (inv, l, l_lo) = LN_TABLE[(offset >> 45) as usize & 127];
    (
        ((k as i64) >> 52) as f64,
        [f64::from_bits(l), f64::from_bits(l_lo)],
        fma(z, inv, -1.0),
        inv * f64::from_bits(1.0_f64.to_bits().wrapping_sub(k)),
    )
}

/// `t + t_lo + ln(1 + r)` as an unevaluated sum, for `|r| <= 2^-7` and `|t| > |r|` or
/// `t = 0`.
///
/// `t + r - r^2 / 2` is rounded once, and the rounding error is added to the low part. Only
/// the terms from `r^3` on have other rounding errors, `4.5 u |r|^3 / 3` in total.
#[inline(always)]
fn ln_tail(t: f64, t_lo: f64, r: f64) -> (f64, f64) {
    let [c3, c4, c5, c6, c7, c8] = LN_POLY;
    let (s, s_lo) = fast_two_sum(t, r);
    let h = -0.5 * r;
    let hi = fma(h, r, s);
    let hi_lo = fma(h, r, s - hi);
    let r2 = r * r;
    let p = fma(fma(fma(c8, r, c7), r2, fma(c6, r, c5)), r2, fma(c4, r, c3));
    (hi, fma(r * r2, p, t_lo) + (s_lo + hi_lo))
}

/// [`crate::elem::ln_certified`] for normal numbers.
///
/// `K = 1.8e-20` and `Q = 3.6e-20`, both next to `x = 1`, where `r` is the leading term.
#[inline(always)]
pub(crate) fn ln(x: f64) -> Option<f64> {
    const MARGIN: f64 = margin(6e-20);
    if !within(x, f64::MIN_POSITIVE, f64::INFINITY) {
        return None;
    }
    let (k, [l, l_lo], r, _) = ln_split(x);
    let (hi, lo) = ln_tail(fma(k, LN2_42_HI, l), fma(k, LN2_42_LO, l_lo), r);
    settle(hi, lo, MARGIN)
}

/// [`crate::elem::ln1p_certified`] for normal numbers above `-1`.
///
/// The bounds are those of [`ln`]. The rounding error `s_lo` of `s = 1 + t` changes the
/// reduced argument by `c`, and `ln(1 + r + c) = ln(1 + r) + c (1 - r + r^2)` up to `2^-75`.
#[inline(always)]
pub(crate) fn ln1p(t: f64) -> Option<f64> {
    const MARGIN: f64 = margin(6e-20);
    const SMALL: f64 = 0.007_812_5; // 2^-7
    let (hi, lo) = if within(abs_f64(t), f64::MIN_POSITIVE, SMALL) {
        ln_tail(0.0, 0.0, t)
    } else if within(t, SMALL, f64::INFINITY) || within(-t, SMALL, 1.0) {
        let (s, s_lo) = two_sum(1.0, t);
        let (k, [l, l_lo], r, slope) = ln_split(s);
        let c = s_lo * slope;
        let c = fma(c, fma(r, r, -r), c);
        ln_tail(fma(k, LN2_42_HI, l), fma(k, LN2_42_LO, l_lo) + c, r)
    } else {
        return None;
    };
    settle(hi, lo, MARGIN)
}

/// The logarithm to the base `b` for normal numbers, given `1 / ln(b)` and `log_b(2)` as
/// unevaluated sums.
///
/// `K = 3e-20` and `Q = 4.1e-20`. They are those of [`ln`] and the roundings of the product.
#[inline(always)]
fn log_base(x: f64, inv_ln_b: [f64; 2], log_b_2: [f64; 2]) -> Option<f64> {
    const MARGIN: f64 = margin(8e-20);
    if !within(x, f64::MIN_POSITIVE, f64::INFINITY) {
        return None;
    }
    let (k, [l, l_lo], r, _) = ln_split(x);
    let (l, l_lo) = ln_tail(l, l_lo, r);
    let (p, p_lo) = two_prod(l, inv_ln_b[0]);
    let p_lo = fma(l_lo, inv_ln_b[0], fma(l, inv_ln_b[1], p_lo));
    let (s, s_lo) = fast_two_sum(k * log_b_2[0], p);
    settle(s, s_lo + fma(k, log_b_2[1], p_lo), MARGIN)
}

/// [`crate::elem::log2_certified`] for normal numbers.
#[inline(always)]
pub(crate) fn log2(x: f64) -> Option<f64> {
    log_base(x, [INV_LN2_HI, INV_LN2_LO], [1.0, 0.0])
}

/// [`crate::elem::log10_certified`] for normal numbers.
#[inline(always)]
pub(crate) fn log10(x: f64) -> Option<f64> {
    log_base(
        x,
        [INV_LN10_HI, INV_LN10_LO],
        [LOG10_2_42_HI, LOG10_2_42_LO],
    )
}

/// Coefficients of `t^3` to `t^9` in `atan(t)`. Their error is at most `2^-65.6` of
/// `atan(x)` for the `t` of every `x`.
const ATAN_POLY: [f64; 4] = [
    f64::from_bits(0xbfd5_5555_5555_5543),
    f64::from_bits(0x3fc9_9999_998f_acf4),
    f64::from_bits(0xbfc2_4923_cbce_2f6e),
    f64::from_bits(0x3fbc_671f_02e6_d913),
];

/// [`crate::elem::atan_certified`] for `|x| <= 1e18`.
///
/// `atan(x) = atan(c) + atan(t)` with `t = (x - c) / (1 + x c)` and the middle `c` of an
/// interval that starts at a number with three bits after the leading one. `|t| < 0.0296`.
///
/// `K = 1.1e-19` and `Q = 6e-20`, both from the roundings of `t^3 / 3` for `x` near `2^-6`.
#[inline(always)]
pub(crate) fn atan(x: f64) -> Option<f64> {
    const MARGIN: f64 = margin(1.8e-19);
    let ax = abs_f64(x);
    let (a, a_lo, t, t_lo) = if ax < 0.015_625 {
        (0.0, 0.0, ax, 0.0)
    } else if ax <= 1.0e18 {
        let (a, a_lo, num, den, den_lo) = if ax < 64.0 {
            let bits = ax.to_bits();
            let c = f64::from_bits((bits & 0xfffe_0000_0000_0000) | 0x0001_0000_0000_0000);
            let &[a, a_lo] = ATAN.get((bits >> 49) as usize - (0x3f9 << 3))?;
            let den = fma(ax, c, 1.0);
            (a, a_lo, ax - c, den, fma(ax, c, 1.0 - den))
        } else {
            // c is infinite.
            (PI_2_HI, PI_2_LO, -1.0, ax, 0.0)
        };
        let inv = 1.0 / den;
        let t = num * inv;
        (a, a_lo, t, inv * fma(-t, den_lo, fma(-t, den, num)))
    } else {
        return None;
    };
    let [c3, c5, c7, c9] = ATAN_POLY;
    let t2 = t * t;
    let p = fma(fma(c9, t2, c7), t2 * t2, fma(c5, t2, c3));
    let (s, s_lo) = fast_two_sum(a, t);
    let y = settle(s, fma(t * t2, p, s_lo + (a_lo + t_lo)), MARGIN)?;
    Some(copysign_f64(y, x))
}

/// The polynomial of a row of [`ERF`] or [`ERFCX`] at `t`, as an unevaluated sum.
///
/// The terms from `t^2` on are below `2^-10` of the value. They have three rounding errors of
/// that size. The others are products of these terms with `t`.
#[inline(always)]
fn row(c: &[f64; 13], t: f64) -> (f64, f64) {
    let (p, p_lo) = two_prod(c[2], t);
    let (s, s_lo) = fast_two_sum(c[0], p);
    let t2 = t * t;
    let low = fma(fma(c[8], t, c[7]), t2, fma(c[6], t, c[5]));
    let high = fma(fma(c[12], t, c[11]), t2, fma(c[10], t, c[9]));
    let q = fma(fma(high, t2 * t2, low), t, c[4]);
    (s, fma(t2, q, (s_lo + p_lo) + fma(c[3], t, c[1])))
}

/// `erf(x)` as an unevaluated sum for `2^-900 <= x < 5.90625`.
#[inline(always)]
fn erf_sum(x: f64) -> Option<(f64, f64)> {
    const SHIFT: f64 = 422_212_465_065_984.0; // 1.5 * 2^48
    // 2^-900
    if !within(x, f64::from_bits(0x07b0_0000_0000_0000), 5.906_25) {
        return None;
    }
    // Rounds x to a multiple of 1/16.
    let index = x + SHIFT;
    let c = ERF.get(index.to_bits() as usize & 127)?;
    Some(row(c, x - (index - SHIFT)))
}

/// [`crate::special::erf_certified`] for `2^-900 <= |x| < 5.90625`.
///
/// `K` is `1.7e-19` up to `x = 1/2` and from `17/32` on, where the error of the rational is
/// also in the table. Between them it is `4.9e-19`. `Q` is `3.8e-19` below `x = 5/32`, and
/// `2e-19` above.
#[inline(always)]
pub(crate) fn erf(x: f64) -> Option<f64> {
    const MARGIN: f64 = margin(7.3e-19);
    let (hi, lo) = erf_sum(abs_f64(x))?;
    let y = settle(hi, lo, MARGIN)?;
    Some(copysign_f64(y, x))
}

/// [`crate::special::erfc_certified`] for `-5.90625 < x < 26.5` and `|x| >= 2^-900`.
#[inline(always)]
pub(crate) fn erfc(x: f64) -> Option<f64> {
    if x <= 0.5 { erfc_near(x) } else { erfc_far(x) }
}

/// `1 - erf(x)` for `x <= 1/2`.
///
/// `K = 1.9e-19` and `Q = 2.5e-19`, from the absolute errors of `erf` at `x = 1/2`.
#[inline(always)]
fn erfc_near(x: f64) -> Option<f64> {
    const MARGIN: f64 = margin(4.8e-19);
    let (e, e_lo) = erf_sum(abs_f64(x))?;
    let sign = copysign_f64(1.0, x);
    let (s, s_lo) = fast_two_sum(1.0, -sign * e);
    settle(s, s_lo - sign * e_lo, MARGIN)
}

/// `exp(-x^2) erfcx(x)` for `1/2 < x < 26.5`.
///
/// `K = 2e-19` is the error of the exponential in the kernel. `Q = 8.7e-19` has eight
/// roundings of the terms from `t^2` on, which are below `2^-10` of the result.
#[inline(always)]
fn erfc_far(x: f64) -> Option<f64> {
    const MARGIN: f64 = margin(1.1e-18);
    if !within(x, 0.5, 26.5) {
        return None;
    }
    let bits = x.to_bits();
    let c = f64::from_bits((bits & 0xffff_0000_0000_0000) | 0x0000_8000_0000_0000);
    let (b, b_lo) = row(ERFCX.get((bits >> 48) as usize - 0x3fe0)?, x - c);

    // -x^2 = k ln(2) / 128 + r + r_lo, and exp(r + r_lo) = 1 + r + q
    let (x2, x2_lo) = two_prod(x, x);
    let (t, r, r_lo) = exp_split(-x2);
    let r_lo = r_lo - x2_lo;
    let r2 = r * r;
    let q = fma(exp_tail(r, r2), r2, fma(r_lo, r, r_lo));

    // (h + l) (1 + r + q) (b + b_lo) 2^m
    let (h, l, m) = exp_table(t);
    let (g, g_lo) = two_prod(h, b);
    let g_lo = fma(l, b, fma(h, b_lo, g_lo));
    let (p, p_lo) = two_prod(g, r);
    let (s, s_lo) = fast_two_sum(g, p);
    let lo = fma(g, q, fma(g_lo, r + q, g_lo) + (s_lo + p_lo));
    let y = settle(s, lo, MARGIN)?;
    Some(f64::from_bits(y.to_bits().wrapping_add(m)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{elem, special};

    /// A public function with its kernel and its quick path.
    struct Function {
        name: &'static str,
        public: fn(f64) -> f64,
        kernel: fn(f64) -> f64,
        quick: fn(f64) -> Option<f64>,
        /// The quick path covers `lo..hi`.
        lo: f64,
        hi: f64,
        /// Largest share of the numbers there that it leaves to the kernel.
        left: f64,
    }

    macro_rules! function {
        ($public:path, $kernel:path, $quick:path, $lo:expr, $hi:expr, $left:expr) => {
            Function {
                name: stringify!($public),
                public: $public,
                kernel: $kernel,
                quick: $quick,
                lo: $lo,
                hi: $hi,
                left: $left,
            }
        };
    }

    const FUNCTIONS: [Function; 11] = [
        function!(
            elem::exp_certified,
            elem::exp_inline,
            exp,
            -706.0,
            706.0,
            0.026
        ),
        function!(
            elem::expm1_certified,
            elem::expm1_inline,
            expm1,
            -36.0,
            36.0,
            0.016
        ),
        function!(
            elem::ln_certified,
            elem::ln_inline,
            ln,
            1e-300,
            1e300,
            0.002
        ),
        function!(elem::ln_certified, elem::ln_inline, ln, 0.6, 1.5, 0.002),
        function!(
            elem::ln1p_certified,
            elem::ln1p_inline,
            ln1p,
            -0.99,
            4.0,
            0.002
        ),
        function!(
            elem::log2_certified,
            elem::log2_inline,
            log2,
            0.1,
            9.0,
            0.003
        ),
        function!(
            elem::log10_certified,
            elem::log10_inline,
            log10,
            0.1,
            9.0,
            0.003
        ),
        function!(
            elem::atan_certified,
            elem::atan_inline,
            atan,
            -9.0,
            9.0,
            0.005
        ),
        function!(
            special::erf_certified,
            special::erf_inline,
            erf,
            -5.9,
            5.9,
            0.016
        ),
        function!(
            special::erfc_certified,
            special::erfc_inline,
            erfc,
            -5.9,
            5.9,
            0.024
        ),
        function!(
            special::erfc_certified,
            special::erfc_inline,
            erfc,
            5.9,
            26.5,
            0.024
        ),
    ];

    /// A sequence of bits that every run repeats.
    fn next(state: &mut u64) -> u64 {
        *state ^= *state << 13;
        *state ^= *state >> 7;
        *state ^= *state << 17;
        *state
    }

    #[track_caller]
    fn assert_same_bits(f: &Function, x: f64) {
        let (found, expected) = ((f.public)(x), (f.kernel)(x));
        assert_eq!(found.to_bits(), expected.to_bits(), "{}({x:e})", f.name);
    }

    #[test]
    fn quick_paths_return_the_bits_of_the_kernels() {
        const COUNT: u32 = if cfg!(debug_assertions) {
            20_000
        } else {
            1_000_000
        };
        let mut state = 0x9e37_79b9_7f4a_7c15;
        for f in &FUNCTIONS {
            let mut left = 0;
            for _ in 0..COUNT {
                let share = (next(&mut state) >> 11) as f64 / (1u64 << 53) as f64;
                let x = f.lo + (f.hi - f.lo) * share;
                assert_same_bits(f, x);
                left += u32::from((f.quick)(x).is_none());
                // All exponents, both signs, and the numbers without a value.
                assert_same_bits(f, f64::from_bits(next(&mut state)));
                // The exponents next to that of 1.
                let exponent = 1023 - 32 + next(&mut state) % 40;
                let bits = (next(&mut state) & 0x800f_ffff_ffff_ffff) | (exponent << 52);
                assert_same_bits(f, f64::from_bits(bits));
            }
            let share = f64::from(left) / f64::from(COUNT);
            assert!(share <= f.left, "{}: the kernel runs for {share}", f.name);
        }
    }

    #[test]
    fn quick_paths_agree_at_the_ends_of_their_ranges() {
        let mut points = vec![0.0, f64::MIN_POSITIVE, f64::MAX, f64::INFINITY, f64::NAN];
        points.extend([1e-8, 2e-10, 1e18, 36.0, 39.0, 45.0, 706.0, 709.0, 745.2]);
        points.extend([5.906_25, 6.0, 6.5, 26.5, 27.3, 17.0 / 32.0, 1.0e22]);
        points.extend((0..192).map(|k| f64::from(k) / 32.0));
        points.extend((-1074..1024).map(|k| crate::siam::ldexp_f64(1.0, k)));
        points.extend((0..=2048).map(|k| f64::from(k) * elem::LN2_HI / 256.0));
        for f in &FUNCTIONS {
            for &point in &points {
                for x in [point, point.next_up(), point.next_down()] {
                    assert_same_bits(f, x);
                    assert_same_bits(f, -x);
                }
            }
        }
    }

    #[test]
    fn only_a_settled_sum_is_rounded() {
        let ulp = f64::EPSILON;
        let margin = margin(1.0 / (1u64 << 60) as f64);
        for sign in [1.0, -1.0] {
            // Half the distance to the next number, minus 1/32 and 1/128 of it.
            assert_eq!(settle(sign, sign * ulp * 0.484_375, margin), Some(sign));
            assert_eq!(settle(sign, sign * ulp * 0.496_093_75, margin), None);
            // The distance to the number on the side of zero is half as large.
            assert_eq!(settle(sign, -sign * ulp * 0.242_187_5, margin), Some(sign));
            assert_eq!(settle(sign, -sign * ulp * 0.248_046_875, margin), None);
        }
        assert_eq!(settle(f64::NAN, 0.0, margin), None);
    }
}
