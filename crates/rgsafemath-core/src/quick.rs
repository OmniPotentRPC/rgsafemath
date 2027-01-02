// MIT License
// Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>

//! Quick paths of the scalar functions, for CPUs with a fused multiply-add.
//!
//! A kernel of [`crate::elem`] or [`crate::special`] rounds an unevaluated sum once (or refines
//! near midpoints to correct rounding). Its quick path forms another sum with fewer operations.
//! The two differ by at most a known relative distance. If every number within that distance of
//! the quick sum rounds to the same `y`, then the kernel returns `y`, because rounding is
//! monotone. [`settle`] tests that. Where the test fails, for one argument in 25 to 1000, the
//! quick path returns `None` and the caller runs the kernel. So a quick path never changes a
//! result.
//!
//! A distance is `K + Q` and some room. `K` and `Q` bound the relative errors of the two
//! sums. They add up the largest rounding errors of the steps, in units of `2^-53`, and the
//! error of the polynomials. The tests measure the distance.

use crate::eft::{fast_two_sum, two_sum};
use crate::elem::{
    INV_LN2_32, INV_LN2_HI, INV_LN2_LO, INV_LN10_HI, INV_LN10_LO, LN_TABLE, LN2_42_HI, LN2_42_LO,
    LN2_HI, LN2_LO, LOG10_2_42_HI, LOG10_2_42_LO, PI_2_HI, PI_2_LO, abs_f64, copysign_f64, margin,
};
use crate::quick_tables::{
    ATAN, ATAN_TAIL, ERF, ERFCX, ERFCX_NEAR, ERFCX_SERIES, EXP_TAIL, EXP2_COARSE, EXP2_FINE,
    EXPM1_TAIL, LN_TAIL,
};
use crate::special::{INV_SQRT_PI_HI, INV_SQRT_PI_LO};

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

/// `hi + lo` rounded, if every number within the relative distance of `margin` around that
/// sum rounds to the same. Requires `|hi| >= |lo|`.
///
/// `rest` has no rounding error. If `margin * rest` does not reach past the middle between
/// `y` and its neighbour at the distance `d`, then `rest` stays away from that middle by at
/// least `2^54 distance d / 2`. That is `distance * |y|` or more, because `|y| <= 2^53 d`.
#[inline(always)]
fn settle((hi, lo): (f64, f64), margin: f64) -> Option<f64> {
    let y = hi + lo;
    let rest = lo - (y - hi);
    if fma(rest, margin, y) == y {
        Some(y)
    } else {
        None
    }
}

/// `y 2^m` for an `m` in the place of the exponent of a number, and a normal result.
#[inline(always)]
fn scale(y: f64, m: u64) -> f64 {
    f64::from_bits(y.to_bits().wrapping_add(m))
}

/// `(k, r, r_lo)` with `x = k ln(2) / 4096 + r + r_lo` and `|r| <= ln(2) / 8192`, for
/// `|x| <= 750`. The integer `k` is in the low bits of the first number.
///
/// `x - k * HI` is a multiple of `2^-66` below `2^-13`, so it has no rounding error.
#[inline(always)]
fn exp_split(x: f64) -> (u64, f64, f64) {
    const SHIFT: f64 = 6_755_399_441_055_744.0; // 1.5 * 2^52
    const HI: f64 = LN2_HI / 4096.0;
    const LO: f64 = LN2_LO / 4096.0;
    let t = fma(x, 128.0 * INV_LN2_32, SHIFT);
    let k = t - SHIFT;
    let first = fma(-k, HI, x);
    let r = fma(-k, LO, first);
    (t.to_bits(), r, fma(-k, LO, first - r))
}

/// `(h, l, m)` with `2^(k / 4096) = (h + l) 2^m` and `1 <= h < 2`. `m` is in the place of the
/// exponent of a number.
#[inline(always)]
fn exp_table(k: u64) -> (f64, f64, u64) {
    let [a, a_lo] = EXP2_COARSE[(k >> 6) as usize & 63];
    let [b, b_lo] = EXP2_FINE[k as usize & 63];
    let (h, h_lo) = two_prod(a, b);
    (h, fma(a, b_lo, fma(a_lo, b, h_lo)), (k >> 12) << 52)
}

/// `(exp(r) - 1 - r) / r^2` for `|r| <= ln(2) / 8192`.
#[inline(always)]
fn expm1_tail(r: f64, r2: f64) -> f64 {
    let [c3, c4, c5] = EXPM1_TAIL;
    fma(fma(c5, r, c4), r2, fma(c3, r, 0.5))
}

/// `K = 1.9e-19`, of which the polynomial takes `1.35e-19`. `Q = 7.3e-20`: the rounding error
/// of `r` is `2^-67`, and those of `h * r`, of the last sum and the two of `p` are `2^-66.5`
/// each. The product of `l` and `r` is left out. It is at most three times that.
const EXP_DISTANCE: f64 = 2.7e-19;

/// `exp(x) = (hi + lo) 2^m` for `|x| < 706`.
#[inline(always)]
fn exp_sum(x: f64) -> Option<((f64, f64), u64)> {
    if !within(abs_f64(x), 0.0, 706.0) {
        return None;
    }
    let (k, r, _) = exp_split(x);
    let (h, l, m) = exp_table(k);
    let [c3, c4] = EXP_TAIL;
    let p = fma(fma(c4, r, c3), r * r, fma(0.5, r, 1.0));
    Some(((h, fma(h * r, p, l)), m))
}

/// [`crate::elem::exp_certified`]
#[inline(always)]
pub(crate) fn exp(x: f64) -> Option<f64> {
    let (sum, m) = exp_sum(x)?;
    Some(scale(settle(sum, const { margin(EXP_DISTANCE) })?, m))
}

/// `K = 4.5e-20`. `Q = 2.5e-20` comes from the roundings of the square term. It is at most
/// `2^-14.5` of the result, for `|x|` near `ln(2) / 8192`.
const EXPM1_DISTANCE: f64 = 8e-20;

/// `exp(x) - 1` for `2^-54 <= |x| < 36`.
#[inline(always)]
fn expm1_sum(x: f64) -> Option<(f64, f64)> {
    // 2^-54
    if !within(abs_f64(x), 5.551_115_123_125_783e-17, 36.0) {
        return None;
    }
    let (k, r, r_lo) = exp_split(x);
    let (h, l, m) = exp_table(k);
    let power = scale(1.0, m);
    let (h, l) = (h * power, l * power);
    // Both sums are exact. The second one is 0 for h >= 1/2.
    let u = h - 1.0;
    let u_lo = h - (u + 1.0);
    let (p, p_lo) = two_prod(h, r);
    let (s, s_lo) = fast_two_sum(u, p);
    let r2 = r * r;
    let q = fma(expm1_tail(r, r2), r2, r_lo);
    Some((s, fma(h, q, (s_lo + p_lo) + fma(l, r, u_lo + l))))
}

/// [`crate::elem::expm1_certified`]
#[inline(always)]
pub(crate) fn expm1(x: f64) -> Option<f64> {
    settle(expm1_sum(x)?, const { margin(EXPM1_DISTANCE) })
}

/// `K = 1.8e-20` and `Q = 3.6e-20`, both next to `x = 1`, where `r` is the leading term.
const LN_DISTANCE: f64 = 6e-20;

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

/// `t + t_lo + ln(1 + r)`, for `|r| <= 2^-7` and `|t| > |r|` or `t = 0`.
///
/// `t + r - r^2 / 2` is rounded once, and the rounding error is added to the low part. Only
/// the terms from `r^3` on have other rounding errors, `4.5 * 2^-53 |r|^3 / 3` in total.
#[inline(always)]
fn ln_tail(t: f64, t_lo: f64, r: f64) -> (f64, f64) {
    let [c3, c4, c5, c6, c7, c8] = LN_TAIL;
    let (s, s_lo) = fast_two_sum(t, r);
    let h = -0.5 * r;
    let hi = fma(h, r, s);
    let hi_lo = fma(h, r, s - hi);
    let r2 = r * r;
    let p = fma(fma(fma(c8, r, c7), r2, fma(c6, r, c5)), r2, fma(c4, r, c3));
    (hi, fma(r * r2, p, t_lo) + (s_lo + hi_lo))
}

/// `ln(x)` for a normal `x > 0`.
#[inline(always)]
fn ln_sum(x: f64) -> Option<(f64, f64)> {
    if !within(x, f64::MIN_POSITIVE, f64::INFINITY) {
        return None;
    }
    let (k, [l, l_lo], r, _) = ln_split(x);
    Some(ln_tail(fma(k, LN2_42_HI, l), fma(k, LN2_42_LO, l_lo), r))
}

/// [`crate::elem::ln_certified`]
#[inline(always)]
pub(crate) fn ln(x: f64) -> Option<f64> {
    settle(ln_sum(x)?, const { margin(LN_DISTANCE) })
}

/// `ln(1 + t)` for a normal `t > -1`.
///
/// The rounding error `s_lo` of `s = 1 + t` changes the reduced argument by `c`, and
/// `ln(1 + r + c) = ln(1 + r) + c (1 - r + r^2)` up to `2^-75`.
#[inline(always)]
fn ln1p_sum(t: f64) -> Option<(f64, f64)> {
    const SMALL: f64 = 0.007_812_5; // 2^-7
    if within(abs_f64(t), f64::MIN_POSITIVE, SMALL) {
        return Some(ln_tail(0.0, 0.0, t));
    }
    if !within(t, SMALL, f64::INFINITY) && !within(-t, SMALL, 1.0) {
        return None;
    }
    let (s, s_lo) = two_sum(1.0, t);
    let (k, [l, l_lo], r, slope) = ln_split(s);
    let c = s_lo * slope;
    let c = fma(c, fma(r, r, -r), c);
    let l_lo = fma(k, LN2_42_LO, l_lo) + c;
    Some(ln_tail(fma(k, LN2_42_HI, l), l_lo, r))
}

/// [`crate::elem::ln1p_certified`]
#[inline(always)]
pub(crate) fn ln1p(t: f64) -> Option<f64> {
    settle(ln1p_sum(t)?, const { margin(LN_DISTANCE) })
}

/// `K = 3e-20` and `Q = 4.1e-20`. They are those of [`ln`] and the roundings of the product.
const LOG_BASE_DISTANCE: f64 = 8e-20;

/// The logarithm to the base `b` for a normal `x > 0`, given `1 / ln(b)` and `log_b(2)` as
/// unevaluated sums.
#[inline(always)]
fn log_base_sum(x: f64, inv_ln_b: (f64, f64), log_b_2: (f64, f64)) -> Option<(f64, f64)> {
    if !within(x, f64::MIN_POSITIVE, f64::INFINITY) {
        return None;
    }
    let (k, [l, l_lo], r, _) = ln_split(x);
    let (l, l_lo) = ln_tail(l, l_lo, r);
    let (p, p_lo) = two_prod(l, inv_ln_b.0);
    let p_lo = fma(l_lo, inv_ln_b.0, fma(l, inv_ln_b.1, p_lo));
    let (s, s_lo) = fast_two_sum(k * log_b_2.0, p);
    Some((s, s_lo + fma(k, log_b_2.1, p_lo)))
}

/// `log2(x)` for a normal `x > 0`.
#[inline(always)]
fn log2_sum(x: f64) -> Option<(f64, f64)> {
    log_base_sum(x, (INV_LN2_HI, INV_LN2_LO), (1.0, 0.0))
}

/// `log10(x)` for a normal `x > 0`.
#[inline(always)]
fn log10_sum(x: f64) -> Option<(f64, f64)> {
    log_base_sum(
        x,
        (INV_LN10_HI, INV_LN10_LO),
        (LOG10_2_42_HI, LOG10_2_42_LO),
    )
}

/// [`crate::elem::log2_certified`]
#[inline(always)]
pub(crate) fn log2(x: f64) -> Option<f64> {
    settle(log2_sum(x)?, const { margin(LOG_BASE_DISTANCE) })
}

/// [`crate::elem::log10_certified`]
#[inline(always)]
pub(crate) fn log10(x: f64) -> Option<f64> {
    settle(log10_sum(x)?, const { margin(LOG_BASE_DISTANCE) })
}

/// `K = 1.1e-19` and `Q = 6e-20`, both from the roundings of `t^3 / 3` for `x` near `2^-6`.
const ATAN_DISTANCE: f64 = 1.8e-19;

/// `atan(x)` for `0 <= x <= 1e18`.
///
/// `atan(x) = atan(c) + atan(t)` with `t = (x - c) / (1 + x c)` and the middle `c` of an
/// interval that starts at a number with three bits after the leading one. `|t| <= 1/33`.
#[inline(always)]
fn atan_sum(x: f64) -> Option<(f64, f64)> {
    let (a, a_lo, t, t_lo) = if x < 0.015_625 {
        (0.0, 0.0, x, 0.0)
    } else if x <= 1.0e18 {
        let (a, a_lo, num, den, den_lo) = if x < 64.0 {
            let bits = x.to_bits();
            let c = f64::from_bits((bits & 0xfffe_0000_0000_0000) | 0x0001_0000_0000_0000);
            let &[a, a_lo] = ATAN.get((bits >> 49) as usize - (0x3f9 << 3))?;
            let den = fma(x, c, 1.0);
            (a, a_lo, x - c, den, fma(x, c, 1.0 - den))
        } else {
            // c is infinite.
            (PI_2_HI, PI_2_LO, -1.0, x, 0.0)
        };
        let inv = 1.0 / den;
        let t = num * inv;
        (a, a_lo, t, inv * fma(-t, den_lo, fma(-t, den, num)))
    } else {
        return None;
    };
    let [c3, c5, c7, c9] = ATAN_TAIL;
    let t2 = t * t;
    let p = fma(fma(c9, t2, c7), t2 * t2, fma(c5, t2, c3));
    let (s, s_lo) = fast_two_sum(a, t);
    Some((s, fma(t * t2, p, s_lo + (a_lo + t_lo))))
}

/// [`crate::elem::atan_certified`]
#[inline(always)]
pub(crate) fn atan(x: f64) -> Option<f64> {
    let y = settle(atan_sum(abs_f64(x))?, const { margin(ATAN_DISTANCE) })?;
    Some(copysign_f64(y, x))
}

/// The polynomial of a row of a table at `t`.
///
/// The terms from `t^2` on are at most `2^-10` of the value. They have three rounding errors
/// of that size, `2^-61.4` in total. The others are products of these terms with `t`.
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

/// The row of the multiple of `1/16` closest to `x`, for `0 <= x < 7`.
#[inline(always)]
fn near_row(table: &[[f64; 13]], x: f64) -> Option<(f64, f64)> {
    const SHIFT: f64 = 422_212_465_065_984.0; // 1.5 * 2^48
    let index = x + SHIFT;
    let c = table.get(index.to_bits() as usize & 127)?;
    Some(row(c, x - (index - SHIFT)))
}

/// All `ERF` rows approximate exact `erf(x)` directly, and [`crate::special::erf_certified`]
/// refines close roundings to degree-18 precision (`K ~ 0`). `Q` is at most `4e-19`.
const ERF_DISTANCE: f64 = 7.3e-19;

/// `erf(x)` for `2^-900 <= x < 5.90625`.
#[inline(always)]
fn erf_sum(x: f64) -> Option<(f64, f64)> {
    // 2^-900
    if !within(x, f64::from_bits(0x07b0_0000_0000_0000), 5.906_25) {
        return None;
    }
    near_row(&ERF, x)
}

/// [`crate::special::erf_certified`]
#[inline(always)]
pub(crate) fn erf(x: f64) -> Option<f64> {
    let y = settle(erf_sum(abs_f64(x))?, const { margin(ERF_DISTANCE) })?;
    Some(copysign_f64(y, x))
}

/// `ERF` rows follow exact `erf(x)`, and [`crate::special::erfc_certified`] refines close
/// roundings to degree-18 precision (`K ~ 0`). `Q` reaches `4.5e-19` near `x = 1/2`.
const ERFC_NEAR_DISTANCE: f64 = 7.3e-19;

/// `1 - erf(x)` for `-5.90625 < x <= 1/2` and `|x| >= 2^-900`.
#[inline(always)]
fn erfc_near_sum(x: f64) -> Option<(f64, f64)> {
    let (e, e_lo) = erf_sum(abs_f64(x))?;
    let sign = copysign_f64(1.0, x);
    let (s, s_lo) = fast_two_sum(1.0, -sign * e);
    Some((s, s_lo - sign * e_lo))
}

/// `ERFCX` rows follow the degree-11 Mobius rational (which differs from exact `erfcx` and from
/// the degree-18 refinement in [`crate::special::erfc_certified`] by at most `1.1e-18`), plus
/// `Q = 4.9e-19` from [`row`] and the final sum and `2e-19` from the exponential split.
const ERFC_FAR_DISTANCE: f64 = 2.0e-18;

/// `exp(-x^2) erfcx(x) = (hi + lo) 2^m` for `1/2 <= x < 26.5`.
#[inline(always)]
fn erfc_far_sum(x: f64) -> Option<((f64, f64), u64)> {
    if !within(x, 0.5, 26.5) {
        return None;
    }
    let (b, b_lo) = erfcx_row(x)?;

    // -x^2 = k ln(2) / 4096 + r + r_lo, and exp(r + r_lo) = 1 + r + q
    let (x2, x2_lo) = two_prod(x, x);
    let (k, r, r_lo) = exp_split(-x2);
    let r_lo = r_lo - x2_lo;
    let r2 = r * r;
    let q = fma(expm1_tail(r, r2), r2, fma(r_lo, r, r_lo));

    // (h + l) (1 + r + q) (b + b_lo) 2^m
    let (h, l, m) = exp_table(k);
    let (g, g_lo) = two_prod(h, b);
    let (p, p_lo) = two_prod(g, r);
    let (s, s_lo) = fast_two_sum(g, p);
    let lo = fma(l, b + b_lo, g_lo) + (s_lo + p_lo);
    let lo = fma(g, q, h * b_lo * (r + q)) + lo;
    Some(((s, fma(h, b_lo, lo)), m))
}

/// [`crate::special::erfc_certified`]
#[inline(always)]
pub(crate) fn erfc(x: f64) -> Option<f64> {
    if x <= 0.5 {
        return settle(erfc_near_sum(x)?, const { margin(ERFC_NEAR_DISTANCE) });
    }
    let (sum, m) = erfc_far_sum(x)?;
    Some(scale(settle(sum, const { margin(ERFC_FAR_DISTANCE) })?, m))
}

/// The rows follow the degree-11 rational of [`crate::special::erfcx_certified`], so `K` is `0`.
/// `Q = 3.6e-19` is the error of [`row`] and of the table.
const ERFCX_DISTANCE: f64 = 4e-19;

/// `K = 1.1e-18` is the error of the degree-11 rational. `Q = 4.6e-19` has the roundings of `w`,
/// which is at most `2^-10.5`.
const ERFCX_FAR_DISTANCE: f64 = 1.65e-18;

/// The rational of `erfcx` for `1/2 <= x < 27`. Each binade has 16 rows.
#[inline(always)]
fn erfcx_row(x: f64) -> Option<(f64, f64)> {
    let bits = x.to_bits();
    let c = f64::from_bits((bits & 0xffff_0000_0000_0000) | 0x0000_8000_0000_0000);
    Some(row(ERFCX.get((bits >> 48) as usize - 0x3fe0)?, x - c))
}

/// `erfcx(x) = (1 + w) / (sqrt(pi) x)` for `27 <= x < 2^900`, with an asymptotic series `w` in
/// `1 / x^2`.
#[inline(always)]
fn erfcx_far_sum(x: f64) -> (f64, f64) {
    let [c2, c3, c4, c5, c6, c7] = ERFCX_SERIES;
    let inv = 1.0 / x;
    let a = INV_SQRT_PI_HI * inv;
    let a_lo = (fma(-a, x, INV_SQRT_PI_HI) + INV_SQRT_PI_LO) * inv;
    let u = inv * inv;
    let u2 = u * u;
    let high = fma(fma(c7, u, c6), u2, fma(c5, u, c4));
    let w = u * fma(fma(high, u, c3), u2, fma(c2, u, -0.5));
    (a, fma(a, w, a_lo))
}

/// [`crate::special::erfcx_certified`]
#[inline(always)]
pub(crate) fn erfcx(x: f64) -> Option<f64> {
    if within(x, 0.5, 27.0) {
        settle(erfcx_row(x)?, const { margin(ERFCX_DISTANCE) })
    } else if within(x, 0.0, 0.5) {
        settle(near_row(&ERFCX_NEAR, x)?, const { margin(ERFCX_DISTANCE) })
    } else if within(x, 27.0, f64::from_bits(0x7830_0000_0000_0000)) {
        settle(erfcx_far_sum(x), const { margin(ERFCX_FAR_DISTANCE) })
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{elem, exp_split, special};

    /// The sum of the quick path and that of the kernel.
    type Sums = [(f64, f64); 2];

    /// A quick path, and what it has to agree with.
    struct Path {
        name: &'static str,
        public: fn(f64) -> f64,
        kernel: fn(f64) -> f64,
        quick: fn(f64) -> Option<f64>,
        sums: fn(f64) -> Option<Sums>,
        /// The bound on the relative distance between them.
        distance: f64,
        /// The arguments to test.
        range: [f64; 2],
        /// The largest share of them that is left to the kernel.
        left: f64,
    }

    const EXP: Path = Path {
        name: "exp",
        public: elem::exp_certified,
        kernel: elem::exp_inline,
        quick: exp,
        sums: |x| {
            let ((hi, lo), m) = exp_sum(x)?;
            let (kernel, kernel_lo, km) = elem::exp_dd_unscaled(x);
            let (power, kernel_power) = (scale(1.0, m), elem::pow2_normal(km));
            Some([
                (hi * power, lo * power),
                (kernel * kernel_power, kernel_lo * kernel_power),
            ])
        },
        distance: EXP_DISTANCE,
        range: [-640.0, 705.0],
        left: 0.026,
    };
    const EXP_WITHOUT_FMA: Path = Path {
        name: "exp without FMA",
        quick: exp_split::exp,
        sums: |x| {
            let ((hi, lo), m) = exp_split::exp_sum(x)?;
            let ((kernel, kernel_lo), word) = elem::exp_close_unscaled(x);
            let power = scale(1.0, m);
            assert_eq!(power, elem::pow2_normal(elem::exp_scale_exponent(word)));
            Some([
                (hi * power, lo * power),
                (kernel * power, kernel_lo * power),
            ])
        },
        distance: exp_split::DISTANCE,
        left: 0.002,
        ..EXP
    };
    const EXPM1: Path = Path {
        name: "expm1",
        public: elem::expm1_certified,
        kernel: elem::expm1_inline,
        quick: expm1,
        sums: |x| Some([expm1_sum(x)?, elem::expm1_dd(x)]),
        distance: EXPM1_DISTANCE,
        range: [-36.0, 36.0],
        left: 0.016,
    };
    const LN: Path = Path {
        name: "ln",
        public: elem::ln_certified,
        kernel: elem::ln_correct,
        quick: ln,
        sums: |x| Some([ln_sum(x)?, elem::ln_dd(x)]),
        distance: LN_DISTANCE,
        range: [1e-300, 1e300],
        left: 0.002,
    };
    const LN1P: Path = Path {
        name: "ln1p",
        public: elem::ln1p_certified,
        kernel: elem::ln1p_inline,
        quick: ln1p,
        sums: |t| Some([ln1p_sum(t)?, elem::ln1p_dd(t, 0.0)]),
        distance: LN_DISTANCE,
        range: [-0.99, 4.0],
        left: 0.002,
    };
    const LOG2: Path = Path {
        name: "log2",
        public: elem::log2_certified,
        kernel: elem::log2_inline,
        quick: log2,
        sums: |x| {
            let kernel = elem::log_base_dd(x, (INV_LN2_HI, INV_LN2_LO), (1.0, 0.0));
            Some([log2_sum(x)?, kernel])
        },
        distance: LOG_BASE_DISTANCE,
        range: [0.1, 9.0],
        left: 0.003,
    };
    const LOG10: Path = Path {
        name: "log10",
        public: elem::log10_certified,
        kernel: elem::log10_inline,
        quick: log10,
        sums: |x| {
            let inv_ln_10 = (INV_LN10_HI, INV_LN10_LO);
            let kernel = elem::log_base_dd(x, inv_ln_10, (LOG10_2_42_HI, LOG10_2_42_LO));
            Some([log10_sum(x)?, kernel])
        },
        ..LOG2
    };
    const ATAN: Path = Path {
        name: "atan",
        public: elem::atan_certified,
        kernel: elem::atan_inline,
        quick: atan,
        sums: |x| Some([atan_sum(x)?, elem::atan_dd(x)]),
        distance: ATAN_DISTANCE,
        range: [0.0, 9.0],
        left: 0.005,
    };
    const ERF: Path = Path {
        name: "erf",
        public: special::erf_certified,
        kernel: special::erf_inline,
        quick: erf,
        sums: |x| Some([erf_sum(x)?, erf_kernel(x)]),
        distance: ERF_DISTANCE,
        range: [0.0, 5.9],
        left: 0.016,
    };
    const ERFC_NEAR: Path = Path {
        name: "erfc up to 1/2",
        public: special::erfc_certified,
        kernel: special::erfc_inline,
        quick: erfc,
        sums: |x| Some([erfc_near_sum(x)?, erfc_kernel(x)]),
        distance: ERFC_NEAR_DISTANCE,
        range: [-5.9, 0.5],
        left: 0.016,
    };
    const ERFC_FAR: Path = Path {
        name: "erfc from 1/2",
        sums: |x| {
            let ((hi, lo), m) = erfc_far_sum(x)?;
            let power = scale(1.0, m);
            Some([(hi * power, lo * power), erfc_kernel(x)])
        },
        distance: ERFC_FAR_DISTANCE,
        range: [0.500_001, 25.5],
        left: 0.045,
        ..ERFC_NEAR
    };
    const ERFCX_ROWS: Path = Path {
        name: "erfcx",
        public: special::erfcx_certified,
        kernel: special::erfcx_inline,
        quick: erfcx,
        sums: |x| {
            let row = if x < 0.5 {
                near_row(&ERFCX_NEAR, x)
            } else {
                erfcx_row(x)
            };
            Some([row?, special::erfcx_pos_dd(x)])
        },
        distance: ERFCX_DISTANCE,
        range: [1e-9, 26.9],
        left: 0.01,
    };
    const ERFCX_FAR: Path = Path {
        name: "erfcx from 27",
        sums: |x| Some([erfcx_far_sum(x), special::erfcx_pos_dd(x)]),
        distance: ERFCX_FAR_DISTANCE,
        range: [27.0, 1e3],
        left: 0.035,
        ..ERFCX_ROWS
    };

    const PATHS: [Path; 19] = [
        EXP,
        EXP_WITHOUT_FMA,
        EXPM1,
        Path {
            name: "expm1 near 0",
            range: [-0.02, 0.02],
            ..EXPM1
        },
        LN,
        Path {
            name: "ln near 1",
            range: [0.6, 1.5],
            ..LN
        },
        LN1P,
        Path {
            name: "ln1p near 0",
            range: [-0.01, 0.01],
            ..LN1P
        },
        LOG2,
        LOG10,
        ATAN,
        Path {
            name: "atan near 0",
            range: [2e-10, 0.04],
            ..ATAN
        },
        ERF,
        ERFC_NEAR,
        ERFC_FAR,
        ERFCX_ROWS,
        Path {
            name: "erfcx near 0",
            range: [0.0, 0.6],
            ..ERFCX_ROWS
        },
        ERFCX_FAR,
        Path {
            name: "erfcx of a large number",
            range: [1e3, 1e16],
            ..ERFCX_FAR
        },
    ];

    fn erf_kernel(x: f64) -> (f64, f64) {
        if x <= 0.5 {
            return special::erf_series(x);
        }
        let (c, c_lo) = erfc_kernel(x);
        let (s, s_lo) = fast_two_sum(1.0, -c);
        (s, s_lo - c_lo)
    }

    fn erfc_kernel(x: f64) -> (f64, f64) {
        if x > 0.5 {
            let ((c, c_lo), word) = special::erfc_close(x);
            let power = elem::pow2_normal(elem::exp_scale_exponent(word));
            return (c * power, c_lo * power);
        }
        let (e, e_lo) = erf_kernel(x.abs());
        let (s, s_lo) = fast_two_sum(1.0, -e.copysign(x));
        (s, s_lo - e_lo * 1_f64.copysign(x))
    }

    /// A sequence of bits that every run repeats.
    fn next(state: &mut u64) -> u64 {
        *state ^= *state << 13;
        *state ^= *state >> 7;
        *state ^= *state << 17;
        *state
    }

    #[track_caller]
    fn assert_same_bits(path: &Path, x: f64) {
        let (found, expected) = ((path.public)(x), (path.kernel)(x));
        let name = path.name;
        assert_eq!(found.to_bits(), expected.to_bits(), "{name}, {x:e}");
        // The public function takes one of two quick paths of `exp`.
        if let Some(quick) = (path.quick)(x) {
            assert_eq!(quick.to_bits(), expected.to_bits(), "quick {name}, {x:e}");
        }
    }

    #[test]
    fn quick_sums_stay_close_to_those_of_the_kernels() {
        const COUNT: u32 = 100_000;
        let mut state = 0x9e37_79b9_7f4a_7c15;
        for path in &PATHS {
            let [lo, hi] = path.range;
            let (mut left, mut largest, mut at) = (0, 0.0, 0.0);
            for _ in 0..COUNT {
                let share = (next(&mut state) >> 11) as f64 / (1_u64 << 53) as f64;
                let x = lo + (hi - lo) * share;
                assert_same_bits(path, x);
                left += u32::from((path.quick)(x).is_none());
                let [(y, y_lo), (z, z_lo)] = (path.sums)(x).unwrap();
                let distance = ((y - z) + (y_lo - z_lo)).abs() / y.abs();
                if distance > largest {
                    (largest, at) = (distance, x);
                }
            }
            let (name, share) = (path.name, f64::from(left) / f64::from(COUNT));
            assert!(largest <= path.distance, "{name}, {at:e}: {largest:e}");
            assert!(share <= path.left, "{name}: {share} for the kernel");
        }
    }

    #[test]
    fn quick_paths_return_the_bits_of_the_kernels_everywhere() {
        const COUNT: u32 = 50_000;
        let mut state = 0x2545_f491_4f6c_dd1d;
        for path in &PATHS {
            for _ in 0..COUNT {
                let bits = next(&mut state);
                assert_same_bits(path, f64::from_bits(bits));
                // The exponents next to that of 1.
                let exponent = 1023 - 32 + (bits >> 52) % 40;
                let near = (bits & 0x800f_ffff_ffff_ffff) | (exponent << 52);
                assert_same_bits(path, f64::from_bits(near));
            }
        }
    }

    #[test]
    fn quick_paths_agree_at_the_ends_of_their_ranges() {
        let mut points = vec![0.0, f64::MIN_POSITIVE, f64::MAX, f64::INFINITY, f64::NAN];
        points.extend([
            1e-8, 2e-10, 1e15, 1e18, 36.0, 39.0, 45.0, 706.0, 709.0, 745.2,
        ]);
        points.extend([5.906_25, 6.0, 6.5, 26.5, 27.0, 27.3, 17.0 / 32.0, 1e22]);
        points.extend((0..192).map(|k| f64::from(k) / 32.0));
        points.extend((-1074..1024).map(|k| crate::siam::ldexp_f64(1.0, k)));
        points.extend((0..=2048).map(|k| f64::from(k) * elem::LN2_HI / 256.0));
        for path in &PATHS {
            for &point in &points {
                for x in [point, point.next_up(), point.next_down()] {
                    assert_same_bits(path, x);
                    assert_same_bits(path, -x);
                }
            }
        }
    }

    #[test]
    fn only_a_settled_sum_is_rounded() {
        let ulp = f64::EPSILON;
        let margin = margin(1.0 / (1_u64 << 60) as f64);
        for sign in [1.0, -1.0] {
            // Half the distance to the next number, minus 1/32 and 1/128 of it.
            assert_eq!(settle((sign, sign * ulp * 0.484_375), margin), Some(sign));
            assert_eq!(settle((sign, sign * ulp * 0.496_093_75), margin), None);
            // The distance to the number on the side of zero is half as large.
            assert_eq!(
                settle((sign, -sign * ulp * 0.242_187_5), margin),
                Some(sign)
            );
            assert_eq!(settle((sign, -sign * ulp * 0.248_046_875), margin), None);
        }
        assert_eq!(settle((f64::NAN, 0.0), margin), None);
    }
}
