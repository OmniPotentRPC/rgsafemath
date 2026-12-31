// MIT License
// Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>

//! Rigorous interval elementary and special maps (`no_std`, rounding-mode
//! independent).
//!
//! - [`Interval::ln`], [`Interval::log2`], [`Interval::log10`], and
//!   [`Interval::exp`] use 128-bit integer fixed-point kernels with explicit
//!   outward remainder padding.
//! - [`Interval::expm1`], [`Interval::ln_1p`], [`Interval::sin`],
//!   [`Interval::cos`], [`Interval::tan`], [`Interval::atan`],
//!   [`Interval::sinh`], [`Interval::cosh`], [`Interval::tanh`],
//!   [`Interval::erf`], [`Interval::erfc`], [`Interval::erfcx`], and
//!   [`Interval::pow`] use outward-rounded IEEE 754 [`Binary128Interval`]
//!   arithmetic with explicit mathematical truncation remainders and exact
//!   Payne-Hanek angle reduction over the full binary64 range.
//!
//! Every finite point input produces a 0-ULP (on exact identities) or 1-ULP
//! enclosure, independent of the caller's floating-point rounding mode.

use crate::Interval;
use crate::accurate::{exp_bound, ln_bound, log2_bound, log10_bound};
use crate::binary128::{Binary128, Binary128Interval, PI_LO};

/// Exact power-of-two scaling of a [`Binary128Interval`] by `2^k` with outward
/// directed rounding.
#[inline]
fn scale_pow2_q(mut iv: Binary128Interval, mut k: i32) -> Binary128Interval {
    while k > 16_383 {
        let s = Binary128::from_bits(0, (16_383u64 + 16_383u64) << 48);
        iv = Binary128Interval::new(iv.lo.mul_down(s), iv.hi.mul_up(s));
        k -= 16_383;
    }
    while k < -16_382 {
        let s = Binary128::from_bits(0, 1u64 << 48);
        iv = Binary128Interval::new(iv.lo.mul_down(s), iv.hi.mul_up(s));
        k += 16_382;
    }
    if k == 0 {
        return iv;
    }
    let s = Binary128::from_bits(0, ((k + 16_383) as u64) << 48);
    Binary128Interval::new(iv.lo.mul_down(s), iv.hi.mul_up(s))
}

/// Exact `floor(x)` as `i64` for `|x| <= 2^50`.
#[inline]
fn floor_i64_q(x: Binary128) -> i64 {
    let mut n = x.to_i64().unwrap_or(0);
    while Binary128::from_i64(n).gt(x) {
        n -= 1;
    }
    while Binary128::from_i64(n + 1).le(x) {
        n += 1;
    }
    n
}

/// Exact `ceil(x)` as `i64` for `|x| <= 2^50`.
#[inline]
fn ceil_i64_q(x: Binary128) -> i64 {
    let mut n = x.to_i64().unwrap_or(0);
    while Binary128::from_i64(n).lt(x) {
        n += 1;
    }
    while Binary128::from_i64(n - 1).ge(x) {
        n -= 1;
    }
    n
}

/// Nearest integer to `x` (for range reduction) as `i64` for `|x| <= 2^50`.
#[inline]
fn nearest_i64_q(x: Binary128) -> i64 {
    let half = Binary128::from_f64(0.5);
    if x.sign_bit() != 0 {
        ceil_i64_q(x.sub_down(half))
    } else {
        floor_i64_q(x.add_up(half))
    }
}

/// Outward [`Binary128Interval`] enclosure of `expm1(t) = exp(t) - 1` for
/// finite `|t| <= 0.5`.
///
/// Sums 32 Taylor terms `t^n / n!` (`n = 1..=32`) and adds the exact symmetric
/// remainder bound `|t|^33 / (33! * (1 - |t| / 34)) < 2^-158`.
fn expm1_small_q(t: Binary128) -> Binary128Interval {
    if t.is_zero() {
        return Binary128Interval::ZERO;
    }
    let t_iv = Binary128Interval::point(t);
    let mut term = t_iv;
    let mut sum = t_iv;
    const N: u64 = 32;
    for n in 2..=N {
        term = (term * t_iv) / Binary128Interval::from_u64(n);
        sum = sum + term;
    }
    let at = Binary128Interval::point(t.abs());
    let next_abs = (Binary128Interval::point(term.lo.abs().max(term.hi.abs())) * at)
        / Binary128Interval::from_u64(N + 1);
    let denom = Binary128Interval::ONE - (at / Binary128Interval::from_u64(N + 2));
    let tail_hi = next_abs.pdiv(denom).hi;
    Binary128Interval::new(sum.lo.sub_down(tail_hi), sum.hi.add_up(tail_hi))
}

/// Outward [`Binary128Interval`] enclosure of `exp(x)` for a single `Binary128`
/// point `x` (including overflow/underflow handling).
fn exp_q_point(x: Binary128) -> Binary128Interval {
    if x.is_nan() {
        return Binary128Interval::point(Binary128::NAN);
    }
    if x.is_zero() {
        return Binary128Interval::ONE;
    }
    if x.is_infinite() {
        return if x.sign_bit() != 0 {
            Binary128Interval::ZERO
        } else {
            Binary128Interval::point(Binary128::INFINITY)
        };
    }
    // Binary128 max exponent is 16383 => exp(11357) > Binary128::MAX.
    if x.gt(Binary128::from_f64(11_357.0)) {
        return Binary128Interval::new(Binary128::INFINITY.next_down(), Binary128::INFINITY);
    }
    if x.lt(Binary128::from_f64(-11_435.0)) {
        return Binary128Interval::new(Binary128::ZERO, Binary128::from_bits(1, 0));
    }
    let inv_ln2 = Binary128::from_f64(core::f64::consts::LOG2_E);
    let k = nearest_i64_q(x.mul(inv_ln2)) as i32;
    let r = Binary128Interval::point(x)
        - Binary128Interval::from_i64(i64::from(k)) * Binary128Interval::LN2;
    // Since exp is strictly increasing, evaluate at endpoints of `r` separately
    // so the small interval width of `k * LN2` never amplifies inside the series.
    let exp_lo = Binary128Interval::ONE + expm1_small_q(r.lo);
    let exp_hi = if r.lo == r.hi {
        exp_lo
    } else {
        Binary128Interval::ONE + expm1_small_q(r.hi)
    };
    scale_pow2_q(Binary128Interval::new(exp_lo.lo, exp_hi.hi), k)
}

/// Outward [`Binary128Interval`] enclosure of `exp` over a [`Binary128Interval`].
#[inline]
fn exp_q_interval(iv: Binary128Interval) -> Binary128Interval {
    let lo = exp_q_point(iv.lo);
    if iv.lo == iv.hi {
        return lo;
    }
    let hi = exp_q_point(iv.hi);
    Binary128Interval::new(lo.lo, hi.hi)
}

/// Outward binary64 enclosure of `expm1(x)` for a single non-NaN `x`.
fn expm1_point_f64(x: f64) -> Interval {
    if x == 0.0 {
        return Interval::point(0.0);
    }
    if x == f64::NEG_INFINITY {
        return Interval::point(-1.0);
    }
    if x == f64::INFINITY {
        return Interval::point(f64::INFINITY);
    }
    if x <= -60.0 {
        return Interval::new(-1.0, (-1.0_f64).next_up());
    }
    if x >= 710.0 {
        return Interval::new(f64::MAX, f64::INFINITY);
    }
    let ax = x.abs();
    const TINY_EXPM1: f64 = f64::from_bits((1023 - 60) << 52);
    if ax < TINY_EXPM1 {
        // For 0 < |x| < 2^-60, expm1(x) = x + x^2/2 + ... > x and x^2/2 << ulp(x).
        return Interval::new(x, x.next_up());
    }
    let xq = Binary128::from_f64(x);
    if ax <= 0.35 {
        return expm1_small_q(xq).to_f64_interval();
    }
    (exp_q_point(xq) - Binary128Interval::ONE).to_f64_interval()
}

/// Outward binary64 enclosure of `ln(1 + x)` for a single `x >= -1.0`.
fn ln_1p_point_f64(x: f64) -> Interval {
    if x == -1.0 {
        return Interval::point(f64::NEG_INFINITY);
    }
    if x == 0.0 {
        return Interval::point(0.0);
    }
    if x == f64::INFINITY {
        return Interval::point(f64::INFINITY);
    }
    let ax = x.abs();
    const TINY_LN1P: f64 = f64::from_bits((1023 - 60) << 52);
    if ax < TINY_LN1P {
        // Strict concavity: ln(1 + x) < x for all x != 0, and x - ln(1+x) < x^2 << ulp_down(x).
        return Interval::new(x.next_down(), x);
    }
    const SMALL_LN1P: f64 = f64::from_bits((1023 - 25) << 52);
    if ax < SMALL_LN1P {
        let x_iv = Binary128Interval::from_f64(x);
        let mut pow = x_iv;
        let mut sum = x_iv;
        for k in 2u64..=6 {
            pow = pow * x_iv;
            let term = pow / Binary128Interval::from_u64(k);
            sum = if k % 2 == 0 { sum - term } else { sum + term };
        }
        let ax_iv = Binary128Interval::from_f64(ax);
        let next_abs = (Binary128Interval::point(pow.lo.abs().max(pow.hi.abs())) * ax_iv)
            / (Binary128Interval::from_u64(7) * (Binary128Interval::ONE - ax_iv));
        let tail_hi = next_abs.hi;
        return Binary128Interval::new(sum.lo.sub_down(tail_hi), sum.hi.add_up(tail_hi))
            .to_f64_interval();
    }
    let y = Binary128Interval::ONE + Binary128Interval::from_f64(x);
    match y.ln() {
        Some(iv) => iv.to_f64_interval(),
        None => Interval::point(f64::NAN),
    }
}

/// Outward [`Binary128Interval`] enclosure of `atan(t)` for `0 <= t <= 0.12`.
///
/// Alternating series with `N = 20` terms (`t^1 .. -t^39/39`); the exact
/// remainder lies strictly in `[0, t^41 / 41]`.
fn atan_tiny_nonneg_q(t: Binary128) -> Binary128Interval {
    if t.is_zero() {
        return Binary128Interval::ZERO;
    }
    let t_iv = Binary128Interval::point(t);
    let t2 = t_iv.pmul(t_iv);
    let mut pow = t_iv;
    let mut sum = t_iv;
    const N: u64 = 20;
    for k in 1..N {
        pow = pow.pmul(t2);
        let term = pow.pdiv(Binary128Interval::from_u64(2 * k + 1));
        sum = if k % 2 == 1 { sum - term } else { sum + term };
    }
    let next_pow = pow.pmul(t2);
    let tail_hi = next_pow.pdiv(Binary128Interval::from_u64(2 * N + 1)).hi;
    // Last included term (k = 19) is negative, so true remainder is in [0, tail_hi].
    Binary128Interval::new(sum.lo, sum.hi.add_up(tail_hi))
}

/// Outward [`Binary128Interval`] enclosure of `atan(x)` for `0 <= x <= 1`.
///
/// Uses three exact half-angle reductions `t -> t / (1 + sqrt(1 + t^2))`
/// reducing `[0, 1]` into `[0, tan(pi/32)] subset [0, 0.0985]`.
fn atan_unit_nonneg_q(x: Binary128) -> Binary128Interval {
    if x.is_zero() {
        return Binary128Interval::ZERO;
    }
    let mut t = Binary128Interval::point(x);
    for _ in 0..3 {
        let denom = Binary128Interval::ONE + (Binary128Interval::ONE + t.pmul(t)).sqrt();
        t = t.pdiv(denom);
    }
    // `atan` is strictly increasing: evaluate at endpoints separately.
    let lo = atan_tiny_nonneg_q(t.lo).lo;
    let hi = atan_tiny_nonneg_q(t.hi).hi;
    scale_pow2_q(Binary128Interval::new(lo, hi), 3)
}

/// Outward binary64 enclosure of `atan(x)` for any non-NaN `x >= 0`.
fn atan_nonneg_f64(x: f64) -> Interval {
    if x == 0.0 {
        return Interval::point(0.0);
    }
    let half_pi = scale_pow2_q(Binary128Interval::PI, -1);
    if x == f64::INFINITY {
        return half_pi.to_f64_interval();
    }
    const TINY_ATAN: f64 = f64::from_bits((1023 - 60) << 52);
    if x < TINY_ATAN {
        return Interval::new(x.next_down(), x);
    }
    let xq = Binary128::from_f64(x);
    if x <= 1.0 {
        return atan_unit_nonneg_q(xq).to_f64_interval();
    }
    let inv = Binary128Interval::ONE.pdiv(Binary128Interval::point(xq));
    let atan_inv =
        Binary128Interval::new(atan_unit_nonneg_q(inv.lo).lo, atan_unit_nonneg_q(inv.hi).hi);
    (half_pi - atan_inv).to_f64_interval()
}

/// Outward [`Binary128Interval`] enclosure of `sinh(x)` for `0 <= x <= 0.5`.
///
/// Strictly positive odd Taylor series `sum_{k=0}^{16} x^{2k+1} / (2k+1)!`
/// with exact geometric tail bound.
fn sinh_small_nonneg_q(x: Binary128) -> Binary128Interval {
    if x.is_zero() {
        return Binary128Interval::ZERO;
    }
    let x_iv = Binary128Interval::point(x);
    let x2 = x_iv.pmul(x_iv);
    let mut term = x_iv;
    let mut sum = x_iv;
    const TERMS: u64 = 17;
    for k in 1..TERMS {
        let denom = Binary128Interval::from_u64((2 * k) * (2 * k + 1));
        term = term.pmul(x2).pdiv(denom);
        sum = sum + term;
    }
    let next_denom = Binary128Interval::from_u64((2 * TERMS) * (2 * TERMS + 1));
    let ratio = x2.pdiv(next_denom);
    let tail_hi = term.pmul(ratio).pdiv(Binary128Interval::ONE - ratio).hi;
    Binary128Interval::new(sum.lo, sum.hi.add_up(tail_hi))
}

/// Outward binary64 enclosure of `sinh(x)` for any non-NaN `x >= 0`.
fn sinh_nonneg_f64(x: f64) -> Interval {
    if x == 0.0 {
        return Interval::point(0.0);
    }
    if x == f64::INFINITY {
        return Interval::point(f64::INFINITY);
    }
    if x >= 711.0 {
        return Interval::new(f64::MAX, f64::INFINITY);
    }
    const TINY_SINH: f64 = f64::from_bits((1023 - 60) << 52);
    if x < TINY_SINH {
        return Interval::new(x, x.next_up());
    }
    let xq = Binary128::from_f64(x);
    if x <= 0.5 {
        return sinh_small_nonneg_q(xq).to_f64_interval();
    }
    let e = exp_q_point(xq);
    let inv_e = Binary128Interval::ONE.pdiv(e);
    scale_pow2_q(e - inv_e, -1).to_f64_interval()
}

/// Outward binary64 enclosure of `cosh(x)` for any non-NaN `x >= 0`.
fn cosh_nonneg_f64(x: f64) -> Interval {
    if x == 0.0 {
        return Interval::point(1.0);
    }
    if x == f64::INFINITY {
        return Interval::point(f64::INFINITY);
    }
    if x >= 711.0 {
        return Interval::new(f64::MAX, f64::INFINITY);
    }
    const TINY_COSH: f64 = f64::from_bits((1023 - 30) << 52);
    if x < TINY_COSH {
        return Interval::new(1.0, 1.0_f64.next_up());
    }
    let e = exp_q_point(Binary128::from_f64(x));
    let inv_e = Binary128Interval::ONE.pdiv(e);
    let iv = scale_pow2_q(e + inv_e, -1).to_f64_interval();
    Interval::new(iv.lo.max(1.0), iv.hi)
}

/// Outward binary64 enclosure of `tanh(x)` for any non-NaN `x >= 0`.
fn tanh_nonneg_f64(x: f64) -> Interval {
    if x == 0.0 {
        return Interval::point(0.0);
    }
    if x == f64::INFINITY {
        return Interval::point(1.0);
    }
    if x >= 22.0 {
        return Interval::new(1.0_f64.next_down(), 1.0);
    }
    const TINY_TANH: f64 = f64::from_bits((1023 - 60) << 52);
    if x < TINY_TANH {
        return Interval::new(x.next_down(), x);
    }
    let xq = Binary128::from_f64(x);
    let res = if x <= 0.5 {
        let s = sinh_small_nonneg_q(xq);
        let e = exp_q_point(xq);
        let c = scale_pow2_q(e + Binary128Interval::ONE.pdiv(e), -1);
        s.pdiv(c)
    } else {
        let e2 = exp_q_point(xq.add(xq));
        (e2 - Binary128Interval::ONE).pdiv(e2 + Binary128Interval::ONE)
    };
    let iv = res.to_f64_interval();
    Interval::new(iv.lo.max(0.0), iv.hi.min(1.0))
}

/// Outward [`Binary128Interval`] enclosure of `erf(x)` for `0 <= x <= 6.5`.
///
/// Uses the strictly positive Kummer confluent hypergeometric expansion
/// `erf(x) = (2 / sqrt(pi)) * x * exp(-x^2) * sum_{k>=0} (2 x^2)^k / (2k + 1)!!`,
/// which has zero alternating cancellation and a monotone geometric tail bound.
fn erf_nonneg_q(x: Binary128) -> Binary128Interval {
    if x.is_zero() {
        return Binary128Interval::ZERO;
    }
    let x_iv = Binary128Interval::point(x);
    let x2 = x_iv.pmul(x_iv);
    let u = scale_pow2_q(x2, 1); // 2 x^2
    let mut term = Binary128Interval::ONE;
    let mut sum = Binary128Interval::ONE;
    let two_u_hi = u.hi.add_up(u.hi);
    let tol_scale = Binary128::from_bits(0, ((16_383i32 - 122) as u64) << 48); // 2^-122
    let mut k = 1u64;
    loop {
        term = term.pmul(u).pdiv(Binary128Interval::from_u64(2 * k + 1));
        sum = sum + term;
        let next_odd = 2 * k + 3;
        if Binary128::from_u64(next_odd).gt(two_u_hi) && term.hi.le(sum.lo.mul_down(tol_scale)) {
            let ratio = u.pdiv(Binary128Interval::from_u64(next_odd));
            let tail_hi = term.pmul(ratio).pdiv(Binary128Interval::ONE - ratio).hi;
            sum = Binary128Interval::new(sum.lo, sum.hi.add_up(tail_hi));
            break;
        }
        k += 1;
    }
    let neg_x2 = x2.negate();
    let exp_neg_x2 = exp_q_interval(neg_x2);
    let pref = scale_pow2_q(Binary128Interval::INV_SQRT_PI, 1).pmul(x_iv);
    let raw = pref.pmul(exp_neg_x2).pmul(sum);
    Binary128Interval::new(raw.lo, raw.hi.min(Binary128::ONE))
}

/// Outward [`Binary128Interval`] enclosure of `erfcx(x)` for finite `x >= 3.0`
/// via Laplace's strictly alternating Stieltjes continued fraction:
/// `C_{2m}(x) < sqrt(pi) * erfcx(x) < C_{2m+1}(x)`.
fn erfcx_gt3_q(x: Binary128) -> Binary128Interval {
    let x_iv = Binary128Interval::point(x);
    let eval_cf = |depth: u64| -> Binary128Interval {
        let mut d = x_iv;
        for k in (1..depth).rev() {
            let half_k = scale_pow2_q(Binary128Interval::from_u64(k), -1);
            d = x_iv + half_k.pdiv(d);
        }
        Binary128Interval::ONE.pdiv(d)
    };
    let tol_scale = Binary128::from_bits(0, ((16_383i32 - 96) as u64) << 48); // 2^-96
    let mut m = if x.gt(Binary128::from_f64(100.0)) {
        4u64
    } else if x.gt(Binary128::from_f64(15.0)) {
        12u64
    } else if x.gt(Binary128::from_f64(6.0)) {
        32u64
    } else {
        72u64
    };
    loop {
        let even_lo = eval_cf(2 * m).lo;
        let odd_hi = eval_cf(2 * m + 1).hi;
        let bracket = Binary128Interval::new(even_lo, odd_hi);
        if odd_hi.sub_up(even_lo).le(even_lo.mul_down(tol_scale)) || m >= 256 {
            return bracket.pmul(Binary128Interval::INV_SQRT_PI);
        }
        m *= 2;
    }
}

/// Outward binary64 enclosure of `erf(x)` for any non-NaN `x >= 0`.
fn erf_nonneg_f64(x: f64) -> Interval {
    if x == 0.0 {
        return Interval::point(0.0);
    }
    if x == f64::INFINITY {
        return Interval::point(1.0);
    }
    if x >= 6.5 {
        return Interval::new(1.0_f64.next_down(), 1.0);
    }
    let iv = erf_nonneg_q(Binary128::from_f64(x)).to_f64_interval();
    Interval::new(iv.lo.max(0.0), iv.hi.min(1.0))
}

/// Outward binary64 enclosure of `erfc(x)` for any non-NaN `x`.
fn erfc_point_f64(x: f64) -> Interval {
    if x == f64::NEG_INFINITY {
        return Interval::point(2.0);
    }
    if x == f64::INFINITY {
        return Interval::point(0.0);
    }
    if x == 0.0 {
        return Interval::point(1.0);
    }
    if x <= -6.5 {
        return Interval::new(2.0_f64.next_down(), 2.0);
    }
    if x < 0.0 {
        let iv = (Binary128Interval::ONE + erf_nonneg_q(Binary128::from_f64(-x))).to_f64_interval();
        return Interval::new(iv.lo.max(1.0), iv.hi.min(2.0));
    }
    if x <= 3.0 {
        let iv = (Binary128Interval::ONE - erf_nonneg_q(Binary128::from_f64(x))).to_f64_interval();
        return Interval::new(iv.lo.max(0.0), iv.hi.min(1.0));
    }
    if x >= 27.3 {
        return Interval::new(0.0, f64::from_bits(1));
    }
    let xq = Binary128::from_f64(x);
    let x2 = Binary128Interval::point(xq).pmul(Binary128Interval::point(xq));
    let iv = exp_q_interval(x2.negate())
        .pmul(erfcx_gt3_q(xq))
        .to_f64_interval();
    Interval::new(iv.lo.max(0.0), iv.hi.min(1.0))
}

/// Outward binary64 enclosure of `erfcx(x)` for any non-NaN `x`.
fn erfcx_point_f64(x: f64) -> Interval {
    if x == f64::NEG_INFINITY {
        return Interval::point(f64::INFINITY);
    }
    if x == f64::INFINITY {
        return Interval::point(0.0);
    }
    if x == 0.0 {
        return Interval::point(1.0);
    }
    if x <= -26.7 {
        return Interval::new(f64::MAX, f64::INFINITY);
    }
    let xq = Binary128::from_f64(x);
    if x < 0.0 {
        let axq = Binary128::from_f64(-x);
        let x2 = Binary128Interval::point(axq).pmul(Binary128Interval::point(axq));
        let factor = if -x >= 6.5 {
            Binary128Interval::new(Binary128::TWO.next_down(), Binary128::TWO)
        } else {
            Binary128Interval::ONE + erf_nonneg_q(axq)
        };
        return exp_q_interval(x2).pmul(factor).to_f64_interval();
    }
    if x <= 3.0 {
        let x2 = Binary128Interval::point(xq).pmul(Binary128Interval::point(xq));
        let erfc_q = Binary128Interval::ONE - erf_nonneg_q(xq);
        let iv = exp_q_interval(x2).pmul(erfc_q).to_f64_interval();
        return Interval::new(iv.lo.max(0.0), iv.hi);
    }
    let iv = erfcx_gt3_q(xq).to_f64_interval();
    Interval::new(iv.lo.max(0.0), iv.hi)
}

/// Exact Payne-Hanek quarter-turn reduction for positive finite `ax >= 2^30`.
///
/// Returns `(quad_mod4, frac_q)` where `ax / (pi / 2) === quad_mod4 + frac_q (mod 4)`
/// and `frac_q` is an outward [`Binary128Interval`] inside `[-0.5, 0.5 + 2^-136]`.
fn distant_quarter_turns_q(ax: f64) -> (u8, Binary128Interval) {
    let bits = ax.to_bits();
    let m = (bits & 0x000f_ffff_ffff_ffff) | 0x0010_0000_0000_0000;
    let e = (bits >> 52) as i32 - 1075;
    let first = (e + 63) as usize;
    let digits = |word: usize| {
        let pair = [
            crate::circular::FRAC_1_PI_BITS[word],
            crate::circular::FRAC_1_PI_BITS[word + 1],
        ]
        .map(u128::from);
        (((pair[0] << 64) | pair[1]) >> (64 - first % 64)) as u64
    };
    let f = [0, 1, 2].map(|i| digits(first / 64 + i));
    let low = u128::from(m) * u128::from(f[2]);
    let middle = u128::from(m) * u128::from(f[1]) + (low >> 64);
    let top = (u128::from(m.wrapping_mul(f[0])) << 64).wrapping_add(middle);
    let bottom = low as u64;

    let mut q = ((top >> 126) & 3) as u8;
    let rem_top = top & ((1u128 << 126) - 1);
    let hi64 = (rem_top >> 64) as u64;
    let lo64 = rem_top as u64;

    let t_hi = scale_pow2_q(Binary128Interval::from_u64(hi64), -62);
    let t_lo = scale_pow2_q(Binary128Interval::from_u64(lo64), -126);
    let t_bot = scale_pow2_q(Binary128Interval::from_u64(bottom), -190);
    let tail_hi = scale_pow2_q(Binary128Interval::from_u64(m), -190).hi;
    let mut frac = (t_hi + t_lo + t_bot) + Binary128Interval::new(Binary128::ZERO, tail_hi);

    if frac.lo.ge(Binary128::from_f64(0.5)) {
        q = (q + 1) & 3;
        frac = frac - Binary128Interval::ONE;
    }
    (q, frac)
}

/// Reduce any finite `x` into `(quad_mod4, r_rad)` with `x === quad_mod4 * (pi/2) + r_rad (mod 2*pi)`
/// and `|r_rad| <= pi / 4 + 1e-10`.
fn reduce_angle_q(x: f64) -> (u8, Binary128Interval) {
    let half_pi = scale_pow2_q(Binary128Interval::PI, -1);
    const PAYNE_THRESHOLD: f64 = 1_073_741_824.0; // 2^30
    if x.abs() <= PAYNE_THRESHOLD {
        let xq = Binary128Interval::from_f64(x);
        let q_iv = xq / half_pi;
        let k = nearest_i64_q(q_iv.lo);
        let r = xq - Binary128Interval::from_i64(k) * half_pi;
        (k.rem_euclid(4) as u8, r)
    } else if x > 0.0 {
        let (q, frac) = distant_quarter_turns_q(x);
        (q, frac * half_pi)
    } else {
        let (q, frac) = distant_quarter_turns_q(-x);
        let neg_q = (4 - q) & 3;
        (neg_q, frac.negate() * half_pi)
    }
}

/// Outward [`Binary128Interval`] enclosure of `sin(r)` for `|r| <= 0.85`.
fn sin_reduced_q(r: Binary128Interval) -> Binary128Interval {
    let r2 = r * r;
    let mut pow = r;
    let mut sum = r;
    const TERMS: u64 = 18;
    for k in 1..TERMS {
        pow = (pow * r2) / Binary128Interval::from_u64((2 * k) * (2 * k + 1));
        sum = if k % 2 == 1 { sum - pow } else { sum + pow };
    }
    let rmax = r.lo.abs().max(r.hi.abs());
    let next_abs = Binary128Interval::point(pow.lo.abs().max(pow.hi.abs()))
        .pmul(Binary128Interval::point(rmax).pmul(Binary128Interval::point(rmax)))
        .pdiv(Binary128Interval::from_u64((2 * TERMS) * (2 * TERMS + 1)));
    let tail_hi = next_abs.hi;
    let lo = sum.lo.sub_down(tail_hi).max(Binary128::ONE.neg());
    let hi = sum.hi.add_up(tail_hi).min(Binary128::ONE);
    Binary128Interval::new(lo, hi)
}

/// Outward [`Binary128Interval`] enclosure of `cos(r)` for `|r| <= 0.85`.
fn cos_reduced_q(r: Binary128Interval) -> Binary128Interval {
    let r2 = r * r;
    let mut pow = Binary128Interval::ONE;
    let mut sum = Binary128Interval::ONE;
    const TERMS: u64 = 18;
    for k in 1..TERMS {
        pow = (pow * r2) / Binary128Interval::from_u64((2 * k - 1) * (2 * k));
        sum = if k % 2 == 1 { sum - pow } else { sum + pow };
    }
    let rmax = r.lo.abs().max(r.hi.abs());
    let next_abs = Binary128Interval::point(pow.lo.abs().max(pow.hi.abs()))
        .pmul(Binary128Interval::point(rmax).pmul(Binary128Interval::point(rmax)))
        .pdiv(Binary128Interval::from_u64((2 * TERMS - 1) * (2 * TERMS)));
    let tail_hi = next_abs.hi;
    let lo = sum.lo.sub_down(tail_hi).max(Binary128::ONE.neg());
    let hi = sum.hi.add_up(tail_hi).min(Binary128::ONE);
    Binary128Interval::new(lo, hi)
}

/// Outward `(sin(x), cos(x))` in [`Binary128Interval`] for any finite `x`.
fn sincos_point_q(x: f64) -> (Binary128Interval, Binary128Interval) {
    if x == 0.0 {
        return (Binary128Interval::ZERO, Binary128Interval::ONE);
    }
    let (quad, r) = reduce_angle_q(x);
    let s = sin_reduced_q(r);
    let c = cos_reduced_q(r);
    match quad & 3 {
        0 => (s, c),
        1 => (c, s.negate()),
        2 => (s.negate(), c.negate()),
        _ => (c.negate(), s),
    }
}

/// Outward binary64 `sin(x)` for a single finite `x`.
fn sin_point_f64(x: f64) -> Interval {
    if x == 0.0 {
        return Interval::point(0.0);
    }
    const TINY_TRIG: f64 = f64::from_bits((1023 - 60) << 52);
    if x.abs() < TINY_TRIG {
        return if x > 0.0 {
            Interval::new(x.next_down(), x)
        } else {
            Interval::new(x, x.next_up())
        };
    }
    let iv = sincos_point_q(x).0.to_f64_interval();
    Interval::new(iv.lo.max(-1.0), iv.hi.min(1.0))
}

/// Outward binary64 `cos(x)` for a single finite `x`.
fn cos_point_f64(x: f64) -> Interval {
    if x == 0.0 {
        return Interval::point(1.0);
    }
    const TINY_COS: f64 = f64::from_bits((1023 - 30) << 52);
    if x.abs() < TINY_COS {
        return Interval::new(1.0_f64.next_down(), 1.0);
    }
    let iv = sincos_point_q(x).1.to_f64_interval();
    Interval::new(iv.lo.max(-1.0), iv.hi.min(1.0))
}

/// Outward binary64 `tan(x)` for a single finite `x`.
fn tan_point_f64(x: f64) -> Interval {
    if x == 0.0 {
        return Interval::point(0.0);
    }
    const TINY_TRIG: f64 = f64::from_bits((1023 - 60) << 52);
    if x.abs() < TINY_TRIG {
        return if x > 0.0 {
            Interval::new(x, x.next_up())
        } else {
            Interval::new(x.next_down(), x)
        };
    }
    let (s, c) = sincos_point_q(x);
    if c.lo.le(Binary128::ZERO) && c.hi.ge(Binary128::ZERO) {
        return Interval::new(f64::NEG_INFINITY, f64::INFINITY);
    }
    (s / c).to_f64_interval()
}

/// Bitmask of quarter-turn residues `m mod 4` (`bit k` set iff some integer
/// `m` with `m === k (mod 4)` satisfies `m * pi/2 in [a, b]`), given finite
/// `a < b` with `b - a < 2 * pi`.
fn crossed_quarter_turns_mask(a: f64, b: f64) -> u8 {
    let half_pi = scale_pow2_q(Binary128Interval::PI, -1);
    const PAYNE_THRESHOLD: f64 = 1_073_741_824.0; // 2^30
    let (m_lo, m_hi) = if a.abs() <= PAYNE_THRESHOLD && b.abs() <= PAYNE_THRESHOLD {
        let qa = Binary128Interval::from_f64(a) / half_pi;
        let qb = Binary128Interval::from_f64(b) / half_pi;
        (ceil_i64_q(qa.lo), floor_i64_q(qb.hi))
    } else if a > 0.0 {
        // Sterbenz exactness: 0 < b - a < 2*pi and a > 2^30.
        let (qa, fa) = distant_quarter_turns_q(a);
        let q_start = Binary128Interval::from_i64(i64::from(qa)) + fa;
        let dq = (Binary128Interval::from_f64(b) - Binary128Interval::from_f64(a)) / half_pi;
        let q_end = q_start + dq;
        (ceil_i64_q(q_start.lo), floor_i64_q(q_end.hi))
    } else {
        // b < 0 since b - a < 2*pi and |a| > 2^30: reflect [-b, -a].
        let (qb, fb) = distant_quarter_turns_q(-b);
        let q_start = Binary128Interval::from_i64(i64::from(qb)) + fb;
        let dq = (Binary128Interval::from_f64(b) - Binary128Interval::from_f64(a)) / half_pi;
        let q_end = q_start + dq;
        // Negating `m` maps residue `r` to `(4 - r) mod 4`.
        let r_lo = ceil_i64_q(q_start.lo);
        let r_hi = floor_i64_q(q_end.hi);
        (-r_hi, -r_lo)
    };
    let mut mask = 0u8;
    let mut m = m_lo;
    while m <= m_hi && mask != 0x0f {
        mask |= 1u8 << (m.rem_euclid(4) as u8);
        m += 1;
    }
    mask
}

/// Returns `Some(is_odd)` if `x` is a finite exact integer, or `None` otherwise.
#[inline]
fn exact_integer_parity(x: f64) -> Option<bool> {
    if !x.is_finite() {
        return None;
    }
    if x == 0.0 {
        return Some(false);
    }
    let ax = x.abs();
    const TWO53: f64 = (1u64 << 53) as f64;
    if ax >= TWO53 {
        return Some(false);
    }
    if ax < 1.0 {
        return None;
    }
    let n = ax as u64;
    if (n as f64) == ax {
        Some((n & 1) == 1)
    } else {
        None
    }
}

/// Outward binary64 enclosure of `x^y` for a single point `(x, y)` with `x > 0`.
fn pow_pos_point_f64(x: f64, y: f64) -> Interval {
    if x == 1.0 || y == 0.0 {
        return Interval::point(1.0);
    }
    if x == f64::INFINITY {
        return if y > 0.0 {
            Interval::point(f64::INFINITY)
        } else {
            Interval::point(0.0)
        };
    }
    if y == f64::INFINITY {
        return if x > 1.0 {
            Interval::point(f64::INFINITY)
        } else {
            Interval::point(0.0)
        };
    }
    if y == f64::NEG_INFINITY {
        return if x > 1.0 {
            Interval::point(0.0)
        } else {
            Interval::point(f64::INFINITY)
        };
    }
    if y == 1.0 {
        return Interval::point(x);
    }
    if y == 2.0 {
        let xq = Binary128Interval::from_f64(x);
        return xq.pmul(xq).to_f64_interval();
    }
    if y == 0.5 {
        return Binary128Interval::from_f64(x).sqrt().to_f64_interval();
    }
    if y == -1.0 {
        return Binary128Interval::ONE
            .pdiv(Binary128Interval::from_f64(x))
            .to_f64_interval();
    }
    let Some(ln_x) = Binary128Interval::from_f64(x).ln() else {
        return Interval::point(f64::NAN);
    };
    let z = Binary128Interval::from_f64(y) * ln_x;
    exp_q_interval(z).to_f64_interval()
}

/// Outward binary64 enclosure of `x^y` over strictly positive `[a, b]` and `[c, d]`.
fn pow_positive_base(base: Interval, exp: Interval) -> Interval {
    let corners = [
        pow_pos_point_f64(base.lo, exp.lo),
        pow_pos_point_f64(base.lo, exp.hi),
        pow_pos_point_f64(base.hi, exp.lo),
        pow_pos_point_f64(base.hi, exp.hi),
    ];
    let mut lo = corners[0].lo;
    let mut hi = corners[0].hi;
    for iv in &corners[1..] {
        if iv.lo.is_nan() || iv.hi.is_nan() {
            return Interval::point(f64::NAN);
        }
        if iv.lo < lo {
            lo = iv.lo;
        }
        if iv.hi > hi {
            hi = iv.hi;
        }
    }
    Interval::new(lo, hi)
}

impl Interval {
    /// Enclose the natural logarithm over a nonnegative interval.
    ///
    /// A zero endpoint maps to negative infinity. A negative input, a NaN,
    /// or reversed bounds give two NaNs. Independent of host rounding mode.
    #[must_use]
    pub fn ln(self) -> Self {
        if !(0.0 <= self.lo && self.lo <= self.hi) {
            return Self::point(f64::NAN);
        }
        Self {
            lo: ln_bound::<false>(self.lo),
            hi: ln_bound::<true>(self.hi),
        }
    }

    /// Enclose the base-2 logarithm over a nonnegative interval.
    ///
    /// Exact powers of two yield degenerate point intervals `[k, k]`.
    /// A zero endpoint maps to negative infinity; negative, NaN, or reversed
    /// bounds yield two NaNs.
    #[must_use]
    pub fn log2(self) -> Self {
        if !(0.0 <= self.lo && self.lo <= self.hi) {
            return Self::point(f64::NAN);
        }
        Self {
            lo: log2_bound::<false>(self.lo),
            hi: log2_bound::<true>(self.hi),
        }
    }

    /// Enclose the base-10 logarithm over a nonnegative interval.
    ///
    /// Exact binary64 powers of ten (`1` through `1e22`) yield degenerate
    /// point intervals `[k, k]`. A zero endpoint maps to negative infinity;
    /// negative, NaN, or reversed bounds yield two NaNs.
    #[must_use]
    pub fn log10(self) -> Self {
        if !(0.0 <= self.lo && self.lo <= self.hi) {
            return Self::point(f64::NAN);
        }
        Self {
            lo: log10_bound::<false>(self.lo),
            hi: log10_bound::<true>(self.hi),
        }
    }

    /// Enclose the exponential using 128-bit integer range reduction and series
    /// evaluation with an explicit outward remainder bound.
    ///
    /// A finite result outside binary64 range lies between zero and the
    /// least subnormal, or between the largest finite value and infinity.
    /// A NaN or reversed bounds give two NaNs. Independent of host rounding mode.
    #[must_use]
    pub fn exp(self) -> Self {
        if self.lo.is_nan() || self.hi.is_nan() || self.lo > self.hi {
            return Self::point(f64::NAN);
        }
        Self {
            lo: exp_bound::<false>(self.lo),
            hi: exp_bound::<true>(self.hi),
        }
    }

    /// Enclose `exp(x) - 1` without cancellation near zero.
    ///
    /// Independent of host rounding mode. Returns `[NaN, NaN]` on NaN or
    /// reversed bounds.
    #[must_use]
    pub fn expm1(self) -> Self {
        if self.lo.is_nan() || self.hi.is_nan() || self.lo > self.hi {
            return Self::point(f64::NAN);
        }
        let lo_iv = expm1_point_f64(self.lo);
        if self.lo == self.hi {
            return lo_iv;
        }
        let hi_iv = expm1_point_f64(self.hi);
        Self::new(lo_iv.lo, hi_iv.hi)
    }

    /// Enclose `ln(1 + x)` over `[-1, +inf]` without cancellation near zero.
    ///
    /// Returns `[NaN, NaN]` on NaN, reversed bounds, or `lo < -1.0`.
    #[must_use]
    pub fn ln_1p(self) -> Self {
        if !(-1.0 <= self.lo && self.lo <= self.hi) {
            return Self::point(f64::NAN);
        }
        let lo_iv = ln_1p_point_f64(self.lo);
        if self.lo == self.hi {
            return lo_iv;
        }
        let hi_iv = ln_1p_point_f64(self.hi);
        Self::new(lo_iv.lo, hi_iv.hi)
    }

    /// Enclose `atan(x)` over `[-inf, +inf]` with directed binary128 range
    /// reduction and an alternating remainder bracket.
    #[must_use]
    pub fn atan(self) -> Self {
        if self.lo.is_nan() || self.hi.is_nan() || self.lo > self.hi {
            return Self::point(f64::NAN);
        }
        let eval = |x: f64| -> Self {
            if x < 0.0 {
                let pos = atan_nonneg_f64(-x);
                Self::new(-pos.hi, -pos.lo)
            } else {
                atan_nonneg_f64(x)
            }
        };
        let lo_iv = eval(self.lo);
        if self.lo == self.hi {
            return lo_iv;
        }
        let hi_iv = eval(self.hi);
        Self::new(lo_iv.lo, hi_iv.hi)
    }

    /// Enclose `sinh(x)` over `[-inf, +inf]`.
    #[must_use]
    pub fn sinh(self) -> Self {
        if self.lo.is_nan() || self.hi.is_nan() || self.lo > self.hi {
            return Self::point(f64::NAN);
        }
        let eval = |x: f64| -> Self {
            if x < 0.0 {
                let pos = sinh_nonneg_f64(-x);
                Self::new(-pos.hi, -pos.lo)
            } else {
                sinh_nonneg_f64(x)
            }
        };
        let lo_iv = eval(self.lo);
        if self.lo == self.hi {
            return lo_iv;
        }
        let hi_iv = eval(self.hi);
        Self::new(lo_iv.lo, hi_iv.hi)
    }

    /// Enclose `cosh(x)` over `[-inf, +inf]`, capturing the global minimum `1`
    /// whenever the interval contains zero.
    #[must_use]
    pub fn cosh(self) -> Self {
        if self.lo.is_nan() || self.hi.is_nan() || self.lo > self.hi {
            return Self::point(f64::NAN);
        }
        if self.lo <= 0.0 && self.hi >= 0.0 {
            let max_abs = self.lo.abs().max(self.hi.abs());
            return Self::new(1.0, cosh_nonneg_f64(max_abs).hi);
        }
        if self.lo > 0.0 {
            let lo_iv = cosh_nonneg_f64(self.lo);
            if self.lo == self.hi {
                return lo_iv;
            }
            return Self::new(lo_iv.lo, cosh_nonneg_f64(self.hi).hi);
        }
        let lo_iv = cosh_nonneg_f64(-self.hi);
        if self.lo == self.hi {
            return lo_iv;
        }
        Self::new(lo_iv.lo, cosh_nonneg_f64(-self.lo).hi)
    }

    /// Enclose `tanh(x)` over `[-inf, +inf]`.
    #[must_use]
    pub fn tanh(self) -> Self {
        if self.lo.is_nan() || self.hi.is_nan() || self.lo > self.hi {
            return Self::point(f64::NAN);
        }
        let eval = |x: f64| -> Self {
            if x < 0.0 {
                let pos = tanh_nonneg_f64(-x);
                Self::new(-pos.hi, -pos.lo)
            } else {
                tanh_nonneg_f64(x)
            }
        };
        let lo_iv = eval(self.lo);
        if self.lo == self.hi {
            return lo_iv;
        }
        let hi_iv = eval(self.hi);
        Self::new(lo_iv.lo, hi_iv.hi)
    }

    /// Enclose the Gauss error function `erf(x)` over `[-inf, +inf]`.
    #[must_use]
    pub fn erf(self) -> Self {
        if self.lo.is_nan() || self.hi.is_nan() || self.lo > self.hi {
            return Self::point(f64::NAN);
        }
        let eval = |x: f64| -> Self {
            if x < 0.0 {
                let pos = erf_nonneg_f64(-x);
                Self::new(-pos.hi, -pos.lo)
            } else {
                erf_nonneg_f64(x)
            }
        };
        let lo_iv = eval(self.lo);
        if self.lo == self.hi {
            return lo_iv;
        }
        let hi_iv = eval(self.hi);
        Self::new(lo_iv.lo, hi_iv.hi)
    }

    /// Enclose the complementary error function `erfc(x) = 1 - erf(x)` over
    /// `[-inf, +inf]`.
    #[must_use]
    pub fn erfc(self) -> Self {
        if self.lo.is_nan() || self.hi.is_nan() || self.lo > self.hi {
            return Self::point(f64::NAN);
        }
        // Strictly decreasing on [-inf, +inf].
        let hi_iv = erfc_point_f64(self.lo);
        if self.lo == self.hi {
            return hi_iv;
        }
        let lo_iv = erfc_point_f64(self.hi);
        Self::new(lo_iv.lo, hi_iv.hi)
    }

    /// Enclose the scaled complementary error function `erfcx(x) = exp(x^2) erfc(x)`
    /// over `[-inf, +inf]`.
    #[must_use]
    pub fn erfcx(self) -> Self {
        if self.lo.is_nan() || self.hi.is_nan() || self.lo > self.hi {
            return Self::point(f64::NAN);
        }
        // Strictly decreasing on [-inf, +inf].
        let hi_iv = erfcx_point_f64(self.lo);
        if self.lo == self.hi {
            return hi_iv;
        }
        let lo_iv = erfcx_point_f64(self.hi);
        Self::new(lo_iv.lo, hi_iv.hi)
    }

    /// Enclose `sin(x)` over any real interval, including interior extrema
    /// `+/-1` at odd multiples of `pi / 2` and exact Payne-Hanek reduction
    /// across the full binary64 range.
    #[must_use]
    pub fn sin(self) -> Self {
        if self.lo.is_nan() || self.hi.is_nan() || self.lo > self.hi {
            return Self::point(f64::NAN);
        }
        if !self.lo.is_finite() || !self.hi.is_finite() {
            return Self::new(-1.0, 1.0);
        }
        if self.lo == self.hi {
            return sin_point_f64(self.lo);
        }
        let width_up = Binary128::from_f64(self.hi).sub_up(Binary128::from_f64(self.lo));
        let two_pi_lo = PI_LO.mul_down(Binary128::TWO);
        if width_up.ge(two_pi_lo) {
            return Self::new(-1.0, 1.0);
        }
        let a_iv = sin_point_f64(self.lo);
        let b_iv = sin_point_f64(self.hi);
        let mut lo = a_iv.lo.min(b_iv.lo);
        let mut hi = a_iv.hi.max(b_iv.hi);
        let mask = crossed_quarter_turns_mask(self.lo, self.hi);
        if (mask & (1u8 << 1)) != 0 {
            hi = 1.0;
        }
        if (mask & (1u8 << 3)) != 0 {
            lo = -1.0;
        }
        Self::new(lo.max(-1.0), hi.min(1.0))
    }

    /// Enclose `cos(x)` over any real interval, including interior extrema
    /// `+/-1` at integer multiples of `pi` and exact Payne-Hanek reduction
    /// across the full binary64 range.
    #[must_use]
    pub fn cos(self) -> Self {
        if self.lo.is_nan() || self.hi.is_nan() || self.lo > self.hi {
            return Self::point(f64::NAN);
        }
        if !self.lo.is_finite() || !self.hi.is_finite() {
            return Self::new(-1.0, 1.0);
        }
        if self.lo == self.hi {
            return cos_point_f64(self.lo);
        }
        let width_up = Binary128::from_f64(self.hi).sub_up(Binary128::from_f64(self.lo));
        let two_pi_lo = PI_LO.mul_down(Binary128::TWO);
        if width_up.ge(two_pi_lo) {
            return Self::new(-1.0, 1.0);
        }
        let a_iv = cos_point_f64(self.lo);
        let b_iv = cos_point_f64(self.hi);
        let mut lo = a_iv.lo.min(b_iv.lo);
        let mut hi = a_iv.hi.max(b_iv.hi);
        let mask = crossed_quarter_turns_mask(self.lo, self.hi);
        if (mask & (1u8 << 0)) != 0 {
            hi = 1.0;
        }
        if (mask & (1u8 << 2)) != 0 {
            lo = -1.0;
        }
        Self::new(lo.max(-1.0), hi.min(1.0))
    }

    /// Enclose `tan(x)` over any real interval. Returns `[-inf, +inf]` when the
    /// interval crosses or touches an odd multiple of `pi / 2` or has infinite
    /// endpoints.
    #[must_use]
    pub fn tan(self) -> Self {
        if self.lo.is_nan() || self.hi.is_nan() || self.lo > self.hi {
            return Self::point(f64::NAN);
        }
        if !self.lo.is_finite() || !self.hi.is_finite() {
            return Self::new(f64::NEG_INFINITY, f64::INFINITY);
        }
        if self.lo == self.hi {
            return tan_point_f64(self.lo);
        }
        let width_up = Binary128::from_f64(self.hi).sub_up(Binary128::from_f64(self.lo));
        if width_up.ge(PI_LO) {
            return Self::new(f64::NEG_INFINITY, f64::INFINITY);
        }
        let mask = crossed_quarter_turns_mask(self.lo, self.hi);
        if (mask & ((1u8 << 1) | (1u8 << 3))) != 0 {
            return Self::new(f64::NEG_INFINITY, f64::INFINITY);
        }
        let a_iv = tan_point_f64(self.lo);
        let b_iv = tan_point_f64(self.hi);
        if a_iv.lo > b_iv.hi {
            return Self::new(f64::NEG_INFINITY, f64::INFINITY);
        }
        Self::new(a_iv.lo, b_iv.hi)
    }

    /// Enclose `self^exp` over valid real domains.
    ///
    /// Supports strictly positive base intervals with arbitrary exponents,
    /// nonnegative base intervals with strictly positive exponents, and
    /// negative base intervals when `exp` is a degenerate exact finite integer.
    /// Returns `[NaN, NaN]` on invalid domains, NaN, or reversed bounds.
    #[must_use]
    pub fn pow(self, exp: Self) -> Self {
        if self.lo.is_nan()
            || self.hi.is_nan()
            || self.lo > self.hi
            || exp.lo.is_nan()
            || exp.hi.is_nan()
            || exp.lo > exp.hi
        {
            return Self::point(f64::NAN);
        }
        if exp.lo == 0.0 && exp.hi == 0.0 {
            return Self::point(1.0);
        }
        if self.lo == 1.0 && self.hi == 1.0 {
            return Self::point(1.0);
        }
        if self.lo > 0.0 {
            return pow_positive_base(self, exp);
        }
        if self.lo == 0.0 {
            if exp.lo > 0.0 {
                if self.hi == 0.0 {
                    return Self::point(0.0);
                }
                let hi_lo = pow_pos_point_f64(self.hi, exp.lo);
                let hi_hi = pow_pos_point_f64(self.hi, exp.hi);
                return Self::new(0.0, hi_lo.hi.max(hi_hi.hi));
            }
            if exp.hi < 0.0 && self.hi == 0.0 {
                return Self::point(f64::INFINITY);
            }
            return Self::point(f64::NAN);
        }
        // Negative base requires a degenerate finite exact integer exponent.
        if exp.lo != exp.hi {
            return Self::point(f64::NAN);
        }
        let Some(is_odd) = exact_integer_parity(exp.lo) else {
            return Self::point(f64::NAN);
        };
        let n = exp.lo;
        if !is_odd {
            let abs_iv = if self.hi < 0.0 {
                Self::new(-self.hi, -self.lo)
            } else {
                Self::new(0.0, self.lo.abs().max(self.hi.abs()))
            };
            if abs_iv.lo == 0.0 && n < 0.0 {
                return Self::new(pow_pos_point_f64(abs_iv.hi, n).lo, f64::INFINITY);
            }
            return abs_iv.pow(exp);
        }
        // Odd integer exponent.
        if self.hi < 0.0 {
            let pos = pow_positive_base(Self::new(-self.hi, -self.lo), exp);
            return Self::new(-pos.hi, -pos.lo);
        }
        if n < 0.0 {
            return Self::new(f64::NEG_INFINITY, f64::INFINITY);
        }
        let neg_part = pow_pos_point_f64(-self.lo, n);
        let pos_hi = if self.hi == 0.0 {
            0.0
        } else {
            pow_pos_point_f64(self.hi, n).hi
        };
        Self::new(-neg_part.hi, pos_hi)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        atan_certified, cos_certified, cosh_certified, erf_certified, erfc_certified,
        erfcx_certified, expm1_certified, ln1p_certified, pow_certified, sin_certified,
        sinh_certified, tan_certified, tanh_certified,
    };

    fn ulp_span(iv: Interval) -> u64 {
        if iv.lo == iv.hi {
            return 0;
        }
        assert!(iv.lo <= iv.hi && iv.lo.is_finite() && iv.hi.is_finite());
        let key = |x: f64| -> i64 {
            let b = x.to_bits() as i64;
            if b < 0 { i64::MIN - b } else { b }
        };
        (key(iv.hi) as i128 - key(iv.lo) as i128) as u64
    }

    #[test]
    fn point_enclosures_contain_certified_values_within_one_ulp() {
        for &x in &[
            -50.0, -3.5, -1e-8, -1e-20, 0.0, 1e-20, 1e-8, 0.25, 1.5, 12.0, 500.0,
        ] {
            let iv = Interval::point(x).expm1();
            let v = expm1_certified(x);
            assert!(iv.lo <= v && v <= iv.hi, "expm1({x}): {iv:?} vs {v}");
            assert!(ulp_span(iv) <= 2, "expm1({x}) span {}", ulp_span(iv));
        }

        for &x in &[
            -0.999999, -0.5, -1e-9, -1e-20, 0.0, 1e-20, 1e-9, 0.5, 10.0, 1e100,
        ] {
            let iv = Interval::point(x).ln_1p();
            let v = ln1p_certified(x);
            assert!(iv.lo <= v && v <= iv.hi, "ln_1p({x}): {iv:?} vs {v}");
            assert!(ulp_span(iv) <= 2, "ln_1p({x}) span {}", ulp_span(iv));
        }

        for &x in &[
            -1e100, -10.0, -1.0, -0.25, -1e-20, 0.0, 1e-20, 0.25, 1.0, 10.0, 1e100,
        ] {
            let iv = Interval::point(x).atan();
            let v = atan_certified(x);
            assert!(iv.lo <= v && v <= iv.hi, "atan({x}): {iv:?} vs {v}");
            assert!(ulp_span(iv) <= 2, "atan({x}) span {}", ulp_span(iv));
        }

        for &x in &[-50.0, -2.0, -0.25, -1e-20, 0.0, 1e-20, 0.25, 2.0, 50.0] {
            let s = Interval::point(x).sinh();
            let sv = sinh_certified(x);
            assert!(s.lo <= sv && sv <= s.hi, "sinh({x}): {s:?} vs {sv}");
            assert!(ulp_span(s) <= 2);

            let c = Interval::point(x).cosh();
            let cv = cosh_certified(x);
            assert!(c.lo <= cv && cv <= c.hi, "cosh({x}): {c:?} vs {cv}");
            assert!(ulp_span(c) <= 2);

            let t = Interval::point(x).tanh();
            let tv = tanh_certified(x);
            assert!(t.lo <= tv && tv <= t.hi, "tanh({x}): {t:?} vs {tv}");
            assert!(ulp_span(t) <= 2);
        }

        for &x in &[
            -10.0, -3.5, -1.0, -1e-8, 0.0, 1e-8, 0.5, 2.5, 3.0, 3.5, 6.0, 10.0, 25.0,
        ] {
            let e = Interval::point(x).erf();
            let ev = erf_certified(x);
            assert!(e.lo <= ev && ev <= e.hi, "erf({x}): {e:?} vs {ev}");
            assert!(ulp_span(e) <= 2);

            let ec = Interval::point(x).erfc();
            let ecv = erfc_certified(x);
            assert!(ec.lo <= ecv && ecv <= ec.hi, "erfc({x}): {ec:?} vs {ecv}");
            assert!(ulp_span(ec) <= 2);

            let ex = Interval::point(x).erfcx();
            let exv = erfcx_certified(x);
            assert!(ex.lo <= exv && exv <= ex.hi, "erfcx({x}): {ex:?} vs {exv}");
            assert!(ulp_span(ex) <= 2);
        }

        for &x in &[
            -1e100,
            -1e15,
            -100.0,
            -core::f64::consts::FRAC_PI_4,
            -1e-20,
            0.0,
            1e-20,
            0.7,
            core::f64::consts::PI,
            1e15,
            1e100,
        ] {
            let s = Interval::point(x).sin();
            let sv = sin_certified(x);
            assert!(s.lo <= sv && sv <= s.hi, "sin({x}): {s:?} vs {sv}");
            assert!(ulp_span(s) <= 2, "sin({x}) span {}", ulp_span(s));

            let c = Interval::point(x).cos();
            let cv = cos_certified(x);
            assert!(c.lo <= cv && cv <= c.hi, "cos({x}): {c:?} vs {cv}");
            assert!(ulp_span(c) <= 2, "cos({x}) span {}", ulp_span(c));

            let t = Interval::point(x).tan();
            let tv = tan_certified(x);
            assert!(t.lo <= tv && tv <= t.hi, "tan({x}): {t:?} vs {tv}");
            assert!(ulp_span(t) <= 2, "tan({x}) span {}", ulp_span(t));
        }

        for &(x, y) in &[
            (2.0, 3.0),
            (3.0, 0.5),
            (1.5, -2.5),
            (0.3, 4.2),
            (10.0, 0.1),
            (-2.0, 3.0),
            (-2.0, 4.0),
        ] {
            let p = Interval::point(x).pow(Interval::point(y));
            let pv = pow_certified(x, y);
            assert!(p.lo <= pv && pv <= p.hi, "pow({x}, {y}): {p:?} vs {pv}");
            assert!(ulp_span(p) <= 2, "pow({x}, {y}) span {}", ulp_span(p));
        }
    }

    #[test]
    fn trig_and_hyperbolic_capture_interior_extrema_and_poles() {
        // sin on [1.0, 2.0] crosses pi/2 => hi == 1.0
        let s1 = Interval::new(1.0, 2.0).sin();
        assert_eq!(s1.hi, 1.0);
        assert!(s1.lo <= sin_certified(1.0));

        // sin on [4.0, 5.0] crosses 3*pi/2 => lo == -1.0
        let s2 = Interval::new(4.0, 5.0).sin();
        assert_eq!(s2.lo, -1.0);

        // cos on [-0.5, 0.5] crosses 0 => hi == 1.0
        let c1 = Interval::new(-0.5, 0.5).cos();
        assert_eq!(c1.hi, 1.0);

        // cos on [3.0, 3.5] crosses pi => lo == -1.0
        let c2 = Interval::new(3.0, 3.5).cos();
        assert_eq!(c2.lo, -1.0);

        // tan across pi/2 gives [-inf, +inf], while [-1.0, 1.0] stays finite
        let t_pole = Interval::new(1.0, 2.0).tan();
        assert_eq!(t_pole.lo, f64::NEG_INFINITY);
        assert_eq!(t_pole.hi, f64::INFINITY);
        let t_ok = Interval::new(-1.0, 1.0).tan();
        assert!(t_ok.lo.is_finite() && t_ok.hi.is_finite());
        assert!(t_ok.lo <= tan_certified(-1.0) && tan_certified(1.0) <= t_ok.hi);

        // cosh across 0 hits exact global minimum 1.0
        let ch = Interval::new(-2.0, 3.0).cosh();
        assert_eq!(ch.lo, 1.0);
        assert!(ch.hi >= cosh_certified(3.0));

        // erfc and erfcx are strictly decreasing
        let ec = Interval::new(-1.0, 2.0).erfc();
        assert!(ec.lo <= erfc_certified(2.0) && erfc_certified(-1.0) <= ec.hi);
        let ex = Interval::new(-1.0, 5.0).erfcx();
        assert!(ex.lo <= erfcx_certified(5.0) && erfcx_certified(-1.0) <= ex.hi);

        // pow over straddling intervals
        let pw = Interval::new(0.5, 2.0).pow(Interval::new(-1.0, 2.0));
        assert!(pw.lo <= 0.25 && pw.hi >= 4.0);
        assert!(
            Interval::new(-2.0, -1.0)
                .pow(Interval::point(0.5))
                .lo
                .is_nan()
        );
    }
}
