// MIT License
// Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>

//! Hyperbolic functions and their inverses (`no_std`, no `libm` dependency).
//!
//! With `m = exp(|x|) - 1` and `E = 1 + m` as unevaluated sums, `sinh = (m + m / E) / 2`
//! and `cosh = (E + 1 / E) / 2`. No step subtracts two exponentials that are nearly equal.
//!
//! - [`sinh_certified`], [`cosh_certified`] and [`sinhcosh_certified`], each with a slice
//! - [`tanh_certified`], `e / (e + 2)` for `e = exp(2 |x|) - 1`, with a slice
//! - [`asinh_certified`] and [`acosh_certified`], the logarithm of `x + sqrt(x^2 +- 1)` as
//!   an unevaluated sum, which keeps the digits of a result next to 0
//! - [`atanh_certified`], half of `ln(1 + 2 x / (1 - x))`
//!
//! For the even function `sinh(x) / x` see
//! [`sinhc_pair_certified`](crate::sinhc_pair_certified), and for the logarithm of
//! `sinh(x)` see [`log_sinh_positive`](crate::log_sinh_positive).
//!
//! The error quoted with each kernel is the largest one found by the random searches of
//! `scripts/certify/sweep_hard_cases.c`, re-evaluated against 256-bit values. It is a
//! measurement, not a proved bound.

use crate::eft::fma_dispatch;
use crate::elem::{
    LN2_HI, LN2_LO, abs_f64, exp_dd_unscaled, expm1_dd_lanes, ln_dd, ln1p_dd,
    scale_pow2_exact_or_ro,
};
use crate::lanes::{Kernel, Lanes, TableLanes, fast_two_sum, map_slice, two_sum};
use crate::special::{TINY, dd_add, dd_ratio, dd_recip, zero_or_within};

/// The largest argument of [`expm1_dd_lanes`].
const EXP_MAX: f64 = 708.0;

/// `2^500`. The square of a larger number can overflow, and 1 is lost beside it.
const SQUARE_MAX: f64 = f64::from_bits(0x5f30_0000_0000_0000);

/// `tanh` rounds to 1 above 19.0616.
const TANH_ONE: f64 = 20.0;

/// `c + a` for a constant `c`, as an unevaluated sum that is not normalized.
#[inline(always)]
fn add_constant<L: Lanes>(c: f64, a: (L, L)) -> (L, L) {
    let (s, s_err) = two_sum(L::splat(c), a.0);
    (s, s_err + a.1)
}

/// Half of `a + b` for unevaluated sums with `|a.0| >= |b.0|`, rounded once.
#[inline(always)]
fn half_sum<L: Lanes>(a: (L, L), b: (L, L)) -> L {
    let (s, s_err) = fast_two_sum(a.0, b.0);
    (s + (s_err + (a.1 + b.1))) * L::splat(0.5)
}

/// `(sinh(ax), cosh(ax))` for `0 <= ax <= EXP_MAX`. An unused result costs nothing.
#[inline(always)]
fn sinh_and_cosh<L: Lanes + TableLanes>(ax: L) -> (L, L) {
    let m = expm1_dd_lanes(ax);
    let e = add_constant(1.0, m);
    let r = dd_recip(e);
    let (q, q_err) = m.0.two_prod(r.0);
    let q = (q, q_err + m.0.fma(r.1, m.1 * r.0));
    (half_sum(m, q), half_sum(e, r))
}

/// `exp(ax) / 2` for `ax > EXP_MAX`. Both functions round to it.
#[cold]
fn half_exp(ax: f64) -> f64 {
    // Both functions overflow above 710.4759.
    if ax > 711.0 {
        return f64::INFINITY;
    }
    let (hi, lo, m) = exp_dd_unscaled(ax);
    scale_pow2_exact_or_ro(hi, lo, m - 1)
}

struct Sinh;

impl Kernel<1> for Sinh {
    #[inline(always)]
    fn covers<L: Lanes>(x: L) -> bool {
        zero_or_within(x, EXP_MAX).all_negative()
    }
    #[inline(always)]
    fn eval<L: Lanes + TableLanes>(x: L) -> [L; 1] {
        [sinh_and_cosh(x.abs()).0.negate_by_bit(x, 63)]
    }
    #[inline(always)]
    fn scalar(x: f64) -> [f64; 1] {
        [sinh_certified(x)]
    }
}

struct Cosh;

impl Kernel<1> for Cosh {
    #[inline(always)]
    fn covers<L: Lanes>(x: L) -> bool {
        x.abs_within(EXP_MAX).all_negative()
    }
    #[inline(always)]
    fn eval<L: Lanes + TableLanes>(x: L) -> [L; 1] {
        [sinh_and_cosh(x.abs()).1]
    }
    #[inline(always)]
    fn scalar(x: f64) -> [f64; 1] {
        [cosh_certified(x)]
    }
}

/// [`Sinh`] and [`Cosh`] with one exponential.
struct SinhCosh;

impl Kernel<2> for SinhCosh {
    #[inline(always)]
    fn covers<L: Lanes>(x: L) -> bool {
        Sinh::covers(x)
    }
    #[inline(always)]
    fn eval<L: Lanes + TableLanes>(x: L) -> [L; 2] {
        let (s, c) = sinh_and_cosh(x.abs());
        [s.negate_by_bit(x, 63), c]
    }
    #[inline(always)]
    fn scalar(x: f64) -> [f64; 2] {
        sinhcosh_certified(x).into()
    }
}

struct Tanh;

impl Kernel<1> for Tanh {
    #[inline(always)]
    fn covers<L: Lanes>(x: L) -> bool {
        zero_or_within(x, f64::INFINITY).all_negative()
    }
    #[inline(always)]
    fn eval<L: Lanes + TableLanes>(x: L) -> [L; 1] {
        let ax = x.abs();
        let ax = L::blend(ax.ult_bit(TANH_ONE.to_bits()), L::splat(TANH_ONE), ax);
        let e = expm1_dd_lanes(ax + ax);
        let (hi, lo) = dd_ratio(e, add_constant(2.0, e));
        [(hi + lo).negate_by_bit(x, 63)]
    }
    #[inline(always)]
    fn scalar(x: f64) -> [f64; 1] {
        [tanh_certified(x)]
    }
}

/// Body of [`sinhcosh_certified`].
#[inline(always)]
fn sinhcosh_inline(x: f64) -> (f64, f64) {
    if SinhCosh::covers(x) {
        SinhCosh::eval(x).into()
    } else if x.is_nan() {
        (f64::NAN, f64::NAN)
    } else {
        let ax = abs_f64(x);
        if ax < TINY {
            return (x, 1.0);
        }
        let y = half_exp(ax);
        (y.negate_by_bit(x, 63), y)
    }
}

/// Body of [`sinh_certified`].
#[inline(always)]
fn sinh_inline(x: f64) -> f64 {
    sinhcosh_inline(x).0
}

/// Body of [`cosh_certified`].
#[inline(always)]
fn cosh_inline(x: f64) -> f64 {
    sinhcosh_inline(x).1
}

fma_dispatch! {
    /// Hyperbolic sine over the full binary64 domain, with no `libm` dependency and no
    /// cancellation near 0. The largest error found is `0.502 ULP`.
    pub fn sinh_certified(x: f64) -> f64 => sinh_inline;
}

fma_dispatch! {
    /// Hyperbolic cosine over the full binary64 domain, with no `libm` dependency. The
    /// largest error found is `0.502 ULP`.
    pub fn cosh_certified(x: f64) -> f64 => cosh_inline;
}

fma_dispatch! {
    /// `(sinh(x), cosh(x))` from one exponential. Same bits as [`sinh_certified`] and
    /// [`cosh_certified`].
    pub fn sinhcosh_certified(x: f64) -> (f64, f64) => sinhcosh_inline;
}

/// Body of [`tanh_certified`].
#[inline(always)]
fn tanh_inline(x: f64) -> f64 {
    if Tanh::covers(x) {
        Tanh::eval(x)[0]
    } else {
        // NaN, or too small for the square to count.
        x
    }
}

fma_dispatch! {
    /// Hyperbolic tangent over the full binary64 domain, with no `libm` dependency. The
    /// largest error found is `0.501 ULP`.
    pub fn tanh_certified(x: f64) -> f64 => tanh_inline;
}

/// `ln(2 ax)` for `ax > SQUARE_MAX`, which both `asinh` and `acosh` round to.
#[inline(always)]
fn ln_twice(ax: f64) -> f64 {
    let (hi, lo) = dd_add((LN2_HI, LN2_LO), ln_dd(ax));
    hi + lo
}

/// `ln(a + sqrt(h + h_lo))` for `a > 0` and `h > 0`, rounded once. `h_lo` is about as large
/// as the last place of `h` at most.
#[inline(always)]
fn ln_plus_root(a: f64, (h, h_lo): (f64, f64)) -> f64 {
    let s = Lanes::sqrt(h);
    let s_lo = ((-s).fma(s, h) + h_lo) * (0.5 / s);
    let (v, v_lo) = two_sum(a, s);
    let (hi, lo) = ln_dd(v);
    hi + (lo + (v_lo + s_lo) / v)
}

/// Body of [`asinh_certified`].
#[inline(always)]
fn asinh_inline(x: f64) -> f64 {
    const TWO_M26: f64 = f64::from_bits(0x3e50_0000_0000_0000);
    let ax = abs_f64(x);
    if ax < TWO_M26 || !x.is_finite() {
        // x^3 / 6 is below half of the last place of x.
        return x;
    }
    if ax > SQUARE_MAX {
        return ln_twice(ax).negate_by_bit(x, 63);
    }
    let (p, p_err) = ax.two_prod(ax);
    ln_plus_root(ax, add_constant(1.0, (p, p_err))).negate_by_bit(x, 63)
}

fma_dispatch! {
    /// Inverse hyperbolic sine over the full binary64 domain, with no `libm` dependency and
    /// no cancellation for a negative or a small `x`. The largest error found is
    /// `0.501 ULP`.
    pub fn asinh_certified(x: f64) -> f64 => asinh_inline;
}

/// Body of [`acosh_certified`].
#[inline(always)]
fn acosh_inline(x: f64) -> f64 {
    if x.is_nan() || x < 1.0 {
        return f64::NAN;
    }
    if x == 1.0 {
        return 0.0;
    }
    if x > SQUARE_MAX {
        return if x.is_infinite() { x } else { ln_twice(x) };
    }
    // Next to 1 the subtraction leaves p_err as a part of the leading digits.
    let (p, p_err) = x.two_prod(x);
    let (h, h_err) = fast_two_sum(p, -1.0);
    ln_plus_root(x, fast_two_sum(h, h_err + p_err))
}

fma_dispatch! {
    /// Inverse hyperbolic cosine, zero at 1 and NaN below it, with no `libm` dependency and
    /// no cancellation next to 1. The largest error found is `0.501 ULP`.
    pub fn acosh_certified(x: f64) -> f64 => acosh_inline;
}

/// Body of [`atanh_certified`].
#[inline(always)]
fn atanh_inline(x: f64) -> f64 {
    let ax = abs_f64(x);
    if ax < TINY || x.is_nan() {
        return x;
    }
    if ax >= 1.0 {
        let pole = if ax == 1.0 { f64::INFINITY } else { f64::NAN };
        return pole.negate_by_bit(x, 63);
    }
    // (1 + x) / (1 - x) = 1 + 2 x / (1 - x).
    let t = dd_ratio((ax + ax, 0.0), fast_two_sum(1.0, -ax));
    let (hi, lo) = ln1p_dd(t.0, t.1);
    (0.5 * (hi + lo)).negate_by_bit(x, 63)
}

fma_dispatch! {
    /// Inverse hyperbolic tangent, infinite at -1 and 1 and NaN beyond, with no `libm`
    /// dependency. The largest error found is `0.501 ULP`.
    pub fn atanh_certified(x: f64) -> f64 => atanh_inline;
}

/// `out[i] = sinh_certified(xs[i])`, with the same bits.
///
/// Runs on AVX-512F or AVX2 with FMA where the CPU has them. A vector with an element
/// above 708 in magnitude, below `2^-900` but not zero, or NaN is evaluated element by
/// element.
///
/// # Panics
/// If the slices differ in length.
#[inline]
pub fn sinh_certified_slice(xs: &[f64], out: &mut [f64]) {
    map_slice::<Sinh, 1>(xs, [out]);
}

/// `out[i] = cosh_certified(xs[i])`, with the same bits. Vectorized like
/// [`sinh_certified_slice`].
///
/// # Panics
/// If the slices differ in length.
#[inline]
pub fn cosh_certified_slice(xs: &[f64], out: &mut [f64]) {
    map_slice::<Cosh, 1>(xs, [out]);
}

/// `(s_out[i], c_out[i]) = sinhcosh_certified(xs[i])`, with the same bits and one
/// exponential per element. Vectorized like [`sinh_certified_slice`].
///
/// # Panics
/// If the slices differ in length.
#[inline]
pub fn sinhcosh_certified_slice(xs: &[f64], s_out: &mut [f64], c_out: &mut [f64]) {
    map_slice::<SinhCosh, 2>(xs, [s_out, c_out]);
}

/// `out[i] = tanh_certified(xs[i])`, with the same bits. Vectorized like
/// [`sinh_certified_slice`], also for large and infinite elements.
///
/// # Panics
/// If the slices differ in length.
#[inline]
pub fn tanh_certified_slice(xs: &[f64], out: &mut [f64]) {
    map_slice::<Tanh, 1>(xs, [out]);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lanes::check_limits;

    #[test]
    fn lanes_cover_their_intervals() {
        let odd = |limit: f64| move |x: f64| x == 0.0 || (TINY..=limit).contains(&x.abs());
        check_limits::<Sinh, 1>(&[TINY, EXP_MAX], odd(EXP_MAX));
        check_limits::<SinhCosh, 2>(&[TINY, EXP_MAX], odd(EXP_MAX));
        check_limits::<Tanh, 1>(&[TINY, f64::INFINITY], odd(f64::INFINITY));
        check_limits::<Cosh, 1>(&[EXP_MAX], |x| x.abs() <= EXP_MAX);
    }

    #[cfg(all(feature = "std", target_arch = "x86_64"))]
    #[test]
    fn every_instruction_set_has_the_bits_of_the_scalar_kernels() {
        let mut xs: alloc::vec::Vec<f64> = (-400..400).map(|i| 0.0713 * f64::from(i)).collect();
        xs.extend([
            1.0e-9,
            -300.0,
            353.9,
            500.0,
            -707.9,
            709.0,
            1.0e-300,
            f64::INFINITY,
        ]);
        crate::lanes::assert_isas_match_scalar::<Sinh, 1>(&xs);
        crate::lanes::assert_isas_match_scalar::<Cosh, 1>(&xs);
        crate::lanes::assert_isas_match_scalar::<SinhCosh, 2>(&xs);
        crate::lanes::assert_isas_match_scalar::<Tanh, 1>(&xs);
    }

    #[test]
    fn a_pair_has_the_bits_of_the_two_functions() {
        for i in -7200..7200 {
            let x = 0.0991 * f64::from(i);
            let (s, c) = sinhcosh_certified(x);
            assert_eq!(s.to_bits(), sinh_certified(x).to_bits(), "{x:e}");
            assert_eq!(c.to_bits(), cosh_certified(x).to_bits(), "{x:e}");
        }
    }

    #[test]
    fn small_arguments_keep_every_digit() {
        for x in [0.0, -0.0, 5.0e-324, -1.0e-310, 1.0e-280, -1.0e-9] {
            assert_eq!(sinh_certified(x).to_bits(), x.to_bits());
            assert_eq!(tanh_certified(x).to_bits(), x.to_bits());
            assert_eq!(asinh_certified(x).to_bits(), x.to_bits());
            assert_eq!(atanh_certified(x).to_bits(), x.to_bits());
            assert_eq!(cosh_certified(x), 1.0);
        }
    }

    #[test]
    fn the_ends_of_the_domains_follow_c99() {
        let inf = f64::INFINITY;
        assert_eq!((sinh_certified(inf), sinh_certified(-inf)), (inf, -inf));
        assert_eq!((cosh_certified(inf), cosh_certified(-inf)), (inf, inf));
        assert_eq!((tanh_certified(inf), tanh_certified(-inf)), (1.0, -1.0));
        assert_eq!((asinh_certified(inf), asinh_certified(-inf)), (inf, -inf));
        assert_eq!((atanh_certified(1.0), atanh_certified(-1.0)), (inf, -inf));
        assert_eq!(acosh_certified(inf), inf);
        assert_eq!(acosh_certified(1.0).to_bits(), 0.0_f64.to_bits());
        for y in [
            acosh_certified(1.0_f64.next_down()),
            acosh_certified(-inf),
            atanh_certified(1.0_f64.next_up()),
            atanh_certified(-inf),
        ] {
            assert!(y.is_nan());
        }
        for f in [
            sinh_certified,
            cosh_certified,
            tanh_certified,
            asinh_certified,
            acosh_certified,
            atanh_certified,
        ] {
            assert!(f(f64::NAN).is_nan());
        }
    }

    /// The last finite value lies at 710.475860073943942.
    #[test]
    fn overflow_starts_where_the_result_leaves_binary64() {
        let last = 710.475_860_073_943_9;
        assert_eq!(sinh_certified(last), 1.797_693_134_862_174_4e308);
        assert_eq!(cosh_certified(-last), 1.797_693_134_862_174_4e308);
        assert_eq!(sinh_certified(-last.next_up()), f64::NEG_INFINITY);
        assert_eq!(cosh_certified(last.next_up()), f64::INFINITY);
    }
}
