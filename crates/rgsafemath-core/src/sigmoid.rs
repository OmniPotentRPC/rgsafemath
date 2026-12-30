// MIT License
// Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>

//! The logistic function and its logarithm.
//!
//! Both come from `q = exp(-|x|)` in double-double. `sigmoid(|x|) = 1 / (1 + q)` and
//! `sigmoid(-|x|) = q / (1 + q)`, and `ln(sigmoid(x)) = min(x, 0) - ln(1 + q)`. The two terms
//! of the logarithm have one sign, so nothing cancels at either end.

use crate::eft::fma_dispatch;
use crate::elem::{abs_f64, exp_fine_dd_lanes, exp_inline, ln1p_scalar_lanes};
use crate::lanes::{Kernel, Lanes, TableLanes, map_slice, two_sum};
use crate::shared::for_pairs;

/// Up to this magnitude `exp(-|x|)` is a normal number whose double-double keeps its precision.
const NORMAL: f64 = 690.0;

struct LogSigmoid;

impl Kernel<1> for LogSigmoid {
    #[inline(always)]
    fn covers<L: Lanes>(x: L) -> bool {
        x.abs_within(NORMAL).all_negative()
    }
    #[inline(always)]
    fn eval<L: Lanes + TableLanes>(x: L) -> [L; 1] {
        let (q, q_lo) = exp_fine_dd_lanes(-x.abs());
        let (l, l_lo) = ln1p_scalar_lanes(q, q_lo);
        // The sign bit of `x` selects the first operand.
        let (s, s_lo) = two_sum(L::select(x, x, L::splat(0.0)), -l);
        [s + (s_lo - l_lo)]
    }
    #[inline(always)]
    fn scalar(x: f64) -> [f64; 1] {
        [log_sigmoid_certified(x)]
    }
    #[inline(always)]
    fn repairs_uncovered_lanes() -> bool {
        true
    }
    #[inline(always)]
    fn lane_in_domain(x: f64) -> bool {
        Self::covers(x)
    }
}

#[inline(always)]
fn log_sigmoid_inline(x: f64) -> f64 {
    if abs_f64(x) <= NORMAL {
        LogSigmoid::eval(x)[0]
    } else if x < 0.0 {
        x
    } else {
        // Also carries a NaN.
        -exp_inline(-x)
    }
}

struct Sigmoid;

impl Kernel<1> for Sigmoid {
    #[inline(always)]
    fn covers<L: Lanes>(x: L) -> bool {
        x.abs_within(NORMAL).all_negative()
    }
    #[inline(always)]
    fn eval<L: Lanes + TableLanes>(x: L) -> [L; 1] {
        let one = L::splat(1.0);
        let (q, q_lo) = exp_fine_dd_lanes(-x.abs());
        let (s, s_lo) = two_sum(one, q);
        // The sign bit of `x` selects the first operand.
        let (n, n_lo) = (L::select(x, q, one), L::select(x, q_lo, L::splat(0.0)));
        let y = n / s;
        let rest = (-y).fma(s, n);
        [y + (rest + (n_lo - y * (s_lo + q_lo))) / s]
    }
    #[inline(always)]
    fn scalar(x: f64) -> [f64; 1] {
        [sigmoid_certified(x)]
    }
    #[inline(always)]
    fn repairs_uncovered_lanes() -> bool {
        true
    }
    #[inline(always)]
    fn lane_in_domain(x: f64) -> bool {
        Self::covers(x)
    }
}

#[inline(always)]
fn sigmoid_inline(x: f64) -> f64 {
    if abs_f64(x) <= NORMAL {
        Sigmoid::eval(x)[0]
    } else if x > 0.0 {
        1.0
    } else {
        // Also carries a NaN.
        exp_inline(x)
    }
}

fma_dispatch! {
    /// `ln(1 / (1 + exp(-x)))`.
    ///
    /// The result keeps its relative precision in both tails: it is near `-exp(-x)` for a large
    /// `x` and near `x` for a small one. The largest error found is `0.502 ULP`.
    pub fn log_sigmoid_certified(x: f64) -> f64 => log_sigmoid_inline;
}

fma_dispatch! {
    /// `1 / (1 + exp(-x))`, with its relative precision in the lower tail.
    ///
    /// The largest error found is `0.502 ULP`.
    pub fn sigmoid_certified(x: f64) -> f64 => sigmoid_inline;
}

/// Evaluates `F` in binary64 and rounds each result to binary32.
fn map_f32<F: Kernel<1>>(xs: &[f32], out: &mut [f32]) {
    const BLOCK: usize = 512;
    let (mut wide, mut results) = ([0.0_f64; BLOCK], [0.0_f64; BLOCK]);
    for (xs, out) in xs.chunks(BLOCK).zip(out.chunks_mut(BLOCK)) {
        let (wide, results) = (&mut wide[..xs.len()], &mut results[..xs.len()]);
        for (w, &x) in wide.iter_mut().zip(xs) {
            *w = f64::from(x);
        }
        map_slice::<F, 1>(wide, [results]);
        for (y, &r) in out.iter_mut().zip(results.iter()) {
            *y = r as f32;
        }
    }
}

/// `out[i] = log_sigmoid_certified(xs[i])`, with the same bits.
///
/// # Panics
/// If the slices differ in length.
pub fn log_sigmoid_certified_slice(xs: &[f64], out: &mut [f64]) {
    for_pairs(xs, out, 2.0, |xs, out| {
        map_slice::<LogSigmoid, 1>(xs, [out])
    });
}

/// `out[i] = sigmoid_certified(xs[i])`, with the same bits.
///
/// # Panics
/// If the slices differ in length.
pub fn sigmoid_certified_slice(xs: &[f64], out: &mut [f64]) {
    for_pairs(xs, out, 2.0, |xs, out| map_slice::<Sigmoid, 1>(xs, [out]));
}

/// [`log_sigmoid_certified`] of binary32 numbers, rounded to binary32.
///
/// # Panics
/// If the slices differ in length.
pub fn log_sigmoid_f32_slice(xs: &[f32], out: &mut [f32]) {
    for_pairs(xs, out, 2.0, map_f32::<LogSigmoid>);
}

/// [`sigmoid_certified`] of binary32 numbers, rounded to binary32.
///
/// # Panics
/// If the slices differ in length.
pub fn sigmoid_f32_slice(xs: &[f32], out: &mut [f32]) {
    for_pairs(xs, out, 2.0, map_f32::<Sigmoid>);
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec;
    use alloc::vec::Vec;

    fn arguments() -> Vec<f64> {
        let mut xs: Vec<f64> = (-50_000..50_000).map(|i| f64::from(i) * 0.016).collect();
        xs.extend((-1074..10).flat_map(|e| {
            let x = 1.37 * crate::siam::ldexp_f64(1.0, e);
            [x, -x]
        }));
        xs.extend([
            0.0,
            -0.0,
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::NAN,
            1.0e300,
            -1.0e300,
        ]);
        xs
    }

    fn check<F: Kernel<1>>(scalar: fn(f64) -> f64, slice: fn(&[f64], &mut [f64])) {
        crate::lanes::check_limits::<F, 1>(&[NORMAL, 1.0e-300, 1.0], |x| x.abs() <= NORMAL);
        let xs = arguments();
        #[cfg(all(feature = "std", target_arch = "x86_64"))]
        crate::lanes::assert_isas_match_scalar::<F, 1>(&xs);
        let mut out = vec![0.0; xs.len()];
        slice(&xs, &mut out);
        for (&x, y) in xs.iter().zip(&out) {
            let want = scalar(x);
            assert!(
                y.to_bits() == want.to_bits() || (y.is_nan() && want.is_nan()),
                "{x:e}"
            );
        }
    }

    fn check_f32(scalar: fn(f64) -> f64, slice: fn(&[f32], &mut [f32])) {
        let xs: Vec<f32> = arguments().iter().map(|&x| x as f32).collect();
        let mut out = vec![0.0; xs.len()];
        slice(&xs, &mut out);
        for (&x, y) in xs.iter().zip(&out) {
            let want = scalar(f64::from(x)) as f32;
            assert!(
                y.to_bits() == want.to_bits() || (y.is_nan() && want.is_nan()),
                "{x:e}"
            );
        }
    }

    #[test]
    fn slices_return_the_scalar_bits() {
        check::<LogSigmoid>(log_sigmoid_certified, log_sigmoid_certified_slice);
        check::<Sigmoid>(sigmoid_certified, sigmoid_certified_slice);
        check_f32(log_sigmoid_certified, log_sigmoid_f32_slice);
        check_f32(sigmoid_certified, sigmoid_f32_slice);
    }

    #[test]
    fn ends_and_the_centre() {
        assert_eq!(sigmoid_certified(0.0), 0.5);
        assert_eq!(log_sigmoid_certified(0.0), -core::f64::consts::LN_2);
        assert_eq!(sigmoid_certified(f64::INFINITY), 1.0);
        assert_eq!(sigmoid_certified(f64::NEG_INFINITY), 0.0);
        assert_eq!(log_sigmoid_certified(f64::INFINITY), 0.0);
        assert_eq!(log_sigmoid_certified(f64::NEG_INFINITY), f64::NEG_INFINITY);
        assert_eq!(log_sigmoid_certified(-1.0e5), -1.0e5);
        // The subnormal tail is -exp(-x).
        assert_eq!(log_sigmoid_certified(740.0), -crate::exp_certified(-740.0));
        assert!(log_sigmoid_certified(740.0) < 0.0);
    }
}
