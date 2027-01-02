// MIT License
// Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>

//! A quick path of [`crate::elem::exp_certified`] for CPUs without a fused multiply-add.
//!
//! The kernel takes about 15 of them, and each is a call there. This path has none. As in
//! `quick`, it returns a result only where every number within a known distance of its sum
//! rounds to that result. Elsewhere it returns `None`, and the caller runs the kernel. So the
//! bits are those of the kernel.

use crate::eft::fast_two_sum;
use crate::elem::{EXP2, EXPM1_POLY7, INV_LN2_32, LN2_32_HI, LN2_32_LO, abs_f64, margin};

/// The upper 26 bits of the significand of `x`. The product of two such numbers has no rounding
/// error.
#[inline(always)]
fn head(x: f64) -> f64 {
    f64::from_bits(x.to_bits() & (u64::MAX << 27))
}

/// The kernel rounds `exp(x)` correctly, which leaves `Q = 4.8e-20`. The square term is at most
/// `5.9e-5` of the result. `r` has a rounding error that counts twice in `r * r`, and that
/// product, the sum with `1/2` and the two products after it have one each. That of the last
/// sum is `2^-67`, and the polynomial takes `1.2e-22`.
pub(crate) const DISTANCE: f64 = 6e-20;

/// `exp(x) = (hi + lo) 2^m` for `|x| < 706`, without a fused multiply-add.
///
/// `x = k ln(2) / 32 + r` with `|r| <= ln(2) / 64`. The product `k * LN2_32_HI` has no rounding
/// error, because `k` has 15 bits and `LN2_32_HI` has 29. Nor has the difference to `x`. The
/// heads of `2^(k / 32)` and of `r` keep their product exact, and the other parts of it are
/// below `2^-24`.
#[inline(always)]
pub(crate) fn exp_sum(x: f64) -> Option<((f64, f64), u64)> {
    const SHIFT: f64 = 6_755_399_441_055_744.0; // 1.5 * 2^52
    if x.is_nan() || abs_f64(x) >= 706.0 {
        return None;
    }
    let c = EXPM1_POLY7.map(f64::from_bits);
    let t = x * INV_LN2_32 + SHIFT;
    let k = t - SHIFT;
    let (first, second) = (x - k * LN2_32_HI, k * LN2_32_LO);
    let r = first - second;
    let r_head = head(r);
    let r_tail = (first - r_head) - second;

    let [power, power_lo] = EXP2.pairs[(t.to_bits() & 31) as usize];
    let power_head = head(power);
    let power_tail = (power - power_head) + power_lo;
    let (hi, hi_lo) = fast_two_sum(power_head, power_head * r_head);

    let r2 = r * r;
    let p = r2 * (0.5 + r * (c[0] + r * c[1] + r2 * (c[2] + r * c[3] + r2 * c[4])));
    let rest = (power_tail + hi_lo) + (power_tail * r + power_head * r_tail);
    Some(((hi, power * p + rest), (t.to_bits() >> 5) << 52))
}

/// [`crate::elem::exp_certified`] without a fused multiply-add.
#[inline(always)]
pub(crate) fn exp(x: f64) -> Option<f64> {
    let ((hi, lo), m) = exp_sum(x)?;
    let y = hi + lo;
    let rest = lo - (y - hi);
    if y + rest * const { margin(DISTANCE) } == y {
        // `m` counts the powers of two in the exponent field.
        Some(f64::from_bits(y.to_bits().wrapping_add(m)))
    } else {
        None
    }
}
