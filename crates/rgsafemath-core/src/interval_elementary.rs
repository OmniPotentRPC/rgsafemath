// MIT License
// Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>

//! Monotone interval elementary maps backed by 128-bit integer fixed-point
//! arithmetic with outward error padding and directed binary64 rounding.
//!
//! Every finite point input produces an optimal 0-ULP (on exact identities) or
//! 1-ULP enclosure, independent of the caller's floating-point rounding mode.

use crate::Interval;
use crate::accurate::{exp_bound, ln_bound, log2_bound, log10_bound};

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
}
