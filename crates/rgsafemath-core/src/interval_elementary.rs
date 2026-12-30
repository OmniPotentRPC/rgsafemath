// MIT License
// Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>

//! Monotone interval maps. All polynomial arguments and coefficients are
//! nonnegative, so each endpoint needs only one direction of rounding.

use crate::Interval;
use crate::cert::{add_directed, div_directed, mul_directed};
use crate::eft::two_prod;
use crate::elem::{LN2_HI, LN2_LO};
use crate::outward::{add_down, add_up, div_down, div_up};
use crate::siam::{frexp_exp, ldexp_f64};

impl Interval {
    /// Enclose the natural logarithm over a nonnegative interval.
    ///
    /// A zero endpoint maps to negative infinity. A negative input, a NaN
    /// or reversed bounds give two NaNs. Requires round-to-nearest and
    /// gradual underflow.
    #[must_use]
    pub fn ln(self) -> Self {
        if !(0.0 <= self.lo && self.lo <= self.hi) {
            return Self::point(f64::NAN);
        }
        Self {
            lo: log_bound::<false>(self.lo),
            hi: log_bound::<true>(self.hi),
        }
    }

    /// Enclose the exponential using a series with an explicit remainder bound.
    ///
    /// A finite result outside binary64 range lies between zero and the
    /// least subnormal, or between the largest finite value and infinity.
    /// A NaN or reversed bounds give two NaNs. Requires round-to-nearest
    /// and gradual underflow.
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

// Bound x + k ln(2). The two-product residual is exact for these small
// integers. Add x to the leading product before restoring the low bits,
// since range reduction for exp can cancel the entire leading product.
fn shift<const UP: bool>(x: f64, k: i32) -> f64 {
    if k == 0 {
        return x;
    }
    let (p, residual) = two_prod(f64::from(k), LN2_HI);
    let low = if (k > 0) == UP {
        LN2_LO.next_up()
    } else {
        LN2_LO.next_down()
    };
    let tail = add_directed::<UP>(residual, mul_directed::<UP>(f64::from(k), low));
    add_directed::<UP>(add_directed::<UP>(x, p), tail)
}

fn log_bound<const UP: bool>(x: f64) -> f64 {
    if x == 0.0 {
        return f64::NEG_INFINITY;
    }
    if x.is_infinite() {
        return x;
    }
    let mut k = frexp_exp(x);
    let mut m = ldexp_f64(x, -k);
    if m < 0.75 {
        m *= 2.0;
        k -= 1;
    }
    // 3/4 <= m < 3/2 keeps m - 1 exact and |t| <= 1/5.
    // log(m) = 2 atanh(t), t = (m - 1) / (m + 1).
    let d = (m - 1.0).abs();
    let value = if (m >= 1.0) == UP {
        atanh_twice::<true>(div_up(d, add_down(m, 1.0)))
    } else {
        atanh_twice::<false>(div_down(d, add_up(m, 1.0)))
    };
    shift::<UP>(if m < 1.0 { -value } else { value }, k)
}

fn atanh_twice<const UP: bool>(t: f64) -> f64 {
    let t2 = mul_directed::<UP>(t, t);
    // After factoring out t^25, the remaining series is bounded by
    // 1/25 below and the geometric sum 1/(25 (1-t^2)) above.
    let mut sum = if UP {
        div_up(div_up(1.0, 25.0), add_down(1.0, -t2))
    } else {
        div_down(1.0, 25.0)
    };
    for i in (1..25).step_by(2).rev() {
        let c = div_directed::<UP>(1.0, f64::from(i));
        sum = add_directed::<UP>(c, mul_directed::<UP>(t2, sum));
    }
    mul_directed::<UP>(2.0 * t, sum)
}

fn exp_bound<const UP: bool>(x: f64) -> f64 {
    if x == f64::NEG_INFINITY {
        return 0.0;
    }
    if x == f64::INFINITY {
        return x;
    }
    if x <= -746.0 {
        return if UP { f64::from_bits(1) } else { 0.0 };
    }
    if x >= 710.0 {
        return if UP { f64::INFINITY } else { f64::MAX };
    }
    let nearest = x * core::f64::consts::LOG2_E + if x < 0.0 { -0.5 } else { 0.5 };
    let k = nearest as i32;
    let r = shift::<UP>(x, -k);
    // Even at the largest k the rounding error in the quotient is below
    // 2^-40. Thus |r| <= (1/2 + 2^-40) ln(2) plus roundoff, below 1/2.
    debug_assert!(r.abs() < 0.5);
    let value = if r >= 0.0 {
        exp_positive::<UP>(r)
    } else if UP {
        div_up(1.0, exp_positive::<false>(-r))
    } else {
        div_down(1.0, exp_positive::<true>(-r))
    };
    // Both factors are normal powers of two. The first multiply is exact
    // and the final directed one handles overflow and gradual underflow.
    let exponent = k.clamp(-1022, 1023);
    mul_directed::<UP>(ldexp_f64(value, k - exponent), ldexp_f64(1.0, exponent))
}

fn exp_positive<const UP: bool>(r: f64) -> f64 {
    // Starting at term 16, the ratio to the preceding term is at most
    // r/16 < 1/2. Twice term 16 covers the entire positive tail.
    let mut sum = if UP { 2.0 } else { 1.0 };
    for i in (1..=16).rev() {
        let term = div_directed::<UP>(mul_directed::<UP>(r, sum), f64::from(i));
        sum = add_directed::<UP>(1.0, term);
    }
    sum
}
