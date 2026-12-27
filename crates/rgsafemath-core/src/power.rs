// MIT License
// Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>

//! Powers and roots (`no_std`, no `libm` dependency).
//!
//! - [`pow_certified`]: `exp(y ln|x|)`. The logarithm and the product are unevaluated sums,
//!   because an absolute error of the product is a relative error of the result.
//! - [`hypot_certified`]: the square root of a sum of two exact squares.
//! - [`cbrt_certified`]: Halley's iteration, and one Newton step from the exact residual.
//!
//! The error quoted with each kernel is the largest one found by the random searches of
//! `scripts/certify/`, re-evaluated against 256-bit values. It is a measurement, not a
//! proved bound.

use crate::eft::{fma_dispatch, two_prod_fma};
use crate::elem::{abs_f64, exp_fine_unscaled, pow2_normal, scale_pow2_exact_or_ro};
use crate::lanes::Lanes;
use crate::special::{dd_add, dd_mul, dd_sqrt};
use crate::statistics::ln_fine_of;

/// What a finite exponent does to a negative base.
#[derive(Clone, Copy, PartialEq)]
enum Exponent {
    Fraction,
    Even,
    Odd,
}

impl Exponent {
    #[inline]
    fn of(y: f64) -> Self {
        // Every number from 2^53 on is an even integer.
        const TWO_53: f64 = 9_007_199_254_740_992.0;
        let ay = abs_f64(y);
        if ay == 0.0 || ay >= TWO_53 {
            return Self::Even;
        }
        if ay < 1.0 {
            return Self::Fraction;
        }
        let bits = ay.to_bits();
        let m = (bits & 0x000f_ffff_ffff_ffff) | 0x0010_0000_0000_0000;
        let fraction_bits = 1075 - (bits >> 52) as u32;
        if m & ((1 << fraction_bits) - 1) != 0 {
            Self::Fraction
        } else if (m >> fraction_bits) & 1 == 1 {
            Self::Odd
        } else {
            Self::Even
        }
    }
}

/// [`pow_certified`] where `|x|` is zero or infinite, or `y` is infinite.
#[cold]
fn pow_limit(x: f64, y: f64) -> f64 {
    let ax = abs_f64(x);
    let magnitude = |infinite: bool| if infinite { f64::INFINITY } else { 0.0 };
    if y.is_infinite() {
        return if ax == 1.0 {
            1.0
        } else {
            magnitude((ax > 1.0) == (y > 0.0))
        };
    }
    let z = magnitude((ax == 0.0) == (y < 0.0));
    if x.is_sign_negative() && Exponent::of(y) == Exponent::Odd {
        -z
    } else {
        z
    }
}

/// Body of [`pow_certified`].
#[inline(always)]
fn pow_inline(x: f64, y: f64) -> f64 {
    if x == 1.0 || y == 0.0 {
        return 1.0;
    }
    if x.is_nan() || y.is_nan() {
        return f64::NAN;
    }
    let ax = abs_f64(x);
    if ax == 0.0 || ax.is_infinite() || y.is_infinite() {
        return pow_limit(x, y);
    }
    let sign = if x > 0.0 {
        1.0
    } else {
        match Exponent::of(y) {
            Exponent::Fraction => return f64::NAN,
            Exponent::Even => 1.0,
            Exponent::Odd => -1.0,
        }
    };
    let l = ln_fine_of(ax);
    // Beyond this the result is infinite or rounds to zero.
    let z = y * l.0;
    if abs_f64(z) > 750.0 {
        return sign * if z > 0.0 { f64::INFINITY } else { 0.0 };
    }
    let (z, z_lo) = dd_mul((y, 0.0), l);
    let ((e, e_lo), m) = exp_fine_unscaled(z);
    sign * scale_pow2_exact_or_ro(e, e.fma(z_lo, e_lo), m)
}

fma_dispatch! {
    /// `x^y` over the full binary64 domain, with no `libm` dependency and the special cases
    /// of C99. The largest error found is `0.501 ULP`.
    ///
    /// ```
    /// use rgsafemath_core::pow_certified;
    ///
    /// assert_eq!(pow_certified(10.0, 15.0), 1.0e15);
    /// assert_eq!(pow_certified(-2.0, 3.0), -8.0);
    /// assert!(pow_certified(-8.0, 1.0 / 3.0).is_nan());
    /// ```
    pub fn pow_certified(x: f64, y: f64) -> f64 => pow_inline;
}

/// Body of [`hypot_certified`].
#[inline(always)]
fn hypot_inline(x: f64, y: f64) -> f64 {
    const TWO_M28: f64 = f64::from_bits(0x3e30_0000_0000_0000);
    const TWO_500: f64 = f64::from_bits(0x5f30_0000_0000_0000);
    const TWO_M400: f64 = f64::from_bits(0x26f0_0000_0000_0000);
    let (ax, ay) = (abs_f64(x), abs_f64(y));
    if ax.is_infinite() || ay.is_infinite() {
        return f64::INFINITY;
    }
    if ax.is_nan() || ay.is_nan() {
        return f64::NAN;
    }
    let (a, b) = if ax < ay { (ay, ax) } else { (ax, ay) };
    // sqrt(a^2 + b^2) - a <= b^2 / (2 a), here less than half of the last place of a.
    if b <= a * TWO_M28 {
        return a;
    }
    // The squares and their errors stay normal between 2^-428 and 2^500.
    let m = if a > TWO_500 {
        -600
    } else if a < TWO_M400 {
        700
    } else {
        0
    };
    let (a, b) = (a * pow2_normal(m), b * pow2_normal(m));
    let (h, h_lo) = dd_sqrt(dd_add(two_prod_fma(a, a), two_prod_fma(b, b)));
    if m == 0 {
        // The root is rounded already.
        return h;
    }
    scale_pow2_exact_or_ro(h, h_lo, -m)
}

fma_dispatch! {
    /// `sqrt(x^2 + y^2)` with no `libm` dependency. No intermediate result overflows or
    /// loses digits to underflow. Infinite if one of the arguments is, also beside a NaN.
    /// The largest error found is `0.501 ULP`.
    pub fn hypot_certified(x: f64, y: f64) -> f64 => hypot_inline;
}

/// Body of [`cbrt_certified`].
#[inline(always)]
fn cbrt_inline(x: f64) -> f64 {
    const TWO_54: f64 = 18_014_398_509_481_984.0;
    if x == 0.0 || !x.is_finite() {
        return x;
    }
    let ax = abs_f64(x);
    let (bits, shift) = if ax < f64::MIN_POSITIVE {
        ((ax * TWO_54).to_bits(), -18)
    } else {
        (ax.to_bits(), 0)
    };
    // ax = a 2^(3 k) with 1 <= a < 8.
    let e = (bits >> 52) as i32 - 1023;
    let k = e.div_euclid(3);
    let exponent = (1023 + e - 3 * k) as u64;
    let a = f64::from_bits((bits & 0x000f_ffff_ffff_ffff) | (exponent << 52));

    // A third of the bit pattern is a line through each binade of the cube root, at most
    // 3.5% off. Each step of Halley's iteration leaves about 2/3 of the cube of the
    // relative error.
    let mut y = f64::from_bits(a.to_bits() / 3 + 0x2a9f_7893_782d_a1ce);
    for _ in 0..2 {
        let c = y * y * y;
        y = y * (c + 2.0 * a) / (2.0 * c + a);
    }
    // y is off by less than 2^-40, so the square of that is out of reach.
    let square = two_prod_fma(y, y);
    let (c, c_lo) = dd_mul(square, (y, 0.0));
    let root = y + ((a - c) - c_lo) / (3.0 * square.0);
    (root * pow2_normal(k + shift)).negate_by_bit(x, 63)
}

fma_dispatch! {
    /// Cube root over the full binary64 domain, with no `libm` dependency. The largest
    /// error found is `0.501 ULP`.
    ///
    /// ```
    /// use rgsafemath_core::cbrt_certified;
    ///
    /// assert_eq!(cbrt_certified(-27.0), -3.0);
    /// ```
    pub fn cbrt_certified(x: f64) -> f64 => cbrt_inline;
}

#[cfg(test)]
mod tests {
    use super::*;

    const INF: f64 = f64::INFINITY;

    /// Annex F of C99, section 9.4.4.
    #[test]
    fn special_powers_follow_c99() {
        for x in [0.0, -0.0, 1.0, -3.0, INF, -INF, f64::NAN] {
            assert_eq!(pow_certified(x, 0.0), 1.0);
            assert_eq!(pow_certified(x, -0.0), 1.0);
        }
        for y in [0.5, -2.0, INF, -INF, f64::NAN] {
            assert_eq!(pow_certified(1.0, y), 1.0);
        }
        for (x, y, want) in [
            (0.0, -3.0, INF),
            (-0.0, -3.0, -INF),
            (-0.0, -2.0, INF),
            (-0.0, -2.5, INF),
            (0.0, 3.0, 0.0),
            (-0.0, 3.0, -0.0),
            (-0.0, 2.0, 0.0),
            (-0.0, 0.5, 0.0),
            (0.0, -INF, INF),
            (-0.0, INF, 0.0),
            (-1.0, INF, 1.0),
            (-1.0, -INF, 1.0),
            (0.5, INF, 0.0),
            (-0.5, -INF, INF),
            (2.0, INF, INF),
            (-2.0, -INF, 0.0),
            (INF, 0.5, INF),
            (INF, -0.5, 0.0),
            (-INF, 3.0, -INF),
            (-INF, 4.0, INF),
            (-INF, -3.0, -0.0),
            (-INF, -4.0, 0.0),
            (-INF, 0.5, INF),
        ] {
            assert_eq!(pow_certified(x, y).to_bits(), want.to_bits(), "{x} {y}");
        }
        assert!(pow_certified(-2.0, 0.5).is_nan());
        assert!(pow_certified(-2.0, f64::NAN).is_nan());
        assert!(pow_certified(f64::NAN, 1.0).is_nan());
    }

    #[test]
    fn exact_powers_are_exact() {
        for k in -1074..1024 {
            let want = if k < -1022 {
                f64::from_bits(1 << (k + 1074))
            } else {
                pow2_normal(k)
            };
            assert_eq!(pow_certified(2.0, f64::from(k)), want, "2^{k}");
            assert_eq!(pow_certified(0.5, f64::from(-k)), want, "2^{k}");
        }
        for n in 1..=1000_u32 {
            let x = f64::from(n);
            assert_eq!(pow_certified(x, 1.0), x);
            assert_eq!(pow_certified(-x, 2.0), x * x);
            assert_eq!(pow_certified(-x, 3.0), -x * x * x);
            assert_eq!(pow_certified(x * x, 0.5), x);
            assert_eq!(pow_certified(x, -1.0), 1.0 / x);
        }
        assert_eq!(pow_certified(10.0, 22.0), 1.0e22);
    }

    #[test]
    fn powers_overflow_and_underflow_with_the_sign_of_the_base() {
        assert_eq!(pow_certified(-10.0, 309.0), -INF);
        assert_eq!(pow_certified(10.0, 1.0e300), INF);
        assert_eq!(pow_certified(-10.0, -325.0).to_bits(), (-0.0_f64).to_bits());
        assert_eq!(pow_certified(-10.0, -324.0).to_bits(), 0);
        assert_eq!(pow_certified(10.0, -323.0), 1.0e-323);
        assert_eq!(pow_certified(-1.0, 9_007_199_254_740_991.0), -1.0);
        assert_eq!(pow_certified(-1.0, 9_007_199_254_740_992.0), 1.0);
    }

    #[test]
    fn right_triangles_with_integer_sides_are_exact() {
        for (a, b, c) in [(3.0, 4.0, 5.0), (20.0, 21.0, 29.0), (119.0, 120.0, 169.0)] {
            for m in [-1074, -1030, -700, -430, -400, 0, 499, 500, 505, 1010] {
                let scale = |x: f64| scale_pow2_exact_or_ro(x, 0.0, m);
                assert_eq!(hypot_certified(scale(a), -scale(b)), scale(c), "2^{m}");
                assert_eq!(hypot_certified(-scale(b), scale(a)), scale(c), "2^{m}");
            }
        }
    }

    #[test]
    fn special_hypotenuses_follow_c99() {
        assert_eq!(hypot_certified(INF, f64::NAN), INF);
        assert_eq!(hypot_certified(f64::NAN, -INF), INF);
        assert!(hypot_certified(f64::NAN, 1.0).is_nan());
        assert_eq!(hypot_certified(-0.0, -0.0).to_bits(), 0);
        assert_eq!(hypot_certified(0.0, -5.0e-324), 5.0e-324);
        assert_eq!(hypot_certified(f64::MAX, 1.0), f64::MAX);
        assert_eq!(hypot_certified(f64::MAX, f64::MAX), INF);
    }

    #[test]
    fn cubes_of_integers_have_exact_roots() {
        for n in 1..=200_000_u32 {
            let x = f64::from(n);
            assert_eq!(cbrt_certified(x * x * x), x);
        }
        for k in -358..=341 {
            let cube = scale_pow2_exact_or_ro(1.0, 0.0, 3 * k);
            assert_eq!(cbrt_certified(-cube), -pow2_normal(k), "2^{k}");
        }
        for x in [0.0, -0.0, INF, -INF] {
            assert_eq!(cbrt_certified(x).to_bits(), x.to_bits());
        }
        assert!(cbrt_certified(f64::NAN).is_nan());
    }
}
