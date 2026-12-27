// MIT License
// Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>

//! Sums, products, quotients and square roots rounded to one side.
//!
//! A function with `_up` in its name returns the smallest binary64 that is not below the
//! exact result, and one with `_down` the largest that is not above it. An exact result
//! is returned with the bits of rounding to nearest, so an exact zero keeps that sign.
//!
//! A NaN, an infinite operand, a zero divisor and the root of a negative number give the
//! result of the IEEE-754 operation. An operation on finite numbers that overflows gives
//! an infinity in the direction of the overflow and [`f64::MAX`] with its sign in the
//! other direction.
//!
//! [`Interval`](crate::Interval) rounds its ends in the same way. These functions serve a
//! bound that needs one of its two sides.

use crate::cert::{add_directed, div_directed, mul_directed};
use crate::eft::two_prod;
use crate::siam::sqrt_f64;

const TWO_M900: f64 = f64::from_bits((1023 - 900) << 52);
const TWO_P200: f64 = f64::from_bits((1023 + 200) << 52);
const TWO_M100: f64 = f64::from_bits((1023 - 100) << 52);

/// Smallest number that is not below `a + b`.
#[inline]
#[must_use]
pub fn add_up(a: f64, b: f64) -> f64 {
    sum::<true>(a, b)
}

/// Largest number that is not above `a + b`.
#[inline]
#[must_use]
pub fn add_down(a: f64, b: f64) -> f64 {
    sum::<false>(a, b)
}

/// Smallest number that is not below `a - b`.
#[inline]
#[must_use]
pub fn sub_up(a: f64, b: f64) -> f64 {
    sum::<true>(a, -b)
}

/// Largest number that is not above `a - b`.
#[inline]
#[must_use]
pub fn sub_down(a: f64, b: f64) -> f64 {
    sum::<false>(a, -b)
}

/// Smallest number that is not below `a * b`.
#[inline]
#[must_use]
pub fn mul_up(a: f64, b: f64) -> f64 {
    product::<true>(a, b)
}

/// Largest number that is not above `a * b`.
#[inline]
#[must_use]
pub fn mul_down(a: f64, b: f64) -> f64 {
    product::<false>(a, b)
}

/// Smallest number that is not below `a / b`.
#[inline]
#[must_use]
pub fn div_up(a: f64, b: f64) -> f64 {
    quotient::<true>(a, b)
}

/// Largest number that is not above `a / b`.
#[inline]
#[must_use]
pub fn div_down(a: f64, b: f64) -> f64 {
    quotient::<false>(a, b)
}

/// Smallest number that is not below the square root of `x`.
#[inline]
#[must_use]
pub fn sqrt_up(x: f64) -> f64 {
    root::<true>(x)
}

/// Largest number that is not above the square root of `x`.
#[inline]
#[must_use]
pub fn sqrt_down(x: f64) -> f64 {
    root::<false>(x)
}

#[inline(always)]
fn sum<const UP: bool>(a: f64, b: f64) -> f64 {
    let nearest = a + b;
    // The sum of two finite numbers rounds to zero only when it is zero.
    if nearest == 0.0 || !a.is_finite() || !b.is_finite() {
        nearest
    } else {
        add_directed::<UP>(a, b)
    }
}

#[inline(always)]
fn product<const UP: bool>(a: f64, b: f64) -> f64 {
    if a.is_finite() && b.is_finite() {
        mul_directed::<UP>(a, b)
    } else {
        a * b
    }
}

#[inline(always)]
fn quotient<const UP: bool>(a: f64, b: f64) -> f64 {
    if a.is_finite() && b.is_finite() && b != 0.0 {
        div_directed::<UP>(a, b)
    } else {
        a / b
    }
}

#[inline(always)]
fn root<const UP: bool>(x: f64) -> f64 {
    if !(x > 0.0 && x.is_finite()) {
        return sqrt_f64(x);
    }
    // The square of a root below 2^-450 can have an error below the smallest number. The
    // root of `2^200 x` is `2^100` times that of `x`, and both are normal numbers.
    let small = x < TWO_M900;
    let scaled = if small { x * TWO_P200 } else { x };
    let nearest = sqrt_f64(scaled);
    let (square, error) = two_prod(nearest, nearest);
    // `square` is so close to `scaled` that their difference is exact. The last addition
    // rounds and keeps the sign.
    let excess = (square - scaled) + error;
    let rounded = if UP && excess < 0.0 {
        nearest.next_up()
    } else if !UP && excess > 0.0 {
        nearest.next_down()
    } else {
        nearest
    };
    if small { rounded * TWO_M100 } else { rounded }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Interval;
    use crate::cert::decode_f64;

    const TINY: f64 = f64::from_bits(1);

    struct Bits(u64);

    impl Bits {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }

        /// A finite number from all binades. Every fourth one has few significant bits,
        /// which makes exact results and results halfway between two numbers.
        fn finite(&mut self) -> f64 {
            loop {
                let mut bits = self.next();
                if self.next().is_multiple_of(4) {
                    bits &= !0 << 45;
                }
                let x = f64::from_bits(bits);
                if x.is_finite() {
                    return x;
                }
            }
        }

        /// A number whose exponent is at most 40 away from that of `x`.
        fn near(&mut self, x: f64) -> f64 {
            loop {
                let y = self.finite();
                let shift = (self.next() % 81) as i64 - 40;
                let exponent = ((x.to_bits() >> 52) & 0x7ff) as i64 + shift;
                if (0..0x7ff).contains(&exponent) {
                    let kept = y.to_bits() & !(0x7ff << 52);
                    return f64::from_bits(kept | (exponent as u64) << 52);
                }
            }
        }
    }

    fn same(got: f64, want: f64) -> bool {
        got.to_bits() == want.to_bits() || got.is_nan() && want.is_nan()
    }

    #[test]
    fn exact_results_keep_the_bits_of_rounding_to_nearest() {
        for (a, b) in [
            (1.0, 1.0),
            (1.0, -1.0),
            (0.0, -0.0),
            (-0.0, -0.0),
            (1.5, 2.0),
        ] {
            assert!(same(add_up(a, b), a + b) && same(add_down(a, b), a + b));
            assert!(same(sub_up(a, b), a - b) && same(sub_down(a, b), a - b));
            assert!(same(mul_up(a, b), a * b) && same(mul_down(a, b), a * b));
        }
        for (a, b) in [
            (3.0, 2.0),
            (-3.0, 0.5),
            (0.0, 2.0),
            (-0.0, 2.0),
            (TINY, 1.0),
        ] {
            assert!(same(div_up(a, b), a / b) && same(div_down(a, b), a / b));
        }
        for x in [0.0, -0.0, 4.0, 2.25, 1.0 / 1024.0, 4.0 * TINY] {
            assert!(same(sqrt_up(x), sqrt_f64(x)) && same(sqrt_down(x), sqrt_f64(x)));
        }
    }

    #[test]
    fn operands_that_are_not_finite_give_the_ieee_results() {
        let special = [
            f64::NAN,
            f64::INFINITY,
            f64::NEG_INFINITY,
            0.0,
            -0.0,
            1.5,
            -2.0,
        ];
        for a in special {
            for b in special {
                let exact = !a.is_finite() || !b.is_finite();
                if exact {
                    assert!(same(add_up(a, b), a + b) && same(add_down(a, b), a + b));
                    assert!(same(sub_up(a, b), a - b) && same(sub_down(a, b), a - b));
                    assert!(same(mul_up(a, b), a * b) && same(mul_down(a, b), a * b));
                }
                if exact || b == 0.0 {
                    assert!(same(div_up(a, b), a / b) && same(div_down(a, b), a / b));
                }
            }
            if !(a > 0.0 && a.is_finite()) {
                assert!(same(sqrt_up(a), sqrt_f64(a)) && same(sqrt_down(a), sqrt_f64(a)));
            }
        }
    }

    #[test]
    fn results_outside_the_range_step_to_its_ends() {
        let (max, inf) = (f64::MAX, f64::INFINITY);
        assert_eq!((add_up(max, max), add_down(max, max)), (inf, max));
        assert_eq!((sub_up(-max, max), sub_down(-max, max)), (-max, -inf));
        assert_eq!((mul_up(max, -2.0), mul_down(max, -2.0)), (-max, -inf));
        assert_eq!((div_up(max, 0.5), div_down(max, 0.5)), (inf, max));
        assert_eq!((mul_up(TINY, 0.25), mul_down(TINY, 0.25)), (TINY, 0.0));
        assert_eq!((mul_up(TINY, -0.25), mul_down(TINY, -0.25)), (0.0, -TINY));
        assert_eq!((div_up(TINY, 4.0), div_down(TINY, 4.0)), (TINY, 0.0));
    }

    #[test]
    fn the_two_sides_are_the_ends_of_an_interval() {
        let mut random = Bits(0x9e37_79b9_7f4a_7c15);
        for _ in 0..200_000 {
            let a = random.finite();
            let b = random.near(a);
            let c = random.finite();
            let (x, y, z) = (Interval::point(a), Interval::point(b), Interval::point(c));
            let ends = |i: Interval| (i.lo, i.hi);
            assert_eq!((add_down(a, b), add_up(a, b)), ends(x + y), "{a:e} + {b:e}");
            assert_eq!((sub_down(a, b), sub_up(a, b)), ends(x - y), "{a:e} - {b:e}");
            assert_eq!((mul_down(a, c), mul_up(a, c)), ends(x * z), "{a:e} * {c:e}");
            if c != 0.0 {
                assert_eq!(
                    (div_down(a, c), div_up(a, c)),
                    ends(x.div_scalar(c)),
                    "{a:e} / {c:e}"
                );
            }
        }
    }

    /// Order of the square of `r` and `x`, both positive and close to each other.
    fn square_against(r: f64, x: f64) -> core::cmp::Ordering {
        let (_, root, e) = decode_f64(r);
        let (_, value, f) = decode_f64(x);
        let square = u128::from(root) * u128::from(root);
        let shift = f - 2 * e;
        assert!((0..=106).contains(&shift), "{r:e} is no root of {x:e}");
        square.cmp(&(u128::from(value) << shift))
    }

    #[test]
    fn roots_lie_next_to_the_exact_root() {
        use core::cmp::Ordering::{Equal, Greater, Less};
        let mut random = Bits(0x2545_f491_4f6c_dd1d);
        let mut exact = 0;
        for k in 0..200_000 {
            let mut x = random.finite().abs();
            if k % 4 == 0 {
                // The square of a number of 26 bits is exact.
                let r = (random.next() >> 38) as f64 + 1.0;
                x = r * r * f64::from_bits((random.next() % 1900 + 1) << 52);
            }
            if x == 0.0 {
                continue;
            }
            let (down, up) = (sqrt_down(x), sqrt_up(x));
            if square_against(down, x) == Equal {
                exact += 1;
                assert_eq!(down, up, "{x:e}");
            } else {
                assert_eq!(square_against(down, x), Less, "{x:e}");
                assert_eq!(square_against(up, x), Greater, "{x:e}");
                assert_eq!(down.next_up(), up, "{x:e}");
            }
        }
        assert!(exact > 10_000, "{exact} exact roots");
    }

    #[test]
    fn roots_at_the_ends_of_the_range() {
        use core::cmp::Ordering::{Greater, Less};
        for x in [
            3.0 * TINY,
            f64::MIN_POSITIVE.next_up(),
            TWO_M900.next_down(),
            f64::MAX,
        ] {
            assert_eq!(square_against(sqrt_down(x), x), Less, "{x:e}");
            assert_eq!(square_against(sqrt_up(x), x), Greater, "{x:e}");
        }
    }
}
