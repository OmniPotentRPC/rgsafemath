// MIT License
// Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>

//! Running sums of products that need four operations for each product.
//!
//! A [`Raised`] sum starts at `1.5 top`, where `top` is a power of two. The magnitudes of all
//! products must add up to less than `top / 2`, with room for the roundings. The rounded part
//! `s` then never leaves the numbers from `top` to `2 top`, which all are multiples of `2 h`
//! with `h = 2^-53 top`. The difference of two of them is exact, and a fused operation gives the
//! error of adding a product, `|e| <= h`, rounded once. A second sum `c` takes in these errors.
//!
//! # The certificate
//!
//! With `u = 2^-53`, the error of one `e` is at most `u h`, and so is what products near the
//! smallest numbers lose as long as `top >= 2^-900`. After `t` products `c` is at most
//! `(t + 1) h`, so the addition of the next error is off by at most `(t + 2) u h`. For `t`
//! products from one [`settle`](Raised::settle) to the next, all of this adds up to at most
//! `t (t + 5) u h / 2`. If every such run has at most `d` products, a sum of `k` products
//! differs from `s - 1.5 top + c` by at most `k (d + 5)` times `2^-107 top`.
//!
//! [`round`](Raised::round) subtracts and adds a little more than that. Both results are the
//! exact sum, correctly rounded, if they are the same number.

use super::packed::Eight;
use super::{Lanes, fast_two_sum};

/// A running sum above an offset in every lane.
#[derive(Clone, Copy)]
pub(crate) struct Raised<L> {
    s: L,
    c: L,
}

impl<L: Lanes> Raised<L> {
    /// The empty sum. If `top` is zero, all products must be zeros.
    #[inline(always)]
    pub(crate) fn new(top: L) -> Self {
        Self {
            s: L::splat(1.5) * top,
            c: L::splat(0.0),
        }
    }

    #[inline(always)]
    pub(crate) fn add_product(self, a: L, b: L) -> Self {
        let s = a.fma(b, self.s);
        Self {
            s,
            c: self.c + a.fma(b, self.s - s),
        }
    }

    /// Moves what fits from `c` to `s`, without an error.
    #[inline(always)]
    pub(crate) fn settle(self) -> Self {
        let (s, c) = fast_two_sum(self.s, self.c);
        Self { s, c }
    }

    /// Two numbers that are the same only if they are the sum, correctly rounded. `top` is that
    /// of [`new`](Self::new), and `units` comes from [`units`].
    #[inline(always)]
    pub(crate) fn round(self, top: L, units: f64) -> [L; 2] {
        const UNIT: f64 = f64::from_bits((1023 - 107) << 52);
        let sum = self.s - L::splat(1.5) * top;
        let bound = L::splat(units * UNIT) * top;
        [sum + (self.c - bound), sum + (self.c + bound)]
    }
}

impl<E: Eight> Raised<E> {
    #[inline(always)]
    pub(crate) fn load([s, c]: &[[f64; 8]; 2]) -> Self {
        Self {
            s: E::load(s),
            c: E::load(c),
        }
    }

    #[inline(always)]
    pub(crate) fn store(self, [s, c]: &mut [[f64; 8]; 2]) {
        self.s.store(s);
        self.c.store(c);
    }
}

/// The largest error of a sum of `k` products in units of `2^-107 top`, if no more than `depth`
/// of them come between two calls of [`Raised::settle`].
///
/// This is `(k + 2) (d + 6)` for `d = min(k, depth)`. It covers the `k (d + 5)` of the module
/// and the rounding of `c - bound`, which is off by at most `u |c| <= 2 (d + 1)` units.
pub(crate) fn units(k: usize, depth: usize) -> f64 {
    (k as f64 + 2.0) * (k.min(depth) as f64 + 6.0)
}

/// A power of two above a number without a sign, and at least `2^-400`. Zero for a zero, and
/// nothing for a number from `2^480` on, an infinity or NaN.
///
/// Each factor of the products is below one of these powers. With them, `top` neither overflows
/// nor becomes too small for the errors, and what is lost with subnormal factors does not count.
#[inline(always)]
pub(crate) fn power_above(x: f64) -> Option<f64> {
    const LEAST: u64 = 1023 - 400;
    const MOST: u64 = 1023 + 480;
    let field = (x.to_bits() >> 52) + 1;
    match x.to_bits() {
        0 => Some(0.0),
        _ if field > MOST => None,
        _ => Some(f64::from_bits(field.max(LEAST) << 52)),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lanes::packed::Job;
    use crate::lanes::packed::testing::{Bits, on_every_isa};
    use crate::repro::ReproAcc;
    use alloc::vec::Vec;

    /// Eight sums of products, one in each lane.
    #[derive(Clone, Copy)]
    struct Sums<'a> {
        a: &'a [[f64; 8]],
        b: &'a [[f64; 8]],
        top: &'a [f64; 8],
        depth: usize,
    }

    impl Job for Sums<'_> {
        /// Both parts of the sums, and the two ends.
        type Out = [[f64; 8]; 4];
        #[inline(always)]
        fn run<E: Eight>(self) -> Self::Out {
            let top = E::load(self.top);
            let mut sum = Raised::new(top);
            let blocks = self.a.chunks(self.depth).zip(self.b.chunks(self.depth));
            for (a, b) in blocks {
                sum = sum.settle();
                for (a, b) in a.iter().zip(b) {
                    sum = sum.add_product(E::load(a), E::load(b));
                }
            }
            let [low, high] = sum.round(top, units(self.a.len(), self.depth));
            let mut out = [[0.0; 8]; 4];
            for (out, x) in out.iter_mut().zip([sum.s, sum.c, low, high]) {
                x.store(out);
            }
            out
        }
    }

    fn largest(x: &[[f64; 8]], lane: usize) -> f64 {
        x.iter().fold(0.0, |most, x| f64::max(most, x[lane].abs()))
    }

    /// The exact sum of `a[lane] * b[lane]` and of `others`, rounded once.
    fn exact(a: &[[f64; 8]], b: &[[f64; 8]], lane: usize, others: &[f64]) -> f64 {
        let mut sum = ReproAcc::new();
        for (a, b) in a.iter().zip(b) {
            sum.add_prod(a[lane], b[lane]);
        }
        others.iter().for_each(|&x| sum.add(x));
        sum.finalize()
    }

    #[test]
    fn the_error_stays_within_its_bound() {
        let mut bits = Bits(1);
        let (mut worst, mut certified, mut open) = (0.0, 0, 0);
        for case in 0..6000 {
            let (k, depth) = (1 + case % 97, [1, 2, 7, 256][case / 97 % 4]);
            let spread = [0, 1, 12, 60][case % 4];
            let mut numbers = || -> Vec<[f64; 8]> {
                let vector = |_| [(); 8].map(|()| bits.number(spread));
                (0..k).map(vector).collect()
            };
            let [mut a, mut b] = [numbers(), numbers()];
            if case % 3 == 0 {
                // The second half takes the first one back, but for the last bit of a factor.
                let half = k / 2;
                for i in half..2 * half {
                    a[i] = a[i - half].map(|x| -x);
                    b[i] = b[i - half].map(|x| if case % 2 == 0 { x } else { x.next_up() });
                }
            }
            let power = |x: &[[f64; 8]], lane| power_above(largest(x, lane)).unwrap();
            let terms = k.next_power_of_two() as f64;
            let top = core::array::from_fn(|lane| 4.0 * terms * power(&a, lane) * power(&b, lane));
            let results = on_every_isa(Sums {
                a: &a,
                b: &b,
                top: &top,
                depth,
            });
            let [s, c, low, high] = results[0].1;
            for (isa, other) in &results[1..] {
                let bits = |x: &[[f64; 8]; 4]| x.map(|x| x.map(f64::to_bits));
                assert_eq!(bits(other), bits(&results[0].1), "{isa}, case {case}");
            }
            for lane in 0..8 {
                assert!((top[lane]..2.0 * top[lane]).contains(&s[lane]));
                let sum = s[lane] - 1.5 * top[lane];
                let error = exact(&a, &b, lane, &[-sum, -c[lane]]).abs();
                let unit = top[lane] * f64::from_bits((1023 - 107) << 52);
                let share = error / (units(k, depth) * unit);
                assert!(share <= 1.0, "case {case}: {share}");
                worst = f64::max(worst, share);
                let want = exact(&a, &b, lane, &[]);
                if low[lane] == high[lane] {
                    certified += 1;
                    assert_eq!(low[lane].to_bits(), want.to_bits(), "case {case}");
                } else {
                    open += 1;
                    assert!((low[lane]..=high[lane]).contains(&want), "case {case}");
                }
            }
        }
        // The bound is not a wild guess, and there are sums on both sides of the certificate.
        assert!(worst > 1e-3, "{worst}");
        assert!(certified > 1000 && open > 1000, "{certified}, {open}");
    }

    #[test]
    fn a_power_is_above_its_number_and_in_range() {
        let two = |exponent: i32| f64::from_bits(((1023 + exponent) as u64) << 52);
        assert_eq!(power_above(0.0), Some(0.0));
        assert_eq!(power_above(1.0), Some(2.0));
        assert_eq!(power_above(1.5), Some(2.0));
        assert_eq!(power_above(2.0f64.next_down()), Some(2.0));
        assert_eq!(power_above(f64::from_bits(1)), Some(two(-400)));
        assert_eq!(power_above(two(-401)), Some(two(-400)));
        assert_eq!(power_above(two(-400)), Some(two(-399)));
        assert_eq!(power_above(two(480).next_down()), Some(two(480)));
        for x in [two(480), f64::MAX, f64::INFINITY, f64::NAN] {
            assert_eq!(power_above(x), None);
        }
        // The largest `top` for more products than fit in memory.
        let top = 4.0 * two(60) * two(480) * two(480);
        assert!((2.0 * top).is_finite());
    }
}
