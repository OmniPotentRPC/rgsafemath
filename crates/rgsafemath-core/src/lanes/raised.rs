// MIT License
// Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>

//! Running sums of products that start above a large power of two.
//!
//! A [`Raised`] sum starts at `1.5 top`, where `top` is a power of two. The magnitudes of all
//! products must add up to at most `top / 4`. The rounded part `s` then never leaves the numbers
//! from `top` to `2 top`, which all are multiples of `2 h` with `h = 2^-53 top`. The difference of
//! two of them is exact, and a product moves `s` by itself and an error of at most `h`.
//!
//! In two parts, a fused operation gives this error, rounded once, and a plain sum `c` takes it
//! in. That needs four operations for a product.
//!
//! In three parts, the error is the exact sum of two numbers, and a second raised sum `t` takes
//! in both. It starts at `1.5 step top`. The errors of `t` are exact numbers as well, and `c` takes
//! in those. That needs eleven operations.
//!
//! # The certificate in two parts
//!
//! With `u = 2^-53`, the error of `s` is rounded by at most `u h`, and that also covers what
//! products near the smallest numbers lose as long as `top >= 2^-900`. After `d` products `c` is
//! at most `(d + 1) h`, so the addition of the next error is off by at most `(d + 2) u h`. For `d`
//! products from one [`settle`](Raised::settle) to the next, all of this adds up to at most
//! `d (d + 5) u h / 2`. If every such run has at most `d` products, a sum of `k` products
//! differs from `s - 1.5 top + c` by at most `k (d + 5)` times `2^-107 top`.
//!
//! # The certificate in three parts
//!
//! `t` takes in at most `(k + 1) h`. With `step = 4 u k'` for a power of two `k' >= k` it stays
//! between `step top` and twice that, as long as there are fewer than `2^50` products. All of these
//! numbers are multiples of `2 g` with `g = u step top`. A product changes `c` by at most `2 g`,
//! rounded once, so that `d` products are off by at most `d (d + 4) u g` together, and all of them
//! by at most `k (d + 4) u g`.
//!
//! # Many running sums
//!
//! [`merge`](Raised::merge) adds two sums that start from the same scale. It settles both, so that
//! only the sum of two numbers of at most `h` or `g` is rounded.
//!
//! [`ends`](Raised::ends) subtracts and adds a little more than all errors together. Both results
//! are the exact sum, correctly rounded, if they are the same number.

use super::packed::{Eight, Four};
use super::{Lanes, fast_two_sum, two_sum};

/// The relative size of half a unit in the last place.
const U: f64 = f64::EPSILON / 2.0;

/// What sums with the same number of products have in common.
#[derive(Clone, Copy)]
pub(crate) struct Errors {
    /// The second part starts at `1.5 step top`.
    step: f64,
    /// More than the largest error of a sum, for `top = 1`.
    bound: f64,
}

impl Errors {
    /// For `k` products, if each of `lanes` running sums has the same number of them or one more,
    /// and if no more than `depth` of them come between two calls of [`Raised::settle`].
    ///
    /// The bounds are `(k + 2) (d + 6) u^2 / 2` and `(k + 4) (d + 6) u^2 step`, and a little more
    /// for each lane that has to be merged. They cover the errors of the module and the rounding
    /// of `c - bound`.
    pub(crate) fn new<const THREE: bool>(k: usize, depth: usize, lanes: usize) -> Self {
        let run = depth.min(k / lanes + 1) as f64 + 6.0;
        let merges = if lanes > 1 { lanes as f64 } else { 0.0 };
        let (step, units, unit) = if THREE {
            let step = 4.0 * U * k.next_power_of_two() as f64;
            (step, (k as f64 + 4.0) * run + 8.0 * merges, U * U * step)
        } else {
            (0.0, (k as f64 + 2.0) * run + 16.0 * merges, 0.5 * U * U)
        };
        Self {
            step,
            bound: units * unit,
        }
    }
}

/// Where the sums in the lanes of a vector start, and how far they can be off.
#[derive(Clone, Copy)]
pub(crate) struct Scale<L> {
    start: L,
    step: L,
    bound: L,
}

impl<L: Lanes> Scale<L> {
    /// If `top` is zero, all products must be zeros.
    #[inline(always)]
    pub(crate) fn new(top: L, errors: Errors) -> Self {
        let start = L::splat(1.5) * top;
        Self {
            start,
            step: L::splat(errors.step) * start,
            bound: L::splat(errors.bound) * top,
        }
    }

    /// Without an error in the lanes where all products are multiples of a number that is larger
    /// than the bound. `inverse` is one divided by this number or by a smaller one, or zero if all
    /// products are zeros.
    ///
    /// What an operation rounds away is such a multiple as well, and it is below the bound. So
    /// nothing is.
    #[inline(always)]
    pub(crate) fn unless_exact(self, inverse: L) -> Self {
        let bound = self.bound.zero_where_below(self.bound * inverse, 1.0);
        Self { bound, ..self }
    }
}

impl Scale<f64> {
    /// The same scale in every lane.
    #[inline(always)]
    pub(crate) fn splat<L: Lanes>(self) -> Scale<L> {
        Scale {
            start: L::splat(self.start),
            step: L::splat(self.step),
            bound: L::splat(self.bound),
        }
    }
}

/// A running sum above an offset in every lane, in two or in `THREE` parts.
#[derive(Clone, Copy)]
pub(crate) struct Raised<L, const THREE: bool> {
    s: L,
    /// Zero in a sum of two parts.
    t: L,
    c: L,
}

impl<L: Lanes, const THREE: bool> Raised<L, THREE> {
    /// The empty sum.
    #[inline(always)]
    pub(crate) fn new(scale: Scale<L>) -> Self {
        Self {
            s: scale.start,
            t: if THREE { scale.step } else { L::splat(0.0) },
            c: L::splat(0.0),
        }
    }

    #[inline(always)]
    pub(crate) fn add_product(self, a: L, b: L) -> Self {
        let s = a.fma(b, self.s);
        if THREE {
            // `s` moves by `p + q - e - q`, and `t` by `e + q` less what `c` takes in. All of
            // these differences are exact but for the last addition of `lost`.
            let (p, q) = a.two_prod(b);
            let e = p + (self.s - s);
            let t = (self.t + e) + q;
            let lost = (e + (self.t - t)) + q;
            return Self {
                s,
                t,
                c: self.c + lost,
            };
        }
        Self {
            s,
            t: self.t,
            c: self.c + a.fma(b, self.s - s),
        }
    }

    /// Moves what fits from `c` to the part above it, without an error.
    #[inline(always)]
    pub(crate) fn settle(self) -> Self {
        if THREE {
            let (t, c) = fast_two_sum(self.t, self.c);
            return Self { s: self.s, t, c };
        }
        let (s, c) = fast_two_sum(self.s, self.c);
        Self { s, t: self.t, c }
    }

    /// The sum of the products in both sums, which start from the same `scale`.
    #[inline(always)]
    pub(crate) fn merge(self, other: Self, scale: Scale<L>) -> Self {
        let (a, b) = (self.settle(), other.settle());
        Self {
            s: a.s + (b.s - scale.start),
            t: if THREE { a.t + (b.t - scale.step) } else { a.t },
            c: a.c + b.c,
        }
    }

    /// Two numbers that are the same only if they are the sum, correctly rounded. `scale` is that
    /// of [`new`](Self::new).
    #[inline(always)]
    pub(crate) fn ends(self, scale: Scale<L>) -> [L; 2] {
        if THREE {
            /// Below all numbers but zero.
            const LEAST: f64 = f64::from_bits(1);
            let sum = self.settle();
            let (x, y) = two_sum(sum.s - scale.start, sum.t - scale.step);
            // The rounding of `y + c`, unless one of them is zero.
            let slack = (L::splat(4.0 * U * U) * x.abs())
                .zero_where_below(y.abs(), LEAST)
                .zero_where_below(sum.c.abs() + scale.bound, LEAST);
            let bound = scale.bound + slack;
            return [x + (y + (sum.c - bound)), x + (y + (sum.c + bound))];
        }
        let sum = self.s - scale.start;
        [sum + (self.c - scale.bound), sum + (self.c + scale.bound)]
    }
}

impl<E: Eight, const THREE: bool> Raised<E, THREE> {
    #[inline(always)]
    pub(crate) fn load([s, t, c]: &[[f64; 8]; 3]) -> Self {
        Self {
            s: E::load(s),
            t: if THREE { E::load(t) } else { E::splat(0.0) },
            c: E::load(c),
        }
    }

    #[inline(always)]
    pub(crate) fn store(self, [s, t, c]: &mut [[f64; 8]; 3]) {
        self.s.store(s);
        if THREE {
            self.t.store(t);
        }
        self.c.store(c);
    }

    /// The sum over the eight lanes, which all start from the same `scale`.
    #[inline(always)]
    pub(crate) fn fold8(self, scale: Scale<f64>) -> Raised<f64, THREE> {
        let ([s0, s1], [t0, t1], [c0, c1]) = (self.s.halves(), self.t.halves(), self.c.halves());
        let half = Raised::<E::Half, THREE> {
            s: s0,
            t: t0,
            c: c0,
        }
        .merge(
            Raised {
                s: s1,
                t: t1,
                c: c1,
            },
            scale.splat(),
        );
        let (s, t, c) = (half.s.array(), half.t.array(), half.c.array());
        let mut lanes = [Raised::<f64, THREE>::new(scale); 4];
        for (i, lane) in lanes.iter_mut().enumerate() {
            *lane = Raised {
                s: s[i],
                t: t[i],
                c: c[i],
            };
        }
        let [a, b, c, d] = lanes;
        a.merge(c, scale).merge(b.merge(d, scale), scale)
    }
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
