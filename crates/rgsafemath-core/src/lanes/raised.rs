// MIT License
// Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>

//! Running sums of products that start above a large power of two.
//!
//! A [`Raised`] sum starts at `1.5 top`, where `top` is a power of two. The magnitudes of all
//! products must add up to at most `top / 4`. The rounded part `s` then never leaves the numbers
//! from `top` to `2 top`, which all are multiples of `2 h` with `h = 2^-53 top`. The difference of
//! two of them is exact, and what a product fails to add to `s` is at most `h`.
//!
//! In two parts, a fused operation gives this error, rounded once, and a plain sum `c` takes it
//! in. That needs four operations for a product.
//!
//! In three parts, the error is the exact sum of two numbers, and a second raised sum `t` takes
//! in both. It starts at `1.5 step top`. What they fail to add to `t` goes to `c`. That needs eleven
//! operations.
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
//! [`merge`](Raised::merge) adds two sums that start from the same scale, and rounds nothing but
//! the sum of both `c`. In `l` lanes of up to `d` products, all `c` together are at most
//! `l (d + 1) h` or `l (2 d + 1) g`. Fewer than `l` merges and the last use of `c` are then off by
//! at most `l^2 (d + 1) u h`, or by twice that with `g`.
//!
//! [`gather`](Raised::gather) merges the eight lanes of each of eight sums. It first takes away what
//! they start from. The lanes that are left are multiples of `2 h` or of `2 g`, and all of them
//! together are below `2^53` of these. So nothing is rounded there either.
//!
//! [`ends`](Raised::ends) subtracts and adds a little more than all errors together. Both results
//! are the exact sum, correctly rounded, if they are the same number.

use super::packed::{Eight, Four};
use super::{Lanes, fast_two_sum, two_sum};

/// Half a unit in the last place of one.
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
    /// For `k` products in `lanes` running sums, if none of them takes more than `run` products
    /// between two calls of [`Raised::settle`].
    ///
    /// In a single lane, the bounds are `(k + 4) (run + 6)` times `u^2 / 2` or `u^2 step`. This
    /// covers the errors of the module and the rounding of `c - bound`.
    pub(crate) fn new<const THREE: bool>(k: usize, run: usize, lanes: usize) -> Self {
        let (step, unit) = if THREE {
            let step = 4.0 * U * k.next_power_of_two() as f64;
            (step, U * U * step)
        } else {
            (0.0, 0.5 * U * U)
        };
        let (k, run, lanes) = (k as f64, run as f64, lanes as f64);
        let mut units = (k + 4.0) * (run + 6.0);
        if lanes > 1.0 {
            units += 2.0 * lanes * lanes * (run + 1.0);
        }
        Self {
            step,
            bound: units * unit,
        }
    }

    /// With a bound that is larger by `more`, for numbers that are up to `more * top` away from
    /// the sums.
    pub(crate) fn plus(self, more: f64) -> Self {
        let bound = self.bound + more;
        Self { bound, ..self }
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

    /// Without an error in the lanes where all products are multiples of a power of two that is
    /// larger than the bound. `inverse` is at least one divided by this power, or zero if all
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
        let t = if THREE { scale.step } else { L::splat(0.0) };
        Self {
            s: scale.start,
            t,
            c: L::splat(0.0),
        }
    }

    #[inline(always)]
    pub(crate) fn add_product(self, a: L, b: L) -> Self {
        let s = a.fma(b, self.s);
        if !THREE {
            let c = self.c + a.fma(b, self.s - s);
            return Self { s, t: self.t, c };
        }
        // The product is `p + q`, and `e + q` is what `s` misses of it. Only the last addition
        // for `lost`, which is what `t` misses, and the one for `c` are not exact.
        let (p, q) = a.two_prod(b);
        let e = p + (self.s - s);
        let t = (self.t + e) + q;
        let lost = (e + (self.t - t)) + q;
        let c = self.c + lost;
        Self { s, t, c }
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

    /// The products of both sums, which start from the same `scale`.
    #[inline(always)]
    pub(crate) fn merge(self, other: Self, scale: Scale<L>) -> Self {
        let mut t = self.t;
        if THREE {
            t = t + (other.t - scale.step);
        }
        Self {
            s: self.s + (other.s - scale.start),
            t,
            c: self.c + other.c,
        }
    }

    /// Two numbers that are the same only if they are the sum, correctly rounded. `scale` is that
    /// of [`new`](Self::new).
    #[inline(always)]
    pub(crate) fn ends(self, scale: Scale<L>) -> [L; 2] {
        if !THREE {
            let sum = self.s - scale.start;
            let bound = scale.bound;
            return [sum + (self.c - bound), sum + (self.c + bound)];
        }
        /// Above no number but zero.
        const LEAST: f64 = f64::from_bits(1);
        let sum = self.settle();
        let (x, y) = two_sum(sum.s - scale.start, sum.t - scale.step);
        // For the rounding of `y + c`, which is exact if one of them is zero.
        let slack = (L::splat(4.0 * U * U) * x.abs())
            .zero_where_below(y.abs(), LEAST)
            .zero_where_below(sum.c.abs() + scale.bound, LEAST);
        let bound = scale.bound + slack;
        [x + (y + (sum.c - bound)), x + (y + (sum.c + bound))]
    }
}

impl<E: Eight, const THREE: bool> Raised<E, THREE> {
    /// Eight sums in one. Lane `i` has the products of all lanes of `sums[i]`. All of them start from
    /// the same `scale`.
    #[inline(always)]
    pub(crate) fn gather(sums: &[Self; 8], scale: Scale<E>) -> Self {
        let zero = E::splat(0.0);
        let (mut s, mut t, mut c) = ([zero; 8], [zero; 8], [zero; 8]);
        for (i, sum) in sums.iter().enumerate() {
            s[i] = sum.s - scale.start;
            if THREE {
                t[i] = sum.t - scale.step;
            }
            c[i] = sum.c;
        }
        Self {
            s: E::totals(s) + scale.start,
            t: if THREE {
                E::totals(t) + scale.step
            } else {
                zero
            },
            c: E::totals(c),
        }
    }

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

    /// The products of all lanes, which start from the same `scale`.
    #[inline(always)]
    pub(crate) fn fold8(self, scale: Scale<f64>) -> Raised<f64, THREE> {
        let ([s, s1], [t, t1], [c, c1]) = (self.s.halves(), self.t.halves(), self.c.halves());
        let (first, last) = (
            Raised::<_, THREE> { s, t, c },
            Raised {
                s: s1,
                t: t1,
                c: c1,
            },
        );
        let four = first.merge(last, scale.splat());
        let ([s0, s1, s2, s3], [c0, c1, c2, c3]) = (four.s.array(), four.c.array());
        let [t0, t1, t2, t3] = if THREE { four.t.array() } else { [0.0; 4] };
        let even = Raised::<_, THREE> {
            s: s0,
            t: t0,
            c: c0,
        }
        .merge(
            Raised {
                s: s2,
                t: t2,
                c: c2,
            },
            scale,
        );
        let odd = Raised::<_, THREE> {
            s: s1,
            t: t1,
            c: c1,
        }
        .merge(
            Raised {
                s: s3,
                t: t3,
                c: c3,
            },
            scale,
        );
        even.merge(odd, scale)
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
    use core::ops::Range;

    /// The three parts of eight sums without what they start from, both ends, and the bound.
    type Parts = [[f64; 8]; 6];

    #[inline(always)]
    fn parts<E: Eight, const THREE: bool>(sum: Raised<E, THREE>, scale: Scale<E>) -> Parts {
        let [low, high] = sum.ends(scale);
        let parts = [
            sum.s - scale.start,
            sum.t - scale.step,
            sum.c,
            low,
            high,
            scale.bound,
        ];
        let mut out = [[0.0; 8]; 6];
        for (out, x) in out.iter_mut().zip(parts) {
            x.store(out);
        }
        out
    }

    /// Eight sums of products, one in each lane.
    #[derive(Clone, Copy)]
    struct Sums<'a, const THREE: bool> {
        a: &'a [[f64; 8]],
        b: &'a [[f64; 8]],
        top: &'a [f64; 8],
        depth: usize,
        /// For [`Scale::unless_exact`].
        inverse: f64,
    }

    impl<const THREE: bool> Job for Sums<'_, THREE> {
        type Out = Parts;
        #[inline(always)]
        fn run<E: Eight>(self) -> Parts {
            let k = self.a.len();
            let errors = Errors::new::<THREE>(k, k.min(self.depth), 1);
            let scale = Scale::new(E::load(self.top), errors);
            let scale = scale.unless_exact(E::splat(self.inverse));
            let mut sum = Raised::<E, THREE>::new(scale);
            let blocks = self.a.chunks(self.depth).zip(self.b.chunks(self.depth));
            for (a, b) in blocks {
                sum = sum.settle();
                for (a, b) in a.iter().zip(b) {
                    sum = sum.add_product(E::load(a), E::load(b));
                }
            }
            parts(sum, scale)
        }
    }

    /// All products in one sum, which sixteen lanes share.
    #[derive(Clone, Copy)]
    struct Shared<'a, const THREE: bool> {
        a: &'a [[f64; 8]],
        b: &'a [[f64; 8]],
        top: f64,
    }

    impl<const THREE: bool> Job for Shared<'_, THREE> {
        /// The same numbers in all lanes.
        type Out = Parts;
        #[inline(always)]
        fn run<E: Eight>(self) -> Parts {
            let k = self.a.len();
            let scale = Scale::new(self.top, Errors::new::<THREE>(8 * k, k.div_ceil(2), 16));
            let mut two = [Raised::<E, THREE>::new(scale.splat()); 2];
            for (t, (a, b)) in self.a.iter().zip(self.b).enumerate() {
                two[t % 2] = two[t % 2].add_product(E::load(a), E::load(b));
            }
            let sum = two[0].merge(two[1], scale.splat()).fold8(scale);
            let sum = Raised::<E, THREE> {
                s: E::splat(sum.s),
                t: E::splat(sum.t),
                c: E::splat(sum.c),
            };
            parts(sum, scale.splat())
        }
    }

    /// Eight sums, and eight lanes share each of them. All of them have the products of `a` and `b`,
    /// but the lanes start at another vector in every sum.
    #[derive(Clone, Copy)]
    struct Gathered<'a, const THREE: bool> {
        a: &'a [[f64; 8]],
        b: &'a [[f64; 8]],
        top: f64,
    }

    impl<const THREE: bool> Job for Gathered<'_, THREE> {
        type Out = Parts;
        #[inline(always)]
        fn run<E: Eight>(self) -> Parts {
            let k = self.a.len();
            let scale = Scale::new(E::splat(self.top), Errors::new::<THREE>(8 * k, k, 8));
            let mut sums = [Raised::<E, THREE>::new(scale); 8];
            for (i, sum) in sums.iter_mut().enumerate() {
                for t in 0..k {
                    let t = (t + i) % k;
                    *sum = sum.add_product(E::load(&self.a[t]), E::load(&self.b[t]));
                }
            }
            parts(Raised::gather(&sums, scale), scale)
        }
    }

    /// The parts on every kind of vector, which must have the same bits.
    fn same_parts(job: impl Job<Out = Parts> + Copy, what: &str) -> Parts {
        let results = on_every_isa(job);
        let bits = |x: &Parts| x.map(|x| x.map(f64::to_bits));
        for (isa, other) in &results[1..] {
            assert_eq!(bits(other), bits(&results[0].1), "{isa}, {what}");
        }
        results[0].1
    }

    fn largest(x: &[[f64; 8]], lane: usize) -> f64 {
        x.iter().fold(0.0, |most, x| f64::max(most, x[lane].abs()))
    }

    /// Four times the largest sum of magnitudes in a lane, or more.
    fn top_of(a: &[[f64; 8]], b: &[[f64; 8]], lane: usize) -> f64 {
        let terms = 4.0 * a.len().next_power_of_two() as f64;
        terms * power_above(largest(a, lane)).unwrap() * power_above(largest(b, lane)).unwrap()
    }

    /// The exact sum of `a[lane] * b[lane]` and of `others`, rounded once.
    fn exact(a: &[[f64; 8]], b: &[[f64; 8]], lanes: Range<usize>, others: &[f64]) -> f64 {
        let mut sum = ReproAcc::new();
        for (a, b) in a.iter().zip(b) {
            for lane in lanes.clone() {
                sum.add_prod(a[lane], b[lane]);
            }
        }
        others.iter().for_each(|&x| sum.add(x));
        sum.finalize()
    }

    /// What the sums of a test have shown.
    #[derive(Default, Debug)]
    struct Seen {
        /// The largest error, divided by its bound.
        worst: f64,
        certified: usize,
        open: usize,
    }

    impl Seen {
        /// Checks lane `lane` of `parts`, which has the products in `lanes` of `a` and `b`.
        fn check(
            &mut self,
            (a, b): (&[[f64; 8]], &[[f64; 8]]),
            lanes: Range<usize>,
            (parts, lane): (&Parts, usize),
            what: &str,
        ) {
            let [s, t, c, low, high, bound] = parts.map(|x| x[lane]);
            let share = exact(a, b, lanes.clone(), &[-s, -t, -c]).abs() / bound;
            assert!(share <= 1.0, "{what}: {share}");
            self.worst = f64::max(self.worst, share);
            let want = exact(a, b, lanes, &[]);
            if low == high {
                self.certified += 1;
                assert_eq!(low.to_bits(), want.to_bits(), "{what}");
            } else {
                self.open += 1;
                assert!((low..=high).contains(&want), "{what}");
            }
        }
    }

    /// `k` vectors for each factor. With `cancel`, the second half takes the first one back, but
    /// for the last bit of a factor in every other case.
    fn factors(bits: &mut Bits, k: usize, case: usize, cancel: bool) -> [Vec<[f64; 8]>; 2] {
        let spread = [0, 1, 12, 60, 120][case % 5];
        let mut numbers = || -> Vec<[f64; 8]> {
            let vector = |_| [(); 8].map(|()| bits.number(spread));
            (0..k).map(vector).collect()
        };
        let [mut a, mut b] = [numbers(), numbers()];
        if cancel {
            let half = k / 2;
            for i in half..2 * half {
                a[i] = a[i - half].map(|x| -x);
                b[i] = b[i - half].map(|x| {
                    if case.is_multiple_of(2) {
                        x
                    } else {
                        x.next_up()
                    }
                });
            }
        }
        [a, b]
    }

    fn errors_stay_within_their_bounds<const THREE: bool>() -> [Seen; 3] {
        let mut bits = Bits(1);
        let [mut lanes, mut shared, mut gathered] = [(); 3].map(|()| Seen::default());
        for case in 0..6000 {
            let (k, depth) = (1 + case % 97, [1, 2, 7, 256][case / 97 % 4]);
            let [a, b] = factors(&mut bits, k, case, case % 3 == 0);
            let top = core::array::from_fn(|lane| top_of(&a, &b, lane));
            let what = alloc::format!("case {case}");
            let sums = Sums::<THREE> {
                a: &a,
                b: &b,
                top: &top,
                depth,
                inverse: f64::INFINITY,
            };
            let sums = same_parts(sums, &what);
            for lane in 0..8 {
                assert!(sums[0][lane].abs() < 0.5 * top[lane]);
                lanes.check((&a, &b), lane..lane + 1, (&sums, lane), &what);
            }
            let (a, b) = (a.as_slice(), b.as_slice());
            let top = 8.0 * top.into_iter().fold(0.0, f64::max);
            let sum = same_parts(Shared::<THREE> { a, b, top }, &what);
            shared.check((a, b), 0..8, (&sum, 0), &what);
            let sums = same_parts(Gathered::<THREE> { a, b, top }, &what);
            gathered.check((a, b), 0..8, (&sums, case % 8), &what);
        }
        [lanes, shared, gathered]
    }

    #[test]
    fn sums_of_two_parts_stay_within_their_bound() {
        let [lanes, shared, gathered] = errors_stay_within_their_bounds::<false>();
        // The bound is no wild guess, and there are sums on both sides of the certificate.
        assert!(
            lanes.worst > 1e-3 && shared.worst > 1e-5,
            "{lanes:?}, {shared:?}"
        );
        assert!(gathered.worst > 1e-5, "{gathered:?}");
        for seen in [&lanes, &shared, &gathered] {
            assert!(seen.certified > 100 && seen.open > 100, "{seen:?}");
        }
    }

    #[test]
    fn sums_of_three_parts_stay_within_their_bound() {
        let [lanes, shared, gathered] = errors_stay_within_their_bounds::<true>();
        assert!(
            lanes.worst > 1e-3 && shared.worst > 1e-5,
            "{lanes:?}, {shared:?}"
        );
        assert!(gathered.worst > 1e-5, "{gathered:?}");
        for seen in [&lanes, &shared, &gathered] {
            assert!(seen.certified > 100 && seen.open > 100, "{seen:?}");
        }
    }

    /// Without an error, the ends of a sum are the same even half way between two numbers and at
    /// zero.
    fn multiples_of_a_large_number_have_no_error<const THREE: bool>() {
        let mut bits = Bits(2);
        let mut counts = [0; 3];
        for case in 0..2000 {
            let k = 2 + case % 40;
            let unit = f64::from_bits((1023 - 40 + bits.next() % 80) << 52);
            let mut small = |scale: f64| -> Vec<[f64; 8]> {
                let vector = |_| [(); 8].map(|()| ((bits.next() % 9) as f64 - 4.0) * scale);
                (0..k).map(vector).collect()
            };
            let [mut a, mut b] = [small(unit), small(1.0)];
            if case % 2 == 0 {
                // An odd number of units above 2^53 of them.
                (a[0], b[0]) = ([f64::from_bits((1023 + 53) << 52) * unit; 8], [1.0; 8]);
            } else {
                for i in 0..k / 2 {
                    (a[k - 1 - i], b[k - 1 - i]) = (a[i], b[i].map(|x| -x));
                }
                a[k / 2] = if k % 2 == 1 { [0.0; 8] } else { a[k / 2] };
            }
            let top = core::array::from_fn(|lane| top_of(&a, &b, lane));
            let run = |inverse: f64| {
                let sums = Sums::<THREE> {
                    a: &a,
                    b: &b,
                    top: &top,
                    depth: 7,
                    inverse,
                };
                same_parts(sums, "multiples")
            };
            let [with, without] = [1.0 / unit, 2.0 / f64::MIN_POSITIVE].map(run);
            for lane in 0..8 {
                let want = exact(&a, &b, lane..lane + 1, &[]);
                let [low, high] = [with[3][lane], with[4][lane]];
                assert_eq!([low, high], [want; 2], "case {case}");
                let odd = (want / unit / 2.0).fract() != 0.0;
                counts[0] += usize::from(want == 0.0);
                counts[1] += usize::from(case % 2 == 0 && !odd);
                counts[2] += usize::from(without[3][lane] != without[4][lane]);
            }
        }
        // Zeros, roundings to an even number, and sums that need to be exact.
        assert!(counts.iter().all(|&count| count > 1000), "{counts:?}");
    }

    #[test]
    fn multiples_of_a_large_number_have_no_error_in_two_parts() {
        multiples_of_a_large_number_have_no_error::<false>();
    }

    #[test]
    fn multiples_of_a_large_number_have_no_error_in_three_parts() {
        multiples_of_a_large_number_have_no_error::<true>();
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
