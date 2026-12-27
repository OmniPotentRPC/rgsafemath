// MIT License
// Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>

//! Vectors of double-double numbers.
//!
//! The pair `[hi, lo]` stands for the number `hi + lo`, where `hi` is that sum rounded to
//! binary64. It has about 106 bits. A slice of pairs is a vector, with the layout of a C array
//! of `struct { double hi, lo; }`.
//!
//! [`dd_axpy`] and [`dd_divide`] treat every element with the algorithms of Joldes, Muller and
//! Popescu (ACM Trans. Math. Softw. 44(2), 15, 2017, doi:10.1145/3121432). [`dd_dot`] is a
//! running sum with a second one for the errors (Ogita, Rump and Oishi, SIAM J. Sci. Comput.
//! 26, 2005).
//!
//! Each function returns the same bits on every CPU. The bounds are for `u = 2^-53` and for
//! numbers, products, running sums and quotients of at most `2^1020` in magnitude. Every
//! product, every dividend and every quotient has to be zero or at least `2^-960`, because the
//! error of a product is far smaller than the product and has to be a binary64 number as well.
//! An infinity or an overflow on the way can turn both words into NaN, which has no fixed bits.

use crate::lanes::packed::{Eight, Job, dispatch};
use crate::lanes::sum::{Acc, left_out};
use crate::lanes::{Lanes, fast_two_sum, two_sum};

/// `a b (1 + e)` with `|e| <= 5 u^2` (algorithm 12).
#[inline(always)]
fn times<L: Lanes>(a: (L, L), b: (L, L)) -> (L, L) {
    let (p, e) = a.0.two_prod(b.0);
    let cross = a.1.fma(b.0, a.0.fma(b.1, a.1 * b.1));
    fast_two_sum(p, e + cross)
}

/// `(a + b) (1 + e)` with `|e| <= 3 u^2 / (1 - 4 u)`, also where `a` and `b` cancel
/// (algorithm 6).
#[inline(always)]
fn plus<L: Lanes>(a: (L, L), b: (L, L)) -> (L, L) {
    let (s, e) = two_sum(a.0, b.0);
    let (t, f) = two_sum(a.1, b.1);
    let (s, e) = fast_two_sum(s, e + t);
    fast_two_sum(s, f + e)
}

/// `a / b (1 + e)` with `|e| <= 15 u^2`: algorithm 17, with the product of algorithm 9, which
/// takes four operations less. To first order the errors are `2 u^2` for that product, `2 u^2`
/// and `3 u^2` for the difference of the second words and for the sum of both differences, and
/// `3 u^2` each for the last divisor, which is `b.0` in place of `b`, and for that division.
#[inline(always)]
fn over<L: Lanes>(a: (L, L), b: (L, L)) -> (L, L) {
    let q = a.0 / b.0;
    let (p, e) = b.0.two_prod(q);
    let (p, e) = fast_two_sum(p, b.1.fma(q, e));
    fast_two_sum(q, ((a.0 - p) + (a.1 - e)) / b.0)
}

/// `y <- y + a x`.
struct Axpy<'a> {
    a: [f64; 2],
    x: &'a [[f64; 2]],
    y: &'a mut [[f64; 2]],
}

impl Job for Axpy<'_> {
    type Out = ();
    #[inline(always)]
    fn run<E: Eight>(self) {
        let Self { a, x, y } = self;
        if y.len() < 8 {
            for (&x, y) in x.iter().zip(y) {
                *y = plus::<f64>((*y).into(), times(a.into(), x.into())).into();
            }
            return;
        }
        let a = (E::splat(a[0]), E::splat(a[1]));
        // The last eight elements overlap those of the loop. They are computed from the vector as
        // it was, so an element that is written twice gets the same bits twice.
        let mut last = None;
        if let (Some((x, _)), Some((y, _))) = (left_out(x), left_out(y)) {
            last = Some(plus(E::load_pairs(y), times(a, E::load_pairs(x))));
        }
        let ((xs, _), (ys, _)) = (x.as_chunks(), y.as_chunks_mut());
        for (x, y) in xs.iter().zip(ys) {
            E::store_pairs(plus(E::load_pairs(y), times(a, E::load_pairs(x))), y);
        }
        if let (Some(last), Some(y)) = (last, y.last_chunk_mut()) {
            E::store_pairs(last, y);
        }
    }
}

/// `y <- y / a`.
struct Divide<'a> {
    y: &'a mut [[f64; 2]],
    a: [f64; 2],
}

impl Job for Divide<'_> {
    type Out = ();
    #[inline(always)]
    fn run<E: Eight>(self) {
        let Self { y, a } = self;
        if y.len() < 8 {
            for y in y {
                *y = over::<f64>((*y).into(), a.into()).into();
            }
            return;
        }
        let a = (E::splat(a[0]), E::splat(a[1]));
        // As in `Axpy`.
        let mut last = None;
        if let Some((y, _)) = left_out(y) {
            last = Some(over(E::load_pairs(y), a));
        }
        let (ys, _) = y.as_chunks_mut();
        for y in ys {
            E::store_pairs(over(E::load_pairs(y), a), y);
        }
        if let (Some(last), Some(y)) = (last, y.last_chunk_mut()) {
            E::store_pairs(last, y);
        }
    }
}

/// `x . y`. The blocks of eight elements go to two running sums in turn.
#[derive(Clone, Copy)]
struct Dot<'a> {
    x: &'a [[f64; 2]],
    y: &'a [[f64; 2]],
}

impl Job for Dot<'_> {
    type Out = [f64; 2];
    #[inline(always)]
    fn run<E: Eight>(self) -> [f64; 2] {
        let Self { x, y } = self;
        let sum = if x.len() < 8 {
            let mut sum = Acc::<f64, false>::new(0.0);
            for (&x, &y) in x.iter().zip(y) {
                sum = sum.add_dd_product(x.into(), y.into());
            }
            sum
        } else {
            let ((xs, _), (ys, _)) = (x.as_chunks::<8>(), y.as_chunks::<8>());
            let ((xs, last_x), (ys, last_y)) = (xs.as_chunks::<2>(), ys.as_chunks::<2>());
            let mut even = Acc::<E, false>::new(E::splat(0.0));
            let mut odd = even;
            for ([x, next_x], [y, next_y]) in xs.iter().zip(ys) {
                even = even.add_dd_product(E::load_pairs(x), E::load_pairs(y));
                odd = odd.add_dd_product(E::load_pairs(next_x), E::load_pairs(next_y));
            }
            if let ([x], [y]) = (last_x, last_y) {
                even = even.add_dd_product(E::load_pairs(x), E::load_pairs(y));
            }
            if let (Some((x, k)), Some((y, _))) = (left_out(x), left_out(y)) {
                let ((hi, lo), new) = (E::load_pairs(x), E::last_pairs(k));
                odd = odd.add_dd_product((hi.and(new), lo.and(new)), E::load_pairs(y));
            }
            even.merge(odd).fold8()
        };
        let (s, c) = sum.parts();
        two_sum(s, c).into()
    }
}

/// `y <- y + a x` for vectors of double-double numbers.
///
/// Every element of the result is `(y + a x (1 + d)) (1 + e)` with `|d| <= 5 u^2` and
/// `|e| <= 3 u^2 / (1 - 4 u)`.
///
/// # Panics
/// If the vectors have different lengths.
pub fn dd_axpy(a: [f64; 2], x: &[[f64; 2]], y: &mut [[f64; 2]]) {
    assert_eq!(x.len(), y.len(), "dd_axpy: x.len() != y.len()");
    dispatch(Axpy { a, x, y });
}

/// `y <- y / a` for a vector of double-double numbers.
///
/// Every element of the result is `(y / a) (1 + e)` with `|e| <= 15 u^2`.
pub fn dd_divide(y: &mut [[f64; 2]], a: [f64; 2]) {
    dispatch(Divide { y, a });
}

/// The dot product of two vectors of double-double numbers.
///
/// For `n` elements the error is below `(n / 16 + 12)^2 u^2` times the sum of all `|x[i] y[i]|`.
/// The result is a normalized pair, `[0, 0]` for empty vectors.
///
/// # Panics
/// If the vectors have different lengths.
pub fn dd_dot(x: &[[f64; 2]], y: &[[f64; 2]]) -> [f64; 2] {
    assert_eq!(x.len(), y.len(), "dd_dot: x.len() != y.len()");
    dispatch(Dot { x, y })
}

#[cfg(test)]
mod tests {
    use alloc::vec::Vec;

    use super::*;
    use crate::lanes::packed::testing::{Bits, on_every_isa};
    use crate::repro::ReproAcc;

    const UU: f64 = f64::EPSILON * f64::EPSILON / 4.0;

    /// A normalized pair whose words are up to 60 bits further apart than they have to be.
    fn pair(bits: &mut Bits, spread: u64) -> [f64; 2] {
        let hi = bits.number(spread);
        let gap = f64::from_bits((1023 - 54 - bits.next() % 61) << 52);
        fast_two_sum(hi, hi * gap * bits.number(0)).into()
    }

    fn vector(bits: &mut Bits, n: usize, spread: u64) -> Vec<[f64; 2]> {
        (0..n).map(|_| pair(bits, spread)).collect()
    }

    fn minus([hi, lo]: [f64; 2]) -> [f64; 2] {
        [-hi, -lo]
    }

    /// The sum of all `a b`, rounded once.
    fn exact(products: &[([f64; 2], [f64; 2])]) -> f64 {
        let mut sum = ReproAcc::new();
        for (a, b) in products {
            for a in a {
                for b in b {
                    sum.add_prod(*a, *b);
                }
            }
        }
        sum.finalize()
    }

    fn bits_of(v: &[[f64; 2]]) -> Vec<[u64; 2]> {
        v.iter().map(|x| x.map(f64::to_bits)).collect()
    }

    /// The elementwise kernels on copies of `y`.
    #[derive(Clone, Copy)]
    struct Steps<'a> {
        a: [f64; 2],
        x: &'a [[f64; 2]],
        y: &'a [[f64; 2]],
    }

    impl Job for Steps<'_> {
        type Out = [Vec<[f64; 2]>; 2];
        #[inline(always)]
        fn run<E: Eight>(self) -> Self::Out {
            let Self { a, x, y } = self;
            let (mut sum, mut ratio) = (y.to_vec(), y.to_vec());
            Axpy { a, x, y: &mut sum }.run::<E>();
            Divide { y: &mut ratio, a }.run::<E>();
            [sum, ratio]
        }
    }

    #[test]
    fn an_element_has_the_same_bits_at_any_place_and_on_every_isa() {
        let mut bits = Bits(11);
        for n in 0..50 {
            for spread in [0, 3, 40, 200] {
                let a = pair(&mut bits, spread);
                let (x, y) = (vector(&mut bits, n, spread), vector(&mut bits, n, spread));
                let alone = |f: &dyn Fn([f64; 2], [f64; 2]) -> (f64, f64)| -> Vec<[f64; 2]> {
                    x.iter().zip(&y).map(|(&x, &y)| f(x, y).into()).collect()
                };
                let sum = alone(&|x, y| plus(y.into(), times(a.into(), x.into())));
                let ratio = alone(&|_, y| over(y.into(), a.into()));
                for (isa, [got_sum, got_ratio]) in on_every_isa(Steps { a, x: &x, y: &y }) {
                    assert_eq!(bits_of(&got_sum), bits_of(&sum), "{isa}, {n} sums");
                    assert_eq!(bits_of(&got_ratio), bits_of(&ratio), "{isa}, {n} ratios");
                }
                let (mut got_sum, mut got_ratio) = (y.clone(), y.clone());
                dd_axpy(a, &x, &mut got_sum);
                dd_divide(&mut got_ratio, a);
                assert_eq!(bits_of(&got_sum), bits_of(&sum));
                assert_eq!(bits_of(&got_ratio), bits_of(&ratio));
            }
        }
    }

    /// Two thirds of the sums cancel, down to the last bits of the second word. Half of the
    /// products have a factor of one. They are exact, so all of the error is that of the sum.
    #[test]
    fn a_sum_keeps_its_relative_error_where_the_terms_cancel() {
        let mut bits = Bits(12);
        let one = [1.0, 0.0];
        let (mut worst, mut smallest) = (0.0_f64, f64::INFINITY);
        for case in 0..60_000 {
            let (a, x) = (pair(&mut bits, 3), pair(&mut bits, 3));
            let (a, product_error) = if case % 6 < 3 { (a, 5.001) } else { (one, 0.0) };
            let product = times::<f64>(a.into(), x.into());
            let y = match case % 3 {
                0 => pair(&mut bits, 3),
                1 => fast_two_sum(-product.0, -product.1 * (1.0 + bits.number(20))).into(),
                _ => fast_two_sum(-product.0, -product.1.next_up().next_up()).into(),
            };
            let mut got = [y];
            dd_axpy(a, &[x], &mut got);
            let got = got[0];
            assert_eq!(got[0], got[0] + got[1], "case {case} is not normalized");
            let error = exact(&[(a, x), (y, one), (minus(got), one)]).abs();
            let size = (a[0] * x[0]).abs();
            let bound = (product_error * size + 3.001 * got[0].abs()) * UU;
            assert!(error <= bound, "case {case}: {error:e} above {bound:e}");
            worst = worst.max(error / bound);
            smallest = smallest.min(got[0].abs() / size);
        }
        assert!(
            worst > 0.3,
            "the largest error is only {worst} of the bound"
        );
        assert!(smallest < 1e-30, "the terms cancel to {smallest:e} only");
    }

    /// Every other case has first words just above a power of two and second words of about
    /// half a unit in their last place. Their errors are larger than those of random pairs.
    #[test]
    fn a_ratio_stays_within_its_bound() {
        let mut bits = Bits(13);
        let mut worst = 0.0_f64;
        for case in 0..60_000 {
            let mut draw = || {
                if case % 2 == 0 {
                    return pair(&mut bits, 3);
                }
                let above = (bits.next() >> 40) as f64 * f64::EPSILON;
                [1.0 + above, 0.25 * f64::EPSILON * bits.number(0)]
            };
            let (y, a) = (draw(), draw());
            let mut got = [y];
            dd_divide(&mut got, a);
            let [hi, lo] = got[0];
            assert_eq!(hi, hi + lo, "case {case} is not normalized");
            let error = exact(&[(got[0], a), (minus(y), [1.0, 0.0])]).abs();
            let error = error / (y[0].abs() * UU);
            assert!(error <= 15.001, "case {case}: {error} u^2");
            worst = worst.max(error);
        }
        assert!(worst > 4.0, "the largest error is only {worst} u^2");
    }

    #[test]
    fn a_dot_product_has_the_same_bits_on_every_isa_and_a_small_error() {
        let mut bits = Bits(14);
        for n in (0..70_usize).chain([200, 201, 1023]) {
            for case in 0..12 {
                let spread = [0, 3, 40, 200][case % 4];
                let (mut x, mut y) = (vector(&mut bits, n, spread), vector(&mut bits, n, spread));
                if case >= 4 {
                    // Each product of the second half cancels one of the first, all but the last
                    // bits of a factor.
                    let half = n / 2;
                    for i in half..2 * half {
                        x[i] = minus(x[i - half]);
                        let [hi, lo] = y[i - half];
                        y[i] = fast_two_sum(hi, lo.next_up()).into();
                    }
                }
                let dots = on_every_isa(Dot { x: &x, y: &y });
                for (isa, dot) in &dots {
                    assert_eq!(
                        dot.map(f64::to_bits),
                        dots[0].1.map(f64::to_bits),
                        "{isa}, {n} products"
                    );
                }
                let got = dd_dot(&x, &y);
                assert_eq!(got.map(f64::to_bits), dots[0].1.map(f64::to_bits));
                assert_eq!(got[0], got[0] + got[1], "the pair is not normalized");
                let mut terms: Vec<_> = x.iter().copied().zip(y.iter().copied()).collect();
                let size: f64 = terms.iter().map(|(x, y)| (x[0] * y[0]).abs()).sum();
                terms.push((minus(got), [1.0, 0.0]));
                let error = exact(&terms).abs();
                let bound = (n as f64 / 16.0 + 12.0).powi(2) * UU * size;
                assert!(error <= bound, "{n} products: {error:e} above {bound:e}");
            }
        }
        assert_eq!(dd_dot(&[], &[]), [0.0, 0.0]);
    }

    #[test]
    #[should_panic(expected = "dd_axpy: x.len() != y.len()")]
    fn a_sum_of_vectors_with_different_lengths_is_refused() {
        dd_axpy([1.0, 0.0], &[[1.0, 0.0]], &mut []);
    }

    #[test]
    #[should_panic(expected = "dd_dot: x.len() != y.len()")]
    fn a_dot_product_of_vectors_with_different_lengths_is_refused() {
        dd_dot(&[[1.0, 0.0]], &[]);
    }
}
