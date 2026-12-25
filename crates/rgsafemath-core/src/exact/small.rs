// MIT License
// Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>

//! `A B` and `C - A B` for small matrices, with a certificate for the rounding of each output.
//!
//! For a few rows and columns, what [`certified`](super::certified) prepares takes longer than its
//! sums. Here a first loop adds up the magnitudes of the products of an output. They give the
//! power of two at which its [`Raised`] sum starts, and nothing else has to be known.
//!
//! If a certificate is missing, all outputs get sums of three parts. The last digits of the
//! entries then tell which of these sums are exact, so that zeros and ties are certain as well.
//! What is left after that needs one of the ways for products of any size.

use super::certified::{POWER, inverse_digit, inverse_digits};
use crate::lanes::Lanes;
use crate::lanes::packed::{Eight, Four, Job, dispatch, fused};
use crate::lanes::raised::{Errors, Raised, Scale};
use core::mem::MaybeUninit;

/// The largest number of rows, of inner indices and of columns.
const MOST: usize = 16;

/// `2^-400`. The product of two numbers that are not smaller is far above the smallest numbers.
const TINY: f64 = f64::from_bits((1023 - 400) << 52);

fn is_small([m, k, n]: [usize; 3]) -> bool {
    (1..=MOST).contains(&m) && (2..=MOST).contains(&k) && (1..=MOST).contains(&n) && fused()
}

/// `A B` with each output correctly rounded. If the matrices are not small, if an entry is not
/// finite, or if an output is not certain, the result is `false` and nothing is written.
pub(crate) fn product((a, b): (&[f64], &[f64]), sizes: [usize; 3], out: &mut [f64]) -> bool {
    let terms = Terms {
        a,
        b,
        c: None,
        sign: 1.0,
        sizes,
    };
    is_small(sizes)
        && (dispatch(Small::<false, false>(terms, &mut *out))
            || dispatch(Small::<true, true>(terms, out)))
}

/// `C - A B` in the same way as [`product`].
pub(super) fn residual(
    (a, b, c): (&[f64], &[f64], &[f64]),
    sizes: [usize; 3],
    out: &mut [f64],
) -> bool {
    let terms = Terms {
        a,
        b,
        c: Some(c),
        sign: -1.0,
        sizes,
    };
    // The entry of `C` often cancels almost all of the products.
    is_small(sizes)
        && (dispatch(Small::<true, false>(terms, &mut *out))
            || dispatch(Small::<true, true>(terms, out)))
}

/// The outputs are `sign (A B - C)`.
#[derive(Clone, Copy)]
struct Terms<'a> {
    a: &'a [f64],
    b: &'a [f64],
    c: Option<&'a [f64]>,
    sign: f64,
    sizes: [usize; 3],
}

/// Computes all outputs with sums of `THREE` parts or of two, and with or without a look at the
/// last `DIGITS` of the entries.
struct Small<'a, const THREE: bool, const DIGITS: bool>(Terms<'a>, &'a mut [f64]);

/// Vectors for `N` neighbouring columns.
trait Columns<const N: usize>: Lanes {
    fn load(from: &[f64; N]) -> Self;
    fn store(self, to: &mut [f64; N]);
    /// See [`Four::agree`].
    fn agree(self, other: Self) -> (Self, bool);
}

impl<F: Four> Columns<4> for F {
    #[inline(always)]
    fn load(from: &[f64; 4]) -> Self {
        Four::load(from)
    }
    #[inline(always)]
    fn store(self, to: &mut [f64; 4]) {
        *to = self.array();
    }
    #[inline(always)]
    fn agree(self, other: Self) -> (Self, bool) {
        Four::agree(self, other)
    }
}

impl<E: Eight> Columns<8> for E {
    #[inline(always)]
    fn load(from: &[f64; 8]) -> Self {
        Eight::load(from)
    }
    #[inline(always)]
    fn store(self, to: &mut [f64; 8]) {
        Eight::store(self, to);
    }
    #[inline(always)]
    fn agree(self, other: Self) -> (Self, bool) {
        Eight::agree(self, other)
    }
}

/// Up to `N` values. The others are never written, which saves time.
struct Few<T, const N: usize> {
    values: [MaybeUninit<T>; N],
    len: usize,
}

impl<T: Copy, const N: usize> Few<T, N> {
    #[inline(always)]
    fn new() -> Self {
        Self {
            values: [MaybeUninit::uninit(); N],
            len: 0,
        }
    }

    #[inline(always)]
    fn push(&mut self, value: T) {
        self.values[self.len] = MaybeUninit::new(value);
        self.len += 1;
    }

    #[inline(always)]
    fn values(&self) -> &[T] {
        // Safety: `push` has written the first `len` values.
        unsafe { core::slice::from_raw_parts(self.values.as_ptr().cast(), self.len) }
    }
}

/// The first `N` numbers. The last one takes the place of those that are missing.
#[inline(always)]
fn start_of<const N: usize>(from: &[f64]) -> [f64; N] {
    match from.first_chunk() {
        Some(start) => *start,
        None => core::array::from_fn(|j| from[j.min(from.len() - 1)]),
    }
}

/// Whether every number is zero or at least [`TINY`].
fn none_is_tiny(numbers: &[f64]) -> bool {
    // Zero comes last in this order.
    let place = |x: f64| (x.to_bits() << 1).wrapping_sub(1);
    let fold = |all, x: &f64| all & (place(*x) >= place(TINY));
    numbers.iter().fold(true, fold)
}

impl<const THREE: bool, const DIGITS: bool> Job for Small<'_, THREE, DIGITS> {
    /// Whether every output has a certificate.
    type Out = bool;
    #[inline(always)]
    fn run<E: Eight>(self) -> bool {
        let [_, _, n] = self.0.sizes;
        if n <= 4 {
            self.compute::<E::Half, 4>()
        } else {
            self.compute::<E, 8>()
        }
    }
}

impl<const THREE: bool, const DIGITS: bool> Small<'_, THREE, DIGITS> {
    #[inline(always)]
    fn compute<V: Columns<N>, const N: usize>(self) -> bool {
        let Self(
            Terms {
                a,
                b,
                c,
                sign,
                sizes,
            },
            out,
        ) = self;
        let [m, k, n] = sizes;
        let with_c = c.is_some();
        let (zero, sign) = (V::splat(0.0), V::splat(sign));
        let errors = Errors::new::<THREE>(k + 1, k + 1, 1);
        let mut outputs = Few::<V, { 2 * MOST }>::new();
        // Its sign bits tell that no sum of magnitudes is below `TINY^2`.
        let mut large = V::splat_bits(u64::MAX);

        // Where a row has too few columns for a vector, the next lanes belong to the next row.
        for first in (0..n.div_ceil(N)).rev().map(|group| N * group) {
            let mut rows_b = Few::<[V; 2], MOST>::new();
            for t in 0..k {
                let b = V::load(&start_of(&b[t * n + first..]));
                rows_b.push([b, b.abs()]);
            }
            let rows_b = rows_b.values();
            let mut of_b = zero;
            if DIGITS {
                let rows = (0..k).map(|t| start_of(&b[t * n + first..]));
                of_b = V::load(&inverse_digits(rows));
            }
            for i in 0..m {
                let a = &a[i * k..][..k];
                let entries = c.map_or([0.0; N], |c| start_of(&c[i * n + first..]));
                let c = V::load(&entries);
                let mut magnitudes = c.abs();
                for (&a, [_, b]) in a.iter().zip(rows_b) {
                    magnitudes = V::splat(a).abs().fma(*b, magnitudes);
                }
                large = large.and_not(magnitudes.sub_bits((TINY * TINY).to_bits()));

                // This is more than four times their sum, in spite of the rounding errors.
                let top = (V::splat(10.0) * magnitudes).and(V::splat_bits(POWER));
                let mut scale = Scale::new(top, errors);
                let mut sum = Raised::<V, THREE>::new(scale);
                if with_c {
                    sum = sum.add_product(c, V::splat(-1.0));
                }
                for (&a, [b, _]) in a.iter().zip(rows_b) {
                    sum = sum.add_product(V::splat(a), *b);
                }
                if DIGITS {
                    let of_c = V::load(&inverse_digits([entries].into_iter()));
                    scale = scale.unless_exact(V::splat(inverse_digit(a)).fma(of_b, of_c));
                }
                let [low, high] = sum.ends(scale);
                let (output, open) = low.fma(sign, zero).agree(high.fma(sign, zero));
                if open {
                    return false;
                }
                outputs.push(output);
            }
        }
        // Without tiny entries, a smaller sum of magnitudes is that of an output without products.
        if !large.all_negative() && ![a, b, c.unwrap_or(&[])].into_iter().all(none_is_tiny) {
            return false;
        }

        // The lanes for the next row are written first, and its own outputs take their place.
        let mut outputs = outputs.values().iter();
        for first in (0..n.div_ceil(N)).rev().map(|group| N * group) {
            for (i, output) in (0..m).zip(&mut outputs) {
                let out = &mut out[i * n + first..];
                if let Some(out) = out.first_chunk_mut() {
                    output.store(out);
                } else {
                    let mut last = [0.0; N];
                    output.store(&mut last);
                    out.iter_mut().zip(last).for_each(|(out, x)| *out = x);
                }
            }
        }
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cert::exact_dot_f64;
    use crate::lanes::packed::testing::{Bits, on_every_isa};
    use crate::siam::ldexp_f64;
    use alloc::{vec, vec::Vec};

    /// Bits that no output has.
    const UNTOUCHED: f64 = f64::from_bits(0x7ff8_0000_dead_beef);

    /// The outputs after a call, and whether they have their certificates.
    #[derive(Clone, Copy)]
    struct Outputs<'a, const THREE: bool, const DIGITS: bool>(Terms<'a>);

    impl<const THREE: bool, const DIGITS: bool> Job for Outputs<'_, THREE, DIGITS> {
        type Out = (bool, Vec<u64>);
        #[inline(always)]
        fn run<E: Eight>(self) -> Self::Out {
            let [m, _, n] = self.0.sizes;
            let mut out = vec![UNTOUCHED; m * n];
            let done = Small::<THREE, DIGITS>(self.0, &mut out).run::<E>();
            (done, out.iter().map(|x| x.to_bits()).collect())
        }
    }

    /// The outputs from big integers.
    fn exact(terms: &Terms) -> Vec<u64> {
        let Terms {
            a,
            b,
            c,
            sign,
            sizes: [_, k, n],
        } = *terms;
        let mut out = Vec::new();
        for (i, row) in a.chunks_exact(k).enumerate() {
            let left = [row, &[c.map_or(0.0, |_| -1.0)]].concat();
            for j in 0..n {
                let column = b[j..].iter().step_by(n).map(|b| sign * b);
                let entry = c.map_or(0.0, |c| sign * c[i * n + j]);
                let right: Vec<f64> = column.chain([entry]).collect();
                out.push(exact_dot_f64(&left, &right).to_bits());
            }
        }
        out
    }

    /// Checks a call on every kind of vector, and returns whether the outputs are certain.
    fn certain<const THREE: bool, const DIGITS: bool>(
        terms: Terms,
        want: &[u64],
        what: &str,
    ) -> bool {
        let results = on_every_isa(Outputs::<THREE, DIGITS>(terms));
        for (isa, (done, out)) in &results {
            assert_eq!(*done, results[0].1.0, "{isa}, {what}");
            if *done {
                assert_eq!(out, want, "{isa}, {what}");
            } else {
                let untouched = |x: &u64| *x == UNTOUCHED.to_bits();
                assert!(out.iter().all(untouched), "{isa}, {what}");
            }
        }
        results[0].1.0
    }

    const KINDS: usize = 9;

    fn operand(bits: &mut Bits, len: usize, kind: usize) -> Vec<f64> {
        let entry = |_| {
            let zero = bits.next() % 3 == 0;
            match kind {
                // Ordinary numbers.
                0 => bits.number(2),
                1 => bits.number(20),
                // Integers, whose products often cancel each other.
                2 => (bits.next() % 9) as f64 - 4.0,
                // Many zeros of both signs.
                3 if zero => 0.0 * bits.number(1),
                3 => bits.number(5),
                // Numbers with one digit.
                4 => ldexp_f64(1.0, (bits.next() % 80) as i32 - 40),
                5 => bits.number(200),
                // Products around the smallest numbers.
                6 if zero => 0.0,
                6 => bits.number(20) * ldexp_f64(1.0, -540),
                // Sums that are too large.
                7 => bits.number(3) * ldexp_f64(1.0, 511),
                _ => bits.number(1000),
            }
        };
        (0..len).map(entry).collect()
    }

    #[test]
    fn every_output_is_the_exact_sum_rounded_once() {
        let mut bits = Bits(11);
        // For every kind of operand, and for `A B`, for `C - A B` with the rounded product, with any
        // `C` and with zeros: how many products the first and the second call decide, and how many
        // they leave.
        let mut counts = [[[0; 3]; KINDS]; 4];
        for case in 0..150 * KINDS {
            let mut size = |least: u64| (least + bits.next() % (17 - least)) as usize;
            let mut sizes = [size(1), size(2), size(1)];
            if case / KINDS % 3 == 0 {
                sizes = sizes.map(|size| 2 + size % 3);
            }
            let ([m, k, n], kind) = (sizes, case % KINDS);
            let (a, b) = (
                operand(&mut bits, m * k, kind),
                operand(&mut bits, k * n, kind),
            );
            let (a, b) = (a.as_slice(), b.as_slice());
            let product = Terms {
                a,
                b,
                c: None,
                sign: 1.0,
                sizes,
            };
            let want = exact(&product);
            let what = alloc::format!("{sizes:?}, kind {kind}");
            let first = certain::<false, false>(product, &want, &what);
            let second = certain::<true, true>(product, &want, &what);
            let count = |counts: &mut [i32; 3], [first, second]: [bool; 2]| {
                counts[if first { 0 } else { 2 - usize::from(second) }] += 1;
            };
            count(&mut counts[0][kind], [first, second]);

            let rounded: Vec<f64> = want.iter().map(|&x| f64::from_bits(x)).collect();
            let any = operand(&mut bits, m * n, kind);
            let zeros = vec![-0.0; m * n];
            for (which, c) in [rounded, any, zeros].iter().enumerate() {
                if !c.iter().all(|c| c.is_finite()) {
                    continue;
                }
                let residual = Terms {
                    c: Some(c.as_slice()),
                    sign: -1.0,
                    ..product
                };
                let (want, what) = (exact(&residual), alloc::format!("{what}, C {which}"));
                let first = certain::<true, false>(residual, &want, &what);
                let second = certain::<true, true>(residual, &want, &what);
                count(&mut counts[1 + which][kind], [first, second]);
            }
        }
        for (which, counts) in counts.iter().enumerate() {
            let [ordinary, near, integers, sparse, digits, _, _, huge, _] = counts;
            // The first call is enough for numbers of similar size, with or without zeros.
            for [_, second, left] in [ordinary, near, sparse] {
                assert!(*second <= 2 && *left == 0, "{which}: {counts:?}");
            }
            // The second one is there for zeros and ties.
            for [_, second, left] in [integers, digits] {
                assert!(*second > 5 && *left == 0, "{which}: {counts:?}");
            }
            assert!(huge[2] > 5 || which > 0, "{which}: {counts:?}");
        }
    }

    #[test]
    fn larger_matrices_and_single_products_are_left() {
        for sizes in [[17, 2, 2], [2, 17, 2], [2, 2, 17], [2, 1, 2]] {
            let [m, k, n] = sizes;
            let (a, b, mut out) = (vec![1.0; m * k], vec![1.0; k * n], vec![UNTOUCHED; m * n]);
            assert!(!product((&a, &b), sizes, &mut out));
            assert!(!residual((&a, &b, &vec![1.0; m * n]), sizes, &mut out));
            assert!(out.iter().all(|x| x.to_bits() == UNTOUCHED.to_bits()));
        }
    }

    #[test]
    fn entries_that_are_not_finite_leave_everything_as_it_is() {
        for x in [f64::INFINITY, f64::NEG_INFINITY, f64::NAN] {
            for n in [1, 3, 4, 5, 8, 11] {
                let (a, b, c) = (vec![0.0; 6], vec![0.0; 3 * n], vec![0.0; 2 * n]);
                for at in 0..6 + 5 * n {
                    let (mut a, mut b, mut c) = (a.clone(), b.clone(), c.clone());
                    let mut all = a.iter_mut().chain(&mut b).chain(&mut c);
                    *all.nth(at).unwrap() = x;
                    let sizes = [2, 3, n];
                    let mut out = vec![UNTOUCHED; 2 * n];
                    assert!(!residual((&a, &b, &c), sizes, &mut out));
                    if at < 6 + 3 * n {
                        assert!(!product((&a, &b), sizes, &mut out));
                    }
                    assert!(out.iter().all(|x| x.to_bits() == UNTOUCHED.to_bits()));
                }
            }
        }
    }

    /// A product can be too small for its magnitude to count.
    #[test]
    fn a_product_that_vanishes_is_not_taken_for_zero() {
        let tiny = ldexp_f64(1.0, -600);
        let mut out = [UNTOUCHED; 2];
        for a in [[tiny, 0.0], [tiny, tiny]] {
            let done = product((&a, &[tiny, 0.0, 0.0, 0.0]), [1, 2, 2], &mut out);
            assert!(!done && out[0].to_bits() == UNTOUCHED.to_bits());
        }
        // Without such a product, zeros of any sign give a zero.
        let done = product((&[-0.0, 1.0], &[1.0, -1.0, -0.0, 0.0]), [1, 2, 2], &mut out);
        assert_eq!((done, out.map(f64::to_bits)), (fused(), [0; 2]));
    }
}
