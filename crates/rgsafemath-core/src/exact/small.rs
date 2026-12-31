// MIT License
// Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>

//! `A B` and `C - A B` for small matrices, with a certificate for the rounding of each output.
//!
//! For a few rows and columns, what [`certified`](super::certified) prepares takes longer than its
//! sums. Here a first loop adds up the magnitudes of the products of an output. They give the
//! power of two at which its [`Raised`] sum starts, however far apart the entries are, and nothing
//! else has to be known.
//!
//! If the two ends of a sum differ, the last digits of the entries tell whether it has an error at
//! all. That is how zeros and ties get their certificates. If this does not help, all outputs get
//! sums of three parts. What is left after that needs one of the ways for products of any size.

use super::certified::{POWER, inverse_digit, inverse_digits};
use crate::lanes::Lanes;
use crate::lanes::packed::{Eight, Four, Job, dispatch, fused, has_wide_registers};
use crate::lanes::raised::{Errors, Raised, Scale};
use core::mem::MaybeUninit;

/// The largest number of rows, of inner indices and of columns.
const MOST: usize = 32;

/// The largest number of products. With more of them, preparations pay.
const MOST_PRODUCTS: usize = 32 * 32 * 32;

/// `2^-400`. The product of two numbers that are not smaller is far above the smallest numbers.
const TINY: f64 = f64::from_bits((1023 - 400) << 52);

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
    is_small(sizes) && terms.compute(out)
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
    is_small(sizes) && terms.compute(out)
}

fn is_small([m, k, n]: [usize; 3]) -> bool {
    (2..=MOST).contains(&k)
        && (1..=MOST).contains(&m)
        && (1..=MOST).contains(&n)
        && m * k * n <= MOST_PRODUCTS
        // A single row or column of outputs cannot keep the CPU busy for long.
        && k <= 4 * (m + n)
        && fused()
}

/// The outputs are `sign (A B - C)`, for `m` rows, `k` inner indices and `n` columns.
#[derive(Clone, Copy)]
struct Terms<'a> {
    a: &'a [f64],
    b: &'a [f64],
    c: Option<&'a [f64]>,
    sign: f64,
    sizes: [usize; 3],
}

impl Terms<'_> {
    /// Computes all outputs, and returns whether they are certain. If not, nothing is written.
    fn compute(self, out: &mut [f64]) -> bool {
        let [m, _, n] = self.sizes;
        let lanes = if has_wide_registers() { 8 } else { 4 };
        if n <= NARROW && 2 * n * m.div_ceil(lanes) <= m {
            return self.compute_transposed(out);
        }
        dispatch(Small::<false>(self, &mut *out)) || dispatch(Small::<true>(self, out))
    }

    /// The same for few columns. As the rows of the transposed product, they take fewer vectors.
    #[inline(never)]
    fn compute_transposed(self, out: &mut [f64]) -> bool {
        let [m, k, n] = self.sizes;
        let mut a = [MaybeUninit::uninit(); MOST * MOST];
        let mut b = [MaybeUninit::uninit(); MOST * NARROW];
        let mut c = [MaybeUninit::uninit(); MOST * NARROW];
        let terms = Terms {
            a: transpose(self.b, n, &mut b),
            b: transpose(self.a, k, &mut a),
            c: self.c.map(|entries| transpose(entries, n, &mut c)),
            sizes: [n, k, m],
            ..self
        };
        let mut rows = [0.0; MOST * NARROW];
        let rows = &mut rows[..out.len()];
        if !terms.compute(rows) {
            return false;
        }
        for (j, row) in rows.chunks_exact(m).enumerate() {
            let column = out[j..].iter_mut().step_by(n);
            column.zip(row).for_each(|(out, x)| *out = *x);
        }
        true
    }
}

/// The most columns for [`Terms::compute_transposed`].
const NARROW: usize = 4;

/// Copies the columns of `from`, which has `n` of them, one after the other.
#[inline(always)]
fn transpose<'a>(from: &[f64], n: usize, to: &'a mut [MaybeUninit<f64>]) -> &'a [f64] {
    let mut places = to.iter_mut();
    for j in 0..n {
        for (x, to) in from[j..].iter().step_by(n).zip(&mut places) {
            to.write(*x);
        }
    }
    // Safety: each number is in one column, so there are as many places with a number.
    unsafe { written(&to[..from.len()]) }
}

// Arrays of a constant size are often much larger than what a product needs of them. It would take
// too long to write all of them first.

/// All of the values.
///
/// # Safety
/// They have been written.
#[inline(always)]
unsafe fn written<T>(values: &[MaybeUninit<T>]) -> &[T] {
    // Safety: both types have the same layout.
    unsafe { core::slice::from_raw_parts(values.as_ptr().cast(), values.len()) }
}

/// Vectors for `N` neighbours in a row.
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

/// The first `N` numbers. If there are fewer, the first one stands in for the others.
#[inline(always)]
fn start_of<const N: usize>(from: &[f64]) -> [f64; N] {
    if let Some(start) = from.first_chunk() {
        return *start;
    }
    let mut start = [from[0]; N];
    for (j, x) in start.iter_mut().enumerate() {
        if let Some(from) = from.get(j) {
            *x = *from;
        }
    }
    start
}

/// Writes the first of the `N` numbers, as many as there is room for.
#[inline(always)]
fn write_start<V: Columns<N>, const N: usize>(numbers: V, to: &mut [f64]) {
    if let Some(to) = to.first_chunk_mut() {
        return numbers.store(to);
    }
    let mut array = [0.0; N];
    numbers.store(&mut array);
    for (j, x) in array.iter().enumerate() {
        if let Some(to) = to.get_mut(j) {
            *to = *x;
        }
    }
}

/// Whether every number is zero or at least [`TINY`].
fn none_is_tiny(numbers: &[f64]) -> bool {
    // Zero comes last in this order.
    let place = |x: f64| (x.to_bits() << 1).wrapping_sub(1);
    let fold = |all, x: &f64| all & (place(*x) >= place(TINY));
    numbers.iter().fold(true, fold)
}

/// Computes all outputs with sums of two or of `THREE` parts, and returns whether they are certain.
/// If not, nothing is written.
struct Small<'a, const THREE: bool>(Terms<'a>, &'a mut [f64]);

impl<const THREE: bool> Job for Small<'_, THREE> {
    type Out = bool;
    #[inline(always)]
    fn run<E: Eight>(self) -> bool {
        let [_, k, n] = self.0.sizes;
        // With few inner indices, the CPU can go on with the next row while it adds the last
        // products of one. Otherwise there are as many rows of sums as registers for them.
        if n <= 4 {
            self.compute::<E::Half, 4, 1>()
        } else if k <= 8 {
            self.compute::<E, 8, 1>()
        } else if E::REGISTERS >= 32 && !THREE {
            self.compute::<E, 8, 4>()
        } else {
            self.compute::<E, 8, 2>()
        }
    }
}

impl<const THREE: bool> Small<'_, THREE> {
    /// Computes the outputs in vectors of `N` neighbours, and `R` rows of them at the same time.
    #[inline(always)]
    fn compute<V: Columns<N>, const N: usize, const R: usize>(self) -> bool {
        let Self(terms, out) = self;
        let Terms { a, b, c, sizes, .. } = terms;
        let [m, k, n] = sizes;
        let mut rows_b = [MaybeUninit::<[V; 2]>::uninit(); MOST];
        let mut outputs = [MaybeUninit::<V>::uninit(); MOST * MOST / 8];
        let mut count = 0;
        // The sign bits tell that no sum of magnitudes is below `TINY^2`.
        let mut large = V::splat_bits(u64::MAX);

        // Where a row has too few columns for a vector, trailing lanes repeat column `first` of
        // the same row so every lane computes a real output of the matrix product.
        for first in (0..n.div_ceil(N)).rev().map(|strip| N * strip) {
            for (t, row) in rows_b[..k].iter_mut().enumerate() {
                let entries = V::load(&start_of(&b[t * n + first..(t + 1) * n]));
                row.write([entries, entries.abs()]);
            }
            let strip = Strip {
                terms,
                first,
                // Safety: the loop has written all of them.
                rows_b: unsafe { written(&rows_b[..k]) },
            };
            let (mut row, mut digits) = (0, None);
            while row < m {
                if R > 1 && m - row >= R {
                    let Some(tile) = strip.tile::<THREE, R>(row, &mut large, &mut digits) else {
                        return false;
                    };
                    for output in &tile {
                        outputs[count].write(*output);
                        count += 1;
                    }
                    row += R;
                } else {
                    let Some([output]) = strip.tile::<THREE, 1>(row, &mut large, &mut digits)
                    else {
                        return false;
                    };
                    outputs[count].write(output);
                    count += 1;
                    row += 1;
                }
            }
        }
        // Without tiny entries, a smaller sum of magnitudes is that of an output without products.
        if !large.all_negative() && ![a, b, c.unwrap_or(&[])].into_iter().all(none_is_tiny) {
            return false;
        }

        // The lanes for the next row are written first, and its own outputs take their place.
        // Safety: the first `count` of them have been written.
        let mut outputs = unsafe { written(&outputs[..count]) }.iter();
        for first in (0..n.div_ceil(N)).rev().map(|strip| N * strip) {
            for (row, output) in (0..m).zip(&mut outputs) {
                write_start(*output, &mut out[row * n + first..]);
            }
        }
        true
    }
}

/// `N` neighbouring columns of the outputs.
#[derive(Clone, Copy)]
struct Strip<'a, V, const N: usize> {
    terms: Terms<'a>,
    first: usize,
    /// The entries of `B` in these columns, and their magnitudes.
    rows_b: &'a [[V; 2]],
}

impl<V: Columns<N>, const N: usize> Strip<'_, V, N> {
    /// The outputs in `R` rows from `row` on, if they are certain.
    ///
    /// Every loop over these rows has a constant number of steps. Only then do the sums stay in
    /// registers alone.
    #[inline(always)]
    fn tile<const THREE: bool, const R: usize>(
        self,
        row: usize,
        large: &mut V,
        digits: &mut Option<[f64; N]>,
    ) -> Option<[V; R]> {
        let Terms { a, c, sign, .. } = self.terms;
        let (n, k) = (self.terms.sizes[2], self.rows_b.len());
        let mut rows_a = [&a[..0]; R];
        let mut entries = [V::splat(0.0); R];
        for r in 0..R {
            rows_a[r] = &a[(row + r) * k..][..k];
            if let Some(c) = c {
                entries[r] = V::load(&start_of(&c[(row + r) * n + self.first..(row + r + 1) * n]));
            }
        }

        let mut magnitudes = [V::splat(0.0); R];
        for r in 0..R {
            magnitudes[r] = entries[r].abs();
        }
        for t in 0..k {
            let [_, b] = self.rows_b[t];
            for r in 0..R {
                magnitudes[r] = V::splat(rows_a[r][t]).abs().fma(b, magnitudes[r]);
            }
        }
        let errors = Errors::new::<THREE>(k + 1, k + 1, 1);
        let mut scales = [Scale::new(magnitudes[0], errors); R];
        let mut sums = [Raised::<V, THREE>::new(scales[0]); R];
        for r in 0..R {
            *large = large.and_not(magnitudes[r].sub_bits((TINY * TINY).to_bits()));
            // This is more than four times the sum, in spite of its rounding errors.
            let top = (V::splat(10.0) * magnitudes[r]).and(V::splat_bits(POWER));
            scales[r] = Scale::new(top, errors);
            sums[r] = Raised::new(scales[r]);
            if c.is_some() {
                sums[r] = sums[r].add_product(entries[r], V::splat(-1.0));
            }
        }
        for t in 0..k {
            let [b, _] = self.rows_b[t];
            for r in 0..R {
                sums[r] = sums[r].add_product(V::splat(rows_a[r][t]), b);
            }
        }

        let (sign, zero) = (V::splat(sign), V::splat(0.0));
        let (mut tile, mut open) = ([zero; R], false);
        for r in 0..R {
            let [low, high] = sums[r].ends(scales[r]);
            let (output, differ) = low.fma(sign, zero).agree(high.fma(sign, zero));
            tile[r] = output;
            open |= differ;
        }
        if open {
            for r in 0..R {
                let inverse = inverse_of_digits(&self.terms, [row + r, self.first], digits);
                let [low, high] = sums[r].ends(scales[r].unless_exact(V::load(&inverse)));
                let (output, differ) = low.fma(sign, zero).agree(high.fma(sign, zero));
                if differ {
                    return None;
                }
                tile[r] = output;
            }
        }
        Some(tile)
    }
}

/// At least one divided by the last digit of the terms, for `N` neighbouring outputs in a `row` from
/// the `first` one on. `of_b` keeps the part of the columns of `B` for other rows.
///
/// The last digit is the largest power of two that divides all of the terms.
#[cold]
#[inline(never)]
fn inverse_of_digits<const N: usize>(
    terms: &Terms,
    [row, first]: [usize; 2],
    of_b: &mut Option<[f64; N]>,
) -> [f64; N] {
    let [_, k, n] = terms.sizes;
    let of_b = of_b.get_or_insert_with(|| {
        inverse_digits((0..k).map(|t| start_of(&terms.b[t * n + first..(t + 1) * n])))
    });
    let of_a = inverse_digit(&terms.a[row * k..][..k]);
    let of_c = terms.c.map_or([0.0; N], |c| {
        inverse_digits([start_of(&c[row * n + first..(row + 1) * n])].into_iter())
    });
    let mut inverse = of_c;
    for (inverse, of_b) in inverse.iter_mut().zip(of_b) {
        *inverse += of_a * *of_b;
    }
    inverse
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

    fn is_untouched(out: &[f64]) -> bool {
        out.iter().all(|x| x.to_bits() == UNTOUCHED.to_bits())
    }

    fn terms<'a>(
        (a, b): (&'a [f64], &'a [f64]),
        c: Option<&'a [f64]>,
        sizes: [usize; 3],
    ) -> Terms<'a> {
        let sign = if c.is_some() { -1.0 } else { 1.0 };
        Terms {
            a,
            b,
            c,
            sign,
            sizes,
        }
    }

    /// All outputs, if they are certain.
    #[derive(Clone, Copy)]
    struct Outputs<'a, const THREE: bool>(Terms<'a>);

    impl<const THREE: bool> Job for Outputs<'_, THREE> {
        type Out = Option<Vec<f64>>;
        #[inline(always)]
        fn run<E: Eight>(self) -> Self::Out {
            let [m, _, n] = self.0.sizes;
            let mut out = vec![UNTOUCHED; m * n];
            let done = Small::<THREE>(self.0, &mut out).run::<E>();
            assert!(done || is_untouched(&out));
            done.then_some(out)
        }
    }

    /// Checks the outputs with every kind of vector, of two and of three parts, and by rows or by
    /// columns. Returns whether three parts are always enough.
    fn certain(terms: Terms, want: &[f64], what: &str) -> bool {
        let two = on_every_isa(Outputs::<false>(terms));
        let three = on_every_isa(Outputs::<true>(terms));
        let mut out = vec![UNTOUCHED; want.len()];
        let done = terms.compute(&mut out);
        let certain = three.iter().all(|(_, out)| out.is_some());
        assert!(done || !certain && is_untouched(&out), "{what}");
        let any = [("any vectors", done.then_some(out))];
        for (isa, out) in two.iter().chain(&three).chain(&any) {
            let Some(out) = out else { continue };
            let same = out
                .iter()
                .zip(want)
                .all(|(x, y)| x.to_bits() == y.to_bits());
            assert!(same, "{isa}, {what}: {out:?}, not {want:?}");
        }
        certain
    }

    /// The outputs from big integers.
    fn exact(terms: &Terms) -> Vec<f64> {
        let Terms { a, b, c, sign, .. } = *terms;
        let [_, k, n] = terms.sizes;
        let mut out = Vec::new();
        for (i, row) in a.chunks_exact(k).enumerate() {
            let left = [row, &[c.map_or(0.0, |_| -1.0)]].concat();
            for j in 0..n {
                let column = b[j..].iter().step_by(n).map(|b| sign * b);
                let entry = c.map_or(0.0, |c| sign * c[i * n + j]);
                let right: Vec<f64> = column.chain([entry]).collect();
                out.push(exact_dot_f64(&left, &right));
            }
        }
        out
    }

    const KINDS: usize = 9;

    fn operand(bits: &mut Bits, len: usize, kind: usize) -> Vec<f64> {
        let entry = |_| {
            let zero = bits.next().is_multiple_of(3);
            match kind {
                // Numbers of similar size, and any others.
                0 => bits.number(2),
                1 => bits.number(200),
                // Integers, whose products often cancel each other.
                2 => (bits.next() % 9) as f64 - 4.0,
                // Zeros of both signs, few or many of them.
                3 if zero => 0.0 * bits.number(1),
                4 if !bits.next().is_multiple_of(8) => 0.0 * bits.number(1),
                3 | 4 => bits.number(5),
                // Numbers with a single digit.
                5 => ldexp_f64(1.0, (bits.next() % 80) as i32 - 40),
                // Some entries are too small.
                6 if zero => 0.0,
                6 => bits.number(4) * ldexp_f64(1.0, -397),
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
        // How many products of each kind are left, for `A B` and for `C - A B`, where `C` is the
        // rounded product, or any matrix, or zero.
        let mut left = [[0; KINDS]; 4];
        for case in 0..200 * KINDS {
            let most = if case % 10 == 0 { MOST } else { 10 };
            let mut size = |least: usize| least + bits.next() as usize % (most + 1 - least);
            let (sizes, kind) = ([size(1), size(2), size(1)], case % KINDS);
            let [m, k, n] = sizes;
            let (a, b) = (
                operand(&mut bits, m * k, kind),
                operand(&mut bits, k * n, kind),
            );
            let product = terms((&a, &b), None, sizes);
            let want = exact(&product);
            let what = alloc::format!("{sizes:?}, kind {kind}");
            left[0][kind] += i32::from(!certain(product, &want, &what));

            let some = [want, operand(&mut bits, m * n, kind), vec![-0.0; m * n]];
            for (which, c) in some.iter().enumerate() {
                if c.iter().all(|c| c.is_finite()) {
                    let residual = terms((&a, &b), Some(c), sizes);
                    let want = exact(&residual);
                    let what = alloc::format!("{what}, less {c:?}");
                    left[which + 1][kind] += i32::from(!certain(residual, &want, &what));
                }
            }
        }
        for left in &left {
            // Nothing is left of numbers of similar size, of integers and of zeros.
            assert_eq!([left[0], left[2], left[3], left[4]], [0; 4], "{left:?}");
            // Three parts are seldom too few. Then the digits near the largest products are a tie,
            // and one that is far away decides.
            assert!(left[1].max(left[5]) < 25, "{left:?}");
        }
        assert!(left[0][7] > 20, "{left:?}");
    }

    #[test]
    fn entries_that_are_not_finite_leave_everything_as_it_is() {
        for x in [f64::INFINITY, f64::NEG_INFINITY, f64::NAN] {
            for (m, n) in [(2, 1), (2, 3), (2, 5), (3, 11), (9, 1), (17, 2)] {
                let (len_a, len_b) = (3 * m, 3 * n);
                for at in 0..len_a + len_b + m * n {
                    // It meets other numbers, or nothing but zeros.
                    for y in [0.0, 1.0] {
                        let mut all = vec![y; len_a + len_b + m * n];
                        all[at] = x;
                        let (a, rest) = all.split_at(len_a);
                        let (b, c) = rest.split_at(len_b);
                        let mut out = vec![UNTOUCHED; m * n];
                        assert!(!residual((a, b, c), [m, 3, n], &mut out));
                        assert!(at >= len_a + len_b || !product((a, b), [m, 3, n], &mut out));
                        assert!(is_untouched(&out));
                    }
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
            assert!(!product((&a, &[tiny, 0.0, 0.0, 0.0]), [1, 2, 2], &mut out));
            assert!(is_untouched(&out));
        }
        // Without such a product, zeros of any sign give a zero.
        let done = product((&[-0.0, 1.0], &[1.0, -1.0, -0.0, 0.0]), [1, 2, 2], &mut out);
        assert!(done == fused() && (!done || out.map(f64::to_bits) == [0; 2]));
    }

    #[test]
    fn larger_matrices_and_single_products_are_left() {
        const MORE: usize = MOST + 1;
        for sizes in [[MORE, 2, 2], [2, MORE, 2], [2, 2, MORE], [2, 1, 2]] {
            let [m, k, n] = sizes;
            let (a, b, c) = (vec![1.0; m * k], vec![1.0; k * n], vec![1.0; m * n]);
            let mut out = vec![UNTOUCHED; m * n];
            assert!(!product((&a, &b), sizes, &mut out));
            assert!(!residual((&a, &b, &c), sizes, &mut out));
            assert!(is_untouched(&out));
        }
    }
}
