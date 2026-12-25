// MIT License
// Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>

//! `A B` and `C - A B` for small matrices, with a certificate for the rounding of each output.
//!
//! For a few rows and columns, what [`certified`](super::certified) prepares takes longer than its
//! sums. Here a first loop adds up the magnitudes of the products of each output. They give the
//! power of two at which its [`Raised`] sum starts, however far apart the entries are, and nothing
//! else has to be known.
//!
//! If the two ends of a sum differ, the last digits of the entries tell whether it has an error at
//! all. That is how zeros and ties get their certificates. If this does not help, the sum starts
//! again with three parts, and so do all sums after it. What is left after that needs one of the
//! ways for products of any size.

use super::certified::{POWER, inverse_digits};
use super::is_nonzero;
use crate::lanes::Lanes;
use crate::lanes::packed::{Eight, Four, Job, dispatch, fused};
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
    is_small(sizes) && dispatch(Small(Terms::new((a, b, None), 1.0, sizes), out))
}

/// `C - A B` in the same way as [`product`].
pub(super) fn residual(
    (a, b, c): (&[f64], &[f64], &[f64]),
    sizes: [usize; 3],
    out: &mut [f64],
) -> bool {
    is_small(sizes) && dispatch(Small(Terms::new((a, b, Some(c)), -1.0, sizes), out))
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
    /// All matrices are stored by columns, and not by rows.
    by_columns: bool,
}

impl<'a> Terms<'a> {
    fn new(
        (a, b, c): (&'a [f64], &'a [f64], Option<&'a [f64]>),
        sign: f64,
        sizes: [usize; 3],
    ) -> Self {
        Self {
            a,
            b,
            c,
            sign,
            sizes,
            by_columns: false,
        }
    }

    /// The same for the transposed outputs, which are the product of `B` and `A`, transposed.
    #[inline(always)]
    fn transposed(self) -> Self {
        let [m, k, n] = self.sizes;
        Self {
            a: self.b,
            b: self.a,
            sizes: [n, k, m],
            by_columns: !self.by_columns,
            ..self
        }
    }

    /// Where the entries of a matrix are.
    #[inline(always)]
    fn places(&self, rows: usize, columns: usize) -> Places {
        if self.by_columns {
            Places {
                row: 1,
                column: rows,
            }
        } else {
            Places {
                row: columns,
                column: 1,
            }
        }
    }
}

/// How far apart the entries of a matrix are.
#[derive(Clone, Copy)]
struct Places {
    /// From one row to the next.
    row: usize,
    /// From one column to the next.
    column: usize,
}

impl Places {
    #[inline(always)]
    fn of(self, i: usize, j: usize) -> usize {
        i * self.row + j * self.column
    }

    /// `N` neighbours in a row, from the entry in row `i` and column `j` on. After the end of the
    /// row come any other entries.
    #[inline(always)]
    fn neighbours<const N: usize>(self, matrix: &[f64], i: usize, j: usize) -> [f64; N] {
        let from = &matrix[self.of(i, j)..];
        if self.column == 1
            && let Some(neighbours) = from.first_chunk()
        {
            return *neighbours;
        }
        let mut neighbours = [from[0]; N];
        for (j, x) in neighbours.iter_mut().enumerate() {
            if let Some(from) = from.get(j * self.column) {
                *x = *from;
            }
        }
        neighbours
    }

    /// Writes `N` neighbours. Those after the end of the row take the place of other entries, which
    /// are in later rows and in the first columns.
    #[inline(always)]
    fn write<V: Columns<N>, const N: usize>(
        self,
        neighbours: V,
        matrix: &mut [f64],
        i: usize,
        j: usize,
    ) {
        let to = &mut matrix[self.of(i, j)..];
        if self.column == 1
            && let Some(to) = to.first_chunk_mut()
        {
            neighbours.store(to);
            return;
        }
        let mut numbers = [0.0; N];
        neighbours.store(&mut numbers);
        for (j, x) in numbers.iter().enumerate() {
            if let Some(to) = to.get_mut(j * self.column) {
                *to = *x;
            }
        }
    }
}

/// Computes all outputs.
struct Small<'a>(Terms<'a>, &'a mut [f64]);

impl Job for Small<'_> {
    /// Whether every output has a certificate. If not, nothing is written.
    type Out = bool;
    #[inline(always)]
    fn run<E: Eight>(self) -> bool {
        let Self(mut terms, out) = self;
        let wide = E::REGISTERS >= 32;
        // Outputs in a column are neighbours in the transposed product.
        let [m, _, n] = terms.sizes;
        let lanes = if wide { 8 } else { 4 };
        if 2 * n * m.div_ceil(lanes) <= m * n.div_ceil(lanes) {
            terms = terms.transposed();
        }
        // Several rows of outputs, so that none of them waits for its own sums, and not more of
        // them than there are registers.
        if terms.sizes[2] <= 4 {
            compute::<E::Half, 4, 4, 2>(terms, out)
        } else if wide {
            compute::<E, 8, 4, 2>(terms, out)
        } else {
            compute::<E, 8, 2, 1>(terms, out)
        }
    }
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

    /// Adds the value only if `really` is true. There must be room for it in any case.
    #[inline(always)]
    fn push_if(&mut self, really: bool, value: T) {
        self.values[self.len] = MaybeUninit::new(value);
        self.len += usize::from(really);
    }

    #[inline(always)]
    fn values(&self) -> &[T] {
        // Safety: every value was written before it was counted.
        unsafe { core::slice::from_raw_parts(self.values.as_ptr().cast(), self.len) }
    }
}

/// Neighbours in a row of `B`.
#[derive(Clone, Copy)]
struct RowOfB<V> {
    /// How far the entry of `A` that they meet is from the first one in its row.
    of_a: usize,
    entries: V,
    magnitudes: V,
}

/// `N` neighbouring columns of the outputs.
struct Strip<'a, V, const N: usize> {
    terms: Terms<'a>,
    first: usize,
    /// Without rows that have only zeros in these columns.
    rows_b: &'a [RowOfB<V>],
    /// One divided by the last digits of the columns of `B`. Nothing until somebody needs them.
    digits: Option<V>,
    /// The sign bits tell that no sum of magnitudes is below `TINY^2`.
    large: V,
}

impl<V: Columns<N>, const N: usize> Strip<'_, V, N> {
    /// Adds the outputs in the next rows, at most `R` of them, to `outputs`. Returns for how many
    /// rows it has done so, which is zero if one of these outputs has no certificate.
    #[inline(always)]
    fn next<const THREE: bool, const R: usize, const O: usize>(
        &mut self,
        row: usize,
        outputs: &mut Few<V, O>,
    ) -> usize {
        match self.terms.sizes[0] - row {
            left if left >= R => self.tile::<THREE, R, O>(row, outputs),
            2 | 3 if R > 2 => self.tile::<THREE, 2, O>(row, outputs),
            _ => self.tile::<THREE, 1, O>(row, outputs),
        }
    }

    /// The same for exactly `R` rows.
    ///
    /// Every loop over these rows has a constant number of steps. Only then do the sums stay in
    /// registers alone.
    #[inline(always)]
    fn tile<const THREE: bool, const R: usize, const O: usize>(
        &mut self,
        row: usize,
        outputs: &mut Few<V, O>,
    ) -> usize {
        let Terms { a, c, sign, .. } = self.terms;
        let [m, k, n] = self.terms.sizes;
        let (of_a, of_c) = (self.terms.places(m, k), self.terms.places(m, n));
        let (mut rows_a, mut entries) = ([a; R], [[0.0; N]; R]);
        for r in 0..R {
            rows_a[r] = &a[of_a.of(row + r, 0)..];
            if let Some(c) = c {
                entries[r] = of_c.neighbours(c, row + r, self.first);
            }
        }

        let mut magnitudes = [V::splat(0.0); R];
        for r in 0..R {
            magnitudes[r] = V::load(&entries[r]).abs();
        }
        for b in self.rows_b {
            for r in 0..R {
                let a = V::splat(rows_a[r][b.of_a]).abs();
                magnitudes[r] = a.fma(b.magnitudes, magnitudes[r]);
            }
        }
        let errors = Errors::new::<THREE>(k + 1, k + 1, 1);
        let mut scales = [Scale::new(magnitudes[0], errors); R];
        let mut sums = [Raised::<V, THREE>::new(scales[0]); R];
        for r in 0..R {
            let small = magnitudes[r].sub_bits((TINY * TINY).to_bits());
            self.large = self.large.and_not(small);
            // This is more than four times the sum, in spite of its rounding errors.
            let top = (V::splat(10.0) * magnitudes[r]).and(V::splat_bits(POWER));
            scales[r] = Scale::new(top, errors);
            sums[r] = Raised::new(scales[r]);
            if c.is_some() {
                sums[r] = sums[r].add_product(V::load(&entries[r]), V::splat(-1.0));
            }
        }
        for b in self.rows_b {
            for r in 0..R {
                sums[r] = sums[r].add_product(V::splat(rows_a[r][b.of_a]), b.entries);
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
            open = false;
            let of_b = self.digits();
            for r in 0..R {
                let of_a = inverse_digits(self.rows_b.iter().map(|b| [rows_a[r][b.of_a]]));
                let of_c = V::load(&inverse_digits([entries[r]].into_iter()));
                let inverse = V::splat(of_a[0]).fma(of_b, of_c);
                let [low, high] = sums[r].ends(scales[r].unless_exact(inverse));
                let (output, differ) = low.fma(sign, zero).agree(high.fma(sign, zero));
                tile[r] = output;
                open |= differ;
            }
        }
        for output in &tile {
            outputs.push_if(!open, *output);
        }
        if open { 0 } else { R }
    }

    /// See [`inverse_digits`].
    #[inline(always)]
    fn digits(&mut self) -> V {
        if let Some(digits) = self.digits {
            return digits;
        }
        let Terms { b, sizes, .. } = self.terms;
        let of_b = self.terms.places(sizes[1], sizes[2]);
        let rows = (0..sizes[1]).map(|t| of_b.neighbours(b, t, self.first));
        let digits = V::load(&inverse_digits(rows));
        self.digits = Some(digits);
        digits
    }
}

/// Whether every number is zero, or finite and at least [`TINY`].
#[inline(always)]
fn are_usual<V: Columns<N>, const N: usize>(numbers: &[f64]) -> bool {
    let one_row = Places { row: 0, column: 1 };
    let mut all = V::splat_bits(u64::MAX);
    for at in (0..numbers.len()).step_by(N) {
        let x = V::load(&one_row.neighbours(numbers, 0, at)).abs();
        // Below `TINY` the first difference has a sign, and the second one has it only for a zero.
        let tiny = x.sub_bits(TINY.to_bits()).and_not(x.sub_bits(1));
        all = all.and(x.abs_within(f64::MAX)).and_not(tiny);
    }
    all.all_negative()
}

/// Computes all outputs in vectors of `N` neighbours, up to `TWO` rows at a time with sums of two
/// parts, and up to `THREE` with sums of three. Returns whether all of them have a certificate, and
/// writes them only then.
#[inline(always)]
fn compute<V: Columns<N>, const N: usize, const TWO: usize, const THREE: usize>(
    terms: Terms,
    out: &mut [f64],
) -> bool {
    let Terms { a, b, c, .. } = terms;
    let [m, k, n] = terms.sizes;
    let (of_a, of_b) = (terms.places(m, k), terms.places(k, n));
    // The inner indices with an entry in `A` that is not zero.
    let mut inner = Few::<usize, MOST>::new();
    for t in 0..k {
        inner.push_if((0..m).any(|i| is_nonzero(a[of_a.of(i, t)])), t);
    }

    // The entries of `C` often cancel most of the products, and then two parts are not enough. With
    // a single tile, it does not pay to find out.
    let mut three = c.is_some() && m <= TWO && n <= N;
    let mut all = inner.values().len() == k;
    let mut large = V::splat_bits(u64::MAX);
    let mut outputs = Few::<V, { MOST * MOST / 8 }>::new();
    for first in (0..n.div_ceil(N)).rev().map(|strip| N * strip) {
        let mut rows_b = Few::<RowOfB<V>, MOST>::new();
        for &t in inner.values() {
            let entries = V::load(&of_b.neighbours(b, t, first));
            let magnitudes = entries.abs();
            let row = RowOfB {
                of_a: of_a.of(0, t),
                entries,
                magnitudes,
            };
            // Only a zero becomes a negative number.
            rows_b.push_if(!magnitudes.sub_bits(1).all_negative(), row);
        }
        all &= rows_b.values().len() == k;
        let mut strip = Strip {
            terms,
            first,
            rows_b: rows_b.values(),
            digits: None,
            large,
        };
        let mut row = 0;
        while row < m {
            let mut done = 0;
            if !three {
                done = strip.next::<false, TWO, _>(row, &mut outputs);
                three = done == 0;
            }
            if three {
                done = strip.next::<true, THREE, _>(row, &mut outputs);
            }
            if done == 0 {
                return false;
            }
            row += done;
        }
        large = strip.large;
    }
    // A product can be too small for the sum of the magnitudes, and then its output is not certain.
    // What is left out can meet an entry that is not finite.
    if !(all && large.all_negative()) {
        let matrices = [a, b, c.unwrap_or(&[])];
        for matrix in matrices {
            if !are_usual::<V, N>(matrix) {
                return false;
            }
        }
    }

    let (places, mut outputs) = (terms.places(m, n), outputs.values().iter());
    for first in (0..n.div_ceil(N)).rev().map(|strip| N * strip) {
        for (row, output) in (0..m).zip(&mut outputs) {
            places.write(*output, out, row, first);
        }
    }
    true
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

    /// All outputs, if they are certain.
    #[derive(Clone, Copy)]
    struct Outputs<'a>(Terms<'a>);

    impl Job for Outputs<'_> {
        type Out = Option<Vec<f64>>;
        #[inline(always)]
        fn run<E: Eight>(self) -> Self::Out {
            let [m, _, n] = self.0.sizes;
            let mut out = vec![UNTOUCHED; m * n];
            let done = Small(self.0, &mut out).run::<E>();
            assert!(done || is_untouched(&out));
            done.then_some(out)
        }
    }

    /// Checks the outputs with every kind of vector, and returns whether all of them are certain.
    fn certain(terms: Terms, want: &[f64], what: &str) -> bool {
        let results = on_every_isa(Outputs(terms));
        for (isa, out) in &results {
            let Some(out) = out else { continue };
            let same = out
                .iter()
                .zip(want)
                .all(|(x, y)| x.to_bits() == y.to_bits());
            assert!(same, "{isa}, {what}: {out:?}, not {want:?}");
        }
        results.iter().all(|(_, out)| out.is_some())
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
            let zero = bits.next() % 3 == 0;
            match kind {
                // Numbers of similar size, and any others.
                0 => bits.number(2),
                1 => bits.number(200),
                // Integers, whose products often cancel each other.
                2 => (bits.next() % 9) as f64 - 4.0,
                // Zeros of both signs, few or many of them.
                3 if zero => 0.0 * bits.number(1),
                4 if bits.next() % 8 != 0 => 0.0 * bits.number(1),
                3 | 4 => bits.number(5),
                // Numbers with a single digit.
                5 => ldexp_f64(1.0, (bits.next() % 80) as i32 - 40),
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
            let product = Terms::new((&a, &b, None), 1.0, sizes);
            let want = exact(&product);
            let what = alloc::format!("{sizes:?}, kind {kind}");
            left[0][kind] += i32::from(!certain(product, &want, &what));

            let some = [want, operand(&mut bits, m * n, kind), vec![-0.0; m * n]];
            for (which, c) in some.iter().enumerate() {
                if c.iter().all(|c| c.is_finite()) {
                    let residual = Terms::new((&a, &b, Some(c)), -1.0, sizes);
                    let want = exact(&residual);
                    let what = alloc::format!("{what}, less {c:?}");
                    left[which + 1][kind] += i32::from(!certain(residual, &want, &what));
                }
            }
        }
        for left in &left {
            // Nothing is left of numbers of similar size, of integers and of zeros.
            assert_eq!(left[..5], [0; 5], "{left:?}");
            // Three parts are seldom too few for a tie with a digit that is far away.
            assert!(left[5] < 20, "{left:?}");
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
