// MIT License
// Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>

//! `A B` and `C - A B` on vectors, with a certificate for the rounding of each output.
//!
//! The first pass computes a [`Raised`] sum for every output, and the sum tells whether it is good
//! enough to round the output once. Its bound comes from the largest entries of a row and of a
//! column. Two parts have about twice the working precision. An entry of `C` often cancels almost
//! all of the products, and three parts then leave enough of the difference. The first outputs of
//! a block show which of the two it takes. If all terms are multiples of a power of two above the
//! bound, nothing was rounded. That decides ties and zeros as well.
//!
//! The second pass computes the outputs that are left. A look at the zeros of both operands finds
//! those that no product reaches. The others get a sum of three parts, and the bound comes from
//! the magnitudes of their own products. It is much smaller if the largest entries of a row and of
//! a column do not meet.
//!
//! What remains lies half way between two numbers or cancels almost all of its terms, and these
//! have very different sizes. The exact engine computes those outputs.
//!
//! Eight or sixteen columns of `B` form a strip. The rows of a strip are copied side by side,
//! up to [`DEPTH`] of them at a time, and meet all rows of `A` in a block while they are in the
//! cache. Some rows of `A` form a tile, and it leaves out the inner indices where all of them are
//! zero. One or two columns would not fill the lanes. There, the lanes share the products of each
//! output, or the rows of `A` take the place of the columns if there are only few products.
//!
//! # The outputs of another algorithm
//!
//! A compensated algorithm rounds a number that is close to the exact sum. If the bound of a sum
//! also covers that distance, and both ends still are the same number, the algorithm has the same
//! output. So [`product_like`] gets most of its outputs from the first pass, which needs far fewer
//! operations. The algorithm itself then has to compute the others.

use super::{
    DenseResidualError, ExactResidualEngine, Way, gemm_exact_core, is_finite, nonzero_share,
    reached_share,
};
use crate::lanes::Lanes;
use crate::lanes::packed::{Eight, Job, dispatch, fused, has_wide_registers};
use crate::lanes::raised::{Errors, Raised, Scale, power_above};
use crate::lanes::sum::left_out;
use crate::shared::{for_rows, threads};
use alloc::{vec, vec::Vec};
use core::ops::Range;
use core::sync::atomic::{AtomicBool, Ordering};

/// Rows of `B` that are copied at a time, and products between two calls of
/// [`Raised::settle`].
const DEPTH: usize = 256;

/// Rows of `A` in a block.
const ROWS: usize = 64;

/// Vectors in a row of the widest strip.
const WIDEST: usize = 2;

/// Neighbouring entries whose zeros are the bits of one number, see [`live_bits`]. It has other
/// bits as well, and they tell a number without any of these entries from a zero.
const BITS: usize = 32;
const _: () = assert!(DEPTH.is_multiple_of(BITS));

/// With fewer products for an output, the lanes would have too little to share.
const FEW_PRODUCTS: usize = 16;

/// With fewer outputs in a column, it does not pay to transpose the operands.
const FEW_ROWS: usize = 16;

/// Expected nanoseconds on one core of a Ryzen 9 9950X for a product, for an entry of `A`, for an
/// entry of `B`, for an output, and for eight neighbouring outputs with one that no product
/// reaches.
type Costs = [f64; 5];

/// [`Costs`] of sums of two and of three parts, first with registers for fewer than eight
/// numbers.
const COSTS: [[Costs; 2]; 2] = [
    [[0.085, 0.55, 0.22, 1.2, 20.0], [0.25, 0.75, 0.3, 3.1, 13.0]],
    [[0.045, 0.24, 0.14, 0.5, 14.0], [0.15, 0.35, 0.2, 1.7, 14.0]],
];
/// [`COSTS`] for one or two columns.
const DOT_COSTS: [[Costs; 2]; 2] = [
    [[0.18, 0.13, 0.19, 4.6, 0.0], [0.56, 0.12, 0.48, 7.3, 0.0]],
    [[0.10, 0.05, 0.09, 5.5, 0.0], [0.28, 0.05, 0.22, 6.8, 0.0]],
];
/// Expected nanoseconds for a call.
const CALL_NS: f64 = 150.0;
/// Expected nanoseconds for an entry of an operand that is transposed.
const COPY_NS: f64 = 0.5;
/// An inner index has to take this many nanoseconds, or it costs as much to find out that it meets
/// only zeros.
const LIVE_NS: f64 = 4.0;

/// The bits of the exponent.
const POWER: u64 = 0x7ff << 52;

/// All bits of an output without a certificate.
const OPEN: u64 = u64::MAX;

/// `2^-800`. What products near the smallest numbers lose is far below the bound of a sum with
/// this `top`.
const FLOOR: f64 = f64::from_bits((1023 - 800) << 52);

/// The operands, and a power of two above each row of `A` and each column of `B`.
struct Product<'a> {
    a: &'a [f64],
    b: &'a [f64],
    /// The outputs are `C - A B`. There is none for `A B`, or if it is zero.
    c: Option<&'a [f64]>,
    /// All sums are those of `A B - C`, and this is `-1` if the outputs have the other sign.
    sign: f64,
    k: usize,
    n: usize,
    /// One or two columns of `B` one after the other. Empty if there are more.
    columns: &'a [f64],
    /// With a factor for the number of products.
    rows: &'a [f64],
    /// Eight columns in each group, with zeros after the last one.
    groups: &'a [[f64; 8]],
    /// For sums of two and of three parts.
    errors: [Errors; 2],
    /// What the algorithm of [`product_like`] adds to them, as a part of `top`. Zero for outputs
    /// that are correctly rounded.
    more: f64,
}

/// Some rows and columns of the output.
struct Block<'a> {
    product: &'a Product<'a>,
    first_row: usize,
    first_group: usize,
    /// Columns in a row of `out`.
    width: usize,
    out: &'a mut [f64],
    /// For what [`Block::prepare`] writes, for copies and for sums. It has as many vectors as
    /// [`work_len`] says, or more.
    work: &'a mut [[f64; 8]],
}

/// `C` groups of columns for the tiles of a block.
struct Strip<'a, const C: usize> {
    product: &'a Product<'a>,
    /// The first group.
    group: usize,
    /// The inner indices of `rows`.
    inner: Range<usize>,
    /// The entries of `B`, with `stride` numbers from one row to the next.
    rows: &'a [f64],
    stride: usize,
    /// One divided by the last digits that the columns have in the first `known` rows of `B`.
    digits: [[f64; 8]; C],
    known: usize,
}

/// What a block has for its rows from `first` on.
struct Rows<'a> {
    first: usize,
    /// The [`live_bits`] of one row after the other.
    live: &'a [f64],
    /// One divided by the last digit of each row. NaN until somebody needs it.
    digits: &'a mut [f64],
    /// The sums between two calls. Empty if there is only one.
    sums: &'a mut [[f64; 8]],
    /// The outputs from the first column of a strip on, with `width` numbers from one row to the
    /// next. The strip has the first `columns` of them.
    out: &'a mut [f64],
    width: usize,
    columns: usize,
}

/// Vectors for the [`live_bits`] of `rows` rows of `A` and for their last digits.
fn rows_len(rows: usize, k: usize) -> [usize; 2] {
    [(rows * k.div_ceil(BITS)).div_ceil(8), rows.div_ceil(8)]
}

/// Vectors for a block with `rows` rows and `groups` groups of columns of a product with `n`
/// columns: for its rows, for the copy of a strip, and for the sums between two copies.
/// [`Block::dots`] needs none of them.
fn work_len(rows: usize, [k, n]: [usize; 2], groups: usize) -> usize {
    if n <= 2 {
        return 0;
    }
    let [live, digits] = rows_len(rows, k);
    let sums = if k > DEPTH { 3 * rows } else { 0 };
    live + digits + WIDEST.min(groups) * (k.min(DEPTH) + sums)
}

/// The places of the bits that are set in [`live_bits`], from the first one of that number.
struct Places {
    bits: u64,
    first: usize,
}

impl Places {
    /// For the numbers with index `word` of some rows.
    #[inline(always)]
    fn of<const R: usize>(rows: &[&[f64]; R], word: usize) -> Self {
        let mut bits = 0;
        for row in rows {
            bits |= row[word].to_bits();
        }
        Self {
            bits,
            first: word * BITS,
        }
    }
}

impl Iterator for Places {
    type Item = usize;
    #[inline(always)]
    fn next(&mut self) -> Option<usize> {
        if self.bits == 0 {
            return None;
        }
        let place = self.first + self.bits.trailing_zeros() as usize;
        self.bits &= self.bits - 1;
        Some(place)
    }
}

/// Copies the start of `from`. After the end of it come zeros.
#[inline(always)]
fn copy_start<const C: usize>(from: &[f64], to: &mut [[f64; 8]; C]) {
    if let Some(from) = from.as_chunks().0.first_chunk() {
        *to = *from;
        return;
    }
    *to = [[0.0; 8]; C];
    for (to, from) in to.as_flattened_mut().iter_mut().zip(from) {
        *to = *from;
    }
}

/// Copies the first `columns` numbers of each row of `from`, or as many as `to` has room for. After
/// these come zeros. From one row to the next it is `stride` numbers.
#[inline(always)]
fn copy_rows<E: Eight, const C: usize>(
    (from, stride): (&[f64], usize),
    columns: usize,
    to: &mut [[[f64; 8]; C]],
) {
    let mut keep = [[0.0; 8]; C];
    for keep in keep.as_flattened_mut().iter_mut().take(columns) {
        *keep = f64::from_bits(u64::MAX);
    }
    for (t, to) in to.iter_mut().enumerate() {
        let row = &from[t * stride..];
        // A row that is too short goes on with numbers of the next one, but for the last rows.
        if let Some(row) = row.as_chunks().0.first_chunk::<C>() {
            for ((to, row), keep) in to.iter_mut().zip(row).zip(&keep) {
                E::load(row).and(E::load(keep)).store(to);
            }
        } else {
            copy_start(&row[..columns.min(row.len())], to);
        }
    }
}

/// The first eight numbers, with zeros after the last one.
#[inline(always)]
fn start_of(from: &[f64]) -> [f64; 8] {
    let mut eight = [[0.0; 8]];
    copy_start(from, &mut eight);
    eight[0]
}

/// How many outputs have no certificate.
#[inline(always)]
fn open_outputs<const C: usize, const R: usize>(values: &[[[f64; 8]; C]; R]) -> usize {
    let values = values.as_flattened().as_flattened();
    values.iter().filter(|x| x.is_nan()).count()
}

/// Copies as many of eight numbers as `to` has room for.
#[inline(always)]
fn copy_eight(from: &[f64; 8], to: &mut [f64]) {
    if let Some(to) = to.first_chunk_mut() {
        *to = *from;
        return;
    }
    for (to, from) in to.iter_mut().zip(from) {
        *to = *from;
    }
}

/// Copies the columns of `from`, which has `n` of them, one after the other. There is room for as
/// many numbers in `to`.
fn transpose(from: &[f64], n: usize, to: &mut [f64]) {
    assert_eq!(from.len(), to.len());
    let columns = to.chunks_exact_mut(from.len() / n);
    for (j, column) in columns.enumerate() {
        for (to, row) in column.iter_mut().zip(from.chunks_exact(n)) {
            *to = row[j];
        }
    }
}

/// A power of two that is at least `products` and four times the magnitude of `c` together.
#[inline(always)]
fn with_entry<L: Lanes>(products: L, c: L) -> L {
    (L::splat(2.0) * products + L::splat(8.0) * c.abs()).and(L::splat_bits(POWER))
}

/// [`with_entry`] for the sum of the magnitudes of all products, which has rounding errors.
#[inline(always)]
fn above_all<L: Lanes>(magnitudes: L, c: L) -> L {
    with_entry(magnitudes.fma(L::splat(5.0), L::splat(FLOOR)), c)
}

impl<'a> Product<'a> {
    /// `sign (A B - C)` for `k` inner indices and `n` columns, unless an entry is not finite or
    /// from `2^480` on.
    ///
    /// The last three arguments hold zeros at first. They have a number for each row of `A`,
    /// eight for each group of columns, and `2 k` if there are two columns.
    fn new(
        (a, b, c): (&'a [f64], &'a [f64], Option<&'a [f64]>),
        [sign, more]: [f64; 2],
        [k, n]: [usize; 2],
        rows: &'a mut [f64],
        groups: &'a mut [[f64; 8]],
        columns: &'a mut [f64],
    ) -> Option<Self> {
        if !find_powers((a, b), [k, n], rows, groups) {
            return None;
        }
        if n == 2 {
            transpose(b, n, columns);
        }
        // The entry of `C` is one more product.
        let (terms, run) = (k + 1, k.min(DEPTH) + 1);
        Some(Self {
            a,
            b,
            c,
            sign,
            k,
            n,
            columns: if n == 1 { b } else { columns },
            rows,
            groups,
            errors: [
                Errors::new::<false>(terms, run, 1).plus(more),
                Errors::new::<true>(terms, run, 1),
            ],
            more,
        })
    }

    /// Eight neighbouring entries of `C`, or zeros.
    #[inline(always)]
    fn entries(&self, [row, group]: [usize; 2]) -> [f64; 8] {
        match self.c {
            Some(c) => start_of(&c[row * self.n..][..self.n][8 * group..]),
            None => [0.0; 8],
        }
    }

    /// The scale of eight neighbouring sums, which subtract `c`.
    #[inline(always)]
    fn scale<E: Eight, const THREE: bool>(&self, [row, group]: [usize; 2], c: E) -> Scale<E> {
        let mut top = E::splat(self.rows[row]) * E::load(&self.groups[group]);
        if self.c.is_some() {
            top = with_entry(top, c);
        }
        Scale::new(top, self.errors[usize::from(THREE)])
    }

    /// The outputs whose two ends are the same number. In the other lanes all bits are set, and
    /// the second result tells whether there are any. An exact zero becomes `+0`.
    #[inline(always)]
    fn agree<E: Eight>(&self, [low, high]: [E; 2]) -> (E, bool) {
        let (sign, zero) = (E::splat(self.sign), E::splat(0.0));
        low.fma(sign, zero).agree(high.fma(sign, zero))
    }

    /// One divided by the last digit of row `i` of `A`, see [`inverse_digits`].
    #[inline(always)]
    fn row_digit(&self, i: usize, known: &mut f64) -> f64 {
        if known.is_nan() {
            *known = inverse_digit(&self.a[i * self.k..][..self.k]);
        }
        *known
    }

    /// One divided by the last digits that eight columns have in the given rows of `B`, see
    /// [`inverse_digits`].
    #[inline(always)]
    fn column_digits(&self, group: usize, rows: Range<usize>) -> [f64; 8] {
        let rows = self.b[rows.start * self.n..rows.end * self.n].chunks_exact(self.n);
        inverse_digits(rows.map(|row| start_of(&row[8 * group..])))
    }
}

impl<const C: usize> Strip<'_, C> {
    /// Adds the products for the first `R` rows. The call with the last inner indices writes the
    /// outputs, and those without a certificate become [`OPEN`]. It returns whether there are any.
    ///
    /// Every loop over the sums has a constant number of steps, and none of them ends early. Only
    /// then do the sums stay in registers alone.
    #[inline(always)]
    fn tile<E: Eight, const THREE: bool, const R: usize>(&mut self, rows: Rows<'_>) -> bool {
        let (product, group) = (self.product, self.group);
        let Range { start, end } = self.inner;
        let mut entries = [[E::splat(0.0); C]; R];
        if product.c.is_some() && (start == 0 || end == product.k) {
            for (r, entries) in entries.iter_mut().enumerate() {
                for (g, entries) in entries.iter_mut().enumerate() {
                    *entries = E::load(&product.entries([rows.first + r, group + g]));
                }
            }
        }
        let first = product.scale::<E, THREE>([rows.first, group], entries[0][0]);
        let mut now = [[Raised::<E, THREE>::new(first); C]; R];
        if start == 0 {
            for (r, (now, entries)) in now.iter_mut().zip(&entries).enumerate() {
                for (g, (now, &c)) in now.iter_mut().zip(entries).enumerate() {
                    let place = [rows.first + r, group + g];
                    *now = Raised::new(product.scale::<E, THREE>(place, c));
                    if product.c.is_some() {
                        *now = now.add_product(c, E::splat(-1.0));
                    }
                }
            }
        } else {
            let sums = rows.sums.as_chunks().0.as_chunks::<C>().0;
            let sums: &[_; R] = sums.first_chunk().unwrap();
            for (now, sums) in now.iter_mut().zip(sums) {
                for (now, sum) in now.iter_mut().zip(sums) {
                    *now = Raised::load(sum);
                }
            }
        }

        let words = product.k.div_ceil(BITS);
        let (mut a, mut live) = ([&product.a[..0]; R], [&rows.live[..0]; R]);
        for (r, (a, live)) in a.iter_mut().zip(&mut live).enumerate() {
            *a = &product.a[(rows.first + r) * product.k..][..end];
            *live = &rows.live[r * words..][..words];
        }
        for word in start / BITS..end.div_ceil(BITS) {
            for t in Places::of(&live, word) {
                let row = &self.rows[(t - start) * self.stride..];
                let row: &[[f64; 8]; C] = row.as_chunks().0.first_chunk().unwrap();
                let mut b = [E::splat(0.0); C];
                for (b, row) in b.iter_mut().zip(row) {
                    *b = E::load(row);
                }
                for (now, a) in now.iter_mut().zip(&a) {
                    let a = E::splat(a[t]);
                    for (now, b) in now.iter_mut().zip(&b) {
                        *now = now.add_product(a, *b);
                    }
                }
            }
        }

        if end < product.k {
            let sums = rows.sums.as_chunks_mut().0.as_chunks_mut::<C>().0;
            let sums: &mut [_; R] = sums.first_chunk_mut().unwrap();
            for (now, sums) in now.iter().zip(sums) {
                for (now, sum) in now.iter().zip(sums) {
                    now.settle().store(sum);
                }
            }
            return false;
        }
        let mut open = false;
        let mut values = [[[0.0; 8]; C]; R];
        for (r, (values, now)) in values.iter_mut().zip(&now).enumerate() {
            for (g, (values, now)) in values.iter_mut().zip(now).enumerate() {
                let place = [rows.first + r, group + g];
                let scale = product.scale::<E, THREE>(place, entries[r][g]);
                let (value, differ) = product.agree(now.ends(scale));
                value.store(values);
                open |= differ;
            }
        }
        if open {
            let mut sums = [[[[0.0; 8]; 3]; C]; R];
            for (now, sums) in now.iter().zip(&mut sums) {
                for (now, sum) in now.iter().zip(sums) {
                    now.store(sum);
                }
            }
            let place = [rows.first, group];
            let rows = (&live, rows.digits);
            open = self.without_errors::<E, THREE, R>(place, &sums, rows, &mut values);
        }
        for (values, out) in values.iter().zip(rows.out.chunks_mut(rows.width)) {
            for (values, out) in values.iter().zip(out[..rows.columns].chunks_mut(8)) {
                copy_eight(values, out);
            }
        }
        open
    }

    /// The outputs of a tile again, now that some of them are open. Sums without an error need no
    /// other certificate. `live` has the [`live_bits`] of the rows. Returns whether there are outputs
    /// that have none.
    #[inline(always)]
    fn without_errors<E: Eight, const THREE: bool, const R: usize>(
        &mut self,
        [row, group]: [usize; 2],
        sums: &[[[[f64; 8]; 3]; C]; R],
        (live, digits): (&[&[f64]; R], &mut [f64]),
        values: &mut [[[f64; 8]; C]; R],
    ) -> bool {
        let product = self.product;
        // More entries can only have smaller digits. So a few of them often show that a sum has an
        // error, and then most of the sums that are open have one.
        let mut whole = self.known == product.k;
        loop {
            let end = if whole { product.k } else { product.k.min(8) };
            if self.known < end {
                for (g, digits) in self.digits.iter_mut().enumerate() {
                    let more = product.column_digits(group + g, self.known..end);
                    let both = digits.iter_mut().zip(more);
                    both.for_each(|(digit, more)| *digit = digit.max(more));
                }
                self.known = end;
            }
            let mut exact = *values;
            let rows = sums.iter().zip(&mut exact).zip(&mut *digits).enumerate();
            for (r, ((sums, values), of_a)) in rows {
                let of_a = if whole || !of_a.is_nan() {
                    product.row_digit(row + r, of_a)
                } else {
                    let first = first_live(live[r]).map(|t| (row + r) * product.k + t);
                    first.map_or(0.0, |at| inverse_digit(&product.a[at..=at]))
                };
                for (g, (sum, values)) in sums.iter().zip(values).enumerate() {
                    let place = [row + r, group + g];
                    let entries = product.entries(place);
                    let of_c = E::load(&inverse_digits([entries].into_iter()));
                    let scale = product.scale::<E, THREE>(place, E::load(&entries));
                    let of_b = E::load(&self.digits[g]);
                    let scale = scale.unless_exact(E::splat(of_a).fma(of_b, of_c));
                    let ends = Raised::<E, THREE>::load(sum).ends(scale);
                    product.agree(ends).0.store(values);
                }
            }
            let open = open_outputs(&exact) > 0;
            if whole {
                *values = exact;
            }
            if whole || open {
                return open;
            }
            whole = true;
        }
    }
}

impl Block<'_> {
    /// How many rows there are, and how many numbers have the [`live_bits`] of one of them.
    #[inline(always)]
    fn sizes(&self) -> [usize; 2] {
        [self.out.len() / self.width, self.product.k.div_ceil(BITS)]
    }

    /// Writes the [`live_bits`] of all rows of `A` to the start of `work`, and NaN for each of
    /// their last digits.
    #[inline(always)]
    fn prepare(&mut self) {
        let ([count, words], k) = (self.sizes(), self.product.k);
        let [live, digits] = rows_len(count, k);
        let (live, rest) = self.work.split_at_mut(live);
        rest[..digits].fill([f64::NAN; 8]);
        let a = &self.product.a[self.first_row * k..][..count * k];
        let live = live.as_flattened_mut().chunks_exact_mut(words);
        for (live, row) in live.zip(a.chunks_exact(k)) {
            for (live, some) in live.iter_mut().zip(row.chunks(BITS)) {
                *live = live_bits(some);
            }
        }
    }

    /// Computes the outputs in the `C` groups of columns from `group` on, `R` rows at a time, as
    /// [`Strip::tile`] does.
    #[inline(always)]
    fn strip<E: Eight, const THREE: bool, const R: usize, const C: usize>(
        &mut self,
        group: usize,
    ) -> bool {
        let product = self.product;
        let Product { b, k, n, .. } = *product;
        let [count, words] = self.sizes();
        let [live, digits] = rows_len(count, k);
        let (live, work) = self.work.split_at_mut(live);
        let (digits, work) = work.split_at_mut(digits);
        let (copy, sums) = work.split_at_mut(C * k.min(DEPTH));
        let (live, digits) = (live.as_flattened(), digits.as_flattened_mut());

        let at = self.first_group + group;
        let whole = 8 * (at + C) <= n;
        let mut open = false;
        for start in (0..k).step_by(DEPTH) {
            let inner = start..k.min(start + DEPTH);
            let rows_b = &b[start * n..inner.end * n];
            let (rows, stride) = if whole && (count <= R || n == 8 * C) {
                // The entries are read only once, or they are side by side in `B`.
                (&rows_b[8 * at..], n)
            } else {
                let copy = &mut copy[..C * inner.len()];
                let from = (&rows_b[8 * at..], n);
                copy_rows::<E, C>(from, n - 8 * at, copy.as_chunks_mut().0);
                (copy.as_flattened(), 8 * C)
            };
            let mut strip = Strip::<C> {
                product,
                group: at,
                inner,
                rows,
                stride,
                digits: [[0.0; 8]; C],
                known: 0,
            };
            let mut i = 0;
            while i < count {
                let rows = Rows {
                    first: self.first_row + i,
                    live: &live[i * words..],
                    digits: &mut digits[i..],
                    sums: sums.get_mut(3 * C * i..).unwrap_or_default(),
                    out: &mut self.out[i * self.width + 8 * group..],
                    width: self.width,
                    columns: self.width - 8 * group,
                };
                let (some, taken) = match count - i {
                    left if left >= R => (strip.tile::<E, THREE, R>(rows), R),
                    3 if R > 3 => (strip.tile::<E, THREE, 3>(rows), 3),
                    2 if R > 2 => (strip.tile::<E, THREE, 2>(rows), 2),
                    _ => (strip.tile::<E, THREE, 1>(rows), 1),
                };
                open |= some;
                i += taken;
            }
        }
        open
    }

    #[inline(always)]
    fn strips<E: Eight, const THREE: bool, const R: usize, const C: usize>(&mut self) -> bool {
        self.prepare();
        let groups = self.width.div_ceil(8);
        let mut open = false;
        for group in (0..groups / C * C).step_by(C) {
            open |= self.strip::<E, THREE, R, C>(group);
        }
        for group in groups / C * C..groups {
            open |= self.strip::<E, THREE, R, 1>(group);
        }
        open
    }

    /// Whether the entries of `C` cancel so much of the products that sums of two parts leave too
    /// many outputs open. The first tile tells, and a block with few of them has three parts at
    /// once.
    ///
    /// For [`product_like`], it is the products that cancel each other. The other algorithm takes
    /// about three times as long as the first pass, which pays as long as it leaves less than half
    /// of the outputs open.
    #[inline(always)]
    fn cancels<E: Eight, const R: usize, const C: usize>(&mut self) -> bool {
        let like = self.product.more > 0.0;
        if self.product.c.is_none() && !like {
            return false;
        }
        let tiles = (self.sizes()[0] / R) * (self.width.div_ceil(8) / C);
        let (fewest, most) = if like {
            (32, 4 * R * C)
        } else {
            (8, R * C / 2)
        };
        if tiles < fewest {
            return !like;
        }
        let mut tile = Block {
            out: &mut self.out[..R * self.width],
            work: &mut *self.work,
            ..*self
        };
        tile.prepare();
        if !tile.strip::<E, false, R, C>(0) {
            return false;
        }
        let rows = tile.out.chunks_exact(tile.width);
        let open = |row: &[f64]| row.iter().take(8 * C).filter(|x| x.is_nan()).count();
        rows.map(open).sum::<usize>() > most
    }

    /// The first pass, with [`Raised`] sums. Outputs without a certificate become [`OPEN`], and
    /// it returns whether there are any.
    #[inline(always)]
    fn first_pass<E: Eight>(&mut self) -> bool {
        // Two or three registers for each sum, and some for the factors and for the steps.
        match (E::REGISTERS >= 32, self.product.n <= 2) {
            (true, true) => self.dots::<E, 4, 2>(),
            (true, false) if self.cancels::<E, 4, WIDEST>() => {
                self.leave() || self.strips::<E, true, 2, WIDEST>()
            }
            (true, false) => self.strips::<E, false, 4, WIDEST>(),
            (false, true) => self.dots::<E, 2, 1>(),
            (false, false) if self.cancels::<E, 2, 1>() => {
                self.leave() || self.strips::<E, true, 1, 1>()
            }
            (false, false) => self.strips::<E, false, 2, 1>(),
        }
    }

    /// Leaves all outputs [`OPEN`] for the other algorithm of [`product_like`], if there is one.
    fn leave(&mut self) -> bool {
        let like = self.product.more > 0.0;
        if like {
            self.out.fill(f64::from_bits(OPEN));
        }
        like
    }

    /// The second pass, for groups of columns with outputs that are [`OPEN`]. Returns whether any
    /// of these outputs are left.
    #[inline(always)]
    fn second_pass<E: Eight>(&mut self) -> bool {
        let product = self.product;
        let Product { a, b, k, n, .. } = *product;
        let [count, words] = self.sizes();
        let [live, digits] = rows_len(count, k);
        let (live, work) = self.work.split_at_mut(live);
        let (digits, work) = work.split_at_mut(digits);
        let (live, digits) = (live.as_flattened(), digits.as_flattened_mut());
        // A copy of eight columns of `B`, and the places of its zeros.
        let mut more = Vec::new();
        let work = if k + words <= work.len() {
            work
        } else {
            more.resize(k + words, [0.0; 8]);
            &mut more
        };
        let (copy, work) = work.split_at_mut(k);
        let zeros = &mut work[..words];

        let mut open = false;
        for first in (0..self.width).step_by(8) {
            let group = self.first_group + first / 8;
            let columns = first..self.width.min(first + 8);
            let mut row = 0;
            for out in self.out.chunks(self.width) {
                if load_outputs::<E>(&out[columns.clone()]).1 {
                    break;
                }
                row += 1;
            }
            if row == count {
                continue;
            }

            let strip = &b[8 * group..];
            let (strip, stride) = if columns.len() == 8 && (count == 1 || n == 8) {
                (strip, n)
            } else {
                // The rows share a copy of the entries of `B`.
                copy_rows::<E, 1>((strip, n), columns.len(), copy.as_chunks_mut().0);
                (copy.as_flattened(), 8)
            };
            for (zeros, rows) in zeros.iter_mut().zip(strip.chunks(BITS * stride)) {
                zero_bits::<E>(rows, stride).store(zeros);
            }
            let mut of_b = None;
            for i in row..count {
                let out = &mut self.out[i * self.width..][columns.clone()];
                let (mut now, some) = load_outputs::<E>(out);
                if !some {
                    continue;
                }
                let place = [self.first_row + i, group];
                let entries = product.entries(place);
                let c = E::load(&entries);
                let live = &live[i * words..][..words];
                let key = reached::<E>(live, zeros).abs() + c.abs();
                now = now.zero_where_below(key, f64::from_bits(1));
                if now.agree(now).1 {
                    let row = (&a[place[0] * k..][..k], live);
                    let top = above_all(magnitudes::<E>(row, (strip, stride)), c);
                    let scale = Scale::new(top, product.errors[1]);
                    let sum = eight_sums(row, (strip, stride), c, scale);
                    // An output that is a number already is the same one.
                    now = now.and(product.agree(sum.ends(scale)).0);
                    if now.agree(now).1 {
                        let of_a = E::splat(product.row_digit(place[0], &mut digits[i]));
                        let of_b = of_b.get_or_insert_with(|| product.column_digits(group, 0..k));
                        let of_c = E::load(&inverse_digits([entries].into_iter()));
                        let scale = scale.unless_exact(of_a.fma(E::load(of_b), of_c));
                        now = now.and(product.agree(sum.ends(scale)).0);
                        open |= now.agree(now).1;
                    }
                }
                let mut eight = [0.0; 8];
                now.store(&mut eight);
                copy_eight(&eight, out);
            }
        }
        open
    }

    /// All outputs in one or two columns, with `V` vectors for sums of two parts and `W` for sums
    /// of three parts. Those without a certificate become [`OPEN`], and it returns whether there
    /// are any.
    #[inline(always)]
    fn dots<E: Eight, const V: usize, const W: usize>(&mut self) -> bool {
        let Self { product, width, .. } = *self;
        let Product { a, k, n, .. } = *product;
        let errors = [
            shared_errors::<false>(k, V).plus(product.more),
            shared_errors::<true>(k, W),
        ];
        let mut of_b = [f64::NAN; 2];
        let (mut cancels, mut open) = (false, false);
        for (i, out) in self.out.chunks_exact_mut(width).enumerate() {
            let row = self.first_row + i;
            let mut of_a = f64::NAN;
            for (j, out) in out.iter_mut().enumerate() {
                let mut terms = Terms {
                    a: &a[row * k..][..k],
                    b: &product.columns[j * k..][..k],
                    c: product.c.map_or(0.0, |c| c[row * n + j]),
                    digits: [&mut of_a, &mut of_b[j]],
                };
                let mut ends = [0.0, f64::NAN];
                if !cancels {
                    let mut top = product.rows[row] * product.groups[0][j];
                    if product.c.is_some() {
                        top = with_entry(top, terms.c);
                    }
                    ends = terms.ends::<E, false, V>(Scale::new(top, errors[0]));
                }
                if ends[0] != ends[1] && product.more == 0.0 {
                    let magnitudes = terms.magnitudes::<E>();
                    if magnitudes == 0.0 && terms.vanish() {
                        ends = [0.0; 2];
                    } else {
                        let top = above_all(magnitudes, terms.c);
                        ends = terms.ends::<E, true, W>(Scale::new(top, errors[1]));
                        // The next output is probably like this one.
                        cancels = product.c.is_some() && ends[0].abs() < CANCELLED * top;
                    }
                }
                *out = ends[0] * product.sign + 0.0;
                if ends[0] != ends[1] {
                    *out = f64::from_bits(OPEN);
                    open = true;
                }
            }
        }
        open
    }
}

/// Sums of two parts leave most outputs open that are below this share of `top`.
const CANCELLED: f64 = 1.0 / (1u64 << 45) as f64;

/// The products for one output and the entry of `C`.
struct Terms<'a> {
    a: &'a [f64],
    b: &'a [f64],
    c: f64,
    /// One divided by the last digits of `a` and of `b`. NaN until somebody needs them.
    digits: [&'a mut f64; 2],
}

impl Terms<'_> {
    /// Both ends of the sum of all products less `c`. The errors in `scale` are those of
    /// [`shared_errors`] for `V` vectors.
    #[inline(always)]
    fn ends<E: Eight, const THREE: bool, const V: usize>(&mut self, scale: Scale<f64>) -> [f64; 2] {
        let Self { a, b, c, .. } = *self;
        let mut sum = Raised::<f64, THREE>::new(scale);
        if a.len() < FEW_PRODUCTS {
            for (&a, &b) in a.iter().zip(b) {
                sum = sum.add_product(a, b);
            }
        } else {
            sum = share::<E, THREE, V>(a, b, scale);
        }
        sum = sum.add_product(c, -1.0);
        let ends = sum.ends(scale);
        if ends[0] == ends[1] {
            return ends;
        }
        // The last digits of two entries often tell that something was rounded.
        let first = |entries: &[f64]| {
            let live = entries.iter().find(|x| x.to_bits() << 1 != 0);
            live.map_or(0.0, |&x| inverse_digit(&[x]))
        };
        let ends = sum.ends(scale.unless_exact(first(a) * first(b)));
        if ends[0] != ends[1] {
            return ends;
        }
        let [of_a, of_b] = &mut self.digits;
        if of_a.is_nan() {
            **of_a = inverse_digit(a);
        }
        if of_b.is_nan() {
            **of_b = inverse_digit(b);
        }
        let inverse = **of_a * **of_b + inverse_digit(&[c]);
        sum.ends(scale.unless_exact(inverse))
    }

    /// The magnitudes of all products together, up to rounding errors, or more than that.
    #[inline(always)]
    fn magnitudes<E: Eight>(&self) -> f64 {
        let Self { a, b, .. } = *self;
        let (Some(last_a), Some(last_b)) = (a.last_chunk(), b.last_chunk()) else {
            let products = a.iter().zip(b).map(|(a, b)| (a * b).abs());
            return products.sum();
        };
        // The last eight count twice if there are not more of them.
        let mut sums = [E::splat(0.0); 4];
        sums[0] = E::load(last_a).abs() * E::load(last_b).abs();
        let ((a, few_a), (b, few_b)) = (
            a.as_chunks::<8>().0.as_chunks::<4>(),
            b.as_chunks::<8>().0.as_chunks::<4>(),
        );
        for (a, b) in a.iter().zip(b) {
            for ((sum, a), b) in sums.iter_mut().zip(a).zip(b) {
                *sum = E::load(a).abs().fma(E::load(b).abs(), *sum);
            }
        }
        for (a, b) in few_a.iter().zip(few_b) {
            sums[1] = E::load(a).abs().fma(E::load(b).abs(), sums[1]);
        }
        let mut eight = [0.0; 8];
        ((sums[0] + sums[1]) + (sums[2] + sums[3])).store(&mut eight);
        eight.iter().sum()
    }

    /// Whether every product has a factor that is zero, and `c` is zero as well.
    #[inline(always)]
    fn vanish(&self) -> bool {
        let live = |x: &f64| x.to_bits() << 1 != 0;
        let pairs = self.a.iter().zip(self.b);
        !pairs.fold(live(&self.c), |any, (a, b)| any | (live(a) & live(b)))
    }
}

/// The largest number of products between two calls of [`Raised::settle`] in [`share`].
fn in_a_lane(k: usize, vectors: usize) -> usize {
    (k / (8 * vectors)).clamp(vectors, DEPTH)
}

/// The errors of a sum of `k` products and an entry of `C`, which `V` vectors [`share`].
fn shared_errors<const THREE: bool>(k: usize, vectors: usize) -> Errors {
    if k < FEW_PRODUCTS {
        return Errors::new::<THREE>(k + 1, k + 1, 1);
    }
    // One lane takes in the entry of `C` as well.
    Errors::new::<THREE>(k + 1, in_a_lane(k, vectors) + 1, 8 * (vectors + 1))
}

/// Adds the products of `a` and `b` to `V` running sums of eight lanes and to one for the rest,
/// and returns what all of them have together. There must be at least eight products, and no lane
/// takes more than [`in_a_lane`] of them.
#[inline(always)]
fn share<E: Eight, const THREE: bool, const V: usize>(
    a: &[f64],
    b: &[f64],
    scale: Scale<f64>,
) -> Raised<f64, THREE> {
    let empty = Raised::<E, THREE>::new(scale.splat());
    let (mut now, mut rest) = ([empty; V], empty);
    let tail = (left_out(a), left_out(b));
    let ((a, few_a), (b, few_b)) = (
        a.as_chunks::<8>().0.as_chunks::<V>(),
        b.as_chunks::<8>().0.as_chunks::<V>(),
    );
    for (a, b) in a.chunks(DEPTH).zip(b.chunks(DEPTH)) {
        for now in &mut now {
            *now = now.settle();
        }
        for (a, b) in a.iter().zip(b) {
            for ((now, a), b) in now.iter_mut().zip(a).zip(b) {
                *now = now.add_product(E::load(a), E::load(b));
            }
        }
    }
    for (a, b) in few_a.iter().zip(few_b) {
        rest = rest.add_product(E::load(a), E::load(b));
    }
    if let (Some((a, count)), Some((b, _))) = tail {
        rest = rest.add_product(E::load(a).and(E::last(count)), E::load(b));
    }
    for now in now {
        rest = rest.merge(now, scale.splat());
    }
    rest.fold8(scale)
}

/// At most eight outputs, with zeros after them, and whether one of them is [`OPEN`].
#[inline(always)]
fn load_outputs<E: Eight>(out: &[f64]) -> (E, bool) {
    let out = E::load(&start_of(out));
    out.agree(out)
}

#[inline(always)]
fn first_eight(row: &[f64]) -> &[f64; 8] {
    row.first_chunk().unwrap()
}

/// A bit for each of at most [`BITS`] numbers, which is set if that number is not zero.
#[inline(always)]
fn live_bits(numbers: &[f64]) -> f64 {
    let mut bits = 0;
    for (t, x) in numbers.iter().enumerate() {
        bits |= u64::from(x.to_bits() << 1 != 0) << t;
    }
    f64::from_bits(bits)
}

/// The place of the first number that is not zero, from the [`live_bits`] of all of them.
#[inline(always)]
fn first_live(live: &[f64]) -> Option<usize> {
    let word = live.iter().position(|bits| bits.to_bits() != 0)?;
    Some(word * BITS + live[word].to_bits().trailing_zeros() as usize)
}

/// A bit for each of at most [`BITS`] rows in every lane, which is clear if the entry there is
/// not zero. All other bits are set. From one row to the next it is `stride` numbers.
#[inline(always)]
fn zero_bits<E: Eight>(rows: &[f64], stride: usize) -> E {
    let mut zeros = E::splat_bits(u64::MAX);
    for (t, row) in rows.chunks(stride).enumerate() {
        let row = E::load(first_eight(row));
        let live = E::splat_bits(1 << t).zero_where_below(row.abs(), f64::from_bits(1));
        zeros = zeros.and_not(live);
    }
    zeros
}

/// Zero in each lane where every product has a factor that is zero, and NaN in the others. `live`
/// has the [`live_bits`] of a row of `A`, and `zeros` the [`zero_bits`] of eight columns of `B`.
#[inline(always)]
fn reached<E: Eight>(live: &[f64], zeros: &[[f64; 8]]) -> E {
    let mut none = E::splat_bits(u64::MAX);
    for (&live, zeros) in live.iter().zip(zeros) {
        none = none.and_not(E::splat(live).and_not(E::load(zeros)));
    }
    none.sub_bits(u64::MAX)
}

/// One divided by the last digit of all numbers in each column of `rows`, or up to twice that.
/// Zero for a column of zeros, and infinity if the digit is too small.
///
/// The last digit is the largest power of two that divides all of them.
#[inline(always)]
fn inverse_digits<const N: usize>(rows: impl Iterator<Item = [f64; N]>) -> [f64; N] {
    let mut digits = [f64::INFINITY.to_bits(); N];
    for row in rows {
        for (digit, x) in digits.iter_mut().zip(row) {
            let bits = x.to_bits();
            // Without the last bit that is set, which can be one of the exponent. Then what is
            // left of the number is at most half of it.
            let others = f64::from_bits(bits & bits.wrapping_sub(1));
            // A subnormal number has the digit zero on a CPU that takes it for a zero.
            let last = (x - others).abs().to_bits();
            let last = if bits << 1 == 0 { u64::MAX } else { last };
            *digit = last.min(*digit);
        }
    }
    let mut inverse = [0.0; N];
    for (inverse, digit) in inverse.iter_mut().zip(digits) {
        *inverse = 1.0 / f64::from_bits(digit);
    }
    inverse
}

/// [`inverse_digits`] of a single column.
#[inline(always)]
fn inverse_digit(column: &[f64]) -> f64 {
    let [inverse] = inverse_digits(column.iter().map(|&x| [x]));
    inverse
}

/// The magnitudes of all products for eight neighbouring outputs together, up to rounding errors.
/// The arguments are those of [`eight_sums`].
#[inline(always)]
fn magnitudes<E: Eight>((a, live): (&[f64], &[f64]), (strip, stride): (&[f64], usize)) -> E {
    let mut sum = E::splat(0.0);
    for word in 0..live.len() {
        for t in Places::of(&[live], word) {
            let b = E::load(first_eight(&strip[t * stride..]));
            sum = E::splat(a[t].abs()).fma(b.abs(), sum);
        }
    }
    sum
}

/// Eight neighbouring sums in three parts, less `c`. An entry of the row `a` of `A` meets the first
/// eight numbers in a row of `strip`, which has `stride` numbers from one row to the next. `live`
/// has the [`live_bits`] of `a`.
#[inline(always)]
fn eight_sums<E: Eight>(
    (a, live): (&[f64], &[f64]),
    (strip, stride): (&[f64], usize),
    c: E,
    scale: Scale<E>,
) -> Raised<E, true> {
    let mut sum = Raised::new(scale).add_product(c, E::splat(-1.0));
    for word in 0..live.len() {
        if word.is_multiple_of(DEPTH / BITS) {
            sum = sum.settle();
        }
        for t in Places::of(&[live], word) {
            sum = sum.add_product(E::splat(a[t]), E::load(first_eight(&strip[t * stride..])));
        }
    }
    sum
}

impl Job for Block<'_> {
    /// Whether there are outputs without a certificate.
    type Out = bool;
    #[inline(always)]
    fn run<E: Eight>(mut self) -> bool {
        // For a single output, the first pass has tried all that the second one does. The other
        // algorithm of `product_like` takes no longer than the second pass.
        let last = self.product.n <= 2 || self.product.more > 0.0;
        self.first_pass::<E>() && (last || self.second_pass::<E>())
    }
}

/// Finds the largest magnitude in each row or in each column of `from`, which has `n` columns.
struct Largest<'a> {
    from: &'a [f64],
    n: usize,
    rows: bool,
    /// Zeros at first.
    most: &'a mut [f64],
}

/// The number with the larger magnitude, without its sign. As bit patterns, infinities and NaN are
/// above all others, and it does not matter how the CPU treats subnormal numbers.
#[inline(always)]
fn larger(most: f64, x: f64) -> f64 {
    f64::from_bits(most.to_bits().max(x.to_bits() & (u64::MAX >> 1)))
}

impl Job for Largest<'_> {
    type Out = ();
    #[inline(always)]
    fn run<E: Eight>(self) {
        if self.rows {
            let rows = self.from.chunks_exact(self.n);
            for (most, row) in self.most.iter_mut().zip(rows) {
                *most = row.iter().fold(0.0, |most, &x| larger(most, x));
            }
        } else {
            // Four rows for each time that the results are read and written.
            let mut fours = self.from.chunks_exact(4 * self.n);
            for four in &mut fours {
                let (ab, cd) = four.split_at(2 * self.n);
                let ((a, b), (c, d)) = (ab.split_at(self.n), cd.split_at(self.n));
                let rows = a.iter().zip(b).zip(c.iter().zip(d));
                for (most, ((&a, &b), (&c, &d))) in self.most.iter_mut().zip(rows) {
                    *most = [a, b, c, d].into_iter().fold(*most, larger);
                }
            }
            for row in fours.remainder().chunks_exact(self.n) {
                for (most, &x) in self.most.iter_mut().zip(row) {
                    *most = larger(*most, x);
                }
            }
        }
    }
}

/// The largest magnitude in each row or in each column of `from`, which has `n` columns.
pub(crate) fn largest(from: &[f64], n: usize, rows: bool) -> Vec<f64> {
    let mut most = vec![0.0; if rows { from.len() / n } else { n }];
    dispatch(Largest {
        from,
        n,
        rows,
        most: &mut most,
    });
    most
}

/// Finds a power of two above each row of `A` and above each column of `B`. `rows` and `groups`
/// hold zeros at first.
///
/// The product of two of them is at least four times the sum of the magnitudes of all products.
/// Returns `false` for an entry from `2^480` on or one that is not finite.
fn find_powers(
    (a, b): (&[f64], &[f64]),
    [k, n]: [usize; 2],
    rows: &mut [f64],
    groups: &mut [[f64; 8]],
) -> bool {
    let columns = groups.as_flattened_mut();
    dispatch(Largest {
        from: a,
        n: k,
        rows: true,
        most: &mut *rows,
    });
    // A single column is a row.
    let (from, rows_b) = if n == 1 { (k, true) } else { (n, false) };
    dispatch(Largest {
        from: b,
        n: from,
        rows: rows_b,
        most: &mut columns[..n],
    });
    let factor = 4.0 * k.next_power_of_two() as f64;
    for (powers, factor) in [(rows, factor), (columns, 1.0)] {
        for power in powers {
            let Some(above) = power_above(*power) else {
                return false;
            };
            *power = factor * above;
        }
    }
    true
}

impl Product<'_> {
    /// Computes all outputs, which take about `ns` nanoseconds. Those without a certificate
    /// become [`OPEN`], and it returns whether there are any. `work` is for a single thread.
    fn compute(&self, out: &mut [f64], ns: f64, work: &mut [[f64; 8]]) -> bool {
        let (k, n) = (self.k, self.n);
        let (m, groups, threads) = (out.len() / n, self.groups.len(), threads(ns));
        let block = |[first_row, first_group]: [usize; 2],
                     width: usize,
                     out: &mut [f64],
                     work: &mut [[f64; 8]]| {
            dispatch(Block {
                product: self,
                first_row,
                first_group,
                width,
                out,
                work,
            })
        };
        if threads == 1 {
            let mut open = false;
            for (i, out) in out.chunks_mut(ROWS * n).enumerate() {
                open |= block([i * ROWS, 0], n, out, &mut *work);
            }
            return open;
        }

        let open = AtomicBool::new(false);
        let rows = m.div_ceil(4 * threads).next_multiple_of(4).min(ROWS);
        // Every task makes copies of its own, which many rows can share.
        if rows >= 16 || groups < 4 * threads {
            let buffer = || vec![[0.0; 8]; work_len(rows, [k, n], groups)];
            for_rows(out, rows * n, ns, buffer, |work, i, out| {
                let some = block([i * rows, 0], n, out, work);
                open.fetch_or(some, Ordering::Relaxed);
            });
            return open.into_inner();
        }
        // Every task has some of the columns, and they are in one place until all are done.
        let some = groups.div_ceil(4 * threads).next_multiple_of(WIDEST);
        let mut parts = vec![0.0; m * n];
        let buffer = || vec![[0.0; 8]; work_len(m, [k, n], some)];
        for_rows(&mut parts, m * 8 * some, ns, buffer, |work, i, out| {
            let some = block([0, i * some], out.len() / m, out, work);
            open.fetch_or(some, Ordering::Relaxed);
        });
        for (i, part) in parts.chunks(m * 8 * some).enumerate() {
            let width = part.len() / m;
            for (out, part) in out.chunks_exact_mut(n).zip(part.chunks_exact(width)) {
                out[i * 8 * some..][..width].copy_from_slice(part);
            }
        }
        open.into_inner()
    }

    /// The outputs at the given rows and columns, from the exact engine.
    fn exact(&self, rows: &[usize], columns: &[usize]) -> Result<Vec<f64>, DenseResidualError> {
        let Self { a, b, k, n, .. } = *self;
        let [mut some_a, mut some_b, mut some_c] = [Vec::new(), Vec::new(), Vec::new()];
        let a = match *rows {
            [i] => &a[i * k..][..k],
            _ if rows.len() * k == a.len() => a,
            _ => {
                some_a.reserve_exact(rows.len() * k);
                rows.iter()
                    .for_each(|i| some_a.extend_from_slice(&a[i * k..][..k]));
                &some_a
            }
        };
        let b = if columns.len() == n {
            b
        } else {
            some_b.reserve_exact(k * columns.len());
            for row in b.chunks_exact(n) {
                some_b.extend(columns.iter().map(|&j| row[j]));
            }
            &some_b
        };
        if let Some(c) = self.c {
            some_c.reserve_exact(rows.len() * columns.len());
            for i in rows {
                some_c.extend(columns.iter().map(|&j| c[i * n + j]));
            }
        }
        let c = self.c.map(|_| some_c.as_slice());
        let mut out = vec![0.0; rows.len() * columns.len()];
        let (m, n, positive) = (rows.len(), columns.len(), self.sign > 0.0);
        let way = Way::Engine(ExactResidualEngine::Auto);
        gemm_exact_core(a, b, c, positive, m, k, n, &mut out, way)?;
        Ok(out)
    }

    /// Computes the outputs that are [`OPEN`] with the exact engine.
    fn settle(&self, out: &mut [f64]) -> Result<(), DenseResidualError> {
        let (k, n) = (self.k, self.n);
        let mut any = vec![false; n];
        let mut rows = Vec::new();
        for (i, out) in out.chunks_exact(n).enumerate() {
            let mut count = 0;
            for (any, x) in any.iter_mut().zip(out) {
                *any |= x.is_nan();
                count += usize::from(x.is_nan());
            }
            if count > 0 {
                rows.push((i, count));
            }
        }
        let columns: Vec<usize> = (0..n).filter(|&j| any[j]).collect();

        // An output of a product with a single row takes 2.5 times as long as one of many rows.
        // So rows with enough of these outputs share a product.
        let (mut many, mut ns) = (Vec::new(), 0.0);
        for (i, count) in rows {
            if 5 * count >= 2 * columns.len() {
                many.push(i);
            } else {
                ns += 300.0 + (1.0 + 1.5 * count as f64) * k as f64;
            }
        }
        if !many.is_empty() {
            let some = self.exact(&many, &columns)?;
            for (i, some) in many.iter().zip(some.chunks_exact(columns.len())) {
                for (j, x) in columns.iter().zip(some) {
                    out[i * n + j] = *x;
                }
            }
        }
        if ns == 0.0 {
            return Ok(());
        }
        let failed = AtomicBool::new(false);
        for_rows(out, n, ns, Vec::new, |columns: &mut Vec<usize>, i, out| {
            columns.clear();
            columns.extend((0..n).filter(|&j| out[j].is_nan()));
            if !columns.is_empty() {
                let some = self.exact(&[i], columns);
                failed.fetch_or(some.is_err(), Ordering::Relaxed);
                for (j, x) in columns.iter().zip(some.into_iter().flatten()) {
                    out[*j] = x;
                }
            }
        });
        if failed.into_inner() {
            return Err(DenseResidualError::NonFinite);
        }
        Ok(())
    }
}

/// Whether the outputs in a column become neighbours in the transposed product, whose operands are
/// `B` and `A`, transposed.
fn is_transposed([m, k, n]: [usize; 3]) -> bool {
    n <= 2 && k < FEW_PRODUCTS && m >= FEW_ROWS
}

/// [`Costs`] on this CPU for sums of three parts, or of two.
fn costs(n: usize, three: bool) -> Costs {
    let all = if n <= 2 { &DOT_COSTS } else { &COSTS };
    all[usize::from(has_wide_registers())][usize::from(three)]
}

/// Nanoseconds that an inner index is expected to take in the first pass. `share` is the part of
/// the entries of `A` that are not zero.
fn index_ns([m, _, n]: [usize; 3], share: f64, three: bool) -> f64 {
    let [each, of_a, of_b, ..] = costs(n, three);
    let lanes = if n <= 2 {
        n as f64
    } else {
        // All rows of `A` in a tile have to be zero in the same place.
        let rows = match (has_wide_registers(), three) {
            (true, false) => 4,
            (false, true) => 1,
            _ => 2,
        };
        let zero = (0..rows).fold(1.0, |zero, _| zero * (1.0 - share));
        (1.0 - zero) * n.next_multiple_of(8) as f64
    };
    (each * lanes + of_a) * m as f64 + of_b * n as f64
}

/// Nanoseconds that the first pass is expected to take on one core, with sums of three parts if
/// there is an entry of `C` for each output. `share` is the part of the entries of `A` that are not
/// zero.
fn first_pass_ns(sizes: [usize; 3], share: f64, three: bool) -> f64 {
    let [m, k, n] = sizes;
    if is_transposed(sizes) {
        let copies = (m + n) * k + 2 * m * n;
        return first_pass_ns([n, k, m], share, three) + COPY_NS * copies as f64;
    }
    let [_, _, _, output, _] = costs(n, three);
    CALL_NS + index_ns(sizes, share, three) * k as f64 + output * (m * n) as f64
}

/// Whether it pays to look for inner indices that meet only zeros before the first pass.
pub(crate) fn wants_live_operands(sizes: [usize; 3], three: bool) -> bool {
    !fused() || index_ns(sizes, 1.0, three) > LIVE_NS
}

/// Nanoseconds that [`product`] or [`residual`] is expected to take on one core, or infinity on a
/// CPU where it does not run. `numbers` counts the products and the entries of `A` that are not
/// zero, and `share_of_c` is the part of the entries of `C` that are not zero, if there is a `C`.
pub(crate) fn expected_ns(sizes: [usize; 3], numbers: [f64; 2], share_of_c: Option<f64>) -> f64 {
    if !fused() {
        return f64::INFINITY;
    }
    let [m, k, _] = sizes.map(|size| size as f64);
    let [products, entries] = numbers;
    let three = share_of_c.is_some();
    let first = first_pass_ns(sizes, entries / (m * k), three);
    if sizes[2] <= 2 {
        return first;
    }
    // Outputs without any term cost time, together with their seven neighbours. The zeros of `C`
    // are often in the places that no product reaches. With few products, many outputs are also
    // too small for the first pass.
    let one = reached_share(sizes, products).max(share_of_c.unwrap_or(0.0));
    let four = one * one * one * one;
    let [.., empty] = costs(sizes[2], three);
    let again = empty + 2.0 * entries / m;
    first + again * (1.0 - four * four) * m * sizes[2].div_ceil(8) as f64
}

/// `A B` with each output correctly rounded, or `false` if the exact engine is the better choice.
///
/// It is that on a CPU without a fused multiply-add, and for operands with an entry from `2^480`
/// on. Then nothing is written.
pub(crate) fn product(
    a: &[f64],
    b: &[f64],
    sizes: [usize; 3],
    out: &mut [f64],
) -> Result<bool, DenseResidualError> {
    Ok(certify((a, b, None), [1.0, 0.0], sizes, out)? != Known::Nothing)
}

/// `A B` with the outputs of an algorithm that rounds each of them once, after an error of at most
/// `error` times the magnitudes of all its products together. An exact zero has to be `+0` there,
/// and the error has to be a multiple of each power of two that divides all products.
///
/// Returns whether all outputs are there. NaN stands for those that only the algorithm itself can
/// tell. These are all of them where [`product`] returns `false`, and where the algorithm, which
/// takes `ns` nanoseconds, is the faster one.
pub(crate) fn product_like(
    a: &[f64],
    b: &[f64],
    sizes: [usize; 3],
    (error, ns): (f64, f64),
    out: &mut [f64],
) -> bool {
    let known = if first_pass_ns(sizes, 1.0, false) < ns {
        // The magnitudes are at most a quarter of `top`.
        certify((a, b, None), [1.0, 0.25 * error], sizes, out)
    } else {
        Ok(Known::Nothing)
    };
    if !matches!(known, Ok(Known::All | Known::Some)) {
        out.fill(f64::from_bits(OPEN));
    }
    known == Ok(Known::All)
}

/// `C - A B` in the same way as [`product`].
pub(crate) fn residual(
    (a, b, c): (&[f64], &[f64], &[f64]),
    sizes: [usize; 3],
    out: &mut [f64],
) -> Result<bool, DenseResidualError> {
    if c.len() != out.len() {
        return Err(DenseResidualError::Shape);
    }
    if !is_finite(c) {
        return Err(DenseResidualError::NonFinite);
    }
    let some = c.iter().any(|x| x.to_bits() << 1 != 0);
    let known = certify((a, b, some.then_some(c)), [-1.0, 0.0], sizes, out)?;
    Ok(known != Known::Nothing)
}

/// How many outputs [`certify`] has written. The others are [`OPEN`] if there are some.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Known {
    Nothing,
    Some,
    All,
}

/// `sign (A B - C)`, correctly rounded if `more` is zero. If not, it is the part of `top` that the
/// algorithm of [`product_like`] can be off.
fn certify(
    (a, b, c): (&[f64], &[f64], Option<&[f64]>),
    [sign, more]: [f64; 2],
    [m, k, n]: [usize; 3],
    out: &mut [f64],
) -> Result<Known, DenseResidualError> {
    if m.checked_mul(k) != Some(a.len())
        || k.checked_mul(n) != Some(b.len())
        || m.checked_mul(n) != Some(out.len())
    {
        return Err(DenseResidualError::Shape);
    }
    if k < 2 || out.is_empty() || !fused() {
        return Ok(Known::Nothing);
    }
    if is_transposed([m, k, n]) {
        let mut buffer = vec![0.0; (m + n) * k + 2 * m * n];
        let (of_a, rest) = buffer.split_at_mut(m * k);
        let (of_b, rest) = rest.split_at_mut(k * n);
        let (of_c, columns) = rest.split_at_mut(m * n);
        transpose(a, k, of_a);
        transpose(b, n, of_b);
        if let Some(c) = c {
            transpose(c, n, of_c);
        }
        let some = c.map(|_| &*of_c);
        let known = certify((of_b, of_a, some), [sign, more], [n, k, m], columns)?;
        if known != Known::Nothing {
            transpose(columns, m, out);
        }
        return Ok(known);
    }

    let (row_groups, groups) = (m.div_ceil(8), n.div_ceil(8));
    let pairs = if n == 2 { b.len() } else { 0 };
    let len = row_groups + groups + pairs.div_ceil(8) + work_len(m.min(ROWS), [k, n], groups);
    // A small product does without the heap, and the smallest ones without most of the zeros.
    let (mut fewest, mut few, mut many);
    let buffer = if len <= 16 {
        fewest = [[0.0; 8]; 16];
        &mut fewest[..]
    } else if len <= 64 {
        few = [[0.0; 8]; 64];
        &mut few[..]
    } else {
        many = vec![[0.0; 8]; len];
        &mut many[..]
    };
    let (row_powers, rest) = buffer.split_at_mut(row_groups);
    let (powers, rest) = rest.split_at_mut(groups);
    let (columns, work) = rest.split_at_mut(pairs.div_ceil(8));

    let row_powers = &mut row_powers.as_flattened_mut()[..m];
    let columns = &mut columns.as_flattened_mut()[..pairs];
    let product = Product::new((a, b, c), [sign, more], [k, n], row_powers, powers, columns);
    let Some(product) = product else {
        return Ok(Known::Nothing);
    };
    let ns_for = |share| first_pass_ns([m, k, n], share, c.is_some());
    let mut ns = ns_for(1.0);
    if threads(ns) > 1 {
        // Zeros save time. A sample of them takes much less than the threads can save.
        ns = ns_for(nonzero_share(a));
    }
    if product.compute(out, ns, work) {
        if more > 0.0 {
            return Ok(Known::Some);
        }
        product.settle(out)?;
    }
    Ok(Known::All)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cert::exact_dot_f64;
    use crate::exact::{gemm_exact_product_engine, gemm_exact_residual_engine};
    use crate::lanes::packed::testing::{Bits, on_every_isa};

    /// All outputs for `m` rows, computed as one block.
    #[derive(Clone, Copy)]
    struct Outputs<'a>(&'a Product<'a>, usize);

    impl Job for Outputs<'_> {
        /// The outputs after each pass. For [`product_like`], there is only one.
        type Out = [Vec<f64>; 2];
        #[inline(always)]
        fn run<E: Eight>(self) -> Self::Out {
            let Self(product, m) = self;
            let mut out = vec![0.0; m * product.n];
            let mut block = Block {
                product,
                first_row: 0,
                first_group: 0,
                width: product.n,
                out: &mut out,
                work: &mut vec![
                    [0.0; 8];
                    work_len(m, [product.k, product.n], product.groups.len())
                ],
            };
            assert_eq!(block.first_pass::<E>(), open(block.out) > 0);
            let first = block.out.to_vec();
            if product.n > 2 && product.more == 0.0 {
                assert_eq!(block.second_pass::<E>(), open(block.out) > 0);
            }
            [first, out]
        }
    }

    /// For the number of different vectors.
    #[derive(Clone, Copy)]
    struct Nothing;

    impl Job for Nothing {
        type Out = ();
        #[inline(always)]
        fn run<E: Eight>(self) {}
    }

    /// How many outputs have no certificate.
    fn open(out: &[f64]) -> usize {
        out.iter().filter(|x| x.is_nan()).count()
    }

    fn two(exponent: i32) -> f64 {
        f64::from_bits(((1023 + exponent) as u64) << 52)
    }

    /// What [`Product::new`] writes to.
    struct Buffers {
        rows: Vec<f64>,
        groups: Vec<[f64; 8]>,
        columns: Vec<f64>,
    }

    impl Buffers {
        fn new([m, k, n]: [usize; 3]) -> Self {
            Self {
                rows: vec![0.0; m],
                groups: vec![[0.0; 8]; n.div_ceil(8)],
                columns: vec![0.0; if n == 2 { 2 * k } else { 0 }],
            }
        }

        fn product<'a>(
            &'a mut self,
            operands: (&'a [f64], &'a [f64], Option<&'a [f64]>),
            signs: [f64; 2],
            sizes: [usize; 2],
        ) -> Option<Product<'a>> {
            let Self {
                rows,
                groups,
                columns,
            } = self;
            Product::new(operands, signs, sizes, rows, groups, columns)
        }
    }

    const KINDS: usize = 10;

    /// Operands of all kinds. Some have outputs that no certificate can decide.
    fn operands(bits: &mut Bits, [m, k, n]: [usize; 3], kind: usize) -> [Vec<f64>; 2] {
        let spread = [0, 200, 2, 0, 1, 0, 20, 5, 200, 3][kind];
        let mut numbers =
            |len: usize| -> Vec<f64> { (0..len).map(|_| bits.number(spread)).collect() };
        let [mut a, mut b] = [numbers(m * k), numbers(k * n)];
        let half = k / 2;
        match kind {
            // Every other row takes back what it has added, but for the last bit of a factor.
            2 | 3 | 8 => {
                for row in a.chunks_exact_mut(k).step_by(2) {
                    let (first, second) = row.split_at_mut(half);
                    second.iter_mut().zip(first).for_each(|(y, x)| *y = -*x);
                }
                for i in half * n..2 * half * n {
                    let x = b[i - half * n];
                    b[i] = if kind == 2 { x.next_up() } else { x };
                }
            }
            // Small integers, with one large number for ties.
            4 | 5 => {
                for x in a.iter_mut().chain(&mut b) {
                    *x = (bits.next() % 9) as f64 - 4.0;
                }
                if kind == 5 {
                    a.iter_mut().step_by(k).for_each(|x| *x = two(54));
                    b[..n].fill(1.0);
                }
            }
            // Zeros in random places, and a row and a column of zeros with any sign.
            6 => {
                for x in a.iter_mut().chain(&mut b) {
                    *x = if bits.next() % 3 == 0 { *x } else { 0.0 };
                }
                a[..k].iter_mut().for_each(|x| *x *= 0.0);
                b.iter_mut().step_by(n).for_each(|x| *x *= -0.0);
            }
            // Rows and columns of all sizes, down to subnormal numbers.
            7 => {
                for (i, row) in a.chunks_exact_mut(k).enumerate() {
                    let scale = two([-1000, 0, 470, -300][i % 4]);
                    row.iter_mut().for_each(|x| *x *= scale * two(-30));
                }
                for (j, x) in b.iter_mut().enumerate() {
                    *x *= two([470, -700, 0, -1000, 100][j % n % 5]) * two(-30);
                }
            }
            // An entry that is too large.
            9 => a[m * k / 2] = two(480 + (bits.next() % 500) as i32),
            _ => {}
        }
        [a, b]
    }

    /// The largest magnitude is found wherever it is. Infinities and NaN are above all numbers.
    #[test]
    fn no_place_hides_the_largest_entry() {
        #[derive(Clone, Copy)]
        struct Most<'a>(&'a [f64], usize, bool);
        impl Job for Most<'_> {
            type Out = Vec<u64>;
            #[inline(always)]
            fn run<E: Eight>(self) -> Vec<u64> {
                let Self(from, n, rows) = self;
                let mut most = vec![0.0; if rows { from.len() / n } else { n }];
                let largest = Largest {
                    from,
                    n,
                    rows,
                    most: &mut most,
                };
                largest.run::<E>();
                most.iter().map(|x| x.to_bits()).collect()
            }
        }
        for m in 1..10 {
            for n in [1, 3, 8, 13, 33] {
                for at in 0..m * n {
                    for x in [-4.0, f64::NEG_INFINITY, f64::NAN] {
                        let mut from = vec![-0.5; m * n];
                        from[at] = x;
                        for (rows, len, place) in [(true, m, at / n), (false, n, at % n)] {
                            let mut want = vec![0.5f64.to_bits(); len];
                            want[place] = x.abs().to_bits();
                            for (isa, most) in on_every_isa(Most(&from, n, rows)) {
                                assert_eq!(most, want, "{isa}, {m} by {n}, {x} at {at}");
                            }
                        }
                    }
                }
            }
        }
    }

    /// The bits of `sign (A B - C)`, from big integers.
    fn exact(
        (a, b, c): (&[f64], &[f64], Option<&[f64]>),
        sign: f64,
        [k, n]: [usize; 2],
    ) -> Vec<u64> {
        let column = |j: usize| b[j..].iter().step_by(n).map(|b| sign * b);
        // The last one is for the entry of `C`.
        let columns: Vec<Vec<f64>> = (0..n).map(|j| column(j).chain([-sign]).collect()).collect();
        let mut out = Vec::new();
        for (i, row) in a.chunks_exact(k).enumerate() {
            let mut row = row.to_vec();
            row.push(0.0);
            for (j, column) in columns.iter().enumerate() {
                row[k] = c.map_or(0.0, |c| c[i * n + j]);
                out.push(exact_dot_f64(&row, column).to_bits());
            }
        }
        out
    }

    fn to_bits(x: &[f64]) -> Vec<u64> {
        x.iter().map(|x| x.to_bits()).collect()
    }

    #[test]
    fn every_output_is_the_exact_sum_rounded_once() {
        let mut bits = Bits(1);
        // For every kind of vector, and for `A B`, for `C - A B` with the rounded product, with any
        // `C` and with zeros: how many outputs the first and the second pass decide, and how many
        // both leave open.
        let mut counts = vec![[[[0; 3]; KINDS]; 4]; on_every_isa(Nothing).len()];
        for case in 0..60 * KINDS {
            let mut pick = |from: &[usize]| from[(bits.next() % from.len() as u64) as usize];
            let m = pick(&[1, 2, 3, 4, 5, 8, 9, 16]);
            let k = pick(&[2, 3, 4, 7, 15, 16, 33, 127, 256, 257, 520]);
            let n = pick(&[1, 1, 2, 2, 3, 4, 7, 8, 9, 15, 16, 17, 24, 25, 40]);
            let (sizes, kind) = ([m, k, n], case % KINDS);
            let [a, b] = operands(&mut bits, sizes, kind);
            let rounded = exact((&a, &b, None), 1.0, [k, n]);
            let rounded: Vec<f64> = rounded.into_iter().map(f64::from_bits).collect();
            let largest = rounded.iter().fold(1.0, |most: f64, x| most.max(x.abs()));
            let any: Vec<f64> = (0..m * n)
                .map(|_| {
                    let x = bits.number(100) * largest;
                    match bits.next() % 4 {
                        0 => 0.0,
                        _ if x.is_finite() => x,
                        _ => f64::MAX,
                    }
                })
                .collect();
            let zeros = vec![-0.0; m * n];
            let entries = [None, Some(&rounded), Some(&any), Some(&zeros)];
            for (which, c) in entries.into_iter().enumerate() {
                let what = alloc::format!("{sizes:?}, kind {kind}, C {which}");
                let c = c.map(|c| c.as_slice());
                let sign = if which == 0 { 1.0 } else { -1.0 };
                let want = exact((&a, &b, c), sign, [k, n]);

                let mut buffers = Buffers::new(sizes);
                let some = c.filter(|_| which < 3);
                let prepared = buffers.product((&a, &b, some), [sign, 0.0], [k, n]);
                assert_eq!(prepared.is_some(), kind != 9, "{what}");
                if let Some(product) = &prepared {
                    let results = on_every_isa(Outputs(product, m));
                    for ((isa, passes), counts) in results.iter().zip(&mut counts) {
                        let [some, left] = [0, 1].map(|pass| open(&passes[pass]));
                        let count = &mut counts[which][kind];
                        count[0] += m * n - some;
                        count[1] += some - left;
                        count[2] += left;
                        for out in passes {
                            for (x, want) in out.iter().zip(&want) {
                                let right = x.is_nan() || x.to_bits() == *want;
                                assert!(right, "{isa}, {what}: {x:e}");
                            }
                        }
                    }
                }

                let mut out = vec![f64::NAN; m * n];
                let done = match c {
                    None => product(&a, &b, sizes, &mut out),
                    Some(c) => residual((&a, &b, c), sizes, &mut out),
                };
                assert_eq!(done, Ok(fused() && prepared.is_some()), "{what}");
                if done == Ok(true) {
                    assert_eq!(to_bits(&out), want, "{what}");
                } else {
                    assert!(out.iter().all(|x| x.is_nan()));
                }
            }
        }
        for all in &counts {
            for (which, counts) in all.iter().enumerate() {
                let [
                    ordinary,
                    wide,
                    near,
                    zero,
                    integers,
                    ties,
                    sparse,
                    sizes,
                    far,
                    _,
                ] = counts;
                // Ordinary operands need nothing but the first pass, even if `C` cancels almost all
                // of the product.
                let [first, second, left] = *ordinary;
                assert!(first > 999 * (second + left), "{which}: {all:?}");
                // Without `C`, these need no exact sums. A few do if `C` cancels the largest product,
                // or if it is far below products that cancel each other.
                for [first, second, left] in [wide, near, zero, integers, ties, sparse] {
                    let few = match which {
                        1 | 2 => (first + second) / 50,
                        _ => 0,
                    };
                    assert!(*left <= few, "{which}: {all:?}");
                }
                // The numbers in `C` can do without the rest.
                if which == 2 {
                    continue;
                }
                // The second pass decides outputs far below the largest entries.
                for [_, second, _] in [wide, sparse] {
                    assert!(*second > 50, "{which}: {all:?}");
                }
                // Some outputs need the exact sums. They cancel completely with factors of all
                // sizes, or they lie next to the smallest numbers.
                for [_, _, left] in [sizes, far] {
                    assert!(*left > 20, "{which}: {all:?}");
                }
            }
        }
    }

    /// An output is a number only if all numbers within the error of the other algorithm round to
    /// it, or if that algorithm cannot make an error.
    #[test]
    fn an_output_is_open_where_an_error_can_change_it() {
        let mut bits = Bits(7);
        let (mut known, mut left) = ([0; KINDS], [0; KINDS]);
        for case in 0..40 * KINDS {
            let mut pick = |from: &[usize]| from[(bits.next() % from.len() as u64) as usize];
            let mut sizes = [
                pick(&[1, 3, 4, 40]),
                pick(&[2, 3, 7, 16, 33, 257, 300]),
                pick(&[1, 2, 3, 8, 17, 40]),
            ];
            if case % 9 == 0 {
                // Enough tiles for a look at the first one.
                sizes = [40, 2, 100];
            }
            let ([m, k, n], kind) = (sizes, case % KINDS);
            let [mut a, b] = operands(&mut bits, sizes, kind);
            if case % 3 == 0 && kind != 9 {
                // If the products of a row cancel, those of all rows do.
                for two in a.chunks_exact_mut(2 * k) {
                    two.copy_within(..k, k);
                }
            }
            // From one that almost never matters to one that changes many last bits.
            let error = two([-100, -80, -62, -56][case / KINDS % 4]);

            let mut ends = Vec::new();
            for row in a.chunks_exact(k) {
                for j in 0..n {
                    let column: Vec<f64> = b[j..].iter().step_by(n).copied().collect();
                    let products = || row.iter().zip(&column);
                    // Both numbers with the error of all products.
                    let ends_here = [error, -error].map(|error| {
                        let magnitude = |(a, b): (&f64, &f64)| (a.abs(), error * b.abs());
                        let (x, y): (Vec<f64>, Vec<f64>) = products()
                            .map(|(a, b)| (*a, *b))
                            .chain(products().map(magnitude))
                            .unzip();
                        exact_dot_f64(&x, &y) + 0.0
                    });
                    let magnitudes: f64 = products().map(|(a, b)| (a * b).abs()).sum();
                    // An error of integers is at least one.
                    let exact = matches!(kind, 4 | 5) && error * magnitudes < 1.0;
                    let sum = exact_dot_f64(row, &column) + 0.0;
                    ends.push(if exact { [sum; 2] } else { ends_here });
                }
            }
            let mut check = |what: &str, out: &[f64]| {
                for (x, ends) in out.iter().zip(&ends) {
                    let right = ends.iter().all(|end| end.to_bits() == x.to_bits());
                    assert!(
                        x.is_nan() || right,
                        "{what}, {sizes:?}, kind {kind}, {error:e}: {x:e} for {ends:?}"
                    );
                    known[kind] += usize::from(!x.is_nan());
                    left[kind] += usize::from(x.is_nan());
                }
            };

            let mut buffers = Buffers::new(sizes);
            let prepared = buffers.product((&a, &b, None), [1.0, 0.25 * error], [k, n]);
            if let Some(product) = &prepared {
                for (isa, [out, _]) in on_every_isa(Outputs(product, m)) {
                    check(isa, &out);
                }
            }
            let mut out = vec![0.0; m * n];
            let all = product_like(&a, &b, sizes, (error, f64::INFINITY), &mut out);
            assert_eq!(all, open(&out) == 0);
            check("product_like", &out);
            // No kernel is faster than an algorithm that takes no time.
            assert!(!product_like(&a, &b, sizes, (error, 0.0), &mut out));
            assert_eq!(open(&out), m * n);
        }
        if fused() {
            // Ordinary operands and integers need the other algorithm for few outputs.
            assert!(known[0] > left[0] && left[4] == 0, "{known:?}, {left:?}");
            // Products that cancel, and entries that are too large.
            assert!(
                left[8] > known[8] / 2 && known[9] == 0,
                "{known:?}, {left:?}"
            );
        }
    }

    /// The last digit of a number is its last bit that is set.
    #[test]
    fn the_inverse_of_a_last_digit_is_at_most_twice_as_large() {
        let mut bits = Bits(5);
        let digit = |x: f64| {
            let (field, fraction) = ((x.abs().to_bits() >> 52) as i32, x.to_bits() << 12 >> 12);
            let mantissa = if field > 0 {
                fraction | 1 << 52
            } else {
                fraction
            };
            field.max(1) - 1075 + mantissa.trailing_zeros() as i32
        };
        let power = |exponent: i32| crate::siam::ldexp_f64(1.0, exponent);
        for case in 0..4000 {
            let rows: Vec<[f64; 8]> = (0..1 + case % 5)
                .map(|_| {
                    [(); 8].map(|()| {
                        let zeros = bits.next() % 54;
                        let any = f64::from_bits(bits.next() >> zeros << zeros);
                        let x = [0.0, any, any, bits.number(1022)][(bits.next() % 4) as usize];
                        if x.is_finite() { x } else { -0.0 }
                    })
                })
                .collect();
            let inverse = inverse_digits(rows.iter().copied());
            for (lane, &one) in inverse.iter().enumerate() {
                let column: Vec<f64> = rows.iter().map(|row| row[lane]).collect();
                assert_eq!(inverse_digit(&column).to_bits(), one.to_bits());
            }
            for (lane, &inverse) in inverse.iter().enumerate() {
                let numbers = rows.iter().map(|row| row[lane]).filter(|x| *x != 0.0);
                let Some(least) = numbers.map(digit).min() else {
                    assert_eq!(inverse, 0.0);
                    continue;
                };
                let range = power(-least)..=2.0 * power(-least);
                assert!(
                    range.contains(&inverse),
                    "{rows:?}, lane {lane}: {inverse:e}"
                );
            }
        }
    }

    /// Zeros of either operand and of either sign keep a product from its output.
    #[test]
    fn a_product_reaches_an_output_past_all_zeros() {
        #[derive(Clone, Copy)]
        struct Reached<'a>(&'a [f64], &'a [f64], usize);
        impl Job for Reached<'_> {
            type Out = [f64; 8];
            #[inline(always)]
            fn run<E: Eight>(self) -> [f64; 8] {
                let Self(a, b, n) = self;
                let live: Vec<f64> = a.chunks(BITS).map(live_bits).collect();
                let mut zeros = Vec::new();
                for rows in b.chunks(BITS * n) {
                    let mut eight = [0.0; 8];
                    zero_bits::<E>(rows, n).store(&mut eight);
                    zeros.push(eight);
                }
                let mut reached = [0.0; 8];
                super::reached::<E>(&live, &zeros).store(&mut reached);
                reached
            }
        }
        let mut bits = Bits(3);
        let mut counts = [0; 2];
        for case in 0..600 {
            let k = 2 + (bits.next() % 200) as usize;
            let n = 8 + case % 2;
            // About one product for each output.
            let share = [1, 4, k as u64][case % 3];
            let mut number = |share: u64| match bits.next() % share {
                0 => bits.number(300),
                1 => -0.0,
                _ => 0.0,
            };
            let a: Vec<f64> = (0..k).map(|_| number(k as u64 / share + 1)).collect();
            let mut b: Vec<f64> = (0..k * n).map(|_| number(share)).collect();
            // The smallest number is no zero, and all rows matter.
            b.iter_mut()
                .filter(|x| **x != 0.0)
                .step_by(3)
                .for_each(|x| *x = f64::from_bits(1));
            let mut want = [false; 8];
            for (a, b) in a.iter().zip(b.chunks(n)) {
                for (want, b) in want.iter_mut().zip(b) {
                    *want |= *a != 0.0 && *b != 0.0;
                }
            }
            want.iter().for_each(|&x| counts[usize::from(x)] += 1);
            for (isa, got) in on_every_isa(Reached(&a, &b, n)) {
                assert_eq!(got.map(f64::is_nan), want, "{isa}, case {case}");
                assert!(
                    got.iter().all(|x| x.is_nan() || *x == 0.0),
                    "{isa}, case {case}"
                );
            }
        }
        assert!(counts.iter().all(|&count| count > 500), "{counts:?}");

        // A single product, for every inner index.
        for k in [1, 31, 32, 33, 64, 65] {
            for t in 0..k {
                let (mut a, mut b) = (vec![0.0; k], vec![0.0; 8 * k]);
                a[t] = -1.0;
                b[8 * t + t % 8] = 1.0;
                for (isa, got) in on_every_isa(Reached(&a, &b, 8)) {
                    let want: [bool; 8] = core::array::from_fn(|lane| lane == t % 8);
                    assert_eq!(got.map(f64::is_nan), want, "{isa}, {t} of {k}");
                }
            }
        }
    }

    /// Products that vanish leave the sums of the second pass at zero, which is then no result.
    #[test]
    fn a_product_that_vanishes_is_not_taken_for_zero() {
        let tiny = two(-600);
        // One product of `2^-1200`, two that cancel, a row of zeros, and `3 - 3`.
        let a = [[tiny, 0.0], [tiny, tiny], [0.0, -0.0], [3.0, 1.0]].concat();
        let b = [tiny, -tiny, 0.0, 1.0, -tiny, tiny, 5.0, -3.0];
        let mut buffers = Buffers::new([4, 2, 4]);
        let product = buffers.product((&a, &b, None), [1.0, 0.0], [2, 4]).unwrap();
        #[derive(Clone, Copy)]
        struct Second<'a>(&'a Product<'a>);
        impl Job for Second<'_> {
            type Out = Vec<f64>;
            #[inline(always)]
            fn run<E: Eight>(self) -> Vec<f64> {
                let mut out = vec![f64::NAN; 16];
                let mut block = Block {
                    product: self.0,
                    first_row: 0,
                    first_group: 0,
                    width: 4,
                    out: &mut out,
                    work: &mut [[0.0; 8]; 8],
                };
                block.prepare();
                assert!(block.second_pass::<E>());
                out
            }
        }
        for (isa, out) in on_every_isa(Second(&product)) {
            let left: Vec<bool> = out.iter().map(|x| x.is_nan()).collect();
            let want = [
                // 2^-1200 with both signs, no product, and 2^-600.
                [true, true, false, false],
                // Two products that vanish, and 5 and -2 times 2^-600.
                [true, true, false, false],
                [false; 4],
                // 2 and -2 times 2^-600, 5, and 3 - 3.
                [false; 4],
            ];
            assert_eq!(left, want.concat(), "{isa}: {out:?}");
            let zeros = [2, 8, 9, 10, 11, 15];
            assert!(
                zeros.iter().all(|&i| out[i].to_bits() == 0),
                "{isa}: {out:?}"
            );
            assert_eq!([out[3], out[14]], [tiny, 5.0], "{isa}");
            assert_eq!([out[12], out[13]], [2.0 * tiny, -2.0 * tiny], "{isa}");
        }
    }

    #[test]
    fn outputs_without_a_product_add_to_the_expected_time() {
        let sizes = [64, 100, 60];
        let [m, k, n] = sizes.map(|size| size as f64);
        let first = first_pass_ns(sizes, 1.0, false);
        let ns = |share: f64| expected_ns(sizes, [share * m * k * n, m * k], None);
        if !fused() {
            assert_eq!(ns(1.0), f64::INFINITY);
            return;
        }
        assert!((ns(1.0) / first - 1.0).abs() < 1e-9);
        assert!(ns(0.01) > ns(0.1) && ns(0.1) > ns(0.2));
        // Without any product, this is so in all eight groups of columns.
        let [.., empty] = costs(sizes[2], false);
        assert!((ns(0.0) - first - (empty + 2.0 * k) * m * 8.0).abs() < 1e-6 * first);
        // An entry of `C` is a term as well.
        let with_c = |products, share| expected_ns(sizes, [products, m * k], Some(share));
        let first_with_c = first_pass_ns(sizes, 1.0, true);
        assert!((with_c(0.0, 1.0) / first_with_c - 1.0).abs() < 1e-9);
        assert!(with_c(0.0, 0.0) > with_c(0.0, 0.9) && with_c(0.0, 0.9) > first_with_c);
        // It is enough if there is one of the two.
        assert_eq!(with_c(m * k * n, 0.0), with_c(m * k * n, 1.0));
        // Zeros of `A` save products.
        let sparse = |share| expected_ns(sizes, [m * k * n, share * m * k], None);
        assert!(sparse(0.1) < 0.6 * first && sparse(0.6) < first);
    }

    /// Blocks of rows and of columns, on as many threads as there are.
    #[test]
    fn large_products_match_the_exact_engine() {
        let mut bits = Bits(2);
        for sizes in [
            [3, 40, 1999],
            [1, 300, 700],
            [200, 30, 41],
            [130, 270, 33],
            [500, 64, 1],
            [500, 65, 2],
            // The rows of `A` take the place of the columns.
            [500, 5, 1],
            [77, 2, 2],
            [4000, 15, 2],
        ] {
            // All but the operands with an entry that is too large.
            for kind in 0..KINDS - 1 {
                let [m, k, n] = sizes;
                let [a, b] = operands(&mut bits, sizes, kind);
                let [mut out, mut want] = [vec![f64::NAN; m * n], vec![0.0; m * n]];
                let done = product(&a, &b, sizes, &mut out);
                assert_eq!(done, Ok(fused()));
                let engine = ExactResidualEngine::DeferredDense;
                gemm_exact_product_engine(&a, &b, m, k, n, &mut want, engine).unwrap();
                let same = |x: &[f64], y: &[f64]| {
                    let same = |(x, y): (&f64, &f64)| x.to_bits() == y.to_bits();
                    x.iter().zip(y).all(same)
                };
                assert!(!fused() || same(&out, &want), "{sizes:?}, kind {kind}");

                // The entries of `C` cancel all products, none of them, or those of some rows.
                let products = want.clone();
                for others in [0, m, m / 2] {
                    let mut c = products.clone();
                    c[..others * n].iter_mut().for_each(|x| *x = 0.3 * *x + 1.0);
                    let done = residual((&a, &b, &c), sizes, &mut out);
                    assert_eq!(done, Ok(fused()));
                    gemm_exact_residual_engine(&a, &b, &c, m, k, n, &mut want, engine).unwrap();
                    let same = !fused() || same(&out, &want);
                    assert!(same, "{sizes:?}, kind {kind}, {others} rows");
                }
            }
        }
    }

    #[test]
    fn entries_that_are_not_finite_are_refused() {
        for n in [1, 2, 3, 20] {
            for x in [f64::INFINITY, f64::NEG_INFINITY, f64::NAN] {
                for of_b in [false, true] {
                    let (mut a, mut b) = (vec![1.0; 10], vec![0.5; 5 * n]);
                    if of_b {
                        b[4 * n - 1] = x;
                    } else {
                        a[7] = x;
                    }
                    let mut out = vec![2.0; 2 * n];
                    let done = product(&a, &b, [2, 5, n], &mut out);
                    assert_ne!(done, Ok(true));
                    let c = vec![1.0; 2 * n];
                    let done = residual((&a, &b, &c), [2, 5, n], &mut out);
                    assert_ne!(done, Ok(true));
                    assert!(out.iter().all(|&x| x == 2.0));
                }
            }
        }
        let (mut out, ones) = ([0.0; 4], [1.0; 4]);
        let short = product(&ones[..3], &ones, [2, 2, 2], &mut out);
        assert_eq!(short, Err(DenseResidualError::Shape));
        let short = residual((&ones, &ones, &ones[..3]), [2, 2, 2], &mut out);
        assert_eq!(short, Err(DenseResidualError::Shape));
        for x in [f64::INFINITY, f64::NEG_INFINITY, f64::NAN] {
            let done = residual((&ones, &ones, &[1.0, x, 1.0, 1.0]), [2, 2, 2], &mut out);
            assert_eq!(done, Err(DenseResidualError::NonFinite));
        }
        assert_eq!(out, [0.0; 4]);
    }
}
