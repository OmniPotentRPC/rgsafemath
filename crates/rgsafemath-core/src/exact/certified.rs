// MIT License
// Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>

//! `A B` and `C - A B` on vectors, with a certificate for the rounding of each output.
//!
//! The first pass computes a [`Raised`] sum for every output, and the sum tells whether it is good
//! enough to round the output once. For `A B` it has two parts, which is about twice the working
//! precision. In `C - A B` the entry of `C` often cancels almost all of the products, and three
//! parts leave enough of the difference. The bound of the error comes from the largest entries of
//! a row and of a column.
//!
//! The second pass computes the outputs that are left. A look at the zeros of both operands finds
//! those that no product reaches. The others get a sum of three parts. If the last digits of all
//! terms are large enough, nothing was rounded in it, which decides ties and zeros as well. If the
//! largest entries of a row and a column do not meet, an output can still be too small for the
//! bound, and then an [`Acc`] sum follows, whose bound comes from the errors themselves.
//!
//! What remains lies half way between two numbers or cancels almost all of its terms, and these
//! have very different sizes. The exact engine computes those outputs.
//!
//! Eight or sixteen columns of `B` form a strip. The rows of a strip are copied side by side,
//! up to [`DEPTH`] of them at a time, and meet all rows of `A` in a block while they are in the
//! cache. Some rows of `A` form a tile, and it leaves out the inner indices where all of them are
//! zero. One or two columns would not fill the lanes. There, the lanes share the products of each
//! output.

use super::{DenseResidualError, ExactResidualEngine, SCAN_NS, Way, gemm_exact_core, is_finite};
use crate::elem::exp_certified;
use crate::lanes::Lanes;
use crate::lanes::packed::{Eight, Job, dispatch, fused};
use crate::lanes::raised::{Errors, Raised, Scale, power_above};
use crate::lanes::sum::{Acc, left_out, underflow};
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
const _: () = assert!(DEPTH % BITS == 0);

/// With fewer products for an output, one or two columns do without vectors.
const FEW_PRODUCTS: usize = 16;

/// Expected nanoseconds for a product and for an output on one core of a Ryzen 9 9950X, in sums
/// of two and of three parts.
const COSTS: [[f64; 2]; 2] = [[0.05, 1.0], [0.12, 2.0]];
/// [`COSTS`] for one or two columns.
const DOT_COSTS: [[f64; 2]; 2] = [[0.06, 10.0], [0.13, 15.0]];
/// Expected nanoseconds for an entry of an operand.
const ENTRY_NS: f64 = 0.3;

/// Expected nanoseconds for eight neighbouring outputs if there is one that no product reaches.
const EMPTY_NS: f64 = 10.0;

/// The bits of the exponent.
const POWER: u64 = 0x7ff << 52;

/// All bits of an output without a certificate.
const OPEN: u64 = u64::MAX;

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
}

/// Some rows and columns of the output.
struct Block<'a> {
    product: &'a Product<'a>,
    first_row: usize,
    first_group: usize,
    /// Columns in a row of `out`.
    width: usize,
    out: &'a mut [f64],
    /// For copies and sums. It has as many vectors as [`work_len`] says, or more.
    work: &'a mut [[f64; 8]],
}

/// Vectors for the [`live_bits`] of `rows` rows of `A`.
fn live_len(rows: usize, k: usize) -> usize {
    (rows * k.div_ceil(BITS)).div_ceil(8)
}

/// Vectors for the zeros of a block with `rows` rows and `groups` groups of columns, for the copy
/// of a strip, and for its sums between two copies.
fn work_len(rows: usize, k: usize, groups: usize) -> usize {
    let sums = if k > DEPTH { 3 * rows } else { 0 };
    live_len(rows, k) + WIDEST.min(groups) * (k.min(DEPTH) + sums)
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

/// A power of two that is at least four times all terms of `A B - C` together, if `products` is
/// one for the products alone.
#[inline(always)]
fn with_entry<L: Lanes>(products: L, c: L) -> L {
    (L::splat(2.0) * products + L::splat(8.0) * c.abs()).and(L::splat_bits(POWER))
}

impl<'a> Product<'a> {
    /// `sign (A B - C)` for `k` inner indices and `n` columns, unless an entry is not finite or
    /// from `2^480` on.
    ///
    /// The last three arguments hold zeros at first. They have a number for each row of `A`,
    /// eight for each group of columns, and `2 k` if there are two columns.
    fn new(
        (a, b, c): (&'a [f64], &'a [f64], Option<&'a [f64]>),
        sign: f64,
        [k, n]: [usize; 2],
        rows: &'a mut [f64],
        groups: &'a mut [[f64; 8]],
        columns: &'a mut [f64],
    ) -> Option<Self> {
        if !find_powers((a, b), [k, n], rows, groups) {
            return None;
        }
        if n == 2 {
            // Two columns need a copy in which they do not take turns.
            let (first, second) = columns.split_at_mut(k);
            for ((x, y), &[b, next]) in first.iter_mut().zip(second).zip(b.as_chunks().0) {
                (*x, *y) = (b, next);
            }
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
                Errors::new::<false>(terms, run, 1),
                Errors::new::<true>(terms, run, 1),
            ],
        })
    }

    /// Eight neighbouring entries of `C`, or zeros.
    #[inline(always)]
    fn entries(&self, [row, group]: [usize; 2]) -> [f64; 8] {
        let mut eight = [[0.0; 8]];
        if let Some(c) = self.c {
            copy_start(&c[row * self.n..][..self.n][8 * group..], &mut eight);
        }
        eight[0]
    }

    /// The scale of eight neighbouring sums. `c` is what they subtract, and zero in two parts.
    #[inline(always)]
    fn scale<E: Eight, const THREE: bool>(&self, [row, group]: [usize; 2], c: E) -> Scale<E> {
        let top = E::splat(self.rows[row]) * E::load(&self.groups[group]);
        if THREE {
            Scale::new(with_entry(top, c), self.errors[1])
        } else {
            Scale::new(top, self.errors[0])
        }
    }

    /// The outputs whose two ends are the same number. In the other lanes all bits are set, and
    /// the second result tells whether there are any. An exact zero becomes `+0`.
    #[inline(always)]
    fn agree<E: Eight>(&self, [low, high]: [E; 2]) -> (E, bool) {
        let (sign, zero) = (E::splat(self.sign), E::splat(0.0));
        low.fma(sign, zero).agree(high.fma(sign, zero))
    }
}

/// The outputs where `R` rows of `A` from `row` on meet `C` groups of columns from `group` on.
///
/// Adds their products for the inner indices `inner`. `strip` has the entries of `B`, with
/// `stride` numbers from one row to the next, and `live` the [`live_bits`] of all rows of `A` from
/// `row` on. `sums` holds the sums until the next call, unless
/// it is the last one. That one writes the outputs to the first `columns` columns of `out`, which
/// has `width` of them. Those without a certificate become [`OPEN`], and it returns whether there
/// are any.
///
/// Every loop over the sums has a constant number of steps, and none of them ends early. Only
/// then do the sums stay in registers alone.
#[inline(always)]
fn tile<E: Eight, const THREE: bool, const R: usize, const C: usize>(
    product: &Product<'_>,
    [row, group]: [usize; 2],
    inner: Range<usize>,
    (strip, stride): (&[f64], usize),
    live: &[f64],
    sums: &mut [[f64; 8]],
    (out, [width, columns]): (&mut [f64], [usize; 2]),
) -> bool {
    let mut entries = [[E::splat(0.0); C]; R];
    if THREE && (inner.start == 0 || inner.end == product.k) {
        for (r, entries) in entries.iter_mut().enumerate() {
            for (g, entries) in entries.iter_mut().enumerate() {
                *entries = E::load(&product.entries([row + r, group + g]));
            }
        }
    }
    let first = product.scale::<E, THREE>([row, group], entries[0][0]);
    let mut now = [[Raised::<E, THREE>::new(first); C]; R];
    if inner.start == 0 {
        for (r, (now, entries)) in now.iter_mut().zip(&entries).enumerate() {
            for (g, (now, &c)) in now.iter_mut().zip(entries).enumerate() {
                *now = Raised::new(product.scale::<E, THREE>([row + r, group + g], c));
                if THREE {
                    *now = now.add_product(c, E::splat(-1.0));
                }
            }
        }
    } else {
        let sums: &[_; R] = sums.as_chunks().0.as_chunks::<C>().0.first_chunk().unwrap();
        for (now, sums) in now.iter_mut().zip(sums) {
            for (now, sum) in now.iter_mut().zip(sums) {
                *now = Raised::load(sum);
            }
        }
    }

    let words = product.k.div_ceil(BITS);
    let (mut a, mut places) = ([&product.a[..0]; R], [&live[..0]; R]);
    for (r, (a, places)) in a.iter_mut().zip(&mut places).enumerate() {
        *a = &product.a[(row + r) * product.k..][..inner.end];
        *places = &live[r * words..][..words];
    }
    for word in inner.start / BITS..inner.end.div_ceil(BITS) {
        for t in Places::of(&places, word) {
            let row = &strip[(t - inner.start) * stride..];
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

    if inner.end < product.k {
        let sums = sums.as_chunks_mut().0.as_chunks_mut::<C>().0;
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
            let scale = product.scale::<E, THREE>([row + r, group + g], entries[r][g]);
            let (value, differ) = product.agree(now.ends(scale));
            value.store(values);
            open |= differ;
        }
    }
    for (values, out) in values.iter().zip(out.chunks_mut(width)) {
        for (values, out) in values.iter().zip(out[..columns].chunks_mut(8)) {
            copy_eight(values, out);
        }
    }
    open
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

/// The largest number of products between two calls of [`Raised::settle`] in [`share`].
fn in_a_lane(k: usize, vectors: usize) -> usize {
    (k / (8 * vectors)).clamp(vectors, DEPTH)
}

impl Block<'_> {
    /// How many rows there are, and how many numbers have the [`live_bits`] of one of them.
    #[inline(always)]
    fn sizes(&self) -> [usize; 2] {
        [self.out.len() / self.width, self.product.k.div_ceil(BITS)]
    }

    /// Writes the [`live_bits`] of all rows of `A` to the start of `work`.
    #[inline(always)]
    fn find_zeros(&mut self) {
        let ([count, words], k) = (self.sizes(), self.product.k);
        let a = &self.product.a[self.first_row * k..][..count * k];
        let live = self.work.as_flattened_mut().chunks_exact_mut(words);
        for (live, row) in live.zip(a.chunks_exact(k)) {
            for (live, some) in live.iter_mut().zip(row.chunks(BITS)) {
                *live = live_bits(some);
            }
        }
    }

    /// Computes the outputs in the `C` groups of columns from `group` on, `R` rows at a time, as
    /// [`tile`] does.
    #[inline(always)]
    fn strip<E: Eight, const THREE: bool, const R: usize, const C: usize>(
        &mut self,
        group: usize,
    ) -> bool {
        let Product { b, k, n, .. } = *self.product;
        let [count, words] = self.sizes();
        let at = self.first_group + group;
        let whole = 8 * (at + C) <= n;
        let (live, work) = self.work.split_at_mut(live_len(count, k));
        let (copy, sums) = work.split_at_mut(C * k.min(DEPTH));
        let live = live.as_flattened();
        let mut open = false;
        for start in (0..k).step_by(DEPTH) {
            let inner = start..k.min(start + DEPTH);
            let rows_b = &b[start * n..inner.end * n];
            let strip = if whole && (count <= R || n == 8 * C) {
                // The entries are read only once, or they are side by side in `B`.
                (&rows_b[8 * at..], n)
            } else {
                let copy = &mut copy[..C * inner.len()];
                let (rows, _) = copy.as_chunks_mut::<C>();
                for (to, row) in rows.iter_mut().zip(rows_b.chunks_exact(n)) {
                    copy_start(&row[8 * at..], to);
                }
                (copy.as_flattened(), 8 * C)
            };
            let sizes = [self.width, self.width - 8 * group];
            let mut i = 0;
            while i < count {
                let place = [self.first_row + i, at];
                let out = (&mut self.out[i * self.width + 8 * group..], sizes);
                let sums = sums.get_mut(3 * C * i..).unwrap_or_default();
                let (product, inner, live) = (self.product, inner.clone(), &live[i * words..]);
                if count - i >= R {
                    open |= tile::<E, THREE, R, C>(product, place, inner, strip, live, sums, out);
                    i += R;
                } else {
                    open |= tile::<E, THREE, 1, C>(product, place, inner, strip, live, sums, out);
                    i += 1;
                }
            }
        }
        open
    }

    #[inline(always)]
    fn strips<E: Eight, const THREE: bool, const R: usize, const C: usize>(&mut self) -> bool {
        self.find_zeros();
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

    /// The first pass for one or two columns.
    #[inline(always)]
    fn dots<E: Eight, const THREE: bool, const V: usize>(&mut self) -> bool {
        let product = self.product;
        let Product { a, k, n, .. } = *product;
        let terms = k + usize::from(THREE);
        // One lane takes in the entry of `C` as well.
        let shared = Errors::new::<THREE>(terms, in_a_lane(k, V) + 1, 8 * (V + 1));
        let mut open = false;
        for (i, out) in self.out.chunks_exact_mut(n).enumerate() {
            let row = self.first_row + i;
            let a = &a[row * k..][..k];
            for (j, out) in out.iter_mut().enumerate() {
                let b = &product.columns[j * k..][..k];
                let mut top = product.rows[row] * product.groups[0][j];
                let mut c = 0.0;
                if THREE {
                    c = product.c.map_or(0.0, |c| c[row * n + j]);
                    top = with_entry(top, c);
                }
                let few = k < FEW_PRODUCTS;
                let one = product.errors[usize::from(THREE)];
                let scale = Scale::new(top, if few { one } else { shared });
                let mut sum = Raised::<f64, THREE>::new(scale);
                if few {
                    for (&a, &b) in a.iter().zip(b) {
                        sum = sum.add_product(a, b);
                    }
                } else {
                    sum = share::<E, THREE, V>(a, b, scale);
                }
                if THREE {
                    sum = sum.add_product(c, -1.0);
                }
                let [low, high] = sum.ends(scale);
                *out = low * product.sign + 0.0;
                if low != high {
                    *out = f64::from_bits(OPEN);
                    open = true;
                }
            }
        }
        open
    }

    /// The first pass, with [`Raised`] sums. Outputs without a certificate become [`OPEN`], and
    /// it returns whether there are any.
    #[inline(always)]
    fn first_pass<E: Eight>(&mut self) -> bool {
        // Two or three registers for each sum, and some for the factors and for the steps.
        let (few, three) = (self.product.n <= 2, self.product.c.is_some());
        match (few, three, E::REGISTERS >= 32) {
            (false, false, true) => self.strips::<E, false, 4, WIDEST>(),
            (false, false, false) => self.strips::<E, false, 2, 1>(),
            (false, true, true) => self.strips::<E, true, 2, WIDEST>(),
            (false, true, false) => self.strips::<E, true, 1, 1>(),
            (true, false, true) => self.dots::<E, false, 4>(),
            (true, false, false) => self.dots::<E, false, 2>(),
            (true, true, true) => self.dots::<E, true, 2>(),
            (true, true, false) => self.dots::<E, true, 1>(),
        }
    }

    /// The second pass, for groups of columns with outputs that are [`OPEN`]. Returns whether any
    /// of these outputs are left.
    #[inline(always)]
    fn second_pass<E: Eight>(&mut self) -> bool {
        let Product { a, b, k, n, .. } = *self.product;
        let [count, words] = self.sizes();
        if n <= 2 {
            self.find_zeros();
        }
        let (live, work) = self.work.split_at_mut(live_len(count, k));
        let live = live.as_flattened();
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
        let a = &a[self.first_row * k..][..count * k];

        let mut open = false;
        for first in (0..self.width).step_by(8) {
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

            let strip = &b[8 * self.first_group + first..];
            let (strip, stride) = if columns.len() == 8 && (count == 1 || n == 8) {
                (strip, n)
            } else {
                // The rows share a copy of the entries of `B`.
                for (to, row) in copy.iter_mut().zip(strip.chunks(n)) {
                    copy_start(&row[..columns.len()], core::array::from_mut(to));
                }
                (copy.as_flattened(), 8)
            };
            for (zeros, rows) in zeros.iter_mut().zip(strip.chunks(BITS * stride)) {
                zero_bits::<E>(rows, stride).store(zeros);
            }
            let mut digits = None;
            for i in row..count {
                let out = &mut self.out[i * self.width..][columns.clone()];
                let (mut now, some) = load_outputs::<E>(out);
                if !some {
                    continue;
                }
                let place = [self.first_row + i, self.first_group + first / 8];
                let entries = self.product.entries(place);
                let c = E::load(&entries);
                let live = &live[i * words..][..words];
                let key = reached::<E>(live, zeros).abs() + c.abs();
                now = now.zero_where_below(key, f64::from_bits(1));
                if now.agree(now).1 {
                    let row = &a[i * k..][..k];
                    let of_b = match digits {
                        Some(of_b) => of_b,
                        None => inverse_digits(strip.chunks(stride).map(first_eight)),
                    };
                    digits = Some(of_b);
                    let of_a = inverse_digits(row.as_chunks::<1>().0.iter());
                    let of_c = inverse_digits(core::iter::once(&entries));
                    let inverse = E::splat(of_a[0]) * E::load(&of_b) + E::load(&of_c);
                    let scale = self.product.scale::<E, true>(place, c);
                    let row = (row, live);
                    let ends = eight_sums(row, (strip, stride), c, scale.unless_exact(inverse));
                    // An output that is a number already is the same one.
                    now = now.and(self.product.agree(ends).0);
                    if now.agree(now).1 {
                        let ends = small_sums(row, (strip, stride), c);
                        let (value, _) = self.product.agree(ends);
                        // Next to a zero both ends can be the same, and they are not the sum.
                        let found = E::splat_bits(u64::MAX)
                            .zero_where_below(value.abs(), f64::from_bits(1));
                        now = now.and_not(found.and_not(value));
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
}

/// At most eight outputs, with zeros after them, and whether one of them is [`OPEN`].
#[inline(always)]
fn load_outputs<E: Eight>(out: &[f64]) -> (E, bool) {
    let mut eight = [[0.0; 8]];
    copy_start(out, &mut eight);
    let out = E::load(&eight[0]);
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
fn inverse_digits<'a, const N: usize>(rows: impl Iterator<Item = &'a [f64; N]>) -> [f64; N] {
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

/// Both ends of eight neighbouring sums in three parts, less `c`. An entry of the row `a` of `A`
/// meets the first eight numbers in a row of `strip`, which has `stride` numbers from one row to
/// the next. `live` has the [`live_bits`] of `a`.
#[inline(always)]
fn eight_sums<E: Eight>(
    (a, live): (&[f64], &[f64]),
    (strip, stride): (&[f64], usize),
    c: E,
    scale: Scale<E>,
) -> [E; 2] {
    let mut sum = Raised::<E, true>::new(scale).add_product(c, E::splat(-1.0));
    for word in 0..live.len() {
        if word % (DEPTH / BITS) == 0 {
            sum = sum.settle();
        }
        for t in Places::of(&[live], word) {
            sum = sum.add_product(E::splat(a[t]), E::load(first_eight(&strip[t * stride..])));
        }
    }
    sum.ends(scale)
}

/// [`eight_sums`] with a bound from the errors themselves. It is good for outputs far below the
/// largest factors, but not for zeros.
#[inline(always)]
fn small_sums<E: Eight>(
    (a, live): (&[f64], &[f64]),
    (strip, stride): (&[f64], usize),
    c: E,
) -> [E; 2] {
    let mut sum = Acc::<E, true>::new(E::splat(0.0) - c);
    for word in 0..live.len() {
        for t in Places::of(&[live], word) {
            sum = sum.add_product(E::splat(a[t]), E::load(first_eight(&strip[t * stride..])));
        }
    }
    sum.ends(a.len() + 1, underflow(a.len(), 0.0))
}

impl Job for Block<'_> {
    /// Whether there are outputs without a certificate.
    type Out = bool;
    #[inline(always)]
    fn run<E: Eight>(mut self) -> bool {
        self.first_pass::<E>() && self.second_pass::<E>()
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
            let buffer = || vec![[0.0; 8]; work_len(rows, k, groups)];
            for_rows(out, rows * n, ns, buffer, |work, i, out| {
                let some = block([i * rows, 0], n, out, work);
                open.fetch_or(some, Ordering::Relaxed);
            });
            return open.into_inner();
        }
        // Every task has some of the columns, and they are in one place until all are done.
        let some = groups.div_ceil(4 * threads).next_multiple_of(WIDEST);
        let mut parts = vec![0.0; m * n];
        let buffer = || vec![[0.0; 8]; work_len(m, k, some)];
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

/// Nanoseconds that the first pass is expected to take on one core, with sums of three parts if
/// there is an entry of `C` for each output. `share` is the part of the entries of `A` that are not
/// zero.
fn first_pass_ns(sizes: [usize; 3], share: f64, three: bool) -> f64 {
    let [m, k, n] = sizes.map(|size| size as f64);
    let (costs, lanes) = if sizes[2] <= 2 {
        (DOT_COSTS, n)
    } else {
        // Some rows of `A` have to be zero in the same place.
        let zero = (1.0 - share) * (1.0 - share);
        let live = 1.0 - if three { zero } else { zero * zero };
        (COSTS, live * (8 * sizes[2].div_ceil(8)) as f64)
    };
    let [each, output] = costs[usize::from(three)];
    (each * lanes * m + ENTRY_NS * (m + n)) * k + output * m * n
}

/// Whether the first pass takes no longer than a scan of both operands, so that there is no better
/// way for these sizes.
pub(crate) fn beats_a_scan(sizes: [usize; 3], three: bool) -> bool {
    let [m, k, n] = sizes.map(|size| size as f64);
    fused() && first_pass_ns(sizes, 1.0, three) <= SCAN_NS * k * (m + n)
}

/// Nanoseconds that [`product`] or [`residual`] is expected to take on one core, or infinity on a
/// CPU where it does not run. `numbers` counts the products and the entries of `A` that are not
/// zero.
pub(crate) fn expected_ns(sizes: [usize; 3], numbers: [usize; 2], three: bool) -> f64 {
    if !fused() {
        return f64::INFINITY;
    }
    let [m, k, n] = sizes.map(|size| size as f64);
    let [products, entries] = numbers.map(|count| count as f64);
    // The share of outputs that a product reaches, if the zeros are in random places. The others
    // cost time together with their seven neighbours. With few products, many outputs are also
    // too small for the first pass.
    let one = 1.0 - exp_certified(-products / (m * n));
    let four = one * one * one * one;
    let again = EMPTY_NS + entries / m;
    first_pass_ns(sizes, entries / (m * k), three)
        + again * (1.0 - four * four) * m * (n / 8.0).ceil()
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
    certify((a, b, None), 1.0, sizes, out)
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
    certify((a, b, some.then_some(c)), -1.0, sizes, out)
}

/// `sign (A B - C)`.
fn certify(
    (a, b, c): (&[f64], &[f64], Option<&[f64]>),
    sign: f64,
    [m, k, n]: [usize; 3],
    out: &mut [f64],
) -> Result<bool, DenseResidualError> {
    if m.checked_mul(k) != Some(a.len())
        || k.checked_mul(n) != Some(b.len())
        || m.checked_mul(n) != Some(out.len())
    {
        return Err(DenseResidualError::Shape);
    }
    if k < 2 || out.is_empty() || !fused() {
        return Ok(false);
    }

    let (row_groups, groups) = (m.div_ceil(8), n.div_ceil(8));
    let pairs = if n == 2 { k.div_ceil(4) } else { 0 };
    // A small product does without the heap.
    let (mut few, mut many) = ([[0.0; 8]; 64], Vec::new());
    let len = row_groups + groups + pairs + work_len(m.min(ROWS), k, groups);
    let buffer = if len <= few.len() {
        &mut few[..]
    } else {
        many.resize(len, [0.0; 8]);
        &mut many[..]
    };
    let (row_powers, rest) = buffer.split_at_mut(row_groups);
    let (powers, rest) = rest.split_at_mut(groups);
    let (columns, work) = rest.split_at_mut(pairs);

    let row_powers = &mut row_powers.as_flattened_mut()[..m];
    let columns = columns.as_flattened_mut();
    let product = Product::new((a, b, c), sign, [k, n], row_powers, powers, columns);
    let Some(product) = product else {
        return Ok(false);
    };
    let ns = first_pass_ns([m, k, n], 1.0, c.is_some());
    if product.compute(out, ns, work) {
        product.settle(out)?;
    }
    Ok(true)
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
        /// The outputs after each pass.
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
                work: &mut vec![[0.0; 8]; work_len(m, product.k, product.groups.len())],
            };
            assert_eq!(block.first_pass::<E>(), open(block.out) > 0);
            let first = block.out.to_vec();
            assert_eq!(block.second_pass::<E>(), open(block.out) > 0);
            [first, out]
        }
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
            sign: f64,
            sizes: [usize; 2],
        ) -> Option<Product<'a>> {
            let Self {
                rows,
                groups,
                columns,
            } = self;
            Product::new(operands, sign, sizes, rows, groups, columns)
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
        // For `A B`, for `C - A B` with the rounded product, with any `C` and with zeros: how many
        // outputs the first and the second pass decide, and how many both leave open.
        let mut counts = [[[0; 3]; KINDS]; 4];
        for case in 0..60 * KINDS {
            let mut pick = |from: &[usize]| from[(bits.next() % from.len() as u64) as usize];
            let m = pick(&[1, 2, 3, 4, 5, 8, 9]);
            let k = pick(&[2, 3, 4, 7, 15, 16, 33, 127, 256, 257, 520]);
            let n = pick(&[1, 1, 2, 2, 3, 4, 7, 8, 9, 15, 16, 17, 24, 25]);
            let (sizes, kind) = ([m, k, n], case % KINDS);
            let [a, b] = operands(&mut bits, sizes, kind);
            let rounded = exact((&a, &b, None), 1.0, [k, n]);
            let rounded: Vec<f64> = rounded.into_iter().map(f64::from_bits).collect();
            let largest = rounded.iter().fold(1.0, |most: f64, x| most.max(x.abs()));
            let any: Vec<f64> = (0..m * n)
                .map(|_| bits.number(100) * largest * if bits.next() % 4 == 0 { 0.0 } else { 1.0 })
                .collect();
            let any: Vec<f64> = any
                .into_iter()
                .map(|x| if x.is_finite() { x } else { f64::MAX })
                .collect();
            let zeros = vec![-0.0; m * n];
            for (which, c) in [None, Some(&rounded), Some(&any), Some(&zeros)]
                .into_iter()
                .enumerate()
            {
                let what = alloc::format!("{sizes:?}, kind {kind}, C {which}");
                let c = c.map(|c| c.as_slice());
                let sign = if which == 0 { 1.0 } else { -1.0 };
                let want = exact((&a, &b, c), sign, [k, n]);

                let mut buffers = Buffers::new(sizes);
                let some = c.filter(|_| which < 3);
                let prepared = buffers.product((&a, &b, some), sign, [k, n]);
                assert_eq!(prepared.is_some(), kind != 9, "{what}");
                if let Some(product) = &prepared {
                    let results = on_every_isa(Outputs(product, m));
                    let [some, left] = [0, 1].map(|pass| open(&results[0].1[pass]));
                    let count = &mut counts[which][kind];
                    count[0] += m * n - some;
                    count[1] += some - left;
                    count[2] += left;
                    for (isa, passes) in &results {
                        for (out, same) in passes.iter().zip(&results[0].1) {
                            for ((x, same), want) in out.iter().zip(same).zip(&want) {
                                // The number of lanes that share a dot product is not the same.
                                let same = n <= 2 || x.to_bits() == same.to_bits();
                                assert!(same, "{isa}, {what}");
                                let right = x.is_nan() || x.to_bits() == *want;
                                assert!(right, "{isa}, {what}");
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
        for (which, counts) in counts.iter().enumerate() {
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
            // Ordinary operands need nothing but the first pass, even if `C` cancels almost all of
            // the product.
            let [first, second, left] = *ordinary;
            assert!(first > 999 * (second + left), "{which}: {counts:?}");
            // The second one decides ties, zeros, and outputs far below the largest entries. Only
            // the numbers in `C` can do without it.
            for [_, second, left] in [near, zero, integers, ties, sparse] {
                assert!(
                    (which == 2 || *second > 50) && *left == 0,
                    "{which}: {counts:?}"
                );
            }
            assert!(which == 2 || wide[1] > 50, "{which}: {counts:?}");
            // Some outputs need the exact sums. They cancel completely with factors of all sizes,
            // or they lie next to the smallest numbers.
            for [_, _, left] in [sizes, far] {
                assert!(which == 2 || *left > 20, "{which}: {counts:?}");
            }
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
            let inverse = inverse_digits(rows.iter());
            for (lane, inverse) in inverse.into_iter().enumerate() {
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
        let product = buffers.product((&a, &b, None), 1.0, [2, 4]).unwrap();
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
        let some = |share: f64, all: f64| (share * all) as usize;
        let ns = |share: f64| expected_ns(sizes, [some(share, m * k * n), 64 * 100], false);
        if !fused() {
            assert_eq!(ns(1.0), f64::INFINITY);
            return;
        }
        assert!((ns(1.0) / first - 1.0).abs() < 1e-9);
        assert!(ns(0.01) > ns(0.1) && ns(0.1) > ns(0.2));
        // Without any product, this is so in all eight groups of columns.
        assert!((ns(0.0) - first - (EMPTY_NS + k) * m * 8.0).abs() < 1e-6 * first);
        // Zeros of `A` save products.
        let sparse = |share| expected_ns(sizes, [64 * 100 * 60, some(share, m * k)], false);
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

                let c = want.clone();
                let done = residual((&a, &b, &c), sizes, &mut out);
                assert_eq!(done, Ok(fused()));
                gemm_exact_residual_engine(&a, &b, &c, m, k, n, &mut want, engine).unwrap();
                assert!(!fused() || same(&out, &want), "{sizes:?}, kind {kind}");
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
