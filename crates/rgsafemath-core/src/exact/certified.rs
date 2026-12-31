// MIT License
// Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>

//! `A B` and `C - A B` on vectors, with a certificate for the rounding of each output.
//!
//! The first pass computes a [`Raised`] sum for every output, and the sum tells whether it is good
//! enough to round the output once. Its bound comes from the norms of a row and of a column, whose
//! product is at least the sum of the magnitudes of all products. Two parts have about twice the
//! working precision. An entry of `C` often cancels almost all of the products, and three parts
//! then leave enough of the difference. The first outputs of a block show which of the two it
//! takes. If all terms are multiples of a power of two above the bound, nothing was rounded. That
//! decides ties and zeros as well.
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
//! zero. A few columns would not fill the lanes, and [`narrow`] takes those.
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
use crate::shared::{for_rows, threads};
use alloc::{vec, vec::Vec};
use core::ops::Range;
use core::sync::atomic::{AtomicBool, Ordering};

mod narrow;

/// Rows of `B` that are copied at a time, and products between two calls of
/// [`Raised::settle`].
const DEPTH: usize = 256;

/// Rows of `A` in a block.
const ROWS: usize = 256;

/// Vectors in a row of the widest strip.
const WIDEST: usize = 2;

/// Neighbouring entries whose zeros are the bits of one number, see [`Product::row`]. It has other
/// bits as well, and they tell a number without any of these entries from a zero.
const BITS: usize = 32;
const _: () = assert!(DEPTH.is_multiple_of(BITS));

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
/// [`COSTS`] for the few columns of [`narrow`].
const NARROW_COSTS: [[Costs; 2]; 2] = [
    [[0.18, 0.13, 0.19, 4.6, 0.0], [0.56, 0.12, 0.48, 7.3, 0.0]],
    [[0.10, 0.05, 0.09, 5.5, 0.0], [0.28, 0.05, 0.22, 6.8, 0.0]],
];
/// Expected nanoseconds for a call.
const CALL_NS: f64 = 150.0;
/// Expected nanoseconds for an entry of an operand in [`Product::new`], or for an output that is
/// copied.
const LOOK_NS: f64 = 0.1;
/// An inner index has to take this many nanoseconds, or it costs as much to find out that it meets
/// only zeros.
const LIVE_NS: f64 = 4.0;

/// The bits of the exponent.
pub(super) const POWER: u64 = 0x7ff << 52;

/// All bits of an output without a certificate.
const OPEN: u64 = u64::MAX;

/// `2^-800`. What products near the smallest numbers lose is far below the bound of a sum with
/// this `top`.
const FLOOR: f64 = f64::from_bits((1023 - 800) << 52);

/// The operands of `sign (A B - C)`, with `k` inner indices and `n` columns.
#[derive(Clone, Copy)]
struct Operands<'a> {
    a: &'a [f64],
    b: &'a [f64],
    /// There is none for `A B`, or if it is zero.
    c: Option<&'a [f64]>,
    /// This is `-1` for `C - A B`.
    sign: f64,
    /// What the algorithm of [`product_like`] adds to the error bound, as a part of `top`. Zero
    /// for outputs that are correctly rounded.
    more: f64,
    k: usize,
    n: usize,
}

/// The operands, and what all blocks need to know about them.
struct Product<'a> {
    operands: Operands<'a>,
    /// See [`Product::row`].
    rows: &'a [f64],
    /// Four times a power of two above the norm of each column of `B`, and zero for a column of
    /// zeros. Eight columns in each group, with zeros after the last one.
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
    /// For the last digits of the rows, for copies and for sums. It has as many vectors as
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
    /// Rows with `stride` entries of `B`. Those of the strip begin at `offset` in each of them.
    rows: &'a [f64],
    stride: usize,
    offset: usize,
    /// One divided by the last digits that the columns have in the first `known` rows of `B`.
    digits: [[f64; 8]; C],
    known: usize,
}

/// What a block has for its rows from `first` on.
struct Rows<'a> {
    first: usize,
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

/// Numbers in a [`Product::row`].
fn row_len(k: usize) -> usize {
    1 + k.div_ceil(BITS)
}

/// Vectors for a block with `rows` rows and `groups` groups of columns: for the last digits of its
/// rows, for the copy of a strip, and for the sums between two copies.
fn work_len(rows: usize, k: usize, groups: usize) -> usize {
    let sums = if k > DEPTH { 3 * rows } else { 0 };
    rows.div_ceil(8) + WIDEST.min(groups) * (k.min(DEPTH) + sums)
}

/// The vectors of a buffer that start at a multiple of 64 bytes. That is all but one of them or
/// more. A vector in two lines of the cache takes twice as long to read.
fn aligned(buffer: &mut [[f64; 8]]) -> &mut [[f64; 8]] {
    let numbers = buffer.as_flattened_mut();
    let skip = numbers.as_ptr().align_offset(64).min(7);
    numbers[skip..].as_chunks_mut().0
}

/// The places of the bits that are set, from `first` on.
struct Places {
    bits: u64,
    first: usize,
}

impl Places {
    /// The inner indices of the entries that are not zero, from number `word` of a
    /// [`Product::row`].
    #[inline(always)]
    fn of(live: &[f64], word: usize) -> Self {
        Self {
            bits: live[word].to_bits(),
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

/// The first eight numbers, with zeros after the last one.
#[inline(always)]
fn start_of(from: &[f64]) -> [f64; 8] {
    let mut eight = [0.0; 8];
    for (to, from) in eight.iter_mut().zip(from) {
        *to = *from;
    }
    eight
}

/// Copies `C` vectors from each row of `from`, which has `stride` numbers, beginning at `offset`.
/// After the end of the row come zeros.
#[inline(always)]
fn copy_rows<E: Eight, const C: usize>(
    from: &[f64],
    [stride, offset]: [usize; 2],
    to: &mut [[f64; 8]],
) {
    let to = to.as_chunks_mut::<C>().0;
    for (to, row) in to.iter_mut().zip(from.chunks_exact(stride)) {
        let row = &row[offset..];
        for (g, to) in to.iter_mut().enumerate() {
            E::load_start(&row[8 * g..]).store(to);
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

/// More than the norm of numbers whose `squares` have been added with rounding errors. These are
/// below a thousandth of the sum, and what is lost near the smallest numbers is below [`FLOOR`].
#[inline(always)]
fn above_norm<L: Lanes>(squares: L) -> L {
    squares.fma(L::splat(1.001), L::splat(FLOOR)).sqrt()
}

/// `sign` times the sums whose two ends are the same number. In the other lanes all bits are set,
/// and the second result tells whether there are any. An exact zero becomes `+0`.
#[inline(always)]
fn agree<E: Eight>(sign: f64, [low, high]: [E; 2]) -> (E, bool) {
    let (sign, zero) = (E::splat(sign), E::splat(0.0));
    low.fma(sign, zero).agree(high.fma(sign, zero))
}

/// Whether a number is zero, with any sign.
#[inline(always)]
fn is_zero(x: &f64) -> bool {
    x.to_bits() << 1 == 0
}

impl<'a> Product<'a> {
    /// Looks at all entries of `A` and `B`. Nothing if one of them is not finite, or if the norm of
    /// a row or of a column is from `2^480` on.
    ///
    /// `rows` has [`row_len`] numbers for each row of `A`, and `groups` holds zeros at first.
    fn new(
        operands: Operands<'a>,
        rows: &'a mut [f64],
        groups: &'a mut [[f64; 8]],
    ) -> Option<Self> {
        let Operands { a, b, k, n, .. } = operands;
        // All at once, or some for each task.
        let some = |all: usize, ns: f64| match threads(ns) {
            1 => all,
            threads => all.div_ceil(4 * threads),
        };
        let refused = AtomicBool::new(false);
        let (len, ns) = (row_len(k), LOOK_NS * a.len() as f64);
        let some_rows = some(rows.len() / len, ns);
        let look = |_: &mut (), i: usize, rows: &mut [f64]| {
            let a = &a[i * some_rows * k..][..rows.len() / len * k];
            refused.fetch_or(!dispatch(RowsOfA { a, k, rows }), Ordering::Relaxed);
        };
        for_rows(rows, some_rows * len, ns, || (), look);

        let ns = LOOK_NS * b.len() as f64;
        let some_groups = some(groups.len(), ns);
        let look = |_: &mut (), i: usize, groups: &mut [[f64; 8]]| {
            let first = 8 * i * some_groups;
            let columns = ColumnsOfB {
                b,
                n,
                first,
                groups,
            };
            refused.fetch_or(!dispatch(columns), Ordering::Relaxed);
        };
        for_rows(groups, some_groups, ns, || (), look);
        if refused.into_inner() {
            return None;
        }

        // The entry of `C` is one more product.
        let (terms, run) = (k + 1, k.min(DEPTH) + 1);
        Some(Self {
            operands,
            rows,
            groups,
            errors: [
                Errors::new::<false>(terms, run, 1).plus(operands.more),
                Errors::new::<true>(terms, run, 1),
            ],
        })
    }

    /// A power of two above the norm of row `i` of `A`, or zero for a row of zeros. After that a bit
    /// for each entry, [`BITS`] of them in each number, which is set if that entry is not zero.
    #[inline(always)]
    fn row(&self, i: usize) -> (f64, &'a [f64]) {
        let len = row_len(self.operands.k);
        let row = &self.rows[i * len..][..len];
        (row[0], &row[1..])
    }

    /// Eight neighbouring entries of `C`, or zeros.
    #[inline(always)]
    fn entries<E: Eight>(&self, [row, group]: [usize; 2]) -> E {
        let Operands { c, n, .. } = self.operands;
        match c {
            Some(c) => E::load_start(&c[row * n..][..n][8 * group..]),
            None => E::splat(0.0),
        }
    }

    /// The scale of eight neighbouring sums, which subtract `c`.
    #[inline(always)]
    fn scale<E: Eight, const THREE: bool>(&self, [row, group]: [usize; 2], c: E) -> Scale<E> {
        let mut top = E::splat(self.row(row).0) * E::load(&self.groups[group]);
        if self.operands.c.is_some() {
            top = with_entry(top, c);
        }
        Scale::new(top, self.errors[usize::from(THREE)])
    }

    /// One divided by the last digit of row `i` of `A`, see [`inverse_digits`].
    #[inline(always)]
    fn row_digit(&self, i: usize, known: &mut f64) -> f64 {
        let Operands { a, k, .. } = self.operands;
        if known.is_nan() {
            *known = inverse_digit(&a[i * k..][..k]);
        }
        *known
    }

    /// One divided by the last digits that eight columns have in the given rows of `B`, see
    /// [`inverse_digits`].
    #[inline(always)]
    fn column_digits(&self, group: usize, rows: Range<usize>) -> [f64; 8] {
        let Operands { b, n, .. } = self.operands;
        let rows = b[rows.start * n..rows.end * n].chunks_exact(n);
        inverse_digits(rows.map(|row| start_of(&row[8 * group..])))
    }
}

/// Some rows of `A`.
struct RowsOfA<'a> {
    a: &'a [f64],
    k: usize,
    /// One [`Product::row`] after the other.
    rows: &'a mut [f64],
}

impl Job for RowsOfA<'_> {
    /// Whether all numbers are finite and all norms are below `2^480`.
    type Out = bool;
    #[inline(always)]
    fn run<E: Eight>(self) -> bool {
        let rows = self.rows.chunks_exact_mut(row_len(self.k));
        for (known, row) in rows.zip(self.a.chunks_exact(self.k)) {
            let mut squares = [E::splat(0.0); BITS / 8];
            let mut any = 0;
            for (live, some) in known[1..].iter_mut().zip(row.chunks(BITS)) {
                let bits = match some.first_chunk::<BITS>() {
                    Some(all) => add_squares(all, &mut squares),
                    None => add_squares(some, &mut squares),
                };
                *live = f64::from_bits(bits);
                any |= bits;
            }
            let [s0, s1, s2, s3] = squares;
            let squares = ((s0 + s1) + (s2 + s3)).total();
            let Some(power) = power_above(above_norm(squares)) else {
                return false;
            };
            known[0] = if any == 0 { 0.0 } else { power };
        }
        true
    }
}

/// Adds the squares of at most [`BITS`] numbers to `squares`, and returns a bit for each of them,
/// which is set if that number is not zero.
#[inline(always)]
fn add_squares<E: Eight>(numbers: &[f64], squares: &mut [E; BITS / 8]) -> u64 {
    let mut live = 0;
    for (i, (squares, eight)) in squares.iter_mut().zip(numbers.chunks(8)).enumerate() {
        let x = E::load_start(eight);
        *squares = x.fma(x, *squares);
        live |= u64::from(x.live()) << (8 * i);
    }
    live
}

/// The columns of `B` from `first` on, which has `n` of them.
struct ColumnsOfB<'a> {
    b: &'a [f64],
    n: usize,
    first: usize,
    /// Zeros, which become some of the `groups` of a [`Product`].
    groups: &'a mut [[f64; 8]],
}

impl Job for ColumnsOfB<'_> {
    /// Whether all numbers are finite and all norms are below `2^480`.
    type Out = bool;
    #[inline(always)]
    fn run<E: Eight>(self) -> bool {
        let Self {
            b,
            n,
            first,
            groups,
        } = self;
        let width = (n - first).min(8 * groups.len());
        // Four rows for each time that the sums are read and written.
        let mut fours = b.chunks_exact(4 * n);
        for four in &mut fours {
            let mut rows = [&four[..0]; 4];
            for (i, row) in rows.iter_mut().enumerate() {
                *row = &four[i * n + first..][..width];
            }
            add_rows_of_squares::<E, 4>(rows, groups);
        }
        for row in fours.remainder().chunks_exact(n) {
            add_rows_of_squares::<E, 1>([&row[first..][..width]], groups);
        }
        for (group, first) in groups.iter_mut().zip((first..).step_by(8)) {
            let squares = *group;
            above_norm(E::load(&squares)).store(group);
            for (j, power) in group.iter_mut().enumerate() {
                let mut column = b.iter().skip(first + j).step_by(n);
                *power = match power_above(*power) {
                    // Nothing comes after the last column.
                    _ if first + j >= n => 0.0,
                    _ if squares[j] == 0.0 && column.all(is_zero) => 0.0,
                    Some(power) => 4.0 * power,
                    None => return false,
                };
            }
        }
        true
    }
}

/// Adds the squares of the numbers in `R` rows of the same length to those in `squares`, which has
/// room for one row.
#[inline(always)]
fn add_rows_of_squares<E: Eight, const R: usize>(rows: [&[f64]; R], squares: &mut [[f64; 8]]) {
    let (whole, len) = (rows[0].len() / 8, rows[0].len());
    let mut eights = [&[[0.0; 8]; 0][..]; R];
    for (eights, row) in eights.iter_mut().zip(&rows) {
        *eights = &row.as_chunks().0[..whole];
    }
    for (g, squares) in squares[..whole].iter_mut().enumerate() {
        let mut sum = E::load(squares);
        for eights in &eights {
            let x = E::load(&eights[g]);
            sum = x.fma(x, sum);
        }
        sum.store(squares);
    }
    if 8 * whole < len {
        let mut sum = E::load(&squares[whole]);
        for row in &rows {
            let x = E::load_start(&row[8 * whole..]);
            sum = x.fma(x, sum);
        }
        sum.store(&mut squares[whole]);
    }
}

/// Adds the products of an entry in each row of `A` with the first `C` vectors of a row of `B`.
#[inline(always)]
fn add_row<E: Eight, const THREE: bool, const R: usize, const C: usize>(
    now: &mut [[Raised<E, THREE>; C]; R],
    a: &[&f64; R],
    b: &[f64],
) {
    let Some(from) = b.as_chunks().0.first_chunk::<C>() else {
        return;
    };
    let mut b = [E::splat(0.0); C];
    for (b, from) in b.iter_mut().zip(from) {
        *b = E::load(from);
    }
    for (now, a) in now.iter_mut().zip(a) {
        let a = E::splat(**a);
        for (now, b) in now.iter_mut().zip(&b) {
            *now = now.add_product(a, *b);
        }
    }
}

impl<const C: usize> Strip<'_, C> {
    /// The sums `now` and the products of all inner indices of the strip. For these, `a` has the
    /// entries in some rows of `A`, and `live` has the numbers of [`Product::row`].
    ///
    /// The sums stay in registers alone, because this function has them as its own values, and
    /// because every loop over them has a constant number of steps and does not end early.
    #[inline(always)]
    fn add_products<E: Eight, const THREE: bool, const R: usize>(
        &self,
        mut now: [[Raised<E, THREE>; C]; R],
        (a, live): ([&[f64]; R], [&[f64]; R]),
    ) -> [[Raised<E, THREE>; C]; R] {
        let (stride, offset, k) = (self.stride, self.offset, self.inner.len());
        // Then no row needs a test of its own.
        assert!(offset <= stride && 8 * C <= stride - offset);
        let mut rows = self.rows;
        for (word, start) in (0..k).step_by(BITS).enumerate() {
            let len = (k - start).min(BITS);
            let (b, others) = rows.split_at(len * stride);
            rows = others;
            let (mut some, mut pairs) = ([&a[0][..0]; R], [&[[0.0; 2]; 0][..]; R]);
            for (r, a) in a.iter().enumerate() {
                some[r] = &a[start..][..len];
                pairs[r] = &some[r].as_chunks().0[..len / 2];
            }
            let mut bits = 0;
            for live in &live {
                bits |= live[word].to_bits();
            }
            let mut entries = [&0.0; R];
            if 8 * bits.count_ones() as usize >= 7 * len {
                // To add a few zeros takes less time than to look for the others.
                let mut two = b;
                for t in 0..len / 2 {
                    for i in 0..2 {
                        let (row, others) = two.split_at(stride);
                        two = others;
                        for (entry, pairs) in entries.iter_mut().zip(&pairs) {
                            *entry = &pairs[t][i];
                        }
                        add_row(&mut now, &entries, &row[offset..]);
                    }
                }
                // The last one of an odd number is left.
                bits = (len as u64 % 2) << (len - 1);
            }
            for t in (Places { bits, first: 0 }) {
                for (entry, some) in entries.iter_mut().zip(&some) {
                    *entry = &some[t];
                }
                add_row(&mut now, &entries, &b[t * stride..][..stride][offset..]);
            }
        }
        now
    }

    /// Adds the products for the first `R` rows. The call with the last inner indices writes the
    /// outputs, and those without a certificate become [`OPEN`]. It returns whether there are any.
    #[inline(always)]
    fn tile<E: Eight, const THREE: bool, const R: usize>(&mut self, rows: Rows<'_>) -> bool {
        let (product, group) = (self.product, self.group);
        let Operands { a, c, sign, k, .. } = product.operands;
        let Range { start, end } = self.inner;
        let zero = E::splat(0.0);
        let mut scales = [[Scale::new(zero, product.errors[0]); C]; R];
        let mut now = [[Raised::<E, THREE>::new(scales[0][0]); C]; R];
        let (mut of_a, mut live) = ([&a[..0]; R], [&a[..0]; R]);
        for r in 0..R {
            let row = rows.first + r;
            of_a[r] = &a[row * k..][start..end];
            live[r] = &product.row(row).1[start / BITS..end.div_ceil(BITS)];
            for g in 0..C {
                let entries = product.entries([row, group + g]);
                scales[r][g] = product.scale::<E, THREE>([row, group + g], entries);
                now[r][g] = if start > 0 {
                    Raised::load(&rows.sums.as_chunks().0[C * r + g])
                } else if c.is_some() {
                    Raised::new(scales[r][g]).add_product(entries, E::splat(-1.0))
                } else {
                    Raised::new(scales[r][g])
                };
            }
        }

        let now = self.add_products(now, (of_a, live));

        if end < k {
            for (r, now) in now.iter().enumerate() {
                for (g, now) in now.iter().enumerate() {
                    now.settle()
                        .store(&mut rows.sums.as_chunks_mut().0[C * r + g]);
                }
            }
            return false;
        }
        let mut open = false;
        for (r, now) in now.iter().enumerate() {
            let out = &mut rows.out[r * rows.width..][..rows.columns];
            for (g, now) in now.iter().enumerate() {
                let (values, differ) = agree(sign, now.ends(scales[r][g]));
                values.store_start(&mut out[8 * g..]);
                open |= differ;
            }
        }
        if !open {
            return false;
        }
        let mut sums = [[[[0.0; 8]; 3]; C]; R];
        for (now, sums) in now.iter().zip(&mut sums) {
            for (now, sum) in now.iter().zip(sums) {
                now.store(sum);
            }
        }
        E::apart(WithoutErrors::<THREE, R, C> {
            strip: self,
            rows,
            sums: &sums,
        })
    }
}

/// The outputs of a tile again, now that some of them are open. Sums without an error need no
/// other certificate.
struct WithoutErrors<'a, 'b, const THREE: bool, const R: usize, const C: usize> {
    strip: &'a mut Strip<'b, C>,
    rows: Rows<'a>,
    sums: &'a [[[[f64; 8]; 3]; C]; R],
}

impl<const THREE: bool, const R: usize, const C: usize> Job for WithoutErrors<'_, '_, THREE, R, C> {
    /// Whether there are outputs that have no certificate.
    type Out = bool;
    #[inline(always)]
    fn run<E: Eight>(self) -> bool {
        let Self { strip, rows, sums } = self;
        let (product, group) = (strip.product, strip.group);
        let Operands { a, sign, k, .. } = product.operands;
        // More entries can only have smaller digits. So a few of them often show that a sum has an
        // error, and then most of the sums that are open have one.
        let mut whole = strip.known == k;
        loop {
            let end = if whole { k } else { k.min(8) };
            if strip.known < end {
                for (g, digits) in strip.digits.iter_mut().enumerate() {
                    let more = product.column_digits(group + g, strip.known..end);
                    let both = digits.iter_mut().zip(more);
                    both.for_each(|(digit, more)| *digit = digit.max(more));
                }
                strip.known = end;
            }
            let mut open = false;
            for (r, sums) in sums.iter().enumerate() {
                let row = rows.first + r;
                let of_a = if whole || !rows.digits[r].is_nan() {
                    product.row_digit(row, &mut rows.digits[r])
                } else {
                    let first = first_live(product.row(row).1).map(|t| row * k + t);
                    first.map_or(0.0, |at| inverse_digit(&a[at..=at]))
                };
                let out = &mut rows.out[r * rows.width..][..rows.columns];
                for (g, sum) in sums.iter().enumerate() {
                    let entries: E = product.entries([row, group + g]);
                    let of_b = E::load(&strip.digits[g]);
                    let digits = E::splat(of_a).fma(of_b, inverse_digits_of(entries));
                    let scale = product.scale::<E, THREE>([row, group + g], entries);
                    let ends = Raised::<E, THREE>::load(sum).ends(scale.unless_exact(digits));
                    let (values, differ) = agree(sign, ends);
                    if whole {
                        values.store_start(&mut out[8 * g..]);
                    }
                    open |= differ;
                }
            }
            if whole || open {
                return open;
            }
            whole = true;
        }
    }
}

impl Block<'_> {
    fn rows(&self) -> usize {
        self.out.len() / self.width
    }

    /// Nobody knows the last digits of the rows yet.
    fn forget_digits(&mut self) {
        let len = self.rows().div_ceil(8);
        self.work[..len].fill([f64::NAN; 8]);
    }

    /// Computes the outputs in the `C` groups of columns from `group` on, `R` rows at a time, as
    /// [`Strip::tile`] does.
    #[inline(always)]
    fn strip<E: Eight, const THREE: bool, const R: usize, const C: usize>(
        &mut self,
        group: usize,
    ) -> bool {
        let Self { product, width, .. } = *self;
        let Operands { b, k, n, .. } = product.operands;
        let count = self.rows();
        let (digits, work) = self.work.split_at_mut(count.div_ceil(8));
        let (copy, sums) = work.split_at_mut(C * k.min(DEPTH));
        let digits = digits.as_flattened_mut();

        let at = self.first_group + group;
        let whole = 8 * (at + C) <= n;
        let mut open = false;
        for start in (0..k).step_by(DEPTH) {
            let inner = start..k.min(start + DEPTH);
            let mut strip = Strip::<C> {
                product,
                group: at,
                rows: &b[start * n..inner.end * n],
                stride: n,
                offset: 8 * at,
                inner,
                digits: [[0.0; 8]; C],
                known: 0,
            };
            // The entries stay where they are if they are read only once or lie side by side.
            if !whole || count > R && n > 8 * C {
                let copy = &mut copy[..C * strip.inner.len()];
                copy_rows::<E, C>(strip.rows, [n, 8 * at], copy);
                (strip.rows, strip.stride, strip.offset) = (copy.as_flattened(), 8 * C, 0);
            }
            let mut i = 0;
            while i < count {
                let rows = Rows {
                    first: self.first_row + i,
                    digits: &mut digits[i..],
                    sums: sums.get_mut(3 * C * i..).unwrap_or_default(),
                    out: &mut self.out[i * width + 8 * group..],
                    width,
                    columns: (width - 8 * group).min(8 * C),
                };
                // A tile with a single row takes hardly less time than one with two.
                let (some, taken) = match count - i {
                    3 | 5 if R == 4 => (strip.tile::<E, THREE, 3>(rows), 3),
                    left if left >= R => (strip.tile::<E, THREE, R>(rows), R),
                    2 if R == 4 => (strip.tile::<E, THREE, 2>(rows), 2),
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
        self.forget_digits();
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
        let like = self.product.operands.more > 0.0;
        if self.product.operands.c.is_none() && !like {
            return false;
        }
        let tiles = (self.rows() / R) * (self.width.div_ceil(8) / C);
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
        tile.forget_digits();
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
        if E::REGISTERS >= 32 {
            if self.cancels::<E, 4, WIDEST>() {
                self.leave() || self.strips::<E, true, 2, WIDEST>()
            } else {
                self.strips::<E, false, 4, WIDEST>()
            }
        } else if self.cancels::<E, 2, 1>() {
            self.leave() || self.strips::<E, true, 1, 1>()
        } else {
            self.strips::<E, false, 2, 1>()
        }
    }

    /// Leaves all outputs [`OPEN`] for the other algorithm of [`product_like`], if there is one.
    fn leave(&mut self) -> bool {
        let like = self.product.operands.more > 0.0;
        if like {
            self.out.fill(f64::from_bits(OPEN));
        }
        like
    }

    /// The second pass, for groups of columns with outputs that are [`OPEN`]. Returns whether any
    /// of these outputs are left.
    #[inline(always)]
    fn second_pass<E: Eight>(&mut self) -> bool {
        let Self { product, width, .. } = *self;
        let Operands {
            a, b, sign, k, n, ..
        } = product.operands;
        let (count, words) = (self.rows(), k.div_ceil(BITS));
        let (digits, work) = self.work.split_at_mut(count.div_ceil(8));
        let digits = digits.as_flattened_mut();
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
        for first in (0..width).step_by(8) {
            let group = self.first_group + first / 8;
            let columns = first..width.min(first + 8);
            let mut row = 0;
            for out in self.out.chunks(width) {
                if load_outputs::<E>(&out[columns.clone()]).1 {
                    break;
                }
                row += 1;
            }
            if row == count {
                continue;
            }

            let (strip, stride) = if columns.len() == 8 && (count == 1 || n == 8) {
                (&b[8 * group..], n)
            } else {
                // The rows share a copy of the entries of `B`.
                copy_rows::<E, 1>(b, [n, 8 * group], copy);
                (copy.as_flattened(), 8)
            };
            for (zeros, rows) in zeros.iter_mut().zip(strip.chunks(BITS * stride)) {
                zero_bits::<E>(rows, stride).store(zeros);
            }
            let mut of_b = None;
            for i in row..count {
                let out = &mut self.out[i * width..][columns.clone()];
                let (mut now, some) = load_outputs::<E>(out);
                if !some {
                    continue;
                }
                let row = self.first_row + i;
                let (c, live) = (product.entries::<E>([row, group]), product.row(row).1);
                let key = reached::<E>(live, zeros).abs() + c.abs();
                now = now.zero_where_below(key, f64::from_bits(1));
                if now.agree(now).1 {
                    let of_a = (&a[row * k..][..k], live);
                    let top = above_all(magnitudes::<E>(of_a, (strip, stride)), c);
                    let scale = Scale::new(top, product.errors[1]);
                    let sum = eight_sums(of_a, (strip, stride), c, scale);
                    // An output that is a number already is the same one.
                    now = now.and(agree(sign, sum.ends(scale)).0);
                    if now.agree(now).1 {
                        let of_a = E::splat(product.row_digit(row, &mut digits[i]));
                        let of_b = of_b.get_or_insert_with(|| product.column_digits(group, 0..k));
                        let digits = of_a.fma(E::load(of_b), inverse_digits_of(c));
                        now = now.and(agree(sign, sum.ends(scale.unless_exact(digits))).0);
                        open |= now.agree(now).1;
                    }
                }
                now.store_start(out);
            }
        }
        open
    }
}

/// At most eight outputs, with zeros after them, and whether one of them is [`OPEN`].
#[inline(always)]
fn load_outputs<E: Eight>(out: &[f64]) -> (E, bool) {
    let out = E::load_start(out);
    out.agree(out)
}

#[inline(always)]
fn first_eight(row: &[f64]) -> &[f64; 8] {
    static ZERO: [f64; 8] = [0.0; 8];
    match row.first_chunk() {
        Some(eight) => eight,
        None => &ZERO,
    }
}

/// The place of the first number that is not zero, from the numbers of [`Product::row`].
#[inline(always)]
fn first_live(live: &[f64]) -> Option<usize> {
    let word = live.iter().position(|bits| bits.to_bits() != 0)?;
    Places::of(live, word).next()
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
/// has the numbers of [`Product::row`], and `zeros` the [`zero_bits`] of eight columns of `B`.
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
pub(super) fn inverse_digits<const N: usize>(rows: impl Iterator<Item = [f64; N]>) -> [f64; N] {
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
pub(super) fn inverse_digit(column: &[f64]) -> f64 {
    let [inverse] = inverse_digits(column.iter().map(|&x| [x]));
    inverse
}

/// [`inverse_digits`] of a single row.
#[inline(always)]
fn inverse_digits_of<E: Eight>(row: E) -> E {
    let mut numbers = [0.0; 8];
    row.store(&mut numbers);
    E::load(&inverse_digits([numbers].into_iter()))
}

/// The magnitudes of all products for eight neighbouring outputs together, up to rounding errors.
/// The arguments are those of [`eight_sums`].
#[inline(always)]
fn magnitudes<E: Eight>((a, live): (&[f64], &[f64]), (strip, stride): (&[f64], usize)) -> E {
    let mut sum = E::splat(0.0);
    for word in 0..live.len() {
        for t in Places::of(live, word) {
            let b = E::load(first_eight(&strip[t * stride..]));
            sum = E::splat(a[t].abs()).fma(b.abs(), sum);
        }
    }
    sum
}

/// Eight neighbouring sums in three parts, less `c`. An entry of the row `a` of `A` meets the first
/// eight numbers in a row of `strip`, which has `stride` numbers from one row to the next. `live`
/// has the numbers of [`Product::row`].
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
        for t in Places::of(live, word) {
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
        // The other algorithm of `product_like` takes no longer than the second pass.
        self.first_pass::<E>() && (self.product.operands.more > 0.0 || E::apart(SecondPass(self)))
    }
}

/// The second pass over a block. Few of them need it.
struct SecondPass<'a>(Block<'a>);

impl Job for SecondPass<'_> {
    /// Whether there are outputs without a certificate.
    type Out = bool;
    #[inline(always)]
    fn run<E: Eight>(mut self) -> bool {
        self.0.second_pass::<E>()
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

impl Product<'_> {
    /// Computes all outputs, which take about `ns` nanoseconds. Those without a certificate
    /// become [`OPEN`], and it returns whether there are any. `work` is for a single thread.
    fn compute(&self, out: &mut [f64], ns: f64, work: &mut [[f64; 8]]) -> bool {
        let Operands { k, n, .. } = self.operands;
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
                work: aligned(work),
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
            let buffer = || vec![[0.0; 8]; work_len(rows, k, groups) + 1];
            for_rows(out, rows * n, ns, buffer, |work, i, out| {
                let some = block([i * rows, 0], n, out, work);
                open.fetch_or(some, Ordering::Relaxed);
            });
            return open.into_inner();
        }
        // Every task has some of the columns, and they are in one place until all are done.
        let some = groups.div_ceil(4 * threads).next_multiple_of(WIDEST);
        let mut parts = vec![0.0; m * n];
        let buffer = || vec![[0.0; 8]; work_len(m, k, some) + 1];
        for_rows(&mut parts, m * 8 * some, ns, buffer, |work, i, out| {
            let some = block([0, i * some], out.len() / m, out, work);
            open.fetch_or(some, Ordering::Relaxed);
        });
        let ns = LOOK_NS * parts.len() as f64;
        for_rows(
            out,
            n,
            ns,
            || (),
            |(), row, out| {
                for (out, part) in out.chunks_mut(8 * some).zip(parts.chunks(m * 8 * some)) {
                    out.copy_from_slice(&part[row * out.len()..][..out.len()]);
                }
            },
        );
        open.into_inner()
    }
}

/// How many outputs [`Operands::certify`] has written. The others are [`OPEN`] if there are some.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Known {
    Nothing,
    Some,
    All,
}

impl Operands<'_> {
    /// Computes all outputs for `m` rows, each of them correctly rounded if `more` is zero. If not,
    /// `more` is the part of `top` that the algorithm of [`product_like`] can be off.
    fn certify(self, m: usize, out: &mut [f64]) -> Result<Known, DenseResidualError> {
        let Self {
            a,
            b,
            c,
            more,
            k,
            n,
            ..
        } = self;
        if m.checked_mul(k) != Some(a.len())
            || k.checked_mul(n) != Some(b.len())
            || m.checked_mul(n) != Some(out.len())
        {
            return Err(DenseResidualError::Shape);
        }
        if k < 2 || out.is_empty() || !fused() {
            return Ok(Known::Nothing);
        }
        let ns_for = |share| first_pass_ns([m, k, n], share, c.is_some());
        let mut ns = ns_for(1.0);
        if threads(ns) > 1 {
            // Zeros save time. A sample of them takes much less than the threads can save.
            ns = ns_for(nonzero_share(a));
        }
        if narrow::fits([m, k, n]) {
            return narrow::certify(self, out, ns);
        }

        let (rows, groups) = ((m * row_len(k)).div_ceil(8), n.div_ceil(8));
        let len = rows + groups + work_len(m.min(ROWS), k, groups) + 1;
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
        let (rows, rest) = buffer.split_at_mut(rows);
        let (groups, work) = rest.split_at_mut(groups);
        let rows = &mut rows.as_flattened_mut()[..m * row_len(k)];
        let Some(product) = Product::new(self, rows, groups) else {
            return Ok(Known::Nothing);
        };
        if product.compute(out, ns, work) {
            if more > 0.0 {
                return Ok(Known::Some);
            }
            self.settle(out)?;
        }
        Ok(Known::All)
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

/// [`Costs`] on this CPU for sums of three parts, or of two.
fn costs(sizes: [usize; 3], three: bool) -> Costs {
    let all = if narrow::fits(sizes) {
        &NARROW_COSTS
    } else {
        &COSTS
    };
    all[usize::from(has_wide_registers())][usize::from(three)]
}

/// Nanoseconds that an inner index is expected to take in the first pass. `share` is the part of
/// the entries of `A` that are not zero.
fn index_ns(sizes: [usize; 3], share: f64, three: bool) -> f64 {
    let ([m, _, n], [each, of_a, of_b, ..]) = (sizes, costs(sizes, three));
    let lanes = if narrow::fits(sizes) {
        n as f64
    } else {
        // All rows of `A` in a tile have to be zero in the same place.
        let rows = match (has_wide_registers(), three) {
            (true, false) => 4,
            (false, true) => 1,
            _ => 2,
        };
        let zero = (0..rows).fold(1.0, |zero, _| zero * (1.0 - share));
        (1.0 - zero) * 8.0 * n.div_ceil(8) as f64
    };
    (each * lanes + of_a) * m as f64 + of_b * n as f64
}

/// Nanoseconds that the first pass is expected to take on one core, with sums of three parts if
/// there is an entry of `C` for each output. `share` is the part of the entries of `A` that are not
/// zero.
fn first_pass_ns(sizes: [usize; 3], share: f64, three: bool) -> f64 {
    let ([m, k, n], [_, _, _, output, _]) = (sizes, costs(sizes, three));
    CALL_NS + index_ns(sizes, share, three) * k as f64 + output * m as f64 * n as f64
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
    if narrow::fits(sizes) {
        return first;
    }
    // Outputs without any term cost time, together with their seven neighbours. The zeros of `C`
    // are often in the places that no product reaches. With few products, many outputs are also
    // too small for the first pass.
    let one = reached_share(sizes, products).max(share_of_c.unwrap_or(0.0));
    let four = one * one * one * one;
    let [.., empty] = costs(sizes, three);
    let again = empty + 2.0 * entries / m;
    first + again * (1.0 - four * four) * m * sizes[2].div_ceil(8) as f64
}

/// `A B` with each output correctly rounded, or `false` if the exact engine is the better choice.
///
/// It is that on a CPU without a fused multiply-add, and for operands with a row or a column whose
/// norm is not below `2^480`. Then nothing is written.
pub(crate) fn product(
    a: &[f64],
    b: &[f64],
    [m, k, n]: [usize; 3],
    out: &mut [f64],
) -> Result<bool, DenseResidualError> {
    let operands = Operands {
        a,
        b,
        c: None,
        sign: 1.0,
        more: 0.0,
        k,
        n,
    };
    Ok(operands.certify(m, out)? != Known::Nothing)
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
    let [m, k, n] = sizes;
    let known = if first_pass_ns(sizes, 1.0, false) < ns {
        // The magnitudes are at most a quarter of `top`.
        let operands = Operands {
            a,
            b,
            c: None,
            sign: 1.0,
            more: 0.25 * error,
            k,
            n,
        };
        operands.certify(m, out)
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
    [m, k, n]: [usize; 3],
    out: &mut [f64],
) -> Result<bool, DenseResidualError> {
    if c.len() != out.len() {
        return Err(DenseResidualError::Shape);
    }
    if !is_finite(c) {
        return Err(DenseResidualError::NonFinite);
    }
    let operands = Operands {
        a,
        b,
        c: (!c.iter().all(is_zero)).then_some(c),
        sign: -1.0,
        more: 0.0,
        k,
        n,
    };
    Ok(operands.certify(m, out)? != Known::Nothing)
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
            let Operands { b, k, n, .. } = product.operands;
            let mut out = vec![0.0; m * n];
            if narrow::fits([m, k, n]) {
                let column = |j: usize| b[j..].iter().step_by(n).copied();
                let columns: Vec<f64> = (0..n).flat_map(column).collect();
                let narrow = narrow::Narrow {
                    operands: product.operands,
                    columns: &columns,
                    first_row: 0,
                    out: &mut out,
                };
                assert_eq!(narrow.run::<E>(), Some(open(&out) > 0));
                return [out.clone(), out];
            }
            let mut block = Block {
                product,
                first_row: 0,
                first_group: 0,
                width: n,
                out: &mut out,
                work: &mut vec![[0.0; 8]; work_len(m, k, product.groups.len())],
            };
            assert_eq!(block.first_pass::<E>(), open(block.out) > 0);
            let first = block.out.to_vec();
            if product.operands.more == 0.0 {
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
    }

    impl Buffers {
        fn new([m, k, n]: [usize; 3]) -> Self {
            Self {
                rows: vec![0.0; m * row_len(k)],
                groups: vec![[0.0; 8]; n.div_ceil(8)],
            }
        }

        fn product<'a>(
            &'a mut self,
            (a, b, c): (&'a [f64], &'a [f64], Option<&'a [f64]>),
            [sign, more]: [f64; 2],
            [k, n]: [usize; 2],
        ) -> Option<Product<'a>> {
            let operands = Operands {
                a,
                b,
                c,
                sign,
                more,
                k,
                n,
            };
            Product::new(operands, &mut self.rows, &mut self.groups)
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
                    *x = if bits.next().is_multiple_of(3) {
                        *x
                    } else {
                        0.0
                    };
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

    /// Every power of two is above its norm and not far from it, and only zeros have the power
    /// zero. The bits of the live entries are those of the numbers that are not zero.
    #[test]
    fn powers_are_above_the_norms_of_rows_and_columns() {
        #[derive(Clone, Copy)]
        struct Look<'a>(&'a [f64], &'a [f64], usize, usize);
        impl Job for Look<'_> {
            type Out = (bool, Vec<u64>, bool, Vec<u64>);
            #[inline(always)]
            fn run<E: Eight>(self) -> Self::Out {
                let Self(a, b, k, n) = self;
                let mut rows = vec![0.0; a.len() / k * row_len(k)];
                let mut groups = vec![[0.0; 8]; n.div_ceil(8)];
                let of_a = RowsOfA {
                    a,
                    k,
                    rows: &mut rows,
                };
                let of_a = of_a.run::<E>();
                let of_b = ColumnsOfB {
                    b,
                    n,
                    first: 0,
                    groups: &mut groups,
                };
                let of_b = of_b.run::<E>();
                let powers = groups.as_flattened();
                (of_a, to_bits(&rows), of_b, to_bits(powers))
            }
        }
        let check = |power: f64, numbers: &[f64], what: &str| {
            if numbers.iter().all(|x| *x == 0.0) {
                assert_eq!(power.to_bits(), 0, "{what}");
                return;
            }
            // The norm of numbers near one. The others are far below or above.
            let scale = numbers.iter().fold(0.0, |most: f64, x| most.max(x.abs()));
            let square: f64 = numbers.iter().map(|x| (x / scale) * (x / scale)).sum();
            let norm = scale * Lanes::sqrt(square);
            assert_eq!(power.to_bits() & !POWER, 0, "{what}");
            assert!(power > norm, "{what}: {power:e} for {norm:e}");
            assert!(power <= 2.002 * norm + two(-398), "{what}");
        };
        let mut bits = Bits(4);
        for case in 0..400 {
            let mut pick = |from: &[usize]| from[(bits.next() % from.len() as u64) as usize];
            let m = pick(&[1, 2, 3, 4, 5, 9]);
            let k = pick(&[2, 3, 7, 8, 31, 32, 33, 64, 100]);
            let n = pick(&[1, 5, 8, 11, 16, 33]);
            let spread = [0, 3, 400, 1022][case % 4];
            let mut numbers = |len: usize| -> Vec<f64> {
                let mut number = || match bits.next() % 4 {
                    0 => -0.0,
                    _ => bits.number(spread) * two(-600 * (case as i32 / 4 % 2)),
                };
                (0..len).map(|_| number()).collect()
            };
            let (mut a, mut b) = (numbers(m * k), numbers(k * n));
            a[..k].iter_mut().for_each(|x| *x *= 0.0);
            b.iter_mut().step_by(n).for_each(|x| *x *= 0.0);
            let small = |x: &[f64]| x.iter().all(|x| x.abs() < two(470));
            for (isa, (fine_a, rows, fine_b, groups)) in on_every_isa(Look(&a, &b, k, n)) {
                let what = alloc::format!("{isa}, {m} by {k} by {n}, case {case}");
                assert!(fine_a || !small(&a), "{what}");
                assert!(fine_b || !small(&b), "{what}");
                if fine_a {
                    for (known, row) in rows.chunks(row_len(k)).zip(a.chunks(k)) {
                        check(f64::from_bits(known[0]), row, &what);
                        for (t, x) in row.iter().enumerate() {
                            let live = known[1 + t / BITS] >> (t % BITS) & 1 == 1;
                            assert_eq!(live, *x != 0.0, "{what}, entry {t}");
                        }
                    }
                }
                if fine_b {
                    for (j, power) in groups.into_iter().enumerate() {
                        let column: Vec<f64> = match j {
                            _ if j < n => b[j..].iter().step_by(n).copied().collect(),
                            _ => Vec::new(),
                        };
                        check(0.25 * f64::from_bits(power), &column, &what);
                    }
                }
            }
        }
        // One number that is too large or none, in any place.
        for at in 0..70 {
            for x in [two(480), -f64::MAX, f64::INFINITY, f64::NAN, -f64::NAN] {
                let mut numbers = vec![1.0; 70];
                numbers[at] = x;
                for (isa, (of_a, _, of_b, _)) in on_every_isa(Look(&numbers, &numbers, 35, 14)) {
                    assert!(!of_a && !of_b, "{isa}, {x} at {at}");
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
                    // The error is a multiple of every power of two that divides all products.
                    let digit = |x: f64| {
                        let (field, fraction) =
                            ((x.abs().to_bits() >> 52) as i32, x.to_bits() << 12 >> 12);
                        let mantissa = if field > 0 {
                            fraction | (1 << 52)
                        } else {
                            fraction
                        };
                        field.max(1) - 1075 + mantissa.trailing_zeros() as i32
                    };
                    let least = products()
                        .filter(|&(&a, &b)| a != 0.0 && b != 0.0)
                        .map(|(&a, &b)| digit(a) + digit(b))
                        .min();
                    let exact = least
                        .is_none_or(|exp| error * magnitudes < crate::siam::ldexp_f64(1.0, exp));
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
                let mut row = vec![0.0; row_len(a.len())];
                let rows = RowsOfA {
                    a,
                    k: a.len(),
                    rows: &mut row,
                };
                assert!(rows.run::<E>());
                let mut zeros = Vec::new();
                for rows in b.chunks(BITS * n) {
                    let mut eight = [0.0; 8];
                    zero_bits::<E>(rows, n).store(&mut eight);
                    zeros.push(eight);
                }
                let mut reached = [0.0; 8];
                super::reached::<E>(&row[1..], &zeros).store(&mut reached);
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
                block.forget_digits();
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
        let [.., empty] = costs(sizes, false);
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
            [300, 70, 3],
            [81, 2100, 4],
            // A few products for each output.
            [1000, 3, 3],
            [501, 45, 4],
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
