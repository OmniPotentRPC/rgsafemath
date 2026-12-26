// MIT License
// Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>

//! Products of matrices whose entries are exact sums, rounded once.
//!
//! The numbers in a row of `A` become integers `x` times one power of two, and so do the numbers
//! `y` in a column of `B`. The largest one of them ends [`SPREAD`] bits above the last bit of the
//! integers. So all `x` and `y` lie between `-H` and `H` with `H = 2^152`, and
//!
//! `sum x y = sum (x + H) (y + H) - H sum (x + H) - H sum (y + H) + k H^2`
//!
//! for `k` terms. The products on the right only have positive factors, with three limbs each.
//! The other sums belong to a row or a column.
//!
//! Smaller numbers can lose bits. An entry of the product counts if this error does not matter
//! for its last bit. [`exact::sum`] computes the other ones.

use super::Binary128;
use super::exact::{
    self, LIMB, LIMB_BITS, Products, fold, largest, log2, place, total, with_sums,
};
use super::scalar::{BIAS, RoundMode, SIGN};
use super::vector::{Halves, Rounded, normalize, round, split};
use super::words::{Isa, Job, Word, Words, load_first, place_of, store_first};
use crate::shared::for_rows_on;
use alloc::{vec, vec::Vec};

/// Terms whose products get into the registers before the sums go back to memory. The factors of
/// the columns in one vector stay in the first two caches.
const DEPTH: usize = if cfg!(test) { 16 } else { 128 };
/// Rows of `A` whose factors stay in the second cache.
const ROWS: usize = 32;
/// Columns of `B` whose factors exist at the same time. They take three times the space of the
/// numbers.
const COLUMNS: usize = if cfg!(test) { 24 } else { 512 };
/// Sums of more products do not fit in 320 bits.
pub(super) const MOST_TERMS: usize = 1 << 16;

/// The sum of the products `(x + H) (y + H)` has so many limbs.
const LIMBS: usize = 7;
/// Vectors that follow the factors of the columns: five limbs of `-H sum (y + H)`, the largest
/// exponent field, and whether all numbers have kept their bits.
const NOTES: usize = 7;

/// `out = A B` for `out` with rows of `width` numbers. `A` has as many rows, with `terms` numbers
/// each, and neither of the two is zero.
pub(super) struct Product<'a> {
    pub(super) a: &'a [Binary128],
    pub(super) b: &'a [Binary128],
    pub(super) terms: usize,
    pub(super) width: usize,
    pub(super) mode: RoundMode,
    pub(super) isa: Isa,
}

impl Product<'_> {
    /// At most `threads` threads share the work.
    pub(super) fn write(&self, out: &mut [Binary128], threads: usize) {
        let (k, n, isa) = (self.terms, self.width, self.isa);
        assert!(k <= MOST_TERMS && self.a.len() / k == out.len() / n && self.b.len() == k * n);
        let lanes = isa.lanes();
        let group = (6 * k + NOTES) * lanes;
        // Pairs of rows share the loads of the factors of the columns.
        let parts = if threads > 1 { 4 * threads } else { 1 };
        let rows = (out.len() / n).div_ceil(parts).next_multiple_of(2);
        let rows = rows.min(ROWS);
        let mut memory = Vec::new();
        for first in (0..n).step_by(COLUMNS) {
            let groups = (n - first).min(COLUMNS).div_ceil(lanes);
            let columns = aligned(&mut memory, groups * group);
            let b = self.b;
            for_rows_on(
                threads,
                columns,
                group,
                || (),
                |(), i, out| {
                    let first = first + i * lanes;
                    isa.run(Columns { b, n, first, out });
                },
            );
            let columns = &*columns;
            for_rows_on(threads, out, rows * n, Vec::new, |memory, i, out| {
                isa.run(Rows {
                    all: self,
                    a: &self.a[i * rows * k..][..out.len() / n * k],
                    columns,
                    first,
                    out,
                    memory,
                });
            });
        }
    }
}

/// So many words at an address that suits all vectors. Their values are old ones.
fn aligned(memory: &mut Vec<u64>, len: usize) -> &mut [u64] {
    if memory.len() < len + 7 {
        *memory = vec![0; len + 7];
    }
    let start = memory.as_ptr().align_offset(64);
    &mut memory[start..][..len]
}

#[inline(always)]
fn get<W: Words>(from: &[u64], at: usize) -> W {
    let from = &from[at * W::LANES..][..W::LANES];
    // Safety: the slice has the right length.
    unsafe { W::read(from.as_ptr()) }
}

#[inline(always)]
fn put<W: Words>(to: &mut [u64], at: usize, x: W) {
    let to = &mut to[at * W::LANES..][..W::LANES];
    // Safety: the slice has the right length.
    unsafe { x.write(to.as_mut_ptr()) }
}

/// The limbs of `x + H` and their sums, and the lanes in which `x` loses bits. `top` is the
/// largest field of the row or column, as [`split`] gives it.
#[inline(always)]
fn factors<W: Words>(number: Halves<W>, top: W) -> ([W; 6], W::Mask) {
    let limb = W::splat(LIMB);
    let (field, sig) = split(number.0, number.1 & W::splat(!SIGN));
    let (mut limbs, mut lossy) = place(sig, top - field);
    if W::bits(lossy) != 0 {
        lossy = W::both(lossy, W::splat(0).lt(sig.0 | sig.1));
    }
    limbs[2] = limbs[2] + W::splat(1 << 50);
    // The lowest limb can be `2^51`, which is still small enough.
    let negated = [
        limb + W::splat(1) - limbs[0],
        limb - limbs[1],
        limb - limbs[2],
    ];
    let minus = W::splat(SIGN - 1).lt(number.1);
    for i in 0..3 {
        limbs[i] = W::select(minus, negated[i], limbs[i]);
    }
    (with_sums(limbs), lossy)
}

/// Leaves 51 bits in each limb but the last one, and adds the others to the next one.
#[inline(always)]
fn carry<W: Words, const N: usize>(limbs: &mut [W; N]) {
    for i in 0..N - 1 {
        let more = limbs[i].signed_right(LIMB_BITS);
        limbs[i] = limbs[i] & W::splat(LIMB);
        limbs[i + 1] = limbs[i + 1] + more;
    }
}

/// `-H` times a sum, from limb 2 on.
#[inline(always)]
fn minus_h_times<W: Words>(sum: [W; 4]) -> [W; 5] {
    // `H` is `2^50` with the weight of limb 2.
    let mut limbs = [W::splat(0); 5];
    for i in 0..4 {
        limbs[i] = limbs[i] - (sum[i] & W::splat(1)).left(50);
        limbs[i + 1] = limbs[i + 1] - sum[i].right(1);
    }
    limbs
}

/// Computes the factors of the columns from `first` on, as many as there are lanes. Each row of
/// `b` has `n` numbers.
struct Columns<'a> {
    b: &'a [Binary128],
    n: usize,
    first: usize,
    out: &'a mut [u64],
}

impl Job for Columns<'_> {
    type Out = ();

    fn plain(self) {
        self.run::<Word>();
    }

    #[inline(always)]
    fn run<W: Words>(self) {
        let Self { b, n, first, out } = self;
        let end = n.min(first + W::LANES);
        let zero = W::splat(0);
        let mut top = zero;
        for row in b.chunks_exact(n) {
            let (_, high) = load_first::<W>(&row[first..end]);
            top = top.max(high & W::splat(!SIGN));
        }
        let top = top.right(48).before();

        let (out, notes) = out.split_at_mut(out.len() - NOTES * W::LANES);
        let mut sum = [zero; 4];
        let mut lossy = zero.lt(zero);
        let rows = b.chunks_exact(n).zip(out.chunks_exact_mut(6 * W::LANES));
        for (p, (row, out)) in rows.enumerate() {
            let (y, loses) = factors(load_first::<W>(&row[first..end]), top);
            for i in 0..6 {
                put(out, i, y[i]);
            }
            for i in 0..3 {
                sum[i] = sum[i] + y[i];
            }
            lossy = W::either(lossy, loses);
            if p % 1024 == 1023 {
                carry(&mut sum);
            }
        }
        carry(&mut sum);
        let limbs = minus_h_times(sum);
        for i in 0..5 {
            put(notes, i, limbs[i]);
        }
        put(notes, 5, top);
        put(notes, 6, W::select(lossy, zero, W::splat(1)));
    }
}

/// What the entries in a row of the product have in common.
#[derive(Clone, Copy)]
struct Row {
    /// The largest field of the row of `A`, as [`split`] gives it.
    top: u64,
    /// The sum of all `x + H`.
    sum: [Word; 4],
    lossy: bool,
}

impl Row {
    #[inline(always)]
    fn new<W: Words>(a: &[Binary128]) -> Self {
        let mut top = W::splat(0);
        for start in (0..a.len()).step_by(W::LANES) {
            let (_, high) = load_first::<W>(&a[start..]);
            top = top.max(high & W::splat(!SIGN));
        }
        Self {
            top: (largest(top) >> 48).saturating_sub(1),
            sum: [Word(0); 4],
            lossy: false,
        }
    }

    /// Computes the factors of the next numbers of the row. Each of the six kinds has an array.
    #[inline(always)]
    fn factors<W: Words>(&mut self, a: &[Binary128], x: &mut [u64]) {
        let stride = x.len() / 6;
        let zero = W::splat(0);
        let mut sum = [zero; 3];
        let mut lossy = zero.lt(zero);
        for start in (0..a.len()).step_by(W::LANES) {
            let (some, loses) = factors(load_first::<W>(&a[start..]), W::splat(self.top));
            for i in 0..6 {
                put(&mut x[i * stride + start..], 0, some[i].sorted());
            }
            for i in 0..3 {
                sum[i] = sum[i] + some[i];
            }
            lossy = W::either(lossy, loses);
        }
        for i in 0..3 {
            self.sum[i] = self.sum[i] + Word(total(sum[i]));
        }
        // The zeros after the last number have become `H`.
        let zeros = a.len().next_multiple_of(W::LANES) - a.len();
        self.sum[2] = self.sum[2] - Word((zeros as u64) << 50);
        carry(&mut self.sum);
        self.lossy |= W::bits(lossy) != 0;
    }

    /// `-H sum (x + H) + k H^2` for `k` terms, from limb 2 on.
    fn limbs(&self, k: usize) -> [Word; 5] {
        let mut limbs = minus_h_times(self.sum);
        // `H^2` is `2^49` with the weight of limb 5.
        limbs[3] = limbs[3] + Word((k as u64 % 4) << 49);
        limbs[4] = limbs[4] + Word(k as u64 / 4);
        limbs
    }
}

/// Adds products of the factors of `R` rows and of the columns in a vector to `sums`, or starts
/// them. The factors of a kind in a row are `stride` words apart from those of the next kind.
#[inline(always)]
fn add_products<W: Words, const R: usize>(
    x: &[u64],
    stride: usize,
    y: &[u64],
    sums: &mut [u64],
    start: bool,
) {
    let zero = W::splat(0);
    let mut products = [[(zero, zero); 6]; R];
    let depth = y.len() / (6 * W::LANES);
    assert!(depth <= stride && x.len() >= 6 * R * stride);
    for p in 0..depth {
        for i in 0..6 {
            // Safety: `y` has six vectors for each of the `depth` terms.
            let y = unsafe { W::read(y.as_ptr().add((6 * p + i) * W::LANES)) };
            for r in 0..R {
                // Safety: `x` has `6 R` arrays, and none of them has less than `depth` words.
                let x = W::splat(unsafe { *x.as_ptr().add((6 * r + i) * stride + p) });
                products[r][i] = W::add_product(products[r][i], x, y);
            }
        }
    }
    for r in 0..R {
        let more = fold(products[r]);
        let mut limbs = [zero; LIMBS];
        for i in 0..6 {
            limbs[i] = more[i];
        }
        if !start {
            for i in 0..LIMBS {
                limbs[i] = limbs[i] + get(sums, r * LIMBS + i);
            }
        }
        carry(&mut limbs);
        for i in 0..LIMBS {
            put(sums, r * LIMBS + i, limbs[i]);
        }
    }
}

/// Rounds an integer in signed limbs, whose unit belongs to `field`. An error matters only in the
/// lanes that are not `exact`, and there it is small if less than `most_zeros` bits above the
/// leading one are zero. Also tells in which lanes the integer is certainly zero.
#[inline(always)]
fn finish<W: Words>(
    mut limbs: [W; LIMBS],
    field: W,
    exact: W::Mask,
    most_zeros: W,
    limit: W,
) -> (Rounded<W>, W::Mask) {
    carry(&mut limbs);
    let [l0, l1, l2, l3, l4, l5, l6] = limbs;
    let mut words = [
        l0 | l1.left(51),
        l1.right(13) | l2.left(38),
        l2.right(26) | l3.left(25),
        l3.right(39) | l4.left(12) | l5.left(63),
        l5.right(1) | l6.left(50),
    ];
    // The magnitude of a negative integer is `!words + 1`.
    let minus = words[4].signed_right(63);
    let mut carry = W::splat(0).lt(minus);
    for word in &mut words {
        *word = (*word ^ minus).plus(carry);
        carry = W::both(carry, word.is_zero());
    }
    let (sig, zeros) = normalize(words);
    let (numbers, normal) = round(minus & W::splat(SIGN), field - zeros, sig, limit);
    // The error is below the last bit of `sig`, which also stands for all lower bits. So the
    // result is open if the 15 bits that it loses are at the limit, or next to it.
    let close = (sig.0 + W::splat(1) - limit) & W::splat(0x7fff);
    let sure = W::both(zeros.lt(most_zeros), W::splat(2).lt(close));
    let some = W::splat(0).lt(sig.1);
    let right = W::both(W::both(normal, some), W::either(exact, sure));
    ((numbers, right), W::both(exact, sig.1.is_zero()))
}

/// Computes some rows of the product, for the columns from `first` on that `columns` belongs to.
struct Rows<'a> {
    all: &'a Product<'a>,
    /// The same rows of `A`.
    a: &'a [Binary128],
    columns: &'a [u64],
    first: usize,
    out: &'a mut [Binary128],
    memory: &'a mut Vec<u64>,
}

impl Job for Rows<'_> {
    type Out = ();

    fn plain(self) {
        self.run::<Word>();
    }

    #[inline(always)]
    fn run<W: Words>(self) {
        let (k, n) = (self.all.terms, self.all.width);
        let count = self.a.len() / k;
        let mut rows = [Row::new::<Word>(&[]); ROWS];
        let rows = &mut rows[..count];
        for (row, a) in rows.iter_mut().zip(self.a.chunks_exact(k)) {
            *row = Row::new::<W>(a);
        }

        let group = (6 * k + NOTES) * W::LANES;
        let groups = self.columns.len() / group;
        let stride = DEPTH.min(k).next_multiple_of(W::LANES);
        let sums = LIMBS * W::LANES;
        let memory = aligned(self.memory, count * (6 * stride + groups * sums));
        let (x, all_sums) = memory.split_at_mut(count * 6 * stride);
        for start in (0..k).step_by(DEPTH) {
            let depth = DEPTH.min(k - start);
            for (i, row) in rows.iter_mut().enumerate() {
                let a = &self.a[i * k + start..][..depth];
                row.factors::<W>(a, &mut x[i * 6 * stride..][..6 * stride]);
            }
            for g in 0..groups {
                let y = &self.columns[g * group + 6 * start * W::LANES..][..6 * depth * W::LANES];
                let all_sums = &mut all_sums[g * count * sums..][..count * sums];
                let mut i = 0;
                while i < count {
                    let (x, sums) = (&x[i * 6 * stride..], &mut all_sums[i * sums..]);
                    if W::ROWS == 2 && i + 2 <= count {
                        add_products::<W, 2>(x, stride, y, sums, start == 0);
                        i += 2;
                    } else {
                        add_products::<W, 1>(x, stride, y, sums, start == 0);
                        i += 1;
                    }
                }
            }
        }

        let (never, infinite) = (W::splat(0).lt(W::splat(0)), W::splat(0x7ffe));
        let limit = W::splat(self.all.mode.limit());
        // The error is below `2^152 k`, and the integers have 320 bits. If the leading bit is
        // bit `319 - zeros`, the lowest bit of its 128 highest ones is bit `192 - zeros`.
        let most_zeros = W::splat(41 - log2(k) as u64);
        let mut offsets = [[Word(0); 5]; ROWS];
        for (offset, row) in offsets.iter_mut().zip(rows.iter()) {
            *offset = row.limbs(k);
        }
        for g in 0..groups {
            let notes = &self.columns[(g + 1) * group - NOTES * W::LANES..][..NOTES * W::LANES];
            let first = self.first + g * W::LANES;
            let end = n.min(first + W::LANES);
            let tops = get::<W>(notes, 5);
            let mut open = [Open::default(); ROWS];
            for (i, row) in rows.iter().enumerate() {
                let mut limbs = [W::splat(0); LIMBS];
                for l in 0..LIMBS {
                    limbs[l] = get(&all_sums[(g * count + i) * sums..], l);
                }
                for l in 0..5 {
                    let offset = get::<W>(notes, l) + W::splat(offsets[i][l].0);
                    limbs[l + 2] = limbs[l + 2] + offset;
                }
                let exact = if row.lossy {
                    never
                } else {
                    W::splat(0).lt(get(notes, 6))
                };
                let field = tops + W::splat((row.top + 20).wrapping_sub(BIAS as u64));
                let ((numbers, right), none) = finish(limbs, field, exact, most_zeros, limit);
                store_first(numbers, &mut self.out[i * n + first..i * n + end]);
                let finite = W::both(tops.lt(infinite), W::splat(row.top).lt(infinite));
                open[i] = Open {
                    wrong: !W::bits(W::both(right, finite)),
                    zero: W::bits(W::both(none, finite)),
                };
            }
            let used = (0..W::LANES)
                .filter(|&lane| first + place_of(lane, W::LANES) < end)
                .fold(0, |lanes, lane| lanes | 1 << lane);
            if open[..count].iter().any(|open| open.wrong & used != 0) {
                again(self.all, self.a, self.out, first, W::LANES, &open);
            }
        }
    }
}

/// The lanes of a vector of entries that are not right yet.
#[derive(Clone, Copy, Default)]
struct Open {
    wrong: u32,
    /// Those that are zero, but could be negative.
    zero: u32,
}

/// Computes entries again. `open` has the lanes of each row for the columns from `first` on.
#[cold]
#[inline(never)]
fn again(
    all: &Product,
    a: &[Binary128],
    out: &mut [Binary128],
    first: usize,
    lanes: usize,
    open: &[Open],
) {
    let mut column = Vec::new();
    for lane in 0..lanes {
        let j = first + place_of(lane, lanes);
        let is_set = |lanes: u32| lanes >> lane & 1 != 0;
        if j >= all.width || !open.iter().any(|open| is_set(open.wrong)) {
            continue;
        }
        column.clear();
        column.extend(all.b[j..].iter().step_by(all.width));
        let rows = a
            .chunks_exact(all.terms)
            .zip(out.chunks_exact_mut(all.width));
        for ((a, out), open) in rows.zip(open) {
            let terms = Products(a, &column);
            if is_set(open.zero) {
                out[j] = exact::zero(terms);
            } else if is_set(open.wrong) {
                out[j] = exact::sum(terms, all.isa, all.mode, 1);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::binary128::reference::{MODES, Numbers, cases};
    use crate::lanes::packed::testing::Bits;

    /// Compares the product for all instruction sets with exact sums of numbers one by one.
    fn check(a: &[Binary128], b: &[Binary128], terms: usize, width: usize, mode: RoundMode) {
        let columns: Vec<Vec<_>> = (0..width)
            .map(|j| b[j..].iter().step_by(width).copied().collect())
            .collect();
        let entry = |a, column: &Vec<_>| exact::sum(Products(a, column), Isa::Plain, mode, 1);
        let mut right = Vec::new();
        for a in a.chunks_exact(terms) {
            right.extend(columns.iter().map(|column| entry(a, column)));
        }
        for isa in Isa::all() {
            for threads in [1, 3] {
                let product = Product {
                    a,
                    b,
                    terms,
                    width,
                    mode,
                    isa,
                };
                let mut out = vec![Binary128::NAN; right.len()];
                product.write(&mut out, threads);
                for (i, (out, right)) in out.iter().zip(&right).enumerate() {
                    assert_eq!(
                        out, right,
                        "{isa:?} {mode:?} {threads} {terms} {width} at {i}"
                    );
                }
            }
        }
    }

    #[test]
    fn entries_are_exact_sums() {
        let bias = BIAS as u64;
        let mut numbers = Numbers(Bits(0x9e6c_63d0_876a_3f6b));
        for case in 0..cases(3000) {
            let mut size = |most| 1 + numbers.below(most) as usize;
            let (rows, width, terms) = (size(40), size(40), size(40));
            let kind = case % 9;
            let number = |i: usize, numbers: &mut Numbers| match kind {
                0 | 1 => numbers.with_field(bias - 10 + numbers.below(20)),
                2 => numbers.with_field(bias - 60 + numbers.below(120)),
                3 => numbers.finite(),
                // Subnormal numbers and zeros between others.
                4 if i % 5 > 0 => numbers.with_field(0),
                5 if numbers.below(3) > 0 => Binary128::from_bits(0, numbers.0.next() & SIGN),
                // Products next to the smallest normal and to the largest number.
                6 => numbers.with_field(bias / 2 - 20 + numbers.below(40)),
                7 => numbers.with_field(bias / 2 * 3 - 4 + numbers.below(8)),
                8 if numbers.below(400) == 0 => numbers.any(),
                _ => numbers.with_field(bias),
            };
            let mut a: Vec<_> = (0..rows * terms).map(|i| number(i, &mut numbers)).collect();
            let mut b: Vec<_> = (0..terms * width)
                .map(|i| number(i, &mut numbers))
                .collect();
            if kind == 1 {
                // The second half of each sum takes the first one away, but for one term.
                for p in terms.div_ceil(2)..terms {
                    let other = terms - 1 - p;
                    for i in 0..rows {
                        a[i * terms + p] = a[i * terms + other].neg();
                    }
                    for j in 0..width {
                        b[p * width + j] = b[other * width + j];
                    }
                }
                a[numbers.below(terms as u64) as usize] = Binary128::from_bits(1, 0);
            }
            check(&a, &b, terms, width, MODES[case % 2]);
        }
    }

    #[test]
    fn small_terms_decide_next_to_a_tie() {
        // `1 + 2^-113` is a tie.
        let power = |field: i32| Binary128::from_bits(0, ((BIAS + field) as u64) << 48);
        for small in 20..400 {
            let mut a = Vec::new();
            for sign in [0, 1, 0, 1] {
                let mut last = power(-small);
                last.hi |= sign << 63;
                a.extend([Binary128::ONE, power(-113), last]);
            }
            let b = vec![Binary128::ONE; 3 * 9];
            for mode in MODES {
                check(&a, &b, 3, 9, mode);
            }
        }
    }

    #[test]
    fn the_largest_sums_fit() {
        let terms = if cfg!(debug_assertions) {
            1 << 11
        } else {
            MOST_TERMS
        };
        let most = Binary128::from_bits(u64::MAX, 0x3fff_ffff_ffff_ffff);
        for sign in [0, SIGN] {
            let mut a = vec![most; terms];
            let b = vec![most; terms * 9];
            for number in &mut a {
                number.hi ^= sign;
            }
            check(&a, &b, terms, 9, RoundMode::NearestEven);
            // Only the last number has another field.
            a[terms - 1] = Binary128::from_bits(3, 1 << 48);
            check(&a, &b, terms, 9, RoundMode::TowardZero);
        }
    }
}
