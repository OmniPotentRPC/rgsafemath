// MIT License
// Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>

//! Correctly rounded dense residuals for finite binary64 inputs.
//!
//! Every output is an exact sum of products that is rounded once. One pass over the operands
//! (`scan`) finds a unit and a width for their products, and the number of nonzero products:
//!
//! - Up to 126 bits, the entries become integers and an output is one 128-bit sum. An integer
//!   that is too long for 64 bits ends in zeros, and they go to the other factor.
//! - Wider products are added on a fixed grid of 64-bit words. An output with many products has
//!   eight sums for each word, one for every eighth bit at which a product can start. An output
//!   with few products has one sum for each word, and a product is cut at the word boundaries.
//!   In both cases the carries wait until all products of the output are in.
//!
//! The dense engine computes one dot product for every output. The packed engine adds the
//! products of each nonzero entry of `A` with the nonzero entries of a row of `B`.
//!
//! Most outputs of a product need none of this. With the automatic backend, `certified` first
//! computes them with about twice the working precision and a bound for the error. If that
//! decides how the exact sum rounds, the output is done.
//!
//! Matrices of integers and others with few digits need no certificate if binary64 holds all of
//! their sums. Then `plain` computes the product with one fused operation for each of its terms.
//!
//! Some shapes need less. With a single inner index, every output is one fused multiply-add.
//! For few outputs, the pass looks at each operand as a whole and not at every inner index. For
//! few outputs, or if one operand is much larger than the other one, inner indices that meet
//! only zeros are taken out first if they are at least half of all.

use crate::cert::round_u128;
use crate::eft::fma_f64;
use crate::environment::in_default;
use crate::lanes::packed::{Eight, Job, dispatch, fused};
use crate::scan::{self, Bounds, Fields, Group};
use crate::shared::{for_rows, threads};
use alloc::{boxed::Box, vec, vec::Vec};
use core::hint::select_unpredictable;

mod certified;
mod plain;
mod small;
pub(crate) use certified::expected_ns as certified_ns;
pub(crate) use certified::{
    largest, product as certified_product, product_like, wants_live_operands,
};
pub(crate) use plain::expected_ns as plain_ns;
pub(crate) use small::product as small_product;

pub(crate) const FULL_LIMBS: usize = 67;
pub(crate) const FULL_BASE: i32 = -2148;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum DenseResidualError {
    Shape,
    NonFinite,
}

impl core::fmt::Display for DenseResidualError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::Shape => f.write_str("incompatible dense residual buffers or dimensions"),
            Self::NonFinite => f.write_str("exact dense residual requires finite inputs"),
        }
    }
}

impl core::error::Error for DenseResidualError {}

// ============================================================================
// Signed numbers of several words
// ============================================================================

/// Adds `term * 2^shift` to a signed number, modulo its width.
///
/// The words above the term change only while a carry or a borrow travels through them.
#[inline(always)]
fn add_term(acc: &mut [u64], term: i128, shift: usize) {
    let start = shift / 64;
    let r = shift % 64;
    let lo = term as u64;
    let hi = (term >> 64) as u64;
    let sign = if term < 0 { u64::MAX } else { 0 };
    let words = if r == 0 { 2 } else { 3 };
    let mut carry = false;
    for (j, dst) in acc.iter_mut().skip(start).enumerate() {
        let word = if r == 0 {
            match j {
                0 => lo,
                1 => hi,
                _ => sign,
            }
        } else {
            match j {
                0 => lo << r,
                1 => (hi << r) | (lo >> (64 - r)),
                2 => (sign << r) | (hi >> (64 - r)),
                _ => sign,
            }
        };
        if j >= words && carry == (sign != 0) {
            break;
        }
        let (s, c1) = dst.overflowing_add(word);
        let (s, c2) = s.overflowing_add(u64::from(carry));
        *dst = s;
        carry = c1 || c2;
    }
}

/// The word that continues a signed number above its last one.
#[inline(always)]
fn sign_word(last: u64) -> u64 {
    (last as i64 >> 63) as u64
}

/// The words of a signed number, taken in from the lowest one on.
///
/// A word that differs from the next one is the highest that matters if all words from the next
/// one on are the same, because then they are only the sign. Two zeros stand below the words.
#[derive(Default)]
struct Words {
    count: i32,
    last: u64,
    before: u64,
    /// Every bit below `before`.
    below: u64,
    /// The words `last`, `before` and `below` when a word last differed from the next one.
    high: u64,
    low: u64,
    rest: u64,
    /// `count` at that time.
    end: i32,
}

impl Words {
    #[inline(always)]
    fn push(&mut self, word: u64) {
        let differs = word != self.last;
        self.high = if differs { self.last } else { self.high };
        self.low = if differs { self.before } else { self.low };
        self.rest = if differs { self.below } else { self.rest };
        self.end = if differs { self.count } else { self.end };
        self.below |= self.before;
        self.before = self.last;
        self.last = word;
        self.count += 1;
    }

    /// The number times `2^base`, rounded once.
    #[inline(always)]
    fn round(mut self, base: i32) -> f64 {
        let sign = sign_word(self.last);
        self.push(sign);
        let exp = base + 64 * (self.end - 2);
        // `-x` is `!x + 1`, and the carry gets here only through zeros.
        let flipped = u128::from(self.high ^ sign) << 64 | u128::from(self.low ^ sign);
        let carry = u128::from(sign & 1 & u64::from(self.rest == 0));
        let (magnitude, overflow) = flipped.overflowing_add(carry);
        if overflow {
            return round_u128(1, exp + 128, true);
        }
        round_u128(magnitude | u128::from(self.rest != 0), exp, sign != 0)
    }
}

/// The signed number with these `words` from the lowest one on, times `2^base`, rounded once.
///
/// No branch depends on the number, except in the case of a power of two that is negated.
#[inline(always)]
pub(crate) fn round_words(words: impl Iterator<Item = u64>, base: i32) -> f64 {
    let mut all = Words::default();
    for word in words {
        all.push(word);
    }
    all.round(base)
}

/// Adds `term * 2^shift` to a signed number of `N` words, modulo its width.
#[inline]
pub(crate) fn add_shifted<const N: usize>(acc: &mut [u64; N], term: i128, shift: usize) {
    add_term(acc, term, shift);
}

/// The signed number `acc * 2^base`, rounded once.
#[inline]
pub(crate) fn round_signed<const N: usize>(acc: [u64; N], base: i32) -> f64 {
    round_words(acc.into_iter(), base)
}

/// The words of a number that is given as one sum for each of them. Clears the sums.
#[inline(always)]
fn carried(sums: &mut [i128]) -> impl Iterator<Item = u64> {
    let mut carry = 0_i128;
    sums.iter_mut().map(move |sum| {
        carry += core::mem::take(sum);
        let word = carry as u64;
        carry >>= 64;
        word
    })
}

/// `sums * 2^base + c` with one sum for each word, rounded once. Clears the sums.
#[inline(always)]
fn finish(sums: &mut [i128], base: i32, c: f64) -> f64 {
    let Decoded { mant, field } = decode(c);
    // A zero can go anywhere.
    let at = if mant == 0 { 0 } else { field - 1075 - base };
    // A `c` within the words leaves twelve bits of the highest one free.
    if at as u32 >= 64 * (sums.len() as u32 - 1) {
        return finish_outside(sums, base, c);
    }
    let (word, shifted) = (at as usize / 64, i128::from(mant) << (at % 64));
    sums[word] += i128::from(shifted as u64);
    sums[word + 1] += shifted >> 64;
    round_words(carried(sums), base)
}

/// `sum * 2^base + c`, rounded once, for a sum below `2^bits` where `bits` is at most 126.
#[inline(always)]
fn finish_i128(sum: i128, (base, bits): (i32, i32), c: f64) -> f64 {
    if !is_nonzero(c) {
        return round_u128(sum.unsigned_abs(), base, sum < 0);
    }
    if sum == 0 {
        return c;
    }
    let Decoded { mant, field } = decode(c);
    let at = field - 1075 - base;
    let below = (-at).max(0);
    if bits + below > 126 || at > 72 {
        return finish_outside(&mut [i128::from(sum as u64), sum >> 64], base, c);
    }
    let sum = (sum << below) + (i128::from(mant) << at.max(0));
    round_u128(sum.unsigned_abs(), base - below, sum < 0)
}

/// [`finish`] for a `c` that starts below the words or ends above them. The highest bit of the
/// words is only a sign.
#[inline(never)]
fn finish_outside(sums: &mut [i128], base: i32, c: f64) -> f64 {
    let len = sums.len();
    // There are two more words on each side.
    let mut all = [0; STARTS + TOP + 4];
    let all = &mut all[..len + 4];
    let words = &mut all[2..len + 2];
    words
        .iter_mut()
        .zip(carried(sums))
        .for_each(|(word, x)| *word = x);
    let Decoded { mut mant, field } = decode(c);
    let mut at = field - 1075 - base;
    // From here up the words are less than a quarter of the last place of `c`.
    if at > 64 * len as i32 || words.iter().all(|&word| word == 0) {
        return c;
    }
    // The words are at least 1, and this `c` is less than half of the last place of that. Only
    // its sign matters.
    if at <= -107 {
        (mant, at) = (mant.signum(), -64);
    }
    let sign = sign_word(words[len - 1]);
    all[len + 2..].fill(sign);
    add_term(all, i128::from(mant), (at + 128) as usize);
    round_words(all.iter().copied(), base - 128)
}

/// `c` itself, or zero without it. A zero loses its sign.
fn copy_c(c: Option<&[f64]>, out: &mut [f64]) {
    for_outputs(out, c, |_, c| c + 0.0);
}

// ============================================================================
// Statistics of the operands
// ============================================================================

const SIGN: u64 = 1 << 63;
const FRACTION: u64 = (1 << 52) - 1;

/// The exponent field of a number.
#[inline(always)]
fn field(x: f64) -> i32 {
    (x.to_bits() >> 52) as i32 & 0x7ff
}

/// This does not depend on how the CPU compares subnormal numbers.
#[inline(always)]
fn is_nonzero(x: f64) -> bool {
    x.to_bits() << 1 != 0
}

/// Expected nanoseconds for the statistics of an entry.
const SCAN_NS: f64 = 0.25;

/// Statistics of the columns of `A`, four of them in each group.
fn columns_of_a(a: &[f64], k: usize, groups: &mut [Group]) {
    let ns = SCAN_NS * a.len() as f64;
    if threads(ns) == 1 {
        return scan::columns(a, k, groups);
    }
    // Each block of rows has statistics of its own, for at most 32 blocks.
    let rows = 4096_usize.div_ceil(k).max((a.len() / k).div_ceil(32));
    let mut blocks = vec![Group::EMPTY; a.len().div_ceil(rows * k) * groups.len()];
    let block = |(): &mut (), i: usize, groups: &mut [Group]| {
        let rest = &a[i * rows * k..];
        scan::columns(&rest[..rest.len().min(rows * k)], k, groups);
    };
    for_rows(&mut blocks, groups.len(), ns, || (), block);
    for block in blocks.chunks_exact(groups.len()) {
        let sets = groups.iter_mut().zip(block);
        sets.for_each(|(all, part)| all.add(part));
    }
}

/// Statistics of the rows of `B`, four of them in each group.
fn rows_of_b(b: &[f64], n: usize, groups: &mut [Group]) {
    let each = 1024_usize.div_ceil(n);
    let block = |(): &mut (), i: usize, groups: &mut [Group]| {
        let rest = &b[4 * n * each * i..];
        scan::rows(&rest[..rest.len().min(4 * n * groups.len())], n, groups);
    };
    for_rows(groups, each, SCAN_NS * b.len() as f64, || (), block);
}

/// What one pass over the operands of a product finds.
pub(crate) struct Statistics {
    /// There are at most [`FEW`] outputs, and one set for each operand as a whole.
    few: bool,
    one: [Group; 2],
    /// Takes the place of `one` if there are more outputs. The columns of `A` come first, and
    /// then the rows of `B`.
    many: Vec<Group>,
    bounds: Bounds,
    /// Inner indices whose products can add up to an output.
    pairs: u64,
}

impl Statistics {
    /// For `k` inner indices, `n` columns of `B` and at least one output. Fails if an entry is
    /// not finite.
    #[inline]
    pub(crate) fn new(
        (a, b): (&[f64], &[f64]),
        (k, n): (usize, usize),
    ) -> Result<Self, DenseResidualError> {
        Self::with((a, b), (k, n), a.len() / k * n <= FEW)
    }

    /// The same with one set for each operand as a whole if there are `few` outputs, or with a set
    /// for every inner index.
    #[inline]
    pub(crate) fn with(
        (a, b): (&[f64], &[f64]),
        (k, n): (usize, usize),
        few: bool,
    ) -> Result<Self, DenseResidualError> {
        let (mut one, mut many) = ([Group::EMPTY; 2], Vec::new());
        let bounds = if few {
            one = [scan::whole(a), scan::whole(b)];
            scan::bounds(&one[..1], &one[1..])
        } else {
            let sets = k.div_ceil(4);
            many.resize(2 * sets, Group::EMPTY);
            let (columns_a, rows_b) = many.split_at_mut(sets);
            columns_of_a(a, k, columns_a);
            rows_of_b(b, n, rows_b);
            scan::bounds(columns_a, rows_b)
        };
        if !bounds.finite {
            return Err(DenseResidualError::NonFinite);
        }
        let pairs = if few && bounds.pairs != 0 {
            k as u64
        } else {
            bounds.pairs
        };
        Ok(Self {
            few,
            one,
            many,
            bounds,
            pairs,
        })
    }

    /// The columns of `A` and the rows of `B`.
    pub(crate) fn groups(&self) -> (&[Group], &[Group]) {
        let groups = if self.few {
            &self.one[..]
        } else {
            &self.many[..]
        };
        groups.split_at(groups.len() / 2)
    }

    /// Whether every product is zero.
    pub(crate) fn is_zero(&self) -> bool {
        self.pairs == 0
    }

    /// Exponent of the unit and width in bits of a lattice for all products and for their sums.
    /// There must be a nonzero product.
    pub(crate) fn lattice(&self) -> (i32, i32) {
        let base = self.bounds.bottom - 2046;
        let log2_ceil = (u64::BITS - (self.pairs - 1).leading_zeros()) as i32;
        (base, self.bounds.top - 2044 + log2_ceil - base)
    }

    /// Nonzero products and nonzero entries of `A`, for more than [`FEW`] outputs.
    pub(crate) fn numbers(&self) -> [usize; 2] {
        [self.bounds.products, self.bounds.entries]
            .map(|count| usize::try_from(count).unwrap_or(usize::MAX))
    }

    /// The time that both engines need for more than [`FEW`] outputs.
    fn expected(&self, sizes: [usize; 3]) -> Expected {
        let [products, entries] = self.numbers().map(|count| count as f64);
        Expected::new(sizes, products, entries, self.lattice().1 <= 126)
    }

    /// Whether sums with a certificate are expected to take less time for `C - A B` than both
    /// engines, if there are more than [`FEW`] outputs. `share_of_c` is the part of the entries of
    /// `C` that are not zero.
    fn prefers_certificates(&self, sizes: [usize; 3], share_of_c: f64) -> bool {
        let numbers = self.numbers().map(|count| count as f64);
        // The time of an engine includes that of the statistics, which has passed already.
        let certified = scan_ns(sizes) + certified_ns(sizes, numbers, Some(share_of_c));
        certified < self.expected(sizes).least_with_c()
    }

    /// Whether binary64 holds all sums of products and of an entry of `c`, and [`plain::product`]
    /// is expected to take less time than both engines. There must be a nonzero product, and `c`
    /// must be finite.
    pub(crate) fn suits_plain_sums(&self, sizes: [usize; 3], c: Option<&[f64]>) -> bool {
        if plain::expected_ns(sizes) > self.expected(sizes).least() {
            return false;
        }
        let (mut base, bits) = self.lattice();
        let mut top = base + bits;
        let of_c = c.and_then(|c| scan::fields(&[scan::whole(c)]).next().flatten());
        if let Some(of_c) = of_c {
            base = base.min(of_c.bottom - 1023);
            top = top.max(of_c.top - 1022) + 1;
        }
        top - base <= 53 && base >= -1074 && top < 1024
    }
}

/// `A B` with plain sums, see [`Statistics::suits_plain_sums`].
pub(crate) fn plain_product((a, b): (&[f64], &[f64]), sizes: [usize; 3], out: &mut [f64]) {
    plain::product((a, b, None), 1.0, sizes, out);
}

/// What at most 512 entries of each operand tell about a product.
#[derive(Clone, Copy)]
pub(crate) struct Sample {
    /// Estimates of [`Statistics::numbers`].
    pub(crate) numbers: [f64; 2],
    /// The entries have so few digits that binary64 holds their products.
    short: bool,
}

impl Sample {
    /// No operand is empty.
    pub(crate) fn new((a, b): (&[f64], &[f64]), [_, _, n]: [usize; 3]) -> Self {
        let ((share_a, zeros_a), (share_b, zeros_b)) = (sampled(a), sampled(b));
        let entries = share_a * a.len() as f64;
        Self {
            numbers: [entries * share_b * n as f64, entries],
            short: (53 - zeros_a) + (53 - zeros_b) <= 53,
        }
    }

    /// Whether there is no zero among the entries. Certificates are then a faster way than any
    /// engine, unless there are so many inner indices that residues pay.
    pub(crate) fn is_dense(&self, [m, k, n]: [usize; 3]) -> bool {
        k <= 256 && self.numbers[0] == (m * k * n) as f64 && fused()
    }

    /// Whether it pays to look at all entries, because binary64 may hold every sum. `share_of_c`
    /// is that of [`certified_ns`].
    pub(crate) fn may_suit_plain_sums(&self, sizes: [usize; 3], share_of_c: Option<f64>) -> bool {
        self.short
            && fused()
            && scan_ns(sizes) + plain::expected_ns(sizes)
                < certified_ns(sizes, self.numbers, share_of_c)
    }
}

/// The part of the entries that are not zero.
fn nonzero_share(entries: &[f64]) -> f64 {
    sampled(entries).0
}

/// The part of the entries that are not zero, and how many bits are zero at the end of all of them.
/// Only 512 entries count.
fn sampled(entries: &[f64]) -> (f64, u32) {
    const EACH: usize = 8;
    const PLACES: usize = 64;

    #[inline(always)]
    fn add(entries: &[f64], count: &mut u64, bits: &mut u64) {
        for x in entries {
            *count += u64::from(is_nonzero(*x));
            *bits |= x.to_bits();
        }
    }

    struct Sampled<'a>(&'a [f64]);
    impl Job for Sampled<'_> {
        type Out = (f64, u32);
        #[inline(always)]
        fn run<E: Eight>(self) -> Self::Out {
            let len = self.0.len();
            let (mut count, mut bits) = (0, 1 << 52);
            if len <= PLACES * EACH {
                add(self.0, &mut count, &mut bits);
            } else {
                for i in 0..PLACES as u64 {
                    // The multiples of the golden ratio spread over all entries, and not in step
                    // with the rows.
                    let part = i.wrapping_mul(0x9e37_79b9_7f4a_7c15);
                    let at = (u128::from(part) * (len - EACH) as u128) >> 64;
                    add(&self.0[at as usize..][..EACH], &mut count, &mut bits);
                }
            }
            let share = count as f64 / len.min(PLACES * EACH) as f64;
            (share, bits.trailing_zeros())
        }
    }
    dispatch(Sampled(entries))
}

/// Nanoseconds that the statistics are expected to take on one core.
pub(crate) fn scan_ns([m, k, n]: [usize; 3]) -> f64 {
    SCAN_NS * k as f64 * (m + n) as f64
}

/// Exponents of the units for a column of `A` and for the row of `B` that it meets. Every entry
/// is an integer in its unit. The units add up to `base`, the unit of a lattice of at most 126
/// bits.
///
/// An integer that is not below `2^63` takes a column or a row that spans more than 63 bits, and
/// all integers of its partner are then short enough for the shifts from [`aligned`].
fn units(a: Option<Fields>, b: Option<Fields>, base: i32) -> (i32, i32) {
    let (Some(a), Some(b)) = (a, b) else {
        return (0, 0);
    };
    let (top, low_a, low_b) = (a.top - 1022, a.bottom - 1023, b.bottom - 1023);
    let unit = (top - 63).max(base - low_b).min(low_a);
    (unit, base - unit)
}

/// In place of the exponent field of a zero: too far away to be a minimum, and with a negative
/// sign too far away to be a maximum.
const FAR: i32 = 1 << 20;

/// Exponent fields of the smallest and of the largest nonzero entry, as in [`Decoded`]. The
/// first one can be too small by one.
fn reach(set: Option<Fields>) -> [i32; 2] {
    set.map_or([FAR, -FAR], |set| [set.least.max(1), set.top.max(1)])
}

/// Both operands of a product and its number of inner indices.
type Operands = (Vec<f64>, Vec<f64>, usize);

/// The operands without the inner indices that meet only zeros in the smaller one. Nothing if
/// these are less than half of all. Fails if an entry is not finite.
pub(crate) fn live_operands(
    a: &[f64],
    b: &[f64],
    [m, k, n]: [usize; 3],
) -> Result<Option<Operands>, DenseResidualError> {
    let Some(live) = live_indices(a, b, k, n, m * n <= FEW) else {
        return Ok(None);
    };
    if !(is_finite(a) && is_finite(b)) {
        return Err(DenseResidualError::NonFinite);
    }
    let mut live_a = Vec::with_capacity(m * live.len());
    for row in a.chunks_exact(k) {
        live_a.extend(live.iter().map(|&t| row[t]));
    }
    let mut live_b = Vec::with_capacity(live.len() * n);
    for &t in &live {
        live_b.extend_from_slice(&b[t * n..][..n]);
    }
    Ok(Some((live_a, live_b, live.len())))
}

/// Whether all entries are finite.
fn is_finite(entries: &[f64]) -> bool {
    struct Finite<'a>(&'a [f64]);
    impl Job for Finite<'_> {
        type Out = bool;
        #[inline(always)]
        fn run<E: Eight>(self) -> bool {
            // Without an early return, this takes a fraction of the time.
            let (vectors, rest) = self.0.as_chunks();
            let mut within = E::splat_bits(u64::MAX);
            for vector in vectors {
                within = within.and(E::load(vector).abs_within(f64::MAX));
            }
            within.all_negative() && rest.iter().all(|x| x.is_finite())
        }
    }
    dispatch(Finite(entries))
}

/// Inner indices with a nonzero entry in the smaller operand, if they are at most half of all.
///
/// Only a much larger operand or few outputs make it worth the time to look for them.
fn live_indices(a: &[f64], b: &[f64], k: usize, n: usize, few: bool) -> Option<Vec<usize>> {
    const SAMPLE: usize = 16;
    let in_a = a.len() < b.len();
    let (small, large) = if in_a { (a, b) } else { (b, a) };
    if k < 2 * SAMPLE || !few && large.len() < 4 * small.len() {
        return None;
    }
    let live = |i: &usize| {
        let t = i * k / SAMPLE;
        if in_a {
            a[t..].iter().step_by(k).any(|&x| is_nonzero(x))
        } else {
            b[t * n..][..n].iter().any(|&y| is_nonzero(y))
        }
    };
    if 2 * (0..SAMPLE).filter(live).count() > SAMPLE {
        return None;
    }
    // No branch depends on an entry. The shift takes the sign away.
    let mut all = vec![0; k];
    if in_a {
        for row in a.chunks_exact(k) {
            let entries = all.iter_mut().zip(row);
            entries.for_each(|(all, x)| *all |= x.to_bits() << 1);
        }
    } else {
        for (all, row) in all.iter_mut().zip(b.chunks_exact(n)) {
            *all = row.iter().fold(0, |all, y| all | y.to_bits() << 1);
        }
    }
    let count = all.iter().filter(|&&bits| bits != 0).count();
    (2 * count <= k).then(|| {
        // Each index overwrites the last one if that has only zeros.
        let (mut live, mut next) = (vec![0; count + 1], 0);
        for (t, bits) in all.iter().enumerate() {
            live[next] = t;
            next += usize::from(*bits != 0);
        }
        live.truncate(count);
        live
    })
}

// ============================================================================
// Entries and sums
// ============================================================================

// Zeros, signs and exponents come in any order, and a branch on them would often be mispredicted.
// The conversions select with masks or with `select_unpredictable`.

/// The integer `value * 2^shift`. There is a shift only if it is not below `2^63`.
#[derive(Clone, Copy, Default)]
struct Aligned {
    value: i64,
    shift: u32,
}

/// The mantissa of `x` with its leading bit.
#[inline(always)]
fn mantissa(x: f64) -> u64 {
    (x.to_bits() & FRACTION) | select_unpredictable(field(x) != 0, 1 << 52, 0)
}

/// `magnitude` with the sign of `x`.
#[inline(always)]
fn with_sign(magnitude: u64, x: f64) -> i64 {
    let sign = (x.to_bits() as i64) >> 63;
    (magnitude as i64 ^ sign) - sign
}

/// `x / 2^unit` for a unit from [`units`].
#[inline(always)]
fn aligned(x: f64, unit: i32) -> Aligned {
    // From ten places up the value goes to the right by 0 to 62. Only a zero, or an entry
    // that meets nothing but zeros, can ask for more, and then any value will do.
    let right = unit + 1085 - field(x).max(1);
    let to_left = right >> 31;
    let magnitude = (mantissa(x) << 10).wrapping_shr((right & !to_left) as u32);
    Aligned {
        value: with_sign(magnitude, x),
        shift: (-right & to_left) as u32,
    }
}

/// The integer `x`, which is below `2^63`.
#[inline(always)]
fn to_integer(x: f64) -> i64 {
    // A cast has to look for numbers that do not fit.
    #[cfg(target_arch = "x86_64")]
    {
        use core::arch::x86_64::{_mm_cvttsd_si64, _mm_set_sd};
        // Safety: SSE2 is part of the architecture.
        unsafe { _mm_cvttsd_si64(_mm_set_sd(x)) }
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        x as i64
    }
}

/// A factor of the products on a lattice of at most 126 bits.
trait Factor: Copy + Default + Send + Sync {
    /// What turns the entries of a column of `A` or of a row of `B` into factors.
    type Unit: Copy + Send + Sync;
    fn new(x: f64, unit: Self::Unit) -> Self;
    fn times(self, other: Self) -> i128;
}

/// For integers below `2^63`. The unit is a scale from [`scan::scales`].
impl Factor for i64 {
    type Unit = f64;

    #[inline(always)]
    fn new(x: f64, scale: f64) -> Self {
        to_integer(x * scale)
    }

    #[inline(always)]
    fn times(self, other: Self) -> i128 {
        i128::from(self) * i128::from(other)
    }
}

/// The unit comes from [`units`].
impl Factor for Aligned {
    type Unit = i32;

    #[inline(always)]
    fn new(x: f64, unit: i32) -> Self {
        aligned(x, unit)
    }

    /// Each value takes the shift of the other one. At most one of them is not zero.
    #[inline(always)]
    fn times(self, other: Self) -> i128 {
        let value = self.value.wrapping_shl(other.shift);
        value.times(other.value.wrapping_shl(self.shift))
    }
}

/// The number `mant * 2^(field - 1075)`.
#[derive(Clone, Copy, Default)]
struct Decoded {
    mant: i64,
    field: i32,
}

#[inline(always)]
fn decode(x: f64) -> Decoded {
    Decoded {
        mant: with_sign(mantissa(x), x),
        field: field(x).max(1),
    }
}

/// [`decode`] for a normal number.
#[inline(always)]
fn decode_normal(x: f64) -> Decoded {
    Decoded {
        mant: with_sign((x.to_bits() & FRACTION) | 1 << 52, x),
        field: field(x),
    }
}

/// [`decode`] for entry `t` of a row or column in the dense engine.
///
/// A zero starts at one of eight places, so that its products do not all wait for the same sum.
#[inline(always)]
fn decode_apart(x: f64, t: usize) -> Decoded {
    let Decoded { mant, field } = decode(x);
    let apart = 64 * (t % 8) as i32;
    Decoded {
        mant,
        field: select_unpredictable(mant == 0, apart, field),
    }
}

/// Bit 0 of the grid stands for `2^GRID`. The product of two decoded numbers starts at the bit
/// `x.field + y.field`, which is 2 to 4092, or less for a zero.
const GRID: i32 = -2150;
/// Words in which a product can start.
const STARTS: usize = 64;
/// Words above the last one in which a product starts. The product has 106 bits and starts at
/// most 63 bits into its word. At most `2^60` of them fit in memory.
const TOP: usize = 3;
const _: () = assert!(63 + 106 + 60 + 1 < 64 * (1 + TOP));
/// [`TOP`] for at most [`SHORT`] products.
const SHORT_TOP: usize = 2;
const SHORT: usize = 1 << 20;
const _: () = assert!(63 + 106 + 20 + 1 < 64 * (1 + SHORT_TOP));

/// The words for the sum of an output.
#[derive(Clone, Copy)]
struct Window {
    first: usize,
    /// Words in which a product starts.
    starts: usize,
    /// All words, with those above for the rest of a product and for the carries.
    words: usize,
}

impl Window {
    /// From the first and the last bit at which one of at most `products` products starts.
    /// Without products they are far apart in the wrong order, and one word is enough.
    #[inline]
    fn new(first: i32, last: i32, products: usize) -> Self {
        let (first, last) = if first > last {
            (0, 0)
        } else {
            (first as usize / 64, last as usize / 64)
        };
        let starts = last - first + 1;
        let top = if products <= SHORT { SHORT_TOP } else { TOP };
        Self {
            first,
            starts,
            words: starts + top,
        }
    }

    #[inline]
    fn base(self) -> i32 {
        GRID + 64 * self.first as i32
    }

    /// With this many products an output has a sum for every eighth bit.
    #[inline]
    fn has_many(self, products: usize, outputs: usize) -> bool {
        products > 4 * self.starts * outputs
    }
}

/// Products that one of the sums for every eighth bit can hold. Each is below `2^113`.
const MANY: usize = 1 << 14;

/// Subtracts `x * y * 2^(at % 8)`.
#[inline(always)]
fn subtract_whole(sum: &mut i128, x: i64, y: i64, at: usize) {
    *sum -= i128::from(x << (at % 8)) * i128::from(y);
}

/// Subtracts `x * y * 2^(at % 64)` from sums for three words in a row.
#[inline(always)]
fn subtract_cut([d0, d1, d2]: &mut [i128; 3], x: i64, y: i64, at: usize) {
    let product = i128::from(x) * i128::from(y);
    let low = u128::from(product as u64) << (at % 64);
    let high = (product >> 64) << (at % 64);
    *d0 -= i128::from(low as u64);
    *d1 -= i128::from((low >> 64) as u64 | high as u64);
    *d2 -= high >> 64;
}

/// Adds sums for every eighth bit to sums for whole words, and clears them. There are at least
/// two more of the whole words. Each gets less than `2^64`.
#[inline(always)]
fn add_eighths<const S: usize>(eighths: &mut [[[i128; S]; 8]], whole: &mut [i128]) {
    let mut carry = 0_i128;
    let (inner, top) = whole.split_at_mut(eighths.len());
    for (whole, eighths) in inner.iter_mut().zip(eighths) {
        let (mut low, mut high) = (carry, 0_i128);
        for (b, sums) in eighths.iter_mut().enumerate() {
            let sum: i128 = sums.iter().sum();
            *sums = [0; S];
            low += i128::from(sum as u64) << (8 * b);
            high += (sum >> 64) << (8 * b);
        }
        *whole += i128::from(low as u64);
        carry = (low >> 64) + high;
    }
    top[0] += i128::from(carry as u64);
    top[1] += carry >> 64;
}

/// Sums of one dot product on the whole grid. They are zero between two dot products.
struct Grid {
    /// One or two for each eighth bit.
    eighths: Option<Box<[i128; 2 * 8 * STARTS]>>,
    whole: [i128; STARTS + TOP],
}

/// From this many products on, two sums for each eighth bit take turns. A sum that gets two
/// products in a row has to wait for the first one to be stored, but two of them take longer to
/// add up.
const LONG: usize = 256;

impl Default for Grid {
    fn default() -> Self {
        Self {
            eighths: None,
            whole: [0; STARTS + TOP],
        }
    }
}

impl Grid {
    /// `c - a . b`, rounded once.
    #[inline(always)]
    fn dot(&mut self, a: &[Decoded], b: &[Decoded], window: Window, c: f64) -> f64 {
        if !window.has_many(a.len(), 1) {
            for (x, y) in a.iter().zip(b) {
                let at = (x.field + y.field) as usize;
                if let Some(sums) = self.whole[at / 64 % STARTS..].first_chunk_mut() {
                    subtract_cut(sums, x.mant, y.mant, at);
                }
            }
        } else if a.len() < LONG {
            self.subtract_many::<1>(a, b, window);
        } else {
            self.subtract_many::<2>(a, b, window);
        }
        let whole = &mut self.whole[window.first..][..window.words];
        finish(whole, window.base(), c)
    }

    /// Subtracts `a . b` with `TURNS` sums for each eighth bit.
    #[inline(always)]
    fn subtract_many<const TURNS: usize>(&mut self, a: &[Decoded], b: &[Decoded], window: Window) {
        let sums = self
            .eighths
            .get_or_insert_with(|| Box::new([0; 2 * 8 * STARTS]));
        let (sums, _) = sums.as_chunks_mut::<TURNS>();
        for (a, b) in a.chunks(MANY).zip(b.chunks(MANY)) {
            let mut subtract = |turn: usize, x: Decoded, y: Decoded| {
                let at = (x.field + y.field) as usize;
                let sum = &mut sums[at / 8 % (8 * STARTS)][turn];
                subtract_whole(sum, x.mant, y.mant, at);
            };
            let ((a, a_rest), (b, b_rest)) = (a.as_chunks::<TURNS>(), b.as_chunks::<TURNS>());
            for (a, b) in a.iter().zip(b) {
                for turn in 0..TURNS {
                    subtract(turn, a[turn], b[turn]);
                }
            }
            for (&x, &y) in a_rest.iter().zip(b_rest) {
                subtract(0, x, y);
            }
            let (sums, _) = sums.as_chunks_mut::<8>();
            let sums = &mut sums[window.first..][..window.starts];
            add_eighths(sums, &mut self.whole[window.first..]);
        }
    }
}

/// The nonzero entries of `B`, row by row, each as a key and an integer.
struct Packed<T> {
    /// Start of each row in `values`, and the end of the last one.
    starts: Vec<usize>,
    values: Vec<(u64, T)>,
}

impl<T> Packed<T> {
    #[inline(always)]
    fn row(&self, t: usize) -> &[(u64, T)] {
        &self.values[self.starts[t]..self.starts[t + 1]]
    }
}

/// Writes `convert(t, j, y)` to `out` for each nonzero entry `y` of `b` in row `t` and column
/// `j`. The rows are counted from `first` on.
#[inline(always)]
fn pack<T>(
    b: &[f64],
    n: usize,
    first: usize,
    marks: &mut Vec<u64>,
    out: &mut [(u64, T)],
    convert: impl Fn(usize, usize, f64) -> (u64, T),
) {
    let mut slots = out.iter_mut();
    let mut put = |t: usize, j: usize, y: f64| {
        if let Some(slot) = slots.next() {
            *slot = convert(t, j, y);
        }
    };
    if n > 64 {
        for (t, row) in b.chunks_exact(n).enumerate() {
            scan::marks(row, 64, marks);
            scan::for_each_mark(marks, |j| put(first + t, j, row[j]));
        }
        return;
    }
    // A word has the marks of as many rows as fit. The product is `bit / n` for each bit of it.
    let rows = 64 / n;
    let inverse = 65536 / n + 1;
    scan::marks(b, rows * n, marks);
    scan::for_each_mark(marks, |at| {
        let (word, bit) = (at / 64, at % 64);
        let row = (bit * inverse) >> 16;
        let y = b[word * rows * n + bit];
        put(first + word * rows + row, bit - row * n, y);
    });
}

/// Buffers for one row of outputs in the packed engine. The sums are zero between two rows.
#[derive(Default)]
struct PackedRow {
    /// Marks of the nonzero entries of a row of `A`.
    marks: Vec<u64>,
    /// Those entries with their inner indices.
    live: Vec<(usize, Decoded)>,
    /// One sum for each output, or for each of its words.
    sums: Vec<i128>,
    /// One sum for each eighth bit of the words in which a product starts.
    eighths: Vec<i128>,
}

/// The first `len` sums, all zero.
#[inline]
fn cleared(sums: &mut Vec<i128>, len: usize) -> &mut [i128] {
    if sums.len() < len {
        sums.resize(len, 0);
    }
    &mut sums[..len]
}

// ============================================================================
// Loops over the outputs
// ============================================================================

/// Sets each output to the value for its column and its entry of `C`, which is zero without `C`.
#[inline(always)]
fn for_outputs(out: &mut [f64], c: Option<&[f64]>, mut value: impl FnMut(usize, f64) -> f64) {
    if let Some(c) = c {
        for (j, (dst, &c)) in out.iter_mut().zip(c).enumerate() {
            *dst = value(j, c);
        }
    } else {
        for (j, dst) in out.iter_mut().enumerate() {
            *dst = value(j, 0.0);
        }
    }
}

/// `c - x * b` with every output rounded once.
fn subtract_multiple(x: f64, b: &[f64], c: Option<&[f64]>, out: &mut [f64]) {
    #[inline(always)]
    fn one(x: f64, y: f64, c: f64) -> f64 {
        if x == 0.0 || y == 0.0 {
            // The sum of two zeros is +0.
            c + 0.0
        } else {
            fma_f64(-x, y, c)
        }
    }

    #[inline(always)]
    fn all(x: f64, b: &[f64], c: Option<&[f64]>, out: &mut [f64]) {
        let outputs = out.iter_mut().zip(b);
        if let Some(c) = c {
            for ((dst, &y), &c) in outputs.zip(c) {
                *dst = one(x, y, c);
            }
        } else {
            for (dst, &y) in outputs {
                *dst = one(x, y, 0.0);
            }
        }
    }

    // With the instruction the loop takes four outputs at a time, and without it each of them
    // is a call.
    #[cfg(all(feature = "std", target_arch = "x86_64", not(target_feature = "fma")))]
    {
        #[target_feature(enable = "fma")]
        fn with_fma(x: f64, b: &[f64], c: Option<&[f64]>, out: &mut [f64]) {
            all(x, b, c, out);
        }
        if std::is_x86_feature_detected!("fma") {
            // Safety: the CPU has the instruction.
            return unsafe { with_fma(x, b, c, out) };
        }
    }
    all(x, b, c, out);
}

/// Outputs of a single row that are computed at a time.
const ROW_BLOCK: usize = 1024;

/// `C - A*B` for a single column `A` with its signs flipped by `flip` and a single row `B`.
fn single_products(a: &[f64], b: &[f64], c: Option<&[f64]>, flip: u64, out: &mut [f64]) {
    // A single column of outputs is the row of the transposed product.
    let (a, b) = if b.len() == 1 { (b, a) } else { (a, b) };
    let single = a.len() == 1;
    let width = if single { ROW_BLOCK } else { b.len() };
    let row = |(): &mut (), i: usize, out: &mut [f64]| {
        let (x, first) = if single { (a[0], i * width) } else { (a[i], 0) };
        let x = f64::from_bits(x.to_bits() ^ flip);
        let c = c.map(|c| &c[i * width..][..out.len()]);
        subtract_multiple(x, &b[first..][..out.len()], c, out);
    };
    let ns = 0.5 * out.len() as f64;
    for_rows(out, width, ns, || (), row);
}

/// Columns of `B` that are transposed at a time: one cache line of each of its rows.
const COLUMN_BLOCK: usize = 8;
/// With this many rows of `A` the dense engine goes through the columns of `B` block by block.
const FEW_ROWS: usize = 16;

/// `c - a . b` for every column `b` of `columns`.
///
/// This stays a function of its own, so that its caller cannot change how `dot` compiles.
#[inline(never)]
fn dot_row<T>(
    a: &[T],
    columns: &[T],
    c: Option<&[f64]>,
    out: &mut [f64],
    mut dot: impl FnMut(&[T], &[T], f64) -> f64,
) {
    let k = a.len();
    for_outputs(out, c, |j, c| dot(a, &columns[j * k..][..k], c));
}

/// The operands of a call, with at least one nonzero product.
struct Tile<'a> {
    a: &'a [f64],
    b: &'a [f64],
    c: Option<&'a [f64]>,
    k: usize,
    n: usize,
    /// Flips the signs of `A` if it is the sign bit.
    flip: u64,
    statistics: &'a Statistics,
    /// The packed engine runs, not the dense one.
    packed: bool,
    /// See [`Statistics::lattice`].
    lattice: (i32, i32),
    /// Expected time in nanoseconds.
    ns: f64,
}

impl Tile<'_> {
    #[inline(always)]
    fn flipped(&self, x: f64) -> f64 {
        f64::from_bits(x.to_bits() ^ self.flip)
    }

    fn row_a(&self, i: usize) -> &[f64] {
        &self.a[i * self.k..][..self.k]
    }

    fn row_c(&self, i: usize) -> Option<&[f64]> {
        self.c.map(|c| &c[i * self.n..][..self.n])
    }

    /// `convert(t, y)` for every entry `y` of `B` in row `t`, stored column by column.
    fn transposed<T: Copy + Default + Send>(
        &self,
        convert: impl Fn(usize, f64) -> T + Sync,
    ) -> Vec<T> {
        let (b, k, n) = (self.b, self.k, self.n);
        if n == 1 || b.len() <= 1024 {
            // All of `B` is in the cache, or it is one column.
            let mut out = Vec::with_capacity(b.len());
            for j in 0..n {
                out.extend((0..k).map(|t| convert(t, b[t * n + j])));
            }
            return out;
        }
        let mut out = vec![T::default(); b.len()];
        let task = |(): &mut (), block: usize, columns: &mut [T]| {
            self.transpose_block(block, &convert, columns);
        };
        let ns = 2.0 * b.len() as f64;
        for_rows(&mut out, COLUMN_BLOCK * k, ns, || (), task);
        out
    }

    /// The part of [`Self::transposed`] for a block of [`COLUMN_BLOCK`] columns, or for as many as
    /// `columns` holds.
    ///
    /// Like `dot_row`, this stays a function of its own.
    #[inline(never)]
    fn transpose_block<T>(
        &self,
        block: usize,
        convert: &impl Fn(usize, f64) -> T,
        columns: &mut [T],
    ) {
        let (first, width) = (block * COLUMN_BLOCK, columns.len() / self.k);
        for (t, row) in self.b.chunks_exact(self.n).enumerate() {
            for (j, &y) in row[first..][..width].iter().enumerate() {
                columns[j * self.k + t] = convert(t, y);
            }
        }
    }

    /// `convert(t, j, y)` for the nonzero entries `y` of `B`, each in row `t` and column `j`.
    fn packed<T: Copy + Default + Send>(
        &self,
        rows_b: &[Group],
        convert: impl Fn(usize, usize, f64) -> (u64, T) + Sync,
    ) -> Packed<T> {
        let (b, k, n) = (self.b, self.k, self.n);
        let starts = scan::starts(rows_b, k);
        let mut values = vec![(0, T::default()); starts[k]];
        let ns = 1.5 * b.len() as f64;
        if threads(ns) == 1 {
            pack(b, n, 0, &mut Vec::new(), &mut values, convert);
            return Packed { starts, values };
        }
        // Whole words of marks for each task.
        let word = (64 / n).max(1);
        let rows = word * 4096_usize.div_ceil(word * n);
        let mut rest = values.as_mut_slice();
        let slots = |first: usize| {
            let len = starts[(first + rows).min(k)] - starts[first];
            rest.split_off_mut(..len).unwrap_or_default()
        };
        let mut slots: Vec<&mut [(u64, T)]> = (0..k).step_by(rows).map(slots).collect();
        let task = |marks: &mut Vec<u64>, i: usize, slots: &mut [&mut [(u64, T)]]| {
            let rest = &b[i * rows * n..];
            let rest = &rest[..rest.len().min(rows * n)];
            pack(rest, n, i * rows, marks, slots[0], &convert);
        };
        for_rows(&mut slots, 1, ns, Vec::new, task);
        Packed { starts, values }
    }

    /// One dot product for every output. `convert(t, y)` is the factor for an entry `y` of `B` in
    /// row `t`. `prepare` appends those for a row of `A`, and returns what `dot` has to know about
    /// the row.
    fn dense<T: Copy + Default + Send + Sync, W: Copy + Send + Sync, S: Default>(
        &self,
        out: &mut [f64],
        convert: impl Fn(usize, f64) -> T + Sync,
        prepare: impl Fn(usize, &mut Vec<T>) -> W + Sync,
        dot: impl Fn(&mut S, &[T], &[T], W, f64) -> f64 + Sync,
    ) {
        let (k, n) = (self.k, self.n);
        let m = out.len() / n;
        // Every thread gets a block of columns, or there are at least as many of them as rows.
        let blocks = n.div_ceil(COLUMN_BLOCK);
        let enough = blocks > 1 && blocks >= m.min(threads(self.ns));
        if m > FEW_ROWS || !enough || self.b.len() <= 1024 {
            let bt = self.transposed(convert);
            let task = |(row, sums): &mut (Vec<T>, S), i: usize, out: &mut [f64]| {
                row.clear();
                let known = prepare(i, row);
                let dot = |a: &[T], b: &[T], c| dot(sums, a, b, known, c);
                dot_row(row, &bt, self.row_c(i), out, dot);
            };
            let buffers = || (Vec::with_capacity(k), S::default());
            return for_rows(out, n, self.ns, buffers, task);
        }
        // Each block of columns meets all rows of `A` before it leaves the cache.
        let mut rows = Vec::with_capacity(m * k);
        let known: Vec<W> = (0..m).map(|i| prepare(i, &mut rows)).collect();
        let task = |(bt, sums): &mut (Vec<T>, S), block: usize, out: &mut [f64]| {
            let width = out.len() / m;
            bt.resize(width * k, T::default());
            self.transpose_block(block, &convert, bt);
            for (i, out) in out.chunks_exact_mut(width).enumerate() {
                let c = self.row_c(i).map(|c| &c[block * COLUMN_BLOCK..]);
                let dot = |a: &[T], b: &[T], c| dot(sums, a, b, known[i], c);
                dot_row(&rows[i * k..][..k], bt, c, out, dot);
            }
        };
        let buffers = || (Vec::new(), S::default());
        if m == 1 {
            return for_rows(out, COLUMN_BLOCK, self.ns, buffers, task);
        }
        let mut blocks = vec![0.0; out.len()];
        for_rows(&mut blocks, m * COLUMN_BLOCK, self.ns, buffers, task);
        for (block, outputs) in blocks.chunks(m * COLUMN_BLOCK).enumerate() {
            let width = outputs.len() / m;
            for (row, outputs) in out.chunks_exact_mut(n).zip(outputs.chunks_exact(width)) {
                row[block * COLUMN_BLOCK..][..width].copy_from_slice(outputs);
            }
        }
    }

    /// `unit_a(t)` is the unit of column `t` of `A`, and `unit_b(t)` that of row `t` of `B`.
    fn dense_narrow<T: Factor>(
        &self,
        unit_a: impl Fn(usize) -> T::Unit + Sync,
        unit_b: impl Fn(usize) -> T::Unit + Sync,
        out: &mut [f64],
    ) {
        let convert = |t: usize, y: f64| T::new(y, unit_b(t));
        let prepare = |i: usize, row: &mut Vec<T>| {
            let entries = self.row_a(i).iter().enumerate();
            row.extend(entries.map(|(t, &x)| T::new(self.flipped(x), unit_a(t))));
        };
        let dot = |(): &mut (), a: &[T], b: &[T], (): (), c: f64| {
            let mut sum = 0_i128;
            for (&x, &y) in a.iter().zip(b) {
                sum -= x.times(y);
            }
            finish_i128(sum, self.lattice, c)
        };
        self.dense(out, convert, prepare, dot);
    }

    /// `reach_b(t)` is the [`reach`] of row `t` of `B`.
    fn dense_wide(&self, reach_b: impl Fn(usize) -> [i32; 2] + Sync, out: &mut [f64]) {
        let bounds = &self.statistics.bounds;
        let normal_a = !bounds.tiny && bounds.entries == self.a.len() as u64;
        let prepare = |i: usize, row: &mut Vec<Decoded>| {
            let (mut first, mut last) = (FAR, -FAR);
            let entries = self.row_a(i).iter().enumerate();
            if normal_a {
                row.extend(entries.map(|(t, &x)| {
                    let x = decode_normal(self.flipped(x));
                    let [least, top] = reach_b(t);
                    first = first.min(x.field + least);
                    last = last.max(x.field + top);
                    x
                }));
            } else {
                row.extend(entries.map(|(t, &x)| {
                    let x = decode_apart(self.flipped(x), t);
                    let [least, top] = reach_b(t);
                    let far = select_unpredictable(x.mant == 0, FAR, 0);
                    first = first.min(x.field + least + far);
                    last = last.max(x.field + top - far);
                    x
                }));
            }
            Window::new(first, last, self.k)
        };
        self.dense(out, |t, y| decode_apart(y, t), prepare, Grid::dot);
    }

    /// The units are those of the columns of `A` and of the rows of `B`.
    fn packed_narrow<T: Factor>(
        &self,
        rows_b: &[Group],
        (units_a, units_b): (&[T::Unit], &[T::Unit]),
        out: &mut [f64],
    ) {
        let b = self.packed(rows_b, |t, j, y| (j as u64, T::new(y, units_b[t])));
        let row = |PackedRow { marks, sums, .. }: &mut PackedRow, i: usize, out: &mut [f64]| {
            let a = self.row_a(i);
            scan::marks(a, 64, marks);
            if marks.iter().all(|&word| word == 0) {
                return copy_c(self.row_c(i), out);
            }
            let sums = cleared(sums, self.n);
            scan::for_each_mark(marks, |t| {
                let x = T::new(self.flipped(a[t]), units_a[t]);
                for &(j, y) in b.row(t) {
                    sums[j as usize] -= x.times(y);
                }
            });
            for_outputs(out, self.row_c(i), |j, c| {
                finish_i128(core::mem::take(&mut sums[j]), self.lattice, c)
            });
        };
        for_rows(out, self.n, self.ns, PackedRow::default, row);
    }

    /// `reach_b` has the [`reach`] of each row of `B`.
    fn packed_wide(&self, rows_b: &[Group], reach_b: &[[i32; 2]], out: &mut [f64]) {
        let n = self.n;
        // The key has the column above the 12 bits that hold the start of any product. The
        // field of an entry of `A` is added to the key.
        let b = self.packed(rows_b, |_, j, y| {
            let y = decode(y);
            ((j as u64) << 12 | y.field as u64, y.mant)
        });
        let row = |buffers: &mut PackedRow, i: usize, out: &mut [f64]| {
            let PackedRow {
                marks,
                live,
                sums,
                eighths,
            } = buffers;
            let a = self.row_a(i);
            let (mut first, mut last, mut products) = (FAR, -FAR, 0);
            live.clear();
            scan::marks(a, 64, marks);
            scan::for_each_mark(marks, |t| {
                let x = decode(self.flipped(a[t]));
                let [least, top] = reach_b[t];
                first = first.min(x.field + least);
                last = last.max(x.field + top);
                products += b.row(t).len();
                live.push((t, x));
            });
            if products == 0 {
                return copy_c(self.row_c(i), out);
            }
            let window = Window::new(first, last, self.k);
            let (base, len) = (window.base(), window.words);
            let start = 64 * window.first as u64;
            let sums = cleared(sums, n * len);
            if window.has_many(products, n) {
                let stride = 8 * window.starts;
                let eighths = cleared(eighths, n * stride);
                for live in live.chunks(MANY) {
                    for &(t, x) in live {
                        let start = (x.field as u64).wrapping_sub(start);
                        for &(key, y) in b.row(t) {
                            let key = key.wrapping_add(start);
                            let at = (key % 4096) as usize;
                            let sum = &mut eighths[(key / 4096) as usize * stride + at / 8];
                            subtract_whole(sum, x.mant, y, at);
                        }
                    }
                    let (eighths, _) = eighths.as_chunks_mut::<1>().0.as_chunks_mut::<8>();
                    let eighths = eighths.chunks_exact_mut(window.starts);
                    for (eighths, whole) in eighths.zip(sums.chunks_exact_mut(len)) {
                        add_eighths(eighths, whole);
                    }
                }
            } else {
                for &(t, x) in live.iter() {
                    let start = (x.field as u64).wrapping_sub(start);
                    for &(key, y) in b.row(t) {
                        let key = key.wrapping_add(start);
                        let at = (key % 4096) as usize;
                        let first = (key / 4096) as usize * len + at / 64;
                        if let Some(sums) = sums[first..].first_chunk_mut() {
                            subtract_cut(sums, x.mant, y, at);
                        }
                    }
                }
            }
            for_outputs(out, self.row_c(i), |j, c| {
                let sums = &mut sums[j * len..][..len];
                // An output of a sparse tile often has no products.
                if sums.iter().all(|&sum| sum == 0) {
                    return c + 0.0;
                }
                finish(sums, base, c)
            });
        };
        for_rows(out, n, self.ns, PackedRow::default, row);
    }

    /// Computes all outputs.
    fn run(&self, out: &mut [f64]) {
        let (columns_a, rows_b) = self.statistics.groups();
        let Statistics {
            few, ref bounds, ..
        } = *self.statistics;
        let (packed, (base, bits)) = (self.packed, self.lattice);
        let mut fields_b = scan::fields(rows_b);
        if bits > 126 {
            if few {
                let whole = reach(fields_b.next().flatten());
                return self.dense_wide(|_| whole, out);
            }
            let reach_b: Vec<_> = fields_b.map(reach).collect();
            return if packed {
                self.packed_wide(rows_b, &reach_b, out)
            } else {
                self.dense_wide(|t| reach_b[t], out)
            };
        }

        let sets = rows_b.len();
        let (mut one, mut many) = ([[0.0; 4]; 2], Vec::new());
        let scales = if few {
            one.as_mut_slice()
        } else {
            many.resize(2 * sets, [0.0; 4]);
            many.as_mut_slice()
        };
        let (scales_a, scales_b) = scales.split_at_mut(sets);
        let bottom = bounds.bottom;
        if !bounds.tiny && scan::scales(columns_a, rows_b, bottom, scales_a, scales_b) {
            let scales = (scales_a.as_flattened(), scales_b.as_flattened());
            return if few {
                let (a, b) = (scales.0[0], scales.1[0]);
                self.dense_narrow::<i64>(|_| a, |_| b, out)
            } else if packed {
                self.packed_narrow::<i64>(rows_b, scales, out)
            } else {
                self.dense_narrow::<i64>(|t| scales.0[t], |t| scales.1[t], out)
            };
        }
        let pairs = scan::fields(columns_a).zip(fields_b);
        let mut pairs = pairs.map(|(a, b)| units(a, b, base));
        if few {
            let (a, b) = pairs.next().unwrap_or_default();
            return self.dense_narrow::<Aligned>(|_| a, |_| b, out);
        }
        let (units_a, units_b): (Vec<i32>, Vec<i32>) = pairs.unzip();
        if packed {
            self.packed_narrow::<Aligned>(rows_b, (&units_a, &units_b), out);
        } else {
            self.dense_narrow::<Aligned>(|t| units_a[t], |t| units_b[t], out);
        }
    }
}

/// Expected nanoseconds for a call, for an entry of an operand, and for an output.
const COMMON_COSTS: [f64; 3] = [300.0, 0.3, 0.6];
/// Expected nanoseconds for a product and for an entry of `A` in the dense engine, for a nonzero
/// product and for a nonzero entry of `A` in the packed engine, and for an output that a nonzero
/// product reaches.
const NARROW_COSTS: [f64; 5] = [0.4, 0.9, 0.8, 3.5, 2.0];
/// [`NARROW_COSTS`] for products on the grid.
const WIDE_COSTS: [f64; 5] = [0.8, 1.0, 1.4, 4.5, 16.0];

/// Expected nanoseconds on one core of a Ryzen 9 9950X.
///
/// `scripts/fit_dispatch_prior.py` reads the constants and repeats [`Expected::new`].
#[derive(Clone, Copy, Debug)]
pub(crate) struct Expected {
    /// For the statistics, for the conversion of the operands and for the outputs.
    pub(crate) common: f64,
    /// For the products in the dense engine.
    pub(crate) dense: f64,
    /// For the products in the packed engine.
    pub(crate) packed: f64,
    /// How many outputs a nonzero product reaches.
    reached: f64,
}

impl Expected {
    /// For `products` nonzero products of `entries` nonzero entries of `A`, on a lattice of at
    /// most 126 bits if it is `narrow`.
    pub(crate) fn new(sizes: [usize; 3], products: f64, entries: f64, narrow: bool) -> Self {
        let reached = reached_share(sizes, products);
        let [m, k, n] = sizes.map(|size| size as f64);
        let [call, operand, any] = COMMON_COSTS;
        let [each, row, product, entry, output] = if narrow { NARROW_COSTS } else { WIDE_COSTS };
        Self {
            common: call + operand * k * (m + n) + (any + output * reached) * m * n,
            dense: (each * n + row) * m * k,
            packed: product * products + entry * entries,
            reached: reached * m * n,
        }
    }

    /// The time of the better engine.
    pub(crate) fn least(self) -> f64 {
        self.common + self.dense.min(self.packed)
    }

    /// The same for `C - A B`. An entry of `C` that no product reaches is the output.
    fn least_with_c(self) -> f64 {
        const ENTRY_OF_C: f64 = 4.5;
        self.least() + ENTRY_OF_C * self.reached
    }
}

/// The part of the outputs that a nonzero product reaches, if the zeros are in random places.
fn reached_share([m, k, n]: [usize; 3], products: f64) -> f64 {
    let all = m as f64 * k as f64 * n as f64;
    1.0 - power((1.0 - products / all.max(1.0)).max(0.0), k)
}

fn power(mut x: f64, mut exponent: usize) -> f64 {
    let mut power = 1.0;
    while exponent > 0 {
        if exponent % 2 == 1 {
            power *= x;
        }
        x *= x;
        exponent /= 2;
    }
    power
}

/// With this many outputs, one set of statistics for each operand is enough. More of them would
/// cost more than the loops can save, and the dense engine is always the better one.
pub(crate) const FEW: usize = 16;

/// Which exact residual engine `gemm_exact_residual_engine` must run.
///
/// All of them return the same bits. For at most 16 outputs both engines are the same.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ExactResidualEngine {
    /// Sums of three binary64 numbers, which decide how most outputs round, and an engine for the
    /// others. Or the engine alone, if that is expected to be faster. It is the one that suits the
    /// number of nonzero products.
    Auto,
    /// One dot product for every output, unless `SparseOuter` is expected to save 30 percent of
    /// the time.
    DeferredDense,
    /// The products of the nonzero entries of `A` with the nonzero entries of `B`.
    SparseOuter,
}

/// Compute `C - A*B` with a single binary64 nearest-even rounding at each output.
///
/// Row-major sizes are `A: (m,k)`, `B: (k,n)`, and `C/out: (m,n)`.
/// Nonfinite inputs or incompatible sizes return an error without writing
/// `out`. Exact zero is canonical +0; gradual underflow and overflow follow
/// nearest-even (including -0 for a tiny negative nonzero result).
///
/// The sums hold every product without rounding. An entry of C is one more term
/// of its sum. The grid for wide products reaches from 2^-2150 to 2^2138, and a
/// sum of `2^60` products below 2^2048 fits.
pub fn gemm_exact_residual(
    a: &[f64],
    b: &[f64],
    c: &[f64],
    m: usize,
    k: usize,
    n: usize,
    out: &mut [f64],
) -> Result<(), DenseResidualError> {
    gemm_exact_residual_engine(a, b, c, m, k, n, out, ExactResidualEngine::Auto)
}

/// Compute column-major `C - A*B` with a single binary64 nearest-even rounding
/// at each output.
///
/// Column-major sizes are `A: (m,k)`, `B: (k,n)`, and `C/out: (m,n)`.
/// Uses the zero-copy transpose identity `(C - A*B)^T = C^T - B^T * A^T` so
/// column-major inputs (e.g. Eigen, LAPACK, Fortran) avoid all intermediate copies.
pub fn gemm_exact_residual_colmajor(
    a_cm: &[f64],
    b_cm: &[f64],
    c_cm: &[f64],
    m: usize,
    k: usize,
    n: usize,
    out_cm: &mut [f64],
) -> Result<(), DenseResidualError> {
    gemm_exact_residual(b_cm, a_cm, c_cm, n, k, m, out_cm)
}

/// How [`gemm_exact_core`] computes the outputs.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum Way {
    /// `C - A B` with certificates where that is expected to save time, or else with an engine.
    Certified,
    Engine(ExactResidualEngine),
}

#[allow(clippy::too_many_arguments)]
fn gemm_exact_core(
    a: &[f64],
    b: &[f64],
    c: Option<&[f64]>,
    negate_a: bool,
    m: usize,
    k: usize,
    n: usize,
    out: &mut [f64],
    way: Way,
) -> Result<(), DenseResidualError> {
    let mn = m.checked_mul(n).ok_or(DenseResidualError::Shape)?;
    if m.checked_mul(k) != Some(a.len())
        || k.checked_mul(n) != Some(b.len())
        || out.len() != mn
        || c.is_some_and(|cs| cs.len() != mn)
    {
        return Err(DenseResidualError::Shape);
    }
    let (sizes, certified) = ([m, k, n], way == Way::Certified);
    if certified
        && let Some(c) = c
        && small::residual((a, b, c), sizes, out)
    {
        return Ok(());
    }
    let flip = if negate_a { SIGN } else { 0 };
    if k <= 1 || out.is_empty() {
        if ![a, b, c.unwrap_or(&[])].into_iter().all(is_finite) {
            return Err(DenseResidualError::NonFinite);
        }
        if k == 0 || out.is_empty() {
            copy_c(c, out);
        } else {
            single_products(a, b, c, flip, out);
        }
        return Ok(());
    }
    if (!certified || wants_live_operands(sizes, true))
        && let Some((a, b, k)) = live_operands(a, b, sizes)?
    {
        return gemm_exact_core(&a, &b, c, negate_a, m, k, n, out, way);
    }
    let certify = |out: &mut [f64]| match c {
        Some(c) => certified::residual((a, b, c), sizes, out),
        None => Ok(false),
    };
    let share_of_c = || c.map_or(0.0, nonzero_share);
    let sample = (certified && mn > FEW).then(|| Sample::new((a, b), sizes));
    // Without the statistics, the products may need the wide grid or not.
    let certify_first = certified
        && sample.is_none_or(|sample| {
            let numbers = sample.numbers;
            let engine = Expected::new(sizes, numbers[0], numbers[1], true);
            // The statistics may find that every product is zero.
            sample.is_dense(sizes)
                || numbers[0] > 0.0
                    && certified_ns(sizes, numbers, Some(share_of_c())) < engine.least_with_c()
        });
    let maybe_plain =
        sample.is_some_and(|sample| sample.may_suit_plain_sums(sizes, Some(share_of_c())));
    let at_once = certify_first && !maybe_plain;
    if at_once {
        // This looks at the entries of `C`.
        if certify(out)? {
            return Ok(());
        }
    } else if !c.is_none_or(is_finite) {
        return Err(DenseResidualError::NonFinite);
    }
    let statistics = Statistics::new((a, b), (k, n))?;
    if statistics.is_zero() {
        copy_c(c, out);
        return Ok(());
    }
    if maybe_plain && statistics.suits_plain_sums(sizes, c) {
        plain::product((a, b, c), -1.0, sizes, out);
        return Ok(());
    }
    if certified
        && !at_once
        && (certify_first || statistics.prefers_certificates(sizes, share_of_c()))
        && certify(out)?
    {
        return Ok(());
    }
    let engine = match way {
        Way::Certified => ExactResidualEngine::Auto,
        Way::Engine(engine) => engine,
    };
    run_engine((a, b, c), flip, sizes, &statistics, engine, out);
    Ok(())
}

/// `C - A*B` for at least one nonzero product. `flip` is the sign bit if `A` changes its sign, or
/// zero.
fn run_engine(
    (a, b, c): (&[f64], &[f64], Option<&[f64]>),
    flip: u64,
    sizes: [usize; 3],
    statistics: &Statistics,
    engine: ExactResidualEngine,
    out: &mut [f64],
) {
    let [_, k, n] = sizes;
    let lattice = statistics.lattice();
    let expected = statistics.expected(sizes);
    let packed = !statistics.few
        && match engine {
            ExactResidualEngine::Auto => expected.packed <= expected.dense,
            ExactResidualEngine::DeferredDense => expected.packed < 0.7 * expected.dense,
            ExactResidualEngine::SparseOuter => true,
        };
    let work = if packed {
        expected.packed
    } else {
        expected.dense
    };
    let tile = Tile {
        a,
        b,
        c,
        k,
        n,
        flip,
        statistics,
        packed,
        lattice,
        ns: expected.common + work,
    };
    tile.run(out);
}

/// `A*B` for more than one inner index and at least one nonzero product.
pub(crate) fn run_product(
    (a, b): (&[f64], &[f64]),
    sizes: [usize; 3],
    statistics: &Statistics,
    engine: ExactResidualEngine,
    out: &mut [f64],
) {
    run_engine((a, b, None), SIGN, sizes, statistics, engine, out);
}

/// Same contract as [`gemm_exact_residual`], with an explicit dense or sparse engine.
#[allow(clippy::too_many_arguments)]
pub fn gemm_exact_residual_engine(
    a: &[f64],
    b: &[f64],
    c: &[f64],
    m: usize,
    k: usize,
    n: usize,
    out: &mut [f64],
    engine: ExactResidualEngine,
) -> Result<(), DenseResidualError> {
    let way = match engine {
        ExactResidualEngine::Auto => Way::Certified,
        engine => Way::Engine(engine),
    };
    in_default(|| gemm_exact_core(a, b, Some(c), false, m, k, n, out, way))
}

/// Compute `A * B` directly into `out` with single nearest-even rounding and no
/// temporary negated-`A` or zero-`C` buffers.
#[allow(clippy::too_many_arguments)]
pub(crate) fn gemm_exact_product_engine(
    a: &[f64],
    b: &[f64],
    m: usize,
    k: usize,
    n: usize,
    out: &mut [f64],
    engine: ExactResidualEngine,
) -> Result<(), DenseResidualError> {
    gemm_exact_core(a, b, None, true, m, k, n, out, Way::Engine(engine))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cert::{exact_dot_f64, round_dyadic_limbs};
    use crate::siam::ldexp_f64;

    const ENGINES: [ExactResidualEngine; 3] = [
        ExactResidualEngine::Auto,
        ExactResidualEngine::DeferredDense,
        ExactResidualEngine::SparseOuter,
    ];

    fn random(mut state: u64) -> impl FnMut() -> u64 {
        move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        }
    }

    /// Integers of `bits` bits, times powers of two from `2^low` on over `spread` binary orders.
    /// About `live` of 64 entries are not zero.
    fn operand(
        next: &mut impl FnMut() -> u64,
        len: usize,
        (bits, low, spread): (u32, i32, u64),
        live: u64,
    ) -> Vec<f64> {
        let entry = |_| {
            let x = (next() as i64) >> (64 - bits);
            let x = if next() % 64 < live { x as f64 } else { 0.0 };
            ldexp_f64(x, low + (next() % spread) as i32)
        };
        (0..len).map(entry).collect()
    }

    /// Compares `C - A B` of every engine with exact dot products. Without `C` this is the
    /// product of `-A` and `B`.
    fn assert_residual(a: &[f64], b: &[f64], c: &[f64], (m, k, n): (usize, usize, usize)) {
        let negated: Vec<f64> = a.iter().map(|&x| -x).collect();
        let mut want = Vec::with_capacity(m * n);
        for (i, row) in negated.chunks_exact(k).enumerate() {
            let left = [row, &[1.0]].concat();
            for j in 0..n {
                let mut right: Vec<f64> = b.chunks_exact(n).map(|row| row[j]).collect();
                right.push(c[i * n + j]);
                want.push(exact_dot_f64(&left, &right).to_bits());
            }
        }
        let bits = |out: &[f64]| -> Vec<u64> { out.iter().map(|x| x.to_bits()).collect() };
        for engine in ENGINES {
            let mut out = vec![0.0; m * n];
            gemm_exact_residual_engine(a, b, c, m, k, n, &mut out, engine).unwrap();
            assert_eq!(bits(&out), want, "{engine:?} {m}x{k}x{n}");
            if c.iter().all(|x| x.to_bits() == 0) {
                gemm_exact_product_engine(&negated, b, m, k, n, &mut out, engine).unwrap();
                assert_eq!(bits(&out), want, "{engine:?} {m}x{k}x{n} without C");
            }
        }
    }

    #[test]
    fn residual_matches_exact_dot_on_random_cancellation_subnormal_and_sparse_panels() {
        let mut state = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = || {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
            state
        };
        let (m, k, n) = (6, 17, 5);
        let mut a = vec![0.0; m * k];
        let mut b = vec![0.0; k * n];
        for x in a.iter_mut().chain(b.iter_mut()) {
            let bits = next();
            let mag = ((bits >> 12) % 50) as i32 - 20;
            let sign = if bits & 1 == 0 { 1.0 } else { -1.0 };
            *x = sign * ldexp_f64(((bits >> 1) % 1000) as f64 / 7.0, mag);
        }
        assert_residual(&a, &b, &vec![0.0; m * n], (m, k, n));

        // Adversarial cancellation: identical pairs with opposite signs.
        let k = 8;
        let mut a = vec![0.0; k];
        let mut b = vec![0.0; k];
        for t in 0..k / 2 {
            let v = ldexp_f64((t as f64) + 1.0, 40 - t as i32);
            a[2 * t] = v;
            a[2 * t + 1] = v;
            b[2 * t] = v;
            b[2 * t + 1] = -v;
        }
        assert_residual(&a, &b, &[0.0], (1, k, 1));

        // Subnormal products.
        let a = [ldexp_f64(1.0, -1070), ldexp_f64(-1.0, -1060), 0.0];
        let b = [ldexp_f64(1.0, -10), ldexp_f64(1.0, -20), 1.0];
        assert_residual(&a, &b, &[0.0], (1, 3, 1));

        // Sparse LU-like panel: strict lower triangle of A, upper of B, many structural zeros.
        let (m, k, n) = (9, 12, 7);
        let mut a = vec![0.0; m * k];
        let mut b = vec![0.0; k * n];
        for i in 0..m {
            for t in 0..=i.min(k - 1) {
                a[i * k + t] = ((i + 1) as f64) * ldexp_f64(1.0, (t as i32) - 8);
            }
        }
        for t in 0..k {
            for j in t.min(n - 1)..n {
                b[t * n + j] = ((j + 3) as f64) * ldexp_f64(1.0, 4 - (t as i32));
            }
        }
        assert_residual(&a, &b, &vec![0.0; m * n], (m, k, n));
    }

    #[test]
    fn every_engine_matches_exact_dots_at_every_lattice_width() {
        let mut next = random(0x9e37_79b9_7f4a_7c15);
        let kinds = [
            ((53, 0, 1), (53, 0, 1)),
            ((53, 0, 20), (20, -30, 1)),
            ((20, 0, 1), (53, 0, 20)),
            ((53, -15, 30), (53, -5, 10)),
            ((53, -1100, 60), (53, 900, 50)),
            ((53, 0, 120), (53, -60, 120)),
            ((53, -150, 300), (53, -150, 300)),
            ((53, -1100, 1200), (53, -1100, 1200)),
            ((53, -970, 1940), (53, -970, 1940)),
        ];
        let mut seen = Vec::new();
        // The first tile has few outputs. The long ones have enough products for several
        // threads. Those with few rows go through `B` in blocks, and 23 is no multiple of
        // `COLUMN_BLOCK`.
        let long = [(1, 2111, 23), (3, 509, 23), (23, 2111, 1)];
        for (m, k, n) in [(3, 37, 5), (5, 37, 4)].into_iter().chain(long) {
            for (kind_a, kind_b) in kinds {
                let mut a = operand(&mut next, m * k, kind_a, 51);
                let mut b = operand(&mut next, k * n, kind_b, 51);
                a.chunks_exact_mut(k).for_each(|row| row[5] = 0.0);
                b[3 * n..4 * n].fill(0.0);

                let statistics = Statistics::new((&a, &b), (k, n)).unwrap();
                let (_, bits) = statistics.lattice();
                let narrow = bits <= 126;
                let (columns_a, rows_b) = statistics.groups();
                let mut to_a = vec![[0.0; 4]; columns_a.len()];
                let mut to_b = to_a.clone();
                let low = statistics.bounds.bottom;
                let short = narrow
                    && !statistics.bounds.tiny
                    && scan::scales(columns_a, rows_b, low, &mut to_a, &mut to_b);
                let many = k > 4 * (bits as usize / 64 + 1);
                seen.push((m * n <= FEW, narrow, short, many));

                // From entries of C below all products to entries above most of them.
                for low in [-1100, -80, 0, 700] {
                    let c = operand(&mut next, m * n, (53, low, 150), 51);
                    assert_residual(&a, &b, &c, (m, k, n));
                }
                // Rows of A in different places of the grid.
                for (i, row) in a.chunks_exact_mut(k).enumerate() {
                    for x in row {
                        *x = ldexp_f64(*x, -90 * i as i32);
                    }
                }
                assert_residual(&a, &b, &vec![0.0; m * n], (m, k, n));
            }
        }
        // Integers, and longer ones on a lattice of the same width. Then wide lattices with many
        // products for an output, and with few.
        for (narrow, short, many) in [
            (true, true, true),
            (true, false, true),
            (false, false, true),
            (false, false, false),
        ] {
            for few in [true, false] {
                let path = (few, narrow, short, many);
                assert!(seen.contains(&path), "no operands for {path:?}");
            }
        }
    }

    #[test]
    fn tiles_of_any_shape_and_density_match_exact_dots() {
        let mut next = random(0xd1b5_4a32_d192_ed03);
        for _ in 0..500 {
            let mut pick = |choices: &[u64]| choices[next() as usize % choices.len()];
            let [m, n] = [(); 2].map(|()| pick(&[1, 2, 3, 5, 9, 17]) as usize);
            let k = pick(&[1, 2, 3, 8, 31, 32, 70]) as usize;
            let [kind_a, kind_b] = [(); 2].map(|()| {
                let spread = pick(&[1, 40, 300, 1900]);
                (53, -53 - (spread / 2) as i32, spread)
            });
            let [live_a, live_b, live_c] = [(); 3].map(|()| pick(&[64, 32, 6, 1]));
            let kind_c = (53, pick(&[0, 900, 1800]) as i32 - 1100, 120);
            let a = operand(&mut next, m * k, kind_a, live_a);
            let b = operand(&mut next, k * n, kind_b, live_b);
            let c = operand(&mut next, m * n, kind_c, live_c);
            assert_residual(&a, &b, &c, (m, k, n));
            assert_residual(&a, &b, &vec![0.0; m * n], (m, k, n));
        }
    }

    #[test]
    fn a_single_inner_index_rounds_once() {
        let tiny = f64::from_bits(1);
        let ulp = f64::EPSILON;
        let entries = [
            0.0,
            -0.0,
            1.0,
            -3.0,
            0.5,
            1.0 + ulp,
            ulp - 1.0,
            tiny,
            -f64::MIN_POSITIVE,
            f64::MAX,
        ];
        let len = entries.len();
        for c in [0.0, -0.0, 1.0, -1.0 - ulp, tiny, -tiny, -f64::MAX] {
            assert_residual(&entries, &entries, &vec![c; len * len], (len, 1, len));
            assert_residual(&entries[5..9], &entries[5..9], &[c; 16], (4, 1, 4));
        }
        // A single row and a single column of several blocks, then with enough outputs for
        // several threads, and many rows.
        let mut next = random(0x2545_f491_4f6c_dd1d);
        for long in [2 * ROW_BLOCK + 7, 50_001] {
            for (m, n) in [(1, long), (long, 1), (long / 3, 3)] {
                let a = operand(&mut next, m, (53, -600, 1200), 51);
                let b = operand(&mut next, n, (53, -600, 1200), 60);
                let c = operand(&mut next, m * n, (53, -1100, 2000), 51);
                assert_residual(&a, &b, &c, (m, 1, n));
                assert_residual(&a, &b, &vec![0.0; m * n], (m, 1, n));
            }
        }
    }

    #[test]
    fn inner_indices_that_meet_only_zeros_are_taken_out() {
        let mut next = random(0x2545_f491_4f6c_dd1d);
        // `B` has fewer entries, then `A`, and then there are few outputs.
        for (m, k, n) in [(25, 75, 6), (3, 75, 15), (2, 75, 3)] {
            for count in [0, 1, 20, 37, 60] {
                let mut a = operand(&mut next, m * k, (53, -60, 40), 64);
                let mut b = operand(&mut next, k * n, (53, -60, 40), 64);
                let in_a = a.len() < b.len();
                let is_live = |&t: &usize| (t + 1) * count / k > t * count / k;
                for t in (0..k).filter(|t| !is_live(t)) {
                    if in_a {
                        a.iter_mut().skip(t).step_by(k).for_each(|x| *x = 0.0);
                    } else {
                        b[t * n..][..n].fill(-0.0);
                    }
                }
                let live: Vec<usize> = (0..k).filter(is_live).collect();
                assert_eq!(live.len(), count);
                // With 37 of 75 it depends on the sample.
                if count != 37 {
                    let found = live_indices(&a, &b, k, n, m * n <= FEW);
                    assert_eq!(found, (count < 37).then_some(live));
                }
                let c = operand(&mut next, m * n, (53, -120, 40), 40);
                assert_residual(&a, &b, &c, (m, k, n));
                assert_residual(&a, &b, &vec![0.0; m * n], (m, k, n));

                // An entry that is not finite counts even if it meets only zeros.
                let dead = (0..k).find(|t| !is_live(t)).unwrap();
                if in_a {
                    b[dead * n] = f64::NAN;
                } else {
                    a[dead] = f64::INFINITY;
                }
                for engine in ENGINES {
                    let mut out = vec![7.0; m * n];
                    let result = gemm_exact_residual_engine(&a, &b, &c, m, k, n, &mut out, engine);
                    assert_eq!(result, Err(DenseResidualError::NonFinite));
                    assert_eq!(out, vec![7.0; m * n]);
                }
            }
        }
    }

    #[test]
    fn an_entry_of_c_at_any_distance_from_the_sum_rounds_once() {
        // Both signs of a number in every binary order.
        let c: Vec<f64> = (-1074..1024)
            .map(|exponent| ldexp_f64(1.0 + f64::EPSILON, exponent))
            .flat_map(|c| [c, -c])
            .collect();
        let n = c.len();
        // Ties next to an even and next to an odd mantissa, and sums that are not ties.
        let half = f64::EPSILON / 2.0;
        let sums = [
            (1.0, 0.0),
            (1.0, half),
            (1.0 + f64::EPSILON, half),
            (-1.0, -half),
            (1.0, -ldexp_f64(1.0, -70)),
        ];
        // The last two products cancel. If they are not zero, they make the lattice wide.
        let far = ldexp_f64(1.0, -300);
        let mut b = vec![1.0; 4 * n];
        b[2 * n..3 * n].fill(far);
        b[3 * n..].fill(-far);
        for exponent in [-1020, 0, 900] {
            for (x, y) in sums {
                let [x, y] = [x, y].map(|x| ldexp_f64(x, exponent));
                for far in [0.0, far] {
                    assert_residual(&[x, y, far, far], &b, &c, (1, 4, n));
                }
            }
        }
    }

    #[test]
    fn full_chunks_of_the_largest_products_fit() {
        // The exponent fields add up to 7 modulo 8, so a product takes 113 bits, and the packed
        // engine adds `MANY` of them to the same sum.
        let k = 2 * MANY + 3;
        let largest = ((1_u64 << 53) - 1) as f64;
        let mut a = vec![2.0 * largest; k];
        assert_eq!((decode(a[0]).field + decode(largest).field) % 8, 7);
        // One entry far away makes the lattice wide.
        a[k - 1] = ldexp_f64(largest, -300);
        // The packed engine needs more than `FEW` outputs, but only one of them has products.
        for n in [1, FEW + 1] {
            let mut b = vec![0.0; k * n];
            b.iter_mut().step_by(n).for_each(|y| *y = largest);
            for _ in 0..2 {
                assert_residual(&a, &b, &vec![1.0; n], (1, k, n));
                a.iter_mut().for_each(|x| *x = -*x);
            }
        }
    }

    #[test]
    fn a_window_holds_the_sum_of_the_largest_products() {
        let largest = ((1_u64 << 53) - 1) as f64;
        for (k, top) in [(SHORT, SHORT_TOP), (SHORT + 1, TOP)] {
            // The products start at the last bit of a word. The last two are far below the others
            // and cancel.
            let x = ldexp_f64(largest, 25);
            let start = decode(x).field + decode(largest).field;
            assert_eq!(start % 64, 63);
            assert_eq!(Window::new(start, start, k).words, 1 + top);
            let mut a = vec![x; k];
            let mut b = vec![largest; k];
            a[k - 2..].fill(ldexp_f64(1.0, -300));
            b[k - 1] = -largest;
            // One term for each bit of the number of equal products.
            let powers = (0..22).filter(|i| ((k - 2) >> i) & 1 == 1);
            let left: Vec<f64> = powers.map(|i| ldexp_f64(-x, i)).collect();
            let sum = exact_dot_f64(&left, &vec![largest; left.len()]);
            for want in [sum, -sum] {
                let mut out = [0.0];
                gemm_exact_residual(&a, &b, &[0.0], 1, k, 1, &mut out).unwrap();
                assert_eq!(out, [want], "{k} products");
                a.iter_mut().for_each(|x| *x = -*x);
            }
        }
    }

    #[test]
    fn sums_match_a_carry_for_every_product() {
        let mut next = random(0x40ac_397a_86de_f9c1);
        for used in [1, 2, 5, STARTS] {
            let words = |sums: &[i128]| -> Vec<u64> { carried(&mut sums.to_vec()).collect() };
            let mut direct = vec![0; used + TOP];
            let mut eighths = vec![[[0; 2]; 8]; used];
            let mut from_eighths = vec![0; used + TOP];
            let mut whole = from_eighths.clone();
            for _ in 0..20 {
                for turn in (0..257).map(|i| i % 2) {
                    let (x, y) = (next() as i64 >> 11, next() as i64 >> 11);
                    let at = next() as usize % (64 * used);
                    add_term(&mut direct, -i128::from(x) * i128::from(y), at);
                    subtract_whole(&mut eighths[at / 64][at / 8 % 8][turn], x, y, at);
                    subtract_cut(whole[at / 64..].first_chunk_mut().unwrap(), x, y, at);
                }
                add_eighths(&mut eighths, &mut from_eighths);
                assert!(eighths.iter().flatten().flatten().all(|&x| x == 0));
                assert_eq!(words(&from_eighths), direct, "{used} words");
                assert_eq!(words(&whole), direct, "{used} words");
            }
            assert_eq!(carried(&mut whole).count(), used + TOP);
            assert!(whole.iter().all(|&x| x == 0));
        }
    }

    #[test]
    fn signed_words_round_like_their_magnitude() {
        let check = |words: &[u64], exp: i32| {
            let negative = words[words.len() - 1] >> 63 == 1;
            let mut magnitude = words.to_vec();
            let mut carry = true;
            for word in magnitude.iter_mut().filter(|_| negative) {
                (*word, carry) = (!*word).overflowing_add(u64::from(carry));
            }
            let want = round_dyadic_limbs(&magnitude, exp, negative);
            let got = round_words(words.iter().copied(), exp);
            assert_eq!(got.to_bits(), want.to_bits(), "{words:x?} times 2^{exp}");
        };
        let mut next = random(0x94d0_49bb_1331_11eb);
        for len in 1..7 {
            // Normal and subnormal numbers, and some that overflow.
            for exp in [0, -1074 - 32 * len as i32, 1024 - 32 * len as i32] {
                for _ in 0..2000 {
                    // Words that give ties and carries through several words are frequent.
                    let mut word = || match next() % 6 {
                        0 | 1 => 0,
                        2 => u64::MAX,
                        3 => 1 << (next() % 64),
                        4 => u64::MAX << (next() % 64),
                        _ => next(),
                    };
                    let words: Vec<u64> = (0..len).map(|_| word()).collect();
                    check(&words, exp);
                }
                for bit in 0..64 * len {
                    let mut words = vec![0; len];
                    words[bit / 64] = 1 << (bit % 64);
                    check(&words, exp);
                    words[bit / 64..].fill(u64::MAX);
                    words[bit / 64] <<= bit % 64;
                    check(&words, exp);
                }
            }
        }
    }

    #[test]
    fn packed_rows_have_the_nonzero_entries_in_order() {
        let mut next = random(0x9e37_79b9_7f4a_7c15);
        for n in [1, 2, 3, 5, 7, 8, 21, 32, 33, 63, 64, 65, 200] {
            // The last one has enough entries for several threads.
            for k in [1, 9, 300] {
                let b = operand(&mut next, k * n, (53, 0, 9), 20);
                let tile = Tile {
                    a: &[],
                    b: &b,
                    c: None,
                    k,
                    n,
                    flip: 0,
                    statistics: &Statistics {
                        few: false,
                        one: [Group::EMPTY; 2],
                        many: Vec::new(),
                        bounds: Bounds::default(),
                        pairs: 0,
                    },
                    packed: true,
                    lattice: (0, 0),
                    ns: 0.0,
                };
                let mut rows = vec![Group::EMPTY; k.div_ceil(4)];
                rows_of_b(&b, n, &mut rows);
                let nonzero = b.iter().enumerate().filter(|(_, y)| **y != 0.0);
                let want: Vec<_> = nonzero.map(|(at, y)| (at as u64, y.to_bits())).collect();
                let packed = tile.packed(&rows, |t, j, y| ((t * n + j) as u64, y.to_bits()));
                assert_eq!(packed.values, want, "{k}x{n}");
                for t in 0..k {
                    let is_in_row = |(at, _): &(u64, u64)| *at as usize / n == t;
                    assert!(packed.row(t).iter().all(is_in_row));
                    let count = b[t * n..][..n].iter().filter(|y| **y != 0.0).count();
                    assert_eq!(packed.row(t).len(), count);
                }
            }
        }
    }

    #[test]
    fn products_of_aligned_entries_are_exact() {
        let tiny = f64::from_bits(1);
        // 63 bits from the highest bit of the largest entry to the lowest bit of the smallest one
        // fit in one integer, and 64 do not.
        let full = 1.0 + f64::EPSILON;
        let [at_63, at_64] = [10, 11].map(|exponent| -ldexp_f64(full, exponent));
        // Times 3 this takes a lattice of 126 bits.
        let longest = ldexp_f64(full, 71);
        let far = ldexp_f64(full, 60);
        let cases: [(&[f64], &[f64], usize, bool); 9] = [
            // Full mantissas next to values with trailing zeros.
            (&[1.75, -0.1, 16.0], &[-3.0, 0.7], 1, true),
            // Subnormal numbers, a zero, and the smallest normal number have no scale.
            (
                &[5.0 * tiny, 0.0, -f64::MIN_POSITIVE],
                &[-1.0, 2.0],
                1,
                false,
            ),
            // A column of A and a row of B with nothing but zeros.
            (&[1.75, -0.1, 0.0, 3.0], &[-3.0, 0.7, 2.0, -0.0], 4, true),
            (&[full, at_63], &[full, 0.0], 1, true),
            (&[full, at_64], &[full, -5.0], 1, false),
            (&[full, -5.0], &[0.0, full, at_64], 1, false),
            (&[full, longest], &[-3.0], 1, false),
            (&[3.0], &[longest, full, 0.0], 1, false),
            // The first index has the long integer in A, and the second one has it in B.
            (&[full, -3.0, far, 1.0], &[5.0, -1.0, far, full], 2, false),
        ];
        for (a, b, k, all_short) in cases {
            let n = b.len() / k;
            let statistics = Statistics::with((a, b), (k, n), false).unwrap();
            let (base, bits) = statistics.lattice();
            assert!(bits <= 126, "{a:?} {b:?} {bits}");
            let (columns_a, rows_b) = statistics.groups();
            let mut to_a = vec![[0.0; 4]; columns_a.len()];
            let mut to_b = to_a.clone();
            let low = statistics.bounds.bottom;
            let short = !statistics.bounds.tiny
                && scan::scales(columns_a, rows_b, low, &mut to_a, &mut to_b);
            assert_eq!(short, all_short, "{a:?} {b:?}");
            let sets = scan::fields(columns_a).zip(scan::fields(rows_b));
            for (t, (column, row)) in sets.take(k).enumerate() {
                let (unit_a, unit_b) = units(column, row, base);
                let entries_a = a.iter().skip(t).step_by(k);
                for (&x, &y) in entries_a.flat_map(|x| b[t * n..][..n].iter().map(move |y| (x, y)))
                {
                    let (u, v) = (decode(x), decode(y));
                    let want = i128::from(u.mant) * i128::from(v.mant);
                    // Both sides in the smaller one of their units.
                    let exp = u.field + v.field - 2150;
                    let low = base.min(exp);
                    let check = |got: i128| {
                        let same = want == 0 || got << (base - low) == want << (exp - low);
                        assert!(same && (want != 0 || got == 0), "{x:e} times {y:e}");
                    };
                    check(aligned(x, unit_a).times(aligned(y, unit_b)));
                    if short {
                        let (scale_a, scale_b) = (to_a[t / 4][t % 4], to_b[t / 4][t % 4]);
                        check(i64::new(x, scale_a).times(i64::new(y, scale_b)));
                    }
                }
            }
        }
    }

    #[test]
    fn entries_that_are_not_finite_are_refused() {
        // Few outputs, less and more than four columns of A and rows of B, a single inner index,
        // and enough inner indices to look for those without products.
        for (m, k, n) in [
            (1, 3, 1),
            (6, 3, 5),
            (9, 6, 3),
            (3, 1, 4),
            (2, 40, 3),
            (2, 40, 9),
        ] {
            for value in [0.0, 1.0] {
                let operands = [vec![value; m * k], vec![value; k * n], vec![value; m * n]];
                let special = [f64::INFINITY, f64::NEG_INFINITY, f64::NAN, -f64::NAN];
                for (bad, x) in (0..3).flat_map(|bad| special.map(|x| (bad, x))) {
                    for at in 0..operands[bad].len() {
                        let mut operands = operands.clone();
                        operands[bad][at] = x;
                        let [a, b, c] = &operands;
                        for engine in ENGINES {
                            let mut out = vec![7.0; m * n];
                            let result =
                                gemm_exact_residual_engine(a, b, c, m, k, n, &mut out, engine);
                            assert_eq!(result, Err(DenseResidualError::NonFinite));
                            assert_eq!(out, vec![7.0; m * n]);
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn an_output_without_products_takes_less_time() {
        let sizes = [256, 16, 256];
        let [m, k, n] = sizes.map(|size| size as f64);
        let reached = |products| super::reached_share(sizes, products);
        assert_eq!((reached(0.0), reached(m * k * n)), (0.0, 1.0));
        assert!((reached(m * k * n / 2.0) - (1.0 - 0.5_f64.powi(16))).abs() < 1e-12);
        // Nothing divides by zero.
        assert_eq!(super::reached_share([0, 0, 0], 0.0), 0.0);
        for narrow in [true, false] {
            let expected = |products| Expected::new(sizes, products, m * k, narrow);
            let of_c = |products| expected(products).least_with_c() - expected(products).least();
            assert!(expected(1e3).common < 0.6 * expected(m * k * n).common);
            // An entry of `C` that meets no products is the output.
            assert!(of_c(0.0) == 0.0 && of_c(1e3) > 0.0 && of_c(1e3) < 0.1 * of_c(m * k * n));
        }
    }

    #[test]
    fn auto_takes_the_packed_engine_for_few_products() {
        let (entries, products) = (96.0 * 768.0, 96.0 * 768.0 * 96.0);
        for narrow in [true, false] {
            // The packed engine takes this fraction of the time for the products.
            let fraction = |share: f64| {
                let live = (share * share * products, share * entries);
                let expected = Expected::new([96, 768, 96], live.0, live.1, narrow);
                expected.packed / expected.dense
            };
            assert!(fraction(1.0) > 1.0);
            // `DeferredDense` leaves this to the packed engine as well.
            assert!(fraction(0.5) < 0.7);
        }
    }

    #[test]
    fn gemm_exact_residual_colmajor_is_bit_identical_to_rowmajor() {
        let (m, k, n) = (5usize, 11usize, 4usize);
        let mut a_rm = vec![0.0; m * k];
        let mut b_rm = vec![0.0; k * n];
        let mut c_rm = vec![0.0; m * n];
        for i in 0..m {
            for t in 0..k {
                a_rm[i * k + t] = ((i * 7 + t * 3 + 1) as f64) * 0.125;
            }
        }
        for t in 0..k {
            for j in 0..n {
                b_rm[t * n + j] = (((t as isize) * 5 - (j as isize) * 2) as f64) * 0.25;
            }
        }
        for i in 0..m {
            for j in 0..n {
                let mut s = 0.0;
                for t in 0..k {
                    s += a_rm[i * k + t] * b_rm[t * n + j];
                }
                c_rm[i * n + j] = s + 1.0e-12 * ((i + j + 1) as f64);
            }
        }
        let mut a_cm = vec![0.0; m * k];
        let mut b_cm = vec![0.0; k * n];
        let mut c_cm = vec![0.0; m * n];
        for i in 0..m {
            for t in 0..k {
                a_cm[t * m + i] = a_rm[i * k + t];
            }
        }
        for t in 0..k {
            for j in 0..n {
                b_cm[j * k + t] = b_rm[t * n + j];
            }
        }
        for i in 0..m {
            for j in 0..n {
                c_cm[j * m + i] = c_rm[i * n + j];
            }
        }
        let mut out_rm = vec![0.0; m * n];
        let mut out_cm = vec![0.0; m * n];
        gemm_exact_residual(&a_rm, &b_rm, &c_rm, m, k, n, &mut out_rm).unwrap();
        gemm_exact_residual_colmajor(&a_cm, &b_cm, &c_cm, m, k, n, &mut out_cm).unwrap();
        for i in 0..m {
            for j in 0..n {
                assert_eq!(
                    out_cm[j * m + i].to_bits(),
                    out_rm[i * n + j].to_bits(),
                    "colmajor residual mismatch at ({i},{j})"
                );
            }
        }
    }
}
