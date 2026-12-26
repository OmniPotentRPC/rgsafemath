// MIT License
// Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>

//! Exact sums of numbers and of products, which are rounded only once.
//!
//! A finite term is an integer times `2^-UNIT`, and [`Exact`] has space for the sum of any terms.
//! Vectors turn the terms of a [`Window`] into integers with the unit that suits the largest one.
//! The smaller ones can lose bits then, which gives a bound for the error of the sum. If the bound
//! leaves a choice for the last bit of the result, all terms are added again without vectors. So
//! the result is always the exact sum, rounded once.

use super::Binary128;
use super::scalar::{self, BIAS, RoundMode, SIGN, TOP};
use super::u256::widening_mul;
use super::vector::{Halves, split};
use super::words::{Isa, Job, Word, Words, each, load_first};
use crate::shared::for_rows_on;
use alloc::vec;

/// The last bit of all sums has the weight `2^-UNIT`. It is that of the product of the two
/// smallest numbers.
const UNIT: i32 = 2 * (BIAS + 111);

/// Limbs of integers have so many bits. Then the sum of two limbs is still a factor for
/// [`Words::add_product`].
pub(super) const LIMB_BITS: u32 = 51;
/// The bits of a limb.
pub(super) const LIMB: u64 = (1 << LIMB_BITS) - 1;
/// So many times a number can be halved before it loses bits in [`place`].
pub(super) const SPREAD: u64 = 38;

/// The terms of a sum. `N` words hold the magnitude of a term.
pub(super) trait Terms<const N: usize>: Copy + Sync {
    fn len(self) -> usize;
    /// The terms from `start` to `end`.
    fn part(self, start: usize, end: usize) -> Self;
    /// The two factors of a term.
    fn factors(self, i: usize) -> (Binary128, Binary128);
    /// The magnitude of a finite term over `2^(bit - UNIT)`, its lowest word first, and `bit`.
    fn magnitude(self, i: usize) -> ([u64; N], usize);
    /// The sum of at most [`TERMS`] terms, unless a factor is infinite or a NaN.
    fn window(self, isa: Isa) -> Option<Window>;
}

/// The terms are numbers.
#[derive(Clone, Copy)]
pub(super) struct Numbers<'a>(pub(super) &'a [Binary128]);

/// The terms are products of numbers from two slices with the same length.
#[derive(Clone, Copy)]
pub(super) struct Products<'a>(pub(super) &'a [Binary128], pub(super) &'a [Binary128]);

impl Terms<2> for Numbers<'_> {
    #[inline(always)]
    fn len(self) -> usize {
        self.0.len()
    }
    fn part(self, start: usize, end: usize) -> Self {
        Self(&self.0[start..end])
    }
    #[inline(always)]
    fn factors(self, i: usize) -> (Binary128, Binary128) {
        (self.0[i], Binary128::ONE)
    }
    #[inline(always)]
    fn magnitude(self, i: usize) -> ([u64; 2], usize) {
        let (exp, sig) = scalar::split(self.0[i]);
        let bit = exp - BIAS - 112 + UNIT;
        ([sig as u64, (sig >> 64) as u64], bit as usize)
    }
    fn window(self, isa: Isa) -> Option<Window> {
        isa.run(self)
    }
}

impl Terms<4> for Products<'_> {
    #[inline(always)]
    fn len(self) -> usize {
        self.0.len()
    }
    fn part(self, start: usize, end: usize) -> Self {
        Self(&self.0[start..end], &self.1[start..end])
    }
    #[inline(always)]
    fn factors(self, i: usize) -> (Binary128, Binary128) {
        (self.0[i], self.1[i])
    }
    #[inline(always)]
    fn magnitude(self, i: usize) -> ([u64; 4], usize) {
        let ((exp_x, x), (exp_y, y)) = (scalar::split(self.0[i]), scalar::split(self.1[i]));
        let product = widening_mul(x, y);
        let words = [
            product.lo as u64,
            (product.lo >> 64) as u64,
            product.hi as u64,
            (product.hi >> 64) as u64,
        ];
        (words, (exp_x + exp_y - 2) as usize)
    }
    fn window(self, isa: Isa) -> Option<Window> {
        isa.run(self)
    }
}

/// The correctly rounded sum, computed by at most `threads` threads.
pub(super) fn sum<const N: usize>(
    terms: impl Terms<N>,
    isa: Isa,
    mode: RoundMode,
    threads: usize,
) -> Binary128 {
    let sum = if terms.len() <= TERMS {
        short(terms, isa, mode)
    } else {
        long(terms, isa, mode, threads)
    };
    // Only a sum with vectors can leave a choice.
    sum.unwrap_or_else(|| self::sum(terms, Isa::Plain, mode, threads))
}

/// The sum of terms whose exact sum is zero. It is only negative if all of them are.
pub(super) fn zero<const N: usize>(terms: impl Terms<N>) -> Binary128 {
    let is_minus = |i| {
        let (x, y) = terms.factors(i);
        (x.is_zero() || y.is_zero()) && (x.hi ^ y.hi) & SIGN != 0
    };
    if terms.len() > 0 && (0..terms.len()).all(is_minus) {
        Binary128::NEG_ZERO
    } else {
        Binary128::ZERO
    }
}

/// The sum if a factor is infinite or a NaN. The first NaN counts, among the terms and the sums of
/// the terms up to each one.
#[cold]
fn special<const N: usize>(terms: impl Terms<N>) -> Binary128 {
    let mut sum = Binary128::ZERO;
    for i in 0..terms.len() {
        let (x, y) = terms.factors(i);
        if is_special(x) || is_special(y) {
            let term = scalar::mul(x, y, RoundMode::NearestEven);
            if term.is_nan() {
                return term;
            }
            if sum.is_infinite() && sum != term {
                return Binary128::NAN;
            }
            sum = term;
        }
    }
    sum
}

fn is_special(x: Binary128) -> bool {
    x.hi & TOP == TOP
}

/// The first and the last bit at which terms other than zero start. There are none if a factor is
/// infinite or a NaN.
#[inline(always)]
fn starts<const N: usize>(terms: impl Terms<N>) -> Option<(usize, usize)> {
    let (mut first, mut last, mut special) = (usize::MAX, 0, false);
    for i in 0..terms.len() {
        let (x, y) = terms.factors(i);
        special |= is_special(x) | is_special(y);
        if !(x.is_zero() | y.is_zero()) {
            let (_, bit) = terms.magnitude(i);
            first = first.min(bit);
            last = last.max(bit);
        }
    }
    (!special).then_some((first.min(last), last))
}

/// [`sum`] of at most [`TERMS`] terms, if there is no choice.
fn short<const N: usize>(terms: impl Terms<N>, isa: Isa, mode: RoundMode) -> Option<Binary128> {
    if isa != Isa::Plain {
        let Some(window) = terms.window(isa) else {
            return Some(special(terms));
        };
        let (sign, mut words) = window.magnitude();
        return finish(terms, sign, &mut words, window.bit, window.error, mode);
    }
    let Some((first, last)) = starts(terms) else {
        return Some(special(terms));
    };
    // Most sums need few words.
    const FEW: usize = 12;
    if last - first < 64 * (FEW - 6) {
        exactly::<FEW, N>(terms, first, last, mode)
    } else {
        exactly::<ALL, N>(terms, first, last, mode)
    }
}

/// [`sum`] of finite terms that start between `first` and `last`.
fn exactly<const WORDS: usize, const N: usize>(
    terms: impl Terms<N>,
    first: usize,
    last: usize,
    mode: RoundMode,
) -> Option<Binary128> {
    let mut sum = Exact::<WORDS>::new();
    let base = if WORDS == ALL { 0 } else { first };
    sum.add_all(terms, first, last, base);
    let (sign, words) = sum.total();
    finish(terms, sign, words, base, None, mode)
}

/// [`sum`] of many terms, if there is no choice.
fn long<const N: usize>(
    terms: impl Terms<N>,
    isa: Isa,
    mode: RoundMode,
    threads: usize,
) -> Option<Binary128> {
    let size = terms.len().div_ceil(threads).next_multiple_of(TERMS);
    let mut parts = vec![Part::new(); terms.len().div_ceil(size)];
    let add = |_: &mut (), i: usize, part: &mut [Part]| {
        let end = terms.len().min((i + 1) * size);
        part[0].add(terms.part(i * size, end), isa);
    };
    for_rows_on(threads, &mut parts, 1, || (), add);
    let (all, others) = parts.split_first_mut()?;
    for part in others {
        all.merge(part);
    }
    if all.special {
        return Some(special(terms));
    }
    let windows = terms.len().div_ceil(TERMS);
    let error = all.error.map(|bit| bit + log2(windows));
    let (sign, words) = all.sum.total();
    finish(terms, sign, words, 0, error, mode)
}

/// The smallest `n` for which `2^n` is at least `x`.
pub(super) fn log2(x: usize) -> usize {
    x.next_power_of_two().trailing_zeros() as usize
}

/// The sum of some terms.
#[derive(Clone)]
struct Part {
    sum: Exact<ALL>,
    /// The errors of all windows are below two to this power, if there are any.
    error: Option<usize>,
    /// Whether a factor is infinite or a NaN.
    special: bool,
}

impl Part {
    fn new() -> Self {
        Self {
            sum: Exact::new(),
            error: None,
            special: false,
        }
    }

    fn add<const N: usize>(&mut self, terms: impl Terms<N>, isa: Isa) {
        for start in (0..terms.len()).step_by(TERMS) {
            let terms = terms.part(start, terms.len().min(start + TERMS));
            if isa == Isa::Plain {
                let Some((first, last)) = starts(terms) else {
                    self.special = true;
                    return;
                };
                self.sum.add_all(terms, first, last, 0);
            } else {
                let Some(window) = terms.window(isa) else {
                    self.special = true;
                    return;
                };
                let (sign, words) = window.magnitude();
                self.sum.cover(window.bit, window.bit);
                self.sum.add(sign, window.bit, words);
                self.error = self.error.max(window.error.map(|bit| bit + window.bit));
            }
        }
    }

    fn merge(&mut self, other: &Self) {
        self.sum.merge(&other.sum);
        self.error = self.error.max(other.error);
        self.special |= other.special;
    }
}

/// Products are below `2^65756`, and `2^59` of them do not fit in memory.
const ALL: usize = 1030;

/// An exact sum. The positive terms have one integer, and the negative ones have another one. So
/// a carry rarely gets far. The lowest words come first.
#[derive(Clone)]
struct Exact<const WORDS: usize> {
    sums: [[u64; WORDS]; 2],
    /// Words outside of this range are zero.
    first: usize,
    end: usize,
}

impl<const WORDS: usize> Exact<WORDS> {
    fn new() -> Self {
        Self {
            sums: [[0; WORDS]; 2],
            first: WORDS,
            end: 0,
        }
    }

    /// Prepares for terms that start between two bits and have at most six words.
    fn cover(&mut self, first: usize, last: usize) {
        self.first = self.first.min(first / 64);
        self.end = self.end.max((last / 64 + 8).min(WORDS));
    }

    /// Adds `x 2^bit`, or subtracts it if `sign` is not zero.
    #[inline(always)]
    fn add<const N: usize>(&mut self, sign: u64, bit: usize, x: [u64; N]) {
        let words = &mut self.sums[usize::from(sign != 0)][bit / 64..];
        let (words, above) = words.split_at_mut(N + 1);
        let bits = bit % 64;
        let (mut below, mut carry) = (0, false);
        for i in 0..=N {
            let x = if i < N { x[i] } else { 0 };
            let shifted = (((u128::from(x) << 64) | u128::from(below)) << bits) >> 64;
            let (sum, first) = words[i].overflowing_add(shifted as u64);
            let (sum, second) = sum.overflowing_add(u64::from(carry));
            (words[i], carry) = (sum, first | second);
            below = x;
        }
        if carry {
            step(above, 0, u64::overflowing_add);
        }
    }

    /// Adds finite terms over `2^base`. Those that are not zero start between `first` and `last`.
    #[inline(always)]
    fn add_all<const N: usize>(
        &mut self,
        terms: impl Terms<N>,
        first: usize,
        last: usize,
        base: usize,
    ) {
        self.cover(first - base, last - base);
        for i in 0..terms.len() {
            let (x, y) = terms.factors(i);
            let (magnitude, bit) = terms.magnitude(i);
            self.add(
                (x.hi ^ y.hi) & SIGN,
                bit.clamp(first, last) - base,
                magnitude,
            );
        }
    }

    fn merge(&mut self, other: &Self) {
        if other.first >= other.end {
            return;
        }
        self.first = self.first.min(other.first);
        self.end = self.end.max(other.end);
        for (sum, other_sum) in self.sums.iter_mut().zip(&other.sums) {
            let mut carry = false;
            for i in other.first..WORDS {
                if i >= other.end && !carry {
                    break;
                }
                let (word, first) = sum[i].overflowing_add(other_sum[i]);
                let (word, second) = word.overflowing_add(u64::from(carry));
                (sum[i], carry) = (word, first | second);
            }
        }
    }

    /// The sign and the magnitude of the sum. The last word is zero.
    fn total(&mut self) -> (u64, &mut [u64]) {
        let [plus, minus] = &mut self.sums;
        let range = self.first.min(self.end)..self.end;
        let Some(top) = range.clone().rfind(|&i| plus[i] != minus[i]) else {
            return (0, &mut plus[..0]);
        };
        let (sign, large, small) = if plus[top] > minus[top] {
            (0, plus, minus)
        } else {
            (SIGN, minus, plus)
        };
        let mut borrow = false;
        for i in range.start..=top {
            let (word, first) = large[i].overflowing_sub(small[i]);
            let (word, second) = word.overflowing_sub(u64::from(borrow));
            (large[i], borrow) = (word, first | second);
        }
        // No sum of terms reaches the last word.
        large[top + 1] = 0;
        (sign, &mut large[..top + 2])
    }
}

/// `words 2^(bit - UNIT)` with the given sign, rounded, unless all words are zero.
fn rounded(sign: u64, words: &[u64], bit: usize, mode: RoundMode) -> Option<Binary128> {
    let top = words.iter().rposition(|&word| word != 0)?;
    let word = |down: usize| top.checked_sub(down).map_or(0, |i| words[i]);
    let zeros = words[top].leading_zeros();
    let highest = (u128::from(word(0)) << 64) | u128::from(word(1));
    let next = u128::from(word(2)) << zeros;
    let lost = next as u64 != 0 || words[..top.saturating_sub(2)].iter().any(|&word| word != 0);
    let sig = (highest << zeros) | (next >> 64) | u128::from(lost);
    let lead = (64 * top + bit) as i32 + 63 - zeros as i32;
    Some(scalar::round(sign, lead - UNIT + BIAS, sig, mode))
}

/// The sum of the terms from [`rounded`]. If the words have an error, it is below `2^error`, and
/// there is no result unless all such numbers round to the same one.
fn finish<const N: usize>(
    terms: impl Terms<N>,
    sign: u64,
    words: &mut [u64],
    bit: usize,
    error: Option<usize>,
    mode: RoundMode,
) -> Option<Binary128> {
    let Some(error) = error else {
        return rounded(sign, words, bit, mode).or_else(|| Some(zero(terms)));
    };
    if error / 64 + 1 >= words.len() || step(words, error, u64::overflowing_sub) {
        return None;
    }
    let least = rounded(sign, words, bit, mode)?;
    step(words, error + 1, u64::overflowing_add);
    (rounded(sign, words, bit, mode) == Some(least)).then_some(least)
}

/// Adds or subtracts `2^bit`. Tells whether the last word overflows.
fn step(words: &mut [u64], bit: usize, change: impl Fn(u64, u64) -> (u64, bool)) -> bool {
    let mut by = 1 << (bit % 64);
    for word in &mut words[bit / 64..] {
        let (new, carry) = change(*word, by);
        *word = new;
        if !carry {
            return false;
        }
        by = 1;
    }
    true
}

/// The most terms in a [`Window`].
const TERMS: usize = 256;

/// The sum of `words[i] 2^(51 i + bit - UNIT)`.
pub(super) struct Window {
    words: [i64; 6],
    bit: usize,
    /// If terms have lost bits, the error of the words is below `2^error`.
    error: Option<usize>,
}

impl Window {
    /// The sign and the magnitude of the sum of `words[i] 2^(51 i)`. The last word is zero.
    fn magnitude(&self) -> (u64, [u64; 6]) {
        let mut sums = [0_i128; 6];
        for (i, &word) in self.words.iter().enumerate() {
            let bit = LIMB_BITS as usize * i;
            let shifted = i128::from(word) << (bit % 64);
            sums[bit / 64] += i128::from(shifted as u64);
            sums[bit / 64 + 1] += shifted >> 64;
        }
        let mut words = [0; 6];
        let mut rest = 0;
        for (word, sum) in words.iter_mut().zip(sums) {
            rest += sum;
            *word = rest as u64;
            rest >>= 64;
        }
        if rest >= 0 {
            return (0, words);
        }
        let mut carry = true;
        for word in &mut words {
            (*word, carry) = (!*word).overflowing_add(u64::from(carry));
        }
        (SIGN, words)
    }
}

/// `sig 2^SPREAD / 2^down` without its fraction, in limbs, the lowest one first. The mask has the
/// lanes in which that can lose bits.
#[inline(always)]
pub(super) fn place<W: Words>((low, high): Halves<W>, down: W) -> ([W; 3], W::Mask) {
    let limb = W::splat(LIMB);
    let spread = W::splat(SPREAD);
    let far = spread.lt(down);
    let by = down + W::splat(13);
    let first = low.left_by(spread - down);
    let last = high.right_by(down);
    if W::bits(far) == 0 {
        let middle = low.funnel_right_by(high, by);
        return ([first & limb, middle & limb, last], far);
    }
    // Shifts by 64 and more, also by negative numbers, give zero.
    let (first_end, middle_end) = (W::splat(102), W::splat(51));
    let first = first
        | low.right_by(down - spread)
        | high.left_by(first_end - down)
        | high.right_by(down - first_end);
    let middle =
        low.right_by(by) | high.left_by(middle_end - down) | high.right_by(down - middle_end);
    ([first & limb, middle & limb, last], far)
}

/// Three limbs, and the sums of two of them. The products of such factors give that of two
/// integers.
#[inline(always)]
pub(super) fn with_sums<W: Words>([x0, x1, x2]: [W; 3]) -> [W; 6] {
    [x0, x1, x2, x0 + x1, x0 + x2, x1 + x2]
}

/// Adds the product of two integers, given by [`with_sums`], to a sum that [`fold`] can read.
#[inline(always)]
fn multiply<W: Words>(sums: &mut [(W, W); 6], x: [W; 6], y: [W; 6]) {
    for i in 0..6 {
        sums[i] = W::add_product(sums[i], x[i], y[i]);
    }
}

/// The sum of at most 256 products in signed words with the weights `2^(51 i)`.
#[inline(always)]
pub(super) fn fold<W: Words>(mut sums: [(W, W); 6]) -> [W; 6] {
    for sum in &mut sums {
        *sum = W::parts(*sum);
    }
    // The product of two sums of limbs is that of both limbs with themselves and with each other.
    let [p0, p1, p2, s01, s02, s12] = sums;
    let c1 = (s01.0 - p0.0 - p1.0, s01.1 - p0.1 - p1.1);
    let c2 = (s02.0 - p0.0 - p2.0 + p1.0, s02.1 - p0.1 - p2.1 + p1.1);
    let c3 = (s12.0 - p1.0 - p2.0, s12.1 - p1.1 - p2.1);
    [
        p0.0,
        p0.1 + c1.0,
        c1.1 + c2.0,
        c2.1 + c3.0,
        c3.1 + p2.0,
        p2.1,
    ]
}

/// The largest word of a vector.
#[inline(always)]
pub(super) fn largest<W: Words>(x: W) -> u64 {
    each(x).into_iter().fold(0, u64::max)
}

/// The sum of the words of a vector.
#[inline(always)]
pub(super) fn total<W: Words>(x: W) -> u64 {
    each(x).into_iter().fold(0, u64::wrapping_add)
}

impl Job for Numbers<'_> {
    type Out = Option<Window>;

    fn plain(self) -> Option<Window> {
        self.run::<Word>()
    }

    #[inline(always)]
    fn run<W: Words>(self) -> Option<Window> {
        let numbers = self.0;
        let (zero, limb) = (W::splat(0), W::splat(LIMB));
        let mut most = zero;
        for start in (0..numbers.len()).step_by(W::LANES) {
            let (_, high) = load_first::<W>(&numbers[start..]);
            most = most.max(high & W::splat(!SIGN));
        }
        let most = largest(most);
        if most >= TOP {
            return None;
        }
        let most = (most >> 48).saturating_sub(1);

        // `2^153 - 1 - x` has the limbs `LIMB - x[i]`, and stands for `-x`.
        let (mut sums, mut turned) = ([zero; 3], zero);
        let mut lossy = zero.lt(zero);
        for start in (0..numbers.len()).step_by(W::LANES) {
            let (low, high) = load_first::<W>(&numbers[start..]);
            let (field, sig) = split(low, high & W::splat(!SIGN));
            let (limbs, far) = place(sig, W::splat(most) - field);
            if W::bits(far) != 0 {
                lossy = W::either(lossy, W::both(far, zero.lt(sig.0 | sig.1)));
            }
            let minus = high.signed_right(63) & limb;
            for i in 0..3 {
                sums[i] = sums[i] + (limbs[i] ^ minus);
            }
            turned = turned + (minus & W::splat(1));
        }
        let turned = total(turned) as i64;
        let mut words = [0; 6];
        for i in 0..3 {
            words[i] = total(sums[i]) as i64;
        }
        words[0] += turned;
        words[3] -= turned;
        Some(Window {
            words,
            bit: most as usize + (UNIT - BIAS - 111) as usize - SPREAD as usize,
            error: (W::bits(lossy) != 0).then_some(log2(numbers.len())),
        })
    }
}

impl Job for Products<'_> {
    type Out = Option<Window>;

    fn plain(self) -> Option<Window> {
        self.run::<Word>()
    }

    #[inline(always)]
    fn run<W: Words>(self) -> Option<Window> {
        let Self(x, y) = self;
        let (zero, limb) = (W::splat(0), W::splat(LIMB));
        let magnitude = W::splat(!SIGN);
        let (mut most, mut top) = (zero, zero);
        for start in (0..x.len()).step_by(W::LANES) {
            let (x, y) = (load_first::<W>(&x[start..]), load_first::<W>(&y[start..]));
            let (x_field, x_sig) = split(x.0, x.1 & magnitude);
            let (y_field, y_sig) = split(y.0, y.1 & magnitude);
            let none = W::either((x_sig.0 | x_sig.1).is_zero(), (y_sig.0 | y_sig.1).is_zero());
            most = most.max(W::select(none, zero, x_field + y_field));
            top = top.max(x_field).max(y_field);
        }
        if largest(top) == 0x7ffe {
            return None;
        }
        let most = largest(most).max(SPREAD);

        // `2^153 - 1 - x` has the limbs `LIMB - x[i]`, and stands for `-x`.
        let (mut sums, mut turned) = ([(zero, zero); 6], [zero; 3]);
        let mut lossy = zero.lt(zero);
        for start in (0..x.len()).step_by(W::LANES) {
            let (x, y) = (load_first::<W>(&x[start..]), load_first::<W>(&y[start..]));
            let (x_field, x_sig) = split(x.0, x.1 & magnitude);
            let (y_field, y_sig) = split(y.0, y.1 & magnitude);
            let (mut x_limbs, far) = place(x_sig, W::splat(most) - (x_field + y_field));
            if W::bits(far) != 0 {
                let some = W::both(zero.lt(x_sig.0 | x_sig.1), zero.lt(y_sig.0 | y_sig.1));
                lossy = W::either(lossy, W::both(far, some));
            }
            let y_limbs = [
                y_sig.0 & limb,
                y_sig.0.funnel_right(y_sig.1, 51) & limb,
                y_sig.1.right(38),
            ];
            let minus = (x.1 ^ y.1).signed_right(63) & limb;
            for i in 0..3 {
                x_limbs[i] = x_limbs[i] ^ minus;
                turned[i] = turned[i] + (y_limbs[i] & minus);
            }
            multiply(&mut sums, with_sums(x_limbs), with_sums(y_limbs));
        }
        let folded = fold(sums);
        let mut words = [0; 6];
        for i in 0..6 {
            words[i] = total(folded[i]) as i64;
        }
        for i in 0..3 {
            let turned = total(turned[i]) as i64;
            words[i] += turned;
            words[i + 3] -= turned;
        }
        Some(Window {
            words,
            bit: (most - SPREAD) as usize,
            // A bit that `x` loses counts as much as `y`.
            error: (W::bits(lossy) != 0).then_some(113 + log2(x.len())),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::binary128::reference::{self, MODES, cases};
    use crate::lanes::packed::testing::Bits;
    use alloc::vec::Vec;

    fn check(x: &[Binary128], y: &[Binary128]) {
        for mode in MODES {
            let right = reference::dot(x, y, mode);
            for isa in Isa::all() {
                for threads in [1, 3] {
                    let found = sum(Products(x, y), isa, mode, threads);
                    assert_eq!(found, right, "{isa:?} {mode:?} {threads} {x:?} {y:?}");
                }
            }
        }
    }

    fn check_numbers(x: &[Binary128]) {
        let ones = vec![Binary128::ONE; x.len()];
        for mode in MODES {
            let right = reference::dot(x, &ones, mode);
            for isa in Isa::all() {
                for threads in [1, 3] {
                    let found = sum(Numbers(x), isa, mode, threads);
                    assert_eq!(found, right, "{isa:?} {mode:?} {threads} {x:?}");
                }
            }
        }
        check(x, &ones);
        check(&ones, x);
    }

    /// Finite numbers whose sum is hard to round, or cancels.
    fn hard(numbers: &mut reference::Numbers, kind: u64, len: usize) -> Vec<Binary128> {
        let bias = BIAS as u64;
        let power = |field: u64, sign: u64| Binary128::from_bits(0, (sign & SIGN) | (field << 48));
        let mut x = Vec::new();
        for i in 0..len {
            let sign = numbers.0.next();
            let field = match kind {
                0 => bias - 15 + numbers.below(30),
                1 | 2 => bias - 100 + numbers.below(200),
                3 => numbers.below(200),
                4 => 0x7ffe - numbers.below(4),
                _ => bias,
            };
            let number = match (kind, i) {
                // The sum lies next to a tie, and small terms decide.
                (5, 0) => numbers.with_field(bias),
                (5, 1) => power(bias - 113, sign),
                (5, _) => power(bias - 100 - numbers.below(300), sign),
                (6, _) if numbers.below(4) > 0 => power(0, sign),
                (7, _) => numbers.finite(),
                _ => numbers.with_field(field),
            };
            x.push(number);
        }
        // The second half takes the first one away.
        if kind == 2 || numbers.below(8) == 0 {
            for i in len.div_ceil(2)..len {
                x[i] = x[len - 1 - i].neg();
            }
        }
        x
    }

    #[test]
    fn sums_are_exact_and_rounded_once() {
        let mut numbers = reference::Numbers(Bits(0x4d59_5df4_d0f3_3173));
        for case in 0..cases(40_000) {
            let len = match case % 50 {
                0 => 1 + numbers.below(1000) as usize,
                1 => [255, 256, 257, 511, 512, 513][numbers.below(6) as usize],
                _ => numbers.below(24) as usize,
            };
            let kind = numbers.below(8);
            let x = hard(&mut numbers, kind, len);
            check_numbers(&x);
            let kind = numbers.below(8);
            let y = hard(&mut numbers, kind, len);
            check(&x, &y);
        }
    }

    #[test]
    fn a_sum_of_zeros_is_negative_if_all_are() {
        let (plus, minus) = (Binary128::ZERO, Binary128::NEG_ZERO);
        for len in [0, 1, 2, 7, 8, 9, 256, 300] {
            let mut zeros = vec![minus; len];
            check_numbers(&zeros);
            let right = if len > 0 { minus } else { plus };
            assert_eq!(
                sum(Numbers(&zeros), Isa::Plain, RoundMode::NearestEven, 1),
                right
            );
            for i in 0..len {
                zeros[i] = plus;
                check_numbers(&zeros);
                zeros[i] = minus;
            }
        }
        // Terms that cancel leave a positive zero.
        check_numbers(&[Binary128::ONE, Binary128::ONE.neg(), minus]);
    }

    #[test]
    fn the_first_nan_among_terms_and_partial_sums_counts() {
        let expect = |x: &[Binary128], y: &[Binary128], right: Binary128| {
            for isa in Isa::all() {
                for threads in [1, 4] {
                    let found = sum(Products(x, y), isa, RoundMode::NearestEven, threads);
                    assert_eq!(found, right, "{isa:?} {threads} {x:?} {y:?}");
                }
            }
        };
        let mut bits = Bits(0x2545_f491_4f6c_dd1d);
        for len in [3, 8, 9, 256, 257, 700] {
            for _ in 0..cases(1000).max(20) {
                let mut place = || (bits.next() % len as u64) as usize;
                let (plus, mut minus, mut nan) = (place(), place(), place());
                while minus == plus {
                    minus = place();
                }
                while nan == plus || nan == minus {
                    nan = place();
                }
                let (mut x, mut y) = (vec![Binary128::ONE; len], vec![Binary128::TWO; len]);
                x[plus] = Binary128::INFINITY;
                expect(&x, &y, Binary128::INFINITY);
                y[minus] = Binary128::NEG_INFINITY;
                expect(&x, &y, Binary128::NAN);

                x[nan] = Binary128::from_bits(7, TOP);
                y[nan] = Binary128::from_bits(9, TOP);
                let first = scalar::quiet(x[nan]);
                let later = |place| if nan < place { first } else { Binary128::NAN };
                expect(&x, &y, later(plus.max(minus)));
                y[minus] = Binary128::TWO;
                expect(&x, &y, first);
                y[plus] = Binary128::ZERO;
                expect(&x, &y, later(plus));
            }
        }
    }
}
