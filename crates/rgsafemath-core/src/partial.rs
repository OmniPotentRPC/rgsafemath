// MIT License
// Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>

//! Sums whose terms lie in several processes or threads.
//!
//! Each of them adds up its own terms and gets a [`PartialSum`], three numbers: the exact sum of
//! these terms lies within `bound` of `high + low`. Partial sums merge in any order. In the end,
//! both ends of the interval mostly round to the same number. This is the exact sum of all terms,
//! rounded once, as from [`repro_sum`] and [`repro_dot`](crate::repro::repro_dot).
//!
//! The interval leaves the last bit open where the sum is next to the middle of two numbers, or
//! where almost all of it cancels. Then each process gives its exact sum as [`SumDigits`], which
//! are integers. They add up without errors in every order.
//!
//! `high` is the rounded sum, `low` the sum of its rounding errors, and `bound` the sum of the
//! magnitudes of what `low` loses. As long as `low` loses nothing, `high + low` is exact.

use crate::cert::decode_f64;
use crate::environment::in_default;
use crate::exact::round_signed;
use crate::half::{bf16_to_f64, f16_to_f64};
use crate::lanes::packed::{Eight, Four, Job, dispatch};
use crate::lanes::sum::{dot, has_product, per_lane, sum, underflow};
use crate::lanes::{Lanes, two_sum};
use crate::repro::{CANONICAL_NAN_BITS, REPRO_LIMBS, ReproAcc, repro_sum};
use alloc::vec::Vec;

/// What some terms of a sum add up to. The exact sum lies within `bound` of `high + low`, but for
/// the rounding errors of `bound` itself.
///
/// An infinity or a NaN in `high` is the sum itself. Otherwise a bound that is not finite says
/// nothing about the sum, as for terms that are so large that a sum of them can overflow.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PartialSum {
    pub high: f64,
    pub low: f64,
    pub bound: f64,
}

/// A [`PartialSum`] in every lane.
#[derive(Clone, Copy)]
struct Sums<L> {
    high: L,
    low: L,
    bound: L,
}

impl<L: Lanes> Sums<L> {
    /// The sum of the one term `x`.
    #[inline(always)]
    fn new(x: L) -> Self {
        let zero = L::splat(0.0);
        Self {
            high: x,
            low: zero,
            bound: zero,
        }
    }

    #[inline(always)]
    fn add(self, x: L) -> Self {
        let (high, error) = two_sum(self.high, x);
        let (low, lost) = two_sum(self.low, error);
        let bound = self.bound + lost.abs();
        Self { high, low, bound }
    }

    /// This has the same bits as `other.merge(self)`, so that two processes that merge the sums of
    /// each other hold the same result.
    #[inline(always)]
    fn merge(self, other: Self) -> Self {
        let (high, error) = two_sum(self.high, other.high);
        let (low, lost) = two_sum(self.low, other.low);
        let (low, lost_too) = two_sum(low, error);
        let bound = (self.bound + other.bound) + (lost.abs() + lost_too.abs());
        Self { high, low, bound }
    }

    /// Both ends of the interval around the exact sum, rounded.
    #[inline(always)]
    fn ends(self) -> [L; 2] {
        // `low - bound` and `low + bound` are rounded as well, unless the bound is zero.
        let rounding = self.low.abs() * L::splat(2.0 * f64::EPSILON);
        let rounding = rounding.zero_where_below(self.bound, f64::from_bits(1));
        // After 2^32 additions a bound can be too small by 2^-20 of itself.
        let bound = self.bound * L::splat(1.0 + 1.0 / (1 << 18) as f64) + rounding;
        [
            self.high + (self.low - bound),
            self.high + (self.low + bound),
        ]
    }
}

impl Sums<f64> {
    /// See [`PartialSum::rounded`].
    #[inline(always)]
    fn rounded(self) -> Option<f64> {
        if self.high.is_nan() {
            return Some(f64::from_bits(CANONICAL_NAN_BITS));
        }
        if self.high.is_infinite() {
            return Some(self.high);
        }
        let [low, high] = self.ends();
        let negative_zero = self.high == 0.0 && self.high.is_sign_negative();
        (low == high && !negative_zero).then_some(low)
    }
}

impl<E: Eight> Sums<E> {
    #[inline(always)]
    fn load(from: &[PartialSum; 8]) -> Self {
        // Safety: a `PartialSum` is three numbers, in the order of the fields.
        let rows = unsafe { &*core::ptr::from_ref(from).cast() };
        let [high, low, bound] = E::columns(E::load_rows(rows));
        Self { high, low, bound }
    }

    #[inline(always)]
    fn store(self, to: &mut [PartialSum; 8]) {
        // Safety: as in `load`.
        let rows = unsafe { &mut *core::ptr::from_mut(to).cast() };
        E::store_rows(E::packed([self.high, self.low, self.bound]), rows);
    }

    /// The sum over the lanes.
    #[inline(always)]
    fn fold(self) -> PartialSum {
        let ([a, b], [c, d]) = (self.high.halves(), self.low.halves());
        let [e, f] = self.bound.halves();
        let first = Sums {
            high: a,
            low: c,
            bound: e,
        };
        let last = Sums {
            high: b,
            low: d,
            bound: f,
        };
        let Sums { high, low, bound } = first.merge(last);
        let (high, low, bound) = (high.array(), low.array(), bound.array());
        let lane = |k: usize| Sums {
            high: high[k],
            low: low[k],
            bound: bound[k],
        };
        let sum = lane(0).merge(lane(1)).merge(lane(2).merge(lane(3)));
        sum.into()
    }

    /// Writes the exact sums, rounded once. The others become a NaN, and the result tells whether
    /// there are any. [`Sums::rounded`] says more about them.
    #[inline(always)]
    fn round(self, out: &mut [f64; 8]) -> bool {
        let [low, high] = self.ends();
        // Both have the sign bit only for a negative zero. It becomes the NaN with all bits set.
        let negative_zero = self.high.and(self.high.sub_bits((1 << 63) + 1));
        let (sums, differ) = low.agree(high + negative_zero.sar_bits::<63>());
        sums.store(out);
        differ
    }
}

impl From<Sums<f64>> for PartialSum {
    #[inline(always)]
    fn from(Sums { high, low, bound }: Sums<f64>) -> Self {
        Self { high, low, bound }
    }
}

impl From<PartialSum> for Sums<f64> {
    #[inline(always)]
    fn from(PartialSum { high, low, bound }: PartialSum) -> Self {
        Self { high, low, bound }
    }
}

/// Up to this many numbers, [`Few`] adds almost nothing to the time of the reduction that follows.
const FEW: usize = 256;

/// The sum of a few numbers.
///
/// It is exact unless their sizes are very different. The interval of [`sum`] would leave many of
/// these sums open, because a sum of a few numbers often is the middle of two others.
#[derive(Clone, Copy)]
struct Few<'a>(&'a [f64]);

impl Job for Few<'_> {
    type Out = PartialSum;
    #[inline(always)]
    fn run<E: Eight>(self) -> PartialSum {
        // A negative zero changes no number that it is added to.
        let mut sums = Sums::new(E::splat(-0.0));
        let (blocks, rest) = self.0.as_chunks();
        for block in blocks {
            sums = sums.add(E::load(block));
        }
        if !rest.is_empty() {
            let mut last = [-0.0; 8];
            last[..rest.len()].copy_from_slice(rest);
            sums = sums.add(E::load(&last));
        }
        sums.fold()
    }
}

impl PartialSum {
    /// The sum of no terms.
    pub const NONE: Self = Self {
        high: -0.0,
        low: 0.0,
        bound: 0.0,
    };

    /// Sums from here on can overflow when they merge. No machine has so many processes that the
    /// smaller ones can.
    const LARGE: f64 = f64::from_bits((1023 + 960) << 52);

    /// The sum of `xs`.
    pub fn sum(xs: &[f64]) -> Self {
        in_default(|| {
            if xs.len() <= FEW {
                return dispatch(Few(xs)).or_special(|| not_finite(xs));
            }
            let [mut high, low, bound] = sum::<true>(xs).parts(per_lane(xs.len()), 0.0);
            if high == 0.0 && xs.iter().all(|x| x.is_sign_negative()) {
                high = -0.0;
            }
            Self { high, low, bound }.or_special(|| not_finite(xs))
        })
    }

    /// The sum of the products `x[i] * y[i]`.
    ///
    /// # Panics
    /// If the lengths differ.
    pub fn dot(x: &[f64], y: &[f64]) -> Self {
        assert_eq!(x.len(), y.len());
        in_default(|| {
            let n = x.len();
            let [high, low, bound] = dot(x, y).parts(per_lane(n), underflow(n, 0.0));
            if high == 0.0 && !has_product(x, y) {
                let mut pairs = x.iter().zip(y);
                let negative = pairs.all(|(x, y)| x.is_sign_negative() != y.is_sign_negative());
                let high = if negative { -0.0 } else { 0.0 };
                return Self { high, ..Self::NONE };
            }
            Self { high, low, bound }.or_special(|| not_finite_products(x, y))
        })
    }

    /// The sum of the IEEE 754 binary16 numbers with the bits `xs`.
    pub fn sum_f16(xs: &[u16]) -> Self {
        Self::sum_widened(xs, f16_to_f64)
    }

    /// The sum of the bfloat16 numbers with the bits `xs`.
    pub fn sum_bf16(xs: &[u16]) -> Self {
        Self::sum_widened(xs, bf16_to_f64)
    }

    #[inline(always)]
    fn sum_widened(xs: &[u16], widen: impl Fn(u16) -> f64) -> Self {
        let (mut all, mut block) = (Self::NONE, [0.0; FEW]);
        for xs in xs.chunks(FEW) {
            for (x, &bits) in block.iter_mut().zip(xs) {
                *x = widen(bits);
            }
            all = all.merge(Self::sum(&block[..xs.len()]));
        }
        all
    }

    /// Replaces a sum that is not finite, or that is large. `not_finite` is the sum of the terms
    /// that are not finite.
    #[inline(always)]
    fn or_special(self, not_finite: impl FnOnce() -> f64) -> Self {
        if self.high.abs() < Self::LARGE {
            return self;
        }
        let high = not_finite();
        Self {
            high,
            low: 0.0,
            bound: if high == 0.0 { f64::NAN } else { 0.0 },
        }
    }

    /// The sum of the terms of both, with the same bits as `other.merge(self)`.
    #[must_use]
    pub fn merge(self, other: Self) -> Self {
        in_default(|| Sums::from(self).merge(other.into()).into())
    }

    /// The exact sum, rounded once.
    ///
    /// There is none if `bound` leaves the last bit open, and if `high` is a negative zero. That
    /// can be a sum of negative zeros or a sum without terms, which is a positive zero.
    pub fn rounded(self) -> Option<f64> {
        in_default(|| Sums::from(self).rounded())
    }
}

/// The sum of those `xs` that are not finite. It is an infinity, a NaN, or zero without any.
#[cold]
fn not_finite(xs: &[f64]) -> f64 {
    xs.iter().filter(|x| !x.is_finite()).sum()
}

/// [`not_finite`] for the products `x[i] * y[i]` with a factor that is not finite.
#[cold]
fn not_finite_products(x: &[f64], y: &[f64]) -> f64 {
    let pairs = x.iter().zip(y);
    let pairs = pairs.filter(|(x, y)| !(x.is_finite() && y.is_finite()));
    pairs.map(|(x, y)| x * y).sum()
}

struct Merge<'a>(&'a mut [PartialSum], &'a [PartialSum]);

impl Job for Merge<'_> {
    type Out = ();
    #[inline(always)]
    fn run<E: Eight>(self) {
        let ((sums, last), (others, last_others)) = (self.0.as_chunks_mut(), self.1.as_chunks());
        for (sum, other) in sums.iter_mut().zip(others) {
            Sums::<E>::load(sum).merge(Sums::load(other)).store(sum);
        }
        for (sum, &other) in last.iter_mut().zip(last_others) {
            *sum = Sums::from(*sum).merge(other.into()).into();
        }
    }
}

/// Merges each of `others` into the sum at the same place.
///
/// # Panics
/// If the lengths differ.
pub fn merge_partial_sums(sums: &mut [PartialSum], others: &[PartialSum]) {
    assert_eq!(sums.len(), others.len());
    in_default(|| dispatch(Merge(sums, others)));
}

struct Round<'a>(&'a [PartialSum], &'a mut [f64]);

impl Job for Round<'_> {
    type Out = Vec<usize>;
    #[inline(always)]
    fn run<E: Eight>(self) -> Vec<usize> {
        let ((sums, last_sums), (out, last)) = (self.0.as_chunks(), self.1.as_chunks_mut());
        let mut open = Vec::new();
        for (k, (sums, out)) in sums.iter().zip(out).enumerate() {
            if Sums::<E>::load(sums).round(out) {
                round_one_by_one(sums, out, 8 * k, &mut open);
            }
        }
        round_one_by_one(last_sums, last, 8 * sums.len(), &mut open);
        open
    }
}

/// Rounds the sums from place `first` on, and adds the places of those without a result to `open`.
fn round_one_by_one(sums: &[PartialSum], out: &mut [f64], first: usize, open: &mut Vec<usize>) {
    for (k, (&sum, out)) in sums.iter().zip(out).enumerate() {
        let rounded = Sums::from(sum).rounded();
        *out = rounded.unwrap_or(f64::NAN);
        if rounded.is_none() {
            open.push(first + k);
        }
    }
}

/// [`PartialSum::rounded`] for each of `sums`. Returns the places of those that have none, in
/// ascending order. In `out` they are a NaN.
///
/// # Panics
/// If the lengths differ.
pub fn round_partial_sums(sums: &[PartialSum], out: &mut [f64]) -> Vec<usize> {
    assert_eq!(sums.len(), out.len());
    in_default(|| dispatch(Round(sums, out)))
}

struct Columns<'a>(&'a [f64], &'a mut [f64]);

impl Job for Columns<'_> {
    type Out = bool;
    #[inline(always)]
    fn run<E: Eight>(self) -> bool {
        let Self(xs, out) = self;
        let columns = out.len();
        let (blocks, last) = out.as_chunks_mut();
        last.fill(f64::NAN);
        let mut open = !last.is_empty();
        for (k, out) in blocks.iter_mut().enumerate() {
            let mut rows = xs[8 * k..].chunks(columns);
            let Some(first) = rows.next().and_then(|row| row.first_chunk()) else {
                continue;
            };
            let mut sums = Sums::new(E::load(first));
            for row in rows {
                if let Some(x) = row.first_chunk() {
                    sums = sums.add(E::load(x));
                }
            }
            open |= sums.round(out);
        }
        open
    }
}

/// The sum of each column of a matrix, with the bits of [`repro_sum`]. A row has `out.len()`
/// numbers.
///
/// # Panics
/// If the last row is not complete.
pub fn repro_sum_columns(xs: &[f64], out: &mut [f64]) {
    if xs.is_empty() {
        return out.fill(0.0);
    }
    let columns = out.len();
    assert!(columns > 0 && xs.len().is_multiple_of(columns));
    if in_default(|| dispatch(Columns(xs, out))) {
        let mut column = Vec::with_capacity(xs.len() / columns);
        for (k, out) in out.iter_mut().enumerate().filter(|(_, x)| x.is_nan()) {
            column.clear();
            column.extend(xs[k..].iter().step_by(columns));
            *out = repro_sum(&column);
        }
    }
}

/// The digits hold the sum of 2^64 products of two numbers.
const DIGITS: usize = 134;
/// The digit that starts where the lowest bin of a [`ReproAcc`] does.
const FIRST_BIN: usize = 34;
/// The exponent of the lowest digit. That of a product is at least -2148.
const LOWEST: i32 = -1074 - 32 * FIRST_BIN as i32;

/// The exact sum of some terms, as integers.
///
/// The first 134 are digits. Digit `k` counts for `2^(32 k - 2162)`, and all but the last one are
/// from 0 to `2^32 - 1`. The other five are 0 or 1. They tell whether the terms have a NaN, an
/// infinity, a negative infinity, any other number but a negative zero, and a negative zero.
///
/// For the terms of up to 2^31 processes together, add the integers at each place.
#[repr(transparent)]
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct SumDigits(pub [i64; SumDigits::LEN]);

impl SumDigits {
    /// The number of integers.
    pub const LEN: usize = DIGITS + 5;

    /// The sum of `xs`.
    pub fn sum(xs: &[f64]) -> Self {
        let mut acc = ReproAcc::new();
        acc.add_slice(xs);
        let mut all = Self([0; Self::LEN]);
        all.0[FIRST_BIN..][..REPRO_LIMBS].copy_from_slice(&acc.bins);
        for (k, seen) in all.0[DIGITS..].iter_mut().enumerate() {
            // The flags of an accumulator have the same order.
            *seen = i64::from((acc.flags >> k) & 1);
        }
        all.carry();
        all
    }

    /// The sum of the products `x[i] * y[i]`.
    ///
    /// # Panics
    /// If the lengths differ.
    pub fn dot(x: &[f64], y: &[f64]) -> Self {
        assert_eq!(x.len(), y.len());
        let mut all = Self([0; Self::LEN]);
        in_default(|| {
            // A product adds less than 2^32 to a digit.
            for (x, y) in x.chunks(1 << 30).zip(y.chunks(1 << 30)) {
                for (&x, &y) in x.iter().zip(y) {
                    all.add_product(x, y);
                }
                all.carry();
            }
        });
        all
    }

    #[inline(always)]
    fn add_product(&mut self, x: f64, y: f64) {
        let ((negative_x, mx, ex), (negative_y, my, ey)) = (decode_f64(x), decode_f64(y));
        if mx == 0 || my == 0 || !(x.is_finite() && y.is_finite()) {
            let kind = match x * y {
                p if p.is_nan() => 0,
                f64::INFINITY => 1,
                f64::NEG_INFINITY => 2,
                p if p.is_sign_positive() => 3,
                _ => 4,
            };
            self.0[DIGITS + kind] = 1;
            return;
        }
        self.0[DIGITS + 3] = 1;
        let product = u128::from(mx) * u128::from(my);
        let place = (ex + ey - LOWEST) as usize;
        let (first, shift) = (place / 32, place % 32);
        // The product has up to 106 bits, and with the shift up to 137.
        let (low, high) = (product << shift, product >> (127 - shift) >> 1);
        let parts = [low, low >> 32, low >> 64, low >> 96, high];
        let sign = -i64::from(negative_x != negative_y);
        for (digit, part) in self.0[first..first + 5].iter_mut().zip(parts) {
            *digit += (i64::from(part as u32) ^ sign) - sign;
        }
    }

    fn carry(&mut self) {
        let mut carry = 0;
        for digit in &mut self.0[..DIGITS - 1] {
            let sum = *digit + carry;
            *digit = sum & 0xffff_ffff;
            carry = sum >> 32;
        }
        self.0[DIGITS - 1] += carry;
    }

    /// The exact sum, rounded once, with the bits of [`repro_sum`] and
    /// [`repro_dot`](crate::repro::repro_dot).
    pub fn rounded(&self) -> f64 {
        let (digits, seen) = self.0.split_at(DIGITS);
        let has = |k: usize| seen[k] != 0;
        if has(0) || (has(1) && has(2)) {
            return f64::from_bits(CANONICAL_NAN_BITS);
        }
        if has(1) || has(2) {
            return if has(1) {
                f64::INFINITY
            } else {
                f64::NEG_INFINITY
            };
        }
        if !has(3) {
            return if has(4) { -0.0 } else { 0.0 };
        }
        let mut words = [0; DIGITS / 2];
        let mut carry = 0_i128;
        for (word, &[low, high]) in words.iter_mut().zip(digits.as_chunks().0) {
            carry += i128::from(low) + (i128::from(high) << 32);
            *word = carry as u64;
            carry >>= 64;
        }
        round_signed(words, LOWEST)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::half::{repro_sum_bf16, repro_sum_f16};
    use crate::lanes::packed::testing::{Bits, on_every_isa};
    use crate::repro::repro_dot;

    const TINY: f64 = f64::from_bits(1);
    const SIGN: u64 = 1 << 63;

    /// See [`number`].
    const KINDS: usize = 13;

    fn number(bits: &mut Bits, kind: usize) -> f64 {
        let sign = bits.next() & SIGN;
        let one_in_nine = bits.next().is_multiple_of(9);
        match kind {
            0 => bits.number(0),
            1 => bits.number(3),
            2 => bits.number(900),
            // Integers with up to 53 bits, whose sums often are the middle of two numbers.
            3 => f64::from_bits(((bits.next() >> 11) as f64).to_bits() | sign),
            4 => f64::from_bits((bits.next() >> 12) | sign),
            // Sums that overflow on the way.
            5 => f64::from_bits(f64::MAX.to_bits() | sign),
            6 if one_in_nine => bits.number(900),
            6 | 7 => f64::from_bits(sign),
            8 => -0.0,
            9 if one_in_nine => f64::from_bits(f64::NAN.to_bits() | sign | 1),
            10 if one_in_nine => f64::INFINITY,
            11 if one_in_nine => f64::NEG_INFINITY,
            12 if one_in_nine => f64::from_bits(f64::INFINITY.to_bits() | sign),
            _ => bits.number(1),
        }
    }

    fn numbers(bits: &mut Bits, kind: usize, n: usize) -> Vec<f64> {
        (0..n).map(|_| number(bits, kind)).collect()
    }

    /// Lets the second half of the numbers cancel the first one, but for a single number.
    fn cancel(bits: &mut Bits, xs: &mut [f64]) {
        let n = xs.len();
        for i in 0..n / 2 {
            xs[n - 1 - i] = -xs[i];
        }
        xs[n / 2] = bits.number(900);
    }

    /// The places where the parts of `n` terms start and end. Some parts are empty.
    fn cuts(bits: &mut Bits, n: usize, parts: usize) -> Vec<[usize; 2]> {
        let mut ends: Vec<usize> = (1..parts)
            .map(|_| (bits.next() % (n as u64 + 1)) as usize)
            .chain([0, n])
            .collect();
        ends.sort_unstable();
        ends.windows(2).map(|cut| [cut[0], cut[1]]).collect()
    }

    fn same(a: PartialSum, b: PartialSum) -> bool {
        let bits = |s: PartialSum| [s.high, s.low, s.bound].map(f64::to_bits);
        bits(a) == bits(b) || (a.bound.is_nan() && b.bound.is_nan())
    }

    /// Merges the sums in the order of a tree that depends on `bits`.
    fn merged(bits: &mut Bits, mut sums: Vec<PartialSum>) -> PartialSum {
        while sums.len() > 1 {
            let a = sums.swap_remove((bits.next() % sums.len() as u64) as usize);
            let k = (bits.next() % sums.len() as u64) as usize;
            let (one, other) = (a.merge(sums[k]), sums[k].merge(a));
            assert!(same(one, other), "{one:?} {other:?}");
            sums[k] = one;
        }
        sums[0]
    }

    fn added(all: &[SumDigits]) -> SumDigits {
        SumDigits(core::array::from_fn(|k| all.iter().map(|d| d.0[k]).sum()))
    }

    /// Compares the merged sums, and the digits, with `want`. Returns whether the sums leave it
    /// open.
    fn check(bits: &mut Bits, sums: Vec<PartialSum>, digits: &[SumDigits], want: f64) -> bool {
        let digits = added(digits).rounded();
        assert_eq!(digits.to_bits(), want.to_bits(), "{digits:e} {want:e}");
        let sum = merged(bits, sums);
        if let Some(got) = sum.rounded() {
            assert_eq!(got.to_bits(), want.to_bits(), "{got:e} {want:e} {sum:?}");
            return false;
        }
        true
    }

    #[test]
    fn a_sum_in_parts_has_the_bits_of_one_sum() {
        let mut bits = Bits(1);
        for kind in 0..KINDS {
            let (mut open, mut all) = (0, 0);
            for n in [0, 1, 2, 3, 7, 8, 9, 31, 64, 100, 256, 257, 300, 1000, 5000] {
                for parts in [1, 2, 3, 4, 7, 16, 33] {
                    let mut xs = numbers(&mut bits, kind, n);
                    let cancels = n > 3 && bits.next().is_multiple_of(3);
                    if cancels {
                        cancel(&mut bits, &mut xs);
                    }
                    let parts = cuts(&mut bits, n, parts);
                    let parts = parts.iter().map(|&[from, to]| &xs[from..to]);
                    let sums = parts.clone().map(PartialSum::sum).collect();
                    let digits: Vec<_> = parts.map(SumDigits::sum).collect();
                    let want = repro_sum(&xs);
                    let is_open = check(&mut bits, sums, &digits, want);
                    if !cancels && want != 0.0 {
                        open += usize::from(is_open);
                        all += 1;
                    }
                }
            }
            // Of the other numbers, those of kind 5 are too large for three numbers.
            assert!(
                open * 10 <= all || kind == 5,
                "kind {kind}: {open} of {all}"
            );
        }
    }

    #[test]
    fn a_dot_product_in_parts_has_the_bits_of_one() {
        let mut bits = Bits(2);
        for kind in 0..KINDS {
            for n in [0, 1, 2, 7, 8, 9, 100, 257, 1000] {
                for parts in [1, 2, 3, 7, 16] {
                    let x = numbers(&mut bits, kind, n);
                    let mut y = numbers(&mut bits, [1, kind][n % 2], n);
                    if n > 3 && bits.next().is_multiple_of(3) {
                        cancel(&mut bits, &mut y);
                    }
                    let parts = cuts(&mut bits, n, parts);
                    let parts = parts.iter().map(|&[from, to]| (&x[from..to], &y[from..to]));
                    let sums = parts.clone().map(|(x, y)| PartialSum::dot(x, y)).collect();
                    let digits: Vec<_> = parts.map(|(x, y)| SumDigits::dot(x, y)).collect();
                    check(&mut bits, sums, &digits, repro_dot(&x, &y));
                }
            }
        }
    }

    /// The products lie below the smallest number and above the largest one.
    #[test]
    fn products_out_of_range_count() {
        let least = f64::MIN_POSITIVE;
        let eps = f64::EPSILON / 2.0;
        for (x, y, want) in [
            (&[least, least][..], &[eps, eps][..], TINY),
            (&[TINY; 3][..], &[TINY, TINY, 1.0][..], TINY),
            (&[f64::MAX, f64::MAX, 3.0][..], &[4.0, -4.0, 0.5][..], 1.5),
            (&[f64::MAX, -f64::MAX][..], &[f64::MAX; 2][..], 0.0),
            (&[f64::MAX; 2][..], &[f64::MAX; 2][..], f64::INFINITY),
            (
                &[f64::MAX, -1.0][..],
                &[-f64::MAX, 1.0][..],
                f64::NEG_INFINITY,
            ),
        ] {
            assert_eq!(repro_dot(x, y).to_bits(), want.to_bits());
            let digits: Vec<_> = (0..x.len())
                .map(|k| SumDigits::dot(&x[k..=k], &y[k..=k]))
                .collect();
            let sums = (0..x.len()).map(|k| PartialSum::dot(&x[k..=k], &y[k..=k]));
            check(&mut Bits(3), sums.collect(), &digits, want);
        }
    }

    /// The exact sum lies within the bound, also after errors of every size.
    #[test]
    fn the_bound_holds() {
        let mut bits = Bits(4);
        for case in 0..3000 {
            let spread = [2, 60, 120, 400][case % 4];
            let xs: Vec<f64> = (0..1 + case % 700).map(|_| bits.number(spread)).collect();
            let sums = xs.chunks(1 + case % 400).map(PartialSum::sum).collect();
            let sum = merged(&mut bits, sums);
            let mut rest = ReproAcc::new();
            rest.add_slice(&xs);
            rest.add_slice(&[-sum.high, -sum.low]);
            let (rest, bound) = (rest.finalize().abs(), sum.bound * (1.0 + 1e-6));
            assert!(rest <= bound, "case {case}: {rest:e} {sum:?}");
        }
    }

    #[derive(Clone, Copy)]
    struct Blocks<'a>(&'a [PartialSum], &'a [PartialSum], &'a [f64], usize);

    impl Job for Blocks<'_> {
        type Out = (Vec<PartialSum>, [Vec<f64>; 2], Vec<usize>);
        #[inline(always)]
        fn run<E: Eight>(self) -> Self::Out {
            let mut sums = self.0.to_vec();
            Merge(&mut sums, self.1).run::<E>();
            let mut out = alloc::vec![1.0; sums.len()];
            let open = Round(&sums, &mut out).run::<E>();
            let mut columns = alloc::vec![1.0; self.3];
            Columns(self.2, &mut columns).run::<E>();
            (sums, [out, columns], open)
        }
    }

    #[test]
    fn blocks_have_the_same_bits_on_every_isa() {
        let mut bits = Bits(5);
        for case in 0..2000 {
            let (kind, n) = (case % KINDS, 1 + case % 37);
            let mut sums = || -> Vec<PartialSum> {
                let sum = |_| {
                    // Wide numbers leave a bound, and short sums a tie.
                    let n = (bits.next() % 5) as usize;
                    PartialSum::sum(&numbers(&mut bits, [kind, 2][n % 2], n))
                };
                (0..n).map(sum).collect()
            };
            let (one, other) = (sums(), sums());
            let xs = numbers(&mut bits, kind, n * (1 + case % 5));
            let all = on_every_isa(Blocks(&one, &other, &xs, n));
            let bits_of = |xs: &[f64]| -> Vec<u64> { xs.iter().map(|x| x.to_bits()).collect() };
            let (_, (merged, [out, columns], open)) = &all[0];
            for (isa, (sums, [x, y], places)) in &all {
                let equal = sums.iter().zip(merged).all(|(&a, &b)| same(a, b));
                assert!(equal && places == open, "{isa}, case {case}");
                assert_eq!(bits_of(x), bits_of(out), "{isa}, case {case}");
                assert!(
                    y.iter()
                        .zip(columns)
                        .all(|(a, b)| a.to_bits() == b.to_bits() || (a.is_nan() && b.is_nan())),
                    "{isa}, case {case}"
                );
            }
            for (k, sum) in merged.iter().enumerate() {
                assert!(same(*sum, one[k].merge(other[k])));
                let rounded = sum.rounded();
                assert_eq!(rounded.is_none(), open.contains(&k));
                let want = rounded.unwrap_or(f64::NAN);
                assert_eq!(out[k].to_bits(), want.to_bits());
            }
        }
    }

    #[test]
    fn columns_have_the_bits_of_their_sums() {
        let mut bits = Bits(6);
        for case in 0..3000 {
            let (kind, columns, rows) = (case % KINDS, case % 41, 1 + case % 19);
            let xs = numbers(&mut bits, kind, rows * columns);
            let mut out = alloc::vec![1.0; columns];
            repro_sum_columns(&xs, &mut out);
            for (k, sum) in out.iter().enumerate() {
                let column: Vec<f64> = xs[k..].iter().step_by(columns).copied().collect();
                let want = repro_sum(&column);
                assert_eq!(sum.to_bits(), want.to_bits(), "case {case}, column {k}");
            }
        }
        let mut out = [1.0; 3];
        repro_sum_columns(&[], &mut out);
        assert_eq!(out.map(f64::to_bits), [0; 3]);
        repro_sum_columns(&[], &mut []);
    }

    #[test]
    fn numbers_of_sixteen_bits_add_up() {
        let every: Vec<u16> = (0..=u16::MAX).collect();
        for (from, to) in [(0, 0x7c00), (0x8000, 0xfc00), (0, 0xffff), (0x8000, 0x8001)] {
            let xs = &every[from..to];
            for xs in [xs, &xs[..xs.len() / 3], &xs[..0]] {
                let (half, brain) = (repro_sum_f16(xs), repro_sum_bf16(xs));
                let sum = PartialSum::sum_f16(xs);
                match sum.rounded() {
                    Some(got) => assert_eq!(got.to_bits(), half.to_bits()),
                    // These sums are exact, so that only the sign of a zero can be open.
                    None => assert!(half == 0.0 && sum.bound == 0.0),
                }
                if let Some(got) = PartialSum::sum_bf16(xs).rounded() {
                    assert_eq!(got.to_bits(), brain.to_bits());
                }
            }
        }
    }

    /// Each of 2^31 - 1 processes adds the same digits.
    #[test]
    fn digits_have_room_for_many_processes() {
        let many = i64::from(i32::MAX);
        for x in [
            1.0,
            -1.0,
            1.5 * TINY,
            -TINY,
            f64::EPSILON - 1.0,
            1e300,
            -f64::MAX,
        ] {
            let digits = SumDigits(SumDigits::sum(&[x]).0.map(|digit| digit * many));
            let want = repro_dot(&[x], &[many as f64]);
            assert_eq!(digits.rounded().to_bits(), want.to_bits(), "{x:e}");
            let digits = SumDigits::dot(&[x, x], &[f64::MAX, -f64::MAX]);
            let digits = SumDigits(digits.0.map(|digit| digit * many));
            assert_eq!(digits.rounded().to_bits(), 0);
        }
    }
}
