// MIT License
// Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>

//! What the tests compare with: exact sums of products in plain long arithmetic, and numbers at
//! which rounding is hard.

use super::Binary128;
use super::scalar::{BIAS, RoundMode, SIGN, TOP};
use crate::lanes::packed::testing::Bits;
use alloc::{vec, vec::Vec};
use core::cmp::Ordering;

pub(super) const MODES: [RoundMode; 2] = [RoundMode::NearestEven, RoundMode::TowardZero];

/// Bit of an [`Exact`] with the weight of the last bit of the smallest number.
const LEAST: usize = 16494;

/// An integer in two's complement. Its unit is `2^(-2 LEAST)`, and it has space for the sum of
/// `2^60` products of finite numbers.
#[derive(Clone)]
pub(super) struct Exact(Vec<u64>);

impl Exact {
    /// The sum of the products of `x` and `y`, which are finite.
    pub(super) fn dot(x: &[Binary128], y: &[Binary128]) -> Self {
        let mut sum = Self(vec![0; 1030]);
        for (&x, &y) in x.iter().zip(y) {
            sum.add_product(x, y);
        }
        sum
    }

    fn add_product(&mut self, a: Binary128, b: Binary128) {
        // How far the last bit is above that of the smallest number, and the significand.
        let parts = |x: Binary128| {
            let field = (x.hi >> 48) as usize & 0x7fff;
            assert!(field < 0x7fff, "{x:?} is not finite");
            let leading = u64::from(field > 0) << 48;
            let hi = (x.hi & ((1 << 48) - 1)) | leading;
            let words = [x.lo & 0xffff_ffff, x.lo >> 32, hi & 0xffff_ffff, hi >> 32];
            (field.max(1) - 1, words)
        };
        let ((shift_a, a_words), (shift_b, b_words)) = (parts(a), parts(b));
        for (i, x) in a_words.into_iter().enumerate() {
            for (j, y) in b_words.into_iter().enumerate() {
                let at = shift_a + shift_b + 32 * (i + j);
                self.add_at(x * y, at, (a.hi ^ b.hi) & SIGN != 0);
            }
        }
    }

    /// Adds `value * 2^bit` or subtracts it.
    fn add_at(&mut self, value: u64, bit: usize, negative: bool) {
        let mut rest = u128::from(value) << (bit % 64);
        let mut carry = false;
        for word in &mut self.0[bit / 64..] {
            if rest == 0 && !carry {
                return;
            }
            let step = |x: u64, y: u64| {
                if negative {
                    x.overflowing_sub(y)
                } else {
                    x.overflowing_add(y)
                }
            };
            let (sum, first) = step(*word, rest as u64);
            let (sum, second) = step(sum, u64::from(carry));
            *word = sum;
            carry = first | second;
            rest >>= 64;
        }
    }

    /// How the sum compares with zero.
    pub(super) fn sign(&self) -> Ordering {
        if self.0.last().is_some_and(|word| word >> 63 != 0) {
            Ordering::Less
        } else if self.0.iter().any(|&word| word != 0) {
            Ordering::Greater
        } else {
            Ordering::Equal
        }
    }

    /// The nearest number, or the next one towards zero.
    pub(super) fn rounded(mut self, mode: RoundMode) -> Binary128 {
        let mut sign = 0;
        if self.sign() == Ordering::Less {
            sign = SIGN;
            let mut carry = true;
            for word in &mut self.0 {
                (*word, carry) = (!*word).overflowing_add(u64::from(carry));
            }
        }
        let Some(top) = self.0.iter().rposition(|&word| word != 0) else {
            return Binary128::ZERO;
        };
        let lead = 64 * top + 63 - self.0[top].leading_zeros() as usize;
        // The 113 bits from here on stay. A subnormal number has less of them.
        let last = lead.saturating_sub(112).max(LEAST);
        let bit = |at: usize| (self.0[at / 64] >> (at % 64)) & 1;
        let mut kept = 0;
        for at in (last..last + 113).rev() {
            kept = 2 * kept + u128::from(bit(at));
        }
        let half = last - 1;
        let below = self.0[..half / 64].iter().any(|&word| word != 0)
            || self.0[half / 64] & ((1 << (half % 64)) - 1) != 0;
        if mode == RoundMode::NearestEven && bit(half) == 1 && (below || kept % 2 == 1) {
            kept += 1;
        }
        // The leading bit adds one to the exponent field.
        let bits = kept + (((last - LEAST) as u128) << 112);
        if bits >> 112 >= 0x7fff {
            return mode.overflow(sign);
        }
        Binary128::from_bits(bits as u64, (bits >> 64) as u64 | sign)
    }
}

/// The sum of the products of finite numbers, rounded once.
pub(super) fn dot(x: &[Binary128], y: &[Binary128], mode: RoundMode) -> Binary128 {
    let sum = Exact::dot(x, y);
    if sum.sign() != Ordering::Equal {
        return sum.rounded(mode);
    }
    // A sum of zeros keeps the sign that all of them have.
    let mut signs = x.iter().zip(y).map(|(x, y)| {
        let zero = x.is_zero() || y.is_zero();
        if zero { (x.hi ^ y.hi) & SIGN } else { 0 }
    });
    let first = signs.next().unwrap_or(0);
    Binary128::from_bits(0, signs.fold(first, |all, sign| all & sign))
}

/// `a b + c` for finite numbers.
pub(super) fn fma(a: Binary128, b: Binary128, c: Binary128, mode: RoundMode) -> Binary128 {
    dot(&[a, c], &[b, Binary128::ONE], mode)
}

/// `a b` for finite numbers.
pub(super) fn mul(a: Binary128, b: Binary128, mode: RoundMode) -> Binary128 {
    dot(&[a], &[b], mode)
}

/// Numbers of all kinds, and many at which rounding is hard.
pub(super) struct Numbers(pub(super) Bits);

impl Numbers {
    /// A number below `n`.
    pub(super) fn below(&mut self, n: u64) -> u64 {
        self.0.next() % n
    }

    /// A finite number.
    pub(super) fn finite(&mut self) -> Binary128 {
        let bias = BIAS as u64;
        let near = self.below(240);
        let field = match self.below(8) {
            0 => 0,
            1 => 1 + near,
            2 => 0x7ffe - near,
            // Products of two such numbers are close to the smallest normal or to the largest one.
            3 => bias / 2 - 120 + near,
            4 => bias / 2 * 3 - 120 + near,
            5 => self.below(0x7fff),
            _ => bias - 120 + near,
        };
        self.with_field(field)
    }

    /// A number with this exponent field.
    pub(super) fn with_field(&mut self, field: u64) -> Binary128 {
        let sign = self.0.next() & SIGN;
        let random = (u128::from(self.0.next()) << 64) | u128::from(self.0.next());
        let shift = self.below(113) as u32;
        let significand = match self.below(10) {
            0 => 0,
            1 => u128::MAX,
            2 => 1 << shift,
            3 => (1 << shift) - 1,
            4 => u128::MAX << shift,
            5 => !(1 << shift),
            6 => random >> shift,
            7 => random << shift,
            _ => random,
        };
        let low = significand & ((1 << 112) - 1);
        let hi = sign | (field << 48) | (low >> 64) as u64;
        Binary128::from_bits(low as u64, hi)
    }

    /// A number that is close to `x`, or to `x` times a power of two.
    pub(super) fn close_to(&mut self, x: Binary128) -> Binary128 {
        let mut bits = (u128::from(x.hi) << 64) | u128::from(x.lo);
        bits = bits.wrapping_add(u128::from(self.below(5))).wrapping_sub(2);
        if self.below(2) == 0 {
            let exponent = u128::from(self.below(500)) << 112;
            bits = bits.wrapping_add(exponent).wrapping_sub(250 << 112);
        }
        let hi = ((bits >> 64) as u64) ^ (self.0.next() & SIGN);
        if hi & TOP == TOP {
            return self.finite();
        }
        Binary128::from_bits(bits as u64, hi)
    }

    /// Any number, also an infinity or a NaN.
    pub(super) fn any(&mut self) -> Binary128 {
        match self.below(12) {
            0 => Binary128::from_bits(0, TOP | (self.0.next() & SIGN)),
            1 => self.with_field(0x7fff),
            2 => Binary128::from_bits(0, self.0.next() & SIGN),
            _ => self.finite(),
        }
    }
}

/// How many cases a test takes. The tests also run without optimization.
pub(super) const fn cases(optimized: usize) -> usize {
    if cfg!(debug_assertions) {
        optimized / 50
    } else {
        optimized
    }
}
