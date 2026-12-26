// MIT License
// Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>

//! Correctly rounded operations on single numbers.
//!
//! They compute with integers, so the floating-point environment of the thread makes no
//! difference. A result is at first `sig * 2^(exp - BIAS - 127)`, where bit 127 of `sig` is its
//! leading bit. Bit 0 stands for all lower bits: it is set if any of them is. [`round`] turns that
//! into the nearest number.

use super::u256::{U256, widening_mul};
use super::{Arith, Binary128};

/// The bit for the sign in [`Binary128::hi`].
pub(super) const SIGN: u64 = 1 << 63;
/// The exponent field of infinities and NaNs in [`Binary128::hi`].
pub(super) const TOP: u64 = 0x7fff << 48;
/// The bits of the significand in [`Binary128::hi`].
pub(super) const FRACTION: u64 = (1 << 48) - 1;
/// The exponent field of 1.
pub(super) const BIAS: i32 = 0x3fff;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum RoundMode {
    NearestEven,
    TowardZero,
}

impl RoundMode {
    /// The mode for [`super::Binary128Opts::arith`].
    pub(super) fn of(arith: u32) -> Self {
        if arith == Arith::TowardZero as u32 {
            Self::TowardZero
        } else {
            Self::NearestEven
        }
    }

    /// A result rounds up if the 15 bits below its last one exceed this number. An odd last bit
    /// adds one to them, so that a tie rounds to even.
    #[inline(always)]
    pub(super) const fn limit(self) -> u64 {
        match self {
            Self::NearestEven => 0x4000,
            Self::TowardZero => 0x8000,
        }
    }

    /// The result for a number beyond the largest finite one.
    pub(super) const fn overflow(self, sign: u64) -> Binary128 {
        match self {
            Self::NearestEven => Binary128::from_bits(0, sign | TOP),
            Self::TowardZero => Binary128::from_bits(u64::MAX, sign | (TOP - 1)),
        }
    }
}

/// `sig * 2^(exp - BIAS - 127)` with the given sign, rounded.
#[inline(always)]
pub(super) fn round(sign: u64, exp: i32, sig: u128, mode: RoundMode) -> Binary128 {
    debug_assert!(sig >> 127 == 1);
    if exp.wrapping_sub(1) as u32 >= 0x7ffe {
        return round_outside(sign, exp, sig, mode);
    }
    place(sign, exp as u32 - 1, sig, mode)
}

/// [`round`] for a result beyond the largest finite or below the smallest normal number.
#[cold]
#[inline(never)]
fn round_outside(sign: u64, exp: i32, sig: u128, mode: RoundMode) -> Binary128 {
    if exp > 0 {
        return mode.overflow(sign);
    }
    let drop = exp.saturating_neg().min(126) as u32 + 1;
    let lost = sig << (128 - drop) != 0;
    place(sign, 0, (sig >> drop) | u128::from(lost), mode)
}

/// `x * 2^exp` with the given sign, rounded.
pub(super) fn scaled(sign: u64, x: u128, exp: i32, mode: RoundMode) -> Binary128 {
    if x == 0 {
        return Binary128::from_bits(0, sign);
    }
    let zeros = x.leading_zeros();
    round(sign, exp + BIAS + 127 - zeros as i32, x << zeros, mode)
}

/// Rounds away the lowest 15 bits of `sig` and adds the others to the exponent field. A leading
/// bit at 127 adds one to the field, and so does a carry out of the significand.
#[inline(always)]
fn place(sign: u64, field: u32, sig: u128, mode: RoundMode) -> Binary128 {
    let kept = sig >> 15;
    let up = (sig as u64 & 0x7fff) + (kept as u64 & 1) > mode.limit();
    let bits = kept + (u128::from(field) << 112) + u128::from(up);
    Binary128::from_bits(bits as u64, (bits >> 64) as u64 | sign)
}

/// `(exp, sig)` with the magnitude `sig * 2^(exp - BIAS - 112)` of a finite number. Bit 112 of
/// `sig` is set unless the number is subnormal or zero.
#[inline(always)]
pub(super) fn split(x: Binary128) -> (i32, u128) {
    let field = (x.hi >> 48) as i32 & 0x7fff;
    let normal = field.min(1);
    let hi = (x.hi & FRACTION) | ((normal as u64) << 48);
    let sig = (u128::from(hi) << 64) | u128::from(x.lo);
    (field + 1 - normal, sig)
}

/// [`split`] of a finite number other than zero, with bit 112 set.
fn split_normalized(x: Binary128) -> (i32, u128) {
    let (exp, sig) = split(x);
    let shift = sig.leading_zeros() - 15;
    (exp - shift as i32, sig << shift)
}

/// Neither zero nor subnormal nor infinite nor a NaN.
#[inline(always)]
fn is_normal(x: Binary128) -> bool {
    (x.hi & TOP).wrapping_sub(1 << 48) < TOP - (1 << 48)
}

/// The first NaN among the operands, with its quiet bit set.
fn first_nan(operands: &[Binary128]) -> Option<Binary128> {
    let nan = operands.iter().find(|x| x.is_nan())?;
    Some(quiet(*nan))
}

pub(super) fn quiet(nan: Binary128) -> Binary128 {
    Binary128::from_bits(nan.lo, nan.hi | (1 << 47))
}

/// `x >> n`, with bit 0 set if a set bit is lost. `x` is below `2^127`.
#[inline(always)]
fn shift_right(x: u128, n: u32) -> u128 {
    let n = n.min(127);
    let lost = (x << 1) << (127 - n);
    (x >> n) | u128::from(lost != 0)
}

#[inline(always)]
pub(super) fn add(a: Binary128, b: Binary128, mode: RoundMode) -> Binary128 {
    add_signed(a, b, 0, mode)
}

#[inline(always)]
pub(super) fn sub(a: Binary128, b: Binary128, mode: RoundMode) -> Binary128 {
    add_signed(a, b, SIGN, mode)
}

/// `a + b`, or `a - b` if `flip` is [`SIGN`].
#[inline(always)]
fn add_signed(a: Binary128, b: Binary128, flip: u64, mode: RoundMode) -> Binary128 {
    let term = Binary128::from_bits(b.lo, b.hi ^ flip);
    let magnitude = |x: Binary128| (u128::from(x.hi & !SIGN) << 64) | u128::from(x.lo);
    let (x, y) = if magnitude(a) >= magnitude(b) {
        (a, term)
    } else {
        (term, a)
    };
    if x.hi & TOP == TOP {
        return add_outside(a, b, term);
    }
    let ((exp, large), (exp_small, small)) = (split(x), split(y));
    // Bits below the 14 zeros can only get lost if the exponents differ so much that at most one
    // leading bit cancels. Bit 0 of the larger number is zero, so a set bit 0 stays one.
    let small = shift_right(small << 14, (exp - exp_small) as u32);
    let differ = ((x.hi ^ y.hi) as i64 >> 63) as i128 as u128;
    let sum = (large << 14)
        .wrapping_add(small ^ differ)
        .wrapping_sub(differ);
    if sum == 0 {
        // Two zeros keep the sign that they share.
        return Binary128::from_bits(0, x.hi & y.hi & SIGN);
    }
    let zeros = sum.leading_zeros();
    round(x.hi & SIGN, exp + 1 - zeros as i32, sum << zeros, mode)
}

/// `a + term`, where one of them is infinite or a NaN. `term` is `b` or `-b`, but a NaN keeps its
/// sign.
#[cold]
#[inline(never)]
fn add_outside(a: Binary128, b: Binary128, term: Binary128) -> Binary128 {
    first_nan(&[a, b]).unwrap_or(match (a.is_infinite(), b.is_infinite()) {
        (true, true) if a != term => Binary128::NAN,
        (true, _) => a,
        _ => term,
    })
}

#[inline(always)]
pub(super) fn mul(a: Binary128, b: Binary128, mode: RoundMode) -> Binary128 {
    if !(is_normal(a) & is_normal(b)) {
        return mul_outside(a, b, mode);
    }
    mul_finite((a.hi ^ b.hi) & SIGN, split(a), split(b), mode)
}

#[inline(always)]
fn mul_finite(sign: u64, a: (i32, u128), b: (i32, u128), mode: RoundMode) -> Binary128 {
    let product = widening_mul(a.1 << 15, b.1 << 15);
    let short = u32::from(product.hi >> 127 == 0);
    let sig = (product.hi << short) | u128::from(product.lo != 0);
    round(sign, a.0 + b.0 - BIAS + 1 - short as i32, sig, mode)
}

/// [`mul`] if a number is not normal.
#[cold]
#[inline(never)]
fn mul_outside(a: Binary128, b: Binary128, mode: RoundMode) -> Binary128 {
    if let Some(nan) = first_nan(&[a, b]) {
        return nan;
    }
    let sign = (a.hi ^ b.hi) & SIGN;
    let zero = a.is_zero() || b.is_zero();
    if a.is_infinite() || b.is_infinite() {
        return if zero {
            Binary128::NAN
        } else {
            Binary128::from_bits(0, sign | TOP)
        };
    }
    if zero {
        return Binary128::from_bits(0, sign);
    }
    mul_finite(sign, split_normalized(a), split_normalized(b), mode)
}

#[inline(always)]
pub(super) fn fma(a: Binary128, b: Binary128, c: Binary128, mode: RoundMode) -> Binary128 {
    if !(is_normal(a) & is_normal(b)) | (c.hi & TOP == TOP) {
        return fma_outside(a, b, c, mode);
    }
    fma_finite((a.hi ^ b.hi) & SIGN, split(a), split(b), c, mode)
}

/// The product is exact in 256 bits, and its factors are not zero. They can be subnormal.
#[inline(always)]
fn fma_finite(
    sign: u64,
    a: (i32, u128),
    b: (i32, u128),
    c: Binary128,
    mode: RoundMode,
) -> Binary128 {
    // Both terms are below `2^255`, and their exponents are those of bit 254. The lowest bits of
    // both are zero. If a shift loses other bits, at most one leading bit cancels.
    let mut product = widening_mul(a.1 << 14, b.1 << 15);
    let mut exp = a.0 + b.0 - BIAS + 1;
    let (exp_c, sig_c) = split(c);
    let mut addend = U256 {
        hi: sig_c << 14,
        lo: 0,
    };
    if exp >= exp_c {
        addend = addend.shr_sticky((exp - exp_c) as u32);
    } else {
        product = product.shr_sticky((exp_c - exp) as u32);
        exp = exp_c;
    }
    let (mut sum, mut sum_sign) = (product, sign);
    if sign == c.hi & SIGN {
        sum = product.wrapping_add(addend);
    } else {
        sum = sum.wrapping_sub(addend);
        if sum.hi >> 127 != 0 {
            sum = addend.wrapping_sub(product);
            sum_sign ^= SIGN;
        }
        if sum.is_zero() {
            return Binary128::ZERO;
        }
    }
    let zeros = sum.leading_zeros();
    let sum = sum.shl(zeros);
    let sig = sum.hi | u128::from(sum.lo != 0);
    round(sum_sign, exp + 1 - zeros as i32, sig, mode)
}

/// [`fma`] if a factor is not normal, or if `c` is infinite or a NaN.
#[cold]
#[inline(never)]
fn fma_outside(a: Binary128, b: Binary128, c: Binary128, mode: RoundMode) -> Binary128 {
    if let Some(nan) = first_nan(&[a, b, c]) {
        return nan;
    }
    let sign = (a.hi ^ b.hi) & SIGN;
    let zero = a.is_zero() || b.is_zero();
    if a.is_infinite() || b.is_infinite() {
        let infinity = Binary128::from_bits(0, sign | TOP);
        return if zero || (c.is_infinite() && c != infinity) {
            Binary128::NAN
        } else {
            infinity
        };
    }
    if c.is_infinite() || (zero && !c.is_zero()) {
        return c;
    }
    if zero {
        return Binary128::from_bits(0, sign & c.hi);
    }
    fma_finite(sign, split(a), split(b), c, mode)
}

#[inline(always)]
pub(super) fn div(a: Binary128, b: Binary128, mode: RoundMode) -> Binary128 {
    if !(is_normal(a) & is_normal(b)) {
        return div_outside(a, b, mode);
    }
    div_finite((a.hi ^ b.hi) & SIGN, split(a), split(b), mode)
}

#[inline(always)]
fn div_finite(sign: u64, a: (i32, u128), b: (i32, u128), mode: RoundMode) -> Binary128 {
    let (quotient, exact) = quotient(a.1, b.1);
    let zeros = quotient.leading_zeros();
    let sig = (quotient << zeros) | u128::from(!exact);
    round(sign, a.0 - b.0 + BIAS + 7 - zeros as i32, sig, mode)
}

/// [`div`] if a number is not normal.
#[cold]
#[inline(never)]
fn div_outside(a: Binary128, b: Binary128, mode: RoundMode) -> Binary128 {
    if let Some(nan) = first_nan(&[a, b]) {
        return nan;
    }
    let sign = (a.hi ^ b.hi) & SIGN;
    if (a.is_infinite() && b.is_infinite()) || (a.is_zero() && b.is_zero()) {
        return Binary128::NAN;
    }
    if a.is_infinite() || b.is_zero() {
        return Binary128::from_bits(0, sign | TOP);
    }
    if a.is_zero() || b.is_infinite() {
        return Binary128::from_bits(0, sign);
    }
    div_finite(sign, split_normalized(a), split_normalized(b), mode)
}

/// `2^120 a / b` without its fraction, and whether that is zero. The leading bit of both numbers
/// is bit 112, so the quotient lies between `2^119` and `2^121`.
#[inline(always)]
fn quotient(a: u128, b: u128) -> (u128, bool) {
    let divisor = b << 15;
    let (high, rest) = quotient_digit(a << 7, divisor);
    let (low, rest) = quotient_digit(rest, divisor);
    ((u128::from(high) << 64) | u128::from(low), rest == 0)
}

/// `2^64 x / d` without its fraction, and the remainder. `x < d`, and bit 127 of `d` is set.
#[inline(always)]
fn quotient_digit(x: u128, d: u128) -> (u64, u128) {
    let (d_high, d_low) = ((d >> 64) as u64, d as u64);
    if (x >> 64) as u64 == d_high {
        return last_digits(d - x, d);
    }
    let (mut digit, rest) = divide(x, d_high);
    // The digit is right for the high half of the divisor, and at most 2 too large for all of it.
    let (mut rest, mut negative) =
        (u128::from(rest) << 64).overflowing_sub(u128::from(digit) * u128::from(d_low));
    while negative {
        digit -= 1;
        let (sum, carry) = rest.overflowing_add(d);
        rest = sum;
        negative = !carry;
    }
    (digit, rest)
}

/// [`quotient_digit`] of `d - missing`, where `missing < 2^64`. This is one of the two largest
/// digits, and an estimate from the high halves would need 65 bits.
#[cold]
#[inline(never)]
fn last_digits(missing: u128, d: u128) -> (u64, u128) {
    let missing = missing << 64;
    if missing <= d {
        (u64::MAX, d - missing)
    } else {
        (u64::MAX - 1, d.wrapping_add(d.wrapping_sub(missing)))
    }
}

/// Quotient and remainder. The high half of `x` is below `d`.
#[inline(always)]
fn divide(x: u128, d: u64) -> (u64, u64) {
    #[cfg(target_arch = "x86_64")]
    {
        let (quotient, rest);
        // Safety: the quotient has 64 bits, since the high half of `x` is below `d`.
        unsafe {
            core::arch::asm!(
                "div {}",
                in(reg) d,
                inlateout("rax") x as u64 => quotient,
                inlateout("rdx") (x >> 64) as u64 => rest,
                options(pure, nomem, nostack),
            );
        }
        (quotient, rest)
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let d = u128::from(d);
        ((x / d) as u64, (x % d) as u64)
    }
}

#[inline(always)]
pub(super) fn sqrt(a: Binary128, mode: RoundMode) -> Binary128 {
    // This also excludes negative numbers.
    if a.hi.wrapping_sub(1 << 48) >= TOP - (1 << 48) {
        return sqrt_outside(a, mode);
    }
    sqrt_finite(split(a), mode)
}

/// [`sqrt`] if the number is not normal, or negative.
#[cold]
#[inline(never)]
fn sqrt_outside(a: Binary128, mode: RoundMode) -> Binary128 {
    if a.is_nan() {
        quiet(a)
    } else if a.is_zero() || a == Binary128::INFINITY {
        a
    } else if a.hi & SIGN != 0 {
        Binary128::NAN
    } else {
        sqrt_finite(split_normalized(a), mode)
    }
}

/// `2^16 / sqrt(m)` for the middle `m` of each interval `[i, i + 1) / 128` between 1 and 4.
const SEEDS: [u16; 384] = {
    let mut seeds = [0; 384];
    let mut i = 0;
    while i < seeds.len() {
        seeds[i] = ((1_u64 << 40) / (2 * i as u64 + 257)).isqrt() as u16;
        i += 1;
    }
    seeds
};

#[inline(always)]
fn sqrt_finite((exp, sig): (i32, u128), mode: RoundMode) -> Binary128 {
    let high = |a: u64, b: u64| ((u128::from(a) * u128::from(b)) >> 64) as u64;
    // The number is `m * 2^(2 * half)` with `1 <= m < 4`, and `square` is `2^126 m`.
    let (half, odd) = ((exp - BIAS) >> 1, (exp - BIAS) & 1);
    let square = sig << (14 + odd);
    let m = (square >> 64) as u64;

    // Every step of Newton's method doubles the number of right bits of `y = 1 / sqrt(m)`. The
    // relative errors are below `2^-8.9`, `2^-17` and `2^-34`.
    let y = u64::from(SEEDS[(m >> 55) as usize - 128]);
    let y = (y * ((3 << 30) - (((m >> 32) * (y * y)) >> 32))) >> 15;
    let y = high(y << 32, (3 << 62) - high(m, y * y));

    // The last step also improves the root `s`, which is `2^62 sqrt(m)`. `y` has the unit
    // `2^-63`, and `gap` is `1 - s y` in units of `2^-84`.
    let s = ((u128::from(m) * u128::from(y)) >> 63) as u64;
    let gap = (1_u128 << 125).wrapping_sub(u128::from(s) * u128::from(y)) as i128 >> 41;
    let s = s.wrapping_add(((i128::from(s) * gap) >> 85) as u64);
    let y = y.wrapping_add(((i128::from(y) * gap) >> 85) as u64);

    // The relative errors of `s` and `y` are below `2^-60`. What the square of `s` lacks gives the
    // other half of the root, and `ERROR` bounds what is then missing in units of its last bit.
    const ERROR: u128 = 1 << 8;
    let lacking = square.wrapping_sub((u128::from(s) * u128::from(s)) << 2) as i128 >> 6;
    let more = (i128::from(lacking as i64) * i128::from(y)) >> 57;
    let root = (u128::from(s) << 65).wrapping_add_signed(more);

    // A number at which the rounding changes can be so close that only its square decides. It
    // ends with these bits.
    let edge = u128::from(mode.limit() & 0x7fff);
    let near = root + ERROR - edge;
    let sig = if near & 0x7fff > 2 * ERROR {
        root
    } else {
        let change = (near & !0x7fff) + edge;
        let U256 { hi, lo } = widening_mul(change, change);
        match (hi, lo).cmp(&(square, 0)) {
            core::cmp::Ordering::Less => change + 1,
            core::cmp::Ordering::Equal => change,
            core::cmp::Ordering::Greater => change - 1,
        }
    };
    place(0, (half + BIAS - 1) as u32, sig, mode)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::binary128::reference::{self, Exact, MODES, Numbers, cases};
    use crate::lanes::packed::testing::Bits;
    use core::cmp::Ordering;

    const ONE: Binary128 = Binary128::ONE;

    fn number(hi: u64, lo: u64) -> Binary128 {
        Binary128::from_bits(lo, hi)
    }

    fn negated(x: Binary128) -> Binary128 {
        number(x.hi ^ SIGN, x.lo)
    }

    /// Compares the sum, the product and the fma of finite numbers with exact arithmetic.
    fn check(a: Binary128, b: Binary128, c: Binary128) {
        for mode in MODES {
            let found = [
                add(a, c, mode),
                sub(a, c, mode),
                mul(a, b, mode),
                fma(a, b, c, mode),
            ];
            let expected = [
                reference::fma(a, ONE, c, mode),
                reference::fma(a, ONE, negated(c), mode),
                reference::mul(a, b, mode),
                reference::fma(a, b, c, mode),
            ];
            assert_eq!(found, expected, "{a:x?} {b:x?} {c:x?} {mode:?}");
        }
    }

    #[test]
    fn sums_products_and_fma_round_the_exact_result() {
        let mut numbers = Numbers(Bits(1));
        for _ in 0..cases(300_000) {
            let [a, b, c] = [0; 3].map(|_| numbers.finite());
            check(a, b, c);
            let product = mul(a, b, RoundMode::NearestEven);
            let c = numbers.close_to(product);
            check(a, b, c);
            check(c, ONE, numbers.close_to(c));
        }
    }

    #[test]
    fn a_distant_addend_carries_through_ones() {
        // The product is `2 + 2^-112 - 2^-224`, and `2 + 2^-112` is a tie.
        let a = number(0x3fff_ffff_ffff_ffff, u64::MAX);
        let b = number(0x3fff_0000_0000_0000, 1);
        let two = Binary128::TWO;
        for exponent in 112..260 {
            let c = number((0x3fff - exponent) << 48, 0);
            check(a, b, c);
            let expected = if exponent < 224 { 1 } else { 0 };
            let sum = fma(a, b, c, RoundMode::NearestEven);
            assert_eq!(sum.lo, two.lo + expected, "2^-{exponent}");
        }
    }

    #[test]
    fn a_distant_addend_takes_one_unit_away() {
        // The products are slightly above a power of two, or above a tie for a subnormal result.
        let factors = [
            (0xbf9a_0000_0000_0000, 0x3fff_ffff_ffff_ffff),
            (0xa0bf_0000_0000_0000, 0x1ecf_ffff_ffff_ffff),
        ];
        for (hi_a, hi_b) in factors {
            let a = number(hi_a, 0x00b5_04f3_33f9_de64);
            let b = number(hi_b, 0xfe95_f619_980c_4339);
            check(a, b, ONE);
            check(a, b, number(0x4000_0000, 0));
        }
    }

    #[test]
    fn special_operands() {
        let inf = Binary128::INFINITY;
        let (zero, minus) = (Binary128::ZERO, Binary128::NEG_ZERO);
        let nan = Binary128::NAN;
        let signalling = number(0xffff_0000_0000_0000, 7);
        let quiet = number(0xffff_8000_0000_0000, 7);
        let other = number(0x7fff_8000_0000_0000, 9);
        for mode in MODES {
            assert_eq!(add(inf, negated(inf), mode), nan);
            assert_eq!(add(inf, inf, mode), inf);
            assert_eq!(add(ONE, negated(inf), mode), negated(inf));
            assert_eq!(add(signalling, other, mode), quiet);
            assert_eq!(add(inf, signalling, mode), quiet);
            assert_eq!(add(minus, minus, mode), minus);
            assert_eq!(add(minus, zero, mode), zero);
            assert_eq!(add(ONE, negated(ONE), mode), zero);

            assert_eq!(sub(inf, inf, mode), nan);
            assert_eq!(sub(ONE, inf, mode), negated(inf));
            assert_eq!(sub(ONE, signalling, mode), quiet);
            assert_eq!(sub(minus, zero, mode), minus);
            assert_eq!(sub(zero, zero, mode), zero);

            assert_eq!(mul(inf, minus, mode), nan);
            assert_eq!(mul(inf, negated(ONE), mode), negated(inf));
            assert_eq!(mul(zero, negated(ONE), mode), minus);
            assert_eq!(mul(other, signalling, mode), other);

            assert_eq!(div(inf, inf, mode), nan);
            assert_eq!(div(minus, zero, mode), nan);
            assert_eq!(div(negated(ONE), zero, mode), negated(inf));
            assert_eq!(div(ONE, negated(inf), mode), minus);
            assert_eq!(div(minus, ONE, mode), minus);
            assert_eq!(div(negated(inf), ONE, mode), negated(inf));
            assert_eq!(div(signalling, other, mode), quiet);

            assert_eq!(fma(inf, zero, ONE, mode), nan);
            assert_eq!(fma(inf, zero, other, mode), other);
            assert_eq!(fma(inf, ONE, negated(inf), mode), nan);
            assert_eq!(fma(inf, ONE, inf, mode), inf);
            assert_eq!(fma(ONE, ONE, negated(inf), mode), negated(inf));
            assert_eq!(fma(minus, ONE, minus, mode), minus);
            assert_eq!(fma(minus, ONE, zero, mode), zero);
            assert_eq!(fma(zero, ONE, ONE, mode), ONE);
            assert_eq!(fma(signalling, other, other, mode), quiet);

            assert_eq!(sqrt(minus, mode), minus);
            assert_eq!(sqrt(inf, mode), inf);
            assert_eq!(sqrt(negated(inf), mode), nan);
            assert_eq!(sqrt(negated(ONE), mode), nan);
            assert_eq!(sqrt(number(SIGN, 1), mode), nan);
            assert_eq!(sqrt(signalling, mode), quiet);
        }
    }

    /// `2^bit` times the smallest number.
    fn power(bit: u64) -> Binary128 {
        if bit < 112 {
            let sig = 1_u128 << bit;
            number((sig >> 64) as u64, sig as u64)
        } else {
            number((bit - 111) << 48, 0)
        }
    }

    /// Whether the magnitude `x` is the exact one after rounding. `compare(x, d)` tells how twice
    /// the exact one compares with `2 x + d`.
    fn is_rounded(
        x: Binary128,
        mode: RoundMode,
        compare: impl Fn(Binary128, Binary128) -> Ordering,
    ) -> bool {
        let largest = number(TOP - 1, u64::MAX);
        if x == Binary128::INFINITY {
            let half = compare(largest, power(0x7ffd));
            return mode == RoundMode::NearestEven && half.is_ge();
        }
        // The next larger number is so many powers of two away, and the next smaller one is closer
        // to a power of two.
        let up = (x.hi >> 48).max(1) - 1;
        let is_power = x.hi & FRACTION == 0 && x.lo == 0;
        let down = up - u64::from(is_power && up > 0);
        match mode {
            RoundMode::NearestEven => {
                let low = compare(x, negated(power(down)));
                let high = compare(x, power(up));
                if x.lo % 2 == 0 {
                    low.is_ge() && high.is_le()
                } else {
                    low.is_gt() && high.is_lt()
                }
            }
            RoundMode::TowardZero => {
                let above = x == largest || compare(x, power(up + 1)).is_lt();
                compare(x, Binary128::ZERO).is_ge() && above
            }
        }
    }

    fn check_quotient(a: Binary128, b: Binary128) {
        let minus = negated(b.abs());
        let compare = |x, d| {
            let a = a.abs();
            Exact::dot(&[a, a, x, x, d], &[ONE, ONE, minus, minus, minus]).sign()
        };
        for mode in MODES {
            let x = div(a, b, mode);
            assert_eq!(x.hi & SIGN, (a.hi ^ b.hi) & SIGN);
            assert!(
                is_rounded(x.abs(), mode, compare),
                "{a:x?} / {b:x?} is not {x:x?} {mode:?}"
            );
        }
    }

    #[test]
    fn quotients_round_the_exact_result() {
        let mut numbers = Numbers(Bits(2));
        for _ in 0..cases(300_000) {
            let [a, b] = [0; 2].map(|_| numbers.finite());
            if b.is_zero() {
                continue;
            }
            check_quotient(a, b);
            let product = mul(a, b, RoundMode::NearestEven);
            check_quotient(numbers.close_to(product), b);
        }
    }

    #[test]
    fn a_digit_of_a_quotient_can_be_the_largest_one() {
        check_quotient(
            number(0x3fff_0000_0000_0000, 0x0100_0000_0000_0001),
            number(0x3fff_0000_0000_0000, 1),
        );
        let mut numbers = Numbers(Bits(3));
        for _ in 0..cases(100_000) {
            // With `2^56 a = k b - missing`, the first digit is `k - 1`, and its remainder has the
            // same high half as the divisor.
            let k = ((1 << 55) + numbers.below(3 << 55)) | 1;
            let missing = 1 + numbers.below((1 << 49) - 1);
            let mut inverse = k;
            for _ in 0..5 {
                let error = k.wrapping_mul(inverse).wrapping_sub(1);
                inverse = inverse.wrapping_sub(inverse.wrapping_mul(error));
            }
            let low = missing.wrapping_mul(inverse) & ((1 << 56) - 1);
            let middle = u128::from(numbers.below(1 << 56)) << 56;
            let b = (1 << 112) | middle | u128::from(low);
            let product = widening_mul(u128::from(k), b);
            let U256 { hi, lo } = product.wrapping_sub(U256::from_u128(u128::from(missing)));
            let a = (hi << 72) | (lo >> 56);
            if a >> 112 != 1 {
                continue;
            }
            let normal = |sig: u128| {
                let fraction = (sig >> 64) as u64 & FRACTION;
                number(0x3fff << 48 | fraction, sig as u64)
            };
            check_quotient(normal(a), normal(b));
        }
    }

    fn check_root(a: Binary128) {
        if a.is_zero() {
            return;
        }
        let compare = |x: Binary128, d: Binary128| {
            let (minus_x, minus_d) = (negated(x), negated(d));
            let factors = [a, a, a, a, x, x, x, x, x, x, x, x, d];
            let others = [
                ONE, ONE, ONE, ONE, minus_x, minus_x, minus_x, minus_x, minus_d, minus_d, minus_d,
                minus_d, minus_d,
            ];
            Exact::dot(&factors, &others).sign()
        };
        for mode in MODES {
            let x = sqrt(a, mode);
            assert!(
                is_rounded(x, mode, compare),
                "sqrt({a:x?}) is not {x:x?} {mode:?}"
            );
        }
    }

    #[test]
    fn square_roots_round_the_exact_result() {
        let mut numbers = Numbers(Bits(4));
        for _ in 0..cases(200_000) {
            let a = numbers.finite().abs();
            check_root(a);
            let square = mul(a, a, RoundMode::TowardZero);
            check_root(square);
            check_root(numbers.close_to(square).abs());
            // The root of the square of a short number is exact.
            let short = number(a.hi, a.lo & (0xff << 56));
            check_root(mul(short, short, RoundMode::TowardZero));
        }
        check_root(number(TOP - 1, u64::MAX));
        check_root(number(0, 1));
    }
}
