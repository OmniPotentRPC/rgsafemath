// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>

//! Exact ordering, adjacent bit stepping, outward `f64` narrowing, and
//! outward-rounded interval arithmetic for [`Binary128`].

use core::cmp::Ordering;
use core::ops::{Add, Div, Mul, Neg, Sub};

use crate::Interval;

use super::Binary128;
use super::round::{Class, classify, pack_normal};

/// Exact adjacent binary128 bracket for `ln(2)`.
///
/// Verified against 300-bit `2 * atanh(1/3)`.
pub const LN2_LO: Binary128 = Binary128::from_bits(0xf357_93c7_6730_07e5, 0x3ffe_62e4_2fef_a39e);
pub const LN2_HI: Binary128 = Binary128::from_bits(0xf357_93c7_6730_07e6, 0x3ffe_62e4_2fef_a39e);

/// Exact adjacent binary128 bracket for `pi`.
///
/// Verified against 300-bit Machin formula `16*atan(1/5) - 4*atan(1/239)`.
pub const PI_LO: Binary128 = Binary128::from_bits(0x8469_898c_c517_01b8, 0x4000_921f_b544_42d1);
pub const PI_HI: Binary128 = Binary128::from_bits(0x8469_898c_c517_01b9, 0x4000_921f_b544_42d1);

/// Exact adjacent binary128 bracket for `1 / sqrt(pi)`.
pub const INV_SQRT_PI_LO: Binary128 =
    Binary128::from_bits(0xd11a_e3a9_14fe_d7fd, 0x3ffe_20dd_7504_29b6);
pub const INV_SQRT_PI_HI: Binary128 =
    Binary128::from_bits(0xd11a_e3a9_14fe_d7fe, 0x3ffe_20dd_7504_29b6);

#[inline(always)]
fn to_u128(x: Binary128) -> u128 {
    ((x.hi as u128) << 64) | (x.lo as u128)
}

#[inline(always)]
fn from_u128(u: u128) -> Binary128 {
    Binary128 {
        lo: u as u64,
        hi: (u >> 64) as u64,
    }
}

/// Monotonic order key for IEEE binary128 bit patterns (`-NaN < -inf < ... < -0 < +0 < ... < +inf < +NaN`).
#[inline(always)]
fn order_key(x: Binary128) -> u128 {
    let u = to_u128(x);
    if x.sign_bit() != 0 {
        !u
    } else {
        u ^ (1u128 << 127)
    }
}

#[inline]
pub(super) fn total_cmp(a: Binary128, b: Binary128) -> Ordering {
    order_key(a).cmp(&order_key(b))
}

#[inline]
pub(super) fn partial_cmp_num(a: Binary128, b: Binary128) -> Option<Ordering> {
    if a.is_nan() || b.is_nan() {
        return None;
    }
    if a.is_zero() && b.is_zero() {
        return Some(Ordering::Equal);
    }
    Some(order_key(a).cmp(&order_key(b)))
}

#[inline]
pub(super) fn next_up(x: Binary128) -> Binary128 {
    if x.is_nan() || (x.is_infinite() && x.sign_bit() == 0) {
        return x;
    }
    if x.is_zero() {
        return Binary128 { lo: 1, hi: 0 };
    }
    let u = to_u128(x);
    let next = if x.sign_bit() != 0 { u - 1 } else { u + 1 };
    from_u128(next)
}

#[inline]
pub(super) fn next_down(x: Binary128) -> Binary128 {
    if x.is_nan() || (x.is_infinite() && x.sign_bit() != 0) {
        return x;
    }
    if x.is_zero() {
        return Binary128 {
            lo: 1,
            hi: 1u64 << 63,
        };
    }
    let u = to_u128(x);
    let next = if x.sign_bit() != 0 { u + 1 } else { u - 1 };
    from_u128(next)
}

#[inline]
pub(super) fn to_f64_down(x: Binary128) -> f64 {
    if x.is_nan() {
        return f64::NAN;
    }
    if x.is_infinite() {
        return if x.sign_bit() != 0 {
            f64::NEG_INFINITY
        } else {
            f64::INFINITY
        };
    }
    let v = x.to_f64();
    if v == f64::INFINITY {
        return f64::MAX;
    }
    if v == f64::NEG_INFINITY {
        return f64::NEG_INFINITY;
    }
    if Binary128::from_f64(v).gt(x) {
        v.next_down()
    } else {
        v
    }
}

#[inline]
pub(super) fn to_f64_up(x: Binary128) -> f64 {
    if x.is_nan() {
        return f64::NAN;
    }
    if x.is_infinite() {
        return if x.sign_bit() != 0 {
            f64::NEG_INFINITY
        } else {
            f64::INFINITY
        };
    }
    let v = x.to_f64();
    if v == f64::NEG_INFINITY {
        return -f64::MAX;
    }
    if v == f64::INFINITY {
        return f64::INFINITY;
    }
    if Binary128::from_f64(v).lt(x) {
        v.next_up()
    } else {
        v
    }
}

/// Closed outward-rounded binary128 interval `[lo, hi]`.
///
/// Operations use true IEEE 754 binary128 directed rounding (`TowardNegInf` for
/// lower bounds, `TowardPosInf` for upper bounds), guaranteeing optimal tight
/// containment of the exact real value with zero spurious width on exact
/// operations.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Binary128Interval {
    pub lo: Binary128,
    pub hi: Binary128,
}

impl Binary128Interval {
    pub const ZERO: Self = Self {
        lo: Binary128::ZERO,
        hi: Binary128::ZERO,
    };
    pub const ONE: Self = Self {
        lo: Binary128::ONE,
        hi: Binary128::ONE,
    };
    pub const TWO: Self = Self {
        lo: Binary128::TWO,
        hi: Binary128::TWO,
    };
    pub const LN2: Self = Self {
        lo: LN2_LO,
        hi: LN2_HI,
    };
    pub const PI: Self = Self {
        lo: PI_LO,
        hi: PI_HI,
    };
    pub const INV_SQRT_PI: Self = Self {
        lo: INV_SQRT_PI_LO,
        hi: INV_SQRT_PI_HI,
    };

    #[inline]
    pub const fn new(lo: Binary128, hi: Binary128) -> Self {
        Self { lo, hi }
    }

    #[inline]
    pub const fn point(x: Binary128) -> Self {
        Self { lo: x, hi: x }
    }

    #[inline]
    pub fn from_f64(x: f64) -> Self {
        Self::point(Binary128::from_f64(x))
    }

    #[inline]
    pub fn from_u64(x: u64) -> Self {
        Self::point(Binary128::from_u64(x))
    }

    #[inline]
    pub fn from_i64(x: i64) -> Self {
        Self::point(Binary128::from_i64(x))
    }

    #[inline]
    pub fn is_finite(self) -> bool {
        self.lo.is_finite() && self.hi.is_finite()
    }

    #[inline]
    pub fn negate(self) -> Self {
        Self {
            lo: self.hi.neg(),
            hi: self.lo.neg(),
        }
    }

    /// Outward nonnegative interval multiplication (requires `lo >= 0` for both operands).
    #[inline]
    pub fn pmul(self, rhs: Self) -> Self {
        if self.hi.is_zero() || rhs.hi.is_zero() {
            return Self::ZERO;
        }
        let lo = self.lo.mul_down(rhs.lo);
        Self {
            lo: if lo.lt(Binary128::ZERO) {
                Binary128::ZERO
            } else {
                lo
            },
            hi: self.hi.mul_up(rhs.hi),
        }
    }

    /// Outward nonnegative interval division `self / rhs` (requires `self >= 0`, `rhs.lo > 0`).
    #[inline]
    pub fn pdiv(self, rhs: Self) -> Self {
        if self.hi.is_zero() {
            return Self::ZERO;
        }
        let lo = self.lo.div_down(rhs.hi);
        Self {
            lo: if lo.lt(Binary128::ZERO) {
                Binary128::ZERO
            } else {
                lo
            },
            hi: self.hi.div_up(rhs.lo),
        }
    }

    /// Outward square root for nonnegative intervals.
    #[inline]
    pub fn sqrt(self) -> Self {
        if self.lo.lt(Binary128::ZERO) {
            return Self {
                lo: Binary128::NAN,
                hi: Binary128::NAN,
            };
        }
        let lo = if self.lo.is_zero() {
            Binary128::ZERO
        } else {
            self.lo.sqrt_down()
        };
        let hi = if self.hi.is_zero() {
            Binary128::ZERO
        } else {
            self.hi.sqrt_up()
        };
        Self { lo, hi }
    }

    /// Certified outward natural logarithm for strictly positive finite intervals.
    ///
    /// Reduces each endpoint `v = m * 2^e` with `m in [0.707..., 1.415...]` and
    /// evaluates `ln(m) = 2 * atanh((m - 1) / (m + 1))` with an exact positive
    /// geometric tail remainder bound.
    pub fn ln(self) -> Option<Self> {
        if !self.is_finite() || self.lo.le(Binary128::ZERO) || self.hi.lt(self.lo) {
            return None;
        }
        let lo_iv = ln_point(self.lo)?;
        if self.lo == self.hi {
            return Some(lo_iv);
        }
        let hi_iv = ln_point(self.hi)?;
        Some(Self {
            lo: lo_iv.lo,
            hi: hi_iv.hi,
        })
    }

    /// Check `0 < lo`, finite `hi`, and `(hi - lo)_up <= (tol * lo)_down`.
    #[inline]
    pub fn relative_ok(self, tol: Binary128) -> bool {
        if self.lo.le(Binary128::ZERO) || !self.hi.is_finite() {
            return false;
        }
        let width_up = self.hi.sub_up(self.lo);
        let cap_dn = tol.mul_down(self.lo);
        width_up.le(cap_dn)
    }

    /// Narrow outwardly to a binary64 [`Interval`].
    #[inline]
    pub fn to_f64_interval(self) -> Interval {
        Interval {
            lo: self.lo.to_f64_down(),
            hi: self.hi.to_f64_up(),
        }
    }
}

impl Neg for Binary128Interval {
    type Output = Self;

    #[inline]
    fn neg(self) -> Self {
        self.negate()
    }
}

impl Add for Binary128Interval {
    type Output = Self;

    /// Outward interval addition `self + rhs`.
    #[inline]
    fn add(self, rhs: Self) -> Self {
        if self.lo.is_zero() && self.hi.is_zero() {
            return rhs;
        }
        if rhs.lo.is_zero() && rhs.hi.is_zero() {
            return self;
        }
        Self {
            lo: self.lo.add_down(rhs.lo),
            hi: self.hi.add_up(rhs.hi),
        }
    }
}

impl Sub for Binary128Interval {
    type Output = Self;

    /// Outward interval subtraction `self - rhs`.
    #[inline]
    fn sub(self, rhs: Self) -> Self {
        if rhs.lo.is_zero() && rhs.hi.is_zero() {
            return self;
        }
        Self {
            lo: self.lo.sub_down(rhs.hi),
            hi: self.hi.sub_up(rhs.lo),
        }
    }
}

impl Mul for Binary128Interval {
    type Output = Self;

    /// Outward general interval multiplication for arbitrary signs.
    #[inline]
    fn mul(self, rhs: Self) -> Self {
        if (self.lo.is_zero() && self.hi.is_zero()) || (rhs.lo.is_zero() && rhs.hi.is_zero()) {
            return Self::ZERO;
        }
        let lo = self
            .lo
            .mul_down(rhs.lo)
            .min(self.lo.mul_down(rhs.hi))
            .min(self.hi.mul_down(rhs.lo))
            .min(self.hi.mul_down(rhs.hi));
        let hi = self
            .lo
            .mul_up(rhs.lo)
            .max(self.lo.mul_up(rhs.hi))
            .max(self.hi.mul_up(rhs.lo))
            .max(self.hi.mul_up(rhs.hi));
        Self { lo, hi }
    }
}

impl Div for Binary128Interval {
    type Output = Self;

    /// Outward division `self / rhs` where `rhs` does not contain zero.
    #[inline]
    fn div(self, rhs: Self) -> Self {
        if rhs.lo.gt(Binary128::ZERO) {
            if self.lo.ge(Binary128::ZERO) {
                return self.pdiv(rhs);
            }
            if self.hi.le(Binary128::ZERO) {
                return self.negate().pdiv(rhs).negate();
            }
            return Self {
                lo: self.lo.div_down(rhs.lo),
                hi: self.hi.div_up(rhs.lo),
            };
        }
        if rhs.hi.lt(Binary128::ZERO) {
            return self.negate() / rhs.negate();
        }
        Self {
            lo: Binary128::NAN,
            hi: Binary128::NAN,
        }
    }
}

/// Outward enclosure of `atanh(a)` for `0 <= a <= 0.25`.
///
/// Sums 25 odd powers and adds the geometric tail upper bound
/// `a^(2*TERMS + 1) / ((2*TERMS + 1) * (1 - a^2))`, which stays below
/// `2^-131` for `a <= 0.18`.
fn atanh_nonneg(a: Binary128) -> Binary128Interval {
    if a.is_zero() {
        return Binary128Interval::ZERO;
    }
    let a_iv = Binary128Interval::point(a);
    let a2 = a_iv.pmul(a_iv);
    let mut pow = a_iv;
    let mut sum = a_iv;
    const TERMS: u64 = 25;
    for k in 1..TERMS {
        pow = pow.pmul(a2);
        let term = pow.pdiv(Binary128Interval::from_u64(2 * k + 1));
        sum = sum + term;
    }
    let next_pow = pow.pmul(a2);
    let denom = Binary128Interval::ONE - a2;
    let tail = next_pow.pdiv(Binary128Interval::from_u64(2 * TERMS + 1).pmul(denom));
    Binary128Interval {
        lo: sum.lo,
        hi: sum.hi.add_up(tail.hi),
    }
}

/// Outward enclosure of `ln(v)` for strictly positive finite `v`.
///
/// Reduces `m` below `sqrt(2)` so `|t| = |(m - 1)/(m + 1)| < 0.172` and bounds
/// endpoints separately using strict monotonicity of `atanh` on `(-1, 1)`.
fn ln_point(v: Binary128) -> Option<Binary128Interval> {
    if v == Binary128::ONE {
        return Some(Binary128Interval::ZERO);
    }
    let Class::Finite { sign, lsb_exp, sig } = classify(v) else {
        return None;
    };
    if sign != 0 || sig == 0 {
        return None;
    }
    let msb = 127 - sig.leading_zeros() as i32;
    let mut e = lsb_exp + msb;
    let norm_sig = sig << (112 - msb);
    let mut m = pack_normal(0, 0, norm_sig);
    let sqrt2_thresh = Binary128::from_f64(core::f64::consts::SQRT_2);
    if m.gt(sqrt2_thresh) {
        m = pack_normal(0, -1, norm_sig);
        e += 1;
    }
    let m_iv = Binary128Interval::point(m);
    let t = (m_iv - Binary128Interval::ONE) / (m_iv + Binary128Interval::ONE);
    let atanh_lo = if t.lo.sign_bit() != 0 {
        atanh_nonneg(t.lo.neg()).negate().lo
    } else {
        atanh_nonneg(t.lo).lo
    };
    let atanh_hi = if t.hi.sign_bit() != 0 {
        atanh_nonneg(t.hi.neg()).negate().hi
    } else {
        atanh_nonneg(t.hi).hi
    };
    let ln_m = Binary128Interval::new(atanh_lo, atanh_hi) * Binary128Interval::TWO;
    if e == 0 {
        return Some(ln_m);
    }
    let e_ln2 = Binary128Interval::from_i64(i64::from(e)) * Binary128Interval::LN2;
    Some(ln_m + e_ln2)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn next_up_down_roundtrip_and_zero_boundaries() {
        let submin = Binary128 { lo: 1, hi: 0 };
        assert_eq!(Binary128::ZERO.next_up(), submin);
        assert_eq!(Binary128::NEG_ZERO.next_up(), submin);
        assert_eq!(Binary128::ZERO.next_down(), submin.neg());
        assert_eq!(Binary128::ONE.next_up().next_down(), Binary128::ONE);
        assert_eq!(Binary128::ONE.next_down().next_up(), Binary128::ONE);
        assert_eq!(Binary128::INFINITY.next_up(), Binary128::INFINITY);
        assert_eq!(Binary128::NEG_INFINITY.next_down(), Binary128::NEG_INFINITY);
        assert!(Binary128::INFINITY.next_down().is_finite());
        assert!(Binary128::NEG_INFINITY.next_up().is_finite());
    }

    #[test]
    fn to_f64_outward_encloses_exact_value() {
        let third = Binary128::ONE.div(Binary128::from_u64(3));
        let lo = third.to_f64_down();
        let hi = third.to_f64_up();
        assert!(Binary128::from_f64(lo).le(third));
        assert!(Binary128::from_f64(hi).ge(third));
        assert_eq!(lo.next_up(), hi);

        let huge = Binary128::from_f64(f64::MAX).mul(Binary128::TWO);
        assert_eq!(huge.to_f64_down(), f64::MAX);
        assert_eq!(huge.to_f64_up(), f64::INFINITY);
        assert_eq!(huge.neg().to_f64_down(), f64::NEG_INFINITY);
        assert_eq!(huge.neg().to_f64_up(), -f64::MAX);
    }

    #[test]
    fn constants_and_ln_enclose_truth() {
        assert_eq!(LN2_LO.next_up(), LN2_HI);
        assert_eq!(PI_LO.next_up(), PI_HI);
        assert_eq!(INV_SQRT_PI_LO.next_up(), INV_SQRT_PI_HI);

        let ln1 = Binary128Interval::ONE.ln().unwrap();
        assert!(ln1.lo.le(Binary128::ZERO) && ln1.hi.ge(Binary128::ZERO));

        let ln2 = Binary128Interval::TWO.ln().unwrap();
        assert!(ln2.lo.le(LN2_HI) && ln2.hi.ge(LN2_LO));
        assert!(ln2.relative_ok(Binary128::from_f64(1e-30)));

        let ln3 = Binary128Interval::from_u64(3).ln().unwrap();
        let ln6 = Binary128Interval::from_u64(6).ln().unwrap();
        let sum = ln2 + ln3;
        assert!(sum.lo.le(ln6.hi) && ln6.lo.le(sum.hi));

        let prod = Binary128Interval::INV_SQRT_PI
            .pmul(Binary128Interval::INV_SQRT_PI)
            .pmul(Binary128Interval::PI);
        assert!(prod.lo.le(Binary128::ONE) && prod.hi.ge(Binary128::ONE));
    }

    #[test]
    fn directed_binary128_arithmetic_is_exact_and_tight() {
        // Exact operations produce degenerate zero-width intervals.
        let one = Binary128::ONE;
        let two = Binary128::TWO;
        let three = Binary128::from_u64(3);
        let four = Binary128::from_u64(4);
        assert_eq!(one.add_down(two), three);
        assert_eq!(one.add_up(two), three);
        assert_eq!(three.sub_down(one), two);
        assert_eq!(three.sub_up(one), two);
        assert_eq!(two.mul_down(two), four);
        assert_eq!(two.mul_up(two), four);
        assert_eq!(four.div_down(two), two);
        assert_eq!(four.div_up(two), two);
        assert_eq!(four.sqrt_down(), two);
        assert_eq!(four.sqrt_up(), two);
        assert_eq!(two.fma_down(two, one), Binary128::from_u64(5));
        assert_eq!(two.fma_up(two, one), Binary128::from_u64(5));
        assert_eq!(
            Binary128Interval::point(two) * Binary128Interval::point(two),
            Binary128Interval::point(four)
        );
        assert_eq!(
            Binary128Interval::point(four).sqrt(),
            Binary128Interval::point(two)
        );

        // Inexact operations bracket the true value by adjacent binary128 numbers.
        let lo = one.div_down(three);
        let hi = one.div_up(three);
        assert_eq!(lo.next_up(), hi);
        assert!(lo.mul_up(three).le(one));
        assert!(hi.mul_down(three).ge(one));

        let neg_lo = one.neg().div_down(three);
        let neg_hi = one.neg().div_up(three);
        assert_eq!(neg_lo, hi.neg());
        assert_eq!(neg_hi, lo.neg());
        assert_eq!(neg_lo.next_up(), neg_hi);

        let s2_lo = two.sqrt_down();
        let s2_hi = two.sqrt_up();
        assert_eq!(s2_lo.next_up(), s2_hi);
        assert!(s2_lo.mul_up(s2_lo).le(two));
        assert!(s2_hi.mul_down(s2_hi).ge(two));

        // Subnormal underflow toward +inf / -inf returns +-min_subnormal.
        let submin = Binary128 { lo: 1, hi: 0 };
        assert_eq!(submin.mul_down(submin), Binary128::ZERO);
        assert_eq!(submin.mul_up(submin), submin);
        assert_eq!(submin.neg().mul_down(submin), submin.neg());
        assert_eq!(submin.neg().mul_up(submin), Binary128::NEG_ZERO);

        // Overflow returns max_finite or infinity according to sign and direction.
        let max_f = Binary128::INFINITY.next_down();
        assert_eq!(max_f.mul_down(two), max_f);
        assert_eq!(max_f.mul_up(two), Binary128::INFINITY);
        assert_eq!(max_f.neg().mul_down(two), Binary128::NEG_INFINITY);
        assert_eq!(max_f.neg().mul_up(two), max_f.neg());

        // IEEE-754 signed zero for exact cancellation under TowardNegInf.
        assert_eq!(one.sub_down(one).sign_bit(), 1);
        assert_eq!(one.sub_up(one).sign_bit(), 0);
        assert_eq!(Binary128::ZERO.add_down(Binary128::NEG_ZERO).sign_bit(), 1);
        assert_eq!(Binary128::ZERO.add_up(Binary128::NEG_ZERO).sign_bit(), 0);

        // FMA sticky borrow: c - (submin * submin) must strictly drop below c.
        let fma_lo = submin.neg().fma_down(submin, one);
        let fma_hi = submin.neg().fma_up(submin, one);
        assert_eq!(fma_lo, one.next_down());
        assert_eq!(fma_hi, one);
    }
}
