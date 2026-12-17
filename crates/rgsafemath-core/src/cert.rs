// MIT License
// Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>

//! Runtime forward-error bounds, error-class calculus, directed-rounding
//! intervals, and a zero-dependency exact dyadic-rational oracle for auditing
//! floating-point reductions to infinite precision.

#[cfg(not(feature = "std"))]
use alloc::{vec, vec::Vec};

use crate::eft::unit_roundoff;

/// Higham's \(\gamma_n = \frac{n u}{1 - n u}\) for \(n u < 1\), else `f64::INFINITY`.
#[inline]
pub fn gamma(n: usize) -> f64 {
    let nu = (n as f64) * unit_roundoff();
    if nu >= 1.0 {
        return f64::INFINITY;
    }
    nu / (1.0 - nu)
}

/// Forward-error class count \(\mathcal{E}_D\) for subtraction-free positive
/// arithmetic (as used in certified Grassmann–Taksar–Heyman elimination).
///
/// An exact real quantity \(x > 0\) approximated by \(\hat{x}\) in error class
/// \(k\) satisfies \(|\hat{x} - x| \le \gamma_k \, x\) whenever \(k u < 1\).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct ErrorClass(pub u64);

impl ErrorClass {
    /// Exact input (zero rounding operations).
    pub const EXACT: Self = Self(0);

    /// Class of `fl(a * b)` or `fl(a / b)` for positive inputs in classes `self`, `other`.
    #[inline]
    pub const fn mul_or_div(self, other: Self) -> Self {
        Self(self.0.saturating_add(other.0).saturating_add(1))
    }

    /// Class of `fl(a + b)` for positive inputs in classes `self`, `other`.
    #[inline]
    pub const fn add_plain(self, other: Self) -> Self {
        let m = if self.0 >= other.0 { self.0 } else { other.0 };
        Self(m.saturating_add(1))
    }

    /// Class of a `Sum2` compensated sum of `n_terms` positive inputs whose
    /// maximum input class is `max_input`.
    ///
    /// By Ogita–Rump–Oishi (2005), a compensated sum of nonnegative terms adds
    /// at most `1` ulp for `n_terms <= 2` and `2` for `n_terms >= 3` while
    /// `(n_terms - 1) u < 1/2`.
    #[inline]
    pub const fn sum2_positive(max_input: Self, n_terms: usize) -> Self {
        let overhead = if n_terms <= 1 {
            0
        } else if n_terms == 2 {
            1
        } else {
            2
        };
        Self(max_input.0.saturating_add(overhead))
    }

    /// Relative forward-error upper bound \(\gamma_k\).
    #[inline]
    pub fn rel_bound(self) -> f64 {
        gamma(self.0 as usize)
    }
}

/// Directed-rounding closed interval `[lo, hi]` with outward ULP widening,
/// subnormal underflow safety, and NaN propagation.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Interval {
    /// Guaranteed lower bound.
    pub lo: f64,
    /// Guaranteed upper bound.
    pub hi: f64,
}

impl Interval {
    /// Degenerate point interval `[x, x]`.
    #[inline]
    pub const fn point(x: f64) -> Self {
        Self { lo: x, hi: x }
    }

    /// Construct `[lo, hi]` (if either is NaN, both become NaN).
    #[inline]
    pub fn new(lo: f64, hi: f64) -> Self {
        if lo.is_nan() || hi.is_nan() {
            Self {
                lo: f64::NAN,
                hi: f64::NAN,
            }
        } else {
            Self {
                lo: lo.min(hi),
                hi: lo.max(hi),
            }
        }
    }

    /// `true` if both endpoints are finite.
    #[inline]
    pub fn is_finite(self) -> bool {
        self.lo.is_finite() && self.hi.is_finite()
    }

    /// `true` if the interval is identically `[0.0, 0.0]`.
    #[inline]
    pub fn is_zero(self) -> bool {
        self.lo == 0.0 && self.hi == 0.0
    }

    /// Interval width `hi - lo`.
    #[inline]
    pub fn width(self) -> f64 {
        self.hi - self.lo
    }

    /// Midpoint `0.5 * (lo + hi)`.
    #[inline]
    pub fn midpoint(self) -> f64 {
        0.5 * (self.lo + self.hi)
    }

    /// Outward rounding enclosure of a single rounded binary64 operation.
    #[inline]
    pub fn widen(p: f64) -> Self {
        if p == 0.0 {
            return Self::point(0.0);
        }
        if !p.is_finite() {
            return Self { lo: p, hi: p };
        }
        let mag = (unit_roundoff() * p.abs()).next_up();
        Self {
            lo: (p - mag).next_down(),
            hi: (p + mag).next_up(),
        }
    }

    /// Outwardly inflate both endpoints by `radius >= 0`.
    #[inline]
    pub fn inflate(self, radius: f64) -> Self {
        if radius == 0.0 {
            return self;
        }
        let r = radius.abs();
        Self {
            lo: (self.lo - r).next_down(),
            hi: (self.hi + r).next_up(),
        }
    }

    /// Hull (join) of two intervals, propagating NaNs strictly.
    #[inline]
    pub fn join(self, other: Self) -> Self {
        if self.lo.is_nan() || self.hi.is_nan() || other.lo.is_nan() || other.hi.is_nan() {
            return Self {
                lo: f64::NAN,
                hi: f64::NAN,
            };
        }
        Self {
            lo: self.lo.min(other.lo),
            hi: self.hi.max(other.hi),
        }
    }

    /// Negation `[-hi, -lo]`.
    #[inline]
    pub fn negate(self) -> Self {
        Self {
            lo: -self.hi,
            hi: -self.lo,
        }
    }

    /// Verified interval addition `self + other`.
    #[inline]
    pub fn add_interval(self, other: Self) -> Self {
        if other.is_zero() {
            return self;
        }
        if self.is_zero() {
            return other;
        }
        Self::widen(self.lo + other.lo).join(Self::widen(self.hi + other.hi))
    }

    /// Verified interval subtraction `self - other`.
    #[inline]
    pub fn sub_interval(self, other: Self) -> Self {
        self.add_interval(other.negate())
    }

    /// Verified interval multiplication `self * other` (subnormal-underflow safe).
    #[inline]
    pub fn mul_interval(self, other: Self) -> Self {
        if (self.is_zero() && other.is_finite()) || (other.is_zero() && self.is_finite()) {
            return Self::point(0.0);
        }
        let mut acc = Self {
            lo: f64::INFINITY,
            hi: f64::NEG_INFINITY,
        };
        for x in [self.lo, self.hi] {
            for y in [other.lo, other.hi] {
                let p = x * y;
                let prod = if p == 0.0 && x != 0.0 && y != 0.0 {
                    Self {
                        lo: (-0.0_f64).next_down(),
                        hi: 0.0_f64.next_up(),
                    }
                } else {
                    Self::widen(p)
                };
                acc = acc.join(prod);
            }
        }
        acc
    }

    /// Verified division by a nonzero finite scalar `d`.
    #[inline]
    pub fn div_scalar(self, d: f64) -> Self {
        if d == 0.0 || !d.is_finite() {
            return Self {
                lo: f64::NAN,
                hi: f64::NAN,
            };
        }
        let lo_q = self.lo / d;
        let hi_q = self.hi / d;
        let lo_iv = if lo_q == 0.0 && self.lo != 0.0 {
            Self {
                lo: (-0.0_f64).next_down(),
                hi: 0.0_f64.next_up(),
            }
        } else {
            Self::widen(lo_q)
        };
        let hi_iv = if hi_q == 0.0 && self.hi != 0.0 {
            Self {
                lo: (-0.0_f64).next_down(),
                hi: 0.0_f64.next_up(),
            }
        } else {
            Self::widen(hi_q)
        };
        lo_iv.join(hi_iv)
    }

    /// Rigorous interval enclosure of a dot product `sum_i x_i * y_i`.
    pub fn dot_enclosure(x: &[f64], y: &[f64]) -> Self {
        assert_eq!(x.len(), y.len());
        let mut acc = Self::point(0.0);
        for (&a, &b) in x.iter().zip(y.iter()) {
            acc = acc + Self::point(a) * Self::point(b);
        }
        acc
    }
}

impl core::ops::Neg for Interval {
    type Output = Self;
    #[inline]
    fn neg(self) -> Self {
        self.negate()
    }
}

impl core::ops::Add for Interval {
    type Output = Self;
    #[inline]
    fn add(self, rhs: Self) -> Self {
        self.add_interval(rhs)
    }
}

impl core::ops::Sub for Interval {
    type Output = Self;
    #[inline]
    fn sub(self, rhs: Self) -> Self {
        self.sub_interval(rhs)
    }
}

impl core::ops::Mul for Interval {
    type Output = Self;
    #[inline]
    fn mul(self, rhs: Self) -> Self {
        self.mul_interval(rhs)
    }
}

// ============================================================================
// Zero-dependency exact dyadic-rational oracle for infinite-precision audits
// ============================================================================

/// Unsigned big integer (base \(2^{64}\) little-endian limbs) for exact
/// IEEE-754 dyadic-rational oracle audits without external C libraries.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
struct BigUInt {
    limbs: Vec<u64>,
}

impl BigUInt {
    fn zero() -> Self {
        Self { limbs: Vec::new() }
    }

    fn from_u128(v: u128) -> Self {
        if v == 0 {
            return Self::zero();
        }
        let lo = v as u64;
        let hi = (v >> 64) as u64;
        if hi == 0 {
            Self { limbs: vec![lo] }
        } else {
            Self {
                limbs: vec![lo, hi],
            }
        }
    }

    fn trim(&mut self) {
        while self.limbs.last() == Some(&0) {
            self.limbs.pop();
        }
    }

    fn is_zero(&self) -> bool {
        self.limbs.is_empty()
    }

    fn shl(&self, bits: usize) -> Self {
        if self.is_zero() || bits == 0 {
            return self.clone();
        }
        let word_shift = bits / 64;
        let bit_shift = bits % 64;
        let mut out = vec![0u64; word_shift + self.limbs.len() + 1];
        if bit_shift == 0 {
            out[word_shift..word_shift + self.limbs.len()].copy_from_slice(&self.limbs);
        } else {
            let mut carry = 0u64;
            for (i, &w) in self.limbs.iter().enumerate() {
                out[word_shift + i] = (w << bit_shift) | carry;
                carry = w >> (64 - bit_shift);
            }
            out[word_shift + self.limbs.len()] = carry;
        }
        let mut res = Self { limbs: out };
        res.trim();
        res
    }

    fn cmp_mag(&self, other: &Self) -> core::cmp::Ordering {
        if self.limbs.len() != other.limbs.len() {
            return self.limbs.len().cmp(&other.limbs.len());
        }
        for (&a, &b) in self.limbs.iter().rev().zip(other.limbs.iter().rev()) {
            if a != b {
                return a.cmp(&b);
            }
        }
        core::cmp::Ordering::Equal
    }

    fn add(&self, other: &Self) -> Self {
        let len = self.limbs.len().max(other.limbs.len());
        let mut out = Vec::with_capacity(len + 1);
        let mut carry = 0u128;
        for i in 0..len {
            let a = self.limbs.get(i).copied().unwrap_or(0) as u128;
            let b = other.limbs.get(i).copied().unwrap_or(0) as u128;
            let s = a + b + carry;
            out.push(s as u64);
            carry = s >> 64;
        }
        if carry != 0 {
            out.push(carry as u64);
        }
        let mut res = Self { limbs: out };
        res.trim();
        res
    }

    /// Requires `self >= other`.
    fn sub(&self, other: &Self) -> Self {
        let mut out = Vec::with_capacity(self.limbs.len());
        let mut borrow = 0i128;
        for (i, &limb) in self.limbs.iter().enumerate() {
            let a = limb as i128;
            let b = other.limbs.get(i).copied().unwrap_or(0) as i128;
            let diff = a - b - borrow;
            if diff < 0 {
                out.push((diff + (1i128 << 64)) as u64);
                borrow = 1;
            } else {
                out.push(diff as u64);
                borrow = 0;
            }
        }
        let mut res = Self { limbs: out };
        res.trim();
        res
    }

    fn bit_len(&self) -> usize {
        if let Some(&top) = self.limbs.last() {
            (self.limbs.len() - 1) * 64 + (64 - top.leading_zeros() as usize)
        } else {
            0
        }
    }

    /// Extract the top 54 bits for round-to-nearest-even conversion to `f64`,
    /// returning `(mantissa_53bit, exp_shift, sticky_round_up)`.
    fn to_f64_with_exp(&self, exp2: i32, neg: bool) -> f64 {
        if self.is_zero() {
            return if neg { -0.0 } else { 0.0 };
        }
        let bl = self.bit_len();
        // Exact value is `self * 2^exp2`. Normalized exponent is `e = exp2 + (bl as i32 - 1)`.
        let e = exp2 + (bl as i32 - 1);
        if e > 1023 {
            return if neg {
                f64::NEG_INFINITY
            } else {
                f64::INFINITY
            };
        }
        // Number of bits to shift right so top bit sits at bit 52 (or subnormal position).
        let target_lsb_bit = if e >= -1022 {
            bl as i32 - 53
        } else {
            // Subnormal: bit 0 represents 2^-1074
            -1074 - exp2
        };
        let (mant, round_up) = if target_lsb_bit <= 0 {
            let sh = (-target_lsb_bit) as usize;
            let shifted = self.shl(sh);
            let lo = shifted.limbs.first().copied().unwrap_or(0);
            (lo, false)
        } else {
            let sh = target_lsb_bit as usize;
            let q = self.shr(sh);
            let mant = q.limbs.first().copied().unwrap_or(0);
            let half_bit = self.get_bit(sh - 1);
            let sticky = self.any_bit_below(sh - 1);
            let round_up = half_bit && (sticky || ((mant & 1) == 1));
            (mant, round_up)
        };
        let mut m = mant + u64::from(round_up);
        let mut biased_e: i32 = if e >= -1022 { e + 1023 } else { 0 };
        if biased_e == 0 {
            if m >= (1u64 << 52) {
                biased_e = 1;
            }
        } else if m >= (1u64 << 53) {
            m >>= 1;
            biased_e += 1;
            if biased_e >= 2047 {
                return if neg {
                    f64::NEG_INFINITY
                } else {
                    f64::INFINITY
                };
            }
        }
        let sign = if neg { 1u64 << 63 } else { 0 };
        let bits = sign | ((biased_e as u64) << 52) | (m & ((1u64 << 52) - 1));
        f64::from_bits(bits)
    }

    fn shr(&self, bits: usize) -> Self {
        let word_shift = bits / 64;
        if word_shift >= self.limbs.len() {
            return Self::zero();
        }
        let bit_shift = bits % 64;
        let mut out = Vec::with_capacity(self.limbs.len() - word_shift);
        if bit_shift == 0 {
            out.extend_from_slice(&self.limbs[word_shift..]);
        } else {
            for i in word_shift..self.limbs.len() {
                let lo = self.limbs[i] >> bit_shift;
                let hi = if i + 1 < self.limbs.len() {
                    self.limbs[i + 1] << (64 - bit_shift)
                } else {
                    0
                };
                out.push(lo | hi);
            }
        }
        let mut res = Self { limbs: out };
        res.trim();
        res
    }

    fn get_bit(&self, bit: usize) -> bool {
        let w = bit / 64;
        let b = bit % 64;
        if w >= self.limbs.len() {
            false
        } else {
            ((self.limbs[w] >> b) & 1) != 0
        }
    }

    fn any_bit_below(&self, bit: usize) -> bool {
        if bit == 0 {
            return false;
        }
        let full_words = bit / 64;
        for &limb in self.limbs.iter().take(full_words.min(self.limbs.len())) {
            if limb != 0 {
                return true;
            }
        }
        let rem = bit % 64;
        if rem > 0 && full_words < self.limbs.len() {
            let mask = (1u64 << rem) - 1;
            if (self.limbs[full_words] & mask) != 0 {
                return true;
            }
        }
        false
    }
}

/// Decompose a finite `f64` into exact `(neg, significand_u64, exp2_i32)`
/// such that `x = (-1)^neg * significand * 2^exp2`.
#[inline]
fn decode_f64(x: f64) -> (bool, u64, i32) {
    let bits = x.to_bits();
    let neg = (bits >> 63) != 0;
    let biased = ((bits >> 52) & 0x7ff) as i32;
    let frac = bits & ((1u64 << 52) - 1);
    if biased == 0 {
        (neg, frac, -1074)
    } else {
        (neg, (1u64 << 52) | frac, biased - 1023 - 52)
    }
}

/// Exact infinite-precision sum of finite `f64` values, correctly rounded once
/// to nearest even (IEEE-754) at the very end.
///
/// Serves as a portable, zero-dependency reference oracle equivalent to
/// infinite-precision MPFR for auditing compensated summation kernels.
pub fn exact_sum_f64(values: &[f64]) -> f64 {
    let mut terms: Vec<(bool, u128, i32)> = Vec::with_capacity(values.len());
    let mut min_exp = i32::MAX;
    for &x in values {
        if !x.is_finite() {
            return values.iter().copied().sum();
        }
        if x == 0.0 {
            continue;
        }
        let (neg, m, e) = decode_f64(x);
        min_exp = min_exp.min(e);
        terms.push((neg, u128::from(m), e));
    }
    if terms.is_empty() {
        return 0.0;
    }
    sum_dyadic_terms(&terms, min_exp)
}

/// Exact infinite-precision dot product of finite `f64` slices, correctly
/// rounded once to nearest even at the end.
pub fn exact_dot_f64(x: &[f64], y: &[f64]) -> f64 {
    assert_eq!(x.len(), y.len());
    let mut terms: Vec<(bool, u128, i32)> = Vec::with_capacity(x.len());
    let mut min_exp = i32::MAX;
    for (&a, &b) in x.iter().zip(y.iter()) {
        if !a.is_finite() || !b.is_finite() {
            return f64::NAN;
        }
        if a == 0.0 || b == 0.0 {
            continue;
        }
        let (na, ma, ea) = decode_f64(a);
        let (nb, mb, eb) = decode_f64(b);
        let e = ea + eb;
        min_exp = min_exp.min(e);
        terms.push((na ^ nb, u128::from(ma) * u128::from(mb), e));
    }
    if terms.is_empty() {
        return 0.0;
    }
    sum_dyadic_terms(&terms, min_exp)
}

fn sum_dyadic_terms(terms: &[(bool, u128, i32)], min_exp: i32) -> f64 {
    let mut pos = BigUInt::zero();
    let mut neg = BigUInt::zero();
    for &(is_neg, m, e) in terms {
        let shift = (e - min_exp) as usize;
        let v = BigUInt::from_u128(m).shl(shift);
        if is_neg {
            neg = neg.add(&v);
        } else {
            pos = pos.add(&v);
        }
    }
    match pos.cmp_mag(&neg) {
        core::cmp::Ordering::Equal => 0.0,
        core::cmp::Ordering::Greater => pos.sub(&neg).to_f64_with_exp(min_exp, false),
        core::cmp::Ordering::Less => neg.sub(&pos).to_f64_with_exp(min_exp, true),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::eft::{dot2, sum_k, sum2};

    #[test]
    fn exact_oracle_handles_extreme_cancellation() {
        let v = [1.0e100, 1.0e50, 1.0, 1.0e-50, -1.0e100, -1.0e50, -1.0];
        assert_eq!(exact_sum_f64(&v), 1.0e-50);
    }

    #[test]
    fn exact_dot_oracle_matches_dot2_on_ill_conditioned_vector() {
        let x = [1.0e8, 1.0, 0.25, -1.0e8];
        let y = [1.0e8, 1.0, 4.0, 1.0e8];
        assert_eq!(exact_dot_f64(&x, &y), 2.0);
        assert_eq!(dot2(&x, &y), 2.0);
    }

    #[test]
    fn interval_dot_encloses_exact_oracle() {
        let x = [0.1, -0.2, 0.3, -0.4, 0.5, 0.6];
        let y = [1.3, 0.7, -0.2, 0.4, -1.1, 0.25];
        let exact = exact_dot_f64(&x, &y);
        let iv = Interval::dot_enclosure(&x, &y);
        assert!(iv.lo <= exact && exact <= iv.hi);
    }

    #[test]
    fn sum_k_matches_exact_oracle_on_cond_1e35() {
        let v = [1.0e35, 1.0e18, 3.5, -1.0e35, -1.0e18];
        assert_eq!(sum_k(&v, 4), exact_sum_f64(&v));
        assert_ne!(sum2(&v), exact_sum_f64(&v));
    }

    #[test]
    fn error_class_arithmetic() {
        let c = ErrorClass::EXACT.mul_or_div(ErrorClass::EXACT);
        assert_eq!(c, ErrorClass(1));
        let s = ErrorClass::sum2_positive(c, 100);
        assert_eq!(s, ErrorClass(3));
        assert!(s.rel_bound() < 4.0e-16);
    }
}
