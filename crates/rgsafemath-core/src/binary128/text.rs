// MIT License
// Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>

//! Decimal and hexadecimal conversion that does not pass through binary64.
//!
//! Decimal values are `mantissa * 10^exponent`. Powers of ten are computed as
//! `5^k * 2^k`, and the rounding step is the same nearest-even rule as the
//! arithmetic. Hexadecimal values are exact dyadics.

use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;

use super::Binary128;
use super::round::{Class, RoundMode, classify, round_mag, zero};
use super::u256::U256;

const LOG10_2_2_64: u128 = 5_553_023_288_523_357_132;
const DIGITS: i32 = 36;

pub(super) fn parse(input: &str) -> Option<Binary128> {
    let s = input.trim();
    if s.is_empty() {
        return None;
    }
    let (sign, rest) = split_sign(s)?;
    let lower = rest.as_bytes();
    if eq_ignore(lower, b"nan") {
        return Some(Binary128::NAN);
    }
    if eq_ignore(lower, b"inf") || eq_ignore(lower, b"infinity") {
        return Some(inf(sign));
    }
    if rest.len() >= 2
        && rest.as_bytes()[0] == b'0'
        && (rest.as_bytes()[1] == b'x' || rest.as_bytes()[1] == b'X')
    {
        return parse_hex(sign, &rest[2..]);
    }
    parse_decimal(sign, rest)
}

pub(super) fn format_hex(x: Binary128) -> String {
    match classify(x) {
        Class::Nan(_) => String::from("nan"),
        Class::Inf(0) => String::from("inf"),
        Class::Inf(_) => String::from("-inf"),
        Class::Zero(0) => String::from("0x0p+0"),
        Class::Zero(_) => String::from("-0x0p+0"),
        Class::Finite { sign, lsb_exp, sig } => {
            let msb = 127 - sig.leading_zeros();
            let msb_exp = lsb_exp + msb as i32;
            let mut out = String::new();
            if sign != 0 {
                out.push('-');
            }
            out.push_str("0x1");
            let below = msb;
            if below > 0 {
                let frac = sig & ((1u128 << below) - 1);
                let nibbles = below.div_ceil(4);
                let pad = nibbles * 4 - below;
                let aligned = frac << pad;
                let mut digits = alloc::vec::Vec::with_capacity(nibbles as usize);
                let top = (nibbles - 1) * 4;
                for i in 0..nibbles {
                    let shift = top - i * 4;
                    digits.push(((aligned >> shift) & 0xf) as u8);
                }
                while digits.last().is_some_and(|d| *d == 0) {
                    digits.pop();
                }
                if !digits.is_empty() {
                    out.push('.');
                    for d in digits {
                        out.push(hex_digit(d));
                    }
                }
            }
            out.push('p');
            push_signed(&mut out, msb_exp);
            out
        }
    }
}

pub(super) fn format_decimal(x: Binary128) -> String {
    match classify(x) {
        Class::Nan(_) => String::from("nan"),
        Class::Inf(0) => String::from("inf"),
        Class::Inf(_) => String::from("-inf"),
        Class::Zero(0) => String::from("0e+0"),
        Class::Zero(_) => String::from("-0e+0"),
        Class::Finite { sign, lsb_exp, sig } => {
            let msb = 127 - sig.leading_zeros() as i32;
            let msb_exp = lsb_exp + msb;
            let mut exp10 = floor_log10_pow2(msb_exp);
            let mut guard = 0;
            while guard < 6 {
                guard += 1;
                let scale = exp10 - (DIGITS - 1);
                let q = scaled_integer(sig, lsb_exp, scale);
                let digits = q.decimal_digits();
                if digits.len() > DIGITS as usize {
                    exp10 += 1;
                    continue;
                }
                if digits.len() < DIGITS as usize {
                    exp10 -= 1;
                    continue;
                }
                return render_scientific(sign, &digits, exp10);
            }
            format_hex(x)
        }
    }
}

fn render_scientific(sign: u32, digits: &[u8], exp10: i32) -> String {
    let mut out = String::new();
    if sign != 0 {
        out.push('-');
    }
    out.push(char::from(b'0' + digits[0]));
    out.push('.');
    for &d in &digits[1..] {
        out.push(char::from(b'0' + d));
    }
    out.push('e');
    push_signed(&mut out, exp10);
    out
}

fn push_signed(out: &mut String, exp: i32) {
    if exp < 0 {
        out.push('-');
        push_u32(out, exp.unsigned_abs());
    } else {
        out.push('+');
        push_u32(out, exp as u32);
    }
}

fn push_u32(out: &mut String, mut v: u32) {
    let mut buf = [0u8; 10];
    let mut n = 0;
    if v == 0 {
        out.push('0');
        return;
    }
    while v > 0 {
        buf[n] = (v % 10) as u8;
        n += 1;
        v /= 10;
    }
    while n > 0 {
        n -= 1;
        out.push(char::from(b'0' + buf[n]));
    }
}

fn floor_log10_pow2(msb_exp: i32) -> i32 {
    if msb_exp >= 0 {
        ((msb_exp as u128 * LOG10_2_2_64) >> 64) as i32
    } else {
        let mag = (-msb_exp) as u128 * LOG10_2_2_64;
        let ceil = (mag + (1u128 << 64) - 1) >> 64;
        -(ceil as i32)
    }
}

fn scaled_integer(sig: u128, lsb_exp: i32, scale: i32) -> Big {
    if scale >= 0 {
        let den_pow = pow5(scale as u32);
        let sh = lsb_exp - scale;
        if sh >= 0 {
            let num = Big::from_u128(sig).shl_bits(sh as u32);
            div_round(&num, &den_pow)
        } else {
            let den = den_pow.shl_bits((-sh) as u32);
            div_round(&Big::from_u128(sig), &den)
        }
    } else {
        let k = (-scale) as u32;
        let num = Big::from_u128(sig).mul_big(&pow5(k));
        let sh = lsb_exp + (-scale);
        if sh >= 0 {
            num.shl_bits(sh as u32)
        } else {
            shr_round(&num, (-sh) as u32)
        }
    }
}

fn split_sign(s: &str) -> Option<(u32, &str)> {
    let b = s.as_bytes();
    if b[0] == b'+' {
        Some((0, &s[1..]))
    } else if b[0] == b'-' {
        Some((1, &s[1..]))
    } else {
        Some((0, s))
    }
}

fn eq_ignore(s: &[u8], lit: &[u8]) -> bool {
    s.len() == lit.len() && s.iter().zip(lit).all(|(a, b)| a.to_ascii_lowercase() == *b)
}

/// Leading decimal limbs kept before later digits become a sticky residue.
/// The longest binary128 midpoint integer is `(2^113 - 1) * 5^16495`,
/// which occupies 601 limbs, so every such midpoint is kept whole.
const DECIMAL_LIMBS: usize = 640;

fn parse_decimal(sign: u32, s: &str) -> Option<Binary128> {
    let b = s.as_bytes();
    let mut i = 0;
    let mut mant = Big::zero();
    let mut saw_digit = false;
    let mut frac_digits: i64 = 0;
    let mut dropped: i64 = 0;
    let mut sticky = false;
    let mut after_dot = false;
    while i < b.len() {
        let c = b[i];
        if c == b'.' {
            if after_dot {
                return None;
            }
            after_dot = true;
            i += 1;
            continue;
        }
        if c == b'e' || c == b'E' {
            break;
        }
        if !c.is_ascii_digit() {
            return None;
        }
        saw_digit = true;
        if after_dot {
            frac_digits = frac_digits.saturating_add(1);
        }
        if mant.limb_len() >= DECIMAL_LIMBS {
            // Later digits scale the value and add a sticky residue.
            dropped = dropped.saturating_add(1);
            sticky |= c != b'0';
        } else {
            mant = mant.mul_small(10).add_small(u64::from(c - b'0'));
        }
        i += 1;
    }
    if !saw_digit {
        return None;
    }
    let mut exp10: i64 = 0;
    if i < b.len() {
        i += 1;
        if i >= b.len() {
            return None;
        }
        let exp_sign = if b[i] == b'+' {
            i += 1;
            1
        } else if b[i] == b'-' {
            i += 1;
            -1
        } else {
            1
        };
        if i >= b.len() {
            return None;
        }
        let mut exp_acc: i64 = 0;
        let mut saw_exp = false;
        while i < b.len() {
            if !b[i].is_ascii_digit() {
                return None;
            }
            saw_exp = true;
            exp_acc = exp_acc
                .saturating_mul(10)
                .saturating_add(i64::from(b[i] - b'0'));
            i += 1;
        }
        if !saw_exp {
            return None;
        }
        exp10 = exp_acc.saturating_mul(exp_sign);
    }
    let exp10 = exp10.saturating_sub(frac_digits).saturating_add(dropped);
    if mant.is_zero() {
        return Some(zero(sign));
    }
    Some(from_sci(sign, &mant, exp10, sticky))
}

fn parse_hex(sign: u32, s: &str) -> Option<Binary128> {
    let b = s.as_bytes();
    let mut i = 0;
    let mut mant = Big::zero();
    let mut saw = false;
    let mut frac_bits: i64 = 0;
    let mut after = false;
    while i < b.len() {
        let c = b[i];
        if c == b'.' {
            if after {
                return None;
            }
            after = true;
            i += 1;
            continue;
        }
        if c == b'p' || c == b'P' {
            break;
        }
        let dig = hex_val(c)?;
        saw = true;
        if after {
            frac_bits = frac_bits.saturating_add(4);
        }
        mant = mant.shl_bits(4).add_small(u64::from(dig));
        i += 1;
    }
    if !saw {
        return None;
    }
    let mut exp2: i64 = 0;
    if i < b.len() {
        i += 1;
        if i >= b.len() {
            return None;
        }
        let exp_sign = if b[i] == b'+' {
            i += 1;
            1
        } else if b[i] == b'-' {
            i += 1;
            -1
        } else {
            1
        };
        if i >= b.len() || !b[i].is_ascii_digit() {
            return None;
        }
        let mut acc: i64 = 0;
        while i < b.len() {
            if !b[i].is_ascii_digit() {
                return None;
            }
            acc = acc
                .saturating_mul(10)
                .saturating_add(i64::from(b[i] - b'0'));
            i += 1;
        }
        exp2 = acc.saturating_mul(exp_sign);
    }
    if mant.is_zero() {
        return Some(zero(sign));
    }
    let shift = exp2.saturating_sub(frac_bits);
    Some(round_big(sign, &mant, shift, false))
}

fn from_sci(sign: u32, mant: &Big, exp10: i64, extra_sticky: bool) -> Binary128 {
    if far_overflow(mant, exp10) {
        return inf(sign);
    }
    if far_underflow(mant, exp10) {
        return zero(sign);
    }
    if exp10 >= 0 {
        let p = mant.mul_big(&pow5(exp10 as u32));
        return round_big(sign, &p, exp10, extra_sticky);
    }
    let k = (-exp10) as u32;
    let den = pow5(k);
    round_ratio(sign, mant, &den, exp10, extra_sticky)
}

fn far_log2(mant: &Big, exp10: i64) -> i64 {
    let bits = i64::try_from(mant.bit_len()).unwrap_or(i64::MAX);
    // Clamp first so the product with 3_321_928 stays inside i64.
    let e = exp10.clamp(-1_000_000, 1_000_000);
    bits.saturating_add((e * 3_321_928) / 1_000_000)
}

fn far_overflow(mant: &Big, exp10: i64) -> bool {
    // bit length of mant * 10^exp10 is far above 2^16383.
    far_log2(mant, exp10) > 20_000
}

fn far_underflow(mant: &Big, exp10: i64) -> bool {
    far_log2(mant, exp10) < -20_000
}

fn round_ratio(sign: u32, num: &Big, den: &Big, exp2: i64, extra_sticky: bool) -> Binary128 {
    let nb = num.bit_len().max(1) as u32;
    let db = den.bit_len().max(1) as u32;
    let mut r = 140u32.saturating_add(db).saturating_sub(nb);
    for _ in 0..8 {
        let shifted = num.shl_bits(r);
        let (q, rem) = shifted.divmod(den);
        let sticky = extra_sticky || !rem.is_zero();
        if q.bit_len() >= 120 || rem.is_zero() {
            return round_big(sign, &q, exp2.saturating_sub(i64::from(r)), sticky);
        }
        r = r.saturating_add(64);
    }
    zero(sign)
}

fn round_big(sign: u32, p: &Big, shift: i64, sticky: bool) -> Binary128 {
    let bits = p.bit_len();
    if bits == 0 {
        return zero(sign);
    }
    let msb_exp = shift.saturating_add(i64::try_from(bits).unwrap_or(i64::MAX) - 1);
    if msb_exp > 20_000 {
        return inf(sign);
    }
    if msb_exp < -20_000 {
        return zero(sign);
    }
    if bits <= 256 {
        return round_mag(
            sign,
            shift as i32,
            p.low_u256(),
            sticky,
            RoundMode::NearestEven,
        );
    }
    let drop = bits - 256;
    let mag = p.top_u256(256);
    let lost = sticky || p.any_below(drop);
    // A leading-bit exponent past 20000 of either sign already returned.
    // This exponent therefore fits in `i32`.
    let exp0 = shift + drop as i64;
    round_mag(sign, exp0 as i32, mag, lost, RoundMode::NearestEven)
}

fn div_round(num: &Big, den: &Big) -> Big {
    if den.is_zero() {
        return Big::zero();
    }
    let (q, rem) = num.divmod(den);
    if rem.is_zero() {
        return q;
    }
    let twice = rem.shl_bits(1);
    match twice.cmp_big(den) {
        core::cmp::Ordering::Less => q,
        core::cmp::Ordering::Greater => q.add_small(1),
        core::cmp::Ordering::Equal => {
            if q.low_bit() {
                q.add_small(1)
            } else {
                q
            }
        }
    }
}

fn shr_round(num: &Big, sh: u32) -> Big {
    if sh == 0 {
        return num.clone();
    }
    if sh as u64 >= num.bit_len() {
        let round_bit = num.bit(u64::from(sh - 1));
        let sticky = num.any_below(u64::from(sh - 1));
        return if round_bit && sticky {
            Big::from_u64(1)
        } else {
            Big::zero()
        };
    }
    let round_bit = num.bit(u64::from(sh - 1));
    let sticky = num.any_below(u64::from(sh - 1));
    let q = num.shr_bits(sh);
    if round_bit && (sticky || q.low_bit()) {
        q.add_small(1)
    } else {
        q
    }
}

fn pow5(k: u32) -> Big {
    let mut result = Big::from_u64(1);
    let mut base = Big::from_u64(5);
    let mut e = k;
    while e > 0 {
        if e & 1 == 1 {
            result = result.mul_big(&base);
        }
        e >>= 1;
        if e > 0 {
            base = base.mul_big(&base);
        }
    }
    result
}

fn inf(sign: u32) -> Binary128 {
    Binary128 {
        lo: 0,
        hi: (u64::from(sign) << 63) | 0x7fff_0000_0000_0000,
    }
}

fn hex_digit(d: u8) -> char {
    char::from(if d < 10 { b'0' + d } else { b'a' + (d - 10) })
}

fn hex_val(c: u8) -> Option<u8> {
    match c {
        b'0'..=b'9' => Some(c - b'0'),
        b'a'..=b'f' => Some(c - b'a' + 10),
        b'A'..=b'F' => Some(c - b'A' + 10),
        _ => None,
    }
}

#[derive(Clone)]
struct Big {
    limbs: Vec<u64>,
}

impl Big {
    fn zero() -> Self {
        Self { limbs: Vec::new() }
    }

    fn from_u64(v: u64) -> Self {
        if v == 0 {
            Self::zero()
        } else {
            Self {
                limbs: alloc::vec![v],
            }
        }
    }

    fn from_u128(v: u128) -> Self {
        let lo = v as u64;
        let hi = (v >> 64) as u64;
        let mut limbs = Vec::new();
        if lo != 0 || hi != 0 {
            limbs.push(lo);
        }
        if hi != 0 {
            limbs.push(hi);
        }
        Self { limbs }
    }

    fn is_zero(&self) -> bool {
        self.limbs.iter().all(|l| *l == 0)
    }

    fn limb_len(&self) -> usize {
        self.limbs.len()
    }

    fn bit_len(&self) -> u64 {
        for (i, limb) in self.limbs.iter().enumerate().rev() {
            if *limb != 0 {
                return (i as u64) * 64 + (64 - limb.leading_zeros() as u64);
            }
        }
        0
    }

    fn bit(&self, index: u64) -> bool {
        let limb = (index / 64) as usize;
        if limb >= self.limbs.len() {
            return false;
        }
        ((self.limbs[limb] >> (index % 64)) & 1) == 1
    }

    fn low_bit(&self) -> bool {
        self.limbs.first().is_some_and(|l| l & 1 == 1)
    }

    fn any_below(&self, bits: u64) -> bool {
        if bits == 0 {
            return false;
        }
        let full = (bits / 64) as usize;
        for (i, limb) in self.limbs.iter().enumerate() {
            if i < full {
                if *limb != 0 {
                    return true;
                }
            } else if i == full {
                let rem = bits % 64;
                if rem != 0 && limb & ((1u64 << rem) - 1) != 0 {
                    return true;
                }
                return false;
            } else {
                return false;
            }
        }
        false
    }

    fn mul_small(&self, m: u64) -> Self {
        if m == 0 || self.is_zero() {
            return Self::zero();
        }
        let mut limbs = Vec::with_capacity(self.limbs.len() + 1);
        let mut carry = 0u128;
        for &limb in &self.limbs {
            let t = limb as u128 * m as u128 + carry;
            limbs.push(t as u64);
            carry = t >> 64;
        }
        if carry != 0 {
            limbs.push(carry as u64);
        }
        Self { limbs }
    }

    fn add_small(&self, m: u64) -> Self {
        let mut limbs = self.limbs.clone();
        if limbs.is_empty() {
            return Self::from_u64(m);
        }
        let mut carry = u128::from(m);
        for limb in &mut limbs {
            let t = u128::from(*limb) + carry;
            *limb = t as u64;
            carry = t >> 64;
            if carry == 0 {
                return Self { limbs };
            }
        }
        if carry != 0 {
            limbs.push(carry as u64);
        }
        Self { limbs }
    }

    fn mul_big(&self, other: &Self) -> Self {
        if self.is_zero() || other.is_zero() {
            return Self::zero();
        }
        let mut limbs = vec![0u64; self.limbs.len() + other.limbs.len()];
        for (i, &a) in self.limbs.iter().enumerate() {
            let mut carry = 0u128;
            for (j, &b) in other.limbs.iter().enumerate() {
                let t = u128::from(limbs[i + j]) + u128::from(a) * u128::from(b) + carry;
                limbs[i + j] = t as u64;
                carry = t >> 64;
            }
            let mut k = i + other.limbs.len();
            while carry != 0 {
                if k == limbs.len() {
                    limbs.push(0);
                }
                let t = u128::from(limbs[k]) + carry;
                limbs[k] = t as u64;
                carry = t >> 64;
                k += 1;
            }
        }
        Self { limbs }.normalized()
    }

    fn shl_bits(&self, bits: u32) -> Self {
        if bits == 0 || self.is_zero() {
            return self.clone();
        }
        let whole = (bits / 64) as usize;
        let rem = bits % 64;
        let mut limbs = vec![0u64; self.limbs.len() + whole + 1];
        if rem == 0 {
            limbs[whole..whole + self.limbs.len()].copy_from_slice(&self.limbs);
        } else {
            let mut carry = 0u64;
            for (i, &limb) in self.limbs.iter().enumerate() {
                limbs[whole + i] = (limb << rem) | carry;
                carry = limb >> (64 - rem);
            }
            limbs[whole + self.limbs.len()] = carry;
        }
        Self { limbs }.normalized()
    }

    fn shr_bits(&self, bits: u32) -> Self {
        if bits == 0 {
            return self.clone();
        }
        let whole = (bits / 64) as usize;
        if whole >= self.limbs.len() {
            return Self::zero();
        }
        let rem = bits % 64;
        let mut limbs = Vec::new();
        if rem == 0 {
            limbs.extend_from_slice(&self.limbs[whole..]);
        } else {
            for i in whole..self.limbs.len() {
                let mut v = self.limbs[i] >> rem;
                if i + 1 < self.limbs.len() {
                    v |= self.limbs[i + 1] << (64 - rem);
                }
                limbs.push(v);
            }
        }
        Self { limbs }.normalized()
    }

    fn cmp_big(&self, other: &Self) -> core::cmp::Ordering {
        let a = self.normalized_len();
        let b = other.normalized_len();
        if a != b {
            return a.cmp(&b);
        }
        for i in (0..a).rev() {
            let o = self.limbs[i].cmp(&other.limbs[i]);
            if o != core::cmp::Ordering::Equal {
                return o;
            }
        }
        core::cmp::Ordering::Equal
    }

    fn normalized_len(&self) -> usize {
        let mut n = self.limbs.len();
        while n > 0 && self.limbs[n - 1] == 0 {
            n -= 1;
        }
        n
    }

    fn divmod(&self, den: &Self) -> (Self, Self) {
        let mut rem = Self::zero();
        let mut quot = Self::zero();
        let nbits = self.bit_len();
        for i in (0..nbits).rev() {
            rem = rem.shl_one();
            if self.bit(i) {
                rem = rem.or_low();
            }
            quot = quot.shl_one();
            if rem.cmp_big(den) != core::cmp::Ordering::Less {
                rem = rem.sub_big(den);
                quot = quot.or_low();
            }
        }
        (quot.normalized(), rem.normalized())
    }

    fn shl_one(&self) -> Self {
        if self.is_zero() {
            return Self::zero();
        }
        let mut limbs = Vec::with_capacity(self.limbs.len() + 1);
        let mut carry = 0u64;
        for &limb in &self.limbs {
            limbs.push((limb << 1) | carry);
            carry = limb >> 63;
        }
        if carry != 0 {
            limbs.push(carry);
        }
        Self { limbs }
    }

    fn or_low(&self) -> Self {
        let mut limbs = self.limbs.clone();
        if limbs.is_empty() {
            limbs.push(1);
        } else {
            limbs[0] |= 1;
        }
        Self { limbs }
    }

    fn sub_big(&self, other: &Self) -> Self {
        let mut limbs = self.limbs.clone();
        let mut borrow = 0i128;
        let n = limbs.len().max(other.limbs.len());
        limbs.resize(n, 0);
        for (i, limb) in limbs.iter_mut().enumerate() {
            let a = i128::from(*limb);
            let b = i128::from(*other.limbs.get(i).unwrap_or(&0));
            let mut v = a - b - borrow;
            if v < 0 {
                v += 1i128 << 64;
                borrow = 1;
            } else {
                borrow = 0;
            }
            *limb = v as u64;
        }
        Self { limbs }.normalized()
    }

    fn low_u256(&self) -> U256 {
        let lo = *self.limbs.first().unwrap_or(&0) as u128
            | ((*self.limbs.get(1).unwrap_or(&0) as u128) << 64);
        let hi = *self.limbs.get(2).unwrap_or(&0) as u128
            | ((*self.limbs.get(3).unwrap_or(&0) as u128) << 64);
        U256 { lo, hi }
    }

    fn top_u256(&self, width: u64) -> U256 {
        let bits = self.bit_len();
        let drop = bits.saturating_sub(width);
        self.shr_bits(drop as u32).low_u256()
    }

    fn decimal_digits(&self) -> Vec<u8> {
        if self.is_zero() {
            return alloc::vec![0];
        }
        let mut n = self.clone();
        let mut digits = Vec::new();
        while !n.is_zero() {
            let (q, r) = n.div_small(10);
            digits.push(r as u8);
            n = q;
        }
        digits.reverse();
        digits
    }

    fn div_small(&self, m: u64) -> (Self, u64) {
        let mut limbs = vec![0u64; self.limbs.len()];
        let mut rem = 0u128;
        for (i, &limb) in self.limbs.iter().enumerate().rev() {
            let cur = (rem << 64) | u128::from(limb);
            limbs[i] = (cur / u128::from(m)) as u64;
            rem = cur % u128::from(m);
        }
        (Self { limbs }.normalized(), rem as u64)
    }

    fn normalized(mut self) -> Self {
        while self.limbs.last().is_some_and(|l| *l == 0) {
            self.limbs.pop();
        }
        self
    }
}

#[cfg(test)]
mod big_tests {
    use super::Big;

    #[test]
    fn divmod_matches_shift() {
        let (q, r) = Big::from_u64(15).divmod(&Big::from_u64(5));
        assert!(r.is_zero());
        assert_eq!(q.limbs, alloc::vec![3]);
        let n = Big::from_u64(10).shl_bits(139);
        let (q, r) = n.divmod(&Big::from_u64(5));
        assert!(r.is_zero(), "rem {:?}", r.limbs);
        assert_eq!(q.bit_len(), 141, "limbs {:?}", q.limbs);
    }

    #[test]
    fn half_through_ratio() {
        let x = super::round_ratio(0, &Big::from_u64(5), &Big::from_u64(5), -1, false);
        assert_eq!(x, crate::binary128::Binary128::from_f64(0.5));
    }

    #[test]
    fn parse_half() {
        let x = super::parse("0.5").unwrap();
        assert_eq!(
            x,
            crate::binary128::Binary128::from_f64(0.5),
            "{}",
            x.to_hex()
        );
    }
}
