// MIT License
// Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>

//! Decimal and hexadecimal text.
//!
//! The conversions compute with integers of any length, so they round only once. Ties go to even.

use super::Binary128;
use super::scalar::{BIAS, RoundMode, SIGN, TOP, scaled, split};
use alloc::{format, string::String, vec, vec::Vec};
use core::cmp::Ordering;

/// Digits of a number in decimal text. They are enough to find the number again.
const DIGITS: i32 = 36;

/// `10^19` is the largest power of ten in a word.
const DIGITS_IN_WORD: u32 = 19;

/// Words for the digits of a decimal number. The longest number halfway between two others is
/// `(2^113 - 1) 5^16495`, which has 601 of them. So the digits after these only tell on which
/// side of such a number the value lies.
const MOST_WORDS: usize = 640;

/// Numbers beyond `2^20000` and below `2^-20000` become infinity and zero.
const FAR: i64 = 20_000;

pub(super) fn parse(text: &str) -> Option<Binary128> {
    let text = text.trim().as_bytes();
    let (sign, text) = match text {
        [b'-', rest @ ..] => (SIGN, rest),
        [b'+', rest @ ..] => (0, rest),
        _ => (0, text),
    };
    if text.eq_ignore_ascii_case(b"nan") {
        return Some(Binary128::NAN);
    }
    if text.eq_ignore_ascii_case(b"inf") || text.eq_ignore_ascii_case(b"infinity") {
        return Some(Binary128::from_bits(0, sign | TOP));
    }
    match text {
        [b'0', b'x' | b'X', digits @ ..] => hexadecimal(sign, digits),
        _ => decimal(sign, text),
    }
}

/// Splits text at the letter in front of the exponent, and reads the exponent.
fn exponent(text: &[u8], letter: u8) -> Option<(&[u8], i64)> {
    let Some(at) = text.iter().position(|c| c.eq_ignore_ascii_case(&letter)) else {
        return Some((text, 0));
    };
    let (negative, digits) = match &text[at + 1..] {
        [b'-', digits @ ..] => (true, digits),
        [b'+', digits @ ..] => (false, digits),
        digits => (false, digits),
    };
    if digits.is_empty() {
        return None;
    }
    let mut exponent = 0_i64;
    for &c in digits {
        let digit = char::from(c).to_digit(10)?;
        exponent = exponent.saturating_mul(10).saturating_add(digit.into());
    }
    Some((&text[..at], if negative { -exponent } else { exponent }))
}

/// Calls `next` for each digit, and tells how many of them follow the point.
fn digits(text: &[u8], radix: u32, mut next: impl FnMut(u32)) -> Option<i64> {
    let (mut count, mut point) = (0, None);
    for &c in text {
        if c == b'.' && point.is_none() {
            point = Some(count);
        } else {
            next(char::from(c).to_digit(radix)?);
            count += 1;
        }
    }
    (count > 0).then(|| count - point.unwrap_or(count))
}

fn hexadecimal(sign: u64, text: &[u8]) -> Option<Binary128> {
    let (text, exponent) = exponent(text, b'p')?;
    let (mut sig, mut more) = (0_u128, 0_i64);
    let after = digits(text, 16, |digit| {
        if sig >> 124 == 0 {
            sig = (sig << 4) | u128::from(digit);
        } else {
            // Bit 0 stands for all lower bits.
            sig |= u128::from(digit != 0);
            more += 4;
        }
    })?;
    let exponent = exponent.saturating_add(more - 4 * after);
    let exponent = exponent.clamp(-FAR, FAR) as i32;
    Some(scaled(sign, sig, exponent, RoundMode::NearestEven))
}

fn decimal(sign: u64, text: &[u8]) -> Option<Binary128> {
    let (text, exponent) = exponent(text, b'e')?;
    let (mut number, mut more, mut lost) = (Big(Vec::new()), 0_i64, false);
    let (mut some, mut scale) = (0, 1);
    let after = digits(text, 10, |digit| {
        if number.0.len() >= MOST_WORDS {
            lost |= digit != 0;
            more += 1;
            return;
        }
        some = 10 * some + u64::from(digit);
        scale *= 10;
        if scale == 10_u64.pow(DIGITS_IN_WORD) {
            number.multiply_add(scale, some);
            (some, scale) = (0, 1);
        }
    })?;
    number.multiply_add(scale, some);
    let exponent = exponent.saturating_add(more - after);

    // `log2(10)` is about 3.32.
    let size = number.bits() as i64 + exponent.clamp(-FAR, FAR) * 332 / 100;
    if number.0.is_empty() || size < -FAR {
        return Some(Binary128::from_bits(0, sign));
    }
    if size > FAR {
        return Some(Binary128::from_bits(0, sign | TOP));
    }
    let power = Big::power_of_5(exponent.unsigned_abs() as usize);
    let mut exponent = exponent as i32;
    if exponent >= 0 {
        number = number.times(&power);
    } else {
        // The quotient has at least 128 bits.
        let shift = (power.bits() + 128).saturating_sub(number.bits());
        let (quotient, rest) = number.shifted(shift).divided_by(&power);
        number = quotient;
        lost |= !rest.0.is_empty();
        exponent -= shift as i32;
    }
    let down = number.bits().saturating_sub(128);
    let (sig, rest) = number.cut(down);
    let sig = sig.low() | u128::from(lost || rest);
    Some(scaled(
        sign,
        sig,
        exponent + down as i32,
        RoundMode::NearestEven,
    ))
}

/// The text of zeros, infinities and NaNs.
fn special(x: Binary128, zero: &str) -> Option<String> {
    let text = match (x.is_nan(), x.is_infinite(), x.is_zero()) {
        (true, ..) => return Some(String::from("nan")),
        (_, true, _) => "inf",
        (.., true) => zero,
        _ => return None,
    };
    Some(format!("{}{text}", minus(x)))
}

fn minus(x: Binary128) -> &'static str {
    if x.hi & SIGN != 0 { "-" } else { "" }
}

pub(super) fn to_hex(x: Binary128) -> String {
    special(x, "0x0p+0").unwrap_or_else(|| {
        let (exp, sig) = split(x);
        let shift = sig.leading_zeros() - 15;
        let digits = format!("{:028x}", (sig << shift) & ((1 << 112) - 1));
        let digits = digits.trim_end_matches('0');
        let point = if digits.is_empty() { "" } else { "." };
        let exponent = exp - BIAS - shift as i32;
        format!("{}0x1{point}{digits}p{exponent:+}", minus(x))
    })
}

pub(super) fn to_decimal(x: Binary128) -> String {
    special(x, "0e+0").unwrap_or_else(|| {
        let (exp, sig) = split(x);
        let exp = exp - BIAS - 112;
        // `log10(2)` is about `1292913986 / 2^32`. The exponent is that of the number, or less by
        // one.
        let lead = exp + 127 - sig.leading_zeros() as i32;
        let mut exponent = ((i64::from(lead) * 1_292_913_986) >> 32) as i32;
        let mut digits = scaled_integer(sig, exp, exponent + 1 - DIGITS);
        if digits.len() > DIGITS as usize {
            exponent += 1;
            digits = scaled_integer(sig, exp, exponent + 1 - DIGITS);
        }
        let (first, others) = digits.split_at(1);
        format!("{}{first}.{others}e{exponent:+}", minus(x))
    })
}

/// The integer next to `sig 2^exp / 10^down`.
fn scaled_integer(sig: u128, exp: i32, down: i32) -> String {
    let power = Big::power_of_5(down.unsigned_abs() as usize);
    let (mut over, mut under) = (Big::new(sig), Big::new(1));
    if down < 0 {
        over = over.times(&power);
    } else {
        under = power;
    }
    let shift = exp - down;
    if shift >= 0 {
        over = over.shifted(shift as usize);
    } else {
        under = under.shifted(-shift as usize);
    }
    let (quotient, rest) = over.divided_by(&under);
    let quotient = quotient.low();
    let up = match rest.shifted(1).compare(&under) {
        Ordering::Less => false,
        Ordering::Equal => quotient % 2 == 1,
        Ordering::Greater => true,
    };
    format!("{}", quotient + u128::from(up))
}

/// An integer. The lowest word comes first, and the last one is not zero.
struct Big(Vec<u64>);

impl Big {
    fn new(x: u128) -> Self {
        Self::trimmed(vec![x as u64, (x >> 64) as u64])
    }

    fn trimmed(mut words: Vec<u64>) -> Self {
        while words.last() == Some(&0) {
            words.pop();
        }
        Self(words)
    }

    /// `5^n`.
    fn power_of_5(n: usize) -> Self {
        // `5^27` is the largest power in a word.
        let mut power = Self::new(5_u128.pow(n as u32 % 27));
        let mut square = Self::new(5_u128.pow(27));
        let mut rest = n / 27;
        while rest > 0 {
            if rest % 2 == 1 {
                power = power.times(&square);
            }
            rest /= 2;
            if rest > 0 {
                square = square.times(&square);
            }
        }
        power
    }

    /// The number of bits up to the leading one.
    fn bits(&self) -> usize {
        let zeros = self.0.last().map_or(0, |word| word.leading_zeros());
        64 * self.0.len() - zeros as usize
    }

    /// The lowest 128 bits.
    fn low(&self) -> u128 {
        let word = |i| u128::from(self.0.get(i).copied().unwrap_or(0));
        (word(1) << 64) | word(0)
    }

    /// Becomes `self x + y`.
    fn multiply_add(&mut self, x: u64, y: u64) {
        let mut carry = y;
        for word in &mut self.0 {
            let sum = u128::from(*word) * u128::from(x) + u128::from(carry);
            (*word, carry) = (sum as u64, (sum >> 64) as u64);
        }
        if carry > 0 {
            self.0.push(carry);
        }
    }

    fn times(&self, other: &Self) -> Self {
        let mut words = vec![0; self.0.len() + other.0.len()];
        for (i, &x) in self.0.iter().enumerate() {
            let mut carry = 0;
            for (word, &y) in words[i..].iter_mut().zip(&other.0) {
                let sum = u128::from(x) * u128::from(y) + u128::from(*word) + carry;
                *word = sum as u64;
                carry = sum >> 64;
            }
            words[i + other.0.len()] = carry as u64;
        }
        Self::trimmed(words)
    }

    /// `self 2^bits`.
    fn shifted(&self, bits: usize) -> Self {
        let mut words = vec![0; bits / 64];
        let mut below = 0;
        for &word in self.0.iter().chain(&[0]) {
            let pair = (u128::from(word) << 64) | u128::from(below);
            words.push(((pair << (bits % 64)) >> 64) as u64);
            below = word;
        }
        Self::trimmed(words)
    }

    /// `self / 2^bits` without its fraction, and whether it had one.
    fn cut(&self, bits: usize) -> (Self, bool) {
        let whole = (bits / 64).min(self.0.len());
        let (low, high) = self.0.split_at(whole);
        let bits = bits % 64;
        let mut words = Vec::new();
        for (i, &word) in high.iter().enumerate() {
            let above = high.get(i + 1).copied().unwrap_or(0);
            let pair = (u128::from(above) << 64) | u128::from(word);
            words.push((pair >> bits) as u64);
        }
        let first = high.first().copied().unwrap_or(0);
        let lost = low.iter().any(|&word| word != 0) || first & ((1 << bits) - 1) != 0;
        (Self::trimmed(words), lost)
    }

    fn compare(&self, other: &Self) -> Ordering {
        let words = self.0.iter().rev();
        let length = self.0.len().cmp(&other.0.len());
        length.then_with(|| words.cmp(other.0.iter().rev()))
    }

    /// The quotient and the remainder of a long division by a number other than zero.
    fn divided_by(&self, divisor: &Self) -> (Self, Self) {
        // The leading bit of the divisor becomes the highest one of its word.
        let shift = divisor.0.last().map_or(0, |word| word.leading_zeros()) as usize;
        let divisor = divisor.shifted(shift).0;
        let mut rest = self.shifted(shift).0;
        let n = divisor.len();
        let top = u128::from(divisor[n - 1]);
        rest.resize(rest.len().max(n) + 1, 0);
        let mut quotient = vec![0; rest.len() - n];
        for at in (0..quotient.len()).rev() {
            // The estimate from the highest words is at most 2 too large.
            let part = &mut rest[at..=at + n];
            let high = (u128::from(part[n]) << 64) | u128::from(part[n - 1]);
            let mut digit = (high / top).min(u64::MAX.into()) as u64;
            let mut above = 0_i128;
            for (word, &y) in part.iter_mut().zip(divisor.iter().chain(&[0])) {
                above += i128::from(*word);
                let product = u128::from(digit) * u128::from(y);
                let low = above - i128::from(product as u64);
                *word = low as u64;
                above = (low >> 64) - i128::from((product >> 64) as u64);
            }
            while above < 0 {
                digit -= 1;
                let mut carry = 0;
                for (word, &y) in part.iter_mut().zip(divisor.iter().chain(&[0])) {
                    let sum = u128::from(*word) + u128::from(y) + carry;
                    *word = sum as u64;
                    carry = sum >> 64;
                }
                above += carry as i128;
            }
            quotient[at] = digit;
        }
        let (rest, _) = Self::trimmed(rest).cut(shift);
        (Self::trimmed(quotient), rest)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::binary128::reference::{Numbers, cases};
    use crate::lanes::packed::testing::Bits;

    /// Computed with exact fractions.
    #[test]
    fn decimal_text_gives_the_nearest_number() {
        let numbers = [
            ("1e-1", 0x3ffb999999999999, 0x999999999999999a),
            ("3e0", 0x4000800000000000, 0),
            ("123456789e-12", 0x3ff202e85be11184, 0x11f4de3967a4b999),
            (
                "17976931348623157e292",
                0x43feffffffffffff,
                0xef58d64ce2b76a4c,
            ),
            // Next to the largest number.
            (
                "1189731495357231765085759326628007e4899",
                0x7ffeffffffffffff,
                u64::MAX,
            ),
            (
                "1189731495357231765085759326628008e4899",
                0x7fff000000000000,
                0,
            ),
            // Next to half of the smallest one, and to the smallest normal one.
            ("3237587559719012555462219479113823276e-5002", 0, 0),
            ("3237587559719012555462219479113823277e-5002", 0, 1),
            (
                "3362103143112093506262677817321752602e-4968",
                0x0001000000000000,
                0,
            ),
            (
                "3362103143112093506262677817321752e-4965",
                0x0000ffffffffffff,
                u64::MAX,
            ),
            (
                "9999999999999999999999999999999999999999e-40",
                0x3fff000000000000,
                0,
            ),
            (
                "61670413966950553e3687",
                0x700ea6f0fe16f043,
                0x45c380086bd30acc,
            ),
            ("69e-902", 0x3450a86e15576d23, 0xb5b912805fbdd053),
            ("3569e-3130", 0x176d1f4a677ea398, 0x84d8e7e440953d97),
            (
                "12178952679482125490007552869203591e-1465",
                0x2d6d8572a5607178,
                0xac83888f9cac006b,
            ),
            ("28188e2303", 0x5df022a9560392ad, 0xac92b7986f48c64a),
            ("241992542e-4960", 0, 0x21fd6deec42f),
            ("317714649367e1286", 0x50d527cc6733844b, 0x11592fc89c13cfb7),
        ];
        for (text, hi, lo) in numbers {
            let right = Binary128::from_bits(lo, hi);
            assert_eq!(parse(text), Some(right), "{text}");
            assert_eq!(parse(&format!(" -{text} ")), Some(right.neg()), "{text}");
            // The same number with a point behind its first digit.
            let (digits, exponent) = text.split_once('e').unwrap();
            let (first, others) = digits.split_at(1);
            let exponent = exponent.parse::<i32>().unwrap() + others.len() as i32;
            let text = format!("+00{first}.{others}000E{exponent:+}");
            assert_eq!(parse(&text), Some(right), "{text}");
        }
    }

    /// Computed with exact fractions.
    #[test]
    fn decimal_text_has_the_nearest_digits() {
        let numbers = [
            (
                0x68a010e6568068b9,
                0xb52a43abad8d194a,
                "1.09836854058500228034676226543349938e+3131",
            ),
            (
                0x3fce04a0677fd139,
                0xd84a1d3a5b8e8fb2,
                "1.80846018211900895566294040980421586e-15",
            ),
            (
                0x0000d1caedfde416,
                0x3eff8b3fc177f113,
                "2.75525263978648391432616620080237624e-4932",
            ),
            (
                0x40061b4c69f0441e,
                0xc9ba800000000000,
                "1.41649245746913396943461593835422718e+2",
            ),
            (0, 1, "6.47517511943802511092443895822764655e-4966"),
            (
                0x7ffeffffffffffff,
                u64::MAX,
                "1.18973149535723176508575932662800702e+4932",
            ),
            (
                0x3fff000000000000,
                0,
                "1.00000000000000000000000000000000000e+0",
            ),
            // This is below `10^493`, but not its digits.
            (
                0x4664a2ecfe6d86f7,
                0x244b20cebe448f17,
                "1.00000000000000000000000000000000000e+493",
            ),
            // The estimate of the exponent has to be good here.
            (
                0x73f4000000000000,
                0,
                "9.99936281703738626460116809416017801e+4003",
            ),
            (
                0x0c0a000000000000,
                0,
                "1.00006372235654136611552348279510068e-4004",
            ),
        ];
        for (hi, lo, text) in numbers {
            let x = Binary128::from_bits(lo, hi);
            assert_eq!(to_decimal(x), text);
            assert_eq!(to_decimal(x.neg()), format!("-{text}"));
        }
    }

    #[test]
    fn text_gives_the_number_back() {
        let mut numbers = Numbers(Bits(0x6a09_e667_f3bc_c909));
        for _ in 0..cases(20_000) {
            let x = numbers.finite();
            let (hex, decimal) = (to_hex(x), to_decimal(x));
            assert_eq!(parse(&hex), Some(x), "{hex}");
            assert_eq!(parse(&decimal), Some(x), "{decimal}");
        }
        let numbers = [
            (Binary128::ZERO, "0x0p+0", "0e+0"),
            (Binary128::NEG_ZERO, "-0x0p+0", "-0e+0"),
            (Binary128::INFINITY, "inf", "inf"),
            (Binary128::NEG_INFINITY, "-inf", "-inf"),
            (Binary128::NAN, "nan", "nan"),
        ];
        for (x, hex, decimal) in numbers {
            assert_eq!((&*to_hex(x), &*to_decimal(x)), (hex, decimal));
            assert_eq!((parse(hex), parse(decimal)), (Some(x), Some(x)));
        }
        assert_eq!(to_hex(Binary128::from_bits(6, 0)), "0x1.8p-16492");
        assert_eq!(to_hex(Binary128::from_f64(-0.75)), "-0x1.8p-1");
    }

    #[test]
    fn hexadecimal_text_rounds_once() {
        // The last digits decide next to a tie, even if they are far away.
        let one = Binary128::ONE;
        let next = Binary128::from_bits(1, one.hi);
        let zeros = "0".repeat(27);
        for (digits, right) in [("08", one), ("0800", one), ("18", next), ("0801", next)] {
            let text = format!("0x1.{zeros}{digits}");
            let right = if digits == "18" {
                Binary128::from_bits(2, one.hi)
            } else {
                right
            };
            assert_eq!(parse(&text), Some(right), "{text}");
        }
        let far = format!("0X1.{zeros}08{}1P0", "0".repeat(5000));
        assert_eq!(parse(&far), Some(next));
        let long = format!("0x{}1p-{}", "0".repeat(9000), 3);
        assert_eq!(parse(&long), Some(Binary128::from_f64(0.125)));
        let long = format!("0x.{}1p{}", "0".repeat(9000), 4 * 9001);
        assert_eq!(parse(&long), Some(one));
        let long = format!("0x1{}p-{}", "0".repeat(9000), 4 * 9000);
        assert_eq!(parse(&long), Some(one));
    }

    #[test]
    fn other_text_is_no_number() {
        for text in [
            "", " ", "+", "-", ".", "e5", "1e", "1e+", "1e-", "1.2.3", "1e5.5", "1e5e5", "--1",
            "0x", "0x.", "0xp3", "0x1p", "0x1g", "12a", "infin", "nanx", "1 2", "1_000",
        ] {
            assert_eq!(parse(text), None, "{text}");
        }
        for (text, x) in [("5.", 5), (".5e1", 5), ("0x1.p2", 4), ("+0E9", 0)] {
            assert_eq!(parse(text), Some(Binary128::from_i64(x)), "{text}");
        }
    }

    #[test]
    fn long_divisions_have_the_right_remainder() {
        let mut bits = Bits(0xbb67_ae85_84ca_a73b);
        for _ in 0..cases(50_000) {
            let mut number = |most: u64| {
                let words = 1 + bits.next() % most;
                let word = |_| match bits.next() % 5 {
                    0 => 0,
                    1 => u64::MAX,
                    2 => 1 << 63,
                    _ => bits.next(),
                };
                Big::trimmed((0..words).map(word).collect())
            };
            let (x, y) = (number(8), number(5));
            if y.0.is_empty() {
                continue;
            }
            let (mut quotient, rest) = x.divided_by(&y);
            assert_eq!(rest.compare(&y), Ordering::Less);
            // `quotient y + rest` is `x` again.
            quotient = quotient.times(&y);
            quotient.0.resize(12, 0);
            let mut carry = 0;
            for (i, word) in quotient.0.iter_mut().enumerate() {
                let rest = rest.0.get(i).copied().unwrap_or(0);
                let sum = u128::from(*word) + u128::from(rest) + carry;
                (*word, carry) = (sum as u64, sum >> 64);
            }
            assert_eq!(Big::trimmed(quotient.0).0, x.0);
        }
    }
}
