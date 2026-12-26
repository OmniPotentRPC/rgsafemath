// MIT License
// Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>

//! Conversions between binary128 and the narrower IEEE formats and integers.
//!
//! A smaller format takes every value exactly to binary128. The other way, a number is rounded
//! once, to the nearest one, and ties go to even. It does not pass through binary64.

use super::Binary128;
use super::scalar::{BIAS, RoundMode, SIGN, TOP, scaled, split};
use crate::half::{bf16_to_f64, f16_to_f64};

pub(super) fn from_f64(x: f64) -> Binary128 {
    let bits = x.to_bits();
    let (sign, fraction) = (bits & SIGN, bits & ((1 << 52) - 1));
    match (bits >> 52) & 0x7ff {
        0 => scaled(sign, fraction.into(), -1074, RoundMode::NearestEven),
        0x7ff if fraction != 0 => Binary128::from_bits(fraction, sign | Binary128::NAN.hi),
        0x7ff => Binary128::from_bits(0, sign | TOP),
        field => {
            let field = field + BIAS as u64 - 1023;
            Binary128::from_bits(fraction << 60, sign | (field << 48) | (fraction >> 4))
        }
    }
}

pub(super) fn from_f32(x: f32) -> Binary128 {
    from_f64(widened(x))
}

/// `f64::from(x)`. That can take a subnormal number for zero in another floating-point
/// environment, and it signals some NaNs.
fn widened(x: f32) -> f64 {
    const LEAST: f64 = f64::from_bits((1023 - 149) << 52);
    let bits = u64::from(x.to_bits());
    let (field, fraction) = ((bits >> 23) & 0xff, bits & ((1 << 23) - 1));
    let magnitude = match field {
        0 => (fraction as f64 * LEAST).to_bits(),
        0xff if fraction != 0 => (0xfff << 51) | (fraction << 29),
        0xff => 0x7ff << 52,
        _ => ((field + 1023 - 127) << 52) | (fraction << 29),
    };
    f64::from_bits(((bits >> 31) << 63) | magnitude)
}

pub(super) fn from_f16(bits: u16) -> Binary128 {
    from_f64(f16_to_f64(bits))
}

pub(super) fn from_bf16(bits: u16) -> Binary128 {
    from_f64(bf16_to_f64(bits))
}

pub(super) fn from_i128(x: i128) -> Binary128 {
    let sign = if x < 0 { SIGN } else { 0 };
    scaled(sign, x.unsigned_abs(), 0, RoundMode::NearestEven)
}

pub(super) fn from_u128(x: u128) -> Binary128 {
    scaled(0, x, 0, RoundMode::NearestEven)
}

pub(super) fn to_f64(x: Binary128) -> f64 {
    f64::from_bits(narrow(x, 52, 11))
}

pub(super) fn to_f32(x: Binary128) -> f32 {
    f32::from_bits(narrow(x, 23, 8) as u32)
}

pub(super) fn to_f16(x: Binary128) -> u16 {
    narrow(x, 10, 5) as u16
}

pub(super) fn to_bf16(x: Binary128) -> u16 {
    narrow(x, 7, 8) as u16
}

/// The bits of the nearest number in the format whose fraction and exponent field have the given
/// widths. A NaN keeps the lowest bits of its payload.
fn narrow(x: Binary128, fraction: u32, field: u32) -> u64 {
    let infinity = ((1 << field) - 1) << fraction;
    let sign = (x.hi >> 63) << (fraction + field);
    if x.is_nan() {
        let quiet = 1 << (fraction - 1);
        return sign | infinity | quiet | (x.lo & (quiet - 1));
    }
    let (exp, sig) = split(x);
    // The exponent field of the result. It is one for a subnormal number, which loses more bits.
    let exp = exp - BIAS + (1 << (field - 1)) - 1;
    if exp >= (1 << field) - 1 {
        return sign | infinity;
    }
    let below = (1 - exp).max(0) as u32;
    let sig = nearest(sig, 112 - fraction + below) as u64;
    // The leading bit of a normal number adds one to the field, and so does a carry.
    sign | ((((exp.max(1) - 1) as u64) << fraction) + sig)
}

/// `x / 2^down` as the nearest integer. Ties go to even. `x` is below `2^127`, and `down` is not
/// zero.
fn nearest(x: u128, down: u32) -> u128 {
    const HALF: u128 = 1 << 127;
    let down = down.min(127);
    let (kept, rest) = (x >> down, x << (128 - down));
    kept + u128::from(rest > HALF || (rest == HALF && kept & 1 == 1))
}

/// Whether the number is negative, and the magnitude of the nearest integer if that is below
/// `2^128`.
fn nearest_integer(x: Binary128) -> Option<(bool, u128)> {
    let (exp, sig) = split(x);
    let down = BIAS + 112 - exp;
    let magnitude = match down {
        ..-15 => return None,
        -15..=0 => sig << -down,
        _ => nearest(sig, down as u32),
    };
    Some((x.hi & SIGN != 0, magnitude))
}

pub(super) fn to_i128(x: Binary128) -> Option<i128> {
    let (negative, magnitude) = nearest_integer(x)?;
    if negative {
        0_i128.checked_sub_unsigned(magnitude)
    } else {
        i128::try_from(magnitude).ok()
    }
}

pub(super) fn to_u128(x: Binary128) -> Option<u128> {
    let (negative, magnitude) = nearest_integer(x)?;
    (!negative || magnitude == 0).then_some(magnitude)
}
