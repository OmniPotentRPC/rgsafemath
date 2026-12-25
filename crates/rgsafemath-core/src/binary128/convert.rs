// MIT License
// Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>

//! Conversions between binary128 and the narrower IEEE formats and integers.
//!
//! Widening is exact. Narrowing rounds once, to nearest, ties to even.
//! A binary128 value is never rounded through binary64 on the way to a
//! narrower format.

use crate::half::f16_to_f64;

use super::Binary128;
use super::round::{CANON_NAN, Class, RoundMode, classify, round_mag};
use super::u256::U256;

#[derive(Clone, Copy)]
struct Narrow {
    frac_bits: u32,
    emax: i32,
    emin: i32,
    bias: i32,
    sub_lsb: i32,
}

const F64: Narrow = Narrow {
    frac_bits: 52,
    emax: 1023,
    emin: -1022,
    bias: 1023,
    sub_lsb: -1074,
};
const F32: Narrow = Narrow {
    frac_bits: 23,
    emax: 127,
    emin: -126,
    bias: 127,
    sub_lsb: -149,
};
const F16: Narrow = Narrow {
    frac_bits: 10,
    emax: 15,
    emin: -14,
    bias: 15,
    sub_lsb: -24,
};
const BF16: Narrow = Narrow {
    frac_bits: 7,
    emax: 127,
    emin: -126,
    bias: 127,
    sub_lsb: -133,
};

pub(super) fn from_f64(x: f64) -> Binary128 {
    let bits = x.to_bits();
    let sign = (bits >> 63) as u32;
    let exp = ((bits >> 52) & 0x7ff) as i32;
    let frac = bits & ((1u64 << 52) - 1);
    if exp == 0x7ff {
        if frac == 0 {
            return signed_inf(sign);
        }
        let mut nan = CANON_NAN;
        nan.hi |= (sign as u64) << 63;
        nan.lo = frac;
        return nan;
    }
    if exp == 0 {
        if frac == 0 {
            return signed_zero(sign);
        }
        return round_mag(
            sign,
            -1074,
            U256::from_u128(frac as u128),
            false,
            RoundMode::NearestEven,
        );
    }
    let sig = (1u128 << 52) | (frac as u128);
    round_mag(
        sign,
        exp - 1023 - 52,
        U256::from_u128(sig),
        false,
        RoundMode::NearestEven,
    )
}

pub(super) fn from_f32(x: f32) -> Binary128 {
    from_f64(widened(x.to_bits()))
}

/// The binary32 number with these bits. The instruction for this conversion can take a subnormal
/// number for zero in another floating-point environment, and it signals some NaNs.
fn widened(bits: u32) -> f64 {
    let sign = u64::from(bits >> 31) << 63;
    let magnitude = u64::from(bits & 0x7fff_ffff);
    let magnitude = match magnitude >> 23 {
        0 if magnitude == 0 => 0,
        // A multiple of 2^-149. Its highest bit adds one to the exponent.
        0 => {
            let top = magnitude.ilog2();
            (u64::from(1022 - 149 + top) << 52) + (magnitude << (52 - top))
        }
        0xff if magnitude == 0xff << 23 => 0x7ff << 52,
        0xff => (0xfff << 51) | (magnitude << 29),
        _ => ((1023 - 127) << 52) + (magnitude << 29),
    };
    f64::from_bits(sign | magnitude)
}

pub(super) fn from_f16(bits: u16) -> Binary128 {
    from_f64(f16_to_f64(bits))
}

pub(super) fn from_bf16(bits: u16) -> Binary128 {
    // The number has the upper 16 bits of a binary32 number.
    from_f64(widened(u32::from(bits) << 16))
}

pub(super) fn to_f64(x: Binary128) -> f64 {
    f64::from_bits(narrow_bits(x, F64))
}

pub(super) fn to_f32(x: Binary128) -> f32 {
    f32::from_bits(narrow_bits(x, F32) as u32)
}

pub(super) fn to_f16(x: Binary128) -> u16 {
    narrow_bits(x, F16) as u16
}

pub(super) fn to_bf16(x: Binary128) -> u16 {
    narrow_bits(x, BF16) as u16
}

pub(super) fn from_i64(x: i64) -> Binary128 {
    from_i128(i128::from(x))
}

pub(super) fn from_u64(x: u64) -> Binary128 {
    from_u128(u128::from(x))
}

pub(super) fn from_i128(x: i128) -> Binary128 {
    if x == i128::MIN {
        return round_mag(
            1,
            0,
            U256::from_u128(1u128 << 127),
            false,
            RoundMode::NearestEven,
        );
    }
    let sign = u32::from(x < 0);
    from_mag(sign, x.unsigned_abs())
}

pub(super) fn from_u128(x: u128) -> Binary128 {
    from_mag(0, x)
}

fn from_mag(sign: u32, mag: u128) -> Binary128 {
    if mag == 0 {
        return signed_zero(sign);
    }
    round_mag(sign, 0, U256::from_u128(mag), false, RoundMode::NearestEven)
}

pub(super) fn to_i64(x: Binary128) -> Option<i64> {
    let (sign, mag) = nearest_int(x)?;
    if sign == 0 {
        i64::try_from(mag).ok()
    } else if mag == 1u128 << 63 {
        Some(i64::MIN)
    } else {
        let v = i64::try_from(mag).ok()?;
        Some(-v)
    }
}

pub(super) fn to_u64(x: Binary128) -> Option<u64> {
    let (sign, mag) = nearest_int(x)?;
    if sign != 0 && mag != 0 {
        return None;
    }
    u64::try_from(mag).ok()
}

pub(super) fn to_i128(x: Binary128) -> Option<i128> {
    let (sign, mag) = nearest_int(x)?;
    if sign == 0 {
        i128::try_from(mag).ok()
    } else if mag == 1u128 << 127 {
        Some(i128::MIN)
    } else {
        let v = i128::try_from(mag).ok()?;
        Some(-v)
    }
}

pub(super) fn to_u128(x: Binary128) -> Option<u128> {
    let (sign, mag) = nearest_int(x)?;
    if sign != 0 && mag != 0 {
        None
    } else {
        Some(mag)
    }
}

/// Nearest integer, ties to even. `None` when the value is not finite or the
/// magnitude does not fit in `u128`.
fn nearest_int(x: Binary128) -> Option<(u32, u128)> {
    match classify(x) {
        Class::Nan(_) | Class::Inf(_) => None,
        Class::Zero(_) => Some((0, 0)),
        Class::Finite { sign, lsb_exp, sig } => round_int(sign, lsb_exp, sig),
    }
}

fn round_int(sign: u32, lsb_exp: i32, sig: u128) -> Option<(u32, u128)> {
    let msb = 127 - sig.leading_zeros() as i32;
    let msb_exp = lsb_exp + msb;
    if msb_exp < -1 {
        return Some((0, 0));
    }
    // From 2^128 up, the left shift in align_to_ulp would drop the 2^128 place.
    if msb_exp >= 128 {
        return None;
    }
    let (mut mag, round_bit, sticky) = align_to_ulp(lsb_exp, sig, 0)?;
    if round_bit && (sticky || (mag & 1) == 1) {
        mag = mag.checked_add(1)?;
    }
    if mag == 0 {
        return Some((0, 0));
    }
    Some((sign, mag))
}

fn align_to_ulp(lsb_exp: i32, sig: u128, ulp_exp: i32) -> Option<(u128, bool, bool)> {
    let shift = ulp_exp - lsb_exp;
    if shift <= 0 {
        let left = (-shift) as u32;
        if left >= 128 {
            return None;
        }
        return Some((sig << left, false, false));
    }
    let sh = shift as u32;
    if sh >= 128 {
        let msb = 127 - sig.leading_zeros() as i32;
        let msb_exp = lsb_exp + msb;
        if msb_exp < ulp_exp - 1 {
            return Some((0, false, false));
        }
        if msb_exp > ulp_exp - 1 {
            return Some((0, false, true));
        }
        let only = sig == (1u128 << (msb as u32));
        return Some((0, true, !only));
    }
    let mag = sig >> sh;
    let round_bit = ((sig >> (sh - 1)) & 1) == 1;
    let sticky = sh > 1 && (sig & ((1u128 << (sh - 1)) - 1)) != 0;
    Some((mag, round_bit, sticky))
}

fn narrow_bits(x: Binary128, fmt: Narrow) -> u64 {
    match classify(x) {
        Class::Nan(n) => {
            let sign = n.hi >> 63;
            let keep = fmt.frac_bits.saturating_sub(1);
            let payload = if keep == 0 {
                0
            } else {
                n.lo & ((1u64 << keep) - 1)
            };
            pack_special(sign, fmt, true, payload)
        }
        Class::Inf(sign) => pack_special(u64::from(sign), fmt, false, 0),
        Class::Zero(sign) => u64::from(sign) << total_bits(fmt),
        Class::Finite { sign, lsb_exp, sig } => pack_finite(sign, lsb_exp, sig, fmt),
    }
}

fn total_bits(fmt: Narrow) -> u32 {
    // Sign bit sits just above the exponent. Exponent width is the bit length
    // of the all-ones field, which is `emax + bias` related: binary64 uses 11,
    // binary32/bf16 use 8, binary16 uses 5.
    exp_width(fmt) + fmt.frac_bits
}

fn exp_width(fmt: Narrow) -> u32 {
    match fmt.frac_bits {
        52 => 11,
        23 | 7 => 8,
        _ => 5,
    }
}

fn pack_special(sign: u64, fmt: Narrow, nan: bool, payload: u64) -> u64 {
    let width = exp_width(fmt);
    let exp_ones = (1u64 << width) - 1;
    let quiet = if nan {
        1u64 << (fmt.frac_bits.saturating_sub(1))
    } else {
        0
    };
    let frac = if fmt.frac_bits == 0 {
        0
    } else {
        payload & ((1u64 << fmt.frac_bits) - 1)
    };
    (sign << (width + fmt.frac_bits)) | (exp_ones << fmt.frac_bits) | quiet | frac
}

fn pack_finite(sign: u32, lsb_exp: i32, sig: u128, fmt: Narrow) -> u64 {
    let msb = 127 - sig.leading_zeros() as i32;
    let msb_exp = lsb_exp + msb;
    if msb_exp > fmt.emax {
        return pack_special(u64::from(sign), fmt, false, 0);
    }
    let ulp_exp = if msb_exp >= fmt.emin {
        msb_exp - fmt.frac_bits as i32
    } else {
        fmt.sub_lsb
    };
    let Some((mut mag, round_bit, sticky)) = align_to_ulp(lsb_exp, sig, ulp_exp) else {
        return pack_special(u64::from(sign), fmt, false, 0);
    };
    if round_bit && (sticky || (mag & 1) == 1) {
        mag += 1;
    }
    if mag == 0 {
        return u64::from(sign) << (exp_width(fmt) + fmt.frac_bits);
    }
    let mag_msb = 127 - mag.leading_zeros() as i32;
    let exp_unbiased = ulp_exp + mag_msb;
    if exp_unbiased > fmt.emax {
        return pack_special(u64::from(sign), fmt, false, 0);
    }
    let width = exp_width(fmt);
    let sign_bit = u64::from(sign) << (width + fmt.frac_bits);
    if exp_unbiased < fmt.emin {
        if mag >= (1u128 << fmt.frac_bits) {
            let field = 1u64 << fmt.frac_bits;
            return sign_bit | field;
        }
        return sign_bit | (mag as u64);
    }
    let frac_shift = (mag_msb as u32) - fmt.frac_bits;
    let frac = if frac_shift == 0 {
        mag & ((1u128 << fmt.frac_bits) - 1)
    } else {
        mag >> frac_shift
    };
    let field = (exp_unbiased + fmt.bias) as u64;
    sign_bit | (field << fmt.frac_bits) | ((frac as u64) & ((1u64 << fmt.frac_bits) - 1))
}

fn signed_inf(sign: u32) -> Binary128 {
    Binary128 {
        lo: 0,
        hi: (u64::from(sign) << 63) | 0x7fff_0000_0000_0000,
    }
}

fn signed_zero(sign: u32) -> Binary128 {
    Binary128 {
        lo: 0,
        hi: u64::from(sign) << 63,
    }
}
