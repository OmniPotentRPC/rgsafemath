// MIT License
// Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>

//! Round an exact dyadic magnitude to IEEE binary128.

use super::Binary128;
use super::u256::U256;

pub(super) const EXP_BIAS: i32 = 16383;
pub(super) const EMAX: i32 = 16383;
pub(super) const EMIN: i32 = -16382;
/// Exponent of the least bit of a subnormal significand.
pub(super) const SUB_LSB: i32 = EMIN - 112;

pub(super) const CANON_NAN: Binary128 = Binary128 {
    lo: 0,
    hi: 0x7fff_8000_0000_0000,
};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum RoundMode {
    NearestEven,
    TowardZero,
}

pub(super) fn inf(sign: u32) -> Binary128 {
    Binary128 {
        lo: 0,
        hi: ((sign as u64) << 63) | 0x7fff_0000_0000_0000,
    }
}

pub(super) fn zero(sign: u32) -> Binary128 {
    Binary128 {
        lo: 0,
        hi: (sign as u64) << 63,
    }
}

pub(super) fn max_finite(sign: u32) -> Binary128 {
    Binary128 {
        lo: u64::MAX,
        hi: ((sign as u64) << 63) | 0x7ffe_ffff_ffff_ffff,
    }
}

pub(super) fn quiet(x: Binary128) -> Binary128 {
    Binary128 {
        lo: x.lo,
        hi: x.hi | 0x0000_8000_0000_0000,
    }
}

#[derive(Clone, Copy, Debug)]
pub(super) enum Class {
    Nan(Binary128),
    Inf(u32),
    Zero(u32),
    Finite { sign: u32, lsb_exp: i32, sig: u128 },
}

pub(super) fn classify(x: Binary128) -> Class {
    let sign = (x.hi >> 63) as u32;
    let exp = ((x.hi >> 48) & 0x7fff) as i32;
    let frac = ((x.hi & 0x0000_ffff_ffff_ffff) as u128) << 64 | (x.lo as u128);
    if exp == 0x7fff {
        if frac == 0 {
            Class::Inf(sign)
        } else {
            Class::Nan(quiet(x))
        }
    } else if exp == 0 {
        if frac == 0 {
            Class::Zero(sign)
        } else {
            Class::Finite {
                sign,
                lsb_exp: SUB_LSB,
                sig: frac,
            }
        }
    } else {
        Class::Finite {
            sign,
            lsb_exp: exp - EXP_BIAS - 112,
            sig: frac | (1u128 << 112),
        }
    }
}

/// Round `mag * 2^exp0`, with a sticky residue in `(0, 2^exp0)` when `sticky` is set.
///
/// `exp0` is the weight of bit 0 of `mag`. The residue is strictly below that bit, so a
/// sticky flag is enough once the round bit itself still sits inside `mag`.
pub(super) fn round_mag(
    sign: u32,
    exp0: i32,
    mag: U256,
    sticky: bool,
    mode: RoundMode,
) -> Binary128 {
    if mag.is_zero() {
        return zero(sign);
    }
    let (mag, exp0, sticky) = park(mag, exp0, sticky);
    let msb = mag.msb_index().expect("park keeps a nonzero magnitude");
    debug_assert_eq!(msb, 250);
    let msb_exp = exp0 + i64::from(msb);
    if msb_exp > i64::from(EMAX) {
        return overflow(sign, mode);
    }
    if msb_exp < i64::from(SUB_LSB) - 1 {
        return zero(sign);
    }
    // The leading-bit exponent is at least `SUB_LSB - 1`.
    // `exp0` is 250 below that exponent, so both fit in `i32`.
    let msb_exp = msb_exp as i32;
    let exp0 = exp0 as i32;
    let ulp_exp = if msb_exp >= EMIN {
        msb_exp - 112
    } else {
        SUB_LSB
    };
    let round_exp = ulp_exp - 1;
    let ridx = round_exp - exp0;
    if ridx > msb as i32 {
        // The whole magnitude sits below half an ulp of the destination.
        return zero(sign);
    }
    debug_assert!(ridx >= 0, "round bit fell out of the parked window");
    let ridx = ridx as u32;
    let round_bit = mag.bit(ridx);
    let sticky = sticky || mag.any_below(ridx);
    let sig_shift = ridx + 1;
    let sig = if sig_shift >= 256 {
        0
    } else {
        mag.shr(sig_shift).lo
    };
    finish(sign, msb_exp, sig, round_bit, sticky, mode)
}

/// Move the leading bit of mag to bit 250.
/// The exponent is kept in i64 so a parked exponent keeps its direction.
fn park(mag: U256, exp0: i32, sticky: bool) -> (U256, i64, bool) {
    let exp0 = i64::from(exp0);
    let msb = mag.msb_index().expect("caller checks zero");
    if msb == 250 {
        (mag, exp0, sticky)
    } else if msb < 250 {
        let sh = 250 - msb;
        (mag.shl(sh), exp0 - i64::from(sh), sticky)
    } else {
        let sh = msb - 250;
        let lost = mag.any_below(sh);
        (mag.shr(sh), exp0 + i64::from(sh), sticky || lost)
    }
}

fn finish(
    sign: u32,
    msb_exp: i32,
    mut sig: u128,
    round_bit: bool,
    sticky: bool,
    mode: RoundMode,
) -> Binary128 {
    let round_up = match mode {
        RoundMode::TowardZero => false,
        RoundMode::NearestEven => round_bit && (sticky || (sig & 1) == 1),
    };
    if round_up {
        sig += 1;
    }
    if msb_exp >= EMIN {
        let mut exp = msb_exp;
        if sig == (1u128 << 113) {
            sig = 1u128 << 112;
            exp += 1;
        }
        if exp > EMAX {
            return overflow(sign, mode);
        }
        pack_normal(sign, exp, sig)
    } else if sig >= (1u128 << 112) {
        // A subnormal rounded up into the smallest normal.
        pack_normal(sign, EMIN, 1u128 << 112)
    } else if sig == 0 {
        zero(sign)
    } else {
        pack_subnormal(sign, sig)
    }
}

fn overflow(sign: u32, mode: RoundMode) -> Binary128 {
    match mode {
        RoundMode::NearestEven => inf(sign),
        RoundMode::TowardZero => max_finite(sign),
    }
}

pub(super) fn pack_normal(sign: u32, exp_unbiased: i32, sig: u128) -> Binary128 {
    let field = (exp_unbiased + EXP_BIAS) as u64;
    let frac = sig & ((1u128 << 112) - 1);
    Binary128 {
        lo: frac as u64,
        hi: ((sign as u64) << 63) | (field << 48) | ((frac >> 64) as u64),
    }
}

pub(super) fn pack_subnormal(sign: u32, sig: u128) -> Binary128 {
    Binary128 {
        lo: sig as u64,
        hi: ((sign as u64) << 63) | ((sig >> 64) as u64),
    }
}

#[cfg(test)]
mod round_tests {
    use super::{RoundMode, round_mag};
    use crate::binary128::Binary128;
    use crate::binary128::u256::U256;

    #[test]
    fn shifted_power_of_two_is_one() {
        let mag = U256 { lo: 0, hi: 1 << 12 };
        let x = round_mag(0, -140, mag, false, RoundMode::NearestEven);
        assert_eq!(x, Binary128::ONE, "{x:?}");
    }
}
