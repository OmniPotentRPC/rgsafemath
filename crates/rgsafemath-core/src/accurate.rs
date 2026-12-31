// MIT License
// Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>

//! `exp` and the logarithms in 128-bit integers, rounded correctly and with
//! tight directed outward bounds.
//!
//! The kernels of [`crate::elem`] call these functions for the rare arguments
//! whose result is too close to a midpoint for double-double arithmetic to decide
//! the rounding side. [`crate::interval_elementary`] uses the directed variants
//! for 1-ULP interval enclosures.
//!
//! The relative errors here are below `2^-121`. Exhaustive searches (Lefevre and
//! Muller, ARITH 2001, and the CORE-MATH project) found no binary64 argument whose
//! result is closer to a midpoint than `2^-118`, so the rounded results are exact.

use crate::binary128::{U256, div_u256_u128, widening_mul};
use crate::cert::{decode_f64, round_u128, round_u128_directed};
use crate::elem::INV_LN2_HI;

/// `ln(2)` in units of `2^-128`, and the next 64 bits in units of `2^-192`.
const LN2: (u128, u64) = (
    0xb172_17f7_d1cf_79ab_c9e3_b398_03f2_f6af,
    0x40f3_4326_7298_b62d,
);
/// `1 / ln(2)` in units of `2^-127`.
const INV_LN2: u128 = 0xb8aa_3b29_5c17_f0bb_be87_fed0_691d_3e88;
/// `1 / ln(10)` in units of `2^-129`.
const INV_LN10: u128 = 0xde5b_d8a9_3728_7195_355b_aaaf_ad33_dc32;

/// `1 / n!` in units of `2^-126`.
const INV_FACTORIALS: [u128; 32] = {
    let mut c = [1 << 126; 32];
    let mut n = 1;
    while n < c.len() {
        c[n] = c[n - 1] / n as u128;
        n += 1;
    }
    c
};

/// `1 / (2 n + 1)` in units of `2^-127`.
const INV_ODD: [u128; 26] = {
    let mut c = [1 << 127; 26];
    let mut n = 1;
    while n < c.len() {
        c[n] /= 2 * n as u128 + 1;
        n += 1;
    }
    c
};

/// Exact binary64 powers of ten `10^0` through `10^22`.
const EXACT_POW10: [f64; 23] = [
    1e0, 1e1, 1e2, 1e3, 1e4, 1e5, 1e6, 1e7, 1e8, 1e9, 1e10, 1e11, 1e12, 1e13, 1e14, 1e15, 1e16,
    1e17, 1e18, 1e19, 1e20, 1e21, 1e22,
];

/// Conservative error margin (in LSB units of `exp_fixed`) strictly exceeding
/// the combined range-reduction, table, multiplication, and series-tail errors.
const EXP_FIXED_ERR: u128 = 32;
/// Conservative error margin (in LSB units of `ln_fixed`).
const LN_FIXED_ERR: u128 = 128;
/// Conservative error margin (in LSB units of `mul_high(ln_fixed, INV_LN_B)`).
const LOG_BASE_FIXED_ERR: u128 = 256;

/// `a * b` in units of `2^128`, rounded down.
#[inline]
fn mul_high(a: u128, b: u128) -> u128 {
    widening_mul(a, b).hi
}

/// The polynomial with coefficients `c` at `x` (in units of `2^-128`).
fn polynomial(c: &[u128], x: u128) -> u128 {
    c.iter().rev().fold(0, |p, &c| c + mul_high(p, x))
}

/// `(m, e)` with `exp(x) = m * 2^e` to within `< EXP_FIXED_ERR` units of `m`,
/// for `2^-76 <= |x| <= 750`.
///
/// `x = k ln(2) + r` with `0 < r < 0.7`. The 32 terms of the series accumulate
/// fewer than 8 units of rounding error, and `m >= 2^126`.
fn exp_fixed(x: f64) -> (u128, i32) {
    let k = (x * INV_LN2_HI + 2047.999) as i64 - 2048;
    let (neg, m, e) = decode_f64(x);
    let x = u128::from(m) << (e + 128);
    let x = if neg { x.wrapping_neg() } else { x };
    // The integer parts of x and k ln(2) drop out modulo 2^128.
    let k_ln2 = (k as u128).wrapping_mul(LN2.0);
    let k_ln2_low = (i128::from(k) * i128::from(LN2.1)) >> 64;
    let r = x.wrapping_sub(k_ln2).wrapping_sub(k_ln2_low as u128);
    (polynomial(&INV_FACTORIALS, r), k as i32 - 126)
}

/// `exp(x)` for `|x| <= 750`, subnormal results included, rounded to nearest even.
#[cold]
pub(crate) fn exp(x: f64) -> f64 {
    const TINY_EXP_ARG: f64 = f64::from_bits((1023 - 76) << 52);
    if f64::from_bits(x.to_bits() & 0x7fff_ffff_ffff_ffff) < TINY_EXP_ARG {
        return 1.0;
    }
    let (m, e) = exp_fixed(x);
    round_u128(m, e, false)
}

/// Rigorous directed bound on `exp(x)` for any non-NaN `x` (`UP = true` toward `+inf`).
pub(crate) fn exp_bound<const UP: bool>(x: f64) -> f64 {
    if x == f64::NEG_INFINITY {
        return 0.0;
    }
    if x == f64::INFINITY {
        return x;
    }
    if x == 0.0 {
        return 1.0;
    }
    if x <= -746.0 {
        return if UP { f64::from_bits(1) } else { 0.0 };
    }
    if x >= 710.0 {
        return if UP { f64::INFINITY } else { f64::MAX };
    }
    // `2^-76`: `1 < exp(x) < 1 + 2x < next_up(1)` for `0 < x < 2^-76`,
    // and `next_down(1) < 1 + x < exp(x) < 1` for `-2^-76 < x < 0`.
    const TINY_EXP_ARG: f64 = f64::from_bits((1023 - 76) << 52);
    if f64::from_bits(x.to_bits() & 0x7fff_ffff_ffff_ffff) < TINY_EXP_ARG {
        return if x > 0.0 {
            if UP { 1.0_f64.next_up() } else { 1.0 }
        } else if UP {
            1.0
        } else {
            1.0_f64.next_down()
        };
    }
    let (m, e) = exp_fixed(x);
    let padded = if UP {
        m.saturating_add(EXP_FIXED_ERR)
    } else {
        m.saturating_sub(EXP_FIXED_ERR)
    };
    round_u128_directed(padded, e, false, UP)
}

/// `(neg, m, e)` with `|ln(x)| = m * 2^e` to within `< LN_FIXED_ERR` units of `m`,
/// for finite `x > 0` other than `1.0`.
///
/// `x = 2^k z` with `z in [0.6875, 1.375)`, and `ln(z) = 2 s (1 + s^2/3 + s^4/5 + ...)`
/// with `s = (z - 1) / (z + 1)`. The quotient keeps 126 bits, so accuracy stays relative
/// near `x = 1`.
fn ln_fixed(x: f64) -> (bool, u128, i32) {
    const ONE: u128 = 1 << 64;
    let (_, m, e) = decode_f64(x);
    let zeros = m.leading_zeros();
    let (mut z, mut k) = (u128::from(m << zeros), e + 64 - zeros as i32);
    if z < 11 * (ONE / 16) {
        (z, k) = (2 * z, k - 1);
    }

    if z == ONE {
        let bits = 32 - k.unsigned_abs().leading_zeros();
        let k_ln2 = mul_high(u128::from(k.unsigned_abs()) << (128 - bits), LN2.0);
        return (k < 0, k_ln2, bits as i32 - 128);
    }

    // s = quotient * 2^(-64 - zeros)
    let numerator = z.abs_diff(ONE);
    let zeros = numerator.leading_zeros();
    let hi = numerator << (zeros - 2);
    let (quotient, _) = div_u256_u128(U256 { lo: 0, hi }, (z + ONE) << 62);
    let s = quotient >> (zeros - 64);
    let series = polynomial(&INV_ODD, mul_high(s, s));
    // |ln(z)| = m * 2^(-62 - zeros)
    let m = mul_high(quotient, series);
    if k == 0 {
        return (z < ONE, m, -62 - zeros as i32);
    }

    // |k| ln(2) in units that keep the highest bit of k.
    let bits = 32 - k.unsigned_abs().leading_zeros();
    let k_ln2 = mul_high(u128::from(k.unsigned_abs()) << (128 - bits), LN2.0);
    let ln_z = m >> (zeros + bits - 66);
    let sum = if (k < 0) == (z < ONE) {
        k_ln2 + ln_z
    } else {
        k_ln2 - ln_z
    };
    (k < 0, sum, bits as i32 - 128)
}

/// `ln(x)` for finite `x > 0`, rounded to nearest even.
#[cold]
pub(crate) fn ln(x: f64) -> f64 {
    if x == 1.0 {
        return 0.0;
    }
    let (neg, m, e) = ln_fixed(x);
    round_u128(m, e, neg)
}

/// `log2(x)` for finite `x > 0` other than `1.0`, rounded to nearest even.
#[cold]
pub(crate) fn log2(x: f64) -> f64 {
    let (_, m, e) = decode_f64(x);
    if m.is_power_of_two() {
        return f64::from(e + m.trailing_zeros() as i32);
    }
    let (neg, mag, exp) = ln_fixed(x);
    round_u128(mul_high(mag, INV_LN2), exp + 1, neg)
}

/// `log10(x)` for finite `x > 0` other than `1.0`, rounded to nearest even.
#[cold]
pub(crate) fn log10(x: f64) -> f64 {
    if let Ok(idx) = EXACT_POW10.binary_search_by(|v| v.total_cmp(&x)) {
        return f64::from(idx as i32);
    }
    let (neg, mag, exp) = ln_fixed(x);
    round_u128(mul_high(mag, INV_LN10), exp - 1, neg)
}

/// Rigorous directed bound on `ln(x)` for non-negative non-NaN `x` (`UP = true` toward `+inf`).
pub(crate) fn ln_bound<const UP: bool>(x: f64) -> f64 {
    if x == 0.0 {
        return f64::NEG_INFINITY;
    }
    if x.is_infinite() {
        return x;
    }
    if x == 1.0 {
        return 0.0;
    }
    let (neg, m, e) = ln_fixed(x);
    let padded = if UP != neg {
        m.saturating_add(LN_FIXED_ERR)
    } else {
        m.saturating_sub(LN_FIXED_ERR)
    };
    round_u128_directed(padded, e, neg, UP)
}

/// Rigorous directed bound on `log2(x)` for non-negative non-NaN `x` (`UP = true` toward `+inf`).
pub(crate) fn log2_bound<const UP: bool>(x: f64) -> f64 {
    if x == 0.0 {
        return f64::NEG_INFINITY;
    }
    if x.is_infinite() {
        return x;
    }
    let (_, m, e) = decode_f64(x);
    if m.is_power_of_two() {
        return f64::from(e + m.trailing_zeros() as i32);
    }
    let (neg, mag, exp) = ln_fixed(x);
    let prod = mul_high(mag, INV_LN2);
    let padded = if UP != neg {
        prod.saturating_add(LOG_BASE_FIXED_ERR)
    } else {
        prod.saturating_sub(LOG_BASE_FIXED_ERR)
    };
    round_u128_directed(padded, exp + 1, neg, UP)
}

/// Rigorous directed bound on `log10(x)` for non-negative non-NaN `x` (`UP = true` toward `+inf`).
pub(crate) fn log10_bound<const UP: bool>(x: f64) -> f64 {
    if x == 0.0 {
        return f64::NEG_INFINITY;
    }
    if x.is_infinite() {
        return x;
    }
    if let Ok(idx) = EXACT_POW10.binary_search_by(|v| v.total_cmp(&x)) {
        return f64::from(idx as i32);
    }
    let (neg, mag, exp) = ln_fixed(x);
    let prod = mul_high(mag, INV_LN10);
    let padded = if UP != neg {
        prod.saturating_add(LOG_BASE_FIXED_ERR)
    } else {
        prod.saturating_sub(LOG_BASE_FIXED_ERR)
    };
    round_u128_directed(padded, exp - 1, neg, UP)
}

#[cfg(test)]
mod tests {
    use super::{exp, exp_bound, ln, ln_bound, log2, log2_bound, log10, log10_bound};
    use crate::elem::{exp_certified, ln_certified, log2_certified, log10_certified};
    use crate::siam::ldexp_f64;

    fn random_f64(count: usize, low: i32, high: i32) -> impl Iterator<Item = f64> {
        let mut state = 0x517c_c1b7_2722_0a95_u64;
        (0..count).map(move |_| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            let exponent = low + ((state >> 33) as i32) % (high - low);
            let significand = f64::from_bits(state >> 63 << 63 | 1023 << 52 | state << 12 >> 12);
            ldexp_f64(significand, exponent)
        })
    }

    #[test]
    fn accurate_kernels_agree_with_certified_and_exact_identities() {
        for k in -1074..=1023 {
            let x = ldexp_f64(1.0, k);
            if k != 0 {
                assert_eq!(log2(x), f64::from(k));
            }
            assert_eq!(log2_bound::<false>(x), f64::from(k));
            assert_eq!(log2_bound::<true>(x), f64::from(k));
        }
        for (idx, &x) in super::EXACT_POW10.iter().enumerate() {
            let k = f64::from(idx as i32);
            if idx != 0 {
                assert_eq!(log10(x), k);
            }
            assert_eq!(log10_bound::<false>(x), k);
            assert_eq!(log10_bound::<true>(x), k);
        }
        for x in random_f64(5_000, -70, 9) {
            let ax = f64::from_bits(x.to_bits() & 0x7fff_ffff_ffff_ffff);
            if ax >= ldexp_f64(1.0, -76) && ax <= 709.0 {
                let y = exp(x);
                assert_eq!(y.to_bits(), exp_certified(x).to_bits(), "exp({x:e})");
                let lo = exp_bound::<false>(x);
                let hi = exp_bound::<true>(x);
                assert!(
                    lo <= y && y <= hi,
                    "exp bound {x:e}: [{lo:e}, {hi:e}] vs {y:e}"
                );
                assert!(
                    hi.to_bits().abs_diff(lo.to_bits()) <= 1,
                    "exp span > 1 ulp at {x:e}: [{lo:e}, {hi:e}]"
                );
            }
        }
        for x in random_f64(5_000, -1070, 1020)
            .map(|v| f64::from_bits(v.to_bits() & 0x7fff_ffff_ffff_ffff))
        {
            if x > 0.0 && x != 1.0 && x.is_finite() {
                let y_ln = ln(x);
                let y_l2 = log2(x);
                let y_l10 = log10(x);
                assert_eq!(y_ln.to_bits(), ln_certified(x).to_bits(), "ln({x:e})");
                assert_eq!(y_l2.to_bits(), log2_certified(x).to_bits(), "log2({x:e})");
                assert_eq!(
                    y_l10.to_bits(),
                    log10_certified(x).to_bits(),
                    "log10({x:e})"
                );
                for (name, y, lo, hi) in [
                    ("ln", y_ln, ln_bound::<false>(x), ln_bound::<true>(x)),
                    ("log2", y_l2, log2_bound::<false>(x), log2_bound::<true>(x)),
                    (
                        "log10",
                        y_l10,
                        log10_bound::<false>(x),
                        log10_bound::<true>(x),
                    ),
                ] {
                    assert!(
                        lo <= y && y <= hi,
                        "{name}({x:e}): [{lo:e}, {hi:e}] vs {y:e}"
                    );
                    assert!(
                        hi.to_bits().abs_diff(lo.to_bits()) <= 1,
                        "{name} span > 1 ulp at {x:e}: [{lo:e}, {hi:e}]"
                    );
                }
            }
        }
    }
}
