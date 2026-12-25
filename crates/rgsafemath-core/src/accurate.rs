// MIT License
// Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>

//! `exp` and the logarithms in 128-bit integers, rounded correctly.
//!
//! The kernels of [`crate::elem`] call these functions for the few arguments whose result is
//! too close to the middle between two numbers for a sum of two numbers to tell the side.
//!
//! The relative errors here are below `2^-121`. Exhaustive searches (Lefevre and Muller,
//! ARITH 2001, and the CORE-MATH project) found no binary64 argument whose result is closer
//! to such a middle than `2^-118`. So the rounded results are the right ones.

use crate::binary128::{U256, div_u256_u128, widening_mul};
use crate::cert::{decode_f64, round_u128};
use crate::elem::INV_LN2_HI;

/// `ln(2)` in units of `2^-128`, and what is left of it in units of `2^-192`.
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

/// `a * b` in units of `2^128`, rounded down.
fn mul_high(a: u128, b: u128) -> u128 {
    widening_mul(a, b).hi
}

/// The polynomial with the coefficients `c` at `x`, which is in units of `2^-128`.
fn polynomial(c: &[u128], x: u128) -> u128 {
    c.iter().rev().fold(0, |p, &c| c + mul_high(p, x))
}

/// `(m, e)` with `exp(x) = m 2^e`, for `2^-76 <= |x| <= 750`.
///
/// `x = k ln(2) + r` with `0 <= r < 0.7`. The 32 terms of the series have 8 units of rounding
/// errors in total, and `m` is at least `2^126` units.
fn exp_fixed(x: f64) -> (u128, i32) {
    let k = (x * INV_LN2_HI + 2047.999) as i64 - 2048;
    let (neg, m, e) = decode_f64(x);
    let x = u128::from(m) << (e + 128);
    let x = if neg { x.wrapping_neg() } else { x };
    // The integer parts of x and k ln(2) drop out.
    let k_ln2 = (k as u128).wrapping_mul(LN2.0);
    let k_ln2_low = (i128::from(k) * i128::from(LN2.1)) >> 64;
    let r = x.wrapping_sub(k_ln2).wrapping_sub(k_ln2_low as u128);
    (polynomial(&INV_FACTORIALS, r), k as i32 - 126)
}

/// `exp(x)` for `2^-76 <= |x| <= 750`, subnormal results included.
#[cold]
pub(crate) fn exp(x: f64) -> f64 {
    let (m, e) = exp_fixed(x);
    round_u128(m, e, false)
}

/// `(neg, m, e)` with `|ln(x)| = m 2^e`, for finite `x > 0` other than 1.
///
/// `x = 2^k z` with `z` in `[0.6875, 1.375)`, and `ln(z) = 2 s (1 + s^2 / 3 + s^4 / 5 + ...)`
/// with `s = (z - 1) / (z + 1)`. The quotient keeps 126 bits, so the error stays relative for
/// `x` next to 1.
fn ln_fixed(x: f64) -> (bool, u128, i32) {
    const ONE: u128 = 1 << 64;
    let (_, m, e) = decode_f64(x);
    let zeros = m.leading_zeros();
    let (mut z, mut k) = (u128::from(m << zeros), e + 64 - zeros as i32);
    if z < 11 * (ONE / 16) {
        (z, k) = (2 * z, k - 1);
    }

    // s = quotient 2^(-64 - zeros)
    let numerator = z.abs_diff(ONE);
    let zeros = numerator.leading_zeros();
    let hi = numerator << (zeros - 2);
    let (quotient, _) = div_u256_u128(U256 { lo: 0, hi }, (z + ONE) << 62);
    let s = quotient >> (zeros - 64);
    let series = polynomial(&INV_ODD, mul_high(s, s));
    // |ln(z)| = m 2^(-62 - zeros)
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

/// `ln(x)` for finite `x > 0` other than 1.
#[cold]
pub(crate) fn ln(x: f64) -> f64 {
    let (neg, m, e) = ln_fixed(x);
    round_u128(m, e, neg)
}

/// `log2(x)` for finite `x > 0` other than 1.
#[cold]
pub(crate) fn log2(x: f64) -> f64 {
    let (neg, m, e) = ln_fixed(x);
    round_u128(mul_high(m, INV_LN2), e + 1, neg)
}

/// `log10(x)` for finite `x > 0` other than 1.
#[cold]
pub(crate) fn log10(x: f64) -> f64 {
    let (neg, m, e) = ln_fixed(x);
    round_u128(mul_high(m, INV_LN10), e - 1, neg)
}
