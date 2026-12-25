// MIT License
// Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>

//! Double-double approximation of binary128.
//!
//! The high and low parts are binary64. Their sum, formed afterwards with a
//! correctly rounded binary128 addition, keeps about 106 bits. Values outside
//! the range where both parts fit in binary64 use the correctly rounded path.

use crate::eft::{fast_two_sum, two_prod, two_sum};

use super::Binary128;
use super::convert::{from_f64, to_f64};
use super::round::{Class, RoundMode, classify, round_mag};
use super::u256::U256;

pub(super) fn approx_add(a: Binary128, b: Binary128) -> Binary128 {
    let Some((ah, al, bh, bl)) = pairs(a, b) else {
        return a + b;
    };
    let (h, l) = dd_add(ah, al, bh, bl);
    from_pair(h, l)
}

pub(super) fn approx_sub(a: Binary128, b: Binary128) -> Binary128 {
    approx_add(a, -b)
}

pub(super) fn approx_mul(a: Binary128, b: Binary128) -> Binary128 {
    let Some((ah, al, bh, bl)) = pairs(a, b) else {
        return a * b;
    };
    let (h, l) = dd_mul(ah, al, bh, bl);
    from_pair(h, l)
}

pub(super) fn approx_div(a: Binary128, b: Binary128) -> Binary128 {
    let Some((ah, al, bh, bl)) = pairs(a, b) else {
        return a / b;
    };
    let (h, l) = dd_div(ah, al, bh, bl);
    from_pair(h, l)
}

pub(super) fn approx_sqrt(a: Binary128) -> Binary128 {
    if !in_dd(a) {
        return a.sqrt();
    }
    let (ah, al) = to_dd(a);
    let (h, l) = dd_sqrt(ah, al);
    from_pair(h, l)
}

pub(super) fn approx_fma(a: Binary128, b: Binary128, c: Binary128) -> Binary128 {
    if !in_dd(a) || !in_dd(b) || !in_dd(c) {
        return a.fma(b, c);
    }
    let (ah, al) = to_dd(a);
    let (bh, bl) = to_dd(b);
    let (ch, cl) = to_dd(c);
    let (ph, pl) = dd_mul(ah, al, bh, bl);
    let (h, l) = dd_add(ph, pl, ch, cl);
    from_pair(h, l)
}

fn pairs(a: Binary128, b: Binary128) -> Option<(f64, f64, f64, f64)> {
    if !in_dd(a) || !in_dd(b) {
        return None;
    }
    let (ah, al) = to_dd(a);
    let (bh, bl) = to_dd(b);
    Some((ah, al, bh, bl))
}

fn from_pair(h: f64, l: f64) -> Binary128 {
    from_f64(h) + from_f64(l)
}

fn in_dd(x: Binary128) -> bool {
    match classify(x) {
        Class::Finite { lsb_exp, sig, .. } => {
            let msb = 127 - sig.leading_zeros() as i32;
            let exp = lsb_exp + msb;
            (-900..=900).contains(&exp)
        }
        _ => false,
    }
}

fn to_dd(x: Binary128) -> (f64, f64) {
    let Class::Finite { sign, lsb_exp, sig } = classify(x) else {
        return (to_f64(x), 0.0);
    };
    let width = 128 - sig.leading_zeros();
    if width <= 53 {
        return (to_f64(x), 0.0);
    }
    let hi_sig = sig >> (width - 53);
    let hi = pack_f64(sign, lsb_exp + width as i32 - 53, hi_sig);
    let rem_bits = width - 53;
    let rem = sig & ((1u128 << rem_bits) - 1);
    if rem == 0 {
        return (hi, 0.0);
    }
    let rem_width = 128 - rem.leading_zeros();
    let take = rem_width.min(53);
    let lo_sig = rem >> (rem_width - take);
    let lo = pack_f64(sign, lsb_exp + rem_width as i32 - take as i32, lo_sig);
    (hi, lo)
}

fn pack_f64(sign: u32, lsb_exp: i32, sig: u128) -> f64 {
    let q = round_mag(
        sign,
        lsb_exp,
        U256::from_u128(sig),
        false,
        RoundMode::NearestEven,
    );
    to_f64(q)
}

fn dd_add(ah: f64, al: f64, bh: f64, bl: f64) -> (f64, f64) {
    let (s1, s2) = two_sum(ah, bh);
    let (t1, t2) = two_sum(al, bl);
    let c = s2 + t1;
    let (h, l0) = fast_two_sum(s1, c);
    let l = l0 + t2;
    fast_two_sum(h, l)
}

fn dd_sub(ah: f64, al: f64, bh: f64, bl: f64) -> (f64, f64) {
    dd_add(ah, al, -bh, -bl)
}

fn dd_mul(ah: f64, al: f64, bh: f64, bl: f64) -> (f64, f64) {
    let (p, e) = two_prod(ah, bh);
    let cross = ah * bl;
    let cross_lo = al * bh;
    let tiny = al * bl;
    let err = cross + cross_lo;
    let err = err + e;
    let err = err + tiny;
    fast_two_sum(p, err)
}

fn dd_div(ah: f64, al: f64, bh: f64, bl: f64) -> (f64, f64) {
    if bh == 0.0 {
        return (ah / bh, 0.0);
    }
    let q1 = ah / bh;
    let (p, e) = two_prod(q1, bh);
    let prod_lo = e + q1 * bl;
    let (ph, pl) = fast_two_sum(p, prod_lo);
    let (rh, rl) = dd_sub(ah, al, ph, pl);
    let q2 = rh / bh;
    let extra = rl / bh;
    fast_two_sum(q1, q2 + extra)
}

fn dd_sqrt(ah: f64, al: f64) -> (f64, f64) {
    if ah == 0.0 {
        return (signed_zero(ah), 0.0);
    }
    if ah < 0.0 {
        return (f64::NAN, 0.0);
    }
    let s = sqrt_f64(ah);
    let (p, e) = two_prod(s, s);
    let (rh, rl) = dd_sub(ah, al, p, e);
    let corr = rh / s;
    let corr_lo = rl / s;
    let half = 0.5 * corr;
    let half_lo = 0.5 * corr_lo;
    let (h, l) = fast_two_sum(s, half);
    fast_two_sum(h, l + half_lo)
}

fn signed_zero(x: f64) -> f64 {
    if x.is_sign_negative() { -0.0 } else { 0.0 }
}

fn sqrt_f64(x: f64) -> f64 {
    // `f64::sqrt` is not in `core` on this toolchain, so `no_std` uses Newton.
    #[cfg(feature = "std")]
    {
        x.sqrt()
    }
    #[cfg(not(feature = "std"))]
    {
        sqrt_newton(x)
    }
}

#[cfg(not(feature = "std"))]
fn sqrt_newton(x: f64) -> f64 {
    if x == 0.0 || x.is_nan() {
        return x;
    }
    if x < 0.0 {
        return f64::NAN;
    }
    if x.is_infinite() {
        return x;
    }
    let subnormal = x.to_bits() < 0x0010_0000_0000_0000;
    let scaled = if subnormal {
        x * f64::from_bits(0x4330_0000_0000_0000)
    } else {
        x
    };
    let mut y = f64::from_bits((scaled.to_bits() >> 1).wrapping_add(0x1FF8_0000_0000_0000));
    let mut i = 0;
    while i < 6 {
        y = 0.5 * (y + scaled / y);
        i += 1;
    }
    if subnormal {
        y * f64::from_bits(0x3E50_0000_0000_0000)
    } else {
        y
    }
}
