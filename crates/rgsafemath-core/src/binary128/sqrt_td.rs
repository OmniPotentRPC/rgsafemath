// MIT License
// Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>

//! Scaled binary128 square root.
//!
//! The significand is split into three exact `f64` limbs in `[1, 4)`.
//! A double-double square root starts a residual Newton step, and the sum is
//! the integer root of `sig << 142`. That root sits in `[2^127, 2^128)`, so the
//! round bit is bit 14. A fraction within `2^-20` of an integer is checked
//! against the exact square. Anything farther from the integer is already on
//! the correct side of the rounding boundary.

use super::u256::U256;
use super::wide::isqrt_u256;

#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
pub(super) const SCALE_HI: f64 = f64::from_bits(0x3cd0_0000_0000_0000);
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
pub(super) const SCALE_MID: f64 = f64::from_bits(0x3990_0000_0000_0000);
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
pub(super) const SCALE_LO: f64 = f64::from_bits(0x38f0_0000_0000_0000);

fn integer_sqrt(sig: u128) -> (u128, bool) {
    let (root, rem) = isqrt_u256(U256::from_u128(sig).shl(142));
    (root, !rem.is_zero())
}

/// The triple-double root is used only by the x86_64 and aarch64 paths.
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
mod triple {
    use super::super::u256::{U256, widening_mul};
    use super::{SCALE_HI, SCALE_LO, SCALE_MID, integer_sqrt};
    use crate::eft::fma_f64;

    /// Fraction bits kept under the integer root. A true root inside this band of
    /// either integer boundary is repaired from the exact square.
    const DANGER_BAND: u64 = 1 << 44;

    #[derive(Clone, Copy)]
    struct Dd {
        h: f64,
        l: f64,
    }

    #[derive(Clone, Copy)]
    struct Td {
        x: f64,
        y: f64,
        z: f64,
    }

    #[inline(always)]
    fn sqrt_f64(x: f64) -> f64 {
        #[cfg(target_arch = "x86_64")]
        {
            // `f64::sqrt` is not in `core`. SSE2 is the x86_64 baseline.
            unsafe {
                use core::arch::x86_64::{_mm_cvtsd_f64, _mm_set_sd, _mm_setzero_pd, _mm_sqrt_sd};
                _mm_cvtsd_f64(_mm_sqrt_sd(_mm_setzero_pd(), _mm_set_sd(x)))
            }
        }
        #[cfg(target_arch = "aarch64")]
        {
            // Safety: every aarch64 target this crate builds for has NEON.
            unsafe { sqrt_f64_neon(x) }
        }
    }

    #[cfg(target_arch = "aarch64")]
    #[target_feature(enable = "neon")]
    unsafe fn sqrt_f64_neon(x: f64) -> f64 {
        use core::arch::aarch64::{vdupq_n_f64, vgetq_lane_f64, vsqrtq_f64};
        vgetq_lane_f64(vsqrtq_f64(vdupq_n_f64(x)), 0)
    }

    #[inline(always)]
    fn two_sum(a: f64, b: f64) -> Dd {
        let sum = a + b;
        let bb = sum - a;
        let err = (a - (sum - bb)) + (b - bb);
        Dd { h: sum, l: err }
    }

    #[inline(always)]
    fn quick_sum(a: f64, b: f64) -> Dd {
        let sum = a + b;
        Dd {
            h: sum,
            l: b - (sum - a),
        }
    }

    #[inline(always)]
    fn two_prod(a: f64, b: f64) -> Dd {
        let prod = a * b;
        Dd {
            h: prod,
            l: fma_f64(a, b, -prod),
        }
    }

    #[inline(always)]
    fn dd_add(a: Dd, b: Dd) -> Dd {
        let sum = two_sum(a.h, b.h);
        quick_sum(sum.h, (sum.l + a.l) + b.l)
    }

    #[inline(always)]
    fn dd_mul(a: Dd, b: Dd) -> Dd {
        let prod = two_prod(a.h, b.h);
        let mut err = fma_f64(a.h, b.l, prod.l);
        err = fma_f64(a.l, b.h, err);
        err = fma_f64(a.l, b.l, err);
        quick_sum(prod.h, err)
    }

    #[inline(always)]
    fn dd_recip(d: f64) -> Dd {
        let approx = 1.0 / d;
        let prod = two_prod(d, approx);
        let err = (1.0 - prod.h) - prod.l;
        Dd {
            h: approx,
            l: approx * err,
        }
    }

    #[inline(always)]
    fn dd_sqrt(d: Dd) -> Dd {
        let t = sqrt_f64(d.h + d.l);
        let sq = two_prod(t, t);
        let sum = dd_add(d, sq);
        let rec = dd_recip(t);
        let prod = dd_mul(sum, rec);
        Dd {
            h: prod.h * 0.5,
            l: prod.l * 0.5,
        }
    }

    /// Three fast two-sums renormalize the limbs of one product or residual.
    #[inline(always)]
    fn norm3(x: f64, y: f64, z: f64) -> Td {
        let u = quick_sum(x, y);
        let v = quick_sum(u.l, z);
        let u = quick_sum(u.h, v.h);
        Td {
            x: u.h,
            y: u.l,
            z: v.l,
        }
    }

    #[inline(always)]
    fn mul_td(x: Td, y: Td) -> Td {
        let d0 = two_prod(x.x, y.x);
        let d1 = two_prod(x.x, y.y);
        let d2 = two_prod(x.y, y.x);
        let d4 = two_sum(d0.l, d1.h);
        let d5 = two_sum(d4.h, d2.h);
        let cross = d1.l + d2.l;
        let mut low = fma_f64(x.z, y.x, fma_f64(x.y, y.y, fma_f64(x.x, y.z, cross)));
        low += d4.l + d5.l;
        norm3(d0.h, d5.h, low)
    }

    #[inline(always)]
    fn sub_td(x: Td, y: Td) -> Td {
        let d0 = two_sum(x.x, -y.x);
        let d1 = two_sum(x.y, -y.y);
        let d3 = two_sum(d0.l, d1.h);
        let z = (x.z - y.z) + d1.l + d3.l;
        norm3(d0.h, d3.h, z)
    }

    #[inline(always)]
    fn add_td(x: Td, y: Td) -> Td {
        let d0 = two_sum(x.x, y.x);
        let d1 = two_sum(x.y, y.y);
        let d3 = two_sum(d0.l, d1.h);
        let z = (x.z + y.z) + d1.l + d3.l;
        norm3(d0.h, d3.h, z)
    }

    #[inline(always)]
    fn scale_td(a: Td, s: f64) -> Td {
        Td {
            x: a.x * s,
            y: a.y * s,
            z: a.z * s,
        }
    }

    #[inline(always)]
    fn sqrt_td(d: Td) -> Td {
        let t = dd_sqrt(Dd { h: d.x, l: d.y });
        let y = Td {
            x: t.h,
            y: t.l,
            z: 0.0,
        };
        let res = sub_td(d, mul_td(y, y));
        let inv = 0.5 / y.x;
        add_td(y, scale_td(res, inv))
    }

    #[inline(always)]
    fn split_m(sig: u128) -> Td {
        let hi = ((sig >> 62) as u64) as f64 * SCALE_HI;
        let mid = (((sig >> 10) as u64) & ((1u64 << 52) - 1)) as f64 * SCALE_MID;
        let lo = (sig as u64 & 1023) as f64 * SCALE_LO;
        Td {
            x: hi,
            y: mid,
            z: lo,
        }
    }

    /// Add `x * 2^127` into a fixed-point word with the binary point at bit 64.
    #[inline(always)]
    fn acc_add(w: &mut [u64; 4], x: f64) {
        if x == 0.0 {
            return;
        }
        let bits = x.to_bits();
        let neg = bits >> 63 != 0;
        let exp = ((bits >> 52) & 0x7ff) as i32;
        if exp == 0 {
            return;
        }
        let mut mant = bits & ((1u64 << 52) - 1);
        mant |= 1u64 << 52;
        let sh = exp - 884;
        if sh <= -64 || sh >= 256 {
            return;
        }
        let mut part = [0u64; 4];
        if sh >= 0 {
            let sh = sh as u32;
            let word = (sh / 64) as usize;
            let bit = sh % 64;
            if word < 4 {
                part[word] = mant << bit;
            }
            if bit != 0 && word + 1 < 4 {
                part[word + 1] = mant >> (64 - bit);
            }
        } else {
            part[0] = mant >> ((-sh) as u32);
        }
        if !neg {
            let mut carry = 0u64;
            for i in 0..4 {
                let (s1, c1) = w[i].overflowing_add(part[i]);
                let (s2, c2) = s1.overflowing_add(carry);
                w[i] = s2;
                carry = u64::from(c1 || c2);
            }
            return;
        }
        let mut borrow = 0u64;
        for i in 0..4 {
            let (sub, b1) = part[i].overflowing_add(borrow);
            let (diff, b2) = w[i].overflowing_sub(sub);
            w[i] = diff;
            borrow = u64::from(b1 || b2);
        }
    }

    /// `root` is within a few ulps of the integer square root. Walk onto the
    /// greatest root whose square does not exceed `sig << 142`.
    fn repair(sig: u128, mut root: u128) -> (u128, bool) {
        let target = U256 {
            lo: 0,
            hi: sig << 14,
        };
        for _ in 0..4 {
            let square = widening_mul(root, root);
            match square.cmp_u(target) {
                core::cmp::Ordering::Equal => return (root, false),
                core::cmp::Ordering::Greater => {
                    if root == 0 {
                        return integer_sqrt(sig);
                    }
                    root -= 1;
                }
                core::cmp::Ordering::Less => {
                    let Some(next) = root.checked_add(1) else {
                        return integer_sqrt(sig);
                    };
                    let next_square = widening_mul(next, next);
                    match next_square.cmp_u(target) {
                        core::cmp::Ordering::Equal => return (next, false),
                        core::cmp::Ordering::Greater => return (root, true),
                        core::cmp::Ordering::Less => root = next,
                    }
                }
            }
        }
        integer_sqrt(sig)
    }

    #[inline(always)]
    pub(super) fn sqrt_scaled_body(sig: u128) -> (u128, bool) {
        let y = sqrt_td(split_m(sig));
        let mut w = [0u64; 4];
        acc_add(&mut w, y.x);
        acc_add(&mut w, y.y);
        acc_add(&mut w, y.z);
        if w[3] != 0 {
            return integer_sqrt(sig);
        }
        let root = ((w[2] as u128) << 64) | w[1] as u128;
        let frac = w[0];
        let in_band = root >= (1u128 << 127) - 4;
        if !in_band {
            return integer_sqrt(sig);
        }
        let danger = !(DANGER_BAND..=!DANGER_BAND).contains(&frac) || root < (1u128 << 127);
        if danger {
            repair(sig, root)
        } else {
            (root, true)
        }
    }

    #[cfg(all(feature = "std", target_arch = "x86_64", not(target_feature = "fma")))]
    pub(super) fn fma_hw_ready() -> bool {
        use core::sync::atomic::{AtomicU8, Ordering};
        static FLAG: AtomicU8 = AtomicU8::new(0);
        match FLAG.load(Ordering::Relaxed) {
            1 => true,
            2 => false,
            _ => {
                let ready = std::is_x86_feature_detected!("fma");
                FLAG.store(if ready { 1 } else { 2 }, Ordering::Relaxed);
                ready
            }
        }
    }

    #[cfg(all(feature = "std", target_arch = "x86_64", not(target_feature = "fma")))]
    #[target_feature(enable = "fma")]
    pub(super) unsafe fn sqrt_scaled_fma(sig: u128) -> (u128, bool) {
        sqrt_scaled_body(sig)
    }
}

/// Integer root of `sig << 142` and a sticky bit below that root.
///
/// `sig` is a normalized positive significand: bit 112 or bit 113 is set, and
/// every bit above 113 is clear. The root is in `[2^127, 2^128)`.
pub(super) fn sqrt_scaled(sig: u128) -> (u128, bool) {
    if sig == 0 {
        return (0, false);
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    {
        integer_sqrt(sig)
    }
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    {
        #[cfg(all(feature = "std", target_arch = "x86_64", not(target_feature = "fma")))]
        if triple::fma_hw_ready() {
            // Safety: `fma_hw_ready` checked the instruction.
            return unsafe { triple::sqrt_scaled_fma(sig) };
        }
        triple::sqrt_scaled_body(sig)
    }
}

#[cfg(test)]
mod tests {
    use super::super::Binary128;
    use super::super::arith::{sqrt_toward_zero, sqrt_with};
    use super::super::round::{Class, RoundMode, classify, round_mag};
    use super::super::u256::U256;
    use super::super::wide::isqrt_u256;

    fn reference(x: Binary128, toward_zero: bool) -> Binary128 {
        let Class::Finite {
            sign: 0,
            lsb_exp,
            sig,
        } = classify(x)
        else {
            panic!("reference expects a positive finite value");
        };
        let mut sig = sig;
        let mut lsb = lsb_exp;
        let sh = sig.leading_zeros() - 15;
        sig <<= sh;
        lsb -= sh as i32;
        if lsb & 1 != 0 {
            sig <<= 1;
            lsb -= 1;
        }
        let (root, rem) = isqrt_u256(U256::from_u128(sig).shl(142));
        let mode = if toward_zero {
            RoundMode::TowardZero
        } else {
            RoundMode::NearestEven
        };
        round_mag(0, lsb / 2 - 71, U256::from_u128(root), !rem.is_zero(), mode)
    }

    #[test]
    fn scaled_root_matches_integer_square_root() {
        let mut state = 0x0123_4567_89ab_cdef_0012_3456_789a_bcde_u128;
        let mut next = || {
            state = state
                .wrapping_mul(0x5851_f42d_4c95_7f2d_1405_7b7e_f767_814f)
                .wrapping_add(1);
            state
        };
        let mut samples = alloc::vec![
            1u128 << 112,
            1u128 << 113,
            (1u128 << 113) - 1,
            (1u128 << 114) - 2,
            (1u128 << 112) + 1,
            (0x0001_ffff_ffff_ffff_u128) << 64 | u64::MAX as u128,
        ];
        for _ in 0..4096 {
            let mut sig = next() & ((1u128 << 114) - 1);
            sig |= 1u128 << 112;
            samples.push(sig);
        }
        for sig in samples {
            let (root, sticky) = super::sqrt_scaled(sig);
            let (expect, rem) = isqrt_u256(U256::from_u128(sig).shl(142));
            assert_eq!(root, expect, "sig {sig:#x}");
            assert_eq!(sticky, !rem.is_zero(), "sticky sig {sig:#x}");
        }
    }

    #[test]
    fn sqrt_matches_integer_rounding() {
        let mut state = 0x0f1e_2d3c_4b5a_6978u64;
        let mut next = || {
            state = state.wrapping_mul(0x5851_f42d_4c95_7f2d).wrapping_add(1);
            state
        };
        let mut values = alloc::vec![
            Binary128::from_bits(0, 0x3fff_0000_0000_0000),
            Binary128::from_bits(0, 0x4000_0000_0000_0000),
            Binary128::from_bits(0, 0x4001_0000_0000_0000),
            Binary128::from_bits(3, 0),
            Binary128::from_bits(1, 1 << 16),
            Binary128::from_bits(1, 0),
            Binary128::from_bits(0, 0x0001_0000_0000_0000),
            Binary128::from_bits(u64::MAX, 0x0000_ffff_ffff_ffff),
            Binary128::from_bits(0, 0x7ffe_ffff_ffff_ffff),
        ];
        for _ in 0..1024 {
            let exp = (next() % 0x7ffe) + 1;
            let hi = (exp << 48) | (next() & 0x0000_ffff_ffff_ffff);
            values.push(Binary128::from_bits(next(), hi));
            values.push(Binary128::from_bits(
                next() | 1,
                next() & 0x0000_ffff_ffff_ffff,
            ));
        }
        for x in values {
            assert_eq!(x.sqrt(), reference(x, false), "nearest {x:?}");
            assert_eq!(sqrt_toward_zero(x), reference(x, true), "toward zero {x:?}");
            assert_eq!(sqrt_with(x, 2), reference(x, true), "arith 2 {x:?}");
        }
    }
}
