// MIT License
// Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>

//! Correctly rounded binary128 addition, multiplication, division, square root, and fma.
//!
//! Every finite operation keeps the exact integer significand, then rounds once to
//! nearest-even. Square root builds that integer from a triple-double residual and
//! repairs a root that lands on an integer boundary. A toward-zero mode exists for
//! tests of the tie. It is not the default.

use crate::environment::in_default;

use super::Binary128;
use super::round::{
    CANON_NAN, Class, EMAX, EMIN, RoundMode, classify, inf, pack_normal, round_mag, zero,
};
use super::u256::{U256, widening_mul};

#[inline]
pub(super) fn add(a: Binary128, b: Binary128) -> Binary128 {
    add_mode(a, b, RoundMode::NearestEven)
}

#[inline]
pub(super) fn sub(a: Binary128, b: Binary128) -> Binary128 {
    add(a, neg(b))
}

#[inline]
pub(super) fn mul(a: Binary128, b: Binary128) -> Binary128 {
    mul_mode(a, b, RoundMode::NearestEven)
}

#[inline]
pub(super) fn div(a: Binary128, b: Binary128) -> Binary128 {
    div_fast(a, b, RoundMode::NearestEven)
}

#[inline]
pub(super) fn sqrt(a: Binary128) -> Binary128 {
    sqrt_mode(a, RoundMode::NearestEven)
}

#[inline(always)]
pub(super) fn fma(a: Binary128, b: Binary128, c: Binary128) -> Binary128 {
    if let Some(value) = fma_acc_ge(a, b, c) {
        value
    } else {
        fma_cold(a, b, c)
    }
}

#[cold]
#[inline(never)]
fn fma_cold(a: Binary128, b: Binary128, c: Binary128) -> Binary128 {
    if let Some(value) = fma_same_sign(a, b, c) {
        value
    } else {
        fma_mode(a, b, c, RoundMode::NearestEven)
    }
}

pub(super) fn neg(a: Binary128) -> Binary128 {
    Binary128 {
        lo: a.lo,
        hi: a.hi ^ (1u64 << 63),
    }
}

pub(super) fn add_mode(a: Binary128, b: Binary128, mode: RoundMode) -> Binary128 {
    match (classify(a), classify(b)) {
        (Class::Nan(n), _) | (_, Class::Nan(n)) => n,
        (Class::Inf(sa), Class::Inf(sb)) => {
            if sa == sb {
                inf(sa)
            } else {
                CANON_NAN
            }
        }
        (Class::Inf(s), _) | (_, Class::Inf(s)) => inf(s),
        (Class::Zero(sa), Class::Zero(sb)) => zero(zero_sum_sign(sa, sb, mode)),
        (Class::Zero(_), Class::Finite { .. }) => b,
        (Class::Finite { .. }, Class::Zero(_)) => a,
        (
            Class::Finite {
                sign: sa,
                lsb_exp: ea,
                sig: xa,
            },
            Class::Finite {
                sign: sb,
                lsb_exp: eb,
                sig: xb,
            },
        ) => add_finite(
            sa,
            ea,
            U256::from_u128(xa),
            false,
            sb,
            eb,
            U256::from_u128(xb),
            false,
            mode,
        ),
    }
}

fn zero_sum_sign(sa: u32, sb: u32, mode: RoundMode) -> u32 {
    if sa == sb {
        sa
    } else if mode == RoundMode::TowardNegInf {
        1
    } else {
        0
    }
}

#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn add_finite(
    sa: u32,
    ea: i32,
    ma: U256,
    sticky_a: bool,
    sb: u32,
    eb: i32,
    mb: U256,
    sticky_b: bool,
    mode: RoundMode,
) -> Binary128 {
    if ma.is_zero() && !sticky_a {
        return if mb.is_zero() {
            zero(sb)
        } else {
            round_mag(sb, eb, mb, sticky_b, mode)
        };
    }
    if mb.is_zero() && !sticky_b {
        return round_mag(sa, ea, ma, sticky_a, mode);
    }
    let (sign_hi, exp_hi, mag_hi, sticky_hi, sign_lo, exp_lo, mag_lo, sticky_lo) =
        if magnitude_ge(ea, ma, eb, mb) {
            (sa, ea, ma, sticky_a, sb, eb, mb, sticky_b)
        } else {
            (sb, eb, mb, sticky_b, sa, ea, ma, sticky_a)
        };
    let (hi, hi_exp, hi_sticky) = park_at(mag_hi, exp_hi, sticky_hi, 250);
    let hi_msb_exp = hi_exp + 250;
    let lo_msb = match mag_lo.msb_index() {
        Some(bit) => exp_lo + bit as i32,
        None => i32::MIN / 4,
    };
    let rel = hi_msb_exp.saturating_sub(lo_msb);
    let tiny = mag_lo.is_zero() || rel > 250;
    if sign_hi == sign_lo {
        if tiny {
            let sticky = hi_sticky || sticky_lo || !mag_lo.is_zero();
            return round_mag(sign_hi, hi_exp, hi, sticky, mode);
        }
        let (lo_aligned, lo_sticky) = align_msb_to(mag_lo, 250 - rel, sticky_lo);
        let (sum, carry) = hi.overflowing_add(lo_aligned);
        if carry {
            let lost = sum.bit(0);
            let mut shifted = sum.shr(1);
            shifted.hi |= 1u128 << 127;
            round_mag(
                sign_hi,
                hi_exp + 1,
                shifted,
                hi_sticky || lo_sticky || lost,
                mode,
            )
        } else {
            round_mag(sign_hi, hi_exp, sum, hi_sticky || lo_sticky, mode)
        }
    } else if tiny && (!mag_lo.is_zero() || sticky_lo) {
        // `hi - epsilon`, with `0 < epsilon < 1` in units of bit 0, is
        // `(hi - 1) + (1 - epsilon)`. The residue stays strictly above `hi - 1`.
        let mag = hi.wrapping_sub(U256::from_u128(1));
        round_mag(sign_hi, hi_exp, mag, true, mode)
    } else if tiny {
        round_mag(sign_hi, hi_exp, hi, hi_sticky, mode)
    } else {
        let (lo_aligned, lo_sticky) = align_msb_to(mag_lo, 250 - rel, sticky_lo);
        match hi.cmp_u(lo_aligned) {
            core::cmp::Ordering::Greater => {
                // `hi + eps_hi - (lo_aligned + eps_lo)`: when `lo_sticky` borrows from
                // the aligned difference (and `hi_sticky` is absent, which always holds for
                // finite binary128 adds and FMAs), subtract 1 and keep the positive residue
                // `1 - eps_lo in (0, 1)`.
                let (mag, sticky) = if lo_sticky && !hi_sticky {
                    (
                        hi.wrapping_sub(lo_aligned).wrapping_sub(U256::from_u128(1)),
                        true,
                    )
                } else {
                    (hi.wrapping_sub(lo_aligned), hi_sticky || lo_sticky)
                };
                round_mag(sign_hi, hi_exp, mag, sticky, mode)
            }
            core::cmp::Ordering::Less => {
                let (mag, sticky) = if hi_sticky && !lo_sticky {
                    (
                        lo_aligned.wrapping_sub(hi).wrapping_sub(U256::from_u128(1)),
                        true,
                    )
                } else {
                    (lo_aligned.wrapping_sub(hi), hi_sticky || lo_sticky)
                };
                round_mag(sign_lo, hi_exp, mag, sticky, mode)
            }
            core::cmp::Ordering::Equal => {
                if hi_sticky && !lo_sticky {
                    round_mag(sign_hi, hi_exp, U256::zero(), true, mode)
                } else if lo_sticky && !hi_sticky {
                    round_mag(sign_lo, hi_exp, U256::zero(), true, mode)
                } else {
                    zero(zero_sum_sign(sign_hi, sign_lo, mode))
                }
            }
        }
    }
}

fn magnitude_ge(ea: i32, ma: U256, eb: i32, mb: U256) -> bool {
    match (ma.msb_index(), mb.msb_index()) {
        (None, None) => true,
        (Some(_), None) => true,
        (None, Some(_)) => false,
        (Some(ba), Some(bb)) => {
            let msb_a = ea + ba as i32;
            let msb_b = eb + bb as i32;
            if msb_a != msb_b {
                return msb_a > msb_b;
            }
            let na = ma.shl(255 - ba);
            let nb = mb.shl(255 - bb);
            na.cmp_u(nb) != core::cmp::Ordering::Less
        }
    }
}

/// Move the highest set bit of `mag` onto `target`.
fn park_at(mag: U256, exp0: i32, sticky: bool, target: u32) -> (U256, i32, bool) {
    let Some(msb) = mag.msb_index() else {
        return (U256::zero(), exp0, sticky);
    };
    if msb == target {
        (mag, exp0, sticky)
    } else if msb < target {
        let sh = target - msb;
        (mag.shl(sh), exp0 - sh as i32, sticky)
    } else {
        let sh = msb - target;
        let lost = mag.any_below(sh);
        (mag.shr(sh), exp0 + sh as i32, sticky || lost)
    }
}

fn align_msb_to(mag: U256, target: i32, sticky: bool) -> (U256, bool) {
    let Some(msb) = mag.msb_index() else {
        return (U256::zero(), sticky);
    };
    if target < 0 {
        return (U256::zero(), true);
    }
    let target = target as u32;
    if target >= 256 {
        // The caller only asks for targets inside the window.
        return (mag.shl(target.min(255)), sticky);
    }
    if msb == target {
        (mag, sticky)
    } else if msb < target {
        (mag.shl(target - msb), sticky)
    } else {
        let sh = msb - target;
        let lost = mag.any_below(sh);
        (mag.shr(sh), sticky || lost)
    }
}

pub(super) fn mul_mode(a: Binary128, b: Binary128, mode: RoundMode) -> Binary128 {
    let sign = ((a.hi ^ b.hi) >> 63) as u32;
    match (classify(a), classify(b)) {
        (Class::Nan(n), _) | (_, Class::Nan(n)) => n,
        (Class::Inf(_), Class::Zero(_)) | (Class::Zero(_), Class::Inf(_)) => CANON_NAN,
        (Class::Inf(_), _) | (_, Class::Inf(_)) => inf(sign),
        (Class::Zero(_), _) | (_, Class::Zero(_)) => zero(sign),
        (
            Class::Finite {
                lsb_exp: ea,
                sig: xa,
                ..
            },
            Class::Finite {
                lsb_exp: eb,
                sig: xb,
                ..
            },
        ) => {
            let prod = widening_mul(xa, xb);
            round_mag(sign, ea + eb, prod, false, mode)
        }
    }
}

pub(super) fn div_mode(a: Binary128, b: Binary128, mode: RoundMode) -> Binary128 {
    let sign = ((a.hi ^ b.hi) >> 63) as u32;
    match (classify(a), classify(b)) {
        (Class::Nan(n), _) | (_, Class::Nan(n)) => n,
        (Class::Inf(_), Class::Inf(_)) => CANON_NAN,
        (Class::Zero(_), Class::Zero(_)) => CANON_NAN,
        (Class::Inf(_), _) => inf(sign),
        (_, Class::Inf(_)) => zero(sign),
        (_, Class::Zero(_)) => inf(sign),
        (Class::Zero(_), Class::Finite { .. }) => zero(sign),
        (
            Class::Finite {
                lsb_exp: ea,
                sig: xa,
                ..
            },
            Class::Finite {
                lsb_exp: eb,
                sig: xb,
                ..
            },
        ) => div_finite(sign, ea, xa, eb, xb, mode),
    }
}

fn div_finite(sign: u32, ea: i32, xa: u128, eb: i32, xb: u128, mode: RoundMode) -> Binary128 {
    let (xa, ea) = norm_113(xa, ea);
    let (xb, eb) = norm_113(xb, eb);
    finish_div(sign, ea - eb - 120, xa, xb, mode)
}

/// Finite normals skip classification. The significand already has 113 bits.
#[inline(always)]
fn div_fast(a: Binary128, b: Binary128, mode: RoundMode) -> Binary128 {
    let ea = (a.hi >> 48) & 0x7fff;
    let eb = (b.hi >> 48) & 0x7fff;
    if ea.wrapping_sub(1) < 0x7ffe && eb.wrapping_sub(1) < 0x7ffe {
        let sign = ((a.hi ^ b.hi) >> 63) as u32;
        let exp0 = ea as i32 - eb as i32 - 120;
        return finish_div(sign, exp0, normal_sig(a), normal_sig(b), mode);
    }
    div_mode(a, b, mode)
}

#[inline(always)]
fn normal_sig(x: Binary128) -> u128 {
    let frac = ((x.hi & 0x0000_ffff_ffff_ffff) as u128) << 64 | u128::from(x.lo);
    frac | (1u128 << 112)
}

#[inline(always)]
fn finish_div(sign: u32, exp0: i32, xa: u128, xb: u128, mode: RoundMode) -> Binary128 {
    // Both significands lie in `[2^112, 2^113)`, so the quotient of
    // `xa << 120` over `xb` is in `[2^119, 2^121)` and fits in `u128`.
    let (quot, rem) = super::wide::quot_113(xa, xb);
    let sticky = rem != 0;
    if let Some(value) = round_quot(sign, exp0, quot, sticky, mode) {
        value
    } else {
        round_mag(sign, exp0, U256::from_u128(quot), sticky, mode)
    }
}

/// Round a quotient that already sits in `[2^119, 2^121)`.
/// `None` means the result is subnormal and needs the general rounder.
#[inline(always)]
fn round_quot(
    sign: u32,
    exp0: i32,
    quot: u128,
    sticky_rem: bool,
    mode: RoundMode,
) -> Option<Binary128> {
    let ge = (quot >> 120) as i32;
    let msb_exp = exp0 + 119 + ge;
    if msb_exp < EMIN {
        return None;
    }
    if msb_exp > EMAX {
        return Some(super::round::overflow(sign, mode));
    }
    let ridx = (6 + ge) as u32;
    let round_bit = ((quot >> ridx) & 1) == 1;
    let sticky = sticky_rem || (quot & ((1u128 << ridx) - 1)) != 0;
    let mut sig = quot >> (ridx + 1);
    let mut exp = msb_exp;
    let round_up = match mode {
        RoundMode::TowardZero => false,
        RoundMode::NearestEven => round_bit && (sticky || (sig & 1) == 1),
        RoundMode::TowardPosInf => sign == 0 && (round_bit || sticky),
        RoundMode::TowardNegInf => sign == 1 && (round_bit || sticky),
    };
    if round_up {
        sig += 1;
        if sig == (1u128 << 113) {
            sig = 1u128 << 112;
            exp += 1;
            if exp > EMAX {
                return Some(super::round::overflow(sign, mode));
            }
        }
    }
    Some(pack_normal(sign, exp, sig))
}

fn norm_113(mut sig: u128, mut lsb_exp: i32) -> (u128, i32) {
    let lz = sig.leading_zeros();
    // A binary128 significand occupies at most 113 bits, so bit 113 is clear
    // and `leading_zeros` is at least 15.
    let sh = lz - 15;
    sig <<= sh;
    lsb_exp -= sh as i32;
    (sig, lsb_exp)
}

pub(super) fn sqrt_mode(a: Binary128, mode: RoundMode) -> Binary128 {
    match classify(a) {
        Class::Nan(n) => n,
        Class::Inf(0) => inf(0),
        Class::Inf(_) => CANON_NAN,
        Class::Zero(s) => zero(s),
        Class::Finite { sign: 1, .. } => CANON_NAN,
        Class::Finite { lsb_exp, sig, .. } => sqrt_finite(lsb_exp, sig, mode),
    }
}

fn sqrt_finite(mut lsb_exp: i32, mut sig: u128, mode: RoundMode) -> Binary128 {
    // A short subnormal has fewer than 113 significand bits.
    // `norm_113` needs bit 113 clear, so the odd shift stays after it.
    (sig, lsb_exp) = norm_113(sig, lsb_exp);
    debug_assert_eq!(sig.leading_zeros(), 15);
    if lsb_exp & 1 != 0 {
        sig <<= 1;
        lsb_exp -= 1;
    }
    // `sig` has 113 bits, plus at most one bit from the odd shift.
    // The scaled root has its round bit at bit 14, and `round_mag` reads it there.
    let (root, sticky) = in_default(|| super::sqrt_td::sqrt_scaled(sig));
    round_mag(0, lsb_exp / 2 - 71, U256::from_u128(root), sticky, mode)
}

pub(super) fn fma_mode(a: Binary128, b: Binary128, c: Binary128, mode: RoundMode) -> Binary128 {
    let sign_p = ((a.hi ^ b.hi) >> 63) as u32;
    match (classify(a), classify(b), classify(c)) {
        (Class::Nan(n), _, _) | (_, Class::Nan(n), _) | (_, _, Class::Nan(n)) => n,
        (Class::Inf(_), Class::Zero(_), _) | (Class::Zero(_), Class::Inf(_), _) => CANON_NAN,
        (Class::Inf(_), _, Class::Inf(sc)) | (_, Class::Inf(_), Class::Inf(sc)) => {
            if sign_p == sc {
                inf(sign_p)
            } else {
                CANON_NAN
            }
        }
        (Class::Inf(_), Class::Finite { .. }, _) | (Class::Finite { .. }, Class::Inf(_), _) => {
            inf(sign_p)
        }
        (Class::Inf(_), Class::Inf(_), _) => inf(sign_p),
        (Class::Zero(_), _, Class::Inf(sc))
        | (_, Class::Zero(_), Class::Inf(sc))
        | (Class::Finite { .. }, Class::Finite { .. }, Class::Inf(sc)) => inf(sc),
        (Class::Zero(_), Class::Finite { .. }, other)
        | (Class::Finite { .. }, Class::Zero(_), other)
        | (Class::Zero(_), Class::Zero(_), other) => match other {
            Class::Nan(n) => n,
            Class::Inf(s) => inf(s),
            Class::Zero(s) => zero(zero_sum_sign(sign_p, s, mode)),
            Class::Finite { sign, lsb_exp, sig } => {
                round_mag(sign, lsb_exp, U256::from_u128(sig), false, mode)
            }
        },
        (
            Class::Finite {
                lsb_exp: ea,
                sig: xa,
                ..
            },
            Class::Finite {
                lsb_exp: eb,
                sig: xb,
                ..
            },
            Class::Zero(sz),
        ) => {
            let prod = widening_mul(xa, xb);
            if prod.is_zero() {
                zero(zero_sum_sign(sign_p, sz, mode))
            } else {
                round_mag(sign_p, ea + eb, prod, false, mode)
            }
        }
        (
            Class::Finite {
                lsb_exp: ea,
                sig: xa,
                ..
            },
            Class::Finite {
                lsb_exp: eb,
                sig: xb,
                ..
            },
            Class::Finite {
                sign: sc,
                lsb_exp: ec,
                sig: xc,
            },
        ) => {
            let prod = widening_mul(xa, xb);
            add_finite(
                sign_p,
                ea + eb,
                prod,
                false,
                sc,
                ec,
                U256::from_u128(xc),
                false,
                mode,
            )
        }
    }
}

pub(super) fn add_with(a: Binary128, b: Binary128, arith: u32) -> Binary128 {
    match arith {
        1 => super::approx::approx_add(a, b),
        2 => add_toward_zero(a, b),
        _ => add(a, b),
    }
}

pub(super) fn sub_with(a: Binary128, b: Binary128, arith: u32) -> Binary128 {
    match arith {
        1 => super::approx::approx_sub(a, b),
        2 => add_toward_zero(a, neg(b)),
        _ => sub(a, b),
    }
}

pub(super) fn mul_with(a: Binary128, b: Binary128, arith: u32) -> Binary128 {
    match arith {
        1 => super::approx::approx_mul(a, b),
        2 => mul_toward_zero(a, b),
        _ => mul(a, b),
    }
}

pub(super) fn div_with(a: Binary128, b: Binary128, arith: u32) -> Binary128 {
    match arith {
        1 => super::approx::approx_div(a, b),
        2 => div_toward_zero(a, b),
        _ => div(a, b),
    }
}

pub(super) fn sqrt_with(a: Binary128, arith: u32) -> Binary128 {
    match arith {
        1 => super::approx::approx_sqrt(a),
        2 => sqrt_toward_zero(a),
        _ => sqrt(a),
    }
}

pub(super) fn fma_with(a: Binary128, b: Binary128, c: Binary128, arith: u32) -> Binary128 {
    match arith {
        1 => super::approx::approx_fma(a, b, c),
        2 => fma_toward_zero(a, b, c),
        _ => fma(a, b, c),
    }
}

/// Toward-zero arithmetic. The public default stays nearest-even.
pub(super) fn add_toward_zero(a: Binary128, b: Binary128) -> Binary128 {
    add_mode(a, b, RoundMode::TowardZero)
}

pub(super) fn mul_toward_zero(a: Binary128, b: Binary128) -> Binary128 {
    mul_mode(a, b, RoundMode::TowardZero)
}

pub(super) fn div_toward_zero(a: Binary128, b: Binary128) -> Binary128 {
    div_fast(a, b, RoundMode::TowardZero)
}

pub(super) fn sqrt_toward_zero(a: Binary128) -> Binary128 {
    sqrt_mode(a, RoundMode::TowardZero)
}

pub(super) fn fma_toward_zero(a: Binary128, b: Binary128, c: Binary128) -> Binary128 {
    fma_mode(a, b, c, RoundMode::TowardZero)
}

/// Directed-rounding IEEE 754 binary128 arithmetic (`TowardNegInf` / `TowardPosInf`).
pub(super) fn add_down(a: Binary128, b: Binary128) -> Binary128 {
    add_mode(a, b, RoundMode::TowardNegInf)
}

pub(super) fn add_up(a: Binary128, b: Binary128) -> Binary128 {
    add_mode(a, b, RoundMode::TowardPosInf)
}

pub(super) fn sub_down(a: Binary128, b: Binary128) -> Binary128 {
    add_mode(a, neg(b), RoundMode::TowardNegInf)
}

pub(super) fn sub_up(a: Binary128, b: Binary128) -> Binary128 {
    add_mode(a, neg(b), RoundMode::TowardPosInf)
}

pub(super) fn mul_down(a: Binary128, b: Binary128) -> Binary128 {
    mul_mode(a, b, RoundMode::TowardNegInf)
}

pub(super) fn mul_up(a: Binary128, b: Binary128) -> Binary128 {
    mul_mode(a, b, RoundMode::TowardPosInf)
}

pub(super) fn div_down(a: Binary128, b: Binary128) -> Binary128 {
    div_fast(a, b, RoundMode::TowardNegInf)
}

pub(super) fn div_up(a: Binary128, b: Binary128) -> Binary128 {
    div_fast(a, b, RoundMode::TowardPosInf)
}

pub(super) fn sqrt_down(a: Binary128) -> Binary128 {
    sqrt_mode(a, RoundMode::TowardNegInf)
}

pub(super) fn sqrt_up(a: Binary128) -> Binary128 {
    sqrt_mode(a, RoundMode::TowardPosInf)
}

pub(super) fn fma_down(a: Binary128, b: Binary128, c: Binary128) -> Binary128 {
    fma_mode(a, b, c, RoundMode::TowardNegInf)
}

pub(super) fn fma_up(a: Binary128, b: Binary128, c: Binary128) -> Binary128 {
    fma_mode(a, b, c, RoundMode::TowardPosInf)
}

/// Fused multiply-add of finite normals, or of a normal product into a zero.
/// `None` when an operand is a subnormal, an infinity, or a NaN.
/// The bits match [`Binary128::fma`] for those inputs.
#[inline]
pub(super) fn fma_normals(a: Binary128, b: Binary128, c: Binary128) -> Option<Binary128> {
    let ea = ((a.hi >> 48) & 0x7fff) as i32;
    let eb = ((b.hi >> 48) & 0x7fff) as i32;
    if ea == 0 || ea == 0x7fff || eb == 0 || eb == 0x7fff {
        return None;
    }
    if let Some(value) = fma_same_sign(a, b, c) {
        return Some(value);
    }
    let sign_p = ((a.hi ^ b.hi) >> 63) as u32;
    let prod = widening_mul(sig113(a), sig113(b));
    let exp_p = (ea - super::round::EXP_BIAS - 112) + (eb - super::round::EXP_BIAS - 112);
    if c.lo == 0 && (c.hi & 0x7fff_ffff_ffff_ffff) == 0 {
        return Some(round_mag(
            sign_p,
            exp_p,
            prod,
            false,
            RoundMode::NearestEven,
        ));
    }
    let ec = ((c.hi >> 48) & 0x7fff) as i32;
    if ec == 0 || ec == 0x7fff {
        return None;
    }
    Some(add_finite(
        sign_p,
        exp_p,
        prod,
        false,
        (c.hi >> 63) as u32,
        ec - super::round::EXP_BIAS - 112,
        U256::from_u128(sig113(c)),
        false,
        RoundMode::NearestEven,
    ))
}

/// One positive normal product, split into 64-bit limbs. `p0` is the least
/// significant limb.
#[derive(Clone, Copy)]
struct Prod {
    p0: u64,
    p1: u64,
    p2: u64,
    p3: u64,
    top: i32,
    msb: u32,
}

/// Unpacked positive normal. `sig1` holds bits 64..112, with the hidden bit at bit 48.
#[derive(Clone, Copy)]
struct Acc {
    exp: i32,
    sig0: u64,
    sig1: u64,
}

/// Positive normals whose product is at most 60 binades above `c`.
/// The accumulator in a long dot sits in this region after the first terms.
#[inline(always)]
fn fma_acc_ge(a: Binary128, b: Binary128, c: Binary128) -> Option<Binary128> {
    let prod = mul_pos(a, b)?;
    if c.lo == 0 && c.hi == 0 {
        return Some(pack_acc(round_prod(prod)?));
    }
    let acc = acc_from(c)?;
    Some(pack_acc(add_prod(acc, prod)?))
}

#[inline(always)]
/// Finite normals whose product is a finite normal.
/// Subnormals, specials, and overflow return `None`.
/// x86_64 slices use the register product. This path remains for NEON.
#[cfg_attr(not(target_arch = "aarch64"), allow(dead_code))]
pub(super) fn mul_normals(a: Binary128, b: Binary128) -> Option<Binary128> {
    let sign = (a.hi ^ b.hi) & (1u64 << 63);
    let a = Binary128 {
        lo: a.lo,
        hi: a.hi & !(1u64 << 63),
    };
    let b = Binary128 {
        lo: b.lo,
        hi: b.hi & !(1u64 << 63),
    };
    let prod = mul_pos(a, b)?;
    let acc = round_prod(prod)?;
    let mut out = pack_acc(acc);
    out.hi |= sign;
    Some(out)
}

#[inline(always)]
fn mul_pos(a: Binary128, b: Binary128) -> Option<Prod> {
    let ea = (a.hi >> 48) & 0x7fff;
    let eb = (b.hi >> 48) & 0x7fff;
    if ea.wrapping_sub(1) >= 0x7ffe || eb.wrapping_sub(1) >= 0x7ffe || (a.hi | b.hi) >> 63 != 0 {
        return None;
    }
    let a1 = (a.hi & 0x0000_ffff_ffff_ffff) | (1u64 << 48);
    let b1 = (b.hi & 0x0000_ffff_ffff_ffff) | (1u64 << 48);
    let p00 = u128::from(a.lo) * u128::from(b.lo);
    let p01 = u128::from(a.lo) * u128::from(b1);
    let p10 = u128::from(a1) * u128::from(b.lo);
    let p11 = u128::from(a1) * u128::from(b1);
    let mid = (p00 >> 64) + (p01 & 0xffff_ffff_ffff_ffff) + (p10 & 0xffff_ffff_ffff_ffff);
    let hi = p11 + (p01 >> 64) + (p10 >> 64) + (mid >> 64);
    let p3 = (hi >> 64) as u64;
    if p3 == 0 {
        return None;
    }
    let msb = 255 - p3.leading_zeros();
    let top = ea as i32 + eb as i32 - 32990 + msb as i32;
    Some(Prod {
        p0: p00 as u64,
        p1: mid as u64,
        p2: hi as u64,
        p3,
        top,
        msb,
    })
}

#[inline(always)]
fn acc_from(c: Binary128) -> Option<Acc> {
    let exp = ((c.hi >> 48) & 0x7fff) as i32;
    if c.hi >> 63 != 0 || exp.wrapping_sub(1) as u32 >= 0x7ffe {
        return None;
    }
    Some(Acc {
        exp: exp - 16383,
        sig0: c.lo,
        sig1: (c.hi & 0x0000_ffff_ffff_ffff) | (1u64 << 48),
    })
}

#[inline(always)]
fn round_prod(p: Prod) -> Option<Acc> {
    let (low, high, round_bit, sticky) = align_product(p.p0, p.p1, p.p2, p.p3, p.msb - 112);
    finish(p.top, low, high & ((1u64 << 49) - 1), round_bit, sticky)
}

#[inline(always)]
fn add_prod(acc: Acc, p: Prod) -> Option<Acc> {
    let gap = acc.exp - p.top;
    // Far below the round bit, an exact normal does not change.
    if gap > 113 {
        return Some(acc);
    }
    if gap < 0 {
        return None;
    }
    let (low, high, round_bit, sticky) =
        align_product(p.p0, p.p1, p.p2, p.p3, p.msb - 112 + gap as u32);
    if high >> 49 != 0 {
        return None;
    }
    let (sum0, carry) = acc.sig0.overflowing_add(low);
    let sum1 = acc.sig1 + high + u64::from(carry);
    if sum1 >> 49 != 0 {
        let new0 = (sum0 >> 1) | (sum1 << 63);
        let new1 = (sum1 >> 1) & ((1u64 << 49) - 1);
        finish(acc.exp + 1, new0, new1, sum0 & 1 == 1, round_bit || sticky)
    } else {
        finish(acc.exp, sum0, sum1, round_bit, sticky)
    }
}

#[inline(always)]
fn finish(exp: i32, mut sig0: u64, mut sig1: u64, round_bit: bool, sticky: bool) -> Option<Acc> {
    if round_bit && (sticky || sig0 & 1 == 1) {
        let (next, carry) = sig0.overflowing_add(1);
        sig0 = next;
        sig1 += u64::from(carry);
        if sig1 >> 49 != 0 {
            sig0 = (sig0 >> 1) | (sig1 << 63);
            sig1 >>= 1;
            return bounded(exp + 1, sig0, sig1 & ((1u64 << 49) - 1));
        }
    }
    bounded(exp, sig0, sig1)
}

#[inline(always)]
fn bounded(exp: i32, sig0: u64, sig1: u64) -> Option<Acc> {
    if !(-16382..=16383).contains(&exp) {
        None
    } else {
        Some(Acc { exp, sig0, sig1 })
    }
}

#[inline(always)]
fn pack_acc(acc: Acc) -> Binary128 {
    let sig = u128::from(acc.sig0) | (u128::from(acc.sig1) << 64);
    super::round::pack_normal(0, acc.exp, sig)
}

/// `sh` is at least 64. Bits that fall off become the round bit and the sticky flag.
#[inline(always)]
fn align_product(p0: u64, p1: u64, p2: u64, p3: u64, sh: u32) -> (u64, u64, bool, bool) {
    if sh < 128 {
        let s = sh - 64;
        let low = (p1 >> s) | (p2 << (64 - s));
        let high = (p2 >> s) | (p3 << (64 - s));
        let round_bit = (p1 >> (s - 1)) & 1 == 1;
        let sticky = p0 != 0 || (s > 1 && p1 & ((1u64 << (s - 1)) - 1) != 0);
        (low, high, round_bit, sticky)
    } else {
        let s = sh - 128;
        if s == 0 {
            (
                p2,
                p3,
                p1 >> 63 == 1,
                p0 != 0 || p1 & 0x7fff_ffff_ffff_ffff != 0,
            )
        } else if s < 64 {
            let low = (p2 >> s) | (p3 << (64 - s));
            let high = p3 >> s;
            let round_bit = (p2 >> (s - 1)) & 1 == 1;
            let sticky = p0 != 0 || p1 != 0 || (s > 1 && p2 & ((1u64 << (s - 1)) - 1) != 0);
            (low, high, round_bit, sticky)
        } else {
            let n = s - 64;
            let low = if n >= 64 { 0 } else { p3 >> n };
            let round_bit = if n == 0 {
                p2 >> 63 == 1
            } else if n >= 64 {
                false
            } else {
                (p3 >> (n - 1)) & 1 == 1
            };
            let sticky = p0 != 0
                || p1 != 0
                || p2 != 0
                || (n > 1 && n < 64 && p3 & ((1u64 << (n - 1)) - 1) != 0);
            (low, 0, round_bit, sticky)
        }
    }
}

#[cfg(target_arch = "x86_64")]
/// Add a product whose leading bit is at most 14 binades under the accumulator.
#[inline(always)]
fn add_small(acc: Acc, p: Prod) -> Option<Acc> {
    let gap = acc.exp - p.top;
    if !(0..=14).contains(&gap) {
        return None;
    }
    let s = p.msb + gap as u32 - 176;
    if s >= 64 {
        return None;
    }
    let low = (p.p1 >> s) | (p.p2 << (64 - s));
    let high = (p.p2 >> s) | (p.p3 << (64 - s));
    let round_bit = (p.p1 >> (s - 1)) & 1 == 1;
    let sticky = p.p0 != 0 || (s > 1 && p.p1 & ((1u64 << (s - 1)) - 1) != 0);
    if high >> 49 != 0 {
        return None;
    }
    let (sum0, carry) = acc.sig0.overflowing_add(low);
    let sum1 = acc.sig1 + high + u64::from(carry);
    if sum1 >> 49 != 0 {
        let new0 = (sum0 >> 1) | (sum1 << 63);
        let new1 = (sum1 >> 1) & ((1u64 << 49) - 1);
        finish(acc.exp + 1, new0, new1, sum0 & 1 == 1, round_bit || sticky)
    } else {
        finish(acc.exp, sum0, sum1, round_bit, sticky)
    }
}

#[cfg(target_arch = "x86_64")]
/// Multiply two values whose exponent field is `0x3fff`. The leading exponent
/// is 0 or 1.
#[inline(always)]
fn mul_unit(a: Binary128, b: Binary128) -> Prod {
    let a1 = (a.hi & 0x0000_ffff_ffff_ffff) | (1u64 << 48);
    let b1 = (b.hi & 0x0000_ffff_ffff_ffff) | (1u64 << 48);
    let p00 = u128::from(a.lo) * u128::from(b.lo);
    let p01 = u128::from(a.lo) * u128::from(b1);
    let p10 = u128::from(a1) * u128::from(b.lo);
    let p11 = u128::from(a1) * u128::from(b1);
    let mid = (p00 >> 64) + (p01 & 0xffff_ffff_ffff_ffff) + (p10 & 0xffff_ffff_ffff_ffff);
    let hi = p11 + (p01 >> 64) + (p10 >> 64) + (mid >> 64);
    let p3 = (hi >> 64) as u64;
    let msb = 224 + ((p3 >> 33) as u32 & 1);
    Prod {
        p0: p00 as u64,
        p1: mid as u64,
        p2: hi as u64,
        p3,
        top: (msb as i32) - 224,
        msb,
    }
}

#[cfg(target_arch = "x86_64")]
/// Accumulator already at least one binade above the product.
/// The shift count stays in `1..64` for a dot of at most 1024 unit-interval terms.
#[inline(always)]
fn add_unit(acc: Acc, p: Prod) -> Acc {
    let gap = (acc.exp - p.top) as u32;
    let s = (p.msb + gap - 176) & 63;
    let low = p.p1.unbounded_shr(s) | p.p2.unbounded_shl(64 - s);
    let high = p.p2.unbounded_shr(s) | p.p3.unbounded_shl(64 - s);
    let below = s.wrapping_sub(1);
    let round_bit = p.p1.unbounded_shr(below) & 1 == 1;
    let sticky = p.p0 != 0 || p.p1 & 1u64.unbounded_shl(below).wrapping_sub(1) != 0;
    let (mut sig0, carry) = acc.sig0.overflowing_add(low);
    let mut sig1 = acc.sig1 + high + u64::from(carry);
    let mut exp = acc.exp;
    let mut round_bit = round_bit;
    let mut sticky = sticky;
    if sig1 >> 49 != 0 {
        let dropped = sig0 & 1 == 1;
        sig0 = (sig0 >> 1) | (sig1 << 63);
        sig1 = (sig1 >> 1) & ((1u64 << 49) - 1);
        exp += 1;
        sticky = sticky || round_bit;
        round_bit = dropped;
    }
    if round_bit && (sticky || sig0 & 1 == 1) {
        let (next, carry) = sig0.overflowing_add(1);
        sig0 = next;
        sig1 += u64::from(carry);
        if sig1 >> 49 != 0 {
            sig0 = (sig0 >> 1) | (sig1 << 63);
            sig1 = (sig1 >> 1) & ((1u64 << 49) - 1);
            exp += 1;
        }
    }
    Acc { exp, sig0, sig1 }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "bmi2")]
#[inline(never)]
fn dot4_tail(
    row: *const Binary128,
    cols: [*const Binary128; 4],
    n: usize,
    acc: [Acc; 4],
) -> [Acc; 4] {
    let mut acc = acc;
    let mut p = 4usize;
    while p < n {
        let a = unsafe { *row.add(p) };
        acc[0] = add_unit(acc[0], mul_unit(a, unsafe { *cols[0].add(p) }));
        acc[1] = add_unit(acc[1], mul_unit(a, unsafe { *cols[1].add(p) }));
        acc[2] = add_unit(acc[2], mul_unit(a, unsafe { *cols[2].add(p) }));
        acc[3] = add_unit(acc[3], mul_unit(a, unsafe { *cols[3].add(p) }));
        p += 1;
    }
    acc
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "bmi2")]
unsafe fn dot4_body(row: &[Binary128], cols: [&[Binary128]; 4]) -> Option<[Binary128; 4]> {
    let n = row.len();
    let mut acc = [Acc {
        exp: 0,
        sig0: 0,
        sig1: 0,
    }; 4];
    for (p, a) in row.iter().take(4).copied().enumerate() {
        for j in 0..4 {
            let prod = mul_unit(a, cols[j][p]);
            acc[j] = if p == 0 {
                round_prod(prod)?
            } else {
                match add_small(acc[j], prod) {
                    Some(sum) => sum,
                    None => cold_step(acc[j], a, cols[j][p])?,
                }
            };
        }
    }
    let acc = dot4_tail(
        row.as_ptr(),
        [
            cols[0].as_ptr(),
            cols[1].as_ptr(),
            cols[2].as_ptr(),
            cols[3].as_ptr(),
        ],
        n,
        acc,
    );
    Some([
        pack_acc(acc[0]),
        pack_acc(acc[1]),
        pack_acc(acc[2]),
        pack_acc(acc[3]),
    ])
}

/// Four columns in one pass. The caller has already checked the exponent field.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "bmi2")]
pub(super) unsafe fn dot4_unit(
    row: &[Binary128],
    cols: [&[Binary128]; 4],
) -> Option<[Binary128; 4]> {
    unsafe { dot4_body(row, cols) }
}

/// Sequential correctly rounded dot for positive normals, kept unpacked.
/// The product for the next element is started before the current add.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "bmi2")]
pub(super) unsafe fn dot_unpacked(x: &[Binary128], y: &[Binary128]) -> Option<Binary128> {
    unsafe { dot_ptr(x, y.as_ptr(), 1, None) }
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn load_at(y: *const Binary128, index: usize, stride: usize) -> Binary128 {
    unsafe { *y.add(index * stride) }
}

/// `start` is the accumulator already rounded. `None` starts from zero.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "bmi2")]
pub(super) unsafe fn dot_ptr(
    x: &[Binary128],
    y: *const Binary128,
    stride: usize,
    start: Option<Binary128>,
) -> Option<Binary128> {
    let n = x.len();
    let acc = match start {
        Some(value) if value.lo == 0 && value.hi == 0 => None,
        Some(value) => Some(acc_from(value)?),
        None => None,
    };
    if n == 0 {
        return Some(match acc {
            Some(value) => pack_acc(value),
            None => Binary128::ZERO,
        });
    }
    let mut idx = 0usize;
    let mut acc = match acc {
        Some(value) => value,
        None => {
            let first = mul_pos(x[0], unsafe { load_at(y, 0, stride) })?;
            let value = round_prod(first)?;
            if n == 1 {
                return Some(pack_acc(value));
            }
            idx = 1;
            value
        }
    };
    let mut prod = mul_pos(x[idx], unsafe { load_at(y, idx, stride) })?;
    let mut prod_i = idx;
    idx += 1;
    while idx < n {
        let next = mul_pos(x[idx], unsafe { load_at(y, idx, stride) })?;
        acc = match add_prod(acc, prod) {
            Some(sum) => sum,
            None => cold_step(acc, x[prod_i], unsafe { load_at(y, prod_i, stride) })?,
        };
        prod = next;
        prod_i = idx;
        idx += 1;
    }
    acc = match add_prod(acc, prod) {
        Some(sum) => sum,
        None => cold_step(acc, x[prod_i], unsafe { load_at(y, prod_i, stride) })?,
    };
    Some(pack_acc(acc))
}

/// Signed running total. The magnitude stays a finite normal.
#[cfg(any(test, all(feature = "std", target_arch = "x86_64")))]
#[derive(Clone, Copy)]
struct SignedAcc {
    acc: Acc,
    sign: u32,
}

/// Correctly rounded dot of finite normals, either sign.
/// `None` when a value is not a finite normal or a step leaves that set.
#[cfg(any(test, all(feature = "std", target_arch = "x86_64")))]
#[inline(never)]
pub(super) fn dot_mixed(x: &[Binary128], y: &[Binary128]) -> Option<Binary128> {
    let n = x.len();
    if n == 0 {
        return Some(Binary128::ZERO);
    }
    let (prod, sign) = mul_signed(x[0], y[0])?;
    let mut acc = SignedAcc {
        acc: round_prod(prod)?,
        sign,
    };
    for i in 1..n {
        let (prod, sign_p) = mul_signed(x[i], y[i])?;
        acc = if let Some(sum) = step_signed(acc, prod, sign_p) {
            sum
        } else {
            cold_mixed(acc, x[i], y[i])?
        };
    }
    Some(pack_signed(acc))
}

#[cfg(any(test, all(feature = "std", target_arch = "x86_64")))]
#[cold]
#[inline(never)]
fn cold_mixed(acc: SignedAcc, a: Binary128, b: Binary128) -> Option<SignedAcc> {
    let got = fma_normals(a, b, pack_signed(acc))?;
    unpack_signed(got)
}

#[cfg(any(test, all(feature = "std", target_arch = "x86_64")))]
fn mul_signed(a: Binary128, b: Binary128) -> Option<(Prod, u32)> {
    let sign = ((a.hi ^ b.hi) >> 63) as u32;
    let a = Binary128 {
        lo: a.lo,
        hi: a.hi & !(1u64 << 63),
    };
    let b = Binary128 {
        lo: b.lo,
        hi: b.hi & !(1u64 << 63),
    };
    Some((mul_pos(a, b)?, sign))
}

#[cfg(any(test, all(feature = "std", target_arch = "x86_64")))]
#[inline(always)]
fn step_signed(acc: SignedAcc, prod: Prod, sign_p: u32) -> Option<SignedAcc> {
    if sign_p == acc.sign {
        return Some(SignedAcc {
            acc: add_prod(acc.acc, prod)?,
            sign: acc.sign,
        });
    }
    let gap = acc.acc.exp - prod.top;
    if gap > 113 {
        // Below a power of two the spacing halves, so a product just under
        // half an ulp can still round the total down.
        if gap == 114 && acc.acc.sig0 == 0 && acc.acc.sig1 == 1u64 << 48 {
            return None;
        }
        return Some(acc);
    }
    if gap < 0 {
        return None;
    }
    let (low, high, round_bit, sticky) = align_product(
        prod.p0,
        prod.p1,
        prod.p2,
        prod.p3,
        prod.msb - 112 + gap as u32,
    );
    if high >> 49 != 0 {
        return None;
    }
    Some(SignedAcc {
        acc: sub_aligned(acc.acc, low, high, round_bit, sticky)?,
        sign: acc.sign,
    })
}

/// `None` unless the exact difference stays in the binade of `acc`.
/// Only there is the rounding position the one of `acc`.
#[cfg(any(test, all(feature = "std", target_arch = "x86_64")))]
#[inline(always)]
fn sub_aligned(acc: Acc, low: u64, high: u64, round_bit: bool, sticky: bool) -> Option<Acc> {
    let (mut sig0, borrow0) = acc.sig0.overflowing_sub(low);
    let (mut sig1, borrow1) = acc.sig1.overflowing_sub(high + u64::from(borrow0));
    if borrow1 || sig1 & (1u64 << 48) == 0 {
        return None;
    }
    if (round_bit || sticky) && sig0 == 0 && sig1 == 1u64 << 48 {
        return None;
    }
    if round_bit && (sticky || sig0 & 1 == 1) {
        let (next, borrow) = sig0.overflowing_sub(1);
        sig0 = next;
        sig1 -= u64::from(borrow);
    }
    bounded(acc.exp, sig0, sig1)
}

#[cfg(any(test, all(feature = "std", target_arch = "x86_64")))]
fn pack_signed(acc: SignedAcc) -> Binary128 {
    let mut out = pack_acc(acc.acc);
    out.hi |= u64::from(acc.sign) << 63;
    out
}

#[cfg(any(test, all(feature = "std", target_arch = "x86_64")))]
fn unpack_signed(value: Binary128) -> Option<SignedAcc> {
    if value.lo == 0 && value.hi & 0x7fff_ffff_ffff_ffff == 0 {
        return None;
    }
    let sign = (value.hi >> 63) as u32;
    let mag = Binary128 {
        lo: value.lo,
        hi: value.hi & 0x7fff_ffff_ffff_ffff,
    };
    Some(SignedAcc {
        acc: acc_from(mag)?,
        sign,
    })
}

#[cfg(target_arch = "x86_64")]
#[inline(never)]
fn cold_step(acc: Acc, a: Binary128, b: Binary128) -> Option<Acc> {
    acc_from(fma_cold(a, b, pack_acc(acc)))
}

/// Finite-normal fused multiply-add, either sign.
/// `None` leaves the general kernel to handle specials, subnormals, a
/// cancelled residue that no longer sits in this window, and overflow.
#[inline]
fn fma_same_sign(a: Binary128, b: Binary128, c: Binary128) -> Option<Binary128> {
    let ea = ((a.hi >> 48) & 0x7fff) as i32;
    let eb = ((b.hi >> 48) & 0x7fff) as i32;
    if ea == 0 || ea == 0x7fff || eb == 0 || eb == 0x7fff {
        return None;
    }
    let sign = (a.hi ^ b.hi) >> 63;
    let xa = sig113(a);
    let xb = sig113(b);
    let prod = widening_mul(xa, xb);
    let plo = prod.lo;
    let phi = prod.hi;
    let p_msb = word_msb(plo, phi)?;
    let top_p = ea + eb - 32990 + p_msb as i32;
    if c.lo == 0 && (c.hi & 0x7fff_ffff_ffff_ffff) == 0 {
        return round_words(sign as u32, top_p, plo, phi, false);
    }
    let ec = ((c.hi >> 48) & 0x7fff) as i32;
    if ec == 0 || ec == 0x7fff {
        return None;
    }
    let sign_c = c.hi >> 63;
    let same = sign_c == sign;
    let top_c = ec - 16383;
    if same && top_c + 130 < top_p {
        return round_words(sign as u32, top_p, plo, phi, true);
    }
    if same && top_p + 130 < top_c {
        return round_words(sign as u32, top_c, sig113(c), 0, true);
    }
    let (hi_lo, hi_hi, hi_top, hi_sign, lo_lo, lo_hi, lo_top, lo_sign) = if top_p >= top_c {
        (plo, phi, top_p, sign, sig113(c), 0u128, top_c, sign_c)
    } else {
        (sig113(c), 0, top_c, sign_c, plo, phi, top_p, sign)
    };
    let hi_msb = word_msb(hi_lo, hi_hi)?;
    let lo_msb = word_msb(lo_lo, lo_hi)?;
    let delta = (hi_top - hi_msb as i32) - (lo_top - lo_msb as i32);
    // Keep the round bit and a run of sticky bits inside the 256-bit word.
    let anchor = 240u32;
    let up = anchor - hi_msb;
    let (hi_lo, hi_hi, _) = shl_words(hi_lo, hi_hi, up)?;
    let net = delta - up as i32;
    let (lo_lo, lo_hi, sticky) = if net >= 0 {
        shr_words(lo_lo, lo_hi, net as u32)
    } else {
        let (lo_lo, lo_hi, _) = shl_words(lo_lo, lo_hi, (-net) as u32)?;
        (lo_lo, lo_hi, false)
    };
    let (sum_lo, sum_hi, out_sign, sticky) = if same {
        let (sum_lo, carry) = hi_lo.overflowing_add(lo_lo);
        let sum_hi = hi_hi + lo_hi + u128::from(carry);
        if sum_hi < hi_hi {
            return None;
        }
        (sum_lo, sum_hi, hi_sign, sticky)
    } else {
        let (diff_lo, borrow0) = hi_lo.overflowing_sub(lo_lo);
        let (diff_hi, borrow1) = hi_hi.overflowing_sub(lo_hi);
        let (diff_hi, borrow2) = diff_hi.overflowing_sub(u128::from(borrow0));
        let flipped = borrow1 || borrow2;
        let (mag_lo, mag_hi, out_sign) = if flipped {
            let (nlo, carry) = (!diff_lo).overflowing_add(1);
            let nhi = (!diff_hi).wrapping_add(u128::from(carry));
            (nlo, nhi, lo_sign)
        } else {
            (diff_lo, diff_hi, hi_sign)
        };
        // Bits of the smaller magnitude that fell off bit 0 were subtracted
        // when it was the original `lo`, and added when the subtract flipped.
        let (mag_lo, mag_hi) = if sticky && !flipped {
            if mag_lo == 0 && mag_hi == 0 {
                return None;
            }
            let (nlo, borrow) = mag_lo.overflowing_sub(1);
            let nhi = mag_hi.wrapping_sub(u128::from(borrow));
            if nlo == 0 && nhi == 0 {
                return None;
            }
            (nlo, nhi)
        } else {
            (mag_lo, mag_hi)
        };
        (mag_lo, mag_hi, out_sign, sticky)
    };
    let Some(lead) = word_msb(sum_lo, sum_hi) else {
        return Some(Binary128::ZERO);
    };
    // `sum_top` is the weight of the leading bit. A left shift keeps that weight.
    let sum_top = hi_top + lead as i32 - anchor as i32;
    let (sum_lo, sum_hi) = if lead < 112 {
        let (lo, hi, _) = shl_words(sum_lo, sum_hi, 112 - lead)?;
        (lo, hi)
    } else {
        (sum_lo, sum_hi)
    };
    round_words(out_sign as u32, sum_top, sum_lo, sum_hi, sticky)
}

#[inline(always)]
fn sig113(x: Binary128) -> u128 {
    (1u128 << 112) | ((x.hi as u128 & 0x0000_ffff_ffff_ffff) << 64) | x.lo as u128
}

#[inline(always)]
fn word_msb(lo: u128, hi: u128) -> Option<u32> {
    if hi != 0 {
        Some(255 - hi.leading_zeros())
    } else if lo != 0 {
        Some(127 - lo.leading_zeros())
    } else {
        None
    }
}

#[inline(always)]
fn shl_words(lo: u128, hi: u128, sh: u32) -> Option<(u128, u128, bool)> {
    if sh == 0 {
        Some((lo, hi, false))
    } else if sh >= 128 {
        let n = sh - 128;
        if hi != 0 || n >= 128 || lo.leading_zeros() < n {
            None
        } else {
            Some((0, lo << n, false))
        }
    } else if hi.leading_zeros() < sh {
        None
    } else {
        Some((lo << sh, (hi << sh) | (lo >> (128 - sh)), false))
    }
}

#[inline(always)]
fn shr_words(lo: u128, hi: u128, sh: u32) -> (u128, u128, bool) {
    if sh == 0 {
        (lo, hi, false)
    } else if sh >= 256 {
        (0, 0, lo != 0 || hi != 0)
    } else if sh >= 128 {
        let n = sh - 128;
        let sticky = lo != 0 || (n > 0 && hi << (128 - n) != 0);
        (hi >> n, 0, sticky)
    } else {
        let sticky = lo << (128 - sh) != 0;
        ((lo >> sh) | (hi << (128 - sh)), hi >> sh, sticky)
    }
}

#[inline(always)]
fn round_words(sign: u32, top: i32, lo: u128, hi: u128, extra: bool) -> Option<Binary128> {
    let msb = if hi != 0 {
        255 - hi.leading_zeros()
    } else if lo != 0 {
        127 - lo.leading_zeros()
    } else {
        return Some(Binary128::ZERO);
    };
    if msb < 112 || !(-16382..=16383).contains(&top) {
        return None;
    }
    let sh = msb - 112;
    let (sig_lo, _, _) = shr_words(lo, hi, sh);
    let mut sig = sig_lo & ((1u128 << 113) - 1);
    let round_bit = sh > 0 && bit_at(lo, hi, sh - 1);
    let sticky = extra || (sh > 1 && bits_below(lo, hi, sh - 1));
    let mut exp = top;
    if round_bit && (sticky || sig & 1 == 1) {
        sig += 1;
    }
    if sig >> 113 != 0 {
        sig >>= 1;
        exp += 1;
    }
    if !(-16382..=16383).contains(&exp) {
        return None;
    }
    Some(super::round::pack_normal(sign, exp, sig))
}

#[inline(always)]
fn bit_at(lo: u128, hi: u128, pos: u32) -> bool {
    if pos >= 128 {
        (hi >> (pos - 128)) & 1 == 1
    } else {
        (lo >> pos) & 1 == 1
    }
}

#[inline(always)]
fn bits_below(lo: u128, hi: u128, pos: u32) -> bool {
    if pos >= 256 {
        lo != 0 || hi != 0
    } else if pos > 128 {
        lo != 0 || hi & ((1u128 << (pos - 128)) - 1) != 0
    } else if pos == 128 {
        lo != 0
    } else if pos == 0 {
        false
    } else {
        lo & ((1u128 << pos) - 1) != 0
    }
}

#[cfg(test)]
mod fast_fma_tests {
    use super::{RoundMode, fma, fma_acc_ge, fma_mode, fma_normals};
    use crate::binary128::Binary128;
    use alloc::vec::Vec;

    #[test]
    fn same_sign_fma_matches_the_general_kernel() {
        let mut state = 0x1234_5678_9abc_def0u64;
        let mut next = || {
            state = state.wrapping_mul(0x5851_f42d_4c95_7f2d).wrapping_add(1);
            state
        };
        for _ in 0..8000 {
            let mut a = normal(next());
            let mut b = normal(next());
            if next() & 1 == 1 {
                a.hi |= 1 << 63;
            }
            if next() & 1 == 1 {
                b.hi |= 1 << 63;
            }
            let c = if next() % 11 == 0 {
                Binary128::ZERO
            } else {
                let mut c = normal(next());
                let sign = ((a.hi ^ b.hi) >> 63) << 63;
                c.hi = (c.hi & 0x7fff_ffff_ffff_ffff) | sign;
                c
            };
            let got = fma(a, b, c);
            let expect = fma_mode(a, b, c, RoundMode::NearestEven);
            assert_eq!(got, expect, "{a:?} {b:?} {c:?}");
        }
        let mut acc = Binary128::ZERO;
        let mut slow = Binary128::ZERO;
        for i in 0..200 {
            let x = Binary128::from_bits(i * 17, 0x3fff_0000_0000_0000 | (i * 3));
            let y = Binary128::from_bits(i * 9, 0x3fff_0000_0000_0000 | (i * 5));
            acc = fma(x, y, acc);
            slow = fma_mode(x, y, slow, RoundMode::NearestEven);
        }
        assert_eq!(acc, slow);
        let mut acc = Binary128::ZERO;
        for i in 0..80 {
            let x = Binary128::from_bits(i * 17 + 1, 0x3fff_0000_0000_0000 | (i * 3));
            let y = Binary128::from_bits(i * 9 + 3, 0x3fff_0000_0000_0000 | (i * 5));
            let got = fma_acc_ge(x, y, acc).expect("unit interval stays on the short path");
            acc = fma_mode(x, y, acc, RoundMode::NearestEven);
            assert_eq!(got, acc);
        }
        #[cfg(all(target_arch = "x86_64", feature = "std"))]
        if std::is_x86_feature_detected!("bmi2") {
            let mut cols = [Vec::new(), Vec::new(), Vec::new(), Vec::new()];
            let mut row = Vec::new();
            let mut state = 9u64;
            for _ in 0..512 {
                state = state.wrapping_mul(0x9e37_79b9_7f4a_7c15).wrapping_add(1);
                row.push(Binary128::from_bits(
                    state,
                    0x3fff_0000_0000_0000 | (state & 0x0000_ffff_ffff_ffff),
                ));
                for col in &mut cols {
                    state = state.wrapping_mul(0x9e37_79b9_7f4a_7c15).wrapping_add(1);
                    col.push(Binary128::from_bits(
                        state,
                        0x3fff_0000_0000_0000 | (state & 0x0000_ffff_ffff_ffff),
                    ));
                }
            }
            for n in [32usize, 128, 512] {
                let got = unsafe {
                    super::dot4_unit(
                        &row[..n],
                        [&cols[0][..n], &cols[1][..n], &cols[2][..n], &cols[3][..n]],
                    )
                    .expect("unit columns")
                };
                for j in 0..4 {
                    let mut acc = Binary128::ZERO;
                    for (p, item) in row.iter().take(n).enumerate() {
                        acc = fma_mode(*item, cols[j][p], acc, RoundMode::NearestEven);
                    }
                    assert_eq!(got[j], acc, "column {j} length {n}");
                }
            }
        }
    }

    #[test]
    fn mixed_dot_matches_the_fma_chain() {
        let mut state = 0x0f1e_2d3c_4b5a_6978u64;
        let mut next = || {
            state = state.wrapping_mul(0x5851_f42d_4c95_7f2d).wrapping_add(1);
            state
        };
        for (n, spread) in [
            (1usize, 1u64),
            (2, 4),
            (8, 16),
            (17, 32),
            (64, 48),
            (200, 64),
        ] {
            let mut x = Vec::new();
            let mut y = Vec::new();
            for _ in 0..n {
                let bits = next();
                let exp = 0x3fe0 + (bits % spread);
                let mut a = Binary128::from_bits(
                    bits.wrapping_mul(3),
                    (exp << 48) | (bits & 0x0000_ffff_ffff_fffe),
                );
                let ybits = next();
                let yexp = 0x3fe0 + (ybits % spread);
                let mut b = Binary128::from_bits(
                    ybits.wrapping_mul(5),
                    (yexp << 48) | (ybits & 0x0000_ffff_ffff_fffe),
                );
                if bits & 1 == 1 {
                    a = a.neg();
                }
                if ybits & 2 == 2 {
                    b = b.neg();
                }
                x.push(a);
                y.push(b);
            }
            let mut expect = Binary128::ZERO;
            for i in 0..n {
                expect = x[i].fma(y[i], expect);
            }
            let got = super::dot_mixed(&x, &y).expect("finite chain");
            assert_eq!(got, expect, "n {n} spread {spread}");
        }
    }

    #[test]
    fn mixed_dot_rounds_a_cancelled_total_in_the_lower_binade() {
        let one = Binary128::ONE;
        // 1 - 1.25 * 2^-113, 1 - 2^-114, and 1 - 1.75 * 2^-114 sit below a power of two.
        let below_one = [
            (
                Binary128::from_bits(0, 0xbfc3_4000_0000_0000),
                Binary128::from_bits(0, 0x3fca_0000_0000_0000),
            ),
            (
                Binary128::from_bits(0, 0xbfc3_0000_0000_0000),
                Binary128::from_bits(0, 0x3fc9_0000_0000_0000),
            ),
            (
                Binary128::from_bits(0, 0xbfc3_c000_0000_0000),
                Binary128::from_bits(0, 0x3fc9_0000_0000_0000),
            ),
        ];
        for (a, b) in below_one {
            let x = [one, a];
            let y = [one, b];
            let expect = a.fma(b, one.fma(one, Binary128::ZERO));
            if let Some(got) = super::dot_mixed(&x, &y) {
                assert_eq!(got, expect, "{a:?} {b:?}");
            }
        }
        let mut state = 0x2545_f491_4f6c_dd1du64;
        let mut next = || {
            state = state.wrapping_mul(0x5851_f42d_4c95_7f2d).wrapping_add(1);
            state >> 1
        };
        for trial in 0..4000 {
            let n = 2 + trial % 6;
            let mut x = Vec::new();
            let mut y = Vec::new();
            for _ in 0..n {
                let bits = next();
                let a = Binary128::from_bits(
                    next(),
                    ((0x3fff - bits % 3) << 48) | (bits & 0xffff_ffff_ffff),
                );
                x.push(if next() & 1 == 1 { a.neg() } else { a });
                y.push(Binary128::from_bits(
                    next(),
                    (0x3fff << 48) | (next() & 0xffff_ffff_ffff),
                ));
            }
            let mut expect = Binary128::ZERO;
            for i in 0..n {
                expect = x[i].fma(y[i], expect);
            }
            if let Some(got) = super::dot_mixed(&x, &y) {
                assert_eq!(got, expect, "trial {trial}");
            }
        }
    }

    #[test]
    fn normal_fma_matches_the_public_fma() {
        let mut state = 0x0f1e_2d3c_4b5a_6978u64;
        let mut next = || {
            state = state.wrapping_mul(0x5851_f42d_4c95_7f2d).wrapping_add(1);
            state
        };
        for _ in 0..4000 {
            let mut a = normal(next());
            let mut b = normal(next());
            let mut c = normal(next());
            if next() & 1 == 1 {
                a = a.neg();
            }
            if next() & 2 == 2 {
                b = b.neg();
            }
            if next() & 4 == 4 {
                c = c.neg();
            }
            if next() & 8 == 8 {
                c = Binary128::ZERO;
            }
            let got = fma_normals(a, b, c).expect("normals");
            assert_eq!(got, a.fma(b, c));
        }
        let mut acc = Binary128::ZERO;
        let mut slow = Binary128::ZERO;
        for i in 0..200 {
            let bits = next() ^ (i as u64 * 17);
            let exp = 0x3fe0 + (bits % 64);
            let x = Binary128::from_bits(
                bits.wrapping_mul(3),
                (exp << 48) | (bits & 0x0000_ffff_ffff_fffe),
            );
            let ybits = next() ^ (i as u64 * 29);
            let yexp = 0x3fe0 + (ybits % 64);
            let mut y = Binary128::from_bits(
                ybits.wrapping_mul(5),
                (yexp << 48) | (ybits & 0x0000_ffff_ffff_fffe),
            );
            let x = if i % 3 == 0 { x.neg() } else { x };
            if i % 5 == 0 {
                y = y.neg();
            }
            acc = fma_normals(x, y, acc).expect("chain");
            slow = x.fma(y, slow);
            assert_eq!(acc, slow, "step {i}");
        }
    }

    fn normal(bits: u64) -> Binary128 {
        let exp = 1 + (bits % 0x7ffd);
        Binary128::from_bits(
            bits.wrapping_mul(3),
            (exp << 48) | (bits & 0x0000_ffff_ffff_fffe),
        )
    }
}
