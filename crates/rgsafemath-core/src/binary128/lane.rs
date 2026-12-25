// MIT License
// Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>

//! Straight-line multiply and fused multiply-add for finite normals.
//! The slice kernels run these steps in SIMD and call [`fast_fma`] for a
//! lane the vector path does not own. `None` means the scalar kernel.

use super::Binary128;
use super::round::pack_normal;

/// Exact product of two normals whose leading bit sits at 224 or 225.
#[derive(Clone, Copy)]
pub(super) struct Limbs {
    pub sign: u32,
    pub p0: u64,
    pub p1: u64,
    pub p2: u64,
    pub p3: u64,
    pub top: i32,
    pub msb: u32,
}

/// Both factors are normals and the rounded product stays normal.
pub(super) fn mul_easy(a: Binary128, b: Binary128) -> bool {
    let ea = (a.hi >> 48) & 0x7fff;
    let eb = (b.hi >> 48) & 0x7fff;
    if ea == 0 || eb == 0 || ea >= 0x7fff || eb >= 0x7fff {
        return false;
    }
    let sum = ea + eb;
    (16384..=49147).contains(&sum)
}

/// Which straight-line formula owns this lane.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum FastKind {
    Slow,
    Mul,
    Close,
    Dom,
}

pub(super) fn fast_kind(a: Binary128, b: Binary128, c: Binary128) -> FastKind {
    if !mul_easy(a, b) {
        return FastKind::Slow;
    }
    if c.lo == 0 && (c.hi & 0x7fff_ffff_ffff_ffff) == 0 {
        return FastKind::Mul;
    }
    let ec = (c.hi >> 48) & 0x7fff;
    let sign = (a.hi ^ b.hi) >> 63;
    if ec == 0 || ec >= 0x7fff || (c.hi >> 63) != sign {
        return FastKind::Slow;
    }
    let sum = ((a.hi >> 48) & 0x7fff) + ((b.hi >> 48) & 0x7fff);
    let t0 = sum as i32 - 32766;
    let t1 = t0 + 1;
    let tc = ec as i32 - 16383;
    let g0 = tc - t0;
    let g1 = tc - t1;
    if (-14..=14).contains(&g0)
        && (-14..=14).contains(&g1)
        && t1 <= 16381
        && (-16382..=16381).contains(&tc)
    {
        return FastKind::Close;
    }
    let dominates = |gap: i32| gap <= -131 || gap >= 131;
    if dominates(g0) && dominates(g1) && (g0 > 0) == (g1 > 0) {
        return FastKind::Dom;
    }
    FastKind::Slow
}

/// Product of two normals, or `None` when a lane must take the scalar kernel.
pub(super) fn mul_limbs(a: Binary128, b: Binary128) -> Option<Limbs> {
    let ea = (a.hi >> 48) & 0x7fff;
    let eb = (b.hi >> 48) & 0x7fff;
    if ea == 0 || eb == 0 || ea >= 0x7fff || eb >= 0x7fff {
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
    let msb = 255 - p3.leading_zeros();
    if !(224..=225).contains(&msb) {
        return None;
    }
    let top = ea as i32 + eb as i32 - 32990 + msb as i32;
    if !(-16382..=16382).contains(&top) {
        return None;
    }
    Some(Limbs {
        sign: ((a.hi ^ b.hi) >> 63) as u32,
        p0: p00 as u64,
        p1: mid as u64,
        p2: hi as u64,
        p3,
        top,
        msb,
    })
}

pub(super) fn round_limbs(l: &Limbs, extra_sticky: bool) -> Option<Binary128> {
    let s = l.msb - 176;
    debug_assert!((48..=49).contains(&s));
    let low = (l.p1 >> s) | (l.p2 << (64 - s));
    let high = (l.p2 >> s) | (l.p3 << (64 - s));
    debug_assert_eq!(high >> 49, 0);
    let round_bit = (l.p1 >> (s - 1)) & 1 == 1;
    let sticky = extra_sticky || l.p0 != 0 || low_bits(l.p1, s - 1);
    round_sig(l.sign, l.top, low, high, round_bit, sticky)
}

/// Same-sign normal fused multiply-add, including a zero addend.
/// Opposite signs, subnormals, and overflow stay on the scalar kernel.
pub(super) fn fast_fma(a: Binary128, b: Binary128, c: Binary128) -> Option<Binary128> {
    let limbs = mul_limbs(a, b)?;
    if c.lo == 0 && (c.hi & 0x7fff_ffff_ffff_ffff) == 0 {
        return round_limbs(&limbs, false);
    }
    let ec = ((c.hi >> 48) & 0x7fff) as i32;
    if (c.hi >> 63) != u64::from(limbs.sign) || ec == 0 || ec == 0x7fff {
        return None;
    }
    let top_c = ec - 16383;
    let gap = top_c - limbs.top;
    // More than 130 binades below a leading bit cannot reach its round bit.
    if gap >= 131 {
        return Some(c);
    }
    if gap <= -131 {
        return round_limbs(&limbs, true);
    }
    if (-14..=14).contains(&gap) {
        return close_small(&limbs, c, top_c, gap);
    }
    fma_words(&limbs, c, top_c)
}

fn close_small(l: &Limbs, c: Binary128, top_c: i32, gap: i32) -> Option<Binary128> {
    let (c0, c1) = sig_parts(c);
    if gap >= 0 {
        let g = gap as u32;
        let s = l.msb - 176 + g;
        debug_assert!((48..=63).contains(&s));
        let low = (l.p1 >> s) | (l.p2 << (64 - s));
        let high = (l.p2 >> s) | (l.p3 << (64 - s));
        if high >> 49 != 0 {
            return None;
        }
        let round_bit = (l.p1 >> (s - 1)) & 1 == 1;
        let sticky = l.p0 != 0 || low_bits(l.p1, s - 1);
        let (sum0, carry) = c0.overflowing_add(low);
        let sum1 = c1 + high + u64::from(carry);
        round_sig(l.sign, top_c, sum0, sum1, round_bit, sticky)
    } else {
        let k = (-gap) as u32;
        let s = l.msb - 176;
        let sig0 = (l.p1 >> s) | (l.p2 << (64 - s));
        let sig1 = (l.p2 >> s) | (l.p3 << (64 - s));
        let round_bit = (l.p1 >> (s - 1)) & 1;
        let aligned0 = (c0 >> k) | (c1 << (64 - k));
        let aligned1 = c1 >> k;
        let c_round = (c0 >> (k - 1)) & 1;
        // Bits of `c` below the product round bit can carry into that bit.
        let (into_round, sticky) = if k == 1 {
            (0, l.p0 != 0 || low_bits(l.p1, s - 1))
        } else {
            let width = k - 1;
            let prod_low = (l.p1 >> (s - k)) & ((1u64 << width) - 1);
            let low_sum = prod_low + (c0 & ((1u64 << width) - 1));
            let sticky = low_sum & ((1u64 << width) - 1) != 0 || l.p0 != 0 || low_bits(l.p1, s - k);
            ((low_sum >> width) as u32, sticky)
        };
        let (mut sum0, carry) = sig0.overflowing_add(aligned0);
        let mut sum1 = sig1 + aligned1 + u64::from(carry);
        let round_sum = round_bit as u32 + c_round as u32 + into_round;
        let round_bit = round_sum & 1 == 1;
        if round_sum >= 2 {
            let (next, carry) = sum0.overflowing_add(1);
            sum0 = next;
            sum1 += u64::from(carry);
        }
        round_sig(l.sign, l.top, sum0, sum1, round_bit, sticky)
    }
}

fn fma_words(l: &Limbs, c: Binary128, top_c: i32) -> Option<Binary128> {
    let plo = u128::from(l.p0) | (u128::from(l.p1) << 64);
    let phi = u128::from(l.p2) | (u128::from(l.p3) << 64);
    let clo = sig113(c);
    let (hi_lo, hi_hi, hi_top, lo_lo, lo_hi, lo_top) = if l.top >= top_c {
        (plo, phi, l.top, clo, 0u128, top_c)
    } else {
        (clo, 0, top_c, plo, phi, l.top)
    };
    let hi_msb = word_msb(hi_lo, hi_hi)?;
    let lo_msb = word_msb(lo_lo, lo_hi)?;
    let delta = (hi_top - hi_msb as i32) - (lo_top - lo_msb as i32);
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
    let (sum_lo, carry) = hi_lo.overflowing_add(lo_lo);
    let sum_hi = hi_hi + lo_hi + u128::from(carry);
    if sum_hi < hi_hi {
        return None;
    }
    let sum_msb = word_msb(sum_lo, sum_hi)?;
    let sum_top = hi_top + sum_msb as i32 - anchor as i32;
    round_words(l.sign, sum_top, sum_lo, sum_hi, sticky)
}

fn round_sig(
    sign: u32,
    mut exp: i32,
    mut sig0: u64,
    mut sig1: u64,
    mut round_bit: bool,
    mut sticky: bool,
) -> Option<Binary128> {
    if sig1 >> 49 != 0 {
        let dropped = sig0 & 1 == 1;
        sig0 = (sig0 >> 1) | (sig1 << 63);
        sig1 >>= 1;
        exp += 1;
        sticky |= round_bit;
        round_bit = dropped;
    }
    sig1 &= (1u64 << 49) - 1;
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
    if !(-16382..=16383).contains(&exp) {
        return None;
    }
    let sig = u128::from(sig0) | (u128::from(sig1) << 64);
    Some(pack_normal(sign, exp, sig))
}

fn sig_parts(c: Binary128) -> (u64, u64) {
    let sig1 = (c.hi & 0x0000_ffff_ffff_ffff) | (1u64 << 48);
    (c.lo, sig1)
}

fn sig113(c: Binary128) -> u128 {
    let (lo, hi) = sig_parts(c);
    u128::from(lo) | (u128::from(hi) << 64)
}

fn low_bits(word: u64, bits: u32) -> bool {
    bits > 0 && word & ((1u64 << bits) - 1) != 0
}

fn word_msb(lo: u128, hi: u128) -> Option<u32> {
    if hi != 0 {
        Some(255 - hi.leading_zeros())
    } else if lo != 0 {
        Some(127 - lo.leading_zeros())
    } else {
        None
    }
}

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

fn round_words(sign: u32, top: i32, lo: u128, hi: u128, extra: bool) -> Option<Binary128> {
    let msb = if hi != 0 {
        255 - hi.leading_zeros()
    } else if lo != 0 {
        127 - lo.leading_zeros()
    } else {
        return Some(if sign == 0 {
            Binary128::ZERO
        } else {
            Binary128::NEG_ZERO
        });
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
    Some(pack_normal(sign, exp, sig))
}

fn bit_at(lo: u128, hi: u128, pos: u32) -> bool {
    if pos >= 128 {
        (hi >> (pos - 128)) & 1 == 1
    } else {
        (lo >> pos) & 1 == 1
    }
}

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
mod tests {
    use super::{fast_fma, mul_limbs, round_limbs};
    use crate::binary128::Binary128;

    #[test]
    fn fast_paths_match_the_scalar_kernel() {
        let carried = fast_fma(
            Binary128::from_bits(3594242946851412786, 3356678066507619122),
            Binary128::from_bits(4186753746270983627, 4611499486127363530),
            Binary128::from_bits(15522117321767322609, 3354798503495795696),
        );
        assert_eq!(
            carried,
            Some(
                Binary128::from_bits(3594242946851412786, 3356678066507619122).fma(
                    Binary128::from_bits(4186753746270983627, 4611499486127363530),
                    Binary128::from_bits(15522117321767322609, 3354798503495795696),
                )
            )
        );
        assert_eq!(
            round_limbs(&mul_limbs(Binary128::ONE, Binary128::ONE).unwrap(), false),
            Some(Binary128::ONE)
        );
        assert_eq!(
            round_limbs(&mul_limbs(Binary128::TWO, Binary128::TWO).unwrap(), false),
            Some(Binary128::from_f64(4.0))
        );
        let mut state = 0x1234_5678_9abc_def0u64;
        let mut next = || {
            state = state.wrapping_mul(0x5851_f42d_4c95_7f2d).wrapping_add(1);
            state
        };
        let mut mul_hits = 0u32;
        let mut fma_hits = 0u32;
        for _ in 0..4000 {
            let a = normal(next());
            let b = normal(next());
            let mut c = normal(next());
            if next() & 1 == 1 {
                c.hi ^= 1u64 << 63;
            }
            let sign = (a.hi ^ b.hi) >> 63;
            c.hi = (c.hi & 0x7fff_ffff_ffff_ffff) | (sign << 63);
            if let Some(limbs) = mul_limbs(a, b) {
                let got = round_limbs(&limbs, false).unwrap();
                assert_eq!(got, a * b, "mul {a:?} {b:?}");
                mul_hits += 1;
            }
            if let Some(got) = fast_fma(a, b, c) {
                assert_eq!(got, a.fma(b, c), "fma {a:?} {b:?} {c:?}");
                fma_hits += 1;
            }
            if let Some(got) = fast_fma(a, b, Binary128::ZERO) {
                assert_eq!(got, a * b);
            }
            let neg = Binary128 {
                lo: a.lo,
                hi: a.hi ^ (1u64 << 63),
            };
            if let Some(limbs) = mul_limbs(neg, b) {
                assert_eq!(round_limbs(&limbs, false).unwrap(), neg * b);
            }
        }
        assert!(mul_hits > 1000, "mul hits {mul_hits}");
        assert!(fma_hits > 1000, "fma hits {fma_hits}");

        for exp_c in [0x3fff_i32, 0x4000, 0x3ffe, 0x3f00, 0x4100, 0x2000, 0x5000] {
            for exp_a in [0x3fff_i32, 0x3ffe, 0x4000, 0x3f80, 0x4010] {
                for exp_b in [0x3fff_i32, 0x3ffe, 0x4000, 0x3f70, 0x4020] {
                    for bits in [0u64, 1, 0x0000_ffff_ffff_ffff, 0x9e37] {
                        let a = at(exp_a, bits.wrapping_mul(3));
                        let b = at(exp_b, bits.wrapping_mul(5).wrapping_add(1));
                        let mut c = at(exp_c, bits.wrapping_mul(9).wrapping_add(7));
                        let sign = (a.hi ^ b.hi) >> 63;
                        c.hi = (c.hi & 0x7fff_ffff_ffff_ffff) | (sign << 63);
                        if let Some(got) = fast_fma(a, b, c) {
                            assert_eq!(got, a.fma(b, c), "{a:?} {b:?} {c:?}");
                        }
                        let mut opp = c;
                        opp.hi ^= 1u64 << 63;
                        assert_eq!(fast_fma(a, b, opp), None);
                    }
                }
            }
        }
    }

    fn normal(bits: u64) -> Binary128 {
        let exp = 0x1000 + (bits % 0x5000);
        at(exp as i32, bits.wrapping_mul(3))
    }

    fn at(exp: i32, frac: u64) -> Binary128 {
        Binary128::from_bits(frac, ((exp as u64) << 48) | (frac & 0x0000_ffff_ffff_fffe))
    }
}
