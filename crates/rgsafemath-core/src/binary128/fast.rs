// MIT License
// Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>

//! Normal addition. The slice kernels use this for finite normals and the
//! scalar correctly rounded add for subnormals and specials.

use super::Binary128;

/// Add two finite normals of the same sign. `None` when either value is
/// special, subnormal, or the signs differ.
pub(super) fn add_same_sign(a: Binary128, b: Binary128) -> Option<Binary128> {
    let ea = exp_field(a);
    let eb = exp_field(b);
    if ea == 0 || eb == 0 || ea >= 0x7fff || eb >= 0x7fff {
        return None;
    }
    let sa = (a.hi >> 63) as u32;
    let sb = (b.hi >> 63) as u32;
    if sa != sb {
        return None;
    }
    let (big, ebig, small, esmall) = if ea >= eb {
        (a, ea, b, eb)
    } else {
        (b, eb, a, ea)
    };
    let diff = ebig - esmall;
    let sig_b = sig113(big);
    let sig_s = sig113(small);
    let (aligned, mut round_bit, mut sticky) = align(sig_s, diff);
    let mut sum = sig_b + aligned;
    let mut exp = ebig;
    if (sum >> 113) & 1 == 1 {
        let lost = (sum & 1) == 1;
        sticky = sticky || round_bit;
        round_bit = lost;
        sum >>= 1;
        exp += 1;
    }
    if round_bit && (sticky || (sum & 1) == 1) {
        sum += 1;
    }
    if (sum >> 113) & 1 == 1 {
        sum >>= 1;
        exp += 1;
    }
    if exp >= 0x7fff {
        return Some(Binary128 {
            lo: 0,
            hi: (u64::from(sa) << 63) | 0x7fff_0000_0000_0000,
        });
    }
    let frac = sum & ((1u128 << 112) - 1);
    Some(Binary128 {
        lo: frac as u64,
        hi: (u64::from(sa) << 63) | (u64::from(exp) << 48) | ((frac >> 64) as u64),
    })
}

/// Add two finite normals of opposite signs.
/// `None` when either value is special, subnormal, or the signs match.
/// An exact cancellation is `+0`.
#[inline]
pub(super) fn add_opposite_sign(a: Binary128, b: Binary128) -> Option<Binary128> {
    let ea = exp_field(a);
    let eb = exp_field(b);
    if ea == 0 || eb == 0 || ea > 0x7ffe || eb > 0x7ffe {
        return None;
    }
    let sa = (a.hi >> 63) as u32;
    let sb = (b.hi >> 63) as u32;
    if sa == sb {
        return None;
    }
    let sig_a = sig113(a);
    let sig_b = sig113(b);
    let a_ge = ea > eb || (ea == eb && sig_a >= sig_b);
    let (ebig, sign, sig_big, esmall, sig_small) = if a_ge {
        (ea, sa, sig_a, eb, sig_b)
    } else {
        (eb, sb, sig_b, ea, sig_a)
    };
    if ebig == esmall && sig_big == sig_small {
        return Some(Binary128::ZERO);
    }
    // Three bits sit below the significand so a one-bit cancellation still
    // has a round bit. A larger cancellation only happens when no bits were
    // discarded, and that path shifts the exact difference.
    let big_ext = sig_big << EXTRA;
    let (small_ext, sticky_flag) = align_ext(sig_small, ebig - esmall);
    let mut z = big_ext.wrapping_sub(small_ext);
    if sticky_flag {
        z = z.wrapping_sub(1);
    }
    if z == 0 {
        return None;
    }
    let msb = 127 - z.leading_zeros();
    if msb > TARGET_BIT {
        return None;
    }
    let sh = TARGET_BIT - msb;
    if sticky_flag && sh > 1 {
        return None;
    }
    let z = z << sh;
    let exp = ebig as i32 - sh as i32;
    let sig = z >> EXTRA;
    let round_bit = ((z >> 2) & 1) == 1;
    let sticky = sticky_flag || (z & 3) != 0;
    Some(finish_opposite(sign, exp, sig, round_bit, sticky))
}

/// Finite normals of either sign. `None` for subnormals and specials.
#[inline]
pub(super) fn add_finite_normals(a: Binary128, b: Binary128) -> Option<Binary128> {
    if let Some(sum) = add_same_sign(a, b) {
        return Some(sum);
    }
    add_opposite_sign(a, b)
}

const EXTRA: u32 = 3;
const TARGET_BIT: u32 = 112 + EXTRA;

fn align_ext(sig: u128, diff: u32) -> (u128, bool) {
    let ext = sig << EXTRA;
    if diff == 0 {
        (ext, false)
    } else if diff >= 128 {
        (0, true)
    } else {
        let shifted = ext >> diff;
        let sticky = (ext & ((1u128 << diff) - 1)) != 0;
        (shifted, sticky)
    }
}

fn finish_opposite(sign: u32, exp: i32, mut sig: u128, round_bit: bool, sticky: bool) -> Binary128 {
    if exp >= 1 {
        if round_bit && (sticky || (sig & 1) == 1) {
            sig += 1;
        }
        let mut exp = exp;
        if (sig >> 113) == 1 {
            sig >>= 1;
            exp += 1;
        }
        if exp >= 0x7fff {
            return Binary128 {
                lo: 0,
                hi: (u64::from(sign) << 63) | 0x7fff_0000_0000_0000,
            };
        }
        return pack_normal(sign, exp as u32, sig);
    }
    let shift = (1 - exp) as u32;
    if shift > 113 {
        return signed_zero(sign);
    }
    if shift == 113 {
        let sticky = (sig & ((1u128 << 112) - 1)) != 0 || round_bit || sticky;
        return if sticky {
            pack_subnormal(sign, 1)
        } else {
            signed_zero(sign)
        };
    }
    let frac = sig >> shift;
    let round2 = ((sig >> (shift - 1)) & 1) == 1;
    let sticky2 = (shift >= 2 && (sig & ((1u128 << (shift - 1)) - 1)) != 0) || round_bit || sticky;
    let mut frac = frac;
    if round2 && (sticky2 || (frac & 1) == 1) {
        frac += 1;
    }
    if (frac >> 112) == 1 {
        return pack_normal(sign, 1, 1u128 << 112);
    }
    if frac == 0 {
        return signed_zero(sign);
    }
    pack_subnormal(sign, frac)
}

fn pack_normal(sign: u32, exp: u32, sig: u128) -> Binary128 {
    let frac = sig & ((1u128 << 112) - 1);
    Binary128 {
        lo: frac as u64,
        hi: (u64::from(sign) << 63) | (u64::from(exp) << 48) | ((frac >> 64) as u64),
    }
}

fn pack_subnormal(sign: u32, frac: u128) -> Binary128 {
    Binary128 {
        lo: frac as u64,
        hi: (u64::from(sign) << 63) | ((frac >> 64) as u64),
    }
}

fn signed_zero(sign: u32) -> Binary128 {
    Binary128 {
        lo: 0,
        hi: u64::from(sign) << 63,
    }
}

fn align(sig: u128, diff: u32) -> (u128, bool, bool) {
    if diff == 0 {
        (sig, false, false)
    } else if diff < 128 {
        let round_bit = ((sig >> (diff - 1)) & 1) == 1;
        let sticky = diff > 1 && (sig & ((1u128 << (diff - 1)) - 1)) != 0;
        (sig >> diff, round_bit, sticky)
    } else {
        (0, false, sig != 0)
    }
}

fn exp_field(x: Binary128) -> u32 {
    ((x.hi >> 48) & 0x7fff) as u32
}

fn sig113(x: Binary128) -> u128 {
    let frac = ((x.hi & 0x0000_ffff_ffff_ffff) as u128) << 64 | (x.lo as u128);
    frac | (1u128 << 112)
}

#[cfg(test)]
mod tests {
    use super::{add_finite_normals, add_opposite_sign, add_same_sign};
    use crate::binary128::Binary128;

    #[test]
    fn matches_scalar_add() {
        let mut state = 0x1234_5678_9abc_def0u64;
        let mut next = || {
            state = state.wrapping_mul(0x5851_f42d_4c95_7f2d).wrapping_add(1);
            state
        };
        for _ in 0..200 {
            let a = normal(next(), next());
            let b = normal(next(), next());
            let got = add_same_sign(a, b).unwrap();
            assert_eq!(got, a + b, "{a:?} {b:?}");
        }
        assert_eq!(
            add_same_sign(Binary128::ONE, Binary128::ONE),
            Some(Binary128::TWO)
        );
        assert!(add_same_sign(Binary128::ONE, -Binary128::ONE).is_none());
    }

    #[test]
    fn opposite_sign_matches_scalar_add() {
        assert_eq!(
            add_opposite_sign(Binary128::ONE, -Binary128::ONE),
            Some(Binary128::ZERO)
        );
        assert_eq!(
            add_opposite_sign(-Binary128::ONE, Binary128::ONE),
            Some(Binary128::ZERO)
        );
        assert!(add_opposite_sign(Binary128::ONE, Binary128::ONE).is_none());
        assert!(add_opposite_sign(Binary128::from_bits(1, 0), Binary128::ONE).is_none());
        assert!(add_opposite_sign(Binary128::INFINITY, -Binary128::ONE).is_none());
        assert!(add_opposite_sign(Binary128::NAN, -Binary128::ONE).is_none());

        let patterns: &[(u64, u64)] = &[
            (0, 0),
            (1, 0),
            (u64::MAX, 0),
            (0, 0x0000_ffff_ffff_ffff),
            (u64::MAX, 0x0000_ffff_ffff_ffff),
            (1 << 63, 1),
            (0x8000_0000_0000_0000, 0),
            (0x0000_0000_0000_0003, 0x0000_0000_0000_00ff),
        ];
        let exps = [
            1u32, 2, 3, 4, 5, 16, 100, 0x3f8d, 0x3f8e, 0x3ffe, 0x3fff, 0x4000, 0x7ffd, 0x7ffe,
        ];
        for &ea in &exps {
            for &eb0 in &exps {
                for extra in [0u32, 1, 2, 112, 113, 114, 120] {
                    let eb = eb0.saturating_add(extra);
                    if eb == 0 || eb > 0x7ffe {
                        continue;
                    }
                    for &(lo_a, hi_a) in patterns {
                        for &(lo_b, hi_b) in patterns.iter().step_by(2) {
                            for (sa, sb) in [(0u32, 1u32), (1, 0)] {
                                let a = with_exp(ea, lo_a, hi_a, sa);
                                let b = with_exp(eb, lo_b, hi_b, sb);
                                let got = add_opposite_sign(a, b).unwrap_or_else(|| {
                                    panic!("rejected {a:?} {b:?}");
                                });
                                assert_eq!(got, a + b, "{a:?} + {b:?}");
                                assert_eq!(add_finite_normals(a, b), Some(a + b));
                            }
                        }
                    }
                }
            }
        }

        let mut state = 0x1234_5678_9abc_def0u64;
        let mut next = || {
            state = state.wrapping_mul(0x5851_f42d_4c95_7f2d).wrapping_add(1);
            state
        };
        for i in 0..20_000 {
            let mut a = normal(next(), next());
            let mut b = normal(next(), next());
            if i % 2 == 0 {
                b = -b;
            } else {
                a = -a;
            }
            if i % 5 == 0 {
                b = with_exp(exp_of(a), b.lo, b.hi, (b.hi >> 63) as u32);
            }
            if i % 7 == 0 {
                let near = exp_of(a).saturating_sub(1).max(1);
                b = with_exp(near, b.lo, b.hi, (b.hi >> 63) as u32);
            }
            let got = add_opposite_sign(a, b).unwrap();
            assert_eq!(got, a + b, "{a:?} + {b:?}");
        }
    }

    fn with_exp(exp: u32, lo: u64, frac_hi: u64, sign: u32) -> Binary128 {
        let hi =
            (u64::from(sign) << 63) | (u64::from(exp) << 48) | (frac_hi & 0x0000_ffff_ffff_ffff);
        Binary128::from_bits(lo, hi)
    }

    fn exp_of(x: Binary128) -> u32 {
        ((x.hi >> 48) & 0x7fff) as u32
    }

    fn normal(lo: u64, hi_src: u64) -> Binary128 {
        let exp = 1 + (hi_src % 0x7ffd);
        let hi = (exp << 48) | (hi_src & 0x0000_ffff_ffff_ffff);
        Binary128::from_bits(lo, hi)
    }
}
