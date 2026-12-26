// MIT License
// Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>

//! 256-bit division and integer square root used by binary128 division and
//! square root.
//!
//! Division normalizes the divisor and takes two 64-bit quotient digits.
//! A normalized binary128 significand uses those digits directly.
//! The square root seeds the top 128 bits, takes one Newton step, and repairs
//! a seed that landed a few ulps away. A cold bit walk remains for a seed
//! that does not finish. Both return the same bits as that bit walk.

use super::u256::{U256, widening_mul};

/// Quotient and remainder of a 256-bit dividend by a nonzero 128-bit divisor.
///
/// The quotient is assumed to fit in `u128`. Callers keep that true by the
/// shift they apply before dividing.
#[inline]
pub(super) fn div_u256_u128(num: U256, den: u128) -> (u128, u128) {
    debug_assert!(den != 0, "division by zero");
    if num.hi == 0 {
        return (num.lo / den, num.lo % den);
    }
    debug_assert!(num.hi < den, "quotient does not fit in u128");
    let shift = den.leading_zeros();
    let v = den << shift;
    let un = num.shl(shift);
    debug_assert!(un.hi < v);
    let v1 = (v >> 64) as u64;
    let v0 = v as u64;
    let (q1, r1) = div3by2(
        (un.hi >> 64) as u64,
        un.hi as u64,
        (un.lo >> 64) as u64,
        v1,
        v0,
    );
    let (q0, r0) = div3by2((r1 >> 64) as u64, r1 as u64, un.lo as u64, v1, v0);
    let quot = ((q1 as u128) << 64) | u128::from(q0);
    let rem = r0 >> shift;
    debug_assert!(rem < den);
    (quot, rem)
}

/// Quotient and remainder of `(xa << 120) / xb`.
///
/// Both significands sit in `[2^112, 2^113)`, so the quotient sits in
/// `[2^119, 2^121)`. Each digit divides by the top 64 bits of `xb << 15`
/// and multiplies by the low 64 bits. That estimate is high by at most two.
#[inline(always)]
pub(super) fn quot_113(xa: u128, xb: u128) -> (u128, u128) {
    debug_assert_eq!(xa.leading_zeros(), 15);
    debug_assert_eq!(xb.leading_zeros(), 15);
    let v1 = (xb >> 49) as u64;
    let v0 = (xb << 15) as u64;
    let v = xb << 15;
    let un = xa << 7;
    let (q1, r1) = quot_digit((un >> 64) as u64, un as u64, v1, v0, v);
    let (q0, r0) = quot_digit((r1 >> 64) as u64, r1 as u64, v1, v0, v);
    let quot = ((q1 as u128) << 64) | u128::from(q0);
    let rem = r0 >> 15;
    debug_assert!(rem < xb);
    (quot, rem)
}

/// One 64-bit digit of a normalized 3-by-2 division whose low dividend limb is 0.
#[inline(always)]
fn quot_digit(u2: u64, u1: u64, v1: u64, v0: u64, v: u128) -> (u64, u128) {
    debug_assert!(u2 < v1);
    let (mut q, r) = div_u128_by_u64(u2, u1, v1);
    // `(u2:u1:0) - q * v = (r << 64) - q * v0`.
    let prod = u128::from(q) * u128::from(v0);
    let base = u128::from(r) << 64;
    if prod <= base {
        let mut rem = base - prod;
        while rem >= v {
            rem -= v;
            q = q.wrapping_add(1);
        }
        (q, rem)
    } else {
        let mut deficit = prod - base;
        let mut steps = 0u64;
        while deficit >= v {
            deficit -= v;
            steps += 1;
        }
        if deficit == 0 {
            (q.wrapping_sub(steps), 0)
        } else {
            (q.wrapping_sub(steps + 1), v - deficit)
        }
    }
}

/// `floor((n_hi:n_lo) / d)` and the remainder. `n_hi < d`, so the quotient fits.
#[inline(always)]
fn div_u128_by_u64(n_hi: u64, n_lo: u64, d: u64) -> (u64, u64) {
    debug_assert!(d != 0 && n_hi < d);
    #[cfg(target_arch = "x86_64")]
    {
        let q: u64;
        let r: u64;
        unsafe {
            core::arch::asm!(
                "div rcx",
                in("rcx") d,
                inlateout("rax") n_lo => q,
                inlateout("rdx") n_hi => r,
                options(pure, nomem, nostack),
            );
        }
        (q, r)
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let n = (u128::from(n_hi) << 64) | u128::from(n_lo);
        let den = u128::from(d);
        ((n / den) as u64, (n % den) as u64)
    }
}

/// Integer square root and the leftover `n - root^2`.
#[inline]
pub(super) fn isqrt_u256(n: U256) -> (u128, U256) {
    if n.is_zero() {
        return (0, U256::zero());
    }
    // `(2^128 - 1)^2 = 2^256 - 2^129 + 1`, so every larger value has that root.
    if n.hi == u128::MAX || (n.hi == u128::MAX - 1 && n.lo >= 1) {
        let root = u128::MAX;
        let square = U256 {
            hi: u128::MAX - 1,
            lo: 1,
        };
        return (root, n.wrapping_sub(square));
    }
    if let Some(done) = isqrt_fast(n) {
        return done;
    }
    isqrt_bits(n)
}

#[inline]
fn isqrt_fast(n: U256) -> Option<(u128, U256)> {
    let mut x = isqrt_seed(n)?.max(1);
    if n.hi < x {
        let (q, _) = div_u256_u128(n, x);
        x = avg_u128(x, q).max(1);
    }
    for _ in 0..4 {
        let sq = widening_mul(x, x);
        match sq.cmp_u(n) {
            core::cmp::Ordering::Greater => {
                if x == 1 {
                    return None;
                }
                let over = sq.wrapping_sub(n);
                let step = quot_step(over, U256::from_u128(x).shl(1)).max(1);
                x = x.saturating_sub(step).max(1);
            }
            core::cmp::Ordering::Equal => return Some((x, U256::zero())),
            core::cmp::Ordering::Less => {
                let rem = n.wrapping_sub(sq);
                let limit = double_plus_one(x);
                if rem.cmp_u(limit) == core::cmp::Ordering::Less {
                    return Some((x, rem));
                }
                let step = quot_step(rem, limit).max(1);
                let next = x.saturating_add(step);
                if next == x {
                    return None;
                }
                x = next;
            }
        }
    }
    None
}

fn quot_step(num: U256, den: U256) -> u128 {
    if den.is_zero() || num.cmp_u(den) == core::cmp::Ordering::Less {
        return u128::from(!num.is_zero());
    }
    if den.hi != 0 || num.hi >= den.lo {
        return 1;
    }
    div_u256_u128(num, den.lo).0
}

fn double_plus_one(x: u128) -> U256 {
    let two = U256::from_u128(x).shl(1);
    let (lo, carry) = two.lo.overflowing_add(1);
    U256 {
        lo,
        hi: two.hi.wrapping_add(u128::from(carry)),
    }
}

fn avg_u128(x: u128, q: u128) -> u128 {
    let (sum, overflow) = x.overflowing_add(q);
    if overflow {
        (sum >> 1) | (1u128 << 127)
    } else {
        sum >> 1
    }
}

fn isqrt_seed(n: U256) -> Option<u128> {
    if n.hi == 0 {
        return Some(isqrt_u128(n.lo));
    }
    let bits = 256 - n.leading_zeros();
    let sh = bits - 128;
    let top = if sh >= 128 {
        n.hi >> (sh - 128)
    } else if sh == 0 {
        n.lo
    } else {
        (n.hi << (128 - sh)) | (n.lo >> sh)
    };
    let s = isqrt_u128(top);
    if s > u128::from(u64::MAX) {
        return None;
    }
    scale_seed(s as u64, sh)
}

fn scale_seed(s: u64, sh: u32) -> Option<u128> {
    if sh.is_multiple_of(2) {
        fit_shl(u128::from(s), sh / 2)
    } else {
        fit_shl(mul_sqrt2(s), (sh - 1) / 2)
    }
}

fn fit_shl(x: u128, n: u32) -> Option<u128> {
    if n >= 128 || (n > 0 && x >> (128 - n) != 0) {
        None
    } else {
        Some(x << n)
    }
}

/// `floor(s * sqrt(2))`, low by at most one.
fn mul_sqrt2(s: u64) -> u128 {
    const C: u128 = 0xb504_f333_f9de_6484_597d_89b3_754a_be9f;
    let prod = widening_mul(u128::from(s), C);
    (prod.lo >> 127) | (prod.hi << 1)
}

fn isqrt_u128(n: u128) -> u128 {
    if n <= u128::from(u64::MAX) {
        return u128::from(isqrt_u64(n as u64));
    }
    let mut x = u128::from(isqrt_u64((n >> 64) as u64)) << 32;
    if x == 0 {
        x = 1;
    }
    for _ in 0..2 {
        let q = n / x;
        let next = avg_u128(x, q).max(1);
        if next == x {
            break;
        }
        x = next;
    }
    if x > u128::from(u64::MAX) {
        x = u128::from(u64::MAX);
    }
    for _ in 0..4 {
        let sq = x * x;
        if sq > n {
            x -= 1;
            continue;
        }
        if x == u128::from(u64::MAX) {
            return x;
        }
        let next = x + 1;
        if next * next > n {
            return x;
        }
        x = next;
    }
    x
}

fn isqrt_u64(mut n: u64) -> u64 {
    if n == 0 {
        return 0;
    }
    let mut res = 0u64;
    let mut bit = 1u64 << 62;
    while bit > n {
        bit >>= 2;
    }
    while bit != 0 {
        let trial = res + bit;
        if n >= trial {
            n -= trial;
            res = (res >> 1) + bit;
        } else {
            res >>= 1;
        }
        bit >>= 2;
    }
    res
}

#[inline(always)]
fn div3by2(u2: u64, u1: u64, u0: u64, v1: u64, v0: u64) -> (u64, u128) {
    let v = ((v1 as u128) << 64) | u128::from(v0);
    let (mut q, mut rhat) = if u2 >= v1 {
        (u64::MAX, u128::from(u1).wrapping_add(u128::from(v1)))
    } else {
        let (q, r) = div_u128_by_u64(u2, u1, v1);
        (q, u128::from(r))
    };
    let mut guard = 0;
    while guard < 3 {
        if rhat > u128::from(u64::MAX) {
            break;
        }
        if u128::from(q) * u128::from(v0) <= ((rhat << 64) | u128::from(u0)) {
            break;
        }
        q -= 1;
        rhat += u128::from(v1);
        guard += 1;
    }
    let (plo, phi) = mul_u64_u128(q, v);
    let ulo = ((u1 as u128) << 64) | u128::from(u0);
    let (mut rlo, borrow) = ulo.overflowing_sub(plo);
    let mut rhi = u128::from(u2)
        .wrapping_sub(u128::from(phi))
        .wrapping_sub(u128::from(borrow));
    while rhi >> 64 != 0 {
        q -= 1;
        let (nlo, carry) = rlo.overflowing_add(v);
        rlo = nlo;
        rhi = rhi.wrapping_add(u128::from(carry));
    }
    while rlo >= v {
        rlo -= v;
        q = q.wrapping_add(1);
    }
    (q, rlo)
}

fn mul_u64_u128(q: u64, v: u128) -> (u128, u64) {
    let p0 = u128::from(q) * u128::from(v as u64);
    let p1 = u128::from(q) * (v >> 64);
    let (lo, carry) = p0.overflowing_add(p1 << 64);
    let hi = ((p1 >> 64) as u64).wrapping_add(u64::from(carry));
    (lo, hi)
}

#[cold]
fn isqrt_bits(mut n: U256) -> (u128, U256) {
    let mut res = U256::zero();
    let mut bit = U256 {
        lo: 0,
        hi: 1u128 << 126,
    };
    while bit.cmp_u(n) == core::cmp::Ordering::Greater {
        bit = bit.shr(2);
        if bit.is_zero() {
            break;
        }
    }
    while !bit.is_zero() {
        let (trial, overflow) = res.overflowing_add(bit);
        if !overflow && n.cmp_u(trial) != core::cmp::Ordering::Less {
            n = n.wrapping_sub(trial);
            res = res.shr(1).overflowing_add(bit).0;
        } else {
            res = res.shr(1);
        }
        bit = bit.shr(2);
    }
    debug_assert_eq!(res.hi, 0);
    (res.lo, n)
}

#[cfg(test)]
mod tests {
    use super::{U256, div_u256_u128, isqrt_u256, quot_113, widening_mul};

    #[test]
    fn division_matches_the_product() {
        let mut state = 0x1234_5678_9abc_def0u128;
        for case in 0..4_000 {
            let (num, den) = match case % 4 {
                0 => {
                    let den = next(&mut state) | (1u128 << 127);
                    let mut hi = next(&mut state);
                    if hi >= den {
                        hi >>= 1;
                    }
                    (
                        U256 {
                            lo: next(&mut state),
                            hi,
                        },
                        den,
                    )
                }
                1 => {
                    // The shape used by binary128 division: a 113-bit
                    // significand shifted left by 120.
                    let xa = (next(&mut state) >> 15) | (1u128 << 112);
                    let xb = (next(&mut state) >> 15) | (1u128 << 112);
                    (U256::from_u128(xa).shl(120), xb)
                }
                2 => {
                    let den = (next(&mut state) | 1) >> (case % 60);
                    let den = den.max(1);
                    let lo = next(&mut state);
                    let hi = if den > 1 { next(&mut state) % den } else { 0 };
                    (U256 { lo, hi }, den)
                }
                _ => {
                    let den = next(&mut state) | 1;
                    (U256::from_u128(next(&mut state)), den)
                }
            };
            let (quot, rem) = div_u256_u128(num, den);
            let prod = widening_mul(quot, den);
            let (lo, carry) = prod.lo.overflowing_add(rem);
            let hi = prod.hi + u128::from(carry);
            assert_eq!(lo, num.lo, "case {case}");
            assert_eq!(hi, num.hi, "case {case}");
            assert!(rem < den, "case {case}");
        }
    }

    #[test]
    fn square_root_is_the_floor() {
        let mut state = 0x0fed_cba9_8765_4321u128;
        for case in 0..1_500 {
            let n = match case % 5 {
                0 => U256::zero(),
                1 => U256::from_u128(next(&mut state)),
                2 => {
                    let sig = (next(&mut state) >> 14) | (1u128 << 112);
                    let n = U256::from_u128(sig).shl(142);
                    assert!(
                        super::isqrt_fast(n).is_some(),
                        "sqrt-shaped radicand stayed on the fast path"
                    );
                    n
                }
                3 => {
                    let root = next(&mut state) >> 1;
                    widening_mul(root, root)
                }
                _ => U256 {
                    lo: next(&mut state),
                    hi: next(&mut state) | (1u128 << 100),
                },
            };
            check_root(n, case);
        }
        check_root(
            U256 {
                hi: u128::MAX - 1,
                lo: 1,
            },
            1_500,
        );
        check_root(
            U256 {
                hi: u128::MAX,
                lo: 0,
            },
            1_501,
        );
    }

    fn check_root(n: U256, case: u32) {
        let (root, rem) = isqrt_u256(n);
        let square = widening_mul(root, root);
        assert!(
            square.cmp_u(n) != core::cmp::Ordering::Greater,
            "case {case}"
        );
        assert_eq!(n.wrapping_sub(square), rem, "case {case}");
        if root < u128::MAX {
            let next_sq = widening_mul(root + 1, root + 1);
            assert!(
                next_sq.cmp_u(n) == core::cmp::Ordering::Greater,
                "case {case} root {root:#x}"
            );
        }
    }

    #[test]
    fn normalized_quotient_matches_the_wide_division() {
        let mut state = 0x0f1e_2d3c_4b5a_6978u128;
        let edges = [
            (1u128 << 112, 1u128 << 112),
            (1u128 << 112, (1u128 << 113) - 1),
            ((1u128 << 113) - 1, 1u128 << 112),
            ((1u128 << 113) - 1, (1u128 << 113) - 1),
            ((1u128 << 112) + 1, (1u128 << 112) + 1),
        ];
        for (xa, xb) in edges {
            check_quot(xa, xb);
        }
        for _ in 0..8_000 {
            let xa = (next(&mut state) >> 15) | (1u128 << 112);
            let xb = (next(&mut state) >> 15) | (1u128 << 112);
            check_quot(xa, xb);
        }
    }

    fn check_quot(xa: u128, xb: u128) {
        let (quot, rem) = quot_113(xa, xb);
        let (wide_q, wide_r) = div_u256_u128(U256::from_u128(xa).shl(120), xb);
        assert_eq!(quot, wide_q, "{xa:#x} / {xb:#x}");
        assert_eq!(rem, wide_r, "{xa:#x} / {xb:#x}");
        let prod = widening_mul(quot, xb);
        let (lo, carry) = prod.lo.overflowing_add(rem);
        let hi = prod.hi.wrapping_add(u128::from(carry));
        let num = U256::from_u128(xa).shl(120);
        assert_eq!(U256 { lo, hi }, num, "{xa:#x} / {xb:#x}");
        assert!(rem < xb);
    }

    fn next(state: &mut u128) -> u128 {
        *state ^= *state << 7;
        *state ^= *state >> 9;
        *state ^= *state << 8;
        *state = state.wrapping_mul(0x9E37_79B9_7F4A_7C15);
        *state
    }
}
