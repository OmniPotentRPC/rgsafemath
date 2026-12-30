// MIT License
// Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>

//! Exact zero-allocation 3D affine squared-norm predicate over full-range
//! binary64 inputs.
//!
//! Evaluates the exact ordering of
//!
//! \[
//!   \left\| q - p + \sum_{j=0}^{2} s_j H_j \right\|_2^2 \quad \text{vs.} \quad r^2
//! \]
//!
//! for finite binary64 `p`, `q`, lattice columns `H_j`, signed 32-bit integer
//! shift coefficients `s_j`, and finite nonnegative binary64 `r`.
//!
//! Every component has 5 terms, largest `|s_j| <= 2^31`, 53-bit significands,
//! and binary64 scale span up to 2045 bits, so every component fits in a fixed
//! 34-word (2176-bit) two's-complement accumulator in units of `2^-1074`, and
//! the sum of three squares fits in 68 words (4352 bits) with zero heap
//! allocation and exact handling of subnormals, massive exponent gaps, and
//! catastrophic cancellation.

use core::cmp::Ordering;

const L: usize = 34;
const W: usize = 2 * L;

#[inline(always)]
fn parts(x: f64) -> Option<(bool, u64, usize)> {
    let b = x.to_bits();
    let e = ((b >> 52) & 2047) as usize;
    if e == 2047 {
        return None;
    }
    let f = b & ((1u64 << 52) - 1);
    Some((
        b >> 63 != 0,
        if e == 0 { f } else { f | (1u64 << 52) },
        e.saturating_sub(1),
    ))
}

// Add shifted signed magnitude to a two's-complement accumulator modulo 2^(64*L).
// The proven magnitude below 2^2132 prevents signed overflow in 2176 bits.
#[inline(always)]
fn add_word(a: &mut [u64; L], mut at: usize, mut v: u64, negative: bool) {
    while v != 0 && at < L {
        let (q, c) = if negative {
            a[at].overflowing_sub(v)
        } else {
            a[at].overflowing_add(v)
        };
        a[at] = q;
        v = u64::from(c);
        at += 1;
    }
}

#[inline(always)]
fn add_term(a: &mut [u64; L], x: f64, s: i64) -> Option<()> {
    let (neg, m, sh) = parts(x)?;
    let p = u128::from(m) * u128::from(s.unsigned_abs());
    if p == 0 {
        return Some(());
    }
    let negative = neg ^ (s < 0);
    let i = sh / 64;
    let r = sh % 64;
    let lo = p as u64;
    let hi = (p >> 64) as u64;
    if r == 0 {
        add_word(a, i, lo, negative);
        add_word(a, i + 1, hi, negative);
    } else {
        add_word(a, i, lo << r, negative);
        add_word(a, i + 1, (lo >> (64 - r)) | (hi << r), negative);
        add_word(a, i + 2, hi >> (64 - r), negative);
    }
    Some(())
}

#[inline(always)]
fn magnitude(mut a: [u64; L]) -> [u64; L] {
    if (a[L - 1] >> 63) != 0 {
        let mut c = true;
        for x in &mut a {
            let (v, carry) = (!*x).overflowing_add(u64::from(c));
            *x = v;
            c = carry;
        }
    }
    a
}

#[inline(always)]
fn accumulate_square(out: &mut [u64; W], a: &[u64; L]) {
    let Some(lo) = a.iter().position(|&x| x != 0) else {
        return;
    };
    let Some(hi_idx) = a.iter().rposition(|&x| x != 0) else {
        return;
    };
    let hi = hi_idx + 1;
    for i in lo..hi {
        if a[i] == 0 {
            continue;
        }
        let mut carry = 0u128;
        for j in lo..hi {
            let k = i + j;
            let v = u128::from(a[i]) * u128::from(a[j]) + u128::from(out[k]) + carry;
            out[k] = v as u64;
            carry = v >> 64;
        }
        let mut k = i + hi;
        while carry != 0 && k < W {
            let v = u128::from(out[k]) + carry;
            out[k] = v as u64;
            carry = v >> 64;
            k += 1;
        }
        debug_assert_eq!(carry, 0);
    }
}

/// Exact comparison of `||q - p + sum_j s[j] * h[j]||_2^2` against `radius^2`.
///
/// `h[j]` is the `j`-th 3D lattice basis vector (`j in 0..3`), matching
/// column-major `[h[0], h[1], h[2]]` storage.
///
/// Returns `None` if any coordinate, basis entry, or `radius` is non-finite, or
/// if `radius < 0.0` (`-0.0` is accepted as `0.0`).
#[must_use]
pub fn affine_norm_sq_cmp(
    p: [f64; 3],
    q: [f64; 3],
    h: [[f64; 3]; 3],
    s: [i32; 3],
    radius: f64,
) -> Option<Ordering> {
    let rb = core::hint::black_box(radius.to_bits());
    if ((rb >> 52) & 2047) == 2047 || ((rb >> 63) != 0 && (rb << 1) != 0) {
        return None;
    }
    let mut total = [0u64; W];
    for k in 0..3 {
        let mut a = [0u64; L];
        add_term(&mut a, q[k], 1)?;
        add_term(&mut a, p[k], -1)?;
        for j in 0..3 {
            add_term(&mut a, h[j][k], i64::from(s[j]))?;
        }
        accumulate_square(&mut total, &magnitude(a));
    }
    let mut r = [0u64; L];
    add_term(&mut r, radius, 1)?;
    let mut rhs = [0u64; W];
    accumulate_square(&mut rhs, &r);
    Some(total.iter().rev().cmp(rhs.iter().rev()))
}

/// Returns `true` iff the exact affine vector norm strictly exceeds `radius`.
///
/// Returns `false` on invalid/non-finite inputs (conservative: never claims a
/// point is outside when the input is malformed).
#[inline]
#[must_use]
pub fn affine_norm_definitely_outside(
    p: [f64; 3],
    q: [f64; 3],
    h: [[f64; 3]; 3],
    s: [i32; 3],
    radius: f64,
) -> bool {
    matches!(
        affine_norm_sq_cmp(p, q, h, s, radius),
        Some(Ordering::Greater)
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn boundary_and_cancellation_cases() {
        assert_eq!(
            affine_norm_sq_cmp([0.0; 3], [1.0, 0.0, 0.0], [[0.0; 3]; 3], [0; 3], 1.0),
            Some(Ordering::Equal)
        );
        assert_eq!(
            affine_norm_sq_cmp(
                [0.0; 3],
                [1.0_f64.next_down(), 0.0, 0.0],
                [[0.0; 3]; 3],
                [0; 3],
                1.0
            ),
            Some(Ordering::Less)
        );
        assert_eq!(
            affine_norm_sq_cmp(
                [0.0; 3],
                [1.0_f64.next_up(), 0.0, 0.0],
                [[0.0; 3]; 3],
                [0; 3],
                1.0
            ),
            Some(Ordering::Greater)
        );

        // Exact cancellation of i32::MIN * f64::MAX + i32::MIN * (-f64::MAX) leaves subnormal q[0].
        let tiny = f64::from_bits(1);
        let h = [[f64::MAX, 0.0, 0.0], [-f64::MAX, 0.0, 0.0], [0.0, 0.0, 1.0]];
        assert_eq!(
            affine_norm_sq_cmp([0.0; 3], [tiny, 0.0, 0.0], h, [i32::MIN, i32::MIN, 0], tiny),
            Some(Ordering::Equal)
        );
        assert_eq!(
            affine_norm_sq_cmp([0.0; 3], [tiny, 0.0, 0.0], h, [i32::MIN, i32::MIN, 0], 0.0),
            Some(Ordering::Greater)
        );
        assert_eq!(
            affine_norm_sq_cmp([0.0; 3], [tiny, 0.0, 0.0], h, [i32::MAX, i32::MAX, 1], 1.0),
            Some(Ordering::Greater)
        );
        // Negative or non-finite inputs are refused.
        assert_eq!(
            affine_norm_sq_cmp([0.0; 3], [0.0; 3], [[0.0; 3]; 3], [0; 3], -1.0),
            None
        );
        assert_eq!(
            affine_norm_sq_cmp([0.0; 3], [0.0; 3], [[0.0; 3]; 3], [0; 3], -0.0),
            Some(Ordering::Equal)
        );
        assert_eq!(
            affine_norm_sq_cmp([f64::NAN, 0.0, 0.0], [0.0; 3], [[0.0; 3]; 3], [0; 3], 1.0),
            None
        );
    }

    #[test]
    fn pythagorean_and_symmetric_invariance() {
        // 3^2 + 4^2 + 12^2 = 13^2
        let p = [1.0, 2.0, 3.0];
        let q = [4.0, 6.0, 15.0];
        assert_eq!(
            affine_norm_sq_cmp(p, q, [[0.0; 3]; 3], [0; 3], 13.0),
            Some(Ordering::Equal)
        );
        assert_eq!(
            affine_norm_sq_cmp(q, p, [[0.0; 3]; 3], [0; 3], 13.0),
            Some(Ordering::Equal)
        );
        assert!(!affine_norm_definitely_outside(
            p,
            q,
            [[0.0; 3]; 3],
            [0; 3],
            13.0
        ));
        assert!(affine_norm_definitely_outside(
            p,
            q,
            [[0.0; 3]; 3],
            [0; 3],
            13.0_f64.next_down()
        ));
    }
}
