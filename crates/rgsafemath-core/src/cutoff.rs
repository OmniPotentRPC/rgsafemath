// MIT License
// Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>

//! Exact binary64 division-threshold inversion.
//!
//! Given finite nonnegative `bound` and finite positive `divisor`, computes the
//! least binary64 `cut` such that every nonnegative finite `x >= cut` satisfies
//! `fl_RN(x / divisor) >= bound`, and every `x < cut` satisfies
//! `fl_RN(x / divisor) < bound`, under IEEE-754 binary64 round-to-nearest-even.
//!
//! This turns a per-candidate division test `score / divisor >= bound` into an
//! exact prefix cutoff `score >= cut` with zero floating-point drift at
//! tie-to-even midpoints, subnormals, or overflow boundaries.

#[inline(always)]
fn unpack_nonneg(u: u64) -> (u64, i32) {
    let field = (u >> 52) as i32;
    let frac = u & 0x000f_ffff_ffff_ffff;
    if field == 0 {
        (frac, -1074)
    } else {
        (frac | (1u64 << 52), field - 1023 - 52)
    }
}

#[inline(always)]
fn ceil_unit(m: u128, shift: i32, strict: bool) -> u128 {
    if shift <= 0 {
        return (m << (-shift as u32)) + u128::from(strict);
    }
    if shift >= 128 {
        return 1;
    }
    let q = m >> shift;
    q + u128::from((m - (q << shift)) != 0 || strict)
}

/// Least binary64 `cut` such that `fl_RN(x / divisor) >= bound` iff `x >= cut`
/// for nonnegative finite `x`.
///
/// Returns `f64::NAN` if `bound` is negative or non-finite, or if `divisor` is
/// non-positive or non-finite. Returns `0.0` when `bound == 0.0`, and
/// `f64::INFINITY` when no finite binary64 `x` can satisfy the threshold.
///
/// # Examples
/// ```
/// use rgsafemath_core::division_cutoff_ge;
///
/// let cut = division_cutoff_ge(0.25, 3.0);
/// assert!(cut / 3.0 >= 0.25);
/// assert!(cut.next_down() / 3.0 < 0.25);
/// ```
#[inline]
#[must_use]
pub fn division_cutoff_ge(bound: f64, divisor: f64) -> f64 {
    if !(bound.is_finite() && bound >= 0.0 && divisor.is_finite() && divisor > 0.0) {
        return f64::NAN;
    }
    if bound == 0.0 {
        return 0.0;
    }
    let u = bound.to_bits();
    let (mb, eb) = unpack_nonneg(u);
    let (mp, ep) = unpack_nonneg(u - 1);
    let (md, ed) = unpack_nonneg(divisor.to_bits());
    let e = eb.min(ep);
    // Midpoint between prev(bound) and bound is ((mb << (eb - e)) + (mp << (ep - e))) * 2^(e - 1).
    let m = (((mb as u128) << (eb - e)) + ((mp as u128) << (ep - e))) * (md as u128);
    let exponent = e - 1 + ed;
    let mut q = exponent + 127 - m.leading_zeros() as i32;
    // Under round-to-nearest-even, an exact midpoint rounds up to `bound` iff
    // `bound` has an even LSB (`u & 1 == 0`); odd `bound` requires strict `>`.
    let strict = (u & 1) != 0;
    if q > 1023 {
        return f64::INFINITY;
    }
    if q < -1022 {
        return f64::from_bits(ceil_unit(m, -1074 - exponent, strict) as u64);
    }
    let mut c = ceil_unit(m, q - 52 - exponent, strict);
    if c == (1u128 << 53) {
        q += 1;
        c >>= 1;
    }
    if q > 1023 {
        return f64::INFINITY;
    }
    f64::from_bits((((q + 1023) as u64) << 52) | ((c as u64) & 0x000f_ffff_ffff_ffff))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn edge_and_invalid_inputs() {
        assert!(division_cutoff_ge(-1.0, 1.0).is_nan());
        assert!(division_cutoff_ge(1.0, 0.0).is_nan());
        assert!(division_cutoff_ge(1.0, -2.0).is_nan());
        assert!(division_cutoff_ge(f64::NAN, 1.0).is_nan());
        assert!(division_cutoff_ge(f64::INFINITY, 1.0).is_nan());
        assert!(division_cutoff_ge(1.0, f64::INFINITY).is_nan());
        assert_eq!(division_cutoff_ge(0.0, 1.0), 0.0);
        assert_eq!(division_cutoff_ge(0.0, f64::from_bits(1)), 0.0);
        assert_eq!(division_cutoff_ge(f64::MAX, 2.0), f64::INFINITY);
    }

    #[test]
    fn exact_threshold_property_across_scales_and_ties() {
        let mut s = 0x517c_c1b7_2722_0a95_u64;
        let mut next = || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            s
        };
        let specials = [
            f64::from_bits(1),
            f64::from_bits(2),
            f64::from_bits(3),
            f64::MIN_POSITIVE.next_down(),
            f64::MIN_POSITIVE,
            f64::MIN_POSITIVE.next_up(),
            1.0_f64.next_down(),
            1.0,
            1.0_f64.next_up(),
            3.0,
            1e150,
            f64::MAX,
        ];
        for &b in &specials {
            for &d in &specials {
                check_pair(b, d);
            }
        }
        for _ in 0..20_000 {
            let b = random_pos(&mut next);
            let d = random_pos(&mut next);
            check_pair(b, d);
        }
    }

    fn random_pos(next: &mut impl FnMut() -> u64) -> f64 {
        loop {
            let bits = next() & 0x7fff_ffff_ffff_ffff;
            let x = f64::from_bits(bits);
            if x.is_finite() && x > 0.0 {
                return x;
            }
        }
    }

    fn check_pair(b: f64, d: f64) {
        let cut = division_cutoff_ge(b, d);
        if cut.is_infinite() {
            assert!(
                f64::MAX / d < b,
                "expected unreachable bound for b={b:e}, d={d:e}"
            );
        } else {
            assert!(
                cut / d >= b,
                "cut too low: cut={cut:e}, b={b:e}, d={d:e}, q={:e}",
                cut / d
            );
            if cut > 0.0 {
                let prev = cut.next_down();
                assert!(
                    prev / d < b,
                    "cut not minimal: prev={prev:e}, cut={cut:e}, b={b:e}, d={d:e}, q={:e}",
                    prev / d
                );
            }
        }
    }
}
