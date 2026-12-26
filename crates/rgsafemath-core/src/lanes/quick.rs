// MIT License
// Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>

//! Sums with few operations for [`super::Kernel::quick`].
//!
//! A scalar kernel rounds an unevaluated sum once. A shorter computation gives another sum
//! within a known relative distance of it. If every number within that distance rounds to the
//! same `y`, then the kernel returns `y` too, because rounding is monotone. [`settle`] finds the
//! lanes where that is so. The others stay open, about one in a hundred.

use super::{Lanes, fast_two_sum};

/// `hi + lo` rounded, and a vector with the sign bit set in the lanes where every number within
/// the relative `distance` of the sum rounds to the same. Requires `|hi| >= |lo|`.
///
/// `rest` has no rounding error. Where `y` stays the same with a slightly larger `rest`, the sum
/// is away from the middle between `y` and its neighbour. For numbers with the spacing `d`, it is
/// away by at least `2^54 distance d / 2`. That is `distance * |y|` or more, because
/// `|y| <= 2^53 d`.
#[inline(always)]
pub(crate) fn settle<L: Lanes>((hi, lo): (L, L), distance: f64) -> (L, L) {
    const TWO54: f64 = 18_014_398_509_481_984.0;
    let y = hi + lo;
    let rest = lo - (y - hi);
    let larger = L::splat(1.0 / (1.0 - TWO54 * distance));
    (y, rest.fma(larger, y).same(y))
}

/// The bits that select the multiple of `1/16` closest to `x`, and the difference to it. The
/// lowest seven bits are the index of the multiple plus `first`, for `0 <= x <= 6`.
#[inline(always)]
pub(crate) fn nearest_sixteenth<L: Lanes>(x: L, first: u8) -> (L, L) {
    // 1.5 * 2^48, where the numbers have a distance of 1/16.
    let shift = L::splat(422_212_465_065_984.0 + f64::from(first) / 16.0);
    let bits = x + shift;
    (bits, x - (bits - shift))
}

/// The polynomial with the coefficients `c` at `t`, for a row of [`crate::quick_tables`].
///
/// The first two coefficients are sums of two numbers. The terms from `t^2` on are at most
/// `2^-10` of the value, and three rounding errors of that size are the largest ones.
#[inline(always)]
pub(crate) fn row<L: Lanes>(c: &[L; 13], t: L) -> (L, L) {
    let (p, p_lo) = c[2].two_prod(t);
    let (s, s_lo) = fast_two_sum(c[0], p);
    let t2 = t * t;
    let low = c[8].fma(t, c[7]).fma(t2, c[6].fma(t, c[5]));
    let high = c[12].fma(t, c[11]).fma(t2, c[10].fma(t, c[9]));
    let q = high.fma(t2 * t2, low).fma(t, c[4]);
    (s, t2.fma(q, c[3].fma(t, c[1]) + (s_lo + p_lo)))
}

#[cfg(test)]
pub(crate) mod testing {
    use crate::lanes::{Kernel, is_covered};

    /// Numbers from `low` to `high`, the same ones in every run.
    fn numbers([low, high]: [f64; 2]) -> impl Iterator<Item = f64> {
        let mut state = 0x9e37_79b9_7f4a_7c15_u64;
        (0..20_000).map(move |_| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            low + (high - low) * ((state >> 11) as f64 / (1_u64 << 53) as f64)
        })
    }

    /// Checks that the two sums stay within the relative `distance` of each other.
    #[track_caller]
    pub(crate) fn assert_close(
        range: [f64; 2],
        distance: f64,
        quick: impl Fn(f64) -> (f64, f64),
        kernel: impl Fn(f64) -> (f64, f64),
    ) {
        for x in numbers(range) {
            let ((y, y_lo), (z, z_lo)) = (quick(x), kernel(x));
            let found = ((y - z) + (y_lo - z_lo)).abs() / z.abs();
            assert!(found <= distance, "{x:e}: {found:e}");
        }
    }

    /// Checks that the vector code of `F` leaves at most the share `left` of the numbers open.
    #[track_caller]
    pub(crate) fn assert_few_open<F: Kernel<1>>(range: [f64; 2], left: f64) {
        let open = numbers(range).filter(|&x| !is_covered::<F, 1>(x)).count();
        assert!(open as f64 <= left * 20_000.0, "{range:?}: {open}");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_a_settled_sum_is_final() {
        let ulp = f64::EPSILON;
        let distance = 1.0 / (1_u64 << 60) as f64;
        let settled = |hi: f64, lo: f64| {
            let (y, settled) = settle((hi, lo), distance);
            assert_eq!(y.to_bits(), hi.to_bits());
            settled.is_sign_negative()
        };
        for sign in [1.0, -1.0] {
            // Half the distance to the next number, minus 1/32 and 1/128 of it.
            assert!(settled(sign, sign * ulp * 0.484_375));
            assert!(!settled(sign, sign * ulp * 0.496_093_75));
            // The distance to the number on the side of zero is half as large.
            assert!(settled(sign, -sign * ulp * 0.242_187_5));
            assert!(!settled(sign, -sign * ulp * 0.248_046_875));
        }
        assert!(settle((f64::NAN, 0.0), distance).1.is_sign_positive());
    }

    #[test]
    fn a_row_is_a_polynomial() {
        // (1 + t)^10, whose low parts are zero.
        let c = [
            1.0, 0.0, 10.0, 0.0, 45.0, 120.0, 210.0, 252.0, 210.0, 120.0, 45.0, 10.0, 1.0,
        ];
        let (hi, lo) = row(&c, 0.25);
        assert_eq!(hi, 3.5);
        // 5^10 / 4^10
        assert_eq!(hi + lo, 9_765_625.0 / 1_048_576.0);
    }
}
