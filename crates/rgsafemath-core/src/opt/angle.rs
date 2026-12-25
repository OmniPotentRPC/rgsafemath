// MIT License
// Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>

//! Optional angle from plain norms inside the Kahan chord.
//!
//! `theta = 2 * atan2(||u - v||, ||u + v||)` with `u = ||y|| x` and
//! `v = ||x|| y`. [`crate::angle_rad`] stays the certified default.

use crate::atan2_certified;
use crate::lanes::packed::{Eight, Job, dispatch};
use crate::siam::{frexp_exp, ldexp_f64, sqrt_f64};

use super::plain::{add_product, is_safe, norm_from, squares, start, total};

/// Optional angle in radians. `angle_rad` stays the certified default.
///
/// Its last bits depend on the vectors of the CPU, as those of [`super::norm2_plain`] do.
/// A length mismatch, or a vector that is empty, zero or not finite, returns `NaN`.
#[must_use]
pub fn angle_rad_plain(x: &[f64], y: &[f64]) -> f64 {
    if x.len() != y.len() {
        return f64::NAN;
    }
    let (Some((p, i)), Some((q, j))) = (length(x), length(y)) else {
        return f64::NAN;
    };
    // Both vectors get the length `p * q`.
    let chords = |shift: i32| {
        dispatch(Chords {
            x,
            y,
            a: factors(q, shift - i),
            b: factors(p, shift - j),
        })
    };
    let mut lengths = [0.0; 2];
    let mut scaled = None;
    for (k, sum) in chords(0).into_iter().enumerate() {
        lengths[k] = if is_safe(sum) {
            sqrt_f64(sum)
        } else {
            // Every number of the chord is below `2^-400`, so its square is safe after this shift.
            const SHIFT: i32 = 600;
            let sums = scaled.get_or_insert_with(|| chords(SHIFT));
            ldexp_f64(sqrt_f64(sums[k]), -SHIFT)
        };
    }
    2.0 * atan2_certified(lengths[0], lengths[1])
}

/// The norm as `p * 2^exponent` with `0.5 <= p < 1`, or nothing if it is zero or not finite. It
/// can be larger than the largest number.
#[inline]
fn length(x: &[f64]) -> Option<(f64, i32)> {
    let (norm, exponent) = norm_from(x, squares(x));
    if !(norm > 0.0 && norm < f64::INFINITY) {
        return None;
    }
    let more = frexp_exp(norm);
    Some((ldexp_f64(norm, -more), exponent + more))
}

/// Two normal numbers with the product `p * 2^exponent`.
#[inline]
fn factors(p: f64, exponent: i32) -> [f64; 2] {
    let first = exponent.clamp(-1022, 1022);
    [ldexp_f64(1.0, first), ldexp_f64(p, exponent - first)]
}

/// The sums of the squares of `u - v` and `u + v`, where `u` is `x` times both numbers of `a`,
/// and `v` is `y` times those of `b`.
#[derive(Clone, Copy)]
struct Chords<'a> {
    x: &'a [f64],
    y: &'a [f64],
    a: [f64; 2],
    b: [f64; 2],
}

impl Job for Chords<'_> {
    type Out = [f64; 2];
    #[inline(always)]
    fn run<E: Eight>(self) -> [f64; 2] {
        let Self { x, y, a, b } = self;
        let (a0, a1, b0, b1) = (
            E::splat(a[0]),
            E::splat(a[1]),
            E::splat(b[0]),
            E::splat(b[1]),
        );
        // The four products, the sum, the difference and the two squares of a vector take as long
        // as an addition, so one vector of sums is enough.
        let (mut differences, mut sums) = (E::splat(0.0), E::splat(0.0));
        let mut i = 0;
        while i < x.len() {
            let u = start::<E>(&x[i..]) * a0 * a1;
            let v = start::<E>(&y[i..]) * b0 * b1;
            let (d, s) = (u - v, u + v);
            differences = add_product(d, d, differences);
            sums = add_product(s, s, sums);
            i += 8;
        }
        [total(differences), total(sums)]
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lanes::packed::testing::{Bits, on_every_isa};
    use alloc::vec::Vec;
    use core::f64::consts::{FRAC_PI_4, PI};

    fn rel(a: f64, b: f64) -> f64 {
        let scale = a.abs().max(b.abs());
        if scale == 0.0 {
            (a - b).abs()
        } else {
            (a - b).abs() / scale
        }
    }

    #[test]
    fn plain_angle_matches_easy_directions() {
        let z = [0.0, 0.0];
        assert!(angle_rad_plain(&z, &[1.0, 0.0]).is_nan());
        assert!(angle_rad_plain(&[1.0], &[1.0, 0.0]).is_nan());
        assert!(angle_rad_plain(&[f64::NAN, 0.0], &[1.0, 0.0]).is_nan());
        let e = [1.0, 0.0];
        let n = [0.0, 1.0];
        assert!(rel(angle_rad_plain(&e, &e), 0.0) < 1e-15);
        assert!(rel(angle_rad_plain(&e, &n), core::f64::consts::FRAC_PI_2) < 1e-12);
        assert!(rel(angle_rad_plain(&e, &[-1.0, 0.0]), core::f64::consts::PI) < 1e-12);
        let wide: Vec<f64> = (0..30).map(|i| ((i % 5) as f64) - 2.0).collect();
        let mut other = wide.clone();
        other.reverse();
        assert!(
            rel(
                angle_rad_plain(&wide, &other),
                crate::angle_rad(&wide, &other)
            ) < 1e-9
        );
    }

    #[test]
    fn plain_angle_keeps_a_tiny_and_an_extreme_chord() {
        let x = [1.0, 0.0];
        let y = [1.0, 1.0e-200];
        let got = angle_rad_plain(&x, &y);
        let exp = crate::angle_rad(&x, &y);
        assert!(got.is_finite() && got > 0.0, "tiny angle flushed: {got:e}");
        assert!(rel(got, exp) < 1e-9, "tiny got={got:e} exp={exp:e}");
        let big = [1.0e300, 0.0];
        let big_y = [0.0, 1.0e300];
        let got = angle_rad_plain(&big, &big_y);
        let exp = crate::angle_rad(&big, &big_y);
        assert!(rel(got, exp) < 1e-9, "extreme got={got:e} exp={exp:e}");
    }

    #[test]
    fn norms_outside_of_binary64_have_an_angle() {
        // The norm of the first vector is above the largest number, or it has a single bit.
        for size in [1.7e308, f64::MAX, 1e-300, 1e-310, f64::from_bits(1)] {
            for other in [1.0, 1e300, 1e-320, f64::from_bits(1), f64::MAX] {
                let got = angle_rad_plain(&[size, size], &[other, 0.0]);
                assert!(rel(got, FRAC_PI_4) < 1e-15, "{size:e}, {other:e}: {got}");
                let got = angle_rad_plain(&[size, -size], &[-other, other]);
                assert!(rel(got, PI) < 1e-15, "{size:e}, {other:e}: {got}");
                assert_eq!(angle_rad_plain(&[size, other], &[size, other]), 0.0);
            }
        }
        assert!(angle_rad_plain(&[], &[]).is_nan());
        assert!(angle_rad_plain(&[1.0, f64::INFINITY], &[1.0, 0.0]).is_nan());
    }

    #[test]
    fn every_length_agrees_with_the_certified_angle() {
        let mut bits = Bits(17);
        for len in 1..=50 {
            for size in [-1040, -700, 0, 700, 1000] {
                let x: Vec<f64> = (0..len).map(|_| bits.number(2)).collect();
                let y: Vec<f64> = (0..len).map(|_| bits.number(2)).collect();
                let want = crate::angle_rad(&x, &y);
                let y: Vec<f64> = y.iter().map(|y| ldexp_f64(*y, size)).collect();
                let got = angle_rad_plain(&x, &y);
                // The smallest numbers have fewer digits.
                let error = if size < -1000 { 1e-8 } else { 1e-14 };
                assert!((got - want).abs() < error, "{len}, 2^{size}: {got}, {want}");
            }
        }
    }

    #[test]
    fn every_number_is_in_both_chords() {
        let mut bits = Bits(19);
        for len in 0..=70 {
            // Sums of small integers have no rounding errors.
            let mut integers = || -> Vec<f64> {
                (0..len)
                    .map(|_| (bits.next() % 201) as f64 - 100.0)
                    .collect()
            };
            let (x, y) = (integers(), integers());
            let mut want = [0.0; 2];
            for (x, y) in x.iter().zip(&y) {
                want[0] += (2.0 * x - 3.0 * y) * (2.0 * x - 3.0 * y);
                want[1] += (2.0 * x + 3.0 * y) * (2.0 * x + 3.0 * y);
            }
            let job = Chords {
                x: &x,
                y: &y,
                a: [4.0, 0.5],
                b: [1.0, 3.0],
            };
            for (isa, got) in on_every_isa(job) {
                assert_eq!(got, want, "{isa}, {len} numbers");
            }
        }
    }
}
