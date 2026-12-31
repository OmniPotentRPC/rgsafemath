// MIT License
// Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>

//! Range reduction, outward rounding and domains of the interval functions.

use rgsafemath_core::Interval;

const TINY: f64 = f64::from_bits(1);

#[test]
fn adjacent_floats_around_exact_values() {
    // Both stored constants lie below the corresponding real value.
    for (bounds, lower) in [
        (Interval::point(2.0).ln(), core::f64::consts::LN_2),
        (Interval::point(1.0).exp(), core::f64::consts::E),
    ] {
        assert!(bounds.lo <= lower && bounds.hi >= lower.next_up());
        assert_eq!(bounds.hi.to_bits() - bounds.lo.to_bits(), 1);
    }
    assert_eq!(Interval::point(1.0).ln(), Interval::point(0.0));
    assert_eq!(Interval::point(-0.0).exp(), Interval::point(1.0));
    assert_eq!(Interval::point(8.0).log2(), Interval::point(3.0));
    assert_eq!(Interval::point(1000.0).log10(), Interval::point(3.0));
    let l2_3 = Interval::point(3.0).log2();
    assert_eq!(l2_3.hi.to_bits() - l2_3.lo.to_bits(), 1);
    let l10_2 = Interval::point(2.0).log10();
    assert_eq!(l10_2.hi.to_bits() - l10_2.lo.to_bits(), 1);
    for x in [1.0f64.next_down(), 1.0f64.next_up()] {
        let y = Interval::point(x).ln();
        assert!(y.lo <= y.hi && y.lo.signum() == (x - 1.0).signum());
        assert_eq!(y.hi.to_bits().abs_diff(y.lo.to_bits()), 1);
    }
}

#[test]
fn exponential_extremes_and_invalid_inputs() {
    assert_eq!(Interval::point(-746.0).exp(), Interval::new(0.0, TINY));
    assert_eq!(
        Interval::point(710.0).exp(),
        Interval::new(f64::MAX, f64::INFINITY)
    );
    let all = Interval::new(f64::NEG_INFINITY, f64::INFINITY);
    assert_eq!(all.exp(), Interval::new(0.0, f64::INFINITY));
    assert_eq!(Interval::new(0.0, f64::INFINITY).ln(), all);
    for bad in [Interval::point(f64::NAN), Interval { lo: 2.0, hi: 1.0 }] {
        for y in [bad.exp(), bad.ln()] {
            assert!(y.lo.is_nan() && y.hi.is_nan());
        }
    }
    let negative = Interval::new(-TINY, 1.0).ln();
    assert!(negative.lo.is_nan() && negative.hi.is_nan());
}

#[test]
fn powers_of_two_and_mantissa_boundaries_round_trip() {
    for e in 0..2047 {
        for mantissa in [0, 1, (1 << 51) - 1, 1 << 51, (1 << 52) - 1] {
            let x = f64::from_bits((e << 52) | mantissa);
            if x == 0.0 {
                continue;
            }
            let y = Interval::point(x).ln();
            assert!(y.is_finite() && y.lo <= y.hi);
            let z = y.exp();
            assert!(z.lo <= x && x <= z.hi, "{x:?} -> {y:?} -> {z:?}");
        }
    }
}
