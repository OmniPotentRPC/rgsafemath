// MIT License
// Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>

//! Composite Simpson weights and the weighted sum of equally spaced samples.
//!
//! An even number of intervals uses the composite rule of the NIST Digital
//! Library of Mathematical Functions, §3.5(ii), equation 3.5.7
//! (<https://dlmf.nist.gov/3.5.E7>): with `h = (b - a) / n` and `n` even, the
//! weights are `h/3` times `1, 4, 2, ..., 4, 1`.
//!
//! An odd number of intervals, at least three, uses that rule on the first
//! `n - 3` intervals and the closed Newton–Cotes rule on the last three.
//! §3.5(iv) of the same page defines a closed rule as the integral of the
//! Lagrange polynomial on the nodes. On four equally spaced nodes that integral
//! is `3h/8` times `1, 3, 3, 1`. The node shared by the two pieces keeps both
//! weights. Fewer than two intervals is refused, and so is a value that is not
//! finite.

use alloc::vec::Vec;

use crate::eft::Sum2;

/// Why a Simpson call was refused.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SimpsonError {
    /// Fewer than two intervals.
    Intervals,
    /// An endpoint, a sample, or a spacing is not finite.
    NonFinite,
}

/// Weights of the composite Simpson rule on `intervals` panels of `[a, b]`.
///
/// The vector has `intervals + 1` entries and sums to `b - a` in exact
/// arithmetic. An even `intervals` is equation 3.5.7. An odd `intervals` closes
/// with the four-node Newton–Cotes weights on the last three panels.
pub fn simpson_weights_certified(
    intervals: usize,
    a: f64,
    b: f64,
) -> Result<Vec<f64>, SimpsonError> {
    if intervals < 2 {
        return Err(SimpsonError::Intervals);
    }
    if !a.is_finite() || !b.is_finite() {
        return Err(SimpsonError::NonFinite);
    }
    let h = (b - a) / intervals as f64;
    if !h.is_finite() {
        return Err(SimpsonError::NonFinite);
    }
    let mut weights = alloc::vec![0.0; intervals + 1];
    let (body, close) = if intervals.is_multiple_of(2) {
        (intervals, None)
    } else {
        (intervals - 3, Some(intervals - 3))
    };
    if body > 0 {
        let scale = h / 3.0;
        for (i, weight) in weights.iter_mut().enumerate().take(body + 1) {
            let coefficient = if i == 0 || i == body {
                1.0
            } else if !i.is_multiple_of(2) {
                4.0
            } else {
                2.0
            };
            *weight = coefficient * scale;
        }
    }
    if let Some(start) = close {
        let scale = 3.0 * h / 8.0;
        for (offset, coefficient) in [1.0, 3.0, 3.0, 1.0].into_iter().enumerate() {
            weights[start + offset] += coefficient * scale;
        }
    }
    Ok(weights)
}

/// Composite Simpson sum of equally spaced `samples`.
///
/// `samples.len() - 1` is the number of intervals and `spacing` is the step.
/// The weights are [`simpson_weights_certified`] on an interval of that length,
/// and the products are accumulated by [`Sum2`].
pub fn simpson_sum_certified(samples: &[f64], spacing: f64) -> Result<f64, SimpsonError> {
    if samples.len() < 3 {
        return Err(SimpsonError::Intervals);
    }
    if !spacing.is_finite() || samples.iter().any(|sample| !sample.is_finite()) {
        return Err(SimpsonError::NonFinite);
    }
    let intervals = samples.len() - 1;
    let end = spacing * intervals as f64;
    let weights = simpson_weights_certified(intervals, 0.0, end)?;
    let mut acc = Sum2::new();
    for (weight, sample) in weights.iter().zip(samples) {
        acc.add_prod(*weight, *sample);
    }
    Ok(acc.value())
}

#[cfg(test)]
mod tests {
    use alloc::vec::Vec;

    use super::{SimpsonError, simpson_sum_certified, simpson_weights_certified};

    fn ulp(y: f64) -> f64 {
        y.abs().next_up() - y.abs()
    }

    #[test]
    fn even_intervals_use_the_one_third_weights() {
        let weights = simpson_weights_certified(4, 0.0, 2.0).unwrap();
        let h = 0.5;
        let scale = h / 3.0;
        let expected = [scale, 4.0 * scale, 2.0 * scale, 4.0 * scale, scale];
        assert_eq!(weights, expected);
    }

    #[test]
    fn three_intervals_use_the_three_eighths_weights() {
        let weights = simpson_weights_certified(3, -1.0, 2.0).unwrap();
        let h = 1.0;
        let scale = 3.0 * h / 8.0;
        assert_eq!(weights, [scale, 3.0 * scale, 3.0 * scale, scale]);
    }

    #[test]
    fn an_odd_count_joins_the_two_rules_at_the_shared_node() {
        let weights = simpson_weights_certified(5, 0.0, 5.0).unwrap();
        let h = 1.0;
        let third = h / 3.0;
        let eighth = 3.0 * h / 8.0;
        assert_eq!(weights[0], third);
        assert_eq!(weights[1], 4.0 * third);
        assert_eq!(weights[2], third + eighth);
        assert_eq!(weights[3], 3.0 * eighth);
        assert_eq!(weights[4], 3.0 * eighth);
        assert_eq!(weights[5], eighth);
    }

    #[test]
    fn cubics_come_back_for_both_parities() {
        let cubic = |t: f64| 0.5 * t * t * t - 0.25 * t * t + 2.0 * t - 1.0;
        let primitive = |t: f64| 0.125 * t * t * t * t - t * t * t / 12.0 + t * t - t;
        let exact = primitive(1.0) - primitive(0.0);
        // Largest error printed by
        // `cargo +1.89.0 test -p rgsafemath-core --lib cubics_come_back_for_both_parities -- --nocapture`
        // before this bound: 22 ULP at 3 intervals. The counts 2, 4, 5 and 8 printed
        // 11, 11, 10 and 11. The gap is the rounding of `h/3` and `3h/8`.
        let bound = 22.0;
        for intervals in [2_usize, 3, 4, 5, 8] {
            let h = 1.0 / intervals as f64;
            let samples: Vec<f64> = (0..=intervals).map(|i| cubic(h * i as f64)).collect();
            let got = simpson_sum_certified(&samples, h).unwrap();
            let err = ((got - exact) / ulp(exact)).abs();
            assert!(err <= bound, "{intervals}: {err} ULP");
        }
    }

    #[test]
    fn fewer_than_two_intervals_and_non_finite_values_are_refused() {
        assert_eq!(
            simpson_weights_certified(1, 0.0, 1.0),
            Err(SimpsonError::Intervals)
        );
        assert_eq!(
            simpson_weights_certified(0, 0.0, 1.0),
            Err(SimpsonError::Intervals)
        );
        assert_eq!(
            simpson_weights_certified(2, f64::NAN, 1.0),
            Err(SimpsonError::NonFinite)
        );
        assert_eq!(
            simpson_weights_certified(2, 0.0, f64::INFINITY),
            Err(SimpsonError::NonFinite)
        );
        assert_eq!(
            simpson_sum_certified(&[1.0, 2.0], 0.1),
            Err(SimpsonError::Intervals)
        );
        assert_eq!(
            simpson_sum_certified(&[1.0, 2.0, f64::NAN], 0.1),
            Err(SimpsonError::NonFinite)
        );
        assert_eq!(
            simpson_sum_certified(&[1.0, 2.0, 3.0], f64::NEG_INFINITY),
            Err(SimpsonError::NonFinite)
        );
    }
}
