// MIT License
// Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>

//! Composite Simpson rule for equally spaced samples: its weights and the weighted sum.
//!
//! With `n` intervals of length `h`, an even `n` has the weights `h / 3` times
//! `1, 4, 2, 4, ..., 2, 4, 1` (<https://dlmf.nist.gov/3.5.E7>). With an odd `n` the last three
//! intervals take the closed Newton-Cotes rule with four nodes, `3 h / 8` times `1, 3, 3, 1`
//! (<https://dlmf.nist.gov/3.5.iv>). The node that the two rules share adds up both weights.
//! Either way the rule is exact for polynomials of degree 3.
//!
//! In units of `h / 24` every weight is an integer below 33, so a weight is rounded once, and
//! the sum forms error-free products with integers. The errors stated below hold as long as no
//! weight and no term other than 0 is smaller than `1e-290`.

use alloc::vec::Vec;

use crate::eft::{Sum2, fma_f64, two_prod_fma, two_sum};

/// Why a Simpson rule was refused.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SimpsonError {
    /// Fewer than two intervals.
    Intervals,
    /// An argument or the result is not finite.
    NonFinite,
}

impl core::fmt::Display for SimpsonError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str(match self {
            Self::Intervals => "a Simpson rule needs at least two intervals",
            Self::NonFinite => "an argument or the result of the Simpson rule is not finite",
        })
    }
}

impl core::error::Error for SimpsonError {}

/// The weights of the `intervals + 1` nodes in units of `4 h / 3`, for at least two intervals.
/// They are multiples of 1/32, and none exceeds 1.
fn coefficients(intervals: usize) -> impl Iterator<Item = f64> {
    // The number of intervals with the weights h / 3 (1, 4, 2, 4, ..., 2, 4, 1)
    let composite = if intervals.is_multiple_of(2) {
        intervals
    } else {
        intervals - 3
    };
    (0..=intervals).map(move |i| {
        let third = if i > composite || composite == 0 {
            0.0
        } else if i == 0 || i == composite {
            0.25
        } else if i.is_multiple_of(2) {
            0.5
        } else {
            1.0
        };
        let eighth = if i < composite || composite == intervals {
            0.0
        } else if i == composite || i == intervals {
            0.281_25
        } else {
            0.843_75
        };
        third + eighth
    })
}

/// `p q / divisor` for double-double values `p` and `q`, rounded once.
fn scaled(p: (f64, f64), q: (f64, f64), divisor: f64) -> f64 {
    let (t, t_err) = two_prod_fma(p.0, q.0);
    let t_lo = t_err + (p.0 * q.1 + p.1 * q.0);
    let quotient = t / divisor;
    quotient + (fma_f64(-quotient, divisor, t) + t_lo) / divisor
}

/// Weights of the composite Simpson rule with `intervals >= 2` equal intervals on `[a, b]`, one
/// for each of the `intervals + 1` nodes.
///
/// Every weight is within `0.501 ULP` of its exact value for the given `a` and `b`.
pub fn simpson_weights_certified(
    intervals: usize,
    a: f64,
    b: f64,
) -> Result<Vec<f64>, SimpsonError> {
    if intervals < 2 {
        return Err(SimpsonError::Intervals);
    }
    let mut length = two_sum(b, -a);
    let mut divisor = 0.75 * intervals as f64;
    if !length.0.is_finite() {
        // `b - a` can overflow when no weight does. The halves of such numbers are exact.
        length = two_sum(0.5 * b, -0.5 * a);
        divisor *= 0.5;
    }
    let weights: Vec<f64> = coefficients(intervals)
        .map(|c| scaled((c, 0.0), length, divisor))
        .collect();
    if weights.iter().all(|w| w.is_finite()) {
        Ok(weights)
    } else {
        Err(SimpsonError::NonFinite)
    }
}

/// Composite Simpson sum of at least three equally spaced `samples` with the distance
/// `spacing`: the integral of a function over the interval between the first and the last one.
///
/// The terms are added in twice the working precision and the result is rounded once. Against
/// the exact sum for the given samples and spacing its error is at most `0.501 ULP`, plus
/// `2 (n u)^2` times the sum of the absolute values of the terms, for `n` samples and
/// `u = 2^-53`.
pub fn simpson_sum_certified(samples: &[f64], spacing: f64) -> Result<f64, SimpsonError> {
    if samples.len() < 3 {
        return Err(SimpsonError::Intervals);
    }
    let integral = |scale: f64| {
        let mut sum = Sum2::new();
        for (c, &sample) in coefficients(samples.len() - 1).zip(samples) {
            sum.step_prod(c, scale * sample);
        }
        scaled(sum.normalized(), (spacing, 0.0), 0.75)
    };
    let mut result = integral(1.0);
    if !result.is_finite() {
        // The sum may overflow where the integral does not. What the scale takes from small
        // samples is far below the error of a sum that large.
        const UP: f64 = f64::from_bits((1023 + 70) << 52);
        result = integral(1.0 / UP) * UP;
    }
    if result.is_finite() {
        Ok(result)
    } else {
        Err(SimpsonError::NonFinite)
    }
}

#[cfg(test)]
mod tests {
    use alloc::vec::Vec;

    use super::{SimpsonError, simpson_sum_certified, simpson_weights_certified};
    use crate::cert::exact_dot_f64;

    /// The number of intervals that the rule with the weights `h / 3 (1, 4, ..., 4, 1)` covers.
    fn composite(n: usize) -> usize {
        if n.is_multiple_of(2) { n } else { n - 3 }
    }

    /// On an interval of length `24 n` the weights are integers: 8 times `1, 4, 2, ...` and 9
    /// times `1, 3, 3, 1`.
    #[test]
    fn weights_are_the_integers_of_the_two_rules() {
        let rows: [&[f64]; 6] = [
            &[8.0, 32.0, 8.0],
            &[9.0, 27.0, 27.0, 9.0],
            &[8.0, 32.0, 16.0, 32.0, 8.0],
            &[8.0, 32.0, 17.0, 27.0, 27.0, 9.0],
            &[8.0, 32.0, 16.0, 32.0, 16.0, 32.0, 8.0],
            &[8.0, 32.0, 16.0, 32.0, 17.0, 27.0, 27.0, 9.0],
        ];
        for (n, expected) in (2..).zip(rows) {
            let length = 24.0 * n as f64;
            let weights = simpson_weights_certified(n, -length, 0.0).unwrap();
            assert_eq!(weights, expected);
        }
    }

    /// `24 n w - c (b - a)` for the integer `c` that belongs to the weight `w`, without rounding
    /// before the last operation.
    #[test]
    fn weights_are_rounded_once() {
        for (a, b) in [(0.1, 0.7), (-1.0 / 3.0, 1e-9), (1e16, -3.0), (2.5, 2.6)] {
            for n in [2, 3, 4, 5, 9, 100, 101] {
                let denominator = 24.0 * n as f64;
                let integers = simpson_weights_certified(n, 0.0, denominator).unwrap();
                let weights = simpson_weights_certified(n, a, b).unwrap();
                for (w, c) in weights.into_iter().zip(integers) {
                    let error = exact_dot_f64(&[denominator, -c, c], &[w, b, a]) / denominator;
                    let ulp = w.abs().next_up() - w.abs();
                    assert!(error.abs() <= 0.501 * ulp, "[{a}, {b}], {n}: {error:e}");
                }
            }
        }
    }

    /// Integer samples have an exact weighted sum, and the result is its quotient by 24. The
    /// integral of a cubic comes out, and that of `t^4` with the known errors of the two rules:
    /// `4/15` for two intervals and `9/10` for three.
    #[test]
    fn polynomials_have_their_integrals_up_to_degree_three() {
        for n in 2..=200_usize {
            let samples = |f: fn(f64) -> f64| -> Vec<f64> {
                (0..=n).map(|t| f(t as f64)).collect::<Vec<f64>>()
            };
            let t = n as f64;
            let cubic = samples(|t| ((t - 2.0) * t + 3.0) * t - 5.0);
            let integral = (((3.0 * t - 8.0) * t + 18.0) * t - 60.0) * t / 12.0;
            assert_eq!(simpson_sum_certified(&cubic, 1.0), Ok(integral), "n = {n}");

            let quartic = samples(|t| t * t * t * t);
            let excess = 4.0 * composite(n) as f64 + if n % 2 == 1 { 27.0 } else { 0.0 };
            let expected = (6.0 * t * t * t * t * t + excess) / 30.0;
            assert_eq!(
                simpson_sum_certified(&quartic, 1.0),
                Ok(expected),
                "n = {n}"
            );
        }
    }

    #[test]
    fn terms_that_cancel_leave_the_small_one() {
        let large = (1_u64 << 60) as f64;
        assert_eq!(
            simpson_sum_certified(&[large, 1.0, -large], 1.0),
            Ok(4.0 / 3.0)
        );
    }

    #[test]
    fn a_length_or_a_sum_that_overflows_does_not_matter() {
        // The weights are 1/6, 4/6, 2/6, 4/6 and 1/6 of `b / 2 - a / 2`.
        let weights = simpson_weights_certified(4, f64::MIN, f64::MAX).unwrap();
        let halves = simpson_weights_certified(4, 0.0, f64::MAX).unwrap();
        for (w, half) in weights.into_iter().zip(halves) {
            assert_eq!(w, 2.0 * half);
        }
        let largest = [f64::MAX; 3];
        assert_eq!(simpson_sum_certified(&largest, 0.5), Ok(f64::MAX));
        let samples = [f64::MAX, f64::MAX, -f64::MAX, -f64::MAX, f64::MAX];
        // `(1 + 4 - 2 - 4 + 1) / 3` is zero.
        assert_eq!(simpson_sum_certified(&samples, 3.0), Ok(0.0));
        let tiny = f64::from_bits(1);
        let expected = simpson_sum_certified(&[1.0; 5], tiny * f64::MAX);
        assert_eq!(simpson_sum_certified(&[f64::MAX; 5], tiny), expected);
    }

    #[test]
    fn too_few_intervals_and_numbers_that_are_not_finite_are_refused() {
        for n in [0, 1] {
            assert_eq!(
                simpson_weights_certified(n, 0.0, 1.0),
                Err(SimpsonError::Intervals)
            );
            assert_eq!(
                simpson_sum_certified(&[1.0, 2.0][..=n], 0.5),
                Err(SimpsonError::Intervals)
            );
        }
        for (a, b) in [(f64::NAN, 1.0), (0.0, f64::INFINITY), (f64::MIN, f64::MAX)] {
            assert_eq!(
                simpson_weights_certified(2, a, b),
                Err(SimpsonError::NonFinite)
            );
        }
        for (sample, spacing) in [
            (f64::NAN, 0.5),
            (f64::INFINITY, 0.5),
            (1.0, f64::NEG_INFINITY),
            (f64::MAX, 8.0),
        ] {
            assert_eq!(
                simpson_sum_certified(&[1.0, 2.0, sample], spacing),
                Err(SimpsonError::NonFinite)
            );
        }
    }
}
