// MIT License
// Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>

//! Exact sums of products of up to three numbers, for kernels whose running sum left the range
//! of binary64 although the sum itself may not.
//!
//! A kernel comes here only after it found that its result is not finite. The words hold every
//! bit of every such product, so neither the size nor the order of the terms matters.

use crate::eig_cert::{TRIPLE_BASE, TRIPLE_LIMBS, add_exact_triple};
use crate::exact::round_signed;

/// An exact sum of products.
struct WideSum {
    words: [u64; TRIPLE_LIMBS],
    /// The sum of the products with a factor that is not finite, or zero.
    special: f64,
}

impl WideSum {
    fn add(&mut self, factors: [f64; 3]) {
        if factors.iter().all(|x| x.is_finite()) {
            let [a, b, c] = factors;
            add_exact_triple(&mut self.words, a, b, c);
            return;
        }
        // Only the signs of the finite factors matter, and signs neither overflow nor vanish.
        let [a, b, c] = factors.map(|x| {
            if x == 0.0 || !x.is_finite() {
                x
            } else {
                1f64.copysign(x)
            }
        });
        self.special += a * b * c;
    }
}

/// `2^exponent` times the exact sum of the products `terms`, rounded once. Infinite terms add up
/// as in plain arithmetic, and any NaN is the canonical one.
#[cold]
#[inline(never)]
pub(crate) fn exact_sum_scaled(terms: impl Iterator<Item = [f64; 3]>, exponent: i32) -> f64 {
    let mut sum = WideSum {
        words: [0; TRIPLE_LIMBS],
        special: 0.0,
    };
    for factors in terms {
        sum.add(factors);
    }
    if sum.special.is_nan() {
        return f64::NAN;
    }
    if sum.special != 0.0 {
        return sum.special;
    }
    round_signed(sum.words, TRIPLE_BASE + exponent)
}

/// The exact sum of the products `terms`, rounded once.
#[cold]
#[inline(never)]
pub(crate) fn exact_sum_of(terms: impl Iterator<Item = [f64; 3]>) -> f64 {
    exact_sum_scaled(terms, 0)
}

/// Exact single-rounded weighted inner product `sum_i a[i] * b[i] * weights[i]`.
///
/// Accumulates every triple product exactly into a fixed-width integer lattice
/// regardless of exponent gaps, cancellation, or intermediate overflow/underflow,
/// then rounds once to nearest-even binary64.
///
/// # Panics
/// Panics if `a.len() != b.len()` or `a.len() != weights.len()`.
#[must_use]
pub fn exact_weighted_dot(a: &[f64], b: &[f64], weights: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len(), "exact_weighted_dot: slice lengths differ");
    assert_eq!(
        a.len(),
        weights.len(),
        "exact_weighted_dot: weights length differs"
    );
    exact_sum_of(
        a.iter()
            .zip(b.iter())
            .zip(weights.iter())
            .map(|((&x, &y), &w)| [x, y, w]),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    const MAX: f64 = f64::MAX;

    #[test]
    fn products_far_outside_the_range_cancel() {
        let tiny = f64::from_bits(1);
        let terms = [
            [MAX, MAX, MAX],
            [tiny, tiny, tiny],
            [-MAX, MAX, MAX],
            [tiny, 3.0, 1.0],
        ];
        assert_eq!(exact_sum_of(terms.into_iter()), 3.0 * tiny);
        assert_eq!(exact_sum_of(terms.into_iter().take(1)), f64::INFINITY);
        let half = exact_sum_scaled([[MAX, 1.0, 1.0]; 2].into_iter(), -1);
        assert_eq!(half, MAX);
        assert_eq!(exact_sum_of([].into_iter()).to_bits(), 0);
    }

    #[test]
    fn a_term_that_is_not_finite_decides() {
        const INF: f64 = f64::INFINITY;
        let sum = |terms: &[[f64; 3]]| exact_sum_of(terms.iter().copied());
        let over = [MAX, MAX, 1.0];
        assert_eq!(sum(&[over, [-INF, 1e-300, 1e-300]]), -INF);
        for nan in [[INF, 0.0, 1.0], [f64::NAN, 1.0, 1.0], [-INF, INF, 1.0]] {
            let got = sum(&[over, [INF, 1.0, 2.0], nan]);
            assert_eq!(got.to_bits(), f64::NAN.to_bits());
        }
    }
}
