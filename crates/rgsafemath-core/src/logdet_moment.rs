// MIT License
// Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>

//! Deterministic outward-rounded third-order log-determinant residual moment
//! enclosure.
//!
//! For a symmetric perturbation `W` with spectral radius `||W||_2 <= rho < 1`,
//! first moment `t = tr(W) in [trace_lo, trace_hi]`, and second moment
//! `s = tr(W^2) in [sq_lo, sq_hi]`, intersects two rigorous enclosures of
//! `log det(I + W)`:
//!
//! 1. Integral form `log(1 + x) = x - x^2 \int_0^1 \frac{u}{1 + u x} du`:
//!    \[
//!    \log\det(I + W) \in \left[t - \frac{s}{2(1 - \rho)},\; t - \frac{s}{2(1 + \rho)}\right].
//!    \]
//! 2. Third-order Taylor remainder (`sum |lambda|^3 <= rho * sum lambda^2`):
//!    \[
//!    \left|\log\det(I + W) - \left(t - \frac{s}{2}\right)\right|
//!    \le \frac{\rho \, s}{3(1 - \rho)}.
//!    \]
//!
//! Every arithmetic operation is rounded outwardly via [`crate::outward`],
//! producing an \(O(\rho s)\) certified interval width without forming a full
//! inverse or relying on randomized trace estimators.

use crate::Interval;
use crate::outward::{add_down, add_up, div_down, div_up, mul_down, mul_up, sub_down, sub_up};

/// Outward-rounded third-order enclosure of `log det(I + W)` from enclosed
/// relative residual moments `tr(W) in [trace_lo, trace_hi]`,
/// `tr(W^2) in [sq_lo, sq_hi]`, and spectral-radius upper bound `rho < 1`.
///
/// Returns `None` if any input is non-finite, `trace_lo > trace_hi`,
/// `sq_lo < 0.0`, `sq_lo > sq_hi`, or `rho` is outside `[0.0, 1.0)`.
#[inline]
#[must_use]
pub fn logdet_moment_bounds(
    trace_lo: f64,
    trace_hi: f64,
    sq_lo: f64,
    sq_hi: f64,
    rho: f64,
) -> Option<Interval> {
    if ![trace_lo, trace_hi, sq_lo, sq_hi, rho]
        .iter()
        .all(|x| x.is_finite())
        || trace_lo > trace_hi
        || sq_lo < 0.0
        || sq_lo > sq_hi
        || !(0.0..1.0).contains(&rho)
    {
        return None;
    }
    let denom_lo = mul_down(2.0, sub_down(1.0, rho));
    let denom_hi = mul_up(2.0, add_up(1.0, rho));
    let mut lo = sub_down(trace_lo, div_up(sq_hi, denom_lo));
    let mut hi = sub_up(trace_hi, div_down(sq_lo, denom_hi));

    // Symmetric third-order Taylor remainder is tighter for small rho.
    let rem = div_up(mul_up(rho, sq_hi), mul_down(3.0, sub_down(1.0, rho)));
    lo = lo.max(sub_down(sub_down(trace_lo, mul_up(0.5, sq_hi)), rem));
    hi = hi.min(add_up(sub_up(trace_hi, mul_down(0.5, sq_lo)), rem));
    Some(Interval { lo, hi })
}

/// Outward-rounded moment enclosure of `sum_i ln(1 + eigs[i])` directly from a
/// spectrum `eigs` with `max_i |eigs[i]| < 1`.
///
/// Accumulates `t = sum eigs[i]`, `s = sum eigs[i]^2`, and `rho = max |eigs[i]|`
/// outwardly before calling [`logdet_moment_bounds`].
#[must_use]
pub fn logdet_moment_from_spectrum(eigs: &[f64]) -> Option<Interval> {
    let mut tl = 0.0_f64;
    let mut th = 0.0_f64;
    let mut sl = 0.0_f64;
    let mut sh = 0.0_f64;
    let mut rho = 0.0_f64;
    for &x in eigs {
        if !x.is_finite() {
            return None;
        }
        tl = add_down(tl, x);
        th = add_up(th, x);
        sl = add_down(sl, mul_down(x, x));
        sh = add_up(sh, mul_up(x, x));
        let ax = if x < 0.0 { -x } else { x };
        if ax > rho {
            rho = ax;
        }
    }
    logdet_moment_bounds(tl, th, sl, sh, rho)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::binary128::{Binary128, Binary128Interval};

    #[test]
    fn refuses_invalid_and_contraction_violations() {
        assert_eq!(logdet_moment_bounds(0.0, 0.0, 0.0, 0.0, 1.0), None);
        assert_eq!(logdet_moment_bounds(0.0, 0.0, 0.0, 0.0, -0.1), None);
        assert_eq!(logdet_moment_bounds(1.0, 0.0, 0.0, 0.0, 0.1), None);
        assert_eq!(logdet_moment_bounds(0.0, 0.0, -1e-10, 0.0, 0.1), None);
        assert_eq!(logdet_moment_bounds(0.0, 0.0, 0.2, 0.1, 0.1), None);
        assert_eq!(logdet_moment_bounds(f64::NAN, 0.0, 0.0, 0.0, 0.1), None);
        assert_eq!(logdet_moment_from_spectrum(&[0.5, -1.0]), None);
    }

    #[test]
    fn encloses_exact_spectra_and_tightens_third_order() {
        let cases: &[&[f64]] = &[
            &[],
            &[0.0, 0.0],
            &[1e-4, -1e-4, 5e-5, -5e-5],
            &[0.1, -0.05, 0.02, -0.08, 0.03],
            &[0.9, -0.9, 0.5, -0.3],
            &[-0.99, 0.99],
            &[1e-12, -1e-12, 1e-15],
        ];
        for &eigs in cases {
            let iv = logdet_moment_from_spectrum(eigs).expect("valid contraction");
            let mut exact = Binary128Interval::ZERO;
            for &x in eigs {
                let term = Binary128Interval::ONE
                    .add(Binary128Interval::from_f64(x))
                    .ln()
                    .expect("1 + x > 0");
                exact = exact.add(term);
            }
            assert!(
                Binary128::from_f64(iv.lo).le(exact.lo) && exact.hi.le(Binary128::from_f64(iv.hi)),
                "miss on {eigs:?}: exact={exact:?}, iv={iv:?}"
            );
        }
        // Small rho should yield O(rho * s) width << O(s) first-order width.
        let small = [1e-3, -1e-3, 5e-4, -5e-4];
        let iv = logdet_moment_from_spectrum(&small).unwrap();
        let s: f64 = small.iter().map(|x| x * x).sum();
        assert!(iv.width() < 0.01 * s, "width {:e} not O(rho*s)", iv.width());
    }
}
