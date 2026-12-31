// MIT License
// Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>

//! Slack for [`super::Guard::Repair`].
//!
//! The walk treats an edge as tight inside `1e-9 * max(1, max |c|)`. A sentinel
//! inflates that tolerance, and the floor of 1 does the same when every cost is
//! tiny. The repair keeps the walk unless its total exceeds the shortest-path
//! total by more than the slack below.

use alloc::vec::Vec;

/// Magnitudes within this factor are one tier.
const TIER: f64 = 1.0e6;

/// A tier this many times `max(next, 1)` is left out of the scale.
const SENTINEL_RATIO: f64 = 1.0e11;

/// Relative gap, in units of the largest remaining magnitude.
const RELATIVE: f64 = 1.0e-9;

/// The walk costs more than the shortest-path matching by more than [`slack`].
///
/// Equal permutations, and an excess that is not strictly positive, stay with
/// the walk. `peak` is the largest absolute cost the walk already saw.
/// When that peak is finite and at most [`SENTINEL_RATIO`], no tier is dropped,
/// so the scale is the peak and the excess is the plain sum of `left - right`
/// on the rows whose columns differ. A few units in the last place of that
/// peak sit far under `n * 1e-9 * peak`.
/// Above that peak, the excess is the exact sum of the walk's entries and the
/// negated shortest-path entries, and the scale is the full remaining magnitude.
/// An exact sum past the largest finite value is infinite, and infinity exceeds
/// any finite slack.
pub(crate) fn walk_is_worse(
    costs: &[f64],
    n: usize,
    walk: &[usize],
    paths: &[usize],
    peak: f64,
) -> bool {
    if walk == paths {
        return false;
    }
    let fast = peak.is_finite() && peak <= SENTINEL_RATIO;
    let excess = if fast {
        plain_row_excess(costs, n, walk, paths)
    } else {
        exact_row_excess(costs, n, walk, paths)
    };
    if excess.partial_cmp(&0.0) != Some(core::cmp::Ordering::Greater) {
        return false;
    }
    let bound = if fast {
        magnitude_slack(n, peak)
    } else {
        slack(costs, n)
    };
    excess > bound
}

/// `n` times `1e-9` times the largest remaining magnitude, plus rounding.
///
/// Magnitudes within a factor of [`TIER`] are one tier. A tier more than
/// [`SENTINEL_RATIO`] above both 1 and the next lower tier is left out, and
/// the same test repeats. The scale is that largest remaining magnitude.
/// The rounding term is eight units in the last place of the same
/// magnitude, times `n`.
pub(crate) fn slack(costs: &[f64], n: usize) -> f64 {
    magnitude_slack(n, remaining_magnitude(costs))
}

fn magnitude_slack(n: usize, magnitude: f64) -> f64 {
    let width = n as f64;
    width * RELATIVE * magnitude + 8.0 * width * f64::EPSILON * magnitude
}

/// Plain sum of `left - right` on the rows whose columns differ.
///
/// Sound when every absolute cost is at most [`SENTINEL_RATIO`]. A difference
/// of two such values is finite, and the rounding of the sum is a few units
/// in the last place of the peak.
fn plain_row_excess(costs: &[f64], n: usize, walk: &[usize], paths: &[usize]) -> f64 {
    let mut acc = 0.0f64;
    for row in 0..n {
        if walk[row] == paths[row] {
            continue;
        }
        acc += costs[row * n + walk[row]] - costs[row * n + paths[row]];
    }
    acc
}

/// Exact sum of the walk entries and the negated shortest-path entries.
///
/// A finite sum past the largest finite value is infinite.
fn exact_row_excess(costs: &[f64], n: usize, walk: &[usize], paths: &[usize]) -> f64 {
    let mut terms = Vec::with_capacity(n.saturating_mul(2));
    for row in 0..n {
        if walk[row] == paths[row] {
            continue;
        }
        terms.push(costs[row * n + walk[row]]);
        terms.push(-costs[row * n + paths[row]]);
    }
    rgsafemath_core::repro_sum(&terms)
}

/// Largest absolute cost after sentinel tiers are left out.
///
/// A peak at most [`SENTINEL_RATIO`] cannot sit a sentinel gap above another
/// tier, so the largest absolute entry is enough.
fn remaining_magnitude(costs: &[f64]) -> f64 {
    let mut cap = 0.0f64;
    for &cost in costs {
        cap = cap.max(cost.abs());
    }
    if cap == 0.0 {
        return 0.0;
    }
    if cap <= SENTINEL_RATIO {
        return cap;
    }
    loop {
        let bound = cap / TIER;
        let mut next = 0.0f64;
        for &cost in costs {
            let magnitude = cost.abs();
            if magnitude < bound && magnitude > next {
                next = magnitude;
            }
        }
        if next == 0.0 {
            break;
        }
        let threshold = next.max(1.0) * SENTINEL_RATIO;
        if threshold.is_finite() && cap > threshold {
            cap = next;
            continue;
        }
        break;
    }
    cap
}

#[cfg(test)]
mod tests {
    use super::{SENTINEL_RATIO, exact_row_excess, plain_row_excess, slack, walk_is_worse};
    use alloc::vec::Vec;

    fn peak_of(costs: &[f64]) -> f64 {
        let mut peak = 0.0f64;
        for &cost in costs {
            let magnitude = cost.abs();
            if magnitude > peak {
                peak = magnitude;
            }
        }
        peak
    }

    #[test]
    fn a_cancelled_residual_survives_either_row_order() {
        let first = [1.0e100, 0.0, 1.0e100, 7.0];
        let second = [7.0, 1.0e100, 0.0, 1.0e100];
        assert_eq!(exact_row_excess(&first, 2, &[0, 1], &[1, 0]), 7.0);
        assert_eq!(exact_row_excess(&second, 2, &[0, 1], &[1, 0]), 7.0);
        let spilled = [
            1.0e308, 0.0, 0.0, 0.0, 0.0, 1.0e308, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0e308, 1.0e308, 0.0,
            0.0, 4.0,
        ];
        assert_eq!(
            exact_row_excess(&spilled, 4, &[0, 1, 2, 3], &[1, 2, 3, 0]),
            4.0
        );
    }

    #[test]
    fn an_exact_sum_past_the_largest_finite_value_is_infinite() {
        let huge = f64::MAX;
        assert_eq!(
            exact_row_excess(&[huge, 0.0, 0.0, huge], 2, &[0, 1], &[1, 0]),
            f64::INFINITY
        );
        let costs = [0.0, huge, huge, 0.0, huge, huge, 10.0, huge, huge];
        assert!(walk_is_worse(
            &costs,
            3,
            &[2, 1, 0],
            &[0, 1, 2],
            peak_of(&costs)
        ));
    }

    #[test]
    fn a_residual_beside_equal_sentinels_stays_in_the_excess() {
        let costs = [
            0.0,
            1.0e100,
            1.0e100,
            99.71149999999997,
            0.0,
            1.0e100,
            1.0e100,
            143.2899,
            1.0e100,
        ];
        let excess = exact_row_excess(&costs, 3, &[2, 0, 1], &[0, 1, 2]);
        assert!((excess - 243.0014).abs() < 1.0e-9, "excess {excess}");
        assert!(excess > slack(&costs, 3));
        assert!(walk_is_worse(
            &costs,
            3,
            &[2, 0, 1],
            &[0, 1, 2],
            peak_of(&costs)
        ));
    }

    #[test]
    fn sentinel_rows_do_not_hide_a_lower_tier() {
        let costs = [
            1.0e100,
            1.0e100 + 1.0e90,
            1.0e100,
            1.0e100 + 1.0e90,
            1.0e100,
            1.0e100,
            1.0,
            1.0,
            0.0,
        ];
        assert!(walk_is_worse(
            &costs,
            3,
            &[1, 0, 2],
            &[0, 1, 2],
            peak_of(&costs)
        ));
    }

    #[test]
    fn a_scaled_gap_below_one_millionth_of_the_peak_is_kept() {
        let peak = 1.0e308;
        let gap = peak * 1.0e-7;
        let costs = [peak, -peak, 0.0, -peak, peak, 0.0, peak, peak + gap, 0.0];
        let excess = exact_row_excess(&costs, 3, &[1, 1, 1], &[0, 0, 0]);
        assert!(excess > peak * 1.0e-8, "excess {excess} gap {gap}");
        assert!(walk_is_worse(&costs, 3, &[1, 1, 1], &[0, 0, 0], peak));
    }

    #[test]
    fn a_flushed_partner_is_not_counted_twice() {
        let peak = 1.0e308;
        let partner = 1.0e300;
        let excess = exact_row_excess(&[peak, partner], 1, &[0], &[1]);
        let gap = peak - partner;
        assert!(
            (excess - gap).abs() <= partner * 0.5,
            "excess {excess} gap {gap}"
        );
    }

    #[test]
    fn an_ordinary_near_tie_stays_inside_the_slack() {
        let costs = [1.0, 1.0 + 1.0e-12, 1.0 + 1.0e-12, 1.0];
        let peak = peak_of(&costs);
        assert!(peak <= SENTINEL_RATIO);
        let excess = plain_row_excess(&costs, 2, &[1, 0], &[0, 1]);
        assert!(excess > 0.0, "excess {excess}");
        assert!(excess < slack(&costs, 2), "excess {excess}");
        assert!(!walk_is_worse(&costs, 2, &[1, 0], &[0, 1], peak));
    }

    #[test]
    fn the_decision_matches_the_full_slack() {
        let mut state = 0x1234_5678_u64;
        let mut next = || {
            state = state
                .wrapping_mul(0x9E37_79B9_7F4A_7C15)
                .wrapping_add(0x6A09_E667);
            state
        };
        for n in [2usize, 4, 8] {
            for _ in 0..12 {
                let mut costs = Vec::new();
                let mut walk = Vec::new();
                let mut paths = Vec::new();
                for row in 0..n {
                    walk.push(row);
                    paths.push(if row + 1 == n { 0 } else { row + 1 });
                    for _column in 0..n {
                        let unit = (next() % 1000) as f64 / 100.0;
                        let scale = if next() % 5 == 0 { 1.0e100 } else { 1.0 };
                        costs.push(unit * scale);
                    }
                }
                let excess = exact_row_excess(&costs, n, &walk, &paths);
                let worse = excess.partial_cmp(&0.0) == Some(core::cmp::Ordering::Greater)
                    && excess > slack(&costs, n);
                assert_eq!(
                    walk_is_worse(&costs, n, &walk, &paths, peak_of(&costs)),
                    worse
                );
            }
        }
    }
}
