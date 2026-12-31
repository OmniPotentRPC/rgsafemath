// MIT License
// Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>

//! Lower bound for a shortest-path assignment certificate.
//!
//! A reduced cost is `c - u - v`. Two floating-point subtractions change it
//! by at most `gamma_2 * (|c| + |u| + |v|)`, where
//! `gamma_2 = 2u / (1 - 2u)` and `u = 2^{-53}`. A subnormal result adds one
//! smallest positive value. Call that per-edge rounding `rho`.
//!
//! `epsilon` is the measured residual of the stored duals. It is the largest
//! absolute reduced cost on a matched allowed pair, and the largest positive
//! negation of a reduced cost on any other allowed pair. Forbidden pairs are
//! omitted. That residual covers the rounding of the solve that stored the
//! duals. A fresh solve of a perturbed matrix, or of the transpose, adds its
//! own rounding over up to `k` augmentations. The check therefore adds the
//! uniqueness slack `1e-8 * (1 + max(1, max |c|))` on top of the derived
//! threshold. A few hundred units in the last place sit inside that slack,
//! and it is the gap this solver already treats as one optimum.
//!
//! Take `k` matched pairs. For any other matching, each alternating cycle
//! and each alternating path that exchanges one free column or one free row
//! has `k` new edges and `k` old edges, with `k` at most the matched count.
//! One new edge above `T` and the rest at least `-epsilon` costs more than
//! `T - (2k - 1) * epsilon - 2k * rho`, plus `v_free - v_matched` or
//! `u_free - u_matched` when a path exchanges a free column or a free row.
//! `T = (2k - 1) * epsilon + 2k * rho` makes that gap positive. A free edge
//! adds `max(0, max matched dual - min free dual)` as well.
//!
//! The check reads the stored duals. When every unmatched reduced cost is
//! above its limit, it accepts after that pass. It searches the alternating
//! graph only for edges at or below the limit.

/// Higham's `gamma_steps` for a machine unit of `2^{-53}`.
fn gamma(steps: f64) -> f64 {
    let unit = f64::EPSILON * 0.5;
    let num = steps * unit;
    num / (1.0 - num)
}

/// `gamma_2` for two subtractions. The same value is reused across a scan.
pub(super) fn rounding_scale() -> f64 {
    gamma(2.0)
}

/// Rounding bound for one evaluated reduced cost `c - u - v`.
///
/// The scan inlines the same product with one shared `rounding_scale`.
#[cfg_attr(not(test), allow(dead_code))]
pub(super) fn reduced_rounding(cost: f64, row_dual: f64, col_dual: f64) -> f64 {
    rounding_scale() * (cost.abs() + row_dual.abs() + col_dual.abs()) + f64::MIN_POSITIVE
}

/// `max(0, max_matched - min_free)`, widened by the subtraction's rounding.
pub(super) fn dual_penalty(max_matched: f64, min_free: f64) -> Option<f64> {
    if !max_matched.is_finite() || !min_free.is_finite() {
        return None;
    }
    let gap = max_matched - min_free;
    if !gap.is_finite() {
        return None;
    }
    if gap <= 0.0 {
        return Some(0.0);
    }
    let lifted = gap + gamma(2.0) * (max_matched.abs() + min_free.abs()) + f64::MIN_POSITIVE;
    lifted.is_finite().then_some(lifted)
}

/// Certificate threshold for an alternating cycle.
pub(super) fn cycle_limit(matched: usize, epsilon: f64, rho: f64) -> Option<f64> {
    widen(raw_terms(matched, epsilon, rho, 0.0))
}

/// Certificate threshold for an edge that touches a free row or column.
pub(super) fn free_limit(matched: usize, epsilon: f64, rho: f64, penalty: f64) -> Option<f64> {
    widen(raw_terms(matched, epsilon, rho, penalty))
}

fn raw_terms(matched: usize, epsilon: f64, rho: f64, penalty: f64) -> f64 {
    let pairs = matched as f64;
    (2.0 * pairs - 1.0) * epsilon + (2.0 * pairs) * rho + penalty
}

/// Derived threshold plus the uniqueness slack.
///
/// `scale` is `max(1, max |c|)` over the entries the scan reads. The added
/// term is `1e-8 * (1 + scale)`, the slack the uniqueness flag already uses.
/// The sum is widened by the rounding of that addition.
pub(super) fn plus_uniqueness_slack(limit: f64, scale: f64) -> Option<f64> {
    if !limit.is_finite() || !scale.is_finite() || scale < 1.0 {
        return None;
    }
    let slack = 1.0e-8 * (1.0 + scale);
    let sum = limit + slack;
    if !sum.is_finite() {
        return None;
    }
    let lifted = sum + gamma(2.0) * (limit.abs() + slack.abs()) + f64::MIN_POSITIVE;
    lifted.is_finite().then_some(lifted)
}

/// The evaluated threshold can undershoot the real sum. Inflate it.
fn widen(terms: f64) -> Option<f64> {
    if !terms.is_finite() || terms < 0.0 {
        return None;
    }
    let lifted = terms + terms.abs() * gamma(8.0) + f64::MIN_POSITIVE;
    lifted.is_finite().then_some(lifted)
}

#[cfg(test)]
mod tests {
    #[test]
    fn the_three_cycle_limit_covers_one_slack_above_zero() {
        let slack = 1.0e-8 * (1.0 + 40.0);
        let rho = super::reduced_rounding(40.0, 0.0, 0.0);
        let limit = super::cycle_limit(3, slack, rho).expect("limit");
        assert!(
            slack + 1.0e-9 <= limit,
            "attack {attack} limit {limit}",
            attack = slack + 1.0e-9
        );
        let free = super::free_limit(3, slack, rho, 0.0).expect("free");
        assert!(
            2.5 * slack <= free,
            "path edge {} limit {free}",
            2.5 * slack
        );
        let with_slack = super::plus_uniqueness_slack(limit, 40.0).expect("slack");
        assert!(with_slack > limit);
        assert!(with_slack >= limit + 1.0e-8 * (1.0 + 40.0));
    }
}
