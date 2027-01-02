// MIT License
// Copyright (c) 2027 Rohit Goswami <rgoswami@ieee.org>

//! Bandit, error bounds, escalation and bulk merging for adaptive runtimes.

#![cfg(not(target_os = "wasi"))]

use proptest::prelude::*;
use rgsafemath_core::*;

fn bandit(policy: DispatchPolicy) -> ContextualBandit<2, 4> {
    ContextualBandit::try_from_priors([[10.0, 1.0]; 4], 1.0, 0.05, 3.0, policy).unwrap()
}

#[test]
fn bandit_refuses_bad_parameters_and_states() {
    let make = |p, n, d| {
        ContextualBandit::<1, 1>::try_from_priors([[0.0]], p, n, d, DispatchPolicy::AnalyticalOnly)
    };
    assert!(make(1.0, 1.0, 0.0).is_ok());
    for (p, n, d) in [
        (0.0, 1.0, 1.0),
        (f64::NAN, 1.0, 1.0),
        (1.0, -1.0, 1.0),
        (1.0, 1.0, -0.5),
    ] {
        assert_eq!(make(p, n, d).unwrap_err(), BanditError::Parameter);
    }
    let mut b = bandit(DispatchPolicy::AnalyticalOnly);
    let good = b.state();
    let mut bad = good.clone();
    bad.covariances[2][0][1] = 5.0;
    assert_eq!(b.restore(&bad), Err(BanditError::State));
    bad = good.clone();
    bad.means[1][0] = f64::INFINITY;
    assert_eq!(b.restore(&bad), Err(BanditError::State));
    assert_eq!(b.state(), good);
}

#[test]
fn bandit_learns_context_dependent_costs_and_restores_them() {
    let mut b = bandit(DispatchPolicy::BayesianLcb { beta: 1.0 });
    // Arm 1 wins for small x, arm 2 for large x.
    let cost = |arm: usize, x: f64| match arm {
        1 => 8.0 + 2.0 * x,
        2 => 12.0 + 0.5 * x,
        _ => 14.0 + x,
    };
    for step in 0..400 {
        let x = f64::from(step % 7);
        let phis = [[1.0, x]; 4];
        let arm = b.select_fresh(&phis, 0b1111).unwrap();
        b.observe_log_ns(arm, &phis[arm], cost(arm, x));
    }
    b.set_policy(DispatchPolicy::AnalyticalOnly);
    assert_eq!(b.select_fresh(&[[1.0, 0.0]; 4], 0b1111), Some(1));
    assert_eq!(b.select_fresh(&[[1.0, 6.0]; 4], 0b1111), Some(2));
    assert_eq!(b.select_fresh(&[[1.0, 6.0]; 4], 0b0010), Some(1));

    let mut copy = bandit(DispatchPolicy::AnalyticalOnly);
    copy.restore(&b.state()).unwrap();
    assert_eq!(copy.state(), b.state());
    assert_eq!(
        copy.predict_log_ns(2, &[1.0, 3.0]),
        b.predict_log_ns(2, &[1.0, 3.0])
    );
}

#[test]
fn fresh_selection_reads_only_eligible_arms() {
    let mut b = bandit(DispatchPolicy::AnalyticalOnly);
    let mut phis = [[1.0, 1.0]; 4];
    phis[0][1] = f64::NAN;
    phis[3][1] = 0.0;
    assert_eq!(b.select_fresh(&phis, 0b1110), Some(3));
    assert_eq!(b.select_fresh(&phis, 0b1111), Some(3));
    assert_eq!(b.select_fresh(&phis, 0b0001), None);
    assert_eq!(b.select_fresh(&phis, 1 << 40), None);
}

#[test]
fn thompson_draws_change_between_decisions_and_repeat_per_seed() {
    let run = || {
        let mut b = bandit(DispatchPolicy::Thompson { seed: 7 });
        (0..64)
            .map(|_| b.select_fresh(&[[1.0, 0.0]; 4], 0b1111).unwrap())
            .collect::<Vec<_>>()
    };
    let picks = run();
    assert_eq!(picks, run());
    for arm in 0..4 {
        assert!(picks.contains(&arm), "arm {arm} never drawn");
    }
}

#[test]
fn forgetting_lets_the_bandit_follow_a_change() {
    let x = [1.0, 0.0];
    let mut stale = bandit(DispatchPolicy::AnalyticalOnly);
    for _ in 0..2000 {
        stale.observe_log_ns(0, &x, 10.0);
    }
    let mut fresh = stale.clone();
    fresh.forget(1e-6, 1.0);
    assert!(fresh.arm_cov(0).unwrap()[0][0] <= 1.0 + 1e-12);
    for _ in 0..5 {
        stale.observe_log_ns(0, &x, 12.0);
        fresh.observe_log_ns(0, &x, 12.0);
    }
    assert!(stale.predict_log_ns(0, &x).0 < 10.1);
    assert!(fresh.predict_log_ns(0, &x).0 > 11.9);
}

#[test]
fn legacy_signal_fails_closed() {
    let budget = ErrorBudget::ieee64();
    let ok = EscalationSignal::ok(0);
    for bad in [f64::INFINITY, f64::NEG_INFINITY, -1.0] {
        for s in [
            EscalationSignal {
                cond_est: bad,
                ..ok
            },
            EscalationSignal {
                residual_norm: bad,
                ..ok
            },
            EscalationSignal {
                interval_width: bad,
                ..ok
            },
        ] {
            assert!(s.breaches(&budget, PrecisionTier::F64));
        }
    }
    let ulps = ErrorBudget {
        max_ulp: 4.0,
        ..ErrorBudget::unconstrained()
    };
    let s = |c| EscalationSignal { cond_est: c, ..ok };
    assert!(!s(2.0).breaches(&ulps, PrecisionTier::F64));
    assert!(s(8.0).breaches(&ulps, PrecisionTier::F64));
}

#[test]
fn budgets_are_validated() {
    for b in [
        ErrorBudget::unconstrained(),
        ErrorBudget::relative(1e-10),
        ErrorBudget::invariant(),
        ErrorBudget::verified(1e-10),
        ErrorBudget::screening(),
        ErrorBudget::ieee64(),
        ErrorBudget::compensated(),
        ErrorBudget::bit_exact(),
        ErrorBudget::certified_interval(),
    ] {
        assert_eq!(b.validate(), Ok(()));
    }
    assert_eq!(
        ErrorBudget::relative(-1.0).validate(),
        Err(BudgetError::Limit)
    );
    assert_eq!(
        ErrorBudget::relative(f64::INFINITY).validate(),
        Err(BudgetError::Limit)
    );
    let flags = ErrorBudget {
        flags: 1 << 9,
        ..ErrorBudget::unconstrained()
    };
    assert_eq!(flags.validate(), Err(BudgetError::Flags));
    let range = ErrorBudget {
        min_tier: PrecisionTier::F64,
        max_tier: PrecisionTier::F32,
        ..ErrorBudget::unconstrained()
    };
    assert_eq!(range.validate(), Err(BudgetError::Range));
}

#[test]
fn admission_combines_limits() {
    let b = ErrorBudget {
        max_abs_err: 1e-6,
        ..ErrorBudget::relative(1e-3)
    };
    let r = |v, e| ErrorBound::new(v, e, BoundKind::Rigorous);
    assert!(b.admits(&r(0.0, 1e-6)));
    assert!(!b.admits(&r(0.0, 2e-6)));
    assert!(b.admits(&r(100.0, 0.09)));
    assert!(!b.admits(&r(100.0, 0.11)));
    assert!(!b.admits(&ErrorBound::unknown(1.0)));
    assert!(b.admits(&ErrorBound::estimate(1.0, 1e-9)));
    assert!(!ErrorBudget::verified(1e-3).admits(&ErrorBound::estimate(1.0, 1e-9)));
    assert!(ErrorBudget::unconstrained().admits(&ErrorBound::unknown(1.0)));
    assert!(!ErrorBudget::unconstrained().admits(&ErrorBound::unknown(f64::NAN)));
    assert!(!b.admits(&r(1.0, f64::NAN)));

    let ulps = ErrorBudget {
        max_ulp: 1.0,
        ..ErrorBudget::unconstrained()
    };
    assert!(ulps.admits(&ErrorBound::rounded(3.0)));
    assert!(!ulps.admits(&r(3.0, 2.0 * ulp(3.0))));
}

#[test]
fn sound_escalation_improves_the_missing_property() {
    use PrecisionTier::*;
    let all = PrecisionTier::ALL_MASK;
    let b = ErrorBudget::relative(1e-8);
    let acc = |bits| Need::Accuracy { bits };
    assert_eq!(next_sound_rung(Fp8E4M3, all, &b, acc(0)), Some(Bf16));
    assert_eq!(next_sound_rung(F16, all, &b, acc(0)), Some(F32));
    assert_eq!(next_sound_rung(F16, all, &b, Need::Range), Some(Tf32));
    assert_eq!(next_sound_rung(F32, all, &b, acc(80)), Some(EftSum2Dot2));
    let two = F32.mask_bit() | F64.mask_bit();
    assert_eq!(next_sound_rung(F32, two, &b, acc(200)), Some(F64));
    assert_eq!(
        next_sound_rung(F64, all, &ErrorBudget::invariant(), Need::Any),
        Some(ReproAcc)
    );
    assert_eq!(
        next_sound_rung(F64, all, &ErrorBudget::verified(1e-8), Need::Any),
        Some(IntervalCertified)
    );
    let narrow = ErrorBudget { min_tier: F64, ..b };
    assert_eq!(next_sound_rung(F16, all, &narrow, Need::Any), Some(F64));

    let bound = ErrorBound::new(1.0, 1e-5, BoundKind::Rigorous);
    let need = Need::after(&bound, &b, F32.profile());
    assert_eq!(need, acc(24 + 11));
    assert_eq!(
        Need::after(&ErrorBound::exact(f64::INFINITY), &b, F32.profile()),
        Need::Range
    );
}

#[test]
fn every_chain_of_sound_steps_ends() {
    let budgets = [
        ErrorBudget::relative(1e-8),
        ErrorBudget {
            flags: 0,
            ..ErrorBudget::relative(1e-8)
        },
        ErrorBudget::invariant(),
        ErrorBudget::verified(1e-8),
        ErrorBudget::compensated(),
    ];
    let needs = [
        Need::Any,
        Need::Range,
        Need::Accuracy { bits: 0 },
        Need::Accuracy { bits: 60 },
        Need::Accuracy { bits: EXACT_BITS },
    ];
    for mask in (0..=PrecisionTier::ALL_MASK)
        .step_by(37)
        .chain([PrecisionTier::ALL_MASK])
    {
        let ladder = Ladder::new(mask);
        for b in &budgets {
            for need in needs {
                for start in PrecisionTier::ALL {
                    let mut cur = start;
                    let mut steps = 0;
                    while let Some(next) = ladder.next(cur, b, need) {
                        assert!(ladder.permits(next, b));
                        assert!(next.profile().rank() >= cur.profile().rank());
                        if let Need::Accuracy { .. } = need {
                            assert!(next.profile().bits > cur.profile().bits);
                        }
                        if need == Need::Range {
                            assert!(next.profile().max_exp > cur.profile().max_exp);
                        }
                        cur = next;
                        steps += 1;
                        assert!(steps < 12);
                    }
                }
            }
        }
    }
}

#[test]
fn ozaki_plan_accounts_for_cancellation() {
    let k = 64;
    let a: Vec<f64> = (0..k).map(|i| 1.0 + (i as f64 * 0.37).sin()).collect();
    // Pairs that nearly cancel.
    let mut b: Vec<f64> = (0..k).map(|i| (i as f64 * 1.3).cos() + 0.1).collect();
    let partial = repro_dot(&a[..k - 1], &b[..k - 1]);
    b[k - 1] = (-partial + 1e-3) / a[k - 1];
    let exact = repro_dot(&a, &b);
    let cond = blue_norm2(&a) * blue_norm2(&b) / exact.abs();
    assert!(cond > 100.0);

    let budget = ErrorBudget::relative(1e-8);
    let naive = ozaki_moduli_for_error(k, &budget);
    let aware = ozaki_moduli_for_condition(k, &budget, cond);
    assert!(aware.feasible && aware.moduli > naive.moduli);
    let run = |plan| {
        let g = ozaki2_gemm_adaptive(
            &a,
            &b,
            1,
            k,
            1,
            OzakiMode::Certified,
            OzakiScalePolicy::CauchySchwarzL2,
            plan,
        );
        ErrorBound::new(g.value[0], g.abs_bound.unwrap()[0], BoundKind::Rigorous)
    };
    assert!(!budget.admits(&run(naive)));
    let good = run(aware);
    assert!(budget.admits(&good), "{good:?}");
    assert!((good.value - exact).abs() <= good.radius);

    assert!(!ozaki_moduli_for_condition(k, &ErrorBudget::relative(1e-17), 1.0).feasible);
    assert!(!ozaki_moduli_for_condition(k, &budget, f64::INFINITY).feasible);
}

#[test]
fn wire_merges_are_checked_and_atomic() {
    let mut part = ReproAcc::new();
    part.add(1.5);
    let good = part.to_bytes();
    let mut acc = ReproAcc::new();
    acc.try_merge_wire(&[good, good].concat()).unwrap();
    assert_eq!(acc.finalize(), 3.0);

    let mut limb = good;
    limb[7] = 0x40;
    let mut flag = good;
    flag[REPRO_LIMBS * 8 + 5] = 1;
    for bad in [limb, flag] {
        assert_eq!(acc.try_merge_wire(&[good, bad].concat()), Err(1));
    }
    assert_eq!(acc.try_merge_wire(&good[..100]), Err(0));
    assert_eq!(acc.finalize(), 3.0);
}

#[test]
fn long_runs_of_merges_stay_normalized() {
    let mut part = ReproAcc::new();
    part.add(f64::from_bits(0x000f_ffff_ffff_ffff));
    part.normalize();
    let parts = vec![part; 1 << 12];
    let mut acc = ReproAcc::new();
    for _ in 0..300 {
        acc.merge_slice(&parts);
    }
    assert!(acc.bins[0] < (1 << 53));
    assert_eq!(acc.finalize(), part.finalize() * 4096.0 * 300.0);
}

#[test]
fn scaled_integers_and_enclosures() {
    let mut acc = ReproAcc::new();
    assert!(acc.add_scaled(-12345, -20));
    assert_eq!(acc.finalize(), -12345.0 / 1048576.0);
    assert_eq!(acc.enclosure(), Interval::point(acc.finalize()));
    assert!(!acc.add_scaled(1, -1075));
    assert!(!acc.add_scaled(1, 2000));
    assert!(acc.add_scaled(i128::MIN, 0));
    let e = acc.enclosure();
    assert!(e.lo <= -2f64.powi(127) && e.hi == -2f64.powi(127) && e.lo < e.hi);

    let mut t = ExactTripleAcc::new();
    t.add_prod(1e-200, 1e-200);
    assert_eq!(t.enclosure(), Interval::new(0.0, f64::from_bits(1)));
    let mut u = ExactTripleAcc::new();
    u.merge_slice(&[t, t]);
    u.add_prod(-2e-200, 1e-200);
    assert_eq!(u.finalize(), 0.0);
}

#[test]
fn default_environment_guard_returns_the_value() {
    assert!(fp_env_is_default());
    assert_eq!(with_default_fp_env(|| 2.0 + 3.0), 5.0);
}

fn wide() -> impl Strategy<Value = f64> {
    (-1.0..1.0f64, -60..60i32).prop_map(|(m, e)| m * 2f64.powi(e))
}

fn distance(xs: &[f64], value: f64) -> f64 {
    let mut acc = ReproAcc::new();
    acc.add_slice(xs);
    acc.add(-value);
    acc.finalize().abs()
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(200))]

    #[test]
    fn selection_stays_inside_the_mask(mask in any::<u64>(), x in -5.0..5.0f64, seed in any::<u64>()) {
        for policy in [DispatchPolicy::AnalyticalOnly, DispatchPolicy::BayesianLcb { beta: 2.0 }, DispatchPolicy::Thompson { seed }] {
            let mut b = bandit(policy);
            match b.select_fresh(&[[1.0, x]; 4], mask) {
                Some(arm) => prop_assert!(arm < 4 && (mask >> arm) & 1 == 1),
                None => prop_assert_eq!(mask & 0b1111, 0),
            }
        }
    }

    #[test]
    fn reduction_bounds_hold(xs in prop::collection::vec(wide(), 1..200), ys in prop::collection::vec(wide(), 200)) {
        let n = xs.len();
        let mag = magnitude_upper(xs.iter().map(|x| x.abs()).sum(), n);
        let eta = f64::from_bits(1);
        let s = sum_plain(&xs);
        prop_assert!(distance(&xs, s) <= ErrorBound::recursive(s, mag, n, f64::EPSILON / 2.0, eta).radius);
        let c = sum2(&xs);
        prop_assert!(distance(&xs, c) <= ErrorBound::compensated(c, mag, n).radius);
        let r = repro_sum(&xs);
        prop_assert!(distance(&xs, r) <= ErrorBound::rounded(r).radius);

        let ys = &ys[..n];
        let mag = magnitude_upper(xs.iter().zip(ys).map(|(x, y)| (x * y).abs()).sum(), n);
        let err = |v: f64| {
            let mut acc = ReproAcc::new();
            acc.add_dot_slice(&xs, ys);
            acc.add(-v);
            acc.finalize().abs()
        };
        let d = dot_plain(&xs, ys);
        prop_assert!(err(d) <= ErrorBound::recursive(d, mag, n, f64::EPSILON / 2.0, eta).radius);
        let d2 = dot2(&xs, ys);
        prop_assert!(err(d2) <= ErrorBound::compensated(d2, mag, n).radius);
    }

    #[test]
    fn merges_ignore_partition_and_order(xs in prop::collection::vec(wide(), 0..300), cuts in prop::collection::vec(any::<prop::sample::Index>(), 0..8), seed in any::<u64>()) {
        let mut at: Vec<usize> = cuts.iter().map(|c| c.index(xs.len() + 1)).collect();
        at.push(0);
        at.push(xs.len());
        at.sort_unstable();
        let mut parts: Vec<ReproAcc> = at.windows(2).map(|w| {
            let mut a = ReproAcc::new();
            a.add_slice(&xs[w[0]..w[1]]);
            a
        }).collect();
        let len = parts.len();
        parts.rotate_left((seed % len as u64) as usize);
        if seed & 1 == 1 { parts.reverse(); }
        let mut whole = ReproAcc::new();
        for &x in &xs { whole.add(x); }
        let mut merged = ReproAcc::new();
        merged.merge_slice(&parts);
        prop_assert_eq!(merged.to_bytes(), whole.to_bytes());
        let wire: Vec<u8> = parts.iter().flat_map(ReproAcc::to_bytes).collect();
        let mut wired = ReproAcc::new();
        wired.try_merge_wire(&wire).unwrap();
        prop_assert_eq!(wired.finalize().to_bits(), whole.finalize().to_bits());
        let e = whole.enclosure();
        prop_assert!(e.lo <= whole.finalize() && whole.finalize() <= e.hi);
        prop_assert!(e.lo == e.hi || e.lo.next_up() == e.hi);
    }
}

#[test]
fn replaced_profiles_stay_inside_the_default_range() {
    let (exact, iv) = (PrecisionTier::ReproAcc, PrecisionTier::IntervalCertified);
    let profile = TierProfile {
        encloses: true,
        ..exact.profile()
    };
    let ladder = Ladder::new(exact.mask_bit() | iv.mask_bit()).with_profile(iv, profile);
    assert!(ladder.permits(iv, &ErrorBudget::verified(1e-12)));
    assert!(ladder.permits(iv, &ErrorBudget::invariant()));
    let capped = ErrorBudget {
        max_tier: PrecisionTier::F64,
        ..ErrorBudget::unconstrained()
    };
    assert!(!ladder.permits(iv, &capped));
}
