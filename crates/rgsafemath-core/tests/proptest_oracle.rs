// MIT License
// Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>

//! Property-based tests auditing `rgsafemath-core` against the zero-dependency
//! exact infinite-precision dyadic-rational oracle.

use proptest::prelude::*;
use rgsafemath_core::{
    Interval, OzakiMode, Sum2, dot_k, dot2, dot2_dekker, dot2_seq, exact_dot_f64, exact_fma_ro,
    exact_sum_f64, gamma, ozaki2_dot, ozaki2_gemm, sum_k, sum2, sum2_seq, two_prod, two_prod_fma,
    two_sum, unit_roundoff,
};

fn finite_normal() -> impl Strategy<Value = f64> {
    (-1.0e12_f64..1.0e12_f64).prop_filter("finite", |x| x.is_finite())
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(128))]

    #[test]
    fn two_sum_exact_against_oracle(a in finite_normal(), b in finite_normal()) {
        let (s, e) = two_sum(a, b);
        let exact = exact_sum_f64(&[a, b]);
        let exact_se = exact_sum_f64(&[s, e]);
        prop_assert_eq!(exact.to_bits(), exact_se.to_bits());
    }

    #[test]
    fn two_prod_fma_matches_dekker_on_normal_range(
        a in -1.0e100_f64..1.0e100_f64,
        b in -1.0e100_f64..1.0e100_f64,
    ) {
        let (pf, ef) = two_prod_fma(a, b);
        let (pd, ed) = two_prod(a, b);
        prop_assert_eq!(pf.to_bits(), pd.to_bits());
        prop_assert_eq!(ef.to_bits(), ed.to_bits());
    }

    #[test]
    fn exact_fma_ro_matches_ieee_mul_add(
        a in -1.0e100_f64..1.0e100_f64,
        b in -1.0e100_f64..1.0e100_f64,
        c in -1.0e100_f64..1.0e100_f64,
    ) {
        prop_assert_eq!(exact_fma_ro(a, b, c).to_bits(), a.mul_add(b, c).to_bits());
    }

    #[test]
    fn sum2_satisfies_oro_bound(vals in prop::collection::vec(finite_normal(), 1..128)) {
        let exact = exact_sum_f64(&vals);
        let got_simd = sum2(&vals);
        let got_seq = sum2_seq(&vals);
        let cond_sum: f64 = vals.iter().map(|x| x.abs()).sum();
        let g = gamma(vals.len());
        let bound = unit_roundoff() * exact.abs() + g * g * cond_sum + 4.0 * unit_roundoff() * exact.abs();
        prop_assert!((got_simd - exact).abs() <= bound, "simd err={} > {}", (got_simd - exact).abs(), bound);
        prop_assert!((got_seq - exact).abs() <= bound, "seq err={} > {}", (got_seq - exact).abs(), bound);
    }

    #[test]
    fn dot2_and_ozaki_satisfy_certified_bounds(
        len in 1usize..65,
        seed in any::<u64>(),
    ) {
        let mut x = Vec::with_capacity(len);
        let mut y = Vec::with_capacity(len);
        let mut s = seed.wrapping_add(0x9e37_79b9_7f4a_7c15);
        for _ in 0..len {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
            let a = (((s >> 11) as f64) / ((1u64 << 53) as f64) - 0.5) * 1.0e6;
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
            let b = (((s >> 11) as f64) / ((1u64 << 53) as f64) - 0.5) * 1.0e6;
            x.push(a);
            y.push(b);
        }
        let exact = exact_dot_f64(&x, &y);
        let d_simd = dot2(&x, &y);
        let d_seq = dot2_seq(&x, &y);
        let d_dek = dot2_dekker(&x, &y);
        let d_k3 = dot_k(&x, &y, 3);
        let (oz, bnd, _) = ozaki2_dot(&x, &y, OzakiMode::Certified);
        let iv = Interval::dot_enclosure(&x, &y);

        prop_assert!(iv.lo <= exact && exact <= iv.hi);
        prop_assert!((oz - exact).abs() <= bnd.unwrap());
        let abs_dot: f64 = x.iter().zip(&y).map(|(a, b)| a.abs() * b.abs()).sum();
        let g = gamma(2 * len);
        let oro_bound = 2.0 * unit_roundoff() * exact.abs() + g * g * abs_dot;
        prop_assert!((d_simd - exact).abs() <= oro_bound);
        prop_assert!((d_seq - exact).abs() <= oro_bound);
        prop_assert!((d_dek - exact).abs() <= oro_bound);
        prop_assert!((d_k3 - exact).abs() <= oro_bound);
    }

    #[test]
    fn sum2_merge_matches_single_pass(
        a in prop::collection::vec(-1.0e6_f64..1.0e6_f64, 0..64),
        b in prop::collection::vec(-1.0e6_f64..1.0e6_f64, 0..64),
    ) {
        let mut acc_a = Sum2::new();
        for &v in &a { acc_a.add(v); }
        let mut acc_b = Sum2::new();
        for &v in &b { acc_b.add(v); }
        acc_a.merge(acc_b);

        let mut all = a;
        all.extend_from_slice(&b);
        let exact = exact_sum_f64(&all);
        let abs_s: f64 = all.iter().map(|v| v.abs()).sum();
        let g = gamma(all.len().max(1));
        let bound = 4.0 * unit_roundoff() * exact.abs() + g * g * abs_s + f64::EPSILON;
        prop_assert!((acc_a.value() - exact).abs() <= bound);
    }
}

#[test]
fn ozaki2_gemm_nonfinite_propagation() {
    let a = [1.0, f64::NAN, 2.0, 3.0];
    let b = [1.0, 0.0, 0.0, 1.0];
    let g = ozaki2_gemm(&a, &b, 2, 2, 2, OzakiMode::Certified);
    assert!(g.value[0].is_nan());
    assert!(g.value[1].is_nan());
    assert_eq!(g.value[2], 2.0);
    assert_eq!(g.value[3], 3.0);
    assert!(g.abs_bound.as_ref().unwrap()[0].is_nan());
}

#[test]
fn sum_k_and_dot_k_edge_cases() {
    assert_eq!(sum_k(&[], 3), 0.0);
    assert_eq!(dot_k(&[], &[], 3), 0.0);
    let x = [1.0e30, 1.0e15, 2.0, -1.0e30, -1.0e15];
    let y = [1.0, 1.0, 3.0, 1.0, 1.0];
    assert_eq!(dot_k(&x, &y, 4), 6.0);
}
