// MIT License
// Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>

//! The functions of `statistics.rs` against 256-bit values and against identities.
//!
//! `scripts/certify/statistics_oracles.py` writes `data/statistics.tsv`. Each row holds
//! the function, its arguments, the binary64 number `y` nearest to the exact result, and
//! the remainder `(exact - y) / ulp(y)`.

use rgsafemath_core as rg;

const TABLE: &str = include_str!("data/statistics.tsv");
const TWO_M63: f64 = f64::from_bits(0x3c00_0000_0000_0000);

/// The value of a function, and the error that its documentation states: a number of ulps
/// and an absolute part.
fn evaluate(function: &str, x: &[f64]) -> (f64, f64, f64) {
    match function {
        "ln_gamma" => (
            rg::ln_gamma_certified(x[0]),
            0.506,
            if x[0] < -2.0 { TWO_M63 } else { 0.0 },
        ),
        _ => panic!("no function for the row {function}"),
    }
}

fn number(field: &str) -> f64 {
    let hex = field.strip_prefix("0x").expect("0x number");
    f64::from_bits(u64::from_str_radix(hex, 16).expect("hex digits"))
}

fn ulp(y: f64) -> f64 {
    y.abs().next_up() - y.abs()
}

#[test]
fn values_stay_within_the_stated_errors() {
    let mut count = 0;
    let mut failures = Vec::new();
    for line in TABLE.lines() {
        let mut fields = line.split('\t');
        let function = fields.next().expect("function name");
        let numbers: Vec<f64> = fields.map(number).collect();
        let (x, &[y, remainder]) = numbers.split_last_chunk().expect("value and remainder");
        let (got, ulps, absolute) = evaluate(function, x);
        let error = ((got - y) / ulp(y) - remainder).abs();
        if error.is_nan() || error > ulps + absolute / ulp(y) {
            failures.push(format!("{function}{x:?}: {error:.4} ULP"));
        }
        count += 1;
    }
    assert!(count >= 200, "only {count} rows in the table");
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// Asserts that the terms of an identity sum to zero, up to `units` last places of the
/// largest term. A term has an error of half a last place of its own, or of one if it is
/// a product of rounded numbers.
#[track_caller]
fn assert_identity(terms: &[f64], units: f64, x: f64) {
    let size = terms.iter().fold(0.0_f64, |m, t| m.max(t.abs()));
    let sum = rg::sum2(terms);
    assert!(
        sum.abs() <= units * ulp(size),
        "x = {x:e}: sum {sum:e} of {terms:?}"
    );
}

/// Multiples of `2^-20`, so that `x + 1`, `x + 1/2` and `2 x` are exact.
fn arguments(lo: f64, hi: f64) -> impl Iterator<Item = f64> {
    const N: u32 = 500;
    let scale = f64::from(1 << 20);
    (0..=N).map(move |i| ((lo + (hi - lo) * f64::from(i) / f64::from(N)) * scale).round() / scale)
}

#[test]
fn ln_gamma_satisfies_the_recurrence() {
    for x in arguments(0.01, 60.0).chain(arguments(-30.3, -0.01)) {
        if x != x.round() {
            let (y, next) = (rg::ln_gamma_certified(x), rg::ln_gamma_certified(x + 1.0));
            assert_identity(&[next, -y, -rg::ln_certified(x.abs())], 2.0, x);
        }
    }
}

#[test]
fn ln_gamma_satisfies_the_duplication_formula() {
    let half_ln_pi = 0.5 * rg::ln_certified(core::f64::consts::PI);
    for x in arguments(0.01, 60.0) {
        let terms = [
            rg::ln_gamma_certified(x),
            rg::ln_gamma_certified(x + 0.5),
            -rg::ln_gamma_certified(2.0 * x),
            (2.0 * x - 1.0) * core::f64::consts::LN_2,
            -half_ln_pi,
        ];
        assert_identity(&terms, 3.0, x);
    }
}

#[test]
fn ln_gamma_satisfies_the_reflection_formula() {
    let ln_pi = rg::ln_certified(core::f64::consts::PI);
    for x in arguments(-30.3, 0.49) {
        if x != x.round() {
            let terms = [
                rg::ln_gamma_certified(x),
                rg::ln_gamma_certified(1.0 - x),
                rg::ln_certified(rg::sinpi_certified(x).abs()),
                -ln_pi,
            ];
            assert_identity(&terms, 3.0, x);
        }
    }
}

/// `Gamma(n + 1) = n!` and `Gamma(n + 1/2) = (2 n)! sqrt(pi) / (4^n n!)`. Every factorial
/// here is a binary64 number.
#[test]
fn ln_gamma_at_integers_and_half_integers() {
    let half_ln_pi = 0.5 * rg::ln_certified(core::f64::consts::PI);
    let mut factorials = vec![1.0_f64];
    for n in 1..=22 {
        factorials.push(factorials[n - 1] * n as f64);
    }
    for (n, &f) in factorials.iter().enumerate() {
        let x = n as f64 + 1.0;
        assert_identity(&[rg::ln_gamma_certified(x), -rg::ln_certified(f)], 1.0, x);
    }
    for n in 0..=11 {
        let x = n as f64 + 0.5;
        let quotient = factorials[2 * n] / (factorials[n] * f64::from(1 << (2 * n)));
        let terms = [
            rg::ln_gamma_certified(x),
            -rg::ln_certified(quotient),
            -half_ln_pi,
        ];
        assert_identity(&terms, 2.0, x);
    }
}

#[test]
fn ln_gamma_at_its_zeros_poles_and_limits() {
    for zero in [1.0, 2.0] {
        assert_eq!(rg::ln_gamma_certified(zero).to_bits(), 0);
    }
    let last = f64::from_bits(0x7f57_54d9_278b_51a7);
    assert!(rg::ln_gamma_certified(last) < f64::INFINITY);
    let infinite = [
        last.next_up(),
        f64::MAX,
        f64::INFINITY,
        f64::NEG_INFINITY,
        0.0,
        -0.0,
        -1.0,
        -2.0,
        -17.0,
        -18.0,
        -19.0,
        -1e9,
        -4_503_599_627_370_497.0,
        -1e300,
    ];
    for x in infinite {
        assert_eq!(rg::ln_gamma_certified(x), f64::INFINITY, "x = {x:e}");
    }
    assert!(rg::ln_gamma_certified(f64::NAN).is_nan());
}
