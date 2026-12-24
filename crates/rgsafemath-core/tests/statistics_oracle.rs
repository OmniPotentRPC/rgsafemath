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
        "normal_sf" => (rg::normal_sf_certified(x[0]), 0.511, 0.0),
        "normal_pdf" => (rg::normal_pdf_certified(x[0]), 0.502, 0.0),
        "normal_isf" => (rg::normal_isf_certified(x[0]), 0.508, 0.0),
        "ln_beta" => (rg::ln_beta_certified(x[0], x[1]), LN_BETA_ULP, LN_BETA_ABS),
        "beta_inc_lo" => (
            rg::beta_inc_certified(x[0], x[1], x[2], x[3]).0,
            BETA_INC_ULP,
            BETA_INC_ABS,
        ),
        "beta_inc_hi" => (
            rg::beta_inc_certified(x[0], x[1], x[2], x[3]).1,
            BETA_INC_ULP,
            BETA_INC_ABS,
        ),
        "student_t_sf" => (rg::student_t_sf_certified(x[0], x[1]), STUDENT_SF_ULP, 0.0),
        "student_t_quantile" => (
            rg::student_t_quantile_certified(x[0], x[1]),
            STUDENT_QUANTILE_ULP,
            0.0,
        ),
        _ => panic!("no function for the row {function}"),
    }
}

// Largest errors on `data/statistics.tsv`, from
// `cargo +1.89.0 test -p rgsafemath-core --test statistics_oracle --release --
// values_stay_within_the_stated_errors`. The absolute part is the largest
// `|error|` on a result smaller than `1e-6`; it is added for every row.
const LN_BETA_ULP: f64 = f64::from_bits(0x3fdffe563456a17f);
const LN_BETA_ABS: f64 = f64::from_bits(0x3b836566479bd0fb);
const BETA_INC_ULP: f64 = f64::from_bits(0x4033b39adb4f70d3);
const BETA_INC_ABS: f64 = f64::from_bits(0x3b825950d9514e54);
const STUDENT_SF_ULP: f64 = f64::from_bits(0x3fe6987dcf87e930);
const STUDENT_QUANTILE_ULP: f64 = f64::from_bits(0x40178ffa06000000);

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
        let error = if !y.is_finite() {
            if got.is_nan() && y.is_nan() || got.to_bits() == y.to_bits() {
                0.0
            } else {
                f64::INFINITY
            }
        } else {
            ((got - y) / ulp(y) - remainder).abs()
        };
        let allowance = if y.is_finite() {
            ulps + absolute / ulp(y)
        } else {
            ulps
        };
        if error.is_nan() || error > allowance {
            if failures.len() < 8 {
                failures.push(format!("{function}{x:?}: {error:.6} ULP"));
            }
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

/// `exp(-a^2 / 2) exp(-b^2 / 2) = exp(-c^2 / 2)` for a right triangle with sides `a`, `b`
/// and `c`, whose lengths are binary64 numbers.
#[test]
fn normal_density_satisfies_the_functional_equation() {
    let density = rg::normal_pdf_certified;
    let triangles: [[f64; 3]; 8] = [
        [3.0, 4.0, 5.0],
        [5.0, 12.0, 13.0],
        [8.0, 15.0, 17.0],
        [7.0, 24.0, 25.0],
        [20.0, 21.0, 29.0],
        [12.0, 35.0, 37.0],
        [9.0, 40.0, 41.0],
        [28.0, 45.0, 53.0],
    ];
    for [a, b, c] in triangles {
        for scale in (0..12).map(|k| 1.0 / f64::from(1 << k)) {
            let product = density(a * scale) * density(b * scale);
            if product > 1e-300 {
                let other = density(c * scale) * density(0.0);
                assert!((product - other).abs() <= 3.0 * ulp(other), "{a} {b} {c}");
            }
        }
    }
}

/// Integral of the density over `[a, a + 1]`, by Romberg's extrapolation of trapezoidal
/// sums with up to 128 intervals.
fn integrated_density(a: f64) -> f64 {
    let mut row = vec![0.5 * (rg::normal_pdf_certified(a) + rg::normal_pdf_certified(a + 1.0))];
    for level in 1..8 {
        let n = 1 << level;
        let h = 1.0 / f64::from(n);
        let odd: Vec<f64> = (1..n)
            .step_by(2)
            .map(|i| rg::normal_pdf_certified(a + f64::from(i) * h))
            .collect();
        let mut next = vec![0.5 * row[0] + h * rg::sum2(&odd)];
        for (k, &coarse) in row.iter().enumerate() {
            let fine = next[k];
            next.push(fine + (fine - coarse) / (4.0_f64.powi(k as i32 + 1) - 1.0));
        }
        row = next;
    }
    row[row.len() - 1]
}

#[test]
fn normal_probabilities_are_integrals_of_the_density() {
    for i in -36..36 {
        let a = f64::from(i) * 0.25;
        // The difference of the smaller probabilities loses the fewest digits.
        let p = if a < 0.0 {
            rg::normal_cdf_certified(a + 1.0) - rg::normal_cdf_certified(a)
        } else {
            rg::normal_sf_certified(a) - rg::normal_sf_certified(a + 1.0)
        };
        let integral = integrated_density(a);
        assert!(
            (p - integral).abs() <= 1e-15 * integral,
            "a = {a}: {p:e} and {integral:e}"
        );
    }
}

#[test]
fn normal_functions_mirror_each_other() {
    for i in 0..=400 {
        let x = f64::from(i) * 0.1;
        let (below, above) = (rg::normal_cdf_certified(x), rg::normal_sf_certified(x));
        assert_eq!(below.to_bits(), rg::normal_sf_certified(-x).to_bits());
        assert_eq!(above.to_bits(), rg::normal_cdf_certified(-x).to_bits());
        assert!((below + above - 1.0).abs() <= f64::EPSILON, "x = {x}");
        assert_eq!(
            rg::normal_pdf_certified(x).to_bits(),
            rg::normal_pdf_certified(-x).to_bits()
        );
    }
}

/// The quantile of a tail probability gives the probability back, up to the change that the
/// last place of `x` makes: a relative one of `x^2 2^-53` in the far tail.
#[test]
fn normal_quantile_inverts_the_tail_probability() {
    for i in 1..=370 {
        let x = f64::from(i) * 0.1;
        let q = rg::normal_sf_certified(x);
        let back = rg::normal_isf_certified(q);
        let hazard = rg::normal_pdf_certified(x) / q;
        assert!(
            (back - x).abs() <= ulp(x) + ulp(q) / (q * hazard),
            "x = {x}: {back}"
        );
    }
}

#[test]
fn normal_functions_at_the_ends_of_their_domains() {
    assert_eq!(rg::normal_cdf_certified(0.0), 0.5);
    assert_eq!(rg::normal_cdf_certified(f64::NEG_INFINITY).to_bits(), 0);
    assert_eq!(rg::normal_cdf_certified(f64::INFINITY), 1.0);
    assert_eq!(rg::normal_pdf_certified(f64::INFINITY).to_bits(), 0);
    assert_eq!(rg::normal_quantile_certified(0.0), f64::NEG_INFINITY);
    assert_eq!(rg::normal_quantile_certified(1.0), f64::INFINITY);
    assert_eq!(rg::normal_quantile_certified(0.5).to_bits(), 0);
    assert_eq!(rg::normal_isf_certified(0.0), f64::INFINITY);
    assert_eq!(rg::normal_isf_certified(1.0), f64::NEG_INFINITY);
    assert_eq!(rg::normal_isf_certified(0.5).to_bits(), 0);
    for outside in [-5e-324, 1.0_f64.next_up(), f64::INFINITY, f64::NAN] {
        assert!(rg::normal_quantile_certified(outside).is_nan());
        assert!(rg::normal_isf_certified(outside).is_nan());
    }
    assert!(rg::normal_cdf_certified(f64::NAN).is_nan());
    assert!(rg::normal_pdf_certified(f64::NAN).is_nan());
}

/// `B(1/2, 1/2) = pi`, `B(a, 1) = 1 / a`, and `B(a, 1 - a) = pi / sin(pi a)`.
#[test]
fn ln_beta_has_its_closed_forms() {
    let ln_pi = rg::ln_certified(core::f64::consts::PI);
    assert_identity(&[rg::ln_beta_certified(0.5, 0.5), -ln_pi], 1.0, 0.5);
    for a in arguments(0.01, 60.0).chain([5e-324, 1e-300, 1e-20, 1e20, 1e300, f64::MAX]) {
        let expected = -rg::ln_certified(a);
        assert_eq!(rg::ln_beta_certified(a, 1.0), expected, "a = {a}");
    }
    for a in arguments(0.001, 0.5) {
        let sine = rg::ln_certified(rg::sinpi_certified(a));
        assert_identity(&[rg::ln_beta_certified(a, 1.0 - a), sine, -ln_pi], 2.0, a);
    }
}

/// `B(a + 1, b) = B(a, b) a / (a + b)`, and the same bits for `(b, a)`.
#[test]
fn ln_beta_satisfies_the_recurrence_and_the_symmetry() {
    for b in [0.125, 0.75, 1.5, 3.0, 7.5, 8.0, 20.25, 1000.0, 65536.0] {
        for a in arguments(0.01, 60.0) {
            let (y, next) = (
                rg::ln_beta_certified(a, b),
                rg::ln_beta_certified(a + 1.0, b),
            );
            let factor = rg::ln_certified(a / (a + b));
            assert_identity(&[next, -y, -factor], 3.0, a);
            assert_eq!(y.to_bits(), rg::ln_beta_certified(b, a).to_bits());
        }
    }
}

/// `(n + 1) C(n, k) B(k + 1, n - k + 1) = 1` for binomial coefficients that are binary64 numbers.
#[test]
fn ln_beta_at_integers_gives_the_binomial_coefficients() {
    let mut row = vec![1.0_f64];
    for n in 0..=56 {
        let ln_count = rg::ln_certified(f64::from(n) + 1.0);
        for (k, &c) in row.iter().enumerate() {
            let k = k as f64;
            let y = rg::ln_beta_certified(k + 1.0, f64::from(n) - k + 1.0);
            assert_identity(&[y, rg::ln_certified(c), ln_count], 2.0, k);
        }
        let inner = row.windows(2).map(|w| w[0] + w[1]);
        row = [1.0].into_iter().chain(inner).chain([1.0]).collect();
    }
}

/// `ln B(a, b) = ln Gamma(a) + ln Gamma(b) - ln Gamma(a + b)`, and `B(a, b) b^a` tends to
/// `Gamma(a)` as `b` grows.
#[test]
fn ln_beta_agrees_with_the_gamma_function() {
    for a in arguments(0.01, 60.0) {
        for b in [0.5, 2.5, 7.0, 9.0, 40.0, 1024.0] {
            let terms = [
                rg::ln_beta_certified(a, b),
                -rg::ln_gamma_certified(a),
                -rg::ln_gamma_certified(b),
                rg::ln_gamma_certified(a + b),
            ];
            assert_identity(&terms, 3.0, a);
        }
        for b in [1e100, 1e300, f64::MAX] {
            let terms = [
                rg::ln_beta_certified(a, b),
                -rg::ln_gamma_certified(a),
                a * rg::ln_certified(b),
            ];
            assert_identity(&terms, 3.0, a);
        }
    }
}

#[test]
fn ln_beta_at_the_ends_of_its_domain() {
    let f = rg::ln_beta_certified;
    assert_eq!(f(1.0, 1.0).to_bits(), 0);
    for (a, b, expected) in [
        (0.0, 3.0, f64::INFINITY),
        (0.0, 0.0, f64::INFINITY),
        (0.0, f64::INFINITY, f64::INFINITY),
        (3.0, f64::INFINITY, f64::NEG_INFINITY),
        (f64::INFINITY, f64::INFINITY, f64::NEG_INFINITY),
        (f64::MAX, f64::MAX, f64::NEG_INFINITY),
    ] {
        assert_eq!(f(a, b), expected, "{a} {b}");
        assert_eq!(f(b, a), expected, "{b} {a}");
    }
    for (a, b) in [
        (-1.0, 2.0),
        (-5e-324, 1.0),
        (f64::NAN, 1.0),
        (f64::NAN, f64::NAN),
    ] {
        assert!(f(a, b).is_nan() && f(b, a).is_nan(), "{a} {b}");
    }
}

/// `I_x(1, 1) = x`, `I_x(a, 1) = x^a`, and equal parameters at 1/2 split in half.
#[test]
fn beta_inc_has_its_closed_forms() {
    let (lo, hi) = rg::beta_inc_certified(1.0, 1.0, 0.3, 0.7);
    assert_eq!(lo.to_bits(), 0.3_f64.to_bits());
    assert_eq!(hi.to_bits(), 0.7_f64.to_bits());
    let (lo, hi) = rg::beta_inc_certified(3.0, 1.0, 0.5, 0.5);
    assert_eq!(lo.to_bits(), 0.125_f64.to_bits());
    assert_eq!(hi.to_bits(), 0.875_f64.to_bits());
    let (lo, hi) = rg::beta_inc_certified(1.0, 3.0, 0.5, 0.5);
    assert_eq!(hi.to_bits(), 0.125_f64.to_bits());
    assert_eq!(lo.to_bits(), 0.875_f64.to_bits());
    for a in [0.5, 1.5, 3.0, 8.0, 40.0, 1000.0] {
        let (lo, hi) = rg::beta_inc_certified(a, a, 0.5, 0.5);
        assert_eq!(lo.to_bits(), 0.5_f64.to_bits(), "a = {a}");
        assert_eq!(hi.to_bits(), 0.5_f64.to_bits(), "a = {a}");
    }
}

/// Swapping `(a, x)` with `(b, y)` swaps the tails, and the two tails sum to one.
#[test]
fn beta_inc_tails_are_complements() {
    for (a, b, x) in [
        (0.5, 2.5, 0.2),
        (2.0, 5.0, 0.4),
        (12.0, 18.0, 0.3),
        (0.25, 0.75, 0.1),
    ] {
        let y = 1.0 - x;
        let (lo, hi) = rg::beta_inc_certified(a, b, x, y);
        let (lo2, hi2) = rg::beta_inc_certified(b, a, y, x);
        assert_eq!(lo.to_bits(), hi2.to_bits(), "{a} {b} {x}");
        assert_eq!(hi.to_bits(), lo2.to_bits(), "{a} {b} {x}");
        assert_identity(&[lo, hi, -1.0], 1.0, x);
    }
}

/// `x` may round to 1 while `y = 1 - x` is still exact. `I_x(a, 1) = x^a` uses that `y`.
#[test]
fn beta_inc_uses_the_callers_complement() {
    let y = f64::from_bits(0x3c90_0000_0000_0000); // 2^-54
    let (lo, hi) = rg::beta_inc_certified(100.0, 1.0, 1.0, y);
    let ln_x = rg::ln1p_certified(-y);
    let expected = rg::exp_certified(100.0 * ln_x);
    assert_eq!(lo, expected);
    assert_identity(&[lo, hi, -1.0], 1.0, y);
}

/// Cauchy (`nu = 1`), `nu = 2` and `nu = 4` have elementary tails.
#[test]
fn student_t_matches_the_closed_forms() {
    for t in arguments(0.0, 8.0).chain([1e-6, 1.0, 2.0_f64.sqrt(), 10.0, 100.0]) {
        let sf = rg::student_t_sf_certified(t, 1.0);
        let cauchy = rg::half_minus_atan_over_pi(t);
        assert_identity(&[sf, -cauchy], 2.0, t);
        assert_eq!(
            rg::student_t_cdf_certified(-t, 1.0).to_bits(),
            sf.to_bits(),
            "t = {t}"
        );
        let root = (t * t + 2.0).sqrt();
        let nu2 = 1.0 / (root * (root + t));
        assert_identity(&[rg::student_t_sf_certified(t, 2.0), -nu2], 4.0, t);
    }
}

/// Nearest binary64 values of `I_x(a, b)` and of its complement, from 256-bit `mpmath`.
#[test]
fn beta_inc_matches_the_reference_values() {
    // python3 with mpmath.mp.prec = 256 and betainc(..., regularized=True).
    let rows = [
        (0.5, 1.5, 0.2, 0x3fe1_9815_edec_7cec, 0x3fdc_cfd4_2427_062a),
        (2.5, 3.5, 0.4, 0x3fdf_2970_32b8_f5ac, 0x3fe0_6b47_e6a3_852a),
        (0.3, 0.7, 0.8, 0x3feb_efe6_1a09_6b41, 0x3fc0_4067_97da_52fb),
        (8.0, 8.0, 0.3, 0x3fa9_9b3e_5fd7_7ab2, 0x3fee_664c_1a02_8854),
        (
            20.0,
            2.0,
            0.85,
            0x3fc3_d84a_0cd5_233e,
            0x3feb_09ed_7cca_b730,
        ),
        (
            100.0,
            100.0,
            0.4,
            0x3f61_b20c_23af_bc20,
            0x3fef_ee4d_f3dc_5044,
        ),
        (1e-6, 2.5, 0.5, 0x3fef_ffff_c36c_9093, 0x3e7e_49b7_b690_31a0),
        (5.0, 0.25, 0.9, 0x3fc4_11b3_6d8b_eba1, 0x3fea_fb93_249d_0518),
        (0.5, 0.5, 0.01, 0x3fb0_5322_eb66_7bed, 0x3fed_f59b_a293_3082),
        (
            12.0,
            18.0,
            0.3,
            0x3fc0_8f8f_56aa_3d5e,
            0x3feb_dc1c_2a55_70a7,
        ),
    ];
    let mut failures = Vec::new();
    for (a, b, x, lo_bits, hi_bits) in rows {
        let y = 1.0 - x;
        let (lo, hi) = rg::beta_inc_certified(a, b, x, y);
        let lo_ref = f64::from_bits(lo_bits);
        let hi_ref = f64::from_bits(hi_bits);
        let lo_err = if lo_ref == 0.0 {
            if lo == 0.0 { 0.0 } else { f64::INFINITY }
        } else {
            ((lo - lo_ref) / ulp(lo_ref)).abs()
        };
        let hi_err = if hi_ref == 0.0 {
            if hi == 0.0 { 0.0 } else { f64::INFINITY }
        } else {
            ((hi - hi_ref) / ulp(hi_ref)).abs()
        };
        // The computed tail is the one that has to meet the reference. Its complement
        // is `1 - p`, which can sit two units away from an independently rounded tail.
        if lo_err > 1.0 && hi_err > 1.0 {
            failures.push(format!("{a} {b} {x}: lower {lo_err} upper {hi_err}"));
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// Nearest binary64 upper tails of the Student t law, from 256-bit `mpmath`.
#[test]
fn student_t_matches_the_reference_values() {
    let rows = [
        (0.1, 1.0, 0x3fdd_f835_890b_f95b),
        (1.0, 1.0, 0x3fd0_0000_0000_0000),
        (10.0, 1.0, 0x3fa0_3e53_b7a0_3527),
        (0.5, 2.0, 0x3fd5_5555_5555_5555),
        (2.0, 2.0, 0x3fb7_7d0a_3fcf_4f08),
        (0.1, 4.0, 0x3fdd_9ae0_6c11_39ff),
        (1.0, 4.0, 0x3fc7_edfe_518c_e636),
        (5.0, 4.0, 0x3f6e_ae4a_08d8_c749),
        (1.0, 0.5, 0x3fd3_4593_93ab_ab17),
        (2.0, 3.5, 0x3fb0_254e_9e9d_59e9),
        (1.5, 7.5, 0x3fb6_5561_1c3a_677f),
        (2.0, 30.0, 0x3f9b_f7d0_5b51_2c69),
        (10.0, 30.0, 0x3db9_2718_0b00_a0db),
    ];
    let mut failures = Vec::new();
    for (t, nu, bits) in rows {
        let got = rg::student_t_sf_certified(t, nu);
        let reference = f64::from_bits(bits);
        let err = ((got - reference) / ulp(reference)).abs();
        if err > 1.0 {
            failures.push(format!("t = {t}, nu = {nu}: {err} ULP, got {got:e}"));
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// The quantile inverts the closed forms at a probability whose deviate is known.
#[test]
fn student_t_quantile_inverts_the_closed_forms() {
    assert_eq!(
        rg::student_t_quantile_certified(0.75, 1.0).to_bits(),
        1.0_f64.to_bits()
    );
    assert_eq!(
        rg::student_t_quantile_certified(0.25, 1.0).to_bits(),
        (-1.0_f64).to_bits()
    );
    let s = 0.5;
    let closed = s * (2.0_f64 / (1.0 - s * s)).sqrt();
    let got = rg::student_t_quantile_certified(0.75, 2.0);
    assert_identity(&[got, -closed], 2.0, 0.75);
    let sf = rg::student_t_sf_certified(got, 2.0);
    assert_identity(&[sf, -0.25], 2.0, got);
}

/// At a fixed positive deviate the Student distribution moves toward the normal one as
/// `nu` grows, and the gap shrinks.
#[test]
fn student_t_approaches_the_normal_law() {
    let t = 1.25;
    let normal = rg::normal_cdf_certified(t);
    let mut previous = f64::INFINITY;
    for nu in [20.0, 200.0, 2_000.0, 20_000.0] {
        let gap = (rg::student_t_cdf_certified(t, nu) - normal).abs();
        assert!(gap < previous, "nu = {nu}: gap {gap} previous {previous}");
        previous = gap;
    }
}

#[test]
fn student_t_at_the_ends_of_its_domain() {
    assert_eq!(
        rg::student_t_sf_certified(0.0, 3.5).to_bits(),
        0.5_f64.to_bits()
    );
    assert_eq!(
        rg::student_t_cdf_certified(0.0, 3.5).to_bits(),
        0.5_f64.to_bits()
    );
    assert_eq!(rg::student_t_quantile_certified(0.5, 7.0).to_bits(), 0);
    assert_eq!(rg::student_t_sf_certified(f64::INFINITY, 2.0).to_bits(), 0);
    assert_eq!(rg::student_t_sf_certified(f64::NEG_INFINITY, 2.0), 1.0);
    assert_eq!(
        rg::student_t_quantile_certified(0.0, 4.0),
        f64::NEG_INFINITY
    );
    assert_eq!(rg::student_t_quantile_certified(1.0, 4.0), f64::INFINITY);
    assert!(rg::student_t_sf_certified(1.0, 0.0).is_nan());
    assert!(rg::student_t_sf_certified(1.0, -2.0).is_nan());
    assert!(rg::student_t_cdf_certified(f64::NAN, 3.0).is_nan());
    assert!(rg::student_t_quantile_certified(1.1, 3.0).is_nan());
    assert!(rg::student_t_quantile_certified(0.2, f64::NAN).is_nan());
    let (lo, hi) = rg::beta_inc_certified(-1.0, 2.0, 0.3, 0.7);
    assert!(lo.is_nan() && hi.is_nan());
    let (lo, hi) = rg::beta_inc_certified(1.0, 2.0, 1.5, -0.5);
    assert!(lo.is_nan() && hi.is_nan());
}
