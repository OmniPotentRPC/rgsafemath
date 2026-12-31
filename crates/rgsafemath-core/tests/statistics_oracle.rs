// MIT License
// Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>

//! `statistics.rs`, `pow` and `hypot` against 256-bit values, and against identities.
//!
//! `scripts/certify/statistics_oracles.py` writes `data/statistics.tsv`. Each row holds
//! the function, its arguments, the binary64 number `y` nearest to the exact result, and
//! the remainder `(exact - y) / ulp(y)`.

use rgsafemath_core as rg;

const TABLE: &str = include_str!("data/statistics.tsv");
const TWO_M63: f64 = f64::from_bits(0x3c00_0000_0000_0000);
const TWO_M70: f64 = f64::from_bits(0x3b90_0000_0000_0000);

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
        "ln_beta" => (rg::ln_beta_certified(x[0], x[1]), 0.501, TWO_M70),
        "beta_inc_lower" => (rg::beta_inc_certified(x[0], x[1], x[2], x[3]).0, 0.501, 0.0),
        "beta_inc_upper" => (rg::beta_inc_certified(x[0], x[1], x[2], x[3]).1, 0.501, 0.0),
        "beta_quantile_x" => (
            rg::beta_quantile_certified(x[0], x[1], x[2], x[3]).0,
            0.501,
            0.0,
        ),
        "beta_quantile_y" => (
            rg::beta_quantile_certified(x[0], x[1], x[2], x[3]).1,
            0.501,
            0.0,
        ),
        "gamma_inc_lower" => (rg::gamma_inc_certified(x[0], x[1]).0, 0.502, 0.0),
        "gamma_inc_upper" => (rg::gamma_inc_certified(x[0], x[1]).1, 0.502, 0.0),
        "student_t_sf" => (rg::student_t_sf_certified(x[0], x[1]), 0.501, 0.0),
        "student_t_quantile" => (rg::student_t_quantile_certified(x[0], x[1]), 0.502, 0.0),
        "pow" => (rg::pow_certified(x[0], x[1]), 0.501, 0.0),
        "hypot" => (rg::hypot_certified(x[0], x[1]), 0.501, 0.0),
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
        let error = if !y.is_finite() {
            if got.is_nan() && y.is_nan() || got.to_bits() == y.to_bits() {
                0.0
            } else {
                f64::INFINITY
            }
        } else if y == 0.0 && got.is_sign_negative() != y.is_sign_negative() {
            f64::INFINITY
        } else {
            ((got - y) / ulp(y) - remainder).abs()
        };
        let allowance = if y.is_finite() {
            ulps + absolute / ulp(y)
        } else {
            ulps
        };
        if (error.is_nan() || error > allowance) && failures.len() < 8 {
            failures.push(format!("{function}{x:?}: {error:.6} ULP"));
        }
        count += 1;
    }
    assert!(count >= 3000, "only {count} rows in the table");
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
    // For tiny subnormal a <= b, B(a, b) = (a + b) / (a * b) * (1 + O(a * b)),
    // so ln B(a, a) = ln(2) - ln(a) with no reciprocal overflow on 1 / b.
    let min_sub = f64::from_bits(1);
    let got_min = f(min_sub, min_sub);
    let want_min = 1075.0 * core::f64::consts::LN_2;
    assert!(
        (got_min - want_min).abs() <= ulp(want_min),
        "ln_beta(min_sub, min_sub) = {got_min}, want {want_min}"
    );
    let a_sub = f64::from_bits(3);
    let b_sub = f64::from_bits(5);
    let got_pair = f(a_sub, b_sub);
    let want_pair = rg::ln_certified(8.0 / 5.0) - rg::ln_certified(a_sub);
    assert!(
        (got_pair - want_pair).abs() <= 2.0 * ulp(want_pair),
        "ln_beta(3*min_sub, 5*min_sub) = {got_pair}, want {want_pair}"
    );
    assert_eq!(got_pair.to_bits(), f(b_sub, a_sub).to_bits());
}

/// Parameters on every branch of the algorithms for the beta distribution.
const BETA_PARAMETERS: [f64; 10] = [0.01, 0.5, 2.25, 7.5, 8.0, 11.5, 40.25, 300.5, 5000.5, 1e6];

/// Values of `I_x(a, b)` on every branch of the algorithm: the two parameters, and `x` as a
/// ratio to the mean `a / (a + b)`.
fn beta_inc_arguments() -> impl Iterator<Item = [f64; 3]> {
    BETA_PARAMETERS.into_iter().flat_map(|a| {
        BETA_PARAMETERS.into_iter().flat_map(move |b| {
            [0.5, 0.9, 1.0, 1.1, 2.0]
                .into_iter()
                .map(move |ratio| [a, b, a / (a + b) * ratio])
                .filter(|&[_, _, x]| x < 1.0)
        })
    })
}

/// `I_x(k, n - k + 1)` is the probability of `k` or more successes in `n` trials. For `x = 1 / d`
/// it is an integer divided by `d^n`, here a binary64 number, which a value with a small error
/// before its rounding has to give exactly. So are the powers `I_{1/2}(n, 1) = 2^-n`.
#[test]
fn beta_inc_gives_the_binomial_probabilities() {
    for (d, trials) in [(2_u64, 53), (4, 26), (8, 17)] {
        let x = 1.0 / d as f64;
        let mut binomials = vec![1_u64];
        for n in 1..=trials {
            let inner = binomials.windows(2).map(|w| w[0] + w[1]);
            binomials = [1].into_iter().chain(inner).chain([1]).collect();
            let total = d.pow(n);
            let mut count = 0;
            for k in (1..=n).rev() {
                count += binomials[k as usize] * (d - 1).pow(n - k);
                let (a, b) = (f64::from(k), f64::from(n - k + 1));
                let lower = count as f64 / total as f64;
                let upper = (total - count) as f64 / total as f64;
                let got = rg::beta_inc_certified(a, b, x, 1.0 - x);
                assert_eq!(got, (lower, upper), "x = {x}, n = {n}, k = {k}");
            }
        }
    }
    let mut power = 1.0;
    for n in 1..=1074 {
        power *= 0.5;
        let (lower, _) = rg::beta_inc_certified(f64::from(n), 1.0, 0.5, 0.5);
        assert_eq!(lower, power, "n = {n}");
    }
}

/// `I_x(1/2, 1) = sqrt(x)`, and `I_x(1/2, 1/2) = 2 asin(sqrt(x)) / pi`.
#[test]
fn beta_inc_has_its_closed_forms() {
    for x in arguments(0.001, 0.999).chain([5e-324, 1e-300, 1e-17]) {
        let (lower, _) = rg::beta_inc_certified(0.5, 1.0, x, 1.0 - x);
        assert_identity(&[lower, -x.sqrt()], 1.0, x);
        let (_, upper) = rg::beta_inc_certified(1.0, 0.5, 1.0 - x, x);
        assert_identity(&[upper, -x.sqrt()], 1.0, x);
    }
    let third = 1.0 / 3.0;
    assert_eq!(
        rg::beta_inc_certified(0.5, 0.5, 0.25, 0.75),
        (third, 2.0 / 3.0)
    );
    for a in [1e-300, 0.01, 0.5, 3.0, 11.0, 40.0, 1e3, 1e8, 1e100, 1e270] {
        assert_eq!(
            rg::beta_inc_certified(a, a, 0.5, 0.5),
            (0.5, 0.5),
            "a = {a}"
        );
    }
}

/// `I_x(a, b) - I_x(a + 1, b) = x^a y^b / (a B(a, b))`, on both sides of each branch limit.
///
/// The right side is an exponential of a sum. An error of five units in its rounding, relative
/// to the size of the terms, covers the products and the additions.
#[test]
fn beta_inc_satisfies_the_recurrence() {
    for [a, b, x] in beta_inc_arguments() {
        let y = 1.0 - x;
        // The smaller one of x and y is exact.
        let (ln_x, ln_y) = if x <= 0.5 {
            (rg::ln_certified(x), rg::ln1p_certified(-x))
        } else {
            (rg::ln1p_certified(-y), rg::ln_certified(y))
        };
        let terms = [
            a * ln_x,
            b * ln_y,
            -rg::ln_beta_certified(a, b),
            -rg::ln_certified(a),
        ];
        let step = rg::exp_certified(rg::sum2(&terms));
        let size: f64 = terms.iter().map(|t| t.abs()).sum();
        let (lower, upper) = rg::beta_inc_certified(a, b, x, y);
        let (next_lower, next_upper) = rg::beta_inc_certified(a + 1.0, b, x, y);
        for (large, small) in [(lower, next_lower), (next_upper, upper)] {
            let error = rg::sum2(&[large, -small, -step]);
            let allowance = 1.01 * ulp(large) + (2.5 * size + 1.0) * f64::EPSILON * step;
            assert!(
                error.abs() <= allowance,
                "{a} {b} {x}: {error:e} of {large:e}"
            );
        }
    }
}

/// `(b, a, y, x)` gives the same bits in the other order, and the two tails sum to one.
#[test]
fn beta_inc_tails_change_places_and_sum_to_one() {
    for [a, b, x] in beta_inc_arguments() {
        let y = 1.0 - x;
        let (lower, upper) = rg::beta_inc_certified(a, b, x, y);
        assert_eq!(
            rg::beta_inc_certified(b, a, y, x),
            (upper, lower),
            "{a} {b} {x}"
        );
        assert_identity(&[lower, upper, -1.0], 1.02, x);
    }
}

/// With `x` rounded to 1 the caller's `y` holds the digits: `1 - I_x(3, 1) = 3 y - 3 y^2 + y^3`
/// and `1 - I_x(2, 1/2) = (3 - y) sqrt(y) / 2`.
#[test]
fn beta_inc_uses_a_small_complement_of_the_caller() {
    let y = f64::from_bits(0x3c30_0000_0000_0000); // 2^-60
    assert_eq!(rg::beta_inc_certified(3.0, 1.0, 1.0, y), (1.0, 3.0 * y));
    let upper = 1.5 * y.sqrt();
    assert_eq!(
        rg::beta_inc_certified(2.0, 0.5, 1.0, y),
        (1.0 - upper, upper)
    );
    assert_eq!(
        rg::beta_inc_certified(0.5, 2.0, y, 1.0),
        (upper, 1.0 - upper)
    );
}

/// `1 - I_x(a, 1) = 1 - x^a` tends to `-a ln(x)`. For two tiny parameters `I_x(a, b)` tends to
/// `b / (a + b)`.
#[test]
fn beta_inc_for_tiny_parameters() {
    let f = rg::beta_inc_certified;
    let scales = [-1022, -1000, -901, -900, -899, -600, -300].map(|k| 2.0_f64.powi(k));
    for a in scales.into_iter().chain([5e-324, 1e-320, 1e-310]) {
        let small = a * core::f64::consts::LN_2;
        assert_eq!(f(a, 1.0, 0.5, 0.5), (1.0, small), "a = {a:e}");
        assert_eq!(f(1.0, a, 0.5, 0.5), (small, 1.0), "a = {a:e}");
        for x in [1e-300, 0.25, 0.5] {
            assert_eq!(f(a, a, x, 1.0 - x), (0.5, 0.5), "a = {a:e}");
            assert_eq!(f(a, 3.0 * a, x, 1.0 - x), (0.75, 0.25), "a = {a:e}");
        }
    }
    for (k, l) in [(-1000, -400), (-1000, -700), (-901, -899), (-1022, -600)] {
        let (a, b) = (2.0_f64.powi(k), 2.0_f64.powi(l));
        let ratio = 2.0_f64.powi(k - l);
        let expected = (1.0 / (1.0 + ratio), ratio / (1.0 + ratio));
        assert_eq!(f(a, b, 0.25, 0.75), expected, "2^{k} 2^{l}");
    }
}

#[test]
fn beta_inc_at_the_ends_of_its_domain() {
    let f = rg::beta_inc_certified;
    for (a, b) in [(2.5, 0.5), (1e-300, 1e200), (1e8, 1e8)] {
        assert_eq!(f(a, b, 0.0, 1.0), (0.0, 1.0), "{a} {b}");
        assert_eq!(f(a, b, 1.0, 0.0), (1.0, 0.0), "{a} {b}");
    }
    for (a, b, x, y) in [
        (0.0, 1.0, 0.5, 0.5),
        (-1.0, 2.0, 0.3, 0.7),
        (2.0, f64::NAN, 0.3, 0.7),
        (f64::INFINITY, 1.0, 0.5, 0.5),
        (1e290, 1.0, 0.5, 0.5),
        (1.0, 2.0, 1.5, -0.5),
        (1.0, 2.0, 0.5, 0.25),
        (1.0, 2.0, f64::NAN, 0.5),
    ] {
        let (lower, upper) = f(a, b, x, y);
        assert!(lower.is_nan() && upper.is_nan(), "{a} {b} {x} {y}");
    }
}

/// `I_x(n, 1) = x^n`, where the powers and their complements are binary64 numbers. The median
/// for `a = b` is 1/2, and `I_x(1/2, 1/2) = p` at `x = sin^2(pi p / 2)`.
#[test]
fn beta_quantile_has_its_closed_forms() {
    let f = rg::beta_quantile_certified;
    for i in 1..1024 {
        let x = f64::from(i) / 1024.0;
        let mut p = 1.0;
        for n in [1.0, 2.0, 3.0, 4.0, 5.0] {
            p *= x;
            assert_eq!(f(n, 1.0, p, 1.0 - p), (x, 1.0 - x), "n = {n}");
            assert_eq!(f(1.0, n, 1.0 - p, p), (1.0 - x, x), "n = {n}");
        }
    }
    for a in [
        5e-324, 1e-300, 1e-90, 0.01, 1.0, 11.0, 1e3, 1e8, 1e18, 1e19, 1e270,
    ] {
        assert_eq!(f(a, a, 0.5, 0.5), (0.5, 0.5), "a = {a}");
    }
    for p in arguments(0.001, 0.999).chain([1e-150, 1e-17]) {
        let (x, y) = f(0.5, 0.5, p, 1.0 - p);
        let (sine, cosine) = (rg::sinpi_certified(0.5 * p), rg::cospi_certified(0.5 * p));
        assert_identity(&[x, -sine * sine], 2.5, p);
        assert_identity(&[y, -cosine * cosine], 2.5, p);
    }
}

/// `(b, a, q, p)` gives the same bits in the other order, and the two parts sum to one.
#[test]
fn beta_quantile_parts_change_places_and_sum_to_one() {
    for a in BETA_PARAMETERS {
        for b in BETA_PARAMETERS {
            for p in [1e-300, 1e-20, 0.01, 0.25, 0.49, 0.75, 0.999] {
                let q = 1.0 - p;
                let (x, y) = rg::beta_quantile_certified(a, b, p, q);
                let mirrored = rg::beta_quantile_certified(b, a, q, p);
                assert_eq!(mirrored, (y, x), "{a} {b} {p}");
                assert_identity(&[x, y, -1.0], 1.02, p);
            }
        }
    }
}

/// The exact quantile lies between the neighbours of the result, so `p` lies between their
/// probabilities, up to the last place in which these are rounded.
#[test]
fn beta_quantile_inverts_the_probability() {
    let small = (0..300).step_by(7).map(|k| 10.0_f64.powi(-k) * 0.3);
    let probabilities: Vec<f64> = arguments(0.01, 0.5).step_by(10).chain(small).collect();
    for a in BETA_PARAMETERS {
        for b in BETA_PARAMETERS {
            for &p in &probabilities {
                let (x, y) = rg::beta_quantile_certified(a, b, p, 1.0 - p);
                // The smaller part is the exact one. Below 0 the probability is 0.
                let lower = |part: f64| {
                    if part < 0.0 {
                        0.0
                    } else if x <= y {
                        rg::beta_inc_certified(a, b, part, 1.0 - part).0
                    } else {
                        rg::beta_inc_certified(a, b, 1.0 - part, part).0
                    }
                };
                let (below, above) = if x <= y {
                    (lower(x.next_down()), lower(x.next_up()))
                } else {
                    (lower(y.next_up()), lower(y.next_down()))
                };
                assert!(
                    below <= p.next_up() && above >= p.next_down(),
                    "{a} {b} {p:e}: ({x:e}, {y:e}) with {below:e} and {above:e}"
                );
            }
        }
    }
}

/// `x = nu / (nu + t^2)` for the parameters `nu / 2` and `1/2` and the probability `2 p` of both
/// tails of Student's t distribution.
#[test]
fn beta_quantile_gives_the_quantile_of_student_t() {
    let small = (1..290).step_by(7).map(|k| 10.0_f64.powi(-k));
    let probabilities: Vec<f64> = arguments(0.01, 0.49).chain(small).collect();
    for nu in [2.0, 2.9, 3.0, 7.5, 30.0, 1e3, 1e9] {
        for &p in &probabilities {
            let (x, y) = rg::beta_quantile_certified(0.5 * nu, 0.5, 2.0 * p, 1.0 - 2.0 * p);
            let t = rg::student_t_quantile_certified(p, nu);
            assert_identity(&[t, (nu * (y / x)).sqrt()], 3.1, p);
        }
    }
}

/// With `p` rounded to 1 the caller's `q` holds the digits: `1 - x = q^(1 / b)` for `a = 1`.
#[test]
fn beta_quantile_uses_a_small_complement_of_the_caller() {
    let f = rg::beta_quantile_certified;
    for k in [40, 60, 200, 510] {
        let y = 2.0_f64.powi(-k);
        assert_eq!(f(1.0, 2.0, 1.0, y * y), (1.0 - y, y), "k = {k}");
        assert_eq!(f(2.0, 1.0, y * y, 1.0), (y, 1.0 - y), "k = {k}");
    }
}

/// `ln(x / y) = (p (a + b) - b) / (a b)` for two tiny parameters, and `x = 1 - exp(-p / b)` for
/// `a = 1` and a tiny `b`.
#[test]
fn beta_quantile_for_tiny_parameters() {
    let f = rg::beta_quantile_certified;
    // The parts with x / y = e
    let (x, y) = (0.731_058_578_630_004_9, 0.268_941_421_369_995_1);
    for k in [-70, -100, -200, -299, -300, -301, -400, -500] {
        let a = 2.0_f64.powi(k);
        assert_eq!(f(a, a * a, a, 1.0), (x, y), "a = 2^{k}");
        assert_eq!(f(a * a, a, 1.0, a), (y, x), "a = 2^{k}");
        assert_eq!(f(a, a, 0.3, 0.7), (0.0, 1.0), "a = 2^{k}");
        assert_eq!(f(a, a, 0.7, 0.3), (1.0, 0.0), "a = 2^{k}");
    }
    for k in [-1000, -901, -900, -899, -300] {
        let b = 2.0_f64.powi(k);
        for c in [0.25, 1.0, 40.0] {
            let (x, y) = f(1.0, b, b * c, 1.0);
            assert_identity(&[x, rg::expm1_certified(-c)], 1.02, c);
            assert_identity(&[y, -rg::exp_certified(-c)], 1.02, c);
        }
    }
}

/// The standard deviation is `2^-51.5` for `a = b = 2^100`, and the distribution is normal to
/// more digits than a binary64 number has. `1 - x = -ln(p) / a` for a huge `a` and `b = 1`.
#[test]
fn beta_quantile_for_huge_parameters() {
    let f = rg::beta_quantile_certified;
    let (a, deviation) = (
        2.0_f64.powi(100),
        2.0_f64.powi(-51) * core::f64::consts::FRAC_1_SQRT_2,
    );
    let huge = 2.0_f64.powi(900);
    for p in arguments(0.001, 0.999).chain([1e-300, 1e-17]) {
        let q = 1.0 - p;
        let (x, y) = f(a, a, p, q);
        let distance = deviation * rg::normal_quantile_certified(p);
        assert_identity(&[x, -0.5, -distance], 1.02, p);
        assert_identity(&[y, -0.5, distance], 1.02, p);
        assert_eq!(f(huge, huge, p, q), (0.5, 0.5), "p = {p}");
        let (x, y) = f(huge, 1.0, p, q);
        assert_eq!(x, 1.0, "p = {p}");
        assert_identity(&[huge * y, rg::ln_certified(p)], 1.02, p);
    }
}

#[test]
fn beta_quantile_at_the_ends_of_its_domain() {
    let f = rg::beta_quantile_certified;
    for (a, b) in [
        (2.5, 0.5),
        (5e-324, 5e-324),
        (1e-300, 1e200),
        (1e8, 1e8),
        (1e270, 1e270),
    ] {
        assert_eq!(f(a, b, 0.0, 1.0), (0.0, 1.0), "{a} {b}");
        assert_eq!(f(a, b, 1.0, 0.0), (1.0, 0.0), "{a} {b}");
    }
    for (a, b, p, q) in [
        (0.0, 1.0, 0.5, 0.5),
        (-1.0, 2.0, 0.3, 0.7),
        (2.0, f64::NAN, 0.3, 0.7),
        (f64::INFINITY, 1.0, 0.5, 0.5),
        (1e290, 1.0, 0.5, 0.5),
        (1.0, 2.0, 1.5, -0.5),
        (1.0, 2.0, 0.5, 0.25),
        (1.0, 2.0, f64::NAN, 0.5),
    ] {
        let (x, y) = f(a, b, p, q);
        assert!(x.is_nan() && y.is_nan(), "{a} {b} {p} {q}");
    }
}

/// `Q(1, x) = exp(-x)`, `Q(2, x) = (1 + x) exp(-x)`, and `Q(1/2, t^2) = erfc(t)`. The squares
/// here are exact.
#[test]
fn gamma_inc_has_its_closed_forms() {
    for x in arguments(0.01, 60.0).chain([5e-324, 1e-300, 1e-17, 300.0, 700.0]) {
        let (lower, upper) = rg::gamma_inc_certified(1.0, x);
        assert_identity(&[lower, rg::expm1_certified(-x)], 1.02, x);
        assert_identity(&[upper, -rg::exp_certified(-x)], 1.02, x);
        let (_, upper) = rg::gamma_inc_certified(2.0, x);
        assert_identity(&[upper, -(1.0 + x) * rg::exp_certified(-x)], 2.1, x);
    }
    for i in 0..=1700 {
        let t = f64::from(i) / 64.0;
        let (lower, upper) = rg::gamma_inc_certified(0.5, t * t);
        assert_identity(&[lower, -rg::erf_certified(t)], 1.02, t);
        assert_identity(&[upper, -rg::erfc_certified(t)], 1.02, t);
    }
}

/// Arguments on every branch of the algorithm: the parameter, and `x` as a ratio to it.
fn gamma_inc_arguments() -> impl Iterator<Item = [f64; 2]> {
    const PARAMETERS: [f64; 11] = [
        0.01, 0.5, 2.25, 7.0, 7.5, 8.0, 11.5, 40.25, 300.5, 5000.5, 1e6,
    ];
    PARAMETERS.into_iter().flat_map(|a| {
        [0.5, 0.9, 1.0, 1.1, 1.29, 1.31, 2.0, 5.0]
            .into_iter()
            .map(move |ratio| [a, a * ratio])
    })
}

/// `P(a, x) - P(a + 1, x) = x^a exp(-x) / Gamma(a + 1)`, on both sides of each branch limit.
///
/// The right side is an exponential of a sum. An error of five units in its rounding, relative
/// to the size of the terms, covers the products and the additions.
#[test]
fn gamma_inc_satisfies_the_recurrence() {
    for [a, x] in gamma_inc_arguments() {
        let terms = [
            a * rg::ln_certified(x),
            -x,
            -rg::ln_gamma_certified(a + 1.0),
        ];
        let step = rg::exp_certified(rg::sum2(&terms));
        let size: f64 = terms.iter().map(|t| t.abs()).sum();
        let (lower, upper) = rg::gamma_inc_certified(a, x);
        let (next_lower, next_upper) = rg::gamma_inc_certified(a + 1.0, x);
        for (large, small) in [(lower, next_lower), (next_upper, upper)] {
            let error = rg::sum2(&[large, -small, -step]);
            let allowance = 1.01 * ulp(large) + (2.5 * size + 1.0) * f64::EPSILON * step;
            assert!(error.abs() <= allowance, "{a} {x}: {error:e} of {large:e}");
        }
    }
}

/// `I_{x / b}(a, b)` tends to `P(a, x)` as `b` grows, and `x / b` is exact for a power of two.
/// The two tails sum to one.
#[test]
fn gamma_inc_is_the_limit_of_the_beta_function() {
    let b = 2.0_f64.powi(200);
    for [a, x] in gamma_inc_arguments() {
        let (lower, upper) = rg::gamma_inc_certified(a, x);
        let limit = rg::beta_inc_certified(a, b, x / b, 1.0);
        assert_identity(&[lower, -limit.0], 1.02, x);
        assert_identity(&[upper, -limit.1], 1.02, x);
        assert_identity(&[lower, upper, -1.0], 1.02, x);
    }
}

/// The probability below the mean tends to `1/2 + 1 / (3 sqrt(2 pi a))`. The standard deviation
/// is `sqrt(a)`, so from `a = 2^120` on, the next binary64 number is more than 100 of them away.
#[test]
fn gamma_inc_for_huge_parameters() {
    let f = rg::gamma_inc_certified;
    let density = rg::normal_pdf_certified(0.0);
    for k in [100, 300, 600, 900] {
        let a = 2.0_f64.powi(k);
        let first = density / 3.0 * 2.0_f64.powi(-k / 2);
        assert_eq!(f(a, a), (0.5 + first, 0.5 - first), "a = 2^{k}");
        let (below, above) = if k >= 120 {
            (a.next_down(), a.next_up())
        } else {
            let far = 40.0 * 2.0_f64.powi(k / 2);
            (a - far, a + far)
        };
        assert_eq!(f(a, below), (0.0, 1.0), "a = 2^{k}");
        assert_eq!(f(a, above), (1.0, 0.0), "a = 2^{k}");
    }
}

#[test]
fn gamma_inc_at_the_ends_of_its_domain() {
    let f = rg::gamma_inc_certified;
    for a in [5e-324, 1e-300, 0.5, 7.0, 12.0, 1e8, 1e270] {
        assert_eq!(f(a, 0.0), (0.0, 1.0), "a = {a}");
        assert_eq!(f(a, f64::INFINITY), (1.0, 0.0), "a = {a}");
        assert_eq!(f(a, f64::MAX), (1.0, 0.0), "a = {a}");
    }
    for a in [8.0, 1e8, 1e270] {
        assert_eq!(f(a, 5e-324), (0.0, 1.0), "a = {a}");
    }
    // Q(a, x) = a E1(x) for a tiny parameter, with E1(1) = 0.219383934395520273677...
    let e1 = 0.219_383_934_395_520_29;
    for k in [-1000, -901, -900, -899, -300] {
        let a = 2.0_f64.powi(k);
        assert_eq!(f(a, 1.0), (1.0, a * e1), "a = 2^{k}");
    }
    for (a, x) in [
        (0.0, 1.0),
        (-1.0, 1.0),
        (1e290, 1.0),
        (f64::INFINITY, 1.0),
        (f64::NAN, 1.0),
        (1.0, -5e-324),
        (1.0, f64::NEG_INFINITY),
        (1.0, f64::NAN),
    ] {
        let (lower, upper) = f(a, x);
        assert!(lower.is_nan() && upper.is_nan(), "{a} {x}");
    }
}

/// The tail for `nu = 1` is `1/2 - atan(t) / pi`. For `nu = 2` and `nu = 4` it is rational in
/// `u = 2^k` at `t = u / 2 - 1 / u` and at `t = u - 1 / u`.
#[test]
fn student_t_has_its_closed_forms() {
    let sf = rg::student_t_sf_certified;
    for t in arguments(0.0, 60.0).chain([1e-30, 1e-9, 1e5, 1e17, 1e200]) {
        assert_identity(&[sf(t, 1.0), -rg::half_minus_atan_over_pi(t)], 1.0, t);
    }
    for k in 1..=26 {
        let u = f64::from(1 << k);
        let (t, w) = (0.5 * u - 1.0 / u, 0.5 * u * u);
        assert_eq!(sf(t, 2.0), 1.0 / (w + 1.0), "t = {t}");
        assert_eq!(sf(-t, 2.0), w / (w + 1.0), "t = {t}");
    }
    for k in 1..=8 {
        let u = f64::from(1 << k);
        let (t, w) = (u - 1.0 / u, u * u);
        let cube = (w + 1.0) * (w + 1.0) * (w + 1.0);
        assert_eq!(sf(t, 4.0), (3.0 * w + 1.0) / cube, "t = {t}");
        assert_eq!(sf(-t, 4.0), w * w * (w + 3.0) / cube, "t = {t}");
    }
}

/// The first term of the expansion in `1 / nu` about the normal distribution is
/// `t (t^2 + 1) phi(t) / (4 nu)`. The second one is below the last place here.
#[test]
fn student_t_tends_to_the_normal_distribution() {
    let nu = 2.0_f64.powi(40);
    for t in arguments(-4.0, 4.0) {
        let first = 0.25 * t * (t * t + 1.0) / nu * rg::normal_pdf_certified(t);
        let terms = [
            rg::student_t_sf_certified(t, nu),
            -rg::normal_sf_certified(t),
            -first,
        ];
        assert_identity(&terms, 1.1, t);
    }
    let limit = 2.0_f64.powi(90);
    for t in arguments(-38.0, 38.0) {
        let normal = rg::normal_sf_certified(t);
        assert_eq!(rg::student_t_sf_certified(t, limit), normal, "t = {t}");
        assert_eq!(rg::student_t_sf_certified(t, f64::INFINITY), normal);
        let below = rg::student_t_sf_certified(t, limit.next_down());
        assert_identity(&[below, -normal], 1.0, t);
    }
    for p in [5e-324, 1e-100, 0.01, 0.3, 0.5, 0.9] {
        let normal = rg::normal_quantile_certified(p);
        assert_eq!(rg::student_t_quantile_certified(p, f64::INFINITY), normal);
        let below = rg::student_t_quantile_certified(p, limit.next_down());
        assert_identity(&[below, -normal], 1.0, p);
    }
}

/// The exact quantile lies between the neighbours of the result, so `p` lies between their
/// probabilities, up to the last place in which these are rounded.
#[test]
fn student_t_quantile_inverts_the_probability() {
    let cdf = rg::student_t_cdf_certified;
    let small = (0..300).step_by(7).map(|k| 10.0_f64.powi(-k) * 0.3);
    let probabilities: Vec<f64> = arguments(0.01, 0.99).chain(small).collect();
    for nu in [0.02, 0.5, 1.0, 2.0, 2.9, 3.0, 7.5, 30.0, 1e3, 1e9, 1e20] {
        for &p in &probabilities {
            let t = rg::student_t_quantile_certified(p, nu);
            if t.is_infinite() {
                assert!(p < 0.5 && cdf(-f64::MAX, nu) >= p, "p = {p}, nu = {nu}");
                continue;
            }
            let (below, above) = (cdf(t.next_down(), nu), cdf(t.next_up(), nu));
            assert!(
                below <= p.next_up() && above >= p.next_down(),
                "p = {p}, nu = {nu}: {t} with {below} and {above}"
            );
        }
    }
    let quantile = rg::student_t_quantile_certified;
    assert_eq!((quantile(0.25, 1.0), quantile(0.75, 1.0)), (-1.0, 1.0));
}

#[test]
fn student_t_at_the_ends_of_its_domain() {
    let (sf, cdf) = (rg::student_t_sf_certified, rg::student_t_cdf_certified);
    let quantile = rg::student_t_quantile_certified;
    for nu in [5e-324, 1e-10, 0.5, 3.0, 1e10, 1e30, f64::INFINITY] {
        assert_eq!((sf(0.0, nu), cdf(0.0, nu)), (0.5, 0.5), "nu = {nu}");
        assert_eq!(sf(f64::INFINITY, nu).to_bits(), 0, "nu = {nu}");
        assert_eq!(sf(f64::NEG_INFINITY, nu), 1.0, "nu = {nu}");
        assert_eq!(quantile(0.0, nu), f64::NEG_INFINITY, "nu = {nu}");
        assert_eq!(quantile(1.0, nu), f64::INFINITY, "nu = {nu}");
        assert_eq!(quantile(0.5, nu).to_bits(), 0, "nu = {nu}");
        assert!(sf(f64::NAN, nu).is_nan() && cdf(f64::NAN, nu).is_nan());
        for outside in [-5e-324, 1.0_f64.next_up(), f64::NAN] {
            assert!(quantile(outside, nu).is_nan());
        }
    }
    for nu in [0.0, -2.0, f64::NEG_INFINITY, f64::NAN] {
        assert!(sf(1.0, nu).is_nan() && quantile(0.2, nu).is_nan());
    }
    // ln|t| is about ln(2) / nu, beyond the range of binary64.
    assert_eq!(quantile(0.25, 1e-10), f64::NEG_INFINITY);
}
