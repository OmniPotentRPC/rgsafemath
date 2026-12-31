// MIT License
// Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>

//! Results at zeros, poles, infinities and NaN, and at arguments with an exact result.
//!
//! IEEE 754-2019, section 9.2, and Annex F of the C standard fix these values for the
//! functions that they define. The other functions take the limit. A result of zero has the
//! sign of the side from which the function reaches it. NaN in a table means any quiet NaN.

use core::f64::consts::{FRAC_PI_2, FRAC_PI_4, LN_2, PI};
use rgsafemath_core as rg;

const INF: f64 = f64::INFINITY;
const NAN: f64 = f64::NAN;
const MAX: f64 = f64::MAX;
/// The smallest positive number.
const TINY: f64 = f64::from_bits(1);
/// Both signs, with and without a payload, quiet and signaling.
const NANS: [u64; 5] = [
    0x7ff8_0000_0000_0000,
    0xfff8_0000_0000_0000,
    0x7ff8_0000_dead_beef,
    0x7ff0_0000_0000_0001,
    0xfff4_0000_0000_0000,
];

type One = fn(f64) -> f64;
type Slice = fn(&[f64], &mut [f64]);

/// Name of a function, the function, its slice version, and pairs of an argument and the result.
type Row = (&'static str, One, Option<Slice>, &'static [(f64, f64)]);

const LOGARITHM: &[(f64, f64)] = &[
    (0.0, -INF),
    (-0.0, -INF),
    (1.0, 0.0),
    (INF, INF),
    (-TINY, NAN),
    (-1.0, NAN),
    (-MAX, NAN),
    (-INF, NAN),
];

const ONE_ARGUMENT: &[Row] = &[
    (
        "ln",
        rg::ln_certified,
        Some(rg::ln_certified_slice),
        LOGARITHM,
    ),
    ("ln_fast", rg::ln_fast, Some(rg::ln_fast_slice), LOGARITHM),
    ("log2", rg::log2_certified, None, LOGARITHM),
    ("log10", rg::log10_certified, None, LOGARITHM),
    (
        "log2 of powers of two",
        rg::log2_certified,
        None,
        &[
            (TINY, -1074.0),
            (f64::MIN_POSITIVE, -1022.0),
            (0.125, -3.0),
            (2.0, 1.0),
            (1024.0, 10.0),
        ],
    ),
    (
        "log10 of powers of ten",
        rg::log10_certified,
        None,
        &[(10.0, 1.0), (1e3, 3.0), (1e15, 15.0), (1e22, 22.0)],
    ),
    (
        "ln1p",
        rg::ln1p_certified,
        Some(rg::ln1p_certified_slice),
        &[
            (0.0, 0.0),
            (-0.0, -0.0),
            (TINY, TINY),
            (-TINY, -TINY),
            (-1.0, -INF),
            (INF, INF),
            (-1.0 - f64::EPSILON, NAN),
            (-INF, NAN),
        ],
    ),
    (
        "exp",
        rg::exp_certified,
        Some(rg::exp_certified_slice),
        &[
            (0.0, 1.0),
            (-0.0, 1.0),
            (TINY, 1.0),
            (-TINY, 1.0),
            (INF, INF),
            (MAX, INF),
            (710.0, INF),
            (-746.0, 0.0),
            (-MAX, 0.0),
            (-INF, 0.0),
        ],
    ),
    (
        "expm1",
        rg::expm1_certified,
        Some(rg::expm1_certified_slice),
        &[
            (0.0, 0.0),
            (-0.0, -0.0),
            (TINY, TINY),
            (-TINY, -TINY),
            (INF, INF),
            (MAX, INF),
            (-MAX, -1.0),
            (-INF, -1.0),
        ],
    ),
    (
        "atan",
        rg::atan_certified,
        Some(rg::atan_certified_slice),
        &[
            (0.0, 0.0),
            (-0.0, -0.0),
            (TINY, TINY),
            (-TINY, -TINY),
            (1.0, FRAC_PI_4),
            (-1.0, -FRAC_PI_4),
            (MAX, FRAC_PI_2),
            (INF, FRAC_PI_2),
            (-INF, -FRAC_PI_2),
        ],
    ),
    (
        "half_minus_atan_over_pi",
        rg::half_minus_atan_over_pi,
        None,
        &[
            (0.0, 0.5),
            (-0.0, 0.5),
            (1.0, 0.25),
            (-1.0, 0.75),
            (INF, 0.0),
            (-INF, 1.0),
        ],
    ),
    (
        "asin",
        rg::asin_certified,
        Some(rg::asin_certified_slice),
        &[
            (0.0, 0.0),
            (-0.0, -0.0),
            (TINY, TINY),
            (-TINY, -TINY),
            (1.0, FRAC_PI_2),
            (-1.0, -FRAC_PI_2),
            (1.0 + f64::EPSILON, NAN),
            (-1.0 - f64::EPSILON, NAN),
            (INF, NAN),
            (-INF, NAN),
        ],
    ),
    (
        "acos",
        rg::acos_certified,
        Some(rg::acos_certified_slice),
        &[
            (1.0, 0.0),
            (-1.0, PI),
            (0.0, FRAC_PI_2),
            (-0.0, FRAC_PI_2),
            (1.0 + f64::EPSILON, NAN),
            (-1.0 - f64::EPSILON, NAN),
            (INF, NAN),
            (-INF, NAN),
        ],
    ),
    (
        "asinc",
        rg::asinc_certified,
        None,
        &[
            (1.0, 1.0),
            (0.0, FRAC_PI_2),
            (-0.0, FRAC_PI_2),
            (-1.0, INF),
            (1.0 + f64::EPSILON, NAN),
            (-1.0 - f64::EPSILON, NAN),
            (INF, NAN),
            (-INF, NAN),
        ],
    ),
    (
        "asinc_deriv",
        rg::asinc_deriv_certified,
        None,
        &[
            (1.0, -1.0 / 3.0),
            (0.0, -1.0),
            (-1.0, -INF),
            (1.0 + f64::EPSILON, NAN),
            (-1.0 - f64::EPSILON, NAN),
            (INF, NAN),
            (-INF, NAN),
        ],
    ),
    (
        "erf",
        rg::erf_certified,
        Some(rg::erf_certified_slice),
        &[
            (0.0, 0.0),
            (-0.0, -0.0),
            (TINY, TINY),
            (-TINY, -TINY),
            (6.0, 1.0),
            (-6.0, -1.0),
            (INF, 1.0),
            (-INF, -1.0),
        ],
    ),
    (
        "erfc",
        rg::erfc_certified,
        Some(rg::erfc_certified_slice),
        &[
            (0.0, 1.0),
            (-0.0, 1.0),
            (28.0, 0.0),
            (MAX, 0.0),
            (INF, 0.0),
            (-6.0, 2.0),
            (-MAX, 2.0),
            (-INF, 2.0),
        ],
    ),
    (
        "erfcx",
        rg::erfcx_certified,
        Some(rg::erfcx_certified_slice),
        &[
            (0.0, 1.0),
            (-0.0, 1.0),
            (INF, 0.0),
            (-27.0, INF),
            (-INF, INF),
        ],
    ),
    (
        "erfcx_deriv",
        rg::erfcx_deriv_certified,
        Some(rg::erfcx_deriv_certified_slice),
        &[
            (0.0, -core::f64::consts::FRAC_2_SQRT_PI),
            (-0.0, -core::f64::consts::FRAC_2_SQRT_PI),
            (MAX, -0.0),
            (INF, -0.0),
            (-27.0, -INF),
            (-INF, -INF),
        ],
    ),
    (
        "lambert_w0",
        rg::lambert_w0_certified,
        None,
        &[
            (0.0, 0.0),
            (-0.0, -0.0),
            (TINY, TINY),
            (-TINY, -TINY),
            (core::f64::consts::E, 1.0),
            (INF, INF),
            (-0.4, NAN),
            (-INF, NAN),
        ],
    ),
    (
        "lambert_wm1",
        rg::lambert_wm1_certified,
        None,
        &[
            (0.0, -INF),
            (-0.0, -INF),
            (TINY, NAN),
            (1.0, NAN),
            (INF, NAN),
            (-0.4, NAN),
            (-INF, NAN),
        ],
    ),
    (
        "phi1",
        rg::phi1_certified,
        Some(rg::phi1_certified_slice),
        &[
            (0.0, 1.0),
            (-0.0, 1.0),
            (TINY, 1.0),
            (INF, INF),
            (MAX, INF),
            (-INF, 0.0),
        ],
    ),
    (
        "phi2",
        rg::phi2_certified,
        Some(rg::phi2_certified_slice),
        &[
            (0.0, 0.5),
            (-0.0, 0.5),
            (TINY, 0.5),
            (INF, INF),
            (MAX, INF),
            (-INF, 0.0),
        ],
    ),
    (
        "sinpi",
        rg::sinpi_certified,
        Some(rg::sinpi_certified_slice),
        &[
            (0.0, 0.0),
            (-0.0, -0.0),
            (0.5, 1.0),
            (-0.5, -1.0),
            (1.0, 0.0),
            (-1.0, -0.0),
            (2.0, 0.0),
            (-2.0, -0.0),
            (1.5, -1.0),
            (9_007_199_254_740_991.0, 0.0),
            (-9_007_199_254_740_991.0, -0.0),
            (MAX, 0.0),
            (-MAX, -0.0),
            (INF, NAN),
            (-INF, NAN),
        ],
    ),
    (
        "cospi",
        rg::cospi_certified,
        Some(rg::cospi_certified_slice),
        &[
            (0.0, 1.0),
            (-0.0, 1.0),
            (TINY, 1.0),
            (0.5, 0.0),
            (-0.5, 0.0),
            (1.5, 0.0),
            (-1.5, 0.0),
            (2.5, 0.0),
            (1.0, -1.0),
            (2.0, 1.0),
            (4_503_599_627_370_495.0, -1.0),
            (4_503_599_627_370_495.5, 0.0),
            (MAX, 1.0),
            (INF, NAN),
            (-INF, NAN),
        ],
    ),
    (
        "sinh(x)/x",
        |x| rg::sinhc_pair_certified(x).0,
        None,
        &[(0.0, 1.0), (-0.0, 1.0), (INF, INF), (-INF, INF), (MAX, INF)],
    ),
    (
        "(x cosh(x) - sinh(x))/x^3",
        |x| rg::sinhc_pair_certified(x).1,
        None,
        &[
            (0.0, 1.0 / 3.0),
            (-0.0, 1.0 / 3.0),
            (INF, INF),
            (-INF, INF),
            (MAX, INF),
        ],
    ),
    (
        "log1mexp",
        rg::log1mexp,
        None,
        &[
            (0.0, -INF),
            (-0.0, -INF),
            (LN_2, -LN_2),
            (-1.0, NAN),
            (-INF, NAN),
        ],
    ),
    (
        "log_sinh_positive",
        rg::log_sinh_positive,
        None,
        &[
            (0.0, -INF),
            (-0.0, -INF),
            (INF, INF),
            (MAX, MAX),
            (-TINY, NAN),
            (-INF, NAN),
        ],
    ),
    (
        "ln_gamma",
        rg::ln_gamma_certified,
        None,
        &[
            (0.0, INF),
            (-0.0, INF),
            (1.0, 0.0),
            (2.0, 0.0),
            (3.0, LN_2),
            (-1.0, INF),
            (-2.0, INF),
            (-1e15, INF),
            (-1e300, INF),
            (MAX, INF),
            (INF, INF),
            (-INF, INF),
        ],
    ),
    (
        "normal_cdf",
        rg::normal_cdf_certified,
        None,
        &[
            (0.0, 0.5),
            (-0.0, 0.5),
            (INF, 1.0),
            (MAX, 1.0),
            (-MAX, 0.0),
            (-INF, 0.0),
        ],
    ),
    (
        "normal_sf",
        rg::normal_sf_certified,
        None,
        &[
            (0.0, 0.5),
            (-0.0, 0.5),
            (INF, 0.0),
            (MAX, 0.0),
            (-MAX, 1.0),
            (-INF, 1.0),
        ],
    ),
    (
        "normal_pdf",
        rg::normal_pdf_certified,
        None,
        &[(MAX, 0.0), (-MAX, 0.0), (INF, 0.0), (-INF, 0.0)],
    ),
    (
        "normal_quantile",
        rg::normal_quantile_certified,
        None,
        &[
            (0.0, -INF),
            (-0.0, -INF),
            (0.5, 0.0),
            (1.0, INF),
            (-TINY, NAN),
            (1.0 + f64::EPSILON, NAN),
            (INF, NAN),
            (-INF, NAN),
        ],
    ),
    (
        "normal_isf",
        rg::normal_isf_certified,
        None,
        &[
            (0.0, INF),
            (-0.0, INF),
            (0.5, 0.0),
            (1.0, -INF),
            (-TINY, NAN),
            (1.0 + f64::EPSILON, NAN),
            (INF, NAN),
            (-INF, NAN),
        ],
    ),
];

type Two = fn(f64, f64) -> f64;
/// Name of a function, the function, and triples of two arguments and the result.
type RowOfTwo = (&'static str, Two, &'static [(f64, f64, f64)]);

const THREE_QUARTERS_PI: f64 = f64::from_bits(0x4002_d97c_7f33_21d2);

const TWO_ARGUMENTS: &[RowOfTwo] = &[
    (
        "atan2",
        rg::atan2_certified,
        &[
            (0.0, 0.0, 0.0),
            (-0.0, 0.0, -0.0),
            (0.0, -0.0, PI),
            (-0.0, -0.0, -PI),
            (0.0, 1.0, 0.0),
            (-0.0, 1.0, -0.0),
            (0.0, -1.0, PI),
            (-0.0, -1.0, -PI),
            (1.0, 0.0, FRAC_PI_2),
            (1.0, -0.0, FRAC_PI_2),
            (-1.0, 0.0, -FRAC_PI_2),
            (-1.0, -0.0, -FRAC_PI_2),
            (1.0, INF, 0.0),
            (-1.0, INF, -0.0),
            (1.0, -INF, PI),
            (-1.0, -INF, -PI),
            (INF, 1.0, FRAC_PI_2),
            (-INF, 1.0, -FRAC_PI_2),
            (INF, INF, FRAC_PI_4),
            (-INF, INF, -FRAC_PI_4),
            (INF, -INF, THREE_QUARTERS_PI),
            (-INF, -INF, -THREE_QUARTERS_PI),
            (TINY, MAX, 0.0),
            (-TINY, MAX, -0.0),
            (TINY, -MAX, PI),
            (-TINY, -MAX, -PI),
            (MAX, TINY, FRAC_PI_2),
            (-MAX, -TINY, -FRAC_PI_2),
        ],
    ),
    (
        "log_add_exp",
        rg::log_add_exp_certified,
        &[
            (-INF, -INF, -INF),
            (-INF, 1.0, 1.0),
            (1.0, -INF, 1.0),
            (INF, 1.0, INF),
            (1.0, INF, INF),
            (INF, INF, INF),
            (INF, -INF, INF),
            (-INF, INF, INF),
            (0.0, 0.0, LN_2),
            (0.0, -1e3, 0.0),
            (-0.0, -1e3, 0.0),
            (-1e3, -0.0, 0.0),
            (MAX, MAX, MAX),
            (-MAX, -MAX, -MAX),
        ],
    ),
    (
        "ln_beta",
        rg::ln_beta_certified,
        &[
            (0.0, 1.0, INF),
            (1.0, 0.0, INF),
            (0.0, 0.0, INF),
            (1.0, 1.0, 0.0),
            (1.0, INF, -INF),
            (INF, 1.0, -INF),
            (INF, INF, -INF),
            (-1.0, 1.0, NAN),
            (1.0, -1.0, NAN),
            (-INF, 1.0, NAN),
        ],
    ),
    (
        "student_t_sf",
        rg::student_t_sf_certified,
        &[
            (0.0, 1.0, 0.5),
            (-0.0, 1.0, 0.5),
            (1.0, 1.0, 0.25),
            (-1.0, 1.0, 0.75),
            (INF, 1.0, 0.0),
            (-INF, 1.0, 1.0),
            (INF, INF, 0.0),
            (-INF, INF, 1.0),
            (0.0, INF, 0.5),
            (1.0, 0.0, NAN),
            (1.0, -1.0, NAN),
            (1.0, -INF, NAN),
        ],
    ),
    (
        "student_t_cdf",
        rg::student_t_cdf_certified,
        &[
            (0.0, 1.0, 0.5),
            (1.0, 1.0, 0.75),
            (-1.0, 1.0, 0.25),
            (INF, 1.0, 1.0),
            (-INF, 1.0, 0.0),
            (1.0, 0.0, NAN),
            (1.0, -1.0, NAN),
        ],
    ),
    (
        "student_t_quantile",
        rg::student_t_quantile_certified,
        &[
            (0.0, 1.0, -INF),
            (-0.0, 1.0, -INF),
            (0.5, 1.0, 0.0),
            (0.75, 1.0, 1.0),
            (0.25, 1.0, -1.0),
            (1.0, 1.0, INF),
            (0.0, INF, -INF),
            (0.5, INF, 0.0),
            (1.0, INF, INF),
            (-TINY, 1.0, NAN),
            (1.0 + f64::EPSILON, 1.0, NAN),
            (0.5, 0.0, NAN),
            (0.5, -1.0, NAN),
        ],
    ),
    (
        "gamma_inc, lower",
        |a, x| rg::gamma_inc_certified(a, x).0,
        &[
            (1.0, 0.0, 0.0),
            (1.0, -0.0, 0.0),
            (1.0, INF, 1.0),
            (0.0, 1.0, NAN),
            (1.0, -1.0, NAN),
            (-1.0, 1.0, NAN),
            (INF, 1.0, NAN),
        ],
    ),
    (
        "gamma_inc, upper",
        |a, x| rg::gamma_inc_certified(a, x).1,
        &[
            (1.0, 0.0, 1.0),
            (1.0, -0.0, 1.0),
            (1.0, INF, 0.0),
            (0.0, 1.0, NAN),
            (1.0, -1.0, NAN),
            (-1.0, 1.0, NAN),
            (INF, 1.0, NAN),
        ],
    ),
];

/// Whether `got` is the expected number with its sign, or a quiet NaN for an expected NaN.
fn agrees(got: f64, expected: f64) -> bool {
    if expected.is_nan() {
        got.is_nan() && got.to_bits() & (1 << 51) != 0
    } else {
        got.to_bits() == expected.to_bits()
    }
}

/// Lengths that put the element into a full vector, into a tail, and into a short slice.
fn through_slice(f: Slice, x: f64) -> Vec<f64> {
    let mut results = Vec::new();
    for n in [1, 7, 8, 9, 40] {
        let mut out = vec![0.0; n];
        f(&vec![x; n], &mut out);
        results.extend_from_slice(&out);
        // One such element among ordinary ones
        for at in [0, n / 2, n - 1] {
            let mut xs = vec![0.75; n];
            xs[at] = x;
            f(&xs, &mut out);
            results.push(out[at]);
        }
    }
    results
}

fn assert_none(faults: &[String]) {
    assert!(
        faults.is_empty(),
        "{} differ:\n{}",
        faults.len(),
        faults.join("\n")
    );
}

#[test]
fn functions_of_one_argument() {
    let mut faults = Vec::new();
    for &(name, f, slice, cases) in ONE_ARGUMENT {
        for &(x, expected) in cases {
            let got = f(x);
            if !agrees(got, expected) {
                faults.push(format!("{name}({x:e}) = {got:?}, expected {expected:?}"));
            }
            for y in slice.map_or(Vec::new(), |s| through_slice(s, x)) {
                if !agrees(y, expected) {
                    faults.push(format!(
                        "{name}_slice({x:e}) = {y:?}, expected {expected:?}"
                    ));
                    break;
                }
            }
        }
    }
    assert_none(&faults);
}

#[test]
fn functions_of_two_arguments() {
    let mut faults = Vec::new();
    for &(name, f, cases) in TWO_ARGUMENTS {
        for &(a, b, expected) in cases {
            let got = f(a, b);
            if !agrees(got, expected) {
                faults.push(format!(
                    "{name}({a:e}, {b:e}) = {got:?}, expected {expected:?}"
                ));
            }
        }
    }
    assert_none(&faults);
}

/// A NaN argument gives a quiet NaN, whatever the other argument is.
#[test]
fn nan_arguments() {
    let mut faults = Vec::new();
    for x in NANS.map(f64::from_bits) {
        for &(name, f, slice, _) in ONE_ARGUMENT {
            let results = slice.map_or(Vec::new(), |s| through_slice(s, x));
            for y in core::iter::once(f(x)).chain(results) {
                if !agrees(y, NAN) {
                    let (x, y) = (x.to_bits(), y.to_bits());
                    faults.push(format!("{name}({x:#x}) = {y:#x}"));
                    break;
                }
            }
        }
        for &(name, f, _) in TWO_ARGUMENTS {
            for other in [0.0, 0.5, INF, -INF, NAN] {
                for (a, b) in [(x, other), (other, x)] {
                    let y = f(a, b);
                    if !agrees(y, NAN) {
                        let (a, b, y) = (a.to_bits(), b.to_bits(), y.to_bits());
                        faults.push(format!("{name}({a:#x}, {b:#x}) = {y:#x}"));
                    }
                }
            }
        }
    }
    assert_none(&faults);
}

/// The ends of the beta distribution, and arguments outside of the domain.
#[test]
fn beta_distribution() {
    let mut faults = Vec::new();
    let mut check = |name: &str, x: [f64; 4], got: (f64, f64), expected: (f64, f64)| {
        if !agrees(got.0, expected.0) || !agrees(got.1, expected.1) {
            faults.push(format!("{name}{x:?} = {got:?}, expected {expected:?}"));
        }
    };
    let nan = (NAN, NAN);
    for (a, b) in [
        (1.0, 1.0),
        (0.5, 3.0),
        (TINY, 1.0),
        (1e3, 1e-3),
        (1e100, 1e100),
    ] {
        for (x, y, ends) in [(0.0, 1.0, (0.0, 1.0)), (1.0, 0.0, (1.0, 0.0))] {
            let args = [a, b, x, y];
            check("beta_inc", args, rg::beta_inc_certified(a, b, x, y), ends);
            check(
                "beta_quantile",
                args,
                rg::beta_quantile_certified(a, b, x, y),
                ends,
            );
        }
    }
    for x in [
        [0.0, 1.0, 0.5, 0.5],
        [1.0, 0.0, 0.5, 0.5],
        [-1.0, 1.0, 0.5, 0.5],
        [INF, 1.0, 0.5, 0.5],
        [1.0, INF, 0.5, 0.5],
        [1.0, 1.0, -0.5, 1.5],
        [1.0, 1.0, 1.5, -0.5],
        [NAN, 1.0, 0.5, 0.5],
        [1.0, NAN, 0.5, 0.5],
        [1.0, 1.0, NAN, 0.5],
        [1.0, 1.0, 0.5, NAN],
    ] {
        let [a, b, p, q] = x;
        check("beta_inc", x, rg::beta_inc_certified(a, b, p, q), nan);
        check(
            "beta_quantile",
            x,
            rg::beta_quantile_certified(a, b, p, q),
            nan,
        );
    }
    assert_none(&faults);
}

/// The infinities and zeros of Annex G of the C standard.
#[test]
fn complex_quotients() {
    let mut faults = Vec::new();
    for ((ar, ai), (br, bi), expected) in [
        ((1.0, 1.0), (INF, 0.0), "zero"),
        ((1.0, 1.0), (0.0, -INF), "zero"),
        ((1.0, 1.0), (INF, INF), "zero"),
        ((INF, 0.0), (1.0, 1.0), "infinity"),
        ((INF, 0.0), (1e200, 1.0), "infinity"),
        ((0.0, INF), (1e-200, 1e-200), "infinity"),
        ((INF, INF), (3.0, -4.0), "infinity"),
        ((1.0, 0.0), (0.0, 0.0), "infinity"),
        ((-1.0, 2.0), (0.0, -0.0), "infinity"),
        ((0.0, 0.0), (0.0, 0.0), "NaN"),
        ((INF, 1.0), (INF, 1.0), "NaN"),
    ] {
        let (re, im) = rg::robust_complex_div(ar, ai, br, bi);
        let right = match expected {
            "zero" => re == 0.0 && im == 0.0,
            // A complex number with one infinite part is an infinity, whatever the other is.
            "infinity" => re.is_infinite() || im.is_infinite(),
            _ => re.is_nan() && im.is_nan(),
        };
        if !right {
            faults.push(format!(
                "({ar:e} + {ai:e} i) / ({br:e} + {bi:e} i) = ({re:?}, {im:?}), expected {expected}"
            ));
        }
    }
    assert_none(&faults);
}

#[test]
fn rotations() {
    for (f, g, c, s, r) in [
        (0.0, 0.0, 1.0, 0.0, 0.0),
        (-3.0, 0.0, 1.0, 0.0, -3.0),
        (0.0, 2.0, 0.0, 1.0, 2.0),
        (0.0, -2.0, 0.0, -1.0, 2.0),
        (TINY, 0.0, 1.0, 0.0, TINY),
        (0.0, MAX, 0.0, 1.0, MAX),
        (INF, 1.0, NAN, NAN, NAN),
        (1.0, -INF, NAN, NAN, NAN),
        (INF, INF, NAN, NAN, NAN),
        (NAN, 1.0, NAN, NAN, NAN),
        (1.0, NAN, NAN, NAN, NAN),
    ] {
        let got = rg::safe_givens(f, g);
        let right = agrees(got.0, c) && agrees(got.1, s) && agrees(got.2, r);
        assert!(right, "safe_givens({f:e}, {g:e}) = {got:?}");
    }
}

/// Between two neighbours of a 16-bit format, the middle goes to the one with an even last bit,
/// and every other number to the nearer one. Beyond the largest number the next power of two
/// takes the place of infinity.
fn check_16_bit_format(largest: u16, to_f64: fn(u16) -> f64, from_f64: fn(f64) -> u16) {
    let next_power_of_two = 2.0 * to_f64(largest) - to_f64(largest - 1);
    for low in 0..=largest {
        let high = low + 1;
        let above = if low == largest {
            next_power_of_two
        } else {
            to_f64(high)
        };
        let middle = 0.5 * (to_f64(low) + above);
        let even = if low % 2 == 0 { low } else { high };
        for (x, expected) in [
            (to_f64(low), low),
            (middle.next_down(), low),
            (middle, even),
            (middle.next_up(), high),
        ] {
            assert_eq!(from_f64(x), expected, "{x:e}");
            assert_eq!(from_f64(-x), 0x8000 | expected, "{:e}", -x);
        }
    }
    for x in [f64::MAX, INF] {
        assert_eq!(from_f64(x), largest + 1);
        assert_eq!(from_f64(-x), 0x8000 | (largest + 1));
    }
    for x in NANS.map(f64::from_bits) {
        assert!(to_f64(from_f64(x)).is_nan());
    }
}

#[test]
fn conversions_to_16_bits_are_rounded_once() {
    assert_eq!(
        (rg::f16_to_f64(1), rg::f16_to_f64(0x7bff)),
        (2.0_f64.powi(-24), 65504.0)
    );
    check_16_bit_format(0x7bff, rg::f16_to_f64, rg::f64_to_f16);
    assert_eq!(rg::bf16_to_f64(1), 2.0_f64.powi(-133));
    assert_eq!(rg::bf16_to_f64(0x7f7f), 255.0 * 2.0_f64.powi(120));
    check_16_bit_format(0x7f7f, rg::bf16_to_f64, rg::f64_to_bf16);
}
