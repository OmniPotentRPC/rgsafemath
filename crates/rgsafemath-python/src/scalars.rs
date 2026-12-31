// MIT License
// Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>

//! Functions of single numbers.

use pyo3::prelude::*;
use rgsafemath_core::WelfordState;

use crate::arguments::{count, extract_named};

/// Functions of real numbers that have the same name in the library.
macro_rules! real_functions {
    ($($(#[$doc:meta])* $name:ident($($x:ident),*) -> $result:ty;)*) => {$(
        $(#[$doc])*
        #[pyfunction]
        pub fn $name($($x: &Bound<'_, PyAny>),*) -> PyResult<$result> {
            Ok(rgsafemath_core::$name($(extract_named::<f64>($x, stringify!($x))?),*))
        }
    )*};
}

real_functions! {
    /// Arc cosine of ``x`` in radians. It is NaN outside of ``[-1, 1]``.
    ///
    /// >>> rgsafemath.acos_certified(0.5)
    /// 1.0471975511965979
    acos_certified(x) -> f64;

    /// Inverse hyperbolic cosine of ``x``, NaN below 1.
    ///
    /// >>> rgsafemath.acosh_certified(1.0)
    /// 0.0
    acosh_certified(x) -> f64;

    /// Arc sine of ``x`` in radians. It is NaN outside of ``[-1, 1]``.
    ///
    /// >>> rgsafemath.asin_certified(0.5)
    /// 0.5235987755982989
    asin_certified(x) -> f64;

    /// ``acos(x) / sqrt(1 - x**2)`` for ``-1 < x <= 1``, with the limit 1 at ``x = 1``.
    ///
    /// >>> rgsafemath.asinc_certified(1.0)
    /// 1.0
    asinc_certified(x) -> f64;

    /// Derivative of ``asinc_certified``, with the limit -1/3 at ``x = 1``.
    ///
    /// >>> rgsafemath.asinc_deriv_certified(1.0)
    /// -0.3333333333333333
    asinc_deriv_certified(x) -> f64;

    /// Inverse hyperbolic sine of ``x``.
    ///
    /// >>> rgsafemath.asinh_certified(0.0)
    /// 0.0
    asinh_certified(x) -> f64;

    /// Angle of the point ``(x, y)`` in radians, from -pi to pi.
    ///
    /// >>> rgsafemath.atan2_certified(1.0, -1.0)
    /// 2.356194490192345
    atan2_certified(y, x) -> f64;

    /// Arc tangent of ``x`` in radians.
    ///
    /// The largest error found is 0.501 units in the last place.
    ///
    /// >>> rgsafemath.atan_certified(1.0)
    /// 0.7853981633974483
    atan_certified(x) -> f64;

    /// Inverse hyperbolic tangent of ``x``, infinite at -1 and 1 and NaN beyond.
    ///
    /// >>> rgsafemath.atanh_certified(0.0)
    /// 0.0
    atanh_certified(x) -> f64;

    /// Cube root of ``x``.
    ///
    /// >>> rgsafemath.cbrt_certified(-27.0)
    /// -3.0
    cbrt_certified(x) -> f64;

    /// Cosine of ``x`` in radians.
    ///
    /// >>> rgsafemath.cos_certified(0.0)
    /// 1.0
    cos_certified(x) -> f64;

    /// Hyperbolic cosine of ``x``.
    ///
    /// >>> rgsafemath.cosh_certified(0.0)
    /// 1.0
    cosh_certified(x) -> f64;

    /// ``cos(pi * x)``, exactly zero for ``x`` halfway between two integers.
    ///
    /// The largest error found is 0.511 units in the last place.
    ///
    /// >>> rgsafemath.cospi_certified(0.5)
    /// 0.0
    cospi_certified(x) -> f64;

    /// Error function ``erf(x)``.
    ///
    /// The largest error found is 0.505 units in the last place.
    ///
    /// >>> rgsafemath.erf_certified(0.5)
    /// 0.5204998778130465
    erf_certified(x) -> f64;

    /// Complementary error function ``1 - erf(x)``, down to the smallest subnormal number.
    ///
    /// The largest error found is 0.511 units in the last place.
    ///
    /// >>> rgsafemath.erfc_certified(10.0)
    /// 2.088487583762545e-45
    erfc_certified(x) -> f64;

    /// Scaled complementary error function ``exp(x**2) * erfc(x)``.
    ///
    /// The largest error found is 0.510 units in the last place.
    ///
    /// >>> rgsafemath.erfcx_certified(100.0)
    /// 0.005641613782989433
    erfcx_certified(x) -> f64;

    /// Derivative ``2 * x * erfcx(x) - 2 / sqrt(pi)`` of ``erfcx``, without its cancellation.
    ///
    /// The largest error found is 0.503 units in the last place.
    ///
    /// >>> rgsafemath.erfcx_deriv_certified(100.0)
    /// -5.6410497625993184e-05
    erfcx_deriv_certified(x) -> f64;

    /// Exponential function ``e**x``, subnormal results included.
    ///
    /// The largest error found is 0.502 units in the last place.
    ///
    /// >>> rgsafemath.exp_certified(1.0)
    /// 2.718281828459045
    exp_certified(x) -> f64;

    /// ``exp(x) - 1`` without cancellation near zero.
    ///
    /// The largest error found is 0.502 units in the last place.
    ///
    /// >>> rgsafemath.expm1_certified(1e-10)
    /// 1.00000000005e-10
    expm1_certified(x) -> f64;

    /// Upper tail ``0.5 - atan(t) / pi`` of the Cauchy distribution, also for a very large ``t``.
    ///
    /// The largest error found is 0.501 units in the last place.
    ///
    /// >>> rgsafemath.half_minus_atan_over_pi(1e20)
    /// 3.1830988618379067e-21
    half_minus_atan_over_pi(t) -> f64;

    /// ``sqrt(x**2 + y**2)`` without overflow or underflow on the way.
    ///
    /// >>> rgsafemath.hypot_certified(3.0, 4.0)
    /// 5.0
    hypot_certified(x, y) -> f64;

    /// Area of the triangle with the side lengths ``a``, ``b`` and ``c``, also for a needle.
    ///
    /// It is NaN if there is no such triangle.
    ///
    /// >>> rgsafemath.kahan_triangle_area(3.0, 4.0, 5.0)
    /// 6.0
    kahan_triangle_area(a, b, c) -> f64;

    /// Principal branch of the Lambert function: ``w * exp(w) = z`` for ``z >= -1/e``.
    ///
    /// The largest error found is 0.519 units in the last place, near ``z = -0.3646``.
    ///
    /// >>> rgsafemath.lambert_w0_certified(1.0)
    /// 0.5671432904097838
    lambert_w0_certified(z) -> f64;

    /// Branch -1 of the Lambert function: ``w * exp(w) = z`` with ``w <= -1`` for
    /// ``-1/e <= z < 0``.
    ///
    /// The largest error found is 0.509 units in the last place.
    ///
    /// >>> rgsafemath.lambert_wm1_certified(-0.1)
    /// -3.577152063957297
    lambert_wm1_certified(z) -> f64;

    /// ``ln(1 + t)`` without cancellation near zero.
    ///
    /// The largest error found is 0.501 units in the last place.
    ///
    /// >>> rgsafemath.ln1p_certified(1e-10)
    /// 9.999999999500001e-11
    ln1p_certified(t) -> f64;

    /// Natural logarithm of ``x``, subnormal arguments included.
    ///
    /// The largest error found is 0.501 units in the last place.
    ///
    /// >>> rgsafemath.ln_certified(10.0)
    /// 2.302585092994046
    ln_certified(x) -> f64;

    /// Natural logarithm of ``x`` with a shorter series than ``ln_certified``.
    ///
    /// The result is within one unit in the last place of that of ``ln_certified``.
    ///
    /// >>> rgsafemath.ln_fast(1.0)
    /// 0.0
    ln_fast(x) -> f64;

    /// Logarithm of ``x`` to the base 10, exact for the powers of ten from 1 to 1e22.
    ///
    /// The largest error found is 0.501 units in the last place.
    ///
    /// >>> rgsafemath.log10_certified(1000.0)
    /// 3.0
    log10_certified(x) -> f64;

    /// ``ln(1 - exp(-a))`` for ``a > 0`` without cancellation.
    ///
    /// The largest error found is 0.502 units in the last place.
    ///
    /// >>> rgsafemath.log1mexp(1e-10)
    /// -23.025850929990458
    log1mexp(a) -> f64;

    /// Logarithm of ``x`` to the base 2, exact for the powers of two.
    ///
    /// The largest error found is 0.501 units in the last place.
    ///
    /// >>> rgsafemath.log2_certified(1024.0)
    /// 10.0
    log2_certified(x) -> f64;

    /// ``ln(exp(a) + exp(b))`` without overflow.
    ///
    /// The largest error found is 0.501 units in the last place away from the zeros of the
    /// function. Next to a zero only the absolute error is small.
    ///
    /// >>> rgsafemath.log_add_exp_certified(1000.0, 1000.0)
    /// 1000.6931471805599
    log_add_exp_certified(a, b) -> f64;

    /// ``ln(sinh(x))`` for ``x > 0`` without overflow.
    ///
    /// The largest error found is 0.501 units in the last place away from the zero of the
    /// function at 0.8814. Next to it only the absolute error is small.
    ///
    /// >>> rgsafemath.log_sinh_positive(1000.0)
    /// 999.3068528194401
    log_sinh_positive(x) -> f64;

    /// ``(exp(x) - 1) / x``, with the limit 1 at zero.
    ///
    /// The largest error found is 0.519 units in the last place.
    ///
    /// >>> rgsafemath.phi1_certified(1e-10)
    /// 1.00000000005
    phi1_certified(x) -> f64;

    /// ``(exp(x) - 1 - x) / x**2``, with the limit 1/2 at zero.
    ///
    /// The largest error found is 0.508 units in the last place.
    ///
    /// >>> rgsafemath.phi2_certified(1e-5)
    /// 0.5000016666708333
    phi2_certified(x) -> f64;

    /// ``x**y`` with the special cases of C99.
    ///
    /// >>> rgsafemath.pow_certified(-2.0, 3.0)
    /// -8.0
    pow_certified(x, y) -> f64;

    /// Real and imaginary part of ``(ar + 1j * ai) / (br + 1j * bi)``, without overflow on the way.
    ///
    /// >>> rgsafemath.robust_complex_div(1e300, 1e300, 1e300, -1e300)
    /// (0.0, 1.0)
    robust_complex_div(ar, ai, br, bi) -> (f64, f64);

    /// Givens rotation ``(c, s, r)`` with ``c * f + s * g = r`` and ``c * g - s * f = 0``.
    ///
    /// No intermediate result overflows or underflows.
    ///
    /// >>> rgsafemath.safe_givens(3.0, 4.0)
    /// (0.6, 0.8, 5.0)
    safe_givens(f, g) -> (f64, f64, f64);

    /// Sine of ``x`` in radians.
    ///
    /// >>> rgsafemath.sin_certified(0.0)
    /// 0.0
    sin_certified(x) -> f64;

    /// ``(sin(x), cos(x))`` from one argument reduction, with the bits of ``sin_certified`` and
    /// ``cos_certified``.
    ///
    /// >>> rgsafemath.sincos_certified(0.0)
    /// (0.0, 1.0)
    sincos_certified(x) -> (f64, f64);

    /// ``(sin(pi * x), cos(pi * x))`` with the bits of ``sinpi_certified`` and
    /// ``cospi_certified``.
    ///
    /// >>> rgsafemath.sincospi_certified(0.5)
    /// (1.0, 0.0)
    sincospi_certified(x) -> (f64, f64);

    /// Hyperbolic sine of ``x``.
    ///
    /// >>> rgsafemath.sinh_certified(0.0)
    /// 0.0
    sinh_certified(x) -> f64;

    /// ``(sinh(x) / x, (x * cosh(x) - sinh(x)) / x**3)``, with the limits 1 and 1/3 at zero.
    ///
    /// The largest errors found are 0.514 and 0.510 units in the last place.
    ///
    /// >>> rgsafemath.sinhc_pair_certified(0.0)
    /// (1.0, 0.3333333333333333)
    sinhc_pair_certified(x) -> (f64, f64);

    /// ``(sinh(x), cosh(x))`` from one exponential, with the bits of ``sinh_certified`` and
    /// ``cosh_certified``.
    ///
    /// >>> rgsafemath.sinhcosh_certified(0.0)
    /// (0.0, 1.0)
    sinhcosh_certified(x) -> (f64, f64);

    /// ``sin(pi * x)``, exactly zero for an integer ``x``.
    ///
    /// The largest error found is 0.511 units in the last place.
    ///
    /// >>> rgsafemath.sinpi_certified(1e6)
    /// 0.0
    sinpi_certified(x) -> f64;

    /// Real solutions ``(low, high)`` of ``a * x**2 + b * x + c = 0``, or None without any.
    ///
    /// The discriminant keeps its digits, and large or tiny coefficients neither overflow nor
    /// underflow.
    ///
    /// >>> low, high = rgsafemath.solve_quadratic_real(1.0, -1e8, 1.0)
    /// >>> low
    /// 1e-08
    solve_quadratic_real(a, b, c) -> Option<(f64, f64)>;

    /// Tangent of ``x`` in radians.
    ///
    /// >>> rgsafemath.tan_certified(0.0)
    /// 0.0
    tan_certified(x) -> f64;

    /// Hyperbolic tangent of ``x``.
    ///
    /// >>> rgsafemath.tanh_certified(0.0)
    /// 0.0
    tanh_certified(x) -> f64;

    /// Unit roundoff of a Python float, ``2**-53``.
    ///
    /// >>> rgsafemath.unit_roundoff() == 2.0**-53
    /// True
    unit_roundoff() -> f64;

    /// True if this build keeps the rounding errors that the exact transformations rely on.
    ///
    /// A compiler that fuses or reorders operations would lose them.
    ///
    /// >>> rgsafemath.verify_no_fp_contraction()
    /// True
    verify_no_fp_contraction() -> bool;
}

/// ``a * b + c`` with a single rounding, also on a machine without such an instruction.
///
/// >>> 0.1 * 10.0 - 1.0
/// 0.0
/// >>> rgsafemath.exact_fma(0.1, 10.0, -1.0)
/// 5.551115123125783e-17
#[pyfunction]
pub fn exact_fma(
    a: &Bound<'_, PyAny>,
    b: &Bound<'_, PyAny>,
    c: &Bound<'_, PyAny>,
) -> PyResult<f64> {
    Ok(rgsafemath_core::exact_fma_ro(
        extract_named(a, "a")?,
        extract_named(b, "b")?,
        extract_named(c, "c")?,
    ))
}

/// ``x * 2**exp`` with a single rounding. An overflow gives an infinity.
///
/// >>> rgsafemath.ldexp_f64(0.75, 3)
/// 6.0
#[pyfunction]
pub fn ldexp_f64(x: &Bound<'_, PyAny>, exp: &Bound<'_, PyAny>) -> PyResult<f64> {
    let x: f64 = extract_named(x, "x")?;
    let exp: i64 = extract_named(exp, "exp")?;
    // Beyond these limits the result for a finite number is always zero or infinite.
    Ok(rgsafemath_core::ldexp_f64(x, exp.clamp(-5000, 5000) as i32))
}

/// Merges the statistics of two samples into those of all their values.
///
/// A sample is given by its count, its mean and the sum of the squared deviations from the mean,
/// which ``welford_stats`` returns. The result has the same three parts.
///
/// >>> rgsafemath.chan_merge(2, 1.0, 2.0, 2, 3.0, 2.0)
/// (4, 2.0, 8.0)
#[pyfunction]
pub fn chan_merge(
    a_count: i64,
    a_mean: f64,
    a_m2: f64,
    b_count: i64,
    b_mean: f64,
    b_m2: f64,
) -> PyResult<(u64, f64, f64)> {
    let a = WelfordState {
        count: count(a_count, "a_count")?,
        mean: a_mean,
        m2: a_m2,
    };
    let b = WelfordState {
        count: count(b_count, "b_count")?,
        mean: b_mean,
        m2: b_m2,
    };
    let merged = rgsafemath_core::chan_merge(a, b);
    Ok((merged.count, merged.mean, merged.m2))
}

/// Merges two weighted Welford states into those of their combined sample.
///
/// Each state is given by ``(count, w_sum, w_sum2, mean, m2)``, matching the first five elements
/// returned by ``weighted_welford_stats``.
///
/// >>> rgsafemath.weighted_chan_merge(2, 2.0, 2.0, 1.0, 2.0, 2, 2.0, 2.0, 3.0, 2.0)
/// (4, 4.0, 4.0, 2.0, 8.0)
#[pyfunction]
#[allow(clippy::too_many_arguments)]
pub fn weighted_chan_merge(
    a_count: i64,
    a_w_sum: f64,
    a_w_sum2: f64,
    a_mean: f64,
    a_m2: f64,
    b_count: i64,
    b_w_sum: f64,
    b_w_sum2: f64,
    b_mean: f64,
    b_m2: f64,
) -> PyResult<(u64, f64, f64, f64, f64)> {
    let a = rgsafemath_core::WeightedWelfordState {
        count: count(a_count, "a_count")?,
        w_sum: a_w_sum,
        w_sum2: a_w_sum2,
        mean: a_mean,
        m2: a_m2,
    };
    let b = rgsafemath_core::WeightedWelfordState {
        count: count(b_count, "b_count")?,
        w_sum: b_w_sum,
        w_sum2: b_w_sum2,
        mean: b_mean,
        m2: b_m2,
    };
    let merged = rgsafemath_core::weighted_chan_merge(a, b);
    Ok((
        merged.count,
        merged.w_sum,
        merged.w_sum2,
        merged.mean,
        merged.m2,
    ))
}

/// Certified sine of ``deg`` in degrees with exact quadrant and 30-degree reduction.
///
/// >>> rgsafemath.sin_deg_certified(30.0)
/// 0.5
#[pyfunction]
pub fn sin_deg_certified(deg: &Bound<'_, PyAny>) -> PyResult<f64> {
    Ok(rgsafemath_core::sin_deg_certified(extract_named(
        deg, "deg",
    )?))
}

/// Certified cosine of ``deg`` in degrees with exact quadrant and 30-degree reduction.
///
/// >>> rgsafemath.cos_deg_certified(120.0)
/// -0.5
#[pyfunction]
pub fn cos_deg_certified(deg: &Bound<'_, PyAny>) -> PyResult<f64> {
    Ok(rgsafemath_core::cos_deg_certified(extract_named(
        deg, "deg",
    )?))
}

/// Certified ``(sin_deg, cos_deg)`` of ``deg`` in degrees from one exact reduction.
///
/// >>> rgsafemath.sincos_deg_certified(90.0)
/// (1.0, 0.0)
#[pyfunction]
pub fn sincos_deg_certified(deg: &Bound<'_, PyAny>) -> PyResult<(f64, f64)> {
    Ok(rgsafemath_core::sincos_deg_certified(extract_named(
        deg, "deg",
    )?))
}

/// Cancellation-free certified difference ``erf(a) - erf(b)``.
///
/// >>> rgsafemath.erf_diff_certified(3.0, 3.0)
/// 0.0
#[pyfunction]
pub fn erf_diff_certified(a: &Bound<'_, PyAny>, b: &Bound<'_, PyAny>) -> PyResult<f64> {
    Ok(rgsafemath_core::erf_diff_certified(
        extract_named(a, "a")?,
        extract_named(b, "b")?,
    ))
}

/// Certified Ewald Coulomb splitting ``(erf(alpha * r) - erf(beta * r)) / r``.
///
/// >>> round(rgsafemath.ewald_split_lambda_certified(1.0, 0.0, 0.0), 6)
/// 1.128379
#[pyfunction]
pub fn ewald_split_lambda_certified(
    alpha: &Bound<'_, PyAny>,
    beta: &Bound<'_, PyAny>,
    r: &Bound<'_, PyAny>,
) -> PyResult<f64> {
    Ok(rgsafemath_core::ewald_split_lambda_certified(
        extract_named(alpha, "alpha")?,
        extract_named(beta, "beta")?,
        extract_named(r, "r")?,
    ))
}
