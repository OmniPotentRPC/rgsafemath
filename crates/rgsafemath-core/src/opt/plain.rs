// MIT License
// Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>

//! Optional plain SIMD norm and dot.
//!
//! Products accumulate with one rounding per add.
//! Each vector lane has a sum of its own, so the last bits of a result depend
//! on the vector length of the CPU. [`crate::dot2`], [`crate::repro_dot`] and
//! [`crate::blue_norm2`] give the same bits on every CPU.
//! A magnitude guard sends extreme vectors through a power-of-two scaling
//! so a finite result stays finite when the scaled sum does.
//! In-range lengths skip that guard and use a plain sum.

use crate::eft::dot_plain;
use crate::siam::{ldexp_f64, sqrt_f64};

/// Unbiased exponent `e` with `|x|` in `[0.5, 1) * 2^e`.
#[inline]
pub(super) fn frexp_exp(x: f64) -> i32 {
    let bits = x.abs().to_bits();
    let exp_raw = ((bits >> 52) & 0x7ff) as i32;
    if exp_raw == 0 {
        let norm = x.abs() * f64::from_bits(0x4350_0000_0000_0000);
        let e2 = ((norm.to_bits() >> 52) & 0x7ff) as i32;
        (e2 - 1022) - 54
    } else {
        exp_raw - 1022
    }
}

#[inline]
pub(super) fn ceil_log2(n: usize) -> u32 {
    if n <= 1 {
        0
    } else {
        usize::BITS - (n - 1).leading_zeros()
    }
}

/// `true` when `n * maxv^2` stays finite and the largest square stays normal.
#[inline]
pub(super) fn norm_band_ok(maxv: f64, n: usize) -> bool {
    if maxv <= 0.0 {
        return maxv == 0.0;
    }
    if !maxv.is_finite() {
        return false;
    }
    let exp = frexp_exp(maxv);
    if exp <= -511 {
        return false;
    }
    (2 * exp as i64) + i64::from(ceil_log2(n)) <= 1022
}

/// `true` when `n` products of the two maxima stay in the normal range.
#[inline]
pub(super) fn dot_band_ok(max_x: f64, max_y: f64, n: usize) -> bool {
    if max_x == 0.0 || max_y == 0.0 {
        return max_x.is_finite() && max_y.is_finite();
    }
    if !max_x.is_finite() || !max_y.is_finite() {
        return false;
    }
    let sum = i64::from(frexp_exp(max_x)) + i64::from(frexp_exp(max_y));
    if sum < -1020 {
        return false;
    }
    sum + i64::from(ceil_log2(n)) <= 1022
}

pub(super) fn scaled_sumsq(x: &[f64], exp: i32) -> f64 {
    let mut sum = 0.0_f64;
    for &v in x {
        let s = ldexp_f64(v, -exp);
        sum += s * s;
    }
    sum
}

pub(super) fn scaled_dot(x: &[f64], y: &[f64], ex: i32, ey: i32) -> f64 {
    let mut sum = 0.0_f64;
    for (&a, &b) in x.iter().zip(y.iter()) {
        sum += ldexp_f64(a, -ex) * ldexp_f64(b, -ey);
    }
    ldexp_f64(sum, ex.saturating_add(ey))
}

/// `2^480`. Three squares of this magnitude still sum to a finite value.
const NORM_FAST_MAX: f64 = f64::from_bits(((480 + 1023) as u64) << 52);
/// `2^-420`. Squares of smaller normals flush toward zero.
const NORM_FAST_MIN: f64 = f64::from_bits(((1023 - 420) as u64) << 52);
/// `2^800`. A plain sum of squares above this is near overflow.
const SUMSQ_FAST_MAX: f64 = f64::from_bits(((800 + 1023) as u64) << 52);
/// `2^-900`. Multiplied by `n`, this stays above a flushed square.
const SUMSQ_FAST_UNIT: f64 = f64::from_bits(((1023 - 900) as u64) << 52);
/// `2^400`. A product of two of these is finite for a short dot.
const DOT_FAST_MAX: f64 = f64::from_bits(((400 + 1023) as u64) << 52);
/// `2^-400`. A product of two of these stays normal.
const DOT_FAST_MIN: f64 = f64::from_bits(((1023 - 400) as u64) << 52);
/// `2^800` and `2^-800` bound a plain dot that did not overflow or flush.
const DOT_SUM_MAX: f64 = SUMSQ_FAST_MAX;
const DOT_SUM_MIN: f64 = f64::from_bits(((1023 - 800) as u64) << 52);

#[inline(always)]
pub(super) fn norm_sum_in_window(sum: f64, n: usize) -> bool {
    if sum <= 0.0 || !sum.is_finite() || sum > SUMSQ_FAST_MAX {
        return false;
    }
    // `1 << 40` does not fit in a 32-bit `usize`, so the cap is a `u64`.
    let scale = (n as u64).min(1u64 << 40) as f64;
    sum >= scale * SUMSQ_FAST_UNIT
}

#[inline(always)]
pub(super) fn dot_sum_in_window(sum: f64) -> bool {
    (DOT_SUM_MIN..=DOT_SUM_MAX).contains(&sum.abs())
}

#[inline(always)]
fn mag_in_norm_band(maxv: f64) -> bool {
    (NORM_FAST_MIN..=NORM_FAST_MAX).contains(&maxv)
}

#[inline(always)]
fn mag_in_dot_band(maxv: f64) -> bool {
    maxv == 0.0 || (DOT_FAST_MIN..=DOT_FAST_MAX).contains(&maxv)
}

fn finish_norm(x: &[f64], sum: f64, maxv: f64, nan: bool) -> f64 {
    if nan || maxv.is_nan() {
        return f64::NAN;
    }
    if maxv.is_infinite() {
        return f64::INFINITY;
    }
    if maxv == 0.0 {
        return 0.0;
    }
    if sum.is_finite() && norm_band_ok(maxv, x.len()) {
        return sqrt_f64(sum.max(0.0));
    }
    let exp = frexp_exp(maxv);
    ldexp_f64(sqrt_f64(scaled_sumsq(x, exp).max(0.0)), exp)
}

fn finish_dot(x: &[f64], y: &[f64], sum: f64, max_x: f64, max_y: f64, nan: bool) -> f64 {
    if nan || max_x.is_nan() || max_y.is_nan() {
        return f64::NAN;
    }
    if max_x.is_infinite() || max_y.is_infinite() {
        return dot_plain(x, y);
    }
    if max_x == 0.0 || max_y == 0.0 {
        if sum.is_nan() {
            return f64::NAN;
        }
        return 0.0;
    }
    if sum.is_finite() && dot_band_ok(max_x, max_y, x.len()) {
        return sum;
    }
    scaled_dot(x, y, frexp_exp(max_x), frexp_exp(max_y))
}

/// Optional Euclidean norm.
///
/// Squares accumulate without compensation.
/// Entries outside the normal band are scaled by a power of two first.
/// A `NaN` entry returns `NaN`.
/// An infinite entry returns positive infinity when every entry is free of `NaN`.
#[inline(always)]
#[must_use]
pub fn norm2_plain(x: &[f64]) -> f64 {
    match x {
        [] => 0.0,
        [a] => a.abs(),
        [a, b, c] => norm_three(*a, *b, *c),
        short if short.len() < 8 => norm_short(short),
        long => norm_long(long),
    }
}

/// Largest magnitude of three entries from their absolute bit patterns.
///
/// Unsigned integer order on those patterns is magnitude order.
#[inline(always)]
fn max_abs_bits3(a: f64, b: f64, c: f64) -> f64 {
    const ABS: u64 = 0x7fff_ffff_ffff_ffff;
    let ab = a.to_bits() & ABS;
    let bb = b.to_bits() & ABS;
    let cb = c.to_bits() & ABS;
    f64::from_bits(ab.max(bb).max(cb))
}

#[inline(always)]
fn norm_three(a: f64, b: f64, c: f64) -> f64 {
    let maxv = max_abs_bits3(a, b, c);
    let sum = a * a + b * b + c * c;
    if sum > 0.0 && sum.is_finite() && mag_in_norm_band(maxv) {
        return sqrt_f64(sum);
    }
    if maxv == 0.0 && sum == 0.0 {
        return 0.0;
    }
    finish_norm(&[a, b, c], sum, maxv, sum.is_nan())
}

#[inline(always)]
fn norm_short(x: &[f64]) -> f64 {
    let mut sum = 0.0_f64;
    let mut maxv = 0.0_f64;
    for &v in x {
        let a = v.abs();
        if a > maxv {
            maxv = a;
        }
        sum += v * v;
    }
    if sum > 0.0 && sum.is_finite() && mag_in_norm_band(maxv) {
        return sqrt_f64(sum);
    }
    if maxv == 0.0 && sum == 0.0 {
        return 0.0;
    }
    finish_norm(x, sum, maxv, sum.is_nan())
}

#[inline(never)]
pub(super) fn norm_long(x: &[f64]) -> f64 {
    let sum = sumsq_fast(x);
    if norm_sum_in_window(sum, x.len()) {
        return sqrt_f64(sum);
    }
    let (sum, maxv, nan) = sumsq_max(x);
    finish_norm(x, sum, maxv, nan)
}

/// Optional dot product.
///
/// Products accumulate without compensation.
/// A pair whose magnitudes leave the normal band is scaled by powers of two.
/// A `NaN` entry returns `NaN`, and so does a product of infinity and zero.
///
/// # Panics
///
/// Panics when the slices have different lengths.
#[inline(always)]
#[must_use]
pub fn dot_plain_simd(x: &[f64], y: &[f64]) -> f64 {
    assert_eq!(x.len(), y.len(), "dot_plain_simd: slice lengths differ");
    match x.len() {
        0 => 0.0,
        1 => dot_one(x[0], y[0]),
        3 => dot_three([x[0], x[1], x[2]], [y[0], y[1], y[2]]),
        n if n < 8 => dot_short(x, y),
        _ => dot_long(x, y),
    }
}

#[inline(always)]
fn dot_one(a: f64, b: f64) -> f64 {
    let ax = a.abs();
    let ay = b.abs();
    if ax == 0.0 || ay == 0.0 {
        if a.is_nan() || b.is_nan() || ax.is_infinite() || ay.is_infinite() {
            return f64::NAN;
        }
        return 0.0;
    }
    let sum = a * b;
    if sum.is_finite() && mag_in_dot_band(ax) && mag_in_dot_band(ay) {
        return sum;
    }
    finish_dot(&[a], &[b], sum, ax, ay, sum.is_nan())
}

#[inline(always)]
fn dot_three(x: [f64; 3], y: [f64; 3]) -> f64 {
    let max_x = max_abs_bits3(x[0], x[1], x[2]);
    let max_y = max_abs_bits3(y[0], y[1], y[2]);
    let mut sum = 0.0_f64;
    for i in 0..3 {
        sum += x[i] * y[i];
    }
    if sum.is_finite() && mag_in_dot_band(max_x) && mag_in_dot_band(max_y) {
        return sum;
    }
    finish_dot(&x, &y, sum, max_x, max_y, false)
}

#[inline(always)]
fn dot_short(x: &[f64], y: &[f64]) -> f64 {
    let mut sum = 0.0_f64;
    let mut max_x = 0.0_f64;
    let mut max_y = 0.0_f64;
    for (&a, &b) in x.iter().zip(y.iter()) {
        let ax = a.abs();
        let ay = b.abs();
        if ax > max_x {
            max_x = ax;
        }
        if ay > max_y {
            max_y = ay;
        }
        sum += a * b;
    }
    if sum.is_finite() && mag_in_dot_band(max_x) && mag_in_dot_band(max_y) {
        return sum;
    }
    finish_dot(x, y, sum, max_x, max_y, false)
}

#[inline(never)]
pub(super) fn dot_long(x: &[f64], y: &[f64]) -> f64 {
    let sum = dot_fast(x, y);
    if dot_sum_in_window(sum) {
        return sum;
    }
    let (sum, max_x, max_y, nan) = dot_max(x, y);
    finish_dot(x, y, sum, max_x, max_y, nan)
}

pub(super) fn sumsq_fast(x: &[f64]) -> f64 {
    #[cfg(all(feature = "std", target_arch = "x86_64"))]
    {
        if std::is_x86_feature_detected!("avx512f") {
            // Safety: the runtime check confirmed AVX-512F.
            return unsafe { sumsq_fast_avx512(x) };
        }
        if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
            // Safety: the runtime check confirmed AVX2 and FMA.
            return unsafe { sumsq_fast_avx2(x) };
        }
    }
    sumsq_fast_scalar(x)
}

pub(super) fn dot_fast(x: &[f64], y: &[f64]) -> f64 {
    #[cfg(all(feature = "std", target_arch = "x86_64"))]
    {
        if std::is_x86_feature_detected!("avx512f") {
            // Safety: the runtime check confirmed AVX-512F.
            return unsafe { dot_fast_avx512(x, y) };
        }
        if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
            // Safety: the runtime check confirmed AVX2 and FMA.
            return unsafe { dot_fast_avx2(x, y) };
        }
    }
    dot_fast_scalar(x, y)
}

fn sumsq_fast_scalar(x: &[f64]) -> f64 {
    let mut s0 = 0.0_f64;
    let mut s1 = 0.0_f64;
    let mut s2 = 0.0_f64;
    let mut s3 = 0.0_f64;
    let mut i = 0usize;
    while i + 4 <= x.len() {
        s0 += x[i] * x[i];
        s1 += x[i + 1] * x[i + 1];
        s2 += x[i + 2] * x[i + 2];
        s3 += x[i + 3] * x[i + 3];
        i += 4;
    }
    let mut sum = (s0 + s1) + (s2 + s3);
    while i < x.len() {
        sum += x[i] * x[i];
        i += 1;
    }
    sum
}

fn dot_fast_scalar(x: &[f64], y: &[f64]) -> f64 {
    let mut s0 = 0.0_f64;
    let mut s1 = 0.0_f64;
    let mut s2 = 0.0_f64;
    let mut s3 = 0.0_f64;
    let mut i = 0usize;
    while i + 4 <= x.len() {
        s0 += x[i] * y[i];
        s1 += x[i + 1] * y[i + 1];
        s2 += x[i + 2] * y[i + 2];
        s3 += x[i + 3] * y[i + 3];
        i += 4;
    }
    let mut sum = (s0 + s1) + (s2 + s3);
    while i < x.len() {
        sum += x[i] * y[i];
        i += 1;
    }
    sum
}

fn sumsq_max(x: &[f64]) -> (f64, f64, bool) {
    #[cfg(all(feature = "std", target_arch = "x86_64"))]
    {
        if x.len() >= 8 && std::is_x86_feature_detected!("avx512f") {
            // Safety: the runtime check confirmed AVX-512F.
            return unsafe { sumsq_max_avx512(x) };
        }
        if x.len() >= 8
            && std::is_x86_feature_detected!("avx2")
            && std::is_x86_feature_detected!("fma")
        {
            // Safety: the runtime check confirmed AVX2 and FMA.
            return unsafe { sumsq_max_avx2(x) };
        }
    }
    sumsq_max_scalar(x)
}

fn dot_max(x: &[f64], y: &[f64]) -> (f64, f64, f64, bool) {
    #[cfg(all(feature = "std", target_arch = "x86_64"))]
    {
        if x.len() >= 8 && std::is_x86_feature_detected!("avx512f") {
            // Safety: the runtime check confirmed AVX-512F.
            return unsafe { dot_max_avx512(x, y) };
        }
        if x.len() >= 8
            && std::is_x86_feature_detected!("avx2")
            && std::is_x86_feature_detected!("fma")
        {
            // Safety: the runtime check confirmed AVX2 and FMA.
            return unsafe { dot_max_avx2(x, y) };
        }
    }
    dot_max_scalar(x, y)
}

fn sumsq_max_scalar(x: &[f64]) -> (f64, f64, bool) {
    let mut sum = 0.0_f64;
    let mut maxv = 0.0_f64;
    let mut nan = false;
    for &v in x {
        if v.is_nan() {
            nan = true;
        }
        let absv = v.abs();
        if absv > maxv {
            maxv = absv;
        }
        sum += v * v;
    }
    (sum, maxv, nan)
}

fn dot_max_scalar(x: &[f64], y: &[f64]) -> (f64, f64, f64, bool) {
    let mut sum = 0.0_f64;
    let mut max_x = 0.0_f64;
    let mut max_y = 0.0_f64;
    let mut nan = false;
    for (&a, &b) in x.iter().zip(y.iter()) {
        if a.is_nan() || b.is_nan() {
            nan = true;
        }
        let ax = a.abs();
        let ay = b.abs();
        if ax > max_x {
            max_x = ax;
        }
        if ay > max_y {
            max_y = ay;
        }
        sum += a * b;
    }
    (sum, max_x, max_y, nan)
}

#[cfg(all(feature = "std", target_arch = "x86_64"))]
#[target_feature(enable = "avx512f")]
pub(super) unsafe fn hsum512(v: core::arch::x86_64::__m512d) -> f64 {
    use core::arch::x86_64::{
        _mm_add_pd, _mm_add_sd, _mm_cvtsd_f64, _mm_unpackhi_pd, _mm256_add_pd,
        _mm256_castpd256_pd128, _mm256_extractf128_pd, _mm512_castpd512_pd256,
        _mm512_extractf64x4_pd,
    };
    let lo = _mm512_castpd512_pd256(v);
    let hi = _mm512_extractf64x4_pd(v, 1);
    let s256 = _mm256_add_pd(lo, hi);
    let lo128 = _mm256_castpd256_pd128(s256);
    let hi128 = _mm256_extractf128_pd(s256, 1);
    let s128 = _mm_add_pd(lo128, hi128);
    let hi64 = _mm_unpackhi_pd(s128, s128);
    _mm_cvtsd_f64(_mm_add_sd(s128, hi64))
}

#[cfg(all(feature = "std", target_arch = "x86_64"))]
#[target_feature(enable = "avx512f")]
unsafe fn sumsq_fast_avx512(x: &[f64]) -> f64 {
    use core::arch::x86_64::{_mm512_add_pd, _mm512_fmadd_pd, _mm512_loadu_pd, _mm512_setzero_pd};

    let n = x.len();
    let ptr = x.as_ptr();
    let mut s0 = _mm512_setzero_pd();
    let mut s1 = _mm512_setzero_pd();
    let mut s2 = _mm512_setzero_pd();
    let mut s3 = _mm512_setzero_pd();
    let mut s4 = _mm512_setzero_pd();
    let mut s5 = _mm512_setzero_pd();
    let mut s6 = _mm512_setzero_pd();
    let mut s7 = _mm512_setzero_pd();
    let mut i = 0usize;
    while i + 64 <= n {
        let a0 = unsafe { _mm512_loadu_pd(ptr.add(i)) };
        let a1 = unsafe { _mm512_loadu_pd(ptr.add(i + 8)) };
        let a2 = unsafe { _mm512_loadu_pd(ptr.add(i + 16)) };
        let a3 = unsafe { _mm512_loadu_pd(ptr.add(i + 24)) };
        let a4 = unsafe { _mm512_loadu_pd(ptr.add(i + 32)) };
        let a5 = unsafe { _mm512_loadu_pd(ptr.add(i + 40)) };
        let a6 = unsafe { _mm512_loadu_pd(ptr.add(i + 48)) };
        let a7 = unsafe { _mm512_loadu_pd(ptr.add(i + 56)) };
        s0 = _mm512_fmadd_pd(a0, a0, s0);
        s1 = _mm512_fmadd_pd(a1, a1, s1);
        s2 = _mm512_fmadd_pd(a2, a2, s2);
        s3 = _mm512_fmadd_pd(a3, a3, s3);
        s4 = _mm512_fmadd_pd(a4, a4, s4);
        s5 = _mm512_fmadd_pd(a5, a5, s5);
        s6 = _mm512_fmadd_pd(a6, a6, s6);
        s7 = _mm512_fmadd_pd(a7, a7, s7);
        i += 64;
    }
    while i + 8 <= n {
        let a0 = unsafe { _mm512_loadu_pd(ptr.add(i)) };
        s0 = _mm512_fmadd_pd(a0, a0, s0);
        i += 8;
    }
    s0 = _mm512_add_pd(s0, s1);
    s2 = _mm512_add_pd(s2, s3);
    s4 = _mm512_add_pd(s4, s5);
    s6 = _mm512_add_pd(s6, s7);
    s0 = _mm512_add_pd(s0, s2);
    s4 = _mm512_add_pd(s4, s6);
    let mut sum = unsafe { hsum512(_mm512_add_pd(s0, s4)) };
    while i < n {
        let v = unsafe { *ptr.add(i) };
        sum = v.mul_add(v, sum);
        i += 1;
    }
    sum
}

#[cfg(all(feature = "std", target_arch = "x86_64"))]
#[target_feature(enable = "avx512f")]
unsafe fn dot_fast_avx512(x: &[f64], y: &[f64]) -> f64 {
    use core::arch::x86_64::{_mm512_add_pd, _mm512_fmadd_pd, _mm512_loadu_pd, _mm512_setzero_pd};

    let n = x.len();
    let px = x.as_ptr();
    let py = y.as_ptr();
    let mut s0 = _mm512_setzero_pd();
    let mut s1 = _mm512_setzero_pd();
    let mut s2 = _mm512_setzero_pd();
    let mut s3 = _mm512_setzero_pd();
    let mut s4 = _mm512_setzero_pd();
    let mut s5 = _mm512_setzero_pd();
    let mut s6 = _mm512_setzero_pd();
    let mut s7 = _mm512_setzero_pd();
    let mut i = 0usize;
    while i + 64 <= n {
        let a0 = unsafe { _mm512_loadu_pd(px.add(i)) };
        let a1 = unsafe { _mm512_loadu_pd(px.add(i + 8)) };
        let a2 = unsafe { _mm512_loadu_pd(px.add(i + 16)) };
        let a3 = unsafe { _mm512_loadu_pd(px.add(i + 24)) };
        let a4 = unsafe { _mm512_loadu_pd(px.add(i + 32)) };
        let a5 = unsafe { _mm512_loadu_pd(px.add(i + 40)) };
        let a6 = unsafe { _mm512_loadu_pd(px.add(i + 48)) };
        let a7 = unsafe { _mm512_loadu_pd(px.add(i + 56)) };
        s0 = _mm512_fmadd_pd(a0, unsafe { _mm512_loadu_pd(py.add(i)) }, s0);
        s1 = _mm512_fmadd_pd(a1, unsafe { _mm512_loadu_pd(py.add(i + 8)) }, s1);
        s2 = _mm512_fmadd_pd(a2, unsafe { _mm512_loadu_pd(py.add(i + 16)) }, s2);
        s3 = _mm512_fmadd_pd(a3, unsafe { _mm512_loadu_pd(py.add(i + 24)) }, s3);
        s4 = _mm512_fmadd_pd(a4, unsafe { _mm512_loadu_pd(py.add(i + 32)) }, s4);
        s5 = _mm512_fmadd_pd(a5, unsafe { _mm512_loadu_pd(py.add(i + 40)) }, s5);
        s6 = _mm512_fmadd_pd(a6, unsafe { _mm512_loadu_pd(py.add(i + 48)) }, s6);
        s7 = _mm512_fmadd_pd(a7, unsafe { _mm512_loadu_pd(py.add(i + 56)) }, s7);
        i += 64;
    }
    while i + 8 <= n {
        let a0 = unsafe { _mm512_loadu_pd(px.add(i)) };
        s0 = _mm512_fmadd_pd(a0, unsafe { _mm512_loadu_pd(py.add(i)) }, s0);
        i += 8;
    }
    s0 = _mm512_add_pd(s0, s1);
    s2 = _mm512_add_pd(s2, s3);
    s4 = _mm512_add_pd(s4, s5);
    s6 = _mm512_add_pd(s6, s7);
    s0 = _mm512_add_pd(s0, s2);
    s4 = _mm512_add_pd(s4, s6);
    let mut sum = unsafe { hsum512(_mm512_add_pd(s0, s4)) };
    while i < n {
        let a = unsafe { *px.add(i) };
        let b = unsafe { *py.add(i) };
        sum = a.mul_add(b, sum);
        i += 1;
    }
    sum
}

#[cfg(all(feature = "std", target_arch = "x86_64"))]
#[target_feature(enable = "avx2,fma")]
pub(super) unsafe fn hsum256(v: core::arch::x86_64::__m256d) -> f64 {
    use core::arch::x86_64::{
        _mm_add_pd, _mm_add_sd, _mm_cvtsd_f64, _mm_unpackhi_pd, _mm256_castpd256_pd128,
        _mm256_extractf128_pd,
    };
    let lo = _mm256_castpd256_pd128(v);
    let hi = _mm256_extractf128_pd(v, 1);
    let s = _mm_add_pd(lo, hi);
    let hi64 = _mm_unpackhi_pd(s, s);
    _mm_cvtsd_f64(_mm_add_sd(s, hi64))
}

#[cfg(all(feature = "std", target_arch = "x86_64"))]
#[target_feature(enable = "avx2,fma")]
unsafe fn sumsq_fast_avx2(x: &[f64]) -> f64 {
    use core::arch::x86_64::{_mm256_add_pd, _mm256_fmadd_pd, _mm256_loadu_pd, _mm256_setzero_pd};

    let n = x.len();
    let ptr = x.as_ptr();
    let mut s0 = _mm256_setzero_pd();
    let mut s1 = _mm256_setzero_pd();
    let mut s2 = _mm256_setzero_pd();
    let mut s3 = _mm256_setzero_pd();
    let mut i = 0usize;
    while i + 16 <= n {
        let a0 = unsafe { _mm256_loadu_pd(ptr.add(i)) };
        let a1 = unsafe { _mm256_loadu_pd(ptr.add(i + 4)) };
        let a2 = unsafe { _mm256_loadu_pd(ptr.add(i + 8)) };
        let a3 = unsafe { _mm256_loadu_pd(ptr.add(i + 12)) };
        s0 = _mm256_fmadd_pd(a0, a0, s0);
        s1 = _mm256_fmadd_pd(a1, a1, s1);
        s2 = _mm256_fmadd_pd(a2, a2, s2);
        s3 = _mm256_fmadd_pd(a3, a3, s3);
        i += 16;
    }
    while i + 4 <= n {
        let a0 = unsafe { _mm256_loadu_pd(ptr.add(i)) };
        s0 = _mm256_fmadd_pd(a0, a0, s0);
        i += 4;
    }
    s0 = _mm256_add_pd(s0, s1);
    s2 = _mm256_add_pd(s2, s3);
    let mut sum = unsafe { hsum256(_mm256_add_pd(s0, s2)) };
    while i < n {
        let v = unsafe { *ptr.add(i) };
        sum = v.mul_add(v, sum);
        i += 1;
    }
    sum
}

#[cfg(all(feature = "std", target_arch = "x86_64"))]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_fast_avx2(x: &[f64], y: &[f64]) -> f64 {
    use core::arch::x86_64::{_mm256_add_pd, _mm256_fmadd_pd, _mm256_loadu_pd, _mm256_setzero_pd};

    let n = x.len();
    let px = x.as_ptr();
    let py = y.as_ptr();
    let mut s0 = _mm256_setzero_pd();
    let mut s1 = _mm256_setzero_pd();
    let mut s2 = _mm256_setzero_pd();
    let mut s3 = _mm256_setzero_pd();
    let mut i = 0usize;
    while i + 16 <= n {
        let a0 = unsafe { _mm256_loadu_pd(px.add(i)) };
        let a1 = unsafe { _mm256_loadu_pd(px.add(i + 4)) };
        let a2 = unsafe { _mm256_loadu_pd(px.add(i + 8)) };
        let a3 = unsafe { _mm256_loadu_pd(px.add(i + 12)) };
        s0 = _mm256_fmadd_pd(a0, unsafe { _mm256_loadu_pd(py.add(i)) }, s0);
        s1 = _mm256_fmadd_pd(a1, unsafe { _mm256_loadu_pd(py.add(i + 4)) }, s1);
        s2 = _mm256_fmadd_pd(a2, unsafe { _mm256_loadu_pd(py.add(i + 8)) }, s2);
        s3 = _mm256_fmadd_pd(a3, unsafe { _mm256_loadu_pd(py.add(i + 12)) }, s3);
        i += 16;
    }
    while i + 4 <= n {
        let a0 = unsafe { _mm256_loadu_pd(px.add(i)) };
        s0 = _mm256_fmadd_pd(a0, unsafe { _mm256_loadu_pd(py.add(i)) }, s0);
        i += 4;
    }
    s0 = _mm256_add_pd(s0, s1);
    s2 = _mm256_add_pd(s2, s3);
    let mut sum = unsafe { hsum256(_mm256_add_pd(s0, s2)) };
    while i < n {
        let a = unsafe { *px.add(i) };
        let b = unsafe { *py.add(i) };
        sum = a.mul_add(b, sum);
        i += 1;
    }
    sum
}

#[cfg(all(feature = "std", target_arch = "x86_64"))]
#[target_feature(enable = "avx512f")]
unsafe fn sumsq_max_avx512(x: &[f64]) -> (f64, f64, bool) {
    use core::arch::x86_64::{
        _CMP_UNORD_Q, _mm512_add_pd, _mm512_and_si512, _mm512_castpd_si512, _mm512_castsi512_pd,
        _mm512_cmp_pd_mask, _mm512_fmadd_pd, _mm512_loadu_pd, _mm512_max_pd, _mm512_set1_epi64,
        _mm512_setzero_pd, _mm512_storeu_pd,
    };

    let n = x.len();
    let ptr = x.as_ptr();
    let abs_mask = _mm512_set1_epi64(0x7fff_ffff_ffff_ffff_u64 as i64);
    let mut s0 = _mm512_setzero_pd();
    let mut s1 = _mm512_setzero_pd();
    let mut m0 = _mm512_setzero_pd();
    let mut m1 = _mm512_setzero_pd();
    let mut nan = false;
    let mut i = 0usize;
    while i + 16 <= n {
        let a0 = unsafe { _mm512_loadu_pd(ptr.add(i)) };
        let a1 = unsafe { _mm512_loadu_pd(ptr.add(i + 8)) };
        nan |= _mm512_cmp_pd_mask(a0, a0, _CMP_UNORD_Q) != 0;
        nan |= _mm512_cmp_pd_mask(a1, a1, _CMP_UNORD_Q) != 0;
        let b0 = _mm512_castsi512_pd(_mm512_and_si512(_mm512_castpd_si512(a0), abs_mask));
        let b1 = _mm512_castsi512_pd(_mm512_and_si512(_mm512_castpd_si512(a1), abs_mask));
        m0 = _mm512_max_pd(m0, b0);
        m1 = _mm512_max_pd(m1, b1);
        s0 = _mm512_fmadd_pd(a0, a0, s0);
        s1 = _mm512_fmadd_pd(a1, a1, s1);
        i += 16;
    }
    if i + 8 <= n {
        let a0 = unsafe { _mm512_loadu_pd(ptr.add(i)) };
        nan |= _mm512_cmp_pd_mask(a0, a0, _CMP_UNORD_Q) != 0;
        let b0 = _mm512_castsi512_pd(_mm512_and_si512(_mm512_castpd_si512(a0), abs_mask));
        m0 = _mm512_max_pd(m0, b0);
        s0 = _mm512_fmadd_pd(a0, a0, s0);
        i += 8;
    }
    s0 = _mm512_add_pd(s0, s1);
    m0 = _mm512_max_pd(m0, m1);
    let mut sums = [0.0_f64; 8];
    let mut maxs = [0.0_f64; 8];
    unsafe {
        _mm512_storeu_pd(sums.as_mut_ptr(), s0);
        _mm512_storeu_pd(maxs.as_mut_ptr(), m0);
    }
    let mut sum = 0.0_f64;
    let mut maxv = 0.0_f64;
    for k in 0..8 {
        sum += sums[k];
        if maxs[k] > maxv {
            maxv = maxs[k];
        }
    }
    while i < n {
        let v = unsafe { *ptr.add(i) };
        if v.is_nan() {
            nan = true;
        }
        let absv = v.abs();
        if absv > maxv {
            maxv = absv;
        }
        sum += v * v;
        i += 1;
    }
    (sum, maxv, nan)
}

#[cfg(all(feature = "std", target_arch = "x86_64"))]
#[target_feature(enable = "avx512f")]
unsafe fn dot_max_avx512(x: &[f64], y: &[f64]) -> (f64, f64, f64, bool) {
    use core::arch::x86_64::{
        _CMP_UNORD_Q, _mm512_add_pd, _mm512_and_si512, _mm512_castpd_si512, _mm512_castsi512_pd,
        _mm512_cmp_pd_mask, _mm512_fmadd_pd, _mm512_loadu_pd, _mm512_max_pd, _mm512_set1_epi64,
        _mm512_setzero_pd, _mm512_storeu_pd,
    };

    let n = x.len();
    let px = x.as_ptr();
    let py = y.as_ptr();
    let abs_mask = _mm512_set1_epi64(0x7fff_ffff_ffff_ffff_u64 as i64);
    let mut s0 = _mm512_setzero_pd();
    let mut s1 = _mm512_setzero_pd();
    let mut mx0 = _mm512_setzero_pd();
    let mut mx1 = _mm512_setzero_pd();
    let mut my0 = _mm512_setzero_pd();
    let mut my1 = _mm512_setzero_pd();
    let mut nan = false;
    let mut i = 0usize;
    while i + 16 <= n {
        let a0 = unsafe { _mm512_loadu_pd(px.add(i)) };
        let b0 = unsafe { _mm512_loadu_pd(py.add(i)) };
        let a1 = unsafe { _mm512_loadu_pd(px.add(i + 8)) };
        let b1 = unsafe { _mm512_loadu_pd(py.add(i + 8)) };
        nan |= _mm512_cmp_pd_mask(a0, a0, _CMP_UNORD_Q) != 0;
        nan |= _mm512_cmp_pd_mask(b0, b0, _CMP_UNORD_Q) != 0;
        nan |= _mm512_cmp_pd_mask(a1, a1, _CMP_UNORD_Q) != 0;
        nan |= _mm512_cmp_pd_mask(b1, b1, _CMP_UNORD_Q) != 0;
        let ax0 = _mm512_castsi512_pd(_mm512_and_si512(_mm512_castpd_si512(a0), abs_mask));
        let ay0 = _mm512_castsi512_pd(_mm512_and_si512(_mm512_castpd_si512(b0), abs_mask));
        let ax1 = _mm512_castsi512_pd(_mm512_and_si512(_mm512_castpd_si512(a1), abs_mask));
        let ay1 = _mm512_castsi512_pd(_mm512_and_si512(_mm512_castpd_si512(b1), abs_mask));
        mx0 = _mm512_max_pd(mx0, ax0);
        my0 = _mm512_max_pd(my0, ay0);
        mx1 = _mm512_max_pd(mx1, ax1);
        my1 = _mm512_max_pd(my1, ay1);
        s0 = _mm512_fmadd_pd(a0, b0, s0);
        s1 = _mm512_fmadd_pd(a1, b1, s1);
        i += 16;
    }
    if i + 8 <= n {
        let a0 = unsafe { _mm512_loadu_pd(px.add(i)) };
        let b0 = unsafe { _mm512_loadu_pd(py.add(i)) };
        nan |= _mm512_cmp_pd_mask(a0, a0, _CMP_UNORD_Q) != 0;
        nan |= _mm512_cmp_pd_mask(b0, b0, _CMP_UNORD_Q) != 0;
        let ax0 = _mm512_castsi512_pd(_mm512_and_si512(_mm512_castpd_si512(a0), abs_mask));
        let ay0 = _mm512_castsi512_pd(_mm512_and_si512(_mm512_castpd_si512(b0), abs_mask));
        mx0 = _mm512_max_pd(mx0, ax0);
        my0 = _mm512_max_pd(my0, ay0);
        s0 = _mm512_fmadd_pd(a0, b0, s0);
        i += 8;
    }
    s0 = _mm512_add_pd(s0, s1);
    mx0 = _mm512_max_pd(mx0, mx1);
    my0 = _mm512_max_pd(my0, my1);
    let mut sums = [0.0_f64; 8];
    let mut xs = [0.0_f64; 8];
    let mut ys = [0.0_f64; 8];
    unsafe {
        _mm512_storeu_pd(sums.as_mut_ptr(), s0);
        _mm512_storeu_pd(xs.as_mut_ptr(), mx0);
        _mm512_storeu_pd(ys.as_mut_ptr(), my0);
    }
    let mut sum = 0.0_f64;
    let mut max_x = 0.0_f64;
    let mut max_y = 0.0_f64;
    for k in 0..8 {
        sum += sums[k];
        if xs[k] > max_x {
            max_x = xs[k];
        }
        if ys[k] > max_y {
            max_y = ys[k];
        }
    }
    while i < n {
        let a = unsafe { *px.add(i) };
        let b = unsafe { *py.add(i) };
        if a.is_nan() || b.is_nan() {
            nan = true;
        }
        let ax = a.abs();
        let ay = b.abs();
        if ax > max_x {
            max_x = ax;
        }
        if ay > max_y {
            max_y = ay;
        }
        sum += a * b;
        i += 1;
    }
    (sum, max_x, max_y, nan)
}

#[cfg(all(feature = "std", target_arch = "x86_64"))]
#[target_feature(enable = "avx2,fma")]
unsafe fn sumsq_max_avx2(x: &[f64]) -> (f64, f64, bool) {
    use core::arch::x86_64::{
        _CMP_UNORD_Q, _mm256_add_pd, _mm256_andnot_pd, _mm256_cmp_pd, _mm256_fmadd_pd,
        _mm256_loadu_pd, _mm256_max_pd, _mm256_movemask_pd, _mm256_set1_pd, _mm256_setzero_pd,
        _mm256_storeu_pd,
    };

    let n = x.len();
    let ptr = x.as_ptr();
    let sign = _mm256_set1_pd(-0.0);
    let mut s0 = _mm256_setzero_pd();
    let mut s1 = _mm256_setzero_pd();
    let mut m0 = _mm256_setzero_pd();
    let mut m1 = _mm256_setzero_pd();
    let mut nan = false;
    let mut i = 0usize;
    while i + 8 <= n {
        let a0 = unsafe { _mm256_loadu_pd(ptr.add(i)) };
        let a1 = unsafe { _mm256_loadu_pd(ptr.add(i + 4)) };
        nan |= _mm256_movemask_pd(_mm256_cmp_pd(a0, a0, _CMP_UNORD_Q)) != 0;
        nan |= _mm256_movemask_pd(_mm256_cmp_pd(a1, a1, _CMP_UNORD_Q)) != 0;
        m0 = _mm256_max_pd(m0, _mm256_andnot_pd(sign, a0));
        m1 = _mm256_max_pd(m1, _mm256_andnot_pd(sign, a1));
        s0 = _mm256_fmadd_pd(a0, a0, s0);
        s1 = _mm256_fmadd_pd(a1, a1, s1);
        i += 8;
    }
    s0 = _mm256_add_pd(s0, s1);
    m0 = _mm256_max_pd(m0, m1);
    let mut sums = [0.0_f64; 4];
    let mut maxs = [0.0_f64; 4];
    unsafe {
        _mm256_storeu_pd(sums.as_mut_ptr(), s0);
        _mm256_storeu_pd(maxs.as_mut_ptr(), m0);
    }
    let mut sum = 0.0_f64;
    let mut maxv = 0.0_f64;
    for k in 0..4 {
        sum += sums[k];
        if maxs[k] > maxv {
            maxv = maxs[k];
        }
    }
    while i < n {
        let v = unsafe { *ptr.add(i) };
        if v.is_nan() {
            nan = true;
        }
        let absv = v.abs();
        if absv > maxv {
            maxv = absv;
        }
        sum += v * v;
        i += 1;
    }
    (sum, maxv, nan)
}

#[cfg(all(feature = "std", target_arch = "x86_64"))]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_max_avx2(x: &[f64], y: &[f64]) -> (f64, f64, f64, bool) {
    use core::arch::x86_64::{
        _CMP_UNORD_Q, _mm256_add_pd, _mm256_andnot_pd, _mm256_cmp_pd, _mm256_fmadd_pd,
        _mm256_loadu_pd, _mm256_max_pd, _mm256_movemask_pd, _mm256_set1_pd, _mm256_setzero_pd,
        _mm256_storeu_pd,
    };

    let n = x.len();
    let px = x.as_ptr();
    let py = y.as_ptr();
    let sign = _mm256_set1_pd(-0.0);
    let mut s0 = _mm256_setzero_pd();
    let mut s1 = _mm256_setzero_pd();
    let mut mx0 = _mm256_setzero_pd();
    let mut mx1 = _mm256_setzero_pd();
    let mut my0 = _mm256_setzero_pd();
    let mut my1 = _mm256_setzero_pd();
    let mut nan = false;
    let mut i = 0usize;
    while i + 8 <= n {
        let a0 = unsafe { _mm256_loadu_pd(px.add(i)) };
        let b0 = unsafe { _mm256_loadu_pd(py.add(i)) };
        let a1 = unsafe { _mm256_loadu_pd(px.add(i + 4)) };
        let b1 = unsafe { _mm256_loadu_pd(py.add(i + 4)) };
        nan |= _mm256_movemask_pd(_mm256_cmp_pd(a0, a0, _CMP_UNORD_Q)) != 0;
        nan |= _mm256_movemask_pd(_mm256_cmp_pd(b0, b0, _CMP_UNORD_Q)) != 0;
        nan |= _mm256_movemask_pd(_mm256_cmp_pd(a1, a1, _CMP_UNORD_Q)) != 0;
        nan |= _mm256_movemask_pd(_mm256_cmp_pd(b1, b1, _CMP_UNORD_Q)) != 0;
        mx0 = _mm256_max_pd(mx0, _mm256_andnot_pd(sign, a0));
        my0 = _mm256_max_pd(my0, _mm256_andnot_pd(sign, b0));
        mx1 = _mm256_max_pd(mx1, _mm256_andnot_pd(sign, a1));
        my1 = _mm256_max_pd(my1, _mm256_andnot_pd(sign, b1));
        s0 = _mm256_fmadd_pd(a0, b0, s0);
        s1 = _mm256_fmadd_pd(a1, b1, s1);
        i += 8;
    }
    s0 = _mm256_add_pd(s0, s1);
    mx0 = _mm256_max_pd(mx0, mx1);
    my0 = _mm256_max_pd(my0, my1);
    let mut sums = [0.0_f64; 4];
    let mut xs = [0.0_f64; 4];
    let mut ys = [0.0_f64; 4];
    unsafe {
        _mm256_storeu_pd(sums.as_mut_ptr(), s0);
        _mm256_storeu_pd(xs.as_mut_ptr(), mx0);
        _mm256_storeu_pd(ys.as_mut_ptr(), my0);
    }
    let mut sum = 0.0_f64;
    let mut max_x = 0.0_f64;
    let mut max_y = 0.0_f64;
    for k in 0..4 {
        sum += sums[k];
        if xs[k] > max_x {
            max_x = xs[k];
        }
        if ys[k] > max_y {
            max_y = ys[k];
        }
    }
    while i < n {
        let a = unsafe { *px.add(i) };
        let b = unsafe { *py.add(i) };
        if a.is_nan() || b.is_nan() {
            nan = true;
        }
        let ax = a.abs();
        let ay = b.abs();
        if ax > max_x {
            max_x = ax;
        }
        if ay > max_y {
            max_y = ay;
        }
        sum += a * b;
        i += 1;
    }
    (sum, max_x, max_y, nan)
}

#[cfg(test)]
mod tests {
    use super::{dot_plain_simd, frexp_exp, norm2_plain};
    use alloc::vec;

    fn rel(a: f64, b: f64) -> f64 {
        if a.to_bits() == b.to_bits() {
            return 0.0;
        }
        let scale = a.abs().max(b.abs());
        if scale == 0.0 {
            return (a - b).abs();
        }
        (a - b).abs() / scale
    }

    #[test]
    fn frexp_matches_the_binary_window() {
        assert_eq!(frexp_exp(1.0), 1);
        assert_eq!(frexp_exp(0.5), 0);
        assert_eq!(frexp_exp(2.0_f64.powi(-511)), -510);
        assert_eq!(frexp_exp(f64::from_bits(1)), -1073);
    }

    #[test]
    fn plain_norm_covers_exact_extremes_and_nonfinite() {
        assert_eq!(norm2_plain(&[]), 0.0);
        assert_eq!(norm2_plain(&[0.0, -0.0]), 0.0);
        assert_eq!(norm2_plain(&[3.0, -4.0]), 5.0);
        assert_eq!(norm2_plain(&[2.0_f64.powi(-1000)]), 2.0_f64.powi(-1000));
        assert_eq!(norm2_plain(&[f64::from_bits(1)]), f64::from_bits(1));
        let huge = norm2_plain(&[3.0e307, 4.0e307]);
        assert!(rel(huge, 5.0e307) < 1e-15, "{huge}");
        let tiny = norm2_plain(&[3.0e-200, -4.0e-200]);
        assert!(rel(tiny, 5.0e-200) < 1e-15, "{tiny}");
        assert!(norm2_plain(&[1.0, f64::NAN]).is_nan());
        assert!(norm2_plain(&[f64::INFINITY, f64::NAN]).is_nan());
        assert_eq!(norm2_plain(&[1.0, f64::NEG_INFINITY]), f64::INFINITY);
    }

    #[test]
    fn plain_dot_covers_scaling_and_nonfinite_products() {
        assert_eq!(dot_plain_simd(&[], &[]), 0.0);
        assert_eq!(dot_plain_simd(&[1.0, 2.0, 3.0], &[4.0, 5.0, 6.0]), 32.0);
        assert_eq!(dot_plain_simd(&[0.0, -0.0], &[1.0e200, -1.0e200]), 0.0);
        let cancel = dot_plain_simd(&[1.0e200, 1.0e200], &[1.0e200, -1.0e200]);
        assert_eq!(cancel, 0.0);
        let tiny = dot_plain_simd(&[1.0e-200], &[2.0e-200]);
        assert!(rel(tiny, 2.0e-400) < 1e-15 || tiny == 2.0e-400, "{tiny}");
        assert!(dot_plain_simd(&[f64::INFINITY], &[0.0]).is_nan());
        assert!(dot_plain_simd(&[f64::NAN], &[1.0]).is_nan());
        assert!(dot_plain_simd(&[f64::NAN, 1.0], &[1.0, 1.0]).is_nan());
        assert!(dot_plain_simd(&[f64::NAN, 0.0], &[1.0, 1.0]).is_nan());
        assert_eq!(
            dot_plain_simd(&[f64::INFINITY, 1.0], &[2.0, 3.0]),
            f64::INFINITY
        );
    }

    #[test]
    fn moderate_vectors_stay_near_the_certified_kernels() {
        let mut x = vec![0.0; 1000];
        let mut y = vec![0.0; 1000];
        let mut state = 0x1234_5678_u64;
        for (i, (a, b)) in x.iter_mut().zip(y.iter_mut()).enumerate() {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
            let u = (state >> 11) as f64 / (1u64 << 53) as f64;
            *a = (u - 0.5) * (1.0 + (i % 7) as f64);
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
            let v = (state >> 11) as f64 / (1u64 << 53) as f64;
            *b = (v - 0.5) * 0.5;
        }
        let n_ref = crate::blue_norm2(&x);
        let d_ref = crate::dot2(&x, &y);
        assert!(rel(norm2_plain(&x), n_ref) < 1e-12);
        assert!(rel(dot_plain_simd(&x, &y), d_ref) < 1e-9);
        let mut wide = vec![0.25; 30];
        wide[7] = -0.5;
        wide[29] = 0.125;
        assert!(rel(norm2_plain(&wide), crate::blue_norm2(&wide)) < 1e-12);
    }

    #[test]
    fn short_lengths_match_exact_values() {
        assert_eq!(norm2_plain(&[5.0]), 5.0);
        assert_eq!(norm2_plain(&[-5.0]), 5.0);
        assert_eq!(norm2_plain(&[3.0, 4.0, 12.0]), 13.0);
        assert_eq!(dot_plain_simd(&[1.0], &[2.0]), 2.0);
        assert_eq!(dot_plain_simd(&[1.0, 0.0, -1.0], &[1.0, 4.0, 1.0]), 0.0);
        let ones = vec![1.0; 64];
        assert_eq!(norm2_plain(&ones), 8.0);
        assert_eq!(dot_plain_simd(&ones, &ones), 64.0);
    }
}
