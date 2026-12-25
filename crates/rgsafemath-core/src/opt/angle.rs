// MIT License
// Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>

//! Optional angle from plain norms inside the Kahan chord.
//!
//! `theta = 2 * atan2(||u - v||, ||u + v||)` with `u` and `v` scaled by
//! [`super::norm2_plain`]. [`crate::angle_rad`] stays the certified default.

use crate::atan2_certified;
use crate::siam::{ldexp_f64, sqrt_f64};

use super::plain::{frexp_exp, norm2_plain};

const SAFE_MIN: f64 = f64::from_bits(((-420 + 1023) as u64) << 52);
const SAFE_MAX: f64 = f64::from_bits(((480 + 1023) as u64) << 52);

#[derive(Clone, Copy)]
struct Scale {
    ux: f64,
    uy: f64,
    ex: i32,
    ey: i32,
}

/// Optional angle in radians. `angle_rad` stays the certified default.
///
/// A length mismatch, an empty input, a zero vector, or a non-finite norm
/// returns `NaN`.
#[inline]
#[must_use]
pub fn angle_rad_plain(x: &[f64], y: &[f64]) -> f64 {
    if x.len() != y.len() || x.is_empty() {
        return f64::NAN;
    }
    let nx = norm2_plain(x);
    let ny = norm2_plain(y);
    if !(nx > 0.0 && nx.is_finite() && ny > 0.0 && ny.is_finite()) {
        return f64::NAN;
    }
    let scale = if (SAFE_MIN..=SAFE_MAX).contains(&nx) && (SAFE_MIN..=SAFE_MAX).contains(&ny) {
        Scale {
            ux: 1.0 / nx,
            uy: 1.0 / ny,
            ex: 0,
            ey: 0,
        }
    } else {
        let ex = frexp_exp(nx);
        let ey = frexp_exp(ny);
        Scale {
            ux: 1.0 / ldexp_f64(nx, -ex),
            uy: 1.0 / ldexp_f64(ny, -ey),
            ex,
            ey,
        }
    };
    let (nd, ns) = plain_chords(x, y, scale);
    2.0 * atan2_certified(nd, ns)
}

fn plain_chords(x: &[f64], y: &[f64], scale: Scale) -> (f64, f64) {
    let (sum_d, max_d, sum_s, max_s, nan) = chord_sums(x, y, scale);
    if nan || max_d.is_nan() || max_s.is_nan() || sum_d.is_nan() || sum_s.is_nan() {
        return (f64::NAN, f64::NAN);
    }
    (
        finish_chord(x, y, scale, sum_d, max_d, false),
        finish_chord(x, y, scale, sum_s, max_s, true),
    )
}

fn finish_chord(x: &[f64], y: &[f64], scale: Scale, sum: f64, maxv: f64, is_sum: bool) -> f64 {
    if maxv == 0.0 {
        return 0.0;
    }
    if maxv >= SAFE_MIN && sum.is_finite() {
        return sqrt_f64(sum.max(0.0));
    }
    let exp = frexp_exp(maxv);
    let mut acc = 0.0_f64;
    for k in 0..x.len() {
        let ui = ldexp_f64(x[k], -scale.ex) * scale.ux;
        let vi = ldexp_f64(y[k], -scale.ey) * scale.uy;
        let c = if is_sum { ui + vi } else { ui - vi };
        let cs = ldexp_f64(c, -exp);
        acc += cs * cs;
    }
    ldexp_f64(sqrt_f64(acc.max(0.0)), exp)
}

fn chord_sums(x: &[f64], y: &[f64], scale: Scale) -> (f64, f64, f64, f64, bool) {
    #[cfg(all(feature = "std", target_arch = "x86_64"))]
    {
        if x.len() >= 8
            && scale.ex == 0
            && scale.ey == 0
            && std::is_x86_feature_detected!("avx512f")
        {
            // Safety: the runtime check confirmed AVX-512F.
            return unsafe { chord_sums_avx512(x, y, scale.ux, scale.uy) };
        }
        if x.len() >= 8
            && scale.ex == 0
            && scale.ey == 0
            && std::is_x86_feature_detected!("avx2")
            && std::is_x86_feature_detected!("fma")
        {
            // Safety: the runtime check confirmed AVX2 and FMA.
            return unsafe { chord_sums_avx2(x, y, scale.ux, scale.uy) };
        }
    }
    chord_sums_scalar(x, y, scale)
}

fn chord_sums_scalar(x: &[f64], y: &[f64], scale: Scale) -> (f64, f64, f64, f64, bool) {
    let mut sum_d = 0.0_f64;
    let mut sum_s = 0.0_f64;
    let mut max_d = 0.0_f64;
    let mut max_s = 0.0_f64;
    let mut nan = false;
    for k in 0..x.len() {
        let ui = ldexp_f64(x[k], -scale.ex) * scale.ux;
        let vi = ldexp_f64(y[k], -scale.ey) * scale.uy;
        if ui.is_nan() || vi.is_nan() {
            nan = true;
        }
        let d = ui - vi;
        let s = ui + vi;
        let ad = d.abs();
        let as_ = s.abs();
        if ad > max_d {
            max_d = ad;
        }
        if as_ > max_s {
            max_s = as_;
        }
        sum_d += d * d;
        sum_s += s * s;
    }
    (sum_d, max_d, sum_s, max_s, nan)
}

#[cfg(all(feature = "std", target_arch = "x86_64"))]
#[target_feature(enable = "avx512f")]
unsafe fn chord_sums_avx512(x: &[f64], y: &[f64], ux: f64, uy: f64) -> (f64, f64, f64, f64, bool) {
    use core::arch::x86_64::{
        _CMP_UNORD_Q, _mm512_add_pd, _mm512_and_si512, _mm512_castpd_si512, _mm512_castsi512_pd,
        _mm512_cmp_pd_mask, _mm512_fmadd_pd, _mm512_loadu_pd, _mm512_max_pd, _mm512_mul_pd,
        _mm512_set1_epi64, _mm512_set1_pd, _mm512_setzero_pd, _mm512_storeu_pd, _mm512_sub_pd,
    };

    let n = x.len();
    let px = x.as_ptr();
    let py = y.as_ptr();
    let sx = _mm512_set1_pd(ux);
    let sy = _mm512_set1_pd(uy);
    let abs_bits = _mm512_set1_epi64(0x7fff_ffff_ffff_ffff_u64 as i64);
    let mut sd = _mm512_setzero_pd();
    let mut ss = _mm512_setzero_pd();
    let mut md = _mm512_setzero_pd();
    let mut ms = _mm512_setzero_pd();
    let mut nan = false;
    let mut i = 0usize;
    while i + 8 <= n {
        let ui = _mm512_mul_pd(unsafe { _mm512_loadu_pd(px.add(i)) }, sx);
        let vi = _mm512_mul_pd(unsafe { _mm512_loadu_pd(py.add(i)) }, sy);
        nan |= _mm512_cmp_pd_mask(ui, ui, _CMP_UNORD_Q) != 0;
        nan |= _mm512_cmp_pd_mask(vi, vi, _CMP_UNORD_Q) != 0;
        let d = _mm512_sub_pd(ui, vi);
        let s = _mm512_add_pd(ui, vi);
        md = _mm512_max_pd(
            md,
            _mm512_castsi512_pd(_mm512_and_si512(_mm512_castpd_si512(d), abs_bits)),
        );
        ms = _mm512_max_pd(
            ms,
            _mm512_castsi512_pd(_mm512_and_si512(_mm512_castpd_si512(s), abs_bits)),
        );
        sd = _mm512_fmadd_pd(d, d, sd);
        ss = _mm512_fmadd_pd(s, s, ss);
        i += 8;
    }
    let mut sda = [0.0_f64; 8];
    let mut ssa = [0.0_f64; 8];
    let mut mda = [0.0_f64; 8];
    let mut msa = [0.0_f64; 8];
    unsafe {
        _mm512_storeu_pd(sda.as_mut_ptr(), sd);
        _mm512_storeu_pd(ssa.as_mut_ptr(), ss);
        _mm512_storeu_pd(mda.as_mut_ptr(), md);
        _mm512_storeu_pd(msa.as_mut_ptr(), ms);
    }
    let mut sum_d = 0.0_f64;
    let mut sum_s = 0.0_f64;
    let mut max_d = 0.0_f64;
    let mut max_s = 0.0_f64;
    for k in 0..8 {
        sum_d += sda[k];
        sum_s += ssa[k];
        if mda[k] > max_d {
            max_d = mda[k];
        }
        if msa[k] > max_s {
            max_s = msa[k];
        }
    }
    while i < n {
        let ui = unsafe { *px.add(i) } * ux;
        let vi = unsafe { *py.add(i) } * uy;
        if ui.is_nan() || vi.is_nan() {
            nan = true;
        }
        let d = ui - vi;
        let s = ui + vi;
        let ad = d.abs();
        let as_ = s.abs();
        if ad > max_d {
            max_d = ad;
        }
        if as_ > max_s {
            max_s = as_;
        }
        sum_d += d * d;
        sum_s += s * s;
        i += 1;
    }
    (sum_d, max_d, sum_s, max_s, nan)
}

#[cfg(all(feature = "std", target_arch = "x86_64"))]
#[target_feature(enable = "avx2,fma")]
unsafe fn chord_sums_avx2(x: &[f64], y: &[f64], ux: f64, uy: f64) -> (f64, f64, f64, f64, bool) {
    use core::arch::x86_64::{
        _CMP_UNORD_Q, _mm256_add_pd, _mm256_andnot_pd, _mm256_cmp_pd, _mm256_fmadd_pd,
        _mm256_loadu_pd, _mm256_max_pd, _mm256_movemask_pd, _mm256_mul_pd, _mm256_set1_pd,
        _mm256_setzero_pd, _mm256_storeu_pd, _mm256_sub_pd,
    };

    let n = x.len();
    let px = x.as_ptr();
    let py = y.as_ptr();
    let sx = _mm256_set1_pd(ux);
    let sy = _mm256_set1_pd(uy);
    let sign = _mm256_set1_pd(-0.0);
    let mut sd = _mm256_setzero_pd();
    let mut ss = _mm256_setzero_pd();
    let mut md = _mm256_setzero_pd();
    let mut ms = _mm256_setzero_pd();
    let mut nan = false;
    let mut i = 0usize;
    while i + 4 <= n {
        let ui = _mm256_mul_pd(unsafe { _mm256_loadu_pd(px.add(i)) }, sx);
        let vi = _mm256_mul_pd(unsafe { _mm256_loadu_pd(py.add(i)) }, sy);
        nan |= _mm256_movemask_pd(_mm256_cmp_pd(ui, ui, _CMP_UNORD_Q)) != 0;
        nan |= _mm256_movemask_pd(_mm256_cmp_pd(vi, vi, _CMP_UNORD_Q)) != 0;
        let d = _mm256_sub_pd(ui, vi);
        let s = _mm256_add_pd(ui, vi);
        md = _mm256_max_pd(md, _mm256_andnot_pd(sign, d));
        ms = _mm256_max_pd(ms, _mm256_andnot_pd(sign, s));
        sd = _mm256_fmadd_pd(d, d, sd);
        ss = _mm256_fmadd_pd(s, s, ss);
        i += 4;
    }
    let mut sda = [0.0_f64; 4];
    let mut ssa = [0.0_f64; 4];
    let mut mda = [0.0_f64; 4];
    let mut msa = [0.0_f64; 4];
    unsafe {
        _mm256_storeu_pd(sda.as_mut_ptr(), sd);
        _mm256_storeu_pd(ssa.as_mut_ptr(), ss);
        _mm256_storeu_pd(mda.as_mut_ptr(), md);
        _mm256_storeu_pd(msa.as_mut_ptr(), ms);
    }
    let mut sum_d = 0.0_f64;
    let mut sum_s = 0.0_f64;
    let mut max_d = 0.0_f64;
    let mut max_s = 0.0_f64;
    for k in 0..4 {
        sum_d += sda[k];
        sum_s += ssa[k];
        if mda[k] > max_d {
            max_d = mda[k];
        }
        if msa[k] > max_s {
            max_s = msa[k];
        }
    }
    while i < n {
        let ui = unsafe { *px.add(i) } * ux;
        let vi = unsafe { *py.add(i) } * uy;
        if ui.is_nan() || vi.is_nan() {
            nan = true;
        }
        let d = ui - vi;
        let s = ui + vi;
        if d.abs() > max_d {
            max_d = d.abs();
        }
        if s.abs() > max_s {
            max_s = s.abs();
        }
        sum_d += d * d;
        sum_s += s * s;
        i += 1;
    }
    (sum_d, max_d, sum_s, max_s, nan)
}

#[cfg(test)]
mod tests {
    use super::angle_rad_plain;
    use alloc::vec::Vec;

    fn rel(a: f64, b: f64) -> f64 {
        let scale = a.abs().max(b.abs());
        if scale == 0.0 {
            (a - b).abs()
        } else {
            (a - b).abs() / scale
        }
    }

    #[test]
    fn plain_angle_matches_easy_directions() {
        let z = [0.0, 0.0];
        assert!(angle_rad_plain(&z, &[1.0, 0.0]).is_nan());
        assert!(angle_rad_plain(&[1.0], &[1.0, 0.0]).is_nan());
        assert!(angle_rad_plain(&[f64::NAN, 0.0], &[1.0, 0.0]).is_nan());
        let e = [1.0, 0.0];
        let n = [0.0, 1.0];
        assert!(rel(angle_rad_plain(&e, &e), 0.0) < 1e-15);
        assert!(rel(angle_rad_plain(&e, &n), core::f64::consts::FRAC_PI_2) < 1e-12);
        assert!(rel(angle_rad_plain(&e, &[-1.0, 0.0]), core::f64::consts::PI) < 1e-12);
        let wide: Vec<f64> = (0..30).map(|i| ((i % 5) as f64) - 2.0).collect();
        let mut other = wide.clone();
        other.reverse();
        assert!(
            rel(
                angle_rad_plain(&wide, &other),
                crate::angle_rad(&wide, &other)
            ) < 1e-9
        );
    }

    #[test]
    fn plain_angle_keeps_a_tiny_and_an_extreme_chord() {
        let x = [1.0, 0.0];
        let y = [1.0, 1.0e-200];
        let got = angle_rad_plain(&x, &y);
        let exp = crate::angle_rad(&x, &y);
        assert!(got.is_finite() && got > 0.0, "tiny angle flushed: {got:e}");
        assert!(rel(got, exp) < 1e-9, "tiny got={got:e} exp={exp:e}");
        let big = [1.0e300, 0.0];
        let big_y = [0.0, 1.0e300];
        let got = angle_rad_plain(&big, &big_y);
        let exp = crate::angle_rad(&big, &big_y);
        assert!(rel(got, exp) < 1e-9, "extreme got={got:e} exp={exp:e}");
    }
}
