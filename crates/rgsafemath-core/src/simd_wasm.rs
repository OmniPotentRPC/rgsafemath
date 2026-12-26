// MIT License
// Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>

//! `simd128` forms of the x86 and NEON kernels.
//!
//! `simd128` has no correctly rounded f64 fused multiply-add. A product
//! residual uses Dekker's split when both lanes are inside its exponent band,
//! and [`fma_f64`] otherwise. Relaxed madd is not used: it is not bit-exact.
//! The same 8-lane and 16-lane [`Sum2`] tree as the other architectures is
//! kept. A build without `simd128` does not compile this module.

use core::arch::wasm32::*;

use crate::eft::{Sum2, finish_dot, fma_f64, two_prod_fma, two_sum};

#[inline(always)]
unsafe fn load2(ptr: *const f64) -> v128 {
    unsafe { v128_load(ptr.cast()) }
}

#[inline(always)]
unsafe fn store2(ptr: *mut f64, value: v128) {
    unsafe { v128_store(ptr.cast(), value) }
}

#[inline(always)]
fn pack2(a: f64, b: f64) -> v128 {
    f64x2_replace_lane::<1>(f64x2_splat(a), b)
}

#[inline(always)]
fn lane0(value: v128) -> f64 {
    f64x2_extract_lane::<0>(value)
}

#[inline(always)]
fn lane1(value: v128) -> f64 {
    f64x2_extract_lane::<1>(value)
}

#[inline(always)]
fn zero() -> v128 {
    f64x2_splat(0.0)
}

/// Larger magnitude, with the scalar rule `if next > current`.
#[inline(always)]
fn vmax_gt(current: v128, next: v128) -> v128 {
    let mask = f64x2_gt(next, current);
    v128_bitselect(next, current, mask)
}

#[inline(always)]
fn vmax_abs(current: v128, value: v128) -> v128 {
    vmax_gt(current, f64x2_abs(value))
}

/// Dekker product error, lane by lane. Callers have already checked the band.
#[inline(always)]
pub(crate) fn dekker_vec(a: v128, b: v128, p: v128) -> v128 {
    let splitter = f64x2_splat(134_217_729.0);
    let ca = f64x2_mul(splitter, a);
    let ah = f64x2_sub(ca, f64x2_sub(ca, a));
    let al = f64x2_sub(a, ah);
    let cb = f64x2_mul(splitter, b);
    let bh = f64x2_sub(cb, f64x2_sub(cb, b));
    let bl = f64x2_sub(b, bh);
    let err = f64x2_sub(f64x2_mul(ah, bh), p);
    let err = f64x2_add(err, f64x2_mul(ah, bl));
    let err = f64x2_add(err, f64x2_mul(al, bh));
    f64x2_add(err, f64x2_mul(al, bl))
}

/// Exponent field in `[623, 1423]`, the Dekker band of unbiased `[-400, 400]`.
///
/// Both `f64` lanes are tested here. A value outside that band, including
/// zero, a subnormal, an infinity, and a NaN, has an exponent field outside
/// it, which is the same predicate as [`dekker_product_exact`].
#[inline(always)]
fn dekker_band_mask(value: v128) -> v128 {
    let hi = i32x4_shuffle::<1, 3, 1, 3>(value, value);
    let exp = i32x4_shr(v128_and(hi, i32x4_splat(0x7fff_ffff)), 20);
    let ge = i32x4_ge(exp, i32x4_splat(623));
    let le = i32x4_le(exp, i32x4_splat(1423));
    v128_and(ge, le)
}

#[inline(always)]
fn lanes_in_dekker_band(value: v128) -> bool {
    i8x16_all_true(dekker_band_mask(value))
}

/// Every pair of `pairs` vectors at `ptr` is inside the Dekker band.
#[inline(always)]
unsafe fn block_in_dekker_band(ptr: *const f64, pairs: usize) -> bool {
    let mut mask = i32x4_splat(-1);
    for k in 0..pairs {
        let value = unsafe { load2(ptr.add(2 * k)) };
        mask = v128_and(mask, dekker_band_mask(value));
    }
    i8x16_all_true(mask)
}

#[inline(always)]
fn value_in_dekker_band(value: f64) -> bool {
    let exp = ((value.to_bits() >> 52) & 0x7ff) as u32;
    exp.wrapping_sub(623) <= 800
}

/// `(fl(a*b), fma(a, b, -fl(a*b)))` for both lanes.
///
/// The band test stays in the SIMD lanes. A pair outside the band still takes
/// the scalar residual, so the bits match [`two_prod_fma`].
#[inline(always)]
fn product_split(a: v128, b: v128) -> (v128, v128) {
    let h = f64x2_mul(a, b);
    if lanes_in_dekker_band(a) && lanes_in_dekker_band(b) {
        return (h, dekker_vec(a, b, h));
    }
    let (a0, a1) = (lane0(a), lane1(a));
    let (b0, b1) = (lane0(b), lane1(b));
    let residual = pack2(fma_f64(a0, b0, -lane0(h)), fma_f64(a1, b1, -lane1(h)));
    (h, residual)
}

#[inline(always)]
fn product_split_dekker(a: v128, b: v128) -> (v128, v128) {
    let h = f64x2_mul(a, b);
    (h, dekker_vec(a, b, h))
}

#[inline(always)]
fn two_sum_step(sum: &mut v128, comp: &mut v128, value: v128) {
    let total = f64x2_add(*sum, value);
    let z = f64x2_sub(total, *sum);
    let err = f64x2_add(f64x2_sub(*sum, f64x2_sub(total, z)), f64x2_sub(value, z));
    *comp = f64x2_add(*comp, err);
    *sum = total;
}

#[inline(always)]
fn merge_vec(sum: &mut v128, comp: &mut v128, other_sum: v128, other_comp: v128) {
    let total = f64x2_add(*sum, other_sum);
    let z = f64x2_sub(total, *sum);
    let err = f64x2_add(
        f64x2_sub(*sum, f64x2_sub(total, z)),
        f64x2_sub(other_sum, z),
    );
    *comp = f64x2_add(*comp, f64x2_add(err, other_comp));
    *sum = total;
}

#[inline(always)]
fn accumulate(sum: &mut v128, comp: &mut v128, h: v128, residual: v128) {
    let total = f64x2_add(*sum, h);
    let z = f64x2_sub(total, *sum);
    let err = f64x2_add(f64x2_sub(*sum, f64x2_sub(total, z)), f64x2_sub(h, z));
    *comp = f64x2_add(*comp, f64x2_add(err, residual));
    *sum = total;
}

#[inline(always)]
fn dot_step(sum: &mut v128, comp: &mut v128, a: v128, b: v128) {
    let (h, residual) = product_split(a, b);
    accumulate(sum, comp, h, residual);
}

#[inline(always)]
fn dot_step_dekker(sum: &mut v128, comp: &mut v128, a: v128, b: v128) {
    let (h, residual) = product_split_dekker(a, b);
    accumulate(sum, comp, h, residual);
}

#[inline(always)]
fn dot_step_choose(fast: bool, sum: &mut v128, comp: &mut v128, a: v128, b: v128) {
    if fast {
        dot_step_dekker(sum, comp, a, b);
    } else {
        dot_step(sum, comp, a, b);
    }
}

/// `sum + comp` when that is finite, and the exact dot otherwise.
///
/// An infinite running sum carries a NaN error. Adding that error would
/// turn the infinity into NaN. `a` is column-major, with `x.len()` columns.
#[cold]
#[inline(never)]
unsafe fn finish_gemv_row(
    a: *const f64,
    m: usize,
    row: usize,
    x: &[f64],
    sum: f64,
    comp: f64,
) -> f64 {
    let value = sum + comp;
    if value.is_finite() {
        return value;
    }
    let mut terms = alloc::vec::Vec::with_capacity(x.len());
    for t in 0..x.len() {
        terms.push(unsafe { *a.add(t * m + row) });
    }
    finish_dot(sum, comp, &terms, x)
}

#[inline(always)]
fn finish_sum(sum: v128, comp: v128) -> Sum2 {
    let mut acc = Sum2::from_parts(lane0(sum), lane0(comp));
    acc.merge(Sum2::from_parts(lane1(sum), lane1(comp)));
    acc
}

#[inline(always)]
fn finish_max(value: v128) -> f64 {
    let (lo, hi) = (lane0(value), lane1(value));
    if hi > lo { hi } else { lo }
}

/// `n >= 8`. The lane tree matches [`crate::eft::sum2_canonical_scalar`].
#[inline]
pub(crate) unsafe fn sum2_simd128(values: &[f64]) -> f64 {
    let n = values.len();
    let ptr = values.as_ptr();
    let mut sum = [zero(); 4];
    let mut comp = [zero(); 4];
    let mut i = 0usize;

    if n >= 16 {
        let mut sum_hi = [zero(); 4];
        let mut comp_hi = [zero(); 4];
        while i + 16 <= n {
            for k in 0..4 {
                let lo = unsafe { load2(ptr.add(i + 2 * k)) };
                let hi = unsafe { load2(ptr.add(i + 8 + 2 * k)) };
                two_sum_step(&mut sum[k], &mut comp[k], lo);
                two_sum_step(&mut sum_hi[k], &mut comp_hi[k], hi);
            }
            i += 16;
        }
        if i + 8 <= n {
            for k in 0..4 {
                let lo = unsafe { load2(ptr.add(i + 2 * k)) };
                two_sum_step(&mut sum[k], &mut comp[k], lo);
            }
            i += 8;
        }
        for k in 0..4 {
            merge_vec(&mut sum[k], &mut comp[k], sum_hi[k], comp_hi[k]);
        }
    } else {
        for k in 0..4 {
            let lo = unsafe { load2(ptr.add(2 * k)) };
            two_sum_step(&mut sum[k], &mut comp[k], lo);
        }
        i = 8;
    }

    let (s2, c2, s3, c3) = (sum[2], comp[2], sum[3], comp[3]);
    merge_vec(&mut sum[0], &mut comp[0], s2, c2);
    merge_vec(&mut sum[1], &mut comp[1], s3, c3);
    let (s1, c1) = (sum[1], comp[1]);
    merge_vec(&mut sum[0], &mut comp[0], s1, c1);
    let mut acc = finish_sum(sum[0], comp[0]);
    while i < n {
        acc.add(unsafe { *ptr.add(i) });
        i += 1;
    }
    crate::eft::finish_sum(acc.raw_sum(), acc.raw_comp(), values)
}

/// `n >= 8` and the slices have one length.
#[inline]
pub(crate) unsafe fn dot2_simd128(x: &[f64], y: &[f64]) -> f64 {
    let n = x.len();
    let px = x.as_ptr();
    let py = y.as_ptr();
    let mut sum = [zero(); 4];
    let mut comp = [zero(); 4];
    let mut i = 0usize;

    if n >= 16 {
        let mut sum_hi = [zero(); 4];
        let mut comp_hi = [zero(); 4];
        while i + 16 <= n {
            let fast =
                unsafe { block_in_dekker_band(px.add(i), 8) && block_in_dekker_band(py.add(i), 8) };
            for k in 0..4 {
                let a_lo = unsafe { load2(px.add(i + 2 * k)) };
                let b_lo = unsafe { load2(py.add(i + 2 * k)) };
                let a_hi = unsafe { load2(px.add(i + 8 + 2 * k)) };
                let b_hi = unsafe { load2(py.add(i + 8 + 2 * k)) };
                dot_step_choose(fast, &mut sum[k], &mut comp[k], a_lo, b_lo);
                dot_step_choose(fast, &mut sum_hi[k], &mut comp_hi[k], a_hi, b_hi);
            }
            i += 16;
        }
        if i + 8 <= n {
            let fast =
                unsafe { block_in_dekker_band(px.add(i), 4) && block_in_dekker_band(py.add(i), 4) };
            for k in 0..4 {
                let a_lo = unsafe { load2(px.add(i + 2 * k)) };
                let b_lo = unsafe { load2(py.add(i + 2 * k)) };
                dot_step_choose(fast, &mut sum[k], &mut comp[k], a_lo, b_lo);
            }
            i += 8;
        }
        for k in 0..4 {
            merge_vec(&mut sum[k], &mut comp[k], sum_hi[k], comp_hi[k]);
        }
    } else {
        let fast = unsafe { block_in_dekker_band(px, 4) && block_in_dekker_band(py, 4) };
        for k in 0..4 {
            let a_lo = unsafe { load2(px.add(2 * k)) };
            let b_lo = unsafe { load2(py.add(2 * k)) };
            dot_step_choose(fast, &mut sum[k], &mut comp[k], a_lo, b_lo);
        }
        i = 8;
    }

    let (s2, c2, s3, c3) = (sum[2], comp[2], sum[3], comp[3]);
    merge_vec(&mut sum[0], &mut comp[0], s2, c2);
    merge_vec(&mut sum[1], &mut comp[1], s3, c3);
    let (s1, c1) = (sum[1], comp[1]);
    merge_vec(&mut sum[0], &mut comp[0], s1, c1);
    let mut acc = finish_sum(sum[0], comp[0]);
    while i < n {
        acc.add_prod(unsafe { *px.add(i) }, unsafe { *py.add(i) });
        i += 1;
    }
    crate::eft::finish_dot(acc.raw_sum(), acc.raw_comp(), x, y)
}

/// Elementwise compensated `s += a * x`, any length.
///
/// A block of eight entries is tested once. The GEMV kernel below keeps the
/// same accumulators in registers for the whole inner product.
#[inline]
pub(crate) unsafe fn axpy_sum2_simd128(s: &mut [f64], c: &mut [f64], col: &[f64], x_val: f64) {
    let n = s.len();
    let xv = f64x2_splat(x_val);
    let x_band = value_in_dekker_band(x_val);
    let mut i = 0usize;
    while i + 8 <= n {
        let fast = x_band && unsafe { block_in_dekker_band(col.as_ptr().add(i), 4) };
        for k in 0..4 {
            let at = i + 2 * k;
            let a = unsafe { load2(col.as_ptr().add(at)) };
            let (h, residual) = if fast {
                product_split_dekker(a, xv)
            } else {
                product_split(a, xv)
            };
            let sv = unsafe { load2(s.as_ptr().add(at)) };
            let cv = unsafe { load2(c.as_ptr().add(at)) };
            let total = f64x2_add(sv, h);
            let z = f64x2_sub(total, sv);
            let err = f64x2_add(f64x2_sub(sv, f64x2_sub(total, z)), f64x2_sub(h, z));
            unsafe {
                store2(s.as_mut_ptr().add(at), total);
                store2(
                    c.as_mut_ptr().add(at),
                    f64x2_add(cv, f64x2_add(err, residual)),
                );
            }
        }
        i += 8;
    }
    while i + 2 <= n {
        let a = unsafe { load2(col.as_ptr().add(i)) };
        let (h, residual) = product_split(a, xv);
        let sv = unsafe { load2(s.as_ptr().add(i)) };
        let cv = unsafe { load2(c.as_ptr().add(i)) };
        let total = f64x2_add(sv, h);
        let z = f64x2_sub(total, sv);
        let err = f64x2_add(f64x2_sub(sv, f64x2_sub(total, z)), f64x2_sub(h, z));
        unsafe {
            store2(s.as_mut_ptr().add(i), total);
            store2(
                c.as_mut_ptr().add(i),
                f64x2_add(cv, f64x2_add(err, residual)),
            );
        }
        i += 2;
    }
    while i < n {
        let (h, residual) = two_prod_fma(col[i], x_val);
        let (total, err) = two_sum(s[i], h);
        s[i] = total;
        c[i] += err + residual;
        i += 1;
    }
}

/// Column-major `y = A x` with one `v128` sum and one compensation held across `k`.
///
/// Each output is the same sequential AXPY as [`axpy_sum2_simd128`]. The pair
/// is not reloaded on every column.
#[inline]
pub(crate) unsafe fn gemv_dot2_simd128(a_cm: &[f64], m: usize, x: &[f64], out: &mut [f64]) {
    let k = x.len();
    let a = a_cm.as_ptr();
    let xp = x.as_ptr();
    let yp = out.as_mut_ptr();
    let mut row = 0usize;
    while row + 2 <= m {
        let mut sum = zero();
        let mut comp = zero();
        let mut t = 0usize;
        while t < k {
            let block = (k - t).min(8);
            let mut x_ok = true;
            let mut a_ok = true;
            for u in 0..block {
                let xt = unsafe { *xp.add(t + u) };
                x_ok &= value_in_dekker_band(xt);
                let col = unsafe { load2(a.add((t + u) * m + row)) };
                a_ok &= lanes_in_dekker_band(col);
            }
            let fast = x_ok && a_ok;
            for u in 0..block {
                let xt = unsafe { *xp.add(t + u) };
                let col = unsafe { load2(a.add((t + u) * m + row)) };
                let xv = f64x2_splat(xt);
                let (h, residual) = if fast {
                    product_split_dekker(col, xv)
                } else {
                    product_split(col, xv)
                };
                accumulate(&mut sum, &mut comp, h, residual);
            }
            t += block;
        }
        let total = f64x2_add(sum, comp);
        if lane0(total).is_finite() && lane1(total).is_finite() {
            unsafe { store2(yp.add(row), total) };
        } else {
            let left = unsafe { finish_gemv_row(a, m, row, x, lane0(sum), lane0(comp)) };
            let right = unsafe { finish_gemv_row(a, m, row + 1, x, lane1(sum), lane1(comp)) };
            unsafe { store2(yp.add(row), pack2(left, right)) };
        }
        row += 2;
    }
    if row < m {
        let mut s = 0.0;
        let mut c = 0.0;
        for t in 0..k {
            let ai = unsafe { *a.add(t * m + row) };
            let xt = unsafe { *xp.add(t) };
            let (h, residual) = two_prod_fma(ai, xt);
            let (total, err) = two_sum(s, h);
            s = total;
            c += err + residual;
        }
        let total = s + c;
        unsafe {
            *yp.add(row) = if total.is_finite() {
                total
            } else {
                finish_gemv_row(a, m, row, x, s, c)
            };
        }
    }
}

/// `n >= 8`. Squares use the same tree as [`sum2_simd128`].
#[inline]
pub(crate) unsafe fn blue_norm2_pass_simd128(x: &[f64]) -> (f64, Sum2) {
    let n = x.len();
    let ptr = x.as_ptr();
    let mut sum = [zero(); 4];
    let mut comp = [zero(); 4];
    let mut maxv = [zero(); 4];
    let mut i = 0usize;

    if n >= 16 {
        let mut sum_hi = [zero(); 4];
        let mut comp_hi = [zero(); 4];
        let mut max_hi = [zero(); 4];
        while i + 16 <= n {
            let fast = unsafe { block_in_dekker_band(ptr.add(i), 8) };
            for k in 0..4 {
                let lo = unsafe { load2(ptr.add(i + 2 * k)) };
                let hi = unsafe { load2(ptr.add(i + 8 + 2 * k)) };
                maxv[k] = vmax_abs(maxv[k], lo);
                max_hi[k] = vmax_abs(max_hi[k], hi);
                dot_step_choose(fast, &mut sum[k], &mut comp[k], lo, lo);
                dot_step_choose(fast, &mut sum_hi[k], &mut comp_hi[k], hi, hi);
            }
            i += 16;
        }
        if i + 8 <= n {
            let fast = unsafe { block_in_dekker_band(ptr.add(i), 4) };
            for k in 0..4 {
                let lo = unsafe { load2(ptr.add(i + 2 * k)) };
                maxv[k] = vmax_abs(maxv[k], lo);
                dot_step_choose(fast, &mut sum[k], &mut comp[k], lo, lo);
            }
            i += 8;
        }
        for k in 0..4 {
            maxv[k] = vmax_gt(maxv[k], max_hi[k]);
            merge_vec(&mut sum[k], &mut comp[k], sum_hi[k], comp_hi[k]);
        }
    } else {
        let fast = unsafe { block_in_dekker_band(ptr, 4) };
        for k in 0..4 {
            let lo = unsafe { load2(ptr.add(2 * k)) };
            maxv[k] = vmax_abs(maxv[k], lo);
            dot_step_choose(fast, &mut sum[k], &mut comp[k], lo, lo);
        }
        i = 8;
    }

    maxv[0] = vmax_gt(vmax_gt(maxv[0], maxv[2]), vmax_gt(maxv[1], maxv[3]));
    let (s2, c2, s3, c3) = (sum[2], comp[2], sum[3], comp[3]);
    merge_vec(&mut sum[0], &mut comp[0], s2, c2);
    merge_vec(&mut sum[1], &mut comp[1], s3, c3);
    let (s1, c1) = (sum[1], comp[1]);
    merge_vec(&mut sum[0], &mut comp[0], s1, c1);
    let mut max_s = finish_max(maxv[0]);
    let mut acc = finish_sum(sum[0], comp[0]);
    while i < n {
        let value = unsafe { *ptr.add(i) };
        let abs = value.abs();
        if abs > max_s {
            max_s = abs;
        }
        acc.add_prod(value, value);
        i += 1;
    }
    (max_s, acc)
}

/// `n >= 4`. The 4-lane tree matches the NEON chord pass.
/// The public chord stays on the scalar body until a run shows this is faster.
#[allow(dead_code)]
#[inline]
pub(crate) unsafe fn chord_pass_safe_simd128(
    x: &[f64],
    y: &[f64],
    inv_nx: f64,
    inv_ny: f64,
) -> (f64, Sum2, f64, Sum2) {
    let n = x.len();
    let px = x.as_ptr();
    let py = y.as_ptr();
    let sx = f64x2_splat(inv_nx);
    let sy = f64x2_splat(inv_ny);
    let mut diff = [zero(); 2];
    let mut diff_c = [zero(); 2];
    let mut sum = [zero(); 2];
    let mut sum_c = [zero(); 2];
    let mut max_d = [zero(); 2];
    let mut max_s = [zero(); 2];
    let mut i = 0usize;

    if n >= 8 {
        let mut diff_hi = [zero(); 2];
        let mut diff_c_hi = [zero(); 2];
        let mut sum_hi = [zero(); 2];
        let mut sum_c_hi = [zero(); 2];
        let mut max_d_hi = [zero(); 2];
        let mut max_s_hi = [zero(); 2];
        while i + 8 <= n {
            for k in 0..2 {
                let u0 = f64x2_mul(unsafe { load2(px.add(i + 2 * k)) }, sx);
                let v0 = f64x2_mul(unsafe { load2(py.add(i + 2 * k)) }, sy);
                let u1 = f64x2_mul(unsafe { load2(px.add(i + 4 + 2 * k)) }, sx);
                let v1 = f64x2_mul(unsafe { load2(py.add(i + 4 + 2 * k)) }, sy);
                let d0 = f64x2_sub(u0, v0);
                let s0 = f64x2_add(u0, v0);
                let d1 = f64x2_sub(u1, v1);
                let s1 = f64x2_add(u1, v1);
                max_d[k] = vmax_abs(max_d[k], d0);
                max_s[k] = vmax_abs(max_s[k], s0);
                max_d_hi[k] = vmax_abs(max_d_hi[k], d1);
                max_s_hi[k] = vmax_abs(max_s_hi[k], s1);
                dot_step(&mut diff[k], &mut diff_c[k], d0, d0);
                dot_step(&mut sum[k], &mut sum_c[k], s0, s0);
                dot_step(&mut diff_hi[k], &mut diff_c_hi[k], d1, d1);
                dot_step(&mut sum_hi[k], &mut sum_c_hi[k], s1, s1);
            }
            i += 8;
        }
        if i + 4 <= n {
            for k in 0..2 {
                let u0 = f64x2_mul(unsafe { load2(px.add(i + 2 * k)) }, sx);
                let v0 = f64x2_mul(unsafe { load2(py.add(i + 2 * k)) }, sy);
                let d0 = f64x2_sub(u0, v0);
                let s0 = f64x2_add(u0, v0);
                max_d[k] = vmax_abs(max_d[k], d0);
                max_s[k] = vmax_abs(max_s[k], s0);
                dot_step(&mut diff[k], &mut diff_c[k], d0, d0);
                dot_step(&mut sum[k], &mut sum_c[k], s0, s0);
            }
            i += 4;
        }
        for k in 0..2 {
            max_d[k] = vmax_gt(max_d[k], max_d_hi[k]);
            max_s[k] = vmax_gt(max_s[k], max_s_hi[k]);
            merge_vec(&mut diff[k], &mut diff_c[k], diff_hi[k], diff_c_hi[k]);
            merge_vec(&mut sum[k], &mut sum_c[k], sum_hi[k], sum_c_hi[k]);
        }
    } else {
        for k in 0..2 {
            let u0 = f64x2_mul(unsafe { load2(px.add(2 * k)) }, sx);
            let v0 = f64x2_mul(unsafe { load2(py.add(2 * k)) }, sy);
            let d0 = f64x2_sub(u0, v0);
            let s0 = f64x2_add(u0, v0);
            max_d[k] = vmax_abs(max_d[k], d0);
            max_s[k] = vmax_abs(max_s[k], s0);
            dot_step(&mut diff[k], &mut diff_c[k], d0, d0);
            dot_step(&mut sum[k], &mut sum_c[k], s0, s0);
        }
        i = 4;
    }

    max_d[0] = vmax_gt(max_d[0], max_d[1]);
    max_s[0] = vmax_gt(max_s[0], max_s[1]);
    let (d1, dc1, s1, sc1) = (diff[1], diff_c[1], sum[1], sum_c[1]);
    merge_vec(&mut diff[0], &mut diff_c[0], d1, dc1);
    merge_vec(&mut sum[0], &mut sum_c[0], s1, sc1);
    let mut max_diff = finish_max(max_d[0]);
    let mut max_sum = finish_max(max_s[0]);
    let mut diff_sq = finish_sum(diff[0], diff_c[0]);
    let mut sum_sq = finish_sum(sum[0], sum_c[0]);
    while i < n {
        let ui = unsafe { *px.add(i) } * inv_nx;
        let vi = unsafe { *py.add(i) } * inv_ny;
        let d = ui - vi;
        let s = ui + vi;
        let ad = d.abs();
        let as_ = s.abs();
        if ad > max_diff {
            max_diff = ad;
        }
        if as_ > max_sum {
            max_sum = as_;
        }
        diff_sq.add_prod(d, d);
        sum_sq.add_prod(s, s);
        i += 1;
    }
    (max_diff, diff_sq, max_sum, sum_sq)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn same(got: f64, want: f64) -> bool {
        got.to_bits() == want.to_bits() || (got.is_nan() && want.is_nan())
    }

    #[test]
    fn product_split_matches_two_prod_fma() {
        let samples = [
            0.0,
            -0.0,
            1.0,
            -1.0,
            3.5,
            1.0e16,
            -1.0e16,
            1.0e-20,
            1.0e200,
            -1.0e200,
            1.0e-300,
            f64::MIN_POSITIVE,
            f64::MAX,
            f64::NAN,
            f64::INFINITY,
            f64::NEG_INFINITY,
        ];
        for &a0 in &samples {
            for &a1 in &samples {
                for &b0 in &samples {
                    for &b1 in &samples {
                        let (h, residual) = product_split(pack2(a0, a1), pack2(b0, b1));
                        let (h0, r0) = two_prod_fma(a0, b0);
                        let (h1, r1) = two_prod_fma(a1, b1);
                        assert!(same(lane0(h), h0) && same(lane1(h), h1));
                        assert!(
                            same(lane0(residual), r0) && same(lane1(residual), r1),
                            "{a0:e},{a1:e} * {b0:e},{b1:e}"
                        );
                    }
                }
            }
        }
    }

    fn scalar_gemv(a_cm: &[f64], m: usize, x: &[f64]) -> Vec<f64> {
        let mut sum = vec![0.0; m];
        let mut comp = vec![0.0; m];
        for (t, &xt) in x.iter().enumerate() {
            for row in 0..m {
                let (h, residual) = two_prod_fma(a_cm[t * m + row], xt);
                let (total, err) = two_sum(sum[row], h);
                sum[row] = total;
                comp[row] += err + residual;
            }
        }
        for row in 0..m {
            let total = sum[row] + comp[row];
            if total.is_finite() {
                sum[row] = total;
                continue;
            }
            let terms: Vec<f64> = (0..x.len()).map(|t| a_cm[t * m + row]).collect();
            sum[row] = crate::eft::finish_dot(sum[row], comp[row], &terms, x);
        }
        sum
    }

    #[test]
    fn simd_kernels_match_scalar_bits() {
        for n in [8usize, 9, 15, 16, 17, 24, 31, 32] {
            let mut cancel = Vec::new();
            while cancel.len() < n {
                cancel.extend_from_slice(&[1.0e16, 1.0, -1.0e16]);
            }
            cancel.truncate(n);
            let normal: Vec<f64> = (0..n).map(|i| (i as f64) * 0.5 - 3.0).collect();
            let wide: Vec<f64> = (0..n)
                .map(|i| if i % 2 == 0 { 1.0e308 } else { 1.0e-308 })
                .collect();
            for values in [cancel, normal, wide] {
                let simd = unsafe { sum2_simd128(&values) };
                let scalar = crate::eft::sum2_canonical_scalar(&values);
                assert!(same(simd, scalar), "sum2 n={}", values.len());
                let simd = unsafe { dot2_simd128(&values, &values) };
                let scalar = crate::eft::dot2_canonical_scalar(&values, &values);
                assert!(same(simd, scalar), "dot2 n={}", values.len());
                let (simd_max, simd_sum) = unsafe { blue_norm2_pass_simd128(&values) };
                let (scalar_max, scalar_sum) = crate::siam::blue_norm2_pass_scalar(&values);
                assert!(same(simd_max, scalar_max), "blue max n={}", values.len());
                assert!(
                    same(simd_sum.value(), scalar_sum.value()),
                    "blue sum n={}",
                    values.len()
                );
            }
        }

        for &(m, k) in &[
            (1usize, 1usize),
            (2, 1),
            (3, 5),
            (7, 9),
            (8, 8),
            (15, 3),
            (16, 17),
            (17, 4),
            (24, 9),
            (33, 2),
        ] {
            let mut a_cm = vec![0.0; m * k];
            let mut x = vec![0.0; k];
            for t in 0..k {
                x[t] = if t == 3 {
                    1.0e308
                } else {
                    1.0e16 / (1.0 + t as f64)
                };
                for row in 0..m {
                    a_cm[t * m + row] = if row == t % m {
                        -1.0e16
                    } else {
                        ((row * 3 + t) as f64).sin()
                    };
                }
            }
            let mut got = vec![0.0; m];
            unsafe { gemv_dot2_simd128(&a_cm, m, &x, &mut got) };
            let want = scalar_gemv(&a_cm, m, &x);
            for row in 0..m {
                assert!(
                    same(got[row], want[row]),
                    "gemv m={m} k={k} row={row}: {:016x} vs {:016x}",
                    got[row].to_bits(),
                    want[row].to_bits()
                );
            }
        }
    }
}
