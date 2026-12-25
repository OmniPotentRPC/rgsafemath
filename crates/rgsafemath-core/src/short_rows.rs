// MIT License
// Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>

//! Packed certified norms and dots of many short rows.
//!
//! Each lane is one row. Column `c` updates that lane before column `c + 1`,
//! the same order as [`crate::blue_norm2`] and [`dot2`]. A lane that leaves
//! the certified fast path is recomputed by that scalar kernel.

use crate::eft::dot2;
#[cfg(all(feature = "std", target_arch = "x86_64"))]
use crate::eft::{Sum2, isa_flags};
#[cfg(all(feature = "std", target_arch = "x86_64"))]
use crate::siam::{blue_norm2, finish_fast};

#[cfg(all(feature = "par", not(target_arch = "wasm32")))]
use rayon::prelude::*;

/// Below this product the packed kernel stays on the calling thread.
#[cfg(all(feature = "par", feature = "std", target_arch = "x86_64"))]
const PACKED_PARALLEL_ELEMS: usize = 65_536;

/// Euclidean norms of short rows.
///
/// Returns false when this build has no packed kernel for the shape.
/// The caller then uses one [`blue_norm2`] per row.
#[cfg(all(feature = "std", target_arch = "x86_64"))]
pub(crate) fn pack_norm_rows(data: &[f64], rows: usize, cols: usize, out: &mut [f64]) -> bool {
    if cols == 0 || cols >= 8 || rows < 8 {
        return false;
    }
    let isa = isa_flags();
    if isa.avx512f {
        run_norm_blocks(data, rows, cols, out, |part, n, dst| unsafe {
            norm_rows_avx512(part, n, cols, dst);
        });
        return true;
    }
    if isa.avx2 && isa.fma {
        run_norm_blocks(data, rows, cols, out, |part, n, dst| unsafe {
            norm_rows_avx2(part, n, cols, dst);
        });
        return true;
    }
    false
}

#[cfg(not(all(feature = "std", target_arch = "x86_64")))]
pub(crate) fn pack_norm_rows(_data: &[f64], _rows: usize, _cols: usize, _out: &mut [f64]) -> bool {
    false
}

/// Certified dot of each row of `x` with the same row of `y`.
///
/// `x` and `y` are contiguous row-major matrices with `cols` entries per row.
/// Row `r` matches [`dot2`] on that pair. Widths below 8 and at least eight
/// rows share one SIMD register on AVX-512 and on AVX2 with FMA.
///
/// # Panics
/// If a matrix length is not `rows * cols`, or `out` is not `rows` long.
pub fn dot2_rows(x: &[f64], y: &[f64], rows: usize, cols: usize, out: &mut [f64]) {
    assert_eq!(x.len(), rows * cols, "dot2_rows: x.len() != rows * cols");
    assert_eq!(y.len(), rows * cols, "dot2_rows: y.len() != rows * cols");
    assert_eq!(out.len(), rows, "dot2_rows: out.len() != rows");
    if rows == 0 {
        return;
    }
    if cols == 0 {
        out.fill(0.0);
        return;
    }
    #[cfg(all(feature = "std", target_arch = "x86_64"))]
    if cols < 8 && rows >= 8 {
        let isa = isa_flags();
        if isa.avx512f {
            run_dot_blocks(x, y, rows, cols, out, |xs, ys, n, dst| unsafe {
                dot_rows_avx512(xs, ys, n, cols, dst);
            });
            return;
        }
        if isa.avx2 && isa.fma {
            run_dot_blocks(x, y, rows, cols, out, |xs, ys, n, dst| unsafe {
                dot_rows_avx2(xs, ys, n, cols, dst);
            });
            return;
        }
    }
    dot2_rows_scalar(x, y, rows, cols, out);
}

fn dot2_rows_scalar(x: &[f64], y: &[f64], rows: usize, cols: usize, out: &mut [f64]) {
    #[cfg(all(feature = "par", not(target_arch = "wasm32")))]
    if rows * cols >= 65_536 && rows > 1 && rayon::current_num_threads() > 1 {
        out.par_iter_mut().enumerate().for_each(|(r, dst)| {
            let a = r * cols;
            *dst = dot2(&x[a..a + cols], &y[a..a + cols]);
        });
        return;
    }
    for (r, dst) in out.iter_mut().enumerate().take(rows) {
        let a = r * cols;
        *dst = dot2(&x[a..a + cols], &y[a..a + cols]);
    }
}

#[cfg(all(feature = "std", target_arch = "x86_64"))]
fn want_parallel(rows: usize, cols: usize) -> bool {
    #[cfg(all(feature = "par", not(target_arch = "wasm32")))]
    {
        rows * cols >= PACKED_PARALLEL_ELEMS && rows >= 16 && rayon::current_num_threads() > 1
    }
    #[cfg(not(feature = "par"))]
    {
        let _ = (rows, cols);
        false
    }
}

#[cfg(all(feature = "par", feature = "std", target_arch = "x86_64"))]
fn row_chunk(rows: usize) -> usize {
    let threads = rayon::current_num_threads().max(1);
    let raw = (rows / threads).max(8);
    raw.saturating_add(7) & !7
}

#[cfg(all(feature = "std", target_arch = "x86_64"))]
fn run_norm_blocks(
    data: &[f64],
    rows: usize,
    cols: usize,
    out: &mut [f64],
    kernel: impl Fn(&[f64], usize, &mut [f64]) + Sync,
) {
    if !want_parallel(rows, cols) {
        kernel(data, rows, out);
        #[cfg(all(feature = "par", not(target_arch = "wasm32")))]
        return;
    }
    #[cfg(all(feature = "par", not(target_arch = "wasm32")))]
    {
        let chunk = row_chunk(rows).max(8);
        out.par_chunks_mut(chunk)
            .enumerate()
            .for_each(|(block, dst)| {
                let start = block * chunk;
                let n = dst.len();
                let a = start * cols;
                kernel(&data[a..a + n * cols], n, dst);
            });
    }
}

#[cfg(all(feature = "std", target_arch = "x86_64"))]
fn run_dot_blocks(
    x: &[f64],
    y: &[f64],
    rows: usize,
    cols: usize,
    out: &mut [f64],
    kernel: impl Fn(&[f64], &[f64], usize, &mut [f64]) + Sync,
) {
    if !want_parallel(rows, cols) {
        kernel(x, y, rows, out);
        #[cfg(all(feature = "par", not(target_arch = "wasm32")))]
        return;
    }
    #[cfg(all(feature = "par", not(target_arch = "wasm32")))]
    {
        let chunk = row_chunk(rows).max(8);
        out.par_chunks_mut(chunk)
            .enumerate()
            .for_each(|(block, dst)| {
                let start = block * chunk;
                let n = dst.len();
                let a = start * cols;
                let b = a + n * cols;
                kernel(&x[a..b], &y[a..b], n, dst);
            });
    }
}

/// Out of line so a short dot inside an AVX-512 body keeps the scalar NaN bits.
#[cfg(all(feature = "std", target_arch = "x86_64"))]
#[inline(never)]
fn dot2_row(x: &[f64], y: &[f64]) -> f64 {
    dot2(x, y)
}

#[cfg(all(feature = "std", target_arch = "x86_64"))]
fn finish_dot_lane(sum: f64, comp: f64, x: &[f64], y: &[f64]) -> f64 {
    // An infinity in either part can make `sum + comp` a NaN whose sign
    // differs from the scalar kernel. Finite parts keep the scalar bits.
    if !sum.is_finite() || !comp.is_finite() {
        return dot2_row(x, y);
    }
    sum + comp
}

#[cfg(all(feature = "std", target_arch = "x86_64"))]
fn finish_norm_lane(maxv: f64, sum: f64, comp: f64, row: &[f64]) -> f64 {
    let acc = Sum2::from_parts(sum, comp);
    finish_fast(maxv, acc).unwrap_or_else(|| blue_norm2(row))
}

#[cfg(all(feature = "std", target_arch = "x86_64"))]
#[target_feature(enable = "avx512f")]
#[allow(unsafe_op_in_unsafe_fn)]
unsafe fn norm_rows_avx512(data: &[f64], rows: usize, cols: usize, out: &mut [f64]) {
    use core::arch::x86_64::{
        __m512d, _CMP_GT_OQ, _mm512_add_epi64, _mm512_and_si512, _mm512_castpd_si512,
        _mm512_castsi512_pd, _mm512_cmp_pd_mask, _mm512_i64gather_pd, _mm512_loadu_pd,
        _mm512_loadu_si512, _mm512_mask_blend_pd, _mm512_permutex2var_pd, _mm512_set1_epi64,
        _mm512_setr_epi64, _mm512_setzero_pd,
    };

    #[inline(always)]
    unsafe fn step(sum: __m512d, comp: __m512d, a: __m512d) -> (__m512d, __m512d) {
        prod_step_512(sum, comp, a, a)
    }

    #[inline(always)]
    unsafe fn open_sq(a: __m512d) -> (__m512d, __m512d) {
        prod_open_512(a, a)
    }

    #[inline(always)]
    unsafe fn abs_max(m: __m512d, v: __m512d, abs_mask: __m512d) -> __m512d {
        let mask_i = _mm512_castpd_si512(abs_mask);
        let av = _mm512_castsi512_pd(_mm512_and_si512(_mm512_castpd_si512(v), mask_i));
        let gt = _mm512_cmp_pd_mask(av, m, _CMP_GT_OQ);
        _mm512_mask_blend_pd(gt, m, av)
    }

    let abs_bits = _mm512_castsi512_pd(_mm512_set1_epi64(0x7fff_ffff_ffff_ffff_u64 as i64));
    let mut row = 0usize;
    while row + 8 <= rows {
        let origin = data.as_ptr().add(row * cols);
        let (mut p, mut c);
        let mut m = _mm512_setzero_pd();
        if cols == 1 {
            let v = _mm512_loadu_pd(origin);
            (p, c) = open_sq(v);
            m = abs_max(m, v, abs_bits);
        } else if cols == 2 {
            let (v0, v1) = cols2_avx512(origin);
            (p, c) = open_sq(v0);
            (p, c) = step(p, c, v1);
            m = abs_max(abs_max(m, v0, abs_bits), v1, abs_bits);
        } else if cols == 3 {
            let (v0, v1, v2) = cols3_avx512(origin);
            (p, c) = open_sq(v0);
            (p, c) = step(p, c, v1);
            (p, c) = step(p, c, v2);
            m = abs_max(
                abs_max(abs_max(m, v0, abs_bits), v1, abs_bits),
                v2,
                abs_bits,
            );
        } else {
            let mut steps = [0_i64; 8];
            for (k, step_k) in steps.iter_mut().enumerate() {
                *step_k = (k * cols) as i64;
            }
            let base = _mm512_loadu_si512(steps.as_ptr().cast());
            let v0 = _mm512_i64gather_pd(_mm512_add_epi64(base, _mm512_set1_epi64(0)), origin, 8);
            (p, c) = open_sq(v0);
            m = abs_max(m, v0, abs_bits);
            for col in 1..cols {
                let index = _mm512_add_epi64(base, _mm512_set1_epi64(col as i64));
                let v = _mm512_i64gather_pd(index, origin, 8);
                (p, c) = step(p, c, v);
                m = abs_max(m, v, abs_bits);
            }
        }
        store_norm8(p, c, m, data, cols, out, row);
        row += 8;
    }
    while row < rows {
        let a = row * cols;
        out[row] = blue_norm2(&data[a..a + cols]);
        row += 1;
    }

    #[inline(always)]
    unsafe fn cols2_avx512(ptr: *const f64) -> (__m512d, __m512d) {
        let a = _mm512_loadu_pd(ptr);
        let b = _mm512_loadu_pd(ptr.add(8));
        let even = _mm512_setr_epi64(0, 2, 4, 6, 8, 10, 12, 14);
        let odd = _mm512_setr_epi64(1, 3, 5, 7, 9, 11, 13, 15);
        (
            _mm512_permutex2var_pd(a, even, b),
            _mm512_permutex2var_pd(a, odd, b),
        )
    }

    #[inline(always)]
    unsafe fn cols3_avx512(ptr: *const f64) -> (__m512d, __m512d, __m512d) {
        let a = _mm512_loadu_pd(ptr);
        let b = _mm512_loadu_pd(ptr.add(8));
        let c = _mm512_loadu_pd(ptr.add(16));
        let mask = 0b1110_0000;
        let ab0 = _mm512_permutex2var_pd(a, _mm512_setr_epi64(0, 3, 6, 9, 12, 15, 0, 0), b);
        let bc0 = _mm512_permutex2var_pd(b, _mm512_setr_epi64(0, 0, 0, 0, 0, 0, 10, 13), c);
        let ab1 = _mm512_permutex2var_pd(a, _mm512_setr_epi64(1, 4, 7, 10, 13, 0, 0, 0), b);
        let bc1 = _mm512_permutex2var_pd(b, _mm512_setr_epi64(0, 0, 0, 0, 0, 8, 11, 14), c);
        let ab2 = _mm512_permutex2var_pd(a, _mm512_setr_epi64(2, 5, 8, 11, 14, 0, 0, 0), b);
        let bc2 = _mm512_permutex2var_pd(b, _mm512_setr_epi64(0, 0, 0, 0, 0, 9, 12, 15), c);
        (
            _mm512_mask_blend_pd(0b1100_0000, ab0, bc0),
            _mm512_mask_blend_pd(mask, ab1, bc1),
            _mm512_mask_blend_pd(mask, ab2, bc2),
        )
    }
}

#[cfg(all(feature = "std", target_arch = "x86_64"))]
#[target_feature(enable = "avx512f")]
#[allow(unsafe_op_in_unsafe_fn)]
unsafe fn prod_step_512(
    sum: core::arch::x86_64::__m512d,
    comp: core::arch::x86_64::__m512d,
    a: core::arch::x86_64::__m512d,
    b: core::arch::x86_64::__m512d,
) -> (core::arch::x86_64::__m512d, core::arch::x86_64::__m512d) {
    use core::arch::x86_64::{_mm512_add_pd, _mm512_fmsub_pd, _mm512_mul_pd, _mm512_sub_pd};
    let h = _mm512_mul_pd(a, b);
    let r = _mm512_fmsub_pd(a, b, h);
    let s = _mm512_add_pd(sum, h);
    let z = _mm512_sub_pd(s, sum);
    let q = _mm512_add_pd(_mm512_sub_pd(sum, _mm512_sub_pd(s, z)), _mm512_sub_pd(h, z));
    let next = _mm512_add_pd(comp, _mm512_add_pd(q, r));
    (s, next)
}

/// First product against a zero accumulator.
/// `TwoSum(0, h)` is `(h, 0)` for a finite product, including a signed zero
/// after the add with `+0`. Later columns use [`prod_step_512`].
#[cfg(all(feature = "std", target_arch = "x86_64"))]
#[target_feature(enable = "avx512f")]
#[allow(unsafe_op_in_unsafe_fn)]
unsafe fn prod_open_512(
    a: core::arch::x86_64::__m512d,
    b: core::arch::x86_64::__m512d,
) -> (core::arch::x86_64::__m512d, core::arch::x86_64::__m512d) {
    use core::arch::x86_64::{_mm512_add_pd, _mm512_fmsub_pd, _mm512_mul_pd, _mm512_setzero_pd};
    let zero = _mm512_setzero_pd();
    let h = _mm512_mul_pd(a, b);
    let r = _mm512_fmsub_pd(a, b, h);
    let sum = _mm512_add_pd(zero, h);
    let comp = _mm512_add_pd(zero, _mm512_add_pd(zero, r));
    (sum, comp)
}

#[cfg(all(feature = "std", target_arch = "x86_64"))]
#[target_feature(enable = "avx512f")]
#[allow(unsafe_op_in_unsafe_fn)]
unsafe fn nonfinite_mask512(v: core::arch::x86_64::__m512d) -> u8 {
    use core::arch::x86_64::{
        _mm512_and_si512, _mm512_castpd_si512, _mm512_cmpeq_epi64_mask, _mm512_set1_epi64,
    };
    let exp = _mm512_set1_epi64(0x7ff0_0000_0000_0000u64 as i64);
    let bits = _mm512_and_si512(_mm512_castpd_si512(v), exp);
    _mm512_cmpeq_epi64_mask(bits, exp)
}

#[cfg(all(feature = "std", target_arch = "x86_64"))]
#[target_feature(enable = "avx512f")]
#[allow(unsafe_op_in_unsafe_fn)]
unsafe fn store_norm8(
    p: core::arch::x86_64::__m512d,
    c: core::arch::x86_64::__m512d,
    m: core::arch::x86_64::__m512d,
    data: &[f64],
    cols: usize,
    out: &mut [f64],
    row: usize,
) {
    use core::arch::x86_64::{
        _CMP_EQ_OQ, _CMP_GE_OQ, _CMP_LE_OQ, _CMP_LT_OQ, _mm512_add_pd, _mm512_cmp_pd_mask,
        _mm512_mask_blend_pd, _mm512_set1_pd, _mm512_setzero_pd, _mm512_sqrt_pd, _mm512_storeu_pd,
    };
    let finite = !nonfinite_mask512(p) & !nonfinite_mask512(c);
    let zero = _mm512_setzero_pd();
    let lo = _mm512_set1_pd(f64::from_bits(0x25b0_0000_0000_0000));
    let hi = _mm512_set1_pd(f64::from_bits(0x5df0_0000_0000_0000));
    let in_band = _mm512_cmp_pd_mask(m, lo, _CMP_GE_OQ) & _mm512_cmp_pd_mask(m, hi, _CMP_LE_OQ);
    let is_zero = _mm512_cmp_pd_mask(m, zero, _CMP_EQ_OQ)
        & _mm512_cmp_pd_mask(p, zero, _CMP_EQ_OQ)
        & _mm512_cmp_pd_mask(c, zero, _CMP_EQ_OQ);
    let good = finite & (in_band | is_zero);
    if good == 0xff {
        let sum = _mm512_add_pd(p, c);
        let neg = _mm512_cmp_pd_mask(sum, zero, _CMP_LT_OQ);
        let clamped = _mm512_mask_blend_pd(neg, sum, zero);
        let rooted = _mm512_sqrt_pd(clamped);
        let result = _mm512_mask_blend_pd(in_band, zero, rooted);
        _mm512_storeu_pd(out.as_mut_ptr().add(row), result);
        return;
    }
    let mut ps = [0.0_f64; 8];
    let mut cs = [0.0_f64; 8];
    let mut ms = [0.0_f64; 8];
    _mm512_storeu_pd(ps.as_mut_ptr(), p);
    _mm512_storeu_pd(cs.as_mut_ptr(), c);
    _mm512_storeu_pd(ms.as_mut_ptr(), m);
    for k in 0..8 {
        let idx = row + k;
        let a = idx * cols;
        out[idx] = finish_norm_lane(ms[k], ps[k], cs[k], &data[a..a + cols]);
    }
}

#[cfg(all(feature = "std", target_arch = "x86_64"))]
#[target_feature(enable = "avx512f")]
#[allow(unsafe_op_in_unsafe_fn)]
unsafe fn dot_rows_avx512(x: &[f64], y: &[f64], rows: usize, cols: usize, out: &mut [f64]) {
    use core::arch::x86_64::{
        __m512d, _mm512_add_epi64, _mm512_i64gather_pd, _mm512_loadu_pd, _mm512_loadu_si512,
        _mm512_set1_epi64,
    };
    let mut row = 0usize;
    while row + 8 <= rows {
        let ox = x.as_ptr().add(row * cols);
        let oy = y.as_ptr().add(row * cols);
        let (mut p, mut c);
        if cols == 1 {
            (p, c) = prod_open_512(_mm512_loadu_pd(ox), _mm512_loadu_pd(oy));
        } else if cols == 2 {
            let (x0, x1) = pair2_avx512(ox);
            let (y0, y1) = pair2_avx512(oy);
            (p, c) = prod_open_512(x0, y0);
            (p, c) = prod_step_512(p, c, x1, y1);
        } else if cols == 3 {
            let (x0, x1, x2) = pair3_avx512(ox);
            let (y0, y1, y2) = pair3_avx512(oy);
            (p, c) = prod_open_512(x0, y0);
            (p, c) = prod_step_512(p, c, x1, y1);
            (p, c) = prod_step_512(p, c, x2, y2);
        } else {
            let mut steps = [0_i64; 8];
            for (k, step_k) in steps.iter_mut().enumerate() {
                *step_k = (k * cols) as i64;
            }
            let base = _mm512_loadu_si512(steps.as_ptr().cast());
            let index0 = _mm512_add_epi64(base, _mm512_set1_epi64(0));
            (p, c) = prod_open_512(
                _mm512_i64gather_pd(index0, ox, 8),
                _mm512_i64gather_pd(index0, oy, 8),
            );
            for col in 1..cols {
                let index = _mm512_add_epi64(base, _mm512_set1_epi64(col as i64));
                let a = _mm512_i64gather_pd(index, ox, 8);
                let b = _mm512_i64gather_pd(index, oy, 8);
                (p, c) = prod_step_512(p, c, a, b);
            }
        }
        store_dot8(p, c, x, y, cols, out, row);
        row += 8;
    }
    while row < rows {
        let a = row * cols;
        out[row] = dot2_row(&x[a..a + cols], &y[a..a + cols]);
        row += 1;
    }

    #[inline(always)]
    unsafe fn pair2_avx512(ptr: *const f64) -> (__m512d, __m512d) {
        use core::arch::x86_64::{_mm512_permutex2var_pd, _mm512_setr_epi64};
        let a = _mm512_loadu_pd(ptr);
        let b = _mm512_loadu_pd(ptr.add(8));
        (
            _mm512_permutex2var_pd(a, _mm512_setr_epi64(0, 2, 4, 6, 8, 10, 12, 14), b),
            _mm512_permutex2var_pd(a, _mm512_setr_epi64(1, 3, 5, 7, 9, 11, 13, 15), b),
        )
    }

    #[inline(always)]
    unsafe fn pair3_avx512(ptr: *const f64) -> (__m512d, __m512d, __m512d) {
        use core::arch::x86_64::{_mm512_mask_blend_pd, _mm512_permutex2var_pd, _mm512_setr_epi64};
        let a = _mm512_loadu_pd(ptr);
        let b = _mm512_loadu_pd(ptr.add(8));
        let c = _mm512_loadu_pd(ptr.add(16));
        let mask = 0b1110_0000;
        let ab0 = _mm512_permutex2var_pd(a, _mm512_setr_epi64(0, 3, 6, 9, 12, 15, 0, 0), b);
        let bc0 = _mm512_permutex2var_pd(b, _mm512_setr_epi64(0, 0, 0, 0, 0, 0, 10, 13), c);
        let ab1 = _mm512_permutex2var_pd(a, _mm512_setr_epi64(1, 4, 7, 10, 13, 0, 0, 0), b);
        let bc1 = _mm512_permutex2var_pd(b, _mm512_setr_epi64(0, 0, 0, 0, 0, 8, 11, 14), c);
        let ab2 = _mm512_permutex2var_pd(a, _mm512_setr_epi64(2, 5, 8, 11, 14, 0, 0, 0), b);
        let bc2 = _mm512_permutex2var_pd(b, _mm512_setr_epi64(0, 0, 0, 0, 0, 9, 12, 15), c);
        (
            _mm512_mask_blend_pd(0b1100_0000, ab0, bc0),
            _mm512_mask_blend_pd(mask, ab1, bc1),
            _mm512_mask_blend_pd(mask, ab2, bc2),
        )
    }
}

#[cfg(all(feature = "std", target_arch = "x86_64"))]
#[target_feature(enable = "avx512f")]
#[allow(unsafe_op_in_unsafe_fn)]
unsafe fn store_dot8(
    p: core::arch::x86_64::__m512d,
    c: core::arch::x86_64::__m512d,
    x: &[f64],
    y: &[f64],
    cols: usize,
    out: &mut [f64],
    row: usize,
) {
    use core::arch::x86_64::{_mm512_add_pd, _mm512_storeu_pd};
    if (nonfinite_mask512(p) | nonfinite_mask512(c)) == 0 {
        let result = _mm512_add_pd(p, c);
        _mm512_storeu_pd(out.as_mut_ptr().add(row), result);
        return;
    }
    let mut ps = [0.0_f64; 8];
    let mut cs = [0.0_f64; 8];
    _mm512_storeu_pd(ps.as_mut_ptr(), p);
    _mm512_storeu_pd(cs.as_mut_ptr(), c);
    for k in 0..8 {
        let idx = row + k;
        let a = idx * cols;
        out[idx] = finish_dot_lane(ps[k], cs[k], &x[a..a + cols], &y[a..a + cols]);
    }
}

#[cfg(all(feature = "std", target_arch = "x86_64"))]
#[target_feature(enable = "avx2,fma")]
#[allow(unsafe_op_in_unsafe_fn)]
unsafe fn norm_rows_avx2(data: &[f64], rows: usize, cols: usize, out: &mut [f64]) {
    use core::arch::x86_64::{
        __m256d, _CMP_GT_OQ, _mm256_add_epi64, _mm256_add_pd, _mm256_andnot_pd, _mm256_blend_pd,
        _mm256_blendv_pd, _mm256_cmp_pd, _mm256_fmsub_pd, _mm256_i64gather_pd, _mm256_loadu_pd,
        _mm256_loadu_si256, _mm256_mul_pd, _mm256_permute4x64_pd, _mm256_set1_epi64x,
        _mm256_set1_pd, _mm256_setzero_pd, _mm256_storeu_pd, _mm256_sub_pd,
    };

    #[inline(always)]
    unsafe fn step(sum: __m256d, comp: __m256d, a: __m256d) -> (__m256d, __m256d) {
        let h = _mm256_mul_pd(a, a);
        let r = _mm256_fmsub_pd(a, a, h);
        let s = _mm256_add_pd(sum, h);
        let z = _mm256_sub_pd(s, sum);
        let q = _mm256_add_pd(_mm256_sub_pd(sum, _mm256_sub_pd(s, z)), _mm256_sub_pd(h, z));
        (s, _mm256_add_pd(comp, _mm256_add_pd(q, r)))
    }

    #[inline(always)]
    unsafe fn abs_max(m: __m256d, v: __m256d, sign: __m256d) -> __m256d {
        let av = _mm256_andnot_pd(sign, v);
        let gt = _mm256_cmp_pd(av, m, _CMP_GT_OQ);
        _mm256_blendv_pd(m, av, gt)
    }

    let sign = _mm256_set1_pd(-0.0);
    let mut row = 0usize;
    while row + 4 <= rows {
        let origin = data.as_ptr().add(row * cols);
        let (mut p, mut c, mut m) = (
            _mm256_setzero_pd(),
            _mm256_setzero_pd(),
            _mm256_setzero_pd(),
        );
        if cols == 1 {
            let v = _mm256_loadu_pd(origin);
            (p, c) = step(p, c, v);
            m = abs_max(m, v, sign);
        } else if cols == 2 {
            let a = _mm256_loadu_pd(origin);
            let b = _mm256_loadu_pd(origin.add(4));
            let (v0, v1) = cols2_avx2(a, b);
            (p, c) = step(p, c, v0);
            (p, c) = step(p, c, v1);
            m = abs_max(abs_max(m, v0, sign), v1, sign);
        } else {
            let mut steps = [0_i64; 4];
            for (k, step_k) in steps.iter_mut().enumerate() {
                *step_k = (k * cols) as i64;
            }
            let base = _mm256_loadu_si256(steps.as_ptr().cast());
            for col in 0..cols {
                let index = _mm256_add_epi64(base, _mm256_set1_epi64x(col as i64));
                let v = _mm256_i64gather_pd(origin, index, 8);
                (p, c) = step(p, c, v);
                m = abs_max(m, v, sign);
            }
        }
        let mut ps = [0.0_f64; 4];
        let mut cs = [0.0_f64; 4];
        let mut ms = [0.0_f64; 4];
        _mm256_storeu_pd(ps.as_mut_ptr(), p);
        _mm256_storeu_pd(cs.as_mut_ptr(), c);
        _mm256_storeu_pd(ms.as_mut_ptr(), m);
        for k in 0..4 {
            let idx = row + k;
            let a = idx * cols;
            out[idx] = finish_norm_lane(ms[k], ps[k], cs[k], &data[a..a + cols]);
        }
        row += 4;
    }
    while row < rows {
        let a = row * cols;
        out[row] = blue_norm2(&data[a..a + cols]);
        row += 1;
    }

    #[inline(always)]
    unsafe fn cols2_avx2(a: __m256d, b: __m256d) -> (__m256d, __m256d) {
        // Low lanes keep A0,A2 or A1,A3. High lanes keep B0,B2 or B1,B3.
        let a_even = _mm256_permute4x64_pd(a, 8);
        let b_even = _mm256_permute4x64_pd(b, 128);
        let a_odd = _mm256_permute4x64_pd(a, 13);
        let b_odd = _mm256_permute4x64_pd(b, 208);
        (
            _mm256_blend_pd(a_even, b_even, 0b1100),
            _mm256_blend_pd(a_odd, b_odd, 0b1100),
        )
    }
}

#[cfg(all(feature = "std", target_arch = "x86_64"))]
#[target_feature(enable = "avx2,fma")]
#[allow(unsafe_op_in_unsafe_fn)]
unsafe fn dot_rows_avx2(x: &[f64], y: &[f64], rows: usize, cols: usize, out: &mut [f64]) {
    use core::arch::x86_64::{
        __m256d, _mm256_add_epi64, _mm256_add_pd, _mm256_blend_pd, _mm256_fmsub_pd,
        _mm256_i64gather_pd, _mm256_loadu_pd, _mm256_loadu_si256, _mm256_mul_pd,
        _mm256_permute4x64_pd, _mm256_set1_epi64x, _mm256_setzero_pd, _mm256_storeu_pd,
        _mm256_sub_pd,
    };

    #[inline(always)]
    unsafe fn step(sum: __m256d, comp: __m256d, a: __m256d, b: __m256d) -> (__m256d, __m256d) {
        let h = _mm256_mul_pd(a, b);
        let r = _mm256_fmsub_pd(a, b, h);
        let s = _mm256_add_pd(sum, h);
        let z = _mm256_sub_pd(s, sum);
        let q = _mm256_add_pd(_mm256_sub_pd(sum, _mm256_sub_pd(s, z)), _mm256_sub_pd(h, z));
        (s, _mm256_add_pd(comp, _mm256_add_pd(q, r)))
    }

    let mut row = 0usize;
    while row + 4 <= rows {
        let ox = x.as_ptr().add(row * cols);
        let oy = y.as_ptr().add(row * cols);
        let (mut p, mut c) = (_mm256_setzero_pd(), _mm256_setzero_pd());
        if cols == 1 {
            (p, c) = step(p, c, _mm256_loadu_pd(ox), _mm256_loadu_pd(oy));
        } else if cols == 2 {
            let (x0, x1) = pair2_avx2(_mm256_loadu_pd(ox), _mm256_loadu_pd(ox.add(4)));
            let (y0, y1) = pair2_avx2(_mm256_loadu_pd(oy), _mm256_loadu_pd(oy.add(4)));
            (p, c) = step(p, c, x0, y0);
            (p, c) = step(p, c, x1, y1);
        } else {
            let mut steps = [0_i64; 4];
            for (k, step_k) in steps.iter_mut().enumerate() {
                *step_k = (k * cols) as i64;
            }
            let base = _mm256_loadu_si256(steps.as_ptr().cast());
            for col in 0..cols {
                let index = _mm256_add_epi64(base, _mm256_set1_epi64x(col as i64));
                let a = _mm256_i64gather_pd(ox, index, 8);
                let b = _mm256_i64gather_pd(oy, index, 8);
                (p, c) = step(p, c, a, b);
            }
        }
        let mut ps = [0.0_f64; 4];
        let mut cs = [0.0_f64; 4];
        _mm256_storeu_pd(ps.as_mut_ptr(), p);
        _mm256_storeu_pd(cs.as_mut_ptr(), c);
        for k in 0..4 {
            let idx = row + k;
            let a = idx * cols;
            out[idx] = finish_dot_lane(ps[k], cs[k], &x[a..a + cols], &y[a..a + cols]);
        }
        row += 4;
    }
    while row < rows {
        let a = row * cols;
        out[row] = dot2_row(&x[a..a + cols], &y[a..a + cols]);
        row += 1;
    }

    #[inline(always)]
    unsafe fn pair2_avx2(a: __m256d, b: __m256d) -> (__m256d, __m256d) {
        let a_even = _mm256_permute4x64_pd(a, 8);
        let b_even = _mm256_permute4x64_pd(b, 128);
        let a_odd = _mm256_permute4x64_pd(a, 13);
        let b_odd = _mm256_permute4x64_pd(b, 208);
        (
            _mm256_blend_pd(a_even, b_even, 0b1100),
            _mm256_blend_pd(a_odd, b_odd, 0b1100),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{blue_norm2, blue_norm2_rows, dot2};
    use alloc::{vec, vec::Vec};

    fn sample(i: usize) -> f64 {
        match i % 17 {
            0 => 0.0,
            1 => -0.0,
            2 => 1.0,
            3 => -2.5,
            4 => 1.0e16,
            5 => 1.0,
            6 => -1.0e16,
            7 => 3.25,
            8 => -0.125,
            9 => 1.0e200,
            10 => 1.0e-200,
            11 => f64::from_bits(0x0000_0000_0000_0001),
            12 => f64::NAN,
            13 => f64::INFINITY,
            14 => f64::NEG_INFINITY,
            15 => -1.0e-20,
            _ => ((i as f64) * 0.37).sin(),
        }
    }

    #[test]
    fn packed_rows_match_the_scalar_kernels() {
        for cols in [0usize, 1, 2, 3, 4, 7, 8, 9] {
            for rows in [0usize, 1, 3, 7, 8, 9, 11, 16, 17] {
                let n = rows * cols;
                let mat: Vec<f64> = (0..n).map(sample).collect();
                let other: Vec<f64> = (0..n).map(|i| sample(i + 100)).collect();
                let mut norms = vec![1.0; rows];
                let mut dots = vec![1.0; rows];
                blue_norm2_rows(&mat, rows, cols, &mut norms);
                dot2_rows(&mat, &other, rows, cols, &mut dots);
                for r in 0..rows {
                    let a = r * cols;
                    let b = a + cols;
                    assert_eq!(
                        norms[r].to_bits(),
                        blue_norm2(&mat[a..b]).to_bits(),
                        "norm rows={rows} cols={cols} row={r}"
                    );
                    assert_eq!(
                        dots[r].to_bits(),
                        dot2(&mat[a..b], &other[a..b]).to_bits(),
                        "dot rows={rows} cols={cols} row={r}"
                    );
                }
            }
        }
        let harsh_x = [1.0e200, 1.0e-200, f64::NAN];
        let harsh_y = [f64::NEG_INFINITY, 1.0e-320, 0.0];
        let mut mat = Vec::new();
        let mut other = Vec::new();
        for _ in 0..11 {
            mat.extend_from_slice(&harsh_x);
            other.extend_from_slice(&harsh_y);
        }
        let mut dots = vec![0.0; 11];
        dot2_rows(&mat, &other, 11, 3, &mut dots);
        let want = dot2(&harsh_x, &harsh_y);
        for dot in dots {
            assert_eq!(dot.to_bits(), want.to_bits());
        }
        let pool = [
            0.0,
            -0.0,
            1.0,
            -2.5,
            1.0e16,
            1.0,
            -1.0e16,
            3.25,
            -0.125,
            1.0e200,
            1.0e-200,
            f64::NAN,
            f64::INFINITY,
            f64::NEG_INFINITY,
            1.0e-320,
        ];
        let rows = 11usize;
        let cols = 3usize;
        let mat: Vec<f64> = (0..rows * cols).map(|i| pool[i % 15]).collect();
        let other: Vec<f64> = (0..rows * cols).map(|i| pool[(i + 4) % 15]).collect();
        let mut dots = vec![0.0; rows];
        dot2_rows(&mat, &other, rows, cols, &mut dots);
        for (r, dot) in dots.iter().enumerate() {
            let a = r * cols;
            let got = dot.to_bits();
            let expect = dot2(&mat[a..a + cols], &other[a..a + cols]).to_bits();
            assert_eq!(got, expect, "mixed row {r} got {got:x} expect {expect:x}");
        }
        #[cfg(all(feature = "std", target_arch = "x86_64"))]
        if crate::eft::isa_flags().avx2 && crate::eft::isa_flags().fma {
            let rows = 11usize;
            let cols = 3usize;
            let n = rows * cols;
            let mat: Vec<f64> = (0..n).map(sample).collect();
            let other: Vec<f64> = (0..n).map(|i| sample(i + 3)).collect();
            let mut norms = vec![0.0; rows];
            let mut dots = vec![0.0; rows];
            unsafe {
                super::norm_rows_avx2(&mat, rows, cols, &mut norms);
                super::dot_rows_avx2(&mat, &other, rows, cols, &mut dots);
            }
            for r in 0..rows {
                let a = r * cols;
                assert_eq!(norms[r].to_bits(), blue_norm2(&mat[a..a + cols]).to_bits());
                assert_eq!(
                    dots[r].to_bits(),
                    dot2(&mat[a..a + cols], &other[a..a + cols]).to_bits()
                );
            }
        }
    }
}
