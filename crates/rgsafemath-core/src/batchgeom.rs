// MIT License
// Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>

//! Batch distance and wrap arithmetic for linkcell and minimage.
//!
//! Every function stores the bits of a plain loop over its rows on every CPU and in every
//! build. With AVX-512F and DQ it takes eight rows at a time, and otherwise four.
//!
//! # Orthorhombic images
//!
//! An axis folds a difference `d` to `d - L floor(d / L + 1/2)`, and one step of `L` more if
//! that is outside `[-L/2, L/2)`. For more than two boxes the product is rounded, so the bits
//! of the result depend on the image that the quotient names. The vector kernels take
//! `d (1 / L)` instead of `d / L`. Both name the same image unless the folded length is next
//! to half a box, and rows with such a length are divided after all.
//!
//! An infinite edge belongs to an axis without images, along which all differences are finite.

use crate::lanes::packed::dispatch;

mod fours;

/// Open squared Euclidean distances from `p` to each row of `qs`.
///
/// `out[k] = |qs[k] - p|^2`, with `(dx*dx + dy*dy) + dz*dz`.
#[inline]
pub fn open_dist2_many(p: [f64; 3], qs: &[[f64; 3]], out: &mut [f64]) {
    let n = qs.len().min(out.len());
    let (qs, out) = (&qs[..n], &mut out[..n]);
    let one_by_one = |qs: &[[f64; 3]], out: &mut [f64]| {
        for (q, out) in qs.iter().zip(out) {
            *out = norm2([q[0] - p[0], q[1] - p[1], q[2] - p[2]]);
        }
    };
    #[cfg(all(feature = "std", target_arch = "x86_64"))]
    if have_avx512() {
        let k = lane_rows(n);
        if k > 0 {
            // Safety: runtime check confirmed AVX-512F and DQ.
            unsafe { avx512::open_dist2(p, &qs[..k], &mut out[..k]) };
        }
        return one_by_one(&qs[k..], &mut out[k..]);
    }
    if n >= 4 {
        return dispatch(fours::Distances {
            cell: fours::Open,
            from: Start::Point(p),
            to: qs,
            out,
        });
    }
    one_by_one(qs, out);
}

/// `(x x + y y) + z z`.
#[inline(always)]
fn norm2([x, y, z]: [f64; 3]) -> f64 {
    (x * x + y * y) + z * z
}

/// Rows of an open batch that the eight-lane kernel takes; the rest go
/// row by row. A masked group is slower than its rows unless it holds
/// four or five rows, or two after a full group.
#[cfg(all(feature = "std", target_arch = "x86_64"))]
#[inline]
const fn lane_rows(n: usize) -> usize {
    match n % 8 {
        4 | 5 => n,
        2 if n >= 8 => n,
        _ => n & !7,
    }
}

/// Open Euclidean distance matrix for the lengths
/// [`open_pair_distances_on_lanes`] leaves off the eight-lane kernel, two
/// columns per step. It stores the bits of [`open_pair_distances`].
#[inline]
pub fn short_open_pair_distances(r: &[[f64; 3]], out: &mut [f64]) {
    let n = r.len();
    assert_eq!(Some(out.len()), n.checked_mul(n));
    #[cfg(target_arch = "x86_64")]
    // Safety: SSE2 is part of x86_64; every index is below n.
    unsafe {
        use core::arch::x86_64::*;
        for i in 0..n {
            let (xi, yi, zi) = (
                _mm_set1_pd(r[i][0]),
                _mm_set1_pd(r[i][1]),
                _mm_set1_pd(r[i][2]),
            );
            let row = out.as_mut_ptr().add(i * n);
            let mut j = 0;
            while j + 2 <= n {
                let (a, b) = (r[j], r[j + 1]);
                let x = _mm_sub_pd(xi, _mm_set_pd(b[0], a[0]));
                let y = _mm_sub_pd(yi, _mm_set_pd(b[1], a[1]));
                let z = _mm_sub_pd(zi, _mm_set_pd(b[2], a[2]));
                let s = _mm_add_pd(
                    _mm_add_pd(_mm_mul_pd(x, x), _mm_mul_pd(y, y)),
                    _mm_mul_pd(z, z),
                );
                _mm_storeu_pd(row.add(j), _mm_sqrt_pd(s));
                j += 2;
            }
            if j < n {
                let (x, y, z) = (r[i][0] - r[j][0], r[i][1] - r[j][1], r[i][2] - r[j][2]);
                *row.add(j) = _mm_cvtsd_f64(_mm_sqrt_pd(_mm_set_sd((x * x + y * y) + z * z)));
            }
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    for i in 0..n {
        for j in 0..n {
            let x = r[i][0] - r[j][0];
            let y = r[i][1] - r[j][1];
            let z = r[i][2] - r[j][2];
            out[i * n + j] = crate::siam::sqrt_f64((x * x + y * y) + z * z);
        }
    }
}

/// Open Euclidean distance matrix of packed rows, `n x n` row-major.
///
/// `out[i*n + j] = |r[i] - r[j]|`.
#[inline]
pub fn open_pair_distances(r: &[[f64; 3]], out: &mut [f64]) {
    let n = r.len();
    assert_eq!(Some(out.len()), n.checked_mul(n));
    #[cfg(all(feature = "std", target_arch = "x86_64"))]
    if open_pair_distances_on_lanes(n) && have_avx512() {
        // Safety: runtime check confirmed AVX-512F and DQ.
        unsafe {
            if n != 4 || !avx512::pairs4(r, out) {
                avx512::pairs(r, out);
            }
        }
        return;
    }
    if n >= 4 {
        return dispatch(fours::Pairs { points: r, out });
    }
    for i in 0..n {
        for j in 0..n {
            let x = r[i][0] - r[j][0];
            let y = r[i][1] - r[j][1];
            let z = r[i][2] - r[j][2];
            out[i * n + j] = crate::siam::sqrt_f64((x * x + y * y) + z * z);
        }
    }
}

/// Whether [`open_pair_distances`] of `n` points runs vector groups where
/// the CPU has them. Square roots dominate, and a group pays for eight of
/// them: at the other lengths too few lanes are live, so the scalar loop,
/// which stores the same bits, is faster.
#[inline]
pub const fn open_pair_distances_on_lanes(n: usize) -> bool {
    !matches!(n, 0..=3 | 5 | 9 | 10)
}

/// Squared orthorhombic minimum-image distances for packed pair lists.
#[inline]
pub fn dist2_ortho_pairs(l: [f64; 3], ps: &[[f64; 3]], qs: &[[f64; 3]], out: &mut [f64]) {
    let n = ps.len().min(qs.len()).min(out.len());
    let (ps, qs, out) = (&ps[..n], &qs[..n], &mut out[..n]);
    #[cfg(all(feature = "std", target_arch = "x86_64"))]
    if n >= 2 && have_avx512() {
        // Safety: runtime check confirmed AVX-512F and DQ, and n is 2 or 3.
        if n <= 3 && unsafe { avx512::dist2_ortho_tiny(l, ps, qs, out) } {
            return;
        }
        if n >= 3 {
            // Safety: runtime check confirmed AVX-512F and DQ, and the lengths agree.
            unsafe { avx512::dist2_ortho_pairs(l[0], l[1], l[2], ps, qs, out) };
            return;
        }
    }
    if n >= 4 {
        return dispatch(fours::Distances {
            cell: fours::Ortho::new(l),
            from: Start::Rows(ps),
            to: qs,
            out,
        });
    }
    for ((p, q), out) in ps.iter().zip(qs).zip(out) {
        *out = dist2_ortho_row(l, [q[0] - p[0], q[1] - p[1], q[2] - p[2]]);
    }
}

/// Squared general-cell minimum-image distances for packed pair lists, with the
/// images of [`wrap_many`].
#[inline]
pub fn dist2_wrap_pairs(
    h: &[[f64; 3]; 3],
    hinv: &[[f64; 3]; 3],
    ps: &[[f64; 3]],
    qs: &[[f64; 3]],
    out: &mut [f64],
) {
    let n = ps.len().min(qs.len()).min(out.len());
    let (ps, qs, out) = (&ps[..n], &qs[..n], &mut out[..n]);
    #[cfg(all(feature = "std", target_arch = "x86_64"))]
    if have_avx512() {
        // Safety: runtime check confirmed AVX-512F and DQ.
        unsafe {
            if n <= 4 {
                avx512::short_dist2_wrap_pairs(h, hinv, ps, qs, out);
            } else {
                avx512::dist2_wrap(h, hinv, Start::Rows(ps), qs, out);
            }
        }
        return;
    }
    if n >= 4 {
        return dispatch(fours::Distances {
            cell: fours::General { h, hinv },
            from: Start::Rows(ps),
            to: qs,
            out,
        });
    }
    for ((p, q), out) in ps.iter().zip(qs).zip(out) {
        let d = [q[0] - p[0], q[1] - p[1], q[2] - p[2]];
        *out = norm2(wrap_one(h, hinv, d));
    }
}

/// Orthorhombic minimum-image wrap of packed differences.
///
/// Each axis is folded into [-L/2, L/2) the way minimage folds one
/// difference: one neighbouring image by two selects, and farther images
/// by d - L floor(d / L + 1/2) followed by the same two selects.
#[inline]
pub fn wrap_ortho_many(l: [f64; 3], diffs: &[[f64; 3]], out: &mut [[f64; 3]]) {
    let n = diffs.len().min(out.len());
    let (diffs, out) = (&diffs[..n], &mut out[..n]);
    // One row costs the masked group more than the scalar wrap.
    #[cfg(all(feature = "std", target_arch = "x86_64"))]
    if n >= 2 && have_avx512() {
        // Safety: runtime check confirmed AVX-512F and DQ.
        unsafe { avx512::wrap_ortho(l, diffs, out) };
        return;
    }
    if n >= 4 {
        return dispatch(fours::OrthoWraps {
            cell: fours::Ortho::new(l),
            diffs,
            out,
        });
    }
    for (d, out) in diffs.iter().zip(out) {
        *out = wrap_ortho_one(l, *d);
    }
}

/// Squared orthorhombic minimum-image distances from p to each row of qs.
#[inline]
pub fn dist2_ortho_many(l: [f64; 3], p: [f64; 3], qs: &[[f64; 3]], out: &mut [f64]) {
    let n = qs.len().min(out.len());
    let (qs, out) = (&qs[..n], &mut out[..n]);
    #[cfg(all(feature = "std", target_arch = "x86_64"))]
    if n >= 3 && have_avx512() {
        // Safety: runtime check confirmed AVX-512F and DQ, and the lengths agree.
        unsafe { avx512::dist2_ortho_many(l[0], l[1], l[2], &p, qs, out) };
        return;
    }
    if n >= 4 {
        return dispatch(fours::Distances {
            cell: fours::Ortho::new(l),
            from: Start::Point(p),
            to: qs,
            out,
        });
    }
    for (q, out) in qs.iter().zip(out) {
        *out = dist2_ortho_row(l, [q[0] - p[0], q[1] - p[1], q[2] - p[2]]);
    }
}

/// Squared minimum-image distances from `p` to each row of `qs` in a general
/// cell, with the images of [`wrap_many`].
#[inline]
pub fn dist2_wrap_many(
    h: &[[f64; 3]; 3],
    hinv: &[[f64; 3]; 3],
    p: [f64; 3],
    qs: &[[f64; 3]],
    out: &mut [f64],
) {
    let n = qs.len().min(out.len());
    let (qs, out) = (&qs[..n], &mut out[..n]);
    #[cfg(all(feature = "std", target_arch = "x86_64"))]
    if have_avx512() {
        // Safety: runtime check confirmed AVX-512F and DQ.
        unsafe { avx512::dist2_wrap(h, hinv, Start::Point(p), qs, out) };
        return;
    }
    if n >= 4 {
        return dispatch(fours::Distances {
            cell: fours::General { h, hinv },
            from: Start::Point(p),
            to: qs,
            out,
        });
    }
    for (q, out) in qs.iter().zip(out) {
        let d = [q[0] - p[0], q[1] - p[1], q[2] - p[2]];
        *out = norm2(wrap_one(h, hinv, d));
    }
}

#[inline(always)]
fn floor_fast(x: f64) -> f64 {
    if x.abs() < INTEGRAL {
        let t = x as i64 as f64;
        if t > x { t - 1.0 } else { t }
    } else {
        x
    }
}

#[inline(always)]
fn wrap_axis(d: f64, length: f64, far: bool) -> f64 {
    let half = 0.5 * length;
    if far {
        let w = d - length * floor_fast(d / length + 0.5);
        let w = if w < -half { w + length } else { w };
        if w >= half { w - length } else { w }
    } else {
        let w = d + if d < -half { length } else { 0.0 };
        w - if w >= half { length } else { 0.0 }
    }
}

#[inline(always)]
fn wrap_ortho_one(l: [f64; 3], d: [f64; 3]) -> [f64; 3] {
    let far = (d[0].abs() >= l[0]) | (d[1].abs() >= l[1]) | (d[2].abs() >= l[2]);
    if far {
        [
            wrap_axis(d[0], l[0], d[0].abs() >= l[0]),
            wrap_axis(d[1], l[1], d[1].abs() >= l[1]),
            wrap_axis(d[2], l[2], d[2].abs() >= l[2]),
        ]
    } else {
        [
            wrap_axis(d[0], l[0], false),
            wrap_axis(d[1], l[1], false),
            wrap_axis(d[2], l[2], false),
        ]
    }
}

#[inline(always)]
fn dist2_ortho_one(l: [f64; 3], d: [f64; 3]) -> f64 {
    let a = [d[0].abs(), d[1].abs(), d[2].abs()];
    let b = [l[0] - a[0], l[1] - a[1], l[2] - a[2]];
    if (b[0] < 0.0) | (b[1] < 0.0) | (b[2] < 0.0) {
        let w = [
            wrap_axis(d[0], l[0], d[0].abs() >= l[0]),
            wrap_axis(d[1], l[1], d[1].abs() >= l[1]),
            wrap_axis(d[2], l[2], d[2].abs() >= l[2]),
        ];
        return (w[0] * w[0] + w[1] * w[1]) + w[2] * w[2];
    }
    let mut w = [0.0; 3];
    for k in 0..3 {
        w[k] = if b[k] < a[k] { b[k] } else { a[k] };
    }
    (w[0] * w[0] + w[1] * w[1]) + w[2] * w[2]
}

/// Rows and columns of a block of tiles in a distance matrix. The tiles of one block and the
/// mirrored ones write to few pages.
const BLOCK: usize = 64;

/// The point that a distance starts from: one for the batch, or one for each row.
#[derive(Clone, Copy)]
enum Start<'a> {
    Point([f64; 3]),
    Rows(&'a [[f64; 3]]),
}

/// From this magnitude on a double has no fractional part.
const INTEGRAL: f64 = 4_503_599_627_370_496.0;

/// The largest double below one half. Halves added with it round away from zero.
const BELOW_HALF: f64 = 0.499_999_999_999_999_94;

/// What one image adds on each axis. An infinite edge has one image, and zero here keeps its
/// product with the image number from being NaN.
#[inline(always)]
fn steps(l: [f64; 3]) -> [f64; 3] {
    l.map(|l| if l < f64::INFINITY { l } else { 0.0 })
}

/// From this many boxes on, a reciprocal no longer names the image of a division.
const LANE_IMAGES: f64 = 524_288.0;

/// Below [`LANE_IMAGES`] boxes, `a / L` and `a (1 / L)` round to the same integer if the
/// folded length is at most this many boxes. Their errors are below `2^-31` boxes.
const SAME_IMAGE: f64 = 0.5 - 1.0 / 1_048_576.0;

/// [`dist2_ortho_one`] without a branch on the image, by the arithmetic of the eight-lane
/// kernel past two boxes. Where that may name another image it takes [`dist2_ortho_one`].
#[inline(always)]
fn dist2_ortho_row(l: [f64; 3], d: [f64; 3]) -> f64 {
    let r = [1.0 / l[0], 1.0 / l[1], 1.0 / l[2]];
    let (mut w, mut same) = ([0.0; 3], true);
    for k in 0..3 {
        let a = d[k].abs();
        // The conversion saturates, and the comparison below then fails.
        let image = (a * r[k] + BELOW_HALF) as i64 as f64;
        w[k] = (a - l[k] * image).abs();
        same &= (a < LANE_IMAGES * l[k]) & (w[k] <= SAME_IMAGE * l[k]);
    }
    if !same {
        return dist2_ortho_one(l, d);
    }
    (w[0] * w[0] + w[1] * w[1]) + w[2] * w[2]
}

/// Fractional minimum-image wrap of packed differences.
///
/// `h[i]` is lattice vector `i`, and `hinv` is the inverse of the matrix with
/// these rows.
/// Each fractional coordinate is reduced by the integer nearest to it, with
/// halves rounded away from zero.
///
/// This finds the shortest image of a difference if that image is shorter than
/// half of the smallest height of the cell, which is its volume divided by its
/// largest face.
/// For a longer one in a skewed cell, another image can be shorter than the
/// result. With the lattice vectors (8, 0, 0), (-4, 4, 0) and (0, 0, 8), the
/// smallest height is 4, and (3.5, 1, 0) becomes (-4.5, 1, 0).
#[inline]
pub fn wrap_many(
    h: &[[f64; 3]; 3],
    hinv: &[[f64; 3]; 3],
    diffs: &[[f64; 3]],
    out: &mut [[f64; 3]],
) {
    let n = diffs.len().min(out.len());
    let (diffs, out) = (&diffs[..n], &mut out[..n]);
    #[cfg(all(feature = "std", target_arch = "x86_64"))]
    if have_avx512() {
        // Safety: runtime check confirmed AVX-512F and DQ.
        unsafe {
            if n <= 4 {
                avx512::short_wrap_many(h, hinv, diffs, out);
            } else {
                avx512::wrap(h, hinv, diffs, out);
            }
        }
        return;
    }
    if n >= 4 {
        return dispatch(fours::Wraps {
            cell: fours::General { h, hinv },
            diffs,
            out,
        });
    }
    for (d, out) in diffs.iter().zip(out) {
        *out = wrap_one(h, hinv, *d);
    }
}

#[inline(always)]
fn round_away(x: f64) -> f64 {
    if x.abs() < INTEGRAL {
        let t = x + BELOW_HALF.copysign(x);
        t as i64 as f64
    } else {
        x
    }
}

#[inline(always)]
#[allow(clippy::needless_range_loop)]
fn wrap_one(h: &[[f64; 3]; 3], hinv: &[[f64; 3]; 3], d: [f64; 3]) -> [f64; 3] {
    let mut s = [0.0; 3];
    for (k, slot) in s.iter_mut().enumerate() {
        let f = (hinv[0][k] * d[0] + hinv[1][k] * d[1]) + hinv[2][k] * d[2];
        *slot = f - round_away(f);
    }
    [
        (h[0][0] * s[0] + h[1][0] * s[1]) + h[2][0] * s[2],
        (h[0][1] * s[0] + h[1][1] * s[1]) + h[2][1] * s[2],
        (h[0][2] * s[0] + h[1][2] * s[1]) + h[2][2] * s[2],
    ]
}

#[cfg(all(feature = "std", target_arch = "x86_64"))]
#[inline(always)]
fn have_avx512() -> bool {
    std::is_x86_feature_detected!("avx512f") && std::is_x86_feature_detected!("avx512dq")
}

#[cfg(all(feature = "std", target_arch = "x86_64"))]
mod avx512 {
    use super::{BELOW_HALF, BLOCK, INTEGRAL, LANE_IMAGES, SAME_IMAGE, Start, steps};
    use core::arch::x86_64::*;

    type V = __m512d;
    type M = __mmask8;

    /// From this size on a distance matrix is written by mirrored tiles. Below,
    /// the transposes cost more than the square roots that they save.
    const MIRRORED_FROM: usize = 16;
    /// Points whose axes fit on the stack.
    const FEW: usize = 448;
    /// Lanes of a vector, then of a second one. Eight from the `k`th slide the
    /// first down by `k` and fill it from the second.
    const SLIDE: [i64; 16] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15];

    /// Runs `f(row, load masks, row mask)` on groups of eight rows from
    /// `from`, the last one masked. Stops at the first group `f` refuses and
    /// returns its row, or `n`.
    #[inline(always)]
    fn groups(from: usize, n: usize, mut f: impl FnMut(usize, [M; 3], M) -> bool) -> usize {
        let mut i = from;
        while i + 8 <= n {
            if !f(i, [0xff; 3], 0xff) {
                return i;
            }
            i += 8;
        }
        if i < n {
            let lanes = (1u32 << (3 * (n - i))) - 1;
            let m = [lanes as M, (lanes >> 8) as M, (lanes >> 16) as M];
            if !f(i, m, ((1u32 << (n - i)) - 1) as M) {
                return i;
            }
        }
        n
    }

    #[target_feature(enable = "avx512f,avx512dq")]
    #[inline]
    fn idx(i: [i64; 8]) -> __m512i {
        _mm512_setr_epi64(i[0], i[1], i[2], i[3], i[4], i[5], i[6], i[7])
    }

    /// The lanes of `p` that `m` marks, zero elsewhere. A masked load that
    /// reaches past its last lane onto a neighbouring array waits for the
    /// stores there, so a half vector is read as one and nothing as nothing.
    #[target_feature(enable = "avx512f,avx512dq")]
    #[inline]
    unsafe fn load_lanes(p: *const f64, m: M) -> V {
        unsafe {
            match m {
                0xff => _mm512_loadu_pd(p),
                0 => _mm512_setzero_pd(),
                0x0f => _mm512_zextpd256_pd512(_mm256_loadu_pd(p)),
                _ => _mm512_maskz_loadu_pd(m, p),
            }
        }
    }

    /// Packed rows as they lie in memory, zero where the mask is clear. The
    /// address of a vector whose mask is empty can lie past the rows.
    #[target_feature(enable = "avx512f,avx512dq")]
    #[inline]
    unsafe fn load(p: *const f64, m: [M; 3]) -> [V; 3] {
        unsafe {
            [
                load_lanes(p, m[0]),
                load_lanes(p.wrapping_add(8), m[1]),
                load_lanes(p.wrapping_add(16), m[2]),
            ]
        }
    }

    /// Stores the low lanes of `v` that `m` marks. A short group goes out as
    /// whole vectors where it can: a load of a lane just written under a mask
    /// waits for that store to retire, and the caller reads a short batch at
    /// once.
    #[target_feature(enable = "avx512f,avx512dq")]
    #[inline]
    unsafe fn store_lanes(p: *mut f64, m: M, v: V) {
        unsafe {
            if m == 0xff {
                _mm512_storeu_pd(p, v);
            } else if m < 0x0f {
                _mm512_mask_storeu_pd(p, m, v);
            } else {
                _mm256_storeu_pd(p, _mm512_castpd512_pd256(v));
                if m != 0x0f {
                    let high = _mm512_castpd256_pd512(_mm512_extractf64x4_pd::<1>(v));
                    _mm512_mask_storeu_pd(p.add(4), m >> 4, high);
                }
            }
        }
    }

    #[target_feature(enable = "avx512f,avx512dq")]
    #[inline]
    unsafe fn store(p: *mut f64, m: [M; 3], v: [V; 3]) {
        unsafe {
            for k in 0..3 {
                if m[k] != 0 {
                    store_lanes(p.add(8 * k), m[k], v[k]);
                }
            }
        }
    }

    /// `v` repeated in packed-row order over three vectors.
    #[target_feature(enable = "avx512f,avx512dq")]
    #[inline]
    fn splat(v: [f64; 3]) -> [V; 3] {
        let r = _mm512_castpd256_pd512(_mm256_setr_pd(v[0], v[1], v[2], 0.0));
        [
            _mm512_permutexvar_pd(idx([0, 1, 2, 0, 1, 2, 0, 1]), r),
            _mm512_permutexvar_pd(idx([2, 0, 1, 2, 0, 1, 2, 0]), r),
            _mm512_permutexvar_pd(idx([1, 2, 0, 1, 2, 0, 1, 2]), r),
        ]
    }

    /// Eight packed rows as x, y, z.
    #[target_feature(enable = "avx512f,avx512dq")]
    #[inline]
    fn to_axes(v: [V; 3]) -> [V; 3] {
        let [a, b, c] = v;
        let x = _mm512_permutex2var_pd(a, idx([0, 3, 6, 9, 12, 15, 0, 0]), b);
        let y = _mm512_permutex2var_pd(a, idx([1, 4, 7, 10, 13, 0, 0, 0]), b);
        let z = _mm512_permutex2var_pd(a, idx([2, 5, 8, 11, 14, 0, 0, 0]), b);
        [
            _mm512_permutex2var_pd(x, idx([0, 1, 2, 3, 4, 5, 10, 13]), c),
            _mm512_permutex2var_pd(y, idx([0, 1, 2, 3, 4, 8, 11, 14]), c),
            _mm512_permutex2var_pd(z, idx([0, 1, 2, 3, 4, 9, 12, 15]), c),
        ]
    }

    /// Inverse of [`to_axes`].
    #[target_feature(enable = "avx512f,avx512dq")]
    #[inline]
    fn to_rows(v: [V; 3]) -> [V; 3] {
        let [x, y, z] = v;
        let a = _mm512_permutex2var_pd(x, idx([0, 8, 0, 1, 9, 0, 2, 10]), y);
        let b = _mm512_permutex2var_pd(x, idx([0, 3, 11, 0, 4, 12, 0, 5]), y);
        let c = _mm512_permutex2var_pd(x, idx([13, 0, 6, 14, 0, 7, 15, 0]), y);
        [
            _mm512_permutex2var_pd(a, idx([0, 1, 8, 3, 4, 9, 6, 7]), z),
            _mm512_permutex2var_pd(b, idx([10, 1, 2, 11, 4, 5, 12, 7]), z),
            _mm512_permutex2var_pd(c, idx([0, 13, 2, 3, 14, 5, 6, 15]), z),
        ]
    }

    #[target_feature(enable = "avx512f,avx512dq")]
    #[inline]
    fn norm2([x, y, z]: [V; 3]) -> V {
        _mm512_add_pd(
            _mm512_add_pd(_mm512_mul_pd(x, x), _mm512_mul_pd(y, y)),
            _mm512_mul_pd(z, z),
        )
    }

    /// `q - p` on packed rows, zero where the mask is clear.
    #[target_feature(enable = "avx512f,avx512dq")]
    #[inline]
    unsafe fn diff(from: Start, pv: [V; 3], qs: &[[f64; 3]], i: usize, m: [M; 3]) -> [V; 3] {
        unsafe {
            let q = load(qs.as_ptr().add(i).cast(), m);
            let p = match from {
                Start::Point(_) => pv,
                Start::Rows(ps) => load(ps.as_ptr().add(i).cast(), m),
            };
            [
                _mm512_maskz_sub_pd(m[0], q[0], p[0]),
                _mm512_maskz_sub_pd(m[1], q[1], p[1]),
                _mm512_maskz_sub_pd(m[2], q[2], p[2]),
            ]
        }
    }

    #[target_feature(enable = "avx512f,avx512dq")]
    #[inline]
    fn start(from: Start) -> [V; 3] {
        match from {
            Start::Point(p) => splat(p),
            Start::Rows(_) => [_mm512_setzero_pd(); 3],
        }
    }

    /// A lane of `d` is as long as that of `most` or longer, or NaN.
    #[target_feature(enable = "avx512f,avx512dq")]
    #[inline]
    fn past(most: [V; 3], d: [V; 3]) -> bool {
        let mut over = 0;
        for k in 0..3 {
            over |= _mm512_cmp_pd_mask::<_CMP_NLT_UQ>(_mm512_abs_pd(d[k]), most[k]);
        }
        over != 0
    }

    /// Two or three orthorhombic pairs, each row in one 256-bit register
    /// laid out as [x, y, z, z]. Inside two boxes the near form is used, and
    /// past them the image form, as in the wide kernels. Returns false when a
    /// row has to be divided, and the caller then stores all rows.
    #[target_feature(enable = "avx512f,avx512dq")]
    #[inline]
    pub(super) unsafe fn dist2_ortho_tiny(
        l: [f64; 3],
        ps: &[[f64; 3]],
        qs: &[[f64; 3]],
        out: &mut [f64],
    ) -> bool {
        unsafe {
            let n = ps.len();
            let lv = _mm256_setr_pd(l[0], l[1], l[2], l[2]);
            let rv = _mm256_setr_pd(1.0 / l[0], 1.0 / l[1], 1.0 / l[2], 1.0 / l[2]);
            let lim = _mm256_set1_pd(LANE_IMAGES);
            let two = _mm256_set1_pd(2.0);
            let half = _mm256_set1_pd(BELOW_HALF);
            let sign = _mm256_set1_pd(-0.0);
            let row = |v: &[[f64; 3]], i: usize| {
                let p = v.as_ptr().add(i).cast::<f64>();
                let xy = _mm_loadu_pd(p);
                let z = _mm_load_sd(p.add(2));
                _mm256_set_m128d(_mm_movedup_pd(z), xy)
            };
            let mut a = [_mm256_setzero_pd(); 3];
            let mut q = [_mm256_setzero_pd(); 3];
            let mut bad = 0;
            let mut far = 0;
            for i in 0..n {
                let d = _mm256_sub_pd(row(qs, i), row(ps, i));
                a[i] = _mm256_andnot_pd(sign, d);
                q[i] = _mm256_mul_pd(a[i], rv);
                bad |= _mm256_movemask_pd(_mm256_cmp_pd::<_CMP_NLT_UQ>(q[i], lim));
                far |= _mm256_movemask_pd(_mm256_cmp_pd::<_CMP_NLT_UQ>(q[i], two));
            }
            if bad != 0 {
                return false;
            }
            let mut store = |i: usize, w: __m256d| {
                let s = _mm256_mul_pd(w, w);
                let xy = _mm256_hadd_pd(s, s);
                let zz = _mm256_permute2f128_pd::<0x11>(s, s);
                let t = _mm256_add_pd(xy, zz);
                *out.as_mut_ptr().add(i) = _mm_cvtsd_f64(_mm256_castpd256_pd128(t));
            };
            if far == 0 {
                for (i, &ai) in a.iter().enumerate().take(n) {
                    let one = _mm256_sub_pd(ai, lv);
                    let two_l = _mm256_sub_pd(lv, one);
                    store(
                        i,
                        _mm256_min_pd(two_l, _mm256_min_pd(_mm256_andnot_pd(sign, one), ai)),
                    );
                }
                return true;
            }
            let most = _mm256_mul_pd(lv, _mm256_set1_pd(SAME_IMAGE));
            let mut same = true;
            for (i, (&ai, &qi)) in a.iter().zip(q.iter()).enumerate().take(n) {
                let t = _mm256_add_pd(qi, half);
                let image = _mm256_round_pd::<{ _MM_FROUND_TO_ZERO | _MM_FROUND_NO_EXC }>(t);
                let w = _mm256_andnot_pd(sign, _mm256_sub_pd(ai, _mm256_mul_pd(lv, image)));
                same &= _mm256_movemask_pd(_mm256_cmp_pd::<_CMP_LE_OQ>(w, most)) == 0xf;
                store(i, w);
            }
            same
        }
    }

    /// Whether every quotient `a (1 / L)` is below two: a double from 2 up, or
    /// NaN, has its top exponent bit set.
    #[target_feature(enable = "avx512f,avx512dq")]
    #[inline]
    fn inside_two(q: [V; 3]) -> bool {
        _mm512_test_epi64_mask(any(q), _mm512_set1_epi64(1 << 62)) == 0
    }

    /// Squared orthorhombic distances of `a = |d|` with every row inside two
    /// boxes: the folded length is the shortest of `a`, `|a - L|` and
    /// `L - (a - L)`, each exact where it is the shortest, so no image number
    /// is needed. `None` when a row is past two boxes.
    #[target_feature(enable = "avx512f,avx512dq")]
    #[inline]
    fn near_dist2(l: [V; 3], a: [V; 3]) -> Option<V> {
        let one = [0, 1, 2].map(|k| _mm512_sub_pd(a[k], l[k]));
        // Past two boxes `a - L` exceeds `L` even when it rounds.
        let two = [0, 1, 2].map(|k| _mm512_sub_pd(l[k], one[k]));
        if _mm512_movepi64_mask(any(two)) != 0 {
            return None;
        }
        Some(norm2([0, 1, 2].map(|k| {
            _mm512_min_pd(two[k], _mm512_min_pd(_mm512_abs_pd(one[k]), a[k]))
        })))
    }

    /// Squared orthorhombic distances of `a = |d|` at any image, `a - L n`
    /// with `n = trunc(q + 1/2)` for `q = a (1 / L)`. `l` has the [`steps`],
    /// and `most` is [`SAME_IMAGE`] boxes. `None` when a row has to be
    /// divided: it is folded to more than that, is [`LANE_IMAGES`] boxes long
    /// or more, or NaN.
    #[target_feature(enable = "avx512f,avx512dq")]
    #[inline]
    fn image_dist2(l: [V; 3], most: [V; 3], a: [V; 3], q: [V; 3]) -> Option<V> {
        // Added to 2^52 and rounded down, a quotient leaves its image number
        // in the low bits, so one comparison bounds the three axes.
        let shift = _mm512_set1_pd(INTEGRAL);
        let n = q.map(|q| {
            let q = _mm512_add_pd(q, _mm512_set1_pd(BELOW_HALF));
            _mm512_add_round_pd::<{ _MM_FROUND_TO_ZERO | _MM_FROUND_NO_EXC }>(q, shift)
        });
        let last = _mm512_set1_epi64(INTEGRAL.to_bits() as i64 + LANE_IMAGES as i64);
        let far = _mm512_cmpge_epu64_mask(any(n), last);
        let w = [0, 1, 2].map(|k| {
            _mm512_abs_pd(_mm512_sub_pd(
                a[k],
                _mm512_mul_pd(l[k], _mm512_sub_pd(n[k], shift)),
            ))
        });
        // The sign bit of a lane is set where `most` is below the length.
        let over = [0, 1, 2].map(|k| _mm512_sub_pd(most[k], w[k]));
        if far | _mm512_movepi64_mask(any(over)) != 0 {
            return None;
        }
        Some(norm2(w))
    }

    /// Squared orthorhombic distances of `d` for any input, by the operations
    /// of the scalar form.
    #[target_feature(enable = "avx512f,avx512dq")]
    #[inline]
    fn divided_dist2(l: [V; 3], d: [V; 3]) -> V {
        norm2([0, 1, 2].map(|k| {
            let half = _mm512_mul_pd(l[k], _mm512_set1_pd(0.5));
            let a = _mm512_abs_pd(d[k]);
            let past_one = _mm512_cmp_pd_mask::<_CMP_GE_OQ>(a, l[k]);
            let near = _mm512_min_pd(_mm512_sub_pd(l[k], a), a);
            _mm512_mask_mov_pd(near, past_one, divided_wrap(l[k], half, d[k]))
        }))
    }

    /// `d - L floor(d / L + 1/2)`, and one step of `L` more where that is
    /// outside `[-L/2, L/2)`.
    #[target_feature(enable = "avx512f,avx512dq")]
    #[inline]
    fn divided_wrap(l: V, half: V, d: V) -> V {
        let q = _mm512_add_pd(_mm512_div_pd(d, l), _mm512_set1_pd(0.5));
        let image = _mm512_roundscale_pd::<0x09>(q);
        fold(l, half, _mm512_sub_pd(d, _mm512_mul_pd(l, image)))
    }

    /// `w` in `[-L/2, L/2)` after at most one step of `L`, for `|w| < L`.
    #[target_feature(enable = "avx512f,avx512dq")]
    #[inline]
    fn fold(l: V, half: V, w: V) -> V {
        let up = _mm512_cmp_pd_mask::<_CMP_LT_OQ>(w, _mm512_sub_pd(_mm512_setzero_pd(), half));
        let w = _mm512_add_pd(w, _mm512_maskz_mov_pd(up, l));
        let down = _mm512_cmp_pd_mask::<_CMP_GE_OQ>(w, half);
        _mm512_mask_sub_pd(w, down, w, l)
    }

    /// The bits set in any of three vectors.
    #[target_feature(enable = "avx512f,avx512dq")]
    #[inline]
    fn any(v: [V; 3]) -> __m512i {
        let [a, b, c] = v.map(|v| _mm512_castpd_si512(v));
        _mm512_ternarylogic_epi64::<0xFE>(a, b, c)
    }

    /// Squared orthorhombic distances from `p` for three rows or more.
    #[target_feature(enable = "avx512f,avx512dq")]
    pub(super) unsafe fn dist2_ortho_many(
        lx: f64,
        ly: f64,
        lz: f64,
        p: &[f64; 3],
        qs: &[[f64; 3]],
        out: &mut [f64],
    ) {
        unsafe {
            debug_assert_eq!(qs.len(), out.len());
            let p = p.map(|x| _mm512_set1_pd(x));
            let qs = qs.as_ptr().cast::<f64>();
            dist2_ortho(
                [lx, ly, lz],
                out,
                |k| _mm512_loadu_pd(qs.add(k)),
                |q| [0, 1, 2].map(|k| _mm512_sub_pd(q[k], p[k])),
            )
        }
    }

    /// [`dist2_ortho_many`] with a point for each row.
    #[target_feature(enable = "avx512f,avx512dq")]
    pub(super) unsafe fn dist2_ortho_pairs(
        lx: f64,
        ly: f64,
        lz: f64,
        ps: &[[f64; 3]],
        qs: &[[f64; 3]],
        out: &mut [f64],
    ) {
        unsafe {
            debug_assert!(ps.len() == out.len() && qs.len() == out.len());
            let (ps, qs) = (ps.as_ptr().cast::<f64>(), qs.as_ptr().cast::<f64>());
            dist2_ortho(
                [lx, ly, lz],
                out,
                |k| _mm512_sub_pd(_mm512_loadu_pd(qs.add(k)), _mm512_loadu_pd(ps.add(k))),
                |d| d,
            )
        }
    }

    /// Both distances. `at` reads eight packed coordinates and `apart` turns a
    /// group by axis into `d`.
    ///
    /// The first group chooses the form of the batch: [`near_dist2`] while the
    /// rows stay inside two boxes, or [`image_dist2`] at once, so a far batch
    /// never works out a group twice.
    ///
    /// No access leaves the rows. A masked read past the end waits for stores
    /// to whatever lies there, so a batch below eight rows slides its last
    /// read back inside, and a longer one ends on a whole group that repeats
    /// rows.
    #[target_feature(enable = "avx512f,avx512dq")]
    #[inline]
    unsafe fn dist2_ortho(
        l: [f64; 3],
        out: &mut [f64],
        at: impl Fn(usize) -> V,
        apart: impl Fn([V; 3]) -> [V; 3],
    ) {
        unsafe {
            let n = out.len();
            debug_assert!(n >= 3);
            let op = out.as_mut_ptr();
            let r = l.map(|x| _mm512_set1_pd(1.0 / x));
            let most = l.map(|x| _mm512_set1_pd(SAME_IMAGE * x));
            let edges = l;
            let l = l.map(|x| _mm512_set1_pd(x));
            let abs = |d: [V; 3]| d.map(|d| _mm512_abs_pd(d));
            let quotients = |a: [V; 3]| [0, 1, 2].map(|k| _mm512_mul_pd(a[k], r[k]));
            // Only a far batch needs the steps, so a near one does not form them.
            let far = || steps(edges).map(|x| _mm512_set1_pd(x));
            let any_image =
                |step: [V; 3], d: [V; 3], a: [V; 3], q: [V; 3]| match image_dist2(step, most, a, q)
                {
                    Some(d2) => d2,
                    None => divided_dist2(l, d),
                };
            let group = |i: usize| apart(to_axes([at(3 * i), at(3 * i + 8), at(3 * i + 16)]));
            if n <= 8 {
                let last = |to: usize| {
                    let from = _mm512_loadu_si512(SLIDE.as_ptr().add(8 + to - 3 * n).cast());
                    _mm512_permutex2var_pd(at(3 * n - 8), from, _mm512_setzero_pd())
                };
                let d = match n {
                    8 => group(0),
                    6 | 7 => apart(to_axes([at(0), at(8), last(16)])),
                    _ => apart(to_axes([at(0), last(8), _mm512_setzero_pd()])),
                };
                let a = abs(d);
                let q = quotients(a);
                let near = if inside_two(q) {
                    near_dist2(l, a)
                } else {
                    None
                };
                let d2 = match near {
                    Some(d2) => d2,
                    None => any_image(far(), d, a, q),
                };
                store_lanes(op, ((1u32 << n) - 1) as M, d2);
                return;
            }
            let mut i = 0;
            let mut d = group(i);
            if inside_two(quotients(abs(d))) {
                while let Some(d2) = near_dist2(l, abs(d)) {
                    _mm512_storeu_pd(op.add(i), d2);
                    if i + 8 == n {
                        return;
                    }
                    i = (i + 8).min(n - 8);
                    d = group(i);
                }
            }
            let step = far();
            loop {
                let a = abs(d);
                _mm512_storeu_pd(op.add(i), any_image(step, d, a, quotients(a)));
                if i + 8 == n {
                    return;
                }
                i = (i + 8).min(n - 8);
                d = group(i);
            }
        }
    }

    /// Orthorhombic wrap on packed rows, without a transpose: two selects
    /// while every row is inside one box, then the floor form for the rest.
    #[target_feature(enable = "avx512f,avx512dq")]
    pub(super) unsafe fn wrap_ortho(l: [f64; 3], diffs: &[[f64; 3]], out: &mut [[f64; 3]]) {
        unsafe {
            let n = diffs.len();
            let lv = splat(l);
            let half = lv.map(|v| _mm512_mul_pd(v, _mm512_set1_pd(0.5)));
            let i = groups(0, n, |i, m, _| {
                let d = load(diffs.as_ptr().add(i).cast(), m);
                if past(lv, d) {
                    return false;
                }
                let w = [0, 1, 2].map(|k| fold(lv[k], half[k], d[k]));
                store(out.as_mut_ptr().add(i).cast(), m, w);
                true
            });
            if i == n {
                return;
            }
            let rv = splat(l.map(|x| 1.0 / x));
            let most = splat(l.map(|x| SAME_IMAGE * x));
            let last = splat(l.map(|x| LANE_IMAGES * x));
            groups(i, n, |i, m, _| {
                let d = load(diffs.as_ptr().add(i).cast(), m);
                let mut w = [0, 1, 2].map(|k| {
                    let q = _mm512_add_pd(_mm512_mul_pd(d[k], rv[k]), _mm512_set1_pd(0.5));
                    let image = _mm512_roundscale_pd::<0x09>(q);
                    let w = _mm512_sub_pd(d[k], _mm512_mul_pd(lv[k], image));
                    // -0.0 folds to +0.0, as in the selects.
                    _mm512_add_pd(w, _mm512_setzero_pd())
                });
                if past(most, w) | past(last, d) {
                    // Another image may be the right one, so take the operations
                    // of the scalar form.
                    for k in 0..3 {
                        let past_one = _mm512_cmp_pd_mask::<_CMP_GE_OQ>(_mm512_abs_pd(d[k]), lv[k]);
                        w[k] = _mm512_mask_mov_pd(
                            fold(lv[k], half[k], d[k]),
                            past_one,
                            divided_wrap(lv[k], half[k], d[k]),
                        );
                    }
                }
                store(out.as_mut_ptr().add(i).cast(), m, w);
                true
            });
        }
    }

    /// `m v` per lane, `m` by columns.
    #[target_feature(enable = "avx512f,avx512dq")]
    #[inline]
    fn mul(m: &[[f64; 3]; 3], v: [V; 3]) -> [V; 3] {
        [0, 1, 2].map(|k| {
            _mm512_add_pd(
                _mm512_add_pd(
                    _mm512_mul_pd(_mm512_set1_pd(m[0][k]), v[0]),
                    _mm512_mul_pd(_mm512_set1_pd(m[1][k]), v[1]),
                ),
                _mm512_mul_pd(_mm512_set1_pd(m[2][k]), v[2]),
            )
        })
    }

    /// `s - round(s)` in one instruction per axis, ties to even. `None` when
    /// a lane is a tie, which the scalar form rounds away from zero, or is
    /// too large to have a fraction.
    #[target_feature(enable = "avx512f,avx512dq")]
    #[inline]
    fn reduce(s: [V; 3]) -> Option<[V; 3]> {
        let largest =
            |v: [V; 3]| _mm512_range_pd::<0b1011>(_mm512_range_pd::<0b1011>(v[0], v[1]), v[2]);
        let r = s.map(|v| _mm512_reduce_pd::<0x08>(v));
        let tie = _mm512_cmp_pd_mask::<_CMP_EQ_OQ>(largest(r), _mm512_set1_pd(0.5));
        let huge = _mm512_cmp_pd_mask::<_CMP_GE_OQ>(largest(s), _mm512_set1_pd(INTEGRAL));
        if tie | huge != 0 { None } else { Some(r) }
    }

    /// `r`, the fraction of `s`, with the sign of `s` where that is a zero. The
    /// instructions make `+0.0` of `-0.0`, and the scalar form keeps it.
    #[target_feature(enable = "avx512f,avx512dq")]
    #[inline]
    fn signed(r: [V; 3], s: [V; 3]) -> [V; 3] {
        // A lane takes the second operand if that is of class 2, a zero.
        let table = _mm512_set1_epi64(1 << (4 * 2));
        [0, 1, 2].map(|k| _mm512_fixupimm_pd::<0>(r[k], s[k], table))
    }

    /// `s - round(s)`, halves away from zero.
    #[target_feature(enable = "avx512f,avx512dq")]
    #[inline]
    fn reduce_away(s: [V; 3]) -> [V; 3] {
        s.map(|v| {
            let signed = _mm512_or_pd(
                _mm512_and_pd(v, _mm512_set1_pd(-0.0)),
                _mm512_set1_pd(BELOW_HALF),
            );
            _mm512_sub_pd(v, _mm512_roundscale_pd::<0x0B>(_mm512_add_pd(v, signed)))
        })
    }

    /// Squared general-cell distances. The first group with a tie sends the
    /// rest of the batch to the form that rounds ties away.
    #[target_feature(enable = "avx512f,avx512dq")]
    pub(super) unsafe fn dist2_wrap(
        h: &[[f64; 3]; 3],
        hinv: &[[f64; 3]; 3],
        from: Start,
        qs: &[[f64; 3]],
        out: &mut [f64],
    ) {
        unsafe {
            let n = qs.len();
            let op = out.as_mut_ptr();
            let pv = start(from);
            let i = groups(0, n, |i, m, live| {
                let Some(r) = reduce(mul(hinv, to_axes(diff(from, pv, qs, i, m)))) else {
                    return false;
                };
                store_lanes(op.add(i), live, norm2(mul(h, r)));
                true
            });
            groups(i, n, |i, m, live| {
                let r = reduce_away(mul(hinv, to_axes(diff(from, pv, qs, i, m))));
                store_lanes(op.add(i), live, norm2(mul(h, r)));
                true
            });
        }
    }

    type W = __m256d;

    /// Up to four packed rows as three 256-bit vectors in memory order.
    /// Lanes past the rows are zero, and no load reaches past the rows.
    #[target_feature(enable = "avx512f,avx512dq")]
    #[inline]
    unsafe fn load_short(rows: &[[f64; 3]]) -> [W; 3] {
        unsafe {
            let p = rows.as_ptr().cast::<f64>();
            let z = _mm_setzero_pd();
            match rows.len() {
                1 => [
                    _mm256_set_m128d(_mm_load_sd(p.add(2)), _mm_loadu_pd(p)),
                    _mm256_setzero_pd(),
                    _mm256_setzero_pd(),
                ],
                2 => [
                    _mm256_loadu_pd(p),
                    _mm256_set_m128d(z, _mm_loadu_pd(p.add(4))),
                    _mm256_setzero_pd(),
                ],
                3 => [
                    _mm256_loadu_pd(p),
                    _mm256_loadu_pd(p.add(4)),
                    _mm256_set_m128d(z, _mm_load_sd(p.add(8))),
                ],
                _ => [
                    _mm256_loadu_pd(p),
                    _mm256_loadu_pd(p.add(4)),
                    _mm256_loadu_pd(p.add(8)),
                ],
            }
        }
    }

    /// Four packed rows of a general cell as x, y and z.
    #[target_feature(enable = "avx512f,avx512dq")]
    #[inline]
    fn short_axes([a, b, c]: [W; 3]) -> [W; 3] {
        // a = [x0 y0 z0 x1], b = [y1 z1 x2 y2], c = [z2 x3 y3 z3]
        let (a, b, c) = (
            _mm512_castpd256_pd512(a),
            _mm512_castpd256_pd512(b),
            _mm512_castpd256_pd512(c),
        );
        let x = _mm512_permutex2var_pd(a, idx([0, 3, 10, 13, 0, 0, 0, 0]), b);
        let x = _mm512_permutex2var_pd(x, idx([0, 1, 2, 9, 0, 0, 0, 0]), c);
        let y = _mm512_permutex2var_pd(a, idx([1, 8, 11, 0, 0, 0, 0, 0]), b);
        let y = _mm512_permutex2var_pd(y, idx([0, 1, 2, 10, 0, 0, 0, 0]), c);
        let z = _mm512_permutex2var_pd(a, idx([2, 9, 0, 0, 0, 0, 0, 0]), b);
        let z = _mm512_permutex2var_pd(z, idx([0, 1, 8, 11, 0, 0, 0, 0]), c);
        [
            _mm512_castpd512_pd256(x),
            _mm512_castpd512_pd256(y),
            _mm512_castpd512_pd256(z),
        ]
    }

    /// Inverse of short_axes.
    #[target_feature(enable = "avx512f,avx512dq")]
    #[inline]
    fn short_rows([x, y, z]: [W; 3]) -> [W; 3] {
        let (x, y, z) = (
            _mm512_castpd256_pd512(x),
            _mm512_castpd256_pd512(y),
            _mm512_castpd256_pd512(z),
        );
        let a = _mm512_permutex2var_pd(x, idx([0, 8, 0, 1, 0, 0, 0, 0]), y);
        let a = _mm512_permutex2var_pd(a, idx([0, 1, 8, 3, 0, 0, 0, 0]), z);
        let b = _mm512_permutex2var_pd(y, idx([1, 0, 0, 2, 0, 0, 0, 0]), z);
        let b = _mm512_permutex2var_pd(b, idx([0, 9, 2, 3, 0, 0, 0, 0]), z);
        let b = _mm512_permutex2var_pd(b, idx([0, 1, 10, 3, 0, 0, 0, 0]), x);
        let c = _mm512_permutex2var_pd(z, idx([2, 0, 0, 3, 0, 0, 0, 0]), x);
        let c = _mm512_permutex2var_pd(c, idx([0, 11, 3, 3, 0, 0, 0, 0]), x);
        let c = _mm512_permutex2var_pd(c, idx([0, 1, 11, 3, 0, 0, 0, 0]), y);
        [
            _mm512_castpd512_pd256(a),
            _mm512_castpd512_pd256(b),
            _mm512_castpd512_pd256(c),
        ]
    }

    /// The wrap of four general-cell differences, halves away from zero. With
    /// `SIGNED`, a zero keeps its sign, which a squared length does not show.
    #[target_feature(enable = "avx512f,avx512dq")]
    #[inline]
    fn short_wrap<const SIGNED: bool>(
        h: &[[f64; 3]; 3],
        hinv: &[[f64; 3]; 3],
        d: [W; 3],
    ) -> [W; 3] {
        let mul = |m: &[[f64; 3]; 3], v: [W; 3]| -> [W; 3] {
            [0, 1, 2].map(|k| {
                _mm256_add_pd(
                    _mm256_add_pd(
                        _mm256_mul_pd(_mm256_set1_pd(m[0][k]), v[0]),
                        _mm256_mul_pd(_mm256_set1_pd(m[1][k]), v[1]),
                    ),
                    _mm256_mul_pd(_mm256_set1_pd(m[2][k]), v[2]),
                )
            })
        };
        let half = _mm256_set1_pd(BELOW_HALF);
        let sign = _mm256_set1_pd(-0.0);
        let r = mul(hinv, d).map(|v| {
            let signed = _mm256_or_pd(_mm256_and_pd(v, sign), half);
            let n = _mm256_round_pd::<{ _MM_FROUND_TO_ZERO | _MM_FROUND_NO_EXC }>(_mm256_add_pd(
                v, signed,
            ));
            // The integer zero has no sign, so `-0.0` stays `-0.0`.
            let n = if SIGNED {
                _mm256_add_pd(n, _mm256_setzero_pd())
            } else {
                n
            };
            _mm256_sub_pd(v, n)
        });
        mul(h, r)
    }

    /// Squared general-cell distances of one to four packed pairs.
    #[target_feature(enable = "avx512f,avx512dq")]
    pub(super) unsafe fn short_dist2_wrap_pairs(
        h: &[[f64; 3]; 3],
        hinv: &[[f64; 3]; 3],
        ps: &[[f64; 3]],
        qs: &[[f64; 3]],
        out: &mut [f64],
    ) {
        unsafe {
            let n = qs.len();
            if n == 0 {
                return;
            }
            let q = load_short(qs);
            let p = load_short(ps);
            let d = short_axes([0, 1, 2].map(|k| _mm256_sub_pd(q[k], p[k])));
            let [x, y, z] = short_wrap::<false>(h, hinv, d);
            let s = _mm256_add_pd(
                _mm256_add_pd(_mm256_mul_pd(x, x), _mm256_mul_pd(y, y)),
                _mm256_mul_pd(z, z),
            );
            let o = out.as_mut_ptr();
            match n {
                1 => _mm_store_sd(o, _mm256_castpd256_pd128(s)),
                2 => _mm_storeu_pd(o, _mm256_castpd256_pd128(s)),
                3 => {
                    _mm_storeu_pd(o, _mm256_castpd256_pd128(s));
                    _mm_store_sd(o.add(2), _mm256_extractf128_pd::<1>(s));
                }
                _ => _mm256_storeu_pd(o, s),
            }
        }
    }

    /// General-cell wrap of one to four packed differences.
    #[target_feature(enable = "avx512f,avx512dq")]
    pub(super) unsafe fn short_wrap_many(
        h: &[[f64; 3]; 3],
        hinv: &[[f64; 3]; 3],
        diffs: &[[f64; 3]],
        out: &mut [[f64; 3]],
    ) {
        unsafe {
            let n = diffs.len();
            if n == 0 {
                return;
            }
            let [a, b, c] = short_rows(short_wrap::<true>(h, hinv, short_axes(load_short(diffs))));
            let o = out.as_mut_ptr().cast::<f64>();
            match n {
                1 => {
                    _mm_storeu_pd(o, _mm256_castpd256_pd128(a));
                    _mm_store_sd(o.add(2), _mm256_extractf128_pd::<1>(a));
                }
                2 => {
                    _mm256_storeu_pd(o, a);
                    _mm_storeu_pd(o.add(4), _mm256_castpd256_pd128(b));
                }
                3 => {
                    _mm256_storeu_pd(o, a);
                    _mm256_storeu_pd(o.add(4), b);
                    _mm_store_sd(o.add(8), _mm256_castpd256_pd128(c));
                }
                _ => {
                    _mm256_storeu_pd(o, a);
                    _mm256_storeu_pd(o.add(4), b);
                    _mm256_storeu_pd(o.add(8), c);
                }
            }
        }
    }

    /// General-cell wrap, with the tie rule of [`dist2_wrap`].
    #[target_feature(enable = "avx512f,avx512dq")]
    pub(super) unsafe fn wrap(
        h: &[[f64; 3]; 3],
        hinv: &[[f64; 3]; 3],
        diffs: &[[f64; 3]],
        out: &mut [[f64; 3]],
    ) {
        unsafe {
            let n = diffs.len();
            let i = groups(0, n, |i, m, _| {
                let s = mul(hinv, to_axes(load(diffs.as_ptr().add(i).cast(), m)));
                let Some(r) = reduce(s) else {
                    return false;
                };
                let w = mul(h, signed(r, s));
                store(out.as_mut_ptr().add(i).cast(), m, to_rows(w));
                true
            });
            groups(i, n, |i, m, _| {
                let s = mul(hinv, to_axes(load(diffs.as_ptr().add(i).cast(), m)));
                let w = mul(h, signed(reduce_away(s), s));
                store(out.as_mut_ptr().add(i).cast(), m, to_rows(w));
                true
            });
        }
    }

    #[target_feature(enable = "avx512f,avx512dq")]
    pub(super) unsafe fn open_dist2(p: [f64; 3], qs: &[[f64; 3]], out: &mut [f64]) {
        unsafe {
            let p = p.map(|x| _mm512_set1_pd(x));
            let op = out.as_mut_ptr();
            groups(0, qs.len(), |i, m, live| {
                let q = to_axes(load(qs.as_ptr().add(i).cast(), m));
                let d = [0, 1, 2].map(|k| _mm512_sub_pd(q[k], p[k]));
                store_lanes(op.add(i), live, norm2(d));
                true
            });
        }
    }

    /// `_mm512_sqrt_pd` for a sum of squares, at a third of its cost.
    ///
    /// Two coupled Newton steps on the reciprocal estimate leave `g` within an
    /// ulp of the root; the residual `s - g * g` is then exact under a fused
    /// multiply-add and one more step rounds correctly (Markstein, IBM J. Res.
    /// Dev. 34, 1990). A lane too small or too large to scale takes the
    /// instruction.
    #[target_feature(enable = "avx512f,avx512dq")]
    #[inline]
    unsafe fn sqrt(s: V) -> V {
        const LOW: i64 = 0x0880_0000_0000_0000;
        const HIGH: i64 = 0x7700_0000_0000_0000;
        let bits = _mm512_castpd_si512(s);
        let scaled = _mm512_cmplt_epu64_mask(
            _mm512_sub_epi64(bits, _mm512_set1_epi64(LOW)),
            _mm512_set1_epi64(HIGH - LOW),
        );
        if scaled | _mm512_testn_epi64_mask(bits, bits) != 0xff {
            return _mm512_sqrt_pd(s);
        }
        let half = _mm512_set1_pd(0.5);
        let y = _mm512_rsqrt14_pd(s);
        let mut g = _mm512_mul_pd(s, y);
        let mut h = _mm512_mul_pd(y, half);
        for _ in 0..2 {
            let r = _mm512_fnmadd_pd(g, h, half);
            g = _mm512_fmadd_pd(g, r, g);
            h = _mm512_fmadd_pd(h, r, h);
        }
        _mm512_maskz_fmadd_pd(scaled, _mm512_fnmadd_pd(g, g, s), h, g)
    }

    /// The square roots of eight sums of squares, for the tests.
    #[cfg(test)]
    #[target_feature(enable = "avx512f,avx512dq")]
    pub(super) unsafe fn sqrt8(s: &[f64; 8]) -> [f64; 8] {
        let mut out = [0.0; 8];
        unsafe { _mm512_storeu_pd(out.as_mut_ptr(), sqrt(_mm512_loadu_pd(s.as_ptr()))) };
        out
    }

    /// The distance matrix of four points: six pairs under one square root.
    /// Returns false when a distance is not finite, where the diagonal may be
    /// NaN.
    #[target_feature(enable = "avx512f,avx512dq")]
    pub(super) unsafe fn pairs4(r: &[[f64; 3]], out: &mut [f64]) -> bool {
        unsafe {
            assert!(r.len() == 4 && out.len() == 16);
            let v = to_axes(load(r.as_ptr().cast(), [0xff, 0x0f, 0]));
            let from = idx([0, 0, 0, 1, 1, 2, 0, 0]);
            let to = idx([1, 2, 3, 2, 3, 3, 0, 0]);
            let apart =
                |v| _mm512_sub_pd(_mm512_permutexvar_pd(from, v), _mm512_permutexvar_pd(to, v));
            let d = _mm512_sqrt_pd(norm2([apart(v[0]), apart(v[1]), apart(v[2])]));
            if _mm512_fpclass_pd_mask::<0x99>(d) != 0 {
                return false;
            }
            let low = idx([0, 0, 1, 2, 0, 0, 3, 4]);
            let high = idx([1, 3, 0, 5, 2, 4, 5, 0]);
            let op = out.as_mut_ptr();
            _mm512_storeu_pd(op, _mm512_maskz_permutexvar_pd(0b1101_1110, low, d));
            _mm512_storeu_pd(op.add(8), _mm512_maskz_permutexvar_pd(0b0111_1011, high, d));
            true
        }
    }

    /// The points as x, y and z runs of `np` lanes each, zero past `n`.
    #[target_feature(enable = "avx512f,avx512dq")]
    #[inline]
    unsafe fn split(r: &[[f64; 3]], np: usize, axes: *mut f64) -> [*const f64; 3] {
        unsafe {
            let ax = [axes, axes.add(np), axes.add(2 * np)];
            groups(0, r.len(), |i, m, _| {
                let v = to_axes(load(r.as_ptr().add(i).cast(), m));
                for k in 0..3 {
                    _mm512_storeu_pd(ax[k].add(i), v[k]);
                }
                true
            });
            ax.map(|p| p.cast_const())
        }
    }

    /// Distances from point `i` to the eight points at `j`.
    #[target_feature(enable = "avx512f,avx512dq")]
    #[inline]
    unsafe fn row8(ax: [*const f64; 3], i: usize, j: usize) -> V {
        unsafe {
            sqrt(norm2(ax.map(|p| {
                _mm512_sub_pd(_mm512_set1_pd(*p.add(i)), _mm512_loadu_pd(p.add(j)))
            })))
        }
    }

    #[target_feature(enable = "avx512f,avx512dq")]
    #[inline]
    fn transpose(r: [V; 8]) -> [V; 8] {
        let pair = |a, b| (_mm512_unpacklo_pd(a, b), _mm512_unpackhi_pd(a, b));
        let four = |a, b| {
            (
                _mm512_shuffle_f64x2::<0x88>(a, b),
                _mm512_shuffle_f64x2::<0xDD>(a, b),
            )
        };
        let ((a0, a1), (b0, b1)) = (pair(r[0], r[1]), pair(r[2], r[3]));
        let ((c0, c1), (d0, d1)) = (pair(r[4], r[5]), pair(r[6], r[7]));
        let ((u0, u2), (u1, u3)) = (four(a0, b0), four(a1, b1));
        let ((v0, v2), (v1, v3)) = (four(c0, d0), four(c1, d1));
        let ((w0, w4), (w1, w5)) = (four(u0, v0), four(u1, v1));
        let ((w2, w6), (w3, w7)) = (four(u2, v2), four(u3, v3));
        [w0, w1, w2, w3, w4, w5, w6, w7]
    }

    /// Writes the distance matrix from its upper triangle in tiles of eight by
    /// eight, and each tile once more transposed. The two entries of a pair
    /// square the same three differences.
    #[target_feature(enable = "avx512f,avx512dq")]
    unsafe fn pairs_mirrored(ax: [*const f64; 3], n: usize, op: *mut f64) {
        unsafe {
            let put = |i: usize, j: usize, tile: [V; 8]| {
                let live = 0xff >> (8 - (n - j).min(8));
                for (q, v) in tile.into_iter().enumerate().take(n - i) {
                    store_lanes(op.add((i + q) * n + j), live, v);
                }
            };
            for a in (0..n).step_by(BLOCK) {
                for b in (a..n).step_by(BLOCK) {
                    for i in (a..n.min(a + BLOCK)).step_by(8) {
                        for j in (b.max(i)..n.min(b + BLOCK)).step_by(8) {
                            let mut tile = [_mm512_setzero_pd(); 8];
                            for (q, v) in tile.iter_mut().enumerate() {
                                *v = row8(ax, i + q, j);
                            }
                            put(i, j, tile);
                            if j != i {
                                put(j, i, transpose(tile));
                            }
                        }
                    }
                }
            }
        }
    }

    /// The distance matrix.
    #[target_feature(enable = "avx512f,avx512dq")]
    pub(super) unsafe fn pairs(r: &[[f64; 3]], out: &mut [f64]) {
        unsafe {
            let n = r.len();
            debug_assert_eq!(out.len(), n * n);
            let op = out.as_mut_ptr();
            let np = n.next_multiple_of(8);
            let mut stack = core::mem::MaybeUninit::<[f64; 3 * FEW]>::uninit();
            let mut heap = alloc::vec::Vec::<f64>::new();
            let axes: *mut f64 = if np <= FEW {
                stack.as_mut_ptr().cast()
            } else {
                heap.reserve_exact(3 * np);
                heap.as_mut_ptr()
            };
            let ax = split(r, np, axes);
            if n >= MIRRORED_FROM {
                return pairs_mirrored(ax, n, op);
            }
            for i in 0..n {
                groups(0, n, |j, _, live| {
                    store_lanes(op.add(i * n + j), live, row8(ax, i, j));
                    true
                });
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lanes::packed::testing::on_every_isa;
    use crate::lanes::packed::{Eight, Job};
    use alloc::{vec, vec::Vec};

    #[test]
    fn open_dist2_many_matches_the_plain_sum_of_squares() {
        let qs: Vec<[f64; 3]> = (0..37)
            .map(|i| [i as f64 * 0.3, 1.0 - i as f64, 0.5 * i as f64])
            .collect();
        let p = [0.25, -1.5, 2.0];
        let mut out = vec![0.0; qs.len()];
        open_dist2_many(p, &qs, &mut out);
        for (q, o) in qs.iter().zip(&out) {
            let (x, y, z) = (q[0] - p[0], q[1] - p[1], q[2] - p[2]);
            assert_eq!(o.to_bits(), ((x * x + y * y) + z * z).to_bits());
        }
    }

    #[test]
    fn wrap_many_folds_a_far_difference_into_the_cell() {
        let h = [[10.0, 0.0, 0.0], [0.0, 10.0, 0.0], [0.0, 0.0, 10.0]];
        let hinv = [[0.1, 0.0, 0.0], [0.0, 0.1, 0.0], [0.0, 0.0, 0.1]];
        let d: Vec<[f64; 3]> = (0..19).map(|i| [9.2 + i as f64, -7.0, 0.2]).collect();
        let mut out = vec![[0.0; 3]; d.len()];
        wrap_many(&h, &hinv, &d, &mut out);
        for (a, b) in d.iter().zip(&out) {
            for k in 0..3 {
                assert!(b[k] >= -5.0 - 1e-12 && b[k] <= 5.0 + 1e-12);
                let shift = (a[k] - b[k]) / 10.0;
                assert!((shift - shift.round()).abs() < 1e-12);
            }
        }
    }

    /// Every length a group or its tail can have, and a few long ones.
    fn lengths() -> impl Iterator<Item = usize> {
        (0..=26).chain([31, 32, 33, 64, 257])
    }

    struct Rng(u64);

    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }

        fn uniform(&mut self, span: f64) -> f64 {
            ((self.next() >> 11) as f64 / (1u64 << 53) as f64 - 0.5) * span
        }

        /// Mostly ordinary rows of extent `span`, some with a coordinate that
        /// is a tie, a zero, far, huge or not finite.
        fn rows(&mut self, n: usize, span: f64, odd: &[f64]) -> Vec<[f64; 3]> {
            (0..n)
                .map(|_| {
                    let mut r = [self.uniform(span), self.uniform(span), self.uniform(span)];
                    if !odd.is_empty() && self.next().is_multiple_of(4) {
                        let k = self.next() as usize;
                        r[k % 3] = odd[(k / 3) % odd.len()];
                    }
                    r
                })
                .collect()
        }
    }

    fn same(a: f64, b: f64) -> bool {
        a.to_bits() == b.to_bits() || (a.is_nan() && b.is_nan())
    }

    const ODD: [f64; 16] = [
        0.0,
        -0.0,
        4.0,
        -4.0,
        8.0,
        -8.0,
        12.0,
        -20.0,
        16.0,
        8.0e6,
        -8.0e6,
        1.0e17,
        -1.0e300,
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::NAN,
    ];

    /// The odd values a batch of one test may hold: none, ties, all.
    const MIXES: [&[f64]; 3] = [&[], ODD.split_at(9).0, &ODD];

    /// [`MIXES`] for a cell with these edges. A difference along an infinite one is finite.
    fn mixes(l: [f64; 3]) -> [&'static [f64]; 3] {
        if l.into_iter().all(f64::is_finite) {
            MIXES
        } else {
            [MIXES[0], MIXES[1], &ODD[..13]]
        }
    }

    #[test]
    fn orthorhombic_kernels_store_the_scalar_bits() {
        orthorhombic_kernels_match([8.0, 7.3, 11.1]);
    }

    #[test]
    fn an_axis_with_an_infinite_edge_has_no_images() {
        orthorhombic_kernels_match([8.0, f64::INFINITY, 11.1]);
        orthorhombic_kernels_match([f64::INFINITY; 3]);
        // The first axis takes its third image, and the second one stays as it is.
        let l = [10.0, f64::INFINITY, 10.0];
        let mut d2 = [0.0; 5];
        dist2_ortho_many(l, [0.0; 3], &[[28.0, 40.0, 1.0]; 5], &mut d2);
        assert_eq!(d2, [4.0 + 1600.0 + 1.0; 5]);
    }

    fn orthorhombic_kernels_match(l: [f64; 3]) {
        let mut g = Rng(0x2545_f491_4f6c_dd1d);
        for n in lengths() {
            for span in [1.0, 14.0, 60.0, 1.0e5, 1.0e9, 1.0e19] {
                for odd in mixes(l) {
                    let (ps, qs) = (g.rows(n, 2.0, &[]), g.rows(n, span, odd));
                    let p = [0.0, 0.5, -0.25];
                    let mut d2 = vec![-1.0; n];
                    dist2_ortho_many(l, p, &qs, &mut d2);
                    for (q, o) in qs.iter().zip(&d2) {
                        let w = dist2_ortho_one(l, [q[0] - p[0], q[1] - p[1], q[2] - p[2]]);
                        assert!(same(*o, w), "many n={n} span={span} {q:?}: {o:e} {w:e}");
                    }
                    dist2_ortho_pairs(l, &ps, &qs, &mut d2);
                    for ((p, q), o) in ps.iter().zip(&qs).zip(&d2) {
                        let w = dist2_ortho_one(l, [q[0] - p[0], q[1] - p[1], q[2] - p[2]]);
                        assert!(same(*o, w), "pairs n={n} span={span} {q:?}: {o:e} {w:e}");
                    }
                    let mut out = vec![[-1.0; 3]; n];
                    wrap_ortho_many(l, &qs, &mut out);
                    for (q, o) in qs.iter().zip(&out) {
                        let w = wrap_ortho_one(l, *q);
                        assert!(
                            (0..3).all(|k| same(o[k], w[k])),
                            "wrap n={n} span={span} {q:?}: {o:?} {w:?}"
                        );
                    }
                }
            }
        }
    }

    /// Differences of `k + 1/2` boxes and their neighbours. The product of the box and its
    /// count is rounded here, and a kernel that names another image than the scalar form
    /// returns other bits.
    #[test]
    fn far_ties_keep_the_scalar_bits() {
        let l = [7.3, 11.1, 0.7];
        let mut g = Rng(0x5851_f42d_4c95_7f2d);
        let images = [
            0u32, 1, 2, 3, 4, 5, 6, 7, 100, 1001, 262_143, 524_287, 600_000,
        ];
        for n in 1..=19 {
            for image in images {
                for axis in 0..3 {
                    let mut tie = (image as f64 + 0.5) * l[axis];
                    for _ in 0..4 {
                        tie = tie.next_down();
                    }
                    for step in 0..9 {
                        let row = g.next() as usize % n;
                        let mut qs = g.rows(n, 60.0, &[]);
                        qs[row][axis] = if step % 2 == 0 { tie } else { -tie };
                        tie = tie.next_up();
                        let zeros = vec![[0.0; 3]; n];
                        let (mut many, mut pairs) = (vec![-1.0; n], vec![-1.0; n]);
                        let mut wrapped = zeros.clone();
                        dist2_ortho_many(l, [0.0; 3], &qs, &mut many);
                        dist2_ortho_pairs(l, &zeros, &qs, &mut pairs);
                        wrap_ortho_many(l, &qs, &mut wrapped);
                        for (i, q) in qs.iter().enumerate() {
                            let (d2, w) = (dist2_ortho_one(l, *q), wrap_ortho_one(l, *q));
                            assert!(same(many[i], d2), "many n={n} {q:?}");
                            assert!(same(pairs[i], d2), "pairs n={n} {q:?}");
                            assert!(
                                (0..3).all(|k| same(wrapped[i][k], w[k])),
                                "wrap n={n} {q:?}"
                            );
                        }
                    }
                }
            }
        }
    }

    /// One far row at every place of a near batch, at the lengths where the
    /// lanes change form (two boxes, and the box count that leaves the lanes)
    /// and where the nearest image changes.
    #[test]
    fn a_far_row_anywhere_keeps_the_scalar_bits() {
        let l = [8.0, 7.3, 11.1];
        let mut g = Rng(0x1357_9bdf_0246_8ace);
        let far = |x: f64| [x.next_down(), x, x.next_up()];
        for n in 1..=33 {
            for row in 0..n {
                for axis in 0..3 {
                    let edges = [0.5, 1.0, 1.5, 2.0, 524_288.0, 1.0e6, 1.0e9]
                        .map(|boxes| far(boxes * l[axis]));
                    for d in edges.concat().into_iter().chain([f64::INFINITY, f64::NAN]) {
                        let mut qs = g.rows(n, 14.0, &[]);
                        qs[row][axis] = if row % 2 == 0 { d } else { -d };
                        let ps = vec![[0.0; 3]; n];
                        let (mut many, mut pairs) = (vec![-1.0; n], vec![-1.0; n]);
                        dist2_ortho_many(l, [0.0; 3], &qs, &mut many);
                        dist2_ortho_pairs(l, &ps, &qs, &mut pairs);
                        for ((q, a), b) in qs.iter().zip(&many).zip(&pairs) {
                            let w = dist2_ortho_one(l, *q);
                            assert!(same(*a, w), "many n={n} row={row} {q:?}: {a:e} {w:e}");
                            assert!(same(*b, w), "pairs n={n} row={row} {q:?}: {b:e} {w:e}");
                        }
                    }
                }
            }
        }
    }

    /// The rows on either side of a batch hold NaN and must stay out of it.
    #[test]
    fn a_batch_inside_a_longer_array_reads_and_writes_only_its_rows() {
        let l = [8.0, 7.3, 11.1];
        let mut g = Rng(0x0f1e_2d3c_4b5a_6978);
        for n in 1..=33 {
            for span in [14.0, 60.0] {
                let mut ps = vec![[f64::NAN; 3]; n + 16];
                let mut qs = ps.clone();
                ps[8..8 + n].copy_from_slice(&g.rows(n, 2.0, &[]));
                qs[8..8 + n].copy_from_slice(&g.rows(n, span, &[]));
                let mut out = vec![-1.0; n + 16];
                dist2_ortho_pairs(l, &ps[8..8 + n], &qs[8..8 + n], &mut out[8..8 + n]);
                assert!(out[..8].iter().chain(&out[8 + n..]).all(|o| *o == -1.0));
                assert!(out[8..8 + n].iter().all(|o| *o >= 0.0), "pairs n={n}");
                dist2_ortho_many(l, ps[8], &qs[8..8 + n], &mut out[8..8 + n]);
                assert!(out[..8].iter().chain(&out[8 + n..]).all(|o| *o == -1.0));
                assert!(out[8..8 + n].iter().all(|o| *o >= 0.0), "many n={n}");
            }
        }
    }

    #[test]
    fn general_kernels_store_the_scalar_bits() {
        // Powers of two, so a coordinate can be an exact tie; then a skew cell.
        let eighth = [[0.125, 0.0, 0.0], [0.0, 0.125, 0.0], [0.0, 0.0, 0.125]];
        let eight = [[8.0, 0.0, 0.0], [0.0, 8.0, 0.0], [0.0, 0.0, 8.0]];
        let h = [[8.0, 0.4, 0.1], [0.2, 7.0, 0.3], [0.1, 0.2, 9.0]];
        let hinv = [
            [0.125_16, -0.007_1, -0.001_1],
            [-0.003_5, 0.143_3, -0.004_7],
            [-0.001_3, -0.003_1, 0.111_2],
        ];
        let mut g = Rng(0x9e37_79b9_7f4a_7c15);
        for (h, hinv) in [(eight, eighth), (h, hinv)] {
            for n in lengths() {
                for span in [1.0, 14.0, 1.0e5, 1.0e19] {
                    for odd in MIXES {
                        let (ps, qs) = (g.rows(n, 2.0, &[]), g.rows(n, span, odd));
                        let p = [0.0, 0.5, -0.25];
                        let norm = |p: [f64; 3], q: [f64; 3]| {
                            let w = wrap_one(&h, &hinv, [q[0] - p[0], q[1] - p[1], q[2] - p[2]]);
                            (w[0] * w[0] + w[1] * w[1]) + w[2] * w[2]
                        };
                        let mut d2 = vec![-1.0; n];
                        dist2_wrap_many(&h, &hinv, p, &qs, &mut d2);
                        for (q, o) in qs.iter().zip(&d2) {
                            assert!(same(*o, norm(p, *q)), "many n={n} span={span} {q:?}");
                        }
                        dist2_wrap_pairs(&h, &hinv, &ps, &qs, &mut d2);
                        for ((p, q), o) in ps.iter().zip(&qs).zip(&d2) {
                            assert!(same(*o, norm(*p, *q)), "pairs n={n} span={span} {q:?}");
                        }
                        let mut out = vec![[-1.0; 3]; n];
                        wrap_many(&h, &hinv, &qs, &mut out);
                        for (q, o) in qs.iter().zip(&out) {
                            let w = wrap_one(&h, &hinv, *q);
                            assert!(
                                (0..3).all(|k| same(o[k], w[k])),
                                "wrap n={n} span={span} {q:?}: {o:?} {w:?}"
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn wrap_many_keeps_the_sign_of_a_zero() {
        let eighth = [[0.125, 0.0, 0.0], [0.0, 0.125, 0.0], [0.0, 0.0, 0.125]];
        let eight = [[8.0, 0.0, 0.0], [0.0, 8.0, 0.0], [0.0, 0.0, 8.0]];
        for n in 1..=17 {
            let mut out = vec![[1.0; 3]; n];
            wrap_many(&eight, &eighth, &vec![[-0.0, -1.0, -2.0]; n], &mut out);
            for row in out {
                assert_eq!(row.map(f64::to_bits), [-0.0, -1.0, -2.0].map(f64::to_bits));
            }
        }
    }

    /// Every kernel for four rows, for each kind of vector.
    #[derive(Clone, Copy)]
    struct Fours<'a> {
        l: [f64; 3],
        h: &'a [[f64; 3]; 3],
        hinv: &'a [[f64; 3]; 3],
        ps: &'a [[f64; 3]],
        qs: &'a [[f64; 3]],
    }

    impl Job for Fours<'_> {
        type Out = [Vec<f64>; 9];
        #[inline(always)]
        fn run<E: Eight>(self) -> Self::Out {
            let Self { l, h, hinv, ps, qs } = self;
            let n = qs.len();
            let mut many = [(); 3].map(|()| vec![-1.0; n]);
            let mut pairs = many.clone();
            let mut wraps = [(); 2].map(|()| vec![[-1.0; 3]; n]);
            let mut matrix = vec![-1.0; n * n];
            let ortho = fours::Ortho::new(l);
            let general = fours::General { h, hinv };
            for (start, out) in [
                (Start::Point(ps[0]), &mut many),
                (Start::Rows(ps), &mut pairs),
            ] {
                let [open, orthorhombic, skew] = out;
                fours::Distances {
                    cell: fours::Open,
                    from: start,
                    to: qs,
                    out: open,
                }
                .run::<E>();
                fours::Distances {
                    cell: ortho,
                    from: start,
                    to: qs,
                    out: orthorhombic,
                }
                .run::<E>();
                fours::Distances {
                    cell: general,
                    from: start,
                    to: qs,
                    out: skew,
                }
                .run::<E>();
            }
            fours::OrthoWraps {
                cell: ortho,
                diffs: qs,
                out: &mut wraps[0],
            }
            .run::<E>();
            fours::Wraps {
                cell: general,
                diffs: qs,
                out: &mut wraps[1],
            }
            .run::<E>();
            fours::Pairs {
                points: qs,
                out: &mut matrix,
            }
            .run::<E>();
            let ([a, b, c], [d, e, f]) = (many, pairs);
            let [g, h] = wraps.map(|rows| rows.as_flattened().to_vec());
            [a, b, c, d, e, f, g, h, matrix]
        }
    }

    impl Fours<'_> {
        /// The same results from the scalar forms.
        fn row_by_row(self) -> [Vec<f64>; 9] {
            let Self { l, h, hinv, ps, qs } = self;
            let minus = |q: [f64; 3], p: [f64; 3]| [q[0] - p[0], q[1] - p[1], q[2] - p[2]];
            let distances = |p: &dyn Fn(usize) -> [f64; 3], f: &dyn Fn([f64; 3]) -> f64| {
                let rows = qs.iter().enumerate();
                rows.map(|(i, q)| f(minus(*q, p(i)))).collect::<Vec<_>>()
            };
            let ortho = |d| dist2_ortho_one(l, d);
            let skew = |d| norm2(wrap_one(h, hinv, d));
            let wraps = |f: &dyn Fn([f64; 3]) -> [f64; 3]| {
                let rows: Vec<_> = qs.iter().map(|q| f(*q)).collect();
                rows.as_flattened().to_vec()
            };
            let mut matrix = Vec::new();
            for a in qs {
                matrix.extend(qs.iter().map(|b| norm2(minus(*a, *b)).sqrt()));
            }
            [
                distances(&|_| ps[0], &norm2),
                distances(&|_| ps[0], &ortho),
                distances(&|_| ps[0], &skew),
                distances(&|i| ps[i], &norm2),
                distances(&|i| ps[i], &ortho),
                distances(&|i| ps[i], &skew),
                wraps(&|d| wrap_ortho_one(l, d)),
                wraps(&|d| wrap_one(h, hinv, d)),
                matrix,
            ]
        }
    }

    #[test]
    fn four_rows_at_a_time_store_the_scalar_bits() {
        let eighth = [[0.125, 0.0, 0.0], [0.0, 0.125, 0.0], [0.0, 0.0, 0.125]];
        let eight = [[8.0, 0.0, 0.0], [0.0, 8.0, 0.0], [0.0, 0.0, 8.0]];
        let h = [[8.0, 0.4, 0.1], [0.2, 7.0, 0.3], [0.1, 0.2, 9.0]];
        let hinv = [
            [0.125_16, -0.007_1, -0.001_1],
            [-0.003_5, 0.143_3, -0.004_7],
            [-0.001_3, -0.003_1, 0.111_2],
        ];
        let mut g = Rng(0x6a09_e667_f3bc_c908);
        for (l, h, hinv) in [
            ([8.0; 3], &eight, &eighth),
            ([8.0, 7.3, 11.1], &h, &hinv),
            ([8.0, 7.3, f64::INFINITY], &h, &hinv),
        ] {
            for n in (4..=21).chain([64, 101]) {
                for span in [1.0, 14.0, 60.0, 1.0e5, 1.0e9, 1.0e19] {
                    for odd in mixes(l) {
                        let (ps, qs) = (g.rows(n, 2.0, &[]), g.rows(n, span, odd));
                        let (ps, qs) = (&ps[..], &qs[..]);
                        let job = Fours { l, h, hinv, ps, qs };
                        let want = job.row_by_row();
                        for (isa, got) in on_every_isa(job) {
                            for (k, (got, want)) in got.iter().zip(&want).enumerate() {
                                for (i, (a, b)) in got.iter().zip(want).enumerate() {
                                    assert!(
                                        same(*a, *b),
                                        "{isa}, kernel {k}, n={n} span={span}, place {i}: {a:e} {b:e}"
                                    );
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    /// The matrix of more points than have mirrored tiles.
    #[test]
    fn four_rows_of_a_large_matrix_store_the_scalar_bits() {
        let points = Rng(0xbb67_ae85_84ca_a73b).rows(451, 20.0, &[]);
        #[derive(Clone, Copy)]
        struct Matrix<'a>(&'a [[f64; 3]]);
        impl Job for Matrix<'_> {
            type Out = Vec<f64>;
            #[inline(always)]
            fn run<E: Eight>(self) -> Vec<f64> {
                let points = self.0;
                let mut out = vec![-1.0; points.len() * points.len()];
                let job = fours::Pairs {
                    points,
                    out: &mut out,
                };
                job.run::<E>();
                out
            }
        }
        for (isa, got) in on_every_isa(Matrix(&points)) {
            let mut got = got.iter();
            for a in &points {
                for b in &points {
                    let want = norm2([a[0] - b[0], a[1] - b[1], a[2] - b[2]]).sqrt();
                    assert_eq!(got.next().unwrap().to_bits(), want.to_bits(), "{isa}");
                }
            }
        }
    }

    #[test]
    fn open_kernels_store_the_scalar_bits() {
        let mut g = Rng(0xd1b5_4a32_d192_ed03);
        for n in lengths()
            .chain((27..=40).filter(|n| !matches!(n, 31..=33)))
            .chain([300, 448, 450])
        {
            for span in [1.0e-170, 1.0e-3, 20.0, 1.0e160] {
                for odd in MIXES {
                    let r = g.rows(n, span, odd);
                    let p = [0.25, -1.5, 2.0];
                    let norm = |a: [f64; 3], b: [f64; 3]| {
                        let (x, y, z) = (a[0] - b[0], a[1] - b[1], a[2] - b[2]);
                        (x * x + y * y) + z * z
                    };
                    let mut d2 = vec![-1.0; n];
                    open_dist2_many(p, &r, &mut d2);
                    for (q, o) in r.iter().zip(&d2) {
                        assert!(same(*o, norm(*q, p)), "n={n} span={span} {q:?}");
                    }
                    let mut m = vec![-1.0; n * n];
                    open_pair_distances(&r, &mut m);
                    let mut s = vec![-1.0; n * n];
                    short_open_pair_distances(&r, &mut s);
                    for i in 0..n {
                        for j in 0..n {
                            let (o, w) = (m[i * n + j], norm(r[i], r[j]).sqrt());
                            assert!(same(o, w), "n={n} span={span} ({i}, {j}): {o:e} {w:e}");
                            let o = s[i * n + j];
                            assert!(
                                same(o, w),
                                "short n={n} span={span} ({i}, {j}): {o:e} {w:e}"
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn a_large_pair_matrix_stores_the_scalar_bits() {
        let n = 1027;
        let r = Rng(0x94d0_49bb_1331_11eb).rows(n, 20.0, &[]);
        let mut m = vec![-1.0; n * n];
        open_pair_distances(&r, &mut m);
        for (row, a) in m.chunks_exact(n).zip(&r) {
            for (o, b) in row.iter().zip(&r) {
                let (x, y, z) = (a[0] - b[0], a[1] - b[1], a[2] - b[2]);
                assert_eq!(o.to_bits(), ((x * x + y * y) + z * z).sqrt().to_bits());
            }
        }
    }

    /// Integers `s` whose root lies next to the midpoint of two doubles:
    /// `m^2 = 2^e s + d` for an odd 54-bit `m` and a small `d`.
    #[cfg(all(feature = "std", target_arch = "x86_64"))]
    fn near_midpoints() -> Vec<f64> {
        let mut out = Vec::new();
        for e in [54u32, 55] {
            let mask = (1u128 << e) - 1;
            for d in (-4095i128..4096).filter(|d| d.rem_euclid(8) == 1) {
                let want = (d as u128) & mask;
                let mut r = 1u128;
                for bit in 3..e {
                    if ((r * r) ^ want) >> bit & 1 == 1 {
                        r += 1 << (bit - 1);
                    }
                }
                assert_eq!((r * r) & mask, want);
                for m in [r, r + (1 << (e - 1)), (1 << e) - r, (3 << (e - 1)) - r] {
                    let m = m & mask;
                    let square = m * m;
                    let s = (square.wrapping_sub(d as u128)) >> e;
                    if m >> 53 == 1 && s >> 52 == 1 {
                        out.push(s as f64);
                    }
                }
            }
        }
        out
    }

    #[cfg(all(feature = "std", target_arch = "x86_64"))]
    #[test]
    fn the_fused_square_root_is_correctly_rounded() {
        if !have_avx512() {
            return;
        }
        let check = |s: [f64; 8]| {
            let got = unsafe { avx512::sqrt8(&s) };
            for (s, r) in s.iter().zip(got) {
                assert!(same(r, s.sqrt()), "{s:e}: {r:e} {:e}", s.sqrt());
            }
        };
        let hard = near_midpoints();
        assert!(hard.len() > 1000, "{}", hard.len());
        for &c in hard.as_chunks::<8>().0 {
            for scale in [1.0, 2.0f64.powi(-300), 2.0f64.powi(300), 2.0f64.powi(-52)] {
                check(c.map(|s| s * scale));
            }
        }
        let mut g = Rng(0x853c_49e6_748f_ea9b);
        for _ in 0..200_000 {
            // Two adjacent binades cover every mantissa and exponent parity.
            check(core::array::from_fn(|_| {
                f64::from_bits((g.next() >> 11) | (0x3ff - (g.next() & 1)) << 52)
            }));
        }
        for _ in 0..20_000 {
            check(core::array::from_fn(|_| f64::from_bits(g.next())));
        }
        check([
            0.0,
            -0.0,
            f64::MIN_POSITIVE,
            5.0e-324,
            f64::MAX,
            f64::INFINITY,
            f64::NAN,
            -1.0,
        ]);
        check([0.0, -0.0, 1.0, 4.0, 2.0, 1.0 + f64::EPSILON, 9.0, 0.25]);
    }
}
