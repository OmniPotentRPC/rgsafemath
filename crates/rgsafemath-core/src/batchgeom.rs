//! Batch distance and wrap arithmetic for linkcell and minimage.
//!
//! `open_dist2_many` is the open squared Euclidean distance from one point
//! to packed rows. `wrap_many` is the fractional minimum-image wrap of
//! packed differences. Both keep the plain rounded products of the
//! libraries that call them, eight lanes at a time on AVX-512F.

/// Open squared Euclidean distances from `p` to each row of `qs`.
///
/// `out[k] = |qs[k] - p|^2`, with `(dx*dx + dy*dy) + dz*dz`.
#[inline]
pub fn open_dist2_many(p: [f64; 3], qs: &[[f64; 3]], out: &mut [f64]) {
    let n = qs.len().min(out.len());
    let mut k = 0;
    #[cfg(all(feature = "std", target_arch = "x86_64"))]
    if have_avx512() {
        k = lane_rows(n);
        if k > 0 {
            // Safety: runtime check confirmed AVX-512F and DQ.
            unsafe { avx512::open_dist2(p, &qs[..k], &mut out[..k]) };
        }
        if k == n {
            return;
        }
    }
    while k < n {
        let x = qs[k][0] - p[0];
        let y = qs[k][1] - p[1];
        let z = qs[k][2] - p[2];
        out[k] = (x * x + y * y) + z * z;
        k += 1;
    }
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
    assert_eq!(out.len(), n * n);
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
    assert_eq!(out.len(), n * n);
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
    #[cfg(all(feature = "std", target_arch = "x86_64"))]
    if have_avx512() {
        // A masked group of one row is slower than the row.
        let k = n - (n % 8 == 1) as usize;
        if k > 0 {
            // Safety: runtime check confirmed AVX-512F and DQ.
            unsafe {
                avx512::dist2_ortho(l, avx512::From::Rows(&ps[..k]), &qs[..k], &mut out[..k])
            };
        }
        if k < n {
            let d = [
                qs[k][0] - ps[k][0],
                qs[k][1] - ps[k][1],
                qs[k][2] - ps[k][2],
            ];
            out[k] = dist2_ortho_row(l, d);
        }
        return;
    }
    for k in 0..n {
        let d = [
            qs[k][0] - ps[k][0],
            qs[k][1] - ps[k][1],
            qs[k][2] - ps[k][2],
        ];
        out[k] = dist2_ortho_one(l, d);
    }
}

/// Squared general-cell minimum-image distances for packed pair lists.
#[inline]
pub fn dist2_wrap_pairs(
    h: &[[f64; 3]; 3],
    hinv: &[[f64; 3]; 3],
    ps: &[[f64; 3]],
    qs: &[[f64; 3]],
    out: &mut [f64],
) {
    let n = ps.len().min(qs.len()).min(out.len());
    #[cfg(all(feature = "std", target_arch = "x86_64"))]
    if have_avx512() {
        // Safety: runtime check confirmed AVX-512F and DQ.
        unsafe {
            avx512::dist2_wrap(
                h,
                hinv,
                avx512::From::Rows(&ps[..n]),
                &qs[..n],
                &mut out[..n],
            )
        };
        return;
    }
    for k in 0..n {
        let d = [
            qs[k][0] - ps[k][0],
            qs[k][1] - ps[k][1],
            qs[k][2] - ps[k][2],
        ];
        let w = wrap_one(h, hinv, d);
        out[k] = (w[0] * w[0] + w[1] * w[1]) + w[2] * w[2];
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
    // One row costs the masked group more than the scalar wrap.
    #[cfg(all(feature = "std", target_arch = "x86_64"))]
    if n >= 2 && have_avx512() {
        // Safety: runtime check confirmed AVX-512F and DQ.
        unsafe { avx512::wrap_ortho(l, &diffs[..n], &mut out[..n]) };
        return;
    }
    for i in 0..n {
        out[i] = wrap_ortho_one(l, diffs[i]);
    }
}

/// Squared orthorhombic minimum-image distances from p to each row of qs.
#[inline]
pub fn dist2_ortho_many(l: [f64; 3], p: [f64; 3], qs: &[[f64; 3]], out: &mut [f64]) {
    let n = qs.len().min(out.len());
    #[cfg(all(feature = "std", target_arch = "x86_64"))]
    if have_avx512() {
        // A masked group of one row is slower than the row.
        let k = n - (n % 8 == 1) as usize;
        if k > 0 {
            // Safety: runtime check confirmed AVX-512F and DQ.
            unsafe { avx512::dist2_ortho(l, avx512::From::Point(p), &qs[..k], &mut out[..k]) };
        }
        if k < n {
            out[k] = dist2_ortho_row(l, [qs[k][0] - p[0], qs[k][1] - p[1], qs[k][2] - p[2]]);
        }
        return;
    }
    for k in 0..n {
        let d = [qs[k][0] - p[0], qs[k][1] - p[1], qs[k][2] - p[2]];
        out[k] = dist2_ortho_one(l, d);
    }
}

/// Squared minimum-image distances from p to each row of qs in a
/// general cell. h holds the lattice vectors as columns.
#[inline]
pub fn dist2_wrap_many(
    h: &[[f64; 3]; 3],
    hinv: &[[f64; 3]; 3],
    p: [f64; 3],
    qs: &[[f64; 3]],
    out: &mut [f64],
) {
    let n = qs.len().min(out.len());
    #[cfg(all(feature = "std", target_arch = "x86_64"))]
    if have_avx512() {
        // Safety: runtime check confirmed AVX-512F and DQ.
        unsafe { avx512::dist2_wrap(h, hinv, avx512::From::Point(p), &qs[..n], &mut out[..n]) };
        return;
    }
    for k in 0..n {
        let d = [qs[k][0] - p[0], qs[k][1] - p[1], qs[k][2] - p[2]];
        let w = wrap_one(h, hinv, d);
        out[k] = (w[0] * w[0] + w[1] * w[1]) + w[2] * w[2];
    }
}

#[inline(always)]
fn floor_fast(x: f64) -> f64 {
    if x.abs() < 4503599627370496.0 {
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

/// [`dist2_ortho_one`] without a branch on the image: `|d| - L n` with
/// `n = trunc(|d| (1 / L) + 1/2)`, the arithmetic of
/// the eight-lane kernel past its first form. Beyond a million boxes, or
/// for a NaN, it takes [`dist2_ortho_one`].
#[cfg(all(feature = "std", target_arch = "x86_64"))]
#[inline(always)]
fn dist2_ortho_row(l: [f64; 3], d: [f64; 3]) -> f64 {
    let r = [1.0 / l[0], 1.0 / l[1], 1.0 / l[2]];
    let a = [d[0].abs(), d[1].abs(), d[2].abs()];
    let near = (a[0] < 1.0e6 * l[0]) & (a[1] < 1.0e6 * l[1]) & (a[2] < 1.0e6 * l[2]);
    if !near {
        return dist2_ortho_one(l, d);
    }
    let mut w = [0.0; 3];
    for k in 0..3 {
        let image = (a[k] * r[k] + 0.499_999_999_999_999_94) as i64 as f64;
        w[k] = a[k] - l[k] * image;
    }
    (w[0] * w[0] + w[1] * w[1]) + w[2] * w[2]
}

/// Fractional minimum-image wrap of packed differences.
///
/// `h` holds the lattice vectors as columns and `hinv` is its inverse.
/// Each fractional coordinate is reduced by the integer nearest to it, with
/// halves rounded away from zero, which is the engine wrap.
#[inline]
pub fn wrap_many(
    h: &[[f64; 3]; 3],
    hinv: &[[f64; 3]; 3],
    diffs: &[[f64; 3]],
    out: &mut [[f64; 3]],
) {
    let n = diffs.len().min(out.len());
    #[cfg(all(feature = "std", target_arch = "x86_64"))]
    if have_avx512() {
        // Safety: runtime check confirmed AVX-512F and DQ.
        unsafe { avx512::wrap(h, hinv, &diffs[..n], &mut out[..n]) };
        return;
    }
    for i in 0..n {
        out[i] = wrap_one(h, hinv, diffs[i]);
    }
}

#[inline(always)]
fn round_away(x: f64) -> f64 {
    if x.abs() < 4503599627370496.0 {
        let t = x + 0.499_999_999_999_999_94_f64.copysign(x);
        t as i64 as f64
    } else {
        x
    }
}

#[inline(always)]
fn wrap_one(h: &[[f64; 3]; 3], hinv: &[[f64; 3]; 3], d: [f64; 3]) -> [f64; 3] {
    let mut s = [0.0; 3];
    for k in 0..3 {
        let f = (hinv[0][k] * d[0] + hinv[1][k] * d[1]) + hinv[2][k] * d[2];
        s[k] = f - round_away(f);
    }
    [
        (h[0][0] * s[0] + h[1][0] * s[1]) + h[2][0] * s[2],
        (h[0][1] * s[0] + h[1][1] * s[1]) + h[2][1] * s[2],
        (h[0][2] * s[0] + h[1][2] * s[1]) + h[2][2] * s[2],
    ]
}

#[inline(always)]
fn have_avx512() -> bool {
    #[cfg(all(feature = "std", target_arch = "x86_64"))]
    {
        std::is_x86_feature_detected!("avx512f") && std::is_x86_feature_detected!("avx512dq")
    }
    #[cfg(not(all(feature = "std", target_arch = "x86_64")))]
    {
        false
    }
}

#[cfg(all(feature = "std", target_arch = "x86_64"))]
mod avx512 {
    use core::arch::x86_64::*;

    type V = __m512d;
    type M = __mmask8;

    /// `|d| / L` at or above this leaves the vector orthorhombic form, whose
    /// `d * (1 / L)` no longer names the image the scalar division names.
    const FAST_IMAGES: f64 = 1.0e6;
    /// Sizes whose distance matrix is written by mirrored tiles. Below, the
    /// transposes cost more than the square roots they save; above, the
    /// matrix leaves the second-level cache and the strided writes miss.
    const MIRRORED_FROM: usize = 16;
    const MIRRORED: usize = 448;
    /// From this size four rows of the matrix are written together. The points
    /// and a row no longer share the first-level cache, and four rows then read
    /// the points once.
    const FOURS_FROM: usize = 1024;
    /// From this magnitude a double has no fractional part.
    const INTEGRAL: f64 = 4503599627370496.0;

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

    /// Packed rows as they lie in memory, zero where the mask is clear.
    #[target_feature(enable = "avx512f,avx512dq")]
    #[inline]
    unsafe fn load(p: *const f64, m: [M; 3]) -> [V; 3] {
        unsafe {
            [
                load_lanes(p, m[0]),
                load_lanes(p.add(8), m[1]),
                load_lanes(p.add(16), m[2]),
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

    /// The point a distance starts from: one for the batch, or one per row.
    #[derive(Clone, Copy)]
    pub(super) enum From<'a> {
        Point([f64; 3]),
        Rows(&'a [[f64; 3]]),
    }

    /// `q - p` on packed rows, zero where the mask is clear.
    #[target_feature(enable = "avx512f,avx512dq")]
    #[inline]
    unsafe fn diff(from: From, pv: [V; 3], qs: &[[f64; 3]], i: usize, m: [M; 3]) -> [V; 3] {
        unsafe {
            let q = load(qs.as_ptr().add(i).cast(), m);
            let p = match from {
                From::Point(_) => pv,
                From::Rows(ps) => load(ps.as_ptr().add(i).cast(), m),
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
    fn start(from: From) -> [V; 3] {
        match from {
            From::Point(p) => splat(p),
            From::Rows(_) => [_mm512_setzero_pd(); 3],
        }
    }

    #[inline(always)]
    fn row(from: From, qs: &[[f64; 3]], i: usize) -> [f64; 3] {
        let (q, p) = (
            qs[i],
            match from {
                From::Point(p) => p,
                From::Rows(ps) => ps[i],
            },
        );
        [q[0] - p[0], q[1] - p[1], q[2] - p[2]]
    }

    /// A lane is a full `scale` boxes long, or NaN.
    #[target_feature(enable = "avx512f,avx512dq")]
    #[inline]
    fn past(l: [V; 3], scale: f64, d: [V; 3]) -> bool {
        let s = _mm512_set1_pd(scale);
        let mut over = 0;
        for k in 0..3 {
            over |= _mm512_cmp_pd_mask::<_CMP_NLT_UQ>(_mm512_abs_pd(d[k]), _mm512_mul_pd(l[k], s));
        }
        over != 0
    }

    #[target_feature(enable = "avx512f,avx512dq")]
    #[inline]
    fn recip(l: [f64; 3]) -> [V; 3] {
        splat([1.0 / l[0], 1.0 / l[1], 1.0 / l[2]])
    }

    /// Squared orthorhombic distances. While no row is past two boxes the
    /// folded length is the smallest of `|d|`, `||d| - L|` and `2L - |d|`,
    /// each exact where it is the smallest, so no image number is needed.
    /// The first group past that sends the rest of the batch to
    /// `|d| - L round(|d| / L)`, so a mixed batch mispredicts once.
    #[target_feature(enable = "avx512f,avx512dq")]
    pub(super) unsafe fn dist2_ortho(l: [f64; 3], from: From, qs: &[[f64; 3]], out: &mut [f64]) {
        unsafe {
            let n = qs.len();
            let op = out.as_mut_ptr();
            let lv = splat(l);
            let pv = start(from);
            let negative = |w: [V; 3]| {
                let any = _mm512_ternarylogic_epi64::<0xFE>(
                    _mm512_castpd_si512(w[0]),
                    _mm512_castpd_si512(w[1]),
                    _mm512_castpd_si512(w[2]),
                );
                _mm512_movepi64_mask(any) != 0
            };
            let l2 = lv.map(|v| _mm512_add_pd(v, v));
            let i = groups(0, n, |i, m, live| {
                let d = diff(from, pv, qs, i, m);
                let w = [0, 1, 2].map(|k| {
                    let a = _mm512_abs_pd(d[k]);
                    let one = _mm512_abs_pd(_mm512_sub_pd(a, lv[k]));
                    _mm512_min_pd(_mm512_sub_pd(l2[k], a), _mm512_min_pd(one, a))
                });
                if negative(w) {
                    return false;
                }
                store_lanes(op.add(i), live, norm2(to_axes(w)));
                true
            });
            if i == n {
                return;
            }
            let rv = recip(l);
            groups(i, n, |i, m, live| {
                let d = diff(from, pv, qs, i, m);
                if past(lv, FAST_IMAGES, d) {
                    for (k, o) in out.iter_mut().enumerate().skip(i).take(8) {
                        *o = super::dist2_ortho_one(l, row(from, qs, k));
                    }
                    return true;
                }
                let w = [0, 1, 2].map(|k| {
                    let a = _mm512_abs_pd(d[k]);
                    let q = _mm512_add_pd(
                        _mm512_mul_pd(a, rv[k]),
                        _mm512_set1_pd(0.499_999_999_999_999_94),
                    );
                    let image = _mm512_roundscale_pd::<0x0B>(q);
                    _mm512_sub_pd(a, _mm512_mul_pd(lv[k], image))
                });
                store_lanes(op.add(i), live, norm2(to_axes(w)));
                true
            });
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
            let low = half.map(|v| _mm512_sub_pd(_mm512_setzero_pd(), v));
            let fold = |w: V, k: usize| {
                let up = _mm512_cmp_pd_mask::<_CMP_LT_OQ>(w, low[k]);
                let w = _mm512_add_pd(w, _mm512_maskz_mov_pd(up, lv[k]));
                let down = _mm512_cmp_pd_mask::<_CMP_GE_OQ>(w, half[k]);
                _mm512_mask_sub_pd(w, down, w, lv[k])
            };
            let i = groups(0, n, |i, m, _| {
                let d = load(diffs.as_ptr().add(i).cast(), m);
                if past(lv, 1.0, d) {
                    return false;
                }
                let w = [fold(d[0], 0), fold(d[1], 1), fold(d[2], 2)];
                store(out.as_mut_ptr().add(i).cast(), m, w);
                true
            });
            if i == n {
                return;
            }
            let rv = recip(l);
            groups(i, n, |i, m, _| {
                let d = load(diffs.as_ptr().add(i).cast(), m);
                if past(lv, FAST_IMAGES, d) {
                    for j in i..n.min(i + 8) {
                        out[j] = super::wrap_ortho_one(l, diffs[j]);
                    }
                    return true;
                }
                let w = [0, 1, 2].map(|k| {
                    let q = _mm512_add_pd(_mm512_mul_pd(d[k], rv[k]), _mm512_set1_pd(0.5));
                    let image = _mm512_roundscale_pd::<0x09>(q);
                    fold(_mm512_sub_pd(d[k], _mm512_mul_pd(lv[k], image)), k)
                });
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

    /// `s - round(s)`, halves away from zero.
    #[target_feature(enable = "avx512f,avx512dq")]
    #[inline]
    fn reduce_away(s: [V; 3]) -> [V; 3] {
        s.map(|v| {
            let signed = _mm512_or_pd(
                _mm512_and_pd(v, _mm512_set1_pd(-0.0)),
                _mm512_set1_pd(0.499_999_999_999_999_94),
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
        from: From,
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
                let d = to_axes(load(diffs.as_ptr().add(i).cast(), m));
                let Some(r) = reduce(mul(hinv, d)) else {
                    return false;
                };
                store(out.as_mut_ptr().add(i).cast(), m, to_rows(mul(h, r)));
                true
            });
            groups(i, n, |i, m, _| {
                let d = to_axes(load(diffs.as_ptr().add(i).cast(), m));
                let r = reduce_away(mul(hinv, d));
                store(out.as_mut_ptr().add(i).cast(), m, to_rows(mul(h, r)));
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

    /// The distance matrix of up to [`MIRRORED`] points: the upper triangle
    /// in tiles of eight by eight, and each tile once more transposed. The
    /// two entries of a pair square the same three differences.
    #[target_feature(enable = "avx512f,avx512dq")]
    unsafe fn pairs_mirrored(r: &[[f64; 3]], out: &mut [f64]) {
        unsafe {
            let n = r.len();
            debug_assert!(n <= MIRRORED && out.len() == n * n);
            let op = out.as_mut_ptr();
            let mut stack = core::mem::MaybeUninit::<[f64; 3 * MIRRORED]>::uninit();
            let ax = split(r, n.next_multiple_of(8), stack.as_mut_ptr().cast());
            let put = |i: usize, j: usize, tile: [V; 8]| {
                let live = 0xff >> (8 - (n - j).min(8));
                for (q, v) in tile.into_iter().enumerate().take(n - i) {
                    store_lanes(op.add((i + q) * n + j), live, v);
                }
            };
            for i in (0..n).step_by(8) {
                for j in (i..n).step_by(8) {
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

    /// The distance matrix, a full row at a time so the writes stay in order.
    #[target_feature(enable = "avx512f,avx512dq")]
    pub(super) unsafe fn pairs(r: &[[f64; 3]], out: &mut [f64]) {
        unsafe {
            let n = r.len();
            debug_assert_eq!(out.len(), n * n);
            if (MIRRORED_FROM..=MIRRORED).contains(&n) {
                return pairs_mirrored(r, out);
            }
            let op = out.as_mut_ptr();
            let np = n.next_multiple_of(8);
            let mut stack = core::mem::MaybeUninit::<[f64; 3 * MIRRORED]>::uninit();
            let mut heap = alloc::vec::Vec::<f64>::new();
            let axes: *mut f64 = if np <= MIRRORED {
                stack.as_mut_ptr().cast()
            } else {
                heap.reserve_exact(3 * np);
                heap.as_mut_ptr()
            };
            let ax = split(r, np, axes);
            let rows = |from: usize, many: usize| {
                groups(0, n, |j, _, live| {
                    for i in from..from + many {
                        store_lanes(op.add(i * n + j), live, row8(ax, i, j));
                    }
                    true
                });
            };
            let whole = if n >= FOURS_FROM { n - n % 4 } else { 0 };
            for i in (0..whole).step_by(4) {
                rows(i, 4);
            }
            for i in whole..n {
                rows(i, 1);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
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

    #[test]
    fn orthorhombic_kernels_store_the_scalar_bits() {
        let l = [8.0, 7.3, 11.1];
        let mut g = Rng(0x2545_f491_4f6c_dd1d);
        for n in lengths() {
            for span in [1.0, 14.0, 60.0, 1.0e5, 1.0e9, 1.0e19] {
                for odd in MIXES {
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
                            (0..3).all(|k| o[k] == w[k] || same(o[k], w[k])),
                            "wrap n={n} span={span} {q:?}: {o:?} {w:?}"
                        );
                    }
                }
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
                                (0..3).all(|k| o[k] == w[k] || same(o[k], w[k])),
                                "wrap n={n} span={span} {q:?}: {o:?} {w:?}"
                            );
                        }
                    }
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
        for c in hard.chunks_exact(8) {
            let c: [f64; 8] = c.try_into().unwrap();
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
