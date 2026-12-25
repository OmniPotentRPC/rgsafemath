//! Compensated frame kernels for operation libraries.
//!
//! Reductions use Ogita--Rump--Oishi error-free transformations.
//! On AVX-512F the loops are vectorized. Alignment uses Horn's quaternion.

use crate::eft::{Sum2, two_prod_fma, two_sum};
use crate::repro::ReproAcc;

/// One packed coordinate row.
pub type Row = [f64; 3];

#[cfg(all(feature = "std", target_arch = "x86_64"))]
static AVX512_CACHE: core::sync::atomic::AtomicU8 = core::sync::atomic::AtomicU8::new(0);

#[cfg(all(feature = "std", target_arch = "x86_64"))]
#[inline(always)]
fn avx512_cached() -> bool {
    AVX512_CACHE.load(core::sync::atomic::Ordering::Relaxed) >= 2
}

#[cfg(all(feature = "std", target_arch = "x86_64"))]
#[inline(always)]
fn avx512_dqvl_cached() -> bool {
    AVX512_CACHE.load(core::sync::atomic::Ordering::Relaxed) == 3
}

#[inline(always)]
fn have_avx512() -> bool {
    #[cfg(all(feature = "std", target_arch = "x86_64"))]
    {
        use core::sync::atomic::Ordering;
        let c = AVX512_CACHE.load(Ordering::Relaxed);
        if c != 0 {
            return c >= 2;
        }
        let f = std::is_x86_feature_detected!("avx512f");
        let dqvl = f
            && std::is_x86_feature_detected!("avx512dq")
            && std::is_x86_feature_detected!("avx512vl");
        let code = if dqvl {
            3
        } else if f {
            2
        } else {
            1
        };
        AVX512_CACHE.store(code, Ordering::Relaxed);
        f
    }
    #[cfg(not(all(feature = "std", target_arch = "x86_64")))]
    {
        false
    }
}

#[cfg(all(feature = "std", target_arch = "x86_64"))]
#[cold]
#[inline(never)]
fn detect_avx512dq(cache: &core::sync::atomic::AtomicU8) -> bool {
    let yes = std::is_x86_feature_detected!("avx512f") && std::is_x86_feature_detected!("avx512dq");
    cache.store(
        if yes { 2 } else { 1 },
        core::sync::atomic::Ordering::Relaxed,
    );
    yes
}

#[inline(always)]
fn have_avx512dq() -> bool {
    #[cfg(all(feature = "std", target_arch = "x86_64"))]
    {
        use core::sync::atomic::{AtomicU8, Ordering};
        static CACHE: AtomicU8 = AtomicU8::new(0);
        let c = CACHE.load(Ordering::Relaxed);
        if c != 0 {
            return c == 2;
        }
        detect_avx512dq(&CACHE)
    }
    #[cfg(not(all(feature = "std", target_arch = "x86_64")))]
    {
        false
    }
}

#[inline(always)]
fn have_avx2_fma() -> bool {
    #[cfg(all(feature = "std", target_arch = "x86_64"))]
    {
        use core::sync::atomic::{AtomicU8, Ordering};
        static CACHE: AtomicU8 = AtomicU8::new(0);
        let c = CACHE.load(Ordering::Relaxed);
        if c != 0 {
            return c == 2;
        }
        let yes = std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma");
        CACHE.store(if yes { 2 } else { 1 }, Ordering::Relaxed);
        yes
    }
    #[cfg(not(all(feature = "std", target_arch = "x86_64")))]
    {
        false
    }
}

/// Below this many rows the centroid and covariance run row by row in
/// 256-bit lanes, where the AVX-512 kernels would mostly fold.
const ROWS_SHORT_BELOW: usize = 16;

/// Sum of a slice with Sum2.
#[inline]
pub fn frame_sum(x: &[f64]) -> f64 {
    let n = x.len();
    #[cfg(all(feature = "std", target_arch = "x86_64"))]
    if n >= 8 && avx512_dqvl_cached() {
        return unsafe { avx::mean_impl_dqvl::<false>(x) };
    }
    sum_cold(x)
}

#[cold]
#[inline(never)]
fn sum_cold(x: &[f64]) -> f64 {
    let n = x.len();
    #[cfg(all(feature = "std", target_arch = "x86_64"))]
    if n >= 8 && have_avx512() {
        if avx512_dqvl_cached() {
            return unsafe { avx::mean_impl_dqvl::<false>(x) };
        }
        return unsafe { avx::mean_impl::<false>(x) };
    }
    short_sum(x)
}

#[inline]
fn short_sum(x: &[f64]) -> f64 {
    let n = x.len();
    if n <= 3 {
        return match n {
            0 => 0.0,
            1 => x[0],
            2 => x[0] + x[1],
            _ => {
                let (s, e) = two_sum(x[0], x[1]);
                let (s2, e2) = two_sum(s, x[2]);
                s2 + (e + e2)
            }
        };
    }
    #[cfg(target_arch = "x86_64")]
    {
        use core::arch::x86_64::*;
        unsafe {
            let p = x.as_ptr();
            let mut s0 = _mm_loadu_pd(p);
            let mut s1 = _mm_loadu_pd(p.add(2));
            if n == 4 {
                let t = _mm_add_pd(s0, s1);
                let b = _mm_sub_pd(t, s0);
                let c = _mm_add_pd(_mm_sub_pd(s0, _mm_sub_pd(t, b)), _mm_sub_pd(s1, b));
                let hi = _mm_unpackhi_pd(t, t);
                let hc = _mm_unpackhi_pd(c, c);
                let u = _mm_add_sd(t, hi);
                let bb = _mm_sub_sd(u, t);
                let ee = _mm_add_sd(_mm_sub_sd(t, _mm_sub_sd(u, bb)), _mm_sub_sd(hi, bb));
                let cc = _mm_add_sd(_mm_add_sd(c, hc), ee);
                return _mm_cvtsd_f64(_mm_add_sd(u, cc));
            }
            let mut c0 = _mm_setzero_pd();
            let mut c1 = _mm_setzero_pd();
            let mut i = 4usize;
            while i + 4 <= n {
                let a0 = _mm_loadu_pd(p.add(i));
                let a1 = _mm_loadu_pd(p.add(i + 2));
                let t0 = _mm_add_pd(s0, a0);
                let b0 = _mm_sub_pd(t0, s0);
                let e0 = _mm_add_pd(_mm_sub_pd(s0, _mm_sub_pd(t0, b0)), _mm_sub_pd(a0, b0));
                c0 = _mm_add_pd(c0, e0);
                s0 = t0;
                let t1 = _mm_add_pd(s1, a1);
                let b1 = _mm_sub_pd(t1, s1);
                let e1 = _mm_add_pd(_mm_sub_pd(s1, _mm_sub_pd(t1, b1)), _mm_sub_pd(a1, b1));
                c1 = _mm_add_pd(c1, e1);
                s1 = t1;
                i += 4;
            }
            if i + 2 <= n {
                let a0 = _mm_loadu_pd(p.add(i));
                let t0 = _mm_add_pd(s0, a0);
                let b0 = _mm_sub_pd(t0, s0);
                let e0 = _mm_add_pd(_mm_sub_pd(s0, _mm_sub_pd(t0, b0)), _mm_sub_pd(a0, b0));
                c0 = _mm_add_pd(c0, e0);
                s0 = t0;
                i += 2;
            }
            let t = _mm_add_pd(s0, s1);
            let b = _mm_sub_pd(t, s0);
            let e = _mm_add_pd(_mm_sub_pd(s0, _mm_sub_pd(t, b)), _mm_sub_pd(s1, b));
            let c = _mm_add_pd(_mm_add_pd(c0, c1), e);
            let hi = _mm_unpackhi_pd(t, t);
            let hc = _mm_unpackhi_pd(c, c);
            let u = _mm_add_sd(t, hi);
            let bb = _mm_sub_sd(u, t);
            let ee = _mm_add_sd(_mm_sub_sd(t, _mm_sub_sd(u, bb)), _mm_sub_sd(hi, bb));
            let cc = _mm_add_sd(_mm_add_sd(c, hc), ee);
            let mut acc = Sum2::from_parts(_mm_cvtsd_f64(u), _mm_cvtsd_f64(cc));
            while i < n {
                acc.add(*p.add(i));
                i += 1;
            }
            acc.value()
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        crate::eft::sum2(x)
    }
}

#[cold]
#[inline(never)]
fn mean_cold(x: &[f64]) -> f64 {
    let n = x.len();
    #[cfg(all(feature = "std", target_arch = "x86_64"))]
    if n >= 8 && have_avx512() {
        if avx512_dqvl_cached() {
            return unsafe { avx::mean_impl_dqvl::<true>(x) };
        }
        return unsafe { avx::mean_impl::<true>(x) };
    }
    short_sum(x) / (n as i64) as f64
}

/// Mean of a slice with Sum2. A value that is not finite gives the mean of
/// the plain sum, whose infinity the compensation would turn into NaN.
#[inline]
pub fn frame_mean(x: &[f64]) -> f64 {
    let m = mean_sum2(x);
    if m.is_nan() {
        return x.iter().sum::<f64>() / (x.len() as i64) as f64;
    }
    m
}

#[inline(always)]
fn mean_sum2(x: &[f64]) -> f64 {
    let n = x.len();
    if n < 8 {
        return short_sum(x) / (n as i64) as f64;
    }
    #[cfg(all(feature = "std", target_arch = "x86_64"))]
    if n >= 8 && avx512_dqvl_cached() {
        return unsafe { avx::mean_impl_dqvl::<true>(x) };
    }
    mean_cold(x)
}

#[cold]
#[inline(never)]
fn centroid_cold(r: &[Row], w: &[f64]) -> Row {
    let n = r.len().min(w.len());
    #[cfg(all(feature = "std", target_arch = "x86_64"))]
    if r.len() == w.len() && n >= 1 && have_avx512() {
        return unsafe { avx::centroid(r, w) };
    }
    let mut acc = [Sum2::new(); 3];
    for i in 0..n {
        for d in 0..3 {
            acc[d].add_prod(w[i], r[i][d]);
        }
    }
    [acc[0].value(), acc[1].value(), acc[2].value()]
}

/// Weighted centroid of packed rows, `sum_i w_i r_i`.
#[inline]
pub fn frame_centroid(r: &[Row], w: &[f64]) -> Row {
    let n = r.len().min(w.len());
    #[cfg(all(feature = "std", target_arch = "x86_64"))]
    if r.len() == w.len() && n < ROWS_SHORT_BELOW && n >= 1 && have_avx2_fma() {
        return unsafe { avx2::centroid_short(r, w) };
    }
    #[cfg(all(feature = "std", target_arch = "x86_64"))]
    if r.len() == w.len() && n >= 1 && avx512_cached() {
        return unsafe { avx::centroid(r, w) };
    }
    centroid_cold(r, w)
}

#[cold]
#[inline(never)]
fn covariance_cold(a: &[Row], b: &[Row], w: &[f64]) -> [[f64; 3]; 3] {
    let n = a.len().min(b.len()).min(w.len());
    #[cfg(all(feature = "std", target_arch = "x86_64"))]
    if a.len() == n && b.len() == n && w.len() == n && n >= 1 && have_avx512() {
        return unsafe { avx::covariance(a, b, w) };
    }
    let mut acc = [[Sum2::new(); 3]; 3];
    for i in 0..n {
        for j in 0..3 {
            let (wa, wa_e) = two_prod_fma(w[i], a[i][j]);
            for k in 0..3 {
                acc[j][k].add_prod(wa, b[i][k]);
                acc[j][k].add(wa_e * b[i][k]);
            }
        }
    }
    let mut out = [[0.0; 3]; 3];
    for j in 0..3 {
        for k in 0..3 {
            out[j][k] = acc[j][k].value();
        }
    }
    out
}

/// Weighted covariance `H[j][k] = sum_i w_i a_i[j] b_i[k]`.
#[inline]
pub fn frame_covariance(a: &[Row], b: &[Row], w: &[f64]) -> [[f64; 3]; 3] {
    let n = a.len().min(b.len()).min(w.len());
    #[cfg(all(feature = "std", target_arch = "x86_64"))]
    if a.len() == n && b.len() == n && w.len() == n && n < ROWS_SHORT_BELOW && have_avx2_fma() {
        return unsafe { avx2::covariance_short(a, b, w) };
    }
    #[cfg(all(feature = "std", target_arch = "x86_64"))]
    if a.len() == n && b.len() == n && w.len() == n && n >= 1 && avx512_cached() {
        return unsafe { avx::covariance(a, b, w) };
    }
    covariance_cold(a, b, w)
}

#[cold]
#[inline(never)]
fn sqdist_cold(a: &[Row], b: &[Row]) -> f64 {
    let n = a.len().min(b.len());
    #[cfg(all(feature = "std", target_arch = "x86_64"))]
    if a.len() == b.len() && n >= 1 && have_avx512() {
        return unsafe { avx::sqdist(a, b) };
    }
    let mut acc = Sum2::new();
    for i in 0..n {
        for d in 0..3 {
            let (dh, de) = two_sum(a[i][d], -b[i][d]);
            acc.add_prod(dh, dh);
            acc.add(2.0 * dh * de);
        }
    }
    acc.value()
}

/// Sum of squared differences `sum_i |a_i - b_i|^2`, compensated.
#[inline]
pub fn frame_sqdist(a: &[Row], b: &[Row]) -> f64 {
    let n = a.len().min(b.len());
    #[cfg(all(feature = "std", target_arch = "x86_64"))]
    if a.len() == b.len() && n >= 1 && avx512_cached() {
        return unsafe { avx::sqdist(a, b) };
    }
    sqdist_cold(a, b)
}

#[cold]
#[inline(never)]
fn kinetic_cold(m: &[f64], v: &[Row]) -> f64 {
    let n = m.len().min(v.len());
    #[cfg(all(feature = "std", target_arch = "x86_64"))]
    if m.len() == v.len() && n >= 1 && have_avx512() {
        return unsafe { avx::kinetic(m, v) };
    }
    let mut acc = Sum2::new();
    for i in 0..n {
        let hm = 0.5 * m[i];
        for d in 0..3 {
            let u = v[i][d];
            let (p, pe) = two_prod_fma(u, u);
            acc.add_prod(hm, p);
            acc.add(hm * pe);
        }
    }
    acc.value()
}

/// Kinetic energy `sum_i 0.5 m_i |v_i|^2`.
///
/// Both the velocity squares `v_i[d]^2` and the products with `0.5 * m_i` are
/// split with error-free FMA residuals and accumulated with Sum2.
#[inline]
pub fn frame_kinetic(m: &[f64], v: &[Row]) -> f64 {
    let n = m.len().min(v.len());
    #[cfg(all(feature = "std", target_arch = "x86_64"))]
    if m.len() == v.len() && n >= 1 && avx512_cached() {
        return unsafe { avx::kinetic(m, v) };
    }
    kinetic_cold(m, v)
}

pub fn horn_matrix(h: &[[f64; 3]; 3]) -> [[f64; 4]; 4] {
    let sxx = h[0][0];
    let sxy = h[0][1];
    let sxz = h[0][2];
    let syx = h[1][0];
    let syy = h[1][1];
    let syz = h[1][2];
    let szx = h[2][0];
    let szy = h[2][1];
    let szz = h[2][2];
    [
        [sxx + syy + szz, syz - szy, szx - sxz, sxy - syx],
        [syz - szy, sxx - syy - szz, sxy + syx, szx + sxz],
        [szx - sxz, sxy + syx, -sxx + syy - szz, syz + szy],
        [sxy - syx, szx + sxz, syz + szy, -sxx - syy + szz],
    ]
}

/// Largest eigenpair of Horn's matrix.
///
/// Uses the closed-form characteristic polynomial of Horn's traceless
/// key matrix (Theobald, Acta Cryst. A 2005) and Newton iteration for its
/// largest root, then recovers the eigenvector from the symmetric 4x4
/// adjugate of `K - λI`.
pub fn horn_eigen(h: &[[f64; 3]; 3]) -> (f64, [f64; 4]) {
    let k = horn_matrix(h);
    let h_frob2 = h[0][0] * h[0][0]
        + h[0][1] * h[0][1]
        + h[0][2] * h[0][2]
        + h[1][0] * h[1][0]
        + h[1][1] * h[1][1]
        + h[1][2] * h[1][2]
        + h[2][0] * h[2][0]
        + h[2][1] * h[2][1]
        + h[2][2] * h[2][2];
    let det_h = h[0][0] * (h[1][1] * h[2][2] - h[1][2] * h[2][1])
        - h[0][1] * (h[1][0] * h[2][2] - h[1][2] * h[2][0])
        + h[0][2] * (h[1][0] * h[2][1] - h[1][1] * h[2][0]);
    let ks0 = k[0][0] * k[1][1] - k[0][1] * k[1][0];
    let ks1 = k[0][0] * k[1][2] - k[0][2] * k[1][0];
    let ks2 = k[0][0] * k[1][3] - k[0][3] * k[1][0];
    let ks3 = k[0][1] * k[1][2] - k[0][2] * k[1][1];
    let ks4 = k[0][1] * k[1][3] - k[0][3] * k[1][1];
    let ks5 = k[0][2] * k[1][3] - k[0][3] * k[1][2];
    let kc5 = k[2][2] * k[3][3] - k[2][3] * k[3][2];
    let kc4 = k[2][1] * k[3][3] - k[2][3] * k[3][1];
    let kc3 = k[2][1] * k[3][2] - k[2][2] * k[3][1];
    let kc2 = k[2][0] * k[3][3] - k[2][3] * k[3][0];
    let kc1 = k[2][0] * k[3][2] - k[2][2] * k[3][0];
    let kc0 = k[2][0] * k[3][1] - k[2][1] * k[3][0];
    let c1 = -2.0 * h_frob2;
    let c2 = -8.0 * det_h;
    let c3 = ks0 * kc5 - ks1 * kc4 + ks2 * kc3 + ks3 * kc2 - ks4 * kc1 + ks5 * kc0;

    let mut bound = 0.0f64;
    for i in 0..4 {
        let row = k[i][0].abs() + k[i][1].abs() + k[i][2].abs() + k[i][3].abs();
        bound = bound.max(row);
    }
    let mut lam = bound;
    let tol = 4e-16 * bound.max(1e-300);
    for _ in 0..40 {
        let x2 = lam * lam;
        let p = (x2 + c1) * x2 + c2 * lam + c3;
        let d = (4.0 * x2 + 2.0 * c1) * lam + c2;
        if d == 0.0 {
            break;
        }
        let step = p / d;
        lam -= step;
        if step.abs() <= tol {
            break;
        }
    }
    // Null vector of symmetric M = K - λI: column of adj(M) with largest norm.
    let mut m = k;
    m[0][0] -= lam;
    m[1][1] -= lam;
    m[2][2] -= lam;
    m[3][3] -= lam;
    let s0 = m[0][0] * m[1][1] - m[0][1] * m[1][0];
    let s1 = m[0][0] * m[1][2] - m[0][2] * m[1][0];
    let s2 = m[0][0] * m[1][3] - m[0][3] * m[1][0];
    let s3 = m[0][1] * m[1][2] - m[0][2] * m[1][1];
    let s4 = m[0][1] * m[1][3] - m[0][3] * m[1][1];
    let c5 = m[2][2] * m[3][3] - m[2][3] * m[3][2];
    let c4 = m[2][1] * m[3][3] - m[2][3] * m[3][1];
    let c3m = m[2][1] * m[3][2] - m[2][2] * m[3][1];
    let c2m = m[2][0] * m[3][3] - m[2][3] * m[3][0];
    let c1m = m[2][0] * m[3][2] - m[2][2] * m[3][0];
    let c0m = m[2][0] * m[3][1] - m[2][1] * m[3][0];
    let a00 = m[1][1] * c5 - m[1][2] * c4 + m[1][3] * c3m;
    let a01 = -m[1][0] * c5 + m[1][2] * c2m - m[1][3] * c1m;
    let a02 = m[1][0] * c4 - m[1][1] * c2m + m[1][3] * c0m;
    let a03 = -m[1][0] * c3m + m[1][1] * c1m - m[1][2] * c0m;
    let a11 = m[0][0] * c5 - m[0][2] * c2m + m[0][3] * c1m;
    let a12 = -m[0][0] * c4 + m[0][1] * c2m - m[0][3] * c0m;
    let a13 = m[0][0] * c3m - m[0][1] * c1m + m[0][2] * c0m;
    let a22 = m[3][3] * s0 - m[3][1] * s2 + m[3][0] * s4;
    let a23 = -m[3][2] * s0 + m[3][1] * s1 - m[3][0] * s3;
    let a33 = m[2][2] * s0 - m[2][1] * s1 + m[2][0] * s3;
    let cols = [
        [a00, a01, a02, a03],
        [a01, a11, a12, a13],
        [a02, a12, a22, a23],
        [a03, a13, a23, a33],
    ];
    let mut best = [1.0f64, 0.0, 0.0, 0.0];
    let mut best_n = -1.0;
    for cand in cols {
        let nrm = cand[0] * cand[0] + cand[1] * cand[1] + cand[2] * cand[2] + cand[3] * cand[3];
        if nrm > best_n {
            best_n = nrm;
            best = cand;
        }
    }
    if best_n <= 0.0 {
        return (lam, [1.0, 0.0, 0.0, 0.0]);
    }
    // One more inverse-iteration step, adj(M) times the chosen column, removes most of the
    // other eigenvectors that the rounding of λ leaves in it.
    let c = best;
    for (i, col) in cols.iter().enumerate() {
        best[i] = col[0] * c[0] + col[1] * c[1] + col[2] * c[2] + col[3] * c[3];
    }
    best_n = best[0] * best[0] + best[1] * best[1] + best[2] * best[2] + best[3] * best[3];
    if !(best_n > 0.0 && best_n.is_finite()) {
        best = c;
        best_n = c[0] * c[0] + c[1] * c[1] + c[2] * c[2] + c[3] * c[3];
    }
    let inv = 1.0 / best_n.sqrt();
    for x in best.iter_mut() {
        *x *= inv;
    }
    if best[0] < 0.0 {
        for x in best.iter_mut() {
            *x = -*x;
        }
    }
    (lam, best)
}

/// Rotation matrix of a unit quaternion, row form `p @ R`.
pub fn quaternion_rotation(q: [f64; 4]) -> [[f64; 3]; 3] {
    let (w, x, y, z) = (q[0], q[1], q[2], q[3]);
    [
        [
            w * w + x * x - y * y - z * z,
            2.0 * (x * y - w * z),
            2.0 * (x * z + w * y),
        ],
        [
            2.0 * (x * y + w * z),
            w * w - x * x + y * y - z * z,
            2.0 * (y * z - w * x),
        ],
        [
            2.0 * (x * z - w * y),
            2.0 * (y * z + w * x),
            w * w - x * x - y * y + z * z,
        ],
    ]
}

/// Result of one Kabsch alignment.
#[derive(Clone, Debug, PartialEq)]
pub struct FrameAlign {
    pub rotation: [[f64; 3]; 3],
    pub lambda: f64,
}

pub fn frame_kabsch_rotation(h: &[[f64; 3]; 3]) -> FrameAlign {
    let (lambda, q) = horn_eigen(h);
    FrameAlign {
        rotation: quaternion_rotation(q),
        lambda,
    }
}

/// Singular values of a 3x3 matrix, descending, with cofactor-accurate small singular values.
pub fn frame_singular_values(h: &[[f64; 3]; 3]) -> [f64; 3] {
    let mut scale = 0.0f64;
    for row in h {
        for &v in row {
            scale = scale.max(v.abs());
        }
    }
    if scale == 0.0 || !scale.is_finite() {
        return [scale, scale, scale];
    }
    let inv = 1.0 / scale;
    let mut a = [[0.0; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            a[i][j] = h[i][j] * inv;
        }
    }
    let mut g = [[0.0; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            g[i][j] = a[0][i] * a[0][j] + a[1][i] * a[1][j] + a[2][i] * a[2][j];
        }
    }
    // Largest eigenvalue of G = A^T A via the symmetric 3x3 cubic.
    let p1 = g[0][1] * g[0][1] + g[0][2] * g[0][2] + g[1][2] * g[1][2];
    let q = (g[0][0] + g[1][1] + g[2][2]) / 3.0;
    let p2 = (g[0][0] - q) * (g[0][0] - q)
        + (g[1][1] - q) * (g[1][1] - q)
        + (g[2][2] - q) * (g[2][2] - q)
        + 2.0 * p1;
    let p = (p2 / 6.0).max(0.0).sqrt();
    let e1 = if p > 0.0 {
        let mut b = [[0.0; 3]; 3];
        for i in 0..3 {
            for j in 0..3 {
                b[i][j] = (g[i][j] - if i == j { q } else { 0.0 }) / p;
            }
        }
        let r = 0.5
            * (b[0][0] * (b[1][1] * b[2][2] - b[1][2] * b[2][1])
                - b[0][1] * (b[1][0] * b[2][2] - b[1][2] * b[2][0])
                + b[0][2] * (b[1][0] * b[2][1] - b[1][1] * b[2][0]));
        let phi = if r <= -1.0 {
            core::f64::consts::PI / 3.0
        } else if r >= 1.0 {
            0.0
        } else {
            r.acos() / 3.0
        };
        q + 2.0 * p * phi.cos()
    } else {
        g[0][0].max(g[1][1]).max(g[2][2])
    };
    let s0 = e1.max(0.0).sqrt();
    if s0 == 0.0 {
        return [0.0, 0.0, 0.0];
    }
    // Recover s1 and s2 from the 2x2 cofactors and determinant of A so rank-1 inputs
    // have O(eps * s0) instead of O(sqrt(eps) * s0) noise.
    let c00 = a[1][1] * a[2][2] - a[1][2] * a[2][1];
    let c01 = a[1][2] * a[2][0] - a[1][0] * a[2][2];
    let c02 = a[1][0] * a[2][1] - a[1][1] * a[2][0];
    let c10 = a[0][2] * a[2][1] - a[0][1] * a[2][2];
    let c11 = a[0][0] * a[2][2] - a[0][2] * a[2][0];
    let c12 = a[0][1] * a[2][0] - a[0][0] * a[2][1];
    let c20 = a[0][1] * a[1][2] - a[0][2] * a[1][1];
    let c21 = a[0][2] * a[1][0] - a[0][0] * a[1][2];
    let c22 = a[0][0] * a[1][1] - a[0][1] * a[1][0];
    let det_a = (a[0][0] * c00 + a[0][1] * c01 + a[0][2] * c02).abs();
    let m2_sq = c00 * c00
        + c01 * c01
        + c02 * c02
        + c10 * c10
        + c11 * c11
        + c12 * c12
        + c20 * c20
        + c21 * c21
        + c22 * c22;
    let prod_sq = (det_a / s0) * (det_a / s0);
    let s12_sum = ((m2_sq - prod_sq) / (s0 * s0)).max(0.0);
    let disc = (s12_sum * s12_sum - 4.0 * prod_sq).max(0.0).sqrt();
    let s1 = (0.5 * (s12_sum + disc)).max(0.0).sqrt().min(s0);
    let s2 = if s1 > 0.0 {
        (det_a / (s0 * s1)).min(s1)
    } else {
        0.0
    };
    [s0 * scale, s1 * scale, s2 * scale]
}

/// Weighted covariance of rows centered on `ca` and `cb`.
#[inline]
pub fn frame_centered_covariance(
    a: &[Row],
    b: &[Row],
    w: &[f64],
    ca: Row,
    cb: Row,
) -> [[f64; 3]; 3] {
    let n = a.len().min(b.len()).min(w.len());
    #[cfg(all(feature = "std", target_arch = "x86_64"))]
    if a.len() == n && b.len() == n && w.len() == n && n >= 8 && have_avx512() {
        return unsafe { avx::centered_cov(a, b, w, ca, cb, n) };
    }
    centered_cov_scalar(a, b, w, ca, cb, n)
}

/// Apply a row-form rotation to centered rows and shift by `cr`.
pub fn frame_rotate(m: &[Row], rot: &[[f64; 3]; 3], cm: Row, cr: Row, out: &mut [Row]) {
    let n = m.len().min(out.len());
    #[cfg(all(feature = "std", target_arch = "x86_64"))]
    if n >= 8 && have_avx512() {
        unsafe { avx::rotate(m, rot, cm, cr, out, n) };
        return;
    }
    for i in 0..n {
        let p = [m[i][0] - cm[0], m[i][1] - cm[1], m[i][2] - cm[2]];
        for k in 0..3 {
            out[i][k] = (p[0] * rot[0][k] + p[1] * rot[1][k]) + p[2] * rot[2][k] + cr[k];
        }
    }
}

/// Kabsch alignment of `mobile` onto `reference`.
///
/// Returns the rotation matrix in row form and the RMSD.
pub fn frame_kabsch(
    reference: &[Row],
    mobile: &[Row],
    w: &[f64],
) -> ([[f64; 3]; 3], f64, Row, Row) {
    let n = reference.len().min(mobile.len()).min(w.len());
    let cr = frame_centroid(&reference[..n], &w[..n]);
    let cm = frame_centroid(&mobile[..n], &w[..n]);
    let h;
    #[cfg(all(feature = "std", target_arch = "x86_64"))]
    if n >= 8 && have_avx512() {
        h = unsafe { avx::centered_cov(reference, mobile, w, cr, cm, n) };
    } else {
        h = centered_cov_scalar(reference, mobile, w, cr, cm, n);
    }
    #[cfg(not(all(feature = "std", target_arch = "x86_64")))]
    {
        h = centered_cov_scalar(reference, mobile, w, cr, cm, n);
    }
    let al = frame_kabsch_rotation(&h);
    let rot = al.rotation;
    // Theobald: the RMSD follows from the largest eigenvalue of Horn's matrix.
    let mut e0 = 0.0;
    for i in 0..n {
        let pa = [
            reference[i][0] - cr[0],
            reference[i][1] - cr[1],
            reference[i][2] - cr[2],
        ];
        let pb = [
            mobile[i][0] - cm[0],
            mobile[i][1] - cm[1],
            mobile[i][2] - cm[2],
        ];
        e0 += w[i]
            * (pa[0] * pa[0]
                + pa[1] * pa[1]
                + pa[2] * pa[2]
                + pb[0] * pb[0]
                + pb[1] * pb[1]
                + pb[2] * pb[2]);
    }
    let rmsd = (e0 - 2.0 * al.lambda).max(0.0).sqrt();
    (rot, rmsd, cr, cm)
}

fn centered_cov_scalar(
    a: &[Row],
    b: &[Row],
    w: &[f64],
    ca: Row,
    cb: Row,
    n: usize,
) -> [[f64; 3]; 3] {
    let mut acc = [[Sum2::new(); 3]; 3];
    for i in 0..n {
        for j in 0..3 {
            let (wa, we) = two_prod_fma(w[i], a[i][j] - ca[j]);
            for k in 0..3 {
                let bb = b[i][k] - cb[k];
                acc[j][k].add_prod(wa, bb);
                acc[j][k].add(we * bb);
            }
        }
    }
    let mut out = [[0.0; 3]; 3];
    for j in 0..3 {
        for k in 0..3 {
            out[j][k] = acc[j][k].value();
        }
    }
    out
}

/// Exactly rounded sum.
pub fn frame_exact_sum(x: &[f64]) -> f64 {
    #[cfg(all(feature = "std", target_arch = "x86_64"))]
    if x.len() >= 32 && have_avx512dq() {
        if let Some(v) = unsafe { avx::exact_sum_dq(x) } {
            return v;
        }
    }
    crate::repro::repro_sum(x)
}

/// Exactly rounded mean.
pub fn frame_exact_mean(x: &[f64]) -> f64 {
    frame_exact_sum(x) / (x.len() as i64) as f64
}

/// Exactly rounded weighted centroid.
pub fn frame_exact_centroid(r: &[Row], w: &[f64]) -> Row {
    let n = r.len().min(w.len());
    let mut out = [0.0; 3];
    #[cfg(all(feature = "std", target_arch = "x86_64"))]
    if n >= 1 && have_avx512() {
        if let Some(c) = unsafe { avx::exact_centroid(r, w, n) } {
            return c;
        }
    }
    for d in 0..3 {
        let mut acc = ReproAcc::new();
        let mut i = 0;
        while i < n {
            let end = (i + 64).min(n);
            let mut xs = [0.0; 64];
            for k in i..end {
                xs[k - i] = r[k][d];
            }
            acc.add_dot_slice(&w[i..end], &xs[..end - i]);
            i = end;
        }
        out[d] = acc.finalize();
    }
    out
}

mod certlane {
    const U: f64 = f64::EPSILON * 0.5;
    const TWO_U: f64 = 2.0 * U;
    const BUMP: f64 = 16.0 * U;

    #[inline(always)]
    fn next_up(x: f64) -> f64 {
        if x.is_nan() || x == f64::INFINITY {
            return x;
        }
        if x == 0.0 {
            return f64::from_bits(1);
        }
        let bits = x.to_bits();
        if x > 0.0 {
            f64::from_bits(bits + 1)
        } else {
            f64::from_bits(bits - 1)
        }
    }

    #[inline(always)]
    fn next_down(x: f64) -> f64 {
        -next_up(-x)
    }

    #[inline(always)]
    fn bad(x: f64) -> u64 {
        let b = x.to_bits();
        let exp = b & 0x7ff0_0000_0000_0000;
        let frac = b & 0x000f_ffff_ffff_ffff;
        u64::from((exp == 0 && frac != 0) || exp == 0x7ff0_0000_0000_0000)
    }

    pub(super) struct Run {
        sum: f64,
        comp: f64,
        sigma: f64,
        flags: u64,
    }

    impl Run {
        pub(super) fn new() -> Self {
            Run {
                sum: 0.0,
                comp: 0.0,
                sigma: 0.0,
                flags: 0,
            }
        }
        #[inline(always)]
        pub(super) fn push(&mut self, x: f64) {
            let (a, b) = if self.sum.abs() >= x.abs() {
                (self.sum, x)
            } else {
                (x, self.sum)
            };
            let t = a + b;
            let delta = (a - t) + b;
            let c_new = self.comp + delta;
            let scale = self.comp.abs() + delta.abs();
            let incr = TWO_U * scale;
            self.sigma += incr;
            self.sigma += self.sigma * BUMP;
            self.flags |= bad(x)
                | bad(t)
                | bad(delta)
                | bad(c_new)
                | u64::from(scale != 0.0 && incr == 0.0)
                | u64::from(!self.sigma.is_finite());
            self.comp = c_new;
            self.sum = t;
        }
        #[inline(always)]
        pub(super) fn inject(&mut self, g: f64) {
            if g == 0.0 {
                return;
            }
            if !(g > 0.0) || g.is_subnormal() {
                self.flags |= 1;
                return;
            }
            self.sigma += g;
            self.sigma += self.sigma * BUMP;
            if !self.sigma.is_finite() || self.sigma < g {
                self.flags |= 1;
            }
        }
        #[inline(always)]
        pub(super) fn finish(self) -> Option<f64> {
            if self.flags != 0 || !self.sigma.is_finite() {
                return None;
            }
            let (a, b) = if self.sum.abs() >= self.comp.abs() {
                (self.sum, self.comp)
            } else {
                (self.comp, self.sum)
            };
            if (a != 0.0 && !a.is_normal()) || (b != 0.0 && !b.is_normal()) {
                return None;
            }
            let result = a + b;
            if !(result == 0.0 || result.is_normal()) {
                return None;
            }
            let delta = (a - result) + b;
            if !(delta == 0.0 || delta.is_normal()) {
                return None;
            }
            if result == 0.0 {
                return if self.sigma == 0.0 && delta == 0.0 {
                    Some(0.0)
                } else {
                    None
                };
            }
            let up = next_up(result);
            let down = next_down(result);
            if !up.is_finite() || !down.is_finite() {
                return None;
            }
            let gap = ((up - result) * 0.5).min((result - down) * 0.5);
            let raw = delta.abs() + self.sigma;
            let err = if raw == 0.0 { 0.0 } else { next_up(raw) };
            if err < gap { Some(result) } else { None }
        }
        #[inline(always)]
        pub(super) fn prod(&mut self, a: f64, b: f64) {
            self.flags |= bad(a) | bad(b);
            let hi = a * b;
            let lo = a.mul_add(b, -hi);
            self.flags |= bad(hi) | bad(lo);
            self.push(hi);
            if lo != 0.0 {
                self.push(lo);
            }
        }
        #[inline(always)]
        pub(super) fn prod3(&mut self, a: f64, b: f64, c: f64) {
            let hi = a * b;
            let lo = a.mul_add(b, -hi);
            let h1 = hi * c;
            let l1 = hi.mul_add(c, -h1);
            self.flags |= bad(a) | bad(b) | bad(c) | bad(hi) | bad(lo);
            self.push(h1);
            if l1 != 0.0 {
                self.push(l1);
            }
            if lo != 0.0 {
                let h2 = lo * c;
                let l2 = lo.mul_add(c, -h2);
                self.flags |= bad(h2) | bad(l2);
                self.push(h2);
                if l2 != 0.0 {
                    self.push(l2);
                }
            }
        }
    }
}

/// Exactly rounded sum of the products of three factors.
fn exact_dot3_tile(buf: &mut [f64], a: f64, b: f64, c: f64, k: &mut usize) {
    let (hi, lo) = two_prod_fma(a, b);
    let (h1, l1) = two_prod_fma(hi, c);
    buf[*k] = h1;
    buf[*k + 1] = l1;
    *k += 2;
    let (h2, l2) = two_prod_fma(lo, c);
    buf[*k] = h2;
    buf[*k + 1] = l2;
    *k += 2;
}

#[cfg(all(feature = "std", target_arch = "x86_64"))]
mod certavx {
    use core::arch::x86_64::*;

    const U: f64 = f64::EPSILON * 0.5;
    /// `vfpclasspd` mask: QNaN (0x01) | +Inf (0x08) | -Inf (0x10) | Denormal (0x20) | SNaN (0x80).
    pub(super) const BAD_CLASS_IMM: i32 = 0xB9;

    #[target_feature(enable = "avx512f")]
    #[inline]
    pub(super) unsafe fn badv(x: __m512d) -> u8 {
        let b = _mm512_castpd_si512(x);
        let abs = _mm512_and_si512(b, _mm512_set1_epi64(0x7fff_ffff_ffff_ffff));
        let exp = _mm512_and_si512(b, _mm512_set1_epi64(0x7ff0_0000_0000_0000));
        let zero = _mm512_setzero_si512();
        let is_sub = _mm512_cmpeq_epi64_mask(exp, zero);
        let nz = _mm512_cmpneq_epi64_mask(abs, zero);
        let is_inf = _mm512_cmpeq_epi64_mask(exp, _mm512_set1_epi64(0x7ff0_0000_0000_0000));
        (is_sub & nz) | is_inf
    }

    #[target_feature(enable = "avx512f,avx512dq")]
    #[inline]
    pub(super) unsafe fn badv_dq(x: __m512d) -> u8 {
        _mm512_fpclass_pd_mask::<BAD_CLASS_IMM>(x)
    }

    #[target_feature(enable = "avx512f")]
    #[inline]
    pub(super) unsafe fn flag(x: __m512d, flags: &mut u8) {
        *flags |= unsafe { badv(x) };
    }

    #[target_feature(enable = "avx512f")]
    #[inline]
    pub(super) unsafe fn foldrun(
        sum: __m512d,
        comp: __m512d,
        sigma: __m512d,
    ) -> super::certlane::Run {
        unsafe {
            let mut sa = [0.0; 8];
            let mut ca = [0.0; 8];
            let mut ga = [0.0; 8];
            _mm512_storeu_pd(sa.as_mut_ptr(), sum);
            _mm512_storeu_pd(ca.as_mut_ptr(), comp);
            _mm512_storeu_pd(ga.as_mut_ptr(), sigma);
            let mut run = super::certlane::Run::new();
            for k in 0..8 {
                run.inject(ga[k]);
                run.push(sa[k]);
                run.push(ca[k]);
            }
            run
        }
    }

    #[target_feature(enable = "avx512f")]
    #[inline]
    pub(super) unsafe fn push(
        sum: &mut __m512d,
        comp: &mut __m512d,
        sigma: &mut __m512d,
        flags: &mut u8,
        x: __m512d,
    ) {
        unsafe {
            let zero = _mm512_setzero_pd();
            let sa = _mm512_abs_pd(*sum);
            let xa = _mm512_abs_pd(x);
            let ge = _mm512_cmp_pd_mask::<_CMP_GE_OQ>(sa, xa);
            let a = _mm512_mask_blend_pd(ge, x, *sum);
            let b = _mm512_mask_blend_pd(ge, *sum, x);
            let t = _mm512_add_pd(a, b);
            let delta = _mm512_add_pd(_mm512_sub_pd(a, t), b);
            let c_new = _mm512_add_pd(*comp, delta);
            let scale = _mm512_add_pd(_mm512_abs_pd(*comp), _mm512_abs_pd(delta));
            let incr = _mm512_mul_pd(_mm512_set1_pd(2.0 * U), scale);
            let s_next = _mm512_add_pd(*sigma, incr);
            let s_bumped = _mm512_fmadd_pd(s_next, _mm512_set1_pd(16.0 * U), s_next);
            let uflow = _mm512_cmp_pd_mask::<_CMP_NEQ_OQ>(scale, zero)
                & _mm512_cmp_pd_mask::<_CMP_EQ_OQ>(incr, zero);
            *flags |= badv(x) | badv(t) | badv(delta) | badv(c_new) | badv(s_bumped) | uflow;
            *sigma = s_bumped;
            *comp = c_new;
            *sum = t;
        }
    }

    #[target_feature(enable = "avx512f,avx512dq")]
    #[inline]
    pub(super) unsafe fn push_dq(
        sum: &mut __m512d,
        comp: &mut __m512d,
        sigma: &mut __m512d,
        flags: &mut u8,
        x: __m512d,
    ) {
        unsafe {
            let zero = _mm512_setzero_pd();
            let sa = _mm512_abs_pd(*sum);
            let xa = _mm512_abs_pd(x);
            let ge = _mm512_cmp_pd_mask::<_CMP_GE_OQ>(sa, xa);
            let a = _mm512_mask_blend_pd(ge, x, *sum);
            let b = _mm512_mask_blend_pd(ge, *sum, x);
            let t = _mm512_add_pd(a, b);
            let delta = _mm512_add_pd(_mm512_sub_pd(a, t), b);
            let c_new = _mm512_add_pd(*comp, delta);
            let scale = _mm512_add_pd(_mm512_abs_pd(*comp), _mm512_abs_pd(delta));
            let incr = _mm512_mul_pd(_mm512_set1_pd(2.0 * U), scale);
            let s_next = _mm512_add_pd(*sigma, incr);
            let s_bumped = _mm512_fmadd_pd(s_next, _mm512_set1_pd(16.0 * U), s_next);
            let uflow = _mm512_cmp_pd_mask::<_CMP_NEQ_OQ>(scale, zero)
                & _mm512_cmp_pd_mask::<_CMP_EQ_OQ>(incr, zero);
            *flags |= badv_dq(x)
                | badv_dq(t)
                | badv_dq(delta)
                | badv_dq(c_new)
                | badv_dq(s_bumped)
                | uflow;
            *sigma = s_bumped;
            *comp = c_new;
            *sum = t;
        }
    }
}

/// Exactly rounded weighted covariance.
pub fn frame_exact_covariance(a: &[Row], b: &[Row], w: &[f64]) -> [[f64; 3]; 3] {
    let n = a.len().min(b.len()).min(w.len());
    let mut out = [[0.0; 3]; 3];
    #[cfg(all(feature = "std", target_arch = "x86_64"))]
    if n >= 1 && have_avx512() {
        let got = if have_avx512dq() {
            unsafe { avx::exact_covariance_dq(a, b, w, n) }
        } else {
            unsafe { avx::exact_covariance(a, b, w, n) }
        };
        if let Some(h) = got {
            return h;
        }
    }
    for j in 0..3 {
        for k in 0..3 {
            let mut acc = ReproAcc::new();
            let mut i = 0;
            while i < n {
                let end = (i + 64).min(n);
                let mut buf = [0.0; 256];
                let mut m = 0;
                for t in i..end {
                    exact_dot3_tile(&mut buf, w[t], a[t][j], b[t][k], &mut m);
                }
                acc.add_slice(&buf[..m]);
                i = end;
            }
            out[j][k] = acc.finalize();
        }
    }
    out
}

/// Exactly rounded kinetic energy of the IEEE terms `0.5 m_i |v_i|^2`.
pub fn frame_exact_kinetic(m: &[f64], v: &[Row]) -> f64 {
    let n = m.len().min(v.len());
    #[cfg(all(feature = "std", target_arch = "x86_64"))]
    if n >= 1 && have_avx512() {
        let got = if have_avx512dq() {
            unsafe { avx::exact_kinetic_dq(m, v, n) }
        } else {
            unsafe { avx::exact_kinetic(m, v, n) }
        };
        if let Some(x) = got {
            return x;
        }
    }
    exact_kinetic_by_acc(m, v, n)
}

fn exact_kinetic_by_acc(m: &[f64], v: &[Row], n: usize) -> f64 {
    let mut acc = ReproAcc::new();
    let mut i = 0;
    while i < n {
        let end = (i + 64).min(n);
        let mut buf = [0.0; 768];
        let mut k = 0;
        for t in i..end {
            let hm = 0.5 * m[t];
            for d in 0..3 {
                exact_dot3_tile(&mut buf, hm, v[t][d], v[t][d], &mut k);
            }
        }
        acc.add_slice(&buf[..k]);
        i = end;
    }
    acc.finalize()
}

/// Exactly rounded sum of squared differences.
pub fn frame_exact_sqdist(a: &[Row], b: &[Row]) -> f64 {
    let n = a.len().min(b.len());
    #[cfg(all(feature = "std", target_arch = "x86_64"))]
    if n >= 1 && have_avx512() {
        let got = if have_avx512dq() {
            unsafe { avx::exact_sqdist_dq(a, b, n) }
        } else {
            unsafe { avx::exact_sqdist(a, b, n) }
        };
        if let Some(x) = got {
            return x;
        }
    }
    let mut acc = ReproAcc::new();
    let mut i = 0;
    while i < n {
        let end = (i + 64).min(n);
        let mut xs = [0.0; 192];
        let mut ys = [0.0; 192];
        let mut k = 0;
        for j in i..end {
            for d in 0..3 {
                let diff = a[j][d] - b[j][d];
                xs[k] = diff;
                ys[k] = diff;
                k += 1;
            }
        }
        acc.add_dot_slice(&xs[..k], &ys[..k]);
        i = end;
    }
    acc.finalize()
}

#[allow(dead_code)]
fn _keep_repro(x: f64) -> f64 {
    let mut a = ReproAcc::new();
    a.add(x);
    a.finalize()
}

#[cfg(all(feature = "std", target_arch = "x86_64"))]
mod avx2 {
    use super::Sum2;
    use core::arch::x86_64::*;

    /// One row of Dot2: `(s, c) += x * y` with `xe * y` added to `c`.
    #[target_feature(enable = "avx2,fma")]
    #[inline]
    unsafe fn dot2_row(s: &mut __m256d, c: &mut __m256d, x: __m256d, xe: __m256d, y: __m256d) {
        let h = _mm256_mul_pd(x, y);
        let e = _mm256_fmadd_pd(xe, y, _mm256_fmsub_pd(x, y, h));
        let t = _mm256_add_pd(*s, h);
        let z = _mm256_sub_pd(t, *s);
        let q = _mm256_add_pd(_mm256_sub_pd(*s, _mm256_sub_pd(t, z)), _mm256_sub_pd(h, z));
        *c = _mm256_add_pd(*c, _mm256_add_pd(q, e));
        *s = t;
    }

    #[target_feature(enable = "avx2,fma")]
    #[inline]
    fn two_sum(a: __m256d, b: __m256d) -> (__m256d, __m256d) {
        let t = _mm256_add_pd(a, b);
        let z = _mm256_sub_pd(t, a);
        (
            t,
            _mm256_add_pd(_mm256_sub_pd(a, _mm256_sub_pd(t, z)), _mm256_sub_pd(b, z)),
        )
    }

    /// One Dot2 step: `(s, c) += a * b`.
    #[target_feature(enable = "avx2,fma")]
    #[inline]
    fn dot2_step(s: &mut __m256d, c: &mut __m256d, a: __m256d, b: __m256d) {
        let h = _mm256_mul_pd(a, b);
        let e = _mm256_fmsub_pd(a, b, h);
        let (t, q) = two_sum(*s, h);
        *c = _mm256_add_pd(*c, _mm256_add_pd(q, e));
        *s = t;
    }

    /// Weighted centroid of a short frame: lane `d` of each row update is
    /// `w_i r_i[d]`, so the lanes are the three outputs and need no fold.
    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn centroid_short(r: &[[f64; 3]], w: &[f64]) -> [f64; 3] {
        unsafe {
            let n = r.len();
            let rp = r.as_ptr() as *const f64;
            let three = _mm256_setr_epi64x(-1, -1, -1, 0);
            let zero = _mm256_setzero_pd();
            let (mut s0, mut c0, mut s1, mut c1) = (zero, zero, zero, zero);
            let row = |i: usize| {
                // Rows before the last may read the next row into lane 3, which no output uses.
                let rr = if i + 1 < n {
                    _mm256_loadu_pd(rp.add(3 * i))
                } else {
                    _mm256_maskload_pd(rp.add(3 * i), three)
                };
                (rr, _mm256_set1_pd(*w.get_unchecked(i)))
            };
            let mut i = 0usize;
            while i + 2 <= n {
                let (r0, w0) = row(i);
                let (r1, w1) = row(i + 1);
                dot2_step(&mut s0, &mut c0, w0, r0);
                dot2_step(&mut s1, &mut c1, w1, r1);
                i += 2;
            }
            if i < n {
                let (r0, w0) = row(i);
                dot2_step(&mut s0, &mut c0, w0, r0);
            }
            let (t, e) = two_sum(s0, s1);
            let mut out = [0.0; 4];
            _mm256_storeu_pd(
                out.as_mut_ptr(),
                _mm256_add_pd(t, _mm256_add_pd(_mm256_add_pd(c0, c1), e)),
            );
            [out[0], out[1], out[2]]
        }
    }

    /// Weighted covariance of a short frame, one row at a time.
    ///
    /// Each row updates `H[0][0] .. H[1][0]`, `H[1][1] .. H[2][1]` and, in
    /// lane 2 of a third accumulator, `H[2][2]`, so no lane needs a
    /// horizontal fold.
    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn covariance_short(
        a: &[[f64; 3]],
        b: &[[f64; 3]],
        w: &[f64],
    ) -> [[f64; 3]; 3] {
        unsafe {
            let n = a.len();
            let ap = a.as_ptr() as *const f64;
            let bp = b.as_ptr() as *const f64;
            let three = _mm256_setr_epi64x(-1, -1, -1, 0);
            let zero = _mm256_setzero_pd();
            let (mut s0, mut c0) = (zero, zero);
            let (mut s1, mut c1) = (zero, zero);
            let (mut s2, mut c2) = (zero, zero);
            for i in 0..n {
                let ar = _mm256_maskload_pd(ap.add(3 * i), three);
                let br = _mm256_maskload_pd(bp.add(3 * i), three);
                let wv = _mm256_set1_pd(*w.get_unchecked(i));
                let wa = _mm256_mul_pd(wv, ar);
                let we = _mm256_fmsub_pd(wv, ar, wa);
                dot2_row(
                    &mut s0,
                    &mut c0,
                    _mm256_permute4x64_pd::<0b01_00_00_00>(wa),
                    _mm256_permute4x64_pd::<0b01_00_00_00>(we),
                    _mm256_permute4x64_pd::<0b00_10_01_00>(br),
                );
                dot2_row(
                    &mut s1,
                    &mut c1,
                    _mm256_permute4x64_pd::<0b10_10_01_01>(wa),
                    _mm256_permute4x64_pd::<0b10_10_01_01>(we),
                    _mm256_permute4x64_pd::<0b01_00_10_01>(br),
                );
                dot2_row(&mut s2, &mut c2, wa, we, br);
            }
            let mut hs = [0.0; 12];
            let mut hc = [0.0; 12];
            _mm256_storeu_pd(hs.as_mut_ptr(), s0);
            _mm256_storeu_pd(hs.as_mut_ptr().add(4), s1);
            _mm256_storeu_pd(hs.as_mut_ptr().add(8), s2);
            _mm256_storeu_pd(hc.as_mut_ptr(), c0);
            _mm256_storeu_pd(hc.as_mut_ptr().add(4), c1);
            _mm256_storeu_pd(hc.as_mut_ptr().add(8), c2);
            let v = |t: usize| Sum2::from_parts(hs[t], hc[t]).value();
            [[v(0), v(1), v(2)], [v(3), v(4), v(5)], [v(6), v(7), v(10)]]
        }
    }
}

#[cfg(all(feature = "std", target_arch = "x86_64"))]

mod avx {
    use super::*;
    use core::arch::x86_64::*;

    #[target_feature(enable = "avx512f")]
    #[inline]
    unsafe fn load8(p: *const f64) -> (__m512d, __m512d, __m512d) {
        unsafe {
            let v0 = _mm512_loadu_pd(p);
            let v1 = _mm512_loadu_pd(p.add(8));
            let v2 = _mm512_loadu_pd(p.add(16));
            deint(v0, v1, v2)
        }
    }

    #[target_feature(enable = "avx512f")]
    #[inline]
    unsafe fn deint4_256(v0: __m256d, v1: __m256d, v2: __m256d) -> (__m256d, __m256d, __m256d) {
        let t0 = _mm256_permute4x64_pd::<0b10_01_11_00>(v0);
        let t2 = _mm256_permute4x64_pd::<0b10_01_11_00>(v2);
        let u0 = _mm256_unpacklo_pd(v1, t2);
        let u1 = _mm256_unpackhi_pd(v1, t2);
        let x = _mm256_permute2f128_pd::<0x30>(t0, u0);
        let yz = _mm256_permute2f128_pd::<0x21>(t0, v1);
        let yzp = _mm256_permute4x64_pd::<0b11_01_10_00>(yz);
        let y = _mm256_permute2f128_pd::<0x30>(yzp, u1);
        let z = _mm256_permute2f128_pd::<0x21>(yzp, t2);
        (x, y, z)
    }

    #[target_feature(enable = "avx512f")]
    #[inline]
    unsafe fn load4_256(p: *const f64) -> (__m256d, __m256d, __m256d) {
        unsafe {
            let v0 = _mm256_loadu_pd(p);
            let v1 = _mm256_loadu_pd(p.add(4));
            let v2 = _mm256_loadu_pd(p.add(8));
            deint4_256(v0, v1, v2)
        }
    }

    #[target_feature(enable = "avx512f")]
    #[inline]
    unsafe fn merge512(s0: __m512d, c0: __m512d, s1: __m512d, c1: __m512d) -> (__m512d, __m512d) {
        let t = _mm512_add_pd(s0, s1);
        let bb = _mm512_sub_pd(t, s0);
        let e = _mm512_add_pd(
            _mm512_sub_pd(s0, _mm512_sub_pd(t, bb)),
            _mm512_sub_pd(s1, bb),
        );
        (t, _mm512_add_pd(_mm512_add_pd(c0, c1), e))
    }

    #[target_feature(enable = "avx512f")]
    #[inline]
    unsafe fn merge256(s0: __m256d, c0: __m256d, s1: __m256d, c1: __m256d) -> (__m256d, __m256d) {
        let t = _mm256_add_pd(s0, s1);
        let bb = _mm256_sub_pd(t, s0);
        let e = _mm256_add_pd(
            _mm256_sub_pd(s0, _mm256_sub_pd(t, bb)),
            _mm256_sub_pd(s1, bb),
        );
        (t, _mm256_add_pd(_mm256_add_pd(c0, c1), e))
    }

    #[target_feature(enable = "avx512f")]
    #[inline]
    unsafe fn merge128(s0: __m128d, c0: __m128d, s1: __m128d, c1: __m128d) -> (__m128d, __m128d) {
        let t = _mm_add_pd(s0, s1);
        let bb = _mm_sub_pd(t, s0);
        let e = _mm_add_pd(_mm_sub_pd(s0, _mm_sub_pd(t, bb)), _mm_sub_pd(s1, bb));
        (t, _mm_add_pd(_mm_add_pd(c0, c1), e))
    }

    #[target_feature(enable = "avx512f")]
    #[inline]
    unsafe fn fold128(t: __m128d, cc: __m128d) -> Sum2 {
        let t0 = _mm_cvtsd_f64(t);
        let t1 = _mm_cvtsd_f64(_mm_unpackhi_pd(t, t));
        let c0 = _mm_cvtsd_f64(cc);
        let c1 = _mm_cvtsd_f64(_mm_unpackhi_pd(cc, cc));
        let (u, eu) = two_sum(t0, t1);
        Sum2::from_parts(u, (c0 + c1) + eu)
    }

    #[target_feature(enable = "avx512f")]
    #[inline]
    unsafe fn fold256(s: __m256d, c: __m256d) -> Sum2 {
        unsafe {
            let (t, cc) = merge128(
                _mm256_castpd256_pd128(s),
                _mm256_castpd256_pd128(c),
                _mm256_extractf128_pd::<1>(s),
                _mm256_extractf128_pd::<1>(c),
            );
            fold128(t, cc)
        }
    }

    #[target_feature(enable = "avx512f")]
    #[inline]
    unsafe fn fold(s: __m512d, c: __m512d) -> Sum2 {
        let sl = _mm512_castpd512_pd256(s);
        let sh = _mm512_extractf64x4_pd::<1>(s);
        let cl = _mm512_castpd512_pd256(c);
        let ch = _mm512_extractf64x4_pd::<1>(c);
        let (s2, c2) = unsafe { merge256(sl, cl, sh, ch) };
        unsafe { fold256(s2, c2) }
    }

    #[target_feature(enable = "avx512f")]
    #[inline]
    unsafe fn transpose4_256(v: [__m256d; 4]) -> [__m256d; 4] {
        let t0 = _mm256_unpacklo_pd(v[0], v[1]);
        let t1 = _mm256_unpackhi_pd(v[0], v[1]);
        let t2 = _mm256_unpacklo_pd(v[2], v[3]);
        let t3 = _mm256_unpackhi_pd(v[2], v[3]);
        [
            _mm256_permute2f128_pd::<0x20>(t0, t2),
            _mm256_permute2f128_pd::<0x20>(t1, t3),
            _mm256_permute2f128_pd::<0x31>(t0, t2),
            _mm256_permute2f128_pd::<0x31>(t1, t3),
        ]
    }

    #[target_feature(enable = "avx512f")]
    #[inline]
    unsafe fn fold4_256(s: [__m256d; 4], c: [__m256d; 4]) -> [Sum2; 4] {
        unsafe {
            let st = transpose4_256(s);
            let ct = transpose4_256(c);
            let (s01, c01) = merge256(st[0], ct[0], st[1], ct[1]);
            let (s23, c23) = merge256(st[2], ct[2], st[3], ct[3]);
            let (sr, cr) = merge256(s01, c01, s23, c23);
            let mut sa = [0.0; 4];
            let mut ca = [0.0; 4];
            _mm256_storeu_pd(sa.as_mut_ptr(), sr);
            _mm256_storeu_pd(ca.as_mut_ptr(), cr);
            [
                Sum2::from_parts(sa[0], ca[0]),
                Sum2::from_parts(sa[1], ca[1]),
                Sum2::from_parts(sa[2], ca[2]),
                Sum2::from_parts(sa[3], ca[3]),
            ]
        }
    }

    #[target_feature(enable = "avx512f")]
    #[inline]
    unsafe fn fold4_512(s: [__m512d; 4], c: [__m512d; 4]) -> [Sum2; 4] {
        unsafe {
            let (s0, c0) = merge256(
                _mm512_castpd512_pd256(s[0]),
                _mm512_castpd512_pd256(c[0]),
                _mm512_extractf64x4_pd::<1>(s[0]),
                _mm512_extractf64x4_pd::<1>(c[0]),
            );
            let (s1, c1) = merge256(
                _mm512_castpd512_pd256(s[1]),
                _mm512_castpd512_pd256(c[1]),
                _mm512_extractf64x4_pd::<1>(s[1]),
                _mm512_extractf64x4_pd::<1>(c[1]),
            );
            let (s2, c2) = merge256(
                _mm512_castpd512_pd256(s[2]),
                _mm512_castpd512_pd256(c[2]),
                _mm512_extractf64x4_pd::<1>(s[2]),
                _mm512_extractf64x4_pd::<1>(c[2]),
            );
            let (s3, c3) = merge256(
                _mm512_castpd512_pd256(s[3]),
                _mm512_castpd512_pd256(c[3]),
                _mm512_extractf64x4_pd::<1>(s[3]),
                _mm512_extractf64x4_pd::<1>(c[3]),
            );
            fold4_256([s0, s1, s2, s3], [c0, c1, c2, c3])
        }
    }

    #[target_feature(enable = "avx512f")]
    #[inline]
    unsafe fn step_prod(s: &mut __m512d, c: &mut __m512d, a: __m512d, b: __m512d) {
        let h = _mm512_mul_pd(a, b);
        let e = _mm512_fmsub_pd(a, b, h);
        let t = _mm512_add_pd(*s, h);
        let z = _mm512_sub_pd(t, *s);
        let q = _mm512_add_pd(_mm512_sub_pd(*s, _mm512_sub_pd(t, z)), _mm512_sub_pd(h, z));
        *c = _mm512_add_pd(*c, _mm512_add_pd(q, e));
        *s = t;
    }

    #[target_feature(enable = "avx512f")]
    #[inline]
    unsafe fn step_add(s: &mut __m512d, c: &mut __m512d, a: __m512d) {
        let t = _mm512_add_pd(*s, a);
        let bb = _mm512_sub_pd(t, *s);
        let e = _mm512_add_pd(
            _mm512_sub_pd(*s, _mm512_sub_pd(t, bb)),
            _mm512_sub_pd(a, bb),
        );
        *c = _mm512_add_pd(*c, e);
        *s = t;
    }

    #[target_feature(enable = "avx512f,avx512dq,avx512vl")]
    pub(super) unsafe fn mean_impl_dqvl<const DIV: bool>(x: &[f64]) -> f64 {
        unsafe {
            let n = x.len();
            if n == 12 {
                let p = x.as_ptr();
                let a0 = _mm256_loadu_pd(p);
                let a1 = _mm256_loadu_pd(p.add(4));
                let a2 = _mm256_loadu_pd(p.add(8));
                // Sign-masked u64 max is bit-exact IEEE magnitude max and propagates Inf/NaN.
                let mask = _mm256_set1_epi64x(0x7fff_ffff_ffff_ffffu64 as i64);
                let m4 = _mm256_max_epu64(
                    _mm256_max_epu64(
                        _mm256_and_si256(_mm256_castpd_si256(a0), mask),
                        _mm256_and_si256(_mm256_castpd_si256(a1), mask),
                    ),
                    _mm256_and_si256(_mm256_castpd_si256(a2), mask),
                );
                let m2 = _mm_max_epu64(
                    _mm256_castsi256_si128(m4),
                    _mm256_extracti128_si256::<1>(m4),
                );
                let m1 = _mm_max_epu64(m2, _mm_unpackhi_epi64(m2, m2));
                // Keep exponent bits in XMM for scale/inv_scale (avoids GPR->SIMD crossings).
                let eb_v = _mm_and_si128(m1, _mm_set1_epi64x(0x7ff0_0000_0000_0000u64 as i64));
                let exp = ((_mm_cvtsi128_si64(m1) as u64) >> 52) as u32;
                if exp.wrapping_sub(0x100) <= 0x600 {
                    // Scale by 2^(58 - e_max) so |x_i * scale| < 2^59 and 12 * 2^59 < 2^63.
                    let s_v = _mm_sub_epi64(_mm_set1_epi64x(0x8380_0000_0000_0000u64 as i64), eb_v);
                    let sv = _mm256_castsi256_pd(_mm256_broadcastq_epi64(s_v));
                    let i0 = _mm256_cvtpd_epi64(_mm256_mul_pd(a0, sv));
                    let i1 = _mm256_cvtpd_epi64(_mm256_mul_pd(a1, sv));
                    let i2 = _mm256_cvtpd_epi64(_mm256_mul_pd(a2, sv));
                    let s4 = _mm256_add_epi64(_mm256_add_epi64(i0, i1), i2);
                    let s2 = _mm_add_epi64(
                        _mm256_castsi256_si128(s4),
                        _mm256_extracti128_si256::<1>(s4),
                    );
                    let s1 = _mm_add_epi64(s2, _mm_unpackhi_epi64(s2, s2));
                    let isum = _mm_cvtsi128_si64(s1);
                    if isum.unsigned_abs() >= (1u64 << 55) {
                        let inv_v = _mm_castsi128_pd(_mm_sub_epi64(
                            eb_v,
                            _mm_set1_epi64x((58u64 << 52) as i64),
                        ));
                        let sum = _mm_mul_sd(_mm_cvtepi64_pd(s1), inv_v);
                        let res = _mm_cvtsd_f64(sum);
                        return if DIV { res / 12.0 } else { res };
                    }
                }
                return mean_n12_sum2::<DIV>(a0, a1, a2);
            }
            if n == 24 {
                let p = x.as_ptr();
                let a0 = _mm256_loadu_pd(p);
                let a1 = _mm256_loadu_pd(p.add(4));
                let a2 = _mm256_loadu_pd(p.add(8));
                let a3 = _mm256_loadu_pd(p.add(12));
                let a4 = _mm256_loadu_pd(p.add(16));
                let a5 = _mm256_loadu_pd(p.add(20));
                let mask = _mm256_set1_epi64x(0x7fff_ffff_ffff_ffffu64 as i64);
                let m01 = _mm256_max_epu64(
                    _mm256_and_si256(_mm256_castpd_si256(a0), mask),
                    _mm256_and_si256(_mm256_castpd_si256(a1), mask),
                );
                let m23 = _mm256_max_epu64(
                    _mm256_and_si256(_mm256_castpd_si256(a2), mask),
                    _mm256_and_si256(_mm256_castpd_si256(a3), mask),
                );
                let m45 = _mm256_max_epu64(
                    _mm256_and_si256(_mm256_castpd_si256(a4), mask),
                    _mm256_and_si256(_mm256_castpd_si256(a5), mask),
                );
                let m4 = _mm256_max_epu64(_mm256_max_epu64(m01, m23), m45);
                let m2 = _mm_max_epu64(
                    _mm256_castsi256_si128(m4),
                    _mm256_extracti128_si256::<1>(m4),
                );
                let m1 = _mm_max_epu64(m2, _mm_unpackhi_epi64(m2, m2));
                let eb_v = _mm_and_si128(m1, _mm_set1_epi64x(0x7ff0_0000_0000_0000u64 as i64));
                let exp = ((_mm_cvtsi128_si64(m1) as u64) >> 52) as u32;
                if exp.wrapping_sub(0x100) <= 0x600 {
                    // Scale by 2^(57 - e_max) so |x_i * scale| < 2^58 and 24 * 2^58 < 2^63.
                    let s_v = _mm_sub_epi64(_mm_set1_epi64x(0x8370_0000_0000_0000u64 as i64), eb_v);
                    let sv = _mm256_castsi256_pd(_mm256_broadcastq_epi64(s_v));
                    let s01 = _mm256_add_epi64(
                        _mm256_cvtpd_epi64(_mm256_mul_pd(a0, sv)),
                        _mm256_cvtpd_epi64(_mm256_mul_pd(a1, sv)),
                    );
                    let s23 = _mm256_add_epi64(
                        _mm256_cvtpd_epi64(_mm256_mul_pd(a2, sv)),
                        _mm256_cvtpd_epi64(_mm256_mul_pd(a3, sv)),
                    );
                    let s45 = _mm256_add_epi64(
                        _mm256_cvtpd_epi64(_mm256_mul_pd(a4, sv)),
                        _mm256_cvtpd_epi64(_mm256_mul_pd(a5, sv)),
                    );
                    let s4 = _mm256_add_epi64(_mm256_add_epi64(s01, s23), s45);
                    let s2 = _mm_add_epi64(
                        _mm256_castsi256_si128(s4),
                        _mm256_extracti128_si256::<1>(s4),
                    );
                    let s1 = _mm_add_epi64(s2, _mm_unpackhi_epi64(s2, s2));
                    let isum = _mm_cvtsi128_si64(s1);
                    if isum.unsigned_abs() >= (1u64 << 56) {
                        let inv_v = _mm_castsi128_pd(_mm_sub_epi64(
                            eb_v,
                            _mm_set1_epi64x((57u64 << 52) as i64),
                        ));
                        let sum = _mm_mul_sd(_mm_cvtepi64_pd(s1), inv_v);
                        let res = _mm_cvtsd_f64(sum);
                        return if DIV { res / 24.0 } else { res };
                    }
                }
            }
            mean_impl::<DIV>(x)
        }
    }

    #[target_feature(enable = "avx512f")]
    #[inline]
    unsafe fn mean_n12_sum2<const DIV: bool>(a0: __m256d, a1: __m256d, a2: __m256d) -> f64 {
        unsafe {
            let t0 = _mm256_add_pd(a0, a1);
            let b0 = _mm256_sub_pd(t0, a0);
            let e0 = _mm256_add_pd(
                _mm256_sub_pd(a0, _mm256_sub_pd(t0, b0)),
                _mm256_sub_pd(a1, b0),
            );
            let t1 = _mm256_add_pd(t0, a2);
            let b1 = _mm256_sub_pd(t1, t0);
            let e1 = _mm256_add_pd(
                _mm256_sub_pd(t0, _mm256_sub_pd(t1, b1)),
                _mm256_sub_pd(a2, b1),
            );
            let sum = fold256(t1, _mm256_add_pd(e0, e1)).value();
            if DIV { sum / 12.0 } else { sum }
        }
    }

    /// The last `k` of the `n >= 8` values at `p` in the top `k` lanes, the
    /// others zero. A masked load of the first `k` lanes reaches past the
    /// slice, and past a page that costs it an assist.
    #[target_feature(enable = "avx512f")]
    #[inline]
    unsafe fn tail(p: *const f64, n: usize, k: usize) -> __m512d {
        unsafe { _mm512_maskz_mov_pd((0xff00u16 >> k) as u8, _mm512_loadu_pd(p.add(n - 8))) }
    }

    #[target_feature(enable = "avx512f")]
    pub(super) unsafe fn mean_impl<const DIV: bool>(x: &[f64]) -> f64 {
        unsafe {
            let n = x.len();
            let p = x.as_ptr();
            let fin = |v: f64| if DIV { v / (n as i64) as f64 } else { v };
            if n == 12 {
                return mean_n12_sum2::<DIV>(
                    _mm256_loadu_pd(p),
                    _mm256_loadu_pd(p.add(4)),
                    _mm256_loadu_pd(p.add(8)),
                );
            }
            if n <= 16 {
                if n == 8 {
                    let a0 = _mm256_loadu_pd(p);
                    let a1 = _mm256_loadu_pd(p.add(4));
                    let t = _mm256_add_pd(a0, a1);
                    let b = _mm256_sub_pd(t, a0);
                    let e =
                        _mm256_add_pd(_mm256_sub_pd(a0, _mm256_sub_pd(t, b)), _mm256_sub_pd(a1, b));
                    return fin(fold256(t, e).value());
                }
                let s0 = _mm512_loadu_pd(p);
                let a1 = tail(p, n, n - 8);
                let t = _mm512_add_pd(s0, a1);
                let bb = _mm512_sub_pd(t, s0);
                let e = _mm512_add_pd(
                    _mm512_sub_pd(s0, _mm512_sub_pd(t, bb)),
                    _mm512_sub_pd(a1, bb),
                );
                return fin(fold(t, e).value());
            }
            if n <= 32 {
                if n == 24 {
                    let a0 = _mm512_loadu_pd(p);
                    let a1 = _mm512_loadu_pd(p.add(8));
                    let a2 = _mm512_loadu_pd(p.add(16));
                    let t0 = _mm512_add_pd(a0, a1);
                    let b0 = _mm512_sub_pd(t0, a0);
                    let e0 = _mm512_add_pd(
                        _mm512_sub_pd(a0, _mm512_sub_pd(t0, b0)),
                        _mm512_sub_pd(a1, b0),
                    );
                    let t1 = _mm512_add_pd(t0, a2);
                    let b1 = _mm512_sub_pd(t1, t0);
                    let e1 = _mm512_add_pd(
                        _mm512_sub_pd(t0, _mm512_sub_pd(t1, b1)),
                        _mm512_sub_pd(a2, b1),
                    );
                    return fin(fold(t1, _mm512_add_pd(e0, e1)).value());
                }
                let mut s0 = _mm512_loadu_pd(p);
                let mut s1 = _mm512_loadu_pd(p.add(8));
                let c0;
                let mut c1 = _mm512_setzero_pd();
                if n >= 24 {
                    let a2 = _mm512_loadu_pd(p.add(16));
                    let t = _mm512_add_pd(s0, a2);
                    let bb = _mm512_sub_pd(t, s0);
                    c0 = _mm512_add_pd(
                        _mm512_sub_pd(s0, _mm512_sub_pd(t, bb)),
                        _mm512_sub_pd(a2, bb),
                    );
                    s0 = t;
                    if n > 24 {
                        let a3 = tail(p, n, n - 24);
                        let t1 = _mm512_add_pd(s1, a3);
                        let bb1 = _mm512_sub_pd(t1, s1);
                        c1 = _mm512_add_pd(
                            _mm512_sub_pd(s1, _mm512_sub_pd(t1, bb1)),
                            _mm512_sub_pd(a3, bb1),
                        );
                        s1 = t1;
                    }
                } else {
                    let a2 = tail(p, n, n - 16);
                    let t = _mm512_add_pd(s0, a2);
                    let bb = _mm512_sub_pd(t, s0);
                    c0 = _mm512_add_pd(
                        _mm512_sub_pd(s0, _mm512_sub_pd(t, bb)),
                        _mm512_sub_pd(a2, bb),
                    );
                    s0 = t;
                }
                let (s, c) = merge512(s0, c0, s1, c1);
                return fin(fold(s, c).value());
            }
            let mut s0 = _mm512_loadu_pd(p);
            let mut s1 = _mm512_loadu_pd(p.add(8));
            let mut s2 = _mm512_loadu_pd(p.add(16));
            let mut s3 = _mm512_loadu_pd(p.add(24));
            let mut c0 = _mm512_setzero_pd();
            let mut c1 = _mm512_setzero_pd();
            let mut c2 = _mm512_setzero_pd();
            let mut c3 = _mm512_setzero_pd();
            let mut i = 32usize;
            while i + 32 <= n {
                step_add(&mut s0, &mut c0, _mm512_loadu_pd(p.add(i)));
                step_add(&mut s1, &mut c1, _mm512_loadu_pd(p.add(i + 8)));
                step_add(&mut s2, &mut c2, _mm512_loadu_pd(p.add(i + 16)));
                step_add(&mut s3, &mut c3, _mm512_loadu_pd(p.add(i + 24)));
                i += 32;
            }
            if i + 16 <= n {
                step_add(&mut s0, &mut c0, _mm512_loadu_pd(p.add(i)));
                step_add(&mut s1, &mut c1, _mm512_loadu_pd(p.add(i + 8)));
                i += 16;
            }
            if i + 8 <= n {
                step_add(&mut s2, &mut c2, _mm512_loadu_pd(p.add(i)));
                i += 8;
            }
            if i < n {
                step_add(&mut s3, &mut c3, tail(p, n, n - i));
            }
            let (s02, c02) = merge512(s0, c0, s2, c2);
            let (s13, c13) = merge512(s1, c1, s3, c3);
            let (s, c) = merge512(s02, c02, s13, c13);
            fin(fold(s, c).value())
        }
    }

    #[target_feature(enable = "avx512f")]
    #[inline]
    unsafe fn add_prod_fma(acc: &mut Sum2, a: f64, b: f64) {
        let h = a * b;
        let r = a.mul_add(b, -h);
        let (t, q) = two_sum(acc.raw_sum(), h);
        *acc = Sum2::from_parts(t, acc.raw_comp() + (q + r));
    }

    #[target_feature(enable = "avx512f")]
    pub(super) unsafe fn centroid(r: &[[f64; 3]], w: &[f64]) -> [f64; 3] {
        unsafe {
            let n = r.len();
            let rp = r.as_ptr() as *const f64;
            let wp = w.as_ptr();
            if n < 8 {
                if n >= 4 {
                    let ww = _mm256_loadu_pd(wp);
                    let w0 = _mm256_permute4x64_pd::<0b01_00_00_00>(ww);
                    let w1 = _mm256_permute4x64_pd::<0b10_10_01_01>(ww);
                    let w2 = _mm256_permute4x64_pd::<0b11_11_11_10>(ww);
                    let v0 = _mm256_loadu_pd(rp);
                    let v1 = _mm256_loadu_pd(rp.add(4));
                    let v2 = _mm256_loadu_pd(rp.add(8));
                    let s0 = _mm256_mul_pd(w0, v0);
                    let c0 = _mm256_fmsub_pd(w0, v0, s0);
                    let s1 = _mm256_mul_pd(w1, v1);
                    let c1 = _mm256_fmsub_pd(w1, v1, s1);
                    let s2 = _mm256_mul_pd(w2, v2);
                    let c2 = _mm256_fmsub_pd(w2, v2, s2);
                    let (sx, sy, sz) = deint4_256(s0, s1, s2);
                    let (cx, cy, cz) = deint4_256(c0, c1, c2);
                    let mut acc = [fold256(sx, cx), fold256(sy, cy), fold256(sz, cz)];
                    let mut i = 4usize;
                    while i < n {
                        let wi = *wp.add(i);
                        add_prod_fma(&mut acc[0], wi, r[i][0]);
                        add_prod_fma(&mut acc[1], wi, r[i][1]);
                        add_prod_fma(&mut acc[2], wi, r[i][2]);
                        i += 1;
                    }
                    return [acc[0].value(), acc[1].value(), acc[2].value()];
                }
                let mut acc = [Sum2::new(); 3];
                for i in 0..n {
                    let wi = *wp.add(i);
                    add_prod_fma(&mut acc[0], wi, r[i][0]);
                    add_prod_fma(&mut acc[1], wi, r[i][1]);
                    add_prod_fma(&mut acc[2], wi, r[i][2]);
                }
                return [acc[0].value(), acc[1].value(), acc[2].value()];
            }
            let i0 = _mm512_setr_epi64(0, 0, 0, 1, 1, 1, 2, 2);
            let i1 = _mm512_setr_epi64(2, 3, 3, 3, 4, 4, 4, 5);
            let i2 = _mm512_setr_epi64(5, 5, 6, 6, 6, 7, 7, 7);
            let ww = _mm512_loadu_pd(wp);
            let w0 = _mm512_permutexvar_pd(i0, ww);
            let w1 = _mm512_permutexvar_pd(i1, ww);
            let w2 = _mm512_permutexvar_pd(i2, ww);
            let v0 = _mm512_loadu_pd(rp);
            let v1 = _mm512_loadu_pd(rp.add(8));
            let v2 = _mm512_loadu_pd(rp.add(16));
            let mut s0 = _mm512_mul_pd(w0, v0);
            let mut c0 = _mm512_fmsub_pd(w0, v0, s0);
            let mut s1 = _mm512_mul_pd(w1, v1);
            let mut c1 = _mm512_fmsub_pd(w1, v1, s1);
            let mut s2 = _mm512_mul_pd(w2, v2);
            let mut c2 = _mm512_fmsub_pd(w2, v2, s2);
            let mut i = 8usize;
            while i + 8 <= n {
                let ww = _mm512_loadu_pd(wp.add(i));
                let w0 = _mm512_permutexvar_pd(i0, ww);
                let w1 = _mm512_permutexvar_pd(i1, ww);
                let w2 = _mm512_permutexvar_pd(i2, ww);
                step_prod(&mut s0, &mut c0, w0, _mm512_loadu_pd(rp.add(3 * i)));
                step_prod(&mut s1, &mut c1, w1, _mm512_loadu_pd(rp.add(3 * i + 8)));
                step_prod(&mut s2, &mut c2, w2, _mm512_loadu_pd(rp.add(3 * i + 16)));
                i += 8;
            }
            let (sx0, sy0, sz0) = deint(s0, s1, s2);
            let (cx0, cy0, cz0) = deint(c0, c1, c2);
            let mut acc = [fold(sx0, cx0), fold(sy0, cy0), fold(sz0, cz0)];
            while i < n {
                let wi = *wp.add(i);
                add_prod_fma(&mut acc[0], wi, r[i][0]);
                add_prod_fma(&mut acc[1], wi, r[i][1]);
                add_prod_fma(&mut acc[2], wi, r[i][2]);
                i += 1;
            }
            [acc[0].value(), acc[1].value(), acc[2].value()]
        }
    }

    #[target_feature(enable = "avx512f")]
    #[inline]
    unsafe fn deint(v0: __m512d, v1: __m512d, v2: __m512d) -> (__m512d, __m512d, __m512d) {
        let x01 = _mm512_permutex2var_pd(v0, _mm512_setr_epi64(0, 3, 6, 9, 12, 15, 0, 0), v1);
        let x = _mm512_mask_permutexvar_pd(
            x01,
            0b1100_0000,
            _mm512_setr_epi64(0, 0, 0, 0, 0, 0, 2, 5),
            v2,
        );
        let y01 = _mm512_permutex2var_pd(v0, _mm512_setr_epi64(1, 4, 7, 10, 13, 0, 0, 0), v1);
        let y = _mm512_mask_permutexvar_pd(
            y01,
            0b1110_0000,
            _mm512_setr_epi64(0, 0, 0, 0, 0, 0, 3, 6),
            v2,
        );
        let z01 = _mm512_permutex2var_pd(v0, _mm512_setr_epi64(2, 5, 8, 11, 14, 0, 0, 0), v1);
        let z = _mm512_mask_permutexvar_pd(
            z01,
            0b1110_0000,
            _mm512_setr_epi64(0, 0, 0, 0, 0, 1, 4, 7),
            v2,
        );
        (x, y, z)
    }

    #[target_feature(enable = "avx512f")]
    pub(super) unsafe fn centered_cov(
        a: &[[f64; 3]],
        b: &[[f64; 3]],
        w: &[f64],
        ca: [f64; 3],
        cb: [f64; 3],
        n: usize,
    ) -> [[f64; 3]; 3] {
        unsafe {
            let ap = a.as_ptr() as *const f64;
            let bp = b.as_ptr() as *const f64;
            let wp = w.as_ptr();
            let mut s = [[_mm512_setzero_pd(); 3]; 3];
            let mut c = [[_mm512_setzero_pd(); 3]; 3];
            let ca0 = _mm512_set1_pd(ca[0]);
            let ca1 = _mm512_set1_pd(ca[1]);
            let ca2 = _mm512_set1_pd(ca[2]);
            let cb0 = _mm512_set1_pd(cb[0]);
            let cb1 = _mm512_set1_pd(cb[1]);
            let cb2 = _mm512_set1_pd(cb[2]);
            let mut i = 0usize;
            if n >= 8 {
                let (ax, ay, az) = load8(ap);
                let (bx, by, bz) = load8(bp);
                let ww = _mm512_loadu_pd(wp);
                let aa = [
                    _mm512_sub_pd(ax, ca0),
                    _mm512_sub_pd(ay, ca1),
                    _mm512_sub_pd(az, ca2),
                ];
                let bb = [
                    _mm512_sub_pd(bx, cb0),
                    _mm512_sub_pd(by, cb1),
                    _mm512_sub_pd(bz, cb2),
                ];
                for j in 0..3 {
                    let wa = _mm512_mul_pd(ww, aa[j]);
                    let wa_e = _mm512_fmsub_pd(ww, aa[j], wa);
                    for k in 0..3 {
                        let h = _mm512_mul_pd(wa, bb[k]);
                        let e = _mm512_fmadd_pd(wa_e, bb[k], _mm512_fmsub_pd(wa, bb[k], h));
                        s[j][k] = h;
                        c[j][k] = e;
                    }
                }
                i = 8;
            }
            while i + 8 <= n {
                let (ax, ay, az) = load8(ap.add(3 * i));
                let (bx, by, bz) = load8(bp.add(3 * i));
                let ww = _mm512_loadu_pd(wp.add(i));
                let aa = [
                    _mm512_sub_pd(ax, ca0),
                    _mm512_sub_pd(ay, ca1),
                    _mm512_sub_pd(az, ca2),
                ];
                let bb = [
                    _mm512_sub_pd(bx, cb0),
                    _mm512_sub_pd(by, cb1),
                    _mm512_sub_pd(bz, cb2),
                ];
                for j in 0..3 {
                    let wa = _mm512_mul_pd(ww, aa[j]);
                    let wa_e = _mm512_fmsub_pd(ww, aa[j], wa);
                    for k in 0..3 {
                        let h = _mm512_mul_pd(wa, bb[k]);
                        let e = _mm512_fmadd_pd(wa_e, bb[k], _mm512_fmsub_pd(wa, bb[k], h));
                        let t = _mm512_add_pd(s[j][k], h);
                        let z = _mm512_sub_pd(t, s[j][k]);
                        let q = _mm512_add_pd(
                            _mm512_sub_pd(s[j][k], _mm512_sub_pd(t, z)),
                            _mm512_sub_pd(h, z),
                        );
                        c[j][k] = _mm512_add_pd(c[j][k], _mm512_add_pd(q, e));
                        s[j][k] = t;
                    }
                }
                i += 8;
            }
            let r0 = fold4_512(
                [s[0][0], s[0][1], s[0][2], s[1][0]],
                [c[0][0], c[0][1], c[0][2], c[1][0]],
            );
            let r1 = fold4_512(
                [s[1][1], s[1][2], s[2][0], s[2][1]],
                [c[1][1], c[1][2], c[2][0], c[2][1]],
            );
            let mut acc = [
                [r0[0], r0[1], r0[2]],
                [r0[3], r1[0], r1[1]],
                [r1[2], r1[3], fold(s[2][2], c[2][2])],
            ];
            while i < n {
                let wi = *wp.add(i);
                for j in 0..3 {
                    let da = a[i][j] - ca[j];
                    let wa = wi * da;
                    let wa_e = wi.mul_add(da, -wa);
                    for k in 0..3 {
                        let db = b[i][k] - cb[k];
                        add_prod_fma(&mut acc[j][k], wa, db);
                        acc[j][k].add(wa_e * db);
                    }
                }
                i += 1;
            }
            [
                [acc[0][0].value(), acc[0][1].value(), acc[0][2].value()],
                [acc[1][0].value(), acc[1][1].value(), acc[1][2].value()],
                [acc[2][0].value(), acc[2][1].value(), acc[2][2].value()],
            ]
        }
    }

    #[target_feature(enable = "avx512f")]
    pub(super) unsafe fn covariance(a: &[[f64; 3]], b: &[[f64; 3]], w: &[f64]) -> [[f64; 3]; 3] {
        unsafe {
            let n = a.len();
            let ap = a.as_ptr() as *const f64;
            let bp = b.as_ptr() as *const f64;
            let wp = w.as_ptr();
            if n < 8 {
                if n >= 4 {
                    let (ax, ay, az) = load4_256(ap);
                    let (bx, by, bz) = load4_256(bp);
                    let ww = _mm256_loadu_pd(wp);
                    let aa = [ax, ay, az];
                    let bb = [bx, by, bz];
                    let mut s = [[_mm256_setzero_pd(); 3]; 3];
                    let mut c = [[_mm256_setzero_pd(); 3]; 3];
                    for j in 0..3 {
                        let wa = _mm256_mul_pd(ww, aa[j]);
                        let wa_e = _mm256_fmsub_pd(ww, aa[j], wa);
                        for k in 0..3 {
                            let h = _mm256_mul_pd(wa, bb[k]);
                            let e = _mm256_fmadd_pd(wa_e, bb[k], _mm256_fmsub_pd(wa, bb[k], h));
                            s[j][k] = h;
                            c[j][k] = e;
                        }
                    }
                    let r0 = fold4_256(
                        [s[0][0], s[0][1], s[0][2], s[1][0]],
                        [c[0][0], c[0][1], c[0][2], c[1][0]],
                    );
                    let r1 = fold4_256(
                        [s[1][1], s[1][2], s[2][0], s[2][1]],
                        [c[1][1], c[1][2], c[2][0], c[2][1]],
                    );
                    let mut acc = [
                        [r0[0], r0[1], r0[2]],
                        [r0[3], r1[0], r1[1]],
                        [r1[2], r1[3], fold256(s[2][2], c[2][2])],
                    ];
                    let mut t = 4usize;
                    while t < n {
                        let wt = *wp.add(t);
                        for j in 0..3 {
                            let aj = a[t][j];
                            let wa = wt * aj;
                            let wa_e = wt.mul_add(aj, -wa);
                            for k in 0..3 {
                                let bk = b[t][k];
                                add_prod_fma(&mut acc[j][k], wa, bk);
                                acc[j][k].add(wa_e * bk);
                            }
                        }
                        t += 1;
                    }
                    return [
                        [acc[0][0].value(), acc[0][1].value(), acc[0][2].value()],
                        [acc[1][0].value(), acc[1][1].value(), acc[1][2].value()],
                        [acc[2][0].value(), acc[2][1].value(), acc[2][2].value()],
                    ];
                }
                let mut acc = [[Sum2::new(); 3]; 3];
                for t in 0..n {
                    let wt = *wp.add(t);
                    for j in 0..3 {
                        let aj = a[t][j];
                        let wa = wt * aj;
                        let wa_e = wt.mul_add(aj, -wa);
                        for k in 0..3 {
                            let bk = b[t][k];
                            add_prod_fma(&mut acc[j][k], wa, bk);
                            acc[j][k].add(wa_e * bk);
                        }
                    }
                }
                return [
                    [acc[0][0].value(), acc[0][1].value(), acc[0][2].value()],
                    [acc[1][0].value(), acc[1][1].value(), acc[1][2].value()],
                    [acc[2][0].value(), acc[2][1].value(), acc[2][2].value()],
                ];
            }
            let (ax, ay, az) = load8(ap);
            let (bx, by, bz) = load8(bp);
            let ww = _mm512_loadu_pd(wp);
            let aa = [ax, ay, az];
            let bb = [bx, by, bz];
            let mut s = [[_mm512_setzero_pd(); 3]; 3];
            let mut c = [[_mm512_setzero_pd(); 3]; 3];
            for j in 0..3 {
                let wa = _mm512_mul_pd(ww, aa[j]);
                let wa_e = _mm512_fmsub_pd(ww, aa[j], wa);
                for k in 0..3 {
                    let h = _mm512_mul_pd(wa, bb[k]);
                    let e = _mm512_fmadd_pd(wa_e, bb[k], _mm512_fmsub_pd(wa, bb[k], h));
                    s[j][k] = h;
                    c[j][k] = e;
                }
            }
            let mut i = 8usize;
            while i + 8 <= n {
                let (ax, ay, az) = load8(ap.add(3 * i));
                let (bx, by, bz) = load8(bp.add(3 * i));
                let ww = _mm512_loadu_pd(wp.add(i));
                let aa = [ax, ay, az];
                let bb = [bx, by, bz];
                for j in 0..3 {
                    let wa = _mm512_mul_pd(ww, aa[j]);
                    let wa_e = _mm512_fmsub_pd(ww, aa[j], wa);
                    for k in 0..3 {
                        let h = _mm512_mul_pd(wa, bb[k]);
                        let e = _mm512_fmadd_pd(wa_e, bb[k], _mm512_fmsub_pd(wa, bb[k], h));
                        let t = _mm512_add_pd(s[j][k], h);
                        let z = _mm512_sub_pd(t, s[j][k]);
                        let q = _mm512_add_pd(
                            _mm512_sub_pd(s[j][k], _mm512_sub_pd(t, z)),
                            _mm512_sub_pd(h, z),
                        );
                        c[j][k] = _mm512_add_pd(c[j][k], _mm512_add_pd(q, e));
                        s[j][k] = t;
                    }
                }
                i += 8;
            }
            let r0 = fold4_512(
                [s[0][0], s[0][1], s[0][2], s[1][0]],
                [c[0][0], c[0][1], c[0][2], c[1][0]],
            );
            let r1 = fold4_512(
                [s[1][1], s[1][2], s[2][0], s[2][1]],
                [c[1][1], c[1][2], c[2][0], c[2][1]],
            );
            let mut acc = [
                [r0[0], r0[1], r0[2]],
                [r0[3], r1[0], r1[1]],
                [r1[2], r1[3], fold(s[2][2], c[2][2])],
            ];
            while i < n {
                let wi = *wp.add(i);
                for j in 0..3 {
                    let aj = a[i][j];
                    let wa = wi * aj;
                    let wa_e = wi.mul_add(aj, -wa);
                    for k in 0..3 {
                        let bk = b[i][k];
                        add_prod_fma(&mut acc[j][k], wa, bk);
                        acc[j][k].add(wa_e * bk);
                    }
                }
                i += 1;
            }
            [
                [acc[0][0].value(), acc[0][1].value(), acc[0][2].value()],
                [acc[1][0].value(), acc[1][1].value(), acc[1][2].value()],
                [acc[2][0].value(), acc[2][1].value(), acc[2][2].value()],
            ]
        }
    }

    #[target_feature(enable = "avx512f")]
    pub(super) unsafe fn sqdist(a: &[[f64; 3]], b: &[[f64; 3]]) -> f64 {
        unsafe {
            let m = 3 * a.len();
            let ap = a.as_ptr() as *const f64;
            let bp = b.as_ptr() as *const f64;
            if m <= 8 {
                let mask = ((1u16 << m) - 1) as u8;
                let d0 = _mm512_sub_pd(
                    _mm512_maskz_loadu_pd(mask, ap),
                    _mm512_maskz_loadu_pd(mask, bp),
                );
                let s0 = _mm512_mul_pd(d0, d0);
                let c0 = _mm512_fmsub_pd(d0, d0, s0);
                return fold(s0, c0).value();
            }
            let d0 = _mm512_sub_pd(_mm512_loadu_pd(ap), _mm512_loadu_pd(bp));
            let mut s0 = _mm512_mul_pd(d0, d0);
            let mut c0 = _mm512_fmsub_pd(d0, d0, s0);
            if m < 16 {
                let mask = ((1u16 << (m - 8)) - 1) as u8;
                let d1 = _mm512_sub_pd(
                    _mm512_maskz_loadu_pd(mask, ap.add(8)),
                    _mm512_maskz_loadu_pd(mask, bp.add(8)),
                );
                step_prod(&mut s0, &mut c0, d1, d1);
                return fold(s0, c0).value();
            }
            let d1 = _mm512_sub_pd(_mm512_loadu_pd(ap.add(8)), _mm512_loadu_pd(bp.add(8)));
            let mut s1 = _mm512_mul_pd(d1, d1);
            let mut c1 = _mm512_fmsub_pd(d1, d1, s1);
            let mut i = 16usize;
            while i + 16 <= m {
                let d0 = _mm512_sub_pd(_mm512_loadu_pd(ap.add(i)), _mm512_loadu_pd(bp.add(i)));
                let d1 = _mm512_sub_pd(
                    _mm512_loadu_pd(ap.add(i + 8)),
                    _mm512_loadu_pd(bp.add(i + 8)),
                );
                step_prod(&mut s0, &mut c0, d0, d0);
                step_prod(&mut s1, &mut c1, d1, d1);
                i += 16;
            }
            if i + 8 <= m {
                let d0 = _mm512_sub_pd(_mm512_loadu_pd(ap.add(i)), _mm512_loadu_pd(bp.add(i)));
                step_prod(&mut s0, &mut c0, d0, d0);
                i += 8;
            }
            if i < m {
                let mask = ((1u16 << (m - i)) - 1) as u8;
                let d0 = _mm512_sub_pd(
                    _mm512_maskz_loadu_pd(mask, ap.add(i)),
                    _mm512_maskz_loadu_pd(mask, bp.add(i)),
                );
                step_prod(&mut s0, &mut c0, d0, d0);
            }
            let (s, c) = merge512(s0, c0, s1, c1);
            fold(s, c).value()
        }
    }

    /// Branchless compensated step for `s + c += w * u^2` using
    /// `qr = fmsub(w, p, z)` to fuse `(h - z) + re` into a single FMA.
    /// Fast compensated squared speed `q + qe = x^2 + y^2 + z^2` (512-bit) for
    /// non-negative masses: all three coordinate squares are split with FMA
    /// residuals `(ex, ey, ez)`, giving relative error <= 2u for any n.
    #[target_feature(enable = "avx512f")]
    #[inline]
    unsafe fn sq3_fast_512(x: __m512d, y: __m512d, z: __m512d) -> (__m512d, __m512d) {
        let px = _mm512_mul_pd(x, x);
        let ex = _mm512_fmsub_pd(x, x, px);
        let py = _mm512_mul_pd(y, y);
        let ey = _mm512_fmsub_pd(y, y, py);
        let pz = _mm512_mul_pd(z, z);
        let ez = _mm512_fmsub_pd(z, z, pz);
        let q = _mm512_add_pd(_mm512_add_pd(px, py), pz);
        let qe = _mm512_add_pd(_mm512_add_pd(ex, ey), ez);
        (q, qe)
    }

    /// Full Knuth-compensated squared speed `q + qe = x^2 + y^2 + z^2` (512-bit)
    /// used when negative masses can cancel coordinate sums across atoms.
    #[target_feature(enable = "avx512f")]
    #[inline]
    unsafe fn sq3_512(x: __m512d, y: __m512d, z: __m512d) -> (__m512d, __m512d) {
        let px = _mm512_mul_pd(x, x);
        let ex = _mm512_fmsub_pd(x, x, px);
        let py = _mm512_mul_pd(y, y);
        let t1 = _mm512_add_pd(px, py);
        let b1 = _mm512_sub_pd(t1, px);
        let e1 = _mm512_add_pd(
            _mm512_sub_pd(px, _mm512_sub_pd(t1, b1)),
            _mm512_fmsub_pd(y, y, b1),
        );
        let pz = _mm512_mul_pd(z, z);
        let q = _mm512_add_pd(t1, pz);
        let b2 = _mm512_sub_pd(q, t1);
        let e2 = _mm512_add_pd(
            _mm512_sub_pd(t1, _mm512_sub_pd(q, b2)),
            _mm512_fmsub_pd(z, z, b2),
        );
        (q, _mm512_add_pd(_mm512_add_pd(ex, e1), e2))
    }

    #[target_feature(enable = "avx512f")]
    #[cold]
    #[inline(never)]
    unsafe fn kinetic_signed(m: &[f64], v: &[[f64; 3]]) -> f64 {
        unsafe {
            let n = m.len();
            let vp = v.as_ptr() as *const f64;
            let mp = m.as_ptr();
            let mut s0 = _mm512_setzero_pd();
            let mut c0 = _mm512_setzero_pd();
            let mut s1 = _mm512_setzero_pd();
            let mut c1 = _mm512_setzero_pd();
            let mut i = 0usize;
            while i + 16 <= n {
                let (x0, y0, z0) = load8(vp.add(3 * i));
                let (x1, y1, z1) = load8(vp.add(3 * i + 24));
                let w0 = _mm512_loadu_pd(mp.add(i));
                let w1 = _mm512_loadu_pd(mp.add(i + 8));
                let (q0, qe0) = sq3_512(x0, y0, z0);
                let (q1, qe1) = sq3_512(x1, y1, z1);
                step_kinetic_q_branchless(&mut s0, &mut c0, w0, q0, qe0);
                step_kinetic_q_branchless(&mut s1, &mut c1, w1, q1, qe1);
                i += 16;
            }
            if i + 8 <= n {
                let (x0, y0, z0) = load8(vp.add(3 * i));
                let w0 = _mm512_loadu_pd(mp.add(i));
                let (q0, qe0) = sq3_512(x0, y0, z0);
                step_kinetic_q_branchless(&mut s0, &mut c0, w0, q0, qe0);
                i += 8;
            }
            let (s, c) = merge512(s0, c0, s1, c1);
            let mut acc = fold(s, c);
            while i < n {
                add_kinetic_scalar_fma(&mut acc, *mp.add(i), *v.get_unchecked(i));
                i += 1;
            }
            let out = 0.5 * acc.value();
            if out.is_finite() {
                return out;
            }
            kinetic_half_scaled(m, v)
        }
    }

    #[target_feature(enable = "avx512f")]
    #[inline]
    unsafe fn step_kinetic_q_branchless(
        s: &mut __m512d,
        c: &mut __m512d,
        w: __m512d,
        q: __m512d,
        qe: __m512d,
    ) {
        let h = _mm512_mul_pd(w, q);
        let t = _mm512_add_pd(*s, h);
        let z = _mm512_sub_pd(t, *s);
        let s_err = _mm512_sub_pd(*s, _mm512_sub_pd(t, z));
        let qr = _mm512_fmsub_pd(w, q, z);
        let c1 = _mm512_fmadd_pd(w, qe, *c);
        *c = _mm512_add_pd(c1, _mm512_add_pd(s_err, qr));
        *s = t;
    }

    #[target_feature(enable = "avx512f")]
    #[inline]
    unsafe fn step_kinetic_q_fast(
        s: __m512d,
        c: &mut __m512d,
        w: __m512d,
        q: __m512d,
        qe: __m512d,
    ) -> (__m512d, __m512d, u8) {
        let h = _mm512_mul_pd(w, q);
        let t = _mm512_add_pd(s, h);
        let z = _mm512_sub_pd(t, s);
        let qr = _mm512_fmsub_pd(w, q, z);
        let bad = _mm512_cmp_pd_mask::<_CMP_NGE_UQ>(s, h);
        let c1 = _mm512_fmadd_pd(w, qe, *c);
        *c = _mm512_add_pd(c1, qr);
        (t, z, bad)
    }

    #[target_feature(enable = "avx512f")]
    #[inline]
    unsafe fn add_kinetic_scalar_fma(acc: &mut Sum2, hm: f64, row: [f64; 3]) {
        for d in 0..3 {
            let u = row[d];
            let p = u * u;
            let pe = u.mul_add(u, -p);
            unsafe { add_prod_fma(acc, hm, p) };
            acc.add(hm * pe);
        }
    }

    #[target_feature(enable = "avx512f")]
    #[cold]
    #[inline(never)]
    unsafe fn kinetic_half_scaled(m: &[f64], v: &[[f64; 3]]) -> f64 {
        let mut acc = Sum2::new();
        for i in 0..m.len() {
            unsafe {
                add_kinetic_scalar_fma(&mut acc, 0.5 * *m.get_unchecked(i), *v.get_unchecked(i))
            };
        }
        acc.value()
    }

    #[target_feature(enable = "avx512f")]
    #[cold]
    #[inline(never)]
    unsafe fn kinetic_tiny(m: &[f64], v: &[[f64; 3]]) -> f64 {
        let mut acc = Sum2::new();
        for i in 0..m.len() {
            unsafe {
                add_kinetic_scalar_fma(&mut acc, 0.5 * *m.get_unchecked(i), *v.get_unchecked(i))
            };
        }
        acc.value()
    }

    /// Sum of the lanes of `s + c`, where every lane of `s` is non-negative, so a
    /// max/min Fast2Sum at each halving carries the rounding of the close into `c`.
    #[target_feature(enable = "avx512f")]
    #[inline]
    unsafe fn close8_nonneg(s: __m512d, c: __m512d) -> f64 {
        let (a, b) = (_mm512_castpd512_pd256(s), _mm512_extractf64x4_pd::<1>(s));
        let s4 = _mm256_add_pd(a, b);
        let e4 = _mm256_add_pd(_mm256_sub_pd(_mm256_max_pd(a, b), s4), _mm256_min_pd(a, b));
        let c4 = _mm256_add_pd(
            _mm256_add_pd(_mm512_castpd512_pd256(c), _mm512_extractf64x4_pd::<1>(c)),
            e4,
        );
        unsafe { close4_nonneg(s4, c4) }
    }

    /// Four rows with no negative mass, in the four-lane order of a plain loop:
    /// `0.5 m q` per row with `q = (x^2 + y^2) + z^2`, closed as `(t0 + t1) + (t2 + t3)`.
    /// The terms cannot cancel, and closing them with compensation costs more than the call.
    #[target_feature(enable = "avx512f")]
    #[inline]
    unsafe fn kinetic4_lanes(mv: __m256d, vp: *const f64) -> f64 {
        unsafe {
            let sq = |p: *const f64| {
                let x = _mm256_loadu_pd(p);
                _mm256_mul_pd(x, x)
            };
            let a = _mm512_insertf64x4::<1>(_mm512_castpd256_pd512(sq(vp)), sq(vp.add(4)));
            let b = _mm512_castpd256_pd512(sq(vp.add(8)));
            let axis = |i: [i64; 4]| {
                _mm512_castpd512_pd256(_mm512_permutex2var_pd(
                    a,
                    _mm512_setr_epi64(i[0], i[1], i[2], i[3], 0, 0, 0, 0),
                    b,
                ))
            };
            let q = _mm256_add_pd(
                _mm256_add_pd(axis([0, 3, 6, 9]), axis([1, 4, 7, 10])),
                axis([2, 5, 8, 11]),
            );
            let t = _mm256_mul_pd(_mm256_mul_pd(_mm256_set1_pd(0.5), mv), q);
            let h = _mm256_hadd_pd(t, t);
            _mm_cvtsd_f64(_mm_add_sd(
                _mm256_castpd256_pd128(h),
                _mm256_extractf128_pd::<1>(h),
            ))
        }
    }

    /// [`kinetic4_lanes`] on eight rows: lane `k` holds `t_k + t_(k+4)`.
    #[target_feature(enable = "avx512f")]
    #[inline]
    unsafe fn kinetic8_lanes(w: __m512d, vp: *const f64) -> f64 {
        unsafe {
            let (x, y, z) = load8(vp);
            let q = _mm512_add_pd(
                _mm512_add_pd(_mm512_mul_pd(x, x), _mm512_mul_pd(y, y)),
                _mm512_mul_pd(z, z),
            );
            let t = _mm512_mul_pd(_mm512_mul_pd(_mm512_set1_pd(0.5), w), q);
            let l = _mm256_add_pd(_mm512_castpd512_pd256(t), _mm512_extractf64x4_pd::<1>(t));
            let h = _mm256_hadd_pd(l, l);
            _mm_cvtsd_f64(_mm_add_sd(
                _mm256_castpd256_pd128(h),
                _mm256_extractf128_pd::<1>(h),
            ))
        }
    }

    /// [`close8_nonneg`] on four lanes.
    #[target_feature(enable = "avx512f")]
    #[inline]
    unsafe fn close4_nonneg(s: __m256d, c: __m256d) -> f64 {
        let (a, b) = (_mm256_castpd256_pd128(s), _mm256_extractf128_pd::<1>(s));
        let s2 = _mm_add_pd(a, b);
        let e2 = _mm_add_pd(_mm_sub_pd(_mm_max_pd(a, b), s2), _mm_min_pd(a, b));
        let c2 = _mm_add_pd(
            _mm_add_pd(_mm256_castpd256_pd128(c), _mm256_extractf128_pd::<1>(c)),
            e2,
        );
        let y = _mm_unpackhi_pd(s2, s2);
        let s1 = _mm_add_sd(s2, y);
        let e1 = _mm_add_sd(_mm_sub_sd(_mm_max_sd(s2, y), s1), _mm_min_sd(s2, y));
        let c1 = _mm_add_sd(_mm_add_sd(c2, _mm_unpackhi_pd(c2, c2)), e1);
        _mm_cvtsd_f64(_mm_add_sd(s1, c1))
    }

    #[target_feature(enable = "avx512f")]
    pub(super) unsafe fn kinetic(m: &[f64], v: &[[f64; 3]]) -> f64 {
        unsafe {
            let n = m.len();
            let vp = v.as_ptr() as *const f64;
            let mp = m.as_ptr();
            if n < 8 {
                if n >= 4 {
                    let mv = _mm256_loadu_pd(mp);
                    if _mm256_movemask_pd(mv) != 0 {
                        return kinetic_signed(m, v);
                    }
                    if n == 4 {
                        let out = kinetic4_lanes(mv, vp);
                        if out.is_finite() {
                            return out;
                        }
                        return kinetic_half_scaled(m, v);
                    }
                    let w0 = _mm256_permute4x64_pd::<0b01_00_00_00>(mv);
                    let w1 = _mm256_permute4x64_pd::<0b10_10_01_01>(mv);
                    let w2 = _mm256_permute4x64_pd::<0b11_11_11_10>(mv);
                    let v0 = _mm256_loadu_pd(vp);
                    let v1 = _mm256_loadu_pd(vp.add(4));
                    let v2 = _mm256_loadu_pd(vp.add(8));
                    let p0 = _mm256_mul_pd(v0, v0);
                    let pe0 = _mm256_fmsub_pd(v0, v0, p0);
                    let h0 = _mm256_mul_pd(w0, p0);
                    let e0 = _mm256_fmadd_pd(w0, pe0, _mm256_fmsub_pd(w0, p0, h0));
                    let p1 = _mm256_mul_pd(v1, v1);
                    let pe1 = _mm256_fmsub_pd(v1, v1, p1);
                    let h1 = _mm256_mul_pd(w1, p1);
                    let e1 = _mm256_fmadd_pd(w1, pe1, _mm256_fmsub_pd(w1, p1, h1));
                    let p2 = _mm256_mul_pd(v2, v2);
                    let pe2 = _mm256_fmsub_pd(v2, v2, p2);
                    let h2 = _mm256_mul_pd(w2, p2);
                    let e2 = _mm256_fmadd_pd(w2, pe2, _mm256_fmsub_pd(w2, p2, h2));
                    let s = _mm256_add_pd(_mm256_add_pd(h0, h1), h2);
                    let c = _mm256_add_pd(_mm256_add_pd(e0, e1), e2);
                    let mut acc = fold256(s, c);
                    let mut i = 4usize;
                    while i < n {
                        let mi = *mp.add(i);
                        if mi < 0.0 {
                            return kinetic_signed(m, v);
                        }
                        add_kinetic_scalar_fma(&mut acc, mi, *v.get_unchecked(i));
                        i += 1;
                    }
                    let out = 0.5 * acc.value();
                    if out.is_finite() {
                        return out;
                    }
                    return kinetic_half_scaled(m, v);
                }
                return kinetic_tiny(m, v);
            }
            let zero = _mm512_setzero_pd();
            let w0 = _mm512_loadu_pd(mp);
            if _mm512_cmp_pd_mask::<_CMP_LT_OQ>(w0, zero) != 0 {
                return kinetic_signed(m, v);
            }
            if n == 8 {
                let out = kinetic8_lanes(w0, vp);
                if out.is_finite() {
                    return out;
                }
                return kinetic_half_scaled(m, v);
            }
            let (x0, y0, z0) = load8(vp);
            let (q0, qe0) = sq3_fast_512(x0, y0, z0);
            let mut s0 = _mm512_mul_pd(w0, q0);
            let mut c0 = _mm512_fmadd_pd(w0, qe0, _mm512_fmsub_pd(w0, q0, s0));
            if n < 16 {
                let mut acc = fold(s0, c0);
                let mut i = 8usize;
                while i < n {
                    let mi = *mp.add(i);
                    if mi < 0.0 {
                        return kinetic_signed(m, v);
                    }
                    add_kinetic_scalar_fma(&mut acc, mi, *v.get_unchecked(i));
                    i += 1;
                }
                let out = 0.5 * acc.value();
                if out.is_finite() {
                    return out;
                }
                return kinetic_half_scaled(m, v);
            }
            let w1 = _mm512_loadu_pd(mp.add(8));
            if _mm512_cmp_pd_mask::<_CMP_LT_OQ>(w1, zero) != 0 {
                return kinetic_signed(m, v);
            }
            let (x1, y1, z1) = load8(vp.add(24));
            let (q1, qe1) = sq3_fast_512(x1, y1, z1);
            let mut s1 = _mm512_mul_pd(w1, q1);
            let mut c1 = _mm512_fmadd_pd(w1, qe1, _mm512_fmsub_pd(w1, q1, s1));
            if n == 16 {
                let s8 = _mm512_add_pd(s0, s1);
                let e8 = _mm512_add_pd(
                    _mm512_sub_pd(_mm512_max_pd(s0, s1), s8),
                    _mm512_min_pd(s0, s1),
                );
                let out = 0.5 * close8_nonneg(s8, _mm512_add_pd(_mm512_add_pd(c0, c1), e8));
                if out.is_finite() {
                    return out;
                }
                return kinetic_half_scaled(m, v);
            }
            let mut i = 16usize;
            let warm_end = n.min(32);
            while i + 16 <= warm_end {
                let w0 = _mm512_loadu_pd(mp.add(i));
                let w1 = _mm512_loadu_pd(mp.add(i + 8));
                if (_mm512_cmp_pd_mask::<_CMP_LT_OQ>(w0, zero)
                    | _mm512_cmp_pd_mask::<_CMP_LT_OQ>(w1, zero))
                    != 0
                {
                    return kinetic_signed(m, v);
                }
                let (x0, y0, z0) = load8(vp.add(3 * i));
                let (x1, y1, z1) = load8(vp.add(3 * i + 24));
                let (q0, qe0) = sq3_512(x0, y0, z0);
                let (q1, qe1) = sq3_512(x1, y1, z1);
                step_kinetic_q_branchless(&mut s0, &mut c0, w0, q0, qe0);
                step_kinetic_q_branchless(&mut s1, &mut c1, w1, q1, qe1);
                i += 16;
            }
            while i + 16 <= n {
                let w0 = _mm512_loadu_pd(mp.add(i));
                let w1 = _mm512_loadu_pd(mp.add(i + 8));
                if (_mm512_cmp_pd_mask::<_CMP_LT_OQ>(w0, zero)
                    | _mm512_cmp_pd_mask::<_CMP_LT_OQ>(w1, zero))
                    != 0
                {
                    return kinetic_signed(m, v);
                }
                let (x0, y0, z0) = load8(vp.add(3 * i));
                let (x1, y1, z1) = load8(vp.add(3 * i + 24));
                let (q0, qe0) = sq3_512(x0, y0, z0);
                let (q1, qe1) = sq3_512(x1, y1, z1);
                let (t0, z0, b0) = step_kinetic_q_fast(s0, &mut c0, w0, q0, qe0);
                let (t1, z1, b1) = step_kinetic_q_fast(s1, &mut c1, w1, q1, qe1);
                if (b0 | b1) != 0 {
                    c0 = _mm512_add_pd(c0, _mm512_sub_pd(s0, _mm512_sub_pd(t0, z0)));
                    c1 = _mm512_add_pd(c1, _mm512_sub_pd(s1, _mm512_sub_pd(t1, z1)));
                }
                s0 = t0;
                s1 = t1;
                i += 16;
            }
            if i + 8 <= n {
                let w0 = _mm512_loadu_pd(mp.add(i));
                if _mm512_cmp_pd_mask::<_CMP_LT_OQ>(w0, zero) != 0 {
                    return kinetic_signed(m, v);
                }
                let (x0, y0, z0) = load8(vp.add(3 * i));
                let (q0, qe0) = sq3_512(x0, y0, z0);
                step_kinetic_q_branchless(&mut s0, &mut c0, w0, q0, qe0);
                i += 8;
            }
            let (s, c) = merge512(s0, c0, s1, c1);
            let mut acc = fold(s, c);
            while i < n {
                let mi = *mp.add(i);
                if mi < 0.0 {
                    return kinetic_signed(m, v);
                }
                add_kinetic_scalar_fma(&mut acc, mi, *v.get_unchecked(i));
                i += 1;
            }
            let out = 0.5 * acc.value();
            if out.is_finite() {
                return out;
            }
            kinetic_half_scaled(m, v)
        }
    }

    #[target_feature(enable = "avx512f")]
    #[inline]
    unsafe fn store8(p: *mut f64, x: __m512d, y: __m512d, z: __m512d) {
        unsafe {
            let a = _mm512_permutex2var_pd(x, _mm512_setr_epi64(0, 8, 0, 1, 9, 0, 2, 10), y);
            let a = _mm512_mask_permutexvar_pd(
                a,
                0b0010_0100,
                _mm512_setr_epi64(0, 0, 0, 0, 0, 1, 0, 0),
                z,
            );
            let b = _mm512_permutex2var_pd(x, _mm512_setr_epi64(0, 3, 11, 0, 4, 12, 0, 5), y);
            let b = _mm512_mask_permutexvar_pd(
                b,
                0b0100_1001,
                _mm512_setr_epi64(2, 0, 0, 3, 0, 0, 4, 0),
                z,
            );
            let c = _mm512_permutex2var_pd(x, _mm512_setr_epi64(13, 0, 6, 14, 0, 7, 15, 0), y);
            let c = _mm512_mask_permutexvar_pd(
                c,
                0b1001_0010,
                _mm512_setr_epi64(0, 5, 0, 0, 6, 0, 0, 7),
                z,
            );
            _mm512_storeu_pd(p, a);
            _mm512_storeu_pd(p.add(8), b);
            _mm512_storeu_pd(p.add(16), c);
        }
    }

    #[target_feature(enable = "avx512f")]
    pub(super) unsafe fn rotate(
        m: &[[f64; 3]],
        rot: &[[f64; 3]; 3],
        cm: [f64; 3],
        cr: [f64; 3],
        out: &mut [[f64; 3]],
        n: usize,
    ) {
        unsafe {
            let mp = m.as_ptr() as *const f64;
            let op = out.as_mut_ptr() as *mut f64;
            let mut i = 0usize;
            while i + 8 <= n {
                let (x, y, z) = load8(mp.add(3 * i));
                let px = _mm512_sub_pd(x, _mm512_set1_pd(cm[0]));
                let py = _mm512_sub_pd(y, _mm512_set1_pd(cm[1]));
                let pz = _mm512_sub_pd(z, _mm512_set1_pd(cm[2]));
                let mut o = [_mm512_setzero_pd(); 3];
                for k in 0..3 {
                    let t0 = _mm512_mul_pd(px, _mm512_set1_pd(rot[0][k]));
                    let t1 = _mm512_fmadd_pd(py, _mm512_set1_pd(rot[1][k]), t0);
                    let t2 = _mm512_fmadd_pd(pz, _mm512_set1_pd(rot[2][k]), t1);
                    o[k] = _mm512_add_pd(t2, _mm512_set1_pd(cr[k]));
                }
                store8(op.add(3 * i), o[0], o[1], o[2]);
                i += 8;
            }
            while i < n {
                let p = [m[i][0] - cm[0], m[i][1] - cm[1], m[i][2] - cm[2]];
                for k in 0..3 {
                    out[i][k] = (p[0] * rot[0][k] + p[1] * rot[1][k]) + p[2] * rot[2][k] + cr[k];
                }
                i += 1;
            }
        }
    }

    #[target_feature(enable = "avx512f")]
    pub(super) unsafe fn exact_centroid(r: &[[f64; 3]], w: &[f64], n: usize) -> Option<[f64; 3]> {
        unsafe {
            if n < 8 {
                let mut out = [0.0; 3];
                for d in 0..3 {
                    let mut run = certlane::Run::new();
                    for t in 0..n {
                        run.prod(w[t], r[t][d]);
                    }
                    out[d] = run.finish()?;
                }
                return Some(out);
            }
            let rp = r.as_ptr() as *const f64;
            let wp = w.as_ptr();
            let mut sum = [_mm512_setzero_pd(); 3];
            let mut comp = [_mm512_setzero_pd(); 3];
            let mut sig = [_mm512_setzero_pd(); 3];
            let mut flags = 0u8;
            let mut i = 0usize;
            while i + 8 <= n {
                let (x, y, z) = load8(rp.add(3 * i));
                let ww = _mm512_loadu_pd(wp.add(i));
                certavx::flag(ww, &mut flags);
                let xs = [x, y, z];
                for d in 0..3 {
                    let hi = _mm512_mul_pd(ww, xs[d]);
                    let lo = _mm512_fmsub_pd(ww, xs[d], hi);
                    certavx::flag(xs[d], &mut flags);
                    certavx::push(&mut sum[d], &mut comp[d], &mut sig[d], &mut flags, hi);
                    certavx::push(&mut sum[d], &mut comp[d], &mut sig[d], &mut flags, lo);
                }
                i += 8;
            }
            if flags != 0 {
                return None;
            }
            let mut out = [0.0; 3];
            for d in 0..3 {
                let mut run = certavx::foldrun(sum[d], comp[d], sig[d]);
                let mut t = i;
                while t < n {
                    run.prod(w[t], r[t][d]);
                    t += 1;
                }
                out[d] = run.finish()?;
            }
            Some(out)
        }
    }

    #[target_feature(enable = "avx512f")]
    pub(super) unsafe fn exact_covariance(
        a: &[[f64; 3]],
        b: &[[f64; 3]],
        w: &[f64],
        n: usize,
    ) -> Option<[[f64; 3]; 3]> {
        unsafe {
            if n < 8 {
                let mut out = [[0.0; 3]; 3];
                for j in 0..3 {
                    for k in 0..3 {
                        let mut run = certlane::Run::new();
                        for t in 0..n {
                            run.prod3(w[t], a[t][j], b[t][k]);
                        }
                        out[j][k] = run.finish()?;
                    }
                }
                return Some(out);
            }
            let ap = a.as_ptr() as *const f64;
            let bp = b.as_ptr() as *const f64;
            let wp = w.as_ptr();
            let mut sum = [[_mm512_setzero_pd(); 3]; 3];
            let mut comp = [[_mm512_setzero_pd(); 3]; 3];
            let mut sig = [[_mm512_setzero_pd(); 3]; 3];
            let mut flags = 0u8;
            let mut i = 0usize;
            while i + 8 <= n {
                let (ax, ay, az) = load8(ap.add(3 * i));
                let (bx, by, bz) = load8(bp.add(3 * i));
                let ww = _mm512_loadu_pd(wp.add(i));
                let aa = [ax, ay, az];
                let bb = [bx, by, bz];
                certavx::flag(ww, &mut flags);
                for k in 0..3 {
                    certavx::flag(bb[k], &mut flags);
                }
                for j in 0..3 {
                    let hi = _mm512_mul_pd(ww, aa[j]);
                    let lo = _mm512_fmsub_pd(ww, aa[j], hi);
                    certavx::flag(aa[j], &mut flags);
                    certavx::flag(hi, &mut flags);
                    certavx::flag(lo, &mut flags);
                    for k in 0..3 {
                        let h1 = _mm512_mul_pd(hi, bb[k]);
                        let l1 = _mm512_fmsub_pd(hi, bb[k], h1);
                        let h2 = _mm512_mul_pd(lo, bb[k]);
                        let l2 = _mm512_fmsub_pd(lo, bb[k], h2);
                        certavx::push(
                            &mut sum[j][k],
                            &mut comp[j][k],
                            &mut sig[j][k],
                            &mut flags,
                            h1,
                        );
                        certavx::push(
                            &mut sum[j][k],
                            &mut comp[j][k],
                            &mut sig[j][k],
                            &mut flags,
                            l1,
                        );
                        certavx::push(
                            &mut sum[j][k],
                            &mut comp[j][k],
                            &mut sig[j][k],
                            &mut flags,
                            h2,
                        );
                        certavx::push(
                            &mut sum[j][k],
                            &mut comp[j][k],
                            &mut sig[j][k],
                            &mut flags,
                            l2,
                        );
                    }
                }
                i += 8;
            }
            if flags != 0 {
                return None;
            }
            let mut out = [[0.0; 3]; 3];
            for j in 0..3 {
                for k in 0..3 {
                    let mut run = certavx::foldrun(sum[j][k], comp[j][k], sig[j][k]);
                    let mut t = i;
                    while t < n {
                        run.prod3(w[t], a[t][j], b[t][k]);
                        t += 1;
                    }
                    out[j][k] = run.finish()?;
                }
            }
            Some(out)
        }
    }

    #[target_feature(enable = "avx512f,avx512dq")]
    pub(super) unsafe fn exact_covariance_dq(
        a: &[[f64; 3]],
        b: &[[f64; 3]],
        w: &[f64],
        n: usize,
    ) -> Option<[[f64; 3]; 3]> {
        unsafe {
            if n < 8 {
                let mut out = [[0.0; 3]; 3];
                for j in 0..3 {
                    for k in 0..3 {
                        let mut run = certlane::Run::new();
                        for t in 0..n {
                            run.prod3(w[t], a[t][j], b[t][k]);
                        }
                        out[j][k] = run.finish()?;
                    }
                }
                return Some(out);
            }
            let ap = a.as_ptr() as *const f64;
            let bp = b.as_ptr() as *const f64;
            let wp = w.as_ptr();
            let mut sum = [[_mm512_setzero_pd(); 3]; 3];
            let mut comp = [[_mm512_setzero_pd(); 3]; 3];
            let mut sig = [[_mm512_setzero_pd(); 3]; 3];
            let mut flags = 0u8;
            let mut i = 0usize;
            while i + 8 <= n {
                let (ax, ay, az) = load8(ap.add(3 * i));
                let (bx, by, bz) = load8(bp.add(3 * i));
                let ww = _mm512_loadu_pd(wp.add(i));
                let aa = [ax, ay, az];
                let bb = [bx, by, bz];
                flags |= certavx::badv_dq(ww);
                for k in 0..3 {
                    flags |= certavx::badv_dq(bb[k]);
                }
                for j in 0..3 {
                    let hi = _mm512_mul_pd(ww, aa[j]);
                    let lo = _mm512_fmsub_pd(ww, aa[j], hi);
                    flags |= certavx::badv_dq(aa[j]) | certavx::badv_dq(hi) | certavx::badv_dq(lo);
                    for k in 0..3 {
                        let h1 = _mm512_mul_pd(hi, bb[k]);
                        let l1 = _mm512_fmsub_pd(hi, bb[k], h1);
                        let h2 = _mm512_mul_pd(lo, bb[k]);
                        let l2 = _mm512_fmsub_pd(lo, bb[k], h2);
                        certavx::push_dq(
                            &mut sum[j][k],
                            &mut comp[j][k],
                            &mut sig[j][k],
                            &mut flags,
                            h1,
                        );
                        certavx::push_dq(
                            &mut sum[j][k],
                            &mut comp[j][k],
                            &mut sig[j][k],
                            &mut flags,
                            l1,
                        );
                        certavx::push_dq(
                            &mut sum[j][k],
                            &mut comp[j][k],
                            &mut sig[j][k],
                            &mut flags,
                            h2,
                        );
                        certavx::push_dq(
                            &mut sum[j][k],
                            &mut comp[j][k],
                            &mut sig[j][k],
                            &mut flags,
                            l2,
                        );
                    }
                }
                i += 8;
            }
            if flags != 0 {
                return None;
            }
            let mut out = [[0.0; 3]; 3];
            for j in 0..3 {
                for k in 0..3 {
                    let mut run = certavx::foldrun(sum[j][k], comp[j][k], sig[j][k]);
                    let mut t = i;
                    while t < n {
                        run.prod3(w[t], a[t][j], b[t][k]);
                        t += 1;
                    }
                    out[j][k] = run.finish()?;
                }
            }
            Some(out)
        }
    }

    #[target_feature(enable = "avx512f")]
    pub(super) unsafe fn exact_kinetic(m: &[f64], v: &[[f64; 3]], n: usize) -> Option<f64> {
        unsafe {
            if n < 8 {
                let mut run = certlane::Run::new();
                for t in 0..n {
                    let hm = 0.5 * m[t];
                    for d in 0..3 {
                        run.prod3(hm, v[t][d], v[t][d]);
                    }
                }
                return run.finish();
            }
            let vp = v.as_ptr() as *const f64;
            let mp = m.as_ptr();
            let zero = _mm512_setzero_pd();
            let half = _mm512_set1_pd(0.5);
            let i0 = _mm512_setr_epi64(0, 0, 0, 1, 1, 1, 2, 2);
            let i1 = _mm512_setr_epi64(2, 3, 3, 3, 4, 4, 4, 5);
            let i2 = _mm512_setr_epi64(5, 5, 6, 6, 6, 7, 7, 7);
            let mut sum = zero;
            let mut comp = zero;
            let mut sig = zero;
            let mut flags = 0u8;
            let mut i = 0usize;
            while i + 8 <= n {
                let ww = _mm512_mul_pd(half, _mm512_loadu_pd(mp.add(i)));
                flags |= certavx::badv(ww);
                let ws = [
                    _mm512_permutexvar_pd(i0, ww),
                    _mm512_permutexvar_pd(i1, ww),
                    _mm512_permutexvar_pd(i2, ww),
                ];
                let vs = [
                    _mm512_loadu_pd(vp.add(3 * i)),
                    _mm512_loadu_pd(vp.add(3 * i + 8)),
                    _mm512_loadu_pd(vp.add(3 * i + 16)),
                ];
                for k in 0..3 {
                    let w = ws[k];
                    let u = vs[k];
                    let hi = _mm512_mul_pd(w, u);
                    let lo = _mm512_fmsub_pd(w, u, hi);
                    let h1 = _mm512_mul_pd(hi, u);
                    let l1 = _mm512_fmsub_pd(hi, u, h1);
                    flags |= certavx::badv(u) | certavx::badv(hi) | certavx::badv(lo);
                    certavx::push(&mut sum, &mut comp, &mut sig, &mut flags, h1);
                    if _mm512_cmp_pd_mask::<_CMP_NEQ_UQ>(l1, zero) != 0 {
                        certavx::push(&mut sum, &mut comp, &mut sig, &mut flags, l1);
                    }
                    if _mm512_cmp_pd_mask::<_CMP_NEQ_UQ>(lo, zero) != 0 {
                        let h2 = _mm512_mul_pd(lo, u);
                        let l2 = _mm512_fmsub_pd(lo, u, h2);
                        certavx::push(&mut sum, &mut comp, &mut sig, &mut flags, h2);
                        if _mm512_cmp_pd_mask::<_CMP_NEQ_UQ>(l2, zero) != 0 {
                            certavx::push(&mut sum, &mut comp, &mut sig, &mut flags, l2);
                        }
                    }
                }
                i += 8;
            }
            if flags != 0 {
                return None;
            }
            let mut run = certavx::foldrun(sum, comp, sig);
            while i < n {
                let hm = 0.5 * m[i];
                for d in 0..3 {
                    run.prod3(hm, v[i][d], v[i][d]);
                }
                i += 1;
            }
            run.finish()
        }
    }

    #[target_feature(enable = "avx512f,avx512dq")]
    pub(super) unsafe fn exact_sum_dq(x: &[f64]) -> Option<f64> {
        unsafe {
            let n = x.len();
            let p = x.as_ptr();
            let zero = _mm512_setzero_pd();
            let mut s0 = zero;
            let mut c0 = zero;
            let mut g0 = zero;
            let mut s1 = zero;
            let mut c1 = zero;
            let mut g1 = zero;
            let mut flags = 0u8;
            let mut i = 0usize;
            while i + 16 <= n {
                let a0 = _mm512_loadu_pd(p.add(i));
                let a1 = _mm512_loadu_pd(p.add(i + 8));
                flags |= certavx::badv_dq(a0) | certavx::badv_dq(a1);
                certavx::push_dq(&mut s0, &mut c0, &mut g0, &mut flags, a0);
                certavx::push_dq(&mut s1, &mut c1, &mut g1, &mut flags, a1);
                i += 16;
            }
            while i + 8 <= n {
                let a0 = _mm512_loadu_pd(p.add(i));
                flags |= certavx::badv_dq(a0);
                certavx::push_dq(&mut s0, &mut c0, &mut g0, &mut flags, a0);
                i += 8;
            }
            if flags != 0 {
                return None;
            }
            let mut run = certavx::foldrun(s0, c0, g0);
            let mut sa = [0.0; 8];
            let mut ca = [0.0; 8];
            let mut ga = [0.0; 8];
            _mm512_storeu_pd(sa.as_mut_ptr(), s1);
            _mm512_storeu_pd(ca.as_mut_ptr(), c1);
            _mm512_storeu_pd(ga.as_mut_ptr(), g1);
            for k in 0..8 {
                run.inject(ga[k]);
                run.push(sa[k]);
                run.push(ca[k]);
            }
            while i < n {
                run.push(*p.add(i));
                i += 1;
            }
            run.finish()
        }
    }

    /// Fewer than eight atoms, their packed components in three lanes of
    /// eight: `0.5 m v v` splits exactly into four products, all pushed.
    #[target_feature(enable = "avx512f,avx512dq")]
    unsafe fn short_exact_kinetic_dq(m: &[f64], v: &[[f64; 3]], n: usize) -> Option<f64> {
        unsafe {
            let mut mass = [0.0f64; 24];
            let mut vel = [0.0f64; 24];
            for t in 0..n {
                let hm = 0.5 * m[t];
                for d in 0..3 {
                    mass[3 * t + d] = hm;
                    vel[3 * t + d] = v[t][d];
                }
            }
            let zero = _mm512_setzero_pd();
            let (mut sum, mut comp, mut sig, mut flags) = (zero, zero, zero, 0u8);
            for q in 0..(3 * n).div_ceil(8) {
                let a = _mm512_loadu_pd(mass.as_ptr().add(8 * q));
                let b = _mm512_loadu_pd(vel.as_ptr().add(8 * q));
                let hi = _mm512_mul_pd(a, b);
                let lo = _mm512_fmsub_pd(a, b, hi);
                let h1 = _mm512_mul_pd(hi, b);
                let l1 = _mm512_fmsub_pd(hi, b, h1);
                let h2 = _mm512_mul_pd(lo, b);
                let l2 = _mm512_fmsub_pd(lo, b, h2);
                flags |= certavx::badv_dq(a)
                    | certavx::badv_dq(b)
                    | certavx::badv_dq(hi)
                    | certavx::badv_dq(lo)
                    | certavx::badv_dq(h2)
                    | certavx::badv_dq(l2);
                for x in [h1, l1, h2, l2] {
                    certavx::push_dq(&mut sum, &mut comp, &mut sig, &mut flags, x);
                }
            }
            if flags != 0 {
                return None;
            }
            certavx::foldrun(sum, comp, sig).finish()
        }
    }

    #[target_feature(enable = "avx512f,avx512dq")]
    pub(super) unsafe fn exact_kinetic_dq(m: &[f64], v: &[[f64; 3]], n: usize) -> Option<f64> {
        unsafe {
            if n < 8 {
                return short_exact_kinetic_dq(m, v, n);
            }
            let vp = v.as_ptr() as *const f64;
            let mp = m.as_ptr();
            let zero = _mm512_setzero_pd();
            let half = _mm512_set1_pd(0.5);
            let i0 = _mm512_setr_epi64(0, 0, 0, 1, 1, 1, 2, 2);
            let i1 = _mm512_setr_epi64(2, 3, 3, 3, 4, 4, 4, 5);
            let i2 = _mm512_setr_epi64(5, 5, 6, 6, 6, 7, 7, 7);
            let mut sum = zero;
            let mut comp = zero;
            let mut sig = zero;
            let mut flags = 0u8;
            let mut i = 0usize;
            while i + 8 <= n {
                let ww = _mm512_mul_pd(half, _mm512_loadu_pd(mp.add(i)));
                flags |= certavx::badv_dq(ww);
                let ws = [
                    _mm512_permutexvar_pd(i0, ww),
                    _mm512_permutexvar_pd(i1, ww),
                    _mm512_permutexvar_pd(i2, ww),
                ];
                let vs = [
                    _mm512_loadu_pd(vp.add(3 * i)),
                    _mm512_loadu_pd(vp.add(3 * i + 8)),
                    _mm512_loadu_pd(vp.add(3 * i + 16)),
                ];
                for k in 0..3 {
                    let w = ws[k];
                    let u = vs[k];
                    let hi = _mm512_mul_pd(w, u);
                    let lo = _mm512_fmsub_pd(w, u, hi);
                    let h1 = _mm512_mul_pd(hi, u);
                    let l1 = _mm512_fmsub_pd(hi, u, h1);
                    flags |= certavx::badv_dq(u) | certavx::badv_dq(hi) | certavx::badv_dq(lo);
                    certavx::push_dq(&mut sum, &mut comp, &mut sig, &mut flags, h1);
                    if _mm512_cmp_pd_mask::<_CMP_NEQ_UQ>(l1, zero) != 0 {
                        certavx::push_dq(&mut sum, &mut comp, &mut sig, &mut flags, l1);
                    }
                    if _mm512_cmp_pd_mask::<_CMP_NEQ_UQ>(lo, zero) != 0 {
                        let h2 = _mm512_mul_pd(lo, u);
                        let l2 = _mm512_fmsub_pd(lo, u, h2);
                        certavx::push_dq(&mut sum, &mut comp, &mut sig, &mut flags, h2);
                        if _mm512_cmp_pd_mask::<_CMP_NEQ_UQ>(l2, zero) != 0 {
                            certavx::push_dq(&mut sum, &mut comp, &mut sig, &mut flags, l2);
                        }
                    }
                }
                i += 8;
            }
            if flags != 0 {
                return None;
            }
            let mut run = certavx::foldrun(sum, comp, sig);
            while i < n {
                let hm = 0.5 * m[i];
                for d in 0..3 {
                    run.prod3(hm, v[i][d], v[i][d]);
                }
                i += 1;
            }
            run.finish()
        }
    }

    #[target_feature(enable = "avx512f")]
    pub(super) unsafe fn exact_sqdist(a: &[[f64; 3]], b: &[[f64; 3]], n: usize) -> Option<f64> {
        unsafe {
            let ap = a.as_ptr() as *const f64;
            let bp = b.as_ptr() as *const f64;
            let m = 3 * n;
            if m < 8 {
                let mut run = certlane::Run::new();
                for t in 0..m {
                    let da = *ap.add(t);
                    let db = *bp.add(t);
                    let d = da - db;
                    run.prod(d, d);
                }
                return run.finish();
            }
            let mut sum = _mm512_setzero_pd();
            let mut comp = _mm512_setzero_pd();
            let mut sig = _mm512_setzero_pd();
            let mut flags = 0u8;
            let mut i = 0usize;
            while i + 8 <= m {
                let da = _mm512_loadu_pd(ap.add(i));
                let db = _mm512_loadu_pd(bp.add(i));
                let d = _mm512_sub_pd(da, db);
                let hi = _mm512_mul_pd(d, d);
                let lo = _mm512_fmsub_pd(d, d, hi);
                certavx::flag(da, &mut flags);
                certavx::flag(db, &mut flags);
                certavx::flag(d, &mut flags);
                certavx::push(&mut sum, &mut comp, &mut sig, &mut flags, hi);
                certavx::push(&mut sum, &mut comp, &mut sig, &mut flags, lo);
                i += 8;
            }
            if flags != 0 {
                return None;
            }
            let mut run = certavx::foldrun(sum, comp, sig);
            while i < m {
                let d = *ap.add(i) - *bp.add(i);
                run.prod(d, d);
                i += 1;
            }
            run.finish()
        }
    }

    #[target_feature(enable = "avx512f,avx512dq")]
    pub(super) unsafe fn exact_sqdist_dq(a: &[[f64; 3]], b: &[[f64; 3]], n: usize) -> Option<f64> {
        unsafe {
            let ap = a.as_ptr() as *const f64;
            let bp = b.as_ptr() as *const f64;
            let m = 3 * n;
            if m < 8 {
                let mut run = certlane::Run::new();
                for t in 0..m {
                    let da = *ap.add(t);
                    let db = *bp.add(t);
                    let d = da - db;
                    run.prod(d, d);
                }
                return run.finish();
            }
            let mut sum = _mm512_setzero_pd();
            let mut comp = _mm512_setzero_pd();
            let mut sig = _mm512_setzero_pd();
            let mut flags = 0u8;
            let mut i = 0usize;
            while i + 8 <= m {
                let da = _mm512_loadu_pd(ap.add(i));
                let db = _mm512_loadu_pd(bp.add(i));
                let d = _mm512_sub_pd(da, db);
                let hi = _mm512_mul_pd(d, d);
                let lo = _mm512_fmsub_pd(d, d, hi);
                flags |= certavx::badv_dq(da) | certavx::badv_dq(db) | certavx::badv_dq(d);
                certavx::push_dq(&mut sum, &mut comp, &mut sig, &mut flags, hi);
                certavx::push_dq(&mut sum, &mut comp, &mut sig, &mut flags, lo);
                i += 8;
            }
            if flags != 0 {
                return None;
            }
            let mut run = certavx::foldrun(sum, comp, sig);
            while i < m {
                let d = *ap.add(i) - *bp.add(i);
                run.prod(d, d);
                i += 1;
            }
            run.finish()
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `mobile = reference @ Q` holds exactly for the rotation `Q = Qn / 25` of the integer
    /// quaternion (1, 2, 2, 4) on multiples of 100, so the optimal `R` is `Q^T`, and the
    /// flat, elongated clouds leave a small gap between the top two Horn eigenvalues.
    #[test]
    fn kabsch_rotation_recovers_an_exact_rotation_of_thin_clouds() {
        let (a, b, c, d) = (1i64, 2i64, 2i64, 4i64);
        let qn = [
            [
                a * a + b * b - c * c - d * d,
                2 * (b * c - a * d),
                2 * (b * d + a * c),
            ],
            [
                2 * (b * c + a * d),
                a * a - b * b + c * c - d * d,
                2 * (c * d - a * b),
            ],
            [
                2 * (b * d - a * c),
                2 * (c * d + a * b),
                a * a - b * b - c * c + d * d,
            ],
        ];
        let mut s = 11u64;
        let mut r = move |k: i64| {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((s >> 33) % (2 * k as u64 + 1)) as i64 - k
        };
        let mut worst = 0.0f64;
        for &n in &[3usize, 4] {
            for _ in 0..400 {
                let pts: Vec<[i64; 3]> = (0..n)
                    .map(|_| [100 * r(10_000), 100 * r(1000), 100 * r(100)])
                    .collect();
                let refr: Vec<Row> = pts.iter().map(|p| p.map(|x| x as f64)).collect();
                let mob: Vec<Row> = pts
                    .iter()
                    .map(|p| {
                        let mut o = [0.0; 3];
                        for k in 0..3 {
                            o[k] = ((0..3).map(|l| p[l] * qn[l][k]).sum::<i64>() / 25) as f64;
                        }
                        o
                    })
                    .collect();
                let w = vec![1.0 / n as f64; n];
                let (ca, cb) = (frame_centroid(&refr, &w), frame_centroid(&mob, &w));
                let h = frame_centered_covariance(&refr, &mob, &w, ca, cb);
                if frame_singular_values(&h)[1] == 0.0 {
                    continue;
                }
                let rot = frame_kabsch_rotation(&h).rotation;
                for j in 0..3 {
                    for k in 0..3 {
                        worst = worst.max((rot[j][k] - qn[k][j] as f64 / 25.0).abs());
                    }
                }
            }
        }
        assert!(worst < 1e-10, "rotation error {worst:e}");
    }

    fn ulps_apart(a: f64, b: f64) -> u64 {
        (a.to_bits() as i64 - b.to_bits() as i64).unsigned_abs()
    }

    /// `1 + y^2 + y^2` rounds to 1 in every row when `y^2` is just under half an ulp of 1,
    /// so a squared speed that drops the rounding of its two additions loses about 2^-52
    /// of the total, near two ulps when the sum sits high in its binade.
    #[test]
    fn kinetic_keeps_the_rounding_of_the_squared_speed_past_16_rows() {
        let y = 2.0f64.powi(-53).sqrt() * (1.0 - 1e-6);
        let n = 62;
        let m = vec![1.0; n];
        let v = vec![[1.0, y, y]; n];
        let got = frame_kinetic(&m, &v);
        let want = frame_exact_kinetic(&m, &v);
        assert!(ulps_apart(got, want) <= 1, "got {got:e} want {want:e}");
    }

    #[test]
    fn kinetic_of_16_rows_is_within_one_ulp_of_the_rounded_sum() {
        let mut worst = 0;
        for seed in 1..3000u64 {
            let v = cloud(16, seed);
            let m: Vec<f64> = (0..16).map(|i| 1.0 + (i % 5) as f64 * 0.3).collect();
            worst = worst.max(ulps_apart(
                frame_kinetic(&m, &v),
                frame_exact_kinetic(&m, &v),
            ));
        }
        assert!(worst <= 1, "{worst} ulps");
    }

    fn cloud(n: usize, seed: u64) -> Vec<Row> {
        let mut s = seed;
        let mut r = || {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (s >> 11) as f64 / (1u64 << 53) as f64 * 10.0 - 5.0
        };
        (0..n).map(|_| [r(), r(), r()]).collect()
    }

    #[test]
    fn frame_mean_keeps_a_cancelled_term_and_an_infinity() {
        for n in 3..120 {
            let mut x = vec![0.0; n];
            x[0] = 1e16;
            x[1] = 1.0;
            x[n - 1] = -1e16;
            assert_eq!(frame_mean(&x), 1.0 / n as f64, "n={n}");
            x[n / 2] = f64::INFINITY;
            assert_eq!(frame_mean(&x), f64::INFINITY, "n={n}");
        }
    }

    #[test]
    fn frame_sum_keeps_the_cancelled_low_bits() {
        let x = [1e16, 1.0, 1.0, -1e16, 0.0, 0.0, 0.0, 0.0, 0.0];
        assert_eq!(frame_sum(&x), 2.0);
        let y = [1e16, 1.0, 1.0, 0.0];
        assert_eq!(frame_sum(&y), 1e16 + 2.0);
    }

    #[test]
    fn horn_rotation_recovers_a_known_rotation() {
        let a = cloud(40, 5);
        let (c, s) = (0.4f64.cos(), 0.4f64.sin());
        let b: Vec<Row> = a
            .iter()
            .map(|p| [c * p[0] - s * p[1], s * p[0] + c * p[1], p[2]])
            .collect();
        let w = vec![1.0 / 40.0; 40];
        let (rot, rmsd, _, _) = frame_kabsch(&a, &b, &w);
        assert!(rmsd < 1e-12, "{}", rmsd);
        let det = rot[0][0] * (rot[1][1] * rot[2][2] - rot[1][2] * rot[2][1])
            - rot[0][1] * (rot[1][0] * rot[2][2] - rot[1][2] * rot[2][0])
            + rot[0][2] * (rot[1][0] * rot[2][1] - rot[1][1] * rot[2][0]);
        assert!((det - 1.0).abs() < 1e-12);
    }

    #[test]
    fn frame_exact_reductions_round_the_exact_sum() {
        let r = cloud(40, 9);
        let w = vec![0.025; 40];
        let c = frame_exact_centroid(&r, &w);
        for d in 0..3 {
            let col: Vec<f64> = r.iter().map(|p| p[d]).collect();
            assert_eq!(c[d].to_bits(), crate::repro::repro_dot(&w, &col).to_bits());
        }
        let flat: Vec<f64> = r.iter().flatten().copied().collect();
        assert_eq!(
            frame_exact_sum(&flat).to_bits(),
            crate::repro::repro_sum(&flat).to_bits()
        );
    }

    #[test]
    fn frame_kernels_match_small_values() {
        let r = [[1.0, 2.0, 3.0]; 16];
        let w = [0.0625; 16];
        assert_eq!(frame_centroid(&r, &w), [1.0, 2.0, 3.0]);
        let h = frame_covariance(&r, &r, &w);
        assert_eq!(h[0][0], 1.0);
        assert_eq!(h[0][2], 3.0);
        assert_eq!(frame_sqdist(&r, &r), 0.0);
        assert_eq!(frame_kinetic(&[2.0; 16], &r), 224.0);
    }

    #[test]
    fn kinetic_compensates_squared_speed_residual() {
        // (1 + 2^-27)^2 = 1 + 2^-26 + 2^-54; uncompensated v*v drops the 2^-54 term.
        let eps = 2.0f64.powi(-27);
        let vx = 1.0 + eps;
        for &n in &[2usize, 4, 5, 8, 12, 16, 24, 33] {
            let m_pos = vec![2.0; n];
            let v_pos = vec![[vx, vx, vx]; n];
            let exact_pos = frame_exact_kinetic(&m_pos, &v_pos);
            let got_pos = frame_kinetic(&m_pos, &v_pos);
            let err_pos = (got_pos - exact_pos).abs();
            assert!(
                err_pos <= 2.0 * f64::EPSILON * exact_pos,
                "pos n={n}: got={got_pos:.17e} exact={exact_pos:.17e} err={err_pos:.3e}"
            );
            // Cancellation between +m*(1+2^-27)^2 and -m*1^2 isolates the 2^-54 square tail.
            let mut m_sgn = vec![0.0; n];
            let mut v_sgn = vec![[0.0; 3]; n];
            m_sgn[0] = 2.0;
            m_sgn[1] = -2.0;
            v_sgn[0] = [vx, 0.0, 0.0];
            v_sgn[1] = [1.0, 0.0, 0.0];
            let exact_sgn = frame_exact_kinetic(&m_sgn, &v_sgn);
            let got_sgn = frame_kinetic(&m_sgn, &v_sgn);
            assert!(
                (got_sgn - exact_sgn).abs() <= 4.0 * f64::EPSILON * exact_sgn.abs(),
                "signed n={n}: got={got_sgn:.17e} exact={exact_sgn:.17e}"
            );
        }
    }

    #[test]
    fn singular_values_rank1_axis_aligned_and_rotated_below_tol() {
        let axis = [[0.0, 0.0, 1.25], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]];
        let s_axis = frame_singular_values(&axis);
        assert!((s_axis[0] - 1.25).abs() < 1e-14);
        assert!(s_axis[1] <= 1e-12 * s_axis[0], "s_axis={s_axis:?}");
        let u = [1.3, -2.7, 0.9];
        let v = [-0.5, 1.8, 2.1];
        let mut rot = [[0.0; 3]; 3];
        for i in 0..3 {
            for j in 0..3 {
                rot[i][j] = u[i] * v[j];
            }
        }
        let s_rot = frame_singular_values(&rot);
        assert!(s_rot[1] <= 1e-12 * s_rot[0], "s_rot={s_rot:?}");
    }

    #[test]
    fn mean_and_sum_short_paths_match_sum2_and_edges() {
        for n in 0..=33usize {
            let x: Vec<f64> = (0..n)
                .map(|i| ((i as f64) * 1.13 + 0.5).sin() * 4.5)
                .collect();
            let s_got = frame_sum(&x);
            let s_ref = crate::repro::repro_sum(&x);
            if n == 0 {
                assert_eq!(s_got, 0.0);
                assert!(frame_mean(&x).is_nan());
                continue;
            }
            let scale = s_ref.abs().max(1.0);
            assert!(
                (s_got - s_ref).abs() <= 2.0 * f64::EPSILON * scale,
                "sum n={n}: got={s_got} ref={s_ref}"
            );
            let m_got = frame_mean(&x);
            let m_ref = s_ref / n as f64;
            assert!(
                (m_got - m_ref).abs() <= 2.0 * f64::EPSILON * m_ref.abs().max(1.0),
                "mean n={n}: got={m_got} ref={m_ref}"
            );
        }
        for &n in &[12usize, 24] {
            // Heavy cancellation must fall back to Sum2 and keep the low bits.
            let mut cancel = vec![0.0; n];
            cancel[0] = 1e16;
            cancel[1] = 1.0;
            cancel[n - 1] = -1e16;
            assert_eq!(frame_sum(&cancel), 1.0);
            assert_eq!(frame_mean(&cancel), 1.0 / n as f64);
            // NaN in every lane must propagate NaN.
            for lane in 0..n {
                let mut v = vec![1.0; n];
                v[lane] = f64::NAN;
                assert!(frame_sum(&v).is_nan(), "n={n} lane={lane}");
                assert!(frame_mean(&v).is_nan(), "n={n} lane={lane}");
            }
            // Non-finite inputs must bypass the fixed-point path and match Sum2.
            let mut inf_v = vec![1.0; n];
            inf_v[n / 2] = f64::INFINITY;
            assert!(!frame_sum(&inf_v).is_finite());
            assert_eq!(
                frame_sum(&inf_v).is_nan(),
                crate::eft::sum2(&inf_v).is_nan()
            );
            let neg0 = vec![-0.0; n];
            assert_eq!(
                frame_sum(&neg0).to_bits(),
                crate::eft::sum2(&neg0).to_bits()
            );
            // Subnormals and huge values.
            let sub = vec![1e-315; n];
            assert!((frame_mean(&sub) - 1e-315).abs() <= 1e-322);
        }
    }

    #[test]
    fn horn_closed_form_matches_identity_and_180_degree_rotations() {
        for &n in &[4usize, 8, 16] {
            let a = cloud(n, 17);
            let w = vec![1.0 / n as f64; n];
            let (rot_id, rmsd_id, _, _) = frame_kabsch(&a, &a, &w);
            assert!(rmsd_id < 1e-13, "id n={n} rmsd={rmsd_id}");
            for i in 0..3 {
                assert!((rot_id[i][i] - 1.0).abs() < 1e-12);
            }
            // 180 degree rotation about z: (x, y, z) -> (-x, -y, z).
            let b: Vec<Row> = a.iter().map(|p| [-p[0], -p[1], p[2]]).collect();
            let (rot_pi, rmsd_pi, _, _) = frame_kabsch(&a, &b, &w);
            assert!(rmsd_pi < 1e-12, "pi n={n} rmsd={rmsd_pi}");
            let det = rot_pi[0][0] * (rot_pi[1][1] * rot_pi[2][2] - rot_pi[1][2] * rot_pi[2][1])
                - rot_pi[0][1] * (rot_pi[1][0] * rot_pi[2][2] - rot_pi[1][2] * rot_pi[2][0])
                + rot_pi[0][2] * (rot_pi[1][0] * rot_pi[2][1] - rot_pi[1][1] * rot_pi[2][0]);
            assert!((det - 1.0).abs() < 1e-12);
        }
    }

    #[test]
    fn exact_frame_kernels_match_repro_across_short_and_long_lengths() {
        for &n in &[1usize, 3, 4, 7, 8, 12, 16, 24, 32, 33, 40] {
            let a = cloud(n, 21 + n as u64);
            let b = cloud(n, 91 + n as u64);
            let w: Vec<f64> = (0..n).map(|i| 1.0 + (i % 5) as f64 * 0.25).collect();
            let flat: Vec<f64> = a.iter().flatten().copied().collect();
            assert_eq!(
                frame_exact_sum(&flat).to_bits(),
                crate::repro::repro_sum(&flat).to_bits(),
                "exact_sum n={n}"
            );
            let mut acc_k = ReproAcc::new();
            for i in 0..n {
                for d in 0..3 {
                    let (hi, lo) = two_prod_fma(a[i][d], a[i][d]);
                    acc_k.add_prod(0.5 * w[i], hi);
                    acc_k.add_prod(0.5 * w[i], lo);
                }
            }
            assert_eq!(
                frame_exact_kinetic(&w, &a).to_bits(),
                acc_k.finalize().to_bits(),
                "exact_kinetic n={n}"
            );
            let cov = frame_exact_covariance(&a, &b, &w);
            for j in 0..3 {
                for k in 0..3 {
                    let mut acc = ReproAcc::new();
                    for i in 0..n {
                        let (hi, lo) = two_prod_fma(a[i][j], b[i][k]);
                        acc.add_prod(w[i], hi);
                        acc.add_prod(w[i], lo);
                    }
                    assert_eq!(
                        cov[j][k].to_bits(),
                        acc.finalize().to_bits(),
                        "exact_cov n={n} ({j},{k})"
                    );
                }
            }
            let mut acc_sq = ReproAcc::new();
            for i in 0..n {
                for d in 0..3 {
                    let diff = a[i][d] - b[i][d];
                    acc_sq.add_prod(diff, diff);
                }
            }
            assert_eq!(
                frame_exact_sqdist(&a, &b).to_bits(),
                acc_sq.finalize().to_bits(),
                "exact_sqdist n={n}"
            );
        }
    }

    #[test]
    fn frame_covariance_keeps_cancelled_terms_at_every_length() {
        for n in 3..=40 {
            let mut a = vec![[0.0; 3]; n];
            a[0] = [1e17; 3];
            a[n / 2] = [-1e17; 3];
            a[n - 1] = [1.0, 2.0, 3.0];
            let h = frame_covariance(&a, &vec![[1.0; 3]; n], &vec![1.0; n]);
            for (j, row) in h.iter().enumerate() {
                assert_eq!(*row, [(j + 1) as f64; 3], "n = {n}");
            }
        }
    }

    #[test]
    fn short_centroid_and_covariance_stay_within_the_dot2_bound() {
        for n in 1..=40 {
            let a = cloud(n, 30 + n as u64);
            let b = cloud(n, 70 + n as u64);
            let w: Vec<f64> = (0..n).map(|i| 0.5 + i as f64 * 0.01).collect();
            let h = frame_covariance(&a, &b, &w);
            let x = frame_exact_covariance(&a, &b, &w);
            for j in 0..3 {
                for k in 0..3 {
                    let abs: f64 = (0..n).map(|i| (w[i] * a[i][j] * b[i][k]).abs()).sum();
                    let tol = x[j][k].abs() * f64::EPSILON + abs * 1e-28;
                    assert!((h[j][k] - x[j][k]).abs() <= tol, "n = {n} ({j}, {k})");
                }
            }
            let c = frame_centroid(&a, &w);
            let xc = frame_exact_centroid(&a, &w);
            for d in 0..3 {
                let abs: f64 = (0..n).map(|i| (w[i] * a[i][d]).abs()).sum();
                let tol = xc[d].abs() * f64::EPSILON + abs * 1e-28;
                assert!((c[d] - xc[d]).abs() <= tol, "n = {n} centroid {d}");
            }
        }
    }

    /// Below eight atoms the packed accumulator stores the exact sum, so it
    /// matches the tiled accumulator bit for bit, also across binades and
    /// where a term underflows.
    #[test]
    fn short_exact_kinetic_stores_the_bits_of_the_tiled_sum() {
        let mut s = 7u64;
        let mut r = move || {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            s
        };
        for case in 0..20_000 {
            let n = 1 + case % 7;
            let spread = [4, 60, 400][case % 3];
            let mut x = || {
                let u = r();
                let e = (u % spread) as i32 - (spread / 2) as i32;
                let f = 1.0 + (u >> 11) as f64 / (1u64 << 53) as f64;
                let f = if u & 1 == 0 { -f } else { f };
                f * 2.0f64.powi(e)
            };
            let v: Vec<Row> = (0..n).map(|_| [x(), x(), x()]).collect();
            let m: Vec<f64> = (0..n).map(|_| x().abs()).collect();
            let got = frame_exact_kinetic(&m, &v);
            let want = exact_kinetic_by_acc(&m, &v, n);
            assert_eq!(got.to_bits(), want.to_bits(), "n = {n} case {case}");
        }
    }
}
