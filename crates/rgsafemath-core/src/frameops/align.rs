// MIT License
// Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>

//! Kabsch alignment from the covariance of two frames, and the spectrum of that fit.

use crate::siam::{acos_certified, frexp_exp, ldexp_f64, sqrt_f64};
use crate::special::cospi_certified;

pub(super) mod spectrum;

/// `h` over a power of two that leaves its largest magnitude between 1/2 and 1, and the
/// exponent of that power. Nothing if an entry is not finite.
fn scaled(h: &[[f64; 3]; 3]) -> Option<([[f64; 3]; 3], i32)> {
    let mut largest = 0.0f64;
    for x in h.as_flattened() {
        if !x.is_finite() {
            return None;
        }
        largest = largest.max(x.abs());
    }
    let exponent = frexp_exp(largest);
    let h = h.map(|row| row.map(|x| ldexp_f64(x, -exponent)));
    Some((h, exponent))
}

/// Horn's symmetric 4x4 matrix, whose largest eigenvector is the quaternion of the best
/// rotation (J. Opt. Soc. Am. A 4, 1987).
fn horn_matrix(h: &[[f64; 3]; 3]) -> [[f64; 4]; 4] {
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

/// `q` over its length, with a first element that is not negative.
#[inline(always)]
fn unit_quaternion(mut q: [f64; 4], square: f64) -> [f64; 4] {
    let inv = 1.0 / sqrt_f64(square);
    for x in q.iter_mut() {
        *x *= inv;
    }
    if q[0] < 0.0 {
        for x in q.iter_mut() {
            *x = -*x;
        }
    }
    q
}

/// The largest residual element that rounding alone can give an eigenpair of `K`, whose
/// absolute row sums are at most `bound`.
///
/// Let `u` be half of `EPSILON` and `(λ, q)` an exact pair with `|q| = 1`. `|λ|` is at most
/// `bound` too. Storing `q` and `λ` in binary64 moves an element of `K q - λ q` by at most
/// `3 u bound`: one part each from `K` times the error of `q`, `λ` times that error, and the
/// error of `λ`. In the evaluation a product of `K q` passes through at most five roundings
/// and `λ q` through two, which adds at most `7 u bound`. The sum is `10 u bound`.
///
/// A pair above this limit has an error of its own. For a pair within it the exact residual
/// is at most `17 u bound` in each element, `34 u bound` in length. The pair is then the exact
/// one of a symmetric matrix that is no farther from `K` than this length.
fn residual_limit(bound: f64) -> f64 {
    5.0 * f64::EPSILON * bound
}

/// How far above an eigenpair within [`residual_limit`] no other eigenvalue may lie.
///
/// With `u` as there, such a pair is at most `34 u bound` from some eigenvalue. The matrix
/// `S = shift I - K` in [`none_above`] has elements of at most `2 bound`, and forming it moves an
/// eigenvalue by at most `3 u bound`. If all its pivots are positive, no sum of terms
/// `l d l` is larger than `2 bound` either. Each term passes through at most five roundings, so
/// the elimination is exact for a matrix with elements within `10 u bound` of those of `S`. That
/// moves an eigenvalue by at most `40 u bound`. The sum of the three is `77 u bound`, and the
/// limit has three more for terms of second order.
///
/// A shift by this limit thus keeps every pivot of the largest pair positive. Positive pivots in
/// turn leave no eigenvalue more than `123 u bound` above the pair.
fn separation_limit(bound: f64) -> f64 {
    40.0 * f64::EPSILON * bound
}

/// Whether no eigenvalue of `k` is above `lam` by more than [`separation_limit`] and rounding.
///
/// By Sylvester's law of inertia, that is so if elimination of `shift I - K` leaves four positive
/// pivots. A NaN fails.
#[inline(always)]
fn none_above(k: &[[f64; 4]; 4], lam: f64, bound: f64) -> bool {
    let shift = lam + separation_limit(bound);
    let d0 = shift - k[0][0];
    let (s10, s20, s30) = (-k[1][0], -k[2][0], -k[3][0]);
    let r0 = 1.0 / d0;
    let (l10, l20, l30) = (s10 * r0, s20 * r0, s30 * r0);
    let d1 = (shift - k[1][1]) - l10 * s10;
    let s21 = -k[2][1] - l20 * s10;
    let s31 = -k[3][1] - l30 * s10;
    let r1 = 1.0 / d1;
    let (l21, l31) = (s21 * r1, s31 * r1);
    let d2 = (shift - k[2][2]) - l20 * s20 - l21 * s21;
    let s32 = -k[3][2] - l30 * s20 - l31 * s21;
    let d3 = (shift - k[3][3]) - l30 * s30 - l31 * s31 - s32 / d2 * s32;
    (d0 > 0.0) & (d1 > 0.0) & (d2 > 0.0) & (d3 > 0.0)
}

/// Largest eigenpair of a symmetric matrix by cyclic Jacobi rotations. The gaps between the
/// eigenvalues have no effect on its error. `bound` is at least every absolute row sum.
#[allow(clippy::needless_range_loop)]
fn largest_eigenpair_jacobi(k: &[[f64; 4]; 4], bound: f64) -> (f64, [f64; 4]) {
    let mut a = *k;
    let mut v = [[0.0; 4]; 4];
    for (i, row) in v.iter_mut().enumerate() {
        row[i] = 1.0;
    }
    // An element this small moves no eigenvalue by more than the last bit of `bound`.
    let small = 0.5 * f64::EPSILON * bound;
    // Six sweeps are enough in practice.
    for _ in 0..32 {
        let mut turned = false;
        for p in 0..3 {
            for q in (p + 1)..4 {
                let off = a[p][q];
                if off.abs() <= small {
                    continue;
                }
                turned = true;
                let gap = a[q][q] - a[p][p];
                let twice = 2.0 * off;
                let size = sqrt_f64(gap * gap + twice * twice);
                let t = twice / (gap + if gap < 0.0 { -size } else { size });
                let c = 1.0 / sqrt_f64(1.0 + t * t);
                let s = t * c;
                a[p][p] -= t * off;
                a[q][q] += t * off;
                a[p][q] = 0.0;
                a[q][p] = 0.0;
                for r in 0..4 {
                    if r != p && r != q {
                        let (rp, rq) = (a[r][p], a[r][q]);
                        a[r][p] = c * rp - s * rq;
                        a[r][q] = s * rp + c * rq;
                        a[p][r] = a[r][p];
                        a[q][r] = a[r][q];
                    }
                    let (vp, vq) = (v[p][r], v[q][r]);
                    v[p][r] = c * vp - s * vq;
                    v[q][r] = s * vp + c * vq;
                }
            }
        }
        if !turned {
            break;
        }
    }
    let mut top = 0;
    for i in 1..4 {
        if a[i][i] > a[top][top] {
            top = i;
        }
    }
    let q = v[top];
    let square = q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3];
    (a[top][top], unit_quaternion(q, square))
}

/// Largest eigenpair of Horn's matrix `k`, for a covariance with the squared Frobenius norm
/// `h_frob2` and the determinant `det_h`.
///
/// Uses the closed-form characteristic polynomial of Horn's traceless
/// key matrix (Theobald, Acta Cryst. A 2005) and Newton iteration for its
/// largest root, then recovers the eigenvector from the symmetric 4x4
/// adjugate of `K - λI`. Both steps lose digits as the largest eigenvalue nears the next one.
/// With a determinant that is not negative the two are `2 (s2 + s3)` apart, where `s2` and
/// `s3` are the two smaller singular values of the covariance.
#[inline(always)]
fn separate_eigenpair(k: &[[f64; 4]; 4], h_frob2: f64, det_h: f64) -> (f64, [f64; 4], f64) {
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
    for row4 in k {
        let row = row4[0].abs() + row4[1].abs() + row4[2].abs() + row4[3].abs();
        bound = bound.max(row);
    }
    // The trace of K is zero and the squares of its eigenvalues add up to 4 |H|^2, so the largest
    // one is at most sqrt(3) |H|. The margin covers the rounding of this bound. Newton steps
    // from above the largest root go down to it.
    let mut lam = bound.min(sqrt_f64(3.0 * h_frob2) * (1.0 + 4.0 * f64::EPSILON));
    let tol = 4e-16 * bound.max(1e-300);
    for _ in 0..40 {
        let x2 = lam * lam;
        let p = (x2 + c1) * x2 + c2 * lam + c3;
        let d = (4.0 * x2 + 2.0 * c1) * lam + c2;
        // Above the largest root the slope is positive. Next to a double root rounding can make it
        // negative, and a step would then lead to a smaller eigenvalue.
        if d <= 0.0 || !d.is_finite() {
            break;
        }
        let step = p / d;
        lam -= step;
        if step.abs() <= tol {
            break;
        }
    }
    // Null vector of symmetric M = K - λI: column of adj(M) with largest norm.
    let mut m = *k;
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
        return (lam, [1.0, 0.0, 0.0, 0.0], bound);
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
    (lam, unit_quaternion(best, best_n), bound)
}

#[inline(always)]
fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline(always)]
fn cross3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

#[inline(always)]
fn unit3(a: [f64; 3]) -> [f64; 3] {
    let inv = 1.0 / sqrt_f64(dot3(a, a));
    a.map(|x| x * inv)
}

/// Least eigenvalue of a symmetric 3x3 matrix less a third of its trace, with that third and
/// the unit eigenvector. The trace is above zero.
///
/// One end of the spectrum is always far from the middle, and the sign of the determinant of
/// the traceless part says which. That pair comes from the cubic and a cross product. If it is
/// the upper end, the plane normal to its vector holds the least pair, and one rotation in the
/// plane finds it. Close eigenvalues thus have no effect on the error.
#[inline(always)]
fn least_eigenpair3(p: &[[f64; 3]; 3]) -> (f64, f64, [f64; 3]) {
    let mean = (p[0][0] + p[1][1] + p[2][2]) / 3.0;
    let (x, y, z) = (p[0][0] - mean, p[1][1] - mean, p[2][2] - mean);
    let (xy, xz, yz) = (p[0][1], p[0][2], p[1][2]);
    let square = (x * x + y * y + z * z + 2.0 * (xy * xy + xz * xz + yz * yz)) / 6.0;
    // The eigenvalues differ by far less than the rounding of `p`. Every axis will do.
    let least = f64::EPSILON * f64::EPSILON * mean;
    if square <= least * least {
        return (0.0, mean, [0.0, 0.0, 1.0]);
    }
    let size = sqrt_f64(square);
    let det = x * (y * z - yz * yz) - xy * (xy * z - yz * xz) + xz * (xy * yz - y * xz);
    let ratio = (0.5 * det.abs() / (square * size)).min(1.0);
    // The largest root of r^3 - 3 r - 2 ratio lies between sqrt(3) and 2. The chord between
    // these ends is within 0.014 of it, and three Newton steps bring that below the last bit.
    let mut root = 1.732_050_807_568_877_2 + 0.267_949_192_431_122_8 * ratio;
    for _ in 0..3 {
        let r2 = root * root;
        root = (2.0 * r2 * root + 2.0 * ratio) / (3.0 * r2 - 3.0);
    }
    let end = if det < 0.0 { -root * size } else { root * size };
    let rows = [[x - end, xy, xz], [xy, y - end, yz], [xz, yz, z - end]];
    let mut normal = cross3(rows[0], rows[1]);
    for other in [cross3(rows[0], rows[2]), cross3(rows[1], rows[2])] {
        if dot3(other, other) > dot3(normal, normal) {
            normal = other;
        }
    }
    let normal = unit3(normal);
    if det < 0.0 {
        return (end, mean, normal);
    }
    let across = if normal[0].abs() < 0.6 {
        [0.0, -normal[2], normal[1]]
    } else {
        [normal[2], 0.0, -normal[0]]
    };
    let a = unit3(across);
    let b = cross3(normal, a);
    let image = |v: [f64; 3]| {
        [
            x * v[0] + xy * v[1] + xz * v[2],
            xy * v[0] + y * v[1] + yz * v[2],
            xz * v[0] + yz * v[1] + z * v[2],
        ]
    };
    let (da, db) = (image(a), image(b));
    let (aa, ab, bb) = (dot3(a, da), dot3(a, db), dot3(b, db));
    let (low, u, v) = if aa <= bb { (aa, a, b) } else { (bb, b, a) };
    let gap = (bb - aa).abs();
    let reach = gap + sqrt_f64(gap * gap + 4.0 * ab * ab);
    let t = if reach > 0.0 { 2.0 * ab / reach } else { 0.0 };
    let axis = [u[0] - t * v[0], u[1] - t * v[1], u[2] - t * v[2]];
    (low - t * ab, mean, unit3(axis))
}

/// Largest eigenpair of Horn's matrix for a covariance `h` with a negative determinant, and a
/// bound on the row sums of the matrix.
///
/// Let `R` be the best rotation for `-h`. `P = -h R` is symmetric with no negative eigenvalue. The
/// best rotation for `h` is `R` times a half turn about the eigenvector of the least eigenvalue
/// of `P`, and the trace is that of `P` less twice this eigenvalue. The largest eigenvalues of
/// Horn's matrix for `h` are close or equal if `h` comes from a mirror image, but those for
/// `-h` are not.
#[inline(always)]
fn mirror_eigenpair(h: &[[f64; 3]; 3], h_frob2: f64, det_h: f64) -> (f64, [f64; 4], f64) {
    let negative = horn_matrix(&h.map(|row| row.map(|x| -x)));
    let (_, q, bound) = separate_eigenpair(&negative, h_frob2, -det_h);
    let r = quaternion_rotation(q);
    let mut p = [[0.0f64; 3]; 3];
    for (out, row) in p.iter_mut().zip(h) {
        for (j, sum) in out.iter_mut().enumerate() {
            *sum = -(row[0] * r[0][j] + row[1] * r[1][j] + row[2] * r[2][j]);
        }
    }
    for (i, j) in [(0, 1), (0, 2), (1, 2)] {
        p[i][j] = 0.5 * (p[i][j] + p[j][i]);
    }
    let (least, mean, n) = least_eigenpair3(&p);
    let turn = [q[1], q[2], q[3]];
    let side = cross3(turn, n);
    let product = [
        -dot3(turn, n),
        q[0] * n[0] + side[0],
        q[0] * n[1] + side[1],
        q[0] * n[2] + side[2],
    ];
    let square = product[0] * product[0]
        + product[1] * product[1]
        + product[2] * product[2]
        + product[3] * product[3];
    (mean - 2.0 * least, unit_quaternion(product, square), bound)
}

/// The fit of the largest eigenpair, with its quaternion. The rotation is formed next to the
/// quaternion, because a caller that reads the quaternion back from memory waits for the stores.
#[inline(always)]
fn fit_of(lambda: f64, q: [f64; 4]) -> (FrameAlign, [f64; 4]) {
    let rotation = quaternion_rotation(q);
    (FrameAlign { rotation, lambda }, q)
}

#[cold]
#[inline(never)]
fn jacobi_fit(k: &[[f64; 4]; 4], bound: f64) -> (FrameAlign, [f64; 4]) {
    let (lam, q) = largest_eigenpair_jacobi(k, bound);
    fit_of(lam, q)
}

/// Whether the trace and the norm alone make an eigenpair within [`residual_limit`] the largest
/// one of Horn's matrix, for a covariance with the squared Frobenius norm `h_frob2`.
///
/// The four eigenvalues add up to zero and their squares to `4 |H|^2`. Let `a` be positive and
/// `b` above it. The other two add up to `-(a + b)`, so their squares add up to at least
/// `(a + b)^2 / 2`, and all four to more than `4 a^2`. An eigenvalue `a` whose square is above
/// `|H|^2` is thus the largest. With a determinant that is not negative the largest one always
/// has such a square.
///
/// With `u` as in [`residual_limit`], and `|H|` at most `bound`, forming `K` moves an eigenvalue
/// by at most `8 u bound`, so an exact one is within `42 u bound` of `lam`. That moves the square
/// by `84 u bound^2`, and the two squares here are off by `10 u bound^2`. The margin has six more
/// for terms of second order.
#[inline(always)]
fn above_the_middle(lam: f64, h_frob2: f64, bound: f64) -> bool {
    lam > 0.0 && lam * lam > h_frob2 + 50.0 * f64::EPSILON * bound * bound
}

/// Whether `(lam, q)` is the largest eigenpair of Horn's matrix `k`: its residual is within
/// [`residual_limit`], and no eigenvalue is above it. A smaller eigenpair has a small residual
/// too. A value that is not finite fails.
#[inline(always)]
fn is_largest_eigenpair(
    k: &[[f64; 4]; 4],
    lam: f64,
    q: [f64; 4],
    bound: f64,
    h_frob2: f64,
) -> bool {
    // K is symmetric, so its rows serve as its columns.
    let mut left = [0.0f64; 4];
    for (column, x) in k.iter().zip(q) {
        for (sum, element) in left.iter_mut().zip(column) {
            *sum += element * x;
        }
    }
    let limit = residual_limit(bound);
    let mut within = lam.is_finite();
    for (image, x) in left.iter().zip(q) {
        within &= (image - lam * x).abs() <= limit;
    }
    within && (above_the_middle(lam, h_frob2, bound) || none_above(k, lam, bound))
}

/// Apart from [`horn_fit`], so that the usual fit stays small.
#[inline(never)]
fn mirror_fit(h: &[[f64; 3]; 3], h_frob2: f64, det_h: f64) -> (FrameAlign, [f64; 4]) {
    let (lam, q, bound) = mirror_eigenpair(h, h_frob2, det_h);
    let k = horn_matrix(h);
    if is_largest_eigenpair(&k, lam, q, bound, h_frob2) {
        fit_of(lam, q)
    } else {
        jacobi_fit(&k, bound)
    }
}

/// The rotation from the largest eigenpair of Horn's matrix, and the quaternion.
///
/// The closed forms lose digits only if the two smaller singular values of `h` are both small,
/// as for a line of points. Jacobi rotations solve the matrix if the pair fails
/// [`is_largest_eigenpair`].
#[inline(always)]
fn horn_fit(h: &[[f64; 3]; 3]) -> (FrameAlign, [f64; 4]) {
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
    // Three equal singular values give the largest determinant, |H|^3 / sqrt(27). Above half of
    // it a negative determinant most likely comes from a mirror image, for which the direct fit
    // is slow and often fails its check. This choice has an effect on the time only.
    if det_h < 0.0 && 108.0 * det_h * det_h > h_frob2 * h_frob2 * h_frob2 {
        return mirror_fit(h, h_frob2, det_h);
    }
    let (lam, q, bound) = separate_eigenpair(&k, h_frob2, det_h);
    if is_largest_eigenpair(&k, lam, q, bound, h_frob2) {
        fit_of(lam, q)
    } else if det_h < 0.0 {
        mirror_fit(h, h_frob2, det_h)
    } else {
        jacobi_fit(&k, bound)
    }
}

/// Rotation matrix of a unit quaternion, row form `p @ R`.
fn quaternion_rotation(q: [f64; 4]) -> [[f64; 3]; 3] {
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

/// The rotation that aligns two frames.
#[derive(Clone, Debug, PartialEq)]
pub struct FrameAlign {
    /// The rotation `R` in row form: a row `r` turns into `r R`.
    pub rotation: [[f64; 3]; 3],
    /// The largest eigenvalue of Horn's matrix, which is `trace(H R)`.
    pub lambda: f64,
}

/// The proper rotation `R` that brings the rows `b_i R` closest to the rows `a_i`, from the
/// covariance `H[j][k] = sum_i w_i a_i[j] b_i[k]` of the centered frames.
///
/// The rotation does not depend on the scale of `H`. A zero matrix gives the identity, and an
/// entry that is not finite makes the result NaN.
#[must_use]
pub fn frame_kabsch_rotation(h: &[[f64; 3]; 3]) -> FrameAlign {
    // The method takes entries to their twelfth power.
    const SMALLEST: f64 = f64::from_bits((1023 - 140) << 52);
    const LARGEST: f64 = f64::from_bits((1023 + 140) << 52);
    let mut squares = 0.0;
    for x in h.as_flattened() {
        squares += x * x;
    }
    if (SMALLEST..=LARGEST).contains(&squares) {
        align(h)
    } else {
        align_scaled(h)
    }
}

fn align(h: &[[f64; 3]; 3]) -> FrameAlign {
    horn_fit(h).0
}

#[cold]
#[inline(never)]
fn align_scaled(h: &[[f64; 3]; 3]) -> FrameAlign {
    let Some((h, exponent)) = scaled(h) else {
        return FrameAlign {
            rotation: [[f64::NAN; 3]; 3],
            lambda: f64::NAN,
        };
    };
    let FrameAlign { rotation, lambda } = align(&h);
    FrameAlign {
        rotation,
        lambda: ldexp_f64(lambda, exponent),
    }
}

/// Singular values of a 3x3 matrix in descending order. The error of each one is a few units
/// in the last place of the largest. An entry that is not finite makes all of them NaN.
#[must_use]
#[allow(clippy::needless_range_loop)]
pub fn frame_singular_values(h: &[[f64; 3]; 3]) -> [f64; 3] {
    let Some((a, exponent)) = scaled(h) else {
        return [f64::NAN; 3];
    };
    let mut g = [[0.0; 3]; 3];
    for (i, row) in g.iter_mut().enumerate() {
        for (j, slot) in row.iter_mut().enumerate() {
            *slot = a[0][i] * a[0][j] + a[1][i] * a[1][j] + a[2][i] * a[2][j];
        }
    }
    // Largest eigenvalue of G = A^T A via the symmetric 3x3 cubic.
    let p1 = g[0][1] * g[0][1] + g[0][2] * g[0][2] + g[1][2] * g[1][2];
    let q = (g[0][0] + g[1][1] + g[2][2]) / 3.0;
    let p2 = (g[0][0] - q) * (g[0][0] - q)
        + (g[1][1] - q) * (g[1][1] - q)
        + (g[2][2] - q) * (g[2][2] - q)
        + 2.0 * p1;
    let p = sqrt_f64((p2 / 6.0).max(0.0));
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
        // cos(acos(r) / 3)
        let cosine = if r <= -1.0 {
            0.5
        } else if r >= 1.0 {
            1.0
        } else {
            cospi_certified(acos_certified(r) / (3.0 * core::f64::consts::PI))
        };
        q + 2.0 * p * cosine
    } else {
        g[0][0].max(g[1][1]).max(g[2][2])
    };
    let s0 = sqrt_f64(e1.max(0.0));
    if s0 == 0.0 {
        return [0.0, 0.0, 0.0];
    }
    // The other two come from the 2x2 cofactors and the determinant of A. The square root of a
    // small eigenvalue of G would be off by sqrt(eps) * s0 instead of eps * s0.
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
    let disc = sqrt_f64((s12_sum * s12_sum - 4.0 * prod_sq).max(0.0));
    let s1 = sqrt_f64((0.5 * (s12_sum + disc)).max(0.0)).min(s0);
    let s2 = if s1 > 0.0 {
        (det_a / (s0 * s1)).min(s1)
    } else {
        0.0
    };
    [s0, s1, s2].map(|s| ldexp_f64(s, exponent))
}

#[cfg(test)]
mod tests {
    use super::super::*;
    use crate::special::sincospi_certified;
    use alloc::vec;
    use alloc::vec::Vec;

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

    fn det(r: &[[f64; 3]; 3]) -> f64 {
        r[0][0] * (r[1][1] * r[2][2] - r[1][2] * r[2][1])
            - r[0][1] * (r[1][0] * r[2][2] - r[1][2] * r[2][0])
            + r[0][2] * (r[1][0] * r[2][1] - r[1][1] * r[2][0])
    }

    /// The rotation that aligns `b` with `a`, and the distance that is left.
    fn superpose(a: &[Row], b: &[Row]) -> ([[f64; 3]; 3], f64) {
        let w = vec![1.0 / a.len() as f64; a.len()];
        let (ca, cb) = (frame_centroid(a, &w), frame_centroid(b, &w));
        let h = frame_centered_covariance(a, b, &w, ca, cb);
        let rotation = frame_kabsch_rotation(&h).rotation;
        let mut moved = vec![[0.0; 3]; a.len()];
        frame_rotate(b, &rotation, cb, ca, &mut moved);
        (rotation, frame_rmsd(&moved, a))
    }

    /// `mobile = reference @ Q` holds exactly for the rotation `Q = Qn / 25` of the integer
    /// quaternion (1, 2, 2, 4) on multiples of 100, so the optimal `R` is `Q^T`, and the
    /// flat, elongated clouds leave a small gap between the top two Horn eigenvalues.
    #[test]
    #[allow(clippy::needless_range_loop)]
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

    #[test]
    fn a_known_rotation_is_recovered() {
        let a = cloud(40, 5);
        let (s, c) = sincospi_certified(0.4 / core::f64::consts::PI);
        let b: Vec<Row> = a
            .iter()
            .map(|p| [c * p[0] - s * p[1], s * p[0] + c * p[1], p[2]])
            .collect();
        let (rotation, rmsd) = superpose(&a, &b);
        assert!(rmsd < 1e-12, "{rmsd}");
        assert!((det(&rotation) - 1.0).abs() < 1e-12);
    }

    #[test]
    fn the_identity_and_half_turns_are_recovered() {
        for n in [4, 8, 16] {
            let a = cloud(n, 17);
            let (rotation, rmsd) = superpose(&a, &a);
            assert!(rmsd < 1e-13, "n={n} rmsd={rmsd}");
            for (i, row) in rotation.iter().enumerate() {
                assert!((row[i] - 1.0).abs() < 1e-12);
            }
            // A half turn about z: (x, y, z) -> (-x, -y, z).
            let b: Vec<Row> = a.iter().map(|p| [-p[0], -p[1], p[2]]).collect();
            let (rotation, rmsd) = superpose(&a, &b);
            assert!(rmsd < 1e-12, "n={n} rmsd={rmsd}");
            assert!((det(&rotation) - 1.0).abs() < 1e-12);
        }
    }

    #[test]
    fn small_singular_values_of_a_rank_one_matrix_stay_small() {
        let axis = [[0.0, 0.0, 1.25], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]];
        let s = frame_singular_values(&axis);
        assert!((s[0] - 1.25).abs() < 1e-14);
        assert!(s[1] <= 1e-12 * s[0], "{s:?}");
        let (u, v) = ([1.3, -2.7, 0.9], [-0.5, 1.8, 2.1]);
        let s = frame_singular_values(&u.map(|u| v.map(|v| u * v)));
        assert!(s[1] <= 1e-12 * s[0], "{s:?}");
    }

    #[test]
    fn singular_values_give_the_norm_and_the_determinant() {
        for seed in 0..500 {
            let h: [Row; 3] = cloud(3, seed).try_into().unwrap();
            let s = frame_singular_values(&h);
            assert!(s[0] >= s[1] && s[1] >= s[2] && s[2] >= 0.0);
            let square: f64 = h.as_flattened().iter().map(|x| x * x).sum();
            let sum = s[0] * s[0] + s[1] * s[1] + s[2] * s[2];
            assert!((sum - square).abs() <= 1e-14 * square, "{seed}");
            let volume = s[0] * s[1] * s[2];
            assert!(
                (volume - det(&h).abs()).abs() <= 1e-14 * s[0].powi(3),
                "{seed}"
            );
        }
    }

    /// The covariance of a frame in metres is `10^20` times smaller than in angstroms.
    #[test]
    fn neither_result_depends_on_the_scale() {
        for seed in 0..50 {
            let h: [Row; 3] = cloud(3, seed).try_into().unwrap();
            let (one, values) = (frame_kabsch_rotation(&h), frame_singular_values(&h));
            for exponent in (-1000..=1000).step_by(40) {
                let scale = |x: f64| ldexp_f64(x, exponent);
                let scaled = h.map(|row| row.map(scale));
                let got = frame_kabsch_rotation(&scaled);
                assert_eq!(got.rotation, one.rotation, "2^{exponent}");
                assert_eq!(got.lambda, scale(one.lambda), "2^{exponent}");
                assert_eq!(frame_singular_values(&scaled), values.map(scale));
            }
        }
    }

    #[test]
    fn a_zero_matrix_gives_the_identity_and_a_nan_gives_nans() {
        let identity = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
        let zero = frame_kabsch_rotation(&[[0.0; 3]; 3]);
        assert_eq!((zero.rotation, zero.lambda), (identity, 0.0));
        assert_eq!(frame_singular_values(&[[0.0; 3]; 3]), [0.0; 3]);
        for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            for entry in 0..9 {
                let mut h = identity;
                h[entry / 3][entry % 3] = bad;
                let FrameAlign { rotation, lambda } = frame_kabsch_rotation(&h);
                assert!(rotation.as_flattened().iter().all(|x| x.is_nan()));
                assert!(lambda.is_nan());
                assert!(frame_singular_values(&h).iter().all(|s| s.is_nan()));
            }
        }
    }

    /// `H = U diag(s) V^T` for rotations `U` and `V` has the largest eigenvalue
    /// `s0 + s1 + s2`, which is double when `s1 = -s2` and nearly so for a mirror image.
    #[test]
    fn a_double_largest_eigenvalue_keeps_full_accuracy() {
        let u = super::quaternion_rotation([0.5, 0.5, 0.5, 0.5]);
        let v = super::quaternion_rotation([0.6, -0.4, 0.6, sqrt_f64(0.12)]);
        let mut cases = vec![
            [-1.0, -1.0, -1.0],
            [1.0, 1.0, -1.0],
            [2.0, 1.0, -1.0],
            [1.0, 0.0, 0.0],
            [3.0, 1e-9, -1e-9],
        ];
        for power in 1..=16 {
            let gap = ldexp_f64(1.0, -3 * power);
            cases.push([2.0, 1.0 + gap, -1.0]);
            cases.push([1.0 + gap, 1.0, -1.0]);
            cases.push([1.0, gap, 0.0]);
        }
        for s in cases {
            let mut h = [[0.0; 3]; 3];
            for (i, row) in h.iter_mut().enumerate() {
                for (j, x) in row.iter_mut().enumerate() {
                    *x = (0..3).map(|k| u[i][k] * s[k] * v[j][k]).sum();
                }
            }
            // Two of three equal values may change sign together.
            let want = if s[0] < 0.0 { 1.0 } else { s[0] + s[1] + s[2] };
            let fit = frame_kabsch_rotation(&h);
            assert!((fit.lambda - want).abs() <= 1e-14 * want, "{s:?} {fit:?}");
            let trace: f64 = (0..3)
                .map(|i| (0..3).map(|j| h[i][j] * fit.rotation[j][i]).sum::<f64>())
                .sum();
            assert!((trace - want).abs() <= 1e-14 * want, "{s:?} {trace}");
            assert!((det(&fit.rotation) - 1.0).abs() <= 1e-14, "{s:?}");
            for exponent in [-801, -40, 1, 41, 800] {
                let got = frame_kabsch_rotation(&h.map(|row| row.map(|x| ldexp_f64(x, exponent))));
                assert_eq!(got.rotation, fit.rotation, "2^{exponent}");
                assert_eq!(got.lambda, ldexp_f64(fit.lambda, exponent), "2^{exponent}");
            }
        }
    }

    /// The direct solution for mirrored clouds needs no help from the Jacobi rotations, even if
    /// singular values are equal or nearly so.
    #[test]
    fn a_mirror_image_passes_the_check_of_its_eigenpair() {
        let mut spectra = vec![[1.0, 1.0, 1.0], [3.0, 1.0, 1.0], [3.0, 3.0, 1.0]];
        for power in 1..=16 {
            let gap = ldexp_f64(1.0, -3 * power);
            spectra.push([3.0, 1.0 + gap, 1.0]);
            spectra.push([1.0 + gap, 1.0, 1.0]);
            spectra.push([3.0, 1.0, gap]);
        }
        for seed in 0..64u64 {
            let c = cloud(3, seed);
            let turn = |r: Row| {
                let square = r[0] * r[0] + r[1] * r[1] + r[2] * r[2] + 1.0;
                super::quaternion_rotation(super::unit_quaternion([1.0, r[0], r[1], r[2]], square))
            };
            let (u, v) = (turn(c[0]), turn(c[1]));
            for s in &spectra {
                let mut h = [[0.0; 3]; 3];
                for (i, row) in h.iter_mut().enumerate() {
                    for (j, x) in row.iter_mut().enumerate() {
                        *x = -(0..3).map(|k| u[i][k] * s[k] * v[j][k]).sum::<f64>();
                    }
                }
                let k = super::horn_matrix(&h);
                let square: f64 = h.as_flattened().iter().map(|x| x * x).sum();
                let (lambda, q, bound) = super::mirror_eigenpair(&h, square, det(&h));
                assert!(
                    super::is_largest_eigenpair(&k, lambda, q, bound, square),
                    "{s:?}"
                );
                let want = s[0] + s[1] - s[2];
                assert!((lambda - want).abs() <= 1e-14 * want, "{s:?} {lambda}");
            }
        }
    }

    /// The residual of the returned pair, with an allowance for its evaluation here.
    #[test]
    fn the_eigenpair_of_any_covariance_has_a_residual_of_rounding_size() {
        for seed in 0..4000u64 {
            let mut h: [Row; 3] = cloud(3, seed).try_into().unwrap();
            if seed % 2 == 0 {
                // A mirrored cloud with a little noise.
                for (i, row) in h.iter_mut().enumerate() {
                    for (j, x) in row.iter_mut().enumerate() {
                        *x = *x * 1e-4 - if i == j { 1.0 } else { 0.0 };
                    }
                }
            }
            let (FrameAlign { lambda, .. }, q) = super::horn_fit(&h);
            let k = super::horn_matrix(&h);
            let bound = k
                .iter()
                .map(|row| row.iter().map(|x| x.abs()).sum::<f64>())
                .fold(0.0, f64::max);
            for (row, x) in k.iter().zip(q) {
                let image: f64 = row.iter().zip(q).map(|(a, b)| a * b).sum();
                let left = (image - lambda * x).abs();
                assert!(
                    left <= 2.0 * super::residual_limit(bound),
                    "{seed}: {left:e}"
                );
            }
        }
    }

    /// Rounding gives the characteristic polynomial a negative slope just below the double root,
    /// and the next Newton step ends at the eigenvalue near -1.52.
    #[test]
    fn a_step_past_a_double_root_does_not_end_at_a_smaller_eigenvalue() {
        let h = [
            [0.040103181398056076, 0.7993383410321966, 0.6435480191159806],
            [0.29010520987027094, -0.8199914113965752, 0.7805866161244601],
            [-2.469697481745652, -1.9802955017920076, 1.4080129699600001],
        ];
        let want = 3.524_775_590_541_214_7;
        for exponent in [-1000, -71, -70, -69, 0, 67, 68, 69, 1000] {
            let h = h.map(|row| row.map(|x| ldexp_f64(x, exponent)));
            let fit = frame_kabsch_rotation(&h);
            let trace: f64 = (0..3)
                .map(|i| (0..3).map(|j| h[i][j] * fit.rotation[j][i]).sum::<f64>())
                .sum();
            for x in [fit.lambda, trace].map(|x| ldexp_f64(x, -exponent)) {
                assert!((x - want).abs() <= 1e-14 * want, "2^{exponent}: {x}");
            }
            assert!((det(&fit.rotation) - 1.0).abs() <= 1e-14);
        }
    }

    /// Horn's matrix of a diagonal covariance is diagonal, so each axis is an exact eigenvector.
    #[test]
    fn a_smaller_eigenpair_or_a_nan_is_not_the_largest_eigenpair() {
        let axis = |i: usize| core::array::from_fn(|j| if i == j { 1.0 } else { 0.0 });
        // The last two squares of the norm are next to the ends of the range of `align`.
        for exponent in [0, -72, 67] {
            let size = ldexp_f64(1.0, exponent);
            let k = super::horn_matrix(&[
                [3.0 * size, 0.0, 0.0],
                [0.0, 2.0 * size, 0.0],
                [0.0, 0.0, size],
            ]);
            let (bound, square) = (6.0 * size, 14.0 * size * size);
            let check = |lam, q| super::is_largest_eigenpair(&k, lam, q, bound, square);
            for i in 0..4 {
                assert_eq!(check(k[i][i], axis(i)), i == 0, "2^{exponent}, {i}");
                assert_eq!(
                    super::none_above(&k, k[i][i], bound),
                    i == 0,
                    "2^{exponent}, {i}"
                );
            }
            for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
                assert!(!check(bad, axis(0)));
                assert!(!check(bad, [0.5; 4]));
                assert!(!check(6.0 * size, [bad; 4]));
            }
        }
    }

    /// The test by trace and norm holds for every usual fit and for no smaller eigenvalue.
    #[test]
    fn an_eigenvalue_above_the_middle_is_the_largest() {
        for seed in 0..4000u64 {
            let h: [Row; 3] = cloud(3, seed).try_into().unwrap();
            let s = frame_singular_values(&h);
            let square: f64 = h.as_flattened().iter().map(|x| x * x).sum();
            let last = s[2].copysign(det(&h));
            let bound = 2.0 * s[0];
            let above = |lam| super::above_the_middle(lam, square, bound);
            assert!(det(&h) < 0.0 || above(s[0] + s[1] + last), "{seed}");
            for smaller in [s[0] - s[1] - last, s[1] - s[0] - last, last - s[0] - s[1]] {
                assert!(!above(smaller), "{seed}: {smaller}");
            }
        }
    }

    /// The limit accepts any error that the residual allows, and no more than its bound states.
    #[test]
    fn the_separation_limit_has_the_stated_width() {
        let v = super::quaternion_rotation([0.6, -0.4, 0.6, sqrt_f64(0.12)]);
        for s in [
            [2.0, 1.0, -1.0],
            [1.0, 1.0, 1.0],
            [3.0, 2.0, 1.0],
            [1.0, 1e-9, 0.0],
        ] {
            for exponent in [0, -71, 67] {
                let mut h = [[0.0; 3]; 3];
                for (i, row) in h.iter_mut().enumerate() {
                    for (j, x) in row.iter_mut().enumerate() {
                        *x = ldexp_f64(s[i] * v[j][i], exponent);
                    }
                }
                let k = super::horn_matrix(&h);
                let bound = k
                    .iter()
                    .map(|row| row.iter().map(|x| x.abs()).sum::<f64>())
                    .fold(0.0, f64::max);
                let unit = 0.5 * f64::EPSILON * bound;
                let (largest, _) = super::largest_eigenpair_jacobi(&k, bound);
                assert!(super::none_above(&k, largest - 34.0 * unit, bound), "{s:?}");
                assert!(
                    !super::none_above(&k, largest - 126.0 * unit, bound),
                    "{s:?}"
                );
            }
        }
    }

    /// Covariances whose two largest eigenvalues are equal but for rounding, against the
    /// Jacobi rotations.
    #[test]
    fn close_largest_eigenvalues_agree_with_the_jacobi_rotations() {
        for seed in 0..20_000u64 {
            let c = cloud(3, seed);
            let turn = |r: Row| {
                let square = r[0] * r[0] + r[1] * r[1] + r[2] * r[2] + 1.0;
                super::quaternion_rotation(super::unit_quaternion([1.0, r[0], r[1], r[2]], square))
            };
            let (u, v) = (turn(c[0]), turn(c[1]));
            let s = [1.0 + c[2][0].abs(), 1.0, -1.0 + 1e-17 * c[2][1].powi(20)];
            let mut h = [[0.0; 3]; 3];
            for (i, row) in h.iter_mut().enumerate() {
                for (j, x) in row.iter_mut().enumerate() {
                    *x = (0..3).map(|k| u[i][k] * s[k] * v[j][k]).sum();
                }
            }
            let k = super::horn_matrix(&h);
            let (want, _) = super::largest_eigenpair_jacobi(&k, 8.0);
            let fit = frame_kabsch_rotation(&h);
            let trace: f64 = (0..3)
                .map(|i| (0..3).map(|j| h[i][j] * fit.rotation[j][i]).sum::<f64>())
                .sum();
            for x in [fit.lambda, trace] {
                assert!((x - want).abs() <= 1e-14 * want, "{seed}: {x} {want}");
            }
        }
    }
}
