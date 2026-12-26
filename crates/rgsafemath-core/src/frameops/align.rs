// MIT License
// Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>

//! Kabsch alignment from the covariance of two frames.

use crate::siam::{acos_certified, frexp_exp, ldexp_f64, sqrt_f64};
use crate::special::cospi_certified;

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

/// Largest eigenpair of Horn's matrix.
///
/// Uses the closed-form characteristic polynomial of Horn's traceless
/// key matrix (Theobald, Acta Cryst. A 2005) and Newton iteration for its
/// largest root, then recovers the eigenvector from the symmetric 4x4
/// adjugate of `K - λI`.
fn horn_eigen(h: &[[f64; 3]; 3]) -> (f64, [f64; 4]) {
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
    for row4 in &k {
        let row = row4[0].abs() + row4[1].abs() + row4[2].abs() + row4[3].abs();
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
    let inv = 1.0 / sqrt_f64(best_n);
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

#[inline(always)]
fn align(h: &[[f64; 3]; 3]) -> FrameAlign {
    let (lambda, q) = horn_eigen(h);
    FrameAlign {
        rotation: quaternion_rotation(q),
        lambda,
    }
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
}
