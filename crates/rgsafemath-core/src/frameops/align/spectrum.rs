// MIT License
// Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>

//! Eigenpairs of Horn's matrix and of a symmetric block of order at most four.
//!
//! Cyclic Jacobi uses the relative stopping rule of Demmel and Veselić, SIAM J.
//! Matrix Anal. Appl. 13 (1992). The pairs in one sweep are `(0, 1)`, `(0, 2)`,
//! `(0, 3)`, `(1, 2)`, `(1, 3)` and `(2, 3)`, in that order.

use super::{horn_matrix, quaternion_rotation, scaled};
use crate::eft::unit_roundoff;
use crate::siam::{frexp_exp, ldexp_f64, safe_givens, sqrt_f64};

/// Sweeps after which the iteration stops even if a coupling remains.
/// Convergence is quadratic once the couplings are small, and order four
/// reaches that phase well inside this budget.
const SWEEPS: usize = 24;

/// Off-diagonal entries at most this many units of roundoff times the geometric
/// mean of the two diagonal entries are left as they are.
const RELATIVE_TOLERANCE: f64 = 8.0 * unit_roundoff();

/// Binary exponent above which the block is scaled by a power of two.
/// Below it, products of two entries stay far from overflow, so a tiny diagonal
/// entry is not flushed.
const UNSCALED_EXPONENT: i32 = 512;

/// `frexp` exponent of a subnormal magnitude. At or below it the stopping
/// test underflows, so the block is scaled up by a power of two.
const SUBNORMAL_EXPONENT: i32 = -1022;

/// Eigenvalue error and residual, in units of roundoff of the largest absolute
/// entry. The tests reject a larger ratio.
#[cfg(test)]
const ERROR_UNITS: f64 = 32.0;

const IDENTITY: [[f64; 4]; 4] = [
    [1.0, 0.0, 0.0, 0.0],
    [0.0, 1.0, 0.0, 0.0],
    [0.0, 0.0, 1.0, 0.0],
    [0.0, 0.0, 0.0, 1.0],
];

/// Eigenpairs of a symmetric matrix of order at most four.
///
/// The solved block occupies the first positions, largest eigenvalue of that
/// block first. Positions at and beyond the block order are zero eigenvalues
/// and the unit vectors of those axes. A negative eigenvalue of the block stays
/// in the block, ahead of those zeros.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FrameSpectrum {
    /// Eigenvalues of the solved block, descending, in the units of that matrix.
    /// Positions at and beyond the block order are zero.
    pub values: [f64; 4],
    /// `vectors[k]` is the unit eigenvector of `values[k]`.
    ///
    /// For Horn's matrix it is the quaternion `(w, x, y, z)`. For Horn's matrix,
    /// see the [quaternion convention](frame_horn_spectrum#quaternion-convention).
    /// The first nonzero component of each vector is positive. Equal eigenvalues
    /// keep the order the sweeps leave on the diagonal, and a descending sort
    /// does not reorder a tie. A diagonal matrix keeps the axes of its diagonal
    /// entries. Positions at and beyond the block order are the unit vectors of
    /// those axes.
    pub vectors: [[f64; 4]; 4],
}

impl FrameSpectrum {
    /// The rotation of eigenvector `k` in row form: a row `r` turns into `r R`.
    ///
    /// The stored quaternion is used as it stands. An index above three gives NaN.
    /// The last eigenpair of [`frame_horn_spectrum`] is a proper rotation `R`
    /// whose improper map is `-R`.
    #[must_use]
    pub fn rotation(&self, k: usize) -> [[f64; 3]; 3] {
        match self.vectors.get(k) {
            Some(&q) => quaternion_rotation(q),
            None => [[f64::NAN; 3]; 3],
        }
    }

    /// Signed singular values `s0 >= s1 >= s2` of the covariance behind a Horn
    /// spectrum. `s2` is negative when the determinant of that covariance is.
    ///
    /// The eigenvalues of Horn's matrix are `s0 + s1 + s2`, `s0 - s1 - s2`,
    /// `-s0 + s1 - s2` and `-s0 - s1 + s2`, already in descending order when
    /// `s0 >= s1 >= s2` and `s1 + s2 >= 0`. The three sums below recover them.
    #[must_use]
    pub fn signed_singular_values(&self) -> [f64; 3] {
        let [a, b, c, d] = self.values;
        [0.5 * a + 0.5 * b, 0.5 * a + 0.5 * c, 0.5 * a + 0.5 * d]
    }
}

/// All four eigenpairs of Horn's matrix (J. Opt. Soc. Am. A 4, 1987) of the
/// covariance `H[j][k] = sum_i w_i a_i[j] b_i[k]`, the argument of
/// [`frame_kabsch_rotation`](super::frame_kabsch_rotation).
///
/// The first eigenpair is the best proper rotation. Each eigenvalue is
/// `trace(H R)` of its quaternion. The last eigenpair is the proper rotation
/// `R` of the best improper map `-R`. The eigenvectors stay the same when
/// `H` is multiplied by a power of two and every nonzero entry of the product
/// stays normal. A zero matrix gives zero eigenvalues and the identity. An
/// entry that is not finite makes every entry NaN.
///
/// The tests reject an eigenvalue error or a residual `|K q - λ q|` above
/// 32 units of roundoff in the largest absolute entry of `K`. A unit is
/// `2^-53`. Where the largest eigenvalue is well separated from the
/// second, the first eigenpair agrees with
/// [`frame_kabsch_rotation`](super::frame_kabsch_rotation).
///
/// ### Quaternion convention
///
/// `R` brings the rows `b_i R` onto the rows `a_i`. Read as a map of column
/// vectors, `R` is the standard right-handed (Hamilton) rotation matrix of the
/// stored quaternion `(w, x, y, z)`. Because `R` multiplies rows from the
/// right, the stored quaternion equals the right-handed quaternion of the
/// inverse rotation, which takes `a_i` onto `b_i`. The right-handed quaternion
/// of the rotation from `b_i` onto `a_i` is its conjugate `(w, -x, -y, -z)`.
///
/// For example, a right-handed quarter turn about `z` from `b = (1, 0, 0)`
/// onto `a = (0, 1, 0)` is stored as `(sqrt(1/2), 0, 0, -sqrt(1/2))`.
#[must_use]
pub fn frame_horn_spectrum(h: &[[f64; 3]; 3]) -> FrameSpectrum {
    let Some((h, exponent)) = scaled(h) else {
        return undefined();
    };
    let mut spectrum = jacobi(horn_matrix(&h), 4);
    spectrum.values = spectrum.values.map(|x| ldexp_f64(x, exponent));
    spectrum
}

/// The rotation of the quaternion `(w, x, y, z)` in row form: a row `r` turns
/// into `r R`. The same map as [`FrameSpectrum::rotation`]. For this map, see
/// the [quaternion convention](frame_horn_spectrum#quaternion-convention).
#[must_use]
pub fn frame_quaternion_rotation(q: [f64; 4]) -> [[f64; 3]; 3] {
    quaternion_rotation(q)
}

/// Eigenpairs of the leading `n` by `n` block of the symmetric matrix `a`,
/// largest of that block first.
///
/// This is the block solve used when a frame alignment refits a tie.
/// It is not a general symmetric eigensolver.
///
/// Only the upper triangle of the block is read. Positions at and beyond `n`
/// are zero eigenvalues and the unit vectors of those axes. An `n` above four,
/// or an entry of the block that is not finite, makes every entry NaN. An
/// empty block (`n == 0`) is four zero eigenvalues and the identity.
///
/// A diagonal block is not rotated, so each diagonal entry keeps its bits,
/// including entries many orders below the largest. Any other block whose
/// largest entry has binary exponent above 512 is divided by a power of two
/// before the sweeps and restored afterwards. A block whose largest entry is
/// subnormal is multiplied by a power of two, for the same reason: the
/// stopping test underflows on those entries. Entries that flush to zero under
/// a downward scale are below the overflow-free range.
///
/// The sweeps stop when every off-diagonal entry is at most eight units of
/// roundoff times the geometric mean of its two diagonal entries, the relative
/// rule of Demmel and Veselić (SIAM J. Matrix Anal. Appl. 13, 1992). The
/// tests reject an eigenvalue error or a residual above 32 units of roundoff
/// in the largest absolute entry. An
/// eigenvalue many orders below that entry is smaller than this backward
/// error, so its relative error can be the whole value. On a graded positive
/// definite block the relative rule still resolves eigenvalues that the
/// entries determine and that survive the scaling above.
#[must_use]
pub fn frame_symmetric_eigen(a: &[[f64; 4]; 4], n: usize) -> FrameSpectrum {
    if n > 4 {
        return undefined();
    }
    for (i, row) in a.iter().take(n).enumerate() {
        for &x in row.iter().take(n).skip(i) {
            if !x.is_finite() {
                return undefined();
            }
        }
    }
    if off_diagonals_are_zero(a, n) {
        return diagonal_spectrum(a, n);
    }
    let Some((m, shift)) = load_block(a, n) else {
        return undefined();
    };
    let mut spectrum = jacobi(m, n);
    spectrum.values = spectrum.values.map(|x| ldexp_f64(x, shift));
    spectrum
}

fn undefined() -> FrameSpectrum {
    FrameSpectrum {
        values: [f64::NAN; 4],
        vectors: [[f64::NAN; 4]; 4],
    }
}

fn off_diagonals_are_zero(a: &[[f64; 4]; 4], n: usize) -> bool {
    (0..n).all(|i| ((i + 1)..n).all(|j| a[i][j] == 0.0))
}

fn diagonal_spectrum(a: &[[f64; 4]; 4], n: usize) -> FrameSpectrum {
    let mut order = [0usize, 1, 2, 3];
    for i in 1..n {
        let mut j = i;
        while j > 0 && a[order[j]][order[j]] > a[order[j - 1]][order[j - 1]] {
            order.swap(j, j - 1);
            j -= 1;
        }
    }
    let mut spectrum = FrameSpectrum {
        values: [0.0; 4],
        vectors: IDENTITY,
    };
    for (k, &i) in order.iter().take(n).enumerate() {
        spectrum.values[k] = a[i][i];
        spectrum.vectors[k] = IDENTITY[i];
    }
    spectrum
}

/// Upper triangle, mirrored, and a power-of-two scale when the entries are
/// huge or subnormal.
fn load_block(a: &[[f64; 4]; 4], n: usize) -> Option<([[f64; 4]; 4], i32)> {
    let mut largest = 0.0f64;
    for (i, row) in a.iter().take(n).enumerate() {
        for &x in row.iter().take(n).skip(i) {
            if !x.is_finite() {
                return None;
            }
            largest = largest.max(x.abs());
        }
    }
    if largest == 0.0 {
        return Some(([[0.0; 4]; 4], 0));
    }
    let exponent = frexp_exp(largest);
    let shift = if exponent > UNSCALED_EXPONENT || exponent <= SUBNORMAL_EXPONENT {
        exponent
    } else {
        0
    };
    let mut m = [[0.0; 4]; 4];
    for (i, row) in a.iter().take(n).enumerate() {
        for (j, &x) in row.iter().enumerate().take(n).skip(i) {
            let x = ldexp_f64(x, -shift);
            m[i][j] = x;
            m[j][i] = x;
        }
    }
    Some((m, shift))
}

fn jacobi(m: [[f64; 4]; 4], n: usize) -> FrameSpectrum {
    if off_diagonals_are_zero(&m, n) {
        return diagonal_spectrum(&m, n);
    }
    let mut m = m;
    let mut v = IDENTITY;
    for _ in 0..SWEEPS {
        let mut rotated = false;
        for p in 0..n {
            for q in (p + 1)..n {
                rotated |= rotate_pair(&mut m, &mut v, n, p, q);
            }
        }
        if !rotated {
            break;
        }
    }
    if (0..n).any(|i| !m[i][i].is_finite()) || v.as_flattened().iter().any(|x| !x.is_finite()) {
        return undefined();
    }
    pack(&m, &v, n)
}

/// `(cos phi, sin phi, tan phi)` with `|phi| <= pi/4`.
///
/// The plain formula is the Jacobi tangent `sign(tau) / (|tau| + hypot(tau, 1))`
/// with `tau = (aqq - app) / (2 apq)`. A non-finite slope, which a diagonal gap
/// many orders above the coupling can produce, uses the overflow-safe Givens
/// rotation instead.
#[inline]
fn jacobi_angles(app: f64, aqq: f64, apq: f64) -> (f64, f64, f64) {
    let diff = aqq - app;
    let twice = apq + apq;
    let slope = diff / twice;
    // `sqrt(slope^2 + 1)` overflows past this magnitude. The angle is then too
    // small to change a finite entry, and the safe rotation covers that case.
    if slope.is_finite() && slope.abs() <= 1.0e150 {
        let hypot = sqrt_f64(slope * slope + 1.0);
        let tangent = slope.signum() / (slope.abs() + hypot);
        let cosine = 1.0 / sqrt_f64(tangent * tangent + 1.0);
        let sine = tangent * cosine;
        if cosine.is_finite() && sine.is_finite() && tangent.is_finite() {
            return (cosine, sine, tangent);
        }
    }
    let (cosine_2, sine_2, _) = safe_givens(diff, twice);
    let denom = 1.0 + cosine_2;
    let tangent = if denom == 0.0 {
        if sine_2 >= 0.0 { 1.0 } else { -1.0 }
    } else {
        sine_2 / denom
    };
    let (cosine, sine, _) = safe_givens(1.0, tangent);
    (cosine, sine, tangent)
}

fn rotate_pair(m: &mut [[f64; 4]; 4], v: &mut [[f64; 4]; 4], n: usize, p: usize, q: usize) -> bool {
    let apq = m[p][q];
    if apq == 0.0 {
        return false;
    }
    let app = m[p][p];
    let aqq = m[q][q];
    let limit = RELATIVE_TOLERANCE * sqrt_f64(app.abs()) * sqrt_f64(aqq.abs());
    if apq.abs() <= limit {
        return false;
    }
    let (cosine, sine, tangent) = jacobi_angles(app, aqq, apq);
    let update = tangent * apq;
    m[p][p] = app - update;
    m[q][q] = aqq + update;
    m[p][q] = 0.0;
    m[q][p] = 0.0;
    for r in 0..n {
        if r == p || r == q {
            continue;
        }
        let x = m[r][p];
        let y = m[r][q];
        let next_p = cosine * x - sine * y;
        let next_q = sine * x + cosine * y;
        m[r][p] = next_p;
        m[p][r] = next_p;
        m[r][q] = next_q;
        m[q][r] = next_q;
    }
    for row in v.iter_mut() {
        let x = row[p];
        let y = row[q];
        row[p] = cosine * x - sine * y;
        row[q] = sine * x + cosine * y;
    }
    true
}

fn pack(m: &[[f64; 4]; 4], v: &[[f64; 4]; 4], n: usize) -> FrameSpectrum {
    let mut order = [0usize, 1, 2, 3];
    for i in 1..n {
        let mut j = i;
        while j > 0 && m[order[j]][order[j]] > m[order[j - 1]][order[j - 1]] {
            order.swap(j, j - 1);
            j -= 1;
        }
    }
    let mut spectrum = FrameSpectrum {
        values: [0.0; 4],
        vectors: IDENTITY,
    };
    for (k, &column) in order.iter().take(n).enumerate() {
        let vector = orient([v[0][column], v[1][column], v[2][column], v[3][column]]);
        if vector.iter().any(|x| !x.is_finite()) {
            return undefined();
        }
        spectrum.values[k] = m[column][column];
        spectrum.vectors[k] = vector;
    }
    spectrum
}

/// Unit vector with a positive first nonzero component, and `-0` flushed to `+0`.
fn orient(e: [f64; 4]) -> [f64; 4] {
    let mut norm = 0.0;
    for x in e {
        norm += x * x;
    }
    let length = sqrt_f64(norm);
    if !(length > 0.0 && length.is_finite()) {
        return [f64::NAN; 4];
    }
    let lead = e.into_iter().find(|x| *x != 0.0).unwrap_or(1.0);
    let signed = if lead < 0.0 { -length } else { length };
    e.map(|x| x / signed + 0.0)
}

#[cfg(test)]
#[allow(clippy::needless_range_loop)]
mod tests {
    use super::*;
    use crate::binary128::Binary128;
    use crate::frameops::{frame_kabsch_rotation, frame_singular_values};

    const H: [[f64; 3]; 3] = [[4.0, 1.0, -2.0], [0.5, 3.0, 1.5], [2.0, -1.0, 5.0]];

    fn dot(a: &[f64; 4], b: &[f64; 4]) -> f64 {
        a.iter().zip(b).map(|(x, y)| x * y).sum()
    }

    fn horn_key(h: &[[f64; 3]; 3]) -> [[f64; 4]; 4] {
        let (sxx, sxy, sxz) = (h[0][0], h[0][1], h[0][2]);
        let (syx, syy, syz) = (h[1][0], h[1][1], h[1][2]);
        let (szx, szy, szz) = (h[2][0], h[2][1], h[2][2]);
        [
            [sxx + syy + szz, syz - szy, szx - sxz, sxy - syx],
            [syz - szy, sxx - syy - szz, sxy + syx, szx + sxz],
            [szx - sxz, sxy + syx, -sxx + syy - szz, syz + szy],
            [sxy - syx, szx + sxz, syz + szy, -sxx - syy + szz],
        ]
    }

    fn det3(r: &[[f64; 3]; 3]) -> f64 {
        r[0][0] * (r[1][1] * r[2][2] - r[1][2] * r[2][1])
            - r[0][1] * (r[1][0] * r[2][2] - r[1][2] * r[2][0])
            + r[0][2] * (r[1][0] * r[2][1] - r[1][1] * r[2][0])
    }

    fn trace_hr(h: &[[f64; 3]; 3], r: &[[f64; 3]; 3]) -> f64 {
        let mut trace = 0.0;
        for i in 0..3 {
            for k in 0..3 {
                trace += h[i][k] * r[k][i];
            }
        }
        trace
    }

    fn max_abs(values: impl IntoIterator<Item = f64>) -> f64 {
        values.into_iter().fold(0.0_f64, |top, x| top.max(x.abs()))
    }

    fn bound_of(scale: f64) -> f64 {
        ERROR_UNITS * unit_roundoff() * scale
    }

    struct Mix(u64);

    impl Mix {
        fn f64(&mut self) -> f64 {
            self.0 = self
                .0
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (self.0 >> 11) as f64 / (1u64 << 53) as f64
        }

        fn signed(&mut self) -> f64 {
            self.f64() * 2.0 - 1.0
        }
    }

    #[test]
    fn a_right_handed_quarter_turn_stores_the_conjugate() {
        // A right-handed quarter turn about z, as a map of rows.
        let turn = [[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]];
        let b = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
        let a: [[f64; 3]; 3] = b.map(|point| {
            [
                point[0] * turn[0][0] + point[1] * turn[1][0] + point[2] * turn[2][0],
                point[0] * turn[0][1] + point[1] * turn[1][1] + point[2] * turn[2][1],
                point[0] * turn[0][2] + point[1] * turn[1][2] + point[2] * turn[2][2],
            ]
        });
        let mut covariance = [[0.0; 3]; 3];
        for (a_i, b_i) in a.iter().zip(b) {
            for row in 0..3 {
                for column in 0..3 {
                    covariance[row][column] += a_i[row] * b_i[column];
                }
            }
        }
        let stored = frame_horn_spectrum(&covariance).vectors[0];
        let half = 0.5_f64.sqrt();
        let conjugate = [half, 0.0, 0.0, -half];
        for (got, want) in stored.iter().zip(conjugate) {
            assert!((got - want).abs() < 1.0e-12, "{stored:?}");
        }
        for rotation in [
            frame_quaternion_rotation(stored),
            frame_quaternion_rotation(conjugate),
        ] {
            for (got, want) in rotation.as_flattened().iter().zip(turn.as_flattened()) {
                assert!((got - want).abs() < 1.0e-12, "{rotation:?}");
            }
        }
    }

    #[test]
    fn the_first_pair_is_the_kabsch_rotation() {
        let s = frame_horn_spectrum(&H);
        let best = frame_kabsch_rotation(&H);
        assert!((s.values[0] - best.lambda).abs() < 1e-13);
        let r = s.rotation(0);
        for (x, y) in r.as_flattened().iter().zip(best.rotation.as_flattened()) {
            assert!((x - y).abs() < 1e-12);
        }
    }

    #[test]
    fn pairs_are_ordered_orthonormal_and_solve_the_matrix() {
        let s = frame_horn_spectrum(&H);
        let k = horn_matrix(&H);
        assert!(s.values.windows(2).all(|w| w[0] >= w[1]));
        assert!(s.values.iter().sum::<f64>().abs() < 1e-13);
        for i in 0..4 {
            for j in 0..4 {
                let want = if i == j { 1.0 } else { 0.0 };
                assert!((dot(&s.vectors[i], &s.vectors[j]) - want).abs() < 1e-14);
                assert!((dot(&k[j], &s.vectors[i]) - s.values[i] * s.vectors[i][j]).abs() < 1e-13);
            }
        }
    }

    #[test]
    fn a_diagonal_covariance_gives_its_signed_singular_values() {
        let s = frame_horn_spectrum(&[[3.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, -1.0]]);
        assert_eq!(s.values, [4.0, 2.0, 0.0, -6.0]);
        assert_eq!(s.signed_singular_values(), [3.0, 2.0, -1.0]);
    }

    #[test]
    fn the_scale_changes_no_bit_of_the_vectors() {
        let s = frame_horn_spectrum(&H);
        for e in [-1000, -300, 300, 1000] {
            let t = frame_horn_spectrum(&H.map(|row| row.map(|x| ldexp_f64(x, e))));
            assert_eq!(s.vectors, t.vectors);
            assert_eq!(s.values.map(|x| ldexp_f64(x, e)), t.values);
        }
    }

    #[test]
    fn zero_and_undefined_matrices() {
        let s = frame_horn_spectrum(&[[0.0; 3]; 3]);
        assert_eq!(s.values, [0.0; 4]);
        assert_eq!(s.vectors, IDENTITY);
        for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let mut h = H;
            h[1][2] = bad;
            let s = frame_horn_spectrum(&h);
            assert!(s.values.iter().all(|x| x.is_nan()));
            assert!(s.vectors.as_flattened().iter().all(|x| x.is_nan()));
        }
    }

    #[test]
    fn a_leading_block_is_solved_alone() {
        let mut a = [[9.0; 4]; 4];
        a[0][0] = 2.0;
        a[0][1] = 1.0;
        a[1][1] = 2.0;
        let s = frame_symmetric_eigen(&a, 2);
        assert!((s.values[0] - 3.0).abs() < 1e-15 && (s.values[1] - 1.0).abs() < 1e-15);
        assert_eq!(s.vectors[2], IDENTITY[2]);
        assert_eq!(s.vectors[3], IDENTITY[3]);
        assert_eq!(s.values[2], 0.0);
        assert!(frame_symmetric_eigen(&a, 5).values[0].is_nan());
        assert!(frame_symmetric_eigen(&a, 5).vectors[0][0].is_nan());
    }

    #[test]
    fn the_upper_triangle_is_the_only_one_read() {
        let mut a = [[0.0; 4]; 4];
        a[0][0] = 4.0;
        a[0][1] = -1.0;
        a[1][1] = 4.0;
        a[1][0] = 80.0;
        a[2][2] = f64::NAN;
        a[3][3] = f64::INFINITY;
        let s = frame_symmetric_eigen(&a, 2);
        assert!((s.values[0] - 5.0).abs() < 1e-15);
        assert!((s.values[1] - 3.0).abs() < 1e-15);
        assert_eq!(s.vectors[2], IDENTITY[2]);
        let mut nan = a;
        nan[0][1] = f64::NAN;
        assert!(
            frame_symmetric_eigen(&nan, 2)
                .values
                .iter()
                .all(|x| x.is_nan())
        );
        let empty = frame_symmetric_eigen(&a, 0);
        assert_eq!(empty.values, [0.0; 4]);
        assert_eq!(empty.vectors, IDENTITY);
    }

    #[test]
    fn a_diagonal_block_keeps_every_bit() {
        let diag = [1.0e300, -2.5, 1.0e-20, f64::from_bits(1)];
        let mut a = [[0.0; 4]; 4];
        for (i, &x) in diag.iter().enumerate() {
            a[i][i] = x;
        }
        let s = frame_symmetric_eigen(&a, 4);
        let mut order = [0usize, 1, 2, 3];
        order.sort_by(|&i, &j| diag[j].total_cmp(&diag[i]));
        for (k, &i) in order.iter().enumerate() {
            assert_eq!(s.values[k].to_bits(), diag[i].to_bits());
            assert_eq!(s.vectors[k], IDENTITY[i]);
        }
        let mut negative = [[0.0; 4]; 4];
        negative[0][0] = -5.0;
        let s = frame_symmetric_eigen(&negative, 1);
        assert_eq!(s.values[0].to_bits(), (-5.0f64).to_bits());
        assert_eq!(s.values[1], 0.0);
        assert_eq!(s.vectors[0], IDENTITY[0]);
        assert_eq!(s.vectors[1], IDENTITY[1]);
    }

    #[test]
    fn axis_aligned_covariances_have_exact_spectra() {
        let cases = [
            (
                [[5.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
                [5.0, 5.0, -5.0, -5.0],
                [5.0, 0.0, 0.0],
            ),
            (
                [[4.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 0.0]],
                [5.0, 3.0, -3.0, -5.0],
                [4.0, 1.0, 0.0],
            ),
            (
                [[2.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 2.0]],
                [6.0, -2.0, -2.0, -2.0],
                [2.0, 2.0, 2.0],
            ),
            (
                [[-1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]],
                [1.0, 1.0, 1.0, -3.0],
                [1.0, 1.0, -1.0],
            ),
            (
                [[-3.0, 0.0, 0.0], [0.0, -2.0, 0.0], [0.0, 0.0, -1.0]],
                [4.0, 2.0, 0.0, -6.0],
                [3.0, 2.0, -1.0],
            ),
        ];
        for (h, values, signed) in cases {
            let s = frame_horn_spectrum(&h);
            assert_eq!(s.values, values);
            assert_eq!(s.signed_singular_values(), signed);
            let proper = s.rotation(0);
            assert!((det3(&proper) - 1.0).abs() < 1e-12);
            let last = s.rotation(3);
            let improper = last.map(|row| row.map(|x| -x));
            assert!((det3(&improper) + 1.0).abs() < 1e-12);
            if values == [5.0, 3.0, -3.0, -5.0] {
                let negated = proper.map(|row| row.map(|x| -x));
                assert_ne!(last, negated);
            }
        }
    }

    #[test]
    fn a_rank_one_covariance_has_one_nonzero_singular_value() {
        let u = [1.0, -2.0, 0.5];
        let v = [0.25, 0.5, -1.5];
        let h = u.map(|ui| v.map(|vk| ui * vk));
        let s = frame_horn_spectrum(&h);
        let signed = s.signed_singular_values();
        let expect =
            sqrt_f64(u.iter().map(|x| x * x).sum::<f64>() * v.iter().map(|x| x * x).sum::<f64>());
        assert!((signed[0] - expect).abs() < 1e-12 * expect);
        assert!(signed[1].abs() < 1e-12 * expect);
        assert!(signed[2].abs() < 1e-12 * expect);
        let absolute = frame_singular_values(&h);
        assert!((absolute[0] - expect).abs() < 1e-12 * expect);
        assert!(absolute[1] <= 1e-12 * expect);
    }

    #[test]
    fn each_quaternion_reproduces_its_eigenvalue() {
        for (seed, h) in structured_covariances() {
            let s = frame_horn_spectrum(&h);
            let scale = max_abs(horn_key(&h).into_iter().flatten()).max(1e-300);
            for k in 0..4 {
                let rotation = s.rotation(k);
                assert!(
                    (det3(&rotation) - 1.0).abs() < 1e-9,
                    "seed {seed} det {}",
                    det3(&rotation)
                );
                let trace = trace_hr(&h, &rotation);
                assert!(
                    (trace - s.values[k]).abs() <= bound_of(scale).max(1e-12),
                    "seed {seed} k {k} trace {trace:e} lambda {:e}",
                    s.values[k]
                );
                let again = frame_quaternion_rotation(s.vectors[k]);
                assert_eq!(again, rotation);
            }
            assert!(s.rotation(4).as_flattened().iter().all(|x| x.is_nan()));
            for (i, v) in s.vectors.iter().enumerate() {
                let lead = v.iter().find(|x| **x != 0.0).copied().unwrap_or(1.0);
                assert!(lead > 0.0, "seed {seed} vector {i}");
                for other in s.vectors.iter().skip(i + 1) {
                    assert!(dot(v, other).abs() < 1e-12, "seed {seed}");
                }
                let length = sqrt_f64(dot(v, v));
                assert!((length - 1.0).abs() < 1e-12, "seed {seed}");
            }
        }
    }

    fn structured_covariances() -> [(u64, [[f64; 3]; 3]); 8] {
        let u = [1.0, -2.0, 0.5];
        let v = [0.25, 0.5, -1.5];
        let w = [0.3, 0.7, -0.2];
        let z = [-0.4, 0.1, 0.8];
        let outer = |p: [f64; 3], q: [f64; 3]| p.map(|pi| q.map(|qj| pi * qj));
        let add = |a: [[f64; 3]; 3], b: [[f64; 3]; 3]| {
            [0, 1, 2].map(|i| [0, 1, 2].map(|j| a[i][j] + b[i][j]))
        };
        [
            (1, H),
            (2, outer(u, v)),
            (3, add(outer(u, v), outer(w, z))),
            (4, [[3.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, -1.0]]),
            (5, [[-3.0, 0.2, 0.0], [0.1, -2.0, 0.3], [0.0, -0.4, -1.0]]),
            (6, [[1.0, 1.0, 1.0], [1.0, 1.0, 1.0], [1.0, 1.0, 1.0]]),
            (7, [[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 0.5]]),
            (
                8,
                [
                    [1.0e-8, 2.0e-8, 0.0],
                    [-1.0e-8, 3.0e-8, 1.0e-8],
                    [0.0, -2.0e-8, 1.0e-8],
                ],
            ),
        ]
    }

    #[test]
    fn separated_top_pairs_match_kabsch() {
        let mut mix = Mix(11);
        let mut seen = 0;
        let mut worst_rotation = 0.0f64;
        let mut worst_lambda = 0.0f64;
        for _ in 0..80 {
            let h = [0, 1, 2].map(|_| [0, 1, 2].map(|_| mix.signed()));
            let s = frame_horn_spectrum(&h);
            let scale = max_abs(s.values).max(1e-300);
            if s.values[0] - s.values[1] <= 1e-4 * scale {
                continue;
            }
            let best = frame_kabsch_rotation(&h);
            worst_lambda = worst_lambda.max((s.values[0] - best.lambda).abs() / scale);
            let rotation = s.rotation(0);
            for (x, y) in rotation
                .as_flattened()
                .iter()
                .zip(best.rotation.as_flattened())
            {
                worst_rotation = worst_rotation.max((x - y).abs());
            }
            seen += 1;
        }
        assert!(seen >= 40, "separated {seen}");
        assert!(worst_lambda < 1e-12, "lambda {worst_lambda:e}");
        assert!(worst_rotation < 1e-10, "rotation {worst_rotation:e}");
    }

    #[test]
    fn signed_singular_values_match_the_cubic_solver() {
        let mut mix = Mix(19);
        for _ in 0..40 {
            let h = [0, 1, 2].map(|_| [0, 1, 2].map(|_| mix.signed()));
            let signed = frame_horn_spectrum(&h).signed_singular_values();
            let absolute = frame_singular_values(&h);
            let scale = absolute[0].max(1e-300);
            for i in 0..3 {
                assert!(
                    (signed[i].abs() - absolute[i]).abs() <= 1e-10 * scale,
                    "{signed:?} {absolute:?}"
                );
            }
            assert!(signed[0] + 1e-10 * scale >= signed[1]);
            assert!(signed[1] + 1e-10 * scale >= signed[2]);
            let volume = det3(&h);
            if volume.abs() > 1e-8 * scale * scale * scale {
                assert_eq!(signed[2].is_sign_negative(), volume.is_sign_negative());
            }
        }
    }

    #[test]
    fn near_ties_keep_the_cluster_projector() {
        for gap in [1e-3, 1e-6, 1e-9, 1e-12, 1e-15] {
            let mut a = [[0.0; 4]; 4];
            a[0][0] = 1.0;
            a[1][1] = 1.0 - gap;
            a[2][2] = 0.25;
            a[3][3] = -0.5;
            check_block(&a, 4, "near tie");
            let h = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0 - gap]];
            check_horn(&h, "horn near tie");
        }
    }

    #[test]
    fn random_blocks_and_covariances_match_binary128() {
        let mut mix = Mix(23);
        for n in 1..=4 {
            for _ in 0..12 {
                let mut a = [[0.0; 4]; 4];
                for i in 0..n {
                    for j in i..n {
                        a[i][j] = mix.signed();
                    }
                }
                check_block(&a, n, "random block");
            }
        }
        for _ in 0..16 {
            let h = [0, 1, 2].map(|_| [0, 1, 2].map(|_| mix.signed()));
            check_horn(&h, "random horn");
        }
    }

    #[test]
    fn a_graded_gram_keeps_the_small_eigenvalue() {
        for ratio in [1e-4, 1e-8, 1e-12] {
            let s = 1e-6;
            let c = sqrt_f64(1.0 - s * s);
            let d1 = 1.0;
            let d2 = ratio;
            let a00 = c * c * d1 + s * s * d2;
            let a01 = c * s * (d2 - d1);
            let a11 = s * s * d1 + c * c * d2;
            let mut a = [[0.0; 4]; 4];
            a[0][0] = a00;
            a[0][1] = a01;
            a[1][1] = a11;
            a[2][2] = 0.3;
            a[3][3] = 0.05;
            let got = frame_symmetric_eigen(&a, 4);
            let reference = reference_spectrum(&a, 4);
            let scale = max_abs(a.into_iter().flatten()).max(1e-300);
            let mut small = f64::MAX;
            let mut small_ref = 0.0;
            for k in 0..4 {
                let err = (got.values[k] - reference.values[k]).abs();
                assert!(err <= bound_of(scale), "ratio {ratio:e} err {err:e}");
                if reference.values[k].abs() < small {
                    small = reference.values[k].abs();
                    small_ref = reference.values[k];
                }
            }
            let got_small = got
                .values
                .iter()
                .copied()
                .min_by(|x, y| x.abs().total_cmp(&y.abs()))
                .unwrap_or(0.0);
            let relative = (got_small - small_ref).abs() / small;
            assert!(
                relative < 1e-8,
                "ratio {ratio:e} relative {relative:e} got {got_small:e} ref {small_ref:e}"
            );
        }
    }

    #[test]
    fn extreme_scales_match_the_unit_matrix() {
        let mut a = [[0.0; 4]; 4];
        a[0][0] = 1.2;
        a[0][1] = -0.4;
        a[0][2] = 0.2;
        a[1][1] = 0.7;
        a[1][3] = 0.1;
        a[2][2] = -0.3;
        a[2][3] = 0.05;
        a[3][3] = 0.4;
        let base = frame_symmetric_eigen(&a, 4);
        for exponent in [-200, -20, 20, 200, 700, 900] {
            let scaled = a.map(|row| row.map(|x| ldexp_f64(x, exponent)));
            let got = frame_symmetric_eigen(&scaled, 4);
            assert_eq!(got.vectors, base.vectors, "2^{exponent}");
            for k in 0..4 {
                assert_eq!(
                    got.values[k],
                    ldexp_f64(base.values[k], exponent),
                    "2^{exponent}"
                );
            }
        }
        let huge = [[f64::MAX; 4]; 4];
        let s = frame_symmetric_eigen(&huge, 4);
        assert!(s.values.iter().all(|x| !x.is_nan()));
        assert!(s.vectors.as_flattened().iter().all(|x| x.is_finite()));
        let tiny = f64::from_bits(1);
        let s = frame_symmetric_eigen(&[[tiny; 4]; 4], 4);
        assert!(s.values.iter().all(|x| x.is_finite()));
    }

    #[test]
    #[allow(clippy::excessive_precision)]
    fn a_subnormal_block_keeps_its_directions() {
        let s = ldexp_f64(1.0, -1070);
        let mut a = [[0.0; 4]; 4];
        a[0][0] = s;
        a[0][1] = 2.0 * s;
        a[0][2] = 3.0 * s;
        a[1][1] = 2.5 * s;
        a[1][2] = 3.5 * s;
        a[2][2] = 4.0 * s;
        let got = frame_symmetric_eigen(&a, 3);
        let expect_values: [f64; 4] = [
            6.7686993480250777e-322,
            -1.4821969375237396e-323,
            -6.9169190417774516e-323,
            0.0,
        ];
        let expect = [
            [
                0.43036819934149684,
                0.55491171043765819,
                0.7119383446722829,
                0.0,
            ],
            [
                0.42919819741872456,
                -0.81965313743005863,
                0.37941750306697636,
                0.0,
            ],
            [
                0.79408571346428036,
                0.14227342661303297,
                -0.59091975068676694,
                0.0,
            ],
            [0.0, 0.0, 0.0, 1.0],
        ];
        for k in 0..4 {
            let scale = expect_values[k].abs();
            let err = (got.values[k] - expect_values[k]).abs();
            assert!(
                scale == 0.0 && got.values[k] == 0.0 || err <= 1e-9 * scale,
                "value {k} got {} expect {}",
                got.values[k],
                expect_values[k]
            );
            let overlap = dot(&got.vectors[k], &expect[k]).abs();
            assert!(overlap >= 1.0 - 1e-6, "vector {k} overlap {overlap}");
        }
    }

    fn check_horn(h: &[[f64; 3]; 3], label: &str) {
        let key = horn_key(h);
        let got = frame_horn_spectrum(h);
        let scale = max_abs(key.into_iter().flatten()).max(1e-300);
        let reference = reference_spectrum(&key, 4);
        for k in 0..4 {
            let err = (got.values[k] - reference.values[k]).abs();
            assert!(
                err <= bound_of(scale),
                "{label} value {k} err {err:e} scale {scale:e}"
            );
        }
        let residual = residual_norm(&key, &got);
        assert!(
            residual <= bound_of(scale),
            "{label} residual {residual:e} scale {scale:e}"
        );
        assert_projector(&got, &reference, 4, scale, label);
        assert!(got.values.windows(2).all(|w| w[0] >= w[1]), "{label}");
    }

    fn check_block(a: &[[f64; 4]; 4], n: usize, label: &str) {
        let got = frame_symmetric_eigen(a, n);
        let mut stored = [[0.0; 4]; 4];
        for i in 0..n {
            for j in i..n {
                stored[i][j] = a[i][j];
                stored[j][i] = a[i][j];
            }
        }
        let scale = max_abs((0..n).flat_map(|i| (0..n).map(move |j| stored[i][j]))).max(1e-300);
        let reference = reference_spectrum(&stored, n);
        for k in 0..n {
            let err = (got.values[k] - reference.values[k]).abs();
            assert!(
                err <= bound_of(scale),
                "{label} n {n} value {k} err {err:e} scale {scale:e}"
            );
        }
        for k in n..4 {
            assert_eq!(got.values[k], 0.0, "{label}");
            assert_eq!(got.vectors[k], IDENTITY[k], "{label}");
        }
        let residual = residual_norm(&stored, &got);
        assert!(residual <= bound_of(scale), "{label} residual {residual:e}");
        assert_projector(&got, &reference, n, scale, label);
        assert!(got.values[..n].windows(2).all(|w| w[0] >= w[1]), "{label}");
    }

    fn residual_norm(a: &[[f64; 4]; 4], s: &FrameSpectrum) -> f64 {
        let mut worst = 0.0f64;
        for k in 0..4 {
            if !s.values[k].is_finite() {
                continue;
            }
            let mut norm = 0.0;
            for i in 0..4 {
                let mut product = 0.0;
                for j in 0..4 {
                    product += a[i][j] * s.vectors[k][j];
                }
                let miss = product - s.values[k] * s.vectors[k][i];
                norm += miss * miss;
            }
            worst = worst.max(sqrt_f64(norm));
        }
        worst
    }

    fn assert_projector(
        got: &FrameSpectrum,
        reference: &RefSpectrum,
        n: usize,
        scale: f64,
        label: &str,
    ) {
        let gap = 1e-7 * scale;
        let mut start = 0;
        while start < n {
            let mut end = start + 1;
            while end < n && (reference.values[end - 1] - reference.values[end]).abs() <= gap {
                end += 1;
            }
            let left = projector(&got.vectors, start, end);
            let right = projector(&reference.vectors, start, end);
            let mut miss = 0.0f64;
            for i in 0..4 {
                for j in 0..4 {
                    miss = miss.max((left[i][j] - right[i][j]).abs());
                }
            }
            assert!(
                miss <= 1e-7,
                "{label} projector {miss:e} cluster {start}..{end}"
            );
            start = end;
        }
    }

    fn projector(vectors: &[[f64; 4]; 4], start: usize, end: usize) -> [[f64; 4]; 4] {
        let mut p = [[0.0; 4]; 4];
        for vector in &vectors[start..end] {
            for i in 0..4 {
                for j in 0..4 {
                    p[i][j] += vector[i] * vector[j];
                }
            }
        }
        p
    }

    struct RefSpectrum {
        values: [f64; 4],
        vectors: [[f64; 4]; 4],
    }

    fn reference_spectrum(a: &[[f64; 4]; 4], n: usize) -> RefSpectrum {
        let mut m = [[Binary128::ZERO; 4]; 4];
        for i in 0..n {
            for j in 0..n {
                m[i][j] = Binary128::from_f64(a[i][j]);
            }
        }
        let mut v = [[Binary128::ZERO; 4]; 4];
        for i in 0..4 {
            v[i][i] = Binary128::ONE;
        }
        let tol = Binary128::from_f64(1e-28);
        for _ in 0..48 {
            for p in 0..n {
                for q in (p + 1)..n {
                    reference_rotate(&mut m, &mut v, n, p, q);
                }
            }
            if reference_done(&m, n, tol) {
                break;
            }
        }
        let mut order = [0usize, 1, 2, 3];
        for i in 1..n {
            let mut j = i;
            while j > 0 && m[order[j]][order[j]].gt(m[order[j - 1]][order[j - 1]]) {
                order.swap(j, j - 1);
                j -= 1;
            }
        }
        let mut spectrum = RefSpectrum {
            values: [0.0; 4],
            vectors: IDENTITY,
        };
        for k in 0..n {
            let column = order[k];
            let mut e = [0.0; 4];
            for row in 0..4 {
                e[row] = v[row][column].to_f64();
            }
            spectrum.values[k] = m[column][column].to_f64();
            spectrum.vectors[k] = orient(e);
        }
        spectrum
    }

    fn reference_done(m: &[[Binary128; 4]; 4], n: usize, tol: Binary128) -> bool {
        for p in 0..n {
            let left = m[p][p].abs().sqrt();
            for q in (p + 1)..n {
                let coupling = m[p][q].abs();
                if coupling.is_zero() {
                    continue;
                }
                let limit = tol.mul(left).mul(m[q][q].abs().sqrt());
                if coupling.gt(limit) {
                    return false;
                }
            }
        }
        true
    }

    fn reference_rotate(
        m: &mut [[Binary128; 4]; 4],
        v: &mut [[Binary128; 4]; 4],
        n: usize,
        p: usize,
        q: usize,
    ) {
        let apq = m[p][q];
        if apq.is_zero() {
            return;
        }
        let two = Binary128::TWO;
        let one = Binary128::ONE;
        let app = m[p][p];
        let aqq = m[q][q];
        let theta = aqq.sub(app).div(two.mul(apq));
        let root = theta.mul(theta).add(one).sqrt();
        let tangent = if theta.ge(Binary128::ZERO) {
            one.div(theta.add(root))
        } else {
            one.div(root.sub(theta)).neg()
        };
        let cosine = one.div(one.add(tangent.mul(tangent)).sqrt());
        let sine = tangent.mul(cosine);
        let update = tangent.mul(apq);
        m[p][p] = app.sub(update);
        m[q][q] = aqq.add(update);
        m[p][q] = Binary128::ZERO;
        m[q][p] = Binary128::ZERO;
        for r in 0..n {
            if r == p || r == q {
                continue;
            }
            let x = m[r][p];
            let y = m[r][q];
            let next_p = cosine.mul(x).sub(sine.mul(y));
            let next_q = sine.mul(x).add(cosine.mul(y));
            m[r][p] = next_p;
            m[p][r] = next_p;
            m[r][q] = next_q;
            m[q][r] = next_q;
        }
        for row in v.iter_mut() {
            let x = row[p];
            let y = row[q];
            row[p] = cosine.mul(x).sub(sine.mul(y));
            row[q] = sine.mul(x).add(cosine.mul(y));
        }
    }
}
