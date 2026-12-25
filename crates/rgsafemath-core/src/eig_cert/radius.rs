// MIT License
// Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>

//! Intervals that are proven to contain an eigenvalue.
//!
//! `A` is symmetric, and `B` is symmetric and positive definite. For any number `lambda` and any
//! vector `x` but zero, some eigenvalue of `A x = lambda B x` is no further from `lambda` than
//!
//! ```text
//! sqrt(r^T B^-1 r / x^T B x)    with    r = A x - lambda B x.
//! ```
//!
//! [`Radii::radius`] is an upper bound of this distance. It covers all rounding errors, also those
//! of the bound itself.
//!
//! # A solver without a guarantee
//!
//! Any vector `w` gives, with `g = r - B w`,
//!
//! ```text
//! r^T B^-1 r = w^T (r + g) + g^T B^-1 g.
//! ```
//!
//! So `w` can come from a factor of `B` and from plain arithmetic. What they do wrong goes into
//! `g`, and `g` has certified bounds. The last term is of second order in these errors, so a
//! coarse bound of it is good enough.
//!
//! # A proof that `B` is positive definite
//!
//! The coarse bound needs a number below all eigenvalues of `B`. The factor of `B` gives none: a
//! factorization can complete when `B` has a small negative eigenvalue. So [`prove`] factors `B`
//! once more, with a diagonal that is lower by more than the rounding errors of a factor.
//!
//! # Matrices that are not symmetric
//!
//! They stand for `(A + A^T) / 2` and `(B + B^T) / 2`. The quadratic forms are the same for both,
//! and what differs in `A x`, `B x` and `B w` counts as an error.

use super::factor::{SpdFactor, factor_spd};
use super::{
    add_up, all_finite, div_up, ilogb_floor, is_symmetric, mul_up, next_down, next_up, sub_down,
};
use crate::eft::{fma_f64, unit_roundoff};
use crate::lanes::sum::{dot, per_lane, underflow};
use crate::siam::{blue_norm2, ldexp_f64, sqrt_f64};
use alloc::{vec, vec::Vec};

/// The smallest positive number.
const LEAST: f64 = f64::from_bits(1);

/// For every vector `h`, `h^T S^-1 h` is at most the sum of all `(d_i h_i)^2`, divided by `floor`.
struct Proof {
    d: Vec<f64>,
    floor: f64,
}

/// Bounds for the vectors of one pencil. `B` has the matrix `s` once or twice on its diagonal.
pub(super) struct Radii<'a> {
    a: &'a [f64],
    s: &'a [f64],
    /// A factor of `s`, which may have any errors.
    factor: &'a SpdFactor,
    /// Without a proof there is no bound.
    proof: Option<Proof>,
    /// Whether `a` and `s` are symmetric.
    symmetric: [bool; 2],
}

impl<'a> Radii<'a> {
    pub(super) fn new(a: &'a [f64], n: usize, s: &'a [f64], factor: &'a SpdFactor) -> Self {
        let symmetric = [is_symmetric(a, n), is_symmetric(s, factor.d.len())];
        Self {
            a,
            s,
            factor,
            proof: prove(s, factor, symmetric[1]),
            symmetric,
        }
    }

    /// An upper bound of the distance between `lambda` and the nearest eigenvalue.
    ///
    /// `residual` is `A x - lambda B x` and `overlap` is `x^T B x`, both rounded once. `lost` is
    /// zero where a zero in `residual` is exact.
    pub(super) fn radius(
        &self,
        x: &[f64],
        lambda: f64,
        [residual, lost]: [&[f64]; 2],
        overlap: f64,
    ) -> f64 {
        let Some(proof) = &self.proof else {
            return f64::INFINITY;
        };
        let m = proof.d.len();
        // How far the exact residual can be from the rounded one.
        let half_ulp = |(&r, &lost): (&f64, &f64)| match ilogb_floor(r) {
            Some(exponent) if exponent > -1022 => ldexp_f64(1.0, exponent - 53),
            None if lost == 0.0 => 0.0,
            _ => LEAST,
        };
        let mut off: Vec<f64> = residual.iter().zip(lost).map(half_ulp).collect();
        if !self.symmetric[0] {
            add_skew(self.a, x, 1.0, &mut off);
        }
        if !self.symmetric[1] {
            for (x, off) in x.chunks(m).zip(off.chunks_mut(m)) {
                add_skew(self.s, x, lambda.abs(), off);
            }
        }
        if !(all_finite(residual) && all_finite(&off) && overlap > 0.0) {
            return f64::INFINITY;
        }

        // With this power of two, the largest `d_i r_i` is near one.
        let sizes = residual.iter().zip(&off).zip(proof.d.iter().cycle());
        let Some(exponent) = sizes
            .filter_map(|((r, off), &d)| Some(ilogb_floor(r.abs().max(*off))? + ilogb_floor(d)?))
            .max()
        else {
            return 0.0;
        };
        let near: Vec<f64> = residual.iter().map(|&r| ldexp_f64(r, -exponent)).collect();
        for off in &mut off {
            *off = add_up(ldexp_f64(*off, -exponent), LEAST);
        }
        let mut square = 0.0;
        for (near, off) in near.chunks(m).zip(off.chunks(m)) {
            square = add_up(square, self.square(proof, near, off));
        }
        let length = next_down(sqrt_f64(next_down(overlap)));
        next_up(ldexp_f64(
            div_up(next_up(sqrt_f64(square)), length),
            exponent,
        ))
    }

    /// An upper bound of `r^T S^-1 r` for every `r` that differs from `near` by at most `off`.
    fn square(&self, proof: &Proof, near: &[f64], off: &[f64]) -> f64 {
        let n = near.len();
        let w = self.factor.solve(near);
        let mut wide = off.to_vec();
        if !self.symmetric[1] {
            // `w^T (S - S^T) w` is zero, so only the last term needs this.
            add_skew(self.s, &w, 1.0, &mut wide);
        }
        let [mut first, mut twice, mut last] = [0.0; 3];
        for (i, row) in self.s.chunks_exact(n).enumerate() {
            let [low, high] = dot(row, &w).ends(per_lane(n), underflow(n, 0.0));
            // Both ends of entry `i` of `g`.
            let low_g = next_down(near[i] - next_up(high));
            let high_g = next_up(near[i] - next_down(low));
            let factor = if w[i] < 0.0 {
                next_down(near[i] + low_g)
            } else {
                next_up(near[i] + high_g)
            };
            first = add_up(first, next_up(w[i] * factor));
            twice = add_up(twice, mul_up(off[i], w[i].abs()));
            let g = add_up(low_g.abs().max(high_g.abs()), wide[i]);
            let scaled = mul_up(proof.d[i], g);
            last = add_up(last, mul_up(scaled, scaled));
        }
        add_up(first, add_up(2.0 * twice, div_up(last, proof.floor)))
    }
}

/// Adds an upper bound of `scale * sum_j |m_ij - m_ji| |v_j|` to each `out_i`.
fn add_skew(mat: &[f64], v: &[f64], scale: f64, out: &mut [f64]) {
    let n = v.len();
    for (i, out) in out.iter_mut().enumerate() {
        let mut sum = 0.0;
        for (j, v) in v.iter().enumerate() {
            let skew = (mat[i * n + j] - mat[j * n + i]).abs();
            if skew != 0.0 {
                sum = add_up(sum, mul_up(next_up(skew), v.abs()));
            }
        }
        *out = add_up(*out, mul_up(sum, scale));
    }
}

/// Proves that `s` is positive definite. If `s` is not symmetric, this is about its symmetric part.
///
/// Let `T` be `s` with a diagonal that is lower by `part` of itself. If `D T D` has a factor, no
/// eigenvalue of `D T D` is below `-errors(n)`. The diagonal of `D s D` is at least one, so the
/// eigenvalues of `D s D` are larger by `part`.
///
/// `factor` only helps to choose `part`. It may have any errors.
fn prove(s: &[f64], factor: &SpdFactor, symmetric: bool) -> Option<Proof> {
    let n = factor.d.len();
    let errors = errors(n);
    let mut part = 0.5 * smallest_eigenvalue(s, factor).min(1.0);
    for _ in 0..3 {
        if !(part > errors) {
            return None;
        }
        if let Some(d) = lowered(s, n, part) {
            // The factorization reads only the lower triangle.
            let mut skew = vec![0.0; n];
            if !symmetric {
                add_skew(s, &d, 1.0, &mut skew);
            }
            let rows = skew.iter().zip(&d).map(|(&sum, &d)| mul_up(sum, d));
            let floor = sub_down(part, add_up(errors, rows.fold(0.0, f64::max)));
            return (floor > 0.0).then_some(Proof { d, floor });
        }
        part *= 0.125;
    }
    None
}

/// More than the norm of the difference between `L L^T` and the matrix that [`factor_spd`] has
/// factored, with its rows and columns scaled.
///
/// The roundings of a sum and of a division make an entry of `L L^T` below the diagonal wrong by at
/// most `2 u |L_ij| L_jj`, and those of a sum and of a square root make one on it wrong by
/// `3 u L_jj^2`. The rows of `L` are no longer than one, but for a few roundings. So the squares of
/// all errors add up to hardly more than `n (3 u)^2`.
fn errors(n: usize) -> f64 {
    3.01 * unit_roundoff() * sqrt_f64(n as f64)
}

/// The scales of a factor of `s`, whose diagonal is lower by `part` of itself or a little more.
fn lowered(s: &[f64], n: usize, part: f64) -> Option<Vec<f64>> {
    let mut lower = s.to_vec();
    for i in 0..n {
        let diagonal = &mut lower[i * n + i];
        *diagonal = next_down(fma_f64(-part, *diagonal, *diagonal));
    }
    Some(factor_spd(&lower, n).ok()?.d)
}

/// About the smallest eigenvalue of `s` with its rows and columns divided by the roots of the
/// diagonal. It is seldom much more than that.
fn smallest_eigenvalue(s: &[f64], factor: &SpdFactor) -> f64 {
    let n = factor.d.len();
    // The factor may belong to another scaling of the rows and columns.
    let scale: Vec<f64> = (0..n)
        .map(|i| factor.d[i] * sqrt_f64(s[i * n + i]))
        .collect();
    let mut y = vec![0.0; n];
    // The right-hand side has entries of one size, with the signs that let the solution grow.
    for i in 0..n {
        let row = &factor.l[i * n..][..=i];
        let sum = dot(&row[..i], &y[..i]).value();
        y[i] = -(sum + 1.0_f64.copysign(sum)) / row[i];
    }
    factor.backward(&mut y);
    for _ in 0..3 {
        let norm = blue_norm2(&y);
        for (y, scale) in y.iter_mut().zip(&scale) {
            *y = *y / norm * scale;
        }
        factor.forward(&mut y);
        factor.backward(&mut y);
        for (y, scale) in y.iter_mut().zip(&scale) {
            *y *= scale;
        }
    }
    1.0 / blue_norm2(&y)
}

#[cfg(test)]
mod tests {
    use super::super::{
        ExactGevError, sym_gev_subset_refine_block2_colmajor, sym_gev_subset_refine_colmajor,
    };
    use super::*;
    use crate::lanes::packed::testing::Bits;

    /// `2^exponent`.
    fn two(exponent: i32) -> f64 {
        ldexp_f64(1.0, exponent)
    }

    /// A number of `bits` bits between -1 and 1.
    fn short(bits: &mut Bits, count: u32) -> f64 {
        let half = 1_i64 << count;
        ((bits.next() % (2 * half as u64)) as i64 - half) as f64 / half as f64
    }

    /// The bound without any refinement, and the number that it is about.
    fn bound(a: &[f64], b: &[f64], x: &[f64]) -> Result<[f64; 2], ExactGevError> {
        let (mut x, mut lambda) = (x.to_vec(), [0.0]);
        let n = x.len();
        let report = sym_gev_subset_refine_colmajor(a, b, &mut x, &mut lambda, n, 1, 0, 0.0)?;
        assert_eq!(report.weyl_eig_bounds, report.kato_temple_bounds);
        Ok([report.weyl_eig_bounds[0], lambda[0]])
    }

    /// `B = L L^T` without any rounding, where the last diagonal entry of `L` is `2^-schur`, and a
    /// vector. For `A = e_n e_n^T`, the eigenvalues are `4^schur` and zero, and the vector mixes
    /// eigenvectors of both.
    fn known(bits: &mut Bits, n: usize, schur: i32, mix: f64) -> [Vec<f64>; 3] {
        let mut l = vec![0.0; n * n];
        for i in 0..n {
            for j in 0..i {
                l[i * n + j] = short(bits, 10);
            }
            l[i * n + i] = 0.5 + 0.5 * short(bits, 10).abs();
        }
        l[n * n - 1] = two(-schur);
        let mut b = vec![0.0; n * n];
        for i in 0..n {
            for j in 0..n {
                b[i * n + j] = (0..n).map(|k| l[i * n + k] * l[j * n + k]).sum();
            }
        }
        // `L^-T e_n`, whose square is one in the inner product of `B`.
        let mut x = vec![0.0; n];
        x[n - 1] = 1.0;
        for i in (0..n).rev() {
            x[i] /= l[i * n + i];
            for j in 0..i {
                x[j] -= l[i * n + j] * x[i];
            }
        }
        x[0] += mix / sqrt_f64(b[0]);
        let mut a = vec![0.0; n * n];
        a[n * n - 1] = 1.0;
        [a, b, x]
    }

    fn distance(lambda: f64, schur: i32) -> f64 {
        lambda.abs().min((lambda - two(2 * schur)).abs())
    }

    /// In these pencils a radius that ignores the errors of the factor is too short.
    #[test]
    fn a_radius_covers_the_errors_of_the_factor() {
        let cases = [
            (
                [0.8044643402099609, 0.9861011505126953, 0.9621216341677961],
                1.0531884212773128,
                [-614.579245531637, -490.00100182617746, 1024.000000043558],
                1048576.0000892065,
            ),
            (
                [0.02915668487548828, 0.9912586212158203, 0.17971726900870205],
                1.0053583151894625,
                [-11431.979617085786, -1748.7194474241032, 11585.237427609358],
                134217726.25408068,
            ),
            (
                [0.7071657180786133, 0.9236907958984375, 0.874397577838404],
                0.9510755580320098,
                [-80057.16431029706, -57994.629084377935, 131071.97600003584],
                17179862892.553972,
            ),
            (
                [0.12651634216308594, 0.7695865631103516, 0.5535003225123594],
                0.8037071059963962,
                [-745490.9889660728, -486084.3317211572, 1048601.4689974608],
                1099565040783.6326,
            ),
            (
                [0.4172706604003906, 0.9150886535644531, 0.7279480070523469],
                0.9824328236104976,
                [-3104346.9533338556, -1757525.2906382096, 4193814.093399799],
                17588076649998.78,
            ),
            (
                [0.6068611145019531, 0.9899101257324219, 0.8643746169441318],
                1.089946009267032,
                [-12450619.912278432, -7053627.994300078, 16901727.766247828],
                285668401484352.9,
            ),
        ];
        let mut a = [0.0; 9];
        a[8] = 1.0;
        for ([b10, b20, b21], b22, x, largest) in cases {
            let b = [1.0, b10, b20, b10, 1.0, b21, b20, b21, b22];
            let [radius, lambda] = bound(&a, &b, &x).unwrap();
            let distance = lambda.min(largest - lambda);
            // The largest eigenvalue is rounded.
            assert!(radius >= distance - 1e-15 * largest, "{largest:e}");
            assert!(
                radius <= distance * 1.05,
                "{largest:e}: {radius:e}, {distance:e}"
            );
        }
    }

    #[test]
    fn a_radius_reaches_a_known_eigenvalue() {
        let mut bits = Bits(1);
        for case in 0..3000 {
            let n = 2 + case % 11;
            let schur = (case / 11 % 23) as i32;
            // With equal parts of both eigenvectors, no radius can be shorter than the distance.
            let mix = [1.0, -1.0, 0.25, 1e-6, -30.0][case % 5];
            let [mut a, mut b, mut x] = known(&mut bits, n, schur, mix);
            // Without its first part, `x` is a `v` with `v^T B v = 1`. The smallest eigenvalue of
            // `B` is at most `1 / v^T v`.
            let mut v = x.clone();
            v[0] -= mix / sqrt_f64(b[0]);
            let trace: f64 = (0..n).map(|i| b[i * n + i]).sum();
            let loss = unit_roundoff() * trace * v.iter().map(|v| v * v).sum::<f64>();
            if case % 3 == 0 {
                // A scaling of the unknowns changes no eigenvalue.
                for i in 0..n {
                    let exponent = bits.next() as i32 % 300;
                    x[i] *= two(-exponent);
                    for j in 0..n {
                        for mat in [&mut a, &mut b] {
                            mat[i * n + j] *= two(exponent);
                            mat[j * n + i] *= two(exponent);
                        }
                    }
                }
            }
            let Ok([radius, lambda]) = bound(&a, &b, &x) else {
                // `B` is singular but for the rounding errors.
                assert!(loss > 0.25, "case {case}: {loss:e}");
                continue;
            };
            let distance = distance(lambda, schur);
            assert!(radius >= distance, "case {case}: {radius:e} < {distance:e}");
            if mix.abs() == 1.0 && loss < 0.25 {
                // The bound is worse only by the square of the errors of a solution.
                let excess = 1e-9 + 4.0 * loss * loss;
                assert!(
                    radius <= distance * (1.0 + excess),
                    "case {case}: {radius:e}"
                );
            }
        }
    }

    /// Adds the same number above the diagonal as it takes away below.
    fn twist(bits: &mut Bits, mat: &mut [f64], n: usize, size: f64) {
        for i in 0..n {
            for j in 0..i {
                let skew = size * short(bits, 6);
                mat[i * n + j] -= skew;
                mat[j * n + i] += skew;
            }
        }
    }

    #[test]
    fn a_radius_is_about_the_symmetric_parts() {
        let mut bits = Bits(2);
        let mut finite = 0;
        for case in 0..600 {
            let (n, schur) = (2 + case % 7, (case / 7 % 12) as i32);
            let [mut a, mut b, x] = known(&mut bits, n, schur, 1.0);
            let size = two([-30, -20, -12, -4][case % 4]);
            if case % 3 != 0 {
                twist(&mut bits, &mut a, n, size);
            }
            if case % 3 != 1 {
                twist(&mut bits, &mut b, n, size);
            }
            // Without its symmetric part, the factorization may see a matrix that is not definite.
            let Ok([radius, lambda]) = bound(&a, &b, &x) else {
                continue;
            };
            let distance = distance(lambda, schur);
            assert!(radius >= distance, "case {case}: {radius:e} < {distance:e}");
            finite += usize::from(radius.is_finite());
        }
        assert!(finite > 300, "{finite}");
    }

    #[test]
    fn there_is_no_radius_without_a_proof() {
        let mut bits = Bits(3);
        let mut factored = 0;
        for case in 0..2000 {
            let n = 3 + case % 6;
            let [a, mut b, x] = known(&mut bits, n, 23, 1.0);
            // The last pivot of `B` is now zero, or it is negative.
            b[n * n - 1] -= two(-46) + [0.0, two(-50), two(-48)][case % 3];
            if let Ok([radius, _]) = bound(&a, &b, &x) {
                assert_eq!(radius, f64::INFINITY, "case {case}");
                factored += 1;
            }
        }
        assert!(factored > 100, "{factored}");
    }

    /// A factorization of a singular matrix can complete. It never does when the diagonal is lower
    /// by the bound of its errors.
    #[test]
    fn a_lowered_singular_matrix_has_no_factor() {
        let mut bits = Bits(5);
        let mut factored = 0;
        for case in 0..3000 {
            let n = 2 + case % 11;
            let [_, mut b, _] = known(&mut bits, n, 23, 0.0);
            b[n * n - 1] -= two(-46);
            factored += usize::from(factor_spd(&b, n).is_ok());
            assert!(lowered(&b, n, errors(n)).is_none(), "case {case}");
        }
        assert!(factored > 300, "{factored}");
    }

    #[test]
    fn a_wrong_factor_gives_no_wrong_radius() {
        let mut bits = Bits(4);
        let mut finite = [0; 4];
        for case in 0..800 {
            let (nb, schur) = (2 + case % 5, (case / 5 % 10) as i32);
            let n = 2 * nb;
            let [_, s, v] = known(&mut bits, nb, schur, 0.0);
            let mut a = vec![0.0; n * n];
            a[n * n - 1] = 1.0;
            // The eigenvectors are in different blocks.
            let mut x = vec![0.0; n];
            x[nb..].copy_from_slice(&v);
            x[case % nb] = 1.0 / sqrt_f64(s[(case % nb) * (nb + 1)]);
            let SpdFactor { mut d, l } = factor_spd(&s, nb).unwrap();
            let mut columns = vec![0.0; nb * nb];
            let kind = case % 4;
            for i in 0..nb {
                let error = [0.0, 1e-6, 1e-2, 1.0][kind] * short(&mut bits, 20);
                for j in 0..=i {
                    columns[j * nb + i] = l[i * nb + j] * (1.0 + 0.5 * error);
                }
                // Another scaling, with the factor that belongs to it.
                let scale = two((bits.next() % 9) as i32 - 4);
                d[i] *= scale;
                for j in 0..=i {
                    columns[j * nb + i] *= scale;
                }
            }
            let mut lambda = [0.0];
            let report = sym_gev_subset_refine_block2_colmajor(
                &a,
                &s,
                &columns,
                &d,
                &mut x,
                &mut lambda,
                nb,
                1,
                0,
                0.0,
            )
            .unwrap();
            let (radius, distance) = (report.weyl_eig_bounds[0], distance(lambda[0], schur));
            assert!(radius >= distance, "case {case}: {radius:e} < {distance:e}");
            assert!(
                kind > 0 || radius <= distance * (1.0 + 1e-9),
                "case {case}: {radius:e}"
            );
            finite[kind] += usize::from(radius.is_finite());
        }
        assert!(finite[..3].iter().all(|&finite| finite > 150), "{finite:?}");
    }

    #[test]
    fn a_radius_covers_a_residual_that_underflowed() {
        // The eigenvalue is a third of a power of two, and `A x - lambda B x` is below 2^-1080.
        let [radius, lambda] = bound(&[two(-1060)], &[3.0 * two(-62)], &[two(30)]).unwrap();
        assert_eq!(lambda, two(-998) / 3.0);
        assert!(
            radius >= next_up(two(-1052) / 3.0) && radius < two(-900),
            "{radius:e}"
        );
        // Here it is zero.
        let [radius, lambda] = bound(&[two(-1060)], &[two(-62)], &[two(30)]).unwrap();
        assert_eq!([radius, lambda], [0.0, two(-998)]);
    }
}
