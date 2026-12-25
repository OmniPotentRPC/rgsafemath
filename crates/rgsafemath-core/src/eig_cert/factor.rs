// MIT License
// Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>

//! Cholesky factor of a positive definite matrix `B`, with one rounding for each sum.
//!
//! The rows and columns of `B` are scaled with `d_i = 1 / sqrt(B_ii)`. If `r` rounds an exact
//! value once, the factor `L` has the entries
//!
//! ```text
//! L_jj = sqrt(r(d_j B_jj d_j - sum_{k<j} L_jk^2))
//! L_ij = r(d_i B_ij d_j - sum_{k<j} L_ik L_jk) / L_jj    for i > j
//! ```
//!
//! # Tiles
//!
//! [`Tiles`] computes eight rows and eight columns at a time. Every entry has a [`Raised`] sum,
//! which takes four operations for a product and decides most of the roundings.
//! [`Tiles::settle`] computes the entries that it leaves open. These are zeros, and entries that
//! are tiny next to their products.
//!
//! The certificate needs a bound for the products. In a positive definite matrix no
//! `d_i B_ij d_j` and no row of `L` is longer than one, but for a few roundings. Where one is,
//! [`Tiles`] gives up. [`by_columns`] then goes through the columns with exact sums, and it
//! finds the first pivot that is not positive.

use super::{ExactGevError, TRIPLE_BASE, TRIPLE_LIMBS, add_exact_prod, add_exact_triple};
use crate::eft::two_prod_fma;
use crate::exact::round_signed;
use crate::lanes::packed::{Eight, Job, dispatch, fused};
use crate::lanes::raised::{Errors, Raised, Scale};
use crate::lanes::sum::{dot, has_product, per_lane, underflow};
use crate::siam::sqrt_f64;
use alloc::{vec, vec::Vec};

/// Products between two calls of [`Raised::settle`].
const DEPTH: usize = 256;

/// Bound for each `|d_i B_ij d_j|`, and for the sum of the squares in each row of `L`.
const LIMIT: f64 = 1.5;

/// The scale of all sums, see [`Raised`]. The magnitudes of the products for an entry add up to
/// little more than `2 LIMIT`, so that no partial sum comes near `TOP / 2`.
const TOP: f64 = 8.0;

/// The rows of `L`, with zeros above the diagonal, and the scales `d`.
pub(super) struct SpdFactor {
    pub(super) d: Vec<f64>,
    pub(super) l: Vec<f64>,
}

impl SpdFactor {
    /// Overwrites `y` with about `L^-1 y`.
    pub(super) fn forward(&self, y: &mut [f64]) {
        let n = self.d.len();
        for i in 0..n {
            let row = &self.l[i * n..][..=i];
            let (done, rest) = y.split_at_mut(i);
            rest[0] = (rest[0] - dot(&row[..i], done).value()) / row[i];
        }
    }

    /// Overwrites `y` with about `L^-T y`.
    pub(super) fn backward(&self, y: &mut [f64]) {
        let n = self.d.len();
        for i in (0..n).rev() {
            let row = &self.l[i * n..][..=i];
            let (rest, done) = y.split_at_mut(i);
            done[0] /= row[i];
            for (y, l) in rest.iter_mut().zip(row) {
                *y -= l * done[0];
            }
        }
    }

    /// About `B^-1 r`. Nothing is promised for the errors.
    pub(super) fn solve(&self, r: &[f64]) -> Vec<f64> {
        let mut y: Vec<f64> = self.d.iter().zip(r).map(|(d, r)| d * r).collect();
        self.forward(&mut y);
        self.backward(&mut y);
        for (y, d) in y.iter_mut().zip(&self.d) {
            *y *= d;
        }
        y
    }
}

/// Factors the lower triangle of `mat`, which has `n` rows.
pub(super) fn factor_spd(mat: &[f64], n: usize) -> Result<SpdFactor, ExactGevError> {
    let d = scales(mat, n)?;
    // A CPU without a fused multiply-add is faster with exact sums.
    let tiles = if fused() {
        dispatch(Tiles { mat, d: &d, n })
    } else {
        None
    };
    let l = match tiles {
        Some((l, _)) => l,
        None => by_columns(mat, &d, n)?,
    };
    Ok(SpdFactor { d, l })
}

fn scales(mat: &[f64], n: usize) -> Result<Vec<f64>, ExactGevError> {
    let mut d = vec![0.0_f64; n];
    for i in 0..n {
        let diag = mat[i * n + i];
        if !diag.is_finite() || diag <= 0.0 {
            return Err(ExactGevError::NonPositiveOverlap);
        }
        d[i] = 1.0 / sqrt_f64(diag);
    }
    Ok(d)
}

/// `d_i B_ij d_j` less the products of `pairs`, rounded once.
///
/// A running `f64` subtraction rounds `1 - c^2` to the wrong side of a tie
/// when `c = 1 - 2^{-27}`, and the resulting pivot makes `||r||_{B^{-1}}`
/// smaller than the distance to the spectrum.
fn chol_dot(di: f64, bij: f64, dj: f64, pairs: impl Iterator<Item = (f64, f64)>) -> f64 {
    let mut acc = [0_u64; TRIPLE_LIMBS];
    add_exact_triple(&mut acc, di, bij, dj);
    for (lik, ljk) in pairs {
        add_exact_prod(&mut acc, -lik, ljk, TRIPLE_BASE);
    }
    round_signed(acc, TRIPLE_BASE)
}

/// The rows of `L`, computed column by column from exact sums.
fn by_columns(mat: &[f64], d: &[f64], n: usize) -> Result<Vec<f64>, ExactGevError> {
    let mut l = vec![0.0_f64; n * n];
    let mut nz_j: Vec<(usize, f64)> = Vec::with_capacity(n);
    for j in 0..n {
        nz_j.clear();
        let j_row = j * n;
        for k in 0..j {
            let ljk = l[j_row + k];
            if ljk != 0.0 {
                nz_j.push((k, ljk));
            }
        }
        let sum_at = |l: &[f64], i: usize| {
            let pairs = nz_j.iter().map(|&(k, ljk)| (l[i * n + k], ljk));
            chol_dot(d[i], mat[i * n + j], d[j], pairs)
        };
        let sum = sum_at(&l, j);
        if !sum.is_finite() || sum <= 0.0 {
            return Err(ExactGevError::PivotBreakdown(j));
        }
        let ljj = sqrt_f64(sum);
        l[j_row + j] = ljj;
        for i in (j + 1)..n {
            let dot = sum_at(&l, i);
            if dot != 0.0 {
                let entry = dot / ljj;
                if !entry.is_finite() {
                    return Err(ExactGevError::PivotBreakdown(j));
                }
                l[i * n + j] = entry;
            }
        }
    }
    Ok(l)
}

/// The matrix and its scales.
#[derive(Clone, Copy)]
struct Tiles<'a> {
    mat: &'a [f64],
    d: &'a [f64],
    n: usize,
}

/// What there is of `L`, and zeros for the rest.
struct Partial {
    /// By rows.
    l: Vec<f64>,
    /// Strip `g` has rows `8 g` to `8 g + 7`, as one vector for each of its `8 g + 8` columns.
    /// It begins at [`start`]`(g)`.
    strips: Vec<[f64; 8]>,
    /// How many entries [`Tiles::settle`] has computed.
    settled: usize,
}

fn start(strip: usize) -> usize {
    4 * strip * (strip + 1)
}

/// Subtracts products from eight sums, `C` of them at a time.
///
/// `rows` and `columns` have one vector for each inner index. Sum `c` takes in the products of
/// each vector of `rows` with number `c` in that of `columns`.
#[inline(always)]
fn subtract<E: Eight, const C: usize>(
    sums: &mut [Raised<E, false>; 8],
    rows: &[[f64; 8]],
    columns: &[[f64; 8]],
) {
    let (parts, _) = sums.as_chunks_mut::<C>();
    for (at, part) in parts.iter_mut().enumerate() {
        let mut now = *part;
        for (rows, columns) in rows.chunks(DEPTH).zip(columns.chunks(DEPTH)) {
            for now in &mut now {
                *now = now.settle();
            }
            for (row, column) in rows.iter().zip(columns) {
                let row = -E::load(row);
                let (column, _) = column.as_chunks::<C>();
                for (now, &factor) in now.iter_mut().zip(&column[at]) {
                    *now = now.add_product(row, E::splat(factor));
                }
            }
        }
        for now in &mut now {
            *now = now.settle();
        }
        *part = now;
    }
}

impl Tiles<'_> {
    /// Computes the entries where the rows of strip `strip` meet the columns `8 column` to
    /// `8 column + 7`.
    ///
    /// Before column `8 from`, one of the factors of each product is zero. `squares` has the sum
    /// of the squares for each row, and it is returned with those of the new entries. There is
    /// nothing to return if the matrix cannot be positive definite.
    #[inline(always)]
    fn tile<E: Eight, const C: usize>(
        self,
        partial: &mut Partial,
        [strip, column]: [usize; 2],
        from: usize,
        mut squares: E,
    ) -> Option<E> {
        let Self { mat, d, n } = self;
        let Partial { l, strips, settled } = partial;
        let (row, col) = (8 * strip, 8 * column);
        let (rows, columns) = ((n - row).min(8), (n - col).min(8));
        let (above, now) = strips.split_at_mut(start(strip));
        let (before, tile) = now.split_at_mut(col);
        let before = &*before;
        // The rows of `L` for these columns, up to the diagonal tile and with it. On the
        // diagonal they are the rows of this strip, and the tile is the one to compute.
        let (others, corner) = if column < strip {
            let (others, corner) = above[start(column)..][..col + 8].split_at(col);
            (others, Some(corner))
        } else {
            (before, None)
        };

        // Two products for the entry of the matrix, and at most seven with columns of this tile.
        let products = col + 9;
        let errors = Errors::new::<false>(products, products.min(DEPTH), 1);
        let scale = Scale::new(E::splat(TOP), errors);
        let mut sums = [Raised::new(scale); 8];
        let mut left = [0.0; 8];
        left[..rows].copy_from_slice(&d[row..row + rows]);
        let left = E::load(&left);
        let mut within = E::splat_bits(u64::MAX);
        for c in 0..columns {
            let mut b = [0.0; 8];
            let first = if corner.is_some() { 0 } else { c };
            for r in first..rows {
                b[r] = mat[(row + r) * n + col + c];
            }
            let right = E::splat(d[col + c]);
            let (hi, lo) = left.two_prod(E::load(&b));
            within = within.and((hi * right).abs_within(LIMIT));
            sums[c] = sums[c].add_product(hi, right).add_product(lo, right);
        }
        if !within.all_negative() {
            return None;
        }
        subtract::<E, C>(&mut sums, &before[8 * from..], &others[8 * from..]);

        for c in 0..columns {
            let [low, high] = sums[c].ends(scale);
            let (mut x, mut y) = ([0.0; 8], [0.0; 8]);
            low.store(&mut x);
            high.store(&mut y);
            let first = if corner.is_some() { 0 } else { c };
            for r in first..rows {
                if x[r] != y[r] {
                    x[r] = self.settle(l, [row + r, col + c]);
                    *settled += 1;
                }
            }

            let root = match corner {
                Some(corner) => corner[c][c],
                None if x[c] > 0.0 => sqrt_f64(x[c]),
                None => return None,
            };
            (E::load(&x) / E::splat(root)).store(&mut x);
            if corner.is_none() {
                x[..c].fill(0.0);
                x[c] = root;
            }
            x[rows..].fill(0.0);
            let entries = E::load(&x);
            squares = entries.fma(entries, squares);
            if !squares.abs_within(LIMIT).all_negative() {
                return None;
            }
            for r in first..rows {
                l[(row + r) * n + col + c] = x[r];
            }
            tile[c] = x;
            let factors = corner.map_or(&tile[c], |corner| &corner[c]);
            for later in c + 1..columns {
                sums[later] = sums[later].add_product(-entries, E::splat(factors[later]));
            }
        }
        Some(squares)
    }

    /// `d_i B_ij d_j - sum_{k<j} L_ik L_jk`, rounded once, and never `-0`. Both rows of `l` have
    /// their entries before column `j`.
    #[inline(never)]
    fn settle(self, l: &[f64], [i, j]: [usize; 2]) -> f64 {
        let Self { mat, d, n } = self;
        let (x, y) = (&l[i * n..][..j], &l[j * n..][..j]);
        let b = mat[i * n + j];
        if b == 0.0 && !has_product(x, y) {
            return 0.0;
        }
        // The sum of the products comes first, so this one has the other sign.
        let sum = dot(x, y).add_product3(two_prod_fma(-d[i], b), d[j]);
        match sum.rounded(per_lane(j) + 1, underflow(j + 1, d[j])) {
            Some(sum) => -sum,
            None => {
                let pairs = x.iter().copied().zip(y.iter().copied());
                chol_dot(d[i], b, d[j], pairs) + 0.0
            }
        }
    }
}

impl Job for Tiles<'_> {
    /// The rows of `L`, and how many entries needed more than the first certificate.
    type Out = Option<(Vec<f64>, usize)>;
    #[inline(always)]
    fn run<E: Eight>(self) -> Self::Out {
        let Self { mat, n, .. } = self;
        let strips = n.div_ceil(8);
        let mut partial = Partial {
            l: vec![0.0; n * n],
            strips: vec![[0.0; 8]; start(strips)],
            settled: 0,
        };
        // The first tile of each strip with an entry of the matrix. Those before it are zero in
        // `L` as well.
        let mut first = vec![strips; strips];
        for strip in 0..strips {
            for row in 8 * strip..n.min(8 * strip + 8) {
                let zeros = mat[row * n..][..row].iter().take_while(|&&b| b == 0.0);
                first[strip] = first[strip].min(zeros.count() / 8);
            }
            let mut squares = E::splat(0.0);
            for column in first[strip]..=strip {
                let (at, from) = ([strip, column], first[strip].max(first[column]));
                squares = if E::REGISTERS >= 32 {
                    self.tile::<E, 8>(&mut partial, at, from, squares)?
                } else {
                    self.tile::<E, 2>(&mut partial, at, from, squares)?
                };
            }
        }
        Some((partial.l, partial.settled))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lanes::packed::testing::{Bits, on_every_isa};

    fn two(exponent: i32) -> f64 {
        f64::from_bits(((1023 + exponent) as u64) << 52)
    }

    const KINDS: usize = 11;

    /// A symmetric matrix. Those of the last three kinds are not positive definite, or only just.
    fn matrix(bits: &mut Bits, n: usize, kind: usize) -> Vec<f64> {
        // Numbers between -1 and 1, and one matrix `G G^T / rank` of rank `n` or `n / 2`.
        let mut unit = |len: usize| -> Vec<f64> {
            (0..len)
                .map(|_| (bits.next() >> 11) as f64 * two(-52) - 1.0)
                .collect()
        };
        let rank = if matches!(kind, 1 | 8) {
            n.div_ceil(2)
        } else {
            n
        };
        let (g, v) = (unit(n * rank), unit(n));
        let gram = |i: usize, j: usize| {
            let products = g[i * rank..].iter().zip(&g[j * rank..]).take(rank);
            products.map(|(x, y)| x * y).sum::<f64>() / rank as f64
        };
        let short = |i: usize| (v[i] * 512.0).floor() / 1024.0;
        let entry = |i: usize, j: usize| {
            let (one, gap) = (f64::from(u8::from(i == j)), i - j);
            match kind {
                0 => gram(i, j) + one,
                // The second half of the pivots is near 1e-12. Next to the products so little is
                // left of an entry that the first certificate often fails.
                1 => gram(i, j) + 1e-12 * one,
                // One dense column. In all others the products cancel the entry of the matrix.
                2 if gap == 0 => 1.0,
                2 if j == 0 => short(i),
                2 => short(i) * short(j),
                // Rows that meet only in one column. Every other product there is half way
                // between two numbers.
                3 if gap == 0 => 1.0,
                3 if j == i - i % 12 => (1.0 + two(-26 - (i % 2) as i32)) * 0.25,
                // Zeros in two of three places.
                4 if gap % 3 == 0 => gram(i, j) + one,
                // A band.
                5 if gap < 4 => gram(i, j) + 2.0 * one,
                // Two blocks.
                6 if (i < n / 2) == (j < n / 2) => gram(i, j) + one,
                // Entries that decay below the smallest number, with rows of all sizes.
                7 => {
                    let size = |i: usize| two([0, 300, -510, 7, -40][i % 5]);
                    let decay = if gap < 32 {
                        two(-((gap * gap) as i32))
                    } else {
                        0.0
                    };
                    (decay * (1.0 + 1e-3 * v[i] * v[j]) + 0.01 * one) * size(i) * size(j)
                }
                8 => gram(i, j) + 1e-15 * one,
                9 if gap > 0 => 4.0 * gram(i, j),
                // All but one row and column are definite.
                10 if gap == 0 && i == n * 3 / 4 => 0.1 * gram(i, j),
                9 | 10 => gram(i, j) + one,
                _ => 0.0,
            }
        };
        let mut b = vec![0.0; n * n];
        for i in 0..n {
            for j in 0..=i {
                b[i * n + j] = entry(i, j);
                b[j * n + i] = entry(i, j);
            }
        }
        b
    }

    fn same(x: &[f64], y: &[f64]) -> bool {
        x.len() == y.len() && x.iter().zip(y).all(|(x, y)| x.to_bits() == y.to_bits())
    }

    /// Every kind of vector gives the bits of the exact sums. It gives up only where these find
    /// a pivot that is not positive.
    #[test]
    fn tiles_have_the_bits_of_the_exact_columns() {
        let mut bits = Bits(1);
        let sizes = [
            1, 2, 3, 7, 8, 9, 12, 15, 16, 17, 23, 24, 25, 31, 33, 40, 64, 65, 90,
        ];
        let mut counts = [[0; 2]; KINDS];
        for n in sizes {
            for (kind, [entries, settled]) in counts.iter_mut().enumerate() {
                let mat = matrix(&mut bits, n, kind);
                let Ok(d) = scales(&mat, n) else {
                    assert!(kind > 7, "n = {n}, kind {kind}");
                    assert!(factor_spd(&mat, n).is_err());
                    continue;
                };
                let want = by_columns(&mat, &d, n);
                assert!(want.is_ok() || kind > 7, "n = {n}, kind {kind}");
                for (isa, got) in on_every_isa(Tiles {
                    mat: &mat,
                    d: &d,
                    n,
                }) {
                    match (&got, &want) {
                        (Some((got, open)), Ok(want)) => {
                            assert!(same(got, want), "{isa}, n = {n}, kind {kind}");
                            *entries += n * (n + 1) / 2;
                            *settled += open;
                        }
                        _ => assert!(
                            got.is_none() && want.is_err(),
                            "{isa}, n = {n}, kind {kind}"
                        ),
                    }
                }
                match (factor_spd(&mat, n), want) {
                    (Ok(got), Ok(want)) => assert!(same(&got.l, &want) && same(&got.d, &d)),
                    (got, want) => assert_eq!(got.err(), want.err(), "n = {n}, kind {kind}"),
                }
            }
        }
        // The certificate decides ordinary entries. The others need more, and zeros always do.
        let [[entries, settled], near, zeros, ties, pattern, ..] = counts;
        assert!(entries > 200 * settled, "{counts:?}");
        for [entries, settled] in [zeros, pattern] {
            assert!(2 * settled > entries, "{counts:?}");
        }
        assert!(near[1] > 0 && ties[1] > 0, "{counts:?}");
    }

    /// More columns than there are products between two calls of `Raised::settle`.
    #[test]
    fn a_deep_factor_has_the_bits_of_the_exact_columns() {
        let n = DEPTH + 21;
        let mat = matrix(&mut Bits(2), n, 1);
        let d = scales(&mat, n).unwrap();
        let (got, want) = (factor_spd(&mat, n).unwrap(), by_columns(&mat, &d, n));
        assert!(same(&got.l, &want.unwrap()));
    }

    /// An entry of the matrix or a row of `L` may be of any size if there is no factor.
    #[test]
    fn a_matrix_that_is_not_definite_names_its_column() {
        let mut bits = Bits(3);
        for case in 0..200 {
            let n = 2 + case % 30;
            let mut mat = matrix(&mut bits, n, 0);
            let [i, j] = [1 + bits.next() as usize % (n - 1), bits.next() as usize];
            let j = j % i;
            let large = two([1, 2, 30, 500, 1023][case % 5]);
            (mat[i * n + j], mat[j * n + i]) = (large, large);
            let d = scales(&mat, n).unwrap();
            let want = by_columns(&mat, &d, n).unwrap_err();
            for (isa, got) in on_every_isa(Tiles {
                mat: &mat,
                d: &d,
                n,
            }) {
                assert!(got.is_none(), "{isa}, case {case}");
            }
            assert_eq!(factor_spd(&mat, n).err(), Some(want), "case {case}");
        }
    }
}
