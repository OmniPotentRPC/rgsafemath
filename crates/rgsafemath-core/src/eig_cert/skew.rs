// MIT License
// Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>

//! What a matrix and its transpose have apart.
//!
//! The certificates are about symmetric matrices. One that is not symmetric stands for its
//! symmetric part, and what differs in its products with vectors widens the certificates.

use super::{add_up, mul_up};
use crate::eft::unit_roundoff;
use crate::lanes::Lanes;
use crate::lanes::packed::{Eight, Four, Job, dispatch};
use crate::shared::for_rows;
use alloc::vec;

/// Rows and columns of the blocks that are compared. Two of them fit into the first cache.
const BLOCK: usize = 32;

/// Whether a matrix with `n` rows is equal to its transpose. No matrix with a number that is not
/// finite is.
pub(crate) fn is_symmetric(mat: &[f64], n: usize) -> bool {
    let mut same = vec![false; n.div_ceil(BLOCK)];
    let ns = 0.3 * (n as f64) * (n as f64);
    let compare = |(): &mut (), block: usize, same: &mut [bool]| {
        let first = BLOCK * block;
        same[0] = dispatch(Rows { mat, n, first });
    };
    for_rows(&mut same, 1, ns, || (), compare);
    same.into_iter().all(|same| same)
}

/// Compares the rows of a block from row `first` on, up to the diagonal.
#[derive(Clone, Copy)]
struct Rows<'a> {
    mat: &'a [f64],
    n: usize,
    first: usize,
}

/// Four rows of four numbers.
#[inline(always)]
fn tile<F: Four>(mat: &[f64], n: usize, i: usize, j: usize) -> [F; 4] {
    let mut rows = [F::splat(0.0); 4];
    for (r, row) in rows.iter_mut().enumerate() {
        let (numbers, _) = mat[(i + r) * n + j..].as_chunks();
        *row = F::load(&numbers[0]);
    }
    rows
}

impl Job for Rows<'_> {
    type Out = bool;
    #[inline(always)]
    fn run<E: Eight>(self) -> bool {
        let Self { mat, n, first } = self;
        let last = n.min(first + BLOCK);
        if n < 4 {
            let at = |i: usize, j: usize| mat[i * n + j];
            return (0..n).all(|i| (0..=i).all(|j| at(i, j) - at(j, i) == 0.0));
        }
        for left in (0..=first).step_by(BLOCK) {
            // The sum of all distances is zero if every one of them is.
            let mut apart = [E::Half::splat(0.0); 4];
            for i in (first..last).step_by(4) {
                // The last rows of the matrix can be compared twice.
                let i = i.min(n - 4);
                // The tile at `(i, i)` is on the diagonal, and the others are to the left of it.
                let columns = (left..i.min(left + BLOCK)).step_by(4);
                for j in columns.chain((left == first).then_some(i)) {
                    let one = tile::<E::Half>(mat, n, i, j);
                    let other = E::Half::transpose(tile(mat, n, j, i));
                    for (apart, (x, y)) in apart.iter_mut().zip(one.into_iter().zip(other)) {
                        *apart = *apart + (x - y).abs();
                    }
                }
            }
            for apart in apart {
                if apart.array() != [0.0; 4] {
                    return false;
                }
            }
        }
        true
    }
}

/// Adds an upper bound of `scale * sum_j |m_ij - m_ji| |v_j|` to each `out_i`. For a matrix that
/// is not symmetric, `scale = 1/2` bounds what its symmetric part does otherwise to `v`.
pub(crate) fn add_skew(mat: &[f64], v: &[f64], scale: f64, out: &mut [f64]) {
    let n = v.len();
    // Each term has two roundings, and the sum has `n`. A product that underflows is too small by
    // less than `2^-1074`.
    let roundings = 1.0 + (2 * n + 16) as f64 * unit_roundoff();
    let underflow = n as f64 * f64::from_bits(1);
    for (block, out) in out.chunks_mut(8).enumerate() {
        let from = 8 * block;
        let mut sums = [0.0; 8];
        for (j, v) in v.iter().enumerate() {
            let column = &mat[j * n + from..][..out.len()];
            for (i, (sum, m_ji)) in sums.iter_mut().zip(column).enumerate() {
                *sum += (mat[(from + i) * n + j] - m_ji).abs() * v.abs();
            }
        }
        for (out, sum) in out.iter_mut().zip(sums) {
            let sum = add_up(mul_up(sum, roundings), underflow);
            *out = add_up(*out, mul_up(sum, scale));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lanes::packed::testing::{Bits, on_every_isa};
    use crate::repro::ReproAcc;
    use alloc::vec::Vec;

    fn symmetric(bits: &mut Bits, n: usize) -> Vec<f64> {
        let mut mat = vec![0.0; n * n];
        for i in 0..n {
            for j in 0..=i {
                mat[i * n + j] = bits.number(40);
                mat[j * n + i] = mat[i * n + j];
            }
        }
        mat
    }

    #[test]
    fn one_number_makes_a_matrix_unsymmetric() {
        let mut bits = Bits(1);
        let same = |mat: &[f64], n: usize| {
            let same = is_symmetric(mat, n);
            for (isa, rows) in on_every_isa(All { mat, n }) {
                assert_eq!(rows, same, "{isa}, n = {n}");
            }
            same
        };
        for n in (0..40).chain([63, 64, 65, 70, 97, 131]) {
            let mut mat = symmetric(&mut bits, n);
            assert!(same(&mat, n), "n = {n}");
            // Both zeros are the same number.
            if n > 1 {
                (mat[1], mat[n]) = (0.0, -0.0);
                assert!(same(&mat, n), "n = {n}");
            }
            for case in 0..n * n {
                // Every place of a small matrix, and some of a large one.
                let at = if n < 12 {
                    case
                } else {
                    bits.next() as usize % (n * n)
                };
                if at / n == at % n || case > 200 {
                    continue;
                }
                let number = mat[at];
                for other in [number.next_up(), -1.0, f64::INFINITY, f64::NAN] {
                    mat[at] = other;
                    assert!(!same(&mat, n), "n = {n}, place {at}: {other:e}");
                }
                mat[at] = number;
            }
        }
        for n in [1, 6, 40] {
            let mut mat = symmetric(&mut bits, n);
            mat[n * n - 1] = f64::NAN;
            assert!(!same(&mat, n), "n = {n}");
        }
    }

    /// All rows of a matrix.
    #[derive(Clone, Copy)]
    struct All<'a> {
        mat: &'a [f64],
        n: usize,
    }

    impl Job for All<'_> {
        type Out = bool;
        #[inline(always)]
        fn run<E: Eight>(self) -> bool {
            let Self { mat, n } = self;
            let mut same = true;
            for first in (0..n).step_by(BLOCK) {
                same &= Rows { mat, n, first }.run::<E>();
            }
            same
        }
    }

    #[test]
    fn a_skew_part_is_not_larger_than_its_bound() {
        let mut bits = Bits(2);
        for case in 0..400 {
            let n = 1 + case % 19;
            let spread = [2, 40, 500][case % 3];
            let mat: Vec<f64> = (0..n * n).map(|_| bits.number(spread)).collect();
            let v: Vec<f64> = (0..n).map(|_| bits.number(spread)).collect();
            let mut bound = vec![1.0; n];
            add_skew(&mat, &v, 0.5, &mut bound);
            for i in 0..n {
                // Twice the bound without the one before it, less the exact sum.
                let mut rest = ReproAcc::new();
                rest.add_prod(2.0, bound[i]);
                rest.add(-2.0);
                for j in 0..n {
                    let (x, y) = (mat[i * n + j], mat[j * n + i]);
                    let size = if x > y { v[j].abs() } else { -v[j].abs() };
                    rest.add_prod(-x, size);
                    rest.add_prod(y, size);
                }
                let rest = rest.finalize();
                assert!(rest >= 0.0, "case {case}, row {i}: {rest:e}");
                assert!(rest <= 1e-13 * bound[i], "case {case}, row {i}: {rest:e}");
            }
        }
        let mut infinite = [0.0; 2];
        add_skew(
            &[1.0, f64::MAX, -f64::MAX, 1.0],
            &[0.0; 2],
            0.5,
            &mut infinite,
        );
        assert_eq!(infinite, [f64::INFINITY; 2]);
    }
}
