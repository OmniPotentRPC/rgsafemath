// MIT License
// Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>

//! `A B` and `C - A B` where a chain of fused operations rounds nothing.
//!
//! All terms are multiples of the unit of a lattice. If the sums stay below `2^53` units, each of
//! them is a binary64 number. This is common for matrices of integers, and for numbers with few
//! digits. A product then takes one operation, and not the four of a sum with a certificate.

use crate::lanes::packed::{Eight, Job, dispatch};
use crate::shared::for_rows;
use alloc::vec;

/// Copies the start of `from`. After the end of it come zeros.
#[inline(always)]
fn copy_start<const C: usize>(from: &[f64], to: &mut [[f64; 8]; C]) {
    if let Some(from) = from.as_chunks().0.first_chunk() {
        *to = *from;
        return;
    }
    *to = [[0.0; 8]; C];
    for (to, from) in to.as_flattened_mut().iter_mut().zip(from) {
        *to = *from;
    }
}

/// Copies as many of eight numbers as `to` has room for.
#[inline(always)]
fn copy_eight(from: &[f64; 8], to: &mut [f64]) {
    if let Some(to) = to.first_chunk_mut() {
        *to = *from;
        return;
    }
    for (to, from) in to.iter_mut().zip(from) {
        *to = *from;
    }
}

/// Expected nanoseconds for a product on one core of a Ryzen 9 9950X.
const PRODUCT_NS: f64 = 0.016;

/// Rows of `B` that are copied at a time. The widest strip of them fits into the first cache
/// together with the rows of `A` and of the output that it meets.
const DEPTH: usize = 128;

/// Rows of the output that a thread computes at a time.
const ROWS: usize = 64;

/// Vectors in a row of the widest strip.
const WIDEST: usize = 3;

/// Nanoseconds that [`product`] is expected to take on one core.
pub(crate) fn expected_ns([m, k, n]: [usize; 3]) -> f64 {
    PRODUCT_NS * m as f64 * k as f64 * n.next_multiple_of(8) as f64
}

/// `C + sign A B`, or `sign A B` without `C`. Every sum of terms must be a binary64 number.
pub(super) fn product(
    (a, b, c): (&[f64], &[f64], Option<&[f64]>),
    sign: f64,
    sizes: [usize; 3],
    out: &mut [f64],
) {
    let [_, k, n] = sizes;
    let copy = || vec![[0.0; 8]; WIDEST.min(n.div_ceil(8)) * k.min(DEPTH)];
    for_rows(out, ROWS * n, expected_ns(sizes), copy, |copy, i, out| {
        if let Some(c) = c {
            let entries = &c[i * ROWS * n..];
            // A zero loses its sign.
            for (out, c) in out.iter_mut().zip(entries) {
                *out = c + 0.0;
            }
        } else {
            out.fill(0.0);
        }
        let a = &a[i * ROWS * k..];
        dispatch(Block {
            a,
            b,
            sign,
            k,
            n,
            copy,
            out,
        });
    });
}

/// Adds `sign A B` to some rows of the output.
struct Block<'a> {
    /// From the first of these rows on.
    a: &'a [f64],
    b: &'a [f64],
    sign: f64,
    k: usize,
    n: usize,
    /// Room for a strip of `B`.
    copy: &'a mut [[f64; 8]],
    out: &'a mut [f64],
}

impl Job for Block<'_> {
    type Out = ();
    #[inline(always)]
    fn run<E: Eight>(mut self) {
        for inner in (0..self.k).step_by(DEPTH) {
            let mut first = 0;
            while first < self.n {
                first += 8 * match (self.n - first).div_ceil(8) {
                    2 if E::REGISTERS >= 32 => self.strip::<E, 2>(inner, first),
                    3.. if E::REGISTERS >= 32 => self.strip::<E, 3>(inner, first),
                    _ => self.strip::<E, 1>(inner, first),
                };
            }
        }
    }
}

impl Block<'_> {
    /// Adds the products with the inner indices from `inner` on, at most [`DEPTH`] of them, to `C`
    /// vectors in each row, from the column `first` on. Returns `C`.
    #[inline(always)]
    fn strip<E: Eight, const C: usize>(&mut self, inner: usize, first: usize) -> usize {
        let Self { b, k, n, .. } = *self;
        let depth = DEPTH.min(k - inner);
        let width = (8 * C).min(n - first);
        let (copy, _) = self.copy.as_chunks_mut::<C>();
        for (t, copy) in copy[..depth].iter_mut().enumerate() {
            copy_start(&b[(inner + t) * n + first..][..width], copy);
            for eight in copy {
                (E::load(eight) * E::splat(self.sign)).store(eight);
            }
        }
        let rows = self.out.len() / n;
        let mut row = 0;
        while row < rows {
            row += match rows - row {
                // As many sums as there are registers for them.
                8.. if E::REGISTERS >= 32 => self.tile::<E, 8, C>(row, inner, first),
                6.. if E::REGISTERS < 32 => self.tile::<E, 6, C>(row, inner, first),
                4.. => self.tile::<E, 4, C>(row, inner, first),
                2.. => self.tile::<E, 2, C>(row, inner, first),
                _ => self.tile::<E, 1, C>(row, inner, first),
            };
        }
        C
    }

    /// The same for the `R` rows from `row` on, after the copy of `B`. Returns `R`.
    ///
    /// Every loop over rows and vectors has a constant number of steps. Only then do the sums stay
    /// in registers alone.
    #[inline(always)]
    fn tile<E: Eight, const R: usize, const C: usize>(
        &mut self,
        row: usize,
        inner: usize,
        first: usize,
    ) -> usize {
        let Self { a, k, n, .. } = *self;
        let depth = DEPTH.min(k - inner);
        let width = (8 * C).min(n - first);
        let (copy, _) = self.copy.as_chunks::<C>();
        let copy = &copy[..depth];
        let mut rows_a = [&a[..0]; R];
        let mut sums = [[E::splat(0.0); C]; R];
        for r in 0..R {
            rows_a[r] = &a[(row + r) * k + inner..][..depth];
            let mut start = [[0.0; 8]; C];
            copy_start(&self.out[(row + r) * n + first..][..width], &mut start);
            for c in 0..C {
                sums[r][c] = E::load(&start[c]);
            }
        }
        for t in 0..depth {
            for r in 0..R {
                let a = E::splat(rows_a[r][t]);
                for c in 0..C {
                    sums[r][c] = a.fma(E::load(&copy[t][c]), sums[r][c]);
                }
            }
        }
        for r in 0..R {
            let out = &mut self.out[(row + r) * n + first..][..width];
            for c in 0..C {
                let mut eight = [0.0; 8];
                sums[r][c].store(&mut eight);
                copy_eight(&eight, &mut out[8 * c..]);
            }
        }
        R
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cert::exact_dot_f64;
    use crate::exact::{ExactResidualEngine, Statistics, gemm_exact_residual_engine};
    use crate::lanes::packed::testing::{Bits, on_every_isa};
    use crate::siam::ldexp_f64;
    use alloc::vec::Vec;

    /// `C + sign A B` for few rows.
    #[derive(Clone, Copy)]
    struct Outputs<'a> {
        a: &'a [f64],
        b: &'a [f64],
        c: &'a [f64],
        sign: f64,
        k: usize,
        n: usize,
    }

    impl Job for Outputs<'_> {
        type Out = Vec<f64>;
        #[inline(always)]
        fn run<E: Eight>(self) -> Self::Out {
            let Self {
                a,
                b,
                c,
                sign,
                k,
                n,
            } = self;
            let mut out = c.to_vec();
            let block = Block {
                a,
                b,
                sign,
                k,
                n,
                copy: &mut vec![[0.0; 8]; WIDEST * DEPTH],
                out: &mut out,
            };
            block.run::<E>();
            out
        }
    }

    #[test]
    fn sums_of_integers_are_exact() {
        let mut bits = Bits(5);
        // Every number of rows and of vectors, with and without a part of a vector.
        for case in 0..240 {
            let (m, n) = (1 + case % 17, 1 + bits.next() as usize % 60);
            let k = 1 + bits.next() as usize % if case % 8 == 0 { 300 } else { 20 };
            let mut integers = |len: usize, digits: u32| -> Vec<f64> {
                let half = 1_i64 << (digits - 1);
                let one = |_| (bits.next() % (2 * half as u64)) as i64 - half;
                (0..len).map(one).map(|x| x as f64).collect()
            };
            // The sums need almost all of the 53 bits.
            let (a, b, c) = (
                integers(m * k, 20),
                integers(k * n, 23),
                integers(m * n, 51),
            );
            for sign in [1.0, -1.0] {
                let (mut want, mut want_product) = (Vec::new(), Vec::new());
                for (i, row) in a.chunks_exact(k).enumerate() {
                    for j in 0..n {
                        let column = b[j..].iter().step_by(n).map(|b| sign * b);
                        let column: Vec<f64> = column.collect();
                        let sum = exact_dot_f64(row, &column);
                        want_product.push(sum);
                        // Both numbers are integers below `2^52`.
                        want.push(sum + c[i * n + j]);
                    }
                }
                let outputs = Outputs {
                    a: &a,
                    b: &b,
                    c: &c,
                    sign,
                    k,
                    n,
                };
                for (isa, out) in on_every_isa(outputs) {
                    assert_eq!(out, want, "{isa}, {m}x{k}x{n}");
                }
                let mut out = vec![f64::NAN; m * n];
                product((&a, &b, Some(&c)), sign, [m, k, n], &mut out);
                assert_eq!(out, want, "{m}x{k}x{n}");
                product((&a, &b, None), sign, [m, k, n], &mut out);
                assert_eq!(out, want_product, "{m}x{k}x{n}");
            }
        }
    }

    /// Plain sums are only for lattices that fit into the digits and into the range of binary64.
    #[test]
    fn the_lattice_decides() {
        let sizes = [40, 40, 40];
        let mut bits = Bits(9);
        let mut integers = |digits: u32, exponent: i32| -> Vec<f64> {
            let one = |_| {
                // The highest one of the digits is never zero.
                let x = (1 << (digits - 1)) + bits.next() % (1 << (digits - 1));
                let sign = if bits.next().is_multiple_of(2) {
                    1.0
                } else {
                    -1.0
                };
                ldexp_f64(sign * x as f64, exponent)
            };
            (0..1600).map(one).collect()
        };
        // A product has `23 + digits` bits, and 40 of them need six more.
        for (digits, exponents, suits) in [
            (23, [0, 0], true),
            (24, [0, 0], true),
            (25, [0, 0], false),
            (23, [-600, -474], true),
            (24, [-600, -474], true),
            (23, [-600, -475], false),
            (24, [500, 470], true),
            (24, [500, 471], false),
        ] {
            let (a, b) = (integers(23, exponents[0]), integers(digits, exponents[1]));
            let what = alloc::format!("{digits} digits, {exponents:?}");
            let statistics = Statistics::new((&a, &b), (40, 40)).unwrap();
            assert_eq!(statistics.suits_plain_sums(sizes, None), suits, "{what}");

            // An entry of `C` takes one more bit, or it is too small or too large.
            let unit = exponents[0] + exponents[1];
            for (digits_c, above, fits) in [(40, 0, true), (20, -1, false), (20, 33, false)] {
                let c = integers(digits_c, unit + above);
                // Such numbers do not exist below `2^-1074` or above all finite ones.
                if unit + above < -1074 || !c.iter().all(|c| c.is_finite()) {
                    continue;
                }
                let suits = suits && digits == 23 && fits;
                assert_eq!(
                    statistics.suits_plain_sums(sizes, Some(&c)),
                    suits,
                    "{what}"
                );
                let residual = |engine| {
                    let mut out = vec![f64::NAN; 1600];
                    let done = gemm_exact_residual_engine(&a, &b, &c, 40, 40, 40, &mut out, engine);
                    done.unwrap();
                    out
                };
                let want = residual(ExactResidualEngine::DeferredDense);
                assert_eq!(residual(ExactResidualEngine::Auto), want, "{what}");
            }
        }
    }

    #[test]
    fn a_zero_has_no_sign() {
        let mut out = [f64::NAN; 2];
        for c in [None, Some(&[-0.0, 0.0][..])] {
            for sign in [1.0, -1.0] {
                product(
                    (&[-0.0, 1.0], &[1.0, 0.0, -0.0, 0.0], c),
                    sign,
                    [1, 2, 2],
                    &mut out,
                );
                assert_eq!(out.map(f64::to_bits), [0; 2]);
            }
        }
    }
}
