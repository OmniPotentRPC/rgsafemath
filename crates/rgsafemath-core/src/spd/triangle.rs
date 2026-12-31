// MIT License
// Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>

//! Lower triangles in strips of eight rows.
//!
//! Strip `g` has the rows `8 g` to `8 g + 7`, as one vector for each of its `8 g + 8` columns. The
//! numbers above the diagonal and below the last row are zeros. The strips follow one another in
//! one slice, so that all loops read their factors from the first to the last.
//!
//! An entry of a Cholesky factor or of a solution is a number, less some products, divided by a
//! pivot. [`subtract`] takes the products from eight rows and up to eight columns of such numbers
//! at a time. Each of them loses its products one by one, in the order of the inner index. This
//! holds for all vectors, blocks and threads, so none of them changes a bit.

use crate::lanes::packed::{Eight, Job, dispatch};
use crate::lanes::{Lanes, two_sum};
use crate::shared::for_rows;
use crate::siam::sqrt_f64;
use alloc::{vec, vec::Vec};

/// Strips whose columns are computed together, first in these strips and then in all strips
/// below. Threads share the strips below. The strips above have what they read, and so many of
/// them fit into the second-level cache.
const BLOCK: usize = 4;

/// Nanoseconds for one product.
pub(super) fn product_ns(twice: bool) -> f64 {
    if twice { 0.3 } else { 0.07 }
}

/// Where strip `g` begins.
fn start(g: usize) -> usize {
    4 * g * (g + 1)
}

/// A lower triangle.
#[derive(Clone, Debug)]
pub(super) struct Triangle {
    order: usize,
    strips: Vec<[f64; 8]>,
}

impl Triangle {
    /// The triangle with these entries in the rows `i` and columns `j <= i`.
    pub(super) fn from_fn(order: usize, entry: impl Fn(usize, usize) -> f64 + Sync) -> Self {
        let mut strips = vec![[0.0; 8]; start(order.div_ceil(8))];
        let ns = 0.5 * (order as f64) * (order as f64);
        for_rows(
            &mut split(&mut strips),
            1,
            ns,
            || (),
            |(), g, strip| {
                for (j, column) in strip[0].iter_mut().enumerate() {
                    let rows = (order - 8 * g).min(8);
                    for (r, x) in column[..rows].iter_mut().enumerate() {
                        if 8 * g + r >= j {
                            *x = entry(8 * g + r, j);
                        }
                    }
                }
            },
        );
        Self { order, strips }
    }

    pub(super) fn order(&self) -> usize {
        self.order
    }

    /// The entry in row `i` and column `j <= i`.
    #[inline(always)]
    pub(super) fn at(&self, i: usize, j: usize) -> f64 {
        self.strips[start(i / 8) + j][i % 8]
    }

    /// Row-wise 1-norm sums of the symmetric matrix with this triangle. Each sum goes along one
    /// row, from its first entry to its last.
    pub(super) fn row_abs_sums(&self) -> Vec<f64> {
        let count = self.order.div_ceil(8);
        let mut out = vec![0.0; self.order];
        let ns = 0.5 * (self.order as f64) * (self.order as f64);
        for_rows(
            &mut out,
            8,
            ns,
            || (),
            |(), g, rows| {
                let mut sums = [0.0_f64; 8];
                for column in &self.strips[start(g)..][..8 * g] {
                    for (sum, x) in sums.iter_mut().zip(column) {
                        *sum += x.abs();
                    }
                }
                for h in g..count {
                    let tile = &self.strips[start(h) + 8 * g..][..8];
                    for t in 0..8 {
                        for (r, sum) in sums.iter_mut().enumerate() {
                            let entry = tile[r][t].abs();
                            // On the diagonal, one of these two is a zero or both are the same.
                            *sum += if h == g {
                                entry.max(tile[t][r].abs())
                            } else {
                                entry
                            };
                        }
                    }
                }
                for (dst, src) in rows.iter_mut().zip(sums) {
                    *dst = src;
                }
            },
        );
        out
    }

    /// 1-norm of the symmetric matrix with this triangle. Each sum goes along one row, from its
    /// first entry to its last.
    #[cfg(test)]
    pub(super) fn symmetric_norm(&self) -> f64 {
        self.row_abs_sums().into_iter().fold(0.0, f64::max)
    }

    /// Appends `b` new rows to an already-factored Cholesky triangle and factors only the new
    /// rows, keeping every existing entry untouched.
    ///
    /// `entry(i, j)` is evaluated for `old_n <= i < old_n + b` and `0 <= j <= i`.
    /// On a non-positive or non-finite pivot, the triangle is restored to its exact prior state.
    pub(super) fn append_and_border<const TWICE: bool>(
        &mut self,
        b: usize,
        entry: impl Fn(usize, usize) -> f64 + Sync,
    ) -> Result<(), (usize, f64)> {
        if b == 0 {
            return Ok(());
        }
        let old_n = self.order;
        let new_n = old_n + b;
        if old_n == 0 {
            let mut fresh = Self::from_fn(new_n, entry);
            fresh.factor::<TWICE>()?;
            *self = fresh;
            return Ok(());
        }

        let old_strips = old_n.div_ceil(8);
        let new_strips = new_n.div_ceil(8);
        let old_rem = old_n % 8;
        let tail_g = old_strips - 1;
        let tail_start = start(tail_g);
        let tail_len = 8 * tail_g + 8;
        let saved_tail = if old_rem != 0 {
            self.strips[tail_start..tail_start + tail_len].to_vec()
        } else {
            Vec::new()
        };

        let old_strip_elems = self.strips.len();
        self.strips.resize(start(new_strips), [0.0; 8]);

        if old_rem != 0 {
            let new_cols = (new_n - 8 * tail_g).min(8);
            for (j, col) in self.strips[tail_start..tail_start + 8 * tail_g + new_cols]
                .iter_mut()
                .enumerate()
            {
                for (r, slot) in col[old_rem..new_cols].iter_mut().enumerate() {
                    let row = 8 * tail_g + old_rem + r;
                    if row >= j {
                        *slot = entry(row, j);
                    }
                }
            }
        }

        if old_strips < new_strips {
            let new_tail = &mut self.strips[old_strip_elems..];
            let mut tail_strips = split_from(new_tail, old_strips);
            let ns = 0.5 * ((new_n - old_n) as f64) * ((new_n + old_n) as f64);
            for_rows(
                &mut tail_strips,
                1,
                ns,
                || (),
                |(), idx, strip| {
                    let g = old_strips + idx;
                    let rows = (new_n - 8 * g).min(8);
                    for (j, column) in strip[0].iter_mut().enumerate() {
                        for (r, x) in column[..rows].iter_mut().enumerate() {
                            if 8 * g + r >= j {
                                *x = entry(8 * g + r, j);
                            }
                        }
                    }
                },
            );
        }

        let res = (|| -> Result<(), (usize, f64)> {
            if old_rem != 0 {
                let new_cols = (new_n - 8 * tail_g).min(8);
                let mut strips = split(&mut self.strips);
                let (above, rest) = strips.split_at_mut(tail_g);
                let strip = &mut *rest[0];
                dispatch(BorderPartialStrip::<TWICE> {
                    above,
                    strip,
                    saved: &saved_tail,
                    old_rem,
                    new_cols,
                })?;
            }

            if old_strips < new_strips {
                let mut strips = split(&mut self.strips);
                {
                    let (done, rest) = strips.split_at_mut(old_strips);
                    let done = &*done;
                    let entries = 64.0 * (old_strips * rest.len()) as f64;
                    let ns = product_ns(TWICE) * entries * (4 * old_strips) as f64;
                    for_rows(
                        rest,
                        1,
                        ns,
                        || (),
                        |(), _, strip| {
                            let strip = &mut *strip[0];
                            dispatch(Below::<TWICE> {
                                above: done,
                                strip,
                                from: 0,
                            });
                        },
                    );
                }

                for from in (old_strips..strips.len()).step_by(BLOCK) {
                    let end = strips.len().min(from + BLOCK);
                    let (above, below) = strips.split_at_mut(end);
                    dispatch(Corner::<TWICE> {
                        strips: above,
                        from,
                        order: new_n,
                    })?;
                    let entries = 64.0 * ((end - from) * below.len()) as f64;
                    let ns = product_ns(TWICE) * entries * (4 * (from + end)) as f64;
                    let above = &*above;
                    for_rows(
                        below,
                        1,
                        ns,
                        || (),
                        |(), _, strip| {
                            let strip = &mut *strip[0];
                            dispatch(Below::<TWICE> { above, strip, from });
                        },
                    );
                }
            }
            Ok(())
        })();

        match res {
            Ok(()) => {
                self.order = new_n;
                Ok(())
            }
            Err(err) => {
                if old_rem != 0 {
                    self.strips[tail_start..tail_start + tail_len].copy_from_slice(&saved_tail);
                }
                self.strips.truncate(old_strip_elems);
                Err(err)
            }
        }
    }

    /// Replaces the triangle of a symmetric matrix by that of its Cholesky factor, with sums in
    /// `TWICE` the working precision or in plain arithmetic.
    ///
    /// The error is the first column with a pivot that is not finite and positive, and the square
    /// of this pivot.
    pub(super) fn factor<const TWICE: bool>(&mut self) -> Result<(), (usize, f64)> {
        let order = self.order;
        let mut strips = split(&mut self.strips);
        for from in (0..strips.len()).step_by(BLOCK) {
            let end = strips.len().min(from + BLOCK);
            let (above, below) = strips.split_at_mut(end);
            dispatch(Corner::<TWICE> {
                strips: above,
                from,
                order,
            })?;
            let entries = 64.0 * ((end - from) * below.len()) as f64;
            let ns = product_ns(TWICE) * entries * (4 * (from + end)) as f64;
            let above = &*above;
            for_rows(
                below,
                1,
                ns,
                || (),
                |(), _, strip| {
                    let strip = &mut *strip[0];
                    dispatch(Below::<TWICE> { above, strip, from });
                },
            );
        }
        Ok(())
    }

    /// Replaces the columns of `y` by the solutions `x` of `L x = y`, with sums in twice the
    /// working precision.
    ///
    /// If `y` has fewer rows than the triangle `L`, only the first rows and columns of `L` count.
    /// All rows of `y` before strip `first` are zeros.
    pub(super) fn solve<const W: usize>(&self, y: &mut [[f64; W]], first: usize) {
        let strips = &self.strips;
        dispatch(Solve { strips, y, first });
    }

    /// Replaces rows `8 * first..self.order` of `y` by the solutions `x` of `L^T x = y` in place,
    /// reading `L` directly without storing a reversed copy.
    ///
    /// Each entry subtracts `L_{k, i} x_k` for `k = n - 1` down to `i + 1` in twice the working
    /// precision, matching [`crate::packed_trsm_dot2`] bit for bit.
    pub(super) fn solve_transpose<const W: usize>(&self, y: &mut [[f64; W]], first: usize) {
        debug_assert_eq!(y.len(), self.order);
        let strips = &self.strips;
        let order = self.order;
        dispatch(SolveTranspose {
            strips,
            order,
            y,
            first,
        });
    }

    /// Replaces `x` by `L L^T x`, in plain arithmetic.
    pub(super) fn multiply_symmetric(&self, x: &mut [f64]) {
        debug_assert_eq!(x.len(), self.order);
        let mut y = vec![0.0; self.order];
        for (g, rows) in x.chunks(8).enumerate() {
            for (sum, column) in y.iter_mut().zip(&self.strips[start(g)..][..8 * g + 8]) {
                *sum += column.iter().zip(rows).map(|(l, x)| l * x).sum::<f64>();
            }
        }
        for (g, rows) in x.chunks_mut(8).enumerate() {
            let mut sums = [0.0; 8];
            for (y, column) in y.iter().zip(&self.strips[start(g)..][..8 * g + 8]) {
                for (sum, l) in sums.iter_mut().zip(column) {
                    *sum += l * y;
                }
            }
            rows.copy_from_slice(&sums[..rows.len()]);
        }
    }

    /// Rigorous outward upper bounds `(max_j L_jj^2, ||L||_F^2, ||H||_F^2)` for a completed
    /// Cholesky factor, where `H_ij = |L_ij| L_jj` for `i > j`.
    ///
    /// Returns `None` if any diagonal entry is not positive and finite, any entry exceeds `2^240`
    /// in magnitude, or any accumulated bound overflows.
    pub(super) fn dot2_error_metrics(&self) -> Option<(f64, f64, f64)> {
        // 2^240 keeps L_ij^2 <= 2^480 and L_jj^2 * sum_{i>j} L_ij^2 <= n * 2^960 < f64::MAX
        // for all n <= 2^25.
        const L_LIMIT: f64 = f64::from_bits((1023_u64 + 240) << 52);
        let n = self.order;
        let count = n.div_ceil(8);
        let mut diag_sq = vec![0.0_f64; n];
        let mut col_off_sq = vec![0.0_f64; n];

        for g in 0..count {
            let rows_g = (n - 8 * g).min(8);
            let strip = &self.strips[start(g)..][..8 * g + 8];
            for (j, col) in strip[..8 * g].iter().enumerate() {
                let mut acc = col_off_sq[j];
                for &x in &col[..rows_g] {
                    let ax = x.abs();
                    if !(ax.is_finite() && ax <= L_LIMIT) {
                        return None;
                    }
                    acc = add_up_nonneg(acc, mul_up_nonneg(ax, ax));
                }
                col_off_sq[j] = acc;
            }
            for j_off in 0..rows_g {
                let j = 8 * g + j_off;
                let col = &strip[8 * g + j_off];
                let d = col[j_off];
                if !(d.is_finite() && d > 0.0 && d <= L_LIMIT) {
                    return None;
                }
                diag_sq[j] = mul_up_nonneg(d, d);
                let mut acc = col_off_sq[j];
                for &x in &col[j_off + 1..rows_g] {
                    let ax = x.abs();
                    if !(ax.is_finite() && ax <= L_LIMIT) {
                        return None;
                    }
                    acc = add_up_nonneg(acc, mul_up_nonneg(ax, ax));
                }
                col_off_sq[j] = acc;
            }
        }

        let mut diag_max_sq = 0.0_f64;
        let mut frob_sq = 0.0_f64;
        let mut h_frob_sq = 0.0_f64;
        for (&d2, &off2) in diag_sq.iter().zip(&col_off_sq) {
            if d2 > diag_max_sq {
                diag_max_sq = d2;
            }
            frob_sq = add_up_nonneg(frob_sq, add_up_nonneg(d2, off2));
            h_frob_sq = add_up_nonneg(h_frob_sq, mul_up_nonneg(d2, off2));
        }
        if diag_max_sq.is_finite() && frob_sq.is_finite() && h_frob_sq.is_finite() {
            Some((diag_max_sq, frob_sq, h_frob_sq))
        } else {
            None
        }
    }
}

/// Rigorous upper bound on `a + b` for nonnegative finite operands.
#[inline(always)]
pub(super) fn add_up_nonneg(a: f64, b: f64) -> f64 {
    if a == 0.0 {
        b
    } else if b == 0.0 {
        a
    } else {
        (a + b).next_up()
    }
}

/// Rigorous upper bound on `a * b` for nonnegative finite operands.
#[inline(always)]
pub(super) fn mul_up_nonneg(a: f64, b: f64) -> f64 {
    if a == 0.0 || b == 0.0 {
        0.0
    } else {
        (a * b).next_up()
    }
}

/// The strips of a triangle.
fn split(mut all: &mut [[f64; 8]]) -> Vec<&mut [[f64; 8]]> {
    let mut strips = Vec::new();
    while !all.is_empty() {
        let (strip, rest) = all.split_at_mut(8 * strips.len() + 8);
        strips.push(strip);
        all = rest;
    }
    strips
}

/// The strips starting at strip index `first`.
fn split_from(mut all: &mut [[f64; 8]], first: usize) -> Vec<&mut [[f64; 8]]> {
    let mut strips = Vec::new();
    let mut g = first;
    while !all.is_empty() {
        let (strip, rest) = all.split_at_mut(8 * g + 8);
        strips.push(strip);
        all = rest;
        g += 1;
    }
    strips
}

/// A number in each lane, less products.
///
/// `TWICE` gives the `Dot2` of Ogita, Rump and Oishi (SIAM J. Sci. Comput. 26, 1955, 2005), which
/// is about as good as a sum in twice the working precision.
#[derive(Clone, Copy)]
struct Sum<E, const TWICE: bool> {
    s: E,
    /// The sum of all that is rounded away in `s`. Zero without `TWICE`.
    c: E,
}

impl<E: Lanes, const TWICE: bool> Sum<E, TWICE> {
    #[inline(always)]
    fn new(s: E) -> Self {
        let c = E::splat(0.0);
        Self { s, c }
    }

    #[inline(always)]
    fn add_product(self, a: E, b: E) -> Self {
        if !TWICE {
            let s = self.s + a * b;
            return Self { s, c: self.c };
        }
        let (h, r) = a.two_prod(b);
        let (s, q) = two_sum(self.s, h);
        let c = self.c + (q + r);
        Self { s, c }
    }

    #[inline(always)]
    fn value(self) -> E {
        if TWICE { self.s + self.c } else { self.s }
    }
}

/// Subtracts from sum `c` the products of `rows[k]` with number `c` of `columns[k]`, for one `k`
/// after the other.
#[inline(always)]
fn subtract<E: Eight, const TWICE: bool, const W: usize>(
    sums: &mut [Sum<E, TWICE>; W],
    rows: &[[f64; 8]],
    columns: &[[f64; W]],
) {
    if W == 1 {
        subtract_from_each::<E, TWICE, W, 1>(sums, rows, columns);
    } else if E::REGISTERS >= 32 {
        subtract_from_each::<E, TWICE, W, 8>(sums, rows, columns);
    } else if TWICE {
        subtract_from_each::<E, TWICE, W, 2>(sums, rows, columns);
    } else {
        subtract_from_each::<E, TWICE, W, 4>(sums, rows, columns);
    }
}

/// [`subtract`] for `C` sums at a time, which stay in registers.
#[inline(always)]
fn subtract_from_each<E: Eight, const TWICE: bool, const W: usize, const C: usize>(
    sums: &mut [Sum<E, TWICE>; W],
    rows: &[[f64; 8]],
    columns: &[[f64; W]],
) {
    let (parts, _) = sums.as_chunks_mut::<C>();
    for (at, part) in parts.iter_mut().enumerate() {
        let mut now = *part;
        for (row, column) in rows.iter().zip(columns) {
            let row = -E::load(row);
            let (column, _) = column.as_chunks::<C>();
            for (now, &factor) in now.iter_mut().zip(&column[at]) {
                *now = now.add_product(row, E::splat(factor));
            }
        }
        *part = now;
    }
}

/// Like [`subtract`], iterating `rows` and `columns` in reverse order.
#[inline(always)]
fn subtract_rev<E: Eight, const TWICE: bool, const W: usize>(
    sums: &mut [Sum<E, TWICE>; W],
    rows: &[[f64; 8]],
    columns: &[[f64; W]],
) {
    if W == 1 {
        subtract_rev_from_each::<E, TWICE, W, 1>(sums, rows, columns);
    } else if E::REGISTERS >= 32 {
        subtract_rev_from_each::<E, TWICE, W, 8>(sums, rows, columns);
    } else if TWICE {
        subtract_rev_from_each::<E, TWICE, W, 2>(sums, rows, columns);
    } else {
        subtract_rev_from_each::<E, TWICE, W, 4>(sums, rows, columns);
    }
}

#[inline(always)]
fn subtract_rev_from_each<E: Eight, const TWICE: bool, const W: usize, const C: usize>(
    sums: &mut [Sum<E, TWICE>; W],
    rows: &[[f64; 8]],
    columns: &[[f64; W]],
) {
    let (parts, _) = sums.as_chunks_mut::<C>();
    for (at, part) in parts.iter_mut().enumerate() {
        let mut now = *part;
        for (row, column) in rows.iter().zip(columns).rev() {
            let row = -E::load(row);
            let (column, _) = column.as_chunks::<C>();
            for (now, &factor) in now.iter_mut().zip(&column[at]) {
                *now = now.add_product(row, E::splat(factor));
            }
        }
        *part = now;
    }
}

/// The entries of `tile`, less the products of what is before it in its strip.
#[inline(always)]
fn sums<E: Eight, const TWICE: bool>(
    tile: &[[f64; 8]],
    before: &[[f64; 8]],
    columns: &[[f64; 8]],
) -> [Sum<E, TWICE>; 8] {
    let mut sums = [Sum::new(E::splat(0.0)); 8];
    for (sum, tile) in sums.iter_mut().zip(tile) {
        *sum = Sum::new(E::load(tile));
    }
    subtract(&mut sums, before, columns);
    sums
}

/// Computes the entries of `strip` in the columns of the strips of `above`, from number `from` on.
#[inline(always)]
fn tiles<E: Eight, const TWICE: bool>(
    above: &[&mut [[f64; 8]]],
    strip: &mut [[f64; 8]],
    from: usize,
) {
    for (g, above) in above.iter().enumerate().skip(from) {
        let (others, corner) = above.split_at(8 * g);
        let (before, rest) = strip.split_at_mut(8 * g);
        let tile = &mut rest[..8];
        let mut sums = sums::<E, TWICE>(tile, before, others);
        for c in 0..8 {
            let entries = sums[c].value() / E::splat(corner[c][c]);
            entries.store(&mut tile[c]);
            for later in c + 1..8 {
                sums[later] = sums[later].add_product(-entries, E::splat(corner[c][later]));
            }
        }
    }
}

/// Computes the entries of `strip` in the tile on the diagonal, which has `columns` columns.
#[inline(always)]
fn diagonal<E: Eight, const TWICE: bool>(
    strip: &mut [[f64; 8]],
    columns: usize,
) -> Result<(), (usize, f64)> {
    let first = strip.len() - 8;
    let (before, tile) = strip.split_at_mut(first);
    let mut sums = sums::<E, TWICE>(tile, before, before);
    for c in 0..columns {
        let mut x = [0.0; 8];
        sums[c].value().store(&mut x);
        let value = x[c];
        if !(value > 0.0 && value.is_finite()) {
            return Err((first + c, value));
        }
        let root = sqrt_f64(value);
        (E::load(&x) / E::splat(root)).store(&mut x);
        x[..c].fill(0.0);
        x[c] = root;
        tile[c] = x;
        let entries = E::load(&x);
        for later in c + 1..columns {
            sums[later] = sums[later].add_product(-entries, E::splat(x[later]));
        }
    }
    Ok(())
}

/// Computes the strips from number `from` on in the columns from `8 from` on.
struct Corner<'s, 'a, const TWICE: bool> {
    strips: &'s mut [&'a mut [[f64; 8]]],
    from: usize,
    order: usize,
}

impl<const TWICE: bool> Job for Corner<'_, '_, TWICE> {
    type Out = Result<(), (usize, f64)>;
    #[inline(always)]
    fn run<E: Eight>(self) -> Self::Out {
        for g in self.from..self.strips.len() {
            let (above, rest) = self.strips.split_at_mut(g);
            let strip = &mut *rest[0];
            tiles::<E, TWICE>(above, strip, self.from);
            diagonal::<E, TWICE>(strip, (self.order - 8 * g).min(8))?;
        }
        Ok(())
    }
}

/// [`tiles`] of one strip.
struct Below<'s, 'a, const TWICE: bool> {
    above: &'s [&'a mut [[f64; 8]]],
    strip: &'s mut [[f64; 8]],
    from: usize,
}

impl<const TWICE: bool> Job for Below<'_, '_, TWICE> {
    type Out = ();
    #[inline(always)]
    fn run<E: Eight>(self) {
        tiles::<E, TWICE>(self.above, self.strip, self.from);
    }
}

/// Factors rows `old_rem..new_cols` inside a partially populated boundary strip while preserving
/// already-factored rows `0..old_rem` bit for bit.
struct BorderPartialStrip<'s, 'a, const TWICE: bool> {
    above: &'s [&'a mut [[f64; 8]]],
    strip: &'s mut [[f64; 8]],
    saved: &'s [[f64; 8]],
    old_rem: usize,
    new_cols: usize,
}

impl<const TWICE: bool> Job for BorderPartialStrip<'_, '_, TWICE> {
    type Out = Result<(), (usize, f64)>;
    #[inline(always)]
    fn run<E: Eight>(self) -> Self::Out {
        tiles::<E, TWICE>(self.above, self.strip, 0);
        let first = self.strip.len() - 8;
        for (dst, src) in self.strip[..first].iter_mut().zip(&self.saved[..first]) {
            dst[..self.old_rem].copy_from_slice(&src[..self.old_rem]);
            dst[self.new_cols..].fill(0.0);
        }

        let (before, tile) = self.strip.split_at_mut(first);
        let saved_tile = &self.saved[first..];
        let mut sums = sums::<E, TWICE>(tile, before, before);

        for c in 0..self.old_rem {
            let root = saved_tile[c][c];
            let mut x = [0.0; 8];
            (sums[c].value() / E::splat(root)).store(&mut x);
            x[..self.old_rem].copy_from_slice(&saved_tile[c][..self.old_rem]);
            x[self.new_cols..].fill(0.0);
            tile[c] = x;
            let entries = E::load(&x);
            for later in c + 1..self.new_cols {
                sums[later] = sums[later].add_product(-entries, E::splat(x[later]));
            }
        }

        for c in self.old_rem..self.new_cols {
            let mut x = [0.0; 8];
            sums[c].value().store(&mut x);
            let value = x[c];
            if !(value > 0.0 && value.is_finite()) {
                return Err((first + c, value));
            }
            let root = sqrt_f64(value);
            (E::load(&x) / E::splat(root)).store(&mut x);
            x[..c].fill(0.0);
            x[c] = root;
            x[self.new_cols..].fill(0.0);
            tile[c] = x;
            let entries = E::load(&x);
            for later in c + 1..self.new_cols {
                sums[later] = sums[later].add_product(-entries, E::splat(x[later]));
            }
        }
        Ok(())
    }
}

/// See [`Triangle::solve`].
struct Solve<'a, const W: usize> {
    strips: &'a [[f64; 8]],
    y: &'a mut [[f64; W]],
    first: usize,
}

impl<const W: usize> Job for Solve<'_, W> {
    type Out = ();
    #[inline(always)]
    fn run<E: Eight>(self) {
        let Self { strips, y, first } = self;
        for g in first..y.len().div_ceil(8) {
            let (before, corner) = strips[start(g)..][..8 * g + 8].split_at(8 * g);
            let (done, now) = y.split_at_mut(8 * g);
            let rows = now.len().min(8);
            let now = &mut now[..rows];
            // One sum for each column of `y`, with its rows in the lanes.
            let mut sums = [Sum::<E, true>::new(E::splat(0.0)); W];
            for (c, sum) in sums.iter_mut().enumerate() {
                let mut column = [0.0; 8];
                for (x, now) in column.iter_mut().zip(&*now) {
                    *x = now[c];
                }
                *sum = Sum::new(E::load(&column));
            }
            subtract(&mut sums, &before[8 * first..], &done[8 * first..]);
            for (r, now) in now.iter_mut().enumerate() {
                let entries = -E::load(&corner[r]);
                for (now, sum) in now.iter_mut().zip(&mut sums) {
                    let mut x = [0.0; 8];
                    sum.value().store(&mut x);
                    *now = x[r] / corner[r][r];
                    *sum = sum.add_product(entries, E::splat(*now));
                }
            }
        }
    }
}

/// See [`Triangle::solve_transpose`].
struct SolveTranspose<'a, const W: usize> {
    strips: &'a [[f64; 8]],
    order: usize,
    y: &'a mut [[f64; W]],
    first: usize,
}

impl<const W: usize> Job for SolveTranspose<'_, W> {
    type Out = ();
    #[inline(always)]
    fn run<E: Eight>(self) {
        let Self {
            strips,
            order,
            y,
            first,
        } = self;
        let count = order.div_ceil(8);
        for g in (first..count).rev() {
            let rows_g = (order - 8 * g).min(8);
            let (now, after) = y[8 * g..].split_at_mut(rows_g);
            let mut sums = [Sum::<E, true>::new(E::splat(0.0)); W];
            for (c, sum) in sums.iter_mut().enumerate() {
                let mut column = [0.0; 8];
                for (x, row) in column.iter_mut().zip(&*now) {
                    *x = row[c];
                }
                *sum = Sum::new(E::load(&column));
            }
            for h in (g + 1..count).rev() {
                let rows_h = (order - 8 * h).min(8);
                let tile = &strips[start(h) + 8 * g..][..8];
                let mut transposed = [[0.0_f64; 8]; 8];
                for (t, dst) in transposed[..rows_h].iter_mut().enumerate() {
                    for (r, slot) in dst.iter_mut().enumerate() {
                        *slot = tile[r][t];
                    }
                }
                let y_h = &after[8 * (h - g - 1)..][..rows_h];
                subtract_rev(&mut sums, &transposed[..rows_h], y_h);
            }
            let corner = &strips[start(g) + 8 * g..][..8];
            let mut corner_t = [[0.0_f64; 8]; 8];
            for (t, row) in corner_t[..rows_g].iter_mut().enumerate() {
                for (r, slot) in row[..t].iter_mut().enumerate() {
                    *slot = corner[r][t];
                }
            }
            for t in (0..rows_g).rev() {
                let diag = corner[t][t];
                let entries = -E::load(&corner_t[t]);
                for (slot, sum) in now[t].iter_mut().zip(&mut sums) {
                    let mut x = [0.0; 8];
                    sum.value().store(&mut x);
                    *slot = x[t] / diag;
                    *sum = sum.add_product(entries, E::splat(*slot));
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::eft::Sum2;
    use crate::lanes::packed::testing::{Bits, on_every_isa};

    /// A symmetric matrix of order `n`, by rows. The last two kinds are often not definite.
    fn matrix(bits: &mut Bits, n: usize, kind: usize) -> Vec<f64> {
        let mut unit = |len: usize| -> Vec<f64> {
            (0..len)
                .map(|_| (bits.next() >> 11) as f64 * f64::EPSILON - 1.0)
                .collect()
        };
        let rank = if kind == 1 { n.div_ceil(2) } else { n };
        let (g, v) = (unit(n * rank), unit(n));
        let gram = |i: usize, j: usize| {
            let products = g[i * rank..].iter().zip(&g[j * rank..]).take(rank);
            products.map(|(x, y)| x * y).sum::<f64>() / rank as f64
        };
        let two = |exponent: i32| f64::from_bits(((1023 + exponent) as u64) << 52);
        let entry = |i: usize, j: usize| {
            let (one, gap) = (f64::from(u8::from(i == j)), i - j);
            match kind {
                0 => gram(i, j) + one,
                // The products cancel almost all of an entry.
                1 => gram(i, j) + 1e-12 * one,
                // A smooth function of the distance.
                2 => 1.0 / (1.0 + (gap * gap) as f64) + 1e-9 * one,
                // Rows of all sizes, some of them with subnormal numbers.
                3 => {
                    let size = |i: usize| two([0, 300, -510, 7, -40][i % 5]) * (1.0 + v[i].abs());
                    (gram(i, j) + one) * size(i) * size(j)
                }
                4 if gap % 3 != 0 => 0.0,
                4 => gram(i, j) + one,
                5 => gram(i, j) + 1e-16 * one,
                _ if i == n * 3 / 4 && gap > 0 => 4.0 * gram(i, j),
                _ => gram(i, j) + 0.5 * one,
            }
        };
        let mut a = vec![0.0; n * n];
        for i in 0..n {
            for j in 0..=i {
                a[i * n + j] = entry(i, j);
                a[j * n + i] = entry(i, j);
            }
        }
        a
    }

    /// The first part of a triangle by rows, less products one after the other, and the rest.
    fn one_by_one(a: &[f64], n: usize, twice: bool) -> Result<Vec<f64>, (usize, f64)> {
        let mut l = vec![0.0; n * n];
        for j in 0..n {
            for i in j..n {
                let mut plain = a[i * n + j];
                let mut sum = Sum2::from_value(plain);
                for k in 0..j {
                    sum.add_prod(l[i * n + k], -l[j * n + k]);
                    plain -= l[i * n + k] * l[j * n + k];
                }
                let value = if twice { sum.value() } else { plain };
                if i > j {
                    l[i * n + j] = value / l[j * n + j];
                } else if value > 0.0 && value.is_finite() {
                    l[j * n + j] = sqrt_f64(value);
                } else {
                    return Err((j, value));
                }
            }
        }
        Ok(l)
    }

    fn by_rows(triangle: &Triangle) -> Vec<f64> {
        let n = triangle.order();
        let entry = |at: usize| {
            let (i, j) = (at / n, at % n);
            if j > i { 0.0 } else { triangle.at(i, j) }
        };
        (0..n * n).map(entry).collect()
    }

    fn assert_same(got: &[f64], want: &[f64], what: &str) {
        assert_eq!(got.len(), want.len(), "{what}");
        let same = |(x, y): (&f64, &f64)| x.to_bits() == y.to_bits();
        let first = got.iter().zip(want).position(|pair| !same(pair));
        assert_eq!(first, None, "{what}");
    }

    /// Factors a triangle on one thread.
    #[derive(Clone, Copy)]
    struct Factor<'a, const TWICE: bool>(&'a Triangle);

    impl<const TWICE: bool> Job for Factor<'_, TWICE> {
        type Out = Result<Triangle, (usize, f64)>;
        #[inline(always)]
        fn run<E: Eight>(self) -> Self::Out {
            let mut triangle = self.0.clone();
            let mut strips = split(&mut triangle.strips);
            for from in (0..strips.len()).step_by(BLOCK) {
                let split = (from + BLOCK).min(strips.len());
                let (above, below) = strips.split_at_mut(split);
                let order = self.0.order;
                let corner = Corner::<TWICE> {
                    strips: above,
                    from,
                    order,
                };
                corner.run::<E>()?;
                for strip in below {
                    let above = &*above;
                    Below::<TWICE> { above, strip, from }.run::<E>();
                }
            }
            Ok(triangle)
        }
    }

    fn factors_have_the_bits_of_single_sums<const TWICE: bool>() {
        let mut bits = Bits(1);
        let mut failed = 0;
        for n in [
            1, 2, 3, 7, 8, 9, 15, 16, 17, 31, 32, 33, 40, 41, 63, 64, 65, 90, 131,
        ] {
            for kind in 0..7 {
                let a = matrix(&mut bits, n, kind);
                let want = one_by_one(&a, n, TWICE);
                let triangle = Triangle::from_fn(n, |i, j| a[i * n + j]);
                assert_same(
                    &by_rows(&triangle)[(n - 1) * n..],
                    &a[(n - 1) * n..],
                    "the last row",
                );
                let mut on_threads = triangle.clone();
                let result = on_threads.factor::<TWICE>().map(|()| on_threads);
                let results = on_every_isa(Factor::<TWICE>(&triangle));
                for (isa, got) in results.into_iter().chain([("threads", result)]) {
                    let what = alloc::format!("{isa}, n = {n}, kind {kind}");
                    match (&got, &want) {
                        (Ok(got), Ok(want)) => assert_same(&by_rows(got), want, &what),
                        (Err(got), Err(want)) => {
                            assert_eq!(got.0, want.0, "{what}");
                            assert!(
                                got.1.to_bits() == want.1.to_bits()
                                    || got.1.is_nan() && want.1.is_nan(),
                                "{what}"
                            );
                            failed += 1;
                        }
                        _ => panic!("{what}: {:?}, {:?}", got.is_ok(), want.is_ok()),
                    }
                }
            }
        }
        assert!(failed > 20, "{failed}");
    }

    #[test]
    fn factors_have_the_bits_of_single_compensated_sums() {
        factors_have_the_bits_of_single_sums::<true>();
    }

    #[test]
    fn factors_have_the_bits_of_single_plain_sums() {
        factors_have_the_bits_of_single_sums::<false>();
    }

    /// Solves with the first rows of a triangle.
    #[derive(Clone, Copy)]
    struct Solutions<'a, const W: usize> {
        triangle: &'a Triangle,
        y: &'a [[f64; W]],
        first: usize,
    }

    impl<const W: usize> Job for Solutions<'_, W> {
        type Out = Vec<[f64; W]>;
        #[inline(always)]
        fn run<E: Eight>(self) -> Self::Out {
            let mut y = self.y.to_vec();
            let (strips, first) = (&self.triangle.strips, self.first);
            Solve {
                strips,
                y: &mut y,
                first,
            }
            .run::<E>();
            y
        }
    }

    fn solutions_have_the_bits_of_single_sums<const W: usize>() {
        let mut bits = Bits(2);
        for n in [1, 5, 8, 9, 16, 23, 40, 65] {
            let entry = |i: usize, j: usize, x: f64| if i == j { 3.0 + x } else { x / 4.0 };
            let numbers: Vec<f64> = (0..n * n).map(|_| bits.number(3)).collect();
            let l = |i: usize, j: usize| entry(i, j, numbers[i * n + j].abs());
            let triangle = Triangle::from_fn(n, l);
            for (rows, first) in [(n, 0), (n.div_ceil(2), 0), (n, n / 16), (n - 1, n / 16)] {
                let y: Vec<[f64; W]> = (0..rows)
                    .map(|i| [(); W].map(|()| if i < 8 * first { 0.0 } else { bits.number(9) }))
                    .collect();
                let mut want = vec![[0.0; W]; rows];
                for c in 0..W {
                    for i in 8 * first..rows {
                        let mut sum = Sum2::from_value(y[i][c]);
                        for (k, row) in want.iter().enumerate().take(i).skip(8 * first) {
                            sum.add_prod(l(i, k), -row[c]);
                        }
                        want[i][c] = sum.value() / l(i, i);
                    }
                }
                let job = Solutions {
                    triangle: &triangle,
                    y: &y,
                    first,
                };
                for (isa, got) in on_every_isa(job) {
                    let what = alloc::format!("{isa}, n = {n}, {rows} rows from strip {first}");
                    assert_same(got.as_flattened(), want.as_flattened(), &what);
                }
            }
        }
    }

    #[test]
    fn one_solution_has_the_bits_of_single_sums() {
        solutions_have_the_bits_of_single_sums::<1>();
    }

    #[test]
    fn eight_solutions_have_the_bits_of_single_sums() {
        solutions_have_the_bits_of_single_sums::<8>();
    }

    /// Solves `L^T x = y` on strips `first..`.
    #[derive(Clone, Copy)]
    struct TransposeSolutions<'a, const W: usize> {
        triangle: &'a Triangle,
        y: &'a [[f64; W]],
        first: usize,
    }

    impl<const W: usize> Job for TransposeSolutions<'_, W> {
        type Out = Vec<[f64; W]>;
        #[inline(always)]
        fn run<E: Eight>(self) -> Self::Out {
            let mut y = self.y.to_vec();
            SolveTranspose {
                strips: &self.triangle.strips,
                order: self.triangle.order,
                y: &mut y,
                first: self.first,
            }
            .run::<E>();
            y
        }
    }

    fn transpose_solutions_have_the_bits_of_single_sums<const W: usize>() {
        let mut bits = Bits(6);
        for n in [1, 5, 8, 9, 16, 23, 40, 65] {
            let entry = |i: usize, j: usize, x: f64| if i == j { 3.0 + x } else { x / 4.0 };
            let numbers: Vec<f64> = (0..n * n).map(|_| bits.number(3)).collect();
            let l = |i: usize, j: usize| entry(i, j, numbers[i * n + j].abs());
            let triangle = Triangle::from_fn(n, l);
            let last_strip = n.div_ceil(8) - 1;
            for first in [0, n / 16, last_strip] {
                let y: Vec<[f64; W]> = (0..n).map(|_| [(); W].map(|()| bits.number(9))).collect();
                let mut want = y.clone();
                for c in 0..W {
                    for i in (8 * first..n).rev() {
                        let mut sum = Sum2::from_value(y[i][c]);
                        for k in (i + 1..n).rev() {
                            sum.add_prod(l(k, i), -want[k][c]);
                        }
                        want[i][c] = sum.value() / l(i, i);
                    }
                }
                let job = TransposeSolutions {
                    triangle: &triangle,
                    y: &y,
                    first,
                };
                for (isa, got) in on_every_isa(job) {
                    let what = alloc::format!("{isa}, transpose n = {n}, from strip {first}");
                    assert_same(got.as_flattened(), want.as_flattened(), &what);
                }
            }
        }
    }

    #[test]
    fn one_transpose_solution_has_the_bits_of_single_sums() {
        transpose_solutions_have_the_bits_of_single_sums::<1>();
    }

    #[test]
    fn eight_transpose_solutions_have_the_bits_of_single_sums() {
        transpose_solutions_have_the_bits_of_single_sums::<8>();
    }

    #[test]
    fn a_norm_adds_up_each_row_from_the_left() {
        let mut bits = Bits(3);
        for n in [0, 1, 6, 8, 11, 32, 45] {
            let a = matrix(&mut bits, n, 3);
            let sum = |row: &[f64]| row.iter().fold(0.0, |sum, x| sum + x.abs());
            let want = (0..n).map(|i| sum(&a[i * n..][..n])).fold(0.0, f64::max);
            let triangle = Triangle::from_fn(n, |i, j| a[i * n + j]);
            assert_eq!(triangle.symmetric_norm().to_bits(), want.to_bits(), "{n}");
        }
    }

    #[test]
    fn bordered_factor_has_the_exact_bits_of_a_full_factor() {
        let mut bits = Bits(4);
        for old_n in [0, 1, 2, 7, 8, 9, 15, 16, 17, 31, 32, 33] {
            for b in [0, 1, 2, 3, 7, 8, 9, 16, 19] {
                let total = old_n + b;
                if total == 0 {
                    continue;
                }
                let a = matrix(&mut bits, total, 0);
                let mut full = Triangle::from_fn(total, |i, j| a[i * total + j]);
                full.factor::<true>().expect("definite matrix");

                let mut bordered = Triangle::from_fn(old_n, |i, j| a[i * total + j]);
                bordered.factor::<true>().expect("leading block definite");
                bordered
                    .append_and_border::<true>(b, |i, j| a[i * total + j])
                    .expect("bordered definite");

                assert_same(
                    &by_rows(&bordered),
                    &by_rows(&full),
                    &alloc::format!("old_n = {old_n}, b = {b}"),
                );
            }
        }
    }

    #[test]
    fn failed_border_restores_the_prior_triangle_bit_for_bit() {
        let mut bits = Bits(5);
        for old_n in [1, 5, 8, 13, 16, 21] {
            for b in [1, 3, 8, 11] {
                let total = old_n + b;
                let mut a = matrix(&mut bits, total, 0);
                // Make the last diagonal negative to force a pivot failure in the bordered block.
                a[(total - 1) * total + (total - 1)] = -1.0;

                let mut tri = Triangle::from_fn(old_n, |i, j| a[i * total + j]);
                tri.factor::<true>().expect("leading block definite");
                let snapshot = by_rows(&tri);

                let err = tri
                    .append_and_border::<true>(b, |i, j| a[i * total + j])
                    .expect_err("negative bordered diagonal fails");
                assert_eq!(err.0, total - 1);
                assert_eq!(tri.order(), old_n);
                assert_same(
                    &by_rows(&tri),
                    &snapshot,
                    &alloc::format!("rollback old_n = {old_n}, b = {b}"),
                );
            }
        }
    }
}
