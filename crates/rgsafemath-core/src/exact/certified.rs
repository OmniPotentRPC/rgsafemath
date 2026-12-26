// MIT License
// Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>

//! Matrix products on vectors, with a certificate for the rounding of each output.
//!
//! A [`Raised`] sum has about twice the working precision, and it tells whether that is enough
//! to round the output once. The bound of its error comes from the largest entries of a row and
//! of a column. If these do not meet, an output can be much smaller, and then an [`Acc`] sum
//! follows, whose bound comes from the errors themselves. Before that, a look at the zeros of
//! both operands finds the outputs that no product reaches.
//!
//! What remains lies half way between two numbers or cancels almost all of its products. The
//! exact engine computes those outputs.
//!
//! Eight or sixteen columns of `B` form a strip. The rows of a strip are copied side by side,
//! up to [`DEPTH`] of them at a time, and meet all rows of `A` in a block while they are in the
//! cache. For one or two columns there would not be enough to do for the lanes, and each output
//! is a dot product of its own.

use super::{DenseResidualError, ExactResidualEngine, gemm_exact_product_engine, is_finite};
#[cfg(feature = "std")]
use crate::elem::exp_certified;
use crate::lanes::packed::{Eight, Job, dispatch, fused};
use crate::lanes::raised::{Raised, power_above, units};
use crate::lanes::sum::{Acc, has_product, underflow};
use crate::repro::repro_dot;
use crate::shared::{for_rows, threads};
use alloc::{vec, vec::Vec};
use core::ops::Range;
use core::sync::atomic::{AtomicBool, Ordering};

/// Rows of `B` that are copied at a time, and products between two calls of
/// [`Raised::settle`].
const DEPTH: usize = 256;

/// Rows of `A` in a block.
const ROWS: usize = 64;

/// Vectors in a row of the widest strip.
const WIDEST: usize = 2;

/// Neighbouring entries whose zeros are the bits of one number. It has other bits as well, and
/// they tell a number without any of these entries from a zero.
const BITS: usize = 32;

/// Expected nanoseconds for a product, for an entry of an operand and for an output, on one
/// core of a Ryzen 9 9950X.
const COSTS: [f64; 3] = [0.05, 0.3, 1.0];

/// Expected nanoseconds for eight neighbouring outputs if there is one that no product reaches.
#[cfg(feature = "std")]
const EMPTY_NS: f64 = 10.0;

/// The operands, and a power of two above each row of `A` and each column of `B`.
struct Product<'a> {
    a: &'a [f64],
    b: &'a [f64],
    k: usize,
    n: usize,
    /// With a factor for the number of products.
    rows: &'a [f64],
    /// Eight columns in each group, with zeros after the last one.
    groups: &'a [[f64; 8]],
    /// See [`units`].
    units: f64,
}

/// Some rows and columns of the output.
struct Block<'a> {
    product: &'a Product<'a>,
    first_row: usize,
    first_group: usize,
    /// Columns in a row of `out`.
    width: usize,
    out: &'a mut [f64],
    /// For copies and sums. It has as many vectors as [`work_len`] says, or more.
    work: &'a mut [[f64; 8]],
}

/// Vectors for the copy of a strip of a block with `rows` rows and `groups` groups of columns, and
/// for its sums between two copies.
fn work_len(rows: usize, k: usize, groups: usize) -> usize {
    let sums = if k > DEPTH { 2 * rows } else { 0 };
    WIDEST.min(groups) * (k.min(DEPTH) + sums)
}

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

#[cold]
fn mark_tile_open<const R: usize>(out: &mut [f64], width: usize, columns: usize) -> bool {
    for row in out.chunks_mut(width).take(R) {
        let len = columns.min(row.len());
        row[..len].fill(f64::NAN);
    }
    true
}

/// The outputs where `R` rows of `A` from `row` on meet `C` groups of columns from `group` on.
///
/// Adds their products for the inner indices `inner`. `strip` has the entries of `B`, with
/// `stride` numbers from one row to the next. `sums` holds the sums until the next call, unless
/// it is the last one. That one writes the outputs to the first `columns` columns of `out`, which
/// has `width` of them. Those without a certificate become NaN, and it returns whether there are
/// any.
///
/// Every loop over the sums has a constant number of steps, and none of them ends early. Only
/// then do the sums stay in registers alone.
#[inline(always)]
fn tile<E: Eight, const R: usize, const C: usize>(
    product: &Product<'_>,
    [row, group]: [usize; 2],
    inner: Range<usize>,
    (strip, stride): (&[f64], usize),
    sums: &mut [[f64; 8]],
    (out, [width, columns]): (&mut [f64], [usize; 2]),
) -> bool {
    let Some(rows): Option<&[f64; R]> = product.rows[row..].first_chunk() else {
        return mark_tile_open::<R>(out, width, columns);
    };
    let Some(groups): Option<&[[f64; 8]; C]> = product.groups[group..].first_chunk() else {
        return mark_tile_open::<R>(out, width, columns);
    };
    let mut now = [[Raised::new(E::splat(0.0)); C]; R];
    if inner.start == 0 {
        for (now, &row) in now.iter_mut().zip(rows) {
            for (now, group) in now.iter_mut().zip(groups) {
                *now = Raised::new(E::splat(row) * E::load(group));
            }
        }
    } else {
        let Some(sums): Option<&[_; R]> = sums.as_chunks().0.as_chunks::<C>().0.first_chunk()
        else {
            return mark_tile_open::<R>(out, width, columns);
        };
        for (now, sums) in now.iter_mut().zip(sums) {
            for (now, sum) in now.iter_mut().zip(sums) {
                *now = Raised::load(sum);
            }
        }
    }

    let mut a = [&product.a[..0]; R];
    for (r, a) in a.iter_mut().enumerate() {
        *a = &product.a[(row + r) * product.k..][inner.clone()];
    }
    for (t, row) in strip.chunks(stride).take(inner.len()).enumerate() {
        let Some(row): Option<&[[f64; 8]; C]> = row.as_chunks().0.first_chunk() else {
            return mark_tile_open::<R>(out, width, columns);
        };
        let mut b = [E::splat(0.0); C];
        for (b, row) in b.iter_mut().zip(row) {
            *b = E::load(row);
        }
        for (now, a) in now.iter_mut().zip(&a) {
            let a = E::splat(a[t]);
            for (now, b) in now.iter_mut().zip(&b) {
                *now = now.add_product(a, *b);
            }
        }
    }

    if inner.end < product.k {
        let sums = sums.as_chunks_mut().0.as_chunks_mut::<C>().0;
        let Some(sums): Option<&mut [_; R]> = sums.first_chunk_mut() else {
            return mark_tile_open::<R>(out, width, columns);
        };
        for (now, sums) in now.iter().zip(sums) {
            for (now, sum) in now.iter().zip(sums) {
                now.settle().store(sum);
            }
        }
        return false;
    }
    let mut open = false;
    let mut values = [[[0.0; 8]; C]; R];
    for ((values, now), &row) in values.iter_mut().zip(&now).zip(rows) {
        for ((values, now), group) in values.iter_mut().zip(now).zip(groups) {
            let [low, high] = now.round(E::splat(row) * E::load(group), product.units);
            let (value, differ) = low.agree(high);
            value.store(values);
            open |= differ;
        }
    }
    for (values, out) in values.iter().zip(out.chunks_mut(width)) {
        for (values, out) in values.iter().zip(out[..columns].chunks_mut(8)) {
            copy_eight(values, out);
        }
    }
    open
}

impl Block<'_> {
    /// Computes the outputs in the `C` groups of columns from `group` on, `R` rows at a time, as
    /// [`tile`] does.
    #[inline(always)]
    fn strip<E: Eight, const R: usize, const C: usize>(&mut self, group: usize) -> bool {
        let Product { b, k, n, .. } = *self.product;
        let count = self.out.len() / self.width;
        let at = self.first_group + group;
        let whole = 8 * (at + C) <= n;
        let (copy, sums) = self.work.split_at_mut(C * k.min(DEPTH));
        let mut open = false;
        for start in (0..k).step_by(DEPTH) {
            let inner = start..k.min(start + DEPTH);
            let rows_b = &b[start * n..inner.end * n];
            let strip = if whole && (count <= R || n == 8 * C) {
                // The entries are read only once, or they are side by side in `B`.
                (&rows_b[8 * at..], n)
            } else {
                let copy = &mut copy[..C * inner.len()];
                let (rows, _) = copy.as_chunks_mut::<C>();
                for (to, row) in rows.iter_mut().zip(rows_b.chunks_exact(n)) {
                    copy_start(&row[8 * at..], to);
                }
                (copy.as_flattened(), 8 * C)
            };
            let sizes = [self.width, self.width - 8 * group];
            let mut i = 0;
            while i < count {
                let place = [self.first_row + i, at];
                let out = (&mut self.out[i * self.width + 8 * group..], sizes);
                let sums = sums.get_mut(2 * C * i..).unwrap_or_default();
                if count - i >= R {
                    open |= tile::<E, R, C>(self.product, place, inner.clone(), strip, sums, out);
                    i += R;
                } else {
                    open |= tile::<E, 1, C>(self.product, place, inner.clone(), strip, sums, out);
                    i += 1;
                }
            }
        }
        open
    }

    #[inline(always)]
    fn strips<E: Eight, const R: usize, const C: usize>(&mut self) -> bool {
        let groups = self.width.div_ceil(8);
        let mut open = false;
        for group in (0..groups / C * C).step_by(C) {
            open |= self.strip::<E, R, C>(group);
        }
        for group in groups / C * C..groups {
            open |= self.strip::<E, R, 1>(group);
        }
        open
    }

    /// The first pass, with [`Raised`] sums. Outputs without a certificate become NaN, and it
    /// returns whether there are any.
    #[inline(always)]
    fn first_pass<E: Eight>(&mut self) -> bool {
        // Two registers for each sum, and some for the factors.
        if E::REGISTERS >= 32 {
            self.strips::<E, 4, WIDEST>()
        } else {
            self.strips::<E, 2, 1>()
        }
    }

    /// The second pass, for groups of columns with outputs that are NaN. Returns whether any of
    /// these outputs are left.
    #[inline(always)]
    fn second_pass<E: Eight>(&mut self) -> bool {
        let Product { a, b, k, n, .. } = *self.product;
        let count = self.out.len() / self.width;
        let words = k.div_ceil(BITS);
        // A copy of eight columns of `B`, the places of its zeros, and those of the rows of `A`.
        let len = k + words + (count * words).div_ceil(8);
        let mut more = Vec::new();
        let work = if len <= self.work.len() {
            &mut *self.work
        } else {
            more.resize(len, [0.0; 8]);
            &mut more
        };
        let (copy, work) = work.split_at_mut(k);
        let (zeros, live) = work.split_at_mut(words);
        let live = live.as_flattened_mut();
        let a = &a[self.first_row * k..][..count * k];
        for (live, row) in live.chunks_exact_mut(words).zip(a.chunks_exact(k)) {
            for (live, some) in live.iter_mut().zip(row.chunks(BITS)) {
                *live = live_bits(some);
            }
        }

        let mut open = false;
        for first in (0..self.width).step_by(8) {
            let columns = first..self.width.min(first + 8);
            let mut row = 0;
            for out in self.out.chunks(self.width) {
                if load_outputs::<E>(&out[columns.clone()]).1 {
                    break;
                }
                row += 1;
            }
            if row == count {
                continue;
            }

            let strip = &b[8 * self.first_group + first..];
            let (strip, stride) = if columns.len() == 8 && (count == 1 || n == 8) {
                (strip, n)
            } else {
                // The rows share a copy of the entries of `B`.
                for (to, row) in copy.iter_mut().zip(strip.chunks(n)) {
                    copy_start(&row[..columns.len()], core::array::from_mut(to));
                }
                (copy.as_flattened(), 8)
            };
            for (zeros, rows) in zeros.iter_mut().zip(strip.chunks(BITS * stride)) {
                zero_bits::<E>(rows, stride).store(zeros);
            }
            for i in row..count {
                let out = &mut self.out[i * self.width..][columns.clone()];
                let (mut now, some) = load_outputs::<E>(out);
                if !some {
                    continue;
                }
                let key = reached::<E>(&live[i * words..][..words], zeros).abs();
                now = now.zero_where_below(key, 1.0);
                if now.agree(now).1 {
                    let some;
                    (now, some) = eight_sums(&a[i * k..][..k], (strip, stride), now);
                    open |= some;
                }
                let mut eight = [0.0; 8];
                now.store(&mut eight);
                copy_eight(&eight, out);
            }
        }
        open
    }
}

/// At most eight outputs, with zeros after them, and whether one of them is NaN. Those have all
/// bits set.
#[inline(always)]
fn load_outputs<E: Eight>(out: &[f64]) -> (E, bool) {
    let mut eight = [[0.0; 8]];
    copy_start(out, &mut eight);
    let out = E::load(&eight[0]);
    out.agree(out)
}

/// A bit for each of at most [`BITS`] numbers, which is set if that number is not zero.
#[inline(always)]
fn live_bits(numbers: &[f64]) -> f64 {
    let mut bits = 0;
    for (t, x) in numbers.iter().enumerate() {
        bits |= u64::from(x.to_bits() << 1 != 0) << t;
    }
    f64::from_bits(bits)
}

/// A bit for each of at most [`BITS`] rows in every lane, which is clear if the entry there is
/// not zero. All other bits are set. From one row to the next it is `stride` numbers.
#[inline(always)]
fn zero_bits<E: Eight>(rows: &[f64], stride: usize) -> E {
    let mut zeros = E::splat_bits(u64::MAX);
    for (t, row) in rows.chunks(stride).enumerate() {
        let Some(row) = row.first_chunk() else {
            return E::splat(0.0);
        };
        let row = E::load(row);
        let live = E::splat_bits(1 << t).zero_where_below(row.abs(), f64::from_bits(1));
        zeros = zeros.and_not(live);
    }
    zeros
}

/// Zero in each lane where every product has a factor that is zero, and NaN in the others. `live`
/// has the [`live_bits`] of a row of `A`, and `zeros` the [`zero_bits`] of eight columns of `B`.
#[inline(always)]
fn reached<E: Eight>(live: &[f64], zeros: &[[f64; 8]]) -> E {
    let mut none = E::splat_bits(u64::MAX);
    for (&live, zeros) in live.iter().zip(zeros) {
        none = none.and_not(E::splat(live).and_not(E::load(zeros)));
    }
    none.sub_bits(u64::MAX)
}

/// A sign bit for each lane where `a * b` is not zero, but may be too small for the error of the
/// product to be a number.
#[inline(always)]
fn vanishes<E: Eight>(a: E, b: E) -> E {
    const SMALL: f64 = f64::from_bits((1023 - 960) << 52);
    let small = (a * b).abs_within(SMALL);
    small.and_not(a.abs_within(0.0)).and_not(b.abs_within(0.0))
}

/// Computes those of eight neighbouring outputs whose bits are all set. An entry of the row `a` of
/// `A` meets the first eight numbers in a row of `strip`, which has `stride` numbers from one row
/// to the next. The second result tells whether any of these outputs are left.
#[inline(always)]
fn eight_sums<E: Eight>(a: &[f64], (strip, stride): (&[f64], usize), out: E) -> (E, bool) {
    let mut sum = Acc::<E, true>::new(E::splat(0.0));
    for (&a, b) in a.iter().zip(strip.chunks(stride)) {
        let Some(b) = b.first_chunk() else {
            return (out, true);
        };
        sum = sum.add_product(E::splat(a), E::load(b));
    }
    let [low, high] = sum.ends(a.len(), underflow(a.len(), 0.0));
    let (value, _) = low.agree(high);
    // Next to a zero both ends can be the same, and they are not the sum. Everywhere else an
    // output that is a number already is the same one.
    let found = E::splat_bits(u64::MAX).zero_where_below(value.abs(), f64::from_bits(1));
    let out = out.and_not(found.and_not(value));
    if !out.agree(out).1 {
        return (out, false);
    }
    let zeros = sum.zeros();
    if !zeros.contains(&true) {
        return (out, true);
    }

    // Where all of a sum is zero, nothing was rounded. That is the exact sum, unless a product
    // vanished.
    let mut sure = E::splat_bits(u64::MAX);
    for (&a, b) in a.iter().zip(strip.chunks(stride)) {
        let Some(b) = b.first_chunk() else {
            return (out, true);
        };
        sure = sure.and_not(vanishes(E::splat(a), E::load(b)));
    }
    let [mut numbers, mut signs] = [[0.0; 8]; 2];
    out.store(&mut numbers);
    sure.store(&mut signs);
    for ((x, zero), sure) in numbers.iter_mut().zip(zeros).zip(signs) {
        if x.is_nan() && zero && sure.is_sign_negative() {
            *x = 0.0;
        }
    }
    let out = E::load(&numbers);
    (out, out.agree(out).1)
}

impl Job for Block<'_> {
    /// Whether there are outputs without a certificate.
    type Out = bool;
    #[inline(always)]
    fn run<E: Eight>(mut self) -> bool {
        self.first_pass::<E>() && self.second_pass::<E>()
    }
}

/// Finds the largest magnitude in each row or in each column of `from`, which has `n` columns.
struct Largest<'a> {
    from: &'a [f64],
    n: usize,
    rows: bool,
    /// Zeros at first.
    most: &'a mut [f64],
}

/// The number with the larger magnitude, without its sign. As bit patterns, infinities and NaN are
/// above all others, and it does not matter how the CPU treats subnormal numbers.
#[inline(always)]
fn larger(most: f64, x: f64) -> f64 {
    f64::from_bits(most.to_bits().max(x.to_bits() & (u64::MAX >> 1)))
}

impl Job for Largest<'_> {
    type Out = ();
    #[inline(always)]
    fn run<E: Eight>(self) {
        if self.rows {
            let rows = self.from.chunks_exact(self.n);
            for (most, row) in self.most.iter_mut().zip(rows) {
                *most = row.iter().fold(0.0, |most, &x| larger(most, x));
            }
        } else {
            // Four rows for each time that the results are read and written.
            let mut fours = self.from.chunks_exact(4 * self.n);
            for four in &mut fours {
                let (ab, cd) = four.split_at(2 * self.n);
                let ((a, b), (c, d)) = (ab.split_at(self.n), cd.split_at(self.n));
                let rows = a.iter().zip(b).zip(c.iter().zip(d));
                for (most, ((&a, &b), (&c, &d))) in self.most.iter_mut().zip(rows) {
                    *most = [a, b, c, d].into_iter().fold(*most, larger);
                }
            }
            for row in fours.remainder().chunks_exact(self.n) {
                for (most, &x) in self.most.iter_mut().zip(row) {
                    *most = larger(*most, x);
                }
            }
        }
    }
}

/// Finds a power of two above each row of `A` and above each column of `B`. `rows` and `groups`
/// hold zeros at first.
///
/// The product of two of them is at least four times the sum of the magnitudes of all products.
/// Returns `false` for an entry from `2^480` on or one that is not finite.
fn find_powers(
    (a, b): (&[f64], &[f64]),
    [k, n]: [usize; 2],
    rows: &mut [f64],
    groups: &mut [[f64; 8]],
) -> bool {
    let columns = groups.as_flattened_mut();
    dispatch(Largest {
        from: a,
        n: k,
        rows: true,
        most: &mut *rows,
    });
    dispatch(Largest {
        from: b,
        n,
        rows: false,
        most: &mut columns[..n],
    });
    let factor = 4.0 * k.next_power_of_two() as f64;
    for (powers, factor) in [(rows, factor), (columns, 1.0)] {
        for power in powers {
            let Some(above) = power_above(*power) else {
                return false;
            };
            *power = factor * above;
        }
    }
    true
}

/// `a . b`, correctly rounded. An exact zero is `+0`.
fn dot(a: &[f64], b: &[f64]) -> f64 {
    // A sum of zeros can be `-0`, and so can a tiny negative one, which keeps its sign.
    if has_product(a, b) {
        repro_dot(a, b)
    } else {
        0.0
    }
}

impl Product<'_> {
    /// Computes all outputs, which take about `ns` nanoseconds. Those without a certificate
    /// become NaN, and it returns whether there are any. `work` is for a single thread.
    fn compute(&self, out: &mut [f64], ns: f64, work: &mut [[f64; 8]]) -> bool {
        let (k, n) = (self.k, self.n);
        let (m, groups, threads) = (out.len() / n, self.groups.len(), threads(ns));
        let block = |[first_row, first_group]: [usize; 2],
                     width: usize,
                     out: &mut [f64],
                     work: &mut [[f64; 8]]| {
            dispatch(Block {
                product: self,
                first_row,
                first_group,
                width,
                out,
                work,
            })
        };
        if threads == 1 {
            let mut open = false;
            for (i, out) in out.chunks_mut(ROWS * n).enumerate() {
                open |= block([i * ROWS, 0], n, out, &mut *work);
            }
            return open;
        }

        let open = AtomicBool::new(false);
        let rows = m.div_ceil(4 * threads).next_multiple_of(4).min(ROWS);
        // Every task makes copies of its own, which many rows can share.
        if rows >= 16 || groups < 4 * threads {
            let buffer = || vec![[0.0; 8]; work_len(rows, k, groups)];
            for_rows(out, rows * n, ns, buffer, |work, i, out| {
                let some = block([i * rows, 0], n, out, work);
                open.fetch_or(some, Ordering::Relaxed);
            });
            return open.into_inner();
        }
        // Every task has some of the columns, and they are in one place until all are done.
        let some = groups.div_ceil(4 * threads).next_multiple_of(WIDEST);
        let mut parts = vec![0.0; m * n];
        let buffer = || vec![[0.0; 8]; work_len(m, k, some)];
        for_rows(&mut parts, m * 8 * some, ns, buffer, |work, i, out| {
            let some = block([0, i * some], out.len() / m, out, work);
            open.fetch_or(some, Ordering::Relaxed);
        });
        for (i, part) in parts.chunks(m * 8 * some).enumerate() {
            let width = part.len() / m;
            for (out, part) in out.chunks_exact_mut(n).zip(part.chunks_exact(width)) {
                out[i * 8 * some..][..width].copy_from_slice(part);
            }
        }
        open.into_inner()
    }

    /// The outputs at the given rows and columns, from the exact engine.
    fn exact(&self, rows: &[usize], columns: &[usize]) -> Result<Vec<f64>, DenseResidualError> {
        let Self { a, b, k, n, .. } = *self;
        let [mut some_a, mut some_b] = [Vec::new(), Vec::new()];
        let a = match *rows {
            [i] => &a[i * k..][..k],
            _ if rows.len() * k == a.len() => a,
            _ => {
                some_a.reserve_exact(rows.len() * k);
                rows.iter()
                    .for_each(|i| some_a.extend_from_slice(&a[i * k..][..k]));
                &some_a
            }
        };
        let b = if columns.len() == n {
            b
        } else {
            some_b.reserve_exact(k * columns.len());
            for row in b.chunks_exact(n) {
                some_b.extend(columns.iter().map(|&j| row[j]));
            }
            &some_b
        };
        let mut out = vec![0.0; rows.len() * columns.len()];
        let (m, n, engine) = (rows.len(), columns.len(), ExactResidualEngine::Auto);
        gemm_exact_product_engine(a, b, m, k, n, &mut out, engine)?;
        Ok(out)
    }

    /// Computes the outputs that are NaN with the exact engine.
    fn settle(&self, out: &mut [f64]) -> Result<(), DenseResidualError> {
        let (k, n) = (self.k, self.n);
        let mut any = vec![false; n];
        let mut rows = Vec::new();
        for (i, out) in out.chunks_exact(n).enumerate() {
            let mut count = 0;
            for (any, x) in any.iter_mut().zip(out) {
                *any |= x.is_nan();
                count += usize::from(x.is_nan());
            }
            if count > 0 {
                rows.push((i, count));
            }
        }
        let columns: Vec<usize> = (0..n).filter(|&j| any[j]).collect();

        // An output of a product with a single row takes 2.5 times as long as one of many rows.
        // So rows with enough of these outputs share a product.
        let (mut many, mut ns) = (Vec::new(), 0.0);
        for (i, count) in rows {
            if 5 * count >= 2 * columns.len() {
                many.push(i);
            } else {
                ns += 300.0 + (1.0 + 1.5 * count as f64) * k as f64;
            }
        }
        if !many.is_empty() {
            let some = self.exact(&many, &columns)?;
            for (i, some) in many.iter().zip(some.chunks_exact(columns.len())) {
                for (j, x) in columns.iter().zip(some) {
                    out[i * n + j] = *x;
                }
            }
        }
        if ns == 0.0 {
            return Ok(());
        }
        let failed = AtomicBool::new(false);
        for_rows(out, n, ns, Vec::new, |columns: &mut Vec<usize>, i, out| {
            columns.clear();
            columns.extend((0..n).filter(|&j| out[j].is_nan()));
            if !columns.is_empty() {
                let some = self.exact(&[i], columns);
                failed.fetch_or(some.is_err(), Ordering::Relaxed);
                for (j, x) in columns.iter().zip(some.into_iter().flatten()) {
                    out[*j] = x;
                }
            }
        });
        if failed.into_inner() {
            return Err(DenseResidualError::NonFinite);
        }
        Ok(())
    }
}

/// One [`dot`] for each output of a product with `n` columns.
fn dots(a: &[f64], b: &[f64], [k, n]: [usize; 2], out: &mut [f64]) {
    let mut copy: Vec<f64> = Vec::new();
    if n > 1 {
        copy.reserve(b.len());
        for j in 0..n {
            copy.extend(b[j..].iter().step_by(n));
        }
    }
    let columns = if n > 1 { &copy[..] } else { b };
    let ns = (40.0 + 0.2 * k as f64) * out.len() as f64;
    for_rows(
        out,
        n,
        ns,
        || (),
        |(), i, out| {
            let a = &a[i * k..][..k];
            for (out, column) in out.iter_mut().zip(columns.chunks_exact(k)) {
                *out = dot(a, column);
            }
        },
    );
}

/// Nanoseconds that the first pass is expected to take on one core.
fn first_pass_ns(sizes: [usize; 3]) -> f64 {
    let [each, entry, output] = COSTS;
    let [m, k, n] = sizes.map(|size| size as f64);
    let lanes = (8 * sizes[2].div_ceil(8)) as f64;
    (each * lanes * m + entry * (m + n)) * k + output * m * n
}

/// Nanoseconds that [`product`] is expected to take on one core if `products` pairs of entries
/// are both not zero, or infinity on a CPU where it does not run.
#[cfg(feature = "std")]
pub(crate) fn expected_ns(sizes: [usize; 3], products: f64) -> f64 {
    if !fused() {
        return f64::INFINITY;
    }
    let [m, _, n] = sizes.map(|size| size as f64);
    // The share of outputs that a product reaches, if the zeros are in random places. The others
    // cost time together with their seven neighbours.
    let one = 1.0 - exp_certified(-products / (m * n));
    let four = one * one * one * one;
    first_pass_ns(sizes) + EMPTY_NS * (1.0 - four * four) * m * (n / 8.0).ceil()
}

/// `A B` with each output correctly rounded, or `false` if the exact engine is the better choice.
///
/// It is that on a CPU without a fused multiply-add, and for operands with an entry from `2^480`
/// on. Then nothing is written.
pub(crate) fn product(
    a: &[f64],
    b: &[f64],
    [m, k, n]: [usize; 3],
    out: &mut [f64],
) -> Result<bool, DenseResidualError> {
    if m.checked_mul(k) != Some(a.len())
        || k.checked_mul(n) != Some(b.len())
        || m.checked_mul(n) != Some(out.len())
    {
        return Err(DenseResidualError::Shape);
    }
    if k < 2 || out.is_empty() || !fused() {
        return Ok(false);
    }
    if n <= 2 {
        if !(is_finite(a) && is_finite(b)) {
            return Err(DenseResidualError::NonFinite);
        }
        dots(a, b, [k, n], out);
        return Ok(true);
    }

    let (row_groups, groups) = (m.div_ceil(8), n.div_ceil(8));
    // A small product does without the heap.
    let (mut few, mut many) = ([[0.0; 8]; 64], Vec::new());
    let len = row_groups + groups + work_len(m.min(ROWS), k, groups);
    let buffer = if len <= few.len() {
        &mut few[..]
    } else {
        many.resize(len, [0.0; 8]);
        &mut many[..]
    };
    let (row_powers, rest) = buffer.split_at_mut(row_groups);
    let (powers, work) = rest.split_at_mut(groups);

    let row_powers = &mut row_powers.as_flattened_mut()[..m];
    if !find_powers((a, b), [k, n], row_powers, powers) {
        return Ok(false);
    }

    let product = Product {
        a,
        b,
        k,
        n,
        rows: row_powers,
        groups: powers,
        units: units(k, DEPTH),
    };
    if product.compute(out, first_pass_ns([m, k, n]), work) {
        product.settle(out)?;
    }
    Ok(true)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cert::exact_dot_f64;
    use crate::lanes::packed::testing::{Bits, on_every_isa};

    /// All outputs for `m` rows, computed as one block.
    #[derive(Clone, Copy)]
    struct Outputs<'a>(&'a Product<'a>, usize);

    impl Job for Outputs<'_> {
        /// The outputs after each pass.
        type Out = [Vec<f64>; 2];
        #[inline(always)]
        fn run<E: Eight>(self) -> Self::Out {
            let Self(product, m) = self;
            let mut out = vec![0.0; m * product.n];
            let mut block = Block {
                product,
                first_row: 0,
                first_group: 0,
                width: product.n,
                out: &mut out,
                work: &mut vec![[0.0; 8]; work_len(m, product.k, product.groups.len())],
            };
            assert_eq!(block.first_pass::<E>(), open(block.out) > 0);
            let first = block.out.to_vec();
            assert_eq!(block.second_pass::<E>(), open(block.out) > 0);
            [first, out]
        }
    }

    /// How many outputs have no certificate.
    fn open(out: &[f64]) -> usize {
        out.iter().filter(|x| x.is_nan()).count()
    }

    fn two(exponent: i32) -> f64 {
        f64::from_bits(((1023 + exponent) as u64) << 52)
    }

    const KINDS: usize = 9;

    /// Operands of all kinds. Some have outputs that no certificate can decide.
    fn operands(bits: &mut Bits, [m, k, n]: [usize; 3], kind: usize) -> [Vec<f64>; 2] {
        let spread = [0, 200, 2, 0, 1, 0, 20, 5, 3][kind];
        let mut numbers =
            |len: usize| -> Vec<f64> { (0..len).map(|_| bits.number(spread)).collect() };
        let [mut a, mut b] = [numbers(m * k), numbers(k * n)];
        let half = k / 2;
        match kind {
            // Every other row takes back what it has added, but for the last bit of a factor.
            2 | 3 => {
                for row in a.chunks_exact_mut(k).step_by(2) {
                    let (first, second) = row.split_at_mut(half);
                    second.iter_mut().zip(first).for_each(|(y, x)| *y = -*x);
                }
                for i in half * n..2 * half * n {
                    let x = b[i - half * n];
                    b[i] = if kind == 2 { x.next_up() } else { x };
                }
            }
            // Small integers, with one large number for ties.
            4 | 5 => {
                for x in a.iter_mut().chain(&mut b) {
                    *x = (bits.next() % 9) as f64 - 4.0;
                }
                if kind == 5 {
                    a.iter_mut().step_by(k).for_each(|x| *x = two(54));
                    b[..n].fill(1.0);
                }
            }
            // Zeros in random places, and a row and a column of zeros with any sign.
            6 => {
                for x in a.iter_mut().chain(&mut b) {
                    *x = if bits.next().is_multiple_of(3) {
                        *x
                    } else {
                        0.0
                    };
                }
                a[..k].iter_mut().for_each(|x| *x *= 0.0);
                b.iter_mut().step_by(n).for_each(|x| *x *= -0.0);
            }
            // Rows and columns of all sizes, down to subnormal numbers.
            7 => {
                for (i, row) in a.chunks_exact_mut(k).enumerate() {
                    let scale = two([-1000, 0, 470, -300][i % 4]);
                    row.iter_mut().for_each(|x| *x *= scale * two(-30));
                }
                for (j, x) in b.iter_mut().enumerate() {
                    *x *= two([470, -700, 0, -1000, 100][j % n % 5]) * two(-30);
                }
            }
            // An entry that is too large.
            8 => a[m * k / 2] = two(480 + (bits.next() % 500) as i32),
            _ => {}
        }
        [a, b]
    }

    /// The largest magnitude is found wherever it is. Infinities and NaN are above all numbers.
    #[test]
    fn no_place_hides_the_largest_entry() {
        #[derive(Clone, Copy)]
        struct Most<'a>(&'a [f64], usize, bool);
        impl Job for Most<'_> {
            type Out = Vec<u64>;
            #[inline(always)]
            fn run<E: Eight>(self) -> Vec<u64> {
                let Self(from, n, rows) = self;
                let mut most = vec![0.0; if rows { from.len() / n } else { n }];
                let largest = Largest {
                    from,
                    n,
                    rows,
                    most: &mut most,
                };
                largest.run::<E>();
                most.iter().map(|x| x.to_bits()).collect()
            }
        }
        for m in 1..10 {
            for n in [1, 3, 8, 13, 33] {
                for at in 0..m * n {
                    for x in [-4.0, f64::NEG_INFINITY, f64::NAN] {
                        let mut from = vec![-0.5; m * n];
                        from[at] = x;
                        for (rows, len, place) in [(true, m, at / n), (false, n, at % n)] {
                            let mut want = vec![0.5f64.to_bits(); len];
                            want[place] = x.abs().to_bits();
                            for (isa, most) in on_every_isa(Most(&from, n, rows)) {
                                assert_eq!(most, want, "{isa}, {m} by {n}, {x} at {at}");
                            }
                        }
                    }
                }
            }
        }
    }

    fn exact(a: &[f64], b: &[f64], [k, n]: [usize; 2]) -> Vec<u64> {
        let column = |j: usize| -> Vec<f64> { b[j..].iter().step_by(n).copied().collect() };
        let columns: Vec<Vec<f64>> = (0..n).map(column).collect();
        a.chunks_exact(k)
            .flat_map(|row| columns.iter().map(move |b| exact_dot_f64(row, b).to_bits()))
            .collect()
    }

    #[test]
    fn every_output_is_the_exact_sum_rounded_once() {
        let mut bits = Bits(1);
        // Outputs that the first and the second pass decide, and those that both leave open.
        let mut counts = [[0; 3]; KINDS];
        for case in 0..60 * KINDS {
            let mut pick = |from: &[usize]| from[(bits.next() % from.len() as u64) as usize];
            let m = pick(&[1, 2, 3, 4, 5, 8, 9]);
            let k = pick(&[2, 3, 4, 7, 16, 33, 255, 256, 257, 520]);
            let n = pick(&[1, 2, 3, 4, 7, 8, 9, 15, 16, 17, 24, 25]);
            let (sizes, kind) = ([m, k, n], case % KINDS);
            let [a, b] = operands(&mut bits, sizes, kind);
            let want = exact(&a, &b, [k, n]);

            let (mut rows, mut groups) = (vec![0.0; m], vec![[0.0; 8]; n.div_ceil(8)]);
            let fits = find_powers((&a, &b), [k, n], &mut rows, &mut groups);
            assert_eq!(fits, kind != 8, "{sizes:?}, kind {kind}");
            if fits {
                let results = on_every_isa(Outputs(
                    &Product {
                        a: &a,
                        b: &b,
                        k,
                        n,
                        rows: &rows,
                        groups: &groups,
                        units: units(k, DEPTH),
                    },
                    m,
                ));
                let [some, left] = [0, 1].map(|pass| open(&results[0].1[pass]));
                counts[kind][0] += m * n - some;
                counts[kind][1] += some - left;
                counts[kind][2] += left;
                for (isa, passes) in &results {
                    for (out, same) in passes.iter().zip(&results[0].1) {
                        for ((x, same), want) in out.iter().zip(same).zip(&want) {
                            assert_eq!(x.to_bits(), same.to_bits(), "{isa}, {sizes:?}");
                            let right = x.is_nan() || x.to_bits() == *want;
                            assert!(right, "{isa}, {sizes:?}, kind {kind}");
                        }
                    }
                }
            }

            let mut out = vec![f64::NAN; m * n];
            let done = product(&a, &b, sizes, &mut out).unwrap();
            assert_eq!(done, fused() && (fits || n <= 2), "{sizes:?}, kind {kind}");
            if done {
                let out: Vec<u64> = out.iter().map(|x| x.to_bits()).collect();
                assert_eq!(out, want, "{sizes:?}, kind {kind}");
            } else {
                assert!(out.iter().all(|x| x.is_nan()));
            }
        }
        let [ordinary, wide, near, zero, integers, ties, sparse, sizes, _] = counts;
        // Ordinary products need nothing but the first pass.
        assert!(
            ordinary[0] > 999 * (ordinary[1] + ordinary[2]),
            "{counts:?}"
        );
        // The second one decides wide ranges, small integers and zeros.
        for [_, second, left] in [wide, integers, sparse] {
            assert!(second > 50 && left == 0, "{counts:?}");
        }
        // Some outputs need the exact sums: ties, and those that cancel almost completely, or
        // that lie next to the smallest numbers.
        for [_, _, left] in [near, zero, ties, sizes] {
            assert!(left > 20, "{counts:?}");
        }
    }

    /// Zeros of either operand and of either sign keep a product from its output.
    #[test]
    fn a_product_reaches_an_output_past_all_zeros() {
        #[derive(Clone, Copy)]
        struct Reached<'a>(&'a [f64], &'a [f64], usize);
        impl Job for Reached<'_> {
            type Out = [f64; 8];
            #[inline(always)]
            fn run<E: Eight>(self) -> [f64; 8] {
                let Self(a, b, n) = self;
                let live: Vec<f64> = a.chunks(BITS).map(live_bits).collect();
                let mut zeros = Vec::new();
                for rows in b.chunks(BITS * n) {
                    let mut eight = [0.0; 8];
                    zero_bits::<E>(rows, n).store(&mut eight);
                    zeros.push(eight);
                }
                let mut reached = [0.0; 8];
                super::reached::<E>(&live, &zeros).store(&mut reached);
                reached
            }
        }
        let mut bits = Bits(3);
        let mut counts = [0; 2];
        for case in 0..600 {
            let k = 2 + (bits.next() % 200) as usize;
            let n = 8 + case % 2;
            // About one product for each output.
            let share = [1, 4, k as u64][case % 3];
            let mut number = |share: u64| match bits.next() % share {
                0 => bits.number(300),
                1 => -0.0,
                _ => 0.0,
            };
            let a: Vec<f64> = (0..k).map(|_| number(k as u64 / share + 1)).collect();
            let mut b: Vec<f64> = (0..k * n).map(|_| number(share)).collect();
            // The smallest number is no zero, and all rows matter.
            b.iter_mut()
                .filter(|x| **x != 0.0)
                .step_by(3)
                .for_each(|x| *x = f64::from_bits(1));
            let mut want = [false; 8];
            for (a, b) in a.iter().zip(b.chunks(n)) {
                for (want, b) in want.iter_mut().zip(b) {
                    *want |= *a != 0.0 && *b != 0.0;
                }
            }
            want.iter().for_each(|&x| counts[usize::from(x)] += 1);
            for (isa, got) in on_every_isa(Reached(&a, &b, n)) {
                assert_eq!(got.map(f64::is_nan), want, "{isa}, case {case}");
                assert!(
                    got.iter().all(|x| x.is_nan() || *x == 0.0),
                    "{isa}, case {case}"
                );
            }
        }
        assert!(counts.iter().all(|&count| count > 500), "{counts:?}");

        // A single product, for every inner index.
        for k in [1, 31, 32, 33, 64, 65] {
            for t in 0..k {
                let (mut a, mut b) = (vec![0.0; k], vec![0.0; 8 * k]);
                a[t] = -1.0;
                b[8 * t + t % 8] = 1.0;
                for (isa, got) in on_every_isa(Reached(&a, &b, 8)) {
                    let want: [bool; 8] = core::array::from_fn(|lane| lane == t % 8);
                    assert_eq!(got.map(f64::is_nan), want, "{isa}, {t} of {k}");
                }
            }
        }
    }

    /// Products that vanish leave the sums of the second pass at zero, which is then no result.
    #[test]
    fn a_product_that_vanishes_is_not_taken_for_zero() {
        let tiny = two(-600);
        // One product of `2^-1200`, two that cancel, a row of zeros, and `3 - 3`.
        let a = [[tiny, 0.0], [tiny, tiny], [0.0, -0.0], [3.0, 1.0]].concat();
        let b = [tiny, -tiny, 0.0, 1.0, -tiny, tiny, 5.0, -3.0];
        let (rows, groups) = ([1.0; 4], [[1.0; 8]]);
        let product = Product {
            a: &a,
            b: &b,
            k: 2,
            n: 4,
            rows: &rows,
            groups: &groups,
            units: units(2, DEPTH),
        };
        #[derive(Clone, Copy)]
        struct Second<'a>(&'a Product<'a>);
        impl Job for Second<'_> {
            type Out = Vec<f64>;
            #[inline(always)]
            fn run<E: Eight>(self) -> Vec<f64> {
                let mut out = vec![f64::NAN; 16];
                let mut block = Block {
                    product: self.0,
                    first_row: 0,
                    first_group: 0,
                    width: 4,
                    out: &mut out,
                    work: &mut [],
                };
                assert!(block.second_pass::<E>());
                out
            }
        }
        for (isa, out) in on_every_isa(Second(&product)) {
            let left: Vec<bool> = out.iter().map(|x| x.is_nan()).collect();
            let want = [
                // 2^-1200 with both signs, no product, and 2^-600.
                [true, true, false, false],
                // Two products that vanish, and 5 and -2 times 2^-600.
                [true, true, false, false],
                [false; 4],
                // 2 and -2 times 2^-600, 5, and 3 - 3.
                [false; 4],
            ];
            assert_eq!(left, want.concat(), "{isa}: {out:?}");
            let zeros = [2, 8, 9, 10, 11, 15];
            assert!(
                zeros.iter().all(|&i| out[i].to_bits() == 0),
                "{isa}: {out:?}"
            );
            assert_eq!([out[3], out[14]], [tiny, 5.0], "{isa}");
            assert_eq!([out[12], out[13]], [2.0 * tiny, -2.0 * tiny], "{isa}");
        }
    }

    #[cfg(feature = "std")]
    #[test]
    fn outputs_without_a_product_add_to_the_expected_time() {
        let sizes = [64, 100, 60];
        let [m, k, n] = sizes.map(|size| size as f64);
        let first = first_pass_ns(sizes);
        let ns = |share: f64| expected_ns(sizes, share * m * k * n);
        if !fused() {
            assert_eq!(ns(1.0), f64::INFINITY);
            return;
        }
        assert!((ns(1.0) / first - 1.0).abs() < 1e-9);
        assert!(ns(0.01) > ns(0.1) && ns(0.1) > ns(0.2));
        // Without any product, this is so in all eight groups of columns.
        assert!((ns(0.0) - first - EMPTY_NS * m * 8.0).abs() < 1e-6 * first);
    }

    /// Blocks of rows and of columns, on as many threads as there are.
    #[test]
    fn large_products_match_the_exact_engine() {
        let mut bits = Bits(2);
        for sizes in [
            [3, 40, 1999],
            [1, 300, 700],
            [200, 30, 41],
            [130, 270, 33],
            [500, 64, 1],
            [500, 65, 2],
        ] {
            for kind in 0..KINDS - 1 {
                let [m, k, n] = sizes;
                let [a, b] = operands(&mut bits, sizes, kind);
                let [mut out, mut want] = [vec![f64::NAN; m * n], vec![0.0; m * n]];
                let done = product(&a, &b, sizes, &mut out).unwrap();
                assert_eq!(done, fused());
                let engine = ExactResidualEngine::DeferredDense;
                gemm_exact_product_engine(&a, &b, m, k, n, &mut want, engine).unwrap();
                let same = |(x, y): (&f64, &f64)| x.to_bits() == y.to_bits();
                assert!(
                    !done || out.iter().zip(&want).all(same),
                    "{sizes:?}, kind {kind}"
                );
            }
        }
    }

    #[test]
    fn entries_that_are_not_finite_are_refused() {
        for n in [1, 2, 3, 20] {
            for x in [f64::INFINITY, f64::NEG_INFINITY, f64::NAN] {
                for of_b in [false, true] {
                    let (mut a, mut b) = (vec![1.0; 10], vec![0.5; 5 * n]);
                    if of_b {
                        b[4 * n - 1] = x;
                    } else {
                        a[7] = x;
                    }
                    let mut out = vec![2.0; 2 * n];
                    let done = product(&a, &b, [2, 5, n], &mut out);
                    assert_ne!(done, Ok(true));
                    assert!(out.iter().all(|&x| x == 2.0));
                }
            }
        }
        let mut out = [0.0; 4];
        let short = product(&[1.0; 3], &[1.0; 4], [2, 2, 2], &mut out);
        assert_eq!(short, Err(DenseResidualError::Shape));
    }
}
