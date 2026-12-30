// MIT License
// Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>

//! Products with a few columns.
//!
//! A row of these outputs does not fill a vector. So the lanes share the products of each output,
//! and [`Raised::gather`] adds them up for eight rows at a time. If there are only few products, it
//! takes less time to copy the eight rows of `A` so that each lane has one of them.
//!
//! The norm of eight rows of `A` together times the norm of a column of `B` is at least the sum of
//! the magnitudes of the products for each of the eight outputs. So their sums have one scale, and
//! nothing but these rows has to be known when they start. The rows are still in the cache then.
//!
//! An output without a certificate gets a sum of its own, see [`Terms`]. The magnitudes of its
//! products give a smaller scale. With fewer than eight rows, all outputs have sums of their own.

use super::{
    DEPTH, Known, OPEN, Operands, above_all, above_norm, agree, inverse_digit, is_zero, with_entry,
};
use crate::exact::DenseResidualError;
use crate::lanes::Lanes;
use crate::lanes::packed::{Eight, Four, Job, dispatch};
use crate::lanes::raised::{Errors, Raised, Scale, power_above};
use crate::lanes::sum::left_out;
use crate::shared::{for_rows, threads};
use alloc::vec;
use core::sync::atomic::{AtomicBool, Ordering};

/// With fewer products for an output, the lanes of [`Terms`] would have too little to share.
const FEW_PRODUCTS: usize = 16;

/// Sums of two parts leave most outputs open that are below this share of `top`.
const CANCELLED: f64 = 1.0 / (1u64 << 45) as f64;

/// The most columns.
const MOST: usize = 4;

/// Each lane has a row of its own if there are at most so many inner indices for each column.
const IN_LANES: usize = 14;

/// Whether this module takes products of these sizes. With three or four columns, it takes eight
/// rows or many products for each output.
pub(super) fn fits([m, k, n]: [usize; 3]) -> bool {
    n <= 2 || n <= MOST && (m >= 8 || k >= 64)
}

/// Computes all outputs, which are expected to take `ns` nanoseconds.
///
/// Returns [`Known::Nothing`] if an entry is not finite or if the norm of eight rows or of a column
/// is not below `2^480`. Then nothing is written.
pub(super) fn certify(
    operands: Operands<'_>,
    out: &mut [f64],
    ns: f64,
) -> Result<Known, DenseResidualError> {
    let Operands { b, more, k, n, .. } = operands;
    let pairs = if n > 1 { b.len() } else { 0 };
    let len = out.len() + pairs;
    let (mut few, mut many);
    let buffer = if len <= 128 {
        few = [0.0; 128];
        &mut few[..len]
    } else {
        many = vec![0.0; len];
        &mut many[..]
    };
    let (values, copy) = buffer.split_at_mut(out.len());
    for (j, column) in copy.chunks_exact_mut(k).enumerate() {
        for (to, row) in column.iter_mut().zip(b.chunks_exact(n)) {
            *to = row[j];
        }
    }
    let columns = if n > 1 { &*copy } else { b };

    let mut rows = out.len() / n;
    if threads(ns) > 1 {
        rows = rows.div_ceil(4 * threads(ns)).next_multiple_of(8);
    }
    let [refused, open] = [const { AtomicBool::new(false) }; 2];
    let compute = |_: &mut (), i: usize, out: &mut [f64]| {
        let some = dispatch(Narrow {
            operands,
            columns,
            first_row: i * rows,
            out,
        });
        refused.fetch_or(some.is_none(), Ordering::Relaxed);
        open.fetch_or(some == Some(true), Ordering::Relaxed);
    };
    for_rows(values, rows * n, ns, || (), compute);
    if refused.into_inner() {
        return Ok(Known::Nothing);
    }
    out.copy_from_slice(values);
    if open.into_inner() {
        if more > 0.0 {
            return Ok(Known::Some);
        }
        operands.settle(out)?;
    }
    Ok(Known::All)
}

/// Some rows of the output.
pub(super) struct Narrow<'a> {
    pub(super) operands: Operands<'a>,
    /// The columns of `B` one after the other.
    pub(super) columns: &'a [f64],
    pub(super) first_row: usize,
    pub(super) out: &'a mut [f64],
}

impl Job for Narrow<'_> {
    /// Whether there are outputs without a certificate, which become [`OPEN`]. Nothing if an entry
    /// is not finite or if a norm is not below `2^480`.
    type Out = Option<bool>;
    #[inline(always)]
    fn run<E: Eight>(mut self) -> Option<bool> {
        let rows = self.out.len() / self.operands.n;
        let open = match (rows, self.operands.n) {
            (0..8, _) => {
                self.out.fill(f64::from_bits(OPEN));
                true
            }
            (_, 1) => E::apart(Eights::<1>(&mut self))?,
            (_, 2) => E::apart(Eights::<2>(&mut self))?,
            (_, 3) => E::apart(Eights::<3>(&mut self))?,
            _ => E::apart(Eights::<MOST>(&mut self))?,
        };
        if open && (rows < 8 || self.operands.more == 0.0) {
            return E::apart(Singles(self));
        }
        Some(open)
    }
}

/// Eight-row passes for a fixed column count `N`, kept in its own frame so unoptimized builds
/// do not combine all column counts onto one thread stack.
struct Eights<'a, 'b, const N: usize>(&'a mut Narrow<'b>);

impl<const N: usize> Job for Eights<'_, '_, N> {
    type Out = Option<bool>;
    #[inline(always)]
    fn run<E: Eight>(self) -> Option<bool> {
        self.0.eights::<E, N>()
    }
}

impl<'a> Narrow<'a> {
    /// The rows of `A` and the entries of `C` for the outputs.
    #[inline(always)]
    fn rows(&self) -> (&'a [f64], Option<&'a [f64]>) {
        let Operands { a, c, k, n, .. } = self.operands;
        let (first, rows) = (self.first_row, self.out.len() / n);
        let c = c.map(|c| &c[first * n..][..rows * n]);
        (&a[first * k..][..rows * k], c)
    }

    /// The outputs for eight rows at a time. The last eight can share rows with those before them.
    #[inline(always)]
    fn eights<E: Eight, const N: usize>(&mut self) -> Option<bool> {
        let Operands { k, sign, more, .. } = self.operands;
        let ((a, c), rows) = (self.rows(), self.out.len() / N);
        let mut of_b = [0.0; N];
        for (power, column) in of_b.iter_mut().zip(self.columns.chunks_exact(k)) {
            *power = power_above_all::<E>(column)?;
        }

        let groups = rows.div_ceil(8);
        let first = |group: usize| (8 * group).min(rows - 8);
        // The entries of `C` are likely to cancel most of the products. With enough groups, the
        // first one tells whether they do.
        let (mut three, mut open) = (c.is_some() && groups < 8, false);
        let mut lanes = [[0.0; 8]; IN_LANES * MOST];
        let mut next = power_above_all::<E>(&a[..8 * k])?;
        for group in 0..groups {
            let (row, power) = (first(group), next);
            if group + 1 < groups {
                // It takes a while until this number is ready, and the sums below do not wait.
                next = power_above_all::<E>(&a[first(group + 1) * k..][..8 * k])?;
            }
            let of_a = &a[row * k..][..8 * k];
            if k <= IN_LANES * N {
                into_lanes::<E>(of_a, k, &mut lanes);
            }
            let mut eight = EightRows {
                a: of_a,
                lanes: &lanes,
                columns: self.columns,
                tops: of_b,
                entries: None,
                sign,
                more,
            };
            for top in &mut eight.tops {
                *top *= 4.0 * power;
            }
            if let Some(c) = c {
                eight.subtract(&c[row * N..][..8 * N]);
            }
            let (mut values, mut some) = ([[0.0; 8]; N], true);
            if !three {
                some = eight.outputs::<E, false>(&mut values);
                let left = values.as_flattened().iter().filter(|x| x.is_nan()).count();
                if more > 0.0 && group == 0 && groups >= 8 && 2 * left > 8 * N {
                    self.out.fill(f64::from_bits(OPEN));
                    return Some(true);
                }
                three = some && c.is_some() && 2 * left > 8 * N;
            }
            if three && some {
                some = eight.outputs::<E, true>(&mut values);
            }
            open |= some;
            let out = self.out[row * N..].as_chunks_mut::<N>().0;
            for (r, out) in out[..8].iter_mut().enumerate() {
                for (out, values) in out.iter_mut().zip(&values) {
                    *out = values[r];
                }
            }
        }
        Some(open)
    }

    /// The outputs that are [`OPEN`], one at a time. Sums of two parts have `V` vectors and those of
    /// three parts have `W`.
    #[inline(always)]
    fn singles<E: Eight, const V: usize, const W: usize>(self) -> Option<bool> {
        let Operands {
            sign, more, k, n, ..
        } = self.operands;
        let (a, c) = self.rows();
        // For rows that come in eights, two parts were not enough.
        let mut three = self.out.len() >= 8 * n;
        let mut tops = [0.0; MOST];
        if !three {
            let power = power_above_all::<E>(a)?;
            for (top, column) in tops.iter_mut().zip(self.columns.chunks_exact(k)) {
                *top = 4.0 * power * power_above_all::<E>(column)?;
            }
        }
        let errors = [
            shared_errors::<false>(k, V).plus(more),
            shared_errors::<true>(k, W),
        ];
        let mut of_b = [f64::NAN; MOST];
        let mut open = false;
        for (i, out) in self.out.chunks_exact_mut(n).enumerate() {
            let mut of_a = f64::NAN;
            for (j, out) in out.iter_mut().enumerate() {
                if !out.is_nan() {
                    continue;
                }
                let mut terms = Terms {
                    a: &a[i * k..][..k],
                    b: &self.columns[j * k..][..k],
                    c: c.map_or(0.0, |c| c[i * n + j]),
                    digits: [&mut of_a, &mut of_b[j]],
                };
                let mut ends = [0.0, f64::NAN];
                if !three {
                    let mut top = tops[j];
                    if c.is_some() {
                        top = with_entry(top, terms.c);
                    }
                    ends = terms.ends::<E, false, V>(Scale::new(top, errors[0]));
                }
                if ends[0] != ends[1] && more == 0.0 {
                    let magnitudes = terms.magnitudes::<E>();
                    if magnitudes == 0.0 && terms.vanish() {
                        ends = [0.0; 2];
                    } else {
                        let top = above_all(magnitudes, terms.c);
                        ends = terms.ends::<E, true, W>(Scale::new(top, errors[1]));
                        // The next output is probably like this one.
                        three |= c.is_some() && ends[0].abs() < CANCELLED * top;
                    }
                }
                if ends[0] == ends[1] {
                    *out = ends[0] * sign + 0.0;
                } else {
                    open = true;
                }
            }
        }
        Some(open)
    }
}

/// A power of two above the norm of all numbers together, or zero if all of them are zeros. Nothing
/// if one of them is not finite, or if the norm is not below `2^480`.
#[inline(always)]
fn power_above_all<E: Eight>(numbers: &[f64]) -> Option<f64> {
    // With so many sums, none of them has to wait for its own last step.
    let squares = if E::REGISTERS >= 32 {
        squares::<E, 8>(numbers)
    } else {
        squares::<E, 4>(numbers)
    };
    if squares == 0.0 && numbers.iter().all(is_zero) {
        return Some(0.0);
    }
    power_above(above_norm(squares))
}

/// The sum of the squares, up to rounding errors, from `V` running sums.
#[inline(always)]
fn squares<E: Eight, const V: usize>(numbers: &[f64]) -> f64 {
    let (eights, rest) = numbers.as_chunks();
    let (blocks, few) = eights.as_chunks::<V>();
    let mut sums = [E::splat(0.0); V];
    for block in blocks {
        for (sum, x) in sums.iter_mut().zip(block) {
            let x = E::load(x);
            *sum = x.fma(x, *sum);
        }
    }
    for (sum, x) in sums.iter_mut().zip(few) {
        let x = E::load(x);
        *sum = x.fma(x, *sum);
    }
    let x = E::load_start(rest);
    let mut all = x * x;
    for sum in sums {
        all = all + sum;
    }
    all.total()
}

/// Copies eight rows with `k` numbers each. Lane `i` has those of row `i`.
#[inline(always)]
fn into_lanes<E: Eight>(rows: &[f64], k: usize, lanes: &mut [[f64; 8]]) {
    let (lane_chunks, _) = lanes.as_chunks_mut::<4>();
    for (start, lanes) in (0..k).step_by(4).zip(lane_chunks) {
        let mut fours = [[E::Half::splat(0.0); 4]; 2];
        for (i, row) in fours.as_flattened_mut().iter_mut().enumerate() {
            let row_of_a = &rows[i * k..][..k];
            *row = E::Half::load_start(&row_of_a[start..]);
        }
        let [first, last] = fours;
        let (first, last) = (E::Half::transpose(first), E::Half::transpose(last));
        for (t, lanes) in lanes.iter_mut().enumerate() {
            E::whole([first[t], last[t]]).store(lanes);
        }
    }
}

/// Eight rows of a product with `N` columns.
struct EightRows<'a, const N: usize> {
    a: &'a [f64],
    /// The same rows from [`into_lanes`] if there are few inner indices.
    lanes: &'a [[f64; 8]],
    /// The columns of `B` one after the other.
    columns: &'a [f64],
    /// For the sums in each column.
    tops: [f64; N],
    /// The entries of `C` in each column.
    entries: Option<[[f64; 8]; N]>,
    sign: f64,
    more: f64,
}

impl<const N: usize> EightRows<'_, N> {
    /// Takes these entries of `C` away from the outputs, whose `tops` are those of the products.
    #[inline(always)]
    fn subtract(&mut self, c: &[f64]) {
        let mut entries = [[0.0; 8]; N];
        for (r, row) in c.as_chunks::<N>().0.iter().take(8).enumerate() {
            for (entries, x) in entries.iter_mut().zip(row) {
                entries[r] = *x;
            }
        }
        for (top, entries) in self.tops.iter_mut().zip(&entries) {
            let most = entries.iter().fold(0.0, |most: f64, x| most.max(x.abs()));
            *top = with_entry(*top, most);
        }
        self.entries = Some(entries);
    }

    /// Writes the outputs to `values`, column by column, and returns whether some of them have no
    /// certificate. Those become [`OPEN`].
    #[inline(always)]
    fn outputs<E: Eight, const THREE: bool>(&self, values: &mut [[f64; 8]; N]) -> bool {
        let k = self.a.len() / 8;
        let in_lanes = k <= IN_LANES * N;
        match (E::REGISTERS >= 32, THREE, N) {
            (true, ..) if in_lanes => E::apart(LaneOutputs::<N, THREE, N> {
                eight: self,
                values,
            }),
            (_, false, 2 | 4) if in_lanes => E::apart(LaneOutputs::<N, THREE, 2> {
                eight: self,
                values,
            }),
            _ if in_lanes => E::apart(LaneOutputs::<N, THREE, 1> {
                eight: self,
                values,
            }),
            (true, false, 1) => E::apart(TileOutputs::<N, THREE, 8, 1> {
                eight: self,
                values,
            }),
            (true, false, 2) => E::apart(TileOutputs::<N, THREE, 4, 2> {
                eight: self,
                values,
            }),
            (true, false, _) => E::apart(TileOutputs::<N, THREE, 2, N> {
                eight: self,
                values,
            }),
            (true, true, 1) => E::apart(TileOutputs::<N, THREE, 4, 1> {
                eight: self,
                values,
            }),
            (true, true, 2) => E::apart(TileOutputs::<N, THREE, 2, 2> {
                eight: self,
                values,
            }),
            (true, true, _) => E::apart(TileOutputs::<N, THREE, 1, N> {
                eight: self,
                values,
            }),
            (false, false, _) => E::apart(TileOutputs::<N, THREE, 2, 1> {
                eight: self,
                values,
            }),
            (false, true, _) => E::apart(TileOutputs::<N, THREE, 1, 1> {
                eight: self,
                values,
            }),
        }
    }

    #[inline(always)]
    fn build_scales<E: Eight, const THREE: bool>(&self, in_lanes: bool) -> [Scale<E>; N] {
        let k = self.a.len() / 8;
        // The entry of `C` is one more product.
        let mut errors = if in_lanes {
            Errors::new::<THREE>(k + 1, k + 1, 1)
        } else {
            Errors::new::<THREE>(k + 1, k.div_ceil(8).min(DEPTH) + 1, 8)
        };
        if !THREE {
            errors = errors.plus(self.more);
        }
        let mut scales = [Scale::new(E::splat(0.0), errors); N];
        for (scale, top) in scales.iter_mut().zip(self.tops) {
            *scale = Scale::new(E::splat(top), errors);
        }
        scales
    }

    #[inline(always)]
    fn finish_outputs<E: Eight, const THREE: bool>(
        &self,
        sums: [Raised<E, THREE>; N],
        scales: [Scale<E>; N],
        values: &mut [[f64; 8]; N],
    ) -> bool {
        let k = self.a.len() / 8;
        let mut open = false;
        for (j, values) in values.iter_mut().enumerate() {
            let mut sum = sums[j];
            if let Some(entries) = &self.entries {
                sum = sum.add_product(E::load(&entries[j]), E::splat(-1.0));
            }
            let (value, differ) = agree(self.sign, sum.ends(scales[j]));
            value.store(values);
            open |= differ;
        }
        if open && !THREE && self.more > 0.0 {
            // Check whether products are exact multiples of a power of two above the bound.
            let first = |entries: &[f64]| {
                let live = entries.iter().find(|x| !is_zero(x));
                live.map_or(0.0, |&x| inverse_digit(&[x]))
            };
            let mut of_a_first = [0.0; 8];
            for (r, row) in self.a.chunks_exact(k).enumerate() {
                of_a_first[r] = first(row);
            }
            let mut of_a = None;
            open = false;
            for (j, values) in values.iter_mut().enumerate() {
                if !values.iter().any(|x| x.is_nan()) {
                    continue;
                }
                let col = &self.columns[j * k..][..k];
                let probe = E::load(&of_a_first) * E::splat(first(col));
                let (_, quick_differ) =
                    agree(self.sign, sums[j].ends(scales[j].unless_exact(probe)));
                if quick_differ {
                    open = true;
                    continue;
                }
                let row_digits = of_a.get_or_insert_with(|| {
                    let mut digits = [0.0; 8];
                    for (r, row) in self.a.chunks_exact(k).enumerate() {
                        digits[r] = inverse_digit(row);
                    }
                    digits
                });
                let digits = E::load(row_digits) * E::splat(inverse_digit(col));
                let (value, differ) =
                    agree(self.sign, sums[j].ends(scales[j].unless_exact(digits)));
                value.store(values);
                open |= differ;
            }
        }
        open
    }

    /// The sums for the outputs in each column, `C` columns at a time, if each lane has a row of
    /// its own.
    #[inline(always)]
    fn sums_in_lanes<E: Eight, const THREE: bool, const C: usize>(
        &self,
        scales: &[Scale<E>; N],
    ) -> [Raised<E, THREE>; N] {
        let k = self.a.len() / 8;
        let mut sums = [Raised::new(scales[0]); N];
        for first in (0..N).step_by(C) {
            let (mut now, mut columns) = ([sums[0]; C], [&self.columns[..0]; C]);
            for (j, (now, column)) in now.iter_mut().zip(&mut columns).enumerate() {
                *now = Raised::new(scales[first + j]);
                *column = &self.columns[(first + j) * k..][..k];
            }
            for (t, a) in self.lanes[..k].iter().enumerate() {
                let a = E::load(a);
                for (now, column) in now.iter_mut().zip(&columns) {
                    *now = now.add_product(a, E::splat(column[t]));
                }
            }
            for (j, now) in now.iter().enumerate() {
                sums[first + j] = *now;
            }
        }
        sums
    }

    /// The sums for the outputs in each column, from tiles of `R` rows and `C` columns.
    #[inline(always)]
    fn sums<E: Eight, const THREE: bool, const R: usize, const C: usize>(
        &self,
        scales: &[Scale<E>; N],
    ) -> [Raised<E, THREE>; N] {
        let k = self.a.len() / 8;
        let mut sums = [[Raised::new(scales[0]); 8]; N];
        for row in (0..8).step_by(R) {
            for column in (0..N).step_by(C) {
                let mut now = [[Raised::new(scales[0]); C]; R];
                for now in &mut now {
                    for (now, scale) in now.iter_mut().zip(&scales[column..]) {
                        *now = Raised::new(*scale);
                    }
                }
                for start in (0..k).step_by(8 * DEPTH) {
                    let len = (k - start).min(8 * DEPTH);
                    let (mut a, mut b) = ([&self.a[..0]; R], [&self.a[..0]; C]);
                    for (r, a) in a.iter_mut().enumerate() {
                        *a = &self.a[(row + r) * k + start..][..len];
                    }
                    for (j, b) in b.iter_mut().enumerate() {
                        *b = &self.columns[(column + j) * k + start..][..len];
                    }
                    if start > 0 {
                        for now in now.as_flattened_mut() {
                            *now = now.settle();
                        }
                    }
                    add_products(&mut now, a, b);
                }
                for (r, now) in now.iter().enumerate() {
                    for (j, now) in now.iter().enumerate() {
                        sums[column + j][row + r] = *now;
                    }
                }
            }
        }
        let mut all = [Raised::new(scales[0]); N];
        for (j, all) in all.iter_mut().enumerate() {
            *all = Raised::gather(&sums[j], scales[j]);
        }
        all
    }
}

struct LaneOutputs<'a, 'b, const N: usize, const THREE: bool, const C: usize> {
    eight: &'a EightRows<'b, N>,
    values: &'a mut [[f64; 8]; N],
}

impl<const N: usize, const THREE: bool, const C: usize> Job for LaneOutputs<'_, '_, N, THREE, C> {
    type Out = bool;
    #[inline(always)]
    fn run<E: Eight>(self) -> bool {
        let scales = self.eight.build_scales::<E, THREE>(true);
        let sums = self.eight.sums_in_lanes::<E, THREE, C>(&scales);
        self.eight
            .finish_outputs::<E, THREE>(sums, scales, self.values)
    }
}

struct TileOutputs<'a, 'b, const N: usize, const THREE: bool, const R: usize, const C: usize> {
    eight: &'a EightRows<'b, N>,
    values: &'a mut [[f64; 8]; N],
}

impl<const N: usize, const THREE: bool, const R: usize, const C: usize> Job
    for TileOutputs<'_, '_, N, THREE, R, C>
{
    type Out = bool;
    #[inline(always)]
    fn run<E: Eight>(self) -> bool {
        let scales = self.eight.build_scales::<E, THREE>(false);
        let sums = self.eight.sums::<E, THREE, R, C>(&scales);
        self.eight
            .finish_outputs::<E, THREE>(sums, scales, self.values)
    }
}

/// Adds the products of some rows and columns, which all have the same length, into `now`.
#[inline(always)]
fn add_products<E: Eight, const THREE: bool, const R: usize, const C: usize>(
    now: &mut [[Raised<E, THREE>; C]; R],
    a: [&[f64]; R],
    b: [&[f64]; C],
) {
    let len = a[0].len();
    let (eights, rest) = (len / 8, len / 8 * 8);
    let (mut rows, mut columns) = ([&[[0.0; 8]; 0][..]; R], [&[[0.0; 8]; 0][..]; C]);
    for (row, a) in rows.iter_mut().zip(&a) {
        *row = &a.as_chunks().0[..eights];
    }
    for (column, b) in columns.iter_mut().zip(&b) {
        *column = &b.as_chunks().0[..eights];
    }
    let mut factors = [E::splat(0.0); C];
    for t in 0..eights {
        for (factor, column) in factors.iter_mut().zip(&columns) {
            *factor = E::load(&column[t]);
        }
        for (now, row) in now.iter_mut().zip(&rows) {
            let a = E::load(&row[t]);
            for (now, b) in now.iter_mut().zip(&factors) {
                *now = now.add_product(a, *b);
            }
        }
    }
    if rest < len {
        for (factor, b) in factors.iter_mut().zip(&b) {
            *factor = E::load_start(&b[rest..len]);
        }
        for (now, a) in now.iter_mut().zip(&a) {
            let a = E::load_start(&a[rest..len]);
            for (now, b) in now.iter_mut().zip(&factors) {
                *now = now.add_product(a, *b);
            }
        }
    }
}

/// The outputs that are [`OPEN`]. That is all of them if there are fewer than eight rows.
struct Singles<'a>(Narrow<'a>);

impl Job for Singles<'_> {
    /// As for [`Narrow`].
    type Out = Option<bool>;
    #[inline(always)]
    fn run<E: Eight>(self) -> Option<bool> {
        if E::REGISTERS >= 32 {
            self.0.singles::<E, 4, 2>()
        } else {
            self.0.singles::<E, 2, 1>()
        }
    }
}

/// The products for one output and the entry of `C`.
struct Terms<'a> {
    a: &'a [f64],
    b: &'a [f64],
    c: f64,
    /// One divided by the last digits of `a` and of `b`. NaN until somebody needs them.
    digits: [&'a mut f64; 2],
}

impl Terms<'_> {
    /// Both ends of the sum of all products less `c`. The errors in `scale` are those of
    /// [`shared_errors`] for `V` vectors.
    #[inline(always)]
    fn ends<E: Eight, const THREE: bool, const V: usize>(&mut self, scale: Scale<f64>) -> [f64; 2] {
        let Self { a, b, c, .. } = *self;
        let mut sum = Raised::<f64, THREE>::new(scale);
        if a.len() < FEW_PRODUCTS {
            for (&a, &b) in a.iter().zip(b) {
                sum = sum.add_product(a, b);
            }
        } else {
            sum = share::<E, THREE, V>(a, b, scale);
        }
        sum = sum.add_product(c, -1.0);
        let ends = sum.ends(scale);
        if ends[0] == ends[1] {
            return ends;
        }
        // The last digits of two entries often tell that something was rounded.
        let first = |entries: &[f64]| {
            let live = entries.iter().find(|x| !is_zero(x));
            live.map_or(0.0, |&x| inverse_digit(&[x]))
        };
        let ends = sum.ends(scale.unless_exact(first(a) * first(b)));
        if ends[0] != ends[1] {
            return ends;
        }
        let [of_a, of_b] = &mut self.digits;
        if of_a.is_nan() {
            **of_a = inverse_digit(a);
        }
        if of_b.is_nan() {
            **of_b = inverse_digit(b);
        }
        let inverse = **of_a * **of_b + inverse_digit(&[c]);
        sum.ends(scale.unless_exact(inverse))
    }

    /// The magnitudes of all products together, up to rounding errors, or more than that.
    #[inline(always)]
    fn magnitudes<E: Eight>(&self) -> f64 {
        let Self { a, b, .. } = *self;
        let (Some(last_a), Some(last_b)) = (a.last_chunk(), b.last_chunk()) else {
            let products = a.iter().zip(b).map(|(a, b)| (a * b).abs());
            return products.sum();
        };
        // The last eight count twice if there are not more of them.
        let mut sums = [E::splat(0.0); 4];
        sums[0] = E::load(last_a).abs() * E::load(last_b).abs();
        let ((a, few_a), (b, few_b)) = (
            a.as_chunks::<8>().0.as_chunks::<4>(),
            b.as_chunks::<8>().0.as_chunks::<4>(),
        );
        for (a, b) in a.iter().zip(b) {
            for ((sum, a), b) in sums.iter_mut().zip(a).zip(b) {
                *sum = E::load(a).abs().fma(E::load(b).abs(), *sum);
            }
        }
        for (a, b) in few_a.iter().zip(few_b) {
            sums[1] = E::load(a).abs().fma(E::load(b).abs(), sums[1]);
        }
        ((sums[0] + sums[1]) + (sums[2] + sums[3])).total()
    }

    /// Whether every product has a factor that is zero, and `c` is zero as well.
    #[inline(always)]
    fn vanish(&self) -> bool {
        let pairs = self.a.iter().zip(self.b);
        pairs.fold(is_zero(&self.c), |all, (a, b)| {
            all & (is_zero(a) | is_zero(b))
        })
    }
}

/// The largest number of products between two calls of [`Raised::settle`] in [`share`].
fn in_a_lane(k: usize, vectors: usize) -> usize {
    (k / (8 * vectors)).clamp(vectors, DEPTH)
}

/// The errors of a sum of `k` products and an entry of `C`, which `V` vectors [`share`].
fn shared_errors<const THREE: bool>(k: usize, vectors: usize) -> Errors {
    if k < FEW_PRODUCTS {
        return Errors::new::<THREE>(k + 1, k + 1, 1);
    }
    // One lane takes in the entry of `C` as well.
    Errors::new::<THREE>(k + 1, in_a_lane(k, vectors) + 1, 8 * (vectors + 1))
}

/// Adds the products of `a` and `b` to `V` running sums of eight lanes and to one for the rest,
/// and returns what all of them have together. There must be at least eight products, and no lane
/// takes more than [`in_a_lane`] of them.
#[inline(always)]
fn share<E: Eight, const THREE: bool, const V: usize>(
    a: &[f64],
    b: &[f64],
    scale: Scale<f64>,
) -> Raised<f64, THREE> {
    let empty = Raised::<E, THREE>::new(scale.splat());
    let (mut now, mut rest) = ([empty; V], empty);
    let tail = (left_out(a), left_out(b));
    let ((a, few_a), (b, few_b)) = (
        a.as_chunks::<8>().0.as_chunks::<V>(),
        b.as_chunks::<8>().0.as_chunks::<V>(),
    );
    for (a, b) in a.chunks(DEPTH).zip(b.chunks(DEPTH)) {
        for now in &mut now {
            *now = now.settle();
        }
        for (a, b) in a.iter().zip(b) {
            for ((now, a), b) in now.iter_mut().zip(a).zip(b) {
                *now = now.add_product(E::load(a), E::load(b));
            }
        }
    }
    for (a, b) in few_a.iter().zip(few_b) {
        rest = rest.add_product(E::load(a), E::load(b));
    }
    if let (Some((a, count)), Some((b, _))) = tail {
        rest = rest.add_product(E::load(a).and(E::last(count)), E::load(b));
    }
    for now in now {
        rest = rest.merge(now, scale.splat());
    }
    rest.fold8(scale)
}
