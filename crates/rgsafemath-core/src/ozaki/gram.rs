// MIT License
// Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>

//! Exact Gram matrices `X^T X` of tables with `u16` entries.
//!
//! # The kernel
//!
//! Two rows of a table share one number of 32 bits for each column, a *unit*. An instruction for
//! pairs of 16 bits multiplies the units of two columns and adds both products to a running sum
//! of 32 bits. This takes four times as many products at once as a fused operation on binary64.
//!
//! The running sums do not overflow in a block of [`Plan::pairs`] pairs of rows, which depends on
//! the largest entry. After a block they are added to the sums of 64 bits.
//!
//! The instruction takes numbers with a sign, and the products of large entries soon fill 32
//! bits. If there are entries from `2^13` on, the second factor of a product is split into two
//! bytes, and `2^15` is subtracted from the first one. The sums of the columns tell what to add
//! at the end.
//!
//! # Panels
//!
//! A block is stored in panels of [`WIDTH`] columns, one pair of rows after the other. The same
//! panels hold both factors, and only pairs of panels on and above the diagonal are multiplied.

#[cfg(not(feature = "std"))]
use alloc::{vec, vec::Vec};

use crate::shared::{for_rows, threads};

/// Pairwise-coprime INT8-range moduli from Ozaki, Uchino & Imamura (arXiv:2504.08009).
pub const OZAKI_II_INT8_MODULI: [u32; 16] = [
    256, 255, 253, 251, 247, 239, 233, 229, 227, 223, 217, 211, 199, 197, 193, 191,
];

/// Largest integer `2^53` such that every non-negative integer `<= 2^53` is exact in `f64`.
pub const F64_EXACT_INTEGER_MAX: u64 = 1_u64 << 53;

/// Error returned when an integer Gram product cannot be formed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OzakiError {
    /// Input slice length is not a multiple of the column count.
    Shape,
    /// An entry of the Gram matrix is above `u64::MAX`.
    Range,
}

impl core::fmt::Display for OzakiError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::Shape => write!(f, "input matrix length is not a multiple of n"),
            Self::Range => write!(
                f,
                "Ozaki-II INT8 moduli cannot cover the integer Gram range"
            ),
        }
    }
}

impl core::error::Error for OzakiError {}

/// Columns in a panel.
const WIDTH: usize = 32;

/// Most pairs of rows in a block.
const PAIRS: usize = 128;

/// From so many columns on, threads share the columns of a long table as well, and not the rows.
const MANY_COLUMNS: usize = 512;

/// The units of a pair of rows in a panel. The entry of the first row is in the lower half.
#[derive(Clone, Copy)]
#[repr(align(64))]
struct Row([u32; WIDTH]);

/// One vector or several, with as many lanes as a [`Row`] has units.
trait Units: Copy {
    /// Whether the registers have room for eight rows of sums.
    const MANY: bool;
    fn splat(unit: u32) -> Self;
    fn load(from: &Row) -> Self;
    /// Adds both products of the units of `a` and `b`, which are pairs of numbers with a sign. The
    /// sums are those modulo `2^32`.
    fn add_products(self, a: Self, b: Self) -> Self;
    fn row(self) -> Row;
}

impl Units for Row {
    const MANY: bool = false;
    #[inline(always)]
    fn splat(unit: u32) -> Self {
        Self([unit; WIDTH])
    }
    #[inline(always)]
    fn load(from: &Row) -> Self {
        *from
    }
    #[inline(always)]
    fn add_products(mut self, a: Self, b: Self) -> Self {
        let entry = |unit: u32, place| i32::from((unit >> place) as i16);
        for ((sum, a), b) in self.0.iter_mut().zip(a.0).zip(b.0) {
            let two = entry(a, 0) * entry(b, 0) + entry(a, 16) * entry(b, 16);
            *sum = sum.wrapping_add_signed(two);
        }
        self
    }
    #[inline(always)]
    fn row(self) -> Row {
        self
    }
}

/// A computation on [`Units`]. `run` must be `#[inline(always)]`.
trait Task {
    fn run<V: Units>(self);
}

/// Runs a task with the best instructions that this CPU has.
#[inline(always)]
fn dispatch(task: impl Task) {
    #[cfg(all(feature = "std", target_arch = "x86_64"))]
    {
        use std::is_x86_feature_detected as has;
        if has!("avx512bw") && has!("avx512vnni") {
            // Safety: the CPU has these instructions.
            return unsafe { x86::run_vnni(task) };
        }
        if has!("avx512bw") {
            // Safety: as above.
            return unsafe { x86::run_avx512(task) };
        }
        if has!("avx2") {
            // Safety: as above.
            return unsafe { x86::run_avx2(task) };
        }
    }
    task.run::<Row>();
}

/// What the panels have of an entry. Some of its bits are flipped, and `mask` keeps those from the
/// place `shift` on.
#[derive(Clone, Copy)]
struct Part {
    flip: u16,
    shift: u32,
    mask: u16,
}

/// How the entries of a table become units.
#[derive(Clone, Copy)]
struct Plan {
    cols: usize,
    /// Whether there are entries from `2^13` on.
    large: bool,
    /// Most pairs of rows in a block.
    pairs: usize,
}

impl Plan {
    fn new(rows: &[u16], cols: usize) -> Self {
        // As many bits as the largest entry has.
        let bits = 16 - rows.iter().fold(0_u16, |all, x| all | x).leading_zeros();
        let large = bits > 13;
        let pairs = if large {
            // The magnitudes of both products are below `2^24`, and a sum has a sign.
            PAIRS
        } else {
            // Both products are below `2^(2 bits + 1)` together.
            PAIRS.min(1 << (31 - 2 * bits))
        };
        Self { cols, large, pairs }
    }

    /// The parts of an entry that a block has panels for. The first factor of all products is in
    /// those of the first part.
    fn parts(&self) -> &'static [Part] {
        const fn part(flip: u16, shift: u32, mask: u16) -> Part {
            Part { flip, shift, mask }
        }
        const SMALL: [Part; 1] = [part(0, 0, u16::MAX)];
        const LARGE: [Part; 3] = [
            part(1 << 15, 0, u16::MAX),
            part(0, 0, 0xff),
            part(0, 8, 0xff),
        ];
        if self.large { &LARGE } else { &SMALL }
    }

    /// The parts that are an entry together: the index of each one, and its place.
    fn whole(&self) -> &'static [(usize, u32)] {
        if self.large {
            &[(1, 0), (2, 8)]
        } else {
            &[(0, 0)]
        }
    }

    fn panels(&self) -> usize {
        self.cols.div_ceil(WIDTH)
    }

    /// Nanoseconds that one core of a Xeon with AVX-512 is expected to take for so many rows.
    fn ns(&self, rows: usize) -> f64 {
        let cols = self.cols as f64;
        let entry = if self.large { 0.9 } else { 0.3 };
        let product = if self.large { 0.02 } else { 0.01 };
        rows as f64 * (entry + product * cols / 2.0) * (cols + WIDTH as f64)
    }

    /// Adds all products of the columns of `rows` on and above the diagonal to `gram`, and the
    /// entries to `sums`. The rows are at most one block, and `shared` is whether threads of the
    /// pool may help.
    fn add(
        &self,
        rows: &[u16],
        (gram, sums): (&mut [u64], &mut [u64]),
        units: &mut Vec<Row>,
        shared: bool,
    ) {
        let (parts, pairs) = (self.parts(), rows.len().div_ceil(2 * self.cols));
        units.resize(parts.len() * self.panels() * pairs, Row([0; WIDTH]));
        let mut ns = [4.0 * units.len() as f64, self.ns(2 * pairs)];
        if !shared {
            ns = [0.0; 2];
        }
        for_rows(
            units,
            pairs,
            ns[0],
            || (),
            |(), i, panel| {
                dispatch(Pack {
                    rows,
                    cols: self.cols,
                    first: i % self.panels() * WIDTH,
                    part: parts[i / self.panels()],
                    panel,
                });
            },
        );
        let block = Block {
            plan: self,
            units,
            pairs,
        };
        for_rows(
            gram,
            WIDTH * self.cols,
            ns[1],
            || (),
            |(), panel, gram| {
                dispatch(Products { block, panel, gram });
            },
        );
        dispatch(Sums { block, sums });
    }

    /// Adds the products and the entries of any number of rows.
    fn add_all(&self, rows: &[u16], (gram, sums): (&mut [u64], &mut [u64]), shared: bool) {
        let mut units = Vec::new();
        for rows in rows.chunks(2 * self.pairs * self.cols) {
            self.add(rows, (&mut *gram, &mut *sums), &mut units, shared);
        }
    }

    /// The same, with threads that take some rows each.
    #[cfg(feature = "par")]
    fn add_by_rows(&self, rows: &[u16], (gram, sums): (&mut [u64], &mut [u64]), some: usize) {
        use std::sync::{Mutex, PoisonError};

        /// The sums of a thread, which adds them to those of all others at its end.
        struct Own<'a, 'b> {
            gram: Vec<u64>,
            sums: Vec<u64>,
            all: &'a Mutex<(&'b mut [u64], &'b mut [u64])>,
        }

        impl Drop for Own<'_, '_> {
            fn drop(&mut self) {
                let cols = self.sums.len();
                let mut all = self.all.lock().unwrap_or_else(PoisonError::into_inner);
                let (gram, sums) = &mut *all;
                add_to(sums, &self.sums);
                let rows = gram
                    .chunks_exact_mut(cols)
                    .zip(self.gram.chunks_exact(cols));
                for (i, (all, own)) in rows.enumerate() {
                    add_to(&mut all[i..], &own[i..]);
                }
            }
        }

        let ns = self.ns(rows.len() / self.cols);
        let all = Mutex::new((gram, sums));
        let init = || Own {
            gram: vec![0; self.cols * self.cols],
            sums: vec![0; self.cols],
            all: &all,
        };
        let len = some * self.cols;
        let mut tasks = vec![(); rows.len().div_ceil(len)];
        for_rows(&mut tasks, 1, ns, init, |own, i, _| {
            let rows = &rows[i * len..rows.len().min((i + 1) * len)];
            self.add_all(rows, (&mut own.gram, &mut own.sums), false);
        });
    }
}

/// Adds numbers modulo `2^64`.
#[cfg(feature = "par")]
fn add_to(sums: &mut [u64], numbers: &[u64]) {
    for (sum, &x) in sums.iter_mut().zip(numbers) {
        *sum = sum.wrapping_add(x);
    }
}

/// Stores one part of the entries in a panel.
struct Pack<'a> {
    rows: &'a [u16],
    cols: usize,
    /// The first column of the panel.
    first: usize,
    part: Part,
    panel: &'a mut [Row],
}

impl Task for Pack<'_> {
    #[inline(always)]
    fn run<V: Units>(self) {
        let Self {
            rows,
            cols,
            first,
            part: Part { flip, shift, mask },
            panel,
        } = self;
        for (units, two) in panel.iter_mut().zip(rows.chunks(2 * cols)) {
            *units = Row([0; WIDTH]);
            // The last row can be short, or missing. Zeros are in its place, and a product has
            // one as its second factor if it has one as its first.
            for (row, place) in two.chunks(cols).zip([0, 16]) {
                let entries = row.get(first..).unwrap_or_default();
                for (unit, x) in units.0.iter_mut().zip(entries) {
                    *unit |= u32::from(((x ^ flip) >> shift) & mask) << place;
                }
            }
        }
    }
}

/// A block of rows in panels, those of the first part of the entries first.
#[derive(Clone, Copy)]
struct Block<'a> {
    plan: &'a Plan,
    units: &'a [Row],
    pairs: usize,
}

impl<'a> Block<'a> {
    #[inline(always)]
    fn panel(&self, part: usize, panel: usize) -> &'a [Row] {
        &self.units[(part * self.plan.panels() + panel) * self.pairs..][..self.pairs]
    }
}

/// Adds the products of the columns in a panel with those from there on to rows of a Gram matrix.
struct Products<'a> {
    block: Block<'a>,
    panel: usize,
    gram: &'a mut [u64],
}

/// The sums of products of `R` columns of a panel, from `first` on, and all columns of another one.
#[inline(always)]
fn tile<V: Units, const R: usize>(a: &[Row], first: usize, b: &[Row]) -> [Row; R] {
    let mut sums = [V::splat(0); R];
    for (a, b) in a.iter().zip(b) {
        let b = V::load(b);
        for (sum, &a) in sums.iter_mut().zip(&a.0[first..first + R]) {
            *sum = sum.add_products(V::splat(a), b);
        }
    }
    let mut rows = [Row([0; WIDTH]); R];
    for (row, sum) in rows.iter_mut().zip(sums) {
        *row = sum.row();
    }
    rows
}

impl Products<'_> {
    #[inline(always)]
    fn tiles<V: Units, const R: usize>(self) {
        let Self { block, panel, gram } = self;
        let Plan { cols, large, .. } = *block.plan;
        let a = block.panel(0, panel);
        for other in panel..block.plan.panels() {
            let (start, end) = (other * WIDTH, cols.min((other + 1) * WIDTH));
            for &(part, place) in block.plan.whole() {
                let b = block.panel(part, other);
                for (at, gram) in gram.chunks_mut(R * cols).enumerate() {
                    let sums = tile::<V, R>(a, at * R, b);
                    for (r, (gram, sums)) in gram.chunks_exact_mut(cols).zip(&sums).enumerate() {
                        // Below the diagonal there is nothing.
                        let from = start.max(panel * WIDTH + at * R + r);
                        let sums = &sums.0[from - start..];
                        for (entry, &sum) in gram[from..end].iter_mut().zip(sums) {
                            let sum = if large {
                                i64::from(sum as i32) as u64
                            } else {
                                u64::from(sum)
                            };
                            *entry = entry.wrapping_add(sum << place);
                        }
                    }
                }
            }
        }
    }
}

impl Task for Products<'_> {
    #[inline(always)]
    fn run<V: Units>(self) {
        if V::MANY {
            self.tiles::<V, 8>();
        } else {
            self.tiles::<V, 2>();
        }
    }
}

/// Adds the entries of each column to `sums`.
struct Sums<'a> {
    block: Block<'a>,
    sums: &'a mut [u64],
}

impl Task for Sums<'_> {
    #[inline(always)]
    fn run<V: Units>(self) {
        let Self { block, sums } = self;
        for &(part, place) in block.plan.whole() {
            for (panel, sums) in sums.chunks_mut(WIDTH).enumerate() {
                let mut sum = V::splat(0);
                for units in block.panel(part, panel) {
                    // Both entries times one.
                    sum = sum.add_products(V::splat(0x0001_0001), V::load(units));
                }
                for (all, sum) in sums.iter_mut().zip(sum.row().0) {
                    *all += u64::from(sum) << place;
                }
            }
        }
    }
}

/// The upper triangle of the Gram matrix, and the sum of each column. The last row can be short.
///
/// # Panics
/// If `cols * cols` overflows.
fn gram_upper(rows: &[u16], cols: usize) -> (Vec<u64>, Vec<u64>) {
    let Some(size) = cols.checked_mul(cols) else {
        panic!("gram_upper: cols * cols overflows");
    };
    let mut gram = vec![0; size];
    let mut sums = vec![0; cols];
    if cols == 0 {
        return (gram, sums);
    }
    let plan = Plan::new(rows, cols);
    // A thread with sums of its own takes about 2.5 ns for each of them. Its rows have to take
    // longer, and there have to be enough of them for some threads.
    let least = 2.5 * (cols * cols) as f64 / plan.ns(1);
    let some = (least as usize + 1).next_multiple_of(2 * plan.pairs);
    let count = rows.len() / cols;
    if cols < MANY_COLUMNS && count >= 4 * some && threads(plan.ns(count)) > 1 {
        #[cfg(feature = "par")]
        plan.add_by_rows(rows, (&mut gram, &mut sums), some);
    } else {
        plan.add_all(rows, (&mut gram, &mut sums), true);
    }
    if plan.large {
        // The first factors were `2^15` too small.
        for (i, row) in gram.chunks_exact_mut(cols).enumerate() {
            for (entry, sum) in row[i..].iter_mut().zip(&sums[i..]) {
                *entry = entry.wrapping_add(sum << 15);
            }
        }
    }
    (gram, sums)
}

/// Returns `true` when every `u64` value converts to `f64` with zero rounding.
#[inline]
pub fn u64_values_fit_f64(values: &[u64]) -> bool {
    values.iter().all(|&v| v <= F64_EXACT_INTEGER_MAX)
}

/// Direct exact `u64` upper-triangular Gram `G = X^T X` and column sums for `u16` rows.
///
/// # Panics
/// If `cols * cols` overflows.
pub fn gram_upper_u64(rows: &[u16], cols: usize) -> (Vec<u64>, Vec<u64>) {
    gram_upper(rows, cols)
}

/// Scalar `f64` upper-triangular rank-1 Gram.
pub fn gram_upper_f64(rows: &[u16], cols: usize) -> (Vec<f64>, Vec<f64>) {
    let mut gram = vec![0.0_f64; cols * cols];
    let mut mean = vec![0.0_f64; cols];
    if cols == 0 {
        return (gram, mean);
    }
    for row in rows.chunks(cols) {
        for (i, &di) in row.iter().enumerate() {
            let xi = f64::from(di);
            mean[i] += xi;
            let base = i * cols;
            for (j, &dj) in row.iter().enumerate().skip(i) {
                gram[base + j] += xi * f64::from(dj);
            }
        }
    }
    (gram, mean)
}

/// Scalar `f32` upper-triangular rank-1 Gram (mixed-precision reference).
pub fn gram_upper_f32(rows: &[u16], cols: usize) -> (Vec<f32>, Vec<f32>) {
    let mut gram = vec![0.0_f32; cols * cols];
    let mut mean = vec![0.0_f32; cols];
    if cols == 0 {
        return (gram, mean);
    }
    for row in rows.chunks(cols) {
        for (i, &di) in row.iter().enumerate() {
            let xi = f32::from(di);
            mean[i] += xi;
            let base = i * cols;
            for (j, &dj) in row.iter().enumerate().skip(i) {
                gram[base + j] += xi * f32::from(dj);
            }
        }
    }
    (gram, mean)
}

/// The Gram matrix of [`gram_upper_f64`], bit by bit, from the integers of [`gram_upper_u64`].
///
/// # Panics
/// If `cols * cols` overflows.
pub fn gram_upper_f64_simd(rows: &[u16], cols: usize) -> (Vec<f64>, Vec<f64>) {
    let (gram, sums) = gram_upper(rows, cols);
    // The largest entry is on the diagonal, and no column sum is larger.
    if (0..cols).any(|i| gram[i * cols + i] > F64_EXACT_INTEGER_MAX) {
        // The sums round on the way, one row after the other.
        return gram_upper_f64(rows, cols);
    }
    // The conversion of an `i64` is faster.
    let floats = |all: Vec<u64>| all.into_iter().map(|x| x as i64 as f64).collect();
    (floats(gram), floats(sums))
}

/// Exact upper-triangular Gram `G = X^T X` and column sums, with a check of the shape and range.
///
/// The result is that of the residues modulo [`OZAKI_II_INT8_MODULI`], which cover all entries.
///
/// # Errors
/// [`OzakiError::Shape`] if the length of `rows` is no multiple of `cols`, and
/// [`OzakiError::Range`] if an entry is above `u64::MAX`, which takes `2^32` rows.
///
/// # Panics
/// If `cols * cols` overflows.
pub fn gram_upper_ozaki_ii(rows: &[u16], cols: usize) -> Result<(Vec<u64>, Vec<u64>), OzakiError> {
    const MOST: u128 = u64::MAX as u128;
    if !rows.len().is_multiple_of(cols) {
        return Err(OzakiError::Shape);
    }
    let square = |x: u16| u128::from(x) * u128::from(x);
    let count = rows.len().checked_div(cols).unwrap_or(0);
    if count as u128 * square(u16::MAX) > MOST {
        // The largest entry is on the diagonal, and no column sum is larger.
        let mut squares = vec![0; cols];
        for row in rows.chunks_exact(cols) {
            for (sum, &x) in squares.iter_mut().zip(row) {
                *sum += square(x);
            }
        }
        if squares.iter().any(|sum| *sum > MOST) {
            return Err(OzakiError::Range);
        }
    }
    Ok(gram_upper(rows, cols))
}

#[cfg(all(feature = "std", target_arch = "x86_64"))]
mod x86 {
    use super::{Row, Task, Units};
    use core::arch::x86_64::*;

    /// [`Units`] in `N` vectors of `$lanes` lanes.
    macro_rules! units {
        ($name:ident, $vector:ty, $n:literal, $lanes:literal, $many:literal,
         $splat:ident, $load:ident, $store:ident, |$sum:ident, $a:ident, $b:ident| $add:expr) => {
            #[derive(Clone, Copy)]
            pub(super) struct $name([$vector; $n]);

            impl Units for $name {
                const MANY: bool = $many;
                #[inline(always)]
                fn splat(unit: u32) -> Self {
                    // Safety: these vectors exist only below a function with their features.
                    Self([unsafe { $splat(unit as i32) }; $n])
                }
                #[inline(always)]
                fn load(from: &Row) -> Self {
                    let mut all = Self::splat(0);
                    for (i, x) in all.0.iter_mut().enumerate() {
                        // Safety: as above, and `N` vectors have the lanes of a row.
                        *x = unsafe { $load(from.0.as_ptr().add(i * $lanes).cast()) };
                    }
                    all
                }
                #[inline(always)]
                fn add_products(mut self, a: Self, b: Self) -> Self {
                    for (sum, (a, b)) in self.0.iter_mut().zip(a.0.into_iter().zip(b.0)) {
                        let ($sum, $a, $b) = (*sum, a, b);
                        // Safety: as above.
                        *sum = unsafe { $add };
                    }
                    self
                }
                #[inline(always)]
                fn row(self) -> Row {
                    let mut to = Row([0; super::WIDTH]);
                    for (i, x) in self.0.into_iter().enumerate() {
                        // Safety: as above.
                        unsafe { $store(to.0.as_mut_ptr().add(i * $lanes).cast(), x) };
                    }
                    to
                }
            }
        };
    }
    units!(
        Vnni,
        __m512i,
        2,
        16,
        true,
        _mm512_set1_epi32,
        _mm512_loadu_si512,
        _mm512_storeu_si512,
        |sum, a, b| _mm512_dpwssd_epi32(sum, a, b)
    );
    units!(
        Zmm,
        __m512i,
        2,
        16,
        true,
        _mm512_set1_epi32,
        _mm512_loadu_si512,
        _mm512_storeu_si512,
        |sum, a, b| _mm512_add_epi32(sum, _mm512_madd_epi16(a, b))
    );
    units!(
        Ymm,
        __m256i,
        4,
        8,
        false,
        _mm256_set1_epi32,
        _mm256_loadu_si256,
        _mm256_storeu_si256,
        |sum, a, b| _mm256_add_epi32(sum, _mm256_madd_epi16(a, b))
    );

    #[target_feature(enable = "avx512f,avx512bw,avx512vnni")]
    pub(super) fn run_vnni(task: impl Task) {
        task.run::<Vnni>();
    }

    #[target_feature(enable = "avx512f,avx512bw")]
    pub(super) fn run_avx512(task: impl Task) {
        task.run::<Zmm>();
    }

    #[target_feature(enable = "avx2")]
    pub(super) fn run_avx2(task: impl Task) {
        task.run::<Ymm>();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lanes::packed::testing::Bits;

    /// The definition, one product after the other.
    fn naive(rows: &[u16], cols: usize) -> (Vec<u64>, Vec<u64>) {
        let (mut gram, mut sums) = (vec![0; cols * cols], vec![0; cols]);
        for row in rows.chunks(cols) {
            for (i, &x) in row.iter().enumerate() {
                sums[i] += u64::from(x);
                for (j, &y) in row.iter().enumerate().skip(i) {
                    gram[i * cols + j] += u64::from(x) * u64::from(y);
                }
            }
        }
        (gram, sums)
    }

    /// Entries of up to `width` bits. Every seventh one has all of them.
    fn table(bits: &mut Bits, len: usize, width: u32) -> Vec<u16> {
        let entry = |x: u64| match x % 7 {
            0 => u16::MAX >> (16 - width),
            _ => (x >> 32) as u16 >> (16 - width),
        };
        (0..len).map(|_| entry(bits.next())).collect()
    }

    /// Each kind of entry, with sizes next to those of panels, tiles and blocks. Threads share the
    /// rows of the longest tables.
    #[test]
    fn gram_matrices_are_the_sums_of_their_products() {
        let mut bits = Bits(1);
        for width in [1, 8, 12, 13, 14, 15, 16] {
            for cols in [1, 2, 7, 8, 31, 33, 65] {
                for count in [0, 1, 2, 3, 15, 17, 64, 255, 257, 1203] {
                    let mut rows = table(&mut bits, count * cols, width);
                    if count % 4 == 3 {
                        // The last row is short.
                        rows.truncate(rows.len() - cols / 2);
                    }
                    let want = naive(&rows, cols);
                    let what = alloc::format!("{count} rows, {cols} columns, {width} bits");
                    assert_eq!(gram_upper_u64(&rows, cols), want, "{what}");
                    let floats = gram_upper_f64_simd(&rows, cols);
                    assert_eq!(floats, gram_upper_f64(&rows, cols), "{what}");
                    let checked = gram_upper_ozaki_ii(&rows, cols);
                    if rows.len().is_multiple_of(cols) {
                        assert_eq!(checked, Ok(want), "{what}");
                    } else {
                        assert_eq!(checked, Err(OzakiError::Shape), "{what}");
                    }
                }
            }
        }
    }

    #[test]
    fn threads_share_the_columns_of_wide_tables() {
        let mut bits = Bits(2);
        for (count, width) in [(5, 16), (70, 12), (300, 9)] {
            let cols = MANY_COLUMNS + 11;
            let rows = table(&mut bits, count * cols, width);
            assert_eq!(gram_upper_u64(&rows, cols), naive(&rows, cols));
        }
    }

    /// The largest entries that a kind of block has. Its running sums come close to `2^32`.
    #[test]
    fn full_blocks_do_not_overflow() {
        for width in 1..=16 {
            let (cols, most) = (35, u16::MAX >> (16 - width));
            let rows = vec![most; 2 * PAIRS * cols];
            let want = 2 * PAIRS as u64 * u64::from(most) * u64::from(most);
            let (gram, sums) = gram_upper_u64(&rows, cols);
            for (at, &x) in gram.iter().enumerate() {
                let upper = at / cols <= at % cols;
                assert_eq!(x, if upper { want } else { 0 }, "{width} bits");
            }
            assert_eq!(sums, vec![2 * PAIRS as u64 * u64::from(most); cols]);
        }
    }

    #[test]
    fn empty_tables_have_empty_gram_matrices() {
        assert_eq!(gram_upper_u64(&[], 0), (vec![], vec![]));
        assert_eq!(gram_upper_u64(&[1], 0), (vec![], vec![]));
        assert_eq!(gram_upper_f64_simd(&[1], 0), (vec![], vec![]));
        assert_eq!(gram_upper_u64(&[], 2), (vec![0; 4], vec![0; 2]));
        assert_eq!(gram_upper_ozaki_ii(&[], 0), Ok((vec![], vec![])));
        assert_eq!(gram_upper_ozaki_ii(&[1], 0), Err(OzakiError::Shape));
    }

    #[test]
    #[should_panic(expected = "cols * cols overflows")]
    fn a_square_that_overflows_is_refused() {
        gram_upper_f64_simd(&[1], 1_usize << (usize::BITS / 2));
    }

    /// All tasks of a block.
    struct Whole<'a> {
        rows: &'a [u16],
        plan: &'a Plan,
        gram: &'a mut [u64],
        sums: &'a mut [u64],
    }

    impl Task for Whole<'_> {
        #[inline(always)]
        fn run<V: Units>(self) {
            let Self { rows, plan, .. } = self;
            let (cols, pairs) = (plan.cols, rows.len().div_ceil(2 * plan.cols));
            let (panels, parts) = (plan.panels(), plan.parts());
            let mut units = vec![Row([1; WIDTH]); parts.len() * panels * pairs];
            for (i, panel) in units.chunks_mut(pairs).enumerate() {
                let (first, part) = (i % panels * WIDTH, parts[i / panels]);
                Pack {
                    rows,
                    cols,
                    first,
                    part,
                    panel,
                }
                .run::<V>();
            }
            let units = &units[..];
            let block = Block { plan, units, pairs };
            for (panel, gram) in self.gram.chunks_mut(WIDTH * cols).enumerate() {
                Products { block, panel, gram }.run::<V>();
            }
            let sums = self.sums;
            Sums { block, sums }.run::<V>();
        }
    }

    #[test]
    fn every_isa_adds_the_same_products() {
        let mut bits = Bits(3);
        for width in [1, 8, 12, 13, 14, 15, 16] {
            for cols in [1, 5, 32, 47, 70] {
                let rows = table(&mut bits, 16 * cols - cols / 2, width);
                let (mut want, plan) = (naive(&rows, cols), Plan::new(&rows, cols));
                if plan.large {
                    for (at, entry) in want.0.iter_mut().enumerate() {
                        if at / cols <= at % cols {
                            *entry = entry.wrapping_sub(want.1[at % cols] << 15);
                        }
                    }
                }
                let check = |isa: &str, run: &dyn Fn(Whole)| {
                    let (mut gram, mut sums) = (vec![0; cols * cols], vec![0; cols]);
                    run(Whole {
                        rows: &rows,
                        plan: &plan,
                        gram: &mut gram,
                        sums: &mut sums,
                    });
                    assert_eq!((gram, sums), want, "{isa}, {cols} columns, {width} bits");
                };
                check("plain numbers", &|whole| whole.run::<Row>());
                #[cfg(all(feature = "std", target_arch = "x86_64"))]
                {
                    use std::is_x86_feature_detected as has;
                    // Safety: the CPU has the instructions of each call.
                    unsafe {
                        if has!("avx2") {
                            check("AVX2", &|whole| x86::run_avx2(whole));
                        }
                        if has!("avx512bw") {
                            check("AVX-512BW", &|whole| x86::run_avx512(whole));
                        }
                        if has!("avx512bw") && has!("avx512vnni") {
                            check("AVX-512 VNNI", &|whole| x86::run_vnni(whole));
                        }
                    }
                }
            }
        }
    }
}
