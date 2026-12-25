// MIT License
// Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>

//! Face-neighbor stencils on grids in any storage order.
//!
//! A cell becomes the sum of its face neighbors minus `2 * dim` times itself. One kernel does
//! this for whole rows, in vectors of eight numbers. Several steps go through the grid together,
//! tile by tile, so that the caches hold what one step leaves for the next one.
//!
//! The tiles, the threads, the storage order and the CPU have no influence on the bits.

use super::{Boundary, GridLayout, VectorLayout};
use crate::environment::in_default;
use crate::lanes::packed::dispatch;
use crate::shared::{for_rows, threads};
use alloc::vec;
use alloc::vec::Vec;

mod bricks;
mod plan;
mod sheet;
mod sweep;

use bricks::BrickStep;
pub(super) use bricks::Bricks;
use plan::Plan;
use sheet::{Form, Kind, LONGEST};
use sweep::{Grid, Scratch, Sweep};

/// Arithmetic body of a face-neighbor stencil.
///
/// The bodies from [`Self::Strided`] to [`Self::Runs`] and from [`Self::Shift`] on run the same
/// kernel, and their results have the bits of [`Self::Decode`].
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[repr(u32)]
pub enum StencilBody {
    /// The definition, cell by cell, without any of the faster paths.
    /// It is there to check the others.
    Decode = 0,
    /// The kernel for rows.
    Strided = 1,
    /// The kernel for rows. This is the default.
    StridedSimd = 2,
    /// The kernel for rows.
    Table = 3,
    /// The kernel for rows.
    TableSimd = 4,
    /// The kernel for rows.
    Runs = 5,
    /// The two neighbors of each axis are added first.
    /// The bits can differ from those of the decode body.
    Pairwise = 6,
    /// The center comes in with a fused multiply-add.
    /// The bits can differ from those of the decode body.
    Fused = 7,
    /// The kernel for rows.
    Shift = 8,
    /// The kernel for rows.
    Brick = 9,
    /// The kernel for rows.
    Contig = 10,
    /// The kernel for rows, on a curve of bricks only.
    /// A layout that is not a curve of bricks rejects this body.
    CurveBrick = 11,
}

impl StencilBody {
    /// Body with the given ABI code.
    #[must_use]
    pub const fn from_code(code: u32) -> Option<Self> {
        match code {
            0 => Some(Self::Decode),
            1 => Some(Self::Strided),
            2 => Some(Self::StridedSimd),
            3 => Some(Self::Table),
            4 => Some(Self::TableSimd),
            5 => Some(Self::Runs),
            6 => Some(Self::Pairwise),
            7 => Some(Self::Fused),
            8 => Some(Self::Shift),
            9 => Some(Self::Brick),
            10 => Some(Self::Contig),
            11 => Some(Self::CurveBrick),
            _ => None,
        }
    }

    /// Whether this body keeps the bits of the decode body.
    #[must_use]
    pub const fn keeps_bits(self) -> bool {
        !matches!(self, Self::Pairwise | Self::Fused)
    }
}

/// Memory behavior of a face-neighbor stencil.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[repr(u32)]
pub enum StencilMemory {
    /// Ordinary loads and stores.
    Cached = 0,
    /// Software prefetch ahead of the loads.
    Prefetch = 1,
    /// The output is written past the caches where its rows are contiguous.
    /// This pays for a grid that is larger than the last-level cache.
    Streaming = 2,
}

impl StencilMemory {
    /// Memory mode with the given ABI code.
    #[must_use]
    pub const fn from_code(code: u32) -> Option<Self> {
        match code {
            0 => Some(Self::Cached),
            1 => Some(Self::Prefetch),
            2 => Some(Self::Streaming),
            _ => None,
        }
    }
}

/// Threading of a face-neighbor stencil.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[repr(u32)]
pub enum StencilThreads {
    /// One thread.
    Serial = 0,
    /// Tiles of the grid on the thread pool.
    Parallel = 1,
}

impl StencilThreads {
    /// Thread mode with the given ABI code.
    #[must_use]
    pub const fn from_code(code: u32) -> Option<Self> {
        match code {
            0 => Some(Self::Serial),
            1 => Some(Self::Parallel),
            _ => None,
        }
    }
}

/// What one stencil call does with the table of a curve.
///
/// A Morton, Hilbert, or Peano grid needs the place of each brick in memory, and a curve
/// through single cells that of each cell.
/// [`crate::GridNeighbors`] holds a table of its own and does not use this option.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[repr(u32)]
pub enum StencilTable {
    /// Every call makes the table.
    Rebuild = 0,
    /// The process keeps the tables of the last four grids with at most one million cells.
    /// Without `std`, every call makes the table.
    Reuse = 1,
}

impl StencilTable {
    /// Table policy with the given ABI code.
    #[must_use]
    pub const fn from_code(code: u32) -> Option<Self> {
        match code {
            0 => Some(Self::Rebuild),
            1 => Some(Self::Reuse),
            _ => None,
        }
    }
}

/// Fewest cells in a chunk of bricks that one thread takes at a time.
pub const DEFAULT_STENCIL_CHUNK_CELLS: usize = 1024;

/// Largest accepted step count.
/// Zero and one both mean a single step.
pub const MAX_STENCIL_STEPS: u32 = 64;

/// Options for a face-neighbor stencil.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct StencilOptions {
    /// Arithmetic body.
    pub body: StencilBody,
    /// Memory behavior.
    pub memory: StencilMemory,
    /// Threading.
    pub threads: StencilThreads,
    /// Prefetch distance in bytes.
    /// Zero disables prefetch.
    /// Cached and streaming modes ignore this field.
    pub prefetch_bytes: u32,
    /// Cells that one thread takes at a time, in whole bricks or in whole planes of the first
    /// axis.
    /// Zero lets the library choose.
    pub chunk_cells: usize,
    /// Stored scalars below which a parallel stencil runs on one thread.
    ///
    /// Zero is no floor: a parallel call uses the pool at every length.
    /// The default is 65536 scalars, the same floor as a grid walk, so a
    /// small grid does not pay to launch workers.
    pub parallel_threshold: usize,
    /// Whether a call makes the table of a curve or reuses one.
    pub table: StencilTable,
    /// Applications of this body.
    /// Zero and one run a single step.
    /// The result of a larger count has the bits of that many one-step calls.
    /// Several steps go through the grid together, tile by tile.
    /// A count above [`MAX_STENCIL_STEPS`] is rejected.
    pub steps: u32,
}

impl Default for StencilOptions {
    fn default() -> Self {
        Self {
            body: StencilBody::StridedSimd,
            memory: StencilMemory::Cached,
            threads: StencilThreads::Serial,
            prefetch_bytes: 256,
            chunk_cells: 0,
            parallel_threshold: 1 << 16,
            table: StencilTable::Rebuild,
            steps: 0,
        }
    }
}

impl StencilOptions {
    /// Options for one body with cached serial memory.
    #[must_use]
    pub fn new(body: StencilBody) -> Self {
        Self {
            body,
            ..Self::default()
        }
    }

    fn parallel(&self, scalars: usize) -> bool {
        self.threads == StencilThreads::Parallel && scalars >= self.parallel_threshold
    }

    /// Nanoseconds that decide how many threads share a loop. The threshold of these options
    /// replaces the usual one.
    fn time(&self, scalars: usize) -> f64 {
        if self.parallel(scalars) {
            f64::INFINITY
        } else {
            0.0
        }
    }
}

/// Runs a stencil. `false` when a buffer has the wrong length, or when the layout or the number
/// of steps does not fit the options.
pub(super) fn run(
    g: &GridLayout,
    bricks: Option<&Bricks>,
    input: &[f64],
    output: &mut [f64],
    boundary: Boundary,
    opts: StencilOptions,
) -> bool {
    if g.scalars() != Some(input.len())
        || output.len() != input.len()
        || opts.steps > MAX_STENCIL_STEPS
        || opts.body == StencilBody::CurveBrick && !g.curve_bricks()
    {
        return false;
    }
    in_default(|| {
        if opts.body == StencilBody::Decode {
            decode(g, input, output, boundary, &opts);
            return true;
        }
        let mut run = |bricks: &Bricks| Stencil::new(g, bricks, boundary, &opts).run(input, output);
        match bricks {
            Some(bricks) => run(bricks),
            #[cfg(feature = "std")]
            None if opts.table == StencilTable::Reuse => match reused(g) {
                Some(bricks) => run(&bricks),
                None => return false,
            },
            None => match Bricks::new(g) {
                Some(bricks) => run(&bricks),
                None => return false,
            },
        }
        true
    })
}

/// The bricks of a grid, which stay in memory for the next call unless there are many.
#[cfg(feature = "std")]
fn reused(g: &GridLayout) -> Option<alloc::sync::Arc<Bricks>> {
    use alloc::sync::Arc;
    use std::sync::{Mutex, PoisonError};

    const MOST_CELLS: u64 = 1_000_000;
    const MOST_GRIDS: usize = 4;
    static KEPT: Mutex<Vec<(GridLayout, Arc<Bricks>)>> = Mutex::new(Vec::new());

    if g.cells > MOST_CELLS {
        return Bricks::new(g).map(Arc::new);
    }
    let lock = || KEPT.lock().unwrap_or_else(PoisonError::into_inner);
    if let Some((_, bricks)) = lock().iter().find(|(other, _)| other == g) {
        return Some(Arc::clone(bricks));
    }
    let bricks = Arc::new(Bricks::new(g)?);
    let mut kept = lock();
    if kept.len() == MOST_GRIDS {
        kept.remove(0);
    }
    kept.push((*g, Arc::clone(&bricks)));
    Some(bricks)
}

/// The stencil by its definition.
fn decode(
    g: &GridLayout,
    input: &[f64],
    output: &mut [f64],
    boundary: Boundary,
    opts: &StencilOptions,
) {
    const CHUNK: usize = 256;
    let cells = g.cells as usize;
    let step = |input: &[f64], output: &mut [f64]| {
        for_rows(
            output,
            CHUNK,
            opts.time(input.len()),
            || (),
            |_, k, chunk| {
                for (i, x) in chunk.iter_mut().enumerate() {
                    let at = k * CHUNK + i;
                    let (cell, comp) = match g.vector {
                        VectorLayout::Scalar => (at, 0),
                        VectorLayout::AoS => (at / 3, at % 3),
                        VectorLayout::SoA => (at % cells, at / cells),
                    };
                    *x = g.stencil_value(input, cell as u64, comp, boundary);
                }
            },
        );
    };
    step(input, output);
    for _ in 1..opts.steps {
        let before = output.to_vec();
        step(&before, output);
    }
}

/// A stencil on a grid that consists of bricks.
struct Stencil<'a> {
    bricks: &'a Bricks,
    /// Planes, rows of a plane, and scalars of a row.
    size: [usize; 3],
    /// Grids that follow each other in memory, one for each component that is stored by itself.
    parts: usize,
    boundary: Boundary,
    kind: Kind,
    opts: &'a StencilOptions,
}

impl<'a> Stencil<'a> {
    fn new(
        g: &GridLayout,
        bricks: &'a Bricks,
        boundary: Boundary,
        opts: &'a StencilOptions,
    ) -> Self {
        let [parts, width] = g.vector.parts();
        let [planes, rows, len] = bricks.size;
        let ahead = if opts.memory == StencilMemory::Prefetch {
            opts.prefetch_bytes as usize / 8
        } else {
            0
        };
        Self {
            bricks,
            size: [planes, rows, len * width],
            parts,
            boundary,
            kind: Kind {
                form: Form::of(opts.body),
                three: g.dim == 3,
                width,
                ahead,
            },
            opts,
        }
    }

    /// Nanoseconds for a loop over all parts.
    fn time(&self) -> f64 {
        self.opts
            .time(self.parts * self.size.iter().product::<usize>())
    }

    /// Threads that share the tiles.
    fn threads(&self) -> usize {
        threads(self.time())
    }

    fn run(&self, input: &[f64], output: &mut [f64]) {
        let steps = self.opts.steps.max(1) as usize;
        let brick = self.bricks.volume() * self.kind.width;
        let one = self.bricks.count == [1; 3];
        if steps == 1 && !one && brick >= 8 && self.bricks.tile[2] * self.kind.width <= LONGEST {
            self.brick_step(input, output);
        } else {
            let plan = Plan::new(self, steps);
            self.sweeps(input, output, steps, &plan);
        }
    }

    /// One step, brick by brick in the order of the output.
    fn brick_step(&self, input: &[f64], output: &mut [f64]) {
        let brick = self.bricks.volume() * self.kind.width;
        let cells = match self.opts.chunk_cells {
            0 => DEFAULT_STENCIL_CHUNK_CELLS,
            cells => cells,
        };
        let chunk = cells.div_ceil(self.bricks.volume());
        let part = output.len() / self.parts;
        let time = self.opts.time(output.len());
        for (input, output) in input.chunks(part).zip(output.chunks_mut(part)) {
            let stream = self.opts.memory == StencilMemory::Streaming;
            for_rows(
                output,
                chunk * brick,
                time,
                || vec![0.0; if stream { brick } else { 0 }],
                |between, k, output| {
                    dispatch(BrickStep {
                        bricks: self.bricks,
                        boundary: self.boundary,
                        kind: self.kind,
                        between: stream.then_some(between.as_mut_ptr()),
                        input: input.as_ptr(),
                        place: k * chunk,
                        output: output.as_mut_ptr(),
                        count: output.len() / brick,
                    });
                },
            );
        }
    }

    /// All steps, some of them at a time.
    fn sweeps(&self, input: &[f64], output: &mut [f64], steps: usize, plan: &Plan) {
        let [planes, rows, len] = self.size;
        let cells = planes * rows * len;
        let part = output.len() / self.parts;
        // A grid of rows without padding, and the grid of the caller. The second number is the
        // distance between the parts.
        let flat = |at: *mut f64| {
            let grid = Grid::Flat {
                at,
                plane: rows * len,
                row: len,
            };
            (grid, cells)
        };
        let stored = |at: *mut f64| {
            let bricks = self.bricks;
            let row = bricks.tile[2] * self.kind.width;
            let grid = if bricks.count == [1; 3] {
                Grid::Flat {
                    at,
                    plane: bricks.tile[1] * row,
                    row,
                }
            } else {
                Grid::Bricks { at, bricks }
            };
            (grid, part)
        };
        let count = steps.div_ceil(plan.steps);
        let output = output.as_mut_ptr();
        let mut between = Vec::new();
        if count > 1 {
            between.reserve_exact(self.parts * cells);
        }
        let between: *mut f64 = between.as_mut_ptr();
        let mut from = stored(input.as_ptr().cast_mut());
        for k in 0..count {
            let to = match count - k {
                1 => stored(output),
                left if left % 2 == 0 => flat(between),
                _ => flat(output),
            };
            let sweep = Sweep {
                size: self.size,
                boundary: self.boundary,
                kind: self.kind,
                steps: steps / count + usize::from(k < steps % count),
                pace: plan.pace,
                stream: plan.stream,
                from: from.0,
                to: to.0,
            };
            self.tiles(&sweep, plan, [from.1, to.1]);
            from = to;
        }
        for k in 0..self.parts {
            // Safety: each part of the output has all bricks.
            unsafe { self.bricks.clear(output.add(k * part), self.kind.width) };
        }
    }

    /// One sweep over all parts. `apart` has the distances between them in both grids.
    fn tiles(&self, sweep: &Sweep, plan: &Plan, apart: [usize; 2]) {
        let unit = [1, 1, self.kind.width];
        let count = [0, 1, 2].map(|axis| self.bricks.size[axis].div_ceil(plan.tile[axis]));
        let each: usize = count.iter().product();
        for_rows(
            &mut vec![(); self.parts * each],
            1,
            self.time(),
            Scratch::default,
            |scratch, k, _| {
                let (part, k) = (k / each, k % each);
                let at = [
                    k / count[2] / count[1],
                    k / count[2] % count[1],
                    k % count[2],
                ];
                let tile = [0, 1, 2].map(|axis| {
                    let step = plan.tile[axis] * unit[axis];
                    let from = at[axis] * step;
                    [from as isize, (from + step).min(self.size[axis]) as isize]
                });
                // Safety: both grids have all cells, and each tile is another part of the
                // output.
                unsafe { sweep.part(part, apart).tile(scratch, tile) };
            },
        );
    }
}

#[cfg(test)]
mod tests {
    use super::super::GridOrder;
    use super::*;

    #[test]
    fn small_work_stays_on_the_calling_thread() {
        let mut opts = StencilOptions::new(StencilBody::StridedSimd);
        opts.threads = StencilThreads::Parallel;
        let side55 = GridLayout::new(
            2,
            [55, 55, 1],
            GridOrder::Morton,
            [5, 5, 1],
            VectorLayout::Scalar,
        )
        .unwrap();
        let n55 = side55.scalars().unwrap();
        assert!(side55.cells() <= 8192);
        assert!(!opts.parallel(n55));
        let wide = GridLayout::new(
            2,
            [256, 256, 1],
            GridOrder::Hilbert,
            [8, 8, 1],
            VectorLayout::Scalar,
        )
        .unwrap();
        let n = wide.scalars().unwrap();
        assert!(wide.cells() > 8192);
        assert!(n.saturating_mul(16) > super::super::l1d_bytes());
        assert!(opts.parallel(n));
        opts.threads = StencilThreads::Serial;
        assert!(!opts.parallel(n));
    }

    #[test]
    fn parallel_floor_skips_a_side_55_grid() {
        let mut opts = StencilOptions {
            threads: StencilThreads::Parallel,
            ..StencilOptions::default()
        };
        assert!(!opts.parallel(55 * 55));
        assert!(!opts.parallel(220 * 220));
        assert!(opts.parallel(8192 * 8192));
        opts.parallel_threshold = 0;
        assert!(opts.parallel(55 * 55));
    }

    #[test]
    fn tile_matches_successive_steps_on_a_periodic_plane() {
        let g = GridLayout::new(
            2,
            [32, 24, 1],
            GridOrder::RowMajor,
            [0, 0, 0],
            VectorLayout::Scalar,
        )
        .unwrap();
        let n = g.scalars().unwrap();
        let input: Vec<f64> = (0..n).map(|i| ((i * 17) % 11) as f64).collect();
        let mut opts = StencilOptions::new(StencilBody::StridedSimd);
        opts.steps = 4;
        let mut tiled = vec![0.0; n];
        assert!(g.stencil_with(&input, &mut tiled, Boundary::Periodic, opts));
        let one = StencilOptions::new(StencilBody::StridedSimd);
        let mut a = input.clone();
        let mut b = vec![0.0; n];
        for _ in 0..4 {
            assert!(g.stencil_with(&a, &mut b, Boundary::Periodic, one));
            core::mem::swap(&mut a, &mut b);
        }
        for (i, (got, want)) in tiled.iter().zip(&a).enumerate() {
            assert_eq!(got.to_bits(), want.to_bits(), "cell {i}");
        }
    }

    /// A grid of plain rows, with cells of one scalar.
    struct Plain {
        extent: [usize; 3],
        dim: usize,
        boundary: Boundary,
        body: StencilBody,
    }

    impl Plain {
        fn place(&self, [a, b, c]: [usize; 3]) -> usize {
            (a * self.extent[1] + b) * self.extent[2] + c
        }

        /// One step by the definition.
        fn step(&self, grid: &[f64]) -> Vec<f64> {
            let mut out = Vec::new();
            for at in 0..grid.len() {
                let [_, b, c] = self.extent;
                let cell = [at / c / b, at / c % b, at % c];
                let mut faces = Vec::new();
                for axis in 0..self.dim {
                    let (i, n) = (cell[axis], self.extent[axis]);
                    for up in [false, true] {
                        let outside = if up { i + 1 == n } else { i == 0 };
                        let next = match (outside, self.boundary) {
                            (false, _) if up => i + 1,
                            (false, _) => i - 1,
                            (true, Boundary::Zero) => {
                                faces.push(0.0);
                                continue;
                            }
                            (true, Boundary::Clamp) => i,
                            (true, Boundary::Periodic) if up => 0,
                            (true, Boundary::Periodic) => n - 1,
                        };
                        let mut other = cell;
                        other[axis] = next;
                        faces.push(grid[self.place(other)]);
                    }
                }
                let n = faces.len() as f64;
                let in_order = || faces.iter().fold(0.0, |sum, x| sum + x);
                out.push(match self.body {
                    StencilBody::Pairwise => {
                        let pairs = faces.chunks(2).map(|pair| pair[0] + pair[1]);
                        pairs.reduce(|a, b| a + b).unwrap() - n * grid[at]
                    }
                    StencilBody::Fused => crate::eft::fma_f64(-n, grid[at], in_order()),
                    _ => in_order() - n * grid[at],
                });
            }
            out
        }
    }

    const ORDERS: [GridOrder; 5] = [
        GridOrder::RowMajor,
        GridOrder::Blocked,
        GridOrder::Morton,
        GridOrder::Hilbert,
        GridOrder::Peano,
    ];
    const BODIES: [StencilBody; 12] = [
        StencilBody::Decode,
        StencilBody::Strided,
        StencilBody::StridedSimd,
        StencilBody::Table,
        StencilBody::TableSimd,
        StencilBody::Runs,
        StencilBody::Pairwise,
        StencilBody::Fused,
        StencilBody::Shift,
        StencilBody::Brick,
        StencilBody::Contig,
        StencilBody::CurveBrick,
    ];

    /// Random grids in every order, with random tiles and plans, against the definition.
    #[test]
    fn every_order_and_plan_matches_the_definition() {
        let mut bits = crate::lanes::packed::testing::Bits(11);
        let mut below = |n: usize| (bits.next() % n as u64) as usize;
        #[cfg(feature = "par")]
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(3)
            .build()
            .unwrap();
        for case in 0..2000 {
            let dim = 2 + below(2);
            let mut extent = [1; 3];
            let mut tile = [0; 3];
            for axis in 0..dim {
                extent[axis] = 1 + below([24, 9][dim - 2]);
                tile[axis] = below([20, 6][dim - 2]);
            }
            // Long rows now and then.
            extent[dim - 1] += 40 * usize::from(below(8) == 0);
            let vector = [VectorLayout::Scalar, VectorLayout::AoS, VectorLayout::SoA][below(3)];
            let boundary = [Boundary::Zero, Boundary::Periodic, Boundary::Clamp][below(3)];
            let order = ORDERS[below(5)];
            let g = GridLayout::new(
                dim as u32,
                extent.map(|n| n as u64),
                order,
                tile.map(|n| n as u64),
                vector,
            )
            .unwrap();
            let body = BODIES[below(if g.curve_bricks() { 12 } else { 11 })];
            let opts = StencilOptions {
                body,
                memory: [
                    StencilMemory::Cached,
                    StencilMemory::Prefetch,
                    StencilMemory::Streaming,
                ][below(3)],
                threads: [StencilThreads::Serial, StencilThreads::Parallel][below(2)],
                chunk_cells: [0, 1 + below(50)][below(2)],
                parallel_threshold: 0,
                table: [StencilTable::Rebuild, StencilTable::Reuse][below(2)],
                steps: if below(20) == 0 { 64 } else { below(11) } as u32,
                ..StencilOptions::default()
            };
            let name = alloc::format!("case {case}: {g:?}, {boundary:?}, {opts:?}");

            // The grid has numbers in its padding, too.
            let n = g.scalars().unwrap();
            let comps = vector.components();
            let input: Vec<f64> = (0..n)
                .map(|_| match below(8) {
                    0 => -0.0,
                    1 => 0.0,
                    k => (k as f64 - 4.0) / (1.0 + below(1000) as f64),
                })
                .collect();
            // Component `comp` of all cells, with nothing for the padding.
            let plain = Plain {
                extent,
                dim,
                boundary,
                body,
            };
            let slots = |comp: usize| {
                let mut slots = vec![usize::MAX; extent.iter().product()];
                for d in 0..g.cells() {
                    let cell = g.cell(d).unwrap();
                    if g.in_grid(cell) {
                        slots[plain.place(cell.map(|i| i as usize))] = g.slot(d, comp);
                    }
                }
                slots
            };
            let mut want = vec![0.0; n];
            for comp in 0..comps {
                let slots = slots(comp);
                let mut grid: Vec<f64> = slots.iter().map(|&slot| input[slot]).collect();
                for _ in 0..opts.steps.max(1) {
                    grid = plain.step(&grid);
                }
                for (slot, x) in slots.into_iter().zip(grid) {
                    want[slot] = x;
                }
            }
            let check = |got: &[f64], what: &str| {
                for (i, (got, want)) in got.iter().zip(&want).enumerate() {
                    assert_eq!(got.to_bits(), want.to_bits(), "{what}, scalar {i}, {name}");
                }
            };

            let mut got = vec![1.5; n];
            #[cfg(feature = "par")]
            let ran = pool.install(|| g.stencil_with(&input, &mut got, boundary, opts));
            #[cfg(not(feature = "par"))]
            let ran = g.stencil_with(&input, &mut got, boundary, opts);
            assert!(ran, "{name}");
            check(&got, "layout");
            let mut got = vec![1.5; n];
            let table = super::super::GridNeighbors::new(g, boundary).unwrap();
            assert!(table.stencil_with(&input, &mut got, opts), "{name}");
            check(&got, "table");

            // Any other tiles.
            if body == StencilBody::Decode {
                continue;
            }
            let bricks = Bricks::new(&g).unwrap();
            let stencil = Stencil::new(&g, &bricks, boundary, &opts);
            let [planes, rows, cells] = bricks.size;
            let plan = Plan {
                steps: 1 + below(9),
                tile: [
                    1 + below(planes),
                    1 + below(rows),
                    [cells, 8 * (1 + below(4))][below(2)],
                ],
                pace: sweep::Pace {
                    group: 1 + below(5),
                    few: 1 + below(4),
                    band: 1 + below(9),
                },
                stream: below(2) == 0,
            };
            let mut got = vec![1.5; n];
            stencil.sweeps(&input, &mut got, opts.steps.max(1) as usize, &plan);
            check(&got, &alloc::format!("{plan:?}"));
        }
    }
}
