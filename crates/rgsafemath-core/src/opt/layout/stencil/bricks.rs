// MIT License
// Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>

//! Where a storage order has the cells of a grid.
//!
//! Every order is a sequence of bricks, and the last axis varies fastest inside of a brick. A
//! row-major grid is one brick, and a curve through single cells has bricks of one cell.

use super::super::{Boundary, GridLayout, GridOrder, VectorLayout};
use super::sheet::{Kind, Rows, Sheet, stream_rows};
use crate::lanes::packed::{Eight, Job, fence};
use alloc::vec;
use alloc::vec::Vec;

/// Stands for a brick without cells of the grid.
const EMPTY: usize = usize::MAX;

/// The bricks of a grid.
///
/// A cell has three coordinates here: its plane, its row in the plane, and its place in the row.
/// The planes of a 2D grid have one row.
#[derive(Clone, Debug, Eq, PartialEq)]
pub(in super::super) struct Bricks {
    /// Cells of the grid on each axis.
    pub(super) size: [usize; 3],
    /// Cells of a brick on each axis.
    pub(super) tile: [usize; 3],
    /// Bricks on each axis that have cells of the grid.
    pub(super) count: [usize; 3],
    /// The place in memory of each of these bricks, which are in row-major order here. The list
    /// is empty if they have the same order in memory.
    places: Vec<usize>,
    /// The brick at each place in memory, or [`EMPTY`]. The list is empty with the other one.
    bricks: Vec<usize>,
}

impl Bricks {
    /// The bricks of a grid whose cells can be counted with a `usize`.
    pub(in super::super) fn new(g: &GridLayout) -> Option<Self> {
        let axes = |[a, b, c]: [u64; 3]| if g.dim == 2 { [a, 1, b] } else { [a, b, c] };
        let cells = usize::try_from(g.cells).ok()?;
        let size = axes(g.extent).map(|n| n as usize);
        let tile = match g.order {
            GridOrder::RowMajor => size,
            _ => axes(g.tile).map(|n| n as usize),
        };
        let count = [0, 1, 2].map(|axis| size[axis].div_ceil(tile[axis]));
        let (mut places, mut bricks) = (Vec::new(), Vec::new());
        if !matches!(g.order, GridOrder::RowMajor | GridOrder::Blocked) {
            let volume: usize = tile.iter().product();
            bricks = vec![EMPTY; cells / volume];
            places.reserve_exact(count.iter().product());
            for a in 0..count[0] as u64 {
                for b in 0..count[1] as u64 {
                    for c in 0..count[2] as u64 {
                        let brick = if g.dim == 2 { [a, c, 0] } else { [a, b, c] };
                        let place = g.brick_curve(brick)? as usize;
                        bricks[place] = places.len();
                        places.push(place);
                    }
                }
            }
        }
        Some(Self {
            size,
            tile,
            count,
            places,
            bricks,
        })
    }

    /// Cells of a brick.
    pub(super) fn volume(&self) -> usize {
        self.tile.iter().product()
    }

    /// Cells in memory.
    fn stored(&self) -> usize {
        self.in_memory() * self.volume()
    }

    /// Bricks in memory.
    pub(super) fn in_memory(&self) -> usize {
        if self.bricks.is_empty() {
            self.count.iter().product()
        } else {
            self.bricks.len()
        }
    }

    /// The coordinates of the brick at a place in memory if it has cells of the grid.
    fn at(&self, place: usize) -> Option<[usize; 3]> {
        let brick = if self.bricks.is_empty() {
            place
        } else {
            self.bricks[place]
        };
        let [_, rows, len] = self.count;
        (brick != EMPTY).then(|| [brick / len / rows, brick / len % rows, brick % len])
    }

    /// The first cell in memory of the brick with a number in row-major order.
    fn start(&self, brick: usize) -> usize {
        let place = if self.places.is_empty() {
            brick
        } else {
            self.places[brick]
        };
        place * self.volume()
    }

    /// The first cell in memory of the brick with these coordinates.
    fn first(&self, [a, b, c]: [usize; 3]) -> usize {
        self.start((a * self.count[1] + b) * self.count[2] + c)
    }

    /// Cells of the grid on each axis of a brick.
    fn used(&self, brick: [usize; 3]) -> [usize; 3] {
        [0, 1, 2].map(|k| self.tile[k].min(self.size[k] - brick[k] * self.tile[k]))
    }

    /// Copies the scalars `from..until` of a row from `grid` to `row`, or to `grid` with
    /// `BACK`. A cell has `width` scalars.
    ///
    /// # Safety
    /// The row belongs to the grid, `grid` has all bricks, and `row` has a place for each of
    /// these scalars.
    pub(super) unsafe fn copy_row<const BACK: bool>(
        &self,
        grid: *mut f64,
        width: usize,
        [plane, line]: [usize; 2],
        [from, until]: [usize; 2],
        row: *mut f64,
    ) {
        let [a, b, c] = self.tile;
        let len = c * width;
        let bricks = (plane / a * self.count[1] + line / b) * self.count[2];
        let inner = (plane % a * b + line % b) * len;
        let mut i = from;
        while i < until {
            let (brick, skip) = (i / len, i % len);
            let n = (len - skip).min(until - i);
            // Safety: as for this function.
            unsafe {
                let cells = grid.add(self.start(bricks + brick) * width + inner + skip);
                let row = row.add(i - from);
                if BACK {
                    copy(row, cells, n);
                } else {
                    copy(cells, row, n);
                }
            }
            i += n;
        }
    }

    /// Fills a grid in this order from its rows, and its padding with zeros.
    pub(in super::super) fn fill_from_rows(
        &self,
        vector: VectorLayout,
        rows: &[f64],
        grid: &mut [f64],
    ) {
        // Safety: the caller has compared the lengths with the layout. Nothing writes to `rows`.
        unsafe {
            self.copy_rows::<true>(vector, grid.as_mut_ptr(), rows.as_ptr().cast_mut());
            let [parts, width] = vector.parts();
            for part in 0..parts {
                self.clear(grid.as_mut_ptr().add(part * self.stored()), width);
            }
        }
    }

    /// Copies all rows out of a grid in this order.
    pub(in super::super) fn copy_to_rows(
        &self,
        vector: VectorLayout,
        grid: &[f64],
        rows: &mut [f64],
    ) {
        // Safety: the caller has compared the lengths with the layout. Nothing writes to `grid`.
        unsafe {
            self.copy_rows::<false>(vector, grid.as_ptr().cast_mut(), rows.as_mut_ptr());
        }
    }

    unsafe fn copy_rows<const BACK: bool>(
        &self,
        vector: VectorLayout,
        grid: *mut f64,
        mut rows: *mut f64,
    ) {
        let [parts, width] = vector.parts();
        let [planes, lines, len] = self.size;
        let len = len * width;
        for part in 0..parts {
            for plane in 0..planes {
                for line in 0..lines {
                    // Safety: the caller names a grid with all bricks, and all its rows.
                    unsafe {
                        let grid = grid.add(part * self.stored());
                        self.copy_row::<BACK>(grid, width, [plane, line], [0, len], rows);
                        rows = rows.add(len);
                    }
                }
            }
        }
    }

    /// Writes zeros to all cells in memory that are not part of the grid.
    ///
    /// # Safety
    /// `grid` has all bricks.
    pub(super) unsafe fn clear(&self, grid: *mut f64, width: usize) {
        for place in 0..self.in_memory() {
            // Safety: as for this function.
            unsafe {
                let brick = grid.add(place * self.volume() * width);
                self.clear_brick(self.at(place), brick, width);
            }
        }
    }

    /// Writes zeros to the cells of a brick in memory that are not part of the grid.
    unsafe fn clear_brick(&self, brick: Option<[usize; 3]>, at: *mut f64, width: usize) {
        let used = brick.map_or([0; 3], |brick| self.used(brick));
        if used == self.tile {
            return;
        }
        let [a, b, c] = self.tile;
        for plane in 0..a {
            for line in 0..b {
                let grid = plane < used[0] && line < used[1];
                let old = if grid { used[2] } else { 0 };
                // Safety: the brick has all these cells.
                unsafe {
                    at.add(((plane * b + line) * c + old) * width)
                        .write_bytes(0, (c - old) * width);
                }
            }
        }
    }
}

/// Copies `n` numbers. A curve through single cells has them one by one.
#[inline(always)]
unsafe fn copy(from: *const f64, to: *mut f64, n: usize) {
    // Safety: the caller names the numbers and their places.
    unsafe {
        if n == 1 {
            to.write(from.read());
        } else {
            to.copy_from_nonoverlapping(from, n);
        }
    }
}

/// One step on bricks that follow each other in memory.
#[derive(Clone, Copy)]
pub(super) struct BrickStep<'a> {
    pub(super) bricks: &'a Bricks,
    pub(super) boundary: Boundary,
    pub(super) kind: Kind,
    /// Memory for one brick that is on its way past the caches, or nothing.
    pub(super) between: Option<*mut f64>,
    /// All bricks of the input.
    pub(super) input: *const f64,
    /// The place of the first brick.
    pub(super) place: usize,
    /// The same brick of the output.
    pub(super) output: *mut f64,
    pub(super) count: usize,
}

impl Job for BrickStep<'_> {
    type Out = ();
    #[inline(always)]
    fn run<E: Eight>(self) {
        let step = self.bricks.volume() * self.kind.width;
        let mut k = 0;
        while k < self.count {
            let brick = self.bricks.at(self.place + k);
            // Safety: whoever makes this job sees to it that the input has all bricks and the
            // output these ones.
            unsafe {
                let output = self.output.add(k * step);
                let to = self.between.unwrap_or(output);
                if let Some(brick) = brick {
                    self.brick::<E>(brick, to);
                }
                self.bricks.clear_brick(brick, to, self.kind.width);
                if to != output {
                    stream_rows::<E>(to, 0, 1, step, output);
                }
            }
            k += 1;
        }
        if self.between.is_some() {
            fence();
        }
    }
}

impl BrickStep<'_> {
    /// The layers of cells next to a brick, before and after it on an axis, or nothing if they
    /// are zeros. Each one begins at its first cell.
    #[inline(always)]
    fn beside(&self, brick: [usize; 3], axis: usize) -> [Option<*const f64>; 2] {
        let bricks = self.bricks;
        let (at, n) = (brick[axis] * bricks.tile[axis], bricks.size[axis]);
        let distance = [bricks.tile[1] * bricks.tile[2], bricks.tile[2], 1][axis];
        [at.checked_sub(1), Some(at + bricks.tile[axis])].map(|cell| {
            let cell = match (cell.filter(|&cell| cell < n), self.boundary) {
                (Some(cell), _) => cell,
                (None, Boundary::Zero) => return None,
                (None, Boundary::Clamp) => cell.map_or(0, |_| n - 1),
                (None, Boundary::Periodic) => cell.map_or(n - 1, |_| 0),
            };
            let mut other = brick;
            other[axis] = cell / bricks.tile[axis];
            let first = bricks.first(other) + cell % bricks.tile[axis] * distance;
            Some(self.input.wrapping_add(first * self.kind.width))
        })
    }

    /// Writes the cells of a brick.
    #[inline(always)]
    unsafe fn brick<E: Eight>(&self, brick: [usize; 3], output: *mut f64) {
        let width = self.kind.width;
        let row = self.bricks.tile[2] * width;
        let plane = self.bricks.tile[1] * row;
        let used = self.bricks.used(brick);
        let input = self.input.wrapping_add(self.bricks.first(brick) * width);
        let [below, above] = self.beside(brick, 0);
        let [front, back] = self.beside(brick, 1);
        let sides = self.beside(brick, 2);
        let rows = |at: Option<*const f64>, plane: usize| match at {
            Some(at) => Rows {
                at: at.wrapping_add(plane),
                step: row,
            },
            None => Rows::ZERO,
        };
        let sheet = |z: usize| Sheet {
            cells: rows(Some(input), z),
            planes: [Rows::ZERO; 2],
            ends: [front, back].map(|at| rows(at, z).at),
            sides: sides.map(|at| rows(at, z)),
            out: output.wrapping_add(z),
            out_step: row,
            rows: used[1],
            len: used[2] * width,
        };
        if !self.kind.three {
            // The planes are single rows, and one sheet has all of them.
            let sheet = Sheet {
                ends: [below, above].map(|at| rows(at, 0).at),
                rows: used[0],
                ..sheet(0)
            };
            // Safety: the caller names the brick of the output, and all others are the input.
            unsafe { self.kind.run::<E>(sheet) };
            return;
        }
        let mut k = 0;
        while k < used[0] {
            let z = k * plane;
            let sheet = Sheet {
                planes: [
                    if k == 0 {
                        rows(below, 0)
                    } else {
                        rows(Some(input), z - plane)
                    },
                    if k + 1 == used[0] {
                        rows(above, 0)
                    } else {
                        rows(Some(input), z + plane)
                    },
                ],
                ..sheet(z)
            };
            // Safety: as before.
            unsafe { self.kind.run::<E>(sheet) };
            k += 1;
        }
    }
}
