// MIT License
// Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>

//! Several steps on one tile of a grid.
//!
//! All steps go through the planes of the tile together. A step is one plane behind the step
//! before it, which has then computed every neighbour, and only the last planes of each step stay
//! in memory. The cache holds them, so the grid itself is read and written once for all steps.
//!
//! The first step computes more planes, rows and columns than the tile has, and each further step
//! fewer, until the last one computes the tile alone. No tile waits for another one.

use super::super::Boundary;
use super::bricks::Bricks;
use super::sheet::{Kind, Rows, Sheet};
use crate::lanes::packed::{Eight, Job, dispatch, fence};
use alloc::vec::Vec;

/// The first plane, row or scalar of a part, and the one after the last.
type Span = [isize; 2];

/// Where a sweep reads or writes a grid. All distances count scalars.
#[derive(Clone, Copy)]
pub(super) enum Grid<'a> {
    /// Planes and rows at equal distances.
    Flat {
        at: *mut f64,
        plane: usize,
        row: usize,
    },
    Bricks {
        at: *mut f64,
        bricks: &'a Bricks,
    },
}

impl Grid<'_> {
    /// The grid that begins `scalars` later.
    fn skip(self, scalars: usize) -> Self {
        match self {
            Self::Flat { at, plane, row } => Self::Flat {
                at: at.wrapping_add(scalars),
                plane,
                row,
            },
            Self::Bricks { at, bricks } => Self::Bricks {
                at: at.wrapping_add(scalars),
                bricks,
            },
        }
    }

    /// Copies a part of a row to `row`, or back to the grid with `BACK`.
    unsafe fn copy_row<const BACK: bool>(
        self,
        width: usize,
        line: [usize; 2],
        part: [usize; 2],
        row: *mut f64,
    ) {
        let (at, plane, step) = match self {
            Self::Bricks { at, bricks } => {
                // Safety: as for this function.
                return unsafe { bricks.copy_row::<BACK>(at, width, line, part, row) };
            }
            Self::Flat { at, plane, row } => (at, plane, row),
        };
        // Safety: the caller names a part of a row in the grid, and as many places in `row`.
        unsafe {
            let cells = at.add(line[0] * plane + line[1] * step + part[0]);
            let n = part[1] - part[0];
            if BACK {
                cells.copy_from_nonoverlapping(row, n);
            } else {
                row.copy_from_nonoverlapping(cells, n);
            }
        }
    }
}

/// Steps that go through a grid together.
#[derive(Clone, Copy)]
pub(super) struct Sweep<'a> {
    /// Planes, rows of a plane, and scalars of a row. A 2D grid has one row in each plane.
    pub(super) size: [usize; 3],
    pub(super) boundary: Boundary,
    pub(super) kind: Kind,
    pub(super) steps: usize,
    /// Planes that a step computes before the next step goes on.
    pub(super) band: usize,
    /// Whether the last step writes past the caches.
    pub(super) stream: bool,
    pub(super) from: Grid<'a>,
    pub(super) to: Grid<'a>,
}

// Safety: the tiles of a sweep write to different cells of the output, and only read the input.
unsafe impl Sync for Sweep<'_> {}

impl Sweep<'_> {
    /// The same sweep for part `k` of both grids, whose parts are `apart` scalars from each
    /// other.
    pub(super) fn part(&self, k: usize, apart: [usize; 2]) -> Self {
        Self {
            from: self.from.skip(k * apart[0]),
            to: self.to.skip(k * apart[1]),
            ..*self
        }
    }

    /// Computes one tile: planes, rows, and the scalars of whole cells. The first of these cells
    /// has a multiple of eight as its number.
    ///
    /// # Safety
    /// Both grids have the size of this sweep. Nothing else writes to the input or uses the
    /// tile of the output. A row of the tile, and what the steps need at its sides, has at most
    /// [`LONGEST`](super::sheet::LONGEST) scalars with the zero boundary.
    pub(super) unsafe fn tile(&self, scratch: &mut Vec<f64>, tile: [Span; 3]) {
        let mut work = Tile {
            sweep: *self,
            tile,
            rings: core::ptr::null_mut(),
            direct: [false; 2],
            wide: [0; 3],
            corner: [0; 2],
        };
        let inside = |axis| {
            let [lo, hi] = work.span(axis, 0);
            lo >= 0 && hi <= self.size[axis] as isize
        };
        work.direct = [
            matches!(self.from, Grid::Flat { .. }) && inside(1) && inside(2),
            matches!(self.to, Grid::Flat { .. }),
        ];
        let first = usize::from(work.direct[0]);
        let rings = self.steps + 1 - first - usize::from(work.direct[1]);
        if rings > 0 {
            let ([a, b], [p, q]) = (work.span(1, first), work.span(2, first));
            let row = ((q - p) as usize).next_multiple_of(8);
            let plane = row * (b - a) as usize;
            work.wide = [plane * (self.band + 2), plane, row];
            work.corner = [a, p];
            let need = rings * work.wide[0] + 7;
            if scratch.capacity() < need {
                *scratch = Vec::with_capacity(need);
            }
            let start = scratch.as_mut_ptr();
            work.rings = start.wrapping_add((start as usize / 8).wrapping_neg() % 8);
        }
        dispatch(work);
    }
}

/// The planes of one step that are in memory.
#[derive(Clone, Copy)]
struct Level {
    /// The place of the first cell of the grid if it was there.
    at: *mut f64,
    /// Distances between planes and between rows.
    plane: usize,
    row: usize,
    /// Plane `z` is in slot `z mod slots`.
    slots: isize,
    /// What a sheet can read, on each axis.
    has: [Span; 3],
}

impl Level {
    #[inline(always)]
    fn slot(&self, z: isize) -> isize {
        if 0 <= z && z < self.slots {
            z
        } else {
            z.rem_euclid(self.slots)
        }
    }

    #[inline(always)]
    fn cell(&self, z: isize, r: isize, i: isize) -> *mut f64 {
        self.at
            .wrapping_offset(self.slot(z) * self.plane as isize + r * self.row as isize + i)
    }
}

#[derive(Clone, Copy)]
struct Tile<'a> {
    sweep: Sweep<'a>,
    tile: [Span; 3],
    /// Memory for the planes between the input and the output.
    rings: *mut f64,
    /// Whether the first step reads the input itself, and the last one writes the output.
    direct: [bool; 2],
    /// Distances between the rings, between planes, and between rows.
    wide: [usize; 3],
    /// The first row and the first scalar in a ring.
    corner: [isize; 2],
}

impl Tile<'_> {
    /// What step `t` computes on an axis, or reads for `t = 0`. A row has whole cells, and as
    /// many before the tile that it begins with a multiple of eight. Some cells at its ends can
    /// have a wrong value that no cell of the tile depends on.
    #[inline(always)]
    fn span(&self, axis: usize, t: usize) -> Span {
        let n = self.sweep.size[axis] as isize;
        let [lo, hi] = self.tile[axis];
        if axis > 0 && [lo, hi] == [0, n] {
            return [0, n];
        }
        let mut more = self.sweep.steps - t;
        if axis == 2 {
            more = more.next_multiple_of(8) * self.sweep.kind.width;
        }
        let more = more as isize;
        match self.sweep.boundary {
            Boundary::Periodic => [lo - more, hi + more],
            Boundary::Zero | Boundary::Clamp => [(lo - more).max(0), (hi + more).min(n)],
        }
    }

    #[inline(always)]
    fn level(&self, t: usize) -> Level {
        let sweep = &self.sweep;
        let direct = if t == 0 {
            self.direct[0].then_some(sweep.from)
        } else if t == sweep.steps {
            self.direct[1].then_some(sweep.to)
        } else {
            None
        };
        if let Some(Grid::Flat { at, plane, row }) = direct {
            return Level {
                at,
                plane,
                row,
                slots: sweep.size[0] as isize,
                has: sweep.size.map(|n| [0, n as isize]),
            };
        }
        let ring = t - usize::from(self.direct[0]);
        let [step, plane, row] = self.wide;
        let [a, p] = self.corner;
        Level {
            at: self
                .rings
                .wrapping_add(ring * step)
                .wrapping_offset(-(a * row as isize + p)),
            plane,
            row,
            slots: sweep.band as isize + 2,
            has: [self.span(0, t), self.span(1, t), self.span(2, t)],
        }
    }

    /// The plane or row that has the values for `i`, which can be outside of the grid. Nothing
    /// stands for zeros.
    #[inline(always)]
    fn source(&self, axis: usize, has: Span, i: isize) -> Option<isize> {
        let n = self.sweep.size[axis] as isize;
        if has[0] <= i && i < has[1] {
            return Some(i);
        }
        match self.sweep.boundary {
            Boundary::Zero => None,
            Boundary::Clamp => Some(i.clamp(0, n - 1)),
            Boundary::Periodic => Some(i.rem_euclid(n)),
        }
    }

    /// The first scalars of the cells before and after the scalars `p..q` of a row. Nothing
    /// stands for zeros, also where a wrong value is as good as any other.
    #[inline(always)]
    fn sides(&self, has: Span, [p, q]: Span) -> [Option<isize>; 2] {
        let (n, width) = (self.sweep.size[2] as isize, self.sweep.kind.width as isize);
        let [lo, hi] = has;
        let whole = self.tile[2] == [0, n];
        let beyond = |own: isize, other: isize| match self.sweep.boundary {
            Boundary::Zero => None,
            Boundary::Clamp => Some(own),
            Boundary::Periodic => whole.then_some(other),
        };
        [
            if lo <= p - width {
                Some(p - width)
            } else {
                beyond(p, n - width)
            },
            if q + width <= hi {
                Some(q)
            } else {
                beyond(q - width, 0)
            },
        ]
    }

    /// Copies planes of the input to their ring.
    unsafe fn read(&self, planes: Span) {
        let sweep = &self.sweep;
        let [_, rows, len] = sweep.size.map(|n| n as isize);
        let ([a, b], [p, q]) = (self.span(1, 0), self.span(2, 0));
        let to = self.level(0);
        for z in planes[0]..planes[1] {
            for r in a..b {
                let line = [
                    z.rem_euclid(sweep.size[0] as isize) as usize,
                    r.rem_euclid(rows) as usize,
                ];
                let mut i = p;
                while i < q {
                    let at = i.rem_euclid(len);
                    let end = len.min(at + q - i);
                    // Safety: the row and its part belong to the grid, and the ring has a place
                    // for every scalar of the span.
                    unsafe {
                        sweep.from.copy_row::<false>(
                            sweep.kind.width,
                            line,
                            [at as usize, end as usize],
                            to.cell(z, r, i),
                        );
                    }
                    i += end - at;
                }
            }
        }
    }

    /// Copies planes of the last step from their ring to the output.
    unsafe fn write(&self, planes: Span) {
        let sweep = &self.sweep;
        let [_, [a, b], [p, q]] = self.tile;
        let from = self.level(sweep.steps);
        for z in planes[0]..planes[1] {
            for r in a..b {
                // Safety: this is a part of the tile, and the ring has it.
                unsafe {
                    sweep.to.copy_row::<true>(
                        sweep.kind.width,
                        [z as usize, r as usize],
                        [p as usize, q as usize],
                        from.cell(z, r, p),
                    );
                }
            }
        }
    }

    /// Computes planes of step `t`.
    #[inline(always)]
    unsafe fn step<E: Eight>(&self, t: usize, planes: Span) {
        let kind = &self.sweep.kind;
        let (from, to) = (self.level(t - 1), self.level(t));
        let ([a, b], [p, q]) = (self.span(1, t), self.span(2, t));
        let sides = self.sides(from.has[2], [p, q]);
        let rows = |z: isize, r: isize, i: isize, step: usize| Rows {
            at: from.cell(z, r, i),
            step,
        };
        let plane = |z: isize| match self.source(0, from.has[0], z) {
            Some(z) => rows(z, a, p, from.row),
            None => Rows::ZERO,
        };
        let row = |z: isize, r: isize| match self.source(1, from.has[1], r) {
            Some(r) => rows(z, r, p, 0).at,
            None => Rows::ZERO.at,
        };
        let stream = self.sweep.stream && self.direct[1] && t == self.sweep.steps;
        let mut z = planes[0];
        while z < planes[1] {
            // The planes of a 2D grid are rows, and one sheet has those that follow each other
            // in both rings.
            let (steps, count) = if kind.three {
                ([from.row, to.row], 1)
            } else {
                let count = (planes[1] - z)
                    .min(from.slots - from.slot(z))
                    .min(to.slots - to.slot(z));
                ([from.plane, to.plane], count)
            };
            let sheet = Sheet {
                cells: rows(z, a, p, steps[0]),
                planes: [plane(z - 1), plane(z + 1)],
                ends: if kind.three {
                    [row(z, a - 1), row(z, b)]
                } else {
                    [plane(z - 1).at, plane(z + count).at]
                },
                sides: sides.map(|side| match side {
                    Some(i) => rows(z, a, i, steps[0]),
                    None => Rows::ZERO,
                }),
                out: to.cell(z, a, p),
                out_step: steps[1],
                rows: if kind.three { b - a } else { count } as usize,
                len: (q - p) as usize,
            };
            // Safety: the step before has computed all rows that the sheet reads.
            unsafe { kind.run::<E>(sheet, stream) };
            z += count;
        }
    }
}

impl Job for Tile<'_> {
    type Out = ();
    #[inline(always)]
    fn run<E: Eight>(self) {
        let steps = self.sweep.steps;
        let band = self.sweep.band as isize;
        // The first step has done its planes below `edge`, and step `t` is `t - 1` behind.
        let mut edge = self.span(0, 1)[0];
        let mut old = edge - 2;
        let mut done = false;
        while !done {
            edge += band;
            let mut t = 0;
            while t <= steps {
                let [lo, hi] = self.span(0, t);
                let late = t as isize - 1;
                let planes = [lo.max(old - late), hi.min(edge - late)];
                if planes[0] < planes[1] {
                    // Safety: `Sweep::tile` has made the rings, and each of them has the planes
                    // that the next step needs now.
                    unsafe {
                        if t > 0 {
                            self.step::<E>(t, planes);
                        } else if !self.direct[0] {
                            self.read(planes);
                        }
                        if t == steps && !self.direct[1] {
                            self.write(planes);
                        }
                    }
                }
                done = t == steps && edge - late >= hi;
                t += 1;
            }
            old = edge;
        }
        if self.sweep.stream {
            fence();
        }
    }
}
