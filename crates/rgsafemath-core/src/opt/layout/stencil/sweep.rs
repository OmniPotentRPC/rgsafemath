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
//!
//! A few steps form a group, whose planes fit into the first-level cache. A group goes on by a
//! whole band of planes before the next group does.

use super::super::Boundary;
use super::bricks::Bricks;
use super::sheet::{Kind, Rows, Sheet, stream_rows};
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

    /// Copies a part of a row to `row`.
    unsafe fn copy_row(self, width: usize, line: [usize; 2], part: [usize; 2], row: *mut f64) {
        // Safety: the caller names a part of a row in the grid, and as many places in `row`.
        unsafe {
            match self {
                Self::Bricks { at, bricks } => {
                    bricks.copy_row::<false>(at, width, line, part, row);
                }
                Self::Flat {
                    at,
                    plane,
                    row: step,
                } => {
                    let cells = at.add(line[0] * plane + line[1] * step + part[0]);
                    row.copy_from_nonoverlapping(cells, part[1] - part[0]);
                }
            }
        }
    }
}

/// How the steps of a sweep take turns.
#[derive(Clone, Copy, Debug)]
pub(super) struct Pace {
    /// Steps of a group.
    pub(super) group: usize,
    /// Planes that a step computes before the next step of its group goes on.
    pub(super) few: usize,
    /// Planes that a group computes before the next group goes on.
    pub(super) band: usize,
}

/// Steps that go through a grid together.
#[derive(Clone, Copy)]
pub(super) struct Sweep<'a> {
    /// Planes, rows of a plane, and scalars of a row. A 2D grid has one row in each plane.
    pub(super) size: [usize; 3],
    pub(super) boundary: Boundary,
    pub(super) kind: Kind,
    pub(super) steps: usize,
    pub(super) pace: Pace,
    /// Whether the last step writes past the caches where it writes whole rows.
    pub(super) stream: bool,
    pub(super) from: Grid<'a>,
    pub(super) to: Grid<'a>,
}

// Safety: the tiles of a sweep write to different cells of the output, and only read the input.
unsafe impl Sync for Sweep<'_> {}

/// Memory that one thread uses for all its tiles.
#[derive(Default)]
pub(super) struct Scratch {
    rings: Vec<f64>,
    levels: Vec<Level>,
}

/// The planes of one step that are in memory, where step zero is the input.
#[derive(Clone, Copy)]
struct Level {
    /// The place of the first cell of the grid if it was in the first slot.
    at: *mut f64,
    /// Distances between the slots and between rows.
    plane: usize,
    row: usize,
    /// Planes that have a place. Those of a grid have one each, and a ring has the last ones.
    slots: isize,
    ring: bool,
    /// A plane and its slot. The planes around it are in the slots around this one.
    known: Span,
    /// What the step computes on each axis, or reads for step zero.
    own: [Span; 3],
    /// What the next step can read.
    has: [Span; 3],
    /// The cells before and after a row that the step computes, in the level before. Nothing
    /// stands for zeros.
    sides: [Option<isize>; 2],
}

impl Level {
    #[inline(always)]
    fn slot(&self, z: isize) -> isize {
        let mut slot = self.known[1] + z - self.known[0];
        if slot < 0 {
            slot += self.slots;
        } else if slot >= self.slots {
            slot -= self.slots;
        }
        if 0 <= slot && slot < self.slots {
            slot
        } else {
            slot.rem_euclid(self.slots)
        }
    }

    #[inline(always)]
    fn cell(&self, z: isize, r: isize, i: isize) -> *mut f64 {
        self.at
            .wrapping_offset(self.slot(z) * self.plane as isize + r * self.row as isize + i)
    }

    /// Planes from `z` on that follow each other in memory.
    #[inline(always)]
    fn run(&self, z: isize) -> isize {
        self.slots - self.slot(z)
    }
}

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
    pub(super) unsafe fn tile(&self, scratch: &mut Scratch, tile: [Span; 3]) {
        let Scratch { rings, levels } = scratch;
        let whole = self.size.map(|n| [0, n as isize]);
        let own = |t: usize| [0, 1, 2].map(|axis| self.span(axis, tile[axis], t));
        let input = own(0);
        let inside = [1, 2]
            .into_iter()
            .all(|axis| input[axis][0] >= 0 && input[axis][1] <= whole[axis][1]);
        // The grid itself serves as a level where the steps need nothing else.
        let grid = |t: usize| match (self.from, self.to) {
            (Grid::Flat { at, plane, row }, _) if t == 0 && inside => Some((at, plane, row)),
            (_, Grid::Flat { at, plane, row }) if t == self.steps && !self.stream => {
                Some((at, plane, row))
            }
            _ => None,
        };
        let slots = |t: usize| {
            let last = t > 0 && t < self.steps && t % self.pace.group == 0;
            2 + if last { self.pace.band } else { self.pace.few }
        };
        // The first ring has the most rows and the longest ones.
        let [_, rows, cells] = own(usize::from(grid(0).is_some()));
        let row = ((cells[1] - cells[0]) as usize).next_multiple_of(8);
        let plane = row * (rows[1] - rows[0]) as usize;
        let count: usize = (0..=self.steps)
            .map(|t| if grid(t).is_none() { slots(t) } else { 0 })
            .sum();
        let need = count * plane + 7;
        if rings.capacity() < need {
            *rings = Vec::with_capacity(need);
        }
        let start = rings.as_mut_ptr();
        let mut ring = start.wrapping_add((start as usize / 8).wrapping_neg() % 8);
        levels.clear();
        for t in 0..=self.steps {
            let own = own(t);
            let sides = levels.last().map_or([None; 2], |before| {
                self.sides(tile[2] == whole[2], before.has[2], own[2])
            });
            levels.push(if let Some((at, plane, row)) = grid(t) {
                Level {
                    at,
                    plane,
                    row,
                    slots: whole[0][1],
                    ring: false,
                    known: [0; 2],
                    own,
                    has: whole,
                    sides,
                }
            } else {
                let at = ring.wrapping_offset(-(rows[0] * row as isize + cells[0]));
                ring = ring.wrapping_add(slots(t) * plane);
                Level {
                    at,
                    plane,
                    row,
                    slots: slots(t) as isize,
                    ring: true,
                    known: [own[0][0], 0],
                    own,
                    has: own,
                    sides,
                }
            });
        }
        dispatch(Tile {
            sweep: self,
            levels,
        });
    }

    /// What step `t` computes on an axis, or reads for `t = 0`. A row has whole cells, and as
    /// many before the tile that it begins with a multiple of eight. Some cells at its ends can
    /// have a wrong value that no cell of the tile depends on.
    fn span(&self, axis: usize, [lo, hi]: Span, t: usize) -> Span {
        let n = self.size[axis] as isize;
        if axis > 0 && [lo, hi] == [0, n] {
            return [0, n];
        }
        let mut more = self.steps - t;
        if axis == 2 {
            more = more.next_multiple_of(8) * self.kind.width;
        }
        let more = more as isize;
        match self.boundary {
            Boundary::Periodic => [lo - more, hi + more],
            Boundary::Zero | Boundary::Clamp => [(lo - more).max(0), (hi + more).min(n)],
        }
    }

    /// The first scalars of the cells before and after the scalars `p..q` of a row, if the level
    /// before `has` these ones. Nothing stands for zeros, also where a wrong value is as good as
    /// any other. The tile can have `whole` rows.
    fn sides(&self, whole: bool, has: Span, [p, q]: Span) -> [Option<isize>; 2] {
        let (n, width) = (self.size[2] as isize, self.kind.width as isize);
        let beyond = |own: isize, other: isize| match self.boundary {
            Boundary::Zero => None,
            Boundary::Clamp => Some(own),
            Boundary::Periodic => whole.then_some(other),
        };
        [
            if has[0] <= p - width {
                Some(p - width)
            } else {
                beyond(p, n - width)
            },
            if q + width <= has[1] {
                Some(q)
            } else {
                beyond(q - width, 0)
            },
        ]
    }
}

struct Tile<'a> {
    sweep: &'a Sweep<'a>,
    /// One level for each step, after the input.
    levels: &'a mut [Level],
}

impl Tile<'_> {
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

    /// Copies planes of the input to their ring.
    unsafe fn read(&self, planes: Span) {
        let sweep = self.sweep;
        let to = &self.levels[0];
        let [_, rows, len] = sweep.size.map(|n| n as isize);
        let [_, [a, b], [p, q]] = to.own;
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
                        sweep.from.copy_row(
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
    #[inline(always)]
    unsafe fn write<E: Eight>(&self, planes: Span) {
        let sweep = self.sweep;
        let from = &self.levels[sweep.steps];
        let [_, [a, b], [p, q]] = from.own;
        let mut z = planes[0];
        while z < planes[1] {
            // Rows that follow each other in both places go together.
            let (step, count, planes) = if sweep.kind.three {
                (from.row, b - a, 1)
            } else {
                let count = from.run(z).min(planes[1] - z);
                (from.plane, count, count)
            };
            let len = (q - p) as usize;
            for k in 0..count {
                let (z, r) = if sweep.kind.three {
                    (z, a + k)
                } else {
                    (z + k, a)
                };
                let row = from.cell(z, r, p);
                // Safety: these are parts of the tile, and the ring has them.
                unsafe {
                    match sweep.to {
                        Grid::Flat {
                            at,
                            plane,
                            row: next,
                        } => {
                            let to = at.wrapping_offset(z * plane as isize + r * next as isize + p);
                            if len == sweep.size[2] {
                                stream_rows::<E>(row, step, count as usize, len, to);
                                break;
                            }
                            stream_rows::<E>(row, 0, 1, len, to);
                        }
                        Grid::Bricks { at, bricks } => bricks.copy_row::<true>(
                            at,
                            sweep.kind.width,
                            [z as usize, r as usize],
                            [p as usize, q as usize],
                            row,
                        ),
                    }
                }
            }
            z += planes;
        }
    }

    /// Computes planes of step `t`.
    #[inline(always)]
    unsafe fn step<E: Eight>(&self, t: usize, planes: Span) {
        let kind = &self.sweep.kind;
        let (from, to) = (&self.levels[t - 1], &self.levels[t]);
        let [_, [a, b], [p, q]] = to.own;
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
        let mut z = planes[0];
        while z < planes[1] {
            // The planes of a 2D grid are rows, and one sheet has those that follow each other
            // in both levels.
            let (steps, count) = if kind.three {
                ([from.row, to.row], 1)
            } else {
                let count = (planes[1] - z).min(from.run(z)).min(to.run(z));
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
                sides: to.sides.map(|side| match side {
                    Some(i) => rows(z, a, i, steps[0]),
                    None => Rows::ZERO,
                }),
                out: to.cell(z, a, p),
                out_step: steps[1],
                rows: if kind.three { b - a } else { count } as usize,
                len: (q - p) as usize,
            };
            // Safety: the step before has computed all rows that the sheet reads.
            unsafe { kind.run::<E>(sheet) };
            z += count;
        }
    }

    /// Computes the planes of level `t` from the edge `old` on until the edge `new`. Step `t` is
    /// `t - 1` planes behind these edges, and the input is one plane ahead.
    #[inline(always)]
    unsafe fn advance<E: Eight>(&mut self, t: usize, old: isize, new: isize) {
        let ([lo, hi], late) = (self.levels[t].own[0], t as isize - 1);
        let planes = [lo.max(old - late), hi.min(new - late)];
        if planes[0] >= planes[1] {
            return;
        }
        // Safety: `Sweep::tile` has made the rings, and each of them has the planes that the
        // next step needs now.
        unsafe {
            let ring = self.levels[t].ring;
            if t > 0 {
                self.step::<E>(t, planes);
            } else if ring {
                self.read(planes);
            }
            if ring {
                if t == self.sweep.steps {
                    self.write::<E>(planes);
                }
                let level = &mut self.levels[t];
                level.known = [planes[1], level.slot(planes[1])];
            }
        }
    }
}

impl Job for Tile<'_> {
    type Out = ();
    #[inline(always)]
    fn run<E: Eight>(mut self) {
        let steps = self.sweep.steps;
        let Pace { group, few, band } = self.sweep.pace;
        let mut old = self.levels[1].own[0][0] - 2;
        let end = self.levels[steps].own[0][1] + steps as isize - 1;
        while old < end {
            let new = old + band as isize;
            // The input goes with the first group.
            let mut first = 0;
            while first <= steps {
                let last = steps.min(if first == 0 { group } else { first + group - 1 });
                let mut near = old;
                while near < new {
                    let next = new.min(near + few as isize);
                    let mut t = first;
                    while t <= last {
                        // Safety: the levels before have done one plane more.
                        unsafe { self.advance::<E>(t, near, next) };
                        t += 1;
                    }
                    near = next;
                }
                first = last + 1;
            }
            old = new;
        }
        if self.sweep.stream {
            fence();
        }
    }
}
