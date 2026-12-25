// MIT License
// Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>

//! The stencil on consecutive rows of one plane.
//!
//! Rows are read and written in vectors of eight numbers. The last vector of a row overlaps the
//! one before it when the length is no multiple of eight, so no number is computed alone. A cell outside of the grid is a zero: a sum that starts at `+0.0` is never `-0.0`, and
//! adding `+0.0` then changes nothing.

use super::StencilBody;
use crate::lanes::packed::Eight;
use core::sync::atomic::AtomicU8;

/// Numbers in the row of [`Rows::ZERO`]. No sheet with the zero boundary is longer.
pub(super) const LONGEST: usize = 4096;

/// Rows from this length on begin with one more vector, and all others in them are aligned.
const LONG: usize = 64;

/// Atomic numbers can change, so this row is not part of the program file.
#[repr(align(64))]
struct Zeros([AtomicU8; 8 * LONGEST]);
static ZEROS: Zeros = Zeros([const { AtomicU8::new(0) }; 8 * LONGEST]);

/// How the neighbours of a cell add up.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum Form {
    /// One neighbour after the other, starting at `+0.0`.
    Ordered,
    /// First the two neighbours of each axis.
    Pairwise,
    /// As [`Form::Ordered`], but the cell comes in with a fused multiply-add.
    Fused,
}

impl Form {
    pub(super) fn of(body: StencilBody) -> Self {
        match body {
            StencilBody::Pairwise => Self::Pairwise,
            StencilBody::Fused => Self::Fused,
            _ => Self::Ordered,
        }
    }
}

/// A [`Form`] that the compiler knows.
trait Sum {
    /// The value of a cell from its `N` neighbours, axis by axis, with the lower one first.
    fn value<E: Eight, const N: usize>(faces: [E; N], cell: E) -> E;
}

struct Ordered;
struct Pairwise;
struct Fused;

#[inline(always)]
fn in_order<E: Eight, const N: usize>(faces: [E; N]) -> E {
    let mut sum = E::splat(0.0);
    let mut k = 0;
    while k < N {
        sum = sum + faces[k];
        k += 1;
    }
    sum
}

impl Sum for Ordered {
    #[inline(always)]
    fn value<E: Eight, const N: usize>(faces: [E; N], cell: E) -> E {
        in_order(faces) - E::splat(N as f64) * cell
    }
}

impl Sum for Pairwise {
    #[inline(always)]
    fn value<E: Eight, const N: usize>(faces: [E; N], cell: E) -> E {
        let mut sum = faces[0] + faces[1];
        let mut k = 2;
        while k < N {
            sum = sum + (faces[k] + faces[k + 1]);
            k += 2;
        }
        sum - E::splat(N as f64) * cell
    }
}

impl Sum for Fused {
    #[inline(always)]
    fn value<E: Eight, const N: usize>(faces: [E; N], cell: E) -> E {
        E::splat(-(N as f64)).fma(cell, in_order(faces))
    }
}

/// Rows at equal distances. With the distance zero, all of them are the same row.
#[derive(Clone, Copy)]
pub(super) struct Rows {
    pub(super) at: *const f64,
    pub(super) step: usize,
}

impl Rows {
    /// Rows of zeros.
    pub(super) const ZERO: Self = Self {
        at: (&raw const ZEROS.0).cast(),
        step: 0,
    };

    #[inline(always)]
    pub(super) fn row(self, r: usize) -> *const f64 {
        self.at.wrapping_add(r * self.step)
    }
}

/// Consecutive rows of a plane, and what surrounds them. All lengths count scalars.
#[derive(Clone, Copy)]
pub(super) struct Sheet {
    pub(super) cells: Rows,
    /// The same rows in the plane before and in the plane after. A 2D grid does not use them.
    pub(super) planes: [Rows; 2],
    /// The row before the first one and the row after the last one.
    pub(super) ends: [*const f64; 2],
    /// The cell before each row and the cell after it.
    pub(super) sides: [Rows; 2],
    pub(super) out: *mut f64,
    pub(super) out_step: usize,
    pub(super) rows: usize,
    /// Length of a row.
    pub(super) len: usize,
}

/// What is the same for all sheets of a grid.
#[derive(Clone, Copy, Debug)]
pub(super) struct Kind {
    pub(super) form: Form,
    pub(super) three: bool,
    /// Length of a cell, which is at most 3 and at most that of a row.
    pub(super) width: usize,
    /// Numbers to read ahead of a row in the row that comes in, or zero.
    pub(super) ahead: usize,
}

impl Kind {
    /// Writes the values of all rows.
    ///
    /// # Safety
    /// All rows and cells can be read, and the rows of the output can be written and overlap
    /// none of those that are read.
    #[inline(always)]
    pub(super) unsafe fn run<E: Eight>(&self, sheet: Sheet) {
        // Safety: as for this function.
        unsafe {
            match (self.form, self.three) {
                (Form::Ordered, false) => self.rows::<E, Ordered, false>(sheet),
                (Form::Ordered, true) => self.rows::<E, Ordered, true>(sheet),
                (Form::Pairwise, false) => self.rows::<E, Pairwise, false>(sheet),
                (Form::Pairwise, true) => self.rows::<E, Pairwise, true>(sheet),
                (Form::Fused, false) => self.rows::<E, Fused, false>(sheet),
                (Form::Fused, true) => self.rows::<E, Fused, true>(sheet),
            }
        }
    }

    #[inline(always)]
    unsafe fn rows<E: Eight, S: Sum, const THREE: bool>(&self, sheet: Sheet) {
        let mut r = 0;
        while r < sheet.rows {
            let row = Row {
                cells: sheet.cells.row(r),
                faces: [
                    sheet.planes[0].row(r),
                    sheet.planes[1].row(r),
                    if r == 0 {
                        sheet.ends[0]
                    } else {
                        sheet.cells.row(r - 1)
                    },
                    if r + 1 == sheet.rows {
                        sheet.ends[1]
                    } else {
                        sheet.cells.row(r + 1)
                    },
                ],
                sides: [sheet.sides[0].row(r), sheet.sides[1].row(r)],
                len: sheet.len,
                width: self.width,
            };
            if self.ahead > 0 {
                read_ahead(row.faces[if THREE { 1 } else { 3 }], self.ahead, row.len);
            }
            // Safety: as for this function.
            unsafe { row.run::<E, S, THREE>(sheet.out.wrapping_add(r * sheet.out_step)) };
            r += 1;
        }
    }
}

/// Asks for the cache lines that begin `ahead` numbers after each part of a row.
fn read_ahead(row: *const f64, ahead: usize, len: usize) {
    #[cfg(target_arch = "x86_64")]
    for i in (0..len).step_by(8) {
        use core::arch::x86_64::{_MM_HINT_T0, _mm_prefetch};
        // Safety: a prefetch reads nothing, so the address can be any.
        unsafe { _mm_prefetch::<_MM_HINT_T0>(row.wrapping_add(ahead + i).cast()) };
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = (row, ahead, len);
}

/// One row, the rows of its neighbours on the other axes, and the cells at its two sides.
#[derive(Clone, Copy)]
struct Row {
    cells: *const f64,
    faces: [*const f64; 4],
    sides: [*const f64; 2],
    len: usize,
    width: usize,
}

/// The eight numbers from place `i` on.
#[inline(always)]
unsafe fn load<E: Eight>(from: *const f64, i: usize) -> E {
    // Safety: the caller names eight numbers of a row.
    E::load(unsafe { &*from.add(i).cast() })
}

/// The first `n` numbers of a row, then zeros.
#[inline(always)]
unsafe fn load_part<E: Eight>(from: *const f64, n: usize) -> E {
    // Safety: the caller names these numbers.
    unsafe { E::join(from, n, from, 0) }
}

/// Writes eight numbers from place `i` on.
#[inline(always)]
unsafe fn store<E: Eight>(value: E, to: *mut f64, i: usize) {
    // Safety: the caller names eight places of a row.
    value.store(unsafe { &mut *to.add(i).cast() });
}

/// Copies rows of `len` numbers to places that follow each other without a gap, and past the
/// caches where 64 bytes of them begin at a multiple of 64. Such writes need a
/// [`fence`](crate::lanes::packed::fence) at the end.
///
/// # Safety
/// All rows can be read, and all places can be written. They have nothing in common.
#[inline(always)]
pub(super) unsafe fn stream_rows<E: Eight>(
    from: *const f64,
    step: usize,
    rows: usize,
    len: usize,
    to: *mut f64,
) {
    // Safety: every number belongs to one of the rows, and every place comes once.
    unsafe {
        if len < 8 {
            for r in 0..rows {
                load_part::<E>(from.add(r * step), len).store_lanes(to.add(r * len), 0, len);
            }
            return;
        }
        let mut i = (to as usize / 8).wrapping_neg() % 8;
        if i > 0 {
            load_part::<E>(from, i).store_lanes(to, 0, i);
        }
        let mut to = to.add(i);
        for r in 0..rows {
            let row = from.add(r * step);
            while i + 8 <= len {
                load::<E>(row, i).stream(to);
                to = to.add(8);
                i += 8;
            }
            let left = len - i;
            let rest = row.add(i);
            i = 0;
            if left > 0 && r + 1 < rows {
                i = 8 - left;
                E::join(rest, left, row.add(step), i).stream(to);
                to = to.add(8);
            } else if left > 0 {
                load_part::<E>(rest, left).store_lanes(to, 0, left);
            }
        }
    }
}

impl Row {
    /// Values from place `i` on. `sides` holds the neighbours in the row itself.
    #[inline(always)]
    unsafe fn value<E: Eight, S: Sum, const THREE: bool>(self, i: usize, sides: [E; 2]) -> E {
        let [before, after] = sides;
        // Safety: the caller names eight cells of the row.
        unsafe {
            let cell = load(self.cells, i);
            let (c, d) = (load(self.faces[2], i), load(self.faces[3], i));
            if THREE {
                let (a, b) = (load(self.faces[0], i), load(self.faces[1], i));
                S::value([a, b, c, d, before, after], cell)
            } else {
                S::value([c, d, before, after], cell)
            }
        }
    }

    /// Values from place `i` on, where cells at both sides of the row can be neighbours.
    #[inline(always)]
    unsafe fn at_the_sides<E: Eight, S: Sum, const THREE: bool>(self, i: usize) -> E {
        let [before, after] = self.sides;
        let next = i + self.width;
        // Safety: the caller sees to it that `i + 8 <= len`. At most `width` numbers are missing.
        unsafe {
            let before = if i < self.width {
                let n = self.width - i;
                E::join(before.add(i), n, self.cells, 8 - n)
            } else {
                load(self.cells, i - self.width)
            };
            let n = (self.len - next).min(8);
            let after = E::join(self.cells.add(next), n, after, 8 - n);
            self.value::<E, S, THREE>(i, [before, after])
        }
    }

    /// Values of a row with less than eight numbers.
    #[inline(always)]
    unsafe fn short<E: Eight, S: Sum, const THREE: bool>(self) -> E {
        let (n, k) = (self.len, self.width);
        let [before, after] = self.sides;
        // Safety: every row has `n` numbers and every cell `k` of them.
        unsafe {
            let sides = [
                E::join(before, k, self.cells, n - k),
                E::join(self.cells.wrapping_add(k), n - k, after, k),
            ];
            let cell = load_part(self.cells, n);
            let (c, d) = (load_part(self.faces[2], n), load_part(self.faces[3], n));
            if THREE {
                let (a, b) = (load_part(self.faces[0], n), load_part(self.faces[1], n));
                S::value([a, b, c, d, sides[0], sides[1]], cell)
            } else {
                S::value([c, d, sides[0], sides[1]], cell)
            }
        }
    }

    /// Writes the values of the row.
    ///
    /// Each vector is written after the next one has read its cells. A CPU compares the last
    /// twelve bits of the addresses only, and a load right after a store with the same ones
    /// would wait for it.
    #[inline(always)]
    unsafe fn run<E: Eight, S: Sum, const THREE: bool>(self, out: *mut f64) {
        let (n, k) = (self.len, self.width);
        // Safety: every place is below `n`.
        unsafe {
            if n < 8 {
                self.short::<E, S, THREE>().store_lanes(out, 0, n);
                return;
            }
            let last = n - 8;
            if last < k {
                store(self.at_the_sides::<E, S, THREE>(0), out, 0);
                if last > 0 {
                    store(self.at_the_sides::<E, S, THREE>(last), out, last);
                }
                return;
            }
            let [before, after] = self.sides;
            let before = E::join(before, k, self.cells, 8 - k);
            let sides = [before, load(self.cells, k)];
            let (mut value, mut at) = (self.value::<E, S, THREE>(0, sides), 0);
            // The vectors of a long row begin at multiples of 64 bytes.
            let lead = (self.cells as usize / 8).wrapping_neg() % 8;
            let mut i = if n >= LONG && lead >= k { lead } else { 8 };
            while i + k <= last {
                let sides = [load(self.cells, i - k), load(self.cells, i + k)];
                let next = self.value::<E, S, THREE>(i, sides);
                store(value, out, at);
                (value, at) = (next, i);
                i += 8;
            }
            if i < last {
                let next = self.at_the_sides::<E, S, THREE>(i);
                store(value, out, at);
                (value, at) = (next, i);
            }
            let after = E::join(self.cells.add(last + k), 8 - k, after, k);
            let next = self.value::<E, S, THREE>(last, [load(self.cells, last - k), after]);
            store(value, out, at);
            store(next, out, last);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::eft::fma_f64;
    use crate::lanes::packed::Job;
    use crate::lanes::packed::testing::{Bits, on_every_isa};
    use alloc::vec::Vec;

    /// The value of a cell by the definition.
    fn value(form: Form, faces: &[f64], cell: f64) -> f64 {
        let n = faces.len() as f64;
        let in_order = || faces.iter().fold(0.0, |sum, x| sum + x);
        match form {
            Form::Ordered => in_order() - n * cell,
            Form::Pairwise => {
                let pairs = faces.chunks(2).map(|pair| pair[0] + pair[1]);
                pairs.reduce(|a, b| a + b).unwrap() - n * cell
            }
            Form::Fused => fma_f64(-n, cell, in_order()),
        }
    }

    /// One sheet, whose output is the middle of a buffer.
    #[derive(Clone, Copy)]
    struct Values {
        kind: Kind,
        sheet: Sheet,
    }

    const OLD: f64 = 7.5;
    const ROOM: usize = 400;
    #[repr(align(64))]
    struct Room([f64; ROOM]);

    impl Job for Values {
        type Out = Vec<f64>;
        #[inline(always)]
        fn run<E: Eight>(self) -> Vec<f64> {
            let mut room = Room([OLD; ROOM]);
            let out = room.0.as_mut_ptr().wrapping_add(self.sheet.out as usize);
            // Safety: the test chooses rows inside of its numbers and of the buffer.
            unsafe { self.kind.run::<E>(Sheet { out, ..self.sheet }) };
            room.0.to_vec()
        }
    }

    #[test]
    fn rows_of_every_length_match_the_definition() {
        let mut bits = Bits(5);
        let special = [
            0.0,
            -0.0,
            f64::MAX,
            f64::MIN,
            f64::INFINITY,
            f64::MIN_POSITIVE,
            -5e-324,
            5e-324,
        ];
        let numbers: Vec<f64> = (0..4096)
            .map(|k| match (k / 512 % 2, bits.next() % 16) {
                (1, 0..12) => -0.0,
                (1, _) => 0.0,
                (_, 0) => special[(bits.next() % 8) as usize],
                _ => bits.number(3),
            })
            .collect();
        let forms = [Form::Ordered, Form::Pairwise, Form::Fused];
        for len in (1..=42_usize).chain(LONG - 1..LONG + 20) {
            for case in 0..96 {
                let kind = Kind {
                    form: forms[case % 3],
                    three: case % 2 == 0,
                    width: if len < 3 || case % 4 < 2 { 1 } else { 3 },
                    ahead: 32 * usize::from(case % 5 == 0),
                };
                let mut rows = |step: usize| Rows {
                    at: numbers[(bits.next() % 3700) as usize..].as_ptr(),
                    step,
                };
                let sheet = Sheet {
                    cells: rows(len),
                    planes: [
                        rows(len + 1),
                        if case % 7 == 0 { Rows::ZERO } else { rows(len) },
                    ],
                    ends: [rows(0).at, rows(0).at],
                    sides: [rows(len), if case % 6 == 0 { Rows::ZERO } else { rows(5) }],
                    out: (case % 8) as *mut f64,
                    out_step: len + case % 3,
                    rows: 1 + case % 4,
                    len,
                };
                // Safety: all places are in `numbers` or in the row of zeros.
                let at = |row: *const f64, i: usize| unsafe { *row.add(i) };
                let mut want = [OLD; ROOM];
                for r in 0..sheet.rows {
                    let cells = sheet.cells.row(r);
                    for i in 0..len {
                        let mut faces = Vec::new();
                        if kind.three {
                            faces.extend(sheet.planes.map(|plane| at(plane.row(r), i)));
                        }
                        let before = r.checked_sub(1).map(|r| sheet.cells.row(r));
                        faces.push(at(before.unwrap_or(sheet.ends[0]), i));
                        let after = (r + 1 < sheet.rows).then(|| sheet.cells.row(r + 1));
                        faces.push(at(after.unwrap_or(sheet.ends[1]), i));
                        faces.push(match i.checked_sub(kind.width) {
                            Some(i) => at(cells, i),
                            None => at(sheet.sides[0].row(r), i),
                        });
                        faces.push(if i + kind.width < len {
                            at(cells, i + kind.width)
                        } else {
                            at(sheet.sides[1].row(r), i + kind.width - len)
                        });
                        want[case % 8 + r * sheet.out_step + i] =
                            value(kind.form, &faces, at(cells, i));
                    }
                }
                for (isa, got) in on_every_isa(Values { kind, sheet }) {
                    for (i, (got, want)) in got.iter().zip(&want).enumerate() {
                        assert!(
                            got.to_bits() == want.to_bits() || got.is_nan() && want.is_nan(),
                            "{isa}, {kind:?}, length {len}, place {i}: {got} is not {want}"
                        );
                    }
                }
            }
        }
    }
}
