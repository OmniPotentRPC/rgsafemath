// MIT License
// Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>

//! Products of bytes with the vector instructions of 64-bit Arm.
//!
//! `SDOT` adds four products to each lane of a register, and one lane of another register can be a
//! factor of all of them. `SMMLA` adds twice as many. It multiplies two rows with two columns of
//! eight inner indices, and its four lanes belong to the four outputs. [`pair_up`] brings the
//! residues into this order.
//!
//! Both instructions take numbers with a sign, so all residues have the smallest possible
//! magnitude.

use super::{Blank, Job, LANES, Line, Products, Sixteen, Tile, ZEROS, filled};
use core::arch::{aarch64::*, asm};

// Safety of the intrinsics in this module: the compiler enables NEON for the whole crate. Loads
// and stores go through references to a quarter of a line. The other instructions are only in
// functions whose callers check the CPU.

/// Registers for a line.
const QUARTERS: usize = LANES / 4;

/// Four residues of eight bits in each lane.
#[derive(Clone, Copy)]
pub(super) struct Bytes([uint32x4_t; QUARTERS]);

#[inline(always)]
fn load(from: &Line, quarter: usize) -> uint32x4_t {
    unsafe { vld1q_u32(from.0.as_chunks::<4>().0[quarter].as_ptr()) }
}

#[inline(always)]
fn store(x: uint32x4_t, to: &mut Line, quarter: usize) {
    unsafe { vst1q_u32(to.0.as_chunks_mut::<4>().0[quarter].as_mut_ptr(), x) }
}

/// The intrinsics for these instructions are not stable in all supported versions of the compiler.
macro_rules! add_products {
    ($($(#[$text:meta])* $name:ident$(<$lane:ident>)?: $instruction:literal $features:literal;)*) => {
        $($(#[$text])*
        #[inline]
        #[target_feature(enable = $features)]
        fn $name$(<const $lane: usize>)?(
            mut sum: uint32x4_t,
            x: uint32x4_t,
            y: uint32x4_t,
        ) -> uint32x4_t {
            unsafe {
                asm!(
                    $instruction,
                    sum = inout(vreg) sum,
                    x = in(vreg) x,
                    y = in(vreg) y,
                    $($lane = const $lane,)?
                    options(pure, nomem, nostack, preserves_flags),
                );
            }
            sum
        })*
    };
}

add_products! {
    /// Adds the products of the four signed bytes in each lane to `sum`.
    sdot: "sdot {sum:v}.4s, {x:v}.16b, {y:v}.16b" "neon,dotprod";
    /// The same with one lane of `y` for all lanes of `x`.
    sdot_lane<LANE>: "sdot {sum:v}.4s, {x:v}.16b, {y:v}.4b[{LANE}]" "neon,dotprod";
    /// Adds the products of the four bytes without a sign in each lane to `sum`.
    udot: "udot {sum:v}.4s, {x:v}.16b, {y:v}.16b" "neon,dotprod";
    /// Adds the products of the two rows of eight signed bytes in `x` with those in `y` to `sum`.
    smmla: "smmla {sum:v}.4s, {x:v}.16b, {y:v}.16b" "neon,i8mm";
}

impl Sixteen for Bytes {
    const SHARE: usize = 4;
    const MANY: bool = false;
    #[inline(always)]
    fn splat(x: u32) -> Self {
        Self([unsafe { vdupq_n_u32(x) }; QUARTERS])
    }
    #[inline(always)]
    fn load(from: &Line) -> Self {
        Self([load(from, 0), load(from, 1), load(from, 2), load(from, 3)])
    }
    #[inline(always)]
    fn store(self, to: &mut Line) {
        for (quarter, x) in self.0.into_iter().enumerate() {
            store(x, to, quarter);
        }
    }
    #[inline(always)]
    fn dots(mut self, x: Self, y: Self) -> Self {
        for ((sum, x), y) in self.0.iter_mut().zip(x.0).zip(y.0) {
            *sum = unsafe { sdot(*sum, x, y) };
        }
        self
    }
    #[inline(always)]
    fn dots_of_bytes(mut self, x: Self, y: Self) -> Self {
        for ((sum, x), y) in self.0.iter_mut().zip(x.0).zip(y.0) {
            *sum = unsafe { udot(*sum, x, y) };
        }
        self
    }
    #[inline(always)]
    fn fold(self, _: Self) -> Self {
        self
    }
    #[inline(always)]
    fn scale(mut self, by: Self, plus: Self) -> Self {
        for ((x, by), plus) in self.0.iter_mut().zip(by.0).zip(plus.0) {
            unsafe {
                let (by, plus) = (vreinterpretq_f32_u32(by), vreinterpretq_f32_u32(plus));
                *x = vreinterpretq_u32_f32(vfmaq_f32(plus, vreinterpretq_f32_u32(*x), by));
            }
        }
        self
    }
    #[inline(always)]
    fn put(mut self, place: usize, from: Self) -> Self {
        for (x, from) in self.0.iter_mut().zip(from.0) {
            // A shift to the left that keeps the bits below.
            *x = unsafe {
                match place {
                    0 => from,
                    1 => vsliq_n_u32::<8>(*x, from),
                    2 => vsliq_n_u32::<16>(*x, from),
                    _ => vsliq_n_u32::<24>(*x, from),
                }
            };
        }
        self
    }
}

/// # Safety
/// The CPU must have the dot products of Armv8.4.
#[target_feature(enable = "neon,dotprod")]
pub(super) unsafe fn run<J: Job>(job: J) -> J::Out {
    job.run::<Bytes>()
}

/// Registers for two lines.
type Pair = [uint32x4_t; 2 * QUARTERS];

#[inline(always)]
fn load_pair(x: &Line, y: &Line) -> Pair {
    let ([a, b, c, d], [e, f, g, h]) = (Bytes::load(x).0, Bytes::load(y).0);
    [a, b, c, d, e, f, g, h]
}

#[inline(always)]
fn lines_of([a, b, c, d, e, f, g, h]: Pair) -> [Line; 2] {
    let mut lines = [ZEROS; 2];
    Bytes([a, b, c, d]).store(&mut lines[0]);
    Bytes([e, f, g, h]).store(&mut lines[1]);
    lines
}

/// The first two lanes of `x` and of `y`, and the last two lanes of both.
#[inline(always)]
fn halves(x: uint32x4_t, y: uint32x4_t) -> [uint32x4_t; 2] {
    unsafe {
        let (x, y) = (vreinterpretq_u64_u32(x), vreinterpretq_u64_u32(y));
        let (first, last) = (vzip1q_u64(x, y), vzip2q_u64(x, y));
        [vreinterpretq_u32_u64(first), vreinterpretq_u32_u64(last)]
    }
}

/// Two rows in the order of `SMMLA`. A register has two lanes of the first one, and then the same
/// lanes of the second one.
#[inline(always)]
fn join_rows([a, b, c, d, e, f, g, h]: Pair) -> Pair {
    let ([a, e], [b, f]) = (halves(a, e), halves(b, f));
    let ([c, g], [d, h]) = (halves(c, g), halves(d, h));
    [a, e, b, f, c, g, d, h]
}

/// The inverse of [`join_rows`].
#[inline(always)]
fn split_rows([a, e, b, f, c, g, d, h]: Pair) -> Pair {
    let ([a, e], [b, f]) = (halves(a, e), halves(b, f));
    let ([c, g], [d, h]) = (halves(c, g), halves(d, h));
    [a, b, c, d, e, f, g, h]
}

/// Two steps of columns in the order of `SMMLA`. A register has both steps of a column, and then
/// those of the next one.
#[inline(always)]
fn join_steps([a, b, c, d, e, f, g, h]: Pair) -> Pair {
    let lanes = |x, y| unsafe { [vzip1q_u32(x, y), vzip2q_u32(x, y)] };
    let ([a, e], [b, f]) = (lanes(a, e), lanes(b, f));
    let ([c, g], [d, h]) = (lanes(c, g), lanes(d, h));
    [a, e, b, f, c, g, d, h]
}

/// Puts the residues of some rows, or of some steps of columns, into the order of `SMMLA`. The
/// lines after these are zeros.
pub(super) fn pair_up(tile: &mut Tile, lines: usize, are_rows: bool) {
    let pairs = tile.as_chunks_mut::<2>().0.iter_mut();
    for lines in pairs.take(lines.div_ceil(2)) {
        let pair = load_pair(&lines[0], &lines[1]);
        *lines = lines_of(if are_rows {
            join_rows(pair)
        } else {
            join_steps(pair)
        });
    }
}

impl Products<'_> {
    /// The same as [`Job::run`] with `SDOT`.
    ///
    /// # Safety
    /// The CPU must have the dot products of Armv8.4.
    #[target_feature(enable = "neon,dotprod")]
    pub(super) unsafe fn with_dots(self) {
        self.on_arm::<false>();
    }

    /// The same with `SMMLA`, after [`pair_up`] for all tiles of `A` and `B`.
    ///
    /// # Safety
    /// The CPU must have the matrix products of Armv8.6.
    #[target_feature(enable = "neon,i8mm")]
    pub(super) unsafe fn with_matrices(self) {
        self.on_arm::<true>();
    }

    #[inline(always)]
    fn on_arm<const MATRICES: bool>(self) {
        // Safety: `Encoder::encode` has filled the tiles for all steps of this block.
        let residues = |of, h, i| unsafe { filled(self.blocks.part(of, [h, i], self.steps)) };
        for h in 0..self.blocks.moduli {
            for group in 0..self.groups {
                for panel in 0..self.rows.div_ceil(LANES) {
                    let (a, b) = (residues(self.a, h, panel), residues(self.b, h, group));
                    let sums = &mut self.sums[self.place(h, [panel, group])];
                    // The rows after the last one are zeros.
                    let pairs = (self.rows - panel * LANES).min(LANES).div_ceil(2);
                    let mut pair = 0;
                    while pair < pairs {
                        let part = (pair, self.steps, self.first);
                        if pairs - pair >= 2 {
                            add_rows::<MATRICES, 2>(a, b, sums, part);
                            pair += 2;
                        } else {
                            add_rows::<MATRICES, 1>(a, b, sums, part);
                            pair += 1;
                        }
                    }
                    if self.first {
                        for line in &mut sums[2 * pairs..] {
                            line.write(ZEROS);
                        }
                    }
                }
            }
        }
    }
}

/// Adds the products of `P` pairs of rows from `pair` on with sixteen columns to their sums, or
/// starts the sums with them. `a` and `b` have the tiles for one modulus.
#[inline(always)]
fn add_rows<const MATRICES: bool, const P: usize>(
    a: &[Tile],
    b: &[Tile],
    to: &mut Blank,
    (pair, steps, first): (usize, usize, bool),
) {
    let to = &mut to.as_chunks_mut::<2>().0[pair..][..P];
    let mut sums = [[unsafe { vdupq_n_u32(0) }; 2 * QUARTERS]; P];
    if !first {
        for (sums, [x, y]) in sums.iter_mut().zip(&*to) {
            // Safety: the first block has filled the tiles.
            *sums = unsafe { load_pair(x.assume_init_ref(), y.assume_init_ref()) };
            if MATRICES {
                *sums = join_rows(*sums);
            }
        }
    }
    for (t, (a, b)) in a.iter().zip(b).enumerate() {
        let steps = steps - t * LANES;
        let rows = &a.as_chunks::<2>().0[pair..][..P];
        if MATRICES {
            for eight in 0..steps.div_ceil(8).min(2) {
                let columns = b.as_chunks::<8>().0[eight].as_chunks::<2>().0;
                add_two_steps(&mut sums, rows, [eight, 0], &columns[0]);
                add_two_steps(&mut sums, rows, [eight, 1], &columns[1]);
                add_two_steps(&mut sums, rows, [eight, 2], &columns[2]);
                add_two_steps(&mut sums, rows, [eight, 3], &columns[3]);
            }
        } else {
            for four in 0..steps.div_ceil(4).min(4) {
                let mut x = [[unsafe { vdupq_n_u32(0) }; 2]; P];
                for (x, rows) in x.iter_mut().zip(rows) {
                    *x = [load(&rows[0], four), load(&rows[1], four)];
                }
                let lines = &b.as_chunks::<4>().0[four];
                add_step::<P, 0>(&mut sums, &x, &lines[0]);
                add_step::<P, 1>(&mut sums, &x, &lines[1]);
                add_step::<P, 2>(&mut sums, &x, &lines[2]);
                add_step::<P, 3>(&mut sums, &x, &lines[3]);
            }
        }
    }
    for (sums, to) in sums.into_iter().zip(to) {
        let lines = lines_of(if MATRICES { split_rows(sums) } else { sums });
        for (to, line) in to.iter_mut().zip(lines) {
            to.write(line);
        }
    }
}

/// Adds the products of a line of `B` with one lane of `x` for each row.
#[inline(always)]
fn add_step<const P: usize, const LANE: usize>(
    sums: &mut [Pair; P],
    x: &[[uint32x4_t; 2]; P],
    line: &Line,
) {
    let y = Bytes::load(line).0;
    for (sums, x) in sums.iter_mut().zip(x) {
        for (sums, &x) in sums.as_chunks_mut::<QUARTERS>().0.iter_mut().zip(x) {
            for (sum, y) in sums.iter_mut().zip(y) {
                *sum = unsafe { sdot_lane::<LANE>(*sum, y, x) };
            }
        }
    }
}

/// Adds the products of two steps. For each pair of rows, they are in one register of a line.
#[inline(always)]
fn add_two_steps<const P: usize>(
    sums: &mut [Pair; P],
    rows: &[[Line; 2]],
    [line, quarter]: [usize; 2],
    columns: &[Line; 2],
) {
    let y = load_pair(&columns[0], &columns[1]);
    for (sums, rows) in sums.iter_mut().zip(rows) {
        let x = load(&rows[line], quarter);
        for (sum, y) in sums.iter_mut().zip(y) {
            *sum = unsafe { smmla(*sum, x, y) };
        }
    }
}
