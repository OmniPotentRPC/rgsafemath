// MIT License
// Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>

//! The products of residues with the vector instructions of 64-bit Arm.
//!
//! Four registers hold sixteen lanes, and each lane has the residues of four inner indices for one
//! modulus. `SDOT` multiplies the four lanes of one register with those of another one and adds up
//! the products in each lane.
//!
//! `SMMLA` takes twice as many products. For a single modulus, it multiplies two rows with two
//! columns of eight inner indices. The four lanes of the result are those of the four outputs.
//! [`Sixteen::transpose`] brings the residues and the sums into this order and back.
//!
//! Both instructions multiply signed numbers, so all residues have the smallest possible
//! magnitude, and the digits of an integer have signs, too.

use super::{Job, LANES, Line, STEP, Sixteen};
use core::arch::{aarch64::*, asm};

// Safety of the intrinsics in this module: only the two functions at the end create vectors, and
// their callers check the CPU. Loads and stores go through references to a quarter of a line.

/// Registers for a line.
const QUARTERS: usize = LANES / 4;

/// Four residues of eight bits in each lane. The products of whole tiles use `SMMLA` if `PAIRS`
/// is set, and `SDOT` otherwise.
#[derive(Clone, Copy)]
pub(super) struct Bytes<const PAIRS: bool>([int32x4_t; QUARTERS]);

#[inline(always)]
fn load(from: &Line, quarter: usize) -> int32x4_t {
    let from = &from.0.as_chunks::<4>().0[quarter];
    unsafe { vreinterpretq_s32_u32(vld1q_u32(from.as_ptr())) }
}

#[inline(always)]
fn store(x: int32x4_t, to: &mut Line, quarter: usize) {
    let to = &mut to.0.as_chunks_mut::<4>().0[quarter];
    unsafe { vst1q_u32(to.as_mut_ptr(), vreinterpretq_u32_s32(x)) }
}

/// The intrinsics for these instructions are not stable in all supported versions of the compiler.
macro_rules! add_products {
    ($($(#[$text:meta])* $name:ident $features:literal;)*) => {
        $($(#[$text])*
        #[inline]
        #[target_feature(enable = $features)]
        fn $name(mut sum: int32x4_t, x: int32x4_t, y: int32x4_t) -> int32x4_t {
            unsafe {
                asm!(
                    concat!(stringify!($name), " {sum:v}.4s, {x:v}.16b, {y:v}.16b"),
                    sum = inout(vreg) sum,
                    x = in(vreg) x,
                    y = in(vreg) y,
                    options(pure, nomem, nostack, preserves_flags),
                );
            }
            sum
        })*
    };
}

add_products! {
    /// Adds the products of the four signed bytes in each lane to `sum`.
    sdot "neon,dotprod";
    /// The same for bytes without a sign.
    udot "neon,dotprod";
    /// Adds the products of the two rows of eight signed bytes in `x` with those in `y` to `sum`.
    smmla "neon,i8mm";
}

impl<const PAIRS: bool> Bytes<PAIRS> {
    /// The lowest byte of every lane.
    #[inline(always)]
    fn lowest(self) -> int8x16_t {
        let [a, b, c, d] = self.0;
        unsafe {
            let first = vuzp1q_s16(vreinterpretq_s16_s32(a), vreinterpretq_s16_s32(b));
            let last = vuzp1q_s16(vreinterpretq_s16_s32(c), vreinterpretq_s16_s32(d));
            vuzp1q_s8(vreinterpretq_s8_s16(first), vreinterpretq_s8_s16(last))
        }
    }
}

macro_rules! in_each {
    ($($name:ident $f:ident),*) => {
        $(#[inline(always)]
        fn $name(mut self, b: Self) -> Self {
            for (a, b) in self.0.iter_mut().zip(b.0) {
                *a = unsafe { $f(*a, b) };
            }
            self
        })*
    };
}

impl<const PAIRS: bool> Sixteen for Bytes<PAIRS> {
    const SHARE: usize = 4;
    const SIGNED: bool = true;
    const PAIRS: bool = PAIRS;
    in_each!(and vandq_s32, or vorrq_s32, xor veorq_s32, add vaddq_s32);
    #[inline(always)]
    fn splat(x: u32) -> Self {
        Self([unsafe { vdupq_n_s32(x as i32) }; QUARTERS])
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
    fn shl(mut self, bits: u32) -> Self {
        for x in &mut self.0 {
            *x = unsafe { vshlq_s32(*x, vdupq_n_s32(bits as i32)) };
        }
        self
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
    fn halves(mut self, y: Self) -> Self {
        for (x, y) in self.0.iter_mut().zip(y.0) {
            unsafe {
                let (a, b) = (vreinterpretq_s16_s32(*x), vreinterpretq_s16_s32(y));
                let first = vmull_s16(vget_low_s16(a), vget_low_s16(b));
                *x = vpaddq_s32(first, vmull_high_s16(a, b));
            }
        }
        self
    }
    /// The quotient is that of a product with `2^31 / p`, rounded in one instruction. The error
    /// of this factor is below `2^-24` of it.
    #[inline(always)]
    fn nearest(mut self, p: Self, inverse: Self) -> Self {
        for ((x, p), inverse) in self.0.iter_mut().zip(p.0).zip(inverse.0) {
            unsafe {
                let p = vcvtq_s32_f32(vreinterpretq_f32_s32(p));
                // The largest number takes the place of `2^31`, for a modulus of 1.
                let inverse = vcvtq_n_s32_f32::<31>(vreinterpretq_f32_s32(inverse));
                *x = vmlsq_s32(*x, vqrdmulhq_s32(*x, inverse), p);
            }
        }
        self
    }
    #[inline(always)]
    fn first(self, p: Self, inverse: Self) -> Self {
        self.nearest(p, inverse)
    }
    #[inline(always)]
    fn join([a, b, c, d]: [Self; STEP]) -> Self {
        unsafe {
            let ab = vzipq_s8(a.lowest(), b.lowest());
            let cd = vzipq_s8(c.lowest(), d.lowest());
            let first = vzipq_s16(vreinterpretq_s16_s8(ab.0), vreinterpretq_s16_s8(cd.0));
            let last = vzipq_s16(vreinterpretq_s16_s8(ab.1), vreinterpretq_s16_s8(cd.1));
            Self([
                vreinterpretq_s32_s16(first.0),
                vreinterpretq_s32_s16(first.1),
                vreinterpretq_s32_s16(last.0),
                vreinterpretq_s32_s16(last.1),
            ])
        }
    }
    #[inline(always)]
    fn share(self) -> [u32; LANES / 2] {
        let mut fours = [0; LANES / 2];
        // Safety: 16 bytes are half of the array.
        unsafe { vst1q_s8(fours.as_mut_ptr().cast(), self.lowest()) };
        fours
    }
    #[inline(always)]
    fn transpose([a, b, c, d]: [&mut Line; 4]) {
        for quarter in 0..QUARTERS {
            let (x, y) = (load(a, quarter), load(b, quarter));
            let (z, w) = (load(c, quarter), load(d, quarter));
            unsafe {
                let (xz, yw) = (vzipq_s32(x, z), vzipq_s32(y, w));
                let (first, last) = (vzipq_s32(xz.0, yw.0), vzipq_s32(xz.1, yw.1));
                store(first.0, a, quarter);
                store(first.1, b, quarter);
                store(last.0, c, quarter);
                store(last.1, d, quarter);
            }
        }
    }
    /// The registers of a line take turns, so that there is one for every sum. `SDOT` has the sums
    /// of an output for four moduli in a register, and `SMMLA` those of four outputs for one.
    #[inline(always)]
    fn tile<const R: usize, const C: usize>(
        sums: &mut [Line],
        places: &[[usize; C]; R],
        (a, b): (&[&[Line]; R], &[&[Line]; C]),
        moduli: usize,
    ) {
        let (step, each) = if PAIRS { (2, 1) } else { (1, 4) };
        let lines = a[0].len();
        for modulus in (0..moduli.min(LANES)).step_by(each) {
            let (quarter, lane) = (modulus / 4, modulus % 4);
            // Where the transposed lines have the numbers of this lane.
            let (one, two) = (lane / 2, lane % 2);
            let mut now = [[unsafe { vdupq_n_s32(0) }; C]; R];
            // With the same length for all of them, one test in the loop is enough.
            let (mut of_a, mut of_b) = ([a[0]; R], [b[0]; C]);
            for r in (0..R).step_by(step) {
                of_a[r] = &a[r + one][..lines];
                for c in (0..C).step_by(step) {
                    now[r][c] = load(&sums[places[r + one][c + two]], quarter);
                }
            }
            for c in (0..C).step_by(step) {
                of_b[c] = &b[c + one][..lines];
            }
            let mut line = two;
            while line < lines {
                let mut x = [unsafe { vdupq_n_s32(0) }; R];
                for r in (0..R).step_by(step) {
                    x[r] = load(&of_a[r][line], quarter);
                }
                for c in (0..C).step_by(step) {
                    let y = load(&of_b[c][line], quarter);
                    for r in (0..R).step_by(step) {
                        now[r][c] = if PAIRS {
                            unsafe { smmla(now[r][c], x[r], y) }
                        } else {
                            unsafe { sdot(now[r][c], x[r], y) }
                        };
                    }
                }
                line += step;
            }
            for r in (0..R).step_by(step) {
                for c in (0..C).step_by(step) {
                    store(now[r][c], &mut sums[places[r + one][c + two]], quarter);
                }
            }
        }
    }
}

/// # Safety
/// The CPU must have the dot products of Armv8.4.
#[target_feature(enable = "neon,dotprod")]
pub(super) unsafe fn run_dot<J: Job>(job: J) -> J::Out {
    job.run::<Bytes<false>>()
}

/// # Safety
/// The CPU must have the dot products of Armv8.4 and the matrix products of Armv8.6.
#[target_feature(enable = "neon,dotprod,i8mm")]
pub(super) unsafe fn run_matrix<J: Job>(job: J) -> J::Out {
    job.run::<Bytes<true>>()
}
