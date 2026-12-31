// MIT License
// Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>

//! Products of binary64 matrices modulo many small numbers.
//!
//! In units of a power of two for each inner index, all entries are integers, and so is every
//! output `Z` in units of `2^E`. Their residues for a small modulus have few bits. A CPU with
//! instructions for neural networks needs one of them for 64 products of such numbers, and it adds
//! them up in sixteen lanes.
//!
//! For each modulus, the residues lie in tiles with sixteen lines of sixteen lanes. A line of `A`
//! belongs to a row and a lane of `B` to a column, and the other direction has the steps of the
//! product. One step takes four inner indices, or two of them with larger moduli. It multiplies one
//! lane of `A` by a whole line of `B`.
//!
//! The product `P` of all moduli is larger than `2 |Z|`. So the residues give `Z / P` without its
//! integer part, as a sum of three numbers with a bound for its error. That nearly always decides
//! how `Z` rounds. If it does not, limbs add up the integer itself.

use super::{
    Limbs8, limbs8_add_mul_u64, limbs8_bit_len, limbs8_cmp, limbs8_div_u32, limbs8_mul_u64,
    limbs8_shl1, limbs8_sub_in_place, mod_inv_u32, pow2_signed_mod,
};
use crate::cert::round_dyadic_limbs;
use crate::environment::in_default;
use crate::lanes::packed::{self, Eight};
use crate::shared::{for_rows, threads};
use crate::siam::ldexp_f64;
use alloc::{boxed::Box, vec, vec::Vec};
use core::mem::MaybeUninit;
use core::ops::Range;

#[cfg(all(feature = "std", target_arch = "x86_64", target_os = "linux"))]
mod amx;
#[cfg(all(feature = "std", target_arch = "aarch64", target_endian = "little"))]
mod arm;

/// Lanes in a line, lines in a tile, rows of `A` in a panel and columns of `B` in a group.
const LANES: usize = 16;
/// Inner indices after which the sums become residues again. This limits the sums and the memory.
/// The unit tests come across every limit with small operands.
const DEEP: usize = if cfg!(test) { 512 } else { 1 << 14 };
/// Bytes for the residues of `B` that exist at the same time, unless the columns that a thread
/// takes at once need more. They take several times the space of the entries.
const MEMORY: usize = if cfg!(test) { 1 << 16 } else { 1 << 26 };

/// Sixteen lanes of 32 bits in memory.
#[derive(Clone, Copy)]
#[repr(C, align(64))]
struct Line([u32; LANES]);

const ZEROS: Line = Line([0; LANES]);

/// Residues of sixteen rows or columns for up to sixteen steps, or the sums for their outputs.
type Tile = [Line; LANES];

/// Space for a tile. Its first values come from the work itself, because it would take a good part
/// of the time to clear the memory for all residues.
type Blank = [MaybeUninit<Line>; LANES];

/// Memory for so many blank tiles.
fn blank(tiles: usize) -> Box<[MaybeUninit<Line>]> {
    Box::new_uninit_slice(LANES * tiles)
}

/// Blank tiles that have got their values.
///
/// # Safety
/// Every line has one.
#[inline(always)]
unsafe fn filled(tiles: &[Blank]) -> &[Tile] {
    // Safety: the two types have the same layout, and the caller knows about the values.
    unsafe { &*(core::ptr::from_ref(tiles) as *const [Tile]) }
}

/// The same for tiles that change.
///
/// # Safety
/// Every line has a value.
#[inline(always)]
unsafe fn filled_mut(tiles: &mut [Blank]) -> &mut [Tile] {
    // Safety: see above.
    unsafe { &mut *(core::ptr::from_mut(tiles) as *mut [Tile]) }
}

/// Moduli for products with two residues in a lane. No two of them have a common factor.
const HALVES: [u16; 25] = [
    8896, 8895, 8893, 8891, 8887, 8881, 8879, 8873, 8869, 8867, 8863, 8861, 8851, 8849, 8843, 8839,
    8837, 8833, 8831, 8821, 8819, 8809, 8807, 8803, 8791,
];

/// Inner indices in a block with two residues in a lane. The sum of their products fits in 32 bits.
const SHORT: usize = 96;

const _: () = {
    // An entry has 53 bits, so no more than three of its digits are not zero. The two parts of a
    // digit are at most 2^14 and 2^15.
    let half = HALVES[0] as u64 / 2;
    let sum = 3 * ((1 << 14) + (1 << 15)) * half;
    // The multiple of the modulus that leaves a residue comes from three rounded steps.
    let largest = half + ((3 * sum) >> 24) + 1;
    let folded = (1 << 15) * (half + 1);
    assert!(sum < 1 << 31 && SHORT as u64 * largest * largest + folded < 1 << 31);
};

/// Whether four numbers that share a lane have no sign in the first factor of [`Sixteen::dots`].
/// The instructions of x86-64 need that. Those of 64-bit Arm need a sign in both factors.
const UNSIGNED: bool = cfg!(target_arch = "x86_64");

/// Sixteen lanes of 32 bits. Two signed numbers of 16 bits share a lane, or four of 8 bits.
trait Sixteen: Copy {
    /// How many numbers share a lane.
    const SHARE: usize;
    /// Whether there are registers for 24 sums at a time, and not only for 4.
    const MANY: bool;
    fn splat(x: u32) -> Self;
    fn load(from: &Line) -> Self;
    fn store(self, to: &mut Line);
    /// Adds the products of the numbers that share a lane. They are signed, except for four
    /// numbers of `x` if [`UNSIGNED`] is set.
    fn dots(self, x: Self, y: Self) -> Self;
    /// The same for bytes without a sign. If those of `x` have none in `dots` either, or if only
    /// two numbers share a lane, those of `y` are 128 less.
    #[inline(always)]
    fn dots_of_bytes(self, x: Self, y: Self) -> Self {
        self.dots(x, y)
    }
    /// Makes room for the products of another block. A lane becomes its lower half plus the
    /// product of its upper half and the upper half of `power`, which is `2^16` modulo `p`. The
    /// lower half of `power` is one. Sums with four products in a step have room enough.
    fn fold(self, power: Self) -> Self;
    /// Multiplies the lanes by a binary32 number and adds another one. Lanes with four numbers are
    /// binary32 numbers, and the others are integers.
    fn scale(self, by: Self, plus: Self) -> Self;
    /// Replaces the number at one place of each lane by the lowest one of `from`. Those at higher
    /// places are any numbers after that.
    fn put(self, place: usize, from: Self) -> Self;
}

/// Work that is written once for all kinds of vectors.
trait Job {
    type Out;
    fn run<S: Sixteen>(self) -> Self::Out;
}

/// The instructions for the products.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Isa {
    Plain,
    #[cfg(all(feature = "std", target_arch = "x86_64"))]
    Avx2,
    #[cfg(all(feature = "std", target_arch = "x86_64"))]
    Avx512,
    #[cfg(all(feature = "std", target_arch = "x86_64"))]
    Vnni,
    /// Everything that `Vnni` has, and products of whole tiles.
    #[cfg(all(feature = "std", target_arch = "x86_64", target_os = "linux"))]
    Amx,
    /// `SDOT`.
    #[cfg(all(feature = "std", target_arch = "aarch64", target_endian = "little"))]
    Dot,
    /// `SDOT` for the residues, and `SMMLA` for their products.
    #[cfg(all(feature = "std", target_arch = "aarch64", target_endian = "little"))]
    Matrix,
}

impl Isa {
    /// Those that this CPU has, and the best one is the last.
    fn all() -> impl DoubleEndedIterator<Item = Self> {
        #[cfg(not(all(
            feature = "std",
            any(
                target_arch = "x86_64",
                all(target_arch = "aarch64", target_endian = "little")
            )
        )))]
        let vectors: [(bool, Self); 0] = [];
        #[cfg(all(feature = "std", target_arch = "aarch64", target_endian = "little"))]
        let vectors = {
            use std::arch::is_aarch64_feature_detected as has;
            let dot = has!("dotprod");
            [(dot, Self::Dot), (dot && has!("i8mm"), Self::Matrix)]
        };
        #[cfg(all(feature = "std", target_arch = "x86_64"))]
        let vectors = {
            use std::is_x86_feature_detected as has;
            let avx512 = has!("avx512f") && has!("avx512bw");
            let vnni = avx512 && has!("avx512vnni");
            [
                (has!("avx2") && has!("fma"), Self::Avx2),
                (avx512, Self::Avx512),
                (vnni, Self::Vnni),
                #[cfg(target_os = "linux")]
                (vnni && amx::is_possible(), Self::Amx),
            ]
        };
        let all = [(true, Self::Plain)].into_iter().chain(vectors);
        all.filter(|(has, _)| *has).map(|(_, isa)| isa)
    }

    fn best() -> Self {
        Self::all().next_back().unwrap_or(Self::Plain)
    }

    /// [`Sixteen::SHARE`] of its vectors.
    fn share(self) -> usize {
        match self {
            Self::Plain => Words::SHARE,
            #[cfg(all(feature = "std", target_arch = "x86_64"))]
            Self::Avx2 => x86::Pairs::SHARE,
            #[cfg(all(feature = "std", target_arch = "x86_64"))]
            Self::Avx512 => x86::Wide::SHARE,
            #[cfg(all(feature = "std", target_arch = "x86_64"))]
            _ => x86::Bytes::SHARE,
            #[cfg(all(feature = "std", target_arch = "aarch64", target_endian = "little"))]
            Self::Dot | Self::Matrix => arm::Bytes::SHARE,
        }
    }

    /// Inner indices in a block. With four residues in a lane, those of some rows and columns for
    /// one modulus fill a part of the first level cache, or of the second one for whole tiles.
    fn depth(self) -> usize {
        match self {
            Self::Plain => SHORT,
            #[cfg(all(feature = "std", target_arch = "x86_64"))]
            Self::Avx2 | Self::Avx512 => SHORT,
            #[cfg(all(feature = "std", target_arch = "x86_64"))]
            Self::Vnni => 512 / if cfg!(test) { 4 } else { 1 },
            #[cfg(all(feature = "std", target_arch = "x86_64", target_os = "linux"))]
            Self::Amx => 1024 / if cfg!(test) { 4 } else { 1 },
            #[cfg(all(feature = "std", target_arch = "aarch64", target_endian = "little"))]
            Self::Dot | Self::Matrix => 1024 / if cfg!(test) { 4 } else { 1 },
        }
    }

    /// The least and the largest number of rows of `A` that a thread takes at once, and the
    /// number of groups of columns of `B`. Their sums fit in the second level cache.
    fn part(self) -> ([usize; 2], usize) {
        match self {
            Self::Plain => ([4, 32], 4),
            #[cfg(all(feature = "std", target_arch = "x86_64"))]
            Self::Avx2 => ([4, 32], 4),
            #[cfg(all(feature = "std", target_arch = "x86_64"))]
            Self::Avx512 | Self::Vnni => ([8, 32], 6),
            #[cfg(all(feature = "std", target_arch = "x86_64", target_os = "linux"))]
            Self::Amx => ([16, 64], 8),
            #[cfg(all(feature = "std", target_arch = "aarch64", target_endian = "little"))]
            Self::Dot | Self::Matrix => ([4, 32], 4),
        }
    }

    fn run<J: Job>(self, job: J) -> J::Out {
        match self {
            Self::Plain => job.run::<Words>(),
            // Safety: only `all` makes these values, after it has checked the CPU.
            #[cfg(all(feature = "std", target_arch = "x86_64"))]
            Self::Avx2 => unsafe { x86::run_avx2(job) },
            #[cfg(all(feature = "std", target_arch = "x86_64"))]
            Self::Avx512 => unsafe { x86::run_avx512(job) },
            #[cfg(all(feature = "std", target_arch = "x86_64"))]
            _ => unsafe { x86::run_vnni(job) },
            #[cfg(all(feature = "std", target_arch = "aarch64", target_endian = "little"))]
            Self::Dot | Self::Matrix => unsafe { arm::run(job) },
        }
    }

    fn multiply(self, job: Products<'_>) {
        #[cfg(all(feature = "std", target_arch = "x86_64", target_os = "linux"))]
        if self == Self::Amx
            && let Some(registers) = amx::Registers::new()
        {
            return job.with_tiles(&registers);
        }
        // Safety: as in [`Isa::run`].
        #[cfg(all(feature = "std", target_arch = "aarch64", target_endian = "little"))]
        match self {
            Self::Plain => {}
            Self::Dot => return unsafe { job.with_dots() },
            Self::Matrix => return unsafe { job.with_matrices() },
        }
        self.run(job);
    }
}

/// Two residues of 16 bits in each lane, on plain numbers.
#[derive(Clone, Copy)]
struct Words([u32; LANES]);

impl Words {
    /// The sum of two products of signed numbers with 16 bits.
    #[inline(always)]
    fn dot(x: u32, y: u32) -> u32 {
        let product = |x: u32, y: u32| i32::from(x as i16) * i32::from(y as i16);
        product(x, y).wrapping_add(product(x >> 16, y >> 16)) as u32
    }
}

impl Sixteen for Words {
    const SHARE: usize = 2;
    const MANY: bool = false;
    #[inline(always)]
    fn splat(x: u32) -> Self {
        Self([x; LANES])
    }
    #[inline(always)]
    fn load(from: &Line) -> Self {
        Self(from.0)
    }
    #[inline(always)]
    fn store(self, to: &mut Line) {
        to.0 = self.0;
    }
    #[inline(always)]
    fn dots(mut self, x: Self, y: Self) -> Self {
        for ((sum, x), y) in self.0.iter_mut().zip(x.0).zip(y.0) {
            *sum = sum.wrapping_add(Self::dot(x, y));
        }
        self
    }
    #[inline(always)]
    fn fold(mut self, power: Self) -> Self {
        for (x, power) in self.0.iter_mut().zip(power.0) {
            // The lower half becomes a signed number, and the upper half makes up for that.
            *x = Self::dot(x.wrapping_add(1 << 15) ^ (1 << 15), power);
        }
        self
    }
    #[inline(always)]
    fn scale(mut self, by: Self, plus: Self) -> Self {
        for ((x, by), plus) in self.0.iter_mut().zip(by.0).zip(plus.0) {
            *x = (*x as i32 as f32 * f32::from_bits(by) + f32::from_bits(plus)).to_bits();
        }
        self
    }
    #[inline(always)]
    fn put(mut self, place: usize, from: Self) -> Self {
        for (x, from) in self.0.iter_mut().zip(from.0) {
            *x = (*x & (0xffff << (16 - 16 * place))) | ((from & 0xffff) << (16 * place));
        }
        self
    }
}

#[cfg(all(feature = "std", target_arch = "x86_64"))]
mod x86 {
    use super::{Job, Line, Sixteen};
    use core::arch::x86_64::*;

    // Safety of the intrinsics in this module: only the functions at the end create vectors,
    // and their callers check the CPU. Loads and stores go through references to a whole line.

    /// Two residues of 16 bits in each lane. The first register has the first eight lanes.
    #[derive(Clone, Copy)]
    pub(super) struct Pairs(__m256i, __m256i);

    #[inline(always)]
    fn fold_eight(x: __m256i, power: __m256i) -> __m256i {
        unsafe {
            // The lower half becomes a signed number, and the upper half makes up for that.
            let half = _mm256_set1_epi32(1 << 15);
            _mm256_madd_epi16(_mm256_xor_si256(_mm256_add_epi32(x, half), half), power)
        }
    }

    #[inline(always)]
    fn scale_eight(x: __m256i, by: __m256i, plus: __m256i) -> __m256i {
        unsafe {
            let (by, plus) = (_mm256_castsi256_ps(by), _mm256_castsi256_ps(plus));
            _mm256_castps_si256(_mm256_fmadd_ps(_mm256_cvtepi32_ps(x), by, plus))
        }
    }

    #[inline(always)]
    fn put_eight(x: __m256i, place: usize, from: __m256i) -> __m256i {
        unsafe {
            if place == 0 {
                _mm256_blend_epi16::<0b0101_0101>(x, from)
            } else {
                _mm256_blend_epi16::<0b1010_1010>(x, _mm256_slli_epi32::<16>(from))
            }
        }
    }

    impl Sixteen for Pairs {
        const SHARE: usize = 2;
        const MANY: bool = false;
        #[inline(always)]
        fn splat(x: u32) -> Self {
            let x = unsafe { _mm256_set1_epi32(x as i32) };
            Self(x, x)
        }
        #[inline(always)]
        fn load(from: &Line) -> Self {
            let from: *const __m256i = core::ptr::from_ref(from).cast();
            unsafe { Self(_mm256_load_si256(from), _mm256_load_si256(from.add(1))) }
        }
        #[inline(always)]
        fn store(self, to: &mut Line) {
            let to: *mut __m256i = core::ptr::from_mut(to).cast();
            unsafe {
                _mm256_store_si256(to, self.0);
                _mm256_store_si256(to.add(1), self.1);
            }
        }
        #[inline(always)]
        fn dots(self, x: Self, y: Self) -> Self {
            unsafe {
                Self(
                    _mm256_add_epi32(self.0, _mm256_madd_epi16(x.0, y.0)),
                    _mm256_add_epi32(self.1, _mm256_madd_epi16(x.1, y.1)),
                )
            }
        }
        #[inline(always)]
        fn fold(self, power: Self) -> Self {
            Self(fold_eight(self.0, power.0), fold_eight(self.1, power.1))
        }
        #[inline(always)]
        fn scale(self, by: Self, plus: Self) -> Self {
            Self(
                scale_eight(self.0, by.0, plus.0),
                scale_eight(self.1, by.1, plus.1),
            )
        }
        #[inline(always)]
        fn put(self, place: usize, from: Self) -> Self {
            Self(
                put_eight(self.0, place, from.0),
                put_eight(self.1, place, from.1),
            )
        }
    }

    /// The same in one register.
    #[derive(Clone, Copy)]
    pub(super) struct Wide(__m512i);

    impl Sixteen for Wide {
        const SHARE: usize = 2;
        const MANY: bool = true;
        #[inline(always)]
        fn splat(x: u32) -> Self {
            Self(unsafe { _mm512_set1_epi32(x as i32) })
        }
        #[inline(always)]
        fn load(from: &Line) -> Self {
            Self(unsafe { _mm512_load_si512(core::ptr::from_ref(from).cast()) })
        }
        #[inline(always)]
        fn store(self, to: &mut Line) {
            unsafe { _mm512_store_si512(core::ptr::from_mut(to).cast(), self.0) };
        }
        #[inline(always)]
        fn dots(self, x: Self, y: Self) -> Self {
            Self(unsafe { _mm512_add_epi32(self.0, _mm512_madd_epi16(x.0, y.0)) })
        }
        #[inline(always)]
        fn fold(self, power: Self) -> Self {
            unsafe {
                let half = _mm512_set1_epi32(1 << 15);
                let x = _mm512_xor_si512(_mm512_add_epi32(self.0, half), half);
                Self(_mm512_madd_epi16(x, power.0))
            }
        }
        #[inline(always)]
        fn scale(self, by: Self, plus: Self) -> Self {
            unsafe {
                let (by, plus) = (_mm512_castsi512_ps(by.0), _mm512_castsi512_ps(plus.0));
                let x = _mm512_cvtepi32_ps(self.0);
                Self(_mm512_castps_si512(_mm512_fmadd_ps(x, by, plus)))
            }
        }
        #[inline(always)]
        fn put(self, place: usize, from: Self) -> Self {
            unsafe {
                Self(if place == 0 {
                    _mm512_mask_mov_epi16(self.0, 0x5555_5555, from.0)
                } else {
                    let from = _mm512_slli_epi32::<16>(from.0);
                    _mm512_mask_mov_epi16(self.0, 0xaaaa_aaaa, from)
                })
            }
        }
    }

    /// Four residues of eight bits in each lane.
    #[derive(Clone, Copy)]
    pub(super) struct Bytes(__m512i);

    impl Sixteen for Bytes {
        const SHARE: usize = 4;
        const MANY: bool = true;
        #[inline(always)]
        fn splat(x: u32) -> Self {
            Self(unsafe { _mm512_set1_epi32(x as i32) })
        }
        #[inline(always)]
        fn load(from: &Line) -> Self {
            Self(unsafe { _mm512_load_si512(core::ptr::from_ref(from).cast()) })
        }
        #[inline(always)]
        fn store(self, to: &mut Line) {
            unsafe { _mm512_store_si512(core::ptr::from_mut(to).cast(), self.0) };
        }
        #[inline(always)]
        fn dots(self, x: Self, y: Self) -> Self {
            Self(unsafe { _mm512_dpbusd_epi32(self.0, x.0, y.0) })
        }
        #[inline(always)]
        fn fold(self, _: Self) -> Self {
            self
        }
        #[inline(always)]
        fn scale(self, by: Self, plus: Self) -> Self {
            unsafe {
                let (by, plus) = (_mm512_castsi512_ps(by.0), _mm512_castsi512_ps(plus.0));
                let x = _mm512_castsi512_ps(self.0);
                Self(_mm512_castps_si512(_mm512_fmadd_ps(x, by, plus)))
            }
        }
        #[inline(always)]
        fn put(self, place: usize, from: Self) -> Self {
            unsafe {
                // The lowest byte of each lane goes to all of its places, and the mask picks one.
                let lowest = _mm512_set4_epi32(0x0c0c_0c0c, 0x0808_0808, 0x0404_0404, 0);
                let place = 0x1111_1111_1111_1111 << place;
                Self(_mm512_mask_shuffle_epi8(self.0, place, from.0, lowest))
            }
        }
    }

    /// # Safety
    /// The CPU must have AVX-512F, AVX-512BW and AVX-512 VNNI.
    #[target_feature(enable = "avx512f,avx512bw,avx512vnni")]
    pub(super) unsafe fn run_vnni<J: Job>(job: J) -> J::Out {
        job.run::<Bytes>()
    }

    /// # Safety
    /// The CPU must have AVX-512F and AVX-512BW.
    #[target_feature(enable = "avx512f,avx512bw")]
    pub(super) unsafe fn run_avx512<J: Job>(job: J) -> J::Out {
        job.run::<Wide>()
    }

    /// # Safety
    /// The CPU must have AVX2 and FMA.
    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn run_avx2<J: Job>(job: J) -> J::Out {
        job.run::<Pairs>()
    }
}

/// The moduli of a product.
pub(super) struct Moduli<'a> {
    moduli: &'a [u16],
    isa: Isa,
    /// Their product `P`.
    product: Limbs8,
}

impl<'a> Moduli<'a> {
    /// The numbers must be odd or 256, and none of them has a common factor with another one.
    pub(super) fn new(moduli: &'a [u16]) -> Self {
        Self::on(Isa::best(), moduli)
    }

    /// The same for any numbers, or nothing if they do not suit.
    pub(super) fn checked(moduli: &'a [u16]) -> Option<Self> {
        let mut product = [1, 0, 0, 0, 0, 0, 0, 0];
        for &p in moduli {
            if p != 256 && (p.is_multiple_of(2) || !(3..256).contains(&p)) {
                return None;
            }
            let p = u32::from(p);
            let (_, rest) = limbs8_div_u32(&product, p);
            // Only a number without a common factor has an inverse.
            if rest * mod_inv_u32(rest, p) % p != 1 {
                return None;
            }
            product = limbs8_mul_u64(&product, u64::from(p));
        }
        Some(in_default(|| Self::new(moduli)))
    }

    /// Moduli for outputs with a magnitude up to `bound`, for this CPU. `bytes` are enough of them
    /// with eight bits.
    pub(super) fn covering(bound: &Limbs8, bytes: &'a [u16]) -> Self {
        Self::covering_on(Isa::best(), bound, bytes)
    }

    fn covering_on(isa: Isa, bound: &Limbs8, bytes: &'a [u16]) -> Self {
        match limbs8_shl1(bound) {
            Some(twice) if isa.share() == 2 => {
                let (mut product, mut count) = ([1, 0, 0, 0, 0, 0, 0, 0], 0);
                while limbs8_cmp(&product, &twice).is_le() {
                    product = limbs8_mul_u64(&product, u64::from(HALVES[count]));
                    count += 1;
                }
                Self::on(isa, &HALVES[..count])
            }
            _ => Self::on(isa, bytes),
        }
    }

    fn on(isa: Isa, moduli: &'a [u16]) -> Self {
        let mut product = [1, 0, 0, 0, 0, 0, 0, 0];
        for &p in moduli {
            product = limbs8_mul_u64(&product, u64::from(p));
        }
        Self {
            moduli,
            isa,
            product,
        }
    }

    /// The inverse of `P / p` modulo `p`.
    fn cofactor(&self, p: u32) -> u32 {
        // `P` modulo `p^2` is `p` times the residue of `P / p`.
        mod_inv_u32(limbs8_div_u32(&self.product, p * p).1 / p, p)
    }
}

/// The nonzero entries with the same inner index in one operand.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct Span {
    /// All of them are multiples of two to this power.
    pub(super) bottom: i32,
    /// The exponent of the last place of the largest one.
    pub(super) top: i32,
}

/// `2^exponent`, if that is a normal number.
fn power_of_two(exponent: i32) -> f64 {
    f64::from_bits(((1023 + exponent) as u64) << 52)
}

/// The residue of `x` with the smallest possible magnitude.
fn centered(x: u32, p: u32) -> i32 {
    let x = (x % p) as i32;
    if 2 * x > p as i32 { x - p as i32 } else { x }
}

/// One and the residue of `2^16`, for [`Sixteen::fold`].
fn fold_power(p: u32) -> u32 {
    1 | ((centered(1 << 16, p) as u32) << 16)
}

/// Bits in a digit of an entry. Its magnitude is at most `2^30`.
const DIGIT: u32 = 31;

/// What [`split`] first adds to a digit whose parts share a lane.
///
/// The highest bit gives a digit without a sign. The other bits belong to the parts below the
/// highest one. Each of these parts is a signed number once its highest bit has changed.
const fn excess(share: usize) -> u32 {
    match share {
        2 => 1 << 15,
        _ if UNSIGNED => 1 << 31,
        _ => 0x0080_8080,
    }
}

/// `3/2 2^23` as a binary32 number. Added to a number with a small magnitude, it rounds that to an
/// integer, which is then in the lowest bits.
const ROUND: u32 = 0x4b40_0000;

/// Turns sums of the digits of an entry, each times the residue of its weight, into residues.
///
/// The product with `inverse` plus `round` has the multiple of `p` that is nearest to the sum in
/// its lowest bits, and `minus` takes it away. Only as many of the lowest bits of the difference
/// count as a residue has.
#[derive(Clone, Copy)]
struct Reduction {
    /// The sums start here.
    start: u32,
    inverse: u32,
    round: u32,
    minus: u32,
}

impl Reduction {
    /// For numbers with so many digits. If [`UNSIGNED`] is set, residues of eight bits are between
    /// 0 and 255 for the `first` factor of [`Sixteen::dots`]. All others have about the smallest
    /// possible magnitude.
    fn new(p: u32, share: usize, digits: usize, first: bool) -> Self {
        let inverse = (1.0 / p as f32).to_bits();
        if share == 2 {
            return Self {
                start: 0,
                inverse,
                round: ROUND,
                minus: p.wrapping_neg() & 0xffff,
            };
        }
        // Each digit without a sign is 2^31 too large.
        let digits = if UNSIGNED { digits as u32 } else { 0 };
        let excess = (1..=digits).fold(0, |sum, i| sum + (pow2_signed_mod((DIGIT * i) as i32, p)));
        // The residues of the first factor move up by half of the modulus. The step that takes
        // away a multiple of `p` also adds this, as another multiple modulo 256.
        let half = if first && UNSIGNED && p != 256 {
            p.div_ceil(2)
        } else {
            0
        };
        let more = match half {
            0 => 0,
            half => (256 - half) * mod_inv_u32(p, 256) % 256,
        };
        // A binary32 number between 2^23 and 2^24 has its integer in the lowest bits. This one is a
        // multiple of `p` in the middle, plus a small number.
        let middle = (3 << 22) / p * p;
        Self {
            start: 0x4a80_0000 + middle + (2 * p - excess % p - half),
            inverse,
            round: ROUND + more,
            minus: p.wrapping_neg() & 0xff,
        }
    }
}

/// How the inner indices of a product are divided.
///
/// The tiles for a block follow each other, with those of one panel of `A` or one group of columns
/// of `B` after the other, in these one modulus after the other, and then those for the steps.
#[derive(Clone, Copy)]
struct Blocks {
    /// Inner indices in a step.
    share: usize,
    /// Inner indices in a block. The last one can have fewer.
    depth: usize,
    /// Tiles in a block for one modulus.
    tiles: usize,
    moduli: usize,
}

impl Blocks {
    fn new(moduli: &Moduli<'_>, k: usize) -> Self {
        let (share, depth) = (moduli.isa.share(), moduli.isa.depth().min(k));
        Self {
            share,
            depth,
            tiles: depth.div_ceil(LANES * share),
            moduli: moduli.moduli.len(),
        }
    }

    /// Tiles in a block for one panel or group.
    #[inline(always)]
    fn each(self) -> usize {
        self.moduli * self.tiles
    }

    /// The tiles for modulus `h`, panel or group `i` and the first `steps` of a block.
    #[inline(always)]
    fn part(self, of: &[Blank], [h, i]: [usize; 2], steps: usize) -> &[Blank] {
        &of[(i * self.moduli + h) * self.tiles..][..steps.div_ceil(LANES)]
    }
}

/// Everything that the residues of the entries depend on.
struct Encoder<'a> {
    moduli: &'a Moduli<'a>,
    blocks: Blocks,
    /// The entries of `A` and those of `B` with each inner index are integers after the
    /// multiplication by two powers of two. These are zeros where one side has only zeros.
    units: [[Vec<f64>; 2]; 2],
    /// The sum with one of these has a digit in its lowest bits, the first one with the lowest
    /// digit.
    places: Vec<f64>,
    /// Residues of the powers of two for all parts of all digits, for one modulus after the other.
    weights: Vec<u32>,
    /// For the entries of `A` and those of `B`, one for each modulus.
    reductions: [Vec<Reduction>; 2],
    powers: Vec<u32>,
}

impl<'a> Encoder<'a> {
    /// For `spans` with the entries of `A` and those of `B` for each inner index, or nothing where
    /// one side has only zeros. The products of all others are multiples of `2^exponent`.
    fn new(moduli: &'a Moduli<'a>, spans: &[Option<[Span; 2]>], exponent: i32) -> Self {
        let zeros = || vec![0.0; spans.len()];
        let mut units = [[zeros(), zeros()], [zeros(), zeros()]];
        let mut bits = 0;
        for (t, spans) in spans.iter().enumerate() {
            let Some([a, b]) = spans else { continue };
            let of_both = [(a, a.bottom), (b, exponent - a.bottom)];
            for ((span, unit), [first, second]) in of_both.into_iter().zip(&mut units) {
                bits = bits.max(span.top + 53 - unit);
                let half = -unit >> 1;
                first[t] = power_of_two(half);
                second[t] = power_of_two(-unit - half);
            }
        }
        // The highest digit has a bit less, so that no digit is larger than its limit.
        let digits = (bits as u32 + 1).div_ceil(DIGIT) as usize;

        let blocks = Blocks::new(moduli, spans.len().min(DEEP));
        let (share, each) = (blocks.share, 32 / blocks.share as u32);
        let place = (3 << 51) + u64::from(excess(share));
        let place = |i: usize| ldexp_f64(place as f64, (DIGIT * i as u32) as i32);
        let list = || moduli.moduli.iter().map(|&p| u32::from(p));
        let mut weights = Vec::with_capacity(moduli.moduli.len() * digits);
        for p in list() {
            for digit in 0..digits as u32 {
                let part = |i: u32| {
                    let weight = pow2_signed_mod((DIGIT * digit + each * i) as i32, p);
                    ((centered(weight, p) as u32) << (32 - each)) >> (32 - each * (i + 1))
                };
                weights.push((0..share as u32).fold(0, |all, i| all | part(i)));
            }
        }
        let reductions = |first| {
            let of = |p| Reduction::new(p, share, digits, first);
            list().map(of).collect()
        };
        Self {
            moduli,
            blocks,
            units,
            places: (0..digits).map(place).collect(),
            weights,
            reductions: [reductions(true), reductions(false)],
            powers: list().map(fold_power).collect(),
        }
    }

    /// Space for the digits of a tile of entries.
    fn digits(&self) -> Vec<Line> {
        vec![ZEROS; LANES * self.places.len() * self.blocks.share]
    }

    /// Computes the residues of the entries of a panel or a group for a block of inner indices.
    /// This fills the tiles for all steps of the block.
    fn encode(
        &self,
        entries: Entries<'_>,
        block: Range<usize>,
        digits: &mut [Line],
        to: &mut [Blank],
    ) {
        let steps = LANES * self.blocks.share;
        for (at, start) in block.clone().step_by(steps).enumerate() {
            let inner = start..block.end.min(start + steps);
            let (lines, side) = match entries {
                Entries::Rows(rows, k) => (rows.len() / k, 0),
                Entries::Columns(..) => (inner.len().div_ceil(self.blocks.share), 1),
            };
            let digits = &mut digits[..lines * self.places.len() * self.blocks.share];
            packed::dispatch(Split {
                encoder: self,
                entries,
                inner,
                to: &mut *digits,
            });
            self.moduli.isa.run(Reduce {
                encoder: self,
                reductions: &self.reductions[side],
                digits,
                to: &mut to[at..],
            });
            #[cfg(all(feature = "std", target_arch = "aarch64", target_endian = "little"))]
            if self.moduli.isa == Isa::Matrix {
                for tiles in to[at..].chunks_mut(self.blocks.tiles) {
                    // Safety: the first tile has just got its values.
                    let tiles = unsafe { filled_mut(&mut tiles[..1]) };
                    arm::pair_up(&mut tiles[0], lines, side == 0);
                }
            }
        }
    }
}

/// The entries of up to sixteen rows of `A` or columns of `B`.
#[derive(Clone, Copy)]
enum Entries<'a> {
    /// Rows, and how many entries they have.
    Rows(&'a [f64], usize),
    /// All of `B`, how many columns it has, and the first one and the number of those that count.
    Columns(&'a [f64], usize, [usize; 2]),
}

/// Splits entries for all steps of a tile into digits. The inner indices of a step follow each
/// other at a distance of as many as there are steps, so that neighbours are in different lanes.
struct Split<'a> {
    encoder: &'a Encoder<'a>,
    entries: Entries<'a>,
    inner: Range<usize>,
    /// For each line of the tile the digits, and for each digit the places in a lane.
    to: &'a mut [Line],
}

impl packed::Job for Split<'_> {
    type Out = ();
    #[inline(always)]
    fn run<E: Eight>(self) {
        let share = self.encoder.blocks.share;
        let steps = self.inner.len().div_ceil(share);
        let lines = self.to.chunks_exact_mut(self.encoder.places.len() * share);
        match self.entries {
            Entries::Rows(rows, k) => {
                let units = &self.encoder.units[0];
                for (row, to) in rows.chunks_exact(k).zip(lines) {
                    for place in 0..share {
                        let start = self.inner.start + place * steps;
                        let at = start.min(self.inner.end)..(start + steps).min(self.inner.end);
                        let [x0, x1] = sixteen::<E>(&row[at.clone()]);
                        let [f0, f1] = sixteen::<E>(&units[0][at.clone()]);
                        let [g0, g1] = sixteen::<E>(&units[1][at]);
                        let x = [x0 * f0 * g0, x1 * f1 * g1];
                        split(x, &self.encoder.places, to, [place, share]);
                    }
                }
            }
            Entries::Columns(b, n, [first, width]) => {
                let units = &self.encoder.units[1];
                for (step, to) in lines.enumerate() {
                    for place in 0..share {
                        let t = self.inner.start + place * steps + step;
                        let mut x = [E::splat(0.0); 2];
                        if t < self.inner.end {
                            let [x0, x1] = sixteen::<E>(&b[t * n + first..][..width]);
                            let (f, g) = (E::splat(units[0][t]), E::splat(units[1][t]));
                            x = [x0 * f * g, x1 * f * g];
                        }
                        split(x, &self.encoder.places, to, [place, share]);
                    }
                }
            }
        }
    }
}

/// Up to sixteen numbers, and zeros after them.
#[inline(always)]
fn sixteen<E: Eight>(from: &[f64]) -> [E; 2] {
    let mut part = [0.0; LANES];
    let all = match from.first_chunk() {
        Some(whole) => whole,
        None => {
            part[..from.len()].copy_from_slice(from);
            &part
        }
    };
    let halves = all.as_chunks::<8>().0;
    [E::load(&halves[0]), E::load(&halves[1])]
}

/// Writes integers as digits. The first digit goes to the line at `place`, and each of the others
/// `share` lines after the one before it.
#[inline(always)]
fn split<E: Eight>(mut x: [E; 2], places: &[f64], to: &mut [Line], [place, share]: [usize; 2]) {
    // The parts of a digit below the highest one get their sign.
    let flip = excess(share) & (u32::MAX >> 1);
    let mut at = place + places.len() * share;
    for &weight in places.iter().rev() {
        at -= share;
        // The sum is a multiple of the weight of the digit, and the rest is at most half of that.
        // Both differences are exact.
        let weight = E::splat(weight);
        for (x, to) in x.iter_mut().zip(to[at].0.as_chunks_mut::<8>().0) {
            let sum = *x + weight;
            *x = *x - (sum - weight);
            *to = sum.low_bits(flip);
        }
    }
}

/// Computes the residues of a tile of entries for all moduli.
struct Reduce<'a> {
    encoder: &'a Encoder<'a>,
    reductions: &'a [Reduction],
    /// The digits from [`Split`].
    digits: &'a [Line],
    /// The first tile for the first modulus. Lines without digits become zeros.
    to: &'a mut [Blank],
}

impl Job for Reduce<'_> {
    type Out = ();
    #[inline(always)]
    fn run<S: Sixteen>(self) {
        let digits = self.encoder.places.len();
        let weights = self.encoder.weights.chunks_exact(digits);
        let tiles = self.to.iter_mut().step_by(self.encoder.blocks.tiles);
        for ((reduction, weights), tile) in self.reductions.iter().zip(weights).zip(tiles) {
            let start = S::splat(reduction.start);
            let (inverse, round) = (S::splat(reduction.inverse), S::splat(reduction.round));
            let minus = S::splat(reduction.minus);
            let mut lines = tile.iter_mut();
            for (digits, line) in self.digits.chunks_exact(digits * S::SHARE).zip(&mut lines) {
                let mut sums = [start; 4];
                for (digits, &weight) in digits.chunks_exact(S::SHARE).zip(weights) {
                    let weight = S::splat(weight);
                    for (sum, digits) in sums.iter_mut().zip(digits) {
                        *sum = sum.dots(S::load(digits), weight);
                    }
                }
                let mut residues = start;
                for (place, &sum) in sums[..S::SHARE].iter().enumerate() {
                    let multiple = sum.scale(inverse, round);
                    residues = residues.put(place, sum.dots(multiple, minus));
                }
                let mut values = ZEROS;
                residues.store(&mut values);
                line.write(values);
            }
            for line in lines {
                line.write(ZEROS);
            }
        }
    }
}

// The sum of the largest residues of `A` and `B` with eight bits fits in 32 bits, together with a
// residue that it starts from.
const _: () = assert!(DEEP * 255 * 128 + 255 < 1 << 31);

/// Adds up the products of a block of inner indices for some rows of `A` and some groups of
/// columns of `B`.
struct Products<'a> {
    blocks: Blocks,
    /// Steps in this block.
    steps: usize,
    /// [`fold_power`] for each modulus.
    powers: &'a [u32],
    /// The residues of the rows for this block, and those of the columns.
    a: &'a [Blank],
    rows: usize,
    b: &'a [Blank],
    groups: usize,
    /// For each panel of rows, a tile for each modulus of each group.
    sums: &'a mut [Blank],
    /// Tiles from one panel to the next one.
    stride: usize,
    /// Whether the sums start with this block, which then fills their tiles.
    first: bool,
}

impl Job for Products<'_> {
    type Out = ();
    #[inline(always)]
    fn run<S: Sixteen>(mut self) {
        for h in 0..self.blocks.moduli {
            let mut group = 0;
            while group < self.groups {
                if S::MANY && self.groups - group >= 3 {
                    self.strip::<S, 3>(h, group, 0..self.rows);
                    group += 3;
                } else {
                    self.strip::<S, 1>(h, group, 0..self.rows);
                    group += 1;
                }
            }
        }
    }
}

/// The products for one modulus and some of the panels and groups.
#[cfg(all(feature = "std", target_arch = "x86_64", target_os = "linux"))]
struct Patch<'a, 'b> {
    of: &'a mut Products<'b>,
    h: usize,
    panels: Range<usize>,
    groups: Range<usize>,
}

#[cfg(all(feature = "std", target_arch = "x86_64", target_os = "linux"))]
impl Job for Patch<'_, '_> {
    type Out = ();
    #[inline(always)]
    fn run<S: Sixteen>(self) {
        let rows = self.panels.start * LANES..self.of.rows.min(self.panels.end * LANES);
        for group in self.groups {
            self.of.strip::<S, 1>(self.h, group, rows.clone());
        }
    }
}

impl Products<'_> {
    /// Adds the products of some rows with `C` groups of columns for one modulus. The rows start
    /// with a panel, and end with one or with the last row.
    #[inline(always)]
    fn strip<S: Sixteen, const C: usize>(&mut self, h: usize, group: usize, rows: Range<usize>) {
        let mut row = rows.start;
        while row < rows.end {
            let left = rows.end - row;
            if S::MANY && left >= 8 {
                self.tile::<S, 8, C>(h, group, row);
                row += 8;
            } else if left >= 4 {
                self.tile::<S, 4, C>(h, group, row);
                row += 4;
            } else {
                self.tile::<S, 1, C>(h, group, row);
                row += 1;
            }
        }
        if self.first && !row.is_multiple_of(LANES) {
            for group in group..group + C {
                let at = self.place(h, [row / LANES, group]);
                for line in &mut self.sums[at][row % LANES..] {
                    line.write(ZEROS);
                }
            }
        }
    }

    /// The place of the sums for a modulus, a panel and a group.
    #[inline(always)]
    fn place(&self, h: usize, [panel, group]: [usize; 2]) -> usize {
        panel * self.stride + group * self.blocks.moduli + h
    }

    #[inline(always)]
    fn tile<S: Sixteen, const R: usize, const C: usize>(
        &mut self,
        h: usize,
        group: usize,
        row: usize,
    ) {
        let (panel, row) = (row / LANES, row % LANES);
        let mut sums = [[S::splat(0); C]; R];
        if !self.first {
            for (c, group) in (group..group + C).enumerate() {
                let at = self.place(h, [panel, group]);
                for (sums, from) in sums.iter_mut().zip(&self.sums[at][row..]) {
                    // Safety: the first block has filled the tiles.
                    sums[c] = S::load(unsafe { from.assume_init_ref() });
                }
            }
        }
        // Safety: `Encoder::encode` has filled the tiles for all steps of this block.
        let residues = |of, i| unsafe { filled(self.blocks.part(of, [h, i], self.steps)) };
        let a = residues(self.a, panel);
        let mut b = [a; C];
        for (b, group) in b.iter_mut().zip(group..) {
            *b = residues(self.b, group);
        }
        for (t, a) in a.iter().enumerate() {
            let a = &a[row..][..R];
            for step in 0..(self.steps - t * LANES).min(LANES) {
                let mut y = [S::splat(0); C];
                for (y, b) in y.iter_mut().zip(b) {
                    *y = S::load(&b[t][step]);
                }
                for (sums, a) in sums.iter_mut().zip(a) {
                    let x = S::splat(a.0[step]);
                    for (sum, y) in sums.iter_mut().zip(y) {
                        *sum = sum.dots(x, y);
                    }
                }
            }
        }
        let power = S::splat(self.powers[h]);
        for (c, group) in (group..group + C).enumerate() {
            let at = self.place(h, [panel, group]);
            for (sums, to) in sums.iter().zip(&mut self.sums[at][row..]) {
                let mut values = ZEROS;
                sums[c].fold(power).store(&mut values);
                to.write(values);
            }
        }
    }

    /// The same for whole tiles, two panels and two groups at a time. Vector instructions do the
    /// work from the first product on for which the system has lost the tiles.
    #[cfg(all(feature = "std", target_arch = "x86_64", target_os = "linux"))]
    fn with_tiles(mut self, registers: &amx::Registers) {
        let panels = self.rows.div_ceil(LANES);
        let mut kept = true;
        for h in 0..self.blocks.moduli {
            for group in (0..self.groups).step_by(2) {
                for panel in (0..panels).step_by(2) {
                    let (i, j) = (
                        panel..panels.min(panel + 2),
                        group..self.groups.min(group + 2),
                    );
                    if i.len() == 2 && j.len() == 2 {
                        kept = kept && self.four_tiles(registers, h, [panel, group]);
                        if !kept {
                            self.with_vectors(h, i, j);
                        }
                        continue;
                    }
                    for panel in i {
                        for group in j.clone() {
                            kept = kept && self.one_tile(registers, h, [panel, group]);
                            if !kept {
                                self.with_vectors(h, panel..panel + 1, group..group + 1);
                            }
                        }
                    }
                }
            }
        }
    }

    #[cfg(all(feature = "std", target_arch = "x86_64", target_os = "linux"))]
    fn with_vectors(&mut self, h: usize, panels: Range<usize>, groups: Range<usize>) {
        Isa::Vnni.run(Patch {
            of: self,
            h,
            panels,
            groups,
        });
    }

    /// Whether the products of two panels and two groups are now in their sums.
    #[cfg(all(feature = "std", target_arch = "x86_64", target_os = "linux"))]
    fn four_tiles(&mut self, by: &amx::Registers, h: usize, [panel, group]: [usize; 2]) -> bool {
        // Safety: `Encoder::encode` has filled the tiles for all steps of this block.
        let residues = |of, i| unsafe { filled(self.blocks.part(of, [h, i], self.steps)) };
        let a = [panel, panel + 1].map(|i| residues(self.a, i));
        let b = [group, group + 1].map(|i| residues(self.b, i));
        let places =
            [(0, 0), (0, 1), (1, 0), (1, 1)].map(|(i, j)| self.place(h, [panel + i, group + j]));
        let sums = self.sums.get_disjoint_mut(places);
        sums.is_ok_and(|sums| by.add_four(a, b, sums, self.first))
    }

    /// Whether the products of a panel and a group are now in their sums.
    #[cfg(all(feature = "std", target_arch = "x86_64", target_os = "linux"))]
    fn one_tile(&mut self, by: &amx::Registers, h: usize, [panel, group]: [usize; 2]) -> bool {
        // Safety: as in `four_tiles`.
        let residues = |of, i| unsafe { filled(self.blocks.part(of, [h, i], self.steps)) };
        let (a, b) = (residues(self.a, panel), residues(self.b, group));
        let at = self.place(h, [panel, group]);
        by.add_one(a, b, &mut self.sums[at], self.first)
    }
}

/// `a b + c`. The sum of a product and another number, rounded once if the CPU has an instruction
/// for that, and otherwise twice.
#[inline(always)]
fn add_product<E: Eight, const FUSED: bool>(a: E, b: E, c: E) -> E {
    if FUSED { a.fma(b, c) } else { a * b + c }
}

/// `3/2 2^52`, which rounds a number of a small magnitude to an integer if it is added to it.
const ROUND_WIDE: f64 = (3_u64 << 51) as f64;

/// A divisor of integers in binary64.
#[derive(Clone, Copy)]
struct Divisor {
    inverse: f64,
    minus: f64,
}

impl Divisor {
    fn new(divisor: u32) -> Self {
        let wide = f64::from(divisor);
        Self {
            inverse: 1.0 / wide,
            minus: -wide,
        }
    }

    /// The residues of integers below `2^48` with the smallest possible magnitude, for a divisor
    /// below `2^17`.
    #[inline(always)]
    fn rest<E: Eight, const FUSED: bool>(self, x: E) -> E {
        // The rounded quotient is so close to the exact one that it has the same nearest integer,
        // unless that is a tie. The other products and sums are exact.
        let round = E::splat(ROUND_WIDE);
        let multiple = add_product::<E, FUSED>(x, E::splat(self.inverse), round) - round;
        add_product::<E, FUSED>(multiple, E::splat(self.minus), x)
    }
}

/// A factor for each modulus with the smallest possible magnitude, and the modulus.
fn factors(moduli: &Moduli<'_>, factor: impl Fn(u32) -> u32) -> Vec<(f64, Divisor)> {
    let list = moduli.moduli.iter().map(|&p| u32::from(p));
    let of = |p| (f64::from(centered(factor(p), p)), Divisor::new(p));
    list.map(of).collect()
}

/// Replaces sums by the residues of their products with a factor.
struct Shrink<'a, const FUSED: bool> {
    /// For each modulus, from [`factors`].
    factors: &'a [(f64, Divisor)],
    /// A tile for each modulus of each group.
    sums: &'a mut [Tile],
}

impl<const FUSED: bool> packed::Job for Shrink<'_, FUSED> {
    type Out = ();
    #[inline(always)]
    fn run<E: Eight>(self) {
        for sums in self.sums.chunks_exact_mut(self.factors.len()) {
            for (tile, &(factor, divisor)) in sums.iter_mut().zip(self.factors) {
                for line in tile {
                    for eight in line.0.as_chunks_mut::<8>().0 {
                        let x = E::from_i32_bits(eight) * E::splat(factor);
                        let x = divisor.rest::<E, FUSED>(x);
                        *eight = (x + E::splat(ROUND_WIDE)).low_bits(0);
                    }
                }
            }
        }
    }
}

fn shrink(factors: &[(f64, Divisor)], sums: &mut [Tile]) {
    if packed::fused() {
        packed::dispatch(Shrink::<true> { factors, sums });
    } else {
        packed::dispatch(Shrink::<false> { factors, sums });
    }
}

/// The contribution of the sums for `N` moduli to `Z / P`. With `d` for the product of these
/// moduli, it is `x / d` up to an integer, for an integer `x` that is not above `d / 2`.
struct Part<const N: usize> {
    /// `x` is the sum of the products with these numbers, up to a multiple of `d`.
    factors: [f64; N],
    divisor: Divisor,
    /// `1 / d` as a sum of three numbers. The first one is a multiple of `2^-48`, and the second
    /// one of `2^-82`. So the products with `x` have exact sums over all parts, and the last one is
    /// so small that rounding its sum hardly matters.
    reciprocal: [f64; 3],
}

impl<const N: usize> Part<N> {
    /// The inverse of `P / p` is a factor for each modulus `p`, and so is what the residues still
    /// need.
    fn new(moduli: &Moduli<'_>, factor: &impl Fn(u32) -> u32, list: [u16; N]) -> Self {
        let list = list.map(u32::from);
        let product: u32 = list.iter().product();
        let d = i64::from(product);
        let nearest = |x: i64| (2 * x + d).div_euclid(2 * d);
        let first = nearest(1 << 48);
        let rest = (1 << 48) - first * d;
        let second = nearest(rest << 34);
        let rest = (rest << 34) - second * d;
        Self {
            factors: list.map(|p| {
                let factor = moduli.cofactor(p) * factor(p) % p;
                f64::from(centered(factor * (product / p), product))
            }),
            divisor: Divisor::new(product),
            reciprocal: [
                first as f64 * power_of_two(-48),
                second as f64 * power_of_two(-82),
                rest as f64 / d as f64 * power_of_two(-82),
            ],
        }
    }

    /// `x` and `d` for one lane of the sums.
    fn exact(&self, sums: &[Tile; N], [row, lane]: [usize; 2]) -> (i64, u32) {
        let d = -self.divisor.minus as i64;
        let terms = sums.iter().zip(self.factors);
        let x: i64 = terms
            .map(|(tile, factor)| i64::from(tile[row].0[lane] as i32) * factor as i64)
            .sum();
        let x = x.rem_euclid(d);
        (if 2 * x > d { x - d } else { x }, d as u32)
    }
}

/// `Z / P` without its integer part as a sum of three numbers, and a number that is zero if all
/// residues are.
#[derive(Clone, Copy)]
struct Fraction<E>([E; 3], E);

impl<E: Eight> Fraction<E> {
    /// Adds the contributions of sums in the same line of the tile for each modulus, for eight
    /// outputs in each of the fractions. The first of these belongs to the eight lanes of `half`.
    #[inline(always)]
    fn add<const FUSED: bool, const N: usize, const H: usize>(
        all: &mut [Self; H],
        parts: &[Part<N>],
        sums: &[[Tile; N]],
        [row, half]: [usize; 2],
    ) {
        for (part, tiles) in parts.iter().zip(sums) {
            for (h, Self(fraction, any)) in all.iter_mut().enumerate() {
                let mut x = E::splat(0.0);
                for (tile, &factor) in tiles.iter().zip(&part.factors) {
                    let sums = E::from_i32_bits(&tile[row].0.as_chunks::<8>().0[half + h]);
                    x = add_product::<E, FUSED>(sums, E::splat(factor), x);
                }
                let x = part.divisor.rest::<E, FUSED>(x);
                for (sum, &reciprocal) in fraction.iter_mut().zip(&part.reciprocal) {
                    *sum = add_product::<E, FUSED>(x, E::splat(reciprocal), *sum);
                }
                *any = add_product::<E, FUSED>(x, x, *any);
            }
        }
    }
}

/// What turns the residues of integers `Z` into the outputs `Z 2^exponent`.
struct Rounding<'a> {
    /// Moduli of eight bits come in pairs, except for the last one of an odd number of them. Larger
    /// ones stand alone.
    pairs: Vec<Part<2>>,
    others: Vec<Part<1>>,
    moduli: &'a Moduli<'a>,
    exponent: i32,
    /// Two powers of two whose product is that of the exponent.
    unit: [f64; 2],
    /// `P` as a sum of two numbers, up to `2^-105 P`.
    product: [f64; 2],
    /// Whether the sum of two numbers is close enough to `Z` to tell which integer it is.
    whole: bool,
    /// The magnitudes of `Z` between these two give a normal number, and have a certain sign.
    range: [f64; 2],
}

/// Two numbers `x + y` that are close to `Z` differ from it by at most `2^-101 |x| + 2^-111 P`.
///
/// The terms of the last sum in a [`Fraction`] are at most `2^-68`, and there are no more than 27
/// of them. With two roundings for each one, its error is below `2^-112`. Every step after that has
/// a relative error of a few `2^-106`.
const NOISE: [f64; 2] = [1.0 / (1_u128 << 101) as f64, 1.0 / (1_u128 << 111) as f64];

impl<'a> Rounding<'a> {
    /// `factor` has what the residues for a modulus still need.
    fn new(moduli: &'a Moduli<'a>, exponent: i32, factor: impl Fn(u32) -> u32) -> Self {
        // The two highest parts of 53 bits.
        let bits = limbs8_bit_len(&moduli.product);
        let mut rest = moduli.product;
        let mut product = [0.0; 2];
        for (i, part) in product.iter_mut().enumerate() {
            let shift = bits.saturating_sub(53 * (i as u32 + 1));
            let (word, bit) = (shift as usize / 64, shift % 64);
            let two = u128::from(rest[word]) | u128::from(*rest.get(word + 1).unwrap_or(&0)) << 64;
            let digits = (two >> bit) as u64;
            *part = ldexp_f64(digits as f64, shift as i32);
            // What is above the shift belongs to this part.
            rest[word] &= (1_u64 << bit) - 1;
            rest[word + 1..].fill(0);
        }
        let (mut pairs, mut others) = moduli.moduli.as_chunks::<2>();
        if moduli.moduli.iter().any(|&p| p > 256) {
            (pairs, others) = (&[], moduli.moduli);
        }
        // An integer is zero or at least one, so that the limits of the exponent do not matter.
        let limited = exponent.clamp(-2044, 2046);
        let half = limited >> 1;
        Self {
            pairs: pairs
                .iter()
                .map(|&list| Part::new(moduli, &factor, list))
                .collect(),
            others: others
                .iter()
                .map(|&p| Part::new(moduli, &factor, [p]))
                .collect(),
            moduli,
            exponent,
            unit: [half, limited - half].map(power_of_two),
            product,
            whole: bits <= 100,
            range: [
                ldexp_f64(1.0, -1022 - exponent),
                product[0] * (0.5 - power_of_two(-20)),
            ],
        }
    }

    /// [`Fraction`] for eight outputs or for all sixteen. `sums` has a tile for each modulus.
    #[inline(always)]
    fn fractions<E: Eight, const FUSED: bool, const H: usize>(
        &self,
        sums: &[Tile],
        at: [usize; 2],
    ) -> [Fraction<E>; H] {
        let mut all = [Fraction([E::splat(0.0); 3], E::splat(0.0)); H];
        let (pairs, others) = sums.split_at(2 * self.pairs.len());
        Fraction::add::<FUSED, 2, H>(&mut all, &self.pairs, pairs.as_chunks().0, at);
        Fraction::add::<FUSED, 1, H>(&mut all, &self.others, others.as_chunks().0, at);
        all
    }

    /// Two numbers whose sum is as close to `Z` as [`NOISE`] says. The second one does not change
    /// the first one.
    #[inline(always)]
    fn near<E: Eight, const FUSED: bool>(&self, [a, b, c]: [E; 3]) -> [E; 2] {
        // Without its integer part, the first sum is still a multiple of 2^-48. That is a multiple
        // of the last place of the second one, which is below 2^-29. So the difference from the
        // rounded sum of both is exact.
        let round = E::splat(ROUND_WIDE);
        let a = a - ((a + round) - round);
        let sum = a + b;
        let rest = (b - (sum - a)) + c;
        let high = sum + rest;
        let low = rest - (high - sum);
        // Times P.
        let (p, q) = (E::splat(self.product[0]), E::splat(self.product[1]));
        let (x, error) = high.two_prod(p);
        let y = add_product::<E, FUSED>(low, p, add_product::<E, FUSED>(high, q, error));
        let high = x + y;
        [high, y - (high - x)]
    }

    /// Rounds the outputs for eight results of [`Rounding::near`], and tells whether there are any
    /// that these do not decide. Those are not numbers.
    #[inline(always)]
    fn round<E: Eight, const FUSED: bool>(&self, [high, low]: [E; 2], any: E) -> (E, bool) {
        let size = high.abs();
        let (x, y, error) = if self.whole {
            // The first part of the integer is a multiple of 2^49.
            let coarse = E::splat(ROUND_WIDE * power_of_two(49));
            let round = E::splat(ROUND_WIDE);
            let first = (high + coarse) - coarse;
            let rest = (high - first) + low;
            (first, (rest + round) - round, E::splat(0.0))
        } else {
            let [relative, absolute] = NOISE;
            let absolute = E::splat(absolute * self.product[0]);
            let error = add_product::<E, FUSED>(size, E::splat(relative), absolute);
            (high, low, error)
        };
        // The error is infinite outside of the range, and a zero has none.
        let infinite = E::splat(f64::INFINITY);
        let above = infinite.zero_where_below(size, self.range[1]);
        let below = infinite.zero_where_below(-size, -self.range[0]);
        let error = (error + above + below).zero_where_below(any, 0.5);
        // All numbers between these two round to the same one if they do.
        let (rounded, undecided) = (x + (y - error)).agree(x + (y + error));
        let (first, second) = (E::splat(self.unit[0]), E::splat(self.unit[1]));
        (rounded * first * second, undecided)
    }

    /// The output for the sum in one lane of a tile for each modulus, for every `Z`. Half of an
    /// even `P` is a positive `Z`.
    #[cold]
    fn exact(&self, sums: &[Tile], at: [usize; 2]) -> f64 {
        let (pairs, others) = sums.split_at(2 * self.pairs.len());
        let pairs = self.pairs.iter().zip(pairs.as_chunks().0);
        let others = self.others.iter().zip(others.as_chunks().0);
        let pairs = pairs.map(|(part, sums)| part.exact(sums, at));
        let others = others.map(|(part, sums)| part.exact(sums, at));
        // Up to a multiple of `P`, the difference of these sums is `Z`. The product is that of the
        // divisors so far.
        let mut sums = [[0; 8]; 2];
        let mut product = [1, 0, 0, 0, 0, 0, 0, 0];
        for (x, d) in pairs.chain(others) {
            sums = sums.map(|sum| limbs8_mul_u64(&sum, u64::from(d)));
            let sum = &mut sums[usize::from(x < 0)];
            limbs8_add_mul_u64(sum, &product, x.unsigned_abs(), 8);
            product = limbs8_mul_u64(&product, u64::from(d));
        }
        loop {
            let negative = limbs8_cmp(&sums[0], &sums[1]).is_lt();
            let mut magnitude = sums[usize::from(negative)];
            limbs8_sub_in_place(&mut magnitude, &sums[usize::from(!negative)], 8);
            let twice = limbs8_shl1(&magnitude).unwrap_or([u64::MAX; 8]);
            let order = limbs8_cmp(&twice, &product);
            if order.is_le() {
                return round_dyadic_limbs(&magnitude, self.exponent, negative && order.is_lt());
            }
            limbs8_add_mul_u64(&mut sums[usize::from(!negative)], &product, 1, 8);
        }
    }

    /// Rounds some rows of `n` outputs, of which the first `width` ones have sums. These are in a
    /// tile for each modulus of each group of columns.
    fn finish(&self, sums: &[Tile], out: &mut [f64], [n, width]: [usize; 2]) {
        if packed::fused() {
            packed::dispatch(Outputs::<true> {
                rounding: self,
                sums,
                out,
                n,
                width,
            });
        } else {
            packed::dispatch(Outputs::<false> {
                rounding: self,
                sums,
                out,
                n,
                width,
            });
        }
    }
}

/// The arguments of [`Rounding::finish`].
struct Outputs<'a, const FUSED: bool> {
    rounding: &'a Rounding<'a>,
    sums: &'a [Tile],
    out: &'a mut [f64],
    n: usize,
    width: usize,
}

impl<const FUSED: bool> packed::Job for Outputs<'_, FUSED> {
    type Out = ();
    #[inline(always)]
    fn run<E: Eight>(self) {
        let rounding = self.rounding;
        let zero = E::splat(0.0);
        let mut fractions = [[Fraction([zero; 3], zero); 2]; LANES];
        let groups = self.sums.chunks_exact(rounding.moduli.moduli.len());
        // The sums of a group are close together, so all of its rows have their turn at once. A
        // CPU has work for all of its pipelines only if it finds several rows in the same loop.
        for (sums, first) in groups.zip((0..self.width).step_by(LANES)) {
            let rows = self.out.len().div_ceil(self.n);
            for (row, fractions) in fractions.iter_mut().enumerate().take(rows) {
                // Sixteen outputs at once need the registers of AVX-512.
                *fractions = if E::REGISTERS >= 32 {
                    rounding.fractions::<E, FUSED, 2>(sums, [row, 0])
                } else {
                    let [first] = rounding.fractions::<E, FUSED, 1>(sums, [row, 0]);
                    let [second] = rounding.fractions::<E, FUSED, 1>(sums, [row, 1]);
                    [first, second]
                };
            }
            for (row, out) in self.out.chunks_mut(self.n).enumerate() {
                let end = self.width.min(out.len()).min(first + LANES);
                for (half, out) in out[first..end].chunks_mut(8).enumerate() {
                    let Fraction(parts, any) = fractions[row][half];
                    let near = rounding.near::<E, FUSED>(parts);
                    let (rounded, undecided) = rounding.round::<E, FUSED>(near, any);
                    let mut all = [0.0; 8];
                    rounded.store(&mut all);
                    if undecided {
                        for (lane, x) in all.iter_mut().enumerate() {
                            if x.is_nan() {
                                *x = rounding.exact(sums, [row, 8 * half + lane]);
                            }
                        }
                    }
                    match out.first_chunk_mut() {
                        Some(out) => *out = all,
                        None => out.copy_from_slice(&all[..out.len()]),
                    }
                }
            }
        }
    }
}

/// Expected nanoseconds on one core of a Ryzen 9 9950X for a call and for an inner index, and for
/// each modulus for an entry of an operand, for a product and for an output.
///
/// `scripts/fit_dispatch_prior.py` reads these numbers and repeats [`expected_ns`].
#[cfg(all(feature = "std", target_arch = "x86_64"))]
const VNNI_COSTS: [f64; 5] = [3e3, 10.0, 0.05, 0.0016, 0.15];
/// [`VNNI_COSTS`] for a CPU with products of whole tiles.
#[cfg(all(feature = "std", target_arch = "x86_64", target_os = "linux"))]
const AMX_COSTS: [f64; 5] = [3e3, 10.0, 0.07, 0.0007, 0.25];
/// [`VNNI_COSTS`] for a CPU with AVX2 alone.
#[cfg(all(feature = "std", target_arch = "x86_64"))]
const AVX2_COSTS: [f64; 5] = [3e3, 10.0, 0.15, 0.008, 0.3];
/// The same costs without vector instructions.
const PLAIN_COSTS: [f64; 5] = [3e3, 20.0, 1.0, 0.1, 2.0];

/// Nanoseconds that a product is expected to take on one core, with so many moduli of eight bits.
pub(super) fn expected_ns([m, k, n]: [usize; 3], moduli: usize) -> f64 {
    let isa = Isa::best();
    let [call, inner, entry, product, output] = match isa {
        Isa::Plain => PLAIN_COSTS,
        #[cfg(all(feature = "std", target_arch = "x86_64"))]
        Isa::Avx2 => AVX2_COSTS,
        #[cfg(all(feature = "std", target_arch = "x86_64"))]
        Isa::Avx512 | Isa::Vnni => VNNI_COSTS,
        #[cfg(all(feature = "std", target_arch = "x86_64", target_os = "linux"))]
        Isa::Amx => AMX_COSTS,
        #[cfg(all(feature = "std", target_arch = "aarch64", target_endian = "little"))]
        Isa::Dot | Isa::Matrix => PLAIN_COSTS,
    };
    // A tile has all lanes for each group of columns.
    let [m, k, n] = [m, k, n.next_multiple_of(LANES)].map(|size| size as f64);
    // Five moduli with thirteen bits stand for eight others.
    let moduli = moduli as f64 * if isa.share() == 2 { 0.62 } else { 1.0 };
    let each = entry * k * (m + n) + product * m * k * n + output * m * n;
    call + inner * k + moduli * each
}

/// Calls `finish` with the sums for a panel of rows of `A` and some columns of `B`, and with the
/// part of `out` for these rows. `out` has `each` elements for every output.
fn for_sums<T: Send>(
    (a, b): (&[f64], &[f64]),
    [k, n]: [usize; 2],
    encoder: &Encoder<'_>,
    (out, each): (&mut [T], usize),
    finish: impl Fn(&mut [Tile], Range<usize>, &mut [T]) + Sync,
) {
    let (blocks, isa, m) = (encoder.blocks, encoder.moduli.isa, a.len() / k);
    let (moduli, ones) = (blocks.moduli, factors(encoder.moduli, |_| 1));
    let ([least, most], together) = isa.part();
    // Blocks of inner indices in a range of `DEEP`, and groups of columns of `B`.
    let deep = k.min(DEEP).div_ceil(blocks.depth);
    let groups = n.div_ceil(LANES);
    let wide = MEMORY / (deep * blocks.each() * size_of::<Tile>());
    let wide = wide.max(1).next_multiple_of(together).min(groups);

    let mut of_b = blank(deep * wide * blocks.each());
    let (of_b, _) = of_b.as_chunks_mut::<LANES>();
    for first in (0..groups).step_by(wide) {
        let some = wide.min(groups - first);
        let ns = |m| expected_ns([m, k.min(DEEP), some * LANES], moduli);
        let threads = threads(ns(m));
        let rows = m.div_ceil(4 * threads).next_multiple_of(least).min(most);
        let panels = rows.div_ceil(LANES);
        // The sums of all rows if there is more than one range, and otherwise each thread has
        // those that it needs.
        let kept = if k > DEEP {
            m.div_ceil(rows) * panels * some * moduli
        } else {
            0
        };
        let mut kept = blank(kept);
        let (kept, _) = kept.as_chunks_mut::<LANES>();
        for start in (0..k).step_by(DEEP) {
            let inner = start..k.min(start + DEEP);
            let range = |block: usize| {
                let start = inner.start + block * blocks.depth;
                start..inner.end.min(start + blocks.depth)
            };
            let deep = inner.len().div_ceil(blocks.depth);
            for_rows(
                &mut of_b[..deep * some * blocks.each()],
                blocks.each(),
                ns(1),
                || encoder.digits(),
                |digits, i, to| {
                    let column = (first + i % some) * LANES;
                    let columns = [column, LANES.min(n - column)];
                    let entries = Entries::Columns(b, n, columns);
                    encoder.encode(entries, range(i / some), digits, to);
                },
            );

            let of_b = &of_b[..];
            let mut kept = kept.chunks_mut(panels * some * moduli);
            let mut parts: Vec<_> = out
                .chunks_mut(rows * n * each)
                .map(|out| (out, kept.next().unwrap_or_default()))
                .collect();
            let buffers = || {
                let sums = if k > DEEP {
                    0
                } else {
                    panels * together.min(some) * moduli
                };
                let of_a = blank(deep * panels * blocks.each());
                (encoder.digits(), of_a, blank(sums))
            };
            for_rows(
                &mut parts,
                1,
                ns(m),
                buffers,
                |(digits, of_a, sums), i, part| {
                    let (out, kept) = &mut part[0];
                    let (of_a, _) = of_a.as_chunks_mut::<LANES>();
                    let (sums, _) = sums.as_chunks_mut::<LANES>();
                    let a = &a[i * rows * k..];
                    let a = &a[..a.len().min(rows * k)];
                    for block in 0..deep {
                        let to = of_a[block * panels * blocks.each()..].chunks_mut(blocks.each());
                        for (rows, to) in a.chunks(LANES * k).zip(to) {
                            encoder.encode(Entries::Rows(rows, k), range(block), digits, to);
                        }
                    }
                    for left in (0..some).step_by(together) {
                        let groups = together.min(some - left);
                        let (sums, stride) = if k > DEEP {
                            (&mut kept[left * moduli..], some * moduli)
                        } else {
                            (&mut sums[..], groups * moduli)
                        };
                        for block in 0..deep {
                            isa.multiply(Products {
                                blocks,
                                steps: range(block).len().div_ceil(blocks.share),
                                powers: &encoder.powers,
                                a: &of_a[block * panels * blocks.each()..],
                                rows: a.len() / k,
                                b: &of_b[(block * some + left) * blocks.each()..],
                                groups,
                                sums: &mut *sums,
                                stride,
                                first: start == 0 && block == 0,
                            });
                        }
                        let column = (first + left) * LANES;
                        let columns = column..n.min(column + groups * LANES);
                        let panels = sums.chunks_mut(stride);
                        for (sums, out) in panels.zip(out.chunks_mut(LANES * n * each)) {
                            // Safety: the first of the blocks has filled the tiles.
                            let sums = unsafe { filled_mut(&mut sums[..groups * moduli]) };
                            if inner.end == k {
                                finish(sums, columns.clone(), out);
                            } else {
                                shrink(&ones, sums);
                            }
                        }
                    }
                },
            );
        }
    }
}

/// `A B` for `k` inner indices, with each output correctly rounded.
///
/// `spans` has the entries of `A` and those of `B` for each inner index, or nothing where one side
/// has only zeros. The products of all others are multiples of `2^exponent`. In this unit, twice
/// the magnitude of every output is below the product of the moduli.
pub(super) fn product(
    operands: (&[f64], &[f64]),
    [k, n]: [usize; 2],
    moduli: &Moduli<'_>,
    spans: &[Option<[Span; 2]>],
    exponent: i32,
    out: &mut [f64],
) {
    let encoder = Encoder::new(moduli, spans, exponent);
    let rounding = Rounding::new(moduli, exponent, |_| 1);
    let finish = |sums: &mut [Tile], columns: Range<usize>, out: &mut [f64]| {
        rounding.finish(sums, &mut out[columns.start..], [n, columns.len()]);
    };
    for_sums(operands, [k, n], &encoder, (out, 1), finish);
}

/// `2^exponent` modulo `p`, but 1 for 256.
///
/// The residue for an odd modulus is that of an output itself, and the one for 256 is that of the
/// output in units of `2^exponent`.
fn unit(exponent: i32, p: u32) -> u32 {
    if p == 256 {
        1
    } else {
        pow2_signed_mod(exponent, p)
    }
}

/// The residues of all outputs in `0..p`, with those for one modulus after those for the modulus
/// before it. [`unit`] says what they stand for. All products are multiples of `2^exponent`, and
/// they can have a larger unit in common.
pub(super) fn residues(
    operands: (&[f64], &[f64]),
    [k, n]: [usize; 2],
    moduli: &Moduli<'_>,
    spans: &[Option<[Span; 2]>],
    exponent: i32,
) -> Vec<u8> {
    let units = spans.iter().flatten().map(|[a, b]| a.bottom + b.bottom);
    let common = units.min().unwrap_or(exponent);
    let encoder = Encoder::new(moduli, spans, common);
    let factor = |p| match p {
        256 => pow2_signed_mod(common - exponent, p),
        _ => unit(common, p),
    };
    let factors = factors(moduli, factor);
    let (count, outputs) = (moduli.moduli.len(), operands.0.len() / k * n);
    // For each row, one modulus after the other.
    let mut all = vec![0; outputs * count];
    let finish = |sums: &mut [Tile], columns: Range<usize>, out: &mut [u8]| {
        shrink(&factors, sums);
        for (row, out) in out.chunks_mut(n * count).enumerate() {
            for ((h, out), &p) in out.chunks_mut(n).enumerate().zip(moduli.moduli) {
                let groups = out[columns.clone()].chunks_mut(LANES);
                for (out, sums) in groups.zip(sums.chunks_exact(count)) {
                    for (out, x) in out.iter_mut().zip(sums[h][row].0) {
                        // A negative number gets the modulus.
                        *out = x.wrapping_add((x as i32 >> 31) as u32 & u32::from(p)) as u8;
                    }
                }
            }
        }
    };
    for_sums(operands, [k, n], &encoder, (&mut all, count), finish);
    let mut bytes = Vec::with_capacity(all.len());
    for h in 0..count {
        for row in all.chunks_exact(n * count) {
            bytes.extend_from_slice(&row[h * n..][..n]);
        }
    }
    bytes
}

/// Rounds outputs from the result of [`residues`].
pub(super) fn outputs(moduli: &Moduli<'_>, residues: &[u8], exponent: i32, out: &mut [f64]) {
    /// Outputs that fill a tile for each modulus.
    const EACH: usize = LANES * LANES;
    let rounding = Rounding::new(moduli, exponent, |p| unit(-exponent, p));
    let (list, count) = (moduli.moduli.len(), out.len());
    let ns = (list * count) as f64;
    let tiles = || vec![[ZEROS; LANES]; list];
    for_rows(out, EACH, ns, tiles, |sums, at, out| {
        for (tile, residues) in sums.iter_mut().zip(residues.chunks_exact(count)) {
            let lanes = tile.iter_mut().flat_map(|line| &mut line.0);
            for (lane, &residue) in lanes.zip(&residues[at * EACH..]) {
                *lane = u32::from(residue);
            }
        }
        rounding.finish(sums, out, [LANES, LANES]);
    });
}

/// Multiplies one row of `A` with groups of sixteen columns of `B`. Here a lane belongs to a
/// column.
struct RowOfBytes<'a> {
    a: &'a [u8],
    /// The entries of `B` as [`Sixteen::dots_of_bytes`] needs them, with a part for each group of
    /// columns.
    b: &'a [Line],
    sums: &'a mut [Line],
}

impl Job for RowOfBytes<'_> {
    type Out = ();
    #[inline(always)]
    fn run<S: Sixteen>(self) {
        let lines = self.a.len().div_ceil(S::SHARE);
        for (sums, b) in self.sums.iter_mut().zip(self.b.chunks_exact(lines)) {
            let mut sum = S::splat(0);
            for (x, b) in self.a.chunks(S::SHARE).zip(b) {
                let mut all = 0;
                for (i, &x) in x.iter().enumerate() {
                    all |= u32::from(x) << (32 / S::SHARE * i);
                }
                sum = sum.dots_of_bytes(S::splat(all), S::load(b));
            }
            sum.store(sums);
        }
    }
}

/// `A B` for matrices of bytes with `k` inner indices.
pub(super) fn product_of_bytes(a: &[u8], b: &[u8], [k, n]: [usize; 2]) -> Vec<u64> {
    let mut out = vec![0; a.len() / k * n];
    let (isa, groups) = (Isa::best(), n.div_ceil(LANES));
    let (share, bits) = (isa.share(), 32 / isa.share());
    let less = if share == 4 && !UNSIGNED { 0 } else { 128 };
    for start in (0..k).step_by(DEEP) {
        let inner = start..k.min(start + DEEP);
        let lines = inner.len().div_ceil(share);
        let mut of_b = vec![ZEROS; groups * lines];
        for (t, row) in b.chunks_exact(n).skip(start).take(DEEP).enumerate() {
            for (g, row) in row.chunks(LANES).enumerate() {
                let line = &mut of_b[g * lines + t / share];
                for (lane, &y) in line.0.iter_mut().zip(row) {
                    let y = (i32::from(y) - less) as u32 & (u32::MAX >> (32 - bits));
                    *lane |= y << (bits * (t % share));
                }
            }
        }
        let of_b = &of_b[..];
        let ns = 0.05 * out.len() as f64 * inner.len() as f64;
        for_rows(
            &mut out,
            n,
            ns,
            || vec![ZEROS; groups],
            |sums, i, out| {
                let row = &a[i * k..][inner.clone()];
                isa.run(RowOfBytes {
                    a: row,
                    b: of_b,
                    sums: &mut *sums,
                });
                let taken = i64::from(less) * row.iter().map(|&x| i64::from(x)).sum::<i64>();
                for (out, sums) in out.chunks_mut(LANES).zip(sums) {
                    for (out, sum) in out.iter_mut().zip(sums.0) {
                        *out += (i64::from(sum as i32) + taken) as u64;
                    }
                }
            },
        );
    }
    out
}

#[cfg(test)]
mod tests {
    use super::super::{
        CENTERED_MODULI, ODD_LATTICE_MODULI, Tile as Plan, garner_centered, limbs8_add_u128_shl,
        select_output_lattice_moduli,
    };
    use super::*;
    use crate::cert::exact_dot_f64;
    use crate::exact::Statistics;

    fn random(mut state: u64) -> impl FnMut() -> u64 {
        move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state.wrapping_mul(0x2545_f491_4f6c_dd1d)
        }
    }

    /// Entries with exponent fields from `field` on, `fields` of them. One of `zeros` is a zero,
    /// and some have few significant bits.
    fn entries(
        len: usize,
        [field, fields, zeros]: [u64; 3],
        next: &mut impl FnMut() -> u64,
    ) -> Vec<f64> {
        let entry = |_| {
            let bits = next();
            let fraction = match next() % 4 {
                0 => 0,
                1 => bits << (12 + next() % 52) >> 12,
                _ => bits >> 12,
            };
            let magnitude = ((field + next() % fields) << 52) | fraction;
            if next().is_multiple_of(zeros) {
                0.0
            } else {
                f64::from_bits(magnitude | (bits << 63))
            }
        };
        (0..len).map(entry).collect()
    }

    /// Checks `A B` with every kind of vector, and the way over the residues of parts of it.
    fn assert_product((a, b): (&[f64], &[f64]), [m, k, n]: [usize; 3], low_byte: bool) {
        let statistics = Statistics::with((a, b), (k, n), false).unwrap();
        let tile = Plan::new((a, b), [m, k, n], &statistics);
        let moduli = select_output_lattice_moduli(&tile.plan, low_byte).unwrap();
        let exponent = tile.plan.lattice_exp;
        if moduli.is_empty() {
            assert_eq!(tile.plan.active_products, 0);
            return;
        }
        let mut want = Vec::new();
        for row in a.chunks_exact(k) {
            for j in 0..n {
                let column: Vec<f64> = b[j..].iter().step_by(n).copied().collect();
                want.push(exact_dot_f64(row, &column).to_bits());
            }
        }
        let bits = |out: &[f64]| out.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        let mut before = Vec::new();
        for isa in Isa::all() {
            let covering = Moduli::covering_on(isa, &tile.plan.bound_limbs, &moduli);
            let moduli = Moduli::on(isa, &moduli);
            let mut out = vec![0.0; m * n];
            for moduli in [&covering, &moduli] {
                out.fill(f64::NAN);
                product((a, b), [k, n], moduli, &tile.spans, exponent, &mut out);
                assert_eq!(bits(&out), want, "{isa:?} {m} {k} {n}");
            }

            let all = residues((a, b), [k, n], &moduli, &tile.spans, exponent);
            for (residues, &p) in all.chunks_exact(m * n).zip(moduli.moduli) {
                assert!(residues.iter().all(|&x| u16::from(x) < p));
            }
            assert!(before.is_empty() || before == all, "{isa:?} {m} {k} {n}");
            out.fill(f64::NAN);
            outputs(&moduli, &all, exponent, &mut out);
            assert_eq!(bits(&out), want, "{isa:?} {m} {k} {n}");
            before = all;
        }
    }

    /// The system loses the tiles of one product after the other: of whole and partial tiles, in
    /// the first block and in later ones, before and after the sums become residues.
    #[cfg(all(feature = "std", target_arch = "x86_64", target_os = "linux"))]
    #[test]
    fn vectors_take_over_from_lost_tiles() {
        if !amx::tests::losing(0, || Isa::all().any(|isa| isa == Isa::Amx)) {
            return;
        }
        let mut next = random(3);
        let [m, k, n] = [37, 1100, 40];
        let kind = [1010, 20, 9];
        let a = entries(m * k, kind, &mut next);
        let b = entries(k * n, kind, &mut next);
        let statistics = Statistics::with((&a, &b), (k, n), false).unwrap();
        let tile = Plan::new((&a, &b), [m, k, n], &statistics);
        let moduli = select_output_lattice_moduli(&tile.plan, true).unwrap();
        let on = |isa| {
            let moduli = Moduli::on(isa, &moduli);
            let mut out = vec![f64::NAN; m * n];
            let exponent = tile.plan.lattice_exp;
            product((&a, &b), [k, n], &moduli, &tile.spans, exponent, &mut out);
            out.iter().map(|x| x.to_bits()).collect::<Vec<_>>()
        };
        let want = on(Isa::Plain);
        for skip in (0..1000).step_by(13) {
            assert_eq!(amx::tests::losing(skip, || on(Isa::Amx)), want, "{skip}");
        }
    }

    #[test]
    fn products_match_exact_dots_with_every_vector() {
        let mut next = random(1);
        let shapes = [
            [1, 1, 1],
            [2, 3, 1],
            [3, 4, 5],
            [5, 9, 7],
            [4, 64, 6],
            [6, 65, 13],
            [7, 129, 9],
            [9, 31, 26],
            [33, 7, 55],
            [3, 513, 5],
            [2, 1100, 50],
        ];
        // Integers, narrow and wide ranges, subnormal numbers, and those next to the largest one.
        let kinds = [
            [1023, 1, 7],
            [1010, 20, 9],
            [980, 80, 3],
            [0, 4, 5],
            [0, 90, 4],
            [2000, 47, 6],
        ];
        for sizes in shapes {
            let [m, k, n] = sizes;
            for kind in kinds {
                let mut a = entries(m * k, kind, &mut next);
                let mut b = entries(k * n, kind, &mut next);
                for low_byte in [false, true] {
                    assert_product((&a, &b), sizes, low_byte);
                }
                // Most products cancel each other, or all of them do.
                for t in (1..k).step_by(2) {
                    for row in a.chunks_exact_mut(k) {
                        row[t] = row[t - 1];
                    }
                    let (above, below) = b.split_at_mut(t * n);
                    for (x, y) in above[(t - 1) * n..].iter().zip(below) {
                        *y = -x;
                    }
                }
                assert_product((&a, &b), sizes, false);
                if a[0] != 0.0 {
                    a[0] = f64::from_bits(a[0].to_bits() ^ 1);
                }
                assert_product((&a, &b), sizes, true);
            }
        }
    }

    /// The largest residues in every place, for more inner indices than one sum takes.
    #[test]
    fn sums_of_the_largest_residues_fit() {
        let bytes: Vec<u16> = CENTERED_MODULI.iter().map(|&p| p as u16).collect();
        for isa in Isa::all() {
            // Half of a modulus, or the numbers at both ends of its residues.
            let mut pairs = vec![
                (255.0, 128.0),
                (255.0, -128.0),
                (127.0, 127.0),
                (-1.0, 128.0),
            ];
            let mut list = &bytes[..];
            if isa.share() == 2 {
                list = &HALVES[..9];
                pairs.extend([(4448.0, 4448.0), (4448.0, -4448.0), (4447.0, 4447.0)]);
            }
            let moduli = Moduli::on(isa, list);
            for (x, y) in pairs {
                let k = 1 << 11;
                let (a, b) = (vec![x; k], vec![y; k]);
                let span = |x: f64| Span {
                    bottom: 0,
                    top: x.abs().log2().floor() as i32 - 52,
                };
                let spans = vec![Some([span(x), span(y)]); k];
                let mut out = [0.0];
                product((&a, &b), [k, 1], &moduli, &spans, 0, &mut out);
                assert_eq!(out[0], x * y * k as f64, "{isa:?} {x} {y}");
            }
        }
    }

    /// The magnitude of an integer, and whether it is negative.
    type Integer = (Limbs8, bool);

    fn residue((magnitude, negative): &Integer, p: u16) -> u32 {
        let p = u32::from(p);
        let rest = limbs8_div_u32(magnitude, p).1;
        if *negative { (p - rest) % p } else { rest }
    }

    /// A random magnitude with up to `bits` bits.
    fn below(bits: u32, next: &mut impl FnMut() -> u64) -> Limbs8 {
        let mut limbs = [0; 8];
        for (limb, i) in limbs.iter_mut().zip(0..) {
            let left = bits.saturating_sub(64 * i).min(64);
            *limb = next().checked_shr(64 - left).unwrap_or(0);
        }
        limbs
    }

    /// An integer with less than `bits` bits. Most of them are next to a tie, at distances around
    /// the error of [`Rounding::near`] for a product of the moduli with so many bits.
    fn next_to_tie(bits: u32, next: &mut impl FnMut() -> u64) -> Integer {
        let length = 1 + next() as u32 % (bits - 1);
        let negative = next().is_multiple_of(2);
        if length < 54 || next().is_multiple_of(8) {
            return (below(length, next), negative);
        }
        let error = length.saturating_sub(101).max(bits.saturating_sub(116));
        let bits = match next() % 4 {
            0 => next() as u32 % 3,
            _ => (error + next() as u32 % 8).saturating_sub(4),
        };
        let away = below(bits, next);
        let mut tie = [0; 8];
        let half = u128::from(next() >> 11 | 1 << 52) << 1 | 1;
        assert!(limbs8_add_u128_shl(&mut tie, half, length - 54));
        if next().is_multiple_of(2) || limbs8_cmp(&tie, &away).is_lt() {
            limbs8_add_mul_u64(&mut tie, &away, 1, 8);
        } else {
            limbs8_sub_in_place(&mut tie, &away, 8);
        }
        (tie, negative)
    }

    /// The integer with these residues times the inverses of `P / p`.
    fn from_scaled(moduli: &Moduli<'_>, scaled: impl Iterator<Item = u32>) -> Integer {
        let residues = moduli.moduli.iter().zip(scaled).map(|(&p, x)| {
            let p = u32::from(p);
            x % p * mod_inv_u32(moduli.cofactor(p), p) % p
        });
        let limbs = garner_centered(moduli.moduli, &residues.collect::<Vec<_>>(), 8);
        let negative = limbs[7] >> 63 != 0;
        let mut magnitude = [0; 8];
        limbs8_sub_in_place(&mut magnitude, &limbs, 8);
        (if negative { magnitude } else { limbs }, negative)
    }

    /// The results of [`Rounding::near`] and [`Rounding::round`] for the sums in a tile for each
    /// modulus.
    #[derive(Clone, Copy)]
    struct Steps<'a, const FUSED: bool>(&'a Rounding<'a>, &'a [Tile]);

    impl<const FUSED: bool> packed::Job for Steps<'_, FUSED> {
        type Out = Vec<[f64; 3]>;
        #[inline(always)]
        fn run<E: Eight>(self) -> Self::Out {
            let mut all = Vec::new();
            for at in 0..2 * LANES {
                let [Fraction(parts, any)] =
                    self.0.fractions::<E, FUSED, 1>(self.1, [at / 2, at % 2]);
                let near = self.0.near::<E, FUSED>(parts);
                let (rounded, undecided) = self.0.round::<E, FUSED>(near, any);
                let mut out = [[0.0; 8]; 3];
                near[0].store(&mut out[0]);
                near[1].store(&mut out[1]);
                rounded.store(&mut out[2]);
                assert_eq!(undecided, out[2].iter().any(|x| x.is_nan()));
                all.extend((0..8).map(|lane| [out[0][lane], out[1][lane], out[2][lane]]));
            }
            all
        }
    }

    /// Lists with few and with many moduli of both sizes.
    fn lists() -> Vec<Vec<u16>> {
        let mut lists = Vec::new();
        for count in [1, 2, 7, 12, 13, 15, 17, 29, 46] {
            lists.push(ODD_LATTICE_MODULI[..count].to_vec());
            let mut list = ODD_LATTICE_MODULI[..count].to_vec();
            list.push(256);
            lists.push(list);
        }
        for count in [1, 2, 7, 8, 9, 17, 25] {
            lists.push(HALVES[..count].to_vec());
        }
        lists
    }

    #[test]
    fn numbers_next_to_ties_round_correctly_or_not_at_all() {
        /// Numbers of that kind in a tile. The residues of the others are the largest ones, or
        /// random.
        const NEXT_TO_TIES: usize = 200;
        const LARGEST: usize = 210;
        let mut next = random(2);
        for list in lists() {
            let moduli = Moduli::on(Isa::Plain, &list);
            let bits = limbs8_bit_len(&moduli.product);
            let product = round_dyadic_limbs(&moduli.product, 0, false);
            let mut undecided = 0;
            for turn in 0..8 {
                let exponent = match turn {
                    0 => -1074 - (next() % 300) as i32,
                    1 => 1023 - (next() % 300) as i32,
                    _ => (next() % 200) as i32 - 100,
                };
                let (mut numbers, mut tiles) = (Vec::new(), vec![[ZEROS; LANES]; list.len()]);
                for at in 0..LANES * LANES {
                    let number = if at < NEXT_TO_TIES {
                        // Twice the magnitude has to be below the product.
                        let fits = |(magnitude, _): &Integer| {
                            let twice = limbs8_shl1(magnitude).unwrap();
                            limbs8_cmp(&twice, &moduli.product).is_lt()
                        };
                        let mut numbers = core::iter::repeat_with(|| next_to_tie(bits, &mut next));
                        numbers.find(fits).unwrap()
                    } else if at < LARGEST {
                        from_scaled(&moduli, list.iter().map(|&p| u32::from(p) / 2))
                    } else {
                        from_scaled(&moduli, list.iter().map(|_| next() as u32))
                    };
                    for (tile, &p) in tiles.iter_mut().zip(&list) {
                        // The sums are any numbers with these residues.
                        let away = (next() % (1 << 17)) as i64 - (1 << 16);
                        let sum = i64::from(residue(&number, p)) + away * i64::from(p);
                        tile[at / LANES].0[at % LANES] = sum as u32;
                    }
                    numbers.push(number);
                }

                let rounding = Rounding::new(&moduli, exponent, |_| 1);
                let tiles = &tiles[..];
                let fused = packed::testing::on_every_isa(Steps::<true>(&rounding, tiles));
                let separate = packed::testing::on_every_isa(Steps::<false>(&rounding, tiles));
                for (isa, steps) in fused.into_iter().chain(separate) {
                    for (at, [x, y, rounded]) in steps.into_iter().enumerate() {
                        let (magnitude, negative) = &numbers[at];
                        let zero = limbs8_bit_len(magnitude) == 0;
                        let size = round_dyadic_limbs(magnitude, 0, false);
                        let in_range = size < 0.4999 * product;
                        if in_range {
                            // The difference from the integer, whose parts have 32 bits.
                            let sign = if *negative { 1.0 } else { -1.0 };
                            let mut terms = vec![x, y];
                            for (&limb, e) in magnitude.iter().zip((0..).step_by(64)) {
                                let [low, high] = [limb & 0xffff_ffff, limb >> 32];
                                terms.push(sign * ldexp_f64(low as f64, e));
                                terms.push(sign * ldexp_f64(high as f64, e + 32));
                            }
                            let error = exact_dot_f64(&terms, &vec![1.0; terms.len()]).abs();
                            let limit = NOISE[0] * size + NOISE[1] * product;
                            assert!(error <= limit / 2.0, "{isa} {magnitude:x?} {error} {limit}");
                        }
                        if rounded.is_nan() {
                            undecided += 1;
                            // The sum tells which integer it is if it is close enough to all of
                            // them. Otherwise it decides all but a few numbers.
                            let usual = rounding.whole || at >= NEXT_TO_TIES;
                            let normal = size * ldexp_f64(1.0, exponent) > f64::MIN_POSITIVE;
                            let decided = zero || usual && normal && in_range;
                            assert!(!decided, "{isa} {magnitude:x?}");
                        } else {
                            let want = round_dyadic_limbs(magnitude, exponent, *negative && !zero);
                            assert_eq!(rounded.to_bits(), want.to_bits(), "{isa} {magnitude:x?}");
                        }
                    }
                }
            }
            assert!(bits < 120 || undecided > 100, "{undecided} for {list:?}");
        }
    }

    /// Computes the residues for all integers from `first` on that a sum of digits can be.
    struct Residues<'a> {
        reduction: &'a Reduction,
        first: i32,
        to: &'a mut [Line],
    }

    impl Job for Residues<'_> {
        type Out = ();
        #[inline(always)]
        fn run<S: Sixteen>(self) {
            let Reduction {
                start,
                inverse,
                round,
                minus,
            } = *self.reduction;
            for (line, at) in self.to.iter_mut().zip(0..) {
                for (lane, x) in line.0.iter_mut().zip(self.first + 16 * at..) {
                    *lane = start.wrapping_add(x as u32);
                }
                let sum = S::load(line);
                let multiple = sum.scale(S::splat(inverse), S::splat(round));
                sum.dots(multiple, S::splat(minus)).store(line);
            }
        }
    }

    #[test]
    fn every_sum_of_digits_gives_a_small_residue() {
        const COUNT: i32 = 64;
        for isa in Isa::all() {
            let bytes = isa.share() == 4;
            let unsigned = bytes && UNSIGNED;
            let halves = HALVES.iter().filter(|_| !bytes);
            for &p in ODD_LATTICE_MODULI.iter().chain(&[256]).chain(halves) {
                let p = i32::from(p);
                // Nothing is to spare for the largest odd number with eight bits, so all sums have
                // their turn. For the others, some between so many multiples have.
                let whole = bytes && p == 255;
                let digits = if whole { 11 } else { 3 };
                // Four parts of a digit with or without a sign, or two parts with one.
                let one = if bytes {
                    4 * 255 * 128
                } else {
                    ((1 << 14) + (1 << 15)) * (p / 2)
                };
                let limit = digits * one;
                let step = if whole {
                    COUNT
                } else {
                    p * (limit / p / 300).max(1)
                };
                for first in [true, false] {
                    let reduction = Reduction::new(p as u32, isa.share(), digits as usize, first);
                    // The digits are larger than they should be if they have no sign.
                    let excess = |i| pow2_signed_mod(DIGIT as i32 * i, p as u32) as i32;
                    let excess = if unsigned {
                        (1..=digits).map(excess).sum()
                    } else {
                        0
                    };
                    // Where the nearest multiple changes.
                    let half = if first && unsigned { 0 } else { p / 2 };
                    let mut lines = [ZEROS; COUNT as usize / LANES];
                    for at in (-limit..limit - COUNT).step_by(step as usize) {
                        let near = (excess + half - at).rem_euclid(p) - COUNT / 2;
                        let near = if whole { 0 } else { near };
                        let start = (at + near).clamp(-limit, limit - COUNT);
                        isa.run(Residues {
                            reduction: &reduction,
                            first: start,
                            to: &mut lines,
                        });
                        let lanes = lines.iter().flat_map(|line| line.0);
                        for (lane, sum) in lanes.zip(start..) {
                            let (x, largest) = match (bytes, first && unsigned) {
                                (true, true) => (i32::from(lane as u8), 255),
                                (true, false) => (i32::from(lane as i8), 128),
                                _ => (i32::from(lane as i16), p / 2 + p / 75 + 1),
                            };
                            assert!((x - sum + excess) % p == 0, "{isa:?} {p} {sum} {x}");
                            assert!(x.abs() <= largest, "{isa:?} {p} {sum} {x}");
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn moduli_have_no_common_factor() {
        for (i, &p) in HALVES.iter().enumerate() {
            for &q in &HALVES[..i] {
                let (mut a, mut b) = (p, q);
                while b != 0 {
                    (a, b) = (b, a % b);
                }
                assert_eq!(a, 1, "{p} {q}");
            }
        }
    }

    #[test]
    fn numbers_come_back_from_their_residues() {
        let mut next = random(3);
        for count in [1, 3, 16, 33, 46] {
            for low_byte in [false, true] {
                let mut list = ODD_LATTICE_MODULI[..count].to_vec();
                list.extend(low_byte.then_some(256));
                for isa in Isa::all() {
                    let moduli = Moduli::on(isa, &list);
                    // Numbers up to half of the product, of every length.
                    let limit = limbs8_bit_len(&moduli.product) - 1;
                    let mut numbers = Vec::new();
                    for _ in 0..300 {
                        let mut z = [0; 8].map(|_: u64| next());
                        if next().is_multiple_of(2) {
                            // A tie, or a number next to it.
                            z = [0; 8];
                            let length = 1 + (next() % u64::from(limit)) as u32;
                            let half = u128::from(next() >> 11 | 1 << 52) << 1 | 1;
                            let shift = length.saturating_sub(54);
                            assert!(limbs8_add_u128_shl(&mut z, half, shift));
                            z[0] = z[0].wrapping_add(next() % 3).wrapping_sub(1);
                        }
                        let length = (next() % u64::from(limit)) as u32;
                        while limbs8_bit_len(&z) >= length.max(1) {
                            z = limbs8_div_u32(&z, 2).0;
                        }
                        numbers.push((z, next().is_multiple_of(2)));
                    }
                    let exponent = (next() % 200) as i32 - 100;
                    let mut residues = Vec::new();
                    for &p in &list {
                        let p = u32::from(p);
                        residues.extend(numbers.iter().map(|&(z, negative)| {
                            let rest = limbs8_div_u32(&z, p).1 * unit(exponent, p) % p;
                            (if negative { (p - rest) % p } else { rest }) as u8
                        }));
                    }
                    let mut out = vec![f64::NAN; numbers.len()];
                    outputs(&moduli, &residues, exponent, &mut out);
                    for ((z, negative), out) in numbers.iter().zip(out) {
                        let zero = limbs8_bit_len(z) == 0;
                        let want = round_dyadic_limbs(z, exponent, *negative && !zero);
                        assert_eq!(out.to_bits(), want.to_bits(), "{isa:?} {z:x?}");
                    }
                }
            }
        }
    }

    #[test]
    fn lists_of_moduli_must_suit() {
        for good in [
            &[256_u16, 255][..],
            &[3],
            &[256],
            &[9, 5, 7, 256],
            &ODD_LATTICE_MODULI,
        ] {
            assert!(Moduli::checked(good).is_some(), "{good:?}");
        }
        for bad in [
            &[0_u16][..],
            &[1],
            &[2],
            &[128],
            &[257],
            &[255, 51],
            &[7, 7],
            &[256, 256],
        ] {
            assert!(Moduli::checked(bad).is_none(), "{bad:?}");
        }
    }

    #[test]
    fn products_of_bytes_are_exact() {
        let mut next = random(4);
        for [m, k, n] in [
            [1, 1, 1],
            [3, 5, 17],
            [2, 64, 16],
            [5, 131, 33],
            [2, 1030, 3],
        ] {
            for largest in [false, true] {
                let mut bytes = |len: usize| -> Vec<u8> {
                    let byte = |_| if largest { 255 } else { next() as u8 };
                    (0..len).map(byte).collect()
                };
                let (a, b) = (bytes(m * k), bytes(k * n));
                let out = product_of_bytes(&a, &b, [k, n]);
                for (at, &out) in out.iter().enumerate() {
                    let row = &a[at / n * k..][..k];
                    let column = b[at % n..].iter().step_by(n);
                    let products = row.iter().zip(column);
                    let want: u64 = products.map(|(&x, &y)| u64::from(x) * u64::from(y)).sum();
                    assert_eq!(out, want, "{m} {k} {n}");
                }
            }
        }
    }
}
