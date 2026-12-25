// MIT License
// Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>

//! Products of binary64 matrices modulo many small numbers at the same time.
//!
//! In units of a power of two for each inner index, all entries are integers, and so is every
//! output `Z` in units of `2^E`. One vector holds the residues of an entry for sixteen moduli, next
//! to those of the inner indices that follow. A CPU with instructions for neural networks then
//! needs one of them for the products of four entries with four others, modulo sixteen numbers.
//!
//! The product `P` of all moduli is larger than `2 |Z|`. So the residues give `Z / P` without its
//! integer part, as a fraction of 128 bits with a bound for its error. That nearly always decides
//! how `Z` rounds. If it does not, limbs add up the integer itself.

use super::{
    Limbs8, limbs8_add_mul_u64, limbs8_bit_len, limbs8_cmp, limbs8_div_u32, limbs8_mul_u64,
    limbs8_shl1, limbs8_sub_in_place, mod_inv_u32, pow2_signed_mod,
};
use crate::cert::round_dyadic_limbs;
use crate::shared::{for_rows, threads};
use alloc::{vec, vec::Vec};
use core::ops::Range;

#[cfg(all(feature = "std", target_arch = "aarch64", target_endian = "little"))]
mod arm;

/// Moduli in one vector.
const LANES: usize = 16;
/// The largest number of vectors for all moduli. No more than 54 numbers up to 256 are without a
/// common factor.
const GROUPS: usize = 4;
/// Inner indices whose residues are computed together.
const STEP: usize = 4;
/// Entries that become integers together.
const PART: usize = 64;
/// Inner indices in a block. The residues of a few rows and columns fit into the first level
/// cache.
const DEPTH: usize = 128;
/// Inner indices after which the sums become residues again. This limits the sums and the memory.
/// The unit tests come across every limit with small operands.
const DEEP: usize = if cfg!(test) { 512 } else { 1 << 14 };
/// The largest number of rows of `A` that a thread takes at once.
const ROWS: usize = 32;
/// Columns of `B` that fit into the second level cache together with their sums.
const COLUMNS: usize = if cfg!(test) { 24 } else { 120 };
/// Bytes for the residues of `B` that exist at the same time, unless twice [`COLUMNS`] need more.
/// They take several times the space of the entries.
const MEMORY: usize = if cfg!(test) { 1 << 12 } else { 1 << 26 };

/// Sixteen lanes of 32 bits in memory.
#[derive(Clone, Copy)]
#[repr(C, align(64))]
struct Line([u32; LANES]);

const ZEROS: Line = Line([0; LANES]);

/// Residues in `0..p` for the moduli of one vector.
type Residues = [u8; LANES];

/// Sixteen lanes of 32 bits, one for each modulus.
trait Sixteen: Copy {
    /// How many residues share a lane. Each of them has `32 / SHARE` bits.
    const SHARE: usize;
    /// Whether both factors of [`Sixteen::dots`] are signed bytes.
    const SIGNED: bool = false;
    /// Whether tiles take rows, columns and lines in pairs, after [`Sixteen::transpose`].
    const PAIRS: bool = false;
    fn splat(x: u32) -> Self;
    fn load(from: &Line) -> Self;
    fn store(self, to: &mut Line);
    fn and(self, b: Self) -> Self;
    fn or(self, b: Self) -> Self;
    fn xor(self, b: Self) -> Self;
    fn add(self, b: Self) -> Self;
    fn shl(self, bits: u32) -> Self;
    /// Adds the products of the numbers that share a lane. They are signed, but those of `x` are
    /// not if they have eight bits and [`Sixteen::SIGNED`] is not set.
    fn dots(self, x: Self, y: Self) -> Self;
    /// The same for the bytes of two matrices, less 128 in `y` unless [`Sixteen::SIGNED`] is set.
    #[inline(always)]
    fn dots_of_bytes(self, x: Self, y: Self) -> Self {
        self.dots(x, y)
    }
    /// The sum of two products of signed numbers with 16 bits.
    fn halves(self, y: Self) -> Self;
    /// Subtracts a multiple of `p` from integers up to `(2^16 - 2) p`. The rest has the smallest
    /// possible magnitude if they are below `2^18`, and otherwise a second step finds that one.
    /// `inverse` is `1 / p`, and both are binary32 numbers.
    fn nearest(self, p: Self, inverse: Self) -> Self;
    /// The residues of the first factor for [`Sixteen::dots`]. With eight bits and no signs, they
    /// are between 0 and `p`, and only 256 is not among them. The lanes must be below `2^18` for
    /// these.
    fn first(self, p: Self, inverse: Self) -> Self;
    /// The lower bits of the first [`Sixteen::SHARE`] vectors, side by side in each lane.
    #[inline(always)]
    fn join(parts: [Self; STEP]) -> Self {
        let each = 32 / Self::SHARE as u32;
        let mask = Self::splat(u32::MAX >> (32 - each));
        let mut all = Self::splat(0);
        for (i, part) in parts.into_iter().take(Self::SHARE).enumerate() {
            all = all.or(part.and(mask).shl(each * i as u32));
        }
        all
    }
    /// The numbers in all lanes, as many side by side as share a lane.
    fn share(self) -> [u32; LANES / 2];
    /// Exchanges lane `l` of quarter `q` in line `i` with lane `i` of this quarter in line `l`.
    #[inline(always)]
    fn transpose(_: [&mut Line; 4]) {}
    /// Adds the products of all rows `a` and columns `b`, which have the same number of lines, to
    /// the sums at `places`. No lane from `moduli` on has a modulus.
    #[inline(always)]
    fn tile<const R: usize, const C: usize>(
        sums: &mut [Line],
        places: &[[usize; C]; R],
        (a, b): (&[&[Line]; R], &[&[Line]; C]),
        _moduli: usize,
    ) {
        let mut now = [[Self::splat(0); C]; R];
        for (now, places) in now.iter_mut().zip(places) {
            for (now, &at) in now.iter_mut().zip(places) {
                *now = Self::load(&sums[at]);
            }
        }
        for line in 0..a[0].len() {
            for (c, b) in b.iter().enumerate() {
                let b = Self::load(&b[line]);
                for (now, a) in now.iter_mut().zip(a) {
                    now[c] = now[c].dots(Self::load(&a[line]), b);
                }
            }
        }
        for (now, places) in now.iter().zip(places) {
            for (now, &at) in now.iter().zip(places) {
                now.store(&mut sums[at]);
            }
        }
    }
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
    Vnni,
    #[cfg(all(feature = "std", target_arch = "aarch64", target_endian = "little"))]
    Dot,
    #[cfg(all(feature = "std", target_arch = "aarch64", target_endian = "little"))]
    Matrix,
}

/// What the order of the residues in memory depends on.
#[derive(Clone, Copy)]
struct Form {
    /// [`Sixteen::SHARE`].
    share: usize,
    /// [`Sixteen::SIGNED`].
    signed: bool,
    /// [`Sixteen::PAIRS`].
    pairs: bool,
}

impl Form {
    const fn of<S: Sixteen>() -> Self {
        Self {
            share: S::SHARE,
            signed: S::SIGNED,
            pairs: S::PAIRS,
        }
    }

    /// Rows or columns in whole tiles, so that the last one may have no meaning.
    #[inline(always)]
    const fn whole(self, count: usize) -> usize {
        if self.pairs {
            count.next_multiple_of(2)
        } else {
            count
        }
    }

    /// Inner indices in the lines that a tile takes at once.
    #[inline(always)]
    const fn step(self) -> usize {
        if self.pairs { 2 * STEP } else { STEP }
    }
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
        let vectors = [None; 2];
        #[cfg(all(feature = "std", target_arch = "aarch64", target_endian = "little"))]
        let vectors = {
            use std::arch::is_aarch64_feature_detected as has;
            let dot = has!("dotprod");
            [
                dot.then_some(Self::Dot),
                (dot && has!("i8mm")).then_some(Self::Matrix),
            ]
        };
        #[cfg(all(feature = "std", target_arch = "x86_64"))]
        let vectors = {
            use std::is_x86_feature_detected as has;
            let vnni = has!("avx512f") && has!("avx512bw") && has!("avx512vnni");
            [
                has!("avx2").then_some(Self::Avx2),
                vnni.then_some(Self::Vnni),
            ]
        };
        [Some(Self::Plain)].into_iter().chain(vectors).flatten()
    }

    fn best() -> Self {
        Self::all().next_back().unwrap_or(Self::Plain)
    }

    fn form(self) -> Form {
        match self {
            Self::Plain => Form::of::<Words>(),
            #[cfg(all(feature = "std", target_arch = "x86_64"))]
            Self::Avx2 => Form::of::<x86::Pairs>(),
            #[cfg(all(feature = "std", target_arch = "x86_64"))]
            Self::Vnni => Form::of::<x86::Bytes>(),
            #[cfg(all(feature = "std", target_arch = "aarch64", target_endian = "little"))]
            Self::Dot => Form::of::<arm::Bytes<false>>(),
            #[cfg(all(feature = "std", target_arch = "aarch64", target_endian = "little"))]
            Self::Matrix => Form::of::<arm::Bytes<true>>(),
        }
    }

    fn run<J: Job>(self, job: J) -> J::Out {
        match self {
            Self::Plain => job.run::<Words>(),
            // Safety: only `all` makes these values, after it has checked the CPU.
            #[cfg(all(feature = "std", target_arch = "x86_64"))]
            Self::Avx2 => unsafe { x86::run_avx2(job) },
            #[cfg(all(feature = "std", target_arch = "x86_64"))]
            Self::Vnni => unsafe { x86::run_vnni(job) },
            #[cfg(all(feature = "std", target_arch = "aarch64", target_endian = "little"))]
            Self::Dot => unsafe { arm::run_dot(job) },
            #[cfg(all(feature = "std", target_arch = "aarch64", target_endian = "little"))]
            Self::Matrix => unsafe { arm::run_matrix(job) },
        }
    }
}

/// Two residues of 16 bits in each lane, on plain numbers.
#[derive(Clone, Copy)]
struct Words([u32; LANES]);

/// Added to a binary32 number of a small magnitude, this rounds it to an integer, which is then in
/// the lowest bits.
const ROUND: f32 = 1.5 * (1 << 23) as f32;

impl Words {
    #[inline(always)]
    fn map(mut self, b: Self, f: impl Fn(u32, u32) -> u32) -> Self {
        for (a, b) in self.0.iter_mut().zip(b.0) {
            *a = f(*a, b);
        }
        self
    }
}

impl Sixteen for Words {
    const SHARE: usize = 2;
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
    fn and(self, b: Self) -> Self {
        self.map(b, |a, b| a & b)
    }
    #[inline(always)]
    fn or(self, b: Self) -> Self {
        self.map(b, |a, b| a | b)
    }
    #[inline(always)]
    fn xor(self, b: Self) -> Self {
        self.map(b, |a, b| a ^ b)
    }
    #[inline(always)]
    fn add(self, b: Self) -> Self {
        self.map(b, u32::wrapping_add)
    }
    #[inline(always)]
    fn shl(self, bits: u32) -> Self {
        self.map(self, |a, _| a << bits)
    }
    #[inline(always)]
    fn dots(self, x: Self, y: Self) -> Self {
        self.add(x.halves(y))
    }
    #[inline(always)]
    fn halves(self, y: Self) -> Self {
        let product = |x: u32, y: u32| i32::from(x as i16) * i32::from(y as i16);
        self.map(y, |x, y| {
            product(x, y).wrapping_add(product(x >> 16, y >> 16)) as u32
        })
    }
    #[inline(always)]
    fn nearest(mut self, p: Self, inverse: Self) -> Self {
        for ((x, p), inverse) in self.0.iter_mut().zip(p.0).zip(inverse.0) {
            let (p, inverse) = (f32::from_bits(p), f32::from_bits(inverse));
            let number = *x as i32 as f32;
            let multiple = (number * inverse + ROUND) - ROUND;
            // These steps are exact, since all numbers are integers up to `2^24`.
            let rest = number - multiple * p;
            *x = (rest + ROUND).to_bits().wrapping_sub(ROUND.to_bits());
        }
        self
    }
    #[inline(always)]
    fn first(self, p: Self, inverse: Self) -> Self {
        self.nearest(p, inverse)
    }
    #[inline(always)]
    fn share(self) -> [u32; LANES / 2] {
        let mut pairs = [0; LANES / 2];
        for (pair, two) in pairs.iter_mut().zip(self.0.as_chunks::<2>().0) {
            *pair = (two[0] & 0xffff) | (two[1] << 16);
        }
        pairs
    }
}

#[cfg(all(feature = "std", target_arch = "x86_64"))]
mod x86 {
    use super::{Job, LANES, Line, Sixteen};
    use core::arch::x86_64::*;

    // Safety of the intrinsics in this module: only the two functions at the end create vectors,
    // and their callers check the CPU. Loads and stores go through references to a whole line.

    const NEAREST: i32 = _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC;
    const DOWN: i32 = _MM_FROUND_TO_NEG_INF | _MM_FROUND_NO_EXC;

    /// Two residues of 16 bits in each lane. The first register has the first eight lanes.
    #[derive(Clone, Copy)]
    pub(super) struct Pairs(__m256i, __m256i);

    macro_rules! in_both {
        ($($name:ident $intrinsic:ident),*) => {
            $(#[inline(always)]
            fn $name(self, b: Self) -> Self {
                Self(
                    unsafe { $intrinsic(self.0, b.0) },
                    unsafe { $intrinsic(self.1, b.1) },
                )
            })*
        };
    }

    #[inline(always)]
    fn nearest_eight(x: __m256i, p: __m256i, inverse: __m256i) -> __m256i {
        unsafe {
            let (p, inverse) = (_mm256_castsi256_ps(p), _mm256_castsi256_ps(inverse));
            let x = _mm256_cvtepi32_ps(x);
            let multiple = _mm256_round_ps::<NEAREST>(_mm256_mul_ps(x, inverse));
            _mm256_cvtps_epi32(_mm256_sub_ps(x, _mm256_mul_ps(multiple, p)))
        }
    }

    impl Sixteen for Pairs {
        const SHARE: usize = 2;
        in_both!(and _mm256_and_si256, or _mm256_or_si256, xor _mm256_xor_si256,
            add _mm256_add_epi32, halves _mm256_madd_epi16);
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
        fn shl(self, bits: u32) -> Self {
            unsafe {
                let bits = _mm256_set1_epi32(bits as i32);
                Self(
                    _mm256_sllv_epi32(self.0, bits),
                    _mm256_sllv_epi32(self.1, bits),
                )
            }
        }
        #[inline(always)]
        fn dots(self, x: Self, y: Self) -> Self {
            self.add(x.halves(y))
        }
        #[inline(always)]
        fn nearest(self, p: Self, inverse: Self) -> Self {
            Self(
                nearest_eight(self.0, p.0, inverse.0),
                nearest_eight(self.1, p.1, inverse.1),
            )
        }
        #[inline(always)]
        fn first(self, p: Self, inverse: Self) -> Self {
            self.nearest(p, inverse)
        }
        #[inline(always)]
        fn share(self) -> [u32; LANES / 2] {
            let mut pairs = [0; LANES / 2];
            // Safety: the array has 32 bytes.
            unsafe {
                // Each half of the first result has four numbers of both registers.
                let mixed = _mm256_packs_epi32(self.0, self.1);
                let sorted = _mm256_permute4x64_epi64::<0b11_01_10_00>(mixed);
                _mm256_storeu_si256(pairs.as_mut_ptr().cast(), sorted);
            }
            pairs
        }
    }

    /// Four residues of eight bits in each lane.
    #[derive(Clone, Copy)]
    pub(super) struct Bytes(__m512i);

    impl Bytes {
        /// Subtracts a multiple of `p`, where `MODE` rounds the quotient.
        #[inline(always)]
        fn reduce<const MODE: i32>(self, p: Self, inverse: Self) -> Self {
            unsafe {
                let (p, inverse) = (_mm512_castsi512_ps(p.0), _mm512_castsi512_ps(inverse.0));
                let x = _mm512_cvtepi32_ps(self.0);
                let multiple = _mm512_roundscale_ps::<MODE>(_mm512_mul_ps(x, inverse));
                Self(_mm512_cvtps_epi32(_mm512_fnmadd_ps(multiple, p, x)))
            }
        }
    }

    impl Sixteen for Bytes {
        const SHARE: usize = 4;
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
        fn and(self, b: Self) -> Self {
            Self(unsafe { _mm512_and_si512(self.0, b.0) })
        }
        #[inline(always)]
        fn or(self, b: Self) -> Self {
            Self(unsafe { _mm512_or_si512(self.0, b.0) })
        }
        #[inline(always)]
        fn xor(self, b: Self) -> Self {
            Self(unsafe { _mm512_xor_si512(self.0, b.0) })
        }
        #[inline(always)]
        fn add(self, b: Self) -> Self {
            Self(unsafe { _mm512_add_epi32(self.0, b.0) })
        }
        #[inline(always)]
        fn shl(self, bits: u32) -> Self {
            Self(unsafe { _mm512_sllv_epi32(self.0, _mm512_set1_epi32(bits as i32)) })
        }
        #[inline(always)]
        fn dots(self, x: Self, y: Self) -> Self {
            Self(unsafe { _mm512_dpbusd_epi32(self.0, x.0, y.0) })
        }
        #[inline(always)]
        fn halves(self, y: Self) -> Self {
            Self(unsafe { _mm512_madd_epi16(self.0, y.0) })
        }
        #[inline(always)]
        fn nearest(self, p: Self, inverse: Self) -> Self {
            self.reduce::<NEAREST>(p, inverse)
        }
        #[inline(always)]
        fn first(self, p: Self, inverse: Self) -> Self {
            self.reduce::<DOWN>(p, inverse)
        }
        #[inline(always)]
        fn share(self) -> [u32; LANES / 2] {
            let mut fours = [0; LANES / 2];
            // Safety: 16 bytes are half of the array.
            unsafe {
                let bytes = _mm512_cvtepi32_epi8(self.0);
                _mm_storeu_si128(fours.as_mut_ptr().cast(), bytes);
            }
            fours
        }
    }

    /// # Safety
    /// The CPU must have AVX-512F, AVX-512BW and AVX-512 VNNI.
    #[target_feature(enable = "avx512f,avx512bw,avx512vnni")]
    pub(super) unsafe fn run_vnni<J: Job>(job: J) -> J::Out {
        job.run::<Bytes>()
    }

    /// # Safety
    /// The CPU must have AVX2.
    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn run_avx2<J: Job>(job: J) -> J::Out {
        job.run::<Pairs>()
    }
}

/// Factors for [`times`] that multiply a lane by `x`: `x` and `2^16 x` modulo `p`.
fn pair(x: u32, p: u32) -> u32 {
    let centered = |x: u32| (if 2 * x > p { x.wrapping_sub(p) } else { x }) as u16;
    let [low, high] = [x % p, (x % p) * (65536 % p) % p].map(centered);
    u32::from(low) | (u32::from(high) << 16)
}

/// `sum` times the factors of `pairs`, modulo each `p`. The magnitude of the result is at most
/// `2^23`, for sums below `2^31 - 2^15`.
#[inline(always)]
fn times<S: Sixteen>(sum: S, pairs: S) -> S {
    // The lower half becomes a signed number, and the upper half makes up for that.
    let half = S::splat(1 << 15);
    sum.add(half).xor(half).halves(pairs)
}

/// The constants of sixteen moduli. A lane without a modulus has the modulus 1.
struct Group {
    /// The moduli as binary32 numbers.
    p: Line,
    /// One divided by them.
    inverse: Line,
    /// The highest digits of `2^128 / p`. Lane `d` has the digits with the weight `256^d`, for as
    /// many moduli as share a lane.
    digits: [Line; LANES / 2],
}

/// The constants of all moduli.
pub(super) struct Moduli<'a> {
    moduli: &'a [u16],
    isa: Isa,
    groups: Vec<Group>,
    /// Their product `P`.
    product: Limbs8,
    /// `P / p`.
    others: Vec<Limbs8>,
    /// `P = top 2^shift`, up to one unit of `top`, whose highest bit is set.
    top: u128,
    shift: i32,
}

/// The digits of `2^128 / p` are too small by at most one unit. There are no more than 54 of them,
/// and each has a factor of at most 128.
const NOISE: u128 = 54 * 128;

impl<'a> Moduli<'a> {
    /// The numbers must be odd or 256, and none of them has a common factor with another one.
    pub(super) fn new(moduli: &'a [u16]) -> Self {
        Self::on(Isa::best(), moduli)
    }

    /// The same for any numbers, or nothing if they do not suit.
    pub(super) fn checked(moduli: &'a [u16]) -> Option<Self> {
        let mut product = [1, 0, 0, 0, 0, 0, 0, 0];
        for &p in moduli {
            if p != 256 && (p % 2 == 0 || !(3..256).contains(&p)) {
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
        Some(Self::new(moduli))
    }

    fn on(isa: Isa, moduli: &'a [u16]) -> Self {
        let Form { share, signed, .. } = isa.form();
        let mut product = [1, 0, 0, 0, 0, 0, 0, 0];
        for &p in moduli {
            product = limbs8_mul_u64(&product, u64::from(p));
        }
        let group = |moduli: &[u16]| {
            let mut group = Group {
                p: Line([1.0_f32.to_bits(); LANES]),
                inverse: Line([1.0_f32.to_bits(); LANES]),
                digits: [ZEROS; LANES / 2],
            };
            for (i, &p) in moduli.iter().enumerate() {
                group.p.0[i] = f32::from(p).to_bits();
                group.inverse.0[i] = (1.0 / f32::from(p)).to_bits();
                let mut digits = u128::MAX / u128::from(p);
                if signed {
                    digits = signed_digits(digits);
                }
                let digits = digits.to_le_bytes();
                for (lane, digit) in group.digits[i / share].0.iter_mut().zip(digits) {
                    *lane |= u32::from(digit) << (32 / share * (i % share));
                }
            }
            group
        };
        let shift = limbs8_bit_len(&product) as i32 - 128;
        let limb = |i: usize| u128::from(product.get(i).copied().unwrap_or(0));
        let (word, bits) = (shift.max(0) as usize / 64, shift.max(0) % 64);
        let mut top = (limb(word) | (limb(word + 1) << 64)) >> bits;
        if bits != 0 {
            top |= limb(word + 2) << (128 - bits);
        }
        let other = |&p: &u16| limbs8_div_u32(&product, u32::from(p)).0;
        Self {
            moduli,
            isa,
            groups: moduli.chunks(LANES).map(group).collect(),
            product,
            others: moduli.iter().map(other).collect(),
            top: top << (-shift).max(0),
            shift,
        }
    }

    /// Lines from the sums of a row to those of the next one, for `width` columns.
    #[inline(always)]
    fn stride(&self, width: usize) -> usize {
        self.isa.form().whole(width) * self.groups.len()
    }

    /// The [`pair`] of a factor for each modulus.
    fn pairs(&self, factor: impl Fn(usize, u32) -> u32) -> Vec<Line> {
        let mut pairs = vec![ZEROS; self.groups.len()];
        for (i, &p) in self.moduli.iter().enumerate() {
            let p = u32::from(p);
            pairs[i / LANES].0[i % LANES] = pair(factor(i, p), p);
        }
        pairs
    }

    /// The inverse of `P / p` modulo `p`.
    fn cofactor(&self, i: usize, p: u32) -> u32 {
        mod_inv_u32(limbs8_div_u32(&self.others[i], p).1, p)
    }

    /// `Z 2^exponent` rounded to nearest, ties to even, from `2^128 Z / P` with an error of at most
    /// [`NOISE`]. Nothing if this does not decide the result.
    #[inline(always)]
    fn round(&self, fraction: i128, exponent: i32) -> Option<f64> {
        let magnitude = fraction.unsigned_abs();
        let zeros = magnitude.leading_zeros();
        // The error is below a quarter of the last place, and next to a half the sign is not
        // certain.
        if zeros > 58 || (magnitude + NOISE) >> 127 != 0 {
            return None;
        }
        let halves = |x: u128| (x >> 64, x & u128::from(u64::MAX));
        let ((a, b), (c, d)) = (halves(magnitude << zeros), halves(self.top));
        // At most five below the product divided by `2^128`.
        let product = a * c + ((a * d) >> 64) + ((b * c) >> 64);
        let one = product.leading_zeros();
        let (top, error) = (product << one, ((NOISE << zeros) + 5) << one);
        // The exponent field of the result, if it is a normal number.
        let field = exponent + self.shift - zeros as i32 + 127 - one as i32 + 1023;
        let rest = (top << 53) >> 53;
        if rest.abs_diff(1 << 74) <= error || !(1..2047).contains(&field) {
            return None;
        }
        // The highest kept bit adds one to the field, and so does a carry out of the rounding.
        let bits = ((field - 1) as u64) << 52;
        let bits = bits + (top >> 75) as u64 + u64::from(rest >> 74 != 0);
        Some(f64::from_bits(bits | (u64::from(fraction < 0) << 63)))
    }

    /// `Z 2^exponent` rounded in the same way, from `Z (P / p)^-1` modulo each `p`. Half of an even
    /// `P` is a positive `Z`.
    #[cold]
    fn exact(&self, scaled: impl Iterator<Item = i32>, exponent: i32) -> f64 {
        // Up to a multiple of `P`, the difference of these sums is `Z`.
        let mut sums = [[0; 8]; 2];
        for (x, other) in scaled.zip(&self.others) {
            let sum = &mut sums[usize::from(x < 0)];
            limbs8_add_mul_u64(sum, other, u64::from(x.unsigned_abs()), 8);
        }
        loop {
            let negative = limbs8_cmp(&sums[0], &sums[1]).is_lt();
            let mut magnitude = sums[usize::from(negative)];
            limbs8_sub_in_place(&mut magnitude, &sums[usize::from(!negative)], 8);
            let twice = limbs8_shl1(&magnitude).unwrap_or([u64::MAX; 8]);
            let order = limbs8_cmp(&twice, &self.product);
            if order.is_le() {
                return round_dyadic_limbs(&magnitude, exponent, negative && order.is_lt());
            }
            limbs8_add_mul_u64(&mut sums[usize::from(!negative)], &self.product, 1, 8);
        }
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

/// Exponents of units in which all entries are integers.
struct Units {
    /// For each inner index, the exponent for the column of `A`.
    of_a: Vec<i64>,
    /// The same for the row of `B`. The sum of both is the exponent for the outputs.
    of_b: Vec<i64>,
    /// No entry has more than this many zeros below its significand.
    zeros: i64,
}

impl Units {
    fn new(spans: &[Option<[Span; 2]>], exponent: i32) -> Self {
        // In such a unit, every entry is zero.
        const FAR: i64 = 1 << 20;
        let whole = spans.len().next_multiple_of(PART);
        let (mut of_a, mut of_b, mut zeros) = (vec![FAR; whole], vec![FAR; whole], 0);
        for ((spans, of_a), of_b) in spans.iter().zip(&mut of_a).zip(&mut of_b) {
            if let Some([a, b]) = spans {
                [*of_a, *of_b] = [a.bottom, exponent - a.bottom].map(i64::from);
                let above = (i64::from(a.top) - *of_a).max(i64::from(b.top) - *of_b);
                zeros = above.max(zeros);
            }
        }
        Self { of_a, of_b, zeros }
    }
}

/// Bits in a digit of a significand. A digit must not look like a negative number.
const fn digit_bits(share: usize) -> u32 {
    if share == 4 { 8 } else { 15 }
}

/// The digits of a number to the base 256, each of them from -128 to 127. They stand for the same
/// number modulo `2^128`, and the lower half for its lower half.
const fn signed_digits(x: u128) -> u128 {
    const MIDDLE: u128 = u128::MAX / 255 * 128;
    x.wrapping_add(MIDDLE) ^ MIDDLE
}

/// Computes the residues of powers of two, as factors for the digits of the significands.
struct FillWeights<'a> {
    groups: &'a [Group],
    to: &'a mut [[Line; 2]],
}

impl Job for FillWeights<'_> {
    type Out = ();
    #[inline(always)]
    fn run<S: Sixteen>(self) {
        for (g, group) in self.groups.iter().enumerate() {
            let (p, inverse) = (S::load(&group.p), S::load(&group.inverse));
            let mut row = S::splat(1).nearest(p, inverse);
            for lines in self.to[g..].iter_mut().step_by(self.groups.len()) {
                let mut weight = row;
                for line in lines {
                    let mut weights = [S::splat(0); STEP];
                    for to in weights.iter_mut().take(S::SHARE) {
                        *to = weight;
                        weight = weight.shl(digit_bits(S::SHARE));
                        weight = weight.nearest(p, inverse).nearest(p, inverse);
                    }
                    S::join(weights).store(line);
                }
                row = row.shl(8).nearest(p, inverse);
            }
        }
    }
}

/// Entries as integers.
struct Entries {
    /// The digits of the magnitudes, divided by a power of 256. With [`Sixteen::SIGNED`], they are
    /// those of the numbers with their signs.
    digits: [u64; PART],
    /// The exponent of that power.
    rows: [u64; PART],
    /// All bits are set for a negative number.
    signs: [u64; PART],
}

impl Entries {
    /// `units` has the exponents of the units.
    #[inline(always)]
    fn new<S: Sixteen>(x: &[f64; PART], units: &[i64; PART]) -> Self {
        let mut all = Self {
            digits: [0; PART],
            rows: [0; PART],
            signs: [0; PART],
        };
        let to = all.digits.iter_mut().zip(&mut all.rows).zip(&mut all.signs);
        for ((x, unit), ((digits, row), sign)) in x.iter().zip(units).zip(to) {
            let bits = x.to_bits();
            let field = ((bits >> 52) & 0x7ff) as i64;
            let normal = field.min(1);
            let mantissa = (bits & ((1 << 52) - 1)) | ((normal as u64) << 52);
            // The exponent of the last place, in the unit.
            let zeros = field - normal - 1074 - unit;
            // A shift to the right takes away nothing but zeros.
            let whole = (mantissa >> (-zeros).clamp(0, 63)) << (zeros.max(0) & 7);
            *sign = (bits as i64 >> 63) as u64;
            *digits = if S::SIGNED {
                signed_digits(u128::from((whole ^ *sign).wrapping_sub(*sign))) as u64
            } else if S::SHARE == 4 {
                whole
            } else {
                let mut digits = 0;
                for i in 0..4 {
                    digits |= ((whole >> (15 * i)) & 0x7fff) << (16 * i);
                }
                digits
            };
            *row = zeros.max(0) as u64 >> 3;
        }
        all
    }
}

/// Everything that the residues of the entries depend on.
struct Encoder<'a> {
    moduli: &'a Moduli<'a>,
    units: Units,
    /// Row `r` has factors for significands that are multiples of `2^(8 r)`. There are two lines
    /// for each group of moduli, one for each half of the digits.
    weights: Vec<[Line; 2]>,
}

impl<'a> Encoder<'a> {
    /// For `spans` with the entries of `A` and those of `B` for each inner index, or nothing where
    /// one side has only zeros. The products of all others are multiples of `2^exponent`.
    fn new(moduli: &'a Moduli<'a>, spans: &[Option<[Span; 2]>], exponent: i32) -> Self {
        let units = Units::new(spans, exponent);
        let rows = units.zeros as usize / 8 + 1;
        let mut weights = vec![[ZEROS; 2]; rows * moduli.groups.len()];
        moduli.isa.run(FillWeights {
            groups: &moduli.groups,
            to: &mut weights,
        });
        Self {
            moduli,
            units,
            weights,
        }
    }

    /// The residues of the entries at [`STEP`] places for one group of moduli. They fill
    /// `STEP / SHARE` lines. Those of `A` are the [`Sixteen::first`] ones.
    #[inline(always)]
    fn encode<S: Sixteen, const OF_A: bool>(
        &self,
        g: usize,
        from: &Entries,
        places: [usize; STEP],
        to: &mut [Line],
    ) {
        let group = &self.moduli.groups[g];
        let (p, inverse) = (S::load(&group.p), S::load(&group.inverse));
        for (places, to) in places.chunks_exact(S::SHARE).zip(to) {
            let mut residues = [S::splat(0); STEP];
            for (residue, &at) in residues.iter_mut().zip(places) {
                let row = from.rows[at] as usize;
                let [low, high] = &self.weights[row * self.moduli.groups.len() + g];
                let digits = from.digits[at];
                let mut sum = S::splat(0)
                    .dots(S::splat(digits as u32), S::load(low))
                    .dots(S::splat((digits >> 32) as u32), S::load(high));
                if !S::SIGNED {
                    // The sum changes its sign if all bits of `sign` are set.
                    let sign = from.signs[at] as u32;
                    sum = sum.xor(S::splat(sign)).add(S::splat(sign >> 31));
                }
                *residue = if OF_A {
                    sum.first(p, inverse)
                } else {
                    sum.nearest(p, inverse)
                };
            }
            S::join(residues).store(to);
        }
    }
}

/// How the residues of some rows of `A` or of some columns of `B` lie in memory: first those of a
/// block of [`DEPTH`] inner indices, in it those for a group of moduli, and in these one row or
/// column after the other.
#[derive(Clone, Copy)]
struct Layout {
    /// Groups of moduli.
    groups: usize,
    /// Rows or columns.
    count: usize,
    /// Lines for one of them, for one group and all of a block.
    lines: usize,
}

impl Layout {
    fn new(moduli: &Moduli<'_>, count: usize) -> Self {
        let form = moduli.isa.form();
        Self {
            groups: moduli.groups.len(),
            count: form.whole(count),
            lines: DEPTH / form.share,
        }
    }

    /// Lines in one block.
    #[inline(always)]
    fn block(self) -> usize {
        self.groups * self.count * self.lines
    }

    /// Where the lines of row or column `i` start in a block.
    #[inline(always)]
    fn start(self, group: usize, i: usize) -> usize {
        (group * self.count + i) * self.lines
    }
}

/// Transposes the numbers of two neighbouring rows of `row` lines, for each pair of such rows, if
/// tiles take pairs. In a row, two pieces of `piece` lines belong together.
#[inline(always)]
fn sort_pairs<S: Sixteen>(lines: &mut [Line], row: usize, piece: usize) {
    if !S::PAIRS {
        return;
    }
    for rows in lines.chunks_exact_mut(2 * row) {
        let (first, second) = rows.split_at_mut(row);
        let pieces = first.chunks_exact_mut(2 * piece);
        for (first, second) in pieces.zip(second.chunks_exact_mut(2 * piece)) {
            let ((a, b), (c, d)) = (first.split_at_mut(piece), second.split_at_mut(piece));
            for (((a, b), c), d) in a.iter_mut().zip(b).zip(c).zip(d) {
                S::transpose([a, b, c, d]);
            }
        }
    }
}

/// Computes the residues of some rows of `A`.
struct EncodeRows<'a> {
    encoder: &'a Encoder<'a>,
    /// Rows of `k` numbers.
    rows: &'a [f64],
    k: usize,
    /// The inner indices. The first one is a multiple of [`PART`].
    inner: Range<usize>,
    to: &'a mut [Line],
}

impl Job for EncodeRows<'_> {
    type Out = ();
    #[inline(always)]
    fn run<S: Sixteen>(self) {
        let layout = Layout::new(self.encoder.moduli, self.rows.len() / self.k);
        let each = STEP / S::SHARE;
        for (i, row) in self.rows.chunks_exact(self.k).enumerate() {
            let units = self.encoder.units.of_a[self.inner.start..].as_chunks().0;
            let parts = row[self.inner.clone()].chunks(PART);
            for (part, (x, units)) in parts.zip(units).enumerate() {
                let entries = if let Some(x) = x.first_chunk() {
                    Entries::new::<S>(x, units)
                } else {
                    let mut some = [0.0; PART];
                    some[..x.len()].copy_from_slice(x);
                    Entries::new::<S>(&some, units)
                };
                let (block, part) = (part / (DEPTH / PART), part % (DEPTH / PART));
                let to = &mut self.to[block * layout.block()..][..layout.block()];
                for g in 0..layout.groups {
                    let to = &mut to[layout.start(g, i) + part * PART / S::SHARE..];
                    let steps = x.len().next_multiple_of(Form::of::<S>().step()) / STEP;
                    for (step, to) in to.chunks_exact_mut(each).take(steps).enumerate() {
                        let mut places = [STEP * step; STEP];
                        for (t, place) in places.iter_mut().enumerate() {
                            *place += t;
                        }
                        self.encoder.encode::<S, true>(g, &entries, places, to);
                    }
                }
            }
        }
        let blocks = self.inner.len().div_ceil(DEPTH);
        sort_pairs::<S>(&mut self.to[..blocks * layout.block()], layout.lines, 1);
    }
}

/// Computes the residues of eight neighbouring columns of `B` for a block of inner indices.
struct EncodeColumns<'a> {
    encoder: &'a Encoder<'a>,
    b: &'a [f64],
    n: usize,
    /// The first inner index.
    first: usize,
    /// The first column.
    column: usize,
    to: &'a mut [Line],
}

impl Job for EncodeColumns<'_> {
    type Out = ();
    #[inline(always)]
    fn run<S: Sixteen>(self) {
        /// Rows of `B` with [`PART`] entries in eight columns.
        const SOME: usize = PART / 8;
        let layout = Layout::new(self.encoder.moduli, 8);
        let each = STEP / S::SHARE;
        let parts = self.b[self.first * self.n..].chunks(SOME * self.n);
        let units = self.encoder.units.of_b[self.first..].as_chunks::<SOME>().0;
        for (part, (rows, units)) in parts.zip(units).take(DEPTH / SOME).enumerate() {
            let (mut x, mut of_x) = ([0.0; PART], [0; PART]);
            for (to, unit) in of_x.as_chunks_mut::<8>().0.iter_mut().zip(units) {
                *to = [*unit; 8];
            }
            let eights = x.as_chunks_mut::<8>().0;
            for (to, row) in eights.iter_mut().zip(rows.chunks_exact(self.n)) {
                for (to, x) in to.iter_mut().zip(&row[self.column..]) {
                    *to = *x;
                }
            }
            let entries = Entries::new::<S>(&x, &of_x);
            for g in 0..layout.groups {
                for column in 0..8 {
                    let to = &mut self.to[layout.start(g, column)..][..layout.lines];
                    let to = &mut to[part * SOME / S::SHARE..][..SOME / S::SHARE];
                    for (step, to) in to.chunks_exact_mut(each).enumerate() {
                        let mut places = [8 * STEP * step + column; STEP];
                        for (t, place) in places.iter_mut().enumerate() {
                            *place += 8 * t;
                        }
                        self.encoder.encode::<S, false>(g, &entries, places, to);
                    }
                }
            }
        }
        sort_pairs::<S>(self.to, layout.lines, 1);
    }
}

/// Adds up the products for some rows of `A` and some columns of `B`.
struct Products<'a> {
    moduli: &'a Moduli<'a>,
    /// Inner indices.
    k: usize,
    /// The residues of the rows, from [`EncodeRows`].
    a: &'a [Line],
    rows: usize,
    /// The residues of some octets of columns, from [`EncodeColumns`].
    b: &'a [Line],
    octets: usize,
    columns: Range<usize>,
    /// A line for each group of moduli, output after output, with [`Moduli::stride`] for a row.
    sums: &'a mut [Line],
    /// Whether all sums are zero.
    fresh: bool,
}

impl Job for Products<'_> {
    type Out = ();
    #[inline(always)]
    fn run<S: Sixteen>(mut self) {
        let stride = self.moduli.stride(self.columns.len());
        if !self.fresh {
            sort_pairs::<S>(self.sums, stride, self.moduli.groups.len());
        }
        for block in 0..self.k.div_ceil(DEPTH) {
            // There are registers for the sums, for the rows and for one column.
            if S::PAIRS {
                self.block::<S, 8, 8, 2>(block);
            } else if S::SHARE == 4 {
                self.block::<S, 4, 6, 1>(block);
            } else {
                self.block::<S, 2, 2, 1>(block);
            }
        }
        sort_pairs::<S>(self.sums, stride, self.moduli.groups.len());
    }
}

impl Products<'_> {
    /// Adds the products for one block of inner indices, in tiles of `R` rows and `C` columns.
    /// The rows and columns that are left over come `FEW` at a time.
    #[inline(always)]
    fn block<S: Sixteen, const R: usize, const C: usize, const FEW: usize>(
        &mut self,
        block: usize,
    ) {
        for g in 0..self.moduli.groups.len() {
            let mut column = 0;
            while column < self.columns.len() {
                if self.columns.len() - column >= C {
                    self.strip::<S, R, C, FEW>([block, g, column]);
                    column += C;
                } else {
                    self.strip::<S, R, FEW, FEW>([block, g, column]);
                    column += FEW;
                }
            }
        }
    }

    /// Adds the products of all rows with `C` columns.
    #[inline(always)]
    fn strip<S: Sixteen, const R: usize, const C: usize, const FEW: usize>(
        &mut self,
        at: [usize; 3],
    ) {
        let mut row = 0;
        while row < self.rows {
            if self.rows - row >= R {
                self.tile::<S, R, C>(at, row);
                row += R;
            } else {
                self.tile::<S, FEW, C>(at, row);
                row += FEW;
            }
        }
    }

    #[inline(always)]
    fn tile<S: Sixteen, const R: usize, const C: usize>(
        &mut self,
        [block, g, column]: [usize; 3],
        row: usize,
    ) {
        let inner = (self.k - block * DEPTH).min(DEPTH);
        let lines = inner.next_multiple_of(Form::of::<S>().step()) / S::SHARE;
        let of_a = Layout::new(self.moduli, self.rows);
        let of_b = Layout::new(self.moduli, 8);
        let (mut a, mut b) = ([&self.a[..0]; R], [&self.b[..0]; C]);
        for (r, a) in a.iter_mut().enumerate() {
            let start = block * of_a.block() + of_a.start(g, row + r);
            *a = &self.a[start..][..lines];
        }
        for (c, b) in b.iter_mut().enumerate() {
            let column = self.columns.start + column + c;
            let octet = block * self.octets + column / 8;
            let start = octet * of_b.block() + of_b.start(g, column % 8);
            *b = &self.b[start..][..lines];
        }

        let stride = self.moduli.stride(self.columns.len());
        let mut places = [[0; C]; R];
        for (r, places) in places.iter_mut().enumerate() {
            for (c, place) in places.iter_mut().enumerate() {
                *place = (row + r) * stride + (column + c) * self.moduli.groups.len() + g;
            }
        }
        let moduli = self.moduli.moduli.len() - g * LANES;
        S::tile(self.sums, &places, (&a, &b), moduli);
    }
}

// The sums start from residues, and they stay below the limit of `times`.
const _: () = assert!(255 + DEEP * 255 * 128 < (1 << 31) - (1 << 15) && DEEP.is_multiple_of(DEPTH));

/// Rounds outputs from their sums.
struct Outputs<'a> {
    moduli: &'a Moduli<'a>,
    /// The [`Moduli::cofactor`] of each modulus, times a power of two that the sums may still need.
    factors: &'a [Line],
    /// The exponent of the unit of the outputs.
    exponent: i32,
    sums: &'a [Line],
    /// The outputs are the first `width` numbers in each row of `n`.
    out: &'a mut [f64],
    n: usize,
    width: usize,
}

impl Job for Outputs<'_> {
    type Out = ();
    #[inline(always)]
    fn run<S: Sixteen>(self) {
        let groups = &self.moduli.groups[..];
        let sums = self.sums.chunks_exact(self.moduli.stride(self.width));
        for (out, sums) in self.out.chunks_mut(self.n).zip(sums) {
            let sums = sums.chunks_exact(groups.len());
            for (out, sums) in out[..self.width].iter_mut().zip(sums) {
                let mut shares = [[0; LANES / 2]; GROUPS];
                let (mut digits, mut any) = (S::splat(0), 0);
                let constants = groups.iter().zip(self.factors);
                for ((sum, (group, factors)), all) in sums.iter().zip(constants).zip(&mut shares) {
                    let (p, inverse) = (S::load(&group.p), S::load(&group.inverse));
                    let scaled = times(S::load(sum), S::load(factors));
                    *all = scaled.nearest(p, inverse).nearest(p, inverse).share();
                    for (&share, line) in all.iter().zip(&group.digits).take(LANES / S::SHARE) {
                        any |= share;
                        digits = digits.dots(S::load(line), S::splat(share));
                    }
                }
                *out = 0.0;
                if any != 0 {
                    let mut lanes = ZEROS;
                    digits.store(&mut lanes);
                    let rounded = self.moduli.round(fraction(&lanes), self.exponent);
                    *out = rounded.unwrap_or_else(|| {
                        let numbers = numbers::<S>(&shares);
                        self.moduli.exact(numbers, self.exponent)
                    });
                }
            }
        }
    }
}

/// The numbers in the results of [`Sixteen::share`] one by one.
fn numbers<S: Sixteen>(shares: &[[u32; LANES / 2]; GROUPS]) -> impl Iterator<Item = i32> {
    let (count, bits) = (LANES / S::SHARE, 32 / S::SHARE);
    let shares = shares.iter().flat_map(move |shares| &shares[..count]);
    shares.flat_map(move |&share| {
        (0..S::SHARE).map(move |i| (share << (32 - bits * (i + 1))) as i32 >> (32 - bits))
    })
}

/// The sum of all lanes, each times `256^d` for its number `d`, modulo `2^128`.
#[inline(always)]
fn fraction(digits: &Line) -> i128 {
    let mut sum = 0_i128;
    for (i, four) in digits.0.as_chunks::<4>().0.iter().enumerate() {
        let mut part = 0;
        for (d, &digit) in four.iter().enumerate() {
            part += i64::from(digit as i32) << (8 * d);
        }
        sum = sum.wrapping_add(i128::from(part) << (32 * i));
    }
    sum
}

/// Computes the residues of sums times factors.
struct Reduce<'a> {
    groups: &'a [Group],
    factors: &'a [Line],
    sums: &'a [Line],
    to: &'a mut [Residues],
}

impl Job for Reduce<'_> {
    type Out = ();
    #[inline(always)]
    fn run<S: Sixteen>(self) {
        let count = self.groups.len();
        let sums = self.sums.chunks_exact(count);
        for (sums, to) in sums.zip(self.to.chunks_exact_mut(count)) {
            let constants = self.groups.iter().zip(self.factors);
            for ((sum, (group, factors)), to) in sums.iter().zip(constants).zip(to) {
                let (p, inverse) = (S::load(&group.p), S::load(&group.inverse));
                let scaled = times(S::load(sum), S::load(factors));
                let mut rest = ZEROS;
                scaled
                    .nearest(p, inverse)
                    .nearest(p, inverse)
                    .store(&mut rest);
                for ((to, x), p) in to.iter_mut().zip(rest.0).zip(group.p.0) {
                    let p = f32::from_bits(p) as u32;
                    *to = x.wrapping_add(if (x as i32) < 0 { p } else { 0 }) as u8;
                }
            }
        }
    }
}

/// Expected nanoseconds on one core of a Ryzen 9 9950X for a call and for an inner index, and with
/// each vector of moduli for an entry of an operand, for a product and for an output.
///
/// `scripts/fit_dispatch_prior.py` reads these numbers and repeats [`expected_ns`].
#[cfg(all(feature = "std", target_arch = "x86_64"))]
const VNNI_COSTS: [f64; 5] = [3e3, 31.0, 2.8, 0.02, 30.0];
/// [`VNNI_COSTS`] for a CPU with AVX2 alone.
#[cfg(all(feature = "std", target_arch = "x86_64"))]
const AVX2_COSTS: [f64; 5] = [3e3, 40.0, 4.0, 0.19, 31.0];
/// The same costs without vector instructions.
const PLAIN_COSTS: [f64; 5] = [3e3, 100.0, 19.0, 2.6, 90.0];

/// Nanoseconds that [`product`] is expected to take on one core.
pub(super) fn expected_ns([m, k, n]: [usize; 3], moduli: usize) -> f64 {
    let [m, k, n] = [m, k, n].map(|size| size as f64);
    let groups = moduli.div_ceil(LANES) as f64;
    let [call, inner, entry, product, output] = match Isa::best() {
        #[cfg(all(feature = "std", target_arch = "x86_64"))]
        Isa::Vnni => VNNI_COSTS,
        #[cfg(all(feature = "std", target_arch = "x86_64"))]
        Isa::Avx2 => AVX2_COSTS,
        #[cfg(all(feature = "std", target_arch = "aarch64", target_endian = "little"))]
        Isa::Dot | Isa::Matrix => PLAIN_COSTS,
        Isa::Plain => PLAIN_COSTS,
    };
    let each = entry * k * (m + n) + product * m * k * n + output * m * n;
    call + inner * k + groups * each
}

/// Calls `finish` with the sums for some rows of `A` and some columns of `B`, and with the part of
/// `out` for these rows. `out` has `each` elements for every output.
fn for_sums<T: Send>(
    (a, b): (&[f64], &[f64]),
    [k, n]: [usize; 2],
    encoder: &Encoder<'_>,
    (out, each): (&mut [T], usize),
    finish: impl Fn(&[Line], Range<usize>, &mut [T]) + Sync,
) {
    let (moduli, m) = (encoder.moduli, a.len() / k);
    let (groups, eight) = (&moduli.groups[..], Layout::new(moduli, 8).block());
    let blocks = k.min(DEEP).div_ceil(DEPTH);
    let wide = MEMORY / (size_of::<Line>() * eight * blocks) * 8;
    let wide = wide.max(2 * COLUMNS).next_multiple_of(COLUMNS).min(n);
    let ones = moduli.pairs(|_, _| 1);

    let mut of_b = vec![ZEROS; blocks * wide.div_ceil(8) * eight];
    for first in (0..n).step_by(wide) {
        let width = wide.min(n - first);
        let octets = width.div_ceil(8);
        // The residues of the sums for the inner indices so far.
        let kept = if k > DEEP {
            m * width * groups.len()
        } else {
            0
        };
        let mut kept = vec![[0; LANES]; kept];
        for start in (0..k).step_by(DEEP) {
            let inner = start..k.min(start + DEEP);
            let blocks = inner.len().div_ceil(DEPTH);
            let of_b = &mut of_b[..blocks * octets * eight];
            let ns = expected_ns([1, inner.len(), width], moduli.moduli.len());
            for_rows(
                of_b,
                eight,
                ns,
                || (),
                |(), i, to| {
                    moduli.isa.run(EncodeColumns {
                        encoder,
                        b,
                        n,
                        first: start + i / octets * DEPTH,
                        column: first + i % octets * 8,
                        to,
                    });
                },
            );

            let of_b = &of_b[..];
            let ns = expected_ns([m, inner.len(), width], moduli.moduli.len());
            let rows = m.div_ceil(4 * threads(ns)).next_multiple_of(4).min(ROWS);
            let mut kept = kept.chunks_mut(rows * width * groups.len());
            let mut parts: Vec<_> = out
                .chunks_mut(rows * n * each)
                .map(|out| (out, kept.next().unwrap_or_default()))
                .collect();
            let buffers = || {
                let of_a = Layout::new(moduli, rows).block() * blocks;
                let sums = rows * moduli.stride(COLUMNS.min(width));
                (vec![ZEROS; of_a], vec![ZEROS; sums])
            };
            for_rows(&mut parts, 1, ns, buffers, |(of_a, sums), i, part| {
                let (out, kept) = &mut part[0];
                let some = &a[i * rows * k..];
                let some = &some[..some.len().min(rows * k)];
                moduli.isa.run(EncodeRows {
                    encoder,
                    rows: some,
                    k,
                    inner: inner.clone(),
                    to: of_a,
                });
                let rows = some.len() / k;
                for left in (0..width).step_by(COLUMNS) {
                    let columns = left..width.min(left + COLUMNS);
                    let stride = moduli.stride(columns.len());
                    let sums = &mut sums[..moduli.isa.form().whole(rows) * stride];
                    let row = |i: usize| {
                        let start = (i * width + left) * groups.len();
                        start..start + columns.len() * groups.len()
                    };
                    if start == 0 {
                        sums.fill(ZEROS);
                    } else {
                        for (i, sums) in sums.chunks_exact_mut(stride).take(rows).enumerate() {
                            for (sum, kept) in sums.iter_mut().zip(&kept[row(i)]) {
                                *sum = Line(kept.map(u32::from));
                            }
                        }
                    }
                    moduli.isa.run(Products {
                        moduli,
                        k: inner.len(),
                        a: of_a,
                        rows,
                        b: of_b,
                        octets,
                        columns: columns.clone(),
                        sums: &mut *sums,
                        fresh: start == 0,
                    });
                    let sums = &sums[..rows * stride];
                    if inner.end == k {
                        finish(sums, first + columns.start..first + columns.end, out);
                    } else {
                        for (i, sums) in sums.chunks_exact(stride).enumerate() {
                            moduli.isa.run(Reduce {
                                groups,
                                factors: &ones,
                                sums,
                                to: &mut kept[row(i)],
                            });
                        }
                    }
                }
            });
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
    let factors = moduli.pairs(|i, p| moduli.cofactor(i, p));
    let finish = |sums: &[Line], columns: Range<usize>, out: &mut [f64]| {
        moduli.isa.run(Outputs {
            moduli,
            factors: &factors,
            exponent,
            sums,
            out: &mut out[columns.start..],
            n,
            width: columns.len(),
        });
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
/// before it. [`unit`] says what they stand for.
pub(super) fn residues(
    operands: (&[f64], &[f64]),
    [k, n]: [usize; 2],
    moduli: &Moduli<'_>,
    spans: &[Option<[Span; 2]>],
    exponent: i32,
) -> Vec<u8> {
    let encoder = Encoder::new(moduli, spans, exponent);
    let factors = moduli.pairs(|_, p| unit(exponent, p));
    let groups = &moduli.groups[..];
    let outputs = operands.0.len() / k * n;
    let mut all = vec![[0; LANES]; outputs * groups.len()];
    let finish = |sums: &[Line], columns: Range<usize>, out: &mut [Residues]| {
        let width = columns.len() * groups.len();
        let rows = out.chunks_exact_mut(n * groups.len());
        for (sums, out) in sums.chunks_exact(moduli.stride(columns.len())).zip(rows) {
            moduli.isa.run(Reduce {
                groups,
                factors: &factors,
                sums,
                to: &mut out[columns.start * groups.len()..][..width],
            });
        }
    };
    for_sums(operands, [k, n], &encoder, (&mut all, groups.len()), finish);
    let mut bytes = Vec::with_capacity(outputs * moduli.moduli.len());
    for i in 0..moduli.moduli.len() {
        let of_group = all[i / LANES..].iter().step_by(groups.len());
        bytes.extend(of_group.map(|residues| residues[i % LANES]));
    }
    bytes
}

/// Rounds outputs from the result of [`residues`].
pub(super) fn outputs(moduli: &Moduli<'_>, residues: &[u8], exponent: i32, out: &mut [f64]) {
    /// Outputs that a thread takes at once.
    const EACH: usize = 256;
    let factors = moduli.pairs(|i, p| moduli.cofactor(i, p) * unit(-exponent, p));
    let (groups, count) = (moduli.groups.len(), out.len());
    let ns = 20.0 * (groups * count) as f64;
    for_rows(out, EACH, ns, Vec::new, |sums: &mut Vec<Line>, at, out| {
        sums.clear();
        sums.resize(moduli.stride(out.len()), ZEROS);
        for (i, residues) in residues.chunks_exact(count).enumerate() {
            let sums = sums[i / LANES..].iter_mut().step_by(groups);
            for (sum, &residue) in sums.zip(&residues[at * EACH..]) {
                sum.0[i % LANES] = u32::from(residue);
            }
        }
        let width = out.len();
        moduli.isa.run(Outputs {
            moduli,
            factors: &factors,
            exponent,
            sums,
            out,
            n: width,
            width,
        });
    });
}

/// Multiplies one row of `A` with groups of sixteen columns of `B`. Here a lane belongs to a
/// column.
struct RowOfBytes<'a> {
    a: &'a [u8],
    /// The entries of `B`, with a part for each group of columns.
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
    let Form { share, signed, .. } = isa.form();
    let (bits, offset) = (32 / share, if signed { 0 } else { 128 });
    for start in (0..k).step_by(DEEP) {
        let inner = start..k.min(start + DEEP);
        let lines = inner.len().div_ceil(share);
        let mut of_b = vec![ZEROS; groups * lines];
        for (t, row) in b.chunks_exact(n).skip(start).take(DEEP).enumerate() {
            for (g, row) in row.chunks(LANES).enumerate() {
                let line = &mut of_b[g * lines + t / share];
                for (lane, &y) in line.0.iter_mut().zip(row) {
                    let y = (i32::from(y) - offset) as u32 & (u32::MAX >> (32 - bits));
                    *lane |= y << (bits * (t % share));
                }
            }
        }
        let of_b = &of_b[..];
        let ns = 0.05 * (a.len() / k * inner.len() * n) as f64;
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
                let taken = i64::from(offset) * row.iter().map(|&x| i64::from(x)).sum::<i64>();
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
        CENTERED_MODULI, ODD_LATTICE_MODULI, Tile, limbs8_add_u128_shl,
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
        let tile = Tile::new((a, b), [m, k, n], &statistics);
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
            let moduli = Moduli::on(isa, &moduli);
            let mut out = vec![f64::NAN; m * n];
            product((a, b), [k, n], &moduli, &tile.spans, exponent, &mut out);
            assert_eq!(bits(&out), want, "{isa:?} {m} {k} {n}");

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

    /// The largest residues in every place, for as many inner indices as one sum takes.
    #[test]
    fn sums_of_the_largest_residues_fit() {
        let moduli: Vec<u16> = CENTERED_MODULI.iter().map(|&p| p as u16).collect();
        for isa in Isa::all() {
            let moduli = Moduli::on(isa, &moduli);
            // Both are close to the middle of 256, 243 and so on, or to their ends.
            for (x, y) in [
                (127.0, 127.0),
                (255.0, 128.0),
                (-1.0, 128.0),
                (255.0, -128.0),
            ] {
                let k = 1 << 11;
                let (a, b) = (vec![x; k], vec![y; k]);
                let span = |x: f64| Span {
                    bottom: 0,
                    top: x.abs().log2().floor() as i32 - 52,
                };
                let spans = vec![Some([span(x), span(y)]); k];
                let mut out = [0.0];
                product((&a, &b), [k, 1], &moduli, &spans, 0, &mut out);
                assert_eq!(out[0], x * y * k as f64, "{isa:?}");
            }
        }
    }

    #[test]
    fn rests_have_the_smallest_magnitude_with_every_vector() {
        struct Rests<'a> {
            group: &'a Group,
            x: i32,
            steps: usize,
        }

        impl Job for Rests<'_> {
            type Out = Line;
            #[inline(always)]
            fn run<S: Sixteen>(self) -> Line {
                let (p, inverse) = (S::load(&self.group.p), S::load(&self.group.inverse));
                let mut x = S::splat(self.x as u32);
                for _ in 0..self.steps {
                    x = x.nearest(p, inverse);
                }
                let mut to = ZEROS;
                x.store(&mut to);
                to
            }
        }

        let list: Vec<u16> = CENTERED_MODULI.iter().map(|&p| p as u16).collect();
        let most = |p: i32| ((1 << 16) - 2) * p;
        let ends = list.iter().flat_map(|&p| [-most(p.into()), most(p.into())]);
        let once = (1 - (1 << 18)..1 << 18).map(|x| (1, x));
        let twice = (-(1 << 24)..1 << 24).step_by(997).chain(ends);
        let all: Vec<(usize, i32)> = once.chain(twice.map(|x| (2, x))).collect();
        for isa in Isa::all() {
            let moduli = Moduli::on(isa, &list);
            for &(steps, x) in &all {
                for group in &moduli.groups {
                    let rests = isa.run(Rests { group, x, steps });
                    for (rest, p) in rests.0.into_iter().zip(group.p.0) {
                        let (rest, p) = (rest as i32, f32::from_bits(p) as i32);
                        let smallest = 2 * rest.abs() <= p && (x - rest) % p == 0;
                        assert!(smallest || x.abs() > most(p), "{isa:?} {x} {p}");
                    }
                }
            }
        }
    }

    /// `P x`, for a product `P` of less than 384 bits.
    fn scaled(p: &Limbs8, x: u128) -> Limbs8 {
        let mut sum = [0; 8];
        let high = limbs8_mul_u64(p, (x >> 64) as u64);
        sum[1..].copy_from_slice(&high[..7]);
        limbs8_add_mul_u64(&mut sum, p, x as u64, 8);
        sum
    }

    #[test]
    fn a_fraction_that_decides_is_far_enough_from_every_tie() {
        let mut next = random(2);
        for count in [1, 2, 7, 15, 16, 17, 29, 46] {
            for low_byte in [false, true] {
                let mut list = ODD_LATTICE_MODULI[..count].to_vec();
                list.extend(low_byte.then_some(256));
                let moduli = Moduli::new(&list);
                let p = &moduli.product;
                // The exact values that the fraction can stand for lie between these two.
                let ends = |x: u128, exponent: i32, negative: bool| {
                    [x.saturating_sub(NOISE), x + NOISE].map(|x| {
                        round_dyadic_limbs(&scaled(p, x), exponent - 128, negative).to_bits()
                    })
                };
                let mut decided = 0;
                for turn in 0..400 {
                    let random = (u128::from(next()) << 64 | u128::from(next())) >> 1;
                    let mut x = random >> (next() % 60);
                    if turn % 2 == 0 {
                        // The first fraction that gives a number above a tie.
                        let product = scaled(p, x);
                        let length = limbs8_bit_len(&product);
                        let mut tie = [0; 8];
                        let half = u128::from(next() >> 11 | 1 << 52) << 1 | 1;
                        if length < 54 || !limbs8_add_u128_shl(&mut tie, half, length - 54) {
                            continue;
                        }
                        let (mut low, mut high) = (0, u128::MAX >> 1);
                        while low < high {
                            let middle = low + (high - low) / 2;
                            if limbs8_cmp(&scaled(p, middle), &tie).is_lt() {
                                low = middle + 1;
                            } else {
                                high = middle;
                            }
                        }
                        let away = u128::from(next()) % (3 * NOISE);
                        x = low.saturating_sub(away) + u128::from(next()) % (3 * NOISE);
                        // No fraction is above a half.
                        x = x.min(u128::MAX >> 1);
                    }
                    let exponent = match next() % 4 {
                        0 => -1074 - (next() % 300) as i32,
                        1 => 1023 - (next() % 300) as i32,
                        _ => (next() % 200) as i32 - 100,
                    };
                    let negative = next() % 2 == 0;
                    let fraction = if negative { -(x as i128) } else { x as i128 };
                    if let Some(rounded) = moduli.round(fraction, exponent) {
                        let ends = ends(x, exponent, negative);
                        assert_eq!([rounded.to_bits(); 2], ends, "{count} {x:#x} {exponent}");
                        decided += 1;
                    }
                }
                assert!(decided > 100, "{decided} of 400 for {count} moduli");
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
                        if next() % 2 == 0 {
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
                        numbers.push((z, next() % 2 == 0));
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
