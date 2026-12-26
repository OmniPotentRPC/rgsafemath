// MIT License
// Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>

//! Vectors of 64-bit words, and which of them the CPU has.
//!
//! Vector code consists of `#[inline(always)]` functions. A closure does not have the target
//! features of its caller, and neither has a library function such as `array::map`.

use super::{Binary128, Tier};
use core::ops::{Add, BitAnd, BitOr, BitXor, Sub};

/// One 64-bit word in each lane. Sums wrap around.
pub(super) trait Words:
    Copy
    + Add<Output = Self>
    + Sub<Output = Self>
    + BitAnd<Output = Self>
    + BitOr<Output = Self>
    + BitXor<Output = Self>
{
    const LANES: usize;
    /// For how many rows of a matrix product the registers hold the sums.
    const ROWS: usize;
    /// One yes or no for each lane.
    type Mask: Copy;

    fn splat(x: u64) -> Self;
    /// The low and the high halves of [`Words::LANES`] numbers. [`place_of`] tells which number
    /// a lane holds.
    ///
    /// # Safety
    /// The numbers can be read.
    unsafe fn load(from: *const Binary128) -> (Self, Self);
    /// Writes numbers whose lanes have the order of [`Words::load`].
    ///
    /// # Safety
    /// The numbers can be written.
    unsafe fn store(low: Self, high: Self, to: *mut Binary128);
    /// [`Words::store`] past the caches.
    ///
    /// # Safety
    /// The numbers can be written, and their address is a multiple of 64.
    unsafe fn stream(low: Self, high: Self, to: *mut Binary128);
    /// Other threads that see later writes of this one also see those of [`Words::stream`].
    fn fence();
    /// # Safety
    /// [`Words::LANES`] words can be read.
    unsafe fn read(from: *const u64) -> Self;
    /// # Safety
    /// [`Words::LANES`] words can be written.
    unsafe fn write(self, to: *mut u64);
    /// Lane `i` gets the word of number `i` after [`Words::load`].
    fn sorted(self) -> Self;

    /// Shifts by numbers of bits. All bits are gone from 64 on.
    fn left_by(self, bits: Self) -> Self;
    fn right_by(self, bits: Self) -> Self;
    #[inline(always)]
    fn left(self, bits: u32) -> Self {
        self.left_by(Self::splat(bits.into()))
    }
    #[inline(always)]
    fn right(self, bits: u32) -> Self {
        self.right_by(Self::splat(bits.into()))
    }
    /// The low words of `(high, self) >> bits`, for less than 64 bits.
    fn funnel_right_by(self, high: Self, bits: Self) -> Self;
    /// The high words of `(self, low) << bits`, for less than 64 bits.
    fn funnel_left_by(self, low: Self, bits: Self) -> Self;
    #[inline(always)]
    fn funnel_right(self, high: Self, bits: u32) -> Self {
        self.funnel_right_by(high, Self::splat(bits.into()))
    }
    /// Shifts copies of the highest bit in.
    fn signed_right(self, bits: u32) -> Self;
    fn leading_zeros(self) -> Self;
    /// The smaller one of numbers below `2^32`.
    fn min(self, b: Self) -> Self;
    /// The larger one of any two numbers.
    fn max(self, b: Self) -> Self;
    /// `self - 1`, but zero stays. The numbers are below `2^16`.
    fn before(self) -> Self;

    fn lt(self, b: Self) -> Self::Mask;
    fn eq(self, b: Self) -> Self::Mask;
    fn both(a: Self::Mask, b: Self::Mask) -> Self::Mask;
    fn either(a: Self::Mask, b: Self::Mask) -> Self::Mask;
    fn select(mask: Self::Mask, yes: Self, no: Self) -> Self;
    /// Bit `i` belongs to lane `i`.
    fn bits(mask: Self::Mask) -> u32;
    #[inline(always)]
    fn is_zero(self) -> Self::Mask {
        self.eq(Self::splat(0))
    }
    /// Adds one where `mask` says yes.
    #[inline(always)]
    fn plus(self, mask: Self::Mask) -> Self {
        Self::select(mask, self + Self::splat(1), self)
    }

    /// Adds the lowest 52 bits of `a b`. Only the lowest 52 bits of the factors count.
    fn add_low(self, a: Self, b: Self) -> Self;
    /// Adds the other bits of `a b`, as numbers.
    fn add_high(self, a: Self, b: Self) -> Self;
    /// Adds `a b` to a sum of products, which only [`Words::parts`] can read. The factors are
    /// below `2^52`, and a sum has at most 1024 products.
    #[inline(always)]
    fn add_product(sum: (Self, Self), a: Self, b: Self) -> (Self, Self) {
        (sum.0.add_low(a, b), sum.1.add_high(a, b))
    }
    /// Two numbers below `2^63` with the weights 1 and `2^51`, whose sum is a sum of products.
    #[inline(always)]
    fn parts(sum: (Self, Self)) -> (Self, Self) {
        (sum.0, sum.1 + sum.1)
    }

    /// The nearest binary64 number to a signed integer. This and the next functions do not depend
    /// on the floating-point environment.
    fn float(self) -> Self;
    /// A binary64 number without its fraction.
    fn integer(self) -> Self;
    fn over(self, b: Self) -> Self;
    fn root(self) -> Self;
    /// `self - a b`, rounded once.
    fn minus_product(self, a: Self, b: Self) -> Self;
}

/// The number that a lane holds after [`Words::load`]. Neighbours come from the two halves of the
/// numbers.
#[inline(always)]
pub(super) const fn place_of(lane: usize, lanes: usize) -> usize {
    lane / 2 + lane % 2 * (lanes / 2)
}

/// [`Words::load`] of the first numbers of a slice, and of zeros after its last one.
#[inline(always)]
pub(super) fn load_first<W: Words>(numbers: &[Binary128]) -> (W, W) {
    if numbers.len() >= W::LANES {
        // Safety: the slice is long enough.
        return unsafe { W::load(numbers.as_ptr()) };
    }
    let mut some = [Binary128::ZERO; MOST_LANES];
    for (some, number) in some.iter_mut().zip(numbers) {
        *some = *number;
    }
    // Safety: no vector has more lanes.
    unsafe { W::load(some.as_ptr()) }
}

/// [`Words::store`] to the first numbers of a slice, as many as it has.
#[inline(always)]
pub(super) fn store_first<W: Words>((low, high): (W, W), numbers: &mut [Binary128]) {
    if numbers.len() >= W::LANES {
        // Safety: the slice is long enough.
        return unsafe { W::store(low, high, numbers.as_mut_ptr()) };
    }
    let mut some = [Binary128::ZERO; MOST_LANES];
    // Safety: no vector has more lanes.
    unsafe { W::store(low, high, some.as_mut_ptr()) };
    for (number, some) in numbers.iter_mut().zip(some) {
        *number = some;
    }
}

const MOST_LANES: usize = 8;

/// The words of a vector, and zeros after them.
#[inline(always)]
pub(super) fn each<W: Words>(x: W) -> [u64; MOST_LANES] {
    let mut words = [0; MOST_LANES];
    // Safety: no vector has more lanes.
    unsafe { x.write(words.as_mut_ptr()) };
    words
}

/// A single word, for CPUs without vectors.
#[derive(Clone, Copy)]
pub(super) struct Word(pub(super) u64);

macro_rules! word_operators {
    ($($op:ident $f:ident $function:path),*) => {
        $(impl $op for Word {
            type Output = Self;
            #[inline(always)]
            fn $f(self, b: Self) -> Self {
                Self($function(self.0, b.0))
            }
        })*
    };
}

word_operators!(Add add u64::wrapping_add, Sub sub u64::wrapping_sub, BitAnd bitand u64::bitand,
    BitOr bitor u64::bitor, BitXor bitxor u64::bitxor);

impl Word {
    /// The product of the lowest 52 bits.
    #[inline(always)]
    fn product(a: Self, b: Self) -> u128 {
        let word = (1 << 52) - 1;
        u128::from(a.0 & word) * u128::from(b.0 & word)
    }
    #[inline(always)]
    fn double(self, low: Self) -> u128 {
        (u128::from(self.0) << 64) | u128::from(low.0)
    }
    #[inline(always)]
    fn binary64(self) -> f64 {
        f64::from_bits(self.0)
    }
}

impl Words for Word {
    const LANES: usize = 1;
    const ROWS: usize = 1;
    type Mask = bool;

    #[inline(always)]
    fn splat(x: u64) -> Self {
        Self(x)
    }
    #[inline(always)]
    unsafe fn load(from: *const Binary128) -> (Self, Self) {
        // Safety: the caller vouches for one number.
        let number = unsafe { *from };
        (Self(number.lo), Self(number.hi))
    }
    #[inline(always)]
    unsafe fn store(low: Self, high: Self, to: *mut Binary128) {
        // Safety: the caller vouches for one number.
        unsafe { *to = Binary128::from_bits(low.0, high.0) }
    }
    #[inline(always)]
    unsafe fn stream(low: Self, high: Self, to: *mut Binary128) {
        // Safety: the caller vouches for one number.
        unsafe { Self::store(low, high, to) }
    }
    #[inline(always)]
    fn fence() {}
    #[inline(always)]
    unsafe fn read(from: *const u64) -> Self {
        // Safety: the caller vouches for one word.
        Self(unsafe { *from })
    }
    #[inline(always)]
    unsafe fn write(self, to: *mut u64) {
        // Safety: the caller vouches for one word.
        unsafe { *to = self.0 }
    }
    #[inline(always)]
    fn sorted(self) -> Self {
        self
    }

    #[inline(always)]
    fn left_by(self, bits: Self) -> Self {
        Self(if bits.0 < 64 { self.0 << bits.0 } else { 0 })
    }
    #[inline(always)]
    fn right_by(self, bits: Self) -> Self {
        Self(if bits.0 < 64 { self.0 >> bits.0 } else { 0 })
    }
    #[inline(always)]
    fn funnel_right_by(self, high: Self, bits: Self) -> Self {
        Self((high.double(self) >> (bits.0 % 64)) as u64)
    }
    #[inline(always)]
    fn funnel_left_by(self, low: Self, bits: Self) -> Self {
        Self(((self.double(low) << (bits.0 % 64)) >> 64) as u64)
    }
    #[inline(always)]
    fn signed_right(self, bits: u32) -> Self {
        Self((self.0 as i64 >> bits) as u64)
    }
    #[inline(always)]
    fn leading_zeros(self) -> Self {
        Self(self.0.leading_zeros().into())
    }
    #[inline(always)]
    fn min(self, b: Self) -> Self {
        Self(self.0.min(b.0))
    }
    #[inline(always)]
    fn max(self, b: Self) -> Self {
        Self(self.0.max(b.0))
    }
    #[inline(always)]
    fn before(self) -> Self {
        Self(self.0.saturating_sub(1))
    }

    #[inline(always)]
    fn lt(self, b: Self) -> bool {
        self.0 < b.0
    }
    #[inline(always)]
    fn eq(self, b: Self) -> bool {
        self.0 == b.0
    }
    #[inline(always)]
    fn both(a: bool, b: bool) -> bool {
        a & b
    }
    #[inline(always)]
    fn either(a: bool, b: bool) -> bool {
        a | b
    }
    #[inline(always)]
    fn select(mask: bool, yes: Self, no: Self) -> Self {
        if mask { yes } else { no }
    }
    #[inline(always)]
    fn bits(mask: bool) -> u32 {
        mask.into()
    }

    #[inline(always)]
    fn add_low(self, a: Self, b: Self) -> Self {
        self + Self(Self::product(a, b) as u64 & ((1 << 52) - 1))
    }
    #[inline(always)]
    fn add_high(self, a: Self, b: Self) -> Self {
        self + Self((Self::product(a, b) >> 52) as u64)
    }
    /// The sum has 128 bits.
    #[inline(always)]
    fn add_product(sum: (Self, Self), a: Self, b: Self) -> (Self, Self) {
        let sum = sum.1.double(sum.0) + u128::from(a.0) * u128::from(b.0);
        (Self(sum as u64), Self((sum >> 64) as u64))
    }
    #[inline(always)]
    fn parts(sum: (Self, Self)) -> (Self, Self) {
        (
            Self(sum.0.0 & ((1 << 51) - 1)),
            sum.0.funnel_right(sum.1, 51),
        )
    }

    #[inline(always)]
    fn float(self) -> Self {
        Self((self.0 as i64 as f64).to_bits())
    }
    #[inline(always)]
    fn integer(self) -> Self {
        Self(self.binary64() as i64 as u64)
    }
    #[inline(always)]
    fn over(self, b: Self) -> Self {
        Self((self.binary64() / b.binary64()).to_bits())
    }
    #[inline(always)]
    fn root(self) -> Self {
        Self(crate::siam::sqrt_f64(self.binary64()).to_bits())
    }
    #[inline(always)]
    fn minus_product(self, a: Self, b: Self) -> Self {
        let product = crate::eft::fma_f64(-a.binary64(), b.binary64(), self.binary64());
        Self(product.to_bits())
    }
}

/// Work that is written once for all kinds of vectors.
pub(super) trait Job {
    type Out;
    /// Without vectors.
    fn plain(self) -> Self::Out;
    fn run<W: Words>(self) -> Self::Out;
}

/// The instructions for vectors.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) enum Isa {
    Plain,
    #[cfg(all(feature = "std", target_arch = "x86_64"))]
    Avx512,
    /// Also products of 52-bit integers and shifts of two words.
    #[cfg(all(feature = "std", target_arch = "x86_64"))]
    Ifma,
}

impl Isa {
    /// Those that this CPU has, and the best one is the last.
    pub(super) fn all() -> impl DoubleEndedIterator<Item = Self> {
        #[cfg(not(all(feature = "std", target_arch = "x86_64")))]
        let vectors = [None; 2];
        #[cfg(all(feature = "std", target_arch = "x86_64"))]
        let vectors = {
            use std::is_x86_feature_detected as has;
            let foundation = has!("avx512f") && has!("avx512cd");
            let avx512 = foundation && has!("avx512bw") && has!("avx512dq");
            let ifma = avx512 && has!("avx512ifma") && has!("avx512vbmi2");
            [avx512.then_some(Self::Avx512), ifma.then_some(Self::Ifma)]
        };
        [Some(Self::Plain)].into_iter().chain(vectors).flatten()
    }

    /// The best one for [`super::Binary128Opts::tier`].
    pub(super) fn of(tier: u32) -> Self {
        Self::all()
            .rfind(|isa| tier == Tier::Auto as u32 || isa.tier() as u32 <= tier)
            .unwrap_or(Self::Plain)
    }

    pub(super) fn lanes(self) -> usize {
        match self {
            Self::Plain => 1,
            #[cfg(all(feature = "std", target_arch = "x86_64"))]
            Self::Avx512 | Self::Ifma => 8,
        }
    }

    pub(super) fn tier(self) -> Tier {
        match self {
            Self::Plain => Tier::Scalar,
            #[cfg(all(feature = "std", target_arch = "x86_64"))]
            Self::Avx512 | Self::Ifma => Tier::Avx512,
        }
    }

    pub(super) fn run<J: Job>(self, job: J) -> J::Out {
        match self {
            Self::Plain => job.plain(),
            // Safety: only `all` makes these values, after it has checked the CPU.
            #[cfg(all(feature = "std", target_arch = "x86_64"))]
            Self::Avx512 => unsafe { x86::run_avx512(job) },
            #[cfg(all(feature = "std", target_arch = "x86_64"))]
            Self::Ifma => unsafe { x86::run_ifma(job) },
        }
    }
}

#[cfg(all(feature = "std", target_arch = "x86_64"))]
mod x86 {
    use super::{Job, Words};
    use crate::binary128::Binary128;
    use core::arch::x86_64::*;
    use core::ops::{Add, BitAnd, BitOr, BitXor, Sub};

    // Safety of the intrinsics in this module: only the functions at the end create vectors, and
    // their callers check the CPU.

    /// Eight lanes. `NEW` tells whether the CPU has AVX-512 IFMA and VBMI2.
    #[derive(Clone, Copy)]
    pub(super) struct Zmm<const NEW: bool>(__m512i);

    macro_rules! operators {
        ($($op:ident $f:ident $intrinsic:ident),*) => {
            $(impl<const NEW: bool> $op for Zmm<NEW> {
                type Output = Self;
                #[inline(always)]
                fn $f(self, b: Self) -> Self {
                    Self(unsafe { $intrinsic(self.0, b.0) })
                }
            })*
        };
    }

    operators!(Add add _mm512_add_epi64, Sub sub _mm512_sub_epi64, BitAnd bitand _mm512_and_si512,
        BitOr bitor _mm512_or_si512, BitXor bitxor _mm512_xor_si512);

    /// The product of two integers below `2^52` is cut into two numbers by sums with these: its
    /// high part is in the last bits of a number that is at least the first one, and its low part
    /// in those of one that is at least the second.
    const SPLIT_HIGH: u64 = (1023 + 104) << 52;
    const SPLIT_LOW: u64 = (1023 + 52) << 52;

    const NEAREST: i32 = _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC;
    const CHOP: i32 = _MM_FROUND_TO_ZERO | _MM_FROUND_NO_EXC;

    impl<const NEW: bool> Zmm<NEW> {
        #[inline(always)]
        fn of(numbers: __m512d) -> Self {
            Self(unsafe { _mm512_castpd_si512(numbers) })
        }
        #[inline(always)]
        fn binary64(self) -> __m512d {
            unsafe { _mm512_castsi512_pd(self.0) }
        }

        /// `a b` without its lowest 52 bits, plus the number [`SPLIT_HIGH`], and the factors.
        #[inline(always)]
        fn high_part(a: Self, b: Self) -> (__m512d, __m512d, __m512d) {
            let word = Self::splat((1 << 52) - 1);
            let (a, b) = ((a & word).float().binary64(), (b & word).float().binary64());
            let split = Self::splat(SPLIT_HIGH).binary64();
            (unsafe { _mm512_fmadd_round_pd::<CHOP>(a, b, split) }, a, b)
        }
    }

    impl<const NEW: bool> Words for Zmm<NEW> {
        const LANES: usize = 8;
        const ROWS: usize = 2;
        type Mask = __mmask8;

        #[inline(always)]
        fn splat(x: u64) -> Self {
            Self(unsafe { _mm512_set1_epi64(x as i64) })
        }
        #[inline(always)]
        unsafe fn load(from: *const Binary128) -> (Self, Self) {
            // Safety: the caller vouches for eight numbers, which are two vectors.
            unsafe {
                let first = _mm512_loadu_si512(from.cast());
                let second = _mm512_loadu_si512(from.add(4).cast());
                (
                    Self(_mm512_unpacklo_epi64(first, second)),
                    Self(_mm512_unpackhi_epi64(first, second)),
                )
            }
        }
        #[inline(always)]
        unsafe fn store(low: Self, high: Self, to: *mut Binary128) {
            // Safety: the caller vouches for eight numbers, which are two vectors.
            unsafe {
                _mm512_storeu_si512(to.cast(), _mm512_unpacklo_epi64(low.0, high.0));
                _mm512_storeu_si512(to.add(4).cast(), _mm512_unpackhi_epi64(low.0, high.0));
            }
        }
        #[inline(always)]
        unsafe fn stream(low: Self, high: Self, to: *mut Binary128) {
            // Safety: the caller vouches for eight numbers and their address.
            unsafe {
                _mm512_stream_si512(to.cast(), _mm512_unpacklo_epi64(low.0, high.0));
                _mm512_stream_si512(to.add(4).cast(), _mm512_unpackhi_epi64(low.0, high.0));
            }
        }
        #[inline(always)]
        fn fence() {
            unsafe { _mm_sfence() }
        }
        #[inline(always)]
        unsafe fn read(from: *const u64) -> Self {
            // Safety: the caller vouches for eight words.
            Self(unsafe { _mm512_loadu_si512(from.cast()) })
        }
        #[inline(always)]
        unsafe fn write(self, to: *mut u64) {
            // Safety: the caller vouches for eight words.
            unsafe { _mm512_storeu_si512(to.cast(), self.0) }
        }
        #[inline(always)]
        fn sorted(self) -> Self {
            Self(unsafe {
                _mm512_permutexvar_epi64(_mm512_setr_epi64(0, 2, 4, 6, 1, 3, 5, 7), self.0)
            })
        }

        #[inline(always)]
        fn left_by(self, bits: Self) -> Self {
            Self(unsafe { _mm512_sllv_epi64(self.0, bits.0) })
        }
        #[inline(always)]
        fn right_by(self, bits: Self) -> Self {
            Self(unsafe { _mm512_srlv_epi64(self.0, bits.0) })
        }
        #[inline(always)]
        fn funnel_right_by(self, high: Self, bits: Self) -> Self {
            if NEW {
                Self(unsafe { _mm512_shrdv_epi64(self.0, high.0, bits.0) })
            } else {
                self.right_by(bits) | high.left_by(Self::splat(64) - bits)
            }
        }
        #[inline(always)]
        fn funnel_left_by(self, low: Self, bits: Self) -> Self {
            if NEW {
                Self(unsafe { _mm512_shldv_epi64(self.0, low.0, bits.0) })
            } else {
                self.left_by(bits) | low.right_by(Self::splat(64) - bits)
            }
        }
        #[inline(always)]
        fn signed_right(self, bits: u32) -> Self {
            Self(unsafe { _mm512_srav_epi64(self.0, Self::splat(bits.into()).0) })
        }
        #[inline(always)]
        fn leading_zeros(self) -> Self {
            Self(unsafe { _mm512_lzcnt_epi64(self.0) })
        }
        #[inline(always)]
        fn min(self, b: Self) -> Self {
            Self(unsafe { _mm512_min_epu32(self.0, b.0) })
        }
        #[inline(always)]
        fn max(self, b: Self) -> Self {
            Self(unsafe { _mm512_max_epu64(self.0, b.0) })
        }
        #[inline(always)]
        fn before(self) -> Self {
            Self(unsafe { _mm512_subs_epu16(self.0, Self::splat(1).0) })
        }

        #[inline(always)]
        fn lt(self, b: Self) -> __mmask8 {
            unsafe { _mm512_cmplt_epu64_mask(self.0, b.0) }
        }
        #[inline(always)]
        fn eq(self, b: Self) -> __mmask8 {
            unsafe { _mm512_cmpeq_epi64_mask(self.0, b.0) }
        }
        #[inline(always)]
        fn both(a: __mmask8, b: __mmask8) -> __mmask8 {
            a & b
        }
        #[inline(always)]
        fn either(a: __mmask8, b: __mmask8) -> __mmask8 {
            a | b
        }
        #[inline(always)]
        fn select(mask: __mmask8, yes: Self, no: Self) -> Self {
            Self(unsafe { _mm512_mask_blend_epi64(mask, no.0, yes.0) })
        }
        #[inline(always)]
        fn bits(mask: __mmask8) -> u32 {
            mask.into()
        }

        #[inline(always)]
        fn add_low(self, a: Self, b: Self) -> Self {
            if NEW {
                return Self(unsafe { _mm512_madd52lo_epu64(self.0, a.0, b.0) });
            }
            let (high, a, b) = Self::high_part(a, b);
            // Both steps are exact.
            let split = Self::splat(SPLIT_HIGH + 1).binary64();
            let low = unsafe {
                let rest = _mm512_sub_round_pd::<CHOP>(split, high);
                _mm512_fmadd_round_pd::<CHOP>(a, b, rest)
            };
            self + Self::of(low) - Self::splat(SPLIT_LOW)
        }
        #[inline(always)]
        fn add_high(self, a: Self, b: Self) -> Self {
            if NEW {
                return Self(unsafe { _mm512_madd52hi_epu64(self.0, a.0, b.0) });
            }
            let (high, ..) = Self::high_part(a, b);
            self + Self::of(high) - Self::splat(SPLIT_HIGH)
        }

        #[inline(always)]
        fn float(self) -> Self {
            Self::of(unsafe { _mm512_cvt_roundepi64_pd::<NEAREST>(self.0) })
        }
        #[inline(always)]
        fn integer(self) -> Self {
            Self(unsafe { _mm512_cvtt_roundpd_epi64::<_MM_FROUND_NO_EXC>(self.binary64()) })
        }
        #[inline(always)]
        fn over(self, b: Self) -> Self {
            Self::of(unsafe { _mm512_div_round_pd::<NEAREST>(self.binary64(), b.binary64()) })
        }
        #[inline(always)]
        fn root(self) -> Self {
            Self::of(unsafe { _mm512_sqrt_round_pd::<NEAREST>(self.binary64()) })
        }
        #[inline(always)]
        fn minus_product(self, a: Self, b: Self) -> Self {
            let (a, b, c) = (a.binary64(), b.binary64(), self.binary64());
            Self::of(unsafe { _mm512_fnmadd_round_pd::<NEAREST>(a, b, c) })
        }
    }

    #[target_feature(enable = "avx512f,avx512cd,avx512bw,avx512dq")]
    pub(super) unsafe fn run_avx512<J: Job>(job: J) -> J::Out {
        job.run::<Zmm<false>>()
    }

    #[target_feature(enable = "avx512f,avx512cd,avx512bw,avx512dq,avx512ifma,avx512vbmi2")]
    pub(super) unsafe fn run_ifma<J: Job>(job: J) -> J::Out {
        job.run::<Zmm<true>>()
    }
}
