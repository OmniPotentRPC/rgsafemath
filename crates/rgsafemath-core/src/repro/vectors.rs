// MIT License
// Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>

//! Vectors that round to the nearest number.
//!
//! An instruction of AVX-512F can name its rounding itself. It then ignores the rounding of the
//! thread and raises no exception, and only the treatment of subnormal numbers is left to the
//! thread. A look at the control register takes longer than a short sum, so the kernels in
//! [`windows`](super::windows) do without it. All other vectors need the default environment.

use super::windows::LEAST;
use crate::environment::in_default;
use crate::lanes::Lanes;
use crate::lanes::packed::{Eight, Four, Job, dispatch};

pub(super) const SIGN: u64 = 1 << 63;
/// The bits of the exponent.
pub(super) const FIELD: u64 = 0x7ff << 52;

/// `N` numbers in a register. Every operation rounds to the nearest number.
pub(super) trait Vector<const N: usize>: Copy {
    /// Bits for each lane. Where a thread takes subnormal numbers for zeros, they must be integers:
    /// the compiler can turn a test for zero into a comparison of numbers if it knows some with
    /// these bits.
    type Notes: Copy;

    /// Whether subnormal numbers count in this thread.
    fn subnormals_count() -> bool;

    fn splat_bits(bits: u64) -> Self;
    fn load(from: &[f64; N]) -> Self;
    /// The numbers of `x` behind the last whole group of `A` vectors, then zeros.
    fn rest<const A: usize>(x: &[f64]) -> [Self; A];
    /// The exponent of the largest number, as a power of two in every lane. Its field is at least
    /// [`LEAST`].
    fn largest(x: &[f64]) -> Self;
    /// [`Self::largest`] of the products of two slices of the same length.
    fn largest_product(x: &[f64], y: &[f64]) -> Self;

    /// The bits of the first lane.
    fn first(self) -> u64;
    /// Adds an integer to the bits of each lane.
    fn add_bits(self, bits: u64) -> Self;

    fn add(self, b: Self) -> Self;
    fn sub(self, b: Self) -> Self;
    /// `self * b + c`
    fn fma(self, b: Self, c: Self) -> Self;
    /// The same as [`Self::add`]. Some CPUs add and multiply in different units, and this one
    /// goes to the units for products.
    #[inline(always)]
    fn add_too(self, b: Self) -> Self {
        self.add(b)
    }
    /// [`Self::add_too`] for a difference.
    #[inline(always)]
    fn sub_too(self, b: Self) -> Self {
        self.sub(b)
    }

    fn no_notes() -> Self::Notes;
    /// Adds the bits of `a ^ b` to the notes, or those of the integer `a - b`.
    fn note(notes: Self::Notes, a: Self, b: Self) -> Self::Notes;
    /// Whether there is a note on one of the bits in `mask`, in any lane.
    fn has_notes(notes: Self::Notes, mask: u64) -> bool;

    /// The sums over the lanes of `a` and of `b`.
    fn sums(a: Self, b: Self) -> (f64, f64);
    /// `a + b`
    fn plus(a: f64, b: f64) -> f64;
    /// `a * b`
    fn times(a: f64, b: f64) -> f64;
}

/// A computation on these vectors. As in a [`Job`], `run` and all functions on vectors that it
/// calls must be `#[inline(always)]`.
pub(super) trait Work {
    type Out;
    /// `V` holds eight numbers, and `S` one. The registers have room for `A` sums in `V`.
    fn run<V: Vector<8>, S: Vector<1>, const A: usize>(self) -> Self::Out;
}

/// Runs work in the environment of the thread if the vectors round by themselves, or else in the
/// default one.
#[inline(always)]
pub(super) fn run<W: Work>(work: W) -> W::Out {
    #[cfg(all(feature = "std", target_arch = "x86_64"))]
    if x86::exist() {
        // Safety: the CPU has AVX-512F and AVX-512DQ.
        return unsafe { x86::run(work) };
    }
    in_default(|| dispatch(OnLanes(work)))
}

/// Runs work that needs the default environment in any case, and is in it.
#[inline(always)]
pub(super) fn run_in_default<W: Work>(work: W) -> W::Out {
    #[cfg(all(feature = "std", target_arch = "x86_64"))]
    if x86::exist() {
        // Safety: the CPU has AVX-512F and AVX-512DQ.
        return unsafe { x86::run(work) };
    }
    dispatch(OnLanes(work))
}

/// Work on the vectors of [`crate::lanes`].
#[derive(Clone, Copy)]
pub(super) struct OnLanes<W>(pub(super) W);

impl<W: Work> Job for OnLanes<W> {
    type Out = W::Out;
    #[inline(always)]
    fn run<E: Eight>(self) -> W::Out {
        self.0.run::<InDefault<E>, InDefault<f64>, 2>()
    }
}

/// The vectors of [`crate::lanes`], or a single number. They need the default environment.
#[derive(Clone, Copy)]
struct InDefault<L>(L);

macro_rules! in_default_environment {
    () => {
        type Notes = Self;
        #[inline(always)]
        fn subnormals_count() -> bool {
            true
        }
        #[inline(always)]
        fn splat_bits(bits: u64) -> Self {
            Self(Lanes::splat_bits(bits))
        }
        #[inline(always)]
        fn largest(x: &[f64]) -> Self {
            let mut most = LEAST << 53;
            for x in x {
                most = u64::max(most, x.to_bits() << 1);
            }
            Self::splat_bits(most >> 1 & FIELD)
        }
        #[inline(always)]
        fn largest_product(x: &[f64], y: &[f64]) -> Self {
            let mut most = LEAST << 53;
            for (x, y) in x.iter().zip(y) {
                most = u64::max(most, (x * y).to_bits() << 1);
            }
            Self::splat_bits(most >> 1 & FIELD)
        }
        #[inline(always)]
        fn add_bits(self, bits: u64) -> Self {
            Self(self.0.add_bits(Lanes::splat_bits(bits)))
        }
        #[inline(always)]
        fn add(self, b: Self) -> Self {
            Self(self.0 + b.0)
        }
        #[inline(always)]
        fn sub(self, b: Self) -> Self {
            Self(self.0 - b.0)
        }
        #[inline(always)]
        fn fma(self, b: Self, c: Self) -> Self {
            Self(self.0.fma(b.0, c.0))
        }
        // A note is a zero, because these vectors have `a & !b` and no `a | b`.
        #[inline(always)]
        fn no_notes() -> Self {
            Self::splat_bits(u64::MAX)
        }
        #[inline(always)]
        fn note(notes: Self, a: Self, b: Self) -> Self {
            Self(notes.0.and_not(a.0.sub_bits_lanes(b.0)))
        }
        #[inline(always)]
        fn plus(a: f64, b: f64) -> f64 {
            a + b
        }
        #[inline(always)]
        fn times(a: f64, b: f64) -> f64 {
            a * b
        }
    };
}

impl<E: Eight> Vector<8> for InDefault<E> {
    in_default_environment!();
    #[inline(always)]
    fn load(from: &[f64; 8]) -> Self {
        Self(E::load(from))
    }
    #[inline(always)]
    fn rest<const A: usize>(x: &[f64]) -> [Self; A] {
        let mut all = [Self(E::splat(0.0)); A];
        let (blocks, last) = x[x.len() - x.len() % (8 * A)..].as_chunks::<8>();
        for (v, block) in all.iter_mut().zip(blocks) {
            *v = Self::load(block);
        }
        if !last.is_empty() {
            all[blocks.len()] = Self(if let Some(eight) = x.last_chunk() {
                // The last eight numbers without those that another vector has.
                E::load(eight).and(E::last(last.len()))
            } else {
                let mut eight = [0.0; 8];
                for (to, from) in eight.iter_mut().zip(last) {
                    *to = *from;
                }
                E::load(&eight)
            });
        }
        all
    }
    #[inline(always)]
    fn first(self) -> u64 {
        self.0.halves()[0].array()[0].to_bits()
    }
    #[inline(always)]
    fn has_notes(notes: Self, mask: u64) -> bool {
        let [low, high] = notes.0.halves();
        let [a, b, c, d] = low.and(high).array();
        !(a.to_bits() & b.to_bits() & c.to_bits() & d.to_bits()) & mask != 0
    }
    #[inline(always)]
    fn sums(a: Self, b: Self) -> (f64, f64) {
        #[inline(always)]
        fn sum<E: Eight>(v: E) -> f64 {
            let [low, high] = v.halves();
            let [a, b, c, d] = (low + high).array();
            (a + b) + (c + d)
        }
        (sum(a.0), sum(b.0))
    }
}

impl Vector<1> for InDefault<f64> {
    in_default_environment!();
    #[inline(always)]
    fn load(&[x]: &[f64; 1]) -> Self {
        Self(x)
    }
    #[inline(always)]
    fn rest<const A: usize>(x: &[f64]) -> [Self; A] {
        let mut all = [Self(0.0); A];
        for (v, x) in all.iter_mut().zip(&x[x.len() - x.len() % A..]) {
            *v = Self(*x);
        }
        all
    }
    #[inline(always)]
    fn first(self) -> u64 {
        self.0.to_bits()
    }
    #[inline(always)]
    fn has_notes(notes: Self, mask: u64) -> bool {
        !notes.0.to_bits() & mask != 0
    }
    #[inline(always)]
    fn sums(a: Self, b: Self) -> (f64, f64) {
        (a.0, b.0)
    }
}

#[cfg(all(feature = "std", target_arch = "x86_64"))]
pub(super) mod x86 {
    use super::{FIELD, LEAST, Vector, Work};
    use core::arch::x86_64::*;

    // Safety of the intrinsics in this module: only `run` creates vectors, and its callers check
    // the CPU. Loads go through references to arrays, or a mask keeps them inside a slice.

    /// To the nearest number, and without exceptions.
    const NEAREST: i32 = _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC;

    /// Whether the CPU has these vectors.
    #[inline(always)]
    pub(in crate::repro) fn exist() -> bool {
        std::is_x86_feature_detected!("avx512f") && std::is_x86_feature_detected!("avx512dq")
    }

    /// # Safety
    /// The CPU must have AVX-512F and AVX-512DQ.
    #[target_feature(enable = "avx512f", enable = "avx512dq")]
    pub(in crate::repro) unsafe fn run<W: Work>(work: W) -> W::Out {
        work.run::<Zmm, Xmm, 4>()
    }

    /// Eight numbers.
    #[derive(Clone, Copy)]
    struct Zmm(__m512d);

    /// One number.
    #[derive(Clone, Copy)]
    struct Xmm(__m128d);

    /// The CPU tells whether the smallest number is a zero. That depends on the thread.
    #[inline(always)]
    fn smallest_is_not_zero() -> bool {
        const POSITIVE_OR_NEGATIVE_ZERO: i32 = 0x06;
        static SMALLEST: f64 = f64::from_bits(1);
        // Safety: the address is that of a number. The compiler does not know what is there, so
        // it cannot give the answer itself.
        unsafe {
            let smallest = _mm_set_sd((&raw const SMALLEST).read_volatile());
            _mm_fpclass_sd_mask::<POSITIVE_OR_NEGATIVE_ZERO>(smallest) == 0
        }
    }

    macro_rules! on_single_numbers {
        () => {
            #[inline(always)]
            fn subnormals_count() -> bool {
                smallest_is_not_zero()
            }
            #[inline(always)]
            fn plus(a: f64, b: f64) -> f64 {
                unsafe {
                    let sum = _mm_add_round_sd::<NEAREST>(_mm_set_sd(a), _mm_set_sd(b));
                    _mm_cvtsd_f64(sum)
                }
            }
            #[inline(always)]
            fn times(a: f64, b: f64) -> f64 {
                unsafe {
                    let product = _mm_mul_round_sd::<NEAREST>(_mm_set_sd(a), _mm_set_sd(b));
                    _mm_cvtsd_f64(product)
                }
            }
        };
    }

    impl Zmm {
        /// The larger bits of `self` and those of `b` without its sign. Only the highest 32 bits
        /// of a lane matter, which have the exponent.
        #[inline(always)]
        fn larger(self, b: __m512d) -> Self {
            unsafe {
                let magnitude = _mm512_set1_epi64(i64::MAX);
                let b = _mm512_and_si512(_mm512_castpd_si512(b), magnitude);
                let most = _mm512_max_epu32(_mm512_castpd_si512(self.0), b);
                Self(_mm512_castsi512_pd(most))
            }
        }

        /// The largest exponent in every lane.
        #[inline(always)]
        fn exponent(self) -> Self {
            unsafe {
                let v = _mm512_castpd_si512(self.0);
                let v = _mm512_max_epu32(v, _mm512_shuffle_i64x2::<0b01_00_11_10>(v, v));
                let v = _mm512_max_epu32(v, _mm512_permutex_epi64::<0b01_00_11_10>(v));
                let v = _mm512_max_epu32(v, _mm512_shuffle_epi32::<0b01_00_11_10>(v));
                let field = _mm512_set1_epi64(FIELD as i64);
                Self(_mm512_castsi512_pd(_mm512_and_si512(v, field)))
            }
        }
    }

    impl Vector<8> for Zmm {
        type Notes = __m512i;
        on_single_numbers!();
        #[inline(always)]
        fn splat_bits(bits: u64) -> Self {
            Self(unsafe { _mm512_set1_pd(f64::from_bits(bits)) })
        }
        #[inline(always)]
        fn load(from: &[f64; 8]) -> Self {
            Self(unsafe { _mm512_loadu_pd(from.as_ptr()) })
        }
        #[inline(always)]
        fn rest<const A: usize>(x: &[f64]) -> [Self; A] {
            const { assert!(A <= 8) };
            let count = x.len() % (8 * A);
            let from = x[x.len() - count..].as_ptr();
            let mask = (1_u64 << count) - 1;
            let mut all = [Self::splat_bits(0); A];
            for (k, v) in all.iter_mut().enumerate() {
                let mask = (mask >> (8 * k)) as u8;
                // Safety: the mask has a bit for each number that is left.
                *v = Self(unsafe { _mm512_maskz_loadu_pd(mask, from.wrapping_add(8 * k)) });
            }
            all
        }
        #[inline(always)]
        fn largest(x: &[f64]) -> Self {
            let mut most = Self::splat_bits(LEAST << 52);
            for block in x.as_chunks::<8>().0 {
                most = most.larger(Self::load(block).0);
            }
            let [rest] = Self::rest(x);
            most.larger(rest.0).exponent()
        }
        #[inline(always)]
        fn largest_product(x: &[f64], y: &[f64]) -> Self {
            #[inline(always)]
            fn product(a: Zmm, b: Zmm) -> __m512d {
                unsafe { _mm512_mul_round_pd::<NEAREST>(a.0, b.0) }
            }
            let mut most = Self::splat_bits(LEAST << 52);
            for (x, y) in x.as_chunks::<8>().0.iter().zip(y.as_chunks::<8>().0) {
                most = most.larger(product(Self::load(x), Self::load(y)));
            }
            let ([x], [y]) = (Self::rest(x), Self::rest(y));
            most.larger(product(x, y)).exponent()
        }
        #[inline(always)]
        fn first(self) -> u64 {
            unsafe { _mm512_cvtsd_f64(self.0) }.to_bits()
        }
        #[inline(always)]
        fn add_bits(self, bits: u64) -> Self {
            unsafe {
                let sum =
                    _mm512_add_epi64(_mm512_castpd_si512(self.0), _mm512_set1_epi64(bits as i64));
                Self(_mm512_castsi512_pd(sum))
            }
        }

        #[inline(always)]
        fn add(self, b: Self) -> Self {
            Self(unsafe { _mm512_add_round_pd::<NEAREST>(self.0, b.0) })
        }
        #[inline(always)]
        fn sub(self, b: Self) -> Self {
            Self(unsafe { _mm512_sub_round_pd::<NEAREST>(self.0, b.0) })
        }
        #[inline(always)]
        fn fma(self, b: Self, c: Self) -> Self {
            Self(unsafe { _mm512_fmadd_round_pd::<NEAREST>(self.0, b.0, c.0) })
        }
        #[inline(always)]
        fn add_too(self, b: Self) -> Self {
            Self(unsafe { _mm512_fmadd_round_pd::<NEAREST>(self.0, _mm512_set1_pd(1.0), b.0) })
        }
        #[inline(always)]
        fn sub_too(self, b: Self) -> Self {
            Self(unsafe { _mm512_fmsub_round_pd::<NEAREST>(self.0, _mm512_set1_pd(1.0), b.0) })
        }

        #[inline(always)]
        fn no_notes() -> __m512i {
            unsafe { _mm512_setzero_si512() }
        }
        #[inline(always)]
        fn note(notes: __m512i, a: Self, b: Self) -> __m512i {
            const OR_XOR: i32 = 0xf6;
            unsafe {
                let (a, b) = (_mm512_castpd_si512(a.0), _mm512_castpd_si512(b.0));
                _mm512_ternarylogic_epi64::<OR_XOR>(notes, a, b)
            }
        }
        #[inline(always)]
        fn has_notes(notes: __m512i, mask: u64) -> bool {
            unsafe { _mm512_test_epi64_mask(notes, _mm512_set1_epi64(mask as i64)) != 0 }
        }

        #[inline(always)]
        fn sums(a: Self, b: Self) -> (f64, f64) {
            unsafe {
                let low = Self(_mm512_shuffle_f64x2::<0b01_00_01_00>(a.0, b.0));
                let v = low.add(Self(_mm512_shuffle_f64x2::<0b11_10_11_10>(a.0, b.0)));
                let v = v.add(Self(_mm512_permutex_pd::<0b01_00_11_10>(v.0)));
                let v = v.add(Self(_mm512_permute_pd::<0b0101_0101>(v.0))).0;
                (
                    _mm512_cvtsd_f64(v),
                    _mm256_cvtsd_f64(_mm512_extractf64x4_pd::<1>(v)),
                )
            }
        }
    }

    impl Xmm {
        #[inline(always)]
        fn larger(self, b: __m128d) -> Self {
            unsafe {
                let magnitude = _mm_set1_epi64x(i64::MAX);
                let b = _mm_and_si128(_mm_castpd_si128(b), magnitude);
                Self(_mm_castsi128_pd(_mm_max_epu32(_mm_castpd_si128(self.0), b)))
            }
        }

        #[inline(always)]
        fn exponent(self) -> Self {
            Self::splat_bits(self.first() & FIELD)
        }
    }

    impl Vector<1> for Xmm {
        type Notes = __m128i;
        on_single_numbers!();
        #[inline(always)]
        fn splat_bits(bits: u64) -> Self {
            Self(unsafe { _mm_set_sd(f64::from_bits(bits)) })
        }
        #[inline(always)]
        fn load(from: &[f64; 1]) -> Self {
            Self(unsafe { _mm_load_sd(from.as_ptr()) })
        }
        #[inline(always)]
        fn rest<const A: usize>(x: &[f64]) -> [Self; A] {
            let mut all = [Self::splat_bits(0); A];
            for (v, x) in all.iter_mut().zip(x[x.len() - x.len() % A..].as_chunks().0) {
                *v = Self::load(x);
            }
            all
        }
        #[inline(always)]
        fn largest(x: &[f64]) -> Self {
            let mut most = Self::splat_bits(LEAST << 52);
            for x in x.as_chunks().0 {
                most = most.larger(Self::load(x).0);
            }
            most.exponent()
        }
        #[inline(always)]
        fn largest_product(x: &[f64], y: &[f64]) -> Self {
            let mut most = Self::splat_bits(LEAST << 52);
            for (x, y) in x.as_chunks().0.iter().zip(y.as_chunks().0) {
                let (x, y) = (Self::load(x), Self::load(y));
                most = most.larger(unsafe { _mm_mul_round_sd::<NEAREST>(x.0, y.0) });
            }
            most.exponent()
        }
        #[inline(always)]
        fn first(self) -> u64 {
            unsafe { _mm_cvtsd_f64(self.0) }.to_bits()
        }
        #[inline(always)]
        fn add_bits(self, bits: u64) -> Self {
            unsafe {
                let sum = _mm_add_epi64(_mm_castpd_si128(self.0), _mm_set1_epi64x(bits as i64));
                Self(_mm_castsi128_pd(sum))
            }
        }

        #[inline(always)]
        fn add(self, b: Self) -> Self {
            Self(unsafe { _mm_add_round_sd::<NEAREST>(self.0, b.0) })
        }
        #[inline(always)]
        fn sub(self, b: Self) -> Self {
            Self(unsafe { _mm_sub_round_sd::<NEAREST>(self.0, b.0) })
        }
        #[inline(always)]
        fn fma(self, b: Self, c: Self) -> Self {
            Self(unsafe { _mm_fmadd_round_sd::<NEAREST>(self.0, b.0, c.0) })
        }

        #[inline(always)]
        fn no_notes() -> __m128i {
            unsafe { _mm_setzero_si128() }
        }
        #[inline(always)]
        fn note(notes: __m128i, a: Self, b: Self) -> __m128i {
            unsafe {
                let bits = _mm_xor_si128(_mm_castpd_si128(a.0), _mm_castpd_si128(b.0));
                _mm_or_si128(notes, bits)
            }
        }
        #[inline(always)]
        fn has_notes(notes: __m128i, mask: u64) -> bool {
            unsafe { _mm_cvtsi128_si64(notes) as u64 & mask != 0 }
        }

        #[inline(always)]
        fn sums(a: Self, b: Self) -> (f64, f64) {
            unsafe { (_mm_cvtsd_f64(a.0), _mm_cvtsd_f64(b.0)) }
        }
    }
}
