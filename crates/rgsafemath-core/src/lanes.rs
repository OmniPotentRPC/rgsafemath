// MIT License
// Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>

//! One kernel body for a single binary64 and for SIMD vectors of them.
//!
//! A kernel written over [`Lanes`] compiles to the scalar function and to its AVX2,
//! AVX-512F, AArch64 NEON, and WebAssembly simd128 slices. Every lane goes through the same
//! IEEE-754 operations in the same order, so a slice returns the bits of the scalar
//! function.
//!
//! Vector code here and in the kernels consists of `#[inline(always)]` functions. A closure,
//! or a library function such as `array::map`, does not have the target features of its
//! caller. It would stay a call, and each of its intrinsics another one.

use core::ops::{Add, Div, Mul, Neg, Range, Sub};

use crate::eft::{fma_f64, two_prod_fma};
use crate::shared::for_numbers;

pub mod batched;
pub mod packed;
pub(crate) mod raised;
pub mod sum;

pub use packed::{Eight, Four, Job, Job4, dispatch, dispatch4, fused};

mod sealed {
    /// Thirty-two double-double values, once as pairs and once as two rows.
    #[repr(C, align(64))]
    pub struct Table32 {
        pub(crate) pairs: [[f64; 2]; 32],
        pub(crate) rows: [[f64; 32]; 2],
    }

    impl Table32 {
        pub(crate) const fn new(bits: &[(u64, u64); 32]) -> Self {
            let (mut pairs, mut rows) = ([[0.0; 2]; 32], [[0.0; 32]; 2]);
            let mut j = 0;
            while j < 32 {
                pairs[j] = [f64::from_bits(bits[j].0), f64::from_bits(bits[j].1)];
                [rows[0][j], rows[1][j]] = pairs[j];
                j += 1;
            }
            Self { pairs, rows }
        }
    }

    /// One hundred twenty-eight values, stored as three rows for a gather.
    ///
    /// A 32-entry table fits in a permute. This one does not, so each lane gathers its entry.
    #[repr(C, align(64))]
    pub struct Table128 {
        pub(crate) inv: [f64; 128],
        pub(crate) hi: [f64; 128],
        pub(crate) lo: [f64; 128],
    }

    pub trait Sealed: Sized {
        /// The `table` entry, high and low part, whose index is in bits 0 to 4 of `bits`.
        fn lookup32(bits: Self, table: &'static Table32) -> (Self, Self);
        /// The `table` entry, three parts, whose index is in bits 0 to 6 of `bits`.
        fn lookup128(bits: Self, table: &'static Table128) -> (Self, Self, Self);
    }
}

pub(crate) use sealed::{Sealed as TableLanes, Table32, Table128};

/// One binary64 or a vector of them. Arithmetic acts on each lane.
///
/// Methods with a `bits` argument read integer fields from the lowest mantissa bits of
/// `bits`. A sum such as `x + 1.5 * 2^52` leaves the rounded `x` there.
pub trait Lanes:
    sealed::Sealed
    + Copy
    + Add<Output = Self>
    + Sub<Output = Self>
    + Mul<Output = Self>
    + Div<Output = Self>
    + Neg<Output = Self>
{
    /// The same value in every lane.
    fn splat(v: f64) -> Self;
    /// [`Lanes::splat`] of a bit pattern.
    #[inline(always)]
    fn splat_bits(bits: u64) -> Self {
        Self::splat(f64::from_bits(bits))
    }
    /// `self * b + c`, rounded once.
    fn fma(self, b: Self, c: Self) -> Self;
    /// `self * b` as an exact sum of the rounded product and its error.
    #[inline(always)]
    fn two_prod(self, b: Self) -> (Self, Self) {
        let p = self * b;
        (p, self.fma(b, -p))
    }
    fn abs(self) -> Self;
    /// Correctly rounded square root.
    fn sqrt(self) -> Self;
    /// `+0.0` in the lanes with `key < limit`, `self` in the others.
    fn zero_where_below(self, key: Self, limit: f64) -> Self;

    // Range tests leave their answer in the sign bit of each lane. They are integer
    // operations, which do not compete with the multiplications of the kernel for the
    // floating-point units, and one branch then settles any number of lanes.

    /// `self.to_bits() - bits` modulo `2^64`. For a lane without a sign, the sign bit of the
    /// result tells whether the lane is below `f64::from_bits(bits)`.
    fn sub_bits(self, bits: u64) -> Self;
    /// Sets the sign bit in the lanes with `|lane| <= limit`. A NaN clears it.
    #[inline(always)]
    fn abs_within(self, limit: f64) -> Self {
        self.abs().sub_bits(limit.to_bits() + 1)
    }
    /// `self & b`, bit by bit.
    fn and(self, b: Self) -> Self;
    /// `self & !b`, bit by bit.
    fn and_not(self, b: Self) -> Self;
    /// Whether the sign bit is set in every lane.
    fn all_negative(self) -> bool;
    /// Whether every pair of corresponding lanes compares equal.
    fn all_equal(self, rhs: Self) -> bool;

    /// `odd` in the lanes with bit 0 of `bits` set, `even` in the others.
    fn blend(bits: Self, even: Self, odd: Self) -> Self;
    /// [`Lanes::blend`] of two constants, given as bit patterns.
    #[inline(always)]
    fn pick(bits: Self, pair: &'static [u64; 2]) -> Self {
        Self::blend(bits, Self::splat_bits(pair[0]), Self::splat_bits(pair[1]))
    }
    /// `a` in the lanes with the sign bit of `mask` set, `b` in the others.
    #[inline(always)]
    fn select(mask: Self, a: Self, b: Self) -> Self {
        Self::blend(mask.shr_bits::<63>(), b, a)
    }
    /// Flips the sign of the lanes with bit number `bit` of `bits` set. Bit 63 is the
    /// sign of `bits`.
    fn negate_by_bit(self, bits: Self, bit: u32) -> Self;
    /// `self * 2^m` with `m` in bits 5 and up of `bits`. Requires a normal result.
    fn scale_by_bits5(self, bits: Self) -> Self;
    /// `self.to_bits() & mask`.
    fn and_mask(self, mask: u64) -> Self;
    /// Logical shift of the bit pattern, `self.to_bits() >> SHIFT`.
    fn shr_bits<const SHIFT: u32>(self) -> Self;
    /// Arithmetic shift of the bit pattern, `(self.to_bits() as i64) >> SHIFT`.
    fn sar_bits<const SHIFT: u32>(self) -> Self;
    /// Wrapping sum of the two bit patterns.
    fn add_bits(self, bits: Self) -> Self;
    /// Wrapping difference of the two bit patterns.
    fn sub_bits_lanes(self, bits: Self) -> Self;
    /// `1` where the unsigned bit pattern is below `limit`, otherwise `0`.
    fn ult_bit(self, limit: u64) -> Self;
    /// The bit pattern read as `i64` and converted to `f64`. The integer fits in `i32`.
    fn i64_bits_to_f64(self) -> Self;
    /// Every lane is finite and strictly positive.
    fn all_positive_finite(self) -> bool;
}

/// `a + b` as an exact sum of the rounded sum and its error (Knuth).
#[inline(always)]
pub fn two_sum<V: Copy + Add<Output = V> + Sub<Output = V>>(a: V, b: V) -> (V, V) {
    let s = a + b;
    let bb = s - a;
    (s, (a - (s - bb)) + (b - bb))
}

/// [`two_sum`] for `|a| >= |b|` or `a == 0` (Dekker).
#[inline(always)]
pub fn fast_two_sum<L: Lanes>(a: L, b: L) -> (L, L) {
    let s = a + b;
    (s, b - (s - a))
}

/// Sign bit set when `pred`'s sign bit is clear.
#[inline(always)]
pub(crate) fn sign_not<L: Lanes>(pred: L) -> L {
    L::splat_bits(1u64 << 63).and_not(pred)
}

/// Sign bit set when either predicate's sign bit is set.
#[inline(always)]
pub(crate) fn sign_or<L: Lanes>(a: L, b: L) -> L {
    a.sar_bits::<63>().add_bits(b.sar_bits::<63>())
}

impl sealed::Sealed for f64 {
    #[inline(always)]
    fn lookup32(bits: Self, table: &'static Table32) -> (Self, Self) {
        let [hi, lo] = table.pairs[(bits.to_bits() & 31) as usize];
        (hi, lo)
    }
    #[inline(always)]
    fn lookup128(bits: Self, table: &'static Table128) -> (Self, Self, Self) {
        let i = (bits.to_bits() & 127) as usize;
        (table.inv[i], table.hi[i], table.lo[i])
    }
}

impl Lanes for f64 {
    #[inline(always)]
    fn splat(v: f64) -> Self {
        v
    }
    #[inline(always)]
    fn fma(self, b: Self, c: Self) -> Self {
        fma_f64(self, b, c)
    }
    #[inline(always)]
    fn two_prod(self, b: Self) -> (Self, Self) {
        two_prod_fma(self, b)
    }
    #[inline(always)]
    fn abs(self) -> Self {
        f64::from_bits(self.to_bits() & (u64::MAX >> 1))
    }
    #[inline(always)]
    fn sqrt(self) -> Self {
        crate::siam::sqrt_f64(self)
    }
    #[inline(always)]
    fn zero_where_below(self, key: Self, limit: f64) -> Self {
        if key < limit { 0.0 } else { self }
    }
    #[inline(always)]
    fn sub_bits(self, bits: u64) -> Self {
        f64::from_bits(self.to_bits().wrapping_sub(bits))
    }
    #[inline(always)]
    fn and(self, b: Self) -> Self {
        f64::from_bits(self.to_bits() & b.to_bits())
    }
    #[inline(always)]
    fn and_not(self, b: Self) -> Self {
        f64::from_bits(self.to_bits() & !b.to_bits())
    }
    #[inline(always)]
    fn all_equal(self, rhs: Self) -> bool {
        self == rhs
    }
    #[inline(always)]
    fn all_negative(self) -> bool {
        self.is_sign_negative()
    }
    #[inline(always)]
    fn blend(bits: Self, even: Self, odd: Self) -> Self {
        let mask = Self::pick(bits, &[0, u64::MAX]).to_bits();
        f64::from_bits((even.to_bits() & !mask) | (odd.to_bits() & mask))
    }
    #[inline(always)]
    fn pick(bits: Self, pair: &'static [u64; 2]) -> Self {
        // An indexed load. The bit is unpredictable, so a branch on it would cost more.
        f64::from_bits(pair[(bits.to_bits() & 1) as usize])
    }
    #[inline(always)]
    fn negate_by_bit(self, bits: Self, bit: u32) -> Self {
        f64::from_bits(self.to_bits() ^ ((bits.to_bits() << (63 - bit)) & (1 << 63)))
    }
    #[inline(always)]
    fn scale_by_bits5(self, bits: Self) -> Self {
        f64::from_bits(self.to_bits().wrapping_add((bits.to_bits() >> 5) << 52))
    }
    #[inline(always)]
    fn and_mask(self, mask: u64) -> Self {
        f64::from_bits(self.to_bits() & mask)
    }
    #[inline(always)]
    fn shr_bits<const SHIFT: u32>(self) -> Self {
        f64::from_bits(self.to_bits() >> SHIFT)
    }
    #[inline(always)]
    fn sar_bits<const SHIFT: u32>(self) -> Self {
        f64::from_bits(((self.to_bits() as i64) >> SHIFT) as u64)
    }
    #[inline(always)]
    fn add_bits(self, bits: Self) -> Self {
        f64::from_bits(self.to_bits().wrapping_add(bits.to_bits()))
    }
    #[inline(always)]
    fn sub_bits_lanes(self, bits: Self) -> Self {
        f64::from_bits(self.to_bits().wrapping_sub(bits.to_bits()))
    }
    #[inline(always)]
    fn ult_bit(self, limit: u64) -> Self {
        f64::from_bits(u64::from(self.to_bits() < limit))
    }
    #[inline(always)]
    fn i64_bits_to_f64(self) -> Self {
        (self.to_bits() as i64) as f64
    }
    #[inline(always)]
    fn all_positive_finite(self) -> bool {
        self > 0.0 && self.is_finite()
    }
}

/// Two vectors side by side, or two numbers. The operations of one half mostly wait for each
/// other, and those of the other one fill the gaps.
#[derive(Clone, Copy)]
pub(crate) struct Pair<V>(pub(crate) V, pub(crate) V);

impl<V: sealed::Sealed> sealed::Sealed for Pair<V> {
    #[inline(always)]
    fn lookup32(bits: Self, table: &'static Table32) -> (Self, Self) {
        let (a_hi, a_lo) = V::lookup32(bits.0, table);
        let (b_hi, b_lo) = V::lookup32(bits.1, table);
        (Self(a_hi, b_hi), Self(a_lo, b_lo))
    }
    #[inline(always)]
    fn lookup128(bits: Self, table: &'static Table128) -> (Self, Self, Self) {
        let (a_inv, a_hi, a_lo) = V::lookup128(bits.0, table);
        let (b_inv, b_hi, b_lo) = V::lookup128(bits.1, table);
        (Self(a_inv, b_inv), Self(a_hi, b_hi), Self(a_lo, b_lo))
    }
}

macro_rules! pair_operators {
    ($($op:ident $f:ident),*) => {
        $(impl<V: Lanes> $op for Pair<V> {
            type Output = Self;
            #[inline(always)]
            fn $f(self, b: Self) -> Self {
                Self(self.0.$f(b.0), self.1.$f(b.1))
            }
        })*
    };
}
pair_operators!(Add add, Sub sub, Mul mul, Div div);

impl<V: Lanes> Neg for Pair<V> {
    type Output = Self;
    #[inline(always)]
    fn neg(self) -> Self {
        Self(-self.0, -self.1)
    }
}

impl<V: Lanes> Lanes for Pair<V> {
    #[inline(always)]
    fn splat(v: f64) -> Self {
        Self(V::splat(v), V::splat(v))
    }
    #[inline(always)]
    fn fma(self, b: Self, c: Self) -> Self {
        Self(self.0.fma(b.0, c.0), self.1.fma(b.1, c.1))
    }
    #[inline(always)]
    fn abs(self) -> Self {
        Self(self.0.abs(), self.1.abs())
    }
    #[inline(always)]
    fn sqrt(self) -> Self {
        Self(self.0.sqrt(), self.1.sqrt())
    }
    #[inline(always)]
    fn zero_where_below(self, key: Self, limit: f64) -> Self {
        Self(
            self.0.zero_where_below(key.0, limit),
            self.1.zero_where_below(key.1, limit),
        )
    }
    #[inline(always)]
    fn sub_bits(self, bits: u64) -> Self {
        Self(self.0.sub_bits(bits), self.1.sub_bits(bits))
    }
    #[inline(always)]
    fn and(self, b: Self) -> Self {
        Self(self.0.and(b.0), self.1.and(b.1))
    }
    #[inline(always)]
    fn and_not(self, b: Self) -> Self {
        Self(self.0.and_not(b.0), self.1.and_not(b.1))
    }
    #[inline(always)]
    fn all_equal(self, rhs: Self) -> bool {
        self.0.all_equal(rhs.0) && self.1.all_equal(rhs.1)
    }
    #[inline(always)]
    fn all_negative(self) -> bool {
        self.0.and(self.1).all_negative()
    }
    #[inline(always)]
    fn blend(bits: Self, even: Self, odd: Self) -> Self {
        Self(
            V::blend(bits.0, even.0, odd.0),
            V::blend(bits.1, even.1, odd.1),
        )
    }
    #[inline(always)]
    fn pick(bits: Self, pair: &'static [u64; 2]) -> Self {
        Self(V::pick(bits.0, pair), V::pick(bits.1, pair))
    }
    #[inline(always)]
    fn negate_by_bit(self, bits: Self, bit: u32) -> Self {
        Self(
            self.0.negate_by_bit(bits.0, bit),
            self.1.negate_by_bit(bits.1, bit),
        )
    }
    #[inline(always)]
    fn scale_by_bits5(self, bits: Self) -> Self {
        Self(self.0.scale_by_bits5(bits.0), self.1.scale_by_bits5(bits.1))
    }
    #[inline(always)]
    fn and_mask(self, mask: u64) -> Self {
        Self(self.0.and_mask(mask), self.1.and_mask(mask))
    }
    #[inline(always)]
    fn shr_bits<const SHIFT: u32>(self) -> Self {
        Self(self.0.shr_bits::<SHIFT>(), self.1.shr_bits::<SHIFT>())
    }
    #[inline(always)]
    fn sar_bits<const SHIFT: u32>(self) -> Self {
        Self(self.0.sar_bits::<SHIFT>(), self.1.sar_bits::<SHIFT>())
    }
    #[inline(always)]
    fn add_bits(self, bits: Self) -> Self {
        Self(self.0.add_bits(bits.0), self.1.add_bits(bits.1))
    }
    #[inline(always)]
    fn sub_bits_lanes(self, bits: Self) -> Self {
        Self(self.0.sub_bits_lanes(bits.0), self.1.sub_bits_lanes(bits.1))
    }
    #[inline(always)]
    fn ult_bit(self, limit: u64) -> Self {
        Self(self.0.ult_bit(limit), self.1.ult_bit(limit))
    }
    #[inline(always)]
    fn i64_bits_to_f64(self) -> Self {
        Self(self.0.i64_bits_to_f64(), self.1.i64_bits_to_f64())
    }
    #[inline(always)]
    fn all_positive_finite(self) -> bool {
        self.0.all_positive_finite() && self.1.all_positive_finite()
    }
}

/// A function of one variable with a branch-free form on part of its domain.
pub(crate) trait Kernel<const OUT: usize> {
    /// Whether [`Kernel::scalar`] is faster than simd128 lanes. Those have no fused
    /// multiply-add.
    #[cfg_attr(
        not(all(target_arch = "wasm32", target_feature = "simd128")),
        allow(dead_code)
    )]
    const SCALAR_ON_SIMD128: bool = false;

    /// Whether [`Kernel::eval`] is valid for every lane of `x`.
    fn covers<L: Lanes>(x: L) -> bool;
    /// The branch-free form.
    fn eval<L: Lanes + TableLanes>(x: L) -> [L; OUT];
    /// The function itself, with the bits of [`Kernel::eval`] wherever that is valid.
    fn scalar(x: f64) -> [f64; OUT];

    /// [`Kernel::eval`], and a vector with the sign bit set in every lane where that is known
    /// to be right. The loops fill the other lanes with [`Kernel::scalar`]. `None` stands for
    /// a vector that is right in every lane.
    ///
    /// A kernel with its own version is not [`Kernel::SEPARATE`].
    #[inline(always)]
    fn eval_checked<L: Lanes + TableLanes>(x: L) -> ([L; OUT], Option<L>) {
        (Self::eval(x), None)
    }

    /// When this is true, a vector that fails [`Kernel::covers`] is still evaluated,
    /// and each lane outside [`Kernel::lane_in_domain`] is overwritten by [`Kernel::scalar`].
    /// Other kernels leave the whole chunk on the scalar path.
    #[inline(always)]
    fn repairs_uncovered_lanes() -> bool {
        false
    }

    /// One argument of [`Kernel::eval`]. Used only when [`Kernel::repairs_uncovered_lanes`] is true.
    #[inline(always)]
    fn lane_in_domain(x: f64) -> bool {
        let _ = x;
        true
    }

    /// Compile [`Kernel::eval`] as its own function for each vector width.
    ///
    /// The slice loop stays a short branch. A large body in that loop falls out of
    /// the instruction cache and slows the fast branch along with the slow one.
    const SEPARATE: bool = false;

    /// The fewest numbers that [`map_slice`] gives to a vector on x86-64. Two pay off for a kernel
    /// whose scalar form takes longer than the check of the CPU.
    const SHORTEST: usize = 4;
}

/// Runs `A`, then `B`, then `C`, on the vectors those kernels cover.
///
/// Anything else uses `D`, including its scalar repair. Each class is a separate
/// function, so a uniform vector does not carry the code of the other classes.
/// A call takes two hardware vectors. Four of them would leave more numbers to the slower `D`,
/// and their code doubles the memory that the compiler needs for the C library.
///
/// # Panics
/// If the slices differ in length.
#[inline]
pub(crate) fn map_slice_switch<A, B, C, D>(xs: &[f64], out: &mut [f64])
where
    A: Kernel<1>,
    B: Kernel<1>,
    C: Kernel<1>,
    D: Kernel<1>,
{
    assert!(xs.len() == out.len(), "slice lengths differ");
    #[cfg(all(feature = "std", target_arch = "x86_64"))]
    {
        if xs.len() < 4 {
            map_scalar::<D, 1>(xs, &mut [out], 0..xs.len());
            return;
        }
        if xs.len() >= 8 && std::is_x86_feature_detected!("avx512f") {
            // Safety: the CPU has AVX-512F, and the slices have one length.
            unsafe { x86::map_switch_avx512::<A, B, C, D>(xs, out) };
            return;
        }
        if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
            // Safety: the CPU has AVX2 and FMA, and the slices have one length.
            unsafe { x86::map_switch_avx2::<A, B, C, D>(xs, out) };
            return;
        }
    }
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    if xs.len() >= 2 {
        // Safety: this binary was compiled with NEON, and the slices have one length.
        unsafe { neon::map_switch_neon::<A, B, C, D>(xs, out) };
        return;
    }
    map_scalar::<D, 1>(xs, &mut [out], 0..xs.len());
}

/// [`map_slice_switch`] with the same bits. Threads of the pool share a slice that takes long.
///
/// # Panics
/// If the slices differ in length.
#[inline]
pub(crate) fn map_switch_parallel<A, B, C, D>(xs: &[f64], out: &mut [f64])
where
    A: Kernel<1>,
    B: Kernel<1>,
    C: Kernel<1>,
    D: Kernel<1>,
{
    assert!(xs.len() == out.len(), "slice lengths differ");
    for_numbers(out, |at, out| {
        map_slice_switch::<A, B, C, D>(&xs[at..][..out.len()], out);
    });
}

/// Checks that `F` covers the arguments that are `inside` and no others, and that a slice
/// has the bits of the scalar function with each of them in any lane. The arguments are the
/// `limits`, zero and the ends of the number line, with their neighbours and negatives.
#[cfg(test)]
pub(crate) fn check_limits<F: Kernel<OUT>, const OUT: usize>(
    limits: &[f64],
    inside: impl Fn(f64) -> bool,
) {
    let ends = [0.0, f64::MAX, f64::INFINITY, f64::NAN];
    for v in ends.iter().chain(limits) {
        for v in [v.next_down(), *v, v.next_up()] {
            for x in [v, -v] {
                assert_eq!(F::covers(x), inside(x), "{x:e}");
                for lane in 0..40 {
                    let mut xs = [0.25; 40];
                    xs[lane] = x;
                    let mut out = [[0.0; 40]; OUT];
                    map_slice::<F, OUT>(&xs, out.each_mut().map(|row| row.as_mut_slice()));
                    for (i, &x) in xs.iter().enumerate() {
                        for (row, want) in out.iter().zip(F::scalar(x)) {
                            assert_eq!(row[i].to_bits(), want.to_bits(), "{x:e} in lane {i}");
                        }
                    }
                }
            }
        }
    }
}

/// Writes output `o` of the kernel `F` at `xs[i]` to `outs[o][i]`.
///
/// # Panics
/// If the slices differ in length.
#[inline]
pub(crate) fn map_slice<F: Kernel<OUT>, const OUT: usize>(xs: &[f64], mut outs: [&mut [f64]; OUT]) {
    assert!(
        outs.iter().all(|out| out.len() == xs.len()),
        "slice lengths differ"
    );
    #[cfg(all(feature = "std", target_arch = "x86_64"))]
    {
        // Short slices stay scalar. Skipping the flag load keeps that path short.
        if xs.len() < F::SHORTEST {
            map_scalar::<F, OUT>(xs, &mut outs, 0..xs.len());
            return;
        }
        if xs.len() > 4 && std::is_x86_feature_detected!("avx512f") {
            // Safety: the CPU has AVX-512F, and the slices have one length.
            return unsafe { x86::map_slice_avx512::<F, OUT>(xs, &mut outs) };
        }
        if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
            // Safety: the CPU has AVX2 and FMA, and the slices have one length.
            return unsafe { x86::map_slice_avx2::<F, OUT>(xs, &mut outs) };
        }
    }
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    if xs.len() >= 2 {
        // Safety: this binary was compiled with NEON, and the slices have one length.
        return unsafe { neon::map_slice_neon::<F, OUT>(xs, &mut outs) };
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    if !F::SCALAR_ON_SIMD128 && xs.len() >= 2 && crate::wasm_select::on(crate::wasm_select::ELEM) {
        // Safety: this binary was compiled with simd128, and the slices have one length.
        return unsafe { wasm::map_slice_simd128::<F, OUT>(xs, &mut outs) };
    }
    map_scalar::<F, OUT>(xs, &mut outs, 0..xs.len());
}

/// A function of two numbers.
pub(crate) trait Kernel2 {
    /// The values, and a mask with bit 0 set in the lanes that hold [`Kernel2::scalar`].
    fn eval<L: Lanes + TableLanes>(a: L, b: L) -> (L, L);
    fn scalar(a: f64, b: f64) -> f64;
}

/// `out[i] = F::scalar(a[i], b[i])`, in vectors where the CPU has them.
///
/// # Panics
/// If the slices differ in length.
#[inline]
pub(crate) fn map_slice2<F: Kernel2>(a: &[f64], b: &[f64], out: &mut [f64]) {
    assert!(
        a.len() == b.len() && a.len() == out.len(),
        "slice lengths differ"
    );
    #[cfg(all(feature = "std", target_arch = "x86_64"))]
    if a.len() >= 2 {
        if a.len() > 4 && std::is_x86_feature_detected!("avx512f") {
            // Safety: the CPU has AVX-512F, and the slices have one length.
            return unsafe { x86::map_slice2_avx512::<F>(a, b, out) };
        }
        if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
            // Safety: the CPU has AVX2 and FMA, and the slices have one length.
            return unsafe { x86::map_slice2_avx2::<F>(a, b, out) };
        }
    }
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    if a.len() >= 2 {
        // Safety: this binary was compiled with NEON, and the slices have one length.
        return unsafe { neon::map_slice2_neon::<F>(a, b, out) };
    }
    for ((a, b), out) in a.iter().zip(b).zip(out) {
        *out = F::scalar(*a, *b);
    }
}

/// [`map_slice`] with the same bits. Threads of the pool share a slice that takes long.
///
/// # Panics
/// If the slices differ in length.
#[inline]
pub(crate) fn map_slice_parallel<F: Kernel<1>>(xs: &[f64], out: &mut [f64]) {
    assert!(xs.len() == out.len(), "slice lengths differ");
    for_numbers(out, |at, out| {
        map_slice::<F, 1>(&xs[at..][..out.len()], [out]);
    });
}

/// Writes `F` back into `buf`. Each vector is loaded before it is stored.
///
/// Lengths below 4 stay scalar, as in [`map_slice`].
#[inline]
pub(crate) fn map_slice_inplace<F: Kernel<1>>(buf: &mut [f64]) {
    #[cfg(all(feature = "std", target_arch = "x86_64"))]
    {
        if buf.len() < 4 {
            let mut i = 0;
            while i < buf.len() {
                buf[i] = F::scalar(buf[i])[0];
                i += 1;
            }
            return;
        }
        if buf.len() >= 8 && std::is_x86_feature_detected!("avx512f") {
            // Safety: the CPU has AVX-512F.
            unsafe { x86::map_inplace_avx512::<F>(buf) };
            return;
        }
        if buf.len() >= 4
            && std::is_x86_feature_detected!("avx2")
            && std::is_x86_feature_detected!("fma")
        {
            // Safety: the CPU has AVX2 and FMA.
            unsafe { x86::map_inplace_avx2::<F>(buf) };
            return;
        }
    }
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    if buf.len() >= 2 {
        // Safety: this binary was compiled with NEON.
        unsafe { neon::map_inplace_neon::<F>(buf) };
        return;
    }
    let mut i = 0;
    while i < buf.len() {
        buf[i] = F::scalar(buf[i])[0];
        i += 1;
    }
}

/// [`Kernel::scalar`] for the elements of `range`.
fn map_scalar<F: Kernel<OUT>, const OUT: usize>(
    xs: &[f64],
    outs: &mut [&mut [f64]; OUT],
    range: Range<usize>,
) {
    for i in range {
        for (out, y) in outs.iter_mut().zip(F::scalar(xs[i])) {
            out[i] = y;
        }
    }
}

/// Runs the kernel `F` on every SIMD instruction set of this CPU, for slices of many
/// lengths, and compares the bits with [`Kernel::scalar`].
#[cfg(all(
    test,
    any(
        all(feature = "std", target_arch = "x86_64"),
        all(target_arch = "aarch64", target_feature = "neon")
    )
))]
pub(crate) fn assert_isas_match_scalar<F: Kernel<OUT>, const OUT: usize>(xs: &[f64]) {
    type MapSlice<const N: usize> = unsafe fn(&[f64], &mut [&mut [f64]; N]);
    let mut isas: alloc::vec::Vec<(&str, MapSlice<OUT>)> = alloc::vec::Vec::new();
    #[cfg(all(feature = "std", target_arch = "x86_64"))]
    {
        if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
            isas.push(("avx2", x86::map_slice_avx2::<F, OUT>));
        }
        if std::is_x86_feature_detected!("avx512f") {
            isas.push(("avx512f", x86::map_slice_avx512::<F, OUT>));
        }
    }
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    {
        isas.push(("neon", neon::map_slice_neon::<F, OUT>));
    }

    const UNTOUCHED: f64 = 12_345.0;
    for (isa, map) in isas {
        for n in (0..=17).chain(xs.len() - 9..=xs.len()) {
            let mut buffers = [(); OUT].map(|()| alloc::vec![UNTOUCHED; n + 8]);
            // Safety: the CPU has the instruction set, and the slices have one length.
            unsafe { map(&xs[..n], &mut buffers.each_mut().map(|b| &mut b[..n])) };
            for (i, &x) in xs[..n].iter().enumerate() {
                for (o, want) in F::scalar(x).into_iter().enumerate() {
                    let got = buffers[o][i];
                    assert!(
                        got.to_bits() == want.to_bits() || (got.is_nan() && want.is_nan()),
                        "{isa}, length {n}, output {o} at x = {x:e}: {got:e} instead of {want:e}"
                    );
                }
            }
            assert!(
                buffers.iter().all(|b| b[n..] == [UNTOUCHED; 8]),
                "{isa}, length {n}"
            );
        }
    }
}

#[cfg(all(feature = "std", target_arch = "x86_64"))]
pub(crate) mod x86 {
    use super::{
        Add, Div, Kernel, Kernel2, Lanes, Mul, Neg, Pair, Sub, Table32, Table128, map_scalar,
        sealed,
    };
    use core::arch::x86_64::*;

    /// Top `SHIFT` bits set. An arithmetic right shift of `SHIFT` fills those with the sign.
    #[inline(always)]
    const fn sign_fill<const SHIFT: u32>() -> i64 {
        (u64::MAX << (64 - SHIFT)) as i64
    }

    // Safety of the intrinsics in this module: `Zmm` and `Ymm` are private to `lanes`, and
    // only `#[target_feature]` functions create them, the two at the end and the two of
    // `packed`.

    /// Eight lanes. Needs AVX-512F.
    #[derive(Clone, Copy)]
    pub(super) struct Zmm(pub(super) __m512d);

    /// Four lanes. Needs AVX2 and FMA.
    #[derive(Clone, Copy)]
    pub(super) struct Ymm(pub(super) __m256d);

    macro_rules! operators {
        ($V:ident, $($op:ident $f:ident $intrinsic:ident),*) => {
            $(impl $op for $V {
                type Output = Self;
                #[inline(always)]
                fn $f(self, b: Self) -> Self {
                    unsafe { Self($intrinsic(self.0, b.0)) }
                }
            })*
            impl Neg for $V {
                type Output = Self;
                #[inline(always)]
                fn neg(self) -> Self {
                    Self::splat(-0.0) - self
                }
            }
        };
    }
    operators!(Zmm, Add add _mm512_add_pd, Sub sub _mm512_sub_pd,
        Mul mul _mm512_mul_pd, Div div _mm512_div_pd);
    operators!(Ymm, Add add _mm256_add_pd, Sub sub _mm256_sub_pd,
        Mul mul _mm256_mul_pd, Div div _mm256_div_pd);

    impl Lanes for Zmm {
        #[inline(always)]
        fn splat(v: f64) -> Self {
            unsafe { Self(_mm512_set1_pd(v)) }
        }
        #[inline(always)]
        fn fma(self, b: Self, c: Self) -> Self {
            unsafe { Self(_mm512_fmadd_pd(self.0, b.0, c.0)) }
        }
        #[inline(always)]
        fn abs(self) -> Self {
            unsafe { Self(_mm512_abs_pd(self.0)) }
        }
        #[inline(always)]
        fn sqrt(self) -> Self {
            unsafe { Self(_mm512_sqrt_pd(self.0)) }
        }
        #[inline(always)]
        fn zero_where_below(self, key: Self, limit: f64) -> Self {
            unsafe {
                let keep = _mm512_cmp_pd_mask::<_CMP_NLT_UQ>(key.0, _mm512_set1_pd(limit));
                Self(_mm512_maskz_mov_pd(keep, self.0))
            }
        }
        #[inline(always)]
        fn sub_bits(self, bits: u64) -> Self {
            unsafe {
                let (a, b) = (_mm512_castpd_si512(self.0), _mm512_set1_epi64(bits as i64));
                Self(_mm512_castsi512_pd(_mm512_sub_epi64(a, b)))
            }
        }
        #[inline(always)]
        fn and(self, b: Self) -> Self {
            unsafe {
                let (a, b) = (_mm512_castpd_si512(self.0), _mm512_castpd_si512(b.0));
                Self(_mm512_castsi512_pd(_mm512_and_si512(a, b)))
            }
        }
        #[inline(always)]
        fn and_not(self, b: Self) -> Self {
            unsafe {
                let (a, b) = (_mm512_castpd_si512(self.0), _mm512_castpd_si512(b.0));
                Self(_mm512_castsi512_pd(_mm512_andnot_si512(b, a)))
            }
        }
        #[inline(always)]
        fn all_equal(self, rhs: Self) -> bool {
            unsafe { _mm512_cmp_pd_mask::<_CMP_EQ_OQ>(self.0, rhs.0) == 0xff }
        }
        #[inline(always)]
        fn all_negative(self) -> bool {
            unsafe {
                let sign = _mm512_set1_epi64(i64::MIN);
                _mm512_test_epi64_mask(_mm512_castpd_si512(self.0), sign) == 0xff
            }
        }
        #[inline(always)]
        fn blend(bits: Self, even: Self, odd: Self) -> Self {
            unsafe {
                let set = _mm512_test_epi64_mask(_mm512_castpd_si512(bits.0), _mm512_set1_epi64(1));
                Self(_mm512_mask_blend_pd(set, even.0, odd.0))
            }
        }
        #[inline(always)]
        fn negate_by_bit(self, bits: Self, bit: u32) -> Self {
            unsafe {
                let count = _mm_cvtsi32_si128(63 - bit as i32);
                let sign = _mm512_sll_epi64(_mm512_castpd_si512(bits.0), count);
                // a ^ (b & c)
                Self(_mm512_castsi512_pd(_mm512_ternarylogic_epi64::<0x78>(
                    _mm512_castpd_si512(self.0),
                    sign,
                    _mm512_set1_epi64(i64::MIN),
                )))
            }
        }
        #[inline(always)]
        fn scale_by_bits5(self, bits: Self) -> Self {
            unsafe {
                let m = _mm512_srli_epi64::<5>(_mm512_castpd_si512(bits.0));
                Self(_mm512_castsi512_pd(_mm512_add_epi64(
                    _mm512_castpd_si512(self.0),
                    _mm512_slli_epi64::<52>(m),
                )))
            }
        }
        #[inline(always)]
        fn and_mask(self, mask: u64) -> Self {
            unsafe {
                let (a, m) = (_mm512_castpd_si512(self.0), _mm512_set1_epi64(mask as i64));
                Self(_mm512_castsi512_pd(_mm512_and_si512(a, m)))
            }
        }
        #[inline(always)]
        fn shr_bits<const SHIFT: u32>(self) -> Self {
            unsafe {
                let n = _mm_cvtsi32_si128(SHIFT as i32);
                let x = _mm512_castpd_si512(self.0);
                Self(_mm512_castsi512_pd(_mm512_srl_epi64(x, n)))
            }
        }
        #[inline(always)]
        fn sar_bits<const SHIFT: u32>(self) -> Self {
            unsafe {
                let x = _mm512_castpd_si512(self.0);
                let logical = _mm512_castpd_si512(self.shr_bits::<SHIFT>().0);
                let neg = _mm512_cmp_epi64_mask::<_MM_CMPINT_LT>(x, _mm512_setzero_si512());
                let fill = _mm512_set1_epi64(sign_fill::<SHIFT>());
                let ext = _mm512_maskz_mov_epi64(neg, fill);
                Self(_mm512_castsi512_pd(_mm512_or_si512(logical, ext)))
            }
        }
        #[inline(always)]
        fn add_bits(self, bits: Self) -> Self {
            unsafe {
                let (a, b) = (_mm512_castpd_si512(self.0), _mm512_castpd_si512(bits.0));
                Self(_mm512_castsi512_pd(_mm512_add_epi64(a, b)))
            }
        }
        #[inline(always)]
        fn sub_bits_lanes(self, bits: Self) -> Self {
            unsafe {
                let (a, b) = (_mm512_castpd_si512(self.0), _mm512_castpd_si512(bits.0));
                Self(_mm512_castsi512_pd(_mm512_sub_epi64(a, b)))
            }
        }
        #[inline(always)]
        fn ult_bit(self, limit: u64) -> Self {
            unsafe {
                // Signed compare of the patterns with the sign bit flipped.
                let sign = _mm512_set1_epi64(i64::MIN);
                let a = _mm512_xor_si512(_mm512_castpd_si512(self.0), sign);
                let b = _mm512_xor_si512(_mm512_set1_epi64(limit as i64), sign);
                let less = _mm512_cmp_epi64_mask::<_MM_CMPINT_LT>(a, b);
                let one = _mm512_maskz_mov_epi64(less, _mm512_set1_epi64(1));
                Self(_mm512_castsi512_pd(one))
            }
        }
        #[inline(always)]
        fn i64_bits_to_f64(self) -> Self {
            unsafe {
                let k = _mm512_cvtepi64_epi32(_mm512_castpd_si512(self.0));
                Self(_mm512_cvtepi32_pd(k))
            }
        }
        #[inline(always)]
        fn all_positive_finite(self) -> bool {
            unsafe {
                let pos = _mm512_cmp_pd_mask::<_CMP_GT_OQ>(self.0, _mm512_setzero_pd());
                let finite =
                    _mm512_cmp_pd_mask::<_CMP_LT_OQ>(self.0, _mm512_set1_pd(f64::INFINITY));
                pos & finite == 0xff
            }
        }
    }

    impl sealed::Sealed for Zmm {
        #[inline(always)]
        fn lookup32(bits: Self, table: &'static Table32) -> (Self, Self) {
            unsafe {
                let j = _mm512_castpd_si512(bits.0);
                (
                    Self(permute32(&table.rows[0], j)),
                    Self(permute32(&table.rows[1], j)),
                )
            }
        }
        #[inline(always)]
        fn lookup128(bits: Self, table: &'static Table128) -> (Self, Self, Self) {
            unsafe {
                let j = _mm512_and_si512(_mm512_castpd_si512(bits.0), _mm512_set1_epi64(127));
                (
                    Self(_mm512_i64gather_pd::<8>(j, table.inv.as_ptr())),
                    Self(_mm512_i64gather_pd::<8>(j, table.hi.as_ptr())),
                    Self(_mm512_i64gather_pd::<8>(j, table.lo.as_ptr())),
                )
            }
        }
    }

    /// `row[j]` for the index in bits 0 to 4 of each lane.
    #[inline(always)]
    unsafe fn permute32(row: &[f64; 32], j: __m512i) -> __m512d {
        unsafe {
            // A permute reads bits 0 to 3 of the index, and bit 4 selects the half.
            let p = row.as_ptr();
            let lower = _mm512_permutex2var_pd(_mm512_loadu_pd(p), j, _mm512_loadu_pd(p.add(8)));
            let p = p.add(16);
            let upper = _mm512_permutex2var_pd(_mm512_loadu_pd(p), j, _mm512_loadu_pd(p.add(8)));
            _mm512_mask_blend_pd(
                _mm512_test_epi64_mask(j, _mm512_set1_epi64(16)),
                lower,
                upper,
            )
        }
    }

    impl Lanes for Ymm {
        #[inline(always)]
        fn splat(v: f64) -> Self {
            unsafe { Self(_mm256_set1_pd(v)) }
        }
        #[inline(always)]
        fn fma(self, b: Self, c: Self) -> Self {
            unsafe { Self(_mm256_fmadd_pd(self.0, b.0, c.0)) }
        }
        #[inline(always)]
        fn abs(self) -> Self {
            unsafe { Self(_mm256_andnot_pd(_mm256_set1_pd(-0.0), self.0)) }
        }
        #[inline(always)]
        fn sqrt(self) -> Self {
            unsafe { Self(_mm256_sqrt_pd(self.0)) }
        }
        #[inline(always)]
        fn zero_where_below(self, key: Self, limit: f64) -> Self {
            unsafe {
                let below = _mm256_cmp_pd::<_CMP_LT_OQ>(key.0, _mm256_set1_pd(limit));
                Self(_mm256_andnot_pd(below, self.0))
            }
        }
        #[inline(always)]
        fn sub_bits(self, bits: u64) -> Self {
            unsafe {
                let (a, b) = (_mm256_castpd_si256(self.0), _mm256_set1_epi64x(bits as i64));
                Self(_mm256_castsi256_pd(_mm256_sub_epi64(a, b)))
            }
        }
        #[inline(always)]
        fn and(self, b: Self) -> Self {
            unsafe { Self(_mm256_and_pd(self.0, b.0)) }
        }
        #[inline(always)]
        fn and_not(self, b: Self) -> Self {
            unsafe { Self(_mm256_andnot_pd(b.0, self.0)) }
        }
        #[inline(always)]
        fn all_equal(self, rhs: Self) -> bool {
            unsafe { _mm256_movemask_pd(_mm256_cmp_pd::<_CMP_EQ_OQ>(self.0, rhs.0)) == 0xf }
        }
        #[inline(always)]
        fn all_negative(self) -> bool {
            unsafe { _mm256_movemask_pd(self.0) == 0xf }
        }
        #[inline(always)]
        fn blend(bits: Self, even: Self, odd: Self) -> Self {
            unsafe {
                // The blend reads the sign bit of its mask.
                let mask = _mm256_slli_epi64::<63>(_mm256_castpd_si256(bits.0));
                Self(_mm256_blendv_pd(even.0, odd.0, _mm256_castsi256_pd(mask)))
            }
        }
        #[inline(always)]
        fn pick(bits: Self, pair: &'static [u64; 2]) -> Self {
            unsafe {
                // The permute reads bit 1 of its control.
                let j = _mm256_castpd_si256(bits.0);
                let (even, odd) = (f64::from_bits(pair[0]), f64::from_bits(pair[1]));
                Self(_mm256_permutevar_pd(
                    _mm256_setr_pd(even, odd, even, odd),
                    _mm256_add_epi64(j, j),
                ))
            }
        }
        #[inline(always)]
        fn negate_by_bit(self, bits: Self, bit: u32) -> Self {
            unsafe {
                let count = _mm_cvtsi32_si128(63 - bit as i32);
                let sign = _mm256_sll_epi64(_mm256_castpd_si256(bits.0), count);
                let sign = _mm256_and_pd(_mm256_castsi256_pd(sign), _mm256_set1_pd(-0.0));
                Self(_mm256_xor_pd(self.0, sign))
            }
        }
        #[inline(always)]
        fn scale_by_bits5(self, bits: Self) -> Self {
            unsafe {
                let m = _mm256_srli_epi64::<5>(_mm256_castpd_si256(bits.0));
                Self(_mm256_castsi256_pd(_mm256_add_epi64(
                    _mm256_castpd_si256(self.0),
                    _mm256_slli_epi64::<52>(m),
                )))
            }
        }
        #[inline(always)]
        fn and_mask(self, mask: u64) -> Self {
            unsafe {
                let (a, m) = (_mm256_castpd_si256(self.0), _mm256_set1_epi64x(mask as i64));
                Self(_mm256_castsi256_pd(_mm256_and_si256(a, m)))
            }
        }
        #[inline(always)]
        fn shr_bits<const SHIFT: u32>(self) -> Self {
            unsafe {
                let n = _mm_cvtsi32_si128(SHIFT as i32);
                let x = _mm256_castpd_si256(self.0);
                Self(_mm256_castsi256_pd(_mm256_srl_epi64(x, n)))
            }
        }
        #[inline(always)]
        fn sar_bits<const SHIFT: u32>(self) -> Self {
            unsafe {
                let x = _mm256_castpd_si256(self.0);
                let logical = _mm256_castpd_si256(self.shr_bits::<SHIFT>().0);
                let neg = _mm256_cmpgt_epi64(_mm256_setzero_si256(), x);
                let fill = _mm256_set1_epi64x(sign_fill::<SHIFT>());
                let ext = _mm256_and_si256(neg, fill);
                Self(_mm256_castsi256_pd(_mm256_or_si256(logical, ext)))
            }
        }
        #[inline(always)]
        fn add_bits(self, bits: Self) -> Self {
            unsafe {
                let (a, b) = (_mm256_castpd_si256(self.0), _mm256_castpd_si256(bits.0));
                Self(_mm256_castsi256_pd(_mm256_add_epi64(a, b)))
            }
        }
        #[inline(always)]
        fn sub_bits_lanes(self, bits: Self) -> Self {
            unsafe {
                let (a, b) = (_mm256_castpd_si256(self.0), _mm256_castpd_si256(bits.0));
                Self(_mm256_castsi256_pd(_mm256_sub_epi64(a, b)))
            }
        }
        #[inline(always)]
        fn ult_bit(self, limit: u64) -> Self {
            unsafe {
                let sign = _mm256_set1_epi64x(i64::MIN);
                let a = _mm256_xor_si256(_mm256_castpd_si256(self.0), sign);
                let b = _mm256_xor_si256(_mm256_set1_epi64x(limit as i64), sign);
                let less = _mm256_cmpgt_epi64(b, a);
                let one = _mm256_and_si256(less, _mm256_set1_epi64x(1));
                Self(_mm256_castsi256_pd(one))
            }
        }
        #[inline(always)]
        fn i64_bits_to_f64(self) -> Self {
            unsafe {
                let k = _mm256_castpd_si256(self.0);
                let idx = _mm256_setr_epi32(0, 2, 4, 6, 0, 2, 4, 6);
                let packed = _mm256_permutevar8x32_epi32(k, idx);
                Self(_mm256_cvtepi32_pd(_mm256_castsi256_si128(packed)))
            }
        }
        #[inline(always)]
        fn all_positive_finite(self) -> bool {
            unsafe {
                let pos = _mm256_cmp_pd::<_CMP_GT_OQ>(self.0, _mm256_setzero_pd());
                let finite = _mm256_cmp_pd::<_CMP_LT_OQ>(self.0, _mm256_set1_pd(f64::INFINITY));
                _mm256_movemask_pd(_mm256_and_pd(pos, finite)) == 0xf
            }
        }
    }

    impl sealed::Sealed for Ymm {
        #[inline(always)]
        fn lookup32(bits: Self, table: &'static Table32) -> (Self, Self) {
            unsafe {
                // Four loads of a pair take less time than two gathers.
                let j: [u64; 4] = core::mem::transmute(bits.0);
                let ac = _mm256_set_m128d(load_pair(table, j[2]), load_pair(table, j[0]));
                let bd = _mm256_set_m128d(load_pair(table, j[3]), load_pair(table, j[1]));
                (
                    Self(_mm256_unpacklo_pd(ac, bd)),
                    Self(_mm256_unpackhi_pd(ac, bd)),
                )
            }
        }
        #[inline(always)]
        fn lookup128(bits: Self, table: &'static Table128) -> (Self, Self, Self) {
            unsafe {
                let j = _mm256_and_si256(_mm256_castpd_si256(bits.0), _mm256_set1_epi64x(127));
                (
                    Self(_mm256_i64gather_pd::<8>(table.inv.as_ptr(), j)),
                    Self(_mm256_i64gather_pd::<8>(table.hi.as_ptr(), j)),
                    Self(_mm256_i64gather_pd::<8>(table.lo.as_ptr(), j)),
                )
            }
        }
    }

    /// The table entry for the index in bits 0 to 4 of `j`.
    #[inline(always)]
    unsafe fn load_pair(table: &Table32, j: u64) -> __m128d {
        unsafe { _mm_loadu_pd(table.pairs[(j & 31) as usize].as_ptr()) }
    }

    trait Vector: Lanes {
        const WIDTH: usize;
        /// Reads `n` numbers, `1 <= n <= WIDTH`. The other lanes repeat the first one.
        unsafe fn load(p: *const f64, n: usize) -> Self;
        /// Writes the first `n` lanes.
        unsafe fn store(self, p: *mut f64, n: usize);
    }

    impl Vector for Zmm {
        const WIDTH: usize = 8;
        #[inline(always)]
        unsafe fn load(p: *const f64, n: usize) -> Self {
            unsafe { Self(_mm512_mask_loadu_pd(_mm512_set1_pd(*p), 0xff >> (8 - n), p)) }
        }
        #[inline(always)]
        unsafe fn store(self, p: *mut f64, n: usize) {
            unsafe { _mm512_mask_storeu_pd(p, 0xff >> (8 - n), self.0) }
        }
    }

    impl Vector for Ymm {
        const WIDTH: usize = 4;
        #[inline(always)]
        unsafe fn load(p: *const f64, n: usize) -> Self {
            unsafe {
                if n == 4 {
                    return Self(_mm256_loadu_pd(p));
                }
                // Plain loads: some emulators read the whole vector for a masked load.
                let first = _mm_load1_pd(p);
                let (low, high) = match n {
                    1 => (first, first),
                    2 => (_mm_loadu_pd(p), first),
                    _ => (_mm_loadu_pd(p), _mm_loadl_pd(first, p.add(2))),
                };
                Self(_mm256_set_m128d(high, low))
            }
        }
        #[inline(always)]
        unsafe fn store(self, p: *mut f64, n: usize) {
            unsafe {
                if n == 4 {
                    _mm256_storeu_pd(p, self.0);
                } else {
                    _mm256_maskstore_pd(p, first_lanes(n), self.0);
                }
            }
        }
    }

    #[inline(always)]
    unsafe fn first_lanes(n: usize) -> __m256i {
        unsafe { _mm256_cmpgt_epi64(_mm256_set1_epi64x(n as i64), _mm256_setr_epi64x(0, 1, 2, 3)) }
    }

    /// Reads and writes whole pairs only, `n == WIDTH`.
    impl<V: Vector> Vector for Pair<V> {
        const WIDTH: usize = 2 * V::WIDTH;
        #[inline(always)]
        unsafe fn load(p: *const f64, _: usize) -> Self {
            unsafe { Self(V::load(p, V::WIDTH), V::load(p.add(V::WIDTH), V::WIDTH)) }
        }
        #[inline(always)]
        unsafe fn store(self, p: *mut f64, _: usize) {
            unsafe {
                self.0.store(p, V::WIDTH);
                self.1.store(p.add(V::WIDTH), V::WIDTH);
            }
        }
    }

    /// Four vectors at a time, then one at a time, the last of them partly filled.
    ///
    /// # Safety
    /// The CPU must have the instructions of `V`, and the slices one length.
    /// `ISA` is `512` or `256`, matching the feature set of the caller.
    #[inline(always)]
    unsafe fn map_vectors<V: Vector, F: Kernel<OUT>, const OUT: usize, const ISA: u32>(
        xs: &[f64],
        outs: &mut [&mut [f64]; OUT],
    ) {
        let block = 4 * V::WIDTH;
        let mut i = 0;
        while i < xs.len() {
            let rest = xs.len() - i;
            unsafe {
                if rest >= block && map_vector::<Pair<Pair<V>>, F, OUT, ISA>(xs, outs, i, block) {
                    i += block;
                    continue;
                }
                let n = if rest < V::WIDTH { rest } else { V::WIDTH };
                if !map_vector::<V, F, OUT, ISA>(xs, outs, i, n) {
                    map_scalar::<F, OUT>(xs, outs, i..i + n);
                }
                i += n;
            }
        }
    }

    /// Overwrites lanes outside the vector domain and those without a sign in `right`. The
    /// other lanes already hold `eval`.
    #[inline(never)]
    #[cold]
    fn repair_lanes<F: Kernel<OUT>, const OUT: usize>(
        xs: &[f64],
        outs: &mut [&mut [f64]; OUT],
        i: usize,
        n: usize,
        right: &[f64; 32],
    ) {
        let mut lane = 0;
        while lane < n {
            let v = xs[i + lane];
            if !right[lane].is_sign_negative() || !F::lane_in_domain(v) {
                let y = F::scalar(v);
                let mut o = 0;
                while o < OUT {
                    outs[o][i + lane] = y[o];
                    o += 1;
                }
            }
            lane += 1;
        }
    }

    /// Whether the answer of [`Kernel::eval_checked`] is right in every lane.
    #[inline(always)]
    fn all_right<V: Vector>(right: Option<V>) -> bool {
        match right {
            Some(right) => right.all_negative(),
            None => true,
        }
    }

    /// The lanes of `v`, or negative numbers. The widest vector here has 32 lanes.
    ///
    /// # Safety
    /// The CPU must have the instructions of `V`.
    #[inline(always)]
    unsafe fn to_array<V: Vector>(v: Option<V>) -> [f64; 32] {
        let mut lanes = [-1.0; 32];
        if let Some(v) = v {
            unsafe { v.store(lanes.as_mut_ptr(), V::WIDTH) };
        }
        lanes
    }

    /// Elements `i..i + n` in one vector. Returns `false` if the kernel does not cover them
    /// and does not repair individual lanes.
    ///
    /// # Safety
    /// As for [`map_vectors`], with `i + n` elements in each slice and `n <= V::WIDTH`.
    #[inline(always)]
    unsafe fn map_vector<V: Vector, F: Kernel<OUT>, const OUT: usize, const ISA: u32>(
        xs: &[f64],
        outs: &mut [&mut [f64]; OUT],
        i: usize,
        n: usize,
    ) -> bool {
        unsafe {
            let x = V::load(xs.as_ptr().add(i), n);
            let covered = F::covers(x);
            if !covered && !F::repairs_uncovered_lanes() {
                return false;
            }
            let (y, right) = eval_lanes::<V, F, OUT, ISA>(x);
            let mut o = 0;
            while o < OUT {
                y[o].store(outs[o].as_mut_ptr().add(i), n);
                o += 1;
            }
            if !covered || !all_right(right) {
                repair_lanes::<F, OUT>(xs, outs, i, n, &to_array(right));
            }
            true
        }
    }

    /// [`Kernel::eval_checked`], inlined into the slice loop unless the kernel asks to be
    /// separate.
    ///
    /// # Safety
    /// `ISA` must be `512` only when the CPU has AVX-512F, and `256` only when it has
    /// AVX2 and FMA. `V` must use that instruction set.
    #[inline(always)]
    unsafe fn eval_lanes<V: Vector, F: Kernel<OUT>, const OUT: usize, const ISA: u32>(
        x: V,
    ) -> ([V; OUT], Option<V>) {
        if !F::SEPARATE {
            return F::eval_checked(x);
        }
        let y = unsafe {
            if ISA == 512 {
                separate_avx512::<V, F, OUT>(x)
            } else {
                separate_avx2::<V, F, OUT>(x)
            }
        };
        (y, None)
    }

    /// # Safety
    /// The CPU must have AVX-512F. `V` must be a vector of that instruction set.
    #[target_feature(enable = "avx512f")]
    #[inline(never)]
    fn separate_avx512<V: Vector, F: Kernel<OUT>, const OUT: usize>(x: V) -> [V; OUT] {
        F::eval(x)
    }

    /// # Safety
    /// The CPU must have AVX2 and FMA. `V` must be a vector of that instruction set.
    #[target_feature(enable = "avx2", enable = "fma")]
    #[inline(never)]
    fn separate_avx2<V: Vector, F: Kernel<OUT>, const OUT: usize>(x: V) -> [V; OUT] {
        F::eval(x)
    }

    /// Classified form of [`map_vectors`].
    ///
    /// # Safety
    /// The CPU must have the instructions of `V`, and the slices one length.
    /// `ISA` is `512` or `256`.
    #[inline(always)]
    unsafe fn map_switch_vectors<V, A, B, C, D, const ISA: u32>(xs: &[f64], out: &mut [f64])
    where
        V: Vector,
        A: Kernel<1>,
        B: Kernel<1>,
        C: Kernel<1>,
        D: Kernel<1>,
    {
        let mut i = 0;
        while i < xs.len() {
            let rest = xs.len() - i;
            unsafe {
                if rest >= 2 * V::WIDTH {
                    let n = 2 * V::WIDTH;
                    map_switch_vector::<Pair<V>, A, B, C, D, ISA>(xs, out, i, n);
                    i += n;
                    continue;
                }
                let n = if rest < V::WIDTH { rest } else { V::WIDTH };
                map_switch_vector::<V, A, B, C, D, ISA>(xs, out, i, n);
                i += n;
            }
        }
    }

    /// One vector, dispatched to the first class that covers it.
    ///
    /// # Safety
    /// As for [`map_switch_vectors`], with `i + n` in range and `n <= V::WIDTH`.
    #[inline(always)]
    unsafe fn map_switch_vector<V, A, B, C, D, const ISA: u32>(
        xs: &[f64],
        out: &mut [f64],
        i: usize,
        n: usize,
    ) where
        V: Vector,
        A: Kernel<1>,
        B: Kernel<1>,
        C: Kernel<1>,
        D: Kernel<1>,
    {
        unsafe {
            let x = V::load(xs.as_ptr().add(i), n);
            let ([y], right) = if A::covers(x) {
                eval_lanes::<V, A, 1, ISA>(x)
            } else if B::covers(x) {
                eval_lanes::<V, B, 1, ISA>(x)
            } else if C::covers(x) {
                eval_lanes::<V, C, 1, ISA>(x)
            } else {
                if !map_vector::<V, D, 1, ISA>(xs, &mut [out], i, n) {
                    map_scalar::<D, 1>(xs, &mut [out], i..i + n);
                }
                return;
            };
            debug_assert!(right.is_none(), "a class without a check");
            y.store(out.as_mut_ptr().add(i), n);
        }
    }

    /// # Safety
    /// The CPU must have AVX-512F, and the slices one length.
    #[target_feature(enable = "avx512f")]
    pub(crate) unsafe fn map_switch_avx512<A, B, C, D>(xs: &[f64], out: &mut [f64])
    where
        A: Kernel<1>,
        B: Kernel<1>,
        C: Kernel<1>,
        D: Kernel<1>,
    {
        unsafe { map_switch_vectors::<Zmm, A, B, C, D, 512>(xs, out) }
    }

    /// # Safety
    /// The CPU must have AVX2 and FMA, and the slices one length.
    #[target_feature(enable = "avx2", enable = "fma")]
    pub(crate) unsafe fn map_switch_avx2<A, B, C, D>(xs: &[f64], out: &mut [f64])
    where
        A: Kernel<1>,
        B: Kernel<1>,
        C: Kernel<1>,
        D: Kernel<1>,
    {
        unsafe { map_switch_vectors::<Ymm, A, B, C, D, 256>(xs, out) }
    }

    /// # Safety
    /// The CPU must have AVX-512F, and the slices one length.
    #[target_feature(enable = "avx512f")]
    pub(crate) unsafe fn map_slice_avx512<F: Kernel<OUT>, const OUT: usize>(
        xs: &[f64],
        outs: &mut [&mut [f64]; OUT],
    ) {
        unsafe { map_vectors::<Zmm, F, OUT, 512>(xs, outs) }
    }

    /// # Safety
    /// The CPU must have AVX2 and FMA, and the slices one length.
    #[target_feature(enable = "avx2", enable = "fma")]
    pub(crate) unsafe fn map_slice_avx2<F: Kernel<OUT>, const OUT: usize>(
        xs: &[f64],
        outs: &mut [&mut [f64]; OUT],
    ) {
        unsafe { map_vectors::<Ymm, F, OUT, 256>(xs, outs) }
    }

    /// One vector at a time. A lane without the value of `F::scalar` is repeated alone.
    ///
    /// # Safety
    /// The CPU must have the instructions of `V`, and the slices one length.
    #[inline(always)]
    unsafe fn map_vectors2<V: Vector, F: Kernel2>(a: &[f64], b: &[f64], out: &mut [f64]) {
        let mut i = 0;
        while i < a.len() {
            let n = (a.len() - i).min(V::WIDTH);
            let mut exact = [0.0_f64; 8];
            let all = unsafe {
                let (value, mask) =
                    F::eval(V::load(a.as_ptr().add(i), n), V::load(b.as_ptr().add(i), n));
                value.store(out.as_mut_ptr().add(i), n);
                // Zero minus one sets the sign bit.
                let all = V::splat(0.0).sub_bits_lanes(mask).all_negative();
                if !all {
                    mask.store(exact.as_mut_ptr(), n);
                }
                all
            };
            if !all {
                for (lane, exact) in exact[..n].iter().enumerate() {
                    if exact.to_bits() == 0 {
                        out[i + lane] = F::scalar(a[i + lane], b[i + lane]);
                    }
                }
            }
            i += n;
        }
    }

    /// # Safety
    /// The CPU must have AVX-512F, and the slices one length.
    #[target_feature(enable = "avx512f")]
    pub(crate) unsafe fn map_slice2_avx512<F: Kernel2>(a: &[f64], b: &[f64], out: &mut [f64]) {
        unsafe { map_vectors2::<Zmm, F>(a, b, out) }
    }

    /// # Safety
    /// The CPU must have AVX2 and FMA, and the slices one length.
    #[target_feature(enable = "avx2", enable = "fma")]
    pub(crate) unsafe fn map_slice2_avx2<F: Kernel2>(a: &[f64], b: &[f64], out: &mut [f64]) {
        unsafe { map_vectors2::<Ymm, F>(a, b, out) }
    }

    /// One vector, loaded and then stored in the same buffer.
    ///
    /// # Safety
    /// The CPU must have the instructions of `V`, `i + n` is inside `buf`, and `n <= V::WIDTH`.
    #[inline(always)]
    unsafe fn map_vector_inplace<V: Vector, F: Kernel<1>>(
        buf: &mut [f64],
        i: usize,
        n: usize,
    ) -> bool {
        unsafe {
            let ptr = buf.as_mut_ptr();
            let x = V::load(ptr.add(i), n);
            let covered = F::covers(x);
            if !covered && !F::repairs_uncovered_lanes() {
                return false;
            }
            let ([y], right) = F::eval_checked(x);
            y.store(ptr.add(i), n);
            if !covered || !all_right(right) {
                // The store has replaced the arguments.
                let (xs, out) = (to_array(Some(x)), &mut buf[i..i + n]);
                repair_lanes::<F, 1>(&xs, &mut [out], 0, n, &to_array(right));
            }
            true
        }
    }

    /// Four vectors at a time, then one at a time, the last of them partly filled.
    ///
    /// # Safety
    /// The CPU must have the instructions of `V`.
    #[inline(always)]
    unsafe fn map_vectors_inplace<V: Vector, F: Kernel<1>>(buf: &mut [f64]) {
        let block = 4 * V::WIDTH;
        let mut i = 0;
        while i < buf.len() {
            let rest = buf.len() - i;
            unsafe {
                if rest >= block && map_vector_inplace::<Pair<Pair<V>>, F>(buf, i, block) {
                    i += block;
                    continue;
                }
                let n = if rest < V::WIDTH { rest } else { V::WIDTH };
                if !map_vector_inplace::<V, F>(buf, i, n) {
                    let mut j = 0;
                    while j < n {
                        let v = buf[i + j];
                        buf[i + j] = F::scalar(v)[0];
                        j += 1;
                    }
                }
                i += n;
            }
        }
    }

    /// # Safety
    /// The CPU must have AVX-512F.
    #[target_feature(enable = "avx512f")]
    pub(crate) unsafe fn map_inplace_avx512<F: Kernel<1>>(buf: &mut [f64]) {
        unsafe { map_vectors_inplace::<Zmm, F>(buf) }
    }

    /// # Safety
    /// The CPU must have AVX2 and FMA.
    #[target_feature(enable = "avx2", enable = "fma")]
    pub(crate) unsafe fn map_inplace_avx2<F: Kernel<1>>(buf: &mut [f64]) {
        unsafe { map_vectors_inplace::<Ymm, F>(buf) }
    }
}

/// Two binary64 lanes. WebAssembly has no correctly rounded `f64x2` fused
/// multiply-add. Inside the Dekker band both lanes use the in-range software
/// FMA. A pair outside that band uses [`fma_f64`], one lane at a time.
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
pub(crate) mod wasm {
    use super::{
        Add, Div, Kernel, Lanes, Mul, Neg, Sub, Table32, Table128, fma_f64, map_scalar, sealed,
    };
    use core::arch::wasm32::*;

    #[derive(Clone, Copy)]
    struct V64x2(v128);

    impl Add for V64x2 {
        type Output = Self;
        #[inline(always)]
        fn add(self, b: Self) -> Self {
            Self(f64x2_add(self.0, b.0))
        }
    }
    impl Sub for V64x2 {
        type Output = Self;
        #[inline(always)]
        fn sub(self, b: Self) -> Self {
            Self(f64x2_sub(self.0, b.0))
        }
    }
    impl Mul for V64x2 {
        type Output = Self;
        #[inline(always)]
        fn mul(self, b: Self) -> Self {
            Self(f64x2_mul(self.0, b.0))
        }
    }
    impl Div for V64x2 {
        type Output = Self;
        #[inline(always)]
        fn div(self, b: Self) -> Self {
            Self(f64x2_div(self.0, b.0))
        }
    }
    impl Neg for V64x2 {
        type Output = Self;
        #[inline(always)]
        fn neg(self) -> Self {
            Self(f64x2_neg(self.0))
        }
    }

    #[inline(always)]
    fn lane_f64<const N: usize>(v: v128) -> f64 {
        f64x2_extract_lane::<N>(v)
    }

    /// Exponent field of both `f64` lanes, in i32 lanes 0 and 1.
    #[inline(always)]
    fn exp_field(value: v128) -> v128 {
        let hi = i32x4_shuffle::<1, 3, 1, 3>(value, value);
        i32x4_shr(v128_and(hi, i32x4_splat(0x7fff_ffff)), 20)
    }

    #[inline(always)]
    fn both_in_range(value: v128, lo: i32, span: i32) -> bool {
        let exp = exp_field(value);
        let ge = i32x4_ge(exp, i32x4_splat(lo));
        let le = i32x4_le(i32x4_sub(exp, i32x4_splat(lo)), i32x4_splat(span));
        i32x4_all_true(v128_and(ge, le))
    }

    /// `fma(a, b, c)` for both lanes when every factor is inside the Dekker band
    /// and the addend is inside the software-FMA band. The arithmetic is the
    /// in-range body of [`exact_fma_ro`]. A lane outside that body returns
    /// `None`, and the caller uses [`fma_f64`].
    #[inline(always)]
    fn fma_lanes(a: v128, b: v128, c: v128) -> Option<v128> {
        // Unbiased exponents [-400, 400]. Zero, NaN, and infinity fall through.
        if !both_in_range(a, 623, 800) || !both_in_range(b, 623, 800) {
            return None;
        }
        let c0 = i32x4_extract_lane::<0>(exp_field(c));
        let c1 = i32x4_extract_lane::<1>(exp_field(c));
        let c_ok = |exp: i32, value: f64| value == 0.0 || (124..=1922).contains(&exp);
        if !c_ok(c0, lane_f64::<0>(c)) || !c_ok(c1, lane_f64::<1>(c)) {
            return None;
        }
        let p = f64x2_mul(a, b);
        let pe = crate::simd_wasm::dekker_vec(a, b, p);
        let (s, t) = {
            let sum = f64x2_add(c, p);
            let z = f64x2_sub(sum, c);
            let e = f64x2_add(f64x2_sub(c, f64x2_sub(sum, z)), f64x2_sub(p, z));
            (sum, e)
        };
        let (v, ve) = {
            let sum = f64x2_add(t, pe);
            let z = f64x2_sub(sum, t);
            let e = f64x2_add(f64x2_sub(t, f64x2_sub(sum, z)), f64x2_sub(pe, z));
            (sum, e)
        };
        let ve_nz = f64x2_ne(ve, f64x2_splat(0.0));
        let lsb0 = i64x2_eq(v128_and(v, i64x2_splat(1)), i64x2_splat(0));
        let inexact = v128_and(ve_nz, lsb0);
        let signs_differ = i64x2_ne(
            v128_and(v128_xor(v, ve), i64x2_splat(i64::MIN)),
            i64x2_splat(0),
        );
        let toward = v128_bitselect(i64x2_splat(-1), i64x2_splat(1), signs_differ);
        let uv = i64x2_add(v, v128_and(toward, inexact));
        let y = f64x2_add(s, uv);
        let y_exp = exp_field(y);
        if lane_f64::<0>(y) == 0.0
            || lane_f64::<1>(y) == 0.0
            || i32x4_extract_lane::<0>(y_exp) == 0
            || i32x4_extract_lane::<1>(y_exp) == 0
        {
            return None;
        }
        Some(y)
    }

    impl Lanes for V64x2 {
        #[inline(always)]
        fn splat(v: f64) -> Self {
            Self(f64x2_splat(v))
        }
        #[inline(always)]
        fn fma(self, b: Self, c: Self) -> Self {
            if let Some(value) = fma_lanes(self.0, b.0, c.0) {
                return Self(value);
            }
            let lo = fma_f64(
                lane_f64::<0>(self.0),
                lane_f64::<0>(b.0),
                lane_f64::<0>(c.0),
            );
            let hi = fma_f64(
                lane_f64::<1>(self.0),
                lane_f64::<1>(b.0),
                lane_f64::<1>(c.0),
            );
            Self(f64x2_replace_lane::<1>(f64x2_splat(lo), hi))
        }
        #[inline(always)]
        fn abs(self) -> Self {
            Self(f64x2_abs(self.0))
        }
        #[inline(always)]
        fn zero_where_below(self, key: Self, limit: f64) -> Self {
            let below = f64x2_lt(key.0, f64x2_splat(limit));
            Self(v128_andnot(self.0, below))
        }
        #[inline(always)]
        fn sub_bits(self, bits: u64) -> Self {
            Self(i64x2_sub(self.0, i64x2_splat(bits as i64)))
        }
        #[inline(always)]
        fn and(self, b: Self) -> Self {
            Self(v128_and(self.0, b.0))
        }
        #[inline(always)]
        fn and_not(self, b: Self) -> Self {
            Self(v128_andnot(self.0, b.0))
        }
        #[inline(always)]
        fn all_equal(self, rhs: Self) -> bool {
            lane_f64::<0>(self.0) == lane_f64::<0>(rhs.0)
                && lane_f64::<1>(self.0) == lane_f64::<1>(rhs.0)
        }
        #[inline(always)]
        fn all_negative(self) -> bool {
            lane_f64::<0>(self.0).is_sign_negative() && lane_f64::<1>(self.0).is_sign_negative()
        }
        #[inline(always)]
        fn blend(bits: Self, even: Self, odd: Self) -> Self {
            let low = v128_and(bits.0, i64x2_splat(1));
            let mask = i64x2_ne(low, i64x2_splat(0));
            Self(v128_bitselect(odd.0, even.0, mask))
        }
        #[inline(always)]
        fn negate_by_bit(self, bits: Self, bit: u32) -> Self {
            let shifted = i64x2_shl(bits.0, 63 - bit);
            let sign = v128_and(shifted, i64x2_splat(i64::MIN));
            Self(v128_xor(self.0, sign))
        }
        #[inline(always)]
        fn scale_by_bits5(self, bits: Self) -> Self {
            // `i64x2_shr` is an arithmetic shift. Masking the filled sign bits
            // makes it the logical shift the scalar kernel uses.
            let m = v128_and(i64x2_shr(bits.0, 5), i64x2_shr(i64x2_splat(i64::MAX), 5));
            Self(i64x2_add(self.0, i64x2_shl(m, 52)))
        }
        #[inline(always)]
        fn sqrt(self) -> Self {
            Self(f64x2_sqrt(self.0))
        }
        #[inline(always)]
        fn and_mask(self, mask: u64) -> Self {
            Self(v128_and(self.0, i64x2_splat(mask as i64)))
        }
        #[inline(always)]
        fn shr_bits<const SHIFT: u32>(self) -> Self {
            let shifted = i64x2_shr(self.0, SHIFT);
            let mask = i64x2_splat((u64::MAX >> SHIFT) as i64);
            Self(v128_and(shifted, mask))
        }
        #[inline(always)]
        fn sar_bits<const SHIFT: u32>(self) -> Self {
            Self(i64x2_shr(self.0, SHIFT))
        }
        #[inline(always)]
        fn add_bits(self, bits: Self) -> Self {
            Self(i64x2_add(self.0, bits.0))
        }
        #[inline(always)]
        fn sub_bits_lanes(self, bits: Self) -> Self {
            Self(i64x2_sub(self.0, bits.0))
        }
        #[inline(always)]
        fn ult_bit(self, limit: u64) -> Self {
            let lo = u64::from((i64x2_extract_lane::<0>(self.0) as u64) < limit);
            let hi = u64::from((i64x2_extract_lane::<1>(self.0) as u64) < limit);
            Self(i64x2_replace_lane::<1>(i64x2_splat(lo as i64), hi as i64))
        }
        #[inline(always)]
        fn i64_bits_to_f64(self) -> Self {
            let lo = i64x2_extract_lane::<0>(self.0) as f64;
            let hi = i64x2_extract_lane::<1>(self.0) as f64;
            Self(f64x2_replace_lane::<1>(f64x2_splat(lo), hi))
        }
        #[inline(always)]
        fn all_positive_finite(self) -> bool {
            let lo = lane_f64::<0>(self.0);
            let hi = lane_f64::<1>(self.0);
            lo > 0.0 && lo.is_finite() && hi > 0.0 && hi.is_finite()
        }
    }

    impl sealed::Sealed for V64x2 {
        #[inline(always)]
        fn lookup32(bits: Self, table: &'static Table32) -> (Self, Self) {
            let j0 = (i64x2_extract_lane::<0>(bits.0) as u64) & 31;
            let j1 = (i64x2_extract_lane::<1>(bits.0) as u64) & 31;
            let [hi0, lo0] = table.pairs[j0 as usize];
            let [hi1, lo1] = table.pairs[j1 as usize];
            (
                Self(f64x2_replace_lane::<1>(f64x2_splat(hi0), hi1)),
                Self(f64x2_replace_lane::<1>(f64x2_splat(lo0), lo1)),
            )
        }
        #[inline(always)]
        fn lookup128(bits: Self, table: &'static Table128) -> (Self, Self, Self) {
            let j0 = (i64x2_extract_lane::<0>(bits.0) as u64) & 127;
            let j1 = (i64x2_extract_lane::<1>(bits.0) as u64) & 127;
            let pair = |row: &[f64; 128]| {
                Self(f64x2_replace_lane::<1>(
                    f64x2_splat(row[j0 as usize]),
                    row[j1 as usize],
                ))
            };
            (pair(&table.inv), pair(&table.hi), pair(&table.lo))
        }
    }

    #[inline(always)]
    unsafe fn load2(p: *const f64) -> V64x2 {
        unsafe {
            let lo = p.read();
            let hi = p.add(1).read();
            V64x2(f64x2_replace_lane::<1>(f64x2_splat(lo), hi))
        }
    }

    #[inline(always)]
    unsafe fn store2(v: V64x2, p: *mut f64) {
        unsafe {
            p.write(lane_f64::<0>(v.0));
            p.add(1).write(lane_f64::<1>(v.0));
        }
    }

    /// # Safety
    /// This binary was compiled with `simd128`, and the slices have one length.
    pub(crate) unsafe fn map_slice_simd128<F: Kernel<OUT>, const OUT: usize>(
        xs: &[f64],
        outs: &mut [&mut [f64]; OUT],
    ) {
        let mut i = 0usize;
        while i + 2 <= xs.len() {
            let x = unsafe { load2(xs.as_ptr().add(i)) };
            if F::covers(x) {
                let (y, right) = F::eval_checked(x);
                if right.is_none_or(|r| r.all_negative()) {
                    let mut o = 0;
                    while o < OUT {
                        unsafe { store2(y[o], outs[o].as_mut_ptr().add(i)) };
                        o += 1;
                    }
                } else {
                    map_scalar::<F, OUT>(xs, outs, i..i + 2);
                }
            } else {
                map_scalar::<F, OUT>(xs, outs, i..i + 2);
            }
            i += 2;
        }
        if i < xs.len() {
            map_scalar::<F, OUT>(xs, outs, i..xs.len());
        }
    }
}

/// Two binary64 lanes on AArch64 NEON.
#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
pub(crate) mod neon {
    use super::{
        Add, Div, Kernel, Kernel2, Lanes, Mul, Neg, Pair, Sub, Table32, Table128, map_scalar,
        sealed,
    };
    use core::arch::aarch64::*;

    /// Two binary64 lanes in one NEON 128-bit register.
    #[derive(Clone, Copy)]
    pub(super) struct V64x2(pub(super) float64x2_t);

    impl Add for V64x2 {
        type Output = Self;
        #[inline(always)]
        fn add(self, b: Self) -> Self {
            unsafe { Self(vaddq_f64(self.0, b.0)) }
        }
    }
    impl Sub for V64x2 {
        type Output = Self;
        #[inline(always)]
        fn sub(self, b: Self) -> Self {
            unsafe { Self(vsubq_f64(self.0, b.0)) }
        }
    }
    impl Mul for V64x2 {
        type Output = Self;
        #[inline(always)]
        fn mul(self, b: Self) -> Self {
            unsafe { Self(vmulq_f64(self.0, b.0)) }
        }
    }
    impl Div for V64x2 {
        type Output = Self;
        #[inline(always)]
        fn div(self, b: Self) -> Self {
            unsafe { Self(vdivq_f64(self.0, b.0)) }
        }
    }
    impl Neg for V64x2 {
        type Output = Self;
        #[inline(always)]
        fn neg(self) -> Self {
            unsafe { Self(vnegq_f64(self.0)) }
        }
    }

    impl Lanes for V64x2 {
        #[inline(always)]
        fn splat(v: f64) -> Self {
            unsafe { Self(vdupq_n_f64(v)) }
        }
        #[inline(always)]
        fn fma(self, b: Self, c: Self) -> Self {
            // ARM `vfmaq_f64(a, b, c)` computes `a + b * c`.
            unsafe { Self(vfmaq_f64(c.0, self.0, b.0)) }
        }
        #[inline(always)]
        fn abs(self) -> Self {
            unsafe { Self(vabsq_f64(self.0)) }
        }
        #[inline(always)]
        fn sqrt(self) -> Self {
            unsafe { Self(vsqrtq_f64(self.0)) }
        }
        #[inline(always)]
        fn zero_where_below(self, key: Self, limit: f64) -> Self {
            unsafe {
                let below = vcltq_f64(key.0, vdupq_n_f64(limit));
                let kept = vbicq_u64(vreinterpretq_u64_f64(self.0), below);
                Self(vreinterpretq_f64_u64(kept))
            }
        }
        #[inline(always)]
        fn sub_bits(self, bits: u64) -> Self {
            unsafe {
                let a = vreinterpretq_u64_f64(self.0);
                Self(vreinterpretq_f64_u64(vsubq_u64(a, vdupq_n_u64(bits))))
            }
        }
        #[inline(always)]
        fn and(self, b: Self) -> Self {
            unsafe {
                let (a, b) = (vreinterpretq_u64_f64(self.0), vreinterpretq_u64_f64(b.0));
                Self(vreinterpretq_f64_u64(vandq_u64(a, b)))
            }
        }
        #[inline(always)]
        fn and_not(self, b: Self) -> Self {
            unsafe {
                let (a, b) = (vreinterpretq_u64_f64(self.0), vreinterpretq_u64_f64(b.0));
                Self(vreinterpretq_f64_u64(vbicq_u64(a, b)))
            }
        }
        #[inline(always)]
        fn all_equal(self, rhs: Self) -> bool {
            // SAFETY: NEON is enabled by the enclosing module cfg.
            unsafe {
                let eq = vceqq_f64(self.0, rhs.0);
                (vgetq_lane_u64::<0>(eq) & vgetq_lane_u64::<1>(eq)) == u64::MAX
            }
        }
        #[inline(always)]
        fn all_negative(self) -> bool {
            unsafe {
                let u = vreinterpretq_u64_f64(self.0);
                let both = vgetq_lane_u64::<0>(u) & vgetq_lane_u64::<1>(u);
                (both >> 63) != 0
            }
        }
        #[inline(always)]
        fn blend(bits: Self, even: Self, odd: Self) -> Self {
            unsafe {
                let low = vandq_u64(vreinterpretq_u64_f64(bits.0), vdupq_n_u64(1));
                let mask = vceqq_u64(low, vdupq_n_u64(1));
                Self(vbslq_f64(mask, odd.0, even.0))
            }
        }
        #[inline(always)]
        fn negate_by_bit(self, bits: Self, bit: u32) -> Self {
            unsafe {
                let shift = vdupq_n_s64((63 - bit) as i64);
                let shifted = vshlq_u64(vreinterpretq_u64_f64(bits.0), shift);
                let sign = vandq_u64(shifted, vdupq_n_u64(1u64 << 63));
                Self(vreinterpretq_f64_u64(veorq_u64(
                    vreinterpretq_u64_f64(self.0),
                    sign,
                )))
            }
        }
        #[inline(always)]
        fn scale_by_bits5(self, bits: Self) -> Self {
            unsafe {
                let m = vshrq_n_u64::<5>(vreinterpretq_u64_f64(bits.0));
                let add = vshlq_n_u64::<52>(m);
                Self(vreinterpretq_f64_u64(vaddq_u64(
                    vreinterpretq_u64_f64(self.0),
                    add,
                )))
            }
        }
        #[inline(always)]
        fn and_mask(self, mask: u64) -> Self {
            unsafe {
                let a = vreinterpretq_u64_f64(self.0);
                Self(vreinterpretq_f64_u64(vandq_u64(a, vdupq_n_u64(mask))))
            }
        }
        #[inline(always)]
        fn shr_bits<const SHIFT: u32>(self) -> Self {
            unsafe {
                let a = vreinterpretq_u64_f64(self.0);
                let r = vshlq_u64(a, vdupq_n_s64(-(SHIFT as i64)));
                Self(vreinterpretq_f64_u64(r))
            }
        }
        #[inline(always)]
        fn sar_bits<const SHIFT: u32>(self) -> Self {
            unsafe {
                let a = vreinterpretq_s64_f64(self.0);
                let r = vshlq_s64(a, vdupq_n_s64(-(SHIFT as i64)));
                Self(vreinterpretq_f64_s64(r))
            }
        }
        #[inline(always)]
        fn add_bits(self, bits: Self) -> Self {
            unsafe {
                let (a, b) = (vreinterpretq_u64_f64(self.0), vreinterpretq_u64_f64(bits.0));
                Self(vreinterpretq_f64_u64(vaddq_u64(a, b)))
            }
        }
        #[inline(always)]
        fn sub_bits_lanes(self, bits: Self) -> Self {
            unsafe {
                let (a, b) = (vreinterpretq_u64_f64(self.0), vreinterpretq_u64_f64(bits.0));
                Self(vreinterpretq_f64_u64(vsubq_u64(a, b)))
            }
        }
        #[inline(always)]
        fn ult_bit(self, limit: u64) -> Self {
            unsafe {
                let a = vreinterpretq_u64_f64(self.0);
                let less = vcltq_u64(a, vdupq_n_u64(limit));
                Self(vreinterpretq_f64_u64(vandq_u64(less, vdupq_n_u64(1))))
            }
        }
        #[inline(always)]
        fn i64_bits_to_f64(self) -> Self {
            unsafe { Self(vcvtq_f64_s64(vreinterpretq_s64_f64(self.0))) }
        }
        #[inline(always)]
        fn all_positive_finite(self) -> bool {
            unsafe {
                let pos = vcgtq_f64(self.0, vdupq_n_f64(0.0));
                let fin = vcltq_f64(self.0, vdupq_n_f64(f64::INFINITY));
                let ok = vandq_u64(pos, fin);
                (vgetq_lane_u64::<0>(ok) & vgetq_lane_u64::<1>(ok)) != 0
            }
        }
    }

    impl sealed::Sealed for V64x2 {
        #[inline(always)]
        fn lookup32(bits: Self, table: &'static Table32) -> (Self, Self) {
            unsafe {
                let u = vreinterpretq_u64_f64(bits.0);
                let j0 = (vgetq_lane_u64::<0>(u) & 31) as usize;
                let j1 = (vgetq_lane_u64::<1>(u) & 31) as usize;
                let [hi0, lo0] = table.pairs[j0];
                let [hi1, lo1] = table.pairs[j1];
                (
                    Self(vld1q_f64([hi0, hi1].as_ptr())),
                    Self(vld1q_f64([lo0, lo1].as_ptr())),
                )
            }
        }
        #[inline(always)]
        fn lookup128(bits: Self, table: &'static Table128) -> (Self, Self, Self) {
            unsafe {
                let u = vreinterpretq_u64_f64(bits.0);
                let j0 = (vgetq_lane_u64::<0>(u) & 127) as usize;
                let j1 = (vgetq_lane_u64::<1>(u) & 127) as usize;
                (
                    Self(vld1q_f64([table.inv[j0], table.inv[j1]].as_ptr())),
                    Self(vld1q_f64([table.hi[j0], table.hi[j1]].as_ptr())),
                    Self(vld1q_f64([table.lo[j0], table.lo[j1]].as_ptr())),
                )
            }
        }
    }

    trait Vector: Lanes {
        const WIDTH: usize;
        /// Reads `n` numbers, `1 <= n <= WIDTH`. The other lanes repeat the first one.
        unsafe fn load(p: *const f64, n: usize) -> Self;
        /// Writes the first `n` lanes.
        unsafe fn store(self, p: *mut f64, n: usize);
    }

    impl Vector for V64x2 {
        const WIDTH: usize = 2;
        #[inline(always)]
        unsafe fn load(p: *const f64, n: usize) -> Self {
            unsafe {
                if n == 2 {
                    Self(vld1q_f64(p))
                } else {
                    Self(vld1q_dup_f64(p))
                }
            }
        }
        #[inline(always)]
        unsafe fn store(self, p: *mut f64, n: usize) {
            unsafe {
                if n == 2 {
                    vst1q_f64(p, self.0);
                } else {
                    vst1q_lane_f64::<0>(p, self.0);
                }
            }
        }
    }

    /// Reads and writes whole pairs only, `n == WIDTH`.
    impl<V: Vector> Vector for Pair<V> {
        const WIDTH: usize = 2 * V::WIDTH;
        #[inline(always)]
        unsafe fn load(p: *const f64, _: usize) -> Self {
            unsafe { Self(V::load(p, V::WIDTH), V::load(p.add(V::WIDTH), V::WIDTH)) }
        }
        #[inline(always)]
        unsafe fn store(self, p: *mut f64, _: usize) {
            unsafe {
                self.0.store(p, V::WIDTH);
                self.1.store(p.add(V::WIDTH), V::WIDTH);
            }
        }
    }

    #[inline(never)]
    #[cold]
    fn repair_lanes<F: Kernel<OUT>, const OUT: usize>(
        xs: &[f64],
        outs: &mut [&mut [f64]; OUT],
        i: usize,
        n: usize,
        right: &[f64; 8],
    ) {
        let mut lane = 0;
        while lane < n {
            let v = xs[i + lane];
            if !right[lane].is_sign_negative() || !F::lane_in_domain(v) {
                let y = F::scalar(v);
                let mut o = 0;
                while o < OUT {
                    outs[o][i + lane] = y[o];
                    o += 1;
                }
            }
            lane += 1;
        }
    }

    #[inline(always)]
    fn all_right<V: Vector>(right: Option<V>) -> bool {
        match right {
            Some(right) => right.all_negative(),
            None => true,
        }
    }

    #[inline(always)]
    unsafe fn to_array<V: Vector>(v: Option<V>) -> [f64; 8] {
        let mut lanes = [-1.0; 8];
        if let Some(v) = v {
            unsafe { v.store(lanes.as_mut_ptr(), V::WIDTH) };
        }
        lanes
    }

    /// # Safety
    /// This binary was compiled with NEON.
    #[target_feature(enable = "neon")]
    #[inline(never)]
    fn separate_neon<V: Vector, F: Kernel<OUT>, const OUT: usize>(x: V) -> [V; OUT] {
        F::eval(x)
    }

    #[inline(always)]
    unsafe fn eval_lanes<V: Vector, F: Kernel<OUT>, const OUT: usize>(
        x: V,
    ) -> ([V; OUT], Option<V>) {
        if !F::SEPARATE {
            return F::eval_checked(x);
        }
        (unsafe { separate_neon::<V, F, OUT>(x) }, None)
    }

    #[inline(always)]
    unsafe fn map_vector<V: Vector, F: Kernel<OUT>, const OUT: usize>(
        xs: &[f64],
        outs: &mut [&mut [f64]; OUT],
        i: usize,
        n: usize,
    ) -> bool {
        unsafe {
            let x = V::load(xs.as_ptr().add(i), n);
            let covered = F::covers(x);
            if !covered && !F::repairs_uncovered_lanes() {
                return false;
            }
            let (y, right) = eval_lanes::<V, F, OUT>(x);
            let mut o = 0;
            while o < OUT {
                y[o].store(outs[o].as_mut_ptr().add(i), n);
                o += 1;
            }
            if !covered || !all_right(right) {
                repair_lanes::<F, OUT>(xs, outs, i, n, &to_array(right));
            }
            true
        }
    }

    /// # Safety
    /// This binary was compiled with NEON, and the slices have one length.
    pub(crate) unsafe fn map_slice_neon<F: Kernel<OUT>, const OUT: usize>(
        xs: &[f64],
        outs: &mut [&mut [f64]; OUT],
    ) {
        let block = 4 * V64x2::WIDTH;
        let mut i = 0;
        while i < xs.len() {
            let rest = xs.len() - i;
            unsafe {
                if rest >= block && map_vector::<Pair<Pair<V64x2>>, F, OUT>(xs, outs, i, block) {
                    i += block;
                    continue;
                }
                let n = if rest < V64x2::WIDTH {
                    rest
                } else {
                    V64x2::WIDTH
                };
                if !map_vector::<V64x2, F, OUT>(xs, outs, i, n) {
                    map_scalar::<F, OUT>(xs, outs, i..i + n);
                }
                i += n;
            }
        }
    }

    /// One vector at a time. A lane without the value of `F::scalar` is repeated alone.
    ///
    /// # Safety
    /// This binary was compiled with NEON, and the slices have one length.
    pub(crate) unsafe fn map_slice2_neon<F: Kernel2>(a: &[f64], b: &[f64], out: &mut [f64]) {
        let mut i = 0;
        while i < a.len() {
            let n = (a.len() - i).min(V64x2::WIDTH);
            let mut exact = [0.0_f64; V64x2::WIDTH];
            let all = unsafe {
                let y = V64x2::load(a.as_ptr().add(i), n);
                let (value, mask) = F::eval(y, V64x2::load(b.as_ptr().add(i), n));
                value.store(out.as_mut_ptr().add(i), n);
                mask.store(exact.as_mut_ptr(), n);
                // Zero minus one sets the sign bit.
                V64x2::splat(0.0).sub_bits_lanes(mask).all_negative()
            };
            if !all {
                for (lane, exact) in exact[..n].iter().enumerate() {
                    if exact.to_bits() == 0 {
                        out[i + lane] = F::scalar(a[i + lane], b[i + lane]);
                    }
                }
            }
            i += n;
        }
    }

    #[inline(always)]
    unsafe fn map_switch_vector<V, A, B, C, D>(xs: &[f64], out: &mut [f64], i: usize, n: usize)
    where
        V: Vector,
        A: Kernel<1>,
        B: Kernel<1>,
        C: Kernel<1>,
        D: Kernel<1>,
    {
        unsafe {
            let x = V::load(xs.as_ptr().add(i), n);
            let ([y], right) = if A::covers(x) {
                eval_lanes::<V, A, 1>(x)
            } else if B::covers(x) {
                eval_lanes::<V, B, 1>(x)
            } else if C::covers(x) {
                eval_lanes::<V, C, 1>(x)
            } else {
                if !map_vector::<V, D, 1>(xs, &mut [out], i, n) {
                    map_scalar::<D, 1>(xs, &mut [out], i..i + n);
                }
                return;
            };
            debug_assert!(right.is_none(), "a class without a check");
            y.store(out.as_mut_ptr().add(i), n);
        }
    }

    /// # Safety
    /// This binary was compiled with NEON, and the slices have one length.
    pub(crate) unsafe fn map_switch_neon<A, B, C, D>(xs: &[f64], out: &mut [f64])
    where
        A: Kernel<1>,
        B: Kernel<1>,
        C: Kernel<1>,
        D: Kernel<1>,
    {
        let mut i = 0;
        while i < xs.len() {
            let rest = xs.len() - i;
            unsafe {
                if rest >= 2 * V64x2::WIDTH {
                    let n = 2 * V64x2::WIDTH;
                    map_switch_vector::<Pair<V64x2>, A, B, C, D>(xs, out, i, n);
                    i += n;
                    continue;
                }
                let n = if rest < V64x2::WIDTH {
                    rest
                } else {
                    V64x2::WIDTH
                };
                map_switch_vector::<V64x2, A, B, C, D>(xs, out, i, n);
                i += n;
            }
        }
    }

    #[inline(always)]
    unsafe fn map_vector_inplace<V: Vector, F: Kernel<1>>(
        buf: &mut [f64],
        i: usize,
        n: usize,
    ) -> bool {
        unsafe {
            let ptr = buf.as_mut_ptr();
            let x = V::load(ptr.add(i), n);
            let covered = F::covers(x);
            if !covered && !F::repairs_uncovered_lanes() {
                return false;
            }
            let ([y], right) = F::eval_checked(x);
            y.store(ptr.add(i), n);
            if !covered || !all_right(right) {
                let (xs, out) = (to_array(Some(x)), &mut buf[i..i + n]);
                repair_lanes::<F, 1>(&xs, &mut [out], 0, n, &to_array(right));
            }
            true
        }
    }

    /// # Safety
    /// This binary was compiled with NEON.
    pub(crate) unsafe fn map_inplace_neon<F: Kernel<1>>(buf: &mut [f64]) {
        let block = 4 * V64x2::WIDTH;
        let mut i = 0;
        while i < buf.len() {
            let rest = buf.len() - i;
            unsafe {
                if rest >= block && map_vector_inplace::<Pair<Pair<V64x2>>, F>(buf, i, block) {
                    i += block;
                    continue;
                }
                let n = if rest < V64x2::WIDTH {
                    rest
                } else {
                    V64x2::WIDTH
                };
                if !map_vector_inplace::<V64x2, F>(buf, i, n) {
                    let mut j = 0;
                    while j < n {
                        let v = buf[i + j];
                        buf[i + j] = F::scalar(v)[0];
                        j += 1;
                    }
                }
                i += n;
            }
        }
    }
}
