// MIT License
// Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>

//! One kernel body for a single binary64 and for SIMD vectors of them.
//!
//! A kernel written over [`Lanes`] compiles to the scalar function and to its AVX2 and
//! AVX-512F slices. Every lane goes through the same IEEE-754 operations in the same
//! order, so a slice returns the bits of the scalar function.
//!
//! Vector code here and in the kernels consists of `#[inline(always)]` functions. A closure,
//! or a library function such as `array::map`, does not have the target features of its
//! caller. It would stay a call, and each of its intrinsics another one.

use core::ops::{Add, Div, Mul, Neg, Sub};

use crate::eft::{fma_f64, two_prod_fma};

#[cfg(all(feature = "std", target_arch = "x86_64"))]
mod map;
pub(crate) mod packed;
pub(crate) mod quick;
pub(crate) mod raised;
pub(crate) mod sum;

/// One binary64 or a vector of them. Arithmetic acts on each lane.
///
/// Methods with a `bits` argument read integer fields from the lowest mantissa bits of
/// `bits`. A sum such as `x + 1.5 * 2^52` leaves the rounded `x` there.
pub(crate) trait Lanes:
    Copy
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
    /// `self` in the lanes where it is above `b`, `b` in the others. So a NaN in `b` stays, and
    /// one in `self` does not.
    fn larger(self, b: Self) -> Self;
    /// `self` in the lanes where it is below `b`, `b` in the others, NaN included.
    fn smaller(self, b: Self) -> Self;
    /// `inside` in the lanes with `self <= limit`, `outside` in the others, NaN included.
    fn choose(self, limit: f64, inside: Self, outside: Self) -> Self;
    /// The magnitude of `self` with the sign of `sign`.
    fn with_sign_of(self, sign: Self) -> Self;
    /// Sets the sign bit in the lanes with `self <= limit`. A NaN clears it.
    #[inline(always)]
    fn at_most(self, limit: f64) -> Self {
        self.choose(limit, Self::splat(-0.0), Self::splat(0.0))
    }
    /// Sets the sign bit in the lanes with `self == b`. A NaN clears it.
    fn same(self, b: Self) -> Self;

    // Range tests leave their answer in the sign bit of each lane. They are integer
    // operations, which do not compete with the multiplications of the kernel for the
    // floating-point units, and one branch then settles any number of lanes.

    /// `self.to_bits() - bits` modulo `2^64`. For a lane without a sign, the sign bit of the
    /// result tells whether the lane is below `f64::from_bits(bits)`.
    fn sub_bits(self, bits: u64) -> Self;
    /// `self.to_bits() + bits` modulo `2^64`.
    #[inline(always)]
    fn add_bits(self, bits: u64) -> Self {
        self.sub_bits(bits.wrapping_neg())
    }
    /// `self.to_bits() - b.to_bits()` modulo `2^64`.
    fn sub_bits_lanes(self, b: Self) -> Self;
    /// Sets the sign bit in the lanes with `|lane| <= limit`. A NaN clears it.
    #[inline(always)]
    fn abs_within(self, limit: f64) -> Self {
        self.abs().sub_bits(limit.to_bits() + 1)
    }
    /// Sets the sign bit in the lanes with `low <= lane <= high`, for limits without a sign. A
    /// lane with a sign clears it, `-0.0` too.
    #[inline(always)]
    fn within(self, low: f64, high: f64) -> Self {
        // A lane below `low` wraps around and gets a sign, like most negative numbers.
        let above = self.sub_bits(low.to_bits());
        above
            .sub_bits(high.to_bits() - low.to_bits() + 1)
            .and_not(above)
    }
    /// `self & b`, bit by bit.
    fn and(self, b: Self) -> Self;
    /// `self & !b`, bit by bit.
    fn and_not(self, b: Self) -> Self;
    /// Whether the sign bit is set in every lane.
    fn all_negative(self) -> bool;

    /// `odd` in the lanes with bit 0 of `bits` set, `even` in the others.
    fn blend(bits: Self, even: Self, odd: Self) -> Self;
    /// [`Lanes::blend`] of two constants, given as bit patterns.
    #[inline(always)]
    fn pick(bits: Self, pair: &'static [u64; 2]) -> Self {
        Self::blend(bits, Self::splat_bits(pair[0]), Self::splat_bits(pair[1]))
    }
    /// Flips the sign of the lanes with bit number `bit` of `bits` set. Bit 63 is the
    /// sign of `bits`.
    fn negate_by_bit(self, bits: Self, bit: u32) -> Self;
    /// The `table` entry, high and low part, whose index is in bits 0 to 4 of `bits`.
    fn lookup32(bits: Self, table: &'static Table32) -> (Self, Self);
    /// The `table` entry whose index is in bits 0 to 6 of `bits`.
    fn lookup128(bits: Self, table: &'static Table128) -> [Self; 4];
    /// The row of `table` whose index is in bits 0 to 6 of `bits`.
    fn lookup_row(bits: Self, table: &'static Rows) -> [Self; 13];
    /// `self * 2^m` with `m` in bits 5 and up of `bits`. Requires a normal result.
    fn scale_by_bits5(self, bits: Self) -> Self;
    /// `self.to_bits() & mask`.
    fn and_mask(self, mask: u64) -> Self;
    /// Logical shift of the bit pattern, `self.to_bits() >> SHIFT`.
    fn shr_bits<const SHIFT: u32>(self) -> Self;
}

/// Thirty-two double-double values, once as pairs and once as two rows.
#[repr(C, align(64))]
pub(crate) struct Table32 {
    pub(crate) pairs: [[f64; 2]; 32],
    rows: [[f64; 32]; 2],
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

/// 128 entries of four values.
///
/// The entries do not fit into registers. A load of a whole entry for each lane and a
/// transposition take less time than a gather for each value.
#[repr(C, align(64))]
pub(crate) struct Table128(pub(crate) [[f64; 4]; 128]);

/// 128 rows of thirteen values. The other three of each row are zeros.
#[repr(C, align(64))]
pub(crate) struct Rows([[f64; 16]; 128]);

impl Rows {
    pub(crate) const fn new() -> Self {
        Self([[0.0; 16]; 128])
    }

    /// The constant `value` as the row at `place`.
    pub(crate) const fn with_constant(mut self, place: usize, value: f64) -> Self {
        self.0[place][0] = value;
        self
    }

    /// Writes `rows` to the places from `first` on. The place after the last one is the first
    /// one.
    pub(crate) const fn with(mut self, first: usize, rows: &[[f64; 13]]) -> Self {
        let mut i = 0;
        while i < rows.len() {
            let mut k = 0;
            while k < 13 {
                self.0[(first + i) % 128][k] = rows[i][k];
                k += 1;
            }
            i += 1;
        }
        self
    }
}

/// `a + b` as an exact sum of the rounded sum and its error (Knuth).
#[inline(always)]
pub(crate) fn two_sum<V: Copy + Add<Output = V> + Sub<Output = V>>(a: V, b: V) -> (V, V) {
    let s = a + b;
    let bb = s - a;
    (s, (a - (s - bb)) + (b - bb))
}

/// [`two_sum`] for `|a| >= |b|` or `a == 0` (Dekker).
#[inline(always)]
pub(crate) fn fast_two_sum<L: Lanes>(a: L, b: L) -> (L, L) {
    let s = a + b;
    (s, b - (s - a))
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
    fn larger(self, b: Self) -> Self {
        if self > b { self } else { b }
    }
    #[inline(always)]
    fn smaller(self, b: Self) -> Self {
        if self < b { self } else { b }
    }
    #[inline(always)]
    fn choose(self, limit: f64, inside: Self, outside: Self) -> Self {
        if self <= limit { inside } else { outside }
    }
    #[inline(always)]
    fn same(self, b: Self) -> Self {
        if self == b { -0.0 } else { 0.0 }
    }
    #[inline(always)]
    fn with_sign_of(self, sign: Self) -> Self {
        crate::elem::copysign_f64(self, sign)
    }
    #[inline(always)]
    fn sub_bits(self, bits: u64) -> Self {
        f64::from_bits(self.to_bits().wrapping_sub(bits))
    }
    #[inline(always)]
    fn sub_bits_lanes(self, b: Self) -> Self {
        self.sub_bits(b.to_bits())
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
    fn lookup32(bits: Self, table: &'static Table32) -> (Self, Self) {
        let [hi, lo] = table.pairs[(bits.to_bits() & 31) as usize];
        (hi, lo)
    }
    #[inline(always)]
    fn lookup128(bits: Self, table: &'static Table128) -> [Self; 4] {
        table.0[(bits.to_bits() & 127) as usize]
    }
    #[inline(always)]
    fn lookup_row(bits: Self, table: &'static Rows) -> [Self; 13] {
        let mut row = [0.0; 13];
        row.copy_from_slice(&table.0[(bits.to_bits() & 127) as usize][..13]);
        row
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
}

/// Two vectors side by side, or two numbers. The operations of one half mostly wait for each
/// other, and those of the other one fill the gaps.
#[derive(Clone, Copy)]
pub(crate) struct Pair<V>(V, V);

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
    fn larger(self, b: Self) -> Self {
        Self(self.0.larger(b.0), self.1.larger(b.1))
    }
    #[inline(always)]
    fn smaller(self, b: Self) -> Self {
        Self(self.0.smaller(b.0), self.1.smaller(b.1))
    }
    #[inline(always)]
    fn choose(self, limit: f64, inside: Self, outside: Self) -> Self {
        Self(
            self.0.choose(limit, inside.0, outside.0),
            self.1.choose(limit, inside.1, outside.1),
        )
    }
    #[inline(always)]
    fn same(self, b: Self) -> Self {
        Self(self.0.same(b.0), self.1.same(b.1))
    }
    #[inline(always)]
    fn with_sign_of(self, sign: Self) -> Self {
        Self(self.0.with_sign_of(sign.0), self.1.with_sign_of(sign.1))
    }
    #[inline(always)]
    fn sub_bits(self, bits: u64) -> Self {
        Self(self.0.sub_bits(bits), self.1.sub_bits(bits))
    }
    #[inline(always)]
    fn sub_bits_lanes(self, b: Self) -> Self {
        Self(self.0.sub_bits_lanes(b.0), self.1.sub_bits_lanes(b.1))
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
    fn lookup32(bits: Self, table: &'static Table32) -> (Self, Self) {
        let (a_hi, a_lo) = V::lookup32(bits.0, table);
        let (b_hi, b_lo) = V::lookup32(bits.1, table);
        (Self(a_hi, b_hi), Self(a_lo, b_lo))
    }
    #[inline(always)]
    fn lookup128(bits: Self, table: &'static Table128) -> [Self; 4] {
        pairs(V::lookup128(bits.0, table), V::lookup128(bits.1, table))
    }
    #[inline(always)]
    fn lookup_row(bits: Self, table: &'static Rows) -> [Self; 13] {
        pairs(V::lookup_row(bits.0, table), V::lookup_row(bits.1, table))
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
}

/// The pair of `a[i]` and `b[i]` for every `i`.
#[inline(always)]
fn pairs<V: Copy, const N: usize>(a: [V; N], b: [V; N]) -> [Pair<V>; N] {
    let mut all = [Pair(a[0], b[0]); N];
    let mut i = 1;
    while i < N {
        all[i] = Pair(a[i], b[i]);
        i += 1;
    }
    all
}

/// A function of one variable, computed in up to three ways that return the same bits.
pub(crate) trait Kernel<const OUT: usize> {
    /// Nanoseconds for one argument on a desktop CPU, roughly. They decide how many threads
    /// share a slice.
    const NS: f64;

    /// A computation for the common arguments. It is the loop over a slice. The second value has
    /// the sign bit set in the lanes whose results are final. The others hold any number.
    fn quick<L: Lanes>(x: L) -> ([L; OUT], L);

    /// A longer computation for the arguments that [`Kernel::quick`] leaves open.
    #[inline(always)]
    fn full<L: Lanes>(x: L) -> ([L; OUT], L) {
        ([x; OUT], L::splat(0.0))
    }

    /// The function itself, for the arguments that are still open.
    fn scalar(x: f64) -> [f64; OUT];
}

/// Whether the vector code of `F` has a final result for `x`.
#[cfg(test)]
fn is_covered<F: Kernel<OUT>, const OUT: usize>(x: f64) -> bool {
    F::quick(x).1.is_sign_negative() || F::full(x).1.is_sign_negative()
}

/// Checks that the vector code of `F` covers the arguments that are `inside` and no others.
/// Then it calls [`check_bits`].
#[cfg(test)]
pub(crate) fn check_limits<F: Kernel<OUT>, const OUT: usize>(
    limits: &[f64],
    inside: impl Fn(f64) -> bool,
) {
    for x in around(limits) {
        assert_eq!(is_covered::<F, OUT>(x), inside(x), "{x:e}");
    }
    check_bits::<F, OUT>(limits);
}

/// Checks that a slice has the bits of the scalar function with each number [`around`] the
/// `limits` in any lane.
#[cfg(test)]
pub(crate) fn check_bits<F: Kernel<OUT>, const OUT: usize>(limits: &[f64]) {
    for x in around(limits) {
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

/// The `limits`, zero and the ends of the number line, with their neighbours and negatives.
#[cfg(test)]
fn around(limits: &[f64]) -> impl Iterator<Item = f64> {
    let ends = [0.0, f64::MAX, f64::INFINITY, f64::NAN];
    ends.into_iter()
        .chain(limits.iter().copied())
        .flat_map(|v| [v.next_down(), v, v.next_up()])
        .flat_map(|v| [v, -v])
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
    if let Some(map) = x86::best::<F, OUT>(xs.len()) {
        let outs = outs.each_mut().map(|out| out.as_mut_ptr());
        // Safety: the slices have one length and do not overlap.
        return unsafe { map(xs.as_ptr(), outs, xs.len()) };
    }
    for (i, &x) in xs.iter().enumerate() {
        for (out, y) in outs.iter_mut().zip(F::scalar(x)) {
            out[i] = y;
        }
    }
}

/// [`map_slice`] on several threads, for a slice that is worth it.
///
/// Every thread writes a part of its own, so the bits are those of [`map_slice`].
#[inline]
pub(crate) fn map_slice_parallel<F: Kernel<1>>(xs: &[f64], out: &mut [f64]) {
    assert_eq!(xs.len(), out.len(), "slice lengths differ");
    let ns = F::NS * xs.len() as f64;
    crate::shared::for_rows(
        out,
        PART,
        ns,
        || (),
        |(), i, out| {
            map_slice::<F, 1>(&xs[i * PART..][..out.len()], [out]);
        },
    );
}

/// Numbers that a thread takes at once.
pub(crate) const PART: usize = 1024;

/// Replaces each element of `buf` by its image under the kernel `F`.
#[inline]
pub(crate) fn map_slice_inplace<F: Kernel<1>>(buf: &mut [f64]) {
    #[cfg(all(feature = "std", target_arch = "x86_64"))]
    if let Some(map) = x86::best::<F, 1>(buf.len()) {
        let p = buf.as_mut_ptr();
        // Safety: the one output is the input.
        return unsafe { map(p, [p], buf.len()) };
    }
    for x in buf {
        [*x] = F::scalar(*x);
    }
}

/// Runs the kernel `F` on every SIMD instruction set of this CPU, for slices of many
/// lengths, and compares the bits with [`Kernel::scalar`].
#[cfg(all(test, feature = "std", target_arch = "x86_64"))]
pub(crate) fn assert_isas_match_scalar<F: Kernel<OUT>, const OUT: usize>(xs: &[f64]) {
    let mut isas: alloc::vec::Vec<(&str, map::Map<OUT>)> = alloc::vec::Vec::new();
    if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
        isas.push(("avx2", x86::map_avx2::<F, OUT>));
    }
    if std::is_x86_feature_detected!("avx512f") {
        isas.push(("avx512f", x86::map_avx512::<F, OUT>));
    }

    const UNTOUCHED: f64 = 12_345.0;
    for (isa, map) in isas {
        for n in (0..=17).chain(xs.len() - 9..=xs.len()) {
            let mut buffers = [(); OUT].map(|()| alloc::vec![UNTOUCHED; n + 8]);
            let outs = buffers.each_mut().map(|b| b.as_mut_ptr());
            // Safety: the CPU has the instruction set, and there is room for `n` numbers.
            unsafe { map(xs.as_ptr(), outs, n) };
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
    use super::map::{Map, Open, Vector, finish, map_vectors};
    use super::{Add, Div, Kernel, Lanes, Mul, Neg, Pair, Rows, Sub, Table32, Table128};
    use core::arch::x86_64::*;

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
        fn larger(self, b: Self) -> Self {
            unsafe { Self(_mm512_max_pd(self.0, b.0)) }
        }
        #[inline(always)]
        fn smaller(self, b: Self) -> Self {
            unsafe { Self(_mm512_min_pd(self.0, b.0)) }
        }
        #[inline(always)]
        fn choose(self, limit: f64, inside: Self, outside: Self) -> Self {
            unsafe {
                let within = _mm512_cmp_pd_mask::<_CMP_LE_OQ>(self.0, _mm512_set1_pd(limit));
                Self(_mm512_mask_blend_pd(within, outside.0, inside.0))
            }
        }
        #[inline(always)]
        fn same(self, b: Self) -> Self {
            unsafe {
                let same = _mm512_cmp_pd_mask::<_CMP_EQ_OQ>(self.0, b.0);
                Self(_mm512_castsi512_pd(_mm512_maskz_set1_epi64(same, -1)))
            }
        }
        #[inline(always)]
        fn with_sign_of(self, sign: Self) -> Self {
            unsafe {
                // Bits of b where c is set, bits of a in the other places
                Self(_mm512_castsi512_pd(_mm512_ternarylogic_epi64::<0xd8>(
                    _mm512_castpd_si512(self.0),
                    _mm512_castpd_si512(sign.0),
                    _mm512_set1_epi64(i64::MIN),
                )))
            }
        }
        #[inline(always)]
        fn sub_bits(self, bits: u64) -> Self {
            self.sub_bits_lanes(Self::splat_bits(bits))
        }
        #[inline(always)]
        fn sub_bits_lanes(self, b: Self) -> Self {
            unsafe {
                let (a, b) = (_mm512_castpd_si512(self.0), _mm512_castpd_si512(b.0));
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
        fn lookup128(bits: Self, table: &'static Table128) -> [Self; 4] {
            unsafe { four_columns(&entries(&table.0, bits), 0) }
        }
        #[inline(always)]
        fn lookup_row(bits: Self, table: &'static Rows) -> [Self; 13] {
            unsafe {
                let rows = entries(&table.0, bits);
                let [a, b, c, d] = four_columns(&rows, 0);
                let [e, f, g, h] = four_columns(&rows, 4);
                let [i, j, k, l] = four_columns(&rows, 8);
                let [m, ..] = four_columns(&rows, 12);
                [a, b, c, d, e, f, g, h, i, j, k, l, m]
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

    /// The entry of `table` for each lane, whose index is in bits 0 to 6 of the lane.
    #[inline(always)]
    unsafe fn entries<const N: usize>(table: &[[f64; N]; 128], bits: Zmm) -> [*const f64; 8] {
        unsafe {
            // The lowest byte of each lane
            let j = _mm512_cvtepi64_epi8(_mm512_castpd_si512(bits.0));
            let j = _mm_cvtsi128_si64(j) as u64;
            let entry = |lane: u32| table[(j >> (8 * lane)) as usize & 127].as_ptr();
            [
                entry(0),
                entry(1),
                entry(2),
                entry(3),
                entry(4),
                entry(5),
                entry(6),
                entry(7),
            ]
        }
    }

    /// The values `first` to `first + 3` of the entries, each in a vector of its own.
    ///
    /// # Safety
    /// The values are there, and the first one starts at a multiple of 32 bytes.
    #[inline(always)]
    unsafe fn four_columns(entries: &[*const f64; 8], first: usize) -> [Zmm; 4] {
        unsafe {
            let e04 = two_entries(entries[0].add(first), entries[4].add(first));
            let e15 = two_entries(entries[1].add(first), entries[5].add(first));
            let e26 = two_entries(entries[2].add(first), entries[6].add(first));
            let e37 = two_entries(entries[3].add(first), entries[7].add(first));
            // Value 0 of the entries 0 and 1, value 2 of them, the same of 4 and 5
            let even01 = _mm512_unpacklo_pd(e04, e15);
            let even23 = _mm512_unpacklo_pd(e26, e37);
            let odd01 = _mm512_unpackhi_pd(e04, e15);
            let odd23 = _mm512_unpackhi_pd(e26, e37);
            let front = _mm512_setr_epi64(0, 1, 8, 9, 4, 5, 12, 13);
            let back = _mm512_setr_epi64(2, 3, 10, 11, 6, 7, 14, 15);
            [
                Zmm(_mm512_permutex2var_pd(even01, front, even23)),
                Zmm(_mm512_permutex2var_pd(odd01, front, odd23)),
                Zmm(_mm512_permutex2var_pd(even01, back, even23)),
                Zmm(_mm512_permutex2var_pd(odd01, back, odd23)),
            ]
        }
    }

    /// Four numbers from each of the two places.
    #[inline(always)]
    unsafe fn two_entries(low: *const f64, high: *const f64) -> __m512d {
        unsafe {
            _mm512_insertf64x4::<1>(
                _mm512_castpd256_pd512(_mm256_load_pd(low)),
                _mm256_load_pd(high),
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
        fn larger(self, b: Self) -> Self {
            unsafe { Self(_mm256_max_pd(self.0, b.0)) }
        }
        #[inline(always)]
        fn smaller(self, b: Self) -> Self {
            unsafe { Self(_mm256_min_pd(self.0, b.0)) }
        }
        #[inline(always)]
        fn choose(self, limit: f64, inside: Self, outside: Self) -> Self {
            unsafe {
                let within = _mm256_cmp_pd::<_CMP_LE_OQ>(self.0, _mm256_set1_pd(limit));
                Self(_mm256_blendv_pd(outside.0, inside.0, within))
            }
        }
        #[inline(always)]
        fn same(self, b: Self) -> Self {
            unsafe { Self(_mm256_cmp_pd::<_CMP_EQ_OQ>(self.0, b.0)) }
        }
        #[inline(always)]
        fn with_sign_of(self, sign: Self) -> Self {
            unsafe {
                let mask = _mm256_set1_pd(-0.0);
                Self(_mm256_or_pd(
                    _mm256_andnot_pd(mask, self.0),
                    _mm256_and_pd(mask, sign.0),
                ))
            }
        }
        #[inline(always)]
        fn sub_bits(self, bits: u64) -> Self {
            self.sub_bits_lanes(Self::splat_bits(bits))
        }
        #[inline(always)]
        fn sub_bits_lanes(self, b: Self) -> Self {
            unsafe {
                let (a, b) = (_mm256_castpd_si256(self.0), _mm256_castpd_si256(b.0));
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
        fn lookup32(bits: Self, table: &'static Table32) -> (Self, Self) {
            unsafe {
                // Four loads of a pair take less time than two gathers.
                let j: [u64; 4] = core::mem::transmute(bits.0);
                let pair = |lane: usize| table.pairs[(j[lane] & 31) as usize].as_ptr();
                let ac = two_pairs(pair(0), pair(2));
                let bd = two_pairs(pair(1), pair(3));
                (
                    Self(_mm256_unpacklo_pd(ac, bd)),
                    Self(_mm256_unpackhi_pd(ac, bd)),
                )
            }
        }
        #[inline(always)]
        fn lookup128(bits: Self, table: &'static Table128) -> [Self; 4] {
            unsafe {
                let j: [u64; 4] = core::mem::transmute(bits.0);
                let entry = |lane: usize| table.0[(j[lane] & 127) as usize].as_ptr();
                four_values([entry(0), entry(1), entry(2), entry(3)], 0)
            }
        }
        #[inline(always)]
        fn lookup_row(bits: Self, table: &'static Rows) -> [Self; 13] {
            unsafe {
                let j: [u64; 4] = core::mem::transmute(bits.0);
                let row = |lane: usize| table.0[(j[lane] & 127) as usize].as_ptr();
                let rows = [row(0), row(1), row(2), row(3)];
                let [a, b, c, d] = four_values(rows, 0);
                let [e, f, g, h] = four_values(rows, 4);
                let [i, j, k, l] = four_values(rows, 8);
                let [m, ..] = four_values(rows, 12);
                [a, b, c, d, e, f, g, h, i, j, k, l, m]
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
    }

    /// The values `first` to `first + 3` of the entries, each in a vector of its own.
    ///
    /// # Safety
    /// The values are there.
    #[inline(always)]
    unsafe fn four_values(entries: [*const f64; 4], first: usize) -> [Ymm; 4] {
        unsafe {
            let [a, b, c, d] = entries;
            let (ac, bd) = (
                two_pairs(a.add(first), c.add(first)),
                two_pairs(b.add(first), d.add(first)),
            );
            let (ac_end, bd_end) = (
                two_pairs(a.add(first + 2), c.add(first + 2)),
                two_pairs(b.add(first + 2), d.add(first + 2)),
            );
            [
                Ymm(_mm256_unpacklo_pd(ac, bd)),
                Ymm(_mm256_unpackhi_pd(ac, bd)),
                Ymm(_mm256_unpacklo_pd(ac_end, bd_end)),
                Ymm(_mm256_unpackhi_pd(ac_end, bd_end)),
            ]
        }
    }

    /// The pairs of numbers at `p` and `q`.
    #[inline(always)]
    unsafe fn two_pairs(p: *const f64, q: *const f64) -> __m256d {
        unsafe { _mm256_set_m128d(_mm_loadu_pd(q), _mm_loadu_pd(p)) }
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
        #[inline(always)]
        fn positive(self) -> u32 {
            unsafe {
                let sign = _mm512_set1_epi64(i64::MIN);
                _mm512_testn_epi64_mask(_mm512_castpd_si512(self.0), sign).into()
            }
        }
        #[target_feature(enable = "avx512f")]
        #[inline(never)]
        unsafe fn finish<F: Kernel<OUT>, const OUT: usize>(open: &mut Open, outs: [*mut f64; OUT]) {
            unsafe { finish::<Pair<Self>, F, OUT>(open, outs) }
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
        #[inline(always)]
        fn positive(self) -> u32 {
            unsafe { _mm256_movemask_pd(self.0) as u32 ^ 0xf }
        }
        #[target_feature(enable = "avx2", enable = "fma")]
        #[inline(never)]
        unsafe fn finish<F: Kernel<OUT>, const OUT: usize>(open: &mut Open, outs: [*mut f64; OUT]) {
            unsafe { finish::<Pair<Self>, F, OUT>(open, outs) }
        }
    }

    #[inline(always)]
    unsafe fn first_lanes(n: usize) -> __m256i {
        unsafe { _mm256_cmpgt_epi64(_mm256_set1_epi64x(n as i64), _mm256_setr_epi64x(0, 1, 2, 3)) }
    }

    /// The fastest way of this CPU to evaluate the kernel `F` for `len` numbers. For less than
    /// four of them it is [`Kernel::scalar`], like without vectors.
    #[inline]
    pub(super) fn best<F: Kernel<OUT>, const OUT: usize>(len: usize) -> Option<Map<OUT>> {
        if len < 4 {
            return None;
        }
        if len >= 8 && std::is_x86_feature_detected!("avx512f") {
            return Some(map_avx512::<F, OUT>);
        }
        if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
            return Some(map_avx2::<F, OUT>);
        }
        None
    }

    /// # Safety
    /// As for [`Map`]. The CPU has AVX-512F.
    #[target_feature(enable = "avx512f")]
    pub(super) unsafe fn map_avx512<F: Kernel<OUT>, const OUT: usize>(
        xs: *const f64,
        outs: [*mut f64; OUT],
        len: usize,
    ) {
        unsafe { map_vectors::<Zmm, F, OUT>(xs, outs, len) }
    }

    /// # Safety
    /// As for [`Map`]. The CPU has AVX2 and FMA.
    #[target_feature(enable = "avx2", enable = "fma")]
    pub(super) unsafe fn map_avx2<F: Kernel<OUT>, const OUT: usize>(
        xs: *const f64,
        outs: [*mut f64; OUT],
        len: usize,
    ) {
        unsafe { map_vectors::<Ymm, F, OUT>(xs, outs, len) }
    }
}
