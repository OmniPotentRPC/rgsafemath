// MIT License
// Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>

//! Zero-dependency `no_std` IEEE 754 `binary16` (`f16`) and `bfloat16` (`bf16`)
//! exact conversion, compensated (`Sum2`), and bit-exact rank-invariant (`ReproAcc`)
//! reductions and mixed-precision GEMM kernels.
//!
//! Standard FP16 accumulation overflows at \(65504\) and suffers severe swamping
//! in long reductions (e.g., neural-network potential forces, attention/kernel
//! inner products, and mixed-precision molecular dynamics). Every kernel in this
//! module widens `f16` / `bf16` bit patterns losslessly into IEEE 754 `binary64`
//! and accumulates in 106-bit `Sum2` or exact `ReproAcc` without intermediate
//! overflow or precision loss.

use crate::eft::{Sum2, running_nan};
use crate::environment::in_default;
use crate::repro::ReproAcc;

/// Losslessly convert IEEE 754 `binary16` (`u16` bits) to `binary64` (`f64`).
///
/// Exact for every finite normal, subnormal, signed zero, infinity, and NaN.
#[inline]
pub fn f16_to_f64(bits: u16) -> f64 {
    let sign = ((bits & 0x8000) as u64) << 48;
    let exp = ((bits >> 10) & 0x1f) as u32;
    let frac = (bits & 0x03ff) as u32;

    if exp == 0 {
        if frac == 0 {
            return f64::from_bits(sign);
        }
        // Subnormal binary16: (-1)^s * frac * 2^{-24}
        let lz = frac.leading_zeros() - 22; // shift so implicit bit lands at bit 10
        let norm_frac = ((frac << (lz + 1)) & 0x03ff) as u64;
        let f64_exp = (1023 - 15 - lz) as u64;
        return f64::from_bits(sign | (f64_exp << 52) | (norm_frac << 42));
    }
    if exp == 0x1f {
        if frac == 0 {
            return f64::from_bits(sign | (0x7ffu64 << 52));
        }
        // Quiet NaN preserving payload
        return f64::from_bits(sign | (0x7ffu64 << 52) | (1u64 << 51) | ((frac as u64) << 42));
    }
    let f64_exp = (exp as u64) + (1023 - 15);
    f64::from_bits(sign | (f64_exp << 52) | ((frac as u64) << 42))
}

/// Round `binary64` (`f64`) to IEEE 754 `binary16` (`u16` bits) using
/// exact round-to-nearest-even without double-rounding.
#[inline]
pub fn f64_to_f16(x: f64) -> u16 {
    let bits = x.to_bits();
    let sign = ((bits >> 48) & 0x8000) as u16;
    let exp = ((bits >> 52) & 0x7ff) as i32;
    let frac = bits & ((1u64 << 52) - 1);

    if exp == 0x7ff {
        if frac == 0 {
            return sign | 0x7c00;
        }
        return sign | 0x7e00 | ((frac >> 42) as u16 & 0x01ff);
    }

    let unbiased = exp - 1023;
    if unbiased > 15 {
        return sign | 0x7c00; // overflow to Inf
    }
    if unbiased < -25 {
        return sign; // underflow to signed zero
    }

    if unbiased < -14 {
        // Subnormal binary16: full 53-bit significand shifted right by (-14 - unbiased) + 42
        let sig = (1u64 << 52) | frac;
        let shift = (-14 - unbiased + 42) as u32; // in [43, 53]
        let mant = sig >> shift;
        let rem = sig & ((1u64 << shift) - 1);
        let half = 1u64 << (shift - 1);
        let rounded = if rem > half || (rem == half && (mant & 1) == 1) {
            mant + 1
        } else {
            mant
        };
        return sign | (rounded as u16);
    }

    // Normal binary16: shift 52-bit frac right by 42
    let mant = frac >> 42;
    let rem = frac & ((1u64 << 42) - 1);
    let half = 1u64 << 41;
    let mut rounded = if rem > half || (rem == half && (mant & 1) == 1) {
        mant + 1
    } else {
        mant
    };
    let mut f16_exp = (unbiased + 15) as u16;
    if rounded == 0x0400 {
        rounded = 0;
        f16_exp += 1;
        if f16_exp >= 0x1f {
            return sign | 0x7c00;
        }
    }
    sign | (f16_exp << 10) | (rounded as u16)
}

/// Losslessly convert `bfloat16` (`u16` bits) to `binary64` (`f64`).
///
/// Exact for every finite normal, subnormal, signed zero, infinity, and NaN.
#[inline]
pub fn bf16_to_f64(bits: u16) -> f64 {
    let magnitude = bits & 0x7fff;
    if magnitude < 1 << 7 {
        // Zero or a subnormal number, so a multiple of 2^-133. A conversion from binary32 can take
        // it for zero.
        let unit = f64::from_bits((1023 - 133) << 52);
        let x = f64::from(magnitude) * unit;
        return if bits == magnitude { x } else { -x };
    }
    // The number has the upper 16 bits of a binary32 number.
    f64::from(f32::from_bits(u32::from(bits) << 16))
}

/// Round `binary64` (`f64`) to `bfloat16` (`u16` bits) using exact
/// round-to-nearest-even without double-rounding.
#[inline]
pub fn f64_to_bf16(x: f64) -> u16 {
    let bits = x.to_bits();
    let sign = ((bits >> 48) & 0x8000) as u16;
    let exp = ((bits >> 52) & 0x7ff) as i32;
    let frac = bits & ((1u64 << 52) - 1);

    if exp == 0x7ff {
        if frac == 0 {
            return sign | 0x7f80;
        }
        return sign | 0x7fc0 | ((frac >> 45) as u16 & 0x003f);
    }

    let unbiased = exp - 1023;
    if unbiased > 127 {
        return sign | 0x7f80;
    }
    if unbiased < -134 {
        return sign;
    }

    if unbiased < -126 {
        // Subnormal bfloat16
        let sig = (1u64 << 52) | frac;
        let shift = (-126 - unbiased + 45) as u32; // in [46, 53]
        let mant = sig >> shift;
        let rem = sig & ((1u64 << shift) - 1);
        let half = 1u64 << (shift - 1);
        let rounded = if rem > half || (rem == half && (mant & 1) == 1) {
            mant + 1
        } else {
            mant
        };
        return sign | (rounded as u16);
    }

    let mant = frac >> 45;
    let rem = frac & ((1u64 << 45) - 1);
    let half = 1u64 << 44;
    let mut rounded = if rem > half || (rem == half && (mant & 1) == 1) {
        mant + 1
    } else {
        mant
    };
    let mut bf_exp = (unbiased + 127) as u16;
    if rounded == 0x0080 {
        rounded = 0;
        bf_exp += 1;
        if bf_exp >= 0xff {
            return sign | 0x7f80;
        }
    }
    sign | (bf_exp << 7) | (rounded as u16)
}

/// One of the two 16-bit formats.
pub(crate) trait Half {
    /// Bits of the fraction.
    #[cfg(any(test, all(feature = "std", target_arch = "x86_64")))]
    const FRACTION: u32;
    /// The exponent field in `binary64` of the values whose own field is zero.
    #[cfg(any(test, all(feature = "std", target_arch = "x86_64")))]
    const FIELD: u64;

    /// The value of `bits`.
    fn widen(bits: u16) -> f64;

    /// [`Self::widen`] of every entry, in vectors.
    #[cfg(any(test, all(feature = "std", target_arch = "x86_64")))]
    #[inline(always)]
    fn widen_all(bits: &[u16], out: &mut [f64]) {
        widen_integers::<Self>(bits, out);
    }
}

/// [`Half::widen`] of every entry from its fields.
#[cfg(any(test, all(feature = "std", target_arch = "x86_64")))]
#[inline(always)]
fn widen_integers<H: Half + ?Sized>(bits: &[u16], out: &mut [f64]) {
    let shift = 52 - H::FRACTION;
    let least_normal = f64::from_bits((H::FIELD + 1) << 52);
    let infinity = 0x7fff >> H::FRACTION << H::FRACTION;
    for (&x, out) in bits.iter().zip(out) {
        let (sign, x) = (u64::from(x & 0x8000) << 48, u64::from(x & 0x7fff));
        let normal = (x << shift) + (H::FIELD << 52);
        // The exponent field of a subnormal stands for the least normal, one bit too many.
        let small = (f64::from_bits(normal + (1 << 52)) - least_normal).abs();
        let special = (x << shift) | (0x7ff << 52) | (u64::from(x > infinity) << 51);
        let value = if x < 1 << H::FRACTION {
            small.to_bits()
        } else {
            normal
        };
        let value = if x >= infinity { special } else { value };
        *out = f64::from_bits(sign | value);
    }
}

struct F16;

impl Half for F16 {
    #[cfg(any(test, all(feature = "std", target_arch = "x86_64")))]
    const FRACTION: u32 = 10;
    #[cfg(any(test, all(feature = "std", target_arch = "x86_64")))]
    const FIELD: u64 = 1023 - 15;

    #[inline(always)]
    fn widen(bits: u16) -> f64 {
        f16_to_f64(bits)
    }
}

struct Bf16;

impl Half for Bf16 {
    #[cfg(any(test, all(feature = "std", target_arch = "x86_64")))]
    const FRACTION: u32 = 7;
    #[cfg(any(test, all(feature = "std", target_arch = "x86_64")))]
    const FIELD: u64 = 1023 - 127;

    #[inline(always)]
    fn widen(bits: u16) -> f64 {
        bf16_to_f64(bits)
    }

    /// The upper half of a `binary32` widens in one instruction. A subnormal takes the integers,
    /// because a caller can have the CPU read one as zero.
    #[cfg(any(test, all(feature = "std", target_arch = "x86_64")))]
    #[inline(always)]
    fn widen_all(bits: &[u16], out: &mut [f64]) {
        let small = |x: u16| (x & 0x7fff).wrapping_sub(1) < 0x7f;
        if bits.iter().fold(false, |any, &x| any | small(x)) {
            return widen_integers::<Self>(bits, out);
        }
        for (&x, out) in bits.iter().zip(out) {
            *out = f64::from(f32::from_bits(u32::from(x) << 16));
        }
    }
}

/// Values from which a sum runs in vectors.
#[cfg(all(feature = "std", target_arch = "x86_64"))]
const LONG_SUM: usize = 512;

/// Values that a sum adds before it looks for a NaN. A sum of so few stays in the caller.
const SUM_PART: usize = 64;

/// Products from which a dot runs in vectors, as [`LONG_SUM`].
#[cfg(all(feature = "std", target_arch = "x86_64"))]
const LONG_DOT: usize = 64;

/// The [`Sum2`] chain of `bits`.
///
/// A sum of halves cannot overflow, so a NaN is the first one of the running sum.
#[inline(always)]
fn sum_half<H: Half>(bits: &[u16]) -> f64 {
    // Setting up the chain takes longer than the rest of an empty sum.
    if bits.is_empty() {
        return 0.0;
    }
    if bits.len() > SUM_PART {
        #[cfg(all(feature = "std", target_arch = "x86_64"))]
        if bits.len() >= LONG_SUM {
            return long_sum::<H>(bits);
        }
        return sum_parts::<H>(bits);
    }
    let mut acc = Sum2::new();
    for &b in bits {
        acc.step(H::widen(b));
    }
    acc.value()
}

/// The chain of [`sum_half`], which ends after the part with the first NaN.
#[inline(never)]
fn sum_parts<H: Half>(bits: &[u16]) -> f64 {
    let mut acc = Sum2::new();
    for part in bits.chunks(SUM_PART) {
        for &b in part {
            acc.step(H::widen(b));
        }
        if acc.raw_sum().is_nan() {
            break;
        }
    }
    acc.value()
}

/// The value of the chain of `terms`. A sum that is not finite is their plain sum, up to the first
/// NaN, and its loop stays out of the frame of a short call.
#[inline(always)]
fn settle(acc: Sum2, terms: impl Iterator<Item = f64>) -> f64 {
    #[cold]
    #[inline(never)]
    fn plain(terms: impl Iterator<Item = f64>) -> f64 {
        running_nan(terms)
    }
    if acc.raw_sum().is_finite() {
        acc.value()
    } else {
        plain(terms)
    }
}

/// [`sum_half`] with the vectors of the CPU.
#[cfg(all(feature = "std", target_arch = "x86_64"))]
#[inline(never)]
fn long_sum<H: Half>(bits: &[u16]) -> f64 {
    crate::half_gemm::isa()
        .and_then(|isa| crate::half_gemm::dot::<H>(isa, bits, None))
        .unwrap_or_else(|| sum_parts::<H>(bits))
}

/// As [`sum_half`], for the products of two slices.
#[inline(always)]
fn dot_half<H: Half>(a: &[u16], b: &[u16]) -> f64 {
    #[cfg(all(feature = "std", target_arch = "x86_64"))]
    if a.len().min(b.len()) >= LONG_DOT {
        return long_dot::<H>(a, b);
    }
    dot_chain::<H>(a.iter().zip(b))
}

/// The product of two halves is exact in `binary64`, so the chain adds it as one value.
#[inline(always)]
fn dot_chain<'a, H: Half>(pairs: impl Iterator<Item = (&'a u16, &'a u16)> + Clone) -> f64 {
    let mut acc = Sum2::new();
    for (&a, &b) in pairs.clone() {
        acc.step(H::widen(a) * H::widen(b));
    }
    settle(acc, pairs.map(|(&a, &b)| product(H::widen(a), H::widen(b))))
}

/// `a * b` with the payload of `a` if both are NaN, however a compiler orders the two.
#[inline(always)]
pub(crate) fn product(a: f64, b: f64) -> f64 {
    if a.is_nan() { a } else { a * b }
}

/// As [`long_sum`], for a dot.
#[cfg(all(feature = "std", target_arch = "x86_64"))]
#[inline(never)]
fn long_dot<H: Half>(a: &[u16], b: &[u16]) -> f64 {
    let n = a.len().min(b.len());
    crate::half_gemm::isa()
        .and_then(|isa| crate::half_gemm::dot::<H>(isa, &a[..n], Some(&b[..n])))
        .unwrap_or_else(|| dot_chain::<H>(a.iter().zip(b)))
}

/// `C = A B` with one [`Sum2`] chain for each output.
#[inline(always)]
fn gemm_half<H: Half>(a: &[u16], b: &[u16], m: usize, k: usize, n: usize, out: &mut [f64]) {
    if m * n * k == 0 {
        out.fill(0.0);
    } else {
        gemm_chains::<H>(a, b, m, k, n, out);
    }
}

/// [`gemm_half`] with at least one product. An empty one stays out of its frame.
#[inline(never)]
fn gemm_chains<H: Half>(a: &[u16], b: &[u16], m: usize, k: usize, n: usize, out: &mut [f64]) {
    debug_assert_eq!(a.len(), m * k);
    debug_assert_eq!(b.len(), k * n);
    debug_assert_eq!(out.len(), m * n);
    // Fewer outputs or products do not repay the widened copies.
    #[cfg(all(feature = "std", target_arch = "x86_64"))]
    if n > 1
        && m * n >= 8
        && m * n * k >= 256
        && let Some(isa) = crate::half_gemm::isa()
    {
        return crate::half_gemm::gemm::<H>(isa, a, b, m, k, n, out);
    }
    for i in 0..m {
        let row = &a[i * k..][..k];
        if n == 1 {
            out[i] = dot_half::<H>(row, b);
            continue;
        }
        for j in 0..n {
            out[i * n + j] = dot_chain::<H>((0..k).map(|t| (&row[t], &b[t * n + j])));
        }
    }
}

/// 106-bit compensated sum of IEEE 754 `binary16` values (overflow-free).
#[inline]
pub fn sum_f16_certified(bits: &[u16]) -> f64 {
    sum_half::<F16>(bits)
}

/// 106-bit compensated sum of `bfloat16` values (overflow-free).
#[inline]
pub fn sum_bf16_certified(bits: &[u16]) -> f64 {
    sum_half::<Bf16>(bits)
}

/// Bit-exact, rank-invariant sum of IEEE 754 `binary16` values.
#[inline]
pub fn repro_sum_f16(bits: &[u16]) -> f64 {
    let mut acc = ReproAcc::new();
    for &b in bits {
        acc.add(f16_to_f64(b));
    }
    acc.finalize()
}

/// Bit-exact, rank-invariant sum of `bfloat16` values.
#[inline]
pub fn repro_sum_bf16(bits: &[u16]) -> f64 {
    // The conversion of a NaN can raise an exception.
    in_default(|| {
        let mut acc = ReproAcc::new();
        for &b in bits {
            acc.add(bf16_to_f64(b));
        }
        acc.finalize()
    })
}

/// 106-bit compensated dot product of two IEEE 754 `binary16` slices.
#[inline]
pub fn dot_f16_certified(a: &[u16], b: &[u16]) -> f64 {
    dot_half::<F16>(a, b)
}

/// 106-bit compensated dot product of two `bfloat16` slices.
#[inline]
pub fn dot_bf16_certified(a: &[u16], b: &[u16]) -> f64 {
    dot_half::<Bf16>(a, b)
}

/// Mixed-precision compensated GEMM `C(f64) = A(f16) * B(f16)` (row-major).
///
/// Each output is one [`Sum2`] chain over `k`. AVX-512F and AVX2 run several chains side by side
/// with the same bits, and a large product runs on the pool.
pub fn gemm_f16_certified(a: &[u16], b: &[u16], m: usize, k: usize, n: usize, out: &mut [f64]) {
    gemm_half::<F16>(a, b, m, k, n, out);
}

/// Mixed-precision compensated GEMM `C(f64) = A(bf16) * B(bf16)` (row-major).
///
/// Each output is one [`Sum2`] chain over `k`. AVX-512F and AVX2 run several chains side by side
/// with the same bits, and a large product runs on the pool.
pub fn gemm_bf16_certified(a: &[u16], b: &[u16], m: usize, k: usize, n: usize, out: &mut [f64]) {
    gemm_half::<Bf16>(a, b, m, k, n, out);
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::{vec, vec::Vec};

    #[test]
    fn f16_roundtrip_exhaustive_all_65536_bit_patterns() {
        for bits in 0u16..=u16::MAX {
            let f = f16_to_f64(bits);
            let back = f64_to_f16(f);
            if f.is_nan() {
                assert_eq!((back & 0x7c00), 0x7c00);
                assert_ne!((back & 0x03ff), 0);
            } else {
                assert_eq!(back, bits, "f16 roundtrip failed at 0x{bits:04x} -> {f}");
            }
        }
    }

    #[test]
    fn bf16_roundtrip_exhaustive_all_65536_bit_patterns() {
        for bits in 0u16..=u16::MAX {
            let f = bf16_to_f64(bits);
            let back = f64_to_bf16(f);
            if f.is_nan() {
                assert_eq!((back & 0x7f80), 0x7f80);
                assert_ne!((back & 0x007f), 0);
            } else {
                assert_eq!(back, bits, "bf16 roundtrip failed at 0x{bits:04x} -> {f}");
            }
        }
    }

    #[test]
    fn f16_and_bf16_sum_no_overflow() {
        // 100 copies of f16::MAX (65504.0) overflows fp16 immediately,
        // but sum_f16_certified & repro_sum_f16 compute 6,550,400.0 exactly.
        let max_f16 = f64_to_f16(65504.0);
        let xs = [max_f16; 100];
        assert_eq!(sum_f16_certified(&xs), 6_550_400.0);
        assert_eq!(repro_sum_f16(&xs), 6_550_400.0);

        let one_bf = f64_to_bf16(1.0);
        let tiny_bf = f64_to_bf16(1e-3);
        let mut arr = alloc::vec![one_bf];
        arr.extend(core::iter::repeat_n(tiny_bf, 1000));
        arr.push(f64_to_bf16(-1.0));
        // Exact sum is 1000 * bf16_to_f64(tiny_bf) with zero swamping!
        let expected = 1000.0 * bf16_to_f64(tiny_bf);
        assert_eq!(repro_sum_bf16(&arr), expected);
    }

    type Gemm = fn(&[u16], &[u16], usize, usize, usize, &mut [f64]);

    /// The chain, with the first NaN of the running sum.
    fn spec(a: &[f64], b: &[f64]) -> f64 {
        let mut chain = Sum2::new();
        for (&a, &b) in a.iter().zip(b) {
            chain.add_prod(a, b);
        }
        if chain.value().is_nan() {
            return running_nan(a.iter().zip(b).map(|(&a, &b)| product(a, b)));
        }
        chain.value()
    }

    fn scalar_gemm(
        widen: fn(u16) -> f64,
        a: &[u16],
        b: &[u16],
        m: usize,
        k: usize,
        n: usize,
    ) -> Vec<f64> {
        let mut out = vec![0.0; m * n];
        for i in 0..m {
            let row: Vec<f64> = a[i * k..][..k].iter().map(|&x| widen(x)).collect();
            for j in 0..n {
                let column: Vec<f64> = (0..k).map(|p| widen(b[p * n + j])).collect();
                out[i * n + j] = spec(&row, &column);
            }
        }
        out
    }

    #[derive(Clone, Copy, Debug)]
    enum Kind {
        /// Both signs, exponents near one in both formats.
        Near,
        /// Any finite value of `binary16`, and most of `bfloat16`.
        Any,
        /// The first kind up to the last entry, which is the least subnormal.
        Late,
        /// A zero, a subnormal, an infinity or a NaN among the first kind.
        Odd,
    }

    fn entries() -> impl FnMut(usize, Kind) -> Vec<u16> {
        let odd = [0, 1, 0x7c00, 0xfc00, 0x7e00, 0x7f80, 0xff81, 0x8000];
        let mut state = 0x9e37_79b9_7f4a_7c15_u64;
        move |len, kind| {
            let mut next = || {
                state = state
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1);
                let bits = (state >> 48) as u16;
                match (kind, odd.get((state >> 40) as usize % 40)) {
                    (Kind::Any, _) => {
                        bits & if bits & 0x7c00 == 0x7c00 {
                            0xbfff
                        } else {
                            0xffff
                        }
                    }
                    (Kind::Odd, Some(&bits)) => bits,
                    _ => bits & 0x83ff | 0x3c00,
                }
            };
            let mut all: Vec<u16> = (0..len).map(|_| next()).collect();
            if let (Kind::Late, Some(last)) = (kind, all.last_mut()) {
                *last = 1;
            }
            all
        }
    }

    #[test]
    fn every_half_widens_in_vectors() {
        let bits: Vec<u16> = (0..=u16::MAX).collect();
        let mut out = vec![0.0; bits.len()];
        F16::widen_all(&bits, &mut out);
        for (&bits, out) in bits.iter().zip(&out) {
            assert_eq!(out.to_bits(), f16_to_f64(bits).to_bits(), "f16 {bits:#x}");
        }
        // Every exponent on its own, since a subnormal decides for its whole slice.
        for (bits, out) in bits.chunks(128).zip(out.chunks_mut(128)) {
            Bf16::widen_all(bits, out);
        }
        for (&bits, out) in bits.iter().zip(&out) {
            assert_eq!(out.to_bits(), bf16_to_f64(bits).to_bits(), "bf16 {bits:#x}");
        }
    }

    /// The exact parts of a sum and of a dot end in the bits of the chain.
    #[test]
    fn half_sums_and_dots_match_the_sum2_chain() {
        fn check<H: Half>(a: &[u16], b: &[u16], what: &str) {
            let (x, y) = (
                a.iter().map(|&a| H::widen(a)),
                b.iter().map(|&b| H::widen(b)),
            );
            let (x, y): (Vec<f64>, Vec<f64>) = (x.collect(), y.collect());
            for (got, want) in [
                (sum_half::<H>(a), spec(&x, &vec![1.0; x.len()])),
                (dot_half::<H>(a, b), spec(&x, &y)),
            ] {
                assert_eq!(got.to_bits(), want.to_bits(), "{what}: {got:e} {want:e}");
            }
        }
        let mut entries = entries();
        for len in [
            0, 1, 2, 3, 9, 33, 63, 64, 65, 127, 128, 129, 511, 512, 513, 640, 1000, 9000, 40_000,
        ] {
            for kind in [Kind::Near, Kind::Any, Kind::Late, Kind::Odd] {
                let (a, b) = (entries(len, kind), entries(len, kind));
                let all = |set: &str| {
                    let what = alloc::format!("{len} {kind:?} {set}");
                    check::<F16>(&a, &b, &what);
                    check::<Bf16>(&a, &b, &what);
                    // The exact sum is zero.
                    let twice: Vec<u16> = a.iter().chain(&a).copied().collect();
                    let signed = b.iter().copied().chain(b.iter().map(|b| b ^ 0x8000));
                    let signed: Vec<u16> = signed.collect();
                    check::<F16>(&twice, &signed, &what);
                    check::<Bf16>(&signed, &twice, &what);
                };
                #[cfg(all(feature = "std", target_arch = "x86_64"))]
                crate::half_gemm::tests::with_isa(|isa| all(&alloc::format!("{isa:?}")));
                #[cfg(not(all(feature = "std", target_arch = "x86_64")))]
                all("portable");
            }
        }
    }

    /// Every instruction set gives the bits of one chain per output, NaN signs included.
    #[test]
    fn half_gemm_matches_one_sum2_chain_per_output() {
        let shapes = [
            (0, 4, 3),
            (3, 0, 4),
            (2, 5, 0),
            (1, 1, 1),
            (3, 7, 1),
            (2, 16, 2),
            (2, 31, 4),
            (2, 32, 4),
            (3, 200, 1),
            (4, 9, 8),
            (5, 6, 15),
            (6, 17, 16),
            (7, 11, 35),
            (13, 40, 9),
            (64, 65, 66),
            (5, 700, 18),
        ];
        let mut entries = entries();
        for (m, k, n) in shapes {
            for kind in [Kind::Near, Kind::Any, Kind::Late, Kind::Odd] {
                let (a, b) = (entries(m * k, kind), entries(k * n, kind));
                for (name, widen, gemm) in [
                    (
                        "f16",
                        f16_to_f64 as fn(u16) -> f64,
                        gemm_f16_certified as Gemm,
                    ),
                    ("bf16", bf16_to_f64, gemm_bf16_certified),
                ] {
                    let want = scalar_gemm(widen, &a, &b, m, k, n);
                    let check = |set: &str| {
                        let mut got = vec![1.0; m * n];
                        gemm(&a, &b, m, k, n, &mut got);
                        for (at, (got, want)) in got.iter().zip(&want).enumerate() {
                            let what = (m, k, n, at, kind);
                            assert_eq!(got.to_bits(), want.to_bits(), "{name} {what:?} {set}");
                        }
                    };
                    #[cfg(all(feature = "std", target_arch = "x86_64"))]
                    crate::half_gemm::tests::with_isa(|isa| check(&alloc::format!("{isa:?}")));
                    #[cfg(not(all(feature = "std", target_arch = "x86_64")))]
                    check("portable");
                }
            }
        }
    }
}
