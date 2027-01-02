// MIT License
// Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>

//! Error-free transformations (EFTs) and SOTA SIMD-accelerated compensated
//! reductions for IEEE-754 binary64.
//!
//! Implements:
//! - Knuth's [`two_sum`] and Dekker's [`fast_two_sum`]
//! - Dekker's [`two_prod`] and hardware/FMA [`two_prod_fma`]
//! - Boldo--Melquiond (IEEE TC 2008) round-to-odd exact software FMA [`exact_fma_ro`]
//! - Ogita--Rump--Oishi (SIAM J. Sci. Comput. 2005) [`Sum2`], [`sum2`], [`dot2`],
//!   [`sum_k`], and [`dot_k`] with runtime-dispatched AVX-512F / AVX2+FMA /
//!   AArch64 NEON / 4-way ILP unrolled scalar kernels
//! - Neumaier's [`Neumaier`] compensated accumulator
//! - Compensated dense GEMV/GEMM ([`gemv_dot2`], [`gemm_dot2`]) and sparse CSR
//!   residual kernel ([`csr_dot2_residual`]) for iterative refinement and
//!   backward-error certificates.

use crate::environment::in_default;
use crate::exact::product_like;
use crate::repro::{repro_dot, repro_sum};
use crate::shared::{for_parts, for_rows};
use crate::wide_sum::exact_sum_of;
#[cfg(not(feature = "std"))]
use alloc::{vec, vec::Vec};

/// IEEE-754 binary64 unit roundoff, \(u = 2^{-53}\).
#[inline]
pub const fn unit_roundoff() -> f64 {
    f64::EPSILON * 0.5
}

/// Knuth's error-free two-sum (Algorithm 3.1 of Ogita, Rump & Oishi 2005).
///
/// Returns `(s, e)` with `s = fl(a + b)` and `a + b == s + e` exactly in
/// real arithmetic whenever `s` does not overflow. The one exception is
/// `b = ±f64::MAX`, for which `s - a` can overflow and then makes `e` NaN.
#[inline(always)]
pub fn two_sum(a: f64, b: f64) -> (f64, f64) {
    let s = a + b;
    let z = s - a;
    let e = (a - (s - z)) + (b - z);
    (s, e)
}

/// [`two_sum`] without that exception: `s - a` cannot overflow once the operands are swapped.
#[inline(always)]
fn two_sum_wide(a: f64, b: f64) -> (f64, f64) {
    if b.abs() == f64::MAX {
        return two_sum(b, a);
    }
    two_sum(a, b)
}

/// Dekker's fast two-sum assuming `|a| >= |b|`.
///
/// Returns `(s, e)` with `s = fl(a + b)` and `a + b == s + e` exactly when
/// `|a| >= |b|` and `s` does not overflow.
#[inline(always)]
pub fn fast_two_sum(a: f64, b: f64) -> (f64, f64) {
    let s = a + b;
    let e = b - (s - a);
    (s, e)
}

/// Veltkamp split of a finite binary64 into 26-bit high and low halves.
#[inline(always)]
fn veltkamp_split(a: f64) -> (f64, f64) {
    // 2^27 + 1 = 134_217_729.0
    const SPLITTER: f64 = 134_217_729.0;
    let c = SPLITTER * a;
    let hi = c - (c - a);
    (hi, a - hi)
}

/// Dekker product error. Equal to `fma(a, b, -p)` when `p == a * b` and both
/// factors are finite, nonzero, and have unbiased exponents in `[-400, 400]`.
/// The simd128 lane split inlines the same arithmetic. This function is the
/// scalar oracle for that split.
#[cfg_attr(not(test), allow(dead_code))]
#[inline(always)]
pub(crate) fn dekker_product_error(a: f64, b: f64, p: f64) -> f64 {
    let (ah, al) = veltkamp_split(a);
    let (bh, bl) = veltkamp_split(b);
    ((ah * bh - p) + ah * bl + al * bh) + al * bl
}

/// Whether [`dekker_product_error`] equals `fma(a, b, -(a * b))`.
///
/// The simd128 product split tests the same exponent field in the lanes.
/// This function remains the scalar statement of that predicate.
#[cfg_attr(not(test), allow(dead_code))]
#[inline(always)]
pub(crate) fn dekker_product_exact(a: f64, b: f64) -> bool {
    if !a.is_finite() || !b.is_finite() || a == 0.0 || b == 0.0 {
        return false;
    }
    let p = a * b;
    if !p.is_finite() || p == 0.0 {
        return false;
    }
    let in_band = |x: f64| {
        let exp = ((x.to_bits() >> 52) & 0x7ff) as u32;
        exp.wrapping_sub(623) <= 800
    };
    in_band(a) && in_band(b)
}

/// Product split `(p, e)` with `p = fl(a * b)` and `e = RN(a * b - p)`.
///
/// `e` matches `fma(a, b, -p)`. It is the exact error whenever that error is a
/// binary64. A zero factor returns a zero residual. Magnitudes whose Veltkamp
/// split would overflow use the integer residual below instead of the split.
#[inline(always)]
pub fn two_prod(a: f64, b: f64) -> (f64, f64) {
    let p = a * b;
    if !a.is_finite() || !b.is_finite() {
        return (p, f64::NAN);
    }
    if !p.is_finite() {
        // Finite factors. fma(a, b, -p) is the opposite infinity.
        return (p, -p);
    }
    if a == 0.0 || b == 0.0 {
        return (p, 0.0);
    }
    // Unbiased exponents [-400, 400]: the 2^27+1 split cannot overflow, and
    // the product of two such normals cannot underflow to zero.
    let in_band = |x: f64| {
        let exp = ((x.to_bits() >> 52) & 0x7ff) as u32;
        exp.wrapping_sub(623) <= 800
    };
    if in_band(a) && in_band(b) && p != 0.0 {
        let (ah, al) = veltkamp_split(a);
        let (bh, bl) = veltkamp_split(b);
        let e = ((ah * bh - p) + ah * bl + al * bh) + al * bl;
        return (p, e);
    }
    (p, software_fma(a, b, -p))
}

fn dec(x: f64) -> (u64, u64, i32) {
    let bits = x.to_bits();
    let sign = bits >> 63;
    let exp = ((bits >> 52) & 0x7ff) as i32;
    let frac = bits & ((1u64 << 52) - 1);
    if exp == 0 {
        (sign, frac, -1074)
    } else {
        (sign, (1u64 << 52) | frac, exp - 1023 - 52)
    }
}

fn trim(v: &mut Vec<u64>) {
    while v.last() == Some(&0) {
        v.pop();
    }
}

fn shl_bits(v: &[u64], bits: usize) -> Vec<u64> {
    if v.is_empty() || bits == 0 {
        return v.to_vec();
    }
    let words = bits / 64;
    let b = bits % 64;
    let mut out = vec![0u64; words + v.len() + 1];
    if b == 0 {
        out[words..words + v.len()].copy_from_slice(v);
    } else {
        let mut carry = 0u64;
        for (i, &w) in v.iter().enumerate() {
            out[words + i] = (w << b) | carry;
            carry = w >> (64 - b);
        }
        out[words + v.len()] = carry;
    }
    trim(&mut out);
    out
}

fn from_u128(v: u128) -> Vec<u64> {
    if v == 0 {
        Vec::new()
    } else if (v >> 64) == 0 {
        vec![v as u64]
    } else {
        vec![v as u64, (v >> 64) as u64]
    }
}

fn cmp_mag(a: &[u64], b: &[u64]) -> core::cmp::Ordering {
    if a.len() != b.len() {
        return a.len().cmp(&b.len());
    }
    for (&x, &y) in a.iter().rev().zip(b.iter().rev()) {
        if x != y {
            return x.cmp(&y);
        }
    }
    core::cmp::Ordering::Equal
}

fn add_mag(a: &[u64], b: &[u64]) -> Vec<u64> {
    let n = a.len().max(b.len());
    let mut out = Vec::with_capacity(n + 1);
    let mut carry = 0u128;
    for i in 0..n {
        let av = *a.get(i).unwrap_or(&0) as u128;
        let bv = *b.get(i).unwrap_or(&0) as u128;
        let s = av + bv + carry;
        out.push(s as u64);
        carry = s >> 64;
    }
    if carry != 0 {
        out.push(carry as u64);
    }
    trim(&mut out);
    out
}

fn sub_mag(a: &[u64], b: &[u64]) -> Vec<u64> {
    let mut out = Vec::with_capacity(a.len());
    let mut borrow = 0i128;
    for (i, &av_u64) in a.iter().enumerate() {
        let av = av_u64 as i128;
        let bv = *b.get(i).unwrap_or(&0) as i128;
        let d = av - bv - borrow;
        if d < 0 {
            out.push((d + (1i128 << 64)) as u64);
            borrow = 1;
        } else {
            out.push(d as u64);
            borrow = 0;
        }
    }
    trim(&mut out);
    out
}

fn bit_len(mag: &[u64]) -> usize {
    match mag.last() {
        None => 0,
        Some(&hi) => (mag.len() - 1) * 64 + (64 - hi.leading_zeros() as usize),
    }
}

fn bit_at(mag: &[u64], idx: usize) -> bool {
    let w = idx / 64;
    if w >= mag.len() {
        return false;
    }
    ((mag[w] >> (idx % 64)) & 1) != 0
}

fn any_below(mag: &[u64], idx: usize) -> bool {
    let w = idx / 64;
    let r = idx % 64;
    if w >= mag.len() {
        return false;
    }
    if mag[w] & ((1u64 << r) - 1) != 0 {
        return true;
    }
    mag[..w].iter().any(|&x| x != 0)
}

fn extract_top(mag: &[u64], bitlen: usize, keep: usize) -> (u64, bool, bool) {
    if bitlen <= keep {
        let mut acc = 0u128;
        for (i, &w) in mag.iter().enumerate() {
            acc |= (w as u128) << (64 * i);
        }
        return ((acc << (keep - bitlen)) as u64, false, false);
    }
    let drop = bitlen - keep;
    let mut sig = 0u64;
    for i in 0..keep {
        if bit_at(mag, drop + i) {
            sig |= 1u64 << i;
        }
    }
    let round = drop > 0 && bit_at(mag, drop - 1);
    let sticky = drop > 1 && any_below(mag, drop - 1);
    (sig, round, sticky)
}

#[allow(clippy::cognitive_complexity, clippy::too_many_lines)]
fn round_dyadic(neg: bool, mag: &[u64], base: i32) -> f64 {
    let bitlen = bit_len(mag);
    if bitlen == 0 {
        return if neg { -0.0 } else { 0.0 };
    }
    let e = base + bitlen as i32 - 1;
    let sign = if neg { 1u64 << 63 } else { 0 };
    if e > 1023 {
        return f64::from_bits(sign | (0x7ffu64 << 52));
    }
    if e >= -1022 {
        let (mut sig, round, sticky) = extract_top(mag, bitlen, 53);
        if round && (sticky || (sig & 1) == 1) {
            sig += 1;
        }
        let mut exp = e;
        if sig == (1u64 << 53) {
            sig >>= 1;
            exp += 1;
            if exp > 1023 {
                return f64::from_bits(sign | (0x7ffu64 << 52));
            }
        }
        let frac = sig & ((1u64 << 52) - 1);
        return f64::from_bits(sign | (((exp + 1023) as u64) << 52) | frac);
    }
    // subnormal: keep bits with weight >= 2^-1074, i.e. bit index (-1074 - base) of mag.
    // LSB of mag has index 0 and weight 2^base.
    // Since e = base + bitlen - 1 <= -1023, we have (base + 1074) + bitlen <= 52.
    let unit = -1074 - base;
    if unit < 0 {
        // Every bit of mag has weight >= 2^base > 2^-1074, and bitlen <= 51 - (-unit - 1) <= 51,
        // so mag fits in mag[0] and shifts left exactly into a subnormal significand (< 2^52).
        let sig = mag[0] << ((-unit) as u32);
        return f64::from_bits(sign | sig);
    }
    if unit >= bitlen as i32 {
        // all bits are strictly below 2^-1074. Halfway or below: if the MSB is exactly the round position.
        // value < 2^-1074. RN -> 0 unless value > 2^-1075 or tie to odd (min sub is odd).
        // 2^-1075 is halfway between 0 and 2^-1074.
        // MSB exponent e = base+bitlen-1. Compare to -1075.
        if e < -1075 {
            return if neg { -0.0 } else { 0.0 };
        }
        if e > -1075 {
            return f64::from_bits(sign | 1);
        }
        // e == -1075: tie. sticky if more than one bit, or the single bit is exactly the tie.
        // value == 2^-1075 only when mag is a power of two (one bit). Tie to even -> 0.
        // value > 2^-1075 if extra bits -> round away from zero?
        // The MSB is at 2^-1075, extra lower bits make it larger than the tie -> round up to min sub.
        let only_msb = mag.iter().filter(|&&w| w != 0).count() == 1
            && mag.iter().any(|&w| w.is_power_of_two());
        if only_msb {
            return if neg { -0.0 } else { 0.0 };
        }
        return f64::from_bits(sign | 1);
    }
    // unit >= 0 and unit < bitlen: bits at index >= unit are kept.
    let (mut sig, round, sticky) = {
        // sig = mag >> unit, then round using the bits below.
        let drop = unit as usize;
        if drop == 0 {
            // base == -1074 and bitlen <= 52, so mag[0] holds the exact subnormal significand.
            (mag[0], false, false)
        } else {
            extract_top_shift(mag, drop)
        }
    };
    if round && (sticky || (sig & 1) == 1) {
        sig += 1;
    }
    if sig == 0 {
        return if neg { -0.0 } else { 0.0 };
    }
    if sig >= (1u64 << 52) {
        // rounded into the minimum normal
        return f64::from_bits(sign | (1u64 << 52));
    }
    f64::from_bits(sign | sig)
}

fn extract_top_shift(mag: &[u64], drop: usize) -> (u64, bool, bool) {
    // return (mag >> drop) as u64, round bit, sticky. Assumes the result fits in 64 bits
    // (subnormal significand < 2^52 before rounding, plus a couple).
    let mut sig = 0u64;
    // take up to 64 bits starting at `drop`
    for i in 0..64 {
        if bit_at(mag, drop + i) {
            sig |= 1u64 << i;
        }
    }
    let round = drop > 0 && bit_at(mag, drop - 1);
    let sticky = drop > 1 && any_below(mag, drop - 1);
    (sig, round, sticky)
}

fn combine(s1: u64, m1: u128, e1: i32, s2: u64, m2: u128, e2: i32) -> f64 {
    if m1 == 0 && m2 == 0 {
        return 0.0;
    }
    if m1 == 0 {
        return round_dyadic(s2 != 0, &from_u128(m2), e2);
    }
    if m2 == 0 {
        return round_dyadic(s1 != 0, &from_u128(m1), e1);
    }
    let base = e1.min(e2);
    let a = shl_bits(&from_u128(m1), (e1 - base) as usize);
    let b = shl_bits(&from_u128(m2), (e2 - base) as usize);
    let (neg, mag) = if s1 == s2 {
        (s1 != 0, add_mag(&a, &b))
    } else {
        match cmp_mag(&a, &b) {
            core::cmp::Ordering::Greater => (s1 != 0, sub_mag(&a, &b)),
            core::cmp::Ordering::Less => (s2 != 0, sub_mag(&b, &a)),
            core::cmp::Ordering::Equal => return 0.0,
        }
    };
    round_dyadic(neg, &mag, base)
}

/// NaN that `f64::mul_add` returns at run time for an invalid operation on numbers.
///
/// x86 sets the sign bit; Arm and RISC-V clear it; WebAssembly inherits its host runtime.
#[inline]
fn invalid_nan() -> f64 {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        f64::from_bits(0xfff8_0000_0000_0000)
    }
    #[cfg(target_family = "wasm")]
    {
        core::hint::black_box(0.0_f64) * f64::INFINITY
    }
    #[cfg(not(any(target_arch = "x86", target_arch = "x86_64", target_family = "wasm")))]
    {
        f64::from_bits(0x7ff8_0000_0000_0000)
    }
}

fn software_fma(a: f64, b: f64, c: f64) -> f64 {
    // An input NaN becomes the canonical quiet NaN. A single quiet NaN with
    // finite other operands keeps its sign and payload in `f64::mul_add` on
    // x86-64 and on wasm32. Two NaNs, a signaling addend, and an invalid
    // product added to a payload do not pick the same bits in libm, in the
    // fma instruction, and on wasm32, so an input NaN stays canonical.
    if a.is_nan() || b.is_nan() || c.is_nan() {
        return f64::NAN;
    }
    let a_inf = a.is_infinite();
    let b_inf = b.is_infinite();
    let c_inf = c.is_infinite();
    // An invalid product, or an infinity added to an infinity of the opposite
    // sign. `kinetic2` of an overflowing square returns this NaN.
    if (a_inf || b_inf) && (a == 0.0 || b == 0.0) {
        return invalid_nan();
    }
    if (a_inf || b_inf) && c_inf {
        let prod_neg = (a.to_bits() >> 63) ^ (b.to_bits() >> 63);
        if prod_neg != (c.to_bits() >> 63) {
            return invalid_nan();
        }
        return c;
    }
    if a_inf || b_inf {
        let prod_neg = (a.to_bits() >> 63) ^ (b.to_bits() >> 63);
        return if prod_neg != 0 {
            f64::NEG_INFINITY
        } else {
            f64::INFINITY
        };
    }
    if c_inf {
        return c;
    }
    if a == 0.0 || b == 0.0 {
        return a * b + c;
    }
    let (sa, ma, ea) = dec(a);
    let (sb, mb, eb) = dec(b);
    let (sc, mc, ec) = dec(c);
    let prod = (ma as u128) * (mb as u128);
    combine(sa ^ sb, prod, ea + eb, sc, mc as u128, ec)
}

/// Whether `f64::mul_add` is known to round once on every CPU that can run this build.
///
/// It compiles to the instruction, or to a call of `fma` in the C library where the build
/// does not assume the instruction. That call is right in glibc. On Windows it may round
/// incorrectly, and musl drops the sign of a product that underflows when `c` is zero.
#[cfg(feature = "std")]
const MUL_ADD_ROUNDS_ONCE: bool = cfg!(any(
    target_feature = "fma",
    target_arch = "aarch64",
    target_arch = "loongarch64",
    target_arch = "powerpc64",
    target_arch = "riscv64",
    target_arch = "s390x",
    all(target_env = "gnu", not(windows)),
));

#[cfg(all(feature = "std", any(target_arch = "x86", target_arch = "x86_64")))]
#[inline]
#[target_feature(enable = "fma")]
fn fma_instruction(a: f64, b: f64, c: f64) -> f64 {
    a.mul_add(b, c)
}

/// Fused multiply-add that rounds once everywhere: `f64::mul_add` under `std`, and the
/// exact Dekker/Boldo--Melquiond software FMA under `no_std` and where `f64::mul_add`
/// cannot be trusted.
#[inline(always)]
pub(crate) fn fma_f64(a: f64, b: f64, c: f64) -> f64 {
    #[cfg(feature = "std")]
    if MUL_ADD_ROUNDS_ONCE {
        return a.mul_add(b, c);
    }
    #[cfg(all(feature = "std", any(target_arch = "x86", target_arch = "x86_64")))]
    if std::is_x86_feature_detected!("fma") {
        // Safety: the CPU has the instruction.
        return unsafe { fma_instruction(a, b, c) };
    }
    exact_fma_ro(a, b, c)
}

/// Whether the CPU is known to have the `fma` instructions. [`find_fma`] sets it.
///
/// `is_x86_feature_detected!` also keeps its answer. But every use of it has a call for the case
/// that nobody has asked the CPU yet, and a function saves its arguments on the stack for that
/// call. A test of this value leaves them in the registers.
#[cfg(all(feature = "std", target_arch = "x86_64", not(target_feature = "fma")))]
pub(crate) static HAS_FMA: core::sync::atomic::AtomicBool =
    core::sync::atomic::AtomicBool::new(false);

/// Asks the CPU for the `fma` instructions, and keeps the answer in [`HAS_FMA`] if it has them.
#[cfg(all(feature = "std", target_arch = "x86_64", not(target_feature = "fma")))]
pub(crate) fn find_fma() -> bool {
    let found = std::is_x86_feature_detected!("fma");
    if found {
        HAS_FMA.store(true, core::sync::atomic::Ordering::Relaxed);
    }
    found
}

/// Public entry of a scalar kernel whose body is an `#[inline(always)]` function.
///
/// Without the `fma` target feature, `f64::mul_add` is a call into `libm`. On such an
/// x86-64 build the entry has a copy of the body compiled with `fma`, and runs it when the CPU
/// has the instruction. Another copy serves the other CPUs. Both perform the same IEEE-754
/// operations in the same order, so they return the same bits.
///
/// A call site gets a copy of the entry. On a build with one copy of the body, that is the body
/// itself. A large one takes the form `=> #[inline(never)] BODY`, which compiles it once and
/// calls it.
///
/// `=> QUICK, else BODY` first tries a path of [`crate::quick`] where the CPU has the
/// instruction. It returns the result of the body, or `None`.
///
/// `=> QUICK, without FMA SPLIT, else BODY` tries `SPLIT` in the same way where the CPU has no
/// such instruction. Each fused multiply-add of the body is then a call, which takes longer than
/// all of `SPLIT`.
macro_rules! fma_dispatch {
    ($(#[$meta:meta])* pub fn $name:ident($($arg:ident: $ty:ty),+) -> $ret:ty => $body:ident;) => {
        $crate::eft::fma_dispatch! {
            $(#[$meta])*
            pub fn $name($($arg: $ty),+) -> $ret {
                fused => $body($($arg),+),
                other => $body($($arg),+),
            }
        }
    };
    ($(#[$meta:meta])* pub fn $name:ident($($arg:ident: $ty:ty),+) -> $ret:ty
        => #[inline(never)] $body:ident;) => {
        $(#[$meta])*
        #[inline(never)]
        #[must_use]
        pub fn $name($($arg: $ty),+) -> $ret {
            $crate::eft::fma_dispatch! {
                pub fn entry($($arg: $ty),+) -> $ret => $body;
            }
            entry($($arg),+)
        }
    };
    ($(#[$meta:meta])* pub fn $name:ident($x:ident: f64) -> f64
        => $quick:path, else $body:ident;) => {
        $crate::eft::fma_dispatch! {
            $(#[$meta])*
            pub fn $name($x: f64) -> f64 {
                fused => $crate::eft::fma_dispatch! { @fused $quick, else $body($x) },
                other => $body($x),
            }
        }
    };
    ($(#[$meta:meta])* pub fn $name:ident($x:ident: f64) -> f64
        => $quick:path, without FMA $split:path, else $body:ident;) => {
        $crate::eft::fma_dispatch! {
            $(#[$meta])*
            pub fn $name($x: f64) -> f64 {
                fused => $crate::eft::fma_dispatch! { @fused $quick, else $body($x) },
                other => {
                    #[cold]
                    #[inline(never)]
                    fn kernel($x: f64) -> f64 {
                        $body($x)
                    }
                    match $split($x) {
                        Some(y) => y,
                        None => kernel($x),
                    }
                },
            }
        }
    };
    (@fused $quick:path, else $body:ident($x:ident)) => {{
        #[cold]
        #[inline(never)]
        #[cfg_attr(
            all(target_arch = "x86_64", not(target_feature = "fma")),
            target_feature(enable = "fma")
        )]
        fn kernel($x: f64) -> f64 {
            $body($x)
        }
        match $quick($x) {
            Some(y) => y,
            None => kernel($x),
        }
    }};
    ($(#[$meta:meta])* pub fn $name:ident($($arg:ident: $ty:ty),+) -> $ret:ty {
        fused => $fused:expr,
        other => $other:expr,
    }) => {
        $(#[$meta])*
        #[inline]
        #[must_use]
        pub fn $name($($arg: $ty),+) -> $ret {
            #[cfg(all(feature = "std", target_arch = "x86_64", not(target_feature = "fma")))]
            {
                #[target_feature(enable = "fma")]
                fn with_fma($($arg: $ty),+) -> $ret {
                    $fused
                }
                // The first call, and all of them on a CPU without the instruction.
                #[cold]
                #[inline(never)]
                fn ask_first($($arg: $ty),+) -> $ret {
                    if $crate::eft::find_fma() {
                        // Safety: the CPU has the instruction.
                        unsafe { with_fma($($arg),+) }
                    } else {
                        $other
                    }
                }
                if $crate::eft::HAS_FMA.load(core::sync::atomic::Ordering::Relaxed) {
                    // Safety: the CPU has the instruction.
                    unsafe { with_fma($($arg),+) }
                } else {
                    ask_first($($arg),+)
                }
            }
            #[cfg(all(
                feature = "std",
                any(target_arch = "aarch64", all(target_arch = "x86_64", target_feature = "fma"))
            ))]
            {
                $fused
            }
            #[cfg(not(all(
                feature = "std",
                any(target_arch = "aarch64", target_arch = "x86_64")
            )))]
            {
                $other
            }
        }
    };
}
pub(crate) use fma_dispatch;

/// FMA error-free two-product (Algorithm 3.5 of Ogita, Rump & Oishi 2005).
///
/// Returns `(p, e)` with `p = fl(a * b)` and `e = fma(a, b, -p)` so
/// `a * b == p + e` exactly whenever `p` neither overflows nor underflows.
/// Under `no_std`, [`two_prod`] returns that same residual.
#[inline(always)]
pub fn two_prod_fma(a: f64, b: f64) -> (f64, f64) {
    if cfg!(feature = "std") {
        let p = a * b;
        (p, fma_f64(a, b, -p))
    } else {
        two_prod(a, b)
    }
}

/// Boldo--Melquiond (IEEE TC 2008, Algorithm 5.4) round-to-odd exact software
/// FMA returning the bitwise-exact IEEE-754 fused multiply-add `fma(a, b, c)`
/// without hardware FMA instructions on normal inputs in range. For extreme exponents
/// it falls back to `f64::mul_add` where that rounds once, and to integers elsewhere.
#[inline]
pub fn exact_fma_ro(a: f64, b: f64, c: f64) -> f64 {
    #[inline(always)]
    fn exp_in_band(u: u64, lo: u32, hi: u32) -> bool {
        let e = ((u >> 52) as u32) & 0x7ff;
        ((u << 1) == 0) || (e.wrapping_sub(lo) <= hi - lo)
    }

    #[inline(always)]
    fn fallback(a: f64, b: f64, c: f64) -> f64 {
        #[cfg(feature = "std")]
        if MUL_ADD_ROUNDS_ONCE {
            return a.mul_add(b, c);
        }
        software_fma(a, b, c)
    }

    let ua = a.to_bits();
    let ub = b.to_bits();
    let uc = c.to_bits();
    if !(exp_in_band(ua, 1023 - 479, 1023 + 479)
        && exp_in_band(ub, 1023 - 479, 1023 + 479)
        && exp_in_band(uc, 1023 - 899, 1023 + 899))
    {
        return fallback(a, b, c);
    }

    let (p, pe) = two_prod(a, b);
    let (s, t) = two_sum(c, p);
    let (v, ve) = two_sum(t, pe);
    let mut uv = v.to_bits();
    let inexact_even = (ve != 0.0) && ((uv & 1) == 0);
    if inexact_even {
        let toward: u64 = if ((uv ^ ve.to_bits()) >> 63) != 0 {
            u64::MAX
        } else {
            1
        };
        uv = uv.wrapping_add(toward);
    }
    let y = s + f64::from_bits(uv);
    if y == 0.0 {
        return p + c;
    }
    let ey = ((y.to_bits() >> 52) as u32) & 0x7ff;
    if ey == 0 {
        return fallback(a, b, c);
    }
    y
}

/// `RN((a + b) / d)` in floating point, or `None` when these steps cannot settle it.
///
/// `q = RN(hi / d)` leaves the exact remainder `hi - q d`, and `e` is the rest of the quotient
/// with a relative error below `2^-51`. If both ends of that interval round `q + e` to the same
/// number, so does the exact quotient. The ranges keep the remainder exact and `q` normal.
#[inline]
fn div_pair_fast(a: f64, b: f64, d: f64) -> Option<f64> {
    const SMALL: f64 = f64::from_bits((1023 - 900) << 52);
    const LARGE: f64 = f64::from_bits((1023 + 900) << 52);
    let (hi, lo) = two_sum(a, b);
    let q = hi / d;
    let settled = |x: f64| (SMALL..LARGE).contains(&x.abs());
    if !(settled(hi) && settled(d) && settled(q)) {
        return None;
    }
    let e = (fma_f64(-q, d, hi) + lo) / d;
    let slack = e * (2.0 * f64::EPSILON);
    let near = q + (e - slack);
    (near == q + (e + slack)).then_some(near)
}

/// `RN((a + b) / d)` for finite `a` and `b` and a finite nonzero `d`.
///
/// The operand with the larger exponent moves left by at most `GUARD` bits, and the other one
/// loses its bits below that window. They cannot reach the rounding position, because the
/// quotient then has at least 69 bits. They only make it inexact, which `sticky` records.
/// It does not allocate, so that a device kernel can call it.
fn div_pair(a: f64, b: f64, d: f64) -> f64 {
    const GUARD: u32 = 70;
    let (mut hi, mut lo) = (dec(a), dec(b));
    if hi.2 < lo.2 {
        core::mem::swap(&mut hi, &mut lo);
    }
    let gap = (hi.2 - lo.2) as u32;
    let shift = gap.min(GUARD);
    let drop = gap - shift;
    let lead = u128::from(hi.1) << shift;
    let tail = if drop < 64 { lo.1 >> drop } else { 0 };
    let lost = lo.1 != 0 && (drop >= 64 || (tail << drop) != lo.1);
    let tail = u128::from(tail);
    let (neg, mut num) = if hi.0 == lo.0 {
        (hi.0 != 0, lead + tail)
    } else if lead >= tail {
        // A lost tail borrows one unit, and `sticky` stands for the rest of it.
        (hi.0 != 0, lead - tail - u128::from(lost))
    } else {
        (lo.0 != 0, tail - lead)
    };
    if num == 0 {
        return (a + b) / d;
    }
    let mut base = hi.2 - shift as i32;
    if !lost {
        let up = num.leading_zeros();
        num <<= up;
        base -= up as i32;
    }
    let (sign, den, mut exp) = dec(d);
    // A subnormal divisor is scaled to 53 bits, so the quotient fits with its sticky bit.
    let up = den.leading_zeros() - 11;
    let den = u128::from(den << up);
    exp -= up as i32;
    let quot = num / den;
    let sticky = lost || quot * den != num;
    // One more bit below the quotient holds the sticky flag.
    let mag = (quot << 1) | u128::from(sticky);
    round_dyadic(
        neg != (sign != 0),
        &[mag as u64, (mag >> 64) as u64],
        base - exp - 1,
    )
}

/// `sum + comp`, or `sum` alone where it is not finite. An infinity has the error NaN, which
/// would turn the infinity of plain arithmetic into a NaN.
#[inline(always)]
pub(crate) fn compensated(sum: f64, comp: f64) -> f64 {
    if sum.is_finite() { sum + comp } else { sum }
}

/// `sum + comp` for the running sum of `values`.
///
/// An infinity on the way, or an error that overflowed, says little about the sum itself.
/// Where the result is not finite, the exact sum is taken instead, rounded once.
#[inline(always)]
pub(crate) fn finish_sum(sum: f64, comp: f64, values: &[f64]) -> f64 {
    #[cold]
    #[inline(never)]
    fn exact(values: &[f64]) -> f64 {
        let exact = repro_sum(values);
        if exact.is_nan() {
            running_nan(values.iter().copied())
        } else {
            exact
        }
    }
    let value = sum + comp;
    if value.is_finite() {
        value
    } else {
        exact(values)
    }
}

/// [`finish_sum`] for the running sum of the products `x[i] * y[i]`.
#[inline(always)]
pub(crate) fn finish_dot(sum: f64, comp: f64, x: &[f64], y: &[f64]) -> f64 {
    #[cold]
    #[inline(never)]
    fn exact(x: &[f64], y: &[f64]) -> f64 {
        let exact = repro_dot(x, y);
        if exact.is_nan() {
            running_nan(x.iter().zip(y).map(|(&a, &b)| a * b))
        } else {
            exact
        }
    }
    let value = sum + comp;
    if value.is_finite() {
        value
    } else {
        exact(x, y)
    }
}

/// The first NaN of the running sum of `terms`.
///
/// A sum of two NaNs has the payload of either, and a compiler can swap the two. Each inlined
/// copy of a kernel could then return other bits, so this picks the NaN by a test.
pub(crate) fn running_nan(terms: impl Iterator<Item = f64>) -> f64 {
    let mut sum = 0.0_f64;
    for term in terms {
        sum += term;
        if sum.is_nan() {
            break;
        }
    }
    sum
}

/// `exact`, or `sum` if that is NaN. The running sum is NaN as well then, and it keeps the
/// payload of the first one.
pub(crate) fn number_or(exact: f64, sum: f64) -> f64 {
    if exact.is_nan() { sum } else { exact }
}

/// Running Ogita--Rump--Oishi `Sum2` compensated accumulator.
///
/// Maintains `(sum, comp)` such that `sum + comp` approximates the exact sum
/// to quadratic working precision (`O(u^2)`) with zero heap allocation and
/// associative parallel reduction via [`Sum2::merge`].
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Sum2 {
    sum: f64,
    comp: f64,
}

impl Sum2 {
    /// Zero-initialized accumulator.
    #[inline]
    pub const fn new() -> Self {
        Self {
            sum: 0.0,
            comp: 0.0,
        }
    }

    /// Accumulator initialized to `initial`.
    #[inline]
    pub const fn from_value(initial: f64) -> Self {
        Self {
            sum: initial,
            comp: 0.0,
        }
    }

    /// Accumulator initialized from raw `(sum, comp)` components.
    #[inline]
    pub const fn from_parts(sum: f64, comp: f64) -> Self {
        Self { sum, comp }
    }

    /// Add `x` into the compensated sum using Knuth's [`two_sum`].
    #[inline(always)]
    pub fn add(&mut self, x: f64) {
        let (s, e) = two_sum_wide(self.sum, x);
        self.sum = s;
        self.comp += e;
    }

    /// Add `a * b` into the compensated sum using [`two_prod_fma`] + [`two_sum`].
    #[inline(always)]
    pub fn add_prod(&mut self, a: f64, b: f64) {
        let (h, r) = two_prod_fma(a, b);
        let (s, q) = two_sum_wide(self.sum, h);
        self.sum = s;
        self.comp += q + r;
    }

    /// Add `a * b` using Dekker's [`two_prod`] (no FMA) + [`two_sum`].
    #[inline(always)]
    pub fn add_prod_dekker(&mut self, a: f64, b: f64) {
        let (h, r) = two_prod(a, b);
        let (s, q) = two_sum_wide(self.sum, h);
        self.sum = s;
        self.comp += q + r;
    }

    /// Merge another [`Sum2`] accumulator into `self` (for parallel fold/reduce).
    #[inline(always)]
    pub fn merge(&mut self, other: Self) {
        let (s, e) = two_sum_wide(self.sum, other.sum);
        self.sum = s;
        self.comp += e + other.comp;
    }

    /// [`Sum2::add`] for a kernel that ends in [`finish_sum`]. The error of adding `±f64::MAX`
    /// may be NaN.
    #[inline(always)]
    pub(crate) fn step(&mut self, x: f64) {
        let (s, e) = two_sum(self.sum, x);
        self.sum = s;
        self.comp += e;
    }

    /// [`Sum2::add_prod`] for a kernel that ends in [`finish_dot`].
    #[inline(always)]
    pub(crate) fn step_prod(&mut self, a: f64, b: f64) {
        let (h, r) = two_prod_fma(a, b);
        let (s, q) = two_sum(self.sum, h);
        self.sum = s;
        self.comp += q + r;
    }

    /// [`Sum2::merge`] for a kernel that ends in [`finish_sum`] or [`finish_dot`].
    #[inline(always)]
    pub(crate) fn join(&mut self, other: Self) {
        let (s, e) = two_sum(self.sum, other.sum);
        self.sum = s;
        self.comp += e + other.comp;
    }

    /// Final compensated value `fl(sum + comp)`.
    ///
    /// The accumulator does not keep its terms, so a running sum that overflows stays infinite
    /// also if later terms would bring it back. [`sum2`] and [`dot2`] return the finite sum.
    ///
    /// A sum that is not finite is returned as it is, which is the infinity or NaN of plain
    /// arithmetic. The errors of such a sum are no numbers.
    #[inline(always)]
    pub fn value(&self) -> f64 {
        compensated(self.sum, self.comp)
    }

    /// Correctly rounded quotient `(sum + comp) / count` of the accumulated pair.
    ///
    /// The exact pair is rounded once, to nearest and ties to even. A floating-point quotient
    /// that passes a rounding test settles most calls, and integer division settles the rest.
    /// `fl(sum + comp) / count` drops the compensation when `sum` is large, and
    /// `fl(sum / count + comp / count)` rounds three times and overflows for a small count.
    /// A zero count returns NaN. An infinite `sum` drops its compensation, as in [`Self::value`].
    #[inline]
    pub fn mean_by(&self, count: f64) -> f64 {
        if count == 0.0 {
            return f64::NAN;
        }
        if self.sum.is_infinite() {
            return self.sum / count;
        }
        if self.comp == 0.0 {
            return (self.sum + self.comp) / count;
        }
        if !(self.sum.is_finite() && self.comp.is_finite() && count.is_finite()) {
            // A sum of two NaNs has the payload of either, so take the first one.
            let mean = self.sum / count;
            return if mean.is_nan() {
                mean
            } else {
                mean + self.comp / count
            };
        }
        match div_pair_fast(self.sum, self.comp, count) {
            Some(quotient) => quotient,
            None => div_pair(self.sum, self.comp, count),
        }
    }

    /// Normalized `(hi, lo)` pair from `two_sum(sum, comp)`.
    ///
    /// The low part of a sum that is not finite is zero.
    #[inline(always)]
    pub fn normalized(&self) -> (f64, f64) {
        if self.sum.is_finite() {
            two_sum(self.sum, self.comp)
        } else {
            (self.sum, 0.0)
        }
    }

    /// Raw running sum component.
    #[inline]
    pub const fn raw_sum(&self) -> f64 {
        self.sum
    }

    /// Raw compensation component.
    #[inline]
    pub const fn raw_comp(&self) -> f64 {
        self.comp
    }
}

/// Adds the values in the order of the iterator, as [`Sum2::add`] does.
impl Extend<f64> for Sum2 {
    #[inline]
    fn extend<I: IntoIterator<Item = f64>>(&mut self, values: I) {
        values.into_iter().for_each(|x| self.add(x));
    }
}

/// Compensated sum of values that no slice holds, `values.collect::<Sum2>().value()`.
///
/// It adds one value after the other and gives the bits of [`sum2_seq`]. From eight values on,
/// [`sum2`] adds the values of a slice in another order.
impl FromIterator<f64> for Sum2 {
    #[inline]
    fn from_iter<I: IntoIterator<Item = f64>>(values: I) -> Self {
        let mut sum = Self::new();
        sum.extend(values);
        sum
    }
}

/// Neumaier compensated sum accumulator (improved Kahan--Babuska).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Neumaier {
    sum: f64,
    comp: f64,
}

impl Neumaier {
    /// Zero-initialized accumulator.
    #[inline]
    pub const fn new() -> Self {
        Self {
            sum: 0.0,
            comp: 0.0,
        }
    }

    /// Add `x` into the Neumaier sum.
    #[inline(always)]
    pub fn add(&mut self, x: f64) {
        let t = self.sum + x;
        if self.sum.abs() >= x.abs() {
            self.comp += (self.sum - t) + x;
        } else {
            self.comp += (x - t) + self.sum;
        }
        self.sum = t;
    }

    /// Merge another [`Neumaier`] accumulator.
    #[inline(always)]
    pub fn merge(&mut self, other: Self) {
        self.add(other.sum);
        // The errors of a sum that is not finite are no numbers.
        if other.sum.is_finite() {
            self.add(other.comp);
        }
    }

    /// Final compensated total `fl(sum + comp)`, or the sum alone where it is not finite.
    #[inline(always)]
    pub fn total(&self) -> f64 {
        compensated(self.sum, self.comp)
    }
}

// ============================================================================
// Sequential reference Sum2 / Dot2 (deterministic left-to-right order)
// ============================================================================

/// Plain left-to-right binary64 sum (reference baseline for error auditing).
#[inline]
pub fn sum_plain(values: &[f64]) -> f64 {
    let mut s = 0.0;
    for &x in values {
        s += x;
    }
    s
}

/// Plain left-to-right binary64 dot product (reference baseline for auditing).
#[inline]
pub fn dot_plain(x: &[f64], y: &[f64]) -> f64 {
    debug_assert_eq!(x.len(), y.len());
    let mut s = 0.0;
    for (&a, &b) in x.iter().zip(y.iter()) {
        s += a * b;
    }
    s
}

/// Strictly sequential left-to-right Ogita--Rump--Oishi `Sum2`.
#[inline]
pub fn sum2_seq(values: &[f64]) -> f64 {
    let acc = sum2_seq_acc(values);
    finish_sum(acc.sum, acc.comp, values)
}

#[inline(always)]
fn sum2_seq_acc(values: &[f64]) -> Sum2 {
    let mut acc = Sum2::new();
    for &x in values {
        acc.step(x);
    }
    acc
}

/// Strictly sequential left-to-right Ogita--Rump--Oishi `Dot2` (FMA).
#[inline]
pub fn dot2_seq(x: &[f64], y: &[f64]) -> f64 {
    debug_assert_eq!(x.len(), y.len());
    #[cfg(all(feature = "std", target_arch = "x86_64", not(target_feature = "fma")))]
    {
        if std::is_x86_feature_detected!("fma") {
            // Safety: runtime check confirmed hardware FMA.
            return unsafe { dot2_seq_fma(x, y) };
        }
    }
    dot2_seq_scalar(x, y)
}

/// Without FMA instructions every step calls `fma`. Its own function keeps the registers that
/// needs out of [`dot2_seq`].
#[cfg_attr(
    all(feature = "std", target_arch = "x86_64", not(target_feature = "fma")),
    inline(never)
)]
fn dot2_seq_scalar(x: &[f64], y: &[f64]) -> f64 {
    let mut acc = Sum2::new();
    for (&a, &b) in x.iter().zip(y.iter()) {
        acc.step_prod(a, b);
    }
    finish_dot(acc.sum, acc.comp, x, y)
}

#[cfg(all(feature = "std", target_arch = "x86_64", not(target_feature = "fma")))]
#[target_feature(enable = "fma")]
unsafe fn dot2_seq_fma(x: &[f64], y: &[f64]) -> f64 {
    let mut sum = 0.0_f64;
    let mut comp = 0.0_f64;
    for (&a, &b) in x.iter().zip(y.iter()) {
        let h = a * b;
        let r = a.mul_add(b, -h);
        let (s, q) = two_sum(sum, h);
        sum = s;
        comp += q + r;
    }
    finish_dot(sum, comp, x, y)
}

/// `Dot2` using Dekker's non-FMA two-product.
#[inline]
pub fn dot2_dekker(x: &[f64], y: &[f64]) -> f64 {
    debug_assert_eq!(x.len(), y.len());
    let mut acc = Sum2::new();
    for (&a, &b) in x.iter().zip(y.iter()) {
        acc.add_prod_dekker(a, b);
    }
    finish_dot(acc.sum, acc.comp, x, y)
}

// ============================================================================
// Cross-architecture bit-exact SIMD Sum2 and Dot2
//
// Canonical reduction topology depends ONLY on slice length `n` (never on
// CPUID, `target_arch`, or `target_feature`), so AVX-512F, AVX2+FMA, AArch64
// NEON, scalar FMA, and `no_std` produce identical IEEE-754 bits:
//   - n < 8:      1 sequential lane (`sum2_seq` / `dot2_seq`)
//   - 8 <= n < 16: 8 fixed lanes -> canonical binary-tree merge -> tail 8..n
//   - n >= 16:    16 fixed lanes -> optional +8 into lanes 0..8 ->
//                 canonical binary-tree merge -> tail
// ============================================================================

/// Canonical 4-lane binary-tree `Sum2` reduction:
/// `(0 <- 2, 1 <- 3)`, then `(0 <- 1)`.
///
/// Pure function of `(s, c)` — bit-identical across every ISA.
#[inline(always)]
pub(crate) fn reduce_lanes4(s: [f64; 4], c: [f64; 4]) -> Sum2 {
    let mut a0 = Sum2::from_parts(s[0], c[0]);
    a0.join(Sum2::from_parts(s[2], c[2]));
    let mut a1 = Sum2::from_parts(s[1], c[1]);
    a1.join(Sum2::from_parts(s[3], c[3]));
    a0.join(a1);
    a0
}

/// Canonical 8-lane binary-tree `Sum2` reduction:
/// `(k <- k + 4)` for `k in 0..4`, then [`reduce_lanes4`].
///
/// Pure function of `(s, c)` — bit-identical across every ISA.
#[inline(always)]
pub(crate) fn reduce_lanes8(s: [f64; 8], c: [f64; 8]) -> Sum2 {
    let mut s4 = [0.0_f64; 4];
    let mut c4 = [0.0_f64; 4];
    for k in 0..4 {
        let mut a = Sum2::from_parts(s[k], c[k]);
        a.join(Sum2::from_parts(s[k + 4], c[k + 4]));
        s4[k] = a.raw_sum();
        c4[k] = a.raw_comp();
    }
    reduce_lanes4(s4, c4)
}

/// Canonical 16-lane binary-tree `Sum2` reduction:
/// `(k <- k + 8)` for `k in 0..8`, then [`reduce_lanes8`].
///
/// Pure function of `(s, c)` — bit-identical across every ISA.
#[inline(always)]
pub(crate) fn reduce_lanes16(s: [f64; 16], c: [f64; 16]) -> Sum2 {
    let mut s8 = [0.0_f64; 8];
    let mut c8 = [0.0_f64; 8];
    for k in 0..8 {
        let mut a = Sum2::from_parts(s[k], c[k]);
        a.join(Sum2::from_parts(s[k + 8], c[k + 8]));
        s8[k] = a.raw_sum();
        c8[k] = a.raw_comp();
    }
    reduce_lanes8(s8, c8)
}

#[cfg(all(feature = "std", target_arch = "x86_64"))]
#[target_feature(enable = "avx")]
#[allow(unsafe_op_in_unsafe_fn)]
pub(crate) unsafe fn merge_m128_sum2(
    p0: core::arch::x86_64::__m128d,
    c0: core::arch::x86_64::__m128d,
    p1: core::arch::x86_64::__m128d,
    c1: core::arch::x86_64::__m128d,
) -> (core::arch::x86_64::__m128d, core::arch::x86_64::__m128d) {
    use core::arch::x86_64::{_mm_add_pd, _mm_sub_pd};
    let t = _mm_add_pd(p0, p1);
    let z = _mm_sub_pd(t, p0);
    let e = _mm_add_pd(_mm_sub_pd(p0, _mm_sub_pd(t, z)), _mm_sub_pd(p1, z));
    let c = _mm_add_pd(c0, _mm_add_pd(e, c1));
    (t, c)
}

#[cfg(all(feature = "std", target_arch = "x86_64"))]
#[target_feature(enable = "avx")]
#[allow(unsafe_op_in_unsafe_fn)]
pub(crate) unsafe fn merge_m256_sum2(
    p0: core::arch::x86_64::__m256d,
    c0: core::arch::x86_64::__m256d,
    p1: core::arch::x86_64::__m256d,
    c1: core::arch::x86_64::__m256d,
) -> (core::arch::x86_64::__m256d, core::arch::x86_64::__m256d) {
    use core::arch::x86_64::{_mm256_add_pd, _mm256_sub_pd};
    let t = _mm256_add_pd(p0, p1);
    let z = _mm256_sub_pd(t, p0);
    let e = _mm256_add_pd(_mm256_sub_pd(p0, _mm256_sub_pd(t, z)), _mm256_sub_pd(p1, z));
    let c = _mm256_add_pd(c0, _mm256_add_pd(e, c1));
    (t, c)
}

/// Register reduction of four lanes. The tree is [`reduce_lanes4`].
#[cfg(all(feature = "std", target_arch = "x86_64"))]
#[target_feature(enable = "avx")]
#[allow(unsafe_op_in_unsafe_fn)]
pub(crate) unsafe fn reduce_m256_sum2(
    p: core::arch::x86_64::__m256d,
    c: core::arch::x86_64::__m256d,
) -> Sum2 {
    use core::arch::x86_64::{
        _mm_cvtsd_f64, _mm_permute_pd, _mm256_castpd256_pd128, _mm256_extractf128_pd,
    };
    let p_lo = _mm256_castpd256_pd128(p);
    let c_lo = _mm256_castpd256_pd128(c);
    let p_hi = _mm256_extractf128_pd(p, 1);
    let c_hi = _mm256_extractf128_pd(c, 1);
    let (p2, c2) = merge_m128_sum2(p_lo, c_lo, p_hi, c_hi);
    let p_swap = _mm_permute_pd(p2, 0b01);
    let c_swap = _mm_permute_pd(c2, 0b01);
    let (p1, c1) = merge_m128_sum2(p2, c2, p_swap, c_swap);
    Sum2::from_parts(_mm_cvtsd_f64(p1), _mm_cvtsd_f64(c1))
}

/// Register reduction of eight lanes. The tree is [`reduce_lanes8`].
#[cfg(all(feature = "std", target_arch = "x86_64"))]
#[target_feature(enable = "avx512f")]
#[allow(unsafe_op_in_unsafe_fn)]
pub(crate) unsafe fn reduce_m512_sum2(
    p: core::arch::x86_64::__m512d,
    c: core::arch::x86_64::__m512d,
) -> Sum2 {
    use core::arch::x86_64::{_mm512_castpd512_pd256, _mm512_extractf64x4_pd};
    let p_lo = _mm512_castpd512_pd256(p);
    let c_lo = _mm512_castpd512_pd256(c);
    let p_hi = _mm512_extractf64x4_pd(p, 1);
    let c_hi = _mm512_extractf64x4_pd(c, 1);
    let (p4, c4) = merge_m256_sum2(p_lo, c_lo, p_hi, c_hi);
    reduce_m256_sum2(p4, c4)
}

/// Bounds how far `sum + comp` of a [`Sum2`] is from the exact sum of its terms, as a multiple of
/// the magnitudes of all terms together. A term passes at most `levels` additions of running sums,
/// and at most four of them merge two such sums.
///
/// With `u = 2^-53`, let `S` be the magnitudes of all terms that come together on level `j`, the
/// first one being 1. The addition there rounds away at most `u S`, as the product of a new term
/// does, and `comp` stays below `(j + 1) u S`. So the two operations on `comp` are off by at most
/// `(j + 3) u^2 S` for a new term, and by `(2 j + 2) u^2 S` for a merge. All levels together stay below
/// `(levels + 8)^2 u^2 / 2`. The last factor covers what is of higher order in `u`, and what
/// products near the smallest numbers lose.
pub(crate) fn error_of_sum2(levels: usize) -> f64 {
    const U: f64 = f64::EPSILON / 2.0;
    let levels = levels as f64 + 8.0;
    0.5 * levels * levels * U * U * (1.0 + 1.0 / 1024.0)
}

/// The largest number of additions that a term passes in [`sum2`] and [`dot2`] of `n` terms: those
/// in its lane, the merges, and one for each term after the lanes.
fn levels_of_sum2(n: usize) -> usize {
    match n {
        0..8 => n,
        8..16 => 1 + 3 + 7,
        _ => n / 16 + 1 + 4 + 7,
    }
}

/// SIMD-accelerated, cross-architecture bit-exact Ogita--Rump--Oishi `Sum2`.
///
/// Uses a single length-indexed lane topology (`1` for `n < 8`, `8` for
/// `8 <= n < 16`, `16` for `n >= 16`) with an identical binary [`Sum2::merge`]
/// tree across AVX-512F, AVX2, AArch64 NEON, scalar, and `no_std`.
#[inline]
pub fn sum2(values: &[f64]) -> f64 {
    if values.len() < 8 {
        return sum2_seq(values);
    }
    let acc = sum2_wide(values);
    finish_sum(acc.sum, acc.comp, values)
}

/// The pair of [`sum2`] before the final rounding, with the same lanes and merge order.
///
/// The pair does not keep the terms. [`Sum2::value`] of a running sum that overflowed is
/// therefore infinite where [`sum2`] returns the finite sum.
#[inline]
#[must_use]
pub fn sum2_acc(values: &[f64]) -> Sum2 {
    if values.len() < 8 {
        return sum2_seq_acc(values);
    }
    sum2_wide(values)
}

/// Mean of `values`, the [`Sum2`] pair divided by the count and rounded once.
///
/// An empty slice returns NaN.
#[inline]
pub fn mean2(values: &[f64]) -> f64 {
    mean2_by(values, values.len() as f64)
}

/// [`mean2`] with an explicit divisor. A zero count returns NaN.
#[inline]
pub fn mean2_by(values: &[f64], count: f64) -> f64 {
    /// The first NaN of the running sum, as in [`sum2`].
    #[cold]
    #[inline(never)]
    fn nan(values: &[f64], count: f64) -> f64 {
        let sum = running_nan(values.iter().copied());
        // The sign of the quotient of two zeros depends on the CPU.
        let mean = if sum.is_nan() || count != 0.0 {
            sum / count
        } else {
            f64::NAN
        };
        if mean.is_nan() { mean } else { f64::NAN }
    }
    let mean = sum2_acc(values).mean_by(count);
    if mean.is_nan() {
        nan(values, count)
    } else {
        mean
    }
}

/// One [`sum2`] per row of a C-contiguous `rows × width` matrix.
///
/// An empty width writes zeros. `out.len()` is the row count.
pub fn sum2_rows(data: &[f64], width: usize, out: &mut [f64]) {
    if width == 0 {
        out.fill(0.0);
        return;
    }
    assert_eq!(data.len(), out.len() * width, "sum2_rows: length mismatch");
    for (slot, row) in out.iter_mut().zip(data.chunks_exact(width)) {
        *slot = sum2(row);
    }
}

/// One [`mean2`] per row. The divisor is `width`, see [`Sum2::mean_by`].
///
/// An empty width writes the bits of [`mean2`] on an empty slice.
pub fn mean2_rows(data: &[f64], width: usize, out: &mut [f64]) {
    if width == 0 {
        out.fill(mean2(&[]));
        return;
    }
    assert_eq!(data.len(), out.len() * width, "mean2_rows: length mismatch");
    for (slot, row) in out.iter_mut().zip(data.chunks_exact(width)) {
        *slot = mean2(row);
    }
}

/// The wide kernels of [`sum2`]. Their large frame stays out of a short call.
#[inline(never)]
fn sum2_wide(values: &[f64]) -> Sum2 {
    #[cfg(all(feature = "std", target_arch = "x86_64"))]
    {
        if std::is_x86_feature_detected!("avx512f") {
            // Safety: runtime check confirmed AVX-512F.
            return unsafe { sum2_avx512(values) };
        }
        if std::is_x86_feature_detected!("avx2") {
            // Safety: runtime check confirmed AVX2.
            return unsafe { sum2_avx2(values) };
        }
    }
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    {
        return unsafe { sum2_neon(values) };
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    if crate::wasm_select::on(crate::wasm_select::SUM2) {
        // Safety: this module is compiled with simd128.
        return unsafe { crate::simd_wasm::sum2_simd128(values) };
    }
    #[allow(unreachable_code)]
    sum2_canonical_acc(values)
}

/// Instruction sets resolved once for the life of the process.
#[cfg(all(feature = "std", target_arch = "x86_64"))]
#[derive(Clone, Copy)]
pub(crate) struct IsaFlags {
    pub avx512f: bool,
    pub avx2: bool,
    pub fma: bool,
}

/// The ISA bits of this process. Later calls do not repeat feature detection.
#[cfg(all(feature = "std", target_arch = "x86_64"))]
pub(crate) fn isa_flags() -> IsaFlags {
    use std::sync::OnceLock;
    static FLAGS: OnceLock<IsaFlags> = OnceLock::new();
    *FLAGS.get_or_init(|| IsaFlags {
        avx512f: std::is_x86_feature_detected!("avx512f"),
        avx2: std::is_x86_feature_detected!("avx2"),
        fma: std::is_x86_feature_detected!("fma"),
    })
}

/// Prefetch the line `ahead` elements past `index` when `ON` is set.
/// A prefetch does not read a value into the reduction.
#[cfg(all(feature = "std", target_arch = "x86_64"))]
#[inline(always)]
pub(crate) unsafe fn serial_prefetch<const ON: bool>(
    ptr: *const f64,
    index: usize,
    ahead: usize,
    n: usize,
    hint: u32,
) {
    if ON {
        let at = index.saturating_add(ahead);
        if at < n {
            use core::arch::x86_64::{
                _MM_HINT_NTA, _MM_HINT_T0, _MM_HINT_T1, _MM_HINT_T2, _mm_prefetch,
            };
            let p = unsafe { ptr.add(at) } as *const i8;
            unsafe {
                match hint {
                    1 => _mm_prefetch::<_MM_HINT_T1>(p),
                    2 => _mm_prefetch::<_MM_HINT_T2>(p),
                    3 => _mm_prefetch::<_MM_HINT_NTA>(p),
                    _ => _mm_prefetch::<_MM_HINT_T0>(p),
                }
            }
        }
    }
}

/// Entries that stay on Knuth's two-sum before a proved dot tail.
#[cfg(all(feature = "std", target_arch = "x86_64"))]
pub(crate) const DOT_TWOSUM_PREFIX: usize = 256;

/// Round a two-sum prefix down to whole 16-element steps.
/// The first step is always on Knuth's two-sum, so the prefix is at least 16.
#[cfg(all(feature = "std", target_arch = "x86_64"))]
pub(crate) fn aligned_prefix(aligned: usize, asked: usize) -> usize {
    let asked = asked.max(16);
    aligned.min(asked - (asked % 16))
}

/// How the AVX-512 dominating dot treats a product below the floor.
///
/// Each choice keeps the bits of [`dot2`].
/// [`ProductFloor::DEFAULT`] is the choice used by [`dot2`].
/// The others are optional.
/// The serial dot honors a non-default choice.
/// A lane share and a block share stay on Knuth's two-sum.
/// Those shares do not read this choice.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[repr(u32)]
pub enum ProductFloor {
    /// Minimum of the decremented product magnitudes.
    /// A zero magnitude wraps to all ones and stays on the product step.
    Magnitude = 0,
    /// Mask compares of the product and of the two factors.
    Mask = 1,
    /// Raw minimum of the product magnitudes.
    /// A zero minimum is scanned for a nonzero product below the floor.
    /// The sign bits of the products are collected in one or.
    Rescan = 2,
    /// The product step adds the fused residual and the part of `h` the lane dropped.
    /// A tiny product stays on that step, so this choice has no floor check.
    Repair = 3,
    /// A mask of lanes whose sum did not keep the product.
    /// A flagged chunk stays on two-sum.
    /// The sign bits are collected in one or.
    Dropped = 4,
    /// The magnitude bits of `z` and `h` are xored into one vector.
    /// A chunk whose vector is nonzero stays on two-sum.
    Bits = 5,
}

impl ProductFloor {
    /// The floor check used by [`dot2`].
    ///
    /// It is the cheapest of the correct choices.
    pub const DEFAULT: Self = Self::Repair;
}

/// The calling thread's dot under an optional dominating proof and prefetch.
/// `twosum_prefix` is the two-sum prefix of the dominating dot.
/// `floor` selects the AVX-512 product-floor check.
/// These choices keep the bits of [`dot2`].
pub(crate) fn dot2_serial(
    x: &[f64],
    y: &[f64],
    dominating: bool,
    ahead: usize,
    hint: u32,
    twosum_prefix: usize,
    floor: ProductFloor,
) -> f64 {
    assert_eq!(x.len(), y.len(), "dot2: slice lengths differ");
    if x.len() < 8 {
        return dot2_seq(x, y);
    }
    #[cfg(all(feature = "std", target_arch = "x86_64"))]
    {
        let isa = isa_flags();
        if isa.avx512f {
            // Safety: the cached check confirmed AVX-512F (includes FMA).
            return unsafe {
                match (dominating, ahead != 0) {
                    (true, true) => {
                        dot2_avx512_with_floor::<true>(x, y, ahead, hint, twosum_prefix, floor)
                    }
                    (true, false) => {
                        dot2_avx512_with_floor::<false>(x, y, 0, hint, twosum_prefix, floor)
                    }
                    (false, true) => dot2_avx512_twosum::<true>(x, y, ahead, hint),
                    (false, false) => dot2_avx512_twosum::<false>(x, y, 0, hint),
                }
            };
        }
        if isa.avx2 && isa.fma {
            // Safety: the cached check confirmed AVX2 + FMA.
            return unsafe {
                match (dominating, ahead != 0) {
                    (true, true) => dot2_avx2_dominating::<true>(x, y, ahead, hint, twosum_prefix),
                    (true, false) => dot2_avx2_dominating::<false>(x, y, 0, hint, twosum_prefix),
                    (false, true) => dot2_avx2_twosum::<true>(x, y, ahead, hint),
                    (false, false) => dot2_avx2_twosum::<false>(x, y, 0, hint),
                }
            };
        }
    }
    let _ = (dominating, ahead, hint, twosum_prefix, floor);
    dot2_wide(x, y)
}

/// SIMD-accelerated, cross-architecture bit-exact Ogita--Rump--Oishi `Dot2`.
///
/// Uses a single length-indexed lane topology (`1` for `n < 8`, `8` for
/// `8 <= n < 16`, `16` for `n >= 16`) with an identical binary [`Sum2::merge`]
/// tree and IEEE-754 FMA product splitting across AVX-512F, AVX2+FMA, AArch64
/// NEON, scalar FMA, and `no_std`.
#[inline(always)]
pub fn dot2(x: &[f64], y: &[f64]) -> f64 {
    assert_eq!(x.len(), y.len(), "dot2: slice lengths differ");
    if x.len() < 8 {
        return dot2_seq(x, y);
    }
    dot2_wide(x, y)
}

#[cfg(all(feature = "std", target_arch = "x86_64"))]
#[target_feature(enable = "avx512f")]
unsafe fn dot_block_avx512(x: &[f64], y: &[f64]) -> Sum2 {
    use core::arch::x86_64::{
        __m512d, _mm512_add_pd, _mm512_fmsub_pd, _mm512_loadu_pd, _mm512_mul_pd, _mm512_setzero_pd,
        _mm512_sub_pd,
    };

    #[inline(always)]
    unsafe fn step(p: &mut __m512d, c: &mut __m512d, a: __m512d, b: __m512d) {
        unsafe {
            let h = _mm512_mul_pd(a, b);
            let r = _mm512_fmsub_pd(a, b, h);
            let t = _mm512_add_pd(*p, h);
            let z = _mm512_sub_pd(t, *p);
            let q = _mm512_add_pd(_mm512_sub_pd(*p, _mm512_sub_pd(t, z)), _mm512_sub_pd(h, z));
            *c = _mm512_add_pd(*c, _mm512_add_pd(q, r));
            *p = t;
        }
    }

    let n = x.len();
    let mut p0 = _mm512_setzero_pd();
    let mut c0 = _mm512_setzero_pd();
    let mut p1 = _mm512_setzero_pd();
    let mut c1 = _mm512_setzero_pd();
    let mut i = 0usize;
    while i + 16 <= n {
        unsafe {
            step(
                &mut p0,
                &mut c0,
                _mm512_loadu_pd(x.as_ptr().add(i)),
                _mm512_loadu_pd(y.as_ptr().add(i)),
            );
            step(
                &mut p1,
                &mut c1,
                _mm512_loadu_pd(x.as_ptr().add(i + 8)),
                _mm512_loadu_pd(y.as_ptr().add(i + 8)),
            );
        }
        i += 16;
    }
    if i + 8 <= n {
        unsafe {
            step(
                &mut p0,
                &mut c0,
                _mm512_loadu_pd(x.as_ptr().add(i)),
                _mm512_loadu_pd(y.as_ptr().add(i)),
            );
        }
        i += 8;
    }
    let t = _mm512_add_pd(p0, p1);
    let z = _mm512_sub_pd(t, p0);
    let e = _mm512_add_pd(_mm512_sub_pd(p0, _mm512_sub_pd(t, z)), _mm512_sub_pd(p1, z));
    p0 = t;
    c0 = _mm512_add_pd(c0, _mm512_add_pd(e, c1));
    let mut acc = unsafe { reduce_m512_sum2(p0, c0) };
    while i < n {
        acc.add_prod(x[i], y[i]);
        i += 1;
    }
    acc
}

/// Compensated dot of one block, before the final rounding of sum and compensation.
///
/// The block uses the 16-lane topology when it has at least 16 entries.
pub(crate) fn dot_block(x: &[f64], y: &[f64]) -> Sum2 {
    let n = x.len();
    #[cfg(all(feature = "std", target_arch = "x86_64"))]
    {
        if n >= 16 && isa_flags().avx512f {
            // Safety: the cached check confirmed AVX-512F.
            return unsafe { dot_block_avx512(x, y) };
        }
    }
    if n < 16 {
        let mut acc = Sum2::new();
        for i in 0..n {
            acc.add_prod(x[i], y[i]);
        }
        return acc;
    }
    let mut p = [0.0_f64; 16];
    let mut c = [0.0_f64; 16];
    let mut i = 0usize;
    while i + 16 <= n {
        for k in 0..16 {
            let (h, r) = two_prod_fma(x[i + k], y[i + k]);
            let (t, q) = two_sum(p[k], h);
            p[k] = t;
            c[k] += q + r;
        }
        i += 16;
    }
    if i + 8 <= n {
        for k in 0..8 {
            let (h, r) = two_prod_fma(x[i + k], y[i + k]);
            let (t, q) = two_sum(p[k], h);
            p[k] = t;
            c[k] += q + r;
        }
        i += 8;
    }
    let mut acc = reduce_lanes16(p, c);
    while i < n {
        acc.add_prod(x[i], y[i]);
        i += 1;
    }
    acc
}

/// [`dot2`] that prefetches 1024 bytes ahead once a proof has failed.
///
/// Only the AVX-512 kernel prefetches. [`gemv_fetching`] tells where that pays.
#[cfg(all(feature = "std", target_arch = "x86_64"))]
#[inline(never)]
fn dot2_fetching(x: &[f64], y: &[f64]) -> f64 {
    if x.len() >= 16 && x.len() == y.len() && isa_flags().avx512f {
        // Safety: the cached check confirmed AVX-512F (includes FMA).
        return unsafe {
            dot2_avx512_dominating::<false, { ProductFloor::DEFAULT as u8 }, 128>(
                x,
                y,
                0,
                0,
                DOT_TWOSUM_PREFIX,
            )
        };
    }
    dot2(x, y)
}

/// The wide kernels reserve a large frame. Keeping that frame in its own
/// function leaves the length-3 call on `dot2_seq`.
#[inline(never)]
fn dot2_wide(x: &[f64], y: &[f64]) -> f64 {
    #[cfg(all(feature = "std", target_arch = "x86_64"))]
    {
        let isa = isa_flags();
        if isa.avx512f {
            // Safety: the cached check confirmed AVX-512F (includes FMA).
            return unsafe { dot2_avx512(x, y) };
        }
        if isa.avx2 && isa.fma {
            // Safety: the cached check confirmed AVX2 + FMA.
            return unsafe { dot2_avx2_fma(x, y) };
        }
        #[cfg(not(target_feature = "fma"))]
        if isa.fma {
            // Safety: the cached check confirmed FMA.
            return unsafe { dot2_canonical_fma(x, y) };
        }
    }
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    {
        return unsafe { dot2_neon(x, y) };
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    if crate::wasm_select::on(crate::wasm_select::DOT2) {
        // Safety: this module is compiled with simd128, and the lengths match.
        return unsafe { crate::simd_wasm::dot2_simd128(x, y) };
    }
    #[allow(unreachable_code)]
    dot2_canonical_scalar(x, y)
}

#[inline]
pub(crate) fn sum2_canonical_acc(values: &[f64]) -> Sum2 {
    let n = values.len();
    if n < 8 {
        return sum2_seq_acc(values);
    }
    if n < 16 {
        let mut s = [0.0_f64; 8];
        let mut c = [0.0_f64; 8];
        for k in 0..8 {
            let (t, e) = two_sum(s[k], values[k]);
            s[k] = t;
            c[k] += e;
        }
        let mut acc = reduce_lanes8(s, c);
        for &v in &values[8..] {
            acc.step(v);
        }
        return acc;
    }
    let mut s = [0.0_f64; 16];
    let mut c = [0.0_f64; 16];
    let mut i = 0usize;
    while i + 16 <= n {
        for k in 0..16 {
            let (t, e) = two_sum(s[k], values[i + k]);
            s[k] = t;
            c[k] += e;
        }
        i += 16;
    }
    if i + 8 <= n {
        for k in 0..8 {
            let (t, e) = two_sum(s[k], values[i + k]);
            s[k] = t;
            c[k] += e;
        }
        i += 8;
    }
    let mut acc = reduce_lanes16(s, c);
    while i < n {
        acc.step(values[i]);
        i += 1;
    }
    acc
}

#[inline]
pub(crate) fn dot2_canonical_scalar(x: &[f64], y: &[f64]) -> f64 {
    let n = x.len();
    if n < 8 {
        return dot2_seq(x, y);
    }
    if n < 16 {
        let mut p = [0.0_f64; 8];
        let mut c = [0.0_f64; 8];
        for k in 0..8 {
            let (h, r) = two_prod_fma(x[k], y[k]);
            let (t, q) = two_sum(p[k], h);
            p[k] = t;
            c[k] += q + r;
        }
        let mut acc = reduce_lanes8(p, c);
        for i in 8..n {
            acc.step_prod(x[i], y[i]);
        }
        return finish_dot(acc.sum, acc.comp, x, y);
    }
    let mut p = [0.0_f64; 16];
    let mut c = [0.0_f64; 16];
    let mut i = 0usize;
    while i + 16 <= n {
        for k in 0..16 {
            let (h, r) = two_prod_fma(x[i + k], y[i + k]);
            let (t, q) = two_sum(p[k], h);
            p[k] = t;
            c[k] += q + r;
        }
        i += 16;
    }
    if i + 8 <= n {
        for k in 0..8 {
            let (h, r) = two_prod_fma(x[i + k], y[i + k]);
            let (t, q) = two_sum(p[k], h);
            p[k] = t;
            c[k] += q + r;
        }
        i += 8;
    }
    let mut acc = reduce_lanes16(p, c);
    while i < n {
        acc.step_prod(x[i], y[i]);
        i += 1;
    }
    finish_dot(acc.sum, acc.comp, x, y)
}

#[cfg(all(feature = "std", target_arch = "x86_64", not(target_feature = "fma")))]
#[target_feature(enable = "fma")]
unsafe fn dot2_canonical_fma(x: &[f64], y: &[f64]) -> f64 {
    let n = x.len();
    if n < 8 {
        return unsafe { dot2_seq_fma(x, y) };
    }
    if n < 16 {
        let mut p = [0.0_f64; 8];
        let mut c = [0.0_f64; 8];
        for k in 0..8 {
            let a = x[k];
            let b = y[k];
            let h = a * b;
            let r = a.mul_add(b, -h);
            let (t, q) = two_sum(p[k], h);
            p[k] = t;
            c[k] += q + r;
        }
        let mut acc = reduce_lanes8(p, c);
        let mut sum = acc.raw_sum();
        let mut comp = acc.raw_comp();
        for i in 8..n {
            let a = x[i];
            let b = y[i];
            let h = a * b;
            let r = a.mul_add(b, -h);
            let (t, q) = two_sum(sum, h);
            sum = t;
            comp += q + r;
        }
        acc = Sum2::from_parts(sum, comp);
        return finish_dot(acc.sum, acc.comp, x, y);
    }
    let mut p = [0.0_f64; 16];
    let mut c = [0.0_f64; 16];
    let mut i = 0usize;
    while i + 16 <= n {
        for k in 0..16 {
            let a = x[i + k];
            let b = y[i + k];
            let h = a * b;
            let r = a.mul_add(b, -h);
            let (t, q) = two_sum(p[k], h);
            p[k] = t;
            c[k] += q + r;
        }
        i += 16;
    }
    if i + 8 <= n {
        for k in 0..8 {
            let a = x[i + k];
            let b = y[i + k];
            let h = a * b;
            let r = a.mul_add(b, -h);
            let (t, q) = two_sum(p[k], h);
            p[k] = t;
            c[k] += q + r;
        }
        i += 8;
    }
    let acc = reduce_lanes16(p, c);
    let mut sum = acc.raw_sum();
    let mut comp = acc.raw_comp();
    while i < n {
        let a = x[i];
        let b = y[i];
        let h = a * b;
        let r = a.mul_add(b, -h);
        let (t, q) = two_sum(sum, h);
        sum = t;
        comp += q + r;
        i += 1;
    }
    finish_dot(sum, comp, x, y)
}

#[cfg(all(feature = "std", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
unsafe fn sum2_avx2(values: &[f64]) -> Sum2 {
    use core::arch::x86_64::{
        __m256d, _mm256_add_pd, _mm256_loadu_pd, _mm256_setzero_pd, _mm256_sub_pd,
    };

    #[inline(always)]
    unsafe fn two_sum_step(s: &mut __m256d, c: &mut __m256d, x: __m256d) {
        unsafe {
            let t = _mm256_add_pd(*s, x);
            let z = _mm256_sub_pd(t, *s);
            let e1 = _mm256_sub_pd(*s, _mm256_sub_pd(t, z));
            let e2 = _mm256_sub_pd(x, z);
            *c = _mm256_add_pd(*c, _mm256_add_pd(e1, e2));
            *s = t;
        }
    }

    #[inline(always)]
    unsafe fn merge_vec(s0: &mut __m256d, c0: &mut __m256d, s1: __m256d, c1: __m256d) {
        unsafe {
            let t = _mm256_add_pd(*s0, s1);
            let z = _mm256_sub_pd(t, *s0);
            let e = _mm256_add_pd(
                _mm256_sub_pd(*s0, _mm256_sub_pd(t, z)),
                _mm256_sub_pd(s1, z),
            );
            // Exact parenthesization matching `Sum2::merge`: `c0 + (e + c1)`.
            *c0 = _mm256_add_pd(*c0, _mm256_add_pd(e, c1));
            *s0 = t;
        }
    }

    let n = values.len();
    let ptr = values.as_ptr();
    let mut s0 = _mm256_setzero_pd();
    let mut c0 = _mm256_setzero_pd();
    let mut s1 = _mm256_setzero_pd();
    let mut c1 = _mm256_setzero_pd();

    let mut i = 0usize;
    if n >= 16 {
        let mut s2 = _mm256_setzero_pd();
        let mut c2 = _mm256_setzero_pd();
        let mut s3 = _mm256_setzero_pd();
        let mut c3 = _mm256_setzero_pd();
        while i + 16 <= n {
            let x0 = unsafe { _mm256_loadu_pd(ptr.add(i)) };
            let x1 = unsafe { _mm256_loadu_pd(ptr.add(i + 4)) };
            let x2 = unsafe { _mm256_loadu_pd(ptr.add(i + 8)) };
            let x3 = unsafe { _mm256_loadu_pd(ptr.add(i + 12)) };
            unsafe {
                two_sum_step(&mut s0, &mut c0, x0);
                two_sum_step(&mut s1, &mut c1, x1);
                two_sum_step(&mut s2, &mut c2, x2);
                two_sum_step(&mut s3, &mut c3, x3);
            }
            i += 16;
        }
        if i + 8 <= n {
            let x0 = unsafe { _mm256_loadu_pd(ptr.add(i)) };
            let x1 = unsafe { _mm256_loadu_pd(ptr.add(i + 4)) };
            unsafe {
                two_sum_step(&mut s0, &mut c0, x0);
                two_sum_step(&mut s1, &mut c1, x1);
            }
            i += 8;
        }
        // Canonical merge: lanes 0..8 <- 8..16.
        unsafe {
            merge_vec(&mut s0, &mut c0, s2, c2);
            merge_vec(&mut s1, &mut c1, s3, c3);
        }
    } else {
        let x0 = unsafe { _mm256_loadu_pd(ptr) };
        let x1 = unsafe { _mm256_loadu_pd(ptr.add(4)) };
        unsafe {
            two_sum_step(&mut s0, &mut c0, x0);
            two_sum_step(&mut s1, &mut c1, x1);
        }
        i = 8;
    }

    // Canonical merge: lanes 0..4 <- 4..8.
    unsafe { merge_vec(&mut s0, &mut c0, s1, c1) };

    let mut acc = unsafe { reduce_m256_sum2(s0, c0) };
    while i < n {
        acc.step(unsafe { *ptr.add(i) });
        i += 1;
    }
    acc
}

#[cfg(all(feature = "std", target_arch = "x86_64"))]
#[target_feature(enable = "avx512f")]
unsafe fn sum2_avx512(values: &[f64]) -> Sum2 {
    use core::arch::x86_64::{
        __m512d, _mm512_add_pd, _mm512_loadu_pd, _mm512_setzero_pd, _mm512_sub_pd,
    };

    #[inline(always)]
    unsafe fn two_sum_step(s: &mut __m512d, c: &mut __m512d, x: __m512d) {
        unsafe {
            let t = _mm512_add_pd(*s, x);
            let z = _mm512_sub_pd(t, *s);
            let e1 = _mm512_sub_pd(*s, _mm512_sub_pd(t, z));
            let e2 = _mm512_sub_pd(x, z);
            *c = _mm512_add_pd(*c, _mm512_add_pd(e1, e2));
            *s = t;
        }
    }

    let n = values.len();
    let ptr = values.as_ptr();
    let mut s0 = _mm512_setzero_pd();
    let mut c0 = _mm512_setzero_pd();

    let mut i = 0usize;
    if n >= 16 {
        let mut s1 = _mm512_setzero_pd();
        let mut c1 = _mm512_setzero_pd();
        while i + 16 <= n {
            let x0 = unsafe { _mm512_loadu_pd(ptr.add(i)) };
            let x1 = unsafe { _mm512_loadu_pd(ptr.add(i + 8)) };
            unsafe {
                two_sum_step(&mut s0, &mut c0, x0);
                two_sum_step(&mut s1, &mut c1, x1);
            }
            i += 16;
        }
        if i + 8 <= n {
            let x0 = unsafe { _mm512_loadu_pd(ptr.add(i)) };
            unsafe { two_sum_step(&mut s0, &mut c0, x0) };
            i += 8;
        }
        // Canonical merge: lanes 0..8 <- 8..16 with exact `Sum2::merge` parenthesization.
        let t = _mm512_add_pd(s0, s1);
        let z = _mm512_sub_pd(t, s0);
        let e = _mm512_add_pd(_mm512_sub_pd(s0, _mm512_sub_pd(t, z)), _mm512_sub_pd(s1, z));
        s0 = t;
        c0 = _mm512_add_pd(c0, _mm512_add_pd(e, c1));
    } else {
        let x0 = unsafe { _mm512_loadu_pd(ptr) };
        unsafe { two_sum_step(&mut s0, &mut c0, x0) };
        i = 8;
    }

    let mut acc = unsafe { reduce_m512_sum2(s0, c0) };
    while i < n {
        acc.step(unsafe { *ptr.add(i) });
        i += 1;
    }
    acc
}

/// Products of a 1..7 element tail, computed in AVX-512 lanes.
///
/// The certified dot keeps the scalar product for this tail. The helper stays
/// for the bit comparison below.
#[cfg(all(test, feature = "std", target_arch = "x86_64"))]
#[target_feature(enable = "avx512f")]
#[allow(unsafe_op_in_unsafe_fn)]
unsafe fn tail_products_dot512(
    px: *const f64,
    py: *const f64,
    start: usize,
    n: usize,
) -> ([f64; 8], [f64; 8]) {
    use core::arch::x86_64::{
        _mm512_fmsub_pd, _mm512_maskz_loadu_pd, _mm512_mul_pd, _mm512_storeu_pd,
    };
    let rem = n - start;
    let mask = (1u8 << rem) - 1;
    let a = _mm512_maskz_loadu_pd(mask, px.add(start));
    let b = _mm512_maskz_loadu_pd(mask, py.add(start));
    let h = _mm512_mul_pd(a, b);
    let r = _mm512_fmsub_pd(a, b, h);
    let mut hs = [0.0_f64; 8];
    let mut rs = [0.0_f64; 8];
    _mm512_storeu_pd(hs.as_mut_ptr(), h);
    _mm512_storeu_pd(rs.as_mut_ptr(), r);
    (hs, rs)
}

/// Products of a 1..7 element tail, computed in AVX2 lanes.
///
/// The certified dot keeps the scalar product for this tail. The helper stays
/// for the bit comparison below.
#[cfg(all(test, feature = "std", target_arch = "x86_64"))]
#[target_feature(enable = "avx2,fma")]
#[allow(unsafe_op_in_unsafe_fn)]
unsafe fn tail_products_dot256(
    px: *const f64,
    py: *const f64,
    start: usize,
    n: usize,
) -> ([f64; 8], [f64; 8]) {
    use core::arch::x86_64::{
        _mm256_fmsub_pd, _mm256_loadu_si256, _mm256_maskload_pd, _mm256_mul_pd, _mm256_storeu_pd,
    };
    let rem = n - start;
    let mut hs = [0.0_f64; 8];
    let mut rs = [0.0_f64; 8];
    let first = rem.min(4);
    if first > 0 {
        let mut bits = [0_i64; 4];
        for slot in &mut bits[..first] {
            *slot = -1;
        }
        let mask = _mm256_loadu_si256(bits.as_ptr().cast());
        let a = _mm256_maskload_pd(px.add(start), mask);
        let b = _mm256_maskload_pd(py.add(start), mask);
        let h = _mm256_mul_pd(a, b);
        let r = _mm256_fmsub_pd(a, b, h);
        _mm256_storeu_pd(hs.as_mut_ptr(), h);
        _mm256_storeu_pd(rs.as_mut_ptr(), r);
    }
    if rem > 4 {
        let second = rem - 4;
        let mut bits = [0_i64; 4];
        for slot in &mut bits[..second] {
            *slot = -1;
        }
        let mask = _mm256_loadu_si256(bits.as_ptr().cast());
        let a = _mm256_maskload_pd(px.add(start + 4), mask);
        let b = _mm256_maskload_pd(py.add(start + 4), mask);
        let h = _mm256_mul_pd(a, b);
        let r = _mm256_fmsub_pd(a, b, h);
        _mm256_storeu_pd(hs.as_mut_ptr().add(4), h);
        _mm256_storeu_pd(rs.as_mut_ptr().add(4), r);
    }
    (hs, rs)
}

/// AVX2 form of [`dot2_avx512_dominating`].
#[cfg(all(feature = "std", target_arch = "x86_64"))]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot2_avx2_dominating<const ON: bool>(
    x: &[f64],
    y: &[f64],
    ahead: usize,
    hint: u32,
    twosum_prefix: usize,
) -> f64 {
    use core::arch::x86_64::{
        __m256d, __m256i, _mm256_add_pd, _mm256_and_si256, _mm256_andnot_si256,
        _mm256_castpd_si256, _mm256_cmpeq_epi64, _mm256_cmpgt_epi64, _mm256_fmsub_pd,
        _mm256_loadu_pd, _mm256_mul_pd, _mm256_or_si256, _mm256_set1_epi64x, _mm256_setzero_pd,
        _mm256_setzero_si256, _mm256_storeu_pd, _mm256_storeu_si256, _mm256_sub_epi64,
        _mm256_sub_pd, _mm256_xor_si256,
    };

    #[inline(always)]
    unsafe fn dot2_step(p: &mut __m256d, c: &mut __m256d, a: __m256d, b: __m256d) {
        unsafe {
            let h = _mm256_mul_pd(a, b);
            let r = _mm256_fmsub_pd(a, b, h);
            let t = _mm256_add_pd(*p, h);
            let z = _mm256_sub_pd(t, *p);
            let q = _mm256_add_pd(_mm256_sub_pd(*p, _mm256_sub_pd(t, z)), _mm256_sub_pd(h, z));
            *c = _mm256_add_pd(*c, _mm256_add_pd(q, r));
            *p = t;
        }
    }

    #[inline(always)]
    unsafe fn merge_vec(p0: &mut __m256d, c0: &mut __m256d, p1: __m256d, c1: __m256d) {
        unsafe {
            let t = _mm256_add_pd(*p0, p1);
            let z = _mm256_sub_pd(t, *p0);
            let e = _mm256_add_pd(
                _mm256_sub_pd(*p0, _mm256_sub_pd(t, z)),
                _mm256_sub_pd(p1, z),
            );
            *c0 = _mm256_add_pd(*c0, _mm256_add_pd(e, c1));
            *p0 = t;
        }
    }

    /// Lanes of `v` that are nonzero become all ones in the result.
    #[inline(always)]
    unsafe fn nonzero_bits(v: __m256i) -> __m256i {
        unsafe {
            let z = _mm256_setzero_si256();
            _mm256_xor_si256(_mm256_cmpeq_epi64(v, z), _mm256_set1_epi64x(-1))
        }
    }

    #[inline(always)]
    unsafe fn any_bits(v: __m256i) -> bool {
        let mut a = [0_u64; 4];
        unsafe { _mm256_storeu_si256(a.as_mut_ptr().cast(), v) };
        a[0] | a[1] | a[2] | a[3] != 0
    }

    #[inline(always)]
    unsafe fn max_bits(v: __m256i) -> u64 {
        let mut a = [0_u64; 4];
        unsafe { _mm256_storeu_si256(a.as_mut_ptr().cast(), v) };
        a[0].max(a[1]).max(a[2]).max(a[3])
    }

    let n = x.len();
    let px = x.as_ptr();
    let py = y.as_ptr();
    let abs_mask = _mm256_set1_epi64x(0x7fff_ffff_ffff_ffff);
    let sign_mask = _mm256_set1_epi64x(i64::MIN);
    let one = _mm256_set1_epi64x(1);
    let zero = _mm256_setzero_si256();
    let low_lim = _mm256_set1_epi64x((DOT_PROD_MIN.to_bits() - 1) as i64);
    let mut p = [_mm256_setzero_pd(); 4];
    let mut c = [_mm256_setzero_pd(); 4];

    let aligned = n - (n % 16);
    let prefix = aligned_prefix(aligned, twosum_prefix);
    let mut i = 0usize;
    while i + 16 <= prefix {
        for k in 0..4 {
            unsafe {
                serial_prefetch::<ON>(px, i, ahead, n, hint);
                serial_prefetch::<ON>(px, i + 8, ahead, n, hint);
                serial_prefetch::<ON>(py, i, ahead, n, hint);
                serial_prefetch::<ON>(py, i + 8, ahead, n, hint);
            }
            unsafe {
                let a = _mm256_loadu_pd(px.add(i + 4 * k));
                let b = _mm256_loadu_pd(py.add(i + 4 * k));
                dot2_step(&mut p[k], &mut c[k], a, b);
            }
        }
        i += 16;
    }

    let mut speculating = true;
    while i + 16 <= aligned {
        if !speculating {
            for k in 0..4 {
                unsafe {
                    serial_prefetch::<ON>(px, i, ahead, n, hint);
                    serial_prefetch::<ON>(px, i + 8, ahead, n, hint);
                    serial_prefetch::<ON>(py, i, ahead, n, hint);
                    serial_prefetch::<ON>(py, i + 8, ahead, n, hint);
                }
                unsafe {
                    let a = _mm256_loadu_pd(px.add(i + 4 * k));
                    let b = _mm256_loadu_pd(py.add(i + 4 * k));
                    dot2_step(&mut p[k], &mut c[k], a, b);
                }
            }
            i += 16;
            continue;
        }
        let end = aligned.min(i + DOT_PROOF_CHUNK);
        let steps = (end - i) / 16;
        let mut lanes = [0.0_f64; 16];
        unsafe {
            for (k, lane) in p.iter().enumerate() {
                _mm256_storeu_pd(lanes.as_mut_ptr().add(4 * k), *lane);
            }
        }
        let mut lane_min = lanes[0].abs();
        let mut lanes_finite = lanes[0].is_finite();
        for &v in &lanes[1..] {
            let av = v.abs();
            if av < lane_min {
                lane_min = av;
            }
            lanes_finite &= v.is_finite();
        }
        let mut sp = p;
        let mut sc = c;
        let mut mx = zero;
        let mut bad = zero;
        let mut flip = zero;
        let mut sign = [zero; 4];
        for k in 0..4 {
            sign[k] = _mm256_and_si256(_mm256_castpd_si256(p[k]), sign_mask);
        }
        let mut j = i;
        unsafe {
            while j + 16 <= end {
                for k in 0..4 {
                    serial_prefetch::<ON>(px, j, ahead, n, hint);
                    serial_prefetch::<ON>(px, j + 8, ahead, n, hint);
                    serial_prefetch::<ON>(py, j, ahead, n, hint);
                    serial_prefetch::<ON>(py, j + 8, ahead, n, hint);
                    let a = _mm256_loadu_pd(px.add(j + 4 * k));
                    let b = _mm256_loadu_pd(py.add(j + 4 * k));
                    let h = _mm256_mul_pd(a, b);
                    let hb = _mm256_and_si256(_mm256_castpd_si256(h), abs_mask);
                    // Magnitude bits are nonnegative, so signed compare is unsigned.
                    let gt = _mm256_cmpgt_epi64(hb, mx);
                    mx = _mm256_or_si256(_mm256_and_si256(gt, hb), _mm256_andnot_si256(gt, mx));
                    let hz = _mm256_cmpeq_epi64(hb, zero);
                    let az = _mm256_cmpeq_epi64(
                        _mm256_and_si256(_mm256_castpd_si256(a), abs_mask),
                        zero,
                    );
                    let bz = _mm256_cmpeq_epi64(
                        _mm256_and_si256(_mm256_castpd_si256(b), abs_mask),
                        zero,
                    );
                    // hb - 1 is below low_lim when hb is a nonzero magnitude below DOT_PROD_MIN.
                    let low = _mm256_cmpgt_epi64(low_lim, _mm256_sub_epi64(hb, one));
                    bad = _mm256_or_si256(bad, _mm256_andnot_si256(hz, low));
                    bad = _mm256_or_si256(bad, _mm256_andnot_si256(_mm256_or_si256(az, bz), hz));
                    let hs = _mm256_and_si256(_mm256_castpd_si256(h), sign_mask);
                    let diff = nonzero_bits(_mm256_xor_si256(hs, sign[k]));
                    flip = _mm256_or_si256(flip, _mm256_andnot_si256(hz, diff));
                    let t = _mm256_add_pd(sp[k], h);
                    sc[k] = _mm256_add_pd(sc[k], _mm256_fmsub_pd(a, b, _mm256_sub_pd(t, sp[k])));
                    sp[k] = t;
                }
                j += 16;
            }
        }
        let mxb = unsafe { max_bits(mx) };
        let prod_max = f64::from_bits(mxb);
        let band = unsafe { !any_bits(bad) } && mxb <= DOT_PROD_MAX.to_bits();
        let same_sign = unsafe { !any_bits(flip) };
        if lanes_finite && band && dot_chunk_proved(lane_min, prod_max, steps, same_sign) {
            p = sp;
            c = sc;
            i = end;
        } else {
            speculating = false;
        }
    }
    if i + 8 <= n {
        for k in 0..2 {
            unsafe {
                let a = _mm256_loadu_pd(px.add(i + 4 * k));
                let b = _mm256_loadu_pd(py.add(i + 4 * k));
                dot2_step(&mut p[k], &mut c[k], a, b);
            }
        }
        i += 8;
    }
    let [mut p0, mut p1, p2, p3] = p;
    let [mut c0, mut c1, c2, c3] = c;
    unsafe {
        merge_vec(&mut p0, &mut c0, p2, c2);
        merge_vec(&mut p1, &mut c1, p3, c3);
        merge_vec(&mut p0, &mut c0, p1, c1);
    }
    let acc = unsafe { reduce_m256_sum2(p0, c0) };
    let mut sum = acc.raw_sum();
    let mut comp = acc.raw_comp();
    while i < n {
        let a = unsafe { *px.add(i) };
        let b = unsafe { *py.add(i) };
        let h = a * b;
        let r = a.mul_add(b, -h);
        let (t, q) = two_sum(sum, h);
        sum = t;
        comp += q + r;
        i += 1;
    }
    finish_dot(sum, comp, x, y)
}

#[cfg(all(feature = "std", target_arch = "x86_64"))]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot2_avx2_fma(x: &[f64], y: &[f64]) -> f64 {
    // The proved product step carries a magnitude proof on every product.
    // That proof is slower than Knuth's two-sum, so the default stays there.
    // Safety: the caller confirmed AVX2 and FMA.
    unsafe { dot2_avx2_twosum::<false>(x, y, 0, 0) }
}

#[cfg(all(feature = "std", target_arch = "x86_64"))]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot2_avx2_twosum<const ON: bool>(x: &[f64], y: &[f64], ahead: usize, hint: u32) -> f64 {
    use core::arch::x86_64::{
        __m256d, _mm256_add_pd, _mm256_fmsub_pd, _mm256_loadu_pd, _mm256_mul_pd, _mm256_setzero_pd,
        _mm256_sub_pd,
    };

    #[inline(always)]
    unsafe fn dot2_step(p: &mut __m256d, c: &mut __m256d, a: __m256d, b: __m256d) {
        unsafe {
            let h = _mm256_mul_pd(a, b);
            let r = _mm256_fmsub_pd(a, b, h);
            let t = _mm256_add_pd(*p, h);
            let z = _mm256_sub_pd(t, *p);
            let q = _mm256_add_pd(_mm256_sub_pd(*p, _mm256_sub_pd(t, z)), _mm256_sub_pd(h, z));
            *c = _mm256_add_pd(*c, _mm256_add_pd(q, r));
            *p = t;
        }
    }

    #[inline(always)]
    unsafe fn merge_vec(p0: &mut __m256d, c0: &mut __m256d, p1: __m256d, c1: __m256d) {
        unsafe {
            let t = _mm256_add_pd(*p0, p1);
            let z = _mm256_sub_pd(t, *p0);
            let e = _mm256_add_pd(
                _mm256_sub_pd(*p0, _mm256_sub_pd(t, z)),
                _mm256_sub_pd(p1, z),
            );
            *c0 = _mm256_add_pd(*c0, _mm256_add_pd(e, c1));
            *p0 = t;
        }
    }

    let n = x.len();
    let px = x.as_ptr();
    let py = y.as_ptr();
    let mut p0 = _mm256_setzero_pd();
    let mut c0 = _mm256_setzero_pd();
    let mut p1 = _mm256_setzero_pd();
    let mut c1 = _mm256_setzero_pd();

    let mut i = 0usize;
    if n >= 16 {
        let mut p2 = _mm256_setzero_pd();
        let mut c2 = _mm256_setzero_pd();
        let mut p3 = _mm256_setzero_pd();
        let mut c3 = _mm256_setzero_pd();
        while i + 16 <= n {
            unsafe {
                serial_prefetch::<ON>(px, i, ahead, n, hint);
                serial_prefetch::<ON>(px, i + 8, ahead, n, hint);
                serial_prefetch::<ON>(py, i, ahead, n, hint);
                serial_prefetch::<ON>(py, i + 8, ahead, n, hint);
            }
            let a0 = unsafe { _mm256_loadu_pd(px.add(i)) };
            let b0 = unsafe { _mm256_loadu_pd(py.add(i)) };
            let a1 = unsafe { _mm256_loadu_pd(px.add(i + 4)) };
            let b1 = unsafe { _mm256_loadu_pd(py.add(i + 4)) };
            let a2 = unsafe { _mm256_loadu_pd(px.add(i + 8)) };
            let b2 = unsafe { _mm256_loadu_pd(py.add(i + 8)) };
            let a3 = unsafe { _mm256_loadu_pd(px.add(i + 12)) };
            let b3 = unsafe { _mm256_loadu_pd(py.add(i + 12)) };
            unsafe {
                dot2_step(&mut p0, &mut c0, a0, b0);
                dot2_step(&mut p1, &mut c1, a1, b1);
                dot2_step(&mut p2, &mut c2, a2, b2);
                dot2_step(&mut p3, &mut c3, a3, b3);
            }
            i += 16;
        }
        if i + 8 <= n {
            let a0 = unsafe { _mm256_loadu_pd(px.add(i)) };
            let b0 = unsafe { _mm256_loadu_pd(py.add(i)) };
            let a1 = unsafe { _mm256_loadu_pd(px.add(i + 4)) };
            let b1 = unsafe { _mm256_loadu_pd(py.add(i + 4)) };
            unsafe {
                dot2_step(&mut p0, &mut c0, a0, b0);
                dot2_step(&mut p1, &mut c1, a1, b1);
            }
            i += 8;
        }
        unsafe {
            merge_vec(&mut p0, &mut c0, p2, c2);
            merge_vec(&mut p1, &mut c1, p3, c3);
        }
    } else {
        let a0 = unsafe { _mm256_loadu_pd(px) };
        let b0 = unsafe { _mm256_loadu_pd(py) };
        let a1 = unsafe { _mm256_loadu_pd(px.add(4)) };
        let b1 = unsafe { _mm256_loadu_pd(py.add(4)) };
        unsafe {
            dot2_step(&mut p0, &mut c0, a0, b0);
            dot2_step(&mut p1, &mut c1, a1, b1);
        }
        i = 8;
    }

    unsafe { merge_vec(&mut p0, &mut c0, p1, c1) };

    let acc = unsafe { reduce_m256_sum2(p0, c0) };
    let mut sum = acc.raw_sum();
    let mut comp = acc.raw_comp();
    // The tail is the previous scalar product. A vector fold of these lanes was slower.
    while i < n {
        let a = unsafe { *px.add(i) };
        let b = unsafe { *py.add(i) };
        let h = a * b;
        let r = a.mul_add(b, -h);
        let (t, q) = two_sum(sum, h);
        sum = t;
        comp += q + r;
        i += 1;
    }
    finish_dot(sum, comp, x, y)
}

/// Products whose magnitude is below this bound leave the product step.
#[cfg(all(feature = "std", target_arch = "x86_64"))]
const DOT_PROD_MIN: f64 = f64::from_bits(((-900 + 1023) as u64) << 52);
/// Products whose magnitude is above this bound leave the product step.
#[cfg(all(feature = "std", target_arch = "x86_64"))]
const DOT_PROD_MAX: f64 = f64::from_bits(((900 + 1023) as u64) << 52);
/// Tail entries proved together before the next speculative dot chunk.
#[cfg(all(feature = "std", target_arch = "x86_64"))]
const DOT_PROOF_CHUNK: usize = 2048;

/// Whether a chunk of dot products keeps the fast product step.
///
/// `lane_min` is the smallest lane magnitude at the start of the chunk.
/// `prod_max` is the largest product magnitude in the chunk.
/// `steps` is the number of products each lane adds in the chunk.
#[cfg(all(feature = "std", target_arch = "x86_64"))]
fn dot_chunk_proved(lane_min: f64, prod_max: f64, steps: usize, same_sign: bool) -> bool {
    if !(lane_min.is_finite() && prod_max.is_finite()) {
        return false;
    }
    if prod_max == 0.0 {
        return true;
    }
    if lane_min <= 0.0 {
        return false;
    }
    if same_sign {
        return lane_min >= prod_max;
    }
    // Mixed signs can shrink a lane by one product on every step.
    lane_min >= (2 * (steps + 1)) as f64 * prod_max
}

/// AVX-512 dot that uses one product step on a proved tail.
///
/// The lane topology is that of [`dot2_avx512_twosum`].
/// The first `twosum_prefix` entries use Knuth's two-sum.
/// The default prefix is 256.
/// A tail chunk uses the product step when every lane sum dominates the
/// products of that chunk and every product is at least [`DOT_PROD_MIN`].
/// The running proof is the product magnitude and one or of the sign bits.
/// A nonzero product below that floor drops the multiplication residual,
/// so that chunk and the rest stay on two-sum.
/// A product that underflows to zero has a residual of zero on both steps.
/// `FLOOR` is a [`ProductFloor`] discriminant.
/// A chunk that fails is added with Knuth's two-sum, and so is the rest.
/// Looks after 32, 128 and 512 entries stop a chunk early when its products so far rule
/// out the proof, apart from rounding at the limit.
/// After a failed proof, the kernel prefetches `AHEAD` entries ahead. Zero is no prefetch.
#[cfg(all(feature = "std", target_arch = "x86_64"))]
#[target_feature(enable = "avx512f")]
unsafe fn dot2_avx512_dominating<const ON: bool, const FLOOR: u8, const AHEAD: usize>(
    x: &[f64],
    y: &[f64],
    ahead: usize,
    hint: u32,
    twosum_prefix: usize,
) -> f64 {
    use core::arch::x86_64::{
        __m512d, __m512i, __mmask8, _CMP_NEQ_UQ, _MM_HINT_T0, _mm_prefetch, _mm512_add_pd,
        _mm512_and_si512, _mm512_castpd_si512, _mm512_cmp_pd_mask, _mm512_cmpeq_epi64_mask,
        _mm512_cmpgt_epu64_mask, _mm512_fmsub_pd, _mm512_loadu_pd, _mm512_max_epu64,
        _mm512_min_epu64, _mm512_mul_pd, _mm512_or_si512, _mm512_reduce_max_epu64,
        _mm512_reduce_min_epu64, _mm512_set1_epi64, _mm512_setzero_pd, _mm512_setzero_si512,
        _mm512_sub_epi64, _mm512_sub_pd, _mm512_test_epi64_mask, _mm512_xor_si512,
    };

    #[inline(always)]
    unsafe fn dot2_step(p: &mut __m512d, c: &mut __m512d, a: __m512d, b: __m512d) {
        unsafe {
            let h = _mm512_mul_pd(a, b);
            let r = _mm512_fmsub_pd(a, b, h);
            let t = _mm512_add_pd(*p, h);
            let z = _mm512_sub_pd(t, *p);
            let q = _mm512_add_pd(_mm512_sub_pd(*p, _mm512_sub_pd(t, z)), _mm512_sub_pd(h, z));
            *c = _mm512_add_pd(*c, _mm512_add_pd(q, r));
            *p = t;
        }
    }

    #[inline(always)]
    unsafe fn hmax_u64(v: __m512i) -> u64 {
        unsafe { _mm512_reduce_max_epu64(v) }
    }

    #[inline(always)]
    unsafe fn hmin_u64(v: __m512i) -> u64 {
        unsafe { _mm512_reduce_min_epu64(v) }
    }

    /// `hb - 1` is below `DOT_PROD_MIN - 1` when `hb` is a nonzero magnitude
    /// below `DOT_PROD_MIN`. A zero magnitude wraps to all ones.
    #[inline(always)]
    unsafe fn floor_word(hb: __m512i, one: __m512i) -> __m512i {
        unsafe { _mm512_sub_epi64(hb, one) }
    }

    /// Fused residual of `h`, plus the part of `h` that `z` did not keep.
    /// `z` is `t - sp` after `t = sp + h`.
    #[inline(always)]
    unsafe fn product_error(a: __m512d, b: __m512d, h: __m512d, z: __m512d) -> __m512d {
        unsafe { _mm512_add_pd(_mm512_sub_pd(h, z), _mm512_fmsub_pd(a, b, h)) }
    }

    /// Accumulate the bits in which `z` and `h` differ.
    #[inline(always)]
    unsafe fn differ(acc: __m512i, z: __m512d, h: __m512d) -> __m512i {
        unsafe {
            _mm512_or_si512(
                acc,
                _mm512_xor_si512(_mm512_castpd_si512(z), _mm512_castpd_si512(h)),
            )
        }
    }

    /// Lanes where the lane sum did not keep the product.
    #[inline(always)]
    unsafe fn dropped(z: __m512d, h: __m512d) -> __mmask8 {
        unsafe { _mm512_cmp_pd_mask::<_CMP_NEQ_UQ>(z, h) }
    }

    /// Nonzero when a product is below `DOT_PROD_MIN`, or underflows to zero.
    #[inline(always)]
    unsafe fn low_mask(
        a: __m512d,
        b: __m512d,
        hb: __m512i,
        abs_mask: __m512i,
        zero: __m512i,
        floor: __m512i,
    ) -> u8 {
        unsafe {
            let hz = _mm512_cmpeq_epi64_mask(hb, zero);
            let az =
                _mm512_cmpeq_epi64_mask(_mm512_and_si512(_mm512_castpd_si512(a), abs_mask), zero);
            let bz =
                _mm512_cmpeq_epi64_mask(_mm512_and_si512(_mm512_castpd_si512(b), abs_mask), zero);
            // Magnitude bits are nonnegative, so the unsigned compare is the floor.
            let low = _mm512_cmpgt_epu64_mask(floor, hb);
            (low & !hz) | (hz & !(az | bz))
        }
    }

    let n = x.len();
    let px = x.as_ptr();
    let py = y.as_ptr();
    let abs_mask = _mm512_set1_epi64(0x7fff_ffff_ffff_ffff_u64 as i64);
    let sign_mask = _mm512_set1_epi64(0x8000_0000_0000_0000_u64 as i64);
    let zero = _mm512_setzero_si512();
    let one = _mm512_set1_epi64(1);
    let ones = _mm512_set1_epi64(-1);
    let floor_bits = _mm512_set1_epi64(DOT_PROD_MIN.to_bits() as i64);
    let mut p0 = _mm512_setzero_pd();
    let mut c0 = _mm512_setzero_pd();
    let mut p1 = _mm512_setzero_pd();
    let mut c1 = _mm512_setzero_pd();

    let aligned = n - (n % 16);
    let prefix = aligned_prefix(aligned, twosum_prefix);
    let mut i = 0usize;
    while i + 16 <= prefix {
        unsafe {
            serial_prefetch::<ON>(px, i, ahead, n, hint);
            serial_prefetch::<ON>(px, i + 8, ahead, n, hint);
            serial_prefetch::<ON>(py, i, ahead, n, hint);
            serial_prefetch::<ON>(py, i + 8, ahead, n, hint);
            let a0 = _mm512_loadu_pd(px.add(i));
            let b0 = _mm512_loadu_pd(py.add(i));
            let a1 = _mm512_loadu_pd(px.add(i + 8));
            let b1 = _mm512_loadu_pd(py.add(i + 8));
            dot2_step(&mut p0, &mut c0, a0, b0);
            dot2_step(&mut p1, &mut c1, a1, b1);
        }
        i += 16;
    }

    let mut speculating = true;
    while i + 16 <= aligned {
        if !speculating {
            unsafe {
                if AHEAD != 0 {
                    // An address past the end is harmless, and in a matrix it is the next row.
                    for k in [i + AHEAD, i + AHEAD + 8] {
                        _mm_prefetch::<_MM_HINT_T0>(px.wrapping_add(k) as *const i8);
                        _mm_prefetch::<_MM_HINT_T0>(py.wrapping_add(k) as *const i8);
                    }
                }
                serial_prefetch::<ON>(px, i, ahead, n, hint);
                serial_prefetch::<ON>(px, i + 8, ahead, n, hint);
                serial_prefetch::<ON>(py, i, ahead, n, hint);
                serial_prefetch::<ON>(py, i + 8, ahead, n, hint);
                let a0 = _mm512_loadu_pd(px.add(i));
                let b0 = _mm512_loadu_pd(py.add(i));
                let a1 = _mm512_loadu_pd(px.add(i + 8));
                let b1 = _mm512_loadu_pd(py.add(i + 8));
                dot2_step(&mut p0, &mut c0, a0, b0);
                dot2_step(&mut p1, &mut c1, a1, b1);
            }
            i += 16;
            continue;
        }
        let end = aligned.min(i + DOT_PROOF_CHUNK);
        let steps = (end - i) / 16;
        let l0 = _mm512_and_si512(_mm512_castpd_si512(p0), abs_mask);
        let l1 = _mm512_and_si512(_mm512_castpd_si512(p1), abs_mask);
        let lane_min = f64::from_bits(unsafe { hmin_u64(_mm512_min_epu64(l0, l1)) });
        let lane_max = f64::from_bits(unsafe { hmax_u64(_mm512_max_epu64(l0, l1)) });
        let mut sp0 = p0;
        let mut sc0 = c0;
        let mut sp1 = p1;
        let mut sc1 = c1;
        let mut mx = zero;
        let mut mn = ones;
        let mut bad_mask = 0u8;
        let mut lost: __mmask8 = 0;
        let mut bits = zero;
        let mut signs = zero;
        let mut j = i;
        let mut look = i + 32;
        let lane_signs = _mm512_and_si512(
            _mm512_or_si512(_mm512_castpd_si512(p0), _mm512_castpd_si512(p1)),
            sign_mask,
        );
        // The largest product that each bound of the proof allows, up to rounding.
        let mixed_min = lane_min / (2 * (steps + 1)) as f64;
        let same_limit = _mm512_set1_epi64(lane_min.to_bits() as i64);
        let mixed_limit = _mm512_set1_epi64(mixed_min.to_bits() as i64);
        unsafe {
            // Two 16-element steps per turn. Each lane still adds its products
            // in order. The sign word is one or, not a compare on every lane.
            while j + 32 <= end {
                serial_prefetch::<ON>(px, j, ahead, n, hint);
                serial_prefetch::<ON>(px, j + 8, ahead, n, hint);
                serial_prefetch::<ON>(px, j + 16, ahead, n, hint);
                serial_prefetch::<ON>(px, j + 24, ahead, n, hint);
                serial_prefetch::<ON>(py, j, ahead, n, hint);
                serial_prefetch::<ON>(py, j + 8, ahead, n, hint);
                serial_prefetch::<ON>(py, j + 16, ahead, n, hint);
                serial_prefetch::<ON>(py, j + 24, ahead, n, hint);
                let a0 = _mm512_loadu_pd(px.add(j));
                let b0 = _mm512_loadu_pd(py.add(j));
                let a1 = _mm512_loadu_pd(px.add(j + 8));
                let b1 = _mm512_loadu_pd(py.add(j + 8));
                let a2 = _mm512_loadu_pd(px.add(j + 16));
                let b2 = _mm512_loadu_pd(py.add(j + 16));
                let a3 = _mm512_loadu_pd(px.add(j + 24));
                let b3 = _mm512_loadu_pd(py.add(j + 24));
                let h0 = _mm512_mul_pd(a0, b0);
                let h1 = _mm512_mul_pd(a1, b1);
                let h2 = _mm512_mul_pd(a2, b2);
                let h3 = _mm512_mul_pd(a3, b3);
                let hb0 = _mm512_and_si512(_mm512_castpd_si512(h0), abs_mask);
                let hb1 = _mm512_and_si512(_mm512_castpd_si512(h1), abs_mask);
                let hb2 = _mm512_and_si512(_mm512_castpd_si512(h2), abs_mask);
                let hb3 = _mm512_and_si512(_mm512_castpd_si512(h3), abs_mask);
                mx = _mm512_max_epu64(
                    mx,
                    _mm512_max_epu64(_mm512_max_epu64(hb0, hb1), _mm512_max_epu64(hb2, hb3)),
                );
                if FLOOR == ProductFloor::Rescan as u8
                    || FLOOR == ProductFloor::Dropped as u8
                    || FLOOR == ProductFloor::Bits as u8
                {
                    // One or of the product bits. The sign bit is read at the end.
                    signs = _mm512_or_si512(
                        signs,
                        _mm512_or_si512(
                            _mm512_or_si512(_mm512_castpd_si512(h0), _mm512_castpd_si512(h1)),
                            _mm512_or_si512(_mm512_castpd_si512(h2), _mm512_castpd_si512(h3)),
                        ),
                    );
                    if FLOOR == ProductFloor::Rescan as u8 {
                        mn = _mm512_min_epu64(
                            mn,
                            _mm512_min_epu64(
                                _mm512_min_epu64(hb0, hb1),
                                _mm512_min_epu64(hb2, hb3),
                            ),
                        );
                    }
                } else {
                    let hs0 = _mm512_and_si512(_mm512_castpd_si512(h0), sign_mask);
                    let hs1 = _mm512_and_si512(_mm512_castpd_si512(h1), sign_mask);
                    let hs2 = _mm512_and_si512(_mm512_castpd_si512(h2), sign_mask);
                    let hs3 = _mm512_and_si512(_mm512_castpd_si512(h3), sign_mask);
                    signs = _mm512_or_si512(
                        signs,
                        _mm512_or_si512(_mm512_or_si512(hs0, hs1), _mm512_or_si512(hs2, hs3)),
                    );
                }
                if FLOOR == ProductFloor::Mask as u8 {
                    bad_mask |= low_mask(a0, b0, hb0, abs_mask, zero, floor_bits);
                    bad_mask |= low_mask(a1, b1, hb1, abs_mask, zero, floor_bits);
                    bad_mask |= low_mask(a2, b2, hb2, abs_mask, zero, floor_bits);
                    bad_mask |= low_mask(a3, b3, hb3, abs_mask, zero, floor_bits);
                } else if FLOOR == ProductFloor::Magnitude as u8 {
                    mn = _mm512_min_epu64(
                        mn,
                        _mm512_min_epu64(
                            _mm512_min_epu64(floor_word(hb0, one), floor_word(hb1, one)),
                            _mm512_min_epu64(floor_word(hb2, one), floor_word(hb3, one)),
                        ),
                    );
                }
                let t0 = _mm512_add_pd(sp0, h0);
                let z0 = _mm512_sub_pd(t0, sp0);
                let e0 = if FLOOR == ProductFloor::Repair as u8 {
                    product_error(a0, b0, h0, z0)
                } else {
                    _mm512_fmsub_pd(a0, b0, z0)
                };
                sc0 = _mm512_add_pd(sc0, e0);
                sp0 = t0;
                let t1 = _mm512_add_pd(sp1, h1);
                let z1 = _mm512_sub_pd(t1, sp1);
                let e1 = if FLOOR == ProductFloor::Repair as u8 {
                    product_error(a1, b1, h1, z1)
                } else {
                    _mm512_fmsub_pd(a1, b1, z1)
                };
                sc1 = _mm512_add_pd(sc1, e1);
                sp1 = t1;
                let u0 = _mm512_add_pd(sp0, h2);
                let v0 = _mm512_sub_pd(u0, sp0);
                let f0 = if FLOOR == ProductFloor::Repair as u8 {
                    product_error(a2, b2, h2, v0)
                } else {
                    _mm512_fmsub_pd(a2, b2, v0)
                };
                sc0 = _mm512_add_pd(sc0, f0);
                sp0 = u0;
                let u1 = _mm512_add_pd(sp1, h3);
                let v1 = _mm512_sub_pd(u1, sp1);
                let f1 = if FLOOR == ProductFloor::Repair as u8 {
                    product_error(a3, b3, h3, v1)
                } else {
                    _mm512_fmsub_pd(a3, b3, v1)
                };
                sc1 = _mm512_add_pd(sc1, f1);
                sp1 = u1;
                if FLOOR == ProductFloor::Dropped as u8 {
                    lost |= dropped(z0, h0) | dropped(z1, h1) | dropped(v0, h2) | dropped(v1, h3);
                }
                if FLOOR == ProductFloor::Bits as u8 {
                    bits = differ(bits, z0, h0);
                    bits = differ(bits, z1, h1);
                    bits = differ(bits, v0, h2);
                    bits = differ(bits, v1, h3);
                }
                j += 32;
                // Look at the proof after 32, 128 and 512 entries. The largest product only grows
                // and a sign bit stays set, so a bound that fails here fails at the end too.
                if j == look {
                    look = i + 4 * (j - i);
                    let negative = _mm512_or_si512(signs, lane_signs);
                    let same_sign = _mm512_test_epi64_mask(negative, sign_mask) == 0;
                    let limit = if same_sign { same_limit } else { mixed_limit };
                    // A product above the limit can fail the bound, which then decides.
                    if _mm512_cmpgt_epu64_mask(mx, limit) != 0 {
                        let prod_max = f64::from_bits(hmax_u64(mx));
                        if !dot_chunk_proved(lane_min, prod_max, steps, same_sign) {
                            speculating = false;
                            break;
                        }
                    }
                }
            }
            if !speculating {
                continue;
            }
            while j + 16 <= end {
                serial_prefetch::<ON>(px, j, ahead, n, hint);
                serial_prefetch::<ON>(px, j + 8, ahead, n, hint);
                serial_prefetch::<ON>(py, j, ahead, n, hint);
                serial_prefetch::<ON>(py, j + 8, ahead, n, hint);
                let a0 = _mm512_loadu_pd(px.add(j));
                let b0 = _mm512_loadu_pd(py.add(j));
                let a1 = _mm512_loadu_pd(px.add(j + 8));
                let b1 = _mm512_loadu_pd(py.add(j + 8));
                let h0 = _mm512_mul_pd(a0, b0);
                let h1 = _mm512_mul_pd(a1, b1);
                let hb0 = _mm512_and_si512(_mm512_castpd_si512(h0), abs_mask);
                let hb1 = _mm512_and_si512(_mm512_castpd_si512(h1), abs_mask);
                mx = _mm512_max_epu64(mx, _mm512_max_epu64(hb0, hb1));
                if FLOOR == ProductFloor::Rescan as u8
                    || FLOOR == ProductFloor::Dropped as u8
                    || FLOOR == ProductFloor::Bits as u8
                {
                    if FLOOR == ProductFloor::Rescan as u8 {
                        mn = _mm512_min_epu64(mn, _mm512_min_epu64(hb0, hb1));
                    }
                    signs = _mm512_or_si512(
                        signs,
                        _mm512_or_si512(_mm512_castpd_si512(h0), _mm512_castpd_si512(h1)),
                    );
                } else {
                    if FLOOR == ProductFloor::Mask as u8 {
                        bad_mask |= low_mask(a0, b0, hb0, abs_mask, zero, floor_bits);
                        bad_mask |= low_mask(a1, b1, hb1, abs_mask, zero, floor_bits);
                    } else if FLOOR == ProductFloor::Magnitude as u8 {
                        mn = _mm512_min_epu64(
                            mn,
                            _mm512_min_epu64(floor_word(hb0, one), floor_word(hb1, one)),
                        );
                    }
                    signs = _mm512_or_si512(
                        signs,
                        _mm512_or_si512(
                            _mm512_and_si512(_mm512_castpd_si512(h0), sign_mask),
                            _mm512_and_si512(_mm512_castpd_si512(h1), sign_mask),
                        ),
                    );
                }
                let t0 = _mm512_add_pd(sp0, h0);
                let z0 = _mm512_sub_pd(t0, sp0);
                let e0 = if FLOOR == ProductFloor::Repair as u8 {
                    product_error(a0, b0, h0, z0)
                } else {
                    _mm512_fmsub_pd(a0, b0, z0)
                };
                sc0 = _mm512_add_pd(sc0, e0);
                sp0 = t0;
                let t1 = _mm512_add_pd(sp1, h1);
                let z1 = _mm512_sub_pd(t1, sp1);
                let e1 = if FLOOR == ProductFloor::Repair as u8 {
                    product_error(a1, b1, h1, z1)
                } else {
                    _mm512_fmsub_pd(a1, b1, z1)
                };
                sc1 = _mm512_add_pd(sc1, e1);
                sp1 = t1;
                if FLOOR == ProductFloor::Dropped as u8 {
                    lost |= dropped(z0, h0) | dropped(z1, h1);
                }
                if FLOOR == ProductFloor::Bits as u8 {
                    bits = differ(bits, z0, h0);
                    bits = differ(bits, z1, h1);
                }
                j += 16;
            }
        }
        let mxb = unsafe { hmax_u64(mx) };
        // A negative lane or a negative product can shrink a sum, so the
        // proof uses the mixed-sign bound. A negative zero keeps its sign bit.
        let same_sign = _mm512_test_epi64_mask(_mm512_or_si512(signs, lane_signs), sign_mask) == 0;
        let prod_max = f64::from_bits(mxb);
        // A nonzero product below DOT_PROD_MIN drops the multiplication
        // residual. That chunk stays on two-sum.
        // A product that rounds to zero also has a zero fused residual.
        let floor_ok = if FLOOR == ProductFloor::Repair as u8 {
            true
        } else if FLOOR == ProductFloor::Dropped as u8 {
            // A lane that drops part of a product loses the multiplication residual.
            lost == 0
        } else if FLOOR == ProductFloor::Bits as u8 {
            // Signed zeros differ only in the sign bit. Those lanes kept the product.
            unsafe { hmax_u64(_mm512_and_si512(bits, abs_mask)) == 0 }
        } else if FLOOR == ProductFloor::Mask as u8 {
            bad_mask == 0
        } else if FLOOR == ProductFloor::Rescan as u8 {
            // The loop keeps the raw minimum. A zero minimum is rescanned so a
            // zero product does not hide a tinier nonzero product. An all-zero
            // chunk stays on the product step.
            let mut mnb = unsafe { hmin_u64(mn) };
            if mnb == 0 {
                let mut low = ones;
                let mut k = i;
                unsafe {
                    while k + 8 <= end {
                        let a = _mm512_loadu_pd(px.add(k));
                        let b = _mm512_loadu_pd(py.add(k));
                        let hb =
                            _mm512_and_si512(_mm512_castpd_si512(_mm512_mul_pd(a, b)), abs_mask);
                        low = _mm512_min_epu64(low, floor_word(hb, one));
                        k += 8;
                    }
                    let lowb = hmin_u64(low);
                    mnb = if lowb == u64::MAX { u64::MAX } else { lowb + 1 };
                }
            }
            mnb >= DOT_PROD_MIN.to_bits()
        } else {
            let mnb = unsafe { hmin_u64(mn) };
            mnb >= DOT_PROD_MIN.to_bits() - 1
        };
        let band = floor_ok && mxb < 0x7ff0_0000_0000_0000 && mxb <= DOT_PROD_MAX.to_bits();
        if lane_max.is_finite() && band && dot_chunk_proved(lane_min, prod_max, steps, same_sign) {
            p0 = sp0;
            c0 = sc0;
            p1 = sp1;
            c1 = sc1;
            i = end;
        } else {
            speculating = false;
        }
    }
    if i + 8 <= n {
        unsafe {
            let a0 = _mm512_loadu_pd(px.add(i));
            let b0 = _mm512_loadu_pd(py.add(i));
            dot2_step(&mut p0, &mut c0, a0, b0);
        }
        i += 8;
    }
    let t = _mm512_add_pd(p0, p1);
    let z = _mm512_sub_pd(t, p0);
    let e = _mm512_add_pd(_mm512_sub_pd(p0, _mm512_sub_pd(t, z)), _mm512_sub_pd(p1, z));
    p0 = t;
    c0 = _mm512_add_pd(c0, _mm512_add_pd(e, c1));
    let acc = unsafe { reduce_m512_sum2(p0, c0) };
    let mut sum = acc.raw_sum();
    let mut comp = acc.raw_comp();
    while i < n {
        let a = unsafe { *px.add(i) };
        let b = unsafe { *py.add(i) };
        let h = a * b;
        let r = a.mul_add(b, -h);
        let (t, q) = two_sum(sum, h);
        sum = t;
        comp += q + r;
        i += 1;
    }
    finish_dot(sum, comp, x, y)
}

#[cfg(all(feature = "std", target_arch = "x86_64"))]
#[target_feature(enable = "avx512f")]
unsafe fn dot2_avx512_with_floor<const ON: bool>(
    x: &[f64],
    y: &[f64],
    ahead: usize,
    hint: u32,
    twosum_prefix: usize,
    floor: ProductFloor,
) -> f64 {
    // Safety: the caller confirmed AVX-512F.
    unsafe {
        match floor {
            ProductFloor::Magnitude => dot2_avx512_dominating::<
                ON,
                { ProductFloor::Magnitude as u8 },
                0,
            >(x, y, ahead, hint, twosum_prefix),
            ProductFloor::Mask => dot2_avx512_dominating::<ON, { ProductFloor::Mask as u8 }, 0>(
                x,
                y,
                ahead,
                hint,
                twosum_prefix,
            ),
            ProductFloor::Rescan => {
                dot2_avx512_dominating::<ON, { ProductFloor::Rescan as u8 }, 0>(
                    x,
                    y,
                    ahead,
                    hint,
                    twosum_prefix,
                )
            }
            ProductFloor::Repair => {
                dot2_avx512_dominating::<ON, { ProductFloor::Repair as u8 }, 0>(
                    x,
                    y,
                    ahead,
                    hint,
                    twosum_prefix,
                )
            }
            ProductFloor::Dropped => {
                dot2_avx512_dominating::<ON, { ProductFloor::Dropped as u8 }, 0>(
                    x,
                    y,
                    ahead,
                    hint,
                    twosum_prefix,
                )
            }
            ProductFloor::Bits => dot2_avx512_dominating::<ON, { ProductFloor::Bits as u8 }, 0>(
                x,
                y,
                ahead,
                hint,
                twosum_prefix,
            ),
        }
    }
}

#[cfg(all(feature = "std", target_arch = "x86_64"))]
#[target_feature(enable = "avx512f")]
unsafe fn dot2_avx512(x: &[f64], y: &[f64]) -> f64 {
    // The proved tail matches Knuth's two-sum. Its sign test is one or of the
    // product sign bits. A chunk that fails the proof uses two-sum instead.
    // The floor is [`ProductFloor::DEFAULT`].
    // Safety: the caller confirmed AVX-512F.
    unsafe {
        dot2_avx512_dominating::<false, { ProductFloor::DEFAULT as u8 }, 0>(
            x,
            y,
            0,
            0,
            DOT_TWOSUM_PREFIX,
        )
    }
}

#[cfg(all(feature = "std", target_arch = "x86_64"))]
#[target_feature(enable = "avx512f")]
unsafe fn dot2_avx512_twosum<const ON: bool>(x: &[f64], y: &[f64], ahead: usize, hint: u32) -> f64 {
    use core::arch::x86_64::{
        __m512d, _mm512_add_pd, _mm512_fmsub_pd, _mm512_loadu_pd, _mm512_mul_pd, _mm512_setzero_pd,
        _mm512_sub_pd,
    };

    #[inline(always)]
    unsafe fn dot2_step(p: &mut __m512d, c: &mut __m512d, a: __m512d, b: __m512d) {
        unsafe {
            let h = _mm512_mul_pd(a, b);
            let r = _mm512_fmsub_pd(a, b, h);
            let t = _mm512_add_pd(*p, h);
            let z = _mm512_sub_pd(t, *p);
            let q = _mm512_add_pd(_mm512_sub_pd(*p, _mm512_sub_pd(t, z)), _mm512_sub_pd(h, z));
            *c = _mm512_add_pd(*c, _mm512_add_pd(q, r));
            *p = t;
        }
    }

    let n = x.len();
    let px = x.as_ptr();
    let py = y.as_ptr();
    let mut p0 = _mm512_setzero_pd();
    let mut c0 = _mm512_setzero_pd();

    let mut i = 0usize;
    if n >= 16 {
        let mut p1 = _mm512_setzero_pd();
        let mut c1 = _mm512_setzero_pd();
        while i + 32 <= n {
            unsafe {
                serial_prefetch::<ON>(px, i, ahead, n, hint);
                serial_prefetch::<ON>(px, i + 8, ahead, n, hint);
                serial_prefetch::<ON>(px, i + 16, ahead, n, hint);
                serial_prefetch::<ON>(px, i + 24, ahead, n, hint);
                serial_prefetch::<ON>(py, i, ahead, n, hint);
                serial_prefetch::<ON>(py, i + 8, ahead, n, hint);
                serial_prefetch::<ON>(py, i + 16, ahead, n, hint);
                serial_prefetch::<ON>(py, i + 24, ahead, n, hint);
            }
            let a0 = unsafe { _mm512_loadu_pd(px.add(i)) };
            let b0 = unsafe { _mm512_loadu_pd(py.add(i)) };
            let a1 = unsafe { _mm512_loadu_pd(px.add(i + 8)) };
            let b1 = unsafe { _mm512_loadu_pd(py.add(i + 8)) };
            let a2 = unsafe { _mm512_loadu_pd(px.add(i + 16)) };
            let b2 = unsafe { _mm512_loadu_pd(py.add(i + 16)) };
            let a3 = unsafe { _mm512_loadu_pd(px.add(i + 24)) };
            let b3 = unsafe { _mm512_loadu_pd(py.add(i + 24)) };
            unsafe {
                dot2_step(&mut p0, &mut c0, a0, b0);
                dot2_step(&mut p1, &mut c1, a1, b1);
                dot2_step(&mut p0, &mut c0, a2, b2);
                dot2_step(&mut p1, &mut c1, a3, b3);
            }
            i += 32;
        }
        while i + 16 <= n {
            let a0 = unsafe { _mm512_loadu_pd(px.add(i)) };
            let b0 = unsafe { _mm512_loadu_pd(py.add(i)) };
            let a1 = unsafe { _mm512_loadu_pd(px.add(i + 8)) };
            let b1 = unsafe { _mm512_loadu_pd(py.add(i + 8)) };
            unsafe {
                dot2_step(&mut p0, &mut c0, a0, b0);
                dot2_step(&mut p1, &mut c1, a1, b1);
            }
            i += 16;
        }
        if i + 8 <= n {
            let a0 = unsafe { _mm512_loadu_pd(px.add(i)) };
            let b0 = unsafe { _mm512_loadu_pd(py.add(i)) };
            unsafe { dot2_step(&mut p0, &mut c0, a0, b0) };
            i += 8;
        }
        let t = _mm512_add_pd(p0, p1);
        let z = _mm512_sub_pd(t, p0);
        let e = _mm512_add_pd(_mm512_sub_pd(p0, _mm512_sub_pd(t, z)), _mm512_sub_pd(p1, z));
        p0 = t;
        c0 = _mm512_add_pd(c0, _mm512_add_pd(e, c1));
    } else {
        let a0 = unsafe { _mm512_loadu_pd(px) };
        let b0 = unsafe { _mm512_loadu_pd(py) };
        unsafe { dot2_step(&mut p0, &mut c0, a0, b0) };
        i = 8;
    }

    let acc = unsafe { reduce_m512_sum2(p0, c0) };
    let mut sum = acc.raw_sum();
    let mut comp = acc.raw_comp();
    // The tail is the previous scalar product. A vector fold of these lanes was slower.
    while i < n {
        let a = unsafe { *px.add(i) };
        let b = unsafe { *py.add(i) };
        let h = a * b;
        let r = a.mul_add(b, -h);
        let (t, q) = two_sum(sum, h);
        sum = t;
        comp += q + r;
        i += 1;
    }
    finish_dot(sum, comp, x, y)
}

#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
#[target_feature(enable = "neon")]
unsafe fn sum2_neon(values: &[f64]) -> Sum2 {
    use core::arch::aarch64::{
        float64x2_t, vaddq_f64, vdupq_n_f64, vld1q_f64, vst1q_f64, vsubq_f64,
    };

    #[inline]
    #[target_feature(enable = "neon")]
    unsafe fn two_sum_step(s: &mut float64x2_t, c: &mut float64x2_t, x: float64x2_t) {
        let t = vaddq_f64(*s, x);
        let z = vsubq_f64(t, *s);
        let e = vaddq_f64(vsubq_f64(*s, vsubq_f64(t, z)), vsubq_f64(x, z));
        *c = vaddq_f64(*c, e);
        *s = t;
    }

    #[inline]
    #[target_feature(enable = "neon")]
    unsafe fn merge_vec(
        s0: &mut float64x2_t,
        c0: &mut float64x2_t,
        s1: float64x2_t,
        c1: float64x2_t,
    ) {
        let t = vaddq_f64(*s0, s1);
        let z = vsubq_f64(t, *s0);
        let e = vaddq_f64(vsubq_f64(*s0, vsubq_f64(t, z)), vsubq_f64(s1, z));
        *c0 = vaddq_f64(*c0, vaddq_f64(e, c1));
        *s0 = t;
    }

    let n = values.len();
    let ptr = values.as_ptr();
    let mut s = [vdupq_n_f64(0.0); 4];
    let mut c = [vdupq_n_f64(0.0); 4];
    let mut i = 0usize;

    if n >= 16 {
        let mut s_hi = [vdupq_n_f64(0.0); 4];
        let mut c_hi = [vdupq_n_f64(0.0); 4];
        while i + 16 <= n {
            for k in 0..4 {
                let x_lo = unsafe { vld1q_f64(ptr.add(i + 2 * k)) };
                let x_hi = unsafe { vld1q_f64(ptr.add(i + 8 + 2 * k)) };
                unsafe {
                    two_sum_step(&mut s[k], &mut c[k], x_lo);
                    two_sum_step(&mut s_hi[k], &mut c_hi[k], x_hi);
                }
            }
            i += 16;
        }
        if i + 8 <= n {
            for k in 0..4 {
                let x_lo = unsafe { vld1q_f64(ptr.add(i + 2 * k)) };
                unsafe { two_sum_step(&mut s[k], &mut c[k], x_lo) };
            }
            i += 8;
        }
        for k in 0..4 {
            unsafe { merge_vec(&mut s[k], &mut c[k], s_hi[k], c_hi[k]) };
        }
    } else {
        for k in 0..4 {
            let x_lo = unsafe { vld1q_f64(ptr.add(2 * k)) };
            unsafe { two_sum_step(&mut s[k], &mut c[k], x_lo) };
        }
        i = 8;
    }

    let (s2, c2, s3, c3) = (s[2], c[2], s[3], c[3]);
    unsafe {
        merge_vec(&mut s[0], &mut c[0], s2, c2);
        merge_vec(&mut s[1], &mut c[1], s3, c3);
        let (s1, c1) = (s[1], c[1]);
        merge_vec(&mut s[0], &mut c[0], s1, c1);
    }
    let mut sa = [0.0_f64; 2];
    let mut ca = [0.0_f64; 2];
    unsafe {
        vst1q_f64(sa.as_mut_ptr(), s[0]);
        vst1q_f64(ca.as_mut_ptr(), c[0]);
    }
    let mut acc = Sum2::from_parts(sa[0], ca[0]);
    acc.join(Sum2::from_parts(sa[1], ca[1]));
    while i < n {
        acc.step(unsafe { *ptr.add(i) });
        i += 1;
    }
    acc
}

#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
#[target_feature(enable = "neon")]
unsafe fn dot2_neon(x: &[f64], y: &[f64]) -> f64 {
    use core::arch::aarch64::{
        float64x2_t, vaddq_f64, vdupq_n_f64, vfmaq_f64, vld1q_f64, vmulq_f64, vnegq_f64, vst1q_f64,
        vsubq_f64,
    };

    #[inline]
    #[target_feature(enable = "neon")]
    unsafe fn dot2_step(p: &mut float64x2_t, c: &mut float64x2_t, a: float64x2_t, b: float64x2_t) {
        let h = vmulq_f64(a, b);
        let r = vfmaq_f64(vnegq_f64(h), a, b);
        let t = vaddq_f64(*p, h);
        let z = vsubq_f64(t, *p);
        let q = vaddq_f64(vsubq_f64(*p, vsubq_f64(t, z)), vsubq_f64(h, z));
        *c = vaddq_f64(*c, vaddq_f64(q, r));
        *p = t;
    }

    #[inline]
    #[target_feature(enable = "neon")]
    unsafe fn merge_vec(
        p0: &mut float64x2_t,
        c0: &mut float64x2_t,
        p1: float64x2_t,
        c1: float64x2_t,
    ) {
        let t = vaddq_f64(*p0, p1);
        let z = vsubq_f64(t, *p0);
        let e = vaddq_f64(vsubq_f64(*p0, vsubq_f64(t, z)), vsubq_f64(p1, z));
        *c0 = vaddq_f64(*c0, vaddq_f64(e, c1));
        *p0 = t;
    }

    let n = x.len();
    let px = x.as_ptr();
    let py = y.as_ptr();
    let mut p = [vdupq_n_f64(0.0); 4];
    let mut c = [vdupq_n_f64(0.0); 4];
    let mut i = 0usize;

    if n >= 16 {
        let mut p_hi = [vdupq_n_f64(0.0); 4];
        let mut c_hi = [vdupq_n_f64(0.0); 4];
        while i + 16 <= n {
            for k in 0..4 {
                let a_lo = unsafe { vld1q_f64(px.add(i + 2 * k)) };
                let b_lo = unsafe { vld1q_f64(py.add(i + 2 * k)) };
                let a_hi = unsafe { vld1q_f64(px.add(i + 8 + 2 * k)) };
                let b_hi = unsafe { vld1q_f64(py.add(i + 8 + 2 * k)) };
                unsafe {
                    dot2_step(&mut p[k], &mut c[k], a_lo, b_lo);
                    dot2_step(&mut p_hi[k], &mut c_hi[k], a_hi, b_hi);
                }
            }
            i += 16;
        }
        if i + 8 <= n {
            for k in 0..4 {
                let a_lo = unsafe { vld1q_f64(px.add(i + 2 * k)) };
                let b_lo = unsafe { vld1q_f64(py.add(i + 2 * k)) };
                unsafe { dot2_step(&mut p[k], &mut c[k], a_lo, b_lo) };
            }
            i += 8;
        }
        for k in 0..4 {
            unsafe { merge_vec(&mut p[k], &mut c[k], p_hi[k], c_hi[k]) };
        }
    } else {
        for k in 0..4 {
            let a_lo = unsafe { vld1q_f64(px.add(2 * k)) };
            let b_lo = unsafe { vld1q_f64(py.add(2 * k)) };
            unsafe { dot2_step(&mut p[k], &mut c[k], a_lo, b_lo) };
        }
        i = 8;
    }

    let (p2, c2, p3, c3) = (p[2], c[2], p[3], c[3]);
    unsafe {
        merge_vec(&mut p[0], &mut c[0], p2, c2);
        merge_vec(&mut p[1], &mut c[1], p3, c3);
        let (p1, c1) = (p[1], c[1]);
        merge_vec(&mut p[0], &mut c[0], p1, c1);
    }
    let mut pa = [0.0_f64; 2];
    let mut ca = [0.0_f64; 2];
    unsafe {
        vst1q_f64(pa.as_mut_ptr(), p[0]);
        vst1q_f64(ca.as_mut_ptr(), c[0]);
    }
    let mut acc = Sum2::from_parts(pa[0], ca[0]);
    acc.join(Sum2::from_parts(pa[1], ca[1]));
    while i < n {
        acc.step_prod(unsafe { *px.add(i) }, unsafe { *py.add(i) });
        i += 1;
    }
    finish_dot(acc.sum, acc.comp, x, y)
}

// ============================================================================
// Arbitrary K-fold compensated summation and dot product (SumK / DotK)
// ============================================================================

/// Ogita--Rump--Oishi `SumK` (Algorithm 4.8): \(K\)-fold precision compensated
/// summation by applying \(K - 1\) VecSum error-free passes.
///
/// For `k <= 1` falls back to plain sum; for `k == 2` uses SIMD [`sum2`];
/// for `k >= 3` achieves effective precision \(K \times 53\) bits, surviving
/// extreme cancellation up to condition number \(\sim 10^{16(K-1)}\).
pub fn sum_k(values: &[f64], k: usize) -> f64 {
    if values.is_empty() {
        return 0.0;
    }
    if k <= 1 {
        return sum_plain(values);
    }
    if k == 2 {
        return sum2(values);
    }
    let mut work = values.to_vec();
    for _ in 1..k {
        for i in 1..work.len() {
            let (s, e) = two_sum(work[i], work[i - 1]);
            work[i] = s;
            work[i - 1] = e;
        }
    }
    let mut total = work[0];
    for &x in &work[1..] {
        total += x;
    }
    if total.is_finite() {
        total
    } else {
        number_or(repro_sum(values), sum_plain(values))
    }
}

/// Ogita--Rump--Oishi `DotK` (Algorithm 5.10): \(K\)-fold precision compensated
/// dot product (`k == 2` dispatches to SIMD [`dot2`]).
pub fn dot_k(x: &[f64], y: &[f64], k: usize) -> f64 {
    assert_eq!(x.len(), y.len(), "dot_k: slice lengths differ");
    if x.is_empty() {
        return 0.0;
    }
    if k <= 1 {
        return dot_plain(x, y);
    }
    if k == 2 {
        return dot2(x, y);
    }
    let mut terms = Vec::with_capacity(2 * x.len());
    for (&a, &b) in x.iter().zip(y.iter()) {
        let (p, e) = two_prod_fma(a, b);
        terms.push(p);
        terms.push(e);
    }
    let total = sum_k(&terms, k);
    if total.is_finite() {
        total
    } else {
        number_or(repro_dot(x, y), dot_plain(x, y))
    }
}

// ============================================================================
// Compensated dense GEMV / GEMM and sparse CSR residual
// ============================================================================

/// Fewer entries do not repay the wake of the threads on every CPU.
const SHARED_GEMV: usize = 1 << 22;

/// [`gemv_dot2`] with [`dot2_fetching`], or false without a result where that does not pay.
///
/// It pays when only the rows come from beyond the second cache, and the vector stays in it.
/// With a matrix of the size of that cache, 2 MiB, a Xeon of model 143 took 3 to 5% longer.
/// It stays out of line: inlined, Rust 1.89 spilled registers in the loop for short rows.
#[inline(never)]
fn gemv_fetching(a: &[f64], m: usize, k: usize, x: &[f64], out: &mut [f64]) -> bool {
    #[cfg(all(feature = "std", target_arch = "x86_64"))]
    if isa_flags().avx512f {
        let l2 = crate::hwtopo::HardwareTopology::detect_core().l2_bytes;
        if 8 * a.len() >= 2 * l2 && 8 * k <= l2 / 2 {
            let rows = |at: usize, out: &mut [f64]| {
                for (a, out) in a[at * k..].chunks_exact(k).zip(out) {
                    *out = dot2_fetching(a, x);
                }
            };
            if a.len() >= SHARED_GEMV {
                for_parts(out, 1, dot2_ns(m, k), rows);
            } else {
                rows(0, out);
            }
            return true;
        }
    }
    let _ = (a, m, k, x, out);
    false
}

/// Compensated row-major dense matrix-vector product `y = A * x` via SIMD [`dot2`].
///
/// `a` has shape `m x k` (row-major), `x` has length `k`, `out` has length `m`. Threads of the
/// pool share the rows of a large matrix.
pub fn gemv_dot2(a: &[f64], m: usize, k: usize, x: &[f64], out: &mut [f64]) {
    assert_eq!(a.len(), m * k, "gemv_dot2: a.len() != m * k");
    assert_eq!(x.len(), k, "gemv_dot2: x.len() != k");
    assert_eq!(out.len(), m, "gemv_dot2: out.len() != m");
    // Shorter rows gain little: on a Xeon of model 207, with arrays at fixed page offsets,
    // rows of 128 to 512 entries took at most 7% less time.
    if k >= 1024 && a.len() >= 1 << 16 && gemv_fetching(a, m, k, x, out) {
        return;
    }
    if a.len() >= SHARED_GEMV {
        return shared_rows_dot2(a, m, k, x, out);
    }
    for i in 0..m {
        out[i] = dot2(&a[i * k..(i + 1) * k], x);
    }
}

/// [`gemv_dot2`] on the pool, whose frame stays out of a short call.
#[cold]
#[inline(never)]
fn shared_rows_dot2(a: &[f64], m: usize, k: usize, x: &[f64], out: &mut [f64]) {
    for_parts(out, 1, dot2_ns(m, k), |at, out| {
        for (a, out) in a[at * k..].chunks_exact(k).zip(out) {
            *out = dot2(a, x);
        }
    });
}

#[cfg(all(feature = "std", target_arch = "x86_64"))]
#[target_feature(enable = "avx512f")]
unsafe fn axpy_sum2_avx512(s: &mut [f64], c: &mut [f64], col: &[f64], x_val: f64) {
    use core::arch::x86_64::{
        __mmask8, _mm512_add_pd, _mm512_fmsub_pd, _mm512_loadu_pd, _mm512_mask_storeu_pd,
        _mm512_maskz_loadu_pd, _mm512_mul_pd, _mm512_set1_pd, _mm512_storeu_pd, _mm512_sub_pd,
    };
    let n = s.len();
    let ps = s.as_mut_ptr();
    let pc = c.as_mut_ptr();
    let pa = col.as_ptr();
    let xv = _mm512_set1_pd(x_val);
    let mut i = 0usize;
    while i + 8 <= n {
        unsafe {
            let av = _mm512_loadu_pd(pa.add(i));
            let sv = _mm512_loadu_pd(ps.add(i));
            let cv = _mm512_loadu_pd(pc.add(i));
            let h = _mm512_mul_pd(av, xv);
            let r = _mm512_fmsub_pd(av, xv, h);
            let t = _mm512_add_pd(sv, h);
            let z = _mm512_sub_pd(t, sv);
            let q = _mm512_add_pd(_mm512_sub_pd(sv, _mm512_sub_pd(t, z)), _mm512_sub_pd(h, z));
            _mm512_storeu_pd(ps.add(i), t);
            _mm512_storeu_pd(pc.add(i), _mm512_add_pd(cv, _mm512_add_pd(q, r)));
        }
        i += 8;
    }
    if i < n {
        // The last `n - i < 8` rows in one masked step.
        let rows: __mmask8 = (1 << (n - i)) - 1;
        unsafe {
            let av = _mm512_maskz_loadu_pd(rows, pa.add(i));
            let sv = _mm512_maskz_loadu_pd(rows, ps.add(i));
            let cv = _mm512_maskz_loadu_pd(rows, pc.add(i));
            let h = _mm512_mul_pd(av, xv);
            let r = _mm512_fmsub_pd(av, xv, h);
            let t = _mm512_add_pd(sv, h);
            let z = _mm512_sub_pd(t, sv);
            let q = _mm512_add_pd(_mm512_sub_pd(sv, _mm512_sub_pd(t, z)), _mm512_sub_pd(h, z));
            _mm512_mask_storeu_pd(ps.add(i), rows, t);
            _mm512_mask_storeu_pd(pc.add(i), rows, _mm512_add_pd(cv, _mm512_add_pd(q, r)));
        }
    }
}

#[cfg(all(feature = "std", target_arch = "x86_64"))]
#[target_feature(enable = "avx2,fma")]
unsafe fn axpy_sum2_avx2_fma(s: &mut [f64], c: &mut [f64], col: &[f64], x_val: f64) {
    use core::arch::x86_64::{
        _mm256_add_pd, _mm256_fmsub_pd, _mm256_loadu_pd, _mm256_mul_pd, _mm256_set1_pd,
        _mm256_storeu_pd, _mm256_sub_pd,
    };
    let n = s.len();
    let ps = s.as_mut_ptr();
    let pc = c.as_mut_ptr();
    let pa = col.as_ptr();
    let xv = _mm256_set1_pd(x_val);
    let mut i = 0usize;
    while i + 4 <= n {
        unsafe {
            let av = _mm256_loadu_pd(pa.add(i));
            let sv = _mm256_loadu_pd(ps.add(i));
            let cv = _mm256_loadu_pd(pc.add(i));
            let h = _mm256_mul_pd(av, xv);
            let r = _mm256_fmsub_pd(av, xv, h);
            let t = _mm256_add_pd(sv, h);
            let z = _mm256_sub_pd(t, sv);
            let q = _mm256_add_pd(_mm256_sub_pd(sv, _mm256_sub_pd(t, z)), _mm256_sub_pd(h, z));
            _mm256_storeu_pd(ps.add(i), t);
            _mm256_storeu_pd(pc.add(i), _mm256_add_pd(cv, _mm256_add_pd(q, r)));
        }
        i += 4;
    }
    while i < n {
        let a = col[i];
        let h = a * x_val;
        let r = a.mul_add(x_val, -h);
        let (t, q) = two_sum(s[i], h);
        s[i] = t;
        c[i] += q + r;
        i += 1;
    }
}

#[cfg(all(feature = "std", target_arch = "x86_64", not(target_feature = "fma")))]
#[target_feature(enable = "fma")]
unsafe fn axpy_sum2_scalar_fma(s: &mut [f64], c: &mut [f64], col: &[f64], x_val: f64) {
    for ((si, ci), &ai) in s.iter_mut().zip(c.iter_mut()).zip(col.iter()) {
        let h = ai * x_val;
        let r = ai.mul_add(x_val, -h);
        let (t, q) = two_sum(*si, h);
        *si = t;
        *ci += q + r;
    }
}

#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
#[target_feature(enable = "neon")]
unsafe fn axpy_sum2_neon(s: &mut [f64], c: &mut [f64], col: &[f64], x_val: f64) {
    use core::arch::aarch64::{
        vaddq_f64, vdupq_n_f64, vfmaq_f64, vgetq_lane_f64, vld1q_f64, vmulq_f64, vnegq_f64,
        vst1q_f64, vsubq_f64,
    };
    let n = s.len();
    let ps = s.as_mut_ptr();
    let pc = c.as_mut_ptr();
    let pa = col.as_ptr();
    let xv = vdupq_n_f64(x_val);
    let mut i = 0usize;
    while i + 2 <= n {
        unsafe {
            let av = vld1q_f64(pa.add(i));
            let sv = vld1q_f64(ps.add(i));
            let cv = vld1q_f64(pc.add(i));
            let h = vmulq_f64(av, xv);
            let r = vfmaq_f64(vnegq_f64(h), av, xv);
            let t = vaddq_f64(sv, h);
            let z = vsubq_f64(t, sv);
            let q = vaddq_f64(vsubq_f64(sv, vsubq_f64(t, z)), vsubq_f64(h, z));
            vst1q_f64(ps.add(i), t);
            vst1q_f64(pc.add(i), vaddq_f64(cv, vaddq_f64(q, r)));
        }
        i += 2;
    }
    if i < n {
        let a = col[i];
        let h = a * x_val;
        let r = vgetq_lane_f64(vfmaq_f64(vnegq_f64(vdupq_n_f64(h)), vdupq_n_f64(a), xv), 0);
        let (t, q) = two_sum(s[i], h);
        s[i] = t;
        c[i] += q + r;
    }
}

#[cfg(any(test, not(all(target_arch = "aarch64", target_feature = "neon"))))]
#[inline]
fn axpy_sum2_scalar(s: &mut [f64], c: &mut [f64], col: &[f64], x_val: f64) {
    for ((si, ci), &ai) in s.iter_mut().zip(c.iter_mut()).zip(col.iter()) {
        let (h, r) = two_prod_fma(ai, x_val);
        let (t, q) = two_sum(*si, h);
        *si = t;
        *ci += q + r;
    }
}

#[cfg(all(feature = "std", target_arch = "x86_64"))]
#[target_feature(enable = "avx512f")]
unsafe fn axpy_sum2_4_avx512(
    s: [&mut [f64]; 4],
    c: [&mut [f64]; 4],
    col: &[f64],
    scales: [f64; 4],
) {
    use core::arch::x86_64::{
        __mmask8, _mm512_add_pd, _mm512_fmsub_pd, _mm512_loadu_pd, _mm512_mask_storeu_pd,
        _mm512_maskz_loadu_pd, _mm512_mul_pd, _mm512_set1_pd, _mm512_storeu_pd, _mm512_sub_pd,
    };
    let n = col.len();
    let pa = col.as_ptr();
    let [s0, s1, s2, s3] = s;
    let [c0, c1, c2, c3] = c;
    let ps = [
        s0.as_mut_ptr(),
        s1.as_mut_ptr(),
        s2.as_mut_ptr(),
        s3.as_mut_ptr(),
    ];
    let pc = [
        c0.as_mut_ptr(),
        c1.as_mut_ptr(),
        c2.as_mut_ptr(),
        c3.as_mut_ptr(),
    ];
    let xv = [
        _mm512_set1_pd(scales[0]),
        _mm512_set1_pd(scales[1]),
        _mm512_set1_pd(scales[2]),
        _mm512_set1_pd(scales[3]),
    ];
    let mut i = 0usize;
    while i + 8 <= n {
        unsafe {
            let av = _mm512_loadu_pd(pa.add(i));
            for r in 0..4 {
                let sv = _mm512_loadu_pd(ps[r].add(i));
                let cv = _mm512_loadu_pd(pc[r].add(i));
                let h = _mm512_mul_pd(av, xv[r]);
                let err = _mm512_fmsub_pd(av, xv[r], h);
                let t = _mm512_add_pd(sv, h);
                let z = _mm512_sub_pd(t, sv);
                let q = _mm512_add_pd(_mm512_sub_pd(sv, _mm512_sub_pd(t, z)), _mm512_sub_pd(h, z));
                _mm512_storeu_pd(ps[r].add(i), t);
                _mm512_storeu_pd(pc[r].add(i), _mm512_add_pd(cv, _mm512_add_pd(q, err)));
            }
        }
        i += 8;
    }
    if i < n {
        let rows: __mmask8 = (1 << (n - i)) - 1;
        unsafe {
            let av = _mm512_maskz_loadu_pd(rows, pa.add(i));
            for r in 0..4 {
                let sv = _mm512_maskz_loadu_pd(rows, ps[r].add(i));
                let cv = _mm512_maskz_loadu_pd(rows, pc[r].add(i));
                let h = _mm512_mul_pd(av, xv[r]);
                let err = _mm512_fmsub_pd(av, xv[r], h);
                let t = _mm512_add_pd(sv, h);
                let z = _mm512_sub_pd(t, sv);
                let q = _mm512_add_pd(_mm512_sub_pd(sv, _mm512_sub_pd(t, z)), _mm512_sub_pd(h, z));
                _mm512_mask_storeu_pd(ps[r].add(i), rows, t);
                _mm512_mask_storeu_pd(pc[r].add(i), rows, _mm512_add_pd(cv, _mm512_add_pd(q, err)));
            }
        }
    }
}

#[cfg(all(feature = "std", target_arch = "x86_64"))]
#[target_feature(enable = "avx2,fma")]
unsafe fn axpy_sum2_4_avx2_fma(
    s: [&mut [f64]; 4],
    c: [&mut [f64]; 4],
    col: &[f64],
    scales: [f64; 4],
) {
    use core::arch::x86_64::{
        _mm256_add_pd, _mm256_fmsub_pd, _mm256_loadu_pd, _mm256_mul_pd, _mm256_set1_pd,
        _mm256_storeu_pd, _mm256_sub_pd,
    };
    let n = col.len();
    let pa = col.as_ptr();
    let [s0, s1, s2, s3] = s;
    let [c0, c1, c2, c3] = c;
    let ps = [
        s0.as_mut_ptr(),
        s1.as_mut_ptr(),
        s2.as_mut_ptr(),
        s3.as_mut_ptr(),
    ];
    let pc = [
        c0.as_mut_ptr(),
        c1.as_mut_ptr(),
        c2.as_mut_ptr(),
        c3.as_mut_ptr(),
    ];
    let xv = [
        _mm256_set1_pd(scales[0]),
        _mm256_set1_pd(scales[1]),
        _mm256_set1_pd(scales[2]),
        _mm256_set1_pd(scales[3]),
    ];
    let mut i = 0usize;
    while i + 4 <= n {
        unsafe {
            let av = _mm256_loadu_pd(pa.add(i));
            for r in 0..4 {
                let sv = _mm256_loadu_pd(ps[r].add(i));
                let cv = _mm256_loadu_pd(pc[r].add(i));
                let h = _mm256_mul_pd(av, xv[r]);
                let err = _mm256_fmsub_pd(av, xv[r], h);
                let t = _mm256_add_pd(sv, h);
                let z = _mm256_sub_pd(t, sv);
                let q = _mm256_add_pd(_mm256_sub_pd(sv, _mm256_sub_pd(t, z)), _mm256_sub_pd(h, z));
                _mm256_storeu_pd(ps[r].add(i), t);
                _mm256_storeu_pd(pc[r].add(i), _mm256_add_pd(cv, _mm256_add_pd(q, err)));
            }
        }
        i += 4;
    }
    while i < n {
        let a = col[i];
        for r in 0..4 {
            unsafe {
                let si = *ps[r].add(i);
                let h = a * scales[r];
                let err = a.mul_add(scales[r], -h);
                let (t, q) = two_sum(si, h);
                *ps[r].add(i) = t;
                *pc[r].add(i) += q + err;
            }
        }
        i += 1;
    }
}

#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
#[target_feature(enable = "neon")]
unsafe fn axpy_sum2_4_neon(s: [&mut [f64]; 4], c: [&mut [f64]; 4], col: &[f64], scales: [f64; 4]) {
    use core::arch::aarch64::{
        vaddq_f64, vdupq_n_f64, vfmaq_f64, vgetq_lane_f64, vld1q_f64, vmulq_f64, vnegq_f64,
        vst1q_f64, vsubq_f64,
    };
    let n = col.len();
    let pa = col.as_ptr();
    let [s0, s1, s2, s3] = s;
    let [c0, c1, c2, c3] = c;
    let ps = [
        s0.as_mut_ptr(),
        s1.as_mut_ptr(),
        s2.as_mut_ptr(),
        s3.as_mut_ptr(),
    ];
    let pc = [
        c0.as_mut_ptr(),
        c1.as_mut_ptr(),
        c2.as_mut_ptr(),
        c3.as_mut_ptr(),
    ];
    let xv = [
        vdupq_n_f64(scales[0]),
        vdupq_n_f64(scales[1]),
        vdupq_n_f64(scales[2]),
        vdupq_n_f64(scales[3]),
    ];
    let mut i = 0usize;
    while i + 2 <= n {
        unsafe {
            let av = vld1q_f64(pa.add(i));
            for r in 0..4 {
                let sv = vld1q_f64(ps[r].add(i));
                let cv = vld1q_f64(pc[r].add(i));
                let h = vmulq_f64(av, xv[r]);
                let err = vfmaq_f64(vnegq_f64(h), av, xv[r]);
                let t = vaddq_f64(sv, h);
                let z = vsubq_f64(t, sv);
                let q = vaddq_f64(vsubq_f64(sv, vsubq_f64(t, z)), vsubq_f64(h, z));
                vst1q_f64(ps[r].add(i), t);
                vst1q_f64(pc[r].add(i), vaddq_f64(cv, vaddq_f64(q, err)));
            }
        }
        i += 2;
    }
    if i < n {
        let a = col[i];
        let av = vdupq_n_f64(a);
        for r in 0..4 {
            unsafe {
                let si = *ps[r].add(i);
                let h = a * scales[r];
                let err = vgetq_lane_f64(vfmaq_f64(vnegq_f64(vdupq_n_f64(h)), av, xv[r]), 0);
                let (t, q) = two_sum(si, h);
                *ps[r].add(i) = t;
                *pc[r].add(i) += q + err;
            }
        }
    }
}

/// Compensated 4-RHS AXPY `(s[r], c[r]) += col * scales[r]`, loading `col` once.
///
/// Bit-identical per column to four calls to [`add_scaled_sum2`].
pub(crate) fn add_scaled_sum2_4(
    s: [&mut [f64]; 4],
    c: [&mut [f64]; 4],
    col: &[f64],
    scales: [f64; 4],
) {
    let n = col.len();
    for r in 0..4 {
        assert_eq!(
            s[r].len(),
            n,
            "add_scaled_sum2_4: s[{r}].len() != col.len()"
        );
        assert_eq!(
            c[r].len(),
            n,
            "add_scaled_sum2_4: c[{r}].len() != col.len()"
        );
    }
    if n == 0 {
        return;
    }
    #[cfg(all(feature = "std", target_arch = "x86_64"))]
    {
        if std::is_x86_feature_detected!("avx512f") {
            unsafe { axpy_sum2_4_avx512(s, c, col, scales) };
            return;
        }
        if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
            unsafe { axpy_sum2_4_avx2_fma(s, c, col, scales) };
            return;
        }
    }
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    {
        unsafe { axpy_sum2_4_neon(s, c, col, scales) };
    }
    #[cfg(not(all(target_arch = "aarch64", target_feature = "neon")))]
    {
        let [s0, s1, s2, s3] = s;
        let [c0, c1, c2, c3] = c;
        add_scaled_sum2(s0, c0, col, scales[0]);
        add_scaled_sum2(s1, c1, col, scales[1]);
        add_scaled_sum2(s2, c2, col, scales[2]);
        add_scaled_sum2(s3, c3, col, scales[3]);
    }
}

#[cfg(all(feature = "std", target_arch = "x86_64"))]
#[target_feature(enable = "avx512f")]
unsafe fn add_slice_sum2_avx512(s: &mut [f64], c: &mut [f64], a: &[f64]) {
    use core::arch::x86_64::{
        __mmask8, _mm512_add_pd, _mm512_loadu_pd, _mm512_mask_storeu_pd, _mm512_maskz_loadu_pd,
        _mm512_storeu_pd, _mm512_sub_pd,
    };
    let n = s.len();
    let ps = s.as_mut_ptr();
    let pc = c.as_mut_ptr();
    let pa = a.as_ptr();
    let mut i = 0usize;
    while i + 8 <= n {
        unsafe {
            let av = _mm512_loadu_pd(pa.add(i));
            let sv = _mm512_loadu_pd(ps.add(i));
            let cv = _mm512_loadu_pd(pc.add(i));
            let t = _mm512_add_pd(sv, av);
            let z = _mm512_sub_pd(t, sv);
            let e = _mm512_add_pd(_mm512_sub_pd(sv, _mm512_sub_pd(t, z)), _mm512_sub_pd(av, z));
            _mm512_storeu_pd(ps.add(i), t);
            _mm512_storeu_pd(pc.add(i), _mm512_add_pd(cv, e));
        }
        i += 8;
    }
    if i < n {
        let rows: __mmask8 = (1 << (n - i)) - 1;
        unsafe {
            let av = _mm512_maskz_loadu_pd(rows, pa.add(i));
            let sv = _mm512_maskz_loadu_pd(rows, ps.add(i));
            let cv = _mm512_maskz_loadu_pd(rows, pc.add(i));
            let t = _mm512_add_pd(sv, av);
            let z = _mm512_sub_pd(t, sv);
            let e = _mm512_add_pd(_mm512_sub_pd(sv, _mm512_sub_pd(t, z)), _mm512_sub_pd(av, z));
            _mm512_mask_storeu_pd(ps.add(i), rows, t);
            _mm512_mask_storeu_pd(pc.add(i), rows, _mm512_add_pd(cv, e));
        }
    }
}

#[cfg(all(feature = "std", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
unsafe fn add_slice_sum2_avx2(s: &mut [f64], c: &mut [f64], a: &[f64]) {
    use core::arch::x86_64::{_mm256_add_pd, _mm256_loadu_pd, _mm256_storeu_pd, _mm256_sub_pd};
    let n = s.len();
    let ps = s.as_mut_ptr();
    let pc = c.as_mut_ptr();
    let pa = a.as_ptr();
    let mut i = 0usize;
    while i + 4 <= n {
        unsafe {
            let av = _mm256_loadu_pd(pa.add(i));
            let sv = _mm256_loadu_pd(ps.add(i));
            let cv = _mm256_loadu_pd(pc.add(i));
            let t = _mm256_add_pd(sv, av);
            let z = _mm256_sub_pd(t, sv);
            let e = _mm256_add_pd(_mm256_sub_pd(sv, _mm256_sub_pd(t, z)), _mm256_sub_pd(av, z));
            _mm256_storeu_pd(ps.add(i), t);
            _mm256_storeu_pd(pc.add(i), _mm256_add_pd(cv, e));
        }
        i += 4;
    }
    while i < n {
        let (t, e) = two_sum(s[i], a[i]);
        s[i] = t;
        c[i] += e;
        i += 1;
    }
}

#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
#[target_feature(enable = "neon")]
unsafe fn add_slice_sum2_neon(s: &mut [f64], c: &mut [f64], a: &[f64]) {
    use core::arch::aarch64::{vaddq_f64, vld1q_f64, vst1q_f64, vsubq_f64};
    let n = s.len();
    let ps = s.as_mut_ptr();
    let pc = c.as_mut_ptr();
    let pa = a.as_ptr();
    let mut i = 0usize;
    while i + 2 <= n {
        unsafe {
            let av = vld1q_f64(pa.add(i));
            let sv = vld1q_f64(ps.add(i));
            let cv = vld1q_f64(pc.add(i));
            let t = vaddq_f64(sv, av);
            let z = vsubq_f64(t, sv);
            let e = vaddq_f64(vsubq_f64(sv, vsubq_f64(t, z)), vsubq_f64(av, z));
            vst1q_f64(ps.add(i), t);
            vst1q_f64(pc.add(i), vaddq_f64(cv, e));
        }
        i += 2;
    }
    if i < n {
        let (t, e) = two_sum(s[i], a[i]);
        s[i] = t;
        c[i] += e;
    }
}

/// Vectorized compensated slice addition `(s[i], c[i]) += a[i]` via Knuth's [`two_sum`].
///
/// Produces identical IEEE-754 bits on every CPU and SIMD width, with zero heap allocation.
pub fn add_slice_sum2(s: &mut [f64], c: &mut [f64], a: &[f64]) {
    assert_eq!(s.len(), c.len(), "add_slice_sum2: s.len() != c.len()");
    assert_eq!(s.len(), a.len(), "add_slice_sum2: s.len() != a.len()");
    if s.is_empty() {
        return;
    }
    #[cfg(all(feature = "std", target_arch = "x86_64"))]
    {
        if std::is_x86_feature_detected!("avx512f") {
            unsafe { add_slice_sum2_avx512(s, c, a) };
            return;
        }
        if std::is_x86_feature_detected!("avx2") {
            unsafe { add_slice_sum2_avx2(s, c, a) };
            return;
        }
    }
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    {
        unsafe { add_slice_sum2_neon(s, c, a) };
    }
    #[cfg(not(all(target_arch = "aarch64", target_feature = "neon")))]
    for ((si, ci), &ai) in s.iter_mut().zip(c.iter_mut()).zip(a.iter()) {
        let (t, e) = two_sum(*si, ai);
        *si = t;
        *ci += e;
    }
}

/// Vectorized compensated AXPY `(s[i], c[i]) += a[i] * scale` via [`two_prod_fma`] + [`two_sum`].
///
/// Every index executes the exact operations of [`Sum2::add_prod`], producing identical
/// IEEE-754 bits across AVX-512F, AVX2+FMA, AArch64 NEON, Wasm simd128, and scalar.
pub fn add_scaled_sum2(s: &mut [f64], c: &mut [f64], a: &[f64], scale: f64) {
    assert_eq!(s.len(), c.len(), "add_scaled_sum2: s.len() != c.len()");
    assert_eq!(s.len(), a.len(), "add_scaled_sum2: s.len() != a.len()");
    if s.is_empty() {
        return;
    }
    #[cfg(all(feature = "std", target_arch = "x86_64"))]
    {
        if std::is_x86_feature_detected!("avx512f") {
            unsafe { axpy_sum2_avx512(s, c, a, scale) };
            return;
        }
        if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
            unsafe { axpy_sum2_avx2_fma(s, c, a, scale) };
            return;
        }
        #[cfg(not(target_feature = "fma"))]
        if std::is_x86_feature_detected!("fma") {
            unsafe { axpy_sum2_scalar_fma(s, c, a, scale) };
            return;
        }
    }
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    {
        unsafe { axpy_sum2_neon(s, c, a, scale) };
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    if s.len() >= 2 && crate::wasm_select::on(crate::wasm_select::GEMV) {
        unsafe { crate::simd_wasm::axpy_sum2_simd128(s, c, a, scale) };
        return;
    }
    #[cfg(not(all(target_arch = "aarch64", target_feature = "neon")))]
    axpy_sum2_scalar(s, c, a, scale);
}

/// `(s, c) += sum_t a_t * x[t]` with the columns `a_t = a[t * lda..][..s.len()]`, first to last.
///
/// Every row runs the operations of [`Sum2::add_prod`] on its pair `(s[i], c[i])`, so its bits
/// depend neither on the vector length nor on the other rows.
pub fn gemv_sum2_colmajor(s: &mut [f64], c: &mut [f64], a: &[f64], lda: usize, x: &[f64]) {
    let rows = s.len();
    assert_eq!(c.len(), rows, "gemv_sum2_colmajor: c.len() != s.len()");
    if rows == 0 || x.is_empty() {
        return;
    }
    assert!(lda >= rows, "gemv_sum2_colmajor: lda < rows");
    let needed = (x.len() - 1) * lda + rows;
    assert!(a.len() >= needed, "gemv_sum2_colmajor: a slice too short");
    let columns = x
        .iter()
        .enumerate()
        .map(|(t, &xt)| (&a[t * lda..t * lda + rows], xt));
    #[cfg(all(feature = "std", target_arch = "x86_64"))]
    {
        if std::is_x86_feature_detected!("avx512f") {
            for (col, xt) in columns {
                // Safety: runtime check confirmed AVX-512F, and the three slices are equally long.
                unsafe { axpy_sum2_avx512(s, c, col, xt) };
            }
            return;
        }
        if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
            for (col, xt) in columns {
                // Safety: runtime check confirmed AVX2 + FMA, and the three slices are equally long.
                unsafe { axpy_sum2_avx2_fma(s, c, col, xt) };
            }
            return;
        }
        #[cfg(not(target_feature = "fma"))]
        if std::is_x86_feature_detected!("fma") {
            for (col, xt) in columns {
                // Safety: runtime check confirmed FMA.
                unsafe { axpy_sum2_scalar_fma(s, c, col, xt) };
            }
            return;
        }
    }
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    {
        for (col, xt) in columns {
            unsafe { axpy_sum2_neon(s, c, col, xt) };
        }
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    if rows >= 2 && crate::wasm_select::on(crate::wasm_select::GEMV) {
        for (col, xt) in columns {
            // Safety: this module is compiled with simd128, and the three slices are equally long.
            unsafe { crate::simd_wasm::axpy_sum2_simd128(s, c, col, xt) };
        }
        return;
    }
    #[cfg(not(all(target_arch = "aarch64", target_feature = "neon")))]
    for (col, xt) in columns {
        axpy_sum2_scalar(s, c, col, xt);
    }
}

/// Compensated row sums of a column-major `m x n_cols` matrix (`out[i] = sum_j A[i, j]`).
///
/// Accumulates contiguous columns via SIMD [`add_slice_sum2`] with zero heap allocation
/// and exact fallback on non-finite intermediate sums.
pub fn row_sums_colmajor(a_cm: &[f64], m: usize, lda: usize, n_cols: usize, out: &mut [f64]) {
    assert_eq!(out.len(), m, "row_sums_colmajor: out.len() != m");
    if m == 0 {
        return;
    }
    out.fill(0.0);
    if n_cols == 0 {
        return;
    }
    row_sums_add_colmajor(a_cm, m, lda, n_cols, out);
}

/// Adds compensated row sums of a column-major `m x n_cols` matrix into `out`:
/// `out[i] += sum_{j=0..n_cols} A[i, j]`.
///
/// Zero heap allocation, bitwise identical across ISAs.
pub fn row_sums_add_colmajor(a_cm: &[f64], m: usize, lda: usize, n_cols: usize, out: &mut [f64]) {
    assert_eq!(out.len(), m, "row_sums_add_colmajor: out.len() != m");
    if m == 0 || n_cols == 0 {
        return;
    }
    assert!(lda >= m, "row_sums_add_colmajor: lda < m");
    let needed = (n_cols - 1) * lda + m;
    assert!(
        a_cm.len() >= needed,
        "row_sums_add_colmajor: a_cm slice too short"
    );

    const MB: usize = 1024;
    let mut s_buf = [0.0_f64; MB];
    let mut c_buf = [0.0_f64; MB];

    let mut i0 = 0usize;
    while i0 < m {
        let len = (m - i0).min(MB);
        let s = &mut s_buf[..len];
        let c = &mut c_buf[..len];
        s.copy_from_slice(&out[i0..i0 + len]);
        c.fill(0.0);

        for j in 0..n_cols {
            let col = &a_cm[j * lda + i0..j * lda + i0 + len];
            add_slice_sum2(s, c, col);
        }

        let dst = &mut out[i0..i0 + len];
        let mut finite = true;
        for idx in 0..len {
            let v = s[idx] + c[idx];
            if v.is_finite() {
                dst[idx] = v;
            } else {
                finite = false;
            }
        }
        if !finite {
            for idx in 0..len {
                let v = s[idx] + c[idx];
                if !v.is_finite() {
                    let row = i0 + idx;
                    let init = dst[idx];
                    let terms =
                        core::iter::once(init).chain((0..n_cols).map(|j| a_cm[j * lda + row]));
                    let exact = exact_sum_of(terms.clone().map(|x| [x, 1.0, 1.0]));
                    dst[idx] = if exact.is_nan() {
                        running_nan(terms)
                    } else {
                        exact
                    };
                }
            }
        }
        i0 += len;
    }
}

/// Compensated column sums of a column-major `m x n_cols` matrix (`out[j] = sum_i A[i, j]`).
pub fn col_sums_colmajor(a_cm: &[f64], m: usize, lda: usize, n_cols: usize, out: &mut [f64]) {
    assert_eq!(out.len(), n_cols, "col_sums_colmajor: out.len() != n_cols");
    if n_cols == 0 {
        return;
    }
    if m == 0 {
        out.fill(0.0);
        return;
    }
    assert!(lda >= m, "col_sums_colmajor: lda < m");
    let needed = (n_cols - 1) * lda + m;
    assert!(
        a_cm.len() >= needed,
        "col_sums_colmajor: a_cm slice too short"
    );
    for (j, dst) in out.iter_mut().enumerate() {
        *dst = sum2(&a_cm[j * lda..j * lda + m]);
    }
}

/// Fast compensated column sums of a nonnegative column-major `m x n_cols` matrix
/// (`out[j] = sum_{i=0..m} A[i, j]`, all `A[i, j] >= 0`).
///
/// Uses upward Dekker compensation (`<= 2u` relative error across arbitrary nonnegative
/// magnitude spreads) with canonical 8-lane SIMD reduction (identical IEEE-754 bits on every CPU).
pub fn col_sums_nonneg_colmajor(
    a_cm: &[f64],
    m: usize,
    lda: usize,
    n_cols: usize,
    out: &mut [f64],
) {
    assert_eq!(
        out.len(),
        n_cols,
        "col_sums_nonneg_colmajor: out.len() != n_cols"
    );
    if n_cols == 0 {
        return;
    }
    if m == 0 {
        out.fill(0.0);
        return;
    }
    assert!(lda >= m, "col_sums_nonneg_colmajor: lda < m");
    let needed = (n_cols - 1) * lda + m;
    assert!(
        a_cm.len() >= needed,
        "col_sums_nonneg_colmajor: a_cm slice too short"
    );
    for (j, dst) in out.iter_mut().enumerate() {
        *dst = crate::lanes::batched::sum_nonneg(&a_cm[j * lda..j * lda + m]);
    }
}

/// Compensated column-major dense matrix-vector product `y = A * x`. Every output has the bits
/// of [`dot2_seq`] of its row of `A` and `x`.
///
/// `a_cm` has shape `m x k` stored column-major (`A[i, t]` at `a_cm[t * m + i]`),
/// `x` has length `k`, and `out` has length `m`.
pub fn gemv_dot2_colmajor(a_cm: &[f64], m: usize, k: usize, x: &[f64], out: &mut [f64]) {
    assert_eq!(a_cm.len(), m * k, "gemv_dot2_colmajor: a_cm.len() != m * k");
    assert_eq!(x.len(), k, "gemv_dot2_colmajor: x.len() != k");
    assert_eq!(out.len(), m, "gemv_dot2_colmajor: out.len() != m");
    in_default(|| columns_dot2(a_cm, x, [m, k, 1], out));
}

/// Column-major `A * B` with one running sum for each output, which takes the products in the order
/// of the columns of `A`. That is [`dot2_seq`] for each output.
fn columns_dot2(a_cm: &[f64], b_cm: &[f64], [m, k, n]: [usize; 3], out_cm: &mut [f64]) {
    /// Rows whose sums stay in the first cache.
    const ROWS: usize = 1024;

    if out_cm.is_empty() || k == 0 {
        out_cm.fill(0.0);
        return;
    }
    // By rows, these are the transposed matrices, and the outputs are those of `B^T A^T`.
    let like = (error_of_sum2(k), dot2_ns(out_cm.len(), k));
    if product_like(b_cm, a_cm, [n, k, m], like, out_cm) {
        return;
    }
    let b = b_cm.chunks_exact(k);
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    if m >= 2 && crate::wasm_select::on(crate::wasm_select::GEMV) {
        for (out, b) in out_cm.chunks_exact_mut(m).zip(b) {
            // Safety: this module is compiled with simd128, and the shapes match.
            unsafe { crate::simd_wasm::gemv_dot2_simd128(a_cm, m, b, out) };
        }
        return;
    }
    if m == 1 {
        for (out, b) in out_cm.iter_mut().zip(b) {
            *out = dot2_seq(a_cm, b);
        }
        return;
    }
    let [mut sum, mut comp] = [[0.0; ROWS]; 2];
    for (out, b) in out_cm.chunks_exact_mut(m).zip(b) {
        for (i, out) in out.chunks_mut(ROWS).enumerate() {
            if !out.iter().any(|x| x.is_nan()) {
                continue;
            }
            let (sum, comp) = (&mut sum[..out.len()], &mut comp[..out.len()]);
            sum.fill(0.0);
            comp.fill(0.0);
            gemv_sum2_colmajor(sum, comp, &a_cm[i * ROWS..], m, b);
            let mut finite = true;
            for ((out, sum), comp) in out.iter_mut().zip(sum).zip(comp) {
                *out = *sum + *comp;
                finite &= out.is_finite();
            }
            if !finite {
                settle_rows(out, &a_cm[i * ROWS..], m, b);
            }
        }
    }
}

/// Replaces the values that are not finite by the exact sums of their rows, as in
/// [`finish_dot`].
#[cold]
#[inline(never)]
pub(crate) fn settle_rows(values: &mut [f64], a: &[f64], lda: usize, x: &[f64]) {
    for (i, value) in values.iter_mut().enumerate() {
        if !value.is_finite() {
            let terms = x.iter().enumerate().map(|(t, &xt)| (a[t * lda + i], xt));
            let exact = exact_sum_of(terms.clone().map(|(a, x)| [a, x, 1.0]));
            *value = if exact.is_nan() {
                running_nan(terms.map(|(a, x)| a * x))
            } else {
                exact
            };
        }
    }
}

/// Expected nanoseconds for as many calls of [`dot2`] with `k` products.
fn dot2_ns(calls: usize, k: usize) -> f64 {
    calls as f64 * (3.0 + 0.3 * k as f64)
}

/// Compensated row-major dense matrix-matrix product `C = A * B`. Every output has the bits of
/// [`dot2`] of its row of `A` and its column of `B`.
///
/// Most outputs come from the kernel of the correctly rounded product, which takes less than half
/// of the operations. An output is the same in both algorithms if no number within the error bound of
/// [`dot2`] rounds to another one than the exact sum. The others get their [`dot2`], on a
/// transposed copy of `B`.
pub fn gemm_dot2(a: &[f64], b: &[f64], m: usize, k: usize, n: usize, out: &mut [f64]) {
    assert_eq!(a.len(), m * k, "gemm_dot2: a.len() != m * k");
    assert_eq!(b.len(), k * n, "gemm_dot2: b.len() != k * n");
    assert_eq!(out.len(), m * n, "gemm_dot2: out.len() != m * n");
    in_default(|| rows_dot2(a, b, [m, k, n], out));
}

/// Row-major `A * B` with a [`dot2`] for each output.
fn rows_dot2(a: &[f64], b: &[f64], [m, k, n]: [usize; 3], out: &mut [f64]) {
    if out.is_empty() {
        return;
    }
    let like = (error_of_sum2(levels_of_sum2(k)), dot2_ns(out.len(), k));
    if product_like(a, b, [m, k, n], like, out) {
        return;
    }
    let mut columns = vec![0.0; b.len()];
    for (t, row) in b.chunks_exact(n).enumerate() {
        for (j, x) in row.iter().enumerate() {
            columns[j * k + t] = *x;
        }
    }
    let open = out.iter().filter(|x| x.is_nan()).count();
    let row = |(): &mut (), i: usize, out: &mut [f64]| {
        for (j, out) in out.iter_mut().enumerate() {
            if out.is_nan() {
                *out = dot2(&a[i * k..][..k], &columns[j * k..][..k]);
            }
        }
    };
    for_rows(out, n, dot2_ns(open, k), || (), row);
}

/// Compensated column-major dense matrix-matrix product `C = A * B`.
///
/// `a_cm` is column-major `m x k`, `b_cm` is column-major `k x n`, and `out_cm` is
/// column-major `m x n`. Up to four columns have the bits of [`gemv_dot2_colmajor`]. More of them
/// have those of [`gemm_dot2`] for the transposed product `(A B)^T = B^T A^T`, whose matrices are the
/// same numbers in the same places.
pub fn gemm_dot2_colmajor(
    a_cm: &[f64],
    b_cm: &[f64],
    m: usize,
    k: usize,
    n: usize,
    out_cm: &mut [f64],
) {
    assert_eq!(a_cm.len(), m * k, "gemm_dot2_colmajor: a_cm.len() != m * k");
    assert_eq!(b_cm.len(), k * n, "gemm_dot2_colmajor: b_cm.len() != k * n");
    assert_eq!(
        out_cm.len(),
        m * n,
        "gemm_dot2_colmajor: out_cm.len() != m * n"
    );
    in_default(|| {
        if n <= 4 {
            columns_dot2(a_cm, b_cm, [m, k, n], out_cm);
        } else {
            rows_dot2(b_cm, a_cm, [n, k, m], out_cm);
        }
    });
}

/// Compensated sparse CSR residual `R = B - A * X` and optional `Abs = |A| * |X|`.
///
/// Matches the exact FMA `TwoProduct` + `TwoSum` residual kernel used for
/// iterative refinement and Skeel/Oettli--Prager backward-error certification.
/// `x`, `b`, `out_r`, and (when present) `out_abs` are row-major `m x rhs_cols`.
#[allow(clippy::too_many_arguments)]
pub fn csr_dot2_residual(
    indptr: &[usize],
    indices: &[usize],
    data: &[f64],
    x: &[f64],
    b: &[f64],
    m: usize,
    rhs_cols: usize,
    out_r: &mut [f64],
    mut out_abs: Option<&mut [f64]>,
) {
    assert_eq!(
        indptr.len(),
        m + 1,
        "csr_dot2_residual: indptr len != m + 1"
    );
    assert_eq!(
        indices.len(),
        data.len(),
        "csr_dot2_residual: indices/data mismatch"
    );
    assert_eq!(
        b.len(),
        m * rhs_cols,
        "csr_dot2_residual: b len != m * rhs_cols"
    );
    assert_eq!(
        out_r.len(),
        m * rhs_cols,
        "csr_dot2_residual: out_r len != m * rhs_cols"
    );
    if let Some(ref abs_buf) = out_abs {
        assert_eq!(
            abs_buf.len(),
            m * rhs_cols,
            "csr_dot2_residual: out_abs len mismatch"
        );
    }

    #[cfg(all(feature = "std", target_arch = "x86_64", not(target_feature = "fma")))]
    {
        if std::is_x86_feature_detected!("fma") {
            // Safety: runtime check confirmed hardware FMA.
            unsafe {
                csr_dot2_residual_fma(indptr, indices, data, x, b, m, rhs_cols, out_r, out_abs);
            }
            return;
        }
    }

    for row in 0..m {
        let start = indptr[row];
        let end = indptr[row + 1];
        for col in 0..rhs_cols {
            let mut s = b[row * rhs_cols + col];
            let mut c = 0.0_f64;
            let mut a_sum = 0.0_f64;
            for idx in start..end {
                let aij = data[idx];
                let xj = x[indices[idx] * rhs_cols + col];
                let (p, e) = two_prod_fma(aij, xj);
                let (t, q) = two_sum(s, -p);
                s = t;
                c += q - e;
                a_sum += aij.abs() * xj.abs();
            }
            let mut value = s + c;
            if !value.is_finite() {
                let terms = (start..end).map(|i| [-data[i], x[indices[i] * rhs_cols + col], 1.0]);
                let first = [b[row * rhs_cols + col], 1.0, 1.0];
                value = number_or(exact_sum_of(core::iter::once(first).chain(terms)), s);
            }
            out_r[row * rhs_cols + col] = value;
            if let Some(ref mut abs_buf) = out_abs {
                abs_buf[row * rhs_cols + col] = a_sum;
            }
        }
    }
}

#[cfg(all(feature = "std", target_arch = "x86_64", not(target_feature = "fma")))]
#[target_feature(enable = "fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn csr_dot2_residual_fma(
    indptr: &[usize],
    indices: &[usize],
    data: &[f64],
    x: &[f64],
    b: &[f64],
    m: usize,
    rhs_cols: usize,
    out_r: &mut [f64],
    mut out_abs: Option<&mut [f64]>,
) {
    for row in 0..m {
        let start = indptr[row];
        let end = indptr[row + 1];
        for col in 0..rhs_cols {
            let mut s = b[row * rhs_cols + col];
            let mut c = 0.0_f64;
            let mut a_sum = 0.0_f64;
            for idx in start..end {
                let aij = data[idx];
                let xj = x[indices[idx] * rhs_cols + col];
                let p = aij * xj;
                let e = aij.mul_add(xj, -p);
                let (t, q) = two_sum(s, -p);
                s = t;
                c += q - e;
                a_sum += aij.abs() * xj.abs();
            }
            let mut value = s + c;
            if !value.is_finite() {
                let terms = (start..end).map(|i| [-data[i], x[indices[i] * rhs_cols + col], 1.0]);
                let first = [b[row * rhs_cols + col], 1.0, 1.0];
                value = number_or(exact_sum_of(core::iter::once(first).chain(terms)), s);
            }
            out_r[row * rhs_cols + col] = value;
            if let Some(ref mut abs_buf) = out_abs {
                abs_buf[row * rhs_cols + col] = a_sum;
            }
        }
    }
}

/// Self-test verifying that floating-point contraction / `-ffast-math` has NOT
/// silently broken error-free transformations (`two_sum`, `two_prod`,
/// `two_prod_fma`, `exact_fma_ro`, `sum2`, `dot2`).
///
/// Downstream C/C++/Fortran/Rust test suites should call this once in CI.
pub fn verify_no_fp_contraction() -> bool {
    let eps = unit_roundoff(); // 2^-53
    let (s, e) = two_sum(1.0, eps);
    if s != 1.0 || e != eps {
        return false;
    }

    let a = 1.0 + f64::from_bits(0x3e40_0000_0000_0000); // 1 + 2^-27
    let (p_d, e_d) = two_prod(a, a);
    let (p_f, e_f) = two_prod_fma(a, a);
    if p_d != p_f || e_d != e_f || e_d == 0.0 {
        return false;
    }

    // Round-to-odd exact FMA and the FMA of the kernels must match Dekker's exact residual.
    for fma in [exact_fma_ro(a, a, -p_d), fma_f64(a, a, -p_d)] {
        if fma.to_bits() != e_d.to_bits() {
            return false;
        }
    }

    // Catastrophic cancellation survival for Sum2 and Dot2 across SIMD lanes.
    let mut sv = vec![0.0_f64; 64];
    sv[0] = 1.0e16;
    sv[17] = 1.0;
    sv[33] = -1.0e16;
    sv[51] = 2.5;
    if sum2(&sv) != 3.5 {
        return false;
    }

    let mut dx = vec![0.0_f64; 64];
    let mut dy = vec![0.0_f64; 64];
    dx[0] = 1.0e8;
    dy[0] = 1.0e8;
    dx[19] = 1.0;
    dy[19] = 3.25;
    dx[40] = -1.0e8;
    dy[40] = 1.0e8;
    dot2(&dx, &dy) == 3.25
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lanes::packed::testing::Bits;

    fn finish(acc: Sum2, values: &[f64]) -> f64 {
        finish_sum(acc.sum, acc.comp, values)
    }

    /// `got` has the value of `want`, or both are NaN.
    fn same_value(got: f64, want: f64) -> bool {
        got == want || (got.is_nan() && want.is_nan())
    }

    /// Every kernel of a dot product with the name it has in a failure.
    fn dots(x: &[f64], y: &[f64]) -> Vec<(&'static str, f64)> {
        #[cfg_attr(not(all(feature = "std", target_arch = "x86_64")), allow(unused_mut))]
        let mut all = vec![
            ("dot2", dot2(x, y)),
            ("dot2_seq", dot2_seq(x, y)),
            ("dot2_dekker", dot2_dekker(x, y)),
            ("dot2_canonical_scalar", dot2_canonical_scalar(x, y)),
            ("dot_k 2", dot_k(x, y, 2)),
            ("dot_k 3", dot_k(x, y, 3)),
            ("dot_k 5", dot_k(x, y, 5)),
        ];
        let mut out = [0.0; 3];
        gemv_dot2(&[x, x].concat(), 2, x.len(), y, &mut out[..2]);
        all.push(("gemv_dot2", out[1]));
        let by_columns: Vec<f64> = x.iter().flat_map(|&x| [x; 3]).collect();
        gemv_dot2_colmajor(&by_columns, 3, x.len(), y, &mut out);
        all.push(("gemv_dot2_colmajor", out[2]));
        gemm_dot2(x, y, 1, x.len(), 1, &mut out[..1]);
        all.push(("gemm_dot2", out[0]));
        #[cfg(all(feature = "std", target_arch = "x86_64"))]
        if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
            #[cfg(not(target_feature = "fma"))]
            all.push(("dot2_canonical_fma", unsafe { dot2_canonical_fma(x, y) }));
            if x.len() >= 8 {
                all.push(("dot2_avx2_fma", unsafe { dot2_avx2_fma(x, y) }));
            }
            if x.len() >= 8 && std::is_x86_feature_detected!("avx512f") {
                all.push(("dot2_avx512", unsafe { dot2_avx512(x, y) }));
            }
        }
        all
    }

    fn sums(x: &[f64]) -> Vec<(&'static str, f64)> {
        let (a, b) = x.split_at(x.len() / 3);
        let (mut left, mut right) = (Sum2::new(), Sum2::new());
        let (mut near, mut far) = (Neumaier::new(), Neumaier::new());
        for &x in a {
            left.add(x);
            near.add(x);
        }
        for &x in b {
            right.add(x);
            far.add(x);
        }
        left.merge(right);
        near.merge(far);
        #[cfg_attr(not(all(feature = "std", target_arch = "x86_64")), allow(unused_mut))]
        let mut all = vec![
            ("sum2", sum2(x)),
            ("sum2_seq", sum2_seq(x)),
            ("sum2_canonical_scalar", finish(sum2_canonical_acc(x), x)),
            ("sum_k 2", sum_k(x, 2)),
            ("sum_k 3", sum_k(x, 3)),
            ("sum_k 5", sum_k(x, 5)),
            ("Sum2", left.value()),
            ("Sum2 normalized", left.normalized().0),
            ("Neumaier", near.total()),
        ];
        #[cfg(all(feature = "std", target_arch = "x86_64"))]
        if x.len() >= 8 && std::is_x86_feature_detected!("avx2") {
            all.push(("sum2_avx2", finish(unsafe { sum2_avx2(x) }, x)));
            if std::is_x86_feature_detected!("avx512f") {
                all.push(("sum2_avx512", finish(unsafe { sum2_avx512(x) }, x)));
            }
        }
        all
    }

    /// An infinity, a sum that overflows, and what makes plain arithmetic return NaN, at every
    /// place of every length that has a tail of its own.
    #[test]
    fn a_sum_that_is_not_finite_is_that_of_plain_arithmetic() {
        const INF: f64 = f64::INFINITY;
        let specials = [
            [INF, 1.0],
            [-INF, 1.0],
            [INF, INF],
            [f64::MAX, f64::MAX],
            [-f64::MAX, -f64::MAX],
            [INF, -INF],
            [f64::NAN, INF],
        ];
        for n in (1..=40).chain([64, 71]) {
            let ones = vec![1.0; n];
            for i in 0..n {
                for special in specials {
                    let mut x = ones.clone();
                    x[i] = special[0];
                    x[(i + n / 2) % n] = special[usize::from(n > 1)];
                    let want = sum_plain(&x);
                    if want.is_finite() {
                        continue;
                    }
                    for (name, got) in sums(&x).into_iter().chain(dots(&x, &ones)) {
                        assert!(
                            same_value(got, want),
                            "{name} of {n} numbers with {special:?} at {i}: {got} for {want}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn a_product_that_is_not_finite_gives_the_dot_of_plain_arithmetic() {
        const INF: f64 = f64::INFINITY;
        for n in (1..=40).chain([64, 71]) {
            for i in 0..n {
                for (a, b) in [
                    (INF, -2.0),
                    (3.0, INF),
                    (INF, INF),
                    (INF, 0.0),
                    (f64::MAX, 2.0),
                    (-1e200, 1e200),
                    (INF, f64::NAN),
                ] {
                    let (mut x, mut y) = (vec![1.0; n], vec![0.5; n]);
                    (x[i], y[i]) = (a, b);
                    let want = dot_plain(&x, &y);
                    for (name, got) in dots(&x, &y) {
                        assert!(
                            same_value(got, want),
                            "{name} of {n} products with {a} * {b} at {i}: {got} for {want}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn a_residual_that_is_not_finite_is_that_of_plain_arithmetic() {
        const INF: f64 = f64::INFINITY;
        // The rows are [1, 2] and [3, 4] with one right-hand side.
        for (x, b, want) in [
            ([1.0, INF], [1.0, 1.0], [-INF, -INF]),
            ([1.0, 1.0], [INF, 7.0], [INF, 0.0]),
            ([f64::MAX, f64::MAX], [0.0, 0.0], [-INF, -INF]),
        ] {
            let mut residual = [0.0; 2];
            let (indptr, indices) = ([0, 2, 4], [0, 1, 0, 1]);
            let data = [1.0, 2.0, 3.0, 4.0];
            csr_dot2_residual(&indptr, &indices, &data, &x, &b, 2, 1, &mut residual, None);
            assert_eq!(residual, want);
        }
    }

    const KINDS: usize = 8;

    /// Factors of `n` products of one kind. Any `x` and any `y` of a kind go together.
    fn factors(bits: &mut Bits, n: usize, kind: usize) -> [Vec<f64>; 2] {
        let spread = [0, 0, 0, 30, 400, 0, 0, 1][kind];
        let mut numbers = || -> Vec<f64> { (0..n).map(|_| bits.number(spread)).collect() };
        let [mut x, mut y] = [numbers(), numbers()];
        let half = n / 2;
        match kind {
            // Every product has another one that cancels it, up to the last bit of a factor.
            1 | 2 => {
                for i in 0..half {
                    x[half + i] = -x[i];
                    y[half + i] = if kind == 1 { y[i] } else { y[i].next_up() };
                }
            }
            // Integers, with sums that are zero or lie half way between two numbers.
            5 => {
                for x in x.iter_mut().chain(&mut y) {
                    *x = (bits.next() % 7) as f64 - 3.0;
                }
                if n > 0 && bits.next().is_multiple_of(2) {
                    (x[0], y[0]) = (9_007_199_254_740_992.0, 1.0);
                }
            }
            // Zeros in most places.
            6 => {
                for x in x.iter_mut().chain(&mut y) {
                    *x = if bits.next().is_multiple_of(4) {
                        *x
                    } else {
                        -0.0
                    };
                }
            }
            // One entry that no sum above an offset can take.
            7 if n > 0 && bits.next().is_multiple_of(4) => {
                let at = (bits.next() % n as u64) as usize;
                let which = (bits.next() % 4) as usize;
                x[at] = [f64::INFINITY, f64::NAN, 1e300, 1e-310][which];
            }
            _ => {}
        }
        [x, y]
    }

    /// [`dot2`] before its last addition.
    fn dot2_parts(x: &[f64], y: &[f64]) -> Sum2 {
        let in_lanes = x.len() / 8 * 8;
        let mut lanes = [Sum2::new(); 16];
        for i in 0..in_lanes {
            lanes[i % 16].add_prod(x[i], y[i]);
        }
        let mut sum = reduce_lanes16(lanes.map(|s| s.raw_sum()), lanes.map(|s| s.raw_comp()));
        for i in in_lanes..x.len() {
            sum.add_prod(x[i], y[i]);
        }
        assert_eq!(sum.value().to_bits(), dot2(x, y).to_bits());
        sum
    }

    /// The exact errors of the sums in the order of the terms and in lanes, as parts of their
    /// bounds.
    fn shares_of_bounds(x: &[f64], y: &[f64]) -> [f64; 2] {
        let mut one = Sum2::new();
        x.iter().zip(y).for_each(|(&x, &y)| one.add_prod(x, y));
        let magnitudes: f64 = x.iter().zip(y).map(|(x, y)| (x * y).abs()).sum();
        let sums = [(one, x.len()), (dot2_parts(x, y), levels_of_sum2(x.len()))];
        sums.map(|(sum, levels)| {
            let x = [x, &[-sum.raw_sum(), -sum.raw_comp()]].concat();
            let y = [y, &[1.0; 2]].concat();
            let error = crate::cert::exact_dot_f64(&x, &y).abs();
            error / (error_of_sum2(levels) * magnitudes)
        })
    }

    #[test]
    fn the_error_of_a_compensated_sum_is_below_its_bound() {
        let mut bits = Bits(11);
        for case in 0..3000 {
            let n = 1 + (bits.next() % [8, 40, 300][case % 3]) as usize;
            let [x, y] = factors(&mut bits, n, case % 5);
            let shares = shares_of_bounds(&x, &y);
            assert!(shares.iter().all(|x| *x < 1.0), "{shares:?}, case {case}");
        }

        // The sum stays at one, and each addition to the sum of the errors loses nearly half a unit
        // in the last place, always in the same direction.
        let u = unit_roundoff();
        let (mut terms, mut comp) = (vec![1.0], 0.0_f64);
        for _ in 1..400 {
            let next = comp + 0.9 * u;
            let half = 0.5 * (next.next_up() - next);
            let term = (next - comp) + (half - u * u);
            terms.push(term);
            comp += term;
        }
        let mut in_a_lane = vec![0.0; 16 * terms.len()];
        for (to, term) in in_a_lane.iter_mut().step_by(16).zip(&terms) {
            *to = *term;
        }
        let [one, _] = shares_of_bounds(&terms, &vec![1.0; terms.len()]);
        let [_, lanes] = shares_of_bounds(&in_a_lane, &vec![1.0; in_a_lane.len()]);
        for share in [one, lanes] {
            assert!((0.4..1.0).contains(&share), "{share}");
        }
    }

    #[test]
    fn products_of_matrices_have_the_bits_of_their_dots() {
        let mut bits = Bits(13);
        for case in 0..60 * KINDS {
            let mut pick = |from: &[usize]| from[(bits.next() % from.len() as u64) as usize];
            let m = pick(&[0, 1, 2, 5, 16, 33, 70]);
            let k = pick(&[0, 1, 2, 7, 8, 15, 16, 40, 100, 300]);
            let n = pick(&[0, 1, 2, 3, 4, 5, 16, 40]);
            let mut vectors = |count: usize, which: usize| -> Vec<Vec<f64>> {
                let mut vector =
                    || core::mem::take(&mut factors(&mut bits, k, case % KINDS)[which]);
                (0..count).map(|_| vector()).collect()
            };
            // Each of them in one piece, and with the entries of one place side by side.
            let across = |vectors: &[Vec<f64>]| -> Vec<f64> {
                let place = |t: usize| vectors.iter().map(move |vector| vector[t]);
                (0..k).flat_map(place).collect()
            };
            let (rows, columns) = (vectors(m, 0), vectors(n, 1));
            let (a, a_cm) = (rows.concat(), across(&rows));
            let (b, b_cm) = (across(&columns), columns.concat());
            // The row and the column for the output at an index.
            type Place = fn(usize, usize) -> [usize; 2];
            type Dot = fn(&[f64], &[f64]) -> f64;
            let check = |what: &str, out: &[f64], (place, width): (Place, usize), dot: Dot| {
                for (at, got) in out.iter().enumerate() {
                    let [i, j] = place(at, width);
                    let want = dot(&rows[i], &columns[j]);
                    let same = got.to_bits() == want.to_bits() || (got.is_nan() && want.is_nan());
                    let what = (what, [m, k, n], case);
                    assert!(same, "{what:?}: {got:e} for {want:e}, row {i}, column {j}");
                }
            };

            let row_major: Place = |at, n| [at / n, at % n];
            let column_major: Place = |at, m| [at % m, at / m];
            let mut out = vec![f64::NAN; m * n];
            gemm_dot2(&a, &b, m, k, n, &mut out);
            check("gemm_dot2", &out, (row_major, n), dot2);
            gemm_dot2_colmajor(&a_cm, &b_cm, m, k, n, &mut out);
            let dot: Dot = if n <= 4 { dot2_seq } else { dot2 };
            check("gemm_dot2_colmajor", &out, (column_major, m), dot);
            if n > 0 {
                let (x, out) = (&columns[0], &mut out[..m]);
                gemv_dot2(&a, m, k, x, out);
                check("gemv_dot2", out, (row_major, 1), dot2);
                gemv_dot2_colmajor(&a_cm, m, k, x, out);
                check("gemv_dot2_colmajor", out, (row_major, 1), dot2_seq);
            }
        }
    }

    #[test]
    fn fp_contraction_guard_passes() {
        assert!(verify_no_fp_contraction());
    }

    #[test]
    fn fast_two_sum_matches_two_sum_when_the_sum_dominates() {
        let pairs = [
            (0.0, 0.0),
            (1.0, 1.0),
            (1.0, 0.5),
            (1.0, -0.5),
            (4.0, -4.0),
            (1.0e20, -3.25),
            (1.0e-20, 1.0e-30),
            (8.0, 0.0),
        ];
        for (a, b) in pairs {
            let (s, e) = two_sum(a, b);
            let (fs, fe) = fast_two_sum(a, b);
            assert_eq!(fs.to_bits(), s.to_bits(), "{a} {b}");
            assert_eq!(fe.to_bits(), e.to_bits(), "{a} {b}");
        }
    }

    #[test]
    fn dekker_product_error_matches_fma_inside_the_band() {
        let mut bits = 0x1234_5678_9abc_def0u64;
        let mut checked = 0u32;
        for _ in 0..20_000 {
            bits = bits.wrapping_mul(6364136223846793005).wrapping_add(1);
            let exp_a = 623 + (bits % 801);
            bits = bits.wrapping_mul(6364136223846793005).wrapping_add(1);
            let exp_b = 623 + (bits % 801);
            bits = bits.wrapping_mul(6364136223846793005).wrapping_add(1);
            let frac_a = bits & ((1 << 52) - 1);
            bits = bits.wrapping_mul(6364136223846793005).wrapping_add(1);
            let frac_b = bits & ((1 << 52) - 1);
            let sign_a = (bits & 1) << 63;
            let sign_b = ((bits >> 1) & 1) << 63;
            let a = f64::from_bits(sign_a | (exp_a << 52) | frac_a);
            let b = f64::from_bits(sign_b | (exp_b << 52) | frac_b);
            if !dekker_product_exact(a, b) {
                continue;
            }
            let p = a * b;
            let err = dekker_product_error(a, b, p);
            let residual = fma_f64(a, b, -p);
            assert_eq!(err.to_bits(), residual.to_bits(), "a={a:e} b={b:e}");
            checked += 1;
        }
        assert!(checked > 10_000, "checked {checked}");
    }

    #[test]
    fn simd_sum2_matches_exact_across_lengths() {
        for n in [0, 1, 3, 7, 8, 15, 16, 17, 31, 32, 33, 64, 127, 257] {
            let mut v = vec![0.0; n];
            if n >= 3 {
                v[0] = 1.0e16;
                v[n / 2] = 3.75;
                v[n - 1] = -1.0e16;
                assert_eq!(sum2(&v), 3.75, "failed at n={n}");
                assert_eq!(sum2_seq(&v), 3.75, "seq failed at n={n}");
            } else {
                assert_eq!(sum2(&v), 0.0);
            }
        }
    }

    #[cfg(all(feature = "std", target_arch = "x86_64"))]
    #[test]
    fn register_lane_merge_matches_the_array_tree() {
        let s = [1.0, -2.0, 3.5, 1.0e-20, 4.0, -8.0, 0.125, 9.0];
        let c = [1.0e-16, -1.0e-18, 0.0, 2.0, -3.0, 1.0e-12, 0.5, -0.25];
        let scalar = reduce_lanes8(s, c);
        if std::is_x86_feature_detected!("avx512f") {
            let got = unsafe {
                use core::arch::x86_64::_mm512_loadu_pd;
                let ps = _mm512_loadu_pd(s.as_ptr());
                let cs = _mm512_loadu_pd(c.as_ptr());
                super::reduce_m512_sum2(ps, cs)
            };
            assert_eq!(got.raw_sum().to_bits(), scalar.raw_sum().to_bits());
            assert_eq!(got.raw_comp().to_bits(), scalar.raw_comp().to_bits());
        }
        if std::is_x86_feature_detected!("avx") {
            let s4 = [s[0], s[1], s[2], s[3]];
            let c4 = [c[0], c[1], c[2], c[3]];
            let scalar4 = reduce_lanes4(s4, c4);
            let got4 = unsafe {
                use core::arch::x86_64::_mm256_loadu_pd;
                let ps = _mm256_loadu_pd(s4.as_ptr());
                let cs = _mm256_loadu_pd(c4.as_ptr());
                super::reduce_m256_sum2(ps, cs)
            };
            assert_eq!(got4.raw_sum().to_bits(), scalar4.raw_sum().to_bits());
            assert_eq!(got4.raw_comp().to_bits(), scalar4.raw_comp().to_bits());
        }
    }

    #[cfg(all(feature = "std", target_arch = "x86_64"))]
    #[test]
    fn unrolled_dot_matches_the_lane_sum() {
        if !super::isa_flags().avx512f {
            return;
        }
        let check = |x: &[f64], y: &[f64]| {
            let n = x.len();
            let mut lanes = [Sum2::new(); 16];
            let mut i = 0usize;
            while i + 16 <= n {
                for k in 0..16 {
                    lanes[k].add_prod(x[i + k], y[i + k]);
                }
                i += 16;
            }
            let sums = lanes.map(|lane| lane.raw_sum());
            let comps = lanes.map(|lane| lane.raw_comp());
            let mut acc = super::reduce_lanes16(sums, comps);
            while i < n {
                acc.add_prod(x[i], y[i]);
                i += 1;
            }
            assert_eq!(
                super::dot2(x, y).to_bits(),
                acc.value().to_bits(),
                "n={}",
                x.len()
            );
        };
        let n = 100_000usize;
        let x: Vec<f64> = (0..n).map(|i| 0.1 + (i % 97) as f64 * 0.01).collect();
        let y: Vec<f64> = (0..n).map(|i| 0.2 + (i % 89) as f64 * 0.01).collect();
        check(&x, &y);
        check(&x[..4096], &y[..4096]);
        let mut xm = x.clone();
        let mut ym = y.clone();
        for i in 0..n {
            if i % 3 == 0 {
                xm[i] = -xm[i];
            }
            if i % 5 == 0 {
                ym[i] = -ym[i];
            }
        }
        check(&xm, &ym);
        xm[20] = 0.0;
        ym[21] = -0.0;
        xm[4000] = f64::from_bits(1);
        check(&xm, &ym);
    }

    #[cfg(all(feature = "std", target_arch = "x86_64"))]
    #[test]
    fn tail_products_match_scalar_fma_bits() {
        #[target_feature(enable = "fma")]
        unsafe fn scalar_hr(a: f64, b: f64) -> (f64, f64) {
            let h = a * b;
            let r = a.mul_add(b, -h);
            (h, r)
        }
        // Feed both paths the same run-time operands. Folding the scalar
        // infinity product can give its invalid FMA a different NaN sign.
        let xs =
            std::hint::black_box([1.0, -0.0, f64::NAN, f64::INFINITY, 1.0e-320, 1.0e308, -2.5]);
        let ys =
            std::hint::black_box([2.0, 0.0, 3.0, f64::NEG_INFINITY, 1.0e-10, 1.0e-10, f64::NAN]);
        let check = |width, n, (hs, rs): ([f64; 8], [f64; 8])| {
            for k in 0..n {
                let (h, r) = unsafe { scalar_hr(xs[k], ys[k]) };
                assert_eq!(hs[k].to_bits(), h.to_bits(), "h{width} {k}/{n}");
                assert_eq!(rs[k].to_bits(), r.to_bits(), "r{width} {k}/{n}");
            }
            for k in n..8 {
                assert_eq!(hs[k].to_bits(), 0, "masked h{width} {k}/{n}");
                assert_eq!(rs[k].to_bits(), 0, "masked r{width} {k}/{n}");
            }
        };
        for n in 1..=7 {
            if std::is_x86_feature_detected!("avx512f") && std::is_x86_feature_detected!("fma") {
                check(512, n, unsafe {
                    super::tail_products_dot512(xs.as_ptr(), ys.as_ptr(), 0, n)
                });
            }
            if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
                check(256, n, unsafe {
                    super::tail_products_dot256(xs.as_ptr(), ys.as_ptr(), 0, n)
                });
            }
        }
    }

    #[test]
    fn sum2_of_an_iterator_has_the_bits_of_the_sequential_sum() {
        for n in [0, 1, 3, 7, 8, 100] {
            let v: Vec<f64> = (0..n)
                .map(|i| if i % 2 == 0 { 1.0e16 } else { -1.0e16 } + 1.0 / f64::from(i + 1))
                .collect();
            let sum: Sum2 = v.iter().copied().collect();
            assert_eq!(sum.value().to_bits(), sum2_seq(&v).to_bits(), "n={n}");

            let (head, tail) = v.split_at(v.len() / 2);
            let mut parts = Sum2::new();
            parts.extend(head.iter().copied());
            parts.extend(tail.iter().copied());
            assert_eq!(parts, sum, "n={n}");
        }
        let cancelling = [1.0e16, 3.75, -1.0e16];
        assert_eq!(cancelling.into_iter().collect::<Sum2>().value(), 3.75);
    }

    #[test]
    fn simd_dot2_matches_exact_across_lengths() {
        for n in [0, 1, 3, 7, 8, 15, 16, 17, 31, 32, 33, 64, 127, 257] {
            let mut x = vec![0.0; n];
            let mut y = vec![0.0; n];
            if n >= 3 {
                x[0] = 1.0e8;
                y[0] = 1.0e8;
                x[n / 2] = 2.0;
                y[n / 2] = 1.875;
                x[n - 1] = -1.0e8;
                y[n - 1] = 1.0e8;
                assert_eq!(dot2(&x, &y), 3.75, "failed at n={n}");
                assert_eq!(dot2_seq(&x, &y), 3.75, "seq failed at n={n}");
                assert_eq!(dot2_dekker(&x, &y), 3.75, "dekker failed at n={n}");
            } else {
                assert_eq!(dot2(&x, &y), 0.0);
            }
        }
    }

    #[test]
    fn mean_by_rounds_the_exact_quotient_once() {
        let tiny = f64::from_bits(1);
        // (sum, comp, count, RN((sum + comp) / count)), checked with rational arithmetic.
        let cases = [
            (
                366.32322799567294,
                -2.5124852255958853e-14,
                522.0,
                0.7017686360070362,
            ),
            (
                215.48348265482605,
                -1.1768087412941336e-14,
                431.0,
                0.49996167669333186,
            ),
            (
                70.78556815104432,
                -5.816317904193155e-15,
                437.0,
                0.16198070515113114,
            ),
            (1e308, -1e308, 0.5, 0.0),
            (1e308, 1e308, 4.0, 5e+307),
            (1e308, 1e308, 1.0, f64::INFINITY),
            (1.0, f64::EPSILON / 2.0, 1.0, 1.0),
            (
                1.0 + f64::EPSILON,
                f64::EPSILON / 2.0,
                1.0,
                1.0000000000000004,
            ),
            (3.0, tiny, 3.0, 1.0),
            (
                3.0 + 6.0 * f64::EPSILON,
                -1.5 * f64::EPSILON,
                3.0,
                1.0000000000000004,
            ),
            (
                1.0,
                f64::EPSILON / 2.0 * (1.0 + f64::EPSILON),
                1.0,
                1.0 + f64::EPSILON,
            ),
            (3.0 * tiny, tiny, 8.0, 0.0),
            (5.0 * tiny, tiny, 4.0, 2.0 * tiny),
            (7.0 * tiny, 2.0 * tiny, 3.0 * tiny, 3.0),
            (f64::MIN_POSITIVE, -tiny, 2.0, 2251799813685248.0 * tiny),
        ];
        for (sum, comp, count, want) in cases {
            for (s, c, n, w) in [
                (sum, comp, count, want),
                (-sum, -comp, count, -want),
                (sum, comp, -count, -want),
                (comp, sum, count, want),
            ] {
                let got = Sum2 { sum: s, comp: c }.mean_by(n);
                assert_eq!(got, w, "({s:e} + {c:e}) / {n:e}");
            }
        }
        assert_eq!(mean2_by(&[1e308, -1e308], 0.5), 0.0);
        assert!(
            Sum2 {
                sum: 1.0,
                comp: tiny
            }
            .mean_by(0.0)
            .is_nan()
        );
        assert!(
            Sum2 {
                sum: 1.0,
                comp: tiny
            }
            .mean_by(f64::NAN)
            .is_nan()
        );
        assert!(
            Sum2 {
                sum: f64::NAN,
                comp: 1.0
            }
            .mean_by(2.0)
            .is_nan()
        );
        assert_eq!(
            Sum2 {
                sum: 1.0,
                comp: tiny
            }
            .mean_by(f64::INFINITY),
            0.0
        );
        for inf in [f64::INFINITY, f64::NEG_INFINITY] {
            assert_eq!(
                Sum2 {
                    sum: inf,
                    comp: f64::NAN
                }
                .mean_by(3.0),
                inf
            );
        }
    }

    #[test]
    fn one_signed_infinity_survives_sum2_mean2_and_dot2() {
        for n in [1, 2, 3, 7, 8, 9, 31, 33, 257, 5000] {
            for at in [0, n / 2, n - 1] {
                let mut v = vec![1.0; n];
                let ones = vec![1.0; n];
                for inf in [f64::INFINITY, f64::NEG_INFINITY] {
                    v[at] = inf;
                    assert_eq!(sum2(&v), inf, "sum2 n={n} at={at}");
                    assert_eq!(mean2(&v), inf, "mean2 n={n} at={at}");
                    assert_eq!(dot2(&v, &ones), inf, "dot2 n={n} at={at}");
                }
                if n > 1 {
                    for other in [f64::INFINITY, f64::NAN] {
                        v[(at + 1) % n] = other;
                        assert!(sum2(&v).is_nan(), "sum2 n={n} at={at}");
                        assert!(mean2(&v).is_nan(), "mean2 n={n} at={at}");
                        assert!(dot2(&v, &ones).is_nan(), "dot2 n={n} at={at}");
                    }
                }
            }
        }
    }

    #[test]
    fn a_mean_has_the_payload_of_the_first_nan() {
        let nan = |payload: u64| f64::from_bits(f64::NAN.to_bits() | payload);
        for n in [2, 3, 7, 8, 9, 31, 33, 257, 5000] {
            for (first, second) in [(0, n - 1), (n / 2, n - 1), (0, 1)] {
                let mut row = vec![1.0; n];
                (row[second], row[first]) = (nan(2), nan(1));
                let mut rows = [0.0; 2];
                mean2_rows(&[&row[..], &row[..]].concat(), n, &mut rows);
                let means = [mean2(&row), mean2_by(&row, 3.0), rows[0], rows[1]];
                for (at, mean) in means.into_iter().enumerate() {
                    assert_eq!(mean.to_bits(), nan(1).to_bits(), "n={n} {first} {at}");
                }
                assert_eq!(sum2(&row).to_bits(), nan(1).to_bits(), "sum2 n={n} {first}");
            }
        }
        let pair = Sum2 {
            sum: nan(1),
            comp: nan(2),
        };
        assert_eq!(pair.mean_by(3.0).to_bits(), nan(1).to_bits());
        let mut empty = [0.0; 3];
        mean2_rows(&[], 0, &mut empty);
        let bits = f64::NAN.to_bits();
        assert_eq!(mean2(&[]).to_bits(), bits);
        assert!(empty.iter().all(|row| row.to_bits() == bits));
    }

    #[test]
    fn sum_k_survives_condition_1e35() {
        // Condition number ~1e35 (> 2^106): plain and Sum2 both fail, Sum4 recovers 1.0.
        let v = [1.0e35, 1.0e18, 1.0, -1.0e35, -1.0e18];
        assert_ne!(sum_plain(&v), 1.0);
        assert_ne!(sum2(&v), 1.0);
        assert_eq!(sum_k(&v, 4), 1.0);
    }

    #[test]
    fn csr_residual_recovers_canceling_rhs() {
        // A = [[1e8, 1.0, -1e8]], x = [1e8, 1.0, 1e8], b = [1.0] -> r = b - A*x = 0.0
        let indptr = [0, 3];
        let indices = [0, 1, 2];
        let data = [1.0e8, 1.0, -1.0e8];
        let x = [1.0e8, 1.0, 1.0e8];
        let b = [1.0];
        let mut r = [0.0];
        let mut abs_ax = [0.0];
        csr_dot2_residual(
            &indptr,
            &indices,
            &data,
            &x,
            &b,
            1,
            1,
            &mut r,
            Some(&mut abs_ax),
        );
        assert_eq!(r[0], 0.0);
        assert_eq!(abs_ax[0], 2.0e16 + 1.0);
    }

    #[test]
    fn sum2_of_two_overflowing_values_is_positive_infinity() {
        assert_eq!(sum2(&[1.0e308, 1.0e308]).to_bits(), f64::INFINITY.to_bits());
    }

    #[test]
    fn invalid_fma_is_the_nan_of_the_cpu() {
        // A constant-folded invalid `mul_add` can have another sign than the runtime value.
        let cases = [
            (0.0, f64::INFINITY, 1.0),
            (-0.0, f64::INFINITY, 1.0),
            (1.125, f64::INFINITY, f64::NEG_INFINITY),
            (f64::INFINITY, f64::INFINITY, f64::NEG_INFINITY),
            (f64::NEG_INFINITY, 2.0, f64::INFINITY),
            (f64::INFINITY, 0.0, -3.0),
            // `kinetic2` residual of an overflowing square.
            (0.5, f64::INFINITY, f64::NEG_INFINITY),
            (0.5, f64::NEG_INFINITY, f64::INFINITY),
        ];
        for (a, b, c) in cases {
            let (a, b, c) = (
                core::hint::black_box(a),
                core::hint::black_box(b),
                core::hint::black_box(c),
            );
            let want = a.mul_add(b, c).to_bits();
            assert_eq!(want, invalid_nan().to_bits(), "mul_add ({a}, {b}, {c})");
            assert_eq!(
                software_fma(a, b, c).to_bits(),
                want,
                "software ({a}, {b}, {c})"
            );
            assert_eq!(
                exact_fma_ro(a, b, c).to_bits(),
                want,
                "exact ({a}, {b}, {c})"
            );
            assert_eq!(fma_f64(a, b, c).to_bits(), want, "fma ({a}, {b}, {c})");
        }
    }

    #[test]
    fn software_fma_matches_mul_add_when_no_input_is_nan() {
        let specials = [
            0.0,
            -0.0,
            1.0,
            -1.0,
            0.5,
            -0.5,
            3.5,
            -3.5,
            1.0e16,
            -1.0e16,
            1.0e-20,
            1.0e200,
            -1.0e200,
            1.0e308,
            -1.0e308,
            1.0e-320,
            f64::MIN_POSITIVE,
            f64::MAX,
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::from_bits(1),
            f64::from_bits(0x8000_0000_0000_0001),
            f64::from_bits(0x0010_0000_0000_0000),
        ];
        for &a in &specials {
            for &b in &specials {
                for &c in &specials {
                    check_software_fma(a, b, c);
                }
            }
        }
        let mut state = 0x9e37_79b9_7f4a_7c15_u64;
        for _ in 0..8_000 {
            let mut next = || {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                f64::from_bits(state)
            };
            check_software_fma(next(), next(), next());
        }
    }

    #[test]
    fn software_fma_keeps_the_sign_of_an_underflowed_product() {
        // The exact product is below the smallest subnormal, so IEEE-754
        // rounds fma(a, b, ±0) to a zero with the sign of a*b.
        let tiny = f64::from_bits(1);
        let neg = 0x8000_0000_0000_0000u64;
        let cases = [
            (0.5, -tiny, 0.0, neg),
            (0.5, -tiny, -0.0, neg),
            (0.5, tiny, -0.0, 0),
            (-0.5, tiny, 0.0, neg),
            (-0.5, -tiny, 0.0, 0),
            (f64::MIN_POSITIVE, -tiny, 0.0, neg),
        ];
        for (a, b, c, bits) in cases {
            let (a, b, c) = (
                core::hint::black_box(a),
                core::hint::black_box(b),
                core::hint::black_box(c),
            );
            assert_eq!(software_fma(a, b, c).to_bits(), bits, "software");
            assert_eq!(exact_fma_ro(a, b, c).to_bits(), bits, "exact");
            assert_eq!(fma_f64(a, b, c).to_bits(), bits, "fma");
        }
    }

    fn check_software_fma(a: f64, b: f64, c: f64) {
        if a.is_nan() || b.is_nan() || c.is_nan() {
            return;
        }
        let (a, b, c) = (
            core::hint::black_box(a),
            core::hint::black_box(b),
            core::hint::black_box(c),
        );
        let got = software_fma(a, b, c);
        let want = a.mul_add(b, c);
        if got.to_bits() == want.to_bits() {
            return;
        }
        // wasi-libc fma, like musl, returns +0 when a nonzero product
        // underflows and the addend is zero. The multiply keeps the sign,
        // and that sign is the IEEE-754 result.
        let flushed =
            a != 0.0 && b != 0.0 && c == 0.0 && (a * b).to_bits() & 0x7fff_ffff_ffff_ffff == 0;
        if flushed {
            let sign = (a.to_bits() ^ b.to_bits()) & 0x8000_0000_0000_0000;
            assert_eq!(
                got.to_bits(),
                sign,
                "fma({a:e}, {b:e}, {c:e}) software {:016x} ieee {:016x}",
                got.to_bits(),
                sign
            );
            assert!(
                want.to_bits() == sign || want.to_bits() == 0,
                "fma({a:e}, {b:e}, {c:e}) mul_add {:016x} is not a zero",
                want.to_bits()
            );
            return;
        }
        assert_eq!(
            got.to_bits(),
            want.to_bits(),
            "fma({a:e}, {b:e}, {c:e}) software {:016x} mul_add {:016x}",
            got.to_bits(),
            want.to_bits()
        );
    }

    #[test]
    fn exact_fma_ro_matches_ieee_fma_on_stress_values() {
        let cases = [
            (1.0 + 2.0_f64.powi(-27), 1.0 + 2.0_f64.powi(-27), -1.0),
            (1.3, 0.7, -0.91),
            (1.0e200, 1.0e200, -1.0e200),
            (1.0e-200, 1.0e-200, 1.0e-320),
            (0.0, 5.0, -0.0),
            (
                -core::f64::consts::PI,
                core::f64::consts::E,
                8.539734222673566,
            ),
        ];
        for (a, b, c) in cases {
            assert_eq!(
                exact_fma_ro(a, b, c).to_bits(),
                a.mul_add(b, c).to_bits(),
                "mismatch on ({a}, {b}, {c})"
            );
        }
    }

    #[test]
    fn every_fma_rounds_once() {
        const EXPONENT: u64 = 0x7ff << 52;
        let mut state = 0x9e37_79b9_7f4a_7c15_u64;
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        for i in 0..30_000 {
            let [a, b, c] = [next(), next(), next()].map(f64::from_bits);
            let p = a * b;
            let c = match i % 3 {
                0 => c,
                1 => -p,
                _ => f64::from_bits((p.to_bits() & EXPONENT) | (c.to_bits() & !EXPONENT)),
            };
            let want = software_fma(a, b, c);
            for got in [fma_f64(a, b, c), exact_fma_ro(a, b, c)] {
                assert!(
                    got.to_bits() == want.to_bits() || (got.is_nan() && want.is_nan()),
                    "fma({a:e}, {b:e}, {c:e}) = {want:e}, not {got:e}"
                );
            }
        }
    }

    #[test]
    fn lane_sum2_hex_for_the_webgpu_tree() {
        let varied: Vec<f64> = (0..24).map(|i| (i as f64 + 1.0) * 0.1).collect();
        let short: Vec<f64> = (0..9).map(|i| 1.0e16 + (i as f64)).collect();
        assert_eq!(sum2(&varied).to_bits(), 0x403e_0000_0000_0001);
        assert_eq!(sum2(&short).to_bits(), 0x4373_fbe8_5edc_9002);
    }

    #[test]
    fn gemv_and_gemm_dot2_colmajor_match_rowmajor() {
        for &(m, k, n) in &[
            (1usize, 1usize, 1usize),
            (7, 5, 3),
            (16, 19, 4),
            (33, 17, 9),
        ] {
            let mut a_rm = vec![0.0; m * k];
            let mut b_rm = vec![0.0; k * n];
            let mut x = vec![0.0; k];
            for i in 0..m {
                for t in 0..k {
                    a_rm[i * k + t] = if t == 0 {
                        1.0e8
                    } else if t == k - 1 && k >= 3 {
                        -1.0e8
                    } else {
                        ((i * 13 + t * 7) as f64).sin() + 0.25 * (t as f64)
                    };
                }
            }
            for t in 0..k {
                x[t] = if t == 0 || (t == k - 1 && k >= 3) {
                    1.0e8
                } else {
                    ((t * 11 + 3) as f64).cos()
                };
                for j in 0..n {
                    b_rm[t * n + j] = if t == 0 || (t == k - 1 && k >= 3) {
                        1.0e8
                    } else {
                        ((t * 5 + j * 17) as f64).cos() - 0.125 * (j as f64)
                    };
                }
            }
            let mut a_cm = vec![0.0; m * k];
            for i in 0..m {
                for t in 0..k {
                    a_cm[t * m + i] = a_rm[i * k + t];
                }
            }
            let mut b_cm = vec![0.0; k * n];
            for t in 0..k {
                for j in 0..n {
                    b_cm[j * k + t] = b_rm[t * n + j];
                }
            }

            let mut y_rm = vec![0.0; m];
            let mut y_cm = vec![0.0; m];
            gemv_dot2(&a_rm, m, k, &x, &mut y_rm);
            gemv_dot2_colmajor(&a_cm, m, k, &x, &mut y_cm);
            for i in 0..m {
                let tol = 8.0 * f64::EPSILON * y_rm[i].abs().max(1.0);
                assert!(
                    (y_cm[i] - y_rm[i]).abs() <= tol,
                    "gemv mismatch ({m}x{k}) at {i}: cm={} rm={}",
                    y_cm[i],
                    y_rm[i]
                );
            }

            let mut c_rm = vec![0.0; m * n];
            let mut c_cm = vec![0.0; m * n];
            gemm_dot2(&a_rm, &b_rm, m, k, n, &mut c_rm);
            gemm_dot2_colmajor(&a_cm, &b_cm, m, k, n, &mut c_cm);
            for i in 0..m {
                for j in 0..n {
                    let got = c_cm[j * m + i];
                    let want = c_rm[i * n + j];
                    let tol = 8.0 * f64::EPSILON * want.abs().max(1.0);
                    assert!(
                        (got - want).abs() <= tol,
                        "gemm mismatch ({m}x{k}x{n}) at ({i},{j}): cm={got} rm={want}"
                    );
                }
            }
        }
    }

    #[test]
    fn cross_isa_sum2_dot2_axpy_bit_exact() {
        let mut lengths: Vec<usize> = (0..=67).collect();
        lengths.extend_from_slice(&[127, 128, 129, 257]);
        let scales = [1.0_f64, 1.0e8, 1.0e-150, 1.0e150];
        for &n in &lengths {
            for (case_idx, &scale) in scales.iter().enumerate() {
                let mut x = vec![0.0_f64; n];
                let mut y = vec![0.0_f64; n];
                let mut state = 0x9e37_79b9_7f4a_7c15_u64
                    ^ ((n as u64).wrapping_mul(0xbf58_476d_1ce4_e5b9))
                    ^ ((case_idx as u64).wrapping_mul(0x94d0_49bb_1331_11eb));
                for i in 0..n {
                    state = state
                        .wrapping_mul(6364136223846793005)
                        .wrapping_add(1442695040888963407);
                    let u = ((state >> 11) as f64) * (1.0 / ((1u64 << 53) as f64)) - 0.5;
                    state = state
                        .wrapping_mul(6364136223846793005)
                        .wrapping_add(1442695040888963407);
                    let v = ((state >> 11) as f64) * (1.0 / ((1u64 << 53) as f64)) - 0.5;
                    x[i] = if i % 11 == 0 && n > 4 {
                        1.0e16 * if i % 22 == 0 { 1.0 } else { -1.0 }
                    } else if i % 17 == 1 {
                        f64::from_bits(1 + (i as u64))
                    } else {
                        scale * u
                    };
                    y[i] = if i % 11 == 0 && n > 4 {
                        1.0
                    } else {
                        (scale.recip().clamp(1.0e-150, 1.0e150)) * v
                    };
                }

                let ref_s = finish(sum2_canonical_acc(&x), &x);
                let got_s = sum2(&x);
                assert_eq!(
                    got_s.to_bits(),
                    ref_s.to_bits(),
                    "sum2 dispatch vs scalar mismatch n={n} case={case_idx}"
                );
                let ref_d = dot2_canonical_scalar(&x, &y);
                let got_d = dot2(&x, &y);
                assert_eq!(
                    got_d.to_bits(),
                    ref_d.to_bits(),
                    "dot2 dispatch vs scalar mismatch n={n} case={case_idx}"
                );

                // Verify m == 1 gemv_dot2_colmajor matches dot2_seq bit-for-bit.
                let mut y1 = [0.0_f64; 1];
                gemv_dot2_colmajor(&x, 1, n, &y, &mut y1);
                assert_eq!(
                    y1[0].to_bits(),
                    dot2_seq(&x, &y).to_bits(),
                    "gemv_dot2_colmajor m=1 mismatch n={n}"
                );

                #[cfg(all(feature = "std", target_arch = "x86_64"))]
                {
                    if n >= 8 && std::is_x86_feature_detected!("avx2") {
                        let avx2_s = finish(unsafe { sum2_avx2(&x) }, &x);
                        assert_eq!(
                            avx2_s.to_bits(),
                            ref_s.to_bits(),
                            "sum2_avx2 vs scalar mismatch n={n} case={case_idx}"
                        );
                    }
                    if n >= 8 && std::is_x86_feature_detected!("avx512f") {
                        let avx512_s = finish(unsafe { sum2_avx512(&x) }, &x);
                        assert_eq!(
                            avx512_s.to_bits(),
                            ref_s.to_bits(),
                            "sum2_avx512 vs scalar mismatch n={n} case={case_idx}"
                        );
                        let avx512_d = unsafe { dot2_avx512(&x, &y) };
                        assert_eq!(
                            avx512_d.to_bits(),
                            ref_d.to_bits(),
                            "dot2_avx512 vs scalar mismatch n={n} case={case_idx}"
                        );
                    }
                    if n >= 8
                        && std::is_x86_feature_detected!("avx2")
                        && std::is_x86_feature_detected!("fma")
                    {
                        let avx2_d = unsafe { dot2_avx2_fma(&x, &y) };
                        assert_eq!(
                            avx2_d.to_bits(),
                            ref_d.to_bits(),
                            "dot2_avx2_fma vs scalar mismatch n={n} case={case_idx}"
                        );
                    }
                    #[cfg(not(target_feature = "fma"))]
                    if std::is_x86_feature_detected!("fma") {
                        let fma_d = unsafe { dot2_canonical_fma(&x, &y) };
                        assert_eq!(
                            fma_d.to_bits(),
                            ref_d.to_bits(),
                            "dot2_canonical_fma vs scalar mismatch n={n} case={case_idx}"
                        );
                    }
                }

                // axpy_sum2 cross-ISA bit identity
                let mut s_ref = y.clone();
                let mut c_ref = vec![0.0_f64; n];
                axpy_sum2_scalar(&mut s_ref, &mut c_ref, &x, -1.375);
                #[cfg(all(feature = "std", target_arch = "x86_64"))]
                {
                    if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma")
                    {
                        let mut s2 = y.clone();
                        let mut c2 = vec![0.0_f64; n];
                        unsafe { axpy_sum2_avx2_fma(&mut s2, &mut c2, &x, -1.375) };
                        for i in 0..n {
                            assert_eq!(
                                s2[i].to_bits(),
                                s_ref[i].to_bits(),
                                "axpy avx2 s[{i}] n={n}"
                            );
                            assert_eq!(
                                c2[i].to_bits(),
                                c_ref[i].to_bits(),
                                "axpy avx2 c[{i}] n={n}"
                            );
                        }
                    }
                    if std::is_x86_feature_detected!("avx512f") {
                        let mut s5 = y.clone();
                        let mut c5 = vec![0.0_f64; n];
                        unsafe { axpy_sum2_avx512(&mut s5, &mut c5, &x, -1.375) };
                        for i in 0..n {
                            assert_eq!(
                                s5[i].to_bits(),
                                s_ref[i].to_bits(),
                                "axpy avx512 s[{i}] n={n}"
                            );
                            assert_eq!(
                                c5[i].to_bits(),
                                c_ref[i].to_bits(),
                                "axpy avx512 c[{i}] n={n}"
                            );
                        }
                    }
                }
            }
        }

        // Edge cases: signed zeros, Inf, NaN across lengths 0..=33.
        for n in [1usize, 7, 8, 15, 16, 24, 33] {
            let neg_zeros = vec![-0.0_f64; n];
            let s_ref = finish(sum2_canonical_acc(&neg_zeros), &neg_zeros);
            assert_eq!(sum2(&neg_zeros).to_bits(), s_ref.to_bits(), "-0.0 n={n}");
            #[cfg(all(feature = "std", target_arch = "x86_64"))]
            {
                if n >= 8 && std::is_x86_feature_detected!("avx2") {
                    assert_eq!(
                        finish(unsafe { sum2_avx2(&neg_zeros) }, &neg_zeros).to_bits(),
                        s_ref.to_bits()
                    );
                }
                if n >= 8 && std::is_x86_feature_detected!("avx512f") {
                    assert_eq!(
                        finish(unsafe { sum2_avx512(&neg_zeros) }, &neg_zeros).to_bits(),
                        s_ref.to_bits()
                    );
                }
            }
        }
    }

    #[test]
    fn dominating_dot_keeps_twosum_bits() {
        #[cfg(all(feature = "std", target_arch = "x86_64"))]
        {
            let isa = isa_flags();
            for &n in &[4096usize, 4103, 8192, 20_000, 100_000] {
                let mut x = vec![0.0; n];
                let mut y = vec![0.0; n];
                let mut mx = vec![0.0; n];
                let mut zx = vec![0.0; n];
                let mut tx = vec![0.0; n];
                for i in 0..n {
                    x[i] = 0.1 + (i % 97) as f64 * 0.01;
                    y[i] = 0.2 + (i % 89) as f64 * 0.01;
                    mx[i] = if i % 3 == 0 { -x[i] } else { x[i] };
                    zx[i] = if i % 3 == 0 { 0.0 } else { x[i] };
                    tx[i] = x[i];
                }
                tx[n - 7] = 1.0e-300;
                let neg: Vec<f64> = x.iter().map(|v| -v).collect();
                let mut nz = x.clone();
                for (i, v) in nz.iter_mut().enumerate() {
                    if i % 5 == 0 {
                        *v = -0.0;
                    }
                }
                for xs in [&x, &mx, &zx, &tx, &neg, &nz] {
                    let want = dot2_canonical_scalar(xs, &y);
                    if isa.avx512f {
                        let old = unsafe { dot2_avx512_twosum::<false>(xs, &y, 0, 0) };
                        let plain = dot2(xs, &y);
                        assert_eq!(plain.to_bits(), old.to_bits(), "default n={n}");
                        for floor in [
                            ProductFloor::Magnitude,
                            ProductFloor::Mask,
                            ProductFloor::Rescan,
                            ProductFloor::Repair,
                            ProductFloor::Dropped,
                            ProductFloor::Bits,
                        ] {
                            let got = unsafe {
                                dot2_avx512_with_floor::<false>(
                                    xs,
                                    &y,
                                    0,
                                    0,
                                    DOT_TWOSUM_PREFIX,
                                    floor,
                                )
                            };
                            assert_eq!(
                                got.to_bits(),
                                old.to_bits(),
                                "avx512 n={n} floor={floor:?}"
                            );
                            assert_eq!(
                                got.to_bits(),
                                want.to_bits(),
                                "scalar n={n} floor={floor:?}"
                            );
                        }
                    }
                    if isa.avx2 && isa.fma {
                        let got = unsafe {
                            dot2_avx2_dominating::<false>(xs, &y, 0, 0, DOT_TWOSUM_PREFIX)
                        };
                        let old = unsafe { dot2_avx2_twosum::<false>(xs, &y, 0, 0) };
                        assert_eq!(got.to_bits(), old.to_bits(), "avx2 n={n}");
                        assert_eq!(got.to_bits(), want.to_bits(), "scalar n={n}");
                    }
                }
            }
        }
    }

    #[cfg(all(feature = "std", target_arch = "x86_64"))]
    #[test]
    fn a_product_that_ends_the_proof_keeps_twosum_bits() {
        if !isa_flags().avx512f {
            return;
        }
        // The proof is looked at 32, 128 and 512 entries after the prefix.
        let start = DOT_TWOSUM_PREFIX;
        for n in [start + 32, start + 47, start + 600, start + 2048 + 40] {
            let y: Vec<f64> = (0..n).map(|i| 0.2 + (i % 89) as f64 * 0.01).collect();
            for at in [0, 15, 31, 32, 127, 128, 511, 512, 2047, 2048] {
                for scale in [-1.0, -1.0e-9, 40.0, 1.0e3, 1.0e290] {
                    let mut x: Vec<f64> = (0..n).map(|i| 0.1 + (i % 97) as f64 * 0.01).collect();
                    let Some(v) = x.get_mut(start + at) else {
                        continue;
                    };
                    *v *= scale;
                    let want = unsafe { dot2_avx512_twosum::<false>(&x, &y, 0, 0) };
                    for got in [dot2(&x, &y), dot2_fetching(&x, &y)] {
                        assert_eq!(got.to_bits(), want.to_bits(), "n={n} at={at} scale={scale}");
                    }
                }
            }
        }
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn rows_of_a_large_matrix_keep_the_bits_of_their_dots() {
        // At least twice a second cache of 1 and of 2 MiB. Threads can share the last one.
        for (m, k) in [(65, 4099), (700, 1100), (1025, 4099)] {
            let entry = |i: usize| (((i % 1009) * 7919 % 1009) as f64 - 504.0) * 0.37;
            let a: Vec<f64> = (0..m * k).map(entry).collect();
            let x: Vec<f64> = (0..k).map(|i| entry(i * 31 + 5)).collect();
            let mut out = vec![0.0; m];
            gemv_dot2(&a, m, k, &x, &mut out);
            for (row, got) in a.chunks_exact(k).zip(out) {
                assert_eq!(got.to_bits(), dot2(row, &x).to_bits());
            }
        }
    }

    #[cfg(all(feature = "std", target_arch = "x86_64"))]
    #[test]
    fn a_nonfinite_product_on_the_default_dot_matches_plain_arithmetic() {
        const INF: f64 = f64::INFINITY;
        let same = |got: f64, want: f64| {
            got.to_bits() == want.to_bits() || (got.is_nan() && want.is_nan())
        };
        for &n in &[8usize, 15, 16, 17, 32, 71, 256] {
            for &i in &[0usize, 3, 7] {
                if i >= n {
                    continue;
                }
                let mut x = vec![1.0; n];
                let mut y = vec![0.5; n];
                let cases = [
                    (INF, 1.0),
                    (INF, -2.0),
                    (-3.0, INF),
                    (INF, 0.0),
                    (INF, f64::NAN),
                ];
                for (a, b) in cases {
                    x[i] = a;
                    y[i] = b;
                    let want = dot_plain(&x, &y);
                    assert!(
                        same(dot2(&x, &y), want),
                        "dot2 n={n} i={i} {a}*{b}: got {} want {want}",
                        dot2(&x, &y)
                    );
                    x[i] = 1.0;
                    y[i] = 0.5;
                }
            }
            let mut x = vec![0.0; n];
            let mut y = vec![0.0; n];
            x[0] = 1.0e308;
            y[0] = 1.0;
            x[1] = 1.0e308;
            y[1] = 1.0;
            x[2] = -1.0e308;
            y[2] = 1.0;
            x[3] = -1.0e308;
            y[3] = 1.0;
            x[4] = 1.0;
            y[4] = 3.5;
            assert_eq!(dot2(&x, &y).to_bits(), 3.5_f64.to_bits(), "cancel n={n}");
            let mut huge = vec![1.0; n];
            huge[0] = f64::INFINITY;
            assert_eq!(
                crate::blue_norm2(&huge).to_bits(),
                INF.to_bits(),
                "norm n={n}"
            );
        }
    }

    #[test]
    fn underflowed_product_keeps_the_twosum_dot() {
        #[cfg(all(feature = "std", target_arch = "x86_64"))]
        {
            if !isa_flags().avx512f {
                return;
            }
            // Prefix on two-sum, one proof chunk, then a cancelling group.
            // `DOT_TWOSUM_PREFIX` is 256. The oracle is `dot2_avx512_twosum`.
            let n = 256 + 2048 + 16;
            let mut x = vec![0.0; n];
            let mut y = vec![0.0; n];
            for i in 0..16 {
                x[i] = 1.0;
                y[i] = 1.0;
            }
            // (1 + 2^-52) * 2^-893 * (1 + 129/512) * 2^-128 is a normal
            // product below `DOT_PROD_MIN` whose residual is one minimum ulp.
            // `a` is `0x0820000000000001` and `b` is `0x37f4080000000000`.
            // The product rounds to `0x0024080000000001`.
            let a = (1.0 + f64::from_bits(((-52 + 1023) as u64) << 52))
                * f64::from_bits(((-893 + 1023) as u64) << 52);
            let b = (1.0 + 129.0 / 512.0) * f64::from_bits(((-128 + 1023) as u64) << 52);
            x[256] = a;
            y[256] = b;
            for lane in 0..16 {
                x[256 + 2048 + lane] = -1.0;
                y[256 + 2048 + lane] = 1.0;
            }
            let want = unsafe { dot2_avx512_twosum::<false>(&x, &y, 0, 0) };
            let plain = dot2(&x, &y);
            assert_eq!(plain.to_bits(), want.to_bits(), "default tiny product");
            let floors = [
                ProductFloor::Magnitude,
                ProductFloor::Mask,
                ProductFloor::Rescan,
                ProductFloor::Repair,
                ProductFloor::Dropped,
                ProductFloor::Bits,
            ];
            for floor in floors {
                let got = unsafe {
                    dot2_avx512_with_floor::<false>(&x, &y, 0, 0, DOT_TWOSUM_PREFIX, floor)
                };
                assert_eq!(
                    got.to_bits(),
                    want.to_bits(),
                    "floor {floor:?} tiny product"
                );
            }
            // 2^-600 * 2^-600 rounds to zero. The fused residual is zero too.
            let tiny = f64::from_bits(((-600 + 1023) as u64) << 52);
            for (ua, ub) in [(tiny, tiny), (-tiny, tiny), (tiny, -tiny)] {
                x[256] = ua;
                y[256] = ub;
                let want = unsafe { dot2_avx512_twosum::<false>(&x, &y, 0, 0) };
                let plain = dot2(&x, &y);
                assert_eq!(plain.to_bits(), want.to_bits(), "default underflowed zero");
                for floor in floors {
                    let got = unsafe {
                        dot2_avx512_with_floor::<false>(&x, &y, 0, 0, DOT_TWOSUM_PREFIX, floor)
                    };
                    assert_eq!(
                        got.to_bits(),
                        want.to_bits(),
                        "floor {floor:?} underflowed zero"
                    );
                }
            }
        }
    }
}
