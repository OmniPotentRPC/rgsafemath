// MIT License
// Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>

//! Optional IEEE 754 binary128 arithmetic.
//!
//! `f128` is not stable on Rust 1.89, so values are the 16-byte encoding
//! itself: one sign bit, a 15-bit exponent, and a 113-bit significand.
//! On aarch64 Linux, `long double` is binary128.
//! On x86_64, `long double` is the 80-bit extended format.
//! Float64 kernels stay the default.
//! Constants and basic arithmetic are not rounded through float64.
//!
//! Basic operations round to nearest, ties to even. [`Arith::Approximate`]
//! is a double-double path beside that default. Elementwise loops, reductions,
//! and products take [`Binary128Opts`] so the tier, the accumulator, the
//! blocking, the thread count, the short-slice floor, prefetch, and streaming
//! stores stay selectable.

mod approx;
mod arith;
mod blas;
mod convert;
#[cfg(target_arch = "x86_64")]
mod dot_x86;
mod elem;
// Only the x86_64 and aarch64 slice kernels add finite normals this way.
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
mod fast;
pub mod interval;
#[cfg(target_arch = "x86_64")]
mod lane;
mod reduce;
#[cfg(test)]
mod reference;
mod round;
mod scalar;
mod sched;
#[cfg(target_arch = "x86_64")]
mod simd_mul;
#[cfg(target_arch = "aarch64")]
mod simd_neon;
#[cfg(target_arch = "x86_64")]
mod simd_x86;
mod sqrt_td;
mod text;
mod u256;
mod vector;
mod wide;
mod words;

use scalar::RoundMode::NearestEven;
pub(crate) use u256::{U256, widening_mul};
pub(crate) use wide::div_u256_u128;

/// IEEE 754 binary128 in little-endian limb order.
///
/// `lo` holds significand bits 0 through 63. `hi` holds the sign, the exponent,
/// and significand bits 64 through 111. The layout matches the in-memory
/// encoding on a little-endian machine.
/// The stored binary128 value is this two-limb encoding on every platform.
#[repr(C)]
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Binary128 {
    pub lo: u64,
    pub hi: u64,
}

#[allow(clippy::should_implement_trait)]
impl Binary128 {
    pub const ZERO: Self = Self { lo: 0, hi: 0 };
    pub const NEG_ZERO: Self = Self {
        lo: 0,
        hi: 0x8000_0000_0000_0000,
    };
    pub const ONE: Self = Self {
        lo: 0,
        hi: 0x3fff_0000_0000_0000,
    };
    pub const TWO: Self = Self {
        lo: 0,
        hi: 0x4000_0000_0000_0000,
    };
    pub const INFINITY: Self = Self {
        lo: 0,
        hi: 0x7fff_0000_0000_0000,
    };
    pub const NEG_INFINITY: Self = Self {
        lo: 0,
        hi: 0xffff_0000_0000_0000,
    };
    pub const NAN: Self = Self {
        lo: 0,
        hi: 0x7fff_8000_0000_0000,
    };

    #[inline]
    pub const fn from_bits(lo: u64, hi: u64) -> Self {
        Self { lo, hi }
    }

    #[inline]
    pub const fn to_bits(self) -> (u64, u64) {
        (self.lo, self.hi)
    }

    #[inline]
    pub fn add(self, rhs: Self) -> Self {
        scalar::add(self, rhs, NearestEven)
    }

    #[inline]
    pub fn sub(self, rhs: Self) -> Self {
        scalar::sub(self, rhs, NearestEven)
    }

    #[inline]
    pub fn mul(self, rhs: Self) -> Self {
        scalar::mul(self, rhs, NearestEven)
    }

    #[inline]
    pub fn div(self, rhs: Self) -> Self {
        scalar::div(self, rhs, NearestEven)
    }

    #[inline]
    pub fn sqrt(self) -> Self {
        scalar::sqrt(self, NearestEven)
    }

    /// `self * b + c`, rounded once.
    #[inline]
    pub fn fma(self, b: Self, c: Self) -> Self {
        scalar::fma(self, b, c, NearestEven)
    }

    #[inline]
    pub fn neg(self) -> Self {
        Self {
            lo: self.lo,
            hi: self.hi ^ scalar::SIGN,
        }
    }

    #[inline]
    pub fn abs(self) -> Self {
        Self {
            lo: self.lo,
            hi: self.hi & !(1u64 << 63),
        }
    }

    #[inline]
    pub fn sign_bit(self) -> u32 {
        (self.hi >> 63) as u32
    }

    #[inline]
    pub fn is_nan(self) -> bool {
        self.exp_field() == 0x7fff && self.frac() != 0
    }

    #[inline]
    pub fn is_infinite(self) -> bool {
        self.exp_field() == 0x7fff && self.frac() == 0
    }

    #[inline]
    pub fn is_finite(self) -> bool {
        self.exp_field() != 0x7fff
    }

    #[inline]
    pub fn is_zero(self) -> bool {
        self.exp_field() == 0 && self.frac() == 0
    }

    fn exp_field(self) -> u32 {
        ((self.hi >> 48) & 0x7fff) as u32
    }

    fn frac(self) -> u128 {
        ((self.hi & 0x0000_ffff_ffff_ffff) as u128) << 64 | (self.lo as u128)
    }

    #[inline]
    pub fn from_f64(x: f64) -> Self {
        convert::from_f64(x)
    }

    #[inline]
    pub fn to_f64(self) -> f64 {
        convert::to_f64(self)
    }

    #[inline]
    pub fn from_f32(x: f32) -> Self {
        convert::from_f32(x)
    }

    #[inline]
    pub fn to_f32(self) -> f32 {
        convert::to_f32(self)
    }

    #[inline]
    pub fn from_f16(bits: u16) -> Self {
        convert::from_f16(bits)
    }

    #[inline]
    pub fn to_f16(self) -> u16 {
        convert::to_f16(self)
    }

    #[inline]
    pub fn from_bf16(bits: u16) -> Self {
        convert::from_bf16(bits)
    }

    #[inline]
    pub fn to_bf16(self) -> u16 {
        convert::to_bf16(self)
    }

    #[inline]
    pub fn from_i64(x: i64) -> Self {
        convert::from_i64(x)
    }

    #[inline]
    pub fn from_u64(x: u64) -> Self {
        convert::from_u64(x)
    }

    #[inline]
    pub fn from_i128(x: i128) -> Self {
        convert::from_i128(x)
    }

    #[inline]
    pub fn from_u128(x: u128) -> Self {
        convert::from_u128(x)
    }

    #[inline]
    pub fn to_i64(self) -> Option<i64> {
        convert::to_i64(self)
    }

    #[inline]
    pub fn to_u64(self) -> Option<u64> {
        convert::to_u64(self)
    }

    #[inline]
    pub fn to_i128(self) -> Option<i128> {
        convert::to_i128(self)
    }

    #[inline]
    pub fn to_u128(self) -> Option<u128> {
        convert::to_u128(self)
    }

    /// Decimal or hexadecimal literal. Hexadecimal forms accept `0x1.8p+1`.
    #[inline]
    pub fn parse(text: &str) -> Option<Self> {
        text::parse(text)
    }

    #[inline]
    pub fn to_hex(self) -> alloc::string::String {
        text::format_hex(self)
    }

    /// 36-digit scientific decimal, correctly rounded.
    #[inline]
    pub fn to_decimal(self) -> alloc::string::String {
        text::format_decimal(self)
    }

    /// Least binary128 strictly greater than `self` (IEEE 754 `nextUp`).
    #[inline]
    pub fn next_up(self) -> Self {
        interval::next_up(self)
    }

    /// Greatest binary128 strictly less than `self` (IEEE 754 `nextDown`).
    #[inline]
    pub fn next_down(self) -> Self {
        interval::next_down(self)
    }

    /// IEEE 754 `totalOrder` comparison.
    #[inline]
    pub fn total_cmp(self, other: Self) -> core::cmp::Ordering {
        interval::total_cmp(self, other)
    }

    /// IEEE numeric partial comparison (`None` if either operand is NaN; `-0.0 == +0.0`).
    #[inline]
    pub fn partial_cmp_num(self, other: Self) -> Option<core::cmp::Ordering> {
        interval::partial_cmp_num(self, other)
    }

    #[inline]
    pub fn lt(self, other: Self) -> bool {
        matches!(self.partial_cmp_num(other), Some(core::cmp::Ordering::Less))
    }

    #[inline]
    pub fn le(self, other: Self) -> bool {
        matches!(
            self.partial_cmp_num(other),
            Some(core::cmp::Ordering::Less | core::cmp::Ordering::Equal)
        )
    }

    #[inline]
    pub fn gt(self, other: Self) -> bool {
        matches!(
            self.partial_cmp_num(other),
            Some(core::cmp::Ordering::Greater)
        )
    }

    #[inline]
    pub fn ge(self, other: Self) -> bool {
        matches!(
            self.partial_cmp_num(other),
            Some(core::cmp::Ordering::Greater | core::cmp::Ordering::Equal)
        )
    }

    #[inline]
    pub fn min(self, other: Self) -> Self {
        if self.is_nan() {
            other
        } else if other.is_nan() || self.le(other) {
            self
        } else {
            other
        }
    }

    #[inline]
    pub fn max(self, other: Self) -> Self {
        if self.is_nan() {
            other
        } else if other.is_nan() || self.ge(other) {
            self
        } else {
            other
        }
    }

    /// Greatest binary64 not above `self` (directed narrowing toward `-inf`).
    #[inline]
    pub fn to_f64_down(self) -> f64 {
        interval::to_f64_down(self)
    }

    /// Least binary64 not below `self` (directed narrowing toward `+inf`).
    #[inline]
    pub fn to_f64_up(self) -> f64 {
        interval::to_f64_up(self)
    }

    /// Correctly rounded IEEE 754 binary128 addition toward `-inf`.
    #[inline]
    pub fn add_down(self, rhs: Self) -> Self {
        arith::add_down(self, rhs)
    }

    /// Correctly rounded IEEE 754 binary128 addition toward `+inf`.
    #[inline]
    pub fn add_up(self, rhs: Self) -> Self {
        arith::add_up(self, rhs)
    }

    /// Correctly rounded IEEE 754 binary128 subtraction toward `-inf`.
    #[inline]
    pub fn sub_down(self, rhs: Self) -> Self {
        arith::sub_down(self, rhs)
    }

    /// Correctly rounded IEEE 754 binary128 subtraction toward `+inf`.
    #[inline]
    pub fn sub_up(self, rhs: Self) -> Self {
        arith::sub_up(self, rhs)
    }

    /// Correctly rounded IEEE 754 binary128 multiplication toward `-inf`.
    #[inline]
    pub fn mul_down(self, rhs: Self) -> Self {
        arith::mul_down(self, rhs)
    }

    /// Correctly rounded IEEE 754 binary128 multiplication toward `+inf`.
    #[inline]
    pub fn mul_up(self, rhs: Self) -> Self {
        arith::mul_up(self, rhs)
    }

    /// Correctly rounded IEEE 754 binary128 division toward `-inf`.
    #[inline]
    pub fn div_down(self, rhs: Self) -> Self {
        arith::div_down(self, rhs)
    }

    /// Correctly rounded IEEE 754 binary128 division toward `+inf`.
    #[inline]
    pub fn div_up(self, rhs: Self) -> Self {
        arith::div_up(self, rhs)
    }

    /// Correctly rounded IEEE 754 binary128 square root toward `-inf`.
    #[inline]
    pub fn sqrt_down(self) -> Self {
        arith::sqrt_down(self)
    }

    /// Correctly rounded IEEE 754 binary128 square root toward `+inf`.
    #[inline]
    pub fn sqrt_up(self) -> Self {
        arith::sqrt_up(self)
    }

    /// Correctly rounded IEEE 754 binary128 fused multiply-add `self * b + c` toward `-inf`.
    #[inline]
    pub fn fma_down(self, b: Self, c: Self) -> Self {
        arith::fma_down(self, b, c)
    }

    /// Correctly rounded IEEE 754 binary128 fused multiply-add `self * b + c` toward `+inf`.
    #[inline]
    pub fn fma_up(self, b: Self, c: Self) -> Self {
        arith::fma_up(self, b, c)
    }
}

pub use interval::{
    Binary128Interval, INV_SQRT_PI_HI, INV_SQRT_PI_LO, LN2_HI, LN2_LO, PI_HI, PI_LO,
};

/// Sum with the accumulator and thread count in `opts`.
#[inline]
pub fn sum(values: &[Binary128], opts: Binary128Opts) -> Binary128 {
    reduce::sum(values, opts)
}

/// Dot product. The reproducible mode rounds the exact sum of products once.
#[inline]
pub fn dot(x: &[Binary128], y: &[Binary128], opts: Binary128Opts) -> Binary128 {
    reduce::dot(x, y, opts)
}

/// Euclidean norm, `sqrt` of the dot product of `values` with itself.
#[inline]
pub fn norm2(values: &[Binary128], opts: Binary128Opts) -> Binary128 {
    reduce::norm2(values, opts)
}

pub use blas::{gemm, gemv};
pub use elem::{
    Binary128Error, add_slice, div_slice, fma_slice, mul_slice, selected_tier, sqrt_slice,
    sub_slice,
};

impl core::ops::Add for Binary128 {
    type Output = Self;
    #[inline]
    fn add(self, rhs: Self) -> Self {
        Self::add(self, rhs)
    }
}

impl core::ops::Sub for Binary128 {
    type Output = Self;
    #[inline]
    fn sub(self, rhs: Self) -> Self {
        Self::sub(self, rhs)
    }
}

impl core::ops::Mul for Binary128 {
    type Output = Self;
    #[inline]
    fn mul(self, rhs: Self) -> Self {
        Self::mul(self, rhs)
    }
}

impl core::ops::Div for Binary128 {
    type Output = Self;
    #[inline]
    fn div(self, rhs: Self) -> Self {
        Self::div(self, rhs)
    }
}

impl core::ops::Neg for Binary128 {
    type Output = Self;
    #[inline]
    fn neg(self) -> Self {
        Self::neg(self)
    }
}

/// `Correct` rounds to nearest, ties to even. `Approximate` keeps about 106
/// bits in a pair of binary64 values. `TowardZero` is the directed mode.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[repr(u32)]
pub enum Arith {
    Correct = 0,
    Approximate = 1,
    TowardZero = 2,
}

/// Plain rounds every running total. Compensated keeps a binary128 error term.
/// Reproducible adds exact integer significands and rounds once, so the bits
/// do not depend on the thread count.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[repr(u32)]
pub enum Acc {
    Plain = 0,
    Compensated = 1,
    Reproducible = 2,
}

/// `Blocked` is the cache-blocked product. `Unblocked` is the triple loop.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[repr(u32)]
pub enum Block {
    Blocked = 0,
    Unblocked = 1,
}

/// Runtime SIMD tier. `Auto` picks the widest tier the CPU supports.
/// Every tier returns the scalar bits.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[repr(u32)]
pub enum Tier {
    Auto = 0,
    Scalar = 1,
    Sse2 = 2,
    Avx2 = 3,
    Avx512 = 4,
    Neon = 5,
}

/// Selectable behaviour for binary128 loops and products.
///
/// A zeroed value is the default: correctly rounded, plain accumulation,
/// blocked products, one thread, automatic tier, prefetch off, streaming off.
/// `share` is the element count per worker before a split.
/// Zero keeps the built-in floor, which leaves a short slice on the caller.
#[repr(C)]
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Binary128Opts {
    pub arith: u32,
    pub accumulate: u32,
    pub block: u32,
    pub threads: u32,
    pub tier: u32,
    pub prefetch: u32,
    pub streaming: u32,
    pub share: u32,
}

impl Default for Binary128Opts {
    fn default() -> Self {
        Self {
            arith: Arith::Correct as u32,
            accumulate: Acc::Plain as u32,
            block: Block::Blocked as u32,
            threads: 1,
            tier: Tier::Auto as u32,
            prefetch: 0,
            streaming: 0,
            share: 0,
        }
    }
}

impl Binary128Opts {
    pub const fn correct() -> Self {
        Self {
            arith: 0,
            accumulate: 0,
            block: 0,
            threads: 1,
            tier: 0,
            prefetch: 0,
            streaming: 0,
            share: 0,
        }
    }
}
