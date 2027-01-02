// MIT License
// Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>

//! Rank-invariant, bit-exact reproducible superaccumulator (`ReproAcc`).
//!
//! Solves parallel and distributed **rank indeterminism** (OpenMP, Rayon, MPI
//! `MPI_Allreduce`) where standard floating-point summation produces different
//! bit patterns depending on thread count, rank count, reduction-tree topology,
//! or scheduling order.
//!
//! # Mathematical Design
//!
//! Every finite IEEE 754 `binary64` number has the exact form
//! \((-1)^s \cdot m \cdot 2^e\) where \(0 \le m < 2^{53}\) and
//! \(-1074 \le e \le 971\) (covering both subnormals down to \(2^{-1074}\) and
//! normals up to \((2^{53}-1)\cdot 2^{971}\)). The entire exponent span is
//! \(971 + 53 - (-1074) = 2098\) bits.
//!
//! `ReproAcc` represents the exact mathematical sum in a fixed-size, stack-only,
//! `#[repr(C)]` signed radix-\(2^{32}\) superaccumulator of 67 `i64` limbs
//! (\(67 \times 32 = 2144 > 2098\) bits):
//! \[
//!   V = \sum_{k=0}^{66} \mathrm{bins}\[k\] \cdot 2^{32k - 1074}.
//! \]
//! Each `i64` limb holds a signed 32-bit digit plus 31 bits of lazy carry
//! headroom, absorbing about a million additions before a carry pass is required.
//!
//! Because integer limb addition is **strictly associative and commutative**,
//! `ReproAcc::merge` is an exact monoid homomorphism: for any permutation of
//! inputs, any thread/rank count \(P\), and any reduction tree,
//! `ReproAcc::finalize()` yields the **exact same correctly rounded `binary64`
//! bit pattern** (within \(0.5\,\mathrm{ULP}\) of the exact mathematical sum).
//!
//! # Speed
//!
//! Most sums do not need the accumulator. [`repro_sum`] and [`repro_dot`] add up in windows, where
//! the errors of floating-point additions are exact numbers (module `windows`). The accumulator
//! takes over where that does not settle the last bit. For slices it uses windows too, or tables
//! by exponent for numbers of very different sizes (module `deposit`).

mod deposit;
mod ifma;
mod vectors;
mod windows;

use crate::cert::decode_f64;
use crate::eig_cert::{TRIPLE_BASE, TRIPLE_LIMBS, add_exact_triple, add_f64_triple};
use crate::environment::in_default;
use crate::exact::{FULL_BASE, FULL_LIMBS, add_shifted, round_signed, round_words};
use crate::lanes::packed::{Eight, Job, dispatch, fused};
use alloc::boxed::Box;
use vectors::{Vector, Work, run, run_in_default};

/// Number of signed radix-\(2^{32}\) limbs covering all finite `binary64` values.
/// \(67 \times 32 = 2144\) bits \(> 2098\) bits required for \(2^{-1074}\) to \(2^{1024}\).
pub const REPRO_LIMBS: usize = 67;

/// Canonical wire byte length of a serialized [`ReproAcc`] (`67 * 8 + 4 + 4 + 8 = 552` bytes).
pub const REPRO_ACC_WIRE_BYTES: usize = REPRO_LIMBS * 8 + 16;

/// Canonical wire byte length of a serialized [`ExactTripleAcc`] (`100 * 8 + 16 = 816` bytes).
pub const EXACT_TRIPLE_ACC_WIRE_BYTES: usize = TRIPLE_LIMBS * 8 + 16;

/// Minimum exponent of a finite `binary64` significand (subnormal LSB = \(2^{-1074}\)).
const MIN_EXP: i32 = -1074;

/// Carry normalization cadence. An addition changes a limb by less than \(2^{41}\), so that no
/// `i64` limb gets close to \(2^{63}\) before.
const NORMALIZE_INTERVAL: u32 = 1 << 20;

/// Up to this many numbers or products go to the accumulator one by one.
const ONE_BY_ONE: usize = 16;

/// Canonical IEEE 754 quiet NaN bit pattern (sign 0, zero payload) so NaN
/// propagation is strictly order- and rank-independent across merges.
pub(crate) const CANONICAL_NAN_BITS: u64 = 0x7ff8_0000_0000_0000;

const FLAG_HAS_NAN: u32 = 1 << 0;
const FLAG_HAS_POS_INF: u32 = 1 << 1;
const FLAG_HAS_NEG_INF: u32 = 1 << 2;
const FLAG_HAS_POS_ZERO_OR_NONZERO: u32 = 1 << 3;
const FLAG_HAS_NEG_ZERO: u32 = 1 << 4;

/// The exponent field of `x`.
#[inline(always)]
fn field(x: f64) -> u64 {
    x.to_bits() << 1 >> 53
}

/// Fixed-size, `no_std`, `#[repr(C)]` bit-exact superaccumulator (552 bytes).
///
/// Safe to transmit verbatim over MPI (`MPI_BYTE` / custom `MPI_Op`) or merge
/// across threads with `ReproAcc::merge`.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ReproAcc {
    /// Signed radix-\(2^{32}\) limbs representing \(\sum_k \mathrm{bins}\[k\] \cdot 2^{32k - 1074}\).
    pub bins: [i64; REPRO_LIMBS],
    /// Pending unnormalized additions since the last carry pass.
    pub pending: u32,
    /// Bitmask of IEEE 754 special values observed (`NaN`, `+/-Inf`, `-0.0`).
    pub flags: u32,
    /// Canonical quiet NaN bit pattern (`0x7ff8_0000_0000_0000`) when `FLAG_HAS_NAN` is set.
    pub nan_bits: u64,
}

impl Default for ReproAcc {
    fn default() -> Self {
        Self::new()
    }
}

impl ReproAcc {
    /// Create a zero-initialized superaccumulator.
    #[inline]
    pub const fn new() -> Self {
        Self {
            bins: [0i64; REPRO_LIMBS],
            pending: 0,
            flags: 0,
            nan_bits: 0,
        }
    }

    /// Accumulate a single `binary64` value exactly.
    #[inline]
    pub fn add(&mut self, x: f64) {
        let bits = x.to_bits();
        let exp_bits = ((bits >> 52) & 0x7ff) as u32;

        // Fast path: finite normal binary64 (exp_bits in 1..=2046).
        // Wrapping sub maps 0 -> u32::MAX and 2047 -> 2046, catching both
        // specials and zeros/subnormals in a single unsigned comparison.
        let exp_m1 = exp_bits.wrapping_sub(1);
        if exp_m1 < 2046 {
            self.flags |= FLAG_HAS_POS_ZERO_OR_NONZERO;
            self.add_normal_unchecked(bits, exp_m1);
            self.count();
            return;
        }

        let frac = bits & ((1u64 << 52) - 1);
        let neg = (bits >> 63) != 0;

        if exp_bits == 0x7ff {
            if frac != 0 {
                self.nan_bits = CANONICAL_NAN_BITS;
                self.flags |= FLAG_HAS_NAN;
            } else if neg {
                self.flags |= FLAG_HAS_NEG_INF;
            } else {
                self.flags |= FLAG_HAS_POS_INF;
            }
            return;
        }

        if frac == 0 {
            if neg {
                self.flags |= FLAG_HAS_NEG_ZERO;
            } else {
                self.flags |= FLAG_HAS_POS_ZERO_OR_NONZERO;
            }
            return;
        }

        // Subnormal: value = (-1)^neg * frac * 2^{-1074}, bit_pos = 0 -> limb 0, shift 0.
        self.flags |= FLAG_HAS_POS_ZERO_OR_NONZERO;
        let lo = (frac & 0xffff_ffff) as i64;
        let mid = (frac >> 32) as i64;
        let sign_mask = (bits as i64) >> 63;
        self.bins[0] += (lo ^ sign_mask) - sign_mask;
        self.bins[1] += (mid ^ sign_mask) - sign_mask;
        self.count();
    }

    /// Branchless pure-64-bit exact accumulation for a finite normal `binary64`
    /// (`exp_m1 = exp_bits - 1` strictly in `0..2046`).
    #[inline(always)]
    fn add_normal_unchecked(&mut self, bits: u64, exp_m1: u32) {
        let limb = (exp_m1 >> 5) as usize; // 0..=63 => limb + 2 <= 65 < REPRO_LIMBS (67)
        let shift = exp_m1 & 31; // 0..=31
        let mant = (1u64 << 52) | (bits & 0x000f_ffff_ffff_ffff);
        // Pure 64-bit split of `(mant as u128) << shift` across 3 radix-2^32 limbs:
        // `32 - shift` is always in `1..=32` (< 64), so zero branches and zero u128!
        let lo = (mant << shift) & 0xffff_ffff;
        let upper = mant >> (32 - shift);
        let mid = upper & 0xffff_ffff;
        let hi = upper >> 32;
        let sign_mask = (bits as i64) >> 63;
        let slo = ((lo as i64) ^ sign_mask) - sign_mask;
        let smid = ((mid as i64) ^ sign_mask) - sign_mask;
        let shi = ((hi as i64) ^ sign_mask) - sign_mask;
        // Safety: exp_m1 < 2046 => limb <= 63 => limb + 2 <= 65 < REPRO_LIMBS (67).
        unsafe {
            *self.bins.get_unchecked_mut(limb) += slo;
            *self.bins.get_unchecked_mut(limb + 1) += smid;
            *self.bins.get_unchecked_mut(limb + 2) += shi;
        }
    }

    /// Counts an addition of less than `2^41` to each limb.
    #[inline(always)]
    fn count(&mut self) {
        self.pending = self.pending.wrapping_add(1);
        if self.pending >= NORMALIZE_INTERVAL {
            self.normalize();
        }
    }

    /// Accumulate an entire slice of `f64` values exactly.
    ///
    /// The result has the same bits as with one [`Self::add`] for each value. A slice takes far
    /// less time.
    #[inline]
    pub fn add_slice(&mut self, xs: &[f64]) {
        if xs.len() <= ONE_BY_ONE {
            for &x in xs {
                self.add(x);
            }
            return;
        }
        in_default(|| {
            // A sum is a negative zero only if all numbers are. Mostly the first one is not.
            self.flags |= if xs.iter().all(|x| x.to_bits() == vectors::SIGN) {
                FLAG_HAS_NEG_ZERO
            } else {
                FLAG_HAS_POS_ZERO_OR_NONZERO
            };
            run_in_default(AddAll { acc: self, xs });
        });
    }

    /// Accumulate a dot product slice pair `sum_i x[i] * y[i]` inside the fixed
    /// 67-limb `ReproAcc` window (`2^-1074` through `2^1069`).
    ///
    /// Exact for every product whose bits lie in that window, including `f64`
    /// overflow cancellation such as `f64::MAX * 2 - f64::MAX * 2`. Bits below
    /// `2^-1074` (for example `2^-1022 * 2^-53 = 2^-1075`) and bits at or above
    /// `2^1070` do not fit in this 552-byte layout. Use [`repro_dot`] for the
    /// full `2^-2148` lattice.
    #[inline]
    pub fn add_dot_slice(&mut self, x: &[f64], y: &[f64]) {
        let n = x.len().min(y.len());
        in_default(|| self.add_products(&x[..n], &y[..n], Self::add_prod_extreme));
    }

    /// Adds all products. Those that [`Self::add_ordinary_prod`] does not take go to `extreme`.
    /// This needs the default environment.
    fn add_products(&mut self, x: &[f64], y: &[f64], mut extreme: impl FnMut(&mut Self, f64, f64)) {
        const BLOCK: usize = 1024;
        let mut add = |acc: &mut Self, a, b| {
            if !acc.add_ordinary_prod(a, b) {
                extreme(acc, a, b);
            }
        };
        if x.len() <= ONE_BY_ONE || !fused() {
            for (&a, &b) in x.iter().zip(y) {
                add(self, a, b);
            }
            return;
        }
        let (mut high, mut low) = ([0.0; BLOCK + 8], [0.0; BLOCK + 8]);
        let mut at = 0;
        while at < x.len() {
            // No block has less than eight products.
            let left = x.len() - at;
            let count = if left > BLOCK + 8 { BLOCK } else { left };
            let (x, y) = (&x[at..at + count], &y[at..at + count]);
            let (high, low) = (&mut high[..count], &mut low[..count]);
            let products = Products {
                x,
                y,
                high: &mut *high,
                low: &mut *low,
            };
            if !dispatch(products) {
                for i in 0..count {
                    let (a, b) = (x[i], y[i]);
                    let is_zero = high[i] == 0.0 && (a == 0.0 || b == 0.0);
                    if !is_zero && !is_sum_of_two(high[i]) {
                        // These two change neither a sum nor the sign of a zero.
                        (high[i], low[i]) = (-0.0, 0.0);
                        add(self, a, b);
                    }
                }
            }
            self.add_slice(high);
            run_in_default(AddAll { acc: self, xs: low });
            at += count;
        }
    }

    /// Accumulate the exact product `a * b` into this 552-byte superaccumulator.
    ///
    /// A finite nonzero product is a signed integer mantissa (at most 106 bits)
    /// times a power of two, scattered into `bins[k] * 2^{32k - 1074}`. No
    /// `f64` multiply is performed, so the floating-point environment has no
    /// influence, and a product that overflows `f64::MAX` or underflows the
    /// `binary64` subnormal range still contributes every bit that lands in the
    /// limb window. The window is
    /// bit `0` = `2^-1074` through bit `2143` = `2^1069` (`67 * 32` bits).
    /// `f64::MAX * 2` has MSB exponent `1024` and fits; the top limb's extra
    /// `i64` bits are carry slack for the `2^20` normalize cadence, not more
    /// exponent range.
    ///
    /// Bits strictly below `2^-1074` are truncated. `2^-1022 * 2^-53 = 2^-1075`
    /// therefore contributes nothing, and two copies do not reconstruct the
    /// smallest subnormal. Bits at or above `2^1070` do not fit either and are
    /// recorded as `+/-inf`, so cancellation of those products is not exact.
    /// Both cases need [`repro_dot`], which accumulates on the full `2^-2148`
    /// lattice and rounds once.
    #[inline]
    pub fn add_prod(&mut self, a: f64, b: f64) {
        if !self.add_ordinary_prod(a, b) {
            // The compiler can turn a test for a zero into a comparison, which takes a subnormal
            // number for zero in some environments.
            in_default(|| self.add_prod_extreme(a, b));
        }
    }

    /// Adds `a * b` if both are normal numbers and no bit of the product is below the window or
    /// close to its top. Tells whether that is so.
    #[inline(always)]
    fn add_ordinary_prod(&mut self, a: f64, b: f64) -> bool {
        let [x, y] = [a.to_bits(), b.to_bits()];
        let [field_a, field_b] = [(x >> 52) as u32 & 0x7ff, (y >> 52) as u32 & 0x7ff];
        let normal = field_a.wrapping_sub(1).max(field_b.wrapping_sub(1)) < 2046;
        // The last bit of the product in the window. Its unit is 2^(field_a + field_b - 2150).
        let bit = (field_a + field_b).wrapping_sub(2150 - 1074);
        if !normal || bit >= 32 * (REPRO_LIMBS as u32 - 4) {
            return false;
        }
        let number = |bits: u64| (1 << 52 | bits & ((1 << 52) - 1)) as i64;
        let sign = (x ^ y) as i64 >> 63;
        let product = i128::from((number(x) ^ sign) - sign) * i128::from(number(y));
        // The product is below 2^106, and the shift to the right is at least 1.
        let (limb, left) = ((bit / 32) as usize, bit % 32);
        let rest = product >> (32 - left);
        let bins = &mut self.bins[limb..limb + 4];
        bins[0] += i64::from((product as u32) << left);
        bins[1] += i64::from(rest as u32);
        bins[2] += i64::from((rest >> 32) as u32);
        bins[3] += (rest >> 64) as i64;
        self.flags |= FLAG_HAS_POS_ZERO_OR_NONZERO;
        self.count();
        true
    }

    /// [`Self::add_prod`] for a zero, a subnormal number, an infinity or a NaN, and for a product
    /// that ends below the window or close to its top.
    #[cold]
    fn add_prod_extreme(&mut self, a: f64, b: f64) {
        if let Some(product) = simple_product(a, b) {
            return self.add(product);
        }
        self.flags |= FLAG_HAS_POS_ZERO_OR_NONZERO;
        let (na, ma, ea) = decode_f64(a);
        let (nb, mb, eb) = decode_f64(b);
        let bit = ea + eb - MIN_EXP;
        let product = u128::from(ma) * u128::from(mb);
        // Bits below the window are lost.
        let mut rest = product.checked_shr((-bit).max(0) as u32).unwrap_or(0);
        let bit = bit.max(0) as u32;
        if bit + (128 - rest.leading_zeros()) > 32 * REPRO_LIMBS as u32 {
            self.flags |= if na == nb {
                FLAG_HAS_POS_INF
            } else {
                FLAG_HAS_NEG_INF
            };
            return;
        }
        let mut left = bit % 32;
        for bin in &mut self.bins[(bit / 32) as usize..] {
            if rest == 0 {
                break;
            }
            let digit = i64::from((rest as u32) << left);
            *bin += if na == nb { digit } else { -digit };
            rest >>= 32 - left;
            left = 0;
        }
        self.count();
    }

    /// Accumulate the exact triple product `a * b * c` inside the 552-byte superaccumulator
    /// window (`2^-1074` through `2^1069`).
    ///
    /// Bits strictly below `2^-1074` are truncated and products whose MSB reaches or exceeds
    /// `2^1070` record `+/-inf`, matching [`Self::add_prod`]. Use [`ExactTripleAcc`] or
    /// [`exact_dot3`] for the full `2^-3222`..`2^3072` triple-product lattice.
    #[inline]
    pub fn add_prod3(&mut self, a: f64, b: f64, c: f64) {
        let [ba, bb, bc] = [a.to_bits(), b.to_bits(), c.to_bits()];
        let neg = ((ba ^ bb ^ bc) >> 63) != 0;
        if a.is_nan() || b.is_nan() || c.is_nan() {
            self.nan_bits = CANONICAL_NAN_BITS;
            self.flags |= FLAG_HAS_NAN;
            return;
        }
        let any_zero = (ba << 1) == 0 || (bb << 1) == 0 || (bc << 1) == 0;
        let any_inf = a.is_infinite() || b.is_infinite() || c.is_infinite();
        if any_inf {
            if any_zero {
                self.nan_bits = CANONICAL_NAN_BITS;
                self.flags |= FLAG_HAS_NAN;
            } else if neg {
                self.flags |= FLAG_HAS_NEG_INF;
            } else {
                self.flags |= FLAG_HAS_POS_INF;
            }
            return;
        }
        if any_zero {
            self.flags |= if neg {
                FLAG_HAS_NEG_ZERO
            } else {
                FLAG_HAS_POS_ZERO_OR_NONZERO
            };
            return;
        }
        self.flags |= FLAG_HAS_POS_ZERO_OR_NONZERO;
        let (_, ma, ea) = decode_f64(a);
        let (_, mb, eb) = decode_f64(b);
        let (_, mc, ec) = decode_f64(c);
        let ab = u128::from(ma) * u128::from(mb);
        let p0 = u128::from(ab as u64) * u128::from(mc);
        let p1 = u128::from((ab >> 64) as u64) * u128::from(mc) + (p0 >> 64);
        let mut words = [p0 as u64, p1 as u64, (p1 >> 64) as u64];
        let bit = ea + eb + ec - MIN_EXP;
        if bit < 0 {
            let shr = (-bit) as u32;
            if shr >= 192 {
                return;
            }
            let word_shift = (shr / 64) as usize;
            let bit_shift = shr % 64;
            let mut shifted = [0_u64; 3];
            for dst in 0..(3 - word_shift) {
                let lo = words[dst + word_shift] >> bit_shift;
                let hi = if bit_shift != 0 && dst + word_shift + 1 < 3 {
                    words[dst + word_shift + 1] << (64 - bit_shift)
                } else {
                    0
                };
                shifted[dst] = lo | hi;
            }
            words = shifted;
        }
        let bit_len = if words[2] != 0 {
            192 - words[2].leading_zeros()
        } else if words[1] != 0 {
            128 - words[1].leading_zeros()
        } else if words[0] != 0 {
            64 - words[0].leading_zeros()
        } else {
            return;
        };
        let start_bit = bit.max(0) as u32;
        if start_bit + bit_len > 32 * REPRO_LIMBS as u32 {
            self.flags |= if neg {
                FLAG_HAS_NEG_INF
            } else {
                FLAG_HAS_POS_INF
            };
            return;
        }
        let limb = (start_bit / 32) as usize;
        let left = start_bit % 32;
        let mut carry = 0_u64;
        let mut idx = limb;
        for &w in &words {
            let d0 = ((w & 0xffff_ffff) << left) | carry;
            let lo32 = (d0 & 0xffff_ffff) as i64;
            if lo32 != 0 && idx < REPRO_LIMBS {
                self.bins[idx] += if neg { -lo32 } else { lo32 };
            }
            carry = d0 >> 32;
            idx += 1;
            let d1 = ((w >> 32) << left) | carry;
            let hi32 = (d1 & 0xffff_ffff) as i64;
            if hi32 != 0 && idx < REPRO_LIMBS {
                self.bins[idx] += if neg { -hi32 } else { hi32 };
            }
            carry = d1 >> 32;
            idx += 1;
        }
        if carry != 0 && idx < REPRO_LIMBS {
            let c = carry as i64;
            self.bins[idx] += if neg { -c } else { c };
        }
        self.count();
    }

    /// Serialize this superaccumulator to its canonical 552-byte little-endian representation.
    ///
    /// Normalizes pending carries and canonicalizes NaN payloads first so any two mathematically
    /// equal accumulators emit identical bytes regardless of input ordering or thread schedule.
    #[must_use]
    pub fn to_bytes(&self) -> [u8; REPRO_ACC_WIRE_BYTES] {
        let mut norm = *self;
        norm.normalize();
        let mut out = [0_u8; REPRO_ACC_WIRE_BYTES];
        for (i, &limb) in norm.bins.iter().enumerate() {
            out[i * 8..(i + 1) * 8].copy_from_slice(&limb.to_le_bytes());
        }
        let base = REPRO_LIMBS * 8;
        out[base..base + 4].copy_from_slice(&0_u32.to_le_bytes());
        out[base + 4..base + 8].copy_from_slice(&norm.flags.to_le_bytes());
        let nan_bits = if (norm.flags & FLAG_HAS_NAN) != 0 {
            CANONICAL_NAN_BITS
        } else {
            0
        };
        out[base + 8..base + 16].copy_from_slice(&nan_bits.to_le_bytes());
        out
    }

    /// Deserialize a canonical 552-byte little-endian [`ReproAcc`] produced by [`Self::to_bytes`].
    #[must_use]
    pub fn from_bytes(bytes: &[u8; REPRO_ACC_WIRE_BYTES]) -> Self {
        let mut bins = [0_i64; REPRO_LIMBS];
        for (i, slot) in bins.iter_mut().enumerate() {
            let mut b = [0_u8; 8];
            b.copy_from_slice(&bytes[i * 8..(i + 1) * 8]);
            *slot = i64::from_le_bytes(b);
        }
        let base = REPRO_LIMBS * 8;
        let mut u4 = [0_u8; 4];
        u4.copy_from_slice(&bytes[base..base + 4]);
        let pending = u32::from_le_bytes(u4);
        u4.copy_from_slice(&bytes[base + 4..base + 8]);
        let flags = u32::from_le_bytes(u4);
        let mut u8b = [0_u8; 8];
        u8b.copy_from_slice(&bytes[base + 8..base + 16]);
        let nan_bits = if (flags & FLAG_HAS_NAN) != 0 {
            CANONICAL_NAN_BITS
        } else {
            let _ = u64::from_le_bytes(u8b);
            0
        };
        let mut acc = Self {
            bins,
            pending,
            flags,
            nan_bits,
        };
        if acc.pending != 0 {
            acc.normalize();
        }
        acc
    }

    /// Deserialize a [`ReproAcc`] from a byte slice, returning `None` if `bytes.len() != 552`.
    #[must_use]
    pub fn from_bytes_slice(bytes: &[u8]) -> Option<Self> {
        let arr: &[u8; REPRO_ACC_WIRE_BYTES] = bytes.try_into().ok()?;
        Some(Self::from_bytes(arr))
    }

    /// Propagate signed carries across all 67 limbs so every limb lies in `[0, 2^32)`
    /// (except the top limb which carries the overall sign).
    pub fn normalize(&mut self) {
        let mut carry: i64 = 0;
        for limb in &mut self.bins[..REPRO_LIMBS - 1] {
            let v = *limb + carry;
            // Arithmetic right shift extracts floor(v / 2^32); remainder is in [0, 2^32 - 1].
            carry = v >> 32;
            *limb = v & 0xffff_ffff;
        }
        self.bins[REPRO_LIMBS - 1] += carry;
        self.pending = 0;
    }

    /// Associatively and commutatively merge `other` into `self`.
    ///
    /// Produces the exact same mathematical state regardless of merge order or
    /// reduction tree topology. NaNs are canonicalized to `0x7ff8_0000_0000_0000`
    /// so merges remain strictly commutative even across distinct NaN payloads.
    pub fn merge(&mut self, other: &Self) {
        self.flags |= other.flags;
        if (self.flags & FLAG_HAS_NAN) != 0 {
            self.nan_bits = CANONICAL_NAN_BITS;
        }

        // Normalize beforehand if combined pending counts could threaten i64 headroom.
        if (self.pending as u64) + (other.pending as u64) >= (NORMALIZE_INTERVAL as u64) {
            self.normalize();
        }
        for i in 0..REPRO_LIMBS {
            self.bins[i] += other.bins[i];
        }
        self.pending = self.pending.saturating_add(other.pending);
        if self.pending >= NORMALIZE_INTERVAL {
            self.normalize();
        }
    }

    /// Associatively merge a slice of partial [`ReproAcc`] superaccumulators into `self`.
    pub fn merge_slice(&mut self, others: &[Self]) {
        for other in others {
            self.merge_counted(other);
        }
    }

    /// Deserialize and associatively merge canonical 552-byte [`ReproAcc`] wire blobs into `self`.
    ///
    /// [`Self::try_merge_wire`] checks blobs that come from another process.
    pub fn merge_wire_slices(&mut self, blobs: &[[u8; REPRO_ACC_WIRE_BYTES]]) {
        for blob in blobs {
            let other = Self::from_bytes(blob);
            self.merge_counted(&other);
        }
    }

    /// [`Self::merge`] that counts a normalized operand, whose `pending` is zero, so that long
    /// runs of merges carry between limbs.
    fn merge_counted(&mut self, other: &Self) {
        self.merge(other);
        self.pending = self.pending.saturating_add(1);
        if self.pending >= NORMALIZE_INTERVAL {
            self.normalize();
        }
    }

    /// Merges consecutive canonical blobs, as [`Self::to_bytes`] writes them.
    ///
    /// # Errors
    /// Returns the index of the first blob that is cut off or not canonical. `self` is then
    /// unchanged.
    pub fn try_merge_wire(&mut self, bytes: &[u8]) -> Result<(), usize> {
        let (blobs, rest) = bytes.as_chunks::<REPRO_ACC_WIRE_BYTES>();
        for (i, blob) in blobs.iter().enumerate() {
            if !Self::is_canonical(blob) {
                return Err(i);
            }
        }
        if !rest.is_empty() {
            return Err(blobs.len());
        }
        self.merge_wire_slices(blobs);
        Ok(())
    }

    fn is_canonical(blob: &[u8; REPRO_ACC_WIRE_BYTES]) -> bool {
        const ALL: u32 = FLAG_HAS_NAN
            | FLAG_HAS_POS_INF
            | FLAG_HAS_NEG_INF
            | FLAG_HAS_POS_ZERO_OR_NONZERO
            | FLAG_HAS_NEG_ZERO;
        let acc = Self::from_bytes(blob);
        let digits = acc.bins[..REPRO_LIMBS - 1]
            .iter()
            .all(|&d| (0..1 << 32).contains(&d));
        let top = acc.bins[REPRO_LIMBS - 1].unsigned_abs() < 1 << 40;
        digits && top && acc.flags & !ALL == 0 && acc.to_bytes() == *blob
    }

    /// Adds `mantissa * 2^exp` exactly. Returns `false` and adds nothing if a bit of that
    /// number lies outside `[2^-1074, 2^1060)`.
    ///
    /// This takes in fixed-point partial sums that another device computed.
    pub fn add_scaled(&mut self, mantissa: i128, exp: i32) -> bool {
        if mantissa == 0 {
            self.flags |= FLAG_HAS_POS_ZERO_OR_NONZERO;
            return true;
        }
        let magnitude = mantissa.unsigned_abs();
        let low = i64::from(exp) + i64::from(magnitude.trailing_zeros());
        let high = i64::from(exp) + i64::from(128 - magnitude.leading_zeros());
        if low < i64::from(MIN_EXP) || high > 1060 {
            return false;
        }
        let shift = magnitude.trailing_zeros();
        let mut rest = magnitude >> shift;
        let bit = (low - i64::from(MIN_EXP)) as u32;
        let mut left = bit % 32;
        for bin in &mut self.bins[(bit / 32) as usize..] {
            if rest == 0 {
                break;
            }
            let digit = i64::from((rest as u32) << left);
            *bin += if mantissa < 0 { -digit } else { digit };
            rest >>= 32 - left;
            left = 0;
        }
        self.flags |= FLAG_HAS_POS_ZERO_OR_NONZERO;
        self.count();
        true
    }

    /// The tightest binary64 interval around the exact sum. An exact binary64 sum gives a
    /// point. Infinities and NaNs give the interval of [`Self::finalize`].
    #[must_use]
    pub fn enclosure(&self) -> crate::cert::Interval {
        let nearest = self.finalize();
        if !nearest.is_finite() {
            return if self.infinity_or_nan().is_some() {
                crate::cert::Interval::point(nearest)
            } else if nearest > 0.0 {
                crate::cert::Interval::new(f64::MAX, f64::INFINITY)
            } else {
                crate::cert::Interval::new(f64::NEG_INFINITY, -f64::MAX)
            };
        }
        let mut rest = *self;
        rest.normalize();
        rest.add(-nearest);
        let r = rest.rounded();
        if r > 0.0 {
            crate::cert::Interval::new(nearest, nearest.next_up())
        } else if r < 0.0 {
            crate::cert::Interval::new(nearest.next_down(), nearest)
        } else {
            crate::cert::Interval::point(nearest)
        }
    }

    /// Correctly round the exact superaccumulator value to IEEE 754 `binary64`
    /// (round-to-nearest-even).
    pub fn finalize(&self) -> f64 {
        if let Some(sum) = self.infinity_or_nan() {
            return sum;
        }
        let sum = self.rounded();
        let all_negative_zeros =
            self.flags & (FLAG_HAS_NEG_ZERO | FLAG_HAS_POS_ZERO_OR_NONZERO) == FLAG_HAS_NEG_ZERO;
        if sum.to_bits() == 0 && all_negative_zeros {
            return -0.0;
        }
        sum
    }

    /// The sum, if a summand is an infinity or a NaN.
    #[inline]
    fn infinity_or_nan(&self) -> Option<f64> {
        const BOTH: u32 = FLAG_HAS_POS_INF | FLAG_HAS_NEG_INF;
        if self.flags & FLAG_HAS_NAN != 0 {
            return Some(f64::from_bits(CANONICAL_NAN_BITS));
        }
        match self.flags & BOTH {
            0 => None,
            FLAG_HAS_POS_INF => Some(f64::INFINITY),
            FLAG_HAS_NEG_INF => Some(f64::NEG_INFINITY),
            _ => Some(f64::from_bits(CANONICAL_NAN_BITS)),
        }
    }

    /// The number that the limbs stand for, rounded once.
    fn rounded(&self) -> f64 {
        let is_zero = |limbs: &[i64; 8]| limbs.iter().fold(0, |all, limb| all | limb) == 0;
        // Most limbs are zeros.
        let (mut limbs, mut exp) = (&self.bins[..], MIN_EXP);
        while let Some((below, top)) = limbs.split_last_chunk::<8>()
            && is_zero(top)
        {
            limbs = below;
        }
        while let Some((bottom, above)) = limbs.split_first_chunk::<8>()
            && is_zero(bottom)
        {
            (limbs, exp) = (above, exp + 8 * 32);
        }
        // Two limbs for each word, one word for a last limb, and one for the sign.
        let mut words = [0; REPRO_LIMBS / 2 + 2];
        let (pairs, last) = limbs.as_chunks::<2>();
        let mut carry = 0_i128;
        for (word, &[low, high]) in words.iter_mut().zip(pairs) {
            carry += i128::from(low) + (i128::from(high) << 32);
            *word = carry as u64;
            carry >>= 64;
        }
        carry += last.iter().copied().map(i128::from).sum::<i128>();
        let count = pairs.len() + 2;
        words[count - 2] = carry as u64;
        words[count - 1] = (carry >> 64) as u64;
        round_words(words[..count].iter().copied(), exp)
    }
}

/// Adds all numbers to the limbs of `acc`, and notes infinities and NaNs. The signs of zeros do
/// not count. This needs the default environment.
struct AddAll<'a> {
    acc: &'a mut ReproAcc,
    xs: &'a [f64],
}

impl Work for AddAll<'_> {
    type Out = ();
    #[inline(always)]
    fn run<V: Vector<8>, S: Vector<1>, const A: usize>(self) {
        use windows::CHUNK;
        let Self { acc, mut xs } = self;
        // So many chunks go to the tables before windows get another try.
        let mut chunks = 1;
        while !xs.is_empty() {
            let (chunk, rest) = xs.split_at(xs.len().min(CHUNK));
            if let Some(sums) = windows::exact_sums::<V, 8, A>(chunk) {
                for sum in sums {
                    if sum != 0.0 {
                        acc.add(sum);
                    }
                }
                (xs, chunks) = (rest, 1);
            } else {
                let (now, rest) = xs.split_at(xs.len().min(chunks * CHUNK));
                deposit::deposit(acc, now);
                (xs, chunks) = (rest, (2 * chunks).min(deposit::MOST / CHUNK));
            }
        }
    }
}

/// Whether a product that rounds to `high` is the sum of `high` and another number.
#[inline(always)]
fn is_sum_of_two(high: f64) -> bool {
    (54..2047).contains(&field(high))
}

/// Writes each product as the sum of two numbers. The result tells whether [`is_sum_of_two`] holds
/// for all of them. All slices have the same length, and at least eight numbers. The CPU must
/// have a fused multiply-add.
struct Products<'a> {
    x: &'a [f64],
    y: &'a [f64],
    high: &'a mut [f64],
    low: &'a mut [f64],
}

impl Job for Products<'_> {
    type Out = bool;
    #[inline(always)]
    fn run<E: Eight>(self) -> bool {
        let Self { x, y, high, low } = self;
        let mut exact = true;
        let mut at = 0;
        while at < x.len() {
            // The last eight products can come a second time.
            let i = at.min(x.len() - 8);
            let (Some(xc), Some(yc), Some(hc), Some(lc)) = (
                x[i..].first_chunk(),
                y[i..].first_chunk(),
                high[i..].first_chunk_mut(),
                low[i..].first_chunk_mut(),
            ) else {
                break;
            };
            let (h, l) = E::load(xc).two_prod(E::load(yc));
            h.store(hc);
            l.store(lc);
            for &h in &*hc {
                exact &= is_sum_of_two(h);
            }
            at += 8;
        }
        exact
    }
}

/// `a * b` if it is a zero, an infinity or a NaN because `a` or `b` is. This raises no exception.
#[inline]
fn simple_product(a: f64, b: f64) -> Option<f64> {
    const INFINITY: u64 = 0x7ff << 52;
    let [x, y] = [a, b].map(|x| x.to_bits() & !vectors::SIGN);
    let (least, most) = (x.min(y), x.max(y));
    let product = match (least, most) {
        (1.., INFINITY) => f64::INFINITY,
        (_, INFINITY..) => f64::NAN,
        (0, _) => 0.0,
        _ => return None,
    };
    let negative = (a.to_bits() ^ b.to_bits()) & vectors::SIGN != 0;
    Some(if negative { -product } else { product })
}

/// The sum of these numbers, rounded once, if it is no zero and windows can settle it.
#[derive(Clone, Copy)]
struct Sum<'a>(&'a [f64]);

impl Work for Sum<'_> {
    type Out = Option<f64>;
    #[inline(always)]
    fn run<V: Vector<8>, S: Vector<1>, const A: usize>(self) -> Option<f64> {
        let xs = self.0;
        match *xs {
            [] => None,
            [x] => windows::pair::<S>(x, -0.0),
            [x, y] => windows::pair::<S>(x, y),
            _ if xs.len() <= 5 => windows::few::<S, 1>(xs),
            _ if xs.len() <= windows::FEW => windows::few::<V, 8>(xs),
            _ => windows::certified::<V, 8, A, false>(xs, xs),
        }
    }
}

/// The dot product of two slices of the same length, rounded once, if it is no zero and windows
/// can settle it.
#[derive(Clone, Copy)]
struct Dot<'a>(&'a [f64], &'a [f64]);

impl Work for Dot<'_> {
    type Out = Option<f64>;
    #[inline(always)]
    fn run<V: Vector<8>, S: Vector<1>, const A: usize>(self) -> Option<f64> {
        let Self(x, y) = self;
        if !V::subnormals_count() {
            return None;
        }
        match x.len() {
            0..=5 => windows::few_products::<S, 1>(x, y),
            6..=windows::FEW => windows::few_products::<V, 8>(x, y),
            _ => windows::certified::<V, 8, A, true>(x, y),
        }
    }
}

/// Bit-exact, rank-invariant reproducible summation of `xs`.
///
/// Guarantees identical IEEE 754 `binary64` bits for every permutation of `xs`
/// and every parallel/MPI partition of `xs`. Any NaN input produces the
/// canonical quiet NaN (`0x7ff8_0000_0000_0000`).
///
/// Sums in windows with exact errors decide most cases. The accumulator adds up the others.
#[inline]
pub fn repro_sum(xs: &[f64]) -> f64 {
    match run(Sum(xs)) {
        Some(sum) => sum,
        None => accumulated_sum(xs),
    }
}

/// [`repro_sum`] with the accumulator alone.
#[cold]
#[inline(never)]
fn accumulated_sum(xs: &[f64]) -> f64 {
    let mut acc = ReproAcc::new();
    acc.add_slice(xs);
    acc.finalize()
}

/// Bit-exact, rank-invariant reproducible dot product of `x` and `y`.
///
/// Exact across the full finite `binary64` exponent range (including subnormal
/// product accumulation such as `2^-1022 * 2^-53` and overflow cancellation
/// such as `f64::MAX * 2 - f64::MAX * 2 + f64::MAX`), rounding once to
/// nearest-even. Ordinary products execute on the fast SIMD `ReproAcc` path
/// with zero heap allocation; rare extreme-exponent products use a lazy exact
/// base-`2^-2148` accumulator merged before final rounding. Any NaN produces
/// the canonical quiet NaN (`0x7ff8_0000_0000_0000`).
///
/// Sums in windows with a bound of their error decide most cases. The accumulator adds up the
/// others.
#[inline]
pub fn repro_dot(x: &[f64], y: &[f64]) -> f64 {
    debug_assert_eq!(x.len(), y.len());
    let n = x.len().min(y.len());
    let (x, y) = (&x[..n], &y[..n]);
    // Without a fused multiply-add of the CPU, integers are faster.
    let dot = if fused() { run(Dot(x, y)) } else { None };
    match dot.or_else(|| ifma::dot(x, y)) {
        Some(dot) => dot,
        None => in_default(|| accumulated_dot(x, y)),
    }
}

/// Full-range, `no_std`, `#[repr(C)]` exact 3-factor superaccumulator (`816` bytes).
///
/// Represents exact sums of finite `binary64` values, products, and triple products `a * b * c`
/// across the entire `2^-3222 .. 2^3072` lattice (`100` two's-complement `u64` words) with zero
/// truncation and zero overflow. Supports strictly associative and commutative [`Self::merge`]
/// and canonical little-endian byte serialization for Rayon and MPI reductions.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ExactTripleAcc {
    /// Signed two's-complement 6400-bit integer in units of `2^-3222`.
    pub words: [u64; TRIPLE_LIMBS],
    /// Bitmask of IEEE 754 special values observed (`NaN`, `+/-Inf`, `-0.0`).
    pub flags: u32,
    /// Zero-padded alignment field reserved for wire compatibility.
    pub reserved: u32,
    /// Canonical quiet NaN bit pattern (`0x7ff8_0000_0000_0000`) when `FLAG_HAS_NAN` is set.
    pub nan_bits: u64,
}

impl Default for ExactTripleAcc {
    fn default() -> Self {
        Self::new()
    }
}

impl ExactTripleAcc {
    /// Create a zero-initialized full-range 3-factor exact accumulator.
    #[inline]
    #[must_use]
    pub const fn new() -> Self {
        Self {
            words: [0_u64; TRIPLE_LIMBS],
            flags: 0,
            reserved: 0,
            nan_bits: 0,
        }
    }

    /// Accumulate a single `binary64` value exactly.
    #[inline]
    pub fn add(&mut self, x: f64) {
        if x.is_nan() {
            self.nan_bits = CANONICAL_NAN_BITS;
            self.flags |= FLAG_HAS_NAN;
            return;
        }
        if x.is_infinite() {
            self.flags |= if x.is_sign_negative() {
                FLAG_HAS_NEG_INF
            } else {
                FLAG_HAS_POS_INF
            };
            return;
        }
        if x == 0.0 {
            self.flags |= if x.is_sign_negative() {
                FLAG_HAS_NEG_ZERO
            } else {
                FLAG_HAS_POS_ZERO_OR_NONZERO
            };
            return;
        }
        self.flags |= FLAG_HAS_POS_ZERO_OR_NONZERO;
        add_f64_triple(&mut self.words, x);
    }

    /// Accumulate the exact 2-factor product `a * b`.
    #[inline]
    pub fn add_prod(&mut self, a: f64, b: f64) {
        self.add_prod3(a, b, 1.0);
    }

    /// Accumulate the exact 3-factor product `a * b * c` across the full IEEE 754 exponent range.
    #[inline]
    pub fn add_prod3(&mut self, a: f64, b: f64, c: f64) {
        let [ba, bb, bc] = [a.to_bits(), b.to_bits(), c.to_bits()];
        let neg = ((ba ^ bb ^ bc) >> 63) != 0;
        if a.is_nan() || b.is_nan() || c.is_nan() {
            self.nan_bits = CANONICAL_NAN_BITS;
            self.flags |= FLAG_HAS_NAN;
            return;
        }
        let any_zero = (ba << 1) == 0 || (bb << 1) == 0 || (bc << 1) == 0;
        let any_inf = a.is_infinite() || b.is_infinite() || c.is_infinite();
        if any_inf {
            if any_zero {
                self.nan_bits = CANONICAL_NAN_BITS;
                self.flags |= FLAG_HAS_NAN;
            } else if neg {
                self.flags |= FLAG_HAS_NEG_INF;
            } else {
                self.flags |= FLAG_HAS_POS_INF;
            }
            return;
        }
        if any_zero {
            self.flags |= if neg {
                FLAG_HAS_NEG_ZERO
            } else {
                FLAG_HAS_POS_ZERO_OR_NONZERO
            };
            return;
        }
        self.flags |= FLAG_HAS_POS_ZERO_OR_NONZERO;
        add_exact_triple(&mut self.words, a, b, c);
    }

    /// Accumulate `sum_i a[i] * b[i] * c[i]` over slices of equal length.
    ///
    /// # Panics
    /// Panics if the three slices do not have equal lengths.
    #[inline]
    pub fn add_dot3_slice(&mut self, a: &[f64], b: &[f64], c: &[f64]) {
        assert_eq!(
            a.len(),
            b.len(),
            "ExactTripleAcc::add_dot3_slice: a/b len mismatch"
        );
        assert_eq!(
            a.len(),
            c.len(),
            "ExactTripleAcc::add_dot3_slice: a/c len mismatch"
        );
        for ((&x, &y), &z) in a.iter().zip(b.iter()).zip(c.iter()) {
            self.add_prod3(x, y, z);
        }
    }

    /// Associatively and commutatively merge `other` into `self`.
    #[inline]
    pub fn merge(&mut self, other: &Self) {
        self.flags |= other.flags;
        if (self.flags & FLAG_HAS_NAN) != 0 {
            self.nan_bits = CANONICAL_NAN_BITS;
        }
        let mut carry = 0_u128;
        for i in 0..TRIPLE_LIMBS {
            let sum = u128::from(self.words[i]) + u128::from(other.words[i]) + carry;
            self.words[i] = sum as u64;
            carry = sum >> 64;
        }
    }

    /// Merges every accumulator of `others` into `self`.
    pub fn merge_slice(&mut self, others: &[Self]) {
        for other in others {
            self.merge(other);
        }
    }

    /// The tightest binary64 interval around the exact sum, as [`ReproAcc::enclosure`].
    #[must_use]
    pub fn enclosure(&self) -> crate::cert::Interval {
        use crate::cert::Interval;
        let nearest = self.finalize();
        if self.flags & (FLAG_HAS_NAN | FLAG_HAS_POS_INF | FLAG_HAS_NEG_INF) != 0 {
            return Interval::point(nearest);
        }
        if nearest.is_infinite() {
            return if nearest > 0.0 {
                Interval::new(f64::MAX, f64::INFINITY)
            } else {
                Interval::new(f64::NEG_INFINITY, -f64::MAX)
            };
        }
        let mut rest = *self;
        rest.add(-nearest);
        if (rest.words[TRIPLE_LIMBS - 1] as i64) < 0 {
            Interval::new(nearest.next_down(), nearest)
        } else if rest.words.iter().any(|&w| w != 0) {
            Interval::new(nearest, nearest.next_up())
        } else {
            Interval::point(nearest)
        }
    }

    /// Correctly round the exact accumulated value once to nearest-even IEEE 754 `binary64`.
    #[must_use]
    pub fn finalize(&self) -> f64 {
        const BOTH: u32 = FLAG_HAS_POS_INF | FLAG_HAS_NEG_INF;
        if (self.flags & FLAG_HAS_NAN) != 0 {
            return f64::from_bits(CANONICAL_NAN_BITS);
        }
        match self.flags & BOTH {
            FLAG_HAS_POS_INF => return f64::INFINITY,
            FLAG_HAS_NEG_INF => return f64::NEG_INFINITY,
            BOTH => return f64::from_bits(CANONICAL_NAN_BITS),
            _ => {}
        }
        let sum = round_signed(self.words, TRIPLE_BASE);
        let all_negative_zeros =
            self.flags & (FLAG_HAS_NEG_ZERO | FLAG_HAS_POS_ZERO_OR_NONZERO) == FLAG_HAS_NEG_ZERO;
        if sum.to_bits() == 0 && all_negative_zeros {
            return -0.0;
        }
        sum
    }

    /// Serialize this accumulator to its canonical 816-byte little-endian representation.
    #[must_use]
    pub fn to_bytes(&self) -> [u8; EXACT_TRIPLE_ACC_WIRE_BYTES] {
        let mut out = [0_u8; EXACT_TRIPLE_ACC_WIRE_BYTES];
        for (i, &w) in self.words.iter().enumerate() {
            out[i * 8..(i + 1) * 8].copy_from_slice(&w.to_le_bytes());
        }
        let base = TRIPLE_LIMBS * 8;
        out[base..base + 4].copy_from_slice(&self.flags.to_le_bytes());
        out[base + 4..base + 8].copy_from_slice(&0_u32.to_le_bytes());
        let nan_bits = if (self.flags & FLAG_HAS_NAN) != 0 {
            CANONICAL_NAN_BITS
        } else {
            0
        };
        out[base + 8..base + 16].copy_from_slice(&nan_bits.to_le_bytes());
        out
    }

    /// Deserialize a canonical 816-byte little-endian [`ExactTripleAcc`].
    #[must_use]
    pub fn from_bytes(bytes: &[u8; EXACT_TRIPLE_ACC_WIRE_BYTES]) -> Self {
        let mut words = [0_u64; TRIPLE_LIMBS];
        for (i, slot) in words.iter_mut().enumerate() {
            let mut b = [0_u8; 8];
            b.copy_from_slice(&bytes[i * 8..(i + 1) * 8]);
            *slot = u64::from_le_bytes(b);
        }
        let base = TRIPLE_LIMBS * 8;
        let mut u4 = [0_u8; 4];
        u4.copy_from_slice(&bytes[base..base + 4]);
        let flags = u32::from_le_bytes(u4);
        let nan_bits = if (flags & FLAG_HAS_NAN) != 0 {
            CANONICAL_NAN_BITS
        } else {
            0
        };
        Self {
            words,
            flags,
            reserved: 0,
            nan_bits,
        }
    }

    /// Deserialize an [`ExactTripleAcc`] from a byte slice, returning `None` if `bytes.len() != 816`.
    #[must_use]
    pub fn from_bytes_slice(bytes: &[u8]) -> Option<Self> {
        let arr: &[u8; EXACT_TRIPLE_ACC_WIRE_BYTES] = bytes.try_into().ok()?;
        Some(Self::from_bytes(arr))
    }
}

/// Rank-invariant, single-rounded exact 3-factor dot product `sum_i a[i] * b[i] * c[i]`.
///
/// Exact across the entire finite IEEE 754 `binary64` exponent range including extreme overflow
/// cancellation (`f64::MAX^3 - f64::MAX^3`) and subnormal triple products (`2^-3222`).
///
/// # Panics
/// Panics if `a.len() != b.len()` or `a.len() != c.len()`.
#[must_use]
pub fn exact_dot3(a: &[f64], b: &[f64], c: &[f64]) -> f64 {
    let mut acc = ExactTripleAcc::new();
    acc.add_dot3_slice(a, b, c);
    acc.finalize()
}

/// The exact sum of the products `x[i] * y[i]`. The second part has those products that the
/// accumulator cannot hold, as a signed integer in units of `2^FULL_BASE`. This needs the default
/// environment.
pub(crate) fn exact_products(x: &[f64], y: &[f64]) -> (ReproAcc, Option<Box<[u64; FULL_LIMBS]>>) {
    let mut acc = ReproAcc::new();
    // The sum of all products that `acc` cannot take, times `2^-FULL_BASE`.
    let mut others: Option<Box<[u64; FULL_LIMBS]>> = None;
    acc.add_products(x, y, |acc, a, b| {
        if let Some(product) = simple_product(a, b) {
            return acc.add(product);
        }
        acc.flags |= FLAG_HAS_POS_ZERO_OR_NONZERO;
        let (na, ma, ea) = decode_f64(a);
        let (nb, mb, eb) = decode_f64(b);
        let product = i128::from(ma) * i128::from(mb);
        let others = others.get_or_insert_with(|| Box::new([0; FULL_LIMBS]));
        let term = if na == nb { product } else { -product };
        add_shifted(others, term, (ea + eb - FULL_BASE) as usize);
    });
    (acc, others)
}

/// [`repro_dot`] with the accumulator alone. This needs the default environment.
#[cold]
#[inline(never)]
fn accumulated_dot(x: &[f64], y: &[f64]) -> f64 {
    let (acc, others) = exact_products(x, y);
    let Some(mut sum) = others else {
        return acc.finalize();
    };
    if let Some(sum) = acc.infinity_or_nan() {
        return sum;
    }
    for (k, &limb) in acc.bins.iter().enumerate() {
        add_shifted(
            &mut sum,
            i128::from(limb),
            (MIN_EXP - FULL_BASE) as usize + 32 * k,
        );
    }
    round_signed(*sum, FULL_BASE)
}

/// One [`repro_dot`] per row. `x` and `y` are C-contiguous `rows × width`.
///
/// An empty width writes zeros. Each row is the scalar kernel, so the bits match.
pub fn repro_dot_rows(x: &[f64], y: &[f64], width: usize, out: &mut [f64]) {
    assert_eq!(x.len(), y.len(), "repro_dot_rows: slice lengths differ");
    if width == 0 {
        out.fill(0.0);
        return;
    }
    assert_eq!(
        x.len(),
        out.len() * width,
        "repro_dot_rows: length mismatch"
    );
    let rows = x.chunks_exact(width).zip(y.chunks_exact(width));
    for (slot, (x, y)) in out.iter_mut().zip(rows) {
        *slot = repro_dot(x, y);
    }
}

#[cfg(test)]
mod tests {
    use super::vectors::{OnLanes, SIGN};
    use super::*;
    use crate::cert::{exact_dot_f64, exact_sum_f64};
    use crate::lanes::packed::testing::{Bits, on_every_isa};
    use alloc::vec::Vec;

    /// The results of some work for each kind of vector that this CPU has.
    pub(in crate::repro) fn on_every_vector<W: Work + Copy>(
        work: W,
    ) -> Vec<(&'static str, W::Out)> {
        let all = on_every_isa(OnLanes(work)).into_iter();
        #[cfg(all(feature = "std", target_arch = "x86_64"))]
        let all = all.chain(vectors::x86::exist().then(|| {
            // Safety: the CPU has these vectors.
            let result = unsafe { vectors::x86::run(work) };
            ("AVX-512F with a rounding of its own", result)
        }));
        all.collect()
    }

    const KINDS: usize = 44;

    /// `n` numbers of one of the [`KINDS`].
    fn numbers(bits: &mut Bits, n: usize, kind: usize) -> Vec<f64> {
        let two = |exponent: usize| f64::from_bits((1023 + exponent as u64) << 52);
        let mut number = |i: usize| match kind % 11 {
            0 => bits.number(0),
            1 => bits.number(20),
            2 => bits.number(60),
            3 => bits.number(1022),
            // Subnormal numbers and the smallest normal ones.
            4 => f64::from_bits(bits.next() & (SIGN | ((1 << 54) - 1))),
            // The largest ones.
            5 => f64::from_bits((2044 + bits.next() % 3) << 52 | bits.next() & !vectors::FIELD),
            // Zeros of both signs, and few other numbers.
            6 if !bits.next().is_multiple_of(8) => f64::from_bits(bits.next() & SIGN),
            // The largest numbers come last.
            7 => bits.number(1) * two(i / 16),
            // Sums that lie half way between two numbers.
            8 if i == n / 2 => two(54),
            8 => (bits.next() % 17) as f64 - 8.0,
            // Sums that no rounding changes.
            9 => ((bits.next() % 2001) as f64 - 1000.0) / two(30),
            _ => bits.number(150),
        };
        let mut x: Vec<f64> = (0..n).map(&mut number).collect();
        if kind % 11 == 10 {
            // The second half takes back the first one, but for one last bit.
            for i in n / 2..n / 2 * 2 {
                x[i] = -x[i - n / 2];
            }
            x[0] = x[0].next_up();
        }
        let mut put = |special: f64| x[bits.next() as usize % n] = special;
        match kind / 11 {
            1 => put(f64::from_bits(0x7ff8_0000_0000_0042)),
            2 => put(f64::NEG_INFINITY),
            3 => {
                put(f64::INFINITY);
                put(f64::NEG_INFINITY);
            }
            _ => {}
        }
        x
    }

    /// The sum of numbers or products that come one by one.
    fn one_by_one(x: &[f64], y: Option<&[f64]>) -> ReproAcc {
        let mut acc = ReproAcc::new();
        for (i, &x) in x.iter().enumerate() {
            match y {
                Some(y) => acc.add_prod(x, y[i]),
                None => acc.add(x),
            }
        }
        acc.normalize();
        acc
    }

    /// [`AddAll`] for an accumulator of its own.
    #[derive(Clone, Copy)]
    struct Accumulated<'a>(&'a [f64]);

    impl Work for Accumulated<'_> {
        type Out = ReproAcc;
        #[inline(always)]
        fn run<V: Vector<8>, S: Vector<1>, const A: usize>(self) -> ReproAcc {
            let (mut acc, xs) = (ReproAcc::new(), self.0);
            AddAll { acc: &mut acc, xs }.run::<V, S, A>();
            acc.normalize();
            acc
        }
    }

    #[test]
    fn every_kind_of_vector_gives_the_same_digits() {
        let mut bits = Bits(12);
        for n in (1..=80).chain([200, 1000, 2047, 2048, 2049, 2090, 9000]) {
            for kind in 0..KINDS {
                let x = numbers(&mut bits, n, kind);
                let other = bits.next() as usize % 3;
                let y = numbers(&mut bits, n, other);
                let want = one_by_one(&x, None);
                for (name, acc) in on_every_vector(Accumulated(&x)) {
                    // Next to an infinity or a NaN, digits do not matter.
                    if kind < 11 {
                        assert_eq!(acc.bins, want.bins, "{name}, {n}, kind {kind}");
                    }
                    assert_eq!(
                        acc.infinity_or_nan().map(f64::to_bits),
                        want.infinity_or_nan().map(f64::to_bits)
                    );
                }
                let sums = on_every_vector(Sum(&x))
                    .into_iter()
                    .map(|(name, sum)| (name, sum, want.finalize()));
                let want = accumulated_dot(&x, &y);
                let dots = on_every_vector(Dot(&x, &y))
                    .into_iter()
                    .map(|(name, dot)| (name, dot, want));
                for (name, got, want) in sums.chain(dots) {
                    if let Some(got) = got {
                        assert_eq!(got.to_bits(), want.to_bits(), "{name}, {n}, kind {kind}");
                    }
                }
            }
        }
    }

    #[test]
    fn every_order_and_every_split_gives_the_same_bits() {
        let mut bits = Bits(13);
        for n in (1..=40).chain([63, 64, 65, 130, 1000, 4500]) {
            for kind in 0..KINDS {
                let x = numbers(&mut bits, n, kind);
                let other = bits.next() as usize % 4;
                let y = numbers(&mut bits, n, other);
                let sum = one_by_one(&x, None).finalize();
                let (dot, products) =
                    (accumulated_dot(&x, &y), one_by_one(&x, Some(&y)).finalize());
                if kind < 11 {
                    // The references have no negative zero.
                    assert_eq!((sum + 0.0).to_bits(), exact_sum_f64(&x).to_bits());
                    assert_eq!((dot + 0.0).to_bits(), exact_dot_f64(&x, &y).to_bits());
                }
                let mut pairs: Vec<(f64, f64)> = x.into_iter().zip(y).collect();
                for _ in 0..3 {
                    let (x, y): (Vec<f64>, Vec<f64>) = pairs.iter().copied().unzip();
                    assert_eq!(repro_sum(&x).to_bits(), sum.to_bits(), "{n}, kind {kind}");
                    assert_eq!(
                        repro_dot(&x, &y).to_bits(),
                        dot.to_bits(),
                        "{n}, kind {kind}"
                    );

                    let (mut parts, mut from) = (Vec::new(), 0);
                    while from < n {
                        let to = from + 1 + bits.next() as usize % (n - from);
                        let [mut of_sum, mut of_dot] = [ReproAcc::new(); 2];
                        of_sum.add_slice(&x[from..to]);
                        of_dot.add_dot_slice(&x[from..to], &y[from..to]);
                        parts.push((of_sum, of_dot));
                        from = to;
                    }
                    let [mut of_sum, mut of_dot] = [ReproAcc::new(); 2];
                    while !parts.is_empty() {
                        let part = parts.swap_remove(bits.next() as usize % parts.len());
                        of_sum.merge(&part.0);
                        of_dot.merge(&part.1);
                    }
                    assert_eq!(
                        of_sum.finalize().to_bits(),
                        sum.to_bits(),
                        "{n}, kind {kind}"
                    );
                    assert_eq!(
                        of_dot.finalize().to_bits(),
                        products.to_bits(),
                        "{n}, kind {kind}"
                    );
                    for i in (1..n).rev() {
                        pairs.swap(i, bits.next() as usize % (i + 1));
                    }
                }
            }
        }
    }

    #[test]
    fn limbs_with_carries_are_rounded_like_their_exact_sum() {
        let mut bits = Bits(14);
        for round in 0..5000 {
            let mut acc = ReproAcc::new();
            let mut parts = Vec::new();
            let from = bits.next() as usize % 63;
            let to = (from + 1 + round % 20).min(63);
            for (k, slot) in acc.bins.iter_mut().enumerate().take(to).skip(from) {
                let limb = bits.next() as i64 >> (1 + bits.next() % 62);
                *slot = limb;
                for (shift, part) in [(0, limb & 0xffff_ffff), (32, limb >> 32)] {
                    let exponent = 32 * k as i32 + shift + MIN_EXP;
                    parts.push(crate::siam::ldexp_f64(part as f64, exponent));
                }
            }
            let want = exact_sum_f64(&parts);
            assert_eq!(acc.finalize().to_bits(), want.to_bits(), "{:?}", acc.bins);
            acc.normalize();
            assert_eq!(acc.finalize().to_bits(), want.to_bits(), "{:?}", acc.bins);
        }
    }

    #[test]
    fn a_product_below_the_window_is_not_a_negative_zero() {
        let small = f64::from_bits(1 << 53);
        for others in 0..20 {
            let mut x = alloc::vec![-0.0; others];
            x.push(small);
            let y = alloc::vec![small; x.len()];
            assert_eq!(one_by_one(&x, Some(&y)).finalize().to_bits(), 0);
            assert_eq!(repro_dot(&x, &y).to_bits(), 0);
            let mut acc = ReproAcc::new();
            acc.add_dot_slice(&x, &y);
            assert_eq!(acc.finalize().to_bits(), 0);
        }
    }

    #[test]
    fn repro_sum_catastrophic_cancellation_exact() {
        let xs = [1e100, 1.0, -1e100, 1e-100, -1.0, 2.0e-100];
        let got = repro_sum(&xs);
        let exact = exact_sum_f64(&xs);
        assert_eq!(got.to_bits(), exact.to_bits());
        assert_eq!(got, 3.0e-100);
    }

    #[test]
    fn repro_acc_rank_and_topology_invariance() {
        // Ill-conditioned alternating multi-scale series where plain f64 & even
        // non-associative parallel trees vary wildly with rank count P.
        let mut xs = alloc::vec::Vec::with_capacity(4096);
        for i in 0..4096usize {
            let phase = (i % 7) as i32;
            let v = match phase {
                0 => 1e16 + (i as f64) * 1e-3,
                1 => -1e16,
                2 => 1e-16 * ((i as f64) + 1.0),
                3 => 3.141592653589793e8,
                4 => -3.141592653589793e8,
                5 => 2.718281828459045e-9 * ((i as f64) + 0.5),
                _ => -1.4142135623730951e-9 * ((i as f64) + 0.25),
            };
            xs.push(v);
        }

        let reference = exact_sum_f64(&xs);
        assert_eq!(repro_sum(&xs).to_bits(), reference.to_bits());

        // Simulate MPI / OpenMP reduction across P = 1, 2, 3, 4, 7, 8, 16, 32 ranks
        // with BOTH linear left-fold and binary-tree merge topologies.
        for &p in &[1usize, 2, 3, 4, 7, 8, 16, 32] {
            let chunk = xs.len().div_ceil(p);
            let mut partials: alloc::vec::Vec<ReproAcc> = xs
                .chunks(chunk)
                .map(|c| {
                    let mut a = ReproAcc::new();
                    a.add_slice(c);
                    a
                })
                .collect();

            // Reverse-order linear merge
            let mut lin = ReproAcc::new();
            for acc in partials.iter().rev() {
                lin.merge(acc);
            }
            assert_eq!(
                lin.finalize().to_bits(),
                reference.to_bits(),
                "linear reverse merge mismatch for P={p}"
            );

            // Binary-tree merge
            while partials.len() > 1 {
                let mut next = alloc::vec::Vec::new();
                let mut i = 0;
                while i + 1 < partials.len() {
                    let mut a = partials[i];
                    a.merge(&partials[i + 1]);
                    next.push(a);
                    i += 2;
                }
                if i < partials.len() {
                    next.push(partials[i]);
                }
                partials = next;
            }
            assert_eq!(
                partials[0].finalize().to_bits(),
                reference.to_bits(),
                "binary tree merge mismatch for P={p}"
            );
        }
    }

    #[test]
    fn repro_subnormals_and_specials() {
        let tiny = f64::from_bits(1); // 2^{-1074}
        assert_eq!(
            repro_sum(&[tiny, tiny, tiny]).to_bits(),
            (3.0 * tiny).to_bits()
        );
        assert_eq!(repro_sum(&[-0.0, -0.0]).to_bits(), (-0.0f64).to_bits());
        assert_eq!(repro_sum(&[-0.0, 0.0]).to_bits(), (0.0f64).to_bits());
        assert!(repro_sum(&[f64::INFINITY, f64::NEG_INFINITY]).is_nan());
        for x in [f64::INFINITY, f64::NEG_INFINITY, -0.0, 0.0, tiny, f64::MAX] {
            assert_eq!(repro_sum(&[x]).to_bits(), x.to_bits());
            assert_eq!(repro_dot(&[x], &[1.0]).to_bits(), x.to_bits());
        }
        assert_eq!(repro_sum(&[]).to_bits(), 0);
        assert_eq!(repro_dot(&[], &[]).to_bits(), 0);
        assert_eq!(repro_sum(&[f64::MAX, f64::MAX]), f64::INFINITY);
        assert_eq!(repro_sum(&[f64::MAX, -f64::MAX, 42.0]), 42.0);
    }

    #[test]
    fn repro_dot_matches_exact_oracle() {
        let x = [1e15, 1.0, -1e15, 2.5, 1e-12];
        let y = [1.0, 3.0, 1.0, -1.0, 4.0];
        assert_eq!(repro_dot(&x, &y).to_bits(), exact_dot_f64(&x, &y).to_bits());
    }

    /// Slices whose sums and dot products are easy, cancel, or lie half way between two numbers.
    fn operands(bits: &mut Bits, n: usize, case: usize) -> [alloc::vec::Vec<f64>; 2] {
        let spread = [0, 3, 40, 300][case / 4 % 4];
        let [mut x, mut y] = [(); 2].map(|()| {
            let slice = (0..n).map(|_| bits.number(spread));
            slice.collect::<alloc::vec::Vec<f64>>()
        });
        match case % 4 {
            // The second half takes the first one back, but for the last bit of one factor.
            1 => {
                let half = n / 2;
                for i in half..2 * half {
                    (x[i], y[i]) = (-x[i - half], y[i - half]);
                }
                if case % 8 == 1 {
                    x[n - 1] = x[n - 1].next_up();
                }
            }
            // Small integers next to one large number make ties.
            2 => {
                for v in x.iter_mut().chain(&mut y) {
                    *v = (bits.next() % 17) as f64 - 8.0;
                }
                (x[0], y[0]) = (f64::from_bits((1023 + 54) << 52), 1.0);
            }
            // Many entries are zeros of either sign.
            3 => {
                for v in x.iter_mut().skip(1).step_by(3) {
                    *v = f64::from_bits(v.to_bits() & (1 << 63));
                }
            }
            _ => {}
        }
        [x, y]
    }

    /// The certificate decides one part of these and the accumulator the other one, and both
    /// agree with integers of any length.
    #[test]
    fn sums_and_dots_match_exact_oracle_on_both_sides_of_the_certificate() {
        let mut bits = Bits(7);
        let mut decided = [[0; 2]; 2];
        for n in (1..=40).chain([63, 64, 65, 200, 1000]) {
            for case in 0..64 {
                let [x, y] = operands(&mut bits, n, case);
                let certified = [run(Sum(&x)), run(Dot(&x, &y))];
                let accumulated = [accumulated_sum(&x), accumulated_dot(&x, &y)];
                let want = [exact_sum_f64(&x), exact_dot_f64(&x, &y)];
                for (i, got) in [repro_sum(&x), repro_dot(&x, &y)].into_iter().enumerate() {
                    // The oracles have no negative zero.
                    assert_eq!((got + 0.0).to_bits(), want[i].to_bits(), "{n}, case {case}");
                    assert_eq!(got.to_bits(), accumulated[i].to_bits(), "{n}, case {case}");
                    decided[i][usize::from(certified[i].is_some())] += 1;
                }
            }
        }
        assert!(
            decided.iter().flatten().all(|&count| count > 300),
            "{decided:?}"
        );
    }

    #[test]
    fn repro_dot_rows_matches_repro_dot() {
        let x = [1e16, 1.0, -1e16, f64::MAX, f64::MAX];
        let y = [1.0, 1.0, 1.0, 2.0, -2.0];
        let mut one = [0.0];
        repro_dot_rows(&x[..3], &y[..3], 3, &mut one);
        assert_eq!(one[0].to_bits(), repro_dot(&x[..3], &y[..3]).to_bits());
        assert_eq!(one[0], 1.0);
        repro_dot_rows(&x[3..], &y[3..], 2, &mut one);
        assert_eq!(one[0].to_bits(), repro_dot(&x[3..], &y[3..]).to_bits());
        assert_eq!(one[0], 0.0);
        let mut empty = [1.0, 1.0];
        repro_dot_rows(&[], &[], 0, &mut empty);
        assert_eq!(empty, [0.0, 0.0]);
    }

    #[test]
    fn repro_dot_subnormal_underflow_and_overflow_cancellation() {
        let tiny = f64::from_bits(1); // 2^-1074
        let a_under = [f64::from_bits(1u64 << 52); 2]; // 2^-1022
        let b_under = [2.0f64.powi(-53); 2];
        assert_eq!(repro_dot(&a_under, &b_under).to_bits(), tiny.to_bits());
        assert_eq!(
            repro_dot(&a_under, &b_under).to_bits(),
            exact_dot_f64(&a_under, &b_under).to_bits()
        );

        let a_over = [f64::MAX, f64::MAX, f64::MAX];
        let b_over = [2.0, -2.0, 1.0];
        assert_eq!(repro_dot(&a_over, &b_over).to_bits(), f64::MAX.to_bits());
        assert_eq!(
            repro_dot(&a_over, &b_over).to_bits(),
            exact_dot_f64(&a_over, &b_over).to_bits()
        );

        // Exercise AVX-512 path (n >= 16) with mixed normal + extreme overflow/underflow terms.
        let mut x = alloc::vec![1.0; 24];
        let mut y = alloc::vec![0.0; 24];
        x[0] = f64::MAX;
        y[0] = 2.0;
        x[9] = f64::MAX;
        y[9] = -2.0;
        x[17] = f64::from_bits(1u64 << 52);
        y[17] = 2.0f64.powi(-53);
        x[23] = f64::from_bits(1u64 << 52);
        y[23] = 2.0f64.powi(-53);
        assert_eq!(repro_dot(&x, &y).to_bits(), tiny.to_bits());
        assert_eq!(repro_dot(&x, &y).to_bits(), exact_dot_f64(&x, &y).to_bits());
    }

    #[test]
    fn repro_dot_full_exponent_250_cases() {
        let mut state: u64 = 0x517c_c1b7_2722_0a95;
        let mut next_finite = || -> f64 {
            loop {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                let v = f64::from_bits(state);
                if v.is_finite() {
                    return v;
                }
            }
        };
        for case in 0..250usize {
            let n = if case < 200 { 20 } else { 40 };
            let xs: alloc::vec::Vec<f64> = (0..n).map(|_| next_finite()).collect();
            let ys: alloc::vec::Vec<f64> = (0..n).map(|_| next_finite()).collect();
            let got = repro_dot(&xs, &ys);
            let want = exact_dot_f64(&xs, &ys);
            assert_eq!(
                got.to_bits(),
                want.to_bits(),
                "case {case} (n={n}): got {got:e} want {want:e}"
            );
            let xs_rev: alloc::vec::Vec<f64> = xs.iter().copied().rev().collect();
            let ys_rev: alloc::vec::Vec<f64> = ys.iter().copied().rev().collect();
            assert_eq!(repro_dot(&xs_rev, &ys_rev).to_bits(), want.to_bits());
        }
    }

    #[test]
    fn repro_nan_payload_is_canonical_and_order_independent() {
        let nan_a = f64::from_bits(0x7ff8_0000_0000_0001);
        let nan_b = f64::from_bits(0x7ff8_0000_0000_0002);
        let s_ab = repro_sum(&[nan_a, 1.0, nan_b]);
        let s_ba = repro_sum(&[nan_b, 1.0, nan_a]);
        assert_eq!(s_ab.to_bits(), CANONICAL_NAN_BITS);
        assert_eq!(s_ba.to_bits(), CANONICAL_NAN_BITS);
        assert_eq!(repro_sum(&[nan_a]).to_bits(), CANONICAL_NAN_BITS);

        let mut a1 = ReproAcc::new();
        a1.add(nan_a);
        let mut a2 = ReproAcc::new();
        a2.add(nan_b);
        let mut m1 = a1;
        m1.merge(&a2);
        let mut m2 = a2;
        m2.merge(&a1);
        assert_eq!(m1.finalize().to_bits(), CANONICAL_NAN_BITS);
        assert_eq!(m2.finalize().to_bits(), CANONICAL_NAN_BITS);
        assert_eq!(m1.nan_bits, m2.nan_bits);

        let d_ab = repro_dot(&[nan_a, 1.0, nan_b], &[1.0, 2.0, 3.0]);
        let d_ba = repro_dot(&[nan_b, 1.0, nan_a], &[3.0, 2.0, 1.0]);
        assert_eq!(d_ab.to_bits(), CANONICAL_NAN_BITS);
        assert_eq!(d_ba.to_bits(), CANONICAL_NAN_BITS);
    }

    #[test]
    fn repro_sum_wide_exponent_mixed_matches_exact_oracle() {
        let mut state: u64 = 0x9e37_79b9_7f4a_7c15;
        let mut xs = alloc::vec::Vec::with_capacity(4096);
        for _ in 0..4096 {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
            let sign = (state >> 63) << 63;
            let exp = ((state >> 52) % 2046) + 1;
            let frac = state & 0x000f_ffff_ffff_ffff;
            xs.push(f64::from_bits(sign | (exp << 52) | frac));
        }
        let got = repro_sum(&xs);
        let want = exact_sum_f64(&xs);
        assert_eq!(got.to_bits(), want.to_bits());
        let rev: alloc::vec::Vec<f64> = xs.iter().copied().rev().collect();
        assert_eq!(repro_sum(&rev).to_bits(), want.to_bits());
    }

    #[test]
    fn repro_sum_large_buckets_overflow_subnormals_and_specials() {
        // Trigger multiple 2047-hit bucket flushes on max-magnitude normals plus cancellation.
        let mut xs = alloc::vec::Vec::with_capacity(6000);
        for _ in 0..2500 {
            xs.push(f64::MAX);
            xs.push(-f64::MAX);
        }
        xs.push(f64::from_bits(1)); // subnormal 2^-1074
        xs.push(f64::from_bits(1));
        xs.resize(xs.len() + 998, 0.0);
        let got = repro_sum(&xs);
        let want = exact_sum_f64(&xs);
        assert_eq!(got.to_bits(), want.to_bits());
        assert_eq!(got.to_bits(), f64::from_bits(2).to_bits());

        // All -0.0 across >= 4096 entries must preserve -0.0.
        let neg_zeros = alloc::vec![-0.0f64; 5000];
        assert_eq!(repro_sum(&neg_zeros).to_bits(), (-0.0f64).to_bits());

        // Distinct NaN payloads in >= 4096 entries must canonicalize deterministically.
        let mut with_nan = alloc::vec![1.0f64; 5000];
        with_nan[100] = f64::from_bits(0x7ff8_0000_0000_0042);
        with_nan[4900] = f64::from_bits(0x7ff8_0000_0000_0099);
        assert_eq!(repro_sum(&with_nan).to_bits(), CANONICAL_NAN_BITS);

        // 8192-element full-exponent random mix with pre-existing ReproAcc state.
        let mut state: u64 = 0xd1b5_4a32_d192_ed03;
        let mut wide = alloc::vec::Vec::with_capacity(8192);
        for _ in 0..8192 {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let sign = (state >> 63) << 63;
            let exp = ((state >> 52) % 2046) + 1;
            let frac = state & 0x000f_ffff_ffff_ffff;
            wide.push(f64::from_bits(sign | (exp << 52) | frac));
        }
        let mut acc_large = ReproAcc::new();
        acc_large.add(42.5);
        acc_large.add_slice(&wide);

        let mut acc_scalar = ReproAcc::new();
        acc_scalar.add(42.5);
        wide.iter().for_each(|&x| acc_scalar.add(x));
        assert_eq!(
            acc_large.finalize().to_bits(),
            acc_scalar.finalize().to_bits()
        );
    }

    #[test]
    fn repro_acc_size_is_552_bytes() {
        assert_eq!(core::mem::size_of::<ReproAcc>(), 552);
    }

    fn pow2(exp: i32) -> f64 {
        f64::from_bits(((exp + 1023) as u64) << 52)
    }

    /// Full-fraction normal at unbiased exponent `exp` (just below `2^{exp+1}`).
    fn full_mant(exp: i32) -> f64 {
        f64::from_bits((((exp + 1023) as u64) << 52) | ((1u64 << 52) - 1))
    }

    #[test]
    fn repro_add_prod_normal_matches_exact_dot() {
        let x = [
            1.0 + f64::from_bits(((-52i32 + 1023) as u64) << 52),
            -3.5,
            1e-8,
            2.25,
        ];
        let y = [
            1.0 + f64::from_bits(((-52i32 + 1023) as u64) << 52),
            0.125,
            -1e8,
            4.0,
        ];
        let mut acc = ReproAcc::new();
        for i in 0..x.len() {
            acc.add_prod(x[i], y[i]);
        }
        assert_eq!(acc.finalize().to_bits(), exact_dot_f64(&x, &y).to_bits());
    }

    #[test]
    fn repro_add_prod_overflow_cancellation_matches_exact_dot() {
        // `f64::MAX * 2` overflows binary64 (MSB exponent 1024) but fits in the
        // limb window, whose top bit is 2^1069.
        let x = [f64::MAX, f64::MAX, f64::MAX];
        let y = [2.0, -2.0, 1.0];
        let mut acc = ReproAcc::new();
        for i in 0..x.len() {
            acc.add_prod(x[i], y[i]);
        }
        assert_eq!(acc.finalize().to_bits(), f64::MAX.to_bits());
        assert_eq!(acc.finalize().to_bits(), exact_dot_f64(&x, &y).to_bits());

        let mut left = ReproAcc::new();
        left.add_prod(f64::MAX, 2.0);
        let mut right = ReproAcc::new();
        right.add_prod(f64::MAX, -2.0);
        right.add_prod(f64::MAX, 1.0);
        left.merge(&right);
        assert_eq!(left.finalize().to_bits(), f64::MAX.to_bits());

        let mut alone = ReproAcc::new();
        alone.add_prod(f64::MAX, 2.0);
        assert_eq!(alone.finalize(), f64::INFINITY);
    }

    #[test]
    fn repro_add_prod_full_mantissa_inside_window_cancels() {
        // MSB exponent 1061 <= 1069, and the f64 product overflows.
        let a = full_mant(530);
        let x = [a, a, 3.0];
        let y = [a, -a, 1.0];
        let mut acc = ReproAcc::new();
        for i in 0..x.len() {
            acc.add_prod(x[i], y[i]);
        }
        assert_eq!(acc.finalize().to_bits(), exact_dot_f64(&x, &y).to_bits());
        assert_eq!(acc.finalize(), 3.0);
    }

    #[test]
    fn repro_add_prod_top_of_window_cancels_above_window_is_inf() {
        // 2^512 * 2^557 = 2^1069, the highest power of two the 67 limbs hold.
        let hi = pow2(512);
        let top = pow2(557);
        let mut acc = ReproAcc::new();
        acc.add_prod(hi, top);
        acc.add_prod(-hi, top);
        acc.add_prod(5.0, 1.0);
        assert_eq!(acc.finalize(), 5.0);

        // 2^512 * 2^558 = 2^1070 sits one bit above the window.
        let mut over = ReproAcc::new();
        over.add_prod(hi, pow2(558));
        assert_eq!(over.finalize(), f64::INFINITY);
        over.add_prod(-hi, pow2(558));
        over.add_prod(1.0, 1.0);
        assert!(over.finalize().is_nan());
        assert_eq!(
            repro_dot(&[hi, -hi, 1.0], &[pow2(558), pow2(558), 1.0]),
            1.0
        );
    }

    #[test]
    fn repro_add_prod_subnormal_bits_inside_window() {
        // 2^-1022 * 2^-52 = 2^-1074, exactly bin 0. The f64 product is subnormal.
        let tiny_n = f64::from_bits(1u64 << 52);
        let mut acc = ReproAcc::new();
        acc.add_prod(tiny_n, pow2(-52));
        assert_eq!(acc.finalize().to_bits(), 1u64);

        let mut neg = ReproAcc::new();
        neg.add_prod(tiny_n, -pow2(-52));
        assert_eq!(neg.finalize().to_bits(), 1u64 | (1u64 << 63));

        // 2^-1000 * 2^-70 = 2^-1070, a subnormal number inside the window.
        let mut mid = ReproAcc::new();
        mid.add_prod(pow2(-1000), pow2(-70));
        assert_eq!(
            mid.finalize().to_bits(),
            f64::from_bits(1u64 << 4).to_bits()
        );
    }

    #[test]
    fn repro_add_prod_below_bin0_needs_repro_dot() {
        // 2^-1022 * 2^-53 = 2^-1075, one bit below bin 0. Two copies sum to
        // 2^-1074 on the 2^-2148 lattice, but a single ReproAcc drops both.
        let a = f64::from_bits(1u64 << 52);
        let b = pow2(-53);
        let mut acc = ReproAcc::new();
        acc.add_prod(a, b);
        acc.add_prod(a, b);
        assert_eq!(acc.finalize(), 0.0);
        assert_eq!(
            repro_dot(&[a, a], &[b, b]).to_bits(),
            f64::from_bits(1).to_bits()
        );
    }

    #[test]
    fn repro_add_prod_specials_stay_canonical() {
        let mut acc = ReproAcc::new();
        acc.add_prod(f64::from_bits(0x7ff8_0000_0000_0001), 1.0);
        acc.add_prod(f64::from_bits(0xfff8_0000_0000_0002), -3.0);
        assert_eq!(acc.finalize().to_bits(), CANONICAL_NAN_BITS);
        let mut infs = ReproAcc::new();
        infs.add_prod(f64::INFINITY, 2.0);
        infs.add_prod(f64::NEG_INFINITY, 2.0);
        assert!(infs.finalize().is_nan());
        let mut z = ReproAcc::new();
        z.add_prod(-0.0, 1.0);
        assert_eq!(z.finalize().to_bits(), (-0.0f64).to_bits());
    }

    #[test]
    fn products_match_the_exact_dot_product_at_every_place_of_the_window() {
        let mut bits = Bits(26);
        // The last bit of a product, and a sum with two others that are far away.
        for last in 0..=2143 - 105 {
            let mut pair = |last: u64| {
                let least = (last + 1076).saturating_sub(2046).max(1);
                let most = (last + 1075).min(2046);
                let field = least + bits.next() % (most - least + 1);
                [field, last + 1076 - field].map(|field| {
                    let (sign, fraction) = (bits.next() << 63, bits.next() >> 12);
                    f64::from_bits(sign | (field << 52) | fraction)
                })
            };
            let others = [last * 7 % 2039, last * 31 % 2039];
            let pairs = [pair(last), pair(others[0]), pair(others[1])];
            for count in 1..=pairs.len() {
                let [x, y] = [0, 1].map(|i| pairs.map(|pair| pair[i]));
                let (x, y) = (&x[..count], &y[..count]);
                let mut acc = ReproAcc::new();
                (0..count).for_each(|i| acc.add_prod(x[i], y[i]));
                let exact = exact_dot_f64(x, y);
                assert_eq!(acc.finalize().to_bits(), exact.to_bits(), "{x:?} {y:?}");
            }
        }
    }

    #[test]
    fn repro_add_3limb_headroom_past_overlap_chunk() {
        // shift = 31, full 53-bit significand: a 2-limb deposit puts `2^52 - 1`
        // in one limb. 4096 such adds exceed i64 (`4096 * 2^52 = 2^64`) while
        // `add` still has not reached `NORMALIZE_INTERVAL`. The 3-limb split
        // keeps every limb contribution <= 2^32 and matches the exact sum.
        const N: usize = 4096;
        let bits = ((31u64 + 1) << 52) | ((1u64 << 52) - 1);
        let x = f64::from_bits(bits);
        let xs = alloc::vec![x; N];
        let mut acc = ReproAcc::new();
        for &v in &xs {
            acc.add(v);
        }
        assert_eq!(acc.finalize().to_bits(), exact_sum_f64(&xs).to_bits());
    }

    #[test]
    fn repro_add_prod_power_just_outside_fma_band_is_exact() {
        // `2^1023` is the largest power of two that is a binary64 number.
        let a = pow2(1023);
        let mut acc = ReproAcc::new();
        acc.add_prod(a, 1.0);
        assert_eq!(acc.finalize().to_bits(), a.to_bits());
        acc.add_prod(-a, 1.0);
        acc.add_prod(pow2(-10), pow2(3));
        assert_eq!(acc.finalize().to_bits(), pow2(-7).to_bits());

        // A mantissa of several bits, so a limb or sign error cannot hide behind
        // cancellation.
        let b = 1.0 + pow2(-52);
        let mut wide = ReproAcc::new();
        wide.add_prod(a, b);
        assert_eq!(wide.finalize().to_bits(), (a * b).to_bits());
        let mut neg = ReproAcc::new();
        neg.add_prod(-a, b);
        assert_eq!(neg.finalize().to_bits(), (-(a * b)).to_bits());

        let lo = pow2(-1022);
        let mut bot = ReproAcc::new();
        bot.add_prod(lo, b);
        assert_eq!(bot.finalize().to_bits(), (lo * b).to_bits());
    }

    #[test]
    fn repro_sum_large_same_limb_and_adaptive_handoff_exact() {
        // 1. Large single-limb signed and positive arrays (> 4 * AVX512_FLUSH_VECS * 8 = 6144)
        //    to verify multi-flush 2-limb AVX-512 accumulation matches exact oracle bit-for-bit.
        let mut state: u64 = 0x1234_5678_9abc_def0;
        let mut next_u64 = || -> u64 {
            state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut z = state;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            z ^ (z >> 31)
        };
        let n = 10_000usize;
        let mut pos_same = alloc::vec::Vec::with_capacity(n);
        let mut signed_same = alloc::vec::Vec::with_capacity(n);
        for _ in 0..n {
            let u = ((next_u64() >> 11) as f64) * f64::from_bits(0x3ca0_0000_0000_0000); // [0, 1)
            pos_same.push(u);
            signed_same.push(if (next_u64() & 1) == 0 { u } else { -u });
        }
        assert_eq!(
            repro_sum(&pos_same).to_bits(),
            exact_sum_f64(&pos_same).to_bits()
        );
        assert_eq!(
            repro_sum(&signed_same).to_bits(),
            exact_sum_f64(&signed_same).to_bits()
        );

        // 2. Top limb (cur_limb == 63, exp_bits in 2017..=2046) with Inf/NaN sentinel at tail
        //    to prove `span = 30` never mistakes exp_bits == 2047 for a normal lane.
        let big = f64::from_bits((2040u64 << 52) | 0x000a_bcde_f012_3456);
        let mut top = alloc::vec![big; 4096];
        for i in (1..4096).step_by(2) {
            top[i] = -big;
        }
        assert_eq!(repro_sum(&top).to_bits(), 0.0f64.to_bits());
        top[4095] = f64::INFINITY;
        assert_eq!(repro_sum(&top), f64::INFINITY);
        top[4095] = f64::NAN;
        assert_eq!(repro_sum(&top).to_bits(), CANONICAL_NAN_BITS);

        // 3. Mid-stream transition: 3000 same-limb elements followed by 4096 mixed/cancelling
        //    elements so AVX-512 flushes cleanly and hands off to add_slice_large_buckets.
        let mut hybrid = alloc::vec::Vec::with_capacity(7096);
        hybrid.extend_from_slice(&pos_same[..3000]);
        for (i, &v0) in pos_same[..4096].iter().enumerate() {
            let v = match i & 3 {
                0 => 1e30,
                1 => -1e30,
                2 => 1e-12,
                _ => -0.5 * v0,
            };
            hybrid.push(v);
        }
        let ref_hybrid = exact_sum_f64(&hybrid);
        assert_eq!(repro_sum(&hybrid).to_bits(), ref_hybrid.to_bits());
        hybrid.reverse();
        assert_eq!(repro_sum(&hybrid).to_bits(), ref_hybrid.to_bits());
    }

    #[test]
    fn repro_acc_add_prod3_and_canonical_wire_bytes() {
        // Intermediate product a*b = 2^1400 overflows binary64, rescued by c = 2^-1000 -> exact 2^400.
        let p700 = f64::from_bits((1023 + 700) << 52);
        let pm1000 = f64::from_bits((1023 - 1000) << 52);
        let p400 = f64::from_bits((1023 + 400) << 52);
        assert!(p700 * p700 == f64::INFINITY);
        let mut acc1 = ReproAcc::new();
        acc1.add_prod3(p700, p700, pm1000);
        acc1.add_prod3(p400, -1.0, 1.0);
        acc1.add_prod3(2.5, 4.0, 0.5);
        assert_eq!(acc1.finalize().to_bits(), 5.0_f64.to_bits());

        // Decimal literals whose exact binary64 product differs from 1e100 must agree bit-for-bit
        // with ExactTripleAcc.
        let mut dec_repro = ReproAcc::new();
        dec_repro.add_prod3(1e200, 1e200, 1e-300);
        dec_repro.add_prod3(1e100, -1.0, 1.0);
        let mut dec_exact = ExactTripleAcc::new();
        dec_exact.add_prod3(1e200, 1e200, 1e-300);
        dec_exact.add_prod3(1e100, -1.0, 1.0);
        assert_eq!(
            dec_repro.finalize().to_bits(),
            dec_exact.finalize().to_bits()
        );

        // Reverse order must serialize to identical canonical 552 bytes.
        let mut acc2 = ReproAcc::new();
        acc2.add_prod3(2.5, 4.0, 0.5);
        acc2.add_prod3(p400, -1.0, 1.0);
        acc2.add_prod3(p700, p700, pm1000);
        let b1 = acc1.to_bytes();
        let b2 = acc2.to_bytes();
        assert_eq!(b1, b2);
        let decoded = ReproAcc::from_bytes(&b1);
        assert_eq!(decoded.finalize().to_bits(), 5.0_f64.to_bits());
        assert_eq!(ReproAcc::from_bytes_slice(&b1), Some(decoded));
        assert_eq!(ReproAcc::from_bytes_slice(&b1[..16]), None);

        // Special values: 0 * inf -> canonical NaN; distinct NaN payloads serialize identically.
        let mut n1 = ReproAcc::new();
        n1.add_prod3(0.0, f64::INFINITY, 1.0);
        let mut n2 = ReproAcc::new();
        n2.add(f64::from_bits(0x7ff8_0000_0000_0077));
        assert_eq!(n1.to_bytes(), n2.to_bytes());
        assert_eq!(n1.finalize().to_bits(), CANONICAL_NAN_BITS);

        // Signed zeros preserved.
        let mut nz = ReproAcc::new();
        nz.add_prod3(-0.0, 2.0, 3.0);
        assert_eq!(nz.finalize().to_bits(), (-0.0_f64).to_bits());
    }

    #[test]
    fn exact_triple_acc_and_exact_dot3_full_range_and_merge() {
        // Extreme overflow cancellation: f64::MAX^3 - f64::MAX^3 + 7.25 == 7.25.
        let a = [f64::MAX, 1.0, -f64::MAX, 0.5];
        let b = [f64::MAX, 7.0, f64::MAX, 0.5];
        let c = [f64::MAX, 1.0, f64::MAX, 1.0];
        assert_eq!(exact_dot3(&a, &b, &c).to_bits(), 7.25_f64.to_bits());

        // Extreme subnormal triple product: 2^-1074 * 2^-1074 * 2^-1074 = 2^-3222.
        let tiny = f64::from_bits(1);
        let mut sub_acc = ExactTripleAcc::new();
        sub_acc.add_prod3(tiny, tiny, tiny);
        sub_acc.add_prod3(-tiny, tiny, tiny);
        sub_acc.add(1.5);
        assert_eq!(sub_acc.finalize().to_bits(), 1.5_f64.to_bits());

        // Parallel split + merge + canonical 816-byte wire roundtrip.
        let mut xs = alloc::vec::Vec::with_capacity(256);
        let mut ys = alloc::vec::Vec::with_capacity(256);
        let mut zs = alloc::vec::Vec::with_capacity(256);
        for i in 0..256usize {
            let k = (i % 8) as i32;
            match k {
                0 => {
                    xs.push(f64::MAX);
                    ys.push(f64::MAX);
                    zs.push(f64::MAX);
                }
                1 => {
                    xs.push(-f64::MAX);
                    ys.push(f64::MAX);
                    zs.push(f64::MAX);
                }
                2 => {
                    xs.push(1e100);
                    ys.push(1e-100);
                    zs.push((i as f64) + 1.0);
                }
                3 => {
                    xs.push(-1e100);
                    ys.push(1e-100);
                    zs.push((i as f64) + 1.0);
                }
                _ => {
                    xs.push(crate::siam::ldexp_f64(1.0 + (i as f64) * 0.01, k - 4));
                    ys.push(crate::siam::ldexp_f64(0.5 - (i as f64) * 0.002, 2 - k));
                    zs.push(if i % 2 == 0 { 1.25 } else { -0.75 });
                }
            }
        }
        let whole = exact_dot3(&xs, &ys, &zs);

        let mut left = ExactTripleAcc::new();
        left.add_dot3_slice(&xs[..97], &ys[..97], &zs[..97]);
        let mut right = ExactTripleAcc::new();
        right.add_dot3_slice(&xs[97..], &ys[97..], &zs[97..]);

        let mut lr = left;
        lr.merge(&right);
        let mut rl = right;
        rl.merge(&left);
        assert_eq!(lr.to_bytes(), rl.to_bytes());
        assert_eq!(lr.finalize().to_bits(), whole.to_bits());
        let decoded = ExactTripleAcc::from_bytes(&lr.to_bytes());
        assert_eq!(decoded.finalize().to_bits(), whole.to_bits());
        assert_eq!(
            ExactTripleAcc::from_bytes_slice(&lr.to_bytes()),
            Some(decoded)
        );
        assert_eq!(ExactTripleAcc::from_bytes_slice(&[0_u8; 32]), None);

        // Specials & signed zero.
        let mut s = ExactTripleAcc::new();
        s.add_prod3(-0.0, 1.0, 1.0);
        assert_eq!(s.finalize().to_bits(), (-0.0_f64).to_bits());
        assert!(exact_dot3(&[0.0], &[f64::INFINITY], &[1.0]).is_nan());
        assert_eq!(exact_dot3(&[], &[], &[]).to_bits(), 0);
    }

    #[test]
    fn ifma_repro_dot_matches_accumulated_dot_bit_for_bit() {
        let mut bits = Bits(91);
        for n in [8usize, 9, 15, 16, 17, 63, 64, 65, 2048, 2056, 4096] {
            for span in [0usize, 1, 20, 51, 52] {
                let mut x = alloc::vec::Vec::with_capacity(n);
                let mut y = alloc::vec::Vec::with_capacity(n);
                for i in 0..n {
                    let ea = 1023 + (bits.next() % (span as u64 / 2 + 1));
                    let eb = 1023 + (bits.next() % (span as u64 - span as u64 / 2 + 1));
                    let sa = (bits.next() & 1) << 63;
                    let sb = (bits.next() & 1) << 63;
                    let fa = bits.next() & ((1_u64 << 52) - 1);
                    let fb = bits.next() & ((1_u64 << 52) - 1);
                    if i % 13 == 0 {
                        x.push(f64::from_bits(sa));
                        y.push(f64::from_bits(sb | (eb << 52) | fb));
                    } else {
                        x.push(f64::from_bits(sa | (ea << 52) | fa));
                        y.push(f64::from_bits(sb | (eb << 52) | fb));
                    }
                }
                let want = accumulated_dot(&x, &y);
                assert_eq!(repro_dot(&x, &y).to_bits(), want.to_bits());
                if let Some(got) = ifma::dot(&x, &y) {
                    assert_eq!(got.to_bits(), want.to_bits(), "n={n}, span={span}");
                }
            }
        }

        // Exact overflow cancellation with max-range normals inside a 51-bit band.
        let mut ox = alloc::vec![f64::MAX; 32];
        let mut oy = alloc::vec![f64::MAX; 32];
        for i in (1..32).step_by(2) {
            oy[i] = -f64::MAX;
        }
        ox[0] = f64::MAX.next_down();
        let want_ov = accumulated_dot(&ox, &oy);
        assert_eq!(repro_dot(&ox, &oy).to_bits(), want_ov.to_bits());
        if let Some(got) = ifma::dot(&ox, &oy) {
            assert_eq!(got.to_bits(), want_ov.to_bits());
        }

        // Negative underflow to -0.0 must match accumulated_dot bit-for-bit.
        let ux = [-f64::MIN_POSITIVE; 16];
        let uy = [f64::MIN_POSITIVE; 16];
        let want_un = accumulated_dot(&ux, &uy);
        assert_eq!(repro_dot(&ux, &uy).to_bits(), want_un.to_bits());
        if let Some(got) = ifma::dot(&ux, &uy) {
            assert_eq!(got.to_bits(), want_un.to_bits());
        }

        // Single-pass speculative re-anchoring stress cases across >2048 elements
        // (past DRAIN_CHUNKS = 256) exercising both `shl_384` (downward) and
        // `shr_384` (upward) re-anchors plus mid-array 52-bit span bailout.
        let len = 2120usize;
        // 1. Upward re-anchor (`new_base > e_base`, exact `shr_384`): start at 2^0,
        //    then jump late to 2^51 (total span = 51, exceeds initial +26 headroom).
        let mut up_x = alloc::vec![1.25_f64; len];
        let mut up_y = alloc::vec![1.5_f64; len];
        for i in (1..len).step_by(2) {
            up_y[i] = -1.5_f64;
        }
        up_x[len - 5] = f64::from_bits((1023 + 25) << 52 | 0x12345);
        up_y[len - 5] = f64::from_bits((1023 + 26) << 52 | 0x54321);
        let want_up = accumulated_dot(&up_x, &up_y);
        assert_eq!(repro_dot(&up_x, &up_y).to_bits(), want_up.to_bits());
        if ifma::ready() {
            assert_eq!(
                ifma::dot(&up_x, &up_y).map(f64::to_bits),
                Some(want_up.to_bits())
            );
        }

        // 2. Downward re-anchor (`new_base < e_base`, exact `shl_384`): start at 2^51,
        //    then drop late to 2^0 (total span = 51, below initial -25 headroom).
        let mut dn_x = alloc::vec![f64::from_bits((1023 + 25) << 52 | 0xabcde); len];
        let mut dn_y = alloc::vec![f64::from_bits((1023 + 26) << 52 | 0x11111); len];
        for i in (1..len).step_by(2) {
            dn_y[i] = -dn_y[i];
        }
        dn_x[len - 3] = 1.75_f64;
        dn_y[len - 3] = 1.125_f64;
        let want_dn = accumulated_dot(&dn_x, &dn_y);
        assert_eq!(repro_dot(&dn_x, &dn_y).to_bits(), want_dn.to_bits());
        if ifma::ready() {
            assert_eq!(
                ifma::dot(&dn_x, &dn_y).map(f64::to_bits),
                Some(want_dn.to_bits())
            );
        }

        // 3. Alternating multi-step re-anchor with leading zeros (span grows 0 -> 28 -> 51).
        let mut alt_x = alloc::vec![0.0_f64; len];
        let mut alt_y = alloc::vec![0.0_f64; len];
        for i in 40..len {
            alt_x[i] = f64::from_bits(((1023 + 12) << 52) | (((i as u64) * 97) & ((1 << 52) - 1)));
            alt_y[i] = f64::from_bits(((1023 + 13) << 52) | (((i as u64) * 31) & ((1 << 52) - 1)));
            if i % 2 == 1 {
                alt_y[i] = -alt_y[i];
            }
        }
        alt_x[1024] = f64::from_bits((1023 + 26) << 52 | 0x7777);
        alt_y[1024] = f64::from_bits((1023 + 25) << 52 | 0x9999);
        alt_x[2080] = 1.375_f64;
        alt_y[2080] = -1.625_f64;
        let want_alt = accumulated_dot(&alt_x, &alt_y);
        assert_eq!(repro_dot(&alt_x, &alt_y).to_bits(), want_alt.to_bits());
        if ifma::ready() {
            assert_eq!(
                ifma::dot(&alt_x, &alt_y).map(f64::to_bits),
                Some(want_alt.to_bits())
            );
        }

        // 4. Mid-array 52-bit span bailout returns None from ifma::dot, exact via repro_dot.
        let mut wide_x = up_x.clone();
        let mut wide_y = up_y.clone();
        wide_x[len - 1] = f64::from_bits((1023 + 26) << 52);
        wide_y[len - 1] = f64::from_bits((1023 + 26) << 52);
        assert_eq!(ifma::dot(&wide_x, &wide_y), None);
        assert_eq!(
            repro_dot(&wide_x, &wide_y).to_bits(),
            accumulated_dot(&wide_x, &wide_y).to_bits()
        );

        // 5. Exact near-min-normal anchor (`e_base = 0` via saturating_sub).
        let mut lo_x = alloc::vec![f64::MIN_POSITIVE; 32];
        let mut lo_y = alloc::vec![f64::MIN_POSITIVE; 32];
        lo_x[29] = f64::from_bits(26 << 52 | 0x123);
        lo_y[29] = f64::from_bits(27 << 52 | 0x456);
        let want_lo = accumulated_dot(&lo_x, &lo_y);
        assert_eq!(repro_dot(&lo_x, &lo_y).to_bits(), want_lo.to_bits());
        if ifma::ready() {
            assert_eq!(
                ifma::dot(&lo_x, &lo_y).map(f64::to_bits),
                Some(want_lo.to_bits())
            );
        }

        // 6. Exact cancellation of nonzero normal products resolves directly in
        //    IFMA to +0.0 (even when mixed with -0.0 products), while an
        //    all-negative-zero dot falls back to preserve -0.0.
        let mut cx = alloc::vec![0.0_f64; 64];
        let mut cy = alloc::vec![0.0_f64; 64];
        for i in 0..30 {
            cx[i] = 1e8 + (i as f64) * 1e-3;
            cy[i] = 1e8 + ((i % 13) as f64) * 1e-3;
            cx[30 + i] = -cx[i];
            cy[30 + i] = cy[i];
        }
        for i in 60..64 {
            cx[i] = -0.0;
            cy[i] = 1.0;
        }
        assert_eq!(repro_dot(&cx, &cy).to_bits(), 0.0_f64.to_bits());
        if ifma::ready() {
            assert_eq!(
                ifma::dot(&cx, &cy).map(f64::to_bits),
                Some(0.0_f64.to_bits())
            );
        }
        let nz_x = [-0.0_f64; 16];
        let nz_y = [1.0_f64; 16];
        assert_eq!(ifma::dot(&nz_x, &nz_y), None);
        assert_eq!(repro_dot(&nz_x, &nz_y).to_bits(), (-0.0_f64).to_bits());
    }

    #[test]
    fn merge_slice_and_merge_wire_slices_are_permutation_and_partition_invariant() {
        let mut data = alloc::vec![
            1.0e200,
            -1.0e200,
            1.0e-200,
            core::f64::consts::PI,
            -core::f64::consts::E,
            f64::MIN_POSITIVE,
            -f64::MIN_POSITIVE,
            1.0e100,
            -1.0e100,
            1.0,
            -1.0,
            f64::from_bits((1023 - 53) << 52),
            -f64::from_bits((1023 - 53) << 52),
            f64::from_bits(1),
            1.5e-15,
            -0.5e-15,
        ];
        // Append deterministic wide-dynamic-range values.
        let mut s = 0xDEAD_BEEF_CAFE_BABEu64;
        for _ in 0..96 {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            let sign = (s & 1) << 63;
            let exp = 800 + ((s >> 1) % 450);
            let frac = (s >> 12) & ((1u64 << 52) - 1);
            data.push(f64::from_bits(sign | (exp << 52) | frac));
        }

        let reference = repro_sum(&data);

        // Partition into uneven shards, merge in forward and reversed orders.
        let mut shards = alloc::vec::Vec::new();
        let mut offset = 0usize;
        let sizes = [1usize, 3, 7, 11, 5, 19, 2, 13, 29, 22];
        for &sz in &sizes {
            if offset >= data.len() {
                break;
            }
            let end = (offset + sz).min(data.len());
            let mut acc = ReproAcc::new();
            for &v in &data[offset..end] {
                acc.add(v);
            }
            shards.push(acc);
            offset = end;
        }
        assert_eq!(offset, data.len());

        let mut fwd = ReproAcc::new();
        fwd.merge_slice(&shards);
        assert_eq!(fwd.finalize().to_bits(), reference.to_bits());

        let mut rev_shards = shards.clone();
        rev_shards.reverse();
        let mut rev = ReproAcc::new();
        rev.merge_slice(&rev_shards);
        assert_eq!(rev.finalize().to_bits(), reference.to_bits());

        // Wire-slice roundtrip matches bitwise across shard permutation.
        let wire_fwd: alloc::vec::Vec<[u8; REPRO_ACC_WIRE_BYTES]> =
            shards.iter().map(ReproAcc::to_bytes).collect();
        let wire_rev: alloc::vec::Vec<[u8; REPRO_ACC_WIRE_BYTES]> =
            rev_shards.iter().map(ReproAcc::to_bytes).collect();

        let mut from_wire_fwd = ReproAcc::new();
        from_wire_fwd.merge_wire_slices(&wire_fwd);
        assert_eq!(from_wire_fwd.finalize().to_bits(), reference.to_bits());

        let mut from_wire_rev = ReproAcc::new();
        from_wire_rev.merge_wire_slices(&wire_rev);
        assert_eq!(from_wire_rev.finalize().to_bits(), reference.to_bits());

        // Empty slices leave accumulator untouched (including -0.0 sign).
        let mut neg_zero = ReproAcc::new();
        neg_zero.add(-0.0);
        neg_zero.merge_slice(&[]);
        neg_zero.merge_wire_slices(&[]);
        assert_eq!(neg_zero.finalize().to_bits(), (-0.0_f64).to_bits());
    }
}
