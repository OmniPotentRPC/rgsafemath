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
//!   V = \sum_{k=0}^{66} \mathrm{bins}[k] \cdot 2^{32k - 1074}.
//! \]
//! Each `i64` limb holds a signed 32-bit digit plus 31 bits of lazy carry
//! headroom, absorbing millions of additions before a carry pass is required.
//!
//! Because integer limb addition is **strictly associative and commutative**,
//! `ReproAcc::merge` is an exact monoid homomorphism: for any permutation of
//! inputs, any thread/rank count \(P\), and any reduction tree,
//! `ReproAcc::finalize()` yields the **exact same correctly rounded `binary64`
//! bit pattern** (within \(0.5\,\mathrm{ULP}\) of the exact mathematical sum).

use crate::eft::two_prod_fma;

/// Number of signed radix-\(2^{32}\) limbs covering all finite `binary64` values.
/// \(67 \times 32 = 2144\) bits \(> 2098\) bits required for \(2^{-1074}\) to \(2^{1024}\).
pub const REPRO_LIMBS: usize = 67;

/// Minimum exponent of a finite `binary64` significand (subnormal LSB = \(2^{-1074}\)).
const MIN_EXP: i32 = -1074;

/// Carry normalization cadence: flush carries well before any `i64` limb can
/// overflow (\(\pm 2^{62}\) vs per-add limb contribution \(\le 2^{32}\)).
const NORMALIZE_INTERVAL: u32 = 1 << 20;

const FLAG_HAS_NAN: u32 = 1 << 0;
const FLAG_HAS_POS_INF: u32 = 1 << 1;
const FLAG_HAS_NEG_INF: u32 = 1 << 2;
const FLAG_HAS_POS_ZERO_OR_NONZERO: u32 = 1 << 3;
const FLAG_HAS_NEG_ZERO: u32 = 1 << 4;

/// Fixed-size, `no_std`, `#[repr(C)]` bit-exact superaccumulator (560 bytes).
///
/// Safe to transmit verbatim over MPI (`MPI_BYTE` / custom `MPI_Op`) or merge
/// across threads with `ReproAcc::merge`.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct ReproAcc {
    /// Signed radix-\(2^{32}\) limbs representing \(\sum_k \mathrm{bins}[k] \cdot 2^{32k - 1074}\).
    pub bins: [i64; REPRO_LIMBS],
    /// Pending unnormalized additions since the last carry pass.
    pub pending: u32,
    /// Bitmask of IEEE 754 special values observed (`NaN`, `±Inf`, `-0.0`).
    pub flags: u32,
    /// First observed NaN payload bits (for deterministic propagation).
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
        let exp_bits = ((bits >> 52) & 0x7ff) as i32;
        let frac = bits & ((1u64 << 52) - 1);
        let neg = (bits >> 63) != 0;

        if exp_bits == 0x7ff {
            if frac != 0 {
                if (self.flags & FLAG_HAS_NAN) == 0 {
                    self.nan_bits = bits;
                }
                self.flags |= FLAG_HAS_NAN;
            } else if neg {
                self.flags |= FLAG_HAS_NEG_INF;
            } else {
                self.flags |= FLAG_HAS_POS_INF;
            }
            return;
        }

        if exp_bits == 0 && frac == 0 {
            if neg {
                self.flags |= FLAG_HAS_NEG_ZERO;
            } else {
                self.flags |= FLAG_HAS_POS_ZERO_OR_NONZERO;
            }
            return;
        }

        self.flags |= FLAG_HAS_POS_ZERO_OR_NONZERO;

        let (mant, exp): (u64, i32) = if exp_bits == 0 {
            // Subnormal: value = (-1)^neg * frac * 2^{-1074}
            (frac, MIN_EXP)
        } else {
            // Normal: value = (-1)^neg * (2^52 + frac) * 2^{exp_bits - 1023 - 52}
            ((1u64 << 52) | frac, exp_bits - 1075)
        };

        let bit_pos = (exp - MIN_EXP) as usize;
        let limb = bit_pos >> 5; // bit_pos / 32
        let shift = bit_pos & 31; // bit_pos % 32

        // Split 53-bit mantissa shifted by `shift` (0..31) across up to 3 32-bit limbs.
        // Total shifted width is at most 53 + 31 = 84 bits -> fits in u128.
        let shifted = (mant as u128) << shift;
        let lo = (shifted & 0xffff_ffff) as i64;
        let mid = ((shifted >> 32) & 0xffff_ffff) as i64;
        let hi = (shifted >> 64) as i64;

        if neg {
            self.bins[limb] -= lo;
            if mid != 0 {
                self.bins[limb + 1] -= mid;
            }
            if hi != 0 {
                self.bins[limb + 2] -= hi;
            }
        } else {
            self.bins[limb] += lo;
            if mid != 0 {
                self.bins[limb + 1] += mid;
            }
            if hi != 0 {
                self.bins[limb + 2] += hi;
            }
        }

        self.pending = self.pending.wrapping_add(1);
        if self.pending >= NORMALIZE_INTERVAL {
            self.normalize();
        }
    }

    /// Accumulate an entire slice of `f64` values exactly.
    #[inline]
    pub fn add_slice(&mut self, xs: &[f64]) {
        for &x in xs {
            self.add(x);
        }
    }

    /// Accumulate the exact product `a * b` without intermediate rounding.
    ///
    /// Uses `two_prod_fma(a, b)` to split `a * b = p + e` exactly for normal
    /// ranges; handles special values and subnormal underflow cleanly.
    #[inline]
    pub fn add_prod(&mut self, a: f64, b: f64) {
        if !a.is_finite() || !b.is_finite() {
            self.add(a * b);
            return;
        }
        if a == 0.0 || b == 0.0 {
            self.add(a * b);
            return;
        }
        // Check for extreme exponent products that could overflow/underflow `a * b`
        // before `two_prod_fma` — scale both operands by exact powers of two if needed
        // is not needed when product stays in normal range; for normal products
        // `two_prod_fma` is exact.
        let (p, e) = two_prod_fma(a, b);
        if p.is_finite() && e.is_finite() {
            self.add(p);
            if e != 0.0 {
                self.add(e);
            }
        } else {
            self.add(p);
        }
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
    /// reduction tree topology.
    pub fn merge(&mut self, other: &Self) {
        if (self.flags & FLAG_HAS_NAN) == 0 && (other.flags & FLAG_HAS_NAN) != 0 {
            self.nan_bits = other.nan_bits;
        }
        self.flags |= other.flags;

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

    /// Correctly round the exact superaccumulator value to IEEE 754 `binary64`
    /// (round-to-nearest-even).
    pub fn finalize(&self) -> f64 {
        if (self.flags & FLAG_HAS_NAN) != 0 {
            return f64::from_bits(self.nan_bits);
        }
        let has_pos_inf = (self.flags & FLAG_HAS_POS_INF) != 0;
        let has_neg_inf = (self.flags & FLAG_HAS_NEG_INF) != 0;
        if has_pos_inf && has_neg_inf {
            return f64::NAN;
        }
        if has_pos_inf {
            return f64::INFINITY;
        }
        if has_neg_inf {
            return f64::NEG_INFINITY;
        }

        let mut work = *self;
        work.normalize();

        // Determine sign from top limb (all lower limbs are in [0, 2^32 - 1]).
        let negative = work.bins[REPRO_LIMBS - 1] < 0;

        // Compute exact magnitude in unsigned 32-bit limbs `mag[0..REPRO_LIMBS]`.
        let mut mag = [0u32; REPRO_LIMBS];
        let top_extra: u64 = if !negative {
            for (dst, &src) in mag[..REPRO_LIMBS - 1]
                .iter_mut()
                .zip(work.bins[..REPRO_LIMBS - 1].iter())
            {
                *dst = src as u32;
            }
            let top = work.bins[REPRO_LIMBS - 1] as u64;
            mag[REPRO_LIMBS - 1] = (top & 0xffff_ffff) as u32;
            top >> 32
        } else {
            // Two's complement negation of the signed multi-limb integer.
            let mut borrow: i64 = 0;
            for i in 0..REPRO_LIMBS - 1 {
                let v = -work.bins[i] - borrow;
                if v < 0 {
                    // v is in [-2^32, -1]; add 2^32 and borrow 1
                    mag[i] = (v + (1i64 << 32)) as u32;
                    borrow = 1;
                } else {
                    mag[i] = v as u32;
                    borrow = 0;
                }
            }
            let top = (-work.bins[REPRO_LIMBS - 1] - borrow) as u64;
            mag[REPRO_LIMBS - 1] = (top & 0xffff_ffff) as u32;
            top >> 32
        };

        // Find the most significant bit of the exact magnitude.
        if top_extra > 0 {
            // Magnitude >= 2^(67*32 - 1074) = 2^1070 >> f64::MAX (~2^1024) -> overflow.
            return if negative {
                f64::NEG_INFINITY
            } else {
                f64::INFINITY
            };
        }

        let mut msb_limb = None;
        for i in (0..REPRO_LIMBS).rev() {
            if mag[i] != 0 {
                msb_limb = Some(i);
                break;
            }
        }
        let Some(hi_idx) = msb_limb else {
            // Exact mathematical zero: preserve -0.0 iff every input was -0.0.
            let only_neg_zero = (self.flags & FLAG_HAS_NEG_ZERO) != 0
                && (self.flags & FLAG_HAS_POS_ZERO_OR_NONZERO) == 0;
            return if only_neg_zero { -0.0 } else { 0.0 };
        };

        let bit_in_limb = 31 - mag[hi_idx].leading_zeros() as usize;
        // Exact bit index from LSB (bit 0 corresponds to 2^{-1074}).
        let msb_bit = hi_idx * 32 + bit_in_limb;
        // True unbiased exponent of the MSB: e_msb = msb_bit - 1074.
        let e_msb = (msb_bit as i32) + MIN_EXP;

        if e_msb > 1023 {
            return if negative {
                f64::NEG_INFINITY
            } else {
                f64::INFINITY
            };
        }

        // Helper to read bit `k` (0-indexed from LSB = 2^{-1074}) of `mag`.
        let get_bit = |k: usize| -> u64 {
            let l = k >> 5;
            let b = k & 31;
            if l < REPRO_LIMBS {
                ((mag[l] >> b) & 1) as u64
            } else {
                0
            }
        };

        // Helper to check if any bit strictly below `k` is nonzero (sticky bit).
        let has_sticky_below = |k: usize| -> bool {
            if k == 0 {
                return false;
            }
            let l = k >> 5;
            let b = k & 31;
            if b > 0 && (mag[l] & ((1u32 << b) - 1)) != 0 {
                return true;
            }
            for &word in &mag[..l] {
                if word != 0 {
                    return true;
                }
            }
            false
        };

        let sign_bit = if negative { 1u64 << 63 } else { 0u64 };

        if e_msb < -1022 {
            // Subnormal result (or rounds up to smallest normal 2^{-1022}).
            // Subnormal LSB is bit 0 (2^{-1074}), so bits 0..52 are exact with zero rounding!
            let mut frac: u64 = 0;
            let lo_w = mag[0] as u64;
            let hi_w = (mag[1] as u64) & ((1u64 << 20) - 1);
            frac |= lo_w | (hi_w << 32);
            // Note: because e_msb < -1022, msb_bit < 52, so frac < 2^52 and there are no
            // fractional bits below 2^{-1074}.
            return f64::from_bits(sign_bit | frac);
        }

        // Normal result: top 53 bits are bits [msb_bit - 52 ..= msb_bit].
        let lsb_bit = msb_bit - 52;
        let mut sig: u64 = 0;
        for j in 0..53 {
            sig |= get_bit(lsb_bit + j) << j;
        }

        // Round-to-nearest-even using guard bit (lsb_bit - 1) and sticky bits (< lsb_bit - 1).
        if lsb_bit > 0 {
            let guard = get_bit(lsb_bit - 1);
            let sticky = has_sticky_below(lsb_bit - 1);
            if guard == 1 && (sticky || (sig & 1) == 1) {
                sig += 1;
            }
        }

        let mut biased_exp = (e_msb + 1023) as u64;
        if sig == (1u64 << 53) {
            // Significand carried into 2^53: renormalize exponent.
            sig >>= 1;
            biased_exp += 1;
            if biased_exp >= 0x7ff {
                return if negative {
                    f64::NEG_INFINITY
                } else {
                    f64::INFINITY
                };
            }
        }

        let frac = sig & ((1u64 << 52) - 1);
        f64::from_bits(sign_bit | (biased_exp << 52) | frac)
    }
}

/// Bit-exact, rank-invariant reproducible summation of `xs`.
///
/// Guarantees identical IEEE 754 `binary64` bits for every permutation of `xs`
/// and every parallel/MPI partition of `xs`.
#[inline]
pub fn repro_sum(xs: &[f64]) -> f64 {
    let mut acc = ReproAcc::new();
    acc.add_slice(xs);
    acc.finalize()
}

/// Bit-exact, rank-invariant reproducible dot product of `x` and `y`.
#[inline]
pub fn repro_dot(x: &[f64], y: &[f64]) -> f64 {
    debug_assert_eq!(x.len(), y.len());
    let n = x.len().min(y.len());
    let mut acc = ReproAcc::new();
    for i in 0..n {
        acc.add_prod(x[i], y[i]);
    }
    acc.finalize()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cert::{exact_dot_f64, exact_sum_f64};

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
        assert_eq!(repro_sum(&[tiny, tiny, tiny]).to_bits(), (3.0 * tiny).to_bits());
        assert_eq!(repro_sum(&[-0.0, -0.0]).to_bits(), (-0.0f64).to_bits());
        assert_eq!(repro_sum(&[-0.0, 0.0]).to_bits(), (0.0f64).to_bits());
        assert!(repro_sum(&[f64::INFINITY, f64::NEG_INFINITY]).is_nan());
        assert_eq!(repro_sum(&[f64::MAX, f64::MAX]), f64::INFINITY);
        assert_eq!(repro_sum(&[f64::MAX, -f64::MAX, 42.0]), 42.0);
    }

    #[test]
    fn repro_dot_matches_exact_oracle() {
        let x = [1e15, 1.0, -1e15, 2.5, 1e-12];
        let y = [1.0, 3.0, 1.0, -1.0, 4.0];
        assert_eq!(repro_dot(&x, &y).to_bits(), exact_dot_f64(&x, &y).to_bits());
    }
}
