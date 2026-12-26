// MIT License
// Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>

//! Little-endian 256-bit magnitude used while a binary128 result is still exact.

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub(super) struct U256 {
    pub lo: u128,
    pub hi: u128,
}

impl U256 {
    pub(super) const fn is_zero(self) -> bool {
        self.lo == 0 && self.hi == 0
    }

    #[inline(always)]
    pub(super) fn leading_zeros(self) -> u32 {
        if self.hi != 0 {
            self.hi.leading_zeros()
        } else {
            128 + self.lo.leading_zeros()
        }
    }

    #[inline(always)]
    pub(super) fn wrapping_sub(self, rhs: Self) -> Self {
        let (lo, borrow) = self.lo.overflowing_sub(rhs.lo);
        let hi = self.hi.wrapping_sub(rhs.hi);
        Self {
            lo,
            hi: hi.wrapping_sub(u128::from(borrow)),
        }
    }

    #[inline(always)]
    pub(super) fn wrapping_add(self, rhs: Self) -> Self {
        let (lo, carry) = self.lo.overflowing_add(rhs.lo);
        let hi = self.hi.wrapping_add(rhs.hi);
        Self {
            lo,
            hi: hi.wrapping_add(u128::from(carry)),
        }
    }

    /// `self >> n`, with bit 0 set if a set bit is lost. `self` is below `2^255`.
    #[inline(always)]
    pub(super) fn shr_sticky(self, n: u32) -> Self {
        let n = n.min(255);
        let (hi, lo, lost) = if n >= 128 {
            (0, self.hi, self.lo)
        } else {
            (self.hi, self.lo, 0)
        };
        let n = n & 127;
        let lost = lost | ((lo << 1) << (127 - n));
        Self {
            hi: hi >> n,
            lo: (lo >> n) | ((hi << 1) << (127 - n)) | u128::from(lost != 0),
        }
    }

    /// `self << n` for `n` below 256.
    #[inline(always)]
    pub(super) fn shl(self, n: u32) -> Self {
        let (hi, lo) = if n >= 128 {
            (self.lo, 0)
        } else {
            (self.hi, self.lo)
        };
        let n = n & 127;
        Self {
            hi: (hi << n) | ((lo >> 1) >> (127 - n)),
            lo: lo << n,
        }
    }
}

#[inline(always)]
pub(super) fn widening_mul(a: u128, b: u128) -> U256 {
    let a0 = a as u64;
    let a1 = (a >> 64) as u64;
    let b0 = b as u64;
    let b1 = (b >> 64) as u64;
    let p00 = u128::from(a0) * u128::from(b0);
    let p01 = u128::from(a0) * u128::from(b1);
    let p10 = u128::from(a1) * u128::from(b0);
    let p11 = u128::from(a1) * u128::from(b1);
    let mid = (p00 >> 64) + (p01 & ((1u128 << 64) - 1)) + (p10 & ((1u128 << 64) - 1));
    let lo = (p00 & ((1u128 << 64) - 1)) | (mid << 64);
    let hi = p11 + (p01 >> 64) + (p10 >> 64) + (mid >> 64);
    U256 { lo, hi }
}
