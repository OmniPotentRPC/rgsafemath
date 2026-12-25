// MIT License
// Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>

//! Little-endian 256-bit magnitude used while a binary128 result is still exact.

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub(super) struct U256 {
    pub lo: u128,
    pub hi: u128,
}

impl U256 {
    pub(super) const fn zero() -> Self {
        Self { lo: 0, hi: 0 }
    }

    pub(super) const fn from_u128(lo: u128) -> Self {
        Self { lo, hi: 0 }
    }

    pub(super) const fn is_zero(self) -> bool {
        self.lo == 0 && self.hi == 0
    }

    pub(super) fn leading_zeros(self) -> u32 {
        if self.hi != 0 {
            self.hi.leading_zeros()
        } else {
            128 + self.lo.leading_zeros()
        }
    }

    /// Index of the highest set bit, or `None` when the value is zero.
    pub(super) fn msb_index(self) -> Option<u32> {
        let lz = self.leading_zeros();
        if lz == 256 { None } else { Some(255 - lz) }
    }

    pub(super) fn bit(self, index: u32) -> bool {
        if index >= 256 {
            return false;
        }
        if index >= 128 {
            ((self.hi >> (index - 128)) & 1) == 1
        } else {
            ((self.lo >> index) & 1) == 1
        }
    }

    pub(super) fn cmp_u(self, rhs: Self) -> core::cmp::Ordering {
        self.hi.cmp(&rhs.hi).then(self.lo.cmp(&rhs.lo))
    }

    pub(super) fn overflowing_add(self, rhs: Self) -> (Self, bool) {
        let (lo, carry_lo) = self.lo.overflowing_add(rhs.lo);
        let (hi, carry_hi) = self.hi.overflowing_add(rhs.hi);
        let (hi, carry_mid) = hi.overflowing_add(u128::from(carry_lo));
        (Self { lo, hi }, carry_hi || carry_mid)
    }

    pub(super) fn wrapping_sub(self, rhs: Self) -> Self {
        let (lo, borrow) = self.lo.overflowing_sub(rhs.lo);
        let hi = self
            .hi
            .wrapping_sub(rhs.hi)
            .wrapping_sub(u128::from(borrow));
        Self { lo, hi }
    }

    pub(super) fn wrapping_add(self, rhs: Self) -> Self {
        self.overflowing_add(rhs).0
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

    pub(super) fn shl(self, n: u32) -> Self {
        if n == 0 {
            return self;
        }
        if n >= 256 {
            return Self::zero();
        }
        if n >= 128 {
            return Self {
                lo: 0,
                hi: self.lo << (n - 128),
            };
        }
        Self {
            lo: self.lo << n,
            hi: (self.hi << n) | (self.lo >> (128 - n)),
        }
    }

    pub(super) fn shr(self, n: u32) -> Self {
        if n == 0 {
            return self;
        }
        if n >= 256 {
            return Self::zero();
        }
        if n >= 128 {
            return Self {
                lo: self.hi >> (n - 128),
                hi: 0,
            };
        }
        Self {
            lo: (self.lo >> n) | (self.hi << (128 - n)),
            hi: self.hi >> n,
        }
    }

    /// Whether any bit in `0..bits` is set.
    pub(super) fn any_below(self, bits: u32) -> bool {
        if bits == 0 {
            return false;
        }
        if bits >= 256 {
            return !self.is_zero();
        }
        if bits >= 128 {
            if self.lo != 0 {
                return true;
            }
            let k = bits - 128;
            if k == 0 {
                return false;
            }
            return self.hi & ((1u128 << k) - 1) != 0;
        }
        self.lo & low_mask(bits) != 0
    }
}

fn low_mask(bits: u32) -> u128 {
    if bits >= 128 {
        u128::MAX
    } else {
        (1u128 << bits) - 1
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
