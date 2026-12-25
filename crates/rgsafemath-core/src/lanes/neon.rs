// MIT License
// Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>

//! Vectors of two lanes for 64-bit Arm.
//!
//! NEON belongs to the architecture, so this module needs neither the standard library nor a
//! look at the CPU. A target without floating-point registers does not compile it.

use core::arch::aarch64::*;
use core::ops::{Add, Div, Mul, Neg, Sub};

use super::map::{Open, Vector, finish, map_vectors};
use super::packed::Four;
use super::{Kernel, Lanes, Pair, Table32, Table128};

// Safety of the intrinsics in this module: the compiler enables NEON for the whole crate when
// it builds this module. Loads and stores go through references to arrays of the size they
// touch, except for those of `Vector`.

/// Two lanes.
#[derive(Clone, Copy)]
pub(super) struct Neon(float64x2_t);

macro_rules! operators {
    ($($op:ident $f:ident $intrinsic:ident),*) => {
        $(impl $op for Neon {
            type Output = Self;
            #[inline(always)]
            fn $f(self, b: Self) -> Self {
                Self(unsafe { $intrinsic(self.0, b.0) })
            }
        })*
    };
}
operators!(Add add vaddq_f64, Sub sub vsubq_f64, Mul mul vmulq_f64, Div div vdivq_f64);

impl Neg for Neon {
    type Output = Self;
    #[inline(always)]
    fn neg(self) -> Self {
        Self(unsafe { vnegq_f64(self.0) })
    }
}

impl Neon {
    #[inline(always)]
    fn new(lanes: [f64; 2]) -> Self {
        Self(unsafe { vld1q_f64(lanes.as_ptr()) })
    }

    #[inline(always)]
    fn from_bits(bits: uint64x2_t) -> Self {
        Self(unsafe { vreinterpretq_f64_u64(bits) })
    }

    #[inline(always)]
    fn to_bits(self) -> uint64x2_t {
        unsafe { vreinterpretq_u64_f64(self.0) }
    }

    /// The numbers in the lowest `BITS` bits of both lanes.
    #[inline(always)]
    fn indices<const BITS: u32>(self) -> [usize; 2] {
        let bits = self.to_bits();
        let mask = (1 << BITS) - 1;
        unsafe {
            [
                (vgetq_lane_u64::<0>(bits) & mask) as usize,
                (vgetq_lane_u64::<1>(bits) & mask) as usize,
            ]
        }
    }
}

impl Lanes for Neon {
    #[inline(always)]
    fn splat(v: f64) -> Self {
        Self(unsafe { vdupq_n_f64(v) })
    }
    #[inline(always)]
    fn fma(self, b: Self, c: Self) -> Self {
        Self(unsafe { vfmaq_f64(c.0, self.0, b.0) })
    }
    #[inline(always)]
    fn abs(self) -> Self {
        Self(unsafe { vabsq_f64(self.0) })
    }
    #[inline(always)]
    fn sqrt(self) -> Self {
        Self(unsafe { vsqrtq_f64(self.0) })
    }
    #[inline(always)]
    fn zero_where_below(self, key: Self, limit: f64) -> Self {
        unsafe {
            let below = vcltq_f64(key.0, vdupq_n_f64(limit));
            Self::from_bits(vbicq_u64(self.to_bits(), below))
        }
    }
    #[inline(always)]
    fn larger(self, b: Self) -> Self {
        Self(unsafe { vbslq_f64(vcgtq_f64(self.0, b.0), self.0, b.0) })
    }
    #[inline(always)]
    fn smaller(self, b: Self) -> Self {
        Self(unsafe { vbslq_f64(vcltq_f64(self.0, b.0), self.0, b.0) })
    }
    #[inline(always)]
    fn choose(self, limit: f64, inside: Self, outside: Self) -> Self {
        unsafe {
            let within = vcleq_f64(self.0, vdupq_n_f64(limit));
            Self(vbslq_f64(within, inside.0, outside.0))
        }
    }
    #[inline(always)]
    fn with_sign_of(self, sign: Self) -> Self {
        Self(unsafe { vbslq_f64(vdupq_n_u64(1 << 63), sign.0, self.0) })
    }
    #[inline(always)]
    fn sub_bits(self, bits: u64) -> Self {
        Self::from_bits(unsafe { vsubq_u64(self.to_bits(), vdupq_n_u64(bits)) })
    }
    #[inline(always)]
    fn and(self, b: Self) -> Self {
        Self::from_bits(unsafe { vandq_u64(self.to_bits(), b.to_bits()) })
    }
    #[inline(always)]
    fn and_not(self, b: Self) -> Self {
        Self::from_bits(unsafe { vbicq_u64(self.to_bits(), b.to_bits()) })
    }
    #[inline(always)]
    fn all_negative(self) -> bool {
        let bits = self.to_bits();
        let both = unsafe { vgetq_lane_u64::<0>(bits) & vgetq_lane_u64::<1>(bits) };
        both >> 63 != 0
    }
    #[inline(always)]
    fn blend(bits: Self, even: Self, odd: Self) -> Self {
        unsafe {
            let set = vtstq_u64(bits.to_bits(), vdupq_n_u64(1));
            Self(vbslq_f64(set, odd.0, even.0))
        }
    }
    #[inline(always)]
    fn negate_by_bit(self, bits: Self, bit: u32) -> Self {
        unsafe {
            let sign = vshlq_u64(bits.to_bits(), vdupq_n_s64(63 - i64::from(bit)));
            let sign = vandq_u64(sign, vdupq_n_u64(1 << 63));
            Self::from_bits(veorq_u64(self.to_bits(), sign))
        }
    }
    #[inline(always)]
    fn lookup32(bits: Self, table: &'static Table32) -> (Self, Self) {
        let [i, j] = bits.indices::<5>();
        let (a, b) = (Self::new(table.pairs[i]), Self::new(table.pairs[j]));
        (first(a, b), second(a, b))
    }
    #[inline(always)]
    fn lookup128(bits: Self, table: &'static Table128) -> (Self, Self, Self) {
        let [i, j] = bits.indices::<7>();
        let ([a, b, c, _], [x, y, z, _]) = (table.0[i], table.0[j]);
        let (p, q) = (Self::new([a, b]), Self::new([x, y]));
        (first(p, q), second(p, q), Self::new([c, z]))
    }
    #[inline(always)]
    fn scale_by_bits5(self, bits: Self) -> Self {
        unsafe {
            let m = vshlq_n_u64::<52>(vshrq_n_u64::<5>(bits.to_bits()));
            Self::from_bits(vaddq_u64(self.to_bits(), m))
        }
    }
    #[inline(always)]
    fn and_mask(self, mask: u64) -> Self {
        Self::from_bits(unsafe { vandq_u64(self.to_bits(), vdupq_n_u64(mask)) })
    }
    #[inline(always)]
    fn shr_bits<const SHIFT: u32>(self) -> Self {
        // A shift to the left by a negative count is one to the right.
        let count = -i64::from(SHIFT);
        Self::from_bits(unsafe { vshlq_u64(self.to_bits(), vdupq_n_s64(count)) })
    }
}

impl Vector for Neon {
    const WIDTH: usize = 2;
    #[inline(always)]
    unsafe fn load(p: *const f64, n: usize) -> Self {
        Self(unsafe {
            if n == 2 {
                vld1q_f64(p)
            } else {
                vld1q_dup_f64(p)
            }
        })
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
    #[inline(always)]
    fn positive(self) -> u32 {
        let bits = self.to_bits();
        let (low, high) = unsafe { (vgetq_lane_u64::<0>(bits), vgetq_lane_u64::<1>(bits)) };
        (!low >> 63 | (!high >> 63) << 1) as u32
    }
    #[inline(never)]
    unsafe fn finish<F: Kernel<OUT>, const OUT: usize>(open: &mut Open, outs: [*mut f64; OUT]) {
        unsafe { finish::<Pair<Self>, F, OUT>(open, outs) }
    }
}

/// # Safety
/// As for [`super::Map`].
pub(super) unsafe fn map<F: Kernel<OUT>, const OUT: usize>(
    xs: *const f64,
    outs: [*mut f64; OUT],
    len: usize,
) {
    unsafe { map_vectors::<Neon, F, OUT>(xs, outs, len) }
}

/// `[a[0], b[1]]`.
#[inline(always)]
fn outer(a: Neon, b: Neon) -> Neon {
    Neon(unsafe { vcopyq_laneq_f64::<1, 1>(a.0, b.0) })
}

/// `[a[1], b[0]]`.
#[inline(always)]
fn inner(a: Neon, b: Neon) -> Neon {
    Neon(unsafe { vextq_f64::<1>(a.0, b.0) })
}

/// `[a[0], b[0]]`.
#[inline(always)]
fn first(a: Neon, b: Neon) -> Neon {
    Neon(unsafe { vzip1q_f64(a.0, b.0) })
}

/// `[a[1], b[1]]`.
#[inline(always)]
fn second(a: Neon, b: Neon) -> Neon {
    Neon(unsafe { vzip2q_f64(a.0, b.0) })
}

impl Four for Pair<Neon> {
    #[inline(always)]
    fn load(&[a, b, c, d]: &[f64; 4]) -> Self {
        Self(Neon::new([a, b]), Neon::new([c, d]))
    }
    #[inline(always)]
    fn array(self) -> [f64; 4] {
        let mut to = [[0.0; 2]; 2];
        unsafe {
            vst1q_f64(to[0].as_mut_ptr(), self.0.0);
            vst1q_f64(to[1].as_mut_ptr(), self.1.0);
        }
        let [[a, b], [c, d]] = to;
        [a, b, c, d]
    }
    #[inline(always)]
    fn row(&[x, y, z]: &[f64; 3]) -> Self {
        Self(Neon::new([x, y]), Neon::new([z, 0.0]))
    }
    #[inline(always)]
    fn thrice(self) -> [Self; 3] {
        let Self(ab, cd) = self;
        [
            Self(first(ab, ab), ab),
            Self(second(ab, ab), first(cd, cd)),
            Self(cd, second(cd, cd)),
        ]
    }
    #[inline(always)]
    fn cycle(self) -> [Self; 2] {
        let Self(xy, z) = self;
        [Self(xy, first(z, xy)), Self(inner(xy, z), xy)]
    }
    #[inline(always)]
    fn columns([p, q, r]: [Self; 3]) -> [Self; 3] {
        // x0 y0, z0 x1, y1 z1, x2 y2, z2 x3 and y3 z3.
        [
            Self(outer(p.0, p.1), outer(q.1, r.0)),
            Self(inner(p.0, q.0), inner(q.1, r.1)),
            Self(outer(p.1, q.0), outer(r.0, r.1)),
        ]
    }
    #[inline(always)]
    fn packed([x, y, z]: [Self; 3]) -> [Self; 3] {
        [
            Self(first(x.0, y.0), outer(z.0, x.0)),
            Self(second(y.0, z.0), first(x.1, y.1)),
            Self(outer(z.1, x.1), second(y.1, z.1)),
        ]
    }
    #[inline(always)]
    fn split([p, q, r]: [Self; 3]) -> [Self; 4] {
        [
            p,
            Self(inner(p.1, q.0), inner(q.0, q.1)),
            Self(q.1, r.0),
            Self(inner(r.0, r.1), inner(r.1, r.0)),
        ]
    }
    #[inline(always)]
    fn transpose([a, b, c, d]: [Self; 4]) -> [Self; 4] {
        [
            Self(first(a.0, b.0), first(c.0, d.0)),
            Self(second(a.0, b.0), second(c.0, d.0)),
            Self(first(a.1, b.1), first(c.1, d.1)),
            Self(second(a.1, b.1), second(c.1, d.1)),
        ]
    }
    #[inline(always)]
    fn agree(self, other: Self) -> (Self, bool) {
        let (x, a) = agree(self.0, other.0);
        let (y, b) = agree(self.1, other.1);
        (Self(x, y), !Self(a, b).all_negative())
    }
    #[inline(always)]
    fn from_i32_bits(from: &[u32; 4]) -> Self {
        unsafe {
            let x = vreinterpretq_s32_u32(vld1q_u32(from.as_ptr()));
            let (first, last) = (vmovl_s32(vget_low_s32(x)), vmovl_high_s32(x));
            Self(Neon(vcvtq_f64_s64(first)), Neon(vcvtq_f64_s64(last)))
        }
    }
    #[inline(always)]
    fn low_bits(self, flip: u32) -> [u32; 4] {
        let mut to = [0; 4];
        unsafe {
            let first = vreinterpretq_u32_f64(self.0.0);
            let last = vreinterpretq_u32_f64(self.1.0);
            let low = veorq_u32(vuzp1q_u32(first, last), vdupq_n_u32(flip));
            vst1q_u32(to.as_mut_ptr(), low);
        }
        to
    }
}

/// `x` with all bits set in the lanes where `y` is another number, and a mask of the others.
#[inline(always)]
fn agree(x: Neon, y: Neon) -> (Neon, Neon) {
    unsafe {
        let same = vceqq_f64(x.0, y.0);
        (
            Neon::from_bits(vornq_u64(x.to_bits(), same)),
            Neon::from_bits(same),
        )
    }
}
