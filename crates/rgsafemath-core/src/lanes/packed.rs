// MIT License
// Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>

//! Vectors of four and eight lanes for rows of three coordinates.
//!
//! In memory, four rows fill three vectors of four lanes, `x0 y0 z0 x1`, `y1 z1 x2 y2` and
//! `z2 x3 y3 z3`. Eight rows fill three vectors of eight lanes in the same way. This is the
//! packed form.
//!
//! A [`Job`] is written once over [`Eight`], and [`dispatch`] runs it with AVX-512F, with
//! AVX2 and FMA, with NEON, or on plain numbers. All of them do the same IEEE-754 operations
//! in the same lanes, so the result has the same bits on every CPU.

use super::{Lanes, Pair};

/// Four lanes.
pub(crate) trait Four: Lanes {
    fn load(from: &[f64; 4]) -> Self;
    fn array(self) -> [f64; 4];
    /// The three numbers of `row`, then a zero.
    fn row(row: &[f64; 3]) -> Self;
    /// `a a a b`, `b b c c` and `c d d d` from `a b c d`, which gives each of four packed
    /// rows its own factor.
    fn thrice(self) -> [Self; 3];
    /// `x y z x` and `y z x y` from `x y z` and any last lane.
    fn cycle(self) -> [Self; 2];
    /// The columns `x`, `y` and `z` of four packed rows.
    fn columns(packed: [Self; 3]) -> [Self; 3];
    /// Four packed rows from their columns.
    fn packed(columns: [Self; 3]) -> [Self; 3];
    /// Four packed rows one by one. The last lane of each is no coordinate of that row.
    fn split(packed: [Self; 3]) -> [Self; 4];
    /// Lane `j` of vector `k` becomes lane `k` of vector `j`.
    fn transpose(m: [Self; 4]) -> [Self; 4];
    /// `self` in the lanes where `other` is the same number. The others become the NaN with all
    /// bits set, and the second result tells whether there are any.
    fn agree(self, other: Self) -> (Self, bool);
    /// The signed integers with these bits.
    #[inline(always)]
    fn from_i32_bits(&[a, b, c, d]: &[u32; 4]) -> Self {
        let number = |bits| f64::from(bits as i32);
        Self::load(&[number(a), number(b), number(c), number(d)])
    }
    /// The lower half of the bits in each lane, except that those of `flip` are the opposite.
    #[inline(always)]
    fn low_bits(self, flip: u32) -> [u32; 4] {
        self.array().map(|x| x.to_bits() as u32 ^ flip)
    }
}

/// Eight lanes. The methods act as those of [`Four`] with the same names.
pub(crate) trait Eight: Lanes {
    type Half: Four;
    /// How many of these vectors the registers hold.
    const REGISTERS: usize;
    fn load(from: &[f64; 8]) -> Self;
    /// The numbers of `from`, which are at most eight, and `fill` in the lanes after them.
    #[inline(always)]
    fn load_part(from: &[f64], fill: f64) -> Self {
        let mut all = [fill; 8];
        all[..from.len()].copy_from_slice(from);
        Self::load(&all)
    }
    fn store(self, to: &mut [f64; 8]);
    /// The number in each lane.
    #[inline(always)]
    fn lanes(self) -> [f64; 8] {
        let mut lanes = [0.0; 8];
        self.store(&mut lanes);
        lanes
    }
    /// The first and the last four lanes.
    fn halves(self) -> [Self::Half; 2];
    fn thrice(self) -> [Self; 3];
    fn columns(packed: [Self; 3]) -> [Self; 3];
    fn packed(columns: [Self; 3]) -> [Self; 3];
    fn agree(self, other: Self) -> (Self, bool);
    fn from_i32_bits(from: &[u32; 8]) -> Self;
    fn low_bits(self, flip: u32) -> [u32; 8];

    /// Eight rows in packed form.
    #[inline(always)]
    fn load_rows(rows: &[[f64; 3]; 8]) -> [Self; 3] {
        let (v, _) = rows.as_flattened().as_chunks();
        [Self::load(&v[0]), Self::load(&v[1]), Self::load(&v[2])]
    }

    /// Writes eight rows in packed form.
    #[inline(always)]
    fn store_rows(packed: [Self; 3], rows: &mut [[f64; 3]; 8]) {
        let (v, _) = rows.as_flattened_mut().as_chunks_mut();
        packed[0].store(&mut v[0]);
        packed[1].store(&mut v[1]);
        packed[2].store(&mut v[2]);
    }

    /// All bits set in the last `k < 8` lanes and none in the others. A slice whose length
    /// is no multiple of eight ends with its last eight numbers, and this mask leaves out
    /// those that an earlier vector has counted.
    #[inline(always)]
    fn last(k: usize) -> Self {
        Self::load(&LAST[k])
    }
}

static LAST: [[f64; 8]; 8] = {
    let mut masks = [[0.0; 8]; 8];
    let mut k = 0;
    while k < 8 {
        let mut lane = 8 - k;
        while lane < 8 {
            masks[k][lane] = f64::from_bits(u64::MAX);
            lane += 1;
        }
        k += 1;
    }
    masks
};

impl<F: Four> Eight for Pair<F> {
    type Half = F;
    const REGISTERS: usize = 8;
    #[inline(always)]
    fn load(from: &[f64; 8]) -> Self {
        let (v, _) = from.as_chunks();
        Self(F::load(&v[0]), F::load(&v[1]))
    }
    #[inline(always)]
    fn store(self, to: &mut [f64; 8]) {
        let (v, _) = to.as_chunks_mut();
        v[0] = self.0.array();
        v[1] = self.1.array();
    }
    #[inline(always)]
    fn halves(self) -> [F; 2] {
        [self.0, self.1]
    }
    #[inline(always)]
    fn thrice(self) -> [Self; 3] {
        let [a, b, c] = self.0.thrice();
        let [d, e, f] = self.1.thrice();
        [Self(a, b), Self(c, d), Self(e, f)]
    }
    #[inline(always)]
    fn columns([p, q, r]: [Self; 3]) -> [Self; 3] {
        let [x0, y0, z0] = F::columns([p.0, p.1, q.0]);
        let [x1, y1, z1] = F::columns([q.1, r.0, r.1]);
        [Self(x0, x1), Self(y0, y1), Self(z0, z1)]
    }
    #[inline(always)]
    fn packed([x, y, z]: [Self; 3]) -> [Self; 3] {
        let [a, b, c] = F::packed([x.0, y.0, z.0]);
        let [d, e, f] = F::packed([x.1, y.1, z.1]);
        [Self(a, b), Self(c, d), Self(e, f)]
    }
    #[inline(always)]
    fn agree(self, other: Self) -> (Self, bool) {
        let ((a, p), (b, q)) = (self.0.agree(other.0), self.1.agree(other.1));
        (Self(a, b), p | q)
    }
    #[inline(always)]
    fn from_i32_bits(from: &[u32; 8]) -> Self {
        let (v, _) = from.as_chunks();
        Self(F::from_i32_bits(&v[0]), F::from_i32_bits(&v[1]))
    }
    #[inline(always)]
    fn low_bits(self, flip: u32) -> [u32; 8] {
        let mut to = [0; 8];
        let (v, _) = to.as_chunks_mut();
        v[0] = self.0.low_bits(flip);
        v[1] = self.1.low_bits(flip);
        to
    }
}

/// Four plain numbers.
type Numbers = Pair<Pair<f64>>;

#[inline(always)]
fn numbers(a: f64, b: f64, c: f64, d: f64) -> Numbers {
    Pair(Pair(a, b), Pair(c, d))
}

impl Four for Numbers {
    #[inline(always)]
    fn load(&[a, b, c, d]: &[f64; 4]) -> Self {
        numbers(a, b, c, d)
    }
    #[inline(always)]
    fn array(self) -> [f64; 4] {
        let Pair(Pair(a, b), Pair(c, d)) = self;
        [a, b, c, d]
    }
    #[inline(always)]
    fn row(&[x, y, z]: &[f64; 3]) -> Self {
        numbers(x, y, z, 0.0)
    }
    #[inline(always)]
    fn thrice(self) -> [Self; 3] {
        let [a, b, c, d] = self.array();
        [
            numbers(a, a, a, b),
            numbers(b, b, c, c),
            numbers(c, d, d, d),
        ]
    }
    #[inline(always)]
    fn cycle(self) -> [Self; 2] {
        let [x, y, z, _] = self.array();
        [numbers(x, y, z, x), numbers(y, z, x, y)]
    }
    #[inline(always)]
    fn columns([p, q, r]: [Self; 3]) -> [Self; 3] {
        let [x0, y0, z0, x1] = p.array();
        let [y1, z1, x2, y2] = q.array();
        let [z2, x3, y3, z3] = r.array();
        [
            numbers(x0, x1, x2, x3),
            numbers(y0, y1, y2, y3),
            numbers(z0, z1, z2, z3),
        ]
    }
    #[inline(always)]
    fn packed([x, y, z]: [Self; 3]) -> [Self; 3] {
        let [x0, x1, x2, x3] = x.array();
        let [y0, y1, y2, y3] = y.array();
        let [z0, z1, z2, z3] = z.array();
        [
            numbers(x0, y0, z0, x1),
            numbers(y1, z1, x2, y2),
            numbers(z2, x3, y3, z3),
        ]
    }
    #[inline(always)]
    fn split([p, q, r]: [Self; 3]) -> [Self; 4] {
        let [x0, y0, z0, x1] = p.array();
        let [y1, z1, x2, y2] = q.array();
        let [z2, x3, y3, z3] = r.array();
        [
            numbers(x0, y0, z0, 0.0),
            numbers(x1, y1, z1, 0.0),
            numbers(x2, y2, z2, 0.0),
            numbers(x3, y3, z3, 0.0),
        ]
    }
    #[inline(always)]
    fn transpose([a, b, c, d]: [Self; 4]) -> [Self; 4] {
        let [a0, a1, a2, a3] = a.array();
        let [b0, b1, b2, b3] = b.array();
        let [c0, c1, c2, c3] = c.array();
        let [d0, d1, d2, d3] = d.array();
        [
            numbers(a0, b0, c0, d0),
            numbers(a1, b1, c1, d1),
            numbers(a2, b2, c2, d2),
            numbers(a3, b3, c3, d3),
        ]
    }
    #[inline(always)]
    fn agree(self, other: Self) -> (Self, bool) {
        let mut x = self.array();
        let mut differ = false;
        for (x, y) in x.iter_mut().zip(other.array()) {
            if *x != y {
                *x = f64::from_bits(u64::MAX);
                differ = true;
            }
        }
        (Self::load(&x), differ)
    }
}

/// The vectors that need no look at the CPU.
#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
type Baseline = Pair<Pair<super::neon::Neon>>;
#[cfg(not(all(target_arch = "aarch64", target_feature = "neon")))]
type Baseline = Pair<Numbers>;

/// A computation on vectors of eight lanes.
///
/// `run` must be `#[inline(always)]`, and so must every function on vectors that it calls.
/// They then have the target features of the function that [`dispatch`] chose.
pub(crate) trait Job {
    type Out;
    fn run<E: Eight>(self) -> Self::Out;
}

/// Runs a job with the widest vectors that this CPU has.
#[inline(always)]
pub(crate) fn dispatch<J: Job>(job: J) -> J::Out {
    #[cfg(all(feature = "std", target_arch = "x86_64"))]
    {
        if std::is_x86_feature_detected!("avx512f") {
            // Safety: the CPU has AVX-512F.
            return unsafe { x86::run_avx512(job) };
        }
        if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
            // Safety: the CPU has AVX2 and FMA.
            return unsafe { x86::run_avx2(job) };
        }
    }
    job.run::<Baseline>()
}

/// Whether the vectors of [`dispatch`] have a fused multiply-add of the CPU. Without one, a
/// fused operation takes as long as many others.
#[inline]
pub(crate) fn fused() -> bool {
    #[cfg(all(feature = "std", target_arch = "x86_64"))]
    {
        std::is_x86_feature_detected!("avx512f")
            || std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma")
    }
    #[cfg(not(all(feature = "std", target_arch = "x86_64")))]
    {
        cfg!(all(target_arch = "aarch64", target_feature = "neon"))
    }
}

/// Whether the registers of [`dispatch`] hold eight numbers.
#[inline]
pub(crate) fn has_wide_registers() -> bool {
    #[cfg(all(feature = "std", target_arch = "x86_64"))]
    {
        std::is_x86_feature_detected!("avx512f")
    }
    #[cfg(not(all(feature = "std", target_arch = "x86_64")))]
    {
        false
    }
}

#[cfg(test)]
pub(crate) mod testing {
    use super::*;
    use alloc::vec::Vec;

    /// The results of a job for each kind of vector that this CPU has.
    pub(crate) fn on_every_isa<J: Job + Copy>(job: J) -> Vec<(&'static str, J::Out)> {
        let plain = Some(("plain numbers", job.run::<Pair<Numbers>>()));
        #[cfg(not(all(feature = "std", target_arch = "x86_64")))]
        let vectors = [
            cfg!(all(target_arch = "aarch64", target_feature = "neon"))
                .then(|| ("NEON", job.run::<Baseline>())),
            None,
        ];
        #[cfg(all(feature = "std", target_arch = "x86_64"))]
        let vectors = {
            use std::is_x86_feature_detected as has;
            [
                // Safety: the CPU has AVX2 and FMA.
                (has!("avx2") && has!("fma")).then(|| ("AVX2", unsafe { x86::run_avx2(job) })),
                // Safety: the CPU has AVX-512F.
                has!("avx512f").then(|| ("AVX-512F", unsafe { x86::run_avx512(job) })),
            ]
        };
        [plain].into_iter().chain(vectors).flatten().collect()
    }

    /// SplitMix64.
    pub(crate) struct Bits(pub(crate) u64);

    impl Bits {
        pub(crate) fn next(&mut self) -> u64 {
            self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut z = self.0;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            z ^ (z >> 31)
        }

        /// A signed number with an exponent from `-spread` to `spread`.
        pub(crate) fn number(&mut self, spread: u64) -> f64 {
            let u = self.next();
            let exponent = 1023 - spread + (u >> 32) % (2 * spread + 1);
            f64::from_bits(self.next() & (1 << 63 | ((1 << 52) - 1)) | exponent << 52)
        }
    }
}

#[cfg(all(feature = "std", target_arch = "x86_64"))]
mod x86 {
    use super::super::x86::{Ymm, Zmm};
    use super::{Eight, Four, Job, Pair};
    use core::arch::x86_64::*;

    // Safety of the intrinsics in this module: only the two functions at the end create
    // vectors, and their callers check the CPU. Loads and stores go through references to
    // arrays of the size they touch.

    /// # Safety
    /// The CPU must have AVX-512F.
    #[target_feature(enable = "avx512f")]
    pub(super) unsafe fn run_avx512<J: Job>(job: J) -> J::Out {
        job.run::<Zmm>()
    }

    /// # Safety
    /// The CPU must have AVX2 and FMA.
    #[target_feature(enable = "avx2", enable = "fma")]
    pub(super) unsafe fn run_avx2<J: Job>(job: J) -> J::Out {
        job.run::<Pair<Ymm>>()
    }

    impl Four for Ymm {
        #[inline(always)]
        fn load(from: &[f64; 4]) -> Self {
            Self(unsafe { _mm256_loadu_pd(from.as_ptr()) })
        }
        #[inline(always)]
        fn array(self) -> [f64; 4] {
            let mut to = [0.0; 4];
            unsafe { _mm256_storeu_pd(to.as_mut_ptr(), self.0) };
            to
        }
        #[inline(always)]
        fn row(row: &[f64; 3]) -> Self {
            // The mask keeps the load inside the three numbers.
            unsafe {
                let three = _mm256_setr_epi64x(-1, -1, -1, 0);
                Self(_mm256_maskload_pd(row.as_ptr(), three))
            }
        }
        #[inline(always)]
        fn thrice(self) -> [Self; 3] {
            unsafe {
                [
                    Self(_mm256_permute4x64_pd::<0b01_00_00_00>(self.0)),
                    Self(_mm256_permute4x64_pd::<0b10_10_01_01>(self.0)),
                    Self(_mm256_permute4x64_pd::<0b11_11_11_10>(self.0)),
                ]
            }
        }
        #[inline(always)]
        fn cycle(self) -> [Self; 2] {
            unsafe {
                [
                    Self(_mm256_permute4x64_pd::<0b00_10_01_00>(self.0)),
                    Self(_mm256_permute4x64_pd::<0b01_00_10_01>(self.0)),
                ]
            }
        }
        #[inline(always)]
        fn columns([p, q, r]: [Self; 3]) -> [Self; 3] {
            unsafe {
                let xy = _mm256_blend_pd::<0b1100>(p.0, q.0); // x0 y0 x2 y2
                let zx = _mm256_permute2f128_pd::<0x21>(p.0, r.0); // z0 x1 z2 x3
                let yz = _mm256_blend_pd::<0b1100>(q.0, r.0); // y1 z1 y3 z3
                [
                    Self(_mm256_shuffle_pd::<0b1010>(xy, zx)),
                    Self(_mm256_shuffle_pd::<0b0101>(xy, yz)),
                    Self(_mm256_shuffle_pd::<0b1010>(zx, yz)),
                ]
            }
        }
        #[inline(always)]
        fn packed([x, y, z]: [Self; 3]) -> [Self; 3] {
            unsafe {
                let xy = _mm256_shuffle_pd::<0b0000>(x.0, y.0); // x0 y0 x2 y2
                let zx = _mm256_shuffle_pd::<0b1010>(z.0, x.0); // z0 x1 z2 x3
                let yz = _mm256_shuffle_pd::<0b1111>(y.0, z.0); // y1 z1 y3 z3
                [
                    Self(_mm256_permute2f128_pd::<0x20>(xy, zx)),
                    Self(_mm256_blend_pd::<0b1100>(yz, xy)),
                    Self(_mm256_permute2f128_pd::<0x31>(zx, yz)),
                ]
            }
        }
        #[inline(always)]
        fn split([p, q, r]: [Self; 3]) -> [Self; 4] {
            unsafe {
                let zxyz = _mm256_permute2f128_pd::<0x21>(p.0, q.0); // z0 x1 y1 z1
                [
                    p,
                    Self(_mm256_permute4x64_pd::<0b00_11_10_01>(zxyz)),
                    Self(_mm256_permute2f128_pd::<0x21>(q.0, r.0)), // x2 y2 z2 x3
                    Self(_mm256_permute4x64_pd::<0b00_11_10_01>(r.0)),
                ]
            }
        }
        #[inline(always)]
        fn transpose([a, b, c, d]: [Self; 4]) -> [Self; 4] {
            unsafe {
                let ab02 = _mm256_unpacklo_pd(a.0, b.0);
                let ab13 = _mm256_unpackhi_pd(a.0, b.0);
                let cd02 = _mm256_unpacklo_pd(c.0, d.0);
                let cd13 = _mm256_unpackhi_pd(c.0, d.0);
                [
                    Self(_mm256_permute2f128_pd::<0x20>(ab02, cd02)),
                    Self(_mm256_permute2f128_pd::<0x20>(ab13, cd13)),
                    Self(_mm256_permute2f128_pd::<0x31>(ab02, cd02)),
                    Self(_mm256_permute2f128_pd::<0x31>(ab13, cd13)),
                ]
            }
        }
        #[inline(always)]
        fn agree(self, other: Self) -> (Self, bool) {
            unsafe {
                let differ = _mm256_cmp_pd::<_CMP_NEQ_UQ>(self.0, other.0);
                let x = Self(_mm256_or_pd(self.0, differ));
                (x, _mm256_movemask_pd(differ) != 0)
            }
        }
        #[inline(always)]
        fn from_i32_bits(from: &[u32; 4]) -> Self {
            Self(unsafe { _mm256_cvtepi32_pd(_mm_loadu_si128(from.as_ptr().cast())) })
        }
        #[inline(always)]
        fn low_bits(self, flip: u32) -> [u32; 4] {
            let mut to = [0; 4];
            unsafe {
                let x = _mm256_castpd_ps(self.0);
                let (first, last) = (_mm256_castps256_ps128(x), _mm256_extractf128_ps::<1>(x));
                let low = _mm_castps_si128(_mm_shuffle_ps::<0b10_00_10_00>(first, last));
                let low = _mm_xor_si128(low, _mm_set1_epi32(flip as i32));
                _mm_storeu_si128(to.as_mut_ptr().cast(), low);
            }
            to
        }
    }

    /// Lanes `i` of the sixteen lanes of `a` and `b`, except where `mask` takes lane `j` of
    /// `c` instead.
    #[inline(always)]
    unsafe fn pick3([a, b, c]: [__m512d; 3], i: [i64; 8], mask: __mmask8, j: [i64; 8]) -> Zmm {
        unsafe {
            let i = _mm512_setr_epi64(i[0], i[1], i[2], i[3], i[4], i[5], i[6], i[7]);
            let j = _mm512_setr_epi64(j[0], j[1], j[2], j[3], j[4], j[5], j[6], j[7]);
            let ab = _mm512_permutex2var_pd(a, i, b);
            Zmm(_mm512_mask_permutexvar_pd(ab, mask, j, c))
        }
    }

    impl Eight for Zmm {
        type Half = Ymm;
        const REGISTERS: usize = 32;
        #[inline(always)]
        fn load(from: &[f64; 8]) -> Self {
            Self(unsafe { _mm512_loadu_pd(from.as_ptr()) })
        }
        #[inline(always)]
        fn load_part(from: &[f64], fill: f64) -> Self {
            assert!(from.len() <= 8);
            let first = ((1_u32 << from.len()) - 1) as __mmask8;
            // Safety: the mask keeps the load inside the slice.
            Self(unsafe { _mm512_mask_loadu_pd(_mm512_set1_pd(fill), first, from.as_ptr()) })
        }
        #[inline(always)]
        fn store(self, to: &mut [f64; 8]) {
            unsafe { _mm512_storeu_pd(to.as_mut_ptr(), self.0) }
        }
        #[inline(always)]
        fn halves(self) -> [Ymm; 2] {
            unsafe {
                [
                    Ymm(_mm512_castpd512_pd256(self.0)),
                    Ymm(_mm512_extractf64x4_pd::<1>(self.0)),
                ]
            }
        }
        #[inline(always)]
        fn thrice(self) -> [Self; 3] {
            unsafe {
                let i = _mm512_setr_epi64(0, 0, 0, 1, 1, 1, 2, 2);
                let j = _mm512_setr_epi64(2, 3, 3, 3, 4, 4, 4, 5);
                let k = _mm512_setr_epi64(5, 5, 6, 6, 6, 7, 7, 7);
                [
                    Self(_mm512_permutexvar_pd(i, self.0)),
                    Self(_mm512_permutexvar_pd(j, self.0)),
                    Self(_mm512_permutexvar_pd(k, self.0)),
                ]
            }
        }
        #[inline(always)]
        fn columns([p, q, r]: [Self; 3]) -> [Self; 3] {
            let v = [p.0, q.0, r.0];
            unsafe {
                [
                    pick3(
                        v,
                        [0, 3, 6, 9, 12, 15, 0, 0],
                        0b1100_0000,
                        [0, 0, 0, 0, 0, 0, 2, 5],
                    ),
                    pick3(
                        v,
                        [1, 4, 7, 10, 13, 0, 0, 0],
                        0b1110_0000,
                        [0, 0, 0, 0, 0, 0, 3, 6],
                    ),
                    pick3(
                        v,
                        [2, 5, 8, 11, 14, 0, 0, 0],
                        0b1110_0000,
                        [0, 0, 0, 0, 0, 1, 4, 7],
                    ),
                ]
            }
        }
        #[inline(always)]
        fn packed([x, y, z]: [Self; 3]) -> [Self; 3] {
            let v = [x.0, y.0, z.0];
            unsafe {
                [
                    pick3(
                        v,
                        [0, 8, 0, 1, 9, 0, 2, 10],
                        0b0010_0100,
                        [0, 0, 0, 0, 0, 1, 0, 0],
                    ),
                    pick3(
                        v,
                        [0, 3, 11, 0, 4, 12, 0, 5],
                        0b0100_1001,
                        [2, 0, 0, 3, 0, 0, 4, 0],
                    ),
                    pick3(
                        v,
                        [13, 0, 6, 14, 0, 7, 15, 0],
                        0b1001_0010,
                        [0, 5, 0, 0, 6, 0, 0, 7],
                    ),
                ]
            }
        }
        #[inline(always)]
        fn agree(self, other: Self) -> (Self, bool) {
            unsafe {
                let differ = _mm512_cmp_pd_mask::<_CMP_NEQ_UQ>(self.0, other.0);
                let nan = _mm512_set1_pd(f64::from_bits(u64::MAX));
                (Self(_mm512_mask_blend_pd(differ, self.0, nan)), differ != 0)
            }
        }
        #[inline(always)]
        fn from_i32_bits(from: &[u32; 8]) -> Self {
            Self(unsafe { _mm512_cvtepi32_pd(_mm256_loadu_si256(from.as_ptr().cast())) })
        }
        #[inline(always)]
        fn low_bits(self, flip: u32) -> [u32; 8] {
            let mut to = [0; 8];
            unsafe {
                let low = _mm512_cvtepi64_epi32(_mm512_castpd_si512(self.0));
                let low = _mm256_xor_si256(low, _mm256_set1_epi32(flip as i32));
                _mm256_storeu_si256(to.as_mut_ptr().cast(), low);
            }
            to
        }
    }
}

#[cfg(test)]
mod tests {
    use super::testing::on_every_isa;
    use super::*;

    /// Every shuffle, on numbers that name their own place.
    #[derive(Clone, Copy)]
    struct Shuffles;

    fn eight<E: Eight>(v: E) -> [f64; 8] {
        let mut out = [0.0; 8];
        v.store(&mut out);
        out
    }

    impl Job for Shuffles {
        type Out = ();
        #[inline(always)]
        fn run<E: Eight>(self) {
            let rows: [[f64; 3]; 8] =
                core::array::from_fn(|i| core::array::from_fn(|d| (10 * i + d) as f64));
            let four: [[f64; 3]; 4] = core::array::from_fn(|i| rows[i]);
            let packed = E::load_rows(&rows);
            let columns = E::columns(packed);
            for (d, column) in columns.into_iter().enumerate() {
                assert_eq!(eight(column), rows.map(|row| row[d]));
            }
            let mut back = [[0.0; 3]; 8];
            E::store_rows(E::packed(columns), &mut back);
            assert_eq!(back, rows);

            let v: [f64; 8] = core::array::from_fn(|i| i as f64);
            let [low, high] = E::load(&v).halves();
            assert_eq!(low.array(), [0.0, 1.0, 2.0, 3.0]);
            assert_eq!(high.array(), [4.0, 5.0, 6.0, 7.0]);
            let mut thrice = [[0.0; 3]; 8];
            E::store_rows(E::load(&v).thrice(), &mut thrice);
            assert_eq!(thrice, v.map(|x| [x; 3]));
            for k in 0..8 {
                let kept = eight(E::load(&v.map(|x| x + 1.0)).and(E::last(k)));
                for (lane, x) in kept.into_iter().enumerate() {
                    let want = if lane + k >= 8 {
                        lane as f64 + 1.0
                    } else {
                        0.0
                    };
                    assert_eq!(x.to_bits(), want.to_bits(), "lane {lane} of the last {k}");
                }
            }
            for n in 0..=8 {
                let part = eight(E::load_part(&v[..n], -1.0));
                assert_eq!(part, v.map(|x| if x < n as f64 { x } else { -1.0 }));
            }

            let integers = [
                0,
                1,
                u32::MAX,
                1 << 31,
                i32::MAX as u32,
                77,
                1 << 24 | 1,
                9_u32.wrapping_neg(),
            ];
            let numbers = E::from_i32_bits(&integers);
            assert_eq!(eight(numbers), integers.map(|x| f64::from(x as i32)));
            // The bits of an integer are the lowest ones after this sum.
            let shifted = numbers + E::splat((3_u64 << 51) as f64);
            for flip in [0, 1 << 15, 0x8000_0001] {
                assert_eq!(shifted.low_bits(flip), integers.map(|x| x ^ flip));
            }

            let (p, _) = four.as_flattened().as_chunks::<4>();
            let p = [
                E::Half::load(&p[0]),
                E::Half::load(&p[1]),
                E::Half::load(&p[2]),
            ];
            for (row, want) in E::Half::split(p).into_iter().zip(four) {
                let [x, y, z, _] = row.array();
                assert_eq!([x, y, z], want);
            }
            let columns = E::Half::columns(p);
            for (d, column) in columns.into_iter().enumerate() {
                assert_eq!(column.array(), four.map(|row| row[d]));
            }
            for (a, b) in E::Half::packed(columns).into_iter().zip(p) {
                assert_eq!(a.array(), b.array());
            }
            let row = E::Half::row(&[1.0, 2.0, 3.0]);
            assert_eq!(row.array(), [1.0, 2.0, 3.0, 0.0]);
            let [a, b] = row.cycle();
            assert_eq!(a.array(), [1.0, 2.0, 3.0, 1.0]);
            assert_eq!(b.array(), [2.0, 3.0, 1.0, 2.0]);
            let m: [[f64; 4]; 4] =
                core::array::from_fn(|k| core::array::from_fn(|j| (10 * k + j) as f64));
            let t = E::Half::transpose([
                E::Half::load(&m[0]),
                E::Half::load(&m[1]),
                E::Half::load(&m[2]),
                E::Half::load(&m[3]),
            ]);
            for (j, column) in t.into_iter().enumerate() {
                assert_eq!(column.array(), m.map(|row| row[j]));
            }
        }
    }

    #[test]
    fn shuffles_put_every_lane_in_its_place() {
        assert!(!on_every_isa(Shuffles).is_empty());
    }

    #[derive(Clone, Copy)]
    struct Agree([f64; 8], [f64; 8]);

    impl Job for Agree {
        type Out = ([u64; 8], bool);
        #[inline(always)]
        fn run<E: Eight>(self) -> Self::Out {
            let (x, differ) = E::load(&self.0).agree(E::load(&self.1));
            (eight(x).map(f64::to_bits), differ)
        }
    }

    #[test]
    fn lanes_that_differ_become_nan() {
        let x = [1.0, -0.0, 0.0, 2.0, f64::INFINITY, 1e-310, -3.0, 5.0];
        let same = [1.0, 0.0, 0.0, 2.0, f64::INFINITY, 1e-310, -3.0, 5.0];
        for (isa, got) in on_every_isa(Agree(x, same)) {
            assert_eq!(got, (x.map(f64::to_bits), false), "{isa}");
        }
        for lane in 0..8 {
            for y in [f64::NAN, 7.0, same[lane].next_down(), -5.0] {
                let mut other = same;
                other[lane] = y;
                let mut want = x.map(f64::to_bits);
                want[lane] = u64::MAX;
                for (isa, got) in on_every_isa(Agree(x, other)) {
                    assert_eq!(got, (want, true), "{isa}, lane {lane}, {y}");
                }
            }
        }
        for (isa, got) in on_every_isa(Agree([f64::NAN; 8], [f64::NAN; 8])) {
            assert_eq!(got, ([u64::MAX; 8], true), "{isa}");
        }
    }
}
