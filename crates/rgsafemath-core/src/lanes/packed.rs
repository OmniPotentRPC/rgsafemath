// MIT License
// Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>

//! Vectors of four and eight lanes for rows of three coordinates.
//!
//! In memory, four rows fill three vectors of four lanes, `x0 y0 z0 x1`, `y1 z1 x2 y2` and
//! `z2 x3 y3 z3`. Eight rows fill three vectors of eight lanes in the same way. This is the
//! packed form.
//!
//! A [`Job`] is written once over [`Eight`], and [`dispatch`] runs it with AVX-512F, with
//! AVX2 and FMA, or on plain numbers. All of them do the same IEEE-754 operations in the same
//! lanes, so the result has the same bits on every CPU.

use super::{Lanes, Pair};

/// Four lanes.
pub trait Four: Lanes {
    /// How many of these vectors the registers hold.
    const REGISTERS: usize;
    /// Whether [`Lanes::fma`] is one operation of the CPU.
    const FUSED: bool = true;
    fn load(from: &[f64; 4]) -> Self;
    /// The first numbers of `from`, with zeros after the last one.
    fn load_start(from: &[f64]) -> Self;
    #[inline(always)]
    fn store(self, to: &mut [f64; 4]) {
        *to = self.array();
    }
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
    /// `a0 b0 a2 b2` and `a1 b1 a3 b3`.
    fn trade(a: Self, b: Self) -> (Self, Self);
    /// A bit for each lane, which is set if the number there is not zero.
    fn live(self) -> u32;
    /// Runs a job on two of these vectors at a time, see [`Eight::apart`].
    fn apart<J: Job>(job: J) -> J::Out;
    /// `self` where it is less than `other`, and `other` in the other lanes.
    #[inline(always)]
    fn min(self, other: Self) -> Self {
        let ([a, b, c, d], [e, f, g, h]) = (self.array(), other.array());
        Self::load(&[
            if a < e { a } else { e },
            if b < f { b } else { f },
            if c < g { c } else { g },
            if d < h { d } else { h },
        ])
    }
    /// The integer part with the sign of `self`, also where it is a zero.
    #[inline(always)]
    fn trunc(self) -> Self {
        let [a, b, c, d] = self.array();
        Self::load(&[trunc(a), trunc(b), trunc(c), trunc(d)])
    }
    /// `self` in the lanes with `low < high`, `+0.0` in the others.
    #[inline(always)]
    fn where_less(self, low: Self, high: Self) -> Self {
        let ([a, b, c, d], [i, j, k, l], [p, q, r, s]) = (self.array(), low.array(), high.array());
        Self::load(&[
            if i < p { a } else { 0.0 },
            if j < q { b } else { 0.0 },
            if k < r { c } else { 0.0 },
            if l < s { d } else { 0.0 },
        ])
    }
    /// Whether any lane of the three vectors has its sign bit set.
    #[inline(always)]
    fn any_sign([a, b, c]: [Self; 3]) -> bool {
        let mut bits = 0;
        for x in [a.array(), b.array(), c.array()].as_flattened() {
            bits |= x.to_bits();
        }
        bits >> 63 != 0
    }
    /// The first `a` numbers at `first`, then the first `b` numbers at `then`, then zeros.
    ///
    /// # Safety
    /// These numbers can be read, and `a + b` is at most the number of lanes.
    #[inline(always)]
    unsafe fn join(first: *const f64, a: usize, then: *const f64, b: usize) -> Self {
        let mut lanes = [0.0; 4];
        for (i, lane) in lanes.iter_mut().enumerate().take(a + b) {
            // Safety: the caller names these numbers.
            *lane = unsafe {
                if i < a {
                    *first.add(i)
                } else {
                    *then.add(i - a)
                }
            };
        }
        Self::load(&lanes)
    }
    /// Writes the lanes `from..until`, each to its own place after `to`.
    ///
    /// # Safety
    /// These places can be written, and `until` is at most the number of lanes.
    #[inline(always)]
    unsafe fn store_lanes(self, to: *mut f64, from: usize, until: usize) {
        for (i, x) in self.array().into_iter().enumerate().take(until).skip(from) {
            // Safety: the caller names these places.
            unsafe { *to.add(i) = x };
        }
    }
    /// Writes all lanes, and past the caches if the CPU can do that. [`fence`] orders such
    /// writes before later ones.
    ///
    /// # Safety
    /// `to` has a multiple of 64 as its address, and all lanes can be written there.
    #[inline(always)]
    unsafe fn stream(self, to: *mut f64) {
        // Safety: the caller names four places.
        unsafe { self.store_lanes(to, 0, 4) }
    }
}

/// [`Four::trunc`] of one number.
#[inline(always)]
fn trunc(x: f64) -> f64 {
    // From this magnitude on every number is an integer.
    if x.abs() < 4_503_599_627_370_496.0 {
        (x as i64 as f64).copysign(x)
    } else {
        x
    }
}

/// Orders the writes of [`Eight::stream`] before all later writes of this thread.
#[inline]
pub fn fence() {
    #[cfg(target_arch = "x86_64")]
    // Safety: SSE is part of x86_64.
    unsafe {
        core::arch::x86_64::_mm_sfence();
    }
}

/// Eight lanes. The methods act as those of [`Four`] with the same names.
pub trait Eight: Lanes {
    type Half: Four;
    /// How many of these vectors the registers hold.
    const REGISTERS: usize;
    fn load(from: &[f64; 8]) -> Self;
    fn load_start(from: &[f64]) -> Self;
    /// The numbers of `from`, which are at most eight, and `fill` in the lanes after them.
    #[inline(always)]
    fn load_part(from: &[f64], fill: f64) -> Self {
        let mut all = [fill; 8];
        all[..from.len()].copy_from_slice(from);
        Self::load(&all)
    }
    fn store(self, to: &mut [f64; 8]);
    /// Writes as many lanes as there is room for.
    #[inline(always)]
    fn store_start(self, to: &mut [f64]) {
        if let Some(to) = to.first_chunk_mut() {
            self.store(to);
            return;
        }
        let mut lanes = [0.0; 8];
        self.store(&mut lanes);
        for (to, lane) in to.iter_mut().zip(lanes) {
            *to = lane;
        }
    }
    #[inline(always)]
    fn array(self) -> [f64; 8] {
        let mut to = [0.0; 8];
        self.store(&mut to);
        to
    }
    /// The first and the last four lanes.
    fn halves(self) -> [Self::Half; 2];
    /// The vector with these [`halves`](Self::halves).
    fn whole(halves: [Self::Half; 2]) -> Self;
    fn thrice(self) -> [Self; 3];
    fn columns(packed: [Self; 3]) -> [Self; 3];
    fn packed(columns: [Self; 3]) -> [Self; 3];
    fn agree(self, other: Self) -> (Self, bool);
    fn from_i32_bits(from: &[u32; 8]) -> Self;
    fn low_bits(self, flip: u32) -> [u32; 8];
    /// Lane `2 i + 1` of `a` and lane `2 i` of `b` change places, for all `i`. Another call on
    /// the result gives `a` and `b` back.
    fn trade(a: Self, b: Self) -> (Self, Self);
    fn live(self) -> u32;
    /// Runs a job on the same kind of vectors in a function of its own. The code around the call
    /// stays small, and all callers share the code of the job.
    fn apart<J: Job>(job: J) -> J::Out;
    /// The first `a` numbers at `first`, then the first `b` numbers at `then`, then zeros.
    ///
    /// # Safety
    /// These numbers can be read, and `a + b` is at most eight.
    unsafe fn join(first: *const f64, a: usize, then: *const f64, b: usize) -> Self;
    /// Writes the lanes `from..until`, each to its own place after `to`.
    ///
    /// # Safety
    /// These places can be written, and `until` is at most eight.
    unsafe fn store_lanes(self, to: *mut f64, from: usize, until: usize);
    /// Writes all lanes, and past the caches if the CPU can do that. [`fence`] orders such
    /// writes before later ones.
    ///
    /// # Safety
    /// `to` has a multiple of 64 as its address, and all lanes can be written there.
    unsafe fn stream(self, to: *mut f64);

    /// The first and the second numbers of eight pairs. The lanes of both hold the pairs in the
    /// order `0 4 1 5 2 6 3 7`, which takes one `unpack` for each vector and no table of indices.
    #[inline(always)]
    fn load_pairs(pairs: &[[f64; 2]; 8]) -> (Self, Self) {
        let (v, _) = pairs.as_flattened().as_chunks();
        Self::trade(Self::load(&v[0]), Self::load(&v[1]))
    }

    /// Writes eight pairs from vectors with the lanes of [`Eight::load_pairs`].
    #[inline(always)]
    fn store_pairs((first, second): (Self, Self), pairs: &mut [[f64; 2]; 8]) {
        let (v, _) = pairs.as_flattened_mut().as_chunks_mut();
        let (a, b) = Self::trade(first, second);
        a.store(&mut v[0]);
        b.store(&mut v[1]);
    }

    /// The sum of all lanes, with rounding errors.
    #[inline(always)]
    fn total(self) -> f64 {
        let [first, last] = self.halves();
        let [a, b, c, d] = (first + last).array();
        (a + b) + (c + d)
    }

    /// The sum of all lanes of `v[i]` in lane `i`.
    #[inline(always)]
    fn totals(v: [Self; 8]) -> Self {
        let mut fours = [[Self::Half::splat(0.0); 4]; 2];
        for (four, v) in fours.as_flattened_mut().iter_mut().zip(&v) {
            let [first, last] = v.halves();
            *four = first + last;
        }
        let mut halves = [Self::Half::splat(0.0); 2];
        for (half, four) in halves.iter_mut().zip(&fours) {
            let [a, b, c, d] = Self::Half::transpose(*four);
            *half = (a + b) + (c + d);
        }
        Self::whole(halves)
    }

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

    /// [`Eight::last`] for the lanes of [`Eight::load_pairs`].
    #[inline(always)]
    fn last_pairs(k: usize) -> Self {
        Self::load(&LAST_PAIRS[k])
    }
}

static LAST: [[f64; 8]; 8] = last_masks();

static LAST_PAIRS: [[f64; 8]; 8] = {
    let mut masks = last_masks();
    let mut k = 0;
    while k < 8 {
        let [a, b, c, d, e, f, g, h] = masks[k];
        masks[k] = [a, e, b, f, c, g, d, h];
        k += 1;
    }
    masks
};

const fn last_masks() -> [[f64; 8]; 8] {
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
}

impl<F: Four> Eight for Pair<F> {
    type Half = F;
    const REGISTERS: usize = 8;
    #[inline(always)]
    fn load(from: &[f64; 8]) -> Self {
        let (v, _) = from.as_chunks();
        Self(F::load(&v[0]), F::load(&v[1]))
    }
    #[inline(always)]
    fn load_start(from: &[f64]) -> Self {
        let rest = from.get(4..).unwrap_or_default();
        Self(F::load_start(from), F::load_start(rest))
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
    fn whole([first, last]: [F; 2]) -> Self {
        Self(first, last)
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
    #[inline(always)]
    fn trade(a: Self, b: Self) -> (Self, Self) {
        let ((a0, b0), (a1, b1)) = (F::trade(a.0, b.0), F::trade(a.1, b.1));
        (Self(a0, a1), Self(b0, b1))
    }
    #[inline(always)]
    fn live(self) -> u32 {
        self.0.live() | self.1.live() << 4
    }
    #[inline(always)]
    fn apart<J: Job>(job: J) -> J::Out {
        F::apart(job)
    }
    #[inline(always)]
    unsafe fn join(first: *const f64, a: usize, then: *const f64, b: usize) -> Self {
        let low = if a < 4 { a } else { 4 };
        let rest = if b < 4 - low { b } else { 4 - low };
        let (next, more) = (first.wrapping_add(low), then.wrapping_add(rest));
        // Safety: the two halves read the numbers that the caller names.
        unsafe {
            Self(
                if low == 4 {
                    F::load(&*first.cast())
                } else {
                    F::join(first, low, then, rest)
                },
                if b - rest == 4 {
                    F::load(&*more.cast())
                } else {
                    F::join(next, a - low, more, b - rest)
                },
            )
        }
    }
    #[inline(always)]
    unsafe fn store_lanes(self, to: *mut f64, from: usize, until: usize) {
        let (a, b) = (from.min(4), until.min(4));
        // Safety: the two halves write the places that the caller names.
        unsafe {
            self.0.store_lanes(to, a, b);
            self.1.store_lanes(to.wrapping_add(4), from - a, until - b);
        }
    }
    #[inline(always)]
    unsafe fn stream(self, to: *mut f64) {
        // Safety: the caller names eight places.
        unsafe {
            self.0.stream(to);
            self.1.stream(to.add(4));
        }
    }
}

/// Four plain numbers.
type Numbers = Pair<Pair<f64>>;

#[inline(always)]
fn numbers(a: f64, b: f64, c: f64, d: f64) -> Numbers {
    Pair(Pair(a, b), Pair(c, d))
}

impl Four for Numbers {
    const REGISTERS: usize = 4;
    const FUSED: bool = cfg!(all(
        feature = "std",
        any(target_arch = "aarch64", target_feature = "fma")
    ));
    #[inline(always)]
    fn load(&[a, b, c, d]: &[f64; 4]) -> Self {
        numbers(a, b, c, d)
    }
    #[inline(always)]
    fn load_start(from: &[f64]) -> Self {
        let at = |i: usize| from.get(i).copied().unwrap_or_default();
        numbers(at(0), at(1), at(2), at(3))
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
    #[inline(always)]
    fn trade(a: Self, b: Self) -> (Self, Self) {
        let ([a0, a1, a2, a3], [b0, b1, b2, b3]) = (a.array(), b.array());
        (numbers(a0, b0, a2, b2), numbers(a1, b1, a3, b3))
    }
    #[inline(always)]
    fn live(self) -> u32 {
        let mut live = 0;
        for (i, x) in self.array().into_iter().enumerate() {
            live |= u32::from(x.to_bits() << 1 != 0) << i;
        }
        live
    }
    #[inline(never)]
    fn apart<J: Job>(job: J) -> J::Out {
        job.run::<Pair<Self>>()
    }
}

/// A computation on vectors of eight lanes.
///
/// `run` must be `#[inline(always)]`, and so must every function on vectors that it calls.
/// They then have the target features of the function that [`dispatch`] chose.
pub trait Job {
    type Out;
    fn run<E: Eight>(self) -> Self::Out;
}

/// A computation on vectors of four lanes.
///
/// `run` must be `#[inline(always)]`, and so must every function on vectors that it calls.
/// They then have the target features of the function that [`dispatch4`] chose.
pub trait Job4 {
    type Out;
    fn run<F: Four>(self) -> Self::Out;
}

#[cfg(not(all(target_arch = "aarch64", target_feature = "neon")))]
#[inline(never)]
fn run_plain4<J: Job4>(job: J) -> J::Out {
    job.run::<Numbers>()
}

/// Runs an 8-lane job with the widest vectors that this CPU has.
#[inline(always)]
pub fn dispatch<J: Job>(job: J) -> J::Out {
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
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    {
        neon::run_neon(job)
    }
    #[cfg(not(all(target_arch = "aarch64", target_feature = "neon")))]
    {
        Numbers::apart(job)
    }
}

/// Runs a 4-lane job with native 4-lane vectors when this CPU has them.
#[inline(always)]
pub fn dispatch4<J: Job4>(job: J) -> J::Out {
    #[cfg(all(feature = "std", target_arch = "x86_64"))]
    {
        if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
            // Safety: the CPU has AVX2 and FMA.
            return unsafe { x86::run_avx2_4(job) };
        }
    }
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    {
        neon::run_neon4(job)
    }
    #[cfg(not(all(target_arch = "aarch64", target_feature = "neon")))]
    {
        run_plain4(job)
    }
}

/// Whether the vectors of [`dispatch`] have a fused multiply-add of the CPU. Without one, a
/// fused operation takes as long as many others.
#[inline]
pub fn fused() -> bool {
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

    /// The results of an 8-lane job for each kind of vector that this CPU has.
    pub(crate) fn on_every_isa<J: Job + Copy>(job: J) -> Vec<(&'static str, J::Out)> {
        let plain = Some(("plain numbers", job.run::<Pair<Numbers>>()));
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
        #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
        let vectors = [Some(("NEON", neon::run_neon(job))), None];
        #[cfg(not(any(
            all(feature = "std", target_arch = "x86_64"),
            all(target_arch = "aarch64", target_feature = "neon"),
        )))]
        let vectors = [None, None];
        [plain].into_iter().chain(vectors).flatten().collect()
    }

    /// The results of a 4-lane job for each kind of vector that this CPU has.
    pub(crate) fn on_every_isa4<J: Job4 + Copy>(job: J) -> Vec<(&'static str, J::Out)> {
        let plain = Some(("plain numbers", job.run::<Numbers>()));
        #[cfg(all(feature = "std", target_arch = "x86_64"))]
        let vector = {
            use std::is_x86_feature_detected as has;
            // Safety: the CPU has AVX2 and FMA.
            (has!("avx2") && has!("fma")).then(|| ("AVX2", unsafe { x86::run_avx2_4(job) }))
        };
        #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
        let vector = Some(("NEON", neon::run_neon4(job)));
        #[cfg(not(any(
            all(feature = "std", target_arch = "x86_64"),
            all(target_arch = "aarch64", target_feature = "neon"),
        )))]
        let vector = None;
        [plain, vector].into_iter().flatten().collect()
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
    use super::{Eight, Four, Job, Job4, Pair};
    use core::arch::x86_64::*;

    // Safety of the intrinsics in this module: only the functions at the top create
    // vectors, and their callers check the CPU. Loads and stores go through references to
    // arrays of the size they touch.

    /// # Safety
    /// The CPU must have AVX-512F.
    #[target_feature(enable = "avx512f")]
    #[inline(never)]
    pub(super) unsafe fn run_avx512<J: Job>(job: J) -> J::Out {
        job.run::<Zmm>()
    }

    /// # Safety
    /// The CPU must have AVX2 and FMA.
    #[target_feature(enable = "avx2", enable = "fma")]
    #[inline(never)]
    pub(super) unsafe fn run_avx2<J: Job>(job: J) -> J::Out {
        job.run::<Pair<Ymm>>()
    }

    /// # Safety
    /// The CPU must have AVX2 and FMA.
    #[target_feature(enable = "avx2", enable = "fma")]
    pub(super) unsafe fn run_avx2_4<J: Job4>(job: J) -> J::Out {
        job.run::<Ymm>()
    }

    impl Four for Ymm {
        const REGISTERS: usize = 16;
        #[inline(always)]
        fn load(from: &[f64; 4]) -> Self {
            Self(unsafe { _mm256_loadu_pd(from.as_ptr()) })
        }
        #[inline(always)]
        fn load_start(from: &[f64]) -> Self {
            // Plain loads: some emulators read the whole vector for a masked load.
            let p = from.as_ptr();
            unsafe {
                let zero = _mm_setzero_pd();
                let (low, high) = match from.len() {
                    0 => (zero, zero),
                    1 => (_mm_load_sd(p), zero),
                    2 => (_mm_loadu_pd(p), zero),
                    3 => (_mm_loadu_pd(p), _mm_load_sd(p.add(2))),
                    _ => return Self(_mm256_loadu_pd(p)),
                };
                Self(_mm256_set_m128d(high, low))
            }
        }
        #[inline(always)]
        fn store(self, to: &mut [f64; 4]) {
            unsafe { _mm256_storeu_pd(to.as_mut_ptr(), self.0) };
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
        #[inline(always)]
        fn trade(a: Self, b: Self) -> (Self, Self) {
            unsafe {
                (
                    Self(_mm256_unpacklo_pd(a.0, b.0)),
                    Self(_mm256_unpackhi_pd(a.0, b.0)),
                )
            }
        }
        #[inline(always)]
        fn live(self) -> u32 {
            unsafe {
                let x = _mm256_castpd_si256(self.0);
                // Without the sign.
                let zero = _mm256_cmpeq_epi64(_mm256_add_epi64(x, x), _mm256_setzero_si256());
                _mm256_movemask_pd(_mm256_castsi256_pd(zero)) as u32 ^ 0xf
            }
        }
        #[inline(always)]
        fn apart<J: Job>(job: J) -> J::Out {
            // Safety: only code that runs with AVX2 and FMA has vectors of this type.
            unsafe { run_avx2(job) }
        }
        #[inline(always)]
        fn min(self, other: Self) -> Self {
            Self(unsafe { _mm256_min_pd(self.0, other.0) })
        }
        #[inline(always)]
        fn trunc(self) -> Self {
            const ZERO: i32 = _MM_FROUND_TO_ZERO | _MM_FROUND_NO_EXC;
            Self(unsafe { _mm256_round_pd::<ZERO>(self.0) })
        }
        #[inline(always)]
        fn where_less(self, low: Self, high: Self) -> Self {
            unsafe {
                let keep = _mm256_cmp_pd::<_CMP_LT_OQ>(low.0, high.0);
                Self(_mm256_and_pd(self.0, keep))
            }
        }
        #[inline(always)]
        fn any_sign([a, b, c]: [Self; 3]) -> bool {
            unsafe { _mm256_movemask_pd(_mm256_or_pd(_mm256_or_pd(a.0, b.0), c.0)) != 0 }
        }
        #[inline(always)]
        unsafe fn join(first: *const f64, a: usize, then: *const f64, b: usize) -> Self {
            unsafe {
                let (x, all) = (four_below(a), four_below(a + b));
                let y = _mm256_andnot_si256(x, all);
                let (x, y) = (
                    _mm256_maskload_pd(first, x),
                    _mm256_maskload_pd(then.wrapping_sub(a), y),
                );
                Self(_mm256_or_pd(x, y))
            }
        }
        #[inline(always)]
        unsafe fn store_lanes(self, to: *mut f64, from: usize, until: usize) {
            unsafe {
                let mask = _mm256_andnot_si256(four_below(from), four_below(until));
                _mm256_maskstore_pd(to, mask, self.0);
            }
        }
        #[inline(always)]
        unsafe fn stream(self, to: *mut f64) {
            unsafe { _mm256_stream_pd(to, self.0) }
        }
    }

    /// All bits set in the lanes before `lane <= 4`.
    #[inline(always)]
    unsafe fn four_below(lane: usize) -> __m256i {
        static SLIDE: [i64; 8] = [-1, -1, -1, -1, 0, 0, 0, 0];
        unsafe { _mm256_loadu_si256(SLIDE.as_ptr().add(4 - lane).cast()) }
    }

    /// The mask of the lanes before `lane <= 8`.
    #[inline(always)]
    fn eight_below(lane: usize) -> __mmask8 {
        (0xff_u32 >> (8 - lane)) as __mmask8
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
        fn load_start(from: &[f64]) -> Self {
            if let Some(from) = from.first_chunk() {
                return Self::load(from);
            }
            let mask = ((1_u32 << from.len()) - 1) as __mmask8;
            // The mask keeps the load inside the slice.
            Self(unsafe { _mm512_maskz_loadu_pd(mask, from.as_ptr()) })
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
        fn store_start(self, to: &mut [f64]) {
            if let Some(to) = to.first_chunk_mut() {
                self.store(to);
                return;
            }
            let mask = ((1_u32 << to.len()) - 1) as __mmask8;
            // The mask keeps the store inside the slice.
            unsafe { _mm512_mask_storeu_pd(to.as_mut_ptr(), mask, self.0) }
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
        fn whole([first, last]: [Ymm; 2]) -> Self {
            unsafe {
                let first = _mm512_castpd256_pd512(first.0);
                Self(_mm512_insertf64x4::<1>(first, last.0))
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
        #[inline(always)]
        fn trade(a: Self, b: Self) -> (Self, Self) {
            unsafe {
                (
                    Self(_mm512_unpacklo_pd(a.0, b.0)),
                    Self(_mm512_unpackhi_pd(a.0, b.0)),
                )
            }
        }
        #[inline(always)]
        fn live(self) -> u32 {
            let magnitude = i64::MAX;
            unsafe {
                let x = _mm512_castpd_si512(self.0);
                u32::from(_mm512_test_epi64_mask(x, _mm512_set1_epi64(magnitude)))
            }
        }
        #[inline(always)]
        fn apart<J: Job>(job: J) -> J::Out {
            // Safety: only code that runs with AVX-512F has vectors of this type.
            unsafe { run_avx512(job) }
        }
        #[inline(always)]
        unsafe fn join(first: *const f64, a: usize, then: *const f64, b: usize) -> Self {
            let (x, all) = (eight_below(a), eight_below(a + b));
            unsafe {
                let first = _mm512_maskz_loadu_pd(x, first);
                Self(_mm512_mask_loadu_pd(first, all & !x, then.wrapping_sub(a)))
            }
        }
        #[inline(always)]
        unsafe fn store_lanes(self, to: *mut f64, from: usize, until: usize) {
            let mask = eight_below(until) & !eight_below(from);
            unsafe { _mm512_mask_storeu_pd(to, mask, self.0) }
        }
        #[inline(always)]
        unsafe fn stream(self, to: *mut f64) {
            unsafe { _mm512_stream_pd(to, self.0) }
        }
    }
}

#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
mod neon {
    use super::super::neon::V64x2;
    use super::{Four, Job, Job4, Pair};
    use core::arch::aarch64::*;

    #[inline(never)]
    pub(super) fn run_neon<J: Job>(job: J) -> J::Out {
        job.run::<Pair<Pair<V64x2>>>()
    }

    #[inline(never)]
    pub(super) fn run_neon4<J: Job4>(job: J) -> J::Out {
        job.run::<Pair<V64x2>>()
    }

    #[inline(always)]
    fn pair(a: f64, b: f64) -> V64x2 {
        unsafe { V64x2(vld1q_f64([a, b].as_ptr())) }
    }

    impl Four for Pair<V64x2> {
        const REGISTERS: usize = 16;
        #[inline(always)]
        fn load(from: &[f64; 4]) -> Self {
            unsafe {
                let p = from.as_ptr();
                Self(V64x2(vld1q_f64(p)), V64x2(vld1q_f64(p.add(2))))
            }
        }
        #[inline(always)]
        fn load_start(from: &[f64]) -> Self {
            let mut lanes = [0.0; 4];
            for (dst, &src) in lanes.iter_mut().zip(from) {
                *dst = src;
            }
            Self::load(&lanes)
        }
        #[inline(always)]
        fn store(self, to: &mut [f64; 4]) {
            unsafe {
                let p = to.as_mut_ptr();
                vst1q_f64(p, self.0.0);
                vst1q_f64(p.add(2), self.1.0);
            }
        }
        #[inline(always)]
        fn array(self) -> [f64; 4] {
            let mut to = [0.0; 4];
            self.store(&mut to);
            to
        }
        #[inline(always)]
        fn row(&[x, y, z]: &[f64; 3]) -> Self {
            Self(pair(x, y), pair(z, 0.0))
        }
        #[inline(always)]
        fn thrice(self) -> [Self; 3] {
            let [a, b, c, d] = self.array();
            [
                Self(pair(a, a), pair(a, b)),
                Self(pair(b, b), pair(c, c)),
                Self(pair(c, d), pair(d, d)),
            ]
        }
        #[inline(always)]
        fn cycle(self) -> [Self; 2] {
            let [x, y, z, _] = self.array();
            [Self(pair(x, y), pair(z, x)), Self(pair(y, z), pair(x, y))]
        }
        #[inline(always)]
        fn columns([p, q, r]: [Self; 3]) -> [Self; 3] {
            let [x0, y0, z0, x1] = p.array();
            let [y1, z1, x2, y2] = q.array();
            let [z2, x3, y3, z3] = r.array();
            [
                Self(pair(x0, x1), pair(x2, x3)),
                Self(pair(y0, y1), pair(y2, y3)),
                Self(pair(z0, z1), pair(z2, z3)),
            ]
        }
        #[inline(always)]
        fn packed([x, y, z]: [Self; 3]) -> [Self; 3] {
            let [x0, x1, x2, x3] = x.array();
            let [y0, y1, y2, y3] = y.array();
            let [z0, z1, z2, z3] = z.array();
            [
                Self(pair(x0, y0), pair(z0, x1)),
                Self(pair(y1, z1), pair(x2, y2)),
                Self(pair(z2, x3), pair(y3, z3)),
            ]
        }
        #[inline(always)]
        fn split([p, q, r]: [Self; 3]) -> [Self; 4] {
            let [x0, y0, z0, x1] = p.array();
            let [y1, z1, x2, y2] = q.array();
            let [z2, x3, y3, z3] = r.array();
            [
                Self(pair(x0, y0), pair(z0, 0.0)),
                Self(pair(x1, y1), pair(z1, 0.0)),
                Self(pair(x2, y2), pair(z2, 0.0)),
                Self(pair(x3, y3), pair(z3, 0.0)),
            ]
        }
        #[inline(always)]
        fn transpose([a, b, c, d]: [Self; 4]) -> [Self; 4] {
            unsafe {
                let ab_lo0 = vtrn1q_f64(a.0.0, b.0.0);
                let ab_lo1 = vtrn2q_f64(a.0.0, b.0.0);
                let ab_hi0 = vtrn1q_f64(a.1.0, b.1.0);
                let ab_hi1 = vtrn2q_f64(a.1.0, b.1.0);
                let cd_lo0 = vtrn1q_f64(c.0.0, d.0.0);
                let cd_lo1 = vtrn2q_f64(c.0.0, d.0.0);
                let cd_hi0 = vtrn1q_f64(c.1.0, d.1.0);
                let cd_hi1 = vtrn2q_f64(c.1.0, d.1.0);
                [
                    Self(V64x2(ab_lo0), V64x2(cd_lo0)),
                    Self(V64x2(ab_lo1), V64x2(cd_lo1)),
                    Self(V64x2(ab_hi0), V64x2(cd_hi0)),
                    Self(V64x2(ab_hi1), V64x2(cd_hi1)),
                ]
            }
        }
        #[inline(always)]
        fn agree(self, other: Self) -> (Self, bool) {
            unsafe {
                let all1 = vdupq_n_u64(u64::MAX);
                let d0 = veorq_u64(vceqq_f64(self.0.0, other.0.0), all1);
                let d1 = veorq_u64(vceqq_f64(self.1.0, other.1.0), all1);
                let x0 = vreinterpretq_f64_u64(vorrq_u64(vreinterpretq_u64_f64(self.0.0), d0));
                let x1 = vreinterpretq_f64_u64(vorrq_u64(vreinterpretq_u64_f64(self.1.0), d1));
                let any = vorrq_u64(d0, d1);
                let differ = (vgetq_lane_u64::<0>(any) | vgetq_lane_u64::<1>(any)) != 0;
                (Self(V64x2(x0), V64x2(x1)), differ)
            }
        }
        #[inline(always)]
        fn from_i32_bits(from: &[u32; 4]) -> Self {
            unsafe {
                let x = vreinterpretq_s32_u32(vld1q_u32(from.as_ptr()));
                let (first, last) = (vmovl_s32(vget_low_s32(x)), vmovl_high_s32(x));
                Self(V64x2(vcvtq_f64_s64(first)), V64x2(vcvtq_f64_s64(last)))
            }
        }
        #[inline(always)]
        fn low_bits(self, flip: u32) -> [u32; 4] {
            let mut to = [0; 4];
            unsafe {
                let low = vmovn_high_u64(
                    vmovn_u64(vreinterpretq_u64_f64(self.0.0)),
                    vreinterpretq_u64_f64(self.1.0),
                );
                vst1q_u32(to.as_mut_ptr(), veorq_u32(low, vdupq_n_u32(flip)));
            }
            to
        }
        #[inline(always)]
        fn trade(a: Self, b: Self) -> (Self, Self) {
            let ([a0, a1, a2, a3], [b0, b1, b2, b3]) = (a.array(), b.array());
            (
                Self(pair(a0, b0), pair(a2, b2)),
                Self(pair(a1, b1), pair(a3, b3)),
            )
        }
        #[inline(always)]
        fn live(self) -> u32 {
            let mut live = 0;
            for (i, x) in self.array().into_iter().enumerate() {
                live |= u32::from(x.to_bits() << 1 != 0) << i;
            }
            live
        }
        #[inline(always)]
        fn apart<J: Job>(job: J) -> J::Out {
            run_neon(job)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::testing::on_every_isa;
    use super::*;
    use alloc::{vec, vec::Vec};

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
            assert_eq!(eight(E::whole([low, high])), v);
            assert_eq!(E::load(&v).total(), 28.0);
            let mut each = [E::load(&v); 8];
            for (i, each) in each.iter_mut().enumerate() {
                *each = *each + E::splat((10 * i) as f64);
            }
            assert_eq!(eight(E::totals(each)), v.map(|i| 28.0 + 80.0 * i));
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

            let pairs: [[f64; 2]; 8] = core::array::from_fn(|i| [i as f64, 10.0 + i as f64]);
            let (first, second) = E::load_pairs(&pairs);
            let order = [0.0, 4.0, 1.0, 5.0, 2.0, 6.0, 3.0, 7.0];
            assert_eq!(eight(first), order);
            assert_eq!(eight(second), order.map(|i| 10.0 + i));
            let mut back = [[0.0; 2]; 8];
            E::store_pairs((first, second), &mut back);
            assert_eq!(back, pairs);
            for k in 0..8 {
                let kept = eight(second.and(E::last_pairs(k)));
                let want = order.map(|i| if i + k as f64 >= 8.0 { 10.0 + i } else { 0.0 });
                assert_eq!(kept, want, "the last {k} pairs");
            }

            let (p, q) = (v.map(|x| x + 20.0), v.map(|x| x + 40.0));
            for a in 0..=8 {
                for b in 0..=8 - a {
                    // Safety: both arrays hold eight numbers.
                    let joined = eight(unsafe { E::join(p.as_ptr(), a, q.as_ptr(), b) });
                    let mut want = [0.0; 8];
                    want[..a].copy_from_slice(&p[..a]);
                    want[a..a + b].copy_from_slice(&q[..b]);
                    assert_eq!(joined, want, "{a} and {b}");
                }
                for until in a..=8 {
                    let (mut to, mut want) = (q, q);
                    // Safety: the array holds eight numbers.
                    unsafe { E::load(&p).store_lanes(to.as_mut_ptr(), a, until) };
                    want[a..until].copy_from_slice(&p[a..until]);
                    assert_eq!(to, want, "{a} to {until}");
                }
            }
            #[repr(align(64))]
            struct Line([f64; 8]);
            let mut line = Line([0.0; 8]);
            // Safety: the array holds eight numbers and starts at a multiple of 64.
            unsafe { E::load(&p).stream(line.0.as_mut_ptr()) };
            fence();
            assert_eq!(line.0, p);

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

    /// Some numbers, for the parts of a vector.
    #[derive(Clone, Copy)]
    struct Parts<'a>(&'a [f64]);

    impl Job for Parts<'_> {
        /// The numbers in a vector and in as many places, and the lanes that are not zero.
        type Out = ([u64; 8], Vec<u64>, u32);
        #[inline(always)]
        fn run<E: Eight>(self) -> Self::Out {
            let x = E::load_start(self.0);
            let mut out = vec![7.0; self.0.len()];
            x.store_start(&mut out);
            let out = out.into_iter().map(f64::to_bits).collect();
            (eight(x).map(f64::to_bits), out, x.live())
        }
    }

    /// The first vector, which another function has read.
    #[derive(Clone, Copy)]
    struct Apart<'a>(&'a [f64]);

    impl Job for Apart<'_> {
        type Out = ([u64; 8], Vec<u64>, u32);
        #[inline(always)]
        fn run<E: Eight>(self) -> Self::Out {
            E::apart(Parts(self.0))
        }
    }

    /// Nothing is read or written past the end, which lies at the end of an allocation.
    #[test]
    fn parts_of_a_vector_end_with_zeros() {
        let all = [
            1.0,
            f64::NAN,
            -0.0,
            f64::from_bits(1),
            0.0,
            -5.0,
            f64::NEG_INFINITY,
            -f64::MIN_POSITIVE,
            3.0,
            4.0,
        ];
        for first in 0..all.len() {
            for end in first..=all.len() {
                let some = all[first..end].to_vec();
                let mut want = [0; 8];
                let mut live = 0;
                for (lane, x) in some.iter().take(8).enumerate() {
                    want[lane] = x.to_bits();
                    live |= u32::from(*x != 0.0) << lane;
                }
                let mut out = vec![7.0f64.to_bits(); some.len()];
                let len = some.len().min(8);
                out[..len].copy_from_slice(&want[..len]);
                let want = (want, out, live);
                for (isa, got) in on_every_isa(Parts(&some)) {
                    assert_eq!(got, want, "{isa}, {some:?}");
                }
                for (isa, got) in on_every_isa(Apart(&some)) {
                    assert_eq!(got, want, "{isa}, {some:?}");
                }
            }
        }
    }

    /// The operations that only vectors of four lanes have.
    #[derive(Clone, Copy)]
    struct OfFour([[f64; 4]; 3]);

    impl Job for OfFour {
        type Out = ([[u64; 4]; 3], bool);
        #[inline(always)]
        fn run<E: Eight>(self) -> Self::Out {
            let [a, b, c] = self.0;
            let v = [E::Half::load(&a), E::Half::load(&b), E::Half::load(&c)];
            let values = [v[0].min(v[1]), v[0].trunc(), v[2].where_less(v[0], v[1])];
            let bits = |x: [f64; 4]| x.map(f64::to_bits);
            let [p, q, r] = values;
            (
                [bits(p.array()), bits(q.array()), bits(r.array())],
                E::Half::any_sign(v),
            )
        }
    }

    #[test]
    fn four_lanes_compare_and_truncate() {
        let numbers = [
            0.0,
            -0.0,
            0.5,
            -0.5,
            1.0,
            -1.0,
            1.5,
            -2.5,
            4_503_599_627_370_495.5,
            -4_503_599_627_370_495.5,
            4_503_599_627_370_497.0,
            -1e300,
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::NAN,
        ];
        for a in numbers {
            for b in numbers {
                for lane in 0..4 {
                    // Three lanes stay the same.
                    let mut v = [[3.25; 4], [2.0; 4], [7.0; 4]];
                    (v[0][lane], v[1][lane]) = (a, b);
                    let mut want = [[2.0_f64; 4], [3.0; 4], [0.0; 4]];
                    want[0][lane] = if a < b { a } else { b };
                    want[1][lane] = if a.is_nan() { a } else { a.trunc() };
                    want[2][lane] = if a < b { 7.0 } else { 0.0 };
                    let sign = a.is_sign_negative() || b.is_sign_negative();
                    for (isa, got) in on_every_isa(OfFour(v)) {
                        let want = want.map(|x| x.map(f64::to_bits));
                        assert_eq!(got, (want, sign), "{isa}, {a:e} and {b:e} in lane {lane}");
                    }
                }
            }
        }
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
