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
/// real arithmetic whenever `s` does not overflow.
#[inline(always)]
pub fn two_sum(a: f64, b: f64) -> (f64, f64) {
    let s = a + b;
    let z = s - a;
    let e = (a - (s - z)) + (b - z);
    (s, e)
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

/// Dekker's error-free two-product without requiring hardware FMA.
///
/// Returns `(p, e)` with `p = fl(a * b)` and `a * b == p + e` exactly whenever
/// neither the Veltkamp split overflows nor the product underflows.
#[inline(always)]
pub fn two_prod(a: f64, b: f64) -> (f64, f64) {
    let p = a * b;
    let (ah, al) = veltkamp_split(a);
    let (bh, bl) = veltkamp_split(b);
    let e = ((ah * bh - p) + ah * bl + al * bh) + al * bl;
    (p, e)
}

/// Fused multiply-add helper that uses hardware/std `f64::mul_add` when `std`
/// is enabled and falls back to exact Dekker/Boldo--Melquiond software FMA in `no_std`.
#[inline(always)]
pub(crate) fn fma_f64(a: f64, b: f64, c: f64) -> f64 {
    #[cfg(feature = "std")]
    {
        a.mul_add(b, c)
    }
    #[cfg(not(feature = "std"))]
    {
        exact_fma_ro(a, b, c)
    }
}

/// FMA error-free two-product (Algorithm 3.5 of Ogita, Rump & Oishi 2005).
///
/// Returns `(p, e)` with `p = fl(a * b)` and `e = fma(a, b, -p)` so
/// `a * b == p + e` exactly whenever `p` neither overflows nor underflows.
/// Under `no_std`, delegates to exact Veltkamp--Dekker [`two_prod`].
#[inline(always)]
pub fn two_prod_fma(a: f64, b: f64) -> (f64, f64) {
    #[cfg(feature = "std")]
    {
        let p = a * b;
        let e = a.mul_add(b, -p);
        (p, e)
    }
    #[cfg(not(feature = "std"))]
    {
        two_prod(a, b)
    }
}

/// Boldo--Melquiond (IEEE TC 2008, Algorithm 5.4) round-to-odd exact software
/// FMA returning the bitwise-exact IEEE-754 fused multiply-add `fma(a, b, c)`
/// without hardware FMA instructions on normal inputs in range, falling back
/// to `f64::mul_add` (under `std`) or `a * b + c` (under `no_std`) on extreme exponents.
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
        {
            a.mul_add(b, c)
        }
        #[cfg(not(feature = "std"))]
        {
            a * b + c
        }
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
        let (s, e) = two_sum(self.sum, x);
        self.sum = s;
        self.comp += e;
    }

    /// Add `a * b` into the compensated sum using [`two_prod_fma`] + [`two_sum`].
    #[inline(always)]
    pub fn add_prod(&mut self, a: f64, b: f64) {
        let (h, r) = two_prod_fma(a, b);
        let (s, q) = two_sum(self.sum, h);
        self.sum = s;
        self.comp += q + r;
    }

    /// Add `a * b` using Dekker's [`two_prod`] (no FMA) + [`two_sum`].
    #[inline(always)]
    pub fn add_prod_dekker(&mut self, a: f64, b: f64) {
        let (h, r) = two_prod(a, b);
        let (s, q) = two_sum(self.sum, h);
        self.sum = s;
        self.comp += q + r;
    }

    /// Merge another [`Sum2`] accumulator into `self` (for parallel fold/reduce).
    #[inline(always)]
    pub fn merge(&mut self, other: Self) {
        let (s, e) = two_sum(self.sum, other.sum);
        self.sum = s;
        self.comp += e + other.comp;
    }

    /// Final compensated value `fl(sum + comp)`.
    #[inline(always)]
    pub fn value(&self) -> f64 {
        self.sum + self.comp
    }

    /// Normalized `(hi, lo)` pair from `two_sum(sum, comp)`.
    #[inline(always)]
    pub fn normalized(&self) -> (f64, f64) {
        two_sum(self.sum, self.comp)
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
        self.add(other.comp);
    }

    /// Final compensated total `fl(sum + comp)`.
    #[inline(always)]
    pub fn total(&self) -> f64 {
        self.sum + self.comp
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
    let mut acc = Sum2::new();
    for &x in values {
        acc.add(x);
    }
    acc.value()
}

/// Strictly sequential left-to-right Ogita--Rump--Oishi `Dot2` (FMA).
#[inline]
pub fn dot2_seq(x: &[f64], y: &[f64]) -> f64 {
    debug_assert_eq!(x.len(), y.len());
    let mut acc = Sum2::new();
    for (&a, &b) in x.iter().zip(y.iter()) {
        acc.add_prod(a, b);
    }
    acc.value()
}

/// `Dot2` using Dekker's non-FMA two-product.
#[inline]
pub fn dot2_dekker(x: &[f64], y: &[f64]) -> f64 {
    debug_assert_eq!(x.len(), y.len());
    let mut acc = Sum2::new();
    for (&a, &b) in x.iter().zip(y.iter()) {
        acc.add_prod_dekker(a, b);
    }
    acc.value()
}

// ============================================================================
// SOTA SIMD-accelerated Sum2 and Dot2 (AVX-512F -> AVX2+FMA -> NEON -> 4-way)
// ============================================================================

/// Shortest input the SIMD `Sum2` / `Dot2` kernels accept.
///
/// [`crate::tuned_profiles::default_cpu_profile`] records the validated
/// unroll for this translation unit. The kernels keep their existing lane
/// widths (AVX-512F 16, AVX2 8, NEON 4, scalar 4). The floor stays at least
/// 16, so a 4-lane portable tile cannot move short vectors off the scalar
/// path. A wider recorded tile only raises the floor.
#[inline]
const fn simd_dispatch_floor() -> usize {
    let lanes = crate::tuned_profiles::default_cpu_profile().sum2_unroll_lanes as usize;
    if lanes > 16 { lanes } else { 16 }
}

/// SIMD-accelerated Ogita--Rump--Oishi `Sum2` compensated sum.
///
/// Uses runtime-dispatched AVX-512F (16 independent lanes), AVX2 (8 lanes),
/// AArch64 NEON (4 lanes), or 4-way ILP unrolled scalar accumulators, combined
/// via exact [`Sum2::merge`] tree reduction.
#[inline]
pub fn sum2(values: &[f64]) -> f64 {
    if values.len() < simd_dispatch_floor() {
        return sum2_seq(values);
    }
    #[cfg(all(feature = "std", target_arch = "x86_64"))]
    {
        if std::is_x86_feature_detected!("avx512f")
            && values.len() >= simd_dispatch_floor().saturating_mul(2)
        {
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
    sum2_unrolled4(values)
}

/// SIMD-accelerated Ogita--Rump--Oishi `Dot2` compensated dot product.
///
/// Uses runtime-dispatched AVX-512F (16 independent FMA+TwoSum lanes),
/// AVX2+FMA (8 lanes), AArch64 NEON (4 lanes), or 4-way ILP unrolled scalar
/// accumulators, combined via exact [`Sum2::merge`] tree reduction.
#[inline]
pub fn dot2(x: &[f64], y: &[f64]) -> f64 {
    assert_eq!(x.len(), y.len(), "dot2: slice lengths differ");
    if x.len() < simd_dispatch_floor() {
        return dot2_seq(x, y);
    }
    #[cfg(all(feature = "std", target_arch = "x86_64"))]
    {
        if std::is_x86_feature_detected!("avx512f")
            && x.len() >= simd_dispatch_floor().saturating_mul(2)
        {
            // Safety: runtime check confirmed AVX-512F (includes FMA).
            return unsafe { dot2_avx512(x, y) };
        }
        if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
            // Safety: runtime check confirmed AVX2 + FMA.
            return unsafe { dot2_avx2_fma(x, y) };
        }
    }
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    {
        return unsafe { dot2_neon(x, y) };
    }
    dot2_unrolled4(x, y)
}

#[inline]
fn sum2_unrolled4(values: &[f64]) -> f64 {
    let mut a0 = Sum2::new();
    let mut a1 = Sum2::new();
    let mut a2 = Sum2::new();
    let mut a3 = Sum2::new();
    let (chunks, rem) = values.as_chunks::<4>();
    for ch in chunks {
        a0.add(ch[0]);
        a1.add(ch[1]);
        a2.add(ch[2]);
        a3.add(ch[3]);
    }
    for &x in rem {
        a0.add(x);
    }
    a0.merge(a1);
    a2.merge(a3);
    a0.merge(a2);
    a0.value()
}

#[inline]
fn dot2_unrolled4(x: &[f64], y: &[f64]) -> f64 {
    let mut a0 = Sum2::new();
    let mut a1 = Sum2::new();
    let mut a2 = Sum2::new();
    let mut a3 = Sum2::new();
    let (cx, rx) = x.as_chunks::<4>();
    let (cy, ry) = y.as_chunks::<4>();
    for (xc, yc) in cx.iter().zip(cy.iter()) {
        a0.add_prod(xc[0], yc[0]);
        a1.add_prod(xc[1], yc[1]);
        a2.add_prod(xc[2], yc[2]);
        a3.add_prod(xc[3], yc[3]);
    }
    for (&xv, &yv) in rx.iter().zip(ry.iter()) {
        a0.add_prod(xv, yv);
    }
    a0.merge(a1);
    a2.merge(a3);
    a0.merge(a2);
    a0.value()
}

#[cfg(all(feature = "std", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
unsafe fn sum2_avx2(values: &[f64]) -> f64 {
    use core::arch::x86_64::{
        __m256d, _mm256_add_pd, _mm256_loadu_pd, _mm256_setzero_pd, _mm256_storeu_pd, _mm256_sub_pd,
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

    let n = values.len();
    let ptr = values.as_ptr();
    let mut s0 = _mm256_setzero_pd();
    let mut c0 = _mm256_setzero_pd();
    let mut s1 = _mm256_setzero_pd();
    let mut c1 = _mm256_setzero_pd();

    let mut i = 0usize;
    while i + 8 <= n {
        let x0 = unsafe { _mm256_loadu_pd(ptr.add(i)) };
        let x1 = unsafe { _mm256_loadu_pd(ptr.add(i + 4)) };
        unsafe {
            two_sum_step(&mut s0, &mut c0, x0);
            two_sum_step(&mut s1, &mut c1, x1);
        }
        i += 8;
    }
    if i + 4 <= n {
        let x0 = unsafe { _mm256_loadu_pd(ptr.add(i)) };
        unsafe { two_sum_step(&mut s0, &mut c0, x0) };
        i += 4;
    }

    // Merge the two 4-lane vectors into s0/c0 via vector TwoSum
    let t = _mm256_add_pd(s0, s1);
    let z = _mm256_sub_pd(t, s0);
    let e = _mm256_add_pd(_mm256_sub_pd(s0, _mm256_sub_pd(t, z)), _mm256_sub_pd(s1, z));
    let s_fin = t;
    let c_fin = _mm256_add_pd(_mm256_add_pd(c0, c1), e);

    let mut sa = [0.0_f64; 4];
    let mut ca = [0.0_f64; 4];
    unsafe {
        _mm256_storeu_pd(sa.as_mut_ptr(), s_fin);
        _mm256_storeu_pd(ca.as_mut_ptr(), c_fin);
    }

    let mut acc = Sum2::from_parts(sa[0], ca[0]);
    for lane in 1..4 {
        acc.merge(Sum2::from_parts(sa[lane], ca[lane]));
    }
    while i < n {
        acc.add(unsafe { *ptr.add(i) });
        i += 1;
    }
    acc.value()
}

#[cfg(all(feature = "std", target_arch = "x86_64"))]
#[target_feature(enable = "avx512f")]
unsafe fn sum2_avx512(values: &[f64]) -> f64 {
    use core::arch::x86_64::{
        __m512d, _mm512_add_pd, _mm512_loadu_pd, _mm512_setzero_pd, _mm512_storeu_pd, _mm512_sub_pd,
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
    let mut s1 = _mm512_setzero_pd();
    let mut c1 = _mm512_setzero_pd();

    let mut i = 0usize;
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

    let t = _mm512_add_pd(s0, s1);
    let z = _mm512_sub_pd(t, s0);
    let e = _mm512_add_pd(_mm512_sub_pd(s0, _mm512_sub_pd(t, z)), _mm512_sub_pd(s1, z));
    let s_fin = t;
    let c_fin = _mm512_add_pd(_mm512_add_pd(c0, c1), e);

    let mut sa = [0.0_f64; 8];
    let mut ca = [0.0_f64; 8];
    unsafe {
        _mm512_storeu_pd(sa.as_mut_ptr(), s_fin);
        _mm512_storeu_pd(ca.as_mut_ptr(), c_fin);
    }

    let mut acc = Sum2::from_parts(sa[0], ca[0]);
    for lane in 1..8 {
        acc.merge(Sum2::from_parts(sa[lane], ca[lane]));
    }
    while i < n {
        acc.add(unsafe { *ptr.add(i) });
        i += 1;
    }
    acc.value()
}

#[cfg(all(feature = "std", target_arch = "x86_64"))]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot2_avx2_fma(x: &[f64], y: &[f64]) -> f64 {
    use core::arch::x86_64::{
        __m256d, _mm256_add_pd, _mm256_fmsub_pd, _mm256_loadu_pd, _mm256_mul_pd, _mm256_setzero_pd,
        _mm256_storeu_pd, _mm256_sub_pd,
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

    let n = x.len();
    let px = x.as_ptr();
    let py = y.as_ptr();
    let mut p0 = _mm256_setzero_pd();
    let mut c0 = _mm256_setzero_pd();
    let mut p1 = _mm256_setzero_pd();
    let mut c1 = _mm256_setzero_pd();

    let mut i = 0usize;
    while i + 8 <= n {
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
    if i + 4 <= n {
        let a0 = unsafe { _mm256_loadu_pd(px.add(i)) };
        let b0 = unsafe { _mm256_loadu_pd(py.add(i)) };
        unsafe { dot2_step(&mut p0, &mut c0, a0, b0) };
        i += 4;
    }

    let t = _mm256_add_pd(p0, p1);
    let z = _mm256_sub_pd(t, p0);
    let e = _mm256_add_pd(_mm256_sub_pd(p0, _mm256_sub_pd(t, z)), _mm256_sub_pd(p1, z));
    let p_fin = t;
    let c_fin = _mm256_add_pd(_mm256_add_pd(c0, c1), e);

    let mut pa = [0.0_f64; 4];
    let mut ca = [0.0_f64; 4];
    unsafe {
        _mm256_storeu_pd(pa.as_mut_ptr(), p_fin);
        _mm256_storeu_pd(ca.as_mut_ptr(), c_fin);
    }

    let mut acc = Sum2::from_parts(pa[0], ca[0]);
    for lane in 1..4 {
        acc.merge(Sum2::from_parts(pa[lane], ca[lane]));
    }
    while i < n {
        acc.add_prod(unsafe { *px.add(i) }, unsafe { *py.add(i) });
        i += 1;
    }
    acc.value()
}

#[cfg(all(feature = "std", target_arch = "x86_64"))]
#[target_feature(enable = "avx512f")]
unsafe fn dot2_avx512(x: &[f64], y: &[f64]) -> f64 {
    use core::arch::x86_64::{
        __m512d, _mm512_add_pd, _mm512_fmsub_pd, _mm512_loadu_pd, _mm512_mul_pd, _mm512_setzero_pd,
        _mm512_storeu_pd, _mm512_sub_pd,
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
    let mut p1 = _mm512_setzero_pd();
    let mut c1 = _mm512_setzero_pd();

    let mut i = 0usize;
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
    let p_fin = t;
    let c_fin = _mm512_add_pd(_mm512_add_pd(c0, c1), e);

    let mut pa = [0.0_f64; 8];
    let mut ca = [0.0_f64; 8];
    unsafe {
        _mm512_storeu_pd(pa.as_mut_ptr(), p_fin);
        _mm512_storeu_pd(ca.as_mut_ptr(), c_fin);
    }

    let mut acc = Sum2::from_parts(pa[0], ca[0]);
    for lane in 1..8 {
        acc.merge(Sum2::from_parts(pa[lane], ca[lane]));
    }
    while i < n {
        acc.add_prod(unsafe { *px.add(i) }, unsafe { *py.add(i) });
        i += 1;
    }
    acc.value()
}

#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
unsafe fn sum2_neon(values: &[f64]) -> f64 {
    use core::arch::aarch64::{
        float64x2_t, vaddq_f64, vdupq_n_f64, vld1q_f64, vst1q_f64, vsubq_f64,
    };

    #[inline(always)]
    unsafe fn two_sum_step(s: &mut float64x2_t, c: &mut float64x2_t, x: float64x2_t) {
        unsafe {
            let t = vaddq_f64(*s, x);
            let z = vsubq_f64(t, *s);
            let e = vaddq_f64(vsubq_f64(*s, vsubq_f64(t, z)), vsubq_f64(x, z));
            *c = vaddq_f64(*c, e);
            *s = t;
        }
    }

    let n = values.len();
    let ptr = values.as_ptr();
    let mut s0 = vdupq_n_f64(0.0);
    let mut c0 = vdupq_n_f64(0.0);
    let mut s1 = vdupq_n_f64(0.0);
    let mut c1 = vdupq_n_f64(0.0);
    let mut i = 0usize;
    while i + 4 <= n {
        let x0 = unsafe { vld1q_f64(ptr.add(i)) };
        let x1 = unsafe { vld1q_f64(ptr.add(i + 2)) };
        unsafe {
            two_sum_step(&mut s0, &mut c0, x0);
            two_sum_step(&mut s1, &mut c1, x1);
        }
        i += 4;
    }
    let t = vaddq_f64(s0, s1);
    let z = vsubq_f64(t, s0);
    let e = vaddq_f64(vsubq_f64(s0, vsubq_f64(t, z)), vsubq_f64(s1, z));
    let c_fin = vaddq_f64(vaddq_f64(c0, c1), e);
    let mut sa = [0.0_f64; 2];
    let mut ca = [0.0_f64; 2];
    unsafe {
        vst1q_f64(sa.as_mut_ptr(), t);
        vst1q_f64(ca.as_mut_ptr(), c_fin);
    }
    let mut acc = Sum2::from_parts(sa[0], ca[0]);
    acc.merge(Sum2::from_parts(sa[1], ca[1]));
    while i < n {
        acc.add(unsafe { *ptr.add(i) });
        i += 1;
    }
    acc.value()
}

#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
unsafe fn dot2_neon(x: &[f64], y: &[f64]) -> f64 {
    use core::arch::aarch64::{
        float64x2_t, vaddq_f64, vdupq_n_f64, vfmaq_f64, vld1q_f64, vmulq_f64, vnegq_f64, vst1q_f64,
        vsubq_f64,
    };

    #[inline(always)]
    unsafe fn dot2_step(p: &mut float64x2_t, c: &mut float64x2_t, a: float64x2_t, b: float64x2_t) {
        unsafe {
            let h = vmulq_f64(a, b);
            let r = vfmaq_f64(vnegq_f64(h), a, b);
            let t = vaddq_f64(*p, h);
            let z = vsubq_f64(t, *p);
            let q = vaddq_f64(vsubq_f64(*p, vsubq_f64(t, z)), vsubq_f64(h, z));
            *c = vaddq_f64(*c, vaddq_f64(q, r));
            *p = t;
        }
    }

    let n = x.len();
    let px = x.as_ptr();
    let py = y.as_ptr();
    let mut p0 = vdupq_n_f64(0.0);
    let mut c0 = vdupq_n_f64(0.0);
    let mut p1 = vdupq_n_f64(0.0);
    let mut c1 = vdupq_n_f64(0.0);
    let mut i = 0usize;
    while i + 4 <= n {
        let a0 = unsafe { vld1q_f64(px.add(i)) };
        let b0 = unsafe { vld1q_f64(py.add(i)) };
        let a1 = unsafe { vld1q_f64(px.add(i + 2)) };
        let b1 = unsafe { vld1q_f64(py.add(i + 2)) };
        unsafe {
            dot2_step(&mut p0, &mut c0, a0, b0);
            dot2_step(&mut p1, &mut c1, a1, b1);
        }
        i += 4;
    }
    let t = vaddq_f64(p0, p1);
    let z = vsubq_f64(t, p0);
    let e = vaddq_f64(vsubq_f64(p0, vsubq_f64(t, z)), vsubq_f64(p1, z));
    let c_fin = vaddq_f64(vaddq_f64(c0, c1), e);
    let mut pa = [0.0_f64; 2];
    let mut ca = [0.0_f64; 2];
    unsafe {
        vst1q_f64(pa.as_mut_ptr(), t);
        vst1q_f64(ca.as_mut_ptr(), c_fin);
    }
    let mut acc = Sum2::from_parts(pa[0], ca[0]);
    acc.merge(Sum2::from_parts(pa[1], ca[1]));
    while i < n {
        acc.add_prod(unsafe { *px.add(i) }, unsafe { *py.add(i) });
        i += 1;
    }
    acc.value()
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
    total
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
    sum_k(&terms, k)
}

// ============================================================================
// Compensated dense GEMV / GEMM and sparse CSR residual
// ============================================================================

/// Compensated row-major dense matrix-vector product `y = A * x` via SIMD [`dot2`].
///
/// `a` has shape `m x k` (row-major), `x` has length `k`, `out` has length `m`.
pub fn gemv_dot2(a: &[f64], m: usize, k: usize, x: &[f64], out: &mut [f64]) {
    assert_eq!(a.len(), m * k, "gemv_dot2: a.len() != m * k");
    assert_eq!(x.len(), k, "gemv_dot2: x.len() != k");
    assert_eq!(out.len(), m, "gemv_dot2: out.len() != m");
    for i in 0..m {
        out[i] = dot2(&a[i * k..(i + 1) * k], x);
    }
}

/// Compensated row-major dense matrix-matrix product `C = A * B` via SIMD [`dot2`].
///
/// Transposes `B` once into a contiguous `n x k` buffer so every inner product
/// is a unit-stride SIMD [`dot2`] over contiguous slices.
pub fn gemm_dot2(a: &[f64], b: &[f64], m: usize, k: usize, n: usize, out: &mut [f64]) {
    assert_eq!(a.len(), m * k, "gemm_dot2: a.len() != m * k");
    assert_eq!(b.len(), k * n, "gemm_dot2: b.len() != k * n");
    assert_eq!(out.len(), m * n, "gemm_dot2: out.len() != m * n");

    // Transpose B into row-major n x k for contiguous SIMD dot2.
    let mut bt = vec![0.0_f64; n * k];
    for t in 0..k {
        let brow = &b[t * n..(t + 1) * n];
        for j in 0..n {
            bt[j * k + t] = brow[j];
        }
    }

    #[cfg(feature = "par")]
    {
        use rayon::prelude::*;
        if m * n * k >= 65_536 {
            out.par_chunks_mut(n).enumerate().for_each(|(i, crow)| {
                let arow = &a[i * k..(i + 1) * k];
                for j in 0..n {
                    crow[j] = dot2(arow, &bt[j * k..(j + 1) * k]);
                }
            });
            return;
        }
    }

    for i in 0..m {
        let arow = &a[i * k..(i + 1) * k];
        let crow = &mut out[i * n..(i + 1) * n];
        for j in 0..n {
            crow[j] = dot2(arow, &bt[j * k..(j + 1) * k]);
        }
    }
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
            out_r[row * rhs_cols + col] = s + c;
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

    // Round-to-odd exact FMA must match Dekker exact residual (and hardware FMA under std).
    let fma_sw = exact_fma_ro(a, a, -p_d);
    if fma_sw.to_bits() != e_d.to_bits() {
        return false;
    }
    #[cfg(feature = "std")]
    {
        let fma_hw = a.mul_add(a, -p_d);
        if fma_hw.to_bits() != fma_sw.to_bits() {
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

    #[test]
    fn fp_contraction_guard_passes() {
        assert!(verify_no_fp_contraction());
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
}
