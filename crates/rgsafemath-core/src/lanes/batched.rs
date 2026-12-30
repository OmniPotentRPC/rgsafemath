// MIT License
// Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>

//! Batched 4-lane and 8-lane AoSoA compensated reductions and blocked multi-RHS
//! compensated triangular solves (`trsm_dot2`).
//!
//! All kernels execute through [`dispatch4`] and [`dispatch`] over [`Four`] and
//! [`Eight`], performing the exact same IEEE-754 operations in every lane so
//! results are bitwise identical across AVX-512F, AVX2+FMA, AArch64 NEON, and
//! portable scalar builds, including `--no-default-features` (`no_std` + `alloc`).

use alloc::vec;
use alloc::vec::Vec;
use core::fmt;

use crate::eft::{add_scaled_sum2, add_scaled_sum2_4, finish_sum, running_nan};
use crate::wide_sum::exact_sum_of;

use super::packed::{Eight, Four, Job, Job4, dispatch, dispatch4};
use super::sum::{Acc, left_out};
use super::{Lanes, two_sum};

// ============================================================================
// Nonnegative scalar-slice compensated sum (<= 2u error, canonical 8-lane SIMD)
// ============================================================================

#[derive(Clone, Copy)]
struct SumNonneg<'a>(&'a [f64]);

impl Job for SumNonneg<'_> {
    type Out = Acc<f64, false>;

    #[inline(always)]
    fn run<E: Eight>(self) -> Self::Out {
        let (blocks, _) = self.0.as_chunks::<8>();
        let tail = left_out(self.0);
        let mut even = Acc::<E, false>::new(E::load(&blocks[0]));
        let mut odd = Acc::<E, false>::new(match (blocks.get(1), tail) {
            (Some(block), _) => E::load(block),
            (None, Some((last, k))) => E::load(last).and(E::last(k)),
            (None, None) => return even.fold8(),
        });
        if blocks.len() > 1 {
            let (pairs, single) = blocks[2..].as_chunks::<2>();
            for [a, b] in pairs {
                even = even.add_upward(E::load(a));
                odd = odd.add_upward(E::load(b));
            }
            if let [a] = single {
                even = even.add_upward(E::load(a));
            }
            if let Some((last, k)) = tail {
                let last = E::load(last).and(E::last(k));
                if single.is_empty() {
                    even = even.add_upward(last);
                } else {
                    odd = odd.add_upward(last);
                }
            }
        }
        even.merge(odd).fold8()
    }
}

/// Fast compensated sum of a slice of nonnegative numbers (`values[i] >= 0`).
///
/// Uses Dekker's upward compensation (`3` additions per term instead of `6` in
/// Knuth's [`two_sum`]), guaranteeing relative error at most `2 u` across arbitrary
/// nonnegative magnitude spreads, with canonical 8-lane SIMD reduction (identical
/// IEEE-754 bits on every CPU) and exact fallback on non-finite results.
#[inline]
pub fn sum_nonneg(values: &[f64]) -> f64 {
    if values.len() >= 8 {
        let (s, c) = dispatch(SumNonneg(values)).parts();
        return finish_sum(s, c, values);
    }
    let Some((&first, rest)) = values.split_first() else {
        return 0.0;
    };
    let mut acc = Acc::<f64, false>::new(first);
    for &x in rest {
        acc = acc.add_upward(x);
    }
    let (s, c) = acc.parts();
    finish_sum(s, c, values)
}

// ============================================================================
// Cold exact fallbacks for non-finite lanes
// ============================================================================

#[cold]
#[inline(never)]
fn finish_exact_iter(terms: impl Iterator<Item = f64> + Clone) -> f64 {
    let exact = exact_sum_of(terms.clone().map(|x| [x, 1.0, 1.0]));
    if exact.is_nan() {
        running_nan(terms)
    } else {
        exact
    }
}

#[cold]
#[inline(never)]
fn finish_exact_prod_iter(terms: impl Iterator<Item = (f64, f64)> + Clone) -> f64 {
    let exact = exact_sum_of(terms.clone().map(|(a, b)| [a, b, 1.0]));
    if exact.is_nan() {
        running_nan(terms.map(|(a, b)| a * b))
    } else {
        exact
    }
}

#[cold]
#[inline(never)]
fn finish_exact_init_prod_iter(init: f64, terms: impl Iterator<Item = (f64, f64)> + Clone) -> f64 {
    let first = core::iter::once([init, 1.0, 1.0]);
    let exact = exact_sum_of(first.chain(terms.clone().map(|(a, b)| [a, b, 1.0])));
    if exact.is_nan() {
        running_nan(core::iter::once(init).chain(terms.map(|(a, b)| a * b)))
    } else {
        exact
    }
}

#[cold]
#[inline(never)]
fn settle_sum_batched<const W: usize>(out: &mut [f64; W], values: &[[f64; W]]) {
    for lane in 0..W {
        if !out[lane].is_finite() {
            out[lane] = finish_exact_iter(values.iter().map(|v| v[lane]));
        }
    }
}

#[cold]
#[inline(never)]
fn settle_dot_batched<const W: usize>(out: &mut [f64; W], x: &[[f64; W]], y: &[[f64; W]]) {
    for lane in 0..W {
        if !out[lane].is_finite() {
            out[lane] =
                finish_exact_prod_iter(x.iter().zip(y.iter()).map(|(a, b)| (a[lane], b[lane])));
        }
    }
}

#[cold]
#[inline(never)]
fn settle_dot_scalar_batched<const W: usize>(out: &mut [f64; W], x: &[f64], y: &[[f64; W]]) {
    for lane in 0..W {
        if !out[lane].is_finite() {
            out[lane] = finish_exact_prod_iter(x.iter().zip(y.iter()).map(|(&a, b)| (a, b[lane])));
        }
    }
}

// ============================================================================
// 4-lane and 8-lane AoSoA batched compensated sums and dot products
// ============================================================================

#[derive(Clone, Copy)]
struct SumBatched4<'a, const NONNEG: bool>(&'a [[f64; 4]]);

impl<const NONNEG: bool> Job4 for SumBatched4<'_, NONNEG> {
    type Out = [f64; 4];

    #[inline(always)]
    fn run<F: Four>(self) -> Self::Out {
        let values = self.0;
        if values.is_empty() {
            return [0.0; 4];
        }
        let mut even = Acc::<F, false>::new(F::load(&values[0]));
        if values.len() == 1 {
            let mut out = even.value().array();
            if !out.iter().all(|v| v.is_finite()) {
                settle_sum_batched(&mut out, values);
            }
            return out;
        }
        let mut odd = Acc::<F, false>::new(F::load(&values[1]));
        let (pairs, single) = values[2..].as_chunks::<2>();
        for [a, b] in pairs {
            if NONNEG {
                even = even.add_upward(F::load(a));
                odd = odd.add_upward(F::load(b));
            } else {
                even = even.add(F::load(a));
                odd = odd.add(F::load(b));
            }
        }
        if let [a] = single {
            even = if NONNEG {
                even.add_upward(F::load(a))
            } else {
                even.add(F::load(a))
            };
        }
        let mut out = even.merge(odd).value().array();
        if !out.iter().all(|v| v.is_finite()) {
            settle_sum_batched(&mut out, values);
        }
        out
    }
}

#[derive(Clone, Copy)]
struct SumBatched8<'a, const NONNEG: bool>(&'a [[f64; 8]]);

impl<const NONNEG: bool> Job for SumBatched8<'_, NONNEG> {
    type Out = [f64; 8];

    #[inline(always)]
    fn run<E: Eight>(self) -> Self::Out {
        let values = self.0;
        if values.is_empty() {
            return [0.0; 8];
        }
        let mut even = Acc::<E, false>::new(E::load(&values[0]));
        if values.len() == 1 {
            let mut out = even.value().array();
            if !out.iter().all(|v| v.is_finite()) {
                settle_sum_batched(&mut out, values);
            }
            return out;
        }
        let mut odd = Acc::<E, false>::new(E::load(&values[1]));
        let (pairs, single) = values[2..].as_chunks::<2>();
        for [a, b] in pairs {
            if NONNEG {
                even = even.add_upward(E::load(a));
                odd = odd.add_upward(E::load(b));
            } else {
                even = even.add(E::load(a));
                odd = odd.add(E::load(b));
            }
        }
        if let [a] = single {
            even = if NONNEG {
                even.add_upward(E::load(a))
            } else {
                even.add(E::load(a))
            };
        }
        let mut out = even.merge(odd).value().array();
        if !out.iter().all(|v| v.is_finite()) {
            settle_sum_batched(&mut out, values);
        }
        out
    }
}

/// 4-lane AoSoA batched compensated sum (`out[l] = sum_i values[i][l]`).
#[inline]
pub fn sum2_batched_4(values: &[[f64; 4]]) -> [f64; 4] {
    dispatch4(SumBatched4::<false>(values))
}

/// 8-lane AoSoA batched compensated sum (`out[l] = sum_i values[i][l]`).
#[inline]
pub fn sum2_batched_8(values: &[[f64; 8]]) -> [f64; 8] {
    dispatch(SumBatched8::<false>(values))
}

/// 4-lane AoSoA batched upward-compensated sum for nonnegative inputs (`values[i][l] >= 0`).
#[inline]
pub fn sum_nonneg_batched_4(values: &[[f64; 4]]) -> [f64; 4] {
    dispatch4(SumBatched4::<true>(values))
}

/// 8-lane AoSoA batched upward-compensated sum for nonnegative inputs (`values[i][l] >= 0`).
#[inline]
pub fn sum_nonneg_batched_8(values: &[[f64; 8]]) -> [f64; 8] {
    dispatch(SumBatched8::<true>(values))
}

#[derive(Clone, Copy)]
struct DotBatched4<'a, const NONNEG: bool>(&'a [[f64; 4]], &'a [[f64; 4]]);

impl<const NONNEG: bool> Job4 for DotBatched4<'_, NONNEG> {
    type Out = [f64; 4];

    #[inline(always)]
    fn run<F: Four>(self) -> Self::Out {
        let Self(x, y) = self;
        if x.is_empty() {
            return [0.0; 4];
        }
        let mut even = Acc::<F, false>::product(F::load(&x[0]), F::load(&y[0]));
        if x.len() == 1 {
            let mut out = even.value().array();
            if !out.iter().all(|v| v.is_finite()) {
                settle_dot_batched(&mut out, x, y);
            }
            return out;
        }
        let mut odd = Acc::<F, false>::product(F::load(&x[1]), F::load(&y[1]));
        let (xp, xs) = x[2..].as_chunks::<2>();
        let (yp, ys) = y[2..].as_chunks::<2>();
        for ([xa, xb], [ya, yb]) in xp.iter().zip(yp) {
            if NONNEG {
                even = even.add_product_upward(F::load(xa), F::load(ya));
                odd = odd.add_product_upward(F::load(xb), F::load(yb));
            } else {
                even = even.add_product(F::load(xa), F::load(ya));
                odd = odd.add_product(F::load(xb), F::load(yb));
            }
        }
        if let ([xa], [ya]) = (xs, ys) {
            even = if NONNEG {
                even.add_product_upward(F::load(xa), F::load(ya))
            } else {
                even.add_product(F::load(xa), F::load(ya))
            };
        }
        let mut out = even.merge(odd).value().array();
        if !out.iter().all(|v| v.is_finite()) {
            settle_dot_batched(&mut out, x, y);
        }
        out
    }
}

#[derive(Clone, Copy)]
struct DotBatched8<'a, const NONNEG: bool>(&'a [[f64; 8]], &'a [[f64; 8]]);

impl<const NONNEG: bool> Job for DotBatched8<'_, NONNEG> {
    type Out = [f64; 8];

    #[inline(always)]
    fn run<E: Eight>(self) -> Self::Out {
        let Self(x, y) = self;
        if x.is_empty() {
            return [0.0; 8];
        }
        let mut even = Acc::<E, false>::product(E::load(&x[0]), E::load(&y[0]));
        if x.len() == 1 {
            let mut out = even.value().array();
            if !out.iter().all(|v| v.is_finite()) {
                settle_dot_batched(&mut out, x, y);
            }
            return out;
        }
        let mut odd = Acc::<E, false>::product(E::load(&x[1]), E::load(&y[1]));
        let (xp, xs) = x[2..].as_chunks::<2>();
        let (yp, ys) = y[2..].as_chunks::<2>();
        for ([xa, xb], [ya, yb]) in xp.iter().zip(yp) {
            if NONNEG {
                even = even.add_product_upward(E::load(xa), E::load(ya));
                odd = odd.add_product_upward(E::load(xb), E::load(yb));
            } else {
                even = even.add_product(E::load(xa), E::load(ya));
                odd = odd.add_product(E::load(xb), E::load(yb));
            }
        }
        if let ([xa], [ya]) = (xs, ys) {
            even = if NONNEG {
                even.add_product_upward(E::load(xa), E::load(ya))
            } else {
                even.add_product(E::load(xa), E::load(ya))
            };
        }
        let mut out = even.merge(odd).value().array();
        if !out.iter().all(|v| v.is_finite()) {
            settle_dot_batched(&mut out, x, y);
        }
        out
    }
}

/// 4-lane AoSoA batched compensated dot product (`out[l] = sum_i x[i][l] * y[i][l]`).
#[inline]
pub fn dot2_batched_4(x: &[[f64; 4]], y: &[[f64; 4]]) -> [f64; 4] {
    assert_eq!(x.len(), y.len(), "dot2_batched_4: length mismatch");
    dispatch4(DotBatched4::<false>(x, y))
}

/// 8-lane AoSoA batched compensated dot product (`out[l] = sum_i x[i][l] * y[i][l]`).
#[inline]
pub fn dot2_batched_8(x: &[[f64; 8]], y: &[[f64; 8]]) -> [f64; 8] {
    assert_eq!(x.len(), y.len(), "dot2_batched_8: length mismatch");
    dispatch(DotBatched8::<false>(x, y))
}

/// 4-lane AoSoA batched upward-compensated dot product for nonnegative products.
#[inline]
pub fn dot_nonneg_batched_4(x: &[[f64; 4]], y: &[[f64; 4]]) -> [f64; 4] {
    assert_eq!(x.len(), y.len(), "dot_nonneg_batched_4: length mismatch");
    dispatch4(DotBatched4::<true>(x, y))
}

/// 8-lane AoSoA batched upward-compensated dot product for nonnegative products.
#[inline]
pub fn dot_nonneg_batched_8(x: &[[f64; 8]], y: &[[f64; 8]]) -> [f64; 8] {
    assert_eq!(x.len(), y.len(), "dot_nonneg_batched_8: length mismatch");
    dispatch(DotBatched8::<true>(x, y))
}

#[derive(Clone, Copy)]
struct DotScalarBatched4<'a>(&'a [f64], &'a [[f64; 4]]);

impl Job4 for DotScalarBatched4<'_> {
    type Out = [f64; 4];

    #[inline(always)]
    fn run<F: Four>(self) -> Self::Out {
        let Self(x, y) = self;
        if x.is_empty() {
            return [0.0; 4];
        }
        let mut even = Acc::<F, false>::product(F::splat(x[0]), F::load(&y[0]));
        if x.len() == 1 {
            let mut out = even.value().array();
            if !out.iter().all(|v| v.is_finite()) {
                settle_dot_scalar_batched(&mut out, x, y);
            }
            return out;
        }
        let mut odd = Acc::<F, false>::product(F::splat(x[1]), F::load(&y[1]));
        let (xp, xs) = x[2..].as_chunks::<2>();
        let (yp, ys) = y[2..].as_chunks::<2>();
        for (&[xa, xb], [ya, yb]) in xp.iter().zip(yp) {
            even = even.add_product(F::splat(xa), F::load(ya));
            odd = odd.add_product(F::splat(xb), F::load(yb));
        }
        if let (&[xa], [ya]) = (xs, ys) {
            even = even.add_product(F::splat(xa), F::load(ya));
        }
        let mut out = even.merge(odd).value().array();
        if !out.iter().all(|v| v.is_finite()) {
            settle_dot_scalar_batched(&mut out, x, y);
        }
        out
    }
}

#[derive(Clone, Copy)]
struct DotScalarBatched8<'a>(&'a [f64], &'a [[f64; 8]]);

impl Job for DotScalarBatched8<'_> {
    type Out = [f64; 8];

    #[inline(always)]
    fn run<E: Eight>(self) -> Self::Out {
        let Self(x, y) = self;
        if x.is_empty() {
            return [0.0; 8];
        }
        let mut even = Acc::<E, false>::product(E::splat(x[0]), E::load(&y[0]));
        if x.len() == 1 {
            let mut out = even.value().array();
            if !out.iter().all(|v| v.is_finite()) {
                settle_dot_scalar_batched(&mut out, x, y);
            }
            return out;
        }
        let mut odd = Acc::<E, false>::product(E::splat(x[1]), E::load(&y[1]));
        let (xp, xs) = x[2..].as_chunks::<2>();
        let (yp, ys) = y[2..].as_chunks::<2>();
        for (&[xa, xb], [ya, yb]) in xp.iter().zip(yp) {
            even = even.add_product(E::splat(xa), E::load(ya));
            odd = odd.add_product(E::splat(xb), E::load(yb));
        }
        if let (&[xa], [ya]) = (xs, ys) {
            even = even.add_product(E::splat(xa), E::load(ya));
        }
        let mut out = even.merge(odd).value().array();
        if !out.iter().all(|v| v.is_finite()) {
            settle_dot_scalar_batched(&mut out, x, y);
        }
        out
    }
}

/// 4-lane compensated dot product with a shared scalar vector `x` (`out[l] = sum_i x[i] * y[i][l]`).
#[inline]
pub fn dot2_scalar_batched_4(x: &[f64], y: &[[f64; 4]]) -> [f64; 4] {
    assert_eq!(x.len(), y.len(), "dot2_scalar_batched_4: length mismatch");
    dispatch4(DotScalarBatched4(x, y))
}

/// 8-lane compensated dot product with a shared scalar vector `x` (`out[l] = sum_i x[i] * y[i][l]`).
#[inline]
pub fn dot2_scalar_batched_8(x: &[f64], y: &[[f64; 8]]) -> [f64; 8] {
    assert_eq!(x.len(), y.len(), "dot2_scalar_batched_8: length mismatch");
    dispatch(DotScalarBatched8(x, y))
}

// ============================================================================
// 4-lane and 8-lane AoSoA batched compensated slice-add and AXPY
// ============================================================================

#[inline(always)]
fn step_add_sum2<L: Lanes>(s: L, c: L, a: L) -> (L, L) {
    let (t, e) = two_sum(s, a);
    (t, c + e)
}

#[inline(always)]
fn step_axpy_sum2<L: Lanes>(s: L, c: L, a: L, scale: L) -> (L, L) {
    let (h, r) = a.two_prod(scale);
    let (t, q) = two_sum(s, h);
    (t, c + (q + r))
}

#[inline(always)]
fn step_axpy_nonneg<L: Lanes>(s: L, c: L, a: L, scale: L) -> (L, L) {
    let acc = Acc::<L, false>::from_raw(s, c).add_product_upward(a, scale);
    acc.raw_parts()
}

struct AddSum2Batched4<'a>(&'a mut [[f64; 4]], &'a mut [[f64; 4]], &'a [[f64; 4]]);

impl Job4 for AddSum2Batched4<'_> {
    type Out = ();

    #[inline(always)]
    fn run<F: Four>(self) {
        let Self(s, c, a) = self;
        for ((si, ci), ai) in s.iter_mut().zip(c.iter_mut()).zip(a.iter()) {
            let (t, cn) = step_add_sum2(F::load(si), F::load(ci), F::load(ai));
            t.store(si);
            cn.store(ci);
        }
    }
}

struct AddSum2Batched8<'a>(&'a mut [[f64; 8]], &'a mut [[f64; 8]], &'a [[f64; 8]]);

impl Job for AddSum2Batched8<'_> {
    type Out = ();

    #[inline(always)]
    fn run<E: Eight>(self) {
        let Self(s, c, a) = self;
        for ((si, ci), ai) in s.iter_mut().zip(c.iter_mut()).zip(a.iter()) {
            let (t, cn) = step_add_sum2(E::load(si), E::load(ci), E::load(ai));
            t.store(si);
            cn.store(ci);
        }
    }
}

struct AxpyBatched4<'a, const NONNEG: bool>(
    &'a mut [[f64; 4]],
    &'a mut [[f64; 4]],
    &'a [[f64; 4]],
    [f64; 4],
);

impl<const NONNEG: bool> Job4 for AxpyBatched4<'_, NONNEG> {
    type Out = ();

    #[inline(always)]
    fn run<F: Four>(self) {
        let Self(s, c, a, scale) = self;
        let xv = F::load(&scale);
        for ((si, ci), ai) in s.iter_mut().zip(c.iter_mut()).zip(a.iter()) {
            let (t, cn) = if NONNEG {
                step_axpy_nonneg(F::load(si), F::load(ci), F::load(ai), xv)
            } else {
                step_axpy_sum2(F::load(si), F::load(ci), F::load(ai), xv)
            };
            t.store(si);
            cn.store(ci);
        }
    }
}

struct AxpyBatched8<'a, const NONNEG: bool>(
    &'a mut [[f64; 8]],
    &'a mut [[f64; 8]],
    &'a [[f64; 8]],
    [f64; 8],
);

impl<const NONNEG: bool> Job for AxpyBatched8<'_, NONNEG> {
    type Out = ();

    #[inline(always)]
    fn run<E: Eight>(self) {
        let Self(s, c, a, scale) = self;
        let xv = E::load(&scale);
        for ((si, ci), ai) in s.iter_mut().zip(c.iter_mut()).zip(a.iter()) {
            let (t, cn) = if NONNEG {
                step_axpy_nonneg(E::load(si), E::load(ci), E::load(ai), xv)
            } else {
                step_axpy_sum2(E::load(si), E::load(ci), E::load(ai), xv)
            };
            t.store(si);
            cn.store(ci);
        }
    }
}

/// 4-lane AoSoA compensated slice addition `(s[i], c[i]) += a[i]`.
#[inline]
pub fn add_sum2_batched_4(s: &mut [[f64; 4]], c: &mut [[f64; 4]], a: &[[f64; 4]]) {
    assert_eq!(s.len(), c.len(), "add_sum2_batched_4: s.len() != c.len()");
    assert_eq!(s.len(), a.len(), "add_sum2_batched_4: s.len() != a.len()");
    dispatch4(AddSum2Batched4(s, c, a));
}

/// 8-lane AoSoA compensated slice addition `(s[i], c[i]) += a[i]`.
#[inline]
pub fn add_sum2_batched_8(s: &mut [[f64; 8]], c: &mut [[f64; 8]], a: &[[f64; 8]]) {
    assert_eq!(s.len(), c.len(), "add_sum2_batched_8: s.len() != c.len()");
    assert_eq!(s.len(), a.len(), "add_sum2_batched_8: s.len() != a.len()");
    dispatch(AddSum2Batched8(s, c, a));
}

/// 4-lane AoSoA compensated AXPY `(s[i], c[i]) += a[i] * scale`.
#[inline]
pub fn axpy_sum2_batched_4(
    s: &mut [[f64; 4]],
    c: &mut [[f64; 4]],
    a: &[[f64; 4]],
    scale: [f64; 4],
) {
    assert_eq!(s.len(), c.len(), "axpy_sum2_batched_4: s.len() != c.len()");
    assert_eq!(s.len(), a.len(), "axpy_sum2_batched_4: s.len() != a.len()");
    dispatch4(AxpyBatched4::<false>(s, c, a, scale));
}

/// 8-lane AoSoA compensated AXPY `(s[i], c[i]) += a[i] * scale`.
#[inline]
pub fn axpy_sum2_batched_8(
    s: &mut [[f64; 8]],
    c: &mut [[f64; 8]],
    a: &[[f64; 8]],
    scale: [f64; 8],
) {
    assert_eq!(s.len(), c.len(), "axpy_sum2_batched_8: s.len() != c.len()");
    assert_eq!(s.len(), a.len(), "axpy_sum2_batched_8: s.len() != a.len()");
    dispatch(AxpyBatched8::<false>(s, c, a, scale));
}

/// 4-lane AoSoA upward-compensated AXPY `(s[i], c[i]) += a[i] * scale` for nonnegative terms.
#[inline]
pub fn axpy_nonneg_batched_4(
    s: &mut [[f64; 4]],
    c: &mut [[f64; 4]],
    a: &[[f64; 4]],
    scale: [f64; 4],
) {
    assert_eq!(
        s.len(),
        c.len(),
        "axpy_nonneg_batched_4: s.len() != c.len()"
    );
    assert_eq!(
        s.len(),
        a.len(),
        "axpy_nonneg_batched_4: s.len() != a.len()"
    );
    dispatch4(AxpyBatched4::<true>(s, c, a, scale));
}

/// 8-lane AoSoA upward-compensated AXPY `(s[i], c[i]) += a[i] * scale` for nonnegative terms.
#[inline]
pub fn axpy_nonneg_batched_8(
    s: &mut [[f64; 8]],
    c: &mut [[f64; 8]],
    a: &[[f64; 8]],
    scale: [f64; 8],
) {
    assert_eq!(
        s.len(),
        c.len(),
        "axpy_nonneg_batched_8: s.len() != c.len()"
    );
    assert_eq!(
        s.len(),
        a.len(),
        "axpy_nonneg_batched_8: s.len() != a.len()"
    );
    dispatch(AxpyBatched8::<true>(s, c, a, scale));
}

// ============================================================================
// 4-lane and 8-lane AoSoA batched row sums and column sums (column-major)
// ============================================================================

#[cold]
#[inline(never)]
fn settle_row_sums_batched<const W: usize>(
    out: &mut [[f64; W]],
    a_cm: &[[f64; W]],
    i0: usize,
    lda: usize,
    n_cols: usize,
) {
    for (idx, dst) in out.iter_mut().enumerate() {
        let row = i0 + idx;
        for (lane, value) in dst.iter_mut().enumerate() {
            if !value.is_finite() {
                *value = finish_exact_iter((0..n_cols).map(|j| a_cm[j * lda + row][lane]));
            }
        }
    }
}

struct RowSumsBatched4<'a> {
    a_cm: &'a [[f64; 4]],
    m: usize,
    lda: usize,
    n_cols: usize,
    out: &'a mut [[f64; 4]],
}

impl Job4 for RowSumsBatched4<'_> {
    type Out = ();

    #[inline(always)]
    fn run<F: Four>(self) {
        const MB: usize = 256;
        let mut s_buf = [[0.0_f64; 4]; MB];
        let mut c_buf = [[0.0_f64; 4]; MB];
        let mut i0 = 0usize;
        while i0 < self.m {
            let len = (self.m - i0).min(MB);
            let s = &mut s_buf[..len];
            let c = &mut c_buf[..len];
            s.copy_from_slice(&self.a_cm[i0..i0 + len]);
            c.fill([0.0; 4]);
            for j in 1..self.n_cols {
                let col = &self.a_cm[j * self.lda + i0..j * self.lda + i0 + len];
                for idx in 0..len {
                    let (t, cn) =
                        step_add_sum2(F::load(&s[idx]), F::load(&c[idx]), F::load(&col[idx]));
                    t.store(&mut s[idx]);
                    cn.store(&mut c[idx]);
                }
            }
            let dst = &mut self.out[i0..i0 + len];
            let mut finite = true;
            for idx in 0..len {
                let v = (F::load(&s[idx]) + F::load(&c[idx])).array();
                dst[idx] = v;
                for &x in &v {
                    finite &= x.is_finite();
                }
            }
            if !finite {
                settle_row_sums_batched(dst, self.a_cm, i0, self.lda, self.n_cols);
            }
            i0 += len;
        }
    }
}

struct RowSumsBatched8<'a> {
    a_cm: &'a [[f64; 8]],
    m: usize,
    lda: usize,
    n_cols: usize,
    out: &'a mut [[f64; 8]],
}

impl Job for RowSumsBatched8<'_> {
    type Out = ();

    #[inline(always)]
    fn run<E: Eight>(self) {
        const MB: usize = 256;
        let mut s_buf = [[0.0_f64; 8]; MB];
        let mut c_buf = [[0.0_f64; 8]; MB];
        let mut i0 = 0usize;
        while i0 < self.m {
            let len = (self.m - i0).min(MB);
            let s = &mut s_buf[..len];
            let c = &mut c_buf[..len];
            s.copy_from_slice(&self.a_cm[i0..i0 + len]);
            c.fill([0.0; 8]);
            for j in 1..self.n_cols {
                let col = &self.a_cm[j * self.lda + i0..j * self.lda + i0 + len];
                for idx in 0..len {
                    let (t, cn) =
                        step_add_sum2(E::load(&s[idx]), E::load(&c[idx]), E::load(&col[idx]));
                    t.store(&mut s[idx]);
                    cn.store(&mut c[idx]);
                }
            }
            let dst = &mut self.out[i0..i0 + len];
            let mut finite = true;
            for idx in 0..len {
                let v = (E::load(&s[idx]) + E::load(&c[idx])).array();
                dst[idx] = v;
                for &x in &v {
                    finite &= x.is_finite();
                }
            }
            if !finite {
                settle_row_sums_batched(dst, self.a_cm, i0, self.lda, self.n_cols);
            }
            i0 += len;
        }
    }
}

/// 4-lane AoSoA compensated row sums of a column-major `m x n_cols` matrix batch
/// (`out[i][l] = sum_{j=0..n_cols} a_cm[j * lda + i][l]`), zero heap allocation.
pub fn row_sums_batched_4_colmajor(
    a_cm: &[[f64; 4]],
    m: usize,
    lda: usize,
    n_cols: usize,
    out: &mut [[f64; 4]],
) {
    assert_eq!(out.len(), m, "row_sums_batched_4_colmajor: out.len() != m");
    if m == 0 {
        return;
    }
    if n_cols == 0 {
        out.fill([0.0; 4]);
        return;
    }
    assert!(lda >= m, "row_sums_batched_4_colmajor: lda < m");
    assert!(
        a_cm.len() >= (n_cols - 1) * lda + m,
        "row_sums_batched_4_colmajor: a_cm slice too short"
    );
    dispatch4(RowSumsBatched4 {
        a_cm,
        m,
        lda,
        n_cols,
        out,
    });
}

/// 8-lane AoSoA compensated row sums of a column-major `m x n_cols` matrix batch
/// (`out[i][l] = sum_{j=0..n_cols} a_cm[j * lda + i][l]`), zero heap allocation.
pub fn row_sums_batched_8_colmajor(
    a_cm: &[[f64; 8]],
    m: usize,
    lda: usize,
    n_cols: usize,
    out: &mut [[f64; 8]],
) {
    assert_eq!(out.len(), m, "row_sums_batched_8_colmajor: out.len() != m");
    if m == 0 {
        return;
    }
    if n_cols == 0 {
        out.fill([0.0; 8]);
        return;
    }
    assert!(lda >= m, "row_sums_batched_8_colmajor: lda < m");
    assert!(
        a_cm.len() >= (n_cols - 1) * lda + m,
        "row_sums_batched_8_colmajor: a_cm slice too short"
    );
    dispatch(RowSumsBatched8 {
        a_cm,
        m,
        lda,
        n_cols,
        out,
    });
}

struct ColSumsBatched4<'a, const NONNEG: bool> {
    a_cm: &'a [[f64; 4]],
    m: usize,
    lda: usize,
    out: &'a mut [[f64; 4]],
}

impl<const NONNEG: bool> Job4 for ColSumsBatched4<'_, NONNEG> {
    type Out = ();

    #[inline(always)]
    fn run<F: Four>(self) {
        for (j, dst) in self.out.iter_mut().enumerate() {
            let col = &self.a_cm[j * self.lda..j * self.lda + self.m];
            *dst = SumBatched4::<NONNEG>(col).run::<F>();
        }
    }
}

struct ColSumsBatched8<'a, const NONNEG: bool> {
    a_cm: &'a [[f64; 8]],
    m: usize,
    lda: usize,
    out: &'a mut [[f64; 8]],
}

impl<const NONNEG: bool> Job for ColSumsBatched8<'_, NONNEG> {
    type Out = ();

    #[inline(always)]
    fn run<E: Eight>(self) {
        for (j, dst) in self.out.iter_mut().enumerate() {
            let col = &self.a_cm[j * self.lda..j * self.lda + self.m];
            *dst = SumBatched8::<NONNEG>(col).run::<E>();
        }
    }
}

/// 4-lane AoSoA compensated column sums of a column-major `m x n_cols` matrix batch.
pub fn col_sums_batched_4_colmajor(
    a_cm: &[[f64; 4]],
    m: usize,
    lda: usize,
    n_cols: usize,
    out: &mut [[f64; 4]],
) {
    assert_eq!(
        out.len(),
        n_cols,
        "col_sums_batched_4_colmajor: out.len() != n_cols"
    );
    if n_cols == 0 {
        return;
    }
    if m == 0 {
        out.fill([0.0; 4]);
        return;
    }
    assert!(lda >= m, "col_sums_batched_4_colmajor: lda < m");
    assert!(
        a_cm.len() >= (n_cols - 1) * lda + m,
        "col_sums_batched_4_colmajor: a_cm slice too short"
    );
    dispatch4(ColSumsBatched4::<false> { a_cm, m, lda, out });
}

/// 8-lane AoSoA compensated column sums of a column-major `m x n_cols` matrix batch.
pub fn col_sums_batched_8_colmajor(
    a_cm: &[[f64; 8]],
    m: usize,
    lda: usize,
    n_cols: usize,
    out: &mut [[f64; 8]],
) {
    assert_eq!(
        out.len(),
        n_cols,
        "col_sums_batched_8_colmajor: out.len() != n_cols"
    );
    if n_cols == 0 {
        return;
    }
    if m == 0 {
        out.fill([0.0; 8]);
        return;
    }
    assert!(lda >= m, "col_sums_batched_8_colmajor: lda < m");
    assert!(
        a_cm.len() >= (n_cols - 1) * lda + m,
        "col_sums_batched_8_colmajor: a_cm slice too short"
    );
    dispatch(ColSumsBatched8::<false> { a_cm, m, lda, out });
}

/// 4-lane AoSoA upward-compensated column sums of a nonnegative column-major matrix batch.
pub fn col_sums_nonneg_batched_4_colmajor(
    a_cm: &[[f64; 4]],
    m: usize,
    lda: usize,
    n_cols: usize,
    out: &mut [[f64; 4]],
) {
    assert_eq!(
        out.len(),
        n_cols,
        "col_sums_nonneg_batched_4_colmajor: out.len() != n_cols"
    );
    if n_cols == 0 {
        return;
    }
    if m == 0 {
        out.fill([0.0; 4]);
        return;
    }
    assert!(lda >= m, "col_sums_nonneg_batched_4_colmajor: lda < m");
    assert!(
        a_cm.len() >= (n_cols - 1) * lda + m,
        "col_sums_nonneg_batched_4_colmajor: a_cm slice too short"
    );
    dispatch4(ColSumsBatched4::<true> { a_cm, m, lda, out });
}

/// 8-lane AoSoA upward-compensated column sums of a nonnegative column-major matrix batch.
pub fn col_sums_nonneg_batched_8_colmajor(
    a_cm: &[[f64; 8]],
    m: usize,
    lda: usize,
    n_cols: usize,
    out: &mut [[f64; 8]],
) {
    assert_eq!(
        out.len(),
        n_cols,
        "col_sums_nonneg_batched_8_colmajor: out.len() != n_cols"
    );
    if n_cols == 0 {
        return;
    }
    if m == 0 {
        out.fill([0.0; 8]);
        return;
    }
    assert!(lda >= m, "col_sums_nonneg_batched_8_colmajor: lda < m");
    assert!(
        a_cm.len() >= (n_cols - 1) * lda + m,
        "col_sums_nonneg_batched_8_colmajor: a_cm slice too short"
    );
    dispatch(ColSumsBatched8::<true> { a_cm, m, lda, out });
}

// ============================================================================
// Blocked multi-RHS compensated triangular solves (trsm_dot2)
// ============================================================================

/// Which triangle of `A` holds the active off-diagonal entries.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TriUpLo {
    /// Lower triangle (`i > j`).
    Lower,
    /// Upper triangle (`i < j`).
    Upper,
}

/// Whether the diagonal of the triangular matrix is implicitly all ones.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TriDiag {
    /// Diagonal read from `ext_diag` (when supplied) or from `A[i, i]`.
    NonUnit,
    /// Implicit unit diagonal (`1.0`); `A[i, i]` is not read.
    Unit,
}

/// Whether to solve `T X = B` or `T^T X = B`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TriTrans {
    /// Solve `T X = B`.
    NoTrans,
    /// Solve `T^T X = B`.
    Trans,
}

/// Sign convention for off-diagonal entries stored in `A`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TriSign {
    /// Standard triangular factor `T = D + O`: eliminates off-diagonals by subtracting
    /// `sum O[i, j] * X[j]` from `B[i]`.
    Standard,
    /// Subtraction-free GTH factor `T = D - O` with nonnegative magnitudes `O[i, j] = A[i, j] >= 0`:
    /// eliminates off-diagonals by *adding* `sum A[i, j] * X[j]` to `B[i]`, avoiding all
    /// subtractive cancellation when `B >= 0` and `D > 0`.
    SubtractionFree,
}

impl TriSign {
    #[inline(always)]
    const fn factor(self) -> f64 {
        match self {
            Self::Standard => -1.0,
            Self::SubtractionFree => 1.0,
        }
    }
}

/// Error returned by compensated triangular solves.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum TrsmError {
    /// Matrix, diagonal, or right-hand-side slice dimensions or strides are invalid.
    Shape(&'static str),
    /// Non-unit diagonal entry at `(row, lane)` is zero or not finite.
    SingularPivot {
        /// Zero-based row index of the singular pivot.
        row: usize,
        /// Batched lane index (`0` for scalar-matrix solves).
        lane: usize,
        /// Offending diagonal value.
        value: f64,
    },
}

impl fmt::Display for TrsmError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Self::Shape(msg) => write!(f, "trsm_dot2 shape error: {msg}"),
            Self::SingularPivot { row, lane, value } => {
                write!(
                    f,
                    "trsm_dot2 singular pivot at row {row}, lane {lane}: {value}"
                )
            }
        }
    }
}

impl core::error::Error for TrsmError {}

/// Reusable zero-allocation workspace for `trsm_dot2_*_with_work`.
///
/// One `TrsmWork` instance can be shared across scalar-matrix, 4-lane batched,
/// and 8-lane batched triangular solves of varying sizes.
#[derive(Clone, Debug, Default)]
pub struct TrsmWork {
    s: Vec<f64>,
    c: Vec<f64>,
}

impl TrsmWork {
    /// Creates an empty workspace.
    #[inline]
    pub const fn new() -> Self {
        Self {
            s: Vec::new(),
            c: Vec::new(),
        }
    }

    /// Creates a workspace pre-sized for `rows * width` compensated accumulators
    /// (`width = 4` for 4-RHS scalar or 4-lane batched, `width = 8` for 8-lane batched).
    #[inline]
    pub fn with_capacity(rows: usize, width: usize) -> Self {
        let cap = rows.saturating_mul(width);
        Self {
            s: Vec::with_capacity(cap),
            c: Vec::with_capacity(cap),
        }
    }

    /// Clears stored scratch entries while retaining allocated capacity.
    #[inline]
    pub fn clear(&mut self) {
        self.s.clear();
        self.c.clear();
    }

    #[inline]
    fn reserve_len(&mut self, len: usize) -> (&mut [f64], &mut [f64]) {
        if self.s.len() < len {
            self.s.resize(len, 0.0);
        }
        if self.c.len() < len {
            self.c.resize(len, 0.0);
        }
        (&mut self.s[..len], &mut self.c[..len])
    }
}

const TRSM_JB: usize = 64;
const TRSM_MB: usize = 256;
const TRSM_STACK_N: usize = 64;

fn validate_trsm_shapes<T>(
    a_cm: &[T],
    n: usize,
    lda: usize,
    ext_diag: Option<&[T]>,
    b_cm: &[T],
    nrhs: usize,
    ldb: usize,
) -> Result<(), TrsmError> {
    if n == 0 || nrhs == 0 {
        if let Some(d) = ext_diag
            && d.len() != n
        {
            return Err(TrsmError::Shape("ext_diag.len() != n"));
        }
        return Ok(());
    }
    if lda < n {
        return Err(TrsmError::Shape("lda < n"));
    }
    if ldb < n {
        return Err(TrsmError::Shape("ldb < n"));
    }
    let a_need = (n - 1)
        .checked_mul(lda)
        .and_then(|v| v.checked_add(n))
        .ok_or(TrsmError::Shape("a_cm index overflow"))?;
    if a_cm.len() < a_need {
        return Err(TrsmError::Shape("a_cm slice too short"));
    }
    let b_need = (nrhs - 1)
        .checked_mul(ldb)
        .and_then(|v| v.checked_add(n))
        .ok_or(TrsmError::Shape("b_cm index overflow"))?;
    if b_cm.len() < b_need {
        return Err(TrsmError::Shape("b_cm slice too short"));
    }
    if let Some(d) = ext_diag
        && d.len() != n
    {
        return Err(TrsmError::Shape("ext_diag.len() != n"));
    }
    Ok(())
}

#[inline(always)]
fn check_pivot_scalar(row: usize, value: f64) -> Result<f64, TrsmError> {
    if value == 0.0 || !value.is_finite() {
        return Err(TrsmError::SingularPivot {
            row,
            lane: 0,
            value,
        });
    }
    Ok(value)
}

#[inline(always)]
fn check_pivot_batched<const W: usize>(
    row: usize,
    values: [f64; W],
) -> Result<[f64; W], TrsmError> {
    for (lane, &value) in values.iter().enumerate() {
        if value == 0.0 || !value.is_finite() {
            return Err(TrsmError::SingularPivot { row, lane, value });
        }
    }
    Ok(values)
}

#[inline(always)]
fn pivot_scalar(
    a_cm: &[f64],
    lda: usize,
    ext_diag: Option<&[f64]>,
    diag: TriDiag,
    j: usize,
) -> Result<f64, TrsmError> {
    match diag {
        TriDiag::Unit => Ok(1.0),
        TriDiag::NonUnit => {
            let v = match ext_diag {
                Some(d) => d[j],
                None => a_cm[j * lda + j],
            };
            check_pivot_scalar(j, v)
        }
    }
}

#[inline(always)]
fn pivot_batched<const W: usize>(
    a_cm: &[[f64; W]],
    lda: usize,
    ext_diag: Option<&[[f64; W]]>,
    diag: TriDiag,
    j: usize,
) -> Result<[f64; W], TrsmError> {
    match diag {
        TriDiag::Unit => Ok([1.0; W]),
        TriDiag::NonUnit => {
            let v = match ext_diag {
                Some(d) => d[j],
                None => a_cm[j * lda + j],
            };
            check_pivot_batched(j, v)
        }
    }
}

#[inline(always)]
fn dot_acc_single<E: Eight>(col: &[f64], x: &[f64]) -> Acc<f64, false> {
    if col.len() < 8 {
        let mut sum = Acc::<f64, false>::new(0.0);
        for (&a, &xv) in col.iter().zip(x.iter()) {
            sum = sum.add_product(a, xv);
        }
        return sum;
    }
    let ((cs, _), (xs, _)) = (col.as_chunks::<8>(), x.as_chunks::<8>());
    let ((cp, cl), (xp, xl)) = (cs.as_chunks::<2>(), xs.as_chunks::<2>());
    let mut even = Acc::<E, false>::new(E::splat(0.0));
    let mut odd = even;
    for ([ca, cb], [xa, xb]) in cp.iter().zip(xp) {
        even = even.add_product(E::load(ca), E::load(xa));
        odd = odd.add_product(E::load(cb), E::load(xb));
    }
    if let ([ca], [xa]) = (cl, xl) {
        even = even.add_product(E::load(ca), E::load(xa));
    }
    if let (Some((ca, k)), Some((xa, _))) = (left_out(col), left_out(x)) {
        let mask = E::last(k);
        odd = odd.add_product(E::load(ca).and(mask), E::load(xa).and(mask));
    }
    even.merge(odd).fold8()
}

#[inline(always)]
fn dot_acc_quad<E: Eight>(col: &[f64], x: [&[f64]; 4]) -> [Acc<f64, false>; 4] {
    if col.len() < 8 || E::REGISTERS < 24 {
        return [
            dot_acc_single::<E>(col, x[0]),
            dot_acc_single::<E>(col, x[1]),
            dot_acc_single::<E>(col, x[2]),
            dot_acc_single::<E>(col, x[3]),
        ];
    }
    let (cs, _) = col.as_chunks::<8>();
    let (cp, cl) = cs.as_chunks::<2>();
    let (x0s, _) = x[0].as_chunks::<8>();
    let (x1s, _) = x[1].as_chunks::<8>();
    let (x2s, _) = x[2].as_chunks::<8>();
    let (x3s, _) = x[3].as_chunks::<8>();
    let (x0p, x0l) = x0s.as_chunks::<2>();
    let (x1p, x1l) = x1s.as_chunks::<2>();
    let (x2p, x2l) = x2s.as_chunks::<2>();
    let (x3p, x3l) = x3s.as_chunks::<2>();

    let zero = Acc::<E, false>::new(E::splat(0.0));
    let mut even = [zero; 4];
    let mut odd = [zero; 4];
    for idx in 0..cp.len() {
        let ca = E::load(&cp[idx][0]);
        let cb = E::load(&cp[idx][1]);
        even[0] = even[0].add_product(ca, E::load(&x0p[idx][0]));
        odd[0] = odd[0].add_product(cb, E::load(&x0p[idx][1]));
        even[1] = even[1].add_product(ca, E::load(&x1p[idx][0]));
        odd[1] = odd[1].add_product(cb, E::load(&x1p[idx][1]));
        even[2] = even[2].add_product(ca, E::load(&x2p[idx][0]));
        odd[2] = odd[2].add_product(cb, E::load(&x2p[idx][1]));
        even[3] = even[3].add_product(ca, E::load(&x3p[idx][0]));
        odd[3] = odd[3].add_product(cb, E::load(&x3p[idx][1]));
    }
    if let [ca] = cl {
        let ca = E::load(ca);
        even[0] = even[0].add_product(ca, E::load(&x0l[0]));
        even[1] = even[1].add_product(ca, E::load(&x1l[0]));
        even[2] = even[2].add_product(ca, E::load(&x2l[0]));
        even[3] = even[3].add_product(ca, E::load(&x3l[0]));
    }
    if let Some((ca, k)) = left_out(col) {
        let mask = E::last(k);
        let cm = E::load(ca).and(mask);
        if let Some((x0, _)) = left_out(x[0]) {
            odd[0] = odd[0].add_product(cm, E::load(x0).and(mask));
        }
        if let Some((x1, _)) = left_out(x[1]) {
            odd[1] = odd[1].add_product(cm, E::load(x1).and(mask));
        }
        if let Some((x2, _)) = left_out(x[2]) {
            odd[2] = odd[2].add_product(cm, E::load(x2).and(mask));
        }
        if let Some((x3, _)) = left_out(x[3]) {
            odd[3] = odd[3].add_product(cm, E::load(x3).and(mask));
        }
    }
    [
        even[0].merge(odd[0]).fold8(),
        even[1].merge(odd[1]).fold8(),
        even[2].merge(odd[2]).fold8(),
        even[3].merge(odd[3]).fold8(),
    ]
}

#[inline(always)]
fn finalize_trans_scalar(
    bj: f64,
    dot_acc: Acc<f64, false>,
    sign_f: f64,
    col: &[f64],
    x_tail: &[f64],
    piv: f64,
    diag: TriDiag,
) -> f64 {
    let (ds, dc) = dot_acc.parts();
    let merged = Acc::<f64, false>::new(bj).merge(Acc::from_raw(sign_f * ds, sign_f * dc));
    let mut num = merged.value();
    if !num.is_finite() {
        num = finish_exact_init_prod_iter(
            bj,
            col.iter()
                .zip(x_tail.iter())
                .map(|(&a, &xv)| (sign_f * a, xv)),
        );
    }
    match diag {
        TriDiag::Unit => num,
        TriDiag::NonUnit => num / piv,
    }
}

struct TrsmScalarTrans<'a> {
    uplo: TriUpLo,
    diag: TriDiag,
    sign: TriSign,
    a_cm: &'a [f64],
    n: usize,
    lda: usize,
    ext_diag: Option<&'a [f64]>,
    b_cm: &'a mut [f64],
    nrhs: usize,
    ldb: usize,
}

impl Job for TrsmScalarTrans<'_> {
    type Out = Result<(), TrsmError>;

    #[inline(always)]
    fn run<E: Eight>(self) -> Self::Out {
        let sign_f = self.sign.factor();
        let mut r0 = 0usize;
        while r0 + 4 <= self.nrhs {
            let (b0, rest) = self.b_cm[r0 * self.ldb..].split_at_mut(self.ldb);
            let (b1, rest) = rest.split_at_mut(self.ldb);
            let (b2, rest) = rest.split_at_mut(self.ldb);
            let b3 = &mut rest[..self.n];
            let b0 = &mut b0[..self.n];
            let b1 = &mut b1[..self.n];
            let b2 = &mut b2[..self.n];

            match self.uplo {
                TriUpLo::Lower => {
                    for j in (0..self.n).rev() {
                        let piv = pivot_scalar(self.a_cm, self.lda, self.ext_diag, self.diag, j)?;
                        let col = &self.a_cm[j * self.lda + j + 1..j * self.lda + self.n];
                        let dots = dot_acc_quad::<E>(
                            col,
                            [&b0[j + 1..], &b1[j + 1..], &b2[j + 1..], &b3[j + 1..]],
                        );
                        b0[j] = finalize_trans_scalar(
                            b0[j],
                            dots[0],
                            sign_f,
                            col,
                            &b0[j + 1..],
                            piv,
                            self.diag,
                        );
                        b1[j] = finalize_trans_scalar(
                            b1[j],
                            dots[1],
                            sign_f,
                            col,
                            &b1[j + 1..],
                            piv,
                            self.diag,
                        );
                        b2[j] = finalize_trans_scalar(
                            b2[j],
                            dots[2],
                            sign_f,
                            col,
                            &b2[j + 1..],
                            piv,
                            self.diag,
                        );
                        b3[j] = finalize_trans_scalar(
                            b3[j],
                            dots[3],
                            sign_f,
                            col,
                            &b3[j + 1..],
                            piv,
                            self.diag,
                        );
                    }
                }
                TriUpLo::Upper => {
                    for j in 0..self.n {
                        let piv = pivot_scalar(self.a_cm, self.lda, self.ext_diag, self.diag, j)?;
                        let col = &self.a_cm[j * self.lda..j * self.lda + j];
                        let dots = dot_acc_quad::<E>(col, [&b0[..j], &b1[..j], &b2[..j], &b3[..j]]);
                        b0[j] = finalize_trans_scalar(
                            b0[j],
                            dots[0],
                            sign_f,
                            col,
                            &b0[..j],
                            piv,
                            self.diag,
                        );
                        b1[j] = finalize_trans_scalar(
                            b1[j],
                            dots[1],
                            sign_f,
                            col,
                            &b1[..j],
                            piv,
                            self.diag,
                        );
                        b2[j] = finalize_trans_scalar(
                            b2[j],
                            dots[2],
                            sign_f,
                            col,
                            &b2[..j],
                            piv,
                            self.diag,
                        );
                        b3[j] = finalize_trans_scalar(
                            b3[j],
                            dots[3],
                            sign_f,
                            col,
                            &b3[..j],
                            piv,
                            self.diag,
                        );
                    }
                }
            }
            r0 += 4;
        }
        while r0 < self.nrhs {
            let col_b = &mut self.b_cm[r0 * self.ldb..r0 * self.ldb + self.n];
            match self.uplo {
                TriUpLo::Lower => {
                    for j in (0..self.n).rev() {
                        let piv = pivot_scalar(self.a_cm, self.lda, self.ext_diag, self.diag, j)?;
                        let col = &self.a_cm[j * self.lda + j + 1..j * self.lda + self.n];
                        let dot = dot_acc_single::<E>(col, &col_b[j + 1..]);
                        col_b[j] = finalize_trans_scalar(
                            col_b[j],
                            dot,
                            sign_f,
                            col,
                            &col_b[j + 1..],
                            piv,
                            self.diag,
                        );
                    }
                }
                TriUpLo::Upper => {
                    for j in 0..self.n {
                        let piv = pivot_scalar(self.a_cm, self.lda, self.ext_diag, self.diag, j)?;
                        let col = &self.a_cm[j * self.lda..j * self.lda + j];
                        let dot = dot_acc_single::<E>(col, &col_b[..j]);
                        col_b[j] = finalize_trans_scalar(
                            col_b[j],
                            dot,
                            sign_f,
                            col,
                            &col_b[..j],
                            piv,
                            self.diag,
                        );
                    }
                }
            }
            r0 += 1;
        }
        Ok(())
    }
}

#[allow(clippy::too_many_arguments)]
#[cold]
#[inline(never)]
fn exact_notrans_scalar_row(
    uplo: TriUpLo,
    b_orig_j: f64,
    a_cm: &[f64],
    lda: usize,
    b_col: &[f64],
    j: usize,
    n: usize,
    sign_f: f64,
) -> f64 {
    match uplo {
        TriUpLo::Lower => finish_exact_init_prod_iter(
            b_orig_j,
            (0..j).map(|k| (a_cm[k * lda + j], sign_f * b_col[k])),
        ),
        TriUpLo::Upper => finish_exact_init_prod_iter(
            b_orig_j,
            (j + 1..n).map(|k| (a_cm[k * lda + j], sign_f * b_col[k])),
        ),
    }
}

#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn finalize_notrans_scalar(
    uplo: TriUpLo,
    diag: TriDiag,
    sign_f: f64,
    a_cm: &[f64],
    lda: usize,
    n: usize,
    b_col: &mut [f64],
    s_col: &[f64],
    c_col: &[f64],
    j: usize,
    piv: f64,
) -> f64 {
    let mut num = s_col[j] + c_col[j];
    if !num.is_finite() {
        num = exact_notrans_scalar_row(uplo, b_col[j], a_cm, lda, b_col, j, n, sign_f);
    }
    let xj = match diag {
        TriDiag::Unit => num,
        TriDiag::NonUnit => num / piv,
    };
    b_col[j] = xj;
    xj
}

#[allow(clippy::too_many_arguments)]
fn trsm_scalar_notrans_impl(
    uplo: TriUpLo,
    diag: TriDiag,
    sign: TriSign,
    a_cm: &[f64],
    n: usize,
    lda: usize,
    ext_diag: Option<&[f64]>,
    b_cm: &mut [f64],
    nrhs: usize,
    ldb: usize,
    s_buf: &mut [f64],
    c_buf: &mut [f64],
) -> Result<(), TrsmError> {
    let sign_f = sign.factor();
    let mut r0 = 0usize;
    while r0 + 4 <= nrhs {
        let (b0, rest) = b_cm[r0 * ldb..].split_at_mut(ldb);
        let (b1, rest) = rest.split_at_mut(ldb);
        let (b2, rest) = rest.split_at_mut(ldb);
        let b3 = &mut rest[..n];
        let b0 = &mut b0[..n];
        let b1 = &mut b1[..n];
        let b2 = &mut b2[..n];

        let (s0, srest) = s_buf.split_at_mut(n);
        let (s1, srest) = srest.split_at_mut(n);
        let (s2, srest) = srest.split_at_mut(n);
        let s3 = &mut srest[..n];
        let (c0, crest) = c_buf.split_at_mut(n);
        let (c1, crest) = crest.split_at_mut(n);
        let (c2, crest) = crest.split_at_mut(n);
        let c3 = &mut crest[..n];

        s0.copy_from_slice(b0);
        s1.copy_from_slice(b1);
        s2.copy_from_slice(b2);
        s3.copy_from_slice(b3);
        c0.fill(0.0);
        c1.fill(0.0);
        c2.fill(0.0);
        c3.fill(0.0);

        match uplo {
            TriUpLo::Lower => {
                let mut j0 = 0usize;
                while j0 < n {
                    let j1 = (j0 + TRSM_JB).min(n);
                    for j in j0..j1 {
                        let piv = pivot_scalar(a_cm, lda, ext_diag, diag, j)?;
                        let x0 = finalize_notrans_scalar(
                            uplo, diag, sign_f, a_cm, lda, n, b0, s0, c0, j, piv,
                        );
                        let x1 = finalize_notrans_scalar(
                            uplo, diag, sign_f, a_cm, lda, n, b1, s1, c1, j, piv,
                        );
                        let x2 = finalize_notrans_scalar(
                            uplo, diag, sign_f, a_cm, lda, n, b2, s2, c2, j, piv,
                        );
                        let x3 = finalize_notrans_scalar(
                            uplo, diag, sign_f, a_cm, lda, n, b3, s3, c3, j, piv,
                        );
                        if j + 1 < j1 {
                            let col = &a_cm[j * lda + j + 1..j * lda + j1];
                            add_scaled_sum2_4(
                                [
                                    &mut s0[j + 1..j1],
                                    &mut s1[j + 1..j1],
                                    &mut s2[j + 1..j1],
                                    &mut s3[j + 1..j1],
                                ],
                                [
                                    &mut c0[j + 1..j1],
                                    &mut c1[j + 1..j1],
                                    &mut c2[j + 1..j1],
                                    &mut c3[j + 1..j1],
                                ],
                                col,
                                [sign_f * x0, sign_f * x1, sign_f * x2, sign_f * x3],
                            );
                        }
                    }
                    let mut i0 = j1;
                    while i0 < n {
                        let i1 = (i0 + TRSM_MB).min(n);
                        for j in j0..j1 {
                            let col = &a_cm[j * lda + i0..j * lda + i1];
                            add_scaled_sum2_4(
                                [
                                    &mut s0[i0..i1],
                                    &mut s1[i0..i1],
                                    &mut s2[i0..i1],
                                    &mut s3[i0..i1],
                                ],
                                [
                                    &mut c0[i0..i1],
                                    &mut c1[i0..i1],
                                    &mut c2[i0..i1],
                                    &mut c3[i0..i1],
                                ],
                                col,
                                [
                                    sign_f * b0[j],
                                    sign_f * b1[j],
                                    sign_f * b2[j],
                                    sign_f * b3[j],
                                ],
                            );
                        }
                        i0 = i1;
                    }
                    j0 = j1;
                }
            }
            TriUpLo::Upper => {
                let mut j1 = n;
                while j1 > 0 {
                    let j0 = j1.saturating_sub(TRSM_JB);
                    for j in (j0..j1).rev() {
                        let piv = pivot_scalar(a_cm, lda, ext_diag, diag, j)?;
                        let x0 = finalize_notrans_scalar(
                            uplo, diag, sign_f, a_cm, lda, n, b0, s0, c0, j, piv,
                        );
                        let x1 = finalize_notrans_scalar(
                            uplo, diag, sign_f, a_cm, lda, n, b1, s1, c1, j, piv,
                        );
                        let x2 = finalize_notrans_scalar(
                            uplo, diag, sign_f, a_cm, lda, n, b2, s2, c2, j, piv,
                        );
                        let x3 = finalize_notrans_scalar(
                            uplo, diag, sign_f, a_cm, lda, n, b3, s3, c3, j, piv,
                        );
                        if j > j0 {
                            let col = &a_cm[j * lda + j0..j * lda + j];
                            add_scaled_sum2_4(
                                [
                                    &mut s0[j0..j],
                                    &mut s1[j0..j],
                                    &mut s2[j0..j],
                                    &mut s3[j0..j],
                                ],
                                [
                                    &mut c0[j0..j],
                                    &mut c1[j0..j],
                                    &mut c2[j0..j],
                                    &mut c3[j0..j],
                                ],
                                col,
                                [sign_f * x0, sign_f * x1, sign_f * x2, sign_f * x3],
                            );
                        }
                    }
                    let mut i0 = 0usize;
                    while i0 < j0 {
                        let i1 = (i0 + TRSM_MB).min(j0);
                        for j in (j0..j1).rev() {
                            let col = &a_cm[j * lda + i0..j * lda + i1];
                            add_scaled_sum2_4(
                                [
                                    &mut s0[i0..i1],
                                    &mut s1[i0..i1],
                                    &mut s2[i0..i1],
                                    &mut s3[i0..i1],
                                ],
                                [
                                    &mut c0[i0..i1],
                                    &mut c1[i0..i1],
                                    &mut c2[i0..i1],
                                    &mut c3[i0..i1],
                                ],
                                col,
                                [
                                    sign_f * b0[j],
                                    sign_f * b1[j],
                                    sign_f * b2[j],
                                    sign_f * b3[j],
                                ],
                            );
                        }
                        i0 = i1;
                    }
                    j1 = j0;
                }
            }
        }
        r0 += 4;
    }

    while r0 < nrhs {
        let b0 = &mut b_cm[r0 * ldb..r0 * ldb + n];
        let s0 = &mut s_buf[..n];
        let c0 = &mut c_buf[..n];
        s0.copy_from_slice(b0);
        c0.fill(0.0);

        match uplo {
            TriUpLo::Lower => {
                let mut j0 = 0usize;
                while j0 < n {
                    let j1 = (j0 + TRSM_JB).min(n);
                    for j in j0..j1 {
                        let piv = pivot_scalar(a_cm, lda, ext_diag, diag, j)?;
                        let x0 = finalize_notrans_scalar(
                            uplo, diag, sign_f, a_cm, lda, n, b0, s0, c0, j, piv,
                        );
                        if j + 1 < j1 {
                            let col = &a_cm[j * lda + j + 1..j * lda + j1];
                            add_scaled_sum2(
                                &mut s0[j + 1..j1],
                                &mut c0[j + 1..j1],
                                col,
                                sign_f * x0,
                            );
                        }
                    }
                    let mut i0 = j1;
                    while i0 < n {
                        let i1 = (i0 + TRSM_MB).min(n);
                        for j in j0..j1 {
                            let col = &a_cm[j * lda + i0..j * lda + i1];
                            add_scaled_sum2(&mut s0[i0..i1], &mut c0[i0..i1], col, sign_f * b0[j]);
                        }
                        i0 = i1;
                    }
                    j0 = j1;
                }
            }
            TriUpLo::Upper => {
                let mut j1 = n;
                while j1 > 0 {
                    let j0 = j1.saturating_sub(TRSM_JB);
                    for j in (j0..j1).rev() {
                        let piv = pivot_scalar(a_cm, lda, ext_diag, diag, j)?;
                        let x0 = finalize_notrans_scalar(
                            uplo, diag, sign_f, a_cm, lda, n, b0, s0, c0, j, piv,
                        );
                        if j > j0 {
                            let col = &a_cm[j * lda + j0..j * lda + j];
                            add_scaled_sum2(&mut s0[j0..j], &mut c0[j0..j], col, sign_f * x0);
                        }
                    }
                    let mut i0 = 0usize;
                    while i0 < j0 {
                        let i1 = (i0 + TRSM_MB).min(j0);
                        for j in (j0..j1).rev() {
                            let col = &a_cm[j * lda + i0..j * lda + i1];
                            add_scaled_sum2(&mut s0[i0..i1], &mut c0[i0..i1], col, sign_f * b0[j]);
                        }
                        i0 = i1;
                    }
                    j1 = j0;
                }
            }
        }
        r0 += 1;
    }
    Ok(())
}

/// Blocked multi-RHS compensated triangular solve `op(T) X = B` in place on `b_cm`
/// (column-major `n x nrhs`), reusing caller-supplied `work` with zero heap allocation
/// once sized.
///
/// All four `(Lower/Upper) x (NoTrans/Trans)` forms stream `a_cm` with unit-stride
/// column loads, 4-RHS blocking, L1 row-tiling, and exact fallback on non-finite
/// intermediate sums. Each RHS column is bitwise identical regardless of `nrhs` and
/// across all CPU instruction sets.
#[allow(clippy::too_many_arguments)]
pub fn trsm_dot2_colmajor_with_work(
    uplo: TriUpLo,
    diag: TriDiag,
    trans: TriTrans,
    sign: TriSign,
    a_cm: &[f64],
    n: usize,
    lda: usize,
    ext_diag: Option<&[f64]>,
    b_cm: &mut [f64],
    nrhs: usize,
    ldb: usize,
    work: &mut TrsmWork,
) -> Result<(), TrsmError> {
    validate_trsm_shapes(a_cm, n, lda, ext_diag, b_cm, nrhs, ldb)?;
    if n == 0 || nrhs == 0 {
        return Ok(());
    }
    match trans {
        TriTrans::Trans => dispatch(TrsmScalarTrans {
            uplo,
            diag,
            sign,
            a_cm,
            n,
            lda,
            ext_diag,
            b_cm,
            nrhs,
            ldb,
        }),
        TriTrans::NoTrans => {
            let need = n * if nrhs >= 4 { 4 } else { 1 };
            let (s_buf, c_buf) = work.reserve_len(need);
            trsm_scalar_notrans_impl(
                uplo, diag, sign, a_cm, n, lda, ext_diag, b_cm, nrhs, ldb, s_buf, c_buf,
            )
        }
    }
}

/// Blocked multi-RHS compensated triangular solve `op(T) X = B` in place on `b_cm`
/// (column-major `n x nrhs`).
///
/// Uses stack scratch for `n <= 64` and for all [`TriTrans::Trans`] solves (zero
/// heap allocation). For repeated large [`TriTrans::NoTrans`] solves, prefer
/// [`trsm_dot2_colmajor_with_work`].
#[allow(clippy::too_many_arguments)]
pub fn trsm_dot2_colmajor(
    uplo: TriUpLo,
    diag: TriDiag,
    trans: TriTrans,
    sign: TriSign,
    a_cm: &[f64],
    n: usize,
    lda: usize,
    ext_diag: Option<&[f64]>,
    b_cm: &mut [f64],
    nrhs: usize,
    ldb: usize,
) -> Result<(), TrsmError> {
    validate_trsm_shapes(a_cm, n, lda, ext_diag, b_cm, nrhs, ldb)?;
    if n == 0 || nrhs == 0 {
        return Ok(());
    }
    if trans == TriTrans::Trans {
        return dispatch(TrsmScalarTrans {
            uplo,
            diag,
            sign,
            a_cm,
            n,
            lda,
            ext_diag,
            b_cm,
            nrhs,
            ldb,
        });
    }
    if n <= TRSM_STACK_N {
        let mut s_buf = [0.0_f64; 4 * TRSM_STACK_N];
        let mut c_buf = [0.0_f64; 4 * TRSM_STACK_N];
        let need = n * if nrhs >= 4 { 4 } else { 1 };
        return trsm_scalar_notrans_impl(
            uplo,
            diag,
            sign,
            a_cm,
            n,
            lda,
            ext_diag,
            b_cm,
            nrhs,
            ldb,
            &mut s_buf[..need],
            &mut c_buf[..need],
        );
    }
    let need = n * if nrhs >= 4 { 4 } else { 1 };
    let mut s_buf = vec![0.0_f64; need];
    let mut c_buf = vec![0.0_f64; need];
    trsm_scalar_notrans_impl(
        uplo, diag, sign, a_cm, n, lda, ext_diag, b_cm, nrhs, ldb, &mut s_buf, &mut c_buf,
    )
}

// ============================================================================
// 4-lane and 8-lane AoSoA batched compensated triangular solves
// ============================================================================

#[cold]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn settle_notrans_batched_row<const W: usize>(
    num: &mut [f64; W],
    uplo: TriUpLo,
    b_orig_j: [f64; W],
    a_cm: &[[f64; W]],
    lda: usize,
    b_col: &[[f64; W]],
    j: usize,
    n: usize,
    sign_f: f64,
) {
    for lane in 0..W {
        if !num[lane].is_finite() {
            num[lane] = match uplo {
                TriUpLo::Lower => finish_exact_init_prod_iter(
                    b_orig_j[lane],
                    (0..j).map(|k| (a_cm[k * lda + j][lane], sign_f * b_col[k][lane])),
                ),
                TriUpLo::Upper => finish_exact_init_prod_iter(
                    b_orig_j[lane],
                    (j + 1..n).map(|k| (a_cm[k * lda + j][lane], sign_f * b_col[k][lane])),
                ),
            };
        }
    }
}

#[cold]
#[inline(never)]
fn settle_trans_batched_row<const W: usize>(
    num: &mut [f64; W],
    bj: [f64; W],
    col: &[[f64; W]],
    x_tail: &[[f64; W]],
    sign_f: f64,
) {
    for lane in 0..W {
        if !num[lane].is_finite() {
            num[lane] = finish_exact_init_prod_iter(
                bj[lane],
                col.iter()
                    .zip(x_tail.iter())
                    .map(|(a, xv)| (sign_f * a[lane], xv[lane])),
            );
        }
    }
}

#[inline(always)]
fn batched_dot_4<F: Four>(col: &[[f64; 4]], x: &[[f64; 4]]) -> Acc<F, false> {
    if col.is_empty() {
        return Acc::new(F::splat(0.0));
    }
    let mut even = Acc::product(F::load(&col[0]), F::load(&x[0]));
    if col.len() == 1 {
        return even;
    }
    let mut odd = Acc::product(F::load(&col[1]), F::load(&x[1]));
    let (cp, cs) = col[2..].as_chunks::<2>();
    let (xp, xs) = x[2..].as_chunks::<2>();
    for ([ca, cb], [xa, xb]) in cp.iter().zip(xp) {
        even = even.add_product(F::load(ca), F::load(xa));
        odd = odd.add_product(F::load(cb), F::load(xb));
    }
    if let ([ca], [xa]) = (cs, xs) {
        even = even.add_product(F::load(ca), F::load(xa));
    }
    even.merge(odd)
}

#[inline(always)]
fn batched_dot_8<E: Eight>(col: &[[f64; 8]], x: &[[f64; 8]]) -> Acc<E, false> {
    if col.is_empty() {
        return Acc::new(E::splat(0.0));
    }
    let mut even = Acc::product(E::load(&col[0]), E::load(&x[0]));
    if col.len() == 1 {
        return even;
    }
    let mut odd = Acc::product(E::load(&col[1]), E::load(&x[1]));
    let (cp, cs) = col[2..].as_chunks::<2>();
    let (xp, xs) = x[2..].as_chunks::<2>();
    for ([ca, cb], [xa, xb]) in cp.iter().zip(xp) {
        even = even.add_product(E::load(ca), E::load(xa));
        odd = odd.add_product(E::load(cb), E::load(xb));
    }
    if let ([ca], [xa]) = (cs, xs) {
        even = even.add_product(E::load(ca), E::load(xa));
    }
    even.merge(odd)
}

struct TrsmBatched4Trans<'a> {
    uplo: TriUpLo,
    diag: TriDiag,
    sign: TriSign,
    a_cm: &'a [[f64; 4]],
    n: usize,
    lda: usize,
    ext_diag: Option<&'a [[f64; 4]]>,
    b_cm: &'a mut [[f64; 4]],
    nrhs: usize,
    ldb: usize,
}

impl Job4 for TrsmBatched4Trans<'_> {
    type Out = Result<(), TrsmError>;

    #[inline(always)]
    fn run<F: Four>(self) -> Self::Out {
        let sign_f = self.sign.factor();
        let sign_v = F::splat(sign_f);
        for r in 0..self.nrhs {
            let b_col = &mut self.b_cm[r * self.ldb..r * self.ldb + self.n];
            match self.uplo {
                TriUpLo::Lower => {
                    for j in (0..self.n).rev() {
                        let piv = pivot_batched(self.a_cm, self.lda, self.ext_diag, self.diag, j)?;
                        let col = &self.a_cm[j * self.lda + j + 1..j * self.lda + self.n];
                        let (ds, dc) = batched_dot_4::<F>(col, &b_col[j + 1..]).raw_parts();
                        let merged = Acc::<F, false>::new(F::load(&b_col[j]))
                            .merge(Acc::from_raw(sign_v * ds, sign_v * dc));
                        let mut num = merged.value().array();
                        if !num.iter().all(|v| v.is_finite()) {
                            settle_trans_batched_row(
                                &mut num,
                                b_col[j],
                                col,
                                &b_col[j + 1..],
                                sign_f,
                            );
                        }
                        let xj = match self.diag {
                            TriDiag::Unit => F::load(&num),
                            TriDiag::NonUnit => F::load(&num) / F::load(&piv),
                        };
                        xj.store(&mut b_col[j]);
                    }
                }
                TriUpLo::Upper => {
                    for j in 0..self.n {
                        let piv = pivot_batched(self.a_cm, self.lda, self.ext_diag, self.diag, j)?;
                        let col = &self.a_cm[j * self.lda..j * self.lda + j];
                        let (ds, dc) = batched_dot_4::<F>(col, &b_col[..j]).raw_parts();
                        let merged = Acc::<F, false>::new(F::load(&b_col[j]))
                            .merge(Acc::from_raw(sign_v * ds, sign_v * dc));
                        let mut num = merged.value().array();
                        if !num.iter().all(|v| v.is_finite()) {
                            settle_trans_batched_row(&mut num, b_col[j], col, &b_col[..j], sign_f);
                        }
                        let xj = match self.diag {
                            TriDiag::Unit => F::load(&num),
                            TriDiag::NonUnit => F::load(&num) / F::load(&piv),
                        };
                        xj.store(&mut b_col[j]);
                    }
                }
            }
        }
        Ok(())
    }
}

struct TrsmBatched8Trans<'a> {
    uplo: TriUpLo,
    diag: TriDiag,
    sign: TriSign,
    a_cm: &'a [[f64; 8]],
    n: usize,
    lda: usize,
    ext_diag: Option<&'a [[f64; 8]]>,
    b_cm: &'a mut [[f64; 8]],
    nrhs: usize,
    ldb: usize,
}

impl Job for TrsmBatched8Trans<'_> {
    type Out = Result<(), TrsmError>;

    #[inline(always)]
    fn run<E: Eight>(self) -> Self::Out {
        let sign_f = self.sign.factor();
        let sign_v = E::splat(sign_f);
        for r in 0..self.nrhs {
            let b_col = &mut self.b_cm[r * self.ldb..r * self.ldb + self.n];
            match self.uplo {
                TriUpLo::Lower => {
                    for j in (0..self.n).rev() {
                        let piv = pivot_batched(self.a_cm, self.lda, self.ext_diag, self.diag, j)?;
                        let col = &self.a_cm[j * self.lda + j + 1..j * self.lda + self.n];
                        let (ds, dc) = batched_dot_8::<E>(col, &b_col[j + 1..]).raw_parts();
                        let merged = Acc::<E, false>::new(E::load(&b_col[j]))
                            .merge(Acc::from_raw(sign_v * ds, sign_v * dc));
                        let mut num = merged.value().array();
                        if !num.iter().all(|v| v.is_finite()) {
                            settle_trans_batched_row(
                                &mut num,
                                b_col[j],
                                col,
                                &b_col[j + 1..],
                                sign_f,
                            );
                        }
                        let xj = match self.diag {
                            TriDiag::Unit => E::load(&num),
                            TriDiag::NonUnit => E::load(&num) / E::load(&piv),
                        };
                        xj.store(&mut b_col[j]);
                    }
                }
                TriUpLo::Upper => {
                    for j in 0..self.n {
                        let piv = pivot_batched(self.a_cm, self.lda, self.ext_diag, self.diag, j)?;
                        let col = &self.a_cm[j * self.lda..j * self.lda + j];
                        let (ds, dc) = batched_dot_8::<E>(col, &b_col[..j]).raw_parts();
                        let merged = Acc::<E, false>::new(E::load(&b_col[j]))
                            .merge(Acc::from_raw(sign_v * ds, sign_v * dc));
                        let mut num = merged.value().array();
                        if !num.iter().all(|v| v.is_finite()) {
                            settle_trans_batched_row(&mut num, b_col[j], col, &b_col[..j], sign_f);
                        }
                        let xj = match self.diag {
                            TriDiag::Unit => E::load(&num),
                            TriDiag::NonUnit => E::load(&num) / E::load(&piv),
                        };
                        xj.store(&mut b_col[j]);
                    }
                }
            }
        }
        Ok(())
    }
}

struct TrsmBatched4NoTrans<'a> {
    uplo: TriUpLo,
    diag: TriDiag,
    sign: TriSign,
    a_cm: &'a [[f64; 4]],
    n: usize,
    lda: usize,
    ext_diag: Option<&'a [[f64; 4]]>,
    b_cm: &'a mut [[f64; 4]],
    nrhs: usize,
    ldb: usize,
    s_buf: &'a mut [[f64; 4]],
    c_buf: &'a mut [[f64; 4]],
}

impl Job4 for TrsmBatched4NoTrans<'_> {
    type Out = Result<(), TrsmError>;

    #[inline(always)]
    fn run<F: Four>(self) -> Self::Out {
        let sign_f = self.sign.factor();
        let sign_v = F::splat(sign_f);
        let s = &mut self.s_buf[..self.n];
        let c = &mut self.c_buf[..self.n];

        for r in 0..self.nrhs {
            let b_col = &mut self.b_cm[r * self.ldb..r * self.ldb + self.n];
            s.copy_from_slice(b_col);
            c.fill([0.0; 4]);

            match self.uplo {
                TriUpLo::Lower => {
                    let mut j0 = 0usize;
                    while j0 < self.n {
                        let j1 = (j0 + TRSM_JB).min(self.n);
                        for j in j0..j1 {
                            let piv =
                                pivot_batched(self.a_cm, self.lda, self.ext_diag, self.diag, j)?;
                            let mut num = (F::load(&s[j]) + F::load(&c[j])).array();
                            if !num.iter().all(|v| v.is_finite()) {
                                settle_notrans_batched_row(
                                    &mut num, self.uplo, b_col[j], self.a_cm, self.lda, b_col, j,
                                    self.n, sign_f,
                                );
                            }
                            let xj = match self.diag {
                                TriDiag::Unit => F::load(&num),
                                TriDiag::NonUnit => F::load(&num) / F::load(&piv),
                            };
                            xj.store(&mut b_col[j]);
                            let scale = sign_v * xj;
                            let col_base = j * self.lda;
                            for i in j + 1..j1 {
                                let (t, cn) = step_axpy_sum2(
                                    F::load(&s[i]),
                                    F::load(&c[i]),
                                    F::load(&self.a_cm[col_base + i]),
                                    scale,
                                );
                                t.store(&mut s[i]);
                                cn.store(&mut c[i]);
                            }
                        }
                        let mut i0 = j1;
                        while i0 < self.n {
                            let i1 = (i0 + TRSM_MB).min(self.n);
                            for (j, bj) in b_col.iter().enumerate().take(j1).skip(j0) {
                                let scale = sign_v * F::load(bj);
                                let col_base = j * self.lda;
                                for i in i0..i1 {
                                    let (t, cn) = step_axpy_sum2(
                                        F::load(&s[i]),
                                        F::load(&c[i]),
                                        F::load(&self.a_cm[col_base + i]),
                                        scale,
                                    );
                                    t.store(&mut s[i]);
                                    cn.store(&mut c[i]);
                                }
                            }
                            i0 = i1;
                        }
                        j0 = j1;
                    }
                }
                TriUpLo::Upper => {
                    let mut j1 = self.n;
                    while j1 > 0 {
                        let j0 = j1.saturating_sub(TRSM_JB);
                        for j in (j0..j1).rev() {
                            let piv =
                                pivot_batched(self.a_cm, self.lda, self.ext_diag, self.diag, j)?;
                            let mut num = (F::load(&s[j]) + F::load(&c[j])).array();
                            if !num.iter().all(|v| v.is_finite()) {
                                settle_notrans_batched_row(
                                    &mut num, self.uplo, b_col[j], self.a_cm, self.lda, b_col, j,
                                    self.n, sign_f,
                                );
                            }
                            let xj = match self.diag {
                                TriDiag::Unit => F::load(&num),
                                TriDiag::NonUnit => F::load(&num) / F::load(&piv),
                            };
                            xj.store(&mut b_col[j]);
                            let scale = sign_v * xj;
                            let col_base = j * self.lda;
                            for i in j0..j {
                                let (t, cn) = step_axpy_sum2(
                                    F::load(&s[i]),
                                    F::load(&c[i]),
                                    F::load(&self.a_cm[col_base + i]),
                                    scale,
                                );
                                t.store(&mut s[i]);
                                cn.store(&mut c[i]);
                            }
                        }
                        let mut i0 = 0usize;
                        while i0 < j0 {
                            let i1 = (i0 + TRSM_MB).min(j0);
                            for j in (j0..j1).rev() {
                                let scale = sign_v * F::load(&b_col[j]);
                                let col_base = j * self.lda;
                                for i in i0..i1 {
                                    let (t, cn) = step_axpy_sum2(
                                        F::load(&s[i]),
                                        F::load(&c[i]),
                                        F::load(&self.a_cm[col_base + i]),
                                        scale,
                                    );
                                    t.store(&mut s[i]);
                                    cn.store(&mut c[i]);
                                }
                            }
                            i0 = i1;
                        }
                        j1 = j0;
                    }
                }
            }
        }
        Ok(())
    }
}

struct TrsmBatched8NoTrans<'a> {
    uplo: TriUpLo,
    diag: TriDiag,
    sign: TriSign,
    a_cm: &'a [[f64; 8]],
    n: usize,
    lda: usize,
    ext_diag: Option<&'a [[f64; 8]]>,
    b_cm: &'a mut [[f64; 8]],
    nrhs: usize,
    ldb: usize,
    s_buf: &'a mut [[f64; 8]],
    c_buf: &'a mut [[f64; 8]],
}

impl Job for TrsmBatched8NoTrans<'_> {
    type Out = Result<(), TrsmError>;

    #[inline(always)]
    fn run<E: Eight>(self) -> Self::Out {
        let sign_f = self.sign.factor();
        let sign_v = E::splat(sign_f);
        let s = &mut self.s_buf[..self.n];
        let c = &mut self.c_buf[..self.n];

        for r in 0..self.nrhs {
            let b_col = &mut self.b_cm[r * self.ldb..r * self.ldb + self.n];
            s.copy_from_slice(b_col);
            c.fill([0.0; 8]);

            match self.uplo {
                TriUpLo::Lower => {
                    let mut j0 = 0usize;
                    while j0 < self.n {
                        let j1 = (j0 + TRSM_JB).min(self.n);
                        for j in j0..j1 {
                            let piv =
                                pivot_batched(self.a_cm, self.lda, self.ext_diag, self.diag, j)?;
                            let mut num = (E::load(&s[j]) + E::load(&c[j])).array();
                            if !num.iter().all(|v| v.is_finite()) {
                                settle_notrans_batched_row(
                                    &mut num, self.uplo, b_col[j], self.a_cm, self.lda, b_col, j,
                                    self.n, sign_f,
                                );
                            }
                            let xj = match self.diag {
                                TriDiag::Unit => E::load(&num),
                                TriDiag::NonUnit => E::load(&num) / E::load(&piv),
                            };
                            xj.store(&mut b_col[j]);
                            let scale = sign_v * xj;
                            let col_base = j * self.lda;
                            for i in j + 1..j1 {
                                let (t, cn) = step_axpy_sum2(
                                    E::load(&s[i]),
                                    E::load(&c[i]),
                                    E::load(&self.a_cm[col_base + i]),
                                    scale,
                                );
                                t.store(&mut s[i]);
                                cn.store(&mut c[i]);
                            }
                        }
                        let mut i0 = j1;
                        while i0 < self.n {
                            let i1 = (i0 + TRSM_MB).min(self.n);
                            for (j, bj) in b_col.iter().enumerate().take(j1).skip(j0) {
                                let scale = sign_v * E::load(bj);
                                let col_base = j * self.lda;
                                for i in i0..i1 {
                                    let (t, cn) = step_axpy_sum2(
                                        E::load(&s[i]),
                                        E::load(&c[i]),
                                        E::load(&self.a_cm[col_base + i]),
                                        scale,
                                    );
                                    t.store(&mut s[i]);
                                    cn.store(&mut c[i]);
                                }
                            }
                            i0 = i1;
                        }
                        j0 = j1;
                    }
                }
                TriUpLo::Upper => {
                    let mut j1 = self.n;
                    while j1 > 0 {
                        let j0 = j1.saturating_sub(TRSM_JB);
                        for j in (j0..j1).rev() {
                            let piv =
                                pivot_batched(self.a_cm, self.lda, self.ext_diag, self.diag, j)?;
                            let mut num = (E::load(&s[j]) + E::load(&c[j])).array();
                            if !num.iter().all(|v| v.is_finite()) {
                                settle_notrans_batched_row(
                                    &mut num, self.uplo, b_col[j], self.a_cm, self.lda, b_col, j,
                                    self.n, sign_f,
                                );
                            }
                            let xj = match self.diag {
                                TriDiag::Unit => E::load(&num),
                                TriDiag::NonUnit => E::load(&num) / E::load(&piv),
                            };
                            xj.store(&mut b_col[j]);
                            let scale = sign_v * xj;
                            let col_base = j * self.lda;
                            for i in j0..j {
                                let (t, cn) = step_axpy_sum2(
                                    E::load(&s[i]),
                                    E::load(&c[i]),
                                    E::load(&self.a_cm[col_base + i]),
                                    scale,
                                );
                                t.store(&mut s[i]);
                                cn.store(&mut c[i]);
                            }
                        }
                        let mut i0 = 0usize;
                        while i0 < j0 {
                            let i1 = (i0 + TRSM_MB).min(j0);
                            for j in (j0..j1).rev() {
                                let scale = sign_v * E::load(&b_col[j]);
                                let col_base = j * self.lda;
                                for i in i0..i1 {
                                    let (t, cn) = step_axpy_sum2(
                                        E::load(&s[i]),
                                        E::load(&c[i]),
                                        E::load(&self.a_cm[col_base + i]),
                                        scale,
                                    );
                                    t.store(&mut s[i]);
                                    cn.store(&mut c[i]);
                                }
                            }
                            i0 = i1;
                        }
                        j1 = j0;
                    }
                }
            }
        }
        Ok(())
    }
}

/// 4-lane AoSoA batched compensated triangular solve `op(T_l) X_l = B_l` in place on `b_cm`,
/// reusing `work` with zero heap allocation once sized.
///
/// Every lane `l in 0..4` runs in lockstep with zero horizontal shuffles and bitwise
/// identical results across all CPU instruction sets.
#[allow(clippy::too_many_arguments)]
pub fn trsm_dot2_batched_4_colmajor_with_work(
    uplo: TriUpLo,
    diag: TriDiag,
    trans: TriTrans,
    sign: TriSign,
    a_cm: &[[f64; 4]],
    n: usize,
    lda: usize,
    ext_diag: Option<&[[f64; 4]]>,
    b_cm: &mut [[f64; 4]],
    nrhs: usize,
    ldb: usize,
    work: &mut TrsmWork,
) -> Result<(), TrsmError> {
    validate_trsm_shapes(a_cm, n, lda, ext_diag, b_cm, nrhs, ldb)?;
    if n == 0 || nrhs == 0 {
        return Ok(());
    }
    match trans {
        TriTrans::Trans => dispatch4(TrsmBatched4Trans {
            uplo,
            diag,
            sign,
            a_cm,
            n,
            lda,
            ext_diag,
            b_cm,
            nrhs,
            ldb,
        }),
        TriTrans::NoTrans => {
            let (s_flat, c_flat) = work.reserve_len(n * 4);
            let (s_buf, _) = s_flat.as_chunks_mut::<4>();
            let (c_buf, _) = c_flat.as_chunks_mut::<4>();
            dispatch4(TrsmBatched4NoTrans {
                uplo,
                diag,
                sign,
                a_cm,
                n,
                lda,
                ext_diag,
                b_cm,
                nrhs,
                ldb,
                s_buf,
                c_buf,
            })
        }
    }
}

/// 4-lane AoSoA batched compensated triangular solve `op(T_l) X_l = B_l` in place on `b_cm`.
///
/// Uses stack scratch for `n <= 64` and for all [`TriTrans::Trans`] solves.
#[allow(clippy::too_many_arguments)]
pub fn trsm_dot2_batched_4_colmajor(
    uplo: TriUpLo,
    diag: TriDiag,
    trans: TriTrans,
    sign: TriSign,
    a_cm: &[[f64; 4]],
    n: usize,
    lda: usize,
    ext_diag: Option<&[[f64; 4]]>,
    b_cm: &mut [[f64; 4]],
    nrhs: usize,
    ldb: usize,
) -> Result<(), TrsmError> {
    validate_trsm_shapes(a_cm, n, lda, ext_diag, b_cm, nrhs, ldb)?;
    if n == 0 || nrhs == 0 {
        return Ok(());
    }
    if trans == TriTrans::Trans {
        return dispatch4(TrsmBatched4Trans {
            uplo,
            diag,
            sign,
            a_cm,
            n,
            lda,
            ext_diag,
            b_cm,
            nrhs,
            ldb,
        });
    }
    if n <= TRSM_STACK_N {
        let mut s_buf = [[0.0_f64; 4]; TRSM_STACK_N];
        let mut c_buf = [[0.0_f64; 4]; TRSM_STACK_N];
        return dispatch4(TrsmBatched4NoTrans {
            uplo,
            diag,
            sign,
            a_cm,
            n,
            lda,
            ext_diag,
            b_cm,
            nrhs,
            ldb,
            s_buf: &mut s_buf[..n],
            c_buf: &mut c_buf[..n],
        });
    }
    let mut s_buf = vec![[0.0_f64; 4]; n];
    let mut c_buf = vec![[0.0_f64; 4]; n];
    dispatch4(TrsmBatched4NoTrans {
        uplo,
        diag,
        sign,
        a_cm,
        n,
        lda,
        ext_diag,
        b_cm,
        nrhs,
        ldb,
        s_buf: &mut s_buf,
        c_buf: &mut c_buf,
    })
}

/// 8-lane AoSoA batched compensated triangular solve `op(T_l) X_l = B_l` in place on `b_cm`,
/// reusing `work` with zero heap allocation once sized.
#[allow(clippy::too_many_arguments)]
pub fn trsm_dot2_batched_8_colmajor_with_work(
    uplo: TriUpLo,
    diag: TriDiag,
    trans: TriTrans,
    sign: TriSign,
    a_cm: &[[f64; 8]],
    n: usize,
    lda: usize,
    ext_diag: Option<&[[f64; 8]]>,
    b_cm: &mut [[f64; 8]],
    nrhs: usize,
    ldb: usize,
    work: &mut TrsmWork,
) -> Result<(), TrsmError> {
    validate_trsm_shapes(a_cm, n, lda, ext_diag, b_cm, nrhs, ldb)?;
    if n == 0 || nrhs == 0 {
        return Ok(());
    }
    match trans {
        TriTrans::Trans => dispatch(TrsmBatched8Trans {
            uplo,
            diag,
            sign,
            a_cm,
            n,
            lda,
            ext_diag,
            b_cm,
            nrhs,
            ldb,
        }),
        TriTrans::NoTrans => {
            let (s_flat, c_flat) = work.reserve_len(n * 8);
            let (s_buf, _) = s_flat.as_chunks_mut::<8>();
            let (c_buf, _) = c_flat.as_chunks_mut::<8>();
            dispatch(TrsmBatched8NoTrans {
                uplo,
                diag,
                sign,
                a_cm,
                n,
                lda,
                ext_diag,
                b_cm,
                nrhs,
                ldb,
                s_buf,
                c_buf,
            })
        }
    }
}

/// 8-lane AoSoA batched compensated triangular solve `op(T_l) X_l = B_l` in place on `b_cm`.
///
/// Uses stack scratch for `n <= 64` and for all [`TriTrans::Trans`] solves.
#[allow(clippy::too_many_arguments)]
pub fn trsm_dot2_batched_8_colmajor(
    uplo: TriUpLo,
    diag: TriDiag,
    trans: TriTrans,
    sign: TriSign,
    a_cm: &[[f64; 8]],
    n: usize,
    lda: usize,
    ext_diag: Option<&[[f64; 8]]>,
    b_cm: &mut [[f64; 8]],
    nrhs: usize,
    ldb: usize,
) -> Result<(), TrsmError> {
    validate_trsm_shapes(a_cm, n, lda, ext_diag, b_cm, nrhs, ldb)?;
    if n == 0 || nrhs == 0 {
        return Ok(());
    }
    if trans == TriTrans::Trans {
        return dispatch(TrsmBatched8Trans {
            uplo,
            diag,
            sign,
            a_cm,
            n,
            lda,
            ext_diag,
            b_cm,
            nrhs,
            ldb,
        });
    }
    if n <= TRSM_STACK_N {
        let mut s_buf = [[0.0_f64; 8]; TRSM_STACK_N];
        let mut c_buf = [[0.0_f64; 8]; TRSM_STACK_N];
        return dispatch(TrsmBatched8NoTrans {
            uplo,
            diag,
            sign,
            a_cm,
            n,
            lda,
            ext_diag,
            b_cm,
            nrhs,
            ldb,
            s_buf: &mut s_buf[..n],
            c_buf: &mut c_buf[..n],
        });
    }
    let mut s_buf = vec![[0.0_f64; 8]; n];
    let mut c_buf = vec![[0.0_f64; 8]; n];
    dispatch(TrsmBatched8NoTrans {
        uplo,
        diag,
        sign,
        a_cm,
        n,
        lda,
        ext_diag,
        b_cm,
        nrhs,
        ldb,
        s_buf: &mut s_buf,
        c_buf: &mut c_buf,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::eft::{
        add_scaled_sum2, add_slice_sum2, col_sums_colmajor, col_sums_nonneg_colmajor,
        row_sums_colmajor,
    };
    use crate::lanes::packed::testing::{Bits, on_every_isa, on_every_isa4};
    use crate::repro::ReproAcc;

    fn same_bits_slice(a: &[f64], b: &[f64]) -> bool {
        a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits())
    }

    #[test]
    fn sum_nonneg_cross_isa_and_two_ulp_adversarial() {
        let mut bits = Bits(0x1122_3344_5566_7788);
        for n in (0..=40).chain([63, 64, 65, 131, 257]) {
            let v: Vec<f64> = (0..n).map(|_| bits.number(40).abs()).collect();
            let got = sum_nonneg(&v);
            if n >= 8 {
                let all = on_every_isa(SumNonneg(&v));
                for (isa, acc) in &all[1..] {
                    assert_eq!(
                        acc.parts().0.to_bits(),
                        all[0].1.parts().0.to_bits(),
                        "{isa} n={n}"
                    );
                    assert_eq!(
                        acc.parts().1.to_bits(),
                        all[0].1.parts().1.to_bits(),
                        "{isa} n={n}"
                    );
                }
            }
            let mut exact = ReproAcc::new();
            for &x in &v {
                exact.add(x);
            }
            let want = exact.finalize();
            if want == 0.0 {
                assert_eq!(got, 0.0);
            } else {
                assert!(
                    (got - want).abs() <= 1.5 * f64::EPSILON * want,
                    "n={n}: got={got:e} want={want:e}"
                );
            }
        }

        // Adversarial upward growth across 10,000 sequences.
        for case in 0..10_000 {
            let len = 1 + case % 40;
            let mut v = Vec::with_capacity(len);
            let mut running = 0.0_f64;
            let mut exact = ReproAcc::new();
            for _ in 0..len {
                let x = (running + bits.number(2).abs()) * (1.0 + bits.number(1).abs() * 0.25);
                v.push(x);
                exact.add(x);
                running += x;
            }
            let got = sum_nonneg(&v);
            let want = exact.finalize();
            assert!(
                (got - want).abs() <= 1.5 * f64::EPSILON * want,
                "case {case}: got={got:e} want={want:e}"
            );
        }
    }

    #[test]
    fn batched_sums_and_dots_are_bit_identical_across_isas() {
        let mut bits = Bits(0xdead_beef_cafe_babe);
        for n in [0usize, 1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 33, 65] {
            for spread in [0u64, 5, 40, 200] {
                let x4: Vec<[f64; 4]> = (0..n)
                    .map(|_| core::array::from_fn(|_| bits.number(spread)))
                    .collect();
                let y4: Vec<[f64; 4]> = (0..n)
                    .map(|_| core::array::from_fn(|_| bits.number(spread)))
                    .collect();
                let x4p: Vec<[f64; 4]> = x4.iter().map(|v| v.map(f64::abs)).collect();
                let y4p: Vec<[f64; 4]> = y4.iter().map(|v| v.map(f64::abs)).collect();
                let xs: Vec<f64> = (0..n).map(|_| bits.number(spread)).collect();

                let s4 = on_every_isa4(SumBatched4::<false>(&x4));
                for (isa, got) in &s4[1..] {
                    assert!(same_bits_slice(got, &s4[0].1), "sum4 {isa} n={n}");
                }
                assert!(same_bits_slice(&sum2_batched_4(&x4), &s4[0].1));

                let sn4 = on_every_isa4(SumBatched4::<true>(&x4p));
                for (isa, got) in &sn4[1..] {
                    assert!(same_bits_slice(got, &sn4[0].1), "sumn4 {isa} n={n}");
                }
                assert!(same_bits_slice(&sum_nonneg_batched_4(&x4p), &sn4[0].1));

                let d4 = on_every_isa4(DotBatched4::<false>(&x4, &y4));
                for (isa, got) in &d4[1..] {
                    assert!(same_bits_slice(got, &d4[0].1), "dot4 {isa} n={n}");
                }
                assert!(same_bits_slice(&dot2_batched_4(&x4, &y4), &d4[0].1));

                let dn4 = on_every_isa4(DotBatched4::<true>(&x4p, &y4p));
                for (isa, got) in &dn4[1..] {
                    assert!(same_bits_slice(got, &dn4[0].1), "dotn4 {isa} n={n}");
                }
                assert!(same_bits_slice(
                    &dot_nonneg_batched_4(&x4p, &y4p),
                    &dn4[0].1
                ));

                let ds4 = on_every_isa4(DotScalarBatched4(&xs, &y4));
                for (isa, got) in &ds4[1..] {
                    assert!(same_bits_slice(got, &ds4[0].1), "dots4 {isa} n={n}");
                }
                assert!(same_bits_slice(&dot2_scalar_batched_4(&xs, &y4), &ds4[0].1));

                let x8: Vec<[f64; 8]> = (0..n)
                    .map(|_| core::array::from_fn(|_| bits.number(spread)))
                    .collect();
                let y8: Vec<[f64; 8]> = (0..n)
                    .map(|_| core::array::from_fn(|_| bits.number(spread)))
                    .collect();
                let x8p: Vec<[f64; 8]> = x8.iter().map(|v| v.map(f64::abs)).collect();
                let y8p: Vec<[f64; 8]> = y8.iter().map(|v| v.map(f64::abs)).collect();

                let s8 = on_every_isa(SumBatched8::<false>(&x8));
                for (isa, got) in &s8[1..] {
                    assert!(same_bits_slice(got, &s8[0].1), "sum8 {isa} n={n}");
                }
                assert!(same_bits_slice(&sum2_batched_8(&x8), &s8[0].1));

                let sn8 = on_every_isa(SumBatched8::<true>(&x8p));
                for (isa, got) in &sn8[1..] {
                    assert!(same_bits_slice(got, &sn8[0].1), "sumn8 {isa} n={n}");
                }
                assert!(same_bits_slice(&sum_nonneg_batched_8(&x8p), &sn8[0].1));

                let d8 = on_every_isa(DotBatched8::<false>(&x8, &y8));
                for (isa, got) in &d8[1..] {
                    assert!(same_bits_slice(got, &d8[0].1), "dot8 {isa} n={n}");
                }
                assert!(same_bits_slice(&dot2_batched_8(&x8, &y8), &d8[0].1));

                let dn8 = on_every_isa(DotBatched8::<true>(&x8p, &y8p));
                for (isa, got) in &dn8[1..] {
                    assert!(same_bits_slice(got, &dn8[0].1), "dotn8 {isa} n={n}");
                }
                assert!(same_bits_slice(
                    &dot_nonneg_batched_8(&x8p, &y8p),
                    &dn8[0].1
                ));

                let ds8 = on_every_isa(DotScalarBatched8(&xs, &y8));
                for (isa, got) in &ds8[1..] {
                    assert!(same_bits_slice(got, &ds8[0].1), "dots8 {isa} n={n}");
                }
                assert!(same_bits_slice(&dot2_scalar_batched_8(&xs, &y8), &ds8[0].1));
            }
        }
    }

    #[test]
    fn batched_sums_and_dots_survive_cancellation_and_overflow() {
        let mut x4 = vec![[0.0; 4]; 17];
        x4[0] = [1.0e16, f64::MAX, f64::INFINITY, 1.0e300];
        x4[5] = [2.5, f64::MAX, 1.0, 3.0];
        x4[11] = [-1.0e16, -f64::MAX, 2.0, -1.0e300];
        x4[16] = [1.25, -f64::MAX, 3.0, 4.5];
        let got4 = sum2_batched_4(&x4);
        assert_eq!(got4[0], 3.75);
        assert_eq!(got4[1], 0.0);
        assert_eq!(got4[2], f64::INFINITY);
        assert_eq!(got4[3], 7.5);

        let mut x8 = vec![[0.0; 8]; 19];
        let mut y8 = vec![[1.0; 8]; 19];
        x8[0] = [
            1.0e8,
            f64::MAX,
            f64::NAN,
            -f64::INFINITY,
            1.0,
            2.0,
            3.0,
            4.0,
        ];
        y8[0] = [1.0e8, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0];
        x8[7] = [3.5, f64::MAX, 2.0, 5.0, 0.5, 0.25, 0.125, 0.0625];
        x8[14] = [-1.0e8, -f64::MAX, 3.0, 1.0, 0.0, 0.0, 0.0, 0.0];
        y8[14] = [1.0e8, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0];
        x8[18] = [0.0, -f64::MAX, 4.0, 2.0, 0.0, 0.0, 0.0, 0.0];
        let d8 = dot2_batched_8(&x8, &y8);
        assert_eq!(d8[0], 3.5);
        assert_eq!(d8[1], 0.0);
        assert!(d8[2].is_nan());
        assert_eq!(d8[3], f64::NEG_INFINITY);
        assert_eq!(d8[4], 1.5);
        assert_eq!(d8[7], 4.0625);
    }

    #[test]
    fn row_and_col_sums_scalar_and_batched_match_exact() {
        let mut bits = Bits(42);
        for &(m, n_cols, pad) in &[(1, 1, 0), (7, 5, 3), (33, 19, 5), (300, 11, 4)] {
            let lda = m + pad;
            let a_cm: Vec<f64> = (0..n_cols * lda).map(|_| bits.number(12)).collect();
            let a_pos: Vec<f64> = a_cm.iter().map(|x| x.abs()).collect();

            let mut rs = vec![0.0; m];
            let mut cs = vec![0.0; n_cols];
            let mut csn = vec![0.0; n_cols];
            row_sums_colmajor(&a_cm, m, lda, n_cols, &mut rs);
            col_sums_colmajor(&a_cm, m, lda, n_cols, &mut cs);
            col_sums_nonneg_colmajor(&a_pos, m, lda, n_cols, &mut csn);

            for i in 0..m {
                let mut ex = ReproAcc::new();
                for j in 0..n_cols {
                    ex.add(a_cm[j * lda + i]);
                }
                let want = ex.finalize();
                assert!((rs[i] - want).abs() <= 4.0 * f64::EPSILON * want.abs().max(1e-300));
            }
            for j in 0..n_cols {
                let mut ex = ReproAcc::new();
                let mut exp = ReproAcc::new();
                for i in 0..m {
                    ex.add(a_cm[j * lda + i]);
                    exp.add(a_pos[j * lda + i]);
                }
                let w = ex.finalize();
                let wp = exp.finalize();
                assert!((cs[j] - w).abs() <= 4.0 * f64::EPSILON * w.abs().max(1e-300));
                assert!((csn[j] - wp).abs() <= 2.0 * f64::EPSILON * wp.max(1e-300));
            }

            // 4-lane and 8-lane batched row/col sums
            let a4: Vec<[f64; 4]> = (0..n_cols * lda)
                .map(|_| core::array::from_fn(|_| bits.number(12)))
                .collect();
            let a4p: Vec<[f64; 4]> = a4.iter().map(|v| v.map(f64::abs)).collect();
            let mut r4 = vec![[0.0; 4]; m];
            let mut c4 = vec![[0.0; 4]; n_cols];
            let mut c4p = vec![[0.0; 4]; n_cols];
            row_sums_batched_4_colmajor(&a4, m, lda, n_cols, &mut r4);
            col_sums_batched_4_colmajor(&a4, m, lda, n_cols, &mut c4);
            col_sums_nonneg_batched_4_colmajor(&a4p, m, lda, n_cols, &mut c4p);
            for lane in 0..4 {
                let mut s_col = vec![0.0; n_cols * lda];
                for idx in 0..s_col.len() {
                    s_col[idx] = a4[idx][lane];
                }
                let mut rs_l = vec![0.0; m];
                row_sums_colmajor(&s_col, m, lda, n_cols, &mut rs_l);
                for i in 0..m {
                    assert_eq!(
                        r4[i][lane].to_bits(),
                        rs_l[i].to_bits(),
                        "row4 ({i},{lane})"
                    );
                }
                for j in 0..n_cols {
                    let mut ex = ReproAcc::new();
                    let mut exp = ReproAcc::new();
                    for i in 0..m {
                        ex.add(a4[j * lda + i][lane]);
                        exp.add(a4p[j * lda + i][lane]);
                    }
                    let w = ex.finalize();
                    let wp = exp.finalize();
                    assert!((c4[j][lane] - w).abs() <= 4.0 * f64::EPSILON * w.abs().max(1e-300));
                    assert!((c4p[j][lane] - wp).abs() <= 2.0 * f64::EPSILON * wp.max(1e-300));
                }
            }

            let a8: Vec<[f64; 8]> = (0..n_cols * lda)
                .map(|_| core::array::from_fn(|_| bits.number(12)))
                .collect();
            let a8p: Vec<[f64; 8]> = a8.iter().map(|v| v.map(f64::abs)).collect();
            let mut r8 = vec![[0.0; 8]; m];
            let mut c8 = vec![[0.0; 8]; n_cols];
            let mut c8p = vec![[0.0; 8]; n_cols];
            row_sums_batched_8_colmajor(&a8, m, lda, n_cols, &mut r8);
            col_sums_batched_8_colmajor(&a8, m, lda, n_cols, &mut c8);
            col_sums_nonneg_batched_8_colmajor(&a8p, m, lda, n_cols, &mut c8p);
            for lane in 0..8 {
                for i in 0..m {
                    let mut ex = ReproAcc::new();
                    for j in 0..n_cols {
                        ex.add(a8[j * lda + i][lane]);
                    }
                    let w = ex.finalize();
                    assert!((r8[i][lane] - w).abs() <= 4.0 * f64::EPSILON * w.abs().max(1e-300));
                }
                for j in 0..n_cols {
                    let mut ex = ReproAcc::new();
                    let mut exp = ReproAcc::new();
                    for i in 0..m {
                        ex.add(a8[j * lda + i][lane]);
                        exp.add(a8p[j * lda + i][lane]);
                    }
                    let w = ex.finalize();
                    let wp = exp.finalize();
                    assert!((c8[j][lane] - w).abs() <= 4.0 * f64::EPSILON * w.abs().max(1e-300));
                    assert!((c8p[j][lane] - wp).abs() <= 2.0 * f64::EPSILON * wp.max(1e-300));
                }
            }
        }
    }

    #[test]
    fn batched_axpy_and_add_match_scalar_bits() {
        let mut bits = Bits(99);
        let n = 37;
        let a4: Vec<[f64; 4]> = (0..n)
            .map(|_| core::array::from_fn(|_| bits.number(10)))
            .collect();
        let s0: Vec<[f64; 4]> = (0..n)
            .map(|_| core::array::from_fn(|_| bits.number(10)))
            .collect();
        let scale = [1.25, -2.5, 0.375, 4.125];

        let mut sb = s0.clone();
        let mut cb = vec![[0.0; 4]; n];
        add_sum2_batched_4(&mut sb, &mut cb, &a4);
        for lane in 0..4 {
            let mut ss: Vec<f64> = s0.iter().map(|v| v[lane]).collect();
            let mut cs = vec![0.0; n];
            let as_: Vec<f64> = a4.iter().map(|v| v[lane]).collect();
            add_slice_sum2(&mut ss, &mut cs, &as_);
            for i in 0..n {
                assert_eq!(sb[i][lane].to_bits(), ss[i].to_bits());
                assert_eq!(cb[i][lane].to_bits(), cs[i].to_bits());
            }
        }

        let mut sb = s0.clone();
        let mut cb = vec![[0.0; 4]; n];
        axpy_sum2_batched_4(&mut sb, &mut cb, &a4, scale);
        for lane in 0..4 {
            let mut ss: Vec<f64> = s0.iter().map(|v| v[lane]).collect();
            let mut cs = vec![0.0; n];
            let as_: Vec<f64> = a4.iter().map(|v| v[lane]).collect();
            add_scaled_sum2(&mut ss, &mut cs, &as_, scale[lane]);
            for i in 0..n {
                assert_eq!(sb[i][lane].to_bits(), ss[i].to_bits());
                assert_eq!(cb[i][lane].to_bits(), cs[i].to_bits());
            }
        }

        let a8: Vec<[f64; 8]> = (0..n)
            .map(|_| core::array::from_fn(|_| bits.number(10)))
            .collect();
        let s80: Vec<[f64; 8]> = (0..n)
            .map(|_| core::array::from_fn(|_| bits.number(10)))
            .collect();
        let scale8 = [1.25, -2.5, 0.375, 4.125, -0.5, 3.0, -7.25, 0.0625];
        let mut sb8 = s80.clone();
        let mut cb8 = vec![[0.0; 8]; n];
        axpy_sum2_batched_8(&mut sb8, &mut cb8, &a8, scale8);
        for lane in 0..8 {
            let mut ss: Vec<f64> = s80.iter().map(|v| v[lane]).collect();
            let mut cs = vec![0.0; n];
            let as_: Vec<f64> = a8.iter().map(|v| v[lane]).collect();
            add_scaled_sum2(&mut ss, &mut cs, &as_, scale8[lane]);
            for i in 0..n {
                assert_eq!(sb8[i][lane].to_bits(), ss[i].to_bits());
                assert_eq!(cb8[i][lane].to_bits(), cs[i].to_bits());
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn apply_tri_exact(
        uplo: TriUpLo,
        diag: TriDiag,
        trans: TriTrans,
        sign: TriSign,
        a_cm: &[f64],
        n: usize,
        lda: usize,
        ext_diag: Option<&[f64]>,
        x: &[f64],
    ) -> Vec<f64> {
        let mut b = vec![0.0; n];
        let off_sign = match sign {
            TriSign::Standard => 1.0,
            TriSign::SubtractionFree => -1.0,
        };
        for i in 0..n {
            let mut acc = ReproAcc::new();
            let d = match diag {
                TriDiag::Unit => 1.0,
                TriDiag::NonUnit => ext_diag.map_or(a_cm[i * lda + i], |ed| ed[i]),
            };
            acc.add_prod(d, x[i]);
            for (j, &xj) in x.iter().enumerate().take(n) {
                let (row, col) = match trans {
                    TriTrans::NoTrans => (i, j),
                    TriTrans::Trans => (j, i),
                };
                let active = match uplo {
                    TriUpLo::Lower => row > col,
                    TriUpLo::Upper => row < col,
                };
                if active {
                    acc.add_prod(off_sign * a_cm[col * lda + row], xj);
                }
            }
            b[i] = acc.finalize();
        }
        b
    }

    #[test]
    fn trsm_dot2_all_16_modes_exact_and_nrhs_invariant() {
        let mut bits = Bits(0x1357_9bdf_2468_ace0);
        let mut work = TrsmWork::new();

        for &(n, nrhs, pad_a, pad_b) in &[(1, 1, 0, 0), (9, 5, 2, 1), (17, 7, 3, 2), (73, 9, 4, 3)]
        {
            let lda = n + pad_a;
            let ldb = n + pad_b;
            let mut a_cm = vec![0.0_f64; n * lda];
            let mut ext_d = vec![0.0_f64; n];
            for j in 0..n {
                let mut col_sum = 0.0;
                for i in 0..n {
                    let v = bits.number(2).abs() * (0.25 / (n as f64));
                    a_cm[j * lda + i] = v;
                    if i != j {
                        col_sum += v;
                    }
                }
                let d = 1.5 + col_sum + bits.number(1).abs();
                a_cm[j * lda + j] = d;
                ext_d[j] = d + 0.5;
            }
            let x_true: Vec<f64> = (0..nrhs * ldb)
                .map(|_| bits.number(3).abs() + 0.25)
                .collect();

            for &uplo in &[TriUpLo::Lower, TriUpLo::Upper] {
                for &diag in &[TriDiag::NonUnit, TriDiag::Unit] {
                    for &trans in &[TriTrans::NoTrans, TriTrans::Trans] {
                        for &sign in &[TriSign::Standard, TriSign::SubtractionFree] {
                            for use_ext in [false, true] {
                                let ed = use_ext.then_some(ext_d.as_slice());
                                let mut b_cm = vec![0.0_f64; nrhs * ldb];
                                for r in 0..nrhs {
                                    let xr = &x_true[r * ldb..r * ldb + n];
                                    let br = apply_tri_exact(
                                        uplo, diag, trans, sign, &a_cm, n, lda, ed, xr,
                                    );
                                    b_cm[r * ldb..r * ldb + n].copy_from_slice(&br);
                                }
                                let b_orig = b_cm.clone();

                                trsm_dot2_colmajor_with_work(
                                    uplo, diag, trans, sign, &a_cm, n, lda, ed, &mut b_cm, nrhs,
                                    ldb, &mut work,
                                )
                                .unwrap();

                                for r in 0..nrhs {
                                    for i in 0..n {
                                        let got = b_cm[r * ldb + i];
                                        let want = x_true[r * ldb + i];
                                        let tol = 32.0 * f64::EPSILON * want.abs().max(1.0);
                                        assert!(
                                            (got - want).abs() <= tol,
                                            "n={n} nrhs={nrhs} {uplo:?} {diag:?} {trans:?} {sign:?} ext={use_ext} ({i},{r}): got={got} want={want}"
                                        );
                                    }

                                    // Bit-identity vs nrhs=1 solve on each column.
                                    let mut b1 = b_orig[r * ldb..r * ldb + n].to_vec();
                                    trsm_dot2_colmajor(
                                        uplo, diag, trans, sign, &a_cm, n, lda, ed, &mut b1, 1, n,
                                    )
                                    .unwrap();
                                    assert!(
                                        same_bits_slice(&b_cm[r * ldb..r * ldb + n], &b1),
                                        "nrhs invariance failed for {uplo:?} {diag:?} {trans:?} {sign:?} col={r}"
                                    );
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn trsm_dot2_batched_4_and_8_match_scalar_bits() {
        let mut bits = Bits(0xface_b00c_1234_5678);
        let mut work = TrsmWork::new();
        for &(n, nrhs) in &[(1usize, 1usize), (13, 3), (71, 2)] {
            let lda = n + 2;
            let ldb = n + 1;
            let mut a8 = vec![[0.0; 8]; n * lda];
            let mut ed8 = vec![[0.0; 8]; n];
            let mut b8_orig = vec![[0.0; 8]; nrhs * ldb];
            for j in 0..n {
                for i in 0..n {
                    for slot in &mut a8[j * lda + i] {
                        *slot = bits.number(2).abs() * (0.2 / n as f64);
                    }
                }
                for l in 0..8 {
                    let d = 2.0 + bits.number(1).abs();
                    a8[j * lda + j][l] = d;
                    ed8[j][l] = d + 1.0;
                }
            }
            for r in 0..nrhs {
                for i in 0..n {
                    for slot in &mut b8_orig[r * ldb + i] {
                        *slot = bits.number(3).abs() + 0.5;
                    }
                }
            }

            let a4: Vec<[f64; 4]> = a8.iter().map(|v| [v[0], v[1], v[2], v[3]]).collect();
            let ed4: Vec<[f64; 4]> = ed8.iter().map(|v| [v[0], v[1], v[2], v[3]]).collect();
            let b4_orig: Vec<[f64; 4]> = b8_orig.iter().map(|v| [v[0], v[1], v[2], v[3]]).collect();

            for &uplo in &[TriUpLo::Lower, TriUpLo::Upper] {
                for &diag in &[TriDiag::NonUnit, TriDiag::Unit] {
                    for &trans in &[TriTrans::NoTrans, TriTrans::Trans] {
                        for &sign in &[TriSign::Standard, TriSign::SubtractionFree] {
                            let mut b4 = b4_orig.clone();
                            trsm_dot2_batched_4_colmajor_with_work(
                                uplo,
                                diag,
                                trans,
                                sign,
                                &a4,
                                n,
                                lda,
                                Some(&ed4),
                                &mut b4,
                                nrhs,
                                ldb,
                                &mut work,
                            )
                            .unwrap();

                            let mut b8 = b8_orig.clone();
                            trsm_dot2_batched_8_colmajor_with_work(
                                uplo,
                                diag,
                                trans,
                                sign,
                                &a8,
                                n,
                                lda,
                                Some(&ed8),
                                &mut b8,
                                nrhs,
                                ldb,
                                &mut work,
                            )
                            .unwrap();

                            // Lanes 0..4 of 8-lane batch must match 4-lane batch bit-for-bit!
                            for idx in 0..b4.len() {
                                for l in 0..4 {
                                    assert_eq!(
                                        b4[idx][l].to_bits(),
                                        b8[idx][l].to_bits(),
                                        "4 vs 8 mismatch n={n} {uplo:?} {diag:?} {trans:?} {sign:?}"
                                    );
                                }
                            }

                            // And check NoTrans against scalar trsm_dot2_colmajor bit-for-bit!
                            if trans == TriTrans::NoTrans {
                                for l in 0..8 {
                                    let a_s: Vec<f64> = a8.iter().map(|v| v[l]).collect();
                                    let ed_s: Vec<f64> = ed8.iter().map(|v| v[l]).collect();
                                    let mut b_s: Vec<f64> = b8_orig.iter().map(|v| v[l]).collect();
                                    trsm_dot2_colmajor(
                                        uplo,
                                        diag,
                                        trans,
                                        sign,
                                        &a_s,
                                        n,
                                        lda,
                                        Some(&ed_s),
                                        &mut b_s,
                                        nrhs,
                                        ldb,
                                    )
                                    .unwrap();
                                    for r in 0..nrhs {
                                        for i in 0..n {
                                            assert_eq!(
                                                b8[r * ldb + i][l].to_bits(),
                                                b_s[r * ldb + i].to_bits(),
                                                "batch8 vs scalar NoTrans lane={l} ({i},{r})"
                                            );
                                        }
                                    }
                                }
                            } else {
                                // Check Trans residual accuracy against exact oracle.
                                for l in 0..8 {
                                    let a_s: Vec<f64> = a8.iter().map(|v| v[l]).collect();
                                    let ed_s: Vec<f64> = ed8.iter().map(|v| v[l]).collect();
                                    for r in 0..nrhs {
                                        let x_got: Vec<f64> =
                                            (0..n).map(|i| b8[r * ldb + i][l]).collect();
                                        let b_rec = apply_tri_exact(
                                            uplo,
                                            diag,
                                            trans,
                                            sign,
                                            &a_s,
                                            n,
                                            lda,
                                            Some(&ed_s),
                                            &x_got,
                                        );
                                        for i in 0..n {
                                            let want = b8_orig[r * ldb + i][l];
                                            let tol = 32.0 * f64::EPSILON * want.abs().max(1.0);
                                            assert!(
                                                (b_rec[i] - want).abs() <= tol,
                                                "batch8 Trans residual lane={l} ({i},{r})"
                                            );
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn trsm_dot2_reports_singular_pivots_and_bad_shapes() {
        let a = [1.0, 0.0, 0.0, 0.0];
        let mut b = [1.0, 2.0];
        assert_eq!(
            trsm_dot2_colmajor(
                TriUpLo::Lower,
                TriDiag::NonUnit,
                TriTrans::NoTrans,
                TriSign::Standard,
                &a,
                2,
                2,
                None,
                &mut b,
                1,
                2,
            ),
            Err(TrsmError::SingularPivot {
                row: 1,
                lane: 0,
                value: 0.0,
            })
        );

        let a4 = [[1.0; 4], [0.0; 4], [0.0; 4], [1.0, 1.0, f64::INFINITY, 1.0]];
        let mut b4 = [[1.0; 4]; 2];
        assert_eq!(
            trsm_dot2_batched_4_colmajor(
                TriUpLo::Upper,
                TriDiag::NonUnit,
                TriTrans::Trans,
                TriSign::SubtractionFree,
                &a4,
                2,
                2,
                None,
                &mut b4,
                1,
                2,
            ),
            Err(TrsmError::SingularPivot {
                row: 1,
                lane: 2,
                value: f64::INFINITY,
            })
        );

        let mut short_b = [0.0; 1];
        assert!(matches!(
            trsm_dot2_colmajor(
                TriUpLo::Lower,
                TriDiag::Unit,
                TriTrans::NoTrans,
                TriSign::Standard,
                &a,
                2,
                2,
                None,
                &mut short_b,
                1,
                2,
            ),
            Err(TrsmError::Shape(_))
        ));
    }

    #[test]
    fn trsm_dot2_survives_ill_conditioned_cancellation() {
        // Lower unit matrix [[1, 0, 0], [1e16, 1, 0], [-1e16, 1, 1]]
        // with x = [1.0, 2.0, 3.0] => b = [1.0, 1e16 + 2.0, -1e16 + 5.0]
        // Wait: 1e16 + 2.0 is exact in f64 (ulp(1e16) = 2.0), -1e16 + 5.0 is not; use 4.0!
        // x = [1.0, 4.0, 2.0], b = [1.0, 1e16 + 4.0, -1e16 + 6.0]
        // Wait: even better, L = [[1, 0, 0], [1e8, 1, 0], [-1e8, 1, 1]] with x = [1e8, 1.5, 2.25]
        // => b = [1e8, 1e16 + 1.5 (not exact)...] Let's use L_{2,0} = 1e8, L_{2,1} = -1e8, x = [1e8, 1e8, 3.25]!
        // Row 0: x0 = 1e8
        // Row 1: x1 = 1e8 (L_{1,0} = 0)
        // Row 2: 1e8 * x0 - 1e8 * x1 + x2 = 3.25 => b2 = 3.25!
        let a_cm = [
            1.0, 0.0, 1.0e8, // col 0
            0.0, 1.0, -1.0e8, // col 1
            0.0, 0.0, 1.0, // col 2
        ];
        let mut b = [1.0e8, 1.0e8, 3.25];
        trsm_dot2_colmajor(
            TriUpLo::Lower,
            TriDiag::Unit,
            TriTrans::NoTrans,
            TriSign::Standard,
            &a_cm,
            3,
            3,
            None,
            &mut b,
            1,
            3,
        )
        .unwrap();
        assert_eq!(b, [1.0e8, 1.0e8, 3.25]);
    }
}
