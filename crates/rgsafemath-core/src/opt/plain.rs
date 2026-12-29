// MIT License
// Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>

//! Optional plain SIMD norm and dot.
//!
//! Products accumulate with one rounding per add.
//! Each vector lane has a sum of its own, so the last bits of a result depend
//! on the vectors of the CPU. [`crate::dot2`], [`crate::repro_dot`] and
//! [`crate::blue_norm2`] give the same bits on every CPU.
//! A sum that is zero, tiny or not finite says that products can have left the
//! range of binary64. They are then computed again from scaled numbers.

use crate::lanes::packed::{Eight, Four, Job, dispatch};
use crate::siam::{ldexp_f64, sqrt_f64};

/// A sum of products over two slices of the same length.
#[derive(Clone, Copy)]
pub(super) struct Products<'a> {
    pub(super) x: &'a [f64],
    /// Nothing stands for `x`. Each number is then loaded once.
    pub(super) y: Option<&'a [f64]>,
    /// How many numbers before its use a cache line is asked for. Zero leaves that to the CPU.
    pub(super) ahead: usize,
}

impl Products<'_> {
    /// The sum with rounding errors. It is infinite or NaN if a product is.
    pub(super) fn sum(self) -> f64 {
        dispatch(self)
    }
}

impl Job for Products<'_> {
    type Out = f64;
    #[inline(always)]
    fn run<E: Eight>(self) -> f64 {
        let Self { x, y, ahead } = self;
        match (y, E::REGISTERS >= 32) {
            (None, true) => products::<E, 8, true>(x, x, ahead),
            (None, false) => products::<E, 4, true>(x, x, ahead),
            (Some(y), true) => products::<E, 8, false>(x, y, ahead),
            (Some(y), false) => products::<E, 4, false>(x, y, ahead),
        }
    }
}

/// `N` vectors of sums, so that each product waits for none of its predecessors. With `SQUARES`,
/// both slices are the same.
#[inline(always)]
fn products<E: Eight, const N: usize, const SQUARES: bool>(
    x: &[f64],
    y: &[f64],
    ahead: usize,
) -> f64 {
    let (many, _) = x.as_chunks::<8>().0.as_chunks::<N>();
    let (others, _) = y.as_chunks::<8>().0.as_chunks::<N>();
    let mut sums = [E::splat(0.0); N];
    for (x, y) in many.iter().zip(others) {
        let mut k = 0;
        while k < N {
            if ahead > 0 {
                prefetch(&x[k], ahead);
                if !SQUARES {
                    prefetch(&y[k], ahead);
                }
            }
            let a = E::load(&x[k]);
            let b = if SQUARES { a } else { E::load(&y[k]) };
            sums[k] = add_product(a, b, sums[k]);
            k += 1;
        }
    }
    // Each of the vectors that are left has a sum for itself.
    let done = 8 * N * many.len();
    let (x, y) = (&x[done..], &y[done..]);
    let mut k = 0;
    while k < N {
        if 8 * k < x.len() {
            let a = start::<E>(&x[8 * k..]);
            let b = if SQUARES { a } else { start(&y[8 * k..]) };
            sums[k] = add_product(a, b, sums[k]);
        }
        k += 1;
    }
    let mut step = 1;
    while step < N {
        let mut k = 0;
        while k < N {
            sums[k] = sums[k] + sums[k + step];
            k += 2 * step;
        }
        step *= 2;
    }
    total(sums[0])
}

/// Asks for the cache line that is `ahead` numbers after `from`.
#[inline(always)]
fn prefetch(from: &[f64; 8], ahead: usize) {
    #[cfg(target_arch = "x86_64")]
    // Safety: a prefetch does not fault, whatever its address is.
    unsafe {
        use core::arch::x86_64::{_MM_HINT_T0, _mm_prefetch};
        _mm_prefetch::<_MM_HINT_T0>(from.as_ptr().wrapping_add(ahead).cast());
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = (from, ahead);
}

/// `a * b + c`, rounded once if the CPU has an operation for that and twice if not.
#[inline(always)]
pub(super) fn add_product<E: Eight>(a: E, b: E, c: E) -> E {
    if E::Half::FUSED {
        a.fma(b, c)
    } else {
        a * b + c
    }
}

/// The first eight numbers, with zeros after the last one.
#[inline(always)]
pub(super) fn start<E: Eight>(from: &[f64]) -> E {
    match from.first_chunk() {
        Some(from) => E::load(from),
        // Safety: these are all numbers of the slice, and there are less than eight.
        None => unsafe { E::join(from.as_ptr(), from.len(), from.as_ptr(), 0) },
    }
}

/// The sum of all lanes.
#[inline(always)]
pub(super) fn total<E: Eight>(v: E) -> f64 {
    let [first, last] = v.halves();
    let [a, b, c, d] = (first + last).array();
    (a + c) + (b + d)
}

/// Whether a sum of products is as good as its rounding errors allow.
///
/// It is finite, so no product and no part of the sum has left the range. Underflow can have
/// cost each product half of the least positive number, `2^-1075`, which is far below the last
/// bit of this sum for any number of products.
#[inline(always)]
pub(super) fn is_safe(sum: f64) -> bool {
    /// `2^-800`
    const LEAST: f64 = f64::from_bits((1023 - 800) << 52);
    LEAST <= sum.abs() && sum.abs() < f64::INFINITY
}

/// The biased exponent, where a subnormal number counts as one and zero alone as zero.
#[inline(always)]
fn exponent(x: f64) -> u64 {
    let bits = x.to_bits() << 1;
    (bits >> 53).max(u64::from(bits != 0))
}

/// The largest exponent of a number, and the largest one of a product. Those of a product are the
/// two of its factors together, or zero if one factor is zero.
#[derive(Clone, Copy)]
struct Exponents<'a> {
    x: &'a [f64],
    y: &'a [f64],
}

impl Job for Exponents<'_> {
    type Out = [u64; 2];
    #[inline(always)]
    fn run<E: Eight>(self) -> [u64; 2] {
        // The compiler turns this into integer vectors of the CPU.
        let (mut number, mut product) = (0, 0);
        for (&a, &b) in self.x.iter().zip(self.y) {
            let (a, b) = (exponent(a), exponent(b));
            number = a.max(b).max(number);
            product = if a.min(b) == 0 { 0 } else { a + b }.max(product);
        }
        [number, product]
    }
}

/// A better sum of products where the plain one is not [safe](is_safe), and an exponent. The
/// result is `sum * 2^exponent`, and the exponent is even for a sum of squares.
#[cold]
#[inline(never)]
pub(super) fn scaled(x: &[f64], y: &[f64], plain: f64) -> (f64, i32) {
    let [number, product] = dispatch(Exponents { x, y });
    if number == 0x7ff {
        // Finite numbers do not count, and their products can overflow.
        let mut sum = 0.0;
        for (a, b) in x.iter().zip(y) {
            if !(a.is_finite() && b.is_finite()) {
                sum += a * b;
            }
        }
        return (sum, 0);
    }
    // The sum is small because the products cancel, or because each has a zero.
    const NORMAL: u64 = 2 * 1023 - 800;
    if plain.is_finite() && (product == 0 || product >= NORMAL) {
        return (plain, 0);
    }
    let mut sum = 0.0;
    for (&a, &b) in x.iter().zip(y) {
        let (i, j) = (exponent(a) as i32, exponent(b) as i32);
        let one = ldexp_f64(a, 1023 - i) * ldexp_f64(b, 1023 - j);
        sum += ldexp_f64(one, i + j - product as i32);
    }
    (sum, product as i32 - 2 * 1023)
}

/// A few products, one after the other. A constant length needs no loop.
#[inline(always)]
fn few(x: &[f64], y: &[f64]) -> f64 {
    let mut sum = 0.0;
    for (x, y) in x.iter().zip(y) {
        sum += x * y;
    }
    sum
}

/// Keeps the vector code out of the callers.
#[inline(never)]
fn many(products: Products) -> f64 {
    products.sum()
}

/// The plain sum of squares.
#[inline(always)]
pub(super) fn squares(x: &[f64]) -> f64 {
    match x {
        &[a, b, c] => few(&[a, b, c], &[a, b, c]),
        _ if x.len() < 8 => few(x, x),
        _ => many(Products {
            x,
            y: None,
            ahead: 0,
        }),
    }
}

/// The norm as `norm * 2^exponent`, where the number is neither huge nor tiny, from a plain sum
/// of squares.
#[inline(always)]
pub(super) fn norm_from(x: &[f64], sum: f64) -> (f64, i32) {
    if is_safe(sum) {
        return (sqrt_f64(sum), 0);
    }
    let (sum, exponent) = scaled(x, x, sum);
    (sqrt_f64(sum), exponent / 2)
}

/// The dot product from a plain sum of products.
#[inline(always)]
pub(super) fn dot_from(x: &[f64], y: &[f64], sum: f64) -> f64 {
    if is_safe(sum) {
        return sum;
    }
    let (sum, exponent) = scaled(x, y, sum);
    ldexp_f64(sum, exponent)
}

/// Optional Euclidean norm.
///
/// Squares accumulate without compensation. A square that leaves the range of
/// binary64 does no harm to the norm.
/// A `NaN` entry returns `NaN`.
/// An infinite entry returns positive infinity when every entry is free of `NaN`.
#[inline(always)]
#[must_use]
pub fn norm2_plain(x: &[f64]) -> f64 {
    match x {
        [] => 0.0,
        [a] => a.abs(),
        _ => {
            let (norm, exponent) = norm_from(x, squares(x));
            ldexp_f64(norm, exponent)
        }
    }
}

/// Optional dot product.
///
/// Products accumulate without compensation. A product that leaves the range of
/// binary64 does no harm to a sum inside of it.
/// A `NaN` entry returns `NaN`, and so does a product of infinity and zero.
///
/// # Panics
///
/// Panics when the slices have different lengths.
#[inline(always)]
#[must_use]
pub fn dot_plain_simd(x: &[f64], y: &[f64]) -> f64 {
    assert_eq!(x.len(), y.len(), "dot_plain_simd: slice lengths differ");
    let sum = match (x, y) {
        (&[a, b, c], &[d, e, f]) => few(&[a, b, c], &[d, e, f]),
        _ if x.len() < 8 => few(x, y),
        _ => many(Products {
            x,
            y: Some(y),
            ahead: 0,
        }),
    };
    dot_from(x, y, sum)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::exact_dot_f64;
    use crate::lanes::packed::testing::{Bits, on_every_isa};
    use crate::siam::frexp_exp;
    use alloc::vec;
    use alloc::vec::Vec;

    fn rel(a: f64, b: f64) -> f64 {
        if a.to_bits() == b.to_bits() {
            return 0.0;
        }
        let scale = a.abs().max(b.abs());
        if scale == 0.0 {
            return (a - b).abs();
        }
        (a - b).abs() / scale
    }

    #[test]
    fn every_product_counts_once() {
        let mut bits = Bits(7);
        // Sums of small integers have no rounding errors.
        let mut integers = || -> Vec<f64> {
            (0..400)
                .map(|_| (bits.next() % 2001) as f64 - 1000.0)
                .collect()
        };
        let (x, y) = (integers(), integers());
        for len in (0..=200).chain([255, 256, 257, 383]) {
            let (x, y) = (&x[400 - len..], &y[..len]);
            for (y, ahead) in [(None, 0), (Some(y), 0), (None, 32), (Some(y), 17)] {
                let want = few(x, y.unwrap_or(x));
                for (isa, got) in on_every_isa(Products { x, y, ahead }) {
                    assert_eq!(got, want, "{isa}, {len} numbers, {ahead} ahead");
                }
            }
        }
    }

    #[test]
    fn exponents_of_numbers_and_products() {
        let numbers = [
            (0.0, 0),
            (-0.0, 0),
            (f64::from_bits(1), 1),
            (-1e-310, 1),
            (f64::MIN_POSITIVE, 1),
            (1.5, 1023),
            (-2.0, 1024),
            (f64::MAX, 2046),
            (f64::NEG_INFINITY, 2047),
            (f64::NAN, 2047),
        ];
        for (a, i) in numbers {
            assert_eq!(exponent(a), i, "{a:e}");
            for (b, j) in numbers {
                let product = if i.min(j) == 0 { 0 } else { i + j };
                for len in 1..20 {
                    for at in 0..len {
                        let (mut x, mut y) = (vec![0.0; len], vec![-0.0; len]);
                        (x[at], y[at]) = (a, b);
                        for (isa, got) in on_every_isa(Exponents { x: &x, y: &y }) {
                            assert_eq!(got, [i.max(j), product], "{isa}, {a:e} and {b:e}");
                        }
                    }
                }
            }
        }
    }

    /// `m * 2^exponent` with `1 <= |m| < 2`.
    fn number(bits: &mut Bits, exponent: i32) -> f64 {
        ldexp_f64(bits.number(0), exponent)
    }

    #[test]
    fn a_product_of_a_huge_and_a_tiny_number_counts() {
        assert_eq!(dot_plain_simd(&[1e300, 1e-300], &[1e-300, 1e300]), 2.0);
        let mut bits = Bits(11);
        for len in 1..=40_usize {
            for size in [
                -1060_i32, -1000, -850, -801, -800, -799, -500, 0, 500, 1000, 1015,
            ] {
                for spread in [0, 40, 1000] {
                    let (mut x, mut y) = (Vec::new(), Vec::new());
                    for _ in 0..len {
                        // The factors have very different exponents, their products similar ones.
                        let most = (1020 - size.abs()).max(0);
                        let e = (bits.next() % 2001) as i32 - 1000;
                        let e = e.clamp(-most, most).clamp(-spread, spread);
                        x.push(number(&mut bits, size / 2 + e));
                        y.push(number(&mut bits, size - size / 2 - e));
                    }
                    let want = exact_dot_f64(&x, &y);
                    let abs = |x: &[f64]| -> Vec<f64> { x.iter().map(|x| x.abs()).collect() };
                    let error = exact_dot_f64(&abs(&x), &abs(&y)) * (len as f64 * f64::EPSILON);
                    let got = dot_plain_simd(&x, &y);
                    let least = 2.0 * f64::from_bits(1);
                    assert!(
                        (got - want).abs() <= error + least,
                        "{len} products of 2^{size}: {got:e}, exact {want:e}"
                    );
                }
            }
        }
    }

    #[test]
    fn a_norm_has_no_error_from_huge_or_tiny_squares() {
        let mut bits = Bits(13);
        for len in 1..=40_usize {
            for size in [
                -1074, -1060, -1022, -600, -511, -401, -400, -399, 0, 511, 512, 1015,
            ] {
                for spread in [0, 3, 100] {
                    let x: Vec<f64> = (0..len)
                        .map(|_| {
                            let e = size - (bits.next() % (spread + 1)) as i32;
                            number(&mut bits, e)
                        })
                        .collect();
                    let (got, want) = (norm2_plain(&x), crate::blue_norm2(&x));
                    let error = want * ((len + 2) as f64 * f64::EPSILON) + f64::from_bits(1);
                    assert!(
                        (got - want).abs() <= error,
                        "{len} squares of 2^{size}: {got:e}, not {want:e}"
                    );
                }
            }
        }
    }

    #[test]
    fn entries_that_are_not_finite_decide() {
        const INF: f64 = f64::INFINITY;
        // The product of the finite numbers overflows, and the sum is infinite still.
        assert_eq!(dot_plain_simd(&[INF, 1e200], &[1.0, -1e200]), INF);
        assert_eq!(dot_plain_simd(&[1e200, INF], &[1e200, -1.0]), -INF);
        for len in 1..=20 {
            for at in 0..len {
                let (mut x, mut y) = (vec![1e200; len], vec![-1e200; len]);
                x[at] = -INF;
                assert_eq!(norm2_plain(&x), INF, "{len}, {at}");
                assert_eq!(dot_plain_simd(&x, &y), INF, "{len}, {at}");
                y[at] = 0.0;
                assert!(dot_plain_simd(&x, &y).is_nan(), "{len}, {at}");
                (x[at], y[at]) = (f64::NAN, INF);
                assert!(norm2_plain(&x).is_nan(), "{len}, {at}");
                assert!(dot_plain_simd(&x, &y).is_nan(), "{len}, {at}");
                if len > 1 {
                    (x[at], y[at]) = (INF, 1.0);
                    (x[(at + 1) % len], y[(at + 1) % len]) = (INF, -1.0);
                    assert!(dot_plain_simd(&x, &y).is_nan(), "{len}, {at}");
                }
            }
        }
    }

    #[test]
    fn frexp_matches_the_binary_window() {
        assert_eq!(frexp_exp(1.0), 1);
        assert_eq!(frexp_exp(0.5), 0);
        assert_eq!(frexp_exp(2.0_f64.powi(-511)), -510);
        assert_eq!(frexp_exp(f64::from_bits(1)), -1073);
    }

    #[test]
    fn plain_norm_covers_exact_extremes_and_nonfinite() {
        assert_eq!(norm2_plain(&[]), 0.0);
        assert_eq!(norm2_plain(&[0.0, -0.0]), 0.0);
        assert_eq!(norm2_plain(&[3.0, -4.0]), 5.0);
        assert_eq!(norm2_plain(&[2.0_f64.powi(-1000)]), 2.0_f64.powi(-1000));
        assert_eq!(norm2_plain(&[f64::from_bits(1)]), f64::from_bits(1));
        let huge = norm2_plain(&[3.0e307, 4.0e307]);
        assert!(rel(huge, 5.0e307) < 1e-15, "{huge}");
        let tiny = norm2_plain(&[3.0e-200, -4.0e-200]);
        assert!(rel(tiny, 5.0e-200) < 1e-15, "{tiny}");
        assert!(norm2_plain(&[1.0, f64::NAN]).is_nan());
        assert!(norm2_plain(&[f64::INFINITY, f64::NAN]).is_nan());
        assert_eq!(norm2_plain(&[1.0, f64::NEG_INFINITY]), f64::INFINITY);
    }

    #[test]
    fn plain_dot_covers_scaling_and_nonfinite_products() {
        assert_eq!(dot_plain_simd(&[], &[]), 0.0);
        assert_eq!(dot_plain_simd(&[1.0, 2.0, 3.0], &[4.0, 5.0, 6.0]), 32.0);
        assert_eq!(dot_plain_simd(&[0.0, -0.0], &[1.0e200, -1.0e200]), 0.0);
        let cancel = dot_plain_simd(&[1.0e200, 1.0e200], &[1.0e200, -1.0e200]);
        assert_eq!(cancel, 0.0);
        let tiny = dot_plain_simd(&[1.0e-200], &[2.0e-200]);
        assert!(rel(tiny, 2.0e-400) < 1e-15 || tiny == 2.0e-400, "{tiny}");
        assert!(dot_plain_simd(&[f64::INFINITY], &[0.0]).is_nan());
        assert!(dot_plain_simd(&[f64::NAN], &[1.0]).is_nan());
        assert!(dot_plain_simd(&[f64::NAN, 1.0], &[1.0, 1.0]).is_nan());
        assert!(dot_plain_simd(&[f64::NAN, 0.0], &[1.0, 1.0]).is_nan());
        assert_eq!(
            dot_plain_simd(&[f64::INFINITY, 1.0], &[2.0, 3.0]),
            f64::INFINITY
        );
    }

    #[test]
    fn moderate_vectors_stay_near_the_certified_kernels() {
        let mut x = vec![0.0; 1000];
        let mut y = vec![0.0; 1000];
        let mut state = 0x1234_5678_u64;
        for (i, (a, b)) in x.iter_mut().zip(y.iter_mut()).enumerate() {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
            let u = (state >> 11) as f64 / (1u64 << 53) as f64;
            *a = (u - 0.5) * (1.0 + (i % 7) as f64);
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
            let v = (state >> 11) as f64 / (1u64 << 53) as f64;
            *b = (v - 0.5) * 0.5;
        }
        let n_ref = crate::blue_norm2(&x);
        let d_ref = crate::dot2(&x, &y);
        assert!(rel(norm2_plain(&x), n_ref) < 1e-12);
        assert!(rel(dot_plain_simd(&x, &y), d_ref) < 1e-9);
        let mut wide = vec![0.25; 30];
        wide[7] = -0.5;
        wide[29] = 0.125;
        assert!(rel(norm2_plain(&wide), crate::blue_norm2(&wide)) < 1e-12);
    }

    #[test]
    fn short_lengths_match_exact_values() {
        assert_eq!(norm2_plain(&[5.0]), 5.0);
        assert_eq!(norm2_plain(&[-5.0]), 5.0);
        assert_eq!(norm2_plain(&[3.0, 4.0, 12.0]), 13.0);
        assert_eq!(dot_plain_simd(&[1.0], &[2.0]), 2.0);
        assert_eq!(dot_plain_simd(&[1.0, 0.0, -1.0], &[1.0, 4.0, 1.0]), 0.0);
        let ones = vec![1.0; 64];
        assert_eq!(norm2_plain(&ones), 8.0);
        assert_eq!(dot_plain_simd(&ones, &ones), 64.0);
    }
}
