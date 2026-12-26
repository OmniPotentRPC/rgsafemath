// MIT License
// Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>

//! The plain level 1 kernels against oracles that share no code with them.
//!
//! Vectors of small integers make every partial sum exact, so any order of the additions
//! gives the integer result. Vectors of arbitrary doubles are held to the documented
//! rounding bound against a sum in twice the working precision. The updates `axpy` and
//! `scal` round each number on its own, so their bits are compared with single operations.

use rgsafemath_core::dense::{
    asum, asum_raw, axpy, axpy_raw, dot, dot_raw, nrm2, nrm2_raw, scal, scal_raw, sum, sum_raw,
};

/// The value between the elements of a vector with a step above 1.
const GUARD: f64 = -1234.5;

struct SplitMix64(u64);

impl SplitMix64 {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    /// An integer in `[-7, 7]`.
    fn small(&mut self) -> i64 {
        (self.next() % 15) as i64 - 7
    }

    /// A double of either sign with a significand in `[1, 2)` and a binary exponent in
    /// `[-spread, spread]`.
    fn wide(&mut self, spread: i32) -> f64 {
        let bits = self.next();
        let significand = 1.0 + (bits >> 12) as f64 * f64::EPSILON;
        let exponent = (self.next() % (2 * spread as u64 + 1)) as i32 - spread;
        let sign = if bits & 1 == 0 { 1.0 } else { -1.0 };
        sign * significand * 2f64.powi(exponent)
    }
}

/// Every length up to 200, so every tail runs, and lengths around powers of two.
fn lengths() -> impl Iterator<Item = usize> {
    (0..=200).chain([255, 256, 257, 1000, 1023, 1024, 1025, 4099])
}

/// `values` at a step of `inc` inside a buffer of `fill`, and the index of element 0.
fn spread(values: &[f64], inc: isize, fill: f64) -> (Vec<f64>, usize) {
    let step = inc.unsigned_abs();
    let len = values.len().saturating_sub(1) * step + 1;
    let mut data = vec![fill; len];
    let first = if inc < 0 { len - 1 } else { 0 };
    for (i, &value) in values.iter().enumerate() {
        data[(first as isize + i as isize * inc) as usize] = value;
    }
    (data, first)
}

/// `a * b` as a double and the error of its rounding.
fn two_prod(a: f64, b: f64) -> (f64, f64) {
    let p = a * b;
    (p, a.mul_add(b, -p))
}

/// `a + b` as a double and the error of its rounding.
fn two_sum(a: f64, b: f64) -> (f64, f64) {
    let s = a + b;
    let t = s - a;
    (s, (a - (s - t)) + (b - t))
}

/// A sum of products in twice the working precision.
#[derive(Clone, Copy, Default)]
struct Wide {
    hi: f64,
    lo: f64,
}

impl Wide {
    fn add_product(&mut self, a: f64, b: f64) {
        let (p, e) = two_prod(a, b);
        let (s, r) = two_sum(self.hi, p);
        self.hi = s;
        self.lo += r + e;
    }

    /// The distance of `value` from this sum.
    fn distance(&self, value: f64) -> f64 {
        ((value - self.hi) - self.lo).abs()
    }
}

#[test]
fn integer_sums_are_exact() {
    let mut rng = SplitMix64(0x1e7e_0001);
    for n in lengths() {
        let x: Vec<i64> = (0..n).map(|_| rng.small()).collect();
        let y: Vec<i64> = (0..n).map(|_| rng.small()).collect();
        let xf: Vec<f64> = x.iter().map(|&v| v as f64).collect();
        let yf: Vec<f64> = y.iter().map(|&v| v as f64).collect();
        let want_dot = x.iter().zip(&y).map(|(a, b)| a * b).sum::<i64>() as f64;
        let want_sum = x.iter().sum::<i64>() as f64;
        let want_asum = x.iter().map(|v| v.abs()).sum::<i64>() as f64;
        assert!(dot(&xf, &yf) == want_dot, "dot at n = {n}");
        assert!(sum(&xf) == want_sum, "sum at n = {n}");
        assert!(asum(&xf) == want_asum, "asum at n = {n}");
        for (incx, incy) in [(1, 1), (2, 1), (1, 3), (-1, 1), (-2, -3), (3, -1)] {
            let (xs, x0) = spread(&xf, incx, f64::NAN);
            let (ys, y0) = spread(&yf, incy, f64::NAN);
            // SAFETY: `spread` placed element `i` of each vector at its step from element 0.
            let (got_dot, got_sum, got_asum) = unsafe {
                (
                    dot_raw(n, xs.as_ptr().add(x0), incx, ys.as_ptr().add(y0), incy),
                    sum_raw(n, xs.as_ptr().add(x0), incx),
                    asum_raw(n, xs.as_ptr().add(x0), incx),
                )
            };
            assert!(
                got_dot == want_dot,
                "dot_raw at n = {n}, steps {incx} and {incy}"
            );
            assert!(got_sum == want_sum, "sum_raw at n = {n}, step {incx}");
            assert!(got_asum == want_asum, "asum_raw at n = {n}, step {incx}");
        }
    }
}

#[test]
fn rounding_stays_inside_the_bound() {
    const U: f64 = f64::EPSILON / 2.0;
    let mut rng = SplitMix64(0x1e7e_0002);
    for n in lengths().filter(|&n| n > 0) {
        let x: Vec<f64> = (0..n).map(|_| rng.wide(30)).collect();
        let y: Vec<f64> = (0..n).map(|_| rng.wide(30)).collect();
        let gamma = n as f64 * U / (1.0 - n as f64 * U);
        let mut products = Wide::default();
        let mut numbers = Wide::default();
        let mut sizes = Wide::default();
        let (mut product_size, mut number_size) = (0.0, 0.0);
        for (&a, &b) in x.iter().zip(&y) {
            products.add_product(a, b);
            numbers.add_product(a, 1.0);
            sizes.add_product(a.abs(), 1.0);
            product_size += (a * b).abs();
            number_size += a.abs();
        }
        let product_bound = gamma * product_size * (1.0 + 1e-9);
        let number_bound = gamma * number_size * (1.0 + 1e-9);
        assert!(
            products.distance(dot(&x, &y)) <= product_bound,
            "dot at n = {n}"
        );
        assert!(numbers.distance(sum(&x)) <= number_bound, "sum at n = {n}");
        assert!(sizes.distance(asum(&x)) <= number_bound, "asum at n = {n}");
        for (incx, incy) in [(2, 1), (-1, 2), (-3, -1)] {
            let (xs, x0) = spread(&x, incx, f64::NAN);
            let (ys, y0) = spread(&y, incy, f64::NAN);
            // SAFETY: `spread` placed element `i` of each vector at its step from element 0.
            let (got_dot, got_sum, got_asum) = unsafe {
                (
                    dot_raw(n, xs.as_ptr().add(x0), incx, ys.as_ptr().add(y0), incy),
                    sum_raw(n, xs.as_ptr().add(x0), incx),
                    asum_raw(n, xs.as_ptr().add(x0), incx),
                )
            };
            // A product outside a fused multiply-add rounds once more.
            assert!(
                products.distance(got_dot) <= product_bound + U * product_size,
                "dot_raw at n = {n}, steps {incx} and {incy}"
            );
            assert!(
                numbers.distance(got_sum) <= number_bound,
                "sum_raw at n = {n}"
            );
            assert!(
                sizes.distance(got_asum) <= number_bound,
                "asum_raw at n = {n}"
            );
        }
    }
}

#[test]
fn the_bits_do_not_depend_on_the_address() {
    let mut rng = SplitMix64(0x1e7e_0003);
    for n in [1, 5, 8, 9, 31, 64, 100, 257, 1000] {
        let x: Vec<f64> = (0..n).map(|_| rng.wide(12)).collect();
        let y: Vec<f64> = (0..n).map(|_| rng.wide(12)).collect();
        let want = (dot(&x, &y), sum(&x), asum(&x));
        let mut want_axpy = y.clone();
        axpy(0.37, &x, &mut want_axpy);
        let mut want_scal = x.clone();
        scal(-1.9, &mut want_scal);
        for offset in 1..=9 {
            // Copies that start `offset` numbers into their buffers.
            let mut xs = vec![0.0; offset];
            xs.extend_from_slice(&x);
            let mut ys = vec![0.0; (offset * 3) % 8];
            let y_at = ys.len();
            ys.extend_from_slice(&y);
            let (xv, yv) = (&xs[offset..], &ys[y_at..]);
            let got = (dot(xv, yv), sum(xv), asum(xv));
            assert!(
                got.0.to_bits() == want.0.to_bits()
                    && got.1.to_bits() == want.1.to_bits()
                    && got.2.to_bits() == want.2.to_bits(),
                "n = {n}: a sum changes with an offset of {offset}"
            );
            let mut updated = ys[y_at..].to_vec();
            axpy(0.37, xv, &mut updated);
            assert!(
                updated
                    .iter()
                    .zip(&want_axpy)
                    .all(|(a, b)| a.to_bits() == b.to_bits()),
                "n = {n}: axpy changes with an offset of {offset}"
            );
            scal(-1.9, &mut xs[offset..]);
            assert!(
                xs[offset..]
                    .iter()
                    .zip(&want_scal)
                    .all(|(a, b)| a.to_bits() == b.to_bits()),
                "n = {n}: scal changes with an offset of {offset}"
            );
        }
    }
}

#[test]
fn axpy_rounds_each_update_on_its_own() {
    let mut rng = SplitMix64(0x1e7e_0004);
    for n in lengths() {
        let x: Vec<f64> = (0..n).map(|_| rng.wide(8)).collect();
        let before: Vec<f64> = (0..n).map(|_| rng.wide(8)).collect();
        let alpha = rng.wide(4);
        let mut y = before.clone();
        axpy(alpha, &x, &mut y);
        // One rounding for each update with fused multiply-adds, two without.
        let fused = (0..n).all(|i| y[i].to_bits() == alpha.mul_add(x[i], before[i]).to_bits());
        let split = (0..n).all(|i| y[i].to_bits() == (before[i] + alpha * x[i]).to_bits());
        assert!(
            fused || split,
            "axpy at n = {n} is neither fused nor split throughout"
        );

        for (incx, incy) in [(1, 1), (2, 1), (1, 3), (-1, 2), (-2, -1)] {
            let (xs, x0) = spread(&x, incx, f64::NAN);
            let (mut ys, y0) = spread(&before, incy, GUARD);
            // SAFETY: `spread` placed element `i` of each vector at its step from element 0.
            unsafe {
                axpy_raw(
                    n,
                    alpha,
                    xs.as_ptr().add(x0),
                    incx,
                    ys.as_mut_ptr().add(y0),
                    incy,
                );
            }
            let (want, _) = if incx == 1 && incy == 1 {
                spread(&y, incy, GUARD)
            } else {
                let updated: Vec<f64> = (0..n).map(|i| before[i] + alpha * x[i]).collect();
                spread(&updated, incy, GUARD)
            };
            assert!(
                ys.iter()
                    .zip(&want)
                    .all(|(a, b)| a.to_bits() == b.to_bits()),
                "axpy_raw at n = {n}, steps {incx} and {incy}"
            );
        }
    }
}

#[test]
fn axpy_with_a_zero_factor_reads_and_writes_nothing() {
    let x = vec![f64::NAN; 50];
    let mut y = vec![2.5; 50];
    axpy(0.0, &x, &mut y);
    assert!(y.iter().all(|&v| v == 2.5));
    // SAFETY: both vectors hold 50 numbers.
    unsafe { axpy_raw(50, 0.0, x.as_ptr(), 1, y.as_mut_ptr(), 1) };
    assert!(y.iter().all(|&v| v == 2.5));
}

#[test]
fn scal_multiplies_every_number() {
    let mut rng = SplitMix64(0x1e7e_0005);
    for n in lengths() {
        let before: Vec<f64> = (0..n).map(|_| rng.wide(8)).collect();
        let alpha = rng.wide(4);
        let mut x = before.clone();
        scal(alpha, &mut x);
        assert!(
            (0..n).all(|i| x[i].to_bits() == (alpha * before[i]).to_bits()),
            "scal at n = {n}"
        );
        for inc in [2, 3, -1, -2] {
            let (mut xs, x0) = spread(&before, inc, GUARD);
            // SAFETY: `spread` placed element `i` at its step from element 0.
            unsafe { scal_raw(n, alpha, xs.as_mut_ptr().add(x0), inc) };
            let (want, _) = spread(&x, inc, GUARD);
            assert!(
                xs.iter()
                    .zip(&want)
                    .all(|(a, b)| a.to_bits() == b.to_bits()),
                "scal_raw at n = {n}, step {inc}"
            );
        }
    }
    // A zero factor still multiplies, so an infinity becomes a NaN.
    let mut x = [1.0, f64::INFINITY, -3.0];
    scal(0.0, &mut x);
    assert!(x[0] == 0.0 && x[1].is_nan() && x[2] == 0.0);
}

#[test]
fn a_sum_of_zeros_is_a_positive_zero() {
    let none: [f64; 0] = [];
    assert_eq!(sum(&none).to_bits(), 0);
    assert_eq!(asum(&none).to_bits(), 0);
    assert_eq!(dot(&none, &none).to_bits(), 0);
    for n in [1, 3, 8, 9, 40, 100] {
        let zeros = vec![-0.0; n];
        let ones = vec![1.0; n];
        assert_eq!(sum(&zeros).to_bits(), 0, "sum at n = {n}");
        assert_eq!(asum(&zeros).to_bits(), 0, "asum at n = {n}");
        assert_eq!(dot(&zeros, &ones).to_bits(), 0, "dot at n = {n}");
        // SAFETY: both vectors hold `n` numbers.
        let (got_dot, got_sum, got_asum) = unsafe {
            (
                dot_raw(n, zeros.as_ptr(), 1, ones.as_ptr(), 1),
                sum_raw(n, zeros.as_ptr(), 1),
                asum_raw(n, zeros.as_ptr(), 1),
            )
        };
        assert_eq!(got_dot.to_bits(), 0, "dot_raw at n = {n}");
        assert_eq!(got_sum.to_bits(), 0, "sum_raw at n = {n}");
        assert_eq!(got_asum.to_bits(), 0, "asum_raw at n = {n}");
    }
}

#[test]
fn a_nan_and_an_infinity_reach_the_result() {
    for n in [1, 7, 8, 9, 100, 1000] {
        for at in [0, n / 2, n - 1] {
            let mut x = vec![1.0; n];
            x[at] = f64::NAN;
            assert!(sum(&x).is_nan(), "sum at n = {n}");
            assert!(asum(&x).is_nan(), "asum at n = {n}");
            assert!(dot(&x, &x).is_nan(), "dot at n = {n}");
            x[at] = f64::NEG_INFINITY;
            assert!(sum(&x) == f64::NEG_INFINITY, "sum at n = {n}");
            assert!(asum(&x) == f64::INFINITY, "asum at n = {n}");
            assert!(dot(&x, &x) == f64::INFINITY, "dot at n = {n}");
        }
    }
}

#[test]
fn nrm2_is_the_guarded_norm() {
    assert!(nrm2(&[]) == 0.0);
    assert!(nrm2(&[3.0, 4.0]) == 5.0);
    // The squares overflow and the norm does not.
    let large = nrm2(&[1e200, 1e200]);
    assert!((large - 2f64.sqrt() * 1e200).abs() <= 4.0 * f64::EPSILON * large);
    // The squares underflow and the norm does not.
    let small = nrm2(&[1e-200, 1e-200]);
    assert!((small - 2f64.sqrt() * 1e-200).abs() <= 4.0 * f64::EPSILON * small);
}

#[test]
fn integer_norms_are_exact() {
    // `q * q` numbers of magnitude `v` have the norm `q * v`, and zeros leave it alone. The
    // numbers around the vector would change the sum of squares if a kernel read them.
    let mut rng = SplitMix64(0x1e7e_0006);
    for n in lengths() {
        let q = (0..=n).take_while(|&q| q * q <= n).count() - 1;
        for v in [1.0, 3.0, 1024.0] {
            let mut x = vec![0.0; n];
            for entry in x.iter_mut().take(q * q) {
                *entry = if rng.next() & 1 == 0 { v } else { -v };
            }
            if n > 0 {
                x.rotate_left(rng.next() as usize % n);
            }
            let mut buffer = vec![GUARD; n + 16];
            let at = 1 + rng.next() as usize % 8;
            buffer[at..at + n].copy_from_slice(&x);
            assert!(
                nrm2(&buffer[at..at + n]) == q as f64 * v,
                "nrm2 at n = {n} with {} numbers of magnitude {v}",
                q * q
            );
        }
    }
}

#[test]
fn norms_stay_inside_the_bound() {
    const U: f64 = f64::EPSILON / 2.0;
    let mut rng = SplitMix64(0x1e7e_0007);
    for n in lengths() {
        for spread_bits in [0, 8, 40] {
            let x: Vec<f64> = (0..n).map(|_| rng.wide(spread_bits)).collect();
            let mut squares = Wide::default();
            for &v in &x {
                squares.add_product(v, v);
            }
            // A norm off by a relative `e` has a square off by `2 e`. The sum of squares is
            // off by at most `n u` and the square root by `u`.
            let norm = nrm2(&x);
            let (square, low) = two_prod(norm, norm);
            let off = (((square - squares.hi) - squares.lo) + low).abs();
            assert!(
                off <= (n as f64 + 5.0) * U * squares.hi,
                "nrm2 at n = {n} with exponents within {spread_bits}"
            );
        }
    }
}

#[test]
fn a_norm_keeps_its_bound_at_the_edges_of_the_range() {
    const U: f64 = f64::EPSILON / 2.0;
    let mut rng = SplitMix64(0x1e7e_0008);
    // The squares straddle `2^-900`, where the plain pass hands over, and `2^1024`, where
    // they overflow. A power of two brings the numbers to the middle of the range without
    // a rounding, so the scaled vector gives the oracle.
    for exponent in [-454, -452, -451, -450, -449, -448, -446, 508, 510, 511, 512] {
        let scale = 2f64.powi(exponent);
        for n in [1, 2, 3, 7, 8, 9, 40, 64, 65, 200, 1025] {
            let unit: Vec<f64> = (0..n).map(|_| rng.wide(1)).collect();
            let x: Vec<f64> = unit.iter().map(|&v| v * scale).collect();
            let mut squares = Wide::default();
            for &v in &unit {
                squares.add_product(v, v);
            }
            let norm = nrm2(&x) / scale;
            let (square, low) = two_prod(norm, norm);
            let off = (((square - squares.hi) - squares.lo) + low).abs();
            assert!(
                off <= (n as f64 + 5.0) * U * squares.hi,
                "nrm2 at n = {n} with numbers near 2^{exponent}"
            );
        }
    }
}

#[test]
fn a_norm_does_not_depend_on_the_address() {
    let mut rng = SplitMix64(0x1e7e_0009);
    for n in [1, 5, 8, 9, 31, 64, 100, 257, 1000] {
        let x: Vec<f64> = (0..n).map(|_| rng.wide(12)).collect();
        let want = nrm2(&x);
        for offset in 1..=9 {
            let mut xs = vec![0.0; offset];
            xs.extend_from_slice(&x);
            assert!(
                nrm2(&xs[offset..]).to_bits() == want.to_bits(),
                "n = {n}: the norm changes with an offset of {offset}"
            );
        }
    }
}

#[test]
fn a_norm_carries_a_nan_and_an_infinity() {
    for n in [1, 3, 8, 9, 70] {
        for at in [0, n / 2, n - 1] {
            let mut x = vec![1.5; n];
            x[at] = f64::NAN;
            assert!(nrm2(&x).is_nan(), "a NaN at {at} of {n}");
            x[at] = f64::NEG_INFINITY;
            assert!(nrm2(&x) == f64::INFINITY, "an infinity at {at} of {n}");
        }
    }
}

#[test]
#[should_panic(expected = "dense::dot: the lengths differ")]
fn dot_refuses_unequal_lengths() {
    dot(&[1.0, 2.0], &[1.0]);
}

#[test]
#[should_panic(expected = "dense::axpy: the lengths differ")]
fn axpy_refuses_unequal_lengths() {
    axpy(1.0, &[1.0, 2.0], &mut [1.0]);
}

/// Whether the library takes its AVX-512 kernels in this build and on this CPU.
fn has_avx512() -> bool {
    #[cfg(all(feature = "std", target_arch = "x86_64"))]
    {
        std::is_x86_feature_detected!("avx512f")
    }
    #[cfg(not(all(feature = "std", target_arch = "x86_64")))]
    {
        false
    }
}

/// The distance of `norm * norm` from the sum of squares `squares`.
fn square_distance(norm: f64, squares: &Wide) -> f64 {
    let (square, low) = two_prod(norm, norm);
    (((square - squares.hi) - squares.lo) + low).abs()
}

/// What a norm with a relative error of at most `units * u` allows its square to be off
/// by, for the sum of squares `squares`.
fn square_bound(units: f64, squares: &Wide) -> f64 {
    const U: f64 = f64::EPSILON / 2.0;
    let relative = units * U;
    (2.0 * relative + relative * relative) * squares.hi * (1.0 + 1e-6)
}

/// The sum of the squares of `x` in twice the working precision.
fn squares_of(x: &[f64]) -> Wide {
    let mut squares = Wide::default();
    for &v in x {
        squares.add_product(v, v);
    }
    squares
}

/// `nrm2_raw` on a copy of `x` at a step of `inc`, with NaN between the elements.
fn norm_at(x: &[f64], inc: isize) -> f64 {
    let (xs, x0) = spread(x, inc, f64::NAN);
    // SAFETY: `spread` placed element `i` at its step from element 0.
    unsafe { nrm2_raw(x.len(), xs.as_ptr().add(x0), inc) }
}

#[test]
fn a_dot_product_of_vanishing_negative_products_is_a_positive_zero() {
    // Each product is a negative number below the smallest double, which a fused
    // multiply-add onto `+0` rounds to `-0`.
    for n in [1, 7, 8, 9, 16, 56, 63, 64, 65, 72, 80, 128, 136, 200] {
        let x = vec![-1e-200; n];
        let y = vec![1e-200; n];
        assert_eq!(dot(&x, &y).to_bits(), 0, "dot at n = {n}");
        for (incx, incy) in [(1, 1), (2, 2), (-1, 3)] {
            let (xs, x0) = spread(&x, incx, f64::NAN);
            let (ys, y0) = spread(&y, incy, f64::NAN);
            // SAFETY: `spread` placed element `i` of each vector at its step from element 0.
            let got = unsafe { dot_raw(n, xs.as_ptr().add(x0), incx, ys.as_ptr().add(y0), incy) };
            assert_eq!(
                got.to_bits(),
                0,
                "dot_raw at n = {n}, steps {incx} and {incy}"
            );
        }
    }
}

#[test]
fn axpy_rounds_once_where_the_kernel_fuses() {
    let fused = has_avx512();
    let mut rng = SplitMix64(0x1e7e_0101);
    for n in lengths() {
        let x: Vec<f64> = (0..n).map(|_| rng.wide(8)).collect();
        let before: Vec<f64> = (0..n).map(|_| rng.wide(8)).collect();
        let alpha = rng.wide(4);
        let mut y = before.clone();
        axpy(alpha, &x, &mut y);
        for i in 0..n {
            let want = if fused {
                alpha.mul_add(x[i], before[i])
            } else {
                before[i] + alpha * x[i]
            };
            assert!(
                y[i].to_bits() == want.to_bits(),
                "axpy at n = {n}: element {i} is {:e}, one rounding {} gives {want:e}",
                y[i],
                if fused {
                    "of the sum"
                } else {
                    "of each operation"
                }
            );
        }
    }
}

#[test]
fn a_zero_step_reads_one_number_again() {
    let mut rng = SplitMix64(0x1e7e_0102);
    // Squares, so that the norm of `n` threes is an integer.
    for n in [1, 4, 9, 16, 64, 100, 256, 400] {
        let y: Vec<f64> = (0..n).map(|_| rng.small() as f64).collect();
        let total: f64 = y.iter().sum();
        let count = n as f64;
        // Element 0 is the one number that a step of 0 reaches.
        let x = [3.0, f64::NAN];
        let negative = [-3.0, f64::NAN];
        // SAFETY: element 0 of `x` and of `negative` and the `n` numbers of `y` are readable.
        let (left, right, both, plain, magnitudes, norm) = unsafe {
            (
                dot_raw(n, x.as_ptr(), 0, y.as_ptr(), 1),
                dot_raw(n, y.as_ptr(), 1, x.as_ptr(), 0),
                dot_raw(n, x.as_ptr(), 0, negative.as_ptr(), 0),
                sum_raw(n, negative.as_ptr(), 0),
                asum_raw(n, negative.as_ptr(), 0),
                nrm2_raw(n, negative.as_ptr(), 0),
            )
        };
        assert!(left == 3.0 * total, "dot_raw with steps 0 and 1 at n = {n}");
        assert!(
            right == 3.0 * total,
            "dot_raw with steps 1 and 0 at n = {n}"
        );
        assert!(
            both == -9.0 * count,
            "dot_raw with steps 0 and 0 at n = {n}"
        );
        assert!(plain == -3.0 * count, "sum_raw with a step of 0 at n = {n}");
        assert!(
            magnitudes == 3.0 * count,
            "asum_raw with a step of 0 at n = {n}"
        );
        assert!(
            norm == 3.0 * count.sqrt(),
            "nrm2_raw with a step of 0 at n = {n}"
        );

        // `y[i] <- y[i] + 2 * x[0]`, and then one number that takes every update in turn.
        let mut updated = y.clone();
        let mut one = [5.0, GUARD];
        // SAFETY: as above, and `updated` and element 0 of `one` are writable.
        unsafe {
            axpy_raw(n, 2.0, x.as_ptr(), 0, updated.as_mut_ptr(), 1);
            axpy_raw(n, 2.0, y.as_ptr(), 1, one.as_mut_ptr(), 0);
        }
        assert!(
            updated.iter().zip(&y).all(|(got, old)| *got == old + 6.0),
            "axpy_raw with steps 0 and 1 at n = {n}"
        );
        assert!(
            one[0] == 5.0 + 2.0 * total && one[1].to_bits() == GUARD.to_bits(),
            "axpy_raw with steps 1 and 0 at n = {n}"
        );

        // One number takes the factor `n` times.
        let mut scaled = [3.0, GUARD];
        // SAFETY: element 0 of `scaled` is writable.
        unsafe { scal_raw(n, 2.0, scaled.as_mut_ptr(), 0) };
        assert!(
            scaled[0] == 3.0 * 2f64.powi(n as i32) && scaled[1].to_bits() == GUARD.to_bits(),
            "scal_raw with a step of 0 at n = {n}"
        );
    }
}

#[test]
fn axpy_takes_one_vector_as_both_operands() {
    let mut rng = SplitMix64(0x1e7e_0103);
    for n in [1, 7, 8, 9, 31, 32, 33, 100] {
        let before: Vec<f64> = (0..n).map(|_| rng.small() as f64).collect();
        let mut v = before.clone();
        let both = v.as_mut_ptr();
        // SAFETY: `x` and `y` are the same `n` numbers in the same order, which the routine
        // allows.
        unsafe { axpy_raw(n, 2.0, both, 1, both, 1) };
        assert!(
            v.iter().zip(&before).all(|(got, old)| *got == 3.0 * old),
            "axpy_raw onto its own vector at n = {n}"
        );
        for inc in [2, -3] {
            let (mut vs, v0) = spread(&before, inc, GUARD);
            // SAFETY: as above, at a step of `inc`.
            unsafe {
                let both = vs.as_mut_ptr().add(v0);
                axpy_raw(n, 2.0, both, inc, both, inc);
            }
            let tripled: Vec<f64> = before.iter().map(|old| 3.0 * old).collect();
            let (want, _) = spread(&tripled, inc, GUARD);
            assert!(
                vs.iter()
                    .zip(&want)
                    .all(|(a, b)| a.to_bits() == b.to_bits()),
                "axpy_raw onto its own vector at n = {n}, step {inc}"
            );
        }
    }
}

#[test]
fn a_norm_of_vanishing_squares_keeps_its_bound() {
    const U: f64 = f64::EPSILON / 2.0;
    let mut rng = SplitMix64(0x1e7e_0104);
    // The squares of these numbers lie below the normal numbers or vanish, so their plain
    // sum has lost bits or is zero. A power of two brings the numbers to the middle of the
    // range without a rounding, so the scaled vector gives the oracle.
    for exponent in [-520, -530, -537, -538, -600, -1000] {
        let scale = 2f64.powi(exponent);
        for n in [1, 2, 3, 7, 8, 9, 40, 64, 65, 200, 300, 1025] {
            let unit: Vec<f64> = (0..n).map(|_| rng.wide(1)).collect();
            let x: Vec<f64> = unit.iter().map(|&v| v * scale).collect();
            let squares = squares_of(&unit);
            let norm = nrm2(&x) / scale;
            assert!(
                square_distance(norm, &squares) <= (n as f64 + 5.0) * U * squares.hi,
                "nrm2 at n = {n} with numbers near 2^{exponent}: {norm:e} against the root of \
                 {:e}",
                squares.hi
            );
            for inc in [2, -1] {
                let stepped = norm_at(&x, inc) / scale;
                assert!(
                    square_distance(stepped, &squares)
                        <= square_bound((n / 16 + 4) as f64, &squares),
                    "nrm2_raw at n = {n}, step {inc}, with numbers near 2^{exponent}: \
                     {stepped:e} against the root of {:e}",
                    squares.hi
                );
            }
        }
    }
}

#[test]
fn a_norm_in_range_keeps_the_documented_bound() {
    let fast = has_avx512();
    let mut rng = SplitMix64(0x1e7e_0105);
    for n in lengths() {
        for spread_bits in [0, 8, 40] {
            let x: Vec<f64> = (0..n).map(|_| rng.wide(spread_bits)).collect();
            let squares = squares_of(&x);
            // The one pass of the AVX-512 kernel promises `(n / 128 + 6) u`. The guarded
            // norm of the other kernels adds the squares one after the other.
            let units = if fast {
                (n / 128 + 6) as f64
            } else {
                (n as f64 + 5.0) / 2.0
            };
            let norm = nrm2(&x);
            assert!(
                square_distance(norm, &squares) <= square_bound(units, &squares),
                "nrm2 at n = {n} with exponents within {spread_bits}: {norm:e} against the \
                 root of {:e}",
                squares.hi
            );
            let units = if fast {
                (n / 128 + 6) as f64
            } else {
                (n / 512 + 19) as f64
            };
            for inc in [2, 3, -1, -2] {
                let stepped = norm_at(&x, inc);
                assert!(
                    square_distance(stepped, &squares) <= square_bound(units, &squares),
                    "nrm2_raw at n = {n}, step {inc}, with exponents within {spread_bits}: \
                     {stepped:e} against the root of {:e}",
                    squares.hi
                );
            }
        }
    }
}

#[test]
fn a_norm_at_a_step_keeps_its_bound_at_the_edges_of_the_range() {
    let fast = has_avx512();
    let mut rng = SplitMix64(0x1e7e_0106);
    // The squares straddle `2^-900`, where the plain pass hands over, and `2^1024`, where
    // they overflow. Either pass may take a vector there, so the larger bound holds.
    for exponent in [
        -600, -537, -454, -452, -451, -450, -449, -448, -446, 508, 510, 511, 512, 600,
    ] {
        let scale = 2f64.powi(exponent);
        for n in [1, 2, 3, 7, 8, 9, 40, 64, 65, 200, 257, 600, 1025] {
            let unit: Vec<f64> = (0..n).map(|_| rng.wide(1)).collect();
            let x: Vec<f64> = unit.iter().map(|&v| v * scale).collect();
            let squares = squares_of(&unit);
            let plain = if fast { n / 128 + 6 } else { n / 512 + 19 };
            let units = plain.max(n / 16 + 4) as f64;
            for inc in [2, 3, -1] {
                let stepped = norm_at(&x, inc) / scale;
                assert!(
                    square_distance(stepped, &squares) <= square_bound(units, &squares),
                    "nrm2_raw at n = {n}, step {inc}, with numbers near 2^{exponent}: \
                     {stepped:e} against the root of {:e}",
                    squares.hi
                );
            }
        }
    }
}

#[test]
fn integer_norms_at_a_step_are_exact() {
    let mut rng = SplitMix64(0x1e7e_0107);
    for n in lengths() {
        let q = (0..=n).take_while(|&q| q * q <= n).count() - 1;
        for v in [1.0, 3.0, 1024.0] {
            let mut x = vec![0.0; n];
            for entry in x.iter_mut().take(q * q) {
                *entry = if rng.next() & 1 == 0 { v } else { -v };
            }
            if n > 0 {
                x.rotate_left(rng.next() as usize % n);
            }
            for inc in [2, 3, -1, -2] {
                assert!(
                    norm_at(&x, inc) == q as f64 * v,
                    "nrm2_raw at n = {n}, step {inc}, with {} numbers of magnitude {v}",
                    q * q
                );
            }
        }
    }
    // SAFETY: no number is read.
    let none = unsafe { nrm2_raw(0, core::ptr::NonNull::<f64>::dangling().as_ptr(), 2) };
    assert_eq!(none.to_bits(), 0);
}

#[test]
fn a_norm_at_a_step_carries_a_nan_past_an_infinity() {
    // Runs of 256 numbers add up on their own, so the two special values lie in one run
    // and in different runs.
    for n in [1, 2, 9, 256, 257, 300, 600] {
        for inc in [1, 2, 3, -1, -2] {
            for (nan_at, infinity_at) in [(0, n - 1), (n - 1, 0), (n / 2, n / 3)] {
                let mut x = vec![1.5; n];
                x[infinity_at] = f64::NEG_INFINITY;
                assert!(
                    norm_at(&x, inc) == f64::INFINITY,
                    "an infinity at {infinity_at} of {n}, step {inc}"
                );
                x[nan_at] = f64::NAN;
                assert!(
                    norm_at(&x, inc).is_nan(),
                    "a NaN at {nan_at} and an infinity at {infinity_at} of {n}, step {inc}"
                );
            }
            let zeros = vec![-0.0; n];
            assert_eq!(
                norm_at(&zeros, inc).to_bits(),
                0,
                "zeros at n = {n}, step {inc}"
            );
        }
    }
}
