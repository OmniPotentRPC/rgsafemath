// MIT License
// Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>

//! The symmetric rank-k update under every tuning of the matrix product.
//!
//! The update writes one triangle of `C` through the tiles of the product. Small blocks
//! put a block boundary, a pass over the columns of `A` and a square on the diagonal at
//! every place of a small matrix, so the orders here meet each of them. Operands of small
//! integers make every partial sum exact, so any order of the additions gives the integer
//! result. Operands of arbitrary doubles are held to the documented rounding bound against
//! a sum in twice the working precision. Around every operand a buffer holds NaN. The other
//! triangle of `C` and the numbers around the matrix hold a guard value that has to
//! survive.

#![allow(clippy::too_many_arguments)]

use rgsafemath_core::dense::{GemmTuning, Op, Uplo, syrk_raw_with};

/// The value outside the triangle of a result.
const GUARD: f64 = -1234.5;

const OPS: [Op; 2] = [Op::NoTrans, Op::Trans];
const TRIANGLES: [Uplo; 2] = [Uplo::Upper, Uplo::Lower];

/// The default blocks, four sets of small packed blocks, and operands where they lie.
///
/// The small blocks differ in which of the three block sizes is the smallest, and they
/// take the assembly tile in turn.
const TUNINGS: [GemmTuning; 8] = [
    GemmTuning::DEFAULT,
    GemmTuning {
        kc: 3,
        mc: 24,
        nc: 8,
        unpacked: 0,
        asm: true,
        avx512: true,
    },
    GemmTuning {
        kc: 5,
        mc: 48,
        nc: 16,
        unpacked: 0,
        asm: false,
        avx512: true,
    },
    GemmTuning {
        kc: 4,
        mc: 24,
        nc: 24,
        unpacked: 0,
        asm: true,
        avx512: true,
    },
    GemmTuning {
        kc: 7,
        mc: 72,
        nc: 8,
        unpacked: 0,
        asm: false,
        avx512: true,
    },
    GemmTuning {
        kc: 256,
        mc: 288,
        nc: 4096,
        unpacked: usize::MAX,
        asm: false,
        avx512: true,
    },
    GemmTuning {
        kc: 5,
        mc: 24,
        nc: 8,
        unpacked: 0,
        asm: true,
        avx512: false,
    },
    GemmTuning {
        kc: 256,
        mc: 288,
        nc: 4096,
        unpacked: usize::MAX,
        asm: true,
        avx512: false,
    },
];

/// Pairs of `alpha` and `beta`: an `alpha` of 1 and of -1, which the passes over the
/// columns of `A` apply themselves, and other values with a `beta` that is zero, one and
/// neither.
const SCALES: [(i64, i64); 8] = [
    (1, 0),
    (1, 1),
    (-1, 0),
    (-1, 2),
    (3, 0),
    (2, 1),
    (-2, 3),
    (3, -1),
];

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

/// A column-major matrix inside a larger buffer, with its leading dimension. `pad` numbers
/// lie before it, after it and under every column, and all of them hold `guard`.
fn stored(
    rows: usize,
    cols: usize,
    pad: usize,
    guard: f64,
    mut entry: impl FnMut(usize, usize) -> f64,
) -> (Vec<f64>, usize) {
    let ld = rows.max(1) + pad;
    let mut data = vec![guard; 2 * pad + ld * cols.max(1)];
    for j in 0..cols {
        for i in 0..rows {
            data[pad + i + j * ld] = entry(i, j);
        }
    }
    (data, ld)
}

/// The rows of column `j` of an order `n` matrix that lie in the triangle.
fn rows_of(uplo: Uplo, n: usize, j: usize) -> std::ops::Range<usize> {
    match uplo {
        Uplo::Upper => 0..j + 1,
        Uplo::Lower => j..n,
    }
}

/// Runs `syrk_raw_with` on copies of the operands with `pad` more than the row count as
/// each leading dimension. `a_at` gives `op(A)` and `c_at` the old triangle. Returns the
/// triangle of the result by rows, with the guard outside it.
fn run(
    tuning: &GemmTuning,
    uplo: Uplo,
    op: Op,
    n: usize,
    k: usize,
    alpha: f64,
    a_at: impl Fn(usize, usize) -> f64,
    beta: f64,
    c_at: impl Fn(usize, usize) -> f64,
    pad: usize,
) -> Vec<f64> {
    let (a, lda) = match op {
        Op::NoTrans => stored(n, k, pad, f64::NAN, &a_at),
        Op::Trans => stored(k, n, pad, f64::NAN, |p, i| a_at(i, p)),
    };
    let inside = |i: usize, j: usize| rows_of(uplo, n, j).contains(&i);
    let (mut c, ldc) = stored(n, n, pad, GUARD, |i, j| {
        if inside(i, j) { c_at(i, j) } else { GUARD }
    });
    // SAFETY: `stored` sized both buffers for these shapes and leading dimensions.
    unsafe {
        syrk_raw_with(
            tuning,
            uplo,
            op,
            n,
            k,
            alpha,
            a.as_ptr().add(pad),
            lda,
            beta,
            c.as_mut_ptr().add(pad),
            ldc,
        );
    }
    let clean = c.iter().enumerate().all(|(at, value)| {
        let in_triangle = at >= pad && {
            let rel = at - pad;
            rel % ldc < n && rel / ldc < n && inside(rel % ldc, rel / ldc)
        };
        in_triangle || value.to_bits() == GUARD.to_bits()
    });
    assert!(
        clean,
        "syrk {uplo:?} {op:?} {n}x{k} {tuning:?}: a number outside the triangle changed"
    );
    let mut result = vec![GUARD; n * n];
    for j in 0..n {
        for i in rows_of(uplo, n, j) {
            result[i * n + j] = c[pad + i + j * ldc];
        }
    }
    result
}

#[test]
fn integer_updates_are_exact_under_every_tuning() {
    let orders = [
        1, 2, 3, 5, 7, 8, 9, 13, 16, 17, 23, 24, 25, 31, 33, 40, 47, 48, 49, 57, 64, 65, 73, 97,
    ];
    let depths = [1, 2, 6, 11, 16];
    let mut rng = SplitMix64(0x9e3a_0101);
    let mut round = 0;
    for n in orders {
        for k in depths {
            // `op(A)` by rows and the symmetric `C` by rows.
            let a: Vec<i64> = (0..n * k).map(|_| rng.small()).collect();
            let c: Vec<i64> = (0..n * n).map(|_| rng.small()).collect();
            let old = |i: usize, j: usize| c[i.min(j) * n + i.max(j)];
            for tuning in &TUNINGS {
                for uplo in TRIANGLES {
                    for op in OPS {
                        // Two pairs of scalars for each shape, so that every pair meets
                        // every tuning, triangle and operation within a few shapes.
                        for turn in 0..2 {
                            let (alpha, beta) = SCALES[(round + 3 * turn) % SCALES.len()];
                            let pad = round % 3;
                            let got = run(
                                tuning,
                                uplo,
                                op,
                                n,
                                k,
                                alpha as f64,
                                |i, p| a[i * k + p] as f64,
                                beta as f64,
                                |i, j| old(i, j) as f64,
                                pad,
                            );
                            for j in 0..n {
                                for i in rows_of(uplo, n, j) {
                                    let sum: i64 =
                                        (0..k).map(|p| a[i * k + p] * a[j * k + p]).sum();
                                    let want = (beta * old(i, j) + alpha * sum) as f64;
                                    let value = got[i * n + j];
                                    // With `beta == 0` a zero is a positive zero.
                                    let exact = if beta == 0 {
                                        value.to_bits() == want.to_bits()
                                    } else {
                                        value == want
                                    };
                                    assert!(
                                        exact,
                                        "syrk {uplo:?} {op:?} {n}x{k} alpha {alpha} beta {beta} \
                                         {tuning:?}: entry ({i}, {j}) is {value}, the integer \
                                         update is {want}"
                                    );
                                }
                            }
                        }
                        round += 1;
                    }
                }
            }
        }
    }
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

    /// The distance of `value` from `alpha` times this sum plus `beta * old`.
    fn distance(&self, alpha: f64, beta: f64, old: f64, value: f64) -> f64 {
        let (scaled, scaled_err) = two_prod(alpha, self.hi);
        let (kept, kept_err) = two_prod(beta, old);
        let (hi, hi_err) = two_sum(scaled, kept);
        let lo = hi_err + scaled_err + kept_err + alpha * self.lo;
        ((value - hi) - lo).abs()
    }
}

#[test]
fn rounding_stays_inside_the_bound_under_every_tuning() {
    const U: f64 = f64::EPSILON / 2.0;
    let scales = [(1.0, 0.0), (0.3, 1.0), (-1.7, 0.6), (2.5, 0.0), (-1.0, 1.0)];
    let mut rng = SplitMix64(0x9e3a_0102);
    let mut round = 0;
    for (n, k) in [(1, 1), (9, 5), (33, 20), (61, 13), (97, 40)] {
        let a: Vec<f64> = (0..n * k).map(|_| rng.wide(20)).collect();
        let c: Vec<f64> = (0..n * n).map(|_| rng.wide(20)).collect();
        let old = |i: usize, j: usize| c[i.min(j) * n + i.max(j)];
        let gamma = (k + 2) as f64 * U / (1.0 - (k + 2) as f64 * U);
        for tuning in &TUNINGS {
            for uplo in TRIANGLES {
                for op in OPS {
                    let (alpha, beta): (f64, f64) = scales[round % scales.len()];
                    round += 1;
                    let got = run(
                        tuning,
                        uplo,
                        op,
                        n,
                        k,
                        alpha,
                        |i, p| a[i * k + p],
                        beta,
                        old,
                        1,
                    );
                    for j in 0..n {
                        for i in rows_of(uplo, n, j) {
                            let mut sum = Wide::default();
                            let mut size = 0.0;
                            for p in 0..k {
                                sum.add_product(a[i * k + p], a[j * k + p]);
                                size += (a[i * k + p] * a[j * k + p]).abs();
                            }
                            let size = alpha.abs() * size + (beta * old(i, j)).abs();
                            let value = got[i * n + j];
                            let error = sum.distance(alpha, beta, old(i, j), value);
                            assert!(
                                error <= gamma * size * (1.0 + 1e-9),
                                "syrk {uplo:?} {op:?} {n}x{k} alpha {alpha} beta {beta} \
                                 {tuning:?}: entry ({i}, {j}) is {value:e}, off by {error:e}, \
                                 the bound is {:e}",
                                gamma * size
                            );
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn an_infinite_alpha_multiplies_the_finished_sum_of_every_pass() {
    // Only the first column of `op(A)` holds numbers other than zero, so every later pass
    // over the columns adds a sum of zero. The finished sum of every entry is 1.
    let entry = |_: usize, p: usize| if p == 0 { 1.0 } else { 0.0 };
    for (n, k) in [(1, 2), (5, 7), (26, 11), (50, 19)] {
        for tuning in &TUNINGS {
            for uplo in TRIANGLES {
                for op in OPS {
                    for (beta, old) in [(0.0, f64::NAN), (1.0, 2.0), (-0.5, 2.0)] {
                        let got = run(
                            tuning,
                            uplo,
                            op,
                            n,
                            k,
                            f64::INFINITY,
                            entry,
                            beta,
                            |_, _| old,
                            1,
                        );
                        for j in 0..n {
                            for i in rows_of(uplo, n, j) {
                                let value = got[i * n + j];
                                assert!(
                                    value == f64::INFINITY,
                                    "syrk {uplo:?} {op:?} {n}x{k} beta {beta} {tuning:?}: entry \
                                     ({i}, {j}) is {value:e} for an infinite alpha"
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
fn a_large_alpha_multiplies_a_sum_that_cancels_between_passes() {
    // The first and the last column of `op(A)` hold `2^250` in every row, with a minus
    // sign in the last column of every odd row. The two products of an even and an odd
    // row cancel, and those of two rows of one kind add up to `2^501`. `alpha` times one
    // product overflows, so a pass that multiplied its own sum by `alpha` would leave an
    // infinity for the next pass to cancel.
    let alpha = 2f64.powi(600);
    let large = 2f64.powi(250);
    for (n, k) in [(2, 2), (5, 7), (26, 11), (50, 19)] {
        let entry = |i: usize, p: usize| {
            if p == 0 {
                large
            } else if p == k - 1 {
                if i.is_multiple_of(2) { large } else { -large }
            } else {
                0.0
            }
        };
        for tuning in &TUNINGS {
            for uplo in TRIANGLES {
                for op in OPS {
                    for (beta, old) in [(0.0, f64::NAN), (1.0, 3.0), (2.0, 3.0)] {
                        let got = run(tuning, uplo, op, n, k, alpha, entry, beta, |_, _| old, 1);
                        for j in 0..n {
                            for i in rows_of(uplo, n, j) {
                                let want = if (i + j).is_multiple_of(2) {
                                    f64::INFINITY
                                } else if beta == 0.0 {
                                    0.0
                                } else {
                                    beta * old
                                };
                                let value = got[i * n + j];
                                assert!(
                                    value.to_bits() == want.to_bits(),
                                    "syrk {uplo:?} {op:?} {n}x{k} beta {beta} {tuning:?}: entry \
                                     ({i}, {j}) is {value:e}, alpha times the finished sum \
                                     gives {want:e}"
                                );
                            }
                        }
                    }
                }
            }
        }
    }
}
