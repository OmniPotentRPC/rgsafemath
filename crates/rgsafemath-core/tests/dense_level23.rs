// MIT License
// Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>

//! The plain matrix-vector product and the plain symmetric rank-k update against oracles
//! that share no code with them.
//!
//! Operands of small integers make every partial sum exact, so any order of the additions
//! gives the integer result. Operands of arbitrary doubles are held to the documented
//! rounding bound against a sum in twice the working precision. Around every operand a
//! buffer holds NaN, and around every result a guard value that has to survive.

#![allow(clippy::too_many_arguments)]

use rgsafemath_core::dense::{GemvTuning, gemv_raw_with};
use rgsafemath_core::dense::{Op, Uplo, gemv, gemv_raw, syrk, syrk_raw};

/// The value around a result.
const GUARD: f64 = -1234.5;

const OPS: [Op; 2] = [Op::NoTrans, Op::Trans];
const TRIANGLES: [Uplo; 2] = [Uplo::Upper, Uplo::Lower];

/// Pairs of `alpha` and `beta`.
const SCALES: [(i64, i64); 6] = [(1, 0), (1, 1), (-2, 3), (3, -1), (1, 2), (-1, 0)];

/// Pairs of the steps of `x` and of `y`.
const STEPS: [(isize, isize); 6] = [(1, 1), (2, 1), (1, 3), (-1, 1), (1, -2), (-3, -2)];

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

/// The elements of a vector that `spread` laid out, and whether every other number of its
/// buffer still holds `fill`.
fn gathered(data: &[f64], first: usize, inc: isize, n: usize, fill: f64) -> (Vec<f64>, bool) {
    let at = |i: usize| (first as isize + i as isize * inc) as usize;
    let values: Vec<f64> = (0..n).map(|i| data[at(i)]).collect();
    let used: Vec<usize> = (0..n).map(at).collect();
    let clean = data
        .iter()
        .enumerate()
        .all(|(index, value)| used.contains(&index) || value.to_bits() == fill.to_bits());
    (values, clean)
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

/// Runs `gemv_raw` on copies of the operands at the given steps and with `pad` more than
/// the row count as the leading dimension, and returns `y`.
fn run_gemv(
    op: Op,
    m: usize,
    n: usize,
    alpha: f64,
    a_at: impl Fn(usize, usize) -> f64,
    x: &[f64],
    beta: f64,
    y: &[f64],
    steps: (isize, isize),
    pad: usize,
) -> Vec<f64> {
    let (a, lda) = stored(m, n, pad, f64::NAN, a_at);
    let (xs, x0) = spread(x, steps.0, f64::NAN);
    let (mut ys, y0) = spread(y, steps.1, GUARD);
    // SAFETY: `stored` and `spread` sized the buffers for this shape and these steps.
    unsafe {
        gemv_raw(
            op,
            m,
            n,
            alpha,
            a.as_ptr().add(pad),
            lda,
            xs.as_ptr().add(x0),
            steps.0,
            beta,
            ys.as_mut_ptr().add(y0),
            steps.1,
        );
    }
    let (values, clean) = gathered(&ys, y0, steps.1, y.len(), GUARD);
    assert!(
        clean,
        "gemv {op:?} {m}x{n} steps {steps:?}: a number between those of y changed"
    );
    values
}

#[test]
fn integer_matrix_vector_products_are_exact() {
    let rows = [1, 2, 7, 8, 9, 23, 24, 25, 63, 64, 65, 100, 130];
    let cols = [1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 33];
    let mut rng = SplitMix64(0x9e3a_0001);
    let mut round = 0;
    for m in rows {
        for n in cols {
            let a: Vec<i64> = (0..m * n).map(|_| rng.small()).collect();
            for op in OPS {
                let (len_x, len_y) = match op {
                    Op::NoTrans => (n, m),
                    Op::Trans => (m, n),
                };
                let x: Vec<i64> = (0..len_x).map(|_| rng.small()).collect();
                let y: Vec<i64> = (0..len_y).map(|_| rng.small()).collect();
                let (alpha, beta) = SCALES[round % SCALES.len()];
                let steps = STEPS[round % STEPS.len()];
                let pad = round % 3;
                round += 1;
                let want: Vec<f64> = (0..len_y)
                    .map(|t| {
                        let sum: i64 = (0..len_x)
                            .map(|s| match op {
                                Op::NoTrans => a[t + s * m] * x[s],
                                Op::Trans => a[s + t * m] * x[s],
                            })
                            .sum();
                        (beta * y[t] + alpha * sum) as f64
                    })
                    .collect();
                let xf: Vec<f64> = x.iter().map(|&v| v as f64).collect();
                let yf: Vec<f64> = y.iter().map(|&v| v as f64).collect();
                let got = run_gemv(
                    op,
                    m,
                    n,
                    alpha as f64,
                    |i, j| a[i + j * m] as f64,
                    &xf,
                    beta as f64,
                    &yf,
                    steps,
                    pad,
                );
                assert!(
                    got == want,
                    "gemv {op:?} {m}x{n} alpha {alpha} beta {beta} steps {steps:?} pad {pad}"
                );
            }
        }
    }
}

#[test]
fn matrix_vector_rounding_stays_inside_the_bound() {
    const U: f64 = f64::EPSILON / 2.0;
    let shapes = [
        (1, 1),
        (3, 5),
        (9, 4),
        (24, 31),
        (63, 70),
        (64, 9),
        (70, 65),
        (200, 40),
    ];
    let scales = [(1.0, 0.0), (0.3, 1.0), (-1.7, 0.6)];
    let mut rng = SplitMix64(0x9e3a_0002);
    let mut round = 0;
    for (m, n) in shapes {
        let a: Vec<f64> = (0..m * n).map(|_| rng.wide(20)).collect();
        for op in OPS {
            let (len_x, len_y) = match op {
                Op::NoTrans => (n, m),
                Op::Trans => (m, n),
            };
            let x: Vec<f64> = (0..len_x).map(|_| rng.wide(20)).collect();
            let y: Vec<f64> = (0..len_y).map(|_| rng.wide(20)).collect();
            let (alpha, beta): (f64, f64) = scales[round % scales.len()];
            let gamma = (len_x + 2) as f64 * U / (1.0 - (len_x + 2) as f64 * U);
            round += 1;
            for steps in STEPS {
                let got = run_gemv(op, m, n, alpha, |i, j| a[i + j * m], &x, beta, &y, steps, 1);
                for t in 0..len_y {
                    let mut sum = Wide::default();
                    let mut size = 0.0;
                    for s in 0..len_x {
                        let entry = match op {
                            Op::NoTrans => a[t + s * m],
                            Op::Trans => a[s + t * m],
                        };
                        sum.add_product(entry, x[s]);
                        size += (entry * x[s]).abs();
                    }
                    let size = alpha.abs() * size + (beta * y[t]).abs();
                    let error = sum.distance(alpha, beta, y[t], got[t]);
                    assert!(
                        error <= gamma * size * (1.0 + 1e-9),
                        "gemv {op:?} {m}x{n} steps {steps:?}: element {t} is {:e}, off by \
                         {error:e}, the bound is {:e}",
                        got[t],
                        gamma * size
                    );
                }
            }
        }
    }
}

#[test]
fn a_matrix_vector_product_does_not_depend_on_steps_or_addresses() {
    let mut rng = SplitMix64(0x9e3a_0003);
    for (m, n) in [(5, 7), (24, 33), (63, 20), (64, 20), (130, 17)] {
        let a: Vec<f64> = (0..m * n).map(|_| rng.wide(10)).collect();
        for op in OPS {
            let (len_x, len_y) = match op {
                Op::NoTrans => (n, m),
                Op::Trans => (m, n),
            };
            let x: Vec<f64> = (0..len_x).map(|_| rng.wide(10)).collect();
            let y: Vec<f64> = (0..len_y).map(|_| rng.wide(10)).collect();
            let run =
                |steps, pad| run_gemv(op, m, n, 0.7, |i, j| a[i + j * m], &x, -1.3, &y, steps, pad);
            let want: Vec<u64> = run((1, 1), 0).iter().map(|v| v.to_bits()).collect();
            for steps in STEPS {
                for pad in 0..=8 {
                    let got: Vec<u64> = run(steps, pad).iter().map(|v| v.to_bits()).collect();
                    assert!(
                        got == want,
                        "gemv {op:?} {m}x{n}: the bits change at steps {steps:?} with an offset \
                         and a leading dimension of {pad} more"
                    );
                }
            }
        }
    }
}

#[test]
fn a_matrix_vector_product_reads_only_what_it_needs() {
    let mut rng = SplitMix64(0x9e3a_0004);
    for (m, n) in [(5, 7), (70, 9), (9, 70)] {
        let a: Vec<i64> = (0..m * n).map(|_| rng.small()).collect();
        for op in OPS {
            let (len_x, len_y) = match op {
                Op::NoTrans => (n, m),
                Op::Trans => (m, n),
            };
            let x: Vec<f64> = (0..len_x).map(|_| rng.small() as f64).collect();
            let y: Vec<f64> = (0..len_y).map(|_| rng.small() as f64).collect();
            for steps in STEPS {
                // With `beta == 0` an old `y` of NaN does not reach the result.
                let nans = vec![f64::NAN; len_y];
                let fresh = run_gemv(
                    op,
                    m,
                    n,
                    2.0,
                    |i, j| a[i + j * m] as f64,
                    &x,
                    0.0,
                    &y,
                    steps,
                    1,
                );
                let over = run_gemv(
                    op,
                    m,
                    n,
                    2.0,
                    |i, j| a[i + j * m] as f64,
                    &x,
                    0.0,
                    &nans,
                    steps,
                    1,
                );
                assert!(
                    fresh == over,
                    "gemv {op:?} {m}x{n}: an old y of NaN reaches the result"
                );
                // With `alpha == 0` an `A` and an `x` of NaN do not reach the result.
                let lost = vec![f64::NAN; len_x];
                let kept = run_gemv(op, m, n, 0.0, |_, _| f64::NAN, &lost, 3.0, &y, steps, 1);
                let want: Vec<f64> = y.iter().map(|v| 3.0 * v).collect();
                assert!(
                    kept == want,
                    "gemv {op:?} {m}x{n}: alpha 0 reads an operand"
                );
                let zeroed = run_gemv(op, m, n, 0.0, |_, _| f64::NAN, &lost, 0.0, &nans, steps, 1);
                assert!(
                    zeroed.iter().all(|&v| v == 0.0),
                    "gemv {op:?} {m}x{n}: alpha 0, beta 0"
                );
            }
        }
    }
    // An empty `x` scales `y`, and an empty `y` changes nothing.
    let mut y = [1.0, 2.0, 3.0];
    gemv(Op::NoTrans, 3, 0, 1.0, &[], 3, &[], 2.0, &mut y);
    assert_eq!(y, [2.0, 4.0, 6.0]);
    gemv(Op::Trans, 0, 3, 1.0, &[], 1, &[], 0.5, &mut y);
    assert_eq!(y, [1.0, 2.0, 3.0]);
    let mut none: [f64; 0] = [];
    gemv(
        Op::NoTrans,
        0,
        3,
        1.0,
        &[],
        1,
        &[1.0, 2.0, 3.0],
        2.0,
        &mut none,
    );
}

#[test]
#[should_panic(expected = "x holds another count")]
fn a_vector_of_another_length_is_refused() {
    let a = [0.0; 6];
    let mut y = [0.0; 2];
    gemv(Op::NoTrans, 2, 3, 1.0, &a, 2, &[1.0, 2.0], 0.0, &mut y);
}

/// Runs `syrk_raw` on copies of the operands with `pad` more than the row count as each
/// leading dimension. Returns the buffer of `C` and its leading dimension.
fn run_syrk(
    uplo: Uplo,
    op: Op,
    n: usize,
    k: usize,
    alpha: f64,
    a_at: impl Fn(usize, usize) -> f64,
    beta: f64,
    c_at: impl Fn(usize, usize) -> f64,
    pad: usize,
) -> (Vec<f64>, usize) {
    let (a, lda) = match op {
        Op::NoTrans => stored(n, k, pad, f64::NAN, &a_at),
        Op::Trans => stored(k, n, pad, f64::NAN, |p, i| a_at(i, p)),
    };
    // The other triangle of `C` holds the guard, like the numbers around the matrix.
    let inside = |i: usize, j: usize| match uplo {
        Uplo::Upper => i <= j,
        Uplo::Lower => i >= j,
    };
    let (mut c, ldc) = stored(n, n, pad, GUARD, |i, j| {
        if inside(i, j) { c_at(i, j) } else { GUARD }
    });
    // SAFETY: `stored` sized both buffers for these shapes and leading dimensions.
    unsafe {
        syrk_raw(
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
        "syrk {uplo:?} {op:?} {n}x{k}: a number outside the triangle changed"
    );
    (c, ldc)
}

#[test]
fn integer_rank_k_updates_are_exact() {
    let orders = [1, 2, 7, 8, 9, 24, 25, 95, 96, 97, 130, 300];
    let depths = [1, 3, 8, 17, 120];
    let mut rng = SplitMix64(0x9e3a_0005);
    let mut round = 0;
    for n in orders {
        for k in depths {
            // `op(A)` by rows and the symmetric `C` by rows.
            let a: Vec<i64> = (0..n * k).map(|_| rng.small()).collect();
            let c: Vec<i64> = (0..n * n).map(|_| rng.small()).collect();
            for uplo in TRIANGLES {
                for op in OPS {
                    let (alpha, beta) = SCALES[round % SCALES.len()];
                    let pad = round % 3;
                    round += 1;
                    let (got, ldc) = run_syrk(
                        uplo,
                        op,
                        n,
                        k,
                        alpha as f64,
                        |i, p| a[i * k + p] as f64,
                        beta as f64,
                        |i, j| c[i.min(j) * n + i.max(j)] as f64,
                        pad,
                    );
                    for j in 0..n {
                        let rows = match uplo {
                            Uplo::Upper => 0..j + 1,
                            Uplo::Lower => j..n,
                        };
                        for i in rows {
                            let sum: i64 = (0..k).map(|p| a[i * k + p] * a[j * k + p]).sum();
                            let want = beta * c[i.min(j) * n + i.max(j)] + alpha * sum;
                            let value = got[pad + i + j * ldc];
                            assert!(
                                value == want as f64,
                                "syrk {uplo:?} {op:?} {n}x{k} alpha {alpha} beta {beta}: entry \
                                 ({i}, {j}) is {value}, the integer update is {want}"
                            );
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn rank_k_rounding_stays_inside_the_bound() {
    const U: f64 = f64::EPSILON / 2.0;
    let scales = [(1.0, 0.0), (0.3, 1.0), (-1.7, 0.6)];
    let mut rng = SplitMix64(0x9e3a_0006);
    let mut round = 0;
    for (n, k) in [(1, 1), (9, 5), (30, 64), (100, 33), (130, 20)] {
        let a: Vec<f64> = (0..n * k).map(|_| rng.wide(20)).collect();
        let c: Vec<f64> = (0..n * n).map(|_| rng.wide(20)).collect();
        let gamma = (k + 2) as f64 * U / (1.0 - (k + 2) as f64 * U);
        for uplo in TRIANGLES {
            for op in OPS {
                let (alpha, beta): (f64, f64) = scales[round % scales.len()];
                round += 1;
                let old = |i: usize, j: usize| c[i.min(j) * n + i.max(j)];
                let (got, ldc) = run_syrk(uplo, op, n, k, alpha, |i, p| a[i * k + p], beta, old, 1);
                for j in 0..n {
                    let rows = match uplo {
                        Uplo::Upper => 0..j + 1,
                        Uplo::Lower => j..n,
                    };
                    for i in rows {
                        let mut sum = Wide::default();
                        let mut size = 0.0;
                        for p in 0..k {
                            sum.add_product(a[i * k + p], a[j * k + p]);
                            size += (a[i * k + p] * a[j * k + p]).abs();
                        }
                        let size = alpha.abs() * size + (beta * old(i, j)).abs();
                        let value = got[1 + i + j * ldc];
                        let error = sum.distance(alpha, beta, old(i, j), value);
                        assert!(
                            error <= gamma * size * (1.0 + 1e-9),
                            "syrk {uplo:?} {op:?} {n}x{k}: entry ({i}, {j}) is {value:e}, off by \
                             {error:e}, the bound is {:e}",
                            gamma * size
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn a_rank_k_update_reads_only_what_it_needs() {
    let mut rng = SplitMix64(0x9e3a_0007);
    for (n, k) in [(9, 5), (100, 12)] {
        let a: Vec<i64> = (0..n * k).map(|_| rng.small()).collect();
        for uplo in TRIANGLES {
            for op in OPS {
                let entry = |i: usize, p: usize| a[i * k + p] as f64;
                // With `beta == 0` an old triangle of NaN does not reach the result.
                let (fresh, _) = run_syrk(uplo, op, n, k, 2.0, entry, 0.0, |_, _| 1.0, 1);
                let (over, _) = run_syrk(uplo, op, n, k, 2.0, entry, 0.0, |_, _| f64::NAN, 1);
                assert!(
                    fresh
                        .iter()
                        .zip(&over)
                        .all(|(a, b)| a.to_bits() == b.to_bits()),
                    "syrk {uplo:?} {op:?} {n}x{k}: an old triangle of NaN reaches the result"
                );
                // With `alpha == 0` or no depth an `A` of NaN does not reach the result.
                for (alpha, depth) in [(0.0, k), (1.5, 0)] {
                    let (kept, ldc) = run_syrk(
                        uplo,
                        op,
                        n,
                        depth,
                        alpha,
                        |_, _| f64::NAN,
                        3.0,
                        |_, _| 2.0,
                        1,
                    );
                    for j in 0..n {
                        let rows = match uplo {
                            Uplo::Upper => 0..j + 1,
                            Uplo::Lower => j..n,
                        };
                        for i in rows {
                            assert!(
                                kept[1 + i + j * ldc] == 6.0,
                                "syrk reads A at alpha {alpha}"
                            );
                        }
                    }
                }
            }
        }
    }
    let mut none: [f64; 0] = [];
    syrk(
        Uplo::Lower,
        Op::NoTrans,
        0,
        3,
        1.0,
        &[],
        1,
        0.0,
        &mut none,
        1,
    );
}

#[test]
#[should_panic(expected = "dense::syrk: the leading dimension of C")]
fn a_leading_dimension_below_the_order_is_refused() {
    let a = [0.0; 6];
    let mut c = [0.0; 9];
    syrk(Uplo::Upper, Op::NoTrans, 3, 2, 1.0, &a, 3, 0.0, &mut c, 2);
}

/// Guard numbers before and after `y` and NaNs before and after `x`. A register of eight
/// numbers that starts at the last element of a vector ends inside them.
const MARGIN: usize = 9;

/// The kernels of `A * x`: the default choice, strips for every shape with 1, 5, 16 and
/// the most columns in a pass, and the column kernels for every shape.
const GEMV_TUNINGS: [GemvTuning; 7] = [
    GemvTuning::DEFAULT,
    GemvTuning {
        strip_rows: usize::MAX,
        block_cols: 0,
    },
    GemvTuning {
        strip_rows: usize::MAX,
        block_cols: 1,
    },
    GemvTuning {
        strip_rows: usize::MAX,
        block_cols: 5,
    },
    GemvTuning {
        strip_rows: usize::MAX,
        block_cols: 16,
    },
    GemvTuning {
        strip_rows: usize::MAX,
        block_cols: usize::MAX,
    },
    GemvTuning {
        strip_rows: 0,
        block_cols: 0,
    },
];

/// Pairs of the steps of `x` and of `y`, one fewer than the pairs of scales.
const FIVE_STEPS: [(isize, isize); 5] = [(1, 1), (2, 1), (1, 3), (-1, -2), (-3, 2)];

/// The lengths of `x` and of `y` for an `m` by `n` matrix.
fn lengths_of(op: Op, m: usize, n: usize) -> (usize, usize) {
    match op {
        Op::NoTrans => (n, m),
        Op::Trans => (m, n),
    }
}

/// Runs `gemv_raw_with` on copies of the operands at the given steps. `A` has `pad` more
/// than its row count as the leading dimension, `x` lies between NaNs and `y` between
/// guard numbers. Returns `y`.
fn run_gemv_with(
    tuning: &GemvTuning,
    op: Op,
    m: usize,
    n: usize,
    alpha: f64,
    a_at: impl Fn(usize, usize) -> f64,
    x: &[f64],
    beta: f64,
    y: &[f64],
    steps: (isize, isize),
    pad: usize,
) -> Vec<f64> {
    let (a, lda) = stored(m, n, pad, f64::NAN, a_at);
    let (xs, x0) = spread(x, steps.0, f64::NAN);
    let (ys, y0) = spread(y, steps.1, GUARD);
    let mut x_buffer = vec![f64::NAN; MARGIN];
    x_buffer.extend_from_slice(&xs);
    x_buffer.resize(x_buffer.len() + MARGIN, f64::NAN);
    let mut y_buffer = vec![GUARD; MARGIN];
    y_buffer.extend_from_slice(&ys);
    y_buffer.resize(y_buffer.len() + MARGIN, GUARD);
    // SAFETY: `stored` and `spread` sized the buffers for this shape and these steps, and
    // each vector lies `MARGIN` numbers into its buffer.
    unsafe {
        gemv_raw_with(
            tuning,
            op,
            m,
            n,
            alpha,
            a.as_ptr().add(pad),
            lda,
            x_buffer.as_ptr().add(MARGIN + x0),
            steps.0,
            beta,
            y_buffer.as_mut_ptr().add(MARGIN + y0),
            steps.1,
        );
    }
    let inner = MARGIN..MARGIN + ys.len();
    let margins = y_buffer[..inner.start]
        .iter()
        .chain(&y_buffer[inner.end..])
        .all(|value| value.to_bits() == GUARD.to_bits());
    assert!(
        margins,
        "gemv {op:?} {m}x{n} steps {steps:?} {tuning:?}: a number before or after y changed"
    );
    let (values, clean) = gathered(&y_buffer[inner], y0, steps.1, y.len(), GUARD);
    assert!(
        clean,
        "gemv {op:?} {m}x{n} steps {steps:?} {tuning:?}: a number between those of y changed"
    );
    values
}

/// `beta * y + alpha * op(A) * x` in integers, for a column-major `m` by `n` matrix.
fn integer_gemv(
    op: Op,
    m: usize,
    n: usize,
    alpha: i64,
    a: &[i64],
    x: &[i64],
    beta: i64,
    y: &[i64],
) -> Vec<f64> {
    let (len_x, len_y) = lengths_of(op, m, n);
    (0..len_y)
        .map(|t| {
            let sum: i64 = (0..len_x)
                .map(|s| match op {
                    Op::NoTrans => a[t + s * m] * x[s],
                    Op::Trans => a[s + t * m] * x[s],
                })
                .sum();
            (beta * y[t] + alpha * sum) as f64
        })
        .collect()
}

#[test]
fn every_kernel_of_the_matrix_vector_product_is_exact() {
    // Row counts on both sides of each count of registers in a strip, and on both sides of
    // the 8 and the 16 rows that a column kernel steps by.
    let rows = [
        1, 7, 8, 9, 15, 16, 17, 24, 25, 32, 33, 40, 41, 48, 49, 56, 57, 63, 64, 65, 72, 73, 79, 80,
        88, 100, 129, 200,
    ];
    let cols = [1, 2, 3, 4, 5, 6, 7, 8, 9, 15, 16, 17, 33, 70, 300];
    let mut rng = SplitMix64(0x9e3a_0101);
    // Every kernel meets every pair of scales on every shape. The pair of steps moves on by
    // one with each call, so the 6 pairs of scales of one kernel and shape meet all 5 pairs
    // of steps, and the offset moves on by 3 with each count of columns, which pairs every
    // pair of steps with every pair of scales for each kernel.
    let mut round = 0;
    for (at, m) in rows.into_iter().enumerate() {
        for n in cols {
            let a: Vec<i64> = (0..m * n).map(|_| rng.small()).collect();
            for op in OPS {
                let (len_x, len_y) = lengths_of(op, m, n);
                let x: Vec<i64> = (0..len_x).map(|_| rng.small()).collect();
                let y: Vec<i64> = (0..len_y).map(|_| rng.small()).collect();
                let xf: Vec<f64> = x.iter().map(|&v| v as f64).collect();
                let yf: Vec<f64> = y.iter().map(|&v| v as f64).collect();
                // The tuning acts on `A * x` alone.
                let tunings = match op {
                    Op::NoTrans => &GEMV_TUNINGS[..],
                    Op::Trans => &GEMV_TUNINGS[..1],
                };
                for tuning in tunings {
                    for (alpha, beta) in SCALES {
                        let steps = FIVE_STEPS[round % FIVE_STEPS.len()];
                        let pad = (at + round) % 3;
                        round += 1;
                        let want = integer_gemv(op, m, n, alpha, &a, &x, beta, &y);
                        let got = run_gemv_with(
                            tuning,
                            op,
                            m,
                            n,
                            alpha as f64,
                            |i, j| a[i + j * m] as f64,
                            &xf,
                            beta as f64,
                            &yf,
                            steps,
                            pad,
                        );
                        assert!(
                            got == want,
                            "gemv {op:?} {m}x{n} alpha {alpha} beta {beta} steps {steps:?} pad \
                             {pad} {tuning:?}"
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn every_step_meets_every_scale_in_the_matrix_vector_product() {
    let shapes = [
        (1, 1),
        (7, 3),
        (9, 8),
        (24, 5),
        (63, 6),
        (64, 7),
        (65, 2),
        (73, 3),
        (88, 4),
        (130, 9),
    ];
    let mut rng = SplitMix64(0x9e3a_0102);
    for (m, n) in shapes {
        let a: Vec<i64> = (0..m * n).map(|_| rng.small()).collect();
        for op in OPS {
            let (len_x, len_y) = lengths_of(op, m, n);
            let x: Vec<i64> = (0..len_x).map(|_| rng.small()).collect();
            let y: Vec<i64> = (0..len_y).map(|_| rng.small()).collect();
            let xf: Vec<f64> = x.iter().map(|&v| v as f64).collect();
            let yf: Vec<f64> = y.iter().map(|&v| v as f64).collect();
            for (alpha, beta) in SCALES {
                let want = integer_gemv(op, m, n, alpha, &a, &x, beta, &y);
                for steps in STEPS {
                    for pad in [0, 2] {
                        let got = run_gemv_with(
                            &GemvTuning::DEFAULT,
                            op,
                            m,
                            n,
                            alpha as f64,
                            |i, j| a[i + j * m] as f64,
                            &xf,
                            beta as f64,
                            &yf,
                            steps,
                            pad,
                        );
                        assert!(
                            got == want,
                            "gemv {op:?} {m}x{n} alpha {alpha} beta {beta} steps {steps:?} pad \
                             {pad}"
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn alpha_keeps_its_place_in_the_matrix_vector_product() {
    let (large, small) = (2f64.powi(600), 2f64.powi(-600));
    for m in [1, 8, 9, 24, 63, 64, 65, 130] {
        for n in [1, 3, 8, 17] {
            for tuning in &GEMV_TUNINGS {
                for steps in [(1, 1), (2, 3), (-1, -2)] {
                    let label = format!("{m}x{n} steps {steps:?} {tuning:?}");
                    // `A * x`: `alpha` times a number of `x` is 1, and a product of `A`
                    // and `x` overflows.
                    let got = run_gemv_with(
                        tuning,
                        Op::NoTrans,
                        m,
                        n,
                        small,
                        |_, _| large,
                        &vec![large; n],
                        0.0,
                        &vec![f64::NAN; m],
                        steps,
                        1,
                    );
                    assert!(
                        got.iter().all(|&v| v == n as f64 * large),
                        "{label}: A * x with a small alpha gives {:e}",
                        got[0]
                    );
                    // `A * x`: an infinite `alpha` times a zero of `x` is a NaN, which
                    // reaches every number of `y`, as in the reference.
                    let mut x = vec![1.0; n];
                    x[0] = 0.0;
                    let got = run_gemv_with(
                        tuning,
                        Op::NoTrans,
                        m,
                        n,
                        f64::INFINITY,
                        |_, _| 1.0,
                        &x,
                        0.0,
                        &vec![f64::NAN; m],
                        steps,
                        1,
                    );
                    assert!(
                        got.iter().all(|v| v.is_nan()),
                        "{label}: A * x with an infinite alpha gives {:e}",
                        got[0]
                    );
                    // `A^T * x`: `alpha` times a number of `x` overflows, and `alpha`
                    // times the sum of the products is `m * 2^300`.
                    let got = run_gemv_with(
                        tuning,
                        Op::Trans,
                        m,
                        n,
                        large,
                        |_, _| 2f64.powi(-900),
                        &vec![large; m],
                        0.0,
                        &vec![f64::NAN; n],
                        steps,
                        1,
                    );
                    assert!(
                        got.iter().all(|&v| v == m as f64 * 2f64.powi(300)),
                        "{label}: A^T * x with a large alpha gives {:e}",
                        got[0]
                    );
                    // `A^T * x`: an infinite `alpha` times a sum of 1 is an infinity.
                    let got = run_gemv_with(
                        tuning,
                        Op::Trans,
                        m,
                        n,
                        f64::INFINITY,
                        |i, _| if i == 0 { 1.0 } else { 0.0 },
                        &vec![1.0; m],
                        0.0,
                        &vec![f64::NAN; n],
                        steps,
                        1,
                    );
                    assert!(
                        got.iter().all(|&v| v == f64::INFINITY),
                        "{label}: A^T * x with an infinite alpha gives {:e}",
                        got[0]
                    );
                }
            }
        }
    }
}

#[test]
fn a_zero_sum_is_a_positive_zero_in_the_matrix_vector_product() {
    for m in [1, 7, 8, 9, 63, 64, 65, 100] {
        for n in [1, 2, 5, 8, 9, 33] {
            for op in OPS {
                let (len_x, len_y) = lengths_of(op, m, n);
                // Numbers of `x` that cancel: 3 and -3 in turn, and a zero at the end of an
                // odd count.
                let cancelling: Vec<f64> = (0..len_x)
                    .map(|s| {
                        if !len_x.is_multiple_of(2) && s == len_x - 1 {
                            0.0
                        } else if s.is_multiple_of(2) {
                            3.0
                        } else {
                            -3.0
                        }
                    })
                    .collect();
                let old = vec![f64::NAN; len_y];
                for tuning in &GEMV_TUNINGS {
                    for steps in [(1, 1), (2, 3)] {
                        for alpha in [-1.5, 1.5] {
                            // Every product is a zero.
                            let zeros = run_gemv_with(
                                tuning,
                                op,
                                m,
                                n,
                                alpha,
                                |_, _| -0.0,
                                &vec![2.0; len_x],
                                0.0,
                                &old,
                                steps,
                                1,
                            );
                            // The products of each sum cancel.
                            let cancelled = run_gemv_with(
                                tuning,
                                op,
                                m,
                                n,
                                alpha,
                                |_, _| 2.0,
                                &cancelling,
                                0.0,
                                &old,
                                steps,
                                1,
                            );
                            assert!(
                                zeros.iter().chain(&cancelled).all(|v| v.to_bits() == 0),
                                "gemv {op:?} {m}x{n} alpha {alpha} steps {steps:?} {tuning:?}: a \
                                 zero sum is not +0"
                            );
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn the_checked_entries_take_exact_extents() {
    let mut rng = SplitMix64(0x9e3a_0103);
    // Each matrix ends with its last entry, and NaNs lie under every other column.
    for (m, n) in [(5, 3), (3, 5), (70, 9), (9, 70)] {
        let entries: Vec<i64> = (0..m * n).map(|_| rng.small()).collect();
        let lda = m + 2;
        let mut a = vec![f64::NAN; lda * (n - 1) + m];
        for j in 0..n {
            for i in 0..m {
                a[i + j * lda] = entries[i + j * m] as f64;
            }
        }
        for op in OPS {
            let (len_x, len_y) = lengths_of(op, m, n);
            let x: Vec<i64> = (0..len_x).map(|_| rng.small()).collect();
            let old: Vec<i64> = (0..len_y).map(|_| rng.small()).collect();
            let xf: Vec<f64> = x.iter().map(|&v| v as f64).collect();
            let mut y: Vec<f64> = old.iter().map(|&v| v as f64).collect();
            gemv(op, m, n, -2.0, &a, lda, &xf, 3.0, &mut y);
            assert!(
                y == integer_gemv(op, m, n, -2, &entries, &x, 3, &old),
                "gemv {op:?} {m}x{n} on a matrix that ends with its last entry"
            );
        }
    }
    for (n, k) in [(4, 7), (7, 4), (30, 3), (3, 30)] {
        // `op(A)` by rows and the symmetric `C` by rows.
        let entries: Vec<i64> = (0..n * k).map(|_| rng.small()).collect();
        let old: Vec<i64> = (0..n * n).map(|_| rng.small()).collect();
        for uplo in TRIANGLES {
            for op in OPS {
                let (rows, cols) = match op {
                    Op::NoTrans => (n, k),
                    Op::Trans => (k, n),
                };
                let lda = rows + 1;
                let mut a = vec![f64::NAN; lda * (cols - 1) + rows];
                for i in 0..n {
                    for p in 0..k {
                        let at = match op {
                            Op::NoTrans => i + p * lda,
                            Op::Trans => p + i * lda,
                        };
                        a[at] = entries[i * k + p] as f64;
                    }
                }
                let inside = |i: usize, j: usize| match uplo {
                    Uplo::Upper => i <= j,
                    Uplo::Lower => i >= j,
                };
                let ldc = n + 1;
                let mut c = vec![GUARD; ldc * (n - 1) + n];
                for j in 0..n {
                    for i in (0..n).filter(|&i| inside(i, j)) {
                        c[i + j * ldc] = old[i.min(j) * n + i.max(j)] as f64;
                    }
                }
                syrk(uplo, op, n, k, -2.0, &a, lda, 3.0, &mut c, ldc);
                for (at, &value) in c.iter().enumerate() {
                    let (i, j) = (at % ldc, at / ldc);
                    if i < n && inside(i, j) {
                        let sum: i64 = (0..k)
                            .map(|p| entries[i * k + p] * entries[j * k + p])
                            .sum();
                        let want = 3 * old[i.min(j) * n + i.max(j)] - 2 * sum;
                        assert!(
                            value == want as f64,
                            "syrk {uplo:?} {op:?} {n}x{k}: entry ({i}, {j}) is {value}, the \
                             integer update is {want}"
                        );
                    } else {
                        assert!(
                            value.to_bits() == GUARD.to_bits(),
                            "syrk {uplo:?} {op:?} {n}x{k}: a number outside the triangle changed"
                        );
                    }
                }
            }
        }
    }
}

#[test]
#[should_panic(expected = "dense::gemv: A holds 13 numbers, below 14")]
fn a_matrix_one_number_short_is_refused() {
    // 3 columns of 4 rows at a leading dimension of 5 take `2 * 5 + 4` numbers.
    let a = [0.0; 13];
    let mut y = [0.0; 4];
    gemv(Op::NoTrans, 4, 3, 1.0, &a, 5, &[1.0, 2.0, 3.0], 0.0, &mut y);
}

#[test]
#[should_panic(expected = "dense::syrk: A holds 10 numbers, below 11")]
fn an_operand_one_number_short_is_refused() {
    // `A` is 5 by 2 at a leading dimension of 6 and takes `6 + 5` numbers.
    let a = [0.0; 10];
    let mut c = [0.0; 25];
    syrk(Uplo::Upper, Op::NoTrans, 5, 2, 1.0, &a, 6, 0.0, &mut c, 5);
}

#[test]
#[should_panic(expected = "dense::syrk: A holds 13 numbers, below 14")]
fn a_transposed_operand_one_number_short_is_refused() {
    // `A` is 2 by 5 at a leading dimension of 3 and takes `4 * 3 + 2` numbers.
    let a = [0.0; 13];
    let mut c = [0.0; 25];
    syrk(Uplo::Lower, Op::Trans, 5, 2, 1.0, &a, 3, 0.0, &mut c, 5);
}

#[test]
#[should_panic(expected = "dense::syrk: C holds 10 numbers, below 11")]
fn a_triangle_one_number_short_is_refused() {
    // `C` is of order 3 at a leading dimension of 4 and takes `2 * 4 + 3` numbers.
    let a = [0.0; 6];
    let mut c = [0.0; 10];
    syrk(Uplo::Lower, Op::NoTrans, 3, 2, 1.0, &a, 3, 0.0, &mut c, 4);
}

/// Whether every entry of the triangle of an order `n` matrix that `run_syrk` returned
/// with `pad == 1` is `want`: a NaN for a NaN, and the same bits otherwise.
fn triangle_is(c: &[f64], ldc: usize, uplo: Uplo, n: usize, want: f64) -> bool {
    (0..n).all(|j| {
        let mut rows = match uplo {
            Uplo::Upper => 0..j + 1,
            Uplo::Lower => j..n,
        };
        rows.all(|i| {
            let value = c[1 + i + j * ldc];
            if want.is_nan() {
                value.is_nan()
            } else {
                value.to_bits() == want.to_bits()
            }
        })
    })
}

#[test]
fn an_empty_rank_k_sum_follows_the_reference() {
    let n = 9;
    let nan = f64::NAN;
    // `alpha`, `beta`, the old entry, and the entry after a call with `k == 0`: first for
    // `A^T * A`, where the reference stores `alpha * 0 + beta * C`, and then for `A * A^T`,
    // where it stores `beta * C`. With `beta == 1` neither writes.
    let cases = [
        (f64::INFINITY, 0.0, 7.0, nan, 0.0),
        (nan, 2.0, 7.0, nan, 14.0),
        (f64::INFINITY, 2.0, 7.0, nan, 14.0),
        (2.0, 0.0, nan, 0.0, 0.0),
        (-2.0, 0.0, nan, 0.0, 0.0),
        (1.0, 2.0, -0.0, 0.0, -0.0),
        (2.0, 1.0, -0.0, -0.0, -0.0),
        (f64::INFINITY, 1.0, 5.0, 5.0, 5.0),
    ];
    for uplo in TRIANGLES {
        for (alpha, beta, old, transposed, plain) in cases {
            for (op, want) in [(Op::Trans, transposed), (Op::NoTrans, plain)] {
                let (c, ldc) = run_syrk(uplo, op, n, 0, alpha, |_, _| nan, beta, |_, _| old, 1);
                assert!(
                    triangle_is(&c, ldc, uplo, n, want),
                    "syrk {uplo:?} {op:?} alpha {alpha} beta {beta} old {old}: the reference \
                     stores {want:?}"
                );
            }
        }
        // A zero `alpha` scales the triangle and reads no entry of `A`.
        for op in OPS {
            for (beta, old, want) in [(0.0, nan, 0.0), (1.0, -0.0, -0.0), (1.0, 2.5, 2.5)] {
                let (c, ldc) = run_syrk(uplo, op, n, 5, 0.0, |_, _| nan, beta, |_, _| old, 1);
                assert!(
                    triangle_is(&c, ldc, uplo, n, want),
                    "syrk {uplo:?} {op:?} alpha 0 beta {beta} old {old}"
                );
            }
        }
    }
}

#[test]
fn alpha_multiplies_the_finished_rank_k_sum() {
    let alpha = 2f64.powi(600);
    for (n, k) in [(1, 1), (9, 5), (30, 12), (100, 7)] {
        for uplo in TRIANGLES {
            for op in OPS {
                // An even row of `op(A)` holds `2^500` and an odd row `2^-900`. `alpha` times
                // an entry of an even row overflows. The sum of two even rows overflows
                // after `alpha`, the sum of an even and an odd row is `k * 2^-400`, and
                // the products of two odd rows vanish.
                let entry = |i: usize, _: usize| {
                    if i.is_multiple_of(2) {
                        2f64.powi(500)
                    } else {
                        2f64.powi(-900)
                    }
                };
                let (c, ldc) = run_syrk(uplo, op, n, k, alpha, entry, 0.0, |_, _| f64::NAN, 1);
                for j in 0..n {
                    let rows = match uplo {
                        Uplo::Upper => 0..j + 1,
                        Uplo::Lower => j..n,
                    };
                    for i in rows {
                        let want = match (i % 2, j % 2) {
                            (0, 0) => f64::INFINITY,
                            (1, 1) => 0.0,
                            _ => k as f64 * 2f64.powi(200),
                        };
                        let value = c[1 + i + j * ldc];
                        assert!(
                            value.to_bits() == want.to_bits(),
                            "syrk {uplo:?} {op:?} {n}x{k}: entry ({i}, {j}) is {value:e}, alpha \
                             times the sum is {want:e}"
                        );
                    }
                }
            }
        }
    }
}
