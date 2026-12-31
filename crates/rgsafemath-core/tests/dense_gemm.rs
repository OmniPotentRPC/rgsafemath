// MIT License
// Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>

//! The plain matrix product against oracles that share no code with it.
//!
//! Operands of small integers make every partial sum exact, so any order of the additions
//! and any fused multiply-add gives the integer product. Operands of arbitrary doubles are
//! held to the documented rounding bound against a sum in twice the working precision.
//!
//! Every stored operand lies inside a larger buffer. Around `A` and `B` the buffer holds
//! NaN, so a read outside an operand poisons the result, and around `C` it holds a guard
//! value that has to survive.

#![allow(clippy::too_many_arguments)]

use rgsafemath_core::dense::{GemmTuning, Op, gemm, gemm_raw_with};

/// The value around `C`.
const GUARD: f64 = -1234.5;

/// The default, two packed paths with small blocks, and the path without packing.
const TUNINGS: [GemmTuning; 6] = [
    GemmTuning::DEFAULT,
    GemmTuning {
        kc: 5,
        mc: 24,
        nc: 8,
        unpacked: 0,
        asm: true,
        avx512: true,
    },
    GemmTuning {
        kc: 7,
        mc: 48,
        nc: 16,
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

const OPS: [Op; 2] = [Op::NoTrans, Op::Trans];

/// Pairs of `alpha` and `beta`.
const SCALES: [(i64, i64); 6] = [(1, 0), (1, 1), (-2, 3), (3, -1), (1, 2), (-1, 0)];

/// Row counts on both sides of 8, 16, 24 and 48.
const ROWS: [usize; 13] = [1, 2, 7, 8, 9, 16, 17, 23, 24, 25, 33, 48, 50];
/// Column counts on both sides of 2, 4, 8 and 16.
const COLS: [usize; 10] = [1, 2, 3, 4, 5, 7, 8, 9, 15, 17];
/// Depths on both sides of 2, 4, 8 and 16.
const DEPTHS: [usize; 9] = [1, 2, 3, 4, 5, 8, 9, 16, 19];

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

/// The stored operands of one product.
struct Operands {
    a: Vec<f64>,
    lda: usize,
    b: Vec<f64>,
    ldb: usize,
    c: Vec<f64>,
    ldc: usize,
    pad: usize,
}

impl Operands {
    /// Stores `op(A)`, `op(B)` and `C`, given by their entries, as the operations ask.
    fn new(
        op_a: Op,
        op_b: Op,
        m: usize,
        n: usize,
        k: usize,
        pad: usize,
        a_at: impl Fn(usize, usize) -> f64,
        b_at: impl Fn(usize, usize) -> f64,
        c_at: impl Fn(usize, usize) -> f64,
    ) -> Self {
        let (a, lda) = match op_a {
            Op::NoTrans => stored(m, k, pad, f64::NAN, &a_at),
            Op::Trans => stored(k, m, pad, f64::NAN, |p, i| a_at(i, p)),
        };
        let (b, ldb) = match op_b {
            Op::NoTrans => stored(k, n, pad, f64::NAN, &b_at),
            Op::Trans => stored(n, k, pad, f64::NAN, |j, p| b_at(p, j)),
        };
        let (c, ldc) = stored(m, n, pad, GUARD, &c_at);
        Self {
            a,
            lda,
            b,
            ldb,
            c,
            ldc,
            pad,
        }
    }

    fn multiply(
        &mut self,
        tuning: &GemmTuning,
        op_a: Op,
        op_b: Op,
        m: usize,
        n: usize,
        k: usize,
        alpha: f64,
        beta: f64,
    ) {
        // SAFETY: `stored` sized the three buffers for these shapes and leading dimensions.
        unsafe {
            gemm_raw_with(
                tuning,
                op_a,
                op_b,
                m,
                n,
                k,
                alpha,
                self.a.as_ptr().add(self.pad),
                self.lda,
                self.b.as_ptr().add(self.pad),
                self.ldb,
                beta,
                self.c.as_mut_ptr().add(self.pad),
                self.ldc,
            );
        }
    }

    /// The same product through the checked entry point and the tuning of the process.
    fn multiply_checked(
        &mut self,
        op_a: Op,
        op_b: Op,
        m: usize,
        n: usize,
        k: usize,
        alpha: f64,
        beta: f64,
    ) {
        let pad = self.pad;
        gemm(
            op_a,
            op_b,
            m,
            n,
            k,
            alpha,
            &self.a[pad..],
            self.lda,
            &self.b[pad..],
            self.ldb,
            beta,
            &mut self.c[pad..],
            self.ldc,
        );
    }

    fn c_at(&self, i: usize, j: usize) -> f64 {
        self.c[self.pad + i + j * self.ldc]
    }

    /// Whether every number around the `m` by `n` matrix `C` still holds the guard.
    fn guards_hold(&self, m: usize, n: usize) -> bool {
        self.c.iter().enumerate().all(|(at, value)| {
            let inside = at >= self.pad && {
                let rel = at - self.pad;
                rel % self.ldc < m && rel / self.ldc < n
            };
            inside || value.to_bits() == GUARD.to_bits()
        })
    }
}

/// Integer operands: `op(A)`, `op(B)` and `C`, each by rows.
struct Integers {
    m: usize,
    n: usize,
    k: usize,
    a: Vec<i64>,
    b: Vec<i64>,
    c: Vec<i64>,
}

impl Integers {
    fn new(m: usize, n: usize, k: usize, rng: &mut SplitMix64) -> Self {
        Self {
            m,
            n,
            k,
            a: (0..m * k).map(|_| rng.small()).collect(),
            b: (0..k * n).map(|_| rng.small()).collect(),
            c: (0..m * n).map(|_| rng.small()).collect(),
        }
    }

    /// `beta * C + alpha * op(A) * op(B)` by rows, in integers.
    fn product(&self, alpha: i64, beta: i64) -> Vec<i64> {
        let mut out = vec![0; self.m * self.n];
        for i in 0..self.m {
            for j in 0..self.n {
                let mut sum = 0;
                for p in 0..self.k {
                    sum += self.a[i * self.k + p] * self.b[p * self.n + j];
                }
                out[i * self.n + j] = beta * self.c[i * self.n + j] + alpha * sum;
            }
        }
        out
    }

    fn operands(&self, op_a: Op, op_b: Op, pad: usize) -> Operands {
        Operands::new(
            op_a,
            op_b,
            self.m,
            self.n,
            self.k,
            pad,
            |i, p| self.a[i * self.k + p] as f64,
            |p, j| self.b[p * self.n + j] as f64,
            |i, j| self.c[i * self.n + j] as f64,
        )
    }
}

fn assert_integers(ops: &Operands, want: &[i64], m: usize, n: usize, label: &str) {
    for i in 0..m {
        for j in 0..n {
            let got = ops.c_at(i, j);
            assert!(
                got == want[i * n + j] as f64,
                "{label}: entry ({i}, {j}) is {got}, the integer product is {}",
                want[i * n + j]
            );
        }
    }
    assert!(ops.guards_hold(m, n), "{label}: a number outside C changed");
}

#[test]
fn integer_products_are_exact() {
    let mut rng = SplitMix64(0x5eed_0001);
    let mut round = 0;
    for &m in &ROWS {
        for &n in &COLS {
            for &k in &DEPTHS {
                let case = Integers::new(m, n, k, &mut rng);
                for op_a in OPS {
                    for op_b in OPS {
                        let (alpha, beta) = SCALES[round % SCALES.len()];
                        let pad = round % 4;
                        round += 1;
                        let want = case.product(alpha, beta);
                        for tuning in &TUNINGS {
                            let mut ops = case.operands(op_a, op_b, pad);
                            ops.multiply(tuning, op_a, op_b, m, n, k, alpha as f64, beta as f64);
                            let label = format!(
                                "{m}x{n}x{k} {op_a:?} {op_b:?} alpha {alpha} beta {beta} pad {pad} \
                                 {tuning:?}"
                            );
                            assert_integers(&ops, &want, m, n, &label);
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn blocked_integer_products_are_exact() {
    // Shapes past the bound of the path without packing and past each default block.
    let shapes = [
        (200, 200, 200),
        (700, 40, 30),
        (30, 40, 600),
        (3, 4100, 5),
        (97, 131, 263),
    ];
    let mut rng = SplitMix64(0x5eed_0002);
    let mut round = 0;
    for (m, n, k) in shapes {
        let case = Integers::new(m, n, k, &mut rng);
        for op_a in OPS {
            for op_b in OPS {
                let (alpha, beta) = SCALES[round % SCALES.len()];
                let pad = round % 3;
                round += 1;
                let want = case.product(alpha, beta);
                let mut ops = case.operands(op_a, op_b, pad);
                ops.multiply_checked(op_a, op_b, m, n, k, alpha as f64, beta as f64);
                let label = format!("{m}x{n}x{k} {op_a:?} {op_b:?} alpha {alpha} beta {beta}");
                assert_integers(&ops, &want, m, n, &label);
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
}

#[test]
fn rounding_stays_inside_the_bound() {
    const U: f64 = f64::EPSILON / 2.0;
    let shapes = [
        (1, 1, 1),
        (3, 5, 7),
        (9, 4, 33),
        (24, 8, 64),
        (25, 9, 65),
        (50, 20, 300),
    ];
    let scales = [(1.0, 0.0), (0.3, 1.0), (-1.7, 0.6)];
    let mut rng = SplitMix64(0x5eed_0003);
    let mut round = 0;
    for (m, n, k) in shapes {
        let a: Vec<f64> = (0..m * k).map(|_| rng.wide(20)).collect();
        let b: Vec<f64> = (0..k * n).map(|_| rng.wide(20)).collect();
        let c: Vec<f64> = (0..m * n).map(|_| rng.wide(20)).collect();
        let gamma = (k + 2) as f64 * U / (1.0 - (k + 2) as f64 * U);
        for op_a in OPS {
            for op_b in OPS {
                let (alpha, beta): (f64, f64) = scales[round % scales.len()];
                round += 1;
                for tuning in &TUNINGS {
                    let mut ops = Operands::new(
                        op_a,
                        op_b,
                        m,
                        n,
                        k,
                        2,
                        |i, p| a[i * k + p],
                        |p, j| b[p * n + j],
                        |i, j| c[i * n + j],
                    );
                    ops.multiply(tuning, op_a, op_b, m, n, k, alpha, beta);
                    for i in 0..m {
                        for j in 0..n {
                            let mut sum = Wide::default();
                            let mut size = 0.0;
                            for p in 0..k {
                                sum.add_product(a[i * k + p], b[p * n + j]);
                                size += (a[i * k + p] * b[p * n + j]).abs();
                            }
                            // `alpha * sum + beta * C` with the errors of both products.
                            let (scaled, scaled_err) = two_prod(alpha, sum.hi);
                            let (old, old_err) = two_prod(beta, c[i * n + j]);
                            let (hi, hi_err) = two_sum(scaled, old);
                            let lo = hi_err + scaled_err + old_err + alpha * sum.lo;
                            let size = alpha.abs() * size + (beta * c[i * n + j]).abs();
                            let got = ops.c_at(i, j);
                            let error = ((got - hi) - lo).abs();
                            assert!(
                                error <= gamma * size * (1.0 + 1e-9),
                                "{m}x{n}x{k} {op_a:?} {op_b:?} {tuning:?}: entry ({i}, {j}) is \
                                 {got:e}, off by {error:e}, the bound is {:e}",
                                gamma * size
                            );
                        }
                    }
                    assert!(ops.guards_hold(m, n), "a number outside C changed");
                }
            }
        }
    }
}

#[test]
fn the_bits_do_not_depend_on_the_address() {
    // One shape for each path: without packing, packed with small blocks, packed by default.
    let cases = [
        (13, 11, 17, TUNINGS[0]),
        (40, 30, 50, TUNINGS[1]),
        (150, 140, 130, TUNINGS[0]),
    ];
    let mut rng = SplitMix64(0x5eed_0004);
    for (m, n, k, tuning) in cases {
        let a: Vec<f64> = (0..m * k).map(|_| rng.wide(10)).collect();
        let b: Vec<f64> = (0..k * n).map(|_| rng.wide(10)).collect();
        let c: Vec<f64> = (0..m * n).map(|_| rng.wide(10)).collect();
        for op_a in OPS {
            for op_b in OPS {
                let mut first: Option<Vec<u64>> = None;
                for pad in 0..=8 {
                    let mut ops = Operands::new(
                        op_a,
                        op_b,
                        m,
                        n,
                        k,
                        pad,
                        |i, p| a[i * k + p],
                        |p, j| b[p * n + j],
                        |i, j| c[i * n + j],
                    );
                    ops.multiply(&tuning, op_a, op_b, m, n, k, 0.7, -1.3);
                    let bits: Vec<u64> = (0..m * n)
                        .map(|at| ops.c_at(at / n, at % n).to_bits())
                        .collect();
                    match &first {
                        None => first = Some(bits),
                        Some(want) => assert!(
                            *want == bits,
                            "{m}x{n}x{k} {op_a:?} {op_b:?}: the bits change with an offset and \
                             a leading dimension of {pad} more"
                        ),
                    }
                }
            }
        }
    }
}

#[test]
fn a_zero_beta_ignores_the_old_entries() {
    let mut rng = SplitMix64(0x5eed_0005);
    for (m, n, k) in [(5, 3, 4), (26, 9, 11), (50, 17, 19)] {
        let case = Integers::new(m, n, k, &mut rng);
        let want = case.product(2, 0);
        for op_a in OPS {
            for op_b in OPS {
                for tuning in &TUNINGS {
                    let mut ops = Operands::new(
                        op_a,
                        op_b,
                        m,
                        n,
                        k,
                        1,
                        |i, p| case.a[i * k + p] as f64,
                        |p, j| case.b[p * n + j] as f64,
                        |_, _| f64::NAN,
                    );
                    ops.multiply(tuning, op_a, op_b, m, n, k, 2.0, 0.0);
                    assert_integers(&ops, &want, m, n, "old entries of NaN with beta 0");
                }
            }
        }
    }
}

#[test]
fn a_zero_alpha_or_depth_reads_no_operand() {
    let mut rng = SplitMix64(0x5eed_0006);
    let (m, n, k) = (26, 9, 11);
    let case = Integers::new(m, n, k, &mut rng);
    for tuning in &TUNINGS {
        for (alpha, depth, beta) in [(0.0, k, 3), (0.0, k, 0), (0.0, k, 1), (2.0, 0, -2)] {
            let mut ops = Operands::new(
                Op::NoTrans,
                Op::Trans,
                m,
                n,
                depth,
                1,
                |_, _| f64::NAN,
                |_, _| f64::NAN,
                |i, j| case.c[i * n + j] as f64,
            );
            ops.multiply(
                tuning,
                Op::NoTrans,
                Op::Trans,
                m,
                n,
                depth,
                alpha,
                beta as f64,
            );
            let want: Vec<i64> = case.c.iter().map(|&old| beta * old).collect();
            assert_integers(&ops, &want, m, n, "a product that reads no operand");
        }
    }
}

#[test]
fn an_empty_result_changes_nothing() {
    for tuning in &TUNINGS {
        for (m, n) in [(0, 5), (5, 0), (0, 0)] {
            let mut ops = Operands::new(
                Op::NoTrans,
                Op::NoTrans,
                m,
                n,
                3,
                2,
                |_, _| 1.0,
                |_, _| 1.0,
                |_, _| 1.0,
            );
            ops.multiply(tuning, Op::NoTrans, Op::NoTrans, m, n, 3, 1.0, 0.0);
            assert!(ops.guards_hold(m, n), "{m}x{n}: a number changed");
        }
    }
}

#[test]
fn a_nan_stays_in_its_row_and_column() {
    let (m, n, k) = (30, 20, 40);
    let (row, column, depth) = (17, 9, 23);
    for op_a in OPS {
        for op_b in OPS {
            for tuning in &TUNINGS {
                // A NaN in `op(A)` reaches every entry of its row of `C` and no other.
                let mut ops = Operands::new(
                    op_a,
                    op_b,
                    m,
                    n,
                    k,
                    1,
                    |i, p| {
                        if (i, p) == (row, depth) {
                            f64::NAN
                        } else {
                            1.0
                        }
                    },
                    |_, _| 1.0,
                    |_, _| 0.0,
                );
                ops.multiply(tuning, op_a, op_b, m, n, k, 1.0, 0.0);
                for i in 0..m {
                    for j in 0..n {
                        let got = ops.c_at(i, j);
                        assert!(
                            if i == row {
                                got.is_nan()
                            } else {
                                got == k as f64
                            },
                            "a NaN in row {row} of A: entry ({i}, {j}) is {got}"
                        );
                    }
                }
                // A NaN in `op(B)` reaches every entry of its column of `C` and no other.
                let mut ops = Operands::new(
                    op_a,
                    op_b,
                    m,
                    n,
                    k,
                    1,
                    |_, _| 1.0,
                    |p, j| {
                        if (p, j) == (depth, column) {
                            f64::NAN
                        } else {
                            1.0
                        }
                    },
                    |_, _| 0.0,
                );
                ops.multiply(tuning, op_a, op_b, m, n, k, 1.0, 0.0);
                for i in 0..m {
                    for j in 0..n {
                        let got = ops.c_at(i, j);
                        assert!(
                            if j == column {
                                got.is_nan()
                            } else {
                                got == k as f64
                            },
                            "a NaN in column {column} of B: entry ({i}, {j}) is {got}"
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn an_infinity_reaches_its_row() {
    let (m, n, k) = (26, 10, 12);
    for tuning in &TUNINGS {
        let mut ops = Operands::new(
            Op::NoTrans,
            Op::NoTrans,
            m,
            n,
            k,
            0,
            |i, p| {
                if (i, p) == (25, 3) {
                    f64::INFINITY
                } else {
                    1.0
                }
            },
            |_, _| 2.0,
            |_, _| 5.0,
        );
        ops.multiply(tuning, Op::NoTrans, Op::NoTrans, m, n, k, 1.0, 1.0);
        for i in 0..m {
            for j in 0..n {
                let want = if i == 25 {
                    f64::INFINITY
                } else {
                    5.0 + 2.0 * k as f64
                };
                assert!(
                    ops.c_at(i, j) == want,
                    "entry ({i}, {j}) is {}",
                    ops.c_at(i, j)
                );
            }
        }
    }
}

#[test]
#[should_panic(expected = "leading dimension of A")]
fn a_leading_dimension_below_the_rows_is_refused() {
    let a = [0.0; 6];
    let b = [0.0; 6];
    let mut c = [0.0; 4];
    gemm(
        Op::NoTrans,
        Op::NoTrans,
        2,
        2,
        3,
        1.0,
        &a,
        1,
        &b,
        3,
        0.0,
        &mut c,
        2,
    );
}

#[test]
#[should_panic(expected = "B holds 5 numbers")]
fn a_short_operand_is_refused() {
    let a = [0.0; 6];
    let b = [0.0; 5];
    let mut c = [0.0; 4];
    gemm(
        Op::NoTrans,
        Op::NoTrans,
        2,
        2,
        3,
        1.0,
        &a,
        2,
        &b,
        3,
        0.0,
        &mut c,
        2,
    );
}

#[test]
#[should_panic(expected = "C holds 3 numbers")]
fn a_short_result_is_refused() {
    let a = [0.0; 6];
    let b = [0.0; 6];
    let mut c = [0.0; 3];
    gemm(
        Op::Trans,
        Op::Trans,
        2,
        2,
        3,
        1.0,
        &a,
        3,
        &b,
        2,
        0.0,
        &mut c,
        2,
    );
}

/// Block sizes that no rounding keeps as they are, among them the largest numbers.
const SIZES: [usize; 5] = [0, 1, 25, usize::MAX - 5, usize::MAX];

#[test]
fn a_tuning_of_any_size_is_valid() {
    let mut rng = SplitMix64(0x5eed_0101);
    let (m, n, k) = (50, 17, 19);
    let case = Integers::new(m, n, k, &mut rng);
    let want = case.product(-2, 3);
    let mut round = 0_usize;
    for kc in SIZES {
        for mc in SIZES {
            for nc in SIZES {
                let raw = GemmTuning {
                    kc,
                    mc,
                    nc,
                    unpacked: 0,
                    asm: round.is_multiple_of(2),
                    avx512: !round.is_multiple_of(3),
                };
                let kept = raw.normalized();
                assert!(
                    (1..=GemmTuning::LIMIT).contains(&kept.kc)
                        && kept.mc.is_multiple_of(24)
                        && (24..GemmTuning::LIMIT + 24).contains(&kept.mc)
                        && kept.nc.is_multiple_of(8)
                        && (8..GemmTuning::LIMIT + 8).contains(&kept.nc),
                    "{raw:?} is normalized to {kept:?}"
                );
                assert!(
                    kept.normalized() == kept,
                    "{kept:?} changes when it is normalized again"
                );
                let (op_a, op_b) = (OPS[round % 2], OPS[(round / 2) % 2]);
                round += 1;
                let mut ops = case.operands(op_a, op_b, 2);
                ops.multiply(&raw, op_a, op_b, m, n, k, -2.0, 3.0);
                assert_integers(&ops, &want, m, n, &format!("{op_a:?} {op_b:?} {raw:?}"));
            }
        }
    }
}

/// Whether every entry of the `m` by `n` matrix `C` holds the bits of `want`.
fn all_entries_are(ops: &Operands, m: usize, n: usize, want: f64) -> bool {
    (0..m).all(|i| (0..n).all(|j| ops.c_at(i, j).to_bits() == want.to_bits()))
}

#[test]
fn alpha_multiplies_the_finished_sum() {
    let (large, small) = (2f64.powi(600), 2f64.powi(-600));
    for (m, n, k) in [(1, 1, 1), (5, 3, 4), (26, 9, 11), (50, 17, 19)] {
        for op_a in OPS {
            for op_b in OPS {
                for tuning in &TUNINGS {
                    let label = format!("{m}x{n}x{k} {op_a:?} {op_b:?} {tuning:?}");
                    // `alpha` times an entry of `B` overflows, and `alpha` times the sum
                    // of the products is `k * 2^300`.
                    let mut ops = Operands::new(
                        op_a,
                        op_b,
                        m,
                        n,
                        k,
                        1,
                        |_, _| 2f64.powi(-900),
                        |_, _| large,
                        |_, _| 2f64.powi(300),
                    );
                    ops.multiply(tuning, op_a, op_b, m, n, k, large, 1.0);
                    assert!(
                        all_entries_are(&ops, m, n, (k + 1) as f64 * 2f64.powi(300)),
                        "{label}: a large alpha, entry (0, 0) is {:e}",
                        ops.c_at(0, 0)
                    );
                    // `alpha` times an entry of `B` underflows to zero, and `alpha` times
                    // the sum of the products is `k * 2^-300`.
                    let mut ops = Operands::new(
                        op_a,
                        op_b,
                        m,
                        n,
                        k,
                        1,
                        |_, _| 2f64.powi(900),
                        |_, _| small,
                        |_, _| f64::NAN,
                    );
                    ops.multiply(tuning, op_a, op_b, m, n, k, small, 0.0);
                    assert!(
                        all_entries_are(&ops, m, n, k as f64 * 2f64.powi(-300)),
                        "{label}: a small alpha, entry (0, 0) is {:e}",
                        ops.c_at(0, 0)
                    );
                    // An infinite `alpha` times a zero of `B` is a NaN, and an infinite
                    // `alpha` times the sum of the products, which is 1, is an infinity.
                    let mut ops = Operands::new(
                        op_a,
                        op_b,
                        m,
                        n,
                        k,
                        1,
                        |_, _| 1.0,
                        |p, _| if p == 0 { 1.0 } else { 0.0 },
                        |_, _| f64::NAN,
                    );
                    ops.multiply(tuning, op_a, op_b, m, n, k, f64::INFINITY, 0.0);
                    assert!(
                        all_entries_are(&ops, m, n, f64::INFINITY),
                        "{label}: an infinite alpha, entry (0, 0) is {:e}",
                        ops.c_at(0, 0)
                    );
                    assert!(ops.guards_hold(m, n), "{label}: a number outside C changed");
                }
            }
        }
    }
}

#[test]
fn an_empty_sum_follows_the_reference() {
    let (m, n) = (26, 9);
    let nan = f64::NAN;
    // `alpha`, `beta`, the old entry, and the entry after a call with `k == 0`: first for
    // `op(A) = A^T`, where the reference stores `alpha * 0 + beta * C`, and then for
    // `op(A) = A`, where it stores `beta * C`. With `beta == 1` neither writes.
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
    for tuning in &TUNINGS {
        for op_b in OPS {
            for (alpha, beta, old, transposed, plain) in cases {
                for (op_a, want) in [(Op::Trans, transposed), (Op::NoTrans, plain)] {
                    let mut ops = Operands::new(
                        op_a,
                        op_b,
                        m,
                        n,
                        0,
                        1,
                        |_, _| f64::NAN,
                        |_, _| f64::NAN,
                        |_, _| old,
                    );
                    ops.multiply(tuning, op_a, op_b, m, n, 0, alpha, beta);
                    let got = ops.c_at(m - 1, n - 1);
                    let same = if want.is_nan() {
                        (0..m).all(|i| (0..n).all(|j| ops.c_at(i, j).is_nan()))
                    } else {
                        all_entries_are(&ops, m, n, want)
                    };
                    assert!(
                        same,
                        "{op_a:?} {op_b:?} alpha {alpha} beta {beta} old {old}: an entry is \
                         {got:?}, the reference stores {want:?}"
                    );
                    assert!(ops.guards_hold(m, n), "a number outside C changed");
                }
            }
        }
    }
}

#[test]
fn a_zero_sum_is_a_positive_zero() {
    for (m, n, k) in [(1, 1, 1), (7, 3, 5), (24, 8, 9), (26, 9, 11), (50, 17, 19)] {
        for op_a in OPS {
            for op_b in OPS {
                for tuning in &TUNINGS {
                    // An even row of `A` holds negative zeros. An odd row holds 3 and -3
                    // in turn, and a zero at the end of an odd count, so its products
                    // cancel.
                    let mut ops = Operands::new(
                        op_a,
                        op_b,
                        m,
                        n,
                        k,
                        1,
                        |i, p| {
                            if i.is_multiple_of(2) {
                                -0.0
                            } else if !k.is_multiple_of(2) && p == k - 1 {
                                0.0
                            } else if p.is_multiple_of(2) {
                                3.0
                            } else {
                                -3.0
                            }
                        },
                        |_, _| 2.0,
                        |_, _| f64::NAN,
                    );
                    ops.multiply(tuning, op_a, op_b, m, n, k, -1.5, 0.0);
                    assert!(
                        all_entries_are(&ops, m, n, 0.0),
                        "{m}x{n}x{k} {op_a:?} {op_b:?} {tuning:?}: a zero sum times a \
                         negative alpha is not +0"
                    );
                }
            }
        }
    }
}

#[test]
fn every_operation_meets_every_scale_and_offset() {
    // A depth of 1 gives a transposed `A` without an offset the leading dimension 1, and
    // one column of `C` does the same for a transposed `B`.
    let shapes = [
        (1, 1, 1),
        (7, 3, 5),
        (9, 8, 4),
        (24, 8, 16),
        (25, 9, 19),
        (33, 17, 9),
        (50, 15, 3),
        (26, 1, 1),
        (50, 9, 1),
        (30, 1, 7),
    ];
    let mut rng = SplitMix64(0x5eed_0102);
    for (m, n, k) in shapes {
        let case = Integers::new(m, n, k, &mut rng);
        for (alpha, beta) in SCALES {
            let want = case.product(alpha, beta);
            for op_a in OPS {
                for op_b in OPS {
                    for pad in [0, 1, 3] {
                        for tuning in &TUNINGS {
                            let mut ops = case.operands(op_a, op_b, pad);
                            ops.multiply(tuning, op_a, op_b, m, n, k, alpha as f64, beta as f64);
                            let label = format!(
                                "{m}x{n}x{k} {op_a:?} {op_b:?} alpha {alpha} beta {beta} pad {pad} \
                                 {tuning:?}"
                            );
                            assert_integers(&ops, &want, m, n, &label);
                        }
                    }
                }
            }
        }
    }
}

#[cfg(target_pointer_width = "64")]
#[test]
fn a_stride_that_no_step_takes_may_be_any_number() {
    // `A` has one column and `B^T` has one row, so no kernel steps by a leading dimension.
    let huge = 1_usize << 60;
    let mut rng = SplitMix64(0x5eed_0103);
    for (m, n) in [(24, 8), (50, 17), (3, 2)] {
        let a: Vec<f64> = (0..m).map(|_| rng.small() as f64).collect();
        let b: Vec<f64> = (0..n).map(|_| rng.small() as f64).collect();
        let old: Vec<f64> = (0..m * n).map(|_| rng.small() as f64).collect();
        let want: Vec<f64> = (0..m * n)
            .map(|at| 3.0 * old[at] - 2.0 * a[at % m] * b[at / m])
            .collect();
        let mut c = old.clone();
        gemm(
            Op::NoTrans,
            Op::Trans,
            m,
            n,
            1,
            -2.0,
            &a,
            huge,
            &b,
            huge,
            3.0,
            &mut c,
            m,
        );
        assert!(c == want, "{m}x{n}: the checked entry point");
        for tuning in &TUNINGS {
            let mut c = old.clone();
            // SAFETY: `A` holds its one column of `m` numbers, `B` its one column of `n`,
            // and `C` its `m` by `n` numbers.
            unsafe {
                gemm_raw_with(
                    tuning,
                    Op::NoTrans,
                    Op::Trans,
                    m,
                    n,
                    1,
                    -2.0,
                    a.as_ptr(),
                    huge,
                    b.as_ptr(),
                    huge,
                    3.0,
                    c.as_mut_ptr(),
                    m,
                );
            }
            assert!(c == want, "{m}x{n} {tuning:?}");
        }
    }
}
