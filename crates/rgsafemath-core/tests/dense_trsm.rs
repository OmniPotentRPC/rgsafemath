// MIT License
// Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>

//! The triangular solve with many right-hand sides under every tuning.
//!
//! All sixteen cases of side, triangle, operation and diagonal run on shapes that put a
//! strip boundary, a solve kernel of every width, a block boundary and a matrix product
//! between two blocks at every place of a small system. A solution of small integers and
//! a triangle of small integers with powers of two on the diagonal make every partial sum
//! exact, so any order of the subtractions gives the integer solution. Operands of
//! arbitrary doubles are held to the documented bound on the residual, which a sum in
//! twice the working precision measures. The entries of `A` that the routine may not read
//! hold NaN: the other triangle, and the diagonal of a unit triangle. The numbers around
//! `B` hold a guard value that has to survive.

#![allow(clippy::too_many_arguments)]

use rgsafemath_core::dense::{Diag, GemmTuning, Op, Side, TrsmTuning, Uplo, trsm, trsm_raw_with};

/// The value around a right-hand side.
const GUARD: f64 = -1234.5;

/// Small packed blocks for the products between the blocks of a solve.
const SMALL: GemmTuning = GemmTuning {
    kc: 3,
    mc: 24,
    nc: 8,
    unpacked: 0,
    asm: false,
    avx512: true,
};

/// Products where the operands lie.
const IN_PLACE: GemmTuning = GemmTuning {
    kc: 256,
    mc: 288,
    nc: 4096,
    unpacked: usize::MAX,
    asm: true,
    avx512: true,
};

/// The default blocks, blocks around the eight columns of a solve kernel, every system by
/// itself, and block sizes outside the limits, which the routine brings back inside them.
const TUNINGS: [TrsmTuning; 9] = [
    TrsmTuning::DEFAULT,
    // One column a block: every product of two columns is a matrix product.
    TrsmTuning {
        leaf: 1,
        few: 0,
        row_block: 1,
        gemm: SMALL,
    },
    // Blocks below the width of a solve kernel.
    TrsmTuning {
        leaf: 5,
        few: 0,
        row_block: 3,
        gemm: IN_PLACE,
    },
    // Blocks of one solve kernel.
    TrsmTuning {
        leaf: 8,
        few: 0,
        row_block: 8,
        gemm: GemmTuning {
            kc: 5,
            mc: 48,
            nc: 16,
            unpacked: 0,
            asm: true,
            avx512: true,
        },
    },
    // Blocks of three solve kernels and a part of a fourth.
    TrsmTuning {
        leaf: 27,
        few: 0,
        row_block: 5,
        gemm: SMALL,
    },
    // Every system by itself, three columns at a time.
    TrsmTuning {
        leaf: 16,
        few: usize::MAX,
        row_block: 3,
        gemm: GemmTuning::DEFAULT,
    },
    // Every system by itself, sixteen columns at a time.
    TrsmTuning {
        leaf: 128,
        few: usize::MAX,
        row_block: 16,
        gemm: SMALL,
    },
    TrsmTuning {
        leaf: usize::MAX,
        few: 4,
        row_block: usize::MAX,
        gemm: GemmTuning::DEFAULT,
    },
    TrsmTuning {
        leaf: 0,
        few: 9,
        row_block: 0,
        gemm: IN_PLACE,
    },
];

/// One of the sixteen cases of the solve.
#[derive(Clone, Copy, Debug)]
struct Case {
    side: Side,
    uplo: Uplo,
    op: Op,
    diag: Diag,
}

impl Case {
    /// The shape of `B` for a triangle of order `order` and `count` systems.
    fn shape(self, order: usize, count: usize) -> (usize, usize) {
        match self.side {
            Side::Left => (order, count),
            Side::Right => (count, order),
        }
    }

    /// The order of `A` for an `m` by `n` matrix `B`.
    fn order(self, m: usize, n: usize) -> usize {
        match self.side {
            Side::Left => m,
            Side::Right => n,
        }
    }

    /// Whether the routine may read the stored entry `(i, j)` of `A`.
    fn reads(self, i: usize, j: usize) -> bool {
        match i.cmp(&j) {
            std::cmp::Ordering::Equal => self.diag == Diag::NonUnit,
            std::cmp::Ordering::Less => self.uplo == Uplo::Upper,
            std::cmp::Ordering::Greater => self.uplo == Uplo::Lower,
        }
    }

    /// Whether `op(A)` is upper triangular.
    fn upper(self) -> bool {
        (self.uplo == Uplo::Upper) == (self.op == Op::NoTrans)
    }
}

/// The sixteen cases.
fn cases() -> Vec<Case> {
    let mut all = Vec::new();
    for side in [Side::Left, Side::Right] {
        for uplo in [Uplo::Upper, Uplo::Lower] {
            for op in [Op::NoTrans, Op::Trans] {
                for diag in [Diag::NonUnit, Diag::Unit] {
                    all.push(Case {
                        side,
                        uplo,
                        op,
                        diag,
                    });
                }
            }
        }
    }
    all
}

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

/// Runs `trsm_raw_with` on copies of the operands with `pad` more than the row count as
/// each leading dimension. `a_at` gives the stored `A`, and the entries that the routine
/// may not read hold NaN. Returns `X` by rows.
fn run(
    tuning: &TrsmTuning,
    case: Case,
    m: usize,
    n: usize,
    alpha: f64,
    a_at: impl Fn(usize, usize) -> f64,
    b_at: impl Fn(usize, usize) -> f64,
    pad: usize,
) -> Vec<f64> {
    let order = case.order(m, n);
    let (a, lda) = stored(order, order, pad, f64::NAN, |i, j| {
        if case.reads(i, j) {
            a_at(i, j)
        } else {
            f64::NAN
        }
    });
    let (mut b, ldb) = stored(m, n, pad, GUARD, b_at);
    // SAFETY: `stored` sized both buffers for these shapes and leading dimensions.
    unsafe {
        trsm_raw_with(
            tuning,
            case.side,
            case.uplo,
            case.op,
            case.diag,
            m,
            n,
            alpha,
            a.as_ptr().add(pad),
            lda,
            b.as_mut_ptr().add(pad),
            ldb,
        );
    }
    let clean = b.iter().enumerate().all(|(at, value)| {
        let inside = at >= pad && {
            let rel = at - pad;
            rel % ldb < m && rel / ldb < n
        };
        inside || value.to_bits() == GUARD.to_bits()
    });
    assert!(
        clean,
        "trsm {case:?} {m}x{n} {tuning:?}: a number outside the matrix changed"
    );
    let mut result = vec![0.0; m * n];
    for j in 0..n {
        for i in 0..m {
            result[i * n + j] = b[pad + i + j * ldb];
        }
    }
    result
}

/// `op(A)` by rows for the stored entries `a_at`: 1 on the diagonal of a unit triangle and
/// zero outside the triangle.
fn operand(case: Case, order: usize, a_at: impl Fn(usize, usize) -> f64) -> Vec<f64> {
    let mut full = vec![0.0; order * order];
    for i in 0..order {
        for j in 0..order {
            let (si, sj) = match case.op {
                Op::NoTrans => (i, j),
                Op::Trans => (j, i),
            };
            full[i * order + j] = if si == sj && case.diag == Diag::Unit {
                1.0
            } else if case.reads(si, sj) {
                a_at(si, sj)
            } else {
                0.0
            };
        }
    }
    full
}

/// `op(A) * X` on the left side and `X * op(A)` on the right side, by rows. `full` holds
/// `op(A)` and `x` an `m` by `n` matrix, both by rows.
fn product(case: Case, m: usize, n: usize, full: &[f64], x: &[f64]) -> Vec<f64> {
    let mut b = vec![0.0; m * n];
    for i in 0..m {
        for j in 0..n {
            let mut sum = 0.0;
            match case.side {
                Side::Left => {
                    for p in 0..m {
                        sum += full[i * m + p] * x[p * n + j];
                    }
                }
                Side::Right => {
                    for p in 0..n {
                        sum += x[i * n + p] * full[p * n + j];
                    }
                }
            }
            b[i * n + j] = sum;
        }
    }
    b
}

/// Solves `op(A) * X = B` or `X * op(A) = B` one number at a time, as the definition
/// reads: an unknown is its number of `B` less the products of the unknowns before it,
/// over its diagonal entry. `full` holds `op(A)` by rows, and `X` replaces the `B` in `b`.
fn naive(case: Case, m: usize, n: usize, full: &[f64], b: &mut [f64]) {
    let order = case.order(m, n);
    let unit = case.diag == Diag::Unit;
    match case.side {
        Side::Left => {
            // Row `i` of `op(A)` times a column of `X`. A lower triangle starts at row 0.
            let place = |step: usize| {
                if case.upper() { order - 1 - step } else { step }
            };
            for c in 0..n {
                for step in 0..order {
                    let i = place(step);
                    let mut sum = b[i * n + c];
                    for earlier in 0..step {
                        let p = place(earlier);
                        sum -= full[i * order + p] * b[p * n + c];
                    }
                    b[i * n + c] = if unit { sum } else { sum / full[i * order + i] };
                }
            }
        }
        Side::Right => {
            // A row of `X` times column `j` of `op(A)`. An upper triangle starts at
            // column 0.
            let place = |step: usize| {
                if case.upper() { step } else { order - 1 - step }
            };
            for r in 0..m {
                for step in 0..order {
                    let j = place(step);
                    let mut sum = b[r * n + j];
                    for earlier in 0..step {
                        let p = place(earlier);
                        sum -= b[r * n + p] * full[p * order + j];
                    }
                    b[r * n + j] = if unit { sum } else { sum / full[j * order + j] };
                }
            }
        }
    }
}

/// Whether two numbers are the same number, or both a NaN.
fn same(a: f64, b: f64) -> bool {
    a == b || (a.is_nan() && b.is_nan())
}

/// A triangle of order `order` by rows: small integers, and powers of two of either sign
/// on the diagonal, so that a solve of integers divides exactly.
fn integer_triangle(rng: &mut SplitMix64, order: usize) -> Vec<f64> {
    const DIAGONALS: [f64; 8] = [1.0, -2.0, 4.0, -0.5, 0.25, 2.0, -1.0, 0.5];
    (0..order * order)
        .map(|at| {
            if at / order == at % order {
                DIAGONALS[(rng.next() % 8) as usize]
            } else {
                rng.small() as f64
            }
        })
        .collect()
}

/// Solves every case of the shapes for a solution of small integers under the default
/// tuning and a third of the others, and holds every number to `alpha` times the solution.
fn exact_solutions(seed: u64, orders: &[usize], systems: &[usize]) {
    let alphas = [1.0, -1.0, 2.0, 3.0, -0.5, 0.25];
    let mut rng = SplitMix64(seed);
    let mut round = 0;
    for &order in orders {
        let a = integer_triangle(&mut rng, order);
        let a_at = |i: usize, j: usize| a[i * order + j];
        for &count in systems {
            for case in cases() {
                let (m, n) = case.shape(order, count);
                let x: Vec<f64> = (0..m * n).map(|_| rng.small() as f64).collect();
                let full = operand(case, order, a_at);
                let b = product(case, m, n, &full, &x);
                let alpha = alphas[round % alphas.len()];
                let pad = round % 3;
                for (turn, tuning) in TUNINGS.iter().enumerate() {
                    if turn != 0 && !(turn + round).is_multiple_of(3) {
                        continue;
                    }
                    let got = run(tuning, case, m, n, alpha, a_at, |i, j| b[i * n + j], pad);
                    for i in 0..m {
                        for j in 0..n {
                            let want = alpha * x[i * n + j];
                            let value = got[i * n + j];
                            assert!(
                                value == want,
                                "trsm {case:?} {m}x{n} alpha {alpha} {tuning:?}: entry \
                                 ({i}, {j}) is {value}, the solution is {want}"
                            );
                        }
                    }
                }
                round += 1;
            }
        }
    }
}

#[test]
fn integer_solutions_are_exact_under_every_tuning() {
    exact_solutions(
        0x7a5e_0101,
        &[1, 2, 3, 5, 7, 8, 9, 15, 16, 17, 23, 24, 25, 33, 41, 64, 67],
        &[1, 2, 3, 4, 5, 8, 9, 16, 17, 24, 25, 31, 49],
    );
}

#[test]
fn integer_solutions_are_exact_across_the_blocks_of_a_large_triangle() {
    // Orders above the 128 columns of a default block, which the solve halves once and
    // twice.
    exact_solutions(0x7a5e_0102, &[129, 136, 200, 263], &[3, 24, 31]);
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

    /// The distance of this sum from `alpha * b`.
    fn distance(&self, alpha: f64, b: f64) -> f64 {
        let (scaled, scaled_err) = two_prod(alpha, b);
        let (hi, hi_err) = two_sum(self.hi, -scaled);
        (hi + (hi_err + (self.lo - scaled_err))).abs()
    }
}

#[test]
fn the_residual_stays_inside_the_bound_under_every_tuning() {
    const U: f64 = f64::EPSILON / 2.0;
    let alphas = [1.0, 0.3, -1.7, -1.0, 2.5];
    let shapes = [
        (1, 1),
        (1, 9),
        (2, 3),
        (7, 5),
        (9, 26),
        (24, 24),
        (33, 7),
        (40, 2),
        (61, 30),
        (130, 9),
        (150, 3),
        (263, 25),
    ];
    let mut rng = SplitMix64(0x7a5e_0103);
    let mut round = 0;
    for (order, count) in shapes {
        // A diagonal of magnitude 1 to 8 and entries below a quarter beside it: a solution
        // grows by at most a factor of 1.25 for each column, so nothing overflows.
        let a: Vec<f64> = (0..order * order)
            .map(|at| {
                if at / order == at % order {
                    2.0 * rng.wide(1)
                } else {
                    rng.wide(2) / 32.0
                }
            })
            .collect();
        let a_at = |i: usize, j: usize| a[i * order + j];
        let gamma = (order + 1) as f64 * U / (1.0 - (order + 1) as f64 * U);
        for case in cases() {
            let (m, n) = case.shape(order, count);
            let b: Vec<f64> = (0..m * n).map(|_| rng.wide(8)).collect();
            let full = operand(case, order, a_at);
            let alpha: f64 = alphas[round % alphas.len()];
            for (turn, tuning) in TUNINGS.iter().enumerate() {
                if turn != 0 && !(turn + round).is_multiple_of(3) {
                    continue;
                }
                let got = run(tuning, case, m, n, alpha, a_at, |i, j| b[i * n + j], 1);
                for i in 0..m {
                    for j in 0..n {
                        // The entries of `op(A)` that meet entry `(i, j)` of the product:
                        // a row of the triangle on the left side, a column on the right.
                        let mut sum = Wide::default();
                        let mut size = 0.0;
                        match case.side {
                            Side::Left => {
                                let span = if case.upper() { i..m } else { 0..i + 1 };
                                for p in span {
                                    sum.add_product(full[i * m + p], got[p * n + j]);
                                    size += (full[i * m + p] * got[p * n + j]).abs();
                                }
                            }
                            Side::Right => {
                                let span = if case.upper() { 0..j + 1 } else { j..n };
                                for p in span {
                                    sum.add_product(got[i * n + p], full[p * n + j]);
                                    size += (got[i * n + p] * full[p * n + j]).abs();
                                }
                            }
                        }
                        let size = size + (alpha * b[i * n + j]).abs();
                        let error = sum.distance(alpha, b[i * n + j]);
                        assert!(
                            error <= gamma * size * (1.0 + 1e-9),
                            "trsm {case:?} {m}x{n} alpha {alpha} {tuning:?}: the residual of \
                             entry ({i}, {j}) is {error:e}, the bound is {:e}",
                            gamma * size
                        );
                    }
                }
            }
            round += 1;
        }
    }
}

/// Solves the cases with a stored diagonal for a triangle of small integers times `scale`
/// and a solution of small integers times `unit`, and holds every number to the solution.
/// `reach` bounds the integers beside the diagonal, and the diagonal is `scale` of either
/// sign.
fn scaled_solutions(seed: u64, scale: f64, reach: u64, unit: f64) {
    let mut rng = SplitMix64(seed);
    let mut round = 0;
    for order in [1, 5, 9, 24, 40] {
        let a: Vec<f64> = (0..order * order)
            .map(|at| {
                let bits = rng.next();
                if at / order == at % order {
                    if bits & 1 == 0 { scale } else { -scale }
                } else {
                    scale * ((bits % (2 * reach + 1)) as f64 - reach as f64)
                }
            })
            .collect();
        let a_at = |i: usize, j: usize| a[i * order + j];
        for count in [1, 3, 8, 25] {
            for case in cases() {
                if case.diag == Diag::Unit {
                    continue;
                }
                let (m, n) = case.shape(order, count);
                let x: Vec<f64> = (0..m * n).map(|_| unit * rng.small() as f64).collect();
                let full = operand(case, order, a_at);
                let b = product(case, m, n, &full, &x);
                let tuning = &TUNINGS[round % TUNINGS.len()];
                round += 1;
                let got = run(tuning, case, m, n, 1.0, a_at, |i, j| b[i * n + j], 1);
                for i in 0..m {
                    for j in 0..n {
                        let want = x[i * n + j];
                        let value = got[i * n + j];
                        assert!(
                            value == want,
                            "trsm {case:?} {m}x{n} scale {scale:e} {tuning:?}: entry \
                             ({i}, {j}) is {value:e}, the solution is {want:e}"
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn a_subnormal_diagonal_divides_exactly() {
    // `2^-1040`, whose reciprocal overflows. Every product is an integer times that
    // number, which a subnormal double holds exactly.
    scaled_solutions(0x7a5e_0104, f64::from_bits(1 << 34), 7, 1.0);
}

#[test]
fn a_diagonal_with_a_subnormal_reciprocal_divides_exactly() {
    // `2^1023`, whose reciprocal is subnormal. The solution holds integers times `2^-60`,
    // so no product overflows.
    scaled_solutions(
        0x7a5e_0105,
        f64::from_bits(0x7fe0_0000_0000_0000),
        1,
        f64::from_bits(0x3c30_0000_0000_0000),
    );
}

#[test]
fn a_zero_on_the_diagonal_gives_the_infinities_of_the_definition() {
    let mut rng = SplitMix64(0x7a5e_0106);
    let mut round = 0;
    for order in [1, 4, 9, 20, 33] {
        let mut a = integer_triangle(&mut rng, order);
        let zero = order / 2;
        a[zero * order + zero] = 0.0;
        let a_at = |i: usize, j: usize| a[i * order + j];
        for count in [1, 3, 9, 26] {
            for case in cases() {
                if case.diag == Diag::Unit {
                    continue;
                }
                let (m, n) = case.shape(order, count);
                let x: Vec<f64> = (0..m * n).map(|_| rng.small() as f64).collect();
                let full = operand(case, order, a_at);
                let mut b = product(case, m, n, &full, &x);
                // The equation with the zero gets -1, 0 or 1 more on its right-hand side,
                // by its system: its unknown is then a quotient by zero of each sign and a
                // zero over zero.
                for system in 0..count {
                    let more = (system % 3) as f64 - 1.0;
                    match case.side {
                        Side::Left => b[zero * n + system] += more,
                        Side::Right => b[system * n + zero] += more,
                    }
                }
                let mut want = b.clone();
                naive(case, m, n, &full, &mut want);
                let tuning = &TUNINGS[round % TUNINGS.len()];
                round += 1;
                let got = run(tuning, case, m, n, 1.0, a_at, |i, j| b[i * n + j], 1);
                for i in 0..m {
                    for j in 0..n {
                        let value = got[i * n + j];
                        assert!(
                            same(value, want[i * n + j]),
                            "trsm {case:?} {m}x{n} {tuning:?}: entry ({i}, {j}) is {value}, \
                             the definition gives {}",
                            want[i * n + j]
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn a_nan_stays_inside_its_system() {
    let mut rng = SplitMix64(0x7a5e_0107);
    let mut round = 0;
    for (order, count) in [(1, 9), (5, 3), (9, 25), (24, 8), (33, 26), (40, 49)] {
        let a = integer_triangle(&mut rng, order);
        let a_at = |i: usize, j: usize| a[i * order + j];
        for case in cases() {
            let (m, n) = case.shape(order, count);
            let x: Vec<f64> = (0..m * n).map(|_| rng.small() as f64).collect();
            let full = operand(case, order, a_at);
            let mut b = product(case, m, n, &full, &x);
            // One NaN on the right-hand side: the numbers of its system that are solved
            // from its equation on are NaN, and every other number is the solution.
            b[(m / 2) * n + n / 2] = f64::NAN;
            let mut want = b.clone();
            naive(case, m, n, &full, &mut want);
            let lost = want.iter().filter(|value| value.is_nan()).count();
            assert!(lost > 0 && lost < m * n);
            for turn in 0..3 {
                let tuning = &TUNINGS[(round + 3 * turn) % TUNINGS.len()];
                let got = run(tuning, case, m, n, 1.0, a_at, |i, j| b[i * n + j], 2);
                for i in 0..m {
                    for j in 0..n {
                        let value = got[i * n + j];
                        assert!(
                            same(value, want[i * n + j]),
                            "trsm {case:?} {m}x{n} {tuning:?}: entry ({i}, {j}) is {value}, \
                             the definition gives {}",
                            want[i * n + j]
                        );
                    }
                }
            }
            round += 1;
        }
    }
}

#[test]
fn a_zero_alpha_reads_neither_operand() {
    for (m, n) in [(1, 1), (3, 5), (9, 2), (25, 26)] {
        for case in cases() {
            for alpha in [0.0, -0.0] {
                for tuning in [&TUNINGS[0], &TUNINGS[5]] {
                    let got = run(
                        tuning,
                        case,
                        m,
                        n,
                        alpha,
                        |_, _| f64::NAN,
                        |_, _| f64::NAN,
                        1,
                    );
                    assert!(
                        got.iter().all(|value| value.to_bits() == 0),
                        "trsm {case:?} {m}x{n} alpha {alpha} {tuning:?}: a number of the \
                         result is not a positive zero"
                    );
                }
            }
        }
    }
}

#[test]
fn an_empty_right_hand_side_is_left_alone() {
    for (m, n) in [(0, 0), (0, 4), (4, 0)] {
        for case in cases() {
            // `run` holds every number around the empty matrix to the guard.
            let got = run(
                &TrsmTuning::DEFAULT,
                case,
                m,
                n,
                f64::NAN,
                |_, _| f64::NAN,
                |_, _| 1.0,
                2,
            );
            assert!(got.is_empty());
        }
    }
}

#[test]
fn the_slices_solve_a_small_system_on_each_side() {
    // [2 0]   [1]   [2]
    // [1 4] * [2] = [9]
    let lower = [2.0, 1.0, 0.0, 4.0];
    let mut b = [2.0, 9.0];
    trsm(
        Side::Left,
        Uplo::Lower,
        Op::NoTrans,
        Diag::NonUnit,
        2,
        1,
        1.0,
        &lower,
        2,
        &mut b,
        2,
    );
    assert_eq!(b, [1.0, 2.0]);
    //         [2 1]
    // [1 2] * [0 4] = [2 9], with the upper triangle as the transpose of the lower one.
    let mut b = [2.0, 9.0];
    trsm(
        Side::Right,
        Uplo::Lower,
        Op::Trans,
        Diag::NonUnit,
        1,
        2,
        1.0,
        &lower,
        2,
        &mut b,
        1,
    );
    assert_eq!(b, [1.0, 2.0]);
    // A unit triangle leaves the stored diagonal alone, and `alpha` scales the result:
    // [1 0]   [-4]        [2]
    // [1 1] * [-2] = -2 * [3]
    let unit = [f64::NAN, 1.0, f64::NAN, f64::NAN];
    let mut b = [2.0, 3.0];
    trsm(
        Side::Left,
        Uplo::Lower,
        Op::NoTrans,
        Diag::Unit,
        2,
        1,
        -2.0,
        &unit,
        2,
        &mut b,
        2,
    );
    assert_eq!(b, [-4.0, -2.0]);
}

#[test]
#[should_panic(expected = "dense::trsm: A holds 3 numbers, below 4")]
fn a_short_triangle_is_refused() {
    let a = [1.0; 3];
    let mut b = [1.0; 2];
    trsm(
        Side::Left,
        Uplo::Upper,
        Op::NoTrans,
        Diag::NonUnit,
        2,
        1,
        1.0,
        &a,
        2,
        &mut b,
        2,
    );
}

#[test]
#[should_panic(expected = "dense::trsm: B holds 3 numbers, below 4")]
fn a_short_right_hand_side_is_refused() {
    let a = [1.0; 4];
    let mut b = [1.0; 3];
    trsm(
        Side::Right,
        Uplo::Upper,
        Op::NoTrans,
        Diag::NonUnit,
        2,
        2,
        1.0,
        &a,
        2,
        &mut b,
        2,
    );
}

#[test]
#[should_panic(expected = "dense::trsm: the leading dimension of A is 1, below its 2 rows")]
fn a_leading_dimension_below_the_order_is_refused() {
    let a = [1.0; 4];
    let mut b = [1.0; 2];
    trsm(
        Side::Left,
        Uplo::Lower,
        Op::Trans,
        Diag::Unit,
        2,
        1,
        1.0,
        &a,
        1,
        &mut b,
        2,
    );
}

/// The exception flags of the processor around a solve.
#[cfg(target_arch = "x86_64")]
mod flags {
    use core::arch::asm;

    use super::*;

    /// The invalid flag among the exception flags of MXCSR.
    const INVALID: u32 = 1;

    /// The six exception flags of MXCSR.
    const FLAGS: u32 = 0x3f;

    /// The MXCSR register of this thread.
    fn mxcsr() -> u32 {
        let mut value = 0_u32;
        // SAFETY: `stmxcsr` stores the register in the four bytes at the address.
        unsafe {
            asm!(
                "stmxcsr dword ptr [{at}]",
                at = in(reg) &raw mut value,
                options(nostack, preserves_flags),
            );
        }
        value
    }

    /// Clears the exception flags of MXCSR and keeps its control bits.
    fn clear_flags() {
        let value = mxcsr() & !FLAGS;
        // SAFETY: `ldmxcsr` loads the register from the four bytes at the address, and the
        // value keeps the rounding mode and the exception masks. The block claims no more
        // than that it leaves the stack alone, so no load or store moves across it.
        unsafe {
            asm!(
                "ldmxcsr dword ptr [{at}]",
                at = in(reg) &raw const value,
                options(nostack),
            );
        }
    }

    #[test]
    fn an_infinity_in_an_operand_raises_no_invalid_flag() {
        let shapes = [
            (1, 9),
            (2, 3),
            (3, 1),
            (8, 24),
            (9, 7),
            (17, 25),
            (25, 3),
            (40, 49),
        ];
        for (order, count) in shapes {
            // A positive diagonal and negative entries beside it: an unknown is a sum of
            // positive terms over a positive number, so an infinity meets neither a zero
            // nor an infinity of the other sign.
            let finite = |i: usize, j: usize| {
                if i == j {
                    1.0 + (i % 4) as f64
                } else {
                    -(1.0 + ((i + 2 * j) % 3) as f64) / 16.0
                }
            };
            let half = order / 2;
            for case in cases() {
                let (m, n) = case.shape(order, count);
                // The stored entry beside the diagonal that turns infinite.
                let beside = match case.uplo {
                    Uplo::Upper => (half.saturating_sub(1), half),
                    Uplo::Lower => (half, half.saturating_sub(1)),
                };
                // An infinity on the right-hand side, then one in the triangle.
                for in_b in [true, false] {
                    if !in_b && order < 2 {
                        continue;
                    }
                    let a_at = |i: usize, j: usize| {
                        if !in_b && (i, j) == beside {
                            f64::NEG_INFINITY
                        } else {
                            finite(i, j)
                        }
                    };
                    let b_at = |i: usize, j: usize| {
                        if in_b && (i, j) == (m / 2, n / 2) {
                            f64::INFINITY
                        } else {
                            1.0 + ((3 * i + j) % 7) as f64
                        }
                    };
                    let full = operand(case, order, a_at);
                    let mut want: Vec<f64> = (0..m * n).map(|at| b_at(at / n, at % n)).collect();
                    naive(case, m, n, &full, &mut want);
                    for tuning in [&TUNINGS[0], &TUNINGS[4], &TUNINGS[5]] {
                        let (a, lda) = stored(order, order, 1, f64::NAN, |i, j| {
                            if case.reads(i, j) {
                                a_at(i, j)
                            } else {
                                f64::NAN
                            }
                        });
                        let (mut b, ldb) = stored(m, n, 1, GUARD, b_at);
                        clear_flags();
                        // SAFETY: `stored` sized both buffers for these shapes and leading
                        // dimensions.
                        unsafe {
                            trsm_raw_with(
                                tuning,
                                case.side,
                                case.uplo,
                                case.op,
                                case.diag,
                                m,
                                n,
                                1.0,
                                a.as_ptr().add(1),
                                lda,
                                b.as_mut_ptr().add(1),
                                ldb,
                            );
                        }
                        let valid = mxcsr() & INVALID == 0;
                        assert!(
                            valid,
                            "trsm {case:?} {m}x{n} {tuning:?}: an infinity in {} raised the \
                             invalid flag",
                            if in_b { "B" } else { "A" }
                        );
                        for i in 0..m {
                            for j in 0..n {
                                let value = b[1 + i + j * ldb];
                                let expected = want[i * n + j];
                                let close = if expected.is_finite() {
                                    (value - expected).abs() <= 1e-10 * expected.abs()
                                } else {
                                    value == expected
                                };
                                assert!(
                                    close,
                                    "trsm {case:?} {m}x{n} {tuning:?}: entry ({i}, {j}) is \
                                     {value}, the definition gives {expected}"
                                );
                            }
                        }
                    }
                }
            }
        }
    }
}
