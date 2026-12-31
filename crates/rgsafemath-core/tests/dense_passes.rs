// MIT License
// Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>

//! `alpha` and the passes of the packed matrix product.
//!
//! The packed product takes one pass for each block of columns of `op(A)`. The
//! documentation states that `alpha` multiplies the finished sum of an entry, and these
//! tests hold the product to that where a pass that multiplied its own sum would differ:
//! a sum that cancels between two passes under an `alpha` that overflows one product, and
//! an infinite `alpha` over passes that add zero to old entries of `C`.

#![allow(clippy::too_many_arguments)]

use rgsafemath_core::dense::{GemmTuning, Op, gemm_raw_with};

/// The value around a result.
const GUARD: f64 = -1234.5;

const OPS: [Op; 2] = [Op::NoTrans, Op::Trans];

/// The default blocks, three sets of small packed blocks whose depths cut the sums of
/// these tests into two to seven passes, and operands where they lie.
const TUNINGS: [GemmTuning; 7] = [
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
        kc: 10,
        mc: 24,
        nc: 8,
        unpacked: 0,
        asm: true,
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

/// Runs `gemm_raw_with` on copies of the operands with one more than the row count as each
/// leading dimension. `a_at` gives `op(A)`, `b_at` gives `op(B)` and every old entry of `C`
/// is `old`. Returns the result by rows.
fn run(
    tuning: &GemmTuning,
    op_a: Op,
    op_b: Op,
    m: usize,
    n: usize,
    k: usize,
    alpha: f64,
    a_at: impl Fn(usize, usize) -> f64,
    b_at: impl Fn(usize, usize) -> f64,
    beta: f64,
    old: f64,
) -> Vec<f64> {
    const PAD: usize = 1;
    let (a, lda) = match op_a {
        Op::NoTrans => stored(m, k, PAD, f64::NAN, &a_at),
        Op::Trans => stored(k, m, PAD, f64::NAN, |p, i| a_at(i, p)),
    };
    let (b, ldb) = match op_b {
        Op::NoTrans => stored(k, n, PAD, f64::NAN, &b_at),
        Op::Trans => stored(n, k, PAD, f64::NAN, |j, p| b_at(p, j)),
    };
    let (mut c, ldc) = stored(m, n, PAD, GUARD, |_, _| old);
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
            a.as_ptr().add(PAD),
            lda,
            b.as_ptr().add(PAD),
            ldb,
            beta,
            c.as_mut_ptr().add(PAD),
            ldc,
        );
    }
    let clean = c.iter().enumerate().all(|(at, value)| {
        let inside = at >= PAD && {
            let rel = at - PAD;
            rel % ldc < m && rel / ldc < n
        };
        inside || value.to_bits() == GUARD.to_bits()
    });
    assert!(
        clean,
        "gemm {op_a:?} {op_b:?} {m}x{n}x{k} {tuning:?}: a number outside C changed"
    );
    let mut result = vec![0.0; m * n];
    for j in 0..n {
        for i in 0..m {
            result[i * n + j] = c[PAD + i + j * ldc];
        }
    }
    result
}

#[test]
fn a_large_alpha_multiplies_a_sum_that_cancels_between_passes() {
    // The first and the last column of `op(A)` hold `2^250`. The first and the last row of
    // `op(B)` hold `2^250`, with a minus sign in the last row of every odd column. The two
    // products of an odd column cancel, and those of an even column add up to `2^501`.
    // `alpha` times one product overflows, so a pass that multiplied its own sum by
    // `alpha` would leave an infinity for the next pass to cancel.
    let alpha = 2f64.powi(600);
    let large = 2f64.powi(250);
    for (m, n, k) in [(1, 2, 2), (5, 3, 7), (26, 9, 11), (50, 17, 19)] {
        let a_at = |_: usize, p: usize| if p == 0 || p == k - 1 { large } else { 0.0 };
        let b_at = |p: usize, j: usize| {
            if p == 0 {
                large
            } else if p == k - 1 {
                if j.is_multiple_of(2) { large } else { -large }
            } else {
                0.0
            }
        };
        for tuning in &TUNINGS {
            for op_a in OPS {
                for op_b in OPS {
                    for (beta, old) in [(0.0, f64::NAN), (1.0, 3.0), (2.0, 3.0)] {
                        let got = run(tuning, op_a, op_b, m, n, k, alpha, a_at, b_at, beta, old);
                        for i in 0..m {
                            for j in 0..n {
                                let want = if j.is_multiple_of(2) {
                                    f64::INFINITY
                                } else if beta == 0.0 {
                                    0.0
                                } else {
                                    beta * old
                                };
                                let value = got[i * n + j];
                                assert!(
                                    value.to_bits() == want.to_bits(),
                                    "gemm {op_a:?} {op_b:?} {m}x{n}x{k} beta {beta} {tuning:?}: \
                                     entry ({i}, {j}) is {value:e}, alpha times the finished \
                                     sum gives {want:e}"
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
fn an_infinite_alpha_meets_old_entries_after_passes_of_zero() {
    // Only the first row of `op(B)` holds numbers other than zero, so every later pass
    // adds a sum of zero. The finished sum of every entry is 1, and an infinite `alpha`
    // times it is an infinity whatever the old entry adds.
    let b_at = |p: usize, _: usize| if p == 0 { 1.0 } else { 0.0 };
    for (m, n, k) in [(1, 1, 2), (5, 3, 7), (26, 9, 11), (50, 17, 19)] {
        for tuning in &TUNINGS {
            for op_a in OPS {
                for op_b in OPS {
                    for (alpha, beta, old) in [
                        (f64::INFINITY, 1.0, 2.0),
                        (f64::INFINITY, -0.5, 2.0),
                        (f64::NEG_INFINITY, 1.0, 2.0),
                        (f64::NEG_INFINITY, 0.0, f64::NAN),
                    ] {
                        let got = run(
                            tuning,
                            op_a,
                            op_b,
                            m,
                            n,
                            k,
                            alpha,
                            |_, _| 1.0,
                            b_at,
                            beta,
                            old,
                        );
                        assert!(
                            got.iter().all(|&value| value == alpha),
                            "gemm {op_a:?} {op_b:?} {m}x{n}x{k} alpha {alpha} beta {beta} \
                             {tuning:?}: entry (0, 0) is {:e}",
                            got[0]
                        );
                    }
                }
            }
        }
    }
}
