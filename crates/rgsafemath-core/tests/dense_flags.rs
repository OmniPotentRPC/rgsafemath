// MIT License
// Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>

//! The invalid-operation flag of the plain dense routines.
//!
//! An infinity among the numbers of an operand, or an infinite `alpha`, gives infinities
//! and no NaN while every product has two nonzero factors. A register with fewer than
//! eight live numbers carries zeros in the rest, and an infinity times such a zero is an
//! invalid operation: it sets the invalid flag of the MXCSR register even though no result
//! shows the NaN. The routines move such a register back onto live numbers, or give it no
//! factor but zero in those places, so the flag stays clear on every path. The rank-k
//! update holds the same for the triangle that it does not write.

#![cfg(target_arch = "x86_64")]

use core::arch::asm;
use core::hint::black_box;

use rgsafemath_core::dense::{
    GemmTuning, GemvTuning, Op, Uplo, axpy, gemm_raw_with, gemv_raw_with, scal, syrk_raw,
    syrk_raw_with,
};

/// The invalid-operation flag of MXCSR.
const INVALID: u32 = 1;
/// The six exception flags of MXCSR.
const FLAGS: u32 = 0x3f;

const OPS: [Op; 2] = [Op::NoTrans, Op::Trans];
const TRIANGLES: [Uplo; 2] = [Uplo::Upper, Uplo::Lower];

/// A result that is stored, one that is added to, and one that is scaled first.
const BETAS: [f64; 3] = [0.0, 1.0, -1.0];

/// The kernels of the matrix product: the default choice, small packed blocks through the
/// assembly tile and through the tiles in Rust, and operands where they lie.
const GEMM_TUNINGS: [GemmTuning; 6] = [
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

/// The kernels of `A * x`: the default choice, strips for every shape with 1, 5 and the
/// most columns in a pass, and the column kernels for every shape.
const GEMV_TUNINGS: [GemvTuning; 5] = [
    GemvTuning::DEFAULT,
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
        block_cols: usize::MAX,
    },
    GemvTuning {
        strip_rows: 0,
        block_cols: 0,
    },
];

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

/// Runs `call` from cleared exception flags. Returns its value and whether the invalid
/// flag stayed clear.
fn checked<T>(call: impl FnOnce() -> T) -> (T, bool) {
    clear_flags();
    let value = call();
    (value, mxcsr() & INVALID == 0)
}

/// Runs `call` from cleared exception flags. Returns whether the invalid flag stayed clear.
fn stays_valid(call: impl FnOnce()) -> bool {
    checked(call).1
}

/// A positive entry for each place of a matrix or a vector.
fn positive(at: usize) -> f64 {
    1.0 + (at % 7) as f64
}

#[test]
fn the_flag_shows_an_infinity_times_a_zero() {
    // The check of this file: a product that is invalid sets the flag that the tests read.
    // The operands and the product pass through `black_box`, which keeps the
    // multiplication between the two reads of the register.
    let times = |factor: f64| black_box(black_box(f64::INFINITY) * black_box(factor));
    let (product, valid) = checked(|| times(0.0));
    assert!(product.is_nan() && !valid);
    let (product, valid) = checked(|| times(2.0));
    assert!(product == f64::INFINITY && valid);
}

#[test]
fn scal_and_axpy_with_an_infinite_factor_raise_nothing() {
    for n in [1, 3, 7, 8, 9, 15, 17, 31, 33, 63, 65, 100] {
        let x: Vec<f64> = (0..n).map(positive).collect();
        let mut scaled = x.clone();
        assert!(
            stays_valid(|| scal(f64::INFINITY, &mut scaled)),
            "scal at n = {n} raised the invalid flag"
        );
        assert!(
            scaled.iter().all(|&v| v == f64::INFINITY),
            "scal at n = {n}"
        );
        let mut y = vec![2.0; n];
        assert!(
            stays_valid(|| axpy(f64::NEG_INFINITY, &x, &mut y)),
            "axpy at n = {n} raised the invalid flag"
        );
        assert!(y.iter().all(|&v| v == f64::NEG_INFINITY), "axpy at n = {n}");
    }
}

#[test]
fn a_matrix_vector_product_with_an_infinity_raises_nothing() {
    for m in [1, 3, 7, 8, 9, 15, 17, 33, 63, 64, 65, 73, 130] {
        for n in [1, 2, 3, 5, 8, 9, 17] {
            let a: Vec<f64> = (0..m * n).map(positive).collect();
            for tuning in &GEMV_TUNINGS {
                for beta in BETAS {
                    for (incx, incy) in [(1, 1), (2, 3)] {
                        let label =
                            format!("{m}x{n} beta {beta} steps {incx} and {incy} {tuning:?}");
                        // `A * x` with an infinity in `x`. The numbers between those of a
                        // vector are finite.
                        let mut x = vec![1.5; (n - 1) * incx + 1];
                        x[n / 2 * incx] = f64::INFINITY;
                        let mut y = vec![2.0; (m - 1) * incy + 1];
                        // SAFETY: `a` holds `m * n` numbers, `x` holds `n` at its step and
                        // `y` holds `m` at its step.
                        let valid = stays_valid(|| unsafe {
                            gemv_raw_with(
                                tuning,
                                Op::NoTrans,
                                m,
                                n,
                                1.0,
                                a.as_ptr(),
                                m,
                                x.as_ptr(),
                                incx as isize,
                                beta,
                                y.as_mut_ptr(),
                                incy as isize,
                            );
                        });
                        assert!(valid, "{label}: A * x raised the invalid flag");
                        assert!(
                            y.iter().step_by(incy).all(|&v| v == f64::INFINITY),
                            "{label}: A * x with an infinity in x"
                        );
                        // `A^T * x` with an infinite `alpha`.
                        let x = vec![1.5; (m - 1) * incx + 1];
                        let mut y = vec![2.0; (n - 1) * incy + 1];
                        // SAFETY: as above, with `m` numbers in `x` and `n` in `y`.
                        let valid = stays_valid(|| unsafe {
                            gemv_raw_with(
                                tuning,
                                Op::Trans,
                                m,
                                n,
                                f64::INFINITY,
                                a.as_ptr(),
                                m,
                                x.as_ptr(),
                                incx as isize,
                                beta,
                                y.as_mut_ptr(),
                                incy as isize,
                            );
                        });
                        assert!(valid, "{label}: A^T * x raised the invalid flag");
                        assert!(
                            y.iter().step_by(incy).all(|&v| v == f64::INFINITY),
                            "{label}: A^T * x with an infinite alpha"
                        );
                    }
                }
            }
        }
    }
}

/// The index of entry `(i, j)` of a `rows` by `cols` operand `op(X)` in its stored matrix,
/// whose leading dimension is its row count.
fn index(op: Op, rows: usize, cols: usize, i: usize, j: usize) -> usize {
    match op {
        Op::NoTrans => i + j * rows,
        Op::Trans => j + i * cols,
    }
}

/// The leading dimension of the stored matrix behind a `rows` by `cols` operand `op(X)`.
fn leading(op: Op, rows: usize, cols: usize) -> usize {
    match op {
        Op::NoTrans => rows,
        Op::Trans => cols,
    }
}

#[test]
fn a_matrix_product_with_an_infinity_raises_nothing() {
    let shapes = [
        (1, 1, 1),
        (3, 2, 4),
        (7, 3, 5),
        (9, 5, 3),
        (17, 9, 7),
        (25, 7, 9),
        (26, 9, 11),
        (50, 17, 19),
    ];
    for (m, n, k) in shapes {
        let (i0, j0, p0) = (m / 2, n / 2, k / 2);
        for op_a in OPS {
            for op_b in OPS {
                let (lda, ldb) = (leading(op_a, m, k), leading(op_b, k, n));
                for tuning in &GEMM_TUNINGS {
                    for beta in BETAS {
                        // An infinity in `A`, an infinity in `B`, and an infinite `alpha`.
                        for case in 0..3 {
                            let label = format!(
                                "{m}x{n}x{k} {op_a:?} {op_b:?} beta {beta} case {case} {tuning:?}"
                            );
                            let mut a: Vec<f64> = (0..m * k).map(positive).collect();
                            let mut b: Vec<f64> = (0..k * n).map(positive).collect();
                            let mut c = vec![2.0; m * n];
                            let mut alpha = 1.0;
                            match case {
                                0 => a[index(op_a, m, k, i0, p0)] = f64::INFINITY,
                                1 => b[index(op_b, k, n, p0, j0)] = f64::INFINITY,
                                _ => alpha = f64::INFINITY,
                            }
                            // SAFETY: the three buffers hold their matrices at leading
                            // dimensions equal to the row counts.
                            let valid = stays_valid(|| unsafe {
                                gemm_raw_with(
                                    tuning,
                                    op_a,
                                    op_b,
                                    m,
                                    n,
                                    k,
                                    alpha,
                                    a.as_ptr(),
                                    lda,
                                    b.as_ptr(),
                                    ldb,
                                    beta,
                                    c.as_mut_ptr(),
                                    m,
                                );
                            });
                            assert!(valid, "{label}: the invalid flag was raised");
                            for j in 0..n {
                                for i in 0..m {
                                    let infinite = match case {
                                        0 => i == i0,
                                        1 => j == j0,
                                        _ => true,
                                    };
                                    let entry = c[i + j * m];
                                    assert!(
                                        if infinite {
                                            entry == f64::INFINITY
                                        } else {
                                            entry.is_finite()
                                        },
                                        "{label}: entry ({i}, {j}) is {entry}"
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

#[test]
fn a_rank_k_update_with_an_infinity_raises_nothing() {
    for (n, k) in [(1, 1), (3, 4), (7, 5), (9, 3), (25, 7), (33, 9), (70, 12)] {
        let (i0, p0) = (n / 2, k / 2);
        for uplo in TRIANGLES {
            for op in OPS {
                let lda = leading(op, n, k);
                for beta in BETAS {
                    for infinite_alpha in [false, true] {
                        let label = format!(
                            "{uplo:?} {op:?} {n}x{k} beta {beta}, an infinite alpha: \
                             {infinite_alpha}"
                        );
                        let mut a: Vec<f64> = (0..n * k).map(positive).collect();
                        let mut c = vec![2.0; n * n];
                        let alpha = if infinite_alpha {
                            f64::INFINITY
                        } else {
                            a[index(op, n, k, i0, p0)] = f64::INFINITY;
                            1.0
                        };
                        // SAFETY: both buffers hold their matrices at leading dimensions
                        // equal to the row counts.
                        let valid = stays_valid(|| unsafe {
                            syrk_raw(
                                uplo,
                                op,
                                n,
                                k,
                                alpha,
                                a.as_ptr(),
                                lda,
                                beta,
                                c.as_mut_ptr(),
                                n,
                            );
                        });
                        assert!(valid, "{label}: the invalid flag was raised");
                        for j in 0..n {
                            for i in 0..n {
                                let inside = match uplo {
                                    Uplo::Upper => i <= j,
                                    Uplo::Lower => i >= j,
                                };
                                let entry = c[i + j * n];
                                let holds = if !inside {
                                    entry == 2.0
                                } else if infinite_alpha || i == i0 || j == i0 {
                                    entry == f64::INFINITY
                                } else {
                                    entry.is_finite()
                                };
                                assert!(holds, "{label}: entry ({i}, {j}) is {entry}");
                            }
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn an_infinite_beta_meets_no_zero_outside_the_triangle() {
    // The triangle holds 2 and the other triangle holds 0. An infinite `beta` times an
    // entry of the triangle is an infinity. A kernel that multiplied a zero of the other
    // triangle, or a zero of its own making, by `beta` would raise the invalid flag.
    for (n, k) in [(1, 1), (3, 4), (7, 5), (9, 3), (25, 7), (33, 9), (70, 12)] {
        for uplo in TRIANGLES {
            let inside = |i: usize, j: usize| match uplo {
                Uplo::Upper => i <= j,
                Uplo::Lower => i >= j,
            };
            for op in OPS {
                let lda = leading(op, n, k);
                for tuning in &GEMM_TUNINGS {
                    // An `alpha` of 1 stays in the passes of the packed product, and
                    // another one multiplies the sums that they leave.
                    for alpha in [1.0, 3.0] {
                        let label = format!("{uplo:?} {op:?} {n}x{k} alpha {alpha} {tuning:?}");
                        let a: Vec<f64> = (0..n * k).map(positive).collect();
                        let mut c: Vec<f64> = (0..n * n)
                            .map(|at| if inside(at % n, at / n) { 2.0 } else { 0.0 })
                            .collect();
                        // SAFETY: both buffers hold their matrices at leading dimensions
                        // equal to the row counts.
                        let valid = stays_valid(|| unsafe {
                            syrk_raw_with(
                                tuning,
                                uplo,
                                op,
                                n,
                                k,
                                alpha,
                                a.as_ptr(),
                                lda,
                                f64::INFINITY,
                                c.as_mut_ptr(),
                                n,
                            );
                        });
                        assert!(valid, "{label}: the invalid flag was raised");
                        for j in 0..n {
                            for i in 0..n {
                                let entry = c[i + j * n];
                                let holds = if inside(i, j) {
                                    entry == f64::INFINITY
                                } else {
                                    entry.to_bits() == 0
                                };
                                assert!(holds, "{label}: entry ({i}, {j}) is {entry}");
                            }
                        }
                    }
                }
            }
        }
    }
}
