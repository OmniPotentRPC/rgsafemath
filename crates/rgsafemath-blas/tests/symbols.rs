// MIT License
// Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>

//! The exported routines against loops that share no code with them.
//!
//! Operands hold small integers, so every partial sum is exact and each interface has to
//! return the integer result: the Fortran names with 32-bit and 64-bit integers, and the
//! C names in both storage orders. A guard value fills every number of an output buffer
//! that the routine may not write, and the whole buffer is compared.

#![allow(clippy::too_many_arguments)]

use core::ffi::{CStr, c_char, c_int};
use std::cell::RefCell;

use rgsafemath_blas::{cblas, config, fortran, set_error_handler};

/// The value in every number that a routine may not write.
const GUARD: f64 = -1234.5;

/// Pairs of `alpha` and `beta`.
const SCALES: [(f64, f64); 6] = [
    (1.0, 0.0),
    (1.0, 1.0),
    (-2.0, 3.0),
    (3.0, -1.0),
    (0.0, 2.0),
    (-1.0, 0.0),
];

/// Pairs of the increments of `x` and of `y`.
const STEPS: [(i64, i64); 6] = [(1, 1), (2, 1), (1, 3), (-1, 1), (1, -2), (-3, -2)];

struct SplitMix64(u64);

impl SplitMix64 {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    /// An integer in `[-7, 7]` as a double.
    fn small(&mut self) -> f64 {
        (self.next() % 15) as f64 - 7.0
    }

    fn vector(&mut self, n: usize) -> Vec<f64> {
        (0..n).map(|_| self.small()).collect()
    }
}

/// The names of one routine family.
#[derive(Clone, Copy, Debug)]
enum Api {
    /// `NAME_`.
    Fortran,
    /// `NAME_64_`.
    FortranWide,
    /// `cblas_NAME`.
    C,
    /// `cblas_NAME64_`.
    CWideSuffix,
    /// `cblas_NAME_64`.
    CWideReference,
}

const APIS: [Api; 5] = [
    Api::Fortran,
    Api::FortranWide,
    Api::C,
    Api::CWideSuffix,
    Api::CWideReference,
];

impl Api {
    /// The storage orders of this interface: whether the matrices are row-major.
    fn orders(self) -> &'static [bool] {
        match self {
            Api::Fortran | Api::FortranWide => &[false],
            _ => &[false, true],
        }
    }
}

/// A vector as the BLAS stores it at the increment `inc`: element 0 first in memory for
/// a positive increment and last for a negative one, with the guard value between the
/// elements.
fn laid(values: &[f64], inc: i64) -> Vec<f64> {
    let n = values.len();
    let step = inc.unsigned_abs() as usize;
    let mut data = vec![GUARD; n.saturating_sub(1) * step + 1];
    for (i, &value) in values.iter().enumerate() {
        let at = if inc < 0 {
            (n - 1 - i) * step
        } else {
            i * step
        };
        data[at] = value;
    }
    data
}

/// A matrix of small integers by rows.
#[derive(Clone, Debug, PartialEq)]
struct Matrix {
    rows: usize,
    cols: usize,
    data: Vec<f64>,
}

impl Matrix {
    fn random(rng: &mut SplitMix64, rows: usize, cols: usize) -> Self {
        Self {
            rows,
            cols,
            data: rng.vector(rows * cols),
        }
    }

    fn from_fn(rows: usize, cols: usize, entry: impl Fn(usize, usize) -> f64) -> Self {
        let data = (0..rows * cols)
            .map(|at| entry(at / cols.max(1), at % cols.max(1)))
            .collect();
        Self { rows, cols, data }
    }

    fn at(&self, i: usize, j: usize) -> f64 {
        self.data[i * self.cols + j]
    }

    fn transposed(&self) -> Self {
        Self::from_fn(self.cols, self.rows, |i, j| self.at(j, i))
    }

    /// `self` or its transpose.
    fn op(&self, transposed: bool) -> Self {
        if transposed {
            self.transposed()
        } else {
            self.clone()
        }
    }

    fn times(&self, other: &Self) -> Self {
        assert_eq!(self.cols, other.rows);
        Self::from_fn(self.rows, other.cols, |i, j| {
            (0..self.cols).map(|p| self.at(i, p) * other.at(p, j)).sum()
        })
    }

    /// The matrix as the BLAS stores it, with `pad` numbers more than the minimum as the
    /// leading dimension and the guard value in the padding. Returns the buffer and the
    /// leading dimension.
    fn stored(&self, by_rows: bool, pad: usize) -> (Vec<f64>, usize) {
        let (lead, count) = if by_rows {
            (self.cols, self.rows)
        } else {
            (self.rows, self.cols)
        };
        let ld = lead.max(1) + pad;
        let mut data = vec![GUARD; ld * count.max(1)];
        for i in 0..self.rows {
            for j in 0..self.cols {
                data[if by_rows { i * ld + j } else { i + j * ld }] = self.at(i, j);
            }
        }
        (data, ld)
    }
}

/// The character of a Fortran `TRANS` argument: a different spelling on each round.
fn trans_letter(transposed: bool, round: usize) -> c_char {
    let letters: &[u8] = if transposed { b"TtCc" } else { b"Nn" };
    letters[round % letters.len()] as c_char
}

/// The value of a C `CBLAS_TRANSPOSE` argument: a different spelling on each round.
fn trans_value(transposed: bool, round: usize) -> c_int {
    match (transposed, round % 2) {
        (false, _) => cblas::NO_TRANS,
        (true, 0) => cblas::TRANS,
        (true, _) => cblas::CONJ_TRANS,
    }
}

fn uplo_letter(upper: bool, round: usize) -> c_char {
    let letters: &[u8] = if upper { b"Uu" } else { b"Ll" };
    letters[round % letters.len()] as c_char
}

fn order_value(by_rows: bool) -> c_int {
    if by_rows {
        cblas::ROW_MAJOR
    } else {
        cblas::COL_MAJOR
    }
}

fn dot(api: Api, n: i64, x: &[f64], incx: i64, y: &[f64], incy: i64) -> f64 {
    let (xp, yp) = (x.as_ptr(), y.as_ptr());
    // SAFETY: the callers lay both vectors out for this count and these increments.
    unsafe {
        match api {
            Api::Fortran => fortran::ddot_(&(n as i32), xp, &(incx as i32), yp, &(incy as i32)),
            Api::FortranWide => fortran::ddot_64_(&n, xp, &incx, yp, &incy),
            Api::C => cblas::cblas_ddot(n as i32, xp, incx as i32, yp, incy as i32),
            Api::CWideSuffix => cblas::cblas_ddot64_(n, xp, incx, yp, incy),
            Api::CWideReference => cblas::cblas_ddot_64(n, xp, incx, yp, incy),
        }
    }
}

/// `which` is 0 for the norm, 1 for the sum of magnitudes and 2 for the sum.
fn reduce(api: Api, which: usize, n: i64, x: &[f64], incx: i64) -> f64 {
    let xp = x.as_ptr();
    let (n32, inc32) = (n as i32, incx as i32);
    // SAFETY: the callers lay the vector out for this count and this increment.
    unsafe {
        match (api, which) {
            (Api::Fortran, 0) => fortran::dnrm2_(&n32, xp, &inc32),
            (Api::Fortran, 1) => fortran::dasum_(&n32, xp, &inc32),
            (Api::Fortran, _) => fortran::dsum_(&n32, xp, &inc32),
            (Api::FortranWide, 0) => fortran::dnrm2_64_(&n, xp, &incx),
            (Api::FortranWide, 1) => fortran::dasum_64_(&n, xp, &incx),
            (Api::FortranWide, _) => fortran::dsum_64_(&n, xp, &incx),
            (Api::C, 0) => cblas::cblas_dnrm2(n32, xp, inc32),
            (Api::C, 1) => cblas::cblas_dasum(n32, xp, inc32),
            (Api::C, _) => cblas::cblas_dsum(n32, xp, inc32),
            (Api::CWideSuffix, 0) => cblas::cblas_dnrm264_(n, xp, incx),
            (Api::CWideSuffix, 1) => cblas::cblas_dasum64_(n, xp, incx),
            (Api::CWideSuffix, _) => cblas::cblas_dsum64_(n, xp, incx),
            (Api::CWideReference, 0) => cblas::cblas_dnrm2_64(n, xp, incx),
            (Api::CWideReference, 1) => cblas::cblas_dasum_64(n, xp, incx),
            (Api::CWideReference, _) => cblas::cblas_dsum_64(n, xp, incx),
        }
    }
}

fn axpy(api: Api, n: i64, alpha: f64, x: &[f64], incx: i64, y: &mut [f64], incy: i64) {
    let (xp, yp) = (x.as_ptr(), y.as_mut_ptr());
    let (n32, incx32, incy32) = (n as i32, incx as i32, incy as i32);
    // SAFETY: the callers lay both vectors out for this count and these increments.
    unsafe {
        match api {
            Api::Fortran => fortran::daxpy_(&n32, &alpha, xp, &incx32, yp, &incy32),
            Api::FortranWide => fortran::daxpy_64_(&n, &alpha, xp, &incx, yp, &incy),
            Api::C => cblas::cblas_daxpy(n32, alpha, xp, incx32, yp, incy32),
            Api::CWideSuffix => cblas::cblas_daxpy64_(n, alpha, xp, incx, yp, incy),
            Api::CWideReference => cblas::cblas_daxpy_64(n, alpha, xp, incx, yp, incy),
        }
    }
}

fn scal(api: Api, n: i64, alpha: f64, x: &mut [f64], incx: i64) {
    let xp = x.as_mut_ptr();
    // SAFETY: the callers lay the vector out for this count and this increment.
    unsafe {
        match api {
            Api::Fortran => fortran::dscal_(&(n as i32), &alpha, xp, &(incx as i32)),
            Api::FortranWide => fortran::dscal_64_(&n, &alpha, xp, &incx),
            Api::C => cblas::cblas_dscal(n as i32, alpha, xp, incx as i32),
            Api::CWideSuffix => cblas::cblas_dscal64_(n, alpha, xp, incx),
            Api::CWideReference => cblas::cblas_dscal_64(n, alpha, xp, incx),
        }
    }
}

/// `y <- alpha * op(A) * x + beta * y` through `api`, for a stored `m` by `n` matrix.
fn gemv(
    api: Api,
    by_rows: bool,
    round: usize,
    transposed: bool,
    m: i64,
    n: i64,
    alpha: f64,
    a: &[f64],
    lda: i64,
    x: &[f64],
    incx: i64,
    beta: f64,
    y: &mut [f64],
    incy: i64,
) {
    let (ap, xp, yp) = (a.as_ptr(), x.as_ptr(), y.as_mut_ptr());
    let letter = trans_letter(transposed, round);
    let (order, trans) = (order_value(by_rows), trans_value(transposed, round));
    let (m32, n32, lda32, incx32, incy32) =
        (m as i32, n as i32, lda as i32, incx as i32, incy as i32);
    // SAFETY: the callers store the matrix and lay both vectors out for these arguments.
    unsafe {
        match api {
            Api::Fortran => fortran::dgemv_(
                &letter, &m32, &n32, &alpha, ap, &lda32, xp, &incx32, &beta, yp, &incy32,
            ),
            Api::FortranWide => {
                fortran::dgemv_64_(
                    &letter, &m, &n, &alpha, ap, &lda, xp, &incx, &beta, yp, &incy,
                );
            }
            Api::C => cblas::cblas_dgemv(
                order, trans, m32, n32, alpha, ap, lda32, xp, incx32, beta, yp, incy32,
            ),
            Api::CWideSuffix => {
                cblas::cblas_dgemv64_(order, trans, m, n, alpha, ap, lda, xp, incx, beta, yp, incy);
            }
            Api::CWideReference => {
                cblas::cblas_dgemv_64(order, trans, m, n, alpha, ap, lda, xp, incx, beta, yp, incy);
            }
        }
    }
}

/// `C <- alpha * op(A) * op(B) + beta * C` through `api`.
fn gemm(
    api: Api,
    by_rows: bool,
    round: usize,
    trans_a: bool,
    trans_b: bool,
    m: i64,
    n: i64,
    k: i64,
    alpha: f64,
    a: &[f64],
    lda: i64,
    b: &[f64],
    ldb: i64,
    beta: f64,
    c: &mut [f64],
    ldc: i64,
) {
    let (ap, bp, cp) = (a.as_ptr(), b.as_ptr(), c.as_mut_ptr());
    let (la, lb) = (
        trans_letter(trans_a, round),
        trans_letter(trans_b, round + 1),
    );
    let (ta, tb) = (trans_value(trans_a, round), trans_value(trans_b, round + 1));
    let order = order_value(by_rows);
    let (m32, n32, k32) = (m as i32, n as i32, k as i32);
    let (lda32, ldb32, ldc32) = (lda as i32, ldb as i32, ldc as i32);
    // SAFETY: the callers store the three matrices for these arguments.
    unsafe {
        match api {
            Api::Fortran => fortran::dgemm_(
                &la, &lb, &m32, &n32, &k32, &alpha, ap, &lda32, bp, &ldb32, &beta, cp, &ldc32,
            ),
            Api::FortranWide => fortran::dgemm_64_(
                &la, &lb, &m, &n, &k, &alpha, ap, &lda, bp, &ldb, &beta, cp, &ldc,
            ),
            Api::C => cblas::cblas_dgemm(
                order, ta, tb, m32, n32, k32, alpha, ap, lda32, bp, ldb32, beta, cp, ldc32,
            ),
            Api::CWideSuffix => cblas::cblas_dgemm64_(
                order, ta, tb, m, n, k, alpha, ap, lda, bp, ldb, beta, cp, ldc,
            ),
            Api::CWideReference => cblas::cblas_dgemm_64(
                order, ta, tb, m, n, k, alpha, ap, lda, bp, ldb, beta, cp, ldc,
            ),
        }
    }
}

/// `C <- alpha * op(A) * op(A)^T + beta * C` on one triangle through `api`.
fn syrk(
    api: Api,
    by_rows: bool,
    round: usize,
    upper: bool,
    transposed: bool,
    n: i64,
    k: i64,
    alpha: f64,
    a: &[f64],
    lda: i64,
    beta: f64,
    c: &mut [f64],
    ldc: i64,
) {
    let (ap, cp) = (a.as_ptr(), c.as_mut_ptr());
    let (lu, lt) = (uplo_letter(upper, round), trans_letter(transposed, round));
    let uplo = if upper { cblas::UPPER } else { cblas::LOWER };
    let (order, trans) = (order_value(by_rows), trans_value(transposed, round));
    let (n32, k32, lda32, ldc32) = (n as i32, k as i32, lda as i32, ldc as i32);
    // SAFETY: the callers store both matrices for these arguments.
    unsafe {
        match api {
            Api::Fortran => {
                fortran::dsyrk_(&lu, &lt, &n32, &k32, &alpha, ap, &lda32, &beta, cp, &ldc32);
            }
            Api::FortranWide => {
                fortran::dsyrk_64_(&lu, &lt, &n, &k, &alpha, ap, &lda, &beta, cp, &ldc);
            }
            Api::C => {
                cblas::cblas_dsyrk(
                    order, uplo, trans, n32, k32, alpha, ap, lda32, beta, cp, ldc32,
                );
            }
            Api::CWideSuffix => {
                cblas::cblas_dsyrk64_(order, uplo, trans, n, k, alpha, ap, lda, beta, cp, ldc);
            }
            Api::CWideReference => {
                cblas::cblas_dsyrk_64(order, uplo, trans, n, k, alpha, ap, lda, beta, cp, ldc);
            }
        }
    }
}

#[test]
fn level_one_returns_the_integer_results() {
    let mut rng = SplitMix64(0xb1a5_0001);
    for n in [1_usize, 2, 7, 8, 9, 33, 100] {
        let x = rng.vector(n);
        let y = rng.vector(n);
        let want_dot: f64 = x.iter().zip(&y).map(|(a, b)| a * b).sum();
        let want_sum: f64 = x.iter().sum();
        let want_asum: f64 = x.iter().map(|v| v.abs()).sum();
        let want_norm = x.iter().map(|v| v * v).sum::<f64>().sqrt();
        for api in APIS {
            for (incx, incy) in STEPS {
                let (xs, ys) = (laid(&x, incx), laid(&y, incy));
                let n = n as i64;
                assert_eq!(
                    dot(api, n, &xs, incx, &ys, incy),
                    want_dot,
                    "{api:?} dot {n}"
                );
                let norm = reduce(api, 0, n, &xs, incx);
                assert!(
                    (norm - want_norm).abs() <= 4.0 * f64::EPSILON * want_norm,
                    "{api:?} nrm2 of {n} at {incx}: {norm} against {want_norm}"
                );
                // The reference routines return 0 for an increment that is not positive.
                let (asum, sum) = (reduce(api, 1, n, &xs, incx), reduce(api, 2, n, &xs, incx));
                if incx > 0 {
                    assert_eq!((asum, sum), (want_asum, want_sum), "{api:?} sums of {n}");
                } else {
                    assert_eq!((asum, sum), (0.0, 0.0), "{api:?} sums at {incx}");
                }

                let updated: Vec<f64> = x.iter().zip(&y).map(|(a, b)| -3.0 * a + b).collect();
                let mut out = ys.clone();
                axpy(api, n, -3.0, &xs, incx, &mut out, incy);
                assert_eq!(
                    out,
                    laid(&updated, incy),
                    "{api:?} axpy {n} at {incx}, {incy}"
                );

                let scaled: Vec<f64> = x.iter().map(|v| 5.0 * v).collect();
                let mut out = xs.clone();
                scal(api, n, 5.0, &mut out, incx);
                let want = if incx > 0 {
                    laid(&scaled, incx)
                } else {
                    xs.clone()
                };
                assert_eq!(out, want, "{api:?} scal {n} at {incx}");
            }
        }
    }
}

#[test]
fn level_one_leaves_an_empty_problem_alone() {
    let x = [1.0, 2.0, 3.0];
    for api in APIS {
        for n in [0_i64, -1, -5] {
            assert_eq!(dot(api, n, &x, 1, &x, 1), 0.0, "{api:?} dot {n}");
            for which in 0..3 {
                assert_eq!(
                    reduce(api, which, n, &x, 1),
                    0.0,
                    "{api:?} reduction {which} {n}"
                );
            }
            let mut y = [4.0, 5.0, 6.0];
            axpy(api, n, 2.0, &x, 1, &mut y, 1);
            scal(api, n, 2.0, &mut y, 1);
            assert_eq!(y, [4.0, 5.0, 6.0], "{api:?} {n}");
        }
        // A factor of zero leaves `y` alone, even next to a NaN in `x`.
        let mut y = [4.0, 5.0, 6.0];
        axpy(api, 3, 0.0, &[f64::NAN; 3], 1, &mut y, 1);
        assert_eq!(y, [4.0, 5.0, 6.0], "{api:?} axpy with a zero factor");
        // With an increment of 0 for `y` every update lands on its one number.
        let mut one = [10.0];
        axpy(api, 3, 2.0, &x, 1, &mut one, 0);
        assert_eq!(one, [22.0], "{api:?} axpy onto one number");
        // The norm of a vector does not depend on the sign of its increment.
        let spread = laid(&x, -2);
        let norm = reduce(api, 0, 3, &spread, -2);
        assert!(
            (norm - 14f64.sqrt()).abs() <= 4.0 * f64::EPSILON * norm,
            "{api:?} nrm2"
        );
    }
}

#[test]
fn matrix_vector_products_agree_with_the_loops() {
    let mut rng = SplitMix64(0xb1a5_0002);
    let mut round = 0;
    for (m, n) in [(1, 1), (3, 5), (9, 4), (24, 7), (70, 9), (9, 70), (64, 17)] {
        let a = Matrix::random(&mut rng, m, n);
        for transposed in [false, true] {
            let acting = a.op(transposed);
            let x = rng.vector(acting.cols);
            let y = rng.vector(acting.rows);
            for api in APIS {
                for &by_rows in api.orders() {
                    let (alpha, beta) = SCALES[round % SCALES.len()];
                    let (incx, incy) = STEPS[round % STEPS.len()];
                    let pad = round % 3;
                    round += 1;
                    let want: Vec<f64> = (0..acting.rows)
                        .map(|i| {
                            let sum: f64 = (0..acting.cols).map(|j| acting.at(i, j) * x[j]).sum();
                            alpha * sum + beta * y[i]
                        })
                        .collect();
                    let (stored, lda) = a.stored(by_rows, pad);
                    let xs = laid(&x, incx);
                    let mut out = laid(&y, incy);
                    let (mi, ni, lda) = (m as i64, n as i64, lda as i64);
                    gemv(
                        api, by_rows, round, transposed, mi, ni, alpha, &stored, lda, &xs, incx,
                        beta, &mut out, incy,
                    );
                    assert_eq!(
                        out,
                        laid(&want, incy),
                        "{api:?} gemv {m}x{n} transposed {transposed} by rows {by_rows} alpha \
                         {alpha} beta {beta} increments {incx}, {incy}"
                    );
                }
            }
        }
    }
}

#[test]
fn matrix_products_agree_with_the_loops() {
    let mut rng = SplitMix64(0xb1a5_0003);
    let mut round = 0;
    for (m, n, k) in [
        (1, 1, 1),
        (2, 3, 4),
        (9, 8, 7),
        (25, 9, 3),
        (5, 17, 30),
        (40, 33, 26),
    ] {
        for (trans_a, trans_b) in [(false, false), (true, false), (false, true), (true, true)] {
            // `op(A)` is `m` by `k` and `op(B)` is `k` by `n`.
            let a = Matrix::random(&mut rng, m, k).op(trans_a);
            let b = Matrix::random(&mut rng, k, n).op(trans_b);
            let c = Matrix::random(&mut rng, m, n);
            let product = a.op(trans_a).times(&b.op(trans_b));
            for api in APIS {
                for &by_rows in api.orders() {
                    let (alpha, beta) = SCALES[round % SCALES.len()];
                    let pad = round % 3;
                    round += 1;
                    let want =
                        Matrix::from_fn(m, n, |i, j| alpha * product.at(i, j) + beta * c.at(i, j));
                    let ((sa, lda), (sb, ldb)) = (a.stored(by_rows, pad), b.stored(by_rows, pad));
                    let (mut out, ldc) = c.stored(by_rows, pad);
                    let (mi, ni, ki) = (m as i64, n as i64, k as i64);
                    let (lda, ldb, ldci) = (lda as i64, ldb as i64, ldc as i64);
                    gemm(
                        api, by_rows, round, trans_a, trans_b, mi, ni, ki, alpha, &sa, lda, &sb,
                        ldb, beta, &mut out, ldci,
                    );
                    assert_eq!(
                        out,
                        want.stored(by_rows, pad).0,
                        "{api:?} gemm {m}x{n}x{k} transposed {trans_a}, {trans_b} by rows \
                         {by_rows} alpha {alpha} beta {beta}"
                    );
                }
            }
        }
    }
}

#[test]
fn rank_k_updates_agree_with_the_loops() {
    let mut rng = SplitMix64(0xb1a5_0004);
    let mut round = 0;
    for (n, k) in [(1, 1), (4, 3), (9, 17), (30, 5), (100, 12)] {
        for transposed in [false, true] {
            // `op(A)` is `n` by `k`.
            let a = Matrix::random(&mut rng, n, k).op(transposed);
            let acting = a.op(transposed);
            let gram = acting.times(&acting.transposed());
            // The other triangle keeps its own numbers, so `C` is not symmetric here.
            let c = Matrix::random(&mut rng, n, n);
            for upper in [false, true] {
                for api in APIS {
                    for &by_rows in api.orders() {
                        let (alpha, beta) = SCALES[round % SCALES.len()];
                        let pad = round % 3;
                        round += 1;
                        let want = Matrix::from_fn(n, n, |i, j| {
                            if (upper && i <= j) || (!upper && i >= j) {
                                alpha * gram.at(i, j) + beta * c.at(i, j)
                            } else {
                                c.at(i, j)
                            }
                        });
                        let (sa, lda) = a.stored(by_rows, pad);
                        let (mut out, ldc) = c.stored(by_rows, pad);
                        let (ni, ki, lda, ldci) = (n as i64, k as i64, lda as i64, ldc as i64);
                        syrk(
                            api, by_rows, round, upper, transposed, ni, ki, alpha, &sa, lda, beta,
                            &mut out, ldci,
                        );
                        assert_eq!(
                            out,
                            want.stored(by_rows, pad).0,
                            "{api:?} syrk {n}x{k} upper {upper} transposed {transposed} by rows \
                             {by_rows} alpha {alpha} beta {beta}"
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn an_empty_shape_follows_the_reference() {
    for api in APIS {
        for &by_rows in api.orders() {
            // No column: the reference `DGEMV` returns before it scales `y`.
            let mut y = [1.0, 2.0, 3.0];
            gemv(
                api,
                by_rows,
                0,
                false,
                3,
                0,
                1.0,
                &[GUARD; 3],
                3,
                &[GUARD],
                1,
                2.0,
                &mut y,
                1,
            );
            assert_eq!(y, [1.0, 2.0, 3.0], "{api:?} gemv without a column");
            // No depth: `DGEMM` and `DSYRK` scale `C` by `beta`.
            let mut c = [1.0, 2.0, 3.0, 4.0];
            gemm(
                api,
                by_rows,
                0,
                false,
                false,
                2,
                2,
                0,
                1.0,
                &[GUARD; 2],
                2,
                &[GUARD; 2],
                2,
                3.0,
                &mut c,
                2,
            );
            assert_eq!(c, [3.0, 6.0, 9.0, 12.0], "{api:?} gemm without depth");
            let mut c = [1.0, 2.0, 3.0, 4.0];
            syrk(
                api,
                by_rows,
                0,
                true,
                false,
                2,
                0,
                1.0,
                &[GUARD; 2],
                2,
                0.0,
                &mut c,
                2,
            );
            // The upper triangle lies at indices 0, 2, 3 in column-major order and at 0, 1,
            // 3 in row-major order.
            let want = if by_rows {
                [0.0, 0.0, 3.0, 0.0]
            } else {
                [0.0, 2.0, 0.0, 0.0]
            };
            assert_eq!(c, want, "{api:?} syrk without depth, by rows {by_rows}");
            // No row or no column of `C`: nothing happens.
            let mut c = [1.0, 2.0];
            gemm(
                api,
                by_rows,
                0,
                false,
                false,
                0,
                2,
                2,
                1.0,
                &[GUARD; 2],
                2,
                &[GUARD; 4],
                2,
                3.0,
                &mut c,
                2,
            );
            assert_eq!(c, [1.0, 2.0], "{api:?} gemm without rows");
        }
    }
}

thread_local! {
    /// The reports that the handler below took on this thread.
    static SEEN: RefCell<Vec<(String, c_int)>> = const { RefCell::new(Vec::new()) };
}

unsafe extern "C" fn record(routine: *const c_char, position: c_int) {
    // SAFETY: the library passes the name of the routine as a C string.
    let name = unsafe { CStr::from_ptr(routine) }
        .to_string_lossy()
        .into_owned();
    SEEN.with(|seen| seen.borrow_mut().push((name, position)));
}

/// The reports since the last call, which empties the list.
fn reports() -> Vec<(String, c_int)> {
    SEEN.with(|seen| seen.borrow_mut().drain(..).collect())
}

/// Calls `gemm` with one argument changed and returns the report. `c` has to stay as it
/// was.
fn bad_gemm(api: Api, by_rows: bool, change: usize) -> Vec<(String, c_int)> {
    // `A` is 2 by 4, `B` is 4 by 3 and `C` is 2 by 3. Each leading dimension is one of
    // the two extents of its matrix, so the smaller of the two is too small in one of
    // the storage orders.
    let (mut m, mut n, mut k) = (2_i64, 3_i64, 4_i64);
    let (mut lda, mut ldb, mut ldc) = if by_rows {
        (4_i64, 3_i64, 3_i64)
    } else {
        (2, 4, 2)
    };
    let (a, b) = ([1.0; 8], [1.0; 12]);
    let mut c = [GUARD; 6];
    let (mut order, mut ta, mut tb) = (order_value(by_rows), cblas::NO_TRANS, cblas::NO_TRANS);
    let (mut la, mut lb) = (b'N' as c_char, b'N' as c_char);
    match change {
        0 => order = 0,
        1 => (ta, la) = (0, b'X' as c_char),
        2 => (tb, lb) = (0, b'X' as c_char),
        3 => m = -1,
        4 => n = -1,
        5 => k = -1,
        6 => lda -= 1,
        7 => ldb -= 1,
        _ => ldc -= 1,
    }
    let (ap, bp, cp) = (a.as_ptr(), b.as_ptr(), c.as_mut_ptr());
    let (m32, n32, k32) = (m as i32, n as i32, k as i32);
    let (lda32, ldb32, ldc32) = (lda as i32, ldb as i32, ldc as i32);
    // SAFETY: the matrices hold what the unchanged arguments describe, and the routine
    // returns at the changed one before it reads or writes a matrix.
    unsafe {
        match api {
            Api::Fortran => fortran::dgemm_(
                &la, &lb, &m32, &n32, &k32, &1.0, ap, &lda32, bp, &ldb32, &0.0, cp, &ldc32,
            ),
            Api::FortranWide => {
                fortran::dgemm_64_(
                    &la, &lb, &m, &n, &k, &1.0, ap, &lda, bp, &ldb, &0.0, cp, &ldc,
                );
            }
            Api::C => cblas::cblas_dgemm(
                order, ta, tb, m32, n32, k32, 1.0, ap, lda32, bp, ldb32, 0.0, cp, ldc32,
            ),
            Api::CWideSuffix => {
                cblas::cblas_dgemm64_(order, ta, tb, m, n, k, 1.0, ap, lda, bp, ldb, 0.0, cp, ldc);
            }
            Api::CWideReference => {
                cblas::cblas_dgemm_64(order, ta, tb, m, n, k, 1.0, ap, lda, bp, ldb, 0.0, cp, ldc);
            }
        }
    }
    assert_eq!(
        c, [GUARD; 6],
        "{api:?} gemm wrote its result after a wrong argument {change}"
    );
    reports()
}

/// Calls `gemv` with one argument changed and returns the report.
fn bad_gemv(api: Api, by_rows: bool, change: usize) -> Vec<(String, c_int)> {
    // `A` is 2 by 3.
    let (mut m, mut n) = (2_i64, 3_i64);
    let mut lda = if by_rows { 3_i64 } else { 2 };
    let (mut incx, mut incy) = (1_i64, 1_i64);
    let (a, x) = ([1.0; 6], [1.0; 3]);
    let mut y = [GUARD; 2];
    let (mut order, mut trans, mut letter) = (order_value(by_rows), cblas::NO_TRANS, b'N');
    match change {
        0 => order = 0,
        1 => (trans, letter) = (0, b'X'),
        2 => m = -1,
        3 => n = -1,
        4 => lda -= 1,
        5 => incx = 0,
        _ => incy = 0,
    }
    let letter = letter as c_char;
    let (ap, xp, yp) = (a.as_ptr(), x.as_ptr(), y.as_mut_ptr());
    let (m32, n32, lda32, incx32, incy32) =
        (m as i32, n as i32, lda as i32, incx as i32, incy as i32);
    // SAFETY: the operands hold what the unchanged arguments describe, and the routine
    // returns at the changed one before it reads or writes an operand.
    unsafe {
        match api {
            Api::Fortran => {
                fortran::dgemv_(
                    &letter, &m32, &n32, &1.0, ap, &lda32, xp, &incx32, &0.0, yp, &incy32,
                );
            }
            Api::FortranWide => {
                fortran::dgemv_64_(&letter, &m, &n, &1.0, ap, &lda, xp, &incx, &0.0, yp, &incy);
            }
            Api::C => {
                cblas::cblas_dgemv(
                    order, trans, m32, n32, 1.0, ap, lda32, xp, incx32, 0.0, yp, incy32,
                );
            }
            Api::CWideSuffix => {
                cblas::cblas_dgemv64_(order, trans, m, n, 1.0, ap, lda, xp, incx, 0.0, yp, incy);
            }
            Api::CWideReference => {
                cblas::cblas_dgemv_64(order, trans, m, n, 1.0, ap, lda, xp, incx, 0.0, yp, incy);
            }
        }
    }
    assert_eq!(
        y, [GUARD; 2],
        "{api:?} gemv wrote its result after a wrong argument {change}"
    );
    reports()
}

/// Calls `syrk` with one argument changed and returns the report.
fn bad_syrk(api: Api, by_rows: bool, change: usize) -> Vec<(String, c_int)> {
    // `A` is 2 by 3 and `C` is of order 2.
    let (mut n, mut k) = (2_i64, 3_i64);
    let (mut lda, mut ldc) = (if by_rows { 3_i64 } else { 2 }, 2_i64);
    let a = [1.0; 6];
    let mut c = [GUARD; 4];
    let (mut order, mut uplo, mut trans) = (order_value(by_rows), cblas::UPPER, cblas::NO_TRANS);
    let (mut lu, mut lt) = (b'U', b'N');
    match change {
        0 => order = 0,
        1 => (uplo, lu) = (0, b'X'),
        2 => (trans, lt) = (0, b'X'),
        3 => n = -1,
        4 => k = -1,
        5 => lda -= 1,
        _ => ldc -= 1,
    }
    let (lu, lt) = (lu as c_char, lt as c_char);
    let (ap, cp) = (a.as_ptr(), c.as_mut_ptr());
    let (n32, k32, lda32, ldc32) = (n as i32, k as i32, lda as i32, ldc as i32);
    // SAFETY: the matrices hold what the unchanged arguments describe, and the routine
    // returns at the changed one before it reads or writes a matrix.
    unsafe {
        match api {
            Api::Fortran => {
                fortran::dsyrk_(&lu, &lt, &n32, &k32, &1.0, ap, &lda32, &0.0, cp, &ldc32);
            }
            Api::FortranWide => {
                fortran::dsyrk_64_(&lu, &lt, &n, &k, &1.0, ap, &lda, &0.0, cp, &ldc);
            }
            Api::C => {
                cblas::cblas_dsyrk(order, uplo, trans, n32, k32, 1.0, ap, lda32, 0.0, cp, ldc32);
            }
            Api::CWideSuffix => {
                cblas::cblas_dsyrk64_(order, uplo, trans, n, k, 1.0, ap, lda, 0.0, cp, ldc);
            }
            Api::CWideReference => {
                cblas::cblas_dsyrk_64(order, uplo, trans, n, k, 1.0, ap, lda, 0.0, cp, ldc);
            }
        }
    }
    assert_eq!(
        c, [GUARD; 4],
        "{api:?} syrk wrote its result after a wrong argument {change}"
    );
    reports()
}

/// Changes one argument after another, from the change `first` on, and expects the
/// report of `name` with each of `positions` in turn.
fn expect_reports(
    api: Api,
    name: &str,
    positions: &[c_int],
    first: usize,
    call: impl Fn(usize) -> Vec<(String, c_int)>,
) {
    for (at, &want) in positions.iter().enumerate() {
        let change = at + first;
        assert_eq!(
            call(change),
            [(name.to_string(), want)],
            "{api:?} {name} change {change}"
        );
    }
}

#[test]
fn a_wrong_argument_is_reported_with_its_position() {
    set_error_handler(Some(record));
    for api in APIS {
        for &by_rows in api.orders() {
            if matches!(api, Api::Fortran | Api::FortranWide) {
                // The positions of the reference routines. They have no storage order, so
                // the changes start at 1.
                let gemm = [1, 2, 3, 4, 5, 8, 10, 13];
                expect_reports(api, "DGEMM", &gemm, 1, |change| {
                    bad_gemm(api, by_rows, change)
                });
                let gemv = [1, 2, 3, 6, 8, 11];
                expect_reports(api, "DGEMV", &gemv, 1, |change| {
                    bad_gemv(api, by_rows, change)
                });
                let syrk = [1, 2, 3, 4, 7, 10];
                expect_reports(api, "DSYRK", &syrk, 1, |change| {
                    bad_syrk(api, by_rows, change)
                });
            } else {
                // The positions of the C routines, whose first argument is the storage
                // order.
                let gemm = [1, 2, 3, 4, 5, 6, 9, 11, 14];
                let name = "cblas_dgemm";
                expect_reports(api, name, &gemm, 0, |change| bad_gemm(api, by_rows, change));
                let gemv = [1, 2, 3, 4, 7, 9, 12];
                let name = "cblas_dgemv";
                expect_reports(api, name, &gemv, 0, |change| bad_gemv(api, by_rows, change));
                let syrk = [1, 2, 3, 4, 5, 8, 11];
                let name = "cblas_dsyrk";
                expect_reports(api, name, &syrk, 0, |change| bad_syrk(api, by_rows, change));
            }
        }
    }
    assert!(reports().is_empty());
}

#[test]
fn the_description_names_the_mode_and_the_kernels() {
    // SAFETY: `config` returns a C string that lives as long as the process.
    let text = unsafe { CStr::from_ptr(config()) }
        .to_str()
        .expect("an ASCII description");
    assert!(text.starts_with("rgsafemath-blas "), "{text}");
    for key in ["mode=", "kernels=", "kc=", "mc=", "nc=", "threads="] {
        assert!(text.contains(key), "{text} lacks {key}");
    }
}

/// Whether `got` is a number within `units` times the relative spacing of `want`. The
/// tolerance scales with the exact value, so an infinite result fails.
fn close(got: f64, want: f64, units: f64) -> bool {
    got.is_finite() && (got - want).abs() <= units * f64::EPSILON * want
}

#[test]
fn a_long_norm_at_an_increment_is_exact_and_carries_what_is_not_finite() {
    let mut rng = SplitMix64(0xb1a5_0005);
    // More than one run of 256 numbers, with and without a rest.
    for n in [257_usize, 512, 600, 1025] {
        let x = rng.vector(n);
        // The squares are whole numbers, so their sum is exact in every order.
        let want = x.iter().map(|v| v * v).sum::<f64>().sqrt();
        let count = n as i64;
        for api in APIS {
            for incx in [1_i64, 2, -1, -3] {
                let norm = reduce(api, 0, count, &laid(&x, incx), incx);
                assert!(
                    close(norm, want, 2.0),
                    "{api:?} nrm2 of {n} at {incx}: {norm} against {want}"
                );
                // An infinity and a NaN in different runs, in both orders.
                for (infinite, nan) in [(3, n - 2), (n - 2, 3)] {
                    let mut y = x.clone();
                    y[infinite] = f64::NEG_INFINITY;
                    let norm = reduce(api, 0, count, &laid(&y, incx), incx);
                    assert_eq!(
                        norm,
                        f64::INFINITY,
                        "{api:?} nrm2 of {n} at {incx} with an infinity at {infinite}"
                    );
                    y[nan] = f64::NAN;
                    let norm = reduce(api, 0, count, &laid(&y, incx), incx);
                    assert!(
                        norm.is_nan(),
                        "{api:?} nrm2 of {n} at {incx} with an infinity at {infinite} and a NaN \
                         at {nan}: {norm}"
                    );
                    y[infinite] = x[infinite];
                    let norm = reduce(api, 0, count, &laid(&y, incx), incx);
                    assert!(
                        norm.is_nan(),
                        "{api:?} nrm2 of {n} at {incx} with a NaN at {nan}: {norm}"
                    );
                }
            }
        }
    }
}

#[test]
fn a_short_norm_is_a_number_within_its_tolerance_of_the_exact_one() {
    for api in APIS {
        for incx in [1_i64, 2, -1, -2] {
            let norm = reduce(api, 0, 3, &laid(&[1.0, 2.0, 3.0], incx), incx);
            assert!(
                close(norm, 14f64.sqrt(), 4.0),
                "{api:?} nrm2 at {incx}: {norm}"
            );
        }
        // An overflow of the squares is no overflow of the norm.
        let huge = [3e200, -4e200];
        let norm = reduce(api, 0, 2, &huge, 1);
        assert!(close(norm, 5e200, 4.0), "{api:?} nrm2 of huge: {norm}");
    }
}

#[test]
fn an_increment_of_zero_follows_the_reference() {
    let x = [1.0, 2.0, 3.0, 4.0];
    let long: Vec<f64> = (1..=20).map(f64::from).collect();
    for api in APIS {
        // The reference loops read the one number of a vector with the increment 0 again
        // for each element.
        assert_eq!(dot(api, 4, &x, 1, &[2.0], 0), 20.0, "{api:?} dot, y at 0");
        assert_eq!(dot(api, 4, &[2.0], 0, &x, 1), 20.0, "{api:?} dot, x at 0");
        assert_eq!(dot(api, 4, &[2.0], 0, &x, -1), 20.0, "{api:?} dot, x at 0");
        assert_eq!(dot(api, 4, &[2.0], 0, &[3.0], 0), 24.0, "{api:?} dot at 0");
        assert_eq!(
            dot(api, 20, &long, 1, &[3.0], 0),
            630.0,
            "{api:?} dot of 20"
        );
        assert_eq!(
            dot(api, 20, &[3.0], 0, &long, -1),
            630.0,
            "{api:?} dot of 20"
        );

        let mut y = x;
        axpy(api, 4, 2.0, &[5.0], 0, &mut y, 1);
        assert_eq!(y, [11.0, 12.0, 13.0, 14.0], "{api:?} axpy, x at 0");
        let mut y = laid(&[1.0, 2.0, 3.0], -2);
        axpy(api, 3, -1.0, &[4.0], 0, &mut y, -2);
        assert_eq!(y, laid(&[-3.0, -2.0, -1.0], -2), "{api:?} axpy, x at 0");
        let mut one = [1.0];
        axpy(api, 5, 2.0, &[3.0], 0, &mut one, 0);
        assert_eq!(one, [31.0], "{api:?} axpy at 0");
        let mut y = long.clone();
        axpy(api, 20, 1.0, &[0.5], 0, &mut y, 1);
        let want: Vec<f64> = long.iter().map(|v| v + 0.5).collect();
        assert_eq!(y, want, "{api:?} axpy of 20, x at 0");

        // The norm reads its one number for each element, and the other reductions and
        // the scaling do nothing for an increment that is not positive.
        let norm = reduce(api, 0, 5, &[-2.0], 0);
        assert!(close(norm, 20f64.sqrt(), 4.0), "{api:?} nrm2 at 0: {norm}");
        let norm = reduce(api, 0, 300, &[-2.0], 0);
        assert!(
            close(norm, 1200f64.sqrt(), 4.0),
            "{api:?} nrm2 at 0: {norm}"
        );
        assert_eq!(reduce(api, 1, 5, &[-2.0], 0), 0.0, "{api:?} asum at 0");
        assert_eq!(reduce(api, 2, 5, &[-2.0], 0), 0.0, "{api:?} sum at 0");
        let mut one = [3.0];
        scal(api, 5, 2.0, &mut one, 0);
        assert_eq!(one, [3.0], "{api:?} scal at 0");
    }
}

#[test]
fn each_interface_meets_each_scale_step_and_spelling_of_a_matrix_vector_product() {
    let mut rng = SplitMix64(0xb1a5_0006);
    for (m, n) in [(3_usize, 5_usize), (9, 4), (1, 7)] {
        let a = Matrix::random(&mut rng, m, n);
        for transposed in [false, true] {
            let acting = a.op(transposed);
            let x = rng.vector(acting.cols);
            let y = rng.vector(acting.rows);
            let sums: Vec<f64> = (0..acting.rows)
                .map(|i| (0..acting.cols).map(|j| acting.at(i, j) * x[j]).sum())
                .collect();
            for api in APIS {
                for &by_rows in api.orders() {
                    // Each round has another spelling of the operation and another
                    // padding of the leading dimension.
                    for round in 0..4 {
                        let (stored, lda) = a.stored(by_rows, round % 3);
                        for (alpha, beta) in SCALES {
                            let want: Vec<f64> = sums
                                .iter()
                                .zip(&y)
                                .map(|(sum, old)| alpha * sum + beta * old)
                                .collect();
                            for (incx, incy) in STEPS {
                                let xs = laid(&x, incx);
                                let mut out = laid(&y, incy);
                                gemv(
                                    api, by_rows, round, transposed, m as i64, n as i64, alpha,
                                    &stored, lda as i64, &xs, incx, beta, &mut out, incy,
                                );
                                assert_eq!(
                                    out,
                                    laid(&want, incy),
                                    "{api:?} gemv {m}x{n} transposed {transposed} by rows \
                                     {by_rows} round {round} alpha {alpha} beta {beta} \
                                     increments {incx}, {incy}"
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
fn each_interface_meets_each_scale_and_spelling_of_a_matrix_product() {
    let mut rng = SplitMix64(0xb1a5_0007);
    for (m, n, k) in [(2_usize, 3_usize, 4_usize), (9, 8, 7)] {
        for (trans_a, trans_b) in [(false, false), (true, false), (false, true), (true, true)] {
            // `op(A)` is `m` by `k` and `op(B)` is `k` by `n`.
            let a = Matrix::random(&mut rng, m, k).op(trans_a);
            let b = Matrix::random(&mut rng, k, n).op(trans_b);
            let c = Matrix::random(&mut rng, m, n);
            let product = a.op(trans_a).times(&b.op(trans_b));
            for api in APIS {
                for &by_rows in api.orders() {
                    for round in 0..4 {
                        let pad = round % 3;
                        let ((sa, lda), (sb, ldb)) =
                            (a.stored(by_rows, pad), b.stored(by_rows, pad));
                        for (alpha, beta) in SCALES {
                            let want = Matrix::from_fn(m, n, |i, j| {
                                alpha * product.at(i, j) + beta * c.at(i, j)
                            });
                            let (mut out, ldc) = c.stored(by_rows, pad);
                            gemm(
                                api, by_rows, round, trans_a, trans_b, m as i64, n as i64,
                                k as i64, alpha, &sa, lda as i64, &sb, ldb as i64, beta, &mut out,
                                ldc as i64,
                            );
                            assert_eq!(
                                out,
                                want.stored(by_rows, pad).0,
                                "{api:?} gemm {m}x{n}x{k} transposed {trans_a}, {trans_b} by \
                                 rows {by_rows} round {round} alpha {alpha} beta {beta}"
                            );
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn each_interface_meets_each_scale_and_spelling_of_a_rank_k_update() {
    let mut rng = SplitMix64(0xb1a5_0008);
    for (n, k) in [(4_usize, 3_usize), (9, 17)] {
        for transposed in [false, true] {
            // `op(A)` is `n` by `k`.
            let a = Matrix::random(&mut rng, n, k).op(transposed);
            let acting = a.op(transposed);
            let gram = acting.times(&acting.transposed());
            // The other triangle keeps its own numbers, so `C` is not symmetric here.
            let c = Matrix::random(&mut rng, n, n);
            for upper in [false, true] {
                for api in APIS {
                    for &by_rows in api.orders() {
                        for round in 0..4 {
                            let pad = round % 3;
                            let (sa, lda) = a.stored(by_rows, pad);
                            for (alpha, beta) in SCALES {
                                let want = Matrix::from_fn(n, n, |i, j| {
                                    if (upper && i <= j) || (!upper && i >= j) {
                                        alpha * gram.at(i, j) + beta * c.at(i, j)
                                    } else {
                                        c.at(i, j)
                                    }
                                });
                                let (mut out, ldc) = c.stored(by_rows, pad);
                                syrk(
                                    api, by_rows, round, upper, transposed, n as i64, k as i64,
                                    alpha, &sa, lda as i64, beta, &mut out, ldc as i64,
                                );
                                assert_eq!(
                                    out,
                                    want.stored(by_rows, pad).0,
                                    "{api:?} syrk {n}x{k} upper {upper} transposed {transposed} \
                                     by rows {by_rows} round {round} alpha {alpha} beta {beta}"
                                );
                            }
                        }
                    }
                }
            }
        }
    }
}
