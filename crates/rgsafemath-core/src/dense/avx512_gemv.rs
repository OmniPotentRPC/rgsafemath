// MIT License
// Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>

//! AVX-512 kernels of the plain matrix-vector product.
//!
//! Both kernels take up to eight columns of `A` at a time. One load of `y`, or of `x`, then
//! serves eight multiply-adds, each with eight numbers of `A` as its memory operand, so a
//! core that loads two registers in a cycle runs close to two multiply-adds in a cycle.
//!
//! `A * x` adds the columns of `A` to `y` eight rows at a time. Each register of `y` is a
//! chain of eight multiply-adds, and the chains of different rows overlap in the core.
//! `A^T * x` keeps one register of partial sums for each column, and the eight registers
//! are added across at the end of the columns.

// The kernel macros expand literal indices, such as `0 * lda`.
#![allow(clippy::identity_op, clippy::erasing_op)]

use core::arch::x86_64::{
    __m512d, __mmask8, _mm512_add_pd, _mm512_fmadd_pd, _mm512_loadu_pd, _mm512_mask_storeu_pd,
    _mm512_maskz_loadu_pd, _mm512_mul_pd, _mm512_set1_pd, _mm512_setzero_pd, _mm512_shuffle_f64x2,
    _mm512_storeu_pd, _mm512_unpackhi_pd, _mm512_unpacklo_pd,
};

/// Rows below which `A * x` keeps strips of `y` in registers while the columns go by. A
/// register of `y` in memory is one chain of multiply-adds for each eight rows, which
/// leaves the multiply-add units idle when there are few rows.
const STRIP_ROWS: usize = 64;

/// The mask of the first `live` of eight numbers. `live` is at most 8.
#[inline(always)]
fn head(live: usize) -> __mmask8 {
    ((1u16 << live) - 1) as u8
}

/// `y[i] <- y[i] + sum over j of a[i + j * lda] * (alpha * x[j * incx])` for `i < m` and the
/// columns `j` of the kernel. The terms of a row are added in the order of `j`, each with
/// one rounding.
macro_rules! axpyf {
    ($name:ident, [$($j:literal)+]) => {
        #[target_feature(enable = "avx512f")]
        unsafe fn $name(
            m: usize,
            a: *const f64,
            lda: isize,
            x: *const f64,
            incx: isize,
            alpha: f64,
            y: *mut f64,
        ) {
            // SAFETY: the caller makes the `m` rows of the columns and of `y` and the
            // numbers of `x` valid, and every load and store below stays on them or is
            // masked to them.
            unsafe {
                let scaled = [$(_mm512_set1_pd(alpha * *x.wrapping_offset($j * incx))),+];
                let column = [$(a.wrapping_offset($j * lda)),+];
                let mut i = 0;
                while i + 16 <= m {
                    let mut low = _mm512_loadu_pd(y.add(i));
                    let mut high = _mm512_loadu_pd(y.add(i + 8));
                    $(
                        low = _mm512_fmadd_pd(_mm512_loadu_pd(column[$j].add(i)), scaled[$j], low);
                        high = _mm512_fmadd_pd(
                            _mm512_loadu_pd(column[$j].add(i + 8)),
                            scaled[$j],
                            high,
                        );
                    )+
                    _mm512_storeu_pd(y.add(i), low);
                    _mm512_storeu_pd(y.add(i + 8), high);
                    i += 16;
                }
                if i + 8 <= m {
                    let mut low = _mm512_loadu_pd(y.add(i));
                    $(
                        low = _mm512_fmadd_pd(_mm512_loadu_pd(column[$j].add(i)), scaled[$j], low);
                    )+
                    _mm512_storeu_pd(y.add(i), low);
                    i += 8;
                }
                if i < m {
                    let mask = head(m - i);
                    let mut low = _mm512_maskz_loadu_pd(mask, y.add(i));
                    $(
                        low = _mm512_fmadd_pd(
                            _mm512_maskz_loadu_pd(mask, column[$j].add(i)),
                            scaled[$j],
                            low,
                        );
                    )+
                    _mm512_mask_storeu_pd(y.add(i), mask, low);
                }
            }
        }
    };
}

axpyf!(axpyf8, [0 1 2 3 4 5 6 7]);
axpyf!(axpyf4, [0 1 2 3]);
axpyf!(axpyf2, [0 1]);
axpyf!(axpyf1, [0]);

/// `y[i] <- beta * y[i]` for `i < m`.
///
/// # Safety
///
/// The CPU has AVX-512F, and `y` holds `m` writable numbers.
#[target_feature(enable = "avx512f")]
unsafe fn scale(m: usize, beta: f64, y: *mut f64) {
    // SAFETY: every load and store stays inside the `m` numbers or is masked to them.
    unsafe {
        let factor = _mm512_set1_pd(beta);
        let mut i = 0;
        while i + 8 <= m {
            _mm512_storeu_pd(y.add(i), _mm512_mul_pd(factor, _mm512_loadu_pd(y.add(i))));
            i += 8;
        }
        if i < m {
            let mask = head(m - i);
            let scaled = _mm512_mul_pd(factor, _mm512_maskz_loadu_pd(mask, y.add(i)));
            _mm512_mask_storeu_pd(y.add(i), mask, scaled);
        }
    }
}

/// `y <- alpha * A * x + beta * y` for a column-major `m` by `n` matrix `A`.
///
/// # Safety
///
/// The CPU has AVX-512F. `m` and `n` are at least 1. The matrix at `a` with leading
/// dimension `lda` and the `n` numbers of `x` at a step of `incx` are readable. The `m`
/// numbers at `y` are writable and overlap neither.
#[target_feature(enable = "avx512f")]
pub(super) unsafe fn gemv_n(
    m: usize,
    n: usize,
    alpha: f64,
    a: *const f64,
    lda: isize,
    x: *const f64,
    incx: isize,
    beta: f64,
    y: *mut f64,
) {
    // SAFETY: the caller upholds the contract above, which covers every kernel below.
    unsafe {
        if m < STRIP_ROWS {
            super::avx512::strips(m, n, alpha, a, lda, x, incx, beta, y);
            return;
        }
        if beta == 0.0 {
            core::ptr::write_bytes(y, 0, m);
        } else if beta != 1.0 {
            scale(m, beta, y);
        }
        // Column `j` of `A` and element `j` of `x`.
        let column = |j: usize| a.wrapping_offset(j as isize * lda);
        let factor = |j: usize| x.wrapping_offset(j as isize * incx);
        let mut j = 0;
        while j + 8 <= n {
            axpyf8(m, column(j), lda, factor(j), incx, alpha, y);
            j += 8;
        }
        if j + 4 <= n {
            axpyf4(m, column(j), lda, factor(j), incx, alpha, y);
            j += 4;
        }
        if j + 2 <= n {
            axpyf2(m, column(j), lda, factor(j), incx, alpha, y);
            j += 2;
        }
        if j < n {
            axpyf1(m, column(j), lda, factor(j), incx, alpha, y);
        }
    }
}

/// The sum of the eight numbers of each of eight registers, as one register. Each sum is
/// `((v0 + v1) + (v2 + v3)) + ((v4 + v5) + (v6 + v7))`.
#[target_feature(enable = "avx512f")]
#[inline]
fn across8(v: [__m512d; 8]) -> __m512d {
    let p01 = _mm512_add_pd(
        _mm512_unpacklo_pd(v[0], v[1]),
        _mm512_unpackhi_pd(v[0], v[1]),
    );
    let p23 = _mm512_add_pd(
        _mm512_unpacklo_pd(v[2], v[3]),
        _mm512_unpackhi_pd(v[2], v[3]),
    );
    let p45 = _mm512_add_pd(
        _mm512_unpacklo_pd(v[4], v[5]),
        _mm512_unpackhi_pd(v[4], v[5]),
    );
    let p67 = _mm512_add_pd(
        _mm512_unpacklo_pd(v[6], v[7]),
        _mm512_unpackhi_pd(v[6], v[7]),
    );
    let q03 = _mm512_add_pd(
        _mm512_shuffle_f64x2::<0x88>(p01, p23),
        _mm512_shuffle_f64x2::<0xdd>(p01, p23),
    );
    let q47 = _mm512_add_pd(
        _mm512_shuffle_f64x2::<0x88>(p45, p67),
        _mm512_shuffle_f64x2::<0xdd>(p45, p67),
    );
    _mm512_add_pd(
        _mm512_shuffle_f64x2::<0x88>(q03, q47),
        _mm512_shuffle_f64x2::<0xdd>(q03, q47),
    )
}

macro_rules! dotxf_columns {
    ($a:ident, $lda:ident, [$($j:literal)+]) => {
        [$($a.wrapping_offset($j * $lda)),+]
    };
}

/// Eight rows of every column into the set `$u` of registers.
macro_rules! dotxf_step {
    ($acc:ident, $u:literal, $column:ident, $x:ident, $at:expr, [$($j:literal)+]) => {{
        let at = $at;
        let rows = _mm512_loadu_pd($x.add(at));
        $(
            $acc[$u][$j] =
                _mm512_fmadd_pd(_mm512_loadu_pd($column[$j].add(at)), rows, $acc[$u][$j]);
        )+
    }};
}

/// The rows of `$mask` of every column into the first set of registers.
macro_rules! dotxf_tail {
    ($acc:ident, $column:ident, $x:ident, $at:expr, $mask:expr, [$($j:literal)+]) => {{
        let at = $at;
        let mask = $mask;
        let rows = _mm512_maskz_loadu_pd(mask, $x.add(at));
        $(
            $acc[0][$j] = _mm512_fmadd_pd(
                _mm512_maskz_loadu_pd(mask, $column[$j].add(at)),
                rows,
                $acc[0][$j],
            );
        )+
    }};
}

/// Adds the set `$f` of registers to the first set.
macro_rules! dotxf_fold {
    ($acc:ident, $f:literal, [$($j:literal)+]) => {
        $( $acc[0][$j] = _mm512_add_pd($acc[0][$j], $acc[$f][$j]); )+
    };
}

macro_rules! dotxf_spread {
    ($full:ident, $acc:ident, [$($j:literal)+]) => {
        $( $full[$j] = $acc[0][$j]; )+
    };
}

/// A kernel for `$nf` columns with `$ns` sets of registers: the sums over `i < m` of
/// `a[i + j * lda] * x[i]` for the columns `j`, as the first numbers of one register, with
/// zero for the rest.
///
/// `$cols` holds the indices below `$nf`, the first bracket after `$ns` those below `$ns`
/// and the last bracket those from 1 below `$ns`.
macro_rules! dotxf {
    ($name:ident, $nf:literal, $cols:tt, $ns:literal, [$($u:literal)+], [$($f:literal)*]) => {
        #[target_feature(enable = "avx512f")]
        unsafe fn $name(m: usize, a: *const f64, lda: isize, x: *const f64) -> __m512d {
            // SAFETY: the caller makes the `m` rows of the columns and of `x` readable, and
            // every load below stays on them or is masked to them.
            unsafe {
                let zero = _mm512_setzero_pd();
                let column = dotxf_columns!(a, lda, $cols);
                let mut acc = [[zero; $nf]; $ns];
                let mut i = 0;
                while i + 8 * $ns <= m {
                    $( dotxf_step!(acc, $u, column, x, i + 8 * $u, $cols); )+
                    i += 8 * $ns;
                }
                while i + 8 <= m {
                    dotxf_step!(acc, 0, column, x, i, $cols);
                    i += 8;
                }
                if i < m {
                    dotxf_tail!(acc, column, x, i, head(m - i), $cols);
                }
                $( dotxf_fold!(acc, $f, $cols); )*
                let mut full = [zero; 8];
                dotxf_spread!(full, acc, $cols);
                across8(full)
            }
        }
    };
}

dotxf!(dotxf8, 8, [0 1 2 3 4 5 6 7], 1, [0], []);
dotxf!(dotxf4, 4, [0 1 2 3], 2, [0 1], [1]);
dotxf!(dotxf2, 2, [0 1], 4, [0 1 2 3], [1 2 3]);
dotxf!(dotxf1, 1, [0], 8, [0 1 2 3 4 5 6 7], [1 2 3 4 5 6 7]);

/// `y <- alpha * A^T * x + beta * y` for a column-major `m` by `n` matrix `A`.
///
/// # Safety
///
/// The CPU has AVX-512F. `m` and `n` are at least 1. The matrix at `a` with leading
/// dimension `lda` and the `m` numbers at `x` are readable. The `n` numbers of `y` at a
/// step of `incy` are writable and overlap neither.
#[target_feature(enable = "avx512f")]
pub(super) unsafe fn gemv_t(
    m: usize,
    n: usize,
    alpha: f64,
    a: *const f64,
    lda: isize,
    x: *const f64,
    beta: f64,
    y: *mut f64,
    incy: isize,
) {
    // SAFETY: the caller upholds the contract above, which covers every kernel below.
    unsafe {
        let va = _mm512_set1_pd(alpha);
        let vb = _mm512_set1_pd(beta);
        let mut j = 0;
        while j < n {
            let column = a.wrapping_offset(j as isize * lda);
            let left = n - j;
            let (width, sums) = if left >= 8 {
                (8, dotxf8(m, column, lda, x))
            } else if left >= 4 {
                (4, dotxf4(m, column, lda, x))
            } else if left >= 2 {
                (2, dotxf2(m, column, lda, x))
            } else {
                (1, dotxf1(m, column, lda, x))
            };
            if incy == 1 {
                let mask = head(width);
                let out = y.add(j);
                let value = if beta == 0.0 {
                    _mm512_mul_pd(va, sums)
                } else if beta == 1.0 {
                    _mm512_fmadd_pd(va, sums, _mm512_maskz_loadu_pd(mask, out))
                } else {
                    let part = _mm512_mul_pd(va, sums);
                    _mm512_fmadd_pd(vb, _mm512_maskz_loadu_pd(mask, out), part)
                };
                _mm512_mask_storeu_pd(out, mask, value);
            } else {
                let mut dense = [0.0_f64; 8];
                _mm512_storeu_pd(dense.as_mut_ptr(), sums);
                for (t, &sum) in dense.iter().enumerate().take(width) {
                    let out = y.wrapping_offset((j + t) as isize * incy);
                    *out = if beta == 0.0 {
                        alpha * sum
                    } else if beta == 1.0 {
                        alpha.mul_add(sum, *out)
                    } else {
                        beta.mul_add(*out, alpha * sum)
                    };
                }
            }
            j += width;
        }
    }
}
