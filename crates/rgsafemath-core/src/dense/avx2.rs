// MIT License
// Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>

//! AVX2 and FMA kernel of the plain matrix product.
//!
//! A product is cut into tiles of at most 12 rows and 4 columns of `C`. A full tile keeps
//! its entries in 12 registers, the rows of `A` in three and a number of `B` in one, which
//! fills the 16 registers. A sum runs over the products in the order of the columns of `A`.
//!
//! Operands above the size bound of [`GemmTuning`] go through blocks of the columns of `A`.
//! The rows of a block are copied into panels of 12, and four columns of `B` at a time into
//! a strip, so that a tile reads both in the order of memory.
//!
//! Up to three rows are left below the last register. A tile masks their loads and stores
//! and puts zero in the same places of `B`, `alpha` and `beta`. A product in a place past
//! the rows is then `0 * 0`, which raises no floating-point exception.

use core::arch::x86_64::{
    __m256d, __m256i, _mm256_add_pd, _mm256_and_pd, _mm256_castsi256_pd, _mm256_fmadd_pd,
    _mm256_loadu_pd, _mm256_maskload_pd, _mm256_maskstore_pd, _mm256_mul_pd, _mm256_set1_epi64x,
    _mm256_set1_pd, _mm256_setr_epi64x, _mm256_setzero_pd, _mm256_storeu_pd,
};

use super::avx512::Update;
use super::buffers::{Buffers, with_buffers};
use super::{GemmTuning, View};

/// Rows of a full tile and of a packed panel.
const ROWS: usize = 12;
/// Columns of a full tile and of a packed strip.
const COLS: usize = 4;

/// A column-major operand by address and the distance of its columns.
#[derive(Clone, Copy)]
struct Columns {
    ptr: *const f64,
    step: isize,
}

/// A strip of columns of `B`: entry `(p, j)` is at `ptr + p * step + j * col`.
#[derive(Clone, Copy)]
struct Strip {
    ptr: *const f64,
    col: isize,
    step: isize,
}

/// What happens to a finished sum.
#[derive(Clone, Copy)]
struct Finish {
    alpha: f64,
    beta: f64,
    update: Update,
}

/// All places of a register, or the first `rows` of them.
#[inline(always)]
fn mask(rows: usize) -> __m256i {
    let on = |at: usize| if at < rows { -1_i64 } else { 0 };
    // SAFETY: the callers have AVX2.
    unsafe { _mm256_setr_epi64x(on(0), on(1), on(2), on(3)) }
}

/// `C[i, j] <- update(sum over p < k of A[i, p] * B[p, j])` for `N` columns and for the rows
/// of `V` registers. With `CUT` the last register holds only the rows in `last`.
///
/// # Safety
///
/// The CPU has AVX2 and FMA. The entries of `A` and `B` named above are readable, and those
/// of the matrix at `c` are writable and overlap neither.
#[target_feature(enable = "avx2,fma")]
unsafe fn tile<const V: usize, const N: usize, const CUT: bool>(
    k: usize,
    a: Columns,
    b: Strip,
    c: *mut f64,
    ldc: isize,
    last: __m256i,
    end: Finish,
) {
    let live = _mm256_castsi256_pd(last);
    let cut = |v: usize| CUT && v + 1 == V;
    let factor = |v: usize, value: __m256d| {
        if cut(v) {
            _mm256_and_pd(value, live)
        } else {
            value
        }
    };
    // SAFETY: the caller upholds the contract above, and the masked register reads and
    // writes no row outside of it.
    unsafe {
        let load = |at: *const f64, v: usize| {
            if cut(v) {
                _mm256_maskload_pd(at.wrapping_add(4 * v), last)
            } else {
                _mm256_loadu_pd(at.wrapping_add(4 * v))
            }
        };
        let mut sum = [[_mm256_setzero_pd(); V]; N];
        let (mut ap, mut bp) = (a.ptr, b.ptr);
        for _ in 0..k {
            let mut column = [_mm256_setzero_pd(); V];
            for (v, part) in column.iter_mut().enumerate() {
                *part = load(ap, v);
            }
            for (j, sum) in sum.iter_mut().enumerate() {
                let entry = _mm256_set1_pd(*bp.wrapping_offset(j as isize * b.col));
                for (v, sum) in sum.iter_mut().enumerate() {
                    *sum = _mm256_fmadd_pd(column[v], factor(v, entry), *sum);
                }
            }
            ap = ap.wrapping_offset(a.step);
            bp = bp.wrapping_offset(b.step);
        }
        let (alpha, beta) = (_mm256_set1_pd(end.alpha), _mm256_set1_pd(end.beta));
        for (j, sum) in sum.iter().enumerate() {
            let at = c.wrapping_offset(j as isize * ldc);
            for (v, &sum) in sum.iter().enumerate() {
                let alpha = factor(v, alpha);
                let new = match end.update {
                    Update::Store => _mm256_add_pd(_mm256_mul_pd(alpha, sum), _mm256_setzero_pd()),
                    Update::Add => _mm256_fmadd_pd(alpha, sum, load(at, v)),
                    Update::Scale => {
                        _mm256_fmadd_pd(factor(v, beta), load(at, v), _mm256_mul_pd(alpha, sum))
                    }
                };
                if cut(v) {
                    _mm256_maskstore_pd(at.wrapping_add(4 * v), last, new);
                } else {
                    _mm256_storeu_pd(at.wrapping_add(4 * v), new);
                }
            }
        }
    }
}

/// The tiles of `N` columns and of the rows from the top down. `panel(i)` is row `i` of `A`,
/// whose next [`ROWS`] rows lie one after the other.
///
/// # Safety
///
/// As for [`tile`], for `rows` rows.
#[target_feature(enable = "avx2,fma")]
unsafe fn tiles<const N: usize>(
    rows: usize,
    k: usize,
    panel: impl Fn(usize) -> *const f64,
    step: isize,
    b: Strip,
    c: *mut f64,
    ldc: isize,
    end: Finish,
) {
    let all = _mm256_set1_epi64x(-1);
    let mut i = 0;
    while i < rows {
        let left = (rows - i).min(ROWS);
        let a = Columns {
            ptr: panel(i),
            step,
        };
        let at = c.wrapping_add(i);
        // SAFETY: the tile covers rows `i .. i + left` or fewer, inside the matrices.
        unsafe {
            i += match left {
                12 => {
                    tile::<3, N, false>(k, a, b, at, ldc, all, end);
                    12
                }
                8.. => {
                    tile::<2, N, false>(k, a, b, at, ldc, all, end);
                    8
                }
                4.. => {
                    tile::<1, N, false>(k, a, b, at, ldc, all, end);
                    4
                }
                _ => {
                    tile::<1, N, true>(k, a, b, at, ldc, mask(left), end);
                    left
                }
            };
        }
    }
}

/// [`tiles`] for a number of columns from 1 to [`COLS`].
///
/// # Safety
///
/// As for [`tiles`].
#[target_feature(enable = "avx2,fma")]
unsafe fn strip(
    cols: usize,
    rows: usize,
    k: usize,
    panel: impl Fn(usize) -> *const f64,
    step: isize,
    b: Strip,
    c: *mut f64,
    ldc: isize,
    end: Finish,
) {
    // SAFETY: the caller upholds the contract.
    unsafe {
        match cols {
            4 => tiles::<4>(rows, k, panel, step, b, c, ldc, end),
            3 => tiles::<3>(rows, k, panel, step, b, c, ldc, end),
            2 => tiles::<2>(rows, k, panel, step, b, c, ldc, end),
            _ => tiles::<1>(rows, k, panel, step, b, c, ldc, end),
        }
    }
}

/// The product through copies of blocks of both operands.
///
/// A pass over a block of columns of `A` multiplies its sums by `alpha`. That is `alpha`
/// times the finished sum for an `alpha` of 1 or -1 only, so another `alpha` takes all
/// columns in one pass.
///
/// # Safety
///
/// As for [`gemm`].
#[target_feature(enable = "avx2,fma")]
unsafe fn packed(
    tuning: &GemmTuning,
    m: usize,
    n: usize,
    k: usize,
    a: View,
    b: View,
    c: *mut f64,
    ldc: isize,
    end: Finish,
    buffers: &mut Buffers,
) {
    let depth = if end.alpha.abs() == 1.0 {
        tuning.kc.min(k)
    } else {
        k
    };
    // `mc` is a multiple of 24, so only the last block of rows has a short panel.
    let high = tuning.mc.min(m.next_multiple_of(ROWS));
    let (ap, bp) = buffers.ensure(high * depth, COLS * depth);
    for p0 in (0..k).step_by(depth) {
        let terms = depth.min(k - p0);
        let end = if p0 == 0 {
            end
        } else {
            Finish {
                beta: 1.0,
                update: Update::Add,
                ..end
            }
        };
        for i0 in (0..m).step_by(high) {
            let rows = high.min(m - i0);
            // SAFETY: the copies stay inside the operands and the two buffers, and each tile
            // reads only what the copies wrote.
            unsafe {
                for top in (0..rows).step_by(ROWS) {
                    let out = ap.add(top * terms);
                    let few = ROWS.min(rows - top);
                    for p in 0..terms {
                        for i in 0..few {
                            *out.add(p * ROWS + i) = *a.at(i0 + top + i, p0 + p);
                        }
                    }
                }
                for j0 in (0..n).step_by(COLS) {
                    let cols = COLS.min(n - j0);
                    for p in 0..terms {
                        for j in 0..cols {
                            *bp.add(p * COLS + j) = *b.at(p0 + p, j0 + j);
                        }
                    }
                    let panel = |i: usize| ap.cast_const().add(i / ROWS * ROWS * terms + i % ROWS);
                    let from = Strip {
                        ptr: bp,
                        col: 1,
                        step: COLS as isize,
                    };
                    let to = c.wrapping_offset(i0 as isize + j0 as isize * ldc);
                    strip(cols, rows, terms, panel, ROWS as isize, from, to, ldc, end);
                }
            }
        }
    }
}

/// `C <- alpha * A * B + beta * C` with AVX2 and FMA.
///
/// # Safety
///
/// The CPU has AVX2 and FMA. `m`, `n` and `k` are at least 1. The `m` by `k` view `a` and
/// the `k` by `n` view `b` are readable. The `m` by `n` matrix at `c` with leading dimension
/// `ldc` is writable and overlaps neither. `tuning` is normalized.
#[target_feature(enable = "avx2,fma")]
pub(super) unsafe fn gemm(
    tuning: &GemmTuning,
    m: usize,
    n: usize,
    k: usize,
    alpha: f64,
    a: View,
    b: View,
    beta: f64,
    c: *mut f64,
    ldc: isize,
) {
    let end = Finish {
        alpha,
        beta,
        update: Update::of(beta),
    };
    let small = a.rs == 1
        && m.saturating_mul(k) <= tuning.unpacked
        && k.saturating_mul(n) <= tuning.unpacked;
    if !small {
        // SAFETY: the caller upholds the contract.
        with_buffers(|buffers| unsafe { packed(tuning, m, n, k, a, b, c, ldc, end, buffers) });
        return;
    }
    for j in (0..n).step_by(COLS) {
        let from = Strip {
            ptr: b.at(0, j),
            col: b.cs,
            step: b.rs,
        };
        let to = c.wrapping_offset(j as isize * ldc);
        // SAFETY: columns `j` and up to three after it lie inside `b` and `c`, and the rows
        // of `a` are contiguous.
        unsafe {
            strip(
                COLS.min(n - j),
                m,
                k,
                |i| a.at(i, 0),
                a.cs,
                from,
                to,
                ldc,
                end,
            );
        }
    }
}
